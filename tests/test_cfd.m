// SPDX-License-Identifier: Apache-2.0
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <baremetal/cfd.h>

static int g_fails = 0;

#define CHECK(cond, fmt, ...)                                                  \
    do {                                                                       \
        if (!(cond)) {                                                         \
            fprintf(stderr, "FAIL %s:%d: " fmt "\n", __FILE__, __LINE__,       \
                    ##__VA_ARGS__);                                            \
            g_fails++;                                                         \
        }                                                                      \
    } while (0)

static const double kPi = 3.14159265358979323846264338327950288;
static const int kCx[19] = {0, 1, -1, 0,  0, 0,  0, 1, -1, 1,
                            -1, 1, -1, 1, -1, 0,  0, 0,  0};
static const int kCy[19] = {0, 0,  0, 1, -1, 0,  0, 1, -1, -1,
                            1, 0,  0, 0,  0, 1, -1, 1, -1};
static const int kCz[19] = {0, 0,  0, 0,  0, 1, -1, 0,  0, 0,
                            0, 1, -1, -1, 1, 1, -1, -1, 1};
static const uint32_t kOpp[19] = {0u,  2u,  1u,  4u,  3u,  6u,  5u,
                                  8u,  7u,  10u, 9u,  12u, 11u, 14u,
                                  13u, 16u, 15u, 18u, 17u};
static const double kWd[19] = {
    1.0 / 3.0,  1.0 / 18.0, 1.0 / 18.0, 1.0 / 18.0, 1.0 / 18.0,
    1.0 / 18.0, 1.0 / 18.0, 1.0 / 36.0, 1.0 / 36.0, 1.0 / 36.0,
    1.0 / 36.0, 1.0 / 36.0, 1.0 / 36.0, 1.0 / 36.0, 1.0 / 36.0,
    1.0 / 36.0, 1.0 / 36.0, 1.0 / 36.0, 1.0 / 36.0};

static inline uint64_t splitmix64(uint64_t *s)
{
    uint64_t z = (*s += 0x9E3779B97F4A7C15ull);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}

static double rand_unit(uint64_t *s)
{
    return ((double)(splitmix64(s) >> 11) * (1.0 / 9007199254740992.0)) * 2.0 -
           1.0;
}

static double max_abs_f32_f64(const float *got, const double *ref, size_t n)
{
    double m = 0.0;
    for (size_t i = 0u; i < n; i++) {
        if (!isfinite(got[i])) {
            return INFINITY;
        }
        double d = fabs((double)got[i] - ref[i]);
        if (d > m) m = d;
    }
    return m;
}

static double max_abs_f32_f32(const float *a, const float *b, size_t n)
{
    double m = 0.0;
    for (size_t i = 0u; i < n; i++) {
        if (!isfinite(a[i]) || !isfinite(b[i])) {
            return INFINITY;
        }
        double d = fabs((double)a[i] - (double)b[i]);
        if (d > m) m = d;
    }
    return m;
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

// ---------------------------------------------------------------------------
// Independent Pure-Double Reference Implementations
// ---------------------------------------------------------------------------

static void ref_lbm_init(const bm_cfd_lbm_desc *d, const float *rho,
                         const float *u, const uint8_t *solid, double *f_out)
{
    const size_t n = (size_t)d->nx * d->ny * d->nz;
    for (size_t i = 0u; i < n; i++) {
        if (solid != NULL && solid[i] != 0u) {
            for (uint32_t q = 0u; q < 19u; q++) f_out[(size_t)q * n + i] = 0.0;
            continue;
        }
        double r = (double)rho[i];
        double ux = (double)u[i], uy = (double)u[n + i], uz = (double)u[2u * n + i];
        double u2 = 1.0 - 1.5 * (ux * ux + uy * uy + uz * uz);
        for (uint32_t q = 0u; q < 19u; q++) {
            double cu = (double)kCx[q] * ux + (double)kCy[q] * uy +
                        (double)kCz[q] * uz;
            f_out[(size_t)q * n + i] =
                kWd[q] * r * (u2 + 3.0 * cu + 4.5 * cu * cu);
        }
    }
}

static void ref_lbm_step(const bm_cfd_lbm_desc *d, const double *f_src,
                         double *f_dst, const uint8_t *solid)
{
    const uint32_t nx = d->nx, ny = d->ny, nz = d->nz;
    const size_t plane = (size_t)nx * ny;
    const size_t n = plane * nz;
    const double om = (double)d->omega, om1 = 1.0 - om;
    for (uint32_t z = 0u; z < nz; z++) {
        for (uint32_t y = 0u; y < ny; y++) {
            for (uint32_t x = 0u; x < nx; x++) {
                const size_t idx = (size_t)z * plane + (size_t)y * nx + x;
                if (solid != NULL && solid[idx] != 0u) {
                    for (uint32_t q = 0u; q < 19u; q++) {
                        f_dst[(size_t)q * n + idx] = 0.0;
                    }
                    continue;
                }
                double fi[19];
                for (uint32_t q = 0u; q < 19u; q++) {
                    int sx = ((int)x - kCx[q] + (int)nx) % (int)nx;
                    int sy = ((int)y - kCy[q] + (int)ny) % (int)ny;
                    int sz = ((int)z - kCz[q] + (int)nz) % (int)nz;
                    size_t sidx =
                        (size_t)sz * plane + (size_t)sy * nx + (size_t)sx;
                    if (solid != NULL && solid[sidx] != 0u) {
                        fi[q] = f_src[(size_t)kOpp[q] * n + idx];
                    } else {
                        fi[q] = f_src[(size_t)q * n + sidx];
                    }
                }
                double rho = 0.0, mx = 0.0, my = 0.0, mz = 0.0;
                for (uint32_t q = 0u; q < 19u; q++) {
                    rho += fi[q];
                    mx += (double)kCx[q] * fi[q];
                    my += (double)kCy[q] * fi[q];
                    mz += (double)kCz[q] * fi[q];
                }
                double invr = rho > 0.0 ? (1.0 / rho) : 0.0;
                double ux = mx * invr, uy = my * invr, uz = mz * invr;
                double u2 = 1.0 - 1.5 * (ux * ux + uy * uy + uz * uz);
                for (uint32_t q = 0u; q < 19u; q++) {
                    double cu = (double)kCx[q] * ux + (double)kCy[q] * uy +
                                (double)kCz[q] * uz;
                    double feq = kWd[q] * rho * (u2 + 3.0 * cu + 4.5 * cu * cu);
                    double fq = 3.0 * kWd[q] *
                                ((double)kCx[q] * d->fx +
                                 (double)kCy[q] * d->fy +
                                 (double)kCz[q] * d->fz);
                    f_dst[(size_t)q * n + idx] = om1 * fi[q] + om * feq + fq;
                }
            }
        }
    }
}

static void ref_sample_axis(double p, uint32_t dim, bm_cfd_bc bc, int *i0,
                            int *i1, double *fr)
{
    if (!isfinite(p)) {
        int oob = (bc == BM_CFD_BC_DIRICHLET) ? -1 : 0;
        *i0 = oob;
        *i1 = oob;
        *fr = 0.0;
        return;
    }
    if (bc == BM_CFD_BC_PERIODIC) {
        double fd = (double)dim;
        double w = (p >= -1e15 && p <= 1e15) ? (p - floor(p / fd) * fd)
                                             : fmod(p, fd);
        if (w < 0.0) w += fd;
        if (!(w >= 0.0 && w < fd)) w = 0.0;
        int k0 = (int)floor(w);
        if (k0 < 0) k0 = 0;
        if (k0 >= (int)dim) k0 = (int)dim - 1;
        *i0 = k0;
        *i1 = (k0 + 1 < (int)dim) ? (k0 + 1) : 0;
        *fr = w - (double)k0;
    } else if (bc == BM_CFD_BC_NEUMANN) {
        double hi = (double)(dim - 1u);
        double w = p < 0.0 ? 0.0 : (p > hi ? hi : p);
        int k0 = (int)floor(w);
        if (k0 >= (int)dim - 1) {
            *i0 = (int)dim - 1;
            *i1 = *i0;
            *fr = 0.0;
        } else {
            *i0 = k0;
            *i1 = k0 + 1;
            *fr = w - (double)k0;
        }
    } else {
        if (!(p >= -1.0 && p < (double)dim)) {
            *i0 = -1;
            *i1 = -1;
            *fr = 0.0;
            return;
        }
        int k0 = (int)floor(p);
        *fr = p - (double)k0;
        *i0 = (k0 >= 0 && k0 < (int)dim) ? k0 : -1;
        *i1 = (k0 + 1 >= 0 && k0 + 1 < (int)dim) ? (k0 + 1) : -1;
    }
}

static double ref_trilin(const double *a, size_t plane, uint32_t nx, int ix0,
                         int ix1, int iy0, int iy1, int iz0, int iz1, double fx,
                         double fy, double fz, double *lo_o, double *hi_o)
{
    int xs[2] = {ix0, ix1}, ys[2] = {iy0, iy1}, zs[2] = {iz0, iz1};
    double v[8];
    int m = 0;
    for (int kz = 0; kz < 2; kz++) {
        for (int ky = 0; ky < 2; ky++) {
            for (int kx = 0; kx < 2; kx++) {
                if (xs[kx] < 0 || ys[ky] < 0 || zs[kz] < 0) {
                    v[m++] = 0.0;
                } else {
                    v[m++] = a[(size_t)zs[kz] * plane + (size_t)ys[ky] * nx +
                               (size_t)xs[kx]];
                }
            }
        }
    }
    if (lo_o != NULL) {
        double lo = v[0], hi = v[0];
        for (int i = 1; i < 8; i++) {
            if (v[i] < lo) lo = v[i];
            if (v[i] > hi) hi = v[i];
        }
        *lo_o = lo;
        *hi_o = hi;
        return 0.0;
    }
    double c00 = v[0] + fx * (v[1] - v[0]);
    double c10 = v[2] + fx * (v[3] - v[2]);
    double c01 = v[4] + fx * (v[5] - v[4]);
    double c11 = v[6] + fx * (v[7] - v[6]);
    double c0 = c00 + fy * (c10 - c00);
    double c1 = c01 + fy * (c11 - c01);
    return c0 + fz * (c1 - c0);
}

static void ref_advect(const bm_cfd_advect_desc *d, const double *phi_in,
                       const double *u, double *phi_out)
{
    const uint32_t nx = d->nx, ny = d->ny, nz = d->nz, ch = d->channels;
    const size_t plane = (size_t)nx * ny, n = plane * nz;
    const double s = (double)d->dt / (double)d->h;
    double *hat = d->method == BM_CFD_ADVECT_MACCORMACK
                      ? (double *)malloc(n * ch * sizeof(double))
                      : NULL;
    double *p1_dst = hat ? hat : phi_out;
    for (uint32_t z = 0u; z < nz; z++) {
        for (uint32_t y = 0u; y < ny; y++) {
            for (uint32_t x = 0u; x < nx; x++) {
                size_t idx = (size_t)z * plane + (size_t)y * nx + x;
                int ix0, ix1, iy0, iy1, iz0, iz1;
                double fx, fy, fz;
                ref_sample_axis((double)x - s * u[idx], nx, d->bc, &ix0, &ix1, &fx);
                ref_sample_axis((double)y - s * u[n + idx], ny, d->bc, &iy0, &iy1, &fy);
                ref_sample_axis((double)z - s * u[2u * n + idx], nz, d->bc, &iz0, &iz1, &fz);
                for (uint32_t c = 0u; c < ch; c++) {
                    p1_dst[(size_t)c * n + idx] = ref_trilin(
                        phi_in + (size_t)c * n, plane, nx, ix0, ix1, iy0, iy1,
                        iz0, iz1, fx, fy, fz, NULL, NULL);
                }
            }
        }
    }
    if (hat != NULL) {
        for (uint32_t z = 0u; z < nz; z++) {
            for (uint32_t y = 0u; y < ny; y++) {
                for (uint32_t x = 0u; x < nx; x++) {
                    size_t idx = (size_t)z * plane + (size_t)y * nx + x;
                    int rx0, rx1, ry0, ry1, rz0, rz1;
                    double rfx, rfy, rfz;
                    ref_sample_axis((double)x + s * u[idx], nx, d->bc, &rx0, &rx1, &rfx);
                    ref_sample_axis((double)y + s * u[n + idx], ny, d->bc, &ry0, &ry1, &rfy);
                    ref_sample_axis((double)z + s * u[2u * n + idx], nz, d->bc, &rz0, &rz1, &rfz);
                    int fx0, fx1, fy0, fy1, fz0, fz1;
                    double ffx, ffy, ffz;
                    ref_sample_axis((double)x - s * u[idx], nx, d->bc, &fx0, &fx1, &ffx);
                    ref_sample_axis((double)y - s * u[n + idx], ny, d->bc, &fy0, &fy1, &ffy);
                    ref_sample_axis((double)z - s * u[2u * n + idx], nz, d->bc, &fz0, &fz1, &ffz);
                    for (uint32_t c = 0u; c < ch; c++) {
                        double rev = ref_trilin(hat + (size_t)c * n, plane, nx,
                                                rx0, rx1, ry0, ry1, rz0, rz1,
                                                rfx, rfy, rfz, NULL, NULL);
                        double lo = 0.0, hi = 0.0;
                        (void)ref_trilin(phi_in + (size_t)c * n, plane, nx, fx0,
                                         fx1, fy0, fy1, fz0, fz1, ffx, ffy, ffz,
                                         &lo, &hi);
                        double corr = hat[(size_t)c * n + idx] +
                                      0.5 * (phi_in[(size_t)c * n + idx] - rev);
                        if (corr < lo) corr = lo;
                        if (corr > hi) corr = hi;
                        phi_out[(size_t)c * n + idx] = corr;
                    }
                }
            }
        }
        free(hat);
    }
}

static double ref_mg_dir_ghost(bm_cfd_bc bc, uint32_t level)
{
    if (bc != BM_CFD_BC_DIRICHLET || level == 0u) return 0.0;
    double s = (double)(1u << level);
    return (s - 1.0) / (s + 1.0);
}

static double ref_mg_ld_dg(const double *p, size_t plane, uint32_t nx,
                           uint32_t ny, uint32_t nz, int x, int y, int z,
                           bm_cfd_bc bc, double dg)
{
    double scale = 1.0;
    if (bc == BM_CFD_BC_DIRICHLET) {
        if (dg == 0.0) {
            if (x < 0 || x >= (int)nx || y < 0 || y >= (int)ny || z < 0 || z >= (int)nz)
                return 0.0;
        } else {
            if (x < 0) { x = 0; scale *= -dg; } else if (x >= (int)nx) { x = (int)nx - 1; scale *= -dg; }
            if (y < 0) { y = 0; scale *= -dg; } else if (y >= (int)ny) { y = (int)ny - 1; scale *= -dg; }
            if (z < 0) { z = 0; scale *= -dg; } else if (z >= (int)nz) { z = (int)nz - 1; scale *= -dg; }
        }
    } else if (bc == BM_CFD_BC_NEUMANN) {
        if (x < 0) x = 0;
        if (x >= (int)nx) x = (int)nx - 1;
        if (y < 0) y = 0;
        if (y >= (int)ny) y = (int)ny - 1;
        if (z < 0) z = 0;
        if (z >= (int)nz) z = (int)nz - 1;
    } else {
        if (x < 0) x += (int)nx;
        if (x >= (int)nx) x -= (int)nx;
        if (y < 0) y += (int)ny;
        if (y >= (int)ny) y -= (int)ny;
        if (z < 0) z += (int)nz;
        if (z >= (int)nz) z -= (int)nz;
    }
    return scale * p[(size_t)z * plane + (size_t)y * nx + (size_t)x];
}

static double ref_mg_ld(const double *p, size_t plane, uint32_t nx, uint32_t ny,
                        uint32_t nz, int x, int y, int z, bm_cfd_bc bc)
{
    return ref_mg_ld_dg(p, plane, nx, ny, nz, x, y, z, bc, 0.0);
}

static double ref_poisson_resid_l2(const float *p, const float *rhs,
                                   uint32_t nx, uint32_t ny, uint32_t nz,
                                   double h, bm_cfd_bc bc)
{
    const size_t plane = (size_t)nx * ny, n = plane * nz;
    double *pd = (double *)malloc(n * sizeof(double));
    for (size_t i = 0u; i < n; i++) pd[i] = (double)p[i];
    const double inv_h2 = 1.0 / (h * h);
    double s2 = 0.0;
    for (uint32_t z = 0u; z < nz; z++) {
        for (uint32_t y = 0u; y < ny; y++) {
            for (uint32_t x = 0u; x < nx; x++) {
                size_t idx = (size_t)z * plane + (size_t)y * nx + x;
                double s =
                    ref_mg_ld(pd, plane, nx, ny, nz, (int)x - 1, (int)y, (int)z, bc) +
                    ref_mg_ld(pd, plane, nx, ny, nz, (int)x + 1, (int)y, (int)z, bc) +
                    ref_mg_ld(pd, plane, nx, ny, nz, (int)x, (int)y - 1, (int)z, bc) +
                    ref_mg_ld(pd, plane, nx, ny, nz, (int)x, (int)y + 1, (int)z, bc) +
                    ref_mg_ld(pd, plane, nx, ny, nz, (int)x, (int)y, (int)z - 1, bc) +
                    ref_mg_ld(pd, plane, nx, ny, nz, (int)x, (int)y, (int)z + 1, bc);
                double r = (double)rhs[idx] - (6.0 * pd[idx] - s) * inv_h2;
                s2 += r * r;
            }
        }
    }
    free(pd);
    return sqrt(s2);
}

static uint32_t ref_torus_3color(uint32_t x, uint32_t y, uint32_t z,
                                 uint32_t nx, uint32_t ny, uint32_t nz)
{
    uint32_t cx = ((nx & 1u) && x + 1u == nx) ? 2u : (x & 1u);
    uint32_t cy = ((ny & 1u) && y + 1u == ny) ? 2u : (y & 1u);
    uint32_t cz = ((nz & 1u) && z + 1u == nz) ? 2u : (z & 1u);
    return (cx + cy + cz) % 3u;
}

static void ref_rbgs_f64(double *p, const double *rhs, uint32_t nx, uint32_t ny,
                         uint32_t nz, double h, bm_cfd_bc bc, double dg,
                         uint32_t iters)
{
    const size_t plane = (size_t)nx * ny;
    const double h2 = h * h;
    const uint32_t nc =
        (bc == BM_CFD_BC_PERIODIC && ((nx | ny | nz) & 1u) != 0u) ? 3u : 2u;
    for (uint32_t it = 0u; it < iters; it++) {
        for (uint32_t col = 0u; col < nc; col++) {
            for (uint32_t z = 0u; z < nz; z++) {
                for (uint32_t y = 0u; y < ny; y++) {
                    for (uint32_t x = 0u; x < nx; x++) {
                        uint32_t mc = (nc == 3u)
                                          ? ref_torus_3color(x, y, z, nx, ny, nz)
                                          : ((x + y + z) & 1u);
                        if (mc != col) continue;
                        size_t idx = (size_t)z * plane + (size_t)y * nx + x;
                        double sum = 0.0, deg = 6.0;
                        if (bc == BM_CFD_BC_NEUMANN) {
                            int d = 0;
                            if (x > 0u)        { sum += p[idx - 1u]; d++; }
                            if (x + 1u < nx)   { sum += p[idx + 1u]; d++; }
                            if (y > 0u)        { sum += p[idx - nx]; d++; }
                            if (y + 1u < ny)   { sum += p[idx + nx]; d++; }
                            if (z > 0u)        { sum += p[idx - plane]; d++; }
                            if (z + 1u < nz)   { sum += p[idx + plane]; d++; }
                            deg = (double)d;
                        } else if (bc == BM_CFD_BC_DIRICHLET && dg > 0.0) {
                            int oob = 0;
                            if (x > 0u)        { sum += p[idx - 1u]; }    else { oob++; }
                            if (x + 1u < nx)   { sum += p[idx + 1u]; }    else { oob++; }
                            if (y > 0u)        { sum += p[idx - nx]; }    else { oob++; }
                            if (y + 1u < ny)   { sum += p[idx + nx]; }    else { oob++; }
                            if (z > 0u)        { sum += p[idx - plane]; } else { oob++; }
                            if (z + 1u < nz)   { sum += p[idx + plane]; } else { oob++; }
                            deg = 6.0 + dg * (double)oob;
                        } else {
                            sum = ref_mg_ld(p, plane, nx, ny, nz, (int)x - 1, (int)y, (int)z, bc) +
                                  ref_mg_ld(p, plane, nx, ny, nz, (int)x + 1, (int)y, (int)z, bc) +
                                  ref_mg_ld(p, plane, nx, ny, nz, (int)x, (int)y - 1, (int)z, bc) +
                                  ref_mg_ld(p, plane, nx, ny, nz, (int)x, (int)y + 1, (int)z, bc) +
                                  ref_mg_ld(p, plane, nx, ny, nz, (int)x, (int)y, (int)z - 1, bc) +
                                  ref_mg_ld(p, plane, nx, ny, nz, (int)x, (int)y, (int)z + 1, bc);
                        }
                        p[idx] = deg > 0.0 ? (sum + h2 * rhs[idx]) / deg : 0.0;
                    }
                }
            }
        }
    }
}

static void ref_poisson_mg_f64(const bm_cfd_poisson_desc *desc,
                               const double *rhs, double *p_io)
{
    uint32_t nl = bm_cfd_mg_level_count(desc->nx, desc->ny, desc->nz);
    uint32_t nx[BM_CFD_MG_MAX_LEVELS], ny[BM_CFD_MG_MAX_LEVELS],
        nz[BM_CFD_MG_MAX_LEVELS];
    double h[BM_CFD_MG_MAX_LEVELS];
    double *lp[BM_CFD_MG_MAX_LEVELS], *lrhs[BM_CFD_MG_MAX_LEVELS];
    nx[0] = desc->nx; ny[0] = desc->ny; nz[0] = desc->nz; h[0] = (double)desc->h;
    lp[0] = p_io; lrhs[0] = (double *)rhs;
    size_t n0 = (size_t)nx[0] * ny[0] * nz[0];
    double *rtmp = (double *)malloc(n0 * sizeof(double));
    for (uint32_t l = 1u; l < nl; l++) {
        nx[l] = nx[l - 1u] >> 1; ny[l] = ny[l - 1u] >> 1; nz[l] = nz[l - 1u] >> 1;
        h[l] = h[l - 1u] * 2.0;
        size_t sz = (size_t)nx[l] * ny[l] * nz[l];
        lp[l] = (double *)calloc(sz, sizeof(double));
        lrhs[l] = (double *)calloc(sz, sizeof(double));
    }
    for (uint32_t v = 0u; v < desc->n_vcycles; v++) {
        if (nl == 1u) {
            ref_rbgs_f64(lp[0], lrhs[0], nx[0], ny[0], nz[0], h[0], desc->bc,
                         0.0, desc->coarse_iters);
            continue;
        }
        for (uint32_t l = 0u; l + 1u < nl; l++) {
            const double dg = ref_mg_dir_ghost(desc->bc, l);
            ref_rbgs_f64(lp[l], lrhs[l], nx[l], ny[l], nz[l], h[l], desc->bc,
                         dg, desc->nu_pre);
            size_t fp = (size_t)nx[l] * ny[l];
            double ih2 = 1.0 / (h[l] * h[l]);
            for (uint32_t z = 0u; z < nz[l]; z++) {
                for (uint32_t y = 0u; y < ny[l]; y++) {
                    for (uint32_t x = 0u; x < nx[l]; x++) {
                        size_t idx = (size_t)z * fp + (size_t)y * nx[l] + x;
                        double s =
                            ref_mg_ld_dg(lp[l], fp, nx[l], ny[l], nz[l], (int)x - 1, (int)y, (int)z, desc->bc, dg) +
                            ref_mg_ld_dg(lp[l], fp, nx[l], ny[l], nz[l], (int)x + 1, (int)y, (int)z, desc->bc, dg) +
                            ref_mg_ld_dg(lp[l], fp, nx[l], ny[l], nz[l], (int)x, (int)y - 1, (int)z, desc->bc, dg) +
                            ref_mg_ld_dg(lp[l], fp, nx[l], ny[l], nz[l], (int)x, (int)y + 1, (int)z, desc->bc, dg) +
                            ref_mg_ld_dg(lp[l], fp, nx[l], ny[l], nz[l], (int)x, (int)y, (int)z - 1, desc->bc, dg) +
                            ref_mg_ld_dg(lp[l], fp, nx[l], ny[l], nz[l], (int)x, (int)y, (int)z + 1, desc->bc, dg);
                        rtmp[idx] = lrhs[l][idx] - (6.0 * lp[l][idx] - s) * ih2;
                    }
                }
            }
            size_t cp = (size_t)nx[l + 1u] * ny[l + 1u];
            for (uint32_t cz = 0u; cz < nz[l + 1u]; cz++) {
                for (uint32_t cy = 0u; cy < ny[l + 1u]; cy++) {
                    for (uint32_t cx = 0u; cx < nx[l + 1u]; cx++) {
                        size_t b0 = (size_t)(2u * cz) * fp + (size_t)(2u * cy) * nx[l] + (2u * cx);
                        size_t b1 = b0 + fp;
                        double s0 = rtmp[b0] + rtmp[b0 + 1u] + rtmp[b0 + nx[l]] + rtmp[b0 + nx[l] + 1u];
                        double s1 = rtmp[b1] + rtmp[b1 + 1u] + rtmp[b1 + nx[l]] + rtmp[b1 + nx[l] + 1u];
                        lrhs[l + 1u][(size_t)cz * cp + (size_t)cy * nx[l + 1u] + cx] = 0.125 * (s0 + s1);
                    }
                }
            }
            memset(lp[l + 1u], 0,
                   (size_t)nx[l + 1u] * ny[l + 1u] * nz[l + 1u] * sizeof(double));
        }
        uint32_t bot = nl - 1u;
        const double bot_dg = ref_mg_dir_ghost(desc->bc, bot);
        ref_rbgs_f64(lp[bot], lrhs[bot], nx[bot], ny[bot], nz[bot], h[bot],
                     desc->bc, bot_dg, desc->coarse_iters);
        for (uint32_t l = nl - 1u; l > 0u; l--) {
            uint32_t f = l - 1u;
            const double l_dg = ref_mg_dir_ghost(desc->bc, l);
            const double f_dg = ref_mg_dir_ghost(desc->bc, f);
            size_t fp = (size_t)nx[f] * ny[f], cp = (size_t)nx[l] * ny[l];
            for (uint32_t fz = 0u; fz < nz[f]; fz++) {
                int cz0 = (int)(fz >> 1), cz1 = cz0 + ((fz & 1u) ? 1 : -1);
                for (uint32_t fy = 0u; fy < ny[f]; fy++) {
                    int cy0 = (int)(fy >> 1), cy1 = cy0 + ((fy & 1u) ? 1 : -1);
                    for (uint32_t fx = 0u; fx < nx[f]; fx++) {
                        int cx0 = (int)(fx >> 1), cx1 = cx0 + ((fx & 1u) ? 1 : -1);
                        double v000 = ref_mg_ld_dg(lp[l], cp, nx[l], ny[l], nz[l], cx0, cy0, cz0, desc->bc, l_dg);
                        double v100 = ref_mg_ld_dg(lp[l], cp, nx[l], ny[l], nz[l], cx1, cy0, cz0, desc->bc, l_dg);
                        double v010 = ref_mg_ld_dg(lp[l], cp, nx[l], ny[l], nz[l], cx0, cy1, cz0, desc->bc, l_dg);
                        double v110 = ref_mg_ld_dg(lp[l], cp, nx[l], ny[l], nz[l], cx1, cy1, cz0, desc->bc, l_dg);
                        double v001 = ref_mg_ld_dg(lp[l], cp, nx[l], ny[l], nz[l], cx0, cy0, cz1, desc->bc, l_dg);
                        double v101 = ref_mg_ld_dg(lp[l], cp, nx[l], ny[l], nz[l], cx1, cy0, cz1, desc->bc, l_dg);
                        double v011 = ref_mg_ld_dg(lp[l], cp, nx[l], ny[l], nz[l], cx0, cy1, cz1, desc->bc, l_dg);
                        double v111 = ref_mg_ld_dg(lp[l], cp, nx[l], ny[l], nz[l], cx1, cy1, cz1, desc->bc, l_dg);
                        double c00 = 0.75 * v000 + 0.25 * v100;
                        double c10 = 0.75 * v010 + 0.25 * v110;
                        double c01 = 0.75 * v001 + 0.25 * v101;
                        double c11 = 0.75 * v011 + 0.25 * v111;
                        double c0  = 0.75 * c00  + 0.25 * c10;
                        double c1  = 0.75 * c01  + 0.25 * c11;
                        lp[f][(size_t)fz * fp + (size_t)fy * nx[f] + fx] += 0.75 * c0 + 0.25 * c1;
                    }
                }
            }
            ref_rbgs_f64(lp[f], lrhs[f], nx[f], ny[f], nz[f], h[f], desc->bc,
                         f_dg, desc->nu_post);
        }
    }
    free(rtmp);
    for (uint32_t l = 1u; l < nl; l++) {
        free(lp[l]);
        free(lrhs[l]);
    }
}

static void ref_div_f64(const bm_cfd_proj_desc *d, const double *u, double *out)
{
    const size_t plane = (size_t)d->nx * d->ny, n = plane * d->nz;
    const double coef = (double)d->scale / (2.0 * (double)d->h);
    for (uint32_t z = 0u; z < d->nz; z++) {
        for (uint32_t y = 0u; y < d->ny; y++) {
            for (uint32_t x = 0u; x < d->nx; x++) {
                double dx = ref_mg_ld(u, plane, d->nx, d->ny, d->nz, (int)x + 1, (int)y, (int)z, d->bc) -
                            ref_mg_ld(u, plane, d->nx, d->ny, d->nz, (int)x - 1, (int)y, (int)z, d->bc);
                double dy = ref_mg_ld(u + n, plane, d->nx, d->ny, d->nz, (int)x, (int)y + 1, (int)z, d->bc) -
                            ref_mg_ld(u + n, plane, d->nx, d->ny, d->nz, (int)x, (int)y - 1, (int)z, d->bc);
                double dz = ref_mg_ld(u + 2u * n, plane, d->nx, d->ny, d->nz, (int)x, (int)y, (int)z + 1, d->bc) -
                            ref_mg_ld(u + 2u * n, plane, d->nx, d->ny, d->nz, (int)x, (int)y, (int)z - 1, d->bc);
                out[(size_t)z * plane + (size_t)y * d->nx + x] =
                    coef * (dx + dy + dz);
            }
        }
    }
}

static void ref_project_f64(const bm_cfd_proj_desc *d, const double *u_in,
                            const double *p, double *u_out)
{
    const size_t plane = (size_t)d->nx * d->ny, n = plane * d->nz;
    const double coef = (double)d->scale / (2.0 * (double)d->h);
    for (uint32_t z = 0u; z < d->nz; z++) {
        for (uint32_t y = 0u; y < d->ny; y++) {
            for (uint32_t x = 0u; x < d->nx; x++) {
                size_t idx = (size_t)z * plane + (size_t)y * d->nx + x;
                double gx = ref_mg_ld(p, plane, d->nx, d->ny, d->nz, (int)x + 1, (int)y, (int)z, d->bc) -
                            ref_mg_ld(p, plane, d->nx, d->ny, d->nz, (int)x - 1, (int)y, (int)z, d->bc);
                double gy = ref_mg_ld(p, plane, d->nx, d->ny, d->nz, (int)x, (int)y + 1, (int)z, d->bc) -
                            ref_mg_ld(p, plane, d->nx, d->ny, d->nz, (int)x, (int)y - 1, (int)z, d->bc);
                double gz = ref_mg_ld(p, plane, d->nx, d->ny, d->nz, (int)x, (int)y, (int)z + 1, d->bc) -
                            ref_mg_ld(p, plane, d->nx, d->ny, d->nz, (int)x, (int)y, (int)z - 1, d->bc);
                u_out[idx] = u_in[idx] - coef * gx;
                u_out[n + idx] = u_in[n + idx] - coef * gy;
                u_out[2u * n + idx] = u_in[2u * n + idx] - coef * gz;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Non-HW CPU Tests
// ---------------------------------------------------------------------------

static void test_validation(void)
{
    bm_cfd_params bad_p = {BM_CFD_MAX_THREADS + 1u, 0u};
    CHECK(bm_cfd_params_check(&bad_p) == BM_ERR_RANGE, "bad threads");
    bm_cfd_params bad_f = {0u, 1u};
    CHECK(bm_cfd_params_check(&bad_f) == BM_ERR_ARG, "bad flags");
    CHECK(bm_cfd_params_check(NULL) == BM_OK, "null params");

    bm_cfd_lbm_desc lbm = {8u, 8u, 8u, 1u, 1.0f, 0.0f, 0.0f, 0.0f};
    CHECK(bm_cfd_lbm_desc_check(&lbm) == BM_OK, "valid lbm");
    CHECK(bm_cfd_lbm_pop_bytes(&lbm) == 8u * 8u * 8u * 19u * 4u, "lbm bytes");
    CHECK(bm_cfd_lbm_result_is_b(1u) == 1 && bm_cfd_lbm_result_is_b(4u) == 0,
          "result_is_b");
    lbm.omega = 0.0f;
    CHECK(bm_cfd_lbm_desc_check(&lbm) == BM_ERR_ARG, "omega=0");
    lbm.omega = 2.0f;
    CHECK(bm_cfd_lbm_desc_check(&lbm) == BM_ERR_ARG, "omega=2");
    lbm.omega = 1.0f;
    lbm.n_steps = 0u;
    CHECK(bm_cfd_lbm_desc_check(&lbm) == BM_ERR_RANGE, "n_steps=0");
    lbm.n_steps = 1u;
    lbm.nx = 4096u; lbm.ny = 4096u; lbm.nz = 4096u;
    CHECK(bm_cfd_lbm_desc_check(&lbm) == BM_ERR_RANGE, "lbm overflow");

    bm_cfd_advect_desc adv = {8u, 8u, 8u, 2u, 0.1f, 1.0f,
                              BM_CFD_ADVECT_SEMI_LAGRANGIAN, BM_CFD_BC_PERIODIC};
    CHECK(bm_cfd_advect_desc_check(&adv) == BM_ERR_ARG, "adv ch=2");
    adv.channels = 3u; adv.h = 0.0f;
    CHECK(bm_cfd_advect_desc_check(&adv) == BM_ERR_RANGE, "adv h=0");

    bm_cfd_poisson_desc poi = {16u, 16u, 16u, 1.0f, BM_CFD_BC_DIRICHLET, 2u, 2u, 2u, 24u};
    CHECK(bm_cfd_poisson_desc_check(&poi) == BM_OK, "valid poisson");
    CHECK(bm_cfd_mg_level_count(64u, 64u, 64u) == 5u, "mg levels 64^3");
    CHECK(bm_cfd_mg_level_count(12u, 12u, 12u) == 2u, "mg levels 12^3");
    CHECK(bm_cfd_mg_level_count(9u, 11u, 13u) == 1u, "mg levels odd");
    poi.nx = 1u;
    CHECK(bm_cfd_poisson_desc_check(&poi) == BM_ERR_RANGE, "poi nx=1");

    bm_cfd_proj_desc prj = {8u, 8u, 8u, 1.0f, 0.1f, BM_CFD_BC_NEUMANN};
    CHECK(bm_cfd_proj_desc_check(&prj) == BM_OK, "valid proj");
    prj.h = -1.0f;
    CHECK(bm_cfd_proj_desc_check(&prj) == BM_ERR_RANGE, "proj h<0");

    bm_cfd_ns_desc ns = {16u, 16u, 16u, 0.05f, 1.0f, 0.0f, 0u,
                         BM_CFD_ADVECT_MACCORMACK, BM_CFD_BC_PERIODIC,
                         2u, 2u, 2u, 16u, 0u};
    CHECK(bm_cfd_ns_desc_check(&ns) == BM_OK, "valid ns");
    ns.dt = 0.0f;
    CHECK(bm_cfd_ns_desc_check(&ns) == BM_ERR_RANGE, "ns dt=0");
    ns.dt = 0.05f; ns.nu = -0.1f;
    CHECK(bm_cfd_ns_desc_check(&ns) == BM_ERR_RANGE, "ns nu<0");

    // Overlap rejection checks
    float buf[19 * 64];
    memset(buf, 0, sizeof buf);
    bm_cfd_lbm_desc l4 = {4u, 4u, 4u, 1u, 1.0f, 0.0f, 0.0f, 0.0f};
    CHECK(bm_cpu_cfd_lbm_d3q19_step_f32(&l4, buf, buf, NULL, NULL) == BM_ERR_ARG,
          "lbm overlap");
    CHECK(bm_cpu_cfd_poisson_mg_f32(
              &(bm_cfd_poisson_desc){4u, 4u, 4u, 1.0f, BM_CFD_BC_DIRICHLET, 1u, 1u, 1u, 8u},
              buf, buf, NULL) == BM_ERR_ARG,
          "poisson overlap");
    CHECK(bm_cpu_cfd_advect_f32(
              &(bm_cfd_advect_desc){4u, 4u, 4u, 3u, 0.1f, 1.0f,
                                    BM_CFD_ADVECT_SEMI_LAGRANGIAN, BM_CFD_BC_PERIODIC},
              buf, buf, buf, NULL) == BM_ERR_ARG,
          "advect out overlap");
}

static void test_cpu_lbm_physics_and_parity(void)
{
    // 1. Odd non-cubic grid with solid obstacles & body force: pure-double parity + exact mass conservation
    const uint32_t dims[2][3] = {{13u, 15u, 17u}, {16u, 12u, 10u}};
    for (int di = 0; di < 2; di++) {
        bm_cfd_lbm_desc d = {dims[di][0], dims[di][1], dims[di][2], 4u, 1.15f,
                             2e-4f, -1e-4f, 1.5e-4f};
        const size_t n = (size_t)d.nx * d.ny * d.nz;
        float *rho0 = (float *)malloc(n * sizeof(float));
        float *u0 = (float *)malloc(n * 3u * sizeof(float));
        uint8_t *solid = (uint8_t *)calloc(n, 1u);
        float *fa = (float *)malloc(n * 19u * sizeof(float));
        float *fb = (float *)malloc(n * 19u * sizeof(float));
        float *rho1 = (float *)malloc(n * sizeof(float));
        float *u1 = (float *)malloc(n * 3u * sizeof(float));
        double *ra = (double *)malloc(n * 19u * sizeof(double));
        double *rb = (double *)malloc(n * 19u * sizeof(double));

        uint64_t rng = 0x113001ull + (uint64_t)di;
        for (size_t i = 0u; i < n; i++) {
            rho0[i] = (float)(1.0 + 0.05 * rand_unit(&rng));
            u0[i] = (float)(0.04 * rand_unit(&rng));
            u0[n + i] = (float)(0.04 * rand_unit(&rng));
            u0[2u * n + i] = (float)(0.04 * rand_unit(&rng));
            if ((splitmix64(&rng) % 11u) == 0u) solid[i] = 1u;
        }
        CHECK(bm_cpu_cfd_lbm_d3q19_init_f32(&d, rho0, u0, solid, fa, NULL) == BM_OK,
              "lbm init");
        ref_lbm_init(&d, rho0, u0, solid, ra);
        CHECK(max_abs_f32_f64(fa, ra, n * 19u) < 2e-6, "lbm init parity");

        // Identity check init -> macro
        CHECK(bm_cpu_cfd_lbm_d3q19_macro_f32(&d, fa, solid, rho1, u1, NULL) == BM_OK,
              "lbm macro init");
        double mass0 = 0.0;
        for (size_t i = 0u; i < n; i++) {
            if (solid[i]) {
                CHECK(rho1[i] == 0.0f && u1[i] == 0.0f, "solid zero macro");
            } else {
                mass0 += (double)rho1[i];
                CHECK(fabs((double)rho1[i] - (double)rho0[i]) < 2e-5, "rho identity");
                CHECK(fabs((double)u1[i] - (double)u0[i]) < 2e-5, "ux identity");
            }
        }

        // 4 steps parity vs pure double
        CHECK(bm_cpu_cfd_lbm_d3q19_step_f32(&d, fa, fb, solid, NULL) == BM_OK,
              "lbm 4-step");
        for (uint32_t s = 0u; s < d.n_steps; s++) {
            if ((s & 1u) == 0u) ref_lbm_step(&d, ra, rb, solid);
            else ref_lbm_step(&d, rb, ra, solid);
        }
        double err = max_abs_f32_f64(fa, ra, n * 19u);
        CHECK(err < 2e-5, "lbm 4-step bounce-back parity err=%g", err);

        // Run 16 more steps (total 20) and verify exact mass conservation
        d.n_steps = 16u;
        CHECK(bm_cpu_cfd_lbm_d3q19_step_f32(&d, fa, fb, solid, NULL) == BM_OK,
              "lbm 16-step");
        CHECK(bm_cpu_cfd_lbm_d3q19_macro_f32(&d, fa, solid, rho1, u1, NULL) == BM_OK,
              "lbm macro 20");
        double mass20 = 0.0;
        for (size_t i = 0u; i < n; i++) {
            if (!solid[i]) mass20 += (double)rho1[i];
        }
        double rel_mass = fabs(mass20 - mass0) / mass0;
        CHECK(rel_mass < 5e-6, "lbm mass conservation rel=%g", rel_mass);

        free(rho0); free(u0); free(solid); free(fa); free(fb);
        free(rho1); free(u1); free(ra); free(rb);
    }

    // 2. Poiseuille channel flow: solid walls at y=0 & y=ny-1, body force fx
    {
        const uint32_t nx = 8u, ny = 16u, nz = 4u;
        const size_t n = (size_t)nx * ny * nz;
        const float fx = 1e-4f, omega = 1.0f;
        bm_cfd_lbm_desc d = {nx, ny, nz, 1000u, omega, fx, 0.0f, 0.0f};
        float *rho = (float *)malloc(n * sizeof(float));
        float *u = (float *)calloc(n * 3u, sizeof(float));
        uint8_t *solid = (uint8_t *)calloc(n, 1u);
        float *fa = (float *)malloc(n * 19u * sizeof(float));
        float *fb = (float *)malloc(n * 19u * sizeof(float));
        for (uint32_t z = 0u; z < nz; z++) {
            for (uint32_t y = 0u; y < ny; y++) {
                for (uint32_t x = 0u; x < nx; x++) {
                    size_t idx = ((size_t)z * ny + y) * nx + x;
                    rho[idx] = 1.0f;
                    if (y == 0u || y == ny - 1u) solid[idx] = 1u;
                }
            }
        }
        CHECK(bm_cpu_cfd_lbm_d3q19_init_f32(&d, rho, u, solid, fa, NULL) == BM_OK,
              "poiseuille init");
        CHECK(bm_cpu_cfd_lbm_d3q19_step_f32(&d, fa, fb, solid, NULL) == BM_OK,
              "poiseuille 1000 steps");
        CHECK(bm_cpu_cfd_lbm_d3q19_macro_f32(&d, fa, solid, rho, u, NULL) == BM_OK,
              "poiseuille macro");

        const double nu = (1.0 / (double)omega - 0.5) / 3.0;
        const double H = (double)(ny - 2u);
        double num = 0.0, den = 0.0;
        for (uint32_t y = 1u; y < ny - 1u; y++) {
            // Post-collision velocity minus 0.5*fx/rho = physical mid-step velocity
            double u_got = (double)u[(size_t)y * nx + 2u] - 0.5 * (double)fx;
            double u_sym = (double)u[(size_t)(ny - 1u - y) * nx + 2u] - 0.5 * (double)fx;
            CHECK(fabs(u_got - u_sym) < 1e-5, "poiseuille symmetry y=%u", y);
            double yc = (double)y - 0.5;
            double u_ana = ((double)fx / (2.0 * nu)) * yc * (H - yc);
            double diff = u_got - u_ana;
            num += diff * diff;
            den += u_ana * u_ana;
        }
        double rel_err = sqrt(num / den);
        CHECK(rel_err < 0.03, "poiseuille analytical parabola rel_l2=%g", rel_err);
        CHECK(u[(size_t)(ny / 2u) * nx] > u[(size_t)1u * nx] * 3.0f,
              "poiseuille peak at centerline");
        free(rho); free(u); free(solid); free(fa); free(fb);
    }
}

static void test_cpu_advect(void)
{
    // 1. Parity against pure-double across SL & MacCormack, C=1 & C=3, all 3 BCs, odd dims
    const uint32_t nx = 11u, ny = 13u, nz = 15u;
    const size_t n = (size_t)nx * ny * nz;
    float *phi = (float *)malloc(n * 3u * sizeof(float));
    float *u = (float *)malloc(n * 3u * sizeof(float));
    float *out = (float *)malloc(n * 3u * sizeof(float));
    double *phi_d = (double *)malloc(n * 3u * sizeof(double));
    double *u_d = (double *)malloc(n * 3u * sizeof(double));
    double *ref_d = (double *)malloc(n * 3u * sizeof(double));

    uint64_t rng = 0x113AD1ull;
    for (size_t i = 0u; i < n * 3u; i++) {
        phi[i] = (float)rand_unit(&rng);
        u[i] = (float)(1.3 * rand_unit(&rng));
        phi_d[i] = (double)phi[i];
        u_d[i] = (double)u[i];
    }
    const bm_cfd_bc bcs[3] = {BM_CFD_BC_DIRICHLET, BM_CFD_BC_NEUMANN,
                              BM_CFD_BC_PERIODIC};
    for (int bi = 0; bi < 3; bi++) {
        for (int mi = 0; mi < 2; mi++) {
            for (uint32_t ch = 1u; ch <= 3u; ch += 2u) {
                bm_cfd_advect_desc d = {nx, ny, nz, ch, 0.35f, 0.7f,
                                        (bm_cfd_advect_method)mi, bcs[bi]};
                CHECK(bm_cpu_cfd_advect_f32(&d, phi, u, out, NULL) == BM_OK,
                      "cpu advect bc=%d m=%d ch=%u", bi, mi, ch);
                ref_advect(&d, phi_d, u_d, ref_d);
                double err = max_abs_f32_f64(out, ref_d, n * ch);
                CHECK(err < 2e-5, "advect parity bc=%d m=%d ch=%u err=%g",
                      bi, mi, ch, err);
            }
        }
    }

    // 2. MacCormack boundedness (zero overshoot on sharp box discontinuity)
    const uint32_t bx = 16u, by = 16u, bz = 16u;
    const size_t bn = (size_t)bx * by * bz;
    float *q0 = (float *)calloc(bn, sizeof(float));
    float *q1 = (float *)calloc(bn, sizeof(float));
    float *ub = (float *)malloc(bn * 3u * sizeof(float));
    for (uint32_t z = 0u; z < bz; z++) {
        for (uint32_t y = 0u; y < by; y++) {
            for (uint32_t x = 0u; x < bx; x++) {
                size_t idx = ((size_t)z * by + y) * bx + x;
                q0[idx] = (x >= 4u && x < 10u && y >= 4u && y < 10u &&
                           z >= 4u && z < 10u)
                              ? 1.0f
                              : 0.0f;
                ub[idx] = 0.65f;
                ub[bn + idx] = -0.45f;
                ub[2u * bn + idx] = 0.35f;
            }
        }
    }
    bm_cfd_advect_desc md = {bx, by, bz, 1u, 1.0f, 1.0f,
                             BM_CFD_ADVECT_MACCORMACK, BM_CFD_BC_PERIODIC};
    for (int step = 0; step < 5; step++) {
        CHECK(bm_cpu_cfd_advect_f32(&md, q0, ub, q1, NULL) == BM_OK,
              "mc bound step");
        for (size_t i = 0u; i < bn; i++) {
            CHECK(q1[i] >= -1e-6f && q1[i] <= 1.0f + 1e-6f,
                  "mc overshoot q1[%zu]=%g", i, q1[i]);
        }
        memcpy(q0, q1, bn * sizeof(float));
    }

    // 3. Extreme-velocity advection (|p| >> INT_MAX: u = +-1e12f, +-1e35f)
    //    must stay finite, bounded, and free of float-to-int cast UB on pow2 & odd grids.
    {
        const uint32_t edims[2][3] = {{8u, 8u, 8u}, {7u, 9u, 11u}};
        const float uvals[4] = {1e12f, -1e12f, 1e35f, -1e35f};
        for (int gi = 0; gi < 2; gi++) {
            const uint32_t ex = edims[gi][0], ey = edims[gi][1], ez = edims[gi][2];
            const size_t en = (size_t)ex * ey * ez;
            float *ephi = (float *)malloc(en * sizeof(float));
            float *eu = (float *)malloc(en * 3u * sizeof(float));
            float *eout = (float *)malloc(en * sizeof(float));
            for (size_t i = 0u; i < en; i++) {
                ephi[i] = (float)(i & 15u) * 0.0625f;
                eu[i] = uvals[i & 3u];
                eu[en + i] = uvals[(i + 1u) & 3u];
                eu[2u * en + i] = uvals[(i + 2u) & 3u];
            }
            for (int bi = 0; bi < 3; bi++) {
                for (int mi = 0; mi < 2; mi++) {
                    bm_cfd_advect_desc ed = {ex, ey, ez, 1u, 1.0f, 1.0f,
                                             (bm_cfd_advect_method)mi, bcs[bi]};
                    CHECK(bm_cpu_cfd_advect_f32(&ed, ephi, eu, eout, NULL) == BM_OK,
                          "cpu extreme advect g=%d bc=%d m=%d", gi, bi, mi);
                    for (size_t i = 0u; i < en; i++) {
                        CHECK(isfinite(eout[i]) && eout[i] >= -1e-5f &&
                                  eout[i] <= 1.0f + 1e-5f,
                              "cpu extreme advect bound g=%d bc=%d m=%d v=%g",
                              gi, bi, mi, eout[i]);
                    }
                }
            }
            free(ephi); free(eu); free(eout);
        }
    }

    free(q0); free(q1); free(ub);
    free(phi); free(u); free(out); free(phi_d); free(u_d); free(ref_d);
}

static void test_cpu_poisson_mg(void)
{
    // 1. Exact analytical 3D Dirichlet sinusoidal eigenmode + O(1) contraction
    const uint32_t sizes[2] = {16u, 32u};
    for (int si = 0; si < 2; si++) {
        const uint32_t N = sizes[si];
        const size_t n = (size_t)N * N * N;
        const float h = 1.0f / (float)(N + 1u);
        double *exact = (double *)malloc(n * sizeof(double));
        float *rhs = (float *)malloc(n * sizeof(float));
        float *p = (float *)calloc(n, sizeof(float));
        const double s1 = sin(kPi / (2.0 * (double)(N + 1u)));
        const double lambda = (12.0 / ((double)h * (double)h)) * s1 * s1;
        for (uint32_t z = 0u; z < N; z++) {
            double sz = sin(kPi * (double)(z + 1u) / (double)(N + 1u));
            for (uint32_t y = 0u; y < N; y++) {
                double sy = sin(kPi * (double)(y + 1u) / (double)(N + 1u));
                for (uint32_t x = 0u; x < N; x++) {
                    double sx = sin(kPi * (double)(x + 1u) / (double)(N + 1u));
                    size_t idx = ((size_t)z * N + y) * N + x;
                    exact[idx] = sx * sy * sz;
                    rhs[idx] = (float)(lambda * exact[idx]);
                }
            }
        }
        double r_prev = ref_poisson_resid_l2(p, rhs, N, N, N, (double)h,
                                             BM_CFD_BC_DIRICHLET);
        const double r0 = r_prev;
        bm_cfd_poisson_desc d = {N, N, N, h, BM_CFD_BC_DIRICHLET, 1u, 2u, 2u, 24u};
        for (int cyc = 0; cyc < 6; cyc++) {
            CHECK(bm_cpu_cfd_poisson_mg_f32(&d, rhs, p, NULL) == BM_OK,
                  "mg dirichlet N=%u cyc=%d", N, cyc);
            double r_cur = ref_poisson_resid_l2(p, rhs, N, N, N, (double)h,
                                                BM_CFD_BC_DIRICHLET);
            if (cyc < 4) {
                CHECK(r_cur / r_prev < 0.25,
                      "mg O(1) contraction N=%u cyc=%d ratio=%g", N, cyc,
                      r_cur / r_prev);
            }
            r_prev = r_cur;
        }
        double rel_res = r_prev / r0;
        double rel_sol = rel_l2_f32_f64(p, exact, n);
        CHECK(rel_res < 1e-4, "mg dirichlet N=%u rel_res=%g", N, rel_res);
        CHECK(rel_sol < 1e-4, "mg dirichlet N=%u rel_sol=%g", N, rel_sol);
        free(exact); free(rhs); free(p);
    }

    // 2. Neumann & Periodic analytical eigenmodes + pure-double V-cycle parity (including odd grid)
    {
        const uint32_t N = 16u;
        const size_t n = (size_t)N * N * N;
        const float h = 1.0f / (float)N;
        float *rhs = (float *)malloc(n * sizeof(float));
        float *p = (float *)calloc(n, sizeof(float));
        double *rhs_d = (double *)malloc(n * sizeof(double));
        double *p_d = (double *)calloc(n, sizeof(double));
        const double s1 = sin(kPi / (2.0 * (double)N));
        const double lambda = (12.0 / ((double)h * (double)h)) * s1 * s1;
        for (uint32_t z = 0u; z < N; z++) {
            double cz = cos(kPi * ((double)z + 0.5) / (double)N);
            for (uint32_t y = 0u; y < N; y++) {
                double cy = cos(kPi * ((double)y + 0.5) / (double)N);
                for (uint32_t x = 0u; x < N; x++) {
                    double cx = cos(kPi * ((double)x + 0.5) / (double)N);
                    size_t idx = ((size_t)z * N + y) * N + x;
                    rhs[idx] = (float)(lambda * cx * cy * cz);
                    rhs_d[idx] = (double)rhs[idx];
                }
            }
        }
        double r0 = ref_poisson_resid_l2(p, rhs, N, N, N, (double)h, BM_CFD_BC_NEUMANN);
        bm_cfd_poisson_desc dn = {N, N, N, h, BM_CFD_BC_NEUMANN, 6u, 2u, 2u, 24u};
        CHECK(bm_cpu_cfd_poisson_mg_f32(&dn, rhs, p, NULL) == BM_OK, "mg neumann");
        ref_poisson_mg_f64(&dn, rhs_d, p_d);
        double r6 = ref_poisson_resid_l2(p, rhs, N, N, N, (double)h, BM_CFD_BC_NEUMANN);
        CHECK(r6 / r0 < 1e-4, "mg neumann residual contraction %g", r6 / r0);
        CHECK(rel_l2_f32_f64(p, p_d, n) < 2e-5, "mg neumann double parity");

        // Periodic eigenmode
        memset(p, 0, n * sizeof(float));
        memset(p_d, 0, n * sizeof(double));
        const double sp = sin(kPi / (double)N);
        const double lamp = (12.0 / ((double)h * (double)h)) * sp * sp;
        for (uint32_t z = 0u; z < N; z++) {
            double cz = cos(2.0 * kPi * (double)z / (double)N);
            for (uint32_t y = 0u; y < N; y++) {
                double cy = cos(2.0 * kPi * (double)y / (double)N);
                for (uint32_t x = 0u; x < N; x++) {
                    double sx = sin(2.0 * kPi * (double)x / (double)N);
                    size_t idx = ((size_t)z * N + y) * N + x;
                    rhs[idx] = (float)(lamp * sx * cy * cz);
                    rhs_d[idx] = (double)rhs[idx];
                }
            }
        }
        double rp0 = ref_poisson_resid_l2(p, rhs, N, N, N, (double)h, BM_CFD_BC_PERIODIC);
        bm_cfd_poisson_desc dp = {N, N, N, h, BM_CFD_BC_PERIODIC, 6u, 2u, 2u, 24u};
        CHECK(bm_cpu_cfd_poisson_mg_f32(&dp, rhs, p, NULL) == BM_OK, "mg periodic");
        ref_poisson_mg_f64(&dp, rhs_d, p_d);
        double rp6 = ref_poisson_resid_l2(p, rhs, N, N, N, (double)h, BM_CFD_BC_PERIODIC);
        CHECK(rp6 / rp0 < 1e-4, "mg periodic residual contraction %g", rp6 / rp0);
        CHECK(rel_l2_f32_f64(p, p_d, n) < 2e-5, "mg periodic double parity");

        free(rhs); free(p); free(rhs_d); free(p_d);
    }

    // 3. Odd non-cubic grid (single-level RBGS fallback) vs pure double
    {
        const uint32_t nx = 9u, ny = 11u, nz = 13u;
        const size_t n = (size_t)nx * ny * nz;
        float *rhs = (float *)malloc(n * sizeof(float));
        float *p = (float *)calloc(n, sizeof(float));
        double *rhs_d = (double *)malloc(n * sizeof(double));
        double *p_d = (double *)calloc(n, sizeof(double));
        uint64_t rng = 0x113911ull;
        for (size_t i = 0u; i < n; i++) {
            rhs[i] = (float)rand_unit(&rng);
            rhs_d[i] = (double)rhs[i];
        }
        bm_cfd_poisson_desc dod = {nx, ny, nz, 0.25f, BM_CFD_BC_DIRICHLET, 2u, 2u, 2u, 12u};
        CHECK(bm_cpu_cfd_poisson_mg_f32(&dod, rhs, p, NULL) == BM_OK, "mg odd");
        ref_poisson_mg_f64(&dod, rhs_d, p_d);
        CHECK(rel_l2_f32_f64(p, p_d, n) < 2e-5, "mg odd double parity");

        // Odd periodic 3-color torus Gauss-Seidel vs pure double
        memset(p, 0, n * sizeof(float));
        memset(p_d, 0, n * sizeof(double));
        bm_cfd_poisson_desc dop = {nx, ny, nz, 0.25f, BM_CFD_BC_PERIODIC, 2u, 2u, 2u, 12u};
        CHECK(bm_cpu_cfd_poisson_mg_f32(&dop, rhs, p, NULL) == BM_OK, "mg odd periodic");
        ref_poisson_mg_f64(&dop, rhs_d, p_d);
        CHECK(rel_l2_f32_f64(p, p_d, n) < 2e-5, "mg odd periodic double parity");
        free(rhs); free(p); free(rhs_d); free(p_d);
    }
}

static void test_cpu_ns_projection(void)
{
    // Verify divergence-free projection: ||div(u_proj)||_2 << ||div(u_raw)||_2
    const uint32_t N = 32u;
    const size_t n = (size_t)N * N * N;
    const float h = 1.0f / (float)N;
    const float dt = 0.02f;
    float *u_raw = (float *)malloc(n * 3u * sizeof(float));
    float *u_proj = (float *)malloc(n * 3u * sizeof(float));
    float *p = (float *)calloc(n, sizeof(float));
    float *div_raw = (float *)malloc(n * sizeof(float));
    float *div_proj = (float *)malloc(n * sizeof(float));

    // Smooth compressible velocity field u = curl(psi) + grad(phi) on periodic 32^3
    for (uint32_t z = 0u; z < N; z++) {
        double zz = 2.0 * kPi * (double)z / (double)N;
        for (uint32_t y = 0u; y < N; y++) {
            double yy = 2.0 * kPi * (double)y / (double)N;
            for (uint32_t x = 0u; x < N; x++) {
                double xx = 2.0 * kPi * (double)x / (double)N;
                size_t idx = ((size_t)z * N + y) * N + x;
                // Divergence-free Taylor-Green + large irrotational grad(sin(x)sin(y)sin(z))
                u_raw[idx] = (float)(sin(xx) * cos(yy) * cos(zz) +
                                     0.8 * cos(xx) * sin(yy) * sin(zz));
                u_raw[n + idx] = (float)(-cos(xx) * sin(yy) * cos(zz) +
                                         0.8 * sin(xx) * cos(yy) * sin(zz));
                u_raw[2u * n + idx] = (float)(0.8 * sin(xx) * sin(yy) * cos(zz));
            }
        }
    }

    bm_cfd_proj_desc dd = {N, N, N, h, 1.0f, BM_CFD_BC_PERIODIC};
    CHECK(bm_cpu_cfd_divergence_f32(&dd, u_raw, div_raw, NULL) == BM_OK, "div raw");
    double d_raw = 0.0;
    for (size_t i = 0u; i < n; i++) d_raw += (double)div_raw[i] * div_raw[i];
    d_raw = sqrt(d_raw);
    CHECK(d_raw > 10.0, "u_raw has large divergence (%g)", d_raw);

    // Pure Chorin projection: rhs = -div(u)/dt -> MG Poisson -> project
    bm_cfd_proj_desc drhs = {N, N, N, h, -1.0f / dt, BM_CFD_BC_PERIODIC};
    CHECK(bm_cpu_cfd_divergence_f32(&drhs, u_raw, div_proj, NULL) == BM_OK, "div rhs");
    bm_cfd_poisson_desc pd = {N, N, N, h, BM_CFD_BC_PERIODIC, 6u, 2u, 2u, 24u};
    CHECK(bm_cpu_cfd_poisson_mg_f32(&pd, div_proj, p, NULL) == BM_OK, "mg proj");
    bm_cfd_proj_desc prd = {N, N, N, h, dt, BM_CFD_BC_PERIODIC};
    CHECK(bm_cpu_cfd_project_f32(&prd, u_raw, p, u_proj, NULL) == BM_OK, "project");
    CHECK(bm_cpu_cfd_divergence_f32(&dd, u_proj, div_proj, NULL) == BM_OK, "div proj");
    double d_proj = 0.0;
    for (size_t i = 0u; i < n; i++) d_proj += (double)div_proj[i] * div_proj[i];
    d_proj = sqrt(d_proj);
    CHECK(d_proj / d_raw < 0.02, "Chorin projection div ratio=%g (raw=%g proj=%g)",
          d_proj / d_raw, d_raw, d_proj);

    // Full NS step (with MacCormack + viscous diffusion) also enforces divergence-free u_out
    bm_cfd_ns_desc nsd = {N, N, N, dt, h, 1e-3f, 4u, BM_CFD_ADVECT_MACCORMACK,
                          BM_CFD_BC_PERIODIC, 4u, 2u, 2u, 24u, 0u};
    CHECK(bm_cpu_cfd_ns_step_f32(&nsd, u_raw, u_proj, p, NULL) == BM_OK, "ns step");
    CHECK(bm_cpu_cfd_divergence_f32(&dd, u_proj, div_proj, NULL) == BM_OK, "div ns");
    double d_ns = 0.0;
    for (size_t i = 0u; i < n; i++) d_ns += (double)div_proj[i] * div_proj[i];
    d_ns = sqrt(d_ns);
    CHECK(d_ns / d_raw < 0.03, "NS step div ratio=%g", d_ns / d_raw);

    // Pure-double parity for div & project (including in-place project)
    double *ud = (double *)malloc(n * 3u * sizeof(double));
    double *pd_ref = (double *)malloc(n * sizeof(double));
    double *div_ref = (double *)malloc(n * sizeof(double));
    double *up_ref = (double *)malloc(n * 3u * sizeof(double));
    for (size_t i = 0u; i < n * 3u; i++) ud[i] = (double)u_raw[i];
    for (size_t i = 0u; i < n; i++) pd_ref[i] = (double)p[i];
    ref_div_f64(&dd, ud, div_ref);
    CHECK(rel_l2_f32_f64(div_raw, div_ref, n) < 1e-5, "div double parity");
    memcpy(u_proj, u_raw, n * 3u * sizeof(float));
    CHECK(bm_cpu_cfd_project_f32(&prd, u_proj, p, u_proj, NULL) == BM_OK,
          "project inplace");
    ref_project_f64(&prd, ud, pd_ref, up_ref);
    CHECK(rel_l2_f32_f64(u_proj, up_ref, n * 3u) < 1e-5, "project double parity");

    free(ud); free(pd_ref); free(div_ref); free(up_ref);
    free(u_raw); free(u_proj); free(p); free(div_raw); free(div_proj);
}

typedef struct cpu_tsan_arg {
    int tid;
    int fails;
} cpu_tsan_arg;

static void *cpu_tsan_thread(void *arg)
{
    cpu_tsan_arg *a = (cpu_tsan_arg *)arg;
    const uint32_t N = 16u;
    const size_t n = (size_t)N * N * N;
    bm_cfd_params prm = {2u, 0u};
    float *fa = (float *)malloc(n * 19u * sizeof(float));
    float *fb = (float *)malloc(n * 19u * sizeof(float));
    float *rho = (float *)malloc(n * sizeof(float));
    float *u = (float *)malloc(n * 3u * sizeof(float));
    float *u2 = (float *)malloc(n * 3u * sizeof(float));
    float *p = (float *)calloc(n, sizeof(float));
    for (size_t i = 0u; i < n; i++) {
        rho[i] = 1.0f + 0.01f * (float)(i & 7u);
        u[i] = 0.02f * (float)(a->tid + 1);
        u[n + i] = -0.01f;
        u[2u * n + i] = 0.015f;
    }
    bm_cfd_lbm_desc ld = {N, N, N, 2u, 1.1f, 1e-4f, 0.0f, 0.0f};
    bm_cfd_ns_desc nd = {N, N, N, 0.05f, 1.0f / (float)N, 1e-3f, 2u,
                         BM_CFD_ADVECT_MACCORMACK, BM_CFD_BC_PERIODIC,
                         2u, 1u, 1u, 8u, 0u};
    for (int it = 0; it < 3; it++) {
        if (bm_cpu_cfd_lbm_d3q19_init_f32(&ld, rho, u, NULL, fa, &prm) != BM_OK ||
            bm_cpu_cfd_lbm_d3q19_step_f32(&ld, fa, fb, NULL, &prm) != BM_OK ||
            bm_cpu_cfd_lbm_d3q19_macro_f32(&ld, fa, NULL, rho, u2, &prm) != BM_OK ||
            bm_cpu_cfd_ns_step_f32(&nd, u, u2, p, &prm) != BM_OK) {
            a->fails++;
        }
    }
    free(fa); free(fb); free(rho); free(u); free(u2); free(p);
    return NULL;
}

static void test_cpu_tsan_stress(void)
{
    pthread_t th[4];
    cpu_tsan_arg args[4];
    for (int i = 0; i < 4; i++) {
        args[i].tid = i;
        args[i].fails = 0;
        CHECK(pthread_create(&th[i], NULL, cpu_tsan_thread, &args[i]) == 0,
              "create cpu thread %d", i);
    }
    for (int i = 0; i < 4; i++) {
        pthread_join(th[i], NULL);
        CHECK(args[i].fails == 0, "cpu tsan thread %d fails=%d", i, args[i].fails);
    }
}

// ---------------------------------------------------------------------------
// Hardware Metal GPU, HETERO, AUTO, _encode Canary, Private, & TSan Tests
// ---------------------------------------------------------------------------

static id<MTLBuffer> make_shared(id<MTLDevice> dev, size_t bytes)
{
    return [dev newBufferWithLength:bytes > 0u ? bytes : 16u
                            options:MTLResourceStorageModeShared];
}

static id<MTLBuffer> make_priv(id<MTLDevice> dev, size_t bytes)
{
    return [dev newBufferWithLength:bytes > 0u ? bytes : 16u
                            options:MTLResourceStorageModePrivate];
}

static void blit_copy(id<MTLCommandQueue> q, id<MTLBuffer> src,
                      id<MTLBuffer> dst, size_t bytes)
{
    id<MTLCommandBuffer> cb = [q commandBuffer];
    id<MTLBlitCommandEncoder> b = [cb blitCommandEncoder];
    [b copyFromBuffer:src sourceOffset:0 toBuffer:dst destinationOffset:0 size:bytes];
    [b endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
}

static void check_canary_buf(id<MTLBuffer> buf, size_t off, size_t doc_bytes,
                             const char *label)
{
    const uint8_t *p = (const uint8_t *)buf.contents;
    for (size_t i = 0u; i < off; i++) {
        if (p[i] != 0xA5u) {
            CHECK(0, "%s leading canary corrupted at byte %zu (got 0x%02x)",
                  label, i, p[i]);
            return;
        }
    }
    for (size_t i = off + doc_bytes; i < buf.length; i++) {
        if (p[i] != 0xA5u) {
            CHECK(0, "%s trailing canary corrupted at byte %zu (got 0x%02x)",
                  label, i, p[i]);
            return;
        }
    }
}

static void test_hw_parity_and_extreme_splits(id<MTLDevice> dev,
                                              id<MTLCommandQueue> q)
{
    bm_gpu_cfd *eng_gpu = NULL, *eng_het = NULL, *eng_auto = NULL, *eng_cpu = NULL;
    char msg[256] = {0};
    CHECK(bm_gpu_cfd_create((__bridge void *)dev, (__bridge void *)q, BM_CFD_GPU,
                            &eng_gpu, msg, sizeof msg) == BM_OK, "create gpu: %s", msg);
    CHECK(bm_gpu_cfd_create((__bridge void *)dev, (__bridge void *)q, BM_CFD_HETERO,
                            &eng_het, msg, sizeof msg) == BM_OK, "create het: %s", msg);
    CHECK(bm_gpu_cfd_create((__bridge void *)dev, (__bridge void *)q, BM_CFD_AUTO,
                            &eng_auto, msg, sizeof msg) == BM_OK, "create auto: %s", msg);
    CHECK(bm_gpu_cfd_create((__bridge void *)dev, (__bridge void *)q, BM_CFD_CPU,
                            &eng_cpu, msg, sizeof msg) == BM_OK, "create cpu: %s", msg);
    if (!eng_gpu || !eng_het || !eng_auto || !eng_cpu) return;

    // set_split validation
    CHECK(bm_gpu_cfd_set_split(eng_het, -0.1f) == BM_ERR_ARG, "split <0");
    CHECK(bm_gpu_cfd_set_split(eng_het, 1.0f) == BM_ERR_ARG, "split >=1");
    CHECK(bm_gpu_cfd_set_split(eng_het, NAN) == BM_ERR_ARG, "split nan");
    CHECK(bm_gpu_cfd_set_split(eng_het, INFINITY) == BM_ERR_ARG, "split inf");

    // Test both aligned even grid (32x24x16) and odd multi-plane grid (17x19x23)
    const uint32_t grids[2][3] = {{32u, 24u, 16u}, {17u, 19u, 23u}};
    const float splits[3] = {0.01f, 0.99f, 0.0f};
    bm_gpu_cfd *engs[4] = {eng_cpu, eng_gpu, eng_het, eng_auto};

    for (int gi = 0; gi < 2; gi++) {
        const uint32_t nx = grids[gi][0], ny = grids[gi][1], nz = grids[gi][2];
        const size_t n = (size_t)nx * ny * nz;
        id<MTLBuffer> rho_b = make_shared(dev, n * sizeof(float));
        id<MTLBuffer> u_b = make_shared(dev, n * 3u * sizeof(float));
        id<MTLBuffer> solid_b = make_shared(dev, n);
        id<MTLBuffer> fa_b = make_shared(dev, n * 19u * sizeof(float));
        id<MTLBuffer> fb_b = make_shared(dev, n * 19u * sizeof(float));
        id<MTLBuffer> rho_o = make_shared(dev, n * sizeof(float));
        id<MTLBuffer> u_o = make_shared(dev, n * 3u * sizeof(float));
        id<MTLBuffer> rhs_b = make_shared(dev, n * sizeof(float));
        id<MTLBuffer> p_b = make_shared(dev, n * sizeof(float));

        uint64_t rng = 0x511300ull + (uint64_t)gi;
        float *rp = (float *)rho_b.contents, *up = (float *)u_b.contents;
        uint8_t *sp = (uint8_t *)solid_b.contents;
        float *rhsp = (float *)rhs_b.contents;
        for (size_t i = 0u; i < n; i++) {
            rp[i] = (float)(1.0 + 0.04 * rand_unit(&rng));
            up[i] = (float)(0.05 * rand_unit(&rng));
            up[n + i] = (float)(0.05 * rand_unit(&rng));
            up[2u * n + i] = (float)(0.05 * rand_unit(&rng));
            sp[i] = ((splitmix64(&rng) % 13u) == 0u) ? 1u : 0u;
            rhsp[i] = (float)rand_unit(&rng);
        }

        // CPU references
        bm_cfd_lbm_desc ld = {nx, ny, nz, 1u, 1.2f, 1e-4f, -2e-4f, 5e-5f};
        float *ref_fa = (float *)malloc(n * 19u * sizeof(float));
        float *ref_fb = (float *)malloc(n * 19u * sizeof(float));
        float *ref_rho = (float *)malloc(n * sizeof(float));
        float *ref_u = (float *)malloc(n * 3u * sizeof(float));
        CHECK(bm_cpu_cfd_lbm_d3q19_init_f32(&ld, rp, up, sp, ref_fa, NULL) == BM_OK, "ref lbm init");
        CHECK(bm_cpu_cfd_lbm_d3q19_step_f32(&ld, ref_fa, ref_fb, sp, NULL) == BM_OK, "ref lbm step1");
        CHECK(bm_cpu_cfd_lbm_d3q19_macro_f32(&ld, ref_fb, sp, ref_rho, ref_u, NULL) == BM_OK, "ref lbm macro");

        bm_cfd_advect_desc ad = {nx, ny, nz, 3u, 0.25f, 0.5f,
                                 BM_CFD_ADVECT_MACCORMACK, BM_CFD_BC_PERIODIC};
        float *ref_adv = (float *)malloc(n * 3u * sizeof(float));
        CHECK(bm_cpu_cfd_advect_f32(&ad, up, up, ref_adv, NULL) == BM_OK, "ref adv mc");

        bm_cfd_proj_desc dd = {nx, ny, nz, 0.5f, -4.0f, BM_CFD_BC_NEUMANN};
        float *ref_div = (float *)malloc(n * sizeof(float));
        CHECK(bm_cpu_cfd_divergence_f32(&dd, up, ref_div, NULL) == BM_OK, "ref div");

        bm_cfd_proj_desc prd = {nx, ny, nz, 0.5f, 0.25f, BM_CFD_BC_NEUMANN};
        float *ref_prj = (float *)malloc(n * 3u * sizeof(float));
        CHECK(bm_cpu_cfd_project_f32(&prd, up, rhsp, ref_prj, NULL) == BM_OK, "ref proj");

        bm_cfd_poisson_desc pd = {nx, ny, nz, 0.25f,
                                  gi == 0 ? BM_CFD_BC_DIRICHLET : BM_CFD_BC_PERIODIC,
                                  2u, 2u, 2u, 16u};
        float *ref_p = (float *)calloc(n, sizeof(float));
        CHECK(bm_cpu_cfd_poisson_mg_f32(&pd, rhsp, ref_p, NULL) == BM_OK, "ref poi");

        bm_cfd_ns_desc nsd = {nx, ny, nz, 0.05f, 0.5f, 1e-3f, 2u,
                              BM_CFD_ADVECT_MACCORMACK, BM_CFD_BC_NEUMANN,
                              2u, 2u, 2u, 12u, 0u};
        float *ref_ns_u = (float *)malloc(n * 3u * sizeof(float));
        float *ref_ns_p = (float *)calloc(n, sizeof(float));
        CHECK(bm_cpu_cfd_ns_step_f32(&nsd, up, ref_ns_u, ref_ns_p, NULL) == BM_OK, "ref ns");

        for (int ei = 0; ei < 4; ei++) {
            const int n_sp = (ei == 2) ? 3 : 1;
            for (int si = 0; si < n_sp; si++) {
                if (ei == 2) {
                    CHECK(bm_gpu_cfd_set_split(eng_het, splits[si]) == BM_OK, "set split");
                }
                bm_cfd_info info;
                memset(fa_b.contents, 0, fa_b.length);
                memset(fb_b.contents, 0, fb_b.length);
                CHECK(bm_gpu_cfd_lbm_d3q19_init_f32(engs[ei], &ld, (__bridge void *)rho_b,
                                                    (__bridge void *)u_b, (__bridge void *)solid_b,
                                                    (__bridge void *)fa_b, NULL, &info) == BM_OK,
                      "hw lbm init g=%d e=%d s=%d", gi, ei, si);
                CHECK(max_abs_f32_f32((float *)fa_b.contents, ref_fa, n * 19u) < 2e-6,
                      "hw lbm init parity g=%d e=%d s=%d", gi, ei, si);

                CHECK(bm_gpu_cfd_lbm_d3q19_step_f32(engs[ei], &ld, (__bridge void *)fa_b,
                                                    (__bridge void *)fb_b, (__bridge void *)solid_b,
                                                    NULL, NULL) == BM_OK,
                      "hw lbm step g=%d e=%d s=%d", gi, ei, si);
                CHECK(max_abs_f32_f32((float *)fb_b.contents, ref_fb, n * 19u) < 2e-5,
                      "hw lbm step parity g=%d e=%d s=%d", gi, ei, si);

                CHECK(bm_gpu_cfd_lbm_d3q19_macro_f32(engs[ei], &ld, (__bridge void *)fb_b,
                                                     (__bridge void *)solid_b,
                                                     (__bridge void *)rho_o, (__bridge void *)u_o,
                                                     NULL, NULL) == BM_OK,
                      "hw lbm macro");
                CHECK(max_abs_f32_f32((float *)rho_o.contents, ref_rho, n) < 2e-5, "hw macro rho");
                CHECK(max_abs_f32_f32((float *)u_o.contents, ref_u, n * 3u) < 2e-5, "hw macro u");

                // MacCormack advection
                CHECK(bm_gpu_cfd_advect_f32(engs[ei], &ad, (__bridge void *)u_b,
                                            (__bridge void *)u_b, (__bridge void *)u_o,
                                            NULL, NULL) == BM_OK, "hw adv mc");
                CHECK(max_abs_f32_f32((float *)u_o.contents, ref_adv, n * 3u) < 2e-5,
                      "hw adv mc parity g=%d e=%d s=%d", gi, ei, si);

                // Divergence
                CHECK(bm_gpu_cfd_divergence_f32(engs[ei], &dd, (__bridge void *)u_b,
                                                (__bridge void *)rho_o, NULL, NULL) == BM_OK,
                      "hw div");
                CHECK(max_abs_f32_f32((float *)rho_o.contents, ref_div, n) < 2e-5,
                      "hw div parity g=%d e=%d s=%d", gi, ei, si);

                // Project (both out-of-place and in-place)
                CHECK(bm_gpu_cfd_project_f32(engs[ei], &prd, (__bridge void *)u_b,
                                             (__bridge void *)rhs_b, (__bridge void *)u_o,
                                             NULL, NULL) == BM_OK, "hw proj");
                CHECK(max_abs_f32_f32((float *)u_o.contents, ref_prj, n * 3u) < 2e-5,
                      "hw proj parity g=%d e=%d s=%d", gi, ei, si);
                memcpy(u_o.contents, u_b.contents, n * 3u * sizeof(float));
                CHECK(bm_gpu_cfd_project_f32(engs[ei], &prd, (__bridge void *)u_o,
                                             (__bridge void *)rhs_b, (__bridge void *)u_o,
                                             NULL, NULL) == BM_OK, "hw proj inplace");
                CHECK(max_abs_f32_f32((float *)u_o.contents, ref_prj, n * 3u) < 2e-5,
                      "hw proj inplace parity g=%d e=%d s=%d", gi, ei, si);

                // Poisson MG (exercises TG coarse on 32x24x16 and non-TG coarse on 17x19x23 = 7429 > 1024!)
                memset(p_b.contents, 0, n * sizeof(float));
                CHECK(bm_gpu_cfd_poisson_mg_f32(engs[ei], &pd, (__bridge void *)rhs_b,
                                                (__bridge void *)p_b, NULL, NULL) == BM_OK,
                      "hw poisson");
                CHECK(max_abs_f32_f32((float *)p_b.contents, ref_p, n) < 2e-5,
                      "hw poisson parity g=%d e=%d", gi, ei);

                // Full NS step
                memset(p_b.contents, 0, n * sizeof(float));
                CHECK(bm_gpu_cfd_ns_step_f32(engs[ei], &nsd, (__bridge void *)u_b,
                                             (__bridge void *)u_o, (__bridge void *)p_b,
                                             NULL, NULL) == BM_OK, "hw ns step");
                CHECK(max_abs_f32_f32((float *)u_o.contents, ref_ns_u, n * 3u) < 3e-5,
                      "hw ns u parity g=%d e=%d", gi, ei);
                CHECK(max_abs_f32_f32((float *)p_b.contents, ref_ns_p, n) < 3e-5,
                      "hw ns p parity g=%d e=%d", gi, ei);
            }
        }

        // Also test multi-step LBM (n_steps = 4, fluid-only fast path) GPU vs HETERO vs CPU
        bm_cfd_lbm_desc ld4 = {nx, ny, nz, 4u, 1.1f, 2e-4f, 0.0f, -1e-4f};
        CHECK(bm_cpu_cfd_lbm_d3q19_init_f32(&ld4, rp, up, NULL, ref_fa, NULL) == BM_OK, "ref4 init");
        memcpy(fa_b.contents, ref_fa, n * 19u * sizeof(float));
        CHECK(bm_cpu_cfd_lbm_d3q19_step_f32(&ld4, ref_fa, ref_fb, NULL, NULL) == BM_OK, "ref4 step");
        CHECK(bm_gpu_cfd_lbm_d3q19_step_f32(eng_gpu, &ld4, (__bridge void *)fa_b,
                                            (__bridge void *)fb_b, NULL, NULL, NULL) == BM_OK,
              "gpu 4-step");
        CHECK(max_abs_f32_f32((float *)fa_b.contents, ref_fa, n * 19u) < 2e-5,
              "gpu 4-step parity");

        // Extreme-velocity advection parity (GPU vs CPU on |u| = 1e12f, 1e35f)
        {
            const float uvals[4] = {1e12f, -1e12f, 1e35f, -1e35f};
            id<MTLBuffer> eu_b = make_shared(dev, n * 3u * sizeof(float));
            float *eup = (float *)eu_b.contents;
            for (size_t i = 0u; i < n; i++) {
                eup[i] = uvals[i & 3u];
                eup[n + i] = uvals[(i + 1u) & 3u];
                eup[2u * n + i] = uvals[(i + 2u) & 3u];
            }
            const bm_cfd_bc ebcs[3] = {BM_CFD_BC_DIRICHLET, BM_CFD_BC_NEUMANN,
                                       BM_CFD_BC_PERIODIC};
            for (int bi = 0; bi < 3; bi++) {
                bm_cfd_advect_desc ead = {nx, ny, nz, 1u, 1.0f, 1.0f,
                                          BM_CFD_ADVECT_MACCORMACK, ebcs[bi]};
                CHECK(bm_cpu_cfd_advect_f32(&ead, rp, eup, ref_rho, NULL) == BM_OK,
                      "ref extreme advect");
                CHECK(bm_gpu_cfd_advect_f32(eng_gpu, &ead, (__bridge void *)rho_b,
                                            (__bridge void *)eu_b, (__bridge void *)rho_o,
                                            NULL, NULL) == BM_OK,
                      "gpu extreme advect");
                CHECK(max_abs_f32_f32((float *)rho_o.contents, ref_rho, n) < 1e-5,
                      "gpu extreme advect parity g=%d bc=%d", gi, bi);
            }
        }

        free(ref_fa); free(ref_fb); free(ref_rho); free(ref_u);
        free(ref_adv); free(ref_div); free(ref_prj); free(ref_p);
        free(ref_ns_u); free(ref_ns_p);
    }

    bm_gpu_cfd_free(eng_gpu);
    bm_gpu_cfd_free(eng_het);
    bm_gpu_cfd_free(eng_auto);
    bm_gpu_cfd_free(eng_cpu);
}

static void test_hw_single_cb_encode_canaries(id<MTLDevice> dev,
                                              id<MTLCommandQueue> q)
{
    bm_gpu_cfd *gpu = NULL;
    char msg[256] = {0};
    CHECK(bm_gpu_cfd_create((__bridge void *)dev, (__bridge void *)q, BM_CFD_GPU,
                            &gpu, msg, sizeof msg) == BM_OK, "create gpu: %s", msg);
    if (!gpu) return;

    const uint32_t nx = 16u, ny = 12u, nz = 12u;
    const size_t n = (size_t)nx * ny * nz;
    const size_t f_off = 36u; // non-zero 4-byte aligned offset
    const size_t s_off = 37u; // intentionally odd 1-byte offset for solid!
    const size_t tail = 40u;
    const size_t r_bytes = n * sizeof(float);
    const size_t u_bytes = n * 3u * sizeof(float);
    const size_t q_bytes = n * 19u * sizeof(float);

    id<MTLBuffer> rho_in = make_shared(dev, f_off + r_bytes + tail);
    id<MTLBuffer> u_in = make_shared(dev, f_off + u_bytes + tail);
    id<MTLBuffer> solid_b = make_shared(dev, s_off + n + tail);
    id<MTLBuffer> fa_b = make_shared(dev, f_off + q_bytes + tail);
    id<MTLBuffer> fb_b = make_shared(dev, f_off + q_bytes + tail);
    id<MTLBuffer> rho_out = make_shared(dev, f_off + r_bytes + tail);
    id<MTLBuffer> u_mac = make_shared(dev, f_off + u_bytes + tail);
    id<MTLBuffer> adv_sl_o = make_shared(dev, f_off + u_bytes + tail);
    id<MTLBuffer> adv_mc_o = make_shared(dev, f_off + u_bytes + tail);
    id<MTLBuffer> div_o = make_shared(dev, f_off + r_bytes + tail);
    id<MTLBuffer> poi_p = make_shared(dev, f_off + r_bytes + tail);
    id<MTLBuffer> prj_u = make_shared(dev, f_off + u_bytes + tail);
    id<MTLBuffer> ns_u = make_shared(dev, f_off + u_bytes + tail);
    id<MTLBuffer> ns_p = make_shared(dev, f_off + r_bytes + tail);

    id<MTLBuffer> all[] = {rho_in, u_in, solid_b, fa_b, fb_b, rho_out, u_mac,
                           adv_sl_o, adv_mc_o, div_o, poi_p, prj_u, ns_u, ns_p};
    for (size_t i = 0u; i < sizeof(all) / sizeof(all[0]); i++) {
        memset(all[i].contents, 0xA5, all[i].length);
    }

    float *rp = (float *)((uint8_t *)rho_in.contents + f_off);
    float *up = (float *)((uint8_t *)u_in.contents + f_off);
    uint8_t *sp = (uint8_t *)solid_b.contents + s_off;
    float *pp = (float *)((uint8_t *)poi_p.contents + f_off);
    uint64_t rng = 0xCA1130ull;
    for (size_t i = 0u; i < n; i++) {
        rp[i] = (float)(1.0 + 0.03 * rand_unit(&rng));
        up[i] = (float)(0.06 * rand_unit(&rng));
        up[n + i] = (float)(0.06 * rand_unit(&rng));
        up[2u * n + i] = (float)(0.06 * rand_unit(&rng));
        sp[i] = ((splitmix64(&rng) % 17u) == 0u) ? 1u : 0u;
        pp[i] = 0.0f;
    }

    bm_cfd_lbm_desc ld = {nx, ny, nz, 2u, 1.15f, 1e-4f, 0.0f, 0.0f};
    bm_cfd_advect_desc ad_sl = {nx, ny, nz, 3u, 0.2f, 0.5f,
                                BM_CFD_ADVECT_SEMI_LAGRANGIAN, BM_CFD_BC_PERIODIC};
    bm_cfd_advect_desc ad_mc = {nx, ny, nz, 3u, 0.2f, 0.5f,
                                BM_CFD_ADVECT_MACCORMACK, BM_CFD_BC_PERIODIC};
    bm_cfd_proj_desc dd = {nx, ny, nz, 0.5f, -5.0f, BM_CFD_BC_NEUMANN};
    bm_cfd_poisson_desc pd = {nx, ny, nz, 0.5f, BM_CFD_BC_NEUMANN, 2u, 2u, 2u, 16u};
    bm_cfd_proj_desc prd = {nx, ny, nz, 0.5f, 0.2f, BM_CFD_BC_NEUMANN};
    bm_cfd_ns_desc nsd = {nx, ny, nz, 0.1f, 0.5f, 1e-3f, 2u,
                          BM_CFD_ADVECT_MACCORMACK, BM_CFD_BC_NEUMANN,
                          2u, 2u, 2u, 16u, 0u};

    // Chain ALL 8 public _encode APIs inside ONE MTLCommandBuffer!
    id<MTLCommandBuffer> cb = [q commandBuffer];
    void *cbp = (__bridge void *)cb;
    CHECK(bm_gpu_cfd_lbm_d3q19_init_f32_encode(gpu, cbp, &ld, (__bridge void *)rho_in, f_off,
                                               (__bridge void *)u_in, f_off, (__bridge void *)solid_b,
                                               s_off, (__bridge void *)fa_b, f_off) == BM_OK, "enc lbm_init");
    CHECK(bm_gpu_cfd_lbm_d3q19_step_f32_encode(gpu, cbp, &ld, (__bridge void *)fa_b, f_off,
                                               (__bridge void *)fb_b, f_off, (__bridge void *)solid_b,
                                               s_off) == BM_OK, "enc lbm_step");
    CHECK(bm_gpu_cfd_lbm_d3q19_macro_f32_encode(gpu, cbp, &ld, (__bridge void *)fa_b, f_off,
                                                (__bridge void *)solid_b, s_off, (__bridge void *)rho_out,
                                                f_off, (__bridge void *)u_mac, f_off) == BM_OK, "enc lbm_macro");
    CHECK(bm_gpu_cfd_advect_f32_encode(gpu, cbp, &ad_sl, (__bridge void *)u_in, f_off,
                                       (__bridge void *)u_in, f_off, (__bridge void *)adv_sl_o,
                                       f_off) == BM_OK, "enc adv_sl");
    CHECK(bm_gpu_cfd_advect_f32_encode(gpu, cbp, &ad_mc, (__bridge void *)u_in, f_off,
                                       (__bridge void *)u_in, f_off, (__bridge void *)adv_mc_o,
                                       f_off) == BM_OK, "enc adv_mc");
    CHECK(bm_gpu_cfd_divergence_f32_encode(gpu, cbp, &dd, (__bridge void *)adv_mc_o, f_off,
                                           (__bridge void *)div_o, f_off) == BM_OK, "enc div");
    CHECK(bm_gpu_cfd_poisson_mg_f32_encode(gpu, cbp, &pd, (__bridge void *)div_o, f_off,
                                           (__bridge void *)poi_p, f_off) == BM_OK, "enc poi");
    CHECK(bm_gpu_cfd_project_f32_encode(gpu, cbp, &prd, (__bridge void *)adv_mc_o, f_off,
                                        (__bridge void *)poi_p, f_off, (__bridge void *)prj_u,
                                        f_off) == BM_OK, "enc proj");
    CHECK(bm_gpu_cfd_ns_step_f32_encode(gpu, cbp, &nsd, (__bridge void *)u_in, f_off,
                                        (__bridge void *)ns_u, f_off, (__bridge void *)ns_p,
                                        f_off) == BM_OK, "enc ns");
    [cb commit];
    [cb waitUntilCompleted];
    CHECK(cb.status == MTLCommandBufferStatusCompleted, "single-CB status");

    // Verify 0xA5 guard canaries on EVERY output buffer right at off + documented_bytes
    check_canary_buf(fa_b, f_off, q_bytes, "fa_b");
    check_canary_buf(fb_b, f_off, q_bytes, "fb_b");
    check_canary_buf(rho_out, f_off, r_bytes, "rho_out");
    check_canary_buf(u_mac, f_off, u_bytes, "u_mac");
    check_canary_buf(adv_sl_o, f_off, u_bytes, "adv_sl_o");
    check_canary_buf(adv_mc_o, f_off, u_bytes, "adv_mc_o");
    check_canary_buf(div_o, f_off, r_bytes, "div_o");
    check_canary_buf(poi_p, f_off, r_bytes, "poi_p");
    check_canary_buf(prj_u, f_off, u_bytes, "prj_u");
    check_canary_buf(ns_u, f_off, u_bytes, "ns_u");
    check_canary_buf(ns_p, f_off, r_bytes, "ns_p");

    // Verify exact CPU parity of chained outputs
    float *c_fa = (float *)malloc(q_bytes);
    float *c_fb = (float *)malloc(q_bytes);
    float *c_rho = (float *)malloc(r_bytes);
    float *c_um = (float *)malloc(u_bytes);
    float *c_mc = (float *)malloc(u_bytes);
    float *c_div = (float *)malloc(r_bytes);
    float *c_p = (float *)calloc(n, sizeof(float));
    float *c_prj = (float *)malloc(u_bytes);
    float *c_nsu = (float *)malloc(u_bytes);
    float *c_nsp = (float *)calloc(n, sizeof(float));

    CHECK(bm_cpu_cfd_lbm_d3q19_init_f32(&ld, rp, up, sp, c_fa, NULL) == BM_OK, "c lbm init");
    CHECK(bm_cpu_cfd_lbm_d3q19_step_f32(&ld, c_fa, c_fb, sp, NULL) == BM_OK, "c lbm step");
    CHECK(bm_cpu_cfd_lbm_d3q19_macro_f32(&ld, c_fa, sp, c_rho, c_um, NULL) == BM_OK, "c macro");
    CHECK(bm_cpu_cfd_advect_f32(&ad_mc, up, up, c_mc, NULL) == BM_OK, "c adv_mc");
    CHECK(bm_cpu_cfd_divergence_f32(&dd, c_mc, c_div, NULL) == BM_OK, "c div");
    CHECK(bm_cpu_cfd_poisson_mg_f32(&pd, c_div, c_p, NULL) == BM_OK, "c poi");
    CHECK(bm_cpu_cfd_project_f32(&prd, c_mc, c_p, c_prj, NULL) == BM_OK, "c prj");
    CHECK(bm_cpu_cfd_ns_step_f32(&nsd, up, c_nsu, c_nsp, NULL) == BM_OK, "c ns");

    CHECK(max_abs_f32_f32((float *)((uint8_t *)rho_out.contents + f_off), c_rho, n) < 2e-5, "chain rho");
    CHECK(max_abs_f32_f32((float *)((uint8_t *)u_mac.contents + f_off), c_um, n * 3u) < 2e-5, "chain um");
    CHECK(max_abs_f32_f32((float *)((uint8_t *)prj_u.contents + f_off), c_prj, n * 3u) < 3e-5, "chain prj");
    CHECK(max_abs_f32_f32((float *)((uint8_t *)ns_u.contents + f_off), c_nsu, n * 3u) < 3e-5, "chain nsu");
    CHECK(max_abs_f32_f32((float *)((uint8_t *)ns_p.contents + f_off), c_nsp, n) < 3e-5, "chain nsp");

    free(c_fa); free(c_fb); free(c_rho); free(c_um); free(c_mc);
    free(c_div); free(c_p); free(c_prj); free(c_nsu); free(c_nsp);
    bm_gpu_cfd_free(gpu);
}

static void test_hw_private_buffer_matrix(id<MTLDevice> dev,
                                          id<MTLCommandQueue> q)
{
    bm_gpu_cfd *eng_cpu = NULL, *eng_het = NULL, *eng_gpu = NULL, *eng_auto = NULL;
    char msg[256] = {0};
    CHECK(bm_gpu_cfd_create((__bridge void *)dev, (__bridge void *)q, BM_CFD_CPU, &eng_cpu, msg, sizeof msg) == BM_OK, "cpu");
    CHECK(bm_gpu_cfd_create((__bridge void *)dev, (__bridge void *)q, BM_CFD_HETERO, &eng_het, msg, sizeof msg) == BM_OK, "het");
    CHECK(bm_gpu_cfd_create((__bridge void *)dev, (__bridge void *)q, BM_CFD_GPU, &eng_gpu, msg, sizeof msg) == BM_OK, "gpu");
    CHECK(bm_gpu_cfd_create((__bridge void *)dev, (__bridge void *)q, BM_CFD_AUTO, &eng_auto, msg, sizeof msg) == BM_OK, "auto");
    if (!eng_cpu || !eng_het || !eng_gpu || !eng_auto) return;

    const uint32_t N = 8u;
    const size_t n = (size_t)N * N * N;
    const size_t r_bytes = n * sizeof(float);
    const size_t u_bytes = n * 3u * sizeof(float);
    const size_t q_bytes = n * 19u * sizeof(float);

    id<MTLBuffer> sh_r = make_shared(dev, r_bytes), pv_r = make_priv(dev, r_bytes);
    id<MTLBuffer> sh_u = make_shared(dev, u_bytes), pv_u = make_priv(dev, u_bytes);
    id<MTLBuffer> sh_s = make_shared(dev, n),       pv_s = make_priv(dev, n);
    id<MTLBuffer> sh_fa = make_shared(dev, q_bytes), pv_fa = make_priv(dev, q_bytes);
    id<MTLBuffer> sh_fb = make_shared(dev, q_bytes), pv_fb = make_priv(dev, q_bytes);
    id<MTLBuffer> sh_o1 = make_shared(dev, r_bytes), pv_o1 = make_priv(dev, r_bytes);
    id<MTLBuffer> sh_o3 = make_shared(dev, u_bytes), pv_o3 = make_priv(dev, u_bytes);
    id<MTLBuffer> readback = make_shared(dev, u_bytes);

    for (size_t i = 0u; i < n; i++) {
        ((float *)sh_r.contents)[i] = 1.0f;
        ((float *)sh_u.contents)[i] = 0.02f;
        ((float *)sh_u.contents)[n + i] = -0.01f;
        ((float *)sh_u.contents)[2u * n + i] = 0.015f;
        ((uint8_t *)sh_s.contents)[i] = (i == 0u) ? 1u : 0u;
    }
    blit_copy(q, sh_r, pv_r, r_bytes);
    blit_copy(q, sh_u, pv_u, u_bytes);
    blit_copy(q, sh_s, pv_s, n);

    bm_cfd_lbm_desc ld = {N, N, N, 1u, 1.0f, 0.0f, 0.0f, 0.0f};
    bm_cfd_advect_desc ad = {N, N, N, 3u, 0.1f, 1.0f, BM_CFD_ADVECT_MACCORMACK, BM_CFD_BC_PERIODIC};
    bm_cfd_poisson_desc pd = {N, N, N, 1.0f, BM_CFD_BC_DIRICHLET, 1u, 1u, 1u, 8u};
    bm_cfd_proj_desc dd = {N, N, N, 1.0f, 1.0f, BM_CFD_BC_NEUMANN};
    bm_cfd_ns_desc nsd = {N, N, N, 0.1f, 1.0f, 0.0f, 0u, BM_CFD_ADVECT_SEMI_LAGRANGIAN,
                          BM_CFD_BC_NEUMANN, 1u, 1u, 1u, 8u, 0u};

    bm_gpu_cfd *rej[2] = {eng_cpu, eng_het};
    bm_gpu_cfd *acc[2] = {eng_gpu, eng_auto};

    // 1. lbm_init: 4 slots (rho, u, solid, f_out)
    for (int slot = 0; slot < 4; slot++) {
        void *a0 = (__bridge void *)(slot == 0 ? pv_r : sh_r);
        void *a1 = (__bridge void *)(slot == 1 ? pv_u : sh_u);
        void *a2 = (__bridge void *)(slot == 2 ? pv_s : sh_s);
        void *a3 = (__bridge void *)(slot == 3 ? pv_fa : sh_fa);
        for (int r = 0; r < 2; r++)
            CHECK(bm_gpu_cfd_lbm_d3q19_init_f32(rej[r], &ld, a0, a1, a2, a3, NULL, NULL) == BM_ERR_ARG,
                  "priv lbm_init rej r=%d slot=%d", r, slot);
        for (int a = 0; a < 2; a++)
            CHECK(bm_gpu_cfd_lbm_d3q19_init_f32(acc[a], &ld, a0, a1, a2, a3, NULL, NULL) == BM_OK,
                  "priv lbm_init acc a=%d slot=%d", a, slot);
    }
    // Populate sh_fa & pv_fa cleanly
    CHECK(bm_gpu_cfd_lbm_d3q19_init_f32(eng_gpu, &ld, (__bridge void *)pv_r, (__bridge void *)pv_u,
                                        (__bridge void *)pv_s, (__bridge void *)pv_fa, NULL, NULL) == BM_OK, "pv init");
    blit_copy(q, pv_fa, sh_fa, q_bytes);

    // 2. lbm_step: 3 slots (f_a, f_b, solid)
    for (int slot = 0; slot < 3; slot++) {
        void *a0 = (__bridge void *)(slot == 0 ? pv_fa : sh_fa);
        void *a1 = (__bridge void *)(slot == 1 ? pv_fb : sh_fb);
        void *a2 = (__bridge void *)(slot == 2 ? pv_s : sh_s);
        for (int r = 0; r < 2; r++)
            CHECK(bm_gpu_cfd_lbm_d3q19_step_f32(rej[r], &ld, a0, a1, a2, NULL, NULL) == BM_ERR_ARG,
                  "priv lbm_step rej r=%d slot=%d", r, slot);
        for (int a = 0; a < 2; a++)
            CHECK(bm_gpu_cfd_lbm_d3q19_step_f32(acc[a], &ld, a0, a1, a2, NULL, NULL) == BM_OK,
                  "priv lbm_step acc a=%d slot=%d", a, slot);
    }

    // 3. lbm_macro: 4 slots (f, solid, rho_out, u_out)
    for (int slot = 0; slot < 4; slot++) {
        void *a0 = (__bridge void *)(slot == 0 ? pv_fa : sh_fa);
        void *a1 = (__bridge void *)(slot == 1 ? pv_s : sh_s);
        void *a2 = (__bridge void *)(slot == 2 ? pv_o1 : sh_o1);
        void *a3 = (__bridge void *)(slot == 3 ? pv_o3 : sh_o3);
        for (int r = 0; r < 2; r++)
            CHECK(bm_gpu_cfd_lbm_d3q19_macro_f32(rej[r], &ld, a0, a1, a2, a3, NULL, NULL) == BM_ERR_ARG,
                  "priv lbm_macro rej r=%d slot=%d", r, slot);
        for (int a = 0; a < 2; a++)
            CHECK(bm_gpu_cfd_lbm_d3q19_macro_f32(acc[a], &ld, a0, a1, a2, a3, NULL, NULL) == BM_OK,
                  "priv lbm_macro acc a=%d slot=%d", a, slot);
    }

    // 4. advect: 3 slots (phi_in, u, phi_out)
    for (int slot = 0; slot < 3; slot++) {
        void *a0 = (__bridge void *)(slot == 0 ? pv_u : sh_u);
        void *a1 = (__bridge void *)(slot == 1 ? pv_u : sh_u);
        void *a2 = (__bridge void *)(slot == 2 ? pv_o3 : sh_o3);
        for (int r = 0; r < 2; r++)
            CHECK(bm_gpu_cfd_advect_f32(rej[r], &ad, a0, a1, a2, NULL, NULL) == BM_ERR_ARG,
                  "priv advect rej r=%d slot=%d", r, slot);
        for (int a = 0; a < 2; a++)
            CHECK(bm_gpu_cfd_advect_f32(acc[a], &ad, a0, a1, a2, NULL, NULL) == BM_OK,
                  "priv advect acc a=%d slot=%d", a, slot);
    }

    // 5. poisson_mg: 2 slots (rhs, p_io)
    for (int slot = 0; slot < 2; slot++) {
        void *a0 = (__bridge void *)(slot == 0 ? pv_r : sh_r);
        void *a1 = (__bridge void *)(slot == 1 ? pv_o1 : sh_o1);
        for (int r = 0; r < 2; r++)
            CHECK(bm_gpu_cfd_poisson_mg_f32(rej[r], &pd, a0, a1, NULL, NULL) == BM_ERR_ARG,
                  "priv poisson rej r=%d slot=%d", r, slot);
        for (int a = 0; a < 2; a++)
            CHECK(bm_gpu_cfd_poisson_mg_f32(acc[a], &pd, a0, a1, NULL, NULL) == BM_OK,
                  "priv poisson acc a=%d slot=%d", a, slot);
    }

    // 6. divergence: 2 slots (u, div_out)
    for (int slot = 0; slot < 2; slot++) {
        void *a0 = (__bridge void *)(slot == 0 ? pv_u : sh_u);
        void *a1 = (__bridge void *)(slot == 1 ? pv_o1 : sh_o1);
        for (int r = 0; r < 2; r++)
            CHECK(bm_gpu_cfd_divergence_f32(rej[r], &dd, a0, a1, NULL, NULL) == BM_ERR_ARG,
                  "priv div rej r=%d slot=%d", r, slot);
        for (int a = 0; a < 2; a++)
            CHECK(bm_gpu_cfd_divergence_f32(acc[a], &dd, a0, a1, NULL, NULL) == BM_OK,
                  "priv div acc a=%d slot=%d", a, slot);
    }

    // 7. project: 3 slots (u_in, p, u_out)
    for (int slot = 0; slot < 3; slot++) {
        void *a0 = (__bridge void *)(slot == 0 ? pv_u : sh_u);
        void *a1 = (__bridge void *)(slot == 1 ? pv_r : sh_r);
        void *a2 = (__bridge void *)(slot == 2 ? pv_o3 : sh_o3);
        for (int r = 0; r < 2; r++)
            CHECK(bm_gpu_cfd_project_f32(rej[r], &dd, a0, a1, a2, NULL, NULL) == BM_ERR_ARG,
                  "priv proj rej r=%d slot=%d", r, slot);
        for (int a = 0; a < 2; a++)
            CHECK(bm_gpu_cfd_project_f32(acc[a], &dd, a0, a1, a2, NULL, NULL) == BM_OK,
                  "priv proj acc a=%d slot=%d", a, slot);
    }

    // 8. ns_step: 3 slots (u_in, u_out, p_io) + verify all-private _encode readback
    for (int slot = 0; slot < 3; slot++) {
        void *a0 = (__bridge void *)(slot == 0 ? pv_u : sh_u);
        void *a1 = (__bridge void *)(slot == 1 ? pv_o3 : sh_o3);
        void *a2 = (__bridge void *)(slot == 2 ? pv_o1 : sh_o1);
        for (int r = 0; r < 2; r++)
            CHECK(bm_gpu_cfd_ns_step_f32(rej[r], &nsd, a0, a1, a2, NULL, NULL) == BM_ERR_ARG,
                  "priv ns rej r=%d slot=%d", r, slot);
        for (int a = 0; a < 2; a++)
            CHECK(bm_gpu_cfd_ns_step_f32(acc[a], &nsd, a0, a1, a2, NULL, NULL) == BM_OK,
                  "priv ns acc a=%d slot=%d", a, slot);
    }
    id<MTLCommandBuffer> cb = [q commandBuffer];
    CHECK(bm_gpu_cfd_ns_step_f32_encode(eng_gpu, (__bridge void *)cb, &nsd,
                                        (__bridge void *)pv_u, 0u, (__bridge void *)pv_o3, 0u,
                                        (__bridge void *)pv_o1, 0u) == BM_OK, "all-priv encode");
    [cb commit];
    [cb waitUntilCompleted];
    blit_copy(q, pv_o3, readback, u_bytes);
    float *c_u = (float *)malloc(u_bytes), *c_p = (float *)calloc(n, sizeof(float));
    CHECK(bm_cpu_cfd_ns_step_f32(&nsd, (float *)sh_u.contents, c_u, c_p, NULL) == BM_OK, "cpu ref priv");
    CHECK(max_abs_f32_f32((float *)readback.contents, c_u, n * 3u) < 2e-5, "all-priv parity");
    free(c_u); free(c_p);

    bm_gpu_cfd_free(eng_cpu);
    bm_gpu_cfd_free(eng_het);
    bm_gpu_cfd_free(eng_gpu);
    bm_gpu_cfd_free(eng_auto);
}

typedef struct hw_tsan_arg {
    bm_gpu_cfd *eng;
    id<MTLDevice> dev;
    id<MTLCommandQueue> q;
    int tid;
    int use_encode;
    int fails;
} hw_tsan_arg;

static void *hw_tsan_thread(void *varg)
{
    @autoreleasepool {
        hw_tsan_arg *a = (hw_tsan_arg *)varg;
        const uint32_t N = 16u;
        const size_t n = (size_t)N * N * N;
        id<MTLBuffer> fa = make_shared(a->dev, n * 19u * sizeof(float));
        id<MTLBuffer> fb = make_shared(a->dev, n * 19u * sizeof(float));
        id<MTLBuffer> rho = make_shared(a->dev, n * sizeof(float));
        id<MTLBuffer> u = make_shared(a->dev, n * 3u * sizeof(float));
        id<MTLBuffer> uo = make_shared(a->dev, n * 3u * sizeof(float));
        id<MTLBuffer> p = make_shared(a->dev, n * sizeof(float));
        for (size_t i = 0u; i < n; i++) {
            ((float *)rho.contents)[i] = 1.0f;
            ((float *)u.contents)[i] = 0.02f * (float)(a->tid + 1);
            ((float *)u.contents)[n + i] = -0.01f;
            ((float *)u.contents)[2u * n + i] = 0.01f;
        }
        bm_cfd_lbm_desc ld = {N, N, N, 1u, 1.1f, 0.0f, 0.0f, 0.0f};
        bm_cfd_advect_desc ad = {N, N, N, 3u, 0.1f, 1.0f,
                                 BM_CFD_ADVECT_MACCORMACK, BM_CFD_BC_PERIODIC};
        bm_cfd_ns_desc nsd = {N, N, N, 0.1f, 1.0f, 0.0f, 0u,
                              BM_CFD_ADVECT_MACCORMACK, BM_CFD_BC_PERIODIC,
                              2u, 1u, 1u, 8u, 0u};
        bm_cfd_params prm = {2u, 0u};
        for (int it = 0; it < 3; it++) {
            if (a->use_encode) {
                id<MTLCommandBuffer> cb = [a->q commandBuffer];
                bm_status s = bm_gpu_cfd_advect_f32_encode(
                    a->eng, (__bridge void *)cb, &ad, (__bridge void *)u, 0u,
                    (__bridge void *)u, 0u, (__bridge void *)uo, 0u);
                if (s == BM_OK) {
                    s = bm_gpu_cfd_ns_step_f32_encode(
                        a->eng, (__bridge void *)cb, &nsd, (__bridge void *)u,
                        0u, (__bridge void *)uo, 0u, (__bridge void *)p, 0u);
                }
                [cb commit];
                [cb waitUntilCompleted];
                if (s != BM_OK || cb.status != MTLCommandBufferStatusCompleted) {
                    a->fails++;
                }
            } else {
                if (bm_gpu_cfd_lbm_d3q19_init_f32(a->eng, &ld, (__bridge void *)rho,
                                                  (__bridge void *)u, NULL,
                                                  (__bridge void *)fa, &prm, NULL) != BM_OK ||
                    bm_gpu_cfd_lbm_d3q19_step_f32(a->eng, &ld, (__bridge void *)fa,
                                                  (__bridge void *)fb, NULL, &prm, NULL) != BM_OK ||
                    bm_gpu_cfd_advect_f32(a->eng, &ad, (__bridge void *)u,
                                          (__bridge void *)u, (__bridge void *)uo,
                                          &prm, NULL) != BM_OK ||
                    bm_gpu_cfd_ns_step_f32(a->eng, &nsd, (__bridge void *)u,
                                           (__bridge void *)uo, (__bridge void *)p,
                                           &prm, NULL) != BM_OK) {
                    a->fails++;
                }
            }
        }
    }
    return NULL;
}

static void test_hw_tsan_stress(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    const bm_cfd_mode modes[3] = {BM_CFD_GPU, BM_CFD_HETERO, BM_CFD_GPU};
    const int enc_flags[3] = {0, 0, 1};
    for (int m = 0; m < 3; m++) {
        bm_gpu_cfd *eng = NULL;
        char msg[256] = {0};
        CHECK(bm_gpu_cfd_create((__bridge void *)dev, (__bridge void *)q,
                                modes[m], &eng, msg, sizeof msg) == BM_OK,
              "tsan create m=%d: %s", m, msg);
        if (!eng) continue;
        pthread_t th[4];
        hw_tsan_arg args[4];
        for (int i = 0; i < 4; i++) {
            args[i].eng = eng;
            args[i].dev = dev;
            args[i].q = q;
            args[i].tid = i;
            args[i].use_encode = enc_flags[m];
            args[i].fails = 0;
            CHECK(pthread_create(&th[i], NULL, hw_tsan_thread, &args[i]) == 0,
                  "create hw thread");
        }
        for (int i = 0; i < 4; i++) {
            pthread_join(th[i], NULL);
            CHECK(args[i].fails == 0, "hw tsan m=%d t=%d fails=%d", m, i,
                  args[i].fails);
        }
        bm_gpu_cfd_free(eng);
    }
}

int main(int argc, char **argv)
{
    @autoreleasepool {
        if (argc > 1 && strcmp(argv[1], "hw") == 0) {
            id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
            if (dev == nil) {
                fprintf(stderr, "no Metal device available\n");
                return 77;
            }
            id<MTLCommandQueue> q = [dev newCommandQueue];
            test_hw_parity_and_extreme_splits(dev, q);
            test_hw_single_cb_encode_canaries(dev, q);
            test_hw_private_buffer_matrix(dev, q);
            test_hw_tsan_stress(dev, q);
        } else {
            test_validation();
            test_cpu_lbm_physics_and_parity();
            test_cpu_advect();
            test_cpu_poisson_mg();
            test_cpu_ns_projection();
            test_cpu_tsan_stress();
        }
    }
    if (g_fails != 0) {
        fprintf(stderr, "test_cfd: %d failures\n", g_fails);
        return 1;
    }
    printf("test_cfd (%s): PASS\n",
           (argc > 1 && strcmp(argv[1], "hw") == 0) ? "hw" : "cpu");
    return 0;
}
