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

#include <baremetal/geo.h>

static int g_failures = 0;

#define CHECK(cond)                                                            \
    do {                                                                       \
        if (!(cond)) {                                                         \
            fprintf(stderr, "%s:%d: check failed: %s\n", __FILE__, __LINE__,   \
                    #cond);                                                    \
            g_failures++;                                                      \
        }                                                                      \
    } while (0)

#define GEO_TEST_PI 3.14159265358979323846264338327950288

static uint32_t xorshift32(uint32_t *s)
{
    uint32_t x = *s;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    *s = x;
    return x;
}

static float rand_sym(uint32_t *s)
{
    return ((float)(xorshift32(s) & 0xFFFFu) / 32767.5f) - 1.0f;
}

static double rel_l2_f32_vs_f64(const float *got, const double *ref, size_t n)
{
    double num = 0.0, den = 0.0;
    for (size_t i = 0u; i < n; i++) {
        double d = (double)got[i] - ref[i];
        num += d * d;
        den += ref[i] * ref[i];
    }
    if (den == 0.0) return sqrt(num);
    return sqrt(num / den);
}

static double rel_l2_f32(const float *a, const float *b, size_t n)
{
    double num = 0.0, den = 0.0;
    for (size_t i = 0u; i < n; i++) {
        double d = (double)a[i] - (double)b[i];
        num += d * d;
        den += (double)b[i] * (double)b[i];
    }
    if (den == 0.0) return sqrt(num);
    return sqrt(num / den);
}

// ---------------------------------------------------------------------------
// Independent Pure-Double Reference Solvers
// ---------------------------------------------------------------------------

static double ref_fd8_1d(const double *base, ptrdiff_t stride, int32_t idx,
                         int32_t n)
{
    static const double c0 = -205.0 / 72.0;
    static const double c1 = 8.0 / 5.0;
    static const double c2 = -1.0 / 5.0;
    static const double c3 = 8.0 / 315.0;
    static const double c4 = -1.0 / 560.0;
    double v0 = base[(ptrdiff_t)idx * stride];
    double xm1 = idx >= 1 ? base[(ptrdiff_t)(idx - 1) * stride] : 0.0;
    double xp1 = idx + 1 < n ? base[(ptrdiff_t)(idx + 1) * stride] : 0.0;
    double xm2 = idx >= 2 ? base[(ptrdiff_t)(idx - 2) * stride] : 0.0;
    double xp2 = idx + 2 < n ? base[(ptrdiff_t)(idx + 2) * stride] : 0.0;
    double xm3 = idx >= 3 ? base[(ptrdiff_t)(idx - 3) * stride] : 0.0;
    double xp3 = idx + 3 < n ? base[(ptrdiff_t)(idx + 3) * stride] : 0.0;
    double xm4 = idx >= 4 ? base[(ptrdiff_t)(idx - 4) * stride] : 0.0;
    double xp4 = idx + 4 < n ? base[(ptrdiff_t)(idx + 4) * stride] : 0.0;
    return c0 * v0 + c1 * (xm1 + xp1) + c2 * (xm2 + xp2) + c3 * (xm3 + xp3) +
           c4 * (xm4 + xp4);
}

static void ref_build_cpml(uint32_t pml, double da, double dt, double vp_ref,
                           double r0, double amax, double m, int ac_edge,
                           double *bh, double *ch, double *be, double *ce)
{
    if (pml == 0u) return;
    double er0 = r0 == 0.0 ? 1.0e-6 : r0;
    double em = m == 0.0 ? 2.0 : m;
    double dmax = -(em + 1.0) * vp_ref * log(er0) / (2.0 * (double)pml * da);
    for (uint32_t k = 0u; k < pml; k++) {
        double xes[4] = {
            ac_edge ? ((double)(pml - 1u - k) / (double)pml)
                    : ((double)pml - 1.0 - (double)k + 0.25) / (double)pml,
            ac_edge ? ((double)k / (double)pml)
                    : ((double)k + 0.25) / (double)pml,
            ((double)pml - 0.5 - (double)k) / (double)pml,
            ((double)k + 0.5) / (double)pml,
        };
        double *bs[4] = {&bh[k], &bh[pml + k], &be[k], &be[pml + k]};
        double *cs[4] = {&ch[k], &ch[pml + k], &ce[k], &ce[pml + k]};
        for (int t = 0; t < 4; t++) {
            double xi = xes[t];
            if (xi < 0.0) xi = 0.0;
            if (xi > 1.0) xi = 1.0;
            double d = xi > 0.0 ? dmax * pow(xi, em) : 0.0;
            double a = amax * (1.0 - xi);
            double b = exp(-(d + a) * dt);
            double c = (d > 0.0 && (d + a) > 0.0) ? (d / (d + a)) * (b - 1.0)
                                                  : 0.0;
            *bs[t] = b;
            *cs[t] = c;
        }
    }
}

static void ref_acoustic_d(const bm_geo_acoustic_desc *d, const float *vp_f,
                           const float *up_in, const float *uc_in,
                           const uint32_t *src_xyz, const float *src_wav,
                           const uint32_t *rec_xyz, double *up_out,
                           double *uc_out, double *tr_out)
{
    const size_t ncells = (size_t)d->nx * d->ny * d->nz;
    const size_t sy = (size_t)d->nx, sz = (size_t)d->nx * d->ny;
    double *vp = (double *)malloc(ncells * sizeof(double));
    for (size_t i = 0u; i < ncells; i++) vp[i] = (double)vp_f[i];
    const double idx = 1.0 / (double)d->dx, idy = 1.0 / (double)d->dy,
                 idz = 1.0 / (double)d->dz;
    const double dt2 = (double)d->dt * (double)d->dt;
    const double src_sc = dt2 / ((double)d->dx * (double)d->dy * (double)d->dz);

    double bhx[64], chx[64], bex[64], cex[64];
    double bhy[64], chy[64], bey[64], cey[64];
    double bhz[64], chz[64], bez[64], cez[64];
    ref_build_cpml(d->pml_x, d->dx, d->dt, d->vp_ref, d->pml_r0,
                   d->pml_alpha_max, d->pml_poly_m, 1, bhx, chx, bex, cex);
    ref_build_cpml(d->pml_y, d->dy, d->dt, d->vp_ref, d->pml_r0,
                   d->pml_alpha_max, d->pml_poly_m, 1, bhy, chy, bey, cey);
    ref_build_cpml(d->pml_z, d->dz, d->dt, d->vp_ref, d->pml_r0,
                   d->pml_alpha_max, d->pml_poly_m, 1, bhz, chz, bez, cez);

    double *psix = (double *)calloc(ncells, sizeof(double));
    double *psiy = (double *)calloc(ncells, sizeof(double));
    double *psiz = (double *)calloc(ncells, sizeof(double));
    double *zetx = (double *)calloc(ncells, sizeof(double));
    double *zety = (double *)calloc(ncells, sizeof(double));
    double *zetz = (double *)calloc(ncells, sizeof(double));
    double *un = (double *)calloc(ncells, sizeof(double));

    for (uint32_t s = 0u; s < d->n_shots; s++) {
        double *up = up_out + (size_t)s * ncells;
        double *uc = uc_out + (size_t)s * ncells;
        for (size_t i = 0u; i < ncells; i++) {
            up[i] = (double)up_in[(size_t)s * ncells + i];
            uc[i] = (double)uc_in[(size_t)s * ncells + i];
        }
        memset(psix, 0, ncells * sizeof(double));
        memset(psiy, 0, ncells * sizeof(double));
        memset(psiz, 0, ncells * sizeof(double));
        memset(zetx, 0, ncells * sizeof(double));
        memset(zety, 0, ncells * sizeof(double));
        memset(zetz, 0, ncells * sizeof(double));

        for (uint32_t t = 0u; t < d->n_steps; t++) {
            for (uint32_t z = 0u; z < d->nz; z++) {
                for (uint32_t y = 0u; y < d->ny; y++) {
                    for (uint32_t x = 0u; x < d->nx; x++) {
                        size_t id = (size_t)z * sz + (size_t)y * sy + x;
                        if (d->pml_x > 0u && (x < d->pml_x || x >= d->nx - d->pml_x)) {
                            uint32_t sl = x < d->pml_x ? x : (d->pml_x + x - (d->nx - d->pml_x));
                            double du = x < d->pml_x ? (uc[id + 1u] - uc[id]) * idx
                                                     : (uc[id] - uc[id - 1u]) * idx;
                            psix[id] = bhx[sl] * psix[id] + chx[sl] * du;
                        }
                        if (d->pml_y > 0u && (y < d->pml_y || y >= d->ny - d->pml_y)) {
                            uint32_t sl = y < d->pml_y ? y : (d->pml_y + y - (d->ny - d->pml_y));
                            double du = y < d->pml_y ? (uc[id + sy] - uc[id]) * idy
                                                     : (uc[id] - uc[id - sy]) * idy;
                            psiy[id] = bhy[sl] * psiy[id] + chy[sl] * du;
                        }
                        if (d->pml_z > 0u && (z < d->pml_z || z >= d->nz - d->pml_z)) {
                            uint32_t sl = z < d->pml_z ? z : (d->pml_z + z - (d->nz - d->pml_z));
                            double du = z < d->pml_z ? (uc[id + sz] - uc[id]) * idz
                                                     : (uc[id] - uc[id - sz]) * idz;
                            psiz[id] = bhz[sl] * psiz[id] + chz[sl] * du;
                        }
                    }
                }
            }
            for (uint32_t z = 0u; z < d->nz; z++) {
                for (uint32_t y = 0u; y < d->ny; y++) {
                    for (uint32_t x = 0u; x < d->nx; x++) {
                        size_t id = (size_t)z * sz + (size_t)y * sy + x;
                        double dxx = ref_fd8_1d(uc + (size_t)z * sz + (size_t)y * sy, 1,
                                                (int32_t)x, (int32_t)d->nx) * idx * idx;
                        double dyy = ref_fd8_1d(uc + (size_t)z * sz + x, (ptrdiff_t)sy,
                                                (int32_t)y, (int32_t)d->ny) * idy * idy;
                        double dzz = ref_fd8_1d(uc + (size_t)y * sy + x, (ptrdiff_t)sz,
                                                (int32_t)z, (int32_t)d->nz) * idz * idz;
                        if (d->pml_x > 0u && (x < d->pml_x || x >= d->nx - d->pml_x)) {
                            uint32_t sl = x < d->pml_x ? x : (d->pml_x + x - (d->nx - d->pml_x));
                            double dpsi = x < d->pml_x
                                              ? (psix[id] - (x > 0u ? psix[id - 1u] : 0.0)) * idx
                                              : (((x + 1u < d->nx) ? psix[id + 1u] : 0.0) - psix[id]) * idx;
                            double w = dxx + dpsi;
                            zetx[id] = bex[sl] * zetx[id] + cex[sl] * w;
                            dxx = w + zetx[id];
                        }
                        if (d->pml_y > 0u && (y < d->pml_y || y >= d->ny - d->pml_y)) {
                            uint32_t sl = y < d->pml_y ? y : (d->pml_y + y - (d->ny - d->pml_y));
                            double dpsi = y < d->pml_y
                                              ? (psiy[id] - (y > 0u ? psiy[id - sy] : 0.0)) * idy
                                              : (((y + 1u < d->ny) ? psiy[id + sy] : 0.0) - psiy[id]) * idy;
                            double w = dyy + dpsi;
                            zety[id] = bey[sl] * zety[id] + cey[sl] * w;
                            dyy = w + zety[id];
                        }
                        if (d->pml_z > 0u && (z < d->pml_z || z >= d->nz - d->pml_z)) {
                            uint32_t sl = z < d->pml_z ? z : (d->pml_z + z - (d->nz - d->pml_z));
                            double dpsi = z < d->pml_z
                                              ? (psiz[id] - (z > 0u ? psiz[id - sz] : 0.0)) * idz
                                              : (((z + 1u < d->nz) ? psiz[id + sz] : 0.0) - psiz[id]) * idz;
                            double w = dzz + dpsi;
                            zetz[id] = bez[sl] * zetz[id] + cez[sl] * w;
                            dzz = w + zetz[id];
                        }
                        un[id] = 2.0 * uc[id] - up[id] + dt2 * vp[id] * vp[id] * (dxx + dyy + dzz);
                    }
                }
            }
            if (src_xyz != NULL && src_wav != NULL) {
                size_t sid = (size_t)src_xyz[3u * s + 2u] * sz +
                             (size_t)src_xyz[3u * s + 1u] * sy + src_xyz[3u * s];
                un[sid] += src_sc * (double)src_wav[(size_t)s * d->n_steps + t];
            }
            if (d->n_rec > 0u && rec_xyz != NULL && tr_out != NULL) {
                for (uint32_t r = 0u; r < d->n_rec; r++) {
                    size_t ri = (size_t)rec_xyz[3u * r + 2u] * sz +
                                (size_t)rec_xyz[3u * r + 1u] * sy + rec_xyz[3u * r];
                    tr_out[((size_t)s * d->n_rec + r) * d->n_steps + t] = un[ri];
                }
            }
            memcpy(up, uc, ncells * sizeof(double));
            memcpy(uc, un, ncells * sizeof(double));
        }
    }
    free(vp);
    free(psix);
    free(psiy);
    free(psiz);
    free(zetx);
    free(zety);
    free(zetz);
    free(un);
}

static double ref_stag_fwd(const double *b, ptrdiff_t st, int32_t i, int32_t n)
{
    double f0 = b[(ptrdiff_t)i * st];
    double f1 = i + 1 < n ? b[(ptrdiff_t)(i + 1) * st] : 0.0;
    double f2 = i + 2 < n ? b[(ptrdiff_t)(i + 2) * st] : 0.0;
    double fm1 = i >= 1 ? b[(ptrdiff_t)(i - 1) * st] : 0.0;
    return (9.0 / 8.0) * (f1 - f0) - (1.0 / 24.0) * (f2 - fm1);
}

static double ref_stag_bwd(const double *b, ptrdiff_t st, int32_t i, int32_t n)
{
    double f0 = b[(ptrdiff_t)i * st];
    double fm1 = i >= 1 ? b[(ptrdiff_t)(i - 1) * st] : 0.0;
    double f1 = i + 1 < n ? b[(ptrdiff_t)(i + 1) * st] : 0.0;
    double fm2 = i >= 2 ? b[(ptrdiff_t)(i - 2) * st] : 0.0;
    return (9.0 / 8.0) * (f0 - fm1) - (1.0 / 24.0) * (f1 - fm2);
}

static void ref_elastic_d(const bm_geo_elastic_desc *d, const float *med_f,
                          const float *vel_in, const float *str_in,
                          const float *src_wav, const uint32_t *rec_xyz,
                          double *vel_out, double *str_out, double *tr_out)
{
    const size_t ncells = (size_t)d->nx * d->ny * d->nz;
    const size_t sy = (size_t)d->nx, sz = (size_t)d->nx * d->ny;
    double *med = (double *)malloc(3u * ncells * sizeof(double));
    for (size_t i = 0u; i < 3u * ncells; i++) {
        med[i] = (double)med_f[i];
        vel_out[i] = (double)vel_in[i];
    }
    for (size_t i = 0u; i < 6u * ncells; i++) str_out[i] = (double)str_in[i];
    double *lam = med, *mu = med + ncells, *buoy = med + 2u * ncells;
    double *vx = vel_out, *vy = vel_out + ncells, *vz = vel_out + 2u * ncells;
    double *sxx = str_out, *syy = str_out + ncells, *szz = str_out + 2u * ncells;
    double *sxy = str_out + 3u * ncells, *sxz = str_out + 4u * ncells,
           *syz = str_out + 5u * ncells;
    const double idx = 1.0 / d->dx, idy = 1.0 / d->dy, idz = 1.0 / d->dz,
                 dt = d->dt;
    const double sc = dt / ((double)d->dx * d->dy * d->dz);
    const int fs = (d->flags & BM_GEO_ELASTIC_FREE_SURFACE_TOP) != 0u;

    double bhx[64], chx[64], bex[64], cex[64], bhy[64], chy[64], bey[64],
        cey[64], bhz[64], chz[64], bez[64], cez[64];
    ref_build_cpml(d->pml_x, d->dx, d->dt, d->vp_ref, d->pml_r0,
                   d->pml_alpha_max, d->pml_poly_m, 0, bhx, chx, bex, cex);
    ref_build_cpml(d->pml_y, d->dy, d->dt, d->vp_ref, d->pml_r0,
                   d->pml_alpha_max, d->pml_poly_m, 0, bhy, chy, bey, cey);
    ref_build_cpml(d->pml_z, d->dz, d->dt, d->vp_ref, d->pml_r0,
                   d->pml_alpha_max, d->pml_poly_m, 0, bhz, chz, bez, cez);
    double *psi = (double *)calloc(18u * ncells, sizeof(double));
    const size_t sid = (size_t)d->src_z * sz + (size_t)d->src_y * sy + d->src_x;

    for (uint32_t t = 0u; t < d->n_steps; t++) {
        for (uint32_t z = 0u; z < d->nz; z++) {
            for (uint32_t y = 0u; y < d->ny; y++) {
                for (uint32_t x = 0u; x < d->nx; x++) {
                    size_t id = (size_t)z * sz + (size_t)y * sy + x;
                    double dsxx_x = ref_stag_fwd(sxx + (size_t)z * sz + (size_t)y * sy, 1, (int32_t)x, (int32_t)d->nx) * idx;
                    double dsxy_x = ref_stag_bwd(sxy + (size_t)z * sz + (size_t)y * sy, 1, (int32_t)x, (int32_t)d->nx) * idx;
                    double dsxz_x = ref_stag_bwd(sxz + (size_t)z * sz + (size_t)y * sy, 1, (int32_t)x, (int32_t)d->nx) * idx;
                    double dsxy_y = ref_stag_bwd(sxy + (size_t)z * sz + x, (ptrdiff_t)sy, (int32_t)y, (int32_t)d->ny) * idy;
                    double dsyy_y = ref_stag_fwd(syy + (size_t)z * sz + x, (ptrdiff_t)sy, (int32_t)y, (int32_t)d->ny) * idy;
                    double dsyz_y = ref_stag_bwd(syz + (size_t)z * sz + x, (ptrdiff_t)sy, (int32_t)y, (int32_t)d->ny) * idy;

                    const double *xz_c = sxz + (size_t)y * sy + x;
                    const double *yz_c = syz + (size_t)y * sy + x;
                    const double *zz_c = szz + (size_t)y * sy + x;
                    double xz_m1 = z >= 1 ? xz_c[(z - 1u) * sz] : (fs ? -xz_c[0] : 0.0);
                    double xz_m2 = z >= 2 ? xz_c[(z - 2u) * sz] : (fs && (1 - (int32_t)z) < (int32_t)d->nz ? -xz_c[(size_t)(1 - (int32_t)z) * sz] : 0.0);
                    double xz_p1 = z + 1u < d->nz ? xz_c[(z + 1u) * sz] : 0.0;
                    double dsxz_z = ((9.0 / 8.0) * (xz_c[z * sz] - xz_m1) - (1.0 / 24.0) * (xz_p1 - xz_m2)) * idz;
                    double yz_m1 = z >= 1 ? yz_c[(z - 1u) * sz] : (fs ? -yz_c[0] : 0.0);
                    double yz_m2 = z >= 2 ? yz_c[(z - 2u) * sz] : (fs && (1 - (int32_t)z) < (int32_t)d->nz ? -yz_c[(size_t)(1 - (int32_t)z) * sz] : 0.0);
                    double yz_p1 = z + 1u < d->nz ? yz_c[(z + 1u) * sz] : 0.0;
                    double dsyz_z = ((9.0 / 8.0) * (yz_c[z * sz] - yz_m1) - (1.0 / 24.0) * (yz_p1 - yz_m2)) * idz;
                    double zz_m1 = z >= 1 ? zz_c[(z - 1u) * sz] : (fs && d->nz > 1u ? -zz_c[sz] : 0.0);
                    double zz_p1 = z + 1u < d->nz ? zz_c[(z + 1u) * sz] : 0.0;
                    double zz_p2 = z + 2u < d->nz ? zz_c[(z + 2u) * sz] : 0.0;
                    double dszz_z = ((9.0 / 8.0) * (zz_p1 - zz_c[z * sz]) - (1.0 / 24.0) * (zz_p2 - zz_m1)) * idz;

                    if (d->pml_x > 0u && (x < d->pml_x || x >= d->nx - d->pml_x)) {
                        uint32_t sl = x < d->pml_x ? x : (d->pml_x + x - (d->nx - d->pml_x));
                        psi[0 * ncells + id] = bhx[sl] * psi[0 * ncells + id] + chx[sl] * dsxx_x;
                        psi[1 * ncells + id] = bex[sl] * psi[1 * ncells + id] + cex[sl] * dsxy_x;
                        psi[2 * ncells + id] = bex[sl] * psi[2 * ncells + id] + cex[sl] * dsxz_x;
                        dsxx_x += psi[0 * ncells + id]; dsxy_x += psi[1 * ncells + id]; dsxz_x += psi[2 * ncells + id];
                    }
                    if (d->pml_y > 0u && (y < d->pml_y || y >= d->ny - d->pml_y)) {
                        uint32_t sl = y < d->pml_y ? y : (d->pml_y + y - (d->ny - d->pml_y));
                        psi[3 * ncells + id] = bey[sl] * psi[3 * ncells + id] + cey[sl] * dsxy_y;
                        psi[4 * ncells + id] = bhy[sl] * psi[4 * ncells + id] + chy[sl] * dsyy_y;
                        psi[5 * ncells + id] = bey[sl] * psi[5 * ncells + id] + cey[sl] * dsyz_y;
                        dsxy_y += psi[3 * ncells + id]; dsyy_y += psi[4 * ncells + id]; dsyz_y += psi[5 * ncells + id];
                    }
                    if (d->pml_z > 0u && ((!fs && z < d->pml_z) || z >= d->nz - d->pml_z)) {
                        uint32_t sl = z < d->pml_z ? z : (d->pml_z + z - (d->nz - d->pml_z));
                        psi[6 * ncells + id] = bez[sl] * psi[6 * ncells + id] + cez[sl] * dsxz_z;
                        psi[7 * ncells + id] = bez[sl] * psi[7 * ncells + id] + cez[sl] * dsyz_z;
                        psi[8 * ncells + id] = bhz[sl] * psi[8 * ncells + id] + chz[sl] * dszz_z;
                        dsxz_z += psi[6 * ncells + id]; dsyz_z += psi[7 * ncells + id]; dszz_z += psi[8 * ncells + id];
                    }
                    double b0 = buoy[id];
                    double bx = 0.5 * (b0 + (x + 1u < d->nx ? buoy[id + 1u] : b0));
                    double by = 0.5 * (b0 + (y + 1u < d->ny ? buoy[id + sy] : b0));
                    double bz = 0.5 * (b0 + (z + 1u < d->nz ? buoy[id + sz] : b0));
                    vx[id] += dt * bx * (dsxx_x + dsxy_y + dsxz_z);
                    vy[id] += dt * by * (dsxy_x + dsyy_y + dsyz_z);
                    vz[id] += dt * bz * (dsxz_x + dsyz_y + dszz_z);
                }
            }
        }
        if (src_wav != NULL && d->src_kind != BM_GEO_SRC_EXPLOSIVE) {
            double b0 = buoy[sid], f = sc * (double)src_wav[t];
            if (d->src_kind == BM_GEO_SRC_FORCE_X)
                vx[sid] += 0.5 * (b0 + (d->src_x + 1u < d->nx ? buoy[sid + 1u] : b0)) * f;
            else if (d->src_kind == BM_GEO_SRC_FORCE_Y)
                vy[sid] += 0.5 * (b0 + (d->src_y + 1u < d->ny ? buoy[sid + sy] : b0)) * f;
            else
                vz[sid] += 0.5 * (b0 + (d->src_z + 1u < d->nz ? buoy[sid + sz] : b0)) * f;
        }
        if (d->n_rec > 0u && rec_xyz != NULL && tr_out != NULL) {
            size_t tp = (size_t)d->n_rec * d->n_steps;
            for (uint32_t r = 0u; r < d->n_rec; r++) {
                size_t ri = (size_t)rec_xyz[3u * r + 2u] * sz +
                            (size_t)rec_xyz[3u * r + 1u] * sy + rec_xyz[3u * r];
                tr_out[(size_t)r * d->n_steps + t] = vx[ri];
                tr_out[tp + (size_t)r * d->n_steps + t] = vy[ri];
                tr_out[2u * tp + (size_t)r * d->n_steps + t] = vz[ri];
            }
        }
        for (uint32_t z = 0u; z < d->nz; z++) {
            for (uint32_t y = 0u; y < d->ny; y++) {
                for (uint32_t x = 0u; x < d->nx; x++) {
                    size_t id = (size_t)z * sz + (size_t)y * sy + x;
                    double dvx_x = ref_stag_bwd(vx + (size_t)z * sz + (size_t)y * sy, 1, (int32_t)x, (int32_t)d->nx) * idx;
                    double dvy_x = ref_stag_fwd(vy + (size_t)z * sz + (size_t)y * sy, 1, (int32_t)x, (int32_t)d->nx) * idx;
                    double dvz_x = ref_stag_fwd(vz + (size_t)z * sz + (size_t)y * sy, 1, (int32_t)x, (int32_t)d->nx) * idx;
                    double dvx_y = ref_stag_fwd(vx + (size_t)z * sz + x, (ptrdiff_t)sy, (int32_t)y, (int32_t)d->ny) * idy;
                    double dvy_y = ref_stag_bwd(vy + (size_t)z * sz + x, (ptrdiff_t)sy, (int32_t)y, (int32_t)d->ny) * idy;
                    double dvz_y = ref_stag_fwd(vz + (size_t)z * sz + x, (ptrdiff_t)sy, (int32_t)y, (int32_t)d->ny) * idy;
                    double dvx_z = ref_stag_fwd(vx + (size_t)y * sy + x, (ptrdiff_t)sz, (int32_t)z, (int32_t)d->nz) * idz;
                    double dvy_z = ref_stag_fwd(vy + (size_t)y * sy + x, (ptrdiff_t)sz, (int32_t)z, (int32_t)d->nz) * idz;
                    double dvz_z = ref_stag_bwd(vz + (size_t)y * sy + x, (ptrdiff_t)sz, (int32_t)z, (int32_t)d->nz) * idz;
                    if (d->pml_x > 0u && (x < d->pml_x || x >= d->nx - d->pml_x)) {
                        uint32_t sl = x < d->pml_x ? x : (d->pml_x + x - (d->nx - d->pml_x));
                        psi[9 * ncells + id] = bex[sl] * psi[9 * ncells + id] + cex[sl] * dvx_x;
                        psi[10 * ncells + id] = bhx[sl] * psi[10 * ncells + id] + chx[sl] * dvy_x;
                        psi[11 * ncells + id] = bhx[sl] * psi[11 * ncells + id] + chx[sl] * dvz_x;
                        dvx_x += psi[9 * ncells + id]; dvy_x += psi[10 * ncells + id]; dvz_x += psi[11 * ncells + id];
                    }
                    if (d->pml_y > 0u && (y < d->pml_y || y >= d->ny - d->pml_y)) {
                        uint32_t sl = y < d->pml_y ? y : (d->pml_y + y - (d->ny - d->pml_y));
                        psi[12 * ncells + id] = bhy[sl] * psi[12 * ncells + id] + chy[sl] * dvx_y;
                        psi[13 * ncells + id] = bey[sl] * psi[13 * ncells + id] + cey[sl] * dvy_y;
                        psi[14 * ncells + id] = bhy[sl] * psi[14 * ncells + id] + chy[sl] * dvz_y;
                        dvx_y += psi[12 * ncells + id]; dvy_y += psi[13 * ncells + id]; dvz_y += psi[14 * ncells + id];
                    }
                    if (d->pml_z > 0u && ((!fs && z < d->pml_z) || z >= d->nz - d->pml_z)) {
                        uint32_t sl = z < d->pml_z ? z : (d->pml_z + z - (d->nz - d->pml_z));
                        psi[15 * ncells + id] = bhz[sl] * psi[15 * ncells + id] + chz[sl] * dvx_z;
                        psi[16 * ncells + id] = bhz[sl] * psi[16 * ncells + id] + chz[sl] * dvy_z;
                        psi[17 * ncells + id] = bez[sl] * psi[17 * ncells + id] + cez[sl] * dvz_z;
                        dvx_z += psi[15 * ncells + id]; dvy_z += psi[16 * ncells + id]; dvz_z += psi[17 * ncells + id];
                    }
                    double l0 = lam[id], m0 = mu[id], l2m = l0 + 2.0 * m0;
                    if (fs && z == 0u) {
                        dvz_z = -(l0 / l2m) * (dvx_x + dvy_y);
                        sxx[id] += dt * (l2m * dvx_x + l0 * (dvy_y + dvz_z));
                        syy[id] += dt * (l2m * dvy_y + l0 * (dvx_x + dvz_z));
                        szz[id] = 0.0;
                    } else {
                        sxx[id] += dt * (l2m * dvx_x + l0 * (dvy_y + dvz_z));
                        syy[id] += dt * (l2m * dvy_y + l0 * (dvx_x + dvz_z));
                        szz[id] += dt * (l2m * dvz_z + l0 * (dvx_x + dvy_y));
                    }
                    uint32_t xp = x + 1u < d->nx ? x + 1u : x;
                    uint32_t yp = y + 1u < d->ny ? y + 1u : y;
                    uint32_t zp = z + 1u < d->nz ? z + 1u : z;
                    double m_x = mu[z * sz + y * sy + xp], m_y = mu[z * sz + yp * sy + x],
                           m_xy = mu[z * sz + yp * sy + xp], m_z = mu[zp * sz + y * sy + x],
                           m_xz = mu[zp * sz + y * sy + xp], m_yz = mu[zp * sz + yp * sy + x];
                    double hxy = (m0 > 0 && m_x > 0 && m_y > 0 && m_xy > 0) ? 4.0 / (1.0/m0 + 1.0/m_x + 1.0/m_y + 1.0/m_xy) : 0.0;
                    double hxz = (m0 > 0 && m_x > 0 && m_z > 0 && m_xz > 0) ? 4.0 / (1.0/m0 + 1.0/m_x + 1.0/m_z + 1.0/m_xz) : 0.0;
                    double hyz = (m0 > 0 && m_y > 0 && m_z > 0 && m_yz > 0) ? 4.0 / (1.0/m0 + 1.0/m_y + 1.0/m_z + 1.0/m_yz) : 0.0;
                    sxy[id] += dt * hxy * (dvx_y + dvy_x);
                    sxz[id] += dt * hxz * (dvx_z + dvz_x);
                    syz[id] += dt * hyz * (dvy_z + dvz_y);
                }
            }
        }
        if (src_wav != NULL && d->src_kind == BM_GEO_SRC_EXPLOSIVE) {
            double m = sc * (double)src_wav[t];
            sxx[sid] += m; syy[sid] += m;
            if (!(fs && d->src_z == 0u)) szz[sid] += m;
        }
    }
    free(med);
    free(psi);
}

// Full-volume double-precision RTM reference (no boundary reconstruction).
static void ref_rtm_fullvol_d(const bm_geo_rtm_desc *d, const float *vp_f,
                              const float *src_wav, const uint32_t *rec_xyz,
                              const float *rec_data, double *img_out)
{
    const size_t ncells = (size_t)d->nx * d->ny * d->nz;
    const size_t sy = (size_t)d->nx, sz = (size_t)d->nx * d->ny;
    double *hist = (double *)calloc((size_t)(d->n_steps + 1u) * ncells, sizeof(double));
    double *up = (double *)calloc(ncells, sizeof(double));
    double *uc = (double *)calloc(ncells, sizeof(double));
    float *z0 = (float *)calloc(ncells, sizeof(float));

    // Step forward 1 step at a time using ref_acoustic_d with full CPML state
    // (or directly evolve forward and store all snapshots in hist[1..n_steps]).
    bm_geo_acoustic_desc ad = {d->nx, d->ny, d->nz, 1u, 1u, 0u, d->pml_x,
                               d->pml_y, d->pml_z, 0u, d->dx, d->dy, d->dz,
                               d->dt, d->vp_ref, d->pml_r0, d->pml_alpha_max,
                               d->pml_poly_m};
    // Evolve forward directly in double keeping full snapshot history.
    double *vp = (double *)malloc(ncells * sizeof(double));
    for (size_t i = 0u; i < ncells; i++) vp[i] = (double)vp_f[i];
    const double idx = 1.0 / d->dx, idy = 1.0 / d->dy, idz = 1.0 / d->dz;
    const double dt2 = (double)d->dt * (double)d->dt;
    const double sc = dt2 / ((double)d->dx * d->dy * d->dz);
    double bhx[64], chx[64], bex[64], cex[64], bhy[64], chy[64], bey[64],
        cey[64], bhz[64], chz[64], bez[64], cez[64];
    ref_build_cpml(d->pml_x, d->dx, d->dt, d->vp_ref, d->pml_r0,
                   d->pml_alpha_max, d->pml_poly_m, 1, bhx, chx, bex, cex);
    ref_build_cpml(d->pml_y, d->dy, d->dt, d->vp_ref, d->pml_r0,
                   d->pml_alpha_max, d->pml_poly_m, 1, bhy, chy, bey, cey);
    ref_build_cpml(d->pml_z, d->dz, d->dt, d->vp_ref, d->pml_r0,
                   d->pml_alpha_max, d->pml_poly_m, 1, bhz, chz, bez, cez);
    double *psix = (double *)calloc(ncells, sizeof(double));
    double *psiy = (double *)calloc(ncells, sizeof(double));
    double *psiz = (double *)calloc(ncells, sizeof(double));
    double *zetx = (double *)calloc(ncells, sizeof(double));
    double *zety = (double *)calloc(ncells, sizeof(double));
    double *zetz = (double *)calloc(ncells, sizeof(double));
    double *un = (double *)calloc(ncells, sizeof(double));
    (void)ad;
    const size_t sid = (size_t)d->src_z * sz + (size_t)d->src_y * sy + d->src_x;

    for (uint32_t k = 0u; k < d->n_steps; k++) {
        for (uint32_t z = 0u; z < d->nz; z++)
            for (uint32_t y = 0u; y < d->ny; y++)
                for (uint32_t x = 0u; x < d->nx; x++) {
                    size_t id = z * sz + y * sy + x;
                    if (d->pml_x > 0u && (x < d->pml_x || x >= d->nx - d->pml_x)) {
                        uint32_t sl = x < d->pml_x ? x : (d->pml_x + x - (d->nx - d->pml_x));
                        double du = x < d->pml_x ? (uc[id + 1u] - uc[id]) * idx : (uc[id] - uc[id - 1u]) * idx;
                        psix[id] = bhx[sl] * psix[id] + chx[sl] * du;
                    }
                    if (d->pml_y > 0u && (y < d->pml_y || y >= d->ny - d->pml_y)) {
                        uint32_t sl = y < d->pml_y ? y : (d->pml_y + y - (d->ny - d->pml_y));
                        double du = y < d->pml_y ? (uc[id + sy] - uc[id]) * idy : (uc[id] - uc[id - sy]) * idy;
                        psiy[id] = bhy[sl] * psiy[id] + chy[sl] * du;
                    }
                    if (d->pml_z > 0u && (z < d->pml_z || z >= d->nz - d->pml_z)) {
                        uint32_t sl = z < d->pml_z ? z : (d->pml_z + z - (d->nz - d->pml_z));
                        double du = z < d->pml_z ? (uc[id + sz] - uc[id]) * idz : (uc[id] - uc[id - sz]) * idz;
                        psiz[id] = bhz[sl] * psiz[id] + chz[sl] * du;
                    }
                }
        for (uint32_t z = 0u; z < d->nz; z++)
            for (uint32_t y = 0u; y < d->ny; y++)
                for (uint32_t x = 0u; x < d->nx; x++) {
                    size_t id = z * sz + y * sy + x;
                    double dxx = ref_fd8_1d(uc + z * sz + y * sy, 1, (int32_t)x, (int32_t)d->nx) * idx * idx;
                    double dyy = ref_fd8_1d(uc + z * sz + x, (ptrdiff_t)sy, (int32_t)y, (int32_t)d->ny) * idy * idy;
                    double dzz = ref_fd8_1d(uc + y * sy + x, (ptrdiff_t)sz, (int32_t)z, (int32_t)d->nz) * idz * idz;
                    if (d->pml_x > 0u && (x < d->pml_x || x >= d->nx - d->pml_x)) {
                        uint32_t sl = x < d->pml_x ? x : (d->pml_x + x - (d->nx - d->pml_x));
                        double dpsi = x < d->pml_x ? (psix[id] - (x > 0u ? psix[id - 1u] : 0.0)) * idx
                                                   : (((x + 1u < d->nx) ? psix[id + 1u] : 0.0) - psix[id]) * idx;
                        double w = dxx + dpsi; zetx[id] = bex[sl] * zetx[id] + cex[sl] * w; dxx = w + zetx[id];
                    }
                    if (d->pml_y > 0u && (y < d->pml_y || y >= d->ny - d->pml_y)) {
                        uint32_t sl = y < d->pml_y ? y : (d->pml_y + y - (d->ny - d->pml_y));
                        double dpsi = y < d->pml_y ? (psiy[id] - (y > 0u ? psiy[id - sy] : 0.0)) * idy
                                                   : (((y + 1u < d->ny) ? psiy[id + sy] : 0.0) - psiy[id]) * idy;
                        double w = dyy + dpsi; zety[id] = bey[sl] * zety[id] + cey[sl] * w; dyy = w + zety[id];
                    }
                    if (d->pml_z > 0u && (z < d->pml_z || z >= d->nz - d->pml_z)) {
                        uint32_t sl = z < d->pml_z ? z : (d->pml_z + z - (d->nz - d->pml_z));
                        double dpsi = z < d->pml_z ? (psiz[id] - (z > 0u ? psiz[id - sz] : 0.0)) * idz
                                                   : (((z + 1u < d->nz) ? psiz[id + sz] : 0.0) - psiz[id]) * idz;
                        double w = dzz + dpsi; zetz[id] = bez[sl] * zetz[id] + cez[sl] * w; dzz = w + zetz[id];
                    }
                    un[id] = 2.0 * uc[id] - up[id] + dt2 * vp[id] * vp[id] * (dxx + dyy + dzz);
                }
        un[sid] += sc * (double)src_wav[k];
        memcpy(hist + (size_t)(k + 1u) * ncells, un, ncells * sizeof(double));
        memcpy(up, uc, ncells * sizeof(double));
        memcpy(uc, un, ncells * sizeof(double));
    }

    // Backward receiver propagation + exact correlation with saved full history.
    memset(up, 0, ncells * sizeof(double));
    memset(uc, 0, ncells * sizeof(double));
    memset(psix, 0, ncells * sizeof(double));
    memset(psiy, 0, ncells * sizeof(double));
    memset(psiz, 0, ncells * sizeof(double));
    memset(zetx, 0, ncells * sizeof(double));
    memset(zety, 0, ncells * sizeof(double));
    memset(zetz, 0, ncells * sizeof(double));
    memset(img_out, 0, ncells * sizeof(double));
    double *illum = (double *)calloc(ncells, sizeof(double));
    const int fwi = (d->flags & BM_GEO_RTM_FWI_GRAD) != 0u;

    for (uint32_t rev = 0u; rev < d->n_steps; rev++) {
        uint32_t k = d->n_steps - 1u - rev;
        for (uint32_t z = 0u; z < d->nz; z++)
            for (uint32_t y = 0u; y < d->ny; y++)
                for (uint32_t x = 0u; x < d->nx; x++) {
                    size_t id = z * sz + y * sy + x;
                    if (d->pml_x > 0u && (x < d->pml_x || x >= d->nx - d->pml_x)) {
                        uint32_t sl = x < d->pml_x ? x : (d->pml_x + x - (d->nx - d->pml_x));
                        double du = x < d->pml_x ? (uc[id + 1u] - uc[id]) * idx : (uc[id] - uc[id - 1u]) * idx;
                        psix[id] = bhx[sl] * psix[id] + chx[sl] * du;
                    }
                    if (d->pml_y > 0u && (y < d->pml_y || y >= d->ny - d->pml_y)) {
                        uint32_t sl = y < d->pml_y ? y : (d->pml_y + y - (d->ny - d->pml_y));
                        double du = y < d->pml_y ? (uc[id + sy] - uc[id]) * idy : (uc[id] - uc[id - sy]) * idy;
                        psiy[id] = bhy[sl] * psiy[id] + chy[sl] * du;
                    }
                    if (d->pml_z > 0u && (z < d->pml_z || z >= d->nz - d->pml_z)) {
                        uint32_t sl = z < d->pml_z ? z : (d->pml_z + z - (d->nz - d->pml_z));
                        double du = z < d->pml_z ? (uc[id + sz] - uc[id]) * idz : (uc[id] - uc[id - sz]) * idz;
                        psiz[id] = bhz[sl] * psiz[id] + chz[sl] * du;
                    }
                }
        for (uint32_t z = 0u; z < d->nz; z++)
            for (uint32_t y = 0u; y < d->ny; y++)
                for (uint32_t x = 0u; x < d->nx; x++) {
                    size_t id = z * sz + y * sy + x;
                    double dxx = ref_fd8_1d(uc + z * sz + y * sy, 1, (int32_t)x, (int32_t)d->nx) * idx * idx;
                    double dyy = ref_fd8_1d(uc + z * sz + x, (ptrdiff_t)sy, (int32_t)y, (int32_t)d->ny) * idy * idy;
                    double dzz = ref_fd8_1d(uc + y * sy + x, (ptrdiff_t)sz, (int32_t)z, (int32_t)d->nz) * idz * idz;
                    if (d->pml_x > 0u && (x < d->pml_x || x >= d->nx - d->pml_x)) {
                        uint32_t sl = x < d->pml_x ? x : (d->pml_x + x - (d->nx - d->pml_x));
                        double dpsi = x < d->pml_x ? (psix[id] - (x > 0u ? psix[id - 1u] : 0.0)) * idx
                                                   : (((x + 1u < d->nx) ? psix[id + 1u] : 0.0) - psix[id]) * idx;
                        double w = dxx + dpsi; zetx[id] = bex[sl] * zetx[id] + cex[sl] * w; dxx = w + zetx[id];
                    }
                    if (d->pml_y > 0u && (y < d->pml_y || y >= d->ny - d->pml_y)) {
                        uint32_t sl = y < d->pml_y ? y : (d->pml_y + y - (d->ny - d->pml_y));
                        double dpsi = y < d->pml_y ? (psiy[id] - (y > 0u ? psiy[id - sy] : 0.0)) * idy
                                                   : (((y + 1u < d->ny) ? psiy[id + sy] : 0.0) - psiy[id]) * idy;
                        double w = dyy + dpsi; zety[id] = bey[sl] * zety[id] + cey[sl] * w; dyy = w + zety[id];
                    }
                    if (d->pml_z > 0u && (z < d->pml_z || z >= d->nz - d->pml_z)) {
                        uint32_t sl = z < d->pml_z ? z : (d->pml_z + z - (d->nz - d->pml_z));
                        double dpsi = z < d->pml_z ? (psiz[id] - (z > 0u ? psiz[id - sz] : 0.0)) * idz
                                                   : (((z + 1u < d->nz) ? psiz[id + sz] : 0.0) - psiz[id]) * idz;
                        double w = dzz + dpsi; zetz[id] = bez[sl] * zetz[id] + cez[sl] * w; dzz = w + zetz[id];
                    }
                    un[id] = 2.0 * uc[id] - up[id] + dt2 * vp[id] * vp[id] * (dxx + dyy + dzz);
                }
        for (uint32_t r = 0u; r < d->n_rec; r++) {
            size_t ri = (size_t)rec_xyz[3u * r + 2u] * sz +
                        (size_t)rec_xyz[3u * r + 1u] * sy + rec_xyz[3u * r];
            un[ri] += dt2 * vp[ri] * vp[ri] * (double)rec_data[(size_t)r * d->n_steps + k];
        }
        const double *sh = hist + (size_t)(k + 1u) * ncells;
        const double *sm = hist + (size_t)k * ncells;
        const double *sl = k > 0u ? (hist + (size_t)(k - 1u) * ncells) : NULL;
        for (uint32_t z = d->pml_z; z < d->nz - d->pml_z; z++)
            for (uint32_t y = d->pml_y; y < d->ny - d->pml_y; y++)
                for (uint32_t x = d->pml_x; x < d->nx - d->pml_x; x++) {
                    size_t id = z * sz + y * sy + x;
                    if (fwi) {
                        double d2s = (sh[id] - 2.0 * sm[id] + (sl ? sl[id] : 0.0)) / dt2;
                        img_out[id] -= d2s * un[id];
                        illum[id] += d2s * d2s;
                    } else {
                        img_out[id] += sh[id] * un[id];
                        illum[id] += sh[id] * sh[id];
                    }
                }
        memcpy(up, uc, ncells * sizeof(double));
        memcpy(uc, un, ncells * sizeof(double));
    }
    if ((d->flags & BM_GEO_RTM_UNNORMALIZED) == 0u) {
        double eps = d->illum_eps > 0.0f ? (double)d->illum_eps : 1.0e-6;
        for (uint32_t z = d->pml_z; z < d->nz - d->pml_z; z++)
            for (uint32_t y = d->pml_y; y < d->ny - d->pml_y; y++)
                for (uint32_t x = d->pml_x; x < d->nx - d->pml_x; x++) {
                    size_t id = z * sz + y * sy + x;
                    img_out[id] /= (illum[id] + eps);
                }
    }
    free(hist); free(up); free(uc); free(z0); free(vp);
    free(psix); free(psiy); free(psiz); free(zetx); free(zety); free(zetz);
    free(un); free(illum);
}

static void ref_eikonal_d(const bm_geo_eikonal_desc *d, const float *slow_f,
                          const uint32_t *src_xyz, const float *src_t0,
                          double *T)
{
    const size_t ncells = (size_t)d->nx * d->ny * d->nz;
    const size_t sy = (size_t)d->nx, sz = (size_t)d->nx * d->ny;
    uint8_t *pin = (uint8_t *)calloc(ncells, 1u);
    for (size_t i = 0u; i < ncells; i++) T[i] = 1.0e30;
    const int nb = (d->flags & BM_GEO_EIKONAL_INIT_NEIGHBORHOOD) != 0u;
    for (uint32_t s = 0u; s < d->n_src; s++) {
        uint32_t sx = src_xyz[3u * s], syc = src_xyz[3u * s + 1u], szc = src_xyz[3u * s + 2u];
        double t0 = src_t0 ? (double)src_t0[s] : 0.0;
        size_t sid = szc * sz + syc * sy + sx;
        if (t0 < T[sid]) T[sid] = t0;
        pin[sid] = 1u;
        if (nb) {
            double ss = (double)slow_f[sid];
            for (int32_t z = (int32_t)szc - 1; z <= (int32_t)szc + 1; z++) {
                if (z < 0 || z >= (int32_t)d->nz) continue;
                for (int32_t y = (int32_t)syc - 1; y <= (int32_t)syc + 1; y++) {
                    if (y < 0 || y >= (int32_t)d->ny) continue;
                    for (int32_t x = (int32_t)sx - 1; x <= (int32_t)sx + 1; x++) {
                        if (x < 0 || x >= (int32_t)d->nx) continue;
                        if (x == (int32_t)sx && y == (int32_t)syc && z == (int32_t)szc) continue;
                        double dxv = (x - (int32_t)sx) * (double)d->dx;
                        double dyv = (y - (int32_t)syc) * (double)d->dy;
                        double dzv = (z - (int32_t)szc) * (double)d->dz;
                        double r = sqrt(dxv * dxv + dyv * dyv + dzv * dzv);
                        size_t nid = (size_t)z * sz + (size_t)y * sy + (size_t)x;
                        double tn = t0 + r * 0.5 * (ss + (double)slow_f[nid]);
                        if (tn < T[nid]) T[nid] = tn;
                        pin[nid] = 1u;
                    }
                }
            }
        }
    }
    const double dx = d->dx, dy = d->dy, dz = d->dz;
    const double wx = 1.0 / (dx * dx), wy = 1.0 / (dy * dy), wz = 1.0 / (dz * dz);
    static const int octs[8][3] = {
        {1,1,1},{-1,1,1},{1,-1,1},{-1,-1,1},
        {1,1,-1},{-1,1,-1},{1,-1,-1},{-1,-1,-1},
    };
    const uint32_t max_it = d->max_iters > 0u ? d->max_iters : 16u;
    const double tol = d->tol > 0.0f ? (double)d->tol : 1.0e-5;
    for (uint32_t it = 0u; it < max_it; it++) {
        double md = 0.0;
        for (int o = 0; o < 8; o++) {
            int sx = octs[o][0], syd = octs[o][1], szd = octs[o][2];
            for (int32_t z = szd > 0 ? 0 : (int32_t)d->nz - 1;
                 z != (szd > 0 ? (int32_t)d->nz : -1); z += szd) {
                for (int32_t y = syd > 0 ? 0 : (int32_t)d->ny - 1;
                     y != (syd > 0 ? (int32_t)d->ny : -1); y += syd) {
                    for (int32_t x = sx > 0 ? 0 : (int32_t)d->nx - 1;
                         x != (sx > 0 ? (int32_t)d->nx : -1); x += sx) {
                        size_t id = (size_t)z * sz + (size_t)y * sy + (size_t)x;
                        if (pin[id]) continue;
                        double ax = fmin(x > 0 ? T[id - 1u] : 1e30, (uint32_t)x + 1u < d->nx ? T[id + 1u] : 1e30);
                        double ay = fmin(y > 0 ? T[id - sy] : 1e30, (uint32_t)y + 1u < d->ny ? T[id + sy] : 1e30);
                        double az = fmin(z > 0 ? T[id - sz] : 1e30, (uint32_t)z + 1u < d->nz ? T[id + sz] : 1e30);
                        double a[3] = {ax, ay, az}, h[3] = {dx, dy, dz}, w[3] = {wx, wy, wz};
                        for (int p = 0; p < 3; p++)
                            for (int q = p + 1; q < 3; q++)
                                if (a[p] > a[q]) {
                                    double t = a[p]; a[p] = a[q]; a[q] = t;
                                    t = h[p]; h[p] = h[q]; h[q] = t;
                                    t = w[p]; w[p] = w[q]; w[q] = t;
                                }
                        if (a[0] >= 5e29) continue;
                        double s = (double)slow_f[id], s2 = s * s;
                        double tb = a[0] + s * h[0];
                        if (tb > a[1]) {
                            double d1 = a[1] - a[0], A2 = w[0] + w[1];
                            double disc = fmax(A2 * s2 - w[0] * w[1] * d1 * d1, 0.0);
                            tb = a[0] + (w[1] * d1 + sqrt(disc)) / A2;
                            if (tb > a[2]) {
                                double d2 = a[2] - a[0], d21 = d2 - d1, A3 = A2 + w[2];
                                double B3 = w[1] * d1 + w[2] * d2;
                                double disc3 = fmax(A3 * s2 - w[0]*w[1]*d1*d1 - w[0]*w[2]*d2*d2 - w[1]*w[2]*d21*d21, 0.0);
                                tb = a[0] + (B3 + sqrt(disc3)) / A3;
                            }
                        }
                        if (tb < T[id]) {
                            double df = T[id] < 5e29 ? (T[id] - tb) : 1e30;
                            if (df > md) md = df;
                            T[id] = tb;
                        }
                    }
                }
            }
        }
        if (md <= tol) break;
    }
    free(pin);
}

static void ref_kirchhoff_d(const bm_geo_kirchhoff_desc *d, const float *tr,
                            const float *sp, const float *rp, const float *vrms,
                            const float *tt, const uint32_t *tti, double *img)
{
    const size_t ncells = (size_t)d->nx * d->ny * d->nz;
    const size_t sy = (size_t)d->nx, sz = (size_t)d->nx * d->ny;
    const double rmin = d->r_min > 0.0f ? (double)d->r_min
                                        : fmin(d->dx, fmin(d->dy, d->dz));
    const int no_w = (d->flags & BM_GEO_KIRCHHOFF_NO_WEIGHTS) != 0u;
    const int use_t = (d->tt_mode == BM_GEO_TT_TABLES);
    for (uint32_t z = 0u; z < d->nz; z++) {
        double pz = (double)d->oz + z * (double)d->dz;
        for (uint32_t y = 0u; y < d->ny; y++) {
            double py = (double)d->oy + y * (double)d->dy;
            for (uint32_t x = 0u; x < d->nx; x++) {
                double px = (double)d->ox + x * (double)d->dx;
                size_t id = (size_t)z * sz + (size_t)y * sy + x;
                double acc = 0.0;
                double inv_v = use_t ? 0.0 : (1.0 / (vrms ? (double)vrms[id] : (double)d->v_const));
                for (uint32_t m = 0u; m < d->n_traces; m++) {
                    double sx = sp[3u*m], sy_p = sp[3u*m+1u], sz_p = sp[3u*m+2u];
                    double rx = rp[3u*m], ry = rp[3u*m+1u], rz = rp[3u*m+2u];
                    double tap = 1.0;
                    if (d->aperture_max > 0.0f) {
                        double hm = hypot(px - 0.5*(sx+rx), py - 0.5*(sy_p+ry));
                        if (hm >= (double)d->aperture_max) continue;
                        if (hm > (double)d->aperture_taper) {
                            tap = 0.5 * (1.0 + cos(GEO_TEST_PI * (hm - d->aperture_taper) /
                                                   (d->aperture_max - d->aperture_taper)));
                        }
                    }
                    double rs = sqrt((px-sx)*(px-sx) + (py-sy_p)*(py-sy_p) + (pz-sz_p)*(pz-sz_p));
                    double rr = sqrt((px-rx)*(px-rx) + (py-ry)*(py-ry) + (pz-rz)*(pz-rz));
                    double ttot = use_t ? ((double)tt[(size_t)tti[2u*m]*ncells + id] +
                                           (double)tt[(size_t)tti[2u*m+1u]*ncells + id])
                                        : (rs + rr) * inv_v;
                    double u = (ttot - (double)d->t0) / (double)d->dt;
                    if (u < 0.0 || u > (double)(d->n_samples - 1u)) continue;
                    double w = tap;
                    if (!no_w) {
                        double rsc = fmax(rs, rmin), rrc = fmax(rr, rmin);
                        double ob = 0.5 * (fmax(pz - sz_p, 0.0) / rsc + fmax(pz - rz, 0.0) / rrc);
                        w = tap * ob / (rsc * rrc);
                    }
                    uint32_t k = (uint32_t)floor(u);
                    if (k >= d->n_samples - 1u) k = d->n_samples - 2u;
                    double f = u - (double)k;
                    const float *tm = tr + (size_t)m * d->n_samples;
                    double val;
                    if (d->interp == BM_GEO_INTERP_LINEAR) {
                        val = (1.0 - f) * tm[k] + f * tm[k + 1u];
                    } else {
                        uint32_t km1 = k > 0u ? k - 1u : 0u;
                        uint32_t kp2 = k + 2u < d->n_samples ? k + 2u : d->n_samples - 1u;
                        double f2 = f * f, f3 = f2 * f;
                        val = (-0.5*f + f2 - 0.5*f3)*tm[km1] + (1.0 - 2.5*f2 + 1.5*f3)*tm[k] +
                              (0.5*f + 2.0*f2 - 1.5*f3)*tm[k+1u] + (-0.5*f2 + 0.5*f3)*tm[kp2];
                    }
                    acc += w * val;
                }
                img[id] = acc;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Non-HW Tests: Validation, Error Priority, Physics Proofs, & 4-Thread TSan
// ---------------------------------------------------------------------------

static void test_validation_and_priority(void)
{
    bm_geo_params bad_p = {.threads = BM_GEO_MAX_THREADS + 1u, .flags = 0u};
    CHECK(bm_geo_params_check(&bad_p) == BM_ERR_RANGE);
    bm_geo_params bad_f = {.threads = 0u, .flags = 1u};
    CHECK(bm_geo_params_check(&bad_f) == BM_ERR_ARG);

    // Subnormal dx = 1e-39f -> 1/dx overflows -> BM_ERR_RANGE.
    bm_geo_acoustic_desc ad = {16u, 16u, 16u, 4u, 1u, 0u, 0u, 0u, 0u, 0u,
                               1.0e-39f, 10.0f, 10.0f, 1e-3f, 2000.0f, 0.0f,
                               0.0f, 0.0f};
    CHECK(bm_geo_acoustic_desc_check(&ad) == BM_ERR_RANGE);
    ad.dx = 10.0f;
    ad.pml_x = 8u; // 2*8 + 2 = 18 > 16 -> BM_ERR_RANGE.
    CHECK(bm_geo_acoustic_desc_check(&ad) == BM_ERR_RANGE);
    ad.pml_x = 0u;
    CHECK(bm_geo_acoustic_desc_check(&ad) == BM_OK);

    // CFL and Ricker helpers.
    CHECK(bm_geo_acoustic_cfl_dt(10.0f, 10.0f, 10.0f, 2000.0f) > 0.002f);
    CHECK(bm_geo_acoustic_cfl_dt(1e-39f, 10.0f, 10.0f, 2000.0f) == 0.0f);
    CHECK(bm_geo_elastic_cfl_dt(10.0f, 10.0f, 10.0f, 3000.0f) > 0.0015f);
    CHECK(fabsf(bm_geo_ricker_sample(0.1f, 15.0f, 0.1f) - 1.0f) < 1e-6f);

    // Deterministic NONFINITE > RANGE priority on CPU across all 5 ops!
    const size_t n8 = 64u; // 4x4x4
    float vp[64], up[64], uc[64], wav[4] = {1, 0, 0, 0};
    for (size_t i = 0u; i < n8; i++) { vp[i] = 2000.0f; up[i] = 0.0f; uc[i] = 0.0f; }
    bm_geo_acoustic_desc a4 = {4u, 4u, 4u, 2u, 1u, 1u, 0u, 0u, 0u, 0u,
                               10.0f, 10.0f, 10.0f, 1e-3f, 0.0f, 0.0f, 0.0f, 0.0f};
    uint32_t bad_rec[3] = {99u, 0u, 0u};
    float tr[4];
    vp[0] = -1.0f;      // RANGE at index 0
    vp[63] = NAN;       // NONFINITE at last index
    CHECK(bm_cpu_geo_acoustic_fdtd_f32(&a4, vp, up, uc, NULL, NULL, bad_rec, tr,
                                       NULL, NULL, NULL) == BM_ERR_NONFINITE);
    vp[63] = 2000.0f;
    CHECK(bm_cpu_geo_acoustic_fdtd_f32(&a4, vp, up, uc, NULL, NULL, bad_rec, tr,
                                       NULL, NULL, NULL) == BM_ERR_RANGE);
    // Overlap check.
    vp[0] = 2000.0f;
    uint32_t ok_rec[3] = {1u, 1u, 1u};
    CHECK(bm_cpu_geo_acoustic_fdtd_f32(&a4, vp, up, up, NULL, NULL, ok_rec, tr,
                                       NULL, NULL, NULL) == BM_ERR_ARG);

    // Elastic NONFINITE > RANGE.
    float med[192], vel[192], str[384];
    for (size_t i = 0u; i < n8; i++) {
        med[i] = 1e9f; med[n8 + i] = 1e9f; med[2u * n8 + i] = 5e-4f;
    }
    memset(vel, 0, sizeof vel);
    memset(str, 0, sizeof str);
    bm_geo_elastic_desc e4 = {4u, 4u, 4u, 2u, 0u, 0u, 0u, 0u, BM_GEO_SRC_FORCE_X,
                              99u, 0u, 0u, 0u, 10.0f, 10.0f, 10.0f, 1e-3f,
                              0.0f, 0.0f, 0.0f, 0.0f};
    med[0] = -1.0f; // RANGE
    med[3u * n8 - 1u] = INFINITY; // NONFINITE
    CHECK(bm_cpu_geo_elastic_fdtd_f32(&e4, med, vel, str, wav, NULL, NULL, NULL,
                                      NULL, NULL) == BM_ERR_NONFINITE);
    med[3u * n8 - 1u] = 5e-4f;
    CHECK(bm_cpu_geo_elastic_fdtd_f32(&e4, med, vel, str, wav, NULL, NULL, NULL,
                                      NULL, NULL) == BM_ERR_RANGE);

    // Eikonal NONFINITE > RANGE.
    float slow[64], tout[64], st0[1] = {-1.0f};
    for (size_t i = 0u; i < n8; i++) slow[i] = 5e-4f;
    bm_geo_eikonal_desc ik4 = {4u, 4u, 4u, 1u, 4u, 0u, 10.0f, 10.0f, 10.0f, 1e-5f};
    slow[0] = 0.0f;
    slow[63] = NAN;
    CHECK(bm_cpu_geo_eikonal3d_f32(&ik4, slow, bad_rec, st0, tout, NULL, NULL) ==
          BM_ERR_NONFINITE);
    slow[63] = 5e-4f;
    CHECK(bm_cpu_geo_eikonal3d_f32(&ik4, slow, bad_rec, st0, tout, NULL, NULL) ==
          BM_ERR_RANGE);

    // Kirchhoff NONFINITE > RANGE + normal tiny & overflow-proof large values.
    float ktr[16] = {0}, ksp[6] = {0}, krp[6] = {0}, kv[64], kimg[64];
    for (size_t i = 0u; i < n8; i++) kv[i] = 2000.0f;
    bm_geo_kirchhoff_desc kd4 = {4u, 4u, 4u, 2u, 8u, 0u, BM_GEO_TT_STRAIGHT_RAY,
                                 BM_GEO_INTERP_LINEAR, 0u, 0.0f, 0.0f, 0.0f,
                                 10.0f, 10.0f, 10.0f, 0.0f, 1e-3f, 2000.0f,
                                 0.0f, 0.0f, 0.0f};
    kv[0] = -1.0f;
    kv[63] = NAN;
    CHECK(bm_cpu_geo_kirchhoff_f32(&kd4, ktr, ksp, krp, kv, NULL, NULL, kimg,
                                   NULL, NULL) == BM_ERR_NONFINITE);
    kv[63] = 2000.0f;
    CHECK(bm_cpu_geo_kirchhoff_f32(&kd4, ktr, ksp, krp, kv, NULL, NULL, kimg,
                                   NULL, NULL) == BM_ERR_RANGE);

    // Overflow-proof scaled L2 energy check (1e20f wavefield -> finite l2_energy!).
    for (size_t i = 0u; i < n8; i++) { vp[i] = 2000.0f; up[i] = 0.0f; uc[i] = 1.0e20f; }
    a4.n_rec = 0u;
    bm_geo_acoustic_info ai = {0};
    CHECK(bm_cpu_geo_acoustic_fdtd_f32(&a4, vp, up, uc, NULL, NULL, NULL, NULL,
                                       NULL, NULL, &ai) == BM_OK);
    CHECK(isfinite(ai.max_abs_u) && isfinite(ai.l2_energy) && ai.l2_energy > 1e20);
}

static void test_cpu_acoustic_physics(void)
{
    // 1. Pure-double parity with heterogeneous vp, CPML, 2 shots, odd & even steps.
    bm_geo_acoustic_desc d = {20u, 18u, 16u, 9u, 2u, 4u, 4u, 4u, 4u, 0u,
                              10.0f, 11.0f, 9.0f, 1.2e-3f, 2400.0f, 1e-6f,
                              30.0f, 2.0f};
    const size_t ncells = (size_t)d.nx * d.ny * d.nz;
    uint32_t rng = 14001u;
    float *vp = (float *)malloc(ncells * sizeof(float));
    float *up0 = (float *)calloc(d.n_shots * ncells, sizeof(float));
    float *uc0 = (float *)calloc(d.n_shots * ncells, sizeof(float));
    float *up = (float *)malloc(d.n_shots * ncells * sizeof(float));
    float *uc = (float *)malloc(d.n_shots * ncells * sizeof(float));
    uint32_t src_xyz[6] = {9u, 8u, 7u, 11u, 9u, 8u};
    uint32_t rec_xyz[12] = {6u, 6u, 6u, 12u, 8u, 7u, 10u, 11u, 8u, 9u, 8u, 7u};
    float *wav = (float *)malloc(d.n_shots * d.n_steps * sizeof(float));
    float *tr = (float *)calloc(d.n_shots * d.n_rec * d.n_steps, sizeof(float));
    for (size_t i = 0u; i < ncells; i++) {
        vp[i] = 1800.0f + 500.0f * (0.5f + 0.5f * rand_sym(&rng));
    }
    for (uint32_t s = 0u; s < d.n_shots; s++)
        for (uint32_t t = 0u; t < d.n_steps; t++)
            wav[s * d.n_steps + t] = bm_geo_ricker_sample(t * d.dt, 25.0f, 0.004f) * (1.0f + 0.3f * s);
    memcpy(up, up0, d.n_shots * ncells * sizeof(float));
    memcpy(uc, uc0, d.n_shots * ncells * sizeof(float));
    bm_geo_acoustic_info info = {0};
    CHECK(bm_cpu_geo_acoustic_fdtd_f32(&d, vp, up, uc, src_xyz, wav, rec_xyz,
                                       tr, NULL, NULL, &info) == BM_OK);
    double *rup = (double *)malloc(d.n_shots * ncells * sizeof(double));
    double *ruc = (double *)malloc(d.n_shots * ncells * sizeof(double));
    double *rtr = (double *)calloc(d.n_shots * d.n_rec * d.n_steps, sizeof(double));
    ref_acoustic_d(&d, vp, up0, uc0, src_xyz, wav, rec_xyz, rup, ruc, rtr);
    double err_u = rel_l2_f32_vs_f64(uc, ruc, d.n_shots * ncells);
    double err_p = rel_l2_f32_vs_f64(up, rup, d.n_shots * ncells);
    double err_t = rel_l2_f32_vs_f64(tr, rtr, d.n_shots * d.n_rec * d.n_steps);
    CHECK(err_u < 1e-4 && err_p < 1e-4 && err_t < 1e-4);
    free(vp); free(up0); free(uc0); free(up); free(uc); free(wav); free(tr);
    free(rup); free(ruc); free(rtr);

    // 2. Analytical 3D Homogeneous Green's Function: t = r/v & 1/(4*pi*r) decay!
    const uint32_t N = 52u;
    const float h = 10.0f, v0 = 2000.0f;
    const float dt = 0.45f * bm_geo_acoustic_cfl_dt(h, h, h, v0);
    const uint32_t nsteps = 200u;
    const float f0 = 15.0f, t0 = 1.2f / f0;
    bm_geo_acoustic_desc gd = {N, N, N, nsteps, 1u, 2u, 8u, 8u, 8u, 0u,
                               h, h, h, dt, v0, 1e-6f, (float)GEO_TEST_PI * f0, 2.0f};
    const size_t gn = (size_t)N * N * N;
    float *gvp = (float *)malloc(gn * sizeof(float));
    for (size_t i = 0u; i < gn; i++) gvp[i] = v0;
    float *gup = (float *)calloc(gn, sizeof(float));
    float *guc = (float *)calloc(gn, sizeof(float));
    uint32_t gsrc[3] = {26u, 26u, 26u};
    uint32_t grec[6] = {33u, 26u, 26u, 39u, 26u, 26u}; // r1 = 70m, r2 = 130m
    float *gwav = (float *)malloc(nsteps * sizeof(float));
    float *gtr = (float *)calloc(2u * nsteps, sizeof(float));
    for (uint32_t t = 0u; t < nsteps; t++) gwav[t] = bm_geo_ricker_sample(t * dt, f0, t0);
    CHECK(bm_cpu_geo_acoustic_fdtd_f32(&gd, gvp, gup, guc, gsrc, gwav, grec,
                                       gtr, NULL, NULL, NULL) == BM_OK);
    uint32_t pk1 = 0u, pk2 = 0u;
    float mx1 = 0.0f, mx2 = 0.0f;
    for (uint32_t t = 0u; t < nsteps; t++) {
        if (gtr[t] > mx1) { mx1 = gtr[t]; pk1 = t; }
        if (gtr[nsteps + t] > mx2) { mx2 = gtr[nsteps + t]; pk2 = t; }
    }
    const double r1 = 70.0, r2 = 130.0;
    double t1_meas = (double)(pk1 + 1u) * dt, t2_meas = (double)(pk2 + 1u) * dt;
    double t1_want = t0 + r1 / v0, t2_want = t0 + r2 / v0;
    double g1_want = 1.0 / (4.0 * GEO_TEST_PI * v0 * v0 * r1);
    double g2_want = 1.0 / (4.0 * GEO_TEST_PI * v0 * v0 * r2);
    double ratio_1r = (r1 * mx1) / (r2 * mx2);
    printf("  [green3d] t1=%.4f(want %.4f) t2=%.4f(want %.4f) (r1*u1)/(r2*u2)=%.4f u1/G1=%.4f u2/G2=%.4f\n",
           t1_meas, t1_want, t2_meas, t2_want, ratio_1r, mx1 / g1_want, mx2 / g2_want);
    CHECK(fabs(t1_meas - t1_want) <= 1.6 * dt);
    CHECK(fabs(t2_meas - t2_want) <= 1.6 * dt);
    CHECK(fabs(ratio_1r - 1.0) < 0.05);
    CHECK(fabs(mx1 / g1_want - 1.0) < 0.08 && fabs(mx2 / g2_want - 1.0) < 0.08);
    free(gvp); free(gup); free(guc); free(gwav); free(gtr);

    // 3. > 50 dB CFS-CPML Absorption Proof (44^3 CPML vs 120^3 free-space ref).
    const uint32_t Ns = 44u, Nb = 120u, pml = 10u, nt_p = 240u;
    const float f_p = 18.0f, t0_p = 1.2f / f_p;
    const float dt_p = 0.45f * bm_geo_acoustic_cfl_dt(h, h, h, v0);
    bm_geo_acoustic_desc ds = {Ns, Ns, Ns, nt_p, 1u, 1u, pml, pml, pml, 0u,
                               h, h, h, dt_p, v0, 1e-6f,
                               (float)GEO_TEST_PI * f_p, 2.0f};
    bm_geo_acoustic_desc db = {Nb, Nb, Nb, nt_p, 1u, 1u, 0u, 0u, 0u, 0u,
                               h, h, h, dt_p, v0, 0.0f, 0.0f, 0.0f};
    size_t n_s = (size_t)Ns * Ns * Ns, n_b = (size_t)Nb * Nb * Nb;
    float *vps = (float *)malloc(n_s * sizeof(float));
    float *vpb = (float *)malloc(n_b * sizeof(float));
    for (size_t i = 0u; i < n_s; i++) vps[i] = v0;
    for (size_t i = 0u; i < n_b; i++) vpb[i] = v0;
    float *ups = (float *)calloc(n_s, sizeof(float)), *ucs = (float *)calloc(n_s, sizeof(float));
    float *upb = (float *)calloc(n_b, sizeof(float)), *ucb = (float *)calloc(n_b, sizeof(float));
    uint32_t ss[3] = {22u, 22u, 22u}, rs[3] = {30u, 22u, 22u}; // 4 cells from PML!
    uint32_t sb[3] = {60u, 60u, 60u}, rb[3] = {68u, 60u, 60u};
    float *pwav = (float *)malloc(nt_p * sizeof(float));
    float *trs = (float *)calloc(nt_p, sizeof(float)), *trb = (float *)calloc(nt_p, sizeof(float));
    for (uint32_t t = 0u; t < nt_p; t++) pwav[t] = bm_geo_ricker_sample(t * dt_p, f_p, t0_p);
    CHECK(bm_cpu_geo_acoustic_fdtd_f32(&ds, vps, ups, ucs, ss, pwav, rs, trs, NULL, NULL, NULL) == BM_OK);
    CHECK(bm_cpu_geo_acoustic_fdtd_f32(&db, vpb, upb, ucb, sb, pwav, rb, trb, NULL, NULL, NULL) == BM_OK);
    double peak_b = 0.0, max_err = 0.0;
    for (uint32_t t = 0u; t < nt_p; t++) {
        double ab = fabs((double)trb[t]);
        if (ab > peak_b) peak_b = ab;
        double e = fabs((double)trs[t] - (double)trb[t]);
        if (e > max_err) max_err = e;
    }
    double db_atten = 20.0 * log10((max_err + 1e-30) / (peak_b + 1e-30));
    printf("  [cpml3d] reflection=%.2f dB (max_err=%.3e peak=%.3e)\n", db_atten, max_err, peak_b);
    CHECK(db_atten < -50.0);
    free(vps); free(vpb); free(ups); free(ucs); free(upb); free(ucb);
    free(pwav); free(trs); free(trb);
}

static void test_cpu_elastic_physics(void)
{
    // 1. Pure-double parity with heterogeneous media, CPML, and free surface top.
    bm_geo_elastic_desc d = {18u, 16u, 14u, 7u, 3u, 4u, 4u, 4u,
                             BM_GEO_SRC_FORCE_X, 9u, 8u, 7u,
                             BM_GEO_ELASTIC_FREE_SURFACE_TOP, 10.0f, 10.5f,
                             9.5f, 1.0e-3f, 3200.0f, 1e-6f, 20.0f, 2.0f};
    const size_t ncells = (size_t)d.nx * d.ny * d.nz;
    uint32_t rng = 14002u;
    float *med = (float *)malloc(3u * ncells * sizeof(float));
    float *v0 = (float *)calloc(3u * ncells, sizeof(float));
    float *s0 = (float *)calloc(6u * ncells, sizeof(float));
    float *vel = (float *)calloc(3u * ncells, sizeof(float));
    float *str = (float *)calloc(6u * ncells, sizeof(float));
    float wav[7];
    for (size_t i = 0u; i < ncells; i++) {
        med[i] = 8.0e9f + 1.5e9f * (0.5f + 0.5f * rand_sym(&rng));
        med[ncells + i] = 4.0e9f + 1.0e9f * (0.5f + 0.5f * rand_sym(&rng));
        med[2u * ncells + i] = 1.0f / (2000.0f + 200.0f * rand_sym(&rng));
    }
    for (uint32_t t = 0u; t < d.n_steps; t++) wav[t] = 1.0e7f * bm_geo_ricker_sample(t * d.dt, 25.0f, 0.003f);
    uint32_t rec[9] = {10u, 8u, 7u, 9u, 10u, 7u, 9u, 8u, 0u};
    float *tr = (float *)calloc(3u * d.n_rec * d.n_steps, sizeof(float));
    bm_geo_elastic_info info = {0};
    CHECK(bm_cpu_geo_elastic_fdtd_f32(&d, med, vel, str, wav, rec, tr, NULL,
                                      NULL, &info) == BM_OK);
    // Verify free-surface szz(z == 0) == 0!
    for (size_t i = 0u; i < (size_t)d.nx * d.ny; i++) {
        CHECK(str[2u * ncells + i] == 0.0f);
    }
    double *rv = (double *)malloc(3u * ncells * sizeof(double));
    double *rs = (double *)malloc(6u * ncells * sizeof(double));
    double *rt = (double *)calloc(3u * d.n_rec * d.n_steps, sizeof(double));
    ref_elastic_d(&d, med, v0, s0, wav, rec, rv, rs, rt);
    CHECK(rel_l2_f32_vs_f64(vel, rv, 3u * ncells) < 1e-4);
    CHECK(rel_l2_f32_vs_f64(str, rs, 6u * ncells) < 1e-4);
    CHECK(rel_l2_f32_vs_f64(tr, rt, 3u * d.n_rec * d.n_steps) < 1e-4);
    free(med); free(v0); free(s0); free(vel); free(str); free(tr);
    free(rv); free(rs); free(rt);

    // 2. Exact P-wave (vp = 3000) & S-wave (vs = 1500) Separation Proof!
    const uint32_t N = 56u, nt = 280u;
    const float h = 10.0f, rho = 2000.0f, vp = 3000.0f, vs = 1500.0f;
    const float mu_v = rho * vs * vs, lam_v = rho * (vp * vp - 2.0f * vs * vs);
    const float dt = 0.45f * bm_geo_elastic_cfl_dt(h, h, h, vp);
    const float f0 = 20.0f, t0 = 1.2f / f0;
    bm_geo_elastic_desc ed = {N, N, N, nt, 2u, 6u, 6u, 6u, BM_GEO_SRC_FORCE_X,
                              24u, 24u, 24u, 0u, h, h, h, dt, vp, 1e-6f,
                              (float)GEO_TEST_PI * f0, 2.0f};
    const size_t en = (size_t)N * N * N;
    float *em = (float *)malloc(3u * en * sizeof(float));
    for (size_t i = 0u; i < en; i++) {
        em[i] = lam_v; em[en + i] = mu_v; em[2u * en + i] = 1.0f / rho;
    }
    float *ev = (float *)calloc(3u * en, sizeof(float));
    float *es = (float *)calloc(6u * en, sizeof(float));
    float *ew = (float *)malloc(nt * sizeof(float));
    for (uint32_t t = 0u; t < nt; t++) ew[t] = 1.0e8f * bm_geo_ricker_sample(t * dt, f0, t0);
    // Far-field: inline along X (+18 cells = 180 m -> pure P), transverse along Y (+18 cells = 180 m -> pure S).
    uint32_t erec[6] = {42u, 24u, 24u, 24u, 42u, 24u};
    float *etr = (float *)calloc(3u * 2u * nt, sizeof(float));
    CHECK(bm_cpu_geo_elastic_fdtd_f32(&ed, em, ev, es, ew, erec, etr, NULL,
                                      NULL, NULL) == BM_OK);
    // Integrate velocity -> displacement u(t) whose far-field Green's peak is at t0 + r/v.
    uint32_t pk_p = 0u, pk_s = 0u;
    double mx_p = 0.0, mx_s = 0.0, up_acc = 0.0, us_acc = 0.0;
    for (uint32_t t = 0u; t < nt; t++) {
        up_acc += (double)etr[t] * dt;        // rec 0 ux (inline P)
        us_acc += (double)etr[nt + t] * dt;   // rec 1 ux (transverse S)
        if (fabs(up_acc) > mx_p) { mx_p = fabs(up_acc); pk_p = t; }
        if (fabs(us_acc) > mx_s) { mx_s = fabs(us_acc); pk_s = t; }
    }
    double tp_m = (pk_p + 0.5) * dt, ts_m = (pk_s + 0.5) * dt;
    double tp_w = t0 + 180.0 / vp, ts_w = t0 + 180.0 / vs;
    printf("  [elastic P/S] tP=%.4f(want %.4f) tS=%.4f(want %.4f) vP/vS=%.3f\n",
           tp_m, tp_w, ts_m, ts_w, (ts_m - t0) / (tp_m - t0));
    CHECK(fabs(tp_m - tp_w) <= 3.5 * dt);
    CHECK(fabs(ts_m - ts_w) <= 3.5 * dt);
    CHECK(fabs((ts_m - t0) / (tp_m - t0) - 2.0) < 0.03);
    CHECK(ts_m > tp_m + 0.05);

    // 3. Exact mu == 0 Acoustic-Limit Reduction Proof!
    for (size_t i = 0u; i < en; i++) {
        em[i] = rho * vp * vp; em[en + i] = 0.0f; em[2u * en + i] = 1.0f / rho;
    }
    memset(ev, 0, 3u * en * sizeof(float));
    memset(es, 0, 6u * en * sizeof(float));
    ed.src_kind = BM_GEO_SRC_EXPLOSIVE;
    ed.n_steps = 40u;
    ed.n_rec = 0u;
    CHECK(bm_cpu_geo_elastic_fdtd_f32(&ed, em, ev, es, ew, NULL, NULL, NULL,
                                      NULL, NULL) == BM_OK);
    float max_shear = 0.0f, max_aniso = 0.0f, max_norm = 0.0f;
    for (size_t i = 0u; i < en; i++) {
        max_shear = fmaxf(max_shear, fabsf(es[3u * en + i]));
        max_shear = fmaxf(max_shear, fabsf(es[4u * en + i]));
        max_shear = fmaxf(max_shear, fabsf(es[5u * en + i]));
        max_aniso = fmaxf(max_aniso, fabsf(es[i] - es[en + i]));
        max_aniso = fmaxf(max_aniso, fabsf(es[i] - es[2u * en + i]));
        max_norm = fmaxf(max_norm, fabsf(es[i]));
    }
    printf("  [elastic mu=0] max_norm=%.3e max_shear=%.3e max_aniso=%.3e\n",
           max_norm, max_shear, max_aniso);
    CHECK(max_norm > 0.0f && max_shear == 0.0f && max_aniso <= 1e-5f * max_norm);
    free(em); free(ev); free(es); free(ew); free(etr);
}

static void test_cpu_rtm_physics(void)
{
    // 1. Compact boundary-strip RTM vs full-volume pure-double RTM (pml > 0, norm & FWI)!
    bm_geo_rtm_desc d = {20u, 18u, 16u, 12u, 6u, 10u, 9u, 6u, 4u, 4u, 4u, 0u,
                         10.0f, 10.0f, 10.0f, 1.5e-3f, 1e-5f, 2200.0f, 1e-6f,
                         25.0f, 2.0f};
    const size_t ncells = (size_t)d.nx * d.ny * d.nz;
    uint32_t rng = 14003u;
    float *vp = (float *)malloc(ncells * sizeof(float));
    float *wav = (float *)malloc(d.n_steps * sizeof(float));
    uint32_t rec_xyz[18] = {6,6,6, 8,6,6, 10,6,6, 12,6,6, 10,9,6, 12,11,6};
    float *rdata = (float *)malloc(d.n_rec * d.n_steps * sizeof(float));
    float *img = (float *)malloc(ncells * sizeof(float));
    float *ill = (float *)malloc(ncells * sizeof(float));
    double *rimg = (double *)malloc(ncells * sizeof(double));
    for (size_t i = 0u; i < ncells; i++) vp[i] = 1900.0f + 300.0f * (0.5f + 0.5f * rand_sym(&rng));
    for (uint32_t k = 0u; k < d.n_steps; k++) wav[k] = bm_geo_ricker_sample(k * d.dt, 25.0f, 0.005f);
    for (size_t i = 0u; i < (size_t)d.n_rec * d.n_steps; i++) rdata[i] = rand_sym(&rng);

    bm_geo_rtm_info info = {0};
    CHECK(bm_cpu_geo_rtm_f32(&d, vp, wav, rec_xyz, rdata, img, ill, NULL, &info) == BM_OK);
    ref_rtm_fullvol_d(&d, vp, wav, rec_xyz, rdata, rimg);
    double err_n = rel_l2_f32_vs_f64(img, rimg, ncells);
    printf("  [rtm bnd-vs-fullvol] norm rel_l2=%.3e bnd_bytes=%zu\n",
           err_n, bm_geo_rtm_boundary_bytes(&d));
    CHECK(err_n < 1e-4);

    // Also FWI gradient mode.
    d.flags = BM_GEO_RTM_FWI_GRAD;
    CHECK(bm_cpu_geo_rtm_f32(&d, vp, wav, rec_xyz, rdata, img, NULL, NULL, NULL) == BM_OK);
    ref_rtm_fullvol_d(&d, vp, wav, rec_xyz, rdata, rimg);
    CHECK(rel_l2_f32_vs_f64(img, rimg, ncells) < 1e-4);

    // 2. Exact Discrete Adjoint Dot-Product Identity <F dm, r> == <dm, F* r> (< 1e-4)!
    bm_geo_rtm_desc ad = {16u, 14u, 12u, 14u, 6u, 8u, 7u, 4u, 0u, 0u, 0u,
                          BM_GEO_RTM_UNNORMALIZED, 10.0f, 10.0f, 10.0f, 1.5e-3f,
                          0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    const size_t an = (size_t)ad.nx * ad.ny * ad.nz;
    const size_t sy = ad.nx, sz = (size_t)ad.nx * ad.ny;
    float *avp = (float *)malloc(an * sizeof(float));
    float *dm = (float *)malloc(an * sizeof(float));
    float *awav = (float *)malloc(ad.n_steps * sizeof(float));
    float *ar = (float *)malloc(ad.n_rec * ad.n_steps * sizeof(float));
    float *adj_out = (float *)malloc(an * sizeof(float));
    uint32_t arec[18] = {4,4,4, 6,5,4, 8,6,4, 10,7,4, 11,8,5, 5,9,6};
    for (size_t i = 0u; i < an; i++) {
        avp[i] = 1800.0f + 500.0f * (0.5f + 0.5f * rand_sym(&rng));
        dm[i] = rand_sym(&rng);
    }
    for (uint32_t k = 0u; k < ad.n_steps; k++) awav[k] = bm_geo_ricker_sample(k * ad.dt, 25.0f, 0.006f);
    for (size_t i = 0u; i < (size_t)ad.n_rec * ad.n_steps; i++) ar[i] = rand_sym(&rng);

    CHECK(bm_cpu_geo_rtm_f32(&ad, avp, awav, arec, ar, adj_out, NULL, NULL, NULL) == BM_OK);

    // Compute exact forward Born operator F(dm) in double using background source S^{k+1}.
    double *sp = (double *)calloc(an, sizeof(double)), *sc = (double *)calloc(an, sizeof(double)),
           *sn = (double *)calloc(an, sizeof(double));
    double *dp = (double *)calloc(an, sizeof(double)), *dc = (double *)calloc(an, sizeof(double)),
           *dn = (double *)calloc(an, sizeof(double));
    double dt2 = (double)ad.dt * (double)ad.dt;
    double ssc = dt2 / ((double)ad.dx * ad.dy * ad.dz);
    double inv2 = 1.0 / ((double)ad.dx * ad.dx);
    size_t asid = (size_t)ad.src_z * sz + (size_t)ad.src_y * sy + ad.src_x;
    double dot_lhs = 0.0;
    for (uint32_t k = 0u; k < ad.n_steps; k++) {
        for (uint32_t z = 0u; z < ad.nz; z++)
            for (uint32_t y = 0u; y < ad.ny; y++)
                for (uint32_t x = 0u; x < ad.nx; x++) {
                    size_t id = z * sz + y * sy + x;
                    double lap_s = (ref_fd8_1d(sc + z*sz + y*sy, 1, (int32_t)x, (int32_t)ad.nx) +
                                    ref_fd8_1d(sc + z*sz + x, (ptrdiff_t)sy, (int32_t)y, (int32_t)ad.ny) +
                                    ref_fd8_1d(sc + y*sy + x, (ptrdiff_t)sz, (int32_t)z, (int32_t)ad.nz)) * inv2;
                    double lap_d = (ref_fd8_1d(dc + z*sz + y*sy, 1, (int32_t)x, (int32_t)ad.nx) +
                                    ref_fd8_1d(dc + z*sz + x, (ptrdiff_t)sy, (int32_t)y, (int32_t)ad.ny) +
                                    ref_fd8_1d(dc + y*sy + x, (ptrdiff_t)sz, (int32_t)z, (int32_t)ad.nz)) * inv2;
                    double v2 = (double)avp[id] * (double)avp[id];
                    sn[id] = 2.0 * sc[id] - sp[id] + dt2 * v2 * lap_s;
                    if (id == asid) sn[id] += ssc * (double)awav[k];
                    dn[id] = 2.0 * dc[id] - dp[id] + dt2 * v2 * lap_d + dt2 * v2 * ((double)dm[id] * sn[id]);
                }
        for (uint32_t r = 0u; r < ad.n_rec; r++) {
            size_t ri = (size_t)arec[3u*r+2u] * sz + (size_t)arec[3u*r+1u] * sy + arec[3u*r];
            dot_lhs += dn[ri] * (double)ar[(size_t)r * ad.n_steps + k];
        }
        memcpy(sp, sc, an * sizeof(double)); memcpy(sc, sn, an * sizeof(double));
        memcpy(dp, dc, an * sizeof(double)); memcpy(dc, dn, an * sizeof(double));
    }
    double dot_rhs = 0.0;
    for (size_t i = 0u; i < an; i++) dot_rhs += (double)dm[i] * (double)adj_out[i];
    double adj_err = fabs(dot_lhs - dot_rhs) / fmax(fabs(dot_lhs), fabs(dot_rhs));
    printf("  [rtm adjoint] <F dm, r>=%.6e <dm, F* r>=%.6e rel_err=%.3e\n",
           dot_lhs, dot_rhs, adj_err);
    CHECK(fabs(dot_lhs) > 0.0 && adj_err < 1e-4);
    free(avp); free(dm); free(awav); free(ar); free(adj_out);
    free(sp); free(sc); free(sn); free(dp); free(dc); free(dn);
    free(vp); free(wav); free(rdata); free(img); free(ill); free(rimg);

    // 3. Exact 2-Layer Reflector-Depth Recovery Proof!
    const uint32_t Nx = 32u, Ny = 32u, Nz = 36u, nt = 260u, pml = 6u;
    const uint32_t z_src = 8u, z_ref = 20u;
    const float h = 10.0f, v_top = 2000.0f, v_bot = 2600.0f;
    const float dt_r = 0.45f * bm_geo_acoustic_cfl_dt(h, h, h, v_bot);
    const float f0 = 20.0f, t0 = 1.2f / f0;
    const size_t ln = (size_t)Nx * Ny * Nz;
    const uint32_t nrec = 25u;
    uint32_t lrec[75];
    uint32_t ri_cnt = 0u;
    for (uint32_t ry = 10u; ry <= 22u; ry += 3u)
        for (uint32_t rx = 10u; rx <= 22u; rx += 3u) {
            lrec[3u * ri_cnt] = rx;
            lrec[3u * ri_cnt + 1u] = ry;
            lrec[3u * ri_cnt + 2u] = z_src;
            ri_cnt++;
        }
    float *v_bg = (float *)malloc(ln * sizeof(float));
    float *v_tr = (float *)malloc(ln * sizeof(float));
    for (uint32_t z = 0u; z < Nz; z++)
        for (uint32_t y = 0u; y < Ny; y++)
            for (uint32_t x = 0u; x < Nx; x++) {
                size_t id = ((size_t)z * Ny + y) * Nx + x;
                v_bg[id] = v_top;
                v_tr[id] = (z < z_ref) ? v_top : v_bot;
            }
    float *lwav = (float *)malloc(nt * sizeof(float));
    for (uint32_t k = 0u; k < nt; k++) lwav[k] = bm_geo_ricker_sample(k * dt_r, f0, t0);
    bm_geo_acoustic_desc fad = {Nx, Ny, Nz, nt, 1u, nrec, pml, pml, pml, 0u,
                                h, h, h, dt_r, v_bot, 1e-6f,
                                (float)GEO_TEST_PI * f0, 2.0f};
    uint32_t lsrc[3] = {16u, 16u, z_src};
    float *u1 = (float *)calloc(ln, sizeof(float)), *u2 = (float *)calloc(ln, sizeof(float));
    float *d_tr = (float *)calloc((size_t)nrec * nt, sizeof(float));
    float *d_bg = (float *)calloc((size_t)nrec * nt, sizeof(float));
    CHECK(bm_cpu_geo_acoustic_fdtd_f32(&fad, v_tr, u1, u2, lsrc, lwav, lrec, d_tr, NULL, NULL, NULL) == BM_OK);
    memset(u1, 0, ln * sizeof(float)); memset(u2, 0, ln * sizeof(float));
    CHECK(bm_cpu_geo_acoustic_fdtd_f32(&fad, v_bg, u1, u2, lsrc, lwav, lrec, d_bg, NULL, NULL, NULL) == BM_OK);
    for (size_t i = 0u; i < (size_t)nrec * nt; i++) d_tr[i] -= d_bg[i];

    bm_geo_rtm_desc rd = {Nx, Ny, Nz, nt, nrec, 16u, 16u, z_src, pml, pml, pml,
                          0u, h, h, h, dt_r, 1e-12f, v_top, 1e-6f,
                          (float)GEO_TEST_PI * f0, 2.0f};
    float *limg = (float *)calloc(ln, sizeof(float));
    CHECK(bm_cpu_geo_rtm_f32(&rd, v_bg, lwav, lrec, d_tr, limg, NULL, NULL, NULL) == BM_OK);
    uint32_t best_z = 0u;
    float best_v = -1.0f;
    for (uint32_t z = z_src + 4u; z < Nz - pml; z++) {
        float val = fabsf(limg[((size_t)z * Ny + 16u) * Nx + 16u]);
        if (val > best_v) { best_v = val; best_z = z; }
    }
    printf("  [rtm 2-layer] imaged reflector depth z=%u (true z=%u, peak=%.3e)\n",
           best_z, z_ref, best_v);
    CHECK(best_z >= z_ref - 1u && best_z <= z_ref + 1u);
    free(v_bg); free(v_tr); free(lwav); free(u1); free(u2); free(d_tr); free(d_bg); free(limg);
}

static void test_cpu_eikonal_physics(void)
{
    // 1. Pure-double parity on heterogeneous 3D slowness + multi-source + t0.
    bm_geo_eikonal_desc d = {20u, 18u, 16u, 2u, 16u,
                             BM_GEO_EIKONAL_INIT_NEIGHBORHOOD, 10.0f, 12.0f,
                             9.0f, 1e-5f};
    const size_t ncells = (size_t)d.nx * d.ny * d.nz;
    uint32_t rng = 14004u;
    float *slow = (float *)malloc(ncells * sizeof(float));
    float *tout = (float *)malloc(ncells * sizeof(float));
    double *tref = (double *)malloc(ncells * sizeof(double));
    for (size_t i = 0u; i < ncells; i++) {
        slow[i] = 1.0f / (1500.0f + 1000.0f * (0.5f + 0.5f * rand_sym(&rng)));
    }
    uint32_t src[6] = {4u, 5u, 3u, 15u, 12u, 11u};
    float st0[2] = {0.0f, 0.015f};
    bm_geo_eikonal_info info = {0};
    CHECK(bm_cpu_geo_eikonal3d_f32(&d, slow, src, st0, tout, NULL, &info) == BM_OK);
    CHECK(info.converged == 1u);
    ref_eikonal_d(&d, slow, src, st0, tref);
    CHECK(rel_l2_f32_vs_f64(tout, tref, ncells) < 1e-4);
    free(slow); free(tout); free(tref);

    // 2. Exact homogeneous Euclidean T(x) = ||x - x0|| / v + O(h) convergence.
    const uint32_t N = 48u;
    const float h = 10.0f, v = 2500.0f;
    const size_t gn = (size_t)N * N * N;
    float *hs = (float *)malloc(gn * sizeof(float));
    float *ht = (float *)malloc(gn * sizeof(float));
    for (size_t i = 0u; i < gn; i++) hs[i] = 1.0f / v;
    uint32_t hsrc[3] = {24u, 24u, 24u};
    bm_geo_eikonal_desc hd = {N, N, N, 1u, 16u, BM_GEO_EIKONAL_INIT_NEIGHBORHOOD,
                              h, h, h, 1e-6f};
    CHECK(bm_cpu_geo_eikonal3d_f32(&hd, hs, hsrc, NULL, ht, NULL, NULL) == BM_OK);
    double num = 0.0, den = 0.0, axis_err = 0.0;
    for (uint32_t z = 0u; z < N; z++)
        for (uint32_t y = 0u; y < N; y++)
            for (uint32_t x = 0u; x < N; x++) {
                double dx = ((double)x - 24.0) * h, dy = ((double)y - 24.0) * h,
                       dz = ((double)z - 24.0) * h;
                double tw = sqrt(dx * dx + dy * dy + dz * dz) / v;
                double tg = (double)ht[((size_t)z * N + y) * N + x];
                num += (tg - tw) * (tg - tw);
                den += tw * tw;
                if ((y == 24u && z == 24u) || (x == 24u && z == 24u) ||
                    (x == 24u && y == 24u)) {
                    axis_err = fmax(axis_err, fabs(tg - tw));
                }
            }
    double hom_rel = sqrt(num / den);
    // Also verify grid-refinement convergence (N=24 -> N=48).
    const uint32_t Nc = 24u;
    const size_t cn = (size_t)Nc * Nc * Nc;
    float *cs = (float *)malloc(cn * sizeof(float)), *ct = (float *)malloc(cn * sizeof(float));
    for (size_t i = 0u; i < cn; i++) cs[i] = 1.0f / v;
    uint32_t csrc[3] = {12u, 12u, 12u};
    bm_geo_eikonal_desc cd = {Nc, Nc, Nc, 1u, 16u, BM_GEO_EIKONAL_INIT_NEIGHBORHOOD,
                              2.0f * h, 2.0f * h, 2.0f * h, 1e-6f};
    CHECK(bm_cpu_geo_eikonal3d_f32(&cd, cs, csrc, NULL, ct, NULL, NULL) == BM_OK);
    double cnum = 0.0, cden = 0.0;
    for (uint32_t z = 0u; z < Nc; z++)
        for (uint32_t y = 0u; y < Nc; y++)
            for (uint32_t x = 0u; x < Nc; x++) {
                double dx = ((double)x - 12.0) * 2.0 * h, dy = ((double)y - 12.0) * 2.0 * h,
                       dz = ((double)z - 12.0) * 2.0 * h;
                double tw = sqrt(dx * dx + dy * dy + dz * dz) / v;
                double tg = (double)ct[((size_t)z * Nc + y) * Nc + x];
                cnum += (tg - tw) * (tg - tw); cden += tw * tw;
            }
    double coarse_rel = sqrt(cnum / cden);
    free(cs); free(ct);
    printf("  [eikonal hom] rel_l2(48^3)=%.4f rel_l2(24^3)=%.4f axis_err=%.3e\n",
           hom_rel, coarse_rel, axis_err);
    CHECK(axis_err < 1e-5 && hom_rel < 0.05 && hom_rel < 0.7 * coarse_rel);

    // 3. Exact Closed-Form Constant-Gradient v(z) = v0 + g*z arccosh Proof!
    const double v0 = 1500.0, g = 2.0;
    const uint32_t sx0 = 24u, sy0 = 24u, sz0 = 4u;
    for (uint32_t z = 0u; z < N; z++) {
        double vz = v0 + g * ((double)z * h);
        for (uint32_t y = 0u; y < N; y++)
            for (uint32_t x = 0u; x < N; x++)
                hs[((size_t)z * N + y) * N + x] = (float)(1.0 / vz);
    }
    uint32_t gsrc[3] = {sx0, sy0, sz0};
    CHECK(bm_cpu_geo_eikonal3d_f32(&hd, hs, gsrc, NULL, ht, NULL, NULL) == BM_OK);
    double vz0 = v0 + g * ((double)sz0 * h);
    num = 0.0; den = 0.0;
    for (uint32_t z = 0u; z < N; z++) {
        double vz = v0 + g * ((double)z * h);
        for (uint32_t y = 0u; y < N; y++)
            for (uint32_t x = 0u; x < N; x++) {
                double dx = ((double)x - sx0) * h, dy = ((double)y - sy0) * h,
                       dz = ((double)z - sz0) * h;
                double r2 = dx * dx + dy * dy + dz * dz;
                double tw = acosh(1.0 + (g * g * r2) / (2.0 * vz0 * vz)) / g;
                double tg = (double)ht[((size_t)z * N + y) * N + x];
                num += (tg - tw) * (tg - tw);
                den += tw * tw;
            }
    }
    double grad_rel = sqrt(num / den);
    printf("  [eikonal linear-vz arccosh] rel_l2=%.4f\n", grad_rel);
    CHECK(grad_rel < 0.04);
    free(hs); free(ht);
}

static void test_cpu_kirchhoff_physics(void)
{
    // 1. Pure-double parity across STRAIGHT_RAY (v_rms) & TABLES + LINEAR/CUBIC + taper.
    bm_geo_kirchhoff_desc d = {16u, 14u, 18u, 32u, 128u, 0u,
                               BM_GEO_TT_STRAIGHT_RAY, BM_GEO_INTERP_CUBIC, 0u,
                               0.0f, 0.0f, 0.0f, 10.0f, 10.0f, 10.0f, 0.0f,
                               2e-3f, 2000.0f, 5.0f, 140.0f, 100.0f};
    const size_t ncells = (size_t)d.nx * d.ny * d.nz;
    uint32_t rng = 14005u;
    float *tr = (float *)malloc(d.n_traces * d.n_samples * sizeof(float));
    float *sp = (float *)malloc(d.n_traces * 3u * sizeof(float));
    float *rp = (float *)malloc(d.n_traces * 3u * sizeof(float));
    float *vrms = (float *)malloc(ncells * sizeof(float));
    float *img = (float *)malloc(ncells * sizeof(float));
    double *rimg = (double *)malloc(ncells * sizeof(double));
    for (size_t i = 0u; i < (size_t)d.n_traces * d.n_samples; i++) tr[i] = rand_sym(&rng);
    for (uint32_t m = 0u; m < d.n_traces; m++) {
        sp[3u*m] = 150.0f * (0.5f + 0.5f * rand_sym(&rng));
        sp[3u*m+1u] = 130.0f * (0.5f + 0.5f * rand_sym(&rng));
        sp[3u*m+2u] = 0.0f;
        rp[3u*m] = 150.0f * (0.5f + 0.5f * rand_sym(&rng));
        rp[3u*m+1u] = 130.0f * (0.5f + 0.5f * rand_sym(&rng));
        rp[3u*m+2u] = 0.0f;
    }
    for (size_t i = 0u; i < ncells; i++) vrms[i] = 1800.0f + 400.0f * (0.5f + 0.5f * rand_sym(&rng));
    bm_geo_kirchhoff_info info = {0};
    CHECK(bm_cpu_geo_kirchhoff_f32(&d, tr, sp, rp, vrms, NULL, NULL, img, NULL, &info) == BM_OK);
    ref_kirchhoff_d(&d, tr, sp, rp, vrms, NULL, NULL, rimg);
    CHECK(rel_l2_f32_vs_f64(img, rimg, ncells) < 1e-4);

    // Also TABLES mode with LINEAR interp.
    bm_geo_kirchhoff_desc dt = d;
    dt.tt_mode = BM_GEO_TT_TABLES;
    dt.n_tt_tables = 4u;
    dt.interp = BM_GEO_INTERP_LINEAR;
    float *tt = (float *)malloc(dt.n_tt_tables * ncells * sizeof(float));
    uint32_t *tti = (uint32_t *)malloc(dt.n_traces * 2u * sizeof(uint32_t));
    for (size_t i = 0u; i < dt.n_tt_tables * ncells; i++) tt[i] = 0.05f + 0.05f * (0.5f + 0.5f * rand_sym(&rng));
    for (uint32_t m = 0u; m < dt.n_traces; m++) { tti[2u*m] = m % 4u; tti[2u*m+1u] = (m + 1u) % 4u; }
    CHECK(bm_cpu_geo_kirchhoff_f32(&dt, tr, sp, rp, NULL, tt, tti, img, NULL, NULL) == BM_OK);
    ref_kirchhoff_d(&dt, tr, sp, rp, NULL, tt, tti, rimg);
    CHECK(rel_l2_f32_vs_f64(img, rimg, ncells) < 1e-4);
    free(tr); free(sp); free(rp); free(vrms); free(img); free(rimg); free(tt); free(tti);

    // 2. Exact 3D Point-Diffractor Focusing Proof at (xd, yd, zd) = (160, 140, 180)!
    const uint32_t Nx = 32u, Ny = 28u, Nz = 30u, nt = 100u, ns = 256u;
    const float h = 10.0f, v = 2000.0f, dt_s = 1.5e-3f, f0 = 40.0f;
    const float xd = 160.0f, yd = 140.0f, zd = 180.0f;
    float *dtr = (float *)calloc((size_t)nt * ns, sizeof(float));
    float *dsp = (float *)malloc(nt * 3u * sizeof(float));
    float *drp = (float *)malloc(nt * 3u * sizeof(float));
    uint32_t m = 0u;
    for (uint32_t iy = 0u; iy < 10u; iy++) {
        for (uint32_t ix = 0u; ix < 10u; ix++) {
            float sx = 10.0f + ix * 32.0f, sy = 10.0f + iy * 28.0f;
            float rx = 15.0f + ((ix * 3u + iy * 7u) % 10u) * 31.0f;
            float ry = 15.0f + ((ix * 7u + iy * 3u) % 10u) * 26.0f;
            dsp[3u*m] = sx; dsp[3u*m+1u] = sy; dsp[3u*m+2u] = 0.0f;
            drp[3u*m] = rx; drp[3u*m+1u] = ry; drp[3u*m+2u] = 0.0f;
            float rs = sqrtf((xd-sx)*(xd-sx) + (yd-sy)*(yd-sy) + zd*zd);
            float rr = sqrtf((xd-rx)*(xd-rx) + (yd-ry)*(yd-ry) + zd*zd);
            float td = (rs + rr) / v;
            for (uint32_t k = 0u; k < ns; k++) {
                dtr[(size_t)m * ns + k] = bm_geo_ricker_sample(k * dt_s, f0, td);
            }
            m++;
        }
    }
    bm_geo_kirchhoff_desc pd = {Nx, Ny, Nz, nt, ns, 0u, BM_GEO_TT_STRAIGHT_RAY,
                                BM_GEO_INTERP_CUBIC, 0u, 0.0f, 0.0f, 0.0f,
                                h, h, h, 0.0f, dt_s, v, h, 0.0f, 0.0f};
    const size_t pn = (size_t)Nx * Ny * Nz;
    float *pimg = (float *)calloc(pn, sizeof(float));
    CHECK(bm_cpu_geo_kirchhoff_f32(&pd, dtr, dsp, drp, NULL, NULL, NULL, pimg, NULL, NULL) == BM_OK);
    uint32_t bx = 0u, by = 0u, bz = 0u;
    float bval = -1.0f;
    double l2_bg = 0.0;
    for (uint32_t z = 0u; z < Nz; z++)
        for (uint32_t y = 0u; y < Ny; y++)
            for (uint32_t x = 0u; x < Nx; x++) {
                float val = pimg[((size_t)z * Ny + y) * Nx + x];
                if (val > bval) { bval = val; bx = x; by = y; bz = z; }
                l2_bg += (double)val * (double)val;
            }
    double rms = sqrt(l2_bg / (double)pn);
    printf("  [kirchhoff diffractor] peak=(%u,%u,%u) want=(16,14,18) peak/rms=%.2f\n",
           bx, by, bz, bval / rms);
    CHECK(bx == 16u && by == 14u && bz == 18u && (bval / rms) > 10.0);
    free(dtr); free(dsp); free(drp); free(pimg);

    // 3. Exact aperture_taper == aperture_max boundary inside a 4-wide NEON lane!
    // Midpoint at (0,0), grid x = {0, 10, 20, 30} -> x=20 hits h2 == ap_max2 == ap_tap2
    // while x=0,10 are strictly inside. Must match pure-double reference (0.0 at x=20).
    bm_geo_kirchhoff_desc bd = {4u, 1u, 2u, 1u, 16u, 0u, BM_GEO_TT_STRAIGHT_RAY,
                                BM_GEO_INTERP_LINEAR, 0u, 0.0f, 0.0f, 10.0f,
                                10.0f, 10.0f, 10.0f, 0.0f, 1e-3f, 2000.0f,
                                5.0f, 20.0f, 20.0f};
    float btr[16];
    for (int k = 0; k < 16; k++) btr[k] = 1.0f;
    float bsp[3] = {0.0f, 0.0f, 0.0f}, brp[3] = {0.0f, 0.0f, 0.0f};
    float bimg[8] = {0};
    double bref[8] = {0};
    CHECK(bm_cpu_geo_kirchhoff_f32(&bd, btr, bsp, brp, NULL, NULL, NULL, bimg,
                                   NULL, NULL) == BM_OK);
    ref_kirchhoff_d(&bd, btr, bsp, brp, NULL, NULL, NULL, bref);
    CHECK(bimg[0] > 0.0f && bimg[1] > 0.0f && bimg[2] == 0.0f && bimg[3] == 0.0f);
    CHECK(rel_l2_f32_vs_f64(bimg, bref, 8u) < 1e-5);
}

typedef struct cpu_tsan_arg {
    uint32_t tid;
    int ok;
} cpu_tsan_arg;

static void *cpu_tsan_worker(void *p)
{
    cpu_tsan_arg *A = (cpu_tsan_arg *)p;
    A->ok = 1;
    const uint32_t n = 10u;
    const size_t nc = (size_t)n * n * n;
    bm_geo_params pr = {.threads = 2u, .flags = 0u};
    float *vp = (float *)malloc(nc * sizeof(float));
    float *up = (float *)calloc(nc, sizeof(float));
    float *uc = (float *)calloc(nc, sizeof(float));
    for (size_t i = 0u; i < nc; i++) vp[i] = 2000.0f + (float)A->tid * 10.0f;
    float wav[4] = {1.0f, 0.5f, -0.2f, 0.0f};
    uint32_t sxyz[3] = {5u, 5u, 5u};
    bm_geo_acoustic_desc ad = {n, n, n, 4u, 1u, 0u, 2u, 2u, 2u, 0u,
                               10.0f, 10.0f, 10.0f, 1e-3f, 2100.0f, 1e-6f,
                               20.0f, 2.0f};
    if (bm_cpu_geo_acoustic_fdtd_f32(&ad, vp, up, uc, sxyz, wav, NULL, NULL,
                                     NULL, &pr, NULL) != BM_OK) {
        A->ok = 0;
    }
    bm_geo_eikonal_desc ed = {n, n, n, 1u, 8u, 0u, 10.0f, 10.0f, 10.0f, 1e-5f};
    for (size_t i = 0u; i < nc; i++) vp[i] = 1.0f / 2000.0f;
    if (bm_cpu_geo_eikonal3d_f32(&ed, vp, sxyz, NULL, uc, &pr, NULL) != BM_OK) {
        A->ok = 0;
    }
    free(vp); free(up); free(uc);
    return NULL;
}

static void test_cpu_tsan(void)
{
    pthread_t th[4];
    cpu_tsan_arg args[4];
    for (uint32_t i = 0u; i < 4u; i++) {
        args[i].tid = i;
        args[i].ok = 0;
        CHECK(pthread_create(&th[i], NULL, cpu_tsan_worker, &args[i]) == 0);
    }
    for (uint32_t i = 0u; i < 4u; i++) {
        pthread_join(th[i], NULL);
        CHECK(args[i].ok == 1);
    }
}

// ---------------------------------------------------------------------------
// HW Tests: Metal GPU Parity, Private-Buffer Matrix, Single-CB off4=4u
//           Canaries, Extreme Hetero Splits + 66-Call Recalibration, & TSan
// ---------------------------------------------------------------------------

static id<MTLBuffer> make_shared(id<MTLDevice> dev, size_t bytes)
{
    if (bytes < 4u) bytes = 4u;
    return [dev newBufferWithLength:bytes options:MTLResourceStorageModeShared];
}

static id<MTLBuffer> make_private(id<MTLDevice> dev, size_t bytes)
{
    if (bytes < 4u) bytes = 4u;
    return [dev newBufferWithLength:bytes options:MTLResourceStorageModePrivate];
}

static id<MTLBuffer> make_canary_buf(id<MTLDevice> dev, size_t off,
                                     size_t payload)
{
    id<MTLBuffer> b = make_shared(dev, off + payload + 16u);
    memset(b.contents, 0xA5, b.length);
    return b;
}

static int check_canaries(id<MTLBuffer> b, size_t off, size_t payload)
{
    const uint8_t *p = (const uint8_t *)b.contents;
    for (size_t i = 0u; i < off; i++) {
        if (p[i] != 0xA5u) return 0;
    }
    for (size_t i = off + payload; i < b.length; i++) {
        if (p[i] != 0xA5u) return 0;
    }
    return 1;
}

static void test_hw_gpu_parity(id<MTLDevice> dev)
{
    bm_gpu_geo *gpu = NULL;
    char msg[256] = "";
    CHECK(bm_gpu_geo_create((__bridge void *)dev, NULL, BM_GEO_GPU, &gpu, msg,
                            sizeof msg) == BM_OK);
    if (gpu == NULL) return;
    uint32_t rng = 14010u;

    // 1. Acoustic FDTD GPU vs CPU parity (heterogeneous + CPML + 2 shots + odd steps).
    {
        bm_geo_acoustic_desc d = {21u, 19u, 17u, 9u, 2u, 4u, 4u, 4u, 4u, 0u,
                                  10.0f, 11.0f, 9.0f, 1.2e-3f, 2400.0f, 1e-6f,
                                  30.0f, 2.0f};
        size_t nc = (size_t)d.nx * d.ny * d.nz;
        size_t wfb = (size_t)d.n_shots * nc * sizeof(float);
        size_t trb = (size_t)d.n_shots * d.n_rec * d.n_steps * sizeof(float);
        size_t cpb = bm_geo_acoustic_cpml_bytes(&d);
        id<MTLBuffer> b_vp = make_shared(dev, nc * sizeof(float));
        id<MTLBuffer> b_up = make_shared(dev, wfb);
        id<MTLBuffer> b_uc = make_shared(dev, wfb);
        id<MTLBuffer> b_sx = make_shared(dev, d.n_shots * 3u * sizeof(uint32_t));
        id<MTLBuffer> b_sw = make_shared(dev, d.n_shots * d.n_steps * sizeof(float));
        id<MTLBuffer> b_rx = make_shared(dev, d.n_rec * 3u * sizeof(uint32_t));
        id<MTLBuffer> b_tr = make_shared(dev, trb);
        id<MTLBuffer> b_cp = make_shared(dev, cpb);
        float *vp = (float *)b_vp.contents;
        for (size_t i = 0u; i < nc; i++) vp[i] = 1800.0f + 400.0f * (0.5f + 0.5f * rand_sym(&rng));
        memset(b_up.contents, 0, wfb);
        memset(b_uc.contents, 0, wfb);
        memset(b_cp.contents, 0, cpb);
        uint32_t sx[6] = {10, 9, 8, 12, 10, 9};
        uint32_t rx[12] = {6, 6, 6, 10, 9, 8, 13, 11, 9, 8, 12, 7};
        memcpy(b_sx.contents, sx, sizeof sx);
        memcpy(b_rx.contents, rx, sizeof rx);
        float *sw = (float *)b_sw.contents;
        for (uint32_t i = 0u; i < d.n_shots * d.n_steps; i++) {
            sw[i] = bm_geo_ricker_sample((i % d.n_steps) * d.dt, 25.0f, 0.004f);
        }
        float *cup = (float *)calloc(d.n_shots * nc, sizeof(float));
        float *cuc = (float *)calloc(d.n_shots * nc, sizeof(float));
        float *ctr = (float *)calloc(d.n_shots * d.n_rec * d.n_steps, sizeof(float));
        float *ccp = (float *)calloc(cpb / sizeof(float), sizeof(float));
        bm_geo_acoustic_info ci = {0}, gi = {0};
        CHECK(bm_cpu_geo_acoustic_fdtd_f32(&d, vp, cup, cuc, sx, sw, rx, ctr,
                                           ccp, NULL, &ci) == BM_OK);
        CHECK(bm_gpu_geo_acoustic_fdtd_f32(
                  gpu, &d, (__bridge void *)b_vp, (__bridge void *)b_up,
                  (__bridge void *)b_uc, (__bridge void *)b_sx,
                  (__bridge void *)b_sw, (__bridge void *)b_rx,
                  (__bridge void *)b_tr, (__bridge void *)b_cp, NULL,
                  &gi) == BM_OK);
        CHECK(rel_l2_f32((const float *)b_uc.contents, cuc, d.n_shots * nc) < 1e-4);
        CHECK(rel_l2_f32((const float *)b_up.contents, cup, d.n_shots * nc) < 1e-4);
        CHECK(rel_l2_f32((const float *)b_tr.contents, ctr,
                         d.n_shots * d.n_rec * d.n_steps) < 1e-4);
        CHECK(fabs(gi.max_abs_u - ci.max_abs_u) <= 1e-4 * (ci.max_abs_u + 1e-6));
        CHECK(fabs(gi.l2_energy - ci.l2_energy) <= 1e-4 * (ci.l2_energy + 1e-6));
        CHECK(gi.gpu_ns > 0.0);

        // GPU NONFINITE > RANGE priority check + 1e20f overflow-proof scaled L2!
        vp[0] = -1.0f;
        vp[nc - 1u] = NAN;
        CHECK(bm_gpu_geo_acoustic_fdtd_f32(
                  gpu, &d, (__bridge void *)b_vp, (__bridge void *)b_up,
                  (__bridge void *)b_uc, (__bridge void *)b_sx,
                  (__bridge void *)b_sw, (__bridge void *)b_rx,
                  (__bridge void *)b_tr, (__bridge void *)b_cp, NULL,
                  &gi) == BM_ERR_NONFINITE);
        vp[nc - 1u] = 2000.0f;
        CHECK(bm_gpu_geo_acoustic_fdtd_f32(
                  gpu, &d, (__bridge void *)b_vp, (__bridge void *)b_up,
                  (__bridge void *)b_uc, (__bridge void *)b_sx,
                  (__bridge void *)b_sw, (__bridge void *)b_rx,
                  (__bridge void *)b_tr, (__bridge void *)b_cp, NULL,
                  &gi) == BM_ERR_RANGE);

        // Overflow-proof 1e20f and normal-tiny 1e-35f scaled L2 checks on GPU.
        bm_geo_acoustic_desc d1 = {4u, 4u, 4u, 2u, 1u, 0u, 0u, 0u, 0u, 0u,
                                   10.0f, 10.0f, 10.0f, 1e-3f, 0.0f, 0.0f,
                                   0.0f, 0.0f};
        float *ucp = (float *)b_uc.contents, *upp = (float *)b_up.contents;
        for (size_t i = 0u; i < 64u; i++) { vp[i] = 2000.0f; upp[i] = 0.0f; ucp[i] = 1.0e20f; }
        CHECK(bm_gpu_geo_acoustic_fdtd_f32(
                  gpu, &d1, (__bridge void *)b_vp, (__bridge void *)b_up,
                  (__bridge void *)b_uc, NULL, NULL, NULL, NULL, NULL, NULL,
                  &gi) == BM_OK);
        CHECK(isfinite(gi.l2_energy) && gi.l2_energy > 1.0e20);
        for (size_t i = 0u; i < 64u; i++) { upp[i] = 0.0f; ucp[i] = 1.0e-35f; }
        CHECK(bm_gpu_geo_acoustic_fdtd_f32(
                  gpu, &d1, (__bridge void *)b_vp, (__bridge void *)b_up,
                  (__bridge void *)b_uc, NULL, NULL, NULL, NULL, NULL, NULL,
                  &gi) == BM_OK);
        CHECK(isfinite(gi.l2_energy) && gi.l2_energy > 1.0e-36);
        free(cup); free(cuc); free(ctr); free(ccp);
    }

    // 2. Elastic FDTD GPU vs CPU parity (heterogeneous + CPML + free surface + explosive).
    {
        bm_geo_elastic_desc d = {19u, 17u, 15u, 8u, 3u, 4u, 4u, 4u,
                                 BM_GEO_SRC_FORCE_X, 9u, 8u, 7u,
                                 BM_GEO_ELASTIC_FREE_SURFACE_TOP, 10.0f, 10.5f,
                                 9.5f, 1.0e-3f, 3200.0f, 1e-6f, 20.0f, 2.0f};
        size_t nc = (size_t)d.nx * d.ny * d.nz;
        id<MTLBuffer> b_med = make_shared(dev, 3u * nc * sizeof(float));
        id<MTLBuffer> b_vel = make_shared(dev, 3u * nc * sizeof(float));
        id<MTLBuffer> b_str = make_shared(dev, 6u * nc * sizeof(float));
        id<MTLBuffer> b_wav = make_shared(dev, d.n_steps * sizeof(float));
        id<MTLBuffer> b_rx = make_shared(dev, d.n_rec * 3u * sizeof(uint32_t));
        id<MTLBuffer> b_tr = make_shared(dev, 3u * d.n_rec * d.n_steps * sizeof(float));
        float *med = (float *)b_med.contents;
        for (size_t i = 0u; i < nc; i++) {
            med[i] = 8e9f + 1e9f * (0.5f + 0.5f * rand_sym(&rng));
            med[nc + i] = 4e9f + 1e9f * (0.5f + 0.5f * rand_sym(&rng));
            med[2u * nc + i] = 1.0f / (2000.0f + 150.0f * rand_sym(&rng));
        }
        memset(b_vel.contents, 0, b_vel.length);
        memset(b_str.contents, 0, b_str.length);
        float *wav = (float *)b_wav.contents;
        for (uint32_t t = 0u; t < d.n_steps; t++) wav[t] = 1e7f * bm_geo_ricker_sample(t * d.dt, 25.0f, 0.003f);
        uint32_t rx[9] = {10, 8, 7, 9, 10, 7, 9, 8, 0};
        memcpy(b_rx.contents, rx, sizeof rx);
        float *cv = (float *)calloc(3u * nc, sizeof(float));
        float *cs = (float *)calloc(6u * nc, sizeof(float));
        float *ct = (float *)calloc(3u * d.n_rec * d.n_steps, sizeof(float));
        bm_geo_elastic_info ci = {0}, gi = {0};
        CHECK(bm_cpu_geo_elastic_fdtd_f32(&d, med, cv, cs, wav, rx, ct, NULL, NULL, &ci) == BM_OK);
        CHECK(bm_gpu_geo_elastic_fdtd_f32(
                  gpu, &d, (__bridge void *)b_med, (__bridge void *)b_vel,
                  (__bridge void *)b_str, (__bridge void *)b_wav,
                  (__bridge void *)b_rx, (__bridge void *)b_tr, NULL, NULL,
                  &gi) == BM_OK);
        CHECK(rel_l2_f32((const float *)b_vel.contents, cv, 3u * nc) < 1e-4);
        CHECK(rel_l2_f32((const float *)b_str.contents, cs, 6u * nc) < 1e-4);
        CHECK(rel_l2_f32((const float *)b_tr.contents, ct, 3u * d.n_rec * d.n_steps) < 1e-4);
        CHECK(fabs(gi.l2_energy - ci.l2_energy) <= 1e-4 * (ci.l2_energy + 1.0));
        free(cv); free(cs); free(ct);
    }

    // 3. RTM GPU vs CPU parity (with CPML + normalized & FWI grad + exact adjoint!).
    {
        bm_geo_rtm_desc d = {20u, 18u, 16u, 10u, 6u, 10u, 9u, 6u, 4u, 4u, 4u,
                             0u, 10.0f, 10.0f, 10.0f, 1.5e-3f, 1e-5f, 2200.0f,
                             1e-6f, 25.0f, 2.0f};
        size_t nc = (size_t)d.nx * d.ny * d.nz;
        id<MTLBuffer> b_vp = make_shared(dev, nc * sizeof(float));
        id<MTLBuffer> b_sw = make_shared(dev, d.n_steps * sizeof(float));
        id<MTLBuffer> b_rx = make_shared(dev, d.n_rec * 3u * sizeof(uint32_t));
        id<MTLBuffer> b_rd = make_shared(dev, d.n_rec * d.n_steps * sizeof(float));
        id<MTLBuffer> b_im = make_shared(dev, nc * sizeof(float));
        id<MTLBuffer> b_il = make_shared(dev, nc * sizeof(float));
        float *vp = (float *)b_vp.contents;
        for (size_t i = 0u; i < nc; i++) vp[i] = 1900.0f + 300.0f * (0.5f + 0.5f * rand_sym(&rng));
        float *sw = (float *)b_sw.contents;
        for (uint32_t k = 0u; k < d.n_steps; k++) sw[k] = bm_geo_ricker_sample(k * d.dt, 25.0f, 0.005f);
        uint32_t rx[18] = {6,6,6, 8,6,6, 10,6,6, 12,6,6, 10,9,6, 10,9,6}; // intentional duplicate cell!
        memcpy(b_rx.contents, rx, sizeof rx);
        float *rd = (float *)b_rd.contents;
        for (size_t i = 0u; i < d.n_rec * d.n_steps; i++) rd[i] = rand_sym(&rng);
        float *cim = (float *)calloc(nc, sizeof(float)), *cil = (float *)calloc(nc, sizeof(float));
        bm_geo_rtm_info ci = {0}, gi = {0};
        CHECK(bm_cpu_geo_rtm_f32(&d, vp, sw, rx, rd, cim, cil, NULL, &ci) == BM_OK);
        CHECK(bm_gpu_geo_rtm_f32(gpu, &d, (__bridge void *)b_vp,
                                 (__bridge void *)b_sw, (__bridge void *)b_rx,
                                 (__bridge void *)b_rd, (__bridge void *)b_im,
                                 (__bridge void *)b_il, NULL, &gi) == BM_OK);
        CHECK(rel_l2_f32((const float *)b_im.contents, cim, nc) < 1e-4);
        CHECK(rel_l2_f32((const float *)b_il.contents, cil, nc) < 1e-4);
        CHECK(fabs(gi.l2_image - ci.l2_image) <= 1e-4 * (ci.l2_image + 1e-6));
        free(cim); free(cil);
    }

    // 4. Eikonal 3D GPU Block-FIM vs CPU Fast-Sweeping parity (heterogeneous + multi-src).
    {
        bm_geo_eikonal_desc d = {27u, 23u, 19u, 2u, 0u,
                                 BM_GEO_EIKONAL_INIT_NEIGHBORHOOD, 10.0f, 11.0f,
                                 9.5f, 1e-5f};
        size_t nc = (size_t)d.nx * d.ny * d.nz;
        id<MTLBuffer> b_sl = make_shared(dev, nc * sizeof(float));
        id<MTLBuffer> b_sx = make_shared(dev, 6u * sizeof(uint32_t));
        id<MTLBuffer> b_t0 = make_shared(dev, 2u * sizeof(float));
        id<MTLBuffer> b_to = make_shared(dev, nc * sizeof(float));
        float *sl = (float *)b_sl.contents;
        for (size_t i = 0u; i < nc; i++) sl[i] = 1.0f / (1500.0f + 900.0f * (0.5f + 0.5f * rand_sym(&rng)));
        uint32_t sx[6] = {5, 6, 4, 21, 17, 14};
        float t0[2] = {0.0f, 0.02f};
        memcpy(b_sx.contents, sx, sizeof sx);
        memcpy(b_t0.contents, t0, sizeof t0);
        float *cto = (float *)calloc(nc, sizeof(float));
        bm_geo_eikonal_info ci = {0}, gi = {0};
        CHECK(bm_cpu_geo_eikonal3d_f32(&d, sl, sx, t0, cto, NULL, &ci) == BM_OK);
        CHECK(bm_gpu_geo_eikonal3d_f32(gpu, &d, (__bridge void *)b_sl,
                                       (__bridge void *)b_sx,
                                       (__bridge void *)b_t0,
                                       (__bridge void *)b_to, NULL, &gi) == BM_OK);
        CHECK(gi.converged == 1u && gi.iterations > 0u);
        CHECK(rel_l2_f32((const float *)b_to.contents, cto, nc) < 1e-4);
        CHECK(fabs(gi.max_time - ci.max_time) <= 1e-4 * (ci.max_time + 1e-6));
        free(cto);
    }

    // 5. Kirchhoff GPU vs CPU parity (STRAIGHT_RAY + CUBIC & TABLES + LINEAR).
    {
        bm_geo_kirchhoff_desc d = {17u, 15u, 19u, 80u, 128u, 0u,
                                   BM_GEO_TT_STRAIGHT_RAY, BM_GEO_INTERP_CUBIC,
                                   0u, 0.0f, 0.0f, 0.0f, 10.0f, 10.0f, 10.0f,
                                   0.0f, 2e-3f, 2000.0f, 5.0f, 150.0f, 110.0f};
        size_t nc = (size_t)d.nx * d.ny * d.nz;
        id<MTLBuffer> b_tr = make_shared(dev, d.n_traces * d.n_samples * sizeof(float));
        id<MTLBuffer> b_sp = make_shared(dev, d.n_traces * 3u * sizeof(float));
        id<MTLBuffer> b_rp = make_shared(dev, d.n_traces * 3u * sizeof(float));
        id<MTLBuffer> b_vr = make_shared(dev, nc * sizeof(float));
        id<MTLBuffer> b_im = make_shared(dev, nc * sizeof(float));
        float *tr = (float *)b_tr.contents, *sp = (float *)b_sp.contents,
              *rp = (float *)b_rp.contents, *vr = (float *)b_vr.contents;
        for (size_t i = 0u; i < d.n_traces * d.n_samples; i++) tr[i] = rand_sym(&rng);
        for (uint32_t m = 0u; m < d.n_traces; m++) {
            sp[3u*m] = 160.0f * (0.5f + 0.5f * rand_sym(&rng));
            sp[3u*m+1u] = 140.0f * (0.5f + 0.5f * rand_sym(&rng));
            sp[3u*m+2u] = 0.0f;
            rp[3u*m] = 160.0f * (0.5f + 0.5f * rand_sym(&rng));
            rp[3u*m+1u] = 140.0f * (0.5f + 0.5f * rand_sym(&rng));
            rp[3u*m+2u] = 0.0f;
        }
        for (size_t i = 0u; i < nc; i++) vr[i] = 1800.0f + 400.0f * (0.5f + 0.5f * rand_sym(&rng));
        float *cim = (float *)calloc(nc, sizeof(float));
        bm_geo_kirchhoff_info ci = {0}, gi = {0};
        CHECK(bm_cpu_geo_kirchhoff_f32(&d, tr, sp, rp, vr, NULL, NULL, cim, NULL, &ci) == BM_OK);
        CHECK(bm_gpu_geo_kirchhoff_f32(
                  gpu, &d, (__bridge void *)b_tr, (__bridge void *)b_sp,
                  (__bridge void *)b_rp, (__bridge void *)b_vr, NULL, NULL,
                  (__bridge void *)b_im, NULL, &gi) == BM_OK);
        CHECK(rel_l2_f32((const float *)b_im.contents, cim, nc) < 1e-4);
        CHECK(fabs(gi.l2_image - ci.l2_image) <= 1e-4 * (ci.l2_image + 1e-6));
        free(cim);
    }

    // 6. Audit regression checks:
    //    (a) Eikonal -0.0f src_t0 canonicalization (must solve to 0.0, not 1e30!).
    //    (b) Elastic last-step explosive source overflow with info == NULL -> BM_ERR_NONFINITE.
    //    (c) RTM BM_GEO_RTM_UNNORMALIZED illum_out overflow with info == NULL -> BM_ERR_NONFINITE.
    //    (d) Kirchhoff GPU vs CPU exact aperture_taper == aperture_max boundary.
    {
        bm_geo_eikonal_desc ed = {8u, 8u, 8u, 1u, 0u, 0u, 10.0f, 10.0f, 10.0f, 1e-5f};
        size_t nc = 512u;
        id<MTLBuffer> b_sl = make_shared(dev, nc * sizeof(float));
        id<MTLBuffer> b_sx = make_shared(dev, 3u * sizeof(uint32_t));
        id<MTLBuffer> b_t0 = make_shared(dev, sizeof(float));
        id<MTLBuffer> b_to = make_shared(dev, nc * sizeof(float));
        for (size_t i = 0u; i < nc; i++) ((float *)b_sl.contents)[i] = 1.0f / 2000.0f;
        uint32_t sx[3] = {4u, 4u, 4u};
        memcpy(b_sx.contents, sx, sizeof sx);
        ((float *)b_t0.contents)[0] = -0.0f;
        bm_geo_eikonal_info gi = {0};
        CHECK(bm_gpu_geo_eikonal3d_f32(gpu, &ed, (__bridge void *)b_sl,
                                       (__bridge void *)b_sx,
                                       (__bridge void *)b_t0,
                                       (__bridge void *)b_to, NULL, &gi) == BM_OK);
        CHECK(gi.converged == 1u && gi.max_time < 0.1);
        CHECK(((const float *)b_to.contents)[(4u * 8u + 4u) * 8u + 4u] == 0.0f);
    }
    {
        bm_geo_elastic_desc ed = {4u, 4u, 4u, 1u, 0u, 0u, 0u, 0u,
                                  BM_GEO_SRC_EXPLOSIVE, 2u, 2u, 2u, 0u,
                                  1.0f, 1.0f, 1.0f, 1.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        size_t nc = 64u;
        id<MTLBuffer> b_med = make_shared(dev, 3u * nc * sizeof(float));
        id<MTLBuffer> b_vel = make_shared(dev, 3u * nc * sizeof(float));
        id<MTLBuffer> b_str = make_shared(dev, 6u * nc * sizeof(float));
        id<MTLBuffer> b_wav = make_shared(dev, sizeof(float));
        float *med = (float *)b_med.contents;
        for (size_t i = 0u; i < nc; i++) {
            med[i] = 1.0f; med[nc + i] = 1.0f; med[2u * nc + i] = 1.0f;
        }
        memset(b_vel.contents, 0, b_vel.length);
        memset(b_str.contents, 0, b_str.length);
        ((float *)b_str.contents)[(2u * 4u + 2u) * 4u + 2u] = 3.0e38f;
        ((float *)b_wav.contents)[0] = 3.0e38f;
        CHECK(bm_gpu_geo_elastic_fdtd_f32(
                  gpu, &ed, (__bridge void *)b_med, (__bridge void *)b_vel,
                  (__bridge void *)b_str, (__bridge void *)b_wav, NULL, NULL,
                  NULL, NULL, NULL) == BM_ERR_NONFINITE);
    }
    {
        bm_geo_rtm_desc rd = {4u, 4u, 4u, 1u, 1u, 2u, 2u, 2u, 0u, 0u, 0u,
                              BM_GEO_RTM_UNNORMALIZED, 1.0f, 1.0f, 1.0f, 1.0f,
                              1e-6f, 0.0f, 0.0f, 0.0f, 0.0f};
        size_t nc = 64u;
        id<MTLBuffer> b_vp = make_shared(dev, nc * sizeof(float));
        id<MTLBuffer> b_sw = make_shared(dev, sizeof(float));
        id<MTLBuffer> b_rx = make_shared(dev, 3u * sizeof(uint32_t));
        id<MTLBuffer> b_rd = make_shared(dev, sizeof(float));
        id<MTLBuffer> b_im = make_shared(dev, nc * sizeof(float));
        id<MTLBuffer> b_il = make_shared(dev, nc * sizeof(float));
        for (size_t i = 0u; i < nc; i++) ((float *)b_vp.contents)[i] = 1.0f;
        ((float *)b_sw.contents)[0] = 1.0e25f;
        uint32_t rx[3] = {2u, 2u, 2u};
        memcpy(b_rx.contents, rx, sizeof rx);
        ((float *)b_rd.contents)[0] = 1.0e-20f; // sh*rv finite, sh*sh = Inf!
        CHECK(bm_gpu_geo_rtm_f32(gpu, &rd, (__bridge void *)b_vp,
                                 (__bridge void *)b_sw, (__bridge void *)b_rx,
                                 (__bridge void *)b_rd, (__bridge void *)b_im,
                                 (__bridge void *)b_il, NULL,
                                 NULL) == BM_ERR_NONFINITE);
    }
    {
        bm_geo_kirchhoff_desc bd = {4u, 1u, 2u, 1u, 16u, 0u, BM_GEO_TT_STRAIGHT_RAY,
                                    BM_GEO_INTERP_LINEAR, 0u, 0.0f, 0.0f, 10.0f,
                                    10.0f, 10.0f, 10.0f, 0.0f, 1e-3f, 2000.0f,
                                    5.0f, 20.0f, 20.0f};
        id<MTLBuffer> b_tr = make_shared(dev, 16u * sizeof(float));
        id<MTLBuffer> b_sp = make_shared(dev, 3u * sizeof(float));
        id<MTLBuffer> b_rp = make_shared(dev, 3u * sizeof(float));
        id<MTLBuffer> b_im = make_shared(dev, 8u * sizeof(float));
        for (int k = 0; k < 16; k++) ((float *)b_tr.contents)[k] = 1.0f;
        memset(b_sp.contents, 0, b_sp.length);
        memset(b_rp.contents, 0, b_rp.length);
        float cimg[8] = {0};
        CHECK(bm_cpu_geo_kirchhoff_f32(&bd, (const float *)b_tr.contents,
                                       (const float *)b_sp.contents,
                                       (const float *)b_rp.contents, NULL, NULL,
                                       NULL, cimg, NULL, NULL) == BM_OK);
        CHECK(bm_gpu_geo_kirchhoff_f32(gpu, &bd, (__bridge void *)b_tr,
                                       (__bridge void *)b_sp,
                                       (__bridge void *)b_rp, NULL, NULL, NULL,
                                       (__bridge void *)b_im, NULL,
                                       NULL) == BM_OK);
        CHECK(rel_l2_f32((const float *)b_im.contents, cimg, 8u) < 1e-5);
        CHECK(((const float *)b_im.contents)[2] == 0.0f && cimg[2] == 0.0f);
    }

    bm_gpu_geo_free(gpu);
}

static void test_hw_private_buffer_matrix(id<MTLDevice> dev)
{
    bm_geo_mode modes[4] = {BM_GEO_AUTO, BM_GEO_GPU, BM_GEO_CPU, BM_GEO_HETERO};
    bm_gpu_geo *ctxs[4] = {NULL};
    for (int m = 0; m < 4; m++) {
        CHECK(bm_gpu_geo_create((__bridge void *)dev, NULL, modes[m], &ctxs[m],
                                NULL, 0u) == BM_OK);
    }

    // Minimal 1x1x1 buffers: shared and private.
    id<MTLBuffer> sh1 = make_shared(dev, 64u);
    id<MTLBuffer> sh2 = make_shared(dev, 64u);
    id<MTLBuffer> sh3 = make_shared(dev, 64u);
    id<MTLBuffer> sh4 = make_shared(dev, 64u);
    id<MTLBuffer> sh5 = make_shared(dev, 64u);
    id<MTLBuffer> sh6 = make_shared(dev, 64u);
    id<MTLBuffer> sh7 = make_shared(dev, 64u);
    id<MTLBuffer> pr = make_private(dev, 64u);

    // Initialize shared buffers with valid values.
    ((float *)sh1.contents)[0] = 2000.0f; // vp / slowness / lam
    ((float *)sh1.contents)[1] = 1000.0f; // mu
    ((float *)sh1.contents)[2] = 5e-4f;   // buoy
    memset(sh2.contents, 0, 64u);
    memset(sh3.contents, 0, 64u);
    memset(sh4.contents, 0, 64u);
    memset(sh5.contents, 0, 64u);
    memset(sh6.contents, 0, 64u);
    memset(sh7.contents, 0, 64u);

    // Upload valid private data via blit so GPU/AUTO execute cleanly on 1x1x1 private!
    id<MTLCommandQueue> q = [dev newCommandQueue];
    id<MTLCommandBuffer> bcb = [q commandBuffer];
    id<MTLBlitCommandEncoder> blit = [bcb blitCommandEncoder];
    id<MTLBuffer> pr_vp = make_private(dev, 64u);
    id<MTLBuffer> pr_z1 = make_private(dev, 64u);
    id<MTLBuffer> pr_z2 = make_private(dev, 64u);
    id<MTLBuffer> pr_med = make_private(dev, 64u);
    [blit copyFromBuffer:sh1 sourceOffset:0u toBuffer:pr_vp destinationOffset:0u size:64u];
    [blit copyFromBuffer:sh2 sourceOffset:0u toBuffer:pr_z1 destinationOffset:0u size:64u];
    [blit copyFromBuffer:sh2 sourceOffset:0u toBuffer:pr_z2 destinationOffset:0u size:64u];
    [blit copyFromBuffer:sh1 sourceOffset:0u toBuffer:pr_med destinationOffset:0u size:64u];
    [blit endEncoding];
    [bcb commit];
    [bcb waitUntilCompleted];

    // Acoustic 1x1x1 across all 4 modes + every slot private rejection on CPU/HETERO.
    bm_geo_acoustic_desc ad = {1u, 1u, 1u, 2u, 1u, 1u, 0u, 0u, 0u, 0u,
                               10.0f, 10.0f, 10.0f, 1e-3f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (int m = 0; m < 4; m++) {
        bm_status want = (modes[m] == BM_GEO_CPU || modes[m] == BM_GEO_HETERO)
                             ? BM_ERR_ARG
                             : BM_OK;
        CHECK(bm_gpu_geo_acoustic_fdtd_f32(
                  ctxs[m], &ad, (__bridge void *)pr_vp, (__bridge void *)pr_z1,
                  (__bridge void *)pr_z2, (__bridge void *)sh4,
                  (__bridge void *)sh5, (__bridge void *)sh6,
                  (__bridge void *)sh7, NULL, NULL, NULL) == want);
        if (want == BM_ERR_ARG) {
            // Test each individual slot being private on CPU/HETERO.
            for (int slot = 0; slot < 7; slot++) {
                void *bs[7] = {(__bridge void *)sh1, (__bridge void *)sh2,
                               (__bridge void *)sh3, (__bridge void *)sh4,
                               (__bridge void *)sh5, (__bridge void *)sh6,
                               (__bridge void *)sh7};
                bs[slot] = (__bridge void *)pr;
                CHECK(bm_gpu_geo_acoustic_fdtd_f32(
                          ctxs[m], &ad, bs[0], bs[1], bs[2], bs[3], bs[4],
                          bs[5], bs[6], NULL, NULL, NULL) == BM_ERR_ARG);
            }
        }
    }

    // Elastic 1x1x1.
    bm_geo_elastic_desc ed = {1u, 1u, 1u, 1u, 0u, 0u, 0u, 0u,
                              BM_GEO_SRC_EXPLOSIVE, 0u, 0u, 0u, 0u, 10.0f,
                              10.0f, 10.0f, 1e-3f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (int m = 0; m < 4; m++) {
        bm_status want = (modes[m] == BM_GEO_CPU || modes[m] == BM_GEO_HETERO)
                             ? BM_ERR_ARG
                             : BM_OK;
        CHECK(bm_gpu_geo_elastic_fdtd_f32(
                  ctxs[m], &ed, (__bridge void *)pr_med, (__bridge void *)pr_z1,
                  (__bridge void *)pr_z2, (__bridge void *)sh4, NULL, NULL,
                  NULL, NULL, NULL) == want);
    }

    // RTM 1x1x1.
    bm_geo_rtm_desc rd = {1u, 1u, 1u, 1u, 1u, 0u, 0u, 0u, 0u, 0u, 0u, 0u,
                          10.0f, 10.0f, 10.0f, 1e-3f, 1e-5f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (int m = 0; m < 4; m++) {
        bm_status want = (modes[m] == BM_GEO_CPU || modes[m] == BM_GEO_HETERO)
                             ? BM_ERR_ARG
                             : BM_OK;
        CHECK(bm_gpu_geo_rtm_f32(ctxs[m], &rd, (__bridge void *)pr_vp,
                                 (__bridge void *)sh2, (__bridge void *)sh3,
                                 (__bridge void *)sh4, (__bridge void *)pr_z1,
                                 (__bridge void *)pr_z2, NULL, NULL) == want);
    }

    // Eikonal 1x1x1.
    bm_geo_eikonal_desc kd = {1u, 1u, 1u, 1u, 4u, 0u, 10.0f, 10.0f, 10.0f, 1e-5f};
    for (int m = 0; m < 4; m++) {
        bm_status want = (modes[m] == BM_GEO_CPU || modes[m] == BM_GEO_HETERO)
                             ? BM_ERR_ARG
                             : BM_OK;
        CHECK(bm_gpu_geo_eikonal3d_f32(
                  ctxs[m], &kd, (__bridge void *)pr_vp, (__bridge void *)sh2,
                  NULL, (__bridge void *)pr_z1, NULL, NULL) == want);
    }

    // Kirchhoff 1x1x1.
    bm_geo_kirchhoff_desc kfd = {1u, 1u, 1u, 1u, 4u, 0u, BM_GEO_TT_STRAIGHT_RAY,
                                 BM_GEO_INTERP_LINEAR, 0u, 0.0f, 0.0f, 0.0f,
                                 10.0f, 10.0f, 10.0f, 0.0f, 1e-3f, 2000.0f,
                                 0.0f, 0.0f, 0.0f};
    for (int m = 0; m < 4; m++) {
        bm_status want = (modes[m] == BM_GEO_CPU || modes[m] == BM_GEO_HETERO)
                             ? BM_ERR_ARG
                             : BM_OK;
        CHECK(bm_gpu_geo_kirchhoff_f32(
                  ctxs[m], &kfd, (__bridge void *)sh2, (__bridge void *)sh3,
                  (__bridge void *)sh4, (__bridge void *)pr_vp, NULL, NULL,
                  (__bridge void *)pr_z1, NULL, NULL) == want);
    }

    for (int m = 0; m < 4; m++) bm_gpu_geo_free(ctxs[m]);
}

static void test_hw_encode_single_cb_off4_canaries(id<MTLDevice> dev)
{
    bm_gpu_geo *gpu = NULL;
    CHECK(bm_gpu_geo_create((__bridge void *)dev, NULL, BM_GEO_GPU, &gpu, NULL,
                            0u) == BM_OK);
    if (gpu == NULL) return;
    id<MTLCommandQueue> q = [dev newCommandQueue];
    id<MTLCommandBuffer> cb = [q commandBuffer];
    const size_t off4 = 4u;

    // Chain ALL 5 _encode APIs inside ONE command buffer at off4 = 4u with 0xA5 canaries!
    const uint32_t N = 10u;
    const size_t nc = (size_t)N * N * N;
    const size_t vol_b = nc * sizeof(float);

    // Op 1: Acoustic FDTD with CPML.
    bm_geo_acoustic_desc ad = {N, N, N, 4u, 1u, 2u, 2u, 2u, 2u, 0u,
                               10.0f, 10.0f, 10.0f, 1e-3f, 2000.0f, 1e-6f,
                               20.0f, 2.0f};
    size_t ac_cpml_b = bm_geo_acoustic_cpml_bytes(&ad);
    id<MTLBuffer> ac_vp = make_canary_buf(dev, off4, vol_b);
    id<MTLBuffer> ac_up = make_canary_buf(dev, off4, vol_b);
    id<MTLBuffer> ac_uc = make_canary_buf(dev, off4, vol_b);
    id<MTLBuffer> ac_sx = make_canary_buf(dev, off4, 3u * sizeof(uint32_t));
    id<MTLBuffer> ac_sw = make_canary_buf(dev, off4, ad.n_steps * sizeof(float));
    id<MTLBuffer> ac_rx = make_canary_buf(dev, off4, ad.n_rec * 3u * sizeof(uint32_t));
    id<MTLBuffer> ac_tr = make_canary_buf(dev, off4, ad.n_rec * ad.n_steps * sizeof(float));
    id<MTLBuffer> ac_cp = make_canary_buf(dev, off4, ac_cpml_b);
    id<MTLBuffer> ac_sm = make_canary_buf(dev, off4, 16u);
    float *p_vp = (float *)((char *)ac_vp.contents + off4);
    for (size_t i = 0u; i < nc; i++) p_vp[i] = 2000.0f;
    memset((char *)ac_up.contents + off4, 0, vol_b);
    memset((char *)ac_uc.contents + off4, 0, vol_b);
    memset((char *)ac_cp.contents + off4, 0, ac_cpml_b);
    uint32_t sx1[3] = {5, 5, 5}, rx1[6] = {3, 5, 5, 7, 5, 5};
    float sw1[4] = {1.0f, 0.5f, -0.3f, 0.1f};
    memcpy((char *)ac_sx.contents + off4, sx1, sizeof sx1);
    memcpy((char *)ac_rx.contents + off4, rx1, sizeof rx1);
    memcpy((char *)ac_sw.contents + off4, sw1, sizeof sw1);
    CHECK(bm_gpu_geo_acoustic_fdtd_f32_encode(
              gpu, (__bridge void *)cb, &ad, (__bridge void *)ac_vp, off4,
              (__bridge void *)ac_up, off4, (__bridge void *)ac_uc, off4,
              (__bridge void *)ac_sx, off4, (__bridge void *)ac_sw, off4,
              (__bridge void *)ac_rx, off4, (__bridge void *)ac_tr, off4,
              (__bridge void *)ac_cp, off4, (__bridge void *)ac_sm, off4,
              NULL) == BM_OK);

    // Op 2: Elastic FDTD with CPML.
    bm_geo_elastic_desc ed = {N, N, N, 3u, 1u, 2u, 2u, 2u, BM_GEO_SRC_FORCE_X,
                              5u, 5u, 5u, 0u, 10.0f, 10.0f, 10.0f, 1e-3f,
                              3000.0f, 1e-6f, 20.0f, 2.0f};
    size_t el_cpml_b = bm_geo_elastic_cpml_bytes(&ed);
    id<MTLBuffer> el_md = make_canary_buf(dev, off4, 3u * vol_b);
    id<MTLBuffer> el_vl = make_canary_buf(dev, off4, 3u * vol_b);
    id<MTLBuffer> el_st = make_canary_buf(dev, off4, 6u * vol_b);
    id<MTLBuffer> el_sw = make_canary_buf(dev, off4, ed.n_steps * sizeof(float));
    id<MTLBuffer> el_rx = make_canary_buf(dev, off4, 3u * sizeof(uint32_t));
    id<MTLBuffer> el_tr = make_canary_buf(dev, off4, 3u * ed.n_steps * sizeof(float));
    id<MTLBuffer> el_cp = make_canary_buf(dev, off4, el_cpml_b);
    id<MTLBuffer> el_sm = make_canary_buf(dev, off4, 16u);
    float *p_md = (float *)((char *)el_md.contents + off4);
    for (size_t i = 0u; i < nc; i++) { p_md[i] = 9e9f; p_md[nc + i] = 4.5e9f; p_md[2u * nc + i] = 5e-4f; }
    memset((char *)el_vl.contents + off4, 0, 3u * vol_b);
    memset((char *)el_st.contents + off4, 0, 6u * vol_b);
    memset((char *)el_cp.contents + off4, 0, el_cpml_b);
    float esw[3] = {1e6f, 5e5f, -2e5f};
    memcpy((char *)el_sw.contents + off4, esw, sizeof esw);
    memcpy((char *)el_rx.contents + off4, rx1, 3u * sizeof(uint32_t));
    CHECK(bm_gpu_geo_elastic_fdtd_f32_encode(
              gpu, (__bridge void *)cb, &ed, (__bridge void *)el_md, off4,
              (__bridge void *)el_vl, off4, (__bridge void *)el_st, off4,
              (__bridge void *)el_sw, off4, (__bridge void *)el_rx, off4,
              (__bridge void *)el_tr, off4, (__bridge void *)el_cp, off4,
              (__bridge void *)el_sm, off4, NULL) == BM_OK);

    // Op 3: RTM (reads acoustic traces produced by Op 1 in the SAME CB!).
    bm_geo_rtm_desc rd = {N, N, N, 4u, 2u, 5u, 5u, 5u, 2u, 2u, 2u, 0u,
                          10.0f, 10.0f, 10.0f, 1e-3f, 1e-5f, 2000.0f, 1e-6f,
                          20.0f, 2.0f};
    id<MTLBuffer> rt_im = make_canary_buf(dev, off4, vol_b);
    id<MTLBuffer> rt_il = make_canary_buf(dev, off4, vol_b);
    id<MTLBuffer> rt_sm = make_canary_buf(dev, off4, 16u);
    CHECK(bm_gpu_geo_rtm_f32_encode(
              gpu, (__bridge void *)cb, &rd, (__bridge void *)ac_vp, off4,
              (__bridge void *)ac_sw, off4, (__bridge void *)ac_rx, off4,
              (__bridge void *)ac_tr, off4, (__bridge void *)rt_im, off4,
              (__bridge void *)rt_il, off4, (__bridge void *)rt_sm, off4,
              NULL) == BM_OK);

    // Op 4: Eikonal 3D -> computes travel-time table consumed directly by Op 5!
    bm_geo_eikonal_desc ikd = {N, N, N, 1u, 0u, 0u, 10.0f, 10.0f, 10.0f, 1e-5f};
    id<MTLBuffer> ik_sl = make_canary_buf(dev, off4, vol_b);
    id<MTLBuffer> ik_to = make_canary_buf(dev, off4, vol_b);
    id<MTLBuffer> ik_sm = make_canary_buf(dev, off4, 16u);
    float *p_sl = (float *)((char *)ik_sl.contents + off4);
    for (size_t i = 0u; i < nc; i++) p_sl[i] = 1.0f / 2000.0f;
    CHECK(bm_gpu_geo_eikonal3d_f32_encode(
              gpu, (__bridge void *)cb, &ikd, (__bridge void *)ik_sl, off4,
              (__bridge void *)ac_sx, off4, NULL, 0u, (__bridge void *)ik_to,
              off4, (__bridge void *)ik_sm, off4, NULL) == BM_OK);

    // Op 5: Kirchhoff PSDM consuming Op 4's travel-time table in the SAME CB!
    bm_geo_kirchhoff_desc kfd = {N, N, N, 2u, 4u, 1u, BM_GEO_TT_TABLES,
                                 BM_GEO_INTERP_LINEAR, 0u, 0.0f, 0.0f, 0.0f,
                                 10.0f, 10.0f, 10.0f, 0.0f, 1e-3f, 0.0f, 5.0f,
                                 0.0f, 0.0f};
    id<MTLBuffer> kf_sp = make_canary_buf(dev, off4, 6u * sizeof(float));
    id<MTLBuffer> kf_rp = make_canary_buf(dev, off4, 6u * sizeof(float));
    id<MTLBuffer> kf_ti = make_canary_buf(dev, off4, 4u * sizeof(uint32_t));
    id<MTLBuffer> kf_im = make_canary_buf(dev, off4, vol_b);
    id<MTLBuffer> kf_sm = make_canary_buf(dev, off4, 16u);
    memset((char *)kf_sp.contents + off4, 0, 6u * sizeof(float));
    memset((char *)kf_rp.contents + off4, 0, 6u * sizeof(float));
    memset((char *)kf_ti.contents + off4, 0, 4u * sizeof(uint32_t));
    CHECK(bm_gpu_geo_kirchhoff_f32_encode(
              gpu, (__bridge void *)cb, &kfd, (__bridge void *)ac_tr, off4,
              (__bridge void *)kf_sp, off4, (__bridge void *)kf_rp, off4, NULL,
              0u, (__bridge void *)ik_to, off4, (__bridge void *)kf_ti, off4,
              (__bridge void *)kf_im, off4, (__bridge void *)kf_sm, off4,
              NULL) == BM_OK);

    [cb commit];
    [cb waitUntilCompleted];
    CHECK(cb.status == MTLCommandBufferStatusCompleted);

    // Check EVERY 0xA5 guard canary AND summary[3] == 0.0f across all 5 ops!
    CHECK(check_canaries(ac_up, off4, vol_b));
    CHECK(check_canaries(ac_uc, off4, vol_b));
    CHECK(check_canaries(ac_tr, off4, ad.n_rec * ad.n_steps * sizeof(float)));
    CHECK(check_canaries(ac_cp, off4, ac_cpml_b));
    CHECK(check_canaries(ac_sm, off4, 16u));
    CHECK(check_canaries(el_vl, off4, 3u * vol_b));
    CHECK(check_canaries(el_st, off4, 6u * vol_b));
    CHECK(check_canaries(el_tr, off4, 3u * ed.n_steps * sizeof(float)));
    CHECK(check_canaries(el_cp, off4, el_cpml_b));
    CHECK(check_canaries(el_sm, off4, 16u));
    CHECK(check_canaries(rt_im, off4, vol_b));
    CHECK(check_canaries(rt_il, off4, vol_b));
    CHECK(check_canaries(rt_sm, off4, 16u));
    CHECK(check_canaries(ik_to, off4, vol_b));
    CHECK(check_canaries(ik_sm, off4, 16u));
    CHECK(check_canaries(kf_im, off4, vol_b));
    CHECK(check_canaries(kf_sm, off4, 16u));
    CHECK(((float *)((char *)ac_sm.contents + off4))[3] == 0.0f);
    CHECK(((float *)((char *)el_sm.contents + off4))[3] == 0.0f);
    CHECK(((float *)((char *)rt_sm.contents + off4))[3] == 0.0f);
    CHECK(((float *)((char *)ik_sm.contents + off4))[3] == 0.0f);
    CHECK(((float *)((char *)kf_sm.contents + off4))[3] == 0.0f);

    // Verify summary_out[3] == 1.0f (NONFINITE) and 2.0f (RANGE) via _encode!
    p_sl[0] = -1.0f;
    p_sl[nc - 1u] = NAN;
    id<MTLCommandBuffer> cb2 = [q commandBuffer];
    CHECK(bm_gpu_geo_eikonal3d_f32_encode(
              gpu, (__bridge void *)cb2, &ikd, (__bridge void *)ik_sl, off4,
              (__bridge void *)ac_sx, off4, NULL, 0u, (__bridge void *)ik_to,
              off4, (__bridge void *)ik_sm, off4, NULL) == BM_OK);
    [cb2 commit];
    [cb2 waitUntilCompleted];
    CHECK(((float *)((char *)ik_sm.contents + off4))[3] == 1.0f);

    p_sl[nc - 1u] = 1.0f / 2000.0f;
    id<MTLCommandBuffer> cb3 = [q commandBuffer];
    CHECK(bm_gpu_geo_eikonal3d_f32_encode(
              gpu, (__bridge void *)cb3, &ikd, (__bridge void *)ik_sl, off4,
              (__bridge void *)ac_sx, off4, NULL, 0u, (__bridge void *)ik_to,
              off4, (__bridge void *)ik_sm, off4, NULL) == BM_OK);
    [cb3 commit];
    [cb3 waitUntilCompleted];
    CHECK(((float *)((char *)ik_sm.contents + off4))[3] == 2.0f);

    bm_gpu_geo_free(gpu);
}

static void test_hw_hetero_splits_and_recal(id<MTLDevice> dev)
{
    bm_gpu_geo *het = NULL;
    CHECK(bm_gpu_geo_create((__bridge void *)dev, NULL, BM_GEO_HETERO, &het,
                            NULL, 0u) == BM_OK);
    if (het == NULL) return;

    // Invalid split checks.
    CHECK(bm_gpu_geo_set_split(het, -0.1f) == BM_ERR_ARG);
    CHECK(bm_gpu_geo_set_split(het, 1.0f) == BM_ERR_ARG);
    CHECK(bm_gpu_geo_set_split(het, NAN) == BM_ERR_ARG);
    CHECK(bm_gpu_geo_set_split(het, INFINITY) == BM_ERR_ARG);

    // 1. Kirchhoff extreme splits (0.01, 0.99) + 66-call adaptive recalibration (info == NULL)!
    bm_geo_kirchhoff_desc kd = {16u, 16u, 16u, 32u, 64u, 0u,
                                BM_GEO_TT_STRAIGHT_RAY, BM_GEO_INTERP_CUBIC, 0u,
                                0.0f, 0.0f, 0.0f, 10.0f, 10.0f, 10.0f, 0.0f,
                                2e-3f, 2000.0f, 5.0f, 0.0f, 0.0f};
    size_t nc = (size_t)kd.nx * kd.ny * kd.nz;
    id<MTLBuffer> b_tr = make_shared(dev, kd.n_traces * kd.n_samples * sizeof(float));
    id<MTLBuffer> b_sp = make_shared(dev, kd.n_traces * 3u * sizeof(float));
    id<MTLBuffer> b_rp = make_shared(dev, kd.n_traces * 3u * sizeof(float));
    id<MTLBuffer> b_im = make_shared(dev, nc * sizeof(float));
    uint32_t rng = 14099u;
    float *tr = (float *)b_tr.contents, *sp = (float *)b_sp.contents,
          *rp = (float *)b_rp.contents;
    for (size_t i = 0u; i < kd.n_traces * kd.n_samples; i++) tr[i] = rand_sym(&rng);
    for (uint32_t m = 0u; m < kd.n_traces; m++) {
        sp[3u*m] = 150.0f * (0.5f + 0.5f * rand_sym(&rng));
        sp[3u*m+1u] = 150.0f * (0.5f + 0.5f * rand_sym(&rng));
        sp[3u*m+2u] = 0.0f;
        rp[3u*m] = 150.0f * (0.5f + 0.5f * rand_sym(&rng));
        rp[3u*m+1u] = 150.0f * (0.5f + 0.5f * rand_sym(&rng));
        rp[3u*m+2u] = 0.0f;
    }
    float *ref = (float *)calloc(nc, sizeof(float));
    CHECK(bm_cpu_geo_kirchhoff_f32(&kd, tr, sp, rp, NULL, NULL, NULL, ref, NULL, NULL) == BM_OK);

    const float splits[2] = {0.01f, 0.99f};
    for (int s = 0; s < 2; s++) {
        CHECK(bm_gpu_geo_set_split(het, splits[s]) == BM_OK);
        bm_geo_kirchhoff_info ki = {0};
        CHECK(bm_gpu_geo_kirchhoff_f32(
                  het, &kd, (__bridge void *)b_tr, (__bridge void *)b_sp,
                  (__bridge void *)b_rp, NULL, NULL, NULL,
                  (__bridge void *)b_im, NULL, &ki) == BM_OK);
        CHECK(rel_l2_f32((const float *)b_im.contents, ref, nc) < 1e-4);
    }

    // Adaptive 66-call periodic recalibration with info == NULL (covers CPU-fallback & split!).
    CHECK(bm_gpu_geo_set_split(het, 0.0f) == BM_OK);
    for (int call = 0; call < 68; call++) {
        CHECK(bm_gpu_geo_kirchhoff_f32(
                  het, &kd, (__bridge void *)b_tr, (__bridge void *)b_sp,
                  (__bridge void *)b_rp, NULL, NULL, NULL,
                  (__bridge void *)b_im, NULL, NULL) == BM_OK);
    }
    CHECK(rel_l2_f32((const float *)b_im.contents, ref, nc) < 1e-4);
    free(ref);

    // HETERO Kirchhoff TABLES OOB trace_tt_idx + NaN src_pos safety (must NOT OOB read or crash!).
    {
        bm_geo_kirchhoff_desc td = kd;
        td.tt_mode = BM_GEO_TT_TABLES;
        td.n_tt_tables = 2u;
        id<MTLBuffer> b_tt = make_shared(dev, 2u * nc * sizeof(float));
        id<MTLBuffer> b_ti = make_shared(dev, td.n_traces * 2u * sizeof(uint32_t));
        for (size_t i = 0u; i < 2u * nc; i++) ((float *)b_tt.contents)[i] = 0.05f;
        memset(b_ti.contents, 0, b_ti.length);
        ((uint32_t *)b_ti.contents)[0] = 999999u; // OOB table index!
        CHECK(bm_gpu_geo_set_split(het, 0.5f) == BM_OK);
        CHECK(bm_gpu_geo_kirchhoff_f32(
                  het, &td, (__bridge void *)b_tr, (__bridge void *)b_sp,
                  (__bridge void *)b_rp, NULL, (__bridge void *)b_tt,
                  (__bridge void *)b_ti, (__bridge void *)b_im, NULL,
                  NULL) == BM_ERR_RANGE);
        ((uint32_t *)b_ti.contents)[0] = 0u;
        float saved_sx = sp[0];
        sp[0] = NAN; // NaN src_pos under HETERO split!
        CHECK(bm_gpu_geo_kirchhoff_f32(
                  het, &td, (__bridge void *)b_tr, (__bridge void *)b_sp,
                  (__bridge void *)b_rp, NULL, (__bridge void *)b_tt,
                  (__bridge void *)b_ti, (__bridge void *)b_im, NULL,
                  NULL) == BM_ERR_NONFINITE);
        sp[0] = saved_sx;
    }

    // 2. Multi-shot Acoustic FDTD extreme splits (0.01, 0.99) + 66-call adaptive recal!
    bm_geo_acoustic_desc ad = {16u, 16u, 16u, 4u, 4u, 2u, 2u, 2u, 2u, 0u,
                               10.0f, 10.0f, 10.0f, 1e-3f, 2000.0f, 1e-6f,
                               20.0f, 2.0f};
    size_t anc = (size_t)ad.nx * ad.ny * ad.nz;
    id<MTLBuffer> a_vp = make_shared(dev, anc * sizeof(float));
    id<MTLBuffer> a_up = make_shared(dev, ad.n_shots * anc * sizeof(float));
    id<MTLBuffer> a_uc = make_shared(dev, ad.n_shots * anc * sizeof(float));
    id<MTLBuffer> a_sx = make_shared(dev, ad.n_shots * 3u * sizeof(uint32_t));
    id<MTLBuffer> a_sw = make_shared(dev, ad.n_shots * ad.n_steps * sizeof(float));
    id<MTLBuffer> a_rx = make_shared(dev, ad.n_rec * 3u * sizeof(uint32_t));
    id<MTLBuffer> a_tr = make_shared(dev, ad.n_shots * ad.n_rec * ad.n_steps * sizeof(float));
    for (size_t i = 0u; i < anc; i++) ((float *)a_vp.contents)[i] = 2000.0f;
    uint32_t asx[12] = {6,8,8, 8,6,8, 8,8,6, 9,9,9};
    uint32_t arx[6] = {5,8,8, 10,8,8};
    memcpy(a_sx.contents, asx, sizeof asx);
    memcpy(a_rx.contents, arx, sizeof arx);
    for (uint32_t i = 0u; i < ad.n_shots * ad.n_steps; i++) {
        ((float *)a_sw.contents)[i] = bm_geo_ricker_sample((i % ad.n_steps) * ad.dt, 25.0f, 0.002f);
    }
    float *cup = (float *)calloc(ad.n_shots * anc, sizeof(float));
    float *cuc = (float *)calloc(ad.n_shots * anc, sizeof(float));
    float *ctr = (float *)calloc(ad.n_shots * ad.n_rec * ad.n_steps, sizeof(float));
    CHECK(bm_cpu_geo_acoustic_fdtd_f32(
              &ad, (const float *)a_vp.contents, cup, cuc, asx,
              (const float *)a_sw.contents, arx, ctr, NULL, NULL, NULL) == BM_OK);
    for (int s = 0; s < 2; s++) {
        CHECK(bm_gpu_geo_set_split(het, splits[s]) == BM_OK);
        memset(a_up.contents, 0, a_up.length);
        memset(a_uc.contents, 0, a_uc.length);
        CHECK(bm_gpu_geo_acoustic_fdtd_f32(
                  het, &ad, (__bridge void *)a_vp, (__bridge void *)a_up,
                  (__bridge void *)a_uc, (__bridge void *)a_sx,
                  (__bridge void *)a_sw, (__bridge void *)a_rx,
                  (__bridge void *)a_tr, NULL, NULL, NULL) == BM_OK);
        CHECK(rel_l2_f32((const float *)a_uc.contents, cuc, ad.n_shots * anc) < 1e-4);
        CHECK(rel_l2_f32((const float *)a_tr.contents, ctr,
                         ad.n_shots * ad.n_rec * ad.n_steps) < 1e-4);
    }
    CHECK(bm_gpu_geo_set_split(het, 0.0f) == BM_OK);
    for (int call = 0; call < 68; call++) {
        memset(a_up.contents, 0, a_up.length);
        memset(a_uc.contents, 0, a_uc.length);
        CHECK(bm_gpu_geo_acoustic_fdtd_f32(
                  het, &ad, (__bridge void *)a_vp, (__bridge void *)a_up,
                  (__bridge void *)a_uc, (__bridge void *)a_sx,
                  (__bridge void *)a_sw, (__bridge void *)a_rx,
                  (__bridge void *)a_tr, NULL, NULL, NULL) == BM_OK);
    }
    CHECK(rel_l2_f32((const float *)a_uc.contents, cuc, ad.n_shots * anc) < 1e-4);
    free(cup); free(cuc); free(ctr);
    bm_gpu_geo_free(het);
}

typedef struct hw_tsan_arg {
    bm_gpu_geo *ctx;
    __unsafe_unretained id<MTLDevice> dev;
    __unsafe_unretained id<MTLCommandQueue> q;
    uint32_t tid;
    int ok;
} hw_tsan_arg;

static void *hw_tsan_worker(void *p)
{
    hw_tsan_arg *A = (hw_tsan_arg *)p;
    A->ok = 1;
    @autoreleasepool {
        const uint32_t N = 12u;
        const size_t nc = (size_t)N * N * N;
        id<MTLBuffer> b_tr = make_shared(A->dev, 16u * 32u * sizeof(float));
        id<MTLBuffer> b_sp = make_shared(A->dev, 16u * 3u * sizeof(float));
        id<MTLBuffer> b_rp = make_shared(A->dev, 16u * 3u * sizeof(float));
        id<MTLBuffer> b_im = make_shared(A->dev, nc * sizeof(float));
        memset(b_tr.contents, 0, b_tr.length);
        memset(b_sp.contents, 0, b_sp.length);
        memset(b_rp.contents, 0, b_rp.length);
        bm_geo_kirchhoff_desc kd = {N, N, N, 16u, 32u, 0u,
                                    BM_GEO_TT_STRAIGHT_RAY, BM_GEO_INTERP_LINEAR,
                                    0u, 0.0f, 0.0f, 0.0f, 10.0f, 10.0f, 10.0f,
                                    0.0f, 1e-3f, 2000.0f, 5.0f, 0.0f, 0.0f};
        for (int it = 0; it < 4; it++) {
            if ((A->tid & 1u) == 0u) {
                if (bm_gpu_geo_kirchhoff_f32(
                        A->ctx, &kd, (__bridge void *)b_tr,
                        (__bridge void *)b_sp, (__bridge void *)b_rp, NULL,
                        NULL, NULL, (__bridge void *)b_im, NULL, NULL) != BM_OK) {
                    A->ok = 0;
                }
            } else {
                id<MTLCommandBuffer> cb = [A->q commandBuffer];
                if (cb == nil ||
                    bm_gpu_geo_kirchhoff_f32_encode(
                        A->ctx, (__bridge void *)cb, &kd, (__bridge void *)b_tr,
                        0u, (__bridge void *)b_sp, 0u, (__bridge void *)b_rp,
                        0u, NULL, 0u, NULL, 0u, NULL, 0u, (__bridge void *)b_im,
                        0u, NULL, 0u, NULL) != BM_OK) {
                    A->ok = 0;
                } else {
                    [cb commit];
                    [cb waitUntilCompleted];
                    if (cb.status != MTLCommandBufferStatusCompleted) A->ok = 0;
                }
            }
        }
    }
    return NULL;
}

static void test_hw_tsan(id<MTLDevice> dev)
{
    bm_gpu_geo *shared = NULL;
    CHECK(bm_gpu_geo_create((__bridge void *)dev, NULL, BM_GEO_HETERO, &shared,
                            NULL, 0u) == BM_OK);
    if (shared == NULL) return;
    id<MTLCommandQueue> q = [dev newCommandQueue];
    pthread_t th[4];
    hw_tsan_arg args[4];
    for (uint32_t i = 0u; i < 4u; i++) {
        args[i] = (hw_tsan_arg){shared, dev, q, i, 0};
        CHECK(pthread_create(&th[i], NULL, hw_tsan_worker, &args[i]) == 0);
    }
    for (uint32_t i = 0u; i < 4u; i++) {
        pthread_join(th[i], NULL);
        CHECK(args[i].ok == 1);
    }
    bm_gpu_geo_free(shared);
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
            test_hw_gpu_parity(dev);
            test_hw_private_buffer_matrix(dev);
            test_hw_encode_single_cb_off4_canaries(dev);
            test_hw_hetero_splits_and_recal(dev);
            test_hw_tsan(dev);
        } else {
            test_validation_and_priority();
            test_cpu_acoustic_physics();
            test_cpu_elastic_physics();
            test_cpu_rtm_physics();
            test_cpu_eikonal_physics();
            test_cpu_kirchhoff_physics();
            test_cpu_tsan();
        }
    }
    if (g_failures != 0) {
        fprintf(stderr, "%d check(s) failed\n", g_failures);
        return EXIT_FAILURE;
    }
    return EXIT_SUCCESS;
}
