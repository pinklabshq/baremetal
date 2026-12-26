// SPDX-License-Identifier: Apache-2.0
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <baremetal/em.h>

#define EM_TEST_PI 3.14159265358979323846264338327950288

static int g_failures = 0;

#define CHECK(cond, ...)                                                       \
    do {                                                                       \
        if (!(cond)) {                                                         \
            fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__);               \
            fprintf(stderr, __VA_ARGS__);                                      \
            fprintf(stderr, "\n");                                             \
            g_failures++;                                                      \
        }                                                                      \
    } while (0)

static uint64_t splitmix64(uint64_t *s)
{
    uint64_t z = (*s += 0x9e3779b97f4a7c15ull);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    return z ^ (z >> 31);
}

static float rand_f32(uint64_t *s, float lo, float hi)
{
    double u = (double)(splitmix64(s) >> 11) * (1.0 / 9007199254740992.0);
    return (float)(lo + u * (double)(hi - lo));
}

typedef struct err_stats {
    int nonfinite;
    double rel_l2;
    double max_abs;
    double max_ref;
} err_stats;

static err_stats compare_f32_f64(const float *got, const double *ref, size_t n)
{
    err_stats st = {0, 0.0, 0.0, 0.0};
    double s_err = 0.0, s_ref = 0.0;
    for (size_t i = 0u; i < n; i++) {
        if (!isfinite(got[i]) || !isfinite(ref[i])) {
            st.nonfinite++;
            continue;
        }
        double d = (double)got[i] - ref[i];
        double ad = fabs(d);
        double ar = fabs(ref[i]);
        s_err += d * d;
        s_ref += ref[i] * ref[i];
        if (ad > st.max_abs) {
            st.max_abs = ad;
        }
        if (ar > st.max_ref) {
            st.max_ref = ar;
        }
    }
    st.rel_l2 = (s_ref > 0.0) ? sqrt(s_err / s_ref) : sqrt(s_err);
    return st;
}

static err_stats compare_f32_f32(const float *a, const float *b, size_t n)
{
    err_stats st = {0, 0.0, 0.0, 0.0};
    double s_err = 0.0, s_ref = 0.0;
    for (size_t i = 0u; i < n; i++) {
        if (!isfinite(a[i]) || !isfinite(b[i])) {
            st.nonfinite++;
            continue;
        }
        double d = (double)a[i] - (double)b[i];
        double ad = fabs(d);
        double ar = fabs((double)b[i]);
        s_err += d * d;
        s_ref += (double)b[i] * (double)b[i];
        if (ad > st.max_abs) {
            st.max_abs = ad;
        }
        if (ar > st.max_ref) {
            st.max_ref = ar;
        }
    }
    st.rel_l2 = (s_ref > 0.0) ? sqrt(s_err / s_ref) : sqrt(s_err);
    return st;
}

static inline size_t align128_t(size_t v)
{
    return (v + 127u) & ~(size_t)127u;
}

// ---------------------------------------------------------------------------
// Pure-Double Reference Implementations (Independent of Library Code)
// ---------------------------------------------------------------------------

static void ref_load_mat(bm_em_mat_mode mm, const float *mat, size_t n,
                         size_t idx, double ad, double bd, double a[3],
                         double b[3])
{
    if (mm == BM_EM_MAT_UNIFORM) {
        a[0] = a[1] = a[2] = ad;
        b[0] = b[1] = b[2] = bd;
    } else if (mm == BM_EM_MAT_ISOTROPIC) {
        a[0] = a[1] = a[2] = (double)mat[idx];
        b[0] = b[1] = b[2] = (double)mat[n + idx];
    } else {
        a[0] = (double)mat[idx];
        a[1] = (double)mat[n + idx];
        a[2] = (double)mat[2u * n + idx];
        b[0] = (double)mat[3u * n + idx];
        b[1] = (double)mat[4u * n + idx];
        b[2] = (double)mat[5u * n + idx];
    }
}

static void ref_fdtd_step(const bm_em_fdtd_desc *D, double *e, double *h,
                          const float *mat_e, const float *mat_h,
                          const float *j_src)
{
    const uint32_t nx = D->nx, ny = D->ny, nz = D->nz;
    const size_t pl = (size_t)nx * ny;
    const size_t n = pl * nz;
    const double idx_inv = 1.0 / (double)D->dx;
    const double idy_inv = 1.0 / (double)D->dy;
    const double idz_inv = 1.0 / (double)D->dz;
    const int per = (D->bc == BM_EM_BC_PERIODIC);
    const int hard_j = (j_src != NULL && D->src_mode == BM_EM_SRC_HARD);

    for (uint32_t s = 0u; s < D->n_steps; s++) {
        // H update
        for (uint32_t z = 0u; z < nz; z++) {
            for (uint32_t y = 0u; y < ny; y++) {
                for (uint32_t x = 0u; x < nx; x++) {
                    size_t i = (size_t)z * pl + (size_t)y * nx + x;
                    double ex0 = e[i], ey0 = e[n + i], ez0 = e[2u * n + i];
                    double ey_xp = 0.0, ez_xp = 0.0;
                    if (x + 1u < nx || per) {
                        uint32_t xp = (x + 1u < nx) ? (x + 1u) : 0u;
                        size_t ix = (size_t)z * pl + (size_t)y * nx + xp;
                        ey_xp = e[n + ix];
                        ez_xp = e[2u * n + ix];
                    }
                    double ex_yp = 0.0, ez_yp = 0.0;
                    if (y + 1u < ny || per) {
                        uint32_t yp = (y + 1u < ny) ? (y + 1u) : 0u;
                        size_t iy = (size_t)z * pl + (size_t)yp * nx + x;
                        ex_yp = e[iy];
                        ez_yp = e[2u * n + iy];
                    }
                    double ex_zp = 0.0, ey_zp = 0.0;
                    if (z + 1u < nz || per) {
                        uint32_t zp = (z + 1u < nz) ? (z + 1u) : 0u;
                        size_t iz = (size_t)zp * pl + (size_t)y * nx + x;
                        ex_zp = e[iz];
                        ey_zp = e[n + iz];
                    }
                    double da[3], db[3];
                    ref_load_mat(D->h_mat_mode, mat_h, n, i, (double)D->da,
                                 (double)D->db, da, db);
                    double cx =
                        (ez_yp - ez0) * idy_inv - (ey_zp - ey0) * idz_inv;
                    double cy =
                        (ex_zp - ex0) * idz_inv - (ez_xp - ez0) * idx_inv;
                    double cz =
                        (ey_xp - ey0) * idx_inv - (ex_yp - ex0) * idy_inv;
                    h[i] = da[0] * h[i] - db[0] * cx;
                    h[n + i] = da[1] * h[n + i] - db[1] * cy;
                    h[2u * n + i] = da[2] * h[2u * n + i] - db[2] * cz;
                }
            }
        }
        // E update
        for (uint32_t z = 0u; z < nz; z++) {
            for (uint32_t y = 0u; y < ny; y++) {
                for (uint32_t x = 0u; x < nx; x++) {
                    size_t i = (size_t)z * pl + (size_t)y * nx + x;
                    double hx0 = h[i], hy0 = h[n + i], hz0 = h[2u * n + i];
                    uint32_t xm = (x > 0u) ? (x - 1u) : (nx - 1u);
                    uint32_t ym = (y > 0u) ? (y - 1u) : (ny - 1u);
                    uint32_t zm = (z > 0u) ? (z - 1u) : (nz - 1u);
                    size_t ix = (size_t)z * pl + (size_t)y * nx + xm;
                    size_t iy = (size_t)z * pl + (size_t)ym * nx + x;
                    size_t iz = (size_t)zm * pl + (size_t)y * nx + x;
                    double ca[3], cb[3];
                    ref_load_mat(D->e_mat_mode, mat_e, n, i, (double)D->ca,
                                 (double)D->cb, ca, cb);
                    double jx = j_src ? (double)j_src[i] : 0.0;
                    double jy = j_src ? (double)j_src[n + i] : 0.0;
                    double jz = j_src ? (double)j_src[2u * n + i] : 0.0;

                    if (!per && (y == 0u || z == 0u)) {
                        e[i] = 0.0;
                    } else if (hard_j && jx != 0.0) {
                        e[i] = jx;
                    } else {
                        double cx = (hz0 - h[2u * n + iy]) * idy_inv -
                                    (hy0 - h[n + iz]) * idz_inv -
                                    (hard_j ? 0.0 : jx);
                        e[i] = ca[0] * e[i] + cb[0] * cx;
                    }
                    if (!per && (x == 0u || z == 0u)) {
                        e[n + i] = 0.0;
                    } else if (hard_j && jy != 0.0) {
                        e[n + i] = jy;
                    } else {
                        double cy = (hx0 - h[iz]) * idz_inv -
                                    (hz0 - h[2u * n + ix]) * idx_inv -
                                    (hard_j ? 0.0 : jy);
                        e[n + i] = ca[1] * e[n + i] + cb[1] * cy;
                    }
                    if (!per && (x == 0u || y == 0u)) {
                        e[2u * n + i] = 0.0;
                    } else if (hard_j && jz != 0.0) {
                        e[2u * n + i] = jz;
                    } else {
                        double cz = (hy0 - h[n + ix]) * idx_inv -
                                    (hx0 - h[iy]) * idy_inv -
                                    (hard_j ? 0.0 : jz);
                        e[2u * n + i] = ca[2] * e[2u * n + i] + cb[2] * cz;
                    }
                }
            }
        }
    }
}

static void ref_cpml_step(const bm_em_cpml_desc *C, double *e, double *h,
                          const float *mat_e, const float *mat_h,
                          const float *j_src, double *psi, const float *cf)
{
    const bm_em_fdtd_desc *D = &C->fdtd;
    const uint32_t nx = D->nx, ny = D->ny, nz = D->nz;
    const uint32_t lx = C->pml_x, ly = C->pml_y, lz = C->pml_z;
    const size_t pl = (size_t)nx * ny;
    const size_t n = pl * nz;
    const double idx_inv = 1.0 / (double)D->dx;
    const double idy_inv = 1.0 / (double)D->dy;
    const double idz_inv = 1.0 / (double)D->dz;
    const int hard_j = (j_src != NULL && D->src_mode == BM_EM_SRC_HARD);

    size_t x_off = 0u, y_off = 0u, z_off = 0u;
    size_t x_comp = (size_t)nz * ny * (2u * lx);
    size_t y_comp = (size_t)nz * (2u * ly) * nx;
    size_t z_comp = (size_t)(2u * lz) * ny * nx;
    size_t off_b = 0u;
    if (lx > 0u) {
        x_off = 0u;
        off_b = x_comp * 4u * sizeof(float);
    }
    if (ly > 0u) {
        off_b = align128_t(off_b);
        y_off = off_b / sizeof(float);
        off_b += y_comp * 4u * sizeof(float);
    }
    if (lz > 0u) {
        off_b = align128_t(off_b);
        z_off = off_b / sizeof(float);
    }
    const float *cx = cf;
    const float *cy = cx + (size_t)12u * lx;
    const float *cz = cy + (size_t)12u * ly;

    for (uint32_t s = 0u; s < D->n_steps; s++) {
        // H update
        for (uint32_t z = 0u; z < nz; z++) {
            for (uint32_t y = 0u; y < ny; y++) {
                for (uint32_t x = 0u; x < nx; x++) {
                    size_t i = (size_t)z * pl + (size_t)y * nx + x;
                    double ex0 = e[i], ey0 = e[n + i], ez0 = e[2u * n + i];
                    double dey_dx = ((x + 1u < nx ? e[n + i + 1u] : 0.0) - ey0) *
                                    idx_inv;
                    double dez_dx =
                        ((x + 1u < nx ? e[2u * n + i + 1u] : 0.0) - ez0) *
                        idx_inv;
                    double dex_dy =
                        ((y + 1u < ny ? e[i + nx] : 0.0) - ex0) * idy_inv;
                    double dez_dy =
                        ((y + 1u < ny ? e[2u * n + i + nx] : 0.0) - ez0) *
                        idy_inv;
                    double dex_dz =
                        ((z + 1u < nz ? e[i + pl] : 0.0) - ex0) * idz_inv;
                    double dey_dz =
                        ((z + 1u < nz ? e[n + i + pl] : 0.0) - ey0) * idz_inv;

                    double d_ez_dx = dez_dx, d_ey_dx = dey_dx;
                    if (lx > 0u && (x < lx || x >= nx - lx)) {
                        uint32_t ix = (x < lx) ? x : (lx + x - (nx - lx));
                        size_t xi =
                            ((size_t)z * ny + y) * (2u * lx) + ix;
                        double b = (double)cx[6u * lx + ix];
                        double c = (double)cx[8u * lx + ix];
                        double ik = (double)cx[10u * lx + ix];
                        psi[x_off + xi] = b * psi[x_off + xi] + c * dez_dx;
                        psi[x_off + x_comp + xi] =
                            b * psi[x_off + x_comp + xi] + c * dey_dx;
                        d_ez_dx = ik * dez_dx + psi[x_off + xi];
                        d_ey_dx = ik * dey_dx + psi[x_off + x_comp + xi];
                    }
                    double d_ez_dy = dez_dy, d_ex_dy = dex_dy;
                    if (ly > 0u && (y < ly || y >= ny - ly)) {
                        uint32_t iy = (y < ly) ? y : (ly + y - (ny - ly));
                        size_t yi = ((size_t)z * (2u * ly) + iy) * nx + x;
                        double b = (double)cy[6u * ly + iy];
                        double c = (double)cy[8u * ly + iy];
                        double ik = (double)cy[10u * ly + iy];
                        psi[y_off + yi] = b * psi[y_off + yi] + c * dez_dy;
                        psi[y_off + y_comp + yi] =
                            b * psi[y_off + y_comp + yi] + c * dex_dy;
                        d_ez_dy = ik * dez_dy + psi[y_off + yi];
                        d_ex_dy = ik * dex_dy + psi[y_off + y_comp + yi];
                    }
                    double d_ey_dz = dey_dz, d_ex_dz = dex_dz;
                    if (lz > 0u && (z < lz || z >= nz - lz)) {
                        uint32_t iz = (z < lz) ? z : (lz + z - (nz - lz));
                        size_t zi = ((size_t)iz * ny + y) * nx + x;
                        double b = (double)cz[6u * lz + iz];
                        double c = (double)cz[8u * lz + iz];
                        double ik = (double)cz[10u * lz + iz];
                        psi[z_off + zi] = b * psi[z_off + zi] + c * dey_dz;
                        psi[z_off + z_comp + zi] =
                            b * psi[z_off + z_comp + zi] + c * dex_dz;
                        d_ey_dz = ik * dey_dz + psi[z_off + zi];
                        d_ex_dz = ik * dex_dz + psi[z_off + z_comp + zi];
                    }
                    double da[3], db[3];
                    ref_load_mat(D->h_mat_mode, mat_h, n, i, (double)D->da,
                                 (double)D->db, da, db);
                    h[i] = da[0] * h[i] - db[0] * (d_ez_dy - d_ey_dz);
                    h[n + i] = da[1] * h[n + i] - db[1] * (d_ex_dz - d_ez_dx);
                    h[2u * n + i] =
                        da[2] * h[2u * n + i] - db[2] * (d_ey_dx - d_ex_dy);
                }
            }
        }
        // E update
        for (uint32_t z = 0u; z < nz; z++) {
            for (uint32_t y = 0u; y < ny; y++) {
                for (uint32_t x = 0u; x < nx; x++) {
                    size_t i = (size_t)z * pl + (size_t)y * nx + x;
                    double hx0 = h[i], hy0 = h[n + i], hz0 = h[2u * n + i];
                    double ca[3], cb[3];
                    ref_load_mat(D->e_mat_mode, mat_e, n, i, (double)D->ca,
                                 (double)D->cb, ca, cb);
                    double jx = j_src ? (double)j_src[i] : 0.0;
                    double jy = j_src ? (double)j_src[n + i] : 0.0;
                    double jz = j_src ? (double)j_src[2u * n + i] : 0.0;
                    int in_px = (lx > 0u) && (x < lx || x >= nx - lx);
                    int in_py = (ly > 0u) && (y < ly || y >= ny - ly);
                    int in_pz = (lz > 0u) && (z < lz || z >= nz - lz);
                    uint32_t ix =
                        in_px ? ((x < lx) ? x : (lx + x - (nx - lx))) : 0u;
                    uint32_t iy =
                        in_py ? ((y < ly) ? y : (ly + y - (ny - ly))) : 0u;
                    uint32_t iz =
                        in_pz ? ((z < lz) ? z : (lz + z - (nz - lz))) : 0u;
                    size_t xi =
                        in_px ? (((size_t)z * ny + y) * (2u * lx) + ix) : 0u;
                    size_t yi =
                        in_py ? (((size_t)z * (2u * ly) + iy) * nx + x) : 0u;
                    size_t zi = in_pz ? (((size_t)iz * ny + y) * nx + x) : 0u;

                    if (y == 0u || z == 0u) {
                        e[i] = 0.0;
                    } else {
                        double dhz_dy = (hz0 - h[2u * n + i - nx]) * idy_inv;
                        double dhy_dz = (hy0 - h[n + i - pl]) * idz_inv;
                        double a = dhz_dy, b = dhy_dz;
                        if (in_py) {
                            size_t p = y_off + 2u * y_comp + yi;
                            psi[p] = (double)cy[iy] * psi[p] +
                                     (double)cy[2u * ly + iy] * dhz_dy;
                            a = (double)cy[4u * ly + iy] * dhz_dy + psi[p];
                        }
                        if (in_pz) {
                            size_t p = z_off + 2u * z_comp + zi;
                            psi[p] = (double)cz[iz] * psi[p] +
                                     (double)cz[2u * lz + iz] * dhy_dz;
                            b = (double)cz[4u * lz + iz] * dhy_dz + psi[p];
                        }
                        e[i] = (hard_j && jx != 0.0)
                                   ? jx
                                   : (ca[0] * e[i] +
                                      cb[0] * (a - b - (hard_j ? 0.0 : jx)));
                    }
                    if (x == 0u || z == 0u) {
                        e[n + i] = 0.0;
                    } else {
                        double dhx_dz = (hx0 - h[i - pl]) * idz_inv;
                        double dhz_dx = (hz0 - h[2u * n + i - 1u]) * idx_inv;
                        double a = dhx_dz, b = dhz_dx;
                        if (in_pz) {
                            size_t p = z_off + 3u * z_comp + zi;
                            psi[p] = (double)cz[iz] * psi[p] +
                                     (double)cz[2u * lz + iz] * dhx_dz;
                            a = (double)cz[4u * lz + iz] * dhx_dz + psi[p];
                        }
                        if (in_px) {
                            size_t p = x_off + 2u * x_comp + xi;
                            psi[p] = (double)cx[ix] * psi[p] +
                                     (double)cx[2u * lx + ix] * dhz_dx;
                            b = (double)cx[4u * lx + ix] * dhz_dx + psi[p];
                        }
                        e[n + i] =
                            (hard_j && jy != 0.0)
                                ? jy
                                : (ca[1] * e[n + i] +
                                   cb[1] * (a - b - (hard_j ? 0.0 : jy)));
                    }
                    if (x == 0u || y == 0u) {
                        e[2u * n + i] = 0.0;
                    } else {
                        double dhy_dx = (hy0 - h[n + i - 1u]) * idx_inv;
                        double dhx_dy = (hx0 - h[i - nx]) * idy_inv;
                        double a = dhy_dx, b = dhx_dy;
                        if (in_px) {
                            size_t p = x_off + 3u * x_comp + xi;
                            psi[p] = (double)cx[ix] * psi[p] +
                                     (double)cx[2u * lx + ix] * dhy_dx;
                            a = (double)cx[4u * lx + ix] * dhy_dx + psi[p];
                        }
                        if (in_py) {
                            size_t p = y_off + 3u * y_comp + yi;
                            psi[p] = (double)cy[iy] * psi[p] +
                                     (double)cy[2u * ly + iy] * dhx_dy;
                            b = (double)cy[4u * ly + iy] * dhx_dy + psi[p];
                        }
                        e[2u * n + i] =
                            (hard_j && jz != 0.0)
                                ? jz
                                : (ca[2] * e[2u * n + i] +
                                   cb[2] * (a - b - (hard_j ? 0.0 : jz)));
                    }
                }
            }
        }
    }
}

static void ref_ade_step(const bm_em_ade_desc *A, double *e, double *h,
                         const float *mat_e, const float *mat_h,
                         const float *j_src, double *st, const uint8_t *mask)
{
    const bm_em_fdtd_desc *D = &A->fdtd;
    const uint32_t nx = D->nx, ny = D->ny, nz = D->nz;
    const size_t pl = (size_t)nx * ny;
    const size_t n = pl * nz;
    const uint32_t bx = A->x1 - A->x0, by = A->y1 - A->y0, bz = A->z1 - A->z0;
    const size_t b_pl = (size_t)bx * by;
    const size_t b_vol = b_pl * bz;
    const double dt = (double)D->dt;
    const double eps0 = (double)A->eps0;
    const int per = (D->bc == BM_EM_BC_PERIODIC);
    const int hard_j = (j_src != NULL && D->src_mode == BM_EM_SRC_HARD);

    double kp[8], gp[8], bp[8], sum_bp = 0.0;
    uint32_t p_off[8], is_lor[8], cur = 0u;
    for (uint32_t p = 0u; p < A->n_poles; p++) {
        p_off[p] = cur;
        double gm = (double)A->poles[p].gamma;
        if (A->poles[p].kind == BM_EM_POLE_DRUDE) {
            double wp = (double)A->poles[p].omega_p;
            double beta = eps0 * wp * wp;
            double dp = 1.0 + 0.5 * gm * dt;
            kp[p] = (1.0 - 0.5 * gm * dt) / dp;
            gp[p] = 0.0;
            bp[p] = (0.5 * beta * dt) / dp;
            is_lor[p] = 0u;
            cur += 3u;
        } else {
            double w0 = (double)A->poles[p].omega_0;
            double w0sq = w0 * w0;
            double beta = eps0 * (double)A->poles[p].delta_eps * w0sq;
            double dp = 1.0 + 0.5 * gm * dt + 0.25 * w0sq * dt * dt;
            kp[p] = (1.0 - 0.5 * gm * dt - 0.25 * w0sq * dt * dt) / dp;
            gp[p] = -(w0sq * dt) / dp;
            bp[p] = (0.5 * beta * dt) / dp;
            is_lor[p] = 1u;
            cur += 6u;
        }
        sum_bp += bp[p];
    }
    double c_eps = (eps0 * (double)A->eps_inf) / dt;
    double denom = c_eps + 0.5 * (double)A->sigma_e + 0.5 * sum_bp;
    double ca_ade = (c_eps - 0.5 * (double)A->sigma_e - 0.5 * sum_bp) / denom;
    double cb_ade = 1.0 / denom;

    const double idx_inv = 1.0 / (double)D->dx;
    const double idy_inv = 1.0 / (double)D->dy;
    const double idz_inv = 1.0 / (double)D->dz;

    bm_em_fdtd_desc d1 = *D;
    d1.n_steps = 1u;
    for (uint32_t s = 0u; s < D->n_steps; s++) {
        // H update (identical to Yee H)
        for (uint32_t z = 0u; z < nz; z++) {
            for (uint32_t y = 0u; y < ny; y++) {
                for (uint32_t x = 0u; x < nx; x++) {
                    size_t i = (size_t)z * pl + (size_t)y * nx + x;
                    double ex0 = e[i], ey0 = e[n + i], ez0 = e[2u * n + i];
                    double ey_xp = 0.0, ez_xp = 0.0;
                    if (x + 1u < nx || per) {
                        uint32_t xp = (x + 1u < nx) ? (x + 1u) : 0u;
                        size_t ix = (size_t)z * pl + (size_t)y * nx + xp;
                        ey_xp = e[n + ix];
                        ez_xp = e[2u * n + ix];
                    }
                    double ex_yp = 0.0, ez_yp = 0.0;
                    if (y + 1u < ny || per) {
                        uint32_t yp = (y + 1u < ny) ? (y + 1u) : 0u;
                        size_t iy = (size_t)z * pl + (size_t)yp * nx + x;
                        ex_yp = e[iy];
                        ez_yp = e[2u * n + iy];
                    }
                    double ex_zp = 0.0, ey_zp = 0.0;
                    if (z + 1u < nz || per) {
                        uint32_t zp = (z + 1u < nz) ? (z + 1u) : 0u;
                        size_t iz = (size_t)zp * pl + (size_t)y * nx + x;
                        ex_zp = e[iz];
                        ey_zp = e[n + iz];
                    }
                    double da[3], db[3];
                    ref_load_mat(D->h_mat_mode, mat_h, n, i, (double)D->da,
                                 (double)D->db, da, db);
                    h[i] = da[0] * h[i] -
                           db[0] * ((ez_yp - ez0) * idy_inv -
                                    (ey_zp - ey0) * idz_inv);
                    h[n + i] = da[1] * h[n + i] -
                               db[1] * ((ex_zp - ex0) * idz_inv -
                                        (ez_xp - ez0) * idx_inv);
                    h[2u * n + i] = da[2] * h[2u * n + i] -
                                    db[2] * ((ey_xp - ey0) * idx_inv -
                                             (ex_yp - ex0) * idy_inv);
                }
            }
        }
        // E + ADE update
        for (uint32_t z = 0u; z < nz; z++) {
            for (uint32_t y = 0u; y < ny; y++) {
                for (uint32_t x = 0u; x < nx; x++) {
                    size_t i = (size_t)z * pl + (size_t)y * nx + x;
                    double hx0 = h[i], hy0 = h[n + i], hz0 = h[2u * n + i];
                    uint32_t xm = (x > 0u) ? (x - 1u) : (nx - 1u);
                    uint32_t ym = (y > 0u) ? (y - 1u) : (ny - 1u);
                    uint32_t zm = (z > 0u) ? (z - 1u) : (nz - 1u);
                    size_t ix = (size_t)z * pl + (size_t)y * nx + xm;
                    size_t iy = (size_t)z * pl + (size_t)ym * nx + x;
                    size_t iz = (size_t)zm * pl + (size_t)y * nx + x;
                    double jv[3] = {
                        j_src ? (double)j_src[i] : 0.0,
                        j_src ? (double)j_src[n + i] : 0.0,
                        j_src ? (double)j_src[2u * n + i] : 0.0,
                    };
                    double curl[3] = {
                        (hz0 - h[2u * n + iy]) * idy_inv -
                            (hy0 - h[n + iz]) * idz_inv,
                        (hx0 - h[iz]) * idz_inv -
                            (hz0 - h[2u * n + ix]) * idx_inv,
                        (hy0 - h[n + ix]) * idx_inv - (hx0 - h[iy]) * idy_inv,
                    };
                    int pec_z[3] = {(!per && (y == 0u || z == 0u)),
                                    (!per && (x == 0u || z == 0u)),
                                    (!per && (x == 0u || y == 0u))};
                    int in_box = (x >= A->x0 && x < A->x1 && y >= A->y0 &&
                                  y < A->y1 && z >= A->z0 && z < A->z1);
                    size_t bi = in_box ? ((size_t)(z - A->z0) * b_pl +
                                          (size_t)(y - A->y0) * bx +
                                          (x - A->x0))
                                       : 0u;
                    int is_disp = in_box && (mask == NULL || mask[bi] != 0u);
                    if (!is_disp) {
                        double ca[3], cb[3];
                        ref_load_mat(D->e_mat_mode, mat_e, n, i, (double)D->ca,
                                     (double)D->cb, ca, cb);
                        for (int c = 0; c < 3; c++) {
                            size_t ci = (size_t)c * n + i;
                            if (pec_z[c]) {
                                e[ci] = 0.0;
                            } else if (hard_j && jv[c] != 0.0) {
                                e[ci] = jv[c];
                            } else {
                                e[ci] = ca[c] * e[ci] +
                                        cb[c] * (curl[c] -
                                                 (hard_j ? 0.0 : jv[c]));
                            }
                        }
                    } else {
                        double sj[3] = {0.0, 0.0, 0.0};
                        for (uint32_t p = 0u; p < A->n_poles; p++) {
                            size_t base = (size_t)p_off[p] * b_vol + bi;
                            for (uint32_t c = 0u; c < 3u; c++) {
                                double t =
                                    (1.0 + kp[p]) * st[base + c * b_vol];
                                if (is_lor[p]) {
                                    t += gp[p] * st[base + (3u + c) * b_vol];
                                }
                                sj[c] += 0.5 * t;
                            }
                        }
                        double e_old[3] = {e[i], e[n + i], e[2u * n + i]};
                        double e_new[3];
                        for (int c = 0; c < 3; c++) {
                            if (pec_z[c]) {
                                e_new[c] = 0.0;
                            } else if (hard_j && jv[c] != 0.0) {
                                e_new[c] = jv[c];
                            } else {
                                e_new[c] =
                                    ca_ade * e_old[c] +
                                    cb_ade * (curl[c] - (hard_j ? 0.0 : jv[c]) -
                                              sj[c]);
                            }
                            e[(size_t)c * n + i] = e_new[c];
                        }
                        for (uint32_t p = 0u; p < A->n_poles; p++) {
                            size_t base = (size_t)p_off[p] * b_vol + bi;
                            for (uint32_t c = 0u; c < 3u; c++) {
                                if (pec_z[c]) {
                                    st[base + c * b_vol] = 0.0;
                                    if (is_lor[p]) {
                                        st[base + (3u + c) * b_vol] = 0.0;
                                    }
                                    continue;
                                }
                                double jo = st[base + c * b_vol];
                                double jn =
                                    kp[p] * jo + bp[p] * (e_new[c] + e_old[c]);
                                if (is_lor[p]) {
                                    double po = st[base + (3u + c) * b_vol];
                                    jn += gp[p] * po;
                                    st[base + (3u + c) * b_vol] =
                                        po + 0.5 * dt * (jn + jo);
                                }
                                st[base + c * b_vol] = jn;
                            }
                        }
                    }
                }
            }
        }
    }
}

static void ref_dft_accum(const bm_em_dft_desc *D, const float *e,
                          const float *h, const float *freqs, double *re,
                          double *im)
{
    const size_t pl = (size_t)D->nx * D->ny;
    const size_t vol = pl * D->nz;
    const size_t mon = (size_t)D->width * D->height;
    const size_t cs = mon * D->n_freqs;
    const double dt = (double)D->dt;
    for (uint32_t f = 0u; f < D->n_freqs; f++) {
        for (uint32_t v = 0u; v < D->height; v++) {
            for (uint32_t u = 0u; u < D->width; u++) {
                size_t po = (size_t)v * D->width + u;
                for (uint32_t comp = 0u; comp < 6u; comp++) {
                    size_t oi = (size_t)comp * cs + (size_t)f * mon + po;
                    double ar = D->zero_init ? 0.0 : re[oi];
                    double ai = D->zero_init ? 0.0 : im[oi];
                    const float *src =
                        (comp < 3u) ? (e + comp * vol)
                                    : (h + (comp - 3u) * vol);
                    double sh = (comp < 3u) ? 0.0 : (double)D->h_time_shift;
                    for (uint32_t s = 0u; s < D->n_steps; s++) {
                        size_t vi;
                        if (D->normal_axis == BM_EM_AXIS_Z) {
                            vi = (size_t)(D->slice_idx + s) * pl +
                                 (size_t)(D->v0 + v) * D->nx + (D->u0 + u);
                        } else if (D->normal_axis == BM_EM_AXIS_Y) {
                            vi = (size_t)(D->v0 + v) * pl +
                                 (size_t)D->slice_idx * D->nx + (D->u0 + u);
                        } else {
                            vi = (size_t)(D->v0 + v) * pl +
                                 (size_t)(D->u0 + u) * D->nx + D->slice_idx;
                        }
                        double t = ((double)(D->step_start + s) + sh) * dt;
                        double ang = -2.0 * EM_TEST_PI * (double)freqs[f] * t;
                        double val = (double)src[vi];
                        ar += val * (dt * cos(ang));
                        ai += val * (dt * sin(ang));
                    }
                    re[oi] = ar;
                    im[oi] = ai;
                }
            }
        }
    }
}

static void ref_poynting(const bm_em_poynting_desc *D, const float *re,
                         const float *im, double *s_out, double *flux_out)
{
    const size_t pix = (size_t)D->width * D->height;
    const size_t cs = pix * D->n_freqs;
    const double sc = (double)D->normal_sign * (double)D->cell_area;
    for (uint32_t f = 0u; f < D->n_freqs; f++) {
        double sum = 0.0;
        for (size_t i = 0u; i < pix; i++) {
            size_t o = (size_t)f * pix + i;
            double exr = re[0u * cs + o], exi = im[0u * cs + o];
            double eyr = re[1u * cs + o], eyi = im[1u * cs + o];
            double ezr = re[2u * cs + o], ezi = im[2u * cs + o];
            double hxr = re[3u * cs + o], hxi = im[3u * cs + o];
            double hyr = re[4u * cs + o], hyi = im[4u * cs + o];
            double hzr = re[5u * cs + o], hzi = im[5u * cs + o];
            double sx = 0.5 * ((eyr * hzr + eyi * hzi) - (ezr * hyr + ezi * hyi));
            double sy = 0.5 * ((ezr * hxr + ezi * hxi) - (exr * hzr + exi * hzi));
            double sz = 0.5 * ((exr * hyr + exi * hyi) - (eyr * hxr + eyi * hxi));
            s_out[0u * cs + o] = sx;
            s_out[1u * cs + o] = sy;
            s_out[2u * cs + o] = sz;
            sum += (D->normal_axis == BM_EM_AXIS_X)
                       ? sx
                       : ((D->normal_axis == BM_EM_AXIS_Y) ? sy : sz);
        }
        flux_out[f] = sc * sum;
    }
}

// ---------------------------------------------------------------------------
// Non-HW Tests: Validation, Pure-Double CPU Parity, Physics Proofs, TSan
// ---------------------------------------------------------------------------

static void test_validation(void)
{
    bm_em_params bad_p = {BM_EM_MAX_THREADS + 1u, 0u};
    CHECK(bm_em_params_check(&bad_p) == BM_ERR_RANGE, "threads > max");
    bad_p.threads = 1u;
    bad_p.flags = 1u;
    CHECK(bm_em_params_check(&bad_p) == BM_ERR_ARG, "nonzero flags");

    bm_em_fdtd_desc fd = {8u, 8u, 8u, 1u, 1.0f, 1.0f, 1.0f, 0.5f,
                          BM_EM_BC_PEC, BM_EM_MAT_UNIFORM, BM_EM_MAT_UNIFORM,
                          BM_EM_SRC_SOFT, 1.0f, 0.5f, 1.0f, 0.5f};
    CHECK(bm_em_fdtd_desc_check(&fd) == BM_OK, "valid fdtd desc");
    fd.bc = BM_EM_BC_CPML;
    CHECK(bm_em_fdtd_desc_check(&fd) == BM_ERR_ARG, "cpml bc rejected in fdtd");
    fd.bc = BM_EM_BC_PEC;
    fd.nx = UINT32_MAX;
    CHECK(bm_em_fdtd_desc_check(&fd) == BM_ERR_RANGE, "overflow nx");
    fd.nx = 8u;
    fd.dt = 0.0f;
    CHECK(bm_em_fdtd_desc_check(&fd) == BM_ERR_RANGE, "dt == 0");
    fd.dt = 0.5f;
    fd.ca = NAN;
    CHECK(bm_em_fdtd_desc_check(&fd) == BM_ERR_NONFINITE, "NaN ca");

    // Material & CFL helpers
    float dt_cfl = bm_em_cfl_dt(1.0f, 1.0f, 1.0f, 1.0f);
    CHECK(fabsf(dt_cfl - 1.0f / sqrtf(3.0f)) < 1e-6f, "cfl dt exact");
    CHECK(bm_em_cfl_dt(0.0f, 1.0f, 1.0f, 1.0f) == 0.0f, "cfl dt bad dx");
    float ca = 0.0f, cb = 0.0f, da = 0.0f, db = 0.0f;
    CHECK(bm_em_material_e_coeffs(2.0f, 0.4f, 0.5f, &ca, &cb) == BM_OK, "mat e");
    CHECK(bm_em_material_h_coeffs(1.0f, 0.0f, 0.5f, &da, &db) == BM_OK, "mat h");
    CHECK(fabsf(da - 1.0f) < 1e-6f && fabsf(db - 0.5f) < 1e-6f, "mat h values");

    // Overlap checks on CPU API
    float buf[3 * 8 * 8 * 8];
    memset(buf, 0, sizeof buf);
    fd.ca = 1.0f;
    CHECK(bm_cpu_em_fdtd_step_f32(&fd, buf, buf, NULL, NULL, NULL, NULL) ==
              BM_ERR_ARG,
          "fdtd overlap e==h rejected");
    float hbuf[3 * 8 * 8 * 8];
    memset(hbuf, 0, sizeof hbuf);
    CHECK(bm_cpu_em_fdtd_step_f32(&fd, buf, hbuf, NULL, NULL, buf, NULL) ==
              BM_ERR_ARG,
          "fdtd overlap e==j rejected");

    // CPML descriptor checks
    bm_em_cpml_desc cd = {fd, 2u, 2u, 2u, 3.0f, 1.0f, 1.0f,
                          3.2f, 3.2f, 3.2f, 0.05f, 1.0f};
    cd.fdtd.bc = BM_EM_BC_CPML;
    CHECK(bm_em_cpml_desc_check(&cd) == BM_OK, "valid cpml desc");
    cd.pml_x = 5u;
    CHECK(bm_em_cpml_desc_check(&cd) == BM_ERR_RANGE, "2*pml > nx");
    cd.pml_x = 0u;
    cd.pml_y = 0u;
    cd.pml_z = 0u;
    CHECK(bm_em_cpml_desc_check(&cd) == BM_ERR_RANGE, "all pml 0");

    // ADE descriptor checks
    bm_em_ade_desc ad;
    memset(&ad, 0, sizeof ad);
    ad.fdtd = fd;
    ad.eps0 = 1.0f;
    ad.eps_inf = 1.5f;
    ad.sigma_e = 0.0f;
    ad.n_poles = 1u;
    ad.poles[0].kind = BM_EM_POLE_LORENTZ;
    ad.poles[0].delta_eps = 0.5f;
    ad.poles[0].omega_0 = 0.0f;
    ad.poles[0].gamma = 0.1f;
    ad.x0 = 0u; ad.x1 = 8u; ad.y0 = 0u; ad.y1 = 8u; ad.z0 = 0u; ad.z1 = 8u;
    CHECK(bm_em_ade_desc_check(&ad) == BM_ERR_RANGE, "lorentz omega_0 == 0");
    ad.poles[0].omega_0 = 0.3f;
    CHECK(bm_em_ade_desc_check(&ad) == BM_OK, "valid ade desc");
    ad.n_poles = BM_EM_ADE_MAX_POLES + 1u;
    CHECK(bm_em_ade_desc_check(&ad) == BM_ERR_RANGE, "n_poles > max");

    // DFT & Poynting checks
    bm_em_dft_desc dft = {8u, 8u, 8u, BM_EM_AXIS_X, 0u, 0u, 0u, 8u, 8u, 4u,
                          0u, 2u, 0.5f, 0.5f, 0u};
    CHECK(bm_em_dft_desc_check(&dft) == BM_ERR_ARG, "n_steps>1 requires Z");
    dft.normal_axis = BM_EM_AXIS_Z;
    CHECK(bm_em_dft_desc_check(&dft) == BM_OK, "valid dft desc");
    float bad_freqs[4] = {0.1f, NAN, 0.2f, 0.3f};
    float dft_re[6 * 4 * 8 * 8], dft_im[6 * 4 * 8 * 8];
    CHECK(bm_cpu_em_dft_accum_f32(&dft, buf, hbuf, bad_freqs, dft_re, dft_im,
                                  NULL) == BM_ERR_NONFINITE,
          "non-finite freq rejected");

    bm_em_poynting_desc pd = {8u, 8u, 4u, BM_EM_AXIS_Z, 0.0f, 1.0f};
    CHECK(bm_em_poynting_desc_check(&pd) == BM_ERR_RANGE, "normal_sign == 0");
    pd.normal_sign = 1e20f;
    pd.cell_area = 1e20f;
    CHECK(bm_em_poynting_desc_check(&pd) == BM_ERR_RANGE,
          "poynting normal_sign*cell_area overflow");
    pd.normal_sign = 1.0f;
    pd.cell_area = 1.0f;
    CHECK(bm_em_poynting_desc_check(&pd) == BM_OK, "valid poynting desc");

    // Extreme float32 ratio overflow & uint32 step wraparound guards
    bm_em_fdtd_desc fd_sub = fd;
    fd_sub.dx = 1e-39f;
    CHECK(bm_em_fdtd_desc_check(&fd_sub) == BM_ERR_RANGE,
          "subnormal dx inverse overflow");
    CHECK(bm_em_cfl_dt(1e38f, 1e38f, 1e38f, 1e-40f) == 0.0f,
          "cfl dt overflow returns 0");
    CHECK(bm_em_material_e_coeffs(1e-38f, 0.0f, 1e38f, &ca, &cb) ==
              BM_ERR_RANGE,
          "mat e cb overflow rejected");
    CHECK(bm_em_material_h_coeffs(1e-38f, 0.0f, 1e38f, &da, &db) ==
              BM_ERR_RANGE,
          "mat h db overflow rejected");
    bm_em_ade_desc ad_ovf = ad;
    ad_ovf.n_poles = 1u;
    ad_ovf.eps0 = 1e20f;
    ad_ovf.poles[0].kind = BM_EM_POLE_DRUDE;
    ad_ovf.poles[0].omega_p = 1e20f;
    ad_ovf.poles[0].gamma = 0.0f;
    CHECK(bm_em_ade_desc_check(&ad_ovf) == BM_ERR_RANGE,
          "ade pole bp overflow rejected");
    bm_em_dft_desc dft_wrap = dft;
    dft_wrap.step_start = UINT32_MAX;
    dft_wrap.n_steps = 1u;
    CHECK(bm_em_dft_desc_check(&dft_wrap) == BM_OK,
          "dft step_start==UINT32_MAX n_steps==1 ok");
    dft_wrap.n_steps = 2u;
    CHECK(bm_em_dft_desc_check(&dft_wrap) == BM_ERR_RANGE,
          "dft step_start+n_steps uint32 wrap rejected");
}

static void test_cpu_double_parity(void)
{
    uint64_t rng = 0x121001ull;
    // 1. Yee FDTD across BCs, material modes, soft/hard sources, odd & 1x1x1
    const uint32_t shapes[2][3] = {{13u, 11u, 9u}, {1u, 1u, 1u}};
    for (int si = 0; si < 2; si++) {
        uint32_t nx = shapes[si][0], ny = shapes[si][1], nz = shapes[si][2];
        size_t n = (size_t)nx * ny * nz;
        for (int bc = 0; bc < 2; bc++) {
            for (int mm = 0; mm < 3; mm++) {
                for (int src_m = 0; src_m < 2; src_m++) {
                    bm_em_fdtd_desc D = {nx,
                                         ny,
                                         nz,
                                         3u,
                                         0.9f,
                                         1.1f,
                                         1.05f,
                                         0.35f,
                                         (bm_em_bc)bc,
                                         (bm_em_mat_mode)mm,
                                         (bm_em_mat_mode)((mm + 1) % 3),
                                         (bm_em_src_mode)src_m,
                                         0.98f,
                                         0.35f,
                                         0.99f,
                                         0.34f};
                    float *e = (float *)malloc(3u * n * sizeof(float));
                    float *h = (float *)malloc(3u * n * sizeof(float));
                    float *j = (float *)calloc(3u * n, sizeof(float));
                    double *er = (double *)malloc(3u * n * sizeof(double));
                    double *hr = (double *)malloc(3u * n * sizeof(double));
                    size_t me_f = bm_em_mat_bytes(nx, ny, nz, D.e_mat_mode) / 4u;
                    size_t mh_f = bm_em_mat_bytes(nx, ny, nz, D.h_mat_mode) / 4u;
                    float *me = me_f ? (float *)malloc(me_f * 4u) : NULL;
                    float *mh = mh_f ? (float *)malloc(mh_f * 4u) : NULL;
                    for (size_t i = 0u; i < 3u * n; i++) {
                        e[i] = rand_f32(&rng, -1.0f, 1.0f);
                        h[i] = rand_f32(&rng, -1.0f, 1.0f);
                        er[i] = (double)e[i];
                        hr[i] = (double)h[i];
                    }
                    j[n / 2u] = 0.25f;
                    j[n + n / 2u] = -0.15f;
                    for (size_t i = 0u; i < me_f; i++) {
                        me[i] = (i < me_f / 2u) ? rand_f32(&rng, 0.9f, 1.0f)
                                                : rand_f32(&rng, 0.1f, 0.35f);
                    }
                    for (size_t i = 0u; i < mh_f; i++) {
                        mh[i] = (i < mh_f / 2u) ? rand_f32(&rng, 0.9f, 1.0f)
                                                : rand_f32(&rng, 0.1f, 0.35f);
                    }
                    bm_status st =
                        bm_cpu_em_fdtd_step_f32(&D, e, h, me, mh, j, NULL);
                    CHECK(st == BM_OK, "cpu fdtd ok");
                    ref_fdtd_step(&D, er, hr, me, mh, j);
                    err_stats se = compare_f32_f64(e, er, 3u * n);
                    err_stats sh = compare_f32_f64(h, hr, 3u * n);
                    CHECK(!se.nonfinite && se.rel_l2 < 1e-5 &&
                              se.max_abs < 1e-5 + 1e-5 * se.max_ref,
                          "cpu fdtd E parity si=%d bc=%d mm=%d src=%d rl=%.3e",
                          si, bc, mm, src_m, se.rel_l2);
                    CHECK(!sh.nonfinite && sh.rel_l2 < 1e-5 &&
                              sh.max_abs < 1e-5 + 1e-5 * sh.max_ref,
                          "cpu fdtd H parity si=%d bc=%d mm=%d src=%d rl=%.3e",
                          si, bc, mm, src_m, sh.rel_l2);
                    free(e); free(h); free(j); free(er); free(hr);
                    free(me); free(mh);
                }
            }
        }
    }

    // 2. CPML pure-double parity (6-face & single-axis Z-only)
    for (int mode = 0; mode < 2; mode++) {
        uint32_t nx = 15u, ny = 13u, nz = 11u;
        size_t n = (size_t)nx * ny * nz;
        bm_em_cpml_desc C;
        memset(&C, 0, sizeof C);
        C.fdtd = (bm_em_fdtd_desc){nx, ny, nz, 4u, 1.0f, 1.0f, 1.0f, 0.45f,
                                   BM_EM_BC_CPML,
                                   mode ? BM_EM_MAT_ANISOTROPIC
                                        : BM_EM_MAT_ISOTROPIC,
                                   BM_EM_MAT_UNIFORM, BM_EM_SRC_SOFT, 1.0f,
                                   0.45f, 1.0f, 0.45f};
        C.pml_x = mode ? 0u : 3u;
        C.pml_y = mode ? 0u : 3u;
        C.pml_z = 3u;
        C.poly_m = 3.0f;
        C.poly_ma = 1.0f;
        C.kappa_max = 2.0f;
        C.sigma_max_x = 3.0f;
        C.sigma_max_y = 3.0f;
        C.sigma_max_z = 3.0f;
        C.alpha_max = 0.05f;
        C.eps0 = 1.0f;
        size_t psi_f = bm_em_cpml_psi_bytes(&C) / 4u;
        size_t cf_f = bm_em_cpml_coeffs_bytes(&C) / 4u;
        size_t me_f = bm_em_mat_bytes(nx, ny, nz, C.fdtd.e_mat_mode) / 4u;
        float *e = (float *)malloc(3u * n * 4u);
        float *h = (float *)malloc(3u * n * 4u);
        float *me = (float *)malloc(me_f * 4u);
        float *psi = (float *)calloc(psi_f, 4u);
        float *cf = (float *)malloc(cf_f * 4u);
        double *er = (double *)malloc(3u * n * sizeof(double));
        double *hr = (double *)malloc(3u * n * sizeof(double));
        double *psir = (double *)calloc(psi_f, sizeof(double));
        CHECK(bm_em_cpml_init_coeffs_f32(&C, cf) == BM_OK, "cpml init coeffs");
        for (size_t i = 0u; i < 3u * n; i++) {
            e[i] = rand_f32(&rng, -1.0f, 1.0f);
            h[i] = rand_f32(&rng, -1.0f, 1.0f);
            er[i] = e[i];
            hr[i] = h[i];
        }
        for (size_t i = 0u; i < me_f; i++) {
            me[i] = (i < me_f / 2u) ? rand_f32(&rng, 0.92f, 1.0f)
                                    : rand_f32(&rng, 0.2f, 0.45f);
        }
        CHECK(bm_cpu_em_cpml_step_f32(&C, e, h, me, NULL, NULL, psi, cf, NULL) ==
                  BM_OK,
              "cpu cpml ok");
        ref_cpml_step(&C, er, hr, me, NULL, NULL, psir, cf);
        err_stats se = compare_f32_f64(e, er, 3u * n);
        err_stats sh = compare_f32_f64(h, hr, 3u * n);
        err_stats sp = compare_f32_f64(psi, psir, psi_f);
        CHECK(!se.nonfinite && se.rel_l2 < 1e-5 &&
                  se.max_abs < 1e-5 + 1e-5 * se.max_ref,
              "cpu cpml E parity mode=%d rl=%.3e", mode, se.rel_l2);
        CHECK(!sh.nonfinite && sh.rel_l2 < 1e-5 &&
                  sh.max_abs < 1e-5 + 1e-5 * sh.max_ref,
              "cpu cpml H parity mode=%d rl=%.3e", mode, sh.rel_l2);
        CHECK(!sp.nonfinite && sp.rel_l2 < 1e-5 &&
                  sp.max_abs < 1e-5 + 1e-5 * sp.max_ref,
              "cpu cpml psi parity mode=%d rl=%.3e", mode, sp.rel_l2);
        free(e); free(h); free(me); free(psi); free(cf);
        free(er); free(hr); free(psir);
    }

    // 3. ADE multi-pole Drude + Lorentz pure-double parity (masked & unmasked)
    for (int masked = 0; masked < 2; masked++) {
        uint32_t nx = 13u, ny = 11u, nz = 9u;
        size_t n = (size_t)nx * ny * nz;
        bm_em_ade_desc A;
        memset(&A, 0, sizeof A);
        A.fdtd = (bm_em_fdtd_desc){nx, ny, nz, 4u, 1.0f, 1.0f, 1.0f, 0.45f,
                                   masked ? BM_EM_BC_PERIODIC : BM_EM_BC_PEC,
                                   BM_EM_MAT_UNIFORM, BM_EM_MAT_UNIFORM,
                                   BM_EM_SRC_SOFT, 1.0f, 0.45f, 1.0f, 0.45f};
        A.eps0 = 1.0f;
        A.eps_inf = 1.4f;
        A.sigma_e = 0.02f;
        A.n_poles = 3u;
        A.poles[0] = (bm_em_ade_pole){BM_EM_POLE_DRUDE, 0.35f, 0.0f, 0.0f, 0.05f};
        A.poles[1] = (bm_em_ade_pole){BM_EM_POLE_LORENTZ, 0.0f, 0.7f, 0.4f, 0.06f};
        A.poles[2] = (bm_em_ade_pole){BM_EM_POLE_DRUDE, 0.20f, 0.0f, 0.0f, 0.02f};
        A.x0 = masked ? 2u : 0u;
        A.x1 = masked ? 11u : nx;
        A.y0 = masked ? 1u : 0u;
        A.y1 = masked ? 10u : ny;
        A.z0 = masked ? 2u : 0u;
        A.z1 = masked ? 8u : nz;
        size_t st_f = bm_em_ade_state_bytes(&A) / 4u;
        size_t bvol = (size_t)(A.x1 - A.x0) * (A.y1 - A.y0) * (A.z1 - A.z0);
        float *e = (float *)malloc(3u * n * 4u);
        float *h = (float *)malloc(3u * n * 4u);
        float *st_a = (float *)calloc(st_f, 4u);
        uint8_t *mk = masked ? (uint8_t *)malloc(bvol) : NULL;
        double *er = (double *)malloc(3u * n * sizeof(double));
        double *hr = (double *)malloc(3u * n * sizeof(double));
        double *str = (double *)calloc(st_f, sizeof(double));
        for (size_t i = 0u; i < 3u * n; i++) {
            e[i] = rand_f32(&rng, -1.0f, 1.0f);
            h[i] = rand_f32(&rng, -1.0f, 1.0f);
            er[i] = e[i];
            hr[i] = h[i];
        }
        if (mk) {
            for (size_t i = 0u; i < bvol; i++) {
                mk[i] = (uint8_t)((splitmix64(&rng) & 1u) != 0u);
            }
        }
        CHECK(bm_cpu_em_ade_step_f32(&A, e, h, NULL, NULL, NULL, st_a, mk,
                                     NULL) == BM_OK,
              "cpu ade ok");
        ref_ade_step(&A, er, hr, NULL, NULL, NULL, str, mk);
        err_stats se = compare_f32_f64(e, er, 3u * n);
        err_stats ss = compare_f32_f64(st_a, str, st_f);
        CHECK(!se.nonfinite && se.rel_l2 < 1e-5 &&
                  se.max_abs < 1e-5 + 1e-5 * se.max_ref,
              "cpu ade E parity masked=%d rl=%.3e", masked, se.rel_l2);
        CHECK(!ss.nonfinite && ss.rel_l2 < 1e-5 &&
                  ss.max_abs < 1e-5 + 1e-5 * ss.max_ref,
              "cpu ade state parity masked=%d rl=%.3e", masked, ss.rel_l2);
        free(e); free(h); free(st_a); free(mk); free(er); free(hr); free(str);
    }

    // 4. DFT & Poynting pure-double parity across all 3 normal axes
    for (int ax = 0; ax < 3; ax++) {
        uint32_t nx = 13u, ny = 11u, nz = 9u;
        size_t n = (size_t)nx * ny * nz;
        uint32_t W = (ax == 0) ? 7u : 9u;
        uint32_t H = (ax == 2) ? 7u : 6u;
        uint32_t F = 9u;
        uint32_t steps = (ax == 2) ? 5u : 1u;
        bm_em_dft_desc dft = {nx, ny, nz, (bm_em_axis)ax, 2u, 1u, 1u, W, H, F,
                              5000u, steps, 0.45f, 0.5f, 0u};
        float *e = (float *)malloc(3u * n * 4u);
        float *h = (float *)malloc(3u * n * 4u);
        float *fr = (float *)malloc(F * 4u);
        size_t df = bm_em_dft_bytes(&dft) / 4u;
        float *dre = (float *)malloc(df * 4u);
        float *dim = (float *)malloc(df * 4u);
        double *drer = (double *)malloc(df * sizeof(double));
        double *dimr = (double *)malloc(df * sizeof(double));
        for (size_t i = 0u; i < 3u * n; i++) {
            e[i] = rand_f32(&rng, -1.0f, 1.0f);
            h[i] = rand_f32(&rng, -1.0f, 1.0f);
        }
        for (uint32_t f = 0u; f < F; f++) {
            fr[f] = 0.02f + 0.03f * (float)f;
        }
        for (size_t i = 0u; i < df; i++) {
            dre[i] = rand_f32(&rng, -0.5f, 0.5f);
            dim[i] = rand_f32(&rng, -0.5f, 0.5f);
            drer[i] = dre[i];
            dimr[i] = dim[i];
        }
        CHECK(bm_cpu_em_dft_accum_f32(&dft, e, h, fr, dre, dim, NULL) == BM_OK,
              "cpu dft ok");
        ref_dft_accum(&dft, e, h, fr, drer, dimr);
        err_stats sr = compare_f32_f64(dre, drer, df);
        err_stats si = compare_f32_f64(dim, dimr, df);
        CHECK(!sr.nonfinite && sr.rel_l2 < 1e-5 &&
                  sr.max_abs < 1e-5 + 1e-5 * sr.max_ref,
              "cpu dft Re ax=%d rl=%.3e", ax, sr.rel_l2);
        CHECK(!si.nonfinite && si.rel_l2 < 1e-5 &&
                  si.max_abs < 1e-5 + 1e-5 * si.max_ref,
              "cpu dft Im ax=%d rl=%.3e", ax, si.rel_l2);

        bm_em_poynting_desc pd = {W, H, F, (bm_em_axis)ax,
                                  (ax & 1) ? -1.0f : 1.0f, 0.25f};
        size_t sf = bm_em_poynting_vec_bytes(&pd) / 4u;
        float *sv = (float *)malloc(sf * 4u);
        float *fl = (float *)malloc(F * 4u);
        double *svr = (double *)malloc(sf * sizeof(double));
        double *flr = (double *)malloc(F * sizeof(double));
        CHECK(bm_cpu_em_poynting_f32(&pd, dre, dim, sv, fl, NULL) == BM_OK,
              "cpu poynting ok");
        ref_poynting(&pd, dre, dim, svr, flr);
        err_stats ssv = compare_f32_f64(sv, svr, sf);
        err_stats sfl = compare_f32_f64(fl, flr, F);
        CHECK(!ssv.nonfinite && ssv.rel_l2 < 1e-5 &&
                  ssv.max_abs < 1e-5 + 1e-5 * ssv.max_ref,
              "cpu poynting S ax=%d rl=%.3e", ax, ssv.rel_l2);
        CHECK(!sfl.nonfinite && sfl.rel_l2 < 1e-5 &&
                  sfl.max_abs < 1e-5 + 1e-5 * sfl.max_ref,
              "cpu poynting flux ax=%d rl=%.3e", ax, sfl.rel_l2);
        free(e); free(h); free(fr); free(dre); free(dim);
        free(drer); free(dimr); free(sv); free(fl); free(svr); free(flr);
    }
}

static void test_physics_cavity_divb_cfl(void)
{
    // Exact 3D PEC rectangular cavity TM_{1,1,1} eigenmode & div(H) == 0.
    const uint32_t nx = 16u, ny = 14u, nz = 12u;
    const size_t pl = (size_t)nx * ny;
    const size_t n = pl * nz;
    const double dx = 1.0, dy = 1.0, dz = 1.0;
    const double dt = 0.5 * (double)bm_em_cfl_dt(1.0f, 1.0f, 1.0f, 1.0f);
    const double kx = EM_TEST_PI / (nx * dx);
    const double ky = EM_TEST_PI / (ny * dy);
    const double kz = EM_TEST_PI / (nz * dz);
    const double sx = 2.0 * sin(0.5 * kx * dx) / dx;
    const double sy = 2.0 * sin(0.5 * ky * dy) / dy;
    const double sz = 2.0 * sin(0.5 * kz * dz) / dz;
    const double k_num_sq = sx * sx + sy * sy + sz * sz;
    const double w_num =
        (2.0 / dt) * asin(0.5 * dt * sqrt(k_num_sq));
    const double sw = 2.0 * sin(0.5 * w_num * dt) / dt; // == sqrt(k_num_sq)

    // TM_{1,1,1}: Hz = 0, div_h(E) = 0 -> Ex0*sx + Ey0*sy + Ez0*sz = 0
    const double Ez0 = 1.0;
    const double k_t_sq = sx * sx + sy * sy;
    const double Ex0 = -(sx * sz / k_t_sq) * Ez0;
    const double Ey0 = -(sy * sz / k_t_sq) * Ez0;
    // From curl E = -dH/dt: H(n+0.5) = H0 * sin(w*(n+0.5)*dt)
    const double Hx0 = -(sy * Ez0 - sz * Ey0) / sw;
    const double Hy0 = -(sz * Ex0 - sx * Ez0) / sw;

    float *e = (float *)calloc(3u * n, sizeof(float));
    float *h = (float *)calloc(3u * n, sizeof(float));
    // Initialize E at t = 0 and H at t = -0.5 * dt
    const double sin_mh = sin(-0.5 * w_num * dt);
    for (uint32_t z = 0u; z < nz; z++) {
        for (uint32_t y = 0u; y < ny; y++) {
            for (uint32_t x = 0u; x < nx; x++) {
                size_t i = (size_t)z * pl + (size_t)y * nx + x;
                e[i] = (float)(Ex0 * cos(kx * (x + 0.5) * dx) *
                               sin(ky * y * dy) * sin(kz * z * dz));
                e[n + i] = (float)(Ey0 * sin(kx * x * dx) *
                                   cos(ky * (y + 0.5) * dy) * sin(kz * z * dz));
                e[2u * n + i] = (float)(Ez0 * sin(kx * x * dx) *
                                        sin(ky * y * dy) *
                                        cos(kz * (z + 0.5) * dz));
                h[i] = (float)(Hx0 * sin(kx * x * dx) *
                               cos(ky * (y + 0.5) * dy) *
                               cos(kz * (z + 0.5) * dz) * sin_mh);
                h[n + i] = (float)(Hy0 * cos(kx * (x + 0.5) * dx) *
                                   sin(ky * y * dy) * cos(kz * (z + 0.5) * dz) *
                                   sin_mh);
                h[2u * n + i] = 0.0f;
            }
        }
    }

    const uint32_t steps = 80u;
    bm_em_fdtd_desc D = {nx, ny, nz, steps, 1.0f, 1.0f, 1.0f, (float)dt,
                         BM_EM_BC_PEC, BM_EM_MAT_UNIFORM, BM_EM_MAT_UNIFORM,
                         BM_EM_SRC_SOFT, 1.0f, (float)dt, 1.0f, (float)dt};
    CHECK(bm_cpu_em_fdtd_step_f32(&D, e, h, NULL, NULL, NULL, NULL) == BM_OK,
          "cavity evolve ok");

    double *e_an = (double *)calloc(3u * n, sizeof(double));
    double *h_an = (double *)calloc(3u * n, sizeof(double));
    const double cos_n = cos(w_num * (double)steps * dt);
    const double sin_nh = sin(w_num * ((double)steps - 0.5) * dt);
    double max_div_h = 0.0;
    for (uint32_t z = 0u; z < nz; z++) {
        for (uint32_t y = 0u; y < ny; y++) {
            for (uint32_t x = 0u; x < nx; x++) {
                size_t i = (size_t)z * pl + (size_t)y * nx + x;
                e_an[i] = Ex0 * cos(kx * (x + 0.5) * dx) * sin(ky * y * dy) *
                          sin(kz * z * dz) * cos_n;
                e_an[n + i] = Ey0 * sin(kx * x * dx) *
                              cos(ky * (y + 0.5) * dy) * sin(kz * z * dz) *
                              cos_n;
                e_an[2u * n + i] = Ez0 * sin(kx * x * dx) * sin(ky * y * dy) *
                                   cos(kz * (z + 0.5) * dz) * cos_n;
                h_an[i] = Hx0 * sin(kx * x * dx) * cos(ky * (y + 0.5) * dy) *
                          cos(kz * (z + 0.5) * dz) * sin_nh;
                h_an[n + i] = Hy0 * cos(kx * (x + 0.5) * dx) *
                              sin(ky * y * dy) * cos(kz * (z + 0.5) * dz) *
                              sin_nh;
                h_an[2u * n + i] = 0.0;

                // Discrete divergence div_h(H) at cell center (x+0.5,y+0.5,z+0.5)
                double hxp = (x + 1u < nx) ? (double)h[i + 1u] : 0.0;
                double hyp = (y + 1u < ny) ? (double)h[n + i + nx] : 0.0;
                double hzp = (z + 1u < nz) ? (double)h[2u * n + i + pl] : 0.0;
                double div_h = (hxp - (double)h[i]) / dx +
                               (hyp - (double)h[n + i]) / dy +
                               (hzp - (double)h[2u * n + i]) / dz;
                if (fabs(div_h) > max_div_h) {
                    max_div_h = fabs(div_h);
                }
            }
        }
    }
    err_stats se = compare_f32_f64(e, e_an, 3u * n);
    err_stats sh = compare_f32_f64(h, h_an, 3u * n);
    CHECK(!se.nonfinite && se.rel_l2 < 5e-5,
          "PEC cavity TM111 E eigenmode rl=%.3e", se.rel_l2);
    CHECK(!sh.nonfinite && sh.rel_l2 < 5e-5,
          "PEC cavity TM111 H eigenmode rl=%.3e", sh.rel_l2);
    CHECK(max_div_h < 2e-6, "PEC cavity div_h(B) == 0 max=%.3e", max_div_h);

    // CFL stability check: dt = 0.99 * cfl stays bounded, 1.08 * cfl grows.
    {
        bm_em_fdtd_desc Ds = D;
        Ds.n_steps = 80u;
        Ds.dt = 0.99f * bm_em_cfl_dt(1.0f, 1.0f, 1.0f, 1.0f);
        Ds.cb = Ds.dt;
        Ds.db = Ds.dt;
        memset(e, 0, 3u * n * 4u);
        memset(h, 0, 3u * n * 4u);
        e[2u * n + (nz / 2u) * pl + (ny / 2u) * nx + (nx / 2u)] = 1.0f;
        CHECK(bm_cpu_em_fdtd_step_f32(&Ds, e, h, NULL, NULL, NULL, NULL) ==
                  BM_OK,
              "cfl stable run");
        double max_st = 0.0;
        for (size_t i = 0u; i < 3u * n; i++) {
            if (fabs((double)e[i]) > max_st) {
                max_st = fabs((double)e[i]);
            }
        }
        CHECK(isfinite(max_st) && max_st < 2.0,
              "CFL 0.99 stable max=%.3e", max_st);

        Ds.dt = 1.08f * bm_em_cfl_dt(1.0f, 1.0f, 1.0f, 1.0f);
        Ds.cb = Ds.dt;
        Ds.db = Ds.dt;
        memset(e, 0, 3u * n * 4u);
        memset(h, 0, 3u * n * 4u);
        e[2u * n + (nz / 2u) * pl + (ny / 2u) * nx + (nx / 2u)] = 1.0f;
        CHECK(bm_cpu_em_fdtd_step_f32(&Ds, e, h, NULL, NULL, NULL, NULL) ==
                  BM_OK,
              "cfl unstable run");
        double max_un = 0.0;
        for (size_t i = 0u; i < 3u * n; i++) {
            if (fabs((double)e[i]) > max_un) {
                max_un = fabs((double)e[i]);
            }
        }
        CHECK(max_un > 1e3, "CFL 1.08 unstable growth max=%.3e", max_un);
    }

    free(e); free(h); free(e_an); free(h_an);
}

static void test_physics_cpml_reflection(void)
{
    // 40^3 with L=10 CPML vs 96^3 free-space reference -> prove < -55 dB.
    const uint32_t ns = 40u, nr = 96u, L = 10u;
    const size_t vol_s = (size_t)ns * ns * ns;
    const size_t vol_r = (size_t)nr * nr * nr;
    const float dt = 0.5f;

    bm_em_cpml_desc C;
    memset(&C, 0, sizeof C);
    C.fdtd = (bm_em_fdtd_desc){ns, ns, ns, 1u, 1.0f, 1.0f, 1.0f, dt,
                               BM_EM_BC_CPML, BM_EM_MAT_UNIFORM,
                               BM_EM_MAT_UNIFORM, BM_EM_SRC_SOFT, 1.0f, dt,
                               1.0f, dt};
    C.pml_x = L; C.pml_y = L; C.pml_z = L;
    C.poly_m = 3.0f;
    C.poly_ma = 1.0f;
    C.kappa_max = 1.0f;
    C.sigma_max_x = 0.8f * (C.poly_m + 1.0f);
    C.sigma_max_y = C.sigma_max_x;
    C.sigma_max_z = C.sigma_max_x;
    C.alpha_max = 0.05f;
    C.eps0 = 1.0f;

    bm_em_fdtd_desc R = {nr, nr, nr, 1u, 1.0f, 1.0f, 1.0f, dt, BM_EM_BC_PEC,
                         BM_EM_MAT_UNIFORM, BM_EM_MAT_UNIFORM, BM_EM_SRC_SOFT,
                         1.0f, dt, 1.0f, dt};

    float *es = (float *)calloc(3u * vol_s, 4u);
    float *hs = (float *)calloc(3u * vol_s, 4u);
    float *psi = (float *)calloc(bm_em_cpml_psi_bytes(&C) / 4u, 4u);
    float *cf = (float *)malloc(bm_em_cpml_coeffs_bytes(&C));
    CHECK(bm_em_cpml_init_coeffs_f32(&C, cf) == BM_OK, "cpml refl coeffs");

    float *er = (float *)calloc(3u * vol_r, 4u);
    float *hr = (float *)calloc(3u * vol_r, 4u);

    const uint32_t cs = ns / 2u, cr = nr / 2u;
    const size_t src_s = 2u * vol_s + ((size_t)cs * ns + cs) * ns + cs;
    const size_t src_r = 2u * vol_r + ((size_t)cr * nr + cr) * nr + cr;
    // Probe 8 cells from center (2 cells from PML wall at cs + 10 = 30!)
    const size_t prb_s = 2u * vol_s + ((size_t)cs * ns + cs) * ns + (cs + 8u);
    const size_t prb_r = 2u * vol_r + ((size_t)cr * nr + cr) * nr + (cr + 8u);

    double max_ref = 0.0, max_err = 0.0;
    const uint32_t n_steps = 80u;
    for (uint32_t t = 0u; t < n_steps; t++) {
        // Smooth derivative-of-Gaussian pulse (zero DC, well resolved)
        double tau = ((double)t - 20.0) / 5.0;
        float pulse = (float)(-2.0 * tau * exp(-tau * tau));
        es[src_s] += pulse;
        er[src_r] += pulse;
        CHECK(bm_cpu_em_cpml_step_f32(&C, es, hs, NULL, NULL, NULL, psi, cf,
                                      NULL) == BM_OK,
              "cpml refl step");
        CHECK(bm_cpu_em_fdtd_step_f32(&R, er, hr, NULL, NULL, NULL, NULL) ==
                  BM_OK,
              "ref free-space step");
        double vr = (double)er[prb_r];
        double vs = (double)es[prb_s];
        if (fabs(vr) > max_ref) {
            max_ref = fabs(vr);
        }
        if (fabs(vs - vr) > max_err) {
            max_err = fabs(vs - vr);
        }
    }
    double ratio = (max_ref > 0.0) ? (max_err / max_ref) : 1.0;
    double refl_db = 20.0 * log10(ratio > 1e-12 ? ratio : 1e-12);
    CHECK(max_ref > 1e-2 && refl_db < -55.0,
          "CPML reflection=%.2f dB (ratio=%.3e, peak=%.3e, must be < -55 dB)",
          refl_db, ratio, max_ref);

    free(es); free(hs); free(psi); free(cf); free(er); free(hr);
}

static void test_physics_ade_fresnel(void)
{
    // Plane-wave Fresnel reflection/transmission of a 2-pole Drude-Lorentz slab
    // in a 4 x 4 x 700 periodic domain (1D propagation along Z).
    const uint32_t nx = 4u, ny = 4u, nz = 700u;
    const size_t pl = (size_t)nx * ny;
    const size_t vol = pl * nz;
    const float dt = 0.5f;
    const uint32_t z_src = 260u, z_r = 285u, z_slab0 = 305u, z_slab1 = 335u,
                   z_t = 355u;
    const uint32_t n_steps = 800u;
    const uint32_t F = 6u;
    float freqs[6] = {0.015f, 0.020f, 0.025f, 0.030f, 0.035f, 0.055f};

    bm_em_ade_desc A;
    memset(&A, 0, sizeof A);
    A.fdtd = (bm_em_fdtd_desc){nx, ny, nz, 1u, 1.0f, 1.0f, 1.0f, dt,
                               BM_EM_BC_PERIODIC, BM_EM_MAT_UNIFORM,
                               BM_EM_MAT_UNIFORM, BM_EM_SRC_SOFT, 1.0f, dt,
                               1.0f, dt};
    A.eps0 = 1.0f;
    A.eps_inf = 1.5f;
    A.sigma_e = 0.0f;
    A.n_poles = 2u;
    A.poles[0] = (bm_em_ade_pole){BM_EM_POLE_DRUDE, 0.14f, 0.0f, 0.0f, 0.04f};
    A.poles[1] =
        (bm_em_ade_pole){BM_EM_POLE_LORENTZ, 0.0f, 0.6f, 0.28f, 0.05f};
    A.x0 = 0u; A.x1 = nx; A.y0 = 0u; A.y1 = ny;
    A.z0 = z_slab0; A.z1 = z_slab1;

    float *ev = (float *)calloc(3u * vol, 4u);
    float *hv = (float *)calloc(3u * vol, 4u);
    float *es = (float *)calloc(3u * vol, 4u);
    float *hs = (float *)calloc(3u * vol, 4u);
    float *st_a = (float *)calloc(bm_em_ade_state_bytes(&A) / 4u, 4u);

    bm_em_dft_desc dr_desc = {nx, ny, nz, BM_EM_AXIS_Z, z_r, 0u, 0u, 1u, 1u, F,
                              0u, 1u, dt, 0.5f, 0u};
    bm_em_dft_desc dt_desc = dr_desc;
    dt_desc.slice_idx = z_t;
    size_t df = bm_em_dft_bytes(&dr_desc) / 4u;
    float *inc_r_re = (float *)calloc(df, 4u), *inc_r_im = (float *)calloc(df, 4u);
    float *inc_t_re = (float *)calloc(df, 4u), *inc_t_im = (float *)calloc(df, 4u);
    float *tot_r_re = (float *)calloc(df, 4u), *tot_r_im = (float *)calloc(df, 4u);
    float *tot_t_re = (float *)calloc(df, 4u), *tot_t_im = (float *)calloc(df, 4u);

    for (uint32_t t = 0u; t < n_steps; t++) {
        double tau = ((double)t - 45.0) / 10.0;
        float pulse = (float)exp(-tau * tau) * sinf(2.0f * (float)EM_TEST_PI *
                                                    0.032f * (float)t * dt);
        for (size_t p = 0u; p < pl; p++) {
            ev[(size_t)z_src * pl + p] += pulse;
            es[(size_t)z_src * pl + p] += pulse;
        }
        CHECK(bm_cpu_em_fdtd_step_f32(&A.fdtd, ev, hv, NULL, NULL, NULL,
                                      NULL) == BM_OK,
              "fresnel vac step");
        CHECK(bm_cpu_em_ade_step_f32(&A, es, hs, NULL, NULL, NULL, st_a, NULL,
                                     NULL) == BM_OK,
              "fresnel ade step");
        dr_desc.step_start = t;
        dt_desc.step_start = t;
        CHECK(bm_cpu_em_dft_accum_f32(&dr_desc, ev, hv, freqs, inc_r_re,
                                      inc_r_im, NULL) == BM_OK,
              "dft inc r");
        CHECK(bm_cpu_em_dft_accum_f32(&dt_desc, ev, hv, freqs, inc_t_re,
                                      inc_t_im, NULL) == BM_OK,
              "dft inc t");
        CHECK(bm_cpu_em_dft_accum_f32(&dr_desc, es, hs, freqs, tot_r_re,
                                      tot_r_im, NULL) == BM_OK,
              "dft tot r");
        CHECK(bm_cpu_em_dft_accum_f32(&dt_desc, es, hs, freqs, tot_t_re,
                                      tot_t_im, NULL) == BM_OK,
              "dft tot t");
    }

    // Compare |r(w)|^2 and |t(w)|^2 against exact analytical Fabry-Perot slab
    // Fresnel formula for slab thickness d = (z_slab1 - z_slab0) * dz.
    const double d_slab = (double)(z_slab1 - z_slab0);
    for (uint32_t f = 0u; f < F; f++) {
        // Ex is component 0, pixel 0 -> index f
        double ir_re = inc_r_re[f], ir_im = inc_r_im[f];
        double it_re = inc_t_re[f], it_im = inc_t_im[f];
        double sr_re = tot_r_re[f] - ir_re, sr_im = tot_r_im[f] - ir_im;
        double st_re = tot_t_re[f], st_im = tot_t_im[f];
        double R_fdtd =
            (sr_re * sr_re + sr_im * sr_im) / (ir_re * ir_re + ir_im * ir_im);
        double T_fdtd =
            (st_re * st_re + st_im * st_im) / (it_re * it_re + it_im * it_im);

        // Analytical complex permittivity eps_r(w) (e^{+j w t} convention)
        double w = 2.0 * EM_TEST_PI * (double)freqs[f];
        // Drude: -wp^2 / (w^2 - j*g*w) = (-wp^2 * w - j*wp^2*g) / (w*(w^2+g^2))
        double wp = (double)A.poles[0].omega_p, gd = (double)A.poles[0].gamma;
        double dd = w * w + gd * gd;
        double eps_re = (double)A.eps_inf - (wp * wp) / dd;
        double eps_im = -(wp * wp * gd) / (w * dd);
        // Lorentz: de*w0^2 / ((w0^2 - w^2) + j*g*w)
        double de = (double)A.poles[1].delta_eps,
               w0 = (double)A.poles[1].omega_0, gl = (double)A.poles[1].gamma;
        double a_l = w0 * w0 - w * w, b_l = gl * w;
        double dl = a_l * a_l + b_l * b_l;
        eps_re += (de * w0 * w0 * a_l) / dl;
        eps_im -= (de * w0 * w0 * b_l) / dl;

        // Complex refractive index n = n_r - j*n_i (n_r > 0, n_i >= 0)
        double mag = hypot(eps_re, eps_im);
        double nr = sqrt(0.5 * (mag + eps_re));
        double ni = sqrt(0.5 * (mag - eps_re)); // Im(n) = -ni <= 0
        // Single-interface r12 = (1 - n) / (1 + n)
        double num_r = 1.0 - nr, num_i = ni;
        double den_r = 1.0 + nr, den_i = -ni;
        double den2 = den_r * den_r + den_i * den_i;
        double r12_r = (num_r * den_r + num_i * den_i) / den2;
        double r12_i = (num_i * den_r - num_r * den_i) / den2;
        // Phase factor P = exp(-j * k * d) = exp(-w*ni*d) * exp(-j*w*nr*d)
        double att = exp(-w * ni * d_slab);
        double pr = att * cos(w * nr * d_slab);
        double pi_v = -att * sin(w * nr * d_slab);
        // P^2
        double p2r = pr * pr - pi_v * pi_v;
        double p2i = 2.0 * pr * pi_v;
        // r12^2
        double r2r = r12_r * r12_r - r12_i * r12_i;
        double r2i = 2.0 * r12_r * r12_i;
        // Slab denom D = 1 - r12^2 * P^2
        double dr = 1.0 - (r2r * p2r - r2i * p2i);
        double di = -(r2r * p2i + r2i * p2r);
        double d2 = dr * dr + di * di;
        // r_slab = r12 * (1 - P^2) / D
        double om_r = 1.0 - p2r, om_i = -p2i;
        double rn_r = r12_r * om_r - r12_i * om_i;
        double rn_i = r12_r * om_i + r12_i * om_r;
        double R_ex = (rn_r * rn_r + rn_i * rn_i) / d2;
        // t_slab = (1 - r12^2) * P / D
        double t1_r = 1.0 - r2r, t1_i = -r2i;
        double tn_r = t1_r * pr - t1_i * pi_v;
        double tn_i = t1_r * pi_v + t1_i * pr;
        double T_ex = (tn_r * tn_r + tn_i * tn_i) / d2;

        CHECK(R_fdtd + T_fdtd < 1.005,
              "Fresnel passivity f=%.3f R=%.4f T=%.4f", freqs[f], R_fdtd,
              T_fdtd);
        CHECK(fabs(R_fdtd - R_ex) < 0.025 && fabs(T_fdtd - T_ex) < 0.025,
              "Fresnel slab f=%.3f R=%.4f(ex %.4f) T=%.4f(ex %.4f)", freqs[f],
              R_fdtd, R_ex, T_fdtd, T_ex);
    }

    free(ev); free(hv); free(es); free(hs); free(st_a);
    free(inc_r_re); free(inc_r_im); free(inc_t_re); free(inc_t_im);
    free(tot_r_re); free(tot_r_im); free(tot_t_re); free(tot_t_im);
}

static void test_physics_parseval_poynting_huygens(void)
{
    // 1. Exact discrete Parseval energy conservation for running DFT
    const uint32_t T = 16u;
    const float dt = 0.5f;
    float freqs[16];
    for (uint32_t k = 0u; k < T; k++) {
        freqs[k] = (float)k / ((float)T * dt);
    }
    uint64_t rng = 0x55AA121ull;
    const uint32_t W = 6u, H = 5u;
    const size_t mon = (size_t)W * H;
    float *e = (float *)malloc(3u * mon * T * 4u);
    float *h = (float *)malloc(3u * mon * T * 4u);
    double time_energy = 0.0;
    for (size_t i = 0u; i < 3u * mon * T; i++) {
        e[i] = rand_f32(&rng, -1.0f, 1.0f);
        h[i] = rand_f32(&rng, -1.0f, 1.0f);
        time_energy += ((double)e[i] * e[i] + (double)h[i] * h[i]) * dt;
    }
    bm_em_dft_desc dft = {W, H, T, BM_EM_AXIS_Z, 0u, 0u, 0u, W, H, T,
                          0u, T, dt, 0.0f, 1u};
    size_t df = bm_em_dft_bytes(&dft) / 4u;
    float *dre = (float *)calloc(df, 4u), *dim = (float *)calloc(df, 4u);
    CHECK(bm_cpu_em_dft_accum_f32(&dft, e, h, freqs, dre, dim, NULL) == BM_OK,
          "parseval dft ok");
    double freq_energy = 0.0;
    for (size_t i = 0u; i < df; i++) {
        freq_energy += ((double)dre[i] * dre[i] + (double)dim[i] * dim[i]);
    }
    freq_energy /= ((double)T * dt);
    CHECK(fabs(time_energy - freq_energy) / time_energy < 1e-5,
          "Parseval energy time=%.6f freq=%.6f", time_energy, freq_energy);
    free(e); free(h); free(dre); free(dim);

    // 2. Closed 6-face Huygens box Poynting energy conservation in 3D FDTD:
    //    (a) source-free box has net flux == 0 (Gauss divergence theorem)
    //    (b) two concentric boxes around a pulsed dipole radiate equal power
    const uint32_t N = 40u, L = 10u;
    const size_t vol = (size_t)N * N * N;
    bm_em_cpml_desc C;
    memset(&C, 0, sizeof C);
    C.fdtd = (bm_em_fdtd_desc){N, N, N, 1u, 1.0f, 1.0f, 1.0f, dt, BM_EM_BC_CPML,
                               BM_EM_MAT_UNIFORM, BM_EM_MAT_UNIFORM,
                               BM_EM_SRC_SOFT, 1.0f, dt, 1.0f, dt};
    C.pml_x = L; C.pml_y = L; C.pml_z = L;
    C.poly_m = 3.0f; C.poly_ma = 1.0f; C.kappa_max = 1.0f;
    C.sigma_max_x = C.sigma_max_y = C.sigma_max_z = 3.2f;
    C.alpha_max = 0.05f; C.eps0 = 1.0f;

    float *ef = (float *)calloc(3u * vol, 4u);
    float *hf = (float *)calloc(3u * vol, 4u);
    float *psi = (float *)calloc(bm_em_cpml_psi_bytes(&C) / 4u, 4u);
    float *cf = (float *)malloc(bm_em_cpml_coeffs_bytes(&C));
    CHECK(bm_em_cpml_init_coeffs_f32(&C, cf) == BM_OK, "huygens cpml coeffs");

    const uint32_t Fh = 3u;
    float f_h[3] = {0.03f, 0.05f, 0.07f};
    // Box 0: inner [15, 25]^3 enclosing source at (20, 20, 20)
    // Box 1: outer [13, 27]^3 enclosing source at (20, 20, 20)
    // Spatially collocate H on each face by averaging adjacent half-cell planes.
    const uint32_t b_lo[2] = {15u, 13u};
    const uint32_t b_hi[2] = {25u, 27u};
    float *box_re[2][6], *box_im[2][6], *box_re_m[2][6], *box_im_m[2][6];
    bm_em_dft_desc b_desc[2][6], b_desc_m[2][6];
    for (int b = 0; b < 2; b++) {
        uint32_t lo = b_lo[b], hi = b_hi[b], sz1 = (hi - lo) + 1u;
        for (int face = 0; face < 6; face++) {
            bm_em_axis ax = (bm_em_axis)(face / 2);
            uint32_t sl = (face & 1) ? hi : lo;
            b_desc[b][face] = (bm_em_dft_desc){N, N, N, ax, sl, lo, lo, sz1,
                                               sz1, Fh, 0u, 1u, dt, -0.5f, 0u};
            b_desc_m[b][face] = b_desc[b][face];
            b_desc_m[b][face].slice_idx = sl - 1u;
            size_t cnt = bm_em_dft_bytes(&b_desc[b][face]) / 4u;
            box_re[b][face] = (float *)calloc(cnt, 4u);
            box_im[b][face] = (float *)calloc(cnt, 4u);
            box_re_m[b][face] = (float *)calloc(cnt, 4u);
            box_im_m[b][face] = (float *)calloc(cnt, 4u);
        }
    }
    const size_t src_idx = 2u * vol + ((size_t)20u * N + 20u) * N + 20u;
    for (uint32_t t = 0u; t < 200u; t++) {
        double tau = ((double)t - 25.0) / 6.0;
        ef[src_idx] += (float)(-2.0 * tau * exp(-tau * tau));
        CHECK(bm_cpu_em_cpml_step_f32(&C, ef, hf, NULL, NULL, NULL, psi, cf,
                                      NULL) == BM_OK,
              "huygens step");
        for (int b = 0; b < 2; b++) {
            for (int face = 0; face < 6; face++) {
                b_desc[b][face].step_start = t;
                b_desc_m[b][face].step_start = t;
                CHECK(bm_cpu_em_dft_accum_f32(&b_desc[b][face], ef, hf, f_h,
                                              box_re[b][face], box_im[b][face],
                                              NULL) == BM_OK,
                      "huygens dft");
                CHECK(bm_cpu_em_dft_accum_f32(&b_desc_m[b][face], ef, hf, f_h,
                                              box_re_m[b][face],
                                              box_im_m[b][face], NULL) == BM_OK,
                      "huygens dft m");
            }
        }
    }
    double P_rad[2][3] = {{0}};
    for (int b = 0; b < 2; b++) {
        uint32_t sz = b_hi[b] - b_lo[b], sz1 = sz + 1u;
        size_t m1 = (size_t)sz1 * sz1, cs1 = m1 * Fh;
        size_t m0 = (size_t)sz * sz, cs0 = m0 * Fh;
        for (int face = 0; face < 6; face++) {
            bm_em_axis ax = (bm_em_axis)(face / 2);
            // Collocate all 6 components to exact face-cell centers (u+0.5, v+0.5, sl)
            float *cre = (float *)calloc(6u * cs0, 4u);
            float *cim = (float *)calloc(6u * cs0, 4u);
            // Tangential component indices:
            // ax=X(0): u=y, v=z -> Ey at (x, u+0.5, v), Ez at (x, u, v+0.5)
            //                      Hy at (x+0.5, u, v+0.5), Hz at (x+0.5, u+0.5, v)
            // ax=Y(1): u=x, v=z -> Ex at (u+0.5, y, v), Ez at (u, y, v+0.5)
            //                      Hx at (u, y+0.5, v+0.5), Hz at (u+0.5, y+0.5, v)
            // ax=Z(2): u=x, v=y -> Ex at (u+0.5, v, z), Ey at (u, v+0.5, z)
            //                      Hx at (u, v+0.5, z+0.5), Hy at (u+0.5, v, z+0.5)
            const uint32_t cu = (ax == BM_EM_AXIS_X) ? 1u : 0u; // staggered along u
            const uint32_t cv = (ax == BM_EM_AXIS_Z) ? 1u : 2u; // staggered along v
            for (uint32_t f = 0u; f < Fh; f++) {
                for (uint32_t v = 0u; v < sz; v++) {
                    for (uint32_t u = 0u; u < sz; u++) {
                        size_t o0 = (size_t)f * m0 + (size_t)v * sz + u;
                        size_t p00 = (size_t)f * m1 + (size_t)v * sz1 + u;
                        size_t p10 = p00 + 1u;
                        size_t p01 = p00 + sz1;
                        // E_cu needs v-average; E_cv needs u-average
                        cre[cu * cs0 + o0] =
                            0.5f * (box_re[b][face][cu * cs1 + p00] +
                                    box_re[b][face][cu * cs1 + p01]);
                        cim[cu * cs0 + o0] =
                            0.5f * (box_im[b][face][cu * cs1 + p00] +
                                    box_im[b][face][cu * cs1 + p01]);
                        cre[cv * cs0 + o0] =
                            0.5f * (box_re[b][face][cv * cs1 + p00] +
                                    box_re[b][face][cv * cs1 + p10]);
                        cim[cv * cs0 + o0] =
                            0.5f * (box_im[b][face][cv * cs1 + p00] +
                                    box_im[b][face][cv * cs1 + p10]);
                        // H_cu needs u-average & normal-average; H_cv needs v-average & normal-average
                        uint32_t hcu = cu + 3u, hcv = cv + 3u;
                        cre[hcu * cs0 + o0] =
                            0.25f * (box_re[b][face][hcu * cs1 + p00] +
                                     box_re[b][face][hcu * cs1 + p10] +
                                     box_re_m[b][face][hcu * cs1 + p00] +
                                     box_re_m[b][face][hcu * cs1 + p10]);
                        cim[hcu * cs0 + o0] =
                            0.25f * (box_im[b][face][hcu * cs1 + p00] +
                                     box_im[b][face][hcu * cs1 + p10] +
                                     box_im_m[b][face][hcu * cs1 + p00] +
                                     box_im_m[b][face][hcu * cs1 + p10]);
                        cre[hcv * cs0 + o0] =
                            0.25f * (box_re[b][face][hcv * cs1 + p00] +
                                     box_re[b][face][hcv * cs1 + p01] +
                                     box_re_m[b][face][hcv * cs1 + p00] +
                                     box_re_m[b][face][hcv * cs1 + p01]);
                        cim[hcv * cs0 + o0] =
                            0.25f * (box_im[b][face][hcv * cs1 + p00] +
                                     box_im[b][face][hcv * cs1 + p01] +
                                     box_im_m[b][face][hcv * cs1 + p00] +
                                     box_im_m[b][face][hcv * cs1 + p01]);
                    }
                }
            }
            bm_em_poynting_desc pd = {sz, sz, Fh, ax, (face & 1) ? 1.0f : -1.0f,
                                      1.0f};
            float *sv = (float *)malloc(bm_em_poynting_vec_bytes(&pd));
            float fl[3] = {0};
            CHECK(bm_cpu_em_poynting_f32(&pd, cre, cim, sv, fl, NULL) == BM_OK,
                  "huygens poynting");
            for (uint32_t f = 0u; f < Fh; f++) {
                P_rad[b][f] += (double)fl[f];
            }
            free(cre);
            free(cim);
            free(sv);
            free(box_re[b][face]);
            free(box_im[b][face]);
            free(box_re_m[b][face]);
            free(box_im_m[b][face]);
        }
    }
    for (uint32_t f = 0u; f < Fh; f++) {
        double rel = fabs(P_rad[0][f] - P_rad[1][f]) /
                     fmax(fabs(P_rad[0][f]), fabs(P_rad[1][f]));
        CHECK(P_rad[0][f] > 0.0 && P_rad[1][f] > 0.0 && rel < 0.01,
              "Huygens Poynting conservation f=%.3f P0=%.5e P1=%.5e rel=%.4f",
              f_h[f], P_rad[0][f], P_rad[1][f], rel);
    }
    free(ef); free(hf); free(psi); free(cf);
}

typedef struct cpu_tsan_arg {
    uint32_t tid;
    int err;
} cpu_tsan_arg;

static void *cpu_tsan_worker(void *v)
{
    cpu_tsan_arg *A = (cpu_tsan_arg *)v;
    uint64_t rng = 0x7001ull + A->tid * 997ull;
    const uint32_t nx = 10u, ny = 9u, nz = 8u;
    const size_t n = (size_t)nx * ny * nz;
    float *e = (float *)malloc(3u * n * 4u);
    float *h = (float *)malloc(3u * n * 4u);
    for (size_t i = 0u; i < 3u * n; i++) {
        e[i] = rand_f32(&rng, -1.0f, 1.0f);
        h[i] = rand_f32(&rng, -1.0f, 1.0f);
    }
    bm_em_fdtd_desc fd = {nx, ny, nz, 2u, 1.0f, 1.0f, 1.0f, 0.4f,
                          BM_EM_BC_PERIODIC, BM_EM_MAT_UNIFORM,
                          BM_EM_MAT_UNIFORM, BM_EM_SRC_SOFT, 1.0f, 0.4f, 1.0f,
                          0.4f};
    bm_em_params p = {2u, 0u};
    bm_em_dft_desc dft = {nx, ny, nz, BM_EM_AXIS_Z, 0u, 0u, 0u, nx, ny, 4u,
                          0u, 2u, 0.4f, 0.5f, 1u};
    float freqs[4] = {0.05f, 0.1f, 0.15f, 0.2f};
    size_t df = bm_em_dft_bytes(&dft) / 4u;
    float *dre = (float *)calloc(df, 4u), *dim = (float *)calloc(df, 4u);
    bm_em_poynting_desc pd = {nx, ny, 4u, BM_EM_AXIS_Z, 1.0f, 1.0f};
    float *sv = (float *)malloc(bm_em_poynting_vec_bytes(&pd));
    float fl[4] = {0};

    for (int r = 0; r < 6; r++) {
        if (bm_cpu_em_fdtd_step_f32(&fd, e, h, NULL, NULL, NULL, &p) != BM_OK ||
            bm_cpu_em_dft_accum_f32(&dft, e, h, freqs, dre, dim, &p) != BM_OK ||
            bm_cpu_em_poynting_f32(&pd, dre, dim, sv, fl, &p) != BM_OK) {
            A->err = 1;
            break;
        }
    }
    free(e); free(h); free(dre); free(dim); free(sv);
    return NULL;
}

static void test_cpu_tsan_stress(void)
{
    pthread_t th[4];
    cpu_tsan_arg args[4];
    for (uint32_t i = 0u; i < 4u; i++) {
        args[i].tid = i;
        args[i].err = 0;
        CHECK(pthread_create(&th[i], NULL, cpu_tsan_worker, &args[i]) == 0,
              "create cpu stress thread");
    }
    for (uint32_t i = 0u; i < 4u; i++) {
        pthread_join(th[i], NULL);
        CHECK(args[i].err == 0, "cpu stress thread %u ok", i);
    }
}

// ---------------------------------------------------------------------------
// Hardware (Metal GPU, HETERO, Private-Buffer, _encode Canary, TSan) Tests
// ---------------------------------------------------------------------------

static id<MTLBuffer> mk_shared(id<MTLDevice> dev, size_t bytes)
{
    return [dev newBufferWithLength:(bytes > 0u ? bytes : 64u)
                            options:MTLResourceStorageModeShared];
}

static id<MTLBuffer> mk_priv(id<MTLDevice> dev, size_t bytes)
{
    return [dev newBufferWithLength:(bytes > 0u ? bytes : 64u)
                            options:MTLResourceStorageModePrivate];
}

static void blit_buf(id<MTLCommandQueue> q, id<MTLBuffer> src,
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

static void fill_canary_buf(id<MTLBuffer> buf, size_t off, size_t doc_bytes,
                            const void *init_data)
{
    uint8_t *p = (uint8_t *)buf.contents;
    memset(p, 0xA5, buf.length);
    if (init_data != NULL) {
        memcpy(p + off, init_data, doc_bytes);
    } else {
        memset(p + off, 0, doc_bytes);
    }
}

static int check_canary_buf(id<MTLBuffer> buf, size_t off, size_t doc_bytes)
{
    const uint8_t *p = (const uint8_t *)buf.contents;
    for (size_t i = 0u; i < off; i++) {
        if (p[i] != 0xA5u) {
            return 0;
        }
    }
    for (size_t i = off + doc_bytes; i < buf.length; i++) {
        if (p[i] != 0xA5u) {
            return 0;
        }
    }
    return 1;
}

static void test_hw_gpu_parity(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    bm_gpu_em *eng = NULL;
    char msg[256] = {0};
    CHECK(bm_gpu_em_create((__bridge void *)dev, (__bridge void *)q, BM_EM_GPU,
                           &eng, msg, sizeof msg) == BM_OK,
          "create GPU em: %s", msg);
    if (eng == NULL) {
        return;
    }

    uint64_t rng = 0x121AA01ull;

    // 1. Yee FDTD GPU parity across PEC/PERIODIC, UNIFORM/ISO/ANISO, SOFT/HARD
    {
        const uint32_t nx = 19u, ny = 17u, nz = 13u;
        const size_t n = (size_t)nx * ny * nz;
        const size_t fb = bm_em_field_bytes(nx, ny, nz);
        for (int bc = 0; bc < 2; bc++) {
            for (int mm = 0; mm < 3; mm++) {
                bm_em_fdtd_desc D = {nx, ny, nz, 5u, 0.95f, 1.05f, 1.0f, 0.35f,
                                     (bm_em_bc)bc, (bm_em_mat_mode)mm,
                                     (bm_em_mat_mode)((mm + 1) % 3),
                                     (bm_em_src_mode)(bc & 1), 0.98f, 0.35f,
                                     0.99f, 0.34f};
                size_t meb = bm_em_mat_bytes(nx, ny, nz, D.e_mat_mode);
                size_t mhb = bm_em_mat_bytes(nx, ny, nz, D.h_mat_mode);
                id<MTLBuffer> eb = mk_shared(dev, fb);
                id<MTLBuffer> hb = mk_shared(dev, fb);
                id<MTLBuffer> jb = mk_shared(dev, fb);
                id<MTLBuffer> meb_b = meb ? mk_shared(dev, meb) : nil;
                id<MTLBuffer> mhb_b = mhb ? mk_shared(dev, mhb) : nil;
                double *er = (double *)malloc(3u * n * sizeof(double));
                double *hr = (double *)malloc(3u * n * sizeof(double));
                float *ep = (float *)eb.contents, *hp = (float *)hb.contents;
                float *jp = (float *)jb.contents;
                memset(jp, 0, fb);
                for (size_t i = 0u; i < 3u * n; i++) {
                    ep[i] = rand_f32(&rng, -1.0f, 1.0f);
                    hp[i] = rand_f32(&rng, -1.0f, 1.0f);
                    er[i] = ep[i];
                    hr[i] = hp[i];
                }
                jp[n / 2u] = 0.25f;
                if (meb_b) {
                    float *p = (float *)meb_b.contents;
                    for (size_t i = 0u; i < meb / 4u; i++) {
                        p[i] = (i < meb / 8u) ? rand_f32(&rng, 0.9f, 1.0f)
                                              : rand_f32(&rng, 0.1f, 0.35f);
                    }
                }
                if (mhb_b) {
                    float *p = (float *)mhb_b.contents;
                    for (size_t i = 0u; i < mhb / 4u; i++) {
                        p[i] = (i < mhb / 8u) ? rand_f32(&rng, 0.9f, 1.0f)
                                              : rand_f32(&rng, 0.1f, 0.35f);
                    }
                }
                bm_em_info info = {0};
                CHECK(bm_gpu_em_fdtd_step_f32(
                          eng, &D, (__bridge void *)eb, (__bridge void *)hb,
                          (__bridge void *)meb_b, (__bridge void *)mhb_b,
                          (__bridge void *)jb, NULL, &info) == BM_OK,
                      "gpu fdtd bc=%d mm=%d", bc, mm);
                CHECK(info.gpu_ns > 0.0, "gpu fdtd info.gpu_ns > 0");
                ref_fdtd_step(&D, er, hr,
                              meb_b ? (const float *)meb_b.contents : NULL,
                              mhb_b ? (const float *)mhb_b.contents : NULL, jp);
                err_stats se = compare_f32_f64(ep, er, 3u * n);
                err_stats sh = compare_f32_f64(hp, hr, 3u * n);
                CHECK(!se.nonfinite && se.rel_l2 < 1e-5 &&
                          se.max_abs < 1e-5 + 1e-5 * se.max_ref,
                      "gpu fdtd E bc=%d mm=%d rl=%.3e", bc, mm, se.rel_l2);
                CHECK(!sh.nonfinite && sh.rel_l2 < 1e-5 &&
                          sh.max_abs < 1e-5 + 1e-5 * sh.max_ref,
                      "gpu fdtd H bc=%d mm=%d rl=%.3e", bc, mm, sh.rel_l2);
                free(er); free(hr);
            }
        }
    }

    // 2. CPML GPU parity
    {
        const uint32_t nx = 21u, ny = 19u, nz = 17u;
        const size_t n = (size_t)nx * ny * nz;
        const size_t fb = bm_em_field_bytes(nx, ny, nz);
        bm_em_cpml_desc C;
        memset(&C, 0, sizeof C);
        C.fdtd = (bm_em_fdtd_desc){nx, ny, nz, 4u, 1.0f, 1.0f, 1.0f, 0.45f,
                                   BM_EM_BC_CPML, BM_EM_MAT_UNIFORM,
                                   BM_EM_MAT_UNIFORM, BM_EM_SRC_SOFT, 1.0f,
                                   0.45f, 1.0f, 0.45f};
        C.pml_x = 4u; C.pml_y = 4u; C.pml_z = 4u;
        C.poly_m = 3.0f; C.poly_ma = 1.0f; C.kappa_max = 2.0f;
        C.sigma_max_x = C.sigma_max_y = C.sigma_max_z = 3.0f;
        C.alpha_max = 0.05f; C.eps0 = 1.0f;
        size_t psib = bm_em_cpml_psi_bytes(&C);
        size_t cfb = bm_em_cpml_coeffs_bytes(&C);
        id<MTLBuffer> eb = mk_shared(dev, fb);
        id<MTLBuffer> hb = mk_shared(dev, fb);
        id<MTLBuffer> psib_b = mk_shared(dev, psib);
        id<MTLBuffer> cfb_b = mk_shared(dev, cfb);
        memset(psib_b.contents, 0, psib);
        CHECK(bm_em_cpml_init_coeffs_f32(&C, (float *)cfb_b.contents) == BM_OK,
              "gpu cpml coeffs");
        double *er = (double *)malloc(3u * n * sizeof(double));
        double *hr = (double *)malloc(3u * n * sizeof(double));
        double *psir = (double *)calloc(psib / 4u, sizeof(double));
        float *ep = (float *)eb.contents, *hp = (float *)hb.contents;
        for (size_t i = 0u; i < 3u * n; i++) {
            ep[i] = rand_f32(&rng, -1.0f, 1.0f);
            hp[i] = rand_f32(&rng, -1.0f, 1.0f);
            er[i] = ep[i];
            hr[i] = hp[i];
        }
        CHECK(bm_gpu_em_cpml_step_f32(eng, &C, (__bridge void *)eb,
                                      (__bridge void *)hb, NULL, NULL, NULL,
                                      (__bridge void *)psib_b,
                                      (__bridge void *)cfb_b, NULL, NULL) ==
                  BM_OK,
              "gpu cpml step");
        ref_cpml_step(&C, er, hr, NULL, NULL, NULL, psir,
                      (const float *)cfb_b.contents);
        err_stats se = compare_f32_f64(ep, er, 3u * n);
        err_stats sp =
            compare_f32_f64((const float *)psib_b.contents, psir, psib / 4u);
        CHECK(!se.nonfinite && se.rel_l2 < 1e-5 &&
                  se.max_abs < 1e-5 + 1e-5 * se.max_ref,
              "gpu cpml E rl=%.3e", se.rel_l2);
        CHECK(!sp.nonfinite && sp.rel_l2 < 1e-5 &&
                  sp.max_abs < 1e-5 + 1e-5 * sp.max_ref,
              "gpu cpml psi rl=%.3e", sp.rel_l2);
        free(er); free(hr); free(psir);
    }

    // 3. ADE GPU parity (Drude + Lorentz + mask)
    {
        const uint32_t nx = 17u, ny = 15u, nz = 13u;
        const size_t n = (size_t)nx * ny * nz;
        const size_t fb = bm_em_field_bytes(nx, ny, nz);
        bm_em_ade_desc A;
        memset(&A, 0, sizeof A);
        A.fdtd = (bm_em_fdtd_desc){nx, ny, nz, 4u, 1.0f, 1.0f, 1.0f, 0.45f,
                                   BM_EM_BC_PEC, BM_EM_MAT_UNIFORM,
                                   BM_EM_MAT_UNIFORM, BM_EM_SRC_SOFT, 1.0f,
                                   0.45f, 1.0f, 0.45f};
        A.eps0 = 1.0f; A.eps_inf = 1.5f; A.sigma_e = 0.01f;
        A.n_poles = 2u;
        A.poles[0] = (bm_em_ade_pole){BM_EM_POLE_DRUDE, 0.3f, 0.0f, 0.0f, 0.05f};
        A.poles[1] =
            (bm_em_ade_pole){BM_EM_POLE_LORENTZ, 0.0f, 0.6f, 0.35f, 0.06f};
        A.x0 = 2u; A.x1 = 15u; A.y0 = 2u; A.y1 = 13u; A.z0 = 1u; A.z1 = 11u;
        size_t stb = bm_em_ade_state_bytes(&A);
        size_t mkb =
            (size_t)(A.x1 - A.x0) * (A.y1 - A.y0) * (A.z1 - A.z0);
        id<MTLBuffer> eb = mk_shared(dev, fb);
        id<MTLBuffer> hb = mk_shared(dev, fb);
        id<MTLBuffer> stb_b = mk_shared(dev, stb);
        id<MTLBuffer> mkb_b = mk_shared(dev, mkb);
        memset(stb_b.contents, 0, stb);
        uint8_t *mp = (uint8_t *)mkb_b.contents;
        for (size_t i = 0u; i < mkb; i++) {
            mp[i] = (uint8_t)((splitmix64(&rng) & 3u) != 0u);
        }
        double *er = (double *)malloc(3u * n * sizeof(double));
        double *hr = (double *)malloc(3u * n * sizeof(double));
        double *str = (double *)calloc(stb / 4u, sizeof(double));
        float *ep = (float *)eb.contents, *hp = (float *)hb.contents;
        for (size_t i = 0u; i < 3u * n; i++) {
            ep[i] = rand_f32(&rng, -1.0f, 1.0f);
            hp[i] = rand_f32(&rng, -1.0f, 1.0f);
            er[i] = ep[i];
            hr[i] = hp[i];
        }
        CHECK(bm_gpu_em_ade_step_f32(eng, &A, (__bridge void *)eb,
                                     (__bridge void *)hb, NULL, NULL, NULL,
                                     (__bridge void *)stb_b,
                                     (__bridge void *)mkb_b, NULL, NULL) ==
                  BM_OK,
              "gpu ade step");
        ref_ade_step(&A, er, hr, NULL, NULL, NULL, str, mp);
        err_stats se = compare_f32_f64(ep, er, 3u * n);
        err_stats ss =
            compare_f32_f64((const float *)stb_b.contents, str, stb / 4u);
        CHECK(!se.nonfinite && se.rel_l2 < 1e-5 &&
                  se.max_abs < 1e-5 + 1e-5 * se.max_ref,
              "gpu ade E rl=%.3e", se.rel_l2);
        CHECK(!ss.nonfinite && ss.rel_l2 < 1e-5 &&
                  ss.max_abs < 1e-5 + 1e-5 * ss.max_ref,
              "gpu ade state rl=%.3e", ss.rel_l2);
        free(er); free(hr); free(str);
    }

    // 4. DFT & Poynting GPU parity across all 3 axes (Z with 16 steps & F=19)
    for (int ax = 0; ax < 3; ax++) {
        uint32_t nx = 19u, ny = 17u, nz = 16u;
        size_t n = (size_t)nx * ny * nz;
        size_t fb = bm_em_field_bytes(nx, ny, nz);
        uint32_t W = (ax == 0) ? 13u : 15u;
        uint32_t H = (ax == 2) ? 13u : 11u;
        uint32_t F = 19u;
        uint32_t steps = (ax == 2) ? 8u : 1u;
        bm_em_dft_desc dft = {nx, ny, nz, (bm_em_axis)ax, 2u, 1u, 1u, W, H, F,
                              1200u, steps, 0.45f, 0.5f, 0u};
        size_t db = bm_em_dft_bytes(&dft);
        id<MTLBuffer> eb = mk_shared(dev, fb);
        id<MTLBuffer> hb = mk_shared(dev, fb);
        id<MTLBuffer> frb = mk_shared(dev, F * 4u);
        id<MTLBuffer> dreb = mk_shared(dev, db);
        id<MTLBuffer> dimb = mk_shared(dev, db);
        float *ep = (float *)eb.contents, *hp = (float *)hb.contents;
        float *frp = (float *)frb.contents;
        float *rep = (float *)dreb.contents, *imp = (float *)dimb.contents;
        double *rer = (double *)malloc((db / 4u) * sizeof(double));
        double *imr = (double *)malloc((db / 4u) * sizeof(double));
        for (size_t i = 0u; i < 3u * n; i++) {
            ep[i] = rand_f32(&rng, -1.0f, 1.0f);
            hp[i] = rand_f32(&rng, -1.0f, 1.0f);
        }
        for (uint32_t f = 0u; f < F; f++) {
            frp[f] = 0.01f + 0.017f * (float)f;
        }
        for (size_t i = 0u; i < db / 4u; i++) {
            rep[i] = rand_f32(&rng, -0.5f, 0.5f);
            imp[i] = rand_f32(&rng, -0.5f, 0.5f);
            rer[i] = rep[i];
            imr[i] = imp[i];
        }
        CHECK(bm_gpu_em_dft_accum_f32(eng, &dft, (__bridge void *)eb,
                                      (__bridge void *)hb, (__bridge void *)frb,
                                      (__bridge void *)dreb,
                                      (__bridge void *)dimb, NULL, NULL) ==
                  BM_OK,
              "gpu dft ax=%d", ax);
        ref_dft_accum(&dft, ep, hp, frp, rer, imr);
        err_stats sr = compare_f32_f64(rep, rer, db / 4u);
        err_stats si = compare_f32_f64(imp, imr, db / 4u);
        CHECK(!sr.nonfinite && sr.rel_l2 < 1e-5 &&
                  sr.max_abs < 1e-5 + 1e-5 * sr.max_ref,
              "gpu dft Re ax=%d rl=%.3e", ax, sr.rel_l2);
        CHECK(!si.nonfinite && si.rel_l2 < 1e-5 &&
                  si.max_abs < 1e-5 + 1e-5 * si.max_ref,
              "gpu dft Im ax=%d rl=%.3e", ax, si.rel_l2);

        bm_em_poynting_desc pd = {W, H, F, (bm_em_axis)ax,
                                  (ax == 1) ? -1.0f : 1.0f, 0.5f};
        size_t sb = bm_em_poynting_vec_bytes(&pd);
        id<MTLBuffer> svb = mk_shared(dev, sb);
        id<MTLBuffer> flb = mk_shared(dev, F * 4u);
        double *svr = (double *)malloc((sb / 4u) * sizeof(double));
        double *flr = (double *)malloc(F * sizeof(double));
        CHECK(bm_gpu_em_poynting_f32(eng, &pd, (__bridge void *)dreb,
                                     (__bridge void *)dimb,
                                     (__bridge void *)svb,
                                     (__bridge void *)flb, NULL, NULL) == BM_OK,
              "gpu poynting ax=%d", ax);
        ref_poynting(&pd, rep, imp, svr, flr);
        err_stats ssv =
            compare_f32_f64((const float *)svb.contents, svr, sb / 4u);
        err_stats sfl = compare_f32_f64((const float *)flb.contents, flr, F);
        CHECK(!ssv.nonfinite && ssv.rel_l2 < 1e-5 &&
                  ssv.max_abs < 1e-5 + 1e-5 * ssv.max_ref,
              "gpu poynting S ax=%d rl=%.3e", ax, ssv.rel_l2);
        CHECK(!sfl.nonfinite && sfl.rel_l2 < 1e-5 &&
                  sfl.max_abs < 1e-5 + 1e-5 * sfl.max_ref,
              "gpu poynting flux ax=%d rl=%.3e", ax, sfl.rel_l2);
        free(rer); free(imr); free(svr); free(flr);
    }

    bm_gpu_em_free(eng);
}

static void test_hw_private_buffer_matrix(id<MTLDevice> dev,
                                          id<MTLCommandQueue> q)
{
    bm_gpu_em *e_cpu = NULL, *e_het = NULL, *e_gpu = NULL, *e_auto = NULL;
    CHECK(bm_gpu_em_create((__bridge void *)dev, (__bridge void *)q, BM_EM_CPU,
                           &e_cpu, NULL, 0u) == BM_OK,
          "priv create CPU");
    CHECK(bm_gpu_em_create((__bridge void *)dev, (__bridge void *)q,
                           BM_EM_HETERO, &e_het, NULL, 0u) == BM_OK,
          "priv create HETERO");
    CHECK(bm_gpu_em_create((__bridge void *)dev, (__bridge void *)q, BM_EM_GPU,
                           &e_gpu, NULL, 0u) == BM_OK,
          "priv create GPU");
    CHECK(bm_gpu_em_create((__bridge void *)dev, (__bridge void *)q, BM_EM_AUTO,
                           &e_auto, NULL, 0u) == BM_OK,
          "priv create AUTO");
    if (!e_cpu || !e_het || !e_gpu || !e_auto) {
        goto done;
    }

    // 1. FDTD: reject every active slot on CPU/HETERO; pass all-private on
    //    GPU/AUTO including minimal 1x1x1 grid!
    {
        bm_em_fdtd_desc D = {4u, 4u, 4u, 2u, 1.0f, 1.0f, 1.0f, 0.4f,
                             BM_EM_BC_PERIODIC, BM_EM_MAT_ISOTROPIC,
                             BM_EM_MAT_ISOTROPIC, BM_EM_SRC_SOFT, 1.0f, 0.4f,
                             1.0f, 0.4f};
        size_t fb = bm_em_field_bytes(4u, 4u, 4u);
        size_t mb = bm_em_mat_bytes(4u, 4u, 4u, BM_EM_MAT_ISOTROPIC);
        id<MTLBuffer> sh[5] = {mk_shared(dev, fb), mk_shared(dev, fb),
                               mk_shared(dev, mb), mk_shared(dev, mb),
                               mk_shared(dev, fb)};
        id<MTLBuffer> pr[5] = {mk_priv(dev, fb), mk_priv(dev, fb),
                               mk_priv(dev, mb), mk_priv(dev, mb),
                               mk_priv(dev, fb)};
        for (int slot = 0; slot < 5; slot++) {
            void *a[5];
            for (int k = 0; k < 5; k++) {
                a[k] = (__bridge void *)(k == slot ? pr[k] : sh[k]);
            }
            CHECK(bm_gpu_em_fdtd_step_f32(e_cpu, &D, a[0], a[1], a[2], a[3],
                                          a[4], NULL, NULL) == BM_ERR_ARG,
                  "fdtd CPU reject priv slot %d", slot);
            CHECK(bm_gpu_em_fdtd_step_f32(e_het, &D, a[0], a[1], a[2], a[3],
                                          a[4], NULL, NULL) == BM_ERR_ARG,
                  "fdtd HETERO reject priv slot %d", slot);
        }
        // Minimal 1x1x1 all-private on BOTH GPU and AUTO
        bm_em_fdtd_desc D1 = {1u, 1u, 1u, 2u, 1.0f, 1.0f, 1.0f, 0.4f,
                              BM_EM_BC_PERIODIC, BM_EM_MAT_UNIFORM,
                              BM_EM_MAT_UNIFORM, BM_EM_SRC_SOFT, 0.9f, 0.4f,
                              0.95f, 0.4f};
        size_t fb1 = bm_em_field_bytes(1u, 1u, 1u);
        id<MTLBuffer> e_in = mk_shared(dev, fb1), h_in = mk_shared(dev, fb1);
        id<MTLBuffer> e_out = mk_shared(dev, fb1), h_out = mk_shared(dev, fb1);
        id<MTLBuffer> ep = mk_priv(dev, fb1), hp = mk_priv(dev, fb1);
        float *ev = (float *)e_in.contents, *hv = (float *)h_in.contents;
        ev[0] = 0.5f; ev[1] = -0.3f; ev[2] = 0.7f;
        hv[0] = 0.2f; hv[1] = 0.4f; hv[2] = -0.1f;
        bm_gpu_em *modes[2] = {e_gpu, e_auto};
        for (int mi = 0; mi < 2; mi++) {
            blit_buf(q, e_in, ep, fb1);
            blit_buf(q, h_in, hp, fb1);
            CHECK(bm_gpu_em_fdtd_step_f32(modes[mi], &D1, (__bridge void *)ep,
                                          (__bridge void *)hp, NULL, NULL, NULL,
                                          NULL, NULL) == BM_OK,
                  "fdtd 1x1x1 all-priv mode %d", mi);
            blit_buf(q, ep, e_out, fb1);
            blit_buf(q, hp, h_out, fb1);
            double er[3] = {0.5, -0.3, 0.7}, hr[3] = {0.2, 0.4, -0.1};
            ref_fdtd_step(&D1, er, hr, NULL, NULL, NULL);
            err_stats se =
                compare_f32_f64((const float *)e_out.contents, er, 3u);
            CHECK(!se.nonfinite && se.rel_l2 < 1e-5,
                  "fdtd 1x1x1 all-priv parity mode %d", mi);
        }
    }

    // 2. CPML: reject every active slot (7 slots) on CPU/HETERO; minimal 2x1x1
    //    (pml_x=1) all-private on GPU & AUTO
    {
        bm_em_cpml_desc C;
        memset(&C, 0, sizeof C);
        C.fdtd = (bm_em_fdtd_desc){4u, 4u, 4u, 1u, 1.0f, 1.0f, 1.0f, 0.4f,
                                   BM_EM_BC_CPML, BM_EM_MAT_ISOTROPIC,
                                   BM_EM_MAT_ISOTROPIC, BM_EM_SRC_SOFT, 1.0f,
                                   0.4f, 1.0f, 0.4f};
        C.pml_x = 1u; C.pml_y = 1u; C.pml_z = 1u;
        C.poly_m = 3.0f; C.poly_ma = 1.0f; C.kappa_max = 1.0f;
        C.sigma_max_x = C.sigma_max_y = C.sigma_max_z = 2.0f;
        C.alpha_max = 0.05f; C.eps0 = 1.0f;
        size_t fb = bm_em_field_bytes(4u, 4u, 4u);
        size_t mb = bm_em_mat_bytes(4u, 4u, 4u, BM_EM_MAT_ISOTROPIC);
        size_t pb = bm_em_cpml_psi_bytes(&C);
        size_t cb = bm_em_cpml_coeffs_bytes(&C);
        id<MTLBuffer> sh[7] = {mk_shared(dev, fb), mk_shared(dev, fb),
                               mk_shared(dev, mb), mk_shared(dev, mb),
                               mk_shared(dev, fb), mk_shared(dev, pb),
                               mk_shared(dev, cb)};
        id<MTLBuffer> pr[7] = {mk_priv(dev, fb), mk_priv(dev, fb),
                               mk_priv(dev, mb), mk_priv(dev, mb),
                               mk_priv(dev, fb), mk_priv(dev, pb),
                               mk_priv(dev, cb)};
        bm_em_cpml_init_coeffs_f32(&C, (float *)sh[6].contents);
        for (int slot = 0; slot < 7; slot++) {
            void *a[7];
            for (int k = 0; k < 7; k++) {
                a[k] = (__bridge void *)(k == slot ? pr[k] : sh[k]);
            }
            CHECK(bm_gpu_em_cpml_step_f32(e_cpu, &C, a[0], a[1], a[2], a[3],
                                          a[4], a[5], a[6], NULL, NULL) ==
                      BM_ERR_ARG,
                  "cpml CPU reject priv slot %d", slot);
            CHECK(bm_gpu_em_cpml_step_f32(e_het, &C, a[0], a[1], a[2], a[3],
                                          a[4], a[5], a[6], NULL, NULL) ==
                      BM_ERR_ARG,
                  "cpml HETERO reject priv slot %d", slot);
        }
        // Minimal 2x1x1 (pml_x=1) all-private on GPU & AUTO
        bm_em_cpml_desc C1 = C;
        C1.fdtd.nx = 2u; C1.fdtd.ny = 1u; C1.fdtd.nz = 1u;
        C1.fdtd.e_mat_mode = BM_EM_MAT_UNIFORM;
        C1.fdtd.h_mat_mode = BM_EM_MAT_UNIFORM;
        C1.pml_x = 1u; C1.pml_y = 0u; C1.pml_z = 0u;
        size_t fb1 = bm_em_field_bytes(2u, 1u, 1u);
        size_t pb1 = bm_em_cpml_psi_bytes(&C1);
        size_t cb1 = bm_em_cpml_coeffs_bytes(&C1);
        id<MTLBuffer> cf_s = mk_shared(dev, cb1);
        bm_em_cpml_init_coeffs_f32(&C1, (float *)cf_s.contents);
        id<MTLBuffer> ep = mk_priv(dev, fb1), hp = mk_priv(dev, fb1);
        id<MTLBuffer> pp = mk_priv(dev, pb1), cp = mk_priv(dev, cb1);
        blit_buf(q, cf_s, cp, cb1);
        CHECK(bm_gpu_em_cpml_step_f32(e_gpu, &C1, (__bridge void *)ep,
                                      (__bridge void *)hp, NULL, NULL, NULL,
                                      (__bridge void *)pp, (__bridge void *)cp,
                                      NULL, NULL) == BM_OK,
              "cpml 2x1x1 all-priv GPU");
        CHECK(bm_gpu_em_cpml_step_f32(e_auto, &C1, (__bridge void *)ep,
                                      (__bridge void *)hp, NULL, NULL, NULL,
                                      (__bridge void *)pp, (__bridge void *)cp,
                                      NULL, NULL) == BM_OK,
              "cpml 2x1x1 all-priv AUTO");
    }

    // 3. ADE: reject every active slot (7 slots) on CPU/HETERO; minimal 1x1x1
    //    all-private on GPU & AUTO
    {
        bm_em_ade_desc A;
        memset(&A, 0, sizeof A);
        A.fdtd = (bm_em_fdtd_desc){4u, 4u, 4u, 1u, 1.0f, 1.0f, 1.0f, 0.4f,
                                   BM_EM_BC_PERIODIC, BM_EM_MAT_ISOTROPIC,
                                   BM_EM_MAT_ISOTROPIC, BM_EM_SRC_SOFT, 1.0f,
                                   0.4f, 1.0f, 0.4f};
        A.eps0 = 1.0f; A.eps_inf = 1.2f; A.n_poles = 1u;
        A.poles[0] = (bm_em_ade_pole){BM_EM_POLE_DRUDE, 0.2f, 0.0f, 0.0f, 0.05f};
        A.x0 = 0u; A.x1 = 4u; A.y0 = 0u; A.y1 = 4u; A.z0 = 0u; A.z1 = 4u;
        size_t fb = bm_em_field_bytes(4u, 4u, 4u);
        size_t mb = bm_em_mat_bytes(4u, 4u, 4u, BM_EM_MAT_ISOTROPIC);
        size_t sb = bm_em_ade_state_bytes(&A);
        size_t mkb = 64u;
        id<MTLBuffer> sh[7] = {mk_shared(dev, fb), mk_shared(dev, fb),
                               mk_shared(dev, mb), mk_shared(dev, mb),
                               mk_shared(dev, fb), mk_shared(dev, sb),
                               mk_shared(dev, mkb)};
        id<MTLBuffer> pr[7] = {mk_priv(dev, fb), mk_priv(dev, fb),
                               mk_priv(dev, mb), mk_priv(dev, mb),
                               mk_priv(dev, fb), mk_priv(dev, sb),
                               mk_priv(dev, mkb)};
        for (int slot = 0; slot < 7; slot++) {
            void *a[7];
            for (int k = 0; k < 7; k++) {
                a[k] = (__bridge void *)(k == slot ? pr[k] : sh[k]);
            }
            CHECK(bm_gpu_em_ade_step_f32(e_cpu, &A, a[0], a[1], a[2], a[3],
                                         a[4], a[5], a[6], NULL, NULL) ==
                      BM_ERR_ARG,
                  "ade CPU reject priv slot %d", slot);
            CHECK(bm_gpu_em_ade_step_f32(e_het, &A, a[0], a[1], a[2], a[3],
                                         a[4], a[5], a[6], NULL, NULL) ==
                      BM_ERR_ARG,
                  "ade HETERO reject priv slot %d", slot);
        }
        bm_em_ade_desc A1 = A;
        A1.fdtd.nx = 1u; A1.fdtd.ny = 1u; A1.fdtd.nz = 1u;
        A1.fdtd.e_mat_mode = BM_EM_MAT_UNIFORM;
        A1.fdtd.h_mat_mode = BM_EM_MAT_UNIFORM;
        A1.x1 = 1u; A1.y1 = 1u; A1.z1 = 1u;
        id<MTLBuffer> ep = mk_priv(dev, 12u), hp = mk_priv(dev, 12u);
        id<MTLBuffer> sp = mk_priv(dev, bm_em_ade_state_bytes(&A1));
        CHECK(bm_gpu_em_ade_step_f32(e_gpu, &A1, (__bridge void *)ep,
                                     (__bridge void *)hp, NULL, NULL, NULL,
                                     (__bridge void *)sp, NULL, NULL, NULL) ==
                  BM_OK,
              "ade 1x1x1 all-priv GPU");
        CHECK(bm_gpu_em_ade_step_f32(e_auto, &A1, (__bridge void *)ep,
                                     (__bridge void *)hp, NULL, NULL, NULL,
                                     (__bridge void *)sp, NULL, NULL, NULL) ==
                  BM_OK,
              "ade 1x1x1 all-priv AUTO");
    }

    // 4. DFT & Poynting: reject every active slot on CPU/HETERO; minimal 1x1x1
    //    all-private on GPU & AUTO
    {
        bm_em_dft_desc dft = {2u, 2u, 2u, BM_EM_AXIS_Z, 0u, 0u, 0u, 2u, 2u, 2u,
                              0u, 1u, 0.5f, 0.5f, 1u};
        size_t fb = bm_em_field_bytes(2u, 2u, 2u);
        size_t db = bm_em_dft_bytes(&dft);
        id<MTLBuffer> sh[5] = {mk_shared(dev, fb), mk_shared(dev, fb),
                               mk_shared(dev, 8u), mk_shared(dev, db),
                               mk_shared(dev, db)};
        id<MTLBuffer> pr[5] = {mk_priv(dev, fb), mk_priv(dev, fb),
                               mk_priv(dev, 8u), mk_priv(dev, db),
                               mk_priv(dev, db)};
        ((float *)sh[2].contents)[0] = 0.1f;
        ((float *)sh[2].contents)[1] = 0.2f;
        for (int slot = 0; slot < 5; slot++) {
            void *a[5];
            for (int k = 0; k < 5; k++) {
                a[k] = (__bridge void *)(k == slot ? pr[k] : sh[k]);
            }
            CHECK(bm_gpu_em_dft_accum_f32(e_cpu, &dft, a[0], a[1], a[2], a[3],
                                          a[4], NULL, NULL) == BM_ERR_ARG,
                  "dft CPU reject priv slot %d", slot);
            CHECK(bm_gpu_em_dft_accum_f32(e_het, &dft, a[0], a[1], a[2], a[3],
                                          a[4], NULL, NULL) == BM_ERR_ARG,
                  "dft HETERO reject priv slot %d", slot);
        }
        bm_em_dft_desc dft1 = {1u, 1u, 1u, BM_EM_AXIS_Z, 0u, 0u, 0u, 1u, 1u, 1u,
                               0u, 1u, 0.5f, 0.5f, 1u};
        CHECK(bm_gpu_em_dft_accum_f32(e_gpu, &dft1, (__bridge void *)pr[0],
                                      (__bridge void *)pr[1],
                                      (__bridge void *)pr[2],
                                      (__bridge void *)pr[3],
                                      (__bridge void *)pr[4], NULL, NULL) ==
                  BM_OK,
              "dft 1x1x1 all-priv GPU");
        CHECK(bm_gpu_em_dft_accum_f32(e_auto, &dft1, (__bridge void *)pr[0],
                                      (__bridge void *)pr[1],
                                      (__bridge void *)pr[2],
                                      (__bridge void *)pr[3],
                                      (__bridge void *)pr[4], NULL, NULL) ==
                  BM_OK,
              "dft 1x1x1 all-priv AUTO");

        // Shared-buffer non-finite freqs[0] parity across CPU, GPU, and HETERO
        ((float *)sh[2].contents)[0] = NAN;
        CHECK(bm_gpu_em_dft_accum_f32(e_cpu, &dft, (__bridge void *)sh[0],
                                      (__bridge void *)sh[1],
                                      (__bridge void *)sh[2],
                                      (__bridge void *)sh[3],
                                      (__bridge void *)sh[4], NULL, NULL) ==
                  BM_ERR_NONFINITE,
              "dft shared NaN freq rejected on CPU");
        CHECK(bm_gpu_em_dft_accum_f32(e_gpu, &dft, (__bridge void *)sh[0],
                                      (__bridge void *)sh[1],
                                      (__bridge void *)sh[2],
                                      (__bridge void *)sh[3],
                                      (__bridge void *)sh[4], NULL, NULL) ==
                  BM_ERR_NONFINITE,
              "dft shared NaN freq rejected on GPU");
        CHECK(bm_gpu_em_dft_accum_f32(e_het, &dft, (__bridge void *)sh[0],
                                      (__bridge void *)sh[1],
                                      (__bridge void *)sh[2],
                                      (__bridge void *)sh[3],
                                      (__bridge void *)sh[4], NULL, NULL) ==
                  BM_ERR_NONFINITE,
              "dft shared NaN freq rejected on HETERO");
        ((float *)sh[2].contents)[0] = 0.1f;

        bm_em_poynting_desc pd = {2u, 2u, 2u, BM_EM_AXIS_Z, 1.0f, 1.0f};
        size_t sb = bm_em_poynting_vec_bytes(&pd);
        id<MTLBuffer> psh[4] = {mk_shared(dev, db), mk_shared(dev, db),
                                mk_shared(dev, sb), mk_shared(dev, 8u)};
        id<MTLBuffer> ppr[4] = {mk_priv(dev, db), mk_priv(dev, db),
                                mk_priv(dev, sb), mk_priv(dev, 8u)};
        for (int slot = 0; slot < 4; slot++) {
            void *a[4];
            for (int k = 0; k < 4; k++) {
                a[k] = (__bridge void *)(k == slot ? ppr[k] : psh[k]);
            }
            CHECK(bm_gpu_em_poynting_f32(e_cpu, &pd, a[0], a[1], a[2], a[3],
                                         NULL, NULL) == BM_ERR_ARG,
                  "poynting CPU reject priv slot %d", slot);
            CHECK(bm_gpu_em_poynting_f32(e_het, &pd, a[0], a[1], a[2], a[3],
                                         NULL, NULL) == BM_ERR_ARG,
                  "poynting HETERO reject priv slot %d", slot);
        }
        bm_em_poynting_desc pd1 = {1u, 1u, 1u, BM_EM_AXIS_Z, 1.0f, 1.0f};
        CHECK(bm_gpu_em_poynting_f32(e_gpu, &pd1, (__bridge void *)ppr[0],
                                     (__bridge void *)ppr[1],
                                     (__bridge void *)ppr[2],
                                     (__bridge void *)ppr[3], NULL, NULL) ==
                  BM_OK,
              "poynting 1x1x1 all-priv GPU");
        CHECK(bm_gpu_em_poynting_f32(e_auto, &pd1, (__bridge void *)ppr[0],
                                     (__bridge void *)ppr[1],
                                     (__bridge void *)ppr[2],
                                     (__bridge void *)ppr[3], NULL, NULL) ==
                  BM_OK,
              "poynting 1x1x1 all-priv AUTO");
    }

done:
    bm_gpu_em_free(e_cpu);
    bm_gpu_em_free(e_het);
    bm_gpu_em_free(e_gpu);
    bm_gpu_em_free(e_auto);
}

static void test_hw_hetero_extreme_and_recal(id<MTLDevice> dev,
                                             id<MTLCommandQueue> q)
{
    bm_gpu_em *het = NULL;
    CHECK(bm_gpu_em_create((__bridge void *)dev, (__bridge void *)q,
                           BM_EM_HETERO, &het, NULL, 0u) == BM_OK,
          "hetero create");
    if (!het) {
        return;
    }
    CHECK(bm_gpu_em_set_split(het, -0.1f) == BM_ERR_ARG, "split < 0");
    CHECK(bm_gpu_em_set_split(het, 1.0f) == BM_ERR_ARG, "split == 1");
    CHECK(bm_gpu_em_set_split(het, NAN) == BM_ERR_ARG, "split NaN");

    uint64_t rng = 0x121BB01ull;
    const float splits[4] = {0.01f, 0.50f, 0.99f, 0.0f};
    const uint32_t grids[2][3] = {
        {32u, 24u, 24u}, // 128B aligned Case A
        {17u, 19u, 23u}, // odd non-128B-aligned Case B
    };

    for (int gi = 0; gi < 2; gi++) {
        uint32_t nx = grids[gi][0], ny = grids[gi][1], nz = grids[gi][2];
        size_t n = (size_t)nx * ny * nz;
        size_t fb = bm_em_field_bytes(nx, ny, nz);

        for (int si = 0; si < 4; si++) {
            CHECK(bm_gpu_em_set_split(het, splits[si]) == BM_OK, "set_split");

            // FDTD hetero (multi-step + shape recalibration)
            {
                bm_em_fdtd_desc D = {nx, ny, nz, 2u, 1.0f, 1.0f, 1.0f, 0.4f,
                                     (gi == 0) ? BM_EM_BC_PERIODIC
                                               : BM_EM_BC_PEC,
                                     BM_EM_MAT_UNIFORM, BM_EM_MAT_UNIFORM,
                                     BM_EM_SRC_SOFT, 1.0f, 0.4f, 1.0f, 0.4f};
                id<MTLBuffer> eb = mk_shared(dev, fb), hb = mk_shared(dev, fb);
                float *ec = (float *)malloc(fb), *hc = (float *)malloc(fb);
                float *ep = (float *)eb.contents, *hp = (float *)hb.contents;
                for (size_t i = 0u; i < 3u * n; i++) {
                    ep[i] = ec[i] = rand_f32(&rng, -1.0f, 1.0f);
                    hp[i] = hc[i] = rand_f32(&rng, -1.0f, 1.0f);
                }
                int reps = (splits[si] == 0.0f) ? 6 : 1;
                for (int r = 0; r < reps; r++) {
                    CHECK(bm_gpu_em_fdtd_step_f32(het, &D, (__bridge void *)eb,
                                                  (__bridge void *)hb, NULL,
                                                  NULL, NULL, NULL, NULL) ==
                              BM_OK,
                          "het fdtd gi=%d si=%d", gi, si);
                    CHECK(bm_cpu_em_fdtd_step_f32(&D, ec, hc, NULL, NULL, NULL,
                                                  NULL) == BM_OK,
                          "cpu fdtd ref");
                }
                err_stats se = compare_f32_f32(ep, ec, 3u * n);
                err_stats sh = compare_f32_f32(hp, hc, 3u * n);
                CHECK(!se.nonfinite && se.rel_l2 < 1e-5 &&
                          se.max_abs < 1e-5 + 1e-5 * se.max_ref,
                      "het fdtd E gi=%d split=%.2f rl=%.3e", gi, splits[si],
                      se.rel_l2);
                CHECK(!sh.nonfinite && sh.rel_l2 < 1e-5 &&
                          sh.max_abs < 1e-5 + 1e-5 * sh.max_ref,
                      "het fdtd H gi=%d split=%.2f rl=%.3e", gi, splits[si],
                      sh.rel_l2);
                free(ec); free(hc);
            }

            // CPML hetero
            {
                bm_em_cpml_desc C;
                memset(&C, 0, sizeof C);
                C.fdtd = (bm_em_fdtd_desc){nx, ny, nz, 1u, 1.0f, 1.0f, 1.0f,
                                           0.4f, BM_EM_BC_CPML,
                                           BM_EM_MAT_UNIFORM, BM_EM_MAT_UNIFORM,
                                           BM_EM_SRC_SOFT, 1.0f, 0.4f, 1.0f,
                                           0.4f};
                C.pml_x = 3u; C.pml_y = 3u; C.pml_z = 3u;
                C.poly_m = 3.0f; C.poly_ma = 1.0f; C.kappa_max = 1.5f;
                C.sigma_max_x = C.sigma_max_y = C.sigma_max_z = 2.5f;
                C.alpha_max = 0.05f; C.eps0 = 1.0f;
                size_t pb = bm_em_cpml_psi_bytes(&C);
                size_t cb = bm_em_cpml_coeffs_bytes(&C);
                id<MTLBuffer> eb = mk_shared(dev, fb), hb = mk_shared(dev, fb);
                id<MTLBuffer> psib = mk_shared(dev, pb), cfb = mk_shared(dev, cb);
                bm_em_cpml_init_coeffs_f32(&C, (float *)cfb.contents);
                memset(psib.contents, 0, pb);
                float *ec = (float *)malloc(fb), *hc = (float *)malloc(fb);
                float *psic = (float *)calloc(pb / 4u, 4u);
                float *ep = (float *)eb.contents, *hp = (float *)hb.contents;
                for (size_t i = 0u; i < 3u * n; i++) {
                    ep[i] = ec[i] = rand_f32(&rng, -1.0f, 1.0f);
                    hp[i] = hc[i] = rand_f32(&rng, -1.0f, 1.0f);
                }
                CHECK(bm_gpu_em_cpml_step_f32(het, &C, (__bridge void *)eb,
                                              (__bridge void *)hb, NULL, NULL,
                                              NULL, (__bridge void *)psib,
                                              (__bridge void *)cfb, NULL,
                                              NULL) == BM_OK,
                      "het cpml gi=%d si=%d", gi, si);
                CHECK(bm_cpu_em_cpml_step_f32(&C, ec, hc, NULL, NULL, NULL,
                                              psic,
                                              (const float *)cfb.contents,
                                              NULL) == BM_OK,
                      "cpu cpml ref");
                err_stats se = compare_f32_f32(ep, ec, 3u * n);
                err_stats sp = compare_f32_f32((const float *)psib.contents,
                                               psic, pb / 4u);
                CHECK(!se.nonfinite && se.rel_l2 < 1e-5,
                      "het cpml E gi=%d split=%.2f rl=%.3e", gi, splits[si],
                      se.rel_l2);
                CHECK(!sp.nonfinite && sp.rel_l2 < 1e-5,
                      "het cpml psi gi=%d split=%.2f rl=%.3e", gi, splits[si],
                      sp.rel_l2);
                free(ec); free(hc); free(psic);
            }

            // ADE hetero (full box)
            {
                bm_em_ade_desc A;
                memset(&A, 0, sizeof A);
                A.fdtd = (bm_em_fdtd_desc){nx, ny, nz, 1u, 1.0f, 1.0f, 1.0f,
                                           0.4f, BM_EM_BC_PERIODIC,
                                           BM_EM_MAT_UNIFORM, BM_EM_MAT_UNIFORM,
                                           BM_EM_SRC_SOFT, 1.0f, 0.4f, 1.0f,
                                           0.4f};
                A.eps0 = 1.0f; A.eps_inf = 1.3f; A.n_poles = 2u;
                A.poles[0] =
                    (bm_em_ade_pole){BM_EM_POLE_DRUDE, 0.25f, 0.0f, 0.0f, 0.04f};
                A.poles[1] =
                    (bm_em_ade_pole){BM_EM_POLE_LORENTZ, 0.0f, 0.5f, 0.3f, 0.05f};
                A.x0 = 0u; A.x1 = nx; A.y0 = 0u; A.y1 = ny; A.z0 = 0u; A.z1 = nz;
                size_t sb = bm_em_ade_state_bytes(&A);
                id<MTLBuffer> eb = mk_shared(dev, fb), hb = mk_shared(dev, fb);
                id<MTLBuffer> stb = mk_shared(dev, sb);
                memset(stb.contents, 0, sb);
                float *ec = (float *)malloc(fb), *hc = (float *)malloc(fb);
                float *stc = (float *)calloc(sb / 4u, 4u);
                float *ep = (float *)eb.contents, *hp = (float *)hb.contents;
                for (size_t i = 0u; i < 3u * n; i++) {
                    ep[i] = ec[i] = rand_f32(&rng, -1.0f, 1.0f);
                    hp[i] = hc[i] = rand_f32(&rng, -1.0f, 1.0f);
                }
                CHECK(bm_gpu_em_ade_step_f32(het, &A, (__bridge void *)eb,
                                             (__bridge void *)hb, NULL, NULL,
                                             NULL, (__bridge void *)stb, NULL,
                                             NULL, NULL) == BM_OK,
                      "het ade gi=%d si=%d", gi, si);
                CHECK(bm_cpu_em_ade_step_f32(&A, ec, hc, NULL, NULL, NULL, stc,
                                             NULL, NULL) == BM_OK,
                      "cpu ade ref");
                err_stats se = compare_f32_f32(ep, ec, 3u * n);
                err_stats ss = compare_f32_f32((const float *)stb.contents, stc,
                                               sb / 4u);
                CHECK(!se.nonfinite && se.rel_l2 < 1e-5,
                      "het ade E gi=%d split=%.2f rl=%.3e", gi, splits[si],
                      se.rel_l2);
                CHECK(!ss.nonfinite && ss.rel_l2 < 1e-5,
                      "het ade st gi=%d split=%.2f rl=%.3e", gi, splits[si],
                      ss.rel_l2);
                free(ec); free(hc); free(stc);
            }

            // DFT & Poynting hetero on aligned (32x24x24) and odd (17x19x23)
            {
                uint32_t W = nx, H = ny, F = nz, steps = 4u;
                bm_em_dft_desc dft = {W, H, steps, BM_EM_AXIS_Z, 0u, 0u, 0u, W,
                                      H, F, 10u, steps, 0.4f, 0.5f, 1u};
                size_t fbd = bm_em_field_bytes(W, H, steps);
                size_t db = bm_em_dft_bytes(&dft);
                id<MTLBuffer> eb = mk_shared(dev, fbd), hb = mk_shared(dev, fbd);
                id<MTLBuffer> frb = mk_shared(dev, F * 4u);
                id<MTLBuffer> dre = mk_shared(dev, db), dim = mk_shared(dev, db);
                float *rec = (float *)calloc(db / 4u, 4u);
                float *imc = (float *)calloc(db / 4u, 4u);
                float *ep = (float *)eb.contents, *hp = (float *)hb.contents;
                float *frp = (float *)frb.contents;
                for (size_t i = 0u; i < fbd / 4u; i++) {
                    ep[i] = rand_f32(&rng, -1.0f, 1.0f);
                    hp[i] = rand_f32(&rng, -1.0f, 1.0f);
                }
                for (uint32_t f = 0u; f < F; f++) {
                    frp[f] = 0.02f + 0.015f * (float)f;
                }
                CHECK(bm_gpu_em_dft_accum_f32(het, &dft, (__bridge void *)eb,
                                              (__bridge void *)hb,
                                              (__bridge void *)frb,
                                              (__bridge void *)dre,
                                              (__bridge void *)dim, NULL,
                                              NULL) == BM_OK,
                      "het dft gi=%d si=%d", gi, si);
                CHECK(bm_cpu_em_dft_accum_f32(&dft, ep, hp, frp, rec, imc,
                                              NULL) == BM_OK,
                      "cpu dft ref");
                err_stats sr = compare_f32_f32((const float *)dre.contents, rec,
                                               db / 4u);
                CHECK(!sr.nonfinite && sr.rel_l2 < 1e-5,
                      "het dft Re gi=%d split=%.2f rl=%.3e", gi, splits[si],
                      sr.rel_l2);

                bm_em_poynting_desc pd = {W, H, F, BM_EM_AXIS_Z, 1.0f, 0.5f};
                size_t sb = bm_em_poynting_vec_bytes(&pd);
                id<MTLBuffer> svb = mk_shared(dev, sb);
                id<MTLBuffer> flb = mk_shared(dev, F * 4u);
                float *svc = (float *)malloc(sb), *flc = (float *)malloc(F * 4u);
                CHECK(bm_gpu_em_poynting_f32(het, &pd, (__bridge void *)dre,
                                             (__bridge void *)dim,
                                             (__bridge void *)svb,
                                             (__bridge void *)flb, NULL,
                                             NULL) == BM_OK,
                      "het poynting gi=%d si=%d", gi, si);
                CHECK(bm_cpu_em_poynting_f32(&pd, (const float *)dre.contents,
                                             (const float *)dim.contents, svc,
                                             flc, NULL) == BM_OK,
                      "cpu poynting ref");
                err_stats ssv =
                    compare_f32_f32((const float *)svb.contents, svc, sb / 4u);
                err_stats sfl =
                    compare_f32_f32((const float *)flb.contents, flc, F);
                CHECK(!ssv.nonfinite && ssv.rel_l2 < 1e-5,
                      "het poynting S gi=%d split=%.2f rl=%.3e", gi, splits[si],
                      ssv.rel_l2);
                CHECK(!sfl.nonfinite && sfl.rel_l2 < 1e-5,
                      "het poynting flux gi=%d split=%.2f rl=%.3e", gi,
                      splits[si], sfl.rel_l2);
                free(rec); free(imc); free(svc); free(flc);
            }
        }
    }

    bm_gpu_em_free(het);
}

static void test_hw_encode_chaining_and_canaries(id<MTLDevice> dev,
                                                 id<MTLCommandQueue> q)
{
    bm_gpu_em *eng = NULL;
    CHECK(bm_gpu_em_create((__bridge void *)dev, (__bridge void *)q, BM_EM_GPU,
                           &eng, NULL, 0u) == BM_OK,
          "encode create");
    if (!eng) {
        return;
    }

    uint64_t rng = 0x121CC01ull;
    const uint32_t nx = 11u, ny = 9u, nz = 7u, F = 5u;
    const size_t n = (size_t)nx * ny * nz;
    const size_t fb = bm_em_field_bytes(nx, ny, nz);

    // Test both off = 4u (4B-aligned non-16B!) and off = 64u across all 5 encoders
    const size_t offs[2] = {4u, 64u};
    for (int oi = 0; oi < 2; oi++) {
        const size_t off = offs[oi];
        const size_t pad = 64u;

        // Chain 1: fdtd_step_encode -> dft_accum_encode -> poynting_encode in ONE CB
        bm_em_fdtd_desc fd = {nx, ny, nz, 3u, 1.0f, 1.0f, 1.0f, 0.4f,
                              BM_EM_BC_PEC, BM_EM_MAT_UNIFORM,
                              BM_EM_MAT_UNIFORM, BM_EM_SRC_SOFT, 1.0f, 0.4f,
                              1.0f, 0.4f};
        bm_em_dft_desc dft = {nx, ny, nz, BM_EM_AXIS_Z, 3u, 1u, 1u, nx - 2u,
                              ny - 2u, F, 7u, 1u, 0.4f, 0.5f, 1u};
        bm_em_poynting_desc pd = {nx - 2u, ny - 2u, F, BM_EM_AXIS_Z, 1.0f, 1.0f};
        size_t db = bm_em_dft_bytes(&dft);
        size_t sb = bm_em_poynting_vec_bytes(&pd);
        size_t flb = (size_t)F * 4u;

        float *e_ref = (float *)malloc(fb), *h_ref = (float *)malloc(fb);
        float *fr_h = (float *)malloc(F * 4u);
        for (size_t i = 0u; i < 3u * n; i++) {
            e_ref[i] = rand_f32(&rng, -1.0f, 1.0f);
            h_ref[i] = rand_f32(&rng, -1.0f, 1.0f);
        }
        for (uint32_t f = 0u; f < F; f++) {
            fr_h[f] = 0.03f * (float)(f + 1u);
        }

        id<MTLBuffer> eb = mk_shared(dev, off + fb + pad);
        id<MTLBuffer> hb = mk_shared(dev, off + fb + pad);
        id<MTLBuffer> frb = mk_shared(dev, off + F * 4u + pad);
        id<MTLBuffer> dreb = mk_shared(dev, off + db + pad);
        id<MTLBuffer> dimb = mk_shared(dev, off + db + pad);
        id<MTLBuffer> svb = mk_shared(dev, off + sb + pad);
        id<MTLBuffer> fluxb = mk_shared(dev, off + flb + pad);

        fill_canary_buf(eb, off, fb, e_ref);
        fill_canary_buf(hb, off, fb, h_ref);
        fill_canary_buf(frb, off, F * 4u, fr_h);
        fill_canary_buf(dreb, off, db, NULL);
        fill_canary_buf(dimb, off, db, NULL);
        fill_canary_buf(svb, off, sb, NULL);
        fill_canary_buf(fluxb, off, flb, NULL);

        id<MTLCommandBuffer> cb = [q commandBuffer];
        // Negative validation before opening encoder: misaligned offset & overlap
        CHECK(bm_gpu_em_fdtd_step_f32_encode(
                  eng, (__bridge void *)cb, &fd, (__bridge void *)eb, 2u,
                  (__bridge void *)hb, off, NULL, 0u, NULL, 0u, NULL, 0u) ==
                  BM_ERR_ARG,
              "encode reject misaligned off=2");
        CHECK(bm_gpu_em_fdtd_step_f32_encode(
                  eng, (__bridge void *)cb, &fd, (__bridge void *)eb, off,
                  (__bridge void *)eb, off, NULL, 0u, NULL, 0u, NULL, 0u) ==
                  BM_ERR_ARG,
              "encode reject e==h overlap");

        CHECK(bm_gpu_em_fdtd_step_f32_encode(
                  eng, (__bridge void *)cb, &fd, (__bridge void *)eb, off,
                  (__bridge void *)hb, off, NULL, 0u, NULL, 0u, NULL, 0u) ==
                  BM_OK,
              "encode fdtd off=%zu", off);
        CHECK(bm_gpu_em_dft_accum_f32_encode(
                  eng, (__bridge void *)cb, &dft, (__bridge void *)eb, off,
                  (__bridge void *)hb, off, (__bridge void *)frb, off,
                  (__bridge void *)dreb, off, (__bridge void *)dimb, off) ==
                  BM_OK,
              "encode dft off=%zu", off);
        CHECK(bm_gpu_em_poynting_f32_encode(
                  eng, (__bridge void *)cb, &pd, (__bridge void *)dreb, off,
                  (__bridge void *)dimb, off, (__bridge void *)svb, off,
                  (__bridge void *)fluxb, off) == BM_OK,
              "encode poynting off=%zu", off);
        [cb commit];
        [cb waitUntilCompleted];
        CHECK(cb.status == MTLCommandBufferStatusCompleted, "chain 1 cb ok");

        CHECK(check_canary_buf(eb, off, fb), "canary fdtd E off=%zu", off);
        CHECK(check_canary_buf(hb, off, fb), "canary fdtd H off=%zu", off);
        CHECK(check_canary_buf(dreb, off, db), "canary dft Re off=%zu", off);
        CHECK(check_canary_buf(dimb, off, db), "canary dft Im off=%zu", off);
        CHECK(check_canary_buf(svb, off, sb), "canary poynting S off=%zu", off);
        CHECK(check_canary_buf(fluxb, off, flb), "canary poynting flux off=%zu",
              off);

        float *dre_r = (float *)calloc(db / 4u, 4u),
              *dim_r = (float *)calloc(db / 4u, 4u);
        float *sv_r = (float *)malloc(sb), *fl_r = (float *)malloc(flb);
        CHECK(bm_cpu_em_fdtd_step_f32(&fd, e_ref, h_ref, NULL, NULL, NULL,
                                      NULL) == BM_OK,
              "ref chain fdtd");
        CHECK(bm_cpu_em_dft_accum_f32(&dft, e_ref, h_ref, fr_h, dre_r, dim_r,
                                      NULL) == BM_OK,
              "ref chain dft");
        CHECK(bm_cpu_em_poynting_f32(&pd, dre_r, dim_r, sv_r, fl_r, NULL) ==
                  BM_OK,
              "ref chain poynting");
        const float *fl_got =
            (const float *)((const uint8_t *)fluxb.contents + off);
        err_stats sf = compare_f32_f32(fl_got, fl_r, F);
        CHECK(!sf.nonfinite && sf.rel_l2 < 1e-5,
              "chain 1 flux parity off=%zu rl=%.3e", off, sf.rel_l2);

        // Chain 2: cpml_step_encode -> ade_step_encode in ONE CB with 0xA5 canaries
        bm_em_cpml_desc C;
        memset(&C, 0, sizeof C);
        C.fdtd = fd;
        C.fdtd.bc = BM_EM_BC_CPML;
        C.fdtd.n_steps = 2u;
        C.pml_x = 2u; C.pml_y = 2u; C.pml_z = 2u;
        C.poly_m = 3.0f; C.poly_ma = 1.0f; C.kappa_max = 1.5f;
        C.sigma_max_x = C.sigma_max_y = C.sigma_max_z = 2.0f;
        C.alpha_max = 0.05f; C.eps0 = 1.0f;
        size_t psib = bm_em_cpml_psi_bytes(&C);
        size_t cfb = bm_em_cpml_coeffs_bytes(&C);

        bm_em_ade_desc A;
        memset(&A, 0, sizeof A);
        A.fdtd = fd;
        A.fdtd.n_steps = 2u;
        A.eps0 = 1.0f; A.eps_inf = 1.4f; A.n_poles = 2u;
        A.poles[0] = (bm_em_ade_pole){BM_EM_POLE_DRUDE, 0.25f, 0.0f, 0.0f, 0.04f};
        A.poles[1] =
            (bm_em_ade_pole){BM_EM_POLE_LORENTZ, 0.0f, 0.5f, 0.3f, 0.05f};
        A.x0 = 1u; A.x1 = nx - 1u; A.y0 = 1u; A.y1 = ny - 1u;
        A.z0 = 1u; A.z1 = nz - 1u;
        size_t stb = bm_em_ade_state_bytes(&A);

        id<MTLBuffer> eb2 = mk_shared(dev, off + fb + pad);
        id<MTLBuffer> hb2 = mk_shared(dev, off + fb + pad);
        id<MTLBuffer> psib_b = mk_shared(dev, off + psib + pad);
        id<MTLBuffer> cfb_b = mk_shared(dev, off + cfb + pad);
        id<MTLBuffer> stb_b = mk_shared(dev, off + stb + pad);
        float *cf_h = (float *)malloc(cfb);
        bm_em_cpml_init_coeffs_f32(&C, cf_h);
        fill_canary_buf(eb2, off, fb, e_ref);
        fill_canary_buf(hb2, off, fb, h_ref);
        fill_canary_buf(psib_b, off, psib, NULL);
        fill_canary_buf(cfb_b, off, cfb, cf_h);
        fill_canary_buf(stb_b, off, stb, NULL);

        id<MTLCommandBuffer> cb2 = [q commandBuffer];
        CHECK(bm_gpu_em_cpml_step_f32_encode(
                  eng, (__bridge void *)cb2, &C, (__bridge void *)eb2, off,
                  (__bridge void *)hb2, off, NULL, 0u, NULL, 0u, NULL, 0u,
                  (__bridge void *)psib_b, off, (__bridge void *)cfb_b, off) ==
                  BM_OK,
              "encode cpml off=%zu", off);
        CHECK(bm_gpu_em_ade_step_f32_encode(
                  eng, (__bridge void *)cb2, &A, (__bridge void *)eb2, off,
                  (__bridge void *)hb2, off, NULL, 0u, NULL, 0u, NULL, 0u,
                  (__bridge void *)stb_b, off, NULL, 0u) == BM_OK,
              "encode ade off=%zu", off);
        [cb2 commit];
        [cb2 waitUntilCompleted];
        CHECK(cb2.status == MTLCommandBufferStatusCompleted, "chain 2 cb ok");
        CHECK(check_canary_buf(eb2, off, fb), "canary cpml+ade E off=%zu", off);
        CHECK(check_canary_buf(hb2, off, fb), "canary cpml+ade H off=%zu", off);
        CHECK(check_canary_buf(psib_b, off, psib), "canary cpml psi off=%zu",
              off);
        CHECK(check_canary_buf(stb_b, off, stb), "canary ade state off=%zu",
              off);

        float *psi_r = (float *)calloc(psib / 4u, 4u);
        float *st_r = (float *)calloc(stb / 4u, 4u);
        CHECK(bm_cpu_em_cpml_step_f32(&C, e_ref, h_ref, NULL, NULL, NULL, psi_r,
                                      cf_h, NULL) == BM_OK,
              "ref chain cpml");
        CHECK(bm_cpu_em_ade_step_f32(&A, e_ref, h_ref, NULL, NULL, NULL, st_r,
                                     NULL, NULL) == BM_OK,
              "ref chain ade");
        const float *e2_got =
            (const float *)((const uint8_t *)eb2.contents + off);
        err_stats se2 = compare_f32_f32(e2_got, e_ref, 3u * n);
        CHECK(!se2.nonfinite && se2.rel_l2 < 1e-5,
              "chain 2 E parity off=%zu rl=%.3e", off, se2.rel_l2);

        free(e_ref); free(h_ref); free(fr_h); free(dre_r); free(dim_r);
        free(sv_r); free(fl_r); free(cf_h); free(psi_r); free(st_r);
    }

    bm_gpu_em_free(eng);
}

typedef struct hw_tsan_arg {
    id<MTLDevice> dev;
    id<MTLCommandQueue> q;
    bm_gpu_em *eng;
    uint32_t tid;
    int err;
} hw_tsan_arg;

static void *hw_tsan_worker(void *v)
{
    hw_tsan_arg *A = (hw_tsan_arg *)v;
    @autoreleasepool {
        uint64_t rng = 0x9901ull + A->tid * 131ull;
        const uint32_t nx = 16u, ny = 16u, nz = 12u, F = 8u;
        const size_t fb = bm_em_field_bytes(nx, ny, nz);
        bm_em_fdtd_desc fd = {nx, ny, nz, 1u, 1.0f, 1.0f, 1.0f, 0.4f,
                              BM_EM_BC_PERIODIC, BM_EM_MAT_UNIFORM,
                              BM_EM_MAT_UNIFORM, BM_EM_SRC_SOFT, 1.0f, 0.4f,
                              1.0f, 0.4f};
        bm_em_dft_desc dft = {nx, ny, nz, BM_EM_AXIS_Z, 0u, 0u, 0u, nx, ny, F,
                              0u, 2u, 0.4f, 0.5f, 1u};
        bm_em_poynting_desc pd = {nx, ny, F, BM_EM_AXIS_Z, 1.0f, 1.0f};
        size_t db = bm_em_dft_bytes(&dft);
        size_t sb = bm_em_poynting_vec_bytes(&pd);

        id<MTLBuffer> eb = mk_shared(A->dev, fb), hb = mk_shared(A->dev, fb);
        id<MTLBuffer> frb = mk_shared(A->dev, F * 4u);
        id<MTLBuffer> dre = mk_shared(A->dev, db), dim = mk_shared(A->dev, db);
        id<MTLBuffer> svb = mk_shared(A->dev, sb), flb = mk_shared(A->dev, F * 4u);
        float *ep = (float *)eb.contents, *hp = (float *)hb.contents;
        for (size_t i = 0u; i < fb / 4u; i++) {
            ep[i] = rand_f32(&rng, -1.0f, 1.0f);
            hp[i] = rand_f32(&rng, -1.0f, 1.0f);
        }
        for (uint32_t f = 0u; f < F; f++) {
            ((float *)frb.contents)[f] = 0.02f * (float)(f + 1u);
        }
        for (int it = 0; it < 4; it++) {
            if (bm_gpu_em_fdtd_step_f32(A->eng, &fd, (__bridge void *)eb,
                                        (__bridge void *)hb, NULL, NULL, NULL,
                                        NULL, NULL) != BM_OK ||
                bm_gpu_em_dft_accum_f32(A->eng, &dft, (__bridge void *)eb,
                                        (__bridge void *)hb,
                                        (__bridge void *)frb,
                                        (__bridge void *)dre,
                                        (__bridge void *)dim, NULL,
                                        NULL) != BM_OK ||
                bm_gpu_em_poynting_f32(A->eng, &pd, (__bridge void *)dre,
                                       (__bridge void *)dim,
                                       (__bridge void *)svb,
                                       (__bridge void *)flb, NULL,
                                       NULL) != BM_OK) {
                A->err = 1;
                return NULL;
            }
            id<MTLCommandBuffer> cb = [A->q commandBuffer];
            if (bm_gpu_em_dft_accum_f32_encode(
                    A->eng, (__bridge void *)cb, &dft, (__bridge void *)eb, 0u,
                    (__bridge void *)hb, 0u, (__bridge void *)frb, 0u,
                    (__bridge void *)dre, 0u, (__bridge void *)dim, 0u) !=
                    BM_OK ||
                bm_gpu_em_poynting_f32_encode(
                    A->eng, (__bridge void *)cb, &pd, (__bridge void *)dre, 0u,
                    (__bridge void *)dim, 0u, (__bridge void *)svb, 0u,
                    (__bridge void *)flb, 0u) != BM_OK) {
                A->err = 1;
                return NULL;
            }
            [cb commit];
            [cb waitUntilCompleted];
            if (cb.status != MTLCommandBufferStatusCompleted) {
                A->err = 1;
                return NULL;
            }
        }
    }
    return NULL;
}

static void test_hw_tsan_stress(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    bm_gpu_em *het = NULL;
    CHECK(bm_gpu_em_create((__bridge void *)dev, (__bridge void *)q,
                           BM_EM_HETERO, &het, NULL, 0u) == BM_OK,
          "hw tsan create");
    if (!het) {
        return;
    }
    pthread_t th[4];
    hw_tsan_arg args[4];
    for (uint32_t i = 0u; i < 4u; i++) {
        args[i] = (hw_tsan_arg){dev, q, het, i, 0};
        CHECK(pthread_create(&th[i], NULL, hw_tsan_worker, &args[i]) == 0,
              "create hw tsan thread");
    }
    for (uint32_t i = 0u; i < 4u; i++) {
        pthread_join(th[i], NULL);
        CHECK(args[i].err == 0, "hw tsan thread %u ok", i);
    }
    bm_gpu_em_free(het);
}

// AUTO must keep shapes below its CPU cut on the NEON CPU branch (no command
// buffer, info.gpu_ns == 0) and above it on the GPU, for every synchronous step.
// The cut itself is a compile-time cell-step count in src/gpu_em.m; the shapes
// below sit an order of magnitude under it and the ones above an order of
// magnitude over it.
static void test_hw_auto_cut(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    bm_gpu_em *e_auto = NULL;
    bm_gpu_em *e_cpu = NULL;
    CHECK(bm_gpu_em_create((__bridge void *)dev, (__bridge void *)q,
                           BM_EM_AUTO, &e_auto, NULL, 0u) == BM_OK,
          "auto cut create AUTO");
    CHECK(bm_gpu_em_create((__bridge void *)dev, (__bridge void *)q,
                           BM_EM_CPU, &e_cpu, NULL, 0u) == BM_OK,
          "auto cut create CPU");
    if (!e_auto || !e_cpu) {
        bm_gpu_em_free(e_auto);
        bm_gpu_em_free(e_cpu);
        return;
    }

    // 1. FDTD: AUTO below the cut must produce exactly the explicit-CPU result.
    {
        const uint32_t n = 8u;
        bm_em_fdtd_desc D = {n, n, n, 1u, 1.0f, 1.0f, 1.0f, 0.4f,
                             BM_EM_BC_PEC, BM_EM_MAT_UNIFORM, BM_EM_MAT_UNIFORM,
                             BM_EM_SRC_SOFT, 0.98f, 0.35f, 0.99f, 0.34f};
        const size_t fb = bm_em_field_bytes(n, n, n);
        const size_t nf = 3u * (size_t)n * n * n;
        id<MTLBuffer> ea = mk_shared(dev, fb), ha = mk_shared(dev, fb);
        id<MTLBuffer> ec = mk_shared(dev, fb), hc = mk_shared(dev, fb);
        float *vp = (float *)ea.contents, *vq = (float *)ec.contents;
        for (size_t i = 0u; i < nf; i++) {
            vp[i] = (float)((i * 37u) % 19u) / 19.0f - 0.5f;
            vq[i] = vp[i];
        }
        memcpy(ha.contents, ea.contents, fb);
        memcpy(hc.contents, ea.contents, fb);
        bm_em_info ia = {0}, ic = {0};
        CHECK(bm_gpu_em_fdtd_step_f32(e_auto, &D, (__bridge void *)ea,
                                      (__bridge void *)ha, NULL, NULL, NULL,
                                      NULL, &ia) == BM_OK,
              "auto cut fdtd small ok");
        CHECK(ia.gpu_ns == 0.0, "auto cut fdtd small ran CPU (gpu_ns=%.1f)",
              ia.gpu_ns);
        CHECK(bm_gpu_em_fdtd_step_f32(e_cpu, &D, (__bridge void *)ec,
                                      (__bridge void *)hc, NULL, NULL, NULL,
                                      NULL, &ic) == BM_OK,
              "auto cut fdtd small cpu ok");
        CHECK(memcmp(ea.contents, ec.contents, fb) == 0 &&
                  memcmp(ha.contents, hc.contents, fb) == 0,
              "auto cut fdtd small equals explicit CPU bit for bit");
    }

    // 2. Every synchronous step: below the cut -> CPU branch, above -> GPU.
    struct {
        const char *name;
        uint32_t n, nsteps, nfreqs;
        int expect_gpu;
    } cases[] = {
        {"fdtd", 8u, 1u, 0u, 0},      {"fdtd", 32u, 8u, 0u, 1},
        {"cpml", 8u, 1u, 0u, 0},      {"cpml", 32u, 8u, 0u, 1},
        {"ade", 8u, 1u, 0u, 0},       {"ade", 32u, 8u, 0u, 1},
        {"dft", 8u, 1u, 8u, 0},       {"dft", 64u, 1u, 64u, 1},
        {"poynting", 8u, 1u, 8u, 0},  {"poynting", 64u, 1u, 64u, 1},
    };
    for (size_t ci = 0u; ci < sizeof cases / sizeof cases[0]; ci++) {
        const uint32_t n = cases[ci].n, ns = cases[ci].nsteps;
        const uint32_t f = cases[ci].nfreqs ? cases[ci].nfreqs : 1u;
        const size_t fb = bm_em_field_bytes(n, n, n);
        bm_em_info info = {0};
        bm_status st = BM_ERR_UNSUPPORTED;
        bm_em_fdtd_desc D = {n, n, n, ns, 1.0f, 1.0f, 1.0f, 0.4f,
                             BM_EM_BC_PEC, BM_EM_MAT_UNIFORM, BM_EM_MAT_UNIFORM,
                             BM_EM_SRC_SOFT, 0.98f, 0.35f, 0.99f, 0.34f};
        id<MTLBuffer> e = mk_shared(dev, fb), h = mk_shared(dev, fb);
        ((float *)e.contents)[0] = 0.25f;
        if (cases[ci].name[0] == 'f' && cases[ci].name[1] == 'd') {
            st = bm_gpu_em_fdtd_step_f32(e_auto, &D, (__bridge void *)e,
                                         (__bridge void *)h, NULL, NULL, NULL,
                                         NULL, &info);
        } else if (cases[ci].name[0] == 'c') {
            uint32_t pml = n / 8u ? n / 8u : 1u;
            bm_em_cpml_desc C;
            memset(&C, 0, sizeof C);
            C.fdtd = D;
            C.fdtd.bc = BM_EM_BC_CPML;
            C.pml_x = C.pml_y = C.pml_z = pml;
            C.poly_m = 3.0f; C.poly_ma = 1.0f; C.kappa_max = 1.0f;
            C.sigma_max_x = C.sigma_max_y = C.sigma_max_z = 1.0f;
            C.alpha_max = 0.05f; C.eps0 = 1.0f;
            id<MTLBuffer> psi = mk_shared(dev, bm_em_cpml_psi_bytes(&C));
            id<MTLBuffer> cf = mk_shared(dev, bm_em_cpml_coeffs_bytes(&C));
            bm_em_cpml_init_coeffs_f32(&C, (float *)cf.contents);
            st = bm_gpu_em_cpml_step_f32(e_auto, &C, (__bridge void *)e,
                                         (__bridge void *)h, NULL, NULL, NULL,
                                         (__bridge void *)psi,
                                         (__bridge void *)cf, NULL, &info);
        } else if (cases[ci].name[0] == 'a') {
            bm_em_ade_desc A;
            memset(&A, 0, sizeof A);
            A.fdtd = D;
            A.eps0 = 1.0f; A.eps_inf = 2.0f; A.sigma_e = 0.01f;
            A.n_poles = 1u;
            A.poles[0] = (bm_em_ade_pole){BM_EM_POLE_DRUDE, 0.5f, 0.0f, 0.0f, 0.1f};
            A.x0 = 0u; A.x1 = n; A.y0 = 0u; A.y1 = n; A.z0 = 0u; A.z1 = n;
            id<MTLBuffer> as = mk_shared(dev, bm_em_ade_state_bytes(&A));
            st = bm_gpu_em_ade_step_f32(e_auto, &A, (__bridge void *)e,
                                        (__bridge void *)h, NULL, NULL, NULL,
                                        (__bridge void *)as, NULL, NULL, &info);
        } else if (cases[ci].name[0] == 'd') {
            bm_em_dft_desc T = {n, n, n, BM_EM_AXIS_Z, 0u, 0u, 0u, n, n, f,
                                0u, ns, 0.4f, 0.5f, 0u};
            const size_t db = bm_em_dft_bytes(&T);
            id<MTLBuffer> fr = mk_shared(dev, (size_t)f * sizeof(float));
            id<MTLBuffer> re = mk_shared(dev, db), im = mk_shared(dev, db);
            st = bm_gpu_em_dft_accum_f32(e_auto, &T, (__bridge void *)e,
                                         (__bridge void *)h, (__bridge void *)fr,
                                         (__bridge void *)re, (__bridge void *)im,
                                         NULL, &info);
        } else {
            bm_em_poynting_desc P = {n, n, f, BM_EM_AXIS_Z, 1.0f, 1.0f};
            const size_t db = 6ull * (size_t)n * n * f * sizeof(float);
            id<MTLBuffer> re = mk_shared(dev, db), im = mk_shared(dev, db);
            ((float *)re.contents)[0] = 0.125f;
            id<MTLBuffer> sv = mk_shared(dev, bm_em_poynting_vec_bytes(&P));
            id<MTLBuffer> fl = mk_shared(dev, (size_t)f * sizeof(float));
            st = bm_gpu_em_poynting_f32(e_auto, &P, (__bridge void *)re,
                                        (__bridge void *)im, (__bridge void *)sv,
                                        (__bridge void *)fl, NULL, &info);
        }
        CHECK(st == BM_OK, "auto cut %s n=%u ns=%u ok", cases[ci].name, n, ns);
        CHECK(cases[ci].expect_gpu ? (info.gpu_ns > 0.0) : (info.gpu_ns == 0.0),
              "auto cut %s n=%u ns=%u picked %s (gpu_ns=%.1f)", cases[ci].name,
              n, ns, cases[ci].expect_gpu ? "GPU" : "CPU", info.gpu_ns);
    }

    // 3. The private-buffer rule still comes first: a minimal all-private AUTO
    //    call stays on the GPU even though its work is far below the cut.
    {
        bm_em_fdtd_desc D = {1u, 1u, 1u, 1u, 1.0f, 1.0f, 1.0f, 0.4f,
                             BM_EM_BC_PERIODIC, BM_EM_MAT_UNIFORM,
                             BM_EM_MAT_UNIFORM, BM_EM_SRC_SOFT, 0.9f, 0.4f,
                             0.95f, 0.4f};
        const size_t fb = bm_em_field_bytes(1u, 1u, 1u);
        id<MTLBuffer> ep = mk_priv(dev, fb), hp = mk_priv(dev, fb);
        bm_em_info info = {0};
        CHECK(bm_gpu_em_fdtd_step_f32(e_auto, &D, (__bridge void *)ep,
                                      (__bridge void *)hp, NULL, NULL, NULL,
                                      NULL, &info) == BM_OK,
              "auto cut 1x1x1 private ok");
        CHECK(info.gpu_ns > 0.0,
              "auto cut 1x1x1 private stays on GPU (gpu_ns=%.1f)", info.gpu_ns);
    }

    bm_gpu_em_free(e_auto);
    bm_gpu_em_free(e_cpu);
}

int main(int argc, char **argv)
{
    @autoreleasepool {
        if (argc >= 2 && strcmp(argv[1], "hw") == 0) {
            id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
            id<MTLCommandQueue> q = dev ? [dev newCommandQueue] : nil;
            CHECK(dev != nil && q != nil, "Metal device & queue available");
            if (dev != nil && q != nil) {
                test_hw_gpu_parity(dev, q);
                test_hw_auto_cut(dev, q);
                test_hw_private_buffer_matrix(dev, q);
                test_hw_hetero_extreme_and_recal(dev, q);
                test_hw_encode_chaining_and_canaries(dev, q);
                test_hw_tsan_stress(dev, q);
            }
            if (g_failures == 0) {
                printf("test_em hw: all checks passed\n");
            }
            return g_failures == 0 ? 0 : 1;
        }

        test_validation();
        test_cpu_double_parity();
        test_physics_cavity_divb_cfl();
        test_physics_cpml_reflection();
        test_physics_ade_fresnel();
        test_physics_parseval_poynting_huygens();
        test_cpu_tsan_stress();

        if (g_failures == 0) {
            printf("test_em: all checks passed\n");
        }
        return g_failures == 0 ? 0 : 1;
    }
}
