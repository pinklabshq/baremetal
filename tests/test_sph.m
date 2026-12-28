// SPDX-License-Identifier: Apache-2.0
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <baremetal/sph.h>

#define SPH_T_PI 3.14159265358979323846264338327950288

static int g_failures = 0;

#define CHECK(cond)                                                            \
    do {                                                                       \
        if (!(cond)) {                                                         \
            fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);    \
            __atomic_fetch_add(&g_failures, 1, __ATOMIC_RELAXED);              \
        }                                                                      \
    } while (0)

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

static double rel_l2_f32_vs_f64(const float *got, const double *ref, size_t n)
{
    double e2 = 0.0, r2 = 0.0;
    for (size_t i = 0u; i < n; i++) {
        if (!isfinite(got[i]) || !isfinite(ref[i])) return INFINITY;
        double d = (double)got[i] - ref[i];
        e2 += d * d;
        r2 += ref[i] * ref[i];
    }
    return sqrt(e2) / (sqrt(r2) + 1.0e-12);
}

static double rel_l2_f32_vs_f32(const float *a, const float *b, size_t n)
{
    double e2 = 0.0, r2 = 0.0;
    for (size_t i = 0u; i < n; i++) {
        if (!isfinite(a[i]) || !isfinite(b[i])) return INFINITY;
        double d = (double)a[i] - (double)b[i];
        e2 += d * d;
        r2 += (double)b[i] * (double)b[i];
    }
    return sqrt(e2) / (sqrt(r2) + 1.0e-12);
}

// ---------------------------------------------------------------------------
// Pure-Double O(N^2) Brute-Force Reference Implementations
// ---------------------------------------------------------------------------

static double ref_w_f64(double r, double h, bm_sph_kernel k)
{
    double q = r / h;
    if (q >= 1.0) return 0.0;
    double h3 = h * h * h;
    if (k == BM_SPH_KERNEL_WENDLAND_C2) {
        double s = 21.0 / (2.0 * SPH_T_PI * h3);
        double omq = 1.0 - q;
        double omq2 = omq * omq;
        return s * omq2 * omq2 * (4.0 * q + 1.0);
    }
    double s = 8.0 / (SPH_T_PI * h3);
    if (q <= 0.5) return s * (6.0 * q * q * (q - 1.0) + 1.0);
    double omq = 1.0 - q;
    return s * 2.0 * omq * omq * omq;
}

static double ref_dw_over_r_f64(double r, double h, bm_sph_kernel k)
{
    double q = r / h;
    if (q >= 1.0) return 0.0;
    double h2 = h * h;
    double h5 = h2 * h2 * h;
    if (k == BM_SPH_KERNEL_WENDLAND_C2) {
        double gs = -210.0 / (SPH_T_PI * h5);
        double omq = 1.0 - q;
        return gs * omq * omq * omq;
    }
    double gs = 48.0 / (SPH_T_PI * h5);
    if (q <= 0.5) return gs * (3.0 * q - 2.0);
    double omq = 1.0 - q;
    return -gs * ((omq * omq) / q);
}

static double ref_akinci_c_f64(double r, double h)
{
    double q = r / h;
    if (q <= 0.0 || q >= 1.0) return 0.0;
    double s = 32.0 / (SPH_T_PI * h * h * h);
    double omq = 1.0 - q;
    double t = (omq * omq * omq) * (q * q * q);
    if (q <= 0.5) return s * (2.0 * t - 1.0 / 64.0);
    return s * t;
}

static void ref_density_pressure_f64(const float *pm, uint32_t n, double h,
                                     bm_sph_kernel k, double rho0, double cs,
                                     double gamma, int allow_neg,
                                     double *rho_out, double *pres_out)
{
    double B = (rho0 * cs * cs) / gamma;
    for (uint32_t i = 0u; i < n; i++) {
        double px = pm[4u * i], py = pm[4u * i + 1u], pz = pm[4u * i + 2u];
        double acc = 0.0;
        for (uint32_t j = 0u; j < n; j++) {
            double dx = px - pm[4u * j];
            double dy = py - pm[4u * j + 1u];
            double dz = pz - pm[4u * j + 2u];
            double r = sqrt(dx * dx + dy * dy + dz * dz);
            if (r < h) acc += (double)pm[4u * j + 3u] * ref_w_f64(r, h, k);
        }
        rho_out[i] = acc;
        if (pres_out != NULL) {
            double p = (B != 0.0) ? B * (pow(fmax(0.0, acc / rho0), gamma) - 1.0)
                                  : 0.0;
            if (!allow_neg && p < 0.0) p = 0.0;
            pres_out[i] = p;
        }
    }
}

static void ref_forces_f64(const float *pm, const float *vel, const double *rho,
                           const double *pres, uint32_t n, double h,
                           bm_sph_kernel k, double rho0, double cs, double visc,
                           double alpha_v, double st, double gx, double gy,
                           double gz, double *acc_out)
{
    double *nrm = NULL;
    if (st > 0.0) {
        nrm = (double *)calloc((size_t)n * 3u, sizeof(double));
        for (uint32_t i = 0u; i < n; i++) {
            double px = pm[4u * i], py = pm[4u * i + 1u], pz = pm[4u * i + 2u];
            double nx = 0.0, ny = 0.0, nz = 0.0;
            for (uint32_t j = 0u; j < n; j++) {
                double dx = px - pm[4u * j];
                double dy = py - pm[4u * j + 1u];
                double dz = pz - pm[4u * j + 2u];
                double r2 = dx * dx + dy * dy + dz * dz;
                if (r2 > 0.0 && r2 < h * h) {
                    double dw = ref_dw_over_r_f64(sqrt(r2), h, k);
                    double fac = ((double)pm[4u * j + 3u] / rho[j]) * dw;
                    nx += fac * dx;
                    ny += fac * dy;
                    nz += fac * dz;
                }
            }
            nrm[3u * i + 0u] = h * nx;
            nrm[3u * i + 1u] = h * ny;
            nrm[3u * i + 2u] = h * nz;
        }
    }
    double eps_v = 0.01 * h * h;
    for (uint32_t i = 0u; i < n; i++) {
        double px = pm[4u * i], py = pm[4u * i + 1u], pz = pm[4u * i + 2u];
        double mi = pm[4u * i + 3u];
        double vx = vel[4u * i], vy = vel[4u * i + 1u], vz = vel[4u * i + 2u];
        double ri = rho[i];
        double pr2_i = (pres != NULL) ? (pres[i] / (ri * ri)) : 0.0;
        double ax = gx, ay = gy, az = gz;
        for (uint32_t j = 0u; j < n; j++) {
            double dx = px - pm[4u * j];
            double dy = py - pm[4u * j + 1u];
            double dz = pz - pm[4u * j + 2u];
            double r2 = dx * dx + dy * dy + dz * dz;
            if (r2 > 0.0 && r2 < h * h) {
                double r = sqrt(r2);
                double rj = rho[j];
                double mj = pm[4u * j + 3u];
                double dw = ref_dw_over_r_f64(r, h, k);
                double radial = 0.0;
                if (pres != NULL) {
                    radial -= mj * (pr2_i + pres[j] / (rj * rj)) * dw;
                }
                double dvx = vx - vel[4u * j];
                double dvy = vy - vel[4u * j + 1u];
                double dvz = vz - vel[4u * j + 2u];
                if (visc > 0.0) {
                    double vf = visc * mj * (1.0 / ri + 1.0 / rj) *
                                ((r2 * dw) / (r2 + eps_v));
                    ax += vf * dvx;
                    ay += vf * dvy;
                    az += vf * dvz;
                }
                if (alpha_v > 0.0) {
                    double vr = dvx * dx + dvy * dy + dvz * dz;
                    if (vr < 0.0) {
                        double rb = 0.5 * (ri + rj);
                        double pi_ij = -(alpha_v * cs * h * vr) /
                                       (rb * (r2 + eps_v));
                        radial -= mj * pi_ij * dw;
                    }
                }
                if (st > 0.0) {
                    double kij = (2.0 * rho0) / (ri + rj);
                    radial -= (kij * st * mj * ref_akinci_c_f64(r, h)) / r;
                    double mfac = (2.0 * mj) / (mi + mj);
                    double cf = -kij * st * mfac;
                    ax += cf * (nrm[3u * i + 0u] - nrm[3u * j + 0u]);
                    ay += cf * (nrm[3u * i + 1u] - nrm[3u * j + 1u]);
                    az += cf * (nrm[3u * i + 2u] - nrm[3u * j + 2u]);
                }
                ax += radial * dx;
                ay += radial * dy;
                az += radial * dz;
            }
        }
        acc_out[4u * i + 0u] = ax;
        acc_out[4u * i + 1u] = ay;
        acc_out[4u * i + 2u] = az;
        acc_out[4u * i + 3u] = 0.0;
    }
    free(nrm);
}

static void ref_apply_bounds_f64(double *px, double *py, double *pz, double *vx,
                                 double *vy, double *vz,
                                 const bm_sph_bounds *b)
{
    double e = b->restitution, damp = 1.0 - b->wall_friction;
    if (*px < b->min_x) {
        *px = b->min_x;
        if (*vx < 0.0) *vx = -e * (*vx);
        *vy *= damp;
        *vz *= damp;
    } else if (*px > b->max_x) {
        *px = b->max_x;
        if (*vx > 0.0) *vx = -e * (*vx);
        *vy *= damp;
        *vz *= damp;
    }
    if (*py < b->min_y) {
        *py = b->min_y;
        if (*vy < 0.0) *vy = -e * (*vy);
        *vx *= damp;
        *vz *= damp;
    } else if (*py > b->max_y) {
        *py = b->max_y;
        if (*vy > 0.0) *vy = -e * (*vy);
        *vx *= damp;
        *vz *= damp;
    }
    if (*pz < b->min_z) {
        *pz = b->min_z;
        if (*vz < 0.0) *vz = -e * (*vz);
        *vx *= damp;
        *vy *= damp;
    } else if (*pz > b->max_z) {
        *pz = b->max_z;
        if (*vz > 0.0) *vz = -e * (*vz);
        *vx *= damp;
        *vy *= damp;
    }
    if (b->sphere_radius > 0.0f) {
        double dx = *px - b->sphere_x, dy = *py - b->sphere_y,
               dz = *pz - b->sphere_z;
        double d2 = dx * dx + dy * dy + dz * dz;
        double sr = b->sphere_radius;
        if (d2 < sr * sr) {
            double nx = 0.0, ny = 1.0, nz = 0.0;
            if (d2 > 1e-20) {
                double invd = 1.0 / sqrt(d2);
                nx = dx * invd;
                ny = dy * invd;
                nz = dz * invd;
            }
            *px = b->sphere_x + sr * nx;
            *py = b->sphere_y + sr * ny;
            *pz = b->sphere_z + sr * nz;
            double vn = (*vx) * nx + (*vy) * ny + (*vz) * nz;
            if (vn < 0.0) {
                double vtx = *vx - vn * nx, vty = *vy - vn * ny,
                       vtz = *vz - vn * nz;
                *vx = (-e * vn) * nx + damp * vtx;
                *vy = (-e * vn) * ny + damp * vty;
                *vz = (-e * vn) * nz + damp * vtz;
            }
        }
    }
    double pn2 = (double)b->plane_nx * b->plane_nx +
                 (double)b->plane_ny * b->plane_ny +
                 (double)b->plane_nz * b->plane_nz;
    if (pn2 > 0.0) {
        double inv = 1.0 / sqrt(pn2);
        double pnx = b->plane_nx * inv, pny = b->plane_ny * inv,
               pnz = b->plane_nz * inv, pd = b->plane_d * inv;
        double dist = pnx * (*px) + pny * (*py) + pnz * (*pz) + pd;
        if (dist < 0.0) {
            *px -= dist * pnx;
            *py -= dist * pny;
            *pz -= dist * pnz;
            double vn = (*vx) * pnx + (*vy) * pny + (*vz) * pnz;
            if (vn < 0.0) {
                double vtx = *vx - vn * pnx, vty = *vy - vn * pny,
                       vtz = *vz - vn * pnz;
                *vx = (-e * vn) * pnx + damp * vtx;
                *vy = (-e * vn) * pny + damp * vty;
                *vz = (-e * vn) * pnz + damp * vtz;
            }
        }
    }
}

static void ref_wcsph_f64(const float *pos_in, const float *vel_in,
                          const bm_sph_wcsph_params *p, double *pos_out,
                          double *vel_out, double *rho_out)
{
    uint32_t n = p->n;
    double *pos = (double *)malloc((size_t)n * 4u * sizeof(double));
    double *vel = (double *)malloc((size_t)n * 4u * sizeof(double));
    float *pos_f = (float *)malloc((size_t)n * 4u * sizeof(float));
    float *vel_f = (float *)malloc((size_t)n * 4u * sizeof(float));
    double *rho = (double *)malloc((size_t)n * sizeof(double));
    double *pres = (double *)malloc((size_t)n * sizeof(double));
    double *acc = (double *)malloc((size_t)n * 4u * sizeof(double));
    for (uint32_t i = 0u; i < n * 4u; i++) {
        pos[i] = pos_in[i];
        vel[i] = vel_in[i];
    }
    double gamma = p->gamma == 0.0f ? 7.0 : (double)p->gamma;
    int allow_neg = (p->flags & BM_SPH_FLAG_ALLOW_NEG_PRESSURE) != 0u;
    for (uint32_t sub = 0u; sub < p->n_substeps; sub++) {
        for (uint32_t i = 0u; i < n * 4u; i++) {
            pos_f[i] = (float)pos[i];
            vel_f[i] = (float)vel[i];
        }
        ref_density_pressure_f64(pos_f, n, p->h, p->kernel, p->rest_density,
                                 p->sound_speed, gamma, allow_neg, rho, pres);
        ref_forces_f64(pos_f, vel_f, rho, pres, n, p->h, p->kernel,
                       p->rest_density, p->sound_speed, p->viscosity,
                       p->alpha_visc, p->surface_tension, p->gx, p->gy, p->gz,
                       acc);
        for (uint32_t i = 0u; i < n; i++) {
            double vx = vel[4u * i + 0u] + (double)p->dt * acc[4u * i + 0u];
            double vy = vel[4u * i + 1u] + (double)p->dt * acc[4u * i + 1u];
            double vz = vel[4u * i + 2u] + (double)p->dt * acc[4u * i + 2u];
            double px = pos[4u * i + 0u] + (double)p->dt * vx;
            double py = pos[4u * i + 1u] + (double)p->dt * vy;
            double pz = pos[4u * i + 2u] + (double)p->dt * vz;
            ref_apply_bounds_f64(&px, &py, &pz, &vx, &vy, &vz, &p->bounds);
            pos[4u * i + 0u] = px;
            pos[4u * i + 1u] = py;
            pos[4u * i + 2u] = pz;
            vel[4u * i + 0u] = vx;
            vel[4u * i + 1u] = vy;
            vel[4u * i + 2u] = vz;
            vel[4u * i + 3u] = 0.0;
        }
    }
    memcpy(pos_out, pos, (size_t)n * 4u * sizeof(double));
    memcpy(vel_out, vel, (size_t)n * 4u * sizeof(double));
    if (rho_out != NULL) memcpy(rho_out, rho, (size_t)n * sizeof(double));
    free(pos);
    free(vel);
    free(pos_f);
    free(vel_f);
    free(rho);
    free(pres);
    free(acc);
}

static void ref_dfsph_da_f64(const double *pos, uint32_t n, double h,
                             bm_sph_kernel k, double rho0, double *rho,
                             double *inv_d)
{
    double rh = rho0 / h;
    double eps_a = 1.0e-6 * rh * rh;
    for (uint32_t i = 0u; i < n; i++) {
        double px = pos[4u * i], py = pos[4u * i + 1u], pz = pos[4u * i + 2u],
               mi = pos[4u * i + 3u];
        double r_acc = 0.0, gx = 0.0, gy = 0.0, gz = 0.0, sum2 = 0.0;
        for (uint32_t j = 0u; j < n; j++) {
            double dx = px - pos[4u * j], dy = py - pos[4u * j + 1u],
                   dz = pz - pos[4u * j + 2u];
            double r2 = dx * dx + dy * dy + dz * dz;
            if (r2 < h * h) {
                double r = sqrt(r2);
                double mj = pos[4u * j + 3u];
                r_acc += mj * ref_w_f64(r, h, k);
                if (r2 > 0.0) {
                    double dw = ref_dw_over_r_f64(r, h, k);
                    gx += mj * dw * dx;
                    gy += mj * dw * dy;
                    gz += mj * dw * dz;
                    sum2 += mi * mj * (dw * dw * r2);
                }
            }
        }
        double D = gx * gx + gy * gy + gz * gz + sum2;
        rho[i] = r_acc;
        inv_d[i] = (D > eps_a) ? (1.0 / D) : 0.0;
    }
}

static void ref_dfsph_jacobi_f64(const double *pos, double *vel,
                                 const double *rho, const double *inv_d,
                                 uint32_t n, double h, bm_sph_kernel k,
                                 double dt, double rho0, double omega,
                                 double eta, uint32_t max_it, int div_mode,
                                 int fixed_it, uint32_t *it_out, int *cv_out,
                                 double *err_out)
{
    double *kv = (double *)malloc((size_t)n * sizeof(double));
    uint32_t done = 0u;
    int conv = 0;
    double mx = 0.0;
    for (uint32_t it = 0u; it < max_it; it++) {
        mx = 0.0;
        for (uint32_t i = 0u; i < n; i++) {
            double px = pos[4u * i], py = pos[4u * i + 1u],
                   pz = pos[4u * i + 2u];
            double vx = vel[4u * i], vy = vel[4u * i + 1u],
                   vz = vel[4u * i + 2u];
            double dr = 0.0;
            for (uint32_t j = 0u; j < n; j++) {
                double dx = px - pos[4u * j], dy = py - pos[4u * j + 1u],
                       dz = pz - pos[4u * j + 2u];
                double r2 = dx * dx + dy * dy + dz * dz;
                if (r2 > 0.0 && r2 < h * h) {
                    double dw = ref_dw_over_r_f64(sqrt(r2), h, k);
                    double dvx = vx - vel[4u * j], dvy = vy - vel[4u * j + 1u],
                           dvz = vz - vel[4u * j + 2u];
                    dr += pos[4u * j + 3u] * dw * (dvx * dx + dvy * dy + dvz * dz);
                }
            }
            double re, ki;
            if (!div_mode) {
                double er = fmax(0.0, rho[i] + dt * dr - rho0);
                re = er / rho0;
                ki = omega * (er / (dt * dt)) * inv_d[i];
            } else {
                double er = fmax(0.0, dr);
                re = (dt * er) / rho0;
                ki = omega * (er / dt) * inv_d[i];
            }
            if (re > mx) mx = re;
            kv[i] = ki;
        }
        if (!fixed_it && mx <= eta) {
            conv = 1;
            break;
        }
        for (uint32_t i = 0u; i < n; i++) {
            double px = pos[4u * i], py = pos[4u * i + 1u],
                   pz = pos[4u * i + 2u];
            double ax = 0.0, ay = 0.0, az = 0.0;
            for (uint32_t j = 0u; j < n; j++) {
                double ksum = kv[i] + kv[j];
                if (ksum == 0.0) continue;
                double dx = px - pos[4u * j], dy = py - pos[4u * j + 1u],
                       dz = pz - pos[4u * j + 2u];
                double r2 = dx * dx + dy * dy + dz * dz;
                if (r2 > 0.0 && r2 < h * h) {
                    double dw = ref_dw_over_r_f64(sqrt(r2), h, k);
                    double f = pos[4u * j + 3u] * ksum * dw;
                    ax += f * dx;
                    ay += f * dy;
                    az += f * dz;
                }
            }
            vel[4u * i + 0u] -= dt * ax;
            vel[4u * i + 1u] -= dt * ay;
            vel[4u * i + 2u] -= dt * az;
        }
        done++;
    }
    if (!conv) {
        mx = 0.0;
        for (uint32_t i = 0u; i < n; i++) {
            double px = pos[4u * i], py = pos[4u * i + 1u],
                   pz = pos[4u * i + 2u];
            double vx = vel[4u * i], vy = vel[4u * i + 1u],
                   vz = vel[4u * i + 2u];
            double dr = 0.0;
            for (uint32_t j = 0u; j < n; j++) {
                double dx = px - pos[4u * j], dy = py - pos[4u * j + 1u],
                       dz = pz - pos[4u * j + 2u];
                double r2 = dx * dx + dy * dy + dz * dz;
                if (r2 > 0.0 && r2 < h * h) {
                    double dw = ref_dw_over_r_f64(sqrt(r2), h, k);
                    dr += pos[4u * j + 3u] * dw *
                          ((vx - vel[4u * j]) * dx +
                           (vy - vel[4u * j + 1u]) * dy +
                           (vz - vel[4u * j + 2u]) * dz);
                }
            }
            double re = !div_mode ? fmax(0.0, rho[i] + dt * dr - rho0) / rho0
                                  : (dt * fmax(0.0, dr)) / rho0;
            if (re > mx) mx = re;
        }
        if (mx <= eta) conv = 1;
    }
    free(kv);
    *it_out = done;
    *cv_out = conv;
    *err_out = mx;
}

static void ref_dfsph_f64(const float *pos_in, const float *vel_in,
                          const bm_sph_dfsph_params *p, double *pos_out,
                          double *vel_out, double *rho_out)
{
    uint32_t n = p->n;
    double *pos = (double *)malloc((size_t)n * 4u * sizeof(double));
    double *vel = (double *)malloc((size_t)n * 4u * sizeof(double));
    float *pos_f = (float *)malloc((size_t)n * 4u * sizeof(float));
    float *vel_f = (float *)malloc((size_t)n * 4u * sizeof(float));
    double *rho = (double *)malloc((size_t)n * sizeof(double));
    double *inv_d = (double *)malloc((size_t)n * sizeof(double));
    double *acc = (double *)malloc((size_t)n * 4u * sizeof(double));
    for (uint32_t i = 0u; i < n * 4u; i++) {
        pos[i] = pos_in[i];
        vel[i] = vel_in[i];
    }
    double omega = p->omega == 0.0f ? 0.5 : p->omega;
    double eta_d = p->eta_density == 0.0f ? 1.0e-3 : p->eta_density;
    double eta_v = p->eta_div == 0.0f ? 1.0e-3 : p->eta_div;
    uint32_t mdi = p->max_dens_iters == 0u ? 20u : p->max_dens_iters;
    uint32_t mvi = p->max_div_iters == 0u ? 15u : p->max_div_iters;
    int fix = (p->flags & BM_SPH_FLAG_DFSPH_FIXED_ITERS) != 0u;
    for (uint32_t sub = 0u; sub < p->n_substeps; sub++) {
        ref_dfsph_da_f64(pos, n, p->h, p->kernel, p->rest_density, rho, inv_d);
        for (uint32_t i = 0u; i < n * 4u; i++) {
            pos_f[i] = (float)pos[i];
            vel_f[i] = (float)vel[i];
        }
        ref_forces_f64(pos_f, vel_f, rho, NULL, n, p->h, p->kernel,
                       p->rest_density, 0.0, p->viscosity, 0.0,
                       p->surface_tension, p->gx, p->gy, p->gz, acc);
        for (uint32_t i = 0u; i < n; i++) {
            vel[4u * i + 0u] += (double)p->dt * acc[4u * i + 0u];
            vel[4u * i + 1u] += (double)p->dt * acc[4u * i + 1u];
            vel[4u * i + 2u] += (double)p->dt * acc[4u * i + 2u];
        }
        uint32_t it_tmp = 0u;
        int cv_tmp = 0;
        double er_tmp = 0.0;
        ref_dfsph_jacobi_f64(pos, vel, rho, inv_d, n, p->h, p->kernel, p->dt,
                             p->rest_density, omega, eta_d, mdi, 0, fix,
                             &it_tmp, &cv_tmp, &er_tmp);
        for (uint32_t i = 0u; i < n; i++) {
            double px = pos[4u * i + 0u] + (double)p->dt * vel[4u * i + 0u];
            double py = pos[4u * i + 1u] + (double)p->dt * vel[4u * i + 1u];
            double pz = pos[4u * i + 2u] + (double)p->dt * vel[4u * i + 2u];
            ref_apply_bounds_f64(&px, &py, &pz, &vel[4u * i + 0u],
                                 &vel[4u * i + 1u], &vel[4u * i + 2u],
                                 &p->bounds);
            pos[4u * i + 0u] = px;
            pos[4u * i + 1u] = py;
            pos[4u * i + 2u] = pz;
        }
        ref_dfsph_da_f64(pos, n, p->h, p->kernel, p->rest_density, rho, inv_d);
        ref_dfsph_jacobi_f64(pos, vel, rho, inv_d, n, p->h, p->kernel, p->dt,
                             p->rest_density, omega, eta_v, mvi, 1, fix,
                             &it_tmp, &cv_tmp, &er_tmp);
    }
    memcpy(pos_out, pos, (size_t)n * 4u * sizeof(double));
    memcpy(vel_out, vel, (size_t)n * 4u * sizeof(double));
    if (rho_out != NULL) memcpy(rho_out, rho, (size_t)n * sizeof(double));
    free(pos);
    free(vel);
    free(pos_f);
    free(vel_f);
    free(rho);
    free(inv_d);
    free(acc);
}

static void ref_query_f64(const float *pm, const float *rho, const float *ain,
                          uint32_t n, uint32_t K, double h, bm_sph_kernel k,
                          bm_sph_query_mode mode, double xeps, double *aout,
                          uint32_t *ncnt_out)
{
    for (uint32_t i = 0u; i < n; i++) {
        double px = pm[4u * i], py = pm[4u * i + 1u], pz = pm[4u * i + 2u];
        double ri = rho[i];
        double w_sum = 0.0;
        uint32_t nc = 0u;
        for (uint32_t c = 0u; c < K; c++) aout[(size_t)i * K + c] = 0.0;
        for (uint32_t j = 0u; j < n; j++) {
            double dx = px - pm[4u * j], dy = py - pm[4u * j + 1u],
                   dz = pz - pm[4u * j + 2u];
            double r2 = dx * dx + dy * dy + dz * dz;
            if (r2 >= h * h) continue;
            nc++;
            if (mode == BM_SPH_QUERY_XSPH && j == i) continue;
            double w = ref_w_f64(sqrt(r2), h, k);
            double mj = pm[4u * j + 3u], rj = rho[j];
            if (mode == BM_SPH_QUERY_XSPH) {
                double f = xeps * ((2.0 * mj) / (ri + rj)) * w;
                for (uint32_t c = 0u; c < K; c++) {
                    aout[(size_t)i * K + c] +=
                        f * ((double)ain[(size_t)j * K + c] -
                             (double)ain[(size_t)i * K + c]);
                }
            } else {
                double f = (mj / rj) * w;
                w_sum += f;
                for (uint32_t c = 0u; c < K; c++) {
                    aout[(size_t)i * K + c] +=
                        f * (double)ain[(size_t)j * K + c];
                }
            }
        }
        if (mode == BM_SPH_QUERY_XSPH) {
            for (uint32_t c = 0u; c < K; c++) {
                aout[(size_t)i * K + c] += (double)ain[(size_t)i * K + c];
            }
        } else if (mode == BM_SPH_QUERY_SHEPARD) {
            double iw = w_sum > 0.0 ? 1.0 / w_sum : 0.0;
            for (uint32_t c = 0u; c < K; c++) aout[(size_t)i * K + c] *= iw;
        }
        if (ncnt_out != NULL) ncnt_out[i] = nc;
    }
}

static void make_fluid_block(uint32_t nx_p, uint32_t ny_p, uint32_t nz_p,
                             float dx, float mass, float jitter,
                             uint64_t *seed, float *pos_out, float *vel_out)
{
    uint32_t idx = 0u;
    for (uint32_t z = 0u; z < nz_p; z++) {
        for (uint32_t y = 0u; y < ny_p; y++) {
            for (uint32_t x = 0u; x < nx_p; x++) {
                pos_out[4u * idx + 0u] =
                    (0.5f + (float)x) * dx + jitter * (float)rng_sym(seed);
                pos_out[4u * idx + 1u] =
                    (0.5f + (float)y) * dx + jitter * (float)rng_sym(seed);
                pos_out[4u * idx + 2u] =
                    (0.5f + (float)z) * dx + jitter * (float)rng_sym(seed);
                pos_out[4u * idx + 3u] = mass;
                if (vel_out != NULL) {
                    vel_out[4u * idx + 0u] = 0.25f * (float)rng_sym(seed);
                    vel_out[4u * idx + 1u] = 0.25f * (float)rng_sym(seed);
                    vel_out[4u * idx + 2u] = 0.25f * (float)rng_sym(seed);
                    vel_out[4u * idx + 3u] = 0.0f;
                }
                idx++;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Non-HW CPU Tests
// ---------------------------------------------------------------------------

static void test_validation_and_helpers(void)
{
    // 1. Morton 3D encode/decode roundtrip across boundaries & random coords
    uint32_t corners[4] = {0u, 1u, 511u, 1023u};
    for (int ix = 0; ix < 4; ix++) {
        for (int iy = 0; iy < 4; iy++) {
            for (int iz = 0; iz < 4; iz++) {
                uint32_t c = bm_sph_morton3d_encode(corners[ix], corners[iy],
                                                    corners[iz]);
                uint32_t rx = 0u, ry = 0u, rz = 0u;
                bm_sph_morton3d_decode(c, &rx, &ry, &rz);
                CHECK(rx == corners[ix] && ry == corners[iy] &&
                      rz == corners[iz]);
                CHECK(c < (1u << 30));
            }
        }
    }

    // 2. Kernel partition of unity (integral 4*pi*r^2*W(r,h) dr == 1) & dW/dr
    for (int kk = 0; kk < 2; kk++) {
        bm_sph_kernel kern =
            kk == 0 ? BM_SPH_KERNEL_WENDLAND_C2 : BM_SPH_KERNEL_CUBIC_SPLINE;
        const float h = 0.2f;
        const int M = 20000;
        const double dr = (double)h / (double)M;
        double sum = 0.0;
        for (int i = 0; i < M; i++) {
            double r = ((double)i + 0.5) * dr;
            double w = (double)bm_sph_kernel_w_f32((float)r, h, kern);
            sum += 4.0 * SPH_T_PI * r * r * w * dr;
        }
        CHECK(fabs(sum - 1.0) < 1.0e-5);
        CHECK(bm_sph_kernel_w_f32(h, h, kern) == 0.0f);
        CHECK(bm_sph_kernel_w_f32(h * 1.5f, h, kern) == 0.0f);
        CHECK(bm_sph_kernel_w_f32(-0.01f, h, kern) == 0.0f);

        // Central finite-difference check of (1/r) dW/dr
        double qs[5] = {0.1, 0.3, 0.49, 0.65, 0.9};
        for (int qi = 0; qi < 5; qi++) {
            double r = qs[qi] * h;
            double eps = 1.0e-4 * h;
            double fd = (ref_w_f64(r + eps, h, kern) -
                         ref_w_f64(r - eps, h, kern)) /
                        (2.0 * eps * r);
            double got =
                (double)bm_sph_kernel_dw_dr_over_r_f32((float)r, h, kern);
            CHECK(fabs(got - fd) / (fabs(fd) + 1.0) < 1.0e-4);
        }
    }

    // 3. Descriptor & parameter error checking
    bm_sph_grid_desc g = {0.0f, 0.0f, 0.0f, 0.1f, 8u, 8u, 8u};
    CHECK(bm_sph_grid_desc_check(NULL) == BM_ERR_ARG);
    CHECK(bm_sph_grid_desc_check(&g) == BM_OK);
    bm_sph_grid_desc gbad = g;
    gbad.nx = 0u;
    CHECK(bm_sph_grid_desc_check(&gbad) == BM_ERR_RANGE);
    gbad = g;
    gbad.nx = BM_SPH_MAX_GRID_AXIS + 1u;
    CHECK(bm_sph_grid_desc_check(&gbad) == BM_ERR_RANGE);
    gbad = g;
    gbad.cell_size = 0.0f;
    CHECK(bm_sph_grid_desc_check(&gbad) == BM_ERR_RANGE);
    gbad = g;
    gbad.origin_x = NAN;
    CHECK(bm_sph_grid_desc_check(&gbad) == BM_ERR_NONFINITE);

    bm_sph_bounds b = {0, 0, 0, 1, 1, 1, 0.5f, 0.1f, 0, 0, 0, 0, 0, 0, 0, 0};
    CHECK(bm_sph_bounds_check(&b) == BM_OK);
    bm_sph_bounds bbad = b;
    bbad.max_x = bbad.min_x;
    CHECK(bm_sph_bounds_check(&bbad) == BM_ERR_RANGE);
    bbad = b;
    bbad.restitution = 1.1f;
    CHECK(bm_sph_bounds_check(&bbad) == BM_ERR_RANGE);
    bbad = b;
    bbad.sphere_radius = -0.1f;
    CHECK(bm_sph_bounds_check(&bbad) == BM_ERR_RANGE);

    bm_sph_density_params dp = {16u,  g,     BM_SPH_KERNEL_WENDLAND_C2, 0.1f,
                                1000.0f, 50.0f, 7.0f, 0u, 0u};
    CHECK(bm_sph_density_params_check(&dp) == BM_OK);
    dp.h = 0.2f; // > cell_size
    CHECK(bm_sph_density_params_check(&dp) == BM_ERR_RANGE);
    dp.h = 1.0e-12f; // subnormal 1/h^5 overflow
    dp.grid.cell_size = 0.0f;
    CHECK(bm_sph_density_params_check(&dp) == BM_ERR_RANGE);
    dp.h = 0.1f;
    dp.flags = 1u << 10;
    CHECK(bm_sph_density_params_check(&dp) == BM_ERR_ARG);

    // 4. CPU error priority: NONFINITE overrides RANGE, bad cell_ranges -> RANGE
    float pos[8] = {0.1f, 0.1f, 0.1f, -1.0f, 0.2f, 0.2f, 0.2f, 1.0f};
    uint32_t cr[16] = {0u};
    cr[0] = 0u;
    cr[1] = 2u;
    float rho[2], pres[2];
    bm_sph_grid_desc g2 = {0, 0, 0, 0.5f, 2u, 2u, 2u};
    bm_sph_density_params dp2 = {2u,      g2,    BM_SPH_KERNEL_WENDLAND_C2,
                                 0.5f,    1000.0f, 50.0f, 7.0f, 0u, 0u};
    CHECK(bm_cpu_sph_density_pressure_f32(pos, cr, rho, pres, &dp2, NULL) ==
          BM_ERR_RANGE);
    pos[4] = NAN; // particle 0 has negative mass (RANGE), particle 1 has NaN
    CHECK(bm_cpu_sph_density_pressure_f32(pos, cr, rho, pres, &dp2, NULL) ==
          BM_ERR_NONFINITE);
    pos[3] = 1.0f;
    pos[4] = 0.2f;
    cr[2] = 3u;
    cr[3] = 1u; // bad range in cell 1
    CHECK(bm_cpu_sph_density_pressure_f32(pos, cr, rho, pres, &dp2, NULL) ==
          BM_ERR_RANGE);
}

static void test_cpu_grid_and_exact_neighbors(void)
{
    uint64_t seed = 0x13601ull;
    const uint32_t N = 513u;
    const float h = 0.15f;
    bm_sph_grid_desc g = {-0.2f, -0.1f, -0.15f, h, 13u, 11u, 9u};
    const uint32_t ncells = g.nx * g.ny * g.nz;

    float *pin = (float *)malloc((size_t)N * 16u);
    float *vin = (float *)malloc((size_t)N * 16u);
    float *pout = (float *)malloc((size_t)N * 16u);
    float *vout = (float *)malloc((size_t)N * 16u);
    uint32_t *oid = (uint32_t *)malloc((size_t)N * 4u);
    uint32_t *cr = (uint32_t *)malloc((size_t)ncells * 8u);
    uint8_t *seen = (uint8_t *)calloc(N, 1u);

    for (uint32_t i = 0u; i < N; i++) {
        // Deliberately include out-of-box clamped particles too
        pin[4u * i + 0u] = -0.35f + 2.3f * (float)rng_u01(&seed);
        pin[4u * i + 1u] = -0.25f + 1.9f * (float)rng_u01(&seed);
        pin[4u * i + 2u] = -0.30f + 1.6f * (float)rng_u01(&seed);
        pin[4u * i + 3u] = 0.5f + (float)rng_u01(&seed);
        vin[4u * i + 0u] = (float)rng_sym(&seed);
        vin[4u * i + 1u] = (float)rng_sym(&seed);
        vin[4u * i + 2u] = (float)rng_sym(&seed);
        vin[4u * i + 3u] = 0.0f;
    }

    bm_sph_build_grid_params bp = {N, g, 0u, 0u};
    bm_sph_info info;
    CHECK(bm_cpu_sph_build_grid_f32(pin, vin, NULL, pout, vout, oid, cr, &bp,
                                    &info) == BM_OK);
    CHECK(info.cpu_items == N);

    // Bijective permutation & exact attribute reorder check
    uint32_t prev_m = 0u;
    for (uint32_t s = 0u; s < N; s++) {
        uint32_t orig = oid[s];
        CHECK(orig < N);
        if (orig < N) {
            CHECK(seen[orig] == 0u);
            seen[orig] = 1u;
            for (int c = 0; c < 4; c++) {
                CHECK(pout[4u * s + c] == pin[4u * orig + c]);
            }
            for (int c = 0; c < 3; c++) {
                CHECK(vout[4u * s + c] == vin[4u * orig + c]);
            }
        }
        uint32_t cx = (uint32_t)fmaxf(
            0.0f, fminf((float)(g.nx - 1u),
                        floorf((pout[4u * s] - g.origin_x) / g.cell_size)));
        uint32_t cy = (uint32_t)fmaxf(
            0.0f, fminf((float)(g.ny - 1u),
                        floorf((pout[4u * s + 1u] - g.origin_y) / g.cell_size)));
        uint32_t cz = (uint32_t)fmaxf(
            0.0f, fminf((float)(g.nz - 1u),
                        floorf((pout[4u * s + 2u] - g.origin_z) / g.cell_size)));
        uint32_t m = bm_sph_morton3d_encode(cx, cy, cz);
        if (s > 0u) CHECK(m >= prev_m);
        prev_m = m;
    }

    // Cell range partition sums to N and 100% exact neighbor recall/precision
    uint32_t cell_sum = 0u;
    for (uint32_t cid = 0u; cid < ncells; cid++) {
        uint32_t s = cr[2u * cid], e = cr[2u * cid + 1u];
        CHECK(s <= e && e <= N);
        cell_sum += (e - s);
    }
    CHECK(cell_sum == N);

    // Verify 100% exact neighbor count vs brute-force O(N^2) double
    float *rho_one = (float *)malloc((size_t)N * 4u);
    float *attr = (float *)malloc((size_t)N * 4u);
    float *aout = (float *)malloc((size_t)N * 4u);
    uint32_t *ncnt = (uint32_t *)malloc((size_t)N * 4u);
    uint32_t *ncnt_ref = (uint32_t *)malloc((size_t)N * 4u);
    double *aout_ref = (double *)malloc((size_t)N * sizeof(double));
    for (uint32_t i = 0u; i < N; i++) {
        rho_one[i] = 1.0f;
        attr[i] = 1.0f;
    }
    bm_sph_query_params qp = {N, 1u, g, BM_SPH_KERNEL_WENDLAND_C2,
                              BM_SPH_QUERY_INTERP, h, 0.0f, 0u, 0u};
    CHECK(bm_cpu_sph_neighbor_query_f32(pout, rho_one, attr, cr, aout, ncnt,
                                        &qp, NULL) == BM_OK);
    ref_query_f64(pout, rho_one, attr, N, 1u, h, BM_SPH_KERNEL_WENDLAND_C2,
                  BM_SPH_QUERY_INTERP, 0.0, aout_ref, ncnt_ref);
    uint32_t nmis = 0u;
    for (uint32_t i = 0u; i < N; i++) {
        if (ncnt[i] != ncnt_ref[i]) nmis++;
    }
    CHECK(nmis == 0u);

    free(pin);
    free(vin);
    free(pout);
    free(vout);
    free(oid);
    free(cr);
    free(seen);
    free(rho_one);
    free(attr);
    free(aout);
    free(ncnt);
    free(ncnt_ref);
    free(aout_ref);
}

static void test_cpu_density_forces_conservation_hydrostatic(void)
{
    uint64_t seed = 0x13602ull;
    const uint32_t N = 512u; // 8 x 8 x 8 block
    const float dx = 0.05f;
    const float h = 2.0f * dx;
    const float rho0 = 1000.0f;
    const float mass = rho0 * dx * dx * dx;
    bm_sph_grid_desc g = {-0.1f, -0.1f, -0.1f, h, 8u, 8u, 8u};
    const uint32_t ncells = g.nx * g.ny * g.nz;

    float *pin = (float *)malloc((size_t)N * 16u);
    float *vin = (float *)malloc((size_t)N * 16u);
    float *ps = (float *)malloc((size_t)N * 16u);
    float *vs = (float *)malloc((size_t)N * 16u);
    uint32_t *oid = (uint32_t *)malloc((size_t)N * 4u);
    uint32_t *cr = (uint32_t *)malloc((size_t)ncells * 8u);
    float *rho = (float *)malloc((size_t)N * 4u);
    float *pres = (float *)malloc((size_t)N * 4u);
    float *acc = (float *)malloc((size_t)N * 16u);
    double *rho_ref = (double *)malloc((size_t)N * sizeof(double));
    double *pres_ref = (double *)malloc((size_t)N * sizeof(double));
    double *acc_ref = (double *)malloc((size_t)N * 4u * sizeof(double));

    make_fluid_block(8u, 8u, 8u, dx, mass, 0.15f * dx, &seed, pin, vin);
    // Give non-uniform masses too to stress unequal-mass Newton 3rd law!
    for (uint32_t i = 0u; i < N; i++) {
        pin[4u * i + 3u] = mass * (0.85f + 0.30f * (float)rng_u01(&seed));
    }

    bm_sph_build_grid_params bp = {N, g, 0u, 0u};
    CHECK(bm_cpu_sph_build_grid_f32(pin, vin, NULL, ps, vs, oid, cr, &bp,
                                    NULL) == BM_OK);

    for (int kk = 0; kk < 2; kk++) {
        bm_sph_kernel kern =
            kk == 0 ? BM_SPH_KERNEL_WENDLAND_C2 : BM_SPH_KERNEL_CUBIC_SPLINE;
        bm_sph_density_params dp = {N, g, kern, h, rho0, 30.0f, 7.0f, 0u, 0u};
        CHECK(bm_cpu_sph_density_pressure_f32(ps, cr, rho, pres, &dp, NULL) ==
              BM_OK);
        ref_density_pressure_f64(ps, N, h, kern, rho0, 30.0, 7.0, 0, rho_ref,
                                 pres_ref);
        CHECK(rel_l2_f32_vs_f64(rho, rho_ref, N) < 1.0e-5);
        CHECK(rel_l2_f32_vs_f64(pres, pres_ref, N) < 1.0e-5);

        // Forces with ALL internal terms active, g = 0: check O(N^2) parity &
        // exact Newton 3rd-law pairwise linear momentum conservation!
        bm_sph_forces_params fp = {N, g, kern, h, rho0, 30.0f, 0.05f, 0.1f,
                                   0.08f, 0.0f, 0.0f, 0.0f, 0u, 0u};
        CHECK(bm_cpu_sph_forces_f32(ps, vs, rho, pres, cr, acc, &fp, NULL) ==
              BM_OK);
        ref_forces_f64(ps, vs, rho_ref, pres_ref, N, h, kern, rho0, 30.0, 0.05,
                       0.1, 0.08, 0.0, 0.0, 0.0, acc_ref);
        double rl = rel_l2_f32_vs_f64(acc, acc_ref, (size_t)N * 4u);
        CHECK(rl < 1.0e-4);

        // Exact momentum conservation: ||sum_i m_i a_i|| / sum_i ||m_i a_i|| < 1e-5
        double sx = 0.0, sy = 0.0, sz = 0.0, mag = 0.0;
        for (uint32_t i = 0u; i < N; i++) {
            double mi = (double)ps[4u * i + 3u];
            double fx = mi * (double)acc[4u * i + 0u];
            double fy = mi * (double)acc[4u * i + 1u];
            double fz = mi * (double)acc[4u * i + 2u];
            sx += fx;
            sy += fy;
            sz += fz;
            mag += sqrt(fx * fx + fy * fy + fz * fz);
        }
        double mom_err = sqrt(sx * sx + sy * sy + sz * sz) / (mag + 1.0e-12);
        CHECK(mom_err < 1.0e-5);

        // Pure viscous dissipation check (p = 0, st = 0, g = 0 => sum m v.a < 0)
        float *pzero = (float *)calloc(N, sizeof(float));
        bm_sph_forces_params fp_v = {N, g, kern, h, rho0, 0.0f, 0.1f, 0.0f,
                                     0.0f, 0.0f, 0.0f, 0.0f, 0u, 0u};
        CHECK(bm_cpu_sph_forces_f32(ps, vs, rho, pzero, cr, acc, &fp_v, NULL) ==
              BM_OK);
        double diss = 0.0;
        for (uint32_t i = 0u; i < N; i++) {
            double mi = ps[4u * i + 3u];
            diss += mi * ((double)vs[4u * i] * acc[4u * i] +
                          (double)vs[4u * i + 1u] * acc[4u * i + 1u] +
                          (double)vs[4u * i + 2u] * acc[4u * i + 2u]);
        }
        CHECK(diss < 0.0);
        free(pzero);
    }

    // Hydrostatic pressure gradient profile in a settled column under gravity
    const uint32_t NH = 6u * 12u * 6u;
    float *hp = (float *)malloc((size_t)NH * 16u);
    float *hv = (float *)calloc((size_t)NH * 4u, sizeof(float));
    float *hpo = (float *)malloc((size_t)NH * 16u);
    float *hvo = (float *)malloc((size_t)NH * 16u);
    float *hrho = (float *)malloc((size_t)NH * 4u);
    uint64_t hseed = 0x555ull;
    make_fluid_block(6u, 12u, 6u, dx, mass, 0.0f, &hseed, hp, NULL);
    bm_sph_grid_desc hg = {-0.05f, -0.05f, -0.05f, h, 8u, 12u, 8u};
    bm_sph_bounds hb = {0.0f, 0.0f, 0.0f, 6.0f * dx, 16.0f * dx, 6.0f * dx,
                        0.1f, 0.05f, 0, 0, 0, 0, 0, 0, 0, 0};
    bm_sph_wcsph_params wp = {NH,   40u,  hg,     hb,    BM_SPH_KERNEL_WENDLAND_C2,
                              h,    5e-4f, rho0,  25.0f, 7.0f,
                              0.08f, 0.2f, 0.0f,  0.0f,  -9.81f,
                              0.0f, 0u,   0u};
    CHECK(bm_cpu_sph_wcsph_step_f32(hp, hv, hpo, hvo, hrho, NULL, &wp, NULL) ==
          BM_OK);
    // Average density near bottom (y < 3*dx) must exceed top (y > 9*dx)
    double rho_bot = 0.0, rho_top = 0.0;
    int c_bot = 0, c_top = 0;
    for (uint32_t i = 0u; i < NH; i++) {
        float y = hpo[4u * i + 1u];
        if (y < 3.0f * dx) {
            rho_bot += hrho[i];
            c_bot++;
        } else if (y > 9.0f * dx) {
            rho_top += hrho[i];
            c_top++;
        }
    }
    CHECK(c_bot > 0 && c_top > 0);
    CHECK(rho_bot / c_bot > rho_top / c_top);

    free(hp);
    free(hv);
    free(hpo);
    free(hvo);
    free(hrho);
    free(pin);
    free(vin);
    free(ps);
    free(vs);
    free(oid);
    free(cr);
    free(rho);
    free(pres);
    free(acc);
    free(rho_ref);
    free(pres_ref);
    free(acc_ref);
}

static void test_cpu_wcsph_dfsph_query_and_tsan(void)
{
    uint64_t seed = 0x13603ull;
    const uint32_t N = 216u; // 6 x 6 x 6
    const float dx = 0.05f;
    const float h = 2.0f * dx;
    const float rho0 = 1000.0f;
    const float mass = rho0 * dx * dx * dx;

    float *pin = (float *)malloc((size_t)N * 16u);
    float *vin = (float *)malloc((size_t)N * 16u);
    float *po = (float *)malloc((size_t)N * 16u);
    float *vo = (float *)malloc((size_t)N * 16u);
    float *ro = (float *)malloc((size_t)N * 4u);
    double *po_ref = (double *)malloc((size_t)N * 4u * sizeof(double));
    double *vo_ref = (double *)malloc((size_t)N * 4u * sizeof(double));
    double *ro_ref = (double *)malloc((size_t)N * sizeof(double));

    // Slightly compressed initial spacing (0.94 * dx) to exercise DFSPH pressure
    make_fluid_block(6u, 6u, 6u, 0.94f * dx, mass, 0.05f * dx, &seed, pin, vin);
    // Shift block cleanly inside tank box
    for (uint32_t i = 0u; i < N; i++) {
        pin[4u * i + 0u] += 0.1f;
        pin[4u * i + 1u] += 0.1f;
        pin[4u * i + 2u] += 0.1f;
    }

    bm_sph_grid_desc g = {0.0f, 0.0f, 0.0f, h, 8u, 8u, 8u};
    bm_sph_bounds b = {0.0f, 0.0f, 0.0f, 0.8f, 0.8f, 0.8f, 0.4f, 0.1f,
                       0.4f, 0.06f, 0.4f, 0.05f, 0.0f, 1.0f, 0.2f, -0.02f};

    // 1. Multi-substep WCSPH vs pure-double reference + mass conservation + in-place
    bm_sph_wcsph_params wp = {N,    4u,    g,     b,     BM_SPH_KERNEL_WENDLAND_C2,
                              h,    5e-4f, rho0,  25.0f, 7.0f,
                              0.02f, 0.05f, 0.02f, 0.0f,  -9.81f,
                              0.0f, 0u,    0u};
    CHECK(bm_cpu_sph_wcsph_step_f32(pin, vin, po, vo, ro, NULL, &wp, NULL) ==
          BM_OK);
    ref_wcsph_f64(pin, vin, &wp, po_ref, vo_ref, ro_ref);
    CHECK(rel_l2_f32_vs_f64(po, po_ref, (size_t)N * 4u) < 1.0e-3);
    CHECK(rel_l2_f32_vs_f64(vo, vo_ref, (size_t)N * 4u) < 1.0e-3);

    double mass_in = 0.0, mass_out = 0.0;
    for (uint32_t i = 0u; i < N; i++) {
        mass_in += pin[4u * i + 3u];
        mass_out += po[4u * i + 3u];
    }
    CHECK(fabs(mass_out - mass_in) < 1.0e-9);

    // Exact in-place parity
    float *pip = (float *)malloc((size_t)N * 16u);
    float *vip = (float *)malloc((size_t)N * 16u);
    memcpy(pip, pin, (size_t)N * 16u);
    memcpy(vip, vin, (size_t)N * 16u);
    CHECK(bm_cpu_sph_wcsph_step_f32(pip, vip, pip, vip, NULL, NULL, &wp, NULL) ==
          BM_OK);
    CHECK(rel_l2_f32_vs_f32(pip, po, (size_t)N * 4u) == 0.0);
    CHECK(rel_l2_f32_vs_f32(vip, vo, (size_t)N * 4u) == 0.0);

    // 2. DFSPH monotonic convergence, incompressibility, & pure-double parity
    double prev_err = 1e9;
    uint32_t it_sweep[4] = {1u, 3u, 8u, 30u};
    for (int si = 0; si < 4; si++) {
        bm_sph_dfsph_params dfp = {N,
                                   1u,
                                   g,
                                   b,
                                   BM_SPH_KERNEL_WENDLAND_C2,
                                   h,
                                   1.0e-3f,
                                   rho0,
                                   0.02f,
                                   0.0f,
                                   0.0f,
                                   -9.81f,
                                   0.0f,
                                   0.5f,
                                   1.0e-3f,
                                   1.0e-3f,
                                   it_sweep[si],
                                   20u,
                                   0u,
                                   0u};
        bm_sph_info dinfo;
        CHECK(bm_cpu_sph_dfsph_step_f32(pin, vin, po, vo, ro, NULL, &dfp,
                                        &dinfo) == BM_OK);
        CHECK(dinfo.max_dens_err <= prev_err + 1.0e-6);
        prev_err = dinfo.max_dens_err;
        if (si == 3) {
            CHECK(dinfo.dens_converged == 1);
            CHECK(dinfo.div_converged == 1);
            CHECK(dinfo.max_dens_err <= 1.0e-3 + 1e-6);
            CHECK(dinfo.max_div_err <= 1.0e-3 + 1e-6);
            ref_dfsph_f64(pin, vin, &dfp, po_ref, vo_ref, ro_ref);
            CHECK(rel_l2_f32_vs_f64(po, po_ref, (size_t)N * 4u) < 1.0e-3);
            CHECK(rel_l2_f32_vs_f64(vo, vo_ref, (size_t)N * 4u) < 1.0e-3);
        }
    }

    // 3. Neighbor Query modes (INTERP, SHEPARD constant-field, XSPH momentum)
    uint32_t ncells = g.nx * g.ny * g.nz;
    float *ps = (float *)malloc((size_t)N * 16u);
    float *vs = (float *)malloc((size_t)N * 16u);
    uint32_t *oid = (uint32_t *)malloc((size_t)N * 4u);
    uint32_t *cr = (uint32_t *)malloc((size_t)ncells * 8u);
    bm_sph_build_grid_params bp = {N, g, 0u, 0u};
    CHECK(bm_cpu_sph_build_grid_f32(pin, vin, NULL, ps, vs, oid, cr, &bp,
                                    NULL) == BM_OK);
    bm_sph_density_params dp = {N, g, BM_SPH_KERNEL_WENDLAND_C2, h, rho0, 20.0f,
                                7.0f, 0u, 0u};
    CHECK(bm_cpu_sph_density_pressure_f32(ps, cr, ro, NULL, &dp, NULL) == BM_OK);

    const uint32_t K = 64u;
    float *ain = (float *)malloc((size_t)N * K * 4u);
    float *aout = (float *)malloc((size_t)N * K * 4u);
    double *aref = (double *)malloc((size_t)N * K * sizeof(double));
    uint32_t *nc = (uint32_t *)malloc((size_t)N * 4u);
    uint32_t *nc_r = (uint32_t *)malloc((size_t)N * 4u);

    // Shepard constant-field reproduction
    for (size_t i = 0u; i < (size_t)N * K; i++) ain[i] = 3.25f;
    bm_sph_query_params qp = {N, K, g, BM_SPH_KERNEL_WENDLAND_C2,
                              BM_SPH_QUERY_SHEPARD, h, 0.0f, 0u, 0u};
    CHECK(bm_cpu_sph_neighbor_query_f32(ps, ro, ain, cr, aout, nc, &qp, NULL) ==
          BM_OK);
    for (size_t i = 0u; i < (size_t)N * K; i++) {
        CHECK(fabsf(aout[i] - 3.25f) < 1.0e-5f);
    }

    // XSPH parity & exact momentum preservation
    for (size_t i = 0u; i < (size_t)N * K; i++) ain[i] = (float)rng_sym(&seed);
    qp.mode = BM_SPH_QUERY_XSPH;
    qp.xsph_eps = 0.05f;
    CHECK(bm_cpu_sph_neighbor_query_f32(ps, ro, ain, cr, aout, nc, &qp, NULL) ==
          BM_OK);
    ref_query_f64(ps, ro, ain, N, K, h, BM_SPH_KERNEL_WENDLAND_C2,
                  BM_SPH_QUERY_XSPH, 0.05, aref, nc_r);
    CHECK(rel_l2_f32_vs_f64(aout, aref, (size_t)N * K) < 1.0e-5);
    for (uint32_t c = 0u; c < 4u; c++) {
        double m0 = 0.0, m1 = 0.0;
        for (uint32_t i = 0u; i < N; i++) {
            m0 += (double)ps[4u * i + 3u] * ain[(size_t)i * K + c];
            m1 += (double)ps[4u * i + 3u] * aout[(size_t)i * K + c];
        }
        CHECK(fabs(m1 - m0) / (fabs(m0) + 1.0) < 1.0e-5);
    }

    free(pin);
    free(vin);
    free(po);
    free(vo);
    free(ro);
    free(po_ref);
    free(vo_ref);
    free(ro_ref);
    free(pip);
    free(vip);
    free(ps);
    free(vs);
    free(oid);
    free(cr);
    free(ain);
    free(aout);
    free(aref);
    free(nc);
    free(nc_r);
}

typedef struct cpu_tsan_arg {
    uint32_t tid;
} cpu_tsan_arg;

static void *cpu_tsan_thread(void *varg)
{
    cpu_tsan_arg *a = (cpu_tsan_arg *)varg;
    uint64_t seed = 0x9900ull + a->tid;
    const uint32_t N = 125u; // 5 x 5 x 5
    const float dx = 0.05f, h = 0.1f, rho0 = 1000.0f;
    const float mass = rho0 * dx * dx * dx;
    bm_sph_grid_desc g = {-0.05f, -0.05f, -0.05f, h, 6u, 6u, 6u};
    bm_sph_bounds b = {0, 0, 0, 0.5f, 0.5f, 0.5f, 0.5f, 0.1f,
                       0, 0, 0, 0,    0,    0,    0,    0};
    uint32_t ncells = g.nx * g.ny * g.nz;

    float *pin = (float *)malloc((size_t)N * 16u);
    float *vin = (float *)malloc((size_t)N * 16u);
    float *po = (float *)malloc((size_t)N * 16u);
    float *vo = (float *)malloc((size_t)N * 16u);
    float *ro = (float *)malloc((size_t)N * 4u);
    float *pr = (float *)malloc((size_t)N * 4u);
    float *ac = (float *)malloc((size_t)N * 16u);
    float *ai = (float *)malloc((size_t)N * 16u * 4u);
    float *ao = (float *)malloc((size_t)N * 16u * 4u);
    uint32_t *oid = (uint32_t *)malloc((size_t)N * 4u);
    uint32_t *cr = (uint32_t *)malloc((size_t)ncells * 8u);
    make_fluid_block(5u, 5u, 5u, dx, mass, 0.05f * dx, &seed, pin, vin);
    for (uint32_t i = 0u; i < N * 16u; i++) ai[i] = (float)rng_sym(&seed);

    for (int rep = 0; rep < 3; rep++) {
        bm_sph_build_grid_params bp = {N, g, 2u, 0u};
        CHECK(bm_cpu_sph_build_grid_f32(pin, vin, NULL, po, vo, oid, cr, &bp,
                                        NULL) == BM_OK);
        bm_sph_density_params dp = {N, g, BM_SPH_KERNEL_WENDLAND_C2, h, rho0,
                                    25.0f, 7.0f, 2u, 0u};
        CHECK(bm_cpu_sph_density_pressure_f32(po, cr, ro, pr, &dp, NULL) ==
              BM_OK);
        bm_sph_forces_params fp = {N, g, BM_SPH_KERNEL_WENDLAND_C2, h, rho0,
                                   25.0f, 0.02f, 0.05f, 0.01f, 0.0f, -9.81f,
                                   0.0f, 2u, 0u};
        CHECK(bm_cpu_sph_forces_f32(po, vo, ro, pr, cr, ac, &fp, NULL) == BM_OK);
        bm_sph_query_params qp = {N, 16u, g, BM_SPH_KERNEL_WENDLAND_C2,
                                  BM_SPH_QUERY_SHEPARD, h, 0.0f, 2u, 0u};
        CHECK(bm_cpu_sph_neighbor_query_f32(po, ro, ai, cr, ao, NULL, &qp,
                                            NULL) == BM_OK);
        bm_sph_wcsph_params wp = {N, 2u, g, b, BM_SPH_KERNEL_WENDLAND_C2, h,
                                  5e-4f, rho0, 25.0f, 7.0f, 0.02f, 0.05f, 0.0f,
                                  0.0f, -9.81f, 0.0f, 2u, 0u};
        CHECK(bm_cpu_sph_wcsph_step_f32(pin, vin, po, vo, ro, NULL, &wp,
                                        NULL) == BM_OK);
        bm_sph_dfsph_params dfp = {N, 1u, g, b, BM_SPH_KERNEL_CUBIC_SPLINE, h,
                                   5e-4f, rho0, 0.02f, 0.0f, 0.0f, -9.81f, 0.0f,
                                   0.5f, 1e-3f, 1e-3f, 8u, 6u, 2u, 0u};
        CHECK(bm_cpu_sph_dfsph_step_f32(pin, vin, po, vo, ro, NULL, &dfp,
                                        NULL) == BM_OK);
    }

    free(pin);
    free(vin);
    free(po);
    free(vo);
    free(ro);
    free(pr);
    free(ac);
    free(ai);
    free(ao);
    free(oid);
    free(cr);
    return NULL;
}

static void test_cpu_4thread_tsan(void)
{
    pthread_t th[4];
    cpu_tsan_arg args[4];
    for (int i = 0; i < 4; i++) {
        args[i].tid = (uint32_t)i;
        CHECK(pthread_create(&th[i], NULL, cpu_tsan_thread, &args[i]) == 0);
    }
    for (int i = 0; i < 4; i++) pthread_join(th[i], NULL);
}

// ---------------------------------------------------------------------------
// Hardware Metal GPU, Composable _encode, & Whole-Machine HETERO Tests
// ---------------------------------------------------------------------------

static id<MTLBuffer> alloc_sh(id<MTLDevice> dev, size_t bytes)
{
    return [dev newBufferWithLength:(bytes > 64u ? bytes : 64u)
                            options:MTLResourceStorageModeShared];
}

static id<MTLBuffer> alloc_pr(id<MTLDevice> dev, size_t bytes)
{
    return [dev newBufferWithLength:(bytes > 64u ? bytes : 64u)
                            options:MTLResourceStorageModePrivate];
}

static void fill_canary_buf(id<MTLBuffer> buf, size_t off, const void *src,
                            size_t len)
{
    uint8_t *p = (uint8_t *)buf.contents;
    memset(p, 0xA5, buf.length);
    if (src != NULL && len > 0u) memcpy(p + off, src, len);
}

static void check_canary_buf(id<MTLBuffer> buf, size_t off, size_t len)
{
    const uint8_t *p = (const uint8_t *)buf.contents;
    for (size_t i = 0u; i < off; i++) CHECK(p[i] == 0xA5u);
    for (size_t i = off + len; i < buf.length; i++) CHECK(p[i] == 0xA5u);
}

static void test_hw_gpu_and_hetero_parity(id<MTLDevice> dev,
                                          id<MTLCommandQueue> q)
{
    bm_gpu_sph *eng_gpu = NULL, *eng_het = NULL, *eng_cpu = NULL,
               *eng_auto = NULL;
    char msg[256] = {0};
    CHECK(bm_gpu_sph_create((__bridge void *)dev, (__bridge void *)q,
                            BM_SPH_GPU, &eng_gpu, msg, sizeof msg) == BM_OK);
    CHECK(bm_gpu_sph_create((__bridge void *)dev, (__bridge void *)q,
                            BM_SPH_HETERO, &eng_het, msg, sizeof msg) == BM_OK);
    CHECK(bm_gpu_sph_create((__bridge void *)dev, (__bridge void *)q,
                            BM_SPH_CPU, &eng_cpu, msg, sizeof msg) == BM_OK);
    CHECK(bm_gpu_sph_create((__bridge void *)dev, (__bridge void *)q,
                            BM_SPH_AUTO, &eng_auto, msg, sizeof msg) == BM_OK);
    if (!eng_gpu || !eng_het || !eng_cpu || !eng_auto) return;

    // 1. Parity across N = 1, odd N = 1009, and N = 4097 (crosses 4096 radix tile!)
    uint32_t sizes[3] = {1u, 1009u, 4097u};
    for (int si = 0; si < 3; si++) {
        uint64_t seed = 0x513600ull + (uint64_t)si;
        const uint32_t N = sizes[si];
        const float dx = 0.05f, h = 0.1f, rho0 = 1000.0f;
        const float mass = rho0 * dx * dx * dx;
        bm_sph_grid_desc g = {0.0f, 0.0f, 0.0f, h, 12u, 10u, 11u};
        bm_sph_bounds b = {0.0f, 0.0f, 0.0f, 1.2f, 1.0f, 1.1f, 0.3f, 0.05f,
                           0.5f, 0.08f, 0.5f, 0.05f, 0.0f, 1.0f, 0.1f, -0.01f};
        const uint32_t ncells = g.nx * g.ny * g.nz;

        id<MTLBuffer> b_pin = alloc_sh(dev, (size_t)N * 16u);
        id<MTLBuffer> b_vin = alloc_sh(dev, (size_t)N * 16u);
        id<MTLBuffer> b_ps = alloc_sh(dev, (size_t)N * 16u);
        id<MTLBuffer> b_vs = alloc_sh(dev, (size_t)N * 16u);
        id<MTLBuffer> b_oid = alloc_sh(dev, (size_t)N * 4u);
        id<MTLBuffer> b_cr = alloc_sh(dev, (size_t)ncells * 8u);
        id<MTLBuffer> b_rho = alloc_sh(dev, (size_t)N * 4u);
        id<MTLBuffer> b_pres = alloc_sh(dev, (size_t)N * 4u);
        id<MTLBuffer> b_acc = alloc_sh(dev, (size_t)N * 16u);
        id<MTLBuffer> b_po = alloc_sh(dev, (size_t)N * 16u);
        id<MTLBuffer> b_vo = alloc_sh(dev, (size_t)N * 16u);

        float *pin = (float *)b_pin.contents;
        float *vin = (float *)b_vin.contents;
        for (uint32_t i = 0u; i < N; i++) {
            pin[4u * i + 0u] = 0.05f + 0.9f * (float)rng_u01(&seed);
            pin[4u * i + 1u] = 0.05f + 0.7f * (float)rng_u01(&seed);
            pin[4u * i + 2u] = 0.05f + 0.8f * (float)rng_u01(&seed);
            pin[4u * i + 3u] = mass * (0.9f + 0.2f * (float)rng_u01(&seed));
            vin[4u * i + 0u] = 0.3f * (float)rng_sym(&seed);
            vin[4u * i + 1u] = 0.3f * (float)rng_sym(&seed);
            vin[4u * i + 2u] = 0.3f * (float)rng_sym(&seed);
            vin[4u * i + 3u] = 0.0f;
        }

        float *c_ps = (float *)malloc((size_t)N * 16u);
        float *c_vs = (float *)malloc((size_t)N * 16u);
        uint32_t *c_oid = (uint32_t *)malloc((size_t)N * 4u);
        uint32_t *c_cr = (uint32_t *)malloc((size_t)ncells * 8u);
        float *c_rho = (float *)malloc((size_t)N * 4u);
        float *c_pres = (float *)malloc((size_t)N * 4u);
        float *c_acc = (float *)malloc((size_t)N * 16u);
        float *c_po = (float *)malloc((size_t)N * 16u);
        float *c_vo = (float *)malloc((size_t)N * 16u);

        // Build grid bit-exact parity GPU vs CPU
        bm_sph_build_grid_params bp = {N, g, 0u, 0u};
        CHECK(bm_cpu_sph_build_grid_f32(pin, vin, NULL, c_ps, c_vs, c_oid, c_cr,
                                        &bp, NULL) == BM_OK);
        bm_sph_info ginfo;
        CHECK(bm_gpu_sph_build_grid_f32(
                  eng_gpu, (__bridge void *)b_pin, (__bridge void *)b_vin, NULL,
                  (__bridge void *)b_ps, (__bridge void *)b_vs,
                  (__bridge void *)b_oid, (__bridge void *)b_cr, &bp,
                  &ginfo) == BM_OK);
        CHECK(memcmp(b_oid.contents, c_oid, (size_t)N * 4u) == 0);
        CHECK(memcmp(b_cr.contents, c_cr, (size_t)ncells * 8u) == 0);
        CHECK(memcmp(b_ps.contents, c_ps, (size_t)N * 16u) == 0);
        CHECK(memcmp(b_vs.contents, c_vs, (size_t)N * 16u) == 0);

        // Density + pressure GPU & HETERO vs CPU (both kernels)
        for (int kk = 0; kk < 2; kk++) {
            bm_sph_kernel kern = kk == 0 ? BM_SPH_KERNEL_WENDLAND_C2
                                         : BM_SPH_KERNEL_CUBIC_SPLINE;
            bm_sph_density_params dp = {N, g, kern, h, rho0, 30.0f, 7.0f, 0u,
                                        0u};
            CHECK(bm_cpu_sph_density_pressure_f32(c_ps, c_cr, c_rho, c_pres,
                                                  &dp, NULL) == BM_OK);
            CHECK(bm_gpu_sph_density_pressure_f32(
                      eng_gpu, (__bridge void *)b_ps, (__bridge void *)b_cr,
                      (__bridge void *)b_rho, (__bridge void *)b_pres, &dp,
                      &ginfo) == BM_OK);
            CHECK(rel_l2_f32_vs_f32((const float *)b_rho.contents, c_rho, N) <
                  1.0e-5);
            CHECK(rel_l2_f32_vs_f32((const float *)b_pres.contents, c_pres, N) <
                  1.0e-5);

            memset(b_rho.contents, 0, (size_t)N * 4u);
            memset(b_pres.contents, 0, (size_t)N * 4u);
            CHECK(bm_gpu_sph_density_pressure_f32(
                      eng_het, (__bridge void *)b_ps, (__bridge void *)b_cr,
                      (__bridge void *)b_rho, (__bridge void *)b_pres, &dp,
                      &ginfo) == BM_OK);
            CHECK(rel_l2_f32_vs_f32((const float *)b_rho.contents, c_rho, N) <
                  1.0e-5);
            CHECK(rel_l2_f32_vs_f32((const float *)b_pres.contents, c_pres, N) <
                  1.0e-5);

            // Forces GPU & HETERO vs CPU (with Akinci surface tension!)
            bm_sph_forces_params fp = {N,     g,     kern,  h,     rho0,
                                       30.0f, 0.03f, 0.08f, 0.04f, 0.0f,
                                       -9.81f, 0.0f, 0u,    0u};
            CHECK(bm_cpu_sph_forces_f32(c_ps, c_vs, c_rho, c_pres, c_cr, c_acc,
                                        &fp, NULL) == BM_OK);
            CHECK(bm_gpu_sph_forces_f32(
                      eng_gpu, (__bridge void *)b_ps, (__bridge void *)b_vs,
                      (__bridge void *)b_rho, (__bridge void *)b_pres,
                      (__bridge void *)b_cr, (__bridge void *)b_acc, &fp,
                      &ginfo) == BM_OK);
            CHECK(rel_l2_f32_vs_f32((const float *)b_acc.contents, c_acc,
                                    (size_t)N * 4u) < 1.0e-4);

            memset(b_acc.contents, 0, (size_t)N * 16u);
            CHECK(bm_gpu_sph_forces_f32(
                      eng_het, (__bridge void *)b_ps, (__bridge void *)b_vs,
                      (__bridge void *)b_rho, (__bridge void *)b_pres,
                      (__bridge void *)b_cr, (__bridge void *)b_acc, &fp,
                      &ginfo) == BM_OK);
            CHECK(rel_l2_f32_vs_f32((const float *)b_acc.contents, c_acc,
                                    (size_t)N * 4u) < 1.0e-4);
        }

        // WCSPH 2-substep GPU vs CPU
        bm_sph_wcsph_params wp = {N,    2u,    g,     b,     BM_SPH_KERNEL_WENDLAND_C2,
                                  h,    5e-4f, rho0,  25.0f, 7.0f,
                                  0.02f, 0.05f, 0.02f, 0.0f,  -9.81f,
                                  0.0f, 0u,    0u};
        CHECK(bm_cpu_sph_wcsph_step_f32(pin, vin, c_po, c_vo, c_rho, NULL, &wp,
                                        NULL) == BM_OK);
        CHECK(bm_gpu_sph_wcsph_step_f32(
                  eng_gpu, (__bridge void *)b_pin, (__bridge void *)b_vin,
                  (__bridge void *)b_po, (__bridge void *)b_vo,
                  (__bridge void *)b_rho, NULL, &wp, &ginfo) == BM_OK);
        CHECK(rel_l2_f32_vs_f32((const float *)b_po.contents, c_po,
                                (size_t)N * 4u) < 1.0e-4);
        CHECK(rel_l2_f32_vs_f32((const float *)b_vo.contents, c_vo,
                                (size_t)N * 4u) < 1.0e-4);

        // DFSPH early-exit & exact iteration/convergence parity GPU vs CPU
        bm_sph_dfsph_params dfp = {N,      1u,     g,     b,
                                   BM_SPH_KERNEL_WENDLAND_C2,
                                   h,      5e-4f,  rho0,  0.02f,
                                   0.0f,   0.0f,   -9.81f, 0.0f,
                                   0.5f,   1e-3f,  1e-3f, 20u,
                                   15u,    0u,     0u};
        bm_sph_info cinfo;
        CHECK(bm_cpu_sph_dfsph_step_f32(pin, vin, c_po, c_vo, c_rho, NULL, &dfp,
                                        &cinfo) == BM_OK);
        CHECK(bm_gpu_sph_dfsph_step_f32(
                  eng_gpu, (__bridge void *)b_pin, (__bridge void *)b_vin,
                  (__bridge void *)b_po, (__bridge void *)b_vo,
                  (__bridge void *)b_rho, NULL, &dfp, &ginfo) == BM_OK);
        CHECK(ginfo.dens_iters == cinfo.dens_iters);
        CHECK(ginfo.div_iters == cinfo.div_iters);
        CHECK(ginfo.dens_converged == cinfo.dens_converged);
        CHECK(ginfo.div_converged == cinfo.div_converged);
        CHECK(fabs(ginfo.max_dens_err - cinfo.max_dens_err) < 1.0e-4);
        CHECK(fabs(ginfo.max_div_err - cinfo.max_div_err) < 1.0e-4);
        CHECK(rel_l2_f32_vs_f32((const float *)b_po.contents, c_po,
                                (size_t)N * 4u) < 1.0e-4);
        CHECK(rel_l2_f32_vs_f32((const float *)b_vo.contents, c_vo,
                                (size_t)N * 4u) < 1.0e-4);

        // Neighbor Query GPU & HETERO vs CPU across K = 3 (small), 64 (sg), 140 (>128)
        uint32_t ks[3] = {3u, 64u, 140u};
        bm_sph_query_mode qmodes[3] = {BM_SPH_QUERY_INTERP,
                                       BM_SPH_QUERY_SHEPARD, BM_SPH_QUERY_XSPH};
        for (int ki = 0; ki < 3; ki++) {
            uint32_t K = ks[ki];
            id<MTLBuffer> b_ai = alloc_sh(dev, (size_t)N * K * 4u);
            id<MTLBuffer> b_ao = alloc_sh(dev, (size_t)N * K * 4u);
            id<MTLBuffer> b_nc = alloc_sh(dev, (size_t)N * 4u);
            float *ai = (float *)b_ai.contents;
            for (size_t j = 0u; j < (size_t)N * K; j++) {
                ai[j] = (float)rng_sym(&seed);
            }
            float *c_ao = (float *)malloc((size_t)N * K * 4u);
            uint32_t *c_nc = (uint32_t *)malloc((size_t)N * 4u);
            bm_sph_query_params qp = {N, K, g, BM_SPH_KERNEL_WENDLAND_C2,
                                      qmodes[ki], h, 0.05f, 0u, 0u};
            CHECK(bm_cpu_sph_neighbor_query_f32(c_ps, c_rho, ai, c_cr, c_ao,
                                                c_nc, &qp, NULL) == BM_OK);
            memcpy(b_rho.contents, c_rho, (size_t)N * 4u);
            CHECK(bm_gpu_sph_neighbor_query_f32(
                      eng_gpu, (__bridge void *)b_ps, (__bridge void *)b_rho,
                      (__bridge void *)b_ai, (__bridge void *)b_cr,
                      (__bridge void *)b_ao, (__bridge void *)b_nc, &qp,
                      &ginfo) == BM_OK);
            CHECK(rel_l2_f32_vs_f32((const float *)b_ao.contents, c_ao,
                                    (size_t)N * K) < 1.0e-5);
            CHECK(memcmp(b_nc.contents, c_nc, (size_t)N * 4u) == 0);

            memset(b_ao.contents, 0, (size_t)N * K * 4u);
            memset(b_nc.contents, 0, (size_t)N * 4u);
            CHECK(bm_gpu_sph_neighbor_query_f32(
                      eng_het, (__bridge void *)b_ps, (__bridge void *)b_rho,
                      (__bridge void *)b_ai, (__bridge void *)b_cr,
                      (__bridge void *)b_ao, (__bridge void *)b_nc, &qp,
                      &ginfo) == BM_OK);
            CHECK(rel_l2_f32_vs_f32((const float *)b_ao.contents, c_ao,
                                    (size_t)N * K) < 1.0e-5);
            CHECK(memcmp(b_nc.contents, c_nc, (size_t)N * 4u) == 0);
            free(c_ao);
            free(c_nc);
        }

        free(c_ps);
        free(c_vs);
        free(c_oid);
        free(c_cr);
        free(c_rho);
        free(c_pres);
        free(c_acc);
        free(c_po);
        free(c_vo);
    }

    // 2. Distinct GPU error codes (NONFINITE=1.0 vs RANGE=2.0) & bad cell_ranges
    {
        const uint32_t N = 64u;
        bm_sph_grid_desc g = {0, 0, 0, 0.2f, 4u, 4u, 4u};
        const uint32_t ncells = 64u;
        id<MTLBuffer> b_pm = alloc_sh(dev, N * 16u);
        id<MTLBuffer> b_cr = alloc_sh(dev, ncells * 8u);
        id<MTLBuffer> b_ro = alloc_sh(dev, N * 4u);
        id<MTLBuffer> b_po = alloc_sh(dev, N * 4u);
        float *pm = (float *)b_pm.contents;
        for (uint32_t i = 0u; i < N; i++) {
            pm[4u * i + 0u] = 0.1f;
            pm[4u * i + 1u] = 0.1f;
            pm[4u * i + 2u] = 0.1f;
            pm[4u * i + 3u] = 1.0f;
        }
        memset(b_cr.contents, 0, ncells * 8u);
        ((uint32_t *)b_cr.contents)[0] = 0u;
        ((uint32_t *)b_cr.contents)[1] = N;
        bm_sph_density_params dp = {N, g, BM_SPH_KERNEL_WENDLAND_C2, 0.2f,
                                    1000.0f, 20.0f, 7.0f, 0u, 0u};

        // Negative mass -> BM_ERR_RANGE on GPU & HETERO
        pm[3] = -0.5f;
        CHECK(bm_gpu_sph_density_pressure_f32(
                  eng_gpu, (__bridge void *)b_pm, (__bridge void *)b_cr,
                  (__bridge void *)b_ro, (__bridge void *)b_po, &dp, NULL) ==
              BM_ERR_RANGE);
        CHECK(bm_gpu_sph_density_pressure_f32(
                  eng_het, (__bridge void *)b_pm, (__bridge void *)b_cr,
                  (__bridge void *)b_ro, (__bridge void *)b_po, &dp, NULL) ==
              BM_ERR_RANGE);

        // NaN + negative mass -> BM_ERR_NONFINITE overrides RANGE
        pm[4u * 50u] = NAN;
        CHECK(bm_gpu_sph_density_pressure_f32(
                  eng_gpu, (__bridge void *)b_pm, (__bridge void *)b_cr,
                  (__bridge void *)b_ro, (__bridge void *)b_po, &dp, NULL) ==
              BM_ERR_NONFINITE);
        CHECK(bm_gpu_sph_density_pressure_f32(
                  eng_het, (__bridge void *)b_pm, (__bridge void *)b_cr,
                  (__bridge void *)b_ro, (__bridge void *)b_po, &dp, NULL) ==
              BM_ERR_NONFINITE);

        // Unvisited corrupted cell_ranges -> BM_ERR_RANGE on GPU & HETERO
        pm[3] = 1.0f;
        pm[4u * 50u] = 0.1f;
        ((uint32_t *)b_cr.contents)[2u * (ncells - 1u)] = 5u;
        ((uint32_t *)b_cr.contents)[2u * (ncells - 1u) + 1u] = 2u;
        CHECK(bm_gpu_sph_density_pressure_f32(
                  eng_gpu, (__bridge void *)b_pm, (__bridge void *)b_cr,
                  (__bridge void *)b_ro, (__bridge void *)b_po, &dp, NULL) ==
              BM_ERR_RANGE);
        CHECK(bm_gpu_sph_density_pressure_f32(
                  eng_het, (__bridge void *)b_pm, (__bridge void *)b_cr,
                  (__bridge void *)b_ro, (__bridge void *)b_po, &dp, NULL) ==
              BM_ERR_RANGE);
    }

    bm_gpu_sph_free(eng_gpu);
    bm_gpu_sph_free(eng_het);
    bm_gpu_sph_free(eng_cpu);
    bm_gpu_sph_free(eng_auto);
}

static void test_hw_private_buffer_matrix(id<MTLDevice> dev,
                                          id<MTLCommandQueue> q)
{
    bm_gpu_sph *eng_gpu = NULL, *eng_auto = NULL, *eng_cpu = NULL,
               *eng_het = NULL;
    CHECK(bm_gpu_sph_create((__bridge void *)dev, (__bridge void *)q,
                            BM_SPH_GPU, &eng_gpu, NULL, 0u) == BM_OK);
    CHECK(bm_gpu_sph_create((__bridge void *)dev, (__bridge void *)q,
                            BM_SPH_AUTO, &eng_auto, NULL, 0u) == BM_OK);
    CHECK(bm_gpu_sph_create((__bridge void *)dev, (__bridge void *)q,
                            BM_SPH_CPU, &eng_cpu, NULL, 0u) == BM_OK);
    CHECK(bm_gpu_sph_create((__bridge void *)dev, (__bridge void *)q,
                            BM_SPH_HETERO, &eng_het, NULL, 0u) == BM_OK);

    // Minimal N = 1 (crucial: AUTO must NOT route private buffers to CPU!)
    const uint32_t N = 1u;
    const uint32_t K = 16u;
    bm_sph_grid_desc g = {0.0f, 0.0f, 0.0f, 0.2f, 2u, 2u, 2u};
    bm_sph_bounds b = {0, 0, 0, 1, 1, 1, 0.5f, 0.1f, 0, 0, 0, 0, 0, 0, 0, 0};
    const uint32_t ncells = 8u;

    id<MTLBuffer> s_pm = alloc_sh(dev, 64u);
    id<MTLBuffer> s_vel = alloc_sh(dev, 64u);
    id<MTLBuffer> s_po = alloc_sh(dev, 64u);
    id<MTLBuffer> s_vo = alloc_sh(dev, 64u);
    id<MTLBuffer> s_oid = alloc_sh(dev, 64u);
    id<MTLBuffer> s_cr = alloc_sh(dev, ncells * 8u);
    id<MTLBuffer> s_rho = alloc_sh(dev, 64u);
    id<MTLBuffer> s_pr = alloc_sh(dev, 64u);
    id<MTLBuffer> s_acc = alloc_sh(dev, 64u);
    id<MTLBuffer> s_ai = alloc_sh(dev, K * 4u);
    id<MTLBuffer> s_ao = alloc_sh(dev, K * 4u);
    id<MTLBuffer> s_nc = alloc_sh(dev, 64u);

    float *pm = (float *)s_pm.contents;
    pm[0] = 0.1f;
    pm[1] = 0.1f;
    pm[2] = 0.1f;
    pm[3] = 1.0f;
    memset(s_vel.contents, 0, 64u);
    memset(s_cr.contents, 0, ncells * 8u);
    ((uint32_t *)s_cr.contents)[0] = 0u;
    ((uint32_t *)s_cr.contents)[1] = 1u;
    ((float *)s_rho.contents)[0] = 1000.0f;
    ((float *)s_pr.contents)[0] = 10.0f;
    for (uint32_t c = 0u; c < K; c++) ((float *)s_ai.contents)[c] = 1.0f;

    // Upload private copies via blit
    id<MTLBuffer> p_pm = alloc_pr(dev, 64u);
    id<MTLBuffer> p_vel = alloc_pr(dev, 64u);
    id<MTLBuffer> p_po = alloc_pr(dev, 64u);
    id<MTLBuffer> p_vo = alloc_pr(dev, 64u);
    id<MTLBuffer> p_oid = alloc_pr(dev, 64u);
    id<MTLBuffer> p_cr = alloc_pr(dev, ncells * 8u);
    id<MTLBuffer> p_rho = alloc_pr(dev, 64u);
    id<MTLBuffer> p_pr = alloc_pr(dev, 64u);
    id<MTLBuffer> p_acc = alloc_pr(dev, 64u);
    id<MTLBuffer> p_ai = alloc_pr(dev, K * 4u);
    id<MTLBuffer> p_ao = alloc_pr(dev, K * 4u);
    id<MTLBuffer> p_nc = alloc_pr(dev, 64u);

    id<MTLCommandBuffer> bcb = [q commandBuffer];
    id<MTLBlitCommandEncoder> bl = [bcb blitCommandEncoder];
    [bl copyFromBuffer:s_pm sourceOffset:0 toBuffer:p_pm destinationOffset:0 size:64u];
    [bl copyFromBuffer:s_vel sourceOffset:0 toBuffer:p_vel destinationOffset:0 size:64u];
    [bl copyFromBuffer:s_cr sourceOffset:0 toBuffer:p_cr destinationOffset:0 size:ncells * 8u];
    [bl copyFromBuffer:s_rho sourceOffset:0 toBuffer:p_rho destinationOffset:0 size:64u];
    [bl copyFromBuffer:s_pr sourceOffset:0 toBuffer:p_pr destinationOffset:0 size:64u];
    [bl copyFromBuffer:s_ai sourceOffset:0 toBuffer:p_ai destinationOffset:0 size:K * 4u];
    [bl endEncoding];
    [bcb commit];
    [bcb waitUntilCompleted];

    bm_sph_build_grid_params bp = {N, g, 0u, 0u};
    bm_sph_density_params dp = {N, g, BM_SPH_KERNEL_WENDLAND_C2, 0.2f, 1000.0f,
                                20.0f, 7.0f, 0u, 0u};
    bm_sph_forces_params fp = {N, g, BM_SPH_KERNEL_WENDLAND_C2, 0.2f, 1000.0f,
                               20.0f, 0.01f, 0.0f, 0.01f, 0.0f, -9.81f, 0.0f,
                               0u, 0u};
    bm_sph_wcsph_params wp = {N, 2u, g, b, BM_SPH_KERNEL_WENDLAND_C2, 0.2f,
                              1e-3f, 1000.0f, 20.0f, 7.0f, 0.01f, 0.0f, 0.0f,
                              0.0f, -9.81f, 0.0f, 0u, 0u};
    bm_sph_dfsph_params dfp = {N, 1u, g, b, BM_SPH_KERNEL_WENDLAND_C2, 0.2f,
                               1e-3f, 1000.0f, 0.01f, 0.0f, 0.0f, -9.81f, 0.0f,
                               0.5f, 1e-3f, 1e-3f, 5u, 5u, 0u, 0u};
    bm_sph_query_params qp = {N, K, g, BM_SPH_KERNEL_WENDLAND_C2,
                              BM_SPH_QUERY_SHEPARD, 0.2f, 0.0f, 0u, 0u};

    // ALL-private succeeds on GPU and AUTO at N == 1 (including in-place!)
    bm_gpu_sph *ok_engs[2] = {eng_gpu, eng_auto};
    for (int ei = 0; ei < 2; ei++) {
        bm_gpu_sph *e = ok_engs[ei];
        CHECK(bm_gpu_sph_build_grid_f32(
                  e, (__bridge void *)p_pm, (__bridge void *)p_vel, NULL,
                  (__bridge void *)p_po, (__bridge void *)p_vo,
                  (__bridge void *)p_oid, (__bridge void *)p_cr, &bp, NULL) ==
              BM_OK);
        CHECK(bm_gpu_sph_density_pressure_f32(
                  e, (__bridge void *)p_po, (__bridge void *)p_cr,
                  (__bridge void *)p_rho, (__bridge void *)p_pr, &dp, NULL) ==
              BM_OK);
        CHECK(bm_gpu_sph_forces_f32(
                  e, (__bridge void *)p_po, (__bridge void *)p_vo,
                  (__bridge void *)p_rho, (__bridge void *)p_pr,
                  (__bridge void *)p_cr, (__bridge void *)p_acc, &fp, NULL) ==
              BM_OK);
        CHECK(bm_gpu_sph_wcsph_step_f32(
                  e, (__bridge void *)p_pm, (__bridge void *)p_vel,
                  (__bridge void *)p_po, (__bridge void *)p_vo,
                  (__bridge void *)p_rho, (__bridge void *)p_oid, &wp, NULL) ==
              BM_OK);
        CHECK(bm_gpu_sph_wcsph_step_f32(
                  e, (__bridge void *)p_po, (__bridge void *)p_vo,
                  (__bridge void *)p_po, (__bridge void *)p_vo, NULL, NULL, &wp,
                  NULL) == BM_OK);
        CHECK(bm_gpu_sph_dfsph_step_f32(
                  e, (__bridge void *)p_pm, (__bridge void *)p_vel,
                  (__bridge void *)p_po, (__bridge void *)p_vo,
                  (__bridge void *)p_rho, (__bridge void *)p_oid, &dfp, NULL) ==
              BM_OK);
        CHECK(bm_gpu_sph_neighbor_query_f32(
                  e, (__bridge void *)p_po, (__bridge void *)p_rho,
                  (__bridge void *)p_ai, (__bridge void *)p_cr,
                  (__bridge void *)p_ao, (__bridge void *)p_nc, &qp, NULL) ==
              BM_OK);
    }

    // Full-slot rejection matrix on CPU and HETERO (any single private slot -> BM_ERR_ARG)
    bm_gpu_sph *rej_engs[2] = {eng_cpu, eng_het};
    for (int ei = 0; ei < 2; ei++) {
        bm_gpu_sph *e = rej_engs[ei];
        // build_grid: 6 active slots
        for (int slot = 0; slot < 6; slot++) {
            CHECK(bm_gpu_sph_build_grid_f32(
                      e, (__bridge void *)(slot == 0 ? p_pm : s_pm),
                      (__bridge void *)(slot == 1 ? p_vel : s_vel), NULL,
                      (__bridge void *)(slot == 2 ? p_po : s_po),
                      (__bridge void *)(slot == 3 ? p_vo : s_vo),
                      (__bridge void *)(slot == 4 ? p_oid : s_oid),
                      (__bridge void *)(slot == 5 ? p_cr : s_cr), &bp, NULL) ==
                  BM_ERR_ARG);
        }
        // density_pressure: 4 active slots
        for (int slot = 0; slot < 4; slot++) {
            CHECK(bm_gpu_sph_density_pressure_f32(
                      e, (__bridge void *)(slot == 0 ? p_pm : s_pm),
                      (__bridge void *)(slot == 1 ? p_cr : s_cr),
                      (__bridge void *)(slot == 2 ? p_rho : s_rho),
                      (__bridge void *)(slot == 3 ? p_pr : s_pr), &dp, NULL) ==
                  BM_ERR_ARG);
        }
        // forces: 6 active slots
        for (int slot = 0; slot < 6; slot++) {
            CHECK(bm_gpu_sph_forces_f32(
                      e, (__bridge void *)(slot == 0 ? p_pm : s_pm),
                      (__bridge void *)(slot == 1 ? p_vel : s_vel),
                      (__bridge void *)(slot == 2 ? p_rho : s_rho),
                      (__bridge void *)(slot == 3 ? p_pr : s_pr),
                      (__bridge void *)(slot == 4 ? p_cr : s_cr),
                      (__bridge void *)(slot == 5 ? p_acc : s_acc), &fp,
                      NULL) == BM_ERR_ARG);
        }
        // wcsph: 6 active slots
        for (int slot = 0; slot < 6; slot++) {
            CHECK(bm_gpu_sph_wcsph_step_f32(
                      e, (__bridge void *)(slot == 0 ? p_pm : s_pm),
                      (__bridge void *)(slot == 1 ? p_vel : s_vel),
                      (__bridge void *)(slot == 2 ? p_po : s_po),
                      (__bridge void *)(slot == 3 ? p_vo : s_vo),
                      (__bridge void *)(slot == 4 ? p_rho : s_rho),
                      (__bridge void *)(slot == 5 ? p_oid : s_oid), &wp,
                      NULL) == BM_ERR_ARG);
        }
        // dfsph: 6 active slots
        for (int slot = 0; slot < 6; slot++) {
            CHECK(bm_gpu_sph_dfsph_step_f32(
                      e, (__bridge void *)(slot == 0 ? p_pm : s_pm),
                      (__bridge void *)(slot == 1 ? p_vel : s_vel),
                      (__bridge void *)(slot == 2 ? p_po : s_po),
                      (__bridge void *)(slot == 3 ? p_vo : s_vo),
                      (__bridge void *)(slot == 4 ? p_rho : s_rho),
                      (__bridge void *)(slot == 5 ? p_oid : s_oid), &dfp,
                      NULL) == BM_ERR_ARG);
        }
        // neighbor_query: 6 active slots
        for (int slot = 0; slot < 6; slot++) {
            CHECK(bm_gpu_sph_neighbor_query_f32(
                      e, (__bridge void *)(slot == 0 ? p_pm : s_pm),
                      (__bridge void *)(slot == 1 ? p_rho : s_rho),
                      (__bridge void *)(slot == 2 ? p_ai : s_ai),
                      (__bridge void *)(slot == 3 ? p_cr : s_cr),
                      (__bridge void *)(slot == 4 ? p_ao : s_ao),
                      (__bridge void *)(slot == 5 ? p_nc : s_nc), &qp, NULL) ==
                  BM_ERR_ARG);
        }
    }

    bm_gpu_sph_free(eng_gpu);
    bm_gpu_sph_free(eng_auto);
    bm_gpu_sph_free(eng_cpu);
    bm_gpu_sph_free(eng_het);
}

static void test_hw_hetero_splits_and_66_recal(id<MTLDevice> dev,
                                               id<MTLCommandQueue> q)
{
    bm_gpu_sph *het = NULL;
    CHECK(bm_gpu_sph_create((__bridge void *)dev, (__bridge void *)q,
                            BM_SPH_HETERO, &het, NULL, 0u) == BM_OK);
    CHECK(bm_gpu_sph_set_split(het, -0.1f) == BM_ERR_ARG);
    CHECK(bm_gpu_sph_set_split(het, 1.0f) == BM_ERR_ARG);
    CHECK(bm_gpu_sph_set_split(het, NAN) == BM_ERR_ARG);

    uint64_t seed = 0x6600ull;
    const uint32_t N = 2048u;
    const uint32_t K = 32u;
    const float dx = 0.05f, h = 0.1f, rho0 = 1000.0f;
    const float mass = rho0 * dx * dx * dx;
    bm_sph_grid_desc g = {0.0f, 0.0f, 0.0f, h, 10u, 10u, 10u};
    const uint32_t ncells = 1000u;

    id<MTLBuffer> b_pin = alloc_sh(dev, N * 16u);
    id<MTLBuffer> b_vin = alloc_sh(dev, N * 16u);
    id<MTLBuffer> b_ps = alloc_sh(dev, N * 16u);
    id<MTLBuffer> b_vs = alloc_sh(dev, N * 16u);
    id<MTLBuffer> b_oid = alloc_sh(dev, N * 4u);
    id<MTLBuffer> b_cr = alloc_sh(dev, ncells * 8u);
    id<MTLBuffer> b_rho = alloc_sh(dev, N * 4u);
    id<MTLBuffer> b_pr = alloc_sh(dev, N * 4u);
    id<MTLBuffer> b_acc = alloc_sh(dev, N * 16u);
    id<MTLBuffer> b_ai = alloc_sh(dev, N * K * 4u);
    id<MTLBuffer> b_ao = alloc_sh(dev, N * K * 4u);

    float *pin = (float *)b_pin.contents;
    float *vin = (float *)b_vin.contents;
    for (uint32_t i = 0u; i < N; i++) {
        pin[4u * i + 0u] = 0.05f + 0.85f * (float)rng_u01(&seed);
        pin[4u * i + 1u] = 0.05f + 0.85f * (float)rng_u01(&seed);
        pin[4u * i + 2u] = 0.05f + 0.85f * (float)rng_u01(&seed);
        pin[4u * i + 3u] = mass;
        vin[4u * i + 0u] = 0.2f * (float)rng_sym(&seed);
        vin[4u * i + 1u] = 0.2f * (float)rng_sym(&seed);
        vin[4u * i + 2u] = 0.2f * (float)rng_sym(&seed);
        vin[4u * i + 3u] = 0.0f;
    }
    for (size_t i = 0u; i < (size_t)N * K; i++) {
        ((float *)b_ai.contents)[i] = (float)rng_sym(&seed);
    }

    bm_sph_build_grid_params bp = {N, g, 0u, 0u};
    CHECK(bm_cpu_sph_build_grid_f32(
              pin, vin, NULL, (float *)b_ps.contents, (float *)b_vs.contents,
              (uint32_t *)b_oid.contents, (uint32_t *)b_cr.contents, &bp,
              NULL) == BM_OK);

    float *c_rho = (float *)malloc(N * 4u);
    float *c_pr = (float *)malloc(N * 4u);
    float *c_acc = (float *)malloc(N * 16u);
    float *c_ao = (float *)malloc(N * K * 4u);

    bm_sph_density_params dp = {N, g, BM_SPH_KERNEL_WENDLAND_C2, h, rho0, 25.0f,
                                7.0f, 0u, 0u};
    bm_sph_forces_params fp = {N, g, BM_SPH_KERNEL_WENDLAND_C2, h, rho0, 25.0f,
                               0.02f, 0.05f, 0.02f, 0.0f, -9.81f, 0.0f, 0u, 0u};
    bm_sph_query_params qp = {N, K, g, BM_SPH_KERNEL_WENDLAND_C2,
                              BM_SPH_QUERY_SHEPARD, h, 0.0f, 0u, 0u};

    CHECK(bm_cpu_sph_density_pressure_f32((const float *)b_ps.contents,
                                          (const uint32_t *)b_cr.contents,
                                          c_rho, c_pr, &dp, NULL) == BM_OK);
    CHECK(bm_cpu_sph_forces_f32(
              (const float *)b_ps.contents, (const float *)b_vs.contents, c_rho,
              c_pr, (const uint32_t *)b_cr.contents, c_acc, &fp, NULL) == BM_OK);
    CHECK(bm_cpu_sph_neighbor_query_f32(
              (const float *)b_ps.contents, c_rho, (const float *)b_ai.contents,
              (const uint32_t *)b_cr.contents, c_ao, NULL, &qp, NULL) == BM_OK);

    // Extreme manual splits: 0.01f, 0.50f, 0.99f
    float splits[3] = {0.01f, 0.50f, 0.99f};
    for (int si = 0; si < 3; si++) {
        CHECK(bm_gpu_sph_set_split(het, splits[si]) == BM_OK);
        CHECK(bm_gpu_sph_density_pressure_f32(
                  het, (__bridge void *)b_ps, (__bridge void *)b_cr,
                  (__bridge void *)b_rho, (__bridge void *)b_pr, &dp, NULL) ==
              BM_OK);
        CHECK(rel_l2_f32_vs_f32((const float *)b_rho.contents, c_rho, N) <
              1.0e-5);
        CHECK(bm_gpu_sph_forces_f32(
                  het, (__bridge void *)b_ps, (__bridge void *)b_vs,
                  (__bridge void *)b_rho, (__bridge void *)b_pr,
                  (__bridge void *)b_cr, (__bridge void *)b_acc, &fp, NULL) ==
              BM_OK);
        CHECK(rel_l2_f32_vs_f32((const float *)b_acc.contents, c_acc, N * 4u) <
              1.0e-4);
        CHECK(bm_gpu_sph_neighbor_query_f32(
                  het, (__bridge void *)b_ps, (__bridge void *)b_rho,
                  (__bridge void *)b_ai, (__bridge void *)b_cr,
                  (__bridge void *)b_ao, NULL, &qp, NULL) == BM_OK);
        CHECK(rel_l2_f32_vs_f32((const float *)b_ao.contents, c_ao, N * K) <
              1.0e-5);
    }

    // Adaptive 66-call periodic recalibration with info == NULL (including
    // tiny N = 64 exercising CPU fallback + 64-call recovery probe!)
    CHECK(bm_gpu_sph_set_split(het, 0.0f) == BM_OK);
    for (int call = 0; call < 66; call++) {
        CHECK(bm_gpu_sph_density_pressure_f32(
                  het, (__bridge void *)b_ps, (__bridge void *)b_cr,
                  (__bridge void *)b_rho, (__bridge void *)b_pr, &dp, NULL) ==
              BM_OK);
        CHECK(bm_gpu_sph_forces_f32(
                  het, (__bridge void *)b_ps, (__bridge void *)b_vs,
                  (__bridge void *)b_rho, (__bridge void *)b_pr,
                  (__bridge void *)b_cr, (__bridge void *)b_acc, &fp, NULL) ==
              BM_OK);
        CHECK(bm_gpu_sph_neighbor_query_f32(
                  het, (__bridge void *)b_ps, (__bridge void *)b_rho,
                  (__bridge void *)b_ai, (__bridge void *)b_cr,
                  (__bridge void *)b_ao, NULL, &qp, NULL) == BM_OK);
    }
    CHECK(rel_l2_f32_vs_f32((const float *)b_rho.contents, c_rho, N) < 1.0e-5);
    CHECK(rel_l2_f32_vs_f32((const float *)b_acc.contents, c_acc, N * 4u) <
          1.0e-4);
    CHECK(rel_l2_f32_vs_f32((const float *)b_ao.contents, c_ao, N * K) < 1.0e-5);

    // Tiny N = 64 (fast CPU < GPU launch -> exercises frac <= 0 CPU fallback &
    // 64-call recal probe recovery!)
    const uint32_t NT = 64u;
    bm_sph_grid_desc gt = {0, 0, 0, 0.2f, 4u, 4u, 4u};
    bm_sph_build_grid_params bpt = {NT, gt, 0u, 0u};
    CHECK(bm_cpu_sph_build_grid_f32(
              pin, vin, NULL, (float *)b_ps.contents, (float *)b_vs.contents,
              (uint32_t *)b_oid.contents, (uint32_t *)b_cr.contents, &bpt,
              NULL) == BM_OK);
    bm_sph_density_params dpt = {NT, gt, BM_SPH_KERNEL_WENDLAND_C2, 0.2f, rho0,
                                 25.0f, 7.0f, 0u, 0u};
    CHECK(bm_cpu_sph_density_pressure_f32((const float *)b_ps.contents,
                                          (const uint32_t *)b_cr.contents,
                                          c_rho, c_pr, &dpt, NULL) == BM_OK);
    for (int call = 0; call < 68; call++) {
        CHECK(bm_gpu_sph_density_pressure_f32(
                  het, (__bridge void *)b_ps, (__bridge void *)b_cr,
                  (__bridge void *)b_rho, (__bridge void *)b_pr, &dpt, NULL) ==
              BM_OK);
    }
    CHECK(rel_l2_f32_vs_f32((const float *)b_rho.contents, c_rho, NT) < 1.0e-5);

    free(c_rho);
    free(c_pr);
    free(c_acc);
    free(c_ao);
    bm_gpu_sph_free(het);
}

static void test_hw_single_cb_encode_off4_canaries(id<MTLDevice> dev,
                                                   id<MTLCommandQueue> q)
{
    bm_gpu_sph *eng = NULL;
    CHECK(bm_gpu_sph_create((__bridge void *)dev, (__bridge void *)q,
                            BM_SPH_GPU, &eng, NULL, 0u) == BM_OK);

    const size_t off4 = 4u;
    const size_t pad = 64u;
    const uint32_t N = 216u;
    const uint32_t K = 16u;
    const float dx = 0.05f, h = 0.1f, rho0 = 1000.0f;
    const float mass = rho0 * dx * dx * dx;
    bm_sph_grid_desc g = {0.0f, 0.0f, 0.0f, h, 6u, 6u, 6u};
    bm_sph_bounds b = {0.0f, 0.0f, 0.0f, 0.6f, 0.6f, 0.6f, 0.4f, 0.05f,
                       0, 0, 0, 0, 0, 0, 0, 0};
    const uint32_t ncells = 216u;

    uint64_t seed = 0x40404ull;
    float *h_pin = (float *)malloc(N * 16u);
    float *h_vin = (float *)malloc(N * 16u);
    float *h_ai = (float *)malloc(N * K * 4u);
    make_fluid_block(6u, 6u, 6u, dx, mass, 0.05f * dx, &seed, h_pin, h_vin);
    for (uint32_t i = 0u; i < N; i++) {
        h_pin[4u * i + 0u] += 0.05f;
        h_pin[4u * i + 1u] += 0.05f;
        h_pin[4u * i + 2u] += 0.05f;
    }
    for (size_t i = 0u; i < (size_t)N * K; i++) h_ai[i] = (float)rng_sym(&seed);

    id<MTLBuffer> b_pin = alloc_sh(dev, off4 + N * 16u + pad);
    id<MTLBuffer> b_vin = alloc_sh(dev, off4 + N * 16u + pad);
    id<MTLBuffer> b_ps = alloc_sh(dev, off4 + N * 16u + pad);
    id<MTLBuffer> b_vs = alloc_sh(dev, off4 + N * 16u + pad);
    id<MTLBuffer> b_oid = alloc_sh(dev, off4 + N * 4u + pad);
    id<MTLBuffer> b_cr = alloc_sh(dev, off4 + ncells * 8u + pad);
    id<MTLBuffer> b_rho = alloc_sh(dev, off4 + N * 4u + pad);
    id<MTLBuffer> b_pr = alloc_sh(dev, off4 + N * 4u + pad);
    id<MTLBuffer> b_acc = alloc_sh(dev, off4 + N * 16u + pad);
    id<MTLBuffer> b_ai = alloc_sh(dev, off4 + N * K * 4u + pad);
    id<MTLBuffer> b_ao = alloc_sh(dev, off4 + N * K * 4u + pad);
    id<MTLBuffer> b_nc = alloc_sh(dev, off4 + N * 4u + pad);
    id<MTLBuffer> b_wpo = alloc_sh(dev, off4 + N * 16u + pad);
    id<MTLBuffer> b_wvo = alloc_sh(dev, off4 + N * 16u + pad);
    id<MTLBuffer> b_wro = alloc_sh(dev, off4 + N * 4u + pad);
    id<MTLBuffer> b_woid = alloc_sh(dev, off4 + N * 4u + pad);
    id<MTLBuffer> b_dpo = alloc_sh(dev, off4 + N * 16u + pad);
    id<MTLBuffer> b_dvo = alloc_sh(dev, off4 + N * 16u + pad);
    id<MTLBuffer> b_dro = alloc_sh(dev, off4 + N * 4u + pad);
    id<MTLBuffer> b_doid = alloc_sh(dev, off4 + N * 4u + pad);
    id<MTLBuffer> b_sum[6];

    fill_canary_buf(b_pin, off4, h_pin, N * 16u);
    fill_canary_buf(b_vin, off4, h_vin, N * 16u);
    fill_canary_buf(b_ps, off4, NULL, 0u);
    fill_canary_buf(b_vs, off4, NULL, 0u);
    fill_canary_buf(b_oid, off4, NULL, 0u);
    fill_canary_buf(b_cr, off4, NULL, 0u);
    fill_canary_buf(b_rho, off4, NULL, 0u);
    fill_canary_buf(b_pr, off4, NULL, 0u);
    fill_canary_buf(b_acc, off4, NULL, 0u);
    fill_canary_buf(b_ai, off4, h_ai, N * K * 4u);
    fill_canary_buf(b_ao, off4, NULL, 0u);
    fill_canary_buf(b_nc, off4, NULL, 0u);
    fill_canary_buf(b_wpo, off4, NULL, 0u);
    fill_canary_buf(b_wvo, off4, NULL, 0u);
    fill_canary_buf(b_wro, off4, NULL, 0u);
    fill_canary_buf(b_woid, off4, NULL, 0u);
    fill_canary_buf(b_dpo, off4, NULL, 0u);
    fill_canary_buf(b_dvo, off4, NULL, 0u);
    fill_canary_buf(b_dro, off4, NULL, 0u);
    fill_canary_buf(b_doid, off4, NULL, 0u);
    for (int i = 0; i < 6; i++) {
        b_sum[i] = alloc_sh(dev, off4 + 16u + pad);
        fill_canary_buf(b_sum[i], off4, NULL, 0u);
    }

    bm_sph_build_grid_params bp = {N, g, 0u, 0u};
    bm_sph_density_params dp = {N, g, BM_SPH_KERNEL_WENDLAND_C2, h, rho0, 25.0f,
                                7.0f, 0u, 0u};
    bm_sph_forces_params fp = {N, g, BM_SPH_KERNEL_WENDLAND_C2, h, rho0, 25.0f,
                               0.02f, 0.05f, 0.02f, 0.0f, -9.81f, 0.0f, 0u, 0u};
    bm_sph_query_params qp = {N, K, g, BM_SPH_KERNEL_WENDLAND_C2,
                              BM_SPH_QUERY_SHEPARD, h, 0.0f, 0u, 0u};
    bm_sph_wcsph_params wp = {N, 2u, g, b, BM_SPH_KERNEL_WENDLAND_C2, h, 5e-4f,
                              rho0, 25.0f, 7.0f, 0.02f, 0.05f, 0.0f, 0.0f,
                              -9.81f, 0.0f, 0u, 0u};
    bm_sph_dfsph_params dfp = {N, 1u, g, b, BM_SPH_KERNEL_WENDLAND_C2, h, 5e-4f,
                               rho0, 0.02f, 0.0f, 0.0f, -9.81f, 0.0f, 0.5f,
                               1e-3f, 1e-3f, 15u, 10u, 0u, 0u};

    // Chain ALL 6 _encode APIs into ONE single MTLCommandBuffer at off4 = 4u!
    id<MTLCommandBuffer> cb = [q commandBuffer];
    CHECK(bm_gpu_sph_build_grid_f32_encode(
              eng, (__bridge void *)cb, (__bridge void *)b_pin, off4,
              (__bridge void *)b_vin, off4, NULL, 0u, (__bridge void *)b_ps,
              off4, (__bridge void *)b_vs, off4, (__bridge void *)b_oid, off4,
              (__bridge void *)b_cr, off4, (__bridge void *)b_sum[0], off4,
              &bp) == BM_OK);
    CHECK(bm_gpu_sph_density_pressure_f32_encode(
              eng, (__bridge void *)cb, (__bridge void *)b_ps, off4,
              (__bridge void *)b_cr, off4, (__bridge void *)b_rho, off4,
              (__bridge void *)b_pr, off4, (__bridge void *)b_sum[1], off4,
              &dp) == BM_OK);
    CHECK(bm_gpu_sph_forces_f32_encode(
              eng, (__bridge void *)cb, (__bridge void *)b_ps, off4,
              (__bridge void *)b_vs, off4, (__bridge void *)b_rho, off4,
              (__bridge void *)b_pr, off4, (__bridge void *)b_cr, off4,
              (__bridge void *)b_acc, off4, (__bridge void *)b_sum[2], off4,
              &fp) == BM_OK);
    CHECK(bm_gpu_sph_neighbor_query_f32_encode(
              eng, (__bridge void *)cb, (__bridge void *)b_ps, off4,
              (__bridge void *)b_rho, off4, (__bridge void *)b_ai, off4,
              (__bridge void *)b_cr, off4, (__bridge void *)b_ao, off4,
              (__bridge void *)b_nc, off4, (__bridge void *)b_sum[3], off4,
              &qp) == BM_OK);
    CHECK(bm_gpu_sph_wcsph_step_f32_encode(
              eng, (__bridge void *)cb, (__bridge void *)b_pin, off4,
              (__bridge void *)b_vin, off4, (__bridge void *)b_wpo, off4,
              (__bridge void *)b_wvo, off4, (__bridge void *)b_wro, off4,
              (__bridge void *)b_woid, off4, (__bridge void *)b_sum[4], off4,
              &wp) == BM_OK);
    CHECK(bm_gpu_sph_dfsph_step_f32_encode(
              eng, (__bridge void *)cb, (__bridge void *)b_pin, off4,
              (__bridge void *)b_vin, off4, (__bridge void *)b_dpo, off4,
              (__bridge void *)b_dvo, off4, (__bridge void *)b_dro, off4,
              (__bridge void *)b_doid, off4, (__bridge void *)b_sum[5], off4,
              &dfp) == BM_OK);
    [cb commit];
    [cb waitUntilCompleted];
    CHECK(cb.status == MTLCommandBufferStatusCompleted);

    // Verify ZERO canary corruption across every single buffer!
    check_canary_buf(b_ps, off4, N * 16u);
    check_canary_buf(b_vs, off4, N * 16u);
    check_canary_buf(b_oid, off4, N * 4u);
    check_canary_buf(b_cr, off4, ncells * 8u);
    check_canary_buf(b_rho, off4, N * 4u);
    check_canary_buf(b_pr, off4, N * 4u);
    check_canary_buf(b_acc, off4, N * 16u);
    check_canary_buf(b_ao, off4, N * K * 4u);
    check_canary_buf(b_nc, off4, N * 4u);
    check_canary_buf(b_wpo, off4, N * 16u);
    check_canary_buf(b_wvo, off4, N * 16u);
    check_canary_buf(b_wro, off4, N * 4u);
    check_canary_buf(b_woid, off4, N * 4u);
    check_canary_buf(b_dpo, off4, N * 16u);
    check_canary_buf(b_dvo, off4, N * 16u);
    check_canary_buf(b_dro, off4, N * 4u);
    check_canary_buf(b_doid, off4, N * 4u);
    for (int i = 0; i < 6; i++) {
        check_canary_buf(b_sum[i], off4, 16u);
        float s4[4];
        memcpy(s4, (const uint8_t *)b_sum[i].contents + off4, 16u);
        CHECK(s4[3] == 0.0f);
    }

    // Verify chained outputs match CPU reference!
    float *c_ps = (float *)malloc(N * 16u);
    float *c_vs = (float *)malloc(N * 16u);
    uint32_t *c_oid = (uint32_t *)malloc(N * 4u);
    uint32_t *c_cr = (uint32_t *)malloc(ncells * 8u);
    float *c_rho = (float *)malloc(N * 4u);
    float *c_pr = (float *)malloc(N * 4u);
    float *c_acc = (float *)malloc(N * 16u);
    float *c_ao = (float *)malloc(N * K * 4u);
    float *c_wpo = (float *)malloc(N * 16u);
    float *c_wvo = (float *)malloc(N * 16u);
    float *c_dpo = (float *)malloc(N * 16u);
    float *c_dvo = (float *)malloc(N * 16u);

    CHECK(bm_cpu_sph_build_grid_f32(h_pin, h_vin, NULL, c_ps, c_vs, c_oid, c_cr,
                                    &bp, NULL) == BM_OK);
    CHECK(bm_cpu_sph_density_pressure_f32(c_ps, c_cr, c_rho, c_pr, &dp, NULL) ==
          BM_OK);
    CHECK(bm_cpu_sph_forces_f32(c_ps, c_vs, c_rho, c_pr, c_cr, c_acc, &fp,
                                NULL) == BM_OK);
    CHECK(bm_cpu_sph_neighbor_query_f32(c_ps, c_rho, h_ai, c_cr, c_ao, NULL,
                                        &qp, NULL) == BM_OK);
    CHECK(bm_cpu_sph_wcsph_step_f32(h_pin, h_vin, c_wpo, c_wvo, NULL, NULL, &wp,
                                    NULL) == BM_OK);
    CHECK(bm_cpu_sph_dfsph_step_f32(h_pin, h_vin, c_dpo, c_dvo, NULL, NULL,
                                    &dfp, NULL) == BM_OK);

    CHECK(rel_l2_f32_vs_f32((const float *)((const uint8_t *)b_rho.contents + off4),
                            c_rho, N) < 1.0e-5);
    CHECK(rel_l2_f32_vs_f32((const float *)((const uint8_t *)b_acc.contents + off4),
                            c_acc, N * 4u) < 1.0e-4);
    CHECK(rel_l2_f32_vs_f32((const float *)((const uint8_t *)b_ao.contents + off4),
                            c_ao, N * K) < 1.0e-5);
    CHECK(rel_l2_f32_vs_f32((const float *)((const uint8_t *)b_wpo.contents + off4),
                            c_wpo, N * 4u) < 1.0e-4);
    CHECK(rel_l2_f32_vs_f32((const float *)((const uint8_t *)b_dpo.contents + off4),
                            c_dpo, N * 4u) < 1.0e-4);

    free(h_pin);
    free(h_vin);
    free(h_ai);
    free(c_ps);
    free(c_vs);
    free(c_oid);
    free(c_cr);
    free(c_rho);
    free(c_pr);
    free(c_acc);
    free(c_ao);
    free(c_wpo);
    free(c_wvo);
    free(c_dpo);
    free(c_dvo);
    bm_gpu_sph_free(eng);
}

typedef struct hw_tsan_arg {
    bm_gpu_sph *eng;
    id<MTLDevice> dev;
    id<MTLCommandQueue> q;
    uint32_t tid;
} hw_tsan_arg;

static void *hw_tsan_thread(void *varg)
{
    hw_tsan_arg *a = (hw_tsan_arg *)varg;
    @autoreleasepool {
        uint64_t seed = 0x77700ull + a->tid;
        const uint32_t N = 256u, K = 16u;
        const float dx = 0.05f, h = 0.1f, rho0 = 1000.0f;
        const float mass = rho0 * dx * dx * dx;
        bm_sph_grid_desc g = {0, 0, 0, h, 6u, 6u, 6u};
        bm_sph_bounds b = {0, 0, 0, 0.6f, 0.6f, 0.6f, 0.4f, 0.05f,
                           0, 0, 0, 0, 0, 0, 0, 0};
        const uint32_t ncells = 216u;

        id<MTLBuffer> b_pin = alloc_sh(a->dev, N * 16u);
        id<MTLBuffer> b_vin = alloc_sh(a->dev, N * 16u);
        id<MTLBuffer> b_ps = alloc_sh(a->dev, N * 16u);
        id<MTLBuffer> b_vs = alloc_sh(a->dev, N * 16u);
        id<MTLBuffer> b_oid = alloc_sh(a->dev, N * 4u);
        id<MTLBuffer> b_cr = alloc_sh(a->dev, ncells * 8u);
        id<MTLBuffer> b_rho = alloc_sh(a->dev, N * 4u);
        id<MTLBuffer> b_pr = alloc_sh(a->dev, N * 4u);
        id<MTLBuffer> b_acc = alloc_sh(a->dev, N * 16u);
        id<MTLBuffer> b_ai = alloc_sh(a->dev, N * K * 4u);
        id<MTLBuffer> b_ao = alloc_sh(a->dev, N * K * 4u);
        id<MTLBuffer> b_po = alloc_sh(a->dev, N * 16u);
        id<MTLBuffer> b_vo = alloc_sh(a->dev, N * 16u);

        float *pin = (float *)b_pin.contents;
        float *vin = (float *)b_vin.contents;
        for (uint32_t i = 0u; i < N; i++) {
            pin[4u * i + 0u] = 0.05f + 0.45f * (float)rng_u01(&seed);
            pin[4u * i + 1u] = 0.05f + 0.45f * (float)rng_u01(&seed);
            pin[4u * i + 2u] = 0.05f + 0.45f * (float)rng_u01(&seed);
            pin[4u * i + 3u] = mass;
            vin[4u * i + 0u] = 0.1f * (float)rng_sym(&seed);
            vin[4u * i + 1u] = 0.1f * (float)rng_sym(&seed);
            vin[4u * i + 2u] = 0.1f * (float)rng_sym(&seed);
            vin[4u * i + 3u] = 0.0f;
        }
        for (size_t i = 0u; i < (size_t)N * K; i++) {
            ((float *)b_ai.contents)[i] = (float)rng_sym(&seed);
        }

        bm_sph_build_grid_params bp = {N, g, 0u, 0u};
        bm_sph_density_params dp = {N, g, BM_SPH_KERNEL_WENDLAND_C2, h, rho0,
                                    25.0f, 7.0f, 0u, 0u};
        bm_sph_forces_params fp = {N, g, BM_SPH_KERNEL_WENDLAND_C2, h, rho0,
                                   25.0f, 0.02f, 0.05f, 0.02f, 0.0f, -9.81f,
                                   0.0f, 0u, 0u};
        bm_sph_query_params qp = {N, K, g, BM_SPH_KERNEL_WENDLAND_C2,
                                  BM_SPH_QUERY_SHEPARD, h, 0.0f, 0u, 0u};
        bm_sph_wcsph_params wp = {N, 2u, g, b, BM_SPH_KERNEL_WENDLAND_C2, h,
                                  5e-4f, rho0, 25.0f, 7.0f, 0.02f, 0.05f, 0.0f,
                                  0.0f, -9.81f, 0.0f, 0u, 0u};

        for (int rep = 0; rep < 3; rep++) {
            if ((a->tid & 1u) == 0u) {
                CHECK(bm_gpu_sph_build_grid_f32(
                          a->eng, (__bridge void *)b_pin,
                          (__bridge void *)b_vin, NULL, (__bridge void *)b_ps,
                          (__bridge void *)b_vs, (__bridge void *)b_oid,
                          (__bridge void *)b_cr, &bp, NULL) == BM_OK);
                CHECK(bm_gpu_sph_density_pressure_f32(
                          a->eng, (__bridge void *)b_ps, (__bridge void *)b_cr,
                          (__bridge void *)b_rho, (__bridge void *)b_pr, &dp,
                          NULL) == BM_OK);
                CHECK(bm_gpu_sph_forces_f32(
                          a->eng, (__bridge void *)b_ps, (__bridge void *)b_vs,
                          (__bridge void *)b_rho, (__bridge void *)b_pr,
                          (__bridge void *)b_cr, (__bridge void *)b_acc, &fp,
                          NULL) == BM_OK);
                CHECK(bm_gpu_sph_neighbor_query_f32(
                          a->eng, (__bridge void *)b_ps, (__bridge void *)b_rho,
                          (__bridge void *)b_ai, (__bridge void *)b_cr,
                          (__bridge void *)b_ao, NULL, &qp, NULL) == BM_OK);
            } else {
                id<MTLCommandBuffer> cb = [a->q commandBuffer];
                CHECK(bm_gpu_sph_build_grid_f32_encode(
                          a->eng, (__bridge void *)cb, (__bridge void *)b_pin,
                          0u, (__bridge void *)b_vin, 0u, NULL, 0u,
                          (__bridge void *)b_ps, 0u, (__bridge void *)b_vs, 0u,
                          (__bridge void *)b_oid, 0u, (__bridge void *)b_cr, 0u,
                          NULL, 0u, &bp) == BM_OK);
                CHECK(bm_gpu_sph_wcsph_step_f32_encode(
                          a->eng, (__bridge void *)cb, (__bridge void *)b_pin,
                          0u, (__bridge void *)b_vin, 0u, (__bridge void *)b_po,
                          0u, (__bridge void *)b_vo, 0u, (__bridge void *)b_rho,
                          0u, NULL, 0u, NULL, 0u, &wp) == BM_OK);
                [cb commit];
                [cb waitUntilCompleted];
                CHECK(cb.status == MTLCommandBufferStatusCompleted);
            }
        }
    }
    return NULL;
}

static void test_hw_4caller_tsan(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    bm_gpu_sph *eng = NULL;
    CHECK(bm_gpu_sph_create((__bridge void *)dev, (__bridge void *)q,
                            BM_SPH_HETERO, &eng, NULL, 0u) == BM_OK);
    pthread_t th[4];
    hw_tsan_arg args[4];
    for (int i = 0; i < 4; i++) {
        args[i].eng = eng;
        args[i].dev = dev;
        args[i].q = q;
        args[i].tid = (uint32_t)i;
        CHECK(pthread_create(&th[i], NULL, hw_tsan_thread, &args[i]) == 0);
    }
    for (int i = 0; i < 4; i++) pthread_join(th[i], NULL);
    bm_gpu_sph_free(eng);
}

// ---------------------------------------------------------------------------
// AUTO routing (hw)
// ---------------------------------------------------------------------------

// AUTO must place each call on the engine that wins it and must produce that
// engine's own output byte for byte. info.gpu_ns is 0.0 exactly when no command
// buffer ran, so it is the route assertion; no wall-clock timing is asserted.
// Every operation behind the shared resolve_mode() has rows on both sides of its
// own threshold.
enum { AA_GRID, AA_DENSITY, AA_FORCES, AA_QUERY, AA_WCSPH, AA_DFSPH };

static void test_hw_auto_route(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    bm_gpu_sph *c_auto = NULL, *c_gpu = NULL, *c_cpu = NULL;
    CHECK(bm_gpu_sph_create((__bridge void *)dev, (__bridge void *)q,
                            BM_SPH_AUTO, &c_auto, NULL, 0u) == BM_OK);
    CHECK(bm_gpu_sph_create((__bridge void *)dev, (__bridge void *)q, BM_SPH_GPU,
                            &c_gpu, NULL, 0u) == BM_OK);
    CHECK(bm_gpu_sph_create((__bridge void *)dev, (__bridge void *)q, BM_SPH_CPU,
                            &c_cpu, NULL, 0u) == BM_OK);
    if (!c_auto || !c_gpu || !c_cpu) return;

    const float h = 0.1f, rho0 = 1000.0f, dx = 0.05f;
    const float mass = rho0 * dx * dx * dx;
    bm_sph_grid_desc g = {0.0f, 0.0f, 0.0f, h, 40u, 40u, 40u};
    const uint32_t ncells = g.nx * g.ny * g.nz;

    static const struct {
        int op;
        uint32_t n, extra;
        int gpu;
    } rows[] = {
        {AA_GRID, 16384u, 0u, 0},   {AA_GRID, 20000u, 0u, 1},
        {AA_DENSITY, 4096u, 0u, 1}, {AA_DENSITY, 3000u, 0u, 0},
        {AA_FORCES, 4096u, 0u, 1},  {AA_FORCES, 3000u, 0u, 0},
        {AA_QUERY, 1000u, 4u, 0},   {AA_QUERY, 1024u, 4u, 1},
        {AA_WCSPH, 4000u, 4u, 0},   {AA_WCSPH, 4096u, 4u, 1},
        {AA_DFSPH, 512u, 5u, 0},    {AA_DFSPH, 1024u, 5u, 1},
    };
    for (size_t r = 0; r < sizeof rows / sizeof rows[0]; r++) {
        const uint32_t n = rows[r].n, K = rows[r].extra ? rows[r].extra : 1u;
        const size_t pb = (size_t)n * 16u, sb = (size_t)n * 4u;
        id<MTLBuffer> b_pm = alloc_sh(dev, pb), b_vel = alloc_sh(dev, pb);
        id<MTLBuffer> b_ps = alloc_sh(dev, pb), b_vs = alloc_sh(dev, pb);
        id<MTLBuffer> b_cr = alloc_sh(dev, (size_t)ncells * 8u);
        id<MTLBuffer> b_rho = alloc_sh(dev, sb), b_pres = alloc_sh(dev, sb);
        id<MTLBuffer> b_acc = alloc_sh(dev, pb);
        id<MTLBuffer> b_ai = alloc_sh(dev, (size_t)n * K * 4u);
        id<MTLBuffer> b_ao = alloc_sh(dev, (size_t)n * K * 4u);
        id<MTLBuffer> b_ao2 = alloc_sh(dev, (size_t)n * K * 4u);
        id<MTLBuffer> b_nc = alloc_sh(dev, sb), b_oid = alloc_sh(dev, sb);
        id<MTLBuffer> b_po = alloc_sh(dev, pb), b_vo = alloc_sh(dev, pb);
        id<MTLBuffer> b_p2 = alloc_sh(dev, pb), b_v2 = alloc_sh(dev, pb);
        id<MTLBuffer> b_r2 = alloc_sh(dev, sb), b_oid2 = alloc_sh(dev, sb);
        id<MTLBuffer> b_a2 = alloc_sh(dev, pb);

        float *pin = (float *)b_pm.contents;
        float *vin = (float *)b_vel.contents;
        uint64_t seed = 0x0A0700ull + n;
        const uint32_t sites = (uint32_t)ceil(cbrt((double)n));
        for (uint32_t i = 0u; i < n; i++) {
            pin[4u * i + 0u] = dx * (float)(i % sites);
            pin[4u * i + 1u] = dx * (float)((i / sites) % sites);
            pin[4u * i + 2u] = dx * (float)((i / (sites * sites)) % sites);
            pin[4u * i + 3u] = mass;
            vin[4u * i + 0u] = 0.2f * (float)rng_sym(&seed);
            vin[4u * i + 1u] = 0.2f * (float)rng_sym(&seed);
            vin[4u * i + 2u] = 0.2f * (float)rng_sym(&seed);
            vin[4u * i + 3u] = 0.0f;
        }
        for (uint32_t i = 0u; i < n * K; i++)
            ((float *)b_ai.contents)[i] = 0.01f * (float)(i % 7u);

        // Sorted input and cell ranges from the reference CPU engine.
        bm_sph_build_grid_params bp = {n, g, 0u, 0u};
        CHECK(bm_cpu_sph_build_grid_f32(pin, vin, NULL, (float *)b_ps.contents,
                                        (float *)b_vs.contents,
                                        (uint32_t *)b_oid.contents,
                                        (uint32_t *)b_cr.contents, &bp,
                                        NULL) == BM_OK);
        bm_sph_density_params dp = {n,  g,  BM_SPH_KERNEL_WENDLAND_C2, h,
                                    rho0, 30.0f, 7.0f, 0u, 0u};
        CHECK(bm_cpu_sph_density_pressure_f32(
                  (const float *)b_ps.contents, (const uint32_t *)b_cr.contents,
                  (float *)b_rho.contents, (float *)b_pres.contents, &dp,
                  NULL) == BM_OK);
        bm_sph_forces_params fp = {n,   g,     BM_SPH_KERNEL_WENDLAND_C2, h,
                                   rho0, 30.0f, 0.01f, 0.05f, 0.0f,
                                   0.0f, -9.81f, 0.0f, 0u,   0u};
        bm_sph_query_params qp = {n,    K,    g,   BM_SPH_KERNEL_WENDLAND_C2,
                                  BM_SPH_QUERY_XSPH, h, 0.1f, 0u, 0u};
        bm_sph_bounds bnd;
        memset(&bnd, 0, sizeof bnd);
        bnd.min_x = bnd.min_y = bnd.min_z = -1.0f;
        bnd.max_x = bnd.max_y = bnd.max_z = 100.0f;
        bnd.restitution = 0.5f;
        bm_sph_wcsph_params wp;
        memset(&wp, 0, sizeof wp);
        wp.n = n; wp.n_substeps = K; wp.grid = g; wp.bounds = bnd;
        wp.kernel = BM_SPH_KERNEL_WENDLAND_C2; wp.h = h; wp.dt = 1e-3f;
        wp.rest_density = rho0; wp.sound_speed = 30.0f; wp.gamma = 7.0f;
        wp.viscosity = 0.01f; wp.alpha_visc = 0.05f; wp.gy = -9.81f;
        bm_sph_dfsph_params f2;
        memset(&f2, 0, sizeof f2);
        f2.n = n; f2.n_substeps = K; f2.grid = g; f2.bounds = bnd;
        f2.kernel = BM_SPH_KERNEL_WENDLAND_C2; f2.h = h; f2.dt = 1e-3f;
        f2.rest_density = rho0; f2.viscosity = 0.01f; f2.gy = -9.81f;
        f2.omega = 0.5f; f2.eta_density = 1e-3f; f2.eta_div = 1e-3f;
        f2.max_dens_iters = 8u; f2.max_div_iters = 4u;

        bm_sph_info info;
        memset(&info, 0, sizeof info);
        bm_status st = BM_OK;
        const char *label = "grid";
        switch (rows[r].op) {
        case AA_GRID:
            st = bm_gpu_sph_build_grid_f32(
                c_auto, (__bridge void *)b_pm, (__bridge void *)b_vel, NULL,
                (__bridge void *)b_ps, (__bridge void *)b_vs,
                (__bridge void *)b_oid, (__bridge void *)b_cr, &bp, &info);
            CHECK(bm_gpu_sph_build_grid_f32(
                      rows[r].gpu ? c_gpu : c_cpu, (__bridge void *)b_pm,
                      (__bridge void *)b_vel, NULL, (__bridge void *)b_p2,
                      (__bridge void *)b_v2, (__bridge void *)b_oid2,
                      (__bridge void *)b_cr, &bp, NULL) == BM_OK);
            break;
        case AA_DENSITY:
            label = "density";
            st = bm_gpu_sph_density_pressure_f32(
                c_auto, (__bridge void *)b_ps, (__bridge void *)b_cr,
                (__bridge void *)b_rho, (__bridge void *)b_pres, &dp, &info);
            CHECK(bm_gpu_sph_density_pressure_f32(
                      rows[r].gpu ? c_gpu : c_cpu, (__bridge void *)b_ps,
                      (__bridge void *)b_cr, (__bridge void *)b_r2,
                      (__bridge void *)b_a2, &dp, NULL) == BM_OK);
            break;
        case AA_FORCES:
            label = "forces";
            st = bm_gpu_sph_forces_f32(
                c_auto, (__bridge void *)b_ps, (__bridge void *)b_vel,
                (__bridge void *)b_rho, (__bridge void *)b_pres,
                (__bridge void *)b_cr, (__bridge void *)b_acc, &fp, &info);
            CHECK(bm_gpu_sph_forces_f32(
                      rows[r].gpu ? c_gpu : c_cpu, (__bridge void *)b_ps,
                      (__bridge void *)b_vel, (__bridge void *)b_rho,
                      (__bridge void *)b_pres, (__bridge void *)b_cr,
                      (__bridge void *)b_a2, &fp, NULL) == BM_OK);
            break;
        case AA_QUERY:
            label = "query";
            st = bm_gpu_sph_neighbor_query_f32(
                c_auto, (__bridge void *)b_ps, (__bridge void *)b_rho,
                (__bridge void *)b_ai, (__bridge void *)b_cr,
                (__bridge void *)b_ao, (__bridge void *)b_nc, &qp, &info);
            CHECK(bm_gpu_sph_neighbor_query_f32(
                      rows[r].gpu ? c_gpu : c_cpu, (__bridge void *)b_ps,
                      (__bridge void *)b_rho, (__bridge void *)b_ai,
                      (__bridge void *)b_cr, (__bridge void *)b_ao2, NULL, &qp,
                      NULL) == BM_OK);
            break;
        case AA_WCSPH:
            label = "wcsph";
            st = bm_gpu_sph_wcsph_step_f32(
                c_auto, (__bridge void *)b_pm, (__bridge void *)b_vel,
                (__bridge void *)b_po, (__bridge void *)b_vo,
                (__bridge void *)b_rho, (__bridge void *)b_oid, &wp, &info);
            CHECK(bm_gpu_sph_wcsph_step_f32(
                      rows[r].gpu ? c_gpu : c_cpu, (__bridge void *)b_pm,
                      (__bridge void *)b_vel, (__bridge void *)b_p2,
                      (__bridge void *)b_v2, (__bridge void *)b_r2,
                      (__bridge void *)b_oid2, &wp, NULL) == BM_OK);
            break;
        default:
            label = "dfsph";
            st = bm_gpu_sph_dfsph_step_f32(
                c_auto, (__bridge void *)b_pm, (__bridge void *)b_vel,
                (__bridge void *)b_po, (__bridge void *)b_vo,
                (__bridge void *)b_rho, (__bridge void *)b_oid, &f2, &info);
            CHECK(bm_gpu_sph_dfsph_step_f32(
                      rows[r].gpu ? c_gpu : c_cpu, (__bridge void *)b_pm,
                      (__bridge void *)b_vel, (__bridge void *)b_p2,
                      (__bridge void *)b_v2, (__bridge void *)b_r2,
                      (__bridge void *)b_oid2, &f2, NULL) == BM_OK);
            break;
        }
        CHECK(st == BM_OK);
        if ((info.gpu_ns > 0.0) != (rows[r].gpu != 0)) {
            fprintf(stderr, "auto %s n %u K %u routed %s (gpu_ns %.0f)\n",
                    label, n, rows[r].extra, info.gpu_ns > 0.0 ? "GPU" : "CPU",
                    info.gpu_ns);
        }
        CHECK((info.gpu_ns > 0.0) == (rows[r].gpu != 0));

        // AUTO vs the engine it routed to, byte for byte.
        size_t cmp_bytes = sb;
        const void *a = b_rho.contents, *e = b_r2.contents;
        if (rows[r].op == AA_GRID) {
            a = b_ps.contents;
            e = b_p2.contents;
            cmp_bytes = pb;
        } else if (rows[r].op == AA_FORCES) {
            a = b_acc.contents;
            e = b_a2.contents;
            cmp_bytes = pb;
        } else if (rows[r].op == AA_QUERY) {
            a = b_ao.contents;
            e = b_ao2.contents;
            cmp_bytes = (size_t)n * K * 4u;
        } else if (rows[r].op == AA_WCSPH || rows[r].op == AA_DFSPH) {
            a = b_po.contents;
            e = b_p2.contents;
            cmp_bytes = pb;
        }
        for (size_t k = 0u; k < cmp_bytes; k++) {
            if (((const unsigned char *)a)[k] != ((const unsigned char *)e)[k]) {
                fprintf(stderr,
                        "auto %s n %u K %u output is not the routed engine's "
                        "(first byte %zu)\n",
                        label, n, rows[r].extra, k);
                CHECK(0);
                break;
            }
        }
    }
    bm_gpu_sph_free(c_auto);
    bm_gpu_sph_free(c_gpu);
    bm_gpu_sph_free(c_cpu);
}

int main(int argc, char **argv)
{
    int run_hw = (argc > 1 && strcmp(argv[1], "hw") == 0);
    if (!run_hw) {
        test_validation_and_helpers();
        test_cpu_grid_and_exact_neighbors();
        test_cpu_density_forces_conservation_hydrostatic();
        test_cpu_wcsph_dfsph_query_and_tsan();
        test_cpu_4thread_tsan();
    } else {
        @autoreleasepool {
            id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
            if (dev == nil) {
                fprintf(stderr, "skipping sph hw tests: no Metal device\n");
                return 77;
            }
            id<MTLCommandQueue> q = [dev newCommandQueue];
            CHECK(q != nil);
            if (q != nil) {
                test_hw_gpu_and_hetero_parity(dev, q);
                test_hw_private_buffer_matrix(dev, q);
                test_hw_hetero_splits_and_66_recal(dev, q);
                test_hw_single_cb_encode_off4_canaries(dev, q);
                test_hw_4caller_tsan(dev, q);
                test_hw_auto_route(dev, q);
            }
        }
    }
    if (g_failures != 0) {
        fprintf(stderr, "test_sph (%s): %d failure(s)\n",
                run_hw ? "hw" : "cpu", g_failures);
        return 1;
    }
    printf("test_sph (%s): PASS\n", run_hw ? "hw" : "cpu");
    return 0;
}
