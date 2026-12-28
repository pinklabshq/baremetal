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

#include <baremetal/mag.h>

#define MAG_T_PI 3.14159265358979323846264338327950288
#define MAG_T_TWO_PI 6.28318530717958647692528676655900577

static int g_failures = 0;

#define CHECK(cond)                                                          \
    do {                                                                     \
        if (!(cond)) {                                                       \
            fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);  \
            g_failures++;                                                    \
        }                                                                    \
    } while (0)

static uint64_t rng_next(uint64_t *st)
{
    uint64_t x = *st;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    *st = x;
    return x * 2685821657736338717ull;
}

static double rng_u01(uint64_t *st)
{
    return (double)(rng_next(st) >> 11) * (1.0 / 9007199254740992.0);
}

static void rng_dir3(uint64_t *st, float *mx, float *my, float *mz)
{
    double u = 2.0 * rng_u01(st) - 1.0;
    double phi = MAG_T_TWO_PI * rng_u01(st);
    double r = sqrt(fmax(0.0, 1.0 - u * u));
    *mx = (float)(r * cos(phi));
    *my = (float)(r * sin(phi));
    *mz = (float)u;
}

static double max_abs_diff(const float *a, const float *b, size_t n)
{
    double mx = 0.0;
    for (size_t i = 0u; i < n; i++) {
        if (!isfinite(a[i]) || !isfinite(b[i])) return INFINITY;
        double d = fabs((double)a[i] - (double)b[i]);
        if (d > mx) mx = d;
    }
    return mx;
}

static double rel_l2_diff(const float *a, const float *b, size_t n)
{
    double num = 0.0, den = 0.0;
    for (size_t i = 0u; i < n; i++) {
        if (!isfinite(a[i]) || !isfinite(b[i])) return INFINITY;
        double d = (double)a[i] - (double)b[i];
        num += d * d;
        den += (double)b[i] * (double)b[i];
    }
    return den > 1e-24 ? sqrt(num / den) : sqrt(num);
}

// Independent pure-double Newell-Williams-Dunlop formulas for O(N^2) verification
static double ref_newell_f(double x, double y, double z)
{
    double ax = fabs(x), ay = fabs(y), az = fabs(z);
    double x2 = ax * ax, y2 = ay * ay, z2 = az * az;
    double r2 = x2 + y2 + z2;
    if (r2 == 0.0) return 0.0;
    double r = sqrt(r2);
    double res = (2.0 * x2 - y2 - z2) * r / 6.0;
    if (ax > 0.0 && ay > 0.0 && az > 0.0) {
        res -= ax * ay * az * atan((ay * az) / (ax * r));
    }
    double r_xz = sqrt(x2 + z2);
    if (ay > 0.0 && r_xz > 0.0) {
        res += 0.5 * ay * (z2 - x2) * asinh(ay / r_xz);
    }
    double r_xy = sqrt(x2 + y2);
    if (az > 0.0 && r_xy > 0.0) {
        res += 0.5 * az * (y2 - x2) * asinh(az / r_xy);
    }
    return res;
}

static double ref_newell_g(double x, double y, double z)
{
    if (x == 0.0 || y == 0.0) return 0.0;
    double az = fabs(z);
    double x2 = x * x, y2 = y * y, z2 = az * az;
    double r = sqrt(x2 + y2 + z2);
    double res = -(x * y * r) / 3.0;
    if (az > 0.0) {
        res += x * y * az * asinh(az / hypot(x, y));
        res -= (z2 * az / 6.0) * atan((x * y) / (az * r));
        res -= (az * y2 / 2.0) * atan((x * az) / (y * r));
        res -= (az * x2 / 2.0) * atan((y * az) / (x * r));
    }
    res += (y / 6.0) * (3.0 * z2 - y2) * asinh(x / hypot(y, az));
    res += (x / 6.0) * (3.0 * z2 - x2) * asinh(y / hypot(x, az));
    return res;
}

static void ref_newell_tensor(int di, int dj, int dk, double dx, double dy,
                              double dz, double n6[6])
{
    double lmax = fmax(dx, fmax(dy, dz));
    double a = dx / lmax, b = dy / lmax, c = dz / lmax;
    double x0 = (double)di * a, y0 = (double)dj * b, z0 = (double)dk * c;
    double sxx = 0.0, syy = 0.0, szz = 0.0, sxy = 0.0, sxz = 0.0, syz = 0.0;
    for (int i = -1; i <= 1; i++) {
        double wx = (i == 0) ? -2.0 : 1.0;
        double xv = x0 + (double)i * a;
        for (int j = -1; j <= 1; j++) {
            double wy = (j == 0) ? -2.0 : 1.0;
            double yv = y0 + (double)j * b;
            for (int k = -1; k <= 1; k++) {
                double wz = (k == 0) ? -2.0 : 1.0;
                double zv = z0 + (double)k * c;
                double w = wx * wy * wz;
                sxx += w * ref_newell_f(xv, yv, zv);
                syy += w * ref_newell_f(yv, zv, xv);
                szz += w * ref_newell_f(zv, xv, yv);
                sxy += w * ref_newell_g(xv, yv, zv);
                sxz += w * ref_newell_g(xv, zv, yv);
                syz += w * ref_newell_g(yv, zv, xv);
            }
        }
    }
    double inv = -1.0 / (4.0 * MAG_T_PI * a * b * c);
    n6[0] = sxx * inv;
    n6[1] = syy * inv;
    n6[2] = szz * inv;
    n6[3] = sxy * inv;
    n6[4] = sxz * inv;
    n6[5] = syz * inv;
}

static void ref_demag_direct_d(const float *m_in, float *hd_out,
                               const bm_mag_demag_params *par)
{
    uint32_t nx = par->nx, ny = par->ny, nz = par->nz;
    size_t vox = (size_t)nx * ny * nz;
    for (uint32_t z = 0u; z < nz; z++) {
        for (uint32_t y = 0u; y < ny; y++) {
            for (uint32_t x = 0u; x < nx; x++) {
                double hx = 0.0, hy = 0.0, hz = 0.0;
                for (uint32_t zz = 0u; zz < nz; zz++) {
                    for (uint32_t yy = 0u; yy < ny; yy++) {
                        for (uint32_t xx = 0u; xx < nx; xx++) {
                            double n6[6];
                            ref_newell_tensor((int)x - (int)xx, (int)y - (int)yy,
                                              (int)z - (int)zz, par->dx,
                                              par->dy, par->dz, n6);
                            size_t q = ((size_t)zz * ny + yy) * nx + xx;
                            double mx = m_in[q];
                            double my = m_in[vox + q];
                            double mz = m_in[2u * vox + q];
                            hx -= (double)par->m_s *
                                  (n6[0] * mx + n6[3] * my + n6[4] * mz);
                            hy -= (double)par->m_s *
                                  (n6[3] * mx + n6[1] * my + n6[5] * mz);
                            hz -= (double)par->m_s *
                                  (n6[4] * mx + n6[5] * my + n6[2] * mz);
                        }
                    }
                }
                size_t idx = ((size_t)z * ny + y) * nx + x;
                hd_out[idx] = (float)hx;
                hd_out[vox + idx] = (float)hy;
                hd_out[2u * vox + idx] = (float)hz;
            }
        }
    }
}

static void fill_skyrmion_tex(float *m_soa, uint32_t nx, uint32_t ny,
                              double cx, double cy, double rad, double helicity,
                              double polarity)
{
    size_t n = (size_t)nx * ny;
    for (uint32_t y = 0u; y < ny; y++) {
        for (uint32_t x = 0u; x < nx; x++) {
            double rx = (double)x - cx;
            double ry = (double)y - cy;
            double rr = sqrt(rx * rx + ry * ry);
            double phi = atan2(ry, rx) + helicity;
            double theta = 0.0;
            if (rr < 3.0 * rad) {
                double u = rr / (3.0 * rad);
                double w = 0.5 * (1.0 + cos(MAG_T_PI * u));
                theta = MAG_T_PI * exp(-(rr * rr) / (rad * rad)) * w;
            }
            size_t idx = (size_t)y * nx + x;
            m_soa[idx] = (float)(sin(theta) * cos(phi));
            m_soa[n + idx] = (float)(sin(theta) * sin(phi));
            m_soa[2u * n + idx] = (float)(polarity * cos(theta));
        }
    }
}

// ---------------------------------------------------------------------------
// 1. Parameter & Data Validation (NONFINITE > RANGE > ARG + Overflow + Overlap)
// ---------------------------------------------------------------------------

static void test_validation(void)
{
    // Pillar 1: LLG
    {
        bm_mag_llg_params par =
            bm_mag_llg_params_default(4u, 4u, 2u, 4u, 5e-9f, 1e-13f);
        CHECK(bm_mag_llg_params_check(&par) == BM_OK);
        CHECK(bm_mag_llg_params_check(NULL) == BM_ERR_ARG);

        bm_mag_llg_params bad = par;
        bad.flags = 1u;
        CHECK(bm_mag_llg_params_check(&bad) == BM_ERR_ARG);
        bad = par; bad.threads = BM_MAG_MAX_THREADS + 1u;
        CHECK(bm_mag_llg_params_check(&bad) == BM_ERR_ARG);
        bad = par; bad.bc = (bm_mag_bc)9;
        CHECK(bm_mag_llg_params_check(&bad) == BM_ERR_ARG);
        bad = par; bad.integrator = (bm_mag_integrator)9;
        CHECK(bm_mag_llg_params_check(&bad) == BM_ERR_ARG);

        // NONFINITE > RANGE priority
        bad = par; bad.nx = 0u; bad.dt = NAN;
        CHECK(bm_mag_llg_params_check(&bad) == BM_ERR_NONFINITE);
        bad = par; bad.dt = INFINITY; bad.m_s = -1.0f;
        CHECK(bm_mag_llg_params_check(&bad) == BM_ERR_NONFINITE);
        bad = par; bad.nx = 0u;
        CHECK(bm_mag_llg_params_check(&bad) == BM_ERR_RANGE);

        // Derived-product overflow blindspot (1/(dx*dx) == +Inf)
        bad = par; bad.dx = 1e-25f; bad.a_ex = 1.5e-11f;
        CHECK(bm_mag_llg_params_check(&bad) == BM_ERR_RANGE);
        bad = par; bad.mu0 = 1e20f; bad.m_s = 1e25f;
        CHECK(bm_mag_llg_params_check(&bad) == BM_ERR_RANGE);
        bad = par; bad.alpha = 1e20f;
        CHECK(bm_mag_llg_params_check(&bad) == BM_ERR_RANGE);

        // Zero-coeff safety: k_u = 0 with u_ani = (0,0,0), stt = 0 with p_spin = (0,0,0)
        bm_mag_llg_params zc = par;
        zc.k_u = 0.0f;
        zc.u_ani[0] = zc.u_ani[1] = zc.u_ani[2] = 0.0f;
        zc.stt_dl = 0.0f; zc.stt_fl = 0.0f;
        zc.p_spin[0] = zc.p_spin[1] = zc.p_spin[2] = 0.0f;
        CHECK(bm_mag_llg_params_check(&zc) == BM_OK);
        zc.k_u = 1e5f;
        CHECK(bm_mag_llg_params_check(&zc) == BM_ERR_RANGE);

        // Pointer overlap and data NONFINITE > RANGE
        float m_in[3u * 32u], m_out[3u * 32u], heff[3u * 32u];
        for (size_t i = 0u; i < 32u; i++) {
            m_in[i] = 0.0f; m_in[32u + i] = 0.0f; m_in[64u + i] = 1.0f;
        }
        CHECK(bm_cpu_mag_llg_f32(m_in, NULL, NULL, m_in, NULL, NULL, &par, NULL) ==
              BM_ERR_ARG);
        CHECK(bm_cpu_mag_llg_f32(m_in, NULL, NULL, m_out, m_out, NULL, &par, NULL) ==
              BM_ERR_ARG);
        CHECK(bm_cpu_mag_llg_f32(m_in, NULL, NULL, m_out, heff, NULL, &par, NULL) ==
              BM_OK);
        m_in[0] = 0.0f; m_in[32u] = 0.0f; m_in[64u] = 0.0f;
        CHECK(bm_cpu_mag_llg_f32(m_in, NULL, NULL, m_out, NULL, NULL, &par, NULL) ==
              BM_ERR_RANGE);
        m_in[1] = NAN;
        CHECK(bm_cpu_mag_llg_f32(m_in, NULL, NULL, m_out, NULL, NULL, &par, NULL) ==
              BM_ERR_NONFINITE);
    }

    // Pillar 2: Demag
    {
        bm_mag_demag_params par =
            bm_mag_demag_params_default(4u, 4u, 2u, 5e-9f, 5e-9f, 5e-9f);
        CHECK(bm_mag_demag_params_check(&par) == BM_OK);
        CHECK(bm_mag_demag_params_check(NULL) == BM_ERR_ARG);
        bm_mag_demag_params bad = par;
        bad.nx = 0u; bad.m_s = NAN;
        CHECK(bm_mag_demag_params_check(&bad) == BM_ERR_NONFINITE);
        bad = par; bad.dx = 1.0f; bad.dz = 1e-8f;
        CHECK(bm_mag_demag_params_check(&bad) == BM_ERR_RANGE);
        bad = par; bad.mu0 = 1e20f; bad.m_s = 1e25f;
        CHECK(bm_mag_demag_params_check(&bad) == BM_ERR_RANGE);
        float m_in[3u * 32u], hd[3u * 32u];
        memset(m_in, 0, sizeof m_in);
        CHECK(bm_cpu_mag_demag_f32(m_in, m_in, NULL, &par, NULL) == BM_ERR_ARG);
        m_in[5] = NAN;
        CHECK(bm_cpu_mag_demag_f32(m_in, hd, NULL, &par, NULL) ==
              BM_ERR_NONFINITE);
    }

    // Pillar 3: Skyrmion
    {
        bm_mag_skyrmion_params par =
            bm_mag_skyrmion_params_default(8u, 8u, 2u, 2e-9f, 5e-14f);
        CHECK(bm_mag_skyrmion_params_check(&par) == BM_OK);
        bm_mag_skyrmion_params bad = par;
        bad.nx = 2u; bad.d_dmi = NAN;
        CHECK(bm_mag_skyrmion_params_check(&bad) == BM_ERR_NONFINITE);
        bad = par; bad.nx = 3u;
        CHECK(bm_mag_skyrmion_params_check(&bad) == BM_ERR_RANGE);
        bad = par; bad.dx = 1e-25f;
        CHECK(bm_mag_skyrmion_params_check(&bad) == BM_ERR_RANGE);
        // Zero SOT with zero j_dir succeeds
        bm_mag_skyrmion_params zc = par;
        zc.sot_dl = 0.0f; zc.sot_fl = 0.0f;
        zc.j_dir[0] = 0.0f; zc.j_dir[1] = 0.0f;
        CHECK(bm_mag_skyrmion_params_check(&zc) == BM_OK);
        zc.sot_dl = 1e4f;
        CHECK(bm_mag_skyrmion_params_check(&zc) == BM_ERR_RANGE);
        float m_in[3u * 64u], m_out[3u * 64u];
        for (size_t i = 0u; i < 64u; i++) {
            m_in[i] = 0.0f; m_in[64u + i] = 0.0f; m_in[128u + i] = 1.0f;
        }
        CHECK(bm_cpu_mag_skyrmion_f32(m_in, m_in, NULL, NULL, NULL, &par, NULL) ==
              BM_ERR_ARG);
        CHECK(bm_cpu_mag_skyrmion_f32(m_in, m_out, NULL, NULL, NULL, &par, NULL) ==
              BM_OK);
    }

    // Pillar 4: Hysteresis
    {
        bm_mag_hysteresis_params par =
            bm_mag_hysteresis_params_default(4u, 16u, 2e6f);
        CHECK(bm_mag_hysteresis_params_check(&par) == BM_OK);
        bm_mag_hysteresis_params bad = par;
        bad.n_field_steps = 1u; bad.h_max = NAN;
        CHECK(bm_mag_hysteresis_params_check(&bad) == BM_ERR_NONFINITE);
        bad = par; bad.n_field_steps = 1u;
        CHECK(bm_mag_hysteresis_params_check(&bad) == BM_ERR_RANGE);
        float grains[16] = {
            0.2f, 5e5f, 1e6f, 0.0f,
            0.3f, 5e5f, -1.0f, 0.0f, // RANGE
            0.4f, 5e5f, 1e6f, 0.0f,
            0.5f, 5e5f, 1e6f, 0.0f,
        };
        float loop_buf[4u * 32u], met[16];
        CHECK(bm_cpu_mag_hysteresis_f32(grains, loop_buf, loop_buf, NULL, &par,
                                        NULL) == BM_ERR_ARG);
        CHECK(bm_cpu_mag_hysteresis_f32(grains, loop_buf, met, NULL, &par,
                                        NULL) == BM_ERR_RANGE);
        grains[12] = NAN;
        CHECK(bm_cpu_mag_hysteresis_f32(grains, loop_buf, met, NULL, &par,
                                        NULL) == BM_ERR_NONFINITE);
    }

    // Pillar 5: GNEB
    {
        bm_mag_gneb_params par = bm_mag_gneb_params_default(2u, 8u, 1u, 16u);
        CHECK(bm_mag_gneb_params_check(&par) == BM_OK);
        bm_mag_gneb_params bad = par;
        bad.n_images = 2u; bad.tol = NAN;
        CHECK(bm_mag_gneb_params_check(&bad) == BM_ERR_NONFINITE);
        bad = par; bad.n_images = 2u;
        CHECK(bm_mag_gneb_params_check(&bad) == BM_ERR_RANGE);
        bad = par; bad.n_spins = BM_MAG_MAX_GNEB_SPINS + 1u;
        CHECK(bm_mag_gneb_params_check(&bad) == BM_ERR_RANGE);

        float sys[20] = {
            0.0f, 0.0f, 0.0f, 0.0f, 1e6f, 1e-24f, 0.0f, 0.0f, 1e5f, 0.0f,
            0.0f, 0.0f, 1.0f, 5e5f, 1e6f, 1e-24f, 0.0f, 0.0f, 0.0f, 0.0f,
        };
        float pin[2u * 8u * 3u], pout[2u * 8u * 3u], en[16], bar[8];
        for (uint32_t s = 0u; s < 2u; s++) {
            for (uint32_t k = 0u; k < 8u; k++) {
                double th = MAG_T_PI * (double)k / 7.0;
                size_t o = ((size_t)s * 8u + k) * 3u;
                pin[o] = (float)sin(th);
                pin[o + 1u] = 0.0f;
                pin[o + 2u] = (float)cos(th);
            }
        }
        // k_u == 0 with u_ani == (0,0,0) must succeed (zero-coeff test!)
        CHECK(bm_cpu_mag_gneb_f32(sys, pin, pout, en, bar, NULL, &par, NULL) ==
              BM_OK);
        CHECK(bm_cpu_mag_gneb_f32(sys, pin, pin, en, bar, NULL, &par, NULL) ==
              BM_ERR_ARG);
        sys[3] = 5e5f; // nonzero k_u with zero u_ani -> RANGE
        CHECK(bm_cpu_mag_gneb_f32(sys, pin, pout, en, bar, NULL, &par, NULL) ==
              BM_ERR_RANGE);
        sys[13] = NAN; // NONFINITE > RANGE
        CHECK(bm_cpu_mag_gneb_f32(sys, pin, pout, en, bar, NULL, &par, NULL) ==
              BM_ERR_NONFINITE);
    }

    // Pillar 6: Thermal
    {
        bm_mag_thermal_params par =
            bm_mag_thermal_params_default(8u, 16u, 1e-13f, 188ull);
        CHECK(bm_mag_thermal_params_check(&par) == BM_OK);
        bm_mag_thermal_params bad = par;
        bad.n_spins = 0u; bad.temp_k = NAN;
        CHECK(bm_mag_thermal_params_check(&bad) == BM_ERR_NONFINITE);
        bad = par; bad.vol = 1e-38f; bad.temp_k = 1e30f;
        CHECK(bm_mag_thermal_params_check(&bad) == BM_ERR_RANGE);
        // Zero temperature & zero damping (no 0 * Inf!)
        bm_mag_thermal_params zc = par;
        zc.temp_k = 0.0f; zc.alpha = 0.0f;
        CHECK(bm_mag_thermal_params_check(&zc) == BM_OK);
        float m_in[24], m_out[24], sp[64];
        for (uint32_t i = 0u; i < 8u; i++) {
            m_in[3u * i] = 0.0f; m_in[3u * i + 1u] = 0.0f; m_in[3u * i + 2u] = 1.0f;
            float *r = sp + 8u * i;
            r[0] = 1e5f; r[1] = 1e6f; r[2] = 1e-24f; r[3] = 0.1f;
            r[4] = 0.0f; r[5] = 0.0f; r[6] = 1e5f; r[7] = 300.0f;
        }
        CHECK(bm_cpu_mag_thermal_f32(m_in, NULL, m_in, NULL, &zc, NULL) ==
              BM_ERR_ARG);
        CHECK(bm_cpu_mag_thermal_f32(m_in, NULL, m_out, NULL, &zc, NULL) ==
              BM_OK);
        sp[1] = -1.0f;
        CHECK(bm_cpu_mag_thermal_f32(m_in, sp, m_out, NULL, &par, NULL) ==
              BM_ERR_RANGE);
        sp[15] = NAN;
        CHECK(bm_cpu_mag_thermal_f32(m_in, sp, m_out, NULL, &par, NULL) ==
              BM_ERR_NONFINITE);
    }
}

// ---------------------------------------------------------------------------
// 2. Pillar 1: LLG + STT Analytical Physics & Parity
// ---------------------------------------------------------------------------

static void test_llg_physics(void)
{
    // (a) Exact Larmor precession: alpha = 0, H = (0, 0, H0)
    {
        const uint32_t nx = 4u, ny = 4u, nz = 2u;
        const size_t vox = (size_t)nx * ny * nz;
        const float h0 = 1.0e5f;
        const float dt = 1.0e-12f;
        const uint32_t steps = 100u;
        bm_mag_llg_params par =
            bm_mag_llg_params_default(nx, ny, nz, steps, 5e-9f, dt);
        par.alpha = 0.0f;
        par.a_ex = 0.0f;
        par.k_u = 0.0f;
        par.h_ext[0] = 0.0f; par.h_ext[1] = 0.0f; par.h_ext[2] = h0;
        const double th0 = 0.7;
        float m_in[3u * 32u], m_out[3u * 32u];
        for (size_t i = 0u; i < vox; i++) {
            m_in[i] = (float)sin(th0);
            m_in[vox + i] = 0.0f;
            m_in[2u * vox + i] = (float)cos(th0);
        }
        bm_mag_info inf;
        CHECK(bm_cpu_mag_llg_f32(m_in, NULL, NULL, m_out, NULL, NULL, &par,
                                 &inf) == BM_OK);
        double omega = (double)par.gamma * (double)h0;
        double t_tot = (double)steps * (double)dt;
        double ex_x = sin(th0) * cos(omega * t_tot);
        double ex_y = sin(th0) * sin(omega * t_tot);
        double ex_z = cos(th0);
        double max_err = 0.0, max_nerr = 0.0;
        for (size_t i = 0u; i < vox; i++) {
            double mx = m_out[i], my = m_out[vox + i], mz = m_out[2u * vox + i];
            double e = sqrt((mx - ex_x) * (mx - ex_x) +
                            (my - ex_y) * (my - ex_y) +
                            (mz - ex_z) * (mz - ex_z));
            double ne = fabs(sqrt(mx * mx + my * my + mz * mz) - 1.0);
            if (e > max_err) max_err = e;
            if (ne > max_nerr) max_nerr = ne;
        }
        CHECK(max_err < 1e-5);
        CHECK(max_nerr < 1e-6);
    }

    // (b) Exact Gilbert damping switching law:
    //     tan(theta(t)/2) = tan(theta0/2) * exp(-alpha*gamma*H0/(1+alpha^2) * t)
    {
        const uint32_t nx = 4u, ny = 4u, nz = 1u;
        const size_t vox = 16u;
        const float h0 = 2.0e5f, alpha = 0.25f, dt = 1.0e-12f;
        const uint32_t steps = 200u;
        bm_mag_llg_params par =
            bm_mag_llg_params_default(nx, ny, nz, steps, 5e-9f, dt);
        par.alpha = alpha;
        par.a_ex = 0.0f; par.k_u = 0.0f;
        par.h_ext[0] = 0.0f; par.h_ext[1] = 0.0f; par.h_ext[2] = h0;
        const double th0 = 2.2;
        float m_in[48], m_out[48];
        for (size_t i = 0u; i < vox; i++) {
            m_in[i] = (float)sin(th0);
            m_in[vox + i] = 0.0f;
            m_in[2u * vox + i] = (float)cos(th0);
        }
        CHECK(bm_cpu_mag_llg_f32(m_in, NULL, NULL, m_out, NULL, NULL, &par,
                                 NULL) == BM_OK);
        double t_tot = (double)steps * (double)dt;
        double rate =
            ((double)alpha * (double)par.gamma * (double)h0) /
            (1.0 + (double)alpha * (double)alpha);
        double th_ex = 2.0 * atan(tan(0.5 * th0) * exp(-rate * t_tot));
        double th_got = acos(fmin(1.0, fmax(-1.0, (double)m_out[2u * vox])));
        CHECK(fabs(th_got - th_ex) < 1e-5);
    }

    // (c) Zero-torque uniform equilibrium & Slonczewski anti-damping threshold
    {
        const uint32_t nx = 4u, ny = 4u, nz = 2u;
        const size_t vox = 32u;
        bm_mag_llg_params par =
            bm_mag_llg_params_default(nx, ny, nz, 40u, 5e-9f, 5e-13f);
        par.alpha = 0.1f;
        par.h_ext[0] = 0.0f; par.h_ext[1] = 0.0f; par.h_ext[2] = 1.0e5f;
        float m_eq[96], m_out[96];
        for (size_t i = 0u; i < vox; i++) {
            m_eq[i] = 0.0f; m_eq[vox + i] = 0.0f; m_eq[2u * vox + i] = 1.0f;
        }
        CHECK(bm_cpu_mag_llg_f32(m_eq, NULL, NULL, m_out, NULL, NULL, &par,
                                 NULL) == BM_OK);
        CHECK(max_abs_diff(m_eq, m_out, 3u * vox) < 1e-6);

        // Anti-damping threshold: H_c = alpha * H0
        par.a_ex = 0.0f; par.k_u = 0.0f;
        par.p_spin[0] = 0.0f; par.p_spin[1] = 0.0f; par.p_spin[2] = 1.0f;
        const double th_init = 0.25;
        for (size_t i = 0u; i < vox; i++) {
            m_eq[i] = (float)sin(th_init);
            m_eq[vox + i] = 0.0f;
            m_eq[2u * vox + i] = (float)cos(th_init);
        }
        // Below threshold: stt_dl = +0.5 * alpha * H0 -> decays toward +z
        par.stt_dl = 0.5f * par.alpha * par.h_ext[2];
        CHECK(bm_cpu_mag_llg_f32(m_eq, NULL, NULL, m_out, NULL, NULL, &par,
                                 NULL) == BM_OK);
        CHECK(m_out[2u * vox] > m_eq[2u * vox] + 1e-4f);
        // Above threshold: stt_dl = +1.8 * alpha * H0 -> anti-damping grows cone
        par.stt_dl = 1.8f * par.alpha * par.h_ext[2];
        CHECK(bm_cpu_mag_llg_f32(m_eq, NULL, NULL, m_out, NULL, NULL, &par,
                                 NULL) == BM_OK);
        CHECK(m_out[2u * vox] < m_eq[2u * vox] - 1e-4f);
    }

    // (d) 3D Exchange + Anisotropy + STT + Periodic/Neumann + Heun/RK4: 1T == 10T
    {
        const uint32_t nx = 10u, ny = 9u, nz = 6u;
        const size_t vox = (size_t)nx * ny * nz;
        float *m_in = (float *)malloc(3u * vox * sizeof(float));
        float *h_in = (float *)malloc(3u * vox * sizeof(float));
        float *p_in = (float *)malloc(3u * vox * sizeof(float));
        float *m1 = (float *)malloc(3u * vox * sizeof(float));
        float *m10 = (float *)malloc(3u * vox * sizeof(float));
        float *he1 = (float *)malloc(3u * vox * sizeof(float));
        float *he10 = (float *)malloc(3u * vox * sizeof(float));
        float *en1 = (float *)malloc(vox * sizeof(float));
        float *en10 = (float *)malloc(vox * sizeof(float));
        uint64_t seed = 18801ull;
        for (size_t i = 0u; i < vox; i++) {
            rng_dir3(&seed, &m_in[i], &m_in[vox + i], &m_in[2u * vox + i]);
            h_in[i] = (float)(2e4 * (rng_u01(&seed) - 0.5));
            h_in[vox + i] = (float)(2e4 * (rng_u01(&seed) - 0.5));
            h_in[2u * vox + i] = (float)(5e4 * (rng_u01(&seed) - 0.5));
            rng_dir3(&seed, &p_in[i], &p_in[vox + i], &p_in[2u * vox + i]);
        }
        for (int ic = 0; ic < 2; ic++) {
            bm_mag_llg_params par =
                bm_mag_llg_params_default(nx, ny, nz, 8u, 4e-9f, 5e-14f);
            par.bc = ic == 0 ? BM_MAG_BC_NEUMANN : BM_MAG_BC_PERIODIC;
            par.integrator = ic == 0 ? BM_MAG_INT_RK4 : BM_MAG_INT_HEUN;
            par.stt_dl = 2.5e4f;
            par.stt_fl = -1.0e4f;
            bm_mag_info i1, i10;
            par.threads = 1u;
            CHECK(bm_cpu_mag_llg_f32(m_in, h_in, p_in, m1, he1, en1, &par, &i1) ==
                  BM_OK);
            par.threads = 10u;
            CHECK(bm_cpu_mag_llg_f32(m_in, h_in, p_in, m10, he10, en10, &par,
                                     &i10) == BM_OK);
            CHECK(max_abs_diff(m1, m10, 3u * vox) < 1e-6);
            CHECK(max_abs_diff(he1, he10, 3u * vox) < 1e-5);
            CHECK(max_abs_diff(en1, en10, vox) < 1e-5);
            CHECK(fabs(i1.total_value - i10.total_value) <=
                  1e-5 * fabs(i1.total_value) + 1e-20);
        }
        free(m_in); free(h_in); free(p_in); free(m1); free(m10);
        free(he1); free(he10); free(en1); free(en10);
    }
}

// ---------------------------------------------------------------------------
// 3. Pillar 2: 2D/3D Newell FFT Demagnetization Physics & Direct Parity
// ---------------------------------------------------------------------------

static void test_demag_physics(void)
{
    // (a) Single-cell cube: Nxx = Nyy = Nzz = 1/3, Tr = 1
    {
        bm_mag_demag_params par =
            bm_mag_demag_params_default(1u, 1u, 1u, 5e-9f, 5e-9f, 5e-9f);
        float m_in[3] = {1.0f, 0.0f, 0.0f};
        float hd[3];
        bm_mag_info inf;
        CHECK(bm_cpu_mag_demag_f32(m_in, hd, NULL, &par, &inf) == BM_OK);
        CHECK(fabs(hd[0] / (-par.m_s) - 1.0 / 3.0) < 1e-6);
        CHECK(fabs(hd[1]) < 1e-6 && fabs(hd[2]) < 1e-6);
        CHECK(fabs(inf.aux_value - 1.0) < 1e-6);
        CHECK(inf.total_value > 0.0);

        // Anisotropic prism self-trace == 1.0
        bm_mag_demag_params aniso =
            bm_mag_demag_params_default(1u, 1u, 1u, 2e-9f, 5e-9f, 1e-9f);
        CHECK(bm_cpu_mag_demag_f32(m_in, hd, NULL, &aniso, &inf) == BM_OK);
        CHECK(fabs(inf.aux_value - 1.0) < 1e-6);
    }

    // (b) Thin-film limit: Lx, Ly >> Lz -> Hd_z -> -Ms*mz, Hd_x -> 0
    {
        const uint32_t nx = 64u, ny = 64u, nz = 1u;
        const size_t n = (size_t)nx * ny;
        bm_mag_demag_params par =
            bm_mag_demag_params_default(nx, ny, nz, 20e-9f, 20e-9f, 1e-9f);
        float *m_in = (float *)calloc(3u * n, sizeof(float));
        float *hd = (float *)malloc(3u * n * sizeof(float));
        for (size_t i = 0u; i < n; i++) m_in[2u * n + i] = 1.0f;
        bm_mag_info inf;
        CHECK(bm_cpu_mag_demag_f32(m_in, hd, NULL, &par, &inf) == BM_OK);
        size_t ctr = 32u * nx + 32u;
        double ratio_z = (double)hd[2u * n + ctr] / (-(double)par.m_s);
        CHECK(ratio_z > 0.98 && ratio_z < 1.001);
        CHECK(inf.total_value > 0.0);

        // In-plane uniform magnetization in thin film -> small demag at center
        memset(m_in, 0, 3u * n * sizeof(float));
        for (size_t i = 0u; i < n; i++) m_in[i] = 1.0f;
        CHECK(bm_cpu_mag_demag_f32(m_in, hd, NULL, &par, NULL) == BM_OK);
        CHECK(fabs((double)hd[ctr]) / (double)par.m_s < 0.02);
        free(m_in); free(hd);
    }

    // (c) Direct O(N^2) Newell summation parity on non-pow2 2D (6x5x1) & 3D (4x5x3)
    {
        const uint32_t dims[2][3] = {{6u, 5u, 1u}, {4u, 5u, 3u}};
        uint64_t seed = 18802ull;
        for (int dc = 0; dc < 2; dc++) {
            uint32_t nx = dims[dc][0], ny = dims[dc][1], nz = dims[dc][2];
            size_t vox = (size_t)nx * ny * nz;
            bm_mag_demag_params par =
                bm_mag_demag_params_default(nx, ny, nz, 4e-9f, 5e-9f, 3e-9f);
            float *m_in = (float *)malloc(3u * vox * sizeof(float));
            float *hd_ref = (float *)malloc(3u * vox * sizeof(float));
            float *hd1 = (float *)malloc(3u * vox * sizeof(float));
            float *hd10 = (float *)malloc(3u * vox * sizeof(float));
            float *en1 = (float *)malloc(vox * sizeof(float));
            for (size_t i = 0u; i < vox; i++) {
                rng_dir3(&seed, &m_in[i], &m_in[vox + i], &m_in[2u * vox + i]);
            }
            ref_demag_direct_d(m_in, hd_ref, &par);
            par.threads = 1u;
            bm_mag_info i1, i10;
            CHECK(bm_cpu_mag_demag_f32(m_in, hd1, en1, &par, &i1) == BM_OK);
            par.threads = 10u;
            CHECK(bm_cpu_mag_demag_f32(m_in, hd10, NULL, &par, &i10) == BM_OK);
            CHECK(rel_l2_diff(hd1, hd_ref, 3u * vox) < 1e-5);
            CHECK(rel_l2_diff(hd1, hd10, 3u * vox) < 1e-6);
            CHECK(i1.total_value > 0.0);
            free(m_in); free(hd_ref); free(hd1); free(hd10); free(en1);
        }
    }

    // (d) Exact magnetostatic reciprocity theorem on 3D grid (8x7x5)
    {
        const uint32_t nx = 8u, ny = 7u, nz = 5u;
        const size_t vox = (size_t)nx * ny * nz;
        bm_mag_demag_params par =
            bm_mag_demag_params_default(nx, ny, nz, 5e-9f, 4e-9f, 6e-9f);
        float *m_a = (float *)malloc(3u * vox * sizeof(float));
        float *m_b = (float *)malloc(3u * vox * sizeof(float));
        float *hd_a = (float *)malloc(3u * vox * sizeof(float));
        float *hd_b = (float *)malloc(3u * vox * sizeof(float));
        uint64_t seed = 18803ull;
        for (size_t i = 0u; i < vox; i++) {
            rng_dir3(&seed, &m_a[i], &m_a[vox + i], &m_a[2u * vox + i]);
            rng_dir3(&seed, &m_b[i], &m_b[vox + i], &m_b[2u * vox + i]);
        }
        CHECK(bm_cpu_mag_demag_f32(m_a, hd_a, NULL, &par, NULL) == BM_OK);
        CHECK(bm_cpu_mag_demag_f32(m_b, hd_b, NULL, &par, NULL) == BM_OK);
        double dot_ab = 0.0, dot_ba = 0.0, norm_ab = 0.0;
        for (size_t i = 0u; i < 3u * vox; i++) {
            dot_ab += (double)m_a[i] * (double)hd_b[i];
            dot_ba += (double)m_b[i] * (double)hd_a[i];
            norm_ab += fabs((double)m_a[i] * (double)hd_b[i]);
        }
        CHECK(fabs(dot_ab - dot_ba) <= 1e-5 * fmax(1.0, norm_ab));
        free(m_a); free(m_b); free(hd_a); free(hd_b);
    }
}

// ---------------------------------------------------------------------------
// 4. Pillar 3: Chiral DMI Skyrmions, Berg-Luscher Q & Skyrmion Hall Effect
// ---------------------------------------------------------------------------

static void test_skyrmion_physics(void)
{
    // (a) Exact quantized Berg-Luscher topological charge Q = 0, -1, +1
    {
        const uint32_t nx = 48u, ny = 48u;
        const size_t n = (size_t)nx * ny;
        float *m_in = (float *)malloc(3u * n * sizeof(float));
        float *m_out = (float *)malloc(3u * n * sizeof(float));
        float *qd = (float *)malloc(n * sizeof(float));
        float met[4];
        bm_mag_skyrmion_params par =
            bm_mag_skyrmion_params_default(nx, ny, 1u, 2e-9f, 1e-16f);
        par.bc = BM_MAG_BC_PERIODIC;

        // Uniform FM -> Q = 0
        for (size_t i = 0u; i < n; i++) {
            m_in[i] = 0.0f; m_in[n + i] = 0.0f; m_in[2u * n + i] = 1.0f;
        }
        bm_mag_info inf;
        CHECK(bm_cpu_mag_skyrmion_f32(m_in, m_out, qd, NULL, met, &par, &inf) ==
              BM_OK);
        CHECK(fabs(met[0]) < 1e-6 && fabs(inf.aux_value) < 1e-6);

        // Neel skyrmion (polarity = +1 background -> core at -z -> Q = -1)
        fill_skyrmion_tex(m_in, nx, ny, 24.0, 24.0, 6.0, 0.0, 1.0);
        CHECK(bm_cpu_mag_skyrmion_f32(m_in, m_out, qd, NULL, met, &par, &inf) ==
              BM_OK);
        CHECK(fabs(fabs((double)met[0]) - 1.0) < 1e-4);
        CHECK(fabs((double)met[1] - 24.0 * (double)par.dx) < 0.25 * (double)par.dx);
        CHECK(fabs((double)met[2] - 24.0 * (double)par.dy) < 0.25 * (double)par.dy);
        double q_neel = (double)met[0];

        // Inverted polarity core -> exact opposite Q
        fill_skyrmion_tex(m_in, nx, ny, 24.0, 24.0, 6.0, 0.0, -1.0);
        CHECK(bm_cpu_mag_skyrmion_f32(m_in, m_out, NULL, NULL, met, &par, NULL) ==
              BM_OK);
        CHECK(fabs((double)met[0] + q_neel) < 1e-4);

        // Bulk Bloch skyrmion (helicity = pi/2) -> exact |Q| = 1
        par.dmi_type = BM_MAG_DMI_BULK;
        fill_skyrmion_tex(m_in, nx, ny, 24.0, 24.0, 6.0, 0.5 * MAG_T_PI, 1.0);
        CHECK(bm_cpu_mag_skyrmion_f32(m_in, m_out, NULL, NULL, met, &par, NULL) ==
              BM_OK);
        CHECK(fabs(fabs((double)met[0]) - 1.0) < 1e-4);
        free(m_in); free(m_out); free(qd);
    }

    // (b) Exact monotonic energy descent (dE/dt <= 0) for BOTH Periodic & Neumann
    //     and BOTH Interfacial & Bulk DMI
    {
        const uint32_t nx = 24u, ny = 24u;
        const size_t n = (size_t)nx * ny;
        float *m_cur = (float *)malloc(3u * n * sizeof(float));
        float *m_nxt = (float *)malloc(3u * n * sizeof(float));
        for (int ic = 0; ic < 4; ic++) {
            bm_mag_skyrmion_params par =
                bm_mag_skyrmion_params_default(nx, ny, 6u, 2e-9f, 5e-14f);
            par.dmi_type = (ic & 1) ? BM_MAG_DMI_BULK : BM_MAG_DMI_INTERFACIAL;
            par.bc = (ic & 2) ? BM_MAG_BC_PERIODIC : BM_MAG_BC_NEUMANN;
            par.alpha = 0.5f;
            par.sot_dl = 0.0f; par.sot_fl = 0.0f;
            par.u_zl[0] = 0.0f; par.u_zl[1] = 0.0f;
            fill_skyrmion_tex(m_cur, nx, ny, 12.0, 12.0, 4.0,
                              (ic & 1) ? 0.5 * MAG_T_PI : 0.0, 1.0);
            double prev_e = INFINITY;
            for (int ck = 0; ck < 5; ck++) {
                bm_mag_info inf;
                CHECK(bm_cpu_mag_skyrmion_f32(m_cur, m_nxt, NULL, NULL, NULL,
                                              &par, &inf) == BM_OK);
                if (ck > 0) {
                    CHECK(inf.total_value <= prev_e + 1e-6 * fabs(prev_e));
                }
                prev_e = inf.total_value;
                memcpy(m_cur, m_nxt, 3u * n * sizeof(float));
            }
        }
        free(m_cur); free(m_nxt);
    }

    // (c) Chiral helix wavevector k* = |D|/(2*A_ex) lowers energy below FM
    {
        const uint32_t nx = 64u, ny = 4u;
        const size_t n = (size_t)nx * ny;
        bm_mag_skyrmion_params par =
            bm_mag_skyrmion_params_default(nx, ny, 1u, 2e-9f, 1e-16f);
        par.bc = BM_MAG_BC_PERIODIC;
        par.a_ex = 1.5e-11f;
        par.k_u = 0.0f;
        par.h_ext[0] = par.h_ext[1] = par.h_ext[2] = 0.0f;
        // Choose D so k* = 2*pi*2 / (nx * dx)
        double k_star = 2.0 * MAG_T_TWO_PI / ((double)nx * (double)par.dx);
        par.d_dmi = (float)(2.0 * (double)par.a_ex * k_star);

        float *m_in = (float *)malloc(3u * n * sizeof(float));
        float *m_out = (float *)malloc(3u * n * sizeof(float));
        double e_vals[5];
        for (int nw = 0; nw <= 4; nw++) {
            double kw = (double)nw * MAG_T_TWO_PI / ((double)nx * (double)par.dx);
            for (uint32_t y = 0u; y < ny; y++) {
                for (uint32_t x = 0u; x < nx; x++) {
                    double ang = kw * (double)x * (double)par.dx;
                    size_t idx = (size_t)y * nx + x;
                    // Test opposite signs of cycloid helicity; pick lower
                    m_in[idx] = (float)sin(ang);
                    m_in[n + idx] = 0.0f;
                    m_in[2u * n + idx] = (float)cos(ang);
                }
            }
            bm_mag_info inf_p, inf_m;
            CHECK(bm_cpu_mag_skyrmion_f32(m_in, m_out, NULL, NULL, NULL, &par,
                                          &inf_p) == BM_OK);
            for (size_t i = 0u; i < n; i++) m_in[i] = -m_in[i];
            CHECK(bm_cpu_mag_skyrmion_f32(m_in, m_out, NULL, NULL, NULL, &par,
                                          &inf_m) == BM_OK);
            e_vals[nw] = fmin(inf_p.total_value, inf_m.total_value);
        }
        // Minimum energy occurs at nw == 2 (k = k* = D/(2*A_ex))
        CHECK(e_vals[2] < e_vals[0]);
        CHECK(e_vals[2] < e_vals[1]);
        CHECK(e_vals[2] < e_vals[3]);
        CHECK(e_vals[2] < e_vals[4]);
        free(m_in); free(m_out);
    }

    // (d) Skyrmion Hall deflection sign inversion under Q -> -Q (SOT & Zhang-Li)
    //     + 1T == 10T parity
    {
        const uint32_t nx = 40u, ny = 40u;
        const size_t n = (size_t)nx * ny;
        float *m_in = (float *)malloc(3u * n * sizeof(float));
        float *m_out1 = (float *)malloc(3u * n * sizeof(float));
        float *m_out10 = (float *)malloc(3u * n * sizeof(float));
        float met_pos[4], met_neg[4];

        for (int drv = 0; drv < 2; drv++) {
            bm_mag_skyrmion_params par =
                bm_mag_skyrmion_params_default(nx, ny, 40u, 2e-9f, 5e-14f);
            par.bc = BM_MAG_BC_PERIODIC;
            par.alpha = 0.1f;
            par.h_ext[2] = 0.0f;
            if (drv == 0) {
                // SOT drive along +x
                par.sot_dl = 1.2e5f;
                par.j_dir[0] = 1.0f; par.j_dir[1] = 0.0f;
            } else {
                // Zhang-Li STT drive along +x with beta != alpha
                par.u_zl[0] = 80.0f; par.u_zl[1] = 0.0f;
                par.beta_zl = 0.35f;
            }
            const double y0 = 20.0 * (double)par.dy;
            // Q = -1 (polarity +1 background)
            fill_skyrmion_tex(m_in, nx, ny, 20.0, 20.0, 5.0, 0.0, 1.0);
            par.threads = 1u;
            CHECK(bm_cpu_mag_skyrmion_f32(m_in, m_out1, NULL, NULL, met_neg,
                                          &par, NULL) == BM_OK);
            par.threads = 10u;
            CHECK(bm_cpu_mag_skyrmion_f32(m_in, m_out10, NULL, NULL, NULL,
                                          &par, NULL) == BM_OK);
            CHECK(max_abs_diff(m_out1, m_out10, 3u * n) < 1e-6);

            // Q = +1 (time-reversed spin configuration: m -> -m, keeping DMI chirality!)
            // Under m -> -m: E_ex, E_ani, E_dmi, F_SOT (with j unchanged), and
            // Zhang-Li drag (with u unchanged) keep driving force while G -> -G
            // strictly reverses the transverse Skyrmion Hall velocity!
            for (size_t i = 0u; i < 3u * n; i++) m_in[i] = -m_in[i];
            CHECK(bm_cpu_mag_skyrmion_f32(m_in, m_out1, NULL, NULL, met_pos,
                                          &par, NULL) == BM_OK);
            double dy_neg = (double)met_neg[2] - y0;
            double dy_pos = (double)met_pos[2] - y0;
            CHECK(fabs(dy_neg) > 1e-12 && fabs(dy_pos) > 1e-12);
            CHECK(dy_neg * dy_pos < 0.0);
            CHECK(fabs(dy_neg + dy_pos) <= 1e-2 * fabs(dy_neg));
        }
        free(m_in); free(m_out1); free(m_out10);
    }
}

// ---------------------------------------------------------------------------
// 5. Pillar 4: Stoner-Wohlfarth Hysteresis Astroid, Symmetry & Parity
// ---------------------------------------------------------------------------

static void test_hysteresis_physics(void)
{
    const uint32_t nf = 256u;
    const float ms = 1.0e6f;
    const float ku = 5.0e5f;
    const double hk = (2.0 * (double)ku) / ((double)BM_MAG_MU0 * (double)ms);
    const double angles_deg[7] = {0.0, 15.0, 30.0, 45.0, 60.0, 75.0, 90.0};
    float grains[7u * 4u];
    for (uint32_t g = 0u; g < 7u; g++) {
        grains[4u * g + 0u] = (float)(angles_deg[g] * MAG_T_PI / 180.0);
        grains[4u * g + 1u] = ku;
        grains[4u * g + 2u] = ms;
        grains[4u * g + 3u] = 0.0f;
    }
    bm_mag_hysteresis_params par =
        bm_mag_hysteresis_params_default(7u, nf, (float)(1.5 * hk));
    float *loop1 = (float *)malloc(7u * 2u * nf * sizeof(float));
    float *loop10 = (float *)malloc(7u * 2u * nf * sizeof(float));
    float *th1 = (float *)malloc(7u * 2u * nf * sizeof(float));
    float met1[28], met10[28];
    bm_mag_info i1, i10;

    par.threads = 1u;
    CHECK(bm_cpu_mag_hysteresis_f32(grains, loop1, met1, th1, &par, &i1) ==
          BM_OK);
    par.threads = 10u;
    CHECK(bm_cpu_mag_hysteresis_f32(grains, loop10, met10, NULL, &par, &i10) ==
          BM_OK);
    CHECK(max_abs_diff(loop1, loop10, 7u * 2u * nf) < 1e-6);
    CHECK(max_abs_diff(met1, met10, 28u) < 1e-6);

    // Exact astroid H_sw(psi) = H_K / (cos^(2/3)(psi) + sin^(2/3)(psi))^(3/2)
    for (uint32_t g = 0u; g < 6u; g++) {
        double psi = angles_deg[g] * MAG_T_PI / 180.0;
        double c23 = pow(fabs(cos(psi)), 2.0 / 3.0);
        double s23 = pow(fabs(sin(psi)), 2.0 / 3.0);
        double hsw_ex = hk * pow(c23 + s23, -1.5);
        double hsw_got = (double)met1[4u * g + 3u];
        CHECK(fabs(hsw_got - hsw_ex) / hsw_ex < 1e-4);
    }

    // Easy-axis square loop (psi = 0): Hc = Hk, Mr/Ms = 1, loss ~ 4*mu0*Ms*Hk
    CHECK(fabs((double)met1[0] - hk) / hk < 1e-2);
    CHECK(fabs((double)met1[1] - 1.0) < 1e-5);
    double loss_ex = 4.0 * (double)BM_MAG_MU0 * (double)ms * hk;
    CHECK(fabs((double)met1[2] - loss_ex) / loss_ex < 0.02);

    // Hard-axis reversible linear loop (psi = 90): m = clamp(H/Hk, -1, 1), loss = 0
    const float *lp90 = loop1 + 6u * 2u * nf;
    CHECK(fabs((double)met1[4u * 6u + 0u]) < 1e-4 * hk);
    CHECK(fabs((double)met1[4u * 6u + 1u]) < 1e-5);
    CHECK(fabs((double)met1[4u * 6u + 2u]) < 1e-4 * loss_ex);
    double max_lin_err = 0.0;
    for (uint32_t i = 0u; i < nf; i++) {
        double h = (double)par.h_max * (1.0 - 2.0 * (double)i / (double)(nf - 1u));
        double ex = fmin(1.0, fmax(-1.0, h / hk));
        double d = fabs((double)lp90[i] - ex);
        if (d > max_lin_err) max_lin_err = d;
    }
    CHECK(max_lin_err < 1e-4);

    // Exact branch inversion symmetry: M_down(-H_i) == -M_up(H_i)
    for (uint32_t g = 0u; g < 7u; g++) {
        const float *lp = loop1 + (size_t)g * 2u * nf;
        double sym_err = 0.0;
        for (uint32_t i = 0u; i < nf; i++) {
            double d = fabs((double)lp[i] + (double)lp[nf + i]);
            if (d > sym_err) sym_err = d;
        }
        CHECK(sym_err < 1e-4);
    }

    // Cubic anisotropy Kc != 0 sanity
    float gc[4] = {0.4f, 2e5f, ms, 1.5e5f};
    bm_mag_hysteresis_params pc =
        bm_mag_hysteresis_params_default(1u, 64u, (float)(2.0 * hk));
    float lc[128], mc[4];
    CHECK(bm_cpu_mag_hysteresis_f32(gc, lc, mc, NULL, &pc, NULL) == BM_OK);
    CHECK(isfinite(mc[0]) && isfinite(mc[1]) && mc[2] >= 0.0f);

    free(loop1); free(loop10); free(th1);
}

// ---------------------------------------------------------------------------
// 6. Pillar 5: CI-GNEB Analytical Barrier, Gradient & Manifold Constraints
// ---------------------------------------------------------------------------

static void test_gneb_physics(void)
{
    // (a) Exact analytical uniaxial reversal barrier:
    //     DeltaE_fwd = Ku*V*(1 - H/Hk)^2, DeltaE_rev = Ku*V*(1 + H/Hk)^2
    {
        const uint32_t B = 4u, P = 16u, Ns = 1u, iters = 160u;
        const float ku = 5.0e5f, ms = 1.0e6f, vol = 1.0e-24f;
        const double hk = (2.0 * (double)ku) / ((double)BM_MAG_MU0 * (double)ms);
        const double h_fracs[4] = {0.0, 0.2, 0.5, 0.8};
        float sys[4u * 10u];
        float pin[4u * 16u * 3u], pout[4u * 16u * 3u], tout[4u * 16u * 3u];
        float en[4u * 16u], bar[4u * 4u];
        for (uint32_t s = 0u; s < B; s++) {
            float *r = sys + 10u * s;
            r[0] = 0.0f; r[1] = 0.0f; r[2] = 1.0f;
            r[3] = ku; r[4] = ms; r[5] = vol;
            r[6] = 0.0f; r[7] = 0.0f; r[8] = (float)(h_fracs[s] * hk);
            r[9] = 0.0f;
            // Endpoints: m(0) = -z (metastable when H > 0), m(P-1) = +z (stable)
            for (uint32_t k = 0u; k < P; k++) {
                double th = MAG_T_PI * (1.0 - (double)k / (double)(P - 1u));
                double ph = 0.2 + 0.1 * (double)s;
                size_t o = ((size_t)s * P + k) * 3u;
                pin[o] = (float)(sin(th) * cos(ph));
                pin[o + 1u] = (float)(sin(th) * sin(ph));
                pin[o + 2u] = (float)cos(th);
            }
        }
        bm_mag_gneb_params par = bm_mag_gneb_params_default(B, P, Ns, iters);
        bm_mag_info inf;
        CHECK(bm_cpu_mag_gneb_f32(sys, pin, pout, en, bar, tout, &par, &inf) ==
              BM_OK);
        CHECK(inf.counts[0] == B);
        for (uint32_t s = 0u; s < B; s++) {
            double h_f = h_fracs[s];
            double de_fwd_ex = (double)ku * (double)vol * (1.0 - h_f) * (1.0 - h_f);
            double de_rev_ex = (double)ku * (double)vol * (1.0 + h_f) * (1.0 + h_f);
            double de_fwd = (double)bar[4u * s + 0u];
            double de_rev = (double)bar[4u * s + 1u];
            double ci_g = (double)bar[4u * s + 2u];
            CHECK(fabs(de_fwd - de_fwd_ex) / de_fwd_ex < 1e-4);
            CHECK(fabs(de_rev - de_rev_ex) / de_rev_ex < 1e-4);
            CHECK(ci_g < 1e-5);
            if (s == 0u) {
                CHECK(fabs(de_fwd - de_rev) / de_fwd_ex < 1e-5);
            }
            // Sphere norm and tangent orthogonality across every image
            for (uint32_t k = 0u; k < P; k++) {
                size_t o = ((size_t)s * P + k) * 3u;
                double mx = pout[o], my = pout[o + 1u], mz = pout[o + 2u];
                double tx = tout[o], ty = tout[o + 1u], tz = tout[o + 2u];
                CHECK(fabs(sqrt(mx * mx + my * my + mz * mz) - 1.0) < 1e-6);
                CHECK(fabs(mx * tx + my * ty + mz * tz) < 1e-5);
            }
        }
    }

    // (b) Coupled multi-spin chain (Ns = 4) & P = 40 (> 32) + 1T == 10T
    {
        const uint32_t B = 16u, P = 40u, Ns = 4u;
        bm_mag_gneb_params par = bm_mag_gneb_params_default(B, P, Ns, 80u);
        float *sys = (float *)malloc((size_t)B * 10u * sizeof(float));
        float *pin = (float *)malloc((size_t)B * P * Ns * 3u * sizeof(float));
        float *po1 = (float *)malloc((size_t)B * P * Ns * 3u * sizeof(float));
        float *po10 = (float *)malloc((size_t)B * P * Ns * 3u * sizeof(float));
        float *e1 = (float *)malloc((size_t)B * P * sizeof(float));
        float *e10 = (float *)malloc((size_t)B * P * sizeof(float));
        float *b1 = (float *)malloc((size_t)B * 4u * sizeof(float));
        float *b10 = (float *)malloc((size_t)B * 4u * sizeof(float));
        uint64_t seed = 18805ull;
        for (uint32_t s = 0u; s < B; s++) {
            float *r = sys + 10u * s;
            r[0] = 0.0f; r[1] = 0.0f; r[2] = 1.0f;
            r[3] = (float)(4e5 + 2e5 * rng_u01(&seed));
            r[4] = 1e6f; r[5] = 1e-24f;
            r[6] = 0.0f; r[7] = 0.0f; r[8] = (float)(1e5 * rng_u01(&seed));
            r[9] = 2.0e-19f;
            for (uint32_t k = 0u; k < P; k++) {
                double th = MAG_T_PI * (1.0 - (double)k / (double)(P - 1u));
                for (uint32_t sp = 0u; sp < Ns; sp++) {
                    double th_s = fmin(MAG_T_PI, fmax(0.0, th + 0.05 * (double)sp * sin(th)));
                    size_t o = (((size_t)s * P + k) * Ns + sp) * 3u;
                    pin[o] = (float)sin(th_s);
                    pin[o + 1u] = 0.0f;
                    pin[o + 2u] = (float)cos(th_s);
                }
            }
        }
        par.threads = 1u;
        CHECK(bm_cpu_mag_gneb_f32(sys, pin, po1, e1, b1, NULL, &par, NULL) ==
              BM_OK);
        par.threads = 10u;
        CHECK(bm_cpu_mag_gneb_f32(sys, pin, po10, e10, b10, NULL, &par, NULL) ==
              BM_OK);
        CHECK(max_abs_diff(po1, po10, (size_t)B * P * Ns * 3u) < 1e-6);
        CHECK(max_abs_diff(b1, b10, (size_t)B * 4u) < 1e-6);
        for (uint32_t s = 0u; s < B; s++) CHECK(b1[4u * s] > 0.0f);
        free(sys); free(pin); free(po1); free(po10);
        free(e1); free(e10); free(b1); free(b10);
    }
}

// ---------------------------------------------------------------------------
// 7. Pillar 6: Thermal sLLG Langevin Equilibrium, Equipartition & Parity
// ---------------------------------------------------------------------------

static void test_thermal_physics(void)
{
    // (a) T = 0 exact Gilbert damping parity & deterministic reproducibility
    {
        const uint32_t B = 32u;
        const float h0 = 2.0e5f, alpha = 0.25f, dt = 2.0e-13f;
        const uint32_t steps = 1000u;
        bm_mag_thermal_params par =
            bm_mag_thermal_params_default(B, steps, dt, 188ull);
        par.alpha = alpha; par.k_u = 0.0f; par.temp_k = 0.0f;
        par.h_ext[0] = 0.0f; par.h_ext[1] = 0.0f; par.h_ext[2] = h0;
        float m_in[96], m_out[96];
        const double th0 = 2.0;
        for (uint32_t i = 0u; i < B; i++) {
            m_in[3u * i] = (float)sin(th0);
            m_in[3u * i + 1u] = 0.0f;
            m_in[3u * i + 2u] = (float)cos(th0);
        }
        CHECK(bm_cpu_mag_thermal_f32(m_in, NULL, m_out, NULL, &par, NULL) ==
              BM_OK);
        double t_tot = (double)steps * (double)dt;
        double rate = ((double)alpha * (double)par.gamma * (double)h0) /
                      (1.0 + (double)alpha * (double)alpha);
        double th_ex = 2.0 * atan(tan(0.5 * th0) * exp(-rate * t_tot));
        double th_got = acos(fmin(1.0, fmax(-1.0, (double)m_out[2])));
        CHECK(fabs(th_got - th_ex) < 1e-4);
    }

    // (b) Exact analytical Langevin equilibrium: <mz> = coth(xi) - 1/xi
    //     across xi in {0.5, 2.0, 5.0}
    {
        const uint32_t B = 8192u;
        const double xis[3] = {0.5, 2.0, 5.0};
        float *m_in = (float *)malloc((size_t)B * 3u * sizeof(float));
        float *m_out = (float *)malloc((size_t)B * 3u * sizeof(float));
        float *avg = (float *)malloc((size_t)B * 4u * sizeof(float));
        uint64_t seed = 18806ull;
        for (uint32_t i = 0u; i < B; i++) {
            rng_dir3(&seed, &m_in[3u * i], &m_in[3u * i + 1u],
                     &m_in[3u * i + 2u]);
        }
        for (int ic = 0; ic < 3; ic++) {
            double xi = xis[ic];
            bm_mag_thermal_params par =
                bm_mag_thermal_params_default(B, 400u, 2.0e-12f, 18800ull + (uint64_t)ic);
            par.alpha = 0.5f;
            par.k_u = 0.0f;
            par.m_s = 1.0e6f;
            par.vol = 1.0e-25f;
            par.temp_k = 300.0f;
            double h_val = (xi * (double)par.k_b * (double)par.temp_k) /
                           ((double)par.mu0 * (double)par.m_s * (double)par.vol);
            par.h_ext[0] = 0.0f; par.h_ext[1] = 0.0f; par.h_ext[2] = (float)h_val;
            bm_mag_info inf;
            CHECK(bm_cpu_mag_thermal_f32(m_in, NULL, m_out, avg, &par, &inf) ==
                  BM_OK);
            double lang = 1.0 / tanh(xi) - 1.0 / xi;
            CHECK(fabs(inf.total_value - lang) < 0.025);
            // Verify exact S^2 norm on every spin
            double max_ne = 0.0;
            for (uint32_t i = 0u; i < B; i++) {
                double mx = m_out[3u * i], my = m_out[3u * i + 1u],
                       mz = m_out[3u * i + 2u];
                double ne = fabs(sqrt(mx * mx + my * my + mz * mz) - 1.0);
                if (ne > max_ne) max_ne = ne;
            }
            CHECK(max_ne < 1e-5);
        }

        // (c) Zero-field thermal equipartition: <mx^2>=<my^2>=<mz^2>=1/3
        {
            bm_mag_thermal_params par =
                bm_mag_thermal_params_default(B, 400u, 2.0e-12f, 18899ull);
            par.alpha = 0.5f; par.k_u = 0.0f; par.m_s = 1.0e6f;
            par.vol = 1.0e-25f; par.temp_k = 300.0f;
            par.h_ext[0] = par.h_ext[1] = par.h_ext[2] = 0.0f;
            // Start all spins polarized at +z to prove full thermalization!
            for (uint32_t i = 0u; i < B; i++) {
                m_in[3u * i] = 0.0f; m_in[3u * i + 1u] = 0.0f; m_in[3u * i + 2u] = 1.0f;
            }
            CHECK(bm_cpu_mag_thermal_f32(m_in, NULL, m_out, NULL, &par, NULL) ==
                  BM_OK);
            double sxx = 0.0, syy = 0.0, szz = 0.0, sx = 0.0, sy = 0.0, sz = 0.0;
            for (uint32_t i = 0u; i < B; i++) {
                double mx = m_out[3u * i], my = m_out[3u * i + 1u],
                       mz = m_out[3u * i + 2u];
                sx += mx; sy += my; sz += mz;
                sxx += mx * mx; syy += my * my; szz += mz * mz;
            }
            CHECK(fabs(sxx / (double)B - 1.0 / 3.0) < 0.025);
            CHECK(fabs(syy / (double)B - 1.0 / 3.0) < 0.025);
            CHECK(fabs(szz / (double)B - 1.0 / 3.0) < 0.025);
            CHECK(fabs(sx / (double)B) < 0.04);
            CHECK(fabs(sy / (double)B) < 0.04);
            CHECK(fabs(sz / (double)B) < 0.04);
        }

        // (d) 1T == 10T bit-exact reproducibility & heterogeneous spins_in
        {
            const uint32_t Bn = 128u;
            float *sp = (float *)malloc((size_t)Bn * 8u * sizeof(float));
            float *o1 = (float *)malloc((size_t)Bn * 3u * sizeof(float));
            float *o10 = (float *)malloc((size_t)Bn * 3u * sizeof(float));
            for (uint32_t i = 0u; i < Bn; i++) {
                float *r = sp + 8u * i;
                r[0] = 2e5f; r[1] = 1e6f; r[2] = 1e-24f; r[3] = 0.15f;
                r[4] = 1e4f; r[5] = -1e4f; r[6] = 8e4f; r[7] = 300.0f;
            }
            bm_mag_thermal_params par =
                bm_mag_thermal_params_default(Bn, 64u, 5e-13f, 7777ull);
            par.threads = 1u;
            CHECK(bm_cpu_mag_thermal_f32(m_in, sp, o1, NULL, &par, NULL) ==
                  BM_OK);
            par.threads = 10u;
            CHECK(bm_cpu_mag_thermal_f32(m_in, sp, o10, NULL, &par, NULL) ==
                  BM_OK);
            CHECK(max_abs_diff(o1, o10, (size_t)Bn * 3u) == 0.0);
            free(sp); free(o1); free(o10);
        }
        free(m_in); free(m_out); free(avg);
    }
}

// ---------------------------------------------------------------------------
// 8. 4-Thread CPU TSan Concurrency Stress Across All 6 Pillars
// ---------------------------------------------------------------------------

typedef struct cpu_stress_arg {
    uint32_t tid;
    int bad;
} cpu_stress_arg;

static void *cpu_stress_worker(void *arg)
{
    cpu_stress_arg *a = (cpu_stress_arg *)arg;
    uint64_t seed = 9000ull + (uint64_t)a->tid * 97ull;

    // 1. LLG
    {
        bm_mag_llg_params par =
            bm_mag_llg_params_default(6u, 6u, 2u, 4u, 5e-9f, 5e-14f);
        par.threads = 2u;
        float m_in[3u * 72u], m_out[3u * 72u];
        for (size_t i = 0u; i < 72u; i++) {
            rng_dir3(&seed, &m_in[i], &m_in[72u + i], &m_in[144u + i]);
        }
        if (bm_cpu_mag_llg_f32(m_in, NULL, NULL, m_out, NULL, NULL, &par,
                               NULL) != BM_OK) {
            a->bad = 1;
        }
    }
    // 2. Demag
    {
        bm_mag_demag_params par =
            bm_mag_demag_params_default(8u, 8u, 1u, 5e-9f, 5e-9f, 5e-9f);
        par.threads = 2u;
        float m_in[3u * 64u], hd[3u * 64u];
        for (size_t i = 0u; i < 64u; i++) {
            rng_dir3(&seed, &m_in[i], &m_in[64u + i], &m_in[128u + i]);
        }
        if (bm_cpu_mag_demag_f32(m_in, hd, NULL, &par, NULL) != BM_OK) {
            a->bad = 1;
        }
    }
    // 3. Skyrmion
    {
        bm_mag_skyrmion_params par =
            bm_mag_skyrmion_params_default(12u, 12u, 4u, 2e-9f, 5e-14f);
        par.threads = 2u;
        float m_in[3u * 144u], m_out[3u * 144u], met[4];
        fill_skyrmion_tex(m_in, 12u, 12u, 6.0, 6.0, 2.5, 0.0, 1.0);
        if (bm_cpu_mag_skyrmion_f32(m_in, m_out, NULL, NULL, met, &par, NULL) !=
            BM_OK) {
            a->bad = 1;
        }
    }
    // 4. Hysteresis
    {
        bm_mag_hysteresis_params par =
            bm_mag_hysteresis_params_default(16u, 32u, 2e6f);
        par.threads = 2u;
        float gr[64], lp[16u * 64u], met[64];
        for (uint32_t g = 0u; g < 16u; g++) {
            gr[4u * g] = 0.1f * (float)g; gr[4u * g + 1u] = 5e5f;
            gr[4u * g + 2u] = 1e6f; gr[4u * g + 3u] = 0.0f;
        }
        if (bm_cpu_mag_hysteresis_f32(gr, lp, met, NULL, &par, NULL) != BM_OK) {
            a->bad = 1;
        }
    }
    // 5. GNEB
    {
        bm_mag_gneb_params par = bm_mag_gneb_params_default(8u, 10u, 1u, 16u);
        par.threads = 2u;
        float sys[80], pin[240], pout[240], en[80], bar[32];
        for (uint32_t s = 0u; s < 8u; s++) {
            float *r = sys + 10u * s;
            r[0] = 0.0f; r[1] = 0.0f; r[2] = 1.0f;
            r[3] = 5e5f; r[4] = 1e6f; r[5] = 1e-24f;
            r[6] = 0.0f; r[7] = 0.0f; r[8] = 5e4f; r[9] = 0.0f;
            for (uint32_t k = 0u; k < 10u; k++) {
                double th = MAG_T_PI * (1.0 - (double)k / 9.0);
                size_t o = ((size_t)s * 10u + k) * 3u;
                pin[o] = (float)sin(th); pin[o + 1u] = 0.0f;
                pin[o + 2u] = (float)cos(th);
            }
        }
        if (bm_cpu_mag_gneb_f32(sys, pin, pout, en, bar, NULL, &par, NULL) !=
            BM_OK) {
            a->bad = 1;
        }
    }
    // 6. Thermal
    {
        bm_mag_thermal_params par =
            bm_mag_thermal_params_default(32u, 32u, 5e-13f, 555ull + a->tid);
        par.threads = 2u;
        float m_in[96], m_out[96];
        for (uint32_t i = 0u; i < 32u; i++) {
            rng_dir3(&seed, &m_in[3u * i], &m_in[3u * i + 1u],
                     &m_in[3u * i + 2u]);
        }
        if (bm_cpu_mag_thermal_f32(m_in, NULL, m_out, NULL, &par, NULL) !=
            BM_OK) {
            a->bad = 1;
        }
    }
    return NULL;
}

static void test_cpu_tsan_stress(void)
{
    pthread_t th[4];
    cpu_stress_arg args[4];
    for (uint32_t i = 0u; i < 4u; i++) {
        args[i].tid = i;
        args[i].bad = 0;
        CHECK(pthread_create(&th[i], NULL, cpu_stress_worker, &args[i]) == 0);
    }
    for (uint32_t i = 0u; i < 4u; i++) {
        CHECK(pthread_join(th[i], NULL) == 0);
        CHECK(args[i].bad == 0);
    }
}

// ---------------------------------------------------------------------------
// 9. Hardware Tests (mag_hw): GPU/HETERO/AUTO Parity, Private Buffers,
//    NONFINITE > RANGE, Single-Thread NaN, Single-CB _encode Chain,
//    HETERO Splits + 66-Call Recalibration, and Shared-Handle TSan Stress
// ---------------------------------------------------------------------------

static bm_mag_buf wrap_buf(id<MTLBuffer> b, size_t off)
{
    bm_mag_buf r = {(__bridge void *)b, off};
    return r;
}

static id<MTLBuffer> make_shared(id<MTLDevice> dev, size_t bytes)
{
    if (bytes < 64u) bytes = 64u;
    id<MTLBuffer> b =
        [dev newBufferWithLength:bytes options:MTLResourceStorageModeShared];
    CHECK(b != nil);
    if (b != nil) memset(b.contents, 0, bytes);
    return b;
}

static id<MTLBuffer> make_guarded(id<MTLDevice> dev, size_t payload_bytes,
                                  size_t off)
{
    size_t total = off + payload_bytes + 64u;
    id<MTLBuffer> b =
        [dev newBufferWithLength:total options:MTLResourceStorageModeShared];
    CHECK(b != nil);
    if (b != nil) memset(b.contents, 0xA5, total);
    return b;
}

static int check_guard(id<MTLBuffer> b, size_t payload_bytes, size_t off)
{
    const uint8_t *raw = (const uint8_t *)b.contents;
    for (size_t i = 0u; i < off; i++) {
        if (raw[i] != 0xA5u) return 0;
    }
    for (size_t i = off + payload_bytes; i < off + payload_bytes + 64u; i++) {
        if (raw[i] != 0xA5u) return 0;
    }
    return 1;
}

static id<MTLBuffer> upload_private(id<MTLDevice> dev, id<MTLCommandQueue> q,
                                    const void *src, size_t bytes)
{
    id<MTLBuffer> stg =
        [dev newBufferWithLength:bytes options:MTLResourceStorageModeShared];
    id<MTLBuffer> prv =
        [dev newBufferWithLength:bytes options:MTLResourceStorageModePrivate];
    if (stg == nil || prv == nil) return nil;
    if (src != NULL) memcpy(stg.contents, src, bytes);
    else memset(stg.contents, 0, bytes);
    id<MTLCommandBuffer> cb = [q commandBuffer];
    id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
    [bl copyFromBuffer:stg
             sourceOffset:0u
                 toBuffer:prv
        destinationOffset:0u
                     size:bytes];
    [bl endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    return prv;
}

static void download_private(id<MTLDevice> dev, id<MTLCommandQueue> q,
                             id<MTLBuffer> prv, void *dst, size_t bytes)
{
    id<MTLBuffer> stg =
        [dev newBufferWithLength:bytes options:MTLResourceStorageModeShared];
    id<MTLCommandBuffer> cb = [q commandBuffer];
    id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
    [bl copyFromBuffer:prv
             sourceOffset:0u
                 toBuffer:stg
        destinationOffset:0u
                     size:bytes];
    [bl endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    memcpy(dst, stg.contents, bytes);
}

static void test_hw_parity(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    bm_gpu_mag *ctx_gpu = NULL, *ctx_cpu = NULL, *ctx_het = NULL, *ctx_auto = NULL;
    char msg[256];
    CHECK(bm_gpu_mag_create((__bridge void *)dev, (__bridge void *)q, BM_MAG_GPU,
                            &ctx_gpu, msg, sizeof msg) == BM_OK);
    CHECK(bm_gpu_mag_create((__bridge void *)dev, (__bridge void *)q, BM_MAG_CPU,
                            &ctx_cpu, msg, sizeof msg) == BM_OK);
    CHECK(bm_gpu_mag_create((__bridge void *)dev, (__bridge void *)q,
                            BM_MAG_HETERO, &ctx_het, msg, sizeof msg) == BM_OK);
    CHECK(bm_gpu_mag_create((__bridge void *)dev, (__bridge void *)q,
                            BM_MAG_AUTO, &ctx_auto, msg, sizeof msg) == BM_OK);
    const bm_mag_buf nil_b = {NULL, 0u};
    uint64_t seed = 18810ull;

    // 1. LLG GPU == CPU == AUTO (3D RK4 Neumann & 2D Heun Periodic + STT + NULL info)
    {
        const uint32_t nx = 17u, ny = 15u, nz = 5u;
        const size_t vox = (size_t)nx * ny * nz;
        const size_t b3 = vox * 3u * sizeof(float), b1 = vox * sizeof(float);
        id<MTLBuffer> bm_in = make_shared(dev, b3);
        id<MTLBuffer> bh_in = make_shared(dev, b3);
        id<MTLBuffer> bp_in = make_shared(dev, b3);
        id<MTLBuffer> bo_c = make_shared(dev, b3);
        id<MTLBuffer> bo_g = make_shared(dev, b3);
        id<MTLBuffer> bo_a = make_shared(dev, b3);
        id<MTLBuffer> bhe_c = make_shared(dev, b3);
        id<MTLBuffer> bhe_g = make_shared(dev, b3);
        id<MTLBuffer> be_c = make_shared(dev, b1);
        id<MTLBuffer> be_g = make_shared(dev, b1);
        float *mi = (float *)bm_in.contents, *hi = (float *)bh_in.contents,
              *pi = (float *)bp_in.contents;
        for (size_t i = 0u; i < vox; i++) {
            rng_dir3(&seed, &mi[i], &mi[vox + i], &mi[2u * vox + i]);
            hi[i] = (float)(3e4 * (rng_u01(&seed) - 0.5));
            hi[vox + i] = (float)(3e4 * (rng_u01(&seed) - 0.5));
            hi[2u * vox + i] = (float)(6e4 * (rng_u01(&seed) - 0.5));
            rng_dir3(&seed, &pi[i], &pi[vox + i], &pi[2u * vox + i]);
        }
        for (int ic = 0; ic < 2; ic++) {
            bm_mag_llg_params par =
                bm_mag_llg_params_default(nx, ny, ic == 0 ? nz : 1u, 10u, 4e-9f,
                                          5e-14f);
            par.bc = ic == 0 ? BM_MAG_BC_NEUMANN : BM_MAG_BC_PERIODIC;
            par.integrator = ic == 0 ? BM_MAG_INT_RK4 : BM_MAG_INT_HEUN;
            par.stt_dl = 2e4f; par.stt_fl = -8e3f;
            size_t cvox = (size_t)par.nx * par.ny * par.nz;
            bm_mag_info icpu, igpu;
            CHECK(bm_gpu_mag_llg_f32(ctx_cpu, wrap_buf(bm_in, 0u),
                                     wrap_buf(bh_in, 0u), wrap_buf(bp_in, 0u),
                                     wrap_buf(bo_c, 0u), wrap_buf(bhe_c, 0u),
                                     wrap_buf(be_c, 0u), &par, &icpu) == BM_OK);
            CHECK(bm_gpu_mag_llg_f32(ctx_gpu, wrap_buf(bm_in, 0u),
                                     wrap_buf(bh_in, 0u), wrap_buf(bp_in, 0u),
                                     wrap_buf(bo_g, 0u), wrap_buf(bhe_g, 0u),
                                     wrap_buf(be_g, 0u), &par, &igpu) == BM_OK);
            CHECK(bm_gpu_mag_llg_f32(ctx_auto, wrap_buf(bm_in, 0u),
                                     wrap_buf(bh_in, 0u), wrap_buf(bp_in, 0u),
                                     wrap_buf(bo_a, 0u), nil_b, nil_b, &par,
                                     NULL) == BM_OK);
            CHECK(max_abs_diff((float *)bo_c.contents, (float *)bo_g.contents,
                               3u * cvox) < 1e-5);
            CHECK(max_abs_diff((float *)bo_c.contents, (float *)bo_a.contents,
                               3u * cvox) < 1e-5);
            CHECK(rel_l2_diff((float *)bhe_c.contents, (float *)bhe_g.contents,
                              3u * cvox) < 1e-5);
            CHECK(rel_l2_diff((float *)be_c.contents, (float *)be_g.contents,
                              cvox) < 1e-5);
            CHECK(fabs(icpu.total_value - igpu.total_value) <=
                  1e-4 * fabs(icpu.total_value) + 1e-20);
            CHECK(fabs(icpu.aux_value - igpu.aux_value) < 1e-4);
            CHECK(fabs(icpu.output_rms - igpu.output_rms) < 1e-4);
        }
    }

    // 2. Demag GPU == CPU == AUTO across 1x1x1, 2D non-pow2 (19x13x1),
    //    2D pow2 (32x32x1), and 3D non-pow2 (11x9x7)
    {
        const uint32_t dims[4][3] = {
            {1u, 1u, 1u}, {19u, 13u, 1u}, {32u, 32u, 1u}, {11u, 9u, 7u}};
        for (int dc = 0; dc < 4; dc++) {
            uint32_t nx = dims[dc][0], ny = dims[dc][1], nz = dims[dc][2];
            size_t vox = (size_t)nx * ny * nz;
            size_t b3 = vox * 3u * sizeof(float), b1 = vox * sizeof(float);
            id<MTLBuffer> bm_in = make_shared(dev, b3);
            id<MTLBuffer> bh_c = make_shared(dev, b3);
            id<MTLBuffer> bh_g = make_shared(dev, b3);
            id<MTLBuffer> bh_a = make_shared(dev, b3);
            id<MTLBuffer> be_c = make_shared(dev, b1);
            id<MTLBuffer> be_g = make_shared(dev, b1);
            float *mi = (float *)bm_in.contents;
            for (size_t i = 0u; i < vox; i++) {
                rng_dir3(&seed, &mi[i], &mi[vox + i], &mi[2u * vox + i]);
            }
            bm_mag_demag_params par =
                bm_mag_demag_params_default(nx, ny, nz, 4e-9f, 5e-9f, 3e-9f);
            bm_mag_info icpu, igpu;
            CHECK(bm_gpu_mag_demag_f32(ctx_cpu, wrap_buf(bm_in, 0u),
                                       wrap_buf(bh_c, 0u), wrap_buf(be_c, 0u),
                                       &par, &icpu) == BM_OK);
            CHECK(bm_gpu_mag_demag_f32(ctx_gpu, wrap_buf(bm_in, 0u),
                                       wrap_buf(bh_g, 0u), wrap_buf(be_g, 0u),
                                       &par, &igpu) == BM_OK);
            CHECK(bm_gpu_mag_demag_f32(ctx_auto, wrap_buf(bm_in, 0u),
                                       wrap_buf(bh_a, 0u), nil_b, &par,
                                       NULL) == BM_OK);
            CHECK(rel_l2_diff((float *)bh_c.contents, (float *)bh_g.contents,
                              3u * vox) < 2e-5);
            CHECK(rel_l2_diff((float *)bh_c.contents, (float *)bh_a.contents,
                              3u * vox) < 2e-5);
            CHECK(rel_l2_diff((float *)be_c.contents, (float *)be_g.contents,
                              vox) < 2e-5);
            CHECK(fabs(icpu.total_value - igpu.total_value) <=
                  2e-4 * fabs(icpu.total_value) + 1e-20);
            CHECK(fabs(icpu.aux_value - igpu.aux_value) < 1e-5);
        }
    }

    // 3. Skyrmion GPU == CPU == AUTO (Neel Periodic SOT + Bloch Neumann Zhang-Li)
    {
        const uint32_t nx = 35u, ny = 33u;
        const size_t n = (size_t)nx * ny;
        const size_t b3 = n * 3u * sizeof(float), b1 = n * sizeof(float);
        id<MTLBuffer> bm_in = make_shared(dev, b3);
        id<MTLBuffer> bo_c = make_shared(dev, b3);
        id<MTLBuffer> bo_g = make_shared(dev, b3);
        id<MTLBuffer> bo_a = make_shared(dev, b3);
        id<MTLBuffer> bq_c = make_shared(dev, b1);
        id<MTLBuffer> bq_g = make_shared(dev, b1);
        id<MTLBuffer> be_c = make_shared(dev, b1);
        id<MTLBuffer> be_g = make_shared(dev, b1);
        id<MTLBuffer> bmt_c = make_shared(dev, 16u);
        id<MTLBuffer> bmt_g = make_shared(dev, 16u);
        for (int ic = 0; ic < 2; ic++) {
            fill_skyrmion_tex((float *)bm_in.contents, nx, ny, 17.0, 16.0, 5.0,
                              ic == 0 ? 0.0 : 0.5 * MAG_T_PI, 1.0);
            bm_mag_skyrmion_params par =
                bm_mag_skyrmion_params_default(nx, ny, 12u, 2e-9f, 5e-14f);
            par.dmi_type = ic == 0 ? BM_MAG_DMI_INTERFACIAL : BM_MAG_DMI_BULK;
            par.bc = ic == 0 ? BM_MAG_BC_PERIODIC : BM_MAG_BC_NEUMANN;
            par.integrator = ic == 0 ? BM_MAG_INT_RK4 : BM_MAG_INT_HEUN;
            if (ic == 0) { par.sot_dl = 6e4f; par.sot_fl = 1e4f; }
            else { par.u_zl[0] = 50.0f; par.u_zl[1] = -20.0f; }
            bm_mag_info icpu, igpu;
            CHECK(bm_gpu_mag_skyrmion_f32(
                      ctx_cpu, wrap_buf(bm_in, 0u), wrap_buf(bo_c, 0u),
                      wrap_buf(bq_c, 0u), wrap_buf(be_c, 0u),
                      wrap_buf(bmt_c, 0u), &par, &icpu) == BM_OK);
            CHECK(bm_gpu_mag_skyrmion_f32(
                      ctx_gpu, wrap_buf(bm_in, 0u), wrap_buf(bo_g, 0u),
                      wrap_buf(bq_g, 0u), wrap_buf(be_g, 0u),
                      wrap_buf(bmt_g, 0u), &par, &igpu) == BM_OK);
            CHECK(bm_gpu_mag_skyrmion_f32(
                      ctx_auto, wrap_buf(bm_in, 0u), wrap_buf(bo_a, 0u), nil_b,
                      nil_b, nil_b, &par, NULL) == BM_OK);
            CHECK(max_abs_diff((float *)bo_c.contents, (float *)bo_g.contents,
                               3u * n) < 1e-5);
            CHECK(max_abs_diff((float *)bo_c.contents, (float *)bo_a.contents,
                               3u * n) < 1e-5);
            CHECK(max_abs_diff((float *)bq_c.contents, (float *)bq_g.contents,
                               n) < 1e-5);
            CHECK(rel_l2_diff((float *)be_c.contents, (float *)be_g.contents,
                              n) < 1e-5);
            const float *mc = (const float *)bmt_c.contents;
            const float *mg = (const float *)bmt_g.contents;
            CHECK(fabs((double)mc[0] - (double)mg[0]) < 1e-4);
            CHECK(fabs((double)mc[1] - (double)mg[1]) < 1e-11);
            CHECK(fabs((double)mc[2] - (double)mg[2]) < 1e-11);
        }
    }

    // 4. Hysteresis GPU == CPU == HETERO == AUTO
    {
        const uint32_t B = 256u, nf = 64u;
        const size_t bg = B * 4u * sizeof(float);
        const size_t bl = B * 2u * nf * sizeof(float);
        id<MTLBuffer> bgr = make_shared(dev, bg);
        id<MTLBuffer> bl_c = make_shared(dev, bl), bm_c = make_shared(dev, bg),
                      bt_c = make_shared(dev, bl);
        id<MTLBuffer> bl_g = make_shared(dev, bl), bm_g = make_shared(dev, bg),
                      bt_g = make_shared(dev, bl);
        id<MTLBuffer> bl_h = make_shared(dev, bl), bm_h = make_shared(dev, bg),
                      bt_h = make_shared(dev, bl);
        id<MTLBuffer> bl_a = make_shared(dev, bl), bm_a = make_shared(dev, bg);
        float *gr = (float *)bgr.contents;
        for (uint32_t g = 0u; g < B; g++) {
            gr[4u * g + 0u] = (float)(0.5 * MAG_T_PI * rng_u01(&seed));
            gr[4u * g + 1u] = (float)(3e5 + 4e5 * rng_u01(&seed));
            gr[4u * g + 2u] = (float)(8e5 + 4e5 * rng_u01(&seed));
            gr[4u * g + 3u] = (g & 3u) == 0u ? 1e5f : 0.0f;
        }
        bm_mag_hysteresis_params par =
            bm_mag_hysteresis_params_default(B, nf, 2.0e6f);
        bm_mag_info icpu, igpu, ihet;
        CHECK(bm_gpu_mag_hysteresis_f32(ctx_cpu, wrap_buf(bgr, 0u),
                                        wrap_buf(bl_c, 0u), wrap_buf(bm_c, 0u),
                                        wrap_buf(bt_c, 0u), &par, &icpu) == BM_OK);
        CHECK(bm_gpu_mag_hysteresis_f32(ctx_gpu, wrap_buf(bgr, 0u),
                                        wrap_buf(bl_g, 0u), wrap_buf(bm_g, 0u),
                                        wrap_buf(bt_g, 0u), &par, &igpu) == BM_OK);
        CHECK(bm_gpu_mag_hysteresis_f32(ctx_het, wrap_buf(bgr, 0u),
                                        wrap_buf(bl_h, 0u), wrap_buf(bm_h, 0u),
                                        wrap_buf(bt_h, 0u), &par, &ihet) == BM_OK);
        CHECK(bm_gpu_mag_hysteresis_f32(ctx_auto, wrap_buf(bgr, 0u),
                                        wrap_buf(bl_a, 0u), wrap_buf(bm_a, 0u),
                                        nil_b, &par, NULL) == BM_OK);
        CHECK(rel_l2_diff((float *)bl_c.contents, (float *)bl_g.contents,
                          (size_t)B * 2u * nf) < 1e-4);
        CHECK(rel_l2_diff((float *)bl_c.contents, (float *)bl_h.contents,
                          (size_t)B * 2u * nf) < 1e-4);
        CHECK(rel_l2_diff((float *)bl_c.contents, (float *)bl_a.contents,
                          (size_t)B * 2u * nf) < 1e-4);
        CHECK(rel_l2_diff((float *)bm_c.contents, (float *)bm_g.contents,
                          (size_t)B * 4u) < 1e-4);
        CHECK(ihet.gpu_items + ihet.cpu_items == B);
        CHECK(fabs(icpu.total_value - ihet.total_value) <=
              1e-3 * fabs(icpu.total_value) + 1.0);
    }

    // 5. GNEB GPU == CPU == HETERO == AUTO (both P=16 SG32 & P=40 TG64!)
    {
        const uint32_t P_cases[2] = {16u, 40u};
        const uint32_t Ns_cases[2] = {2u, 1u};
        for (int ic = 0; ic < 2; ic++) {
            const uint32_t B = 64u, P = P_cases[ic], Ns = Ns_cases[ic];
            const size_t bs = B * 10u * sizeof(float);
            const size_t bp = (size_t)B * P * Ns * 3u * sizeof(float);
            const size_t be = (size_t)B * P * sizeof(float);
            const size_t bb = B * 4u * sizeof(float);
            id<MTLBuffer> bsys = make_shared(dev, bs);
            id<MTLBuffer> bpin = make_shared(dev, bp);
            id<MTLBuffer> bpo_c = make_shared(dev, bp), be_c = make_shared(dev, be),
                          bb_c = make_shared(dev, bb), bt_c = make_shared(dev, bp);
            id<MTLBuffer> bpo_g = make_shared(dev, bp), be_g = make_shared(dev, be),
                          bb_g = make_shared(dev, bb), bt_g = make_shared(dev, bp);
            id<MTLBuffer> bpo_h = make_shared(dev, bp), be_h = make_shared(dev, be),
                          bb_h = make_shared(dev, bb);
            id<MTLBuffer> bpo_a = make_shared(dev, bp), be_a = make_shared(dev, be),
                          bb_a = make_shared(dev, bb);
            float *sys = (float *)bsys.contents, *pin = (float *)bpin.contents;
            for (uint32_t s = 0u; s < B; s++) {
                float *r = sys + 10u * s;
                r[0] = 0.0f; r[1] = 0.0f; r[2] = 1.0f;
                r[3] = (float)(4e5 + 3e5 * rng_u01(&seed));
                r[4] = 1e6f; r[5] = 1e-24f;
                r[6] = 0.0f; r[7] = 0.0f; r[8] = (float)(1.5e5 * rng_u01(&seed));
                r[9] = Ns > 1u ? 1.5e-19f : 0.0f;
                for (uint32_t k = 0u; k < P; k++) {
                    double th = MAG_T_PI * (1.0 - (double)k / (double)(P - 1u));
                    for (uint32_t sp = 0u; sp < Ns; sp++) {
                        size_t o = (((size_t)s * P + k) * Ns + sp) * 3u;
                        pin[o] = (float)sin(th);
                        pin[o + 1u] = 0.0f;
                        pin[o + 2u] = (float)cos(th);
                    }
                }
            }
            bm_mag_gneb_params par = bm_mag_gneb_params_default(B, P, Ns, 64u);
            bm_mag_info icpu, igpu, ihet;
            CHECK(bm_gpu_mag_gneb_f32(ctx_cpu, wrap_buf(bsys, 0u),
                                      wrap_buf(bpin, 0u), wrap_buf(bpo_c, 0u),
                                      wrap_buf(be_c, 0u), wrap_buf(bb_c, 0u),
                                      wrap_buf(bt_c, 0u), &par, &icpu) == BM_OK);
            CHECK(bm_gpu_mag_gneb_f32(ctx_gpu, wrap_buf(bsys, 0u),
                                      wrap_buf(bpin, 0u), wrap_buf(bpo_g, 0u),
                                      wrap_buf(be_g, 0u), wrap_buf(bb_g, 0u),
                                      wrap_buf(bt_g, 0u), &par, &igpu) == BM_OK);
            CHECK(bm_gpu_mag_gneb_f32(ctx_het, wrap_buf(bsys, 0u),
                                      wrap_buf(bpin, 0u), wrap_buf(bpo_h, 0u),
                                      wrap_buf(be_h, 0u), wrap_buf(bb_h, 0u),
                                      nil_b, &par, &ihet) == BM_OK);
            CHECK(bm_gpu_mag_gneb_f32(ctx_auto, wrap_buf(bsys, 0u),
                                      wrap_buf(bpin, 0u), wrap_buf(bpo_a, 0u),
                                      wrap_buf(be_a, 0u), wrap_buf(bb_a, 0u),
                                      nil_b, &par, NULL) == BM_OK);
            CHECK(rel_l2_diff((float *)bpo_c.contents, (float *)bpo_g.contents,
                              (size_t)B * P * Ns * 3u) < 2e-4);
            CHECK(rel_l2_diff((float *)bpo_c.contents, (float *)bpo_h.contents,
                              (size_t)B * P * Ns * 3u) < 2e-4);
            CHECK(rel_l2_diff((float *)bpo_c.contents, (float *)bpo_a.contents,
                              (size_t)B * P * Ns * 3u) < 2e-4);
            CHECK(rel_l2_diff((float *)be_c.contents, (float *)be_g.contents,
                              (size_t)B * P) < 2e-4);
            CHECK(rel_l2_diff((float *)bt_c.contents, (float *)bt_g.contents,
                              (size_t)B * P * Ns * 3u) < 2e-4);
            CHECK(ihet.gpu_items + ihet.cpu_items == B);
            CHECK(fabs(icpu.total_value - igpu.total_value) <=
                  2e-4 * fabs(icpu.total_value) + 1e-24);
        }
    }

    // 6. Thermal sLLG deterministic CPU == GPU == HETERO == AUTO trajectory parity
    {
        const uint32_t B = 512u;
        const size_t b3 = B * 3u * sizeof(float), b4 = B * 4u * sizeof(float),
                     b8 = B * 8u * sizeof(float);
        id<MTLBuffer> bm_in = make_shared(dev, b3);
        id<MTLBuffer> bsp = make_shared(dev, b8);
        id<MTLBuffer> bo_c = make_shared(dev, b3), ba_c = make_shared(dev, b4);
        id<MTLBuffer> bo_g = make_shared(dev, b3), ba_g = make_shared(dev, b4);
        id<MTLBuffer> bo_h = make_shared(dev, b3), ba_h = make_shared(dev, b4);
        id<MTLBuffer> bo_a = make_shared(dev, b3);
        float *mi = (float *)bm_in.contents, *sp = (float *)bsp.contents;
        for (uint32_t i = 0u; i < B; i++) {
            rng_dir3(&seed, &mi[3u * i], &mi[3u * i + 1u], &mi[3u * i + 2u]);
            float *r = sp + 8u * i;
            r[0] = 2e5f; r[1] = 1e6f; r[2] = 1e-24f; r[3] = 0.2f;
            r[4] = 1e4f; r[5] = -1e4f; r[6] = 1e5f; r[7] = 300.0f;
        }
        bm_mag_thermal_params par =
            bm_mag_thermal_params_default(B, 128u, 5e-13f, 1882026ull);
        bm_mag_info icpu, igpu, ihet;
        CHECK(bm_gpu_mag_thermal_f32(ctx_cpu, wrap_buf(bm_in, 0u),
                                     wrap_buf(bsp, 0u), wrap_buf(bo_c, 0u),
                                     wrap_buf(ba_c, 0u), &par, &icpu) == BM_OK);
        CHECK(bm_gpu_mag_thermal_f32(ctx_gpu, wrap_buf(bm_in, 0u),
                                     wrap_buf(bsp, 0u), wrap_buf(bo_g, 0u),
                                     wrap_buf(ba_g, 0u), &par, &igpu) == BM_OK);
        CHECK(bm_gpu_mag_thermal_f32(ctx_het, wrap_buf(bm_in, 0u),
                                     wrap_buf(bsp, 0u), wrap_buf(bo_h, 0u),
                                     wrap_buf(ba_h, 0u), &par, &ihet) == BM_OK);
        CHECK(bm_gpu_mag_thermal_f32(ctx_auto, wrap_buf(bm_in, 0u),
                                     wrap_buf(bsp, 0u), wrap_buf(bo_a, 0u),
                                     nil_b, &par, NULL) == BM_OK);
        // Same Philox-4x32-10 counters & Box-Muller -> tight trajectory parity!
        CHECK(rel_l2_diff((float *)bo_c.contents, (float *)bo_g.contents,
                          (size_t)B * 3u) < 5e-4);
        CHECK(rel_l2_diff((float *)bo_c.contents, (float *)bo_h.contents,
                          (size_t)B * 3u) < 5e-4);
        CHECK(rel_l2_diff((float *)bo_c.contents, (float *)bo_a.contents,
                          (size_t)B * 3u) < 5e-4);
        CHECK(rel_l2_diff((float *)ba_c.contents, (float *)ba_g.contents,
                          (size_t)B * 4u) < 5e-4);
        CHECK(ihet.gpu_items + ihet.cpu_items == B);
    }

    bm_gpu_mag_free(ctx_gpu);
    bm_gpu_mag_free(ctx_cpu);
    bm_gpu_mag_free(ctx_het);
    bm_gpu_mag_free(ctx_auto);
}

static void test_hw_private_and_errors(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    bm_gpu_mag *ctx_gpu = NULL, *ctx_cpu = NULL, *ctx_het = NULL, *ctx_auto = NULL;
    CHECK(bm_gpu_mag_create((__bridge void *)dev, (__bridge void *)q, BM_MAG_GPU,
                            &ctx_gpu, NULL, 0u) == BM_OK);
    CHECK(bm_gpu_mag_create((__bridge void *)dev, (__bridge void *)q, BM_MAG_CPU,
                            &ctx_cpu, NULL, 0u) == BM_OK);
    CHECK(bm_gpu_mag_create((__bridge void *)dev, (__bridge void *)q,
                            BM_MAG_HETERO, &ctx_het, NULL, 0u) == BM_OK);
    CHECK(bm_gpu_mag_create((__bridge void *)dev, (__bridge void *)q,
                            BM_MAG_AUTO, &ctx_auto, NULL, 0u) == BM_OK);
    const bm_mag_buf nil_b = {NULL, 0u};

    // 4-mode MTLStorageModePrivate matrix + check_range before CPU dispatch
    // + GPU NONFINITE > RANGE priority + single-thread NaN zero-deadlock
    // Pillar 1: LLG
    {
        bm_mag_llg_params par =
            bm_mag_llg_params_default(8u, 8u, 2u, 4u, 5e-9f, 5e-14f);
        size_t vox = 128u, b3 = vox * 3u * sizeof(float);
        float *m_src = (float *)malloc(b3);
        for (size_t i = 0u; i < vox; i++) {
            m_src[i] = 0.0f; m_src[vox + i] = 0.0f; m_src[2u * vox + i] = 1.0f;
        }
        id<MTLBuffer> p_in = upload_private(dev, q, m_src, b3);
        id<MTLBuffer> p_out = upload_private(dev, q, NULL, b3);
        id<MTLBuffer> s_in = make_shared(dev, b3);
        id<MTLBuffer> s_out = make_shared(dev, b3);
        memcpy(s_in.contents, m_src, b3);

        // GPU & AUTO accept private; CPU & HETERO reject private on any slot
        CHECK(bm_gpu_mag_llg_f32(ctx_gpu, wrap_buf(p_in, 0u), nil_b, nil_b,
                                 wrap_buf(p_out, 0u), nil_b, nil_b, &par,
                                 NULL) == BM_OK);
        CHECK(bm_gpu_mag_llg_f32(ctx_auto, wrap_buf(p_in, 0u), nil_b, nil_b,
                                 wrap_buf(p_out, 0u), nil_b, nil_b, &par,
                                 NULL) == BM_OK);
        CHECK(bm_gpu_mag_llg_f32(ctx_cpu, wrap_buf(p_in, 0u), nil_b, nil_b,
                                 wrap_buf(s_out, 0u), nil_b, nil_b, &par,
                                 NULL) == BM_ERR_ARG);
        CHECK(bm_gpu_mag_llg_f32(ctx_het, wrap_buf(s_in, 0u), nil_b, nil_b,
                                 wrap_buf(p_out, 0u), nil_b, nil_b, &par,
                                 NULL) == BM_ERR_ARG);
        // check_range before CPU dispatch (unaligned offset -> BM_ERR_ARG)
        CHECK(bm_gpu_mag_llg_f32(ctx_cpu, wrap_buf(s_in, 2u), nil_b, nil_b,
                                 wrap_buf(s_out, 0u), nil_b, nil_b, &par,
                                 NULL) == BM_ERR_ARG);
        // Single-thread NaN + RANGE priority with info == NULL (zero deadlock!)
        float *si = (float *)s_in.contents;
        si[0] = 0.0f; si[vox] = 0.0f; si[2u * vox] = 0.0f; // RANGE
        CHECK(bm_gpu_mag_llg_f32(ctx_gpu, wrap_buf(s_in, 0u), nil_b, nil_b,
                                 wrap_buf(s_out, 0u), nil_b, nil_b, &par,
                                 NULL) == BM_ERR_RANGE);
        si[17] = NAN; // NONFINITE > RANGE
        CHECK(bm_gpu_mag_llg_f32(ctx_gpu, wrap_buf(s_in, 0u), nil_b, nil_b,
                                 wrap_buf(s_out, 0u), nil_b, nil_b, &par,
                                 NULL) == BM_ERR_NONFINITE);
        free(m_src);
    }

    // Pillar 2: Demag private + single-thread NaN zero-deadlock
    {
        bm_mag_demag_params par =
            bm_mag_demag_params_default(8u, 8u, 4u, 5e-9f, 5e-9f, 5e-9f);
        size_t vox = 256u, b3 = vox * 3u * sizeof(float);
        float *m_src = (float *)calloc(3u * vox, sizeof(float));
        for (size_t i = 0u; i < vox; i++) m_src[2u * vox + i] = 1.0f;
        id<MTLBuffer> p_in = upload_private(dev, q, m_src, b3);
        id<MTLBuffer> p_out = upload_private(dev, q, NULL, b3);
        id<MTLBuffer> s_in = make_shared(dev, b3);
        id<MTLBuffer> s_out = make_shared(dev, b3);
        memcpy(s_in.contents, m_src, b3);
        CHECK(bm_gpu_mag_demag_f32(ctx_gpu, wrap_buf(p_in, 0u),
                                   wrap_buf(p_out, 0u), nil_b, &par, NULL) ==
              BM_OK);
        CHECK(bm_gpu_mag_demag_f32(ctx_auto, wrap_buf(p_in, 0u),
                                   wrap_buf(p_out, 0u), nil_b, &par, NULL) ==
              BM_OK);
        CHECK(bm_gpu_mag_demag_f32(ctx_cpu, wrap_buf(p_in, 0u),
                                   wrap_buf(s_out, 0u), nil_b, &par, NULL) ==
              BM_ERR_ARG);
        CHECK(bm_gpu_mag_demag_f32(ctx_het, wrap_buf(s_in, 0u),
                                   wrap_buf(p_out, 0u), nil_b, &par, NULL) ==
              BM_ERR_ARG);
        ((float *)s_in.contents)[11] = NAN;
        CHECK(bm_gpu_mag_demag_f32(ctx_gpu, wrap_buf(s_in, 0u),
                                   wrap_buf(s_out, 0u), nil_b, &par, NULL) ==
              BM_ERR_NONFINITE);
        free(m_src);
    }

    // Pillar 3: Skyrmion private + NONFINITE > RANGE zero-deadlock
    {
        bm_mag_skyrmion_params par =
            bm_mag_skyrmion_params_default(16u, 16u, 4u, 2e-9f, 5e-14f);
        size_t n = 256u, b3 = n * 3u * sizeof(float);
        float *m_src = (float *)malloc(b3);
        fill_skyrmion_tex(m_src, 16u, 16u, 8.0, 8.0, 3.0, 0.0, 1.0);
        id<MTLBuffer> p_in = upload_private(dev, q, m_src, b3);
        id<MTLBuffer> p_out = upload_private(dev, q, NULL, b3);
        id<MTLBuffer> s_in = make_shared(dev, b3);
        id<MTLBuffer> s_out = make_shared(dev, b3);
        memcpy(s_in.contents, m_src, b3);
        CHECK(bm_gpu_mag_skyrmion_f32(ctx_gpu, wrap_buf(p_in, 0u),
                                      wrap_buf(p_out, 0u), nil_b, nil_b, nil_b,
                                      &par, NULL) == BM_OK);
        CHECK(bm_gpu_mag_skyrmion_f32(ctx_auto, wrap_buf(p_in, 0u),
                                      wrap_buf(p_out, 0u), nil_b, nil_b, nil_b,
                                      &par, NULL) == BM_OK);
        CHECK(bm_gpu_mag_skyrmion_f32(ctx_cpu, wrap_buf(p_in, 0u),
                                      wrap_buf(s_out, 0u), nil_b, nil_b, nil_b,
                                      &par, NULL) == BM_ERR_ARG);
        CHECK(bm_gpu_mag_skyrmion_f32(ctx_het, wrap_buf(s_in, 0u),
                                      wrap_buf(p_out, 0u), nil_b, nil_b, nil_b,
                                      &par, NULL) == BM_ERR_ARG);
        float *si = (float *)s_in.contents;
        si[0] = si[n] = si[2u * n] = 0.0f;
        CHECK(bm_gpu_mag_skyrmion_f32(ctx_gpu, wrap_buf(s_in, 0u),
                                      wrap_buf(s_out, 0u), nil_b, nil_b, nil_b,
                                      &par, NULL) == BM_ERR_RANGE);
        si[7] = NAN;
        CHECK(bm_gpu_mag_skyrmion_f32(ctx_gpu, wrap_buf(s_in, 0u),
                                      wrap_buf(s_out, 0u), nil_b, nil_b, nil_b,
                                      &par, NULL) == BM_ERR_NONFINITE);
        free(m_src);
    }

    // Pillar 4: Hysteresis private + NONFINITE > RANGE
    {
        bm_mag_hysteresis_params par =
            bm_mag_hysteresis_params_default(32u, 16u, 2e6f);
        size_t bg = 32u * 4u * sizeof(float), bl = 32u * 32u * sizeof(float);
        float *gr = (float *)malloc(bg);
        for (uint32_t g = 0u; g < 32u; g++) {
            gr[4u * g] = 0.2f; gr[4u * g + 1u] = 5e5f;
            gr[4u * g + 2u] = 1e6f; gr[4u * g + 3u] = 0.0f;
        }
        id<MTLBuffer> p_gr = upload_private(dev, q, gr, bg);
        id<MTLBuffer> p_lp = upload_private(dev, q, NULL, bl);
        id<MTLBuffer> p_mt = upload_private(dev, q, NULL, bg);
        id<MTLBuffer> s_gr = make_shared(dev, bg), s_lp = make_shared(dev, bl),
                      s_mt = make_shared(dev, bg);
        memcpy(s_gr.contents, gr, bg);
        CHECK(bm_gpu_mag_hysteresis_f32(ctx_gpu, wrap_buf(p_gr, 0u),
                                        wrap_buf(p_lp, 0u), wrap_buf(p_mt, 0u),
                                        nil_b, &par, NULL) == BM_OK);
        CHECK(bm_gpu_mag_hysteresis_f32(ctx_auto, wrap_buf(p_gr, 0u),
                                        wrap_buf(p_lp, 0u), wrap_buf(p_mt, 0u),
                                        nil_b, &par, NULL) == BM_OK);
        CHECK(bm_gpu_mag_hysteresis_f32(ctx_cpu, wrap_buf(p_gr, 0u),
                                        wrap_buf(s_lp, 0u), wrap_buf(s_mt, 0u),
                                        nil_b, &par, NULL) == BM_ERR_ARG);
        CHECK(bm_gpu_mag_hysteresis_f32(ctx_het, wrap_buf(s_gr, 0u),
                                        wrap_buf(p_lp, 0u), wrap_buf(s_mt, 0u),
                                        nil_b, &par, NULL) == BM_ERR_ARG);
        float *sg = (float *)s_gr.contents;
        sg[2] = -5.0f; // RANGE
        sg[4u * 7u] = NAN; // NONFINITE > RANGE
        CHECK(bm_gpu_mag_hysteresis_f32(ctx_gpu, wrap_buf(s_gr, 0u),
                                        wrap_buf(s_lp, 0u), wrap_buf(s_mt, 0u),
                                        nil_b, &par, NULL) == BM_ERR_NONFINITE);
        free(gr);
    }

    // Pillar 5: GNEB private + single-thread NaN zero-deadlock (both SG32 & TG64)
    {
        const uint32_t P_list[2] = {12u, 40u};
        for (int ic = 0; ic < 2; ic++) {
            uint32_t B = 8u, P = P_list[ic], Ns = 1u;
            bm_mag_gneb_params par = bm_mag_gneb_params_default(B, P, Ns, 16u);
            size_t bs = B * 10u * sizeof(float), bp = (size_t)B * P * 3u * sizeof(float),
                   be = (size_t)B * P * sizeof(float), bb = B * 4u * sizeof(float);
            float *sys = (float *)malloc(bs), *pin = (float *)malloc(bp);
            for (uint32_t s = 0u; s < B; s++) {
                float *r = sys + 10u * s;
                r[0] = 0.0f; r[1] = 0.0f; r[2] = 1.0f;
                r[3] = 5e5f; r[4] = 1e6f; r[5] = 1e-24f;
                r[6] = 0.0f; r[7] = 0.0f; r[8] = 5e4f; r[9] = 0.0f;
                for (uint32_t k = 0u; k < P; k++) {
                    double th = MAG_T_PI * (1.0 - (double)k / (double)(P - 1u));
                    size_t o = ((size_t)s * P + k) * 3u;
                    pin[o] = (float)sin(th); pin[o + 1u] = 0.0f;
                    pin[o + 2u] = (float)cos(th);
                }
            }
            id<MTLBuffer> p_s = upload_private(dev, q, sys, bs);
            id<MTLBuffer> p_pi = upload_private(dev, q, pin, bp);
            id<MTLBuffer> p_po = upload_private(dev, q, NULL, bp);
            id<MTLBuffer> p_e = upload_private(dev, q, NULL, be);
            id<MTLBuffer> p_b = upload_private(dev, q, NULL, bb);
            id<MTLBuffer> s_s = make_shared(dev, bs), s_pi = make_shared(dev, bp),
                          s_po = make_shared(dev, bp), s_e = make_shared(dev, be),
                          s_b = make_shared(dev, bb);
            memcpy(s_s.contents, sys, bs);
            memcpy(s_pi.contents, pin, bp);
            CHECK(bm_gpu_mag_gneb_f32(ctx_gpu, wrap_buf(p_s, 0u), wrap_buf(p_pi, 0u),
                                      wrap_buf(p_po, 0u), wrap_buf(p_e, 0u),
                                      wrap_buf(p_b, 0u), nil_b, &par, NULL) == BM_OK);
            CHECK(bm_gpu_mag_gneb_f32(ctx_auto, wrap_buf(p_s, 0u), wrap_buf(p_pi, 0u),
                                      wrap_buf(p_po, 0u), wrap_buf(p_e, 0u),
                                      wrap_buf(p_b, 0u), nil_b, &par, NULL) == BM_OK);
            CHECK(bm_gpu_mag_gneb_f32(ctx_cpu, wrap_buf(p_s, 0u), wrap_buf(s_pi, 0u),
                                      wrap_buf(s_po, 0u), wrap_buf(s_e, 0u),
                                      wrap_buf(s_b, 0u), nil_b, &par, NULL) == BM_ERR_ARG);
            CHECK(bm_gpu_mag_gneb_f32(ctx_het, wrap_buf(s_s, 0u), wrap_buf(s_pi, 0u),
                                      wrap_buf(p_po, 0u), wrap_buf(s_e, 0u),
                                      wrap_buf(s_b, 0u), nil_b, &par, NULL) == BM_ERR_ARG);
            // Single-thread NaN inside path_in -> must not deadlock barrier!
            ((float *)s_pi.contents)[3u * 3u] = NAN;
            CHECK(bm_gpu_mag_gneb_f32(ctx_gpu, wrap_buf(s_s, 0u), wrap_buf(s_pi, 0u),
                                      wrap_buf(s_po, 0u), wrap_buf(s_e, 0u),
                                      wrap_buf(s_b, 0u), nil_b, &par, NULL) ==
                  BM_ERR_NONFINITE);
            free(sys); free(pin);
        }
    }

    // Pillar 6: Thermal private + NONFINITE > RANGE
    {
        bm_mag_thermal_params par =
            bm_mag_thermal_params_default(64u, 32u, 5e-13f, 188ull);
        size_t b3 = 64u * 3u * sizeof(float);
        float *m_src = (float *)malloc(b3);
        for (uint32_t i = 0u; i < 64u; i++) {
            m_src[3u * i] = 0.0f; m_src[3u * i + 1u] = 0.0f; m_src[3u * i + 2u] = 1.0f;
        }
        id<MTLBuffer> p_in = upload_private(dev, q, m_src, b3);
        id<MTLBuffer> p_out = upload_private(dev, q, NULL, b3);
        id<MTLBuffer> s_in = make_shared(dev, b3), s_out = make_shared(dev, b3);
        memcpy(s_in.contents, m_src, b3);
        CHECK(bm_gpu_mag_thermal_f32(ctx_gpu, wrap_buf(p_in, 0u), nil_b,
                                     wrap_buf(p_out, 0u), nil_b, &par, NULL) ==
              BM_OK);
        CHECK(bm_gpu_mag_thermal_f32(ctx_auto, wrap_buf(p_in, 0u), nil_b,
                                     wrap_buf(p_out, 0u), nil_b, &par, NULL) ==
              BM_OK);
        CHECK(bm_gpu_mag_thermal_f32(ctx_cpu, wrap_buf(p_in, 0u), nil_b,
                                     wrap_buf(s_out, 0u), nil_b, &par, NULL) ==
              BM_ERR_ARG);
        CHECK(bm_gpu_mag_thermal_f32(ctx_het, wrap_buf(s_in, 0u), nil_b,
                                     wrap_buf(p_out, 0u), nil_b, &par, NULL) ==
              BM_ERR_ARG);
        float *si = (float *)s_in.contents;
        si[0] = si[1] = si[2] = 0.0f;
        si[3u * 9u] = NAN;
        CHECK(bm_gpu_mag_thermal_f32(ctx_gpu, wrap_buf(s_in, 0u), nil_b,
                                     wrap_buf(s_out, 0u), nil_b, &par, NULL) ==
              BM_ERR_NONFINITE);
        // Verify private output download matches valid norm-1 spin
        float *dl = (float *)malloc(b3);
        download_private(dev, q, p_out, dl, b3);
        double nrm = sqrt((double)dl[0] * dl[0] + (double)dl[1] * dl[1] +
                          (double)dl[2] * dl[2]);
        CHECK(fabs(nrm - 1.0) < 1e-5);
        free(dl); free(m_src);
    }

    bm_gpu_mag_free(ctx_gpu);
    bm_gpu_mag_free(ctx_cpu);
    bm_gpu_mag_free(ctx_het);
    bm_gpu_mag_free(ctx_auto);
}

static void test_hw_encode_chain(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    bm_gpu_mag *ctx = NULL;
    CHECK(bm_gpu_mag_create((__bridge void *)dev, (__bridge void *)q, BM_MAG_GPU,
                            &ctx, NULL, 0u) == BM_OK);
    const size_t off4 = 4u;
    const size_t sum_b = (size_t)BM_MAG_SUMMARY_WORDS * sizeof(uint32_t);
    const bm_mag_buf nil_b = {NULL, 0u};
    uint64_t seed = 18830ull;

    // Prepare guarded buffers at off = 4u for ALL 6 pillars
    // 1. LLG
    bm_mag_llg_params par_llg =
        bm_mag_llg_params_default(8u, 8u, 2u, 4u, 5e-9f, 5e-14f);
    size_t llg_b3 = 128u * 3u * sizeof(float);
    id<MTLBuffer> llg_in = make_guarded(dev, llg_b3, off4);
    id<MTLBuffer> llg_out = make_guarded(dev, llg_b3, off4);
    id<MTLBuffer> llg_sum = make_guarded(dev, sum_b, off4);
    float *lptr = (float *)((uint8_t *)llg_in.contents + off4);
    for (size_t i = 0u; i < 128u; i++) {
        rng_dir3(&seed, &lptr[i], &lptr[128u + i], &lptr[256u + i]);
    }

    // 2. Demag
    bm_mag_demag_params par_dem =
        bm_mag_demag_params_default(8u, 8u, 1u, 5e-9f, 5e-9f, 5e-9f);
    size_t dem_b3 = 64u * 3u * sizeof(float);
    id<MTLBuffer> dem_in = make_guarded(dev, dem_b3, off4);
    id<MTLBuffer> dem_out = make_guarded(dev, dem_b3, off4);
    id<MTLBuffer> dem_sum = make_guarded(dev, sum_b, off4);
    float *dptr = (float *)((uint8_t *)dem_in.contents + off4);
    for (size_t i = 0u; i < 64u; i++) {
        rng_dir3(&seed, &dptr[i], &dptr[64u + i], &dptr[128u + i]);
    }

    // 3. Skyrmion
    bm_mag_skyrmion_params par_sky =
        bm_mag_skyrmion_params_default(16u, 16u, 4u, 2e-9f, 5e-14f);
    size_t sky_b3 = 256u * 3u * sizeof(float);
    id<MTLBuffer> sky_in = make_guarded(dev, sky_b3, off4);
    id<MTLBuffer> sky_out = make_guarded(dev, sky_b3, off4);
    id<MTLBuffer> sky_met = make_guarded(dev, 16u, off4);
    id<MTLBuffer> sky_sum = make_guarded(dev, sum_b, off4);
    fill_skyrmion_tex((float *)((uint8_t *)sky_in.contents + off4), 16u, 16u,
                      8.0, 8.0, 3.0, 0.0, 1.0);

    // 4. Hysteresis
    bm_mag_hysteresis_params par_hys =
        bm_mag_hysteresis_params_default(32u, 32u, 2e6f);
    size_t hys_bg = 32u * 4u * sizeof(float), hys_bl = 32u * 64u * sizeof(float);
    id<MTLBuffer> hys_in = make_guarded(dev, hys_bg, off4);
    id<MTLBuffer> hys_lp = make_guarded(dev, hys_bl, off4);
    id<MTLBuffer> hys_mt = make_guarded(dev, hys_bg, off4);
    id<MTLBuffer> hys_sum = make_guarded(dev, sum_b, off4);
    float *hptr = (float *)((uint8_t *)hys_in.contents + off4);
    for (uint32_t g = 0u; g < 32u; g++) {
        hptr[4u * g] = 0.04f * (float)g; hptr[4u * g + 1u] = 5e5f;
        hptr[4u * g + 2u] = 1e6f; hptr[4u * g + 3u] = 0.0f;
    }

    // 5. GNEB
    bm_mag_gneb_params par_gn = bm_mag_gneb_params_default(8u, 12u, 1u, 32u);
    size_t gn_bs = 8u * 10u * sizeof(float), gn_bp = 8u * 12u * 3u * sizeof(float),
           gn_be = 8u * 12u * sizeof(float), gn_bb = 8u * 4u * sizeof(float);
    id<MTLBuffer> gn_sys = make_guarded(dev, gn_bs, off4);
    id<MTLBuffer> gn_pin = make_guarded(dev, gn_bp, off4);
    id<MTLBuffer> gn_pout = make_guarded(dev, gn_bp, off4);
    id<MTLBuffer> gn_en = make_guarded(dev, gn_be, off4);
    id<MTLBuffer> gn_bar = make_guarded(dev, gn_bb, off4);
    id<MTLBuffer> gn_sum = make_guarded(dev, sum_b, off4);
    float *gs = (float *)((uint8_t *)gn_sys.contents + off4);
    float *gp = (float *)((uint8_t *)gn_pin.contents + off4);
    for (uint32_t s = 0u; s < 8u; s++) {
        float *r = gs + 10u * s;
        r[0] = 0.0f; r[1] = 0.0f; r[2] = 1.0f;
        r[3] = 5e5f; r[4] = 1e6f; r[5] = 1e-24f;
        r[6] = 0.0f; r[7] = 0.0f; r[8] = 5e4f; r[9] = 0.0f;
        for (uint32_t k = 0u; k < 12u; k++) {
            double th = MAG_T_PI * (1.0 - (double)k / 11.0);
            size_t o = ((size_t)s * 12u + k) * 3u;
            gp[o] = (float)sin(th); gp[o + 1u] = 0.0f; gp[o + 2u] = (float)cos(th);
        }
    }

    // 6. Thermal
    bm_mag_thermal_params par_th =
        bm_mag_thermal_params_default(64u, 32u, 5e-13f, 188999ull);
    size_t th_b3 = 64u * 3u * sizeof(float);
    id<MTLBuffer> th_in = make_guarded(dev, th_b3, off4);
    id<MTLBuffer> th_out = make_guarded(dev, th_b3, off4);
    id<MTLBuffer> th_sum = make_guarded(dev, sum_b, off4);
    float *tptr = (float *)((uint8_t *)th_in.contents + off4);
    for (uint32_t i = 0u; i < 64u; i++) {
        rng_dir3(&seed, &tptr[3u * i], &tptr[3u * i + 1u], &tptr[3u * i + 2u]);
    }

    // Single CB: pre-encoder atomicity failure FIRST, then all 6 valid encodes!
    id<MTLCommandBuffer> cb = [q commandBuffer];
    CHECK(bm_gpu_mag_llg_f32_encode(ctx, (__bridge void *)cb,
                                    wrap_buf(llg_in, off4), nil_b, nil_b,
                                    wrap_buf(llg_in, off4), nil_b, nil_b,
                                    nil_b, &par_llg) == BM_ERR_ARG);
    CHECK(bm_gpu_mag_llg_f32_encode(ctx, (__bridge void *)cb,
                                    wrap_buf(llg_in, off4), nil_b, nil_b,
                                    wrap_buf(llg_out, off4), nil_b, nil_b,
                                    wrap_buf(llg_sum, off4), &par_llg) == BM_OK);
    CHECK(bm_gpu_mag_demag_f32_encode(ctx, (__bridge void *)cb,
                                      wrap_buf(dem_in, off4),
                                      wrap_buf(dem_out, off4), nil_b,
                                      wrap_buf(dem_sum, off4), &par_dem) == BM_OK);
    CHECK(bm_gpu_mag_skyrmion_f32_encode(ctx, (__bridge void *)cb,
                                         wrap_buf(sky_in, off4),
                                         wrap_buf(sky_out, off4), nil_b, nil_b,
                                         wrap_buf(sky_met, off4),
                                         wrap_buf(sky_sum, off4),
                                         &par_sky) == BM_OK);
    CHECK(bm_gpu_mag_hysteresis_f32_encode(ctx, (__bridge void *)cb,
                                           wrap_buf(hys_in, off4),
                                           wrap_buf(hys_lp, off4),
                                           wrap_buf(hys_mt, off4), nil_b,
                                           wrap_buf(hys_sum, off4),
                                           &par_hys) == BM_OK);
    CHECK(bm_gpu_mag_gneb_f32_encode(ctx, (__bridge void *)cb,
                                     wrap_buf(gn_sys, off4),
                                     wrap_buf(gn_pin, off4),
                                     wrap_buf(gn_pout, off4),
                                     wrap_buf(gn_en, off4),
                                     wrap_buf(gn_bar, off4), nil_b,
                                     wrap_buf(gn_sum, off4), &par_gn) == BM_OK);
    CHECK(bm_gpu_mag_thermal_f32_encode(ctx, (__bridge void *)cb,
                                        wrap_buf(th_in, off4), nil_b,
                                        wrap_buf(th_out, off4), nil_b,
                                        wrap_buf(th_sum, off4),
                                        &par_th) == BM_OK);
    [cb commit];
    [cb waitUntilCompleted];
    CHECK(cb.status == MTLCommandBufferStatusCompleted);

    // Check all 0xA5 guard canaries untouched
    CHECK(check_guard(llg_out, llg_b3, off4));
    CHECK(check_guard(llg_sum, sum_b, off4));
    CHECK(check_guard(dem_out, dem_b3, off4));
    CHECK(check_guard(dem_sum, sum_b, off4));
    CHECK(check_guard(sky_out, sky_b3, off4));
    CHECK(check_guard(sky_met, 16u, off4));
    CHECK(check_guard(sky_sum, sum_b, off4));
    CHECK(check_guard(hys_lp, hys_bl, off4));
    CHECK(check_guard(hys_mt, hys_bg, off4));
    CHECK(check_guard(hys_sum, sum_b, off4));
    CHECK(check_guard(gn_pout, gn_bp, off4));
    CHECK(check_guard(gn_en, gn_be, off4));
    CHECK(check_guard(gn_bar, gn_bb, off4));
    CHECK(check_guard(gn_sum, sum_b, off4));
    CHECK(check_guard(th_out, th_b3, off4));
    CHECK(check_guard(th_sum, sum_b, off4));

    // Check all 6 summary status words == 0.0f and raw bitmask == 0u
    id<MTLBuffer> sums[6] = {llg_sum, dem_sum, sky_sum, hys_sum, gn_sum, th_sum};
    for (int i = 0; i < 6; i++) {
        const float *sf = (const float *)((const uint8_t *)sums[i].contents + off4);
        const uint32_t *su = (const uint32_t *)sf;
        CHECK(isfinite(sf[0]) && isfinite(sf[1]) && isfinite(sf[2]));
        CHECK(sf[3] == 0.0f);
        CHECK(su[11] == 0u);
    }

    // 8 concurrent in-flight CBs exercising scratch pool growth & recycling
    NSMutableArray<id<MTLCommandBuffer>> *cbs = [NSMutableArray arrayWithCapacity:8u];
    NSMutableArray<id<MTLBuffer>> *outs = [NSMutableArray arrayWithCapacity:8u];
    for (uint32_t k = 0u; k < 8u; k++) {
        id<MTLBuffer> ob = make_shared(dev, llg_b3);
        [outs addObject:ob];
        id<MTLCommandBuffer> cbi = [q commandBuffer];
        CHECK(bm_gpu_mag_llg_f32_encode(ctx, (__bridge void *)cbi,
                                        wrap_buf(llg_in, off4), nil_b, nil_b,
                                        wrap_buf(ob, 0u), nil_b, nil_b, nil_b,
                                        &par_llg) == BM_OK);
        [cbi commit];
        [cbs addObject:cbi];
    }
    for (uint32_t k = 0u; k < 8u; k++) {
        [cbs[k] waitUntilCompleted];
        CHECK(cbs[k].status == MTLCommandBufferStatusCompleted);
        CHECK(max_abs_diff((float *)outs[k].contents,
                           (float *)((uint8_t *)llg_out.contents + off4),
                           128u * 3u) < 1e-6);
    }
    bm_gpu_mag_free(ctx);
}

static void test_hw_hetero_splits(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    bm_gpu_mag *ctx = NULL;
    CHECK(bm_gpu_mag_create((__bridge void *)dev, (__bridge void *)q,
                            BM_MAG_HETERO, &ctx, NULL, 0u) == BM_OK);
    CHECK(bm_gpu_mag_set_split(NULL, 0.5f) == BM_ERR_ARG);
    CHECK(bm_gpu_mag_set_split(ctx, NAN) == BM_ERR_NONFINITE);
    CHECK(bm_gpu_mag_set_split(ctx, -0.1f) == BM_ERR_RANGE);
    CHECK(bm_gpu_mag_set_split(ctx, 1.0f) == BM_ERR_RANGE);
    const bm_mag_buf nil_b = {NULL, 0u};

    // Extreme splits 0.01 / 0.50 / 0.99 + 0.00 adaptive reset + 66-call
    // steady info==NULL recalibration on Thermal
    {
        const uint32_t B = 512u;
        const size_t b3 = B * 3u * sizeof(float);
        id<MTLBuffer> b_in = make_shared(dev, b3);
        id<MTLBuffer> b_ref = make_shared(dev, b3);
        id<MTLBuffer> b_out = make_shared(dev, b3);
        uint64_t seed = 18840ull;
        float *mi = (float *)b_in.contents;
        for (uint32_t i = 0u; i < B; i++) {
            rng_dir3(&seed, &mi[3u * i], &mi[3u * i + 1u], &mi[3u * i + 2u]);
        }
        bm_mag_thermal_params par =
            bm_mag_thermal_params_default(B, 32u, 5e-13f, 4444ull);
        CHECK(bm_cpu_mag_thermal_f32((float *)b_in.contents, NULL,
                                     (float *)b_ref.contents, NULL, &par,
                                     NULL) == BM_OK);

        const float splits[3] = {0.01f, 0.50f, 0.99f};
        for (int s = 0; s < 3; s++) {
            CHECK(bm_gpu_mag_set_split(ctx, splits[s]) == BM_OK);
            bm_mag_info inf;
            CHECK(bm_gpu_mag_thermal_f32(ctx, wrap_buf(b_in, 0u), nil_b,
                                         wrap_buf(b_out, 0u), nil_b, &par,
                                         &inf) == BM_OK);
            CHECK(inf.gpu_items > 0u && inf.cpu_items > 0u);
            CHECK(inf.gpu_items + inf.cpu_items == B);
            CHECK(rel_l2_diff((float *)b_out.contents, (float *)b_ref.contents,
                              (size_t)B * 3u) < 5e-4);
        }

        // Unaligned split fallback: off = 4u with small B = 10 -> clean fallback!
        bm_mag_thermal_params par_sm =
            bm_mag_thermal_params_default(10u, 16u, 5e-13f, 4444ull);
        id<MTLBuffer> b_sm = make_guarded(dev, 10u * 3u * sizeof(float), 4u);
        CHECK(bm_gpu_mag_set_split(ctx, 0.5f) == BM_OK);
        CHECK(bm_gpu_mag_thermal_f32(ctx, wrap_buf(b_in, 0u), nil_b,
                                     wrap_buf(b_sm, 4u), nil_b, &par_sm,
                                     NULL) == BM_OK);
        CHECK(check_guard(b_sm, 10u * 3u * sizeof(float), 4u));

        // Reset to adaptive & run 66 steady calls with info == NULL
        CHECK(bm_gpu_mag_set_split(ctx, 0.0f) == BM_OK);
        for (uint32_t c = 0u; c < 66u; c++) {
            CHECK(bm_gpu_mag_thermal_f32(ctx, wrap_buf(b_in, 0u), nil_b,
                                         wrap_buf(b_out, 0u), nil_b, &par,
                                         NULL) == BM_OK);
        }
        CHECK(rel_l2_diff((float *)b_out.contents, (float *)b_ref.contents,
                          (size_t)B * 3u) < 5e-4);
    }

    // Extreme splits + 66-call recalibration on Hysteresis & GNEB
    {
        const uint32_t B = 128u, nf = 32u;
        id<MTLBuffer> b_gr = make_shared(dev, B * 4u * sizeof(float));
        id<MTLBuffer> b_lp = make_shared(dev, B * 2u * nf * sizeof(float));
        id<MTLBuffer> b_mt = make_shared(dev, B * 4u * sizeof(float));
        float *gr = (float *)b_gr.contents;
        for (uint32_t g = 0u; g < B; g++) {
            gr[4u * g] = 0.01f * (float)g; gr[4u * g + 1u] = 5e5f;
            gr[4u * g + 2u] = 1e6f; gr[4u * g + 3u] = 0.0f;
        }
        bm_mag_hysteresis_params par =
            bm_mag_hysteresis_params_default(B, nf, 2e6f);
        CHECK(bm_gpu_mag_set_split(ctx, 0.50f) == BM_OK);
        bm_mag_info inf;
        CHECK(bm_gpu_mag_hysteresis_f32(ctx, wrap_buf(b_gr, 0u),
                                        wrap_buf(b_lp, 0u), wrap_buf(b_mt, 0u),
                                        nil_b, &par, &inf) == BM_OK);
        CHECK(inf.gpu_items > 0u && inf.cpu_items > 0u);
        CHECK(bm_gpu_mag_set_split(ctx, 0.0f) == BM_OK);
        for (uint32_t c = 0u; c < 66u; c++) {
            CHECK(bm_gpu_mag_hysteresis_f32(ctx, wrap_buf(b_gr, 0u),
                                            wrap_buf(b_lp, 0u),
                                            wrap_buf(b_mt, 0u), nil_b, &par,
                                            NULL) == BM_OK);
        }
    }
    bm_gpu_mag_free(ctx);
}

typedef struct hw_stress_arg {
    bm_gpu_mag *ctx;
    id<MTLDevice> dev;
    id<MTLCommandQueue> q;
    uint32_t tid;
    int bad;
} hw_stress_arg;

static void *hw_stress_worker(void *arg)
{
    hw_stress_arg *a = (hw_stress_arg *)arg;
    const bm_mag_buf nil_b = {NULL, 0u};
    @autoreleasepool {
        uint64_t seed = 28800ull + (uint64_t)a->tid * 313ull;
        const uint32_t B = 64u;
        id<MTLBuffer> b_in =
            [a->dev newBufferWithLength:B * 3u * sizeof(float)
                                options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_out =
            [a->dev newBufferWithLength:B * 3u * sizeof(float)
                                options:MTLResourceStorageModeShared];
        float *mi = (float *)b_in.contents;
        for (uint32_t i = 0u; i < B; i++) {
            rng_dir3(&seed, &mi[3u * i], &mi[3u * i + 1u], &mi[3u * i + 2u]);
        }
        bm_mag_thermal_params par =
            bm_mag_thermal_params_default(B, 16u, 5e-13f, 188ull + a->tid);
        for (uint32_t r = 0u; r < 6u; r++) {
            if ((a->tid & 1u) == 0u) {
                if (bm_gpu_mag_set_split(a->ctx, (r & 1u) ? 0.5f : 0.0f) !=
                    BM_OK) {
                    a->bad = 1;
                }
            }
            if ((r & 1u) == 0u) {
                if (bm_gpu_mag_thermal_f32(a->ctx, wrap_buf(b_in, 0u), nil_b,
                                           wrap_buf(b_out, 0u), nil_b, &par,
                                           NULL) != BM_OK) {
                    a->bad = 1;
                }
            } else {
                id<MTLCommandBuffer> cb = [a->q commandBuffer];
                if (bm_gpu_mag_thermal_f32_encode(
                        a->ctx, (__bridge void *)cb, wrap_buf(b_in, 0u), nil_b,
                        wrap_buf(b_out, 0u), nil_b, nil_b, &par) != BM_OK) {
                    a->bad = 1;
                } else {
                    [cb commit];
                    [cb waitUntilCompleted];
                    if (cb.status != MTLCommandBufferStatusCompleted) a->bad = 1;
                }
            }
        }
    }
    return NULL;
}

static void test_hw_tsan_stress(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    bm_gpu_mag *ctx = NULL;
    CHECK(bm_gpu_mag_create((__bridge void *)dev, (__bridge void *)q,
                            BM_MAG_HETERO, &ctx, NULL, 0u) == BM_OK);
    pthread_t th[4];
    hw_stress_arg args[4];
    for (uint32_t i = 0u; i < 4u; i++) {
        args[i].ctx = ctx;
        args[i].dev = dev;
        args[i].q = q;
        args[i].tid = i;
        args[i].bad = 0;
        CHECK(pthread_create(&th[i], NULL, hw_stress_worker, &args[i]) == 0);
    }
    for (uint32_t i = 0u; i < 4u; i++) {
        CHECK(pthread_join(th[i], NULL) == 0);
        CHECK(args[i].bad == 0);
    }
    bm_gpu_mag_free(ctx);
}

#define MAG_AUTO_CHECK(cond, msg, ...)                                        \
    do {                                                                     \
        if (!(cond)) {                                                       \
            fprintf(stderr, "FAIL %s:%d: " msg "\n", __FILE__, __LINE__,      \
                    ##__VA_ARGS__);                                          \
            g_failures++;                                                    \
        }                                                                    \
    } while (0)

// AUTO keeps a small film on the CPU and a large one on the GPU. The route is
// asserted on the engine's own gpu_ns (0.0 when no command buffer ran) and the
// bytes are compared against the explicit engine, never on timing.
static void test_hw_auto_llg_route(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    char msg[256] = {0};
    bm_gpu_mag *e_cpu = NULL, *e_gpu = NULL, *e_auto = NULL;
    CHECK(bm_gpu_mag_create((__bridge void *)dev, (__bridge void *)q, BM_MAG_CPU,
                            &e_cpu, msg, sizeof msg) == BM_OK);
    CHECK(bm_gpu_mag_create((__bridge void *)dev, (__bridge void *)q, BM_MAG_GPU,
                            &e_gpu, msg, sizeof msg) == BM_OK);
    CHECK(bm_gpu_mag_create((__bridge void *)dev, (__bridge void *)q,
                            BM_MAG_AUTO, &e_auto, msg, sizeof msg) == BM_OK);
    const bm_mag_buf nil_b = {NULL, 0u};

    struct {
        uint32_t nx, ny, nz, steps;
        int cpu; // expected AUTO route
    } rows[] = {
        {32u, 32u, 1u, 10u, 1},    // 1,024 voxels: the small film a 32x32
                                   // microscope film starts at
        {64u, 32u, 1u, 10u, 1},    // 2,048 voxels, inside the small-film bound
        {64u, 32u, 1u, 1000u, 1},  // 2,048 voxels and a long run: the step
                                   // count does not move the crossover
        {64u, 64u, 1u, 4u, 1},     // 4,096 voxels with a small step budget
        {64u, 64u, 1u, 20u, 0},    // same film past the work bound: GPU
        {256u, 256u, 1u, 10u, 0},  // 65,536 voxels: GPU at any step count
    };
    const size_t rows_n = sizeof rows / sizeof rows[0];

    for (size_t r = 0u; r < rows_n; r++) {
        const uint32_t nx = rows[r].nx, ny = rows[r].ny, nz = rows[r].nz;
        const size_t vox = (size_t)nx * ny * nz;
        const size_t b3 = vox * 3u * sizeof(float), b1 = vox * sizeof(float);
        bm_mag_llg_params par =
            bm_mag_llg_params_default(nx, ny, nz, rows[r].steps, 5e-9f, 1e-13f);
        par.h_ext[2] = 1.0e5f;
        id<MTLBuffer> b_in = make_shared(dev, b3);
        id<MTLBuffer> b_cpu = make_shared(dev, b3);
        id<MTLBuffer> b_auto = make_shared(dev, b3);
        id<MTLBuffer> b_gpu = make_shared(dev, b3);
        id<MTLBuffer> b_heff = make_shared(dev, b3);
        id<MTLBuffer> b_en = make_shared(dev, b1);
        float *m = (float *)b_in.contents;
        for (size_t i = 0u; i < vox; i++) {
            m[3u * i] = 0.0f;
            m[3u * i + 1u] = 0.0f;
            m[3u * i + 2u] = 1.0f;
        }

        CHECK(bm_gpu_mag_llg_f32(e_cpu, wrap_buf(b_in, 0u), nil_b, nil_b,
                                 wrap_buf(b_cpu, 0u), nil_b, nil_b, &par,
                                 NULL) == BM_OK);
        bm_mag_info info;
        double auto_gns = -1.0;
        memset(&info, 0, sizeof info);
        info.gpu_ns = -1.0;
        CHECK(bm_gpu_mag_llg_f32(e_auto, wrap_buf(b_in, 0u), nil_b, nil_b,
                                 wrap_buf(b_auto, 0u), wrap_buf(b_heff, 0u),
                                 wrap_buf(b_en, 0u), &par, &info) == BM_OK);
        auto_gns = info.gpu_ns;
        if (rows[r].cpu) {
            MAG_AUTO_CHECK(auto_gns == 0.0,
                  "llg %ux%ux%u/%u AUTO must stay on the CPU (gpu_ns %.0f)", nx,
                  ny, nz, rows[r].steps, auto_gns);
            MAG_AUTO_CHECK(memcmp(b_cpu.contents, b_auto.contents, b3) == 0,
                  "llg %ux%ux%u/%u AUTO bytes match the CPU engine", nx, ny, nz,
                  rows[r].steps);
        } else {
            MAG_AUTO_CHECK(auto_gns > 0.0,
                  "llg %ux%ux%u/%u AUTO must run on the GPU (gpu_ns %.0f)", nx,
                  ny, nz, rows[r].steps, auto_gns);
            CHECK(bm_gpu_mag_llg_f32(e_gpu, wrap_buf(b_in, 0u), nil_b, nil_b,
                                     wrap_buf(b_gpu, 0u), nil_b, nil_b, &par,
                                     NULL) == BM_OK);
            MAG_AUTO_CHECK(max_abs_diff((float *)b_gpu.contents,
                               (float *)b_auto.contents, vox * 3u) < 1e-5,
                  "llg %ux%ux%u/%u AUTO tracks the GPU engine", nx, ny, nz,
                  rows[r].steps);
        }

        // Private storage still belongs to the GPU at every size.
        id<MTLBuffer> b_priv_in = upload_private(dev, q, m, b3);
        id<MTLBuffer> b_priv_out = upload_private(dev, q, NULL, b3);
        memset(&info, 0, sizeof info);
        info.gpu_ns = -1.0;
        CHECK(bm_gpu_mag_llg_f32(e_auto, wrap_buf(b_priv_in, 0u), nil_b, nil_b,
                                 wrap_buf(b_priv_out, 0u), nil_b, nil_b, &par,
                                 &info) == BM_OK);
        MAG_AUTO_CHECK(info.gpu_ns > 0.0,
              "llg %ux%ux%u/%u private storage stays on the GPU (gpu_ns %.0f)",
              nx, ny, nz, rows[r].steps, info.gpu_ns);
    }

    bm_gpu_mag_free(e_auto);
    bm_gpu_mag_free(e_gpu);
    bm_gpu_mag_free(e_cpu);
}

static void test_cpu_audit_hardening(void)
{
    // 1. vol_cell float32 overflow/underflow & stt/sot gp-scaled overflow
    {
        bm_mag_llg_params llg_p =
            bm_mag_llg_params_default(4u, 4u, 1u, 1u, 5e-9f, 1e-13f);
        llg_p.dx = 1e14f; llg_p.dy = 1e14f; llg_p.dz = 1e14f;
        CHECK(bm_mag_llg_params_check(&llg_p) == BM_ERR_RANGE);
        llg_p = bm_mag_llg_params_default(4u, 4u, 1u, 1u, 5e-9f, 1e-13f);
        llg_p.a_ex = 0.0f;
        llg_p.dx = 1e-15f; llg_p.dy = 1e-15f; llg_p.dz = 1e-15f;
        CHECK(bm_mag_llg_params_check(&llg_p) == BM_ERR_RANGE);
        llg_p = bm_mag_llg_params_default(4u, 4u, 1u, 1u, 5e-9f, 1e-30f);
        llg_p.gamma = 1e20f; llg_p.stt_dl = 1e25f;
        CHECK(bm_mag_llg_params_check(&llg_p) == BM_ERR_RANGE);
    }
    {
        bm_mag_demag_params dem_p =
            bm_mag_demag_params_default(4u, 4u, 1u, 1e14f, 1e14f, 1e14f);
        CHECK(bm_mag_demag_params_check(&dem_p) == BM_ERR_RANGE);
        dem_p = bm_mag_demag_params_default(4u, 4u, 1u, 1e-15f, 1e-15f, 1e-15f);
        CHECK(bm_mag_demag_params_check(&dem_p) == BM_ERR_RANGE);
        dem_p = bm_mag_demag_params_default(8u, 8u, 1u, 5e-9f, 5e-9f, 5e-9f);
        dem_p.mu0 = 1e35f; dem_p.m_s = 1e-36f;
        CHECK(bm_mag_demag_params_check(&dem_p) == BM_ERR_RANGE);
    }
    {
        bm_mag_skyrmion_params sky_p =
            bm_mag_skyrmion_params_default(8u, 8u, 1u, 1e14f, 1e-13f);
        sky_p.thickness = 1e14f;
        CHECK(bm_mag_skyrmion_params_check(&sky_p) == BM_ERR_RANGE);
        sky_p = bm_mag_skyrmion_params_default(8u, 8u, 1u, 1e-15f, 1e-13f);
        sky_p.a_ex = 0.0f; sky_p.d_dmi = 0.0f; sky_p.thickness = 1e-15f;
        CHECK(bm_mag_skyrmion_params_check(&sky_p) == BM_ERR_RANGE);
        sky_p = bm_mag_skyrmion_params_default(8u, 8u, 1u, 2e-9f, 1e-30f);
        sky_p.gamma = 1e20f; sky_p.sot_dl = 1e25f;
        CHECK(bm_mag_skyrmion_params_check(&sky_p) == BM_ERR_RANGE);
    }

    // 2. GNEB large-H non-overflowing scale & ku*vol float32 overflow rejection
    {
        bm_mag_gneb_params gn_p = bm_mag_gneb_params_default(1u, 5u, 1u, 8u);
        float sys[10] = {0.0f, 0.0f, 1.0f, 1e5f, 1e6f, 1e-24f,
                         1e20f, 0.0f, 0.0f, 0.0f};
        float pin[15], pout[15], en[5], bar[4];
        for (uint32_t k = 0u; k < 5u; k++) {
            double th = MAG_T_PI * (double)k / 4.0;
            pin[3u * k] = (float)sin(th);
            pin[3u * k + 1u] = 0.0f;
            pin[3u * k + 2u] = (float)cos(th);
        }
        CHECK(bm_cpu_mag_gneb_f32(sys, pin, pout, en, bar, NULL, &gn_p, NULL) ==
              BM_OK);
        sys[3] = 1e25f; sys[5] = 1e25f; sys[6] = 0.0f;
        CHECK(bm_cpu_mag_gneb_f32(sys, pin, pout, en, bar, NULL, &gn_p, NULL) ==
              BM_ERR_RANGE);
    }

    // 3. Thermal NEON 4-wide large-step renormalization fallback parity
    {
        bm_mag_thermal_params th_p =
            bm_mag_thermal_params_default(8u, 2u, 1e-3f, 188ull);
        th_p.alpha = 0.1f; th_p.k_u = 0.0f; th_p.temp_k = 0.0f;
        th_p.h_ext[0] = 0.0f; th_p.h_ext[1] = 0.0f; th_p.h_ext[2] = 1e14f;
        float m_in[24], m_out[24];
        for (uint32_t i = 0u; i < 8u; i++) {
            m_in[3u * i] = 0.6f; m_in[3u * i + 1u] = 0.0f; m_in[3u * i + 2u] = 0.8f;
        }
        CHECK(bm_cpu_mag_thermal_f32(m_in, NULL, m_out, NULL, &th_p, NULL) ==
              BM_OK);
        for (uint32_t i = 0u; i < 8u; i++) {
            double nrm = sqrt((double)m_out[3u * i] * m_out[3u * i] +
                              (double)m_out[3u * i + 1u] * m_out[3u * i + 1u] +
                              (double)m_out[3u * i + 2u] * m_out[3u * i + 2u]);
            CHECK(fabs(nrm - 1.0) < 1e-5);
        }
    }
}

static void test_hw_audit_hardening(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    bm_gpu_mag *ctx_gpu = NULL, *ctx_cpu = NULL;
    CHECK(bm_gpu_mag_create((__bridge void *)dev, (__bridge void *)q, BM_MAG_GPU,
                            &ctx_gpu, NULL, 0u) == BM_OK);
    CHECK(bm_gpu_mag_create((__bridge void *)dev, (__bridge void *)q, BM_MAG_CPU,
                            &ctx_cpu, NULL, 0u) == BM_OK);
    const bm_mag_buf nil_b = {NULL, 0u};

    // 1. 1x1x1 Demag output overflow -> BM_ERR_NONFINITE on BOTH CPU and GPU
    {
        bm_mag_demag_params dem_p =
            bm_mag_demag_params_default(1u, 1u, 1u, 5e-9f, 5e-9f, 5e-9f);
        dem_p.m_s = 1e30f;
        id<MTLBuffer> b_in = make_shared(dev, 64u);
        id<MTLBuffer> b_out = make_shared(dev, 64u);
        float *mi = (float *)b_in.contents;
        mi[0] = 1e20f; mi[1] = 0.0f; mi[2] = 0.0f;
        CHECK(bm_gpu_mag_demag_f32(ctx_cpu, wrap_buf(b_in, 0u),
                                   wrap_buf(b_out, 0u), nil_b, &dem_p,
                                   NULL) == BM_ERR_NONFINITE);
        CHECK(bm_gpu_mag_demag_f32(ctx_gpu, wrap_buf(b_in, 0u),
                                   wrap_buf(b_out, 0u), nil_b, &dem_p,
                                   NULL) == BM_ERR_NONFINITE);
    }

    // 2. GNEB large-H (hx=1e20, vol=1e-24) succeeds on BOTH SG32 & TG64,
    //    and ku*vol overflow rejects with BM_ERR_RANGE on BOTH CPU and GPU
    {
        const uint32_t ps_list[2] = {5u, 36u};
        for (int ic = 0; ic < 2; ic++) {
            uint32_t np = ps_list[ic];
            bm_mag_gneb_params gn_p = bm_mag_gneb_params_default(1u, np, 1u, 6u);
            id<MTLBuffer> b_sys = make_shared(dev, 64u);
            id<MTLBuffer> b_pin = make_shared(dev, (size_t)np * 3u * sizeof(float));
            id<MTLBuffer> b_pout = make_shared(dev, (size_t)np * 3u * sizeof(float));
            id<MTLBuffer> b_en = make_shared(dev, (size_t)np * sizeof(float));
            id<MTLBuffer> b_bar = make_shared(dev, 64u);
            float *sys = (float *)b_sys.contents;
            float *pin = (float *)b_pin.contents;
            sys[0] = 0.0f; sys[1] = 0.0f; sys[2] = 1.0f;
            sys[3] = 1e5f; sys[4] = 1e6f; sys[5] = 1e-24f;
            sys[6] = 1e20f; sys[7] = 0.0f; sys[8] = 0.0f; sys[9] = 0.0f;
            for (uint32_t k = 0u; k < np; k++) {
                double th = MAG_T_PI * (double)k / (double)(np - 1u);
                pin[3u * k] = (float)sin(th);
                pin[3u * k + 1u] = 0.0f;
                pin[3u * k + 2u] = (float)cos(th);
            }
            CHECK(bm_gpu_mag_gneb_f32(ctx_cpu, wrap_buf(b_sys, 0u),
                                      wrap_buf(b_pin, 0u), wrap_buf(b_pout, 0u),
                                      wrap_buf(b_en, 0u), wrap_buf(b_bar, 0u),
                                      nil_b, &gn_p, NULL) == BM_OK);
            CHECK(bm_gpu_mag_gneb_f32(ctx_gpu, wrap_buf(b_sys, 0u),
                                      wrap_buf(b_pin, 0u), wrap_buf(b_pout, 0u),
                                      wrap_buf(b_en, 0u), wrap_buf(b_bar, 0u),
                                      nil_b, &gn_p, NULL) == BM_OK);
            sys[3] = 1e25f; sys[5] = 1e25f; sys[6] = 0.0f;
            CHECK(bm_gpu_mag_gneb_f32(ctx_cpu, wrap_buf(b_sys, 0u),
                                      wrap_buf(b_pin, 0u), wrap_buf(b_pout, 0u),
                                      wrap_buf(b_en, 0u), wrap_buf(b_bar, 0u),
                                      nil_b, &gn_p, NULL) == BM_ERR_RANGE);
            CHECK(bm_gpu_mag_gneb_f32(ctx_gpu, wrap_buf(b_sys, 0u),
                                      wrap_buf(b_pin, 0u), wrap_buf(b_pout, 0u),
                                      wrap_buf(b_en, 0u), wrap_buf(b_bar, 0u),
                                      nil_b, &gn_p, NULL) == BM_ERR_RANGE);
        }
    }

    // 3. Thermal large-step renormalization parity between NEON 4-wide CPU & GPU
    {
        bm_mag_thermal_params th_p =
            bm_mag_thermal_params_default(8u, 2u, 1e-3f, 188ull);
        th_p.alpha = 0.1f; th_p.k_u = 0.0f; th_p.temp_k = 0.0f;
        th_p.h_ext[0] = 0.0f; th_p.h_ext[1] = 0.0f; th_p.h_ext[2] = 1e14f;
        id<MTLBuffer> b_in = make_shared(dev, 8u * 3u * sizeof(float));
        id<MTLBuffer> b_oc = make_shared(dev, 8u * 3u * sizeof(float));
        id<MTLBuffer> b_og = make_shared(dev, 8u * 3u * sizeof(float));
        float *mi = (float *)b_in.contents;
        for (uint32_t i = 0u; i < 8u; i++) {
            mi[3u * i] = 0.6f; mi[3u * i + 1u] = 0.0f; mi[3u * i + 2u] = 0.8f;
        }
        CHECK(bm_gpu_mag_thermal_f32(ctx_cpu, wrap_buf(b_in, 0u), nil_b,
                                     wrap_buf(b_oc, 0u), nil_b, &th_p,
                                     NULL) == BM_OK);
        CHECK(bm_gpu_mag_thermal_f32(ctx_gpu, wrap_buf(b_in, 0u), nil_b,
                                     wrap_buf(b_og, 0u), nil_b, &th_p,
                                     NULL) == BM_OK);
        CHECK(max_abs_diff((float *)b_oc.contents, (float *)b_og.contents,
                           24u) < 1e-5);
    }

    bm_gpu_mag_free(ctx_gpu);
    bm_gpu_mag_free(ctx_cpu);
}

int main(int argc, char **argv)
{
    @autoreleasepool {
        int run_hw = (argc > 1 && strcmp(argv[1], "hw") == 0);
        if (!run_hw) {
            test_validation();
            test_llg_physics();
            test_demag_physics();
            test_skyrmion_physics();
            test_hysteresis_physics();
            test_gneb_physics();
            test_thermal_physics();
            test_cpu_tsan_stress();
            test_cpu_audit_hardening();
        } else {
            id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
            if (dev == nil) return 77;
            id<MTLCommandQueue> q = [dev newCommandQueue];
            CHECK(q != nil);
            test_hw_parity(dev, q);
            test_hw_private_and_errors(dev, q);
            test_hw_encode_chain(dev, q);
            test_hw_hetero_splits(dev, q);
            test_hw_tsan_stress(dev, q);
            test_hw_audit_hardening(dev, q);
            test_hw_auto_llg_route(dev, q);
        }
    }
    if (g_failures != 0) {
        fprintf(stderr, "test_mag: %d failure(s)\n", g_failures);
        return 1;
    }
    return 0;
}
