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

#include <baremetal/cosmo.h>

#define CT_PI 3.14159265358979323846264338327950288
#define CT_TWO_PI 6.28318530717958647692528676655900577

static int g_failures = 0;

#define CHECK(cond)                                                          \
    do {                                                                     \
        if (!(cond)) {                                                       \
            fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);  \
            g_failures++;                                                    \
        }                                                                    \
    } while (0)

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

// ---------------------------------------------------------------------------
// 1. Strict Parameter & Data Validation (NONFINITE > RANGE > ARG + FTZ + Overlap)
// ---------------------------------------------------------------------------

static void test_validation(void)
{
    // FLRW
    {
        bm_cosmo_flrw_params par = bm_cosmo_flrw_params_default(4u, 8u);
        CHECK(bm_cosmo_flrw_params_check(&par) == BM_OK);
        CHECK(bm_cosmo_flrw_params_check(NULL) == BM_ERR_ARG);
        bm_cosmo_flrw_params bad = par; bad.flags = 1u;
        CHECK(bm_cosmo_flrw_params_check(&bad) == BM_ERR_ARG);
        bad = par; bad.threads = BM_COSMO_MAX_THREADS + 1u;
        CHECK(bm_cosmo_flrw_params_check(&bad) == BM_ERR_ARG);
        bad = par; bad.n_z = 0u;
        CHECK(bm_cosmo_flrw_params_check(&bad) == BM_ERR_RANGE);

        float mod[24] = {0}, zg[8], dout[256], grout[32];
        for (int i = 0; i < 4; i++) {
            mod[i * 6 + 0] = 0.3f; mod[i * 6 + 1] = 0.7f;
            mod[i * 6 + 3] = -1.0f; mod[i * 6 + 5] = 0.7f;
        }
        for (int j = 0; j < 8; j++) zg[j] = 0.25f * (float)j;
        CHECK(bm_cpu_cosmo_flrw_f32(mod, zg, mod, NULL, &par, NULL) == BM_ERR_ARG);
        CHECK(bm_cpu_cosmo_flrw_f32(mod, zg, dout, dout, &par, NULL) == BM_ERR_ARG);
        CHECK(bm_cpu_cosmo_flrw_f32(mod, zg, dout, grout, &par, NULL) == BM_OK);
        // Subnormal FTZ guard: h = 0.5 * FLT_MIN -> BM_ERR_RANGE
        mod[5] = FLT_MIN * 0.5f;
        CHECK(bm_cpu_cosmo_flrw_f32(mod, zg, dout, NULL, &par, NULL) == BM_ERR_RANGE);
        // NONFINITE > RANGE priority
        mod[23] = NAN;
        CHECK(bm_cpu_cosmo_flrw_f32(mod, zg, dout, NULL, &par, NULL) == BM_ERR_NONFINITE);
    }

    // Transit
    {
        bm_cosmo_transit_params par = bm_cosmo_transit_params_default(2u, 16u);
        CHECK(bm_cosmo_transit_params_check(&par) == BM_OK);
        CHECK(bm_cosmo_transit_params_check(NULL) == BM_ERR_ARG);
        float mod[24] = {0}, tm[16] = {0}, fo[32], rvo[32], c2[2], of[16], os[16];
        for (int i = 0; i < 2; i++) {
            mod[i * 12 + 1] = 3.0f; mod[i * 12 + 2] = 0.1f;
            mod[i * 12 + 3] = 10.0f; mod[i * 12 + 4] = (float)(0.5 * CT_PI);
            mod[i * 12 + 11] = 1.0f;
        }
        for (int j = 0; j < 16; j++) {
            tm[j] = -0.1f + 0.0125f * (float)j;
            of[j] = 1.0f; os[j] = 1e-3f;
        }
        CHECK(bm_cpu_cosmo_transit_f32(mod, tm, NULL, NULL, fo, NULL, c2, &par, NULL) == BM_ERR_ARG);
        CHECK(bm_cpu_cosmo_transit_f32(mod, tm, of, os, fo, rvo, c2, &par, NULL) == BM_OK);
        os[3] = FLT_MIN * 0.5f;
        CHECK(bm_cpu_cosmo_transit_f32(mod, tm, of, os, fo, NULL, c2, &par, NULL) == BM_ERR_RANGE);
        mod[23] = INFINITY;
        CHECK(bm_cpu_cosmo_transit_f32(mod, tm, of, os, fo, NULL, c2, &par, NULL) == BM_ERR_NONFINITE);
    }

    // PM3D
    {
        bm_cosmo_pm3d_params par = bm_cosmo_pm3d_params_default(8u, 16u, 2u, 10.0f, 0.1f, 0.2f);
        CHECK(bm_cosmo_pm3d_params_check(&par) == BM_OK);
        CHECK(bm_cosmo_pm3d_params_check(NULL) == BM_ERR_ARG);
        bm_cosmo_pm3d_params bad = par; bad.fd_order = 3u;
        CHECK(bm_cosmo_pm3d_params_check(&bad) == BM_ERR_ARG);
        bad = par; bad.grid_n = 12u;
        CHECK(bm_cosmo_pm3d_params_check(&bad) == BM_ERR_RANGE);
        bad = par; bad.box_size = NAN; bad.grid_n = 12u;
        CHECK(bm_cosmo_pm3d_params_check(&bad) == BM_ERR_NONFINITE);
        bad = par; bad.box_size = FLT_MIN * 0.5f;
        CHECK(bm_cosmo_pm3d_params_check(&bad) == BM_ERR_RANGE);
    }

    // Lensing
    {
        bm_cosmo_lensing_params par = bm_cosmo_lensing_params_default(16u, 2u);
        CHECK(bm_cosmo_lensing_params_check(&par) == BM_OK);
        bm_cosmo_lensing_params bad = par; bad.crit_thresh = NAN; bad.n_lenses = 0u;
        CHECK(bm_cosmo_lensing_params_check(&bad) == BM_ERR_NONFINITE);
        bad = par; bad.eps_reg = -1.0f;
        CHECK(bm_cosmo_lensing_params_check(&bad) == BM_ERR_RANGE);
    }

    // PK_CL
    {
        bm_cosmo_pk_cl_params par = bm_cosmo_pk_cl_params_default(2u, 32u, 8u, 2u, 8u, 8u);
        CHECK(bm_cosmo_pk_cl_params_check(&par) == BM_OK);
        bm_cosmo_pk_cl_params bad = par; bad.r8_mpc_h = NAN; bad.n_k = 2u;
        CHECK(bm_cosmo_pk_cl_params_check(&bad) == BM_ERR_NONFINITE);
        bad = par; bad.n_k = 4u;
        CHECK(bm_cosmo_pk_cl_params_check(&bad) == BM_ERR_RANGE);
    }

    // Stellar
    {
        bm_cosmo_stellar_params par = bm_cosmo_stellar_params_default(4u, 64u, 8u);
        CHECK(bm_cosmo_stellar_params_check(&par) == BM_OK);
        bm_cosmo_stellar_params bad = par; bad.tau_max = NAN; bad.n_steps = 2u;
        CHECK(bm_cosmo_stellar_params_check(&bad) == BM_ERR_NONFINITE);
        bad = par; bad.n_steps = 8u;
        CHECK(bm_cosmo_stellar_params_check(&bad) == BM_ERR_RANGE);
    }
}

// ---------------------------------------------------------------------------
// 2. Pillar 1 Physics: FLRW Exact EdS, de Sitter, Etherington, Curvature
// ---------------------------------------------------------------------------

static void test_flrw_physics(void)
{
    const uint32_t nm = 8u, nz = 32u;
    float models[8u * 6u] = {
        // 0: Exact Einstein-de Sitter (Om=1, Ol=0, Or=0, h=0.7)
        1.0f, 0.0f, 0.0f, -1.0f, 0.0f, 0.7f,
        // 1: Exact de Sitter (Om=0, Ol=1, Or=0, h=0.7)
        0.0f, 1.0f, 0.0f, -1.0f, 0.0f, 0.7f,
        // 2: Planck flat LCDM
        0.315f, 0.685f, 9.0e-5f, -1.0f, 0.0f, 0.674f,
        // 3: Open universe (Ok = +0.4)
        0.3f, 0.3f, 0.0f, -1.0f, 0.0f, 0.7f,
        // 4: Closed universe (Ok = -0.3)
        0.5f, 0.8f, 0.0f, -1.0f, 0.0f, 0.7f,
        // 5: Dynamic w0-waCDM
        0.3f, 0.7f, 0.0f, -0.85f, -0.5f, 0.68f,
        // 6: Near-flat open (Ok = +1e-7)
        0.3f, 0.7f - 1e-7f, 0.0f, -1.0f, 0.0f, 0.7f,
        // 7: Near-flat closed (Ok = -1e-7)
        0.3f, 0.7f + 1e-7f, 0.0f, -1.0f, 0.0f, 0.7f,
    };
    float zg[32];
    for (uint32_t j = 0u; j < nz; j++) zg[j] = 0.1f * (float)j;

    float d1t[8u * 32u * 8u], g1t[8u * 32u];
    float d10t[8u * 32u * 8u], g10t[8u * 32u];
    bm_cosmo_flrw_params par1 = bm_cosmo_flrw_params_default(nm, nz);
    par1.threads = 1u;
    bm_cosmo_flrw_params par10 = bm_cosmo_flrw_params_default(nm, nz);
    bm_cosmo_info info1, info10;
    CHECK(bm_cpu_cosmo_flrw_f32(models, zg, d1t, g1t, &par1, &info1) == BM_OK);
    CHECK(bm_cpu_cosmo_flrw_f32(models, zg, d10t, g10t, &par10, &info10) == BM_OK);
    CHECK(max_abs_diff(d1t, d10t, nm * nz * 8u) < 1e-6);
    CHECK(max_abs_diff(g1t, g10t, nm * nz) < 1e-6);

    // Exact Einstein-de Sitter check (model 0)
    const double dh0 = BM_COSMO_C_KMS / 70.0;
    const double th0 = BM_COSMO_TH100_GYR / 0.7;
    double eds_chi_err = 0.0, eds_dp_err = 0.0, eds_f_err = 0.0, eds_tl_err = 0.0;
    for (uint32_t j = 0u; j < nz; j++) {
        double zv = (double)zg[j], opz = 1.0 + zv;
        const float *r = d1t + (size_t)j * 8u;
        double chi_ex = 2.0 * dh0 * (1.0 - 1.0 / sqrt(opz));
        double tl_ex = (2.0 / 3.0) * th0 * (1.0 - 1.0 / (opz * sqrt(opz)));
        double dp_ex = 1.0 / opz;
        eds_chi_err = fmax(eds_chi_err, fabs((double)r[1] - chi_ex) / (dh0 + 1.0));
        eds_tl_err = fmax(eds_tl_err, fabs((double)r[5] - tl_ex) / th0);
        eds_dp_err = fmax(eds_dp_err, fabs((double)r[7] - dp_ex));
        eds_f_err = fmax(eds_f_err, fabs((double)g1t[j] - 1.0));
    }
    CHECK(eds_chi_err < 1e-5);
    CHECK(eds_tl_err < 1e-5);
    CHECK(eds_dp_err < 1e-5);
    CHECK(eds_f_err < 1e-5);

    // Exact de Sitter limit (model 1)
    double ds_chi_err = 0.0, ds_tl_err = 0.0, ds_dp_err = 0.0, ds_f_err = 0.0;
    for (uint32_t j = 0u; j < nz; j++) {
        double zv = (double)zg[j];
        const float *r = d1t + (nz + j) * 8u;
        ds_chi_err = fmax(ds_chi_err, fabs((double)r[1] - dh0 * zv) / dh0);
        ds_tl_err = fmax(ds_tl_err, fabs((double)r[5] - th0 * log1p(zv)) / th0);
        ds_dp_err = fmax(ds_dp_err, fabs((double)r[7] - 1.0));
        ds_f_err = fmax(ds_f_err, fabs((double)g1t[nz + j]));
    }
    CHECK(ds_chi_err < 1e-5);
    CHECK(ds_tl_err < 1e-5);
    CHECK(ds_dp_err < 1e-6);
    CHECK(ds_f_err < 1e-6);

    // Exact Etherington Distance-Duality Law: d_L = (1 + z)^2 d_A across all 8 models
    double eth_err = 0.0;
    for (uint32_t m = 0u; m < nm; m++) {
        for (uint32_t j = 1u; j < nz; j++) {
            const float *r = d1t + ((size_t)m * nz + j) * 8u;
            double opz2 = (1.0 + (double)zg[j]) * (1.0 + (double)zg[j]);
            double e = fabs((double)r[3] - opz2 * (double)r[4]) / ((double)r[3] + 1.0);
            if (e > eth_err) eth_err = e;
        }
    }
    CHECK(eth_err < 1e-6);

    // Open vs Closed curvature checks (model 3: Ok=+0.4 -> d_M > chi; model 4: Ok=-0.3 -> d_M < chi)
    CHECK(d1t[(3u * nz + 20u) * 8u + 2u] > d1t[(3u * nz + 20u) * 8u + 1u] * 1.01f);
    CHECK(d1t[(4u * nz + 20u) * 8u + 2u] < d1t[(4u * nz + 20u) * 8u + 1u] * 0.99f);
    // Smooth crossover near flat (models 6 & 7)
    CHECK(rel_l2_diff(d1t + 6u * nz * 8u, d1t + 7u * nz * 8u, nz * 8u) < 1e-5);
}

// ---------------------------------------------------------------------------
// 3. Pillar 2 Physics: Mandel-Agol Exact Circle Overlap, Central, Continuity, 2D Quad
// ---------------------------------------------------------------------------

// Independent 2D disk quadrature for quadratic limb-darkening occultation flux
static double transit_2d_quad_ref(double sep, double rp, double u1, double u2)
{
    const int nr = 800, nt = 800;
    double sum_occ = 0.0, sum_tot = 0.0;
    double dr = 1.0 / (double)nr, dth = CT_TWO_PI / (double)nt;
    for (int ir = 0; ir < nr; ir++) {
        double r = ((double)ir + 0.5) * dr;
        double mu = sqrt(fmax(0.0, 1.0 - r * r));
        double I = 1.0 - u1 * (1.0 - mu) - u2 * (1.0 - mu) * (1.0 - mu);
        double w = r * dr * dth * I;
        sum_tot += (double)nt * w;
        if (sep + rp < r || fabs(sep - r) > rp) {
            if (sep + r <= rp) sum_occ += (double)nt * w;
            continue;
        }
        // Exact angular arc of circle radius r inside planet disk centered at (sep, 0)
        double ct = (r * r + sep * sep - rp * rp) / (2.0 * r * sep);
        if (ct <= -1.0) sum_occ += (double)nt * w;
        else if (ct < 1.0) sum_occ += (2.0 * acos(ct) / dth) * w;
    }
    return 1.0 - sum_occ / sum_tot;
}

static void test_transit_physics(void)
{
    // 1. Uniform disk (u1 = u2 = 0) exact circle-circle overlap across ingress, full, out
    // 2. Central transit (b = 0) quadratic limb-darkening closed form
    // 3. Grazing, z = p, z = 1 - p, z = 1 + p contact continuity, and p > 1
    // 4. Eccentric Keplerian RV + photometric chi^2
    const uint32_t nm = 4u, nt = 64u;
    float models[4u * 12u] = {
        // 0: Uniform disk, circular edge-on, p = 0.15, a/Rs = 6.0
        0.0f, 4.0f, 0.15f, 6.0f, (float)(0.5 * CT_PI), 0.0f, 0.0f,
        0.0f, 0.0f, 50.0f, 10.0f, 1.0f,
        // 1: Quadratic LD (u1=0.45, u2=0.25), circular edge-on, p = 0.15
        0.0f, 4.0f, 0.15f, 6.0f, (float)(0.5 * CT_PI), 0.0f, 0.0f,
        0.45f, 0.25f, 80.0f, -5.0f, 1.0f,
        // 2: Large planet p = 1.25 (covers whole star near center), quadratic LD
        0.0f, 4.0f, 1.25f, 6.0f, (float)(0.5 * CT_PI), 0.0f, 0.0f,
        0.3f, 0.2f, 0.0f, 0.0f, 1.0f,
        // 3: Eccentric orbit e = 0.55, omega = 0.8, inclined b > 0, quadratic LD
        0.0f, 5.0f, 0.2f, 8.0f, 1.50f, 0.55f, 0.8f,
        0.5f, 0.15f, 120.0f, 15.0f, 1.0f,
    };
    float times[64], obs_f[64], obs_s[64];
    for (uint32_t j = 0u; j < nt; j++) {
        // Sweep across transit including t = 0 and secondary eclipse t = P/2
        if (j == 0u) times[j] = 0.0f;
        else if (j == nt - 1u) times[j] = 2.0f; // secondary eclipse (behind star)
        else times[j] = -0.35f + 0.70f * (float)j / (float)(nt - 2u);
        obs_f[j] = 1.0f;
        obs_s[j] = 0.01f;
    }

    float flux[4u * 64u], rv[4u * 64u], chi2[4];
    bm_cosmo_transit_params par = bm_cosmo_transit_params_default(nm, nt);
    CHECK(bm_cpu_cosmo_transit_f32(models, times, obs_f, obs_s, flux, rv, chi2,
                                   &par, NULL) == BM_OK);

    // Check secondary eclipse out-of-transit unity (j = nt - 1, Z <= 0)
    CHECK(fabsf(flux[0u * nt + (nt - 1u)] - 1.0f) < 1e-7f);
    CHECK(fabsf(flux[1u * nt + (nt - 1u)] - 1.0f) < 1e-7f);
    CHECK(fabsf(flux[2u * nt + (nt - 1u)] - 1.0f) < 1e-7f);

    // Check exact uniform-disk circle-circle overlap (model 0)
    double unif_err = 0.0;
    for (uint32_t j = 0u; j < nt - 1u; j++) {
        double ph = (CT_TWO_PI / 4.0) * (double)times[j];
        double sep = 6.0 * fabs(sin(ph));
        double rp = 0.15;
        double f_ex = 1.0;
        if (sep <= 1.0 - rp) f_ex = 1.0 - rp * rp;
        else if (sep < 1.0 + rp) {
            double k0 = acos((rp * rp + sep * sep - 1.0) / (2.0 * rp * sep));
            double k1 = acos((1.0 - rp * rp + sep * sep) / (2.0 * sep));
            double sq = sqrt(fmax(0.0, 4.0 * sep * sep - (1.0 + sep * sep - rp * rp) * (1.0 + sep * sep - rp * rp)));
            f_ex = 1.0 - (rp * rp * k0 + k1 - 0.5 * sq) / CT_PI;
        }
        unif_err = fmax(unif_err, fabs((double)flux[j] - f_ex));
    }
    CHECK(unif_err < 1e-6);

    // Check exact central-transit (t = 0 -> j = 0, b = 0) quadratic closed form (model 1)
    {
        double rp = 0.15, u1 = 0.45, u2 = 0.25;
        double om = 1.0 - u1 / 3.0 - u2 / 6.0;
        double c0 = 1.0 - u1 - u2, c2 = u1 + 2.0 * u2, c4 = -u2;
        double i0 = rp * rp;
        double i1 = (2.0 / 3.0) * (1.0 - pow(1.0 - rp * rp, 1.5));
        double i2 = rp * rp - 0.5 * rp * rp * rp * rp;
        double f_ex = 1.0 - (c0 * i0 + c2 * i1 + c4 * i2) / om;
        CHECK(fabs((double)flux[1u * nt + 0u] - f_ex) < 1e-6);
    }

    // Check 2D disk quadrature parity across interior, z = p, grazing, and p > 1
    double q2d_err = 0.0;
    for (uint32_t j = 0u; j < nt - 1u; j += 3u) {
        double ph = (CT_TWO_PI / 4.0) * (double)times[j];
        double sep = 6.0 * fabs(sin(ph));
        double f1_ref = transit_2d_quad_ref(sep, 0.15, 0.45, 0.25);
        double f2_ref = transit_2d_quad_ref(sep, 1.25, 0.30, 0.20);
        q2d_err = fmax(q2d_err, fabs((double)flux[1u * nt + j] - f1_ref));
        q2d_err = fmax(q2d_err, fabs((double)flux[2u * nt + j] - f2_ref));
    }
    CHECK(q2d_err < 1e-5);

    // Check C^0 continuity across contact points z = p, z = 1 - p, z = 1 + p
    {
        float mc[12] = {0.0f, 100.0f, 0.2f, 100.0f / (float)CT_TWO_PI,
                        (float)(0.5 * CT_PI), 0.0f, 0.0f, 0.4f, 0.3f, 0.0f, 0.0f, 1.0f};
        // For a/Rs = 100/(2pi), P=100, near t=0: z = (a/Rs) * sin(2pi t / P) ~= t!
        double contacts[3] = {0.2, 0.8, 1.2};
        float tc[9], fc[9];
        for (int c = 0; c < 3; c++) {
            double zc = contacts[c];
            double t_exact = (100.0 / CT_TWO_PI) * asin(zc * CT_TWO_PI / 100.0);
            tc[3 * c + 0] = (float)(t_exact - 1e-4);
            tc[3 * c + 1] = (float)t_exact;
            tc[3 * c + 2] = (float)(t_exact + 1e-4);
        }
        bm_cosmo_transit_params pc = bm_cosmo_transit_params_default(1u, 9u);
        CHECK(bm_cpu_cosmo_transit_f32(mc, tc, NULL, NULL, fc, NULL, NULL, &pc, NULL) == BM_OK);
        for (int c = 0; c < 3; c++) {
            CHECK(fabsf(fc[3 * c + 1] - fc[3 * c + 0]) < 5e-4f);
            CHECK(fabsf(fc[3 * c + 2] - fc[3 * c + 1]) < 5e-4f);
        }
    }

    // Check exact chi^2 sum
    double c2_ref = 0.0;
    for (uint32_t j = 0u; j < nt; j++) {
        double r = ((double)flux[1u * nt + j] - (double)obs_f[j]) / (double)obs_s[j];
        c2_ref += r * r;
    }
    CHECK(fabs((double)chi2[1] - c2_ref) / (c2_ref + 1.0) < 1e-5);
}

// ---------------------------------------------------------------------------
// 4. Pillar 3 Physics: 3D PM Zel'dovich Pancake, Mass & Momentum Conservation
// ---------------------------------------------------------------------------

static void test_pm3d_physics(void)
{
    // Exact 1D Zel'dovich pancake in EdS (Om = 1, Ode = 0, H0 = 1)
    // Uniform in y and z (1 particle per cell), 4 particles/cell in x.
    const uint32_t gn = 32u, np_1d = 128u;
    const uint32_t np = np_1d * gn * gn;
    const float L = 32.0f;
    const float a0 = 0.05f, a1 = 0.35f, ac = 1.0f;
    const double kmode = CT_TWO_PI / (double)L;

    float *pm_in = (float *)malloc((size_t)np * 4u * sizeof(float));
    float *v_in = (float *)malloc((size_t)np * 3u * sizeof(float));
    float *pm_out = (float *)malloc((size_t)np * 4u * sizeof(float));
    float *v_out = (float *)malloc((size_t)np * 3u * sizeof(float));
    float *rho = (float *)malloc((size_t)gn * gn * gn * sizeof(float));
    float *phi = (float *)malloc((size_t)gn * gn * gn * sizeof(float));
    double *q_arr = (double *)malloc((size_t)np * sizeof(double));
    CHECK(pm_in && v_in && pm_out && v_out && rho && phi && q_arr);

    uint32_t idx = 0u;
    for (uint32_t iz = 0u; iz < gn; iz++) {
        for (uint32_t iy = 0u; iy < gn; iy++) {
            for (uint32_t ix = 0u; ix < np_1d; ix++) {
                double q = ((double)ix + 0.5) * ((double)L / (double)np_1d);
                double disp = ((double)a0 / (double)ac) * sin(kmode * q) / kmode;
                double x = q + disp;
                double p_mom = pow((double)a0, 1.5) * sin(kmode * q) / (kmode * (double)ac);
                q_arr[idx] = q;
                pm_in[4u * idx + 0u] = (float)x;
                pm_in[4u * idx + 1u] = (float)iy * (L / (float)gn);
                pm_in[4u * idx + 2u] = (float)iz * (L / (float)gn);
                pm_in[4u * idx + 3u] = 2.0f;
                v_in[3u * idx + 0u] = (float)p_mom;
                v_in[3u * idx + 1u] = 0.0f;
                v_in[3u * idx + 2u] = 0.0f;
                idx++;
            }
        }
    }

    bm_cosmo_pm3d_params par = bm_cosmo_pm3d_params_default(gn, np, 16u, L, a0, a1);
    par.omega_m = 1.0f;
    par.omega_de = 0.0f;
    par.h0 = 1.0f;
    bm_cosmo_info info;
    CHECK(bm_cpu_cosmo_pm3d_f32(pm_in, v_in, pm_out, v_out, rho, phi, &par, &info) == BM_OK);

    // 1. Exact Zel'dovich pancake pre-shell-crossing accuracy (< 1e-3 of box L!)
    double zeld_x_err_L = 0.0, zeld_disp_err = 0.0, zeld_p_err = 0.0;
    double max_disp = ((double)a1 / (double)ac) / kmode;
    double max_p = pow((double)a1, 1.5) / (kmode * (double)ac);
    for (uint32_t i = 0u; i < np_1d; i++) {
        double q = q_arr[i];
        double x_ex = q + ((double)a1 / (double)ac) * sin(kmode * q) / kmode;
        double p_ex = pow((double)a1, 1.5) * sin(kmode * q) / (kmode * (double)ac);
        double dx = fabs((double)pm_out[4u * i] - x_ex);
        zeld_x_err_L = fmax(zeld_x_err_L, dx / (double)L);
        zeld_disp_err = fmax(zeld_disp_err, dx / max_disp);
        zeld_p_err = fmax(zeld_p_err, fabs((double)v_out[3u * i] - p_ex) / max_p);
    }
    CHECK(zeld_x_err_L < 5e-4);
    CHECK(zeld_disp_err < 1e-2);
    CHECK(zeld_p_err < 2e-2);

    // 2. Exact mass conservation & <delta> = 0
    double cell_vol = pow((double)L / (double)gn, 3.0);
    double sum_mass = 0.0, m_tot = (double)np * 2.0;
    for (size_t c = 0u; c < (size_t)gn * gn * gn; c++) sum_mass += (double)rho[c] * cell_vol;
    CHECK(fabs(sum_mass - m_tot) / m_tot < 1e-6);

    // 3. Zero net self-force momentum conservation on random asymmetric particle cluster
    float pm_r[64u * 4u], v_r[64u * 3u], pm_ro[64u * 4u], v_ro[64u * 3u];
    float pm_rs[64u * 4u], pm_rso[64u * 4u], v_rso[64u * 3u];
    uint64_t seed = 19401ull;
    for (uint32_t i = 0u; i < 64u; i++) {
        seed = seed * 6364136223846793005ull + 1442695040888963407ull;
        float x = (float)((seed >> 33) & 0xFFFFu) / 65536.0f * L;
        seed = seed * 6364136223846793005ull + 1442695040888963407ull;
        float y = (float)((seed >> 33) & 0xFFFFu) / 65536.0f * L;
        seed = seed * 6364136223846793005ull + 1442695040888963407ull;
        float z = (float)((seed >> 33) & 0xFFFFu) / 65536.0f * L;
        pm_r[4u * i + 0u] = x; pm_r[4u * i + 1u] = y;
        pm_r[4u * i + 2u] = z; pm_r[4u * i + 3u] = 0.5f + 0.05f * (float)(i % 13u);
        v_r[3u * i + 0u] = 0.0f; v_r[3u * i + 1u] = 0.0f; v_r[3u * i + 2u] = 0.0f;
        // Shifted by exact integer grid cells (+5 dx, +7 dx, +3 dx) where dx = L / 16 = 2.0
        pm_rs[4u * i + 0u] = fmodf(x + 10.0f, L);
        pm_rs[4u * i + 1u] = fmodf(y + 14.0f, L);
        pm_rs[4u * i + 2u] = fmodf(z + 6.0f, L);
        pm_rs[4u * i + 3u] = pm_r[4u * i + 3u];
    }
    bm_cosmo_pm3d_params pr = bm_cosmo_pm3d_params_default(16u, 64u, 4u, L, 0.2f, 0.3f);
    CHECK(bm_cpu_cosmo_pm3d_f32(pm_r, v_r, pm_ro, v_ro, NULL, NULL, &pr, NULL) == BM_OK);
    CHECK(bm_cpu_cosmo_pm3d_f32(pm_rs, v_r, pm_rso, v_rso, NULL, NULL, &pr, NULL) == BM_OK);
    double px_sum = 0.0, py_sum = 0.0, pz_sum = 0.0, p_abs = 0.0;
    for (uint32_t i = 0u; i < 64u; i++) {
        double m = (double)pm_r[4u * i + 3u];
        double vx = (double)v_ro[3u * i + 0u], vy = (double)v_ro[3u * i + 1u],
               vz = (double)v_ro[3u * i + 2u];
        px_sum += m * vx; py_sum += m * vy; pz_sum += m * vz;
        p_abs += m * sqrt(vx * vx + vy * vy + vz * vz);
    }
    double p_net = sqrt(px_sum * px_sum + py_sum * py_sum + pz_sum * pz_sum);
    CHECK(p_abs > 1e-8 && (p_net / p_abs) < 1e-5);
    // Periodic translation invariance
    CHECK(max_abs_diff(v_ro, v_rso, 64u * 3u) < 1e-5);

    free(pm_in); free(v_in); free(pm_out); free(v_out);
    free(rho); free(phi); free(q_arr);
}

// ---------------------------------------------------------------------------
// 5. Pillar 4 Physics: Gravitational Lensing Critical Curves, Paczynski, Poisson
// ---------------------------------------------------------------------------

static void test_lensing_physics(void)
{
    // 1. Exact Einstein-ring critical curve det A(theta_E) = 0 for POINT & SIS
    {
        float lens_pt[8] = {0.0f, 0.0f, 0.0f, 1.5f, 0.0f, 0.0f, 0.0f, 0.0f};
        float lens_sis[8] = {1.0f, 0.0f, 0.0f, 1.5f, 1.0f, 0.3f, 0.0f, 0.0f};
        float th[16];
        for (int i = 0; i < 8; i++) {
            double ang = CT_TWO_PI * (double)i / 8.0;
            th[2 * i + 0] = (float)(1.5 * cos(ang));
            th[2 * i + 1] = (float)(1.5 * sin(ang));
        }
        float a_pt[16], l_pt[32], d_pt[8];
        float a_sis[16], l_sis[32], d_sis[8];
        bm_cosmo_lensing_params par = bm_cosmo_lensing_params_default(8u, 1u);
        par.eps_reg = 0.0f;
        CHECK(bm_cpu_cosmo_lensing_f32(th, lens_pt, a_pt, l_pt, d_pt, &par, NULL) == BM_OK);
        CHECK(bm_cpu_cosmo_lensing_f32(th, lens_sis, a_sis, l_sis, d_sis, &par, NULL) == BM_OK);
        for (int i = 0; i < 8; i++) {
            CHECK(fabsf(d_pt[i]) < 1e-6f);
            CHECK(fabsf(d_sis[i]) < 1e-6f);
        }
    }

    // 2. Exact Paczynski Point-Mass Microlensing Total & Signed Magnification
    {
        float lens_pt[8] = {0.0f, 0.0f, 0.0f, 2.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        const double us[4] = {0.25, 0.6, 1.2, 2.5};
        float th[16], al[16], lo[32], da[8];
        for (int i = 0; i < 4; i++) {
            double u = us[i];
            double rp = 0.5 * (sqrt(u * u + 4.0) + u) * 2.0;
            double rm = 0.5 * (sqrt(u * u + 4.0) - u) * 2.0;
            th[4 * i + 0] = (float)rp; th[4 * i + 1] = 0.0f;
            th[4 * i + 2] = (float)(-rm); th[4 * i + 3] = 0.0f;
        }
        bm_cosmo_lensing_params par = bm_cosmo_lensing_params_default(8u, 1u);
        par.eps_reg = 0.0f;
        CHECK(bm_cpu_cosmo_lensing_f32(th, lens_pt, al, lo, da, &par, NULL) == BM_OK);
        for (int i = 0; i < 4; i++) {
            double u = us[i];
            double mup = (double)lo[(2 * i) * 4 + 3];
            double mum = (double)lo[(2 * i + 1) * 4 + 3];
            double pac_tot = (u * u + 2.0) / (u * sqrt(u * u + 4.0));
            CHECK(mup > 0.0 && mum < 0.0);
            CHECK(fabs((mup + fabs(mum)) - pac_tot) / pac_tot < 1e-6);
            CHECK(fabs((mup + mum) - 1.0) < 1e-6);
        }
    }

    // 3. Exact Poisson Convergence Identity div(alpha) = 2*kappa via central FD
    //    across mixed POINT + cored SIE + NFW (including near x = 1)
    {
        float lenses[3u * 8u] = {
            0.0f, -0.5f, 0.2f, 0.8f, 0.1f, 0.0f, 0.0f, 0.0f,     // softened POINT
            1.0f,  0.3f, -0.4f, 1.2f, 0.65f, 0.55f, 0.15f, 0.0f, // rotated cored SIE
            2.0f,  0.0f,  0.1f, 0.45f, 1.0f, 0.0f, 0.0f, 0.0f,   // NFW
        };
        const double pts[4][2] = {{0.8, 0.7}, {-1.1, 0.6}, {1.0, 0.1}, {0.2, -1.3}};
        const double h = 1e-3;
        float th[20u * 2u], al[20u * 2u], lo[20u * 4u];
        for (int i = 0; i < 4; i++) {
            double x = pts[i][0], y = pts[i][1];
            th[(5 * i + 0) * 2 + 0] = (float)x;       th[(5 * i + 0) * 2 + 1] = (float)y;
            th[(5 * i + 1) * 2 + 0] = (float)(x + h); th[(5 * i + 1) * 2 + 1] = (float)y;
            th[(5 * i + 2) * 2 + 0] = (float)(x - h); th[(5 * i + 2) * 2 + 1] = (float)y;
            th[(5 * i + 3) * 2 + 0] = (float)x;       th[(5 * i + 3) * 2 + 1] = (float)(y + h);
            th[(5 * i + 4) * 2 + 0] = (float)x;       th[(5 * i + 4) * 2 + 1] = (float)(y - h);
        }
        bm_cosmo_lensing_params par = bm_cosmo_lensing_params_default(20u, 3u);
        par.gamma_ext1 = 0.04f; par.gamma_ext2 = -0.02f; par.kappa_ext = 0.03f;
        CHECK(bm_cpu_cosmo_lensing_f32(th, lenses, al, lo, NULL, &par, NULL) == BM_OK);
        for (int i = 0; i < 4; i++) {
            double d1a1 = ((double)al[(5 * i + 1) * 2 + 0] - (double)al[(5 * i + 2) * 2 + 0]) / (2.0 * h);
            double d2a2 = ((double)al[(5 * i + 3) * 2 + 1] - (double)al[(5 * i + 4) * 2 + 1]) / (2.0 * h);
            double div_a = d1a1 + d2a2;
            double two_k = 2.0 * (double)lo[(5 * i + 0) * 4 + 0];
            CHECK(fabs(div_a - two_k) < 1e-3);
        }
    }

    // 4. SIE(q -> 1) == SIS axisymmetric reduction
    {
        float l_q99999[8] = {1.0f, 0.1f, -0.2f, 1.3f, 0.99999f, 0.7f, 0.0f, 0.0f};
        float l_q1[8]     = {1.0f, 0.1f, -0.2f, 1.3f, 1.0f,     0.7f, 0.0f, 0.0f};
        float th[8] = {0.8f, 0.5f, -0.9f, 1.1f, 0.4f, -0.7f, 1.7f, -0.3f};
        float a1[8], o1[16], a2[8], o2[16];
        bm_cosmo_lensing_params par = bm_cosmo_lensing_params_default(4u, 1u);
        CHECK(bm_cpu_cosmo_lensing_f32(th, l_q99999, a1, o1, NULL, &par, NULL) == BM_OK);
        CHECK(bm_cpu_cosmo_lensing_f32(th, l_q1, a2, o2, NULL, &par, NULL) == BM_OK);
        CHECK(max_abs_diff(a1, a2, 8u) < 1e-4);
        CHECK(max_abs_diff(o1, o2, 16u) < 1e-4);
    }
}

// ---------------------------------------------------------------------------
// 6. Pillar 5 Physics: Eisenstein-Hu T(k->0)=1, sigma8, Bessel, Cauchy-Schwarz
// ---------------------------------------------------------------------------

static void test_pk_cl_physics(void)
{
    const uint32_t nm = 2u, nk = 512u, nell = 32u, nbins = 3u, nz = 32u, nr = 32u;
    const uint32_t npairs = (nbins * (nbins + 1u)) / 2u;
    float models[2u * 8u] = {
        // 0: Planck 2018 LCDM
        0.315f, 0.0493f, 0.674f, 0.965f, 0.811f, 2.7255f, 0.0f, 0.685f,
        // 1: High-baryon BAO showcase at z = 0.5
        0.30f, 0.06f, 0.70f, 0.96f, 0.85f, 2.7255f, 0.5f, 0.70f,
    };
    float kgrid[512], ell[32], zchi[32], wkern[3u * 32u], rgrid[32];
    for (uint32_t j = 0u; j < nk; j++) {
        double lk = log(1e-5) + (log(50.0) - log(1e-5)) * (double)j / (double)(nk - 1u);
        kgrid[j] = (float)exp(lk);
    }
    for (uint32_t l = 0u; l < nell; l++) ell[l] = 20.0f * powf(1.15f, (float)l);
    for (uint32_t a = 0u; a < nz; a++) {
        float zv = 0.1f + 1.5f * (float)a / (float)(nz - 1u);
        zchi[a] = zv;
        for (uint32_t b = 0u; b < nbins; b++) {
            float zc = 0.4f + 0.35f * (float)b;
            float d = (zv - zc) / 0.25f;
            // Include signed / varying kernel shapes to test Cauchy-Schwarz non-trivially
            wkern[b * nz + a] = expf(-0.5f * d * d) * (b == 2u ? (zv - 0.8f) : 1.0f);
        }
    }
    for (uint32_t r = 0u; r < nr; r++) rgrid[r] = 5.0f + 5.0f * (float)r;

    float *pk = (float *)malloc(nm * nk * sizeof(float));
    float *tk = (float *)malloc(nm * nk * sizeof(float));
    float *cl = (float *)malloc(nm * npairs * nell * sizeof(float));
    float *xi = (float *)malloc(nm * 2u * nr * sizeof(float));
    bm_cosmo_pk_cl_params par = bm_cosmo_pk_cl_params_default(nm, nk, nell, nbins, nz, nr);
    par.damping_alpha = 0.5f;
    CHECK(bm_cpu_cosmo_pk_cl_f32(models, kgrid, ell, zchi, wkern, rgrid,
                                 pk, tk, cl, xi, &par, NULL) == BM_OK);

    // 1. Exact Eisenstein-Hu Large-Scale Limit T(k -> 0) = 1.000000
    CHECK(fabsf(tk[0] - 1.0f) < 1e-5f);
    CHECK(fabsf(tk[nk] - 1.0f) < 1e-5f);

    // 2. Exact sigma_8 top-hat variance normalization identity (< 1e-4)
    double var8 = 0.0;
    for (uint32_t j = 0u; j < nk; j++) {
        double k = (double)kgrid[j];
        double wlnk;
        if (j == 0u) wlnk = 0.5 * (log((double)kgrid[1]) - log((double)kgrid[0]));
        else if (j + 1u == nk) wlnk = 0.5 * (log((double)kgrid[nk - 1u]) - log((double)kgrid[nk - 2u]));
        else wlnk = 0.5 * (log((double)kgrid[j + 1u]) - log((double)kgrid[j - 1u]));
        double x = k * 8.0;
        double wth = (x < 0.1) ? (1.0 - x * x * 0.1) : (3.0 * (sin(x) - x * cos(x)) / (x * x * x));
        var8 += (k * k * k * wlnk * wth * wth * (double)pk[j]) / (2.0 * CT_PI * CT_PI);
    }
    CHECK(fabs(sqrt(var8) - 0.811) / 0.811 < 1e-4);

    // 3. Exact Positive-Definite Cross-Spectrum Cauchy-Schwarz Bound |C_ell^{ij}|^2 <= C_ell^{ii} C_ell^{jj}
    // Pair ordering for nbins=3: (0,0)=0, (0,1)=1, (0,2)=2, (1,1)=3, (1,2)=4, (2,2)=5
    for (uint32_t m = 0u; m < nm; m++) {
        const float *cm = cl + (size_t)m * npairs * nell;
        for (uint32_t l = 0u; l < nell; l++) {
            double c00 = cm[0u * nell + l], c01 = cm[1u * nell + l], c02 = cm[2u * nell + l];
            double c11 = cm[3u * nell + l], c12 = cm[4u * nell + l], c22 = cm[5u * nell + l];
            CHECK(c00 >= 0.0 && c11 >= 0.0 && c22 >= 0.0);
            CHECK(c01 * c01 <= c00 * c11 * (1.0 + 1e-5) + 1e-30);
            CHECK(c02 * c02 <= c00 * c22 * (1.0 + 1e-5) + 1e-30);
            CHECK(c12 * c12 <= c11 * c22 * (1.0 + 1e-5) + 1e-30);
        }
    }

    // 4. Exact Analytical Power-Law Spherical-Bessel Transform:
    //    (1 / (2 pi^2)) \int_0^\infty k^2 * A * e^{-alpha k} j_0(k r) dk = (A / (2 pi^2)) * 2 alpha / (alpha^2 + r^2)^2
    //    Verify using a near-flat k^0 spectrum (ns = 0, very large k_eq so T(k) == 1.00000 across support)
    {
        float m_flat[8] = {1000.0f, 1e-4f, 10.0f, 0.0f, 1.0f, 0.5f, 0.0f, 0.0f};
        float kf[512], rf[8] = {0.5f, 1.0f, 2.0f, 3.0f, 5.0f, 8.0f, 12.0f, 20.0f};
        for (uint32_t j = 0u; j < 512u; j++) {
            kf[j] = (float)exp(log(1e-4) + (log(40.0) - log(1e-4)) * (double)j / 511.0);
        }
        float pkf[512], tkf[512], xif[16];
        bm_cosmo_pk_cl_params pf = bm_cosmo_pk_cl_params_default(1u, 512u, 0u, 0u, 0u, 8u);
        pf.damping_alpha = 2.0f;
        CHECK(bm_cpu_cosmo_pk_cl_f32(m_flat, kf, NULL, NULL, NULL, rf,
                                     pkf, tkf, NULL, xif, &pf, NULL) == BM_OK);
        double A0 = (double)pkf[0]; // constant amplitude since T(k) == 1 and ns == 0
        CHECK(fabsf(tkf[0] - 1.0f) < 1e-6f && fabsf(tkf[384] - 1.0f) < 1e-4f);
        double bes_err = 0.0;
        for (int i = 0; i < 8; i++) {
            double r = (double)rf[i], al = 2.0;
            double ex = (A0 / (2.0 * CT_PI * CT_PI)) * (2.0 * al) / ((al * al + r * r) * (al * al + r * r));
            bes_err = fmax(bes_err, fabs((double)xif[i] - ex) / ex);
        }
        CHECK(bes_err < 1e-4);
    }

    free(pk); free(tk); free(cl); free(xi);
}

// ---------------------------------------------------------------------------
// 7. Pillar 6 Physics: All 3 Exact Polytrope Forms, Chandrasekhar & Milne-Eddington
// ---------------------------------------------------------------------------

static void test_stellar_physics(void)
{
    const uint32_t nm = 6u, nsteps = 512u, nmu = 10u;
    float models[6u * 8u] = {
        // 0: Polytrope n = 0 (exact theta = 1 - xi^2/6, xi1 = sqrt(6))
        0.0f, 0.0f, 1.0f, 1.0f, 4.0f,  1.0f, 0.0f, 1.5f,
        // 1: Polytrope n = 1 (exact theta = sin(xi)/xi, xi1 = pi, rhoc/rhobar = pi^2/3)
        0.0f, 1.0f, 1.0f, 1.0f, 5.0f,  1.0f, 0.0f, 1.5f,
        // 2: Polytrope n = 5 (exact theta = (1 + xi^2/3)^(-1/2), unbounded)
        0.0f, 5.0f, 1.0f, 1.0f, 10.0f, 1.0f, 0.0f, 1.5f,
        // 3: Polytrope n = 3 (Eddington standard model, xi1 = 6.89685, w3 = 2.01824, e = 3/2)
        0.0f, 3.0f, 1.0f, 1.0f, 10.0f, 2.0f, 0.5f, 1.5f,
        // 4: Chandrasekhar WD y0 = 100 (ultra-relativistic), mu_e = 2.0
        1.0f, 3.0f, 100.0f, 2.0f, 10.0f, 1.0f, 0.0f, 1.5f,
        // 5: Chandrasekhar WD y0 = 100, mu_e = 1.0 (exact M_Ch prop mu_e^-2 -> 4x model 4!)
        1.0f, 3.0f, 100.0f, 1.0f, 10.0f, 1.0f, 0.0f, 1.5f,
    };
    float mu_g[10];
    for (uint32_t j = 0u; j < nmu; j++) mu_g[j] = 0.1f * (float)(j + 1u);

    float sout[6u * 8u], prof[6u * 513u], inten[6u * 10u];
    bm_cosmo_stellar_params par = bm_cosmo_stellar_params_default(nm, nsteps, nmu);
    CHECK(bm_cpu_cosmo_stellar_f32(models, mu_g, sout, prof, inten, &par, NULL) == BM_OK);

    // 1. Exact n = 0 analytical solution
    CHECK(fabs((double)sout[0 * 8 + 0] - sqrt(6.0)) < 1e-6);
    CHECK(fabs((double)sout[0 * 8 + 4] - 1.0) < 1e-5);
    CHECK(fabs((double)sout[0 * 8 + 5] - 0.6) < 1e-4);
    double n0_err = 0.0;
    for (uint32_t k = 0u; k <= nsteps; k++) {
        double xi = 4.0 * (double)k / (double)nsteps;
        double ex = (xi < sqrt(6.0)) ? (1.0 - xi * xi / 6.0) : 0.0;
        n0_err = fmax(n0_err, fabs((double)prof[0 * 513u + k] - ex));
    }
    CHECK(n0_err < 1e-6);

    // 2. Exact n = 1 analytical solution
    CHECK(fabs((double)sout[1 * 8 + 0] - CT_PI) < 1e-6);
    CHECK(fabs((double)sout[1 * 8 + 3] - CT_PI) < 1e-5);
    CHECK(fabs((double)sout[1 * 8 + 4] - (CT_PI * CT_PI / 3.0)) < 1e-5);
    CHECK(fabs((double)sout[1 * 8 + 5] - 0.75) < 1e-4);
    double n1_err = 0.0;
    for (uint32_t k = 1u; k <= nsteps; k++) {
        double xi = 5.0 * (double)k / (double)nsteps;
        double ex = (xi < CT_PI) ? (sin(xi) / xi) : 0.0;
        n1_err = fmax(n1_err, fabs((double)prof[1 * 513u + k] - ex));
    }
    CHECK(n1_err < 1e-6);

    // 3. Exact n = 5 analytical solution
    double n5_err = 0.0;
    for (uint32_t k = 0u; k <= nsteps; k++) {
        double xi = 10.0 * (double)k / (double)nsteps;
        double ex = 1.0 / sqrt(1.0 + xi * xi / 3.0);
        n5_err = fmax(n5_err, fabs((double)prof[2 * 513u + k] - ex));
    }
    CHECK(n5_err < 1e-6);

    // 4. Eddington n = 3 standard model & Betti-Ritter binding energy 3/(5-3) = 1.5
    CHECK(fabs((double)sout[3 * 8 + 0] - 6.8968486) < 1e-4);
    CHECK(fabs((double)sout[3 * 8 + 3] - 2.01823595) < 1e-4);
    CHECK(fabs((double)sout[3 * 8 + 5] - 1.5) < 5e-4);
    CHECK(sout[3 * 8 + 7] < 1e-4f); // hydrostatic equilibrium residual

    // 5. Exact Chandrasekhar M_Ch prop mu_e^-2 scaling & ~1.45 M_sun limit
    CHECK(fabs((double)sout[5 * 8 + 6] - 4.0 * (double)sout[4 * 8 + 6]) < 1e-5);
    CHECK(sout[4 * 8 + 6] > 1.44f && sout[4 * 8 + 6] < 1.47f);

    // 6. Exact Gray Eddington-Barbier / Milne-Eddington limb-darkening law:
    //    I(mu) / I(1) = 2/5 + 3/5 mu to < 1e-5
    double ld_err = 0.0;
    double I1 = (double)inten[0 * nmu + (nmu - 1u)];
    for (uint32_t j = 0u; j < nmu; j++) {
        double ratio = (double)inten[0 * nmu + j] / I1;
        double ex = 0.4 + 0.6 * (double)mu_g[j];
        ld_err = fmax(ld_err, fabs(ratio - ex));
    }
    CHECK(ld_err < 1e-6);
    // Feautrier scattering atmosphere (model 3, albedo = 0.5) is finite & positive & monotone in mu
    for (uint32_t j = 0u; j < nmu; j++) {
        CHECK(isfinite(inten[3 * nmu + j]) && inten[3 * nmu + j] > 0.0f);
        if (j > 0u) CHECK(inten[3 * nmu + j] > inten[3 * nmu + j - 1u]);
    }

    // 7. Stellar audit hardening: extreme optical depth dt = h / mu > 700 (no Inf*0 NaN)
    {
        float m_ex[8] = {0.0f, 1.0f, 1.0f, 1.0f, 4.0f, 2.0f, 0.5f, 1.5f};
        float mu_ex[2] = {1e-20f, 1.0f};
        float so[8], io[2];
        bm_cosmo_stellar_params pe = bm_cosmo_stellar_params_default(1u, 32u, 2u);
        pe.tau_max = 1e25f;
        CHECK(bm_cpu_cosmo_stellar_f32(m_ex, mu_ex, so, NULL, io, &pe, NULL) == BM_OK);
        CHECK(isfinite(io[0]) && io[0] > 0.0f && isfinite(io[1]) && io[1] > 0.0f);
    }

    // 8. Transit circular NEON RV overflow -> BM_ERR_NONFINITE
    {
        float mt[12] = {0.0f, 4.0f, 0.1f, 8.0f, (float)(0.5 * CT_PI), 0.0f,
                        0.0f, 0.2f, 0.1f, 3e38f, 3e38f, 1.0f};
        float tm[8] = {-1.0f, -0.9f, -0.8f, -0.7f, -0.6f, -0.5f, -0.4f, -0.3f};
        float fo[8], ro[8];
        bm_cosmo_transit_params pt = bm_cosmo_transit_params_default(1u, 8u);
        CHECK(bm_cpu_cosmo_transit_f32(mt, tm, NULL, NULL, fo, ro, NULL, &pt, NULL) == BM_ERR_NONFINITE);
    }

    // 9. PK_CL Limber cl_out overflow -> BM_ERR_NONFINITE
    {
        float mp[8] = {0.315f, 0.0493f, 0.674f, 0.965f, 0.811f, 2.7255f, 0.0f, 0.685f};
        float kg[16], el[4] = {20.0f, 50.0f, 100.0f, 200.0f};
        float zc[4] = {0.2f, 0.4f, 0.6f, 0.8f};
        float wk[4] = {1e25f, 1e25f, 1e25f, 1e25f};
        for (uint32_t j = 0u; j < 16u; j++) kg[j] = 1e-3f * powf(10.0f, 3.0f * (float)j / 15.0f);
        float pko[16], clo[4];
        bm_cosmo_pk_cl_params pp = bm_cosmo_pk_cl_params_default(1u, 16u, 4u, 1u, 4u, 0u);
        CHECK(bm_cpu_cosmo_pk_cl_f32(mp, kg, el, zc, wk, NULL, pko, NULL, clo, NULL, &pp, NULL) == BM_ERR_NONFINITE);
    }

    // 10. PM3D phi_out overflow -> BM_ERR_NONFINITE
    {
        float pm_i[8 * 4], v_i[8 * 3], pm_o[8 * 4], v_o[8 * 3], phi_o[512];
        for (uint32_t i = 0u; i < 8u; i++) {
            pm_i[4u * i + 0u] = (float)i + 0.5f;
            pm_i[4u * i + 1u] = 1.5f;
            pm_i[4u * i + 2u] = 2.5f;
            pm_i[4u * i + 3u] = 1.0f;
            v_i[3u * i + 0u] = v_i[3u * i + 1u] = v_i[3u * i + 2u] = 0.0f;
        }
        bm_cosmo_pm3d_params pp = bm_cosmo_pm3d_params_default(8u, 8u, 1u, 8.0f, 1e-4f, 2e-4f);
        pp.omega_m = 1e7f; pp.omega_de = 0.0f; pp.h0 = 1e15f;
        CHECK(bm_cpu_cosmo_pm3d_f32(pm_i, v_i, pm_o, v_o, NULL, phi_o, &pp, NULL) == BM_ERR_NONFINITE);
    }
}

// ---------------------------------------------------------------------------
// 8. 4-Thread CPU Concurrency / TSan Stress
// ---------------------------------------------------------------------------

typedef struct cpu_tsan_arg {
    int tid;
    int fails;
} cpu_tsan_arg;

static void *cpu_tsan_worker(void *raw)
{
    cpu_tsan_arg *a = (cpu_tsan_arg *)raw;
    float mod[4 * 6] = {
        0.3f, 0.7f, 0.0f, -1.0f, 0.0f, 0.7f,
        1.0f, 0.0f, 0.0f, -1.0f, 0.0f, 0.7f,
        0.25f, 0.75f, 0.0f, -0.9f, 0.1f, 0.68f,
        0.4f, 0.6f, 0.0f, -1.1f, -0.2f, 0.72f,
    };
    float zg[8] = {0.0f, 0.2f, 0.4f, 0.6f, 0.8f, 1.0f, 1.5f, 2.0f};
    float dout[4 * 8 * 8];
    bm_cosmo_flrw_params pf = bm_cosmo_flrw_params_default(4u, 8u);
    pf.threads = 2u;
    for (int it = 0; it < 12; it++) {
        if (bm_cpu_cosmo_flrw_f32(mod, zg, dout, NULL, &pf, NULL) != BM_OK) {
            a->fails++;
        }
    }
    return NULL;
}

static void test_cpu_tsan(void)
{
    pthread_t th[4];
    cpu_tsan_arg args[4];
    for (int i = 0; i < 4; i++) {
        args[i].tid = i; args[i].fails = 0;
        CHECK(pthread_create(&th[i], NULL, cpu_tsan_worker, &args[i]) == 0);
    }
    for (int i = 0; i < 4; i++) {
        pthread_join(th[i], NULL);
        CHECK(args[i].fails == 0);
    }
}

// ---------------------------------------------------------------------------
// 9. Hardware GPU, HETERO, Private Buffer, Single-CB Compose & TSan Tests
// ---------------------------------------------------------------------------

static id<MTLBuffer> make_shared_buf(id<MTLDevice> dev, size_t bytes,
                                     size_t pre_guard, size_t post_guard)
{
    size_t total = pre_guard + bytes + post_guard;
    if (total < 64u) total = 64u;
    id<MTLBuffer> b =
        [dev newBufferWithLength:total options:MTLResourceStorageModeShared];
    if (b != nil) memset(b.contents, 0xA5, total);
    return b;
}

static int check_guard_canaries(id<MTLBuffer> b, size_t pre_guard, size_t bytes,
                                size_t post_guard)
{
    const uint8_t *raw = (const uint8_t *)b.contents;
    for (size_t i = 0u; i < pre_guard; i++) {
        if (raw[i] != 0xA5u) return 0;
    }
    for (size_t i = 0u; i < post_guard; i++) {
        if (raw[pre_guard + bytes + i] != 0xA5u) return 0;
    }
    return 1;
}

static id<MTLBuffer> copy_to_private(id<MTLDevice> dev, id<MTLCommandQueue> q,
                                     const void *src, size_t bytes)
{
    id<MTLBuffer> stg =
        [dev newBufferWithBytes:src
                         length:bytes
                        options:MTLResourceStorageModeShared];
    id<MTLBuffer> prv =
        [dev newBufferWithLength:bytes options:MTLResourceStorageModePrivate];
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

static double max_rel_err_f32(const float *a, const float *b, size_t n,
                              double floor_val)
{
    double me = 0.0;
    for (size_t i = 0u; i < n; i++) {
        double d = fabs((double)a[i] - (double)b[i]);
        double den = fmax(fmax(fabs((double)a[i]), fabs((double)b[i])), floor_val);
        double r = d / den;
        if (r > me) me = r;
    }
    return me;
}

static void fill_flrw_batch(float *mod, uint32_t nm, float *zg, uint32_t nz)
{
    for (uint32_t m = 0u; m < nm; m++) {
        float t = (float)(m % 16u) / 15.0f;
        mod[m * 6u + 0u] = 0.22f + 0.16f * t;       // omega_m
        mod[m * 6u + 1u] = 0.62f + 0.14f * (1.0f - t); // omega_de (includes open/flat/closed)
        mod[m * 6u + 2u] = (m % 3u == 0u) ? 9.0e-5f : 0.0f;
        mod[m * 6u + 3u] = -1.15f + 0.30f * t;      // w0
        mod[m * 6u + 4u] = -0.25f + 0.50f * t;      // wa
        mod[m * 6u + 5u] = 0.65f + 0.09f * t;       // h
    }
    for (uint32_t j = 0u; j < nz; j++) {
        zg[j] = 2.5f * (float)j / (float)(nz > 1u ? nz - 1u : 1u);
    }
}

static void fill_transit_batch(float *mod, uint32_t nm, float *times,
                               float *obs_f, float *obs_s, uint32_t nt)
{
    for (uint32_t m = 0u; m < nm; m++) {
        float t = (float)(m % 16u) / 15.0f;
        mod[m * 12u + 0u] = 0.0f;
        mod[m * 12u + 1u] = 3.0f + 4.0f * t;
        mod[m * 12u + 2u] = 0.05f + 0.15f * t;
        mod[m * 12u + 3u] = 6.0f + 6.0f * t;
        mod[m * 12u + 4u] = (float)(CT_PI * 0.5) - 0.03f * t;
        mod[m * 12u + 5u] = 0.35f * t;
        mod[m * 12u + 6u] = 0.4f + 1.2f * t;
        mod[m * 12u + 7u] = 0.25f + 0.25f * t;
        mod[m * 12u + 8u] = 0.10f + 0.15f * t;
        mod[m * 12u + 9u] = 40.0f + 30.0f * t;
        mod[m * 12u + 10u] = -10.0f + 20.0f * t;
        mod[m * 12u + 11u] = 1.0f + 0.05f * t;
    }
    for (uint32_t j = 0u; j < nt; j++) {
        times[j] = -0.35f + 0.70f * (float)j / (float)(nt > 1u ? nt - 1u : 1u);
        obs_f[j] = 0.995f;
        obs_s[j] = 0.002f;
    }
}

static void fill_pm3d_batch(float *pm, float *vel, uint32_t np, float box_size)
{
    uint64_t rng = 0x9E3779B97F4A7C15ull;
    for (uint32_t i = 0u; i < np; i++) {
        for (int c = 0; c < 3; c++) {
            rng ^= rng >> 12; rng ^= rng << 25; rng ^= rng >> 27;
            float u = (float)((rng * 0x2545F4914F6CDD1Dull) >> 40) / 16777216.0f;
            pm[4u * i + (uint32_t)c] = u * box_size;
        }
        pm[4u * i + 3u] = 1.0f + 0.1f * (float)(i & 7u);
        vel[3u * i + 0u] = 0.05f * sinf((float)i * 0.13f);
        vel[3u * i + 1u] = -0.04f * cosf((float)i * 0.17f);
        vel[3u * i + 2u] = 0.03f * sinf((float)i * 0.23f);
    }
}

static void fill_lensing_batch(float *theta, uint32_t np, float *lenses,
                               uint32_t nl)
{
    for (uint32_t i = 0u; i < np; i++) {
        float a = 2.0f * (float)CT_PI * (float)i / (float)np;
        float r = 0.25f + 2.5f * (float)(i % 64u) / 63.0f;
        theta[2u * i + 0u] = r * cosf(a);
        theta[2u * i + 1u] = r * sinf(a);
    }
    for (uint32_t l = 0u; l < nl; l++) {
        float *L = lenses + l * 8u;
        uint32_t tp = l % 3u;
        L[0] = (float)tp;
        L[1] = -0.6f + 0.2f * (float)(l % 7u);
        L[2] = 0.5f - 0.15f * (float)(l % 5u);
        L[3] = (tp == 2u) ? 0.25f : (0.5f + 0.1f * (float)(l % 4u));
        L[4] = (tp == 0u) ? 0.05f : ((tp == 1u) ? (0.65f + 0.08f * (float)(l % 4u)) : 0.8f);
        L[5] = 0.3f * (float)l;
        L[6] = (tp == 1u) ? 0.04f : 0.0f;
        L[7] = 0.0f;
    }
}

static void fill_pk_cl_batch(float *mod, uint32_t nm, float *kg, uint32_t nk,
                             float *ellg, uint32_t nell, float *zc, uint32_t nzl,
                             float *wk, uint32_t nb, float *rg, uint32_t nr)
{
    for (uint32_t m = 0u; m < nm; m++) {
        float t = (float)(m % 16u) / 15.0f;
        mod[m * 8u + 0u] = 0.26f + 0.08f * t;
        mod[m * 8u + 1u] = 0.042f + 0.012f * t;
        mod[m * 8u + 2u] = 0.65f + 0.08f * t;
        mod[m * 8u + 3u] = 0.94f + 0.05f * t;
        mod[m * 8u + 4u] = 0.78f + 0.08f * t;
        mod[m * 8u + 5u] = 2.7255f;
        mod[m * 8u + 6u] = 0.5f * t;
        mod[m * 8u + 7u] = 0.74f - 0.08f * t;
    }
    for (uint32_t j = 0u; j < nk; j++) {
        double lg = -3.0 + 4.0 * (double)j / (double)(nk - 1u);
        kg[j] = (float)pow(10.0, lg);
    }
    for (uint32_t l = 0u; l < nell; l++) {
        ellg[l] = 20.0f * powf(50.0f, (float)l / (float)(nell > 1u ? nell - 1u : 1u));
    }
    for (uint32_t a = 0u; a < nzl; a++) {
        zc[a] = 0.1f + 1.4f * (float)a / (float)(nzl > 1u ? nzl - 1u : 1u);
    }
    for (uint32_t b = 0u; b < nb; b++) {
        float center = 0.35f + 0.35f * (float)b;
        for (uint32_t a = 0u; a < nzl; a++) {
            float d = (zc[a] - center) / 0.22f;
            wk[b * nzl + a] = expf(-0.5f * d * d);
        }
    }
    for (uint32_t r = 0u; r < nr; r++) {
        rg[r] = 5.0f + 160.0f * (float)r / (float)(nr > 1u ? nr - 1u : 1u);
    }
}

static void fill_stellar_batch(float *mod, uint32_t nm, float *mug, uint32_t nmu)
{
    for (uint32_t m = 0u; m < nm; m++) {
        uint32_t kind = m % 6u;
        float *M = mod + m * 8u;
        M[0] = (kind >= 4u) ? 1.0f : 0.0f;
        M[1] = (kind == 0u) ? 0.0f : ((kind == 1u) ? 1.0f : ((kind == 2u) ? 1.5f : 3.0f));
        M[2] = (kind == 4u) ? 2.0f : 10.0f;
        M[3] = 2.0f;
        M[4] = (kind == 3u) ? 9.0f : 6.0f;
        M[5] = 1.5f + 0.1f * (float)(m % 5u);
        M[6] = (m % 2u == 0u) ? 0.0f : 0.55f;
        M[7] = 1.5f;
    }
    for (uint32_t j = 0u; j < nmu; j++) {
        mug[j] = 0.08f + 0.92f * (float)j / (float)(nmu > 1u ? nmu - 1u : 1u);
    }
}

static void test_hw_parity_all_six(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    char msg[256] = {0};
    bm_gpu_cosmo *ctx_cpu = NULL, *ctx_gpu = NULL, *ctx_het = NULL, *ctx_auto = NULL;
    CHECK(bm_gpu_cosmo_create((__bridge void *)dev, (__bridge void *)q, BM_COSMO_CPU, &ctx_cpu, msg, sizeof msg) == BM_OK);
    CHECK(bm_gpu_cosmo_create((__bridge void *)dev, (__bridge void *)q, BM_COSMO_GPU, &ctx_gpu, msg, sizeof msg) == BM_OK);
    CHECK(bm_gpu_cosmo_create((__bridge void *)dev, (__bridge void *)q, BM_COSMO_HETERO, &ctx_het, msg, sizeof msg) == BM_OK);
    CHECK(bm_gpu_cosmo_create((__bridge void *)dev, (__bridge void *)q, BM_COSMO_AUTO, &ctx_auto, msg, sizeof msg) == BM_OK);
    bm_gpu_cosmo *ctxs[4] = {ctx_cpu, ctx_gpu, ctx_het, ctx_auto};

    // 1. FLRW parity (1T == 10T == CPU == GPU == HETERO == AUTO + info parity)
    {
        const uint32_t nm = 128u, nz = 32u;
        bm_cosmo_flrw_params pf = bm_cosmo_flrw_params_default(nm, nz);
        id<MTLBuffer> bmod = make_shared_buf(dev, nm * 6u * sizeof(float), 0u, 0u);
        id<MTLBuffer> bzg  = make_shared_buf(dev, nz * sizeof(float), 0u, 0u);
        id<MTLBuffer> bdo  = make_shared_buf(dev, nm * nz * 8u * sizeof(float), 0u, 0u);
        id<MTLBuffer> bgo  = make_shared_buf(dev, nm * nz * sizeof(float), 0u, 0u);
        fill_flrw_batch((float *)bmod.contents, nm, (float *)bzg.contents, nz);

        float *ref_d = (float *)malloc(nm * nz * 8u * sizeof(float));
        float *ref_g = (float *)malloc(nm * nz * sizeof(float));
        float *t10_d = (float *)malloc(nm * nz * 8u * sizeof(float));
        float *t10_g = (float *)malloc(nm * nz * sizeof(float));
        bm_cosmo_info inf_1t = {0}, inf_10t = {0};
        pf.threads = 1u;
        CHECK(bm_cpu_cosmo_flrw_f32((float *)bmod.contents, (float *)bzg.contents, ref_d, ref_g, &pf, &inf_1t) == BM_OK);
        pf.threads = 10u;
        CHECK(bm_cpu_cosmo_flrw_f32((float *)bmod.contents, (float *)bzg.contents, t10_d, t10_g, &pf, &inf_10t) == BM_OK);
        CHECK(max_rel_err_f32(ref_d, t10_d, (size_t)nm * nz * 8u, 1e-6) < 1e-6);
        CHECK(max_rel_err_f32(ref_g, t10_g, (size_t)nm * nz, 1e-6) < 1e-6);
        pf.threads = 0u;
        for (int c = 0; c < 4; c++) {
            bm_cosmo_info inf = {0};
            bm_cosmo_buf bm = {(__bridge void *)bmod, 0u}, bz = {(__bridge void *)bzg, 0u};
            bm_cosmo_buf bd = {(__bridge void *)bdo, 0u}, bg = {(__bridge void *)bgo, 0u};
            CHECK(bm_gpu_cosmo_flrw_f32(ctxs[c], bm, bz, bd, bg, &pf, &inf) == BM_OK);
            CHECK(max_rel_err_f32(ref_d, (float *)bdo.contents, (size_t)nm * nz * 8u, 1e-4) < 5e-4);
            CHECK(max_rel_err_f32(ref_g, (float *)bgo.contents, (size_t)nm * nz, 1e-4) < 5e-4);
            CHECK(inf.gpu_items + inf.cpu_items == nm);
            CHECK(inf.counts[0] == inf_1t.counts[0] && inf.counts[1] == inf_1t.counts[1]);
            CHECK(fabs(inf.total_value - inf_1t.total_value) / fmax(fabs(inf_1t.total_value), 1.0) < 1e-3);
            CHECK(fabs(inf.output_rms - inf_1t.output_rms) / fmax(inf_1t.output_rms, 1.0) < 1e-3);
        }
        free(ref_d); free(ref_g); free(t10_d); free(t10_g);
    }

    // 2. Transit parity
    {
        const uint32_t nm = 128u, nt = 64u;
        bm_cosmo_transit_params pt = bm_cosmo_transit_params_default(nm, nt);
        id<MTLBuffer> bmod = make_shared_buf(dev, nm * 12u * sizeof(float), 0u, 0u);
        id<MTLBuffer> btim = make_shared_buf(dev, nt * sizeof(float), 0u, 0u);
        id<MTLBuffer> bof  = make_shared_buf(dev, nt * sizeof(float), 0u, 0u);
        id<MTLBuffer> bos  = make_shared_buf(dev, nt * sizeof(float), 0u, 0u);
        id<MTLBuffer> bflx = make_shared_buf(dev, nm * nt * sizeof(float), 0u, 0u);
        id<MTLBuffer> brv  = make_shared_buf(dev, nm * nt * sizeof(float), 0u, 0u);
        id<MTLBuffer> bc2  = make_shared_buf(dev, nm * sizeof(float), 0u, 0u);
        fill_transit_batch((float *)bmod.contents, nm, (float *)btim.contents,
                           (float *)bof.contents, (float *)bos.contents, nt);
        float *ref_f = (float *)malloc(nm * nt * sizeof(float));
        float *ref_r = (float *)malloc(nm * nt * sizeof(float));
        float *ref_c = (float *)malloc(nm * sizeof(float));
        bm_cosmo_info inf_1t = {0};
        pt.threads = 1u;
        CHECK(bm_cpu_cosmo_transit_f32((float *)bmod.contents, (float *)btim.contents,
                                       (float *)bof.contents, (float *)bos.contents,
                                       ref_f, ref_r, ref_c, &pt, &inf_1t) == BM_OK);
        pt.threads = 0u;
        for (int c = 0; c < 4; c++) {
            bm_cosmo_info inf = {0};
            bm_cosmo_buf bm = {(__bridge void *)bmod, 0u}, bt = {(__bridge void *)btim, 0u};
            bm_cosmo_buf bo = {(__bridge void *)bof, 0u}, bs = {(__bridge void *)bos, 0u};
            bm_cosmo_buf bf = {(__bridge void *)bflx, 0u}, br = {(__bridge void *)brv, 0u};
            bm_cosmo_buf bc = {(__bridge void *)bc2, 0u};
            CHECK(bm_gpu_cosmo_transit_f32(ctxs[c], bm, bt, bo, bs, bf, br, bc, &pt, &inf) == BM_OK);
            CHECK(max_rel_err_f32(ref_f, (float *)bflx.contents, (size_t)nm * nt, 1e-4) < 5e-4);
            CHECK(max_rel_err_f32(ref_r, (float *)brv.contents, (size_t)nm * nt, 1e-3) < 5e-4);
            CHECK(max_rel_err_f32(ref_c, (float *)bc2.contents, nm, 1e-2) < 5e-3);
            CHECK(inf.gpu_items + inf.cpu_items == nm);
            CHECK(fabs(inf.total_value - inf_1t.total_value) / fmax(fabs(inf_1t.total_value), 1.0) < 1e-3);
        }
        free(ref_f); free(ref_r); free(ref_c);
    }

    // 3. PM3D parity across grid_n in {8, 16, 32} and fd_order in {2, 4}
    {
        const uint32_t grids[3] = {8u, 16u, 32u};
        const uint32_t ords[3] = {2u, 4u, 4u};
        for (int gi = 0; gi < 3; gi++) {
            const uint32_t gn = grids[gi], np = 2048u, nsteps = 4u;
            const size_t n3 = (size_t)gn * gn * gn;
            bm_cosmo_pm3d_params pp = bm_cosmo_pm3d_params_default(gn, np, nsteps, 64.0f, 0.2f, 0.6f);
            pp.fd_order = ords[gi];
            id<MTLBuffer> bpm_i = make_shared_buf(dev, np * 4u * sizeof(float), 0u, 0u);
            id<MTLBuffer> bv_i  = make_shared_buf(dev, np * 3u * sizeof(float), 0u, 0u);
            id<MTLBuffer> bpm_o = make_shared_buf(dev, np * 4u * sizeof(float), 0u, 0u);
            id<MTLBuffer> bv_o  = make_shared_buf(dev, np * 3u * sizeof(float), 0u, 0u);
            id<MTLBuffer> brho  = make_shared_buf(dev, n3 * sizeof(float), 0u, 0u);
            id<MTLBuffer> bphi  = make_shared_buf(dev, n3 * sizeof(float), 0u, 0u);
            fill_pm3d_batch((float *)bpm_i.contents, (float *)bv_i.contents, np, 64.0f);

            float *ref_p = (float *)malloc(np * 4u * sizeof(float));
            float *ref_v = (float *)malloc(np * 3u * sizeof(float));
            float *ref_r = (float *)malloc(n3 * sizeof(float));
            float *ref_ph = (float *)malloc(n3 * sizeof(float));
            bm_cosmo_info inf_c = {0}, inf_g = {0};
            CHECK(bm_cpu_cosmo_pm3d_f32((float *)bpm_i.contents, (float *)bv_i.contents,
                                        ref_p, ref_v, ref_r, ref_ph, &pp, &inf_c) == BM_OK);
            bm_cosmo_buf bi_p = {(__bridge void *)bpm_i, 0u}, bi_v = {(__bridge void *)bv_i, 0u};
            bm_cosmo_buf bo_p = {(__bridge void *)bpm_o, 0u}, bo_v = {(__bridge void *)bv_o, 0u};
            bm_cosmo_buf bo_r = {(__bridge void *)brho, 0u}, bo_ph = {(__bridge void *)bphi, 0u};
            CHECK(bm_gpu_cosmo_pm3d_f32(ctx_gpu, bi_p, bi_v, bo_p, bo_v, bo_r, bo_ph, &pp, &inf_g) == BM_OK);
            CHECK(max_rel_err_f32(ref_p, (float *)bpm_o.contents, np * 4u, 1e-2) < 2e-3);
            CHECK(max_rel_err_f32(ref_v, (float *)bv_o.contents, np * 3u, 1e-2) < 2e-3);
            CHECK(max_rel_err_f32(ref_r, (float *)brho.contents, n3, 1e-3) < 2e-3);
            CHECK(max_rel_err_f32(ref_ph, (float *)bphi.contents, n3, 1e-2) < 2e-3);
            CHECK(inf_g.counts[0] == gn && inf_g.iterations == nsteps);
            CHECK(fabs(inf_g.total_value - inf_c.total_value) / fmax(inf_c.total_value, 1.0) < 1e-3);
            CHECK(fabs(inf_g.aux_value - inf_c.aux_value) / fmax(inf_c.aux_value, 1e-3) < 5e-3);
            free(ref_p); free(ref_v); free(ref_r); free(ref_ph);
        }
    }

    // 4. Lensing parity (POINT + SIE + NFW superposition + external shear)
    {
        const uint32_t np = 4096u, nl = 9u;
        bm_cosmo_lensing_params pl = bm_cosmo_lensing_params_default(np, nl);
        pl.gamma_ext1 = 0.04f; pl.gamma_ext2 = -0.02f; pl.kappa_ext = 0.03f;
        id<MTLBuffer> bth = make_shared_buf(dev, np * 2u * sizeof(float), 0u, 0u);
        id<MTLBuffer> bln = make_shared_buf(dev, nl * 8u * sizeof(float), 0u, 0u);
        id<MTLBuffer> bal = make_shared_buf(dev, np * 2u * sizeof(float), 0u, 0u);
        id<MTLBuffer> blo = make_shared_buf(dev, np * 4u * sizeof(float), 0u, 0u);
        id<MTLBuffer> bda = make_shared_buf(dev, np * sizeof(float), 0u, 0u);
        fill_lensing_batch((float *)bth.contents, np, (float *)bln.contents, nl);
        float *ref_a = (float *)malloc(np * 2u * sizeof(float));
        float *ref_l = (float *)malloc(np * 4u * sizeof(float));
        float *ref_d = (float *)malloc(np * sizeof(float));
        bm_cosmo_info inf_c = {0};
        CHECK(bm_cpu_cosmo_lensing_f32((float *)bth.contents, (float *)bln.contents,
                                       ref_a, ref_l, ref_d, &pl, &inf_c) == BM_OK);
        for (int c = 0; c < 4; c++) {
            bm_cosmo_info inf = {0};
            bm_cosmo_buf bt = {(__bridge void *)bth, 0u}, bl = {(__bridge void *)bln, 0u};
            bm_cosmo_buf ba = {(__bridge void *)bal, 0u}, bo = {(__bridge void *)blo, 0u};
            bm_cosmo_buf bd = {(__bridge void *)bda, 0u};
            CHECK(bm_gpu_cosmo_lensing_f32(ctxs[c], bt, bl, ba, bo, bd, &pl, &inf) == BM_OK);
            CHECK(max_rel_err_f32(ref_a, (float *)bal.contents, np * 2u, 1e-3) < 2e-3);
            CHECK(max_rel_err_f32(ref_l, (float *)blo.contents, np * 4u, 1e-2) < 5e-3);
            CHECK(max_rel_err_f32(ref_d, (float *)bda.contents, np, 1e-3) < 2e-3);
            CHECK(inf.gpu_items + inf.cpu_items == np);
            CHECK(fabs(inf.total_value - inf_c.total_value) / fmax(fabs(inf_c.total_value), 1.0) < 2e-3);
        }
        free(ref_a); free(ref_l); free(ref_d);
    }

    // 5. P(k) + T(k) + Limber C_ell + xi_0/xi_2 parity
    {
        const uint32_t nm = 64u, nk = 64u, nell = 16u, nb = 3u, nzl = 16u, nr = 16u;
        const uint32_t npairs = nb * (nb + 1u) / 2u;
        bm_cosmo_pk_cl_params pk = bm_cosmo_pk_cl_params_default(nm, nk, nell, nb, nzl, nr);
        id<MTLBuffer> bmod = make_shared_buf(dev, nm * 8u * sizeof(float), 0u, 0u);
        id<MTLBuffer> bkg  = make_shared_buf(dev, nk * sizeof(float), 0u, 0u);
        id<MTLBuffer> bel  = make_shared_buf(dev, nell * sizeof(float), 0u, 0u);
        id<MTLBuffer> bzc  = make_shared_buf(dev, nzl * sizeof(float), 0u, 0u);
        id<MTLBuffer> bwk  = make_shared_buf(dev, nb * nzl * sizeof(float), 0u, 0u);
        id<MTLBuffer> brg  = make_shared_buf(dev, nr * sizeof(float), 0u, 0u);
        id<MTLBuffer> bpk  = make_shared_buf(dev, nm * nk * sizeof(float), 0u, 0u);
        id<MTLBuffer> btk  = make_shared_buf(dev, nm * nk * sizeof(float), 0u, 0u);
        id<MTLBuffer> bcl  = make_shared_buf(dev, nm * npairs * nell * sizeof(float), 0u, 0u);
        id<MTLBuffer> bxi  = make_shared_buf(dev, nm * 2u * nr * sizeof(float), 0u, 0u);
        fill_pk_cl_batch((float *)bmod.contents, nm, (float *)bkg.contents, nk,
                         (float *)bel.contents, nell, (float *)bzc.contents, nzl,
                         (float *)bwk.contents, nb, (float *)brg.contents, nr);
        float *ref_pk = (float *)malloc(nm * nk * sizeof(float));
        float *ref_tk = (float *)malloc(nm * nk * sizeof(float));
        float *ref_cl = (float *)malloc(nm * npairs * nell * sizeof(float));
        float *ref_xi = (float *)malloc(nm * 2u * nr * sizeof(float));
        bm_cosmo_info inf_c = {0};
        CHECK(bm_cpu_cosmo_pk_cl_f32((float *)bmod.contents, (float *)bkg.contents,
                                     (float *)bel.contents, (float *)bzc.contents,
                                     (float *)bwk.contents, (float *)brg.contents,
                                     ref_pk, ref_tk, ref_cl, ref_xi, &pk, &inf_c) == BM_OK);
        for (int c = 0; c < 4; c++) {
            bm_cosmo_info inf = {0};
            bm_cosmo_buf bm = {(__bridge void *)bmod, 0u}, bk = {(__bridge void *)bkg, 0u};
            bm_cosmo_buf be = {(__bridge void *)bel, 0u}, bz = {(__bridge void *)bzc, 0u};
            bm_cosmo_buf bw = {(__bridge void *)bwk, 0u}, br = {(__bridge void *)brg, 0u};
            bm_cosmo_buf op = {(__bridge void *)bpk, 0u}, ot = {(__bridge void *)btk, 0u};
            bm_cosmo_buf oc = {(__bridge void *)bcl, 0u}, ox = {(__bridge void *)bxi, 0u};
            CHECK(bm_gpu_cosmo_pk_cl_f32(ctxs[c], bm, bk, be, bz, bw, br, op, ot, oc, ox, &pk, &inf) == BM_OK);
            CHECK(max_rel_err_f32(ref_pk, (float *)bpk.contents, (size_t)nm * nk, 1e-2) < 2e-3);
            CHECK(max_rel_err_f32(ref_tk, (float *)btk.contents, (size_t)nm * nk, 1e-4) < 1e-3);
            CHECK(max_rel_err_f32(ref_cl, (float *)bcl.contents, (size_t)nm * npairs * nell, 1e-5) < 5e-3);
            CHECK(max_rel_err_f32(ref_xi, (float *)bxi.contents, (size_t)nm * 2u * nr, 1e-4) < 5e-3);
            CHECK(inf.gpu_items + inf.cpu_items == nm);
            CHECK(fabs(inf.aux_value - inf_c.aux_value) / fmax(inf_c.aux_value, 1.0) < 2e-3);
        }
        free(ref_pk); free(ref_tk); free(ref_cl); free(ref_xi);
    }

    // 6. Stellar structure & gray atmosphere parity
    {
        const uint32_t nm = 128u, nst = 256u, nmu = 16u;
        bm_cosmo_stellar_params ps = bm_cosmo_stellar_params_default(nm, nst, nmu);
        id<MTLBuffer> bmod = make_shared_buf(dev, nm * 8u * sizeof(float), 0u, 0u);
        id<MTLBuffer> bmu  = make_shared_buf(dev, nmu * sizeof(float), 0u, 0u);
        id<MTLBuffer> bst  = make_shared_buf(dev, nm * 8u * sizeof(float), 0u, 0u);
        id<MTLBuffer> bpr  = make_shared_buf(dev, nm * (nst + 1u) * sizeof(float), 0u, 0u);
        id<MTLBuffer> bin  = make_shared_buf(dev, nm * nmu * sizeof(float), 0u, 0u);
        fill_stellar_batch((float *)bmod.contents, nm, (float *)bmu.contents, nmu);
        float *ref_s = (float *)malloc(nm * 8u * sizeof(float));
        float *ref_p = (float *)malloc(nm * (nst + 1u) * sizeof(float));
        float *ref_i = (float *)malloc(nm * nmu * sizeof(float));
        bm_cosmo_info inf_c = {0};
        CHECK(bm_cpu_cosmo_stellar_f32((float *)bmod.contents, (float *)bmu.contents,
                                       ref_s, ref_p, ref_i, &ps, &inf_c) == BM_OK);
        for (int c = 0; c < 4; c++) {
            bm_cosmo_info inf = {0};
            bm_cosmo_buf bm = {(__bridge void *)bmod, 0u}, bmu_b = {(__bridge void *)bmu, 0u};
            bm_cosmo_buf bs = {(__bridge void *)bst, 0u}, bp = {(__bridge void *)bpr, 0u};
            bm_cosmo_buf bi = {(__bridge void *)bin, 0u};
            CHECK(bm_gpu_cosmo_stellar_f32(ctxs[c], bm, bmu_b, bs, bp, bi, &ps, &inf) == BM_OK);
            CHECK(max_rel_err_f32(ref_s, (float *)bst.contents, (size_t)nm * 8u, 1e-3) < 2e-3);
            CHECK(max_rel_err_f32(ref_p, (float *)bpr.contents, (size_t)nm * (nst + 1u), 1e-3) < 2e-3);
            CHECK(max_rel_err_f32(ref_i, (float *)bin.contents, (size_t)nm * nmu, 1e-4) < 2e-3);
            CHECK(inf.gpu_items + inf.cpu_items == nm);
            CHECK(inf.counts[0] == inf_c.counts[0]);
        }
        free(ref_s); free(ref_p); free(ref_i);
    }

    bm_gpu_cosmo_free(ctx_cpu);
    bm_gpu_cosmo_free(ctx_gpu);
    bm_gpu_cosmo_free(ctx_het);
    bm_gpu_cosmo_free(ctx_auto);
}

static void test_hw_range_and_private_matrix(id<MTLDevice> dev,
                                             id<MTLCommandQueue> q)
{
    char msg[256] = {0};
    bm_gpu_cosmo *ctx_cpu = NULL, *ctx_gpu = NULL, *ctx_het = NULL, *ctx_auto = NULL;
    CHECK(bm_gpu_cosmo_create((__bridge void *)dev, (__bridge void *)q, BM_COSMO_CPU, &ctx_cpu, msg, sizeof msg) == BM_OK);
    CHECK(bm_gpu_cosmo_create((__bridge void *)dev, (__bridge void *)q, BM_COSMO_GPU, &ctx_gpu, msg, sizeof msg) == BM_OK);
    CHECK(bm_gpu_cosmo_create((__bridge void *)dev, (__bridge void *)q, BM_COSMO_HETERO, &ctx_het, msg, sizeof msg) == BM_OK);
    CHECK(bm_gpu_cosmo_create((__bridge void *)dev, (__bridge void *)q, BM_COSMO_AUTO, &ctx_auto, msg, sizeof msg) == BM_OK);

    // 1. Strict check_range BEFORE BM_COSMO_CPU dispatch (undersized / unaligned / overlap)
    {
        bm_cosmo_flrw_params pf = bm_cosmo_flrw_params_default(8u, 8u);
        id<MTLBuffer> bmod = make_shared_buf(dev, 8u * 6u * sizeof(float), 0u, 0u);
        id<MTLBuffer> bzg  = make_shared_buf(dev, 8u * sizeof(float), 0u, 0u);
        id<MTLBuffer> bdo  = make_shared_buf(dev, 8u * 8u * 8u * sizeof(float), 0u, 0u);
        id<MTLBuffer> bsmall = make_shared_buf(dev, 16u, 0u, 0u);
        fill_flrw_batch((float *)bmod.contents, 8u, (float *)bzg.contents, 8u);
        bm_cosmo_buf bm = {(__bridge void *)bmod, 0u}, bz = {(__bridge void *)bzg, 0u};
        bm_cosmo_buf bd = {(__bridge void *)bdo, 0u}, nilb = {NULL, 0u};
        bm_cosmo_buf bsm = {(__bridge void *)bsmall, 0u};
        bm_cosmo_buf bun = {(__bridge void *)bdo, 2u}; // unaligned
        CHECK(bm_gpu_cosmo_flrw_f32(ctx_cpu, bm, bz, bsm, nilb, &pf, NULL) == BM_ERR_ARG);
        CHECK(bm_gpu_cosmo_flrw_f32(ctx_cpu, bm, bz, bun, nilb, &pf, NULL) == BM_ERR_ARG);
        CHECK(bm_gpu_cosmo_flrw_f32(ctx_cpu, bm, bz, bm, nilb, &pf, NULL) == BM_ERR_ARG);
        CHECK(bm_gpu_cosmo_flrw_f32(ctx_cpu, bm, bz, bd, nilb, &pf, NULL) == BM_OK);
    }

    // 2. 4-mode MTLStorageModePrivate matrix across all 6 pillars
    {
        // FLRW private
        float m_fl[8 * 6], z_fl[8];
        fill_flrw_batch(m_fl, 8u, z_fl, 8u);
        id<MTLBuffer> pm = copy_to_private(dev, q, m_fl, sizeof m_fl);
        id<MTLBuffer> pz = copy_to_private(dev, q, z_fl, sizeof z_fl);
        id<MTLBuffer> pd = [dev newBufferWithLength:8u * 8u * 8u * sizeof(float) options:MTLResourceStorageModePrivate];
        bm_cosmo_flrw_params pf = bm_cosmo_flrw_params_default(8u, 8u);
        bm_cosmo_buf b1 = {(__bridge void *)pm, 0u}, b2 = {(__bridge void *)pz, 0u};
        bm_cosmo_buf b3 = {(__bridge void *)pd, 0u}, nilb = {NULL, 0u};
        CHECK(bm_gpu_cosmo_flrw_f32(ctx_gpu,  b1, b2, b3, nilb, &pf, NULL) == BM_OK);
        CHECK(bm_gpu_cosmo_flrw_f32(ctx_auto, b1, b2, b3, nilb, &pf, NULL) == BM_OK);
        CHECK(bm_gpu_cosmo_flrw_f32(ctx_cpu,  b1, b2, b3, nilb, &pf, NULL) == BM_ERR_ARG);
        CHECK(bm_gpu_cosmo_flrw_f32(ctx_het,  b1, b2, b3, nilb, &pf, NULL) == BM_ERR_ARG);

        // Private NONFINITE > RANGE with info == NULL (model 0 range error, model 7 NaN)
        m_fl[5] = -1.0f;         // RANGE error (h <= 0)
        m_fl[7 * 6 + 0] = NAN;   // NONFINITE error (must win!)
        id<MTLBuffer> pm_nf = copy_to_private(dev, q, m_fl, sizeof m_fl);
        bm_cosmo_buf b1_nf = {(__bridge void *)pm_nf, 0u};
        CHECK(bm_gpu_cosmo_flrw_f32(ctx_gpu, b1_nf, b2, b3, nilb, &pf, NULL) == BM_ERR_NONFINITE);
        m_fl[7 * 6 + 0] = 0.3f;  // remove NaN -> RANGE must now fire
        id<MTLBuffer> pm_rg = copy_to_private(dev, q, m_fl, sizeof m_fl);
        bm_cosmo_buf b1_rg = {(__bridge void *)pm_rg, 0u};
        CHECK(bm_gpu_cosmo_flrw_f32(ctx_gpu, b1_rg, b2, b3, nilb, &pf, NULL) == BM_ERR_RANGE);
        // Subnormal h = FLT_MIN * 0.5f -> RANGE (FTZ parity!)
        m_fl[5] = FLT_MIN * 0.5f;
        id<MTLBuffer> pm_sub = copy_to_private(dev, q, m_fl, sizeof m_fl);
        bm_cosmo_buf b1_sub = {(__bridge void *)pm_sub, 0u};
        CHECK(bm_gpu_cosmo_flrw_f32(ctx_gpu, b1_sub, b2, b3, nilb, &pf, NULL) == BM_ERR_RANGE);
    }
    {
        // Transit private + single-thread NaN zero-deadlock
        float m_tr[8 * 12], t_tr[16], of[16], os[16];
        fill_transit_batch(m_tr, 8u, t_tr, of, os, 16u);
        id<MTLBuffer> pm = copy_to_private(dev, q, m_tr, sizeof m_tr);
        id<MTLBuffer> pt = copy_to_private(dev, q, t_tr, sizeof t_tr);
        id<MTLBuffer> pf = [dev newBufferWithLength:8u * 16u * sizeof(float) options:MTLResourceStorageModePrivate];
        bm_cosmo_transit_params pr = bm_cosmo_transit_params_default(8u, 16u);
        bm_cosmo_buf b1 = {(__bridge void *)pm, 0u}, b2 = {(__bridge void *)pt, 0u};
        bm_cosmo_buf b3 = {(__bridge void *)pf, 0u}, nilb = {NULL, 0u};
        CHECK(bm_gpu_cosmo_transit_f32(ctx_gpu,  b1, b2, nilb, nilb, b3, nilb, nilb, &pr, NULL) == BM_OK);
        CHECK(bm_gpu_cosmo_transit_f32(ctx_auto, b1, b2, nilb, nilb, b3, nilb, nilb, &pr, NULL) == BM_OK);
        CHECK(bm_gpu_cosmo_transit_f32(ctx_cpu,  b1, b2, nilb, nilb, b3, nilb, nilb, &pr, NULL) == BM_ERR_ARG);
        CHECK(bm_gpu_cosmo_transit_f32(ctx_het,  b1, b2, nilb, nilb, b3, nilb, nilb, &pr, NULL) == BM_ERR_ARG);
        m_tr[7 * 12 + 2] = NAN;
        id<MTLBuffer> pm_nan = copy_to_private(dev, q, m_tr, sizeof m_tr);
        bm_cosmo_buf bn = {(__bridge void *)pm_nan, 0u};
        CHECK(bm_gpu_cosmo_transit_f32(ctx_gpu, bn, b2, nilb, nilb, b3, nilb, nilb, &pr, NULL) == BM_ERR_NONFINITE);
    }
    {
        // PM3D private + single-particle NaN zero-deadlock
        float pos[64 * 4], vel[64 * 3];
        fill_pm3d_batch(pos, vel, 64u, 32.0f);
        id<MTLBuffer> pp = copy_to_private(dev, q, pos, sizeof pos);
        id<MTLBuffer> pv = copy_to_private(dev, q, vel, sizeof vel);
        id<MTLBuffer> po = [dev newBufferWithLength:sizeof pos options:MTLResourceStorageModePrivate];
        id<MTLBuffer> vo = [dev newBufferWithLength:sizeof vel options:MTLResourceStorageModePrivate];
        bm_cosmo_pm3d_params pr = bm_cosmo_pm3d_params_default(8u, 64u, 2u, 32.0f, 0.2f, 0.5f);
        bm_cosmo_buf b1 = {(__bridge void *)pp, 0u}, b2 = {(__bridge void *)pv, 0u};
        bm_cosmo_buf b3 = {(__bridge void *)po, 0u}, b4 = {(__bridge void *)vo, 0u}, nilb = {NULL, 0u};
        CHECK(bm_gpu_cosmo_pm3d_f32(ctx_gpu,  b1, b2, b3, b4, nilb, nilb, &pr, NULL) == BM_OK);
        CHECK(bm_gpu_cosmo_pm3d_f32(ctx_auto, b1, b2, b3, b4, nilb, nilb, &pr, NULL) == BM_OK);
        CHECK(bm_gpu_cosmo_pm3d_f32(ctx_cpu,  b1, b2, b3, b4, nilb, nilb, &pr, NULL) == BM_ERR_ARG);
        CHECK(bm_gpu_cosmo_pm3d_f32(ctx_het,  b1, b2, b3, b4, nilb, nilb, &pr, NULL) == BM_ERR_ARG);
        pos[63 * 4 + 3] = NAN;
        id<MTLBuffer> pp_nan = copy_to_private(dev, q, pos, sizeof pos);
        bm_cosmo_buf bn = {(__bridge void *)pp_nan, 0u};
        CHECK(bm_gpu_cosmo_pm3d_f32(ctx_gpu, bn, b2, b3, b4, nilb, nilb, &pr, NULL) == BM_ERR_NONFINITE);
    }
    {
        // Lensing private + large coordinates 1e20f overflow guard
        float th[32 * 2], ln[3 * 8];
        fill_lensing_batch(th, 32u, ln, 3u);
        th[0] = 1e20f; th[1] = -1e20f;
        id<MTLBuffer> pt = copy_to_private(dev, q, th, sizeof th);
        id<MTLBuffer> pl = copy_to_private(dev, q, ln, sizeof ln);
        id<MTLBuffer> pa = [dev newBufferWithLength:sizeof th options:MTLResourceStorageModePrivate];
        id<MTLBuffer> po = [dev newBufferWithLength:32u * 4u * sizeof(float) options:MTLResourceStorageModePrivate];
        bm_cosmo_lensing_params pr = bm_cosmo_lensing_params_default(32u, 3u);
        bm_cosmo_buf b1 = {(__bridge void *)pt, 0u}, b2 = {(__bridge void *)pl, 0u};
        bm_cosmo_buf b3 = {(__bridge void *)pa, 0u}, b4 = {(__bridge void *)po, 0u}, nilb = {NULL, 0u};
        CHECK(bm_gpu_cosmo_lensing_f32(ctx_gpu,  b1, b2, b3, b4, nilb, &pr, NULL) == BM_OK);
        CHECK(bm_gpu_cosmo_lensing_f32(ctx_auto, b1, b2, b3, b4, nilb, &pr, NULL) == BM_OK);
        CHECK(bm_gpu_cosmo_lensing_f32(ctx_cpu,  b1, b2, b3, b4, nilb, &pr, NULL) == BM_ERR_ARG);
        CHECK(bm_gpu_cosmo_lensing_f32(ctx_het,  b1, b2, b3, b4, nilb, &pr, NULL) == BM_ERR_ARG);
    }
    {
        // P(k) private + single-thread NaN zero-deadlock
        float m[8 * 8], kg[16], el[4], zc[4], wk[4], rg[4];
        fill_pk_cl_batch(m, 8u, kg, 16u, el, 4u, zc, 4u, wk, 1u, rg, 4u);
        id<MTLBuffer> pm = copy_to_private(dev, q, m, sizeof m);
        id<MTLBuffer> pk = copy_to_private(dev, q, kg, sizeof kg);
        id<MTLBuffer> po = [dev newBufferWithLength:8u * 16u * sizeof(float) options:MTLResourceStorageModePrivate];
        bm_cosmo_pk_cl_params pr = bm_cosmo_pk_cl_params_default(8u, 16u, 0u, 0u, 0u, 0u);
        bm_cosmo_buf b1 = {(__bridge void *)pm, 0u}, b2 = {(__bridge void *)pk, 0u};
        bm_cosmo_buf b3 = {(__bridge void *)po, 0u}, nilb = {NULL, 0u};
        CHECK(bm_gpu_cosmo_pk_cl_f32(ctx_gpu,  b1, b2, nilb, nilb, nilb, nilb, b3, nilb, nilb, nilb, &pr, NULL) == BM_OK);
        CHECK(bm_gpu_cosmo_pk_cl_f32(ctx_auto, b1, b2, nilb, nilb, nilb, nilb, b3, nilb, nilb, nilb, &pr, NULL) == BM_OK);
        CHECK(bm_gpu_cosmo_pk_cl_f32(ctx_cpu,  b1, b2, nilb, nilb, nilb, nilb, b3, nilb, nilb, nilb, &pr, NULL) == BM_ERR_ARG);
        CHECK(bm_gpu_cosmo_pk_cl_f32(ctx_het,  b1, b2, nilb, nilb, nilb, nilb, b3, nilb, nilb, nilb, &pr, NULL) == BM_ERR_ARG);
        m[7 * 8 + 4] = NAN;
        id<MTLBuffer> pm_nan = copy_to_private(dev, q, m, sizeof m);
        bm_cosmo_buf bn = {(__bridge void *)pm_nan, 0u};
        CHECK(bm_gpu_cosmo_pk_cl_f32(ctx_gpu, bn, b2, nilb, nilb, nilb, nilb, b3, nilb, nilb, nilb, &pr, NULL) == BM_ERR_NONFINITE);
    }
    {
        // Stellar private + single-thread NaN zero-deadlock
        float m[8 * 8], mu[4];
        fill_stellar_batch(m, 8u, mu, 4u);
        id<MTLBuffer> pm = copy_to_private(dev, q, m, sizeof m);
        id<MTLBuffer> po = [dev newBufferWithLength:sizeof m options:MTLResourceStorageModePrivate];
        bm_cosmo_stellar_params pr = bm_cosmo_stellar_params_default(8u, 32u, 0u);
        bm_cosmo_buf b1 = {(__bridge void *)pm, 0u}, b2 = {(__bridge void *)po, 0u}, nilb = {NULL, 0u};
        CHECK(bm_gpu_cosmo_stellar_f32(ctx_gpu,  b1, nilb, b2, nilb, nilb, &pr, NULL) == BM_OK);
        CHECK(bm_gpu_cosmo_stellar_f32(ctx_auto, b1, nilb, b2, nilb, nilb, &pr, NULL) == BM_OK);
        CHECK(bm_gpu_cosmo_stellar_f32(ctx_cpu,  b1, nilb, b2, nilb, nilb, &pr, NULL) == BM_ERR_ARG);
        CHECK(bm_gpu_cosmo_stellar_f32(ctx_het,  b1, nilb, b2, nilb, nilb, &pr, NULL) == BM_ERR_ARG);
        m[7 * 8 + 1] = NAN;
        id<MTLBuffer> pm_nan = copy_to_private(dev, q, m, sizeof m);
        bm_cosmo_buf bn = {(__bridge void *)pm_nan, 0u};
        CHECK(bm_gpu_cosmo_stellar_f32(ctx_gpu, bn, nilb, b2, nilb, nilb, &pr, NULL) == BM_ERR_NONFINITE);
    }

    bm_gpu_cosmo_free(ctx_cpu);
    bm_gpu_cosmo_free(ctx_gpu);
    bm_gpu_cosmo_free(ctx_het);
    bm_gpu_cosmo_free(ctx_auto);
}

static void test_hw_single_cb_compose_and_concurrency(id<MTLDevice> dev,
                                                      id<MTLCommandQueue> q)
{
    char msg[256] = {0};
    bm_gpu_cosmo *ctx = NULL;
    CHECK(bm_gpu_cosmo_create((__bridge void *)dev, (__bridge void *)q, BM_COSMO_GPU, &ctx, msg, sizeof msg) == BM_OK);

    // Chain ALL 6 _encode APIs into ONE single MTLCommandBuffer at off = 4u
    // between 0xA5 guard canaries (4B pre, 64B post), plus summary words!
    const size_t off4 = 4u, post = 64u, sbytes = BM_COSMO_SUMMARY_WORDS * sizeof(uint32_t);

    bm_cosmo_flrw_params pf = bm_cosmo_flrw_params_default(16u, 16u);
    id<MTLBuffer> f_m = make_shared_buf(dev, 16u * 6u * 4u, off4, post);
    id<MTLBuffer> f_z = make_shared_buf(dev, 16u * 4u, off4, post);
    id<MTLBuffer> f_d = make_shared_buf(dev, 16u * 16u * 8u * 4u, off4, post);
    id<MTLBuffer> f_g = make_shared_buf(dev, 16u * 16u * 4u, off4, post);
    id<MTLBuffer> f_s = make_shared_buf(dev, sbytes, off4, post);
    fill_flrw_batch((float *)((uint8_t *)f_m.contents + off4), 16u, (float *)((uint8_t *)f_z.contents + off4), 16u);

    bm_cosmo_transit_params pt = bm_cosmo_transit_params_default(16u, 32u);
    id<MTLBuffer> t_m = make_shared_buf(dev, 16u * 12u * 4u, off4, post);
    id<MTLBuffer> t_t = make_shared_buf(dev, 32u * 4u, off4, post);
    id<MTLBuffer> t_of = make_shared_buf(dev, 32u * 4u, off4, post);
    id<MTLBuffer> t_os = make_shared_buf(dev, 32u * 4u, off4, post);
    id<MTLBuffer> t_f = make_shared_buf(dev, 16u * 32u * 4u, off4, post);
    id<MTLBuffer> t_r = make_shared_buf(dev, 16u * 32u * 4u, off4, post);
    id<MTLBuffer> t_c = make_shared_buf(dev, 16u * 4u, off4, post);
    id<MTLBuffer> t_s = make_shared_buf(dev, sbytes, off4, post);
    fill_transit_batch((float *)((uint8_t *)t_m.contents + off4), 16u,
                       (float *)((uint8_t *)t_t.contents + off4),
                       (float *)((uint8_t *)t_of.contents + off4),
                       (float *)((uint8_t *)t_os.contents + off4), 32u);

    bm_cosmo_pm3d_params pp = bm_cosmo_pm3d_params_default(16u, 256u, 2u, 32.0f, 0.2f, 0.5f);
    id<MTLBuffer> p_pi = make_shared_buf(dev, 256u * 4u * 4u, off4, post);
    id<MTLBuffer> p_vi = make_shared_buf(dev, 256u * 3u * 4u, off4, post);
    id<MTLBuffer> p_po = make_shared_buf(dev, 256u * 4u * 4u, off4, post);
    id<MTLBuffer> p_vo = make_shared_buf(dev, 256u * 3u * 4u, off4, post);
    id<MTLBuffer> p_rh = make_shared_buf(dev, 16u * 16u * 16u * 4u, off4, post);
    id<MTLBuffer> p_ph = make_shared_buf(dev, 16u * 16u * 16u * 4u, off4, post);
    id<MTLBuffer> p_s  = make_shared_buf(dev, sbytes, off4, post);
    fill_pm3d_batch((float *)((uint8_t *)p_pi.contents + off4),
                    (float *)((uint8_t *)p_vi.contents + off4), 256u, 32.0f);

    bm_cosmo_lensing_params pl = bm_cosmo_lensing_params_default(256u, 6u);
    id<MTLBuffer> l_t = make_shared_buf(dev, 256u * 2u * 4u, off4, post);
    id<MTLBuffer> l_l = make_shared_buf(dev, 6u * 8u * 4u, off4, post);
    id<MTLBuffer> l_a = make_shared_buf(dev, 256u * 2u * 4u, off4, post);
    id<MTLBuffer> l_o = make_shared_buf(dev, 256u * 4u * 4u, off4, post);
    id<MTLBuffer> l_d = make_shared_buf(dev, 256u * 4u, off4, post);
    id<MTLBuffer> l_s = make_shared_buf(dev, sbytes, off4, post);
    fill_lensing_batch((float *)((uint8_t *)l_t.contents + off4), 256u,
                       (float *)((uint8_t *)l_l.contents + off4), 6u);

    bm_cosmo_pk_cl_params pk = bm_cosmo_pk_cl_params_default(16u, 32u, 8u, 2u, 8u, 8u);
    id<MTLBuffer> k_m = make_shared_buf(dev, 16u * 8u * 4u, off4, post);
    id<MTLBuffer> k_k = make_shared_buf(dev, 32u * 4u, off4, post);
    id<MTLBuffer> k_e = make_shared_buf(dev, 8u * 4u, off4, post);
    id<MTLBuffer> k_z = make_shared_buf(dev, 8u * 4u, off4, post);
    id<MTLBuffer> k_w = make_shared_buf(dev, 2u * 8u * 4u, off4, post);
    id<MTLBuffer> k_r = make_shared_buf(dev, 8u * 4u, off4, post);
    id<MTLBuffer> k_pk = make_shared_buf(dev, 16u * 32u * 4u, off4, post);
    id<MTLBuffer> k_tk = make_shared_buf(dev, 16u * 32u * 4u, off4, post);
    id<MTLBuffer> k_cl = make_shared_buf(dev, 16u * 3u * 8u * 4u, off4, post);
    id<MTLBuffer> k_xi = make_shared_buf(dev, 16u * 2u * 8u * 4u, off4, post);
    id<MTLBuffer> k_s  = make_shared_buf(dev, sbytes, off4, post);
    fill_pk_cl_batch((float *)((uint8_t *)k_m.contents + off4), 16u,
                     (float *)((uint8_t *)k_k.contents + off4), 32u,
                     (float *)((uint8_t *)k_e.contents + off4), 8u,
                     (float *)((uint8_t *)k_z.contents + off4), 8u,
                     (float *)((uint8_t *)k_w.contents + off4), 2u,
                     (float *)((uint8_t *)k_r.contents + off4), 8u);

    bm_cosmo_stellar_params ps = bm_cosmo_stellar_params_default(16u, 64u, 8u);
    id<MTLBuffer> s_m = make_shared_buf(dev, 16u * 8u * 4u, off4, post);
    id<MTLBuffer> s_mu = make_shared_buf(dev, 8u * 4u, off4, post);
    id<MTLBuffer> s_st = make_shared_buf(dev, 16u * 8u * 4u, off4, post);
    id<MTLBuffer> s_pr = make_shared_buf(dev, 16u * 65u * 4u, off4, post);
    id<MTLBuffer> s_in = make_shared_buf(dev, 16u * 8u * 4u, off4, post);
    id<MTLBuffer> s_s  = make_shared_buf(dev, sbytes, off4, post);
    fill_stellar_batch((float *)((uint8_t *)s_m.contents + off4), 16u,
                       (float *)((uint8_t *)s_mu.contents + off4), 8u);

    id<MTLCommandBuffer> cb = [q commandBuffer];
    void *cb_p = (__bridge void *)cb;

    // Pre-encoder atomicity check: bad params MUST fail before opening an encoder!
    bm_cosmo_flrw_params bad_pf = pf;
    bad_pf.flags = 1u;
    CHECK(bm_gpu_cosmo_flrw_f32_encode(ctx, cb_p,
                                       (bm_cosmo_buf){(__bridge void *)f_m, off4},
                                       (bm_cosmo_buf){(__bridge void *)f_z, off4},
                                       (bm_cosmo_buf){(__bridge void *)f_d, off4},
                                       (bm_cosmo_buf){(__bridge void *)f_g, off4},
                                       (bm_cosmo_buf){(__bridge void *)f_s, off4},
                                       &bad_pf) == BM_ERR_ARG);

    // Encode all 6 valid pillars into the SAME command buffer!
    CHECK(bm_gpu_cosmo_flrw_f32_encode(ctx, cb_p,
                                       (bm_cosmo_buf){(__bridge void *)f_m, off4},
                                       (bm_cosmo_buf){(__bridge void *)f_z, off4},
                                       (bm_cosmo_buf){(__bridge void *)f_d, off4},
                                       (bm_cosmo_buf){(__bridge void *)f_g, off4},
                                       (bm_cosmo_buf){(__bridge void *)f_s, off4},
                                       &pf) == BM_OK);
    CHECK(bm_gpu_cosmo_transit_f32_encode(ctx, cb_p,
                                          (bm_cosmo_buf){(__bridge void *)t_m, off4},
                                          (bm_cosmo_buf){(__bridge void *)t_t, off4},
                                          (bm_cosmo_buf){(__bridge void *)t_of, off4},
                                          (bm_cosmo_buf){(__bridge void *)t_os, off4},
                                          (bm_cosmo_buf){(__bridge void *)t_f, off4},
                                          (bm_cosmo_buf){(__bridge void *)t_r, off4},
                                          (bm_cosmo_buf){(__bridge void *)t_c, off4},
                                          (bm_cosmo_buf){(__bridge void *)t_s, off4},
                                          &pt) == BM_OK);
    CHECK(bm_gpu_cosmo_pm3d_f32_encode(ctx, cb_p,
                                       (bm_cosmo_buf){(__bridge void *)p_pi, off4},
                                       (bm_cosmo_buf){(__bridge void *)p_vi, off4},
                                       (bm_cosmo_buf){(__bridge void *)p_po, off4},
                                       (bm_cosmo_buf){(__bridge void *)p_vo, off4},
                                       (bm_cosmo_buf){(__bridge void *)p_rh, off4},
                                       (bm_cosmo_buf){(__bridge void *)p_ph, off4},
                                       (bm_cosmo_buf){(__bridge void *)p_s, off4},
                                       &pp) == BM_OK);
    CHECK(bm_gpu_cosmo_lensing_f32_encode(ctx, cb_p,
                                          (bm_cosmo_buf){(__bridge void *)l_t, off4},
                                          (bm_cosmo_buf){(__bridge void *)l_l, off4},
                                          (bm_cosmo_buf){(__bridge void *)l_a, off4},
                                          (bm_cosmo_buf){(__bridge void *)l_o, off4},
                                          (bm_cosmo_buf){(__bridge void *)l_d, off4},
                                          (bm_cosmo_buf){(__bridge void *)l_s, off4},
                                          &pl) == BM_OK);
    CHECK(bm_gpu_cosmo_pk_cl_f32_encode(ctx, cb_p,
                                        (bm_cosmo_buf){(__bridge void *)k_m, off4},
                                        (bm_cosmo_buf){(__bridge void *)k_k, off4},
                                        (bm_cosmo_buf){(__bridge void *)k_e, off4},
                                        (bm_cosmo_buf){(__bridge void *)k_z, off4},
                                        (bm_cosmo_buf){(__bridge void *)k_w, off4},
                                        (bm_cosmo_buf){(__bridge void *)k_r, off4},
                                        (bm_cosmo_buf){(__bridge void *)k_pk, off4},
                                        (bm_cosmo_buf){(__bridge void *)k_tk, off4},
                                        (bm_cosmo_buf){(__bridge void *)k_cl, off4},
                                        (bm_cosmo_buf){(__bridge void *)k_xi, off4},
                                        (bm_cosmo_buf){(__bridge void *)k_s, off4},
                                        &pk) == BM_OK);
    CHECK(bm_gpu_cosmo_stellar_f32_encode(ctx, cb_p,
                                          (bm_cosmo_buf){(__bridge void *)s_m, off4},
                                          (bm_cosmo_buf){(__bridge void *)s_mu, off4},
                                          (bm_cosmo_buf){(__bridge void *)s_st, off4},
                                          (bm_cosmo_buf){(__bridge void *)s_pr, off4},
                                          (bm_cosmo_buf){(__bridge void *)s_in, off4},
                                          (bm_cosmo_buf){(__bridge void *)s_s, off4},
                                          &ps) == BM_OK);

    [cb commit];
    [cb waitUntilCompleted];
    CHECK(cb.status == MTLCommandBufferStatusCompleted);

    // Verify all 6 summary buffers + all guard canaries untouched!
    id<MTLBuffer> sums[6] = {f_s, t_s, p_s, l_s, k_s, s_s};
    for (int i = 0; i < 6; i++) {
        CHECK(check_guard_canaries(sums[i], off4, sbytes, post));
        const uint32_t *w = (const uint32_t *)((const uint8_t *)sums[i].contents + off4);
        CHECK(w[3] == 0u && w[11] == 0u);
    }
    CHECK(check_guard_canaries(f_d, off4, 16u * 16u * 8u * 4u, post));
    CHECK(check_guard_canaries(t_f, off4, 16u * 32u * 4u, post));
    CHECK(check_guard_canaries(p_po, off4, 256u * 4u * 4u, post));
    CHECK(check_guard_canaries(l_o, off4, 256u * 4u * 4u, post));
    CHECK(check_guard_canaries(k_xi, off4, 16u * 2u * 8u * 4u, post));
    CHECK(check_guard_canaries(s_in, off4, 16u * 8u * 4u, post));

    // 8 concurrent in-flight CBs exercising scratch-pool MTLSharedEvent recycling
    id<MTLCommandBuffer> cbs[8];
    id<MTLBuffer> out_d[8];
    for (int i = 0; i < 8; i++) {
        out_d[i] = make_shared_buf(dev, 16u * 16u * 8u * 4u, 0u, 0u);
        cbs[i] = [q commandBuffer];
        CHECK(bm_gpu_cosmo_flrw_f32_encode(ctx, (__bridge void *)cbs[i],
                                           (bm_cosmo_buf){(__bridge void *)f_m, off4},
                                           (bm_cosmo_buf){(__bridge void *)f_z, off4},
                                           (bm_cosmo_buf){(__bridge void *)out_d[i], 0u},
                                           (bm_cosmo_buf){NULL, 0u},
                                           (bm_cosmo_buf){NULL, 0u}, &pf) == BM_OK);
        [cbs[i] commit];
    }
    for (int i = 0; i < 8; i++) {
        [cbs[i] waitUntilCompleted];
        CHECK(cbs[i].status == MTLCommandBufferStatusCompleted);
        CHECK(max_rel_err_f32((float *)((uint8_t *)f_d.contents + off4),
                              (float *)out_d[i].contents, 16u * 16u * 8u, 1e-6) < 1e-6);
    }

    bm_gpu_cosmo_free(ctx);
}

static void test_hw_hetero_splits_and_recal(id<MTLDevice> dev,
                                            id<MTLCommandQueue> q)
{
    char msg[256] = {0};
    bm_gpu_cosmo *ctx = NULL;
    CHECK(bm_gpu_cosmo_create((__bridge void *)dev, (__bridge void *)q, BM_COSMO_HETERO, &ctx, msg, sizeof msg) == BM_OK);

    // set_split validation
    CHECK(bm_gpu_cosmo_set_split(NULL, 0.5f) == BM_ERR_ARG);
    CHECK(bm_gpu_cosmo_set_split(ctx, NAN) == BM_ERR_NONFINITE);
    CHECK(bm_gpu_cosmo_set_split(ctx, -0.1f) == BM_ERR_RANGE);
    CHECK(bm_gpu_cosmo_set_split(ctx, 1.0f) == BM_ERR_RANGE);

    // 1. Extreme 0.01 / 0.50 / 0.99 splits on FLRW, Transit, Lensing, P(k), Stellar
    const float splits[3] = {0.01f, 0.50f, 0.99f};
    {
        const uint32_t nm = 256u, nz = 32u;
        bm_cosmo_flrw_params pf = bm_cosmo_flrw_params_default(nm, nz);
        id<MTLBuffer> bm = make_shared_buf(dev, nm * 6u * 4u, 0u, 0u);
        id<MTLBuffer> bz = make_shared_buf(dev, nz * 4u, 0u, 0u);
        id<MTLBuffer> bd = make_shared_buf(dev, nm * nz * 8u * 4u, 0u, 0u);
        fill_flrw_batch((float *)bm.contents, nm, (float *)bz.contents, nz);
        float *ref = (float *)malloc(nm * nz * 8u * 4u);
        CHECK(bm_cpu_cosmo_flrw_f32((float *)bm.contents, (float *)bz.contents, ref, NULL, &pf, NULL) == BM_OK);
        for (int si = 0; si < 3; si++) {
            CHECK(bm_gpu_cosmo_set_split(ctx, splits[si]) == BM_OK);
            bm_cosmo_info inf = {0};
            CHECK(bm_gpu_cosmo_flrw_f32(ctx, (bm_cosmo_buf){(__bridge void *)bm, 0u},
                                        (bm_cosmo_buf){(__bridge void *)bz, 0u},
                                        (bm_cosmo_buf){(__bridge void *)bd, 0u},
                                        (bm_cosmo_buf){NULL, 0u}, &pf, &inf) == BM_OK);
            CHECK(inf.gpu_items > 0u && inf.cpu_items > 0u && inf.gpu_items + inf.cpu_items == nm);
            CHECK(max_rel_err_f32(ref, (float *)bd.contents, (size_t)nm * nz * 8u, 1e-4) < 5e-4);
        }
        // 66-call steady info == NULL recalibration!
        CHECK(bm_gpu_cosmo_set_split(ctx, 0.0f) == BM_OK);
        for (int it = 0; it < 66; it++) {
            CHECK(bm_gpu_cosmo_flrw_f32(ctx, (bm_cosmo_buf){(__bridge void *)bm, 0u},
                                        (bm_cosmo_buf){(__bridge void *)bz, 0u},
                                        (bm_cosmo_buf){(__bridge void *)bd, 0u},
                                        (bm_cosmo_buf){NULL, 0u}, &pf, NULL) == BM_OK);
        }
        CHECK(max_rel_err_f32(ref, (float *)bd.contents, (size_t)nm * nz * 8u, 1e-4) < 5e-4);
        free(ref);
    }

    // 2. Unaligned small prime batch (nm = 7, nz = 5, off = 4u -> no 128B split exists)
    //    MUST gracefully fall back to single-engine without BM_ERR_ARG or false sharing!
    {
        const uint32_t nm = 7u, nz = 5u;
        bm_cosmo_flrw_params pf = bm_cosmo_flrw_params_default(nm, nz);
        id<MTLBuffer> bm = make_shared_buf(dev, nm * 6u * 4u, 4u, 64u);
        id<MTLBuffer> bz = make_shared_buf(dev, nz * 4u, 4u, 64u);
        id<MTLBuffer> bd = make_shared_buf(dev, nm * nz * 8u * 4u, 4u, 64u);
        fill_flrw_batch((float *)((uint8_t *)bm.contents + 4u), nm,
                        (float *)((uint8_t *)bz.contents + 4u), nz);
        CHECK(bm_gpu_cosmo_set_split(ctx, 0.5f) == BM_OK);
        bm_cosmo_info inf = {0};
        CHECK(bm_gpu_cosmo_flrw_f32(ctx, (bm_cosmo_buf){(__bridge void *)bm, 4u},
                                    (bm_cosmo_buf){(__bridge void *)bz, 4u},
                                    (bm_cosmo_buf){(__bridge void *)bd, 4u},
                                    (bm_cosmo_buf){NULL, 0u}, &pf, &inf) == BM_OK);
        CHECK(inf.gpu_items == nm && inf.cpu_items == 0u);
        CHECK(check_guard_canaries(bd, 4u, nm * nz * 8u * 4u, 64u));
    }

    // 3. Audit hardening HW parity: extreme-scale POINT (te=1e20) & NFW (r=ts=1e20),
    //    circular transit RV overflow, pk_cl cl_out overflow, and stellar huge-dt atmosphere
    {
        bm_gpu_cosmo *ctx_g = NULL;
        CHECK(bm_gpu_cosmo_create((__bridge void *)dev, (__bridge void *)q, BM_COSMO_GPU, &ctx_g, msg, sizeof msg) == BM_OK);

        // Extreme POINT (te = 1e20, r = 1e15 -> te^2 / r = 1e25 finite!) & NFW (r = ts = 1e20 -> x = 1)
        float th_ex[4] = {1e15f, 0.0f, 1e20f, 0.0f};
        float ln_ex[16] = {
            0.0f, 0.0f, 0.0f, 1e20f, 0.0f, 0.0f, 0.0f, 0.0f,
            2.0f, 0.0f, 0.0f, 0.25f, 1e20f, 0.0f, 0.0f, 0.0f,
        };
        float ca[4], cl[8];
        bm_cosmo_lensing_params pl_ex = bm_cosmo_lensing_params_default(2u, 2u);
        CHECK(bm_cpu_cosmo_lensing_f32(th_ex, ln_ex, ca, cl, NULL, &pl_ex, NULL) == BM_OK);
        id<MTLBuffer> bt = [dev newBufferWithBytes:th_ex length:sizeof th_ex options:MTLResourceStorageModeShared];
        id<MTLBuffer> bl = [dev newBufferWithBytes:ln_ex length:sizeof ln_ex options:MTLResourceStorageModeShared];
        id<MTLBuffer> ba = make_shared_buf(dev, sizeof ca, 0u, 0u);
        id<MTLBuffer> bo = make_shared_buf(dev, sizeof cl, 0u, 0u);
        CHECK(bm_gpu_cosmo_lensing_f32(ctx_g, (bm_cosmo_buf){(__bridge void *)bt, 0u},
                                       (bm_cosmo_buf){(__bridge void *)bl, 0u},
                                       (bm_cosmo_buf){(__bridge void *)ba, 0u},
                                       (bm_cosmo_buf){(__bridge void *)bo, 0u},
                                       (bm_cosmo_buf){NULL, 0u}, &pl_ex, NULL) == BM_OK);
        CHECK(max_rel_err_f32(ca, (float *)ba.contents, 4u, 1.0) < 1e-4);
        CHECK(max_rel_err_f32(cl, (float *)bo.contents, 8u, 1e-3) < 1e-3);
        // Verify NFW pixel (r = ts = 1e20) has non-zero deflection & convergence!
        CHECK(fabsf(((float *)ba.contents)[2]) > 1e18f && ((float *)bo.contents)[4] > 0.1f);

        // Stellar extreme dt > 88 GPU == CPU parity
        float m_ex[8] = {0.0f, 1.0f, 1.0f, 1.0f, 4.0f, 2.0f, 0.5f, 1.5f};
        float mu_ex[2] = {1e-20f, 1.0f};
        float cs[8], ci[2];
        bm_cosmo_stellar_params ps_ex = bm_cosmo_stellar_params_default(1u, 32u, 2u);
        ps_ex.tau_max = 1e25f;
        CHECK(bm_cpu_cosmo_stellar_f32(m_ex, mu_ex, cs, NULL, ci, &ps_ex, NULL) == BM_OK);
        id<MTLBuffer> bms = [dev newBufferWithBytes:m_ex length:sizeof m_ex options:MTLResourceStorageModeShared];
        id<MTLBuffer> bmu = [dev newBufferWithBytes:mu_ex length:sizeof mu_ex options:MTLResourceStorageModeShared];
        id<MTLBuffer> bso = make_shared_buf(dev, sizeof cs, 0u, 0u);
        id<MTLBuffer> bio = make_shared_buf(dev, sizeof ci, 0u, 0u);
        CHECK(bm_gpu_cosmo_stellar_f32(ctx_g, (bm_cosmo_buf){(__bridge void *)bms, 0u},
                                       (bm_cosmo_buf){(__bridge void *)bmu, 0u},
                                       (bm_cosmo_buf){(__bridge void *)bso, 0u},
                                       (bm_cosmo_buf){NULL, 0u},
                                       (bm_cosmo_buf){(__bridge void *)bio, 0u},
                                       &ps_ex, NULL) == BM_OK);
        CHECK(max_rel_err_f32(ci, (float *)bio.contents, 2u, 1e-4) < 1e-4);

        // PK_CL Limber cl_out overflow on GPU -> BM_ERR_NONFINITE
        float mp[8] = {0.315f, 0.0493f, 0.674f, 0.965f, 0.811f, 2.7255f, 0.0f, 0.685f};
        float kg[16], el[4] = {20.0f, 50.0f, 100.0f, 200.0f};
        float zc[4] = {0.2f, 0.4f, 0.6f, 0.8f};
        float wk[4] = {1e25f, 1e25f, 1e25f, 1e25f};
        for (uint32_t j = 0u; j < 16u; j++) kg[j] = 1e-3f * powf(10.0f, 3.0f * (float)j / 15.0f);
        bm_cosmo_pk_cl_params pp_ex = bm_cosmo_pk_cl_params_default(1u, 16u, 4u, 1u, 4u, 0u);
        id<MTLBuffer> k_m = [dev newBufferWithBytes:mp length:sizeof mp options:MTLResourceStorageModeShared];
        id<MTLBuffer> k_k = [dev newBufferWithBytes:kg length:sizeof kg options:MTLResourceStorageModeShared];
        id<MTLBuffer> k_e = [dev newBufferWithBytes:el length:sizeof el options:MTLResourceStorageModeShared];
        id<MTLBuffer> k_z = [dev newBufferWithBytes:zc length:sizeof zc options:MTLResourceStorageModeShared];
        id<MTLBuffer> k_w = [dev newBufferWithBytes:wk length:sizeof wk options:MTLResourceStorageModeShared];
        id<MTLBuffer> k_p = make_shared_buf(dev, 16u * 4u, 0u, 0u);
        id<MTLBuffer> k_c = make_shared_buf(dev, 4u * 4u, 0u, 0u);
        bm_cosmo_buf nilb = {NULL, 0u};
        CHECK(bm_gpu_cosmo_pk_cl_f32(ctx_g, (bm_cosmo_buf){(__bridge void *)k_m, 0u},
                                     (bm_cosmo_buf){(__bridge void *)k_k, 0u},
                                     (bm_cosmo_buf){(__bridge void *)k_e, 0u},
                                     (bm_cosmo_buf){(__bridge void *)k_z, 0u},
                                     (bm_cosmo_buf){(__bridge void *)k_w, 0u}, nilb,
                                     (bm_cosmo_buf){(__bridge void *)k_p, 0u}, nilb,
                                     (bm_cosmo_buf){(__bridge void *)k_c, 0u}, nilb,
                                     &pp_ex, NULL) == BM_ERR_NONFINITE);

        // PM3D phi_out overflow on GPU -> BM_ERR_NONFINITE
        float pm_i[8 * 4], v_i[8 * 3];
        for (uint32_t i = 0u; i < 8u; i++) {
            pm_i[4u * i + 0u] = (float)i + 0.5f;
            pm_i[4u * i + 1u] = 1.5f;
            pm_i[4u * i + 2u] = 2.5f;
            pm_i[4u * i + 3u] = 1.0f;
            v_i[3u * i + 0u] = v_i[3u * i + 1u] = v_i[3u * i + 2u] = 0.0f;
        }
        bm_cosmo_pm3d_params pmp = bm_cosmo_pm3d_params_default(8u, 8u, 1u, 8.0f, 1e-4f, 2e-4f);
        pmp.omega_m = 1e7f; pmp.omega_de = 0.0f; pmp.h0 = 1e15f;
        id<MTLBuffer> p_pi = [dev newBufferWithBytes:pm_i length:sizeof pm_i options:MTLResourceStorageModeShared];
        id<MTLBuffer> p_vi = [dev newBufferWithBytes:v_i length:sizeof v_i options:MTLResourceStorageModeShared];
        id<MTLBuffer> p_po = make_shared_buf(dev, sizeof pm_i, 0u, 0u);
        id<MTLBuffer> p_vo = make_shared_buf(dev, sizeof v_i, 0u, 0u);
        id<MTLBuffer> p_ph = make_shared_buf(dev, 512u * 4u, 0u, 0u);
        CHECK(bm_gpu_cosmo_pm3d_f32(ctx_g, (bm_cosmo_buf){(__bridge void *)p_pi, 0u},
                                    (bm_cosmo_buf){(__bridge void *)p_vi, 0u},
                                    (bm_cosmo_buf){(__bridge void *)p_po, 0u},
                                    (bm_cosmo_buf){(__bridge void *)p_vo, 0u},
                                    nilb, (bm_cosmo_buf){(__bridge void *)p_ph, 0u},
                                    &pmp, NULL) == BM_ERR_NONFINITE);

        bm_gpu_cosmo_free(ctx_g);
    }

    bm_gpu_cosmo_free(ctx);
}

typedef struct gpu_tsan_arg {
    bm_gpu_cosmo *ctx;
    id<MTLDevice> dev;
    id<MTLCommandQueue> q;
    int role;
    int fails;
} gpu_tsan_arg;

static void *gpu_tsan_worker(void *raw)
{
    @autoreleasepool {
        gpu_tsan_arg *a = (gpu_tsan_arg *)raw;
        const uint32_t nm = 64u, nz = 16u;
        bm_cosmo_flrw_params pf = bm_cosmo_flrw_params_default(nm, nz);
        id<MTLBuffer> bm = make_shared_buf(a->dev, nm * 6u * 4u, 0u, 0u);
        id<MTLBuffer> bz = make_shared_buf(a->dev, nz * 4u, 0u, 0u);
        id<MTLBuffer> bd = make_shared_buf(a->dev, nm * nz * 8u * 4u, 0u, 0u);
        fill_flrw_batch((float *)bm.contents, nm, (float *)bz.contents, nz);
        bm_cosmo_buf b1 = {(__bridge void *)bm, 0u}, b2 = {(__bridge void *)bz, 0u};
        bm_cosmo_buf b3 = {(__bridge void *)bd, 0u}, nilb = {NULL, 0u};

        for (int it = 0; it < 10; it++) {
            if (a->role == 0 || a->role == 1) {
                if (bm_gpu_cosmo_flrw_f32(a->ctx, b1, b2, b3, nilb, &pf, NULL) != BM_OK) {
                    a->fails++;
                }
            } else if (a->role == 2) {
                id<MTLCommandBuffer> cb = [a->q commandBuffer];
                if (bm_gpu_cosmo_flrw_f32_encode(a->ctx, (__bridge void *)cb,
                                                 b1, b2, b3, nilb, nilb, &pf) != BM_OK) {
                    a->fails++;
                } else {
                    [cb commit];
                    [cb waitUntilCompleted];
                    if (cb.status != MTLCommandBufferStatusCompleted) a->fails++;
                }
            } else {
                float sp = (it & 1) ? 0.5f : 0.0f;
                if (bm_gpu_cosmo_set_split(a->ctx, sp) != BM_OK) a->fails++;
                if (bm_gpu_cosmo_flrw_f32(a->ctx, b1, b2, b3, nilb, &pf, NULL) != BM_OK) {
                    a->fails++;
                }
            }
        }
    }
    return NULL;
}

static void test_hw_gpu_tsan_stress(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    char msg[256] = {0};
    bm_gpu_cosmo *ctx = NULL;
    CHECK(bm_gpu_cosmo_create((__bridge void *)dev, (__bridge void *)q, BM_COSMO_HETERO, &ctx, msg, sizeof msg) == BM_OK);
    pthread_t th[4];
    gpu_tsan_arg args[4];
    for (int i = 0; i < 4; i++) {
        args[i].ctx = ctx; args[i].dev = dev; args[i].q = q;
        args[i].role = i; args[i].fails = 0;
        CHECK(pthread_create(&th[i], NULL, gpu_tsan_worker, &args[i]) == 0);
    }
    for (int i = 0; i < 4; i++) {
        pthread_join(th[i], NULL);
        CHECK(args[i].fails == 0);
    }
    bm_gpu_cosmo_free(ctx);
}

int main(int argc, char **argv)
{
    @autoreleasepool {
        int do_hw = (argc > 1 && strcmp(argv[1], "hw") == 0);
        if (!do_hw) {
            test_validation();
            test_flrw_physics();
            test_transit_physics();
            test_pm3d_physics();
            test_lensing_physics();
            test_pk_cl_physics();
            test_stellar_physics();
            test_cpu_tsan();
        } else {
            id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
            if (dev == nil) {
                fprintf(stderr, "test_cosmo(hw): no Metal device\n");
                return 77;
            }
            id<MTLCommandQueue> q = [dev newCommandQueue];
            CHECK(q != nil);
            test_hw_parity_all_six(dev, q);
            test_hw_range_and_private_matrix(dev, q);
            test_hw_single_cb_compose_and_concurrency(dev, q);
            test_hw_hetero_splits_and_recal(dev, q);
            test_hw_gpu_tsan_stress(dev, q);
        }
        if (g_failures > 0) {
            fprintf(stderr, "test_cosmo(%s): %d failure(s)\n",
                    do_hw ? "hw" : "cpu", g_failures);
            return 1;
        }
        printf("test_cosmo(%s): PASS\n", do_hw ? "hw" : "cpu");
        return 0;
    }
}
