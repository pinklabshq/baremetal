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

#include <baremetal/porous.h>

#define TP_PI 3.14159265358979323846264338327950288

static int g_fails = 0;

#define CHECK(cond, ...)                                                       \
    do {                                                                       \
        if (!(cond)) {                                                         \
            fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__);               \
            fprintf(stderr, __VA_ARGS__);                                      \
            fprintf(stderr, "\n");                                             \
            g_fails++;                                                         \
        }                                                                      \
    } while (0)

static uint64_t rng_next(uint64_t *s)
{
    uint64_t x = *s;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    *s = x;
    return x * 2685821657736338717ull;
}

static double rng_u01(uint64_t *s)
{
    return (double)(rng_next(s) >> 11) * (1.0 / 9007199254740992.0);
}

static double rel_l2(const float *a, const float *b, size_t n)
{
    double num = 0.0, den = 0.0;
    for (size_t i = 0u; i < n; i++) {
        if (!isfinite(a[i]) || !isfinite(b[i])) return INFINITY;
        const double d = (double)a[i] - (double)b[i];
        num += d * d;
        den += (double)b[i] * (double)b[i];
    }
    return den > 1e-24 ? sqrt(num / den) : sqrt(num);
}

static double max_abs_diff(const float *a, const float *b, size_t n)
{
    double mx = 0.0;
    for (size_t i = 0u; i < n; i++) {
        if (!isfinite(a[i]) || !isfinite(b[i])) return INFINITY;
        const double d = fabs((double)a[i] - (double)b[i]);
        if (d > mx) mx = d;
    }
    return mx;
}

// ---------------------------------------------------------------------------
// 1. Descriptor & Data Validation (Strict NONFINITE > RANGE > ARG)
// ---------------------------------------------------------------------------

static void test_validation(void)
{
    bm_porous_params pr = {0u, 0u};
    CHECK(bm_porous_params_check(NULL) == BM_OK, "NULL params");
    CHECK(bm_porous_params_check(&pr) == BM_OK, "default params");
    pr.flags = 1u;
    CHECK(bm_porous_params_check(&pr) == BM_ERR_ARG, "bad param flags");
    pr.flags = 0u;
    pr.threads = BM_POROUS_MAX_THREADS + 1u;
    CHECK(bm_porous_params_check(&pr) == BM_ERR_RANGE, "bad param threads");

    // 1. Darcy3D
    bm_porous_darcy3d_desc dd =
        bm_porous_darcy3d_desc_default(1u, 4u, 4u, 4u, BM_POROUS_DARCY_DIRICHLET_X);
    CHECK(bm_porous_darcy3d_desc_check(NULL) == BM_ERR_ARG, "darcy NULL");
    CHECK(bm_porous_darcy3d_desc_check(&dd) == BM_OK, "darcy valid");
    dd.mu = -1.0f;
    dd.dx = NAN;
    CHECK(bm_porous_darcy3d_desc_check(&dd) == BM_ERR_NONFINITE,
          "darcy desc NONFINITE > RANGE");
    dd.dx = 1.0f;
    CHECK(bm_porous_darcy3d_desc_check(&dd) == BM_ERR_RANGE, "darcy desc RANGE");
    dd.mu = 1.0f;
    float dperm[64], drhs[64], dpout[64];
    for (int i = 0; i < 64; i++) { dperm[i] = 1.0f; drhs[i] = 0.0f; }
    dperm[0] = -1.0f; // RANGE
    drhs[63] = NAN;   // NONFINITE (must win!)
    CHECK(bm_cpu_porous_darcy3d_f32(&dd, dperm, drhs, NULL, NULL, dpout, NULL,
                                    NULL, NULL, NULL, NULL) == BM_ERR_NONFINITE,
          "darcy data NONFINITE > RANGE");
    drhs[63] = 0.0f;
    CHECK(bm_cpu_porous_darcy3d_f32(&dd, dperm, drhs, NULL, NULL, dpout, NULL,
                                    NULL, NULL, NULL, NULL) == BM_ERR_RANGE,
          "darcy data RANGE");
    dperm[0] = 1.0f;
    CHECK(bm_cpu_porous_darcy3d_f32(&dd, dperm, drhs, NULL, NULL, dperm, NULL,
                                    NULL, NULL, NULL, NULL) == BM_ERR_ARG,
          "darcy overlap");

    // 2. IMPES
    bm_porous_impes_desc id =
        bm_porous_impes_desc_default(1u, 4u, 4u, 2u, BM_POROUS_IMPES_FLUX_X);
    CHECK(bm_porous_impes_desc_check(&id) == BM_OK, "impes valid");
    id.swr = 0.6f; id.sor = 0.5f; id.dt = INFINITY;
    CHECK(bm_porous_impes_desc_check(&id) == BM_ERR_NONFINITE,
          "impes desc NONFINITE > RANGE");
    id.dt = 0.05f;
    CHECK(bm_porous_impes_desc_check(&id) == BM_ERR_RANGE, "impes desc RANGE");
    id.swr = 0.2f; id.sor = 0.2f;
    float ipm[16], iphi[16], isw[16], ipo[16], iswo[16];
    for (int i = 0; i < 16; i++) { ipm[i] = 1.0f; iphi[i] = 0.25f; isw[i] = 0.2f; }
    iphi[0] = 1.5f; isw[15] = NAN;
    CHECK(bm_cpu_porous_impes_f32(&id, ipm, iphi, isw, NULL, ipo, iswo, NULL,
                                  NULL) == BM_ERR_NONFINITE,
          "impes data NONFINITE > RANGE");
    isw[15] = 0.2f;
    CHECK(bm_cpu_porous_impes_f32(&id, ipm, iphi, isw, NULL, ipo, iswo, NULL,
                                  NULL) == BM_ERR_RANGE,
          "impes data RANGE");

    // 3. Biot
    bm_porous_biot_desc bd =
        bm_porous_biot_desc_default(1u, 4u, 4u, 2u, BM_POROUS_BIOT_CONSOLIDATION);
    CHECK(bm_porous_biot_desc_check(&bd) == BM_OK, "biot valid");
    bd.lame_mu = -1.0f; bd.alpha = NAN;
    CHECK(bm_porous_biot_desc_check(&bd) == BM_ERR_NONFINITE,
          "biot desc NONFINITE > RANGE");
    bd.alpha = 1.0f;
    CHECK(bm_porous_biot_desc_check(&bd) == BM_ERR_RANGE, "biot desc RANGE");

    // 4. Dual-porosity
    bm_porous_dual_poro_desc pd =
        bm_porous_dual_poro_desc_default(2u, 1u, 8u, 2u, BM_POROUS_DP_NEUMANN);
    CHECK(bm_porous_dual_poro_desc_check(&pd) == BM_OK, "dp valid");
    pd.theta = 0.2f; pd.sigma = NAN;
    CHECK(bm_porous_dual_poro_desc_check(&pd) == BM_ERR_NONFINITE,
          "dp desc NONFINITE > RANGE");
    pd.sigma = 0.25f;
    CHECK(bm_porous_dual_poro_desc_check(&pd) == BM_ERR_RANGE, "dp desc RANGE");
    pd.theta = 0.5f;
    float dpf[16], dpm[16], dkf[16], dsf[16], dsm[16], dpfo[16], dpmo[16];
    for (int i = 0; i < 16; i++) {
        dpf[i] = 1.0f; dpm[i] = 0.0f; dkf[i] = 1.0f; dsf[i] = 0.1f; dsm[i] = 1.0f;
    }
    dkf[0] = 0.0f; dpm[15] = NAN;
    CHECK(bm_cpu_porous_dual_poro_f32(&pd, dpf, dpm, dkf, dsf, dsm, NULL, dpfo,
                                      dpmo, NULL, NULL) == BM_ERR_NONFINITE,
          "dp data NONFINITE > RANGE");
    dpm[15] = 0.0f;
    CHECK(bm_cpu_porous_dual_poro_f32(&pd, dpf, dpm, dkf, dsf, dsm, NULL, dpfo,
                                      dpmo, NULL, NULL) == BM_ERR_RANGE,
          "dp data RANGE");

    // 5. Transport
    bm_porous_transport_desc td = bm_porous_transport_desc_default(
        4u, 4u, 4u, 2u, BM_POROUS_TVD_VAN_LEER, BM_POROUS_SORP_LINEAR,
        BM_POROUS_TRANS_CLOSED);
    CHECK(bm_porous_transport_desc_check(&td) == BM_OK, "trans valid");
    td.decay_lambda = -1.0f; td.vx0 = NAN;
    CHECK(bm_porous_transport_desc_check(&td) == BM_ERR_NONFINITE,
          "trans desc NONFINITE > RANGE");
    td.vx0 = 1.0f;
    CHECK(bm_porous_transport_desc_check(&td) == BM_ERR_RANGE, "trans desc RANGE");
    td.decay_lambda = 0.0f;
    float tc[64], tco[64];
    for (int i = 0; i < 64; i++) tc[i] = 1.0f;
    tc[0] = -0.5f; tc[63] = NAN;
    CHECK(bm_cpu_porous_transport_f32(&td, tc, NULL, NULL, NULL, NULL, tco,
                                      NULL, NULL) == BM_ERR_NONFINITE,
          "trans data NONFINITE > RANGE");
    tc[63] = 1.0f;
    CHECK(bm_cpu_porous_transport_f32(&td, tc, NULL, NULL, NULL, NULL, tco,
                                      NULL, NULL) == BM_ERR_RANGE,
          "trans data RANGE");

    // 6. ES-MDA
    bm_porous_esmda_desc ed = bm_porous_esmda_desc_default(
        1u, 8u, 16u, 4u, 2u, BM_POROUS_ESMDA_PEACEMAN);
    CHECK(bm_porous_esmda_desc_check(&ed) == BM_OK, "esmda valid");
    ed.mu = -1.0f; ed.k_ref = NAN;
    CHECK(bm_porous_esmda_desc_check(&ed) == BM_ERR_NONFINITE,
          "esmda desc NONFINITE > RANGE");
    ed.k_ref = 1.0f;
    CHECK(bm_porous_esmda_desc_check(&ed) == BM_ERR_RANGE, "esmda desc RANGE");
    ed.mu = 1.0f;
    float em[128], edo[4], estd[4], ewg[28], emo[128];
    uint32_t ewc[4] = {0u, 1u, 2u, 3u};
    for (int i = 0; i < 128; i++) em[i] = 0.1f * (float)(i & 7);
    for (int i = 0; i < 4; i++) {
        edo[i] = 1.0f; estd[i] = 0.2f;
        ewg[i * 7 + 0] = 10.0f; ewg[i * 7 + 1] = 10.0f; ewg[i * 7 + 2] = 5.0f;
        ewg[i * 7 + 3] = 1.0f; ewg[i * 7 + 4] = 0.1f; ewg[i * 7 + 5] = 0.0f;
        ewg[i * 7 + 6] = 1.0f;
    }
    estd[0] = -0.1f; // RANGE
    ewg[27] = NAN;   // NONFINITE (must win!)
    CHECK(bm_cpu_porous_esmda_f32(&ed, em, edo, estd, NULL, ewc, ewg, NULL, emo,
                                  NULL, NULL, NULL, NULL, NULL) ==
              BM_ERR_NONFINITE,
          "esmda data NONFINITE > RANGE");
    ewg[27] = 1.0f;
    CHECK(bm_cpu_porous_esmda_f32(&ed, em, edo, estd, NULL, ewc, ewg, NULL, emo,
                                  NULL, NULL, NULL, NULL, NULL) == BM_ERR_RANGE,
          "esmda data RANGE");
}

// ---------------------------------------------------------------------------
// 2. Pillar 1 Proofs: Linear Patch, Harmonic Series, Peaceman Radial, SI Scale
// ---------------------------------------------------------------------------

static void test_darcy3d_proofs(void)
{
    // A. Exact Linear Patch Test
    const uint32_t nx = 16u, ny = 8u, nz = 4u;
    const size_t n = (size_t)nx * ny * nz;
    bm_porous_darcy3d_desc d =
        bm_porous_darcy3d_desc_default(1u, nz, ny, nx, BM_POROUS_DARCY_DIRICHLET_X);
    d.p_left = 10.0f; d.p_right = 2.0f; d.mu = 1.5f; d.dx = 2.0f; d.dy = 3.0f;
    d.dz = 4.0f; d.tol = 1e-7f;
    float *perm = (float *)malloc(n * sizeof(float));
    float *rhs = (float *)calloc(n, sizeof(float));
    float *pout = (float *)malloc(n * sizeof(float));
    float *ux = (float *)malloc((size_t)nz * ny * (nx + 1u) * sizeof(float));
    float *uy = (float *)malloc((size_t)nz * (ny + 1u) * nx * sizeof(float));
    float *uz = (float *)malloc((size_t)(nz + 1u) * ny * nx * sizeof(float));
    for (size_t i = 0u; i < n; i++) perm[i] = 3.0f;

    bm_porous_info info;
    CHECK(bm_cpu_porous_darcy3d_f32(&d, perm, rhs, NULL, NULL, pout, ux, uy, uz,
                                    NULL, &info) == BM_OK,
          "darcy linear patch");
    CHECK(info.rel_residual < 1e-5, "darcy patch rel_res=%g", info.rel_residual);
    CHECK(info.max_div_err < 1e-5, "darcy patch div_err=%g", info.max_div_err);
    double max_pe = 0.0;
    for (uint32_t k = 0u; k < nz; k++) {
        for (uint32_t j = 0u; j < ny; j++) {
            for (uint32_t i = 0u; i < nx; i++) {
                const double exact =
                    10.0 + (2.0 - 10.0) * ((double)i + 0.5) / (double)nx;
                const double err =
                    fabs((double)pout[((size_t)k * ny + j) * nx + i] - exact);
                if (err > max_pe) max_pe = err;
            }
        }
    }
    CHECK(max_pe / 10.0 < 1e-5, "darcy linear patch rel_pe=%g", max_pe / 10.0);
    const double ux_exact = -(3.0 / 1.5) * (2.0 - 10.0) / ((double)nx * 2.0);
    double max_ue = 0.0;
    for (size_t q = 0u; q < (size_t)nz * ny * (nx + 1u); q++) {
        const double err = fabs((double)ux[q] - ux_exact);
        if (err > max_ue) max_ue = err;
    }
    CHECK(max_ue / fabs(ux_exact) < 5e-5, "darcy linear patch ux rel=%g",
          max_ue / fabs(ux_exact));
    CHECK(fabs(info.eff_perm_x - 3.0) / 3.0 < 5e-5, "darcy patch keff=%g",
          info.eff_perm_x);

    // B. Exact 1D Layered Series-Permeability Proof: K_eff = 2*K1*K2 / (K1+K2)
    const double k1 = 1.0, k2 = 9.0, k_harm_exact = 2.0 * k1 * k2 / (k1 + k2);
    for (uint32_t k = 0u; k < nz; k++) {
        for (uint32_t j = 0u; j < ny; j++) {
            for (uint32_t i = 0u; i < nx; i++) {
                perm[((size_t)k * ny + j) * nx + i] =
                    (i < nx / 2u) ? (float)k1 : (float)k2;
            }
        }
    }
    CHECK(bm_cpu_porous_darcy3d_f32(&d, perm, rhs, NULL, NULL, pout, ux, uy, uz,
                                    NULL, &info) == BM_OK,
          "darcy layered");
    CHECK(info.rel_residual < 1e-5 && info.max_div_err < 1e-5,
          "darcy layered res=%g div=%g", info.rel_residual, info.max_div_err);
    CHECK(fabs(info.eff_perm_x - k_harm_exact) / k_harm_exact < 5e-5,
          "darcy layered keff=%g want=%g", info.eff_perm_x, k_harm_exact);

    // C. Extreme SI Permeability Scale (K = 1e-15 m^2, mu = 1e-3 Pa*s)
    d.mu = 1e-3f;
    for (size_t i = 0u; i < n; i++) perm[i] = 1e-15f;
    CHECK(bm_cpu_porous_darcy3d_f32(&d, perm, rhs, NULL, NULL, pout, ux, NULL,
                                    NULL, NULL, &info) == BM_OK,
          "darcy SI scale");
    CHECK(info.rel_residual < 1e-5, "darcy SI res=%g", info.rel_residual);
    CHECK(fabs(info.eff_perm_x - 1e-15) / 1e-15 < 1e-4, "darcy SI keff=%g",
          info.eff_perm_x);

    free(perm); free(rhs); free(pout); free(ux); free(uy); free(uz);

    // D. Exact Peaceman Radial Drawdown Proof
    const uint32_t rnx = 33u, rny = 33u;
    const size_t rn = (size_t)rnx * rny;
    bm_porous_darcy3d_desc rd = bm_porous_darcy3d_desc_default(
        1u, 1u, rny, rnx, BM_POROUS_DARCY_DIRICHLET_ALL);
    rd.dx = 10.0f; rd.dy = 10.0f; rd.dz = 1.0f; rd.mu = 1.0f;
    rd.p_left = 100.0f; rd.p_right = 100.0f; rd.tol = 1e-6f;
    float *rperm = (float *)malloc(rn * sizeof(float));
    float *rrhs = (float *)calloc(rn, sizeof(float));
    float *rwi = (float *)calloc(rn, sizeof(float));
    float *rwb = (float *)calloc(rn, sizeof(float));
    float *rp = (float *)malloc(rn * sizeof(float));
    for (size_t i = 0u; i < rn; i++) rperm[i] = 2.0f;
    const double rw = 0.1;
    const double r0_pm = 0.28 * sqrt(2.0) * 10.0 / 2.0; // 0.1979899 * dx
    const double j_well = (2.0 * TP_PI * 2.0 * 1.0) / (1.0 * log(r0_pm / rw));
    const size_t mid = (size_t)16u * rnx + 16u;
    rwi[mid] = (float)(j_well / (10.0 * 10.0 * 1.0));
    rwb[mid] = 50.0f;
    CHECK(bm_cpu_porous_darcy3d_f32(&rd, rperm, rrhs, rwi, rwb, rp, NULL, NULL,
                                    NULL, NULL, &info) == BM_OK,
          "darcy peaceman");
    CHECK(info.rel_residual < 1e-5 && info.max_div_err < 1e-5,
          "darcy peaceman res=%g div=%g", info.rel_residual, info.max_div_err);
    const double qw_sim = j_well * ((double)rp[mid] - 50.0);
    // Equivalent drainage radius of a square L x L with constant boundary p_e:
    // r_e = 0.540 * L (Peaceman / Muskat shape factor for square drainage).
    const double re_sq = 0.540 * ((double)rnx * 10.0);
    const double qw_exact =
        (2.0 * TP_PI * 2.0 * 1.0 * (100.0 - 50.0)) / (1.0 * log(re_sq / rw));
    const double rel_q = fabs(qw_sim - qw_exact) / qw_exact;
    CHECK(rel_q < 0.02, "darcy peaceman qw=%g exact=%g rel=%g", qw_sim, qw_exact,
          rel_q);

    // E. 1T == 10T parity on 3D heterogeneous grid
    const uint32_t hx = 24u, hy = 20u, hz = 12u;
    const size_t hn = (size_t)hx * hy * hz;
    bm_porous_darcy3d_desc hd =
        bm_porous_darcy3d_desc_default(1u, hz, hy, hx, BM_POROUS_DARCY_DIRICHLET_X);
    float *hperm = (float *)malloc(hn * sizeof(float));
    float *hrhs = (float *)malloc(hn * sizeof(float));
    float *hp1 = (float *)malloc(hn * sizeof(float));
    float *hp10 = (float *)malloc(hn * sizeof(float));
    uint64_t seed = 17701ull;
    for (size_t i = 0u; i < hn; i++) {
        hperm[i] = (float)exp(4.0 * (rng_u01(&seed) - 0.5)); // ~55x contrast
        hrhs[i] = (float)(0.05 * (rng_u01(&seed) - 0.5));
    }
    bm_porous_params t1 = {1u, 0u}, t10 = {10u, 0u};
    CHECK(bm_cpu_porous_darcy3d_f32(&hd, hperm, hrhs, NULL, NULL, hp1, NULL,
                                    NULL, NULL, &t1, NULL) == BM_OK,
          "darcy 1T");
    CHECK(bm_cpu_porous_darcy3d_f32(&hd, hperm, hrhs, NULL, NULL, hp10, NULL,
                                    NULL, NULL, &t10, NULL) == BM_OK,
          "darcy 10T");
    CHECK(rel_l2(hp10, hp1, hn) < 1e-5, "darcy 1T vs 10T rel=%g",
          rel_l2(hp10, hp1, hn));

    free(rperm); free(rrhs); free(rwi); free(rwb); free(rp);
    free(hperm); free(hrhs); free(hp1); free(hp10);
}

// ---------------------------------------------------------------------------
// 3. Pillar 2 Proofs: Welge Buckley-Leverett Shock, Boundedness, Mass Balance
// ---------------------------------------------------------------------------

static void test_impes_proofs(void)
{
    const uint32_t nx = 512u;
    bm_porous_impes_desc d =
        bm_porous_impes_desc_default(1u, 1u, nx, 600u, BM_POROUS_IMPES_FLUX_X);
    d.dx = 0.5f; d.dy = 1.0f; d.dz = 1.0f;
    d.dt = 0.125f; d.n_substeps = 4u; d.p_iters = 32u; d.p_tol = 1e-6f;
    d.mu_w = 1.0f; d.mu_o = 2.0f;
    d.swr = 0.2f; d.sor = 0.2f; d.nw = 2.0f; d.no = 2.0f;
    d.pc_entry = 0.0f; d.u_inj = 0.25f; d.p_out = 0.0f;

    float *perm = (float *)malloc(nx * sizeof(float));
    float *phi = (float *)malloc(nx * sizeof(float));
    float *swi = (float *)malloc(nx * sizeof(float));
    float *po = (float *)malloc(nx * sizeof(float));
    float *swo = (float *)malloc(nx * sizeof(float));
    for (uint32_t i = 0u; i < nx; i++) {
        perm[i] = 1.0f; phi[i] = 0.25f; swi[i] = d.swr;
    }

    bm_porous_info info;
    CHECK(bm_cpu_porous_impes_f32(&d, perm, phi, swi, NULL, po, swo, NULL,
                                  &info) == BM_OK,
          "impes buckley-leverett");

    // 1. Strict physical saturation bounds
    CHECK(info.min_sw >= d.swr - 1e-6 && info.max_sw <= 1.0 - d.sor + 1e-6,
          "impes bounds min=%g max=%g", info.min_sw, info.max_sw);

    // 2. Exact total water volume conservation
    const double dw = info.water_vol_final - info.water_vol_init;
    const double mass_rel =
        fabs(dw - info.water_vol_net_flux) / fabs(info.water_vol_net_flux);
    CHECK(mass_rel < 1e-5, "impes mass conservation rel=%g (dw=%g flux=%g)",
          mass_rel, dw, info.water_vol_net_flux);

    // 3. Exact Welge shock-front position for quadratic Corey (nw=no=2, M=mu_o/mu_w=2):
    //    Se_f = sqrt(1 / (1 + M)) = sqrt(1/3), Sw_f = swr + span * Se_f
    //    f_w(Se) = (M*Se^2) / (M*Se^2 + (1-Se)^2)
    //    Shock speed v_s = (u_inj / phi) * (f_w(Se_f) / (Sw_f - swr))
    const double m_rat = (double)d.mu_o / (double)d.mu_w;
    const double se_f = sqrt(1.0 / (1.0 + m_rat));
    const double span = 1.0 - d.swr - d.sor;
    const double sw_f = d.swr + span * se_f;
    const double fw_f =
        (m_rat * se_f * se_f) / (m_rat * se_f * se_f + (1.0 - se_f) * (1.0 - se_f));
    const double t_end = (double)d.n_steps * (double)d.dt;
    const double xs_exact = ((double)d.u_inj / 0.25) * (fw_f / (sw_f - d.swr)) * t_end;
    // Locate numerical shock midpoint where Sw crosses 0.5*(swr + sw_f)
    const double sw_mid = 0.5 * (d.swr + sw_f);
    double xs_sim = 0.0;
    for (uint32_t i = 0u; i + 1u < nx; i++) {
        if (swo[i] >= sw_mid && swo[i + 1u] <= sw_mid) {
            const double frac = (swo[i] - sw_mid) / (swo[i] - swo[i + 1u]);
            xs_sim = ((double)i + 0.5 + frac) * d.dx;
            break;
        }
    }
    const double shock_rel = fabs(xs_sim - xs_exact) / xs_exact;
    CHECK(shock_rel < 0.01, "impes welge shock xs_sim=%g exact=%g rel=%g",
          xs_sim, xs_exact, shock_rel);
    // Ahead of shock must remain at initial Swr
    CHECK(fabs((double)swo[nx - 1u] - d.swr) < 1e-5,
          "impes ahead of shock sw=%g", swo[nx - 1u]);

    free(perm); free(phi); free(swi); free(po); free(swo);
}

// ---------------------------------------------------------------------------
// 4. Pillar 3 Proofs: Skempton Undrained Jump & Exact 1D Terzaghi Fourier Series
// ---------------------------------------------------------------------------

static void test_biot_proofs(void)
{
    // A. Exact Undrained Skempton B Pressure Jump
    const uint32_t nx = 4u, ny = 32u;
    const size_t n = (size_t)nx * ny;
    bm_porous_biot_desc ud =
        bm_porous_biot_desc_default(1u, ny, nx, 1u, BM_POROUS_BIOT_UNDRAINED);
    ud.dx = 0.25f; ud.dy = 0.25f; ud.dt = 0.01f;
    ud.lame_lambda = 2.0f; ud.lame_mu = 1.5f; ud.alpha = 0.85f; ud.biot_m = 6.0f;
    ud.kappa = 0.0f; ud.sigma_top = 10.0f; ud.n_fs_iters = 4u; ud.lin_iters = 32u;
    float *pi = (float *)calloc(n, sizeof(float));
    float *uo = (float *)malloc(2u * n * sizeof(float));
    float *po = (float *)malloc(n * sizeof(float));
    float *ts = (float *)malloc(3u * n * sizeof(float));
    float *es = (float *)malloc(3u * n * sizeof(float));
    bm_porous_info info;
    CHECK(bm_cpu_porous_biot_f32(&ud, pi, NULL, NULL, NULL, uo, po, ts, es,
                                 NULL, &info) == BM_OK,
          "biot undrained skempton");
    const double h_mod = 2.0 + 2.0 * 1.5;
    const double b1d = (0.85 * 6.0) / (h_mod + 0.85 * 0.85 * 6.0);
    const double p_skempton = b1d * 10.0;
    const double sett_exact = (10.0 * (double)ny * 0.25) / (h_mod + 0.85 * 0.85 * 6.0);
    double max_pe = 0.0, max_se = 0.0, max_ee = 0.0;
    for (size_t i = 0u; i < n; i++) {
        const double ep = fabs((double)po[i] - p_skempton);
        const double et = fabs((double)ts[n + i] - (-10.0));
        const double ee = fabs((double)es[n + i] - (-10.0 + 0.85 * p_skempton));
        if (ep > max_pe) max_pe = ep;
        if (et > max_se) max_se = et;
        if (ee > max_ee) max_ee = ee;
    }
    CHECK(max_pe / p_skempton < 1e-5, "biot skempton p err=%g", max_pe);
    CHECK(max_se / 10.0 < 1e-5, "biot skempton tot_syy err=%g", max_se);
    CHECK(max_ee / 10.0 < 1e-5, "biot skempton eff_syy err=%g", max_ee);
    CHECK(fabs(info.surface_settlement - sett_exact) / sett_exact < 1e-5,
          "biot skempton settlement=%g want=%g", info.surface_settlement,
          sett_exact);
    free(pi); free(uo); free(po); free(ts); free(es);

    // B. Exact Analytical 1D Terzaghi Consolidation Fourier Series
    const uint32_t tny = 64u;
    const double ly = 1.0;
    const double dy = ly / (double)tny;
    const double lam = 1.0, mu = 1.0, alpha = 0.9, bm = 4.0, kap = 0.05;
    const double hm = lam + 2.0 * mu;
    const double cv = (kap * hm * bm) / (hm + alpha * alpha * bm);
    const double p0_t = ((alpha * bm) / (hm + alpha * alpha * bm)) * 5.0;
    const double t_target = 0.25 * ly * ly / cv;
    const uint32_t nsteps = 1200u;

    bm_porous_biot_desc td =
        bm_porous_biot_desc_default(1u, tny, 1u, nsteps, BM_POROUS_BIOT_CONSOLIDATION);
    td.dx = (float)dy; td.dy = (float)dy; td.dt = (float)(t_target / (double)nsteps);
    td.lame_lambda = (float)lam; td.lame_mu = (float)mu;
    td.alpha = (float)alpha; td.biot_m = (float)bm; td.kappa = (float)kap;
    td.sigma_top = 5.0f; td.p_top = 0.0f; td.n_fs_iters = 3u; td.lin_iters = 24u;
    td.tol = 1e-6f;
    float *tpi = (float *)calloc(tny, sizeof(float));
    float *tuo = (float *)malloc(2u * tny * sizeof(float));
    float *tpo = (float *)malloc(tny * sizeof(float));
    CHECK(bm_cpu_porous_biot_f32(&td, tpi, NULL, NULL, NULL, tuo, tpo, NULL,
                                 NULL, NULL, &info) == BM_OK,
          "biot terzaghi");
    const double t_sim = (double)nsteps * (double)td.dt;
    double l2_num = 0.0, l2_den = 0.0;
    for (uint32_t j = 0u; j < tny; j++) {
        const double y = ((double)j + 0.5) * dy;
        double pe = 0.0;
        for (int m = 0; m < 100; m++) {
            const double km = (double)(2 * m + 1) * TP_PI / (2.0 * ly);
            const double sgn = (m & 1) ? -1.0 : 1.0;
            pe += (4.0 / ((double)(2 * m + 1) * TP_PI)) * sgn * cos(km * y) *
                  exp(-cv * km * km * t_sim);
        }
        pe *= p0_t;
        const double diff = (double)tpo[j] - pe;
        l2_num += diff * diff;
        l2_den += pe * pe;
    }
    const double p_rel = sqrt(l2_num / l2_den);
    double sum_s = 0.0;
    for (int m = 0; m < 100; m++) {
        const double km = (double)(2 * m + 1) * TP_PI / (2.0 * ly);
        sum_s += (8.0 / ((double)(2 * m + 1) * (double)(2 * m + 1) * TP_PI * TP_PI)) *
                 exp(-cv * km * km * t_sim);
    }
    const double sett_terz =
        (5.0 * ly / hm) * (1.0 - (alpha * p0_t / 5.0) * sum_s);
    const double s_rel = fabs(info.surface_settlement - sett_terz) / sett_terz;
    CHECK(p_rel < 5e-4, "biot terzaghi p rel=%g", p_rel);
    CHECK(s_rel < 5e-4, "biot terzaghi sett rel=%g (sim=%g exact=%g)", s_rel,
          info.surface_settlement, sett_terz);
    free(tpi); free(tuo); free(tpo);
}

// ---------------------------------------------------------------------------
// 5. Pillar 4 Proofs: Exponential Exchange, Mass Conservation, Zero-Transfer, Two-Slope
// ---------------------------------------------------------------------------

static void test_dual_poro_proofs(void)
{
    // A. Exact Zero-Gradient Exponential Exchange & Global Mass Conservation
    const uint32_t B = 8u, nx = 64u, nsteps = 100u;
    const size_t tot = (size_t)B * nx;
    bm_porous_dual_poro_desc d =
        bm_porous_dual_poro_desc_default(B, 1u, nx, nsteps, BM_POROUS_DP_NEUMANN);
    d.dt = 0.01f; d.theta = 0.5f; d.mu = 1.0f; d.sigma = 0.5f; d.km = 0.2f;
    float *pfi = (float *)malloc(tot * sizeof(float));
    float *pmi = (float *)malloc(tot * sizeof(float));
    float *kf = (float *)malloc(tot * sizeof(float));
    float *sf = (float *)malloc(tot * sizeof(float));
    float *sm = (float *)malloc(tot * sizeof(float));
    float *pfo = (float *)malloc(tot * sizeof(float));
    float *pmo = (float *)malloc(tot * sizeof(float));
    for (size_t i = 0u; i < tot; i++) {
        pfi[i] = 10.0f; pmi[i] = 2.0f; kf[i] = 5.0f; sf[i] = 0.2f; sm[i] = 0.8f;
    }
    bm_porous_info info;
    CHECK(bm_cpu_porous_dual_poro_f32(&d, pfi, pmi, kf, sf, sm, NULL, pfo, pmo,
                                      NULL, &info) == BM_OK,
          "dp exp exchange");
    const double gam = 0.5 * 0.2 / 1.0;
    const double lam = gam * (1.0 / 0.2 + 1.0 / 0.8);
    const double dp_exact = (10.0 - 2.0) * exp(-lam * (double)nsteps * d.dt);
    const double mass_init = (double)tot * (0.2 * 10.0 + 0.8 * 2.0);
    CHECK(fabs(info.mean_dp_fm - dp_exact) / dp_exact < 1e-5,
          "dp exp exchange dp=%g want=%g", info.mean_dp_fm, dp_exact);
    CHECK(fabs(info.total_fluid_mass - mass_init) / mass_init < 1e-5,
          "dp mass conservation got=%g want=%g", info.total_fluid_mass, mass_init);

    // B. Exact Zero-Transfer (sigma == 0) Decoupling
    d.sigma = 0.0f;
    for (uint32_t b = 0u; b < B; b++) {
        for (uint32_t i = 0u; i < nx; i++) {
            pfi[b * nx + i] = 1.0f + 0.1f * (float)i;
            pmi[b * nx + i] = 3.5f + 0.05f * (float)b;
        }
    }
    CHECK(bm_cpu_porous_dual_poro_f32(&d, pfi, pmi, kf, sf, sm, NULL, pfo, pmo,
                                      NULL, NULL) == BM_OK,
          "dp sigma=0");
    CHECK(max_abs_diff(pmo, pmi, tot) == 0.0, "dp sigma=0 exact pm unchanged");

    // C. Two-Slope Warren-Root Drawdown Signature (omega = 0.05)
    bm_porous_dual_poro_desc wd = bm_porous_dual_poro_desc_default(
        1u, 1u, 128u, 1u, BM_POROUS_DP_NEUMANN);
    wd.dt = 0.05f; wd.dx = 1.0f; wd.sigma = 1.0f; wd.km = 0.05f;
    float *wpf = (float *)malloc(128u * sizeof(float));
    float *wpm = (float *)malloc(128u * sizeof(float));
    float *wkf = (float *)malloc(128u * sizeof(float));
    float *wsf = (float *)malloc(128u * sizeof(float));
    float *wsm = (float *)malloc(128u * sizeof(float));
    float *wq = (float *)calloc(128u, sizeof(float));
    float *wpf_o = (float *)malloc(128u * sizeof(float));
    float *wpm_o = (float *)malloc(128u * sizeof(float));
    for (int i = 0; i < 128; i++) {
        wpf[i] = 100.0f; wpm[i] = 100.0f; wkf[i] = 2.0f;
        wsf[i] = 0.05f; wsm[i] = 0.95f;
    }
    wq[0] = -1.0f;
    // Early time (10 steps): fracture depletes faster than matrix
    wd.n_steps = 10u;
    CHECK(bm_cpu_porous_dual_poro_f32(&wd, wpf, wpm, wkf, wsf, wsm, wq, wpf_o,
                                      wpm_o, NULL, NULL) == BM_OK,
          "dp warren-root early");
    const double early_df = 100.0 - wpf_o[0];
    const double early_dm = 100.0 - wpm_o[0];
    CHECK(early_df > 3.0 * early_dm && early_dm > 0.0,
          "dp warren-root early df=%g dm=%g", early_df, early_dm);
    // Late time (600 steps): matrix feeds fracture and catches up
    wd.n_steps = 600u;
    CHECK(bm_cpu_porous_dual_poro_f32(&wd, wpf, wpm, wkf, wsf, wsm, wq, wpf_o,
                                      wpm_o, NULL, NULL) == BM_OK,
          "dp warren-root late");
    const double late_df = 100.0 - wpf_o[0];
    const double late_dm = 100.0 - wpm_o[0];
    CHECK(late_dm > 0.5 * late_df, "dp warren-root late df=%g dm=%g", late_df,
          late_dm);

    free(pfi); free(pmi); free(kf); free(sf); free(sm); free(pfo); free(pmo);
    free(wpf); free(wpm); free(wkf); free(wsf); free(wsm); free(wq);
    free(wpf_o); free(wpm_o);
}

// ---------------------------------------------------------------------------
// 6. Pillar 5 Proofs: Exact Ogata-Banks, Zero TVD Overshoot, Mass Conservation
// ---------------------------------------------------------------------------

static void test_transport_proofs(void)
{
    // A. Exact 1D Ogata-Banks Analytical Error-Function Solution
    const uint32_t nx = 512u;
    bm_porous_transport_desc od = bm_porous_transport_desc_default(
        1u, 1u, nx, 2000u, BM_POROUS_TVD_VAN_LEER, BM_POROUS_SORP_LINEAR,
        BM_POROUS_TRANS_INLET_X);
    od.flags = BM_POROUS_TRANS_SSPRK2;
    od.dx = 0.0125f; od.dt = 0.0015f;
    od.vx0 = 1.0f; od.d_mol = 0.05f; od.alpha_l = 0.0f; od.alpha_t = 0.0f;
    od.kd_linear = 0.5f; // R = 1.5
    od.c_inlet = 1.0f;
    float *ci = (float *)calloc(nx, sizeof(float));
    float *co = (float *)malloc(nx * sizeof(float));
    bm_porous_info info;
    CHECK(bm_cpu_porous_transport_f32(&od, ci, NULL, NULL, NULL, NULL, co, NULL,
                                      &info) == BM_OK,
          "transport ogata-banks");
    const double R = 1.5, v = 1.0, D = 0.05, t = 2000.0 * 0.0015;
    double l2_num = 0.0, l2_den = 0.0;
    for (uint32_t i = 0u; i < nx; i++) {
        const double x = ((double)i + 0.5) * 0.0125;
        const double denom = 2.0 * sqrt(R * D * t);
        const double term1 = erfc((R * x - v * t) / denom);
        const double arg2 = (R * x + v * t) / denom;
        const double ex_vx = v * x / D;
        const double term2 =
            (ex_vx < 60.0) ? (exp(ex_vx) * erfc(arg2)) : 0.0;
        const double ce = 0.5 * (term1 + term2);
        const double diff = (double)co[i] - ce;
        l2_num += diff * diff;
        l2_den += ce * ce;
    }
    const double ob_rel = sqrt(l2_num / l2_den);
    CHECK(ob_rel < 1e-3, "transport ogata-banks rel=%g", ob_rel);
    CHECK(info.min_conc >= 0.0 && info.max_conc <= 1.0 + 1e-6,
          "transport TVD zero overshoot min=%g max=%g", info.min_conc,
          info.max_conc);
    free(ci); free(co);

    // B. Exact Closed-Box Solute Mass Conservation (Linear + Nonlinear Langmuir)
    const uint32_t bx = 16u, by = 12u, bz = 10u;
    const size_t bn = (size_t)bx * by * bz;
    bm_porous_transport_desc ld = bm_porous_transport_desc_default(
        bz, by, bx, 20u, BM_POROUS_TVD_SUPERBEE, BM_POROUS_SORP_LANGMUIR,
        BM_POROUS_TRANS_CLOSED);
    ld.dt = 0.05f; ld.dx = 1.0f; ld.dy = 1.0f; ld.dz = 1.0f;
    ld.vx0 = 0.4f; ld.vy0 = -0.2f; ld.vz0 = 0.1f;
    ld.d_mol = 0.02f; ld.alpha_l = 0.05f; ld.alpha_t = 0.01f;
    ld.q_max = 2.0f; ld.k_langmuir = 1.5f; ld.decay_lambda = 0.0f;
    float *lci = (float *)calloc(bn, sizeof(float));
    float *lco = (float *)malloc(bn * sizeof(float));
    double mass0 = 0.0;
    for (uint32_t k = 3u; k < 7u; k++) {
        for (uint32_t j = 3u; j < 8u; j++) {
            for (uint32_t i = 3u; i < 8u; i++) {
                const size_t id = ((size_t)k * by + j) * bx + i;
                lci[id] = 1.0f;
                mass0 += 1.0 + (2.0 * 1.5 * 1.0) / (1.0 + 1.5 * 1.0);
            }
        }
    }
    CHECK(bm_cpu_porous_transport_f32(&ld, lci, NULL, NULL, NULL, NULL, lco,
                                      NULL, &info) == BM_OK,
          "transport langmuir closed");
    CHECK(fabs(info.solute_mass_total - mass0) / mass0 < 1e-5,
          "transport langmuir mass=%g want=%g", info.solute_mass_total, mass0);
    CHECK(info.min_conc >= 0.0 && info.max_conc <= 1.0 + 1e-6,
          "transport superbee DMP min=%g max=%g", info.min_conc, info.max_conc);
    free(lci); free(lco);
}

// ---------------------------------------------------------------------------
// 7. Pillar 6 Proofs: Exact Linear-Gaussian Posterior Theorem & Peaceman ES-MDA
// ---------------------------------------------------------------------------

static void solve_spd_double(double *a, double *b, uint32_t n, uint32_t nrhs)
{
    for (uint32_t i = 0u; i < n; i++) {
        for (uint32_t j = 0u; j <= i; j++) {
            double s = a[i * n + j];
            for (uint32_t k = 0u; k < j; k++) s -= a[i * n + k] * a[j * n + k];
            a[i * n + j] = (i == j) ? sqrt(s) : (s / a[j * n + j]);
        }
    }
    for (uint32_t i = 0u; i < n; i++) {
        for (uint32_t e = 0u; e < nrhs; e++) {
            double s = b[i * nrhs + e];
            for (uint32_t k = 0u; k < i; k++) s -= a[i * n + k] * b[k * nrhs + e];
            b[i * nrhs + e] = s / a[i * n + i];
        }
    }
    for (int i = (int)n - 1; i >= 0; i--) {
        for (uint32_t e = 0u; e < nrhs; e++) {
            double s = b[(size_t)i * nrhs + e];
            for (uint32_t k = (uint32_t)i + 1u; k < n; k++) {
                s -= a[k * n + (size_t)i] * b[k * nrhs + e];
            }
            b[(size_t)i * nrhs + e] = s / a[(size_t)i * n + (size_t)i];
        }
    }
}

static void test_esmda_proofs(void)
{
    // A. Exact Linear-Gaussian Posterior Theorem: 4-step non-uniform inflated
    //    ES-MDA (sum(1/alpha_k) == 1) == exact single-step Kalman posterior
    //    mean & M x M covariance to < 1e-5!
    const uint32_t M = 8u, Ne = 64u, Nd = 4u, Na = 4u;
    bm_porous_esmda_desc ed =
        bm_porous_esmda_desc_default(1u, M, Ne, Nd, Na, BM_POROUS_ESMDA_LINEAR);
    ed.flags = BM_POROUS_ESMDA_EXACT_COV;
    const float alpha[4] = {8.0f, 4.0f, 2.0f, 8.0f}; // 1/8 + 1/4 + 1/2 + 1/8 = 1.0
    float *m_in = (float *)malloc((size_t)M * Ne * sizeof(float));
    float *m_out = (float *)malloc((size_t)M * Ne * sizeof(float));
    float *h_mat = (float *)malloc((size_t)Nd * M * sizeof(float));
    float d_obs[4] = {1.2f, -0.5f, 0.8f, 2.1f};
    float obs_std[4] = {0.3f, 0.4f, 0.25f, 0.35f};
    float misfit[5];

    uint64_t seed = 17706ull;
    for (uint32_t i = 0u; i < M; i++) {
        for (uint32_t e = 0u; e < Ne; e++) {
            m_in[i * Ne + e] =
                (float)(0.5 * (double)i * 0.1 + 0.8 * (rng_u01(&seed) - 0.5));
        }
    }
    for (uint32_t j = 0u; j < Nd; j++) {
        for (uint32_t i = 0u; i < M; i++) {
            h_mat[j * M + i] = (float)(0.7 * (rng_u01(&seed) - 0.3));
        }
    }

    CHECK(bm_cpu_porous_esmda_f32(&ed, m_in, d_obs, obs_std, alpha, NULL, NULL,
                                  h_mat, m_out, NULL, NULL, misfit, NULL,
                                  NULL) == BM_OK,
          "esmda linear exact_cov");

    // Exact double single-step Kalman posterior mean & covariance
    double m0[8] = {0}, p0_cov[64] = {0};
    for (uint32_t i = 0u; i < M; i++) {
        for (uint32_t e = 0u; e < Ne; e++) m0[i] += (double)m_in[i * Ne + e];
        m0[i] /= (double)Ne;
    }
    for (uint32_t i = 0u; i < M; i++) {
        for (uint32_t j = 0u; j < M; j++) {
            double s = 0.0;
            for (uint32_t e = 0u; e < Ne; e++) {
                s += ((double)m_in[i * Ne + e] - m0[i]) *
                     ((double)m_in[j * Ne + e] - m0[j]);
            }
            p0_cov[i * M + j] = s / (double)(Ne - 1u);
        }
    }
    double pht[32] = {0}, s_kf[16] = {0}, innov[4] = {0};
    for (uint32_t i = 0u; i < M; i++) {
        for (uint32_t j = 0u; j < Nd; j++) {
            double s = 0.0;
            for (uint32_t k = 0u; k < M; k++) {
                s += p0_cov[i * M + k] * (double)h_mat[j * M + k];
            }
            pht[i * Nd + j] = s;
        }
    }
    for (uint32_t i = 0u; i < Nd; i++) {
        double hm0 = 0.0;
        for (uint32_t k = 0u; k < M; k++) hm0 += (double)h_mat[i * M + k] * m0[k];
        innov[i] = (double)d_obs[i] - hm0;
        for (uint32_t j = 0u; j < Nd; j++) {
            double s = 0.0;
            for (uint32_t k = 0u; k < M; k++) {
                s += (double)h_mat[i * M + k] * pht[k * Nd + j];
            }
            if (i == j) s += (double)obs_std[i] * (double)obs_std[i];
            s_kf[i * Nd + j] = s;
        }
    }
    // Solve S * w = innov and S * hp = H * P0
    double s_copy[16];
    memcpy(s_copy, s_kf, sizeof s_kf);
    solve_spd_double(s_copy, innov, Nd, 1u);
    double m_kf[8];
    for (uint32_t i = 0u; i < M; i++) {
        double v = m0[i];
        for (uint32_t j = 0u; j < Nd; j++) v += pht[i * Nd + j] * innov[j];
        m_kf[i] = v;
    }
    double hp[32];
    for (uint32_t j = 0u; j < Nd; j++) {
        for (uint32_t i = 0u; i < M; i++) hp[j * M + i] = pht[i * Nd + j];
    }
    memcpy(s_copy, s_kf, sizeof s_kf);
    solve_spd_double(s_copy, hp, Nd, M);
    double p_kf[64];
    for (uint32_t i = 0u; i < M; i++) {
        for (uint32_t j = 0u; j < M; j++) {
            double v = p0_cov[i * M + j];
            for (uint32_t k = 0u; k < Nd; k++) v -= pht[i * Nd + k] * hp[k * M + j];
            p_kf[i * M + j] = v;
        }
    }

    double m_sim[8] = {0}, p_sim[64] = {0};
    for (uint32_t i = 0u; i < M; i++) {
        for (uint32_t e = 0u; e < Ne; e++) m_sim[i] += (double)m_out[i * Ne + e];
        m_sim[i] /= (double)Ne;
    }
    for (uint32_t i = 0u; i < M; i++) {
        for (uint32_t j = 0u; j < M; j++) {
            double s = 0.0;
            for (uint32_t e = 0u; e < Ne; e++) {
                s += ((double)m_out[i * Ne + e] - m_sim[i]) *
                     ((double)m_out[j * Ne + e] - m_sim[j]);
            }
            p_sim[i * M + j] = s / (double)(Ne - 1u);
        }
    }
    double max_me = 0.0, max_ce = 0.0;
    for (uint32_t i = 0u; i < M; i++) {
        const double e = fabs(m_sim[i] - m_kf[i]);
        if (e > max_me) max_me = e;
    }
    for (uint32_t q = 0u; q < M * M; q++) {
        const double e = fabs(p_sim[q] - p_kf[q]);
        if (e > max_ce) max_ce = e;
    }
    CHECK(max_me < 1e-5, "esmda linear-gaussian mean err=%g", max_me);
    CHECK(max_ce < 1e-5, "esmda linear-gaussian cov err=%g", max_ce);
    for (uint32_t k = 0u; k < Na; k++) {
        CHECK(misfit[k + 1u] <= misfit[k] + 1e-6f,
              "esmda monotonic misfit step %u: %g -> %g", k, misfit[k],
              misfit[k + 1u]);
    }
    free(m_in); free(m_out); free(h_mat);

    // B. Nonlinear Peaceman ES-MDA: exact r0 formula + monotonic misfit reduction
    const uint32_t PM = 32u, PNe = 64u, PNd = 4u, PNa = 4u;
    bm_porous_esmda_desc pd = bm_porous_esmda_desc_default(
        2u, PM, PNe, PNd, PNa, BM_POROUS_ESMDA_PEACEMAN);
    float *pmi = (float *)malloc((size_t)2u * PM * PNe * sizeof(float));
    float *pmo = (float *)malloc((size_t)2u * PM * PNe * sizeof(float));
    float *pdo = (float *)malloc((size_t)2u * PNd * PNe * sizeof(float));
    float pobs[8], pstd[8], pr0[4], pmis[10], pwg[28];
    uint32_t pwc[4] = {2u, 10u, 18u, 26u};
    for (uint32_t w = 0u; w < PNd; w++) {
        pwg[w * 7u + 0u] = 20.0f; pwg[w * 7u + 1u] = 20.0f;
        pwg[w * 7u + 2u] = 10.0f; pwg[w * 7u + 3u] = (w == 0u) ? 1.0f : 4.0f;
        pwg[w * 7u + 4u] = 0.1f; pwg[w * 7u + 5u] = 0.5f; pwg[w * 7u + 6u] = 5.0f;
    }
    for (size_t q = 0u; q < (size_t)2u * PM * PNe; q++) {
        pmi[q] = (float)(0.4 * (rng_u01(&seed) - 0.5));
    }
    for (uint32_t b = 0u; b < 2u; b++) {
        for (uint32_t w = 0u; w < PNd; w++) {
            pobs[b * PNd + w] = 120.0f + 10.0f * (float)w;
            pstd[b * PNd + w] = 5.0f;
        }
    }
    bm_porous_info pinfo;
    CHECK(bm_cpu_porous_esmda_f32(&pd, pmi, pobs, pstd, NULL, pwc, pwg, NULL,
                                  pmo, pdo, pr0, pmis, NULL, &pinfo) == BM_OK,
          "esmda peaceman");
    const double r0_iso_want = 0.28 * sqrt(2.0) * 20.0 / 2.0;
    const double r0_aniso_want =
        0.28 * sqrt(2.0 * 400.0 + 400.0 / 2.0) / (sqrt(2.0) + 1.0 / sqrt(2.0));
    CHECK(fabs((double)pr0[0] - r0_iso_want) / r0_iso_want < 1e-6,
          "esmda r0 iso got=%g want=%g", pr0[0], r0_iso_want);
    CHECK(fabs((double)pr0[1] - r0_aniso_want) / r0_aniso_want < 1e-6,
          "esmda r0 aniso got=%g want=%g", pr0[1], r0_aniso_want);
    CHECK(pinfo.posterior_misfit < 0.25 * pinfo.prior_misfit,
          "esmda peaceman misfit drop prior=%g post=%g", pinfo.prior_misfit,
          pinfo.posterior_misfit);
    free(pmi); free(pmo); free(pdo);
}

// ---------------------------------------------------------------------------
// 8. 4-Thread CPU TSan Concurrency Stress
// ---------------------------------------------------------------------------

static void *cpu_tsan_worker(void *arg)
{
    const int tid = *(const int *)arg;
    bm_porous_params pr = {2u, 0u};
    // Dual-porosity
    bm_porous_dual_poro_desc pd =
        bm_porous_dual_poro_desc_default(8u, 1u, 32u, 8u, BM_POROUS_DP_NEUMANN);
    float pf[256], pm[256], kf[256], sf[256], sm[256], pfo[256], pmo[256];
    for (int i = 0; i < 256; i++) {
        pf[i] = 5.0f + (float)tid; pm[i] = 1.0f; kf[i] = 1.0f;
        sf[i] = 0.2f; sm[i] = 0.8f;
    }
    CHECK(bm_cpu_porous_dual_poro_f32(&pd, pf, pm, kf, sf, sm, NULL, pfo, pmo,
                                      &pr, NULL) == BM_OK,
          "cpu tsan dp");
    // Transport
    bm_porous_transport_desc td = bm_porous_transport_desc_default(
        4u, 4u, 8u, 4u, BM_POROUS_TVD_VAN_LEER, BM_POROUS_SORP_LINEAR,
        BM_POROUS_TRANS_CLOSED);
    float tc[128], tco[128];
    for (int i = 0; i < 128; i++) tc[i] = (i & 3) ? 0.5f : 1.0f;
    CHECK(bm_cpu_porous_transport_f32(&td, tc, NULL, NULL, NULL, NULL, tco, &pr,
                                      NULL) == BM_OK,
          "cpu tsan trans");
    // ES-MDA
    bm_porous_esmda_desc ed = bm_porous_esmda_desc_default(
        2u, 16u, 32u, 4u, 2u, BM_POROUS_ESMDA_PEACEMAN);
    float mi[1024], mo[1024], ob[8], sd[8], wg[28];
    uint32_t wc[4] = {0u, 4u, 8u, 12u};
    for (int i = 0; i < 1024; i++) mi[i] = 0.05f * (float)(i & 15);
    for (int i = 0; i < 8; i++) { ob[i] = 10.0f; sd[i] = 1.0f; }
    for (int w = 0; w < 4; w++) {
        wg[w * 7 + 0] = 10.0f; wg[w * 7 + 1] = 10.0f; wg[w * 7 + 2] = 5.0f;
        wg[w * 7 + 3] = 1.0f; wg[w * 7 + 4] = 0.1f; wg[w * 7 + 5] = 0.0f;
        wg[w * 7 + 6] = 2.0f;
    }
    CHECK(bm_cpu_porous_esmda_f32(&ed, mi, ob, sd, NULL, wc, wg, NULL, mo, NULL,
                                  NULL, NULL, &pr, NULL) == BM_OK,
          "cpu tsan esmda");
    return NULL;
}

static void test_cpu_tsan_stress(void)
{
    pthread_t th[4];
    int ids[4] = {0, 1, 2, 3};
    for (int i = 0; i < 4; i++) pthread_create(&th[i], NULL, cpu_tsan_worker, &ids[i]);
    for (int i = 0; i < 4; i++) pthread_join(th[i], NULL);
}


// ---------------------------------------------------------------------------
// 9. Multi-Thread CPU Parity (1T == 10T across all remaining pillars)
// ---------------------------------------------------------------------------

static void test_cpu_multithread_parity(void)
{
    bm_porous_params t1 = {1u, 0u}, t10 = {10u, 0u};
    uint64_t seed = 17709ull;

    // IMPES 2D heterogeneous + capillary pressure
    {
        const uint32_t nx = 24u, ny = 16u;
        const size_t n = (size_t)nx * ny;
        bm_porous_impes_desc d =
            bm_porous_impes_desc_default(1u, ny, nx, 6u, BM_POROUS_IMPES_FLUX_X);
        d.dt = 0.05f; d.n_substeps = 2u; d.p_iters = 20u; d.pc_entry = 0.04f;
        float *perm = (float *)malloc(n * sizeof(float));
        float *phi = (float *)malloc(n * sizeof(float));
        float *swi = (float *)malloc(n * sizeof(float));
        float *pa = (float *)malloc(n * sizeof(float));
        float *pb = (float *)malloc(n * sizeof(float));
        float *sa = (float *)malloc(n * sizeof(float));
        float *sb = (float *)malloc(n * sizeof(float));
        for (size_t i = 0u; i < n; i++) {
            perm[i] = (float)(0.5 + 2.0 * rng_u01(&seed));
            phi[i] = 0.25f;
            swi[i] = 0.22f + 0.05f * (float)rng_u01(&seed);
        }
        CHECK(bm_cpu_porous_impes_f32(&d, perm, phi, swi, NULL, pa, sa, &t1,
                                      NULL) == BM_OK,
              "impes 1T");
        CHECK(bm_cpu_porous_impes_f32(&d, perm, phi, swi, NULL, pb, sb, &t10,
                                      NULL) == BM_OK,
              "impes 10T");
        CHECK(rel_l2(pb, pa, n) < 1e-5 && rel_l2(sb, sa, n) < 1e-5,
              "impes 1T vs 10T p=%g sw=%g", rel_l2(pb, pa, n), rel_l2(sb, sa, n));
        free(perm); free(phi); free(swi); free(pa); free(pb); free(sa); free(sb);
    }

    // Biot 3D 8x8x8 consolidation with body force, fluid source, stresses
    {
        const uint32_t nx = 8u, ny = 8u, nz = 8u;
        const size_t n = (size_t)nx * ny * nz;
        bm_porous_biot_desc d =
            bm_porous_biot_desc_default(nz, ny, nx, 2u, BM_POROUS_BIOT_CONSOLIDATION);
        d.dt = 0.05f; d.n_fs_iters = 2u; d.lin_iters = 16u; d.sigma_top = 4.0f;
        float *pi = (float *)malloc(n * sizeof(float));
        float *bf = (float *)malloc(3u * n * sizeof(float));
        float *fg = (float *)malloc(n * sizeof(float));
        float *ua = (float *)malloc(3u * n * sizeof(float));
        float *ub = (float *)malloc(3u * n * sizeof(float));
        float *pa = (float *)malloc(n * sizeof(float));
        float *pb = (float *)malloc(n * sizeof(float));
        float *ta = (float *)malloc(6u * n * sizeof(float));
        float *tb = (float *)malloc(6u * n * sizeof(float));
        for (size_t i = 0u; i < n; i++) {
            pi[i] = 0.5f * (float)rng_u01(&seed);
            fg[i] = 0.05f * (float)(rng_u01(&seed) - 0.5);
        }
        for (size_t i = 0u; i < 3u * n; i++) bf[i] = 0.02f * (float)(rng_u01(&seed) - 0.5);
        CHECK(bm_cpu_porous_biot_f32(&d, pi, NULL, bf, fg, ua, pa, ta, NULL,
                                     &t1, NULL) == BM_OK,
              "biot 3D 1T");
        CHECK(bm_cpu_porous_biot_f32(&d, pi, NULL, bf, fg, ub, pb, tb, NULL,
                                     &t10, NULL) == BM_OK,
              "biot 3D 10T");
        CHECK(rel_l2(ub, ua, 3u * n) < 1e-5 && rel_l2(pb, pa, n) < 1e-5 &&
                  rel_l2(tb, ta, 6u * n) < 1e-5,
              "biot 3D 1T vs 10T u=%g p=%g s=%g", rel_l2(ub, ua, 3u * n),
              rel_l2(pb, pa, n), rel_l2(tb, ta, 6u * n));
        free(pi); free(bf); free(fg); free(ua); free(ub);
        free(pa); free(pb); free(ta); free(tb);
    }

    // Dual-poro 1D dual-perm + 2D
    {
        const uint32_t B = 16u, ny = 8u, nx = 12u;
        const size_t n = (size_t)B * ny * nx;
        bm_porous_dual_poro_desc d = bm_porous_dual_poro_desc_default(
            B, ny, nx, 6u, BM_POROUS_DP_DIRICHLET_RIGHT);
        d.k_mat_flow = 0.1f;
        float *pf = (float *)malloc(n * sizeof(float));
        float *pm = (float *)malloc(n * sizeof(float));
        float *kf = (float *)malloc(n * sizeof(float));
        float *sf = (float *)malloc(n * sizeof(float));
        float *sm = (float *)malloc(n * sizeof(float));
        float *pfa = (float *)malloc(n * sizeof(float));
        float *pfb = (float *)malloc(n * sizeof(float));
        float *pma = (float *)malloc(n * sizeof(float));
        float *pmb = (float *)malloc(n * sizeof(float));
        for (size_t i = 0u; i < n; i++) {
            pf[i] = 2.0f + (float)rng_u01(&seed);
            pm[i] = 1.0f + (float)rng_u01(&seed);
            kf[i] = 0.5f + (float)rng_u01(&seed);
            sf[i] = 0.15f; sm[i] = 0.85f;
        }
        CHECK(bm_cpu_porous_dual_poro_f32(&d, pf, pm, kf, sf, sm, NULL, pfa,
                                          pma, &t1, NULL) == BM_OK,
              "dp 2D 1T");
        CHECK(bm_cpu_porous_dual_poro_f32(&d, pf, pm, kf, sf, sm, NULL, pfb,
                                          pmb, &t10, NULL) == BM_OK,
              "dp 2D 10T");
        CHECK(rel_l2(pfb, pfa, n) < 1e-6 && rel_l2(pmb, pma, n) < 1e-6,
              "dp 2D 1T vs 10T pf=%g pm=%g", rel_l2(pfb, pfa, n),
              rel_l2(pmb, pma, n));
        free(pf); free(pm); free(kf); free(sf); free(sm);
        free(pfa); free(pfb); free(pma); free(pmb);
    }

    // Transport 3D heterogeneous velocity + Langmuir + decay + SSP-RK2
    {
        const uint32_t nx = 16u, ny = 12u, nz = 12u;
        const size_t n = (size_t)nx * ny * nz;
        bm_porous_transport_desc d = bm_porous_transport_desc_default(
            nz, ny, nx, 6u, BM_POROUS_TVD_VAN_LEER, BM_POROUS_SORP_LANGMUIR,
            BM_POROUS_TRANS_CLOSED);
        d.flags = BM_POROUS_TRANS_SSPRK2;
        d.dt = 0.04f; d.q_max = 1.5f; d.k_langmuir = 1.2f; d.decay_lambda = 0.05f;
        float *ci = (float *)malloc(n * sizeof(float));
        float *vx = (float *)malloc(n * sizeof(float));
        float *vy = (float *)malloc(n * sizeof(float));
        float *vz = (float *)malloc(n * sizeof(float));
        float *src = (float *)malloc(n * sizeof(float));
        float *ca = (float *)malloc(n * sizeof(float));
        float *cb = (float *)malloc(n * sizeof(float));
        for (size_t i = 0u; i < n; i++) {
            ci[i] = (float)rng_u01(&seed);
            vx[i] = (float)(0.6 * (rng_u01(&seed) - 0.5));
            vy[i] = (float)(0.6 * (rng_u01(&seed) - 0.5));
            vz[i] = (float)(0.6 * (rng_u01(&seed) - 0.5));
            src[i] = 0.02f * (float)rng_u01(&seed);
        }
        CHECK(bm_cpu_porous_transport_f32(&d, ci, vx, vy, vz, src, ca, &t1,
                                          NULL) == BM_OK,
              "trans 1T");
        CHECK(bm_cpu_porous_transport_f32(&d, ci, vx, vy, vz, src, cb, &t10,
                                          NULL) == BM_OK,
              "trans 10T");
        CHECK(max_abs_diff(cb, ca, n) == 0.0, "trans 1T vs 10T exact diff=%g",
              max_abs_diff(cb, ca, n));
        free(ci); free(vx); free(vy); free(vz); free(src); free(ca); free(cb);
    }

    // ES-MDA 1T vs 10T bit-identical Philox4x32-10
    {
        const uint32_t B = 8u, M = 64u, Ne = 64u, Nd = 8u, Na = 3u;
        bm_porous_esmda_desc d = bm_porous_esmda_desc_default(
            B, M, Ne, Nd, Na, BM_POROUS_ESMDA_PEACEMAN);
        const size_t mn = (size_t)B * M * Ne;
        float *mi = (float *)malloc(mn * sizeof(float));
        float *ma = (float *)malloc(mn * sizeof(float));
        float *mb = (float *)malloc(mn * sizeof(float));
        float *ob = (float *)malloc((size_t)B * Nd * sizeof(float));
        float *sd = (float *)malloc((size_t)B * Nd * sizeof(float));
        uint32_t wc[8];
        float wg[56];
        for (size_t i = 0u; i < mn; i++) mi[i] = 0.3f * (float)(rng_u01(&seed) - 0.5);
        for (size_t i = 0u; i < (size_t)B * Nd; i++) {
            ob[i] = 20.0f + 3.0f * (float)rng_u01(&seed);
            sd[i] = 1.5f;
        }
        for (uint32_t w = 0u; w < Nd; w++) {
            wc[w] = w * 7u;
            wg[w * 7u + 0u] = 15.0f; wg[w * 7u + 1u] = 15.0f;
            wg[w * 7u + 2u] = 10.0f; wg[w * 7u + 3u] = 1.5f;
            wg[w * 7u + 4u] = 0.1f; wg[w * 7u + 5u] = 0.2f; wg[w * 7u + 6u] = 4.0f;
        }
        CHECK(bm_cpu_porous_esmda_f32(&d, mi, ob, sd, NULL, wc, wg, NULL, ma,
                                      NULL, NULL, NULL, &t1, NULL) == BM_OK,
              "esmda 1T");
        CHECK(bm_cpu_porous_esmda_f32(&d, mi, ob, sd, NULL, wc, wg, NULL, mb,
                                      NULL, NULL, NULL, &t10, NULL) == BM_OK,
              "esmda 10T");
        CHECK(rel_l2(mb, ma, mn) < 1e-6, "esmda 1T vs 10T rel=%g",
              rel_l2(mb, ma, mn));
        free(mi); free(ma); free(mb); free(ob); free(sd);
    }
}

// ---------------------------------------------------------------------------
// 10. Hardware Tests: GPU / HETERO / AUTO Parity, Private Matrix, Single-CB
//     Composable _encode (off4=4u canaries, atomicity, 10 in-flight CBs),
//     HETERO Splits + 66-Call Recalibration, Shared-Handle TSan Stress
// ---------------------------------------------------------------------------

static id<MTLBuffer> mk_sh(id<MTLDevice> dev, const void *src, size_t nbytes)
{
    id<MTLBuffer> b = [dev newBufferWithLength:(nbytes > 0u ? nbytes : 16u)
                                       options:MTLResourceStorageModeShared];
    if (b && src && nbytes > 0u) memcpy(b.contents, src, nbytes);
    return b;
}

static id<MTLBuffer> mk_sh_off4(id<MTLDevice> dev, const void *src,
                                size_t nbytes)
{
    id<MTLBuffer> b = [dev newBufferWithLength:nbytes + 8u
                                       options:MTLResourceStorageModeShared];
    if (b) {
        uint8_t *p = (uint8_t *)b.contents;
        memset(p, 0xA5, nbytes + 8u);
        if (src && nbytes > 0u) memcpy(p + 4u, src, nbytes);
    }
    return b;
}

static int check_off4_canaries(id<MTLBuffer> b, size_t nbytes)
{
    const uint8_t *p = (const uint8_t *)b.contents;
    for (size_t i = 0u; i < 4u; i++) {
        if (p[i] != 0xA5u || p[4u + nbytes + i] != 0xA5u) return 0;
    }
    return 1;
}

static id<MTLBuffer> mk_priv_from(id<MTLDevice> dev, id<MTLCommandQueue> q,
                                  const void *src, size_t nbytes)
{
    const size_t sz = nbytes > 0u ? nbytes : 16u;
    id<MTLBuffer> pb = [dev newBufferWithLength:sz
                                        options:MTLResourceStorageModePrivate];
    if (!pb || !src || nbytes == 0u) return pb;
    id<MTLBuffer> stg = mk_sh(dev, src, nbytes);
    id<MTLCommandBuffer> cb = [q commandBuffer];
    id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
    [bl copyFromBuffer:stg sourceOffset:0u toBuffer:pb destinationOffset:0u size:nbytes];
    [bl endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    return pb;
}

static void read_priv(id<MTLDevice> dev, id<MTLCommandQueue> q,
                      id<MTLBuffer> pb, void *dst, size_t nbytes)
{
    id<MTLBuffer> stg = [dev newBufferWithLength:nbytes
                                         options:MTLResourceStorageModeShared];
    id<MTLCommandBuffer> cb = [q commandBuffer];
    id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
    [bl copyFromBuffer:pb sourceOffset:0u toBuffer:stg destinationOffset:0u size:nbytes];
    [bl endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    memcpy(dst, stg.contents, nbytes);
}

static void test_hw_parity_all_six(id<MTLDevice> dev, id<MTLCommandQueue> q,
                                   bm_gpu_porous *c_cpu, bm_gpu_porous *c_gpu,
                                   bm_gpu_porous *c_het, bm_gpu_porous *c_auto)
{
    uint64_t seed = 17710ull;
    bm_gpu_porous *ctxs[4] = {c_cpu, c_gpu, c_het, c_auto};
    const char *mnames[4] = {"CPU", "GPU", "HETERO", "AUTO"};

    // 1. Darcy3D: 3D heterogeneous batch=4 + face fluxes
    {
        const uint32_t B = 4u, nx = 16u, ny = 16u, nz = 12u;
        const size_t n = (size_t)B * nx * ny * nz;
        const size_t nfx = (size_t)B * nz * ny * (nx + 1u);
        const size_t nfy = (size_t)B * nz * (ny + 1u) * nx;
        const size_t nfz = (size_t)B * (nz + 1u) * ny * nx;
        bm_porous_darcy3d_desc d = bm_porous_darcy3d_desc_default(
            B, nz, ny, nx, BM_POROUS_DARCY_DIRICHLET_X);
        d.tol = 1e-6f; d.max_iters = 64u;
        float *perm = (float *)malloc(n * sizeof(float));
        float *rhs = (float *)malloc(n * sizeof(float));
        float *ref_p = (float *)malloc(n * sizeof(float));
        float *ref_ux = (float *)malloc(nfx * sizeof(float));
        float *ref_uy = (float *)malloc(nfy * sizeof(float));
        float *ref_uz = (float *)malloc(nfz * sizeof(float));
        for (size_t i = 0u; i < n; i++) {
            perm[i] = (float)exp(3.0 * (rng_u01(&seed) - 0.5));
            rhs[i] = (float)(0.05 * (rng_u01(&seed) - 0.5));
        }
        CHECK(bm_cpu_porous_darcy3d_f32(&d, perm, rhs, NULL, NULL, ref_p,
                                        ref_ux, ref_uy, ref_uz, NULL,
                                        NULL) == BM_OK,
              "hw darcy ref");
        id<MTLBuffer> b_perm = mk_sh(dev, perm, n * 4u);
        id<MTLBuffer> b_rhs = mk_sh(dev, rhs, n * 4u);
        id<MTLBuffer> b_p = mk_sh(dev, NULL, n * 4u);
        id<MTLBuffer> b_ux = mk_sh(dev, NULL, nfx * 4u);
        id<MTLBuffer> b_uy = mk_sh(dev, NULL, nfy * 4u);
        id<MTLBuffer> b_uz = mk_sh(dev, NULL, nfz * 4u);
        for (int m = 0; m < 4; m++) {
            memset(b_p.contents, 0, n * 4u);
            bm_porous_info info;
            CHECK(bm_gpu_porous_darcy3d_f32(
                      ctxs[m], &d, (__bridge void *)b_perm,
                      (__bridge void *)b_rhs, NULL, NULL, (__bridge void *)b_p,
                      (__bridge void *)b_ux, (__bridge void *)b_uy,
                      (__bridge void *)b_uz, NULL, &info) == BM_OK,
                  "hw darcy %s", mnames[m]);
            CHECK(rel_l2((const float *)b_p.contents, ref_p, n) < 1e-4,
                  "hw darcy %s p rel=%g", mnames[m],
                  rel_l2((const float *)b_p.contents, ref_p, n));
            CHECK(rel_l2((const float *)b_ux.contents, ref_ux, nfx) < 1e-4,
                  "hw darcy %s ux rel=%g", mnames[m],
                  rel_l2((const float *)b_ux.contents, ref_ux, nfx));
            CHECK(info.max_div_err < 1e-4, "hw darcy %s div=%g", mnames[m],
                  info.max_div_err);
        }
        // NEUMANN_WELLS with well_idx + well_bhp
        bm_porous_darcy3d_desc wd = bm_porous_darcy3d_desc_default(
            2u, 4u, 8u, 8u, BM_POROUS_DARCY_NEUMANN_WELLS);
        const size_t wn = 2u * 4u * 8u * 8u;
        float *wi = (float *)calloc(wn, sizeof(float));
        float *wb = (float *)calloc(wn, sizeof(float));
        float *wref = (float *)malloc(wn * sizeof(float));
        wi[0] = 2.0f; wb[0] = 10.0f; wi[255] = 2.0f; wb[255] = 2.0f;
        wi[256] = 1.5f; wb[256] = 8.0f; wi[511] = 1.5f; wb[511] = 1.0f;
        CHECK(bm_cpu_porous_darcy3d_f32(&wd, perm, rhs, wi, wb, wref, NULL,
                                        NULL, NULL, NULL, NULL) == BM_OK,
              "hw darcy wells ref");
        id<MTLBuffer> b_wi = mk_sh(dev, wi, wn * 4u);
        id<MTLBuffer> b_wb = mk_sh(dev, wb, wn * 4u);
        id<MTLBuffer> b_wp = mk_sh(dev, NULL, wn * 4u);
        CHECK(bm_gpu_porous_darcy3d_f32(
                  c_gpu, &wd, (__bridge void *)b_perm, (__bridge void *)b_rhs,
                  (__bridge void *)b_wi, (__bridge void *)b_wb,
                  (__bridge void *)b_wp, NULL, NULL, NULL, NULL,
                  NULL) == BM_OK,
              "hw darcy wells gpu");
        CHECK(rel_l2((const float *)b_wp.contents, wref, wn) < 1e-4,
              "hw darcy wells rel=%g",
              rel_l2((const float *)b_wp.contents, wref, wn));
        free(perm); free(rhs); free(ref_p); free(ref_ux); free(ref_uy);
        free(ref_uz); free(wi); free(wb); free(wref);
    }

    // 2. IMPES: 2D FLUX_X + Pc, and 3D WELLS
    {
        const uint32_t nx = 32u, ny = 16u;
        const size_t n = (size_t)nx * ny;
        bm_porous_impes_desc d =
            bm_porous_impes_desc_default(1u, ny, nx, 8u, BM_POROUS_IMPES_FLUX_X);
        d.dt = 0.08f; d.n_substeps = 2u; d.p_iters = 24u; d.pc_entry = 0.05f;
        float *perm = (float *)malloc(n * sizeof(float));
        float *phi = (float *)malloc(n * sizeof(float));
        float *swi = (float *)malloc(n * sizeof(float));
        float *ref_p = (float *)malloc(n * sizeof(float));
        float *ref_sw = (float *)malloc(n * sizeof(float));
        for (size_t i = 0u; i < n; i++) {
            perm[i] = (float)(0.5 + 1.5 * rng_u01(&seed));
            phi[i] = 0.25f;
            swi[i] = 0.22f + 0.05f * (float)rng_u01(&seed);
        }
        CHECK(bm_cpu_porous_impes_f32(&d, perm, phi, swi, NULL, ref_p, ref_sw,
                                      NULL, NULL) == BM_OK,
              "hw impes ref");
        id<MTLBuffer> b_perm = mk_sh(dev, perm, n * 4u);
        id<MTLBuffer> b_phi = mk_sh(dev, phi, n * 4u);
        id<MTLBuffer> b_swi = mk_sh(dev, swi, n * 4u);
        id<MTLBuffer> b_p = mk_sh(dev, NULL, n * 4u);
        id<MTLBuffer> b_sw = mk_sh(dev, NULL, n * 4u);
        for (int m = 0; m < 4; m++) {
            bm_porous_info info;
            CHECK(bm_gpu_porous_impes_f32(
                      ctxs[m], &d, (__bridge void *)b_perm,
                      (__bridge void *)b_phi, (__bridge void *)b_swi, NULL,
                      (__bridge void *)b_p, (__bridge void *)b_sw, NULL,
                      &info) == BM_OK,
                  "hw impes %s", mnames[m]);
            CHECK(rel_l2((const float *)b_p.contents, ref_p, n) < 1e-4 &&
                      rel_l2((const float *)b_sw.contents, ref_sw, n) < 1e-4,
                  "hw impes %s p=%g sw=%g", mnames[m],
                  rel_l2((const float *)b_p.contents, ref_p, n),
                  rel_l2((const float *)b_sw.contents, ref_sw, n));
        }
        // 3D WELLS
        const size_t n3 = 8u * 8u * 8u;
        bm_porous_impes_desc d3 =
            bm_porous_impes_desc_default(8u, 8u, 8u, 4u, BM_POROUS_IMPES_WELLS);
        d3.dt = 0.05f; d3.n_substeps = 2u; d3.p_iters = 20u;
        float *qr = (float *)calloc(n3, sizeof(float));
        qr[0] = 0.05f; qr[n3 - 1u] = -0.05f;
        CHECK(bm_cpu_porous_impes_f32(&d3, perm, phi, swi, qr, ref_p, ref_sw,
                                      NULL, NULL) == BM_OK,
              "hw impes 3D wells ref");
        id<MTLBuffer> b_q = mk_sh(dev, qr, n3 * 4u);
        CHECK(bm_gpu_porous_impes_f32(
                  c_gpu, &d3, (__bridge void *)b_perm, (__bridge void *)b_phi,
                  (__bridge void *)b_swi, (__bridge void *)b_q,
                  (__bridge void *)b_p, (__bridge void *)b_sw, NULL,
                  NULL) == BM_OK,
              "hw impes 3D wells gpu");
        CHECK(rel_l2((const float *)b_sw.contents, ref_sw, n3) < 1e-4,
              "hw impes 3D wells sw=%g",
              rel_l2((const float *)b_sw.contents, ref_sw, n3));
        free(perm); free(phi); free(swi); free(ref_p); free(ref_sw); free(qr);
    }

    // 3. Biot: 2D with all optional inputs/outputs + 3D 8x8x8
    {
        const uint32_t nx = 16u, ny = 16u;
        const size_t n = (size_t)nx * ny;
        bm_porous_biot_desc d = bm_porous_biot_desc_default(
            1u, ny, nx, 3u, BM_POROUS_BIOT_CONSOLIDATION);
        d.dt = 0.05f; d.n_fs_iters = 3u; d.lin_iters = 20u; d.sigma_top = 6.0f;
        float *pi = (float *)malloc(n * sizeof(float));
        float *ui = (float *)calloc(2u * n, sizeof(float));
        float *bf = (float *)malloc(2u * n * sizeof(float));
        float *fg = (float *)malloc(n * sizeof(float));
        float *ref_u = (float *)malloc(2u * n * sizeof(float));
        float *ref_p = (float *)malloc(n * sizeof(float));
        float *ref_ts = (float *)malloc(3u * n * sizeof(float));
        float *ref_es = (float *)malloc(3u * n * sizeof(float));
        for (size_t i = 0u; i < n; i++) {
            pi[i] = 0.5f * (float)rng_u01(&seed);
            fg[i] = 0.02f * (float)(rng_u01(&seed) - 0.5);
        }
        for (size_t i = 0u; i < 2u * n; i++) bf[i] = 0.05f * (float)(rng_u01(&seed) - 0.5);
        CHECK(bm_cpu_porous_biot_f32(&d, pi, ui, bf, fg, ref_u, ref_p, ref_ts,
                                     ref_es, NULL, NULL) == BM_OK,
              "hw biot 2D ref");
        id<MTLBuffer> b_pi = mk_sh(dev, pi, n * 4u);
        id<MTLBuffer> b_ui = mk_sh(dev, ui, 2u * n * 4u);
        id<MTLBuffer> b_bf = mk_sh(dev, bf, 2u * n * 4u);
        id<MTLBuffer> b_fg = mk_sh(dev, fg, n * 4u);
        id<MTLBuffer> b_uo = mk_sh(dev, NULL, 2u * n * 4u);
        id<MTLBuffer> b_po = mk_sh(dev, NULL, n * 4u);
        id<MTLBuffer> b_ts = mk_sh(dev, NULL, 3u * n * 4u);
        id<MTLBuffer> b_es = mk_sh(dev, NULL, 3u * n * 4u);
        for (int m = 0; m < 4; m++) {
            CHECK(bm_gpu_porous_biot_f32(
                      ctxs[m], &d, (__bridge void *)b_pi, (__bridge void *)b_ui,
                      (__bridge void *)b_bf, (__bridge void *)b_fg,
                      (__bridge void *)b_uo, (__bridge void *)b_po,
                      (__bridge void *)b_ts, (__bridge void *)b_es, NULL,
                      NULL) == BM_OK,
                  "hw biot 2D %s", mnames[m]);
            CHECK(rel_l2((const float *)b_uo.contents, ref_u, 2u * n) < 1e-4 &&
                      rel_l2((const float *)b_po.contents, ref_p, n) < 1e-4 &&
                      rel_l2((const float *)b_ts.contents, ref_ts, 3u * n) < 1e-4 &&
                      rel_l2((const float *)b_es.contents, ref_es, 3u * n) < 1e-4,
                  "hw biot 2D %s u=%g p=%g ts=%g es=%g", mnames[m],
                  rel_l2((const float *)b_uo.contents, ref_u, 2u * n),
                  rel_l2((const float *)b_po.contents, ref_p, n),
                  rel_l2((const float *)b_ts.contents, ref_ts, 3u * n),
                  rel_l2((const float *)b_es.contents, ref_es, 3u * n));
        }
        // 3D Biot 8x8x8
        const size_t n3 = 8u * 8u * 8u;
        bm_porous_biot_desc d3 = bm_porous_biot_desc_default(
            8u, 8u, 8u, 2u, BM_POROUS_BIOT_CONSOLIDATION);
        d3.dt = 0.05f; d3.n_fs_iters = 2u; d3.lin_iters = 16u; d3.sigma_top = 4.0f;
        float *p3 = (float *)calloc(n3, sizeof(float));
        float *u3r = (float *)malloc(3u * n3 * sizeof(float));
        float *p3r = (float *)malloc(n3 * sizeof(float));
        float *t3r = (float *)malloc(6u * n3 * sizeof(float));
        CHECK(bm_cpu_porous_biot_f32(&d3, p3, NULL, NULL, NULL, u3r, p3r, t3r,
                                     NULL, NULL, NULL) == BM_OK,
              "hw biot 3D ref");
        id<MTLBuffer> b_p3 = mk_sh(dev, p3, n3 * 4u);
        id<MTLBuffer> b_u3o = mk_sh(dev, NULL, 3u * n3 * 4u);
        id<MTLBuffer> b_p3o = mk_sh(dev, NULL, n3 * 4u);
        id<MTLBuffer> b_t3o = mk_sh(dev, NULL, 6u * n3 * 4u);
        CHECK(bm_gpu_porous_biot_f32(
                  c_gpu, &d3, (__bridge void *)b_p3, NULL, NULL, NULL,
                  (__bridge void *)b_u3o, (__bridge void *)b_p3o,
                  (__bridge void *)b_t3o, NULL, NULL, NULL) == BM_OK,
              "hw biot 3D gpu");
        CHECK(rel_l2((const float *)b_u3o.contents, u3r, 3u * n3) < 1e-4 &&
                  rel_l2((const float *)b_p3o.contents, p3r, n3) < 1e-4 &&
                  rel_l2((const float *)b_t3o.contents, t3r, 6u * n3) < 1e-4,
              "hw biot 3D u=%g p=%g t=%g",
              rel_l2((const float *)b_u3o.contents, u3r, 3u * n3),
              rel_l2((const float *)b_p3o.contents, p3r, n3),
              rel_l2((const float *)b_t3o.contents, t3r, 6u * n3));
        free(pi); free(ui); free(bf); free(fg); free(ref_u); free(ref_p);
        free(ref_ts); free(ref_es); free(p3); free(u3r); free(p3r); free(t3r);
    }

    // 4. Dual-Porosity: 1D SRAM PCR (nx=256), 1D large (nx=1030), dual-perm, 2D
    {
        const uint32_t B = 32u, nx = 256u;
        const size_t n = (size_t)B * nx;
        bm_porous_dual_poro_desc d = bm_porous_dual_poro_desc_default(
            B, 1u, nx, 24u, BM_POROUS_DP_DIRICHLET_BOTH);
        d.p_bc = 1.0f;
        float *pf = (float *)malloc(n * sizeof(float));
        float *pm = (float *)malloc(n * sizeof(float));
        float *kf = (float *)malloc(n * sizeof(float));
        float *sf = (float *)malloc(n * sizeof(float));
        float *sm = (float *)malloc(n * sizeof(float));
        float *qsrc = (float *)malloc(n * sizeof(float));
        float *ref_pf = (float *)malloc(n * sizeof(float));
        float *ref_pm = (float *)malloc(n * sizeof(float));
        for (size_t i = 0u; i < n; i++) {
            pf[i] = 5.0f + (float)rng_u01(&seed);
            pm[i] = 2.0f + (float)rng_u01(&seed);
            kf[i] = 0.5f + 2.0f * (float)rng_u01(&seed);
            sf[i] = 0.1f + 0.1f * (float)rng_u01(&seed);
            sm[i] = 0.6f + 0.2f * (float)rng_u01(&seed);
            qsrc[i] = 0.05f * (float)(rng_u01(&seed) - 0.5);
        }
        CHECK(bm_cpu_porous_dual_poro_f32(&d, pf, pm, kf, sf, sm, qsrc, ref_pf,
                                          ref_pm, NULL, NULL) == BM_OK,
              "hw dp 1D ref");
        id<MTLBuffer> b_pf = mk_sh(dev, pf, n * 4u);
        id<MTLBuffer> b_pm = mk_sh(dev, pm, n * 4u);
        id<MTLBuffer> b_kf = mk_sh(dev, kf, n * 4u);
        id<MTLBuffer> b_sf = mk_sh(dev, sf, n * 4u);
        id<MTLBuffer> b_sm = mk_sh(dev, sm, n * 4u);
        id<MTLBuffer> b_q = mk_sh(dev, qsrc, n * 4u);
        id<MTLBuffer> b_pfo = mk_sh(dev, NULL, n * 4u);
        id<MTLBuffer> b_pmo = mk_sh(dev, NULL, n * 4u);
        for (int m = 0; m < 4; m++) {
            CHECK(bm_gpu_porous_dual_poro_f32(
                      ctxs[m], &d, (__bridge void *)b_pf, (__bridge void *)b_pm,
                      (__bridge void *)b_kf, (__bridge void *)b_sf,
                      (__bridge void *)b_sm, (__bridge void *)b_q,
                      (__bridge void *)b_pfo, (__bridge void *)b_pmo, NULL,
                      NULL) == BM_OK,
                  "hw dp 1D %s", mnames[m]);
            CHECK(rel_l2((const float *)b_pfo.contents, ref_pf, n) < 1e-5 &&
                      rel_l2((const float *)b_pmo.contents, ref_pm, n) < 1e-5,
                  "hw dp 1D %s pf=%g pm=%g", mnames[m],
                  rel_l2((const float *)b_pfo.contents, ref_pf, n),
                  rel_l2((const float *)b_pmo.contents, ref_pm, n));
        }
        // Dual-perm (k_mat_flow > 0) + 1D nx=1030 (> 1024 fallback) + 2D
        d.k_mat_flow = 0.08f;
        CHECK(bm_cpu_porous_dual_poro_f32(&d, pf, pm, kf, sf, sm, qsrc, ref_pf,
                                          ref_pm, NULL, NULL) == BM_OK,
              "hw dp dual-perm ref");
        CHECK(bm_gpu_porous_dual_poro_f32(
                  c_gpu, &d, (__bridge void *)b_pf, (__bridge void *)b_pm,
                  (__bridge void *)b_kf, (__bridge void *)b_sf,
                  (__bridge void *)b_sm, (__bridge void *)b_q,
                  (__bridge void *)b_pfo, (__bridge void *)b_pmo, NULL,
                  NULL) == BM_OK,
              "hw dp dual-perm gpu");
        CHECK(rel_l2((const float *)b_pfo.contents, ref_pf, n) < 1e-4 &&
                  rel_l2((const float *)b_pmo.contents, ref_pm, n) < 1e-4,
              "hw dp dual-perm pf=%g pm=%g",
              rel_l2((const float *)b_pfo.contents, ref_pf, n),
              rel_l2((const float *)b_pmo.contents, ref_pm, n));

        bm_porous_dual_poro_desc d2 = bm_porous_dual_poro_desc_default(
            8u, 16u, 16u, 6u, BM_POROUS_DP_NEUMANN);
        const size_t n2 = 8u * 16u * 16u;
        CHECK(bm_cpu_porous_dual_poro_f32(&d2, pf, pm, kf, sf, sm, qsrc, ref_pf,
                                          ref_pm, NULL, NULL) == BM_OK,
              "hw dp 2D ref");
        CHECK(bm_gpu_porous_dual_poro_f32(
                  c_het, &d2, (__bridge void *)b_pf, (__bridge void *)b_pm,
                  (__bridge void *)b_kf, (__bridge void *)b_sf,
                  (__bridge void *)b_sm, (__bridge void *)b_q,
                  (__bridge void *)b_pfo, (__bridge void *)b_pmo, NULL,
                  NULL) == BM_OK,
              "hw dp 2D het");
        CHECK(rel_l2((const float *)b_pfo.contents, ref_pf, n2) < 1e-4 &&
                  rel_l2((const float *)b_pmo.contents, ref_pm, n2) < 1e-4,
              "hw dp 2D pf=%g pm=%g",
              rel_l2((const float *)b_pfo.contents, ref_pf, n2),
              rel_l2((const float *)b_pmo.contents, ref_pm, n2));

        bm_porous_dual_poro_desc dl = bm_porous_dual_poro_desc_default(
            2u, 1u, 1030u, 6u, BM_POROUS_DP_DIRICHLET_RIGHT);
        const size_t nl = 2u * 1030u;
        CHECK(bm_cpu_porous_dual_poro_f32(&dl, pf, pm, kf, sf, sm, NULL, ref_pf,
                                          ref_pm, NULL, NULL) == BM_OK,
              "hw dp nx1030 ref");
        CHECK(bm_gpu_porous_dual_poro_f32(
                  c_gpu, &dl, (__bridge void *)b_pf, (__bridge void *)b_pm,
                  (__bridge void *)b_kf, (__bridge void *)b_sf,
                  (__bridge void *)b_sm, NULL, (__bridge void *)b_pfo,
                  (__bridge void *)b_pmo, NULL, NULL) == BM_OK,
              "hw dp nx1030 gpu");
        CHECK(rel_l2((const float *)b_pfo.contents, ref_pf, nl) < 1e-5,
              "hw dp nx1030 pf=%g",
              rel_l2((const float *)b_pfo.contents, ref_pf, nl));

        free(pf); free(pm); free(kf); free(sf); free(sm); free(qsrc);
        free(ref_pf); free(ref_pm);
    }

    // 5. Transport: uniform Van Leer + SSP-RK2, and heterogeneous Superbee + Langmuir + decay
    {
        const uint32_t nx = 16u, ny = 16u, nz = 12u;
        const size_t n = (size_t)nx * ny * nz;
        bm_porous_transport_desc d = bm_porous_transport_desc_default(
            nz, ny, nx, 8u, BM_POROUS_TVD_VAN_LEER, BM_POROUS_SORP_LINEAR,
            BM_POROUS_TRANS_INLET_X);
        d.flags = BM_POROUS_TRANS_SSPRK2;
        d.dt = 0.04f; d.vx0 = 0.8f; d.vy0 = 0.2f; d.vz0 = -0.1f;
        float *ci = (float *)malloc(n * sizeof(float));
        float *vx = (float *)malloc(n * sizeof(float));
        float *vy = (float *)malloc(n * sizeof(float));
        float *vz = (float *)malloc(n * sizeof(float));
        float *src = (float *)malloc(n * sizeof(float));
        float *ref_c = (float *)malloc(n * sizeof(float));
        for (size_t i = 0u; i < n; i++) {
            ci[i] = (float)rng_u01(&seed);
            vx[i] = (float)(0.7 * (rng_u01(&seed) - 0.5));
            vy[i] = (float)(0.7 * (rng_u01(&seed) - 0.5));
            vz[i] = (float)(0.7 * (rng_u01(&seed) - 0.5));
            src[i] = 0.02f * (float)rng_u01(&seed);
        }
        CHECK(bm_cpu_porous_transport_f32(&d, ci, NULL, NULL, NULL, NULL, ref_c,
                                          NULL, NULL) == BM_OK,
              "hw trans unif ref");
        id<MTLBuffer> b_ci = mk_sh(dev, ci, n * 4u);
        id<MTLBuffer> b_vx = mk_sh(dev, vx, n * 4u);
        id<MTLBuffer> b_vy = mk_sh(dev, vy, n * 4u);
        id<MTLBuffer> b_vz = mk_sh(dev, vz, n * 4u);
        id<MTLBuffer> b_sr = mk_sh(dev, src, n * 4u);
        id<MTLBuffer> b_co = mk_sh(dev, NULL, n * 4u);
        for (int m = 0; m < 4; m++) {
            CHECK(bm_gpu_porous_transport_f32(
                      ctxs[m], &d, (__bridge void *)b_ci, NULL, NULL, NULL,
                      NULL, (__bridge void *)b_co, NULL, NULL) == BM_OK,
                  "hw trans unif %s", mnames[m]);
            CHECK(rel_l2((const float *)b_co.contents, ref_c, n) < 1e-5,
                  "hw trans unif %s rel=%g", mnames[m],
                  rel_l2((const float *)b_co.contents, ref_c, n));
        }
        // Heterogeneous velocity + Superbee + Langmuir + decay + CLOSED
        d.limiter = BM_POROUS_TVD_SUPERBEE;
        d.sorption = BM_POROUS_SORP_LANGMUIR;
        d.bc = BM_POROUS_TRANS_CLOSED;
        d.q_max = 1.5f; d.k_langmuir = 1.2f; d.decay_lambda = 0.05f;
        CHECK(bm_cpu_porous_transport_f32(&d, ci, vx, vy, vz, src, ref_c, NULL,
                                          NULL) == BM_OK,
              "hw trans hetv ref");
        CHECK(bm_gpu_porous_transport_f32(
                  c_gpu, &d, (__bridge void *)b_ci, (__bridge void *)b_vx,
                  (__bridge void *)b_vy, (__bridge void *)b_vz,
                  (__bridge void *)b_sr, (__bridge void *)b_co, NULL,
                  NULL) == BM_OK,
              "hw trans hetv gpu");
        CHECK(rel_l2((const float *)b_co.contents, ref_c, n) < 1e-5,
              "hw trans hetv rel=%g",
              rel_l2((const float *)b_co.contents, ref_c, n));
        // PERIODIC + Upwind
        d.limiter = BM_POROUS_TVD_UPWIND;
        d.bc = BM_POROUS_TRANS_PERIODIC;
        d.flags = 0u;
        CHECK(bm_cpu_porous_transport_f32(&d, ci, NULL, NULL, NULL, NULL, ref_c,
                                          NULL, NULL) == BM_OK,
              "hw trans per ref");
        CHECK(bm_gpu_porous_transport_f32(
                  c_gpu, &d, (__bridge void *)b_ci, NULL, NULL, NULL, NULL,
                  (__bridge void *)b_co, NULL, NULL) == BM_OK,
              "hw trans per gpu");
        CHECK(rel_l2((const float *)b_co.contents, ref_c, n) < 1e-5,
              "hw trans per rel=%g",
              rel_l2((const float *)b_co.contents, ref_c, n));
        free(ci); free(vx); free(vy); free(vz); free(src); free(ref_c);
    }

    // 6. ES-MDA: Peaceman (M=64, Ne=64, Nd=16 -> MMA + SRAM Cholesky),
    //    Linear EXACT_COV (M=70, Ne=70, Nd=8 -> ragged MMA), Nd=72 (>64 global Cholesky)
    {
        const uint32_t B = 8u, M = 64u, Ne = 64u, Nd = 16u, Na = 4u;
        bm_porous_esmda_desc d = bm_porous_esmda_desc_default(
            B, M, Ne, Nd, Na, BM_POROUS_ESMDA_PEACEMAN);
        const size_t mn = (size_t)B * M * Ne;
        const size_t dn = (size_t)B * Nd * Ne;
        float *mi = (float *)malloc(mn * sizeof(float));
        float *ob = (float *)malloc((size_t)B * Nd * sizeof(float));
        float *sd = (float *)malloc((size_t)B * Nd * sizeof(float));
        float *ref_m = (float *)malloc(mn * sizeof(float));
        float *ref_d = (float *)malloc(dn * sizeof(float));
        float *ref_r0 = (float *)malloc(Nd * sizeof(float));
        float *ref_ms = (float *)malloc((size_t)B * (Na + 1u) * sizeof(float));
        uint32_t wc[16];
        float wg[16 * 7];
        for (size_t i = 0u; i < mn; i++) mi[i] = 0.25f * (float)(rng_u01(&seed) - 0.5);
        for (size_t i = 0u; i < (size_t)B * Nd; i++) {
            ob[i] = 30.0f + 5.0f * (float)rng_u01(&seed);
            sd[i] = 2.0f;
        }
        for (uint32_t w = 0u; w < Nd; w++) {
            wc[w] = w * 3u;
            wg[w * 7u + 0u] = 20.0f; wg[w * 7u + 1u] = 20.0f;
            wg[w * 7u + 2u] = 10.0f; wg[w * 7u + 3u] = 1.0f + 0.2f * (float)w;
            wg[w * 7u + 4u] = 0.1f; wg[w * 7u + 5u] = 0.1f; wg[w * 7u + 6u] = 3.0f;
        }
        CHECK(bm_cpu_porous_esmda_f32(&d, mi, ob, sd, NULL, wc, wg, NULL, ref_m,
                                      ref_d, ref_r0, ref_ms, NULL, NULL) == BM_OK,
              "hw esmda pm ref");
        id<MTLBuffer> b_mi = mk_sh(dev, mi, mn * 4u);
        id<MTLBuffer> b_ob = mk_sh(dev, ob, (size_t)B * Nd * 4u);
        id<MTLBuffer> b_sd = mk_sh(dev, sd, (size_t)B * Nd * 4u);
        id<MTLBuffer> b_wc = mk_sh(dev, wc, sizeof wc);
        id<MTLBuffer> b_wg = mk_sh(dev, wg, sizeof wg);
        id<MTLBuffer> b_mo = mk_sh(dev, NULL, mn * 4u);
        id<MTLBuffer> b_do = mk_sh(dev, NULL, dn * 4u);
        id<MTLBuffer> b_r0 = mk_sh(dev, NULL, Nd * 4u);
        id<MTLBuffer> b_ms = mk_sh(dev, NULL, (size_t)B * (Na + 1u) * 4u);
        for (int m = 0; m < 4; m++) {
            CHECK(bm_gpu_porous_esmda_f32(
                      ctxs[m], &d, (__bridge void *)b_mi, (__bridge void *)b_ob,
                      (__bridge void *)b_sd, NULL, (__bridge void *)b_wc,
                      (__bridge void *)b_wg, NULL, (__bridge void *)b_mo,
                      (__bridge void *)b_do, (__bridge void *)b_r0,
                      (__bridge void *)b_ms, NULL, NULL) == BM_OK,
                  "hw esmda pm %s", mnames[m]);
            CHECK(rel_l2((const float *)b_mo.contents, ref_m, mn) < 5e-4 &&
                      rel_l2((const float *)b_do.contents, ref_d, dn) < 5e-4 &&
                      rel_l2((const float *)b_r0.contents, ref_r0, Nd) < 1e-6 &&
                      rel_l2((const float *)b_ms.contents, ref_ms,
                             (size_t)B * (Na + 1u)) < 5e-4,
                  "hw esmda pm %s m=%g d=%g r0=%g ms=%g", mnames[m],
                  rel_l2((const float *)b_mo.contents, ref_m, mn),
                  rel_l2((const float *)b_do.contents, ref_d, dn),
                  rel_l2((const float *)b_r0.contents, ref_r0, Nd),
                  rel_l2((const float *)b_ms.contents, ref_ms,
                         (size_t)B * (Na + 1u)));
        }

        // Linear EXACT_COV ragged M=70, Ne=70, Nd=8
        bm_porous_esmda_desc ld = bm_porous_esmda_desc_default(
            2u, 70u, 70u, 8u, 3u, BM_POROUS_ESMDA_LINEAR);
        ld.flags = BM_POROUS_ESMDA_EXACT_COV;
        const size_t lmn = 2u * 70u * 70u;
        float *lmi = (float *)malloc(lmn * sizeof(float));
        float *lmo = (float *)malloc(lmn * sizeof(float));
        float *lh = (float *)malloc(8u * 70u * sizeof(float));
        for (size_t i = 0u; i < lmn; i++) lmi[i] = 0.4f * (float)(rng_u01(&seed) - 0.5);
        for (size_t i = 0u; i < 8u * 70u; i++) lh[i] = 0.3f * (float)(rng_u01(&seed) - 0.5);
        CHECK(bm_cpu_porous_esmda_f32(&ld, lmi, ob, sd, NULL, NULL, NULL, lh,
                                      lmo, NULL, NULL, NULL, NULL, NULL) == BM_OK,
              "hw esmda lin ref");
        id<MTLBuffer> bl_mi = mk_sh(dev, lmi, lmn * 4u);
        id<MTLBuffer> bl_h = mk_sh(dev, lh, 8u * 70u * 4u);
        id<MTLBuffer> bl_mo = mk_sh(dev, NULL, lmn * 4u);
        CHECK(bm_gpu_porous_esmda_f32(
                  c_gpu, &ld, (__bridge void *)bl_mi, (__bridge void *)b_ob,
                  (__bridge void *)b_sd, NULL, NULL, NULL, (__bridge void *)bl_h,
                  (__bridge void *)bl_mo, NULL, NULL, NULL, NULL, NULL) == BM_OK,
              "hw esmda lin gpu");
        CHECK(rel_l2((const float *)bl_mo.contents, lmo, lmn) < 1e-3,
              "hw esmda lin rel=%g",
              rel_l2((const float *)bl_mo.contents, lmo, lmn));

        // Nd = 72 > 64 global Cholesky fallback
        bm_porous_esmda_desc gd = bm_porous_esmda_desc_default(
            2u, 32u, 80u, 72u, 2u, BM_POROUS_ESMDA_LINEAR);
        const size_t gmn = 2u * 32u * 80u;
        float *gmi = (float *)malloc(gmn * sizeof(float));
        float *gmo = (float *)malloc(gmn * sizeof(float));
        float *gh = (float *)malloc(72u * 32u * sizeof(float));
        float *gob = (float *)malloc(2u * 72u * sizeof(float));
        float *gsd = (float *)malloc(2u * 72u * sizeof(float));
        for (size_t i = 0u; i < gmn; i++) gmi[i] = 0.2f * (float)(rng_u01(&seed) - 0.5);
        for (size_t i = 0u; i < 72u * 32u; i++) gh[i] = 0.2f * (float)(rng_u01(&seed) - 0.5);
        for (size_t i = 0u; i < 2u * 72u; i++) { gob[i] = 1.0f; gsd[i] = 0.5f; }
        CHECK(bm_cpu_porous_esmda_f32(&gd, gmi, gob, gsd, NULL, NULL, NULL, gh,
                                      gmo, NULL, NULL, NULL, NULL, NULL) == BM_OK,
              "hw esmda nd72 ref");
        id<MTLBuffer> bg_mi = mk_sh(dev, gmi, gmn * 4u);
        id<MTLBuffer> bg_h = mk_sh(dev, gh, 72u * 32u * 4u);
        id<MTLBuffer> bg_ob = mk_sh(dev, gob, 2u * 72u * 4u);
        id<MTLBuffer> bg_sd = mk_sh(dev, gsd, 2u * 72u * 4u);
        id<MTLBuffer> bg_mo = mk_sh(dev, NULL, gmn * 4u);
        CHECK(bm_gpu_porous_esmda_f32(
                  c_gpu, &gd, (__bridge void *)bg_mi, (__bridge void *)bg_ob,
                  (__bridge void *)bg_sd, NULL, NULL, NULL, (__bridge void *)bg_h,
                  (__bridge void *)bg_mo, NULL, NULL, NULL, NULL, NULL) == BM_OK,
              "hw esmda nd72 gpu");
        CHECK(rel_l2((const float *)bg_mo.contents, gmo, gmn) < 1e-3,
              "hw esmda nd72 rel=%g",
              rel_l2((const float *)bg_mo.contents, gmo, gmn));

        free(mi); free(ob); free(sd); free(ref_m); free(ref_d); free(ref_r0);
        free(ref_ms); free(lmi); free(lmo); free(lh);
        free(gmi); free(gmo); free(gh); free(gob); free(gsd);
    }
    (void)q;
}

static void test_hw_private_and_validation(id<MTLDevice> dev,
                                           id<MTLCommandQueue> q,
                                           bm_gpu_porous *c_cpu,
                                           bm_gpu_porous *c_gpu,
                                           bm_gpu_porous *c_het,
                                           bm_gpu_porous *c_auto)
{
    bm_porous_info info;

    // 1. Darcy3D Private 4-mode + NONFINITE > RANGE (info==NULL & !=NULL) + undersized optional
    {
        const size_t n = 64u;
        bm_porous_darcy3d_desc d =
            bm_porous_darcy3d_desc_default(1u, 4u, 4u, 4u, BM_POROUS_DARCY_DIRICHLET_X);
        float perm[64], rhs[64], ref[64], got[64];
        for (size_t i = 0u; i < n; i++) { perm[i] = 1.5f; rhs[i] = 0.0f; }
        CHECK(bm_cpu_porous_darcy3d_f32(&d, perm, rhs, NULL, NULL, ref, NULL,
                                        NULL, NULL, NULL, NULL) == BM_OK,
              "priv darcy ref");
        id<MTLBuffer> pp = mk_priv_from(dev, q, perm, sizeof perm);
        id<MTLBuffer> pr = mk_priv_from(dev, q, rhs, sizeof rhs);
        id<MTLBuffer> po = mk_priv_from(dev, q, NULL, sizeof ref);
        CHECK(bm_gpu_porous_darcy3d_f32(c_cpu, &d, (__bridge void *)pp,
                                        (__bridge void *)pr, NULL, NULL,
                                        (__bridge void *)po, NULL, NULL, NULL,
                                        NULL, NULL) == BM_ERR_ARG,
              "priv darcy CPU rejects");
        CHECK(bm_gpu_porous_darcy3d_f32(c_het, &d, (__bridge void *)pp,
                                        (__bridge void *)pr, NULL, NULL,
                                        (__bridge void *)po, NULL, NULL, NULL,
                                        NULL, NULL) == BM_ERR_ARG,
              "priv darcy HETERO rejects");
        CHECK(bm_gpu_porous_darcy3d_f32(c_gpu, &d, (__bridge void *)pp,
                                        (__bridge void *)pr, NULL, NULL,
                                        (__bridge void *)po, NULL, NULL, NULL,
                                        NULL, &info) == BM_OK,
              "priv darcy GPU ok");
        read_priv(dev, q, po, got, sizeof got);
        CHECK(rel_l2(got, ref, n) < 1e-5, "priv darcy GPU parity=%g",
              rel_l2(got, ref, n));
        CHECK(bm_gpu_porous_darcy3d_f32(c_auto, &d, (__bridge void *)pp,
                                        (__bridge void *)pr, NULL, NULL,
                                        (__bridge void *)po, NULL, NULL, NULL,
                                        NULL, NULL) == BM_OK,
              "priv darcy AUTO ok");
        // Undersized optional ux_out_buf checked BEFORE BM_POROUS_CPU
        id<MTLBuffer> sp = mk_sh(dev, perm, sizeof perm);
        id<MTLBuffer> sr = mk_sh(dev, rhs, sizeof rhs);
        id<MTLBuffer> so = mk_sh(dev, NULL, sizeof ref);
        id<MTLBuffer> tiny = mk_sh(dev, NULL, 16u);
        CHECK(bm_gpu_porous_darcy3d_f32(c_cpu, &d, (__bridge void *)sp,
                                        (__bridge void *)sr, NULL, NULL,
                                        (__bridge void *)so,
                                        (__bridge void *)tiny, NULL, NULL, NULL,
                                        NULL) == BM_ERR_ARG,
              "darcy undersized optional ux on CPU");
        // Private NONFINITE > RANGE (both info==NULL and info!=NULL)
        perm[0] = -1.0f; rhs[63] = NAN;
        id<MTLBuffer> bpp = mk_priv_from(dev, q, perm, sizeof perm);
        id<MTLBuffer> bpr = mk_priv_from(dev, q, rhs, sizeof rhs);
        CHECK(bm_gpu_porous_darcy3d_f32(c_gpu, &d, (__bridge void *)bpp,
                                        (__bridge void *)bpr, NULL, NULL,
                                        (__bridge void *)po, NULL, NULL, NULL,
                                        NULL, NULL) == BM_ERR_NONFINITE,
              "priv darcy NONFINITE>RANGE info==NULL");
        CHECK(bm_gpu_porous_darcy3d_f32(c_gpu, &d, (__bridge void *)bpp,
                                        (__bridge void *)bpr, NULL, NULL,
                                        (__bridge void *)po, NULL, NULL, NULL,
                                        NULL, &info) == BM_ERR_NONFINITE,
              "priv darcy NONFINITE>RANGE info!=NULL");
        rhs[63] = 0.0f;
        bpr = mk_priv_from(dev, q, rhs, sizeof rhs);
        CHECK(bm_gpu_porous_darcy3d_f32(c_gpu, &d, (__bridge void *)bpp,
                                        (__bridge void *)bpr, NULL, NULL,
                                        (__bridge void *)po, NULL, NULL, NULL,
                                        NULL, NULL) == BM_ERR_RANGE,
              "priv darcy RANGE");
    }

    // 2. IMPES Private 4-mode + NONFINITE > RANGE
    {
        bm_porous_impes_desc d =
            bm_porous_impes_desc_default(1u, 4u, 8u, 2u, BM_POROUS_IMPES_FLUX_X);
        float perm[32], phi[32], swi[32], ref_p[32], ref_s[32], got[32];
        for (int i = 0; i < 32; i++) { perm[i] = 1.0f; phi[i] = 0.25f; swi[i] = 0.25f; }
        CHECK(bm_cpu_porous_impes_f32(&d, perm, phi, swi, NULL, ref_p, ref_s,
                                      NULL, NULL) == BM_OK,
              "priv impes ref");
        id<MTLBuffer> bp = mk_priv_from(dev, q, perm, sizeof perm);
        id<MTLBuffer> bph = mk_priv_from(dev, q, phi, sizeof phi);
        id<MTLBuffer> bsw = mk_priv_from(dev, q, swi, sizeof swi);
        id<MTLBuffer> bpo = mk_priv_from(dev, q, NULL, sizeof ref_p);
        id<MTLBuffer> bso = mk_priv_from(dev, q, NULL, sizeof ref_s);
        CHECK(bm_gpu_porous_impes_f32(c_cpu, &d, (__bridge void *)bp,
                                      (__bridge void *)bph, (__bridge void *)bsw,
                                      NULL, (__bridge void *)bpo,
                                      (__bridge void *)bso, NULL, NULL) == BM_ERR_ARG,
              "priv impes CPU rejects");
        CHECK(bm_gpu_porous_impes_f32(c_het, &d, (__bridge void *)bp,
                                      (__bridge void *)bph, (__bridge void *)bsw,
                                      NULL, (__bridge void *)bpo,
                                      (__bridge void *)bso, NULL, NULL) == BM_ERR_ARG,
              "priv impes HETERO rejects");
        CHECK(bm_gpu_porous_impes_f32(c_gpu, &d, (__bridge void *)bp,
                                      (__bridge void *)bph, (__bridge void *)bsw,
                                      NULL, (__bridge void *)bpo,
                                      (__bridge void *)bso, NULL, NULL) == BM_OK,
              "priv impes GPU ok");
        read_priv(dev, q, bso, got, sizeof got);
        CHECK(rel_l2(got, ref_s, 32u) < 1e-4, "priv impes GPU parity");
        CHECK(bm_gpu_porous_impes_f32(c_auto, &d, (__bridge void *)bp,
                                      (__bridge void *)bph, (__bridge void *)bsw,
                                      NULL, (__bridge void *)bpo,
                                      (__bridge void *)bso, NULL, &info) == BM_OK,
              "priv impes AUTO ok");
        phi[0] = 0.0f; swi[31] = INFINITY;
        bph = mk_priv_from(dev, q, phi, sizeof phi);
        bsw = mk_priv_from(dev, q, swi, sizeof swi);
        CHECK(bm_gpu_porous_impes_f32(c_gpu, &d, (__bridge void *)bp,
                                      (__bridge void *)bph, (__bridge void *)bsw,
                                      NULL, (__bridge void *)bpo,
                                      (__bridge void *)bso, NULL,
                                      NULL) == BM_ERR_NONFINITE,
              "priv impes NONFINITE>RANGE");
    }

    // 3. Biot Private 4-mode + NONFINITE
    {
        bm_porous_biot_desc d =
            bm_porous_biot_desc_default(1u, 4u, 4u, 1u, BM_POROUS_BIOT_CONSOLIDATION);
        float pi[16] = {0}, ref_u[32], ref_p[16], got_p[16];
        CHECK(bm_cpu_porous_biot_f32(&d, pi, NULL, NULL, NULL, ref_u, ref_p,
                                     NULL, NULL, NULL, NULL) == BM_OK,
              "priv biot ref");
        id<MTLBuffer> bpi = mk_priv_from(dev, q, pi, sizeof pi);
        id<MTLBuffer> buo = mk_priv_from(dev, q, NULL, sizeof ref_u);
        id<MTLBuffer> bpo = mk_priv_from(dev, q, NULL, sizeof ref_p);
        CHECK(bm_gpu_porous_biot_f32(c_cpu, &d, (__bridge void *)bpi, NULL,
                                     NULL, NULL, (__bridge void *)buo,
                                     (__bridge void *)bpo, NULL, NULL, NULL,
                                     NULL) == BM_ERR_ARG,
              "priv biot CPU rejects");
        CHECK(bm_gpu_porous_biot_f32(c_het, &d, (__bridge void *)bpi, NULL,
                                     NULL, NULL, (__bridge void *)buo,
                                     (__bridge void *)bpo, NULL, NULL, NULL,
                                     NULL) == BM_ERR_ARG,
              "priv biot HETERO rejects");
        CHECK(bm_gpu_porous_biot_f32(c_gpu, &d, (__bridge void *)bpi, NULL,
                                     NULL, NULL, (__bridge void *)buo,
                                     (__bridge void *)bpo, NULL, NULL, NULL,
                                     NULL) == BM_OK,
              "priv biot GPU ok");
        read_priv(dev, q, bpo, got_p, sizeof got_p);
        CHECK(rel_l2(got_p, ref_p, 16u) < 1e-4, "priv biot GPU parity");
        CHECK(bm_gpu_porous_biot_f32(c_auto, &d, (__bridge void *)bpi, NULL,
                                     NULL, NULL, (__bridge void *)buo,
                                     (__bridge void *)bpo, NULL, NULL, NULL,
                                     NULL) == BM_OK,
              "priv biot AUTO ok");
        pi[5] = NAN;
        bpi = mk_priv_from(dev, q, pi, sizeof pi);
        CHECK(bm_gpu_porous_biot_f32(c_gpu, &d, (__bridge void *)bpi, NULL,
                                     NULL, NULL, (__bridge void *)buo,
                                     (__bridge void *)bpo, NULL, NULL, NULL,
                                     NULL) == BM_ERR_NONFINITE,
              "priv biot NONFINITE");
    }

    // 4. Dual-Poro Private 4-mode + NONFINITE > RANGE
    {
        bm_porous_dual_poro_desc d =
            bm_porous_dual_poro_desc_default(4u, 1u, 16u, 4u, BM_POROUS_DP_NEUMANN);
        float pf[64], pm[64], kf[64], sf[64], sm[64], rpf[64], rpm[64], got[64];
        for (int i = 0; i < 64; i++) {
            pf[i] = 4.0f; pm[i] = 1.0f; kf[i] = 1.0f; sf[i] = 0.2f; sm[i] = 0.8f;
        }
        CHECK(bm_cpu_porous_dual_poro_f32(&d, pf, pm, kf, sf, sm, NULL, rpf,
                                          rpm, NULL, NULL) == BM_OK,
              "priv dp ref");
        id<MTLBuffer> bpf = mk_priv_from(dev, q, pf, sizeof pf);
        id<MTLBuffer> bpm = mk_priv_from(dev, q, pm, sizeof pm);
        id<MTLBuffer> bkf = mk_priv_from(dev, q, kf, sizeof kf);
        id<MTLBuffer> bsf = mk_priv_from(dev, q, sf, sizeof sf);
        id<MTLBuffer> bsm = mk_priv_from(dev, q, sm, sizeof sm);
        id<MTLBuffer> bpfo = mk_priv_from(dev, q, NULL, sizeof rpf);
        id<MTLBuffer> bpmo = mk_priv_from(dev, q, NULL, sizeof rpm);
        CHECK(bm_gpu_porous_dual_poro_f32(
                  c_cpu, &d, (__bridge void *)bpf, (__bridge void *)bpm,
                  (__bridge void *)bkf, (__bridge void *)bsf,
                  (__bridge void *)bsm, NULL, (__bridge void *)bpfo,
                  (__bridge void *)bpmo, NULL, NULL) == BM_ERR_ARG,
              "priv dp CPU rejects");
        CHECK(bm_gpu_porous_dual_poro_f32(
                  c_het, &d, (__bridge void *)bpf, (__bridge void *)bpm,
                  (__bridge void *)bkf, (__bridge void *)bsf,
                  (__bridge void *)bsm, NULL, (__bridge void *)bpfo,
                  (__bridge void *)bpmo, NULL, NULL) == BM_ERR_ARG,
              "priv dp HETERO rejects");
        CHECK(bm_gpu_porous_dual_poro_f32(
                  c_gpu, &d, (__bridge void *)bpf, (__bridge void *)bpm,
                  (__bridge void *)bkf, (__bridge void *)bsf,
                  (__bridge void *)bsm, NULL, (__bridge void *)bpfo,
                  (__bridge void *)bpmo, NULL, NULL) == BM_OK,
              "priv dp GPU ok");
        read_priv(dev, q, bpfo, got, sizeof got);
        CHECK(rel_l2(got, rpf, 64u) < 1e-5, "priv dp GPU parity");
        CHECK(bm_gpu_porous_dual_poro_f32(
                  c_auto, &d, (__bridge void *)bpf, (__bridge void *)bpm,
                  (__bridge void *)bkf, (__bridge void *)bsf,
                  (__bridge void *)bsm, NULL, (__bridge void *)bpfo,
                  (__bridge void *)bpmo, NULL, NULL) == BM_OK,
              "priv dp AUTO ok");
        kf[0] = -1.0f; pm[63] = NAN;
        bkf = mk_priv_from(dev, q, kf, sizeof kf);
        bpm = mk_priv_from(dev, q, pm, sizeof pm);
        CHECK(bm_gpu_porous_dual_poro_f32(
                  c_gpu, &d, (__bridge void *)bpf, (__bridge void *)bpm,
                  (__bridge void *)bkf, (__bridge void *)bsf,
                  (__bridge void *)bsm, NULL, (__bridge void *)bpfo,
                  (__bridge void *)bpmo, NULL, NULL) == BM_ERR_NONFINITE,
              "priv dp NONFINITE>RANGE");
    }

    // 5. Transport Private 4-mode + NONFINITE > RANGE
    {
        bm_porous_transport_desc d = bm_porous_transport_desc_default(
            4u, 4u, 4u, 2u, BM_POROUS_TVD_VAN_LEER, BM_POROUS_SORP_LINEAR,
            BM_POROUS_TRANS_CLOSED);
        float ci[64], ref[64], got[64];
        for (int i = 0; i < 64; i++) ci[i] = (i & 3) ? 0.5f : 1.0f;
        CHECK(bm_cpu_porous_transport_f32(&d, ci, NULL, NULL, NULL, NULL, ref,
                                          NULL, NULL) == BM_OK,
              "priv trans ref");
        id<MTLBuffer> bci = mk_priv_from(dev, q, ci, sizeof ci);
        id<MTLBuffer> bco = mk_priv_from(dev, q, NULL, sizeof ref);
        CHECK(bm_gpu_porous_transport_f32(c_cpu, &d, (__bridge void *)bci, NULL,
                                          NULL, NULL, NULL, (__bridge void *)bco,
                                          NULL, NULL) == BM_ERR_ARG,
              "priv trans CPU rejects");
        CHECK(bm_gpu_porous_transport_f32(c_het, &d, (__bridge void *)bci, NULL,
                                          NULL, NULL, NULL, (__bridge void *)bco,
                                          NULL, NULL) == BM_ERR_ARG,
              "priv trans HETERO rejects");
        CHECK(bm_gpu_porous_transport_f32(c_gpu, &d, (__bridge void *)bci, NULL,
                                          NULL, NULL, NULL, (__bridge void *)bco,
                                          NULL, NULL) == BM_OK,
              "priv trans GPU ok");
        read_priv(dev, q, bco, got, sizeof got);
        CHECK(rel_l2(got, ref, 64u) < 1e-5, "priv trans GPU parity");
        CHECK(bm_gpu_porous_transport_f32(c_auto, &d, (__bridge void *)bci, NULL,
                                          NULL, NULL, NULL, (__bridge void *)bco,
                                          NULL, NULL) == BM_OK,
              "priv trans AUTO ok");
        ci[0] = -0.5f; ci[63] = NAN;
        bci = mk_priv_from(dev, q, ci, sizeof ci);
        CHECK(bm_gpu_porous_transport_f32(c_gpu, &d, (__bridge void *)bci, NULL,
                                          NULL, NULL, NULL, (__bridge void *)bco,
                                          NULL, NULL) == BM_ERR_NONFINITE,
              "priv trans NONFINITE>RANGE");
    }

    // 6. ES-MDA Private 4-mode + NONFINITE > RANGE
    {
        bm_porous_esmda_desc d = bm_porous_esmda_desc_default(
            1u, 8u, 16u, 4u, 2u, BM_POROUS_ESMDA_LINEAR);
        float mi[128], ob[4] = {1, 2, 3, 4}, sd[4] = {0.5f, 0.5f, 0.5f, 0.5f};
        float hm[32], ref[128], got[128];
        for (int i = 0; i < 128; i++) mi[i] = 0.05f * (float)(i & 15);
        for (int i = 0; i < 32; i++) hm[i] = 0.1f * (float)((i & 7) + 1);
        CHECK(bm_cpu_porous_esmda_f32(&d, mi, ob, sd, NULL, NULL, NULL, hm, ref,
                                      NULL, NULL, NULL, NULL, NULL) == BM_OK,
              "priv esmda ref");
        id<MTLBuffer> bmi = mk_priv_from(dev, q, mi, sizeof mi);
        id<MTLBuffer> bob = mk_priv_from(dev, q, ob, sizeof ob);
        id<MTLBuffer> bsd = mk_priv_from(dev, q, sd, sizeof sd);
        id<MTLBuffer> bhm = mk_priv_from(dev, q, hm, sizeof hm);
        id<MTLBuffer> bmo = mk_priv_from(dev, q, NULL, sizeof ref);
        CHECK(bm_gpu_porous_esmda_f32(
                  c_cpu, &d, (__bridge void *)bmi, (__bridge void *)bob,
                  (__bridge void *)bsd, NULL, NULL, NULL, (__bridge void *)bhm,
                  (__bridge void *)bmo, NULL, NULL, NULL, NULL,
                  NULL) == BM_ERR_ARG,
              "priv esmda CPU rejects");
        CHECK(bm_gpu_porous_esmda_f32(
                  c_het, &d, (__bridge void *)bmi, (__bridge void *)bob,
                  (__bridge void *)bsd, NULL, NULL, NULL, (__bridge void *)bhm,
                  (__bridge void *)bmo, NULL, NULL, NULL, NULL,
                  NULL) == BM_ERR_ARG,
              "priv esmda HETERO rejects");
        CHECK(bm_gpu_porous_esmda_f32(
                  c_gpu, &d, (__bridge void *)bmi, (__bridge void *)bob,
                  (__bridge void *)bsd, NULL, NULL, NULL, (__bridge void *)bhm,
                  (__bridge void *)bmo, NULL, NULL, NULL, NULL, NULL) == BM_OK,
              "priv esmda GPU ok");
        read_priv(dev, q, bmo, got, sizeof got);
        CHECK(rel_l2(got, ref, 128u) < 5e-4, "priv esmda GPU parity");
        CHECK(bm_gpu_porous_esmda_f32(
                  c_auto, &d, (__bridge void *)bmi, (__bridge void *)bob,
                  (__bridge void *)bsd, NULL, NULL, NULL, (__bridge void *)bhm,
                  (__bridge void *)bmo, NULL, NULL, NULL, NULL, NULL) == BM_OK,
              "priv esmda AUTO ok");
        sd[0] = -1.0f; mi[127] = NAN;
        bsd = mk_priv_from(dev, q, sd, sizeof sd);
        bmi = mk_priv_from(dev, q, mi, sizeof mi);
        CHECK(bm_gpu_porous_esmda_f32(
                  c_gpu, &d, (__bridge void *)bmi, (__bridge void *)bob,
                  (__bridge void *)bsd, NULL, NULL, NULL, (__bridge void *)bhm,
                  (__bridge void *)bmo, NULL, NULL, NULL, NULL,
                  NULL) == BM_ERR_NONFINITE,
              "priv esmda NONFINITE>RANGE");
    }
}

static void test_hw_encode_single_cb_off4_and_inflight(id<MTLDevice> dev,
                                                       id<MTLCommandQueue> q,
                                                       bm_gpu_porous *c_gpu)
{
    uint64_t seed = 17711ull;

    // A. Chain ALL 6 _encode APIs into ONE MTLCommandBuffer at off4 = 4u
    //    between 0xA5 guard canaries (ES-MDA at M=64, Ne=64 exercises unaligned
    //    simdgroup_float8x8 fallback!).
    bm_porous_darcy3d_desc d1 =
        bm_porous_darcy3d_desc_default(1u, 4u, 8u, 8u, BM_POROUS_DARCY_DIRICHLET_X);
    const size_t n1 = 4u * 8u * 8u, n1fx = 4u * 8u * 9u;
    float *p1_k = (float *)malloc(n1 * 4u), *p1_r = (float *)calloc(n1, 4u);
    float *p1_ref = (float *)malloc(n1 * 4u), *p1_uxr = (float *)malloc(n1fx * 4u);
    for (size_t i = 0u; i < n1; i++) p1_k[i] = 1.0f + (float)rng_u01(&seed);
    CHECK(bm_cpu_porous_darcy3d_f32(&d1, p1_k, p1_r, NULL, NULL, p1_ref, p1_uxr,
                                    NULL, NULL, NULL, NULL) == BM_OK,
          "enc darcy ref");

    bm_porous_impes_desc d2 =
        bm_porous_impes_desc_default(1u, 8u, 16u, 4u, BM_POROUS_IMPES_FLUX_X);
    const size_t n2 = 8u * 16u;
    float *p2_k = (float *)malloc(n2 * 4u), *p2_ph = (float *)malloc(n2 * 4u);
    float *p2_sw = (float *)malloc(n2 * 4u), *p2_pr = (float *)malloc(n2 * 4u);
    float *p2_sr = (float *)malloc(n2 * 4u);
    for (size_t i = 0u; i < n2; i++) { p2_k[i] = 1.2f; p2_ph[i] = 0.25f; p2_sw[i] = 0.25f; }
    CHECK(bm_cpu_porous_impes_f32(&d2, p2_k, p2_ph, p2_sw, NULL, p2_pr, p2_sr,
                                  NULL, NULL) == BM_OK,
          "enc impes ref");

    bm_porous_biot_desc d3 =
        bm_porous_biot_desc_default(1u, 8u, 8u, 2u, BM_POROUS_BIOT_CONSOLIDATION);
    const size_t n3 = 64u;
    float *p3_pi = (float *)calloc(n3, 4u), *p3_ur = (float *)malloc(2u * n3 * 4u);
    float *p3_pr = (float *)malloc(n3 * 4u), *p3_tr = (float *)malloc(3u * n3 * 4u);
    CHECK(bm_cpu_porous_biot_f32(&d3, p3_pi, NULL, NULL, NULL, p3_ur, p3_pr,
                                 p3_tr, NULL, NULL, NULL) == BM_OK,
          "enc biot ref");

    bm_porous_dual_poro_desc d4 =
        bm_porous_dual_poro_desc_default(8u, 1u, 64u, 8u, BM_POROUS_DP_NEUMANN);
    const size_t n4 = 8u * 64u;
    float *p4_pf = (float *)malloc(n4 * 4u), *p4_pm = (float *)malloc(n4 * 4u);
    float *p4_kf = (float *)malloc(n4 * 4u), *p4_sf = (float *)malloc(n4 * 4u);
    float *p4_sm = (float *)malloc(n4 * 4u), *p4_pfr = (float *)malloc(n4 * 4u);
    float *p4_pmr = (float *)malloc(n4 * 4u);
    for (size_t i = 0u; i < n4; i++) {
        p4_pf[i] = 6.0f + (float)rng_u01(&seed); p4_pm[i] = 1.5f;
        p4_kf[i] = 1.0f; p4_sf[i] = 0.2f; p4_sm[i] = 0.8f;
    }
    CHECK(bm_cpu_porous_dual_poro_f32(&d4, p4_pf, p4_pm, p4_kf, p4_sf, p4_sm,
                                      NULL, p4_pfr, p4_pmr, NULL, NULL) == BM_OK,
          "enc dp ref");

    bm_porous_transport_desc d5 = bm_porous_transport_desc_default(
        8u, 8u, 8u, 4u, BM_POROUS_TVD_VAN_LEER, BM_POROUS_SORP_LINEAR,
        BM_POROUS_TRANS_CLOSED);
    const size_t n5 = 512u;
    float *p5_ci = (float *)malloc(n5 * 4u), *p5_cr = (float *)malloc(n5 * 4u);
    for (size_t i = 0u; i < n5; i++) p5_ci[i] = (float)rng_u01(&seed);
    CHECK(bm_cpu_porous_transport_f32(&d5, p5_ci, NULL, NULL, NULL, NULL, p5_cr,
                                      NULL, NULL) == BM_OK,
          "enc trans ref");

    bm_porous_esmda_desc d6 = bm_porous_esmda_desc_default(
        2u, 64u, 64u, 16u, 2u, BM_POROUS_ESMDA_PEACEMAN);
    const size_t n6 = 2u * 64u * 64u;
    float *p6_mi = (float *)malloc(n6 * 4u), *p6_mr = (float *)malloc(n6 * 4u);
    float p6_ob[32], p6_sd[32], p6_wg[16 * 7], p6_r0r[16];
    uint32_t p6_wc[16];
    for (size_t i = 0u; i < n6; i++) p6_mi[i] = 0.2f * (float)(rng_u01(&seed) - 0.5);
    for (int i = 0; i < 32; i++) { p6_ob[i] = 25.0f; p6_sd[i] = 2.0f; }
    for (uint32_t w = 0u; w < 16u; w++) {
        p6_wc[w] = w * 3u;
        p6_wg[w * 7u + 0u] = 20.0f; p6_wg[w * 7u + 1u] = 20.0f;
        p6_wg[w * 7u + 2u] = 10.0f; p6_wg[w * 7u + 3u] = 1.5f;
        p6_wg[w * 7u + 4u] = 0.1f; p6_wg[w * 7u + 5u] = 0.0f; p6_wg[w * 7u + 6u] = 3.0f;
    }
    CHECK(bm_cpu_porous_esmda_f32(&d6, p6_mi, p6_ob, p6_sd, NULL, p6_wc, p6_wg,
                                  NULL, p6_mr, NULL, p6_r0r, NULL, NULL,
                                  NULL) == BM_OK,
          "enc esmda ref");

    const size_t off4 = 4u;
    id<MTLBuffer> b1k = mk_sh_off4(dev, p1_k, n1 * 4u);
    id<MTLBuffer> b1r = mk_sh_off4(dev, p1_r, n1 * 4u);
    id<MTLBuffer> b1p = mk_sh_off4(dev, NULL, n1 * 4u);
    id<MTLBuffer> b1u = mk_sh_off4(dev, NULL, n1fx * 4u);
    id<MTLBuffer> b1s = mk_sh_off4(dev, NULL, 16u);

    id<MTLBuffer> b2k = mk_sh_off4(dev, p2_k, n2 * 4u);
    id<MTLBuffer> b2ph = mk_sh_off4(dev, p2_ph, n2 * 4u);
    id<MTLBuffer> b2sw = mk_sh_off4(dev, p2_sw, n2 * 4u);
    id<MTLBuffer> b2p = mk_sh_off4(dev, NULL, n2 * 4u);
    id<MTLBuffer> b2so = mk_sh_off4(dev, NULL, n2 * 4u);
    id<MTLBuffer> b2s = mk_sh_off4(dev, NULL, 16u);

    id<MTLBuffer> b3pi = mk_sh_off4(dev, p3_pi, n3 * 4u);
    id<MTLBuffer> b3uo = mk_sh_off4(dev, NULL, 2u * n3 * 4u);
    id<MTLBuffer> b3po = mk_sh_off4(dev, NULL, n3 * 4u);
    id<MTLBuffer> b3to = mk_sh_off4(dev, NULL, 3u * n3 * 4u);
    id<MTLBuffer> b3s = mk_sh_off4(dev, NULL, 16u);

    id<MTLBuffer> b4pf = mk_sh_off4(dev, p4_pf, n4 * 4u);
    id<MTLBuffer> b4pm = mk_sh_off4(dev, p4_pm, n4 * 4u);
    id<MTLBuffer> b4kf = mk_sh_off4(dev, p4_kf, n4 * 4u);
    id<MTLBuffer> b4sf = mk_sh_off4(dev, p4_sf, n4 * 4u);
    id<MTLBuffer> b4sm = mk_sh_off4(dev, p4_sm, n4 * 4u);
    id<MTLBuffer> b4pfo = mk_sh_off4(dev, NULL, n4 * 4u);
    id<MTLBuffer> b4pmo = mk_sh_off4(dev, NULL, n4 * 4u);
    id<MTLBuffer> b4s = mk_sh_off4(dev, NULL, 16u);

    id<MTLBuffer> b5ci = mk_sh_off4(dev, p5_ci, n5 * 4u);
    id<MTLBuffer> b5co = mk_sh_off4(dev, NULL, n5 * 4u);
    id<MTLBuffer> b5s = mk_sh_off4(dev, NULL, 16u);

    id<MTLBuffer> b6mi = mk_sh_off4(dev, p6_mi, n6 * 4u);
    id<MTLBuffer> b6ob = mk_sh_off4(dev, p6_ob, sizeof p6_ob);
    id<MTLBuffer> b6sd = mk_sh_off4(dev, p6_sd, sizeof p6_sd);
    id<MTLBuffer> b6wc = mk_sh_off4(dev, p6_wc, sizeof p6_wc);
    id<MTLBuffer> b6wg = mk_sh_off4(dev, p6_wg, sizeof p6_wg);
    id<MTLBuffer> b6mo = mk_sh_off4(dev, NULL, n6 * 4u);
    id<MTLBuffer> b6r0 = mk_sh_off4(dev, NULL, sizeof p6_r0r);
    id<MTLBuffer> b6s = mk_sh_off4(dev, NULL, 16u);

    id<MTLCommandBuffer> cb = [q commandBuffer];
    CHECK(bm_gpu_porous_darcy3d_f32_encode(
              c_gpu, (__bridge void *)cb, &d1, (__bridge void *)b1k, off4,
              (__bridge void *)b1r, off4, NULL, 0u, NULL, 0u,
              (__bridge void *)b1p, off4, (__bridge void *)b1u, off4, NULL, 0u,
              NULL, 0u, (__bridge void *)b1s, off4) == BM_OK,
          "single-CB encode darcy");
    CHECK(bm_gpu_porous_impes_f32_encode(
              c_gpu, (__bridge void *)cb, &d2, (__bridge void *)b2k, off4,
              (__bridge void *)b2ph, off4, (__bridge void *)b2sw, off4, NULL,
              0u, (__bridge void *)b2p, off4, (__bridge void *)b2so, off4,
              (__bridge void *)b2s, off4) == BM_OK,
          "single-CB encode impes");
    CHECK(bm_gpu_porous_biot_f32_encode(
              c_gpu, (__bridge void *)cb, &d3, (__bridge void *)b3pi, off4,
              NULL, 0u, NULL, 0u, NULL, 0u, (__bridge void *)b3uo, off4,
              (__bridge void *)b3po, off4, (__bridge void *)b3to, off4, NULL,
              0u, (__bridge void *)b3s, off4) == BM_OK,
          "single-CB encode biot");
    CHECK(bm_gpu_porous_dual_poro_f32_encode(
              c_gpu, (__bridge void *)cb, &d4, (__bridge void *)b4pf, off4,
              (__bridge void *)b4pm, off4, (__bridge void *)b4kf, off4,
              (__bridge void *)b4sf, off4, (__bridge void *)b4sm, off4, NULL,
              0u, (__bridge void *)b4pfo, off4, (__bridge void *)b4pmo, off4,
              (__bridge void *)b4s, off4) == BM_OK,
          "single-CB encode dp");
    CHECK(bm_gpu_porous_transport_f32_encode(
              c_gpu, (__bridge void *)cb, &d5, (__bridge void *)b5ci, off4,
              NULL, 0u, NULL, 0u, NULL, 0u, NULL, 0u, (__bridge void *)b5co,
              off4, (__bridge void *)b5s, off4) == BM_OK,
          "single-CB encode trans");
    CHECK(bm_gpu_porous_esmda_f32_encode(
              c_gpu, (__bridge void *)cb, &d6, (__bridge void *)b6mi, off4,
              (__bridge void *)b6ob, off4, (__bridge void *)b6sd, off4, NULL,
              0u, (__bridge void *)b6wc, off4, (__bridge void *)b6wg, off4,
              NULL, 0u, (__bridge void *)b6mo, off4, NULL, 0u,
              (__bridge void *)b6r0, off4, NULL, 0u, (__bridge void *)b6s,
              off4) == BM_OK,
          "single-CB encode esmda");
    [cb commit];
    [cb waitUntilCompleted];
    CHECK(cb.status == MTLCommandBufferStatusCompleted, "single-CB status");

    // Check every guard canary
    CHECK(check_off4_canaries(b1p, n1 * 4u) && check_off4_canaries(b1u, n1fx * 4u) &&
              check_off4_canaries(b1s, 16u),
          "enc darcy off4 canaries");
    CHECK(check_off4_canaries(b2p, n2 * 4u) && check_off4_canaries(b2so, n2 * 4u) &&
              check_off4_canaries(b2s, 16u),
          "enc impes off4 canaries");
    CHECK(check_off4_canaries(b3uo, 2u * n3 * 4u) &&
              check_off4_canaries(b3po, n3 * 4u) &&
              check_off4_canaries(b3to, 3u * n3 * 4u) &&
              check_off4_canaries(b3s, 16u),
          "enc biot off4 canaries");
    CHECK(check_off4_canaries(b4pfo, n4 * 4u) &&
              check_off4_canaries(b4pmo, n4 * 4u) &&
              check_off4_canaries(b4s, 16u),
          "enc dp off4 canaries");
    CHECK(check_off4_canaries(b5co, n5 * 4u) && check_off4_canaries(b5s, 16u),
          "enc trans off4 canaries");
    CHECK(check_off4_canaries(b6mo, n6 * 4u) &&
              check_off4_canaries(b6r0, sizeof p6_r0r) &&
              check_off4_canaries(b6s, 16u),
          "enc esmda off4 canaries");

    // Check output parity & summary buffers
    CHECK(rel_l2((const float *)((const uint8_t *)b1p.contents + 4u), p1_ref, n1) < 1e-4,
          "enc darcy p parity");
    CHECK(rel_l2((const float *)((const uint8_t *)b1u.contents + 4u), p1_uxr, n1fx) < 1e-4,
          "enc darcy ux parity");
    CHECK(rel_l2((const float *)((const uint8_t *)b2so.contents + 4u), p2_sr, n2) < 1e-4,
          "enc impes sw parity");
    CHECK(rel_l2((const float *)((const uint8_t *)b3po.contents + 4u), p3_pr, n3) < 1e-4,
          "enc biot p parity");
    CHECK(rel_l2((const float *)((const uint8_t *)b4pfo.contents + 4u), p4_pfr, n4) < 1e-5,
          "enc dp pf parity");
    CHECK(rel_l2((const float *)((const uint8_t *)b5co.contents + 4u), p5_cr, n5) < 1e-5,
          "enc trans c parity");
    CHECK(rel_l2((const float *)((const uint8_t *)b6mo.contents + 4u), p6_mr, n6) < 5e-4,
          "enc esmda m parity");
    CHECK(rel_l2((const float *)((const uint8_t *)b6r0.contents + 4u), p6_r0r, 16u) < 1e-6,
          "enc esmda r0 parity");

    id<MTLBuffer> sums[6] = {b1s, b2s, b3s, b4s, b5s, b6s};
    for (int i = 0; i < 6; i++) {
        const float *sf = (const float *)((const uint8_t *)sums[i].contents + 4u);
        CHECK(isfinite(sf[0]) && isfinite(sf[1]) && isfinite(sf[2]) &&
                  sf[3] == 0.0f && sf[1] >= 0.0f,
              "enc summary[%d]: rms=%g peak=%g pri=%g st=%g", i, sf[0], sf[1],
              sf[2], sf[3]);
    }

    // B. Pre-encoder atomicity: failing _encode leaves caller CB untouched & committable
    {
        id<MTLCommandBuffer> acb = [q commandBuffer];
        CHECK(bm_gpu_porous_dual_poro_f32_encode(
                  c_gpu, (__bridge void *)acb, &d4, (__bridge void *)b4pf, 2u,
                  (__bridge void *)b4pm, off4, (__bridge void *)b4kf, off4,
                  (__bridge void *)b4sf, off4, (__bridge void *)b4sm, off4,
                  NULL, 0u, (__bridge void *)b4pfo, off4,
                  (__bridge void *)b4pmo, off4, NULL, 0u) == BM_ERR_ARG,
              "pre-encoder misaligned off=2 rejects");
        CHECK(bm_gpu_porous_transport_f32_encode(
                  c_gpu, (__bridge void *)acb, &d5, (__bridge void *)b5ci, off4,
                  NULL, 0u, NULL, 0u, NULL, 0u, NULL, 0u, (__bridge void *)b5s,
                  off4, NULL, 0u) == BM_ERR_ARG,
              "pre-encoder undersized out rejects");
        // Now encode a valid op on the same CB and commit cleanly
        CHECK(bm_gpu_porous_transport_f32_encode(
                  c_gpu, (__bridge void *)acb, &d5, (__bridge void *)b5ci, off4,
                  NULL, 0u, NULL, 0u, NULL, 0u, NULL, 0u, (__bridge void *)b5co,
                  off4, NULL, 0u) == BM_OK,
              "pre-encoder valid follow-up ok");
        [acb commit];
        [acb waitUntilCompleted];
        CHECK(acb.status == MTLCommandBufferStatusCompleted,
              "pre-encoder CB completed cleanly");
    }

    // C. 10 concurrent in-flight CBs (exceeds 8-slot pool -> exercises MTLSharedEvent recycling)
    {
        id<MTLCommandBuffer> cbs[10];
        id<MTLBuffer> outs[10];
        for (int i = 0; i < 10; i++) {
            outs[i] = mk_sh(dev, NULL, n4 * 4u);
            cbs[i] = [q commandBuffer];
            CHECK(bm_gpu_porous_dual_poro_f32_encode(
                      c_gpu, (__bridge void *)cbs[i], &d4,
                      (__bridge void *)b4pf, off4, (__bridge void *)b4pm, off4,
                      (__bridge void *)b4kf, off4, (__bridge void *)b4sf, off4,
                      (__bridge void *)b4sm, off4, NULL, 0u,
                      (__bridge void *)outs[i], 0u, (__bridge void *)b4pmo,
                      off4, NULL, 0u) == BM_OK,
                  "inflight encode %d", i);
            [cbs[i] commit];
        }
        for (int i = 0; i < 10; i++) {
            [cbs[i] waitUntilCompleted];
            CHECK(cbs[i].status == MTLCommandBufferStatusCompleted,
                  "inflight cb %d completed", i);
            CHECK(rel_l2((const float *)outs[i].contents, p4_pfr, n4) < 1e-5,
                  "inflight cb %d parity", i);
        }
    }

    free(p1_k); free(p1_r); free(p1_ref); free(p1_uxr);
    free(p2_k); free(p2_ph); free(p2_sw); free(p2_pr); free(p2_sr);
    free(p3_pi); free(p3_ur); free(p3_pr); free(p3_tr);
    free(p4_pf); free(p4_pm); free(p4_kf); free(p4_sf); free(p4_sm);
    free(p4_pfr); free(p4_pmr);
    free(p5_ci); free(p5_cr);
    free(p6_mi); free(p6_mr);
}

static void test_hw_hetero_splits_and_66_recal(id<MTLDevice> dev,
                                               bm_gpu_porous *c_het)
{
    // Validate set_split error handling
    CHECK(bm_gpu_porous_set_split(NULL, 0.5f) == BM_ERR_ARG, "set_split NULL");
    CHECK(bm_gpu_porous_set_split(c_het, NAN) == BM_ERR_NONFINITE, "set_split NaN");
    CHECK(bm_gpu_porous_set_split(c_het, -0.1f) == BM_ERR_RANGE, "set_split neg");
    CHECK(bm_gpu_porous_set_split(c_het, 1.0f) == BM_ERR_RANGE, "set_split 1.0");

    uint64_t seed = 17712ull;
    const float splits[4] = {0.01f, 0.50f, 0.99f, 0.0f};

    // Dual-poro odd/unaligned (B=33, nx=17) + aligned (B=64, nx=64) + 66-call steady info==NULL
    {
        bm_porous_dual_poro_desc d =
            bm_porous_dual_poro_desc_default(33u, 1u, 17u, 8u, BM_POROUS_DP_NEUMANN);
        const size_t n = 33u * 17u;
        float *pf = (float *)malloc(n * 4u), *pm = (float *)malloc(n * 4u);
        float *kf = (float *)malloc(n * 4u), *sf = (float *)malloc(n * 4u);
        float *sm = (float *)malloc(n * 4u), *rpf = (float *)malloc(n * 4u);
        float *rpm = (float *)malloc(n * 4u);
        for (size_t i = 0u; i < n; i++) {
            pf[i] = 5.0f + (float)rng_u01(&seed); pm[i] = 1.0f;
            kf[i] = 1.0f + (float)rng_u01(&seed); sf[i] = 0.2f; sm[i] = 0.8f;
        }
        CHECK(bm_cpu_porous_dual_poro_f32(&d, pf, pm, kf, sf, sm, NULL, rpf,
                                          rpm, NULL, NULL) == BM_OK,
              "het dp odd ref");
        id<MTLBuffer> bpf = mk_sh(dev, pf, n * 4u), bpm = mk_sh(dev, pm, n * 4u);
        id<MTLBuffer> bkf = mk_sh(dev, kf, n * 4u), bsf = mk_sh(dev, sf, n * 4u);
        id<MTLBuffer> bsm = mk_sh(dev, sm, n * 4u);
        id<MTLBuffer> bpfo = mk_sh(dev, NULL, n * 4u), bpmo = mk_sh(dev, NULL, n * 4u);
        for (int s = 0; s < 4; s++) {
            CHECK(bm_gpu_porous_set_split(c_het, splits[s]) == BM_OK, "set_split");
            CHECK(bm_gpu_porous_dual_poro_f32(
                      c_het, &d, (__bridge void *)bpf, (__bridge void *)bpm,
                      (__bridge void *)bkf, (__bridge void *)bsf,
                      (__bridge void *)bsm, NULL, (__bridge void *)bpfo,
                      (__bridge void *)bpmo, NULL, NULL) == BM_OK,
                  "het dp odd split=%g", splits[s]);
            CHECK(rel_l2((const float *)bpfo.contents, rpf, n) < 1e-5,
                  "het dp odd split=%g parity", splits[s]);
        }

        // 66 steady-state calls with info == NULL to exercise full recalibration cadence
        bm_porous_dual_poro_desc ds =
            bm_porous_dual_poro_desc_default(64u, 1u, 64u, 8u, BM_POROUS_DP_NEUMANN);
        const size_t ns = 64u * 64u;
        float *spf = (float *)malloc(ns * 4u), *spm = (float *)malloc(ns * 4u);
        float *skf = (float *)malloc(ns * 4u), *ssf = (float *)malloc(ns * 4u);
        float *ssm = (float *)malloc(ns * 4u), *srpf = (float *)malloc(ns * 4u);
        float *srpm = (float *)malloc(ns * 4u);
        for (size_t i = 0u; i < ns; i++) {
            spf[i] = 4.0f + (float)rng_u01(&seed); spm[i] = 1.0f;
            skf[i] = 1.0f; ssf[i] = 0.2f; ssm[i] = 0.8f;
        }
        CHECK(bm_cpu_porous_dual_poro_f32(&ds, spf, spm, skf, ssf, ssm, NULL,
                                          srpf, srpm, NULL, NULL) == BM_OK,
              "het dp 66 ref");
        id<MTLBuffer> sbpf = mk_sh(dev, spf, ns * 4u), sbpm = mk_sh(dev, spm, ns * 4u);
        id<MTLBuffer> sbkf = mk_sh(dev, skf, ns * 4u), sbsf = mk_sh(dev, ssf, ns * 4u);
        id<MTLBuffer> sbsm = mk_sh(dev, ssm, ns * 4u);
        id<MTLBuffer> sbpfo = mk_sh(dev, NULL, ns * 4u), sbpmo = mk_sh(dev, NULL, ns * 4u);
        CHECK(bm_gpu_porous_set_split(c_het, 0.0f) == BM_OK, "reset split 0");
        for (int it = 0; it < 66; it++) {
            CHECK(bm_gpu_porous_dual_poro_f32(
                      c_het, &ds, (__bridge void *)sbpf, (__bridge void *)sbpm,
                      (__bridge void *)sbkf, (__bridge void *)sbsf,
                      (__bridge void *)sbsm, NULL, (__bridge void *)sbpfo,
                      (__bridge void *)sbpmo, NULL, NULL) == BM_OK,
                  "het dp 66 iter %d", it);
        }
        CHECK(rel_l2((const float *)sbpfo.contents, srpf, ns) < 1e-5,
              "het dp 66 final parity");

        free(pf); free(pm); free(kf); free(sf); free(sm); free(rpf); free(rpm);
        free(spf); free(spm); free(skf); free(ssf); free(ssm); free(srpf); free(srpm);
    }

    // ES-MDA extreme splits + 66-call steady info == NULL
    {
        bm_porous_esmda_desc ed = bm_porous_esmda_desc_default(
            8u, 32u, 32u, 8u, 2u, BM_POROUS_ESMDA_PEACEMAN);
        const size_t mn = 8u * 32u * 32u;
        float *mi = (float *)malloc(mn * 4u), *ref = (float *)malloc(mn * 4u);
        float ob[64], sd[64], wg[56];
        uint32_t wc[8];
        for (size_t i = 0u; i < mn; i++) mi[i] = 0.2f * (float)(rng_u01(&seed) - 0.5);
        for (int i = 0; i < 64; i++) { ob[i] = 20.0f; sd[i] = 2.0f; }
        for (uint32_t w = 0u; w < 8u; w++) {
            wc[w] = w * 3u;
            wg[w * 7u + 0u] = 20.0f; wg[w * 7u + 1u] = 20.0f;
            wg[w * 7u + 2u] = 10.0f; wg[w * 7u + 3u] = 1.0f;
            wg[w * 7u + 4u] = 0.1f; wg[w * 7u + 5u] = 0.0f; wg[w * 7u + 6u] = 3.0f;
        }
        CHECK(bm_cpu_porous_esmda_f32(&ed, mi, ob, sd, NULL, wc, wg, NULL, ref,
                                      NULL, NULL, NULL, NULL, NULL) == BM_OK,
              "het esmda ref");
        id<MTLBuffer> bmi = mk_sh(dev, mi, mn * 4u);
        id<MTLBuffer> bob = mk_sh(dev, ob, sizeof ob);
        id<MTLBuffer> bsd = mk_sh(dev, sd, sizeof sd);
        id<MTLBuffer> bwc = mk_sh(dev, wc, sizeof wc);
        id<MTLBuffer> bwg = mk_sh(dev, wg, sizeof wg);
        id<MTLBuffer> bmo = mk_sh(dev, NULL, mn * 4u);
        for (int s = 0; s < 4; s++) {
            CHECK(bm_gpu_porous_set_split(c_het, splits[s]) == BM_OK,
                  "het esmda set_split");
            CHECK(bm_gpu_porous_esmda_f32(
                      c_het, &ed, (__bridge void *)bmi, (__bridge void *)bob,
                      (__bridge void *)bsd, NULL, (__bridge void *)bwc,
                      (__bridge void *)bwg, NULL, (__bridge void *)bmo, NULL,
                      NULL, NULL, NULL, NULL) == BM_OK,
                  "het esmda split=%g", splits[s]);
            CHECK(rel_l2((const float *)bmo.contents, ref, mn) < 5e-4,
                  "het esmda split=%g parity", splits[s]);
        }
        CHECK(bm_gpu_porous_set_split(c_het, 0.0f) == BM_OK, "reset esmda split");
        for (int it = 0; it < 66; it++) {
            CHECK(bm_gpu_porous_esmda_f32(
                      c_het, &ed, (__bridge void *)bmi, (__bridge void *)bob,
                      (__bridge void *)bsd, NULL, (__bridge void *)bwc,
                      (__bridge void *)bwg, NULL, (__bridge void *)bmo, NULL,
                      NULL, NULL, NULL, NULL) == BM_OK,
                  "het esmda 66 iter %d", it);
        }
        CHECK(rel_l2((const float *)bmo.contents, ref, mn) < 5e-4,
              "het esmda 66 final parity");
        free(mi); free(ref);
    }
}

typedef struct hw_tsan_arg {
    int tid;
    id<MTLDevice> dev;
    id<MTLCommandQueue> q;
    bm_gpu_porous *c_gpu;
    bm_gpu_porous *c_het;
} hw_tsan_arg;

static void *hw_tsan_worker(void *raw)
{
    const hw_tsan_arg *a = (const hw_tsan_arg *)raw;
    @autoreleasepool {
        bm_porous_dual_poro_desc d =
            bm_porous_dual_poro_desc_default(8u, 1u, 32u, 4u, BM_POROUS_DP_NEUMANN);
        float pf[256], pm[256], kf[256], sf[256], sm[256];
        for (int i = 0; i < 256; i++) {
            pf[i] = 4.0f + (float)a->tid; pm[i] = 1.0f; kf[i] = 1.0f;
            sf[i] = 0.2f; sm[i] = 0.8f;
        }
        id<MTLBuffer> bpf = mk_sh(a->dev, pf, sizeof pf);
        id<MTLBuffer> bpm = mk_sh(a->dev, pm, sizeof pm);
        id<MTLBuffer> bkf = mk_sh(a->dev, kf, sizeof kf);
        id<MTLBuffer> bsf = mk_sh(a->dev, sf, sizeof sf);
        id<MTLBuffer> bsm = mk_sh(a->dev, sm, sizeof sm);
        id<MTLBuffer> bpfo = mk_sh(a->dev, NULL, sizeof pf);
        id<MTLBuffer> bpmo = mk_sh(a->dev, NULL, sizeof pm);

        for (int it = 0; it < 4; it++) {
            if (a->tid == 0) {
                bm_gpu_porous_set_split(a->c_het, (it & 1) ? 0.5f : 0.0f);
            }
            CHECK(bm_gpu_porous_dual_poro_f32(
                      a->c_het, &d, (__bridge void *)bpf, (__bridge void *)bpm,
                      (__bridge void *)bkf, (__bridge void *)bsf,
                      (__bridge void *)bsm, NULL, (__bridge void *)bpfo,
                      (__bridge void *)bpmo, NULL, NULL) == BM_OK,
                  "hw tsan het tid=%d it=%d", a->tid, it);
            id<MTLCommandBuffer> cb = [a->q commandBuffer];
            CHECK(bm_gpu_porous_dual_poro_f32_encode(
                      a->c_gpu, (__bridge void *)cb, &d, (__bridge void *)bpf,
                      0u, (__bridge void *)bpm, 0u, (__bridge void *)bkf, 0u,
                      (__bridge void *)bsf, 0u, (__bridge void *)bsm, 0u, NULL,
                      0u, (__bridge void *)bpfo, 0u, (__bridge void *)bpmo, 0u,
                      NULL, 0u) == BM_OK,
                  "hw tsan enc tid=%d it=%d", a->tid, it);
            [cb commit];
            [cb waitUntilCompleted];
            CHECK(cb.status == MTLCommandBufferStatusCompleted,
                  "hw tsan cb tid=%d", a->tid);
        }
    }
    return NULL;
}

static void test_hw_tsan_stress(id<MTLDevice> dev, id<MTLCommandQueue> q,
                                bm_gpu_porous *c_gpu, bm_gpu_porous *c_het)
{
    pthread_t th[4];
    hw_tsan_arg args[4];
    for (int i = 0; i < 4; i++) {
        args[i].tid = i;
        args[i].dev = dev;
        args[i].q = q;
        args[i].c_gpu = c_gpu;
        args[i].c_het = c_het;
        pthread_create(&th[i], NULL, hw_tsan_worker, &args[i]);
    }
    for (int i = 0; i < 4; i++) pthread_join(th[i], NULL);
    bm_gpu_porous_set_split(c_het, 0.0f);
}

static void test_cpu_audit_hardening(void)
{
    // 1. Extreme-scale Langmuir quadratic must not overflow b^2 (|b| > 1e19)
    //    for both b > +1e19 (high q_max) and b < -1e19 (high k_lang * c).
    {
        const uint32_t nx = 8u, ny = 4u, nz = 4u;
        const size_t n = (size_t)nx * ny * nz;
        float *ci = (float *)malloc(n * sizeof(float));
        float *co = (float *)malloc(n * sizeof(float));
        // Branch b > +1e19: q_max=1e20, k_lang=1, c~1e-6 -> b~1e20, b^2=+Inf
        bm_porous_transport_desc td_pos = bm_porous_transport_desc_default(
            nz, ny, nx, 4u, BM_POROUS_TVD_VAN_LEER, BM_POROUS_SORP_LANGMUIR,
            BM_POROUS_TRANS_CLOSED);
        td_pos.dt = 0.01f;
        td_pos.vx0 = 0.0f; td_pos.vy0 = 0.0f; td_pos.vz0 = 0.0f;
        td_pos.d_mol = 0.0f; td_pos.q_max = 1e20f; td_pos.k_langmuir = 1.0f;
        td_pos.decay_lambda = 0.0f;
        for (size_t i = 0u; i < n; i++) ci[i] = 1e-6f * (1.0f + 0.05f * (float)(i & 15u));
        CHECK(bm_cpu_porous_transport_f32(&td_pos, ci, NULL, NULL, NULL, NULL, co,
                                          NULL, NULL) == BM_OK,
              "cpu extreme langmuir pos-b rc");
        const double err_pos = rel_l2(co, ci, n);
        CHECK(isfinite(err_pos) && err_pos < 1e-4,
              "cpu extreme langmuir pos-b rel=%g", err_pos);
        // Branch b < -1e19: q_max=1, k_lang=1e10, c~1e10 -> b~-1e20, b^2=+Inf
        bm_porous_transport_desc td_neg = td_pos;
        td_neg.q_max = 1.0f; td_neg.k_langmuir = 1e10f;
        for (size_t i = 0u; i < n; i++) ci[i] = 1e10f * (1.0f + 0.05f * (float)(i & 15u));
        CHECK(bm_cpu_porous_transport_f32(&td_neg, ci, NULL, NULL, NULL, NULL, co,
                                          NULL, NULL) == BM_OK,
              "cpu extreme langmuir neg-b rc");
        const double err_neg = rel_l2(co, ci, n);
        CHECK(isfinite(err_neg) && err_neg < 1e-4,
              "cpu extreme langmuir neg-b rel=%g", err_neg);
        free(ci);
        free(co);
    }

    // 2. Derived-parameter overflow guards return BM_ERR_RANGE cleanly
    {
        bm_porous_darcy3d_desc dd = bm_porous_darcy3d_desc_default(
            1u, 4u, 4u, 4u, BM_POROUS_DARCY_DIRICHLET_X);
        dd.dx = 1e-12f;
        dd.dy = 1e12f;
        CHECK(bm_porous_darcy3d_desc_check(&dd) == BM_ERR_RANGE,
              "darcy extreme aspect overflow -> RANGE");

        bm_porous_biot_desc bd = bm_porous_biot_desc_default(
            1u, 4u, 4u, 1u, BM_POROUS_BIOT_CONSOLIDATION);
        bd.lame_lambda = 3e38f;
        bd.lame_mu = 2e38f;
        CHECK(bm_porous_biot_desc_check(&bd) == BM_ERR_RANGE,
              "biot h_mod overflow -> RANGE");

        bm_porous_dual_poro_desc dp = bm_porous_dual_poro_desc_default(
            1u, 1u, 8u, 1u, BM_POROUS_DP_DIRICHLET_BOTH);
        dp.sigma = 1e25f;
        dp.km = 1e25f;
        dp.mu = 1.0f;
        CHECK(bm_porous_dual_poro_desc_check(&dp) == BM_ERR_RANGE,
              "dual_poro gamma overflow -> RANGE");
    }
}

static void test_hw_audit_hardening(id<MTLDevice> dev, bm_gpu_porous *c_gpu,
                                    bm_gpu_porous *c_het)
{
    uint64_t seed = 0xA177BEEFull;

    // 1. Odd 15x15 (n=225, n % 256 != 0) 2D dual-permeability GPU vs CPU parity
    {
        const uint32_t B = 4u, nx = 15u, ny = 15u;
        const size_t tot = (size_t)B * nx * ny;
        bm_porous_dual_poro_desc dp = bm_porous_dual_poro_desc_default(
            B, ny, nx, 6u, BM_POROUS_DP_DIRICHLET_BOTH);
        dp.dt = 0.03f;
        dp.k_mat_flow = 0.25f;
        dp.p_bc = 1.5f;
        float *pfi = (float *)malloc(tot * sizeof(float));
        float *pmi = (float *)malloc(tot * sizeof(float));
        float *kf = (float *)malloc(tot * sizeof(float));
        float *sf = (float *)malloc(tot * sizeof(float));
        float *sm = (float *)malloc(tot * sizeof(float));
        float *ref_f = (float *)malloc(tot * sizeof(float));
        float *ref_m = (float *)malloc(tot * sizeof(float));
        for (size_t i = 0u; i < tot; i++) {
            pfi[i] = 3.0f + 2.0f * (float)rng_u01(&seed);
            pmi[i] = 1.0f + 1.5f * (float)rng_u01(&seed);
            kf[i] = 0.6f + 1.8f * (float)rng_u01(&seed);
            sf[i] = 0.15f + 0.1f * (float)rng_u01(&seed);
            sm[i] = 0.5f + 0.3f * (float)rng_u01(&seed);
        }
        CHECK(bm_cpu_porous_dual_poro_f32(&dp, pfi, pmi, kf, sf, sm, NULL,
                                          ref_f, ref_m, NULL, NULL) == BM_OK,
              "hw odd 2d dp cpu ref");
        id<MTLBuffer> b_pfi = mk_sh(dev, pfi, tot * 4u);
        id<MTLBuffer> b_pmi = mk_sh(dev, pmi, tot * 4u);
        id<MTLBuffer> b_kf = mk_sh(dev, kf, tot * 4u);
        id<MTLBuffer> b_sf = mk_sh(dev, sf, tot * 4u);
        id<MTLBuffer> b_sm = mk_sh(dev, sm, tot * 4u);
        id<MTLBuffer> b_pfo = mk_sh(dev, NULL, tot * 4u);
        id<MTLBuffer> b_pmo = mk_sh(dev, NULL, tot * 4u);
        for (int rep = 0; rep < 3; rep++) {
            CHECK(bm_gpu_porous_dual_poro_f32(
                      c_gpu, &dp, (__bridge void *)b_pfi,
                      (__bridge void *)b_pmi, (__bridge void *)b_kf,
                      (__bridge void *)b_sf, (__bridge void *)b_sm, NULL,
                      (__bridge void *)b_pfo, (__bridge void *)b_pmo, NULL,
                      NULL) == BM_OK,
                  "hw odd 2d dp gpu rep=%d", rep);
            const double ef = rel_l2((const float *)b_pfo.contents, ref_f, tot);
            const double em = rel_l2((const float *)b_pmo.contents, ref_m, tot);
            CHECK(ef < 1e-4 && em < 1e-4,
                  "hw odd 2d dp parity rep=%d ef=%g em=%g", rep, ef, em);
        }
        free(pfi); free(pmi); free(kf); free(sf); free(sm);
        free(ref_f); free(ref_m);
    }

    // 2. Darcy3D GPU & HETERO host diagnostics (max_div_err, eff_perm_x)
    {
        const uint32_t B = 4u, nx = 16u, ny = 8u, nz = 8u;
        const size_t tot = (size_t)B * nx * ny * nz;
        bm_porous_darcy3d_desc dd = bm_porous_darcy3d_desc_default(
            B, nz, ny, nx, BM_POROUS_DARCY_DIRICHLET_X);
        dd.p_left = 10.0f;
        dd.p_right = 2.0f;
        dd.max_iters = 64u;
        dd.tol = 1e-6f;
        float *perm = (float *)malloc(tot * sizeof(float));
        float *rhs = (float *)calloc(tot, sizeof(float));
        float *ref_p = (float *)malloc(tot * sizeof(float));
        for (size_t i = 0u; i < tot; i++) {
            perm[i] = 1.5f + 0.5f * (float)rng_u01(&seed);
        }
        bm_porous_info cpu_inf;
        CHECK(bm_cpu_porous_darcy3d_f32(&dd, perm, rhs, NULL, NULL, ref_p, NULL,
                                        NULL, NULL, NULL, &cpu_inf) == BM_OK,
              "hw darcy diag cpu");
        id<MTLBuffer> b_perm = mk_sh(dev, perm, tot * 4u);
        id<MTLBuffer> b_rhs = mk_sh(dev, rhs, tot * 4u);
        id<MTLBuffer> b_out = mk_sh(dev, NULL, tot * 4u);
        bm_porous_info gpu_inf, het_inf;
        CHECK(bm_gpu_porous_darcy3d_f32(
                  c_gpu, &dd, (__bridge void *)b_perm, (__bridge void *)b_rhs,
                  NULL, NULL, (__bridge void *)b_out, NULL, NULL, NULL, NULL,
                  &gpu_inf) == BM_OK,
              "hw darcy diag gpu");
        CHECK(gpu_inf.eff_perm_x > 1.0 &&
                  fabs(gpu_inf.eff_perm_x - cpu_inf.eff_perm_x) /
                          cpu_inf.eff_perm_x <
                      1e-4,
              "hw darcy diag gpu keff=%g cpu=%g", gpu_inf.eff_perm_x,
              cpu_inf.eff_perm_x);
        CHECK(gpu_inf.max_div_err < 1e-4, "hw darcy diag gpu div=%g",
              gpu_inf.max_div_err);
        CHECK(bm_gpu_porous_darcy3d_f32(
                  c_het, &dd, (__bridge void *)b_perm, (__bridge void *)b_rhs,
                  NULL, NULL, (__bridge void *)b_out, NULL, NULL, NULL, NULL,
                  &het_inf) == BM_OK,
              "hw darcy diag hetero");
        CHECK(het_inf.eff_perm_x > 1.0 &&
                  fabs(het_inf.eff_perm_x - cpu_inf.eff_perm_x) /
                          cpu_inf.eff_perm_x <
                      1e-4,
              "hw darcy diag het keff=%g cpu=%g", het_inf.eff_perm_x,
              cpu_inf.eff_perm_x);
        CHECK(het_inf.max_div_err < 1e-4, "hw darcy diag het div=%g",
              het_inf.max_div_err);
        free(perm); free(rhs); free(ref_p);
    }

    // 3. Extreme-scale Langmuir on Metal GPU without b^2 overflow (pos & neg b)
    {
        const uint32_t nx = 8u, ny = 8u, nz = 8u;
        const size_t n = (size_t)nx * ny * nz;
        bm_porous_transport_desc td_pos = bm_porous_transport_desc_default(
            nz, ny, nx, 4u, BM_POROUS_TVD_VAN_LEER, BM_POROUS_SORP_LANGMUIR,
            BM_POROUS_TRANS_CLOSED);
        td_pos.dt = 0.01f;
        td_pos.vx0 = 0.0f; td_pos.vy0 = 0.0f; td_pos.vz0 = 0.0f; td_pos.d_mol = 0.0f;
        td_pos.q_max = 1e20f; td_pos.k_langmuir = 1.0f; td_pos.decay_lambda = 0.0f;
        float *ci = (float *)malloc(n * sizeof(float));
        for (size_t i = 0u; i < n; i++) ci[i] = 1e-6f * (1.0f + 0.05f * (float)(i & 15u));
        id<MTLBuffer> b_ci = mk_sh(dev, ci, n * 4u);
        id<MTLBuffer> b_co = mk_sh(dev, NULL, n * 4u);
        CHECK(bm_gpu_porous_transport_f32(c_gpu, &td_pos, (__bridge void *)b_ci,
                                          NULL, NULL, NULL, NULL,
                                          (__bridge void *)b_co, NULL,
                                          NULL) == BM_OK,
              "hw extreme langmuir pos-b gpu");
        const double err_pos = rel_l2((const float *)b_co.contents, ci, n);
        CHECK(isfinite(err_pos) && err_pos < 1e-4,
              "hw extreme langmuir pos-b rel=%g", err_pos);

        bm_porous_transport_desc td_neg = td_pos;
        td_neg.q_max = 1.0f; td_neg.k_langmuir = 1e10f;
        for (size_t i = 0u; i < n; i++) ci[i] = 1e10f * (1.0f + 0.05f * (float)(i & 15u));
        memcpy(b_ci.contents, ci, n * 4u);
        CHECK(bm_gpu_porous_transport_f32(c_gpu, &td_neg, (__bridge void *)b_ci,
                                          NULL, NULL, NULL, NULL,
                                          (__bridge void *)b_co, NULL,
                                          NULL) == BM_OK,
              "hw extreme langmuir neg-b gpu");
        const double err_neg = rel_l2((const float *)b_co.contents, ci, n);
        CHECK(isfinite(err_neg) && err_neg < 1e-4,
              "hw extreme langmuir neg-b rel=%g", err_neg);
        free(ci);
    }
}

static int run_hw(void)
{
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (dev == nil) {
            fprintf(stderr, "no Metal device\n");
            return 77;
        }
        id<MTLCommandQueue> q = [dev newCommandQueue];
        CHECK(q != nil, "create command queue");

        char msg[512];
        bm_gpu_porous *c_cpu = NULL, *c_gpu = NULL, *c_het = NULL, *c_auto = NULL;
        CHECK(bm_gpu_porous_create((__bridge void *)dev, (__bridge void *)q,
                                   BM_POROUS_CPU, &c_cpu, msg, sizeof msg) == BM_OK,
              "create CPU ctx: %s", msg);
        CHECK(bm_gpu_porous_create((__bridge void *)dev, (__bridge void *)q,
                                   BM_POROUS_GPU, &c_gpu, msg, sizeof msg) == BM_OK,
              "create GPU ctx: %s", msg);
        CHECK(bm_gpu_porous_create((__bridge void *)dev, (__bridge void *)q,
                                   BM_POROUS_HETERO, &c_het, msg, sizeof msg) == BM_OK,
              "create HETERO ctx: %s", msg);
        CHECK(bm_gpu_porous_create((__bridge void *)dev, (__bridge void *)q,
                                   BM_POROUS_AUTO, &c_auto, msg, sizeof msg) == BM_OK,
              "create AUTO ctx: %s", msg);

        if (c_cpu && c_gpu && c_het && c_auto) {
            test_hw_parity_all_six(dev, q, c_cpu, c_gpu, c_het, c_auto);
            test_hw_private_and_validation(dev, q, c_cpu, c_gpu, c_het, c_auto);
            test_hw_encode_single_cb_off4_and_inflight(dev, q, c_gpu);
            test_hw_hetero_splits_and_66_recal(dev, c_het);
            test_hw_tsan_stress(dev, q, c_gpu, c_het);
            test_hw_audit_hardening(dev, c_gpu, c_het);
        }

        bm_gpu_porous_free(c_auto);
        bm_gpu_porous_free(c_het);
        bm_gpu_porous_free(c_gpu);
        bm_gpu_porous_free(c_cpu);
    }
    return g_fails ? 1 : 0;
}

int main(int argc, char **argv)
{
    if (argc > 1 && strcmp(argv[1], "hw") == 0) {
        const int rc = run_hw();
        if (rc == 0) printf("test_porous hw: all checks passed\n");
        return rc;
    }
    test_validation();
    test_darcy3d_proofs();
    test_impes_proofs();
    test_biot_proofs();
    test_dual_poro_proofs();
    test_transport_proofs();
    test_esmda_proofs();
    test_cpu_multithread_parity();
    test_cpu_tsan_stress();
    test_cpu_audit_hardening();
    if (g_fails == 0) printf("test_porous: all checks passed\n");
    return g_fails ? 1 : 0;
}
