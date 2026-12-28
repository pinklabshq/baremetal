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

#include <baremetal/battery.h>
#include <baremetal/status.h>

static int g_failures = 0;

#define CHECK(cond)                                                            \
    do {                                                                       \
        if (!(cond)) {                                                         \
            fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);    \
            g_failures++;                                                      \
        }                                                                      \
    } while (0)

#define TB_F 96485.33212
#define TB_R 8.314462618
#define TB_PI 3.14159265358979323846

static float max_abs_diff_f32(const float *a, const float *b, size_t n)
{
    float mx = 0.0f;
    for (size_t i = 0u; i < n; i++) {
        if (!isfinite(a[i]) || !isfinite(b[i])) return INFINITY;
        float d = fabsf(a[i] - b[i]);
        if (d > mx) mx = d;
    }
    return mx;
}

static double rel_l2_f32(const float *a, const float *b, size_t n)
{
    double num = 0.0, den = 0.0;
    for (size_t i = 0u; i < n; i++) {
        if (!isfinite(a[i]) || !isfinite(b[i])) return INFINITY;
        double d = (double)a[i] - (double)b[i];
        num += d * d;
        den += (double)b[i] * (double)b[i];
    }
    return sqrt(num) / (sqrt(den) + 1.0e-12);
}

// ---------------------------------------------------------------------------
// Test Fixture Builders (Realistic NMC-Graphite Li-Ion Cell Parameters)
// ---------------------------------------------------------------------------

static void fill_spme_cell(float *cfg, float soc_frac, float temp_k)
{
    cfg[0] = (0.05f + 0.80f * soc_frac) * 30555.0f; // cs_n0
    cfg[1] = (0.90f - 0.60f * soc_frac) * 51554.0f; // cs_p0
    cfg[2] = 1000.0f;                               // ce0 (mol/m^3)
    cfg[3] = temp_k;                                // temp_k (K)
    cfg[4] = 5.0e-6f;                               // r_pn (m)
    cfg[5] = 5.0e-6f;                               // r_pp (m)
    cfg[6] = 3.9e-14f;                              // d_sn (m^2/s)
    cfg[7] = 1.0e-13f;                              // d_sp (m^2/s)
    cfg[8] = 2.0e-11f;                              // k_n
    cfg[9] = 2.0e-11f;                              // k_p
    cfg[10] = 8.0e-5f;                              // l_n (m)
    cfg[11] = 2.5e-5f;                              // l_s (m)
    cfg[12] = 7.5e-5f;                              // l_p (m)
    cfg[13] = 0.55f;                                // eps_sn
    cfg[14] = 0.52f;                                // eps_sp
    cfg[15] = 1.5e-3f;                              // r_contact (Ohm*m^2)
}

static void fill_aging_cell(float *cfg, float temp_k, float c_chg, float c_dis,
                            float dod, float dt_cyc, float l_lim, float eta_sei)
{
    cfg[0] = 5.0e-9f;   // l_sei0 (5 nm)
    cfg[1] = 5.0f;      // q_cap0 (5 Ah)
    cfg[2] = 0.020f;    // r_int0 (20 mOhm)
    cfg[3] = temp_k;    // temp_k
    cfg[4] = c_chg;     // c_rate_chg
    cfg[5] = c_dis;     // c_rate_dis
    cfg[6] = dod;       // dod
    cfg[7] = 0.55f;     // soc_avg
    cfg[8] = dt_cyc;    // dt_cycle (s)
    cfg[9] = l_lim;     // l_lim (m)
    cfg[10] = eta_sei;  // eta_sei (V)
    cfg[11] = 1.0f;     // k_mult
}

static void fill_ekf_cell(float *x_init, float *cov_init, float *cfg,
                          float soc_init, float r_meas)
{
    x_init[0] = soc_init;
    x_init[1] = 0.0f;
    x_init[2] = 0.0f;
    cov_init[0] = 0.04f;
    cov_init[1] = 0.0f;
    cov_init[2] = 0.0f;
    cov_init[3] = 1.0e-4f;
    cov_init[4] = 0.0f;
    cov_init[5] = 1.0e-4f;
    cfg[0] = 18000.0f; // 5 Ah = 18000 As
    cfg[1] = 0.025f;   // r0
    cfg[2] = 0.015f;   // r1
    cfg[3] = 1000.0f;  // c1 (tau1 = 15 s)
    cfg[4] = 0.020f;   // r2
    cfg[5] = 5000.0f;  // c2 (tau2 = 100 s)
    cfg[6] = 1.0e-7f;  // q_soc
    cfg[7] = 1.0e-7f;  // q_v1
    cfg[8] = 1.0e-7f;  // q_v2
    cfg[9] = r_meas;   // r_meas
    cfg[10] = 0.998f;  // eta_coul
    cfg[11] = 1.0f;    // soh_init
}

// ---------------------------------------------------------------------------
// Independent Pure-Double Analytical & Reference Solvers
// ---------------------------------------------------------------------------

static double ref_ocv_cathode_d(double y)
{
    double yc = y < 1e-4 ? 1e-4 : (y > 0.9999 ? 0.9999 : y);
    return 4.35 - 0.85 * yc - 0.12 * tanh(6.0 * (yc - 0.55)) +
           0.06 * exp(-12.0 * yc) - 0.05 * exp(10.0 * (yc - 1.0));
}

static double ref_ocv_anode_d(double x)
{
    double xc = x < 1e-4 ? 1e-4 : (x > 0.9999 ? 0.9999 : x);
    return 0.16 - 0.08 * tanh(8.0 * (xc - 0.20)) + 0.45 * exp(-18.0 * xc) -
           0.02 * exp(12.0 * (xc - 1.0));
}

static void ref_ocv_ecm_d(double z, double *u, double *du)
{
    double zc = z < 0.0 ? 0.0 : (z > 1.0 ? 1.0 : z);
    double th = tanh(5.0 * (zc - 0.15));
    double e1 = exp(-15.0 * zc), e2 = exp(8.0 * (zc - 1.0));
    *u = 3.00 + 1.15 * zc + 0.12 * th - 0.08 * e1 + 0.06 * e2;
    *du = 1.15 + 0.60 * (1.0 - th * th) + 1.20 * e1 + 0.48 * e2;
}

// Carslaw-Jaeger exact roots of tan(lam) = lam (lam_m in ((m+0.5)*pi - pi/2, (m+0.5)*pi))
static double carslaw_jaeger_surf_d(double c0, double j_s, double rp, double ds,
                                    double t_sec)
{
    double tau = (ds * t_sec) / (rp * rp);
    double series = 0.0;
    for (int m = 1; m <= 60; m++) {
        double lo = ((double)m + 0.5) * TB_PI - 1.0e-7;
        double lm = lo - 1.0 / lo;
        for (int it = 0; it < 12; it++) {
            double f = tan(lm) - lm;
            double df = tan(lm) * tan(lm);
            lm -= f / df;
        }
        double term = exp(-lm * lm * tau) / (lm * lm);
        series += term;
        if (term < 1.0e-16) break;
    }
    return c0 - (j_s * rp / ds) * (3.0 * tau + 0.2 - 2.0 * series);
}

static void ref_spme_cell_d(const float *cfg, const float *i_app,
                            const bm_battery_spme_params *p, double *v_out,
                            double *csn_out, double *csp_out, double *ce_out)
{
    const uint32_t nt = p->n_steps;
    const uint32_t nr = p->n_r == 0u ? 16u : p->n_r;
    const uint32_t ne = p->n_e == 0u ? 12u : p->n_e;
    const uint32_t nen = ne / 3u, nes = ne / 3u, nep = ne - nen - nes;
    const double dt = p->dt;
    const double th = (p->flags & BM_BATTERY_SPME_FLAG_BACKWARD_EULER) ? 1.0 : 0.5;
    const double csnm = p->cs_n_max == 0.0f ? 30555.0 : (double)p->cs_n_max;
    const double cspm = p->cs_p_max == 0.0f ? 51554.0 : (double)p->cs_p_max;
    const double de = p->d_e == 0.0f ? 7.5e-10 : (double)p->d_e;
    const double ke = p->kappa_e == 0.0f ? 1.1 : (double)p->kappa_e;
    const double tp = p->t_plus == 0.0f ? 0.363 : (double)p->t_plus;
    const double een = p->eps_en == 0.0f ? 0.30 : (double)p->eps_en;
    const double ees = p->eps_es == 0.0f ? 0.40 : (double)p->eps_es;
    const double eep = p->eps_ep == 0.0f ? 0.30 : (double)p->eps_ep;

    double csn[64], csp[64], rhs[64], cpn[64], idn[64], cpp[64], idp[64];
    double ce[48], cer[48], cesub[48], cecp[48], ceid[48], cecap[48], cefl[48];
    double rpn = cfg[4], rpp = cfg[5], dsn = cfg[6], dsp = cfg[7];
    double kn = cfg[8], kp = cfg[9], ln = cfg[10], ls = cfg[11], lp = cfg[12];
    double esn = cfg[13], esp = cfg[14], rct = cfg[15], temp = cfg[3];
    double drn = rpn / nr, drp = rpp / nr;
    double lamn = (dsn * dt) / (drn * drn), lamp = (dsp * dt) / (drp * drp);
    double jdn = (3.0 * esn / rpn) * TB_F * ln, jdp = (3.0 * esp / rpp) * TB_F * lp;
    double scn = 3.0 * (double)(nr * nr * nr) * dt / rpn;
    double scp = 3.0 * (double)(nr * nr * nr) * dt / rpp;
    double rt2 = (2.0 * TB_R * temp) / TB_F;
    double ken = ke * pow(een, 1.5), kes = ke * pow(ees, 1.5), kep = ke * pow(eep, 1.5);
    double den = de * pow(een, 1.5), des = de * pow(ees, 1.5), dep = de * pow(eep, 1.5);
    double rohm = ln / (3.0 * ken) + ls / kes + lp / (3.0 * kep) + rct;

    double pn = 0.0, pp = 0.0;
    for (uint32_t k = 0u; k < nr; k++) {
        double vk = (double)(3u * k * k + 3u * k + 1u);
        double alo = k > 0u ? (double)(3u * k * k) : 0.0;
        double ahi = (k + 1u < nr) ? (double)(3u * (k + 1u) * (k + 1u)) : 0.0;
        double dn = (vk + th * lamn * (alo + ahi)) + th * lamn * alo * pn;
        double dp = (vk + th * lamp * (alo + ahi)) + th * lamp * alo * pp;
        idn[k] = 1.0 / dn; pn = (-th * lamn * ahi) * idn[k]; cpn[k] = pn;
        idp[k] = 1.0 / dp; pp = (-th * lamp * ahi) * idp[k]; cpp[k] = pp;
        csn[k] = cfg[0]; csp[k] = cfg[1];
    }
    double dxn = ln / nen, dxs = ls / nes, dxp = lp / nep;
    for (uint32_t i = 0u; i < ne; i++) {
        double ei = i < nen ? een : (i < nen + nes ? ees : eep);
        double di = i < nen ? dxn : (i < nen + nes ? dxs : dxp);
        cecap[i] = ei * di / dt; ce[i] = cfg[2];
    }
    for (uint32_t i = 0u; i + 1u < ne; i++) {
        double d0 = i < nen ? den : (i < nen + nes ? des : dep);
        double d1 = (i + 1u) < nen ? den : ((i + 1u) < nen + nes ? des : dep);
        double x0 = i < nen ? dxn : (i < nen + nes ? dxs : dxp);
        double x1 = (i + 1u) < nen ? dxn : ((i + 1u) < nen + nes ? dxs : dxp);
        cefl[i] = 1.0 / (0.5 * (x0 / d0 + x1 / d1));
    }
    cefl[ne - 1u] = 0.0;
    double pe = 0.0;
    for (uint32_t i = 0u; i < ne; i++) {
        double flo = i > 0u ? cefl[i - 1u] : 0.0, fhi = cefl[i];
        double sub = -th * flo;
        double d = (cecap[i] + th * (flo + fhi)) - sub * pe;
        cesub[i] = sub; ceid[i] = 1.0 / d; pe = (-th * fhi) * ceid[i]; cecp[i] = pe;
    }

    for (uint32_t t = 0u; t < nt; t++) {
        double ia = i_app[t], jn = ia / jdn, jp = -ia / jdp;
        for (int el = 0; el < 2; el++) {
            double *c = el == 0 ? csn : csp;
            double lam = el == 0 ? lamn : lamp;
            double sc = el == 0 ? scn : scp;
            double js = el == 0 ? jn : jp;
            const double *id = el == 0 ? idn : idp;
            const double *cp = el == 0 ? cpn : cpp;
            double om = (1.0 - th) * lam;
            for (uint32_t k = 0u; k < nr; k++) {
                double vk = (double)(3u * k * k + 3u * k + 1u);
                double r = vk * c[k];
                if (om > 0.0) {
                    if (k + 1u < nr) r += om * (double)(3u * (k + 1u) * (k + 1u)) * (c[k + 1u] - c[k]);
                    if (k > 0u) r -= om * (double)(3u * k * k) * (c[k] - c[k - 1u]);
                }
                if (k + 1u == nr) r -= sc * js;
                rhs[k] = r;
            }
            c[0] = rhs[0] * id[0];
            for (uint32_t k = 1u; k < nr; k++) c[k] = (rhs[k] + th * lam * (double)(3u * k * k) * c[k - 1u]) * id[k];
            for (uint32_t k = nr - 1u; k > 0u; k--) c[k - 1u] -= cp[k - 1u] * c[k];
        }
        double ome = 1.0 - th;
        for (uint32_t i = 0u; i < ne; i++) {
            double r = cecap[i] * ce[i];
            if (ome > 0.0) {
                if (i + 1u < ne) r += ome * cefl[i] * (ce[i + 1u] - ce[i]);
                if (i > 0u) r -= ome * cefl[i - 1u] * (ce[i] - ce[i - 1u]);
            }
            if (i < nen) r += ia * (1.0 - tp) / (TB_F * nen);
            else if (i >= nen + nes) r -= ia * (1.0 - tp) / (TB_F * nep);
            cer[i] = r;
        }
        ce[0] = cer[0] * ceid[0];
        for (uint32_t i = 1u; i < ne; i++) ce[i] = (cer[i] - cesub[i] * ce[i - 1u]) * ceid[i];
        for (uint32_t i = ne - 1u; i > 0u; i--) ce[i - 1u] -= cecp[i - 1u] * ce[i];
        double cen = 0.0, cep = 0.0;
        for (uint32_t i = 0u; i < nen; i++) cen += ce[i];
        for (uint32_t i = nen + nes; i < ne; i++) cep += ce[i];
        cen = fmax(cen / nen, 1.0); cep = fmax(cep / nep, 1.0);
        double xs = fmin(fmax(csn[nr - 1u] / csnm, 1e-4), 0.9999);
        double ys = fmin(fmax(csp[nr - 1u] / cspm, 1e-4), 0.9999);
        double j0n = kn * csnm * sqrt(cen) * sqrt(xs * (1.0 - xs));
        double j0p = kp * cspm * sqrt(cep) * sqrt(ys * (1.0 - ys));
        double en = jn == 0.0 ? 0.0 : rt2 * asinh(jn / (2.0 * j0n));
        double ep = jp == 0.0 ? 0.0 : rt2 * asinh(jp / (2.0 * j0p));
        v_out[t] = (ref_ocv_cathode_d(ys) - ref_ocv_anode_d(xs)) + (ep - en) +
                   rt2 * (1.0 - tp) * log(cep / cen) - ia * rohm;
    }
    if (csn_out) memcpy(csn_out, csn, nr * sizeof(double));
    if (csp_out) memcpy(csp_out, csp, nr * sizeof(double));
    if (ce_out) memcpy(ce_out, ce, ne * sizeof(double));
}

// ---------------------------------------------------------------------------
// Non-HW Tests: Validation, Analytical Physics Proofs, Pure-Double & 1T==10T
// ---------------------------------------------------------------------------

static void test_validation_and_ocv(void)
{
    printf("[battery] validation (NONFINITE > RANGE > ARG), overlaps & OCV...\n");
    float u = 0.0f, du = 0.0f;
    CHECK(bm_battery_ocv_cathode_f32(0.5f, &u, &du) == BM_OK && u > 3.5f && du < 0.0f);
    CHECK(bm_battery_ocv_anode_f32(0.5f, &u, &du) == BM_OK && u > 0.05f && du < 0.0f);
    CHECK(bm_battery_ocv_ecm_f32(0.5f, &u, &du) == BM_OK && u > 3.5f && du > 1.0f);
    CHECK(bm_battery_ocv_cathode_f32(NAN, &u, &du) == BM_ERR_NONFINITE);
    CHECK(bm_battery_ocv_cathode_f32(-0.1f, &u, &du) == BM_ERR_RANGE);
    CHECK(bm_battery_ocv_anode_f32(1.1f, &u, &du) == BM_ERR_RANGE);
    CHECK(bm_battery_ocv_ecm_f32(INFINITY, &u, &du) == BM_ERR_NONFINITE);
    CHECK(bm_battery_ocv_ecm_f32(0.5f, NULL, NULL) == BM_ERR_ARG);

    // SPMe param priority: NONFINITE beats RANGE
    bm_battery_spme_params sp = bm_battery_spme_params_default(4u, 8u, 1.0f);
    CHECK(bm_battery_spme_params_check(&sp) == BM_OK);
    sp.dt = -1.0f;
    CHECK(bm_battery_spme_params_check(&sp) == BM_ERR_RANGE);
    sp.d_e = NAN;
    CHECK(bm_battery_spme_params_check(&sp) == BM_ERR_NONFINITE);
    sp = bm_battery_spme_params_default(4u, 8u, 1.0f);
    sp.flags = 99u;
    CHECK(bm_battery_spme_params_check(&sp) == BM_ERR_ARG);

    // SPMe data priority: RANGE on cell 0 + NaN on cell 3 -> BM_ERR_NONFINITE
    sp = bm_battery_spme_params_default(4u, 8u, 1.0f);
    float cfg[4 * 16], iapp[4 * 8], vout[4 * 8], sout[4 * 8];
    for (int b = 0; b < 4; b++) fill_spme_cell(cfg + b * 16, 0.7f, 298.15f);
    for (int i = 0; i < 32; i++) iapp[i] = 10.0f;
    cfg[0] = -1.0f; // RANGE on cell 0
    CHECK(bm_cpu_battery_spme_f32(cfg, iapp, vout, NULL, NULL, NULL, sout, &sp, NULL) == BM_ERR_RANGE);
    iapp[31] = NAN; // NONFINITE on cell 3
    CHECK(bm_cpu_battery_spme_f32(cfg, iapp, vout, NULL, NULL, NULL, sout, &sp, NULL) == BM_ERR_NONFINITE);
    // Overlap rejection
    CHECK(bm_cpu_battery_spme_f32(cfg, vout, vout, NULL, NULL, NULL, sout, &sp, NULL) == BM_ERR_ARG);
    // Derived-parameter overflow (tiny r_pn) -> BM_ERR_RANGE
    fill_spme_cell(cfg, 0.7f, 298.15f);
    iapp[31] = 10.0f;
    cfg[4] = 1.0e-22f;
    CHECK(bm_cpu_battery_spme_f32(cfg, iapp, vout, NULL, NULL, NULL, sout, &sp, NULL) == BM_ERR_RANGE);

    // DFN validation
    bm_battery_dfn_params dp = bm_battery_dfn_params_default(2u, 4u, 1.0f);
    dp.dt = -1.0f;
    CHECK(bm_battery_dfn_params_check(&dp) == BM_ERR_RANGE);
    dp.sigma_n = INFINITY;
    CHECK(bm_battery_dfn_params_check(&dp) == BM_ERR_NONFINITE);
    dp = bm_battery_dfn_params_default(2u, 4u, 1.0f);
    dp.n_n = 30u; dp.n_s = 30u; dp.n_p = 10u; // > 64
    CHECK(bm_battery_dfn_params_check(&dp) == BM_ERR_ARG);

    // EIS validation: RANGE in freq + NaN in cell -> NONFINITE
    bm_battery_eis_params ep = bm_battery_eis_params_default(4u, 4u, BM_BATTERY_EIS_RANDLES);
    float ec[4 * 8], fr[4] = {1.0f, 10.0f, 100.0f, 1000.0f}, zre[16], zim[16], ft[32];
    for (int b = 0; b < 4; b++) {
        ec[b * 8 + 0] = 0.02f; ec[b * 8 + 1] = 0.05f; ec[b * 8 + 2] = 0.1f; ec[b * 8 + 3] = 0.9f;
        ec[b * 8 + 4] = 0.03f; ec[b * 8 + 5] = 10.0f; ec[b * 8 + 6] = 0.01f; ec[b * 8 + 7] = 0.0f;
    }
    fr[0] = -1.0f;
    CHECK(bm_cpu_battery_eis_f32(ec, fr, zre, zim, ft, &ep, NULL) == BM_ERR_RANGE);
    ec[3 * 8 + 2] = NAN;
    CHECK(bm_cpu_battery_eis_f32(ec, fr, zre, zim, ft, &ep, NULL) == BM_ERR_NONFINITE);

    // Aging validation: sample_stride==0 with non-NULL trace -> ARG, NONFINITE > RANGE
    bm_battery_aging_params ap = bm_battery_aging_params_default(4u, 10u);
    float ac[4 * 12], ast[32], atr[40];
    for (int b = 0; b < 4; b++) fill_aging_cell(ac + b * 12, 298.15f, 1.0f, 1.0f, 0.8f, 3600.0f, 0.0f, 0.0f);
    CHECK(bm_cpu_battery_aging_f32(ac, ast, atr, &ap, NULL) == BM_ERR_ARG);
    ac[0] = -1.0f;
    CHECK(bm_cpu_battery_aging_f32(ac, ast, NULL, &ap, NULL) == BM_ERR_RANGE);
    ac[3 * 12 + 5] = NAN;
    CHECK(bm_cpu_battery_aging_f32(ac, ast, NULL, &ap, NULL) == BM_ERR_NONFINITE);

    // Thermal3D validation
    bm_battery_thermal3d_params tp = bm_battery_thermal3d_params_default(4u, 4u, 4u, 2u, 0.5f);
    float tin[64], cin[256], tout[64], cout[256];
    for (int i = 0; i < 64; i++) tin[i] = 300.0f;
    for (int i = 0; i < 256; i++) cin[i] = 1.0f;
    tin[0] = -5.0f;
    CHECK(bm_cpu_battery_thermal3d_f32(tin, cin, NULL, tout, cout, NULL, NULL, &tp, NULL) == BM_ERR_RANGE);
    cin[255] = NAN;
    CHECK(bm_cpu_battery_thermal3d_f32(tin, cin, NULL, tout, cout, NULL, NULL, &tp, NULL) == BM_ERR_NONFINITE);

    // BMS EKF validation: indefinite P0 -> RANGE, NaN -> NONFINITE
    bm_battery_bms_ekf_params kp = bm_battery_bms_ekf_params_default(2u, 4u, 1.0f);
    float x0[6], cov0[12], ecfg[24], im[8], vm[8], soco[8], sto[24];
    for (int b = 0; b < 2; b++) fill_ekf_cell(x0 + b * 3, cov0 + b * 6, ecfg + b * 12, 0.6f, 1e-4f);
    for (int i = 0; i < 8; i++) { im[i] = 1.0f; vm[i] = 3.7f; }
    cov0[1] = 10.0f; // violates Cauchy-Schwarz -> indefinite
    CHECK(bm_cpu_battery_bms_ekf_f32(x0, cov0, ecfg, im, vm, NULL, soco, NULL, NULL, sto, &kp, NULL) == BM_ERR_RANGE);
    vm[7] = INFINITY;
    CHECK(bm_cpu_battery_bms_ekf_f32(x0, cov0, ecfg, im, vm, NULL, soco, NULL, NULL, sto, &kp, NULL) == BM_ERR_NONFINITE);
}

static void test_pillar1_spme_physics(void)
{
    printf("[battery] Pillar 1 (SPMe): mass conservation, OCV equil, Carslaw-Jaeger, double & 1T==10T...\n");

    // 1a. Zero-current OCV equilibrium (exact V(t) = Up - Un, zero drift)
    {
        float cfg[16], iapp[64], vout[64], csn[16], csp[16], ce[12], sum[8];
        fill_spme_cell(cfg, 0.72f, 298.15f);
        memset(iapp, 0, sizeof iapp);
        bm_battery_spme_params sp = bm_battery_spme_params_default(1u, 64u, 2.0f);
        CHECK(bm_cpu_battery_spme_f32(cfg, iapp, vout, csn, csp, ce, sum, &sp, NULL) == BM_OK);
        double u_eq = ref_ocv_cathode_d(cfg[1] / 51554.0) - ref_ocv_anode_d(cfg[0] / 30555.0);
        for (int t = 0; t < 64; t++) {
            CHECK(fabs((double)vout[t] - u_eq) < 1.0e-5);
        }
        for (int k = 0; k < 16; k++) {
            CHECK(fabsf(csn[k] - cfg[0]) / cfg[0] < 1.0e-6f);
            CHECK(fabsf(csp[k] - cfg[1]) / cfg[1] < 1.0e-6f);
        }
        for (int i = 0; i < 12; i++) {
            CHECK(fabsf(ce[i] - cfg[2]) / cfg[2] < 1.0e-6f);
        }
    }

    // 1b. Exact conservative spherical-shell Li mass & electrolyte salt conservation
    {
        const uint32_t nt = 100u, nr = 16u, ne = 12u;
        float cfg[16], iapp[100], vout[100], csn[16], csp[16], ce[12], sum[8];
        fill_spme_cell(cfg, 0.80f, 303.15f);
        double int_i = 0.0;
        for (uint32_t t = 0u; t < nt; t++) {
            iapp[t] = 20.0f + 10.0f * sinf(0.1f * (float)t);
            int_i += (double)iapp[t] * 1.5;
        }
        bm_battery_spme_params sp = bm_battery_spme_params_default(1u, nt, 1.5f);
        CHECK(bm_cpu_battery_spme_f32(cfg, iapp, vout, csn, csp, ce, sum, &sp, NULL) == BM_OK);

        double rpn = cfg[4], rpp = cfg[5], drn = rpn / nr, drp = rpp / nr;
        double vol_n0 = (4.0 / 3.0) * TB_PI * rpn * rpn * rpn * cfg[0];
        double vol_p0 = (4.0 / 3.0) * TB_PI * rpp * rpp * rpp * cfg[1];
        double vol_nf = 0.0, vol_pf = 0.0;
        for (uint32_t k = 0u; k < nr; k++) {
            double r0n = k * drn, r1n = (k + 1u) * drn;
            double r0p = k * drp, r1p = (k + 1u) * drp;
            vol_nf += (4.0 / 3.0) * TB_PI * (r1n * r1n * r1n - r0n * r0n * r0n) * csn[k];
            vol_pf += (4.0 / 3.0) * TB_PI * (r1p * r1p * r1p - r0p * r0p * r0p) * csp[k];
        }
        double an = 3.0 * cfg[13] / rpn, ap = 3.0 * cfg[14] / rpp;
        double flux_n = (4.0 * TB_PI * rpn * rpn) * (int_i / (an * TB_F * cfg[10]));
        double flux_p = -(4.0 * TB_PI * rpp * rpp) * (int_i / (ap * TB_F * cfg[12]));
        double err_n = fabs((vol_nf - (vol_n0 - flux_n)) / vol_n0);
        double err_p = fabs((vol_pf - (vol_p0 - flux_p)) / vol_p0);
        CHECK(err_n < 1.0e-5);
        CHECK(err_p < 1.0e-5);

        // Exact electrolyte salt conservation
        double dxn = cfg[10] / 4.0, dxs = cfg[11] / 4.0, dxp = cfg[12] / 4.0;
        double salt0 = (0.30 * cfg[10] + 0.40 * cfg[11] + 0.30 * cfg[12]) * cfg[2];
        double saltf = 0.0;
        for (uint32_t i = 0u; i < ne; i++) {
            double ei = i < 4u ? 0.30 : (i < 8u ? 0.40 : 0.30);
            double di = i < 4u ? dxn : (i < 8u ? dxs : dxp);
            saltf += ei * di * ce[i];
        }
        CHECK(fabs(saltf - salt0) / salt0 < 1.0e-5);
    }

    // 1c. Exact Carslaw-Jaeger analytical spherical step-flux diffusion series
    {
        const uint32_t nr = 64u, nt = 200u;
        float cfg[16], iapp[200], vout[200], csn[64], csp[64], sum[8];
        fill_spme_cell(cfg, 0.75f, 298.15f);
        for (uint32_t t = 0u; t < nt; t++) iapp[t] = 15.0f;
        bm_battery_spme_params sp = bm_battery_spme_params_default(1u, nt, 0.25f);
        sp.n_r = nr;
        CHECK(bm_cpu_battery_spme_f32(cfg, iapp, vout, csn, csp, NULL, sum, &sp, NULL) == BM_OK);
        double an = 3.0 * cfg[13] / cfg[4];
        double j_n = 15.0 / (an * TB_F * cfg[10]);
        double cj_exact = carslaw_jaeger_surf_d(cfg[0], j_n, cfg[4], cfg[6], 200.0 * 0.25);
        // Reconstruct outer boundary surface r = Rp from outermost cell center r = Rp - dr/2
        double cs_surf = (double)csn[nr - 1u] - 0.5 * ((double)cfg[4] / (double)nr) * (j_n / (double)cfg[6]);
        double rel_cj = fabs(cs_surf - cj_exact) / fabs(cfg[0] - cj_exact);
        CHECK(rel_cj < 5.0e-4);
        CHECK(fabs(cs_surf - cj_exact) / cj_exact < 1.0e-5);
    }

    // 1d. Pure-double parity (<1e-5) & 1T == 10T (B = 19 exercises NEON4 + tail)
    {
        const uint32_t B = 19u, Nt = 40u;
        float *cfg = (float *)malloc(B * 16u * 4u);
        float *iapp = (float *)malloc(B * Nt * 4u);
        float *v1 = (float *)malloc(B * Nt * 4u), *v10 = (float *)malloc(B * Nt * 4u);
        float *s1 = (float *)malloc(B * 8u * 4u), *s10 = (float *)malloc(B * 8u * 4u);
        for (uint32_t b = 0u; b < B; b++) {
            fill_spme_cell(cfg + b * 16u, 0.25f + 0.03f * (float)b, 288.15f + (float)b);
            for (uint32_t t = 0u; t < Nt; t++) {
                iapp[b * Nt + t] = 12.0f * (1.0f + 0.05f * (float)b) * cosf(0.15f * (float)t);
            }
        }
        bm_battery_spme_params sp1 = bm_battery_spme_params_default(B, Nt, 1.0f);
        sp1.threads = 1u;
        bm_battery_spme_params sp10 = sp1;
        sp10.threads = 10u;
        CHECK(bm_cpu_battery_spme_f32(cfg, iapp, v1, NULL, NULL, NULL, s1, &sp1, NULL) == BM_OK);
        CHECK(bm_cpu_battery_spme_f32(cfg, iapp, v10, NULL, NULL, NULL, s10, &sp10, NULL) == BM_OK);
        CHECK(max_abs_diff_f32(v1, v10, B * Nt) < 1.0e-6f);
        CHECK(rel_l2_f32(s1, s10, B * 8u) < 1.0e-6);

        // Compare cell 0 and cell 18 (scalar tail) against pure-double ref
        double vd[40];
        for (uint32_t b = 0u; b < B; b += 18u) {
            ref_spme_cell_d(cfg + b * 16u, iapp + b * Nt, &sp1, vd, NULL, NULL, NULL);
            double md = 0.0;
            for (uint32_t t = 0u; t < Nt; t++) {
                double d = fabs((double)v1[b * Nt + t] - vd[t]) / fmax(fabs(vd[t]), 1.0);
                if (d > md) md = d;
            }
            CHECK(md < 1.0e-5);
        }
        free(cfg); free(iapp); free(v1); free(v10); free(s1); free(s10);
    }
}

static void test_pillar2_dfn_physics(void)
{
    printf("[battery] Pillar 2 (DFN P2D): charge neutrality, salt conservation, low-C SPMe limit & 1T==10T...\n");

    // 2a. Exact macroscopic charge neutrality & electrolyte salt conservation
    {
        const uint32_t Nt = 25u, Nx = 26u;
        float cfg[16], iapp[25], vout[25], ce[26], phie[26], phis[26], jout[26], css[26], sum[8];
        fill_spme_cell(cfg, 0.78f, 298.15f);
        for (uint32_t t = 0u; t < Nt; t++) iapp[t] = 25.0f; // ~1C discharge
        bm_battery_dfn_params dp = bm_battery_dfn_params_default(1u, Nt, 1.0f);
        CHECK(bm_cpu_battery_dfn_f32(cfg, iapp, vout, ce, phie, phis, jout, css, sum, &dp, NULL) == BM_OK);
        CHECK(fabsf(sum[1]) < 1.0e-5f); // anode charge neutrality
        CHECK(fabsf(sum[2]) < 1.0e-5f); // cathode charge neutrality
        CHECK(fabsf(sum[3]) < 1.0e-5f); // electrolyte salt conservation

        // Verify directly from jout & ce arrays
        double an = 3.0 * cfg[13] / cfg[4], ap = 3.0 * cfg[14] / cfg[5];
        double dxn = cfg[10] / 10.0, dxs = cfg[11] / 6.0, dxp = cfg[12] / 10.0;
        double qn = 0.0, qp = 0.0, sf = 0.0;
        for (uint32_t i = 0u; i < Nx; i++) {
            double ei = i < 10u ? 0.30 : (i < 16u ? 0.40 : 0.30);
            double di = i < 10u ? dxn : (i < 16u ? dxs : dxp);
            sf += ei * di * ce[i];
            if (i < 10u) qn += an * TB_F * dxn * jout[i];
            else if (i >= 16u) qp += ap * TB_F * dxp * jout[i];
        }
        double s0 = (0.30 * cfg[10] + 0.40 * cfg[11] + 0.30 * cfg[12]) * cfg[2];
        CHECK(fabs(qn - 25.0) / 25.0 < 1.0e-5);
        CHECK(fabs(qp + 25.0) / 25.0 < 1.0e-5);
        CHECK(fabs(sf - s0) / s0 < 1.0e-5);
    }

    // 2b. Exact low-C-rate limit convergence to SPMe (Backward Euler)
    {
        const uint32_t Nt = 20u;
        float cfg[16], iapp[20], v_dfn[20], v_spme[20], sd[8], ss[8];
        fill_spme_cell(cfg, 0.70f, 298.15f);
        for (uint32_t t = 0u; t < Nt; t++) iapp[t] = 1.0f; // very low C-rate (~0.04C)
        bm_battery_dfn_params dp = bm_battery_dfn_params_default(1u, Nt, 2.0f);
        dp.sigma_n = 1000.0f;
        dp.sigma_p = 1000.0f;
        bm_battery_spme_params sp = bm_battery_spme_params_default(1u, Nt, 2.0f);
        sp.n_r = 8u;
        sp.n_e = 24u;
        sp.flags = BM_BATTERY_SPME_FLAG_BACKWARD_EULER;
        CHECK(bm_cpu_battery_dfn_f32(cfg, iapp, v_dfn, NULL, NULL, NULL, NULL, NULL, sd, &dp, NULL) == BM_OK);
        CHECK(bm_cpu_battery_spme_f32(cfg, iapp, v_spme, NULL, NULL, NULL, ss, &sp, NULL) == BM_OK);
        CHECK(max_abs_diff_f32(v_dfn, v_spme, Nt) < 5.0e-4f);
    }

    // 2c. 1T == 10T parity
    {
        const uint32_t B = 8u, Nt = 12u;
        float cfg[8 * 16], iapp[8 * 12], v1[8 * 12], v10[8 * 12], s1[64], s10[64];
        for (uint32_t b = 0u; b < B; b++) {
            fill_spme_cell(cfg + b * 16u, 0.35f + 0.06f * (float)b, 295.15f + (float)b);
            for (uint32_t t = 0u; t < Nt; t++) iapp[b * Nt + t] = 15.0f + (float)b;
        }
        bm_battery_dfn_params d1 = bm_battery_dfn_params_default(B, Nt, 1.0f);
        d1.threads = 1u;
        bm_battery_dfn_params d10 = d1; d10.threads = 10u;
        CHECK(bm_cpu_battery_dfn_f32(cfg, iapp, v1, NULL, NULL, NULL, NULL, NULL, s1, &d1, NULL) == BM_OK);
        CHECK(bm_cpu_battery_dfn_f32(cfg, iapp, v10, NULL, NULL, NULL, NULL, NULL, s10, &d10, NULL) == BM_OK);
        CHECK(max_abs_diff_f32(v1, v10, B * Nt) < 1.0e-6f);
        CHECK(rel_l2_f32(s1, s10, B * 8u) < 1.0e-6);
    }
}

static void test_pillar3_eis_physics(void)
{
    printf("[battery] Pillar 3 (EIS): HF/LF limits, Randles peak, tanh(sqrt(jw*tau)), KK & 1T==10T...\n");

    // 3a. Exact HF ohmic limit, LF DC limit, and Randles semicircle peak
    {
        const float r0 = 0.025f, rct = 0.060f, cdl = 0.050f, rw = 0.040f, tau = 12.0f;
        const float f_peak_exact = 1.0f / (2.0f * (float)TB_PI * rct * cdl);
        float freqs[5] = {1.0e-6f, 0.01f, f_peak_exact, 1000.0f, 1.0e7f};
        float cfg[8] = {r0, rct, cdl, 1.0f, 0.0f, 0.0f, 0.0f, 0.0f}; // pure Randles
        float zre[5], zim[5], feat[8];
        bm_battery_eis_params ep = bm_battery_eis_params_default(1u, 5u, BM_BATTERY_EIS_RANDLES);
        CHECK(bm_cpu_battery_eis_f32(cfg, freqs, zre, zim, feat, &ep, NULL) == BM_OK);
        CHECK(fabsf(zre[4] - r0) < 1.0e-5f);               // HF -> R0
        CHECK(fabsf(zim[4]) < 1.0e-5f);                    // HF Im -> 0
        CHECK(fabsf(zre[0] - (r0 + rct)) < 1.0e-5f);       // LF -> R0 + Rct
        CHECK(fabsf(zre[2] - (r0 + 0.5f * rct)) < 1.0e-5f);// Peak Re = R0 + Rct/2
        CHECK(fabsf(zim[2] - (-0.5f * rct)) < 1.0e-5f);    // Peak Im = -Rct/2

        // With Finite-Length Warburg -> LF DC limit = R0 + Rct + Rw
        cfg[4] = rw; cfg[5] = tau;
        CHECK(bm_cpu_battery_eis_f32(cfg, freqs, zre, zim, feat, &ep, NULL) == BM_OK);
        CHECK(fabsf(zre[4] - r0) < 1.0e-5f);
        CHECK(fabsf(zre[0] - (r0 + rct + rw)) < 1.0e-5f);

        // de Levie porous TLM -> exact LF DC limit = R0 + sqrt(R_ion * Z_int) * coth(sqrt(R_ion / Z_int))
        cfg[6] = 0.030f; // R_ion
        ep.model = BM_BATTERY_EIS_DE_LEVIE;
        CHECK(bm_cpu_battery_eis_f32(cfg, freqs, zre, zim, feat, &ep, NULL) == BM_OK);
        double z_int_dc = (double)rct + (double)rw;
        double dl_dc = (double)r0 + sqrt(0.030 * z_int_dc) / tanh(sqrt(0.030 / z_int_dc));
        CHECK(fabs((double)zre[0] - dl_dc) < 1.0e-5);
    }

    // 3b. Exact complex tanh(sqrt(j*w*tau))/sqrt(j*w*tau) vs pure-double identity + KK check
    {
        const uint32_t nf = 128u;
        float freqs[128], zre[128], zim[128], feat[8];
        for (uint32_t k = 0u; k < nf; k++) {
            freqs[k] = (float)pow(10.0, -4.0 + 9.0 * (double)k / (double)(nf - 1u));
        }
        // Pure Warburg test (R0=0, Rct=1e-6, Qdl=0, Rw=1.0, tau=5.0)
        float cfg[8] = {0.0f, 1.0e-6f, 0.0f, 1.0f, 1.0f, 5.0f, 0.0f, 0.0f};
        bm_battery_eis_params ep = bm_battery_eis_params_default(1u, nf, BM_BATTERY_EIS_RANDLES);
        CHECK(bm_cpu_battery_eis_f32(cfg, freqs, zre, zim, feat, &ep, NULL) == BM_OK);
        double max_e = 0.0;
        for (uint32_t k = 0u; k < nf; k++) {
            double wt = 2.0 * TB_PI * (double)freqs[k] * 5.0;
            double u = sqrt(0.5 * wt);
            double tr, ti;
            if (u > 15.0) {
                tr = 1.0; ti = 0.0;
            } else {
                double e2 = exp(-2.0 * u), e4 = e2 * e2;
                double den = (1.0 + e4) + 2.0 * e2 * cos(2.0 * u);
                tr = (1.0 - e4) / den;
                ti = (2.0 * e2 * sin(2.0 * u)) / den;
            }
            // (tr + i*ti) / (u + i*u) = ((tr+ti) + i*(ti-tr)) / (2*u)
            double wr = (tr + ti) / (2.0 * u) + 1.0e-6;
            double wi = (ti - tr) / (2.0 * u);
            double d = hypot((double)zre[k] - wr, (double)zim[k] - wi);
            if (d > max_e) max_e = d;
        }
        CHECK(max_e < 1.0e-5);

        // Kramers-Kronig residual on causal Randles+Warburg spectrum
        float cfg_kk[8] = {0.02f, 0.05f, 0.05f, 0.92f, 0.03f, 8.0f, 0.0f, 0.0f};
        ep.flags = BM_BATTERY_EIS_FLAG_KRAMERS_KRONIG;
        CHECK(bm_cpu_battery_eis_f32(cfg_kk, freqs, zre, zim, feat, &ep, NULL) == BM_OK);
        CHECK(feat[7] > 0.0f && feat[7] < 0.02f);
    }

    // 3c. 1T == 10T parity on P2D spherical model
    {
        const uint32_t B = 24u, Nf = 32u;
        float cfg[24 * 8], fr[32], zr1[24 * 32], zi1[24 * 32], f1[24 * 8];
        float zr10[24 * 32], zi10[24 * 32], f10[24 * 8];
        for (uint32_t k = 0u; k < Nf; k++) fr[k] = (float)pow(10.0, -2.0 + 6.0 * (double)k / 31.0);
        for (uint32_t b = 0u; b < B; b++) {
            cfg[b * 8 + 0] = 0.02f + 0.001f * (float)b;
            cfg[b * 8 + 1] = 0.04f + 0.002f * (float)b;
            cfg[b * 8 + 2] = 0.08f; cfg[b * 8 + 3] = 0.85f + 0.005f * (float)b;
            cfg[b * 8 + 4] = 0.03f; cfg[b * 8 + 5] = 15.0f;
            cfg[b * 8 + 6] = 0.015f; cfg[b * 8 + 7] = 1.0e-7f;
        }
        bm_battery_eis_params e1 = bm_battery_eis_params_default(B, Nf, BM_BATTERY_EIS_P2D_SPHERICAL);
        e1.threads = 1u;
        bm_battery_eis_params e10 = e1; e10.threads = 10u;
        CHECK(bm_cpu_battery_eis_f32(cfg, fr, zr1, zi1, f1, &e1, NULL) == BM_OK);
        CHECK(bm_cpu_battery_eis_f32(cfg, fr, zr10, zi10, f10, &e10, NULL) == BM_OK);
        CHECK(max_abs_diff_f32(zr1, zr10, B * Nf) < 1.0e-6f);
        CHECK(max_abs_diff_f32(zi1, zi10, B * Nf) < 1.0e-6f);
        CHECK(max_abs_diff_f32(f1, f10, B * 8u) < 1.0e-6f);
    }
}


static void test_pillar4_aging_physics(void)
{
    printf("[battery] Pillar 4 (Aging): exact sqrt(t) SEI, monotonic fade/R, zero-plating, Arrhenius, double & 1T==10T...\n");

    // 4a. Exact analytical parabolic sqrt(t) calendar SEI law (L_lim=0, const T, no plating/LAM)
    {
        const uint32_t Nc = 500u;
        const double l0 = 5.0e-9, dt_c = 7200.0;
        bm_battery_aging_params ap = bm_battery_aging_params_default(1u, Nc);
        ap.k_lam = 0.0f;
        ap.k_pl_ref = 0.0f;
        float cfg[12], st[8];
        fill_aging_cell(cfg, 298.15f, 0.5f, 0.5f, 0.8f, (float)dt_c, 0.0f, 0.0f);
        cfg[0] = (float)l0;
        CHECK(bm_cpu_battery_aging_f32(cfg, st, NULL, &ap, NULL) == BM_OK);
        double l_exact = sqrt(l0 * l0 + 2.0 * (double)ap.k_sei_ref * (double)Nc * dt_c);
        double rel_err = fabs((double)st[0] - l_exact) / l_exact;
        CHECK(rel_err < 1.0e-6);
        // Zero plating when c_rate_chg <= c_pl_crit and k_pl_ref==0
        CHECK(st[6] == 0.0f);
    }

    // 4b. Monotonic capacity fade & resistance growth, zero-plating threshold, Arrhenius ratio
    {
        const uint32_t Nc = 400u;
        bm_battery_aging_params ap = bm_battery_aging_params_default(3u, Nc);
        ap.sample_stride = 1u;
        float cfg[3 * 12], st[3 * 8];
        float *trace = (float *)malloc(3u * Nc * sizeof(float));
        // Cell 0: T_ref = 298.15 K, mild charge C-rate (below onset -> zero plating)
        fill_aging_cell(cfg + 0 * 12, 298.15f, 1.0f, 1.0f, 0.8f, 3600.0f, 0.0f, 0.0f);
        // Cell 1: elevated T = 328.15 K (Arrhenius acceleration of SEI, zero plating)
        fill_aging_cell(cfg + 1 * 12, 328.15f, 1.0f, 1.0f, 0.8f, 3600.0f, 0.0f, 0.0f);
        // Cell 2: cold fast charge T = 268.15 K, C_chg = 3.0C -> triggers plating
        fill_aging_cell(cfg + 2 * 12, 268.15f, 3.0f, 1.0f, 0.8f, 3600.0f, 0.0f, 0.0f);
        CHECK(bm_cpu_battery_aging_f32(cfg, st, trace, &ap, NULL) == BM_OK);

        // Strict monotonic SoH trace (non-increasing)
        for (uint32_t b = 0u; b < 3u; b++) {
            for (uint32_t c = 1u; c < Nc; c++) {
                CHECK(trace[b * Nc + c] <= trace[b * Nc + c - 1u] + 1.0e-7f);
            }
            CHECK(st[b * 8u + 3u] >= cfg[b * 12u + 2u]); // R_int grew
            CHECK(st[b * 8u + 1u] <= 1.0f && st[b * 8u + 1u] >= 0.0f);
        }
        // Zero-plating threshold: cells 0 & 1 have eta_pl >= 0 -> Q_pl == 0; cell 2 > 0
        CHECK(st[0 * 8u + 6u] == 0.0f);
        CHECK(st[1 * 8u + 6u] == 0.0f);
        CHECK(st[2 * 8u + 6u] > 1.0e-4f);

        // Exact Arrhenius scaling ratio between cell 1 (328.15 K) and cell 0 (298.15 K)
        double l0 = cfg[0];
        double k0_eff = ((double)st[0 * 8u + 0u] * (double)st[0 * 8u + 0u] - l0 * l0) /
                        (2.0 * (double)Nc * 3600.0);
        double k1_eff = ((double)st[1 * 8u + 0u] * (double)st[1 * 8u + 0u] - l0 * l0) /
                        (2.0 * (double)Nc * 3600.0);
        double ratio_expected = exp(-(double)ap.ea_sei / TB_R * (1.0 / 328.15 - 1.0 / 298.15));
        CHECK(fabs(k1_eff / k0_eff - ratio_expected) / ratio_expected < 1.0e-5);
        free(trace);
    }

    // 4c. Pure-double parity & 1T == 10T (B = 19 exercises NEON4 + scalar tail)
    {
        const uint32_t B = 19u, Nc = 600u;
        float cfg[19 * 12], st1[19 * 8], st10[19 * 8];
        for (uint32_t b = 0u; b < B; b++) {
            float tk = 273.15f + 3.0f * (float)b;
            float cc = 0.8f + 0.15f * (float)b;
            fill_aging_cell(cfg + b * 12u, tk, cc, 1.0f, 0.75f, 3600.0f, 2.0e-9f, -0.05f);
        }
        bm_battery_aging_params a1 = bm_battery_aging_params_default(B, Nc);
        a1.threads = 1u;
        bm_battery_aging_params a10 = a1;
        a10.threads = 10u;
        CHECK(bm_cpu_battery_aging_f32(cfg, st1, NULL, &a1, NULL) == BM_OK);
        CHECK(bm_cpu_battery_aging_f32(cfg, st10, NULL, &a10, NULL) == BM_OK);
        CHECK(max_abs_diff_f32(st1, st10, B * 8u) < 1.0e-6f);

        // Pure-double check on cell 0 (cold, plating) and cell 18 (hot, SEI)
        for (uint32_t b = 0u; b < B; b += 18u) {
            const float *c = cfg + b * 12u;
            double l = c[0], q0 = c[1], r0 = c[2], tk = c[3], cc = c[4], cd = c[5];
            double dod = c[6], soc = c[7], dtc = c[8], llim = c[9], eta_s = c[10], km = c[11];
            double d_inv_t = 1.0 / tk - 1.0 / (double)a1.t_ref;
            double arrh_s = exp(-(double)a1.ea_sei / TB_R * d_inv_t -
                                (double)a1.alpha_sei * TB_F * eta_s / (TB_R * tk));
            double k_eff = (double)a1.k_sei_ref * km * arrh_s;
            double c_onset = (double)a1.c_pl_crit * exp(-(double)a1.ea_pl / TB_R * d_inv_t);
            double t_chg = (cc > 0.0 && dod > 0.0) ? (dod * 3600.0 / cc) : 0.0;
            double pl_pref = (double)a1.k_pl_ref * t_chg;
            double pl_frt = (0.5 * TB_F) / (TB_R * tk);
            double lam_step = (double)a1.k_lam * pow(dod, 1.5) * (cc + cd) * (1.0 + 0.2 * soc);
            double r0s = r0 > 1.0e-6 ? r0 : 1.0e-6;
            double qpl = 0.0, lam = 0.0, r_int = r0, soh = 1.0;
            for (uint32_t cyc = 0u; cyc < Nc; cyc++) {
                double lp = l + llim;
                double disc = sqrt(lp * lp + 2.0 * k_eff * dtc);
                double dl = (2.0 * k_eff * dtc) / (disc + lp);
                l += dl;
                if (pl_pref > 0.0) {
                    double af = (1.0 - lam) > 0.2 ? (1.0 - lam) : 0.2;
                    double ceff = cc / af;
                    double rm = 1.0 + 0.5 * (r_int / r0s - 1.0);
                    double eta_pl = 0.05 * (c_onset - ceff * rm);
                    if (eta_pl < 0.0) {
                        double arg = -pl_frt * eta_pl;
                        if (arg > 20.0) arg = 20.0;
                        qpl += pl_pref * expm1(arg);
                    }
                }
                lam += lam_step;
                if (lam > 0.99) lam = 0.99;
                double lli = ((double)a1.sei_cap_factor * (l - c[0]) + qpl) / q0;
                if (lli > 1.0) lli = 1.0;
                soh = fmax(0.0, fmin(1.0 - lli, 1.0 - lam));
                r_int = r0 + (double)a1.sei_res_factor * (l - c[0]) + 0.25 * r0 * lam;
            }
            CHECK(fabs((double)st1[b * 8u + 0u] - l) / l < 1.0e-5);
            CHECK(fabs((double)st1[b * 8u + 1u] - soh) < 1.0e-5);
            CHECK(fabs((double)st1[b * 8u + 3u] - r_int) / r_int < 1.0e-5);
            CHECK(fabs((double)st1[b * 8u + 6u] - qpl) / fmax(qpl, 1.0) < 1.0e-5);
        }
    }
}

static void test_pillar5_thermal3d_physics(void)
{
    printf("[battery] Pillar 5 (Thermal3D): adiabatic runaway energy, 1D steady parabola, equil, Bernardi & 1T==10T...\n");

    // 5a. Exact adiabatic exothermic energy conservation: dT_adiab = sum(dH_s) / cp
    {
        const uint32_t nx = 8u, ny = 8u, nz = 8u, N = nx * ny * nz;
        bm_battery_thermal3d_params tp = bm_battery_thermal3d_params_default(nx, ny, nz, 80u, 0.25f);
        tp.h_conv = 0.0f;
        tp.h_face = 0.0f;
        tp.q_uniform = 0.0f;
        // Fast high-temperature complete reaction so all 4 stages finish cleanly
        for (int s = 0; s < 4; s++) {
            tp.arrh_a[s] = 5.0e4f;
            tp.arrh_ea[s] = 3.0e4f;
        }
        float *tin = (float *)malloc(N * 4u);
        float *cin = (float *)malloc(N * 4u * 4u);
        float *tout = (float *)malloc(N * 4u);
        float *cout = (float *)malloc(N * 4u * 4u);
        float *qexo = (float *)malloc(N * 4u);
        float psum[8];
        for (uint32_t i = 0u; i < N; i++) {
            tin[i] = 430.0f;
            cin[i * 4u + 0u] = 1.0f;
            cin[i * 4u + 1u] = 1.0f;
            cin[i * 4u + 2u] = 1.0f;
            cin[i * 4u + 3u] = 1.0f;
        }
        CHECK(bm_cpu_battery_thermal3d_f32(tin, cin, NULL, tout, cout, qexo, psum, &tp, NULL) == BM_OK);
        double dh_sum = (double)tp.arrh_dh[0] + (double)tp.arrh_dh[1] +
                        (double)tp.arrh_dh[2] + (double)tp.arrh_dh[3];
        double dt_exact = dh_sum / (double)tp.cp;
        // All 4 reactants exhausted (< 1e-6) and dT matches exact sum(dH_s)/cp
        CHECK(cout[0] < 1.0e-5f && cout[1] < 1.0e-5f && cout[2] < 1.0e-5f && cout[3] < 1.0e-5f);
        double dt_sim = (double)psum[0] - 430.0;
        CHECK(fabs(dt_sim - dt_exact) / dt_exact < 1.0e-5);
        CHECK(fabs((double)psum[3] - dh_sum) / dh_sum < 1.0e-5);
        // Zero-gradient uniform pack remains uniform across all voxels
        CHECK(fabsf(psum[1] - psum[2]) / psum[0] < 1.0e-5f);
        free(tin); free(cin); free(tout); free(cout); free(qexo);
    }

    // 5b. Exact 1D steady-state parabolic conduction profile: T(x) = T0 + (q/(2*kx))*x*(L - x)
    {
        const uint32_t nx = 32u, ny = 4u, nz = 4u, N = nx * ny * nz;
        // Diffusion time tau = L^2 / (pi^2 * alpha) ~ 511 s; t = 8000 s > 15*tau reaches exact steady state
        bm_battery_thermal3d_params tp = bm_battery_thermal3d_params_default(nx, ny, nz, 800u, 10.0f);
        tp.dx = 0.005f; tp.dy = 0.005f; tp.dz = 0.005f;
        tp.kx = 10.0f; tp.ky = 10.0f; tp.kz = 10.0f;
        tp.h_conv = 0.0f;
        tp.t_amb = 300.0f;
        tp.q_uniform = 5.0e5f; // W/m^3
        tp.bc_type[0] = BM_BATTERY_THERMAL_BC_DIRICHLET; // x- fixed at t_amb
        tp.bc_type[1] = BM_BATTERY_THERMAL_BC_DIRICHLET; // x+ fixed at t_amb
        for (int s = 0; s < 4; s++) tp.arrh_a[s] = 0.0f; // disable Arrhenius
        float *tin = (float *)malloc(N * 4u);
        float *cin = (float *)calloc(N * 4u, 4u);
        float *tout = (float *)malloc(N * 4u);
        float *cout = (float *)malloc(N * 4u * 4u);
        for (uint32_t i = 0u; i < N; i++) tin[i] = 300.0f;
        CHECK(bm_cpu_battery_thermal3d_f32(tin, cin, NULL, tout, cout, NULL, NULL, &tp, NULL) == BM_OK);

        // Pinned Dirichlet nodes at x_0 = 0 and x_{nx-1} = (nx - 1)*dx satisfy
        // exact discrete steady-state parabola T(x_i) = T_amb + (q/(2*kx))*x_i*(L - x_i)
        double L = (double)(nx - 1u) * (double)tp.dx;
        double max_rel = 0.0;
        for (uint32_t i = 0u; i < nx; i++) {
            double x = (double)i * (double)tp.dx;
            double t_ana = 300.0 + ((double)tp.q_uniform / (2.0 * (double)tp.kx)) * x * (L - x);
            double t_sim = (double)tout[i];
            double r = fabs(t_sim - t_ana) / (t_ana - 300.0 + 1.0);
            if (r > max_rel) max_rel = r;
        }
        CHECK(max_rel < 1.0e-4);
        free(tin); free(cin); free(tout); free(cout);
    }

    // 5c. Exact zero-source thermal equilibration energy conservation
    {
        const uint32_t nx = 12u, ny = 10u, nz = 8u, N = nx * ny * nz;
        bm_battery_thermal3d_params tp = bm_battery_thermal3d_params_default(nx, ny, nz, 40u, 1.0f);
        tp.h_conv = 0.0f;
        tp.q_uniform = 0.0f;
        for (int s = 0; s < 4; s++) tp.arrh_a[s] = 0.0f;
        float *tin = (float *)malloc(N * 4u);
        float *cin = (float *)calloc(N * 4u, 4u);
        float *tout = (float *)malloc(N * 4u);
        float *cout = (float *)malloc(N * 4u * 4u);
        double sum0 = 0.0;
        for (uint32_t z = 0u; z < nz; z++) {
            for (uint32_t y = 0u; y < ny; y++) {
                for (uint32_t x = 0u; x < nx; x++) {
                    uint32_t idx = (z * ny + y) * nx + x;
                    float tv = 300.0f + 40.0f * sinf(0.4f * (float)x) * cosf(0.3f * (float)y) +
                               15.0f * (float)z / (float)nz;
                    tin[idx] = tv;
                    sum0 += (double)tv;
                }
            }
        }
        CHECK(bm_cpu_battery_thermal3d_f32(tin, cin, NULL, tout, cout, NULL, NULL, &tp, NULL) == BM_OK);
        double sum1 = 0.0;
        for (uint32_t i = 0u; i < N; i++) sum1 += (double)tout[i];
        CHECK(fabs(sum1 - sum0) / sum0 < 1.0e-5);
        free(tin); free(cin); free(tout); free(cout);
    }

    // 5d. Bernardi elec_in + Robin convective BC + 1T == 10T parity
    {
        const uint32_t nx = 16u, ny = 12u, nz = 8u, N = nx * ny * nz;
        bm_battery_thermal3d_params t1 = bm_battery_thermal3d_params_default(nx, ny, nz, 10u, 0.5f);
        t1.bc_type[4] = BM_BATTERY_THERMAL_BC_CONVECTIVE;
        t1.bc_type[5] = BM_BATTERY_THERMAL_BC_CONVECTIVE;
        t1.h_face = 50.0f;
        t1.threads = 1u;
        bm_battery_thermal3d_params t10 = t1;
        t10.threads = 10u;
        float *tin = (float *)malloc(N * 4u);
        float *cin = (float *)malloc(N * 4u * 4u);
        float *elec = (float *)malloc(N * 4u * 4u);
        float *to1 = (float *)malloc(N * 4u), *to10 = (float *)malloc(N * 4u);
        float *co1 = (float *)malloc(N * 4u * 4u), *co10 = (float *)malloc(N * 4u * 4u);
        float ps1[8], ps10[8];
        for (uint32_t i = 0u; i < N; i++) {
            tin[i] = 350.0f + 80.0f * (i == (N / 2u) ? 1.0f : 0.0f);
            for (int s = 0; s < 4; s++) cin[i * 4u + (uint32_t)s] = 0.8f;
            elec[i * 4u + 0u] = 2.0e4f;  // i_vol
            elec[i * 4u + 1u] = 0.15f;   // v_drop
            elec[i * 4u + 2u] = -2.0e-4f;// dU/dT
            elec[i * 4u + 3u] = 1.0e3f;  // q_extra
        }
        CHECK(bm_cpu_battery_thermal3d_f32(tin, cin, elec, to1, co1, NULL, ps1, &t1, NULL) == BM_OK);
        CHECK(bm_cpu_battery_thermal3d_f32(tin, cin, elec, to10, co10, NULL, ps10, &t10, NULL) == BM_OK);
        CHECK(max_abs_diff_f32(to1, to10, N) < 1.0e-5f);
        CHECK(max_abs_diff_f32(co1, co10, N * 4u) < 1.0e-6f);
        CHECK(max_abs_diff_f32(ps1, ps10, 8u) < 1.0e-4f);
        free(tin); free(cin); free(elec); free(to1); free(to10); free(co1); free(co10);
    }
}

static void test_pillar6_bms_ekf_physics(void)
{
    printf("[battery] Pillar 6 (BMS EKF): RC relaxation, PSD covariance, Coulomb limit, SoC convergence, OCV table & 1T==10T...\n");

    // 6a. Exact RC exponential relaxation V_k(t) = I*R_k*(1 - exp(-t/tau_k)) & pure Coulomb counting (R_meas -> inf)
    {
        const uint32_t Nt = 100u;
        const float dt = 1.0f, i_const = 16.0f;
        float x0[3], cov0[6], cfg[12], im[100], vm[100], soco[100], vpo[100], niso[100], st[12];
        fill_ekf_cell(x0, cov0, cfg, 0.85f, 1.0e12f); // huge R_meas -> zero Kalman gain
        cfg[0] = 16384.0f; // 4.55 Ah cell: dt*I/Q = 2^-10 exact in float32
        for (uint32_t t = 0u; t < Nt; t++) {
            im[t] = i_const;
            vm[t] = 3.5f; // ignored because R_meas = 1e12
        }
        bm_battery_bms_ekf_params kp = bm_battery_bms_ekf_params_default(1u, Nt, dt);
        CHECK(bm_cpu_battery_bms_ekf_f32(x0, cov0, cfg, im, vm, NULL, soco, vpo, niso, st, &kp, NULL) == BM_OK);
        double t_end = (double)Nt * (double)dt;
        double soc_exact = 0.85 - (double)i_const * t_end / (double)cfg[0];
        double v1_exact = (double)i_const * (double)cfg[2] * (1.0 - exp(-t_end / ((double)cfg[2] * (double)cfg[3])));
        double v2_exact = (double)i_const * (double)cfg[4] * (1.0 - exp(-t_end / ((double)cfg[4] * (double)cfg[5])));
        CHECK(fabs((double)st[0] - soc_exact) < 1.0e-6);
        CHECK(fabs((double)st[1] - v1_exact) / v1_exact < 1.0e-5);
        CHECK(fabs((double)st[2] - v2_exact) / v2_exact < 1.0e-5);
        // PSD covariance check: Sylvester criterion on 3x3 symmetric P
        double d00 = st[3], d01 = st[4], d02 = st[5], d11 = st[6], d12 = st[7], d22 = st[8];
        double m2 = d00 * d11 - d01 * d01;
        double det3 = d00 * (d11 * d22 - d12 * d12) - d01 * (d01 * d22 - d12 * d02) +
                      d02 * (d01 * d12 - d11 * d02);
        CHECK(d00 > 0.0 && m2 > 0.0 && det3 > 0.0);
    }

    // 6b. Synthetic SoC convergence from large 20% initial offset + NIS fault detection + tabulated OCV
    {
        const uint32_t Nt = 200u;
        const float dt = 1.0f;
        float x0[3], cov0[6], cfg[12], im[200], vm[200], soco[200], vpo[200], niso[200], st[12];
        fill_ekf_cell(x0, cov0, cfg, 0.55f, 1.0e-4f); // initial guess = 0.55
        cov0[0] = 0.04f; // 20% std uncertainty
        // Generate ground-truth plant from true SoC0 = 0.75
        double z_true = 0.75, v1_t = 0.0, v2_t = 0.0;
        double a1 = exp(-dt / ((double)cfg[2] * (double)cfg[3]));
        double a2 = exp(-dt / ((double)cfg[4] * (double)cfg[5]));
        for (uint32_t t = 0u; t < Nt; t++) {
            double ic = 15.0 + 10.0 * sin(0.08 * (double)t);
            im[t] = (float)ic;
            z_true -= ic * dt / (double)cfg[0];
            v1_t = a1 * v1_t + (double)cfg[2] * (1.0 - a1) * ic;
            v2_t = a2 * v2_t + (double)cfg[4] * (1.0 - a2) * ic;
            double u_t = 0.0, du_t = 0.0;
            ref_ocv_ecm_d(z_true, &u_t, &du_t);
            vm[t] = (float)(u_t - ic * (double)cfg[1] - v1_t - v2_t);
            if (t == 150u) vm[t] += 0.35f; // inject single sensor spike fault
        }
        bm_battery_bms_ekf_params kp = bm_battery_bms_ekf_params_default(1u, Nt, dt);
        kp.nis_thresh = 9.0f;
        kp.r0_adapt_rate = 1.0e-3f;
        kp.soh_adapt_rate = 1.0e-4f;
        CHECK(bm_cpu_battery_bms_ekf_f32(x0, cov0, cfg, im, vm, NULL, soco, vpo, niso, st, &kp, NULL) == BM_OK);
        CHECK(fabs((double)st[0] - z_true) < 3.0e-3); // converged from 20% error to <0.3%
        CHECK(st[11] >= 1.0f);                        // detected injected voltage fault
        CHECK(niso[150] > kp.nis_thresh);
        // PSD covariance check after fault & adaptation
        double d00 = st[3], d01 = st[4], d02 = st[5], d11 = st[6], d12 = st[7], d22 = st[8];
        double m2 = d00 * d11 - d01 * d01;
        double det3 = d00 * (d11 * d22 - d12 * d12) - d01 * (d01 * d22 - d12 * d02) +
                      d02 * (d01 * d12 - d11 * d02);
        CHECK(d00 > 0.0 && m2 > 0.0 && det3 > 0.0);

        // Tabulated OCV mode check (n_ocv = 65 matching analytical OCV)
        float ocv_tab[65], soco_tab[200], st_tab[12];
        for (uint32_t k = 0u; k < 65u; k++) {
            float u_val = 0.0f;
            CHECK(bm_battery_ocv_ecm_f32((float)k / 64.0f, &u_val, NULL) == BM_OK);
            ocv_tab[k] = u_val;
        }
        kp.n_ocv = 65u;
        kp.r0_adapt_rate = 0.0f;
        kp.soh_adapt_rate = 0.0f;
        vm[150] -= 0.35f; // clean trace
        CHECK(bm_cpu_battery_bms_ekf_f32(x0, cov0, cfg, im, vm, ocv_tab, soco_tab, NULL, NULL, st_tab, &kp, NULL) == BM_OK);
        CHECK(fabs((double)st_tab[0] - z_true) < 3.0e-3);
    }

    // 6c. 1T == 10T parity (B = 19 exercises NEON4 + scalar tail)
    {
        const uint32_t B = 19u, Nt = 64u;
        float x0[19 * 3], cov0[19 * 6], cfg[19 * 12], im[19 * 64], vm[19 * 64];
        float so1[19 * 64], so10[19 * 64], st1[19 * 12], st10[19 * 12];
        for (uint32_t b = 0u; b < B; b++) {
            fill_ekf_cell(x0 + b * 3u, cov0 + b * 6u, cfg + b * 12u, 0.3f + 0.03f * (float)b, 2.0e-4f);
            for (uint32_t t = 0u; t < Nt; t++) {
                im[b * Nt + t] = 10.0f + (float)b;
                vm[b * Nt + t] = 3.7f - 0.001f * (float)t;
            }
        }
        bm_battery_bms_ekf_params k1 = bm_battery_bms_ekf_params_default(B, Nt, 1.0f);
        k1.threads = 1u;
        bm_battery_bms_ekf_params k10 = k1;
        k10.threads = 10u;
        CHECK(bm_cpu_battery_bms_ekf_f32(x0, cov0, cfg, im, vm, NULL, so1, NULL, NULL, st1, &k1, NULL) == BM_OK);
        CHECK(bm_cpu_battery_bms_ekf_f32(x0, cov0, cfg, im, vm, NULL, so10, NULL, NULL, st10, &k10, NULL) == BM_OK);
        CHECK(max_abs_diff_f32(so1, so10, B * Nt) < 1.0e-6f);
        CHECK(rel_l2_f32(st1, st10, B * 12u) < 1.0e-6);
    }
}

// 4-thread CPU TSan concurrency stress across all 6 pillars
typedef struct cpu_tsan_arg {
    int tid;
    int ok;
} cpu_tsan_arg;

static void *cpu_tsan_worker(void *arg)
{
    cpu_tsan_arg *a = (cpu_tsan_arg *)arg;
    a->ok = 1;

    // 1. SPMe
    {
        float cfg[8 * 16], iapp[8 * 16], vout[8 * 16], sum[8 * 8];
        for (int b = 0; b < 8; b++) {
            fill_spme_cell(cfg + b * 16, 0.5f + 0.02f * (float)(b + a->tid), 298.15f);
            for (int t = 0; t < 16; t++) iapp[b * 16 + t] = 15.0f;
        }
        bm_battery_spme_params sp = bm_battery_spme_params_default(8u, 16u, 1.0f);
        sp.threads = 2u;
        if (bm_cpu_battery_spme_f32(cfg, iapp, vout, NULL, NULL, NULL, sum, &sp, NULL) != BM_OK) a->ok = 0;
    }
    // 2. DFN
    {
        float cfg[2 * 16], iapp[2 * 6], vout[2 * 6], sum[2 * 8];
        for (int b = 0; b < 2; b++) {
            fill_spme_cell(cfg + b * 16, 0.65f + 0.02f * (float)a->tid, 298.15f);
            for (int t = 0; t < 6; t++) iapp[b * 6 + t] = 10.0f;
        }
        bm_battery_dfn_params dp = bm_battery_dfn_params_default(2u, 6u, 1.0f);
        dp.threads = 2u;
        if (bm_cpu_battery_dfn_f32(cfg, iapp, vout, NULL, NULL, NULL, NULL, NULL, sum, &dp, NULL) != BM_OK) a->ok = 0;
    }
    // 3. EIS
    {
        float cfg[8 * 8], fr[16], zr[8 * 16], zi[8 * 16], ft[8 * 8];
        for (int k = 0; k < 16; k++) fr[k] = (float)pow(10.0, -2.0 + 5.0 * (double)k / 15.0);
        for (int b = 0; b < 8; b++) {
            cfg[b * 8 + 0] = 0.02f; cfg[b * 8 + 1] = 0.05f; cfg[b * 8 + 2] = 0.05f;
            cfg[b * 8 + 3] = 0.9f; cfg[b * 8 + 4] = 0.03f; cfg[b * 8 + 5] = 8.0f;
            cfg[b * 8 + 6] = 0.01f; cfg[b * 8 + 7] = 0.0f;
        }
        bm_battery_eis_params ep = bm_battery_eis_params_default(8u, 16u, BM_BATTERY_EIS_P2D_SPHERICAL);
        ep.threads = 2u;
        if (bm_cpu_battery_eis_f32(cfg, fr, zr, zi, ft, &ep, NULL) != BM_OK) a->ok = 0;
    }
    // 4. Aging
    {
        float cfg[8 * 12], st[8 * 8];
        for (int b = 0; b < 8; b++) fill_aging_cell(cfg + b * 12, 298.15f + (float)a->tid, 1.2f, 1.0f, 0.8f, 3600.0f, 0.0f, 0.0f);
        bm_battery_aging_params ap = bm_battery_aging_params_default(8u, 100u);
        ap.threads = 2u;
        if (bm_cpu_battery_aging_f32(cfg, st, NULL, &ap, NULL) != BM_OK) a->ok = 0;
    }
    // 5. Thermal3D
    {
        float tin[256], cin[1024], tout[256], cout[1024];
        for (int i = 0; i < 256; i++) tin[i] = 310.0f + (float)a->tid;
        for (int i = 0; i < 1024; i++) cin[i] = 1.0f;
        bm_battery_thermal3d_params tp = bm_battery_thermal3d_params_default(8u, 8u, 4u, 4u, 0.5f);
        tp.threads = 2u;
        if (bm_cpu_battery_thermal3d_f32(tin, cin, NULL, tout, cout, NULL, NULL, &tp, NULL) != BM_OK) a->ok = 0;
    }
    // 6. BMS EKF
    {
        float x0[8 * 3], cov0[8 * 6], cfg[8 * 12], im[8 * 16], vm[8 * 16], soco[8 * 16], st[8 * 12];
        for (int b = 0; b < 8; b++) {
            fill_ekf_cell(x0 + b * 3, cov0 + b * 6, cfg + b * 12, 0.6f, 1e-4f);
            for (int t = 0; t < 16; t++) { im[b * 16 + t] = 10.0f; vm[b * 16 + t] = 3.7f; }
        }
        bm_battery_bms_ekf_params kp = bm_battery_bms_ekf_params_default(8u, 16u, 1.0f);
        kp.threads = 2u;
        if (bm_cpu_battery_bms_ekf_f32(x0, cov0, cfg, im, vm, NULL, soco, NULL, NULL, st, &kp, NULL) != BM_OK) a->ok = 0;
    }
    return NULL;
}

static void test_cpu_tsan_stress(void)
{
    printf("[battery] CPU 4-thread TSan concurrency stress across all 6 pillars...\n");
    pthread_t th[4];
    cpu_tsan_arg args[4];
    for (int i = 0; i < 4; i++) {
        args[i].tid = i;
        args[i].ok = 0;
        CHECK(pthread_create(&th[i], NULL, cpu_tsan_worker, &args[i]) == 0);
    }
    for (int i = 0; i < 4; i++) {
        CHECK(pthread_join(th[i], NULL) == 0);
        CHECK(args[i].ok == 1);
    }
}

// ---------------------------------------------------------------------------
// Hardware Tests (Metal GPU, HETERO, AUTO, Private Matrix, Single-CB Encode)
// ---------------------------------------------------------------------------

static id<MTLBuffer> make_shared_buf(id<MTLDevice> dev, const void *src, size_t bytes)
{
    id<MTLBuffer> b = [dev newBufferWithLength:bytes options:MTLResourceStorageModeShared];
    CHECK(b != nil);
    if (src) memcpy(b.contents, src, bytes);
    else memset(b.contents, 0, bytes);
    return b;
}

static id<MTLBuffer> make_private_from_shared(id<MTLDevice> dev, id<MTLCommandQueue> q,
                                              id<MTLBuffer> src, size_t bytes)
{
    id<MTLBuffer> dst = [dev newBufferWithLength:bytes options:MTLResourceStorageModePrivate];
    CHECK(dst != nil);
    id<MTLCommandBuffer> cb = [q commandBuffer];
    id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
    [blit copyFromBuffer:src sourceOffset:0 toBuffer:dst destinationOffset:0 size:bytes];
    [blit endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    return dst;
}

static void read_private_to_host(id<MTLDevice> dev, id<MTLCommandQueue> q,
                                 id<MTLBuffer> priv, void *dst, size_t bytes)
{
    id<MTLBuffer> tmp = [dev newBufferWithLength:bytes options:MTLResourceStorageModeShared];
    CHECK(tmp != nil);
    id<MTLCommandBuffer> cb = [q commandBuffer];
    id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
    [blit copyFromBuffer:priv sourceOffset:0 toBuffer:tmp destinationOffset:0 size:bytes];
    [blit endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    memcpy(dst, tmp.contents, bytes);
}

static id<MTLBuffer> make_canaried_buf(id<MTLDevice> dev, size_t off4, size_t payload_bytes)
{
    size_t total = off4 + payload_bytes + 64u;
    id<MTLBuffer> b = [dev newBufferWithLength:total options:MTLResourceStorageModeShared];
    CHECK(b != nil);
    memset(b.contents, 0xA5, total);
    return b;
}

static void check_canaries(id<MTLBuffer> b, size_t off4, size_t payload_bytes)
{
    const uint8_t *raw = (const uint8_t *)b.contents;
    for (size_t i = 0u; i < off4; i++) CHECK(raw[i] == 0xA5u);
    for (size_t i = off4 + payload_bytes; i < off4 + payload_bytes + 64u; i++) {
        CHECK(raw[i] == 0xA5u);
    }
}

static bm_battery_buf wrap_buf(id<MTLBuffer> b, size_t off)
{
    bm_battery_buf r = {(__bridge void *)b, off};
    return r;
}

static bm_battery_buf null_buf(void)
{
    bm_battery_buf r = {NULL, 0u};
    return r;
}

static void test_hw_parity(id<MTLDevice> dev, id<MTLCommandQueue> q,
                           bm_gpu_battery *ctx_gpu, bm_gpu_battery *ctx_het,
                           bm_gpu_battery *ctx_auto, bm_gpu_battery *ctx_cpu)
{
    printf("[battery_hw] 1T/10T/GPU/HETERO/AUTO parity & info consistency across all 6 pillars + tiers...\n");
    bm_gpu_battery *ctxs[4] = {ctx_gpu, ctx_het, ctx_auto, ctx_cpu};
    (void)q;

    // 1. SPMe: fast tier (Nr=16, Ne=12) and general tier (Nr=40, Ne=24)
    for (int tier = 0; tier < 2; tier++) {
        const uint32_t B = 64u, Nt = 32u;
        const uint32_t nr = tier == 0 ? 16u : 40u;
        const uint32_t ne = tier == 0 ? 12u : 24u;
        bm_battery_spme_params sp = bm_battery_spme_params_default(B, Nt, 1.0f);
        sp.n_r = nr; sp.n_e = ne;
        if (tier == 1) sp.flags = BM_BATTERY_SPME_FLAG_BACKWARD_EULER | BM_BATTERY_SPME_FLAG_SHARED_CURRENT;
        uint32_t i_len = (sp.flags & BM_BATTERY_SPME_FLAG_SHARED_CURRENT) ? Nt : (B * Nt);

        float *cfg = (float *)malloc(B * 16u * 4u);
        float *iapp = (float *)malloc(i_len * 4u);
        float *v_ref = (float *)malloc(B * Nt * 4u);
        float *cn_ref = (float *)malloc(B * nr * 4u);
        float *cp_ref = (float *)malloc(B * nr * 4u);
        float *ce_ref = (float *)malloc(B * ne * 4u);
        float *sm_ref = (float *)malloc(B * 8u * 4u);
        for (uint32_t b = 0u; b < B; b++) fill_spme_cell(cfg + b * 16u, 0.35f + 0.008f * (float)b, 293.15f + 0.3f * (float)b);
        for (uint32_t i = 0u; i < i_len; i++) iapp[i] = 15.0f + 5.0f * sinf(0.1f * (float)i);

        bm_battery_info ref_info_full, ref_info_nullopt;
        CHECK(bm_cpu_battery_spme_f32(cfg, iapp, v_ref, cn_ref, cp_ref, ce_ref, sm_ref, &sp, &ref_info_full) == BM_OK);
        float *v_tmp = (float *)malloc(B * Nt * 4u);
        CHECK(bm_cpu_battery_spme_f32(cfg, iapp, v_tmp, NULL, NULL, NULL, NULL, &sp, &ref_info_nullopt) == BM_OK);
        CHECK(fabs(ref_info_full.output_rms - ref_info_nullopt.output_rms) < 1.0e-5);
        CHECK(fabs(ref_info_full.total_value - ref_info_nullopt.total_value) < 1.0e-4);
        free(v_tmp);

        id<MTLBuffer> b_cfg = make_shared_buf(dev, cfg, B * 16u * 4u);
        id<MTLBuffer> b_i = make_shared_buf(dev, iapp, i_len * 4u);
        id<MTLBuffer> b_v = make_shared_buf(dev, NULL, B * Nt * 4u);
        id<MTLBuffer> b_cn = make_shared_buf(dev, NULL, B * nr * 4u);
        id<MTLBuffer> b_cp = make_shared_buf(dev, NULL, B * nr * 4u);
        id<MTLBuffer> b_ce = make_shared_buf(dev, NULL, B * ne * 4u);
        id<MTLBuffer> b_sm = make_shared_buf(dev, NULL, B * 8u * 4u);

        for (int m = 0; m < 4; m++) {
            bm_battery_info inf;
            CHECK(bm_gpu_battery_spme_f32(ctxs[m], wrap_buf(b_cfg, 0), wrap_buf(b_i, 0),
                                          wrap_buf(b_v, 0), wrap_buf(b_cn, 0), wrap_buf(b_cp, 0),
                                          wrap_buf(b_ce, 0), wrap_buf(b_sm, 0), &sp, &inf) == BM_OK);
            CHECK(rel_l2_f32((const float *)b_v.contents, v_ref, B * Nt) < 1.0e-5);
            CHECK(rel_l2_f32((const float *)b_cn.contents, cn_ref, B * nr) < 1.0e-5);
            CHECK(rel_l2_f32((const float *)b_cp.contents, cp_ref, B * nr) < 1.0e-5);
            CHECK(rel_l2_f32((const float *)b_ce.contents, ce_ref, B * ne) < 1.0e-5);
            CHECK(rel_l2_f32((const float *)b_sm.contents, sm_ref, B * 8u) < 1.0e-5);
            CHECK(fabs(inf.output_rms - ref_info_full.output_rms) / fmax(ref_info_full.output_rms, 1.0) < 1.0e-4);
        }
        free(cfg); free(iapp); free(v_ref); free(cn_ref); free(cp_ref); free(ce_ref); free(sm_ref);
    }

    // 2. DFN P2D: fast tier (Nx=26, Nr=8) and general tier (Nx=40, Nr=12)
    for (int tier = 0; tier < 2; tier++) {
        const uint32_t B = 16u, Nt = 10u;
        bm_battery_dfn_params dp = bm_battery_dfn_params_default(B, Nt, 1.0f);
        if (tier == 1) { dp.n_n = 16u; dp.n_s = 8u; dp.n_p = 16u; dp.n_r = 12u; }
        uint32_t nx = dp.n_n + dp.n_s + dp.n_p;

        float *cfg = (float *)malloc(B * 16u * 4u);
        float *iapp = (float *)malloc(B * Nt * 4u);
        float *v_ref = (float *)malloc(B * Nt * 4u);
        float *ce_ref = (float *)malloc(B * nx * 4u);
        float *pe_ref = (float *)malloc(B * nx * 4u);
        float *ps_ref = (float *)malloc(B * nx * 4u);
        float *j_ref = (float *)malloc(B * nx * 4u);
        float *cs_ref = (float *)malloc(B * nx * 4u);
        float *sm_ref = (float *)malloc(B * 8u * 4u);
        for (uint32_t b = 0u; b < B; b++) {
            fill_spme_cell(cfg + b * 16u, 0.45f + 0.02f * (float)b, 298.15f);
            for (uint32_t t = 0u; t < Nt; t++) iapp[b * Nt + t] = 20.0f + (float)b;
        }
        bm_battery_info ref_inf, ref_nullopt;
        CHECK(bm_cpu_battery_dfn_f32(cfg, iapp, v_ref, ce_ref, pe_ref, ps_ref, j_ref, cs_ref, sm_ref, &dp, &ref_inf) == BM_OK);
        float *vt = (float *)malloc(B * Nt * 4u);
        CHECK(bm_cpu_battery_dfn_f32(cfg, iapp, vt, NULL, NULL, NULL, NULL, NULL, NULL, &dp, &ref_nullopt) == BM_OK);
        CHECK(fabs(ref_inf.output_rms - ref_nullopt.output_rms) < 1.0e-5);
        free(vt);

        id<MTLBuffer> b_cfg = make_shared_buf(dev, cfg, B * 16u * 4u);
        id<MTLBuffer> b_i = make_shared_buf(dev, iapp, B * Nt * 4u);
        id<MTLBuffer> b_v = make_shared_buf(dev, NULL, B * Nt * 4u);
        id<MTLBuffer> b_ce = make_shared_buf(dev, NULL, B * nx * 4u);
        id<MTLBuffer> b_pe = make_shared_buf(dev, NULL, B * nx * 4u);
        id<MTLBuffer> b_ps = make_shared_buf(dev, NULL, B * nx * 4u);
        id<MTLBuffer> b_j = make_shared_buf(dev, NULL, B * nx * 4u);
        id<MTLBuffer> b_cs = make_shared_buf(dev, NULL, B * nx * 4u);
        id<MTLBuffer> b_sm = make_shared_buf(dev, NULL, B * 8u * 4u);

        for (int m = 0; m < 4; m++) {
            bm_battery_info inf;
            CHECK(bm_gpu_battery_dfn_f32(ctxs[m], wrap_buf(b_cfg, 0), wrap_buf(b_i, 0),
                                         wrap_buf(b_v, 0), wrap_buf(b_ce, 0), wrap_buf(b_pe, 0),
                                         wrap_buf(b_ps, 0), wrap_buf(b_j, 0), wrap_buf(b_cs, 0),
                                         wrap_buf(b_sm, 0), &dp, &inf) == BM_OK);
            CHECK(rel_l2_f32((const float *)b_v.contents, v_ref, B * Nt) < 1.0e-5);
            CHECK(rel_l2_f32((const float *)b_ce.contents, ce_ref, B * nx) < 1.0e-5);
            CHECK(rel_l2_f32((const float *)b_pe.contents, pe_ref, B * nx) < 1.0e-4);
            CHECK(rel_l2_f32((const float *)b_ps.contents, ps_ref, B * nx) < 1.0e-4);
            CHECK(rel_l2_f32((const float *)b_j.contents, j_ref, B * nx) < 1.0e-4);
            CHECK(rel_l2_f32((const float *)b_cs.contents, cs_ref, B * nx) < 1.0e-5);
        }
        free(cfg); free(iapp); free(v_ref); free(ce_ref); free(pe_ref);
        free(ps_ref); free(j_ref); free(cs_ref); free(sm_ref);
    }

    // 3. EIS: all 3 models + KK
    for (int mod = 0; mod < 3; mod++) {
        const uint32_t B = 64u, Nf = 48u;
        bm_battery_eis_params ep = bm_battery_eis_params_default(B, Nf, (bm_battery_eis_model)mod);
        if (mod == 0) ep.flags = BM_BATTERY_EIS_FLAG_KRAMERS_KRONIG;
        if (mod == 1) ep.flags = BM_BATTERY_EIS_FLAG_BLOCKING_WARBURG;
        float *cfg = (float *)malloc(B * 8u * 4u);
        float *fr = (float *)malloc(Nf * 4u);
        float *zr_ref = (float *)malloc(B * Nf * 4u);
        float *zi_ref = (float *)malloc(B * Nf * 4u);
        float *ft_ref = (float *)malloc(B * 8u * 4u);
        for (uint32_t k = 0u; k < Nf; k++) fr[k] = (float)pow(10.0, -3.0 + 8.0 * (double)k / (double)(Nf - 1u));
        for (uint32_t b = 0u; b < B; b++) {
            cfg[b * 8 + 0] = 0.02f + 0.0005f * (float)b;
            cfg[b * 8 + 1] = 0.04f + 0.001f * (float)b;
            cfg[b * 8 + 2] = 0.06f; cfg[b * 8 + 3] = 0.85f + 0.002f * (float)b;
            cfg[b * 8 + 4] = 0.03f; cfg[b * 8 + 5] = 10.0f;
            cfg[b * 8 + 6] = 0.02f; cfg[b * 8 + 7] = 1.0e-7f;
        }
        CHECK(bm_cpu_battery_eis_f32(cfg, fr, zr_ref, zi_ref, ft_ref, &ep, NULL) == BM_OK);
        id<MTLBuffer> b_cfg = make_shared_buf(dev, cfg, B * 8u * 4u);
        id<MTLBuffer> b_fr = make_shared_buf(dev, fr, Nf * 4u);
        id<MTLBuffer> b_zr = make_shared_buf(dev, NULL, B * Nf * 4u);
        id<MTLBuffer> b_zi = make_shared_buf(dev, NULL, B * Nf * 4u);
        id<MTLBuffer> b_ft = make_shared_buf(dev, NULL, B * 8u * 4u);
        for (int m = 0; m < 4; m++) {
            CHECK(bm_gpu_battery_eis_f32(ctxs[m], wrap_buf(b_cfg, 0), wrap_buf(b_fr, 0),
                                         wrap_buf(b_zr, 0), wrap_buf(b_zi, 0),
                                         wrap_buf(b_ft, 0), &ep, NULL) == BM_OK);
            CHECK(rel_l2_f32((const float *)b_zr.contents, zr_ref, B * Nf) < 1.0e-5);
            CHECK(rel_l2_f32((const float *)b_zi.contents, zi_ref, B * Nf) < 1.0e-5);
            CHECK(rel_l2_f32((const float *)b_ft.contents, ft_ref, B * 8u) < 1.0e-4);
        }
        free(cfg); free(fr); free(zr_ref); free(zi_ref); free(ft_ref);
    }

    // 4. Aging (with trace)
    {
        const uint32_t B = 96u, Nc = 400u;
        bm_battery_aging_params ap = bm_battery_aging_params_default(B, Nc);
        ap.sample_stride = 4u;
        uint32_t ns = (Nc + ap.sample_stride - 1u) / ap.sample_stride;
        float *cfg = (float *)malloc(B * 12u * 4u);
        float *st_ref = (float *)malloc(B * 8u * 4u);
        float *tr_ref = (float *)malloc(B * ns * 4u);
        for (uint32_t b = 0u; b < B; b++) {
            fill_aging_cell(cfg + b * 12u, 270.15f + 0.6f * (float)b, 0.8f + 0.03f * (float)b,
                            1.0f, 0.8f, 3600.0f, 1.0e-9f, -0.02f);
        }
        CHECK(bm_cpu_battery_aging_f32(cfg, st_ref, tr_ref, &ap, NULL) == BM_OK);
        id<MTLBuffer> b_cfg = make_shared_buf(dev, cfg, B * 12u * 4u);
        id<MTLBuffer> b_st = make_shared_buf(dev, NULL, B * 8u * 4u);
        id<MTLBuffer> b_tr = make_shared_buf(dev, NULL, B * ns * 4u);
        for (int m = 0; m < 4; m++) {
            CHECK(bm_gpu_battery_aging_f32(ctxs[m], wrap_buf(b_cfg, 0), wrap_buf(b_st, 0),
                                           wrap_buf(b_tr, 0), &ap, NULL) == BM_OK);
            CHECK(rel_l2_f32((const float *)b_st.contents, st_ref, B * 8u) < 1.0e-5);
            CHECK(rel_l2_f32((const float *)b_tr.contents, tr_ref, B * ns) < 1.0e-5);
        }
        free(cfg); free(st_ref); free(tr_ref);
    }

    // 5. Thermal3D (adiabatic + Dirichlet + convective + Bernardi elec_in)
    {
        const uint32_t nx = 24u, ny = 20u, nz = 12u, N = nx * ny * nz;
        bm_battery_thermal3d_params tp = bm_battery_thermal3d_params_default(nx, ny, nz, 12u, 0.5f);
        tp.bc_type[0] = BM_BATTERY_THERMAL_BC_DIRICHLET;
        tp.bc_type[3] = BM_BATTERY_THERMAL_BC_CONVECTIVE;
        tp.h_face = 35.0f;
        float *tin = (float *)malloc(N * 4u);
        float *cin = (float *)malloc(N * 4u * 4u);
        float *elec = (float *)malloc(N * 4u * 4u);
        float *to_ref = (float *)malloc(N * 4u);
        float *co_ref = (float *)malloc(N * 4u * 4u);
        float *qo_ref = (float *)malloc(N * 4u);
        float ps_ref[8];
        for (uint32_t i = 0u; i < N; i++) {
            tin[i] = 340.0f + ((i == N / 2u) ? 75.0f : 0.0f);
            for (uint32_t s = 0u; s < 4u; s++) cin[i * 4u + s] = 0.9f;
            elec[i * 4u + 0u] = 1.5e4f; elec[i * 4u + 1u] = 0.12f;
            elec[i * 4u + 2u] = -1.5e-4f; elec[i * 4u + 3u] = 500.0f;
        }
        CHECK(bm_cpu_battery_thermal3d_f32(tin, cin, elec, to_ref, co_ref, qo_ref, ps_ref, &tp, NULL) == BM_OK);
        id<MTLBuffer> b_ti = make_shared_buf(dev, tin, N * 4u);
        id<MTLBuffer> b_ci = make_shared_buf(dev, cin, N * 4u * 4u);
        id<MTLBuffer> b_el = make_shared_buf(dev, elec, N * 4u * 4u);
        id<MTLBuffer> b_to = make_shared_buf(dev, NULL, N * 4u);
        id<MTLBuffer> b_co = make_shared_buf(dev, NULL, N * 4u * 4u);
        id<MTLBuffer> b_qo = make_shared_buf(dev, NULL, N * 4u);
        id<MTLBuffer> b_ps = make_shared_buf(dev, NULL, 8u * 4u);
        for (int m = 0; m < 4; m++) {
            CHECK(bm_gpu_battery_thermal3d_f32(ctxs[m], wrap_buf(b_ti, 0), wrap_buf(b_ci, 0),
                                               wrap_buf(b_el, 0), wrap_buf(b_to, 0),
                                               wrap_buf(b_co, 0), wrap_buf(b_qo, 0),
                                               wrap_buf(b_ps, 0), &tp, NULL) == BM_OK);
            CHECK(rel_l2_f32((const float *)b_to.contents, to_ref, N) < 1.0e-5);
            CHECK(rel_l2_f32((const float *)b_co.contents, co_ref, N * 4u) < 1.0e-5);
            CHECK(rel_l2_f32((const float *)b_qo.contents, qo_ref, N) < 1.0e-4);
            CHECK(rel_l2_f32((const float *)b_ps.contents, ps_ref, 8u) < 1.0e-4);
        }
        free(tin); free(cin); free(elec); free(to_ref); free(co_ref); free(qo_ref);
    }

    // 6. BMS EKF (analytical & tabulated OCV)
    for (int use_tab = 0; use_tab < 2; use_tab++) {
        const uint32_t B = 64u, Nt = 64u;
        bm_battery_bms_ekf_params kp = bm_battery_bms_ekf_params_default(B, Nt, 1.0f);
        kp.r0_adapt_rate = 1.0e-3f;
        kp.soh_adapt_rate = 1.0e-4f;
        float ocv_tab[33];
        if (use_tab) {
            kp.n_ocv = 33u;
            for (uint32_t k = 0u; k < 33u; k++) bm_battery_ocv_ecm_f32((float)k / 32.0f, &ocv_tab[k], NULL);
        }
        float *x0 = (float *)malloc(B * 3u * 4u);
        float *cov0 = (float *)malloc(B * 6u * 4u);
        float *cfg = (float *)malloc(B * 12u * 4u);
        float *im = (float *)malloc(B * Nt * 4u);
        float *vm = (float *)malloc(B * Nt * 4u);
        float *so_ref = (float *)malloc(B * Nt * 4u);
        float *vp_ref = (float *)malloc(B * Nt * 4u);
        float *ni_ref = (float *)malloc(B * Nt * 4u);
        float *st_ref = (float *)malloc(B * 12u * 4u);
        for (uint32_t b = 0u; b < B; b++) {
            fill_ekf_cell(x0 + b * 3u, cov0 + b * 6u, cfg + b * 12u, 0.35f + 0.008f * (float)b, 1.0e-4f);
            for (uint32_t t = 0u; t < Nt; t++) {
                im[b * Nt + t] = 12.0f + 5.0f * sinf(0.1f * (float)(t + b));
                vm[b * Nt + t] = 3.75f - 0.001f * (float)t;
            }
        }
        CHECK(bm_cpu_battery_bms_ekf_f32(x0, cov0, cfg, im, vm, use_tab ? ocv_tab : NULL,
                                         so_ref, vp_ref, ni_ref, st_ref, &kp, NULL) == BM_OK);
        id<MTLBuffer> b_x0 = make_shared_buf(dev, x0, B * 3u * 4u);
        id<MTLBuffer> b_c0 = make_shared_buf(dev, cov0, B * 6u * 4u);
        id<MTLBuffer> b_cf = make_shared_buf(dev, cfg, B * 12u * 4u);
        id<MTLBuffer> b_im = make_shared_buf(dev, im, B * Nt * 4u);
        id<MTLBuffer> b_vm = make_shared_buf(dev, vm, B * Nt * 4u);
        id<MTLBuffer> b_ot = use_tab ? make_shared_buf(dev, ocv_tab, 33u * 4u) : nil;
        id<MTLBuffer> b_so = make_shared_buf(dev, NULL, B * Nt * 4u);
        id<MTLBuffer> b_vp = make_shared_buf(dev, NULL, B * Nt * 4u);
        id<MTLBuffer> b_ni = make_shared_buf(dev, NULL, B * Nt * 4u);
        id<MTLBuffer> b_st = make_shared_buf(dev, NULL, B * 12u * 4u);
        for (int m = 0; m < 4; m++) {
            CHECK(bm_gpu_battery_bms_ekf_f32(ctxs[m], wrap_buf(b_x0, 0), wrap_buf(b_c0, 0),
                                             wrap_buf(b_cf, 0), wrap_buf(b_im, 0), wrap_buf(b_vm, 0),
                                             use_tab ? wrap_buf(b_ot, 0) : null_buf(),
                                             wrap_buf(b_so, 0), wrap_buf(b_vp, 0),
                                             wrap_buf(b_ni, 0), wrap_buf(b_st, 0), &kp, NULL) == BM_OK);
            CHECK(rel_l2_f32((const float *)b_so.contents, so_ref, B * Nt) < 1.0e-5);
            CHECK(rel_l2_f32((const float *)b_vp.contents, vp_ref, B * Nt) < 1.0e-5);
            CHECK(rel_l2_f32((const float *)b_ni.contents, ni_ref, B * Nt) < 1.0e-4);
            CHECK(rel_l2_f32((const float *)b_st.contents, st_ref, B * 12u) < 1.0e-5);
        }
        free(x0); free(cov0); free(cfg); free(im); free(vm);
        free(so_ref); free(vp_ref); free(ni_ref); free(st_ref);
    }
}

static void test_hw_private_matrix(id<MTLDevice> dev, id<MTLCommandQueue> q,
                                   bm_gpu_battery *ctx_gpu, bm_gpu_battery *ctx_het,
                                   bm_gpu_battery *ctx_auto, bm_gpu_battery *ctx_cpu)
{
    printf("[battery_hw] strict 4-mode MTLStorageModePrivate matrix & NONFINITE > RANGE on private (info == NULL)...\n");

    // 1. SPMe private matrix + NONFINITE > RANGE on private with info == NULL
    {
        const uint32_t B = 8u, Nt = 8u;
        bm_battery_spme_params sp = bm_battery_spme_params_default(B, Nt, 1.0f);
        float cfg[8 * 16], iapp[8 * 8], v_ref[8 * 8], v_priv[8 * 8];
        for (uint32_t b = 0u; b < B; b++) fill_spme_cell(cfg + b * 16u, 0.65f, 298.15f);
        for (uint32_t i = 0u; i < B * Nt; i++) iapp[i] = 10.0f;
        CHECK(bm_cpu_battery_spme_f32(cfg, iapp, v_ref, NULL, NULL, NULL, NULL, &sp, NULL) == BM_OK);

        id<MTLBuffer> scfg = make_shared_buf(dev, cfg, sizeof cfg);
        id<MTLBuffer> si = make_shared_buf(dev, iapp, sizeof iapp);
        id<MTLBuffer> pcfg = make_private_from_shared(dev, q, scfg, sizeof cfg);
        id<MTLBuffer> pi = make_private_from_shared(dev, q, si, sizeof iapp);
        id<MTLBuffer> pv = [dev newBufferWithLength:sizeof v_priv options:MTLResourceStorageModePrivate];

        CHECK(bm_gpu_battery_spme_f32(ctx_cpu, wrap_buf(pcfg, 0), wrap_buf(pi, 0), wrap_buf(pv, 0),
                                      null_buf(), null_buf(), null_buf(), null_buf(), &sp, NULL) == BM_ERR_ARG);
        CHECK(bm_gpu_battery_spme_f32(ctx_het, wrap_buf(pcfg, 0), wrap_buf(pi, 0), wrap_buf(pv, 0),
                                      null_buf(), null_buf(), null_buf(), null_buf(), &sp, NULL) == BM_ERR_ARG);
        CHECK(bm_gpu_battery_spme_f32(ctx_gpu, wrap_buf(pcfg, 0), wrap_buf(pi, 0), wrap_buf(pv, 0),
                                      null_buf(), null_buf(), null_buf(), null_buf(), &sp, NULL) == BM_OK);
        read_private_to_host(dev, q, pv, v_priv, sizeof v_priv);
        CHECK(rel_l2_f32(v_priv, v_ref, B * Nt) < 1.0e-5);
        CHECK(bm_gpu_battery_spme_f32(ctx_auto, wrap_buf(pcfg, 0), wrap_buf(pi, 0), wrap_buf(pv, 0),
                                      null_buf(), null_buf(), null_buf(), null_buf(), &sp, NULL) == BM_OK);

        // Private RANGE then RANGE + NONFINITE with info == NULL
        cfg[0] = -1.0f;
        id<MTLBuffer> pcfg_r = make_private_from_shared(dev, q, make_shared_buf(dev, cfg, sizeof cfg), sizeof cfg);
        CHECK(bm_gpu_battery_spme_f32(ctx_gpu, wrap_buf(pcfg_r, 0), wrap_buf(pi, 0), wrap_buf(pv, 0),
                                      null_buf(), null_buf(), null_buf(), null_buf(), &sp, NULL) == BM_ERR_RANGE);
        iapp[B * Nt - 1u] = NAN;
        id<MTLBuffer> pi_n = make_private_from_shared(dev, q, make_shared_buf(dev, iapp, sizeof iapp), sizeof iapp);
        CHECK(bm_gpu_battery_spme_f32(ctx_gpu, wrap_buf(pcfg_r, 0), wrap_buf(pi_n, 0), wrap_buf(pv, 0),
                                      null_buf(), null_buf(), null_buf(), null_buf(), &sp, NULL) == BM_ERR_NONFINITE);
    }

    // 2. DFN private matrix + NONFINITE > RANGE
    {
        const uint32_t B = 4u, Nt = 4u;
        bm_battery_dfn_params dp = bm_battery_dfn_params_default(B, Nt, 1.0f);
        float cfg[4 * 16], iapp[4 * 4], v_ref[4 * 4], v_priv[4 * 4];
        for (uint32_t b = 0u; b < B; b++) fill_spme_cell(cfg + b * 16u, 0.7f, 298.15f);
        for (uint32_t i = 0u; i < B * Nt; i++) iapp[i] = 10.0f;
        CHECK(bm_cpu_battery_dfn_f32(cfg, iapp, v_ref, NULL, NULL, NULL, NULL, NULL, NULL, &dp, NULL) == BM_OK);
        id<MTLBuffer> pcfg = make_private_from_shared(dev, q, make_shared_buf(dev, cfg, sizeof cfg), sizeof cfg);
        id<MTLBuffer> pi = make_private_from_shared(dev, q, make_shared_buf(dev, iapp, sizeof iapp), sizeof iapp);
        id<MTLBuffer> pv = [dev newBufferWithLength:sizeof v_priv options:MTLResourceStorageModePrivate];
        CHECK(bm_gpu_battery_dfn_f32(ctx_cpu, wrap_buf(pcfg, 0), wrap_buf(pi, 0), wrap_buf(pv, 0),
                                     null_buf(), null_buf(), null_buf(), null_buf(), null_buf(), null_buf(), &dp, NULL) == BM_ERR_ARG);
        CHECK(bm_gpu_battery_dfn_f32(ctx_het, wrap_buf(pcfg, 0), wrap_buf(pi, 0), wrap_buf(pv, 0),
                                     null_buf(), null_buf(), null_buf(), null_buf(), null_buf(), null_buf(), &dp, NULL) == BM_ERR_ARG);
        CHECK(bm_gpu_battery_dfn_f32(ctx_gpu, wrap_buf(pcfg, 0), wrap_buf(pi, 0), wrap_buf(pv, 0),
                                     null_buf(), null_buf(), null_buf(), null_buf(), null_buf(), null_buf(), &dp, NULL) == BM_OK);
        read_private_to_host(dev, q, pv, v_priv, sizeof v_priv);
        CHECK(rel_l2_f32(v_priv, v_ref, B * Nt) < 1.0e-5);
        CHECK(bm_gpu_battery_dfn_f32(ctx_auto, wrap_buf(pcfg, 0), wrap_buf(pi, 0), wrap_buf(pv, 0),
                                     null_buf(), null_buf(), null_buf(), null_buf(), null_buf(), null_buf(), &dp, NULL) == BM_OK);
        cfg[0] = -1.0f;
        id<MTLBuffer> pcfg_r = make_private_from_shared(dev, q, make_shared_buf(dev, cfg, sizeof cfg), sizeof cfg);
        CHECK(bm_gpu_battery_dfn_f32(ctx_gpu, wrap_buf(pcfg_r, 0), wrap_buf(pi, 0), wrap_buf(pv, 0),
                                     null_buf(), null_buf(), null_buf(), null_buf(), null_buf(), null_buf(), &dp, NULL) == BM_ERR_RANGE);
        cfg[3 * 16 + 2] = INFINITY;
        id<MTLBuffer> pcfg_rn = make_private_from_shared(dev, q, make_shared_buf(dev, cfg, sizeof cfg), sizeof cfg);
        CHECK(bm_gpu_battery_dfn_f32(ctx_gpu, wrap_buf(pcfg_rn, 0), wrap_buf(pi, 0), wrap_buf(pv, 0),
                                     null_buf(), null_buf(), null_buf(), null_buf(), null_buf(), null_buf(), &dp, NULL) == BM_ERR_NONFINITE);
    }

    // 3. EIS private matrix + NONFINITE > RANGE
    {
        const uint32_t B = 8u, Nf = 8u;
        bm_battery_eis_params ep = bm_battery_eis_params_default(B, Nf, BM_BATTERY_EIS_RANDLES);
        float cfg[8 * 8], fr[8];
        for (uint32_t k = 0u; k < Nf; k++) fr[k] = (float)pow(10.0, -1.0 + (double)k);
        for (uint32_t b = 0u; b < B; b++) {
            cfg[b*8+0]=0.02f; cfg[b*8+1]=0.05f; cfg[b*8+2]=0.05f; cfg[b*8+3]=0.9f;
            cfg[b*8+4]=0.03f; cfg[b*8+5]=8.0f; cfg[b*8+6]=0.0f; cfg[b*8+7]=0.0f;
        }
        id<MTLBuffer> pcfg = make_private_from_shared(dev, q, make_shared_buf(dev, cfg, sizeof cfg), sizeof cfg);
        id<MTLBuffer> pfr = make_private_from_shared(dev, q, make_shared_buf(dev, fr, sizeof fr), sizeof fr);
        id<MTLBuffer> pzr = [dev newBufferWithLength:B*Nf*4u options:MTLResourceStorageModePrivate];
        id<MTLBuffer> pzi = [dev newBufferWithLength:B*Nf*4u options:MTLResourceStorageModePrivate];
        CHECK(bm_gpu_battery_eis_f32(ctx_cpu, wrap_buf(pcfg, 0), wrap_buf(pfr, 0), wrap_buf(pzr, 0), wrap_buf(pzi, 0), null_buf(), &ep, NULL) == BM_ERR_ARG);
        CHECK(bm_gpu_battery_eis_f32(ctx_het, wrap_buf(pcfg, 0), wrap_buf(pfr, 0), wrap_buf(pzr, 0), wrap_buf(pzi, 0), null_buf(), &ep, NULL) == BM_ERR_ARG);
        CHECK(bm_gpu_battery_eis_f32(ctx_gpu, wrap_buf(pcfg, 0), wrap_buf(pfr, 0), wrap_buf(pzr, 0), wrap_buf(pzi, 0), null_buf(), &ep, NULL) == BM_OK);
        CHECK(bm_gpu_battery_eis_f32(ctx_auto, wrap_buf(pcfg, 0), wrap_buf(pfr, 0), wrap_buf(pzr, 0), wrap_buf(pzi, 0), null_buf(), &ep, NULL) == BM_OK);
        fr[0] = -1.0f;
        id<MTLBuffer> pfr_r = make_private_from_shared(dev, q, make_shared_buf(dev, fr, sizeof fr), sizeof fr);
        CHECK(bm_gpu_battery_eis_f32(ctx_gpu, wrap_buf(pcfg, 0), wrap_buf(pfr_r, 0), wrap_buf(pzr, 0), wrap_buf(pzi, 0), null_buf(), &ep, NULL) == BM_ERR_RANGE);
        cfg[7 * 8 + 1] = NAN;
        id<MTLBuffer> pcfg_n = make_private_from_shared(dev, q, make_shared_buf(dev, cfg, sizeof cfg), sizeof cfg);
        CHECK(bm_gpu_battery_eis_f32(ctx_gpu, wrap_buf(pcfg_n, 0), wrap_buf(pfr_r, 0), wrap_buf(pzr, 0), wrap_buf(pzi, 0), null_buf(), &ep, NULL) == BM_ERR_NONFINITE);
    }

    // 4. Aging private matrix + NONFINITE > RANGE
    {
        const uint32_t B = 8u, Nc = 50u;
        bm_battery_aging_params ap = bm_battery_aging_params_default(B, Nc);
        float cfg[8 * 12];
        for (uint32_t b = 0u; b < B; b++) fill_aging_cell(cfg + b * 12u, 298.15f, 1.0f, 1.0f, 0.8f, 3600.0f, 0.0f, 0.0f);
        id<MTLBuffer> pcfg = make_private_from_shared(dev, q, make_shared_buf(dev, cfg, sizeof cfg), sizeof cfg);
        id<MTLBuffer> pst = [dev newBufferWithLength:B*8u*4u options:MTLResourceStorageModePrivate];
        CHECK(bm_gpu_battery_aging_f32(ctx_cpu, wrap_buf(pcfg, 0), wrap_buf(pst, 0), null_buf(), &ap, NULL) == BM_ERR_ARG);
        CHECK(bm_gpu_battery_aging_f32(ctx_het, wrap_buf(pcfg, 0), wrap_buf(pst, 0), null_buf(), &ap, NULL) == BM_ERR_ARG);
        CHECK(bm_gpu_battery_aging_f32(ctx_gpu, wrap_buf(pcfg, 0), wrap_buf(pst, 0), null_buf(), &ap, NULL) == BM_OK);
        CHECK(bm_gpu_battery_aging_f32(ctx_auto, wrap_buf(pcfg, 0), wrap_buf(pst, 0), null_buf(), &ap, NULL) == BM_OK);
        cfg[0] = -1.0f;
        id<MTLBuffer> pcfg_r = make_private_from_shared(dev, q, make_shared_buf(dev, cfg, sizeof cfg), sizeof cfg);
        CHECK(bm_gpu_battery_aging_f32(ctx_gpu, wrap_buf(pcfg_r, 0), wrap_buf(pst, 0), null_buf(), &ap, NULL) == BM_ERR_RANGE);
        cfg[7 * 12 + 3] = NAN;
        id<MTLBuffer> pcfg_rn = make_private_from_shared(dev, q, make_shared_buf(dev, cfg, sizeof cfg), sizeof cfg);
        CHECK(bm_gpu_battery_aging_f32(ctx_gpu, wrap_buf(pcfg_rn, 0), wrap_buf(pst, 0), null_buf(), &ap, NULL) == BM_ERR_NONFINITE);
    }

    // 5. Thermal3D private matrix + NONFINITE > RANGE
    {
        bm_battery_thermal3d_params tp = bm_battery_thermal3d_params_default(8u, 8u, 4u, 4u, 0.5f);
        float tin[256], cin[1024];
        for (int i = 0; i < 256; i++) tin[i] = 310.0f;
        for (int i = 0; i < 1024; i++) cin[i] = 1.0f;
        id<MTLBuffer> pti = make_private_from_shared(dev, q, make_shared_buf(dev, tin, sizeof tin), sizeof tin);
        id<MTLBuffer> pci = make_private_from_shared(dev, q, make_shared_buf(dev, cin, sizeof cin), sizeof cin);
        id<MTLBuffer> pto = [dev newBufferWithLength:sizeof tin options:MTLResourceStorageModePrivate];
        id<MTLBuffer> pco = [dev newBufferWithLength:sizeof cin options:MTLResourceStorageModePrivate];
        CHECK(bm_gpu_battery_thermal3d_f32(ctx_cpu, wrap_buf(pti, 0), wrap_buf(pci, 0), null_buf(),
                                           wrap_buf(pto, 0), wrap_buf(pco, 0), null_buf(), null_buf(), &tp, NULL) == BM_ERR_ARG);
        CHECK(bm_gpu_battery_thermal3d_f32(ctx_het, wrap_buf(pti, 0), wrap_buf(pci, 0), null_buf(),
                                           wrap_buf(pto, 0), wrap_buf(pco, 0), null_buf(), null_buf(), &tp, NULL) == BM_ERR_ARG);
        CHECK(bm_gpu_battery_thermal3d_f32(ctx_gpu, wrap_buf(pti, 0), wrap_buf(pci, 0), null_buf(),
                                           wrap_buf(pto, 0), wrap_buf(pco, 0), null_buf(), null_buf(), &tp, NULL) == BM_OK);
        CHECK(bm_gpu_battery_thermal3d_f32(ctx_auto, wrap_buf(pti, 0), wrap_buf(pci, 0), null_buf(),
                                           wrap_buf(pto, 0), wrap_buf(pco, 0), null_buf(), null_buf(), &tp, NULL) == BM_OK);
        tin[0] = -10.0f;
        id<MTLBuffer> pti_r = make_private_from_shared(dev, q, make_shared_buf(dev, tin, sizeof tin), sizeof tin);
        CHECK(bm_gpu_battery_thermal3d_f32(ctx_gpu, wrap_buf(pti_r, 0), wrap_buf(pci, 0), null_buf(),
                                           wrap_buf(pto, 0), wrap_buf(pco, 0), null_buf(), null_buf(), &tp, NULL) == BM_ERR_RANGE);
        cin[1023] = NAN;
        id<MTLBuffer> pci_n = make_private_from_shared(dev, q, make_shared_buf(dev, cin, sizeof cin), sizeof cin);
        CHECK(bm_gpu_battery_thermal3d_f32(ctx_gpu, wrap_buf(pti_r, 0), wrap_buf(pci_n, 0), null_buf(),
                                           wrap_buf(pto, 0), wrap_buf(pco, 0), null_buf(), null_buf(), &tp, NULL) == BM_ERR_NONFINITE);
    }

    // 6. BMS EKF private matrix + NONFINITE > RANGE
    {
        const uint32_t B = 8u, Nt = 8u;
        bm_battery_bms_ekf_params kp = bm_battery_bms_ekf_params_default(B, Nt, 1.0f);
        float x0[8 * 3], cov0[8 * 6], cfg[8 * 12], im[8 * 8], vm[8 * 8];
        for (uint32_t b = 0u; b < B; b++) fill_ekf_cell(x0 + b * 3u, cov0 + b * 6u, cfg + b * 12u, 0.6f, 1e-4f);
        for (uint32_t i = 0u; i < B * Nt; i++) { im[i] = 10.0f; vm[i] = 3.7f; }
        id<MTLBuffer> px0 = make_private_from_shared(dev, q, make_shared_buf(dev, x0, sizeof x0), sizeof x0);
        id<MTLBuffer> pc0 = make_private_from_shared(dev, q, make_shared_buf(dev, cov0, sizeof cov0), sizeof cov0);
        id<MTLBuffer> pcf = make_private_from_shared(dev, q, make_shared_buf(dev, cfg, sizeof cfg), sizeof cfg);
        id<MTLBuffer> pim = make_private_from_shared(dev, q, make_shared_buf(dev, im, sizeof im), sizeof im);
        id<MTLBuffer> pvm = make_private_from_shared(dev, q, make_shared_buf(dev, vm, sizeof vm), sizeof vm);
        id<MTLBuffer> pso = [dev newBufferWithLength:sizeof im options:MTLResourceStorageModePrivate];
        id<MTLBuffer> pst = [dev newBufferWithLength:sizeof cfg options:MTLResourceStorageModePrivate];
        CHECK(bm_gpu_battery_bms_ekf_f32(ctx_cpu, wrap_buf(px0, 0), wrap_buf(pc0, 0), wrap_buf(pcf, 0),
                                         wrap_buf(pim, 0), wrap_buf(pvm, 0), null_buf(), wrap_buf(pso, 0),
                                         null_buf(), null_buf(), wrap_buf(pst, 0), &kp, NULL) == BM_ERR_ARG);
        CHECK(bm_gpu_battery_bms_ekf_f32(ctx_het, wrap_buf(px0, 0), wrap_buf(pc0, 0), wrap_buf(pcf, 0),
                                         wrap_buf(pim, 0), wrap_buf(pvm, 0), null_buf(), wrap_buf(pso, 0),
                                         null_buf(), null_buf(), wrap_buf(pst, 0), &kp, NULL) == BM_ERR_ARG);
        CHECK(bm_gpu_battery_bms_ekf_f32(ctx_gpu, wrap_buf(px0, 0), wrap_buf(pc0, 0), wrap_buf(pcf, 0),
                                         wrap_buf(pim, 0), wrap_buf(pvm, 0), null_buf(), wrap_buf(pso, 0),
                                         null_buf(), null_buf(), wrap_buf(pst, 0), &kp, NULL) == BM_OK);
        CHECK(bm_gpu_battery_bms_ekf_f32(ctx_auto, wrap_buf(px0, 0), wrap_buf(pc0, 0), wrap_buf(pcf, 0),
                                         wrap_buf(pim, 0), wrap_buf(pvm, 0), null_buf(), wrap_buf(pso, 0),
                                         null_buf(), null_buf(), wrap_buf(pst, 0), &kp, NULL) == BM_OK);
        cov0[1] = 10.0f; // indefinite
        id<MTLBuffer> pc0_r = make_private_from_shared(dev, q, make_shared_buf(dev, cov0, sizeof cov0), sizeof cov0);
        CHECK(bm_gpu_battery_bms_ekf_f32(ctx_gpu, wrap_buf(px0, 0), wrap_buf(pc0_r, 0), wrap_buf(pcf, 0),
                                         wrap_buf(pim, 0), wrap_buf(pvm, 0), null_buf(), wrap_buf(pso, 0),
                                         null_buf(), null_buf(), wrap_buf(pst, 0), &kp, NULL) == BM_ERR_RANGE);
        vm[63] = NAN;
        id<MTLBuffer> pvm_n = make_private_from_shared(dev, q, make_shared_buf(dev, vm, sizeof vm), sizeof vm);
        CHECK(bm_gpu_battery_bms_ekf_f32(ctx_gpu, wrap_buf(px0, 0), wrap_buf(pc0_r, 0), wrap_buf(pcf, 0),
                                         wrap_buf(pim, 0), wrap_buf(pvm_n, 0), null_buf(), wrap_buf(pso, 0),
                                         null_buf(), null_buf(), wrap_buf(pst, 0), &kp, NULL) == BM_ERR_NONFINITE);
    }
}

static void test_hw_encode_single_cb(id<MTLDevice> dev, id<MTLCommandQueue> q,
                                     bm_gpu_battery *ctx_gpu)
{
    printf("[battery_hw] single-CB chaining of all 6 _encode APIs at off4=4u between 0xA5 canaries + 8 in-flight CBs...\n");
    const size_t off4 = 4u;
    const size_t sum_bytes = BM_BATTERY_SUMMARY_WORDS * 4u;

    // Prepare inputs & CPU references for all 6 pillars
    bm_battery_spme_params sp = bm_battery_spme_params_default(16u, 16u, 1.0f);
    float sp_cfg[16 * 16], sp_i[16 * 16], sp_v_ref[16 * 16];
    for (int b = 0; b < 16; b++) fill_spme_cell(sp_cfg + b * 16, 0.55f + 0.01f * (float)b, 298.15f);
    for (int i = 0; i < 256; i++) sp_i[i] = 12.0f;
    CHECK(bm_cpu_battery_spme_f32(sp_cfg, sp_i, sp_v_ref, NULL, NULL, NULL, NULL, &sp, NULL) == BM_OK);

    bm_battery_dfn_params dp = bm_battery_dfn_params_default(4u, 6u, 1.0f);
    float df_cfg[4 * 16], df_i[4 * 6], df_v_ref[4 * 6];
    for (int b = 0; b < 4; b++) fill_spme_cell(df_cfg + b * 16, 0.65f, 298.15f);
    for (int i = 0; i < 24; i++) df_i[i] = 15.0f;
    CHECK(bm_cpu_battery_dfn_f32(df_cfg, df_i, df_v_ref, NULL, NULL, NULL, NULL, NULL, NULL, &dp, NULL) == BM_OK);

    bm_battery_eis_params ep = bm_battery_eis_params_default(16u, 16u, BM_BATTERY_EIS_P2D_SPHERICAL);
    float ei_cfg[16 * 8], ei_fr[16], ei_zr_ref[16 * 16], ei_zi_ref[16 * 16];
    for (int k = 0; k < 16; k++) ei_fr[k] = (float)pow(10.0, -2.0 + 5.0 * (double)k / 15.0);
    for (int b = 0; b < 16; b++) {
        ei_cfg[b*8+0]=0.02f; ei_cfg[b*8+1]=0.05f; ei_cfg[b*8+2]=0.06f; ei_cfg[b*8+3]=0.9f;
        ei_cfg[b*8+4]=0.03f; ei_cfg[b*8+5]=10.0f; ei_cfg[b*8+6]=0.015f; ei_cfg[b*8+7]=0.0f;
    }
    CHECK(bm_cpu_battery_eis_f32(ei_cfg, ei_fr, ei_zr_ref, ei_zi_ref, NULL, &ep, NULL) == BM_OK);

    bm_battery_aging_params ap = bm_battery_aging_params_default(16u, 100u);
    float ag_cfg[16 * 12], ag_st_ref[16 * 8];
    for (int b = 0; b < 16; b++) fill_aging_cell(ag_cfg + b * 12, 298.15f + (float)b, 1.0f, 1.0f, 0.8f, 3600.0f, 0.0f, 0.0f);
    CHECK(bm_cpu_battery_aging_f32(ag_cfg, ag_st_ref, NULL, &ap, NULL) == BM_OK);

    bm_battery_thermal3d_params tp = bm_battery_thermal3d_params_default(8u, 8u, 4u, 6u, 0.5f);
    float th_ti[256], th_ci[1024], th_to_ref[256], th_co_ref[1024];
    for (int i = 0; i < 256; i++) th_ti[i] = 330.0f + (float)(i % 8);
    for (int i = 0; i < 1024; i++) th_ci[i] = 0.9f;
    CHECK(bm_cpu_battery_thermal3d_f32(th_ti, th_ci, NULL, th_to_ref, th_co_ref, NULL, NULL, &tp, NULL) == BM_OK);

    bm_battery_bms_ekf_params kp = bm_battery_bms_ekf_params_default(16u, 16u, 1.0f);
    float ek_x0[16 * 3], ek_c0[16 * 6], ek_cfg[16 * 12], ek_im[16 * 16], ek_vm[16 * 16], ek_so_ref[16 * 16], ek_st_ref[16 * 12];
    for (int b = 0; b < 16; b++) fill_ekf_cell(ek_x0 + b * 3, ek_c0 + b * 6, ek_cfg + b * 12, 0.6f, 1e-4f);
    for (int i = 0; i < 256; i++) { ek_im[i] = 10.0f; ek_vm[i] = 3.7f; }
    CHECK(bm_cpu_battery_bms_ekf_f32(ek_x0, ek_c0, ek_cfg, ek_im, ek_vm, NULL, ek_so_ref, NULL, NULL, ek_st_ref, &kp, NULL) == BM_OK);

    // Build canaried buffers with off4 = 4u
    id<MTLBuffer> b_sp_cfg = make_canaried_buf(dev, off4, sizeof sp_cfg); memcpy((uint8_t *)b_sp_cfg.contents + off4, sp_cfg, sizeof sp_cfg);
    id<MTLBuffer> b_sp_i = make_canaried_buf(dev, off4, sizeof sp_i); memcpy((uint8_t *)b_sp_i.contents + off4, sp_i, sizeof sp_i);
    id<MTLBuffer> b_sp_v = make_canaried_buf(dev, off4, sizeof sp_v_ref);
    id<MTLBuffer> b_sp_s = make_canaried_buf(dev, off4, sum_bytes);

    id<MTLBuffer> b_df_cfg = make_canaried_buf(dev, off4, sizeof df_cfg); memcpy((uint8_t *)b_df_cfg.contents + off4, df_cfg, sizeof df_cfg);
    id<MTLBuffer> b_df_i = make_canaried_buf(dev, off4, sizeof df_i); memcpy((uint8_t *)b_df_i.contents + off4, df_i, sizeof df_i);
    id<MTLBuffer> b_df_v = make_canaried_buf(dev, off4, sizeof df_v_ref);
    id<MTLBuffer> b_df_s = make_canaried_buf(dev, off4, sum_bytes);

    id<MTLBuffer> b_ei_cfg = make_canaried_buf(dev, off4, sizeof ei_cfg); memcpy((uint8_t *)b_ei_cfg.contents + off4, ei_cfg, sizeof ei_cfg);
    id<MTLBuffer> b_ei_fr = make_canaried_buf(dev, off4, sizeof ei_fr); memcpy((uint8_t *)b_ei_fr.contents + off4, ei_fr, sizeof ei_fr);
    id<MTLBuffer> b_ei_zr = make_canaried_buf(dev, off4, sizeof ei_zr_ref);
    id<MTLBuffer> b_ei_zi = make_canaried_buf(dev, off4, sizeof ei_zi_ref);
    id<MTLBuffer> b_ei_s = make_canaried_buf(dev, off4, sum_bytes);

    id<MTLBuffer> b_ag_cfg = make_canaried_buf(dev, off4, sizeof ag_cfg); memcpy((uint8_t *)b_ag_cfg.contents + off4, ag_cfg, sizeof ag_cfg);
    id<MTLBuffer> b_ag_st = make_canaried_buf(dev, off4, sizeof ag_st_ref);
    id<MTLBuffer> b_ag_s = make_canaried_buf(dev, off4, sum_bytes);

    id<MTLBuffer> b_th_ti = make_canaried_buf(dev, off4, sizeof th_ti); memcpy((uint8_t *)b_th_ti.contents + off4, th_ti, sizeof th_ti);
    id<MTLBuffer> b_th_ci = make_canaried_buf(dev, off4, sizeof th_ci); memcpy((uint8_t *)b_th_ci.contents + off4, th_ci, sizeof th_ci);
    id<MTLBuffer> b_th_to = make_canaried_buf(dev, off4, sizeof th_to_ref);
    id<MTLBuffer> b_th_co = make_canaried_buf(dev, off4, sizeof th_co_ref);
    id<MTLBuffer> b_th_s = make_canaried_buf(dev, off4, sum_bytes);

    id<MTLBuffer> b_ek_x0 = make_canaried_buf(dev, off4, sizeof ek_x0); memcpy((uint8_t *)b_ek_x0.contents + off4, ek_x0, sizeof ek_x0);
    id<MTLBuffer> b_ek_c0 = make_canaried_buf(dev, off4, sizeof ek_c0); memcpy((uint8_t *)b_ek_c0.contents + off4, ek_c0, sizeof ek_c0);
    id<MTLBuffer> b_ek_cf = make_canaried_buf(dev, off4, sizeof ek_cfg); memcpy((uint8_t *)b_ek_cf.contents + off4, ek_cfg, sizeof ek_cfg);
    id<MTLBuffer> b_ek_im = make_canaried_buf(dev, off4, sizeof ek_im); memcpy((uint8_t *)b_ek_im.contents + off4, ek_im, sizeof ek_im);
    id<MTLBuffer> b_ek_vm = make_canaried_buf(dev, off4, sizeof ek_vm); memcpy((uint8_t *)b_ek_vm.contents + off4, ek_vm, sizeof ek_vm);
    id<MTLBuffer> b_ek_so = make_canaried_buf(dev, off4, sizeof ek_so_ref);
    id<MTLBuffer> b_ek_st = make_canaried_buf(dev, off4, sizeof ek_st_ref);
    id<MTLBuffer> b_ek_s = make_canaried_buf(dev, off4, sum_bytes);

    id<MTLCommandBuffer> cb = [q commandBuffer];
    CHECK(cb != nil);

    // Pre-encoder atomicity check: reject misaligned offset & overlap BEFORE opening any encoder
    CHECK(bm_gpu_battery_spme_f32_encode(ctx_gpu, (__bridge void *)cb, wrap_buf(b_sp_cfg, 2u),
                                         wrap_buf(b_sp_i, off4), wrap_buf(b_sp_v, off4),
                                         null_buf(), null_buf(), null_buf(), null_buf(),
                                         wrap_buf(b_sp_s, off4), &sp) == BM_ERR_ARG);
    CHECK(bm_gpu_battery_spme_f32_encode(ctx_gpu, (__bridge void *)cb, wrap_buf(b_sp_cfg, off4),
                                         wrap_buf(b_sp_v, off4), wrap_buf(b_sp_v, off4),
                                         null_buf(), null_buf(), null_buf(), null_buf(),
                                         wrap_buf(b_sp_s, off4), &sp) == BM_ERR_ARG);

    // Chain all 6 pillars into ONE command buffer
    CHECK(bm_gpu_battery_spme_f32_encode(ctx_gpu, (__bridge void *)cb, wrap_buf(b_sp_cfg, off4),
                                         wrap_buf(b_sp_i, off4), wrap_buf(b_sp_v, off4),
                                         null_buf(), null_buf(), null_buf(), null_buf(),
                                         wrap_buf(b_sp_s, off4), &sp) == BM_OK);
    CHECK(bm_gpu_battery_dfn_f32_encode(ctx_gpu, (__bridge void *)cb, wrap_buf(b_df_cfg, off4),
                                        wrap_buf(b_df_i, off4), wrap_buf(b_df_v, off4),
                                        null_buf(), null_buf(), null_buf(), null_buf(),
                                        null_buf(), null_buf(), wrap_buf(b_df_s, off4), &dp) == BM_OK);
    CHECK(bm_gpu_battery_eis_f32_encode(ctx_gpu, (__bridge void *)cb, wrap_buf(b_ei_cfg, off4),
                                        wrap_buf(b_ei_fr, off4), wrap_buf(b_ei_zr, off4),
                                        wrap_buf(b_ei_zi, off4), null_buf(),
                                        wrap_buf(b_ei_s, off4), &ep) == BM_OK);
    CHECK(bm_gpu_battery_aging_f32_encode(ctx_gpu, (__bridge void *)cb, wrap_buf(b_ag_cfg, off4),
                                          wrap_buf(b_ag_st, off4), null_buf(),
                                          wrap_buf(b_ag_s, off4), &ap) == BM_OK);
    CHECK(bm_gpu_battery_thermal3d_f32_encode(ctx_gpu, (__bridge void *)cb, wrap_buf(b_th_ti, off4),
                                              wrap_buf(b_th_ci, off4), null_buf(),
                                              wrap_buf(b_th_to, off4), wrap_buf(b_th_co, off4),
                                              null_buf(), null_buf(),
                                              wrap_buf(b_th_s, off4), &tp) == BM_OK);
    CHECK(bm_gpu_battery_bms_ekf_f32_encode(ctx_gpu, (__bridge void *)cb, wrap_buf(b_ek_x0, off4),
                                            wrap_buf(b_ek_c0, off4), wrap_buf(b_ek_cf, off4),
                                            wrap_buf(b_ek_im, off4), wrap_buf(b_ek_vm, off4),
                                            null_buf(), wrap_buf(b_ek_so, off4), null_buf(),
                                            null_buf(), wrap_buf(b_ek_st, off4),
                                            wrap_buf(b_ek_s, off4), &kp) == BM_OK);
    [cb commit];
    [cb waitUntilCompleted];
    CHECK(cb.status == MTLCommandBufferStatusCompleted);

    // Check canaries, parity, and 12-word summaries for all 6
    check_canaries(b_sp_v, off4, sizeof sp_v_ref); check_canaries(b_sp_s, off4, sum_bytes);
    check_canaries(b_df_v, off4, sizeof df_v_ref); check_canaries(b_df_s, off4, sum_bytes);
    check_canaries(b_ei_zr, off4, sizeof ei_zr_ref); check_canaries(b_ei_zi, off4, sizeof ei_zi_ref); check_canaries(b_ei_s, off4, sum_bytes);
    check_canaries(b_ag_st, off4, sizeof ag_st_ref); check_canaries(b_ag_s, off4, sum_bytes);
    check_canaries(b_th_to, off4, sizeof th_to_ref); check_canaries(b_th_co, off4, sizeof th_co_ref); check_canaries(b_th_s, off4, sum_bytes);
    check_canaries(b_ek_so, off4, sizeof ek_so_ref); check_canaries(b_ek_st, off4, sizeof ek_st_ref); check_canaries(b_ek_s, off4, sum_bytes);

    CHECK(rel_l2_f32((const float *)((const uint8_t *)b_sp_v.contents + off4), sp_v_ref, 256u) < 1.0e-5);
    CHECK(rel_l2_f32((const float *)((const uint8_t *)b_df_v.contents + off4), df_v_ref, 24u) < 1.0e-5);
    CHECK(rel_l2_f32((const float *)((const uint8_t *)b_ei_zr.contents + off4), ei_zr_ref, 256u) < 1.0e-5);
    CHECK(rel_l2_f32((const float *)((const uint8_t *)b_ei_zi.contents + off4), ei_zi_ref, 256u) < 1.0e-5);
    CHECK(rel_l2_f32((const float *)((const uint8_t *)b_ag_st.contents + off4), ag_st_ref, 128u) < 1.0e-5);
    CHECK(rel_l2_f32((const float *)((const uint8_t *)b_th_to.contents + off4), th_to_ref, 256u) < 1.0e-5);
    CHECK(rel_l2_f32((const float *)((const uint8_t *)b_ek_so.contents + off4), ek_so_ref, 256u) < 1.0e-5);

    id<MTLBuffer> sums[6] = {b_sp_s, b_df_s, b_ei_s, b_ag_s, b_th_s, b_ek_s};
    for (int i = 0; i < 6; i++) {
        const float *sf = (const float *)((const uint8_t *)sums[i].contents + off4);
        const uint32_t *su = (const uint32_t *)((const uint8_t *)sums[i].contents + off4);
        CHECK(sf[3] == 0.0f && su[11] == 0u && isfinite(sf[10]) && sf[10] >= 0.0f);
    }

    // 8 concurrent in-flight CBs exercising per-slot MTLSharedEvent scratch pool
    id<MTLCommandBuffer> cbs[8];
    id<MTLBuffer> outs[8];
    for (int k = 0; k < 8; k++) {
        outs[k] = make_shared_buf(dev, NULL, sizeof th_to_ref);
        id<MTLBuffer> co = make_shared_buf(dev, NULL, sizeof th_co_ref);
        cbs[k] = [q commandBuffer];
        CHECK(bm_gpu_battery_thermal3d_f32_encode(ctx_gpu, (__bridge void *)cbs[k],
                                                  wrap_buf(b_th_ti, off4), wrap_buf(b_th_ci, off4),
                                                  null_buf(), wrap_buf(outs[k], 0), wrap_buf(co, 0),
                                                  null_buf(), null_buf(), null_buf(), &tp) == BM_OK);
        [cbs[k] commit];
    }
    for (int k = 0; k < 8; k++) {
        [cbs[k] waitUntilCompleted];
        CHECK(cbs[k].status == MTLCommandBufferStatusCompleted);
        CHECK(rel_l2_f32((const float *)outs[k].contents, th_to_ref, 256u) < 1.0e-5);
    }
}

static void test_hw_hetero_splits_and_recal(id<MTLDevice> dev, bm_gpu_battery *ctx_het)
{
    printf("[battery_hw] HETERO extreme 0.01/0.50/0.99 splits, unaligned fallback & 66-call info==NULL recalibration...\n");

    // set_split validation
    CHECK(bm_gpu_battery_set_split(NULL, 0.5f) == BM_ERR_ARG);
    CHECK(bm_gpu_battery_set_split(ctx_het, NAN) == BM_ERR_NONFINITE);
    CHECK(bm_gpu_battery_set_split(ctx_het, -0.1f) == BM_ERR_RANGE);
    CHECK(bm_gpu_battery_set_split(ctx_het, 1.0f) == BM_ERR_RANGE);
    CHECK(bm_gpu_battery_set_split(ctx_het, 0.0f) == BM_OK);

    // Extreme splits 0.01 / 0.50 / 0.99 on SPMe & Aging
    const uint32_t B = 128u, Nt = 32u;
    bm_battery_spme_params sp = bm_battery_spme_params_default(B, Nt, 1.0f);
    float *cfg = (float *)malloc(B * 16u * 4u);
    float *iapp = (float *)malloc(B * Nt * 4u);
    float *v_ref = (float *)malloc(B * Nt * 4u);
    for (uint32_t b = 0u; b < B; b++) {
        fill_spme_cell(cfg + b * 16u, 0.3f + 0.005f * (float)b, 298.15f);
        for (uint32_t t = 0u; t < Nt; t++) iapp[b * Nt + t] = 10.0f + 0.1f * (float)b;
    }
    CHECK(bm_cpu_battery_spme_f32(cfg, iapp, v_ref, NULL, NULL, NULL, NULL, &sp, NULL) == BM_OK);
    id<MTLBuffer> b_cfg = make_shared_buf(dev, cfg, B * 16u * 4u);
    id<MTLBuffer> b_i = make_shared_buf(dev, iapp, B * Nt * 4u);
    id<MTLBuffer> b_v = make_shared_buf(dev, NULL, B * Nt * 4u);

    const float splits[3] = {0.01f, 0.50f, 0.99f};
    for (int s = 0; s < 3; s++) {
        CHECK(bm_gpu_battery_set_split(ctx_het, splits[s]) == BM_OK);
        bm_battery_info inf;
        CHECK(bm_gpu_battery_spme_f32(ctx_het, wrap_buf(b_cfg, 0), wrap_buf(b_i, 0), wrap_buf(b_v, 0),
                                      null_buf(), null_buf(), null_buf(), null_buf(), &sp, &inf) == BM_OK);
        CHECK(rel_l2_f32((const float *)b_v.contents, v_ref, B * Nt) < 1.0e-5);
        CHECK(inf.gpu_items + inf.cpu_items == B);
    }

    // Unaligned tiny-batch fallback (B = 1)
    CHECK(bm_gpu_battery_set_split(ctx_het, 0.50f) == BM_OK);
    bm_battery_spme_params sp_tiny = bm_battery_spme_params_default(1u, Nt, 1.0f);
    CHECK(bm_gpu_battery_spme_f32(ctx_het, wrap_buf(b_cfg, 0), wrap_buf(b_i, 0), wrap_buf(b_v, 0),
                                  null_buf(), null_buf(), null_buf(), null_buf(), &sp_tiny, NULL) == BM_OK);
    CHECK(rel_l2_f32((const float *)b_v.contents, v_ref, Nt) < 1.0e-5);

    // Restore adaptive calibration (0.0f) and run 66 calls with info == NULL (crosses 64-call recal)
    CHECK(bm_gpu_battery_set_split(ctx_het, 0.0f) == BM_OK);
    for (int iter = 0; iter < 66; iter++) {
        CHECK(bm_gpu_battery_spme_f32(ctx_het, wrap_buf(b_cfg, 0), wrap_buf(b_i, 0), wrap_buf(b_v, 0),
                                      null_buf(), null_buf(), null_buf(), null_buf(), &sp, NULL) == BM_OK);
    }
    CHECK(rel_l2_f32((const float *)b_v.contents, v_ref, B * Nt) < 1.0e-5);
    free(cfg); free(iapp); free(v_ref);
}

typedef struct hw_tsan_arg {
    int tid;
    id<MTLDevice> dev;
    id<MTLCommandQueue> q;
    bm_gpu_battery *ctx_gpu;
    bm_gpu_battery *ctx_het;
    int ok;
} hw_tsan_arg;

static void *hw_tsan_worker(void *arg)
{
    @autoreleasepool {
        hw_tsan_arg *a = (hw_tsan_arg *)arg;
        a->ok = 1;
        const uint32_t B = 64u, Nt = 16u;
        bm_battery_spme_params sp = bm_battery_spme_params_default(B, Nt, 1.0f);
        float *cfg = (float *)malloc(B * 16u * 4u);
        float *iapp = (float *)malloc(B * Nt * 4u);
        for (uint32_t b = 0u; b < B; b++) {
            fill_spme_cell(cfg + b * 16u, 0.5f + 0.004f * (float)b, 298.15f);
            for (uint32_t t = 0u; t < Nt; t++) iapp[b * Nt + t] = 10.0f + (float)a->tid;
        }
        id<MTLBuffer> b_cfg = make_shared_buf(a->dev, cfg, B * 16u * 4u);
        id<MTLBuffer> b_i = make_shared_buf(a->dev, iapp, B * Nt * 4u);
        id<MTLBuffer> b_v = make_shared_buf(a->dev, NULL, B * Nt * 4u);

        for (int iter = 0; iter < 4; iter++) {
            if (a->tid == 0) {
                if (bm_gpu_battery_set_split(a->ctx_het, (iter & 1) ? 0.5f : 0.0f) != BM_OK) a->ok = 0;
            }
            if (bm_gpu_battery_spme_f32(a->ctx_het, wrap_buf(b_cfg, 0), wrap_buf(b_i, 0),
                                        wrap_buf(b_v, 0), null_buf(), null_buf(),
                                        null_buf(), null_buf(), &sp, NULL) != BM_OK) a->ok = 0;
            id<MTLCommandBuffer> cb = [a->q commandBuffer];
            if (bm_gpu_battery_spme_f32_encode(a->ctx_gpu, (__bridge void *)cb, wrap_buf(b_cfg, 0),
                                               wrap_buf(b_i, 0), wrap_buf(b_v, 0), null_buf(),
                                               null_buf(), null_buf(), null_buf(), null_buf(), &sp) != BM_OK) a->ok = 0;
            [cb commit];
            [cb waitUntilCompleted];
        }
        free(cfg); free(iapp);
    }
    return NULL;
}

static void test_hw_tsan_stress(id<MTLDevice> dev, id<MTLCommandQueue> q,
                                bm_gpu_battery *ctx_gpu, bm_gpu_battery *ctx_het)
{
    printf("[battery_hw] 4-caller shared-handle GPU/HETERO/_encode/set_split TSan stress...\n");
    pthread_t th[4];
    hw_tsan_arg args[4];
    for (int i = 0; i < 4; i++) {
        args[i].tid = i;
        args[i].dev = dev;
        args[i].q = q;
        args[i].ctx_gpu = ctx_gpu;
        args[i].ctx_het = ctx_het;
        args[i].ok = 0;
        CHECK(pthread_create(&th[i], NULL, hw_tsan_worker, &args[i]) == 0);
    }
    for (int i = 0; i < 4; i++) {
        CHECK(pthread_join(th[i], NULL) == 0);
        CHECK(args[i].ok == 1);
    }
}

static void test_cpu_audit_hardening(void)
{
    printf("[battery] CPU audit hardening (FTZ/overflow/pre-clamp/KK/derived-bounds)...\n");

    // 1. Aging: q0 = 1e38f (no 1/q0 FTZ), l0 = 1e20f / 1e-20f (safe hypot), derived overflow -> RANGE
    {
        float cfg4[48], st4[32];
        for (int b = 0; b < 4; b++) {
            float *c = cfg4 + b * 12;
            c[0] = (b == 1) ? 1.0e20f : ((b == 2) ? 1.0e-20f : 1.0e-8f);
            c[1] = (b == 0) ? 1.0e38f : 5.0f;
            c[2] = 0.02f; c[3] = 298.15f; c[4] = 1.0f; c[5] = 1.0f;
            c[6] = 0.8f; c[7] = 0.5f; c[8] = 3600.0f; c[9] = 0.0f;
            c[10] = 0.0f; c[11] = 1.0f;
        }
        bm_battery_aging_params ap = bm_battery_aging_params_default(4u, 20u);
        CHECK(bm_cpu_battery_aging_f32(cfg4, st4, NULL, &ap, NULL) == BM_OK);
        for (int i = 0; i < 32; i++) CHECK(isfinite(st4[i]));
        CHECK(st4[0 * 8 + 2] > 1.0e37f); // q_rem = q0 * soh finite at q0 = 1e38f
        CHECK(st4[1 * 8 + 0] >= 1.0e20f);
        CHECK(st4[2 * 8 + 0] > 1.0e-20f);

        // Derived-parameter overflow -> BM_ERR_RANGE (both NEON B=4 and scalar B=1)
        float cfg_bad[48];
        memcpy(cfg_bad, cfg4, sizeof cfg4);
        cfg_bad[4] = 1.0e-36f; // t_chg = dod * 3600 / c_chg -> +Inf
        bm_battery_aging_params ap_z = ap;
        ap_z.k_pl_ref = 0.0f; // 0 * Inf would be NaN without guard
        CHECK(bm_cpu_battery_aging_f32(cfg_bad, st4, NULL, &ap_z, NULL) == BM_ERR_RANGE);
        ap_z.batch = 1u;
        CHECK(bm_cpu_battery_aging_f32(cfg_bad, st4, NULL, &ap_z, NULL) == BM_ERR_RANGE);

        memcpy(cfg_bad, cfg4, sizeof cfg4);
        cfg_bad[4] = 2.0e38f; cfg_bad[5] = 2.0e38f; // c_chg + c_dis -> +Inf
        ap_z = ap; ap_z.k_lam = 0.0f;
        CHECK(bm_cpu_battery_aging_f32(cfg_bad, st4, NULL, &ap_z, NULL) == BM_ERR_RANGE);
        ap_z.batch = 1u;
        CHECK(bm_cpu_battery_aging_f32(cfg_bad, st4, NULL, &ap_z, NULL) == BM_ERR_RANGE);

        memcpy(cfg_bad, cfg4, sizeof cfg4);
        cfg_bad[3] = 1.0e-36f; // temp -> pl_frt = +Inf
        CHECK(bm_cpu_battery_aging_f32(cfg_bad, st4, NULL, &ap, NULL) == BM_ERR_RANGE);
    }

    // 2. EKF: pre-clamp soc_m overflow -> BM_ERR_NONFINITE on both NEON (B=4) & scalar (B=1),
    //    and r0 adaptation at large ik = 1e20f stays finite (no Inf/Inf NaN)
    {
        float st_init[12], cov_init[24], cfg[48], im[16], vm[16], soc[16], st_o[48];
        for (int b = 0; b < 4; b++) {
            st_init[b * 3 + 0] = 0.5f; st_init[b * 3 + 1] = 0.0f; st_init[b * 3 + 2] = 0.0f;
            cov_init[b * 6 + 0] = 1e-3f; cov_init[b * 6 + 1] = 0.0f; cov_init[b * 6 + 2] = 0.0f;
            cov_init[b * 6 + 3] = 1e-3f; cov_init[b * 6 + 4] = 0.0f; cov_init[b * 6 + 5] = 1e-3f;
            float *c = cfg + b * 12;
            c[0] = 1.0f; c[1] = 0.02f; c[2] = 0.01f; c[3] = 100.0f;
            c[4] = 0.01f; c[5] = 500.0f; c[6] = 1e-6f; c[7] = 1e-6f; c[8] = 1e-6f;
            c[9] = 1e-3f; c[10] = 1.0f; c[11] = 1.0f;
            for (int t = 0; t < 4; t++) {
                im[b * 4 + t] = (b == 0 && t == 0) ? 1.0e38f : 1.0f;
                vm[b * 4 + t] = 3.7f;
            }
        }
        bm_battery_bms_ekf_params ep = bm_battery_bms_ekf_params_default(4u, 4u, 100.0f);
        ep.r0_adapt_rate = 1.0e-3f;
        CHECK(bm_cpu_battery_bms_ekf_f32(st_init, cov_init, cfg, im, vm, NULL, soc, NULL, NULL, st_o, &ep, NULL) == BM_ERR_NONFINITE);
        ep.batch = 1u;
        CHECK(bm_cpu_battery_bms_ekf_f32(st_init, cov_init, cfg, im, vm, NULL, soc, NULL, NULL, st_o, &ep, NULL) == BM_ERR_NONFINITE);

        // Large ik = 1e20f with small dt=1e-20f so soc_m is finite, r0 adaptation uses safe ik^2 guard
        for (int b = 0; b < 4; b++) {
            cfg[b * 12 + 0] = 1.0e20f;
            cfg[b * 12 + 1] = 0.0f;
            cfg[b * 12 + 2] = 1.0e-20f; cfg[b * 12 + 3] = 1.0e20f;
            cfg[b * 12 + 4] = 1.0e-20f; cfg[b * 12 + 5] = 1.0e20f;
            for (int t = 0; t < 4; t++) {
                im[b * 4 + t] = (t == 1) ? 1.0e20f : 0.0f;
                vm[b * 4 + t] = 3.7f;
            }
        }
        ep = bm_battery_bms_ekf_params_default(4u, 4u, 1.0f);
        ep.r0_adapt_rate = 1.0e-3f;
        CHECK(bm_cpu_battery_bms_ekf_f32(st_init, cov_init, cfg, im, vm, NULL, soc, NULL, NULL, st_o, &ep, NULL) == BM_OK);
        for (int i = 0; i < 48; i++) CHECK(isfinite(st_o[i]));
        ep.batch = 1u;
        CHECK(bm_cpu_battery_bms_ekf_f32(st_init, cov_init, cfg, im, vm, NULL, soc, NULL, NULL, st_o, &ep, NULL) == BM_OK);
        for (int i = 0; i < 12; i++) CHECK(isfinite(st_o[i]));
    }

    // 3. SPMe scalar tail (B=1) pre-clamp overflow parity -> BM_ERR_NONFINITE
    {
        float cfg[16], im[4] = {1.0e38f, 1.0e38f, 1.0e38f, 1.0e38f}, vo[4];
        fill_spme_cell(cfg, 0.5f, 298.15f);
        bm_battery_spme_params sp = bm_battery_spme_params_default(1u, 4u, 1.0f);
        CHECK(bm_cpu_battery_spme_f32(cfg, im, vo, NULL, NULL, NULL, NULL, &sp, NULL) == BM_ERR_NONFINITE);
    }

    // 4. EIS Kramers-Kronig duplicate frequencies -> BM_OK with finite features[7]
    {
        float cfg[8] = {0.02f, 0.03f, 0.1f, 0.9f, 0.02f, 5.0f, 0.01f, 1e-6f};
        float freqs[6] = {0.1f, 1.0f, 10.0f, 10.0f, 100.0f, 1000.0f};
        float zr[6], zi[6], feat[8];
        bm_battery_eis_params ep = bm_battery_eis_params_default(1u, 6u, BM_BATTERY_EIS_RANDLES);
        ep.flags = BM_BATTERY_EIS_FLAG_KRAMERS_KRONIG;
        CHECK(bm_cpu_battery_eis_f32(cfg, freqs, zr, zi, feat, &ep, NULL) == BM_OK);
        for (int i = 0; i < 8; i++) CHECK(isfinite(feat[i]));
    }

    // 5. Thermal3D extreme cp / dt derived bounds
    {
        bm_battery_thermal3d_params tp = bm_battery_thermal3d_params_default(4u, 4u, 4u, 2u, 1.0f);
        tp.rho = 1.0f; tp.cp = 1.0e38f;
        CHECK(bm_battery_thermal3d_params_check(&tp) == BM_OK);
        float t_in[64], c_in[256], t_out[64], c_out[256], q_out[64], psum[8];
        for (int i = 0; i < 64; i++) t_in[i] = 300.0f;
        for (int i = 0; i < 256; i++) c_in[i] = 0.5f;
        CHECK(bm_cpu_battery_thermal3d_f32(t_in, c_in, NULL, t_out, c_out, q_out, psum, &tp, NULL) == BM_OK);
        for (int i = 0; i < 64; i++) { CHECK(isfinite(t_out[i])); CHECK(isfinite(q_out[i])); }
        // rcp / dt overflow -> BM_ERR_RANGE
        tp.dt = 1.0e-10f;
        CHECK(bm_battery_thermal3d_params_check(&tp) == BM_ERR_RANGE);
    }
}

static void test_hw_audit_hardening(id<MTLDevice> dev, bm_gpu_battery *ctx_gpu,
                                    bm_gpu_battery *ctx_het, bm_gpu_battery *ctx_cpu)
{
    printf("[battery_hw] GPU/HETERO audit hardening parity (G16 FTZ, pre-clamp, KK, Thermal3D)...\n");

    // 1. Aging G16 FTZ (q0 = 1e38f), safe hypot (l0 = 1e20f / 1e-20f), derived RANGE parity
    {
        const uint32_t B = 64u;
        float *cfg = (float *)malloc(B * 12u * 4u);
        float *st_cpu = (float *)malloc(B * 8u * 4u);
        for (uint32_t b = 0u; b < B; b++) {
            float *c = cfg + b * 12u;
            c[0] = (b % 3u == 1u) ? 1.0e20f : ((b % 3u == 2u) ? 1.0e-20f : 1.0e-8f);
            c[1] = (b % 3u == 0u) ? 1.0e38f : 5.0f;
            c[2] = 0.02f; c[3] = 298.15f; c[4] = 1.0f; c[5] = 1.0f;
            c[6] = 0.8f; c[7] = 0.5f; c[8] = 3600.0f; c[9] = 0.0f;
            c[10] = 0.0f; c[11] = 1.0f;
        }
        bm_battery_aging_params ap = bm_battery_aging_params_default(B, 20u);
        CHECK(bm_cpu_battery_aging_f32(cfg, st_cpu, NULL, &ap, NULL) == BM_OK);
        id<MTLBuffer> b_cfg = make_shared_buf(dev, cfg, B * 12u * 4u);
        id<MTLBuffer> b_st = make_shared_buf(dev, NULL, B * 8u * 4u);
        CHECK(bm_gpu_battery_aging_f32(ctx_gpu, wrap_buf(b_cfg, 0), wrap_buf(b_st, 0), null_buf(), &ap, NULL) == BM_OK);
        CHECK(rel_l2_f32((const float *)b_st.contents, st_cpu, B * 8u) < 1.0e-5);
        CHECK(bm_gpu_battery_aging_f32(ctx_het, wrap_buf(b_cfg, 0), wrap_buf(b_st, 0), null_buf(), &ap, NULL) == BM_OK);
        CHECK(rel_l2_f32((const float *)b_st.contents, st_cpu, B * 8u) < 1.0e-5);

        // Derived-param overflow -> BM_ERR_RANGE on GPU & CPU
        ((float *)b_cfg.contents)[4] = 1.0e-36f;
        ap.k_pl_ref = 0.0f;
        CHECK(bm_gpu_battery_aging_f32(ctx_gpu, wrap_buf(b_cfg, 0), wrap_buf(b_st, 0), null_buf(), &ap, NULL) == BM_ERR_RANGE);
        CHECK(bm_gpu_battery_aging_f32(ctx_cpu, wrap_buf(b_cfg, 0), wrap_buf(b_st, 0), null_buf(), &ap, NULL) == BM_ERR_RANGE);
        free(cfg); free(st_cpu);
    }

    // 2. EKF overflow parity (CPU vs GPU vs HETERO) & large-ik r0 adaptation
    {
        const uint32_t B = 64u, Nt = 4u;
        float *st_init = (float *)malloc(B * 3u * 4u);
        float *cov_init = (float *)malloc(B * 6u * 4u);
        float *cfg = (float *)malloc(B * 12u * 4u);
        float *im = (float *)malloc(B * Nt * 4u);
        float *vm = (float *)malloc(B * Nt * 4u);
        for (uint32_t b = 0u; b < B; b++) {
            st_init[b * 3 + 0] = 0.5f; st_init[b * 3 + 1] = 0.0f; st_init[b * 3 + 2] = 0.0f;
            cov_init[b * 6 + 0] = 1e-3f; cov_init[b * 6 + 1] = 0.0f; cov_init[b * 6 + 2] = 0.0f;
            cov_init[b * 6 + 3] = 1e-3f; cov_init[b * 6 + 4] = 0.0f; cov_init[b * 6 + 5] = 1e-3f;
            float *c = cfg + b * 12u;
            c[0] = 1.0f; c[1] = 0.02f; c[2] = 0.01f; c[3] = 100.0f;
            c[4] = 0.01f; c[5] = 500.0f; c[6] = 1e-6f; c[7] = 1e-6f; c[8] = 1e-6f;
            c[9] = 1e-3f; c[10] = 1.0f; c[11] = 1.0f;
            for (uint32_t t = 0u; t < Nt; t++) {
                im[b * Nt + t] = (b == 37u && t == 1u) ? 1.0e38f : 1.0f;
                vm[b * Nt + t] = 3.7f;
            }
        }
        id<MTLBuffer> bx = make_shared_buf(dev, st_init, B * 3u * 4u);
        id<MTLBuffer> bp = make_shared_buf(dev, cov_init, B * 6u * 4u);
        id<MTLBuffer> bc = make_shared_buf(dev, cfg, B * 12u * 4u);
        id<MTLBuffer> bi = make_shared_buf(dev, im, B * Nt * 4u);
        id<MTLBuffer> bv = make_shared_buf(dev, vm, B * Nt * 4u);
        id<MTLBuffer> bso = make_shared_buf(dev, NULL, B * Nt * 4u);
        id<MTLBuffer> bst = make_shared_buf(dev, NULL, B * 12u * 4u);
        bm_battery_bms_ekf_params ep = bm_battery_bms_ekf_params_default(B, Nt, 100.0f);
        ep.r0_adapt_rate = 1.0e-3f;
        CHECK(bm_gpu_battery_bms_ekf_f32(ctx_gpu, wrap_buf(bx, 0), wrap_buf(bp, 0), wrap_buf(bc, 0),
                                         wrap_buf(bi, 0), wrap_buf(bv, 0), null_buf(), wrap_buf(bso, 0),
                                         null_buf(), null_buf(), wrap_buf(bst, 0), &ep, NULL) == BM_ERR_NONFINITE);
        CHECK(bm_gpu_battery_bms_ekf_f32(ctx_cpu, wrap_buf(bx, 0), wrap_buf(bp, 0), wrap_buf(bc, 0),
                                         wrap_buf(bi, 0), wrap_buf(bv, 0), null_buf(), wrap_buf(bso, 0),
                                         null_buf(), null_buf(), wrap_buf(bst, 0), &ep, NULL) == BM_ERR_NONFINITE);
        CHECK(bm_gpu_battery_bms_ekf_f32(ctx_het, wrap_buf(bx, 0), wrap_buf(bp, 0), wrap_buf(bc, 0),
                                         wrap_buf(bi, 0), wrap_buf(bv, 0), null_buf(), wrap_buf(bso, 0),
                                         null_buf(), null_buf(), wrap_buf(bst, 0), &ep, NULL) == BM_ERR_NONFINITE);
        free(st_init); free(cov_init); free(cfg); free(im); free(vm);
    }

    // 3. EIS duplicate-frequency KK parity on GPU
    {
        float cfg[8] = {0.02f, 0.03f, 0.1f, 0.9f, 0.02f, 5.0f, 0.01f, 1e-6f};
        float freqs[6] = {0.1f, 1.0f, 10.0f, 10.0f, 100.0f, 1000.0f};
        id<MTLBuffer> bc = make_shared_buf(dev, cfg, sizeof cfg);
        id<MTLBuffer> bf = make_shared_buf(dev, freqs, sizeof freqs);
        id<MTLBuffer> bzr = make_shared_buf(dev, NULL, 6u * 4u);
        id<MTLBuffer> bzi = make_shared_buf(dev, NULL, 6u * 4u);
        id<MTLBuffer> bft = make_shared_buf(dev, NULL, 8u * 4u);
        bm_battery_eis_params ep = bm_battery_eis_params_default(1u, 6u, BM_BATTERY_EIS_RANDLES);
        ep.flags = BM_BATTERY_EIS_FLAG_KRAMERS_KRONIG;
        CHECK(bm_gpu_battery_eis_f32(ctx_gpu, wrap_buf(bc, 0), wrap_buf(bf, 0), wrap_buf(bzr, 0),
                                     wrap_buf(bzi, 0), wrap_buf(bft, 0), &ep, NULL) == BM_OK);
        const float *fo = (const float *)bft.contents;
        for (int i = 0; i < 8; i++) CHECK(isfinite(fo[i]));
    }

    // 4. Thermal3D cp = 1e38f (no 1/inv_cp double-inversion FTZ on G16)
    {
        bm_battery_thermal3d_params tp = bm_battery_thermal3d_params_default(4u, 4u, 4u, 2u, 1.0f);
        tp.rho = 1.0f; tp.cp = 1.0e38f;
        float t_in[64], c_in[256];
        for (int i = 0; i < 64; i++) t_in[i] = 300.0f;
        for (int i = 0; i < 256; i++) c_in[i] = 0.5f;
        id<MTLBuffer> bt0 = make_shared_buf(dev, t_in, sizeof t_in);
        id<MTLBuffer> bc0 = make_shared_buf(dev, c_in, sizeof c_in);
        id<MTLBuffer> bto = make_shared_buf(dev, NULL, sizeof t_in);
        id<MTLBuffer> bco = make_shared_buf(dev, NULL, sizeof c_in);
        id<MTLBuffer> bqo = make_shared_buf(dev, NULL, sizeof t_in);
        id<MTLBuffer> bps = make_shared_buf(dev, NULL, 8u * 4u);
        CHECK(bm_gpu_battery_thermal3d_f32(ctx_gpu, wrap_buf(bt0, 0), wrap_buf(bc0, 0), null_buf(),
                                           wrap_buf(bto, 0), wrap_buf(bco, 0), wrap_buf(bqo, 0),
                                           wrap_buf(bps, 0), &tp, NULL) == BM_OK);
        const float *to = (const float *)bto.contents;
        const float *qo = (const float *)bqo.contents;
        const float *ps = (const float *)bps.contents;
        for (int i = 0; i < 64; i++) { CHECK(isfinite(to[i])); CHECK(isfinite(qo[i])); }
        CHECK(isfinite(ps[0]) && isfinite(ps[1]) && isfinite(ps[2]));
    }
}

// AUTO must take the CPU arm for work below each pillar's measured crossover and stay
// off it above, and the bytes must be the chosen engine's bytes. Asserts the route through
// info.gpu_items / info.cpu_items / info.gpu_ns (0.0 when no command buffer ran), never a
// time.
static void test_hw_auto_routes(id<MTLDevice> dev, bm_gpu_battery *ctx_auto,
                                bm_gpu_battery *ctx_gpu, bm_gpu_battery *ctx_cpu)
{
    printf("[battery_hw] AUTO CPU/GPU arm routing on all 6 pillars...\n");
    bm_battery_info ai, ri;
    bm_status st;

    // 1. SPMe: batch 256 is the CPU cut itself, 300 is the first row above it.
    for (int arm = 0; arm < 2; arm++) {
        const uint32_t B = arm == 0 ? 256u : 300u, Nt = 20u;
        bm_battery_spme_params sp = bm_battery_spme_params_default(B, Nt, 1.0f);
        float *cfg = (float *)malloc(B * 16u * 4u);
        float *iapp = (float *)malloc((size_t)B * Nt * 4u);
        float *rv = (float *)malloc((size_t)B * Nt * 4u);
        float *av = (float *)malloc((size_t)B * Nt * 4u);
        float *ev = (float *)malloc((size_t)B * Nt * 4u);
        for (uint32_t b = 0u; b < B; b++) fill_spme_cell(cfg + b * 16u, 0.6f, 298.15f);
        for (size_t i = 0u; i < (size_t)B * Nt; i++) iapp[i] = 10.0f;
        memset(&ri, 0, sizeof ri);
        memset(&ai, 0, sizeof ai);
        CHECK(bm_cpu_battery_spme_f32(cfg, iapp, rv, NULL, NULL, NULL, NULL, &sp, &ri) ==
                  BM_OK);
        id<MTLBuffer> bc = make_shared_buf(dev, cfg, B * 16u * 4u);
        id<MTLBuffer> bi = make_shared_buf(dev, iapp, (size_t)B * Nt * 4u);
        id<MTLBuffer> bv = make_shared_buf(dev, NULL, (size_t)B * Nt * 4u);
        id<MTLBuffer> bs = make_shared_buf(dev, NULL, B * 8u * 4u);
        st = bm_gpu_battery_spme_f32(ctx_auto, wrap_buf(bc, 0), wrap_buf(bi, 0),
                                     wrap_buf(bv, 0), null_buf(), null_buf(), null_buf(),
                                     wrap_buf(bs, 0), &sp, &ai);
        CHECK(st == BM_OK);
        memcpy(av, bv.contents, (size_t)B * Nt * 4u);
        if (arm == 0) {
            CHECK(ai.gpu_items == 0u && ai.cpu_items == B);
            CHECK(ai.gpu_ns == 0.0);
            CHECK(memcmp(av, rv, (size_t)B * Nt * 4u) == 0);
        } else {
            // Above the cut this pillar keeps its old route, which for batch >= 128 is
            // the HETERO split, so the assertion is that some work reached the GPU and
            // not that the bytes match a pure-GPU run (a split result can differ from
            // either engine in the last bit).
            CHECK(ai.gpu_items > 0u);
            CHECK(ai.gpu_ns > 0.0);
        }
        free(cfg); free(iapp); free(rv); free(av); free(ev);
    }

    // 2. DFN: batch 8 is the CPU cut itself, 16 is the first row above it.
    for (int arm = 0; arm < 2; arm++) {
        const uint32_t B = arm == 0 ? 8u : 16u, Nt = 4u;
        bm_battery_dfn_params dp = bm_battery_dfn_params_default(B, Nt, 1.0f);
        const uint32_t Nx = 26u;
        float *cfg = (float *)malloc(B * 16u * 4u);
        float *iapp = (float *)malloc((size_t)B * Nt * 4u);
        float *rv = (float *)malloc((size_t)B * Nt * 4u);
        float *av = (float *)malloc((size_t)B * Nt * 4u);
        for (uint32_t b = 0u; b < B; b++) fill_spme_cell(cfg + b * 16u, 0.7f, 298.15f);
        for (size_t i = 0u; i < (size_t)B * Nt; i++) iapp[i] = 8.0f;
        memset(&ri, 0, sizeof ri);
        memset(&ai, 0, sizeof ai);
        CHECK(bm_cpu_battery_dfn_f32(cfg, iapp, rv, NULL, NULL, NULL, NULL, NULL, NULL,
                                     &dp, &ri) == BM_OK);
        id<MTLBuffer> bc = make_shared_buf(dev, cfg, B * 16u * 4u);
        id<MTLBuffer> bi = make_shared_buf(dev, iapp, (size_t)B * Nt * 4u);
        id<MTLBuffer> bv = make_shared_buf(dev, NULL, (size_t)B * Nt * 4u);
        CHECK(bm_gpu_battery_dfn_f32(ctx_auto, wrap_buf(bc, 0), wrap_buf(bi, 0),
                                     wrap_buf(bv, 0), null_buf(), null_buf(), null_buf(),
                                     null_buf(), null_buf(), null_buf(), &dp,
                                     &ai) == BM_OK);
        memcpy(av, bv.contents, (size_t)B * Nt * 4u);
        if (arm == 0) {
            CHECK(ai.gpu_items == 0u && ai.cpu_items == B);
            CHECK(ai.gpu_ns == 0.0);
            CHECK(memcmp(av, rv, (size_t)B * Nt * 4u) == 0);
        } else {
            CHECK(ai.gpu_items > 0u);
        }
        (void)Nx;
        free(cfg); free(iapp); free(rv); free(av);
    }

    // 3. EIS: the cut is batch*n_freqs <= 3200, so 32 x 100 frequencies stays on the CPU
    // arm and 64 x 100 does not.
    for (int arm = 0; arm < 2; arm++) {
        const uint32_t B = arm == 0 ? 32u : 64u, Nf = 100u;
        bm_battery_eis_params ep =
            bm_battery_eis_params_default(B, Nf, BM_BATTERY_EIS_RANDLES);
        float *cfg = (float *)malloc(B * BM_BATTERY_EIS_CFG_STRIDE * 4u);
        float *fr = (float *)malloc(Nf * 4u);
        float *rz = (float *)malloc((size_t)B * Nf * 4u);
        float *az = (float *)malloc((size_t)B * Nf * 4u);
        float *ei = (float *)malloc((size_t)B * Nf * 4u);
        for (uint32_t b = 0u; b < B; b++) {
            float *c = cfg + (size_t)b * BM_BATTERY_EIS_CFG_STRIDE;
            c[0] = 0.02f; c[1] = 0.04f; c[2] = 0.08f; c[3] = 0.85f;
            c[4] = 0.03f; c[5] = 15.0f; c[6] = 0.015f; c[7] = 1.0e-7f;
        }
        for (uint32_t i = 0u; i < Nf; i++) fr[i] = 0.1f * (float)(i + 1u);
        memset(&ri, 0, sizeof ri);
        memset(&ai, 0, sizeof ai);
        CHECK(bm_cpu_battery_eis_f32(cfg, fr, rz, ei, NULL, &ep, &ri) == BM_OK);
        id<MTLBuffer> bc = make_shared_buf(dev, cfg, B * BM_BATTERY_EIS_CFG_STRIDE * 4u);
        id<MTLBuffer> bf = make_shared_buf(dev, fr, Nf * 4u);
        id<MTLBuffer> bz = make_shared_buf(dev, NULL, (size_t)B * Nf * 4u);
        id<MTLBuffer> bm = make_shared_buf(dev, NULL, (size_t)B * Nf * 4u);
        CHECK(bm_gpu_battery_eis_f32(ctx_auto, wrap_buf(bc, 0), wrap_buf(bf, 0),
                                     wrap_buf(bz, 0), wrap_buf(bm, 0), null_buf(), &ep,
                                     &ai) == BM_OK);
        memcpy(az, bz.contents, (size_t)B * Nf * 4u);
        if (arm == 0) {
            CHECK(ai.gpu_items == 0u && ai.cpu_items == B);
            CHECK(ai.gpu_ns == 0.0);
            CHECK(memcmp(az, rz, (size_t)B * Nf * 4u) == 0);
        } else {
            CHECK(ai.gpu_items > 0u);
        }
        free(cfg); free(fr); free(rz); free(az); free(ei);
    }

    // 4. Aging: batch 512 is the CPU cut itself, 1024 is the first row above it.
    for (int arm = 0; arm < 2; arm++) {
        const uint32_t B = arm == 0 ? 512u : 1024u, Nc = 50u;
        bm_battery_aging_params ap = bm_battery_aging_params_default(B, Nc);
        float *cfg = (float *)malloc(B * BM_BATTERY_AGING_CFG_STRIDE * 4u);
        float *rs = (float *)malloc(B * BM_BATTERY_AGING_STATE_STRIDE * 4u);
        float *as = (float *)malloc(B * BM_BATTERY_AGING_STATE_STRIDE * 4u);
        for (uint32_t b = 0u; b < B; b++) {
            float *c = cfg + (size_t)b * BM_BATTERY_AGING_CFG_STRIDE;
            c[0] = 5.0e-9f; c[1] = 5.0f; c[2] = 0.020f; c[3] = 298.15f;
            c[4] = 1.0f; c[5] = 1.0f; c[6] = 0.8f; c[7] = 0.55f; c[8] = 3600.0f;
            c[9] = 0.0f; c[10] = 0.0f; c[11] = 1.0f;
        }
        memset(&ri, 0, sizeof ri);
        memset(&ai, 0, sizeof ai);
        CHECK(bm_cpu_battery_aging_f32(cfg, rs, NULL, &ap, &ri) == BM_OK);
        id<MTLBuffer> bc = make_shared_buf(dev, cfg, B * BM_BATTERY_AGING_CFG_STRIDE * 4u);
        id<MTLBuffer> bs = make_shared_buf(dev, NULL,
                                           B * BM_BATTERY_AGING_STATE_STRIDE * 4u);
        CHECK(bm_gpu_battery_aging_f32(ctx_auto, wrap_buf(bc, 0), wrap_buf(bs, 0),
                                       null_buf(), &ap, &ai) == BM_OK);
        memcpy(as, bs.contents, B * BM_BATTERY_AGING_STATE_STRIDE * 4u);
        if (arm == 0) {
            CHECK(ai.gpu_items == 0u && ai.cpu_items == B);
            CHECK(ai.gpu_ns == 0.0);
            CHECK(memcmp(as, rs, B * BM_BATTERY_AGING_STATE_STRIDE * 4u) == 0);
        } else {
            CHECK(ai.gpu_items > 0u);
        }
        free(cfg); free(rs); free(as);
    }

    // 5. Thermal3D has no AUTO CPU arm: 8^3 (512 voxels, the smallest pack measured) and
    // 32^3 both run on the GPU arm, because the pooled CPU arm is 8.5-20.8x behind it once
    // the machine is saturated.
    for (int arm = 0; arm < 2; arm++) {
        const uint32_t side = arm == 0 ? 8u : 32u, Nt = 2u;
        const size_t n = (size_t)side * side * side;
        bm_battery_thermal3d_params tp =
            bm_battery_thermal3d_params_default(side, side, side, Nt, 0.25f);
        float *tin = (float *)malloc(n * 4u);
        float *cin = (float *)malloc(n * 16u);
        float *rt = (float *)malloc(n * 4u);
        float *at = (float *)malloc(n * 4u);
        float *co = (float *)malloc(n * 16u);
        float *qo = (float *)malloc(n * 4u);
        for (size_t i = 0u; i < n; i++) {
            tin[i] = 320.0f;
            for (int k = 0; k < 4; k++) cin[i * 4u + (size_t)k] = 0.9f;
        }
        memset(&ri, 0, sizeof ri);
        memset(&ai, 0, sizeof ai);
        CHECK(bm_cpu_battery_thermal3d_f32(tin, cin, NULL, rt, co, qo, NULL, &tp, &ri) ==
                  BM_OK);
        id<MTLBuffer> bt = make_shared_buf(dev, tin, n * 4u);
        id<MTLBuffer> bc = make_shared_buf(dev, cin, n * 16u);
        id<MTLBuffer> bo = make_shared_buf(dev, NULL, n * 4u);
        id<MTLBuffer> bco = make_shared_buf(dev, NULL, n * 16u);
        id<MTLBuffer> bq = make_shared_buf(dev, NULL, n * 4u);
        CHECK(bm_gpu_battery_thermal3d_f32(ctx_auto, wrap_buf(bt, 0), wrap_buf(bc, 0),
                                           null_buf(), wrap_buf(bo, 0), wrap_buf(bco, 0),
                                           wrap_buf(bq, 0), null_buf(), &tp, &ai) ==
                  BM_OK);
        memcpy(at, bo.contents, n * 4u);
        (void)rt;
        CHECK(ai.gpu_items == (uint32_t)n);
        CHECK(ai.gpu_ns > 0.0);
        float *gt = (float *)malloc(n * 4u);
        id<MTLBuffer> bt2 = make_shared_buf(dev, tin, n * 4u);
        id<MTLBuffer> bc2 = make_shared_buf(dev, cin, n * 16u);
        id<MTLBuffer> bo2 = make_shared_buf(dev, NULL, n * 4u);
        id<MTLBuffer> bco2 = make_shared_buf(dev, NULL, n * 16u);
        id<MTLBuffer> bq2 = make_shared_buf(dev, NULL, n * 4u);
        CHECK(bm_gpu_battery_thermal3d_f32(ctx_gpu, wrap_buf(bt2, 0), wrap_buf(bc2, 0),
                                           null_buf(), wrap_buf(bo2, 0), wrap_buf(bco2, 0),
                                           wrap_buf(bq2, 0), null_buf(), &tp, NULL) == BM_OK);
        memcpy(gt, bo2.contents, n * 4u);
        CHECK(memcmp(at, gt, n * 4u) == 0);
        free(gt);
        free(tin); free(cin); free(rt); free(at); free(co); free(qo);
    }

    // 6. BMS EKF: batch 64 is the CPU cut itself, 256 is the first row above it. This
    // pillar reports 0.0 in info.gpu_ns on its GPU arm as well, so the route is read
    // from gpu_items.
    for (int arm = 0; arm < 2; arm++) {
        const uint32_t B = arm == 0 ? 64u : 256u, Nt = 4u;
        bm_battery_bms_ekf_params kp = bm_battery_bms_ekf_params_default(B, Nt, 1.0f);
        float *x0 = (float *)malloc((size_t)B * 3u * 4u);
        float *p0 = (float *)malloc((size_t)B * 6u * 4u);
        float *cf = (float *)malloc((size_t)B * BM_BATTERY_EKF_CFG_STRIDE * 4u);
        float *im = (float *)malloc((size_t)B * Nt * 4u);
        float *vm = (float *)malloc((size_t)B * Nt * 4u);
        float *rs = (float *)malloc((size_t)B * Nt * 4u);
        float *as = (float *)malloc((size_t)B * Nt * 4u);
        float *stt = (float *)malloc((size_t)B * BM_BATTERY_EKF_STATE_STRIDE * 4u);
        for (uint32_t b = 0u; b < B; b++) {
            float *c = cf + (size_t)b * BM_BATTERY_EKF_CFG_STRIDE;
            x0[(size_t)b * 3u + 0u] = 0.8f;
            x0[(size_t)b * 3u + 1u] = 0.0f;
            x0[(size_t)b * 3u + 2u] = 0.0f;
            p0[(size_t)b * 6u + 0u] = 0.04f;
            p0[(size_t)b * 6u + 1u] = 0.0f;
            p0[(size_t)b * 6u + 2u] = 0.0f;
            p0[(size_t)b * 6u + 3u] = 1.0e-4f;
            p0[(size_t)b * 6u + 4u] = 0.0f;
            p0[(size_t)b * 6u + 5u] = 1.0e-4f;
            c[0] = 18000.0f; c[1] = 0.025f; c[2] = 0.015f; c[3] = 1000.0f;
            c[4] = 0.020f; c[5] = 5000.0f; c[6] = 1.0e-7f; c[7] = 1.0e-7f;
            c[8] = 1.0e-7f; c[9] = 1.0e-3f; c[10] = 0.998f; c[11] = 1.0f;
            for (uint32_t t = 0u; t < Nt; t++) {
                im[(size_t)b * Nt + t] = 12.0f;
                vm[(size_t)b * Nt + t] = 3.9f;
            }
        }
        memset(&ri, 0, sizeof ri);
        memset(&ai, 0, sizeof ai);
        CHECK(bm_cpu_battery_bms_ekf_f32(x0, p0, cf, im, vm, NULL, rs, NULL, NULL, stt,
                                         &kp, &ri) == BM_OK);
        id<MTLBuffer> bx = make_shared_buf(dev, x0, (size_t)B * 3u * 4u);
        id<MTLBuffer> bp = make_shared_buf(dev, p0, (size_t)B * 6u * 4u);
        id<MTLBuffer> bcf = make_shared_buf(dev, cf, (size_t)B * BM_BATTERY_EKF_CFG_STRIDE * 4u);
        id<MTLBuffer> bim = make_shared_buf(dev, im, (size_t)B * Nt * 4u);
        id<MTLBuffer> bvm = make_shared_buf(dev, vm, (size_t)B * Nt * 4u);
        id<MTLBuffer> bso = make_shared_buf(dev, NULL, (size_t)B * Nt * 4u);
        id<MTLBuffer> bst = make_shared_buf(dev, NULL,
                                            (size_t)B * BM_BATTERY_EKF_STATE_STRIDE * 4u);
        CHECK(bm_gpu_battery_bms_ekf_f32(ctx_auto, wrap_buf(bx, 0), wrap_buf(bp, 0),
                                         wrap_buf(bcf, 0), wrap_buf(bim, 0),
                                         wrap_buf(bvm, 0), null_buf(), wrap_buf(bso, 0),
                                         null_buf(), null_buf(), wrap_buf(bst, 0), &kp,
                                         &ai) == BM_OK);
        memcpy(as, bso.contents, (size_t)B * Nt * 4u);
        if (arm == 0) {
            CHECK(ai.gpu_items == 0u && ai.cpu_items == B);
            CHECK(memcmp(as, rs, (size_t)B * Nt * 4u) == 0);
        } else {
            CHECK(ai.gpu_items > 0u);
        }
        free(x0); free(p0); free(cf); free(im); free(vm); free(rs); free(as); free(stt);
    }
    (void)ctx_cpu;
}

static void run_hw_tests(void)
{
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        CHECK(dev != nil);
        id<MTLCommandQueue> q = [dev newCommandQueue];
        CHECK(q != nil);

        char msg[256] = {0};
        bm_gpu_battery *ctx_gpu = NULL, *ctx_het = NULL, *ctx_auto = NULL, *ctx_cpu = NULL;
        CHECK(bm_gpu_battery_create((__bridge void *)dev, (__bridge void *)q, BM_BATTERY_GPU, &ctx_gpu, msg, sizeof msg) == BM_OK);
        CHECK(bm_gpu_battery_create((__bridge void *)dev, (__bridge void *)q, BM_BATTERY_HETERO, &ctx_het, msg, sizeof msg) == BM_OK);
        CHECK(bm_gpu_battery_create((__bridge void *)dev, (__bridge void *)q, BM_BATTERY_AUTO, &ctx_auto, msg, sizeof msg) == BM_OK);
        CHECK(bm_gpu_battery_create((__bridge void *)dev, (__bridge void *)q, BM_BATTERY_CPU, &ctx_cpu, msg, sizeof msg) == BM_OK);

        test_hw_parity(dev, q, ctx_gpu, ctx_het, ctx_auto, ctx_cpu);
        test_hw_private_matrix(dev, q, ctx_gpu, ctx_het, ctx_auto, ctx_cpu);
        test_hw_encode_single_cb(dev, q, ctx_gpu);
        test_hw_hetero_splits_and_recal(dev, ctx_het);
        test_hw_audit_hardening(dev, ctx_gpu, ctx_het, ctx_cpu);
        test_hw_tsan_stress(dev, q, ctx_gpu, ctx_het);
        test_hw_auto_routes(dev, ctx_auto, ctx_gpu, ctx_cpu);

        bm_gpu_battery_free(ctx_gpu);
        bm_gpu_battery_free(ctx_het);
        bm_gpu_battery_free(ctx_auto);
        bm_gpu_battery_free(ctx_cpu);
    }
}

int main(int argc, char **argv)
{
    if (argc > 1 && strcmp(argv[1], "hw") == 0) {
        run_hw_tests();
        if (g_failures) {
            fprintf(stderr, "[battery_hw] FAILED (%d failures)\n", g_failures);
            return 1;
        }
        printf("[battery_hw] ALL PASS\n");
        return 0;
    }

    test_validation_and_ocv();
    test_pillar1_spme_physics();
    test_pillar2_dfn_physics();
    test_pillar3_eis_physics();
    test_pillar4_aging_physics();
    test_pillar5_thermal3d_physics();
    test_pillar6_bms_ekf_physics();
    test_cpu_audit_hardening();
    test_cpu_tsan_stress();
    if (g_failures) {
        fprintf(stderr, "[battery] FAILED (%d failures)\n", g_failures);
        return 1;
    }
    printf("[battery] ALL PASS\n");
    return 0;
}
