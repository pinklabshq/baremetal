// SPDX-License-Identifier: Apache-2.0
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <float.h>
#include <math.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <baremetal/combust.h>
#include <baremetal/status.h>

static _Atomic int g_failures = 0;
static _Atomic int g_checks = 0;

#define CHECK(cond)                                                            \
    do {                                                                       \
        atomic_fetch_add_explicit(&g_checks, 1, memory_order_relaxed);         \
        if (!(cond)) {                                                         \
            fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);    \
            atomic_fetch_add_explicit(&g_failures, 1, memory_order_relaxed);   \
        }                                                                      \
    } while (0)

static const double RU_D = 8.31446261815324;
static const double PREF_D = 101325.0;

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

static double max_abs_diff_f32(const float *a, const float *b, size_t n)
{
    double mx = 0.0;
    for (size_t i = 0u; i < n; i++) {
        if (!isfinite(a[i]) || !isfinite(b[i])) return INFINITY;
        double d = fabs((double)a[i] - (double)b[i]);
        if (d > mx) mx = d;
    }
    return mx;
}

// Helper: populate a clean constant-cp NASA-7 species entry with exact
// formation enthalpy h_form_jmol at T_ref = 298.15 K and standard entropy s0.
static void make_nasa7_const_cp(float *dst16, float W_kg_mol, float cp_over_R,
                                float h_form_jmol, float s_298_over_R,
                                float a1_slope)
{
    const double Tref = 298.15;
    double a0 = (double)cp_over_R;
    double a1 = (double)a1_slope;
    // H(Tref)/R = a0*Tref + 0.5*a1*Tref^2 + a5 = h_form_jmol / R
    double a5 = (double)h_form_jmol / RU_D - a0 * Tref - 0.5 * a1 * Tref * Tref;
    // S(Tref)/R = a0*ln(Tref) + a1*Tref + a6 = s_298_over_R
    double a6 = (double)s_298_over_R - a0 * log(Tref) - a1 * Tref;
    dst16[0] = 1000.0f;
    dst16[1] = W_kg_mol;
    // Low-T [2..8] and High-T [9..15] identical smooth polynomial
    float coef[7] = {(float)a0, (float)a1, 0.0f, 0.0f, 0.0f, (float)a5, (float)a6};
    for (int i = 0; i < 7; i++) {
        dst16[2 + i] = coef[i];
        dst16[9 + i] = coef[i];
    }
}

// Build a 6-species (H2, O2, H2O, CO, CO2, N2) realistic mechanism with
// 4 reactions covering elementary, third-body, Lindemann, and Troe falloff.
static void build_test_mech6(float *nasa7, float *rxn_cfg, float *nu_fwd,
                             float *nu_rev, float *tb_eff, float *elem_mat)
{
    memset(nasa7, 0, 6u * 16u * sizeof(float));
    memset(rxn_cfg, 0, 4u * 16u * sizeof(float));
    memset(nu_fwd, 0, 4u * 6u * sizeof(float));
    memset(nu_rev, 0, 4u * 6u * sizeof(float));
    memset(tb_eff, 0, 4u * 6u * sizeof(float));
    if (elem_mat != NULL) memset(elem_mat, 0, 4u * 6u * sizeof(float));

    // Species: 0=H2, 1=O2, 2=H2O, 3=CO, 4=CO2, 5=N2 (exact atomic-weight stoichiometry!)
    make_nasa7_const_cp(nasa7 + 0u * 16u, 0.002016f, 3.5f, 0.0f, 15.72f, 2.0e-4f);
    make_nasa7_const_cp(nasa7 + 1u * 16u, 0.032000f, 3.6f, 0.0f, 24.67f, 4.0e-4f);
    make_nasa7_const_cp(nasa7 + 2u * 16u, 0.018016f, 4.1f, -241826.0f, 22.71f, 8.0e-4f);
    make_nasa7_const_cp(nasa7 + 3u * 16u, 0.028011f, 3.5f, -110530.0f, 23.78f, 3.0e-4f);
    make_nasa7_const_cp(nasa7 + 4u * 16u, 0.044011f, 4.8f, -393510.0f, 25.72f, 9.0e-4f);
    make_nasa7_const_cp(nasa7 + 5u * 16u, 0.028014f, 3.5f, 0.0f, 23.05f, 3.0e-4f);

    // Elements (4x6): 0=H, 1=O, 2=C, 3=N
    if (elem_mat != NULL) {
        elem_mat[0 * 6 + 0] = 2.0f; elem_mat[0 * 6 + 2] = 2.0f; // H
        elem_mat[1 * 6 + 1] = 2.0f; elem_mat[1 * 6 + 2] = 1.0f;
        elem_mat[1 * 6 + 3] = 1.0f; elem_mat[1 * 6 + 4] = 2.0f; // O
        elem_mat[2 * 6 + 3] = 1.0f; elem_mat[2 * 6 + 4] = 1.0f; // C
        elem_mat[3 * 6 + 5] = 2.0f;                             // N
    }

    // R0 (elementary, rev): CO + H2O <=> CO2 + H2 (WGS, dnu = 0)
    rxn_cfg[0 * 16 + 0] = 2.5e5f; rxn_cfg[0 * 16 + 1] = 0.0f; rxn_cfg[0 * 16 + 2] = 8.0e4f;
    rxn_cfg[0 * 16 + 10] = (float)BM_COMBUST_RXN_ELEMENTARY; rxn_cfg[0 * 16 + 11] = 1.0f;
    nu_fwd[0 * 6 + 3] = 1.0f; nu_fwd[0 * 6 + 2] = 1.0f;
    nu_rev[0 * 6 + 4] = 1.0f; nu_rev[0 * 6 + 0] = 1.0f;

    // R1 (three-body +M, rev): 2 H2 + O2 <=> 2 H2O (dnu = -1)
    rxn_cfg[1 * 16 + 0] = 1.0e4f; rxn_cfg[1 * 16 + 1] = 0.2f; rxn_cfg[1 * 16 + 2] = 9.0e4f;
    rxn_cfg[1 * 16 + 10] = (float)BM_COMBUST_RXN_THIRDBODY; rxn_cfg[1 * 16 + 11] = 1.0f;
    nu_fwd[1 * 6 + 0] = 2.0f; nu_fwd[1 * 6 + 1] = 1.0f;
    nu_rev[1 * 6 + 2] = 2.0f;

    // R2 (Lindemann falloff, rev): 2 CO + O2 <=> 2 CO2 (dnu = -1)
    rxn_cfg[2 * 16 + 0] = 5.0e4f; rxn_cfg[2 * 16 + 1] = 0.0f; rxn_cfg[2 * 16 + 2] = 1.0e5f;
    rxn_cfg[2 * 16 + 3] = 2.0e3f; rxn_cfg[2 * 16 + 4] = -0.3f; rxn_cfg[2 * 16 + 5] = 8.5e4f;
    rxn_cfg[2 * 16 + 10] = (float)BM_COMBUST_RXN_LINDEMANN; rxn_cfg[2 * 16 + 11] = 1.0f;
    nu_fwd[2 * 6 + 3] = 2.0f; nu_fwd[2 * 6 + 1] = 1.0f;
    nu_rev[2 * 6 + 4] = 2.0f;

    // R3 (Troe falloff, rev): CO + H2O <=> CO2 + H2 (Troe channel)
    rxn_cfg[3 * 16 + 0] = 8.0e4f; rxn_cfg[3 * 16 + 1] = 0.1f; rxn_cfg[3 * 16 + 2] = 7.5e4f;
    rxn_cfg[3 * 16 + 3] = 4.0e3f; rxn_cfg[3 * 16 + 4] = -0.2f; rxn_cfg[3 * 16 + 5] = 6.5e4f;
    rxn_cfg[3 * 16 + 6] = 0.55f; rxn_cfg[3 * 16 + 7] = 250.0f;
    rxn_cfg[3 * 16 + 8] = 1800.0f; rxn_cfg[3 * 16 + 9] = 4500.0f;
    rxn_cfg[3 * 16 + 10] = (float)BM_COMBUST_RXN_TROE; rxn_cfg[3 * 16 + 11] = 1.0f;
    nu_fwd[3 * 6 + 3] = 1.0f; nu_fwd[3 * 6 + 2] = 1.0f;
    nu_rev[3 * 6 + 4] = 1.0f; nu_rev[3 * 6 + 0] = 1.0f;

    for (int r = 0; r < 4; r++) {
        for (int k = 0; k < 6; k++) tb_eff[r * 6 + k] = (k == 2) ? 6.0f : ((k == 0) ? 2.5f : 1.0f);
    }
}

// Pure-double reference for Pillar 1 kinetics (one cell)
static void ref_kinetics_f64_yd(double T, double P, const double *yk_d,
                                const float *nasa7, const float *rxn_cfg,
                                const float *nu_fwd, const float *nu_rev,
                                const float *tb_eff, uint32_t ns, uint32_t nr,
                                double *omega_d, double *qdot_d)
{
    double lnT = log(T), rt = RU_D * T;
    double inv_w = 0.0;
    double h_k[64], g_rt[64], conc[64];
    for (uint32_t k = 0u; k < ns; k++) {
        const float *nk = nasa7 + k * 16u;
        const float *a = (T < (double)nk[0]) ? (nk + 2) : (nk + 9);
        double T2 = T * T, T3 = T2 * T, T4 = T2 * T2;
        double hrt = (double)a[0] + 0.5 * a[1] * T + (1.0 / 3.0) * a[2] * T2 +
                     0.25 * a[3] * T3 + 0.2 * a[4] * T4 + (double)a[5] / T;
        double sr = (double)a[0] * lnT + (double)a[1] * T + 0.5 * a[2] * T2 +
                    (1.0 / 3.0) * a[3] * T3 + 0.25 * a[4] * T4 + (double)a[6];
        h_k[k] = hrt * rt;
        g_rt[k] = hrt - sr;
        inv_w += yk_d[k] / (double)nk[1];
        omega_d[k] = 0.0;
    }
    double w_mean = 1.0 / inv_w;
    double c_tot = P / rt, rho = c_tot * w_mean;
    for (uint32_t k = 0u; k < ns; k++) {
        conc[k] = (rho * yk_d[k]) / (double)nasa7[k * 16u + 1u];
    }
    double ln_c_std = log(PREF_D) - log(rt);
    for (uint32_t r = 0u; r < nr; r++) {
        const float *rc = rxn_cfg + r * 16u;
        const float *nf = nu_fwd + r * ns;
        const float *nrv = nu_rev + r * ns;
        const float *tb = tb_eff ? (tb_eff + r * ns) : NULL;
        int rtype = (int)rc[10], rev = (int)rc[11];
        double mc = c_tot;
        if (rtype != 0 && tb != NULL) {
            mc = 0.0;
            for (uint32_t k = 0u; k < ns; k++) mc += (double)tb[k] * conc[k];
        }
        double kinf = (double)rc[0] * exp((double)rc[1] * lnT - ((double)rc[2] / RU_D) / T);
        double kf = kinf;
        if (rtype == 1) kf = kinf * mc;
        else if (rtype == 2 || rtype == 3) {
            double k0 = (double)rc[3] * exp((double)rc[4] * lnT - ((double)rc[5] / RU_D) / T);
            double pr = (k0 * mc) / kinf;
            double F = 1.0;
            if (rtype == 3 && pr > 0.0) {
                double fc = (1.0 - (double)rc[6]) * exp(-T / (double)rc[7]) +
                            (double)rc[6] * exp(-T / (double)rc[8]) +
                            (rc[9] > 0.0f ? exp(-(double)rc[9] / T) : 0.0);
                if (fc < 1.0e-30) fc = 1.0e-30;
                double lfc = log10(fc);
                double cc = -0.4 - 0.67 * lfc, nn = 0.75 - 1.27 * lfc;
                double x = log10(pr) + cc;
                double u = x / (nn - 0.14 * x);
                F = pow(10.0, lfc / (1.0 + u * u));
            }
            kf = kinf * (pr / (1.0 + pr)) * F;
        }
        double pf = 1.0, pr = 1.0, dg = 0.0, dnu_s = 0.0;
        for (uint32_t k = 0u; k < ns; k++) {
            if (nf[k] > 0.0f) pf *= pow(conc[k], (double)nf[k]);
            if (rev && nrv[k] > 0.0f) pr *= pow(conc[k], (double)nrv[k]);
            double dn = (double)nrv[k] - (double)nf[k];
            dg += dn * g_rt[k];
            dnu_s += dn;
        }
        double qnet = kf * pf;
        if (rev) {
            double lnkc = -dg + dnu_s * ln_c_std;
            qnet -= (kf * exp(-lnkc)) * pr;
        }
        for (uint32_t k = 0u; k < ns; k++) omega_d[k] += ((double)nrv[k] - (double)nf[k]) * qnet;
    }
    double qd = 0.0;
    for (uint32_t k = 0u; k < ns; k++) qd -= h_k[k] * omega_d[k];
    if (qdot_d) *qdot_d = qd;
}

static void ref_kinetics_f64(double T, double P, const float *yk_f,
                             const float *nasa7, const float *rxn_cfg,
                             const float *nu_fwd, const float *nu_rev,
                             const float *tb_eff, uint32_t ns, uint32_t nr,
                             double *omega_d, double *qdot_d)
{
    double yd[64];
    for (uint32_t k = 0u; k < ns; k++) yd[k] = (double)yk_f[k];
    ref_kinetics_f64_yd(T, P, yd, nasa7, rxn_cfg, nu_fwd, nu_rev, tb_eff, ns, nr, omega_d, qdot_d);
}

// ---------------------------------------------------------------------------
// CPU Test 1: Strict Validation Matrix (ARG -> NONFINITE -> RANGE + FLT_MIN)
// ---------------------------------------------------------------------------

static void test_cpu_validation(void)
{
    printf("  [cpu] strict ARG -> NONFINITE -> RANGE, FLT_MIN subnormal & overlap validation...\n");
    // 1. Kinetics
    {
        bm_combust_kinetics_params pm = bm_combust_kinetics_params_default(4u, 6u, 4u);
        CHECK(bm_combust_kinetics_params_check(&pm) == BM_OK);
        CHECK(bm_combust_kinetics_params_check(NULL) == BM_ERR_ARG);
        bm_combust_kinetics_params bad = pm;
        bad.n_species = 0u; CHECK(bm_combust_kinetics_params_check(&bad) == BM_ERR_ARG);
        bad = pm; bad.flags = 1u; CHECK(bm_combust_kinetics_params_check(&bad) == BM_ERR_ARG);
        bad = pm; bad.p_ref = NAN; CHECK(bm_combust_kinetics_params_check(&bad) == BM_ERR_NONFINITE);
        bad = pm; bad.p_ref = -1.0f; CHECK(bm_combust_kinetics_params_check(&bad) == BM_ERR_RANGE);
        bad = pm; bad.p_ref = 4.0e-39f; CHECK(bm_combust_kinetics_params_check(&bad) == BM_ERR_RANGE);

        float n7[6 * 16], rc[4 * 16], nf[24], nrv[24], tb[24];
        build_test_mech6(n7, rc, nf, nrv, tb, NULL);
        float tv[4] = {1200, 1400, 1600, 1800}, pv[4] = {1e5f, 1e5f, 1e5f, 1e5f};
        float yv[24], om[24];
        for (int i = 0; i < 24; i++) yv[i] = 1.0f / 6.0f;
        // Overlap check
        CHECK(bm_cpu_combust_kinetics_f32(tv, pv, yv, n7, rc, nf, nrv, tb, yv, NULL, NULL, NULL, &pm, NULL) == BM_ERR_ARG);
        // Subnormal T -> RANGE
        tv[1] = 4.0e-39f;
        CHECK(bm_cpu_combust_kinetics_f32(tv, pv, yv, n7, rc, nf, nrv, tb, om, NULL, NULL, NULL, &pm, NULL) == BM_ERR_RANGE);
        // NONFINITE > RANGE (cell 1 is subnormal RANGE, cell 3 is NaN)
        tv[3] = NAN;
        CHECK(bm_cpu_combust_kinetics_f32(tv, pv, yv, n7, rc, nf, nrv, tb, om, NULL, NULL, NULL, &pm, NULL) == BM_ERR_NONFINITE);
        // Table RANGE + cell NONFINITE -> NONFINITE wins!
        tv[1] = 1200.0f;
        n7[0] = -10.0f; // RANGE in table
        CHECK(bm_cpu_combust_kinetics_f32(tv, pv, yv, n7, rc, nf, nrv, tb, om, NULL, NULL, NULL, &pm, NULL) == BM_ERR_NONFINITE);
        tv[3] = 1800.0f;
        CHECK(bm_cpu_combust_kinetics_f32(tv, pv, yv, n7, rc, nf, nrv, tb, om, NULL, NULL, NULL, &pm, NULL) == BM_ERR_RANGE);
    }
    // 2. Ignite
    {
        bm_combust_ignite_params pm = bm_combust_ignite_params_default(4u, 6u, 4u, 8u, 1e-6f);
        CHECK(bm_combust_ignite_params_check(&pm) == BM_OK);
        bm_combust_ignite_params bad = pm;
        bad.reactor_mode = 9u; CHECK(bm_combust_ignite_params_check(&bad) == BM_ERR_ARG);
        bad = pm; bad.dt = -1.0f; bad.rtol = NAN; CHECK(bm_combust_ignite_params_check(&bad) == BM_ERR_NONFINITE);
        bad = pm; bad.dt = 4.0e-39f; CHECK(bm_combust_ignite_params_check(&bad) == BM_ERR_RANGE);
        bad = pm; bad.dt = 1.0e37f; bad.n_steps = 1000u; CHECK(bm_combust_ignite_params_check(&bad) == BM_ERR_RANGE);
    }
    // 3. Equil
    {
        bm_combust_equil_params pm = bm_combust_equil_params_default(4u, 6u, 4u);
        CHECK(bm_combust_equil_params_check(&pm) == BM_OK);
        bm_combust_equil_params bad = pm;
        bad.n_elems = 7u; CHECK(bm_combust_equil_params_check(&bad) == BM_ERR_ARG);
        bad = pm; bad.t_min = 5000.0f; bad.t_max = 1000.0f; CHECK(bm_combust_equil_params_check(&bad) == BM_ERR_RANGE);
        bad.tol = INFINITY; CHECK(bm_combust_equil_params_check(&bad) == BM_ERR_NONFINITE);
    }
    // 4. Flame1D
    {
        bm_combust_flame1d_params pm = bm_combust_flame1d_params_default(4u, 32u, 4u, 0.0f, 1e-4f);
        CHECK(bm_combust_flame1d_params_check(&pm) == BM_OK);
        bm_combust_flame1d_params bad = pm;
        bad.flame_mode = BM_COMBUST_FLAME1D_PREMIXED; bad.dx = 0.0f;
        CHECK(bm_combust_flame1d_params_check(&bad) == BM_ERR_RANGE);
        bad.dx = 1e-25f; CHECK(bm_combust_flame1d_params_check(&bad) == BM_ERR_RANGE);
        bad.dt = NAN; CHECK(bm_combust_flame1d_params_check(&bad) == BM_ERR_NONFINITE);
    }
    // 5. Detonation
    {
        bm_combust_detonation_params pm = bm_combust_detonation_params_default(4u, 32u, 4u, 0.01f, 1e-6f);
        CHECK(bm_combust_detonation_params_check(&pm) == BM_OK);
        bm_combust_detonation_params bad = pm;
        bad.bc_mode = 7u; CHECK(bm_combust_detonation_params_check(&bad) == BM_ERR_ARG);
        bad = pm; bad.dx = 1e-20f; bad.dt = 1e25f; CHECK(bm_combust_detonation_params_check(&bad) == BM_ERR_RANGE);
        bad.dx = NAN; CHECK(bm_combust_detonation_params_check(&bad) == BM_ERR_NONFINITE);
    }
    // 6. Spray
    {
        bm_combust_spray_params pm = bm_combust_spray_params_default(4u, 4u, 1e-4f);
        CHECK(bm_combust_spray_params_check(&pm) == BM_OK);
        bm_combust_spray_params bad = pm;
        bad.k_nuc = 1.0f; bad.m_nuc = 0.0f; CHECK(bm_combust_spray_params_check(&bad) == BM_ERR_RANGE);
        bad = pm; bad.rho_l = 1e25f; bad.cp_l = 1e25f; CHECK(bm_combust_spray_params_check(&bad) == BM_ERR_RANGE);
        bad.dt = NAN; CHECK(bm_combust_spray_params_check(&bad) == BM_ERR_NONFINITE);
        float di[32], gi[32], dout[32], sout[16];
        memset(di, 0, sizeof di); memset(gi, 0, sizeof gi);
        // soot_out non-NULL while soot_in NULL -> ARG
        CHECK(bm_cpu_combust_spray_f32(di, gi, NULL, dout, sout, &pm, NULL) == BM_ERR_ARG);
    }
}

// ---------------------------------------------------------------------------
// CPU Test 2: Pillar 1 Kinetics Analytical Proofs
// ---------------------------------------------------------------------------

static void test_cpu_kinetics(void)
{
    printf("  [cpu] Pillar 1: NASA-7 dH/dT & T*dS/dT, element/mass conservation, detailed balance, Troe limits, Jacobian...\n");
    float n7[6 * 16], rc[4 * 16], nf[24], nrv[24], tb[24], em[24];
    build_test_mech6(n7, rc, nf, nrv, tb, em);
    // Give species 0 distinct high-T NASA-7 polynomial (continuous at T_mid=1000) to test both ranges
    n7[0 * 16 + 11] = 1.5e-7f; n7[0 * 16 + 12] = -2.0e-11f;

    // 1a. NASA-7 exact thermodynamic derivative identities: dH/dT = Cp, T*dS/dT = Cp
    {
        float temps[4] = {600.0f, 600.0f + 4.0f, 1500.0f, 1500.0f + 4.0f};
        float t_lo[4] = {600.0f - 4.0f, 600.0f, 1500.0f - 4.0f, 1500.0f};
        float pv[4] = {101325.0f, 101325.0f, 101325.0f, 101325.0f};
        float yv[24], om[24], sp_hi[4 * 6 * 4], sp_lo[4 * 6 * 4];
        for (int i = 0; i < 24; i++) yv[i] = 1.0f / 6.0f;
        bm_combust_kinetics_params pm = bm_combust_kinetics_params_default(4u, 6u, 4u);
        CHECK(bm_cpu_combust_kinetics_f32(temps, pv, yv, n7, rc, nf, nrv, tb, om, NULL, sp_hi, NULL, &pm, NULL) == BM_OK);
        CHECK(bm_cpu_combust_kinetics_f32(t_lo, pv, yv, n7, rc, nf, nrv, tb, om, NULL, sp_lo, NULL, &pm, NULL) == BM_OK);
        // Check centered FD at T = 600 K (low range) and T = 1500 K (high range):
        // sp_hi[1] is at T+4, sp_lo[0] is at T-4, sp_hi[0] is at T!
        for (int pair = 0; pair < 2; pair++) {
            int c0 = pair * 2;
            double Tmid = (double)temps[c0];
            for (int k = 0; k < 6; k++) {
                double Cp = (double)sp_hi[(c0 * 6 + k) * 4 + 0];
                double dHdT = ((double)sp_hi[((c0 + 1) * 6 + k) * 4 + 1] -
                               (double)sp_lo[(c0 * 6 + k) * 4 + 1]) / 8.0;
                double TdSdT = Tmid * (((double)sp_hi[((c0 + 1) * 6 + k) * 4 + 2] -
                                        (double)sp_lo[(c0 * 6 + k) * 4 + 2]) / 8.0);
                CHECK(fabs(dHdT - Cp) / fabs(Cp) < 1.0e-4);
                CHECK(fabs(TdSdT - Cp) / fabs(Cp) < 1.0e-4);
            }
        }
    }

    // 1b. Elemental conservation, mass conservation, pure-double parity, 1T == 10T, and analytical Jacobian
    {
        const uint32_t nc = 13u; // tests 4-cell NEON + scalar tail
        float tv[13], pv[13], yv[13 * 6], om1[13 * 6], om10[13 * 6], th1[13 * 4], th10[13 * 4];
        float jac[13 * 36];
        for (uint32_t c = 0u; c < nc; c++) {
            tv[c] = 900.0f + 95.0f * (float)c;
            pv[c] = 50000.0f + 35000.0f * (float)c;
            float s = 0.0f;
            for (uint32_t k = 0u; k < 6u; k++) {
                yv[c * 6u + k] = 0.05f + 0.03f * (float)((c + k * 2u) % 6u + 1u);
                s += yv[c * 6u + k];
            }
            for (uint32_t k = 0u; k < 6u; k++) yv[c * 6u + k] /= s;
        }
        bm_combust_kinetics_params pm = bm_combust_kinetics_params_default(nc, 6u, 4u);
        pm.threads = 1u;
        CHECK(bm_cpu_combust_kinetics_f32(tv, pv, yv, n7, rc, nf, nrv, tb, om1, th1, NULL, NULL, &pm, NULL) == BM_OK);
        pm.threads = 10u;
        CHECK(bm_cpu_combust_kinetics_f32(tv, pv, yv, n7, rc, nf, nrv, tb, om10, th10, NULL, NULL, &pm, NULL) == BM_OK);
        CHECK(max_abs_diff_f32(om1, om10, nc * 6u) == 0.0);
        CHECK(max_abs_diff_f32(th1, th10, nc * 4u) == 0.0);

        // Element & mass conservation + pure-double reference
        for (uint32_t c = 0u; c < nc; c++) {
            double om_d[6], qd_d = 0.0;
            ref_kinetics_f64((double)tv[c], (double)pv[c], yv + c * 6u, n7, rc, nf, nrv, tb, 6u, 4u, om_d, &qd_d);
            double w_scale = 0.0, mass_bal = 0.0;
            for (uint32_t k = 0u; k < 6u; k++) {
                w_scale += fabs((double)om1[c * 6u + k]);
                mass_bal += (double)n7[k * 16u + 1u] * (double)om1[c * 6u + k];
                CHECK(fabs((double)om1[c * 6u + k] - om_d[k]) <= 1.0e-5 * (fabs(om_d[k]) + w_scale * 1e-6 + 1e-9));
            }
            CHECK(fabs(mass_bal) <= 1.0e-6 * (w_scale * 0.05 + 1.0));
            for (uint32_t e = 0u; e < 4u; e++) {
                double eb = 0.0;
                for (uint32_t k = 0u; k < 6u; k++) eb += (double)em[e * 6u + k] * (double)om1[c * 6u + k];
                CHECK(fabs(eb) <= 1.0e-6 * (w_scale + 1.0));
            }
            CHECK(fabs((double)th1[c * 4u + 3u] - qd_d) <= 1.0e-5 * (fabs(qd_d) + 1.0));
        }

        // Analytical Jacobian d(omega_i)/d(C_j) vs central finite difference on cell 5
        pm.n_cells = 1u;
        float t5 = tv[5], p5 = pv[5], y5[6], om_j[6], th_j[4];
        memcpy(y5, yv + 5 * 6, sizeof y5);
        CHECK(bm_cpu_combust_kinetics_f32(&t5, &p5, y5, n7, rc, nf, nrv, tb, om_j, th_j, NULL, jac, &pm, NULL) == BM_OK);
        double rho5 = (double)th_j[0];
        double C5[6];
        for (int k = 0; k < 6; k++) C5[k] = rho5 * (double)y5[k] / (double)n7[k * 16 + 1];
        for (int j = 0; j < 6; j++) {
            double eps = 1.0e-4 * (C5[j] + 1.0e-3);
            double Cp[6], Cm[6], om_p[6], om_m[6];
            for (int k = 0; k < 6; k++) { Cp[k] = C5[k]; Cm[k] = C5[k]; }
            Cp[j] += eps; Cm[j] -= eps;
            double rho_p = 0.0, rho_m = 0.0, ctot_p = 0.0, ctot_m = 0.0;
            for (int k = 0; k < 6; k++) {
                rho_p += Cp[k] * (double)n7[k * 16 + 1]; ctot_p += Cp[k];
                rho_m += Cm[k] * (double)n7[k * 16 + 1]; ctot_m += Cm[k];
            }
            double yp[6], ym[6];
            for (int k = 0; k < 6; k++) {
                yp[k] = Cp[k] * (double)n7[k * 16 + 1] / rho_p;
                ym[k] = Cm[k] * (double)n7[k * 16 + 1] / rho_m;
            }
            ref_kinetics_f64_yd((double)t5, ctot_p * RU_D * (double)t5, yp, n7, rc, nf, nrv, tb, 6u, 4u, om_p, NULL);
            ref_kinetics_f64_yd((double)t5, ctot_m * RU_D * (double)t5, ym, n7, rc, nf, nrv, tb, 6u, 4u, om_m, NULL);
            for (int i = 0; i < 6; i++) {
                double fd = (om_p[i] - om_m[i]) / (2.0 * eps);
                double an = (double)jac[i * 6 + j];
                CHECK(fabs(an - fd) <= 1.0e-4 * (fabs(fd) + 1.0));
            }
        }
    }

    // 1c. Exact Detailed Balance at Chemical Equilibrium (Q_c == K_c(T) => omega == 0)
    {
        // Reversible dissociation A2 <=> 2 A (species 0=A2, 1=A)
        float n2[32], r1[16], f1[2] = {1, 0}, rv1[2] = {0, 2};
        memset(n2, 0, sizeof n2); memset(r1, 0, sizeof r1);
        make_nasa7_const_cp(n2 + 0, 0.032f, 3.5f, 0.0f, 24.0f, 0.0f);
        make_nasa7_const_cp(n2 + 16, 0.016f, 2.5f, 120000.0f, 19.0f, 0.0f);
        r1[0] = 1.0e8f; r1[1] = 0.0f; r1[2] = 5.0e4f;
        r1[10] = (float)BM_COMBUST_RXN_ELEMENTARY; r1[11] = 1.0f;

        double T = 2500.0, rt = RU_D * T;
        // Compute exact K_c(T)
        double g0, g1;
        {
            const float *a = n2 + 9;
            double h0 = a[0] + a[5] / T, s0 = a[0] * log(T) + a[6]; g0 = h0 - s0;
            const float *b = n2 + 25;
            double h1 = b[0] + b[5] / T, s1 = b[0] * log(T) + b[6]; g1 = h1 - s1;
        }
        double Kp = exp(-(2.0 * g1 - g0));
        double Kc = Kp * (PREF_D / rt);
        // Set C_0 = 1.0, C_1 = sqrt(Kc * C_0) => C_1^2 / C_0 == Kc exactly!
        double C0 = 1.0, C1 = sqrt(Kc * C0);
        double rho = C0 * 0.032 + C1 * 0.016;
        float t_eq = (float)T, p_eq = (float)((C0 + C1) * rt);
        float y_eq[2] = {(float)(C0 * 0.032 / rho), (float)(C1 * 0.016 / rho)};
        float om_eq[2];
        bm_combust_kinetics_params pm = bm_combust_kinetics_params_default(1u, 2u, 1u);
        CHECK(bm_cpu_combust_kinetics_f32(&t_eq, &p_eq, y_eq, n2, r1, f1, rv1, NULL, om_eq, NULL, NULL, NULL, &pm, NULL) == BM_OK);
        double kf_scale = 1.0e8 * exp(-5.0e4 / (RU_D * T)) * C0;
        CHECK(fabs((double)om_eq[0]) <= 1.0e-5 * kf_scale);
        CHECK(fabs((double)om_eq[1]) <= 1.0e-5 * kf_scale);
    }

    // 1d. Exact Troe Low-Pressure (k -> k0 [M]) & High-Pressure (k -> k_inf) Asymptotic Limits
    {
        float n2[32], r1[16], f1[2] = {1, 0}, rv1[2] = {0, 1};
        memset(n2, 0, sizeof n2); memset(r1, 0, sizeof r1);
        make_nasa7_const_cp(n2 + 0, 0.028f, 3.5f, 0.0f, 20.0f, 0.0f);
        make_nasa7_const_cp(n2 + 16, 0.028f, 3.5f, -50000.0f, 20.0f, 0.0f);
        // Irreversible Troe A -> B
        r1[0] = 1.0e6f; r1[1] = 0.0f; r1[2] = 0.0f; // k_inf = 1e6
        r1[3] = 1.0e3f; r1[4] = 0.0f; r1[5] = 0.0f; // k_0 = 1e3
        r1[6] = 0.5f; r1[7] = 300.0f; r1[8] = 1500.0f; r1[9] = 4000.0f;
        r1[10] = (float)BM_COMBUST_RXN_TROE; r1[11] = 0.0f;

        float T = 1000.0f, y[2] = {1.0f, 0.0f}, om[2];
        bm_combust_kinetics_params pm = bm_combust_kinetics_params_default(1u, 2u, 1u);
        // Low-P limit: Lindemann F==1 -> k_eff == k0 * [M] exactly; Troe F(Pr->0) -> F_cent^(1/(1+(1/0.14)^2))
        float p_lo = 1.0e-6f;
        r1[10] = (float)BM_COMBUST_RXN_LINDEMANN;
        CHECK(bm_cpu_combust_kinetics_f32(&T, &p_lo, y, n2, r1, f1, rv1, NULL, om, NULL, NULL, NULL, &pm, NULL) == BM_OK);
        double mc_lo = (double)p_lo / (RU_D * (double)T);
        double k_eff_lind = (double)om[1] / mc_lo;
        double k_lim_lo = 1.0e3 * mc_lo;
        CHECK(fabs(k_eff_lind - k_lim_lo) / k_lim_lo < 1.0e-4);

        r1[10] = (float)BM_COMBUST_RXN_TROE;
        CHECK(bm_cpu_combust_kinetics_f32(&T, &p_lo, y, n2, r1, f1, rv1, NULL, om, NULL, NULL, NULL, &pm, NULL) == BM_OK);
        double k_eff_lo = (double)om[1] / mc_lo;
        double fcent = 0.5 * exp(-1000.0 / 300.0) + 0.5 * exp(-1000.0 / 1500.0) + exp(-4000.0 / 1000.0);
        double f_asymp = pow(fcent, 1.0 / (1.0 + (1.0 / 0.14) * (1.0 / 0.14)));
        CHECK(fabs(k_eff_lo - k_lim_lo * f_asymp) / (k_lim_lo * f_asymp) < 5.0e-2);

        // High-P limit: P = 1e14 Pa => Pr >> 1 => k_eff -> k_inf = 1e6
        float p_hi = 1.0e14f;
        CHECK(bm_cpu_combust_kinetics_f32(&T, &p_hi, y, n2, r1, f1, rv1, NULL, om, NULL, NULL, NULL, &pm, NULL) == BM_OK);
        double mc_hi = (double)p_hi / (RU_D * (double)T);
        double k_eff_hi = (double)om[1] / mc_hi;
        CHECK(fabs(k_eff_hi - 1.0e6 * f_asymp) / (1.0e6 * f_asymp) < 5.0e-2);
    }
}

// ---------------------------------------------------------------------------
// CPU Test 3: Pillar 2 Stiff Autoignition ODE Analytical Proofs
// ---------------------------------------------------------------------------

static void test_cpu_ignite(void)
{
    printf("  [cpu] Pillar 2: UV/HP energy conservation, simplex, Tad, Frank-Kamenetskii scaling, Da>=1e6 L-stability...\n");
    // 2a. Single-step irreversible exothermic F -> P (exact Tad = T0 + Q*YF0/cp, exact FK scaling!)
    {
        float n2[32], r1[16], f1[2] = {1, 0}, rv1[2] = {0, 1};
        memset(n2, 0, sizeof n2); memset(r1, 0, sizeof r1);
        const float W = 0.028f;
        const float cp_R = 4.0f; // cp = 4 * R / W = 1187.78 J/(kg*K)
        const float dH_mol = 5.6e4f; // Q = dH_mol / W = 2.0e6 J/kg
        make_nasa7_const_cp(n2 + 0, W, cp_R, dH_mol, 20.0f, 0.0f);
        make_nasa7_const_cp(n2 + 16, W, cp_R, 0.0f, 20.0f, 0.0f);
        r1[0] = 2.0e7f; r1[1] = 0.0f; r1[2] = 1.1e5f; // Ea/R = 13230 K
        r1[10] = (float)BM_COMBUST_RXN_ELEMENTARY; r1[11] = 0.0f;

        // Run HP and UV modes to full combustion
        float T0 = 1100.0f, P0 = 101325.0f, y0[2] = {0.5f, 0.5f};
        float y_hp[2], t_hp, p_hp, d_hp[4];
        float y_uv[2], t_uv, p_uv, d_uv[4];
        bm_combust_ignite_params pm = bm_combust_ignite_params_default(1u, 2u, 1u, 400u, 1.0e-5f);
        pm.flags = BM_COMBUST_IGN_FLAG_ADAPTIVE;
        pm.max_substeps = 16u;
        pm.reactor_mode = BM_COMBUST_IGNITE_HP;
        CHECK(bm_cpu_combust_ignite_f32(&T0, &P0, y0, n2, r1, f1, rv1, NULL, y_hp, &t_hp, &p_hp, d_hp, &pm, NULL) == BM_OK);
        double cp_mass = (cp_R * RU_D) / (double)W;
        double cv_mass = ((cp_R - 1.0) * RU_D) / (double)W;
        double Q_mass = (double)dH_mol / (double)W;
        double Tad_hp = (double)T0 + (Q_mass * 0.5) / cp_mass;
        double Tad_uv = (double)T0 + (Q_mass * 0.5) / cv_mass;
        CHECK(fabs((double)t_hp - Tad_hp) / Tad_hp < 1.0e-4);
        CHECK(fabs((double)p_hp - (double)P0) / (double)P0 < 1.0e-6);
        CHECK(d_hp[3] < 1.0e-4f); // Exact Delta h = 0
        CHECK(fabs((double)(y_hp[0] + y_hp[1]) - 1.0) < 1.0e-5);
        CHECK(y_hp[0] >= 0.0f && y_hp[1] >= 0.0f);

        pm.reactor_mode = BM_COMBUST_IGNITE_UV;
        CHECK(bm_cpu_combust_ignite_f32(&T0, &P0, y0, n2, r1, f1, rv1, NULL, y_uv, &t_uv, &p_uv, d_uv, &pm, NULL) == BM_OK);
        CHECK(fabs((double)t_uv - Tad_uv) / Tad_uv < 1.0e-4);
        CHECK(fabs((double)p_uv - (double)P0 * (Tad_uv / (double)T0)) / ((double)P0 * (Tad_uv / (double)T0)) < 1.0e-4);
        CHECK(d_uv[3] < 1.0e-4f); // Exact Delta u = 0

        // Frank-Kamenetskii scaling: doubling A_pre halves tau_ign exactly!
        float r2[16];
        memcpy(r2, r1, sizeof r2);
        r2[0] = 4.0e7f;
        float y2[2], t2, p2, d2[4];
        pm.reactor_mode = BM_COMBUST_IGNITE_HP;
        CHECK(bm_cpu_combust_ignite_f32(&T0, &P0, y0, n2, r2, f1, rv1, NULL, y2, &t2, &p2, d2, &pm, NULL) == BM_OK);
        CHECK(d_hp[0] > 0.0f && d2[0] > 0.0f);
        CHECK(fabs((double)d2[0] / (double)d_hp[0] - 0.5) < 5.0e-2);

        // Temperature scaling: tau_ign(T0_b) / tau_ign(T0_a) ~ (Tb/Ta)^2 * exp((Ea/R)*(1/Tb - 1/Ta))
        float T0b = 1160.0f, yb[2], tb_o, pb_o, db[4];
        CHECK(bm_cpu_combust_ignite_f32(&T0b, &P0, y0, n2, r1, f1, rv1, NULL, yb, &tb_o, &pb_o, db, &pm, NULL) == BM_OK);
        double fk_ratio = ((double)T0b * T0b) / ((double)T0 * T0) *
                          exp(((double)r1[2] / RU_D) * (1.0 / (double)T0b - 1.0 / (double)T0));
        double sim_ratio = (double)db[0] / (double)d_hp[0];
        CHECK(fabs(sim_ratio - fk_ratio) / fk_ratio < 1.5e-1);
    }

    // 2b. Ultra-stiff L-stability tests: fixed-step Da = 1e6 AND adaptive Da = 1e7 (A2 <=> 2 A)
    {
        float n2[32], r1[16], f1[2] = {1, 0}, rv1[2] = {0, 2};
        memset(n2, 0, sizeof n2); memset(r1, 0, sizeof r1);
        make_nasa7_const_cp(n2 + 0, 0.032f, 3.5f, 0.0f, 24.0f, 0.0f);
        make_nasa7_const_cp(n2 + 16, 0.016f, 2.5f, 40000.0f, 19.0f, 0.0f);
        r1[0] = 1.0e9f; r1[1] = 0.0f; r1[2] = 0.0f; // Fixed-step Da = 1e9 * 1e-3 = 1e6!
        r1[10] = (float)BM_COMBUST_RXN_ELEMENTARY; r1[11] = 1.0f;
        float T0 = 2600.0f, P0 = 101325.0f, y0[2] = {0.8f, 0.2f};
        float yo[2], to, po, dg[4];
        bm_combust_ignite_params pm = bm_combust_ignite_params_default(1u, 2u, 1u, 20u, 1.0e-3f);
        pm.max_substeps = 4u;
        pm.flags = BM_COMBUST_IGN_FLAG_ENERGY_PROJ;
        pm.reactor_mode = BM_COMBUST_IGNITE_HP;
        CHECK(bm_cpu_combust_ignite_f32(&T0, &P0, y0, n2, r1, f1, rv1, NULL, yo, &to, &po, dg, &pm, NULL) == BM_OK);
        CHECK(isfinite(to) && to > 300.0f && to < 3000.0f);
        CHECK(yo[0] >= 0.0f && yo[1] >= 0.0f && fabs((double)(yo[0] + yo[1]) - 1.0) < 1.0e-5);
        CHECK(dg[3] < 1.0e-4f);

        // Adaptive Da = 1e7 with large endothermicity (dH = 100 kJ/mol)
        make_nasa7_const_cp(n2 + 16, 0.016f, 2.5f, 100000.0f, 19.0f, 0.0f);
        r1[0] = 1.0e10f; // Da = 1e7!
        pm.max_substeps = 16u;
        pm.flags = BM_COMBUST_IGN_FLAG_ADAPTIVE | BM_COMBUST_IGN_FLAG_ENERGY_PROJ;
        CHECK(bm_cpu_combust_ignite_f32(&T0, &P0, y0, n2, r1, f1, rv1, NULL, yo, &to, &po, dg, &pm, NULL) == BM_OK);
        CHECK(isfinite(to) && to > 1000.0f && to < 3000.0f);
        CHECK(yo[0] >= 0.0f && yo[1] >= 0.0f && fabs((double)(yo[0] + yo[1]) - 1.0) < 1.0e-5);
        CHECK(dg[3] < 1.0e-4f);
    }

    // 2c. Multi-species elemental conservation + 1T == 10T parity
    {
        float n7[6 * 16], rc[4 * 16], nf[24], nrv[24], tb[24], em[24];
        build_test_mech6(n7, rc, nf, nrv, tb, em);
        const uint32_t nc = 16u;
        float tv[16], pv[16], yv[16 * 6], y1[16 * 6], t1[16], po1[16], y10[16 * 6], t10[16], po10[16], dg[16 * 4];
        for (uint32_t c = 0u; c < nc; c++) {
            tv[c] = 1400.0f + 40.0f * (float)c;
            pv[c] = 101325.0f * (1.0f + 0.1f * (float)c);
            float yraw[6] = {0.03f, 0.22f, 0.05f, 0.10f, 0.05f, 0.55f};
            for (int k = 0; k < 6; k++) yv[c * 6u + (uint32_t)k] = yraw[k];
        }
        bm_combust_ignite_params pm = bm_combust_ignite_params_default(nc, 6u, 4u, 32u, 1.0e-6f);
        pm.flags = BM_COMBUST_IGN_FLAG_ENERGY_PROJ;
        pm.threads = 1u;
        CHECK(bm_cpu_combust_ignite_f32(tv, pv, yv, n7, rc, nf, nrv, tb, y1, t1, po1, dg, &pm, NULL) == BM_OK);
        pm.threads = 10u;
        CHECK(bm_cpu_combust_ignite_f32(tv, pv, yv, n7, rc, nf, nrv, tb, y10, t10, po10, NULL, &pm, NULL) == BM_OK);
        CHECK(max_abs_diff_f32(y1, y10, nc * 6u) == 0.0);
        CHECK(max_abs_diff_f32(t1, t10, nc) == 0.0);
        for (uint32_t c = 0u; c < nc; c++) {
            CHECK(dg[c * 4u + 3u] < 1.0e-4f);
            for (uint32_t e = 0u; e < 4u; e++) {
                double e0 = 0.0, ef = 0.0;
                for (uint32_t k = 0u; k < 6u; k++) {
                    double w = (double)n7[k * 16u + 1u];
                    e0 += (double)em[e * 6u + k] * (double)yv[c * 6u + k] / w;
                    ef += (double)em[e * 6u + k] * (double)y1[c * 6u + k] / w;
                }
                CHECK(fabs(ef - e0) <= 1.0e-4 * (e0 + 1.0));
            }
        }
    }
}

// ---------------------------------------------------------------------------
// CPU Test 4: Pillar 3 Gibbs Free-Energy Minimization Equilibrium Proofs
// ---------------------------------------------------------------------------

static void test_cpu_equil(void)
{
    printf("  [cpu] Pillar 3: Law of Mass Action (A2<=>2A & WGS), elemental balance, Gibbs descent, HP closure...\n");
    // 3a. Exact Dissociation A2 <=> 2 A across 3 pressures (0.1, 1, 10 atm)
    {
        float n2[32], em[2] = {2.0f, 1.0f};
        memset(n2, 0, sizeof n2);
        make_nasa7_const_cp(n2 + 0, 0.032f, 3.5f, 0.0f, 24.0f, 0.0f);
        make_nasa7_const_cp(n2 + 16, 0.016f, 2.5f, 120000.0f, 19.0f, 0.0f);
        float T[3] = {2600.0f, 2600.0f, 2600.0f};
        float P[3] = {10132.5f, 101325.0f, 1013250.0f};
        float n0[6] = {1.0f, 0.0f, 1.0f, 0.0f, 1.0f, 0.0f};
        float xeq[6], teq[3], neq[6], dg[12];
        bm_combust_equil_params pm = bm_combust_equil_params_default(3u, 2u, 1u);
        pm.equil_mode = BM_COMBUST_EQUIL_TP;
        CHECK(bm_cpu_combust_equil_f32(T, P, n0, n2, em, xeq, teq, neq, dg, &pm, NULL) == BM_OK);

        double g0, g1, Td = 2600.0;
        {
            const float *a = n2 + 9, *b = n2 + 25;
            g0 = (a[0] + a[5] / Td) - (a[0] * log(Td) + a[6]);
            g1 = (b[0] + b[5] / Td) - (b[0] * log(Td) + b[6]);
        }
        double Kp_ex = exp(-(2.0 * g1 - g0));
        for (int s = 0; s < 3; s++) {
            double p_rat = (double)P[s] / PREF_D;
            double Kp_sim = ((double)xeq[s * 2 + 1] * (double)xeq[s * 2 + 1] * p_rat) /
                            (double)xeq[s * 2 + 0];
            CHECK(fabs(Kp_sim - Kp_ex) / Kp_ex < 1.0e-5);
            // Exact elemental balance: 2*n_A2 + n_A == 2.0
            CHECK(fabs(2.0 * (double)neq[s * 2 + 0] + (double)neq[s * 2 + 1] - 2.0) < 1.0e-5);
            // Exact Gibbs descent: G(n_eq) <= G(n_0) = 1.0 * R * T * (g0 + ln(P/P0))
            double G0 = RU_D * Td * (g0 + log(p_rat));
            CHECK((double)dg[s * 4 + 0] <= G0 + 1.0e-3);
        }
    }

    // 3b. Exact Water-Gas Shift (CO + H2O <=> CO2 + H2, dnu = 0) + HP Adiabatic Flame T
    {
        float n7[6 * 16], rc[4 * 16], nf[24], nrv[24], tb[24], em[24];
        build_test_mech6(n7, rc, nf, nrv, tb, em);

        // Extract 4-species WGS subset: CO(3), H2O(2), CO2(4), H2(0) with 3 elements (C, H, O)
        float nwgs[4 * 16], ewgs[3 * 4];
        memcpy(nwgs + 0 * 16, n7 + 3 * 16, 16 * sizeof(float)); // CO
        memcpy(nwgs + 1 * 16, n7 + 2 * 16, 16 * sizeof(float)); // H2O
        memcpy(nwgs + 2 * 16, n7 + 4 * 16, 16 * sizeof(float)); // CO2
        memcpy(nwgs + 3 * 16, n7 + 0 * 16, 16 * sizeof(float)); // H2
        float ew[12] = {1, 0, 1, 0,  0, 2, 0, 2,  1, 1, 2, 0};
        memcpy(ewgs, ew, sizeof ew);

        float T = 1600.0f, P = 101325.0f, n0[4] = {1.0f, 1.0f, 0.0f, 0.0f};
        float xeq[4], teq, neq[4], dg[4];
        bm_combust_equil_params pm = bm_combust_equil_params_default(1u, 4u, 3u);
        pm.equil_mode = BM_COMBUST_EQUIL_TP;
        CHECK(bm_cpu_combust_equil_f32(&T, &P, n0, nwgs, ewgs, xeq, &teq, neq, dg, &pm, NULL) == BM_OK);
        double g[4], Td = 1600.0;
        for (int k = 0; k < 4; k++) {
            const float *a = nwgs + k * 16 + 9;
            double h = a[0] + 0.5 * a[1] * Td + a[5] / Td;
            double s = a[0] * log(Td) + a[1] * Td + a[6];
            g[k] = h - s;
        }
        double Kp_wgs = exp(-(g[2] + g[3] - g[0] - g[1]));
        double Kp_sim = ((double)xeq[2] * (double)xeq[3]) / ((double)xeq[0] * (double)xeq[1]);
        CHECK(fabs(Kp_sim - Kp_wgs) / Kp_wgs < 1.0e-5);
        CHECK(dg[2] < 1.0e-5f);

        // Full 6-species H2 + CO + Air HP adiabatic flame temperature!
        const uint32_t nst = 8u;
        float t_in[8], p_in[8], n0_b[8 * 6], x1[8 * 6], t1[8], d1[8 * 4], x10[8 * 6], t10[8];
        for (uint32_t s = 0u; s < nst; s++) {
            t_in[s] = 400.0f + 50.0f * (float)s;
            p_in[s] = 101325.0f * (1.0f + 0.5f * (float)s);
            // Stoichiometric H2 + 0.5 O2 + 1.88 N2 + small CO (s==0 tests absent C element!)
            float row[6] = {1.0f, 0.5f + (s > 0u ? 0.25f : 0.0f), 0.0f, (s > 0u ? 0.5f : 0.0f), 0.0f, 2.0f};
            for (int k = 0; k < 6; k++) n0_b[s * 6u + (uint32_t)k] = row[k];
        }
        bm_combust_equil_params php = bm_combust_equil_params_default(nst, 6u, 4u);
        php.equil_mode = BM_COMBUST_EQUIL_HP;
        php.max_iters = 60u;
        php.threads = 1u;
        CHECK(bm_cpu_combust_equil_f32(t_in, p_in, n0_b, n7, em, x1, t1, NULL, d1, &php, NULL) == BM_OK);
        php.threads = 10u;
        CHECK(bm_cpu_combust_equil_f32(t_in, p_in, n0_b, n7, em, x10, t10, NULL, NULL, &php, NULL) == BM_OK);
        CHECK(max_abs_diff_f32(x1, x10, nst * 6u) == 0.0);
        CHECK(max_abs_diff_f32(t1, t10, nst) == 0.0);
        for (uint32_t s = 0u; s < nst; s++) {
            // Compute exact initial enthalpy H0 and verify H_final == H0 to < 1e-5!
            double H0 = 0.0, Td0 = (double)t_in[s];
            for (int k = 0; k < 6; k++) {
                double nk = (double)n0_b[s * 6u + (uint32_t)k];
                if (nk <= 0.0) continue;
                const float *a = (Td0 < 1000.0) ? (n7 + k * 16 + 2) : (n7 + k * 16 + 9);
                double h = (a[0] + 0.5 * a[1] * Td0 + a[5] / Td0) * RU_D * Td0;
                H0 += nk * h;
            }
            CHECK(t1[s] > 1800.0f && t1[s] < 4500.0f);
            CHECK(fabs((double)d1[s * 4u + 1u] - H0) / (fabs(H0) + 5.0e5) < 1.0e-5);
            CHECK(d1[s * 4u + 2u] < 1.5e-5f);
        }
    }
}

// ---------------------------------------------------------------------------
// CPU Test 5: Pillar 4 1D Premixed Flames & Peters Flamelets Proofs
// ---------------------------------------------------------------------------

static void test_cpu_flame1d(void)
{
    printf("  [cpu] Pillar 4: frozen pure mixing, Burke-Schumann flamelet, premixed enthalpy/element conservation, ZFK scaling...\n");
    // 4a. Exact Frozen Pure-Mixing Linear Solution in Z-space
    {
        const uint32_t N = 65u;
        float yf[65], yo[65], yp[65], T[65], yfo[65], yoo[65], ypo[65], To[65], cfg[16], st8[8];
        memset(cfg, 0, sizeof cfg);
        cfg[0] = 5.0f; cfg[1] = 1.0f; cfg[2] = 4.0f; cfg[3] = 4.0e7f; cfg[4] = 1200.0f;
        cfg[5] = 0.0f; cfg[6] = 0.0f; cfg[7] = 1.0f;
        cfg[8] = 0.0f; cfg[9] = 0.23f; cfg[10] = 0.0f; cfg[11] = 300.0f;
        cfg[12] = 1.0f; cfg[13] = 0.0f; cfg[14] = 0.0f; cfg[15] = 500.0f;
        for (uint32_t i = 0u; i < N; i++) {
            float z = (float)i / (float)(N - 1u);
            // Perturb initial state away from linear and let it relax to exact linear
            yf[i] = z * z;
            yo[i] = 0.23f * (1.0f - z) * (1.0f - z);
            yp[i] = 0.4f * z * (1.0f - z);
            T[i] = 300.0f + 200.0f * z + 600.0f * z * (1.0f - z);
        }
        bm_combust_flame1d_params pm = bm_combust_flame1d_params_default(1u, N, 600u, 0.0f, 5.0e-3f);
        pm.flame_mode = BM_COMBUST_FLAME1D_FLAMELET;
        pm.flags = BM_COMBUST_FLAME_FLAG_FROZEN | BM_COMBUST_FLAME_FLAG_CONST_CHI;
        CHECK(bm_cpu_combust_flame1d_f32(yf, yo, yp, T, cfg, NULL, yfo, yoo, ypo, To, st8, &pm, NULL) == BM_OK);
        for (uint32_t i = 0u; i < N; i++) {
            double z = (double)i / (double)(N - 1u);
            CHECK(fabs((double)yfo[i] - z) < 1.0e-5);
            CHECK(fabs((double)yoo[i] - 0.23 * (1.0 - z)) < 1.0e-5);
            CHECK(fabs((double)ypo[i]) < 1.0e-5);
            CHECK(fabs((double)To[i] - (300.0 + 200.0 * z)) / 500.0 < 1.0e-5);
        }
    }

    // 4b. Exact Burke-Schumann Infinitely-Fast Non-Premixed Flamelet Piecewise-Linear Profile
    {
        const uint32_t N = 129u;
        float yf[129], yo[129], yp[129], T[129], yfo[129], yoo[129], ypo[129], To[129], cfg[16], st8[8];
        memset(cfg, 0, sizeof cfg);
        const float s_st = 3.0f, yf1 = 0.6f, yo0 = 0.6f, Q = 3.0e6f, cp = 1200.0f;
        // Z_st = yo0 / (s_st * yf1 + yo0) = 0.6 / (1.8 + 0.6) = 0.25 (exact grid node i = 32!)
        const double Zst = (double)yo0 / ((double)s_st * (double)yf1 + (double)yo0);
        cfg[0] = 2.0f; cfg[1] = 1.0f; cfg[2] = s_st; cfg[3] = Q; cfg[4] = cp;
        cfg[5] = 1.0e8f; cfg[6] = 0.0f; cfg[7] = 1.0f; // Da >> 1 infinitely-fast limit
        cfg[8] = 0.0f; cfg[9] = yo0; cfg[10] = 0.0f; cfg[11] = 300.0f;
        cfg[12] = yf1; cfg[13] = 0.0f; cfg[14] = 0.0f; cfg[15] = 300.0f;
        for (uint32_t i = 0u; i < N; i++) {
            float z = (float)i / (float)(N - 1u);
            yf[i] = yf1 * z; yo[i] = yo0 * (1.0f - z); yp[i] = 0.0f; T[i] = 300.0f;
        }
        bm_combust_flame1d_params pm = bm_combust_flame1d_params_default(1u, N, 500u, 0.0f, 5.0e-3f);
        pm.flame_mode = BM_COMBUST_FLAME1D_FLAMELET;
        pm.flags = BM_COMBUST_FLAME_FLAG_CONST_CHI;
        CHECK(bm_cpu_combust_flame1d_f32(yf, yo, yp, T, cfg, NULL, yfo, yoo, ypo, To, st8, &pm, NULL) == BM_OK);
        double T_peak_ex = 300.0 + ((double)Q * (double)yf1 / (double)cp) * Zst;
        CHECK(fabs((double)st8[0] - T_peak_ex) / T_peak_ex < 2.0e-3);
        CHECK(fabs((double)st8[1] - Zst) < 1.0 / 64.0);
        double num_t = 0.0, den_t = 0.0;
        for (uint32_t i = 0u; i < N; i++) {
            double z = (double)i / (double)(N - 1u);
            double yf_ex = (z > Zst) ? ((double)yf1 * (z - Zst) / (1.0 - Zst)) : 0.0;
            double yo_ex = (z < Zst) ? ((double)yo0 * (1.0 - z / Zst)) : 0.0;
            double T_ex = 300.0 + ((z <= Zst) ? (((double)Q * (double)yf1 / (double)cp) * z)
                                              : (((double)Q * (double)yo0 / ((double)s_st * (double)cp)) * (1.0 - z)));
            CHECK(fabs((double)yfo[i] - yf_ex) < 2.0e-3);
            CHECK(fabs((double)yoo[i] - yo_ex) < 2.0e-3);
            num_t += ((double)To[i] - T_ex) * ((double)To[i] - T_ex);
            den_t += T_ex * T_ex;
        }
        CHECK(sqrt(num_t) / sqrt(den_t) < 1.0e-3);
        CHECK(st8[3] < 1.0e-4f); // Enthalpy conservation
        CHECK(st8[4] < 1.0e-5f); // Element conservation
    }

    // 4c. 1D Premixed Enthalpy & Elemental Conservation + ZFK Flame Speed Scaling S_L ~ sqrt(D * A)
    {
        const uint32_t N = 128u;
        float yf[128], yo[128], yp[128], T[128], yfo[128], yoo[128], ypo[128], To[128];
        float cfgA[16], cfgB[16], stA[8], stB[8];
        memset(cfgA, 0, sizeof cfgA);
        const float dx = 5.0e-4f, dt = 2.0e-4f;
        const float Tu = 300.0f, yf0 = 0.08f, yo0 = 0.40f, s_st = 4.0f, cp = 1200.0f, Q = 1.8e7f;
        const float Tb = Tu + (Q * yf0) / cp; // 1500 K
        cfgA[0] = 0.30f;  // m_dot
        cfgA[1] = 2.0e-4f; // D_diff
        cfgA[2] = s_st; cfgA[3] = Q; cfgA[4] = cp;
        cfgA[5] = 2.0e5f; // A_pre
        cfgA[6] = 8000.0f; // T_act
        cfgA[7] = 1.0f;   // rho_ref
        cfgA[8] = yf0; cfgA[9] = yo0; cfgA[10] = 0.0f; cfgA[11] = Tu;
        memcpy(cfgB, cfgA, sizeof cfgB);
        // Scale both D_diff and A_pre by 2x => S_L scales by exact 2.0x (and m_dot by 2x keeps flame stationary at same width!)
        cfgB[0] = 0.60f; cfgB[1] = 4.0e-4f; cfgB[5] = 4.0e5f;

        for (uint32_t i = 0u; i < N; i++) {
            float prog = 0.5f * (1.0f + tanhf(((float)i - 56.0f) * 0.25f));
            yf[i] = yf0 * (1.0f - prog);
            yo[i] = yo0 - s_st * yf0 * prog;
            yp[i] = (1.0f + s_st) * yf0 * prog;
            T[i] = Tu + (Tb - Tu) * prog;
        }
        bm_combust_flame1d_params pm = bm_combust_flame1d_params_default(1u, N, 300u, dx, dt);
        pm.flame_mode = BM_COMBUST_FLAME1D_PREMIXED;
        pm.flags = BM_COMBUST_FLAME_FLAG_UNIMOL | BM_COMBUST_FLAME_FLAG_CONST_RHO;
        CHECK(bm_cpu_combust_flame1d_f32(yf, yo, yp, T, cfgA, NULL, yfo, yoo, ypo, To, stA, &pm, NULL) == BM_OK);
        CHECK(stA[3] < 1.0e-4f); // Exact premixed enthalpy conservation
        CHECK(stA[4] < 1.0e-5f); // Exact premixed elemental conservation

        // Run B with dt/2 and 2x steps so exact same dimensionless diffusion/chemistry time!
        bm_combust_flame1d_params pmB = pm;
        pmB.dt = 0.5f * dt; pmB.n_steps = 600u;
        CHECK(bm_cpu_combust_flame1d_f32(yf, yo, yp, T, cfgB, NULL, yfo, yoo, ypo, To, stB, &pmB, NULL) == BM_OK);
        CHECK(stA[2] > 0.05f && stB[2] > 0.10f);
        CHECK(fabs((double)stB[2] / (double)stA[2] - 2.0) < 2.0e-2);
    }
}

// ---------------------------------------------------------------------------
// CPU Test 6: Pillar 5 Reactive Euler Detonation & Analytical CJ/ZND Proofs
// ---------------------------------------------------------------------------

static void test_cpu_detonation(void)
{
    printf("  [cpu] Pillar 5: exact D_CJ, vN spike, Ma_CJ=1.0000, ZND scaling, 1D HLLC conservation...\n");
    const uint32_t B = 4u, N = 128u;
    float ri[512], ui[512], pi[512], li[512], ro1[512], uo1[512], po1[512], lo1[512];
    float ro10[512], uo10[512], po10[512], lo10[512], cfg[64], cj[64];
    memset(cfg, 0, sizeof cfg);
    const double gam = 1.4, q_h = 2.0e6, r_sp = 287.0, rho0 = 1.2, p0 = 101325.0;
    for (uint32_t b = 0u; b < B; b++) {
        float *cf = cfg + b * 16u;
        cf[0] = (float)gam; cf[1] = (float)q_h; cf[2] = (float)r_sp;
        cf[3] = (b == 1u) ? 4.0e6f : 2.0e6f; // double k_arrh on tube 1 -> L_half halves!
        cf[4] = 8000.0f; cf[5] = 450.0f; cf[6] = (float)rho0; cf[7] = (float)p0;
        for (uint32_t i = 0u; i < N; i++) {
            // Hot high-pressure initiator on left (i < 16), quiescent reactant on right
            int hot = (i < 16u);
            ri[b * N + i] = hot ? 2.4f : (float)rho0;
            ui[b * N + i] = 0.0f;
            pi[b * N + i] = hot ? 2.0e6f : (float)p0;
            li[b * N + i] = hot ? 1.0f : 0.0f;
        }
    }
    bm_combust_detonation_params pm = bm_combust_detonation_params_default(B, N, 60u, 0.01f, 1.0e-6f);
    pm.bc_mode = BM_COMBUST_DET_BC_WALL;
    pm.threads = 1u;
    CHECK(bm_cpu_combust_detonation_f32(ri, ui, pi, li, cfg, ro1, uo1, po1, lo1, cj, &pm, NULL) == BM_OK);
    pm.threads = 10u;
    CHECK(bm_cpu_combust_detonation_f32(ri, ui, pi, li, cfg, ro10, uo10, po10, lo10, NULL, &pm, NULL) == BM_OK);
    CHECK(max_abs_diff_f32(ro1, ro10, B * N) == 0.0);
    CHECK(max_abs_diff_f32(po1, po10, B * N) == 0.0);

    // Verify exact analytical polytropic CJ velocity, vN spike, Ma_CJ = 1.0000
    double c0 = sqrt(gam * p0 / rho0);
    double hq = 0.5 * (gam * gam - 1.0) * q_h;
    double D_cj_ex = sqrt(c0 * c0 + hq) + sqrt(hq);
    double M_cj_ex = D_cj_ex / c0;
    double p_vn_ex = p0 * (1.0 + (2.0 * gam / (gam + 1.0)) * (M_cj_ex * M_cj_ex - 1.0));
    double rho_vn_ex = rho0 * (((gam + 1.0) * M_cj_ex * M_cj_ex) / ((gam - 1.0) * M_cj_ex * M_cj_ex + 2.0));
    double u_vn_ex = D_cj_ex * (1.0 - rho0 / rho_vn_ex);
    CHECK(fabs((double)cj[0] - D_cj_ex) / D_cj_ex < 1.0e-5);
    CHECK(fabs((double)cj[6] - 1.0) < 1.0e-4); // Sonic Ma_CJ = 1.0000
    CHECK(fabs((double)cj[7] - p_vn_ex) / p_vn_ex < 1.0e-5);
    CHECK(fabs((double)cj[8] - rho_vn_ex) / rho_vn_ex < 1.0e-5);
    CHECK(fabs((double)cj[9] - u_vn_ex) / u_vn_ex < 1.0e-5);
    // ZND half-reaction length halves when k_arrh doubles!
    CHECK(cj[12] > 0.0f && cj[16 + 12] > 0.0f);
    CHECK(fabs((double)cj[16 + 12] / (double)cj[12] - 0.5) < 1.0e-5);
    // Wall BC exact global mass & total reactive energy conservation (< 1e-5)
    CHECK(cj[13] < 1.0e-5f);
    CHECK(cj[15] < 1.0e-5f);

    // Periodic BC exact global mass, momentum, AND total reactive energy conservation (< 1e-5)
    pm.bc_mode = BM_COMBUST_DET_BC_PERIODIC;
    pm.n_tubes = 1u;
    CHECK(bm_cpu_combust_detonation_f32(ri, ui, pi, li, cfg, ro1, uo1, po1, lo1, cj, &pm, NULL) == BM_OK);
    CHECK(cj[13] < 1.0e-5f);
    CHECK(cj[14] < 1.0e-5f);
    CHECK(cj[15] < 1.0e-5f);
}

// ---------------------------------------------------------------------------
// CPU Test 7: Pillar 6 Evaporating Fuel Spray & MOMIC Soot Proofs
// ---------------------------------------------------------------------------

static void test_cpu_spray(void)
{
    printf("  [cpu] Pillar 6: Spalding D^2 law, Stokes drag, mass conservation, Smoluchowski coagulation & MOMIC...\n");
    // 6a. Exact Spalding D^2 Evaporation Law + Exact Mass Conservation
    {
        const uint32_t nd = 9u; // exercises NEON-4 + scalar tail
        float di[9 * 8], gi[9 * 8], d1[9 * 8], d10[9 * 8];
        bm_combust_spray_params pm = bm_combust_spray_params_default(nd, 100u, 1.0e-4f);
        pm.flags = BM_COMBUST_SPRAY_FLAG_STOKES | BM_COMBUST_SPRAY_FLAG_ISOTHERMAL;
        for (uint32_t d = 0u; d < nd; d++) {
            float *dr = di + d * 8u, *gr = gi + d * 8u;
            // Zero relative velocity => Re = 0 => Sh = 2.0 exact => K_evap strictly constant!
            dr[0] = 0.0f; dr[1] = 0.0f; dr[2] = 5.0f; dr[3] = 0.0f;
            dr[4] = 8.0e-5f + 1.0e-5f * (float)d; dr[5] = 330.0f; dr[6] = 0.0f; dr[7] = 0.0f;
            gr[0] = 5.0f; gr[1] = 0.0f; gr[2] = 900.0f; gr[3] = 101325.0f;
            gr[4] = 0.4f; gr[5] = 3.5e-5f; gr[6] = 0.01f; gr[7] = 0.0f;
        }
        pm.threads = 1u;
        CHECK(bm_cpu_combust_spray_f32(di, gi, NULL, d1, NULL, &pm, NULL) == BM_OK);
        pm.threads = 10u;
        CHECK(bm_cpu_combust_spray_f32(di, gi, NULL, d10, NULL, &pm, NULL) == BM_OK);
        CHECK(max_abs_diff_f32(d1, d10, nd * 8u) == 0.0);

        // Analytical K_evap
        double Td = 330.0;
        double psat = PREF_D * exp(((double)pm.lv_heat * pm.w_vap / RU_D) * (1.0 / pm.t_boil - 1.0 / Td));
        double xvs = psat / 101325.0;
        double yvs = (xvs * pm.w_vap) / (xvs * pm.w_vap + (1.0 - xvs) * pm.w_gas);
        double bm_num = (yvs - 0.01) / (1.0 - yvs);
        double Kevap = (4.0 * 3.5e-5 * 2.0) / ((double)pm.rho_l * pm.schmidt) * log(1.0 + bm_num);
        double t_tot = 100.0 * 1.0e-4;
        for (uint32_t d = 0u; d < nd; d++) {
            double D0 = (double)di[d * 8u + 4u];
            double D2_ex = D0 * D0 - Kevap * t_tot;
            double D2_sim = (double)d1[d * 8u + 4u] * (double)d1[d * 8u + 4u];
            CHECK(fabs(D2_sim - D2_ex) / (D0 * D0) < 1.0e-5);
            // Exact droplet + vapor mass conservation: m_d(t) + m_vap(t) == m_d(0)
            double m0 = (3.14159265358979323846 / 6.0) * (double)pm.rho_l * D0 * D0 * D0;
            double mf = (3.14159265358979323846 / 6.0) * (double)pm.rho_l *
                        pow((double)d1[d * 8u + 4u], 3.0);
            double mv = (double)d1[d * 8u + 6u];
            CHECK(fabs((mf + mv) - m0) / m0 < 1.0e-6);
        }
    }

    // 6b. Exact Analytical Stokes Drag Velocity Relaxation & Smoluchowski Coagulation Moment Decay
    {
        const uint32_t nd = 4u;
        float di[32], gi[32], si[16], dout[32], sout[16];
        bm_combust_spray_params pm = bm_combust_spray_params_default(nd, 50u, 2.0e-4f);
        pm.flags = BM_COMBUST_SPRAY_FLAG_STOKES | BM_COMBUST_SPRAY_FLAG_NO_EVAP;
        pm.beta_coag = 1.5e-15f; // pure Smoluchowski coagulation
        for (uint32_t d = 0u; d < nd; d++) {
            float *dr = di + d * 8u, *gr = gi + d * 8u, *sr = si + d * 4u;
            dr[0] = 0.0f; dr[1] = 0.0f; dr[2] = 20.0f; dr[3] = -5.0f;
            dr[4] = 5.0e-5f; dr[5] = 320.0f; dr[6] = 0.0f; dr[7] = 0.0f;
            gr[0] = 2.0f; gr[1] = 3.0f; gr[2] = 800.0f; gr[3] = 101325.0f;
            gr[4] = 0.45f; gr[5] = 3.0e-5f; gr[6] = 0.0f; gr[7] = 0.0f;
            sr[0] = 1.0e17f; sr[1] = 1.0e-4f; sr[2] = 1.0e-24f; sr[3] = 0.0f;
        }
        CHECK(bm_cpu_combust_spray_f32(di, gi, si, dout, sout, &pm, NULL) == BM_OK);
        double t_tot = 50.0 * 2.0e-4;
        double tau_p = ((double)pm.rho_l * 5.0e-5 * 5.0e-5) / (18.0 * 3.0e-5);
        double vx_ex = 2.0 + (20.0 - 2.0) * exp(-t_tot / tau_p);
        double vy_ex = 3.0 + (-5.0 - 3.0) * exp(-t_tot / tau_p);
        double m0_ex = 1.0e17 / (1.0 + 0.5 * 1.5e-15 * 1.0e17 * t_tot);
        double m1_ex = 1.0e-4;
        double m2_ex = 1.0e-24 + 1.5e-15 * 1.0e-4 * 1.0e-4 * t_tot;
        for (uint32_t d = 0u; d < nd; d++) {
            CHECK(fabs((double)dout[d * 8u + 2u] - vx_ex) / fabs(vx_ex) < 1.0e-6);
            CHECK(fabs((double)dout[d * 8u + 3u] - vy_ex) / fabs(vy_ex) < 1.0e-6);
            CHECK(fabs((double)sout[d * 4u + 0u] - m0_ex) / m0_ex < 1.0e-5);
            CHECK(fabs((double)sout[d * 4u + 1u] - m1_ex) / m1_ex < 1.0e-6);
            CHECK(fabs((double)sout[d * 4u + 2u] - m2_ex) / m2_ex < 1.0e-5);
        }
    }
}

// ---------------------------------------------------------------------------
// CPU Test 8: 4-Thread Concurrent CPU Stress (TSan)
// ---------------------------------------------------------------------------

static void *cpu_stress_worker(void *arg)
{
    uint32_t tid = *(uint32_t *)arg;
    float n7[6 * 16], rc[4 * 16], nf[24], nrv[24], tb[24], em[24];
    build_test_mech6(n7, rc, nf, nrv, tb, em);
    float tv[8], pv[8], yv[48], om[48];
    for (int i = 0; i < 8; i++) { tv[i] = 1200.0f + 50.0f * (float)(i + (int)tid); pv[i] = 101325.0f; }
    for (int i = 0; i < 48; i++) yv[i] = 1.0f / 6.0f;
    bm_combust_kinetics_params pk = bm_combust_kinetics_params_default(8u, 6u, 4u);
    pk.threads = 2u;
    for (int it = 0; it < 4; it++) {
        CHECK(bm_cpu_combust_kinetics_f32(tv, pv, yv, n7, rc, nf, nrv, tb, om, NULL, NULL, NULL, &pk, NULL) == BM_OK);
    }
    float di[64], gi[64], dout[64];
    for (int d = 0; d < 8; d++) {
        di[d*8+0]=0; di[d*8+1]=0; di[d*8+2]=10; di[d*8+3]=0; di[d*8+4]=6e-5f; di[d*8+5]=320; di[d*8+6]=0; di[d*8+7]=0;
        gi[d*8+0]=2; gi[d*8+1]=0; gi[d*8+2]=850; gi[d*8+3]=101325; gi[d*8+4]=0.4f; gi[d*8+5]=3e-5f; gi[d*8+6]=0; gi[d*8+7]=0;
    }
    bm_combust_spray_params ps = bm_combust_spray_params_default(8u, 16u, 1e-4f);
    ps.threads = 2u;
    for (int it = 0; it < 4; it++) {
        CHECK(bm_cpu_combust_spray_f32(di, gi, NULL, dout, NULL, &ps, NULL) == BM_OK);
    }
    return NULL;
}

static void test_cpu_concurrency(void)
{
    printf("  [cpu] 4-thread concurrent CPU stress...\n");
    pthread_t th[4];
    uint32_t ids[4] = {0u, 1u, 2u, 3u};
    for (int i = 0; i < 4; i++) pthread_create(&th[i], NULL, cpu_stress_worker, &ids[i]);
    for (int i = 0; i < 4; i++) pthread_join(th[i], NULL);
}

// ===========================================================================
// HARDWARE (Metal GPU + Whole-Machine HETERO) TEST SUITE (`test_combust hw`)
// ===========================================================================

static id<MTLBuffer> make_shared_f32(id<MTLDevice> dev, const float *src, size_t n)
{
    size_t sz = n * 4u > 64u ? n * 4u : 64u;
    id<MTLBuffer> b = [dev newBufferWithLength:sz options:MTLResourceStorageModeShared];
    if (src != NULL && n > 0u) memcpy(b.contents, src, n * 4u);
    else memset(b.contents, 0, sz);
    return b;
}

static id<MTLBuffer> make_private_copy(id<MTLDevice> dev, id<MTLCommandQueue> q,
                                       const float *src, size_t n)
{
    size_t sz = n * 4u > 64u ? n * 4u : 64u;
    id<MTLBuffer> p = [dev newBufferWithLength:sz options:MTLResourceStorageModePrivate];
    if (src != NULL && n > 0u) {
        id<MTLBuffer> s = make_shared_f32(dev, src, n);
        id<MTLCommandBuffer> cb = [q commandBuffer];
        id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
        [bl copyFromBuffer:s sourceOffset:0 toBuffer:p destinationOffset:0 size:n * 4u];
        [bl endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
    }
    return p;
}

static void read_private_f32(id<MTLDevice> dev, id<MTLCommandQueue> q,
                             id<MTLBuffer> priv, float *dst, size_t n)
{
    id<MTLBuffer> s = make_shared_f32(dev, NULL, n);
    id<MTLCommandBuffer> cb = [q commandBuffer];
    id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
    [bl copyFromBuffer:priv sourceOffset:0 toBuffer:s destinationOffset:0 size:n * 4u];
    [bl endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    memcpy(dst, s.contents, n * 4u);
}

static id<MTLBuffer> make_canary_buf(id<MTLDevice> dev, size_t payload_bytes)
{
    size_t total = payload_bytes + 8u;
    if (total < 64u) total = 64u;
    id<MTLBuffer> b = [dev newBufferWithLength:total options:MTLResourceStorageModeShared];
    memset(b.contents, 0xA5, total);
    return b;
}

static void check_canaries(id<MTLBuffer> b, size_t payload_bytes)
{
    const uint8_t *p = (const uint8_t *)b.contents;
    for (int i = 0; i < 4; i++) CHECK(p[i] == 0xA5u);
    for (int i = 0; i < 4; i++) CHECK(p[4u + payload_bytes + (size_t)i] == 0xA5u);
}

static inline bm_combust_buf cb0(id<MTLBuffer> b)
{
    bm_combust_buf r = {(__bridge void *)b, 0u};
    return r;
}

static inline bm_combust_buf cbo(id<MTLBuffer> b, size_t off)
{
    bm_combust_buf r = {(__bridge void *)b, off};
    return r;
}

static inline bm_combust_buf cbn(void)
{
    bm_combust_buf r = {NULL, 0u};
    return r;
}

// ---------------------------------------------------------------------------
// HW 1: Full 1T == 10T == CPU == GPU == HETERO == AUTO Parity Across All 6
//       Pillars & Every GPU Kernel Tier
// ---------------------------------------------------------------------------

static void test_hw_parity(bm_gpu_combust *ctxs[4], id<MTLDevice> dev)
{
    printf("  [hw] 1T/10T/CPU/GPU/HETERO/AUTO parity across all 6 pillars & all kernel tiers...\n");
    float n7[6 * 16], rc[4 * 16], nf[24], nrv[24], tb[24], em[24];
    build_test_mech6(n7, rc, nf, nrv, tb, em);

    // Pillar 1: Kinetics (both fast eval16 and general eval_gen with sp_thermo + jac)
    {
        const uint32_t nc = 64u, ns = 6u, nr = 4u;
        float tv[64], pv[64], yv[64 * 6], om_c[64 * 6], th_c[64 * 4], sp_c[64 * 24], jc_c[64 * 36];
        for (uint32_t c = 0u; c < nc; c++) {
            tv[c] = 850.0f + 20.0f * (float)c;
            pv[c] = 80000.0f + 5000.0f * (float)c;
            float s = 0.0f;
            for (uint32_t k = 0u; k < ns; k++) { yv[c*ns+k] = 0.05f + 0.02f * (float)((c+k)%6u + 1u); s += yv[c*ns+k]; }
            for (uint32_t k = 0u; k < ns; k++) yv[c*ns+k] /= s;
        }
        bm_combust_kinetics_params pm = bm_combust_kinetics_params_default(nc, ns, nr);
        CHECK(bm_cpu_combust_kinetics_f32(tv, pv, yv, n7, rc, nf, nrv, tb, om_c, th_c, sp_c, jc_c, &pm, NULL) == BM_OK);
        id<MTLBuffer> bt = make_shared_f32(dev, tv, nc), bp = make_shared_f32(dev, pv, nc);
        id<MTLBuffer> by = make_shared_f32(dev, yv, nc * ns), bn7 = make_shared_f32(dev, n7, ns * 16u);
        id<MTLBuffer> brc = make_shared_f32(dev, rc, nr * 16u), bnf = make_shared_f32(dev, nf, nr * ns);
        id<MTLBuffer> bnr = make_shared_f32(dev, nrv, nr * ns), btb = make_shared_f32(dev, tb, nr * ns);
        id<MTLBuffer> bom = make_shared_f32(dev, NULL, nc * ns), bth = make_shared_f32(dev, NULL, nc * 4u);
        id<MTLBuffer> bsp = make_shared_f32(dev, NULL, nc * ns * 4u), bjc = make_shared_f32(dev, NULL, nc * ns * ns);
        for (int m = 0; m < 4; m++) {
            // Fast tier (eval16)
            bm_combust_info info = {0};
            CHECK(bm_gpu_combust_kinetics_f32(ctxs[m], cb0(bt), cb0(bp), cb0(by), cb0(bn7), cb0(brc),
                                              cb0(bnf), cb0(bnr), cb0(btb), cb0(bom), cb0(bth), cbn(), cbn(),
                                              &pm, &info) == BM_OK);
            CHECK(rel_l2_f32((const float *)bom.contents, om_c, nc * ns) < 1.0e-5);
            CHECK(rel_l2_f32((const float *)bth.contents, th_c, nc * 4u) < 1.0e-5);
            // General tier (sp_thermo + analytical Jacobian)
            CHECK(bm_gpu_combust_kinetics_f32(ctxs[m], cb0(bt), cb0(bp), cb0(by), cb0(bn7), cb0(brc),
                                              cb0(bnf), cb0(bnr), cb0(btb), cb0(bom), cb0(bth), cb0(bsp), cb0(bjc),
                                              &pm, NULL) == BM_OK);
            CHECK(rel_l2_f32((const float *)bsp.contents, sp_c, nc * ns * 4u) < 1.0e-5);
            CHECK(rel_l2_f32((const float *)bjc.contents, jc_c, nc * ns * ns) < 1.0e-5);
        }
    }

    // Pillar 2: Ignite (sg16 HP & UV + odd cell count + sg32 tier ns=18!)
    {
        const uint32_t nc = 33u, ns = 6u, nr = 4u; // odd count exercises half-simdgroup tail!
        float tv[33], pv[33], yv[33 * 6], yc[33 * 6], tc[33], pc[33], dgc[33 * 4];
        for (uint32_t c = 0u; c < nc; c++) {
            tv[c] = 1350.0f + 15.0f * (float)c;
            pv[c] = 101325.0f * (1.0f + 0.05f * (float)c);
            float yr[6] = {0.03f, 0.22f, 0.05f, 0.10f, 0.05f, 0.55f};
            for (uint32_t k = 0u; k < ns; k++) yv[c * ns + k] = yr[k];
        }
        for (uint32_t rmode = 0u; rmode <= 1u; rmode++) {
            bm_combust_ignite_params pm = bm_combust_ignite_params_default(nc, ns, nr, 24u, 1.0e-6f);
            pm.reactor_mode = rmode;
            pm.flags = (rmode == 0u) ? BM_COMBUST_IGN_FLAG_ADAPTIVE : BM_COMBUST_IGN_FLAG_ENERGY_PROJ;
            CHECK(bm_cpu_combust_ignite_f32(tv, pv, yv, n7, rc, nf, nrv, tb, yc, tc, pc, dgc, &pm, NULL) == BM_OK);
            id<MTLBuffer> bt = make_shared_f32(dev, tv, nc), bp = make_shared_f32(dev, pv, nc);
            id<MTLBuffer> by = make_shared_f32(dev, yv, nc * ns), bn7 = make_shared_f32(dev, n7, ns * 16u);
            id<MTLBuffer> brc = make_shared_f32(dev, rc, nr * 16u), bnf = make_shared_f32(dev, nf, nr * ns);
            id<MTLBuffer> bnr = make_shared_f32(dev, nrv, nr * ns), btb = make_shared_f32(dev, tb, nr * ns);
            id<MTLBuffer> byo = make_shared_f32(dev, NULL, nc * ns), bto = make_shared_f32(dev, NULL, nc);
            id<MTLBuffer> bpo = make_shared_f32(dev, NULL, nc), bdg = make_shared_f32(dev, NULL, nc * 4u);
            for (int m = 0; m < 4; m++) {
                CHECK(bm_gpu_combust_ignite_f32(ctxs[m], cb0(bt), cb0(bp), cb0(by), cb0(bn7), cb0(brc),
                                                cb0(bnf), cb0(bnr), cb0(btb), cb0(byo), cb0(bto), cb0(bpo), cb0(bdg),
                                                &pm, NULL) == BM_OK);
                CHECK(rel_l2_f32((const float *)byo.contents, yc, nc * ns) < 1.0e-4);
                CHECK(rel_l2_f32((const float *)bto.contents, tc, nc) < 1.0e-4);
                CHECK(rel_l2_f32((const float *)bpo.contents, pc, nc) < 1.0e-4);
            }
        }
        // sg32 tier (ns = 18)
        {
            const uint32_t nc32 = 8u, ns32 = 18u, nr32 = 2u;
            float n18[18 * 16], r2[32], f2[36], rv2[36], t18[8], pv18[8], y18[144], yc18[144], tc18[8], pc18[8];
            memset(n18, 0, sizeof n18); memset(r2, 0, sizeof r2); memset(f2, 0, sizeof f2); memset(rv2, 0, sizeof rv2);
            for (uint32_t k = 0u; k < ns32; k++) {
                make_nasa7_const_cp(n18 + k * 16u, 0.028f, 3.8f, (k == 0u) ? 50000.0f : 0.0f, 22.0f, 0.0f);
            }
            r2[0] = 5.0e5f; r2[2] = 6.0e4f; r2[10] = 0.0f; r2[11] = 1.0f;
            r2[16] = 2.0e5f; r2[18] = 5.0e4f; r2[26] = 0.0f; r2[27] = 1.0f;
            f2[0] = 1.0f; rv2[1] = 1.0f;
            f2[18 + 1] = 1.0f; rv2[18 + 2] = 1.0f;
            for (uint32_t c = 0u; c < nc32; c++) {
                t18[c] = 1200.0f + 50.0f * (float)c; pv18[c] = 101325.0f;
                for (uint32_t k = 0u; k < ns32; k++) y18[c * ns32 + k] = (k == 0u) ? 0.2f : (0.8f / 17.0f);
            }
            bm_combust_ignite_params pm32 = bm_combust_ignite_params_default(nc32, ns32, nr32, 16u, 1.0e-5f);
            CHECK(bm_cpu_combust_ignite_f32(t18, pv18, y18, n18, r2, f2, rv2, NULL, yc18, tc18, pc18, NULL, &pm32, NULL) == BM_OK);
            id<MTLBuffer> bt = make_shared_f32(dev, t18, nc32), bp = make_shared_f32(dev, pv18, nc32);
            id<MTLBuffer> by = make_shared_f32(dev, y18, nc32 * ns32), bn = make_shared_f32(dev, n18, ns32 * 16u);
            id<MTLBuffer> br = make_shared_f32(dev, r2, nr32 * 16u), bf = make_shared_f32(dev, f2, nr32 * ns32);
            id<MTLBuffer> brv = make_shared_f32(dev, rv2, nr32 * ns32);
            id<MTLBuffer> byo = make_shared_f32(dev, NULL, nc32 * ns32), bto = make_shared_f32(dev, NULL, nc32), bpo = make_shared_f32(dev, NULL, nc32);
            CHECK(bm_gpu_combust_ignite_f32(ctxs[1], cb0(bt), cb0(bp), cb0(by), cb0(bn), cb0(br),
                                            cb0(bf), cb0(brv), cbn(), cb0(byo), cb0(bto), cb0(bpo), cbn(),
                                            &pm32, NULL) == BM_OK);
            CHECK(rel_l2_f32((const float *)byo.contents, yc18, nc32 * ns32) < 1.0e-4);
            CHECK(rel_l2_f32((const float *)bto.contents, tc18, nc32) < 1.0e-4);
        }
    }

    // Pillar 3: Equil (eval16 TP & HP + eval32 tier ns=20, ne=6)
    {
        const uint32_t nst = 64u, ns = 6u, ne = 4u;
        float tv[64], pv[64], n0[64 * 6], xc[64 * 6], tc[64], nc_o[64 * 6], dgc[64 * 4];
        for (uint32_t s = 0u; s < nst; s++) {
            tv[s] = 500.0f + 20.0f * (float)s;
            pv[s] = 50000.0f + 8000.0f * (float)s;
            float row[6] = {1.0f, 0.75f, 0.1f, 0.5f, 0.05f, 2.0f};
            for (uint32_t k = 0u; k < ns; k++) n0[s * ns + k] = row[k];
        }
        for (uint32_t emode = 0u; emode <= 1u; emode++) {
            bm_combust_equil_params pm = bm_combust_equil_params_default(nst, ns, ne);
            pm.equil_mode = emode; pm.max_iters = 50u;
            CHECK(bm_cpu_combust_equil_f32(tv, pv, n0, n7, em, xc, tc, nc_o, dgc, &pm, NULL) == BM_OK);
            id<MTLBuffer> bt = make_shared_f32(dev, tv, nst), bp = make_shared_f32(dev, pv, nst);
            id<MTLBuffer> bn0 = make_shared_f32(dev, n0, nst * ns), bn7 = make_shared_f32(dev, n7, ns * 16u);
            id<MTLBuffer> bem = make_shared_f32(dev, em, ne * ns);
            id<MTLBuffer> bxo = make_shared_f32(dev, NULL, nst * ns), bto = make_shared_f32(dev, NULL, nst);
            id<MTLBuffer> bno = make_shared_f32(dev, NULL, nst * ns), bdg = make_shared_f32(dev, NULL, nst * 4u);
            for (int m = 0; m < 4; m++) {
                CHECK(bm_gpu_combust_equil_f32(ctxs[m], cb0(bt), cb0(bp), cb0(bn0), cb0(bn7), cb0(bem),
                                               cb0(bxo), cb0(bto), cb0(bno), cb0(bdg), &pm, NULL) == BM_OK);
                CHECK(rel_l2_f32((const float *)bxo.contents, xc, nst * ns) < 1.0e-4);
                CHECK(rel_l2_f32((const float *)bto.contents, tc, nst) < 1.0e-5);
            }
        }
        // eval32 tier (ns = 20, ne = 6)
        {
            const uint32_t ns32 = 20u, ne32 = 6u, nst32 = 8u;
            float n20[20 * 16], e20[6 * 20], t8[8], pv8[8], n08[8 * 20], xc8[8 * 20], tc8[8];
            memset(n20, 0, sizeof n20); memset(e20, 0, sizeof e20);
            for (uint32_t k = 0u; k < ns32; k++) {
                make_nasa7_const_cp(n20 + k * 16u, 0.028f, 3.6f, -15000.0f * (float)(k % 4u), 21.0f + 0.3f * (float)k, 0.0f);
                e20[(k % ne32) * ns32 + k] = 1.0f;
            }
            for (uint32_t s = 0u; s < nst32; s++) {
                t8[s] = 1500.0f + 50.0f * (float)s; pv8[s] = 101325.0f;
                for (uint32_t k = 0u; k < ns32; k++) n08[s * ns32 + k] = 0.2f;
            }
            bm_combust_equil_params pm32 = bm_combust_equil_params_default(nst32, ns32, ne32);
            CHECK(bm_cpu_combust_equil_f32(t8, pv8, n08, n20, e20, xc8, tc8, NULL, NULL, &pm32, NULL) == BM_OK);
            id<MTLBuffer> bt = make_shared_f32(dev, t8, nst32), bp = make_shared_f32(dev, pv8, nst32);
            id<MTLBuffer> bn0 = make_shared_f32(dev, n08, nst32 * ns32), bn = make_shared_f32(dev, n20, ns32 * 16u);
            id<MTLBuffer> bem = make_shared_f32(dev, e20, ne32 * ns32);
            id<MTLBuffer> bxo = make_shared_f32(dev, NULL, nst32 * ns32), bto = make_shared_f32(dev, NULL, nst32);
            CHECK(bm_gpu_combust_equil_f32(ctxs[1], cb0(bt), cb0(bp), cb0(bn0), cb0(bn), cb0(bem),
                                           cb0(bxo), cb0(bto), cbn(), cbn(), &pm32, NULL) == BM_OK);
            CHECK(rel_l2_f32((const float *)bxo.contents, xc8, nst32 * ns32) < 1.0e-5);
        }
    }

    // Pillar 4: Flame1D (PCR N=64 flamelet & premixed + gen N=300)
    {
        const uint32_t sizes[2] = {64u, 300u};
        for (int ti = 0; ti < 2; ti++) {
            const uint32_t F = 16u, N = sizes[ti], tot = F * N;
            float *yf = (float *)malloc(tot * 4u), *yo = (float *)malloc(tot * 4u);
            float *yp = (float *)malloc(tot * 4u), *tv = (float *)malloc(tot * 4u);
            float *yfc = (float *)malloc(tot * 4u), *yoc = (float *)malloc(tot * 4u);
            float *ypc = (float *)malloc(tot * 4u), *tc = (float *)malloc(tot * 4u);
            float *cfg = (float *)calloc(F * 16u, 4u), *stc = (float *)malloc(F * 8u * 4u);
            for (uint32_t f = 0u; f < F; f++) {
                float *cf = cfg + f * 16u;
                cf[0] = (ti == 0) ? (3.0f + 0.2f * (float)f) : 0.25f;
                cf[1] = 2.0e-4f; cf[2] = 3.0f; cf[3] = 3.0e6f; cf[4] = 1200.0f;
                cf[5] = 1.0e5f; cf[6] = 6000.0f; cf[7] = 1.0f;
                cf[8] = (ti == 0) ? 0.0f : 0.1f; cf[9] = 0.5f; cf[10] = 0.0f; cf[11] = 300.0f;
                cf[12] = 0.5f; cf[13] = 0.0f; cf[14] = 0.0f; cf[15] = 300.0f;
                for (uint32_t i = 0u; i < N; i++) {
                    float z = (float)i / (float)(N - 1u);
                    yf[f*N+i] = (ti == 0) ? (0.5f * z) : (0.1f * (1.0f - z));
                    yo[f*N+i] = 0.5f * (1.0f - z) + 0.05f;
                    yp[f*N+i] = 0.1f * z;
                    tv[f*N+i] = 300.0f + 900.0f * sinf(3.14159265f * z * (ti == 0 ? 1.0f : 0.5f));
                }
            }
            bm_combust_flame1d_params pm = bm_combust_flame1d_params_default(
                F, N, 16u, (ti == 0) ? 0.0f : 5.0e-4f, (ti == 0) ? 1.0e-3f : 2.0e-4f);
            pm.flame_mode = (ti == 0) ? BM_COMBUST_FLAME1D_FLAMELET : BM_COMBUST_FLAME1D_PREMIXED;
            CHECK(bm_cpu_combust_flame1d_f32(yf, yo, yp, tv, cfg, NULL, yfc, yoc, ypc, tc, stc, &pm, NULL) == BM_OK);
            id<MTLBuffer> bfi = make_shared_f32(dev, yf, tot), boi = make_shared_f32(dev, yo, tot);
            id<MTLBuffer> bpi = make_shared_f32(dev, yp, tot), bti = make_shared_f32(dev, tv, tot);
            id<MTLBuffer> bcf = make_shared_f32(dev, cfg, F * 16u);
            id<MTLBuffer> bfo = make_shared_f32(dev, NULL, tot), boo = make_shared_f32(dev, NULL, tot);
            id<MTLBuffer> bpo = make_shared_f32(dev, NULL, tot), bto = make_shared_f32(dev, NULL, tot);
            id<MTLBuffer> bst = make_shared_f32(dev, NULL, F * 8u);
            for (int m = 0; m < 4; m++) {
                CHECK(bm_gpu_combust_flame1d_f32(ctxs[m], cb0(bfi), cb0(boi), cb0(bpi), cb0(bti), cb0(bcf), cbn(),
                                                 cb0(bfo), cb0(boo), cb0(bpo), cb0(bto), cb0(bst), &pm, NULL) == BM_OK);
                CHECK(rel_l2_f32((const float *)bfo.contents, yfc, tot) < 1.0e-5);
                CHECK(rel_l2_f32((const float *)bto.contents, tc, tot) < 1.0e-5);
            }
            free(yf); free(yo); free(yp); free(tv); free(yfc); free(yoc); free(ypc); free(tc); free(cfg); free(stc);
        }
    }

    // Pillar 5: Detonation (TG-SRAM N=128 + Global fallback N=640)
    {
        const uint32_t sizes[2] = {128u, 640u};
        for (int ti = 0; ti < 2; ti++) {
            const uint32_t B = 8u, N = sizes[ti], tot = B * N;
            float *ri = (float *)malloc(tot * 4u), *ui = (float *)malloc(tot * 4u);
            float *pi = (float *)malloc(tot * 4u), *li = (float *)malloc(tot * 4u);
            float *rc_o = (float *)malloc(tot * 4u), *uc_o = (float *)malloc(tot * 4u);
            float *pc_o = (float *)malloc(tot * 4u), *lc_o = (float *)malloc(tot * 4u);
            float *cfg = (float *)calloc(B * 16u, 4u), *cjc = (float *)malloc(B * 16u * 4u);
            for (uint32_t b = 0u; b < B; b++) {
                float *cf = cfg + b * 16u;
                cf[0] = 1.4f; cf[1] = 2.0e6f; cf[2] = 287.0f; cf[3] = 2.0e6f;
                cf[4] = 8000.0f; cf[5] = 450.0f; cf[6] = 1.2f; cf[7] = 101325.0f;
                for (uint32_t i = 0u; i < N; i++) {
                    int hot = (i < 16u);
                    ri[b*N+i] = hot ? 2.4f : 1.2f; ui[b*N+i] = 0.0f;
                    pi[b*N+i] = hot ? 2.0e6f : 101325.0f; li[b*N+i] = hot ? 1.0f : 0.0f;
                }
            }
            bm_combust_detonation_params pm = bm_combust_detonation_params_default(B, N, 16u, 0.01f, 1.0e-6f);
            CHECK(bm_cpu_combust_detonation_f32(ri, ui, pi, li, cfg, rc_o, uc_o, pc_o, lc_o, cjc, &pm, NULL) == BM_OK);
            id<MTLBuffer> bri = make_shared_f32(dev, ri, tot), bui = make_shared_f32(dev, ui, tot);
            id<MTLBuffer> bpi = make_shared_f32(dev, pi, tot), bli = make_shared_f32(dev, li, tot);
            id<MTLBuffer> bcf = make_shared_f32(dev, cfg, B * 16u);
            id<MTLBuffer> bro = make_shared_f32(dev, NULL, tot), buo = make_shared_f32(dev, NULL, tot);
            id<MTLBuffer> bpo = make_shared_f32(dev, NULL, tot), blo = make_shared_f32(dev, NULL, tot);
            id<MTLBuffer> bcj = make_shared_f32(dev, NULL, B * 16u);
            for (int m = 0; m < 4; m++) {
                CHECK(bm_gpu_combust_detonation_f32(ctxs[m], cb0(bri), cb0(bui), cb0(bpi), cb0(bli), cb0(bcf),
                                                    cb0(bro), cb0(buo), cb0(bpo), cb0(blo), cb0(bcj), &pm, NULL) == BM_OK);
                CHECK(rel_l2_f32((const float *)bro.contents, rc_o, tot) < 1.0e-5);
                CHECK(rel_l2_f32((const float *)bpo.contents, pc_o, tot) < 1.0e-5);
                CHECK(rel_l2_f32((const float *)bcj.contents, cjc, B * 16u) < 1.0e-5);
            }
            free(ri); free(ui); free(pi); free(li); free(rc_o); free(uc_o); free(pc_o); free(lc_o); free(cfg); free(cjc);
        }
    }

    // Pillar 6: Spray + MOMIC Soot
    {
        const uint32_t nd = 64u;
        float di[64 * 8], gi[64 * 8], si[64 * 4], dc[64 * 8], sc_o[64 * 4];
        bm_combust_spray_params pm = bm_combust_spray_params_default(nd, 32u, 1.0e-4f);
        pm.beta_coag = 1.0e-15f; pm.k_nuc = 1.0e14f; pm.k_sg = 1.0e-3f; pm.k_ox = 2.0e-4f;
        for (uint32_t d = 0u; d < nd; d++) {
            float *dr = di + d*8u, *gr = gi + d*8u, *sr = si + d*4u;
            dr[0] = 0.0f; dr[1] = 0.0f; dr[2] = 15.0f + 0.1f * (float)d; dr[3] = -2.0f;
            dr[4] = 6.0e-5f + 5.0e-7f * (float)d; dr[5] = 315.0f; dr[6] = 0.0f; dr[7] = 0.0f;
            gr[0] = 3.0f; gr[1] = 1.0f; gr[2] = 950.0f; gr[3] = 101325.0f;
            gr[4] = 0.38f; gr[5] = 3.5e-5f; gr[6] = 0.01f; gr[7] = 1.0f;
            sr[0] = 5.0e16f; sr[1] = 5.0e-5f; sr[2] = 5.0e-25f; sr[3] = 0.0f;
        }
        CHECK(bm_cpu_combust_spray_f32(di, gi, si, dc, sc_o, &pm, NULL) == BM_OK);
        id<MTLBuffer> bdi = make_shared_f32(dev, di, nd * 8u), bgi = make_shared_f32(dev, gi, nd * 8u);
        id<MTLBuffer> bsi = make_shared_f32(dev, si, nd * 4u);
        id<MTLBuffer> bdo = make_shared_f32(dev, NULL, nd * 8u), bso = make_shared_f32(dev, NULL, nd * 4u);
        for (int m = 0; m < 4; m++) {
            CHECK(bm_gpu_combust_spray_f32(ctxs[m], cb0(bdi), cb0(bgi), cb0(bsi), cb0(bdo), cb0(bso), &pm, NULL) == BM_OK);
            CHECK(rel_l2_f32((const float *)bdo.contents, dc, nd * 8u) < 1.0e-5);
            CHECK(rel_l2_f32((const float *)bso.contents, sc_o, nd * 4u) < 1.0e-5);
        }
    }
}

// ---------------------------------------------------------------------------
// HW 2: check_range Before CPU Dispatch, 4-Mode Private Matrix,
//       NONFINITE > RANGE (info == NULL) on Private Buffers, FLT_MIN Parity
// ---------------------------------------------------------------------------

static void test_hw_validation_and_private(bm_gpu_combust *ctxs[4],
                                           id<MTLDevice> dev,
                                           id<MTLCommandQueue> q)
{
    printf("  [hw] check_range before CPU dispatch, 4-mode Private matrix, NONFINITE > RANGE (info==NULL), FLT_MIN parity...\n");
    float n7[6 * 16], rc[4 * 16], nf[24], nrv[24], tb[24], em[24];
    build_test_mech6(n7, rc, nf, nrv, tb, em);

    // 1. check_range before BM_COMBUST_CPU dispatch (undersized buffer & non-4B offset)
    {
        bm_combust_spray_params pm = bm_combust_spray_params_default(16u, 4u, 1e-4f);
        id<MTLBuffer> small = make_shared_f32(dev, NULL, 16u); // way too small for 16*8 floats
        id<MTLBuffer> ok = make_shared_f32(dev, NULL, 16u * 8u);
        CHECK(bm_gpu_combust_spray_f32(ctxs[0], cb0(small), cb0(ok), cbn(), cb0(ok), cbn(), &pm, NULL) == BM_ERR_ARG);
        CHECK(bm_gpu_combust_spray_f32(ctxs[0], cbo(ok, 2u), cb0(ok), cbn(), cb0(ok), cbn(), &pm, NULL) == BM_ERR_ARG);
    }

    // 2. 4-mode Private Matrix + NONFINITE > RANGE (info == NULL) across all 6 pillars
    {
        // Pillar 1 Kinetics on Private buffers
        float tv[4] = {1200, 1400, 1600, 1800}, pv[4] = {1e5f, 1e5f, 1e5f, 1e5f}, yv[24];
        for (int i = 0; i < 24; i++) yv[i] = 1.0f / 6.0f;
        bm_combust_kinetics_params pm = bm_combust_kinetics_params_default(4u, 6u, 4u);
        id<MTLBuffer> pt = make_private_copy(dev, q, tv, 4u), pp = make_private_copy(dev, q, pv, 4u);
        id<MTLBuffer> py = make_private_copy(dev, q, yv, 24u), pn7 = make_private_copy(dev, q, n7, 96u);
        id<MTLBuffer> prc = make_private_copy(dev, q, rc, 64u), pnf = make_private_copy(dev, q, nf, 24u);
        id<MTLBuffer> pnr = make_private_copy(dev, q, nrv, 24u), pom = make_private_copy(dev, q, NULL, 24u);
        CHECK(bm_gpu_combust_kinetics_f32(ctxs[0], cb0(pt), cb0(pp), cb0(py), cb0(pn7), cb0(prc), cb0(pnf), cb0(pnr), cbn(), cb0(pom), cbn(), cbn(), cbn(), &pm, NULL) == BM_ERR_ARG);
        CHECK(bm_gpu_combust_kinetics_f32(ctxs[2], cb0(pt), cb0(pp), cb0(py), cb0(pn7), cb0(prc), cb0(pnf), cb0(pnr), cbn(), cb0(pom), cbn(), cbn(), cbn(), &pm, NULL) == BM_ERR_ARG);
        CHECK(bm_gpu_combust_kinetics_f32(ctxs[1], cb0(pt), cb0(pp), cb0(py), cb0(pn7), cb0(prc), cb0(pnf), cb0(pnr), cbn(), cb0(pom), cbn(), cbn(), cbn(), &pm, NULL) == BM_OK);
        CHECK(bm_gpu_combust_kinetics_f32(ctxs[3], cb0(pt), cb0(pp), cb0(py), cb0(pn7), cb0(prc), cb0(pnf), cb0(pnr), cbn(), cb0(pom), cbn(), cbn(), cbn(), &pm, NULL) == BM_OK);
        float om_priv[24], om_cpu[24];
        read_private_f32(dev, q, pom, om_priv, 24u);
        CHECK(bm_cpu_combust_kinetics_f32(tv, pv, yv, n7, rc, nf, nrv, NULL, om_cpu, NULL, NULL, NULL, &pm, NULL) == BM_OK);
        CHECK(rel_l2_f32(om_priv, om_cpu, 24u) < 5e-5);

        // Private NONFINITE > RANGE (subnormal cell 0 + NaN cell 3, info == NULL!)
        tv[0] = 4.0e-39f;
        id<MTLBuffer> pt_sub = make_private_copy(dev, q, tv, 4u);
        CHECK(bm_gpu_combust_kinetics_f32(ctxs[1], cb0(pt_sub), cb0(pp), cb0(py), cb0(pn7), cb0(prc), cb0(pnf), cb0(pnr), cbn(), cb0(pom), cbn(), cbn(), cbn(), &pm, NULL) == BM_ERR_RANGE);
        tv[3] = NAN;
        id<MTLBuffer> pt_nan = make_private_copy(dev, q, tv, 4u);
        CHECK(bm_gpu_combust_kinetics_f32(ctxs[1], cb0(pt_nan), cb0(pp), cb0(py), cb0(pn7), cb0(prc), cb0(pnf), cb0(pnr), cbn(), cb0(pom), cbn(), cbn(), cbn(), &pm, NULL) == BM_ERR_NONFINITE);
        // Table RANGE + cell NONFINITE on Private -> NONFINITE wins!
        float n7_bad[96]; memcpy(n7_bad, n7, sizeof n7_bad); n7_bad[0] = -1.0f;
        id<MTLBuffer> pn7_bad = make_private_copy(dev, q, n7_bad, 96u);
        CHECK(bm_gpu_combust_kinetics_f32(ctxs[1], cb0(pt_nan), cb0(pp), cb0(py), cb0(pn7_bad), cb0(prc), cb0(pnf), cb0(pnr), cbn(), cb0(pom), cbn(), cbn(), cbn(), &pm, NULL) == BM_ERR_NONFINITE);
        // Pillar 2 Ignite Private NONFINITE > RANGE
        bm_combust_ignite_params pig = bm_combust_ignite_params_default(4u, 6u, 4u, 4u, 1e-6f);
        id<MTLBuffer> pyo = make_private_copy(dev, q, NULL, 24u), pto = make_private_copy(dev, q, NULL, 4u), ppo = make_private_copy(dev, q, NULL, 4u);
        CHECK(bm_gpu_combust_ignite_f32(ctxs[1], cb0(pt_sub), cb0(pp), cb0(py), cb0(pn7), cb0(prc), cb0(pnf), cb0(pnr), cbn(), cb0(pyo), cb0(pto), cb0(ppo), cbn(), &pig, NULL) == BM_ERR_RANGE);
        CHECK(bm_gpu_combust_ignite_f32(ctxs[1], cb0(pt_nan), cb0(pp), cb0(py), cb0(pn7_bad), cb0(prc), cb0(pnf), cb0(pnr), cbn(), cb0(pyo), cb0(pto), cb0(ppo), cbn(), &pig, NULL) == BM_ERR_NONFINITE);
        // Pillar 3 Equil Private NONFINITE > RANGE
        bm_combust_equil_params peq = bm_combust_equil_params_default(4u, 6u, 4u);
        id<MTLBuffer> pem = make_private_copy(dev, q, em, 24u);
        CHECK(bm_gpu_combust_equil_f32(ctxs[1], cb0(pt_sub), cb0(pp), cb0(py), cb0(pn7), cb0(pem), cb0(pyo), cb0(pto), cbn(), cbn(), &peq, NULL) == BM_ERR_RANGE);
        CHECK(bm_gpu_combust_equil_f32(ctxs[1], cb0(pt_nan), cb0(pp), cb0(py), cb0(pn7_bad), cb0(pem), cb0(pyo), cb0(pto), cbn(), cbn(), &peq, NULL) == BM_ERR_NONFINITE);
        // Pillar 4 Flame1D Private single-thread NaN zero-deadlock & NONFINITE > RANGE
        {
            float arr[16], cfg[16];
            memset(cfg, 0, sizeof cfg);
            cfg[0] = 2.0f; cfg[1] = 1.0f; cfg[2] = 3.0f; cfg[3] = 1e6f; cfg[4] = 1200.0f; cfg[7] = 1.0f;
            cfg[9] = 0.5f; cfg[11] = 300.0f; cfg[12] = 0.5f; cfg[15] = 300.0f;
            for (int i = 0; i < 16; i++) arr[i] = 0.2f;
            float tf[16]; for (int i = 0; i < 16; i++) tf[i] = 400.0f;
            tf[0] = 4.0e-39f; // subnormal RANGE
            bm_combust_flame1d_params pfl = bm_combust_flame1d_params_default(1u, 16u, 4u, 0.0f, 1e-4f);
            id<MTLBuffer> pa = make_private_copy(dev, q, arr, 16u), pcf = make_private_copy(dev, q, cfg, 16u);
            id<MTLBuffer> ptf_r = make_private_copy(dev, q, tf, 16u);
            id<MTLBuffer> po0 = make_private_copy(dev, q, NULL, 16u), po1 = make_private_copy(dev, q, NULL, 16u);
            id<MTLBuffer> po2 = make_private_copy(dev, q, NULL, 16u), po3 = make_private_copy(dev, q, NULL, 16u);
            CHECK(bm_gpu_combust_flame1d_f32(ctxs[1], cb0(pa), cb0(pa), cb0(pa), cb0(ptf_r), cb0(pcf), cbn(), cb0(po0), cb0(po1), cb0(po2), cb0(po3), cbn(), &pfl, NULL) == BM_ERR_RANGE);
            tf[15] = NAN;
            id<MTLBuffer> ptf_n = make_private_copy(dev, q, tf, 16u);
            CHECK(bm_gpu_combust_flame1d_f32(ctxs[1], cb0(pa), cb0(pa), cb0(pa), cb0(ptf_n), cb0(pcf), cbn(), cb0(po0), cb0(po1), cb0(po2), cb0(po3), cbn(), &pfl, NULL) == BM_ERR_NONFINITE);
        }
        // Pillar 5 Detonation Private NONFINITE > RANGE
        {
            float rv[16], uv[16], pv2[16], lv[16], cfg[16];
            memset(cfg, 0, sizeof cfg);
            cfg[0] = 1.4f; cfg[1] = 1e6f; cfg[2] = 287.0f; cfg[6] = 1.2f; cfg[7] = 1e5f;
            for (int i = 0; i < 16; i++) { rv[i] = 1.2f; uv[i] = 0.0f; pv2[i] = 1e5f; lv[i] = 0.0f; }
            rv[0] = 4.0e-39f;
            bm_combust_detonation_params pd = bm_combust_detonation_params_default(1u, 16u, 4u, 0.01f, 1e-6f);
            id<MTLBuffer> pr_r = make_private_copy(dev, q, rv, 16u), pu = make_private_copy(dev, q, uv, 16u);
            id<MTLBuffer> pp2 = make_private_copy(dev, q, pv2, 16u), pl = make_private_copy(dev, q, lv, 16u);
            id<MTLBuffer> pcf = make_private_copy(dev, q, cfg, 16u);
            id<MTLBuffer> po0 = make_private_copy(dev, q, NULL, 16u), po1 = make_private_copy(dev, q, NULL, 16u);
            id<MTLBuffer> po2 = make_private_copy(dev, q, NULL, 16u), po3 = make_private_copy(dev, q, NULL, 16u);
            CHECK(bm_gpu_combust_detonation_f32(ctxs[1], cb0(pr_r), cb0(pu), cb0(pp2), cb0(pl), cb0(pcf), cb0(po0), cb0(po1), cb0(po2), cb0(po3), cbn(), &pd, NULL) == BM_ERR_RANGE);
            rv[15] = INFINITY;
            id<MTLBuffer> pr_n = make_private_copy(dev, q, rv, 16u);
            CHECK(bm_gpu_combust_detonation_f32(ctxs[1], cb0(pr_n), cb0(pu), cb0(pp2), cb0(pl), cb0(pcf), cb0(po0), cb0(po1), cb0(po2), cb0(po3), cbn(), &pd, NULL) == BM_ERR_NONFINITE);
        }
        // Pillar 6 Spray Private NONFINITE > RANGE
        {
            float di[16], gi[16];
            for (int d = 0; d < 2; d++) {
                di[d*8+0]=0; di[d*8+1]=0; di[d*8+2]=5; di[d*8+3]=0; di[d*8+4]=5e-5f; di[d*8+5]=320; di[d*8+6]=0; di[d*8+7]=0;
                gi[d*8+0]=2; gi[d*8+1]=0; gi[d*8+2]=800; gi[d*8+3]=1e5f; gi[d*8+4]=0.4f; gi[d*8+5]=3e-5f; gi[d*8+6]=0; gi[d*8+7]=0;
            }
            di[5] = 4.0e-39f; // subnormal Td -> RANGE
            bm_combust_spray_params ps = bm_combust_spray_params_default(2u, 4u, 1e-4f);
            id<MTLBuffer> pdr = make_private_copy(dev, q, di, 16u), pg = make_private_copy(dev, q, gi, 16u), pdo = make_private_copy(dev, q, NULL, 16u);
            CHECK(bm_gpu_combust_spray_f32(ctxs[1], cb0(pdr), cb0(pg), cbn(), cb0(pdo), cbn(), &ps, NULL) == BM_ERR_RANGE);
            di[8 + 5] = NAN;
            id<MTLBuffer> pdn = make_private_copy(dev, q, di, 16u);
            CHECK(bm_gpu_combust_spray_f32(ctxs[1], cb0(pdn), cb0(pg), cbn(), cb0(pdo), cbn(), &ps, NULL) == BM_ERR_NONFINITE);
        }
    }
}

// ---------------------------------------------------------------------------
// HW 3: Single-CB Chaining of All 6 _encode APIs at off4=4u + 0xA5 Canaries
//       + Pre-Encoder Atomicity + GPU-Producer Async Safety + 8 In-Flight CBs
// ---------------------------------------------------------------------------

static void test_hw_single_cb_encode_and_inflight(bm_gpu_combust *ctx,
                                                  id<MTLDevice> dev,
                                                  id<MTLCommandQueue> q)
{
    printf("  [hw] single-CB 6-_encode chain at off4=4u + 0xA5 canaries + GPU-producer async safety + 8 in-flight CBs...\n");
    const size_t off4 = 4u, sum_b = BM_COMBUST_SUMMARY_WORDS * 4u;
    float n7[6 * 16], rc[4 * 16], nf[24], nrv[24], tb[24], em[24];
    build_test_mech6(n7, rc, nf, nrv, tb, em);

    const uint32_t nc = 8u, ns = 6u, nr = 4u, ne = 4u, nf1 = 2u, nx = 16u;
    float tv[8], pv[8], yv[48], n0[48];
    for (uint32_t i = 0u; i < nc; i++) {
        tv[i] = 1300.0f + 20.0f * (float)i; pv[i] = 101325.0f;
        float yr[6] = {0.03f, 0.22f, 0.05f, 0.10f, 0.05f, 0.55f};
        float nr0[6] = {1.0f, 0.75f, 0.1f, 0.5f, 0.05f, 2.0f};
        for (uint32_t k = 0u; k < ns; k++) { yv[i*ns+k] = yr[k]; n0[i*ns+k] = nr0[k]; }
    }
    float fl_yf[32], fl_yo[32], fl_yp[32], fl_t[32], fl_cfg[32];
    memset(fl_cfg, 0, sizeof fl_cfg);
    for (uint32_t f = 0u; f < nf1; f++) {
        fl_cfg[f*16+0]=2.0f; fl_cfg[f*16+1]=1.0f; fl_cfg[f*16+2]=3.0f; fl_cfg[f*16+3]=2e6f;
        fl_cfg[f*16+4]=1200.0f; fl_cfg[f*16+5]=1e4f; fl_cfg[f*16+6]=5000.0f; fl_cfg[f*16+7]=1.0f;
        fl_cfg[f*16+9]=0.5f; fl_cfg[f*16+11]=300.0f; fl_cfg[f*16+12]=0.5f; fl_cfg[f*16+15]=300.0f;
        for (uint32_t i = 0u; i < nx; i++) {
            float z = (float)i / (float)(nx - 1u);
            fl_yf[f*nx+i] = 0.5f * z; fl_yo[f*nx+i] = 0.5f * (1.0f - z);
            fl_yp[f*nx+i] = 0.0f; fl_t[f*nx+i] = 300.0f + 800.0f * sinf(3.14159265f * z);
        }
    }
    float dt_r[32], dt_u[32], dt_p[32], dt_l[32], dt_cfg[32];
    memset(dt_cfg, 0, sizeof dt_cfg);
    for (uint32_t b = 0u; b < nf1; b++) {
        dt_cfg[b*16+0]=1.4f; dt_cfg[b*16+1]=2e6f; dt_cfg[b*16+2]=287.0f; dt_cfg[b*16+3]=1e6f;
        dt_cfg[b*16+4]=8000.0f; dt_cfg[b*16+5]=450.0f; dt_cfg[b*16+6]=1.2f; dt_cfg[b*16+7]=1e5f;
        for (uint32_t i = 0u; i < nx; i++) {
            dt_r[b*nx+i] = (i < 4u) ? 2.0f : 1.2f; dt_u[b*nx+i] = 0.0f;
            dt_p[b*nx+i] = (i < 4u) ? 1.5e6f : 1e5f; dt_l[b*nx+i] = (i < 4u) ? 1.0f : 0.0f;
        }
    }
    float sp_d[64], sp_g[64];
    for (uint32_t d = 0u; d < nc; d++) {
        sp_d[d*8+0]=0; sp_d[d*8+1]=0; sp_d[d*8+2]=10; sp_d[d*8+3]=0; sp_d[d*8+4]=6e-5f; sp_d[d*8+5]=320; sp_d[d*8+6]=0; sp_d[d*8+7]=0;
        sp_g[d*8+0]=2; sp_g[d*8+1]=0; sp_g[d*8+2]=850; sp_g[d*8+3]=1e5f; sp_g[d*8+4]=0.4f; sp_g[d*8+5]=3e-5f; sp_g[d*8+6]=0; sp_g[d*8+7]=0;
    }

    bm_combust_kinetics_params pm_k = bm_combust_kinetics_params_default(nc, ns, nr);
    bm_combust_ignite_params pm_i = bm_combust_ignite_params_default(nc, ns, nr, 8u, 1e-6f);
    bm_combust_equil_params pm_e = bm_combust_equil_params_default(nc, ns, ne);
    bm_combust_flame1d_params pm_f = bm_combust_flame1d_params_default(nf1, nx, 8u, 0.0f, 1e-3f);
    bm_combust_detonation_params pm_d = bm_combust_detonation_params_default(nf1, nx, 8u, 0.01f, 1e-6f);
    bm_combust_spray_params pm_s = bm_combust_spray_params_default(nc, 8u, 1e-4f);

    float rk[48], ri_y[48], ri_t[8], ri_p[8], re_x[48], re_t[8], rf_t[32], rd_p[32], rs_d[64], tmpA[32], tmpB[32], tmpC[32];
    CHECK(bm_cpu_combust_kinetics_f32(tv, pv, yv, n7, rc, nf, nrv, tb, rk, NULL, NULL, NULL, &pm_k, NULL) == BM_OK);
    CHECK(bm_cpu_combust_ignite_f32(tv, pv, yv, n7, rc, nf, nrv, tb, ri_y, ri_t, ri_p, NULL, &pm_i, NULL) == BM_OK);
    CHECK(bm_cpu_combust_equil_f32(tv, pv, n0, n7, em, re_x, re_t, NULL, NULL, &pm_e, NULL) == BM_OK);
    CHECK(bm_cpu_combust_flame1d_f32(fl_yf, fl_yo, fl_yp, fl_t, fl_cfg, NULL, tmpA, tmpB, tmpC, rf_t, NULL, &pm_f, NULL) == BM_OK);
    CHECK(bm_cpu_combust_detonation_f32(dt_r, dt_u, dt_p, dt_l, dt_cfg, tmpA, tmpB, rd_p, tmpC, NULL, &pm_d, NULL) == BM_OK);
    CHECK(bm_cpu_combust_spray_f32(sp_d, sp_g, NULL, rs_d, NULL, &pm_s, NULL) == BM_OK);

    // Input buffers
    id<MTLBuffer> bt = make_shared_f32(dev, tv, nc), bp = make_shared_f32(dev, pv, nc);
    id<MTLBuffer> by = make_shared_f32(dev, yv, 48u), bn0 = make_shared_f32(dev, n0, 48u);
    id<MTLBuffer> bn7 = make_shared_f32(dev, n7, 96u), brc = make_shared_f32(dev, rc, 64u);
    id<MTLBuffer> bnf = make_shared_f32(dev, nf, 24u), bnr = make_shared_f32(dev, nrv, 24u);
    id<MTLBuffer> btb = make_shared_f32(dev, tb, 24u), bem = make_shared_f32(dev, em, 24u);
    id<MTLBuffer> bfy = make_shared_f32(dev, fl_yf, 32u), bfo_i = make_shared_f32(dev, fl_yo, 32u);
    id<MTLBuffer> bfp = make_shared_f32(dev, fl_yp, 32u), bft = make_shared_f32(dev, fl_t, 32u), bfc = make_shared_f32(dev, fl_cfg, 32u);
    id<MTLBuffer> bdr = make_shared_f32(dev, dt_r, 32u), bdu = make_shared_f32(dev, dt_u, 32u);
    id<MTLBuffer> bdp = make_shared_f32(dev, dt_p, 32u), bdl = make_shared_f32(dev, dt_l, 32u), bdc = make_shared_f32(dev, dt_cfg, 32u);
    id<MTLBuffer> bsd = make_shared_f32(dev, sp_d, 64u), bsg = make_shared_f32(dev, sp_g, 64u);

    // Output + summary canary buffers at off4 = 4u
    id<MTLBuffer> ok = make_canary_buf(dev, 48u * 4u), sk = make_canary_buf(dev, sum_b);
    id<MTLBuffer> oiy = make_canary_buf(dev, 48u * 4u), oit = make_canary_buf(dev, 8u * 4u), oip = make_canary_buf(dev, 8u * 4u), si = make_canary_buf(dev, sum_b);
    id<MTLBuffer> oex = make_canary_buf(dev, 48u * 4u), oet = make_canary_buf(dev, 8u * 4u), se = make_canary_buf(dev, sum_b);
    id<MTLBuffer> of0 = make_canary_buf(dev, 32u * 4u), of1 = make_canary_buf(dev, 32u * 4u), of2 = make_canary_buf(dev, 32u * 4u), of3 = make_canary_buf(dev, 32u * 4u), sf = make_canary_buf(dev, sum_b);
    id<MTLBuffer> od0 = make_canary_buf(dev, 32u * 4u), od1 = make_canary_buf(dev, 32u * 4u), od2 = make_canary_buf(dev, 32u * 4u), od3 = make_canary_buf(dev, 32u * 4u), sd = make_canary_buf(dev, sum_b);
    id<MTLBuffer> osd = make_canary_buf(dev, 64u * 4u), ss = make_canary_buf(dev, sum_b);

    id<MTLCommandBuffer> cb = [q commandBuffer];
    CHECK(bm_gpu_combust_kinetics_f32_encode(ctx, (__bridge void *)cb, cb0(bt), cb0(bp), cb0(by), cb0(bn7), cb0(brc), cb0(bnf), cb0(bnr), cb0(btb), cbo(ok, off4), cbn(), cbn(), cbn(), cbo(sk, off4), &pm_k) == BM_OK);
    CHECK(bm_gpu_combust_ignite_f32_encode(ctx, (__bridge void *)cb, cb0(bt), cb0(bp), cb0(by), cb0(bn7), cb0(brc), cb0(bnf), cb0(bnr), cb0(btb), cbo(oiy, off4), cbo(oit, off4), cbo(oip, off4), cbn(), cbo(si, off4), &pm_i) == BM_OK);
    CHECK(bm_gpu_combust_equil_f32_encode(ctx, (__bridge void *)cb, cb0(bt), cb0(bp), cb0(bn0), cb0(bn7), cb0(bem), cbo(oex, off4), cbo(oet, off4), cbn(), cbn(), cbo(se, off4), &pm_e) == BM_OK);
    CHECK(bm_gpu_combust_flame1d_f32_encode(ctx, (__bridge void *)cb, cb0(bfy), cb0(bfo_i), cb0(bfp), cb0(bft), cb0(bfc), cbn(), cbo(of0, off4), cbo(of1, off4), cbo(of2, off4), cbo(of3, off4), cbn(), cbo(sf, off4), &pm_f) == BM_OK);
    CHECK(bm_gpu_combust_detonation_f32_encode(ctx, (__bridge void *)cb, cb0(bdr), cb0(bdu), cb0(bdp), cb0(bdl), cb0(bdc), cbo(od0, off4), cbo(od1, off4), cbo(od2, off4), cbo(od3, off4), cbn(), cbo(sd, off4), &pm_d) == BM_OK);
    CHECK(bm_gpu_combust_spray_f32_encode(ctx, (__bridge void *)cb, cb0(bsd), cb0(bsg), cbn(), cbo(osd, off4), cbn(), cbo(ss, off4), &pm_s) == BM_OK);
    [cb commit];
    [cb waitUntilCompleted];
    CHECK(cb.status == MTLCommandBufferStatusCompleted);

    check_canaries(ok, 48u * 4u); check_canaries(sk, sum_b);
    check_canaries(oiy, 48u * 4u); check_canaries(oit, 8u * 4u); check_canaries(oip, 8u * 4u); check_canaries(si, sum_b);
    check_canaries(oex, 48u * 4u); check_canaries(oet, 8u * 4u); check_canaries(se, sum_b);
    check_canaries(of0, 32u * 4u); check_canaries(of3, 32u * 4u); check_canaries(sf, sum_b);
    check_canaries(od0, 32u * 4u); check_canaries(od2, 32u * 4u); check_canaries(sd, sum_b);
    check_canaries(osd, 64u * 4u); check_canaries(ss, sum_b);

    CHECK(rel_l2_f32((const float *)((const uint8_t *)ok.contents + off4), rk, 48u) < 1e-5);
    CHECK(rel_l2_f32((const float *)((const uint8_t *)oiy.contents + off4), ri_y, 48u) < 1e-4);
    CHECK(rel_l2_f32((const float *)((const uint8_t *)oex.contents + off4), re_x, 48u) < 1e-5);
    CHECK(rel_l2_f32((const float *)((const uint8_t *)of3.contents + off4), rf_t, 32u) < 1e-5);
    CHECK(rel_l2_f32((const float *)((const uint8_t *)od2.contents + off4), rd_p, 32u) < 1e-5);
    CHECK(rel_l2_f32((const float *)((const uint8_t *)osd.contents + off4), rs_d, 64u) < 1e-5);

    const uint32_t *sm_arr[6] = {
        (const uint32_t *)((const uint8_t *)sk.contents + off4),
        (const uint32_t *)((const uint8_t *)si.contents + off4),
        (const uint32_t *)((const uint8_t *)se.contents + off4),
        (const uint32_t *)((const uint8_t *)sf.contents + off4),
        (const uint32_t *)((const uint8_t *)sd.contents + off4),
        (const uint32_t *)((const uint8_t *)ss.contents + off4),
    };
    for (int i = 0; i < 6; i++) CHECK(sm_arr[i][11] == 0u);

    // GPU-producer async _encode safety: CPU-poison shared input with NaNs,
    // let GPU blit valid values into it earlier in the SAME command buffer,
    // then run _encode -> proves _encode NEVER CPU-peeks shared input buffers!
    {
        float nan_buf[8];
        for (int i = 0; i < 8; i++) nan_buf[i] = NAN;
        id<MTLBuffer> bt_dyn = make_shared_f32(dev, nan_buf, nc);
        id<MTLBuffer> ok_dyn = make_shared_f32(dev, NULL, 48u);
        id<MTLBuffer> sk_dyn = make_shared_f32(dev, NULL, BM_COMBUST_SUMMARY_WORDS);
        id<MTLCommandBuffer> cb_prod = [q commandBuffer];
        // Pre-encoder atomicity: bad arg leaves cb_prod clean
        CHECK(bm_gpu_combust_kinetics_f32_encode(ctx, (__bridge void *)cb_prod, cbo(bt_dyn, 2u), cb0(bp), cb0(by), cb0(bn7), cb0(brc), cb0(bnf), cb0(bnr), cb0(btb), cb0(ok_dyn), cbn(), cbn(), cbn(), cbn(), &pm_k) == BM_ERR_ARG);
        id<MTLBlitCommandEncoder> bl = [cb_prod blitCommandEncoder];
        [bl copyFromBuffer:bt sourceOffset:0 toBuffer:bt_dyn destinationOffset:0 size:nc * 4u];
        [bl endEncoding];
        CHECK(bm_gpu_combust_kinetics_f32_encode(ctx, (__bridge void *)cb_prod, cb0(bt_dyn), cb0(bp), cb0(by), cb0(bn7), cb0(brc), cb0(bnf), cb0(bnr), cb0(btb), cb0(ok_dyn), cbn(), cbn(), cbn(), cb0(sk_dyn), &pm_k) == BM_OK);
        [cb_prod commit];
        [cb_prod waitUntilCompleted];
        CHECK(cb_prod.status == MTLCommandBufferStatusCompleted);
        CHECK(((const uint32_t *)sk_dyn.contents)[11] == 0u);
        CHECK(rel_l2_f32((const float *)ok_dyn.contents, rk, 48u) < 1e-5);
    }

    // 8 concurrent in-flight CBs submitted back-to-back
    {
        id<MTLCommandBuffer> cbs[8];
        id<MTLBuffer> outs[8];
        for (int k = 0; k < 8; k++) {
            outs[k] = make_shared_f32(dev, NULL, 64u);
            cbs[k] = [q commandBuffer];
            CHECK(bm_gpu_combust_spray_f32_encode(ctx, (__bridge void *)cbs[k], cb0(bsd), cb0(bsg), cbn(), cb0(outs[k]), cbn(), cbn(), &pm_s) == BM_OK);
            [cbs[k] commit];
        }
        for (int k = 0; k < 8; k++) {
            [cbs[k] waitUntilCompleted];
            CHECK(cbs[k].status == MTLCommandBufferStatusCompleted);
            CHECK(rel_l2_f32((const float *)outs[k].contents, rs_d, 64u) < 1e-5);
        }
    }
}

// ---------------------------------------------------------------------------
// HW 4: Extreme HETERO Splits (0.01/0.50/0.99), Unaligned Fallback,
//       set_split Validation, and 66-Call Steady info==NULL Recalibration
// ---------------------------------------------------------------------------

static void test_hw_hetero_splits_and_recal(bm_gpu_combust *ctx_het,
                                            id<MTLDevice> dev)
{
    printf("  [hw] HETERO 0.01/0.50/0.99 splits, unaligned fallback, and 66-call steady info==NULL recalibration...\n");
    CHECK(bm_gpu_combust_set_split(NULL, 0.5f) == BM_ERR_ARG);
    CHECK(bm_gpu_combust_set_split(ctx_het, NAN) == BM_ERR_NONFINITE);
    CHECK(bm_gpu_combust_set_split(ctx_het, INFINITY) == BM_ERR_NONFINITE);
    CHECK(bm_gpu_combust_set_split(ctx_het, -0.01f) == BM_ERR_RANGE);
    CHECK(bm_gpu_combust_set_split(ctx_het, 1.0f) == BM_ERR_RANGE);
    CHECK(bm_gpu_combust_set_split(ctx_het, 0.0f) == BM_OK);

    const float splits[3] = {0.01f, 0.50f, 0.99f};
    const uint32_t nd = 128u;
    float *di = (float *)malloc(nd * 8u * 4u), *gi = (float *)malloc(nd * 8u * 4u), *dc = (float *)malloc(nd * 8u * 4u);
    for (uint32_t d = 0u; d < nd; d++) {
        di[d*8+0]=0; di[d*8+1]=0; di[d*8+2]=12; di[d*8+3]=0; di[d*8+4]=6e-5f; di[d*8+5]=320; di[d*8+6]=0; di[d*8+7]=0;
        gi[d*8+0]=2; gi[d*8+1]=0; gi[d*8+2]=900; gi[d*8+3]=1e5f; gi[d*8+4]=0.4f; gi[d*8+5]=3e-5f; gi[d*8+6]=0; gi[d*8+7]=0;
    }
    bm_combust_spray_params pm = bm_combust_spray_params_default(nd, 16u, 1e-4f);
    CHECK(bm_cpu_combust_spray_f32(di, gi, NULL, dc, NULL, &pm, NULL) == BM_OK);
    id<MTLBuffer> bdi = make_shared_f32(dev, di, nd * 8u), bgi = make_shared_f32(dev, gi, nd * 8u);
    id<MTLBuffer> bdo = make_shared_f32(dev, NULL, nd * 8u);

    for (int s = 0; s < 3; s++) {
        CHECK(bm_gpu_combust_set_split(ctx_het, splits[s]) == BM_OK);
        bm_combust_info info = {0};
        CHECK(bm_gpu_combust_spray_f32(ctx_het, cb0(bdi), cb0(bgi), cbn(), cb0(bdo), cbn(), &pm, &info) == BM_OK);
        CHECK(rel_l2_f32((const float *)bdo.contents, dc, nd * 8u) < 1e-5);
    }
    // Unaligned fallback (nd = 3, item_bytes = 32 => align step 4 > 3 => falls back cleanly)
    bm_combust_spray_params pu = bm_combust_spray_params_default(3u, 16u, 1e-4f);
    float d3[24];
    CHECK(bm_cpu_combust_spray_f32(di, gi, NULL, d3, NULL, &pu, NULL) == BM_OK);
    CHECK(bm_gpu_combust_set_split(ctx_het, 0.5f) == BM_OK);
    CHECK(bm_gpu_combust_spray_f32(ctx_het, cb0(bdi), cb0(bgi), cbn(), cb0(bdo), cbn(), &pu, NULL) == BM_OK);
    CHECK(rel_l2_f32((const float *)bdo.contents, d3, 24u) < 1e-5);

    // 66-call steady info == NULL recalibration
    CHECK(bm_gpu_combust_set_split(ctx_het, 0.0f) == BM_OK);
    for (uint32_t k = 0u; k < 66u; k++) {
        CHECK(bm_gpu_combust_spray_f32(ctx_het, cb0(bdi), cb0(bgi), cbn(), cb0(bdo), cbn(), &pm, NULL) == BM_OK);
    }
    CHECK(rel_l2_f32((const float *)bdo.contents, dc, nd * 8u) < 1e-5);
    free(di); free(gi); free(dc);
}

// ---------------------------------------------------------------------------
// HW 5: 4-Caller Shared-Handle GPU / HETERO / _encode / set_split TSan Stress
// ---------------------------------------------------------------------------

typedef struct hw_stress_ctx {
    bm_gpu_combust *ctx_het;
    id<MTLDevice> dev;
    id<MTLCommandQueue> q;
    uint32_t tid;
} hw_stress_ctx;

static void *hw_stress_worker(void *arg)
{
    @autoreleasepool {
        hw_stress_ctx *sc = (hw_stress_ctx *)arg;
        const uint32_t nd = 32u;
        float di[32 * 8], gi[32 * 8];
        for (uint32_t d = 0u; d < nd; d++) {
            di[d*8+0]=0; di[d*8+1]=0; di[d*8+2]=12; di[d*8+3]=0; di[d*8+4]=6e-5f; di[d*8+5]=320; di[d*8+6]=0; di[d*8+7]=0;
            gi[d*8+0]=2; gi[d*8+1]=0; gi[d*8+2]=900; gi[d*8+3]=1e5f; gi[d*8+4]=0.4f; gi[d*8+5]=3e-5f; gi[d*8+6]=0; gi[d*8+7]=0;
        }
        id<MTLBuffer> bdi = make_shared_f32(sc->dev, di, nd * 8u);
        id<MTLBuffer> bgi = make_shared_f32(sc->dev, gi, nd * 8u);
        id<MTLBuffer> bdo = make_shared_f32(sc->dev, NULL, nd * 8u);
        bm_combust_spray_params pm = bm_combust_spray_params_default(nd, 8u, 1e-4f);
        for (int it = 0; it < 4; it++) {
            if (sc->tid == 0u || sc->tid == 1u) {
                CHECK(bm_gpu_combust_spray_f32(sc->ctx_het, cb0(bdi), cb0(bgi), cbn(), cb0(bdo), cbn(), &pm, NULL) == BM_OK);
            } else if (sc->tid == 2u) {
                id<MTLCommandBuffer> cb = [sc->q commandBuffer];
                CHECK(bm_gpu_combust_spray_f32_encode(sc->ctx_het, (__bridge void *)cb, cb0(bdi), cb0(bgi), cbn(), cb0(bdo), cbn(), cbn(), &pm) == BM_OK);
                [cb commit];
                [cb waitUntilCompleted];
                CHECK(cb.status == MTLCommandBufferStatusCompleted);
            } else {
                CHECK(bm_gpu_combust_set_split(sc->ctx_het, (it & 1) ? 0.5f : 0.0f) == BM_OK);
                CHECK(bm_gpu_combust_spray_f32(sc->ctx_het, cb0(bdi), cb0(bgi), cbn(), cb0(bdo), cbn(), &pm, NULL) == BM_OK);
            }
        }
    }
    return NULL;
}

static void test_hw_concurrency_tsan(bm_gpu_combust *ctx_het, id<MTLDevice> dev,
                                     id<MTLCommandQueue> q)
{
    printf("  [hw] 4-caller shared-handle GPU/HETERO/_encode/set_split TSan stress...\n");
    pthread_t th[4];
    hw_stress_ctx args[4];
    for (uint32_t i = 0u; i < 4u; i++) {
        args[i].ctx_het = ctx_het; args[i].dev = dev; args[i].q = q; args[i].tid = i;
        pthread_create(&th[i], NULL, hw_stress_worker, &args[i]);
    }
    for (uint32_t i = 0u; i < 4u; i++) pthread_join(th[i], NULL);
    CHECK(bm_gpu_combust_set_split(ctx_het, 0.0f) == BM_OK);
}

static void test_cpu_audit_hardening(void)
{
    printf("  [cpu] audit hardening: NEON exp/log overflow, neg_lnkc clamp parity, MOMIC NaN propagation...\n");
    // 1. Arrhenius overflow (exp(>88.7)) must return BM_ERR_NONFINITE identically
    //    on NEON (n_cells=8, all_sparse) and scalar (sp_thermo_out != NULL) paths.
    {
        float n7[6 * 16], rc[4 * 16], nf[24], nrv[24], tb[24], em[24];
        build_test_mech6(n7, rc, nf, nrv, tb, em);
        rc[0] = 1.0e20f; rc[1] = 15.0f; rc[2] = 0.0f; // b*lnT > 100 -> exp overflows
        float tv[8], pv[8], yv[48], om[48], sp[48 * 4];
        for (uint32_t c = 0u; c < 8u; c++) {
            tv[c] = 1500.0f; pv[c] = 101325.0f;
            float yr[6] = {0.1f, 0.2f, 0.1f, 0.1f, 0.1f, 0.4f};
            for (uint32_t k = 0u; k < 6u; k++) yv[c * 6u + k] = yr[k];
        }
        bm_combust_kinetics_params pm = bm_combust_kinetics_params_default(8u, 6u, 4u);
        pm.threads = 1u;
        CHECK(bm_cpu_combust_kinetics_f32(tv, pv, yv, n7, rc, nf, nrv, tb, om, NULL, NULL, NULL, &pm, NULL) == BM_ERR_NONFINITE);
        CHECK(bm_cpu_combust_kinetics_f32(tv, pv, yv, n7, rc, nf, nrv, tb, om, NULL, sp, NULL, &pm, NULL) == BM_ERR_NONFINITE);
    }
    // 2. Large |dg| reversible reaction: NEON vs scalar must match via shared [-80, 80] clamp
    {
        float n7[6 * 16], rc[4 * 16], nf[24], nrv[24], tb[24], em[24];
        build_test_mech6(n7, rc, nf, nrv, tb, em);
        // Push species 2 enthalpy far up so dg > 100 -> exercises [-80, 80] clamp
        n7[2 * 16 + 7] = 2.0e5f; n7[2 * 16 + 14] = 2.0e5f;
        rc[0] = 1.0e-10f; rc[1] = 0.0f; rc[2] = 0.0f; // finite kf * exp(80)
        float tv[8], pv[8], yv[48], om_neon[48], om_scal[48], sp[48 * 4];
        for (uint32_t c = 0u; c < 8u; c++) {
            tv[c] = 1200.0f + 10.0f * (float)c; pv[c] = 101325.0f;
            float yr[6] = {0.1f, 0.2f, 0.1f, 0.1f, 0.1f, 0.4f};
            for (uint32_t k = 0u; k < 6u; k++) yv[c * 6u + k] = yr[k];
        }
        bm_combust_kinetics_params pm = bm_combust_kinetics_params_default(8u, 6u, 1u);
        pm.threads = 1u;
        CHECK(bm_cpu_combust_kinetics_f32(tv, pv, yv, n7, rc, nf, nrv, tb, om_neon, NULL, NULL, NULL, &pm, NULL) == BM_OK);
        CHECK(bm_cpu_combust_kinetics_f32(tv, pv, yv, n7, rc, nf, nrv, tb, om_scal, NULL, sp, NULL, &pm, NULL) == BM_OK);
        CHECK(rel_l2_f32(om_neon, om_scal, 48u) < 1.0e-5);
    }
    // 3. Spray MOMIC surface-growth overflow must return BM_ERR_NONFINITE on both NEON (n=8) and scalar (n=1)
    {
        float di[8 * 8], gi[8 * 8], si[8 * 4], do_b[8 * 8], so_b[8 * 4];
        for (uint32_t d = 0u; d < 8u; d++) {
            di[d*8+0]=0; di[d*8+1]=0; di[d*8+2]=5; di[d*8+3]=0; di[d*8+4]=5e-5f; di[d*8+5]=320; di[d*8+6]=0; di[d*8+7]=0;
            gi[d*8+0]=1; gi[d*8+1]=0; gi[d*8+2]=900; gi[d*8+3]=1e5f; gi[d*8+4]=0.4f; gi[d*8+5]=3e-5f; gi[d*8+6]=0; gi[d*8+7]=1e20f;
            si[d*4+0]=1e14f; si[d*4+1]=1e20f; si[d*4+2]=1e20f; si[d*4+3]=0.0f;
        }
        bm_combust_spray_params pm8 = bm_combust_spray_params_default(8u, 4u, 1.0f);
        pm8.k_sg = 1.0e20f; pm8.k_ox = 0.0f; pm8.threads = 1u;
        bm_combust_spray_params pm1 = pm8; pm1.n_drops = 1u;
        CHECK(bm_cpu_combust_spray_f32(di, gi, si, do_b, so_b, &pm8, NULL) == BM_ERR_NONFINITE);
        CHECK(bm_cpu_combust_spray_f32(di, gi, si, do_b, so_b, &pm1, NULL) == BM_ERR_NONFINITE);
    }
}

static void test_hw_audit_hardening(bm_gpu_combust *ctxs[4], id<MTLDevice> dev)
{
    printf("  [hw] audit hardening: k_flame_gen N=512 variable-density premixed barrier + GPU/NEON parity...\n");
    // 1. k_flame_gen (N=512 > 256) premixed variable-density (const_rho=0):
    //    verifies Thomas forward-elimination vs back-substitution barrier across
    //    repeated runs against CPU reference.
    {
        const uint32_t B = 4u, N = 512u, nst = 20u;
        size_t tot = (size_t)B * N;
        float *yf = (float *)malloc(tot * 4u), *yo = (float *)malloc(tot * 4u);
        float *yp = (float *)malloc(tot * 4u), *ti = (float *)malloc(tot * 4u);
        float *cfg = (float *)calloc((size_t)B * 16u, 4u);
        float *ryf = (float *)malloc(tot * 4u), *ryo = (float *)malloc(tot * 4u);
        float *ryp = (float *)malloc(tot * 4u), *rt = (float *)malloc(tot * 4u);
        float *rst = (float *)malloc((size_t)B * 8u * 4u);
        for (uint32_t f = 0u; f < B; f++) {
            float *cf = cfg + (size_t)f * 16u;
            cf[0] = 0.25f + 0.05f * (float)f; // mdot
            cf[1] = 2.0e-5f; cf[2] = 3.0f; cf[3] = 2.2e6f;
            cf[4] = 1200.0f; cf[5] = 4.0e4f; cf[6] = 3500.0f; cf[7] = 1.1f;
            cf[8] = 0.25f; cf[9] = 0.75f; cf[10] = 0.0f; cf[11] = 320.0f;
            cf[12] = 0.0f; cf[13] = 0.0f; cf[14] = 1.0f; cf[15] = 800.0f;
            for (uint32_t i = 0u; i < N; i++) {
                float x = (float)i / (float)(N - 1u);
                float s = 0.5f * (1.0f + tanhf((x - 0.35f) * 14.0f));
                yf[f * N + i] = 0.25f * (1.0f - s);
                yo[f * N + i] = 0.75f * (1.0f - s);
                yp[f * N + i] = s;
                ti[f * N + i] = 320.0f + 700.0f * s;
            }
        }
        bm_combust_flame1d_params pm =
            bm_combust_flame1d_params_default(B, N, nst, 1.0e-4f, 5.0e-5f);
        pm.flame_mode = BM_COMBUST_FLAME1D_PREMIXED;
        pm.flags = 0u; // variable density (const_rho == 0)
        CHECK(bm_cpu_combust_flame1d_f32(yf, yo, yp, ti, cfg, NULL, ryf, ryo, ryp, rt, rst, &pm, NULL) == BM_OK);

        id<MTLBuffer> byf = make_shared_f32(dev, yf, tot), byo = make_shared_f32(dev, yo, tot);
        id<MTLBuffer> byp = make_shared_f32(dev, yp, tot), bti = make_shared_f32(dev, ti, tot);
        id<MTLBuffer> bcf = make_shared_f32(dev, cfg, (size_t)B * 16u);
        id<MTLBuffer> oyf = make_shared_f32(dev, NULL, tot), oyo = make_shared_f32(dev, NULL, tot);
        id<MTLBuffer> oyp = make_shared_f32(dev, NULL, tot), ot = make_shared_f32(dev, NULL, tot);
        id<MTLBuffer> ost = make_shared_f32(dev, NULL, (size_t)B * 8u);

        for (int rep = 0; rep < 4; rep++) {
            for (int m = 1; m <= 2; m++) {
                bm_combust_info info = {0};
                CHECK(bm_gpu_combust_flame1d_f32(ctxs[m], cb0(byf), cb0(byo), cb0(byp), cb0(bti), cb0(bcf), cbn(), cb0(oyf), cb0(oyo), cb0(oyp), cb0(ot), cb0(ost), &pm, &info) == BM_OK);
                CHECK(rel_l2_f32((const float *)oyf.contents, ryf, tot) < 1.0e-4);
                CHECK(rel_l2_f32((const float *)oyo.contents, ryo, tot) < 1.0e-4);
                CHECK(rel_l2_f32((const float *)oyp.contents, ryp, tot) < 1.0e-4);
                CHECK(rel_l2_f32((const float *)ot.contents, rt, tot) < 1.0e-4);
                CHECK(rel_l2_f32((const float *)ost.contents, rst, (size_t)B * 8u) < 1.0e-4);
            }
        }
        free(yf); free(yo); free(yp); free(ti); free(cfg);
        free(ryf); free(ryo); free(ryp); free(rt); free(rst);
    }
    // 2. GPU k_kin_eval16 vs CPU NEON parity under clamped neg_lnkc + overflow NONFINITE
    {
        float n7[6 * 16], rc[4 * 16], nf[24], nrv[24], tb[24], em[24];
        build_test_mech6(n7, rc, nf, nrv, tb, em);
        n7[2 * 16 + 7] = 2.0e5f; n7[2 * 16 + 14] = 2.0e5f;
        rc[0] = 1.0e-10f; rc[1] = 0.0f; rc[2] = 0.0f;
        float tv[8], pv[8], yv[48], om_cpu[48];
        for (uint32_t c = 0u; c < 8u; c++) {
            tv[c] = 1200.0f + 10.0f * (float)c; pv[c] = 101325.0f;
            float yr[6] = {0.1f, 0.2f, 0.1f, 0.1f, 0.1f, 0.4f};
            for (uint32_t k = 0u; k < 6u; k++) yv[c * 6u + k] = yr[k];
        }
        bm_combust_kinetics_params pm = bm_combust_kinetics_params_default(8u, 6u, 1u);
        CHECK(bm_cpu_combust_kinetics_f32(tv, pv, yv, n7, rc, nf, nrv, tb, om_cpu, NULL, NULL, NULL, &pm, NULL) == BM_OK);
        id<MTLBuffer> bt = make_shared_f32(dev, tv, 8u), bp = make_shared_f32(dev, pv, 8u);
        id<MTLBuffer> by = make_shared_f32(dev, yv, 48u), bn7 = make_shared_f32(dev, n7, 96u);
        id<MTLBuffer> brc = make_shared_f32(dev, rc, 64u), bnf = make_shared_f32(dev, nf, 24u);
        id<MTLBuffer> bnr = make_shared_f32(dev, nrv, 24u), btb = make_shared_f32(dev, tb, 24u);
        id<MTLBuffer> bo = make_shared_f32(dev, NULL, 48u);
        CHECK(bm_gpu_combust_kinetics_f32(ctxs[1], cb0(bt), cb0(bp), cb0(by), cb0(bn7), cb0(brc), cb0(bnf), cb0(bnr), cb0(btb), cb0(bo), cbn(), cbn(), cbn(), &pm, NULL) == BM_OK);
        CHECK(rel_l2_f32((const float *)bo.contents, om_cpu, 48u) < 1.0e-5);

        // Overflow returns BM_ERR_NONFINITE on GPU and HETERO too
        rc[0] = 1.0e20f; rc[1] = 15.0f;
        id<MTLBuffer> brc_ov = make_shared_f32(dev, rc, 64u);
        CHECK(bm_gpu_combust_kinetics_f32(ctxs[1], cb0(bt), cb0(bp), cb0(by), cb0(bn7), cb0(brc_ov), cb0(bnf), cb0(bnr), cb0(btb), cb0(bo), cbn(), cbn(), cbn(), &pm, NULL) == BM_ERR_NONFINITE);
        CHECK(bm_gpu_combust_kinetics_f32(ctxs[2], cb0(bt), cb0(bp), cb0(by), cb0(bn7), cb0(brc_ov), cb0(bnf), cb0(bnr), cb0(btb), cb0(bo), cbn(), cbn(), cbn(), &pm, NULL) == BM_ERR_NONFINITE);
    }
}

static void run_hw_suite(void)
{
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (dev == nil) {
            printf("SKIP: no Metal device\n");
            return;
        }
        id<MTLCommandQueue> q = [dev newCommandQueue];
        CHECK(q != nil);
        char msg[256];
        bm_combust_mode modes[4] = {BM_COMBUST_CPU, BM_COMBUST_GPU, BM_COMBUST_HETERO, BM_COMBUST_AUTO};
        bm_gpu_combust *ctxs[4] = {NULL, NULL, NULL, NULL};
        for (int i = 0; i < 4; i++) {
            bm_status st = bm_gpu_combust_create((__bridge void *)dev, (__bridge void *)q,
                                                 modes[i], &ctxs[i], msg, sizeof msg);
            if (st != BM_OK) {
                fprintf(stderr, "bm_gpu_combust_create(mode=%d) failed: %s\n", i, msg);
                exit(1);
            }
        }
        test_hw_parity(ctxs, dev);
        test_hw_validation_and_private(ctxs, dev, q);
        test_hw_single_cb_encode_and_inflight(ctxs[1], dev, q);
        test_hw_hetero_splits_and_recal(ctxs[2], dev);
        test_hw_concurrency_tsan(ctxs[2], dev, q);
        test_hw_audit_hardening(ctxs, dev);

        // Verify invalid create args
        bm_gpu_combust *dummy = NULL;
        CHECK(bm_gpu_combust_create(NULL, NULL, (bm_combust_mode)99, &dummy, msg, sizeof msg) == BM_ERR_ARG);
        CHECK(bm_gpu_combust_create(NULL, NULL, BM_COMBUST_GPU, NULL, msg, sizeof msg) == BM_ERR_ARG);

        for (int i = 0; i < 4; i++) bm_gpu_combust_free(ctxs[i]);
        bm_gpu_combust_free(NULL);
    }
}

int main(int argc, char **argv)
{
    int run_hw = (argc > 1 && strcmp(argv[1], "hw") == 0);
    if (!run_hw) {
        printf("Running non-hw combust CPU & analytical proof suite...\n");
        test_cpu_validation();
        test_cpu_kinetics();
        test_cpu_ignite();
        test_cpu_equil();
        test_cpu_flame1d();
        test_cpu_detonation();
        test_cpu_spray();
        test_cpu_concurrency();
        test_cpu_audit_hardening();
    } else {
        printf("Running hw combust Metal GPU & HETERO suite...\n");
        run_hw_suite();
    }
    int fails = atomic_load(&g_failures);
    int checks = atomic_load(&g_checks);
    if (fails > 0) {
        fprintf(stderr, "test_combust (%s) FAILED: %d/%d checks failed\n",
                run_hw ? "hw" : "cpu", fails, checks);
        return 1;
    }
    printf("test_combust (%s) PASSED: all %d checks passed!\n",
           run_hw ? "hw" : "cpu", checks);
    return 0;
}
