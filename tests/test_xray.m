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

#include <baremetal/xray.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

static int g_pass = 0;
static int g_fail = 0;

#define CHECK(cond, msg)                                                       \
    do {                                                                       \
        if (cond) {                                                            \
            g_pass++;                                                          \
        } else {                                                               \
            g_fail++;                                                          \
            fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, (msg));  \
        }                                                                      \
    } while (0)

static double rel_l2_f32(const float *a, const float *b, size_t n)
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

// Silicon Cromer-Mann coefficients (International Tables Vol. C)
static void fill_cm_si(float cm[12], float fp, float fpp)
{
    float v[12] = {6.2915f, 3.0353f, 1.9891f, 1.5410f,
                   2.4386f, 32.3337f, 0.6785f, 81.6937f,
                   1.1407f, fp, fpp, 0.0f};
    memcpy(cm, v, sizeof v);
}

// Copper Cromer-Mann coefficients
static void fill_cm_cu(float cm[12], float fp, float fpp)
{
    float v[12] = {13.3380f, 7.1676f, 5.6158f, 1.6735f,
                   3.5828f, 0.2470f, 11.3966f, 64.8126f,
                   1.1910f, fp, fpp, 0.0f};
    memcpy(cm, v, sizeof v);
}

static double eval_cm_d(const float cm[12], double s2)
{
    double v = (double)cm[8] + (double)cm[9];
    for (int m = 0; m < 4; m++) v += (double)cm[m] * exp(-(double)cm[4 + m] * s2);
    return v;
}

// ---------------------------------------------------------------------------
// 1. Strict Validation Priority (ARG > NONFINITE > RANGE), Subnormal Parity
// ---------------------------------------------------------------------------

static void test_validation(void)
{
    // sfac
    bm_xray_sfac_params sp = bm_xray_sfac_params_default(16u, 4u, 2u, 5.43f);
    CHECK(bm_xray_sfac_params_check(NULL) == BM_ERR_ARG, "sfac null");
    CHECK(bm_xray_sfac_params_check(&sp) == BM_OK, "sfac valid");
    bm_xray_sfac_params sp_bad = sp;
    sp_bad.n_refl = 0u;
    sp_bad.g_star[0] = NAN;
    CHECK(bm_xray_sfac_params_check(&sp_bad) == BM_ERR_ARG, "sfac ARG > NONFINITE");
    sp_bad = sp;
    sp_bad.g_star[0] = NAN;
    sp_bad.g_star[1] = -1.0f;
    CHECK(bm_xray_sfac_params_check(&sp_bad) == BM_ERR_NONFINITE, "sfac NONFINITE > RANGE");
    sp_bad = sp;
    sp_bad.g_star[0] = 1e-39f;
    CHECK(bm_xray_sfac_params_check(&sp_bad) == BM_ERR_RANGE, "sfac subnormal rejected");
    sp_bad = sp;
    sp_bad.g_star[0] = 1e25f;
    sp_bad.g_star[1] = 1e25f;
    CHECK(bm_xray_sfac_params_check(&sp_bad) == BM_ERR_RANGE, "sfac prod overflow rejected");
    sp_bad = sp;
    sp_bad.g_star[3] = sp.g_star[0] * 1.1f; // non-SPD metric
    CHECK(bm_xray_sfac_params_check(&sp_bad) == BM_ERR_RANGE, "sfac non-SPD rejected");

    // debye
    bm_xray_debye_params dp = bm_xray_debye_params_default(8u, 1u, 32u, 16u);
    CHECK(bm_xray_debye_params_check(NULL) == BM_ERR_ARG, "debye null");
    CHECK(bm_xray_debye_params_check(&dp) == BM_OK, "debye valid");
    bm_xray_debye_params dp_bad = dp;
    dp_bad.flags = 4u;
    CHECK(bm_xray_debye_params_check(&dp_bad) == BM_ERR_ARG, "debye bad flags");

    // rietveld
    bm_xray_rietveld_params rp = bm_xray_rietveld_params_default(4u, 64u, 8u, 8u);
    CHECK(bm_xray_rietveld_params_check(NULL) == BM_ERR_ARG, "riet null");
    CHECK(bm_xray_rietveld_params_check(&rp) == BM_OK, "riet valid");
    bm_xray_rietveld_params rp_bad = rp;
    rp_bad.n_bg = 7u;
    rp_bad.wavelength = NAN;
    CHECK(bm_xray_rietveld_params_check(&rp_bad) == BM_ERR_ARG, "riet ARG > NONFINITE");
    rp_bad = rp;
    rp_bad.wavelength = NAN;
    rp_bad.damping = -1.0f;
    CHECK(bm_xray_rietveld_params_check(&rp_bad) == BM_ERR_NONFINITE, "riet NONFINITE > RANGE");
    rp_bad = rp;
    rp_bad.wavelength = 1e-39f;
    CHECK(bm_xray_rietveld_params_check(&rp_bad) == BM_ERR_RANGE, "riet subnormal rejected");

    // cdi3d
    bm_xray_cdi3d_params cp = bm_xray_cdi3d_params_default(8u, 8u, 8u, 4u, BM_XRAY_CDI_HIO, 0.9f);
    CHECK(bm_xray_cdi3d_params_check(NULL) == BM_ERR_ARG, "cdi null");
    CHECK(bm_xray_cdi3d_params_check(&cp) == BM_OK, "cdi valid");
    bm_xray_cdi3d_params cp_bad = cp;
    cp_bad.nx = 6u; // non-pow2
    cp_bad.beta = NAN;
    CHECK(bm_xray_cdi3d_params_check(&cp_bad) == BM_ERR_ARG, "cdi ARG > NONFINITE");
    cp_bad = cp;
    cp_bad.beta = INFINITY;
    CHECK(bm_xray_cdi3d_params_check(&cp_bad) == BM_ERR_NONFINITE, "cdi NONFINITE");
    cp_bad = cp;
    cp_bad.beta = 1e-39f;
    CHECK(bm_xray_cdi3d_params_check(&cp_bad) == BM_ERR_RANGE, "cdi subnormal rejected");

    // bloch
    bm_xray_bloch_params bp = bm_xray_bloch_params_default(16u, 5u, 2u, 40.0f);
    CHECK(bm_xray_bloch_params_check(NULL) == BM_ERR_ARG, "bloch null");
    CHECK(bm_xray_bloch_params_check(&bp) == BM_OK, "bloch valid");
    bm_xray_bloch_params bp_bad = bp;
    bp_bad.n_beams = 1u;
    bp_bad.k_mag = NAN;
    CHECK(bm_xray_bloch_params_check(&bp_bad) == BM_ERR_ARG, "bloch ARG > NONFINITE");
    bp_bad = bp;
    bp_bad.k_mag = NAN;
    CHECK(bm_xray_bloch_params_check(&bp_bad) == BM_ERR_NONFINITE, "bloch NONFINITE");
    bp_bad = bp;
    bp_bad.k_mag = 1e-39f;
    CHECK(bm_xray_bloch_params_check(&bp_bad) == BM_ERR_RANGE, "bloch subnormal rejected");
    bp_bad = bp;
    bp_bad.k_mag = 2.5e38f; // 2 * k_mag overflows
    CHECK(bm_xray_bloch_params_check(&bp_bad) == BM_ERR_RANGE, "bloch 2K overflow rejected");

    // saxs
    bm_xray_saxs_params sxp = bm_xray_saxs_params_default(16u, 32u, BM_XRAY_SAXS_SPHERE, BM_XRAY_SAXS_PD_NONE);
    CHECK(bm_xray_saxs_params_check(NULL) == BM_ERR_ARG, "saxs null");
    CHECK(bm_xray_saxs_params_check(&sxp) == BM_OK, "saxs valid");
    bm_xray_saxs_params sxp_bad = sxp;
    sxp_bad.pd_pts = 33u;
    CHECK(bm_xray_saxs_params_check(&sxp_bad) == BM_ERR_ARG, "saxs pd_pts > 32");

    // CPU pointer overlap rejection & NONFINITE > RANGE in buffers
    float hkl[16] = {1, 0, 0, 0, -1, 0, 0, 0, 2, 0, 0, 0, 1, 1, 1, 0};
    float at[8] = {0, 0, 0, 1, 0.5f, 0, 0, 0};
    uint32_t at_t[1] = {0u};
    float cm[12];
    fill_cm_si(cm, 0.0f, 0.0f);
    bm_xray_sfac_params sp1 = bm_xray_sfac_params_default(4u, 1u, 1u, 5.43f);
    CHECK(bm_cpu_xray_sfac_f32(hkl, at, at_t, cm, NULL, NULL, hkl, &sp1, NULL) == BM_ERR_ARG,
          "sfac overlap rejected");
    float fout[16];
    at[3] = -1.0f; // RANGE
    hkl[4] = NAN;  // NONFINITE
    CHECK(bm_cpu_xray_sfac_f32(hkl, at, at_t, cm, NULL, NULL, fout, &sp1, NULL) == BM_ERR_NONFINITE,
          "sfac buffer NONFINITE > RANGE");
}

// ---------------------------------------------------------------------------
// 2. Pillar 1: Bragg Structure Factors (BCC/FCC/Si(222)/Friedel/Bijvoet)
// ---------------------------------------------------------------------------

static void test_cpu_sfac(void)
{
    float cm[24];
    fill_cm_si(cm, 0.0f, 0.0f);
    fill_cm_cu(cm + 12, -1.96f, 0.59f); // anomalous f'' != 0

    // A. BCC systematic absences: (0,0,0), (0.5,0.5,0.5)
    float bcc_at[16] = {0, 0, 0, 1, 0.5f, 0, 0, 0,
                        0.5f, 0.5f, 0.5f, 1, 0.5f, 0, 0, 0};
    uint32_t bcc_t[2] = {0u, 0u};
    float hkl_bcc[32] = {
        1,0,0,0, 1,1,0,0, 1,1,1,0, 2,0,0,0,
        2,1,0,0, 2,1,1,0, 3,0,0,0, 2,2,2,0};
    float fout[32];
    bm_xray_sfac_params p_bcc = bm_xray_sfac_params_default(8u, 2u, 1u, 3.0f);
    CHECK(bm_cpu_xray_sfac_f32(hkl_bcc, bcc_at, bcc_t, cm, NULL, NULL, fout, &p_bcc, NULL) == BM_OK,
          "bcc run");
    double bcc_abs_err = 0.0;
    for (int r = 0; r < 8; r++) {
        int sum = (int)hkl_bcc[4*r] + (int)hkl_bcc[4*r+1] + (int)hkl_bcc[4*r+2];
        double mag = hypot((double)fout[4*r], (double)fout[4*r+1]);
        if (sum & 1) {
            if (mag > bcc_abs_err) bcc_abs_err = mag;
        } else {
            double s2 = 0.25 * (hkl_bcc[4*r]*hkl_bcc[4*r] + hkl_bcc[4*r+1]*hkl_bcc[4*r+1] +
                                hkl_bcc[4*r+2]*hkl_bcc[4*r+2]) / 9.0;
            double ex = 2.0 * eval_cm_d(cm, s2) * exp(-0.5 * s2);
            double e = fabs(mag - ex) / ex;
            if (e > bcc_abs_err) bcc_abs_err = e;
        }
    }
    CHECK(bcc_abs_err < 1e-6, "BCC systematic absences & exact intensities < 1e-6");

    // B. FCC systematic absences: 4 atoms
    float fcc_at[32] = {
        0, 0, 0, 1, 0.4f, 0, 0, 0,
        0.5f, 0.5f, 0, 1, 0.4f, 0, 0, 0,
        0.5f, 0, 0.5f, 1, 0.4f, 0, 0, 0,
        0, 0.5f, 0.5f, 1, 0.4f, 0, 0, 0};
    uint32_t fcc_t[4] = {0u, 0u, 0u, 0u};
    bm_xray_sfac_params p_fcc = bm_xray_sfac_params_default(8u, 4u, 1u, 4.0f);
    CHECK(bm_cpu_xray_sfac_f32(hkl_bcc, fcc_at, fcc_t, cm, NULL, NULL, fout, &p_fcc, NULL) == BM_OK,
          "fcc run");
    double fcc_err = 0.0;
    for (int r = 0; r < 8; r++) {
        int h = (int)hkl_bcc[4*r], k = (int)hkl_bcc[4*r+1], l = (int)hkl_bcc[4*r+2];
        int same = ((h & 1) == (k & 1)) && ((k & 1) == (l & 1));
        double mag = hypot((double)fout[4*r], (double)fout[4*r+1]);
        if (!same) {
            if (mag > fcc_err) fcc_err = mag;
        } else {
            double s2 = 0.25 * (h*h + k*k + l*l) / 16.0;
            double ex = 4.0 * eval_cm_d(cm, s2) * exp(-0.4 * s2);
            double e = fabs(mag - ex) / ex;
            if (e > fcc_err) fcc_err = e;
        }
    }
    CHECK(fcc_err < 1e-6, "FCC systematic absences & exact intensities < 1e-6");

    // C. Diamond-cubic Silicon (222) extinction (8 atoms)
    const float si_xyz[8][3] = {
        {0,0,0}, {0,0.5f,0.5f}, {0.5f,0,0.5f}, {0.5f,0.5f,0},
        {0.25f,0.25f,0.25f}, {0.25f,0.75f,0.75f}, {0.75f,0.25f,0.75f}, {0.75f,0.75f,0.25f}};
    float si_at[64];
    uint32_t si_t[8] = {0,0,0,0,0,0,0,0};
    for (int j = 0; j < 8; j++) {
        float row[8] = {si_xyz[j][0], si_xyz[j][1], si_xyz[j][2], 1.0f, 0.45f, 0, 0, 0};
        memcpy(si_at + 8*j, row, sizeof row);
    }
    float hkl_si[16] = {2,2,2,0, 1,1,1,0, 2,2,0,0, 4,0,0,0};
    float fsi[16];
    bm_xray_sfac_params p_si = bm_xray_sfac_params_default(4u, 8u, 1u, 5.4309f);
    CHECK(bm_cpu_xray_sfac_f32(hkl_si, si_at, si_t, cm, NULL, NULL, fsi, &p_si, NULL) == BM_OK,
          "diamond Si run");
    double mag_222 = hypot((double)fsi[0], (double)fsi[1]);
    CHECK(mag_222 < 1e-6, "Diamond-cubic Si (222) extinction < 1e-6");

    // D. Centrosymmetric real-valued phase (Im F == 0)
    float cen_at[16] = {0.13f, 0.27f, 0.41f, 1, 0.3f, 0, 0, 0,
                        -0.13f, -0.27f, -0.41f, 1, 0.3f, 0, 0, 0};
    uint32_t cen_t[2] = {0u, 0u};
    bm_xray_sfac_params p_cen = bm_xray_sfac_params_default(8u, 2u, 1u, 6.0f);
    CHECK(bm_cpu_xray_sfac_f32(hkl_bcc, cen_at, cen_t, cm, NULL, NULL, fout, &p_cen, NULL) == BM_OK,
          "centrosymmetric run");
    double max_im = 0.0;
    for (int r = 0; r < 8; r++) {
        if (fabs((double)fout[4*r + 1]) > max_im) max_im = fabs((double)fout[4*r + 1]);
    }
    CHECK(max_im < 1e-6, "Centrosymmetric Im F(h) == 0 < 1e-6");

    // E. Friedel's law (f'' = 0) & Bijvoet anomalous difference (f'' != 0) on non-centrosymmetric zincblende
    float zb_at[64];
    uint32_t zb_t[8] = {0,0,0,0, 1,1,1,1};
    for (int j = 0; j < 8; j++) {
        float row[8] = {si_xyz[j][0], si_xyz[j][1], si_xyz[j][2], 1.0f, 0.5f, 0, 0, 0};
        memcpy(zb_at + 8*j, row, sizeof row);
    }
    float hkl_fr[16] = {1,1,1,0, -1,-1,-1,0, 3,1,1,0, -3,-1,-1,0};
    float cm_noanom[24];
    memcpy(cm_noanom, cm, sizeof cm_noanom);
    cm_noanom[12 + 10] = 0.0f; // f'' = 0
    float f_fr[16], f_bj[16];
    bm_xray_sfac_params p_zb = bm_xray_sfac_params_default(4u, 8u, 2u, 5.65f);
    CHECK(bm_cpu_xray_sfac_f32(hkl_fr, zb_at, zb_t, cm_noanom, NULL, NULL, f_fr, &p_zb, NULL) == BM_OK,
          "friedel run");
    double fr_mag_err = fabs(hypot(f_fr[0], f_fr[1]) - hypot(f_fr[4], f_fr[5]));
    double fr_ph_err = fabs((double)f_fr[3] + (double)f_fr[7]);
    CHECK(fr_mag_err < 1e-5 && fr_ph_err < 1e-5, "Friedel symmetry |F(-h)|=|F(h)|, phi(-h)=-phi(h)");

    CHECK(bm_cpu_xray_sfac_f32(hkl_fr, zb_at, zb_t, cm, NULL, NULL, f_bj, &p_zb, NULL) == BM_OK,
          "bijvoet run");
    double bij_diff = fabs((double)f_bj[2] - (double)f_bj[6]);
    CHECK(bij_diff > 10.0, "Anomalous Bijvoet difference |F(111)|^2 != |F(-1-1-1)|^2");

    // F. Pure-double parity + R-factor + 1T == 10T parity
    const uint32_t nr = 128u, na = 32u;
    float *hkl_m = (float *)malloc(nr * 16u);
    float *at_m = (float *)malloc(na * 32u);
    float *an_m = (float *)malloc(na * 32u);
    uint32_t *ty_m = (uint32_t *)malloc(na * 4u);
    float *fobs_m = (float *)malloc(nr * 4u);
    float *f1 = (float *)malloc(nr * 16u);
    float *f10 = (float *)malloc(nr * 16u);
    float *fref = (float *)malloc(nr * 16u);
    for (uint32_t r = 0u; r < nr; r++) {
        hkl_m[4*r] = (float)((int)(r % 9u) - 4);
        hkl_m[4*r+1] = (float)((int)((r / 9u) % 7u) - 3);
        hkl_m[4*r+2] = (float)((int)(r / 63u) + 1);
        hkl_m[4*r+3] = 0.0f;
    }
    for (uint32_t j = 0u; j < na; j++) {
        at_m[8*j] = 0.03f * (float)j;
        at_m[8*j+1] = 0.07f * (float)(j % 11u);
        at_m[8*j+2] = 0.11f * (float)(j % 7u);
        at_m[8*j+3] = 0.8f + 0.005f * (float)j;
        at_m[8*j+4] = 0.4f + 0.02f * (float)j;
        at_m[8*j+5] = at_m[8*j+6] = at_m[8*j+7] = 0.0f;
        an_m[8*j] = 0.002f; an_m[8*j+1] = 0.003f; an_m[8*j+2] = 0.0025f;
        an_m[8*j+3] = 0.0005f; an_m[8*j+4] = -0.0003f; an_m[8*j+5] = 0.0002f;
        an_m[8*j+6] = an_m[8*j+7] = 0.0f;
        ty_m[j] = j & 1u;
    }
    bm_xray_sfac_params pm = bm_xray_sfac_params_default(nr, na, 2u, 7.2f);
    pm.g_star[3] = 0.002f; // triclinic shear
    // Pure double reference
    for (uint32_t r = 0u; r < nr; r++) {
        double h = hkl_m[4*r], k = hkl_m[4*r+1], l = hkl_m[4*r+2];
        double s2 = 0.25 * (pm.g_star[0]*h*h + pm.g_star[1]*k*k + pm.g_star[2]*l*l +
                            2.0*(pm.g_star[3]*h*k + pm.g_star[4]*h*l + pm.g_star[5]*k*l));
        double ar = 0.0, ai = 0.0;
        for (uint32_t j = 0u; j < na; j++) {
            const float *cmj = cm + ty_m[j] * 12u;
            double fr = eval_cm_d(cmj, s2), fi = (double)cmj[10];
            double anq = an_m[8*j]*h*h + an_m[8*j+1]*k*k + an_m[8*j+2]*l*l +
                         2.0*(an_m[8*j+3]*h*k + an_m[8*j+4]*h*l + an_m[8*j+5]*k*l);
            double dw = (double)at_m[8*j+3] * exp(-(double)at_m[8*j+4]*s2 - anq);
            double ang = 2.0 * M_PI * (h*at_m[8*j] + k*at_m[8*j+1] + l*at_m[8*j+2]);
            double c = cos(ang), s = sin(ang);
            ar += dw * (fr * c - fi * s);
            ai += dw * (fr * s + fi * c);
        }
        fref[4*r] = (float)ar; fref[4*r+1] = (float)ai;
        fref[4*r+2] = (float)(ar*ar + ai*ai);
        fref[4*r+3] = (float)atan2(ai, ar);
        fobs_m[r] = (float)(hypot(ar, ai) * 1.05); // exact 5/105 = 0.047619 R-factor
    }
    pm.threads = 1u;
    bm_xray_info info1, info10;
    CHECK(bm_cpu_xray_sfac_f32(hkl_m, at_m, ty_m, cm, an_m, fobs_m, f1, &pm, &info1) == BM_OK, "sfac 1T");
    pm.threads = 10u;
    CHECK(bm_cpu_xray_sfac_f32(hkl_m, at_m, ty_m, cm, an_m, fobs_m, f10, &pm, &info10) == BM_OK, "sfac 10T");
    CHECK(rel_l2_f32(f1, fref, nr * 4u) < 1e-5, "sfac pure-double parity < 1e-5");
    CHECK(rel_l2_f32(f1, f10, nr * 4u) < 1e-6, "sfac 1T == 10T parity");
    CHECK(fabs(info1.aux_value - (0.05 / 1.05)) < 1e-5, "sfac exact R-factor");
    free(hkl_m); free(at_m); free(an_m); free(ty_m); free(fobs_m);
    free(f1); free(f10); free(fref);
}

// ---------------------------------------------------------------------------
// 3. Pillar 2: Debye Total-Scattering I(Q) & Reduced PDF G(r)
// ---------------------------------------------------------------------------

static void test_cpu_debye(void)
{
    float cm[12];
    fill_cm_si(cm, 0.0f, 0.0f);
    const uint32_t nq = 128u, nr = 100u;
    float q[128], rgrid[100], iq[128], sq[128], gr[100];
    for (uint32_t m = 0u; m < nq; m++) q[m] = 0.25f * (float)m; // 0 .. 31.75 A^-1
    for (uint32_t k = 0u; k < nr; k++) rgrid[k] = 0.05f * (float)(k + 1u); // 0.05 .. 5.0 A

    // A. Diatomic dimer at d = 2.35 A: I(Q) = 2 f^2 [1 + sin(Qd)/(Qd)] + zero-angle sum rule + G(r) peak
    const double d_dimer = 2.35;
    float dimer[8] = {0, 0, 0, 0, (float)d_dimer, 0, 0, 0};
    uint32_t dt[2] = {0u, 0u};
    bm_xray_debye_params pd = bm_xray_debye_params_default(2u, 1u, nq, nr);
    pd.flags = BM_XRAY_DEBYE_FLAG_LORCH;
    CHECK(bm_cpu_xray_debye_f32(dimer, dt, cm, q, rgrid, iq, sq, gr, &pd, NULL) == BM_OK,
          "dimer debye run");
    double dimer_err = 0.0;
    for (uint32_t m = 0u; m < nq; m++) {
        double s = (double)q[m] / (4.0 * M_PI);
        double f = eval_cm_d(cm, s * s);
        double x = (double)q[m] * d_dimer;
        double sinc = x < 1e-6 ? 1.0 : sin(x) / x;
        double ex = 2.0 * f * f * (1.0 + sinc);
        double e = fabs((double)iq[m] - ex) / ex;
        if (e > dimer_err) dimer_err = e;
    }
    CHECK(dimer_err < 1e-6, "Diatomic dimer analytical I(Q) < 1e-6");
    double f0 = eval_cm_d(cm, 0.0);
    CHECK(fabs((double)iq[0] - 4.0 * f0 * f0) / (4.0 * f0 * f0) < 1e-6,
          "Zero-angle forward-scattering sum rule I(0)=(sum f_i)^2 < 1e-6");
    // Peak localization of G(r) at r = d_dimer
    uint32_t best_k = 0u;
    for (uint32_t k = 1u; k < nr; k++) {
        if (gr[k] > gr[best_k]) best_k = k;
    }
    CHECK(fabs((double)rgrid[best_k] - d_dimer) <= 0.06,
          "Debye G(r) sine transform peak localized at r = d");

    // B. Regular tetrahedron (4 atoms, 6 edges of length d) & rigid-body rotation/translation invariance
    const double a_tet = 1.6;
    const double d_tet = a_tet * sqrt(8.0);
    float tet[16] = {
        (float)a_tet, (float)a_tet, (float)a_tet, 0,
        (float)a_tet, (float)-a_tet, (float)-a_tet, 0,
        (float)-a_tet, (float)a_tet, (float)-a_tet, 0,
        (float)-a_tet, (float)-a_tet, (float)a_tet, 0};
    uint32_t tt4[4] = {0, 0, 0, 0};
    float iq_tet[128], iq_rot[128];
    bm_xray_debye_params ptet = bm_xray_debye_params_default(4u, 1u, nq, 0u);
    CHECK(bm_cpu_xray_debye_f32(tet, tt4, cm, q, NULL, iq_tet, NULL, NULL, &ptet, NULL) == BM_OK,
          "tetrahedron run");
    double tet_err = 0.0;
    for (uint32_t m = 0u; m < nq; m++) {
        double s = (double)q[m] / (4.0 * M_PI);
        double f = eval_cm_d(cm, s * s);
        double x = (double)q[m] * d_tet;
        double ex = f * f * (4.0 + 12.0 * (x < 1e-6 ? 1.0 : sin(x) / x));
        double e = fabs((double)iq_tet[m] - ex) / ex;
        if (e > tet_err) tet_err = e;
    }
    CHECK(tet_err < 1e-6, "Regular tetrahedron closed-form I(Q) < 1e-6");

    // Rotate by 3D orthogonal matrix + translate
    const double c1 = cos(0.73), s1 = sin(0.73), c2 = cos(-1.12), s2 = sin(-1.12);
    float tet_rot[16];
    for (int i = 0; i < 4; i++) {
        double x = tet[4*i], y = tet[4*i+1], z = tet[4*i+2];
        double x1 = c1*x - s1*y, y1 = s1*x + c1*y, z1 = z;
        tet_rot[4*i]   = (float)(c2*x1 + s2*z1 + 17.5);
        tet_rot[4*i+1] = (float)(y1 - 9.25);
        tet_rot[4*i+2] = (float)(-s2*x1 + c2*z1 + 4.1);
        tet_rot[4*i+3] = 0.0f;
    }
    CHECK(bm_cpu_xray_debye_f32(tet_rot, tt4, cm, q, NULL, iq_rot, NULL, NULL, &ptet, NULL) == BM_OK,
          "rotated tetrahedron run");
    CHECK(rel_l2_f32(iq_tet, iq_rot, nq) < 1e-6, "Debye rigid-body rotation & translation invariance < 1e-6");

    // C. Regular octahedron (6 atoms: 12 edges d=sqrt(2)*L, 3 diagonals 2*L)
    const double L = 1.75; // exact in binary FP32 so input has zero coordinate quantization error
    float oct[24] = {(float)L,0,0,0, (float)-L,0,0,0, 0,(float)L,0,0,
                     0,(float)-L,0,0, 0,0,(float)L,0, 0,0,(float)-L,0};
    uint32_t tt6[6] = {0,0,0,0,0,0};
    float iq_oct[128];
    bm_xray_debye_params poct = bm_xray_debye_params_default(6u, 1u, nq, 0u);
    CHECK(bm_cpu_xray_debye_f32(oct, tt6, cm, q, NULL, iq_oct, NULL, NULL, &poct, NULL) == BM_OK,
          "octahedron run");
    double oct_err = 0.0;
    for (uint32_t m = 0u; m < nq; m++) {
        double s = (double)q[m] / (4.0 * M_PI);
        double f = eval_cm_d(cm, s * s);
        double x1 = (double)q[m] * L * sqrt(2.0), x2 = (double)q[m] * 2.0 * L;
        double s1v = x1 < 1e-6 ? 1.0 : sin(x1) / x1;
        double s2v = x2 < 1e-6 ? 1.0 : sin(x2) / x2;
        double ex = f * f * (6.0 + 24.0 * s1v + 6.0 * s2v);
        double e = fabs((double)iq_oct[m] - ex) / ex;
        if (e > oct_err) oct_err = e;
    }
    CHECK(oct_err < 2e-6, "Regular octahedron closed-form I(Q) < 2e-6");

    // D. Multi-atom + thermal broadening 1T == 10T parity
    const uint32_t na = 64u;
    float atoms64[256];
    uint32_t at64[64];
    float cm2[24];
    fill_cm_si(cm2, 0.0f, 0.0f);
    fill_cm_cu(cm2 + 12, 0.0f, 0.0f);
    for (uint32_t i = 0u; i < na; i++) {
        atoms64[4*i] = 2.0f * (float)(i % 4u) + 0.1f * (float)(i / 16u);
        atoms64[4*i+1] = 2.0f * (float)((i / 4u) % 4u);
        atoms64[4*i+2] = 2.0f * (float)(i / 16u);
        atoms64[4*i+3] = 0.06f;
        at64[i] = i & 1u;
    }
    float iq1[128], iq10[128];
    bm_xray_debye_params p64 = bm_xray_debye_params_default(na, 2u, nq, 0u);
    p64.threads = 1u;
    CHECK(bm_cpu_xray_debye_f32(atoms64, at64, cm2, q, NULL, iq1, NULL, NULL, &p64, NULL) == BM_OK, "debye 1T");
    p64.threads = 10u;
    CHECK(bm_cpu_xray_debye_f32(atoms64, at64, cm2, q, NULL, iq10, NULL, NULL, &p64, NULL) == BM_OK, "debye 10T");
    CHECK(rel_l2_f32(iq1, iq10, nq) < 1e-6, "debye 1T == 10T parity");
}

// ---------------------------------------------------------------------------
// 4. Pillar 3: Powder XRD Profile Synthesis & Rietveld LM Refinement
// ---------------------------------------------------------------------------

static void test_cpu_rietveld(void)
{
    const uint32_t n_pts = 1024u;
    float tt[1024];
    const float tt_lo = 15.0f, tt_hi = 105.0f;
    const float dtt = (tt_hi - tt_lo) / (float)(n_pts - 1u);
    for (uint32_t i = 0u; i < n_pts; i++) tt[i] = tt_lo + dtt * (float)i;

    // A. Normalized pseudo-Voigt area integral == 1.00000 + exact Bragg peak position
    float pk1[4] = {3.0f, 1.0f, 0.0f, 0.0f}; // Si (111): q2 = h^2+k^2+l^2 = 3
    const float a_si = 5.4309f, lam = 1.5406f;
    double sth_ex = (double)lam * sqrt(3.0) / (2.0 * (double)a_si);
    double tt_ex = 2.0 * asin(sth_ex) * (180.0 / M_PI);
    double lp_ex = (1.0 + cos(2.0 * asin(sth_ex)) * cos(2.0 * asin(sth_ex))) /
                   (sth_ex * sth_ex * sqrt(1.0 - sth_ex * sth_ex));

    float ycalc[1024], pout[16];
    bm_xray_rietveld_params psyn = bm_xray_rietveld_params_default(1u, n_pts, 1u, 0u);
    psyn.n_bg = 0u;
    psyn.refine_mask = 0u;
    psyn.wavelength = lam;
    const float etas[4] = {0.0f, 0.35f, 0.7f, 1.0f};
    double max_area_err = 0.0;
    for (int ei = 0; ei < 4; ei++) {
        // Use wide grid for Lorentzian tail integration accuracy
        float tt_w[2048], yc_w[2048];
        const uint32_t nw = 2048u;
        float dw = 150.0f / (float)(nw - 1u);
        for (uint32_t i = 0u; i < nw; i++) tt_w[i] = 5.0f + dw * (float)i;
        bm_xray_rietveld_params pw = psyn;
        pw.n_pts = nw;
        float prm[16] = {1.0f / (float)lp_ex, 0.0f, 0.0f, 0.0f, 0.16f, etas[ei], a_si,
                         0, 0, 0, 0, 0, 0, 0, 0, 0};
        CHECK(bm_cpu_xray_rietveld_f32(tt_w, pk1, prm, NULL, NULL, yc_w, pout, NULL, NULL, &pw, NULL) == BM_OK,
              "pv area synth");
        double area = 0.0;
        uint32_t pk_idx = 0u;
        for (uint32_t i = 0u; i < nw; i++) {
            double wt = (i == 0u || i + 1u == nw) ? 0.5 : 1.0;
            area += wt * (double)yc_w[i] * (double)dw;
            if (yc_w[i] > yc_w[pk_idx]) pk_idx = i;
        }
        // Exact analytical Lorentzian truncation tail outside [5, 155] (H = sqrt(0.16) = 0.4 deg)
        double tail = (double)etas[ei] / M_PI *
                      (M_PI - atan(2.0 * (tt_ex - 5.0) / 0.4) - atan(2.0 * (155.0 - tt_ex) / 0.4));
        double err = fabs((area + tail) - 1.0);
        if (err > max_area_err) max_area_err = err;
        if (ei == 0) {
            // Log-quadratic sub-bin peak interpolation (exact for Gaussian peak!)
            double y0 = log((double)yc_w[pk_idx - 1u]);
            double y1 = log((double)yc_w[pk_idx]);
            double y2 = log((double)yc_w[pk_idx + 1u]);
            double delta = 0.5 * (y0 - y2) / (y0 - 2.0 * y1 + y2);
            double tt_meas = (double)tt_w[pk_idx] + delta * (double)dw;
            CHECK(fabs(tt_meas - tt_ex) < 1e-3, "Bragg peak position matches 2*asin(lambda/(2d))");
        }
    }
    CHECK(max_area_err < 1e-4, "Pseudo-Voigt normalized area integral == 1.00000 < 1e-4");

    // B. Exact analytical vs pure-double central-FD Jacobian parity (< 1e-6)
    float pks6[24] = {
        3.0f, 160.0f, 0, 0,  8.0f, 220.0f, 0, 0,  11.0f, 180.0f, 0, 0,
        16.0f, 95.0f, 0, 0,  19.0f, 140.0f, 0, 0, 24.0f, 110.0f, 0, 0};
    float p_true[16] = {2.5f, 0.08f, 0.12f, -0.02f, 0.16f, 0.45f, 5.4309f,
                        40.0f, -8.0f, 3.0f, 0, 0, 0, 0, 0, 0};
    bm_xray_rietveld_params pj = bm_xray_rietveld_params_default(1u, n_pts, 6u, 0u);
    pj.n_bg = 3u;
    pj.wavelength = lam;
    float *jac = (float *)malloc((size_t)n_pts * 16u * sizeof(float));
    CHECK(bm_cpu_xray_rietveld_f32(tt, pks6, p_true, NULL, NULL, ycalc, pout, NULL, jac, &pj, NULL) == BM_OK,
          "rietveld jac eval");
    double max_jerr = 0.0;
    const double cg0_d = 2.0 * sqrt(log(2.0) / M_PI), cl0_d = 2.0 / M_PI, fln2_d = 4.0 * log(2.0);
    for (int m = 0; m < 10; m++) {
        double pp[10], pm[10];
        for (int k = 0; k < 10; k++) { pp[k] = (double)p_true[k]; pm[k] = (double)p_true[k]; }
        const double h = 1e-6;
        pp[m] += h; pm[m] -= h;
        double num = 0.0, den = 0.0;
        for (uint32_t i = 0u; i < n_pts; i++) {
            double vals[2] = {0.0, 0.0};
            double u = 2.0 * ((double)tt[i] - (double)tt_lo) / (double)(tt_hi - tt_lo) - 1.0;
            for (int side = 0; side < 2; side++) {
                const double *pr = side == 0 ? pp : pm;
                double y = pr[7] + pr[8] * u + pr[9] * (2.0 * u * u - 1.0);
                for (uint32_t k = 0u; k < 6u; k++) {
                    double sth = (double)lam * sqrt((double)pks6[4u * k]) / (2.0 * pr[6]);
                    double cth = sqrt(1.0 - sth * sth);
                    double th = asin(sth), c2 = cos(2.0 * th), tth = sth / cth;
                    double lp = (1.0 + c2 * c2) / (sth * sth * cth);
                    double H = sqrt(pr[2] * tth * tth + pr[3] * tth + pr[4]);
                    double xh = ((double)tt[i] - (2.0 * th * (180.0 / M_PI) + pr[1])) / H;
                    double g = (cg0_d / H) * exp(-fln2_d * xh * xh);
                    double l = (cl0_d / H) / (1.0 + 4.0 * xh * xh);
                    y += pr[0] * (double)pks6[4u * k + 1u] * lp * ((1.0 - pr[5]) * g + pr[5] * l);
                }
                vals[side] = y;
            }
            double fd = (vals[0] - vals[1]) / (2.0 * h);
            double an = (double)jac[i * 16u + (uint32_t)m];
            num += (an - fd) * (an - fd);
            den += fd * fd;
        }
        double e = den > 1e-12 ? sqrt(num / den) : sqrt(num);
        if (e > max_jerr) max_jerr = e;
    }
    CHECK(max_jerr < 1e-6, "Rietveld analytical vs exact double central-FD Jacobian parity < 1e-6");
    free(jac);

    // C. Exact zero-noise synthetic Rietveld LM parameter recovery (< 1e-4, R_wp < 1e-4)
    float p_init[16];
    memcpy(p_init, p_true, sizeof p_init);
    p_init[0] *= 0.85f;  // S
    p_init[1] -= 0.06f;  // z0
    p_init[2] += 0.04f;  // U
    p_init[3] += 0.01f;  // V
    p_init[4] += 0.015f; // W
    p_init[5] = 0.62f;   // eta
    p_init[6] += 0.015f; // a_lat
    p_init[7] += 5.0f;   // bg0
    p_init[8] -= 2.0f;   // bg1
    p_init[9] += 1.0f;   // bg2

    bm_xray_rietveld_params plm = bm_xray_rietveld_params_default(1u, n_pts, 6u, 32u);
    plm.n_bg = 3u;
    plm.wavelength = lam;
    plm.tol = 1e-7f;
    float y_fit[1024], p_fit[16], met[4];
    CHECK(bm_cpu_xray_rietveld_f32(tt, pks6, p_init, ycalc, NULL, y_fit, p_fit, met, NULL, &plm, NULL) == BM_OK,
          "rietveld LM fit");
    double max_prec = 0.0;
    for (int m = 0; m < 10; m++) {
        double scale = fabs((double)p_true[m]) > 0.05 ? fabs((double)p_true[m]) : 1.0;
        double e = fabs((double)p_fit[m] - (double)p_true[m]) / scale;
        if (e > max_prec) max_prec = e;
    }
    CHECK(max_prec < 1e-4 && met[0] < 1e-4f, "Rietveld zero-noise parameter recovery < 1e-4 & R_wp < 1e-4");
}

// ---------------------------------------------------------------------------
// 5. Pillar 4: 3D CDI Phase Retrieval (Parseval, ER Monotonicity, Fixed Point, Recovery)
// ---------------------------------------------------------------------------

static void test_cpu_cdi3d(void)
{
    const uint32_t nx = 16u, ny = 16u, nz = 16u;
    const size_t vol = (size_t)nx * ny * nz;
    float *rho_true = (float *)calloc(vol * 2u, sizeof(float));
    uint32_t *sup = (uint32_t *)calloc(vol, sizeof(uint32_t));
    float *amp = (float *)calloc(vol, sizeof(float));

    // Create an asymmetric 3D compactly supported object inside [4..11]^3 (oversampling ratio = 8)
    double true_energy = 0.0;
    for (uint32_t z = 5u; z < 10u; z++) {
        for (uint32_t y = 5u; y < 10u; y++) {
            for (uint32_t x = 5u; x < 10u; x++) {
                size_t idx = ((size_t)z * ny + y) * nx + x;
                sup[idx] = 1u;
                float val = 0.6f + 0.15f * (float)(x - 5u) + 0.08f * (float)(y - 5u) +
                            0.12f * (float)(z - 5u);
                if (x == 5u && y == 5u && z == 5u) val = 2.0f; // break twin symmetry
                rho_true[2u * idx] = val;
                rho_true[2u * idx + 1u] = 0.0f;
                true_energy += (double)val * val;
            }
        }
    }

    // Compute exact 3D DFT amplitudes of rho_true in double
    double *re = (double *)calloc(vol, sizeof(double));
    double *im = (double *)calloc(vol, sizeof(double));
    for (size_t i = 0u; i < vol; i++) { re[i] = rho_true[2u * i]; im[i] = rho_true[2u * i + 1u]; }
    // Separable 1D DFT along X, Y, Z in double for exact ground truth
    double *tmp_r = (double *)malloc(16u * sizeof(double));
    double *tmp_i = (double *)malloc(16u * sizeof(double));
    for (uint32_t z = 0u; z < nz; z++) {
        for (uint32_t y = 0u; y < ny; y++) {
            size_t b = ((size_t)z * ny + y) * nx;
            for (uint32_t k = 0u; k < nx; k++) {
                double sr = 0, si = 0;
                for (uint32_t n = 0u; n < nx; n++) {
                    double a = -2.0 * M_PI * (double)(k * n) / (double)nx;
                    sr += re[b + n] * cos(a) - im[b + n] * sin(a);
                    si += re[b + n] * sin(a) + im[b + n] * cos(a);
                }
                tmp_r[k] = sr; tmp_i[k] = si;
            }
            for (uint32_t k = 0u; k < nx; k++) { re[b + k] = tmp_r[k]; im[b + k] = tmp_i[k]; }
        }
    }
    for (uint32_t z = 0u; z < nz; z++) {
        for (uint32_t x = 0u; x < nx; x++) {
            for (uint32_t k = 0u; k < ny; k++) {
                double sr = 0, si = 0;
                for (uint32_t n = 0u; n < ny; n++) {
                    size_t idx = ((size_t)z * ny + n) * nx + x;
                    double a = -2.0 * M_PI * (double)(k * n) / (double)ny;
                    sr += re[idx] * cos(a) - im[idx] * sin(a);
                    si += re[idx] * sin(a) + im[idx] * cos(a);
                }
                tmp_r[k] = sr; tmp_i[k] = si;
            }
            for (uint32_t k = 0u; k < ny; k++) {
                size_t idx = ((size_t)z * ny + k) * nx + x;
                re[idx] = tmp_r[k]; im[idx] = tmp_i[k];
            }
        }
    }
    double fourier_energy = 0.0;
    for (uint32_t y = 0u; y < ny; y++) {
        for (uint32_t x = 0u; x < nx; x++) {
            for (uint32_t k = 0u; k < nz; k++) {
                double sr = 0, si = 0;
                for (uint32_t n = 0u; n < nz; n++) {
                    size_t idx = ((size_t)n * ny + y) * nx + x;
                    double a = -2.0 * M_PI * (double)(k * n) / (double)nz;
                    sr += re[idx] * cos(a) - im[idx] * sin(a);
                    si += re[idx] * sin(a) + im[idx] * cos(a);
                }
                tmp_r[k] = sr; tmp_i[k] = si;
            }
            for (uint32_t k = 0u; k < nz; k++) {
                size_t idx = ((size_t)k * ny + y) * nx + x;
                double m = hypot(tmp_r[k], tmp_i[k]);
                amp[idx] = (float)m;
                fourier_energy += m * m;
            }
        }
    }
    free(re); free(im); free(tmp_r); free(tmp_i);

    float *rho_out = (float *)malloc(vol * 2u * sizeof(float));
    float errs[160];

    // A. Fixed-point invariance + Parseval conservation on ER, HIO, RAAR
    bm_xray_cdi_algo algos[3] = {BM_XRAY_CDI_ER, BM_XRAY_CDI_HIO, BM_XRAY_CDI_RAAR};
    for (int ai = 0; ai < 3; ai++) {
        bm_xray_cdi3d_params p = bm_xray_cdi3d_params_default(nx, ny, nz, 8u, algos[ai], 0.9f);
        p.flags = BM_XRAY_CDI_FLAG_REAL_POS;
        bm_xray_info inf;
        CHECK(bm_cpu_xray_cdi3d_f32(amp, sup, rho_true, rho_out, errs, &p, &inf) == BM_OK,
              "cdi fixed-point run");
        CHECK(errs[14] < 1e-5f && errs[15] < 1e-5f && rel_l2_f32(rho_out, rho_true, vol * 2u) < 1e-5,
              "cdi fixed-point invariance E_F=0, E_S=0 < 1e-5");
        CHECK(fabs(inf.total_value - fourier_energy / (double)vol) / true_energy < 1e-5,
              "cdi Parseval energy conservation < 1e-5");
    }

    // B. Error-Reduction (ER) monotonic non-increasing Fourier error E_F^(k+1) <= E_F^(k) + 1e-6
    float *rho_init = (float *)calloc(vol * 2u, sizeof(float));
    uint64_t rng = 0x19601960ull;
    for (size_t i = 0u; i < vol; i++) {
        if (sup[i]) {
            rng = rng * 6364136223846793005ull + 1442695040888963407ull;
            rho_init[2u * i] = 0.2f + (float)((rng >> 40) * (1.0 / 16777216.0));
        }
    }
    bm_xray_cdi3d_params per = bm_xray_cdi3d_params_default(nx, ny, nz, 32u, BM_XRAY_CDI_ER, 0.9f);
    per.flags = BM_XRAY_CDI_FLAG_REAL_POS;
    CHECK(bm_cpu_xray_cdi3d_f32(amp, sup, rho_init, rho_out, errs, &per, NULL) == BM_OK, "cdi ER run");
    int mono_ok = 1;
    for (uint32_t k = 0u; k + 1u < 32u; k++) {
        if (errs[2u * (k + 1u)] > errs[2u * k] + 1e-6f) mono_ok = 0;
    }
    CHECK(mono_ok, "cdi ER monotonic non-increasing E_F at every iteration");

    // C. 3D object recovery via HIO (60 iters) + ER polish (20 iters) -> E_F < 1e-3
    float *rho_mid = (float *)malloc(vol * 2u * sizeof(float));
    bm_xray_cdi3d_params phio = bm_xray_cdi3d_params_default(nx, ny, nz, 60u, BM_XRAY_CDI_HIO, 0.9f);
    phio.flags = BM_XRAY_CDI_FLAG_REAL_POS;
    CHECK(bm_cpu_xray_cdi3d_f32(amp, sup, rho_init, rho_mid, errs, &phio, NULL) == BM_OK, "cdi HIO");
    per.n_iters = 20u;
    CHECK(bm_cpu_xray_cdi3d_f32(amp, sup, rho_mid, rho_out, errs, &per, NULL) == BM_OK, "cdi ER polish");
    CHECK(errs[2u * 19u] < 1e-3f, "cdi 3D oversampled phantom recovery E_F < 1e-3");

    // 1T == 10T parity on HIO
    float *rho_1t = (float *)malloc(vol * 2u * sizeof(float));
    phio.n_iters = 10u;
    phio.threads = 1u;
    bm_cpu_xray_cdi3d_f32(amp, sup, rho_init, rho_1t, NULL, &phio, NULL);
    phio.threads = 10u;
    bm_cpu_xray_cdi3d_f32(amp, sup, rho_init, rho_mid, NULL, &phio, NULL);
    CHECK(rel_l2_f32(rho_1t, rho_mid, vol * 2u) < 1e-5, "cdi 1T == 10T parity");

    free(rho_true); free(sup); free(amp); free(rho_out);
    free(rho_init); free(rho_mid); free(rho_1t);
}

// ---------------------------------------------------------------------------
// 6. Pillar 5: N-Beam Dynamical Electron Diffraction (Bloch-Wave)
// ---------------------------------------------------------------------------

static void test_cpu_bloch(void)
{
    // A. Exact 2-beam Darwin-Howie-Whelan Pendellosung closed form + rocking-curve symmetry + t=0 identity
    const float K = 39.87f; // 200 keV electron (lambda ~ 0.02508 A)
    const float xi_g = 350.0f;
    const float ug = K / xi_g;
    float u2[8] = {0, 0, ug, 0, ug, 0, 0, 0};
    const uint32_t ntilt = 33u, nthick = 5u;
    float sg[66], thick[5] = {0.0f, 87.5f, 175.0f, 262.5f, 500.0f};
    for (uint32_t b = 0u; b < ntilt; b++) {
        sg[2u * b + 0u] = 0.0f;
        sg[2u * b + 1u] = ((float)b - 16.0f) * 0.0005f; // symmetric around 0
    }
    float psi[33 * 5 * 2 * 2], inten[33 * 5 * 2], gam[33 * 2];
    bm_xray_bloch_params p2 = bm_xray_bloch_params_default(ntilt, 2u, nthick, K);
    CHECK(bm_cpu_xray_bloch_f32(sg, u2, thick, psi, inten, gam, &p2, NULL) == BM_OK, "2-beam bloch run");

    double max_dhw_err = 0.0, max_unit_err = 0.0, max_sym_err = 0.0, max_t0_err = 0.0;
    for (uint32_t b = 0u; b < ntilt; b++) {
        double w = (double)sg[2u * b + 1u] * (double)xi_g;
        for (uint32_t ti = 0u; ti < nthick; ti++) {
            size_t base = ((size_t)b * nthick + ti) * 2u;
            double p0_i = (double)inten[base];
            double p1_i = (double)inten[base + 1u];
            double s = sin(M_PI * (double)thick[ti] * sqrt(1.0 + w * w) / (double)xi_g);
            double ex_g = (s * s) / (1.0 + w * w);
            if (fabs(p1_i - ex_g) > max_dhw_err) max_dhw_err = fabs(p1_i - ex_g);
            if (fabs((p0_i + p1_i) - 1.0) > max_unit_err) max_unit_err = fabs((p0_i + p1_i) - 1.0);
            if (ti == 0u) {
                double e0 = fabs((double)psi[2u * base] - 1.0) + fabs((double)psi[2u * base + 1u]) + p1_i;
                if (e0 > max_t0_err) max_t0_err = e0;
            }
        }
        // Symmetric rocking curve: b vs (ntilt - 1 - b)
        uint32_t bm = ntilt - 1u - b;
        for (uint32_t ti = 0u; ti < nthick; ti++) {
            double ia = (double)inten[((size_t)b * nthick + ti) * 2u + 1u];
            double ib = (double)inten[((size_t)bm * nthick + ti) * 2u + 1u];
            if (fabs(ia - ib) > max_sym_err) max_sym_err = fabs(ia - ib);
        }
    }
    CHECK(max_dhw_err < 1e-5, "2-beam Darwin-Howie-Whelan Pendellosung < 1e-5");
    CHECK(max_unit_err < 1e-5, "2-beam unitary beam-current conservation < 1e-5");
    CHECK(max_t0_err < 1e-5, "Zero-thickness identity psi_0(0)=1, psi_g(0)=0 < 1e-5");
    CHECK(max_sym_err < 1e-6, "Centrosymmetric 2-beam rocking-curve parity < 1e-6");

    // B. Multi-beam (N = 25 & N = 55) unitary conservation + non-zero incident beam + 1T == 10T
    const uint32_t n_cases[2] = {25u, 55u};
    for (int ci = 0; ci < 2; ci++) {
        uint32_t nb = n_cases[ci], nt = 16u;
        float *um = (float *)calloc((size_t)nb * nb * 2u, sizeof(float));
        float *sgm = (float *)malloc((size_t)nt * nb * sizeof(float));
        float thm[2] = {0.0f, 180.0f};
        for (uint32_t i = 0u; i < nb; i++) {
            for (uint32_t j = i + 1u; j < nb; j++) {
                float d = (float)(j - i);
                float vr = 0.08f / (1.0f + 0.3f * d * d);
                float vi = 0.03f * sinf(0.7f * (float)(i + j)) / (1.0f + 0.3f * d * d);
                um[(i * nb + j) * 2u] = vr;     um[(i * nb + j) * 2u + 1u] = vi;
                um[(j * nb + i) * 2u] = vr;     um[(j * nb + i) * 2u + 1u] = -vi;
            }
        }
        for (uint32_t b = 0u; b < nt; b++) {
            for (uint32_t g = 0u; g < nb; g++) {
                sgm[b * nb + g] = 0.002f * ((float)g - 0.5f * (float)nb) + 0.0003f * (float)b;
            }
        }
        float *ps1 = (float *)malloc((size_t)nt * 2u * nb * 8u);
        float *ps10 = (float *)malloc((size_t)nt * 2u * nb * 8u);
        float *in1 = (float *)malloc((size_t)nt * 2u * nb * 4u);
        bm_xray_bloch_params pm = bm_xray_bloch_params_default(nt, nb, 2u, K);
        pm.incident_beam = ci == 1 ? 3u : 0u;
        pm.threads = 1u;
        CHECK(bm_cpu_xray_bloch_f32(sgm, um, thm, ps1, in1, NULL, &pm, NULL) == BM_OK, "N-beam bloch 1T");
        pm.threads = 10u;
        CHECK(bm_cpu_xray_bloch_f32(sgm, um, thm, ps10, NULL, NULL, &pm, NULL) == BM_OK, "N-beam bloch 10T");
        double u_err = 0.0;
        for (uint32_t b = 0u; b < nt; b++) {
            for (uint32_t ti = 0u; ti < 2u; ti++) {
                double sum = 0.0;
                for (uint32_t g = 0u; g < nb; g++) sum += (double)in1[((b * 2u + ti) * nb) + g];
                if (fabs(sum - 1.0) > u_err) u_err = fabs(sum - 1.0);
            }
        }
        CHECK(u_err < 1e-5, "N-beam unitary conservation sum |psi_g|^2 == 1 < 1e-5");
        CHECK(rel_l2_f32(ps1, ps10, (size_t)nt * 2u * nb * 2u) < 1e-6, "N-beam 1T == 10T parity");
        free(um); free(sgm); free(ps1); free(ps10); free(in1);
    }
}

// ---------------------------------------------------------------------------
// 7. Pillar 6: SAXS / SANS Form Factors & Percus-Yevick Structure Factor
// ---------------------------------------------------------------------------

static void test_cpu_saxs(void)
{
    // A. Rayleigh sphere exact zeros (tan(qR) = qR) + Guinier low-q law + Porod high-q envelope
    const float R = 50.0f;
    const double V = (4.0 / 3.0) * M_PI * R * R * R;
    float q_zeros[4] = {0.0f, 4.4934094579f / R, 7.7252518369f / R, 0.002f};
    float md_sp[12] = {1.0f, 1.0f / sqrtf((float)V), R, 0, 0, 0, 0, 0, R, 0, 0, 0};
    float iq[4], met[4];
    bm_xray_saxs_params psp = bm_xray_saxs_params_default(1u, 4u, BM_XRAY_SAXS_SPHERE, BM_XRAY_SAXS_PD_NONE);
    CHECK(bm_cpu_xray_saxs_f32(q_zeros, md_sp, NULL, NULL, iq, met, &psp, NULL) == BM_OK, "rayleigh sphere");
    CHECK(fabs((double)iq[0] - 1.0) < 1e-6, "Sphere P(0) == 1.0");
    CHECK(fabs((double)iq[1]) < 1e-6 && fabs((double)iq[2]) < 1e-6,
          "Rayleigh sphere exact zeros at tan(qR)=qR < 1e-6");
    // Guinier law: ln P(q) = -q^2 R_g^2 / 3 with R_g^2 = 3/5 R^2
    double rg_sp_ex = sqrt(0.6) * (double)R;
    double guin_pred = -(double)q_zeros[3] * q_zeros[3] * rg_sp_ex * rg_sp_ex / 3.0;
    double guin_meas = log((double)iq[3]);
    CHECK(fabs(guin_meas - guin_pred) / fabs(guin_pred) < 1e-3 && fabs((double)met[0] - rg_sp_ex) < 1e-4,
          "Sphere Guinier low-q law & R_g = sqrt(3/5) R");

    // Porod high-q envelope & cycle mean: mean(q^4 P(q)) -> 9 / (2 R^4)
    float q_por[256], iq_por[256];
    for (uint32_t i = 0u; i < 256u; i++) {
        // integrate over exact 4 periods of cos^2(qR) at high qR in [40*pi, 44*pi]
        q_por[i] = (float)((40.0 * M_PI + 4.0 * M_PI * ((double)i + 0.5) / 256.0) / (double)R);
    }
    bm_xray_saxs_params ppor = bm_xray_saxs_params_default(1u, 256u, BM_XRAY_SAXS_SPHERE, BM_XRAY_SAXS_PD_NONE);
    CHECK(bm_cpu_xray_saxs_f32(q_por, md_sp, NULL, NULL, iq_por, NULL, &ppor, NULL) == BM_OK, "porod sphere");
    double por_mean = 0.0, por_max = 0.0;
    for (uint32_t i = 0u; i < 256u; i++) {
        double q4p = pow((double)q_por[i], 4.0) * (double)iq_por[i];
        por_mean += q4p;
        if (q4p > por_max) por_max = q4p;
    }
    por_mean /= 256.0;
    double ex_mean = 4.5 / pow((double)R, 4.0);
    double ex_env = 9.0 / pow((double)R, 4.0);
    CHECK(fabs(por_mean - ex_mean) / ex_mean < 1e-3 && fabs(por_max - ex_env) / ex_env < 1e-2,
          "Porod high-q envelope 9/R^4 and mean 9/(2 R^4)");

    // B. Cylinder Guinier law: R_g^2 = R^2/2 + L^2/12
    const float Rc = 20.0f, Lc = 120.0f;
    const double Vc = M_PI * Rc * Rc * Lc;
    float q_cyl[2] = {0.0f, 0.002f};
    float md_cyl[12] = {1.0f, 1.0f / sqrtf((float)Vc), Rc, Lc, 0, 0, 0, 0, Rc, 0, 0, 0};
    bm_xray_saxs_params pcyl = bm_xray_saxs_params_default(1u, 2u, BM_XRAY_SAXS_CYLINDER, BM_XRAY_SAXS_PD_NONE);
    CHECK(bm_cpu_xray_saxs_f32(q_cyl, md_cyl, NULL, NULL, iq, met, &pcyl, NULL) == BM_OK, "cylinder guinier");
    double rg_cyl_ex = sqrt(0.5 * Rc * Rc + (Lc * Lc) / 12.0);
    double gc_pred = -(double)q_cyl[1] * q_cyl[1] * rg_cyl_ex * rg_cyl_ex / 3.0;
    double gc_meas = log((double)iq[1] / (double)iq[0]);
    CHECK(fabs(gc_meas - gc_pred) / fabs(gc_pred) < 1e-3 && fabs((double)met[0] - rg_cyl_ex) < 1e-4,
          "Cylinder Guinier low-q law R_g^2 = R^2/2 + L^2/12");

    // C. Percus-Yevick zero-q compressibility sum rule S_PY(0) = (1-eta)^4 / (1+2eta)^2 & dilute limit
    float etas[4] = {0.0f, 0.15f, 0.30f, 0.45f};
    float q0_arr[2] = {0.0f, 1e-6f};
    float md_py[4 * 12], iq_py[8], met_py[16];
    for (int i = 0; i < 4; i++) {
        float row[12] = {1.0f, 1.0f / sqrtf((float)V), R, 0, 0, 0, 0, etas[i], R, 0, 0, 0};
        memcpy(md_py + 12 * i, row, sizeof row);
    }
    bm_xray_saxs_params ppy = bm_xray_saxs_params_default(4u, 2u, BM_XRAY_SAXS_SPHERE, BM_XRAY_SAXS_PD_NONE);
    CHECK(bm_cpu_xray_saxs_f32(q0_arr, md_py, NULL, NULL, iq_py, met_py, &ppy, NULL) == BM_OK, "PY sum rule");
    double max_py_err = 0.0;
    for (int i = 0; i < 4; i++) {
        double e = (double)etas[i];
        double ex = pow(1.0 - e, 4.0) / pow(1.0 + 2.0 * e, 2.0);
        double er = fabs((double)iq_py[2 * i] - ex) + fabs((double)met_py[4 * i + 2] - ex);
        if (er > max_py_err) max_py_err = er;
    }
    CHECK(max_py_err < 1e-6, "Percus-Yevick S_PY(0)=(1-eta)^4/(1+2eta)^2 & dilute limit < 1e-6");

    // D. Core-shell reduces to sphere when sld_core == sld_shell + Schultz/LogNormal + 1T == 10T
    float q64[64], i_exp[64], s_exp[64];
    for (uint32_t i = 0u; i < 64u; i++) {
        q64[i] = 0.005f * (float)(i + 1u);
        i_exp[i] = 1.0f; s_exp[i] = 0.1f;
    }
    float md_cs[12] = {0.05f, 2.0f, 30.0f, 20.0f, 0, 2.0f, 0.12f, 0.18f, 50.0f, 0.02f, 0, 0};
    float md_s2[12] = {0.05f, 2.0f, 50.0f, 0, 0, 0, 0.0f, 0.18f, 50.0f, 0.02f, 0, 0};
    md_cs[6] = 0.0f; // monodisperse core-shell exact match to sphere R=50
    float iq_cs[64], iq_s2[64];
    bm_xray_saxs_params pcs = bm_xray_saxs_params_default(1u, 64u, BM_XRAY_SAXS_CORE_SHELL, BM_XRAY_SAXS_PD_NONE);
    bm_xray_saxs_params ps2 = bm_xray_saxs_params_default(1u, 64u, BM_XRAY_SAXS_SPHERE, BM_XRAY_SAXS_PD_NONE);
    CHECK(bm_cpu_xray_saxs_f32(q64, md_cs, NULL, NULL, iq_cs, NULL, &pcs, NULL) == BM_OK, "cs mono");
    CHECK(bm_cpu_xray_saxs_f32(q64, md_s2, NULL, NULL, iq_s2, NULL, &ps2, NULL) == BM_OK, "sp mono");
    CHECK(rel_l2_f32(iq_cs, iq_s2, 64u) < 1e-5, "Core-shell == sphere when d_rho_c == d_rho_s");

    // Polydisperse Schultz & LogNormal + Ellipsoid 1T == 10T
    float md_b[32 * 12], iq_1[32 * 64], iq_10[32 * 64];
    for (uint32_t m = 0u; m < 32u; m++) {
        float row[12] = {0.05f, 1.5f, 25.0f + (float)m, 30.0f, 45.0f, 0.8f, 0.15f, 0.2f, 35.0f, 0.01f, 0, 0};
        memcpy(md_b + 12 * m, row, sizeof row);
    }
    bm_xray_saxs_params pel = bm_xray_saxs_params_default(32u, 64u, BM_XRAY_SAXS_ELLIPSOID, BM_XRAY_SAXS_PD_LOGNORMAL);
    pel.threads = 1u;
    CHECK(bm_cpu_xray_saxs_f32(q64, md_b, i_exp, s_exp, iq_1, NULL, &pel, NULL) == BM_OK, "saxs ellip 1T");
    pel.threads = 10u;
    CHECK(bm_cpu_xray_saxs_f32(q64, md_b, i_exp, s_exp, iq_10, NULL, &pel, NULL) == BM_OK, "saxs ellip 10T");
    CHECK(rel_l2_f32(iq_1, iq_10, 32u * 64u) < 1e-6, "saxs 1T == 10T parity");
}

// ---------------------------------------------------------------------------
// 8. 4-Thread Concurrent CPU TSan Stress
// ---------------------------------------------------------------------------

typedef struct cpu_tsan_arg {
    uint32_t tid;
    int ok;
} cpu_tsan_arg;

static void *cpu_tsan_worker(void *raw)
{
    cpu_tsan_arg *a = (cpu_tsan_arg *)raw;
    a->ok = 1;
    float cm[12];
    fill_cm_si(cm, 0.0f, 0.0f);
    float hkl[64], at[32], fout[64];
    uint32_t ty[4] = {0, 0, 0, 0};
    for (int i = 0; i < 16; i++) {
        hkl[4*i] = (float)(i % 4 + 1); hkl[4*i+1] = (float)(i / 4); hkl[4*i+2] = 1.0f; hkl[4*i+3] = 0;
    }
    for (int j = 0; j < 4; j++) {
        float row[8] = {0.1f * j, 0.2f * j, 0.3f * j, 1.0f, 0.5f, 0, 0, 0};
        memcpy(at + 8 * j, row, sizeof row);
    }
    bm_xray_sfac_params sp = bm_xray_sfac_params_default(16u, 4u, 1u, 5.43f);
    sp.threads = 2u;
    for (int r = 0; r < 6; r++) {
        if (bm_cpu_xray_sfac_f32(hkl, at, ty, cm, NULL, NULL, fout, &sp, NULL) != BM_OK) a->ok = 0;
    }
    float q[32], iq[32], md[12] = {0.05f, 1.0f, 30.0f + (float)a->tid, 0, 0, 0, 0.1f, 0.15f, 30.0f, 0.01f, 0, 0};
    for (int i = 0; i < 32; i++) q[i] = 0.01f * (float)(i + 1);
    bm_xray_saxs_params sxp = bm_xray_saxs_params_default(1u, 32u, BM_XRAY_SAXS_SPHERE, BM_XRAY_SAXS_PD_SCHULTZ);
    sxp.threads = 2u;
    for (int r = 0; r < 6; r++) {
        if (bm_cpu_xray_saxs_f32(q, md, NULL, NULL, iq, NULL, &sxp, NULL) != BM_OK) a->ok = 0;
    }
    return NULL;
}

static void test_cpu_tsan(void)
{
    pthread_t th[4];
    cpu_tsan_arg args[4];
    for (uint32_t i = 0u; i < 4u; i++) {
        args[i].tid = i; args[i].ok = 0;
        pthread_create(&th[i], NULL, cpu_tsan_worker, &args[i]);
    }
    int all_ok = 1;
    for (uint32_t i = 0u; i < 4u; i++) {
        pthread_join(th[i], NULL);
        if (!args[i].ok) all_ok = 0;
    }
    CHECK(all_ok, "4-thread concurrent CPU stress clean");
}

// ---------------------------------------------------------------------------
// 8b. Audit Hardening Regression Tests (CPU Edge & Overflow Cases)
// ---------------------------------------------------------------------------

static void test_cpu_audit_hardening(void)
{
    // 1. sfac huge HKL (|u| > 2^29) exercises xr_vsincos_cycles_f32 double fallback
    {
        float cm[12];
        fill_cm_si(cm, 0.0f, 0.0f);
        float hkl[16] = {1e10f, 0, 0, 0, -1e10f, 0, 0, 0, 5e9f, 5e9f, 0, 0, 1, 0, 0, 0};
        float at[32];
        uint32_t ty[4] = {0, 0, 0, 0};
        for (int j = 0; j < 4; j++) {
            float row[8] = {0.25f * (float)j, 0.125f * (float)j, 0.0f, 1.0f, 0.0f, 0, 0, 0};
            memcpy(at + 8 * j, row, sizeof row);
        }
        float fout[16];
        bm_xray_sfac_params sp = bm_xray_sfac_params_default(4u, 4u, 1u, 1e4f);
        bm_xray_info inf;
        CHECK(bm_cpu_xray_sfac_f32(hkl, at, ty, cm, NULL, NULL, fout, &sp, &inf) == BM_OK,
              "audit sfac huge HKL finite");
        int fin_ok = 1;
        for (int i = 0; i < 16; i++) if (!isfinite(fout[i])) fin_ok = 0;
        CHECK(fin_ok && isfinite(inf.output_rms), "audit sfac huge HKL outputs finite");
    }

    // 2. debye 0 * Inf = NaN guard in DW exponent: (a) q=0 with sigma=1e20f, (b) q=1e20f with sigma=0 pair
    {
        float cm[12];
        fill_cm_si(cm, 0.0f, 0.0f);
        float at_a[12] = {0, 0, 0, 1e20f, 2.0f, 0, 0, 1e20f, 0, 2.0f, 0, 0.0f};
        uint32_t ty[3] = {0, 0, 0};
        float q_a[4] = {0.0f, 0.5f, 1.0f, 2.0f};
        float iq_a[4];
        bm_xray_debye_params dp = bm_xray_debye_params_default(3u, 1u, 4u, 0u);
        CHECK(bm_cpu_xray_debye_f32(at_a, ty, cm, q_a, NULL, iq_a, NULL, NULL, &dp, NULL) == BM_OK,
              "audit debye q=0 sigma=1e20 no NaN");
        double f0 = eval_cm_d(cm, 0.0);
        CHECK(fabs((double)iq_a[0] - 9.0 * f0 * f0) / (9.0 * f0 * f0) < 1e-5,
              "audit debye q=0 sigma=1e20 exact I(0)=(3*f0)^2");

        float at_b[12] = {0, 0, 0, 0.0f, 1e-20f, 0, 0, 0.0f, 2e-20f, 0, 0, 1e-10f};
        float q_b[2] = {0.0f, 1e20f};
        float iq_b[2];
        bm_xray_debye_params dp_b = bm_xray_debye_params_default(3u, 1u, 2u, 0u);
        CHECK(bm_cpu_xray_debye_f32(at_b, ty, cm, q_b, NULL, iq_b, NULL, NULL, &dp_b, NULL) == BM_OK,
              "audit debye q=1e20 s2=0 pair no NaN");
        double finf = (double)cm[8] + (double)cm[9];
        double ex_b = finf * finf * (3.0 + 2.0 * sin(1.0) / 1.0);
        CHECK(isfinite(iq_b[1]) && fabs((double)iq_b[1] - ex_b) / ex_b < 1e-4,
              "audit debye q=1e20 s2=0 exact analytical limit");
    }

    // 3. rietveld FP32 chi2 overflow rejected (not silently cast to +Inf)
    {
        float tt[8] = {20, 30, 40, 50, 60, 70, 80, 90};
        float pk[4] = {3.0f, 100.0f, 0, 0};
        float p0[16] = {1, 0, 0.1f, 0, 0.04f, 0.3f, 5.4309f, 5, 0, 0, 0, 0, 0, 0, 0, 0};
        float yo[8], wt[8], yc[8], po[16], mo[4];
        for (int i = 0; i < 8; i++) { yo[i] = 1e25f; wt[i] = 1.0f; }
        bm_xray_rietveld_params rp = bm_xray_rietveld_params_default(1u, 8u, 1u, 0u);
        CHECK(bm_cpu_xray_rietveld_f32(tt, pk, p0, yo, wt, yc, po, mo, NULL, &rp, NULL) == BM_ERR_NONFINITE,
              "audit rietveld FP32 chi2 overflow -> BM_ERR_NONFINITE");
    }

    // 4. bloch 2*K*sg FP32 diagonal overflow rejected consistently with GPU
    {
        float sg[2] = {0.0f, 1e20f};
        float um[8] = {0, 0, 0.1f, 0, 0.1f, 0, 0, 0};
        float th[1] = {0.0f};
        float psi[4];
        bm_xray_bloch_params bp = bm_xray_bloch_params_default(1u, 2u, 1u, 1e20f);
        CHECK(bm_cpu_xray_bloch_f32(sg, um, th, psi, NULL, NULL, &bp, NULL) == BM_ERR_NONFINITE,
              "audit bloch 2*K*sg FP32 overflow -> BM_ERR_NONFINITE");
    }

    // 5. saxs CORE_SHELL large r1/r2 rescaled Rg (no pow(r,5) overflow) + chi2 FP32 overflow
    {
        float qv[4] = {0.0f, 1e-12f, 2e-12f, 3e-12f};
        float md_cs[12] = {1e-25f, 1.5f, 1e10f, 1e10f, 0, 0.5f, 0, 0, 2e10f, 0, 0, 0};
        float iq[4], met[4];
        bm_xray_saxs_params pcs = bm_xray_saxs_params_default(1u, 4u, BM_XRAY_SAXS_CORE_SHELL, BM_XRAY_SAXS_PD_NONE);
        CHECK(bm_cpu_xray_saxs_f32(qv, md_cs, NULL, NULL, iq, met, &pcs, NULL) == BM_OK,
              "audit saxs CORE_SHELL large r1=1e10 finite");
        double q3 = 0.125, q5 = 0.03125;
        double ex_rg = sqrt(0.6 * 4e20 * (1.0 * q5 + 0.5) / (1.0 * q3 + 0.5));
        CHECK(isfinite(met[0]) && fabs((double)met[0] - ex_rg) / ex_rg < 1e-5,
              "audit saxs CORE_SHELL rescaled Rg exact");

        float ie[4] = {1e25f, 1e25f, 1e25f, 1e25f};
        float se[4] = {1.0f, 1.0f, 1.0f, 1.0f};
        CHECK(bm_cpu_xray_saxs_f32(qv, md_cs, ie, se, iq, met, &pcs, NULL) == BM_ERR_NONFINITE,
              "audit saxs FP32 chi2 overflow -> BM_ERR_NONFINITE");
    }
}


// ---------------------------------------------------------------------------
// 9. Hardware Suite (GPU, HETERO, AUTO, Private, Single-CB _encode, TSan)
// ---------------------------------------------------------------------------

static id<MTLBuffer> make_shared(id<MTLDevice> dev, size_t bytes)
{
    return [dev newBufferWithLength:bytes options:MTLResourceStorageModeShared];
}

static id<MTLBuffer> make_canary_buf(id<MTLDevice> dev, size_t payload_bytes,
                                     size_t off, const void *init_data)
{
    size_t total = off + payload_bytes + 64u;
    id<MTLBuffer> b = [dev newBufferWithLength:total
                                       options:MTLResourceStorageModeShared];
    uint8_t *p = (uint8_t *)b.contents;
    memset(p, 0xA5, total);
    if (init_data && payload_bytes > 0u) memcpy(p + off, init_data, payload_bytes);
    return b;
}

static int check_canaries(id<MTLBuffer> b, size_t off, size_t payload_bytes)
{
    const uint8_t *p = (const uint8_t *)b.contents;
    size_t total = b.length;
    for (size_t i = 0u; i < off; i++) if (p[i] != 0xA5) return 0;
    for (size_t i = off + payload_bytes; i < total; i++) if (p[i] != 0xA5) return 0;
    return 1;
}

static id<MTLBuffer> upload_private(id<MTLDevice> dev, id<MTLCommandQueue> q,
                                    const void *src, size_t bytes)
{
    id<MTLBuffer> stg = [dev newBufferWithBytes:src
                                         length:bytes
                                        options:MTLResourceStorageModeShared];
    id<MTLBuffer> prv = [dev newBufferWithLength:bytes
                                         options:MTLResourceStorageModePrivate];
    id<MTLCommandBuffer> cb = [q commandBuffer];
    id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
    [bl copyFromBuffer:stg sourceOffset:0 toBuffer:prv destinationOffset:0 size:bytes];
    [bl endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    return prv;
}

static void download_private(id<MTLDevice> dev, id<MTLCommandQueue> q,
                             id<MTLBuffer> prv, void *dst, size_t bytes)
{
    id<MTLBuffer> stg = [dev newBufferWithLength:bytes
                                         options:MTLResourceStorageModeShared];
    id<MTLCommandBuffer> cb = [q commandBuffer];
    id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
    [bl copyFromBuffer:prv sourceOffset:0 toBuffer:stg destinationOffset:0 size:bytes];
    [bl endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    memcpy(dst, stg.contents, bytes);
}

static bm_xray_buf xbuf(id<MTLBuffer> b, size_t off)
{
    bm_xray_buf r = {(__bridge void *)b, off};
    return r;
}

static bm_xray_buf xnull(void)
{
    bm_xray_buf r = {NULL, 0u};
    return r;
}

static void test_hw_modes_and_parity(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    char msg[256];
    bm_gpu_xray *c_cpu = NULL, *c_gpu = NULL, *c_het = NULL, *c_auto = NULL;
    CHECK(bm_gpu_xray_create((__bridge void *)dev, (__bridge void *)q,
                             BM_XRAY_CPU, &c_cpu, msg, sizeof msg) == BM_OK,
          "create CPU ctx");
    CHECK(bm_gpu_xray_create((__bridge void *)dev, (__bridge void *)q,
                             BM_XRAY_GPU, &c_gpu, msg, sizeof msg) == BM_OK,
          "create GPU ctx");
    CHECK(bm_gpu_xray_create((__bridge void *)dev, (__bridge void *)q,
                             BM_XRAY_HETERO, &c_het, msg, sizeof msg) == BM_OK,
          "create HETERO ctx");
    CHECK(bm_gpu_xray_create((__bridge void *)dev, (__bridge void *)q,
                             BM_XRAY_AUTO, &c_auto, msg, sizeof msg) == BM_OK,
          "create AUTO ctx");

    // set_split validation
    CHECK(bm_gpu_xray_set_split(NULL, 0.5f) == BM_ERR_ARG, "set_split null");
    CHECK(bm_gpu_xray_set_split(c_het, NAN) == BM_ERR_NONFINITE, "set_split NaN");
    CHECK(bm_gpu_xray_set_split(c_het, -0.1f) == BM_ERR_RANGE, "set_split neg");
    CHECK(bm_gpu_xray_set_split(c_het, 1.0f) == BM_ERR_RANGE, "set_split 1.0");
    CHECK(bm_gpu_xray_set_split(c_het, 0.5f) == BM_OK, "set_split 0.5");
    CHECK(bm_gpu_xray_set_split(c_het, 0.0f) == BM_OK, "set_split reset");

    bm_gpu_xray *ctxs[4] = {c_cpu, c_gpu, c_het, c_auto};

    // ---- Pillar 1: sfac (aniso + f_obs + R-factor) ----
    {
        const uint32_t nh = 512u, na = 64u, nt = 2u;
        float *hkl = (float *)calloc(nh * 4u, sizeof(float));
        float *at = (float *)calloc(na * 8u, sizeof(float));
        uint32_t *ty = (uint32_t *)calloc(na, sizeof(uint32_t));
        float cm[24];
        fill_cm_si(cm, 0.25f, 0.33f);
        fill_cm_cu(cm + 12, -1.5f, 0.58f);
        float *aniso = (float *)calloc(na * 8u, sizeof(float));
        float *fobs = (float *)calloc(nh, sizeof(float));
        for (uint32_t i = 0u; i < nh; i++) {
            hkl[4u * i] = (float)((int)(i % 9u) - 4);
            hkl[4u * i + 1u] = (float)((int)((i / 9u) % 9u) - 4);
            hkl[4u * i + 2u] = (float)((int)((i / 81u) % 7u) - 3);
            fobs[i] = 10.0f + 0.05f * (float)i;
        }
        for (uint32_t j = 0u; j < na; j++) {
            at[8u * j] = (float)((j * 13u) % 97u) / 97.0f;
            at[8u * j + 1u] = (float)((j * 29u) % 89u) / 89.0f;
            at[8u * j + 2u] = (float)((j * 41u) % 83u) / 83.0f;
            at[8u * j + 3u] = 0.85f + 0.15f * (float)(j & 1u);
            at[8u * j + 4u] = 0.5f + 0.02f * (float)j;
            ty[j] = j & 1u;
            aniso[8u * j] = 0.012f; aniso[8u * j + 1u] = 0.015f; aniso[8u * j + 2u] = 0.010f;
            aniso[8u * j + 3u] = 0.001f; aniso[8u * j + 4u] = -0.001f; aniso[8u * j + 5u] = 0.0005f;
        }
        bm_xray_sfac_params sp = bm_xray_sfac_params_default(nh, na, nt, 8.2f);
        float *fref = (float *)malloc(nh * 4u * sizeof(float));
        bm_xray_info iref;
        CHECK(bm_cpu_xray_sfac_f32(hkl, at, ty, cm, aniso, fobs, fref, &sp, &iref) == BM_OK,
              "hw sfac cpu ref");

        id<MTLBuffer> b_hkl = [dev newBufferWithBytes:hkl length:nh * 16u options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_at = [dev newBufferWithBytes:at length:na * 32u options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_ty = [dev newBufferWithBytes:ty length:na * 4u options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_cm = [dev newBufferWithBytes:cm length:sizeof cm options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_an = [dev newBufferWithBytes:aniso length:na * 32u options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_fo = [dev newBufferWithBytes:fobs length:nh * 4u options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_out = make_shared(dev, nh * 16u);

        // check_range before CPU dispatch
        id<MTLBuffer> b_tiny = make_shared(dev, 16u);
        CHECK(bm_gpu_xray_sfac_f32(c_cpu, xbuf(b_hkl, 0), xbuf(b_at, 0), xbuf(b_ty, 0),
                                   xbuf(b_cm, 0), xbuf(b_an, 0), xbuf(b_fo, 0),
                                   xbuf(b_tiny, 0), &sp, NULL) == BM_ERR_ARG,
              "check_range before CPU sfac undersized");
        CHECK(bm_gpu_xray_sfac_f32(c_cpu, xbuf(b_hkl, 2u), xbuf(b_at, 0), xbuf(b_ty, 0),
                                   xbuf(b_cm, 0), xbuf(b_an, 0), xbuf(b_fo, 0),
                                   xbuf(b_out, 0), &sp, NULL) == BM_ERR_ARG,
              "check_range before CPU sfac unaligned");
        CHECK(bm_gpu_xray_sfac_f32(c_cpu, xbuf(b_out, 0), xbuf(b_at, 0), xbuf(b_ty, 0),
                                   xbuf(b_cm, 0), xbuf(b_an, 0), xbuf(b_fo, 0),
                                   xbuf(b_out, 0), &sp, NULL) == BM_ERR_ARG,
              "check_range before CPU sfac overlap");

        for (int mi = 0; mi < 4; mi++) {
            memset(b_out.contents, 0, nh * 16u);
            bm_xray_info inf;
            CHECK(bm_gpu_xray_sfac_f32(ctxs[mi], xbuf(b_hkl, 0), xbuf(b_at, 0), xbuf(b_ty, 0),
                                       xbuf(b_cm, 0), xbuf(b_an, 0), xbuf(b_fo, 0),
                                       xbuf(b_out, 0), &sp, &inf) == BM_OK,
                  "hw sfac mode run");
            CHECK(rel_l2_f32((const float *)b_out.contents, fref, nh * 4u) < 2e-5,
                  "hw sfac parity vs CPU ref");
            CHECK(fabs(inf.aux_value - iref.aux_value) < 1e-4 &&
                  fabs(inf.total_value - iref.total_value) / (fabs(iref.total_value) + 1e-6) < 1e-4,
                  "hw sfac R-factor & total intensity parity");
        }
        free(hkl); free(at); free(ty); free(aniso); free(fobs); free(fref);
    }

    // ---- Pillar 2: debye (small n=2, 4, 6 + medium n=96 with sq, gr, Lorch) ----
    {
        const uint32_t sizes[4] = {2u, 4u, 6u, 96u};
        for (int si = 0; si < 4; si++) {
            uint32_t na = sizes[si], nq = 64u, nr = 64u;
            float *at = (float *)calloc(na * 4u, sizeof(float));
            uint32_t *ty = (uint32_t *)calloc(na, sizeof(uint32_t));
            float cm[12];
            fill_cm_cu(cm, 0.0f, 0.0f);
            float qv[64], rv[64];
            for (uint32_t j = 0u; j < na; j++) {
                at[4u * j] = 2.5f * (float)(j % 5u);
                at[4u * j + 1u] = 2.5f * (float)((j / 5u) % 5u);
                at[4u * j + 2u] = 2.5f * (float)(j / 25u);
                at[4u * j + 3u] = 1.0f;
            }
            for (uint32_t i = 0u; i < nq; i++) qv[i] = 0.25f * (float)i;
            for (uint32_t i = 0u; i < nr; i++) rv[i] = 0.15f * (float)(i + 1u);
            bm_xray_debye_params dp = bm_xray_debye_params_default(na, 1u, nq, nr);
            dp.flags = BM_XRAY_DEBYE_FLAG_LORCH;
            float iq_ref[64], sq_ref[64], gr_ref[64];
            CHECK(bm_cpu_xray_debye_f32(at, ty, cm, qv, rv, iq_ref, sq_ref, gr_ref, &dp, NULL) == BM_OK,
                  "hw debye cpu ref");

            id<MTLBuffer> b_at = [dev newBufferWithBytes:at length:na * 16u options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_ty = [dev newBufferWithBytes:ty length:na * 4u options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_cm = [dev newBufferWithBytes:cm length:sizeof cm options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_q = [dev newBufferWithBytes:qv length:sizeof qv options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_r = [dev newBufferWithBytes:rv length:sizeof rv options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_iq = make_shared(dev, sizeof iq_ref);
            id<MTLBuffer> b_sq = make_shared(dev, sizeof sq_ref);
            id<MTLBuffer> b_gr = make_shared(dev, sizeof gr_ref);

            for (int mi = 0; mi < 4; mi++) {
                CHECK(bm_gpu_xray_debye_f32(ctxs[mi], xbuf(b_at, 0), xbuf(b_ty, 0),
                                            xbuf(b_cm, 0), xbuf(b_q, 0), xbuf(b_r, 0),
                                            xbuf(b_iq, 0), xbuf(b_sq, 0), xbuf(b_gr, 0),
                                            &dp, NULL) == BM_OK,
                      "hw debye mode run");
                CHECK(rel_l2_f32((const float *)b_iq.contents, iq_ref, nq) < 2e-5 &&
                      rel_l2_f32((const float *)b_sq.contents, sq_ref, nq) < 5e-5 &&
                      rel_l2_f32((const float *)b_gr.contents, gr_ref, nr) < 5e-5,
                      "hw debye iq/sq/gr parity");
            }
            free(at); free(ty);
        }
    }

    // ---- Pillar 3: rietveld (synthesis + jac AND LM refinement) ----
    {
        const uint32_t nb = 16u, np = 256u, nk = 16u;
        float tth[256];
        for (uint32_t i = 0u; i < np; i++) tth[i] = 15.0f + 90.0f * (float)i / (float)(np - 1u);
        float *pks = (float *)calloc(nk * 4u, sizeof(float));
        for (uint32_t k = 0u; k < nk; k++) {
            pks[k * 4u + 0u] = 3.0f + 2.5f * (float)k; // q2_ref = h^2+k^2+l^2
            pks[k * 4u + 1u] = 120.0f + 25.0f * (float)(k % 5u);
        }
        float *p_true = (float *)calloc(nb * 16u, sizeof(float));
        float *p_init = (float *)calloc(nb * 16u, sizeof(float));
        float *y_obs = (float *)calloc(nb * np, sizeof(float));
        float *wts = (float *)calloc(nb * np, sizeof(float));
        float *p_dummy = (float *)calloc(nb * 16u, sizeof(float));
        for (uint32_t b = 0u; b < nb; b++) {
            float tr[16] = {2.0f + 0.05f * (float)b, 0.04f, 0.12f, -0.02f, 0.04f,
                            0.35f, 5.4309f + 0.004f * (float)b,
                            22.0f, -4.0f, 1.5f, -0.4f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            memcpy(p_true + b * 16u, tr, sizeof tr);
            float in[16] = {tr[0] * 0.90f, tr[1] - 0.03f, tr[2] * 1.10f, tr[3] + 0.01f,
                            tr[4] * 1.10f, 0.30f, tr[6] * 0.999f,
                            18.0f, -2.0f, 0.8f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            memcpy(p_init + b * 16u, in, sizeof in);
            for (uint32_t i = 0u; i < np; i++) wts[b * np + i] = 1.0f;
        }
        bm_xray_rietveld_params rp0 = bm_xray_rietveld_params_default(nb, np, nk, 0u);
        rp0.n_bg = 4u;
        CHECK(bm_cpu_xray_rietveld_f32(tth, pks, p_true, NULL, NULL, y_obs, p_dummy, NULL, NULL, &rp0, NULL) == BM_OK,
              "hw riet synth");
        bm_xray_rietveld_params rp = bm_xray_rietveld_params_default(nb, np, nk, 10u);
        rp.n_bg = 4u;
        float *yc_ref = (float *)malloc(nb * np * 4u);
        float *po_ref = (float *)malloc(nb * 16u * 4u);
        float *mo_ref = (float *)malloc(nb * 4u * 4u);
        float *ja_ref = (float *)malloc(nb * np * 16u * 4u);
        CHECK(bm_cpu_xray_rietveld_f32(tth, pks, p_init, y_obs, wts, yc_ref, po_ref, mo_ref, ja_ref, &rp, NULL) == BM_OK,
              "hw riet lm ref");

        id<MTLBuffer> b_tt = [dev newBufferWithBytes:tth length:sizeof tth options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_pk = [dev newBufferWithBytes:pks length:nk * 16u options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_pi = [dev newBufferWithBytes:p_init length:nb * 64u options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_yo = [dev newBufferWithBytes:y_obs length:nb * np * 4u options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_wt = [dev newBufferWithBytes:wts length:nb * np * 4u options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_yc = make_shared(dev, nb * np * 4u);
        id<MTLBuffer> b_po = make_shared(dev, nb * 64u);
        id<MTLBuffer> b_mo = make_shared(dev, nb * 16u);
        id<MTLBuffer> b_ja = make_shared(dev, nb * np * 64u);

        for (int mi = 0; mi < 4; mi++) {
            CHECK(bm_gpu_xray_rietveld_f32(ctxs[mi], xbuf(b_tt, 0), xbuf(b_pk, 0),
                                           xbuf(b_pi, 0), xbuf(b_yo, 0), xbuf(b_wt, 0),
                                           xbuf(b_yc, 0), xbuf(b_po, 0), xbuf(b_mo, 0),
                                           xbuf(b_ja, 0), &rp, NULL) == BM_OK,
                  "hw riet mode run");
            CHECK(rel_l2_f32((const float *)b_yc.contents, yc_ref, nb * np) < 2e-4 &&
                  rel_l2_f32((const float *)b_po.contents, po_ref, nb * 16u) < 5e-4 &&
                  rel_l2_f32((const float *)b_ja.contents, ja_ref, nb * np * 16u) < 5e-4,
                  "hw riet y_calc/params/jac parity");
        }
        free(pks); free(p_true); free(p_init); free(p_dummy); free(y_obs); free(wts);
        free(yc_ref); free(po_ref); free(mo_ref); free(ja_ref);
    }

    // ---- Pillar 4: cdi3d (16^3 ER/HIO/RAAR + 32^3 HIO) ----
    {
        const uint32_t dims[2] = {16u, 32u};
        for (int di = 0; di < 2; di++) {
            uint32_t n = dims[di];
            size_t vol = (size_t)n * n * n;
            float *amp = (float *)malloc(vol * 4u);
            uint32_t *sup = (uint32_t *)calloc(vol, 4u);
            float *rho0 = (float *)calloc(vol * 2u, 4u);
            for (uint32_t z = 0u; z < n; z++) {
                for (uint32_t y = 0u; y < n; y++) {
                    for (uint32_t x = 0u; x < n; x++) {
                        size_t id = ((size_t)z * n + y) * n + x;
                        int inside = (x >= n / 4u && x < (3u * n) / 4u &&
                                      y >= n / 4u && y < (3u * n) / 4u &&
                                      z >= n / 4u && z < (3u * n) / 4u);
                        sup[id] = (uint32_t)inside;
                        if (inside) {
                            rho0[2u * id] = 0.5f + 0.17f * sinf(0.37f * (float)x + 0.71f * (float)y + 1.13f * (float)z);
                            rho0[2u * id + 1u] = 0.13f * cosf(0.53f * (float)x - 0.41f * (float)y + 0.89f * (float)z);
                        }
                        amp[id] = 1.0f + 0.1f * (float)((id * 17u) % 23u);
                    }
                }
            }
            bm_xray_cdi_algo algos[3] = {BM_XRAY_CDI_ER, BM_XRAY_CDI_HIO, BM_XRAY_CDI_RAAR};
            int n_alg = di == 0 ? 3 : 1;
            id<MTLBuffer> b_am = [dev newBufferWithBytes:amp length:vol * 4u options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_su = [dev newBufferWithBytes:sup length:vol * 4u options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_r0 = [dev newBufferWithBytes:rho0 length:vol * 8u options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_ro = make_shared(dev, vol * 8u);
            id<MTLBuffer> b_er = make_shared(dev, 8u * 8u);
            float *rref = (float *)malloc(vol * 8u);
            float eref[16];
            for (int ai = 0; ai < n_alg; ai++) {
                bm_xray_cdi3d_params cp = bm_xray_cdi3d_params_default(n, n, n, 8u, algos[ai], 0.9f);
                cp.flags = BM_XRAY_CDI_FLAG_REAL_POS;
                bm_xray_info iref;
                CHECK(bm_cpu_xray_cdi3d_f32(amp, sup, rho0, rref, eref, &cp, &iref) == BM_OK,
                      "hw cdi cpu ref");
                for (int mi = 0; mi < 4; mi++) {
                    bm_xray_info inf;
                    CHECK(bm_gpu_xray_cdi3d_f32(ctxs[mi], xbuf(b_am, 0), xbuf(b_su, 0),
                                                xbuf(b_r0, 0), xbuf(b_ro, 0), xbuf(b_er, 0),
                                                &cp, &inf) == BM_OK,
                          "hw cdi mode run");
                    double er1 = rel_l2_f32((const float *)b_ro.contents, rref, vol * 2u);
                    double er2 = rel_l2_f32((const float *)b_er.contents, eref, 16u);
                    double er3 = fabs(inf.total_value - iref.total_value) / (fabs(iref.total_value) + 1e-6);
                    CHECK(er1 < 5e-4 && er2 < 5e-4 && er3 < 5e-4,
                          "hw cdi rho/errors/energy parity");
                }
            }
            free(amp); free(sup); free(rho0); free(rref);
        }
    }

    // ---- Pillar 5: bloch (ALL 3 GPU tiers: N=2, 19, 25, 49, 55) ----
    {
        const uint32_t nb_list[5] = {2u, 19u, 25u, 49u, 55u};
        const uint32_t inc_list[5] = {0u, 0u, 2u, 0u, 3u};
        for (int ci = 0; ci < 5; ci++) {
            uint32_t nb = nb_list[ci], nt = 16u, nth = 3u;
            float *um = (float *)calloc((size_t)nb * nb * 2u, 4u);
            float *sg = (float *)malloc((size_t)nt * nb * 4u);
            float th[3] = {0.0f, 120.0f, 310.0f};
            for (uint32_t i = 0u; i < nb; i++) {
                for (uint32_t j = i + 1u; j < nb; j++) {
                    float d = (float)(j - i);
                    float vr = 0.08f / (1.0f + 0.35f * d * d);
                    float vi = 0.03f * sinf(0.6f * (float)(i + j)) / (1.0f + 0.35f * d * d);
                    um[(i * nb + j) * 2u] = vr;     um[(i * nb + j) * 2u + 1u] = vi;
                    um[(j * nb + i) * 2u] = vr;     um[(j * nb + i) * 2u + 1u] = -vi;
                }
            }
            for (uint32_t b = 0u; b < nt; b++) {
                for (uint32_t g = 0u; g < nb; g++) {
                    sg[b * nb + g] = 0.002f * ((float)g - 0.5f * (float)nb) + 0.00025f * (float)b;
                }
            }
            bm_xray_bloch_params bp = bm_xray_bloch_params_default(nt, nb, nth, 39.87f);
            bp.incident_beam = inc_list[ci];
            size_t n_psi = (size_t)nt * nth * nb * 2u;
            size_t n_int = (size_t)nt * nth * nb;
            float *pref = (float *)malloc(n_psi * 4u);
            float *iref = (float *)malloc(n_int * 4u);
            float *gref = (float *)malloc((size_t)nt * nb * 4u);
            CHECK(bm_cpu_xray_bloch_f32(sg, um, th, pref, iref, gref, &bp, NULL) == BM_OK,
                  "hw bloch cpu ref");

            id<MTLBuffer> b_sg = [dev newBufferWithBytes:sg length:(size_t)nt * nb * 4u options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_um = [dev newBufferWithBytes:um length:(size_t)nb * nb * 8u options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_th = [dev newBufferWithBytes:th length:sizeof th options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_ps = make_shared(dev, n_psi * 4u);
            id<MTLBuffer> b_in = make_shared(dev, n_int * 4u);
            id<MTLBuffer> b_gm = make_shared(dev, (size_t)nt * nb * 4u);

            for (int mi = 0; mi < 4; mi++) {
                CHECK(bm_gpu_xray_bloch_f32(ctxs[mi], xbuf(b_sg, 0), xbuf(b_um, 0),
                                            xbuf(b_th, 0), xbuf(b_ps, 0), xbuf(b_in, 0),
                                            xbuf(b_gm, 0), &bp, NULL) == BM_OK,
                      "hw bloch mode run");
                CHECK(rel_l2_f32((const float *)b_ps.contents, pref, n_psi) < 5e-4 &&
                      rel_l2_f32((const float *)b_in.contents, iref, n_int) < 5e-4 &&
                      rel_l2_f32((const float *)b_gm.contents, gref, (size_t)nt * nb) < 5e-4,
                      "hw bloch psi/intensity/gamma parity");
            }
            free(um); free(sg); free(pref); free(iref); free(gref);
        }
    }

    // ---- Pillar 6: saxs (all 4 shapes x PD modes + chi^2 metrics) ----
    {
        const bm_xray_saxs_shape sh_list[4] = {
            BM_XRAY_SAXS_SPHERE, BM_XRAY_SAXS_CORE_SHELL,
            BM_XRAY_SAXS_CYLINDER, BM_XRAY_SAXS_ELLIPSOID
        };
        const bm_xray_saxs_pd pd_list[4] = {
            BM_XRAY_SAXS_PD_SCHULTZ, BM_XRAY_SAXS_PD_LOGNORMAL,
            BM_XRAY_SAXS_PD_NONE, BM_XRAY_SAXS_PD_SCHULTZ
        };
        const uint32_t nm = 64u, nq = 64u;
        float qv[64], iexp[64], sexp[64];
        for (uint32_t i = 0u; i < nq; i++) {
            qv[i] = 0.005f * (float)(i + 1u);
            iexp[i] = 1.0f / (1.0f + 50.0f * qv[i] * qv[i]);
            sexp[i] = 0.05f;
        }
        float *md = (float *)calloc(nm * 12u, 4u);
        for (uint32_t m = 0u; m < nm; m++) {
            float row[12] = {0.08f, 1.2f, 22.0f + 0.5f * (float)m, 28.0f, 38.0f,
                             0.7f, 0.14f, 0.22f, 30.0f + 0.2f * (float)m, 0.01f, 0, 0};
            memcpy(md + m * 12u, row, sizeof row);
        }
        id<MTLBuffer> b_q = [dev newBufferWithBytes:qv length:sizeof qv options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_md = [dev newBufferWithBytes:md length:nm * 48u options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_ie = [dev newBufferWithBytes:iexp length:sizeof iexp options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_se = [dev newBufferWithBytes:sexp length:sizeof sexp options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_iq = make_shared(dev, nm * nq * 4u);
        id<MTLBuffer> b_mt = make_shared(dev, nm * 16u);
        float *iq_ref = (float *)malloc(nm * nq * 4u);
        float *mt_ref = (float *)malloc(nm * 16u);

        for (int si = 0; si < 4; si++) {
            bm_xray_saxs_params sp = bm_xray_saxs_params_default(nm, nq, sh_list[si], pd_list[si]);
            CHECK(bm_cpu_xray_saxs_f32(qv, md, iexp, sexp, iq_ref, mt_ref, &sp, NULL) == BM_OK,
                  "hw saxs cpu ref");
            for (int mi = 0; mi < 4; mi++) {
                CHECK(bm_gpu_xray_saxs_f32(ctxs[mi], xbuf(b_q, 0), xbuf(b_md, 0),
                                           xbuf(b_ie, 0), xbuf(b_se, 0),
                                           xbuf(b_iq, 0), xbuf(b_mt, 0), &sp, NULL) == BM_OK,
                      "hw saxs mode run");
                double e1 = rel_l2_f32((const float *)b_iq.contents, iq_ref, nm * nq);
                double e2 = rel_l2_f32((const float *)b_mt.contents, mt_ref, nm * 4u);
                CHECK(e1 < 5e-5 && e2 < 5e-5,
                      "hw saxs iq/metrics parity");
            }
        }
        free(md); free(iq_ref); free(mt_ref);
    }

    bm_gpu_xray_free(c_cpu);
    bm_gpu_xray_free(c_gpu);
    bm_gpu_xray_free(c_het);
    bm_gpu_xray_free(c_auto);
}

static void test_hw_private_and_nonfinite(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    char msg[256];
    bm_gpu_xray *c_cpu = NULL, *c_gpu = NULL, *c_het = NULL, *c_auto = NULL;
    bm_gpu_xray_create((__bridge void *)dev, (__bridge void *)q, BM_XRAY_CPU, &c_cpu, msg, sizeof msg);
    bm_gpu_xray_create((__bridge void *)dev, (__bridge void *)q, BM_XRAY_GPU, &c_gpu, msg, sizeof msg);
    bm_gpu_xray_create((__bridge void *)dev, (__bridge void *)q, BM_XRAY_HETERO, &c_het, msg, sizeof msg);
    bm_gpu_xray_create((__bridge void *)dev, (__bridge void *)q, BM_XRAY_AUTO, &c_auto, msg, sizeof msg);

    // 1. sfac private matrix + NONFINITE > RANGE (info == NULL & info != NULL)
    {
        float hkl[16] = {1, 0, 0, 0, 2, 0, 0, 0, 1, 1, 1, 0, 0, 2, 2, 0};
        float at[16] = {0, 0, 0, 1, 0.5f, 0, 0, 0, 0.25f, 0.25f, 0.25f, 1, 0.5f, 0, 0, 0};
        uint32_t ty[2] = {0, 0};
        float cm[12];
        fill_cm_si(cm, 0, 0);
        bm_xray_sfac_params sp = bm_xray_sfac_params_default(4u, 2u, 1u, 5.43f);
        id<MTLBuffer> p_hkl = upload_private(dev, q, hkl, sizeof hkl);
        id<MTLBuffer> p_at = upload_private(dev, q, at, sizeof at);
        id<MTLBuffer> p_ty = upload_private(dev, q, ty, sizeof ty);
        id<MTLBuffer> p_cm = upload_private(dev, q, cm, sizeof cm);
        id<MTLBuffer> p_out = [dev newBufferWithLength:sizeof hkl options:MTLResourceStorageModePrivate];

        CHECK(bm_gpu_xray_sfac_f32(c_cpu, xbuf(p_hkl, 0), xbuf(p_at, 0), xbuf(p_ty, 0),
                                   xbuf(p_cm, 0), xnull(), xnull(), xbuf(p_out, 0), &sp, NULL) == BM_ERR_ARG,
              "sfac CPU rejects private");
        CHECK(bm_gpu_xray_sfac_f32(c_het, xbuf(p_hkl, 0), xbuf(p_at, 0), xbuf(p_ty, 0),
                                   xbuf(p_cm, 0), xnull(), xnull(), xbuf(p_out, 0), &sp, NULL) == BM_ERR_ARG,
              "sfac HETERO rejects private");
        CHECK(bm_gpu_xray_sfac_f32(c_gpu, xbuf(p_hkl, 0), xbuf(p_at, 0), xbuf(p_ty, 0),
                                   xbuf(p_cm, 0), xnull(), xnull(), xbuf(p_out, 0), &sp, NULL) == BM_OK,
              "sfac GPU accepts private");
        CHECK(bm_gpu_xray_sfac_f32(c_auto, xbuf(p_hkl, 0), xbuf(p_at, 0), xbuf(p_ty, 0),
                                   xbuf(p_cm, 0), xnull(), xnull(), xbuf(p_out, 0), &sp, NULL) == BM_OK,
              "sfac AUTO accepts private");

        // NONFINITE > RANGE on private: occ = -1 (RANGE) + hkl[0] = NAN (NONFINITE)
        float hkl_nan[16]; memcpy(hkl_nan, hkl, sizeof hkl); hkl_nan[0] = NAN;
        float at_bad[16]; memcpy(at_bad, at, sizeof at); at_bad[3] = -1.0f;
        id<MTLBuffer> p_hnan = upload_private(dev, q, hkl_nan, sizeof hkl_nan);
        id<MTLBuffer> p_abad = upload_private(dev, q, at_bad, sizeof at_bad);
        bm_xray_info inf;
        CHECK(bm_gpu_xray_sfac_f32(c_gpu, xbuf(p_hnan, 0), xbuf(p_abad, 0), xbuf(p_ty, 0),
                                   xbuf(p_cm, 0), xnull(), xnull(), xbuf(p_out, 0), &sp, NULL) == BM_ERR_NONFINITE,
              "sfac private NONFINITE > RANGE (info == NULL)");
        CHECK(bm_gpu_xray_sfac_f32(c_gpu, xbuf(p_hnan, 0), xbuf(p_abad, 0), xbuf(p_ty, 0),
                                   xbuf(p_cm, 0), xnull(), xnull(), xbuf(p_out, 0), &sp, &inf) == BM_ERR_NONFINITE,
              "sfac private NONFINITE > RANGE (info != NULL)");
        CHECK(bm_gpu_xray_sfac_f32(c_gpu, xbuf(p_hkl, 0), xbuf(p_abad, 0), xbuf(p_ty, 0),
                                   xbuf(p_cm, 0), xnull(), xnull(), xbuf(p_out, 0), &sp, NULL) == BM_ERR_RANGE,
              "sfac private RANGE (info == NULL)");
    }

    // 2. debye private + NONFINITE > RANGE
    {
        float at[8] = {0, 0, 0, 1, 2.5f, 0, 0, 1};
        uint32_t ty[2] = {0, 0};
        float cm[12]; fill_cm_cu(cm, 0, 0);
        float qv[4] = {0, 1, 2, 3}, rv[4] = {0.5f, 1.0f, 1.5f, 2.0f};
        bm_xray_debye_params dp = bm_xray_debye_params_default(2u, 1u, 4u, 4u);
        id<MTLBuffer> p_at = upload_private(dev, q, at, sizeof at);
        id<MTLBuffer> p_ty = upload_private(dev, q, ty, sizeof ty);
        id<MTLBuffer> p_cm = upload_private(dev, q, cm, sizeof cm);
        id<MTLBuffer> p_q = upload_private(dev, q, qv, sizeof qv);
        id<MTLBuffer> p_r = upload_private(dev, q, rv, sizeof rv);
        id<MTLBuffer> p_iq = [dev newBufferWithLength:sizeof qv options:MTLResourceStorageModePrivate];
        id<MTLBuffer> p_gr = [dev newBufferWithLength:sizeof rv options:MTLResourceStorageModePrivate];

        CHECK(bm_gpu_xray_debye_f32(c_cpu, xbuf(p_at, 0), xbuf(p_ty, 0), xbuf(p_cm, 0),
                                    xbuf(p_q, 0), xbuf(p_r, 0), xbuf(p_iq, 0), xnull(), xbuf(p_gr, 0),
                                    &dp, NULL) == BM_ERR_ARG, "debye CPU rejects private");
        CHECK(bm_gpu_xray_debye_f32(c_het, xbuf(p_at, 0), xbuf(p_ty, 0), xbuf(p_cm, 0),
                                    xbuf(p_q, 0), xbuf(p_r, 0), xbuf(p_iq, 0), xnull(), xbuf(p_gr, 0),
                                    &dp, NULL) == BM_ERR_ARG, "debye HETERO rejects private");
        CHECK(bm_gpu_xray_debye_f32(c_auto, xbuf(p_at, 0), xbuf(p_ty, 0), xbuf(p_cm, 0),
                                    xbuf(p_q, 0), xbuf(p_r, 0), xbuf(p_iq, 0), xnull(), xbuf(p_gr, 0),
                                    &dp, NULL) == BM_OK, "debye AUTO accepts private");

        float q_bad[4] = {-1.0f, 1, 2, 3}, at_nan[8]; memcpy(at_nan, at, sizeof at); at_nan[0] = NAN;
        id<MTLBuffer> p_qbad = upload_private(dev, q, q_bad, sizeof q_bad);
        id<MTLBuffer> p_anan = upload_private(dev, q, at_nan, sizeof at_nan);
        bm_xray_info inf;
        CHECK(bm_gpu_xray_debye_f32(c_gpu, xbuf(p_anan, 0), xbuf(p_ty, 0), xbuf(p_cm, 0),
                                    xbuf(p_qbad, 0), xbuf(p_r, 0), xbuf(p_iq, 0), xnull(), xbuf(p_gr, 0),
                                    &dp, NULL) == BM_ERR_NONFINITE, "debye private NONFINITE > RANGE (NULL)");
        CHECK(bm_gpu_xray_debye_f32(c_gpu, xbuf(p_anan, 0), xbuf(p_ty, 0), xbuf(p_cm, 0),
                                    xbuf(p_qbad, 0), xbuf(p_r, 0), xbuf(p_iq, 0), xnull(), xbuf(p_gr, 0),
                                    &dp, &inf) == BM_ERR_NONFINITE, "debye private NONFINITE > RANGE (!NULL)");
        CHECK(bm_gpu_xray_debye_f32(c_gpu, xbuf(p_at, 0), xbuf(p_ty, 0), xbuf(p_cm, 0),
                                    xbuf(p_qbad, 0), xbuf(p_r, 0), xbuf(p_iq, 0), xnull(), xbuf(p_gr, 0),
                                    &dp, NULL) == BM_ERR_RANGE, "debye private RANGE");
    }

    // 3. rietveld private + NONFINITE > RANGE
    {
        float tth[8] = {20, 30, 40, 50, 60, 70, 80, 90};
        float pks[4] = {3.0f, 100.0f, 0.0f, 0.0f};
        float p0[16] = {1, 0, 0.1f, 0, 0.04f, 0.3f, 5.4309f, 5, 0, 0, 0, 0, 0, 0, 0, 0};
        bm_xray_rietveld_params rp = bm_xray_rietveld_params_default(1u, 8u, 1u, 0u);
        id<MTLBuffer> p_tt = upload_private(dev, q, tth, sizeof tth);
        id<MTLBuffer> p_pk = upload_private(dev, q, pks, sizeof pks);
        id<MTLBuffer> p_pi = upload_private(dev, q, p0, sizeof p0);
        id<MTLBuffer> p_yc = [dev newBufferWithLength:sizeof tth options:MTLResourceStorageModePrivate];
        id<MTLBuffer> p_po = [dev newBufferWithLength:sizeof p0 options:MTLResourceStorageModePrivate];

        CHECK(bm_gpu_xray_rietveld_f32(c_cpu, xbuf(p_tt, 0), xbuf(p_pk, 0), xbuf(p_pi, 0),
                                       xnull(), xnull(), xbuf(p_yc, 0), xbuf(p_po, 0), xnull(), xnull(),
                                       &rp, NULL) == BM_ERR_ARG, "riet CPU rejects private");
        CHECK(bm_gpu_xray_rietveld_f32(c_het, xbuf(p_tt, 0), xbuf(p_pk, 0), xbuf(p_pi, 0),
                                       xnull(), xnull(), xbuf(p_yc, 0), xbuf(p_po, 0), xnull(), xnull(),
                                       &rp, NULL) == BM_ERR_ARG, "riet HETERO rejects private");
        CHECK(bm_gpu_xray_rietveld_f32(c_auto, xbuf(p_tt, 0), xbuf(p_pk, 0), xbuf(p_pi, 0),
                                       xnull(), xnull(), xbuf(p_yc, 0), xbuf(p_po, 0), xnull(), xnull(),
                                       &rp, NULL) == BM_OK, "riet AUTO accepts private");

        float tth_bad[8] = {0.0f, 30, 40, 50, 60, 70, 80, 90};
        float p0_nan[16]; memcpy(p0_nan, p0, sizeof p0); p0_nan[0] = NAN;
        id<MTLBuffer> p_tbad = upload_private(dev, q, tth_bad, sizeof tth_bad);
        id<MTLBuffer> p_pnan = upload_private(dev, q, p0_nan, sizeof p0_nan);
        bm_xray_info inf;
        CHECK(bm_gpu_xray_rietveld_f32(c_gpu, xbuf(p_tbad, 0), xbuf(p_pk, 0), xbuf(p_pnan, 0),
                                       xnull(), xnull(), xbuf(p_yc, 0), xbuf(p_po, 0), xnull(), xnull(),
                                       &rp, NULL) == BM_ERR_NONFINITE, "riet private NONFINITE > RANGE (NULL)");
        CHECK(bm_gpu_xray_rietveld_f32(c_gpu, xbuf(p_tbad, 0), xbuf(p_pk, 0), xbuf(p_pnan, 0),
                                       xnull(), xnull(), xbuf(p_yc, 0), xbuf(p_po, 0), xnull(), xnull(),
                                       &rp, &inf) == BM_ERR_NONFINITE, "riet private NONFINITE > RANGE (!NULL)");
        CHECK(bm_gpu_xray_rietveld_f32(c_gpu, xbuf(p_tbad, 0), xbuf(p_pk, 0), xbuf(p_pi, 0),
                                       xnull(), xnull(), xbuf(p_yc, 0), xbuf(p_po, 0), xnull(), xnull(),
                                       &rp, NULL) == BM_ERR_RANGE, "riet private RANGE");
    }

    // 4. cdi3d private + NONFINITE > RANGE
    {
        float amp[64]; uint32_t sup[64]; float r0[128];
        for (int i = 0; i < 64; i++) { amp[i] = 1.0f; sup[i] = 1u; r0[2*i] = 0.5f; r0[2*i+1] = 0.0f; }
        bm_xray_cdi3d_params cp = bm_xray_cdi3d_params_default(4u, 4u, 4u, 2u, BM_XRAY_CDI_ER, 0.9f);
        id<MTLBuffer> p_am = upload_private(dev, q, amp, sizeof amp);
        id<MTLBuffer> p_su = upload_private(dev, q, sup, sizeof sup);
        id<MTLBuffer> p_r0 = upload_private(dev, q, r0, sizeof r0);
        id<MTLBuffer> p_ro = [dev newBufferWithLength:sizeof r0 options:MTLResourceStorageModePrivate];

        CHECK(bm_gpu_xray_cdi3d_f32(c_cpu, xbuf(p_am, 0), xbuf(p_su, 0), xbuf(p_r0, 0),
                                    xbuf(p_ro, 0), xnull(), &cp, NULL) == BM_ERR_ARG, "cdi CPU rejects private");
        CHECK(bm_gpu_xray_cdi3d_f32(c_het, xbuf(p_am, 0), xbuf(p_su, 0), xbuf(p_r0, 0),
                                    xbuf(p_ro, 0), xnull(), &cp, NULL) == BM_ERR_ARG, "cdi HETERO rejects private");
        CHECK(bm_gpu_xray_cdi3d_f32(c_auto, xbuf(p_am, 0), xbuf(p_su, 0), xbuf(p_r0, 0),
                                    xbuf(p_ro, 0), xnull(), &cp, NULL) == BM_OK, "cdi AUTO accepts private");

        amp[0] = -1.0f; r0[0] = NAN;
        id<MTLBuffer> p_abad = upload_private(dev, q, amp, sizeof amp);
        id<MTLBuffer> p_rnan = upload_private(dev, q, r0, sizeof r0);
        bm_xray_info inf;
        CHECK(bm_gpu_xray_cdi3d_f32(c_gpu, xbuf(p_abad, 0), xbuf(p_su, 0), xbuf(p_rnan, 0),
                                    xbuf(p_ro, 0), xnull(), &cp, NULL) == BM_ERR_NONFINITE, "cdi private NONFINITE > RANGE (NULL)");
        CHECK(bm_gpu_xray_cdi3d_f32(c_gpu, xbuf(p_abad, 0), xbuf(p_su, 0), xbuf(p_rnan, 0),
                                    xbuf(p_ro, 0), xnull(), &cp, &inf) == BM_ERR_NONFINITE, "cdi private NONFINITE > RANGE (!NULL)");
        CHECK(bm_gpu_xray_cdi3d_f32(c_gpu, xbuf(p_abad, 0), xbuf(p_su, 0), xbuf(p_r0, 0),
                                    xbuf(p_ro, 0), xnull(), &cp, NULL) == BM_ERR_RANGE, "cdi private RANGE");
    }

    // 5. bloch private + NONFINITE > RANGE
    {
        float sg[2] = {0.0f, 0.001f}, um[8] = {0, 0, 0.1f, 0, 0.1f, 0, 0, 0}, th[1] = {100.0f};
        bm_xray_bloch_params bp = bm_xray_bloch_params_default(1u, 2u, 1u, 39.87f);
        id<MTLBuffer> p_sg = upload_private(dev, q, sg, sizeof sg);
        id<MTLBuffer> p_um = upload_private(dev, q, um, sizeof um);
        id<MTLBuffer> p_th = upload_private(dev, q, th, sizeof th);
        id<MTLBuffer> p_ps = [dev newBufferWithLength:16u options:MTLResourceStorageModePrivate];

        CHECK(bm_gpu_xray_bloch_f32(c_cpu, xbuf(p_sg, 0), xbuf(p_um, 0), xbuf(p_th, 0),
                                    xbuf(p_ps, 0), xnull(), xnull(), &bp, NULL) == BM_ERR_ARG, "bloch CPU rejects private");
        CHECK(bm_gpu_xray_bloch_f32(c_het, xbuf(p_sg, 0), xbuf(p_um, 0), xbuf(p_th, 0),
                                    xbuf(p_ps, 0), xnull(), xnull(), &bp, NULL) == BM_ERR_ARG, "bloch HETERO rejects private");
        CHECK(bm_gpu_xray_bloch_f32(c_auto, xbuf(p_sg, 0), xbuf(p_um, 0), xbuf(p_th, 0),
                                    xbuf(p_ps, 0), xnull(), xnull(), &bp, NULL) == BM_OK, "bloch AUTO accepts private");

        float th_bad[1] = {-5.0f}, sg_nan[2] = {NAN, 0.0f};
        id<MTLBuffer> p_tbad = upload_private(dev, q, th_bad, sizeof th_bad);
        id<MTLBuffer> p_snan = upload_private(dev, q, sg_nan, sizeof sg_nan);
        bm_xray_info inf;
        CHECK(bm_gpu_xray_bloch_f32(c_gpu, xbuf(p_snan, 0), xbuf(p_um, 0), xbuf(p_tbad, 0),
                                    xbuf(p_ps, 0), xnull(), xnull(), &bp, NULL) == BM_ERR_NONFINITE, "bloch private NONFINITE > RANGE (NULL)");
        CHECK(bm_gpu_xray_bloch_f32(c_gpu, xbuf(p_snan, 0), xbuf(p_um, 0), xbuf(p_tbad, 0),
                                    xbuf(p_ps, 0), xnull(), xnull(), &bp, &inf) == BM_ERR_NONFINITE, "bloch private NONFINITE > RANGE (!NULL)");
        CHECK(bm_gpu_xray_bloch_f32(c_gpu, xbuf(p_sg, 0), xbuf(p_um, 0), xbuf(p_tbad, 0),
                                    xbuf(p_ps, 0), xnull(), xnull(), &bp, NULL) == BM_ERR_RANGE, "bloch private RANGE");
    }

    // 6. saxs private + NONFINITE > RANGE + readback verification
    {
        float qv[4] = {0.0f, 0.02f, 0.04f, 0.06f};
        float md[12] = {0.1f, 1.0f, 40.0f, 0, 0, 0, 0, 0.1f, 40.0f, 0, 0, 0};
        bm_xray_saxs_params sp = bm_xray_saxs_params_default(1u, 4u, BM_XRAY_SAXS_SPHERE, BM_XRAY_SAXS_PD_NONE);
        float iq_ref[4];
        bm_cpu_xray_saxs_f32(qv, md, NULL, NULL, iq_ref, NULL, &sp, NULL);
        id<MTLBuffer> p_q = upload_private(dev, q, qv, sizeof qv);
        id<MTLBuffer> p_md = upload_private(dev, q, md, sizeof md);
        id<MTLBuffer> p_iq = [dev newBufferWithLength:sizeof qv options:MTLResourceStorageModePrivate];

        CHECK(bm_gpu_xray_saxs_f32(c_cpu, xbuf(p_q, 0), xbuf(p_md, 0), xnull(), xnull(),
                                   xbuf(p_iq, 0), xnull(), &sp, NULL) == BM_ERR_ARG, "saxs CPU rejects private");
        CHECK(bm_gpu_xray_saxs_f32(c_het, xbuf(p_q, 0), xbuf(p_md, 0), xnull(), xnull(),
                                   xbuf(p_iq, 0), xnull(), &sp, NULL) == BM_ERR_ARG, "saxs HETERO rejects private");
        CHECK(bm_gpu_xray_saxs_f32(c_auto, xbuf(p_q, 0), xbuf(p_md, 0), xnull(), xnull(),
                                   xbuf(p_iq, 0), xnull(), &sp, NULL) == BM_OK, "saxs AUTO accepts private");
        float iq_got[4];
        download_private(dev, q, p_iq, iq_got, sizeof iq_got);
        CHECK(rel_l2_f32(iq_got, iq_ref, 4u) < 1e-5, "saxs private readback matches CPU");

        float q_bad[4] = {-0.1f, 0.02f, 0.04f, 0.06f};
        float md_nan[12]; memcpy(md_nan, md, sizeof md); md_nan[1] = NAN;
        id<MTLBuffer> p_qbad = upload_private(dev, q, q_bad, sizeof q_bad);
        id<MTLBuffer> p_mnan = upload_private(dev, q, md_nan, sizeof md_nan);
        bm_xray_info inf;
        CHECK(bm_gpu_xray_saxs_f32(c_gpu, xbuf(p_qbad, 0), xbuf(p_mnan, 0), xnull(), xnull(),
                                   xbuf(p_iq, 0), xnull(), &sp, NULL) == BM_ERR_NONFINITE, "saxs private NONFINITE > RANGE (NULL)");
        CHECK(bm_gpu_xray_saxs_f32(c_gpu, xbuf(p_qbad, 0), xbuf(p_mnan, 0), xnull(), xnull(),
                                   xbuf(p_iq, 0), xnull(), &sp, &inf) == BM_ERR_NONFINITE, "saxs private NONFINITE > RANGE (!NULL)");
        CHECK(bm_gpu_xray_saxs_f32(c_gpu, xbuf(p_qbad, 0), xbuf(p_md, 0), xnull(), xnull(),
                                   xbuf(p_iq, 0), xnull(), &sp, NULL) == BM_ERR_RANGE, "saxs private RANGE");
    }

    bm_gpu_xray_free(c_cpu);
    bm_gpu_xray_free(c_gpu);
    bm_gpu_xray_free(c_het);
    bm_gpu_xray_free(c_auto);
}

static void test_hw_single_cb_encode(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    char msg[256];
    bm_gpu_xray *ctx = NULL;
    CHECK(bm_gpu_xray_create((__bridge void *)dev, (__bridge void *)q,
                             BM_XRAY_GPU, &ctx, msg, sizeof msg) == BM_OK,
          "encode create ctx");

    const size_t off4 = 4u;

    // Prepare compact fixtures for all 6 pillars
    // 1. sfac
    float sf_hkl[64], sf_at[32], sf_cm[12], sf_ref[64];
    uint32_t sf_ty[4] = {0, 0, 0, 0};
    fill_cm_si(sf_cm, 0.1f, 0.2f);
    for (int i = 0; i < 16; i++) {
        sf_hkl[4*i] = (float)(i % 4 + 1); sf_hkl[4*i+1] = (float)(i / 4); sf_hkl[4*i+2] = 1; sf_hkl[4*i+3] = 0;
    }
    for (int j = 0; j < 4; j++) {
        float row[8] = {0.1f * j, 0.2f * j, 0.3f * j, 1.0f - 0.08f * j, 0.5f, 0, 0, 0};
        memcpy(sf_at + 8 * j, row, sizeof row);
    }
    bm_xray_sfac_params p_sf = bm_xray_sfac_params_default(16u, 4u, 1u, 5.43f);
    bm_cpu_xray_sfac_f32(sf_hkl, sf_at, sf_ty, sf_cm, NULL, NULL, sf_ref, &p_sf, NULL);

    // 2. debye
    float db_at[16] = {0,0,0,1, 2.5f,0,0,1, 0,2.5f,0,1, 2.5f,2.5f,0,1};
    uint32_t db_ty[4] = {0, 0, 0, 0};
    float db_q[16], db_r[16], db_iq_ref[16], db_gr_ref[16];
    for (int i = 0; i < 16; i++) { db_q[i] = 0.5f * i; db_r[i] = 0.3f * (i + 1); }
    bm_xray_debye_params p_db = bm_xray_debye_params_default(4u, 1u, 16u, 16u);
    bm_cpu_xray_debye_f32(db_at, db_ty, sf_cm, db_q, db_r, db_iq_ref, NULL, db_gr_ref, &p_db, NULL);

    // 3. rietveld
    float ri_tt[32], ri_pk[16], ri_p0[16] = {1,0,0.1f,0,0.04f,0.3f,5.4309f,5,0,0,0,0,0,0,0,0};
    float ri_yc_ref[32], ri_po_ref[16];
    for (int i = 0; i < 32; i++) ri_tt[i] = 20.0f + 2.0f * i;
    for (int k = 0; k < 4; k++) { ri_pk[4*k] = 3.0f + 4.0f * k; ri_pk[4*k+1] = 200; ri_pk[4*k+2] = 0; ri_pk[4*k+3] = 0; }
    bm_xray_rietveld_params p_ri = bm_xray_rietveld_params_default(1u, 32u, 4u, 0u);
    bm_cpu_xray_rietveld_f32(ri_tt, ri_pk, ri_p0, NULL, NULL, ri_yc_ref, ri_po_ref, NULL, NULL, &p_ri, NULL);

    // 4. cdi3d
    float cd_am[512], cd_r0[1024], cd_ref[1024];
    uint32_t cd_su[512];
    for (int i = 0; i < 512; i++) { cd_am[i] = 1.0f; cd_su[i] = (i & 3) ? 0u : 1u; cd_r0[2*i] = 0.5f; cd_r0[2*i+1] = 0; }
    bm_xray_cdi3d_params p_cd = bm_xray_cdi3d_params_default(8u, 8u, 8u, 3u, BM_XRAY_CDI_HIO, 0.9f);
    bm_cpu_xray_cdi3d_f32(cd_am, cd_su, cd_r0, cd_ref, NULL, &p_cd, NULL);

    // 5. bloch
    float bl_sg[16], bl_um[32], bl_th[2] = {0.0f, 150.0f}, bl_ref[64];
    memset(bl_um, 0, sizeof bl_um);
    for (int i = 0; i < 4; i++) {
        for (int j = i + 1; j < 4; j++) { bl_um[(i*4+j)*2] = 0.08f; bl_um[(j*4+i)*2] = 0.08f; }
    }
    for (int i = 0; i < 16; i++) bl_sg[i] = 0.001f * (i - 8);
    bm_xray_bloch_params p_bl = bm_xray_bloch_params_default(4u, 4u, 2u, 39.87f);
    bm_cpu_xray_bloch_f32(bl_sg, bl_um, bl_th, bl_ref, NULL, NULL, &p_bl, NULL);

    // 6. saxs
    float sx_q[16], sx_md[12] = {0.1f, 1.0f, 35.0f, 0,0,0, 0.1f, 0.15f, 35.0f, 0.01f, 0, 0}, sx_ref[16];
    for (int i = 0; i < 16; i++) sx_q[i] = 0.01f * (i + 1);
    bm_xray_saxs_params p_sx = bm_xray_saxs_params_default(1u, 16u, BM_XRAY_SAXS_SPHERE, BM_XRAY_SAXS_PD_SCHULTZ);
    bm_cpu_xray_saxs_f32(sx_q, sx_md, NULL, NULL, sx_ref, NULL, &p_sx, NULL);

    // Create all buffers with off4 = 4u and 0xA5 guard canaries
    id<MTLBuffer> b_sf_h = make_canary_buf(dev, sizeof sf_hkl, off4, sf_hkl);
    id<MTLBuffer> b_sf_a = make_canary_buf(dev, sizeof sf_at, off4, sf_at);
    id<MTLBuffer> b_sf_t = make_canary_buf(dev, sizeof sf_ty, off4, sf_ty);
    id<MTLBuffer> b_sf_c = make_canary_buf(dev, sizeof sf_cm, off4, sf_cm);
    id<MTLBuffer> b_sf_o = make_canary_buf(dev, sizeof sf_ref, off4, NULL);
    id<MTLBuffer> b_sf_s = make_canary_buf(dev, BM_XRAY_SUMMARY_WORDS * 4u, off4, NULL);

    id<MTLBuffer> b_db_a = make_canary_buf(dev, sizeof db_at, off4, db_at);
    id<MTLBuffer> b_db_t = make_canary_buf(dev, sizeof db_ty, off4, db_ty);
    id<MTLBuffer> b_db_q = make_canary_buf(dev, sizeof db_q, off4, db_q);
    id<MTLBuffer> b_db_r = make_canary_buf(dev, sizeof db_r, off4, db_r);
    id<MTLBuffer> b_db_i = make_canary_buf(dev, sizeof db_iq_ref, off4, NULL);
    id<MTLBuffer> b_db_g = make_canary_buf(dev, sizeof db_gr_ref, off4, NULL);
    id<MTLBuffer> b_db_s = make_canary_buf(dev, BM_XRAY_SUMMARY_WORDS * 4u, off4, NULL);

    id<MTLBuffer> b_ri_t = make_canary_buf(dev, sizeof ri_tt, off4, ri_tt);
    id<MTLBuffer> b_ri_p = make_canary_buf(dev, sizeof ri_pk, off4, ri_pk);
    id<MTLBuffer> b_ri_0 = make_canary_buf(dev, sizeof ri_p0, off4, ri_p0);
    id<MTLBuffer> b_ri_o = make_canary_buf(dev, sizeof ri_yc_ref, off4, NULL);
    id<MTLBuffer> b_ri_po = make_canary_buf(dev, sizeof ri_po_ref, off4, NULL);
    id<MTLBuffer> b_ri_s = make_canary_buf(dev, BM_XRAY_SUMMARY_WORDS * 4u, off4, NULL);

    id<MTLBuffer> b_cd_a = make_canary_buf(dev, sizeof cd_am, off4, cd_am);
    id<MTLBuffer> b_cd_u = make_canary_buf(dev, sizeof cd_su, off4, cd_su);
    id<MTLBuffer> b_cd_0 = make_canary_buf(dev, sizeof cd_r0, off4, cd_r0);
    id<MTLBuffer> b_cd_o = make_canary_buf(dev, sizeof cd_ref, off4, NULL);
    id<MTLBuffer> b_cd_s = make_canary_buf(dev, BM_XRAY_SUMMARY_WORDS * 4u, off4, NULL);

    id<MTLBuffer> b_bl_g = make_canary_buf(dev, sizeof bl_sg, off4, bl_sg);
    id<MTLBuffer> b_bl_u = make_canary_buf(dev, sizeof bl_um, off4, bl_um);
    id<MTLBuffer> b_bl_t = make_canary_buf(dev, sizeof bl_th, off4, bl_th);
    id<MTLBuffer> b_bl_o = make_canary_buf(dev, sizeof bl_ref, off4, NULL);
    id<MTLBuffer> b_bl_s = make_canary_buf(dev, BM_XRAY_SUMMARY_WORDS * 4u, off4, NULL);

    id<MTLBuffer> b_sx_q = make_canary_buf(dev, sizeof sx_q, off4, sx_q);
    id<MTLBuffer> b_sx_m = make_canary_buf(dev, sizeof sx_md, off4, sx_md);
    id<MTLBuffer> b_sx_o = make_canary_buf(dev, sizeof sx_ref, off4, NULL);
    id<MTLBuffer> b_sx_s = make_canary_buf(dev, BM_XRAY_SUMMARY_WORDS * 4u, off4, NULL);

    // Chain ALL SIX _encode calls into ONE single MTLCommandBuffer, preceded by a failing encode
    // to verify pre-encoder atomicity (cb remains cleanly usable!).
    id<MTLCommandBuffer> cb = [q commandBuffer];
    bm_xray_sfac_params p_sf_bad = p_sf; p_sf_bad.n_refl = 0u;
    CHECK(bm_gpu_xray_sfac_f32_encode(ctx, (__bridge void *)cb,
                                      xbuf(b_sf_h, off4), xbuf(b_sf_a, off4),
                                      xbuf(b_sf_t, off4), xbuf(b_sf_c, off4),
                                      xnull(), xnull(), xbuf(b_sf_o, off4),
                                      xbuf(b_sf_s, off4), &p_sf_bad) == BM_ERR_ARG,
          "encode pre-encoder failure atomicity check");

    CHECK(bm_gpu_xray_sfac_f32_encode(ctx, (__bridge void *)cb,
                                      xbuf(b_sf_h, off4), xbuf(b_sf_a, off4),
                                      xbuf(b_sf_t, off4), xbuf(b_sf_c, off4),
                                      xnull(), xnull(), xbuf(b_sf_o, off4),
                                      xbuf(b_sf_s, off4), &p_sf) == BM_OK, "encode 1/6 sfac");
    CHECK(bm_gpu_xray_debye_f32_encode(ctx, (__bridge void *)cb,
                                       xbuf(b_db_a, off4), xbuf(b_db_t, off4),
                                       xbuf(b_sf_c, off4), xbuf(b_db_q, off4),
                                       xbuf(b_db_r, off4), xbuf(b_db_i, off4),
                                       xnull(), xbuf(b_db_g, off4),
                                       xbuf(b_db_s, off4), &p_db) == BM_OK, "encode 2/6 debye");
    CHECK(bm_gpu_xray_rietveld_f32_encode(ctx, (__bridge void *)cb,
                                          xbuf(b_ri_t, off4), xbuf(b_ri_p, off4),
                                          xbuf(b_ri_0, off4), xnull(), xnull(),
                                          xbuf(b_ri_o, off4), xbuf(b_ri_po, off4), xnull(),
                                          xnull(), xbuf(b_ri_s, off4), &p_ri) == BM_OK, "encode 3/6 rietveld");
    CHECK(bm_gpu_xray_cdi3d_f32_encode(ctx, (__bridge void *)cb,
                                       xbuf(b_cd_a, off4), xbuf(b_cd_u, off4),
                                       xbuf(b_cd_0, off4), xbuf(b_cd_o, off4),
                                       xnull(), xbuf(b_cd_s, off4), &p_cd) == BM_OK, "encode 4/6 cdi3d");
    CHECK(bm_gpu_xray_bloch_f32_encode(ctx, (__bridge void *)cb,
                                       xbuf(b_bl_g, off4), xbuf(b_bl_u, off4),
                                       xbuf(b_bl_t, off4), xbuf(b_bl_o, off4),
                                       xnull(), xnull(), xbuf(b_bl_s, off4), &p_bl) == BM_OK, "encode 5/6 bloch");
    CHECK(bm_gpu_xray_saxs_f32_encode(ctx, (__bridge void *)cb,
                                      xbuf(b_sx_q, off4), xbuf(b_sx_m, off4),
                                      xnull(), xnull(), xbuf(b_sx_o, off4),
                                      xnull(), xbuf(b_sx_s, off4), &p_sx) == BM_OK, "encode 6/6 saxs");
    [cb commit];
    [cb waitUntilCompleted];
    CHECK(cb.status == MTLCommandBufferStatusCompleted, "single-CB 6-pillar commit completed");

    const uint32_t *s1 = (const uint32_t *)((const uint8_t *)b_sf_s.contents + off4);
    const uint32_t *s2 = (const uint32_t *)((const uint8_t *)b_db_s.contents + off4);
    const uint32_t *s3 = (const uint32_t *)((const uint8_t *)b_ri_s.contents + off4);
    const uint32_t *s4 = (const uint32_t *)((const uint8_t *)b_cd_s.contents + off4);
    const uint32_t *s5 = (const uint32_t *)((const uint8_t *)b_bl_s.contents + off4);
    const uint32_t *s6 = (const uint32_t *)((const uint8_t *)b_sx_s.contents + off4);
    CHECK(s1[11] == 0u && s2[11] == 0u && s3[11] == 0u && s4[11] == 0u && s5[11] == 0u && s6[11] == 0u,
          "all 6 single-CB summary status bitmasks == 0");

    double e_sf = rel_l2_f32((const float *)((const uint8_t *)b_sf_o.contents + off4), sf_ref, 64u);
    double e_di = rel_l2_f32((const float *)((const uint8_t *)b_db_i.contents + off4), db_iq_ref, 16u);
    double e_dg = rel_l2_f32((const float *)((const uint8_t *)b_db_g.contents + off4), db_gr_ref, 16u);
    double e_ri = rel_l2_f32((const float *)((const uint8_t *)b_ri_o.contents + off4), ri_yc_ref, 32u);
    double e_cd = rel_l2_f32((const float *)((const uint8_t *)b_cd_o.contents + off4), cd_ref, 1024u);
    double e_bl = rel_l2_f32((const float *)((const uint8_t *)b_bl_o.contents + off4), bl_ref, 64u);
    double e_sx = rel_l2_f32((const float *)((const uint8_t *)b_sx_o.contents + off4), sx_ref, 16u);
    CHECK(e_sf < 2e-5 && e_di < 2e-5 && e_dg < 5e-5 && e_ri < 2e-5 &&
          e_cd < 5e-4 && e_bl < 2e-4 && e_sx < 5e-5,
          "all 6 single-CB off4 outputs match CPU ref");

    CHECK(check_canaries(b_sf_o, off4, sizeof sf_ref) && check_canaries(b_sf_s, off4, BM_XRAY_SUMMARY_WORDS * 4u) &&
          check_canaries(b_db_i, off4, sizeof db_iq_ref) && check_canaries(b_db_g, off4, sizeof db_gr_ref) &&
          check_canaries(b_ri_o, off4, sizeof ri_yc_ref) && check_canaries(b_ri_po, off4, sizeof ri_po_ref) &&
          check_canaries(b_cd_o, off4, sizeof cd_ref) &&
          check_canaries(b_bl_o, off4, sizeof bl_ref) && check_canaries(b_sx_o, off4, sizeof sx_ref),
          "all 0xA5 guard canaries preserved at off4=4u");

    // 10 concurrent in-flight CBs exercising scratch pool fencing (cdi3d uses scratch!)
    id<MTLCommandBuffer> cbs[10];
    id<MTLBuffer> outs[10];
    for (int i = 0; i < 10; i++) {
        outs[i] = make_shared(dev, sizeof cd_ref);
        cbs[i] = [q commandBuffer];
        CHECK(bm_gpu_xray_cdi3d_f32_encode(ctx, (__bridge void *)cbs[i],
                                           xbuf(b_cd_a, off4), xbuf(b_cd_u, off4),
                                           xbuf(b_cd_0, off4), xbuf(outs[i], 0),
                                           xnull(), xnull(), &p_cd) == BM_OK,
              "concurrent CB cdi3d encode");
    }
    for (int i = 0; i < 10; i++) [cbs[i] commit];
    int conc_ok = 1;
    for (int i = 0; i < 10; i++) {
        [cbs[i] waitUntilCompleted];
        if (cbs[i].status != MTLCommandBufferStatusCompleted ||
            rel_l2_f32((const float *)outs[i].contents, cd_ref, 1024u) >= 5e-4) conc_ok = 0;
    }
    CHECK(conc_ok, "10 concurrent in-flight CBs zero scratch aliasing");

    bm_gpu_xray_free(ctx);
}

static void test_hw_hetero_splits_and_recal(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    char msg[256];
    bm_gpu_xray *ctx = NULL;
    CHECK(bm_gpu_xray_create((__bridge void *)dev, (__bridge void *)q,
                             BM_XRAY_HETERO, &ctx, msg, sizeof msg) == BM_OK,
          "hetero stress ctx");

    // 1. Extreme splits (0.01, 0.50, 0.99), off4=4u unaligned fallback, B=1 fallback,
    //    and 66-call steady recalibration with info == NULL on sfac & saxs & bloch & debye & rietveld
    const float splits[3] = {0.01f, 0.50f, 0.99f};

    // sfac fixture
    const uint32_t nh = 256u, na = 16u;
    float *hkl = (float *)calloc(nh * 4u, 4u), *at = (float *)calloc(na * 8u, 4u), *sf_ref = (float *)malloc(nh * 16u);
    uint32_t ty[16] = {0}; float cm[12]; fill_cm_si(cm, 0, 0);
    for (uint32_t i = 0u; i < nh; i++) { hkl[4*i] = (float)(i % 7u); hkl[4*i+1] = (float)(i % 5u); hkl[4*i+2] = 1.0f; }
    for (uint32_t j = 0u; j < na; j++) { at[8*j] = 0.05f * j; at[8*j+3] = 1.0f; at[8*j+4] = 0.4f; }
    bm_xray_sfac_params sp = bm_xray_sfac_params_default(nh, na, 1u, 5.43f);
    bm_cpu_xray_sfac_f32(hkl, at, ty, cm, NULL, NULL, sf_ref, &sp, NULL);
    id<MTLBuffer> b_hkl = [dev newBufferWithBytes:hkl length:nh * 16u options:MTLResourceStorageModeShared];
    id<MTLBuffer> b_at = [dev newBufferWithBytes:at length:na * 32u options:MTLResourceStorageModeShared];
    id<MTLBuffer> b_ty = [dev newBufferWithBytes:ty length:sizeof ty options:MTLResourceStorageModeShared];
    id<MTLBuffer> b_cm = [dev newBufferWithBytes:cm length:sizeof cm options:MTLResourceStorageModeShared];
    id<MTLBuffer> b_out = make_shared(dev, nh * 16u);
    id<MTLBuffer> b_out4 = make_canary_buf(dev, nh * 16u, 4u, NULL);

    int sp_ok = 1;
    for (int si = 0; si < 3; si++) {
        bm_gpu_xray_set_split(ctx, splits[si]);
        if (bm_gpu_xray_sfac_f32(ctx, xbuf(b_hkl, 0), xbuf(b_at, 0), xbuf(b_ty, 0),
                                 xbuf(b_cm, 0), xnull(), xnull(), xbuf(b_out, 0), &sp, NULL) != BM_OK ||
            rel_l2_f32((const float *)b_out.contents, sf_ref, nh * 4u) >= 2e-5) sp_ok = 0;
    }
    // off4 = 4u unaligned fallback (must preserve canaries and match ref!)
    bm_gpu_xray_set_split(ctx, 0.50f);
    if (bm_gpu_xray_sfac_f32(ctx, xbuf(b_hkl, 0), xbuf(b_at, 0), xbuf(b_ty, 0),
                             xbuf(b_cm, 0), xnull(), xnull(), xbuf(b_out4, 4u), &sp, NULL) != BM_OK ||
        !check_canaries(b_out4, 4u, nh * 16u) ||
        rel_l2_f32((const float *)((const uint8_t *)b_out4.contents + 4u), sf_ref, nh * 4u) >= 2e-5) sp_ok = 0;
    // B = 1 fallback
    bm_xray_sfac_params sp1 = bm_xray_sfac_params_default(1u, na, 1u, 5.43f);
    if (bm_gpu_xray_sfac_f32(ctx, xbuf(b_hkl, 0), xbuf(b_at, 0), xbuf(b_ty, 0),
                             xbuf(b_cm, 0), xnull(), xnull(), xbuf(b_out, 0), &sp1, NULL) != BM_OK ||
        rel_l2_f32((const float *)b_out.contents, sf_ref, 4u) >= 2e-5) sp_ok = 0;
    CHECK(sp_ok, "HETERO sfac extreme splits + off4 fallback + B=1 fallback");

    // 66-call adaptive recalibration with info == NULL across all 5 HETERO pillars
    bm_gpu_xray_set_split(ctx, 0.0f);
    int recal_ok = 1;
    for (int k = 0; k < 66; k++) {
        if (bm_gpu_xray_sfac_f32(ctx, xbuf(b_hkl, 0), xbuf(b_at, 0), xbuf(b_ty, 0),
                                 xbuf(b_cm, 0), xnull(), xnull(), xbuf(b_out, 0), &sp, NULL) != BM_OK) recal_ok = 0;
    }
    if (rel_l2_f32((const float *)b_out.contents, sf_ref, nh * 4u) >= 2e-5) recal_ok = 0;
    CHECK(recal_ok, "HETERO 66-call adaptive recalibration (info == NULL)");

    // Extreme splits on saxs + bloch + debye + rietveld
    {
        float qv[32], md[64 * 12], iq_ref[64 * 32];
        for (int i = 0; i < 32; i++) qv[i] = 0.01f * (i + 1);
        for (int m = 0; m < 64; m++) {
            float row[12] = {0.1f, 1.0f, 30.0f + 0.5f * m, 0,0,0, 0.1f, 0.15f, 30.0f, 0.01f, 0, 0};
            memcpy(md + 12 * m, row, sizeof row);
        }
        bm_xray_saxs_params sxp = bm_xray_saxs_params_default(64u, 32u, BM_XRAY_SAXS_SPHERE, BM_XRAY_SAXS_PD_SCHULTZ);
        bm_cpu_xray_saxs_f32(qv, md, NULL, NULL, iq_ref, NULL, &sxp, NULL);
        id<MTLBuffer> b_q = [dev newBufferWithBytes:qv length:sizeof qv options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_m = [dev newBufferWithBytes:md length:sizeof md options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_i = make_shared(dev, sizeof iq_ref);
        int ok = 1;
        for (int si = 0; si < 3; si++) {
            bm_gpu_xray_set_split(ctx, splits[si]);
            if (bm_gpu_xray_saxs_f32(ctx, xbuf(b_q, 0), xbuf(b_m, 0), xnull(), xnull(),
                                     xbuf(b_i, 0), xnull(), &sxp, NULL) != BM_OK ||
                rel_l2_f32((const float *)b_i.contents, iq_ref, 64u * 32u) >= 5e-5) ok = 0;
        }
        CHECK(ok, "HETERO saxs extreme splits 0.01/0.50/0.99");
    }

    free(hkl); free(at); free(sf_ref);
    bm_gpu_xray_free(ctx);
}

typedef struct hw_tsan_arg {
    bm_gpu_xray *ctx;
    id<MTLDevice> dev;
    id<MTLCommandQueue> q;
    uint32_t role;
    int ok;
} hw_tsan_arg;

static void *hw_tsan_worker(void *raw)
{
    hw_tsan_arg *a = (hw_tsan_arg *)raw;
    a->ok = 1;
    @autoreleasepool {
        float qv[32], md[32 * 12];
        for (int i = 0; i < 32; i++) qv[i] = 0.01f * (i + 1);
        for (int m = 0; m < 32; m++) {
            float row[12] = {0.1f, 1.0f, 25.0f + m, 0,0,0, 0.1f, 0.15f, 25.0f, 0.01f, 0, 0};
            memcpy(md + 12 * m, row, sizeof row);
        }
        id<MTLBuffer> b_q = [a->dev newBufferWithBytes:qv length:sizeof qv options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_m = [a->dev newBufferWithBytes:md length:sizeof md options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_o = make_shared(a->dev, 32u * 32u * 4u);
        bm_xray_saxs_params sp = bm_xray_saxs_params_default(32u, 32u, BM_XRAY_SAXS_SPHERE, BM_XRAY_SAXS_PD_NONE);

        for (int r = 0; r < 6; r++) {
            if (a->role == 0u || a->role == 1u) {
                if (bm_gpu_xray_saxs_f32(a->ctx, xbuf(b_q, 0), xbuf(b_m, 0), xnull(), xnull(),
                                         xbuf(b_o, 0), xnull(), &sp, NULL) != BM_OK) a->ok = 0;
            } else if (a->role == 2u) {
                id<MTLCommandBuffer> cb = [a->q commandBuffer];
                if (bm_gpu_xray_saxs_f32_encode(a->ctx, (__bridge void *)cb,
                                                xbuf(b_q, 0), xbuf(b_m, 0), xnull(), xnull(),
                                                xbuf(b_o, 0), xnull(), xnull(), &sp) != BM_OK) a->ok = 0;
                [cb commit];
                [cb waitUntilCompleted];
                if (cb.status != MTLCommandBufferStatusCompleted) a->ok = 0;
            } else {
                float f = (r & 1) ? 0.5f : 0.0f;
                if (bm_gpu_xray_set_split(a->ctx, f) != BM_OK) a->ok = 0;
            }
        }
    }
    return NULL;
}

static void test_hw_tsan(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    char msg[256];
    bm_gpu_xray *ctx = NULL;
    CHECK(bm_gpu_xray_create((__bridge void *)dev, (__bridge void *)q,
                             BM_XRAY_HETERO, &ctx, msg, sizeof msg) == BM_OK,
          "hw tsan ctx");
    pthread_t th[4];
    hw_tsan_arg args[4];
    for (uint32_t i = 0u; i < 4u; i++) {
        args[i].ctx = ctx; args[i].dev = dev; args[i].q = q; args[i].role = i; args[i].ok = 0;
        pthread_create(&th[i], NULL, hw_tsan_worker, &args[i]);
    }
    int all_ok = 1;
    for (uint32_t i = 0u; i < 4u; i++) {
        pthread_join(th[i], NULL);
        if (!args[i].ok) all_ok = 0;
    }
    CHECK(all_ok, "4-caller shared-handle GPU/HETERO/_encode/set_split TSan stress");
    bm_gpu_xray_free(ctx);
}

static void test_hw_audit_hardening(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    char msg[256];
    bm_gpu_xray *c_gpu = NULL, *c_het = NULL;
    CHECK(bm_gpu_xray_create((__bridge void *)dev, (__bridge void *)q,
                             BM_XRAY_GPU, &c_gpu, msg, sizeof msg) == BM_OK,
          "audit hw gpu ctx");
    CHECK(bm_gpu_xray_create((__bridge void *)dev, (__bridge void *)q,
                             BM_XRAY_HETERO, &c_het, msg, sizeof msg) == BM_OK,
          "audit hw hetero ctx");

    // 1. cdi3d CPU vs GPU info->output_rms & output_peak parity on complex rho (Re == Im!)
    {
        const uint32_t n = 8u;
        const size_t vol = 512u;
        float amp[512], r0[1024], rref[1024];
        uint32_t sup[512];
        for (size_t i = 0u; i < vol; i++) {
            sup[i] = 1u;
            r0[2u * i] = 0.7f + 0.002f * (float)(i % 37u);
            r0[2u * i + 1u] = 0.7f + 0.002f * (float)(i % 37u);
            amp[i] = 10.0f;
        }
        bm_xray_cdi3d_params cp = bm_xray_cdi3d_params_default(n, n, n, 2u, BM_XRAY_CDI_ER, 0.9f);
        cp.flags = 0u; // complex output so |rho| = sqrt(2)*|Re| != max(|Re|,|Im|)
        bm_xray_info iref, igpu;
        CHECK(bm_cpu_xray_cdi3d_f32(amp, sup, r0, rref, NULL, &cp, &iref) == BM_OK,
              "audit hw cdi complex cpu");
        id<MTLBuffer> b_a = [dev newBufferWithBytes:amp length:sizeof amp options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_s = [dev newBufferWithBytes:sup length:sizeof sup options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_0 = [dev newBufferWithBytes:r0 length:sizeof r0 options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_o = make_shared(dev, sizeof r0);
        CHECK(bm_gpu_xray_cdi3d_f32(c_gpu, xbuf(b_a, 0), xbuf(b_s, 0), xbuf(b_0, 0),
                                    xbuf(b_o, 0), xnull(), &cp, &igpu) == BM_OK,
              "audit hw cdi complex gpu");
        CHECK(fabs(igpu.output_peak - iref.output_peak) / (iref.output_peak + 1e-6) < 1e-4 &&
              fabs(igpu.output_rms - iref.output_rms) / (iref.output_rms + 1e-6) < 1e-4,
              "audit hw cdi CPU == GPU output_peak (|rho|) & output_rms");
    }

    // 2. bloch intensity_out == NULL CPU vs GPU vs HETERO info->output_rms & output_peak parity
    {
        const uint32_t nb = 8u, m = 4u, nth = 2u;
        float sg[32], um[32], th[2] = {0.0f, 150.0f};
        memset(um, 0, sizeof um);
        for (uint32_t i = 0u; i < m; i++) {
            for (uint32_t j = i + 1u; j < m; j++) {
                um[(i * m + j) * 2u] = 0.08f; um[(i * m + j) * 2u + 1u] = 0.03f;
                um[(j * m + i) * 2u] = 0.08f; um[(j * m + i) * 2u + 1u] = -0.03f;
            }
        }
        for (uint32_t i = 0u; i < nb * m; i++) sg[i] = 0.001f * ((float)i - 16.0f);
        bm_xray_bloch_params bp = bm_xray_bloch_params_default(nb, m, nth, 39.87f);
        float pref[8 * 2 * 4 * 2];
        bm_xray_info iref, igpu, ihet;
        CHECK(bm_cpu_xray_bloch_f32(sg, um, th, pref, NULL, NULL, &bp, &iref) == BM_OK,
              "audit hw bloch NULL-inten cpu");
        id<MTLBuffer> b_sg = [dev newBufferWithBytes:sg length:sizeof sg options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_um = [dev newBufferWithBytes:um length:sizeof um options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_th = [dev newBufferWithBytes:th length:sizeof th options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_ps = make_shared(dev, sizeof pref);
        CHECK(bm_gpu_xray_bloch_f32(c_gpu, xbuf(b_sg, 0), xbuf(b_um, 0), xbuf(b_th, 0),
                                    xbuf(b_ps, 0), xnull(), xnull(), &bp, &igpu) == BM_OK,
              "audit hw bloch NULL-inten gpu");
        bm_gpu_xray_set_split(c_het, 0.5f);
        CHECK(bm_gpu_xray_bloch_f32(c_het, xbuf(b_sg, 0), xbuf(b_um, 0), xbuf(b_th, 0),
                                    xbuf(b_ps, 0), xnull(), xnull(), &bp, &ihet) == BM_OK,
              "audit hw bloch NULL-inten hetero");
        bm_gpu_xray_set_split(c_het, 0.0f);
        CHECK(fabs(igpu.output_peak - iref.output_peak) / (iref.output_peak + 1e-6) < 1e-4 &&
              fabs(igpu.output_rms - iref.output_rms) / (iref.output_rms + 1e-6) < 1e-4 &&
              fabs(ihet.output_peak - iref.output_peak) / (iref.output_peak + 1e-6) < 1e-4 &&
              fabs(ihet.output_rms - iref.output_rms) / (iref.output_rms + 1e-6) < 1e-4,
              "audit hw bloch NULL-inten CPU == GPU == HETERO output_peak & output_rms");
    }

    // 3. debye GPU 0 * Inf = NaN guard parity
    {
        float cm[12];
        fill_cm_si(cm, 0.0f, 0.0f);
        float at_a[12] = {0, 0, 0, 1e20f, 2.0f, 0, 0, 1e20f, 0, 2.0f, 0, 0.0f};
        uint32_t ty[3] = {0, 0, 0};
        float q_a[4] = {0.0f, 0.5f, 1.0f, 2.0f};
        float iq_ref[4];
        bm_xray_debye_params dp = bm_xray_debye_params_default(3u, 1u, 4u, 0u);
        CHECK(bm_cpu_xray_debye_f32(at_a, ty, cm, q_a, NULL, iq_ref, NULL, NULL, &dp, NULL) == BM_OK,
              "audit hw debye cpu ref");
        id<MTLBuffer> b_a = [dev newBufferWithBytes:at_a length:sizeof at_a options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_t = [dev newBufferWithBytes:ty length:sizeof ty options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_c = [dev newBufferWithBytes:cm length:sizeof cm options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_q = [dev newBufferWithBytes:q_a length:sizeof q_a options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_o = make_shared(dev, sizeof iq_ref);
        CHECK(bm_gpu_xray_debye_f32(c_gpu, xbuf(b_a, 0), xbuf(b_t, 0), xbuf(b_c, 0),
                                    xbuf(b_q, 0), xnull(), xbuf(b_o, 0), xnull(), xnull(),
                                    &dp, NULL) == BM_OK &&
              rel_l2_f32((const float *)b_o.contents, iq_ref, 4u) < 1e-5,
              "audit hw debye GPU q=0 sigma=1e20 matches CPU");

        float at_b[12] = {0, 0, 0, 0.0f, 1e-20f, 0, 0, 0.0f, 2e-20f, 0, 0, 1e-10f};
        float q_b[2] = {0.0f, 1e20f};
        float iq_bref[2];
        bm_xray_debye_params dp_b = bm_xray_debye_params_default(3u, 1u, 2u, 0u);
        CHECK(bm_cpu_xray_debye_f32(at_b, ty, cm, q_b, NULL, iq_bref, NULL, NULL, &dp_b, NULL) == BM_OK,
              "audit hw debye q=1e20 cpu ref");
        id<MTLBuffer> b_ab = [dev newBufferWithBytes:at_b length:sizeof at_b options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_qb = [dev newBufferWithBytes:q_b length:sizeof q_b options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_ob = make_shared(dev, sizeof iq_bref);
        CHECK(bm_gpu_xray_debye_f32(c_gpu, xbuf(b_ab, 0), xbuf(b_t, 0), xbuf(b_c, 0),
                                    xbuf(b_qb, 0), xnull(), xbuf(b_ob, 0), xnull(), xnull(),
                                    &dp_b, NULL) == BM_OK &&
              rel_l2_f32((const float *)b_ob.contents, iq_bref, 2u) < 1e-5,
              "audit hw debye GPU q=1e20 s2=0 matches CPU");
    }

    // 4. bloch GPU 2*K*sg overflow rejected cleanly across all 3 tiers (N=4, 34, 52)
    {
        const uint32_t tiers[3] = {4u, 34u, 52u};
        for (int ti = 0; ti < 3; ti++) {
            uint32_t m = tiers[ti];
            float *sg = (float *)calloc(m, 4u);
            float *um = (float *)calloc((size_t)m * m * 2u, 4u);
            sg[1] = 1e20f;
            float th[1] = {0.0f};
            bm_xray_bloch_params bp = bm_xray_bloch_params_default(1u, m, 1u, 1e20f);
            id<MTLBuffer> b_sg = [dev newBufferWithBytes:sg length:m * 4u options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_um = [dev newBufferWithBytes:um length:(size_t)m * m * 8u options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_th = [dev newBufferWithBytes:th length:4u options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_ps = make_shared(dev, m * 8u);
            CHECK(bm_gpu_xray_bloch_f32(c_gpu, xbuf(b_sg, 0), xbuf(b_um, 0), xbuf(b_th, 0),
                                        xbuf(b_ps, 0), xnull(), xnull(), &bp, NULL) == BM_ERR_NONFINITE,
                  "audit hw bloch 2*K*sg overflow -> BM_ERR_NONFINITE (all 3 tiers)");
            free(sg); free(um);
        }
    }

    // 5. saxs GPU vs CPU CORE_SHELL large r1=1e10 rescaled Rg parity + cdi3d mid-FFT overflow safety
    {
        float qv[4] = {0.0f, 1e-12f, 2e-12f, 3e-12f};
        float md_cs[12] = {1e-25f, 1.5f, 1e10f, 1e10f, 0, 0.5f, 0, 0, 2e10f, 0, 0, 0};
        float iq_ref[4], mt_ref[4];
        bm_xray_saxs_params pcs = bm_xray_saxs_params_default(1u, 4u, BM_XRAY_SAXS_CORE_SHELL, BM_XRAY_SAXS_PD_NONE);
        CHECK(bm_cpu_xray_saxs_f32(qv, md_cs, NULL, NULL, iq_ref, mt_ref, &pcs, NULL) == BM_OK,
              "audit hw saxs cs cpu ref");
        id<MTLBuffer> b_q = [dev newBufferWithBytes:qv length:sizeof qv options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_m = [dev newBufferWithBytes:md_cs length:sizeof md_cs options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_iq = make_shared(dev, sizeof iq_ref);
        id<MTLBuffer> b_mt = make_shared(dev, sizeof mt_ref);
        CHECK(bm_gpu_xray_saxs_f32(c_gpu, xbuf(b_q, 0), xbuf(b_m, 0), xnull(), xnull(),
                                   xbuf(b_iq, 0), xbuf(b_mt, 0), &pcs, NULL) == BM_OK &&
              rel_l2_f32((const float *)b_mt.contents, mt_ref, 4u) < 1e-5,
              "audit hw saxs CORE_SHELL large r1 GPU == CPU Rg");

        // cdi3d 32^3 mid-FFT overflow -> uniform tg_skip barrier safety & clean BM_ERR_NONFINITE
        const uint32_t n = 32u;
        const size_t vol = (size_t)n * n * n;
        float *amp = (float *)malloc(vol * 4u);
        uint32_t *sup = (uint32_t *)malloc(vol * 4u);
        float *r0 = (float *)malloc(vol * 8u);
        for (size_t i = 0u; i < vol; i++) {
            amp[i] = 1.0f; sup[i] = 1u; r0[2u * i] = 1e35f; r0[2u * i + 1u] = 0.0f;
        }
        bm_xray_cdi3d_params cp = bm_xray_cdi3d_params_default(n, n, n, 3u, BM_XRAY_CDI_HIO, 0.9f);
        id<MTLBuffer> b_a = [dev newBufferWithBytes:amp length:vol * 4u options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_s = [dev newBufferWithBytes:sup length:vol * 4u options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_0 = [dev newBufferWithBytes:r0 length:vol * 8u options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_o = make_shared(dev, vol * 8u);
        CHECK(bm_gpu_xray_cdi3d_f32(c_gpu, xbuf(b_a, 0), xbuf(b_s, 0), xbuf(b_0, 0),
                                    xbuf(b_o, 0), xnull(), &cp, NULL) == BM_ERR_NONFINITE,
              "audit hw cdi3d 32^3 mid-FFT overflow clean BM_ERR_NONFINITE (no barrier hang)");
        free(amp); free(sup); free(r0);
    }

    bm_gpu_xray_free(c_gpu);
    bm_gpu_xray_free(c_het);
}

static void run_hw_suite(void)
{
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        CHECK(dev != nil, "MTLCreateSystemDefaultDevice");
        if (!dev) return;
        id<MTLCommandQueue> q = [dev newCommandQueue];
        CHECK(q != nil, "newCommandQueue");
        if (!q) return;

        test_hw_modes_and_parity(dev, q);
        test_hw_private_and_nonfinite(dev, q);
        test_hw_single_cb_encode(dev, q);
        test_hw_hetero_splits_and_recal(dev, q);
        test_hw_tsan(dev, q);
        test_hw_audit_hardening(dev, q);
    }
}

int main(int argc, char **argv)
{
    int hw = (argc > 1 && strcmp(argv[1], "hw") == 0);
    if (!hw) {
        test_validation();
        test_cpu_sfac();
        test_cpu_debye();
        test_cpu_rietveld();
        test_cpu_cdi3d();
        test_cpu_bloch();
        test_cpu_saxs();
        test_cpu_tsan();
        test_cpu_audit_hardening();
    } else {
        run_hw_suite();
    }

    printf("test_xray (%s): %d passed, %d failed\n",
           hw ? "hw" : "cpu", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
