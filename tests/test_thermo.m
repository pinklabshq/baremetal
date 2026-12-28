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

#include <baremetal/thermo.h>

static int g_failures = 0;

#define CHECK(cond)                                                            \
    do {                                                                       \
        if (!(cond)) {                                                         \
            fprintf(stderr, "%s:%d: check failed: %s\n", __FILE__, __LINE__,   \
                    #cond);                                                    \
            g_failures++;                                                      \
        }                                                                      \
    } while (0)

#define CHECK_NEAR(a, b, tol)                                                  \
    do {                                                                       \
        double _a = (double)(a), _b = (double)(b), _t = (double)(tol);         \
        if (!isfinite(_a) || !isfinite(_b) || fabs(_a - _b) > _t) {            \
            fprintf(stderr, "%s:%d: near failed: %g vs %g (tol=%g)\n",         \
                    __FILE__, __LINE__, _a, _b, _t);                           \
            g_failures++;                                                      \
        }                                                                      \
    } while (0)

static const double kRu = 8.31446261815324;
static const double kSigma = 5.670374419e-8;
static const double kPref = 101325.0;

static inline uint64_t rng_next(uint64_t *st)
{
    uint64_t z = (*st += 0x9E3779B97F4A7C15ull);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}

static inline float rng_u01(uint64_t *st)
{
    return (float)((double)(rng_next(st) >> 11) * 0x1.0p-53);
}

// ---------------------------------------------------------------------------
// Realistic Physical Property Fixtures (Hydrocarbons, H2/O2/N2 Kinetics, Rad)
// ---------------------------------------------------------------------------

// 6-component natural gas: CH4, C2H6, C3H8, n-C4H10, n-C5H12, CO2
static void fill_vle_fixture6(float *tc, float *pc, float *om, float *kij)
{
    const float t[6] = {190.56f, 305.32f, 369.83f, 425.12f, 469.70f, 304.13f};
    const float p[6] = {4599000.0f, 4872000.0f, 4248000.0f,
                        3796000.0f, 3370000.0f, 7377000.0f};
    const float w[6] = {0.0115f, 0.0995f, 0.1523f, 0.2002f, 0.2515f, 0.2239f};
    memcpy(tc, t, sizeof t);
    memcpy(pc, p, sizeof p);
    memcpy(om, w, sizeof w);
    memset(kij, 0, 36u * sizeof(float));
    // Symmetric binary interaction parameters (CO2-hydrocarbon ~0.12)
    for (int i = 0; i < 5; i++) {
        kij[i * 6 + 5] = 0.12f - 0.005f * (float)i;
        kij[5 * 6 + i] = kij[i * 6 + 5];
    }
    kij[0 * 6 + 3] = kij[3 * 6 + 0] = 0.015f;
    kij[0 * 6 + 4] = kij[4 * 6 + 0] = 0.020f;
}

// 9-species H2/O2/N2 combustion mechanism (NASA-7 polynomial coefficients):
// 0:H2, 1:O2, 2:H2O, 3:OH, 4:H, 5:O, 6:HO2, 7:H2O2, 8:N2
static void fill_h2o2_mech(float *nasa7, float *mw, float *elem_mat,
                           float *nu_fwd, float *nu_rev, float *arrh,
                           uint32_t *rtype, float *tb_eff, float *arrh_low,
                           float *troe)
{
    static const float mw_tab[9] = {
        0.00201588f, 0.0319988f, 0.01801528f, 0.01700734f, 0.00100794f,
        0.0159994f,  0.0330067f, 0.03401468f, 0.0280134f,
    };
    memcpy(mw, mw_tab, sizeof mw_tab);

    // NASA-7 polynomials [T_mid, a_low[0..6], a_high[0..6]] (GRI-Mech 3.0)
    static const float n7[9][15] = {
        // H2
        {1000.0f, 2.34433112f, 7.98052075e-3f, -1.94781510e-5f, 2.01572094e-8f,
         -7.37611761e-12f, -917.935173f, 0.683010238f, 3.33727920f,
         -4.94024731e-5f, 4.99456778e-7f, -1.79566394e-10f, 2.00255376e-14f,
         -950.158922f, -3.20502331f},
        // O2
        {1000.0f, 3.78245636f, -2.99673416e-3f, 9.84730201e-6f, -9.68129509e-9f,
         3.24372837e-12f, -1063.94356f, 3.65767573f, 3.28253784f,
         1.48308754e-3f, -7.57966669e-7f, 2.09470555e-10f, -2.16717794e-14f,
         -1088.45772f, 5.45323129f},
        // H2O
        {1000.0f, 4.19864056f, -2.03643410e-3f, 6.52040211e-6f, -5.48797062e-9f,
         1.77197817e-12f, -30293.7267f, -0.849032208f, 3.03399249f,
         2.17691804e-3f, -1.64072518e-7f, -9.70419870e-11f, 1.68200992e-14f,
         -30004.2971f, 4.96677010f},
        // OH
        {1000.0f, 3.99201543f, -2.40131752e-3f, 4.61793841e-6f, -3.88113333e-9f,
         1.36411470e-12f, 3615.08056f, -0.103925458f, 3.09288767f,
         5.48429716e-4f, 1.26505228e-7f, -8.79461556e-11f, 1.17412376e-14f,
         3858.65700f, 4.47669610f},
        // H
        {1000.0f, 2.5f, 0.0f, 0.0f, 0.0f, 0.0f, 25473.6599f, -0.446682853f,
         2.5f, 0.0f, 0.0f, 0.0f, 0.0f, 25473.6599f, -0.446682853f},
        // O
        {1000.0f, 3.16826710f, -3.27931884e-3f, 6.64306396e-6f, -6.12806624e-9f,
         2.11265971e-12f, 29122.2592f, 2.05193346f, 2.56942078f,
         -8.59741137e-5f, 4.19484589e-8f, -1.00177799e-11f, 1.22833691e-15f,
         29217.5791f, 4.78433864f},
        // HO2
        {1000.0f, 4.30179801f, -4.74912051e-3f, 2.11582891e-5f, -2.42763894e-8f,
         9.29225124e-12f, 294.808040f, 3.71666245f, 4.01721090f,
         2.23982013e-3f, -6.33658150e-7f, 1.14246370e-10f, -1.07908535e-14f,
         111.856713f, 3.78510215f},
        // H2O2
        {1000.0f, 4.27611269f, -5.42822417e-4f, 1.67335701e-5f, -2.15770813e-8f,
         8.62454363e-12f, -17702.5821f, 3.43505074f, 4.16500285f,
         4.90831694e-3f, -1.90139225e-6f, 3.71185986e-10f, -2.87908305e-14f,
         -17861.7877f, 2.91615662f},
        // N2
        {1000.0f, 3.29867700f, 1.40824040e-3f, -3.96322200e-6f, 5.64151500e-9f,
         -2.44485400e-12f, -1020.89990f, 3.95037200f, 2.92664000f,
         1.48797680e-3f, -5.68476000e-7f, 1.00970380e-10f, -6.75335100e-15f,
         -922.797700f, 5.98052800f},
    };
    memcpy(nasa7, n7, sizeof n7);

    // Elements (E = 3): 0=H, 1=O, 2=N
    if (elem_mat != NULL) {
        static const float em[3 * 9] = {
            2, 0, 2, 1, 1, 0, 1, 2, 0, // H
            0, 2, 1, 1, 0, 1, 2, 2, 0, // O
            0, 0, 0, 0, 0, 0, 0, 0, 2, // N
        };
        memcpy(elem_mat, em, sizeof em);
    }

    if (nu_fwd == NULL) return;
    // 10 reactions (SI: mol/m^3, s, K)
    const int K = 9, R = 10;
    memset(nu_fwd, 0, (size_t)R * K * sizeof(float));
    memset(nu_rev, 0, (size_t)R * K * sizeof(float));
    memset(arrh, 0, (size_t)R * 3u * sizeof(float));
    memset(rtype, 0, (size_t)R * sizeof(uint32_t));
    for (int i = 0; i < R * K; i++) tb_eff[i] = 1.0f;
    memset(arrh_low, 0, (size_t)R * 3u * sizeof(float));
    memset(troe, 0, (size_t)R * 4u * sizeof(float));

    // r0: H + O2 <=> O + OH
    nu_fwd[0*K+4]=1; nu_fwd[0*K+1]=1; nu_rev[0*K+5]=1; nu_rev[0*K+3]=1;
    arrh[0*3+0]=2.65e10f; arrh[0*3+1]=-0.6707f; arrh[0*3+2]=8576.0f;
    // r1: O + H2 <=> H + OH
    nu_fwd[1*K+5]=1; nu_fwd[1*K+0]=1; nu_rev[1*K+4]=1; nu_rev[1*K+3]=1;
    arrh[1*3+0]=3.87e-2f; arrh[1*3+1]=2.7f; arrh[1*3+2]=3150.0f;
    // r2: OH + H2 <=> H + H2O
    nu_fwd[2*K+3]=1; nu_fwd[2*K+0]=1; nu_rev[2*K+4]=1; nu_rev[2*K+2]=1;
    arrh[2*3+0]=2.16e2f; arrh[2*3+1]=1.51f; arrh[2*3+2]=1726.0f;
    // r3: 2 OH <=> O + H2O
    nu_fwd[3*K+3]=2; nu_rev[3*K+5]=1; nu_rev[3*K+2]=1;
    arrh[3*3+0]=3.57e-2f; arrh[3*3+1]=2.4f; arrh[3*3+2]=-1062.0f;
    // r4: H + OH + M <=> H2O + M (three-body)
    nu_fwd[4*K+4]=1; nu_fwd[4*K+3]=1; nu_rev[4*K+2]=1;
    arrh[4*3+0]=2.2e10f; arrh[4*3+1]=-2.0f; arrh[4*3+2]=0.0f;
    rtype[4] = BM_THERMO_RXN_THREE_BODY;
    tb_eff[4*K+2] = 6.4f; tb_eff[4*K+0] = 2.0f;
    // r5: H + O2 + M <=> HO2 + M (three-body)
    nu_fwd[5*K+4]=1; nu_fwd[5*K+1]=1; nu_rev[5*K+6]=1;
    arrh[5*3+0]=2.8e6f; arrh[5*3+1]=-0.86f; arrh[5*3+2]=0.0f;
    rtype[5] = BM_THERMO_RXN_THREE_BODY;
    tb_eff[5*K+2] = 10.0f; tb_eff[5*K+0] = 2.5f;
    // r6: H + HO2 <=> 2 OH
    nu_fwd[6*K+4]=1; nu_fwd[6*K+6]=1; nu_rev[6*K+3]=2;
    arrh[6*3+0]=8.4e7f; arrh[6*3+1]=0.0f; arrh[6*3+2]=320.0f;
    // r7: H + HO2 <=> O2 + H2
    nu_fwd[7*K+4]=1; nu_fwd[7*K+6]=1; nu_rev[7*K+1]=1; nu_rev[7*K+0]=1;
    arrh[7*3+0]=4.48e7f; arrh[7*3+1]=0.0f; arrh[7*3+2]=538.0f;
    // r8: HO2 + HO2 <=> O2 + H2O2
    nu_fwd[8*K+6]=2; nu_rev[8*K+1]=1; nu_rev[8*K+7]=1;
    arrh[8*3+0]=1.3e5f; arrh[8*3+1]=0.0f; arrh[8*3+2]=-820.0f;
    // r9: 2 OH (+M) <=> H2O2 (+M) (Troe falloff)
    nu_fwd[9*K+3]=2; nu_rev[9*K+7]=1;
    arrh[9*3+0]=7.4e7f; arrh[9*3+1]=-0.37f; arrh[9*3+2]=0.0f;
    rtype[9] = BM_THERMO_RXN_TROE;
    arrh_low[9*3+0]=2.3e6f; arrh_low[9*3+1]=-0.9f; arrh_low[9*3+2]=-855.0f;
    troe[9*4+0]=0.7346f; troe[9*4+1]=94.0f; troe[9*4+2]=1756.0f; troe[9*4+3]=5182.0f;
    tb_eff[9*K+2] = 6.0f; tb_eff[9*K+0] = 2.0f;
}

// Closed reciprocal view-factor matrix: sum_j F_ij = 1, A_i F_ij = A_j F_ji.
static void fill_closed_vf(uint32_t N, const float *area, float *F, uint64_t *st)
{
    double *W = (double *)calloc((size_t)N * N, sizeof(double));
    for (uint32_t i = 0u; i < N; i++) {
        for (uint32_t j = i + 1u; j < N; j++) {
            double v = 0.2 + 0.8 * (double)rng_u01(st);
            W[(size_t)i * N + j] = v * sqrt((double)area[i] * (double)area[j]);
            W[(size_t)j * N + i] = W[(size_t)i * N + j];
        }
    }
    // Sinkhorn-Knopp symmetric scaling so off-diag row sums of W_ij equal 0.9*A_i -> rem = 0.1 > 0
    double *d = (double *)malloc((size_t)N * sizeof(double));
    for (uint32_t i = 0u; i < N; i++) d[i] = 1.0;
    for (int it = 0; it < 120; it++) {
        for (uint32_t i = 0u; i < N; i++) {
            double s = 0.0;
            for (uint32_t j = 0u; j < N; j++) s += W[(size_t)i * N + j] * d[j];
            if (s > 0.0) d[i] = sqrt(d[i] * ((0.9 * (double)area[i]) / s));
        }
    }
    for (uint32_t i = 0u; i < N; i++) {
        double row_s = 0.0;
        for (uint32_t j = 0u; j < N; j++) {
            double w = d[i] * W[(size_t)i * N + j] * d[j];
            double f = w / (double)area[i];
            F[(size_t)i * N + j] = (float)f;
            row_s += f;
        }
        double rem = 1.0 - row_s;
        F[(size_t)i * N + i] = (float)(rem > 0.0 ? rem : 0.0);
    }
    free(d);
    free(W);
}

// ---------------------------------------------------------------------------
// Non-HW Test 1: Strict Parameter Validation (NONFINITE > RANGE Priority)
// ---------------------------------------------------------------------------

static void test_param_checks(void)
{
    CHECK(bm_thermo_vle_params_check(NULL) == BM_ERR_ARG);
    bm_thermo_vle_params vp = {.batch = 4u, .n_comp = 6u, .eos = BM_THERMO_EOS_PR};
    CHECK(bm_thermo_vle_params_check(&vp) == BM_OK);
    vp.batch = 0u;
    CHECK(bm_thermo_vle_params_check(&vp) == BM_ERR_RANGE);
    vp.tol = NAN; // Simultaneous invalid batch=0 AND NaN -> NONFINITE wins!
    CHECK(bm_thermo_vle_params_check(&vp) == BM_ERR_NONFINITE);
    vp.batch = 4u; vp.tol = INFINITY;
    CHECK(bm_thermo_vle_params_check(&vp) == BM_ERR_NONFINITE);
    vp.tol = 0.5f;
    CHECK(bm_thermo_vle_params_check(&vp) == BM_ERR_RANGE);
    vp.tol = 0.0f; vp.flags = 1u;
    CHECK(bm_thermo_vle_params_check(&vp) == BM_ERR_RANGE);

    CHECK(bm_thermo_chem_params_check(NULL) == BM_ERR_ARG);
    bm_thermo_chem_params cp = {.batch = 8u, .n_species = 9u, .n_rxns = 10u};
    CHECK(bm_thermo_chem_params_check(&cp) == BM_OK);
    cp.n_rxns = 0u; cp.p_ref = NAN;
    CHECK(bm_thermo_chem_params_check(&cp) == BM_ERR_NONFINITE);
    cp.p_ref = 0.0f;
    CHECK(bm_thermo_chem_params_check(&cp) == BM_ERR_RANGE);

    CHECK(bm_thermo_reactor_params_check(NULL) == BM_ERR_ARG);
    bm_thermo_reactor_params rp = {
        .batch = 4u, .n_species = 9u, .n_rxns = 10u, .n_sub = 8u, .dt = 1e-4f};
    CHECK(bm_thermo_reactor_params_check(&rp) == BM_OK);
    rp.n_sub = 0u; rp.dt = NAN;
    CHECK(bm_thermo_reactor_params_check(&rp) == BM_ERR_NONFINITE);
    rp.dt = -1e-4f; rp.n_sub = 8u;
    CHECK(bm_thermo_reactor_params_check(&rp) == BM_ERR_RANGE);

    CHECK(bm_thermo_transport_params_check(NULL) == BM_ERR_ARG);
    bm_thermo_transport_params tp = {.batch = 4u, .n_species = 6u};
    CHECK(bm_thermo_transport_params_check(&tp) == BM_OK);
    tp.n_species = 33u;
    CHECK(bm_thermo_transport_params_check(&tp) == BM_ERR_RANGE);

    CHECK(bm_thermo_gibbs_params_check(NULL) == BM_ERR_ARG);
    bm_thermo_gibbs_params gp = {.batch = 4u, .n_species = 8u, .n_elems = 3u};
    CHECK(bm_thermo_gibbs_params_check(&gp) == BM_OK);
    gp.n_elems = 9u; gp.tol = NAN;
    CHECK(bm_thermo_gibbs_params_check(&gp) == BM_ERR_NONFINITE);
    gp.tol = 0.0f;
    CHECK(bm_thermo_gibbs_params_check(&gp) == BM_ERR_RANGE);

    CHECK(bm_thermo_rad_params_check(NULL) == BM_ERR_ARG);
    bm_thermo_rad_params radp = {.batch = 4u, .n_surf = 8u};
    CHECK(bm_thermo_rad_params_check(&radp) == BM_OK);
    radp.n_surf = 1u; radp.tol = NAN;
    CHECK(bm_thermo_rad_params_check(&radp) == BM_ERR_NONFINITE);
    radp.tol = 0.0f;
    CHECK(bm_thermo_rad_params_check(&radp) == BM_ERR_RANGE);
}

// ---------------------------------------------------------------------------
// Non-HW Test 2: Pillar 1 Exact VLE Flash Proofs (PR76 & SRK72)
// ---------------------------------------------------------------------------

static double check_cubic_residual(double Z, uint32_t C, const double *comp,
                                   const float *tc, const float *pc,
                                   const float *om, const float *kij, double T,
                                   double P, int is_pr)
{
    double oma = is_pr ? 0.4572355289213822 : 0.4274802335403414;
    double omb = is_pr ? 0.07779607390388846 : 0.08664034996495773;
    double sqA[32], Bi[32], A = 0.0, B = 0.0;
    for (uint32_t i = 0u; i < C; i++) {
        double w = (double)om[i];
        double kap = is_pr ? (0.37464 + 1.54226 * w - 0.26992 * w * w)
                           : (0.480 + 1.574 * w - 0.176 * w * w);
        double Tr = T / (double)tc[i], Pr = P / (double)pc[i];
        double rt = 1.0 + kap * (1.0 - sqrt(Tr));
        sqA[i] = sqrt(oma * Pr / (Tr * Tr) * rt * rt);
        Bi[i] = omb * Pr / Tr;
        B += comp[i] * Bi[i];
    }
    for (uint32_t i = 0u; i < C; i++) {
        for (uint32_t j = 0u; j < C; j++) {
            double k = kij != NULL ? (double)kij[i * C + j] : 0.0;
            A += comp[i] * comp[j] * (1.0 - k) * sqA[i] * sqA[j];
        }
    }
    if (is_pr) {
        return fabs(Z * Z * Z - (1.0 - B) * Z * Z +
                    (A - 3.0 * B * B - 2.0 * B) * Z -
                    (A * B - B * B - B * B * B));
    }
    return fabs(Z * Z * Z - Z * Z + (A - B - B * B) * Z - A * B);
}

static void test_cpu_vle(void)
{
    float tc[6], pc[6], om[6], kij[36];
    fill_vle_fixture6(tc, pc, om, kij);

    const uint32_t B = 64u, C = 6u;
    float temp[64], pres[64], z[64 * 6];
    float beta1[64], x1[64 * 6], y1[64 * 6], zl1[64], zv1[64], fe1[64];
    float beta10[64], x10[64 * 6], y10[64 * 6], zl10[64], zv10[64], fe10[64];

    uint64_t rng = 0x172001ull;
    for (uint32_t b = 0u; b < B; b++) {
        if (b < 40u) {
            // Two-phase natural gas states
            temp[b] = 220.0f + 90.0f * rng_u01(&rng);
            pres[b] = 1.5e6f + 3.0e6f * rng_u01(&rng);
        } else if (b < 52u) {
            // Subcooled liquid
            temp[b] = 180.0f;
            pres[b] = 1.2e7f;
        } else {
            // Superheated vapor
            temp[b] = 480.0f;
            pres[b] = 2.0e5f;
        }
        float zs = 0.0f;
        const float base[6] = {0.50f, 0.15f, 0.12f, 0.10f, 0.08f, 0.05f};
        for (uint32_t i = 0u; i < C; i++) {
            z[b * C + i] = base[i] * (0.6f + 0.8f * rng_u01(&rng));
            zs += z[b * C + i];
        }
        for (uint32_t i = 0u; i < C; i++) z[b * C + i] /= zs;
    }

    for (int eos_i = 0; eos_i < 2; eos_i++) {
        bm_thermo_vle_params par1 = {.batch = B,
                                     .n_comp = C,
                                     .eos = (bm_thermo_eos)eos_i,
                                     .max_iters = 150u,
                                     .tol = 1e-6f,
                                     .threads = 1u};
        bm_thermo_vle_params par10 = par1;
        par10.threads = 0u;
        bm_thermo_info info1 = {0}, info10 = {0};

        CHECK(bm_cpu_thermo_vle_flash_f32(tc, pc, om, kij, temp, pres, z, beta1,
                                          x1, y1, zl1, zv1, fe1, &par1, &info1) ==
              BM_OK);
        CHECK(bm_cpu_thermo_vle_flash_f32(tc, pc, om, kij, temp, pres, z,
                                          beta10, x10, y10, zl10, zv10, fe10,
                                          &par10, &info10) == BM_OK);
        CHECK(info1.cpu_items == B && info10.cpu_items == B);

        int two_phase_cnt = 0;
        for (uint32_t b = 0u; b < B; b++) {
            CHECK_NEAR(beta1[b], beta10[b], 1e-6);
            CHECK(beta1[b] >= 0.0f && beta1[b] <= 1.0f);
            double sx = 0.0, sy = 0.0;
            double xd[6], yd[6];
            for (uint32_t i = 0u; i < C; i++) {
                float xi = x1[b * C + i], yi = y1[b * C + i];
                CHECK_NEAR(xi, x10[b * C + i], 1e-6);
                CHECK_NEAR(yi, y10[b * C + i], 1e-6);
                CHECK(xi >= 0.0f && yi >= 0.0f);
                sx += xi;
                sy += yi;
                xd[i] = xi;
                yd[i] = yi;
                double mb = (1.0 - beta1[b]) * xi + beta1[b] * yi;
                CHECK_NEAR(mb, z[b * C + i], 1e-6);
            }
            CHECK_NEAR(sx, 1.0, 1e-5);
            CHECK_NEAR(sy, 1.0, 1e-5);
            double rl = check_cubic_residual(zl1[b], C, xd, tc, pc, om, kij,
                                             temp[b], pres[b], eos_i == 0);
            double rv = check_cubic_residual(zv1[b], C, yd, tc, pc, om, kij,
                                             temp[b], pres[b], eos_i == 0);
            CHECK(rl < 1e-5);
            CHECK(rv < 1e-5);
            if (beta1[b] > 1e-4f && beta1[b] < 1.0f - 1e-4f) {
                two_phase_cnt++;
                CHECK(fe1[b] < 1e-4f);
            }
        }
        CHECK(two_phase_cnt >= 10);
    }

    // Pure component propane (C=1) boiling check: Tb(1 atm) ~ 231 K
    float tc1[1] = {369.83f}, pc1[1] = {4248000.0f}, om1[1] = {0.1523f};
    float t1[2] = {210.0f, 260.0f}, p_atm[2] = {101325.0f, 101325.0f};
    float zf_pure[2] = {1.0f, 1.0f}, b1[2], x_1[2], y_1[2], zl_1[2], zv_1[2];
    bm_thermo_vle_params par_pure = {.batch = 2u, .n_comp = 1u, .eos = BM_THERMO_EOS_PR};
    CHECK(bm_cpu_thermo_vle_flash_f32(tc1, pc1, om1, NULL, t1, p_atm, zf_pure,
                                      b1, x_1, y_1, zl_1, zv_1, NULL, &par_pure,
                                      NULL) == BM_OK);
    CHECK(b1[0] == 0.0f && zl_1[0] < 0.05f); // Subcooled liquid at 210 K
    CHECK(b1[1] == 1.0f && zv_1[1] > 0.90f); // Superheated vapor at 260 K

    // NONFINITE > RANGE priority across descriptor (tc = -1 -> RANGE) + batch (temp = NAN)
    float tc_bad[6];
    memcpy(tc_bad, tc, sizeof tc);
    tc_bad[0] = -10.0f;
    float temp_nan[64];
    memcpy(temp_nan, temp, sizeof temp);
    temp_nan[5] = NAN;
    bm_thermo_vle_params pchk = {.batch = B, .n_comp = C};
    CHECK(bm_cpu_thermo_vle_flash_f32(tc_bad, pc, om, kij, temp, pres, z, beta1,
                                      x1, y1, NULL, NULL, NULL, &pchk, NULL) ==
          BM_ERR_RANGE);
    CHECK(bm_cpu_thermo_vle_flash_f32(tc_bad, pc, om, kij, temp_nan, pres, z,
                                      beta1, x1, y1, NULL, NULL, NULL, &pchk,
                                      NULL) == BM_ERR_NONFINITE);
    // Overlap check
    CHECK(bm_cpu_thermo_vle_flash_f32(tc, pc, om, kij, temp, pres, z, temp, x1,
                                      y1, NULL, NULL, NULL, &pchk, NULL) ==
          BM_ERR_ARG);
}

// ---------------------------------------------------------------------------
// Non-HW Test 3: Pillar 2 Exact NASA-7 & Detailed Balance Kinetics Proofs
// ---------------------------------------------------------------------------

static void test_cpu_chem_rates(void)
{
    const uint32_t K = 9u, R = 10u, B = 32u;
    float nasa7[9 * 15], mw[9], em[3 * 9], nf[10 * 9], nr[10 * 9], arrh[10 * 3];
    uint32_t rt[10];
    float tb[10 * 9], alow[10 * 3], troe[10 * 4];
    fill_h2o2_mech(nasa7, mw, em, nf, nr, arrh, rt, tb, alow, troe);

    float temp[32], pres[32], y[32 * 9];
    uint64_t rng = 0x172002ull;
    for (uint32_t b = 0u; b < B; b++) {
        temp[b] = (b < 16u) ? (500.0f + 450.0f * rng_u01(&rng))
                            : (1050.0f + 1500.0f * rng_u01(&rng));
        pres[b] = 5e4f + 5e5f * rng_u01(&rng);
        float ys = 0.0f;
        for (uint32_t k = 0u; k < K; k++) {
            y[b * K + k] = 0.01f + rng_u01(&rng);
            ys += y[b * K + k];
        }
        for (uint32_t k = 0u; k < K; k++) y[b * K + k] /= ys;
    }

    float w1[32 * 9], w10[32 * 9], cp[32 * 9], h[32 * 9], s[32 * 9], g[32 * 9],
        q[32 * 10];
    bm_thermo_chem_params par1 = {.batch = B, .n_species = K, .n_rxns = R, .threads = 1u};
    bm_thermo_chem_params par10 = {.batch = B, .n_species = K, .n_rxns = R, .threads = 0u};
    CHECK(bm_cpu_thermo_chem_rates_f32(nasa7, mw, nf, nr, arrh, rt, tb, alow,
                                       troe, temp, pres, y, w1, cp, h, s, g, q,
                                       &par1, NULL) == BM_OK);
    CHECK(bm_cpu_thermo_chem_rates_f32(nasa7, mw, nf, nr, arrh, rt, tb, alow,
                                       troe, temp, pres, y, w10, NULL, NULL,
                                       NULL, NULL, NULL, &par10, NULL) == BM_OK);

    for (uint32_t b = 0u; b < B; b++) {
        // Exact G = H - T*S and mass + elemental atom conservation
        double mass_net = 0.0, mass_abs = 0.0;
        double elem_net[3] = {0.0, 0.0, 0.0}, elem_abs[3] = {0.0, 0.0, 0.0};
        for (uint32_t k = 0u; k < K; k++) {
            uint32_t idx = b * K + k;
            CHECK_NEAR(w1[idx], w10[idx], 1e-5 * (fabs(w1[idx]) + 1.0));
            CHECK_NEAR(g[idx], h[idx] - s[idx], 1e-5 * (fabs(h[idx]) + 1.0));
            mass_net += (double)mw[k] * (double)w1[idx];
            mass_abs += (double)mw[k] * fabs((double)w1[idx]);
            for (int e = 0; e < 3; e++) {
                elem_net[e] += (double)em[e * K + k] * (double)w1[idx];
                elem_abs[e] += (double)em[e * K + k] * fabs((double)w1[idx]);
            }
        }
        CHECK(fabs(mass_net) / (mass_abs + 1e-30) < 1e-6);
        for (int e = 0; e < 3; e++) {
            CHECK(fabs(elem_net[e]) / (elem_abs[e] + 1e-30) < 1e-6);
        }
    }

    // Exact thermodynamic derivative d(H/R)/dT == Cp/R across low & high T
    const float test_T[2] = {600.0f, 1600.0f};
    const float dT = 2.0f;
    for (int ti = 0; ti < 2; ti++) {
        float t3[3] = {test_T[ti] - dT, test_T[ti], test_T[ti] + dT};
        float pr3[3] = {101325.0f, 101325.0f, 101325.0f};
        float y3[3 * 9], wd3[3 * 9], cp3[3 * 9], h3[3 * 9];
        for (int j = 0; j < 27; j++) y3[j] = 1.0f / 9.0f;
        bm_thermo_chem_params pd = {.batch = 3u, .n_species = K, .n_rxns = R};
        CHECK(bm_cpu_thermo_chem_rates_f32(nasa7, mw, nf, nr, arrh, rt, tb, alow,
                                           troe, t3, pr3, y3, wd3, cp3, h3, NULL,
                                           NULL, NULL, &pd, NULL) == BM_OK);
        for (uint32_t k = 0u; k < K; k++) {
            double hm = (double)h3[0 * K + k] * (double)t3[0];
            double hp = (double)h3[2 * K + k] * (double)t3[2];
            double fd = (hp - hm) / (2.0 * (double)dT);
            CHECK_NEAR(fd, cp3[1 * K + k], 1e-3);
        }
    }

    // Exact microscopic reversibility (detailed balance): Q == K_c => wdot == 0
    // Single reaction: 2 H2 + O2 <=> 2 H2O (K=3, R=1)
    float n7_3[3 * 15], mw_3[3], nf_1[3] = {2, 1, 0}, nr_1[3] = {0, 0, 2};
    memcpy(n7_3, nasa7, 3u * 15u * sizeof(float));
    memcpy(mw_3, mw, 3u * sizeof(float));
    float a_1[3] = {1e8f, 0.0f, 5000.0f};
    float T_eq = 2000.0f, P_eq = 101325.0f;
    // Compute G/RT at 2000 K
    float wd_t[3], g_t[3], y_init[3] = {0.2f, 0.4f, 0.4f};
    bm_thermo_chem_params peq = {.batch = 1u, .n_species = 3u, .n_rxns = 1u};
    CHECK(bm_cpu_thermo_chem_rates_f32(n7_3, mw_3, nf_1, nr_1, a_1, NULL, NULL,
                                       NULL, NULL, &T_eq, &P_eq, y_init, wd_t,
                                       NULL, NULL, NULL, g_t, NULL, &peq,
                                       NULL) == BM_OK);
    double dG = 2.0 * g_t[2] - 2.0 * g_t[0] - g_t[1];
    double c_ref = kPref / (kRu * (double)T_eq);
    double Kc = pow(c_ref, -1.0) * exp(-dG);
    // Choose X0 = 0.25, X1 = 0.25? No: set C0 = 0.1, C1 = 0.2 -> C2 = sqrt(Kc * C0^2 * C1)
    double c0 = 0.5, c1 = 0.5;
    double c2 = sqrt(Kc * c0 * c0 * c1);
    double cs = c0 + c1 + c2;
    double P_adj = cs * kRu * (double)T_eq;
    double m0 = c0 * mw_3[0], m1 = c1 * mw_3[1], m2 = c2 * mw_3[2];
    double ms = m0 + m1 + m2;
    float y_eq[3] = {(float)(m0 / ms), (float)(m1 / ms), (float)(m2 / ms)};
    float P_adj_f = (float)P_adj;
    float q_eq[1] = {0.0f};
    CHECK(bm_cpu_thermo_chem_rates_f32(n7_3, mw_3, nf_1, nr_1, a_1, NULL, NULL,
                                       NULL, NULL, &T_eq, &P_adj_f, y_eq, wd_t,
                                       NULL, NULL, NULL, NULL, q_eq, &peq,
                                       NULL) == BM_OK);
    double gross_q = 1e8 * exp(-5000.0 / 2000.0) * c0 * c0 * c1;
    CHECK(fabs((double)q_eq[0]) / (gross_q + 1e-30) < 1e-5);
    for (int k = 0; k < 3; k++) {
        CHECK(fabs((double)wd_t[k]) / (gross_q + 1e-30) < 1e-5);
    }
}

// ---------------------------------------------------------------------------
// Non-HW Test 4: Pillar 3 Stiff 0D Autoignition Reactor Proofs
// ---------------------------------------------------------------------------

static void test_cpu_reactor(void)
{
    const uint32_t K = 9u, R = 10u, B = 16u;
    float nasa7[9 * 15], mw[9], em[3 * 9], nf[10 * 9], nr[10 * 9], arrh[10 * 3];
    uint32_t rt[10];
    float tb[10 * 9], alow[10 * 3], troe[10 * 4];
    fill_h2o2_mech(nasa7, mw, em, nf, nr, arrh, rt, tb, alow, troe);

    float ti[16], pi[16], yi[16 * 9];
    float to1[16], po1[16], yo1[16 * 9], he1[16];
    float to10[16], po10[16], yo10[16 * 9], he10[16];
    for (uint32_t b = 0u; b < B; b++) {
        ti[b] = 1150.0f + 20.0f * (float)b;
        pi[b] = 101325.0f * (1.0f + 0.1f * (float)(b % 4u));
        // Stoichiometric H2/O2/N2 with tiny radical seed
        float raw[9] = {0.0285f, 0.226f, 0.0f, 1e-5f, 1e-5f, 0.0f, 0.0f, 0.0f, 0.74548f};
        float s = 0.0f;
        for (uint32_t k = 0u; k < K; k++) s += raw[k];
        for (uint32_t k = 0u; k < K; k++) yi[b * K + k] = raw[k] / s;
    }

    for (int mode = 0; mode < 2; mode++) {
        bm_thermo_reactor_params par1 = {
            .batch = B, .n_species = K, .n_rxns = R, .n_sub = 32u,
            .mode = (bm_thermo_reactor_mode)mode, .dt = 2e-5f, .threads = 1u,
            .flags = BM_THERMO_REACTOR_FLAG_ADAPTIVE};
        bm_thermo_reactor_params par10 = par1;
        par10.threads = 0u;
        CHECK(bm_cpu_thermo_reactor_f32(nasa7, mw, nf, nr, arrh, rt, tb, alow,
                                        troe, ti, pi, yi, to1, po1, yo1, he1,
                                        &par1, NULL) == BM_OK);
        CHECK(bm_cpu_thermo_reactor_f32(nasa7, mw, nf, nr, arrh, rt, tb, alow,
                                        troe, ti, pi, yi, to10, po10, yo10,
                                        he10, &par10, NULL) == BM_OK);
        for (uint32_t b = 0u; b < B; b++) {
            CHECK_NEAR(to1[b], to10[b], 1e-4 * (fabs(to1[b]) + 1.0));
            CHECK_NEAR(po1[b], po10[b], 1e-4 * (fabs(po1[b]) + 1.0));
            CHECK(he1[b] < 1e-4f);
            if (mode == 0) CHECK_NEAR(po1[b], pi[b], 1e-3);
            double ysum = 0.0;
            double e0[3] = {0.0, 0.0, 0.0}, ef[3] = {0.0, 0.0, 0.0};
            for (uint32_t k = 0u; k < K; k++) {
                float yk = yo1[b * K + k];
                CHECK(yk >= 0.0f && isfinite(yk));
                CHECK_NEAR(yk, yo10[b * K + k], 1e-5);
                ysum += yk;
                for (int e = 0; e < 3; e++) {
                    e0[e] += (double)em[e * K + k] * (double)yi[b * K + k] / (double)mw[k];
                    ef[e] += (double)em[e * K + k] * (double)yk / (double)mw[k];
                }
            }
            CHECK_NEAR(ysum, 1.0, 1e-5);
            for (int e = 0; e < 3; e++) {
                CHECK(fabs(ef[e] - e0[e]) / (e0[e] + 1e-12) < 1e-4);
            }
        }
        // Hot stoichiometric H2/O2/N2 must ignite (temperature rise > 500 K)
        CHECK(to1[B - 1u] - ti[B - 1u] > 500.0f);
    }
}

// ---------------------------------------------------------------------------
// Non-HW Test 5: Pillar 4 Chapman-Enskog Gas Transport Proofs
// ---------------------------------------------------------------------------

static void test_cpu_transport(void)
{
    // H2, O2, H2O, N2, CO2, CH4
    const uint32_t K = 6u, B = 24u;
    const float mw[6] = {0.002016f, 0.031999f, 0.018015f,
                         0.028013f, 0.044010f, 0.016043f};
    const float sig[6] = {2.920f, 3.458f, 2.605f, 3.621f, 3.763f, 3.746f};
    const float eps[6] = {38.0f, 107.4f, 572.4f, 97.53f, 244.0f, 141.4f};
    const float cpr[6] = {3.47f, 3.53f, 4.04f, 3.50f, 4.46f, 4.29f};

    float temp[24], pres[24], X[24 * 6], gx[24 * 6];
    uint64_t rng = 0x172004ull;
    for (uint32_t b = 0u; b < B; b++) {
        temp[b] = 300.0f + 1500.0f * rng_u01(&rng);
        pres[b] = 5e4f + 5e5f * rng_u01(&rng);
        if (b < K) {
            // Pure species limit for species b
            for (uint32_t k = 0u; k < K; k++) X[b * K + k] = (k == b) ? 1.0f : 0.0f;
        } else {
            float xs = 0.0f;
            for (uint32_t k = 0u; k < K; k++) {
                X[b * K + k] = 0.05f + rng_u01(&rng);
                xs += X[b * K + k];
            }
            for (uint32_t k = 0u; k < K; k++) X[b * K + k] /= xs;
        }
        float gs = 0.0f;
        for (uint32_t k = 0u; k < K; k++) {
            gx[b * K + k] = -0.5f + rng_u01(&rng);
            gs += gx[b * K + k];
        }
        gx[b * K + K - 1u] -= gs;
    }

    float mu1[24], lam1[24], dkm1[24 * 6], dij1[24 * 36], flux1[24 * 6];
    float mu10[24], lam10[24], dkm10[24 * 6];
    for (int rule = 0; rule < 2; rule++) {
        bm_thermo_transport_params par1 = {.batch = B, .n_species = K,
                                           .cond_rule = (bm_thermo_cond_rule)rule,
                                           .threads = 1u};
        bm_thermo_transport_params par10 = par1;
        par10.threads = 0u;
        CHECK(bm_cpu_thermo_transport_f32(mw, sig, eps, cpr, temp, pres, X, gx,
                                          mu1, lam1, dkm1, dij1, flux1, &par1,
                                          NULL) == BM_OK);
        CHECK(bm_cpu_thermo_transport_f32(mw, sig, eps, cpr, temp, pres, X, NULL,
                                          mu10, lam10, dkm10, NULL, NULL, &par10,
                                          NULL) == BM_OK);
        for (uint32_t b = 0u; b < B; b++) {
            CHECK(mu1[b] > 0.0f && lam1[b] > 0.0f);
            CHECK_NEAR(mu1[b], mu10[b], 1e-6 * mu1[b]);
            CHECK_NEAR(lam1[b], lam10[b], 1e-6 * lam1[b]);
            // Exact binary symmetry D_jk == D_kj
            for (uint32_t j = 0u; j < K; j++) {
                CHECK(dkm1[b * K + j] > 0.0f);
                for (uint32_t k = 0u; k < K; k++) {
                    float djk = dij1[b * K * K + j * K + k];
                    float dkj = dij1[b * K * K + k * K + j];
                    CHECK(djk > 0.0f && djk == dkj);
                }
            }
            // Pure species limit: b < K has X_b == 1 -> D_{b,m} == D_{bb}
            if (b < K) {
                CHECK_NEAR(dkm1[b * K + b], dij1[b * K * K + b * K + b],
                           1e-6 * dkm1[b * K + b]);
            }
            // Exact zero-sum Stefan-Maxwell corrected diffusive mass flux
            double jsum = 0.0, jabs = 0.0;
            for (uint32_t k = 0u; k < K; k++) {
                jsum += (double)flux1[b * K + k];
                jabs += fabs((double)flux1[b * K + k]);
            }
            CHECK(fabs(jsum) / (jabs + 1e-30) < 1e-6);
        }
    }
    // flux_out without grad_x must return BM_ERR_ARG
    bm_thermo_transport_params pchk = {.batch = B, .n_species = K};
    CHECK(bm_cpu_thermo_transport_f32(mw, sig, eps, cpr, temp, pres, X, NULL,
                                      mu1, lam1, dkm1, NULL, flux1, &pchk,
                                      NULL) == BM_ERR_ARG);
}

// ---------------------------------------------------------------------------
// Non-HW Test 6: Pillar 5 NASA CEA Gibbs Equilibrium Proofs
// ---------------------------------------------------------------------------

static void test_cpu_gibbs(void)
{
    // Part A: Analytical dissociation N2O4 <=> 2 NO2 (K=2, E=1)
    // Constant NASA-7 (a1..a4 = 0) gives exact analytical G^0/(R T)
    const float T_a = 320.0f, P_a = 101325.0f;
    // Set g0(N2O4)/(RT) = -2.0, g0(NO2)/(RT) = -0.5 -> dG/RT = 2*(-0.5) - (-2.0) = +1.0
    // => Kp = exp(-1.0)
    float n7_d[2 * 15];
    memset(n7_d, 0, sizeof n7_d);
    n7_d[0] = 1000.0f; n7_d[1] = 0.0f; n7_d[6] = -2.0f * T_a; n7_d[7] = 0.0f;
    n7_d[8] = 0.0f; n7_d[13] = -2.0f * T_a; n7_d[14] = 0.0f;
    n7_d[15] = 1000.0f; n7_d[16] = 0.0f; n7_d[21] = -0.5f * T_a; n7_d[22] = 0.0f;
    n7_d[23] = 0.0f; n7_d[28] = -0.5f * T_a; n7_d[29] = 0.0f;
    // Wait: elem_mat: 1 element (NO2 moiety): N2O4 has 2, NO2 has 1; b = 2.0 (1 mol N2O4)
    float em_d[2] = {2.0f, 1.0f};
    float b_d[1] = {2.0f}, n_d[2], g_d[1], pi_d[1];
    bm_thermo_gibbs_params gpd = {.batch = 1u, .n_species = 2u, .n_elems = 1u,
                                  .mode = BM_THERMO_GIBBS_TP, .tol = 1e-6f};
    CHECK(bm_cpu_thermo_gibbs_eq_f32(n7_d, em_d, &T_a, &P_a, b_d, NULL, n_d,
                                     NULL, g_d, pi_d, NULL, &gpd, NULL) ==
          BM_OK);
    // Exact: Kp = exp(-1.0) = (4 xi^2)/(1 - xi^2) * (P/P0) -> xi = sqrt(Kp/(Kp+4))
    double Kp = exp(-1.0);
    double xi = sqrt(Kp / (Kp + 4.0));
    CHECK_NEAR(n_d[0], 1.0 - xi, 1e-5);
    CHECK_NEAR(n_d[1], 2.0 * xi, 1e-5);

    // Part B: 9-species H2/O2/N2 combustion equilibrium in BOTH TP and HP modes
    const uint32_t K = 9u, E = 3u, B = 24u;
    float nasa7[9 * 15], mw[9], em[3 * 9];
    fill_h2o2_mech(nasa7, mw, em, NULL, NULL, NULL, NULL, NULL, NULL, NULL);

    float temp[24], pres[24], b_el[24 * 3], h_tgt[24];
    float n1[24 * 9], n10[24 * 9], tout[24], gout[24], pi[24 * 3];
    uint32_t iters[24];
    for (uint32_t b = 0u; b < B; b++) {
        temp[b] = 1800.0f + 60.0f * (float)b;
        pres[b] = 101325.0f * (0.5f + 0.5f * (float)(b % 5u));
        // Equivalence ratio sweep around stoichiometric 2 H2 + O2 + 3.76 N2 -> H=4, O=2, N=7.52
        b_el[b * E + 0u] = 3.0f + 0.1f * (float)b;
        b_el[b * E + 1u] = 2.0f;
        b_el[b * E + 2u] = (b == 0u) ? 0.0f : 7.52f; // b==0 tests zero-element N exclusion
    }

    bm_thermo_gibbs_params par1 = {.batch = B, .n_species = K, .n_elems = E,
                                   .mode = BM_THERMO_GIBBS_TP, .max_iters = 100u,
                                   .tol = 1e-6f, .threads = 1u};
    bm_thermo_gibbs_params par10 = par1;
    par10.threads = 0u;
    CHECK(bm_cpu_thermo_gibbs_eq_f32(nasa7, em, temp, pres, b_el, NULL, n1,
                                     tout, gout, pi, iters, &par1, NULL) == BM_OK);
    CHECK(bm_cpu_thermo_gibbs_eq_f32(nasa7, em, temp, pres, b_el, NULL, n10,
                                     NULL, NULL, NULL, NULL, &par10, NULL) == BM_OK);

    // b==0 had b_N == 0 -> N2 (index 8) must be exactly 0
    CHECK(n1[0 * K + 8u] == 0.0f);

    for (uint32_t b = 0u; b < B; b++) {
        double ntot = 0.0;
        for (uint32_t k = 0u; k < K; k++) {
            CHECK(n1[b * K + k] >= 0.0f);
            CHECK_NEAR(n1[b * K + k], n10[b * K + k], 1e-5 * (n1[b * K + k] + 1.0));
            ntot += (double)n1[b * K + k];
        }
        // Exact elemental conservation ||A n - b||_inf / (||b||_inf + 1) < 1e-5
        double bmax = 1.0;
        for (uint32_t e = 0u; e < E; e++) {
            if (b_el[b * E + e] > bmax) bmax = b_el[b * E + e];
        }
        for (uint32_t e = 0u; e < E; e++) {
            double re = 0.0;
            for (uint32_t k = 0u; k < K; k++) re += em[e * K + k] * n1[b * K + k];
            CHECK(fabs(re - b_el[b * E + e]) / bmax < 1e-5);
        }
        // Exact KKT stationarity |mu_k/(RT) - sum_e a_{ek} pi_e| < 1e-4 for active species
        double T = temp[b], ln_p = log((double)pres[b] / kPref);
        for (uint32_t k = 0u; k < K; k++) {
            double nk = n1[b * K + k];
            if (nk / ntot < 1e-8) continue;
            const float *a = (T <= nasa7[k * 15]) ? (nasa7 + k * 15 + 1) : (nasa7 + k * 15 + 8);
            double h_rt = ((((a[4]*0.2*T + a[3]*0.25)*T + a[2]/3.0)*T + a[1]*0.5)*T + a[0]) + a[5]/T;
            double s_r = (((a[4]*0.25*T + a[3]/3.0)*T + a[2]*0.5)*T + a[1])*T + a[0]*log(T) + a[6];
            double mu = (h_rt - s_r) + log(nk / ntot) + ln_p;
            double pid = 0.0;
            for (uint32_t e = 0u; e < E; e++) pid += em[e * K + k] * pi[b * E + e];
            CHECK_NEAR(mu, pid, 1e-4);
        }
    }

    // Constant-(H, P) adiabatic flame temperature for stoichiometric 2 H2 + O2 + 3.76 N2 at 300 K
    float t_hp_in[4] = {2000.0f, 2000.0f, 2000.0f, 2000.0f};
    float p_hp[4] = {101325.0f, 202650.0f, 506625.0f, 1013250.0f};
    float b_hp[4 * 3];
    for (int b = 0; b < 4; b++) {
        b_hp[b * 3 + 0] = 4.0f;
        b_hp[b * 3 + 1] = 2.0f;
        b_hp[b * 3 + 2] = 7.52f;
        // Enthalpy of 2 H2 + 1 O2 + 3.76 N2 at 300 K: H/R_u ~ 0 (reference elements at 298.15 K)
        h_tgt[b] = 150.0f;
    }
    bm_thermo_gibbs_params php = {.batch = 4u, .n_species = K, .n_elems = E,
                                  .mode = BM_THERMO_GIBBS_HP, .max_iters = 100u,
                                  .tol = 1e-5f};
    float n_hp[4 * 9], t_ad[4];
    CHECK(bm_cpu_thermo_gibbs_eq_f32(nasa7, em, t_hp_in, p_hp, b_hp, h_tgt,
                                     n_hp, t_ad, NULL, NULL, NULL, &php,
                                     NULL) == BM_OK);
    // H2/air stoichiometric adiabatic flame temperature is ~2380 K at 1 atm (rises with P)
    CHECK(t_ad[0] > 2250.0f && t_ad[0] < 2550.0f);
    CHECK(t_ad[3] > t_ad[0]);
}

// ---------------------------------------------------------------------------
// Non-HW Test 7: Pillar 6 Gray Diffuse Enclosure Radiosity Proofs
// ---------------------------------------------------------------------------

static void test_cpu_radiosity(void)
{
    // Part A: Exact closed-form two parallel plates Stefan-Boltzmann proof
    float vf2[4] = {0.0f, 1.0f, 1.0f, 0.0f};
    float a2[2] = {1.0f, 1.0f};
    float e2[2] = {0.8f, 0.6f};
    float t2[2] = {1000.0f, 500.0f};
    float j2[2], q2[2], to2[2], g2[2];
    bm_thermo_rad_params par2 = {.batch = 1u, .n_surf = 2u};
    CHECK(bm_cpu_thermo_radiosity_f32(vf2, a2, e2, NULL, t2, NULL, NULL, j2, q2,
                                      to2, g2, &par2, NULL) == BM_OK);
    double q_exact = kSigma * (pow(1000.0, 4.0) - pow(500.0, 4.0)) /
                     (1.0 / 0.8 + 1.0 / 0.6 - 1.0);
    CHECK_NEAR(q2[0], q_exact, 1e-5 * q_exact);
    CHECK_NEAR(q2[1], -q_exact, 1e-5 * q_exact);
    CHECK_NEAR(to2[0], 1000.0, 1e-4);
    CHECK_NEAR(to2[1], 500.0, 1e-4);

    // Part B: Isothermal zero-flux theorem + closed enclosure energy conservation
    // + nonlinear convective coupling (N = 16 and N = 80)
    const uint32_t Ns[2] = {16u, 80u};
    uint64_t rng = 0x172006ull;
    for (int ni = 0; ni < 2; ni++) {
        const uint32_t N = Ns[ni], B = 4u;
        float *vf = (float *)malloc((size_t)N * N * sizeof(float));
        float *area = (float *)malloc((size_t)B * N * sizeof(float));
        float *eps = (float *)malloc((size_t)B * N * sizeof(float));
        uint32_t *bct = (uint32_t *)malloc((size_t)B * N * sizeof(uint32_t));
        float *bcv = (float *)malloc((size_t)B * N * sizeof(float));
        float *hc = (float *)malloc((size_t)B * N * sizeof(float));
        float *tinf = (float *)malloc((size_t)B * N * sizeof(float));
        float *jo = (float *)malloc((size_t)B * N * sizeof(float));
        float *qo = (float *)malloc((size_t)B * N * sizeof(float));
        float *to = (float *)malloc((size_t)B * N * sizeof(float));
        float *go = (float *)malloc((size_t)B * N * sizeof(float));

        for (uint32_t i = 0u; i < N; i++) area[i] = 0.5f + 2.0f * rng_u01(&rng);
        fill_closed_vf(N, area, vf, &rng);
        for (uint32_t b = 0u; b < B; b++) {
            for (uint32_t i = 0u; i < N; i++) {
                area[b * N + i] = area[i];
                eps[b * N + i] = 0.25f + 0.7f * rng_u01(&rng);
                hc[b * N + i] = 10.0f + 40.0f * rng_u01(&rng);
                tinf[b * N + i] = 350.0f + 100.0f * rng_u01(&rng);
                if (b == 0u) {
                    // Isothermal enclosure -> exact zero net flux everywhere
                    bct[b * N + i] = BM_THERMO_RAD_SPEC_T;
                    bcv[b * N + i] = 750.0f;
                } else if (b == 1u) {
                    // Mixed SPEC_T + adiabatic SPEC_Q
                    if (i % 3u == 0u) {
                        bct[b * N + i] = BM_THERMO_RAD_SPEC_Q;
                        bcv[b * N + i] = 0.0f;
                    } else {
                        bct[b * N + i] = BM_THERMO_RAD_SPEC_T;
                        bcv[b * N + i] = 400.0f + 600.0f * rng_u01(&rng);
                    }
                } else {
                    // Nonlinear coupled SPEC_T + SPEC_Q + CONV
                    uint32_t m = i % 3u;
                    bct[b * N + i] = m;
                    if (m == 0u) bcv[b * N + i] = 500.0f + 500.0f * rng_u01(&rng);
                    else if (m == 1u) bcv[b * N + i] = 0.0f;
                    else bcv[b * N + i] = 2000.0f * rng_u01(&rng);
                }
            }
        }
        bm_thermo_rad_params rp = {.batch = B, .n_surf = N, .max_iters = 40u,
                                   .tol = 1e-5f,
                                   .flags = BM_THERMO_RAD_FLAG_SHARED_VF};
        CHECK(bm_cpu_thermo_radiosity_f32(vf, area, eps, bct, bcv, hc, tinf, jo,
                                          qo, to, go, &rp, NULL) == BM_OK);
        // Check isothermal zero-flux (b == 0)
        double eb0 = kSigma * pow(750.0, 4.0);
        for (uint32_t i = 0u; i < N; i++) {
            CHECK(fabs((double)qo[i]) < 1e-4 * eb0);
            CHECK_NEAR(jo[i], eb0, 1e-4 * eb0);
        }
        // Check closed-enclosure energy conservation sum_i A_i q_i == 0 & conv balance
        for (uint32_t b = 0u; b < B; b++) {
            double net_q = 0.0, abs_q = 0.0;
            for (uint32_t i = 0u; i < N; i++) {
                net_q += (double)area[b * N + i] * (double)qo[b * N + i];
                abs_q += (double)area[b * N + i] * fabs((double)qo[b * N + i]);
                if (bct[b * N + i] == BM_THERMO_RAD_CONV) {
                    double bal = (double)qo[b * N + i] +
                                 (double)hc[b * N + i] *
                                     ((double)to[b * N + i] - (double)tinf[b * N + i]) -
                                 (double)bcv[b * N + i];
                    CHECK(fabs(bal) < 1e-3 * (fabs((double)qo[b * N + i]) +
                                              fabs((double)bcv[b * N + i]) + 100.0));
                }
            }
            if (b == 0u) {
                CHECK(fabs(net_q) / (eb0 * (double)N) < 1e-5);
            } else {
                CHECK(fabs(net_q) / (abs_q + 1.0) < 1e-5);
            }
        }
        free(vf); free(area); free(eps); free(bct); free(bcv);
        free(hc); free(tinf); free(jo); free(qo); free(to); free(go);
    }
}

// ---------------------------------------------------------------------------
// Non-HW Test 8: 4-Thread Concurrent CPU TSan Stress
// ---------------------------------------------------------------------------

static void *cpu_tsan_worker(void *arg)
{
    int id = *(int *)arg;
    float tc[6], pc[6], om[6], kij[36];
    fill_vle_fixture6(tc, pc, om, kij);
    float temp[16], pres[16], z[16 * 6], beta[16], xo[16 * 6], yo[16 * 6];
    for (int b = 0; b < 16; b++) {
        temp[b] = 240.0f + 5.0f * (float)((b + id) % 10);
        pres[b] = 2.0e6f;
        const float zz[6] = {0.5f, 0.15f, 0.12f, 0.1f, 0.08f, 0.05f};
        memcpy(z + b * 6, zz, sizeof zz);
    }
    bm_thermo_vle_params vp = {.batch = 16u, .n_comp = 6u, .threads = 2u};
    for (int r = 0; r < 3; r++) {
        CHECK(bm_cpu_thermo_vle_flash_f32(tc, pc, om, kij, temp, pres, z, beta,
                                          xo, yo, NULL, NULL, NULL, &vp,
                                          NULL) == BM_OK);
    }
    float vf2[4] = {0, 1, 1, 0}, a2[2] = {1, 1}, e2[2] = {0.7f, 0.8f};
    float t2[2] = {900.0f, 400.0f}, j2[2], q2[2], to2[2];
    bm_thermo_rad_params rp = {.batch = 1u, .n_surf = 2u, .threads = 1u};
    for (int r = 0; r < 4; r++) {
        CHECK(bm_cpu_thermo_radiosity_f32(vf2, a2, e2, NULL, t2, NULL, NULL, j2,
                                          q2, to2, NULL, &rp, NULL) == BM_OK);
    }
    return NULL;
}

static void test_cpu_concurrency(void)
{
    pthread_t th[4];
    int ids[4] = {0, 1, 2, 3};
    for (int i = 0; i < 4; i++) CHECK(pthread_create(&th[i], NULL, cpu_tsan_worker, &ids[i]) == 0);
    for (int i = 0; i < 4; i++) pthread_join(th[i], NULL);
}

// ---------------------------------------------------------------------------
// Non-HW Test 9: Audit Hardening (Overflow Output Guards & Optional NaN Parity)
// ---------------------------------------------------------------------------

static void test_cpu_audit_hardening(void)
{
    // 1. Transport overflow guard: huge T / tiny P overflows D_jk & D_{k,m} to Inf
    const float mw[2] = {0.002f, 0.028f};
    const float sig[2] = {3.0f, 3.5f};
    const float eps[2] = {50.0f, 100.0f};
    float T_big = 1e30f, P_tiny = 1e-30f;
    float X2[2] = {0.5f, 0.5f}, gx2[2] = {1.0f, -1.0f};
    float mu_o = 0.0f, lm_o = 0.0f, dkm_o[2], dij_o[4], flx_o[2];
    bm_thermo_transport_params tp = {.batch = 1u, .n_species = 2u};
    CHECK(bm_cpu_thermo_transport_f32(mw, sig, eps, NULL, &T_big, &P_tiny, X2,
                                      gx2, &mu_o, &lm_o, dkm_o, dij_o, flx_o,
                                      &tp, NULL) == BM_ERR_RANGE);

    // 2. VLE overflow guard: extreme P/T overflows sqrtA / Bi
    const float tc1[1] = {300.0f}, pc1[1] = {1e5f}, om1[1] = {0.1f};
    float T_sm = 1e-25f, P_hi = 1e35f, z_one[1] = {1.0f};
    float b_o = 0.0f, x_o = 0.0f, y_o = 0.0f;
    bm_thermo_vle_params vp = {.batch = 1u, .n_comp = 1u};
    CHECK(bm_cpu_thermo_vle_flash_f32(tc1, pc1, om1, NULL, &T_sm, &P_hi, z_one,
                                      &b_o, &x_o, &y_o, NULL, NULL, NULL, &vp,
                                      NULL) == BM_ERR_RANGE);

    // 3. Radiosity E_ref overflow (huge T = 1e12 -> T^4 = Inf) AND non-CONV h_conv NaN
    float vf2[4] = {0.0f, 1.0f, 1.0f, 0.0f}, a2[2] = {1.0f, 1.0f};
    float e2[2] = {0.8f, 0.8f}, t_huge[2] = {1e12f, 1e12f};
    float j2[2], q2[2], to2[2], g2[2];
    bm_thermo_rad_params rp = {.batch = 1u, .n_surf = 2u,
                               .flags = BM_THERMO_RAD_FLAG_SHARED_VF};
    CHECK(bm_cpu_thermo_radiosity_f32(vf2, a2, e2, NULL, t_huge, NULL, NULL, j2,
                                      q2, to2, g2, &rp, NULL) == BM_ERR_RANGE);

    uint32_t bct_t[2] = {BM_THERMO_RAD_SPEC_T, BM_THERMO_RAD_SPEC_T};
    float t_ok[2] = {800.0f, 400.0f}, hc_nan[2] = {NAN, 10.0f}, ti_ok[2] = {300.0f, 300.0f};
    CHECK(bm_cpu_thermo_radiosity_f32(vf2, a2, e2, bct_t, t_ok, hc_nan, ti_ok,
                                      j2, q2, to2, g2, &rp, NULL) == BM_ERR_NONFINITE);
    // Simultaneous VF RANGE error + non-CONV h_conv NaN -> NONFINITE wins!
    float vf_bad[4] = {-0.1f, 1.0f, 1.0f, 0.0f};
    CHECK(bm_cpu_thermo_radiosity_f32(vf_bad, a2, e2, bct_t, t_ok, hc_nan, ti_ok,
                                      j2, q2, to2, g2, &rp, NULL) == BM_ERR_NONFINITE);
}

// ---------------------------------------------------------------------------
// Hardware Helpers (Shared/Private Buffers, Guard Canaries)
// ---------------------------------------------------------------------------

static id<MTLBuffer> alloc_sh(id<MTLDevice> dev, size_t bytes)
{
    size_t sz = bytes > 64u ? bytes : 64u;
    id<MTLBuffer> b = [dev newBufferWithLength:sz
                                       options:MTLResourceStorageModeShared];
    CHECK(b != nil);
    if (b != nil) memset(b.contents, 0, sz);
    return b;
}

static id<MTLBuffer> alloc_canary_sh(id<MTLDevice> dev, size_t payload,
                                     size_t off)
{
    size_t total = off + payload + 64u;
    id<MTLBuffer> b = [dev newBufferWithLength:total
                                       options:MTLResourceStorageModeShared];
    CHECK(b != nil);
    if (b != nil) memset(b.contents, 0xA5, total);
    return b;
}

static void check_canaries(id<MTLBuffer> b, size_t off, size_t payload)
{
    const uint8_t *p = (const uint8_t *)b.contents;
    for (size_t i = 0u; i < off; i++) {
        if (p[i] != 0xA5) {
            fprintf(stderr, "pre-canary clobbered at byte %zu (0x%02x)\n", i, p[i]);
            g_failures++;
            return;
        }
    }
    for (size_t i = off + payload; i < off + payload + 64u; i++) {
        if (p[i] != 0xA5) {
            fprintf(stderr, "post-canary clobbered at byte %zu (0x%02x)\n", i, p[i]);
            g_failures++;
            return;
        }
    }
}

static inline bm_thermo_buf mk_buf(id<MTLBuffer> b, size_t off)
{
    return (bm_thermo_buf){(__bridge void *)b, off};
}

static inline bm_thermo_buf null_buf(void)
{
    return (bm_thermo_buf){NULL, 0u};
}

static id<MTLBuffer> upload_priv(id<MTLDevice> dev, id<MTLCommandQueue> q,
                                 const void *src, size_t bytes)
{
    size_t sz = bytes > 64u ? bytes : 64u;
    id<MTLBuffer> sh = [dev newBufferWithLength:sz
                                        options:MTLResourceStorageModeShared];
    id<MTLBuffer> pr = [dev newBufferWithLength:sz
                                        options:MTLResourceStorageModePrivate];
    CHECK(sh != nil && pr != nil);
    if (src != NULL && bytes > 0u) memcpy(sh.contents, src, bytes);
    id<MTLCommandBuffer> cb = [q commandBuffer];
    id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
    [bl copyFromBuffer:sh sourceOffset:0u toBuffer:pr destinationOffset:0u size:sz];
    [bl endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    return pr;
}

static void download_priv(id<MTLDevice> dev, id<MTLCommandQueue> q,
                          id<MTLBuffer> pr, void *dst, size_t bytes)
{
    size_t sz = bytes > 64u ? bytes : 64u;
    id<MTLBuffer> sh = [dev newBufferWithLength:sz
                                        options:MTLResourceStorageModeShared];
    id<MTLCommandBuffer> cb = [q commandBuffer];
    id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
    [bl copyFromBuffer:pr sourceOffset:0u toBuffer:sh destinationOffset:0u size:sz];
    [bl endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    memcpy(dst, sh.contents, bytes);
}

// ---------------------------------------------------------------------------
// HW Test 1: CPU == GPU == AUTO == HETERO Parity Across All 6 Pillars
// ---------------------------------------------------------------------------

static void test_hw_parity_all_six(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    bm_gpu_thermo *ctxs[4] = {NULL, NULL, NULL, NULL};
    const bm_thermo_mode modes[4] = {BM_THERMO_CPU, BM_THERMO_GPU,
                                     BM_THERMO_AUTO, BM_THERMO_HETERO};
    char msg[256] = "";
    for (int m = 0; m < 4; m++) {
        bm_status st = bm_gpu_thermo_create((__bridge void *)dev,
                                            (__bridge void *)q, modes[m],
                                            &ctxs[m], msg, sizeof msg);
        if (st != BM_OK) {
            fprintf(stderr, "create mode %d failed: %s\n", m, msg);
            g_failures++;
            return;
        }
    }

    uint64_t rng = 0x172AAAull;

    // 1. VLE Flash (both C=6 specialized c16 and C=20 general c32, PR & SRK)
    const uint32_t v_Cs[2] = {6u, 20u};
    for (int ci = 0; ci < 2; ci++) {
        const uint32_t B = 128u, C = v_Cs[ci];
        id<MTLBuffer> tc_b = alloc_sh(dev, C * 4u), pc_b = alloc_sh(dev, C * 4u);
        id<MTLBuffer> om_b = alloc_sh(dev, C * 4u), kj_b = alloc_sh(dev, C * C * 4u);
        id<MTLBuffer> tp_b = alloc_sh(dev, B * 4u), pr_b = alloc_sh(dev, B * 4u);
        id<MTLBuffer> zf_b = alloc_sh(dev, B * C * 4u);
        id<MTLBuffer> bo_b = alloc_sh(dev, B * 4u), xo_b = alloc_sh(dev, B * C * 4u);
        id<MTLBuffer> yo_b = alloc_sh(dev, B * C * 4u), zl_b = alloc_sh(dev, B * 4u);
        id<MTLBuffer> zv_b = alloc_sh(dev, B * 4u), fe_b = alloc_sh(dev, B * 4u);
        float *tc = tc_b.contents, *pc = pc_b.contents, *om = om_b.contents,
              *kj = kj_b.contents;
        if (C == 6u) {
            fill_vle_fixture6(tc, pc, om, kj);
        } else {
            for (uint32_t i = 0u; i < C; i++) {
                tc[i] = 190.0f + 18.0f * (float)i;
                pc[i] = 4.8e6f - 1.2e5f * (float)i;
                om[i] = 0.02f + 0.015f * (float)i;
            }
            for (uint32_t i = 0u; i < C; i++) {
                for (uint32_t j = 0u; j < C; j++) {
                    kj[i * C + j] = (i == j) ? 0.0f : 0.02f;
                }
            }
        }
        float *tp = tp_b.contents, *pr = pr_b.contents, *zf = zf_b.contents;
        for (uint32_t b = 0u; b < B; b++) {
            tp[b] = 240.0f + 80.0f * rng_u01(&rng);
            pr[b] = 1.5e6f + 2.5e6f * rng_u01(&rng);
            float zs = 0.0f;
            for (uint32_t i = 0u; i < C; i++) {
                zf[b * C + i] = 0.1f + rng_u01(&rng);
                zs += zf[b * C + i];
            }
            for (uint32_t i = 0u; i < C; i++) zf[b * C + i] /= zs;
        }
        bm_thermo_vle_params vp = {
            .batch = B, .n_comp = C,
            .eos = (ci == 0) ? BM_THERMO_EOS_PR : BM_THERMO_EOS_SRK,
            .max_iters = 150u, .tol = 1e-5f};
        float ref_beta[128], ref_x[128 * 20];
        bm_thermo_info inf = {0};
        CHECK(bm_gpu_thermo_vle_flash_f32(
                  ctxs[0], mk_buf(tc_b, 0), mk_buf(pc_b, 0), mk_buf(om_b, 0),
                  mk_buf(kj_b, 0), mk_buf(tp_b, 0), mk_buf(pr_b, 0),
                  mk_buf(zf_b, 0), mk_buf(bo_b, 0), mk_buf(xo_b, 0),
                  mk_buf(yo_b, 0), mk_buf(zl_b, 0), mk_buf(zv_b, 0),
                  mk_buf(fe_b, 0), &vp, &inf) == BM_OK);
        memcpy(ref_beta, bo_b.contents, B * 4u);
        memcpy(ref_x, xo_b.contents, B * C * 4u);
        for (int m = 1; m < 4; m++) {
            memset(bo_b.contents, 0, B * 4u);
            memset(xo_b.contents, 0, B * C * 4u);
            CHECK(bm_gpu_thermo_vle_flash_f32(
                      ctxs[m], mk_buf(tc_b, 0), mk_buf(pc_b, 0), mk_buf(om_b, 0),
                      mk_buf(kj_b, 0), mk_buf(tp_b, 0), mk_buf(pr_b, 0),
                      mk_buf(zf_b, 0), mk_buf(bo_b, 0), mk_buf(xo_b, 0),
                      mk_buf(yo_b, 0), mk_buf(zl_b, 0), mk_buf(zv_b, 0),
                      mk_buf(fe_b, 0), &vp, &inf) == BM_OK);
            const float *got_b = bo_b.contents, *got_x = xo_b.contents;
            for (uint32_t b = 0u; b < B; b++) {
                CHECK_NEAR(got_b[b], ref_beta[b], 2e-3);
                for (uint32_t i = 0u; i < C; i++) {
                    CHECK_NEAR(got_x[b * C + i], ref_x[b * C + i], 2e-3);
                }
            }
        }
    }

    // 2 & 3. Chem Rates & Stiff 0D Reactor (K=9 sg16 AND K=20 sg32!)
    const uint32_t K = 9u, R = 10u, B = 64u;
    id<MTLBuffer> n7_b = alloc_sh(dev, K * 15u * 4u), mw_b = alloc_sh(dev, K * 4u);
    id<MTLBuffer> nf_b = alloc_sh(dev, R * K * 4u), nr_b = alloc_sh(dev, R * K * 4u);
    id<MTLBuffer> ar_b = alloc_sh(dev, R * 3u * 4u), rt_b = alloc_sh(dev, R * 4u);
    id<MTLBuffer> tb_b = alloc_sh(dev, R * K * 4u), al_b = alloc_sh(dev, R * 3u * 4u);
    id<MTLBuffer> tr_b = alloc_sh(dev, R * 4u * 4u);
    fill_h2o2_mech(n7_b.contents, mw_b.contents, NULL, nf_b.contents,
                   nr_b.contents, ar_b.contents, rt_b.contents, tb_b.contents,
                   al_b.contents, tr_b.contents);

    id<MTLBuffer> tp_b = alloc_sh(dev, B * 4u), pr_b = alloc_sh(dev, B * 4u);
    id<MTLBuffer> ym_b = alloc_sh(dev, B * K * 4u), wd_b = alloc_sh(dev, B * K * 4u);
    id<MTLBuffer> cpo_b = alloc_sh(dev, B * K * 4u), ho_b = alloc_sh(dev, B * K * 4u);
    id<MTLBuffer> so_b = alloc_sh(dev, B * K * 4u), go_b = alloc_sh(dev, B * K * 4u);
    id<MTLBuffer> qo_b = alloc_sh(dev, B * R * 4u);
    float *tp = tp_b.contents, *pr = pr_b.contents, *ym = ym_b.contents;
    for (uint32_t b = 0u; b < B; b++) {
        tp[b] = 1150.0f + 10.0f * (float)b;
        pr[b] = 101325.0f * (1.0f + 0.05f * (float)(b % 6u));
        float raw[9] = {0.0285f, 0.226f, 0.005f, 1e-4f, 1e-4f, 1e-5f, 1e-5f, 1e-5f, 0.74027f};
        float s = 0.0f;
        for (uint32_t k = 0u; k < K; k++) { raw[k] *= (0.8f + 0.4f * rng_u01(&rng)); s += raw[k]; }
        for (uint32_t k = 0u; k < K; k++) ym[b * K + k] = raw[k] / s;
    }

    bm_thermo_chem_params cp = {.batch = B, .n_species = K, .n_rxns = R};
    float ref_wd[64 * 9];
    bm_thermo_info inf = {0};
    CHECK(bm_gpu_thermo_chem_rates_f32(
              ctxs[0], mk_buf(n7_b, 0), mk_buf(mw_b, 0), mk_buf(nf_b, 0),
              mk_buf(nr_b, 0), mk_buf(ar_b, 0), mk_buf(rt_b, 0), mk_buf(tb_b, 0),
              mk_buf(al_b, 0), mk_buf(tr_b, 0), mk_buf(tp_b, 0), mk_buf(pr_b, 0),
              mk_buf(ym_b, 0), mk_buf(wd_b, 0), mk_buf(cpo_b, 0), mk_buf(ho_b, 0),
              mk_buf(so_b, 0), mk_buf(go_b, 0), mk_buf(qo_b, 0), &cp, &inf) == BM_OK);
    memcpy(ref_wd, wd_b.contents, B * K * 4u);
    for (int m = 1; m < 4; m++) {
        memset(wd_b.contents, 0, B * K * 4u);
        CHECK(bm_gpu_thermo_chem_rates_f32(
                  ctxs[m], mk_buf(n7_b, 0), mk_buf(mw_b, 0), mk_buf(nf_b, 0),
                  mk_buf(nr_b, 0), mk_buf(ar_b, 0), mk_buf(rt_b, 0), mk_buf(tb_b, 0),
                  mk_buf(al_b, 0), mk_buf(tr_b, 0), mk_buf(tp_b, 0), mk_buf(pr_b, 0),
                  mk_buf(ym_b, 0), mk_buf(wd_b, 0), mk_buf(cpo_b, 0), mk_buf(ho_b, 0),
                  mk_buf(so_b, 0), mk_buf(go_b, 0), mk_buf(qo_b, 0), &cp, &inf) == BM_OK);
        const float *gw = wd_b.contents;
        for (uint32_t i = 0u; i < B * K; i++) {
            CHECK_NEAR(gw[i], ref_wd[i], 5e-4 * (fabs(ref_wd[i]) + 1e-3));
        }
    }

    // Reactor parity (CONST_P and CONST_V)
    id<MTLBuffer> rto_b = alloc_sh(dev, B * 4u), rpo_b = alloc_sh(dev, B * 4u);
    id<MTLBuffer> ryo_b = alloc_sh(dev, B * K * 4u), rhe_b = alloc_sh(dev, B * 4u);
    for (int rmode = 0; rmode < 2; rmode++) {
        bm_thermo_reactor_params rpar = {
            .batch = B, .n_species = K, .n_rxns = R, .n_sub = 16u,
            .mode = (bm_thermo_reactor_mode)rmode, .dt = 1e-5f};
        float ref_T[64], ref_Y[64 * 9];
        CHECK(bm_gpu_thermo_reactor_f32(
                  ctxs[0], mk_buf(n7_b, 0), mk_buf(mw_b, 0), mk_buf(nf_b, 0),
                  mk_buf(nr_b, 0), mk_buf(ar_b, 0), mk_buf(rt_b, 0), mk_buf(tb_b, 0),
                  mk_buf(al_b, 0), mk_buf(tr_b, 0), mk_buf(tp_b, 0), mk_buf(pr_b, 0),
                  mk_buf(ym_b, 0), mk_buf(rto_b, 0), mk_buf(rpo_b, 0),
                  mk_buf(ryo_b, 0), mk_buf(rhe_b, 0), &rpar, &inf) == BM_OK);
        memcpy(ref_T, rto_b.contents, B * 4u);
        memcpy(ref_Y, ryo_b.contents, B * K * 4u);
        for (int m = 1; m < 4; m++) {
            memset(rto_b.contents, 0, B * 4u);
            memset(ryo_b.contents, 0, B * K * 4u);
            CHECK(bm_gpu_thermo_reactor_f32(
                      ctxs[m], mk_buf(n7_b, 0), mk_buf(mw_b, 0), mk_buf(nf_b, 0),
                      mk_buf(nr_b, 0), mk_buf(ar_b, 0), mk_buf(rt_b, 0), mk_buf(tb_b, 0),
                      mk_buf(al_b, 0), mk_buf(tr_b, 0), mk_buf(tp_b, 0), mk_buf(pr_b, 0),
                      mk_buf(ym_b, 0), mk_buf(rto_b, 0), mk_buf(rpo_b, 0),
                      mk_buf(ryo_b, 0), mk_buf(rhe_b, 0), &rpar, &inf) == BM_OK);
            const float *gT = rto_b.contents, *gY = ryo_b.contents, *gH = rhe_b.contents;
            for (uint32_t b = 0u; b < B; b++) {
                CHECK_NEAR(gT[b], ref_T[b], 2e-3 * (fabs(ref_T[b]) + 1.0));
                CHECK(gH[b] < 2e-4f);
                for (uint32_t k = 0u; k < K; k++) {
                    CHECK_NEAR(gY[b * K + k], ref_Y[b * K + k], 5e-4);
                }
            }
        }
    }

    // Also test Reactor K=20 (exercises th_reactor_sg32 kernel!)
    {
        const uint32_t K2 = 20u, R2 = 10u, B2 = 32u;
        id<MTLBuffer> n7_2 = alloc_sh(dev, K2 * 15u * 4u), mw_2 = alloc_sh(dev, K2 * 4u);
        id<MTLBuffer> nf_2 = alloc_sh(dev, R2 * K2 * 4u), nr_2 = alloc_sh(dev, R2 * K2 * 4u);
        id<MTLBuffer> ti_2 = alloc_sh(dev, B2 * 4u), pi_2 = alloc_sh(dev, B2 * 4u);
        id<MTLBuffer> yi_2 = alloc_sh(dev, B2 * K2 * 4u), to_2 = alloc_sh(dev, B2 * 4u);
        id<MTLBuffer> yo_2 = alloc_sh(dev, B2 * K2 * 4u);
        float *n7s = n7_b.contents, *mws = mw_b.contents;
        float *n7d = n7_2.contents, *mwd = mw_2.contents;
        for (uint32_t k = 0u; k < K2; k++) {
            uint32_t src = k < 9u ? k : 8u;
            memcpy(n7d + k * 15u, n7s + src * 15u, 15u * 4u);
            mwd[k] = mws[src];
        }
        float *nfs = nf_b.contents, *nrs = nr_b.contents;
        float *nfd = nf_2.contents, *nrd = nr_2.contents;
        for (uint32_t r = 0u; r < R2; r++) {
            for (uint32_t k = 0u; k < 9u; k++) {
                nfd[r * K2 + k] = nfs[r * 9u + k];
                nrd[r * K2 + k] = nrs[r * 9u + k];
            }
        }
        float *ti2 = ti_2.contents, *pi2 = pi_2.contents, *yi2 = yi_2.contents;
        for (uint32_t b = 0u; b < B2; b++) {
            ti2[b] = 1200.0f + 5.0f * (float)b;
            pi2[b] = 101325.0f;
            for (uint32_t k = 0u; k < 9u; k++) yi2[b * K2 + k] = ym[b * 9u + k] * 0.9f;
            for (uint32_t k = 9u; k < K2; k++) yi2[b * K2 + k] = 0.1f / 11.0f;
        }
        bm_thermo_reactor_params r2 = {.batch = B2, .n_species = K2, .n_rxns = R2,
                                       .n_sub = 8u, .dt = 5e-6f};
        float ref2[32];
        CHECK(bm_gpu_thermo_reactor_f32(
                  ctxs[0], mk_buf(n7_2, 0), mk_buf(mw_2, 0), mk_buf(nf_2, 0),
                  mk_buf(nr_2, 0), mk_buf(ar_b, 0), mk_buf(rt_b, 0), null_buf(),
                  mk_buf(al_b, 0), mk_buf(tr_b, 0), mk_buf(ti_2, 0), mk_buf(pi_2, 0),
                  mk_buf(yi_2, 0), mk_buf(to_2, 0), null_buf(), mk_buf(yo_2, 0),
                  null_buf(), &r2, NULL) == BM_OK);
        memcpy(ref2, to_2.contents, B2 * 4u);
        CHECK(bm_gpu_thermo_reactor_f32(
                  ctxs[1], mk_buf(n7_2, 0), mk_buf(mw_2, 0), mk_buf(nf_2, 0),
                  mk_buf(nr_2, 0), mk_buf(ar_b, 0), mk_buf(rt_b, 0), null_buf(),
                  mk_buf(al_b, 0), mk_buf(tr_b, 0), mk_buf(ti_2, 0), mk_buf(pi_2, 0),
                  mk_buf(yi_2, 0), mk_buf(to_2, 0), null_buf(), mk_buf(yo_2, 0),
                  null_buf(), &r2, NULL) == BM_OK);
        const float *g2 = to_2.contents;
        for (uint32_t b = 0u; b < B2; b++) CHECK_NEAR(g2[b], ref2[b], 2e-3 * ref2[b]);
    }

    // 4. Transport parity (K=6 k16 AND K=20 k32, Mathur & Wassiljewa)
    const uint32_t t_Ks[2] = {6u, 20u};
    for (int ki = 0; ki < 2; ki++) {
        const uint32_t Kt = t_Ks[ki], Bt = 128u;
        id<MTLBuffer> mw_t = alloc_sh(dev, Kt * 4u), sg_t = alloc_sh(dev, Kt * 4u);
        id<MTLBuffer> ep_t = alloc_sh(dev, Kt * 4u), cp_t = alloc_sh(dev, Kt * 4u);
        id<MTLBuffer> tp_t = alloc_sh(dev, Bt * 4u), pr_t = alloc_sh(dev, Bt * 4u);
        id<MTLBuffer> xm_t = alloc_sh(dev, Bt * Kt * 4u), gx_t = alloc_sh(dev, Bt * Kt * 4u);
        id<MTLBuffer> mu_t = alloc_sh(dev, Bt * 4u), lm_t = alloc_sh(dev, Bt * 4u);
        id<MTLBuffer> dk_t = alloc_sh(dev, Bt * Kt * 4u), dj_t = alloc_sh(dev, Bt * Kt * Kt * 4u);
        id<MTLBuffer> fx_t = alloc_sh(dev, Bt * Kt * 4u);
        float *mwp = mw_t.contents, *sgp = sg_t.contents, *epp = ep_t.contents, *cpp = cp_t.contents;
        for (uint32_t k = 0u; k < Kt; k++) {
            mwp[k] = 0.004f + 0.003f * (float)k;
            sgp[k] = 2.8f + 0.1f * (float)k;
            epp[k] = 60.0f + 20.0f * (float)k;
            cpp[k] = 3.5f + 0.05f * (float)k;
        }
        float *tpp = tp_t.contents, *prp = pr_t.contents, *xmp = xm_t.contents, *gxp = gx_t.contents;
        for (uint32_t b = 0u; b < Bt; b++) {
            tpp[b] = 350.0f + 1200.0f * rng_u01(&rng);
            prp[b] = 8e4f + 3e5f * rng_u01(&rng);
            float xs = 0.0f;
            for (uint32_t k = 0u; k < Kt; k++) {
                xmp[b * Kt + k] = 0.05f + rng_u01(&rng);
                gxp[b * Kt + k] = -0.3f + 0.6f * rng_u01(&rng);
                xs += xmp[b * Kt + k];
            }
            for (uint32_t k = 0u; k < Kt; k++) xmp[b * Kt + k] /= xs;
        }
        bm_thermo_transport_params tpar = {
            .batch = Bt, .n_species = Kt,
            .cond_rule = (ki == 0) ? BM_THERMO_COND_MATHUR : BM_THERMO_COND_WASSILJEWA};
        float ref_mu[128], ref_lm[128], ref_fx[128 * 20];
        CHECK(bm_gpu_thermo_transport_f32(
                  ctxs[0], mk_buf(mw_t, 0), mk_buf(sg_t, 0), mk_buf(ep_t, 0),
                  mk_buf(cp_t, 0), mk_buf(tp_t, 0), mk_buf(pr_t, 0),
                  mk_buf(xm_t, 0), mk_buf(gx_t, 0), mk_buf(mu_t, 0),
                  mk_buf(lm_t, 0), mk_buf(dk_t, 0), mk_buf(dj_t, 0),
                  mk_buf(fx_t, 0), &tpar, &inf) == BM_OK);
        memcpy(ref_mu, mu_t.contents, Bt * 4u);
        memcpy(ref_lm, lm_t.contents, Bt * 4u);
        memcpy(ref_fx, fx_t.contents, Bt * Kt * 4u);
        for (int m = 1; m < 4; m++) {
            memset(mu_t.contents, 0, Bt * 4u);
            memset(lm_t.contents, 0, Bt * 4u);
            CHECK(bm_gpu_thermo_transport_f32(
                      ctxs[m], mk_buf(mw_t, 0), mk_buf(sg_t, 0), mk_buf(ep_t, 0),
                      mk_buf(cp_t, 0), mk_buf(tp_t, 0), mk_buf(pr_t, 0),
                      mk_buf(xm_t, 0), mk_buf(gx_t, 0), mk_buf(mu_t, 0),
                      mk_buf(lm_t, 0), mk_buf(dk_t, 0), mk_buf(dj_t, 0),
                      mk_buf(fx_t, 0), &tpar, &inf) == BM_OK);
            const float *gm = mu_t.contents, *gl = lm_t.contents, *gf = fx_t.contents;
            for (uint32_t b = 0u; b < Bt; b++) {
                CHECK_NEAR(gm[b], ref_mu[b], 5e-5 * ref_mu[b]);
                CHECK_NEAR(gl[b], ref_lm[b], 5e-5 * ref_lm[b]);
                for (uint32_t k = 0u; k < Kt; k++) {
                    CHECK_NEAR(gf[b * Kt + k], ref_fx[b * Kt + k],
                               5e-4 * (fabs(ref_fx[b * Kt + k]) + 1e-6));
                }
            }
        }
    }

    // 5. Gibbs Equilibrium parity (TP and HP)
    {
        const uint32_t Bg = 64u, Kg = 9u, Eg = 3u;
        id<MTLBuffer> em_b = alloc_sh(dev, Eg * Kg * 4u);
        fill_h2o2_mech(n7_b.contents, mw_b.contents, em_b.contents,
                       NULL, NULL, NULL, NULL, NULL, NULL, NULL);
        id<MTLBuffer> tg_b = alloc_sh(dev, Bg * 4u), pg_b = alloc_sh(dev, Bg * 4u);
        id<MTLBuffer> be_b = alloc_sh(dev, Bg * Eg * 4u), ht_b = alloc_sh(dev, Bg * 4u);
        id<MTLBuffer> no_b = alloc_sh(dev, Bg * Kg * 4u), to_b = alloc_sh(dev, Bg * 4u);
        id<MTLBuffer> go_b = alloc_sh(dev, Bg * 4u), po_b = alloc_sh(dev, Bg * Eg * 4u);
        id<MTLBuffer> io_b = alloc_sh(dev, Bg * 4u);
        float *tgp = tg_b.contents, *pgp = pg_b.contents, *bep = be_b.contents, *htp = ht_b.contents;
        for (uint32_t b = 0u; b < Bg; b++) {
            tgp[b] = 1900.0f + 15.0f * (float)b;
            pgp[b] = 101325.0f * (1.0f + 0.25f * (float)(b % 4u));
            bep[b * Eg + 0u] = 3.5f + 0.02f * (float)b;
            bep[b * Eg + 1u] = 2.0f;
            bep[b * Eg + 2u] = 7.52f;
            htp[b] = 150.0f + 10.0f * (float)(b % 5u);
        }
        for (int gmode = 0; gmode < 2; gmode++) {
            bm_thermo_gibbs_params gp = {
                .batch = Bg, .n_species = Kg, .n_elems = Eg,
                .mode = (bm_thermo_gibbs_mode)gmode, .max_iters = 100u, .tol = 1e-5f};
            float ref_n[64 * 9], ref_t[64];
            CHECK(bm_gpu_thermo_gibbs_eq_f32(
                      ctxs[0], mk_buf(n7_b, 0), mk_buf(em_b, 0), mk_buf(tg_b, 0),
                      mk_buf(pg_b, 0), mk_buf(be_b, 0),
                      gmode == 1 ? mk_buf(ht_b, 0) : null_buf(), mk_buf(no_b, 0),
                      mk_buf(to_b, 0), mk_buf(go_b, 0), mk_buf(po_b, 0),
                      mk_buf(io_b, 0), &gp, &inf) == BM_OK);
            memcpy(ref_n, no_b.contents, Bg * Kg * 4u);
            memcpy(ref_t, to_b.contents, Bg * 4u);
            for (int m = 1; m < 4; m++) {
                memset(no_b.contents, 0, Bg * Kg * 4u);
                CHECK(bm_gpu_thermo_gibbs_eq_f32(
                          ctxs[m], mk_buf(n7_b, 0), mk_buf(em_b, 0), mk_buf(tg_b, 0),
                          mk_buf(pg_b, 0), mk_buf(be_b, 0),
                          gmode == 1 ? mk_buf(ht_b, 0) : null_buf(), mk_buf(no_b, 0),
                          mk_buf(to_b, 0), mk_buf(go_b, 0), mk_buf(po_b, 0),
                          mk_buf(io_b, 0), &gp, &inf) == BM_OK);
                const float *gn = no_b.contents, *gt = to_b.contents;
                for (uint32_t b = 0u; b < Bg; b++) {
                    CHECK_NEAR(gt[b], ref_t[b], 5e-3 * ref_t[b]);
                    for (uint32_t k = 0u; k < Kg; k++) {
                        CHECK_NEAR(gn[b * Kg + k], ref_n[b * Kg + k],
                                   5e-4 * (ref_n[b * Kg + k] + 1.0));
                    }
                }
            }
        }
    }

    // 6. Radiosity parity (N=32 SRAM AND N=80 blocked simdgroup_float8x8 LU!)
    const uint32_t r_Ns[2] = {32u, 80u};
    for (int ni = 0; ni < 2; ni++) {
        const uint32_t Nr = r_Ns[ni], Br = 16u;
        id<MTLBuffer> vf_b = alloc_sh(dev, Nr * Nr * 4u);
        id<MTLBuffer> ar_r = alloc_sh(dev, Br * Nr * 4u), ep_r = alloc_sh(dev, Br * Nr * 4u);
        id<MTLBuffer> bt_r = alloc_sh(dev, Br * Nr * 4u), bv_r = alloc_sh(dev, Br * Nr * 4u);
        id<MTLBuffer> hc_r = alloc_sh(dev, Br * Nr * 4u), ti_r = alloc_sh(dev, Br * Nr * 4u);
        id<MTLBuffer> jo_r = alloc_sh(dev, Br * Nr * 4u), qo_r = alloc_sh(dev, Br * Nr * 4u);
        id<MTLBuffer> to_r = alloc_sh(dev, Br * Nr * 4u), go_r = alloc_sh(dev, Br * Nr * 4u);
        float *arp = ar_r.contents, *epp = ep_r.contents, *bvp = bv_r.contents;
        float *hcp = hc_r.contents, *tip = ti_r.contents;
        uint32_t *btp = bt_r.contents;
        for (uint32_t i = 0u; i < Nr; i++) arp[i] = 0.5f + 2.0f * rng_u01(&rng);
        fill_closed_vf(Nr, arp, vf_b.contents, &rng);
        for (uint32_t b = 0u; b < Br; b++) {
            for (uint32_t i = 0u; i < Nr; i++) {
                arp[b * Nr + i] = arp[i];
                epp[b * Nr + i] = 0.3f + 0.65f * rng_u01(&rng);
                hcp[b * Nr + i] = 15.0f + 25.0f * rng_u01(&rng);
                tip[b * Nr + i] = 350.0f + 80.0f * rng_u01(&rng);
                uint32_t bt = (b < 8u) ? (i % 2u) : (i % 3u);
                btp[b * Nr + i] = bt;
                if (bt == 0u) bvp[b * Nr + i] = 450.0f + 500.0f * rng_u01(&rng);
                else if (bt == 1u) bvp[b * Nr + i] = 0.0f;
                else bvp[b * Nr + i] = 1500.0f * rng_u01(&rng);
            }
        }
        bm_thermo_rad_params rpar = {.batch = Br, .n_surf = Nr, .max_iters = 40u,
                                     .tol = 1e-5f,
                                     .flags = BM_THERMO_RAD_FLAG_SHARED_VF};
        float *ref_j = (float *)malloc(Br * Nr * 4u);
        float *ref_q = (float *)malloc(Br * Nr * 4u);
        float *ref_t = (float *)malloc(Br * Nr * 4u);
        CHECK(bm_gpu_thermo_radiosity_f32(
                  ctxs[0], mk_buf(vf_b, 0), mk_buf(ar_r, 0), mk_buf(ep_r, 0),
                  mk_buf(bt_r, 0), mk_buf(bv_r, 0), mk_buf(hc_r, 0), mk_buf(ti_r, 0),
                  mk_buf(jo_r, 0), mk_buf(qo_r, 0), mk_buf(to_r, 0), mk_buf(go_r, 0),
                  &rpar, &inf) == BM_OK);
        memcpy(ref_j, jo_r.contents, Br * Nr * 4u);
        memcpy(ref_q, qo_r.contents, Br * Nr * 4u);
        memcpy(ref_t, to_r.contents, Br * Nr * 4u);
        for (int m = 1; m < 4; m++) {
            memset(qo_r.contents, 0, Br * Nr * 4u);
            memset(to_r.contents, 0, Br * Nr * 4u);
            CHECK(bm_gpu_thermo_radiosity_f32(
                      ctxs[m], mk_buf(vf_b, 0), mk_buf(ar_r, 0), mk_buf(ep_r, 0),
                      mk_buf(bt_r, 0), mk_buf(bv_r, 0), mk_buf(hc_r, 0), mk_buf(ti_r, 0),
                      mk_buf(jo_r, 0), mk_buf(qo_r, 0), mk_buf(to_r, 0), mk_buf(go_r, 0),
                      &rpar, &inf) == BM_OK);
            const float *gq = qo_r.contents, *gt = to_r.contents;
            for (uint32_t i = 0u; i < Br * Nr; i++) {
                CHECK_NEAR(gq[i], ref_q[i],
                           5e-4 * (fabs(ref_q[i]) + 1e-2 * fabs(ref_j[i]) + 1.0));
                CHECK_NEAR(gt[i], ref_t[i], 5e-4 * (fabs(ref_t[i]) + 1.0));
            }
        }
        free(ref_j);
        free(ref_q);
        free(ref_t);
    }

    for (int m = 0; m < 4; m++) bm_gpu_thermo_free(ctxs[m]);
}

// ---------------------------------------------------------------------------
// HW Test 2: Strict Private-Buffer Matrix + NONFINITE > RANGE on Private
// ---------------------------------------------------------------------------

static void test_hw_private_matrix(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    bm_gpu_thermo *c_cpu = NULL, *c_gpu = NULL, *c_auto = NULL, *c_het = NULL;
    CHECK(bm_gpu_thermo_create((__bridge void *)dev, (__bridge void *)q, BM_THERMO_CPU, &c_cpu, NULL, 0) == BM_OK);
    CHECK(bm_gpu_thermo_create((__bridge void *)dev, (__bridge void *)q, BM_THERMO_GPU, &c_gpu, NULL, 0) == BM_OK);
    CHECK(bm_gpu_thermo_create((__bridge void *)dev, (__bridge void *)q, BM_THERMO_AUTO, &c_auto, NULL, 0) == BM_OK);
    CHECK(bm_gpu_thermo_create((__bridge void *)dev, (__bridge void *)q, BM_THERMO_HETERO, &c_het, NULL, 0) == BM_OK);

    // 1-item VLE flash on private buffers (tests AUTO routes even 1-item private to GPU!)
    float tc[6], pc[6], om[6], kij[36];
    fill_vle_fixture6(tc, pc, om, kij);
    float T = 260.0f, P = 2.0e6f, z[6] = {0.5f, 0.15f, 0.12f, 0.1f, 0.08f, 0.05f};
    float ref_b = 0.0f, ref_x[6], ref_y[6];
    bm_thermo_vle_params vp = {.batch = 1u, .n_comp = 6u, .eos = BM_THERMO_EOS_PR};
    CHECK(bm_cpu_thermo_vle_flash_f32(tc, pc, om, kij, &T, &P, z, &ref_b, ref_x,
                                      ref_y, NULL, NULL, NULL, &vp, NULL) == BM_OK);

    id<MTLBuffer> tc_p = upload_priv(dev, q, tc, sizeof tc);
    id<MTLBuffer> pc_p = upload_priv(dev, q, pc, sizeof pc);
    id<MTLBuffer> om_p = upload_priv(dev, q, om, sizeof om);
    id<MTLBuffer> kj_p = upload_priv(dev, q, kij, sizeof kij);
    id<MTLBuffer> tp_p = upload_priv(dev, q, &T, 4u);
    id<MTLBuffer> pr_p = upload_priv(dev, q, &P, 4u);
    id<MTLBuffer> zf_p = upload_priv(dev, q, z, sizeof z);
    id<MTLBuffer> bo_p = upload_priv(dev, q, NULL, 4u);
    id<MTLBuffer> xo_p = upload_priv(dev, q, NULL, sizeof z);
    id<MTLBuffer> yo_p = upload_priv(dev, q, NULL, sizeof z);

    // CPU & HETERO MUST reject private buffers with BM_ERR_ARG
    CHECK(bm_gpu_thermo_vle_flash_f32(
              c_cpu, mk_buf(tc_p, 0), mk_buf(pc_p, 0), mk_buf(om_p, 0),
              mk_buf(kj_p, 0), mk_buf(tp_p, 0), mk_buf(pr_p, 0), mk_buf(zf_p, 0),
              mk_buf(bo_p, 0), mk_buf(xo_p, 0), mk_buf(yo_p, 0), null_buf(),
              null_buf(), null_buf(), &vp, NULL) == BM_ERR_ARG);
    CHECK(bm_gpu_thermo_vle_flash_f32(
              c_het, mk_buf(tc_p, 0), mk_buf(pc_p, 0), mk_buf(om_p, 0),
              mk_buf(kj_p, 0), mk_buf(tp_p, 0), mk_buf(pr_p, 0), mk_buf(zf_p, 0),
              mk_buf(bo_p, 0), mk_buf(xo_p, 0), mk_buf(yo_p, 0), null_buf(),
              null_buf(), null_buf(), &vp, NULL) == BM_ERR_ARG);

    // GPU & AUTO MUST accept private buffers and match CPU reference!
    bm_thermo_info inf = {0};
    CHECK(bm_gpu_thermo_vle_flash_f32(
              c_gpu, mk_buf(tc_p, 0), mk_buf(pc_p, 0), mk_buf(om_p, 0),
              mk_buf(kj_p, 0), mk_buf(tp_p, 0), mk_buf(pr_p, 0), mk_buf(zf_p, 0),
              mk_buf(bo_p, 0), mk_buf(xo_p, 0), mk_buf(yo_p, 0), null_buf(),
              null_buf(), null_buf(), &vp, &inf) == BM_OK);
    float got_b = 0.0f;
    download_priv(dev, q, bo_p, &got_b, 4u);
    CHECK_NEAR(got_b, ref_b, 1e-3);

    CHECK(bm_gpu_thermo_vle_flash_f32(
              c_auto, mk_buf(tc_p, 0), mk_buf(pc_p, 0), mk_buf(om_p, 0),
              mk_buf(kj_p, 0), mk_buf(tp_p, 0), mk_buf(pr_p, 0), mk_buf(zf_p, 0),
              mk_buf(bo_p, 0), mk_buf(xo_p, 0), mk_buf(yo_p, 0), null_buf(),
              null_buf(), null_buf(), &vp, &inf) == BM_OK);
    CHECK(inf.gpu_items == 1u && inf.cpu_items == 0u);
    download_priv(dev, q, bo_p, &got_b, 4u);
    CHECK_NEAR(got_b, ref_b, 1e-3);

    // NONFINITE > RANGE priority on private buffers (tc=-1 RANGE + T=NAN NONFINITE)
    tc[0] = -5.0f;
    float T_nan = NAN;
    id<MTLBuffer> tc_bad = upload_priv(dev, q, tc, sizeof tc);
    id<MTLBuffer> tp_nan = upload_priv(dev, q, &T_nan, 4u);
    CHECK(bm_gpu_thermo_vle_flash_f32(
              c_gpu, mk_buf(tc_bad, 0), mk_buf(pc_p, 0), mk_buf(om_p, 0),
              mk_buf(kj_p, 0), mk_buf(tp_p, 0), mk_buf(pr_p, 0), mk_buf(zf_p, 0),
              mk_buf(bo_p, 0), mk_buf(xo_p, 0), mk_buf(yo_p, 0), null_buf(),
              null_buf(), null_buf(), &vp, NULL) == BM_ERR_RANGE);
    CHECK(bm_gpu_thermo_vle_flash_f32(
              c_gpu, mk_buf(tc_bad, 0), mk_buf(pc_p, 0), mk_buf(om_p, 0),
              mk_buf(kj_p, 0), mk_buf(tp_nan, 0), mk_buf(pr_p, 0), mk_buf(zf_p, 0),
              mk_buf(bo_p, 0), mk_buf(xo_p, 0), mk_buf(yo_p, 0), null_buf(),
              null_buf(), null_buf(), &vp, NULL) == BM_ERR_NONFINITE);

    // Undersized optional buffer under BM_THERMO_CPU MUST fail check_range BEFORE CPU dispatch!
    id<MTLBuffer> tiny = alloc_sh(dev, 4u); // ok for B=1 beta, too small for B=4
    id<MTLBuffer> ok64 = alloc_sh(dev, 256u);
    bm_thermo_vle_params vp4 = {.batch = 4u, .n_comp = 6u};
    CHECK(bm_gpu_thermo_vle_flash_f32(
              c_cpu, mk_buf(ok64, 0), mk_buf(ok64, 0), mk_buf(ok64, 0), null_buf(),
              mk_buf(ok64, 0), mk_buf(ok64, 0), mk_buf(ok64, 0),
              mk_buf(ok64, 0), mk_buf(ok64, 0), mk_buf(ok64, 0),
              mk_buf(tiny, 0), null_buf(), null_buf(), &vp4, NULL) == BM_ERR_ARG);
    // Misaligned offset (off=2) rejected
    CHECK(bm_gpu_thermo_vle_flash_f32(
              c_cpu, mk_buf(ok64, 2), mk_buf(ok64, 0), mk_buf(ok64, 0), null_buf(),
              mk_buf(ok64, 0), mk_buf(ok64, 0), mk_buf(ok64, 0),
              mk_buf(ok64, 0), mk_buf(ok64, 0), mk_buf(ok64, 0),
              null_buf(), null_buf(), null_buf(), &vp4, NULL) == BM_ERR_ARG);

    // Private-buffer matrix checks across pillars 2..6 (CPU & HETERO reject; GPU & AUTO accept!)
    {
        float nasa7[9 * 15], mw[9], em[3 * 9], nf[10 * 9], nr[10 * 9], arrh[10 * 3];
        uint32_t rt[10];
        float tb[10 * 9], alow[10 * 3], troe[10 * 4];
        fill_h2o2_mech(nasa7, mw, em, nf, nr, arrh, rt, tb, alow, troe);
        float T1 = 1300.0f, P1 = 101325.0f;
        float y1[9] = {0.0285f, 0.226f, 0.005f, 1e-4f, 1e-4f, 1e-5f, 1e-5f, 1e-5f, 0.74027f};
        id<MTLBuffer> p_n7 = upload_priv(dev, q, nasa7, sizeof nasa7);
        id<MTLBuffer> p_mw = upload_priv(dev, q, mw, sizeof mw);
        id<MTLBuffer> p_em = upload_priv(dev, q, em, sizeof em);
        id<MTLBuffer> p_nf = upload_priv(dev, q, nf, sizeof nf);
        id<MTLBuffer> p_nr = upload_priv(dev, q, nr, sizeof nr);
        id<MTLBuffer> p_ar = upload_priv(dev, q, arrh, sizeof arrh);
        id<MTLBuffer> p_t1 = upload_priv(dev, q, &T1, 4u);
        id<MTLBuffer> p_p1 = upload_priv(dev, q, &P1, 4u);
        id<MTLBuffer> p_y1 = upload_priv(dev, q, y1, sizeof y1);
        id<MTLBuffer> p_o9 = upload_priv(dev, q, NULL, sizeof y1);
        id<MTLBuffer> p_o1 = upload_priv(dev, q, NULL, 4u);

        // Pillar 2: chem_rates
        bm_thermo_chem_params cp1 = {.batch = 1u, .n_species = 9u, .n_rxns = 10u};
        CHECK(bm_gpu_thermo_chem_rates_f32(
                  c_cpu, mk_buf(p_n7, 0), mk_buf(p_mw, 0), mk_buf(p_nf, 0),
                  mk_buf(p_nr, 0), mk_buf(p_ar, 0), null_buf(), null_buf(),
                  null_buf(), null_buf(), mk_buf(p_t1, 0), mk_buf(p_p1, 0),
                  mk_buf(p_y1, 0), mk_buf(p_o9, 0), null_buf(), null_buf(),
                  null_buf(), null_buf(), null_buf(), &cp1, NULL) == BM_ERR_ARG);
        CHECK(bm_gpu_thermo_chem_rates_f32(
                  c_het, mk_buf(p_n7, 0), mk_buf(p_mw, 0), mk_buf(p_nf, 0),
                  mk_buf(p_nr, 0), mk_buf(p_ar, 0), null_buf(), null_buf(),
                  null_buf(), null_buf(), mk_buf(p_t1, 0), mk_buf(p_p1, 0),
                  mk_buf(p_y1, 0), mk_buf(p_o9, 0), null_buf(), null_buf(),
                  null_buf(), null_buf(), null_buf(), &cp1, NULL) == BM_ERR_ARG);
        CHECK(bm_gpu_thermo_chem_rates_f32(
                  c_gpu, mk_buf(p_n7, 0), mk_buf(p_mw, 0), mk_buf(p_nf, 0),
                  mk_buf(p_nr, 0), mk_buf(p_ar, 0), null_buf(), null_buf(),
                  null_buf(), null_buf(), mk_buf(p_t1, 0), mk_buf(p_p1, 0),
                  mk_buf(p_y1, 0), mk_buf(p_o9, 0), null_buf(), null_buf(),
                  null_buf(), null_buf(), null_buf(), &cp1, NULL) == BM_OK);
        CHECK(bm_gpu_thermo_chem_rates_f32(
                  c_auto, mk_buf(p_n7, 0), mk_buf(p_mw, 0), mk_buf(p_nf, 0),
                  mk_buf(p_nr, 0), mk_buf(p_ar, 0), null_buf(), null_buf(),
                  null_buf(), null_buf(), mk_buf(p_t1, 0), mk_buf(p_p1, 0),
                  mk_buf(p_y1, 0), mk_buf(p_o9, 0), null_buf(), null_buf(),
                  null_buf(), null_buf(), null_buf(), &cp1, &inf) == BM_OK);
        CHECK(inf.gpu_items == 1u && inf.cpu_items == 0u);

        // Pillar 3: reactor
        bm_thermo_reactor_params rp1 = {.batch = 1u, .n_species = 9u, .n_rxns = 10u,
                                        .n_sub = 4u, .dt = 1e-6f};
        CHECK(bm_gpu_thermo_reactor_f32(
                  c_cpu, mk_buf(p_n7, 0), mk_buf(p_mw, 0), mk_buf(p_nf, 0),
                  mk_buf(p_nr, 0), mk_buf(p_ar, 0), null_buf(), null_buf(),
                  null_buf(), null_buf(), mk_buf(p_t1, 0), mk_buf(p_p1, 0),
                  mk_buf(p_y1, 0), mk_buf(p_o1, 0), null_buf(), mk_buf(p_o9, 0),
                  null_buf(), &rp1, NULL) == BM_ERR_ARG);
        CHECK(bm_gpu_thermo_reactor_f32(
                  c_het, mk_buf(p_n7, 0), mk_buf(p_mw, 0), mk_buf(p_nf, 0),
                  mk_buf(p_nr, 0), mk_buf(p_ar, 0), null_buf(), null_buf(),
                  null_buf(), null_buf(), mk_buf(p_t1, 0), mk_buf(p_p1, 0),
                  mk_buf(p_y1, 0), mk_buf(p_o1, 0), null_buf(), mk_buf(p_o9, 0),
                  null_buf(), &rp1, NULL) == BM_ERR_ARG);
        CHECK(bm_gpu_thermo_reactor_f32(
                  c_gpu, mk_buf(p_n7, 0), mk_buf(p_mw, 0), mk_buf(p_nf, 0),
                  mk_buf(p_nr, 0), mk_buf(p_ar, 0), null_buf(), null_buf(),
                  null_buf(), null_buf(), mk_buf(p_t1, 0), mk_buf(p_p1, 0),
                  mk_buf(p_y1, 0), mk_buf(p_o1, 0), null_buf(), mk_buf(p_o9, 0),
                  null_buf(), &rp1, NULL) == BM_OK);
        CHECK(bm_gpu_thermo_reactor_f32(
                  c_auto, mk_buf(p_n7, 0), mk_buf(p_mw, 0), mk_buf(p_nf, 0),
                  mk_buf(p_nr, 0), mk_buf(p_ar, 0), null_buf(), null_buf(),
                  null_buf(), null_buf(), mk_buf(p_t1, 0), mk_buf(p_p1, 0),
                  mk_buf(p_y1, 0), mk_buf(p_o1, 0), null_buf(), mk_buf(p_o9, 0),
                  null_buf(), &rp1, &inf) == BM_OK);
        CHECK(inf.gpu_items == 1u && inf.cpu_items == 0u);

        // Pillar 4: transport
        float sig2[2] = {3.0f, 3.5f}, eps2[2] = {90.0f, 120.0f};
        float x2[2] = {0.5f, 0.5f};
        id<MTLBuffer> p_sg = upload_priv(dev, q, sig2, sizeof sig2);
        id<MTLBuffer> p_ep = upload_priv(dev, q, eps2, sizeof eps2);
        id<MTLBuffer> p_x2 = upload_priv(dev, q, x2, sizeof x2);
        id<MTLBuffer> p_lm = upload_priv(dev, q, NULL, 4u);
        id<MTLBuffer> p_dk = upload_priv(dev, q, NULL, 8u);
        bm_thermo_transport_params tp1 = {.batch = 1u, .n_species = 2u};
        CHECK(bm_gpu_thermo_transport_f32(
                  c_cpu, mk_buf(p_mw, 0), mk_buf(p_sg, 0), mk_buf(p_ep, 0),
                  null_buf(), mk_buf(p_t1, 0), mk_buf(p_p1, 0), mk_buf(p_x2, 0),
                  null_buf(), mk_buf(p_o1, 0), mk_buf(p_lm, 0), mk_buf(p_dk, 0),
                  null_buf(), null_buf(), &tp1, NULL) == BM_ERR_ARG);
        CHECK(bm_gpu_thermo_transport_f32(
                  c_het, mk_buf(p_mw, 0), mk_buf(p_sg, 0), mk_buf(p_ep, 0),
                  null_buf(), mk_buf(p_t1, 0), mk_buf(p_p1, 0), mk_buf(p_x2, 0),
                  null_buf(), mk_buf(p_o1, 0), mk_buf(p_lm, 0), mk_buf(p_dk, 0),
                  null_buf(), null_buf(), &tp1, NULL) == BM_ERR_ARG);
        CHECK(bm_gpu_thermo_transport_f32(
                  c_gpu, mk_buf(p_mw, 0), mk_buf(p_sg, 0), mk_buf(p_ep, 0),
                  null_buf(), mk_buf(p_t1, 0), mk_buf(p_p1, 0), mk_buf(p_x2, 0),
                  null_buf(), mk_buf(p_o1, 0), mk_buf(p_lm, 0), mk_buf(p_dk, 0),
                  null_buf(), null_buf(), &tp1, NULL) == BM_OK);
        CHECK(bm_gpu_thermo_transport_f32(
                  c_auto, mk_buf(p_mw, 0), mk_buf(p_sg, 0), mk_buf(p_ep, 0),
                  null_buf(), mk_buf(p_t1, 0), mk_buf(p_p1, 0), mk_buf(p_x2, 0),
                  null_buf(), mk_buf(p_o1, 0), mk_buf(p_lm, 0), mk_buf(p_dk, 0),
                  null_buf(), null_buf(), &tp1, &inf) == BM_OK);
        CHECK(inf.gpu_items == 1u && inf.cpu_items == 0u);

        // Pillar 5: gibbs_eq
        float b3[3] = {4.0f, 2.0f, 7.52f};
        id<MTLBuffer> p_b3 = upload_priv(dev, q, b3, sizeof b3);
        bm_thermo_gibbs_params gp1 = {.batch = 1u, .n_species = 9u, .n_elems = 3u};
        CHECK(bm_gpu_thermo_gibbs_eq_f32(
                  c_cpu, mk_buf(p_n7, 0), mk_buf(p_em, 0), mk_buf(p_t1, 0),
                  mk_buf(p_p1, 0), mk_buf(p_b3, 0), null_buf(), mk_buf(p_o9, 0),
                  null_buf(), null_buf(), null_buf(), null_buf(), &gp1, NULL) == BM_ERR_ARG);
        CHECK(bm_gpu_thermo_gibbs_eq_f32(
                  c_het, mk_buf(p_n7, 0), mk_buf(p_em, 0), mk_buf(p_t1, 0),
                  mk_buf(p_p1, 0), mk_buf(p_b3, 0), null_buf(), mk_buf(p_o9, 0),
                  null_buf(), null_buf(), null_buf(), null_buf(), &gp1, NULL) == BM_ERR_ARG);
        CHECK(bm_gpu_thermo_gibbs_eq_f32(
                  c_gpu, mk_buf(p_n7, 0), mk_buf(p_em, 0), mk_buf(p_t1, 0),
                  mk_buf(p_p1, 0), mk_buf(p_b3, 0), null_buf(), mk_buf(p_o9, 0),
                  null_buf(), null_buf(), null_buf(), null_buf(), &gp1, NULL) == BM_OK);
        CHECK(bm_gpu_thermo_gibbs_eq_f32(
                  c_auto, mk_buf(p_n7, 0), mk_buf(p_em, 0), mk_buf(p_t1, 0),
                  mk_buf(p_p1, 0), mk_buf(p_b3, 0), null_buf(), mk_buf(p_o9, 0),
                  null_buf(), null_buf(), null_buf(), null_buf(), &gp1, &inf) == BM_OK);
        CHECK(inf.gpu_items == 1u && inf.cpu_items == 0u);

        // Pillar 6: radiosity
        float vf2[4] = {0, 1, 1, 0}, a2[2] = {1, 1}, e2[2] = {0.8f, 0.6f}, t2[2] = {900, 500};
        id<MTLBuffer> p_vf = upload_priv(dev, q, vf2, sizeof vf2);
        id<MTLBuffer> p_a2 = upload_priv(dev, q, a2, sizeof a2);
        id<MTLBuffer> p_e2 = upload_priv(dev, q, e2, sizeof e2);
        id<MTLBuffer> p_t2 = upload_priv(dev, q, t2, sizeof t2);
        id<MTLBuffer> p_j2 = upload_priv(dev, q, NULL, 8u);
        id<MTLBuffer> p_q2 = upload_priv(dev, q, NULL, 8u);
        id<MTLBuffer> p_to = upload_priv(dev, q, NULL, 8u);
        bm_thermo_rad_params rad1 = {.batch = 1u, .n_surf = 2u};
        CHECK(bm_gpu_thermo_radiosity_f32(
                  c_cpu, mk_buf(p_vf, 0), mk_buf(p_a2, 0), mk_buf(p_e2, 0),
                  null_buf(), mk_buf(p_t2, 0), null_buf(), null_buf(),
                  mk_buf(p_j2, 0), mk_buf(p_q2, 0), mk_buf(p_to, 0), null_buf(),
                  &rad1, NULL) == BM_ERR_ARG);
        CHECK(bm_gpu_thermo_radiosity_f32(
                  c_het, mk_buf(p_vf, 0), mk_buf(p_a2, 0), mk_buf(p_e2, 0),
                  null_buf(), mk_buf(p_t2, 0), null_buf(), null_buf(),
                  mk_buf(p_j2, 0), mk_buf(p_q2, 0), mk_buf(p_to, 0), null_buf(),
                  &rad1, NULL) == BM_ERR_ARG);
        CHECK(bm_gpu_thermo_radiosity_f32(
                  c_gpu, mk_buf(p_vf, 0), mk_buf(p_a2, 0), mk_buf(p_e2, 0),
                  null_buf(), mk_buf(p_t2, 0), null_buf(), null_buf(),
                  mk_buf(p_j2, 0), mk_buf(p_q2, 0), mk_buf(p_to, 0), null_buf(),
                  &rad1, NULL) == BM_OK);
        CHECK(bm_gpu_thermo_radiosity_f32(
                  c_auto, mk_buf(p_vf, 0), mk_buf(p_a2, 0), mk_buf(p_e2, 0),
                  null_buf(), mk_buf(p_t2, 0), null_buf(), null_buf(),
                  mk_buf(p_j2, 0), mk_buf(p_q2, 0), mk_buf(p_to, 0), null_buf(),
                  &rad1, &inf) == BM_OK);
        CHECK(inf.gpu_items == 1u && inf.cpu_items == 0u);
    }

    bm_gpu_thermo_free(c_cpu);
    bm_gpu_thermo_free(c_gpu);
    bm_gpu_thermo_free(c_auto);
    bm_gpu_thermo_free(c_het);
}

// ---------------------------------------------------------------------------
// HW Test 3: Single-CB Chaining of ALL 6 _encode APIs at off4 = 4u + Canaries
//            + Pre-Encoder Atomicity + 10 In-Flight Command Buffers
// ---------------------------------------------------------------------------

static void test_hw_single_cb_off4_and_inflight(id<MTLDevice> dev,
                                                id<MTLCommandQueue> q)
{
    bm_gpu_thermo *ctx = NULL;
    CHECK(bm_gpu_thermo_create((__bridge void *)dev, (__bridge void *)q,
                               BM_THERMO_GPU, &ctx, NULL, 0) == BM_OK);
    const size_t off4 = 4u;

    // Prepare compact fixtures for all 6 pillars at off = 4 with 0xA5 canaries
    // 1. VLE (B=8, C=6)
    id<MTLBuffer> v_tc = alloc_canary_sh(dev, 6*4u, off4);
    id<MTLBuffer> v_pc = alloc_canary_sh(dev, 6*4u, off4);
    id<MTLBuffer> v_om = alloc_canary_sh(dev, 6*4u, off4);
    id<MTLBuffer> v_kj = alloc_canary_sh(dev, 36*4u, off4);
    id<MTLBuffer> v_tp = alloc_canary_sh(dev, 8*4u, off4);
    id<MTLBuffer> v_pr = alloc_canary_sh(dev, 8*4u, off4);
    id<MTLBuffer> v_zf = alloc_canary_sh(dev, 8*6*4u, off4);
    id<MTLBuffer> v_bo = alloc_canary_sh(dev, 8*4u, off4);
    id<MTLBuffer> v_xo = alloc_canary_sh(dev, 8*6*4u, off4);
    id<MTLBuffer> v_yo = alloc_canary_sh(dev, 8*6*4u, off4);
    id<MTLBuffer> v_sm = alloc_canary_sh(dev, 32u, off4);
    fill_vle_fixture6((float *)((uint8_t *)v_tc.contents + off4),
                      (float *)((uint8_t *)v_pc.contents + off4),
                      (float *)((uint8_t *)v_om.contents + off4),
                      (float *)((uint8_t *)v_kj.contents + off4));
    for (int b = 0; b < 8; b++) {
        ((float *)((uint8_t *)v_tp.contents + off4))[b] = 250.0f + 5.0f * (float)b;
        ((float *)((uint8_t *)v_pr.contents + off4))[b] = 2.0e6f;
        const float zz[6] = {0.5f, 0.15f, 0.12f, 0.1f, 0.08f, 0.05f};
        memcpy((float *)((uint8_t *)v_zf.contents + off4) + b * 6, zz, sizeof zz);
    }
    bm_thermo_vle_params vp = {.batch = 8u, .n_comp = 6u};

    // 2 & 3. Chem & Reactor (B=8, K=9, R=10)
    id<MTLBuffer> c_n7 = alloc_canary_sh(dev, 9*15*4u, off4);
    id<MTLBuffer> c_mw = alloc_canary_sh(dev, 9*4u, off4);
    id<MTLBuffer> c_em = alloc_canary_sh(dev, 3*9*4u, off4);
    id<MTLBuffer> c_nf = alloc_canary_sh(dev, 10*9*4u, off4);
    id<MTLBuffer> c_nr = alloc_canary_sh(dev, 10*9*4u, off4);
    id<MTLBuffer> c_ar = alloc_canary_sh(dev, 10*3*4u, off4);
    id<MTLBuffer> c_rt = alloc_canary_sh(dev, 10*4u, off4);
    id<MTLBuffer> c_tb = alloc_canary_sh(dev, 10*9*4u, off4);
    id<MTLBuffer> c_al = alloc_canary_sh(dev, 10*3*4u, off4);
    id<MTLBuffer> c_tr = alloc_canary_sh(dev, 10*4*4u, off4);
    fill_h2o2_mech((float *)((uint8_t *)c_n7.contents + off4),
                   (float *)((uint8_t *)c_mw.contents + off4),
                   (float *)((uint8_t *)c_em.contents + off4),
                   (float *)((uint8_t *)c_nf.contents + off4),
                   (float *)((uint8_t *)c_nr.contents + off4),
                   (float *)((uint8_t *)c_ar.contents + off4),
                   (uint32_t *)((uint8_t *)c_rt.contents + off4),
                   (float *)((uint8_t *)c_tb.contents + off4),
                   (float *)((uint8_t *)c_al.contents + off4),
                   (float *)((uint8_t *)c_tr.contents + off4));
    id<MTLBuffer> c_tp = alloc_canary_sh(dev, 8*4u, off4);
    id<MTLBuffer> c_pr = alloc_canary_sh(dev, 8*4u, off4);
    id<MTLBuffer> c_ym = alloc_canary_sh(dev, 8*9*4u, off4);
    id<MTLBuffer> c_wd = alloc_canary_sh(dev, 8*9*4u, off4);
    id<MTLBuffer> c_sm = alloc_canary_sh(dev, 32u, off4);
    id<MTLBuffer> r_to = alloc_canary_sh(dev, 8*4u, off4);
    id<MTLBuffer> r_yo = alloc_canary_sh(dev, 8*9*4u, off4);
    id<MTLBuffer> r_sm = alloc_canary_sh(dev, 32u, off4);
    for (int b = 0; b < 8; b++) {
        ((float *)((uint8_t *)c_tp.contents + off4))[b] = 1200.0f + 10.0f * (float)b;
        ((float *)((uint8_t *)c_pr.contents + off4))[b] = 101325.0f;
        const float y0[9] = {0.0285f, 0.226f, 0.005f, 1e-4f, 1e-4f, 1e-5f, 1e-5f, 1e-5f, 0.74027f};
        memcpy((float *)((uint8_t *)c_ym.contents + off4) + b * 9, y0, sizeof y0);
    }
    bm_thermo_chem_params cp = {.batch = 8u, .n_species = 9u, .n_rxns = 10u};
    bm_thermo_reactor_params rp = {.batch = 8u, .n_species = 9u, .n_rxns = 10u,
                                   .n_sub = 8u, .dt = 5e-6f};

    // 4. Transport (B=8, K=6)
    id<MTLBuffer> t_mw = alloc_canary_sh(dev, 6*4u, off4);
    id<MTLBuffer> t_sg = alloc_canary_sh(dev, 6*4u, off4);
    id<MTLBuffer> t_ep = alloc_canary_sh(dev, 6*4u, off4);
    id<MTLBuffer> t_tp = alloc_canary_sh(dev, 8*4u, off4);
    id<MTLBuffer> t_pr = alloc_canary_sh(dev, 8*4u, off4);
    id<MTLBuffer> t_xm = alloc_canary_sh(dev, 8*6*4u, off4);
    id<MTLBuffer> t_mu = alloc_canary_sh(dev, 8*4u, off4);
    id<MTLBuffer> t_lm = alloc_canary_sh(dev, 8*4u, off4);
    id<MTLBuffer> t_dk = alloc_canary_sh(dev, 8*6*4u, off4);
    id<MTLBuffer> t_sm = alloc_canary_sh(dev, 32u, off4);
    for (int k = 0; k < 6; k++) {
        ((float *)((uint8_t *)t_mw.contents + off4))[k] = 0.01f + 0.005f * (float)k;
        ((float *)((uint8_t *)t_sg.contents + off4))[k] = 3.0f + 0.1f * (float)k;
        ((float *)((uint8_t *)t_ep.contents + off4))[k] = 80.0f + 20.0f * (float)k;
    }
    for (int b = 0; b < 8; b++) {
        ((float *)((uint8_t *)t_tp.contents + off4))[b] = 500.0f + 50.0f * (float)b;
        ((float *)((uint8_t *)t_pr.contents + off4))[b] = 101325.0f;
        for (int k = 0; k < 6; k++) {
            ((float *)((uint8_t *)t_xm.contents + off4))[b * 6 + k] = 1.0f / 6.0f;
        }
    }
    bm_thermo_transport_params tp = {.batch = 8u, .n_species = 6u};

    // 5. Gibbs (B=8, K=9, E=3)
    id<MTLBuffer> g_tp = alloc_canary_sh(dev, 8*4u, off4);
    id<MTLBuffer> g_pr = alloc_canary_sh(dev, 8*4u, off4);
    id<MTLBuffer> g_be = alloc_canary_sh(dev, 8*3*4u, off4);
    id<MTLBuffer> g_no = alloc_canary_sh(dev, 8*9*4u, off4);
    id<MTLBuffer> g_sm = alloc_canary_sh(dev, 32u, off4);
    for (int b = 0; b < 8; b++) {
        ((float *)((uint8_t *)g_tp.contents + off4))[b] = 2000.0f + 30.0f * (float)b;
        ((float *)((uint8_t *)g_pr.contents + off4))[b] = 101325.0f;
        float *be = (float *)((uint8_t *)g_be.contents + off4) + b * 3;
        be[0] = 4.0f; be[1] = 2.0f; be[2] = 7.52f;
    }
    bm_thermo_gibbs_params gp = {.batch = 8u, .n_species = 9u, .n_elems = 3u};

    // 6. Radiosity (B=4, N=8)
    id<MTLBuffer> rad_vf = alloc_canary_sh(dev, 64*4u, off4);
    id<MTLBuffer> rad_ar = alloc_canary_sh(dev, 4*8*4u, off4);
    id<MTLBuffer> rad_ep = alloc_canary_sh(dev, 4*8*4u, off4);
    id<MTLBuffer> rad_bv = alloc_canary_sh(dev, 4*8*4u, off4);
    id<MTLBuffer> rad_jo = alloc_canary_sh(dev, 4*8*4u, off4);
    id<MTLBuffer> rad_qo = alloc_canary_sh(dev, 4*8*4u, off4);
    id<MTLBuffer> rad_to = alloc_canary_sh(dev, 4*8*4u, off4);
    id<MTLBuffer> rad_sm = alloc_canary_sh(dev, 32u, off4);
    uint64_t rng = 0x172C0DEull;
    float *ar8 = (float *)((uint8_t *)rad_ar.contents + off4);
    for (int i = 0; i < 8; i++) ar8[i] = 1.0f;
    fill_closed_vf(8u, ar8, (float *)((uint8_t *)rad_vf.contents + off4), &rng);
    for (int b = 0; b < 4; b++) {
        for (int i = 0; i < 8; i++) {
            ar8[b * 8 + i] = 1.0f;
            ((float *)((uint8_t *)rad_ep.contents + off4))[b * 8 + i] = 0.7f;
            ((float *)((uint8_t *)rad_bv.contents + off4))[b * 8 + i] = 500.0f + 50.0f * (float)i;
        }
    }
    bm_thermo_rad_params radp = {.batch = 4u, .n_surf = 8u,
                                 .flags = BM_THERMO_RAD_FLAG_SHARED_VF};

    // Pre-encoder atomicity check: invalid overlapping call MUST fail cleanly leaving cb untouched!
    id<MTLCommandBuffer> cb = [q commandBuffer];
    CHECK(bm_gpu_thermo_vle_flash_f32_encode(
              ctx, (__bridge void *)cb, mk_buf(v_tc, off4), mk_buf(v_pc, off4),
              mk_buf(v_om, off4), mk_buf(v_kj, off4), mk_buf(v_tp, off4),
              mk_buf(v_pr, off4), mk_buf(v_zf, off4), mk_buf(v_tp, off4), // overlap!
              mk_buf(v_xo, off4), mk_buf(v_yo, off4), null_buf(), null_buf(),
              null_buf(), mk_buf(v_sm, off4), &vp) == BM_ERR_ARG);

    // Encode ALL 6 pillars into the SAME single MTLCommandBuffer at off = 4!
    CHECK(bm_gpu_thermo_vle_flash_f32_encode(
              ctx, (__bridge void *)cb, mk_buf(v_tc, off4), mk_buf(v_pc, off4),
              mk_buf(v_om, off4), mk_buf(v_kj, off4), mk_buf(v_tp, off4),
              mk_buf(v_pr, off4), mk_buf(v_zf, off4), mk_buf(v_bo, off4),
              mk_buf(v_xo, off4), mk_buf(v_yo, off4), null_buf(), null_buf(),
              null_buf(), mk_buf(v_sm, off4), &vp) == BM_OK);
    CHECK(bm_gpu_thermo_chem_rates_f32_encode(
              ctx, (__bridge void *)cb, mk_buf(c_n7, off4), mk_buf(c_mw, off4),
              mk_buf(c_nf, off4), mk_buf(c_nr, off4), mk_buf(c_ar, off4),
              mk_buf(c_rt, off4), mk_buf(c_tb, off4), mk_buf(c_al, off4),
              mk_buf(c_tr, off4), mk_buf(c_tp, off4), mk_buf(c_pr, off4),
              mk_buf(c_ym, off4), mk_buf(c_wd, off4), null_buf(), null_buf(),
              null_buf(), null_buf(), null_buf(), mk_buf(c_sm, off4), &cp) == BM_OK);
    CHECK(bm_gpu_thermo_reactor_f32_encode(
              ctx, (__bridge void *)cb, mk_buf(c_n7, off4), mk_buf(c_mw, off4),
              mk_buf(c_nf, off4), mk_buf(c_nr, off4), mk_buf(c_ar, off4),
              mk_buf(c_rt, off4), mk_buf(c_tb, off4), mk_buf(c_al, off4),
              mk_buf(c_tr, off4), mk_buf(c_tp, off4), mk_buf(c_pr, off4),
              mk_buf(c_ym, off4), mk_buf(r_to, off4), null_buf(),
              mk_buf(r_yo, off4), null_buf(), mk_buf(r_sm, off4), &rp) == BM_OK);
    CHECK(bm_gpu_thermo_transport_f32_encode(
              ctx, (__bridge void *)cb, mk_buf(t_mw, off4), mk_buf(t_sg, off4),
              mk_buf(t_ep, off4), null_buf(), mk_buf(t_tp, off4),
              mk_buf(t_pr, off4), mk_buf(t_xm, off4), null_buf(),
              mk_buf(t_mu, off4), mk_buf(t_lm, off4), mk_buf(t_dk, off4),
              null_buf(), null_buf(), mk_buf(t_sm, off4), &tp) == BM_OK);
    CHECK(bm_gpu_thermo_gibbs_eq_f32_encode(
              ctx, (__bridge void *)cb, mk_buf(c_n7, off4), mk_buf(c_em, off4),
              mk_buf(g_tp, off4), mk_buf(g_pr, off4), mk_buf(g_be, off4),
              null_buf(), mk_buf(g_no, off4), null_buf(), null_buf(), null_buf(),
              null_buf(), mk_buf(g_sm, off4), &gp) == BM_OK);
    CHECK(bm_gpu_thermo_radiosity_f32_encode(
              ctx, (__bridge void *)cb, mk_buf(rad_vf, off4), mk_buf(rad_ar, off4),
              mk_buf(rad_ep, off4), null_buf(), mk_buf(rad_bv, off4), null_buf(),
              null_buf(), mk_buf(rad_jo, off4), mk_buf(rad_qo, off4),
              mk_buf(rad_to, off4), null_buf(), mk_buf(rad_sm, off4), &radp) == BM_OK);

    [cb commit];
    [cb waitUntilCompleted];
    CHECK(cb.status == MTLCommandBufferStatusCompleted);

    // Check 0xA5 guard canaries on ALL output & summary buffers
    check_canaries(v_bo, off4, 8*4u); check_canaries(v_xo, off4, 8*6*4u);
    check_canaries(v_yo, off4, 8*6*4u); check_canaries(v_sm, off4, 32u);
    check_canaries(c_wd, off4, 8*9*4u); check_canaries(c_sm, off4, 32u);
    check_canaries(r_to, off4, 8*4u); check_canaries(r_yo, off4, 8*9*4u);
    check_canaries(r_sm, off4, 32u);
    check_canaries(t_mu, off4, 8*4u); check_canaries(t_lm, off4, 8*4u);
    check_canaries(t_dk, off4, 8*6*4u); check_canaries(t_sm, off4, 32u);
    check_canaries(g_no, off4, 8*9*4u); check_canaries(g_sm, off4, 32u);
    check_canaries(rad_jo, off4, 4*8*4u); check_canaries(rad_qo, off4, 4*8*4u);
    check_canaries(rad_to, off4, 4*8*4u); check_canaries(rad_sm, off4, 32u);

    // Verify all 6 summary status codes == 0.0f and exact item counts
    id<MTLBuffer> sums[6] = {v_sm, c_sm, r_sm, t_sm, g_sm, rad_sm};
    const uint32_t wants[6] = {8u, 8u, 8u, 8u, 8u, 4u};
    for (int s = 0; s < 6; s++) {
        const float *sf = (const float *)((const uint8_t *)sums[s].contents + off4);
        const uint32_t *su = (const uint32_t *)((const uint8_t *)sums[s].contents + off4);
        CHECK(sf[3] == 0.0f && su[4] == wants[s] && su[5] == 0u);
        CHECK(isfinite(sf[0]) && isfinite(sf[1]) && isfinite(sf[2]));
    }

    // 10 in-flight command buffers sharing one bm_gpu_thermo context
    id<MTLCommandBuffer> cbs[10];
    id<MTLBuffer> outs_b[10], outs_x[10], outs_y[10];
    for (int i = 0; i < 10; i++) {
        outs_b[i] = alloc_sh(dev, 8*4u);
        outs_x[i] = alloc_sh(dev, 8*6*4u);
        outs_y[i] = alloc_sh(dev, 8*6*4u);
        cbs[i] = [q commandBuffer];
        CHECK(bm_gpu_thermo_vle_flash_f32_encode(
                  ctx, (__bridge void *)cbs[i], mk_buf(v_tc, off4),
                  mk_buf(v_pc, off4), mk_buf(v_om, off4), mk_buf(v_kj, off4),
                  mk_buf(v_tp, off4), mk_buf(v_pr, off4), mk_buf(v_zf, off4),
                  mk_buf(outs_b[i], 0), mk_buf(outs_x[i], 0),
                  mk_buf(outs_y[i], 0), null_buf(), null_buf(), null_buf(),
                  null_buf(), &vp) == BM_OK);
        [cbs[i] commit];
    }
    const float *ref_bo = (const float *)((const uint8_t *)v_bo.contents + off4);
    for (int i = 0; i < 10; i++) {
        [cbs[i] waitUntilCompleted];
        CHECK(cbs[i].status == MTLCommandBufferStatusCompleted);
        const float *gb = outs_b[i].contents;
        for (int b = 0; b < 8; b++) CHECK_NEAR(gb[b], ref_bo[b], 1e-6);
    }

    bm_gpu_thermo_free(ctx);
}

// ---------------------------------------------------------------------------
// HW Test 4: Extreme HETERO Splits + 66-Call Steady info == NULL Recalibration
// ---------------------------------------------------------------------------

static void test_hw_hetero_splits_and_recal(id<MTLDevice> dev,
                                            id<MTLCommandQueue> q)
{
    bm_gpu_thermo *het = NULL, *cpu = NULL;
    CHECK(bm_gpu_thermo_create((__bridge void *)dev, (__bridge void *)q, BM_THERMO_HETERO, &het, NULL, 0) == BM_OK);
    CHECK(bm_gpu_thermo_create((__bridge void *)dev, (__bridge void *)q, BM_THERMO_CPU, &cpu, NULL, 0) == BM_OK);

    CHECK(bm_gpu_thermo_set_split(NULL, 0.5f) == BM_ERR_ARG);
    CHECK(bm_gpu_thermo_set_split(het, NAN) == BM_ERR_NONFINITE);
    CHECK(bm_gpu_thermo_set_split(het, INFINITY) == BM_ERR_NONFINITE);
    CHECK(bm_gpu_thermo_set_split(het, -0.1f) == BM_ERR_RANGE);
    CHECK(bm_gpu_thermo_set_split(het, 1.0f) == BM_ERR_RANGE);

    const uint32_t B = 256u, C = 6u;
    id<MTLBuffer> tc_b = alloc_sh(dev, C*4u), pc_b = alloc_sh(dev, C*4u);
    id<MTLBuffer> om_b = alloc_sh(dev, C*4u), kj_b = alloc_sh(dev, C*C*4u);
    id<MTLBuffer> tp_b = alloc_sh(dev, B*4u), pr_b = alloc_sh(dev, B*4u);
    id<MTLBuffer> zf_b = alloc_sh(dev, B*C*4u), bo_b = alloc_sh(dev, B*4u);
    id<MTLBuffer> xo_b = alloc_sh(dev, B*C*4u), yo_b = alloc_sh(dev, B*C*4u);
    fill_vle_fixture6(tc_b.contents, pc_b.contents, om_b.contents, kj_b.contents);
    float *tp = tp_b.contents, *pr = pr_b.contents, *zf = zf_b.contents;
    for (uint32_t b = 0u; b < B; b++) {
        tp[b] = 240.0f + 0.25f * (float)b;
        pr[b] = 2.0e6f;
        const float zz[6] = {0.5f, 0.15f, 0.12f, 0.1f, 0.08f, 0.05f};
        memcpy(zf + b * C, zz, sizeof zz);
    }
    bm_thermo_vle_params vp = {.batch = B, .n_comp = C};
    float ref_b[256];
    CHECK(bm_gpu_thermo_vle_flash_f32(
              cpu, mk_buf(tc_b, 0), mk_buf(pc_b, 0), mk_buf(om_b, 0),
              mk_buf(kj_b, 0), mk_buf(tp_b, 0), mk_buf(pr_b, 0), mk_buf(zf_b, 0),
              mk_buf(bo_b, 0), mk_buf(xo_b, 0), mk_buf(yo_b, 0), null_buf(),
              null_buf(), null_buf(), &vp, NULL) == BM_OK);
    memcpy(ref_b, bo_b.contents, B * 4u);

    const float splits[4] = {0.01f, 0.50f, 0.99f, 0.0f};
    for (int si = 0; si < 4; si++) {
        CHECK(bm_gpu_thermo_set_split(het, splits[si]) == BM_OK);
        bm_thermo_info inf = {0};
        memset(bo_b.contents, 0, B * 4u);
        CHECK(bm_gpu_thermo_vle_flash_f32(
                  het, mk_buf(tc_b, 0), mk_buf(pc_b, 0), mk_buf(om_b, 0),
                  mk_buf(kj_b, 0), mk_buf(tp_b, 0), mk_buf(pr_b, 0), mk_buf(zf_b, 0),
                  mk_buf(bo_b, 0), mk_buf(xo_b, 0), mk_buf(yo_b, 0), null_buf(),
                  null_buf(), null_buf(), &vp, &inf) == BM_OK);
        if (splits[si] > 0.0f) {
            CHECK(inf.gpu_items > 0u && inf.cpu_items > 0u &&
                  inf.gpu_items + inf.cpu_items == B);
        }
        const float *gb = bo_b.contents;
        for (uint32_t b = 0u; b < B; b++) CHECK_NEAR(gb[b], ref_b[b], 2e-3);
    }

    // 66 consecutive steady info == NULL calls (hits call 32 alone_probe & call 64 recal!)
    CHECK(bm_gpu_thermo_set_split(het, 0.0f) == BM_OK);
    for (int c = 0; c < 66; c++) {
        CHECK(bm_gpu_thermo_vle_flash_f32(
                  het, mk_buf(tc_b, 0), mk_buf(pc_b, 0), mk_buf(om_b, 0),
                  mk_buf(kj_b, 0), mk_buf(tp_b, 0), mk_buf(pr_b, 0), mk_buf(zf_b, 0),
                  mk_buf(bo_b, 0), mk_buf(xo_b, 0), mk_buf(yo_b, 0), null_buf(),
                  null_buf(), null_buf(), &vp, NULL) == BM_OK);
    }
    const float *gb = bo_b.contents;
    for (uint32_t b = 0u; b < B; b++) CHECK_NEAR(gb[b], ref_b[b], 2e-3);

    // Unaligned / tiny batch=1 HETERO fallback (gpu_items == 1, cpu_items == 0)
    bm_thermo_vle_params vp1 = {.batch = 1u, .n_comp = C};
    bm_thermo_info inf1 = {0};
    CHECK(bm_gpu_thermo_vle_flash_f32(
              het, mk_buf(tc_b, 0), mk_buf(pc_b, 0), mk_buf(om_b, 0),
              mk_buf(kj_b, 0), mk_buf(tp_b, 0), mk_buf(pr_b, 0), mk_buf(zf_b, 0),
              mk_buf(bo_b, 0), mk_buf(xo_b, 0), mk_buf(yo_b, 0), null_buf(),
              null_buf(), null_buf(), &vp1, &inf1) == BM_OK);
    CHECK(inf1.gpu_items == 1u && inf1.cpu_items == 0u);

    bm_gpu_thermo_free(het);
    bm_gpu_thermo_free(cpu);
}

// ---------------------------------------------------------------------------
// HW Test 5: 4-Caller Shared-Handle GPU/HETERO TSan Concurrency Stress
// ---------------------------------------------------------------------------

typedef struct hw_conc_arg {
    id<MTLDevice> dev;
    bm_gpu_thermo *ctx;
    int tid;
} hw_conc_arg;

static void *hw_conc_worker(void *varg)
{
    hw_conc_arg *a = (hw_conc_arg *)varg;
    @autoreleasepool {
        const uint32_t B = 64u, C = 6u;
        id<MTLBuffer> tc_b = alloc_sh(a->dev, C*4u), pc_b = alloc_sh(a->dev, C*4u);
        id<MTLBuffer> om_b = alloc_sh(a->dev, C*4u), kj_b = alloc_sh(a->dev, C*C*4u);
        id<MTLBuffer> tp_b = alloc_sh(a->dev, B*4u), pr_b = alloc_sh(a->dev, B*4u);
        id<MTLBuffer> zf_b = alloc_sh(a->dev, B*C*4u), bo_b = alloc_sh(a->dev, B*4u);
        id<MTLBuffer> xo_b = alloc_sh(a->dev, B*C*4u), yo_b = alloc_sh(a->dev, B*C*4u);
        fill_vle_fixture6(tc_b.contents, pc_b.contents, om_b.contents, kj_b.contents);
        float *tp = tp_b.contents, *pr = pr_b.contents, *zf = zf_b.contents;
        for (uint32_t b = 0u; b < B; b++) {
            tp[b] = 240.0f + (float)((b + (uint32_t)a->tid * 7u) % 60u);
            pr[b] = 2.0e6f;
            const float zz[6] = {0.5f, 0.15f, 0.12f, 0.1f, 0.08f, 0.05f};
            memcpy(zf + b * C, zz, sizeof zz);
        }
        bm_thermo_vle_params vp = {.batch = B, .n_comp = C, .threads = 2u};
        for (int r = 0; r < 4; r++) {
            CHECK(bm_gpu_thermo_vle_flash_f32(
                      a->ctx, mk_buf(tc_b, 0), mk_buf(pc_b, 0), mk_buf(om_b, 0),
                      mk_buf(kj_b, 0), mk_buf(tp_b, 0), mk_buf(pr_b, 0),
                      mk_buf(zf_b, 0), mk_buf(bo_b, 0), mk_buf(xo_b, 0),
                      mk_buf(yo_b, 0), null_buf(), null_buf(), null_buf(),
                      &vp, NULL) == BM_OK);
        }
    }
    return NULL;
}

typedef struct hw_split_race_arg {
    bm_gpu_thermo *ctx;
    int iters;
} hw_split_race_arg;

static void *hw_split_mutator(void *varg)
{
    hw_split_race_arg *a = (hw_split_race_arg *)varg;
    const float vals[4] = {0.0f, 0.25f, 0.75f, 0.50f};
    for (int i = 0; i < a->iters; i++) {
        CHECK(bm_gpu_thermo_set_split(a->ctx, vals[i & 3]) == BM_OK);
    }
    return NULL;
}

static void test_hw_concurrency(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    bm_gpu_thermo *het = NULL;
    CHECK(bm_gpu_thermo_create((__bridge void *)dev, (__bridge void *)q,
                               BM_THERMO_HETERO, &het, NULL, 0) == BM_OK);
    pthread_t th[4], mut;
    hw_conc_arg args[4];
    hw_split_race_arg sarg = {.ctx = het, .iters = 64};
    CHECK(pthread_create(&mut, NULL, hw_split_mutator, &sarg) == 0);
    for (int i = 0; i < 4; i++) {
        args[i].dev = dev;
        args[i].ctx = het;
        args[i].tid = i;
        CHECK(pthread_create(&th[i], NULL, hw_conc_worker, &args[i]) == 0);
    }
    for (int i = 0; i < 4; i++) pthread_join(th[i], NULL);
    pthread_join(mut, NULL);
    CHECK(bm_gpu_thermo_set_split(het, 0.0f) == BM_OK);
    bm_gpu_thermo_free(het);
}

// ---------------------------------------------------------------------------
// HW Test 6: Audit Hardening — Radiosity N=160 (sg256) & N=270 (blocked LU),
//            GPU Overflow Guards, and Optional h_conv/t_inf NONFINITE Parity
// ---------------------------------------------------------------------------

static void test_hw_audit_hardening(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    bm_gpu_thermo *c_cpu = NULL, *c_gpu = NULL;
    CHECK(bm_gpu_thermo_create((__bridge void *)dev, (__bridge void *)q,
                               BM_THERMO_CPU, &c_cpu, NULL, 0) == BM_OK);
    CHECK(bm_gpu_thermo_create((__bridge void *)dev, (__bridge void *)q,
                               BM_THERMO_GPU, &c_gpu, NULL, 0) == BM_OK);

    // 1. Radiosity CPU == GPU parity on N=160 (th_rad_solve_sg256) and
    //    N=270 (th_rad_solve_blocked, non-multiple-of-16!), both linear & conv BCs
    const uint32_t Ns[2] = {160u, 270u};
    uint64_t rng = 0x172A0D17ull;
    for (int ni = 0; ni < 2; ni++) {
        const uint32_t N = Ns[ni], B = 4u;
        id<MTLBuffer> vf_b = alloc_sh(dev, (size_t)N * N * 4u);
        id<MTLBuffer> ar_b = alloc_sh(dev, (size_t)B * N * 4u);
        id<MTLBuffer> ep_b = alloc_sh(dev, (size_t)B * N * 4u);
        id<MTLBuffer> bt_b = alloc_sh(dev, (size_t)B * N * 4u);
        id<MTLBuffer> bv_b = alloc_sh(dev, (size_t)B * N * 4u);
        id<MTLBuffer> hc_b = alloc_sh(dev, (size_t)B * N * 4u);
        id<MTLBuffer> ti_b = alloc_sh(dev, (size_t)B * N * 4u);
        id<MTLBuffer> jo_b = alloc_sh(dev, (size_t)B * N * 4u);
        id<MTLBuffer> qo_b = alloc_sh(dev, (size_t)B * N * 4u);
        id<MTLBuffer> to_b = alloc_sh(dev, (size_t)B * N * 4u);
        id<MTLBuffer> go_b = alloc_sh(dev, (size_t)B * N * 4u);
        float *arp = ar_b.contents, *epp = ep_b.contents, *bvp = bv_b.contents;
        float *hcp = hc_b.contents, *tip = ti_b.contents;
        uint32_t *btp = bt_b.contents;
        for (uint32_t i = 0u; i < N; i++) arp[i] = 0.5f + 2.0f * rng_u01(&rng);
        fill_closed_vf(N, arp, vf_b.contents, &rng);
        for (uint32_t b = 0u; b < B; b++) {
            for (uint32_t i = 0u; i < N; i++) {
                arp[(size_t)b * N + i] = arp[i];
                epp[(size_t)b * N + i] = 0.35f + 0.60f * rng_u01(&rng);
                hcp[(size_t)b * N + i] = 12.0f + 25.0f * rng_u01(&rng);
                tip[(size_t)b * N + i] = 350.0f + 80.0f * rng_u01(&rng);
                uint32_t bt = (b < 2u) ? (i % 2u) : (i % 3u);
                btp[(size_t)b * N + i] = bt;
                if (bt == 0u) bvp[(size_t)b * N + i] = 450.0f + 500.0f * rng_u01(&rng);
                else if (bt == 1u) bvp[(size_t)b * N + i] = 0.0f;
                else bvp[(size_t)b * N + i] = 1200.0f * rng_u01(&rng);
            }
        }
        bm_thermo_rad_params rp = {.batch = B, .n_surf = N, .max_iters = 40u,
                                   .tol = 1e-5f,
                                   .flags = BM_THERMO_RAD_FLAG_SHARED_VF};
        float *ref_j = (float *)malloc((size_t)B * N * 4u);
        float *ref_q = (float *)malloc((size_t)B * N * 4u);
        float *ref_t = (float *)malloc((size_t)B * N * 4u);
        CHECK(bm_gpu_thermo_radiosity_f32(
                  c_cpu, mk_buf(vf_b, 0), mk_buf(ar_b, 0), mk_buf(ep_b, 0),
                  mk_buf(bt_b, 0), mk_buf(bv_b, 0), mk_buf(hc_b, 0), mk_buf(ti_b, 0),
                  mk_buf(jo_b, 0), mk_buf(qo_b, 0), mk_buf(to_b, 0), mk_buf(go_b, 0),
                  &rp, NULL) == BM_OK);
        memcpy(ref_j, jo_b.contents, (size_t)B * N * 4u);
        memcpy(ref_q, qo_b.contents, (size_t)B * N * 4u);
        memcpy(ref_t, to_b.contents, (size_t)B * N * 4u);
        memset(jo_b.contents, 0, (size_t)B * N * 4u);
        memset(qo_b.contents, 0, (size_t)B * N * 4u);
        memset(to_b.contents, 0, (size_t)B * N * 4u);
        CHECK(bm_gpu_thermo_radiosity_f32(
                  c_gpu, mk_buf(vf_b, 0), mk_buf(ar_b, 0), mk_buf(ep_b, 0),
                  mk_buf(bt_b, 0), mk_buf(bv_b, 0), mk_buf(hc_b, 0), mk_buf(ti_b, 0),
                  mk_buf(jo_b, 0), mk_buf(qo_b, 0), mk_buf(to_b, 0), mk_buf(go_b, 0),
                  &rp, NULL) == BM_OK);
        const float *gj = jo_b.contents, *gq = qo_b.contents, *gt = to_b.contents;
        for (size_t i = 0u; i < (size_t)B * N; i++) {
            CHECK_NEAR(gj[i], ref_j[i], 1e-3 * (fabs(ref_j[i]) + 1.0));
            CHECK_NEAR(gq[i], ref_q[i], 1e-3 * (fabs(ref_q[i]) + 1e-2 * fabs(ref_j[i]) + 1.0));
            CHECK_NEAR(gt[i], ref_t[i], 1e-3 * (fabs(ref_t[i]) + 1.0));
        }
        // Non-CONV h_conv NaN + negative VF -> NONFINITE wins on GPU too!
        ((float *)vf_b.contents)[0] = -0.1f;
        for (size_t i = 0u; i < (size_t)B * N; i++) btp[i] = BM_THERMO_RAD_SPEC_T;
        hcp[0] = NAN;
        CHECK(bm_gpu_thermo_radiosity_f32(
                  c_gpu, mk_buf(vf_b, 0), mk_buf(ar_b, 0), mk_buf(ep_b, 0),
                  mk_buf(bt_b, 0), mk_buf(bv_b, 0), mk_buf(hc_b, 0), mk_buf(ti_b, 0),
                  mk_buf(jo_b, 0), mk_buf(qo_b, 0), mk_buf(to_b, 0), mk_buf(go_b, 0),
                  &rp, NULL) == BM_ERR_NONFINITE);
        free(ref_j);
        free(ref_q);
        free(ref_t);
    }

    // 2. GPU overflow guards: transport huge T/tiny P & radiosity huge T_ref
    {
        id<MTLBuffer> mw_b = alloc_sh(dev, 8u), sg_b = alloc_sh(dev, 8u), ep_b = alloc_sh(dev, 8u);
        id<MTLBuffer> tp_b = alloc_sh(dev, 4u), pr_b = alloc_sh(dev, 4u), xm_b = alloc_sh(dev, 8u);
        id<MTLBuffer> mu_b = alloc_sh(dev, 4u), lm_b = alloc_sh(dev, 4u), dk_b = alloc_sh(dev, 8u);
        ((float *)mw_b.contents)[0] = 0.002f; ((float *)mw_b.contents)[1] = 0.028f;
        ((float *)sg_b.contents)[0] = 3.0f;   ((float *)sg_b.contents)[1] = 3.5f;
        ((float *)ep_b.contents)[0] = 50.0f;  ((float *)ep_b.contents)[1] = 100.0f;
        ((float *)tp_b.contents)[0] = 1e30f;  ((float *)pr_b.contents)[0] = 1e-30f;
        ((float *)xm_b.contents)[0] = 0.5f;   ((float *)xm_b.contents)[1] = 0.5f;
        bm_thermo_transport_params tpar = {.batch = 1u, .n_species = 2u};
        CHECK(bm_gpu_thermo_transport_f32(
                  c_gpu, mk_buf(mw_b, 0), mk_buf(sg_b, 0), mk_buf(ep_b, 0),
                  null_buf(), mk_buf(tp_b, 0), mk_buf(pr_b, 0), mk_buf(xm_b, 0),
                  null_buf(), mk_buf(mu_b, 0), mk_buf(lm_b, 0), mk_buf(dk_b, 0),
                  null_buf(), null_buf(), &tpar, NULL) == BM_ERR_RANGE);
    }

    bm_gpu_thermo_free(c_cpu);
    bm_gpu_thermo_free(c_gpu);
}

// ---------------------------------------------------------------------------
// HW Test 7: AUTO routes each pillar on measured work, not on batch alone
// ---------------------------------------------------------------------------
//
// Every AUTO cut in gpu_thermo.m weighs the work a call hands the CPU arm, so a
// small-work call must reach the multi-threaded CPU arm and a large-work call
// must reach the GPU arm. Assert on bm_thermo_info, not on wall time: gpu_ns is
// 0.0 exactly when no command buffer ran, and gpu_items / cpu_items name the arm
// that did the work. Each call's output is then memcmp'd against the same call
// made through the explicitly selected engine.

static void check_auto_route(const char *label, const bm_thermo_info *inf,
                             uint32_t B, int want_gpu)
{
    if (want_gpu) {
        if (!(inf->gpu_ns > 0.0) || inf->gpu_items == 0u) {
            fprintf(stderr, "%s: AUTO did not reach the GPU arm "
                            "(gpu_ns=%g gpu_items=%u)\n",
                    label, inf->gpu_ns, inf->gpu_items);
            g_failures++;
        }
    } else {
        if (inf->gpu_ns != 0.0 || inf->gpu_items != 0u || inf->cpu_items != B) {
            fprintf(stderr, "%s: AUTO did not stay on the CPU arm "
                            "(gpu_ns=%g gpu_items=%u cpu_items=%u want %u)\n",
                    label, inf->gpu_ns, inf->gpu_items, inf->cpu_items, B);
            g_failures++;
        }
    }
}

static void check_auto_output(const char *label, const void *a, const void *b,
                              size_t bytes)
{
    if (memcmp(a, b, bytes) == 0) return;
    const float *fa = (const float *)a, *fb = (const float *)b;
    const size_t n = bytes / sizeof(float);
    double worst = 0.0;
    size_t at = 0u;
    for (size_t i = 0u; i < n; i++) {
        double d = fabs((double)fa[i] - (double)fb[i]);
        if (d > worst) { worst = d; at = i; }
    }
    fprintf(stderr, "%s: AUTO output differs from its selected engine "
                    "(worst %g at %zu of %zu)\n", label, worst, at, n);
    g_failures++;
}

static void test_hw_auto_routes(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    bm_gpu_thermo *c_auto = NULL, *c_cpu = NULL, *c_gpu = NULL;
    char msg[256] = "";
    const bm_thermo_mode modes[3] = {BM_THERMO_AUTO, BM_THERMO_CPU, BM_THERMO_GPU};
    bm_gpu_thermo **ctxs[3] = {&c_auto, &c_cpu, &c_gpu};
    for (int m = 0; m < 3; m++) {
        if (bm_gpu_thermo_create((__bridge void *)dev, (__bridge void *)q, modes[m],
                                 ctxs[m], msg, sizeof msg) != BM_OK) {
            fprintf(stderr, "auto routes: create mode %d failed: %s\n", m, msg);
            g_failures++;
            return;
        }
    }

    const uint32_t K = 9u, R = 10u, E = 3u;
    id<MTLBuffer> n7_b = alloc_sh(dev, K * 15u * 4u), mw_b = alloc_sh(dev, K * 4u);
    id<MTLBuffer> nf_b = alloc_sh(dev, R * K * 4u), nr_b = alloc_sh(dev, R * K * 4u);
    id<MTLBuffer> ar_b = alloc_sh(dev, R * 3u * 4u), rt_b = alloc_sh(dev, R * 4u);
    id<MTLBuffer> tb_b = alloc_sh(dev, R * K * 4u), al_b = alloc_sh(dev, R * 3u * 4u);
    id<MTLBuffer> tr_b = alloc_sh(dev, R * 4u * 4u), em_b = alloc_sh(dev, E * K * 4u);
    fill_h2o2_mech(n7_b.contents, mw_b.contents, em_b.contents, nf_b.contents,
                   nr_b.contents, ar_b.contents, rt_b.contents, tb_b.contents,
                   al_b.contents, tr_b.contents);

    // 1. Gibbs equilibrium: E=3, K=9. Work is batch * (E+2) * iterations.
    {
        const uint32_t Bs[2] = {32u, 8192u};
        const int want_gpu[2] = {0, 1};
        const char *lbl[2] = {"gibbs small", "gibbs large"};
        for (int r = 0; r < 2; r++) {
            const uint32_t B = Bs[r];
            id<MTLBuffer> tg_b = alloc_sh(dev, B * 4u), pg_b = alloc_sh(dev, B * 4u);
            id<MTLBuffer> be_b = alloc_sh(dev, B * E * 4u);
            id<MTLBuffer> no_b = alloc_sh(dev, B * K * 4u), to_b = alloc_sh(dev, B * 4u);
            id<MTLBuffer> go_b = alloc_sh(dev, B * 4u), po_b = alloc_sh(dev, B * E * 4u);
            id<MTLBuffer> io_b = alloc_sh(dev, B * 4u);
            float *tgp = tg_b.contents, *pgp = pg_b.contents, *bep = be_b.contents;
            for (uint32_t b = 0u; b < B; b++) {
                tgp[b] = 1900.0f + 15.0f * (float)(b % 64u);
                pgp[b] = 101325.0f * (1.0f + 0.25f * (float)(b % 4u));
                for (uint32_t e = 0u; e < E; e++)
                    bep[(size_t)b * E + e] = (e == 0u ? 3.5f : 2.0f) + 0.02f * (float)(b % 32u);
            }
            bm_thermo_gibbs_params gp = {.batch = B, .n_species = K, .n_elems = E,
                                         .mode = BM_THERMO_GIBBS_TP, .max_iters = 80u,
                                         .tol = 1e-5f, .p_ref = 101325.0f};
            bm_thermo_info ia = {0}, ic = {0}, ig = {0};
            CHECK(bm_gpu_thermo_gibbs_eq_f32(
                      c_auto, mk_buf(n7_b, 0), mk_buf(em_b, 0), mk_buf(tg_b, 0),
                      mk_buf(pg_b, 0), mk_buf(be_b, 0), null_buf(), mk_buf(no_b, 0),
                      mk_buf(to_b, 0), mk_buf(go_b, 0), mk_buf(po_b, 0),
                      mk_buf(io_b, 0), &gp, &ia) == BM_OK);
            check_auto_route(lbl[r], &ia, B, want_gpu[r]);
            id<MTLBuffer> no_c = alloc_sh(dev, B * K * 4u);
            id<MTLBuffer> to_c = alloc_sh(dev, B * 4u), go_c = alloc_sh(dev, B * 4u);
            id<MTLBuffer> no_g = alloc_sh(dev, B * K * 4u);
            id<MTLBuffer> to_g = alloc_sh(dev, B * 4u), go_g = alloc_sh(dev, B * 4u);
            bm_gpu_thermo *ref = want_gpu[r] ? c_gpu : c_cpu;
            CHECK(bm_gpu_thermo_gibbs_eq_f32(
                      ref, mk_buf(n7_b, 0), mk_buf(em_b, 0), mk_buf(tg_b, 0),
                      mk_buf(pg_b, 0), mk_buf(be_b, 0), null_buf(),
                      mk_buf(want_gpu[r] ? no_g : no_c, 0),
                      mk_buf(want_gpu[r] ? to_g : to_c, 0),
                      mk_buf(want_gpu[r] ? go_g : go_c, 0), mk_buf(po_b, 0),
                      mk_buf(io_b, 0), &gp, want_gpu[r] ? &ig : &ic) == BM_OK);
            check_auto_output(lbl[r], no_b.contents,
                              want_gpu[r] ? no_g.contents : no_c.contents, B * K * 4u);
            check_auto_output(lbl[r], go_b.contents,
                              want_gpu[r] ? go_g.contents : go_c.contents, B * 4u);
        }
    }

    // 2. VLE flash: C=6. Work is batch * iterations.
    {
        const uint32_t Bs[2] = {64u, 4096u};
        const int want_gpu[2] = {0, 1};
        const char *lbl[2] = {"vle small", "vle large"};
        const uint32_t C = 6u;
        id<MTLBuffer> tc_b = alloc_sh(dev, C * 4u), pc_b = alloc_sh(dev, C * 4u);
        id<MTLBuffer> om_b = alloc_sh(dev, C * 4u), kj_b = alloc_sh(dev, C * C * 4u);
        float tc[6], pc[6], om[6], kj[36];
        fill_vle_fixture6(tc, pc, om, kj);
        memcpy(tc_b.contents, tc, sizeof tc);
        memcpy(pc_b.contents, pc, sizeof pc);
        memcpy(om_b.contents, om, sizeof om);
        memcpy(kj_b.contents, kj, sizeof kj);
        for (int r = 0; r < 2; r++) {
            const uint32_t B = Bs[r];
            id<MTLBuffer> tp_b = alloc_sh(dev, B * 4u), pr_b = alloc_sh(dev, B * 4u);
            id<MTLBuffer> zf_b = alloc_sh(dev, B * C * 4u);
            float *tpp = tp_b.contents, *prp = pr_b.contents, *zfp = zf_b.contents;
            for (uint32_t b = 0u; b < B; b++) {
                tpp[b] = 240.0f + 60.0f * (float)(b % 16u);
                prp[b] = 1.5e6f + 1.0e6f * (float)(b % 8u);
                float zs = 0.0f;
                for (uint32_t i = 0u; i < C; i++) {
                    zfp[(size_t)b * C + i] = 0.1f + 0.05f * (float)((b + i) % 7u);
                    zs += zfp[(size_t)b * C + i];
                }
                for (uint32_t i = 0u; i < C; i++) zfp[(size_t)b * C + i] /= zs;
            }
            bm_thermo_vle_params vp = {.batch = B, .n_comp = C,
                                       .eos = BM_THERMO_EOS_PR, .max_iters = 100u,
                                       .tol = 1e-5f};
            id<MTLBuffer> be_b = alloc_sh(dev, B * 4u), x_b = alloc_sh(dev, B * C * 4u);
            id<MTLBuffer> y_b = alloc_sh(dev, B * C * 4u);
            bm_thermo_info ia = {0}, ir = {0};
            CHECK(bm_gpu_thermo_vle_flash_f32(
                      c_auto, mk_buf(tc_b, 0), mk_buf(pc_b, 0), mk_buf(om_b, 0),
                      mk_buf(kj_b, 0), mk_buf(tp_b, 0), mk_buf(pr_b, 0),
                      mk_buf(zf_b, 0), mk_buf(be_b, 0), mk_buf(x_b, 0),
                      mk_buf(y_b, 0), null_buf(), null_buf(), null_buf(),
                      &vp, &ia) == BM_OK);
            check_auto_route(lbl[r], &ia, B, want_gpu[r]);
            id<MTLBuffer> be_r = alloc_sh(dev, B * 4u), x_r = alloc_sh(dev, B * C * 4u);
            id<MTLBuffer> y_r = alloc_sh(dev, B * C * 4u);
            CHECK(bm_gpu_thermo_vle_flash_f32(
                      want_gpu[r] ? c_gpu : c_cpu, mk_buf(tc_b, 0), mk_buf(pc_b, 0),
                      mk_buf(om_b, 0), mk_buf(kj_b, 0), mk_buf(tp_b, 0),
                      mk_buf(pr_b, 0), mk_buf(zf_b, 0), mk_buf(be_r, 0),
                      mk_buf(x_r, 0), mk_buf(y_r, 0), null_buf(), null_buf(),
                      null_buf(), &vp, &ir) == BM_OK);
            check_auto_output(lbl[r], x_b.contents, x_r.contents, B * C * 4u);
            check_auto_output(lbl[r], be_b.contents, be_r.contents, B * 4u);
        }
    }

    // 3. Stiff 0D reactor: K=9, n_sub=8. Its cut is the pre-existing
    //    batch * n_sub >= 512, kept as is because the two arms disagree on
    //    compositions outside the range the engine documents; this pins that
    //    the cut did not move with the other four.
    {
        const uint32_t Bs[2] = {32u, 512u};
        const int want_gpu[2] = {0, 1};
        const char *lbl[2] = {"reactor small", "reactor large"};
        for (int r = 0; r < 2; r++) {
            const uint32_t B = Bs[r];
            id<MTLBuffer> tp_b = alloc_sh(dev, B * 4u), pr_b = alloc_sh(dev, B * 4u);
            id<MTLBuffer> ym_b = alloc_sh(dev, B * K * 4u);
            float *tpp = tp_b.contents, *prp = pr_b.contents, *ymp = ym_b.contents;
            for (uint32_t b = 0u; b < B; b++) {
                tpp[b] = 1150.0f + 10.0f * (float)(b % 32u);
                prp[b] = 101325.0f * (1.0f + 0.05f * (float)(b % 6u));
                float ys = 0.0f;
                for (uint32_t k = 0u; k < K; k++) {
                    ymp[(size_t)b * K + k] = 0.05f + 0.01f * (float)((b + k) % 9u);
                    ys += ymp[(size_t)b * K + k];
                }
                for (uint32_t k = 0u; k < K; k++) ymp[(size_t)b * K + k] /= ys;
            }
            bm_thermo_reactor_params rp = {.batch = B, .n_species = K, .n_rxns = R,
                                           .n_sub = 8u,
                                           .mode = BM_THERMO_REACTOR_CONST_P,
                                           .dt = 1e-4f, .p_ref = 101325.0f};
            id<MTLBuffer> to_b = alloc_sh(dev, B * 4u), po_b = alloc_sh(dev, B * 4u);
            id<MTLBuffer> yo_b = alloc_sh(dev, B * K * 4u), he_b = alloc_sh(dev, B * 4u);
            bm_thermo_info ia = {0}, ir = {0};
            CHECK(bm_gpu_thermo_reactor_f32(
                      c_auto, mk_buf(n7_b, 0), mk_buf(mw_b, 0), mk_buf(nf_b, 0),
                      mk_buf(nr_b, 0), mk_buf(ar_b, 0), mk_buf(rt_b, 0),
                      mk_buf(tb_b, 0), mk_buf(al_b, 0), mk_buf(tr_b, 0),
                      mk_buf(tp_b, 0), mk_buf(pr_b, 0), mk_buf(ym_b, 0),
                      mk_buf(to_b, 0), mk_buf(po_b, 0), mk_buf(yo_b, 0),
                      mk_buf(he_b, 0), &rp, &ia) == BM_OK);
            check_auto_route(lbl[r], &ia, B, want_gpu[r]);
            id<MTLBuffer> to_r = alloc_sh(dev, B * 4u), po_r = alloc_sh(dev, B * 4u);
            id<MTLBuffer> yo_r = alloc_sh(dev, B * K * 4u), he_r = alloc_sh(dev, B * 4u);
            CHECK(bm_gpu_thermo_reactor_f32(
                      want_gpu[r] ? c_gpu : c_cpu, mk_buf(n7_b, 0), mk_buf(mw_b, 0),
                      mk_buf(nf_b, 0), mk_buf(nr_b, 0), mk_buf(ar_b, 0),
                      mk_buf(rt_b, 0), mk_buf(tb_b, 0), mk_buf(al_b, 0),
                      mk_buf(tr_b, 0), mk_buf(tp_b, 0), mk_buf(pr_b, 0),
                      mk_buf(ym_b, 0), mk_buf(to_r, 0), mk_buf(po_r, 0),
                      mk_buf(yo_r, 0), mk_buf(he_r, 0), &rp, &ir) == BM_OK);
            check_auto_output(lbl[r], yo_b.contents, yo_r.contents, B * K * 4u);
            check_auto_output(lbl[r], to_b.contents, to_r.contents, B * 4u);
        }
    }

    // 4. Transport: work is batch * K * K. K=9 stays on the CPU, K=20 at
    //    batch 1024 (work 409600) goes to the GPU.
    {
        const uint32_t BK[2] = {64u, 1024u};
        const uint32_t KB[2] = {9u, 20u};
        const int want_gpu[2] = {0, 1};
        const char *lbl[2] = {"transport small", "transport large"};
        for (int r = 0; r < 2; r++) {
            const uint32_t B = BK[r], Kt = KB[r];
            id<MTLBuffer> mw_t = alloc_sh(dev, Kt * 4u), sg_t = alloc_sh(dev, Kt * 4u);
            id<MTLBuffer> ep_t = alloc_sh(dev, Kt * 4u), cp_t = alloc_sh(dev, Kt * 4u);
            float *mwp = mw_t.contents, *sgp = sg_t.contents;
            float *epp = ep_t.contents, *cpp = cp_t.contents;
            for (uint32_t k = 0u; k < Kt; k++) {
                mwp[k] = 0.002f + 0.001f * (float)(k % 9u);
                sgp[k] = 2.8f + 0.1f * (float)(k % 5u);
                epp[k] = 60.0f + 20.0f * (float)(k % 7u);
                cpp[k] = 3.5f + 0.05f * (float)(k % 4u);
            }
            id<MTLBuffer> tp_t = alloc_sh(dev, B * 4u), pr_t = alloc_sh(dev, B * 4u);
            id<MTLBuffer> xm_t = alloc_sh(dev, B * Kt * 4u);
            id<MTLBuffer> gx_t = alloc_sh(dev, B * Kt * 4u);
            float *tpp = tp_t.contents, *prp = pr_t.contents;
            float *xmp = xm_t.contents, *gxp = gx_t.contents;
            for (uint32_t b = 0u; b < B; b++) {
                tpp[b] = 350.0f + 20.0f * (float)(b % 16u);
                prp[b] = 8e4f + 1e4f * (float)(b % 8u);
                float xs = 0.0f;
                for (uint32_t k = 0u; k < Kt; k++) {
                    xmp[(size_t)b * Kt + k] = 0.05f + 0.01f * (float)((b + k) % 11u);
                    gxp[(size_t)b * Kt + k] = -0.3f + 0.05f * (float)((b * k) % 13u);
                    xs += xmp[(size_t)b * Kt + k];
                }
                for (uint32_t k = 0u; k < Kt; k++) xmp[(size_t)b * Kt + k] /= xs;
            }
            bm_thermo_transport_params tpar = {.batch = B, .n_species = Kt,
                                              .cond_rule = BM_THERMO_COND_MATHUR};
            id<MTLBuffer> mu_b = alloc_sh(dev, B * 4u), lm_b = alloc_sh(dev, B * 4u);
            id<MTLBuffer> dk_b = alloc_sh(dev, B * Kt * 4u);
            bm_thermo_info ia = {0}, ir = {0};
            CHECK(bm_gpu_thermo_transport_f32(
                      c_auto, mk_buf(mw_t, 0), mk_buf(sg_t, 0), mk_buf(ep_t, 0),
                      mk_buf(cp_t, 0), mk_buf(tp_t, 0), mk_buf(pr_t, 0),
                      mk_buf(xm_t, 0), mk_buf(gx_t, 0), mk_buf(mu_b, 0),
                      mk_buf(lm_b, 0), mk_buf(dk_b, 0), null_buf(), null_buf(),
                      &tpar, &ia) == BM_OK);
            check_auto_route(lbl[r], &ia, B, want_gpu[r]);
            id<MTLBuffer> mu_r = alloc_sh(dev, B * 4u), lm_r = alloc_sh(dev, B * 4u);
            id<MTLBuffer> dk_r = alloc_sh(dev, B * Kt * 4u);
            CHECK(bm_gpu_thermo_transport_f32(
                      want_gpu[r] ? c_gpu : c_cpu, mk_buf(mw_t, 0), mk_buf(sg_t, 0),
                      mk_buf(ep_t, 0), mk_buf(cp_t, 0), mk_buf(tp_t, 0),
                      mk_buf(pr_t, 0), mk_buf(xm_t, 0), mk_buf(gx_t, 0),
                      mk_buf(mu_r, 0), mk_buf(lm_r, 0), mk_buf(dk_r, 0),
                      null_buf(), null_buf(), &tpar, &ir) == BM_OK);
            check_auto_output(lbl[r], mu_b.contents, mu_r.contents, B * 4u);
            check_auto_output(lbl[r], lm_b.contents, lm_r.contents, B * 4u);
            check_auto_output(lbl[r], dk_b.contents, dk_r.contents, B * Kt * 4u);
        }
    }

    // 5. Chemical rates: K=9, R=10. Work is batch * R.
    {
        const uint32_t Bs[2] = {64u, 8192u};
        const int want_gpu[2] = {0, 1};
        const char *lbl[2] = {"chem small", "chem large"};
        for (int r = 0; r < 2; r++) {
            const uint32_t B = Bs[r];
            id<MTLBuffer> tp_b = alloc_sh(dev, B * 4u), pr_b = alloc_sh(dev, B * 4u);
            id<MTLBuffer> ym_b = alloc_sh(dev, B * K * 4u);
            float *tpp = tp_b.contents, *prp = pr_b.contents, *ymp = ym_b.contents;
            for (uint32_t b = 0u; b < B; b++) {
                tpp[b] = 900.0f + 20.0f * (float)(b % 16u);
                prp[b] = 5e4f + 1e4f * (float)(b % 5u);
                float ys = 0.0f;
                for (uint32_t k = 0u; k < K; k++) {
                    ymp[(size_t)b * K + k] = 0.05f + 0.01f * (float)((b + k) % 9u);
                    ys += ymp[(size_t)b * K + k];
                }
                for (uint32_t k = 0u; k < K; k++) ymp[(size_t)b * K + k] /= ys;
            }
            bm_thermo_chem_params cp2 = {.batch = B, .n_species = K, .n_rxns = R,
                                         .p_ref = 101325.0f};
            id<MTLBuffer> wd_b = alloc_sh(dev, B * K * 4u);
            bm_thermo_info ia = {0}, ir = {0};
            CHECK(bm_gpu_thermo_chem_rates_f32(
                      c_auto, mk_buf(n7_b, 0), mk_buf(mw_b, 0), mk_buf(nf_b, 0),
                      mk_buf(nr_b, 0), mk_buf(ar_b, 0), mk_buf(rt_b, 0),
                      mk_buf(tb_b, 0), mk_buf(al_b, 0), mk_buf(tr_b, 0),
                      mk_buf(tp_b, 0), mk_buf(pr_b, 0), mk_buf(ym_b, 0),
                      mk_buf(wd_b, 0), null_buf(), null_buf(), null_buf(),
                      null_buf(), null_buf(), &cp2, &ia) == BM_OK);
            check_auto_route(lbl[r], &ia, B, want_gpu[r]);
            id<MTLBuffer> wd_r = alloc_sh(dev, B * K * 4u);
            CHECK(bm_gpu_thermo_chem_rates_f32(
                      want_gpu[r] ? c_gpu : c_cpu, mk_buf(n7_b, 0), mk_buf(mw_b, 0),
                      mk_buf(nf_b, 0), mk_buf(nr_b, 0), mk_buf(ar_b, 0),
                      mk_buf(rt_b, 0), mk_buf(tb_b, 0), mk_buf(al_b, 0),
                      mk_buf(tr_b, 0), mk_buf(tp_b, 0), mk_buf(pr_b, 0),
                      mk_buf(ym_b, 0), mk_buf(wd_r, 0), null_buf(), null_buf(),
                      null_buf(), null_buf(), null_buf(), &cp2, &ir) == BM_OK);
            check_auto_output(lbl[r], wd_b.contents, wd_r.contents, B * K * 4u);
        }
    }

    bm_gpu_thermo_free(c_auto);
    bm_gpu_thermo_free(c_cpu);
    bm_gpu_thermo_free(c_gpu);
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
            CHECK(q != nil);
            test_hw_parity_all_six(dev, q);
            test_hw_private_matrix(dev, q);
            test_hw_single_cb_off4_and_inflight(dev, q);
            test_hw_hetero_splits_and_recal(dev, q);
            test_hw_concurrency(dev, q);
            test_hw_audit_hardening(dev, q);
            test_hw_auto_routes(dev, q);
        } else {
            test_param_checks();
            test_cpu_vle();
            test_cpu_chem_rates();
            test_cpu_reactor();
            test_cpu_transport();
            test_cpu_gibbs();
            test_cpu_radiosity();
            test_cpu_concurrency();
            test_cpu_audit_hardening();
        }
    }
    if (g_failures > 0) {
        fprintf(stderr, "test_thermo: %d failure(s)\n", g_failures);
        return 1;
    }
    return 0;
}
