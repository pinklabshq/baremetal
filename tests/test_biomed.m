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

#include <baremetal/biomed.h>

#define BIO_T_PI 3.14159265358979323846264338327950288

static int g_failures = 0;

#define CHECK(cond)                                                          \
    do {                                                                     \
        if (!(cond)) {                                                       \
            fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);  \
            g_failures++;                                                    \
        }                                                                    \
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

// Helper: populate a realistic adult human 8-compartment PBPK patient row [24]
static void fill_human_pbpk(float *row, float *dose, double scale)
{
    row[0] = (float)(1.5 * scale);   // V_art (L)
    row[1] = (float)(3.5 * scale);   // V_ven (L)
    row[2] = (float)(1.8 * scale);   // V_liv (L)
    row[3] = (float)(0.31 * scale);  // V_kid (L)
    row[4] = (float)(0.54 * scale);  // V_lun (L)
    row[5] = (float)(14.5 * scale);  // V_adi (L)
    row[6] = (float)(42.0 * scale);  // V_rob (L)
    row[7] = (float)(90.0 * scale);  // Q_liv (L/h)
    row[8] = (float)(72.0 * scale);  // Q_kid (L/h)
    row[9] = (float)(18.0 * scale);  // Q_adi (L/h)
    row[10] = (float)(150.0 * scale);// Q_rob (L/h)
    row[11] = 2.0f;                  // Kp_liv
    row[12] = 1.5f;                  // Kp_kid
    row[13] = 1.2f;                  // Kp_lun
    row[14] = 3.0f;                  // Kp_adi
    row[15] = 1.0f;                  // Kp_rob
    row[16] = 1.2f;                  // ka (1/h)
    row[17] = 12.0f;                 // cl_lin (L/h)
    row[18] = 25.0f;                 // vmax (mg/h)
    row[19] = 5.0f;                  // km (mg/L)
    row[20] = 6.0f;                  // cl_ren (L/h)
    row[21] = 0.8f;                  // ke0 (1/h)
    row[22] = 2.5f;                  // ec50 (mg/L)
    row[23] = 1.5f;                  // hill_gamma
    dose[0] = 50.0f;                 // iv_bolus (mg)
    dose[1] = 100.0f;                // oral_dose (mg)
    dose[2] = 5.0f;                  // iv_rate (mg/h)
    dose[3] = 100.0f;                // e_max
}

// Helper: populate standard musculoskeletal Hill muscle parameters [M, 8]
static void fill_muscles(float *m_arr, uint32_t M, uint64_t *seed)
{
    for (uint32_t m = 0u; m < M; m++) {
        float *mp = m_arr + (size_t)m * 8u;
        mp[0] = (float)(600.0 + 1200.0 * rng_u01(seed)); // F0_max (N)
        mp[1] = (float)(0.06 + 0.12 * rng_u01(seed));    // l_opt (m)
        mp[2] = 10.0f;                                   // v_max (l_opt/s)
        mp[3] = (float)(0.05 + 0.30 * rng_u01(seed));    // alpha0 (rad)
        mp[4] = 0.45f;                                   // w_fl
        mp[5] = 1.5f;                                    // f_ecc
        mp[6] = 4.0f;                                    // k_pe
        mp[7] = 0.6f;                                    // eps_0m
    }
}

// ---------------------------------------------------------------------------
// 1. Parameter & Data Validation (NONFINITE > RANGE > ARG)
// ---------------------------------------------------------------------------

static void test_validation(void)
{
    // Cardiac
    bm_biomed_cardiac_params cp =
        bm_biomed_cardiac_params_default(16u, 16u, 1u, 10u, 0.1f, 0.02f);
    CHECK(bm_biomed_cardiac_params_check(&cp) == BM_OK);
    CHECK(bm_biomed_cardiac_params_check(NULL) == BM_ERR_ARG);
    cp.flags = 1u;
    CHECK(bm_biomed_cardiac_params_check(&cp) == BM_ERR_ARG);
    cp.flags = 0u;
    cp.threads = BM_BIOMED_MAX_THREADS + 1u;
    CHECK(bm_biomed_cardiac_params_check(&cp) == BM_ERR_ARG);
    cp.threads = 0u;
    cp.nx = 2u;
    cp.dt = NAN;
    CHECK(bm_biomed_cardiac_params_check(&cp) == BM_ERR_NONFINITE);
    cp.dt = 0.02f;
    CHECK(bm_biomed_cardiac_params_check(&cp) == BM_ERR_RANGE);
    cp.nx = 16u;
    cp.dx = 1e-25f; // 1/(dx*dx) overflows float32
    CHECK(bm_biomed_cardiac_params_check(&cp) == BM_ERR_RANGE);

    // Hemodyn
    bm_biomed_hemodyn_params hp =
        bm_biomed_hemodyn_params_default(8u, 32u, 16u, 0.01f, 1e-4f);
    CHECK(bm_biomed_hemodyn_params_check(&hp) == BM_OK);
    CHECK(bm_biomed_hemodyn_params_check(NULL) == BM_ERR_ARG);
    hp.n_cells = 4u;
    hp.rho = INFINITY;
    CHECK(bm_biomed_hemodyn_params_check(&hp) == BM_ERR_NONFINITE);
    hp.rho = 1060.0f;
    CHECK(bm_biomed_hemodyn_params_check(&hp) == BM_ERR_RANGE);

    // HGO
    bm_biomed_hgo_params hgo = bm_biomed_hgo_params_default(16u);
    CHECK(bm_biomed_hgo_params_check(&hgo) == BM_OK);
    hgo.k2 = 0.0f;
    hgo.mu = -INFINITY;
    CHECK(bm_biomed_hgo_params_check(&hgo) == BM_ERR_NONFINITE);
    hgo.mu = 1000.0f;
    CHECK(bm_biomed_hgo_params_check(&hgo) == BM_ERR_RANGE);
    hgo.k2 = 1.0f;
    hgo.a04[0] = 0.0f;
    hgo.a04[1] = 0.0f;
    hgo.a04[2] = 0.0f;
    CHECK(bm_biomed_hgo_params_check(&hgo) == BM_ERR_RANGE);

    // PBPK
    bm_biomed_pbpk_params pb = bm_biomed_pbpk_params_default(8u, 32u, 0.05f);
    CHECK(bm_biomed_pbpk_params_check(&pb) == BM_OK);
    pb.n_steps = 0u;
    pb.e0 = NAN;
    CHECK(bm_biomed_pbpk_params_check(&pb) == BM_ERR_NONFINITE);
    pb.e0 = 0.0f;
    CHECK(bm_biomed_pbpk_params_check(&pb) == BM_ERR_RANGE);

    // Muscle
    bm_biomed_muscle_params mp = bm_biomed_muscle_params_default(8u, 12u, 4u);
    CHECK(bm_biomed_muscle_params_check(&mp) == BM_OK);
    mp.n_dofs = 16u; // > n_muscles
    mp.tol = NAN;
    CHECK(bm_biomed_muscle_params_check(&mp) == BM_ERR_NONFINITE);
    mp.tol = 1e-5f;
    CHECK(bm_biomed_muscle_params_check(&mp) == BM_ERR_RANGE);

    // Bioheat
    bm_biomed_bioheat_params bh =
        bm_biomed_bioheat_params_default(8u, 8u, 8u, 4u, 0.002f, 0.1f);
    CHECK(bm_biomed_bioheat_params_check(&bh) == BM_OK);
    bh.nx = 2u;
    bh.rho_c = NAN;
    CHECK(bm_biomed_bioheat_params_check(&bh) == BM_ERR_NONFINITE);
    bh.rho_c = 3.6e6f;
    CHECK(bm_biomed_bioheat_params_check(&bh) == BM_ERR_RANGE);

    // Data-level NONFINITE > RANGE & overlap checks
    float hgo_f[18] = {
        -1.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 0.0f, 1.0f, // det < 0
        1.0f,  0.0f, 0.0f, 0.0f, NAN,  0.0f, 0.0f, 0.0f, 1.0f, // NaN
    };
    float hgo_psi[2], hgo_sig[12];
    bm_biomed_hgo_params hgo2 = bm_biomed_hgo_params_default(2u);
    CHECK(bm_cpu_biomed_hgo_f32(hgo_f, NULL, hgo_psi, hgo_sig, NULL, NULL, NULL,
                                &hgo2, NULL) == BM_ERR_NONFINITE);
    hgo_f[13] = 1.0f;
    CHECK(bm_cpu_biomed_hgo_f32(hgo_f, NULL, hgo_psi, hgo_sig, NULL, NULL, NULL,
                                &hgo2, NULL) == BM_ERR_RANGE);
    CHECK(bm_cpu_biomed_hgo_f32(hgo_sig, NULL, hgo_psi, hgo_sig, NULL, NULL,
                                NULL, &hgo2, NULL) == BM_ERR_ARG);
}

// ---------------------------------------------------------------------------
// 2. Pillar 1 Proofs: Cardiac Resting Equilibrium, Anisotropic CV, APD90
// ---------------------------------------------------------------------------

static void test_cardiac_proofs(void)
{
    // (a) Exact resting equilibrium stability V = 0, w = 0 -> 0.0 exactly
    {
        const uint32_t nx = 24u, ny = 24u, N = nx * ny;
        float *v0 = (float *)calloc(N, sizeof(float));
        float *w0 = (float *)calloc(N, sizeof(float));
        float *vo = (float *)malloc(N * sizeof(float));
        float *wo = (float *)malloc(N * sizeof(float));
        float *act = (float *)malloc(N * sizeof(float));
        float *apd = (float *)malloc(N * sizeof(float));
        bm_biomed_cardiac_params cp =
            bm_biomed_cardiac_params_default(nx, ny, 1u, 100u, 0.1f, 0.02f);
        CHECK(bm_cpu_biomed_cardiac_f32(v0, w0, NULL, NULL, vo, wo, act, apd,
                                        &cp, NULL) == BM_OK);
        double max_v = 0.0, max_w = 0.0;
        for (uint32_t i = 0u; i < N; i++) {
            max_v = fmax(max_v, fabs((double)vo[i]));
            max_w = fmax(max_w, fabs((double)wo[i]));
            CHECK(act[i] == -1.0f);
            CHECK(apd[i] == 0.0f);
        }
        CHECK(max_v == 0.0 && max_w == 0.0);

        // Mitchell-Schaeffer exact resting state V = 0, w = 1
        cp.ionic_model = BM_BIOMED_IONIC_MITCHELL_SCHAEFFER;
        for (uint32_t i = 0u; i < N; i++) w0[i] = 1.0f;
        CHECK(bm_cpu_biomed_cardiac_f32(v0, w0, NULL, NULL, vo, wo, act, apd,
                                        &cp, NULL) == BM_OK);
        for (uint32_t i = 0u; i < N; i++) {
            CHECK(vo[i] == 0.0f && fabs((double)wo[i] - 1.0) == 0.0);
        }
        free(v0);
        free(w0);
        free(vo);
        free(wo);
        free(act);
        free(apd);
    }

    // (b) Exact anisotropic conduction velocity ratio c_par / c_perp == sqrt(D_par / D_perp)
    {
        const uint32_t nx = 96u, ny = 96u, N = nx * ny;
        float *v0 = (float *)calloc(N, sizeof(float));
        float *w0 = (float *)calloc(N, sizeof(float));
        float *stim = (float *)calloc(N, sizeof(float));
        float *vo = (float *)malloc(N * sizeof(float));
        float *wo = (float *)malloc(N * sizeof(float));
        float *act = (float *)malloc(N * sizeof(float));
        float *apd = (float *)malloc(N * sizeof(float));

        bm_biomed_cardiac_params cp =
            bm_biomed_cardiac_params_default(nx, ny, 1u, 4000u, 0.125f, 0.01f);
        cp.d_par = 0.36f;
        cp.d_perp = 0.09f; // exact ratio sqrt(4) = 2.0, resolved wavefront width
        cp.stim_start = 0.0f;
        cp.stim_end = 1.0f;

        // Planar wave along x (longitudinal)
        for (uint32_t y = 0u; y < ny; y++) {
            for (uint32_t x = 0u; x < 4u; x++) stim[y * nx + x] = 1.5f;
        }
        CHECK(bm_cpu_biomed_cardiac_f32(v0, w0, NULL, stim, vo, wo, act, apd,
                                        &cp, NULL) == BM_OK);
        uint32_t mid = ny / 2u;
        float tx1 = act[mid * nx + 24u];
        float tx2 = act[mid * nx + 72u];
        CHECK(tx1 > 0.0f && tx2 > tx1);
        double c_par = (double)(72u - 24u) * (double)cp.dx / (double)(tx2 - tx1);

        // Monotone activation along x and positive finite APD90
        for (uint32_t x = 10u; x < 72u; x++) {
            CHECK(act[mid * nx + x + 1u] >= act[mid * nx + x]);
        }
        CHECK(apd[mid * nx + 20u] > 5.0f && isfinite(apd[mid * nx + 20u]));

        // Planar wave along y (transverse)
        memset(stim, 0, N * sizeof(float));
        for (uint32_t y = 0u; y < 4u; y++) {
            for (uint32_t x = 0u; x < nx; x++) stim[y * nx + x] = 1.5f;
        }
        CHECK(bm_cpu_biomed_cardiac_f32(v0, w0, NULL, stim, vo, wo, act, apd,
                                        &cp, NULL) == BM_OK);
        float ty1 = act[16u * nx + mid];
        float ty2 = act[40u * nx + mid];
        CHECK(ty1 > 0.0f && ty2 > ty1);
        double c_perp =
            (double)(40u - 16u) * (double)cp.dy / (double)(ty2 - ty1);

        double ratio = c_par / c_perp;
        double exact_r = sqrt((double)cp.d_par / (double)cp.d_perp);
        CHECK(fabs(ratio - exact_r) / exact_r < 0.02);

        // 1T == 10T exact parity with curved 3D fibers
        const uint32_t dnx = 16u, dny = 16u, dnz = 8u, dN = dnx * dny * dnz;
        float *dv0 = (float *)calloc(dN, sizeof(float));
        float *dw0 = (float *)calloc(dN, sizeof(float));
        float *dfib = (float *)malloc(3u * dN * sizeof(float));
        float *dstim = (float *)calloc(dN, sizeof(float));
        float *dv1 = (float *)malloc(dN * sizeof(float));
        float *dw1 = (float *)malloc(dN * sizeof(float));
        float *dv10 = (float *)malloc(dN * sizeof(float));
        float *dw10 = (float *)malloc(dN * sizeof(float));
        for (uint32_t z = 0u; z < dnz; z++) {
            double ang = 0.5 * (double)z / (double)dnz;
            for (uint32_t y = 0u; y < dny; y++) {
                for (uint32_t x = 0u; x < dnx; x++) {
                    uint32_t i = (z * dny + y) * dnx + x;
                    dfib[i] = (float)cos(ang);
                    dfib[dN + i] = (float)sin(ang);
                    dfib[2u * dN + i] = 0.1f;
                    if (x < 3u && y < 3u && z < 3u) dstim[i] = 1.5f;
                }
            }
        }
        bm_biomed_cardiac_params c3 =
            bm_biomed_cardiac_params_default(dnx, dny, dnz, 30u, 0.1f, 0.015f);
        bm_biomed_info i1, i10;
        c3.threads = 1u;
        CHECK(bm_cpu_biomed_cardiac_f32(dv0, dw0, dfib, dstim, dv1, dw1, NULL,
                                        NULL, &c3, &i1) == BM_OK);
        c3.threads = 10u;
        CHECK(bm_cpu_biomed_cardiac_f32(dv0, dw0, dfib, dstim, dv10, dw10, NULL,
                                        NULL, &c3, &i10) == BM_OK);
        CHECK(max_abs_diff(dv1, dv10, dN) == 0.0);
        CHECK(max_abs_diff(dw1, dw10, dN) == 0.0);
        CHECK(i1.counts[3] == i10.counts[3] && i1.counts[3] > 0u);

        free(dv0); free(dw0); free(dfib); free(dstim);
        free(dv1); free(dw1); free(dv10); free(dw10);
        free(v0); free(w0); free(stim); free(vo); free(wo); free(act); free(apd);
    }
}

// ---------------------------------------------------------------------------
// 3. Pillar 2 Proofs: Quiescent State, Moens-Korteweg PWV, Windkessel, Mass
// ---------------------------------------------------------------------------

static void test_hemodyn_proofs(void)
{
    const float a0 = 3.14159265e-4f; // r = 1 cm
    const float beta = 1.0e6f;       // Pa / m -> c0 = sqrt(1e6/(2*1060)*sqrt(a0)) ~ 2.89 m/s
    const float r1 = 2.0e7f;
    const float r2 = 8.0e7f;
    const float cw = 1.0e-8f;
    const float p_out = 0.0f;

    // (a) Exact quiescent steady state A = A0, Q = 0
    {
        const uint32_t B = 4u, nc = 64u;
        float ves[32];
        for (uint32_t v = 0u; v < B; v++) {
            float *vp = ves + v * 8u;
            vp[0] = a0; vp[1] = beta; vp[2] = r1; vp[3] = r2;
            vp[4] = cw; vp[5] = p_out; vp[6] = 0.0f; vp[7] = 0.0f;
        }
        float *ai = (float *)malloc(B * nc * sizeof(float));
        float *qi = (float *)calloc(B * nc, sizeof(float));
        float *ao = (float *)malloc(B * nc * sizeof(float));
        float *qo = (float *)malloc(B * nc * sizeof(float));
        float *po = (float *)malloc(B * nc * sizeof(float));
        float pw_o[4], met[16];
        for (uint32_t i = 0u; i < B * nc; i++) ai[i] = a0;
        bm_biomed_hemodyn_params hp =
            bm_biomed_hemodyn_params_default(B, nc, 100u, 0.01f, 5e-4f);
        CHECK(bm_cpu_biomed_hemodyn_f32(ves, ai, qi, NULL, NULL, ao, qo, po,
                                        pw_o, met, &hp, NULL) == BM_OK);
        for (uint32_t i = 0u; i < B * nc; i++) {
            CHECK(ao[i] == a0 && qo[i] == 0.0f && po[i] == 0.0f);
        }
        for (uint32_t v = 0u; v < B; v++) {
            CHECK(pw_o[v] == 0.0f);
            CHECK(fabs((double)(met[v * 4u + 1u] - met[v * 4u + 0u])) == 0.0);
        }
        free(ai); free(qi); free(ao); free(qo); free(po);
    }

    // (b) Exact Moens-Korteweg small-amplitude pulse-wave velocity c0 to < 1%
    {
        const uint32_t nc = 512u, ns = 400u;
        const float dx = 0.005f, dt = 2e-4f;
        float ves[8] = {a0, beta, r1, r2, cw, p_out, 0.0f, 0.0f};
        float *ai = (float *)malloc(nc * sizeof(float));
        float *qi = (float *)malloc(nc * sizeof(float));
        float *ao = (float *)malloc(nc * sizeof(float));
        float *qo = (float *)malloc(nc * sizeof(float));
        float *po = (float *)malloc(nc * sizeof(float));
        double c0_exact = sqrt(((double)beta / (2.0 * 1060.0)) * sqrt((double)a0));
        double x_init = 120.0 * (double)dx;
        double sig = 0.04;
        // Pure right-going linear wave: dQ = c0 * dA
        for (uint32_t i = 0u; i < nc; i++) {
            double x = (double)i * (double)dx;
            double da = 1e-4 * (double)a0 *
                        exp(-0.5 * ((x - x_init) / sig) * ((x - x_init) / sig));
            ai[i] = (float)((double)a0 + da);
            qi[i] = (float)(c0_exact * da);
        }
        bm_biomed_hemodyn_params hp =
            bm_biomed_hemodyn_params_default(1u, nc, ns, dx, dt);
        hp.mu = 0.0f; // inviscid linear acoustic limit
        CHECK(bm_cpu_biomed_hemodyn_f32(ves, ai, qi, NULL, NULL, ao, qo, po,
                                        NULL, NULL, &hp, NULL) == BM_OK);
        // Find peak centroid of dA = ao - a0
        double num = 0.0, den = 0.0;
        for (uint32_t i = 0u; i < nc; i++) {
            double da = (double)ao[i] - (double)a0;
            if (da > 0.0) {
                num += ((double)i * (double)dx) * da;
                den += da;
            }
        }
        double x_final = num / den;
        double c_meas = (x_final - x_init) / ((double)ns * (double)dt);
        CHECK(fabs(c_meas - c0_exact) / c0_exact < 0.01);
        free(ai); free(qi); free(ao); free(qo); free(po);
    }

    // (c) Exact steady Windkessel mean pressure & global blood volume balance
    {
        const uint32_t B = 8u, nc = 32u, ns = 800u;
        const float q_bar = 8.0e-5f; // 80 mL/s
        const float p_out_s = 1000.0f;
        const double p_ss = (double)p_out_s + (double)q_bar * ((double)r1 + (double)r2);
        const double sq_a_ss = sqrt((double)a0) + p_ss / (double)beta;
        const float a_ss = (float)(sq_a_ss * sq_a_ss);
        const float pw_ss = (float)((double)p_out_s + (double)q_bar * (double)r2);

        float ves[64], pw_in[8], pw_o1[8], pw_o10[8], met1[32], met10[32];
        for (uint32_t v = 0u; v < B; v++) {
            float *vp = ves + v * 8u;
            vp[0] = a0; vp[1] = beta; vp[2] = r1; vp[3] = r2;
            vp[4] = cw; vp[5] = p_out_s; vp[6] = q_bar; vp[7] = 0.0f;
            pw_in[v] = pw_ss;
        }
        float *ai = (float *)malloc(B * nc * sizeof(float));
        float *qi = (float *)malloc(B * nc * sizeof(float));
        float *ao1 = (float *)malloc(B * nc * sizeof(float));
        float *qo1 = (float *)malloc(B * nc * sizeof(float));
        float *po1 = (float *)malloc(B * nc * sizeof(float));
        float *ao10 = (float *)malloc(B * nc * sizeof(float));
        float *qo10 = (float *)malloc(B * nc * sizeof(float));
        float *po10 = (float *)malloc(B * nc * sizeof(float));
        for (uint32_t i = 0u; i < B * nc; i++) {
            ai[i] = a_ss;
            qi[i] = q_bar;
        }
        bm_biomed_hemodyn_params hp =
            bm_biomed_hemodyn_params_default(B, nc, ns, 0.01f, 5e-4f);
        hp.mu = 0.0f;
        hp.threads = 1u;
        CHECK(bm_cpu_biomed_hemodyn_f32(ves, ai, qi, pw_in, NULL, ao1, qo1, po1,
                                        pw_o1, met1, &hp, NULL) == BM_OK);
        hp.threads = 10u;
        CHECK(bm_cpu_biomed_hemodyn_f32(ves, ai, qi, pw_in, NULL, ao10, qo10,
                                        po10, pw_o10, met10, &hp, NULL) ==
              BM_OK);
        CHECK(max_abs_diff(ao1, ao10, B * nc) == 0.0);
        CHECK(max_abs_diff(po1, po10, B * nc) == 0.0);
        for (uint32_t v = 0u; v < B; v++) {
            CHECK(fabs((double)met1[v * 4u + 3u] - p_ss) / p_ss < 1e-4);
            double v_bal = fabs(((double)met1[v * 4u + 1u] - (double)met1[v * 4u + 0u]) -
                                (double)met1[v * 4u + 2u]);
            CHECK(v_bal / (double)met1[v * 4u + 0u] < 1e-6);
        }

        // Pulsatile inflow global volume balance
        for (uint32_t v = 0u; v < B; v++) ves[v * 8u + 7u] = 2.0e-4f;
        hp.mu = 0.004f;
        hp.n_steps = 200u;
        CHECK(bm_cpu_biomed_hemodyn_f32(ves, ai, qi, pw_in, NULL, ao1, qo1, po1,
                                        pw_o1, met1, &hp, NULL) == BM_OK);
        for (uint32_t v = 0u; v < B; v++) {
            double v_bal = fabs(((double)met1[v * 4u + 1u] - (double)met1[v * 4u + 0u]) -
                                (double)met1[v * 4u + 2u]);
            CHECK(v_bal / (double)met1[v * 4u + 0u] < 1e-5);
        }
        free(ai); free(qi); free(ao1); free(qo1); free(po1);
        free(ao10); free(qo10); free(po10);
    }
}

// ---------------------------------------------------------------------------
// 4. Pillar 3 Proofs: HGO Reference, Objectivity, Tension-Only, Central FD
// ---------------------------------------------------------------------------

static void test_hgo_proofs(void)
{
    bm_biomed_hgo_params hp = bm_biomed_hgo_params_default(1u);

    // (a) Exact stress-free reference F = I
    float fid[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
    float psi0 = 99.0f, sig0[6], pk1_0[9], pk2_0[6], tan0[36];
    CHECK(bm_cpu_biomed_hgo_f32(fid, NULL, &psi0, sig0, pk1_0, pk2_0, tan0, &hp,
                                NULL) == BM_OK);
    CHECK(fabs((double)psi0) < 1e-12);
    for (int i = 0; i < 6; i++) {
        CHECK(fabs((double)sig0[i]) < 1e-6);
        CHECK(fabs((double)pk2_0[i]) < 1e-6);
    }
    for (int i = 0; i < 9; i++) CHECK(fabs((double)pk1_0[i]) < 1e-6);
    for (int r = 0; r < 6; r++) {
        for (int c = 0; c < 6; c++) {
            CHECK(fabs((double)tan0[r * 6 + c] - (double)tan0[c * 6 + r]) <
                  1e-5);
        }
    }

    // (b) Exact frame indifference / objectivity: sigma(Q F) == Q sigma(F) Q^T
    float f_base[9] = {1.25f, 0.12f, -0.05f, 0.08f, 1.15f, 0.09f, -0.04f,
                       0.06f, 0.85f};
    // Construct arbitrary Q in SO(3) via Rodrigues rotation
    double ax[3] = {0.36, -0.48, 0.80};
    double th = 1.13;
    double ct = cos(th), st = sin(th), omc = 1.0 - ct;
    double Q[3][3] = {
        {ct + ax[0] * ax[0] * omc, ax[0] * ax[1] * omc - ax[2] * st,
         ax[0] * ax[2] * omc + ax[1] * st},
        {ax[1] * ax[0] * omc + ax[2] * st, ct + ax[1] * ax[1] * omc,
         ax[1] * ax[2] * omc - ax[0] * st},
        {ax[2] * ax[0] * omc - ax[1] * st, ax[2] * ax[1] * omc + ax[0] * st,
         ct + ax[2] * ax[2] * omc},
    };
    float f_rot[9];
    for (int r = 0; r < 3; r++) {
        for (int c = 0; c < 3; c++) {
            double v = 0.0;
            for (int k = 0; k < 3; k++) v += Q[r][k] * (double)f_base[k * 3 + c];
            f_rot[r * 3 + c] = (float)v;
        }
    }
    float psi_a, sig_a[6], pk2_a[6], tan_a[36];
    float psi_b, sig_b[6], pk2_b[6], tan_b[36];
    CHECK(bm_cpu_biomed_hgo_f32(f_base, NULL, &psi_a, sig_a, NULL, pk2_a, tan_a,
                                &hp, NULL) == BM_OK);
    CHECK(bm_cpu_biomed_hgo_f32(f_rot, NULL, &psi_b, sig_b, NULL, pk2_b, tan_b,
                                &hp, NULL) == BM_OK);
    CHECK(fabs((double)psi_a - (double)psi_b) / (fabs((double)psi_a) + 1.0) <
          1e-5);
    CHECK(rel_l2_diff(pk2_a, pk2_b, 6u) < 1e-5);
    CHECK(rel_l2_diff(tan_a, tan_b, 36u) < 1e-5);
    double Sa[3][3] = {
        {sig_a[0], sig_a[3], sig_a[4]},
        {sig_a[3], sig_a[1], sig_a[5]},
        {sig_a[4], sig_a[5], sig_a[2]},
    };
    double qsqt[3][3];
    for (int r = 0; r < 3; r++) {
        for (int c = 0; c < 3; c++) {
            double v = 0.0;
            for (int k = 0; k < 3; k++) {
                for (int l = 0; l < 3; l++) v += Q[r][k] * Sa[k][l] * Q[c][l];
            }
            qsqt[r][c] = v;
        }
    }
    float sig_exp[6] = {(float)qsqt[0][0], (float)qsqt[1][1], (float)qsqt[2][2],
                        (float)qsqt[0][1], (float)qsqt[0][2], (float)qsqt[1][2]};
    CHECK(rel_l2_diff(sig_b, sig_exp, 6u) < 1e-5);

    // (c) Exact tension-only fiber switch: compression E_i <= 0 -> Neo-Hookean
    float f_comp[9] = {0.85f, 0.02f, 0.0f, -0.01f, 0.88f, 0.0f, 0.0f, 0.0f, 0.90f};
    bm_biomed_hgo_params hp_iso = hp;
    hp_iso.k1 = 0.0f;
    float psi_c, sig_c[6], tan_c[36], psi_i, sig_i[6], tan_i[36];
    CHECK(bm_cpu_biomed_hgo_f32(f_comp, NULL, &psi_c, sig_c, NULL, NULL, tan_c,
                                &hp, NULL) == BM_OK);
    CHECK(bm_cpu_biomed_hgo_f32(f_comp, NULL, &psi_i, sig_i, NULL, NULL, tan_i,
                                &hp_iso, NULL) == BM_OK);
    CHECK(psi_c == psi_i);
    CHECK(max_abs_diff(sig_c, sig_i, 6u) == 0.0);
    CHECK(max_abs_diff(tan_c, tan_i, 36u) == 0.0);

    // (d) Central finite-difference verification: dPsi/dF == PK1 & dPK2/dE == C
    float psi_fd, sig_fd[6], pk1_fd[9], pk2_fd[6], tan_fd[36];
    CHECK(bm_cpu_biomed_hgo_f32(f_base, NULL, &psi_fd, sig_fd, pk1_fd, pk2_fd,
                                tan_fd, &hp, NULL) == BM_OK);
    const double eps_f = 1e-3;
    float pk1_num[9];
    for (int k = 0; k < 9; k++) {
        float fp[9], fm[9], pp_v, pm_v, s_tmp[6];
        memcpy(fp, f_base, sizeof fp);
        memcpy(fm, f_base, sizeof fm);
        fp[k] = (float)((double)f_base[k] + eps_f);
        fm[k] = (float)((double)f_base[k] - eps_f);
        CHECK(bm_cpu_biomed_hgo_f32(fp, NULL, &pp_v, s_tmp, NULL, NULL, NULL,
                                    &hp, NULL) == BM_OK);
        CHECK(bm_cpu_biomed_hgo_f32(fm, NULL, &pm_v, s_tmp, NULL, NULL, NULL,
                                    &hp, NULL) == BM_OK);
        pk1_num[k] = (float)(((double)pp_v - (double)pm_v) /
                             ((double)fp[k] - (double)fm[k]));
    }
    CHECK(rel_l2_diff(pk1_fd, pk1_num, 9u) < 1e-4);

    // Verify dPK2 / dE == C_voigt via symmetric perturbations of C = F^T F
    // Perturb symmetric F = U (so C = U^2, dC = U dU + dU U): use diagonal
    // F = diag(1.25, 1.15, 0.90) where dE_ab = F_aa dF_ab (symmetric) is exact!
    float f_diag[9] = {1.25f, 0, 0, 0, 1.15f, 0, 0, 0, 0.92f};
    float p_d, s_d[6], pk2_d[6], tan_d[36];
    CHECK(bm_cpu_biomed_hgo_f32(f_diag, NULL, &p_d, s_d, NULL, pk2_d, tan_d,
                                &hp, NULL) == BM_OK);
    const int vi[6] = {0, 1, 2, 0, 0, 1};
    const int vj[6] = {0, 1, 2, 1, 2, 2};
    float tan_num[36];
    for (int col = 0; col < 6; col++) {
        int ri = vi[col], cj = vj[col];
        // Perturb C_{ri,cj} by +eps (via F -> F_p with F_p^T F_p = C + dC):
        // for diagonal F = diag(d0, d1, d2), adding dF[ri,cj] = eps / (2*F_rr)
        // when ri == cj gives dE_rr = eps; when ri != cj, setting
        // dF[ri,cj] = dF[cj,ri] = eps / (F_rr + F_cc) gives d(2*E_rc) = dC_rc = eps!
        double eps_e = 1e-3;
        float fp[9], fm[9], pp_v, pm_v, sc_t[6], sp2[6], sm2[6];
        memcpy(fp, f_diag, sizeof fp);
        memcpy(fm, f_diag, sizeof fm);
        double d_eff;
        if (ri == cj) {
            double df = eps_e / (double)f_diag[ri * 3 + ri];
            fp[ri * 3 + ri] = (float)((double)f_diag[ri * 3 + ri] + df);
            fm[ri * 3 + ri] = (float)((double)f_diag[ri * 3 + ri] - df);
            double cp = (double)fp[ri * 3 + ri] * (double)fp[ri * 3 + ri];
            double cm = (double)fm[ri * 3 + ri] * (double)fm[ri * 3 + ri];
            d_eff = 0.5 * (cp - cm); // dE_rr
        } else {
            double df =
                eps_e / ((double)f_diag[ri * 3 + ri] + (double)f_diag[cj * 3 + cj]);
            fp[ri * 3 + cj] = (float)df;
            fp[cj * 3 + ri] = (float)df;
            fm[ri * 3 + cj] = (float)(-df);
            fm[cj * 3 + ri] = (float)(-df);
            double c_p = (double)fp[ri * 3 + ri] * (double)fp[ri * 3 + cj] +
                         (double)fp[cj * 3 + ri] * (double)fp[cj * 3 + cj];
            double c_m = (double)fm[ri * 3 + ri] * (double)fm[ri * 3 + cj] +
                         (double)fm[cj * 3 + ri] * (double)fm[cj * 3 + cj];
            d_eff = c_p - c_m; // d(2*E_rc) = dC_rc
        }
        CHECK(bm_cpu_biomed_hgo_f32(fp, NULL, &pp_v, sc_t, NULL, sp2, NULL, &hp,
                                    NULL) == BM_OK);
        CHECK(bm_cpu_biomed_hgo_f32(fm, NULL, &pm_v, sc_t, NULL, sm2, NULL, &hp,
                                    NULL) == BM_OK);
        for (int row = 0; row < 6; row++) {
            tan_num[row * 6 + col] =
                (float)(((double)sp2[row] - (double)sm2[row]) / d_eff);
        }
    }
    CHECK(rel_l2_diff(tan_d, tan_num, 36u) < 1e-4);
}

// ---------------------------------------------------------------------------
// 5. Pillar 4 Proofs: Bateman Oral/IV, Mass Conservation, Positivity, Steady
// ---------------------------------------------------------------------------

static void test_pbpk_proofs(void)
{
    // (a) Exact analytical Bateman oral & IV bolus in single-compartment limit
    {
        float pt[48], ds[8], st_o[20], met_o[16];
        // Patient 0: Oral Bateman (Q = 0, Vmax = 0, V_liv = 10, Kp = 1, ka = 1.5, CL = 2.5 -> ke = 0.25)
        memset(pt, 0, sizeof pt);
        memset(ds, 0, sizeof ds);
        for (int b = 0; b < 2; b++) {
            float *r = pt + b * 24;
            for (int i = 0; i < 7; i++) r[i] = 10.0f;
            for (int i = 11; i < 16; i++) r[i] = 1.0f;
            r[16] = 1.5f;  // ka
            r[17] = 2.5f;  // cl_lin -> ke = 0.25
            r[19] = 1.0f;  // km
            r[22] = 1.0f;  // ec50
            r[23] = 1.0f;  // hill_gamma
        }
        ds[1] = 100.0f; // Patient 0: oral 100 mg
        float init_st[18];
        memset(init_st, 0, sizeof init_st);
        init_st[9 + 3] = 100.0f; // Patient 1: direct bolus into liver 100 mg

        const uint32_t ns = 400u;
        const float dt = 0.01f;
        const double T = (double)ns * (double)dt;
        bm_biomed_pbpk_params pp = bm_biomed_pbpk_params_default(2u, ns, dt);
        CHECK(bm_cpu_biomed_pbpk_f32(pt, ds, init_st, st_o, met_o, NULL, NULL,
                                     &pp, NULL) == BM_OK);
        double ka = 1.5, ke = 0.25, D0 = 100.0;
        double a_gut_ex = D0 * exp(-ka * T);
        double c_liv_oral_ex =
            (D0 / 10.0) * (ka / (ka - ke)) * (exp(-ke * T) - exp(-ka * T));
        double c_liv_iv_ex = (D0 / 10.0) * exp(-ke * T);
        CHECK(fabs((double)st_o[2] - a_gut_ex) / a_gut_ex < 1e-4);
        CHECK(fabs((double)st_o[3] - c_liv_oral_ex) / c_liv_oral_ex < 1e-4);
        CHECK(fabs((double)st_o[10 + 3] - c_liv_iv_ex) / c_liv_iv_ex < 1e-4);
    }

    // (b) Exact steady-state C_ss = Rate / CL_sys & Hill E_max @ C_e == EC50
    {
        float pt[24], ds[4], st_o[10], met_o[8];
        fill_human_pbpk(pt, ds, 1.0);
        pt[18] = 0.0f; // Vmax = 0 linear clearance
        ds[0] = 0.0f;
        ds[1] = 0.0f;
        ds[2] = 50.0f; // constant IV infusion 50 mg/h
        // Rowland well-stirred exact steady-state arterial clearance:
        double cl_h = (90.0 * 12.0) / (90.0 + 12.0);
        double cl_r = (72.0 * 6.0) / (72.0 + 6.0);
        double c_ss_ex = 50.0 / (cl_h + cl_r);
        pt[22] = (float)c_ss_ex; // EC50 == C_ss -> E_final == E0 + 0.5 * E_max

        bm_biomed_pbpk_params pp =
            bm_biomed_pbpk_params_default(1u, 3000u, 0.05f);
        pp.e0 = 10.0f;
        CHECK(bm_cpu_biomed_pbpk_f32(pt, ds, NULL, st_o, met_o, NULL, NULL, &pp,
                                     NULL) == BM_OK);
        CHECK(fabs((double)st_o[0] - c_ss_ex) / c_ss_ex < 1e-4);
        CHECK(fabs((double)met_o[3] - (10.0 + 0.5 * 100.0)) < 0.05);
    }

    // (c) Multi-dose saturable MM PBPK: exact mass conservation, C >= 0, 1T==10T
    {
        const uint32_t B = 64u, ns = 240u;
        float *pt = (float *)malloc((size_t)B * 24u * sizeof(float));
        float *ds = (float *)malloc((size_t)B * 4u * sizeof(float));
        float *s1 = (float *)malloc((size_t)B * 10u * sizeof(float));
        float *m1 = (float *)malloc((size_t)B * 8u * sizeof(float));
        float *t1 = (float *)malloc((size_t)B * ns * sizeof(float));
        float *s10 = (float *)malloc((size_t)B * 10u * sizeof(float));
        float *m10 = (float *)malloc((size_t)B * 8u * sizeof(float));
        float *t10 = (float *)malloc((size_t)B * ns * sizeof(float));
        uint64_t seed = 18504ull;
        for (uint32_t b = 0u; b < B; b++) {
            fill_human_pbpk(pt + b * 24u, ds + b * 4u, 0.7 + 0.6 * rng_u01(&seed));
        }
        bm_biomed_pbpk_params pp = bm_biomed_pbpk_params_default(B, ns, 0.1f);
        pp.n_doses = 3u;
        pp.dose_interval = 8.0f;
        pp.threads = 1u;
        CHECK(bm_cpu_biomed_pbpk_f32(pt, ds, NULL, s1, m1, t1, NULL, &pp,
                                     NULL) == BM_OK);
        pp.threads = 10u;
        CHECK(bm_cpu_biomed_pbpk_f32(pt, ds, NULL, s10, m10, t10, NULL, &pp,
                                     NULL) == BM_OK);
        CHECK(max_abs_diff(s1, s10, (size_t)B * 10u) == 0.0);
        CHECK(max_abs_diff(m1, m10, (size_t)B * 8u) == 0.0);
        CHECK(max_abs_diff(t1, t10, (size_t)B * ns) == 0.0);
        for (uint32_t b = 0u; b < B; b++) {
            for (int c = 0; c < 10; c++) CHECK(s1[b * 10u + c] >= 0.0f);
            double a_body = (double)m1[b * 8u + 5u];
            double a_cl = (double)m1[b * 8u + 6u];
            double a_dosed = (double)m1[b * 8u + 7u];
            CHECK(fabs((a_body + a_cl) - a_dosed) / a_dosed < 1e-5);
        }
        for (size_t i = 0u; i < (size_t)B * ns; i++) CHECK(t1[i] >= 0.0f);
        free(pt); free(ds); free(s1); free(m1); free(t1);
        free(s10); free(m10); free(t10);
    }
}

// ---------------------------------------------------------------------------
// 6. Pillar 5 Proofs: Hill Curves, Asymptotes, Exact KKT & Minimum-Norm QP
// ---------------------------------------------------------------------------

static void test_muscle_proofs(void)
{
    // (a) Exact isometric optimal-length peak force & Hill asymptotes
    {
        const uint32_t M = 4u, D = 1u;
        float mus[32];
        for (uint32_t m = 0u; m < M; m++) {
            float *mp = mus + m * 8u;
            mp[0] = 1000.0f; // F0_max
            mp[1] = 0.125f;  // l_opt (exact binary)
            mp[2] = 8.0f;    // v_max -> v_max * l_opt = 1.0 m/s exact
            mp[3] = 0.2f;    // alpha0
            mp[4] = 0.45f;   // w_fl
            mp[5] = 1.6f;    // f_ecc
            mp[6] = 4.0f;    // k_pe
            mp[7] = 0.6f;    // eps_0m
        }
        // Frame 0: isometric l = l_opt, v = 0; Frame 1: v = -v_max (f_V=0) & v = +1e6 (f_V -> f_ecc)
        float kin[16] = {
            0.125f, 0.0f,  0.125f, 0.0f,  0.125f, 0.0f,  0.125f, 0.0f,
            0.125f, -1.0f, 0.125f, 1e6f,  0.125f, 0.0f,  0.20f,  0.0f,
        };
        float rm[8] = {0.05f, 0.05f, 0.05f, 0.05f, 0.05f, 0.05f, 0.05f, 0.05f};
        float tau[2] = {60.0f, 10.0f};
        float act[8], frc[8], crv[32], res[2];
        bm_biomed_muscle_params mp = bm_biomed_muscle_params_default(2u, M, D);
        CHECK(bm_cpu_biomed_muscle_f32(mus, NULL, kin, rm, tau, act, frc, crv,
                                       res, &mp, NULL) == BM_OK);
        // Frame 0: exact f_L(1) = 1, f_V(0) = 1, f_PE(1) = 0, cos(alpha0), F = F0_max * a * cos(alpha0)
        double ca0 = cos(0.2);
        for (uint32_t m = 0u; m < M; m++) {
            CHECK(fabs((double)crv[4u * m + 0u] - 1.0) < 1e-6);
            CHECK(fabs((double)crv[4u * m + 1u] - 1.0) < 1e-6);
            CHECK(fabs((double)crv[4u * m + 2u]) == 0.0);
            CHECK(fabs((double)crv[4u * m + 3u] - ca0) < 1e-6);
            double f_ex = 1000.0 * (double)act[m] * ca0;
            CHECK(fabs((double)frc[m] - f_ex) < 1e-4);
        }
        CHECK(res[0] < 1e-5f);
        // Frame 1 asymptotes: m0 v=-1 -> f_V=0; m1 v=+1e6 -> f_V=f_ecc=1.6; m3 lt=1.6 -> f_PE=1.0
        CHECK(crv[16u + 0u * 4u + 1u] == 0.0f);
        CHECK(fabs((double)crv[16u + 1u * 4u + 1u] - 1.6) < 1e-5);
        CHECK(fabs((double)crv[16u + 3u * 4u + 2u] - 1.0) < 1e-5);
    }

    // (b) Exact inactive-bound analytic minimum-norm a* = W^-1 A^T (A W^-1 A^T)^-1 tau
    //     + active-bound KKT optimality across random gait frames + 1T == 10T
    {
        const uint32_t B = 64u, M = 16u, D = 4u;
        uint64_t seed = 18505ull;
        float mus[16 * 8], wts[16];
        fill_muscles(mus, M, &seed);
        for (uint32_t m = 0u; m < M; m++) {
            wts[m] = (float)(0.5 + 1.5 * rng_u01(&seed));
        }
        float *kin = (float *)malloc((size_t)B * M * 2u * sizeof(float));
        float *rm = (float *)malloc((size_t)B * D * M * sizeof(float));
        float *tau = (float *)malloc((size_t)B * D * sizeof(float));
        float *a1 = (float *)malloc((size_t)B * M * sizeof(float));
        float *f1 = (float *)malloc((size_t)B * M * sizeof(float));
        float *r1 = (float *)malloc((size_t)B * sizeof(float));
        float *a10 = (float *)malloc((size_t)B * M * sizeof(float));
        float *f10 = (float *)malloc((size_t)B * M * sizeof(float));
        float *r10 = (float *)malloc((size_t)B * sizeof(float));

        for (uint32_t f = 0u; f < B; f++) {
            // Generate strictly feasible torque from a known true activation a_true in [0.1, 0.85]
            double a_true[16];
            for (uint32_t m = 0u; m < M; m++) {
                float lopt = mus[m * 8u + 1u];
                kin[(f * M + m) * 2u + 0u] = lopt; // lt = 1 -> zero passive force
                kin[(f * M + m) * 2u + 1u] = 0.0f;
                // Frame 0: interior minimum-norm (all a* strictly inside (0,1))
                a_true[m] = (f == 0u) ? 0.35 : (0.05 + 0.90 * rng_u01(&seed));
            }
            for (uint32_t d = 0u; d < D; d++) {
                double t_sum = 0.0;
                for (uint32_t m = 0u; m < M; m++) {
                    double rval = (f == 0u)
                                      ? (0.02 + 0.04 * ((m % D == d) ? 1.0 : 0.15))
                                      : ((rng_u01(&seed) - 0.5) * 0.12);
                    rm[(f * D + d) * M + m] = (float)rval;
                    double fav = (double)mus[m * 8u + 0u] * cos((double)mus[m * 8u + 3u]);
                    t_sum += rval * fav * a_true[m];
                }
                tau[f * D + d] = (float)t_sum;
            }
        }
        bm_biomed_muscle_params mp = bm_biomed_muscle_params_default(B, M, D);
        mp.threads = 1u;
        CHECK(bm_cpu_biomed_muscle_f32(mus, wts, kin, rm, tau, a1, f1, NULL, r1,
                                       &mp, NULL) == BM_OK);
        mp.threads = 10u;
        CHECK(bm_cpu_biomed_muscle_f32(mus, wts, kin, rm, tau, a10, f10, NULL,
                                       r10, &mp, NULL) == BM_OK);
        CHECK(max_abs_diff(a1, a10, (size_t)B * M) == 0.0);
        CHECK(max_abs_diff(f1, f10, (size_t)B * M) == 0.0);
        for (uint32_t f = 0u; f < B; f++) {
            double tn = 0.0;
            for (uint32_t d = 0u; d < D; d++) tn += (double)tau[f * D + d] * (double)tau[f * D + d];
            CHECK(r1[f] <= 1e-4f * (1.0f + (float)sqrt(tn)));
            for (uint32_t m = 0u; m < M; m++) {
                float av = a1[f * M + m];
                CHECK(av >= 0.0f && av <= 1.0f);
            }
        }

        // Verify frame 0 matches exact analytic minimum-norm W^-1 A^T (A W^-1 A^T)^-1 tau
        double A0[4][16], G0[4][4], rhs[4], lam[4];
        memset(G0, 0, sizeof G0);
        for (uint32_t d = 0u; d < D; d++) {
            rhs[d] = (double)tau[d];
            for (uint32_t m = 0u; m < M; m++) {
                A0[d][m] = (double)rm[d * M + m] * (double)mus[m * 8u + 0u] *
                           cos((double)mus[m * 8u + 3u]);
            }
        }
        for (uint32_t r = 0u; r < D; r++) {
            for (uint32_t c = 0u; c < D; c++) {
                for (uint32_t m = 0u; m < M; m++) {
                    G0[r][c] += A0[r][m] * A0[c][m] / (double)wts[m];
                }
            }
        }
        // Gaussian elimination for 4x4 G0 * lam = rhs
        for (uint32_t k = 0u; k < D; k++) {
            for (uint32_t r = k + 1u; r < D; r++) {
                double f = G0[r][k] / G0[k][k];
                for (uint32_t c = k; c < D; c++) G0[r][c] -= f * G0[k][c];
                rhs[r] -= f * rhs[k];
            }
        }
        for (int r = (int)D - 1; r >= 0; r--) {
            double s = rhs[r];
            for (uint32_t c = (uint32_t)r + 1u; c < D; c++) s -= G0[r][c] * lam[c];
            lam[r] = s / G0[r][r];
        }
        for (uint32_t m = 0u; m < M; m++) {
            double a_ex = 0.0;
            for (uint32_t d = 0u; d < D; d++) a_ex += A0[d][m] * lam[d];
            a_ex /= (double)wts[m];
            CHECK(a_ex > 0.0 && a_ex < 1.0);
            CHECK(fabs((double)a1[m] - a_ex) < 1e-5);
        }

        free(kin); free(rm); free(tau);
        free(a1); free(f1); free(r1); free(a10); free(f10); free(r10);
    }
}

// ---------------------------------------------------------------------------
// 7. Pillar 6 Proofs: Steady State, 3D Perfusion Green's, Arrhenius & CEM43
// ---------------------------------------------------------------------------

static void test_bioheat_proofs(void)
{
    // (a) Exact homogeneous steady-state equilibrium + constant-T Arrhenius + CEM43
    {
        const uint32_t n = 8u, N = n * n * n;
        bm_biomed_bioheat_params bp =
            bm_biomed_bioheat_params_default(n, n, n, 60u, 0.002f, 1.0f);
        bp.stasis_beta = 0.0f; // constant perfusion
        // Choose Q_ext so exact steady-state T_inf == 43.0 C
        double t_target = 43.0;
        double q_tot = (double)bp.omega_b0 * (double)bp.rho_b_cb *
                       (t_target - (double)bp.t_arterial);
        float q_ext_val = (float)(q_tot - (double)bp.q_met);

        float *ti = (float *)malloc(N * sizeof(float));
        float *qe = (float *)malloc(N * sizeof(float));
        float *to = (float *)malloc(N * sizeof(float));
        float *dm = (float *)malloc(N * sizeof(float));
        float *cm = (float *)malloc(N * sizeof(float));
        for (uint32_t i = 0u; i < N; i++) {
            ti[i] = (float)t_target;
            qe[i] = q_ext_val;
        }
        CHECK(bm_cpu_biomed_bioheat_f32(ti, NULL, NULL, qe, NULL, to, dm, cm,
                                        &bp, NULL) == BM_OK);
        double t_k = t_target + (double)bp.temp_kelvin_offset;
        double omg_ex = 60.0 * exp(log((double)bp.arrh_a) -
                                   (double)bp.arrh_ea / ((double)bp.gas_r * t_k));
        for (uint32_t i = 0u; i < N; i++) {
            CHECK(fabs((double)to[i] - t_target) < 1e-4);
            CHECK(fabs((double)dm[i] - omg_ex) / (omg_ex + 1e-12) < 1e-5);
            // Exactly 60 s at 43 C => CEM43 == 1.0 min!
            CHECK(fabs((double)cm[i] - 1.0) < 1e-5);
        }

        // Verify CEM43 at 44 C (2.0 min) and 42 C (0.25 min)
        for (uint32_t i = 0u; i < N; i++) {
            ti[i] = 44.0f;
            qe[i] = (float)((double)bp.omega_b0 * (double)bp.rho_b_cb * 7.0 -
                            (double)bp.q_met);
        }
        CHECK(bm_cpu_biomed_bioheat_f32(ti, NULL, NULL, qe, NULL, to, dm, cm,
                                        &bp, NULL) == BM_OK);
        CHECK(fabs((double)cm[0] - 2.0) < 1e-4);

        for (uint32_t i = 0u; i < N; i++) {
            ti[i] = 42.0f;
            qe[i] = (float)((double)bp.omega_b0 * (double)bp.rho_b_cb * 5.0 -
                            (double)bp.q_met);
        }
        CHECK(bm_cpu_biomed_bioheat_f32(ti, NULL, NULL, qe, NULL, to, dm, cm,
                                        &bp, NULL) == BM_OK);
        CHECK(fabs((double)cm[0] - 0.25) < 1e-4);

        free(ti); free(qe); free(to); free(dm); free(cm);
    }

    // (b) Exact 3D analytical perfusion-damped heat Green's function + 1T == 10T
    {
        const uint32_t n = 32u, N = n * n * n;
        const float dx = 0.002f, dt = 0.25f;
        const uint32_t ns = 20u;
        bm_biomed_bioheat_params bp =
            bm_biomed_bioheat_params_default(n, n, n, ns, dx, dt);
        bp.q_met = 0.0f;
        bp.stasis_beta = 0.0f;
        bp.arrh_a = 0.0f;
        bp.omega_b0 = 0.02f;
        double alpha = (double)bp.k_uniform / (double)bp.rho_c;
        double gam = ((double)bp.omega_b0 * (double)bp.rho_b_cb) / (double)bp.rho_c;
        double t0 = 200.0; // well-resolved initial Gaussian width (~3.7 cells)
        double t1 = t0 + (double)ns * (double)dt;
        double ctr = 0.5 * (double)(n - 1u) * (double)dx;
        double amp0 = 20.0; // peak excess temperature at t = 0

        float *ti = (float *)malloc(N * sizeof(float));
        float *to1 = (float *)malloc(N * sizeof(float));
        float *dm1 = (float *)malloc(N * sizeof(float));
        float *to10 = (float *)malloc(N * sizeof(float));
        float *dm10 = (float *)malloc(N * sizeof(float));
        for (uint32_t z = 0u; z < n; z++) {
            double dz = (double)z * (double)dx - ctr;
            for (uint32_t y = 0u; y < n; y++) {
                double dy = (double)y * (double)dx - ctr;
                for (uint32_t x = 0u; x < n; x++) {
                    double dxv = (double)x * (double)dx - ctr;
                    double r2 = dxv * dxv + dy * dy + dz * dz;
                    double exc = amp0 * exp(-r2 / (4.0 * alpha * t0));
                    ti[(z * n + y) * n + x] = (float)((double)bp.t_arterial + exc);
                }
            }
        }
        bp.threads = 1u;
        CHECK(bm_cpu_biomed_bioheat_f32(ti, NULL, NULL, NULL, NULL, to1, dm1,
                                        NULL, &bp, NULL) == BM_OK);
        bp.threads = 10u;
        CHECK(bm_cpu_biomed_bioheat_f32(ti, NULL, NULL, NULL, NULL, to10, dm10,
                                        NULL, &bp, NULL) == BM_OK);
        CHECK(max_abs_diff(to1, to10, N) == 0.0);

        // Compare interior volume against exact 3D perfusion-damped Green's function
        double num = 0.0, den = 0.0;
        double scale = pow(t0 / t1, 1.5) * exp(-gam * (double)ns * (double)dt);
        for (uint32_t z = 6u; z < n - 6u; z++) {
            double dz = (double)z * (double)dx - ctr;
            for (uint32_t y = 6u; y < n - 6u; y++) {
                double dy = (double)y * (double)dx - ctr;
                for (uint32_t x = 6u; x < n - 6u; x++) {
                    double dxv = (double)x * (double)dx - ctr;
                    double r2 = dxv * dxv + dy * dy + dz * dz;
                    double exc_ex = amp0 * scale * exp(-r2 / (4.0 * alpha * t1));
                    double exc_num = (double)to1[(z * n + y) * n + x] - (double)bp.t_arterial;
                    double d = exc_num - exc_ex;
                    num += d * d;
                    den += exc_ex * exc_ex;
                }
            }
        }
        CHECK(sqrt(num / den) < 2e-3);
        free(ti); free(to1); free(dm1); free(to10); free(dm10);
    }
}

// ---------------------------------------------------------------------------
// 8. 4-Thread Concurrent CPU TSan Stress
// ---------------------------------------------------------------------------

static void *cpu_tsan_worker(void *arg)
{
    uint32_t id = *(uint32_t *)arg;
    uint64_t seed = 18590ull + (uint64_t)id * 97ull;

    // HGO
    const uint32_t hn = 128u;
    float *hf = (float *)malloc(hn * 9u * sizeof(float));
    float *hp = (float *)malloc(hn * sizeof(float));
    float *hs = (float *)malloc(hn * 6u * sizeof(float));
    float *ht = (float *)malloc(hn * 36u * sizeof(float));
    for (uint32_t i = 0u; i < hn; i++) {
        float *m = hf + i * 9u;
        m[0] = 1.15f; m[1] = 0.05f; m[2] = 0.0f;
        m[3] = 0.02f; m[4] = 1.10f; m[5] = 0.03f;
        m[6] = 0.0f;  m[7] = 0.01f; m[8] = 0.92f;
    }
    bm_biomed_hgo_params hgo = bm_biomed_hgo_params_default(hn);
    hgo.threads = 2u;
    for (int r = 0; r < 4; r++) {
        CHECK(bm_cpu_biomed_hgo_f32(hf, NULL, hp, hs, NULL, NULL, ht, &hgo,
                                    NULL) == BM_OK);
    }
    free(hf); free(hp); free(hs); free(ht);

    // PBPK
    const uint32_t pb = 32u;
    float *pp = (float *)malloc(pb * 24u * sizeof(float));
    float *pd = (float *)malloc(pb * 4u * sizeof(float));
    float *ps = (float *)malloc(pb * 10u * sizeof(float));
    float *pm = (float *)malloc(pb * 8u * sizeof(float));
    for (uint32_t i = 0u; i < pb; i++) fill_human_pbpk(pp + i * 24u, pd + i * 4u, 1.0);
    bm_biomed_pbpk_params pbp = bm_biomed_pbpk_params_default(pb, 64u, 0.1f);
    pbp.threads = 2u;
    for (int r = 0; r < 4; r++) {
        CHECK(bm_cpu_biomed_pbpk_f32(pp, pd, NULL, ps, pm, NULL, NULL, &pbp,
                                     NULL) == BM_OK);
    }
    free(pp); free(pd); free(ps); free(pm);

    // Muscle
    const uint32_t mf = 16u, mm = 12u, md = 4u;
    float mus[12 * 8];
    fill_muscles(mus, mm, &seed);
    float *mk = (float *)malloc(mf * mm * 2u * sizeof(float));
    float *mr = (float *)malloc(mf * md * mm * sizeof(float));
    float *mt = (float *)malloc(mf * md * sizeof(float));
    float *ma = (float *)malloc(mf * mm * sizeof(float));
    float *mfo = (float *)malloc(mf * mm * sizeof(float));
    for (uint32_t f = 0u; f < mf; f++) {
        for (uint32_t m = 0u; m < mm; m++) {
            mk[(f * mm + m) * 2u + 0u] = mus[m * 8u + 1u];
            mk[(f * mm + m) * 2u + 1u] = 0.0f;
        }
        for (uint32_t d = 0u; d < md; d++) {
            double s = 0.0;
            for (uint32_t m = 0u; m < mm; m++) {
                float rv = (float)((m % md == d) ? 0.04 : 0.005);
                mr[(f * md + d) * mm + m] = rv;
                s += (double)rv * (double)mus[m * 8u + 0u] * 0.25;
            }
            mt[f * md + d] = (float)s;
        }
    }
    bm_biomed_muscle_params mp = bm_biomed_muscle_params_default(mf, mm, md);
    mp.threads = 2u;
    for (int r = 0; r < 4; r++) {
        CHECK(bm_cpu_biomed_muscle_f32(mus, NULL, mk, mr, mt, ma, mfo, NULL,
                                       NULL, &mp, NULL) == BM_OK);
    }
    free(mk); free(mr); free(mt); free(ma); free(mfo);
    return NULL;
}

static void test_cpu_tsan_stress(void)
{
    pthread_t th[4];
    uint32_t ids[4] = {0u, 1u, 2u, 3u};
    for (int i = 0; i < 4; i++) pthread_create(&th[i], NULL, cpu_tsan_worker, &ids[i]);
    for (int i = 0; i < 4; i++) pthread_join(th[i], NULL);
}

// ---------------------------------------------------------------------------
// 9. Hardware Tests (GPU, HETERO, AUTO, Private, Single-CB Encode, TSan)
// ---------------------------------------------------------------------------

static id<MTLBuffer> mk_sh(id<MTLDevice> dev, size_t bytes)
{
    size_t sz = bytes > 64u ? bytes : 64u;
    return [dev newBufferWithLength:sz options:MTLResourceStorageModeShared];
}

static id<MTLBuffer> mk_priv(id<MTLDevice> dev, size_t bytes)
{
    size_t sz = bytes > 64u ? bytes : 64u;
    return [dev newBufferWithLength:sz options:MTLResourceStorageModePrivate];
}

static id<MTLBuffer> mk_canary(id<MTLDevice> dev, size_t off, size_t payload,
                               size_t tail)
{
    size_t total = off + payload + tail;
    id<MTLBuffer> b = [dev newBufferWithLength:total
                                       options:MTLResourceStorageModeShared];
    memset(b.contents, 0xA5, total);
    return b;
}

static void check_canary(id<MTLBuffer> b, size_t off, size_t payload,
                         size_t tail)
{
    const uint8_t *raw = (const uint8_t *)b.contents;
    int ok = 1;
    for (size_t i = 0u; i < off; i++) {
        if (raw[i] != 0xA5u) ok = 0;
    }
    for (size_t i = off + payload; i < off + payload + tail; i++) {
        if (raw[i] != 0xA5u) ok = 0;
    }
    CHECK(ok);
}

static inline bm_biomed_buf bbuf(id<MTLBuffer> b, size_t off)
{
    return (bm_biomed_buf){(__bridge void *)b, off};
}

static inline bm_biomed_buf bnull(void) { return (bm_biomed_buf){NULL, 0u}; }

static void upload_private(id<MTLCommandQueue> q, id<MTLBuffer> src,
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

static void download_private(id<MTLCommandQueue> q, id<MTLBuffer> src,
                             id<MTLBuffer> dst, size_t bytes)
{
    upload_private(q, src, dst, bytes);
}

static void test_hw_parity(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    bm_gpu_biomed *cg = NULL, *ch = NULL, *ca = NULL, *cc = NULL;
    char msg[256] = "";
    CHECK(bm_gpu_biomed_create((__bridge void *)dev, (__bridge void *)q,
                               BM_BIOMED_GPU, &cg, msg, sizeof msg) == BM_OK);
    CHECK(bm_gpu_biomed_create((__bridge void *)dev, (__bridge void *)q,
                               BM_BIOMED_HETERO, &ch, msg, sizeof msg) == BM_OK);
    CHECK(bm_gpu_biomed_create((__bridge void *)dev, (__bridge void *)q,
                               BM_BIOMED_AUTO, &ca, msg, sizeof msg) == BM_OK);
    CHECK(bm_gpu_biomed_create((__bridge void *)dev, (__bridge void *)q,
                               BM_BIOMED_CPU, &cc, msg, sizeof msg) == BM_OK);
    if (cg == NULL || ch == NULL || ca == NULL || cc == NULL) {
        fprintf(stderr, "Metal init failed: %s\n", msg);
        return;
    }

    // --- Pillar 1: Cardiac 2D + 3D + NULL optional info parity ---
    {
        const uint32_t nx = 32u, ny = 32u, nz = 8u, N = nx * ny * nz;
        id<MTLBuffer> bv = mk_sh(dev, N * 4u), bw = mk_sh(dev, N * 4u);
        id<MTLBuffer> bf = mk_sh(dev, 3u * N * 4u), bs = mk_sh(dev, N * 4u);
        id<MTLBuffer> bvo = mk_sh(dev, N * 4u), bwo = mk_sh(dev, N * 4u);
        id<MTLBuffer> bact = mk_sh(dev, N * 4u), bapd = mk_sh(dev, N * 4u);
        memset(bv.contents, 0, N * 4u);
        memset(bw.contents, 0, N * 4u);
        memset(bs.contents, 0, N * 4u);
        float *fp = (float *)bf.contents, *sp = (float *)bs.contents;
        for (uint32_t z = 0u; z < nz; z++) {
            double ang = 0.6 * (double)z / (double)nz;
            for (uint32_t y = 0u; y < ny; y++) {
                for (uint32_t x = 0u; x < nx; x++) {
                    uint32_t i = (z * ny + y) * nx + x;
                    fp[i] = (float)cos(ang);
                    fp[N + i] = (float)sin(ang);
                    fp[2u * N + i] = 0.15f;
                    if (x < 4u && y < 4u && z < 4u) sp[i] = 1.6f;
                }
            }
        }
        bm_biomed_cardiac_params cp =
            bm_biomed_cardiac_params_default(nx, ny, nz, 40u, 0.1f, 0.015f);
        float *ref_v = (float *)malloc(N * 4u), *ref_w = (float *)malloc(N * 4u);
        float *ref_act = (float *)malloc(N * 4u);
        bm_biomed_info icpu, igpu, igpu_null;
        CHECK(bm_cpu_biomed_cardiac_f32(bv.contents, bw.contents, bf.contents,
                                        bs.contents, ref_v, ref_w, ref_act,
                                        NULL, &cp, &icpu) == BM_OK);
        CHECK(bm_gpu_biomed_cardiac_f32(cg, bbuf(bv, 0), bbuf(bw, 0),
                                        bbuf(bf, 0), bbuf(bs, 0), bbuf(bvo, 0),
                                        bbuf(bwo, 0), bbuf(bact, 0),
                                        bbuf(bapd, 0), &cp, &igpu) == BM_OK);
        CHECK(rel_l2_diff(bvo.contents, ref_v, N) < 1e-5);
        CHECK(rel_l2_diff(bwo.contents, ref_w, N) < 1e-5);
        CHECK(icpu.counts[3] == igpu.counts[3] && igpu.counts[3] > 0u);
        CHECK(fabs(icpu.output_rms - igpu.output_rms) < 1e-5);

        // Info parity when optional act_time_out & apd90_out are NULL
        CHECK(bm_gpu_biomed_cardiac_f32(cg, bbuf(bv, 0), bbuf(bw, 0),
                                        bbuf(bf, 0), bbuf(bs, 0), bbuf(bvo, 0),
                                        bbuf(bwo, 0), bnull(), bnull(), &cp,
                                        &igpu_null) == BM_OK);
        CHECK(igpu_null.counts[3] == igpu.counts[3]);
        CHECK(fabs(igpu_null.total_value - igpu.total_value) < 1e-6);

        // 2D Mitchell-Schaeffer check
        bm_biomed_cardiac_params cp2 =
            bm_biomed_cardiac_params_default(nx, ny, 1u, 32u, 0.1f, 0.02f);
        cp2.ionic_model = BM_BIOMED_IONIC_MITCHELL_SCHAEFFER;
        float *wp = (float *)bw.contents;
        for (uint32_t i = 0u; i < nx * ny; i++) wp[i] = 1.0f;
        CHECK(bm_cpu_biomed_cardiac_f32(bv.contents, bw.contents, NULL,
                                        bs.contents, ref_v, ref_w, NULL, NULL,
                                        &cp2, NULL) == BM_OK);
        CHECK(bm_gpu_biomed_cardiac_f32(cg, bbuf(bv, 0), bbuf(bw, 0), bnull(),
                                        bbuf(bs, 0), bbuf(bvo, 0), bbuf(bwo, 0),
                                        bnull(), bnull(), &cp2, NULL) == BM_OK);
        CHECK(rel_l2_diff(bvo.contents, ref_v, nx * ny) < 1e-5);
        CHECK(rel_l2_diff(bwo.contents, ref_w, nx * ny) < 1e-5);
        free(ref_v); free(ref_w); free(ref_act);
    }

    // --- Pillar 2: Hemodyn persistent TG256, TG1024, large fallback + HETERO ---
    {
        const uint32_t ncs[3] = {64u, 320u, 1152u};
        for (int ti = 0; ti < 3; ti++) {
            const uint32_t B = (ti == 2) ? 4u : 64u;
            const uint32_t nc = ncs[ti];
            const uint32_t ns = (ti == 2) ? 12u : 48u;
            id<MTLBuffer> bves = mk_sh(dev, B * 8u * 4u);
            id<MTLBuffer> bai = mk_sh(dev, B * nc * 4u);
            id<MTLBuffer> bqi = mk_sh(dev, B * nc * 4u);
            id<MTLBuffer> bao = mk_sh(dev, B * nc * 4u);
            id<MTLBuffer> bqo = mk_sh(dev, B * nc * 4u);
            id<MTLBuffer> bpo = mk_sh(dev, B * nc * 4u);
            id<MTLBuffer> bpw = mk_sh(dev, B * 4u);
            id<MTLBuffer> bmet = mk_sh(dev, B * 4u * 4u);
            uint64_t seed = 18520ull + (uint64_t)ti * 31u;
            float *vp = (float *)bves.contents;
            float *ai = (float *)bai.contents, *qi = (float *)bqi.contents;
            for (uint32_t v = 0u; v < B; v++) {
                float a0 = (float)(3.0e-4 * (0.8 + 0.4 * rng_u01(&seed)));
                vp[v * 8u + 0u] = a0;
                vp[v * 8u + 1u] = (float)(9.0e5 * (0.8 + 0.4 * rng_u01(&seed)));
                vp[v * 8u + 2u] = 2.0e7f;
                vp[v * 8u + 3u] = 8.0e7f;
                vp[v * 8u + 4u] = 1.0e-8f;
                vp[v * 8u + 5u] = 1000.0f;
                vp[v * 8u + 6u] = 5.0e-5f;
                vp[v * 8u + 7u] = 1.5e-4f;
                for (uint32_t c = 0u; c < nc; c++) {
                    ai[v * nc + c] = a0;
                    qi[v * nc + c] = 5.0e-5f;
                }
            }
            bm_biomed_hemodyn_params hp =
                bm_biomed_hemodyn_params_default(B, nc, ns, 0.01f, 3e-4f);
            float *ra = (float *)malloc(B * nc * 4u);
            float *rq = (float *)malloc(B * nc * 4u);
            float *rp = (float *)malloc(B * nc * 4u);
            bm_biomed_info icpu, igpu, ihet;
            CHECK(bm_cpu_biomed_hemodyn_f32(bves.contents, bai.contents,
                                            bqi.contents, NULL, NULL, ra, rq,
                                            rp, NULL, NULL, &hp, &icpu) ==
                  BM_OK);
            CHECK(bm_gpu_biomed_hemodyn_f32(cg, bbuf(bves, 0), bbuf(bai, 0),
                                            bbuf(bqi, 0), bnull(), bnull(),
                                            bbuf(bao, 0), bbuf(bqo, 0),
                                            bbuf(bpo, 0), bbuf(bpw, 0),
                                            bbuf(bmet, 0), &hp, &igpu) ==
                  BM_OK);
            CHECK(rel_l2_diff(bao.contents, ra, B * nc) < 1e-5);
            CHECK(rel_l2_diff(bqo.contents, rq, B * nc) < 1e-5);
            CHECK(rel_l2_diff(bpo.contents, rp, B * nc) < 1e-5);
            CHECK(fabs(icpu.output_rms - igpu.output_rms) /
                      (icpu.output_rms + 1.0) <
                  1e-4);

            if (ti == 0) {
                CHECK(bm_gpu_biomed_set_split(ch, 0.5f) == BM_OK);
                CHECK(bm_gpu_biomed_hemodyn_f32(
                          ch, bbuf(bves, 0), bbuf(bai, 0), bbuf(bqi, 0),
                          bnull(), bnull(), bbuf(bao, 0), bbuf(bqo, 0),
                          bbuf(bpo, 0), bbuf(bpw, 0), bbuf(bmet, 0), &hp,
                          &ihet) == BM_OK);
                CHECK(ihet.gpu_items > 0u && ihet.cpu_items > 0u);
                CHECK(rel_l2_diff(bpo.contents, rp, B * nc) < 1e-5);
                CHECK(bm_gpu_biomed_set_split(ch, 0.0f) == BM_OK);
            }
            free(ra); free(rq); free(rp);
        }
    }

    // --- Pillar 3: HGO CPU == GPU == HETERO == AUTO + NULL optional info ---
    {
        const uint32_t N = 1024u;
        id<MTLBuffer> bf = mk_sh(dev, N * 9u * 4u);
        id<MTLBuffer> bfib = mk_sh(dev, N * 6u * 4u);
        id<MTLBuffer> bpsi = mk_sh(dev, N * 4u);
        id<MTLBuffer> bsig = mk_sh(dev, N * 6u * 4u);
        id<MTLBuffer> bpk1 = mk_sh(dev, N * 9u * 4u);
        id<MTLBuffer> bpk2 = mk_sh(dev, N * 6u * 4u);
        id<MTLBuffer> btan = mk_sh(dev, N * 36u * 4u);
        uint64_t seed = 18530ull;
        float *fp = (float *)bf.contents, *fb = (float *)bfib.contents;
        for (uint32_t i = 0u; i < N; i++) {
            float *m = fp + i * 9u;
            m[0] = (float)(0.9 + 0.35 * rng_u01(&seed));
            m[1] = (float)((rng_u01(&seed) - 0.5) * 0.2);
            m[2] = (float)((rng_u01(&seed) - 0.5) * 0.2);
            m[3] = (float)((rng_u01(&seed) - 0.5) * 0.2);
            m[4] = (float)(0.9 + 0.35 * rng_u01(&seed));
            m[5] = (float)((rng_u01(&seed) - 0.5) * 0.2);
            m[6] = (float)((rng_u01(&seed) - 0.5) * 0.2);
            m[7] = (float)((rng_u01(&seed) - 0.5) * 0.2);
            m[8] = (float)(0.9 + 0.35 * rng_u01(&seed));
            double ang = (rng_u01(&seed) - 0.5) * 1.2;
            fb[i * 6u + 0u] = (float)cos(ang);
            fb[i * 6u + 1u] = (float)sin(ang);
            fb[i * 6u + 2u] = 0.1f;
            fb[i * 6u + 3u] = (float)cos(-ang);
            fb[i * 6u + 4u] = (float)sin(-ang);
            fb[i * 6u + 5u] = -0.1f;
        }
        bm_biomed_hgo_params hp = bm_biomed_hgo_params_default(N);
        float *rpsi = (float *)malloc(N * 4u), *rsig = (float *)malloc(N * 6u * 4u);
        float *rpk1 = (float *)malloc(N * 9u * 4u), *rtan = (float *)malloc(N * 36u * 4u);
        bm_biomed_info icpu, igpu, ihet, iauto;
        CHECK(bm_cpu_biomed_hgo_f32(bf.contents, bfib.contents, rpsi, rsig,
                                    rpk1, NULL, rtan, &hp, &icpu) == BM_OK);
        CHECK(bm_gpu_biomed_hgo_f32(cg, bbuf(bf, 0), bbuf(bfib, 0),
                                    bbuf(bpsi, 0), bbuf(bsig, 0), bbuf(bpk1, 0),
                                    bbuf(bpk2, 0), bbuf(btan, 0), &hp,
                                    &igpu) == BM_OK);
        CHECK(rel_l2_diff(bpsi.contents, rpsi, N) < 1e-5);
        CHECK(rel_l2_diff(bsig.contents, rsig, N * 6u) < 1e-5);
        CHECK(rel_l2_diff(bpk1.contents, rpk1, N * 9u) < 1e-5);
        CHECK(rel_l2_diff(btan.contents, rtan, N * 36u) < 1e-5);
        CHECK(icpu.counts[1] == igpu.counts[1] && icpu.counts[2] == igpu.counts[2]);

        CHECK(bm_gpu_biomed_set_split(ch, 0.5f) == BM_OK);
        CHECK(bm_gpu_biomed_hgo_f32(ch, bbuf(bf, 0), bbuf(bfib, 0),
                                    bbuf(bpsi, 0), bbuf(bsig, 0), bnull(),
                                    bnull(), bnull(), &hp, &ihet) == BM_OK);
        CHECK(ihet.gpu_items > 0u && ihet.cpu_items > 0u);
        CHECK(ihet.counts[1] == icpu.counts[1] && ihet.counts[2] == icpu.counts[2]);
        CHECK(fabs(ihet.total_value - icpu.total_value) /
                  (fabs(icpu.total_value) + 1.0) <
              1e-5);
        CHECK(bm_gpu_biomed_set_split(ch, 0.0f) == BM_OK);
        CHECK(bm_gpu_biomed_hgo_f32(ca, bbuf(bf, 0), bbuf(bfib, 0),
                                    bbuf(bpsi, 0), bbuf(bsig, 0), bbuf(bpk1, 0),
                                    bbuf(bpk2, 0), bbuf(btan, 0), &hp,
                                    &iauto) == BM_OK);
        CHECK(rel_l2_diff(btan.contents, rtan, N * 36u) < 1e-5);
        free(rpsi); free(rsig); free(rpk1); free(rtan);
    }

    // --- Pillar 4: PBPK CPU == GPU == HETERO == AUTO ---
    {
        const uint32_t B = 256u, ns = 128u;
        id<MTLBuffer> bpt = mk_sh(dev, B * 24u * 4u);
        id<MTLBuffer> bds = mk_sh(dev, B * 4u * 4u);
        id<MTLBuffer> bst = mk_sh(dev, B * 10u * 4u);
        id<MTLBuffer> bmt = mk_sh(dev, B * 8u * 4u);
        id<MTLBuffer> bct = mk_sh(dev, B * ns * 4u);
        id<MTLBuffer> bet = mk_sh(dev, B * ns * 4u);
        uint64_t seed = 18540ull;
        for (uint32_t b = 0u; b < B; b++) {
            fill_human_pbpk((float *)bpt.contents + b * 24u,
                            (float *)bds.contents + b * 4u,
                            0.7 + 0.6 * rng_u01(&seed));
        }
        bm_biomed_pbpk_params pp = bm_biomed_pbpk_params_default(B, ns, 0.1f);
        pp.n_doses = 2u;
        pp.dose_interval = 6.0f;
        float *rst = (float *)malloc(B * 10u * 4u);
        float *rmt = (float *)malloc(B * 8u * 4u);
        float *rct = (float *)malloc(B * ns * 4u);
        bm_biomed_info icpu, igpu, ihet;
        CHECK(bm_cpu_biomed_pbpk_f32(bpt.contents, bds.contents, NULL, rst, rmt,
                                     rct, NULL, &pp, &icpu) == BM_OK);
        CHECK(bm_gpu_biomed_pbpk_f32(cg, bbuf(bpt, 0), bbuf(bds, 0), bnull(),
                                     bbuf(bst, 0), bbuf(bmt, 0), bbuf(bct, 0),
                                     bbuf(bet, 0), &pp, &igpu) == BM_OK);
        CHECK(rel_l2_diff(bst.contents, rst, B * 10u) < 1e-5);
        CHECK(rel_l2_diff(bmt.contents, rmt, B * 8u) < 1e-5);
        CHECK(rel_l2_diff(bct.contents, rct, B * ns) < 1e-5);
        CHECK(fabs(icpu.total_value - igpu.total_value) /
                  (fabs(icpu.total_value) + 1.0) <
              1e-5);

        CHECK(bm_gpu_biomed_set_split(ch, 0.5f) == BM_OK);
        CHECK(bm_gpu_biomed_pbpk_f32(ch, bbuf(bpt, 0), bbuf(bds, 0), bnull(),
                                     bbuf(bst, 0), bbuf(bmt, 0), bnull(),
                                     bnull(), &pp, &ihet) == BM_OK);
        CHECK(ihet.gpu_items > 0u && ihet.cpu_items > 0u);
        CHECK(rel_l2_diff(bmt.contents, rmt, B * 8u) < 1e-5);
        CHECK(fabs(ihet.output_rms - icpu.output_rms) /
                  (icpu.output_rms + 1.0) <
              1e-5);
        CHECK(bm_gpu_biomed_set_split(ch, 0.0f) == BM_OK);
        free(rst); free(rmt); free(rct);
    }

    // --- Pillar 5: Muscle M=20 & M=48 (tests m > 32 dual-slot), D=6,8 ---
    {
        const uint32_t ms[2] = {20u, 48u}, ds[2] = {6u, 8u};
        for (int ti = 0; ti < 2; ti++) {
            const uint32_t B = 128u, M = ms[ti], D = ds[ti];
            id<MTLBuffer> bmus = mk_sh(dev, M * 8u * 4u);
            id<MTLBuffer> bwts = mk_sh(dev, M * 4u);
            id<MTLBuffer> bkin = mk_sh(dev, B * M * 2u * 4u);
            id<MTLBuffer> brm = mk_sh(dev, B * D * M * 4u);
            id<MTLBuffer> btq = mk_sh(dev, B * D * 4u);
            id<MTLBuffer> bact = mk_sh(dev, B * M * 4u);
            id<MTLBuffer> bfrc = mk_sh(dev, B * M * 4u);
            id<MTLBuffer> bcrv = mk_sh(dev, B * M * 4u * 4u);
            id<MTLBuffer> bres = mk_sh(dev, B * 4u);
            uint64_t seed = 18550ull + (uint64_t)ti * 41u;
            fill_muscles((float *)bmus.contents, M, &seed);
            float *mus = (float *)bmus.contents, *wts = (float *)bwts.contents;
            for (uint32_t m = 0u; m < M; m++) {
                wts[m] = (float)(0.6 + 1.2 * rng_u01(&seed));
            }
            float *kin = (float *)bkin.contents, *rm = (float *)brm.contents;
            float *tq = (float *)btq.contents;
            for (uint32_t f = 0u; f < B; f++) {
                double atrue[64];
                for (uint32_t m = 0u; m < M; m++) {
                    float lopt = mus[m * 8u + 1u];
                    kin[(f * M + m) * 2u + 0u] = lopt * (float)(0.85 + 0.30 * rng_u01(&seed));
                    kin[(f * M + m) * 2u + 1u] = (float)((rng_u01(&seed) - 0.5) * 0.4);
                    atrue[m] = 0.05 + 0.85 * rng_u01(&seed);
                }
                for (uint32_t d = 0u; d < D; d++) {
                    double ts = 0.0;
                    for (uint32_t m = 0u; m < M; m++) {
                        double rv = (rng_u01(&seed) - 0.5) * 0.1;
                        rm[(f * D + d) * M + m] = (float)rv;
                        ts += rv * (double)mus[m * 8u + 0u] * 0.5 * atrue[m];
                    }
                    tq[f * D + d] = (float)ts;
                }
            }
            bm_biomed_muscle_params mp = bm_biomed_muscle_params_default(B, M, D);
            float *ract = (float *)malloc(B * M * 4u);
            float *rfrc = (float *)malloc(B * M * 4u);
            bm_biomed_info icpu, igpu, ihet;
            CHECK(bm_cpu_biomed_muscle_f32(mus, wts, kin, rm, tq, ract, rfrc,
                                           NULL, NULL, &mp, &icpu) == BM_OK);
            CHECK(bm_gpu_biomed_muscle_f32(cg, bbuf(bmus, 0), bbuf(bwts, 0),
                                           bbuf(bkin, 0), bbuf(brm, 0),
                                           bbuf(btq, 0), bbuf(bact, 0),
                                           bbuf(bfrc, 0), bbuf(bcrv, 0),
                                           bbuf(bres, 0), &mp, &igpu) == BM_OK);
            CHECK(rel_l2_diff(bact.contents, ract, B * M) < 1e-4);
            CHECK(rel_l2_diff(bfrc.contents, rfrc, B * M) < 1e-4);
            CHECK(icpu.counts[3] == igpu.counts[3]);

            CHECK(bm_gpu_biomed_set_split(ch, 0.5f) == BM_OK);
            CHECK(bm_gpu_biomed_muscle_f32(ch, bbuf(bmus, 0), bbuf(bwts, 0),
                                           bbuf(bkin, 0), bbuf(brm, 0),
                                           bbuf(btq, 0), bbuf(bact, 0),
                                           bbuf(bfrc, 0), bnull(), bnull(), &mp,
                                           &ihet) == BM_OK);
            CHECK(ihet.gpu_items > 0u && ihet.cpu_items > 0u);
            CHECK(ihet.counts[3] == icpu.counts[3]);
            CHECK(rel_l2_diff(bfrc.contents, rfrc, B * M) < 1e-4);
            CHECK(bm_gpu_biomed_set_split(ch, 0.0f) == BM_OK);
            free(ract); free(rfrc);
        }
    }

    // --- Pillar 6: 3D Pennes Bio-Heat Heterogeneous Neumann & Dirichlet ---
    {
        const uint32_t nx = 24u, ny = 24u, nz = 16u, N = nx * ny * nz;
        id<MTLBuffer> bti = mk_sh(dev, N * 4u), bki = mk_sh(dev, N * 4u);
        id<MTLBuffer> bom = mk_sh(dev, N * 4u), bqe = mk_sh(dev, N * 4u);
        id<MTLBuffer> bto = mk_sh(dev, N * 4u), bdm = mk_sh(dev, N * 4u);
        id<MTLBuffer> bcm = mk_sh(dev, N * 4u);
        float *ti = (float *)bti.contents, *ki = (float *)bki.contents;
        float *om = (float *)bom.contents, *qe = (float *)bqe.contents;
        for (uint32_t z = 0u; z < nz; z++) {
            for (uint32_t y = 0u; y < ny; y++) {
                for (uint32_t x = 0u; x < nx; x++) {
                    uint32_t i = (z * ny + y) * nx + x;
                    double dx = (double)x - 11.5, dy = (double)y - 11.5,
                           dz = (double)z - 7.5;
                    double r2 = dx * dx + dy * dy + dz * dz;
                    ti[i] = 37.0f;
                    ki[i] = r2 < 25.0 ? 0.62f : 0.48f;
                    om[i] = r2 < 25.0 ? 0.008f : 0.004f;
                    qe[i] = (float)(4.0e6 * exp(-r2 / 12.0));
                }
            }
        }
        bm_biomed_bioheat_params bp =
            bm_biomed_bioheat_params_default(nx, ny, nz, 24u, 0.002f, 0.5f);
        float *rt = (float *)malloc(N * 4u), *rd = (float *)malloc(N * 4u);
        float *rc = (float *)malloc(N * 4u);
        bm_biomed_info icpu, igpu, igpu_null;
        CHECK(bm_cpu_biomed_bioheat_f32(ti, ki, om, qe, NULL, rt, rd, rc, &bp,
                                        &icpu) == BM_OK);
        CHECK(bm_gpu_biomed_bioheat_f32(cg, bbuf(bti, 0), bbuf(bki, 0),
                                        bbuf(bom, 0), bbuf(bqe, 0), bnull(),
                                        bbuf(bto, 0), bbuf(bdm, 0),
                                        bbuf(bcm, 0), &bp, &igpu) == BM_OK);
        CHECK(rel_l2_diff(bto.contents, rt, N) < 1e-5);
        CHECK(rel_l2_diff(bdm.contents, rd, N) < 1e-4);
        CHECK(rel_l2_diff(bcm.contents, rc, N) < 1e-4);
        CHECK(icpu.counts[3] == igpu.counts[3]);

        // Info parity when optional cem43_out is NULL
        CHECK(bm_gpu_biomed_bioheat_f32(cg, bbuf(bti, 0), bbuf(bki, 0),
                                        bbuf(bom, 0), bbuf(bqe, 0), bnull(),
                                        bbuf(bto, 0), bbuf(bdm, 0), bnull(),
                                        &bp, &igpu_null) == BM_OK);
        CHECK(igpu_null.counts[3] == igpu.counts[3]);
        CHECK(fabs(igpu_null.total_value - igpu.total_value) < 1e-6);

        // Dirichlet BC parity
        bp.bc = BM_BIOMED_BC_DIRICHLET;
        CHECK(bm_cpu_biomed_bioheat_f32(ti, ki, om, qe, NULL, rt, rd, NULL, &bp,
                                        NULL) == BM_OK);
        CHECK(bm_gpu_biomed_bioheat_f32(cg, bbuf(bti, 0), bbuf(bki, 0),
                                        bbuf(bom, 0), bbuf(bqe, 0), bnull(),
                                        bbuf(bto, 0), bbuf(bdm, 0), bnull(),
                                        &bp, NULL) == BM_OK);
        CHECK(rel_l2_diff(bto.contents, rt, N) < 1e-5);
        free(rt); free(rd); free(rc);
    }

    bm_gpu_biomed_free(cg);
    bm_gpu_biomed_free(ch);
    bm_gpu_biomed_free(ca);
    bm_gpu_biomed_free(cc);
}

static void test_hw_private_and_errors(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    bm_gpu_biomed *cg = NULL, *ch = NULL, *ca = NULL, *cc = NULL;
    char msg[128] = "";
    CHECK(bm_gpu_biomed_create((__bridge void *)dev, (__bridge void *)q,
                               BM_BIOMED_GPU, &cg, msg, sizeof msg) == BM_OK);
    CHECK(bm_gpu_biomed_create((__bridge void *)dev, (__bridge void *)q,
                               BM_BIOMED_HETERO, &ch, msg, sizeof msg) == BM_OK);
    CHECK(bm_gpu_biomed_create((__bridge void *)dev, (__bridge void *)q,
                               BM_BIOMED_AUTO, &ca, msg, sizeof msg) == BM_OK);
    CHECK(bm_gpu_biomed_create((__bridge void *)dev, (__bridge void *)q,
                               BM_BIOMED_CPU, &cc, msg, sizeof msg) == BM_OK);

    // 4-mode MTLStorageModePrivate matrix on HGO + Cardiac + Muscle
    {
        const uint32_t N = 64u;
        id<MTLBuffer> sh_f = mk_sh(dev, N * 9u * 4u);
        id<MTLBuffer> pv_f = mk_priv(dev, N * 9u * 4u);
        id<MTLBuffer> pv_p = mk_priv(dev, N * 4u);
        id<MTLBuffer> pv_s = mk_priv(dev, N * 6u * 4u);
        id<MTLBuffer> sh_p = mk_sh(dev, N * 4u);
        id<MTLBuffer> sh_s = mk_sh(dev, N * 6u * 4u);
        float *fp = (float *)sh_f.contents;
        for (uint32_t i = 0u; i < N; i++) {
            float *m = fp + i * 9u;
            memset(m, 0, 36u);
            m[0] = 1.2f; m[4] = 1.1f; m[8] = 0.9f;
        }
        upload_private(q, sh_f, pv_f, N * 9u * 4u);
        bm_biomed_hgo_params hp = bm_biomed_hgo_params_default(N);
        CHECK(bm_gpu_biomed_hgo_f32(cg, bbuf(pv_f, 0), bnull(), bbuf(pv_p, 0),
                                    bbuf(pv_s, 0), bnull(), bnull(), bnull(),
                                    &hp, NULL) == BM_OK);
        CHECK(bm_gpu_biomed_hgo_f32(ca, bbuf(pv_f, 0), bnull(), bbuf(pv_p, 0),
                                    bbuf(pv_s, 0), bnull(), bnull(), bnull(),
                                    &hp, NULL) == BM_OK);
        CHECK(bm_gpu_biomed_hgo_f32(cc, bbuf(pv_f, 0), bnull(), bbuf(sh_p, 0),
                                    bbuf(sh_s, 0), bnull(), bnull(), bnull(),
                                    &hp, NULL) == BM_ERR_ARG);
        CHECK(bm_gpu_biomed_hgo_f32(ch, bbuf(sh_f, 0), bnull(), bbuf(pv_p, 0),
                                    bbuf(sh_s, 0), bnull(), bnull(), bnull(),
                                    &hp, NULL) == BM_ERR_ARG);
        download_private(q, pv_p, sh_p, N * 4u);
        CHECK(((float *)sh_p.contents)[0] > 0.0f);

        // GPU NONFINITE > RANGE priority (det < 0 at pt 0, NaN at pt 1)
        fp[0] = -1.0f;
        fp[9u + 4u] = NAN;
        CHECK(bm_gpu_biomed_hgo_f32(cg, bbuf(sh_f, 0), bnull(), bbuf(sh_p, 0),
                                    bbuf(sh_s, 0), bnull(), bnull(), bnull(),
                                    &hp, NULL) == BM_ERR_NONFINITE);
        fp[9u + 4u] = 1.1f;
        CHECK(bm_gpu_biomed_hgo_f32(cg, bbuf(sh_f, 0), bnull(), bbuf(sh_p, 0),
                                    bbuf(sh_s, 0), bnull(), bnull(), bnull(),
                                    &hp, NULL) == BM_ERR_RANGE);
        // Undersized / unaligned / overlap checks BEFORE CPU branch
        CHECK(bm_gpu_biomed_hgo_f32(cc, bbuf(sh_f, 2u), bnull(), bbuf(sh_p, 0),
                                    bbuf(sh_s, 0), bnull(), bnull(), bnull(),
                                    &hp, NULL) == BM_ERR_ARG);
    }

    // Muscle GPU Pass-1 RANGE + Pass-2 NONFINITE -> must return NONFINITE!
    // Also verifies zero deadlock on single-thread NaN inside multi-SG kernel.
    {
        const uint32_t B = 8u, M = 8u, D = 2u;
        id<MTLBuffer> bmus = mk_sh(dev, M * 8u * 4u);
        id<MTLBuffer> bkin = mk_sh(dev, B * M * 2u * 4u);
        id<MTLBuffer> brm = mk_sh(dev, B * D * M * 4u);
        id<MTLBuffer> btq = mk_sh(dev, B * D * 4u);
        id<MTLBuffer> bact = mk_sh(dev, B * M * 4u);
        id<MTLBuffer> bfrc = mk_sh(dev, B * M * 4u);
        uint64_t seed = 18560ull;
        fill_muscles((float *)bmus.contents, M, &seed);
        float *mus = (float *)bmus.contents, *kin = (float *)bkin.contents;
        memset(brm.contents, 0, B * D * M * 4u);
        memset(btq.contents, 0, B * D * 4u);
        for (uint32_t i = 0u; i < B * M; i++) {
            kin[2u * i] = 0.1f;
            kin[2u * i + 1u] = 0.0f;
        }
        mus[0] = -10.0f; // Pass-1 RANGE
        kin[2u * (B * M - 1u)] = NAN; // Pass-2 NONFINITE on single thread!
        bm_biomed_muscle_params mp = bm_biomed_muscle_params_default(B, M, D);
        CHECK(bm_gpu_biomed_muscle_f32(cg, bbuf(bmus, 0), bnull(),
                                       bbuf(bkin, 0), bbuf(brm, 0),
                                       bbuf(btq, 0), bbuf(bact, 0),
                                       bbuf(bfrc, 0), bnull(), bnull(), &mp,
                                       NULL) == BM_ERR_NONFINITE);
        kin[2u * (B * M - 1u)] = 0.1f;
        CHECK(bm_gpu_biomed_muscle_f32(cg, bbuf(bmus, 0), bnull(),
                                       bbuf(bkin, 0), bbuf(brm, 0),
                                       bbuf(btq, 0), bbuf(bact, 0),
                                       bbuf(bfrc, 0), bnull(), bnull(), &mp,
                                       NULL) == BM_ERR_RANGE);
        // Single-thread NaN in valid muscles -> zero deadlock, BM_ERR_NONFINITE
        mus[0] = 1000.0f;
        kin[6u] = NAN;
        CHECK(bm_gpu_biomed_muscle_f32(cg, bbuf(bmus, 0), bnull(),
                                       bbuf(bkin, 0), bbuf(brm, 0),
                                       bbuf(btq, 0), bbuf(bact, 0),
                                       bbuf(bfrc, 0), bnull(), bnull(), &mp,
                                       NULL) == BM_ERR_NONFINITE);
    }

    // Hemodyn persistent TG256 single-thread NaN zero-deadlock + NONFINITE > RANGE
    {
        const uint32_t B = 4u, nc = 32u;
        id<MTLBuffer> bves = mk_sh(dev, B * 8u * 4u);
        id<MTLBuffer> bai = mk_sh(dev, B * nc * 4u);
        id<MTLBuffer> bqi = mk_sh(dev, B * nc * 4u);
        id<MTLBuffer> bao = mk_sh(dev, B * nc * 4u);
        id<MTLBuffer> bqo = mk_sh(dev, B * nc * 4u);
        id<MTLBuffer> bpo = mk_sh(dev, B * nc * 4u);
        float *vp = (float *)bves.contents;
        float *ai = (float *)bai.contents;
        memset(bqi.contents, 0, B * nc * 4u);
        for (uint32_t v = 0u; v < B; v++) {
            vp[v * 8u + 0u] = 3e-4f; vp[v * 8u + 1u] = 1e6f;
            vp[v * 8u + 2u] = 2e7f;  vp[v * 8u + 3u] = 8e7f;
            vp[v * 8u + 4u] = 1e-8f; vp[v * 8u + 5u] = 0.0f;
            vp[v * 8u + 6u] = 0.0f;  vp[v * 8u + 7u] = 0.0f;
            for (uint32_t c = 0u; c < nc; c++) ai[v * nc + c] = 3e-4f;
        }
        ai[3u] = -1.0f;  // RANGE
        ai[31u] = NAN;   // NONFINITE in single thread
        bm_biomed_hemodyn_params hp =
            bm_biomed_hemodyn_params_default(B, nc, 8u, 0.01f, 3e-4f);
        CHECK(bm_gpu_biomed_hemodyn_f32(cg, bbuf(bves, 0), bbuf(bai, 0),
                                        bbuf(bqi, 0), bnull(), bnull(),
                                        bbuf(bao, 0), bbuf(bqo, 0),
                                        bbuf(bpo, 0), bnull(), bnull(), &hp,
                                        NULL) == BM_ERR_NONFINITE);
        ai[31u] = 3e-4f;
        CHECK(bm_gpu_biomed_hemodyn_f32(cg, bbuf(bves, 0), bbuf(bai, 0),
                                        bbuf(bqi, 0), bnull(), bnull(),
                                        bbuf(bao, 0), bbuf(bqo, 0),
                                        bbuf(bpo, 0), bnull(), bnull(), &hp,
                                        NULL) == BM_ERR_RANGE);
    }

    // Bioheat Pass-1 RANGE early-return preserved through Pass 2 + private check
    {
        const uint32_t n = 8u, N = n * n * n;
        id<MTLBuffer> bti = mk_sh(dev, N * 4u), bki = mk_sh(dev, N * 4u);
        id<MTLBuffer> bto = mk_sh(dev, N * 4u), bdm = mk_sh(dev, N * 4u);
        id<MTLBuffer> pv_t = mk_priv(dev, N * 4u);
        float *ti = (float *)bti.contents, *ki = (float *)bki.contents;
        for (uint32_t i = 0u; i < N; i++) {
            ti[i] = 37.0f;
            ki[i] = 0.5f;
        }
        ki[7u] = -1.0f; // RANGE -> must not turn into NONFINITE in Pass 2
        bm_biomed_bioheat_params bp =
            bm_biomed_bioheat_params_default(n, n, n, 4u, 0.002f, 0.2f);
        CHECK(bm_gpu_biomed_bioheat_f32(cg, bbuf(bti, 0), bbuf(bki, 0), bnull(),
                                        bnull(), bnull(), bbuf(bto, 0),
                                        bbuf(bdm, 0), bnull(), &bp, NULL) ==
              BM_ERR_RANGE);
        CHECK(bm_gpu_biomed_bioheat_f32(cc, bbuf(pv_t, 0), bnull(), bnull(),
                                        bnull(), bnull(), bbuf(bto, 0),
                                        bbuf(bdm, 0), bnull(), &bp, NULL) ==
              BM_ERR_ARG);
    }

    bm_gpu_biomed_free(cg);
    bm_gpu_biomed_free(ch);
    bm_gpu_biomed_free(ca);
    bm_gpu_biomed_free(cc);
}

static void test_hw_single_cb_encode(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    bm_gpu_biomed *cg = NULL;
    char msg[128] = "";
    CHECK(bm_gpu_biomed_create((__bridge void *)dev, (__bridge void *)q,
                               BM_BIOMED_GPU, &cg, msg, sizeof msg) == BM_OK);
    const size_t off4 = 4u, tail = 64u, sum_b = BM_BIOMED_SUMMARY_WORDS * 4u;

    // 1. Cardiac buffers at off4 = 4
    const uint32_t cn = 16u, cN = cn * cn;
    id<MTLBuffer> c_vi = mk_canary(dev, off4, cN * 4u, tail);
    id<MTLBuffer> c_wi = mk_canary(dev, off4, cN * 4u, tail);
    id<MTLBuffer> c_vo = mk_canary(dev, off4, cN * 4u, tail);
    id<MTLBuffer> c_wo = mk_canary(dev, off4, cN * 4u, tail);
    id<MTLBuffer> c_sum = mk_canary(dev, off4, sum_b, tail);
    memset((uint8_t *)c_vi.contents + off4, 0, cN * 4u);
    memset((uint8_t *)c_wi.contents + off4, 0, cN * 4u);
    ((float *)((uint8_t *)c_vi.contents + off4))[0] = 0.8f;
    bm_biomed_cardiac_params cp =
        bm_biomed_cardiac_params_default(cn, cn, 1u, 8u, 0.1f, 0.02f);

    // 2. Hemodyn buffers at off4 = 4
    const uint32_t hB = 8u, hC = 32u;
    id<MTLBuffer> h_ves = mk_canary(dev, off4, hB * 8u * 4u, tail);
    id<MTLBuffer> h_ai = mk_canary(dev, off4, hB * hC * 4u, tail);
    id<MTLBuffer> h_qi = mk_canary(dev, off4, hB * hC * 4u, tail);
    id<MTLBuffer> h_ao = mk_canary(dev, off4, hB * hC * 4u, tail);
    id<MTLBuffer> h_qo = mk_canary(dev, off4, hB * hC * 4u, tail);
    id<MTLBuffer> h_po = mk_canary(dev, off4, hB * hC * 4u, tail);
    id<MTLBuffer> h_sum = mk_canary(dev, off4, sum_b, tail);
    {
        float *vp = (float *)((uint8_t *)h_ves.contents + off4);
        float *ai = (float *)((uint8_t *)h_ai.contents + off4);
        memset((uint8_t *)h_qi.contents + off4, 0, hB * hC * 4u);
        for (uint32_t v = 0u; v < hB; v++) {
            vp[v * 8u + 0u] = 3e-4f; vp[v * 8u + 1u] = 1e6f;
            vp[v * 8u + 2u] = 2e7f;  vp[v * 8u + 3u] = 8e7f;
            vp[v * 8u + 4u] = 1e-8f; vp[v * 8u + 5u] = 0.0f;
            vp[v * 8u + 6u] = 0.0f;  vp[v * 8u + 7u] = 0.0f;
            for (uint32_t c = 0u; c < hC; c++) ai[v * hC + c] = 3e-4f;
        }
    }
    bm_biomed_hemodyn_params hp =
        bm_biomed_hemodyn_params_default(hB, hC, 8u, 0.01f, 3e-4f);

    // 3. HGO buffers at off4 = 4
    const uint32_t gN = 32u;
    id<MTLBuffer> g_fi = mk_canary(dev, off4, gN * 9u * 4u, tail);
    id<MTLBuffer> g_ps = mk_canary(dev, off4, gN * 4u, tail);
    id<MTLBuffer> g_sg = mk_canary(dev, off4, gN * 6u * 4u, tail);
    id<MTLBuffer> g_tn = mk_canary(dev, off4, gN * 36u * 4u, tail);
    id<MTLBuffer> g_sum = mk_canary(dev, off4, sum_b, tail);
    {
        float *fp = (float *)((uint8_t *)g_fi.contents + off4);
        memset(fp, 0, gN * 9u * 4u);
        for (uint32_t i = 0u; i < gN; i++) {
            fp[i * 9u + 0u] = 1.2f; fp[i * 9u + 4u] = 1.1f; fp[i * 9u + 8u] = 0.9f;
        }
    }
    bm_biomed_hgo_params gp = bm_biomed_hgo_params_default(gN);

    // 4. PBPK buffers at off4 = 4
    const uint32_t pB = 16u;
    id<MTLBuffer> p_pt = mk_canary(dev, off4, pB * 24u * 4u, tail);
    id<MTLBuffer> p_ds = mk_canary(dev, off4, pB * 4u * 4u, tail);
    id<MTLBuffer> p_so = mk_canary(dev, off4, pB * 10u * 4u, tail);
    id<MTLBuffer> p_mo = mk_canary(dev, off4, pB * 8u * 4u, tail);
    id<MTLBuffer> p_sum = mk_canary(dev, off4, sum_b, tail);
    for (uint32_t b = 0u; b < pB; b++) {
        fill_human_pbpk((float *)((uint8_t *)p_pt.contents + off4) + b * 24u,
                        (float *)((uint8_t *)p_ds.contents + off4) + b * 4u,
                        1.0);
    }
    bm_biomed_pbpk_params pp = bm_biomed_pbpk_params_default(pB, 32u, 0.1f);

    // 5. Muscle buffers at off4 = 4
    const uint32_t mB = 16u, mM = 12u, mD = 4u;
    id<MTLBuffer> m_mu = mk_canary(dev, off4, mM * 8u * 4u, tail);
    id<MTLBuffer> m_kn = mk_canary(dev, off4, mB * mM * 2u * 4u, tail);
    id<MTLBuffer> m_rm = mk_canary(dev, off4, mB * mD * mM * 4u, tail);
    id<MTLBuffer> m_tq = mk_canary(dev, off4, mB * mD * 4u, tail);
    id<MTLBuffer> m_ac = mk_canary(dev, off4, mB * mM * 4u, tail);
    id<MTLBuffer> m_fr = mk_canary(dev, off4, mB * mM * 4u, tail);
    id<MTLBuffer> m_sum = mk_canary(dev, off4, sum_b, tail);
    {
        uint64_t seed = 18570ull;
        float *mus = (float *)((uint8_t *)m_mu.contents + off4);
        fill_muscles(mus, mM, &seed);
        float *kin = (float *)((uint8_t *)m_kn.contents + off4);
        float *rm = (float *)((uint8_t *)m_rm.contents + off4);
        float *tq = (float *)((uint8_t *)m_tq.contents + off4);
        for (uint32_t f = 0u; f < mB; f++) {
            for (uint32_t m = 0u; m < mM; m++) {
                kin[(f * mM + m) * 2u + 0u] = mus[m * 8u + 1u];
                kin[(f * mM + m) * 2u + 1u] = 0.0f;
            }
            for (uint32_t d = 0u; d < mD; d++) {
                double ts = 0.0;
                for (uint32_t m = 0u; m < mM; m++) {
                    float rv = (m % mD == d) ? 0.04f : 0.005f;
                    rm[(f * mD + d) * mM + m] = rv;
                    ts += (double)rv * (double)mus[m * 8u + 0u] * 0.25;
                }
                tq[f * mD + d] = (float)ts;
            }
        }
    }
    bm_biomed_muscle_params mp = bm_biomed_muscle_params_default(mB, mM, mD);

    // 6. Bioheat buffers at off4 = 4
    const uint32_t bn = 8u, bN = bn * bn * bn;
    id<MTLBuffer> b_ti = mk_canary(dev, off4, bN * 4u, tail);
    id<MTLBuffer> b_to = mk_canary(dev, off4, bN * 4u, tail);
    id<MTLBuffer> b_dm = mk_canary(dev, off4, bN * 4u, tail);
    id<MTLBuffer> b_cm = mk_canary(dev, off4, bN * 4u, tail);
    id<MTLBuffer> b_sum = mk_canary(dev, off4, sum_b, tail);
    {
        float *ti = (float *)((uint8_t *)b_ti.contents + off4);
        for (uint32_t i = 0u; i < bN; i++) ti[i] = 43.0f;
    }
    bm_biomed_bioheat_params bp =
        bm_biomed_bioheat_params_default(bn, bn, bn, 6u, 0.002f, 1.0f);

    // Compose ALL 6 _encode calls in ONE single MTLCommandBuffer!
    id<MTLCommandBuffer> cb = [q commandBuffer];
    CHECK(bm_gpu_biomed_cardiac_f32_encode(
              cg, (__bridge void *)cb, bbuf(c_vi, off4), bbuf(c_wi, off4),
              bnull(), bnull(), bbuf(c_vo, off4), bbuf(c_wo, off4), bnull(),
              bnull(), bbuf(c_sum, off4), &cp) == BM_OK);
    CHECK(bm_gpu_biomed_hemodyn_f32_encode(
              cg, (__bridge void *)cb, bbuf(h_ves, off4), bbuf(h_ai, off4),
              bbuf(h_qi, off4), bnull(), bnull(), bbuf(h_ao, off4),
              bbuf(h_qo, off4), bbuf(h_po, off4), bnull(), bnull(),
              bbuf(h_sum, off4), &hp) == BM_OK);
    CHECK(bm_gpu_biomed_hgo_f32_encode(
              cg, (__bridge void *)cb, bbuf(g_fi, off4), bnull(),
              bbuf(g_ps, off4), bbuf(g_sg, off4), bnull(), bnull(),
              bbuf(g_tn, off4), bbuf(g_sum, off4), &gp) == BM_OK);
    CHECK(bm_gpu_biomed_pbpk_f32_encode(
              cg, (__bridge void *)cb, bbuf(p_pt, off4), bbuf(p_ds, off4),
              bnull(), bbuf(p_so, off4), bbuf(p_mo, off4), bnull(), bnull(),
              bbuf(p_sum, off4), &pp) == BM_OK);
    CHECK(bm_gpu_biomed_muscle_f32_encode(
              cg, (__bridge void *)cb, bbuf(m_mu, off4), bnull(),
              bbuf(m_kn, off4), bbuf(m_rm, off4), bbuf(m_tq, off4),
              bbuf(m_ac, off4), bbuf(m_fr, off4), bnull(), bnull(),
              bbuf(m_sum, off4), &mp) == BM_OK);
    CHECK(bm_gpu_biomed_bioheat_f32_encode(
              cg, (__bridge void *)cb, bbuf(b_ti, off4), bnull(), bnull(),
              bnull(), bnull(), bbuf(b_to, off4), bbuf(b_dm, off4),
              bbuf(b_cm, off4), bbuf(b_sum, off4), &bp) == BM_OK);
    // Pre-encoder atomicity: bad call on same CB returns BM_ERR_ARG without poisoning CB
    CHECK(bm_gpu_biomed_hgo_f32_encode(
              cg, (__bridge void *)cb, bbuf(g_fi, 2u), bnull(),
              bbuf(g_ps, off4), bbuf(g_sg, off4), bnull(), bnull(), bnull(),
              bnull(), &gp) == BM_ERR_ARG);
    [cb commit];
    [cb waitUntilCompleted];
    CHECK(cb.status == MTLCommandBufferStatusCompleted);

    // Check every single 0xA5 guard canary and summary status word == 0.0f
    check_canary(c_vo, off4, cN * 4u, tail);
    check_canary(c_wo, off4, cN * 4u, tail);
    check_canary(c_sum, off4, sum_b, tail);
    check_canary(h_ao, off4, hB * hC * 4u, tail);
    check_canary(h_qo, off4, hB * hC * 4u, tail);
    check_canary(h_po, off4, hB * hC * 4u, tail);
    check_canary(h_sum, off4, sum_b, tail);
    check_canary(g_ps, off4, gN * 4u, tail);
    check_canary(g_sg, off4, gN * 6u * 4u, tail);
    check_canary(g_tn, off4, gN * 36u * 4u, tail);
    check_canary(g_sum, off4, sum_b, tail);
    check_canary(p_so, off4, pB * 10u * 4u, tail);
    check_canary(p_mo, off4, pB * 8u * 4u, tail);
    check_canary(p_sum, off4, sum_b, tail);
    check_canary(m_ac, off4, mB * mM * 4u, tail);
    check_canary(m_fr, off4, mB * mM * 4u, tail);
    check_canary(m_sum, off4, sum_b, tail);
    check_canary(b_to, off4, bN * 4u, tail);
    check_canary(b_dm, off4, bN * 4u, tail);
    check_canary(b_cm, off4, bN * 4u, tail);
    check_canary(b_sum, off4, sum_b, tail);

    id<MTLBuffer> sums[6] = {c_sum, h_sum, g_sum, p_sum, m_sum, b_sum};
    for (int k = 0; k < 6; k++) {
        const float *sw = (const float *)((const uint8_t *)sums[k].contents + off4);
        CHECK(sw[3] == 0.0f);
    }

    // 10 concurrent in-flight CBs exercising scratch pool > BIO_POOL_KEEP (8)
    id<MTLCommandBuffer> cbs[10];
    for (int k = 0; k < 10; k++) {
        cbs[k] = [q commandBuffer];
        CHECK(bm_gpu_biomed_hgo_f32_encode(
                  cg, (__bridge void *)cbs[k], bbuf(g_fi, off4), bnull(),
                  bbuf(g_ps, off4), bbuf(g_sg, off4), bnull(), bnull(), bnull(),
                  bnull(), &gp) == BM_OK);
        [cbs[k] commit];
    }
    for (int k = 0; k < 10; k++) {
        [cbs[k] waitUntilCompleted];
        CHECK(cbs[k].status == MTLCommandBufferStatusCompleted);
    }

    bm_gpu_biomed_free(cg);
}

static void test_hw_hetero_splits(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    bm_gpu_biomed *ch = NULL;
    char msg[128] = "";
    CHECK(bm_gpu_biomed_create((__bridge void *)dev, (__bridge void *)q,
                               BM_BIOMED_HETERO, &ch, msg, sizeof msg) == BM_OK);

    // Invalid split overrides
    CHECK(bm_gpu_biomed_set_split(NULL, 0.5f) == BM_ERR_ARG);
    CHECK(bm_gpu_biomed_set_split(ch, NAN) == BM_ERR_NONFINITE);
    CHECK(bm_gpu_biomed_set_split(ch, -0.1f) == BM_ERR_RANGE);
    CHECK(bm_gpu_biomed_set_split(ch, 1.0f) == BM_ERR_RANGE);

    // Extreme 0.01 / 0.50 / 0.99 splits + off4 = 4 unaligned fallback + 66-call recalibration
    const uint32_t N = 512u;
    id<MTLBuffer> bf = mk_sh(dev, N * 9u * 4u + 64u);
    id<MTLBuffer> bps = mk_sh(dev, N * 4u + 64u);
    id<MTLBuffer> bsg = mk_sh(dev, N * 6u * 4u + 64u);
    float *fp = (float *)bf.contents;
    memset(fp, 0, N * 9u * 4u + 64u);
    for (uint32_t i = 0u; i < N; i++) {
        fp[i * 9u + 0u] = 1.2f; fp[i * 9u + 4u] = 1.1f; fp[i * 9u + 8u] = 0.9f;
    }
    bm_biomed_hgo_params hp = bm_biomed_hgo_params_default(N);
    float *ref_psi = (float *)malloc(N * 4u);
    float *ref_sig = (float *)malloc(N * 6u * 4u);
    CHECK(bm_cpu_biomed_hgo_f32(fp, NULL, ref_psi, ref_sig, NULL, NULL, NULL,
                                &hp, NULL) == BM_OK);

    const float splits[3] = {0.01f, 0.50f, 0.99f};
    for (int s = 0; s < 3; s++) {
        bm_biomed_info inf;
        CHECK(bm_gpu_biomed_set_split(ch, splits[s]) == BM_OK);
        CHECK(bm_gpu_biomed_hgo_f32(ch, bbuf(bf, 0), bnull(), bbuf(bps, 0),
                                    bbuf(bsg, 0), bnull(), bnull(), bnull(),
                                    &hp, &inf) == BM_OK);
        CHECK(inf.gpu_items > 0u && inf.cpu_items > 0u);
        CHECK(rel_l2_diff(bps.contents, ref_psi, N) < 1e-5);
        CHECK(rel_l2_diff(bsg.contents, ref_sig, N * 6u) < 1e-5);
    }

    // Unaligned off = 4 -> no 128B split exists, falls back cleanly to GPU-only
    bm_biomed_info inf_u;
    CHECK(bm_gpu_biomed_set_split(ch, 0.50f) == BM_OK);
    CHECK(bm_gpu_biomed_hgo_f32(ch, bbuf(bf, 0), bnull(), bbuf(bps, 4u),
                                bbuf(bsg, 4u), bnull(), bnull(), bnull(), &hp,
                                &inf_u) == BM_OK);
    CHECK(inf_u.gpu_items == N && inf_u.cpu_items == 0u);

    // 66-call steady info == NULL adaptive recalibration
    CHECK(bm_gpu_biomed_set_split(ch, 0.0f) == BM_OK);
    for (int c = 0; c < 66; c++) {
        CHECK(bm_gpu_biomed_hgo_f32(ch, bbuf(bf, 0), bnull(), bbuf(bps, 0),
                                    bbuf(bsg, 0), bnull(), bnull(), bnull(),
                                    &hp, NULL) == BM_OK);
    }
    CHECK(rel_l2_diff(bsg.contents, ref_sig, N * 6u) < 1e-5);

    free(ref_psi);
    free(ref_sig);
    bm_gpu_biomed_free(ch);
}

typedef struct hw_tsan_arg {
    id<MTLDevice> dev;
    id<MTLCommandQueue> q;
    bm_gpu_biomed *ctx;
    uint32_t tid;
} hw_tsan_arg;

static void *hw_tsan_worker(void *raw)
{
    hw_tsan_arg *a = (hw_tsan_arg *)raw;
    const uint32_t N = 256u;
    id<MTLBuffer> bf = mk_sh(a->dev, N * 9u * 4u);
    id<MTLBuffer> bps = mk_sh(a->dev, N * 4u);
    id<MTLBuffer> bsg = mk_sh(a->dev, N * 6u * 4u);
    float *fp = (float *)bf.contents;
    memset(fp, 0, N * 9u * 4u);
    for (uint32_t i = 0u; i < N; i++) {
        fp[i * 9u + 0u] = 1.15f; fp[i * 9u + 4u] = 1.05f; fp[i * 9u + 8u] = 0.95f;
    }
    bm_biomed_hgo_params hp = bm_biomed_hgo_params_default(N);
    for (int it = 0; it < 6; it++) {
        if (a->tid == 0u) {
            CHECK(bm_gpu_biomed_set_split(a->ctx, (it & 1) ? 0.5f : 0.0f) ==
                  BM_OK);
        }
        CHECK(bm_gpu_biomed_hgo_f32(a->ctx, bbuf(bf, 0), bnull(), bbuf(bps, 0),
                                    bbuf(bsg, 0), bnull(), bnull(), bnull(),
                                    &hp, NULL) == BM_OK);
        id<MTLCommandBuffer> cb = [a->q commandBuffer];
        CHECK(bm_gpu_biomed_hgo_f32_encode(
                  a->ctx, (__bridge void *)cb, bbuf(bf, 0), bnull(),
                  bbuf(bps, 0), bbuf(bsg, 0), bnull(), bnull(), bnull(),
                  bnull(), &hp) == BM_OK);
        [cb commit];
        [cb waitUntilCompleted];
    }
    return NULL;
}

static void test_hw_tsan_stress(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    bm_gpu_biomed *ch = NULL;
    char msg[128] = "";
    CHECK(bm_gpu_biomed_create((__bridge void *)dev, (__bridge void *)q,
                               BM_BIOMED_HETERO, &ch, msg, sizeof msg) == BM_OK);
    pthread_t th[4];
    hw_tsan_arg args[4];
    for (uint32_t i = 0u; i < 4u; i++) {
        args[i] = (hw_tsan_arg){dev, q, ch, i};
        pthread_create(&th[i], NULL, hw_tsan_worker, &args[i]);
    }
    for (uint32_t i = 0u; i < 4u; i++) pthread_join(th[i], NULL);
    bm_gpu_biomed_free(ch);
}

static void test_cpu_audit_hardening(void)
{
    // 1. Derived-product +Inf guards (1.0f / +Inf == 0.0f blindspot)
    bm_biomed_cardiac_params cp_ovf =
        bm_biomed_cardiac_params_default(8u, 8u, 1u, 2u, 0.1f, 0.01f);
    cp_ovf.dx = 1e25f;
    CHECK(bm_biomed_cardiac_params_check(&cp_ovf) == BM_ERR_RANGE);

    bm_biomed_bioheat_params bp_ovf =
        bm_biomed_bioheat_params_default(4u, 4u, 4u, 2u, 0.002f, 0.05f);
    bp_ovf.dz = 1e25f;
    CHECK(bm_biomed_bioheat_params_check(&bp_ovf) == BM_ERR_RANGE);

    // 2. Hemodyn r2 * cw == +Inf -> BM_ERR_RANGE
    bm_biomed_hemodyn_params hp_ovf =
        bm_biomed_hemodyn_params_default(1u, 8u, 2u, 0.01f, 1e-4f);
    float hv[8] = {1.0f, 1e4f, 100.0f, 1e25f, 1e25f, 0.0f, 5e-5f, 0.0f};
    float ha[8], hq[8], hao[8], hqo[8], hpo[8];
    for (int i = 0; i < 8; i++) {
        ha[i] = 1.0f;
        hq[i] = 0.0f;
    }
    CHECK(bm_cpu_biomed_hemodyn_f32(hv, ha, hq, NULL, NULL, hao, hqo, hpo, NULL,
                                    NULL, &hp_ovf, NULL) == BM_ERR_RANGE);

    // 3. PBPK vk_* == +Inf -> BM_ERR_RANGE; huge Vmax/Km -> clean finite
    bm_biomed_pbpk_params pp_ovf = bm_biomed_pbpk_params_default(1u, 4u, 1u);
    float pat_ovf[24] = {1.5f, 3.0f, 1e25f, 0.3f, 0.5f, 10.0f, 40.0f, 1.5f,
                         1.2f, 0.3f, 2.0f,  1e25f, 1.0f, 1.0f,  1.0f,  1.0f,
                         1.0f, 0.1f, 0.0f,  1.0f,  0.1f, 0.5f,  1.0f,  1.0f};
    float dos[4] = {100.0f, 0.0f, 0.0f, 1.0f};
    float pst[10], pmet[8];
    CHECK(bm_cpu_biomed_pbpk_f32(pat_ovf, dos, NULL, pst, pmet, NULL, NULL,
                                 &pp_ovf, NULL) == BM_ERR_RANGE);

    float pat_mm[24] = {1.5f, 3.0f, 1.8f, 0.3f, 0.5f, 10.0f, 40.0f, 1.5f,
                        1.2f, 0.3f, 2.0f, 1.5f, 1.0f, 1.0f,  1.0f,  1.0f,
                        1.0f, 0.1f, 1e20f, 1e20f, 0.1f, 0.5f, 1.0f, 1.0f};
    CHECK(bm_cpu_biomed_pbpk_f32(pat_mm, dos, NULL, pst, pmet, NULL, NULL,
                                 &pp_ovf, NULL) == BM_OK);
    for (int i = 0; i < 10; i++) CHECK(isfinite(pst[i]));
    for (int i = 0; i < 8; i++) CHECK(isfinite(pmet[i]));

    // 4. Muscle vmax * lopt == +Inf -> BM_ERR_RANGE; reserve_reg == 0 with
    // tiny s_a (s_a^2 underflows in FP32) -> BM_OK with zero NaN
    bm_biomed_muscle_params mp_ovf =
        bm_biomed_muscle_params_default(1u, 2u, 1u);
    float mus_ovf[16] = {100.0f, 1e25f, 1e25f, 0.0f, 0.5f, 1.5f, 4.0f, 0.6f,
                         100.0f, 0.1f,  10.0f, 0.0f, 0.5f, 1.5f, 4.0f, 0.6f};
    float mkin[4] = {0.1f, 0.0f, 0.1f, 0.0f};
    float mrm[2] = {0.05f, -0.05f};
    float mtau[1] = {1.0f};
    float mact[2], mfrc[2], mres[1];
    CHECK(bm_cpu_biomed_muscle_f32(mus_ovf, NULL, mkin, mrm, mtau, mact, mfrc,
                                   NULL, mres, &mp_ovf, NULL) == BM_ERR_RANGE);

    float mus_tiny[16] = {1.0f, 0.1f, 10.0f, 0.0f, 0.5f, 1.5f, 4.0f, 0.6f,
                          1.0f, 0.1f, 10.0f, 0.0f, 0.5f, 1.5f, 4.0f, 0.6f};
    float mrm_tiny[2] = {1e-25f, -1e-25f};
    float mtau_tiny[1] = {0.5e-25f};
    mp_ovf.reserve_reg = 0.0f;
    CHECK(bm_cpu_biomed_muscle_f32(mus_tiny, NULL, mkin, mrm_tiny, mtau_tiny,
                                   mact, mfrc, NULL, mres, &mp_ovf,
                                   NULL) == BM_OK);
    CHECK(isfinite(mact[0]) && isfinite(mact[1]) && isfinite(mres[0]));
}

static void test_hw_audit_hardening(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    bm_gpu_biomed *cg = NULL;
    char msg[128] = "";
    CHECK(bm_gpu_biomed_create((__bridge void *)dev, (__bridge void *)q,
                               BM_BIOMED_GPU, &cg, msg, sizeof msg) == BM_OK);

    // 1. GPU HGO cbrt near FLT_MAX (F = diag(6.6e12f) -> det ~= 2.875e38f)
    {
        bm_biomed_hgo_params hp = bm_biomed_hgo_params_default(1u);
        hp.mu = 1.0f;
        hp.kappa_bulk = 0.0f;
        hp.k1 = 0.0f;
        hp.k2 = 1.0f;
        id<MTLBuffer> bf = mk_sh(dev, 9u * 4u);
        id<MTLBuffer> bps = mk_sh(dev, 4u);
        id<MTLBuffer> bsg = mk_sh(dev, 6u * 4u);
        float *fp = (float *)bf.contents;
        memset(fp, 0, 9u * 4u);
        fp[0] = 6.6e12f;
        fp[4] = 6.6e12f;
        fp[8] = 6.6e12f;
        CHECK(bm_gpu_biomed_hgo_f32(cg, bbuf(bf, 0), bnull(), bbuf(bps, 0),
                                    bbuf(bsg, 0), bnull(), bnull(), bnull(),
                                    &hp, NULL) == BM_OK);
        float psi_v = ((float *)bps.contents)[0];
        float *sg_v = (float *)bsg.contents;
        CHECK(isfinite(psi_v) && fabsf(psi_v) < 1e-4f);
        for (int k = 0; k < 6; k++) CHECK(isfinite(sg_v[k]));
    }

    // 2. GPU Hemodyn r2 * cw == +Inf -> BM_ERR_RANGE
    {
        bm_biomed_hemodyn_params hp =
            bm_biomed_hemodyn_params_default(1u, 8u, 2u, 0.01f, 1e-4f);
        id<MTLBuffer> bv = mk_sh(dev, 8u * 4u);
        id<MTLBuffer> ba = mk_sh(dev, 8u * 4u);
        id<MTLBuffer> bq = mk_sh(dev, 8u * 4u);
        id<MTLBuffer> bao = mk_sh(dev, 8u * 4u);
        id<MTLBuffer> bqo = mk_sh(dev, 8u * 4u);
        id<MTLBuffer> bpo = mk_sh(dev, 8u * 4u);
        float hv[8] = {1.0f, 1e4f, 100.0f, 1e25f, 1e25f, 0.0f, 5e-5f, 0.0f};
        memcpy(bv.contents, hv, sizeof hv);
        float *ap = (float *)ba.contents, *qp = (float *)bq.contents;
        for (int i = 0; i < 8; i++) {
            ap[i] = 1.0f;
            qp[i] = 0.0f;
        }
        CHECK(bm_gpu_biomed_hemodyn_f32(
                  cg, bbuf(bv, 0), bbuf(ba, 0), bbuf(bq, 0), bnull(), bnull(),
                  bbuf(bao, 0), bbuf(bqo, 0), bbuf(bpo, 0), bnull(), bnull(),
                  &hp, NULL) == BM_ERR_RANGE);
    }

    // 3. GPU PBPK vk_* == +Inf -> BM_ERR_RANGE; huge Vmax/Km -> matches CPU
    {
        bm_biomed_pbpk_params pp = bm_biomed_pbpk_params_default(1u, 4u, 1u);
        id<MTLBuffer> bp = mk_sh(dev, 24u * 4u);
        id<MTLBuffer> bd = mk_sh(dev, 4u * 4u);
        id<MTLBuffer> bs = mk_sh(dev, 10u * 4u);
        id<MTLBuffer> bm_buf = mk_sh(dev, 8u * 4u);
        float pat_ovf[24] = {1.5f, 3.0f, 1e25f, 0.3f, 0.5f, 10.0f, 40.0f, 1.5f,
                             1.2f, 0.3f, 2.0f,  1e25f, 1.0f, 1.0f,  1.0f,  1.0f,
                             1.0f, 0.1f, 0.0f,  1.0f,  0.1f, 0.5f,  1.0f,  1.0f};
        float dos[4] = {100.0f, 0.0f, 0.0f, 1.0f};
        memcpy(bp.contents, pat_ovf, sizeof pat_ovf);
        memcpy(bd.contents, dos, sizeof dos);
        CHECK(bm_gpu_biomed_pbpk_f32(cg, bbuf(bp, 0), bbuf(bd, 0), bnull(),
                                     bbuf(bs, 0), bbuf(bm_buf, 0), bnull(),
                                     bnull(), &pp, NULL) == BM_ERR_RANGE);

        float pat_mm[24] = {1.5f, 3.0f, 1.8f, 0.3f, 0.5f, 10.0f, 40.0f, 1.5f,
                            1.2f, 0.3f, 2.0f, 1.5f, 1.0f, 1.0f,  1.0f,  1.0f,
                            1.0f, 0.1f, 1e20f, 1e20f, 0.1f, 0.5f, 1.0f, 1.0f};
        memcpy(bp.contents, pat_mm, sizeof pat_mm);
        CHECK(bm_gpu_biomed_pbpk_f32(cg, bbuf(bp, 0), bbuf(bd, 0), bnull(),
                                     bbuf(bs, 0), bbuf(bm_buf, 0), bnull(),
                                     bnull(), &pp, NULL) == BM_OK);
        float ref_st[10], ref_met[8];
        CHECK(bm_cpu_biomed_pbpk_f32(pat_mm, dos, NULL, ref_st, ref_met, NULL,
                                     NULL, &pp, NULL) == BM_OK);
        CHECK(rel_l2_diff((const float *)bs.contents, ref_st, 10u) < 1e-4);
        CHECK(rel_l2_diff((const float *)bm_buf.contents, ref_met, 8u) < 1e-4);
    }

    // 4. GPU Muscle vmax*lopt == +Inf -> BM_ERR_RANGE; tiny s_a with
    // reserve_reg == 0 -> BM_OK (no 0/0 NaN)
    {
        bm_biomed_muscle_params mp = bm_biomed_muscle_params_default(1u, 2u, 1u);
        mp.reserve_reg = 0.0f;
        id<MTLBuffer> bmus = mk_sh(dev, 16u * 4u);
        id<MTLBuffer> bkin = mk_sh(dev, 4u * 4u);
        id<MTLBuffer> brm = mk_sh(dev, 2u * 4u);
        id<MTLBuffer> btau = mk_sh(dev, 4u);
        id<MTLBuffer> bact = mk_sh(dev, 2u * 4u);
        id<MTLBuffer> bfrc = mk_sh(dev, 2u * 4u);
        id<MTLBuffer> bres = mk_sh(dev, 4u);

        float mus_ovf[16] = {100.0f, 1e25f, 1e25f, 0.0f, 0.5f, 1.5f, 4.0f, 0.6f,
                             100.0f, 0.1f,  10.0f, 0.0f, 0.5f, 1.5f, 4.0f, 0.6f};
        float kin_d[4] = {0.1f, 0.0f, 0.1f, 0.0f};
        float rm_d[2] = {1e-25f, -1e-25f};
        float tau_d[1] = {0.5e-25f};
        memcpy(bmus.contents, mus_ovf, sizeof mus_ovf);
        memcpy(bkin.contents, kin_d, sizeof kin_d);
        memcpy(brm.contents, rm_d, sizeof rm_d);
        memcpy(btau.contents, tau_d, sizeof tau_d);
        CHECK(bm_gpu_biomed_muscle_f32(
                  cg, bbuf(bmus, 0), bnull(), bbuf(bkin, 0), bbuf(brm, 0),
                  bbuf(btau, 0), bbuf(bact, 0), bbuf(bfrc, 0), bnull(),
                  bbuf(bres, 0), &mp, NULL) == BM_ERR_RANGE);

        float mus_tiny[16] = {1.0f, 0.1f, 10.0f, 0.0f, 0.5f, 1.5f, 4.0f, 0.6f,
                              1.0f, 0.1f, 10.0f, 0.0f, 0.5f, 1.5f, 4.0f, 0.6f};
        memcpy(bmus.contents, mus_tiny, sizeof mus_tiny);
        CHECK(bm_gpu_biomed_muscle_f32(
                  cg, bbuf(bmus, 0), bnull(), bbuf(bkin, 0), bbuf(brm, 0),
                  bbuf(btau, 0), bbuf(bact, 0), bbuf(bfrc, 0), bnull(),
                  bbuf(bres, 0), &mp, NULL) == BM_OK);
        float *ao = (float *)bact.contents;
        float *ro = (float *)bres.contents;
        CHECK(isfinite(ao[0]) && isfinite(ao[1]) && isfinite(ro[0]));
    }

    bm_gpu_biomed_free(cg);
}

static bm_biomed_buf make_buf(void *b)
{
    bm_biomed_buf r = {b, 0u};
    return r;
}
#define MB(x) make_buf((__bridge void *)(x))

// AUTO routes by size: a small patch for a few steps is CPU work, a large run
// is GPU work, and private storage always belongs to the GPU.
static void test_hw_auto_routing(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    bm_gpu_biomed *cg = NULL, *ca = NULL, *cc = NULL;
    const bm_biomed_buf nullb = {NULL, 0u};
    char msg[256] = "";
    CHECK(bm_gpu_biomed_create((__bridge void *)dev, (__bridge void *)q,
                               BM_BIOMED_GPU, &cg, msg, sizeof msg) == BM_OK);
    CHECK(bm_gpu_biomed_create((__bridge void *)dev, (__bridge void *)q,
                               BM_BIOMED_AUTO, &ca, msg, sizeof msg) == BM_OK);
    CHECK(bm_gpu_biomed_create((__bridge void *)dev, (__bridge void *)q,
                               BM_BIOMED_CPU, &cc, msg, sizeof msg) == BM_OK);
    if (cg == NULL || ca == NULL || cc == NULL) {
        fprintf(stderr, "Metal init failed: %s\n", msg);
        return;
    }

    // Cardiac: 8x8x1 for 10 steps is CPU work, 128x128x1 for 100 is GPU work.
    {
        // 2560 work is the bound: 16x16x1 for 10 steps sits on it and stays
        // on the CPU, 32x32x1 is over it and goes back to the GPU.
        const uint32_t grids[4][4] = {{8u, 8u, 1u, 10u},
                                      {16u, 16u, 1u, 10u},
                                      {32u, 32u, 1u, 10u},
                                      {128u, 128u, 1u, 100u}};
        for (int s = 0; s < 4; s++) {
            bm_biomed_cardiac_params p = bm_biomed_cardiac_params_default(
                grids[s][0], grids[s][1], grids[s][2], grids[s][3], 0.01f,
                0.01f);
            const uint32_t nx = p.nx, ny = p.ny, nz = p.nz;
            const uint32_t work = nx * ny * nz * p.n_steps;
            const size_t N = (size_t)nx * ny * nz;
            id<MTLBuffer> bv = mk_sh(dev, N * 4u), bw = mk_sh(dev, N * 4u);
            id<MTLBuffer> vo_c = mk_sh(dev, N * 4u), wo_c = mk_sh(dev, N * 4u);
            id<MTLBuffer> at_c = mk_sh(dev, N * 4u), ap_c = mk_sh(dev, N * 4u);
            id<MTLBuffer> vo_a = mk_sh(dev, N * 4u), wo_a = mk_sh(dev, N * 4u);
            id<MTLBuffer> at_a = mk_sh(dev, N * 4u), ap_a = mk_sh(dev, N * 4u);
            memset(bv.contents, 0, N * 4u);
            memset(bw.contents, 0, N * 4u);
            memset(vo_a.contents, 0, N * 4u);
            memset(wo_a.contents, 0, N * 4u);
            bm_biomed_buf bbv = MB(bv);
            bm_biomed_buf bbw = MB(bw);
            bm_biomed_info ic, ia;
            memset(&ic, 0, sizeof ic);
            memset(&ia, 0, sizeof ia);
            CHECK(bm_gpu_biomed_cardiac_f32(
                      cc, bbv, bbw, nullb, nullb, MB(vo_c),
                      MB(wo_c), MB(at_c),
                      MB(ap_c), &p, &ic) == BM_OK);
            CHECK(bm_gpu_biomed_cardiac_f32(
                      ca, bbv, bbw, nullb, nullb, MB(vo_a),
                      MB(wo_a), MB(at_a),
                      MB(ap_a), &p, &ia) == BM_OK);
            if (nz == 1u && work <= 2560u) {
                CHECK(ia.gpu_ns == 0.0);
                CHECK(memcmp(vo_c.contents, vo_a.contents, N * 4u) == 0);
                CHECK(memcmp(wo_c.contents, wo_a.contents, N * 4u) == 0);
                CHECK(memcmp(ap_c.contents, ap_a.contents, N * 4u) == 0);
            } else {
                CHECK(ia.gpu_ns > 0.0);
            }
        }
    }

    // Bioheat: 8x8x4 for 10 steps is CPU work, 64x64x8 for 50 is GPU work.
    {
        // 256 voxels for 10 steps is the bound: 12x12x4 is over it and goes
        // back to the GPU, 64x64x8 stays there.
        const uint32_t grids[3][4] = {{8u, 8u, 4u, 10u},
                                      {12u, 12u, 4u, 10u},
                                      {64u, 64u, 8u, 50u}};
        for (int s = 0; s < 3; s++) {
            bm_biomed_bioheat_params p = bm_biomed_bioheat_params_default(
                grids[s][0], grids[s][1], grids[s][2], grids[s][3], 1e-3f,
                0.01f);
            const size_t N = (size_t)p.nx * p.ny * p.nz;
            id<MTLBuffer> bt = mk_sh(dev, N * 4u), bk = mk_sh(dev, N * 4u);
            id<MTLBuffer> bo = mk_sh(dev, N * 4u), bq = mk_sh(dev, N * 4u);
            id<MTLBuffer> to_c = mk_sh(dev, N * 4u), dr_c = mk_sh(dev, N * 4u);
            id<MTLBuffer> ce_c = mk_sh(dev, N * 4u);
            id<MTLBuffer> to_a = mk_sh(dev, N * 4u), dr_a = mk_sh(dev, N * 4u);
            id<MTLBuffer> ce_a = mk_sh(dev, N * 4u);
            for (size_t i = 0; i < N; i++) {
                ((float *)bt.contents)[i] = 37.0f;
                ((float *)bk.contents)[i] = 0.5f;
                ((float *)bo.contents)[i] = 0.005f;
                ((float *)bq.contents)[i] = (i == N / 2u) ? 1e5f : 0.0f;
            }
            memset(to_a.contents, 0, N * 4u);
            memset(dr_a.contents, 0, N * 4u);
            memset(ce_a.contents, 0, N * 4u);
            bm_biomed_buf bbt = MB(bt);
            bm_biomed_buf bbk = MB(bk);
            bm_biomed_buf bbo = MB(bo);
            bm_biomed_buf bbq = MB(bq);
            bm_biomed_buf nul = {NULL, 0u};
            bm_biomed_info ic, ia;
            memset(&ic, 0, sizeof ic);
            memset(&ia, 0, sizeof ia);
            CHECK(bm_gpu_biomed_bioheat_f32(
                      cc, bbt, bbk, bbo, bbq, nul,
                      MB(to_c), MB(dr_c),
                      MB(ce_c), &p, &ic) == BM_OK);
            CHECK(bm_gpu_biomed_bioheat_f32(
                      ca, bbt, bbk, bbo, bbq, nul,
                      MB(to_a), MB(dr_a),
                      MB(ce_a), &p, &ia) == BM_OK);
            if (p.nx == 8u && p.ny == 8u) {
                CHECK(ia.gpu_ns == 0.0);
                CHECK(memcmp(to_c.contents, to_a.contents, N * 4u) == 0);
                CHECK(memcmp(dr_c.contents, dr_a.contents, N * 4u) == 0);
            } else {
                CHECK(ia.gpu_ns > 0.0);
            }
        }
    }

    // Private storage keeps going to the GPU even at the small size.
    {
        bm_biomed_cardiac_params p =
            bm_biomed_cardiac_params_default(8u, 8u, 1u, 10u, 0.01f, 0.01f);
        const size_t N = 8u * 8u;
        id<MTLBuffer> bv = mk_sh(dev, N * 4u), bw = mk_sh(dev, N * 4u);
        id<MTLBuffer> vo = mk_sh(dev, N * 4u), wo = mk_sh(dev, N * 4u);
        id<MTLBuffer> at = mk_sh(dev, N * 4u);
        id<MTLBuffer> ap =
            [dev newBufferWithLength:N * 4u
                             options:MTLResourceStorageModePrivate];
        memset(bv.contents, 0, N * 4u);
        memset(bw.contents, 0, N * 4u);
        bm_biomed_info ia;
        memset(&ia, 0, sizeof ia);
        CHECK(bm_gpu_biomed_cardiac_f32(
                  ca, MB(bv), MB(bw),
                  nullb, nullb,
                  MB(vo), MB(wo),
                  MB(at), MB(ap), &p,
                  &ia) == BM_OK);
        CHECK(ia.gpu_ns > 0.0);
        CHECK(bm_gpu_biomed_cardiac_f32(
                  cc, MB(bv), MB(bw),
                  nullb, nullb,
                  MB(vo), MB(wo),
                  MB(at), MB(ap), &p,
                  NULL) == BM_ERR_ARG);
    }

    bm_gpu_biomed_free(cg);
    bm_gpu_biomed_free(ca);
    bm_gpu_biomed_free(cc);
}

int main(int argc, char **argv)
{
    int run_hw = (argc > 1 && strcmp(argv[1], "hw") == 0);
    if (!run_hw) {
        test_validation();
        test_cardiac_proofs();
        test_hemodyn_proofs();
        test_hgo_proofs();
        test_pbpk_proofs();
        test_muscle_proofs();
        test_bioheat_proofs();
        test_cpu_tsan_stress();
        test_cpu_audit_hardening();
    } else {
        @autoreleasepool {
            id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
            if (dev == nil) {
                fprintf(stderr, "No Metal device available\n");
                return 77;
            }
            id<MTLCommandQueue> q = [dev newCommandQueue];
            CHECK(q != nil);
            if (q != nil) {
                test_hw_parity(dev, q);
                test_hw_private_and_errors(dev, q);
                test_hw_single_cb_encode(dev, q);
                test_hw_hetero_splits(dev, q);
                test_hw_auto_routing(dev, q);
                test_hw_tsan_stress(dev, q);
                test_hw_audit_hardening(dev, q);
            }
        }
    }
    if (g_failures > 0) {
        fprintf(stderr, "test_biomed (%s): %d failure(s)\n",
                run_hw ? "hw" : "cpu", g_failures);
        return 1;
    }
    printf("test_biomed (%s): PASS\n", run_hw ? "hw" : "cpu");
    return 0;
}
