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

#include <baremetal/baremetal.h>
#include <baremetal/nuclear.h>

static int g_fails = 0;

#define CHECK(cond, fmt, ...)                                                  \
    do {                                                                       \
        if (!(cond)) {                                                         \
            fprintf(stderr, "FAIL %s:%d: " fmt "\n", __func__, __LINE__,       \
                    ##__VA_ARGS__);                                            \
            g_fails++;                                                         \
        }                                                                      \
    } while (0)

#define NUC_PI 3.14159265358979323846264338327950288

static double rel_l2(const float *a, const float *b, size_t n)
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
// Default Valid Parameter Factories
// ---------------------------------------------------------------------------

static bm_nuclear_diff3d_params make_diff3d_p(uint32_t nx, uint32_t ny,
                                              uint32_t nz, uint32_t G)
{
    bm_nuclear_diff3d_params par;
    memset(&par, 0, sizeof par);
    par.nx = nx;
    par.ny = ny;
    par.nz = nz;
    par.n_groups = G;
    par.max_outer = 64u;
    par.n_inner = 4u;
    par.dx = 10.0f;
    par.dy = 10.0f;
    par.dz = 10.0f;
    for (int f = 0; f < 6; f++) {
        par.bc_type[f] = BM_NUCLEAR_BC_ZERO_FLUX;
        par.albedo[f] = 0.0f;
    }
    par.omega = 1.35f;
    par.tol = 1e-6f;
    return par;
}

static bm_nuclear_deplete_params make_deplete_p(uint32_t B, uint32_t M,
                                                float dt)
{
    bm_nuclear_deplete_params par;
    memset(&par, 0, sizeof par);
    par.batch = B;
    par.n_nuclides = M;
    par.mode = BM_NUCLEAR_DEPLETE_BATCH_MAT;
    par.dt = dt;
    return par;
}

static bm_nuclear_kinetics_params make_kinetics_p(uint32_t B, uint32_t nt,
                                                  float dt)
{
    bm_nuclear_kinetics_params par;
    memset(&par, 0, sizeof par);
    par.batch = B;
    par.n_steps = nt;
    par.dt = dt;
    par.lambda_gen = 1e-4f;
    par.alpha_doppler = -3e-5f;
    par.kappa_power = 1e4f;
    par.heat_cap = 1e6f;
    par.h_cool = 5e3f;
    par.t_ref = 600.0f;
    return par;
}

static bm_nuclear_nem3d_params make_nem3d_p(uint32_t nx, uint32_t ny,
                                            uint32_t nz, float h)
{
    bm_nuclear_nem3d_params par;
    memset(&par, 0, sizeof par);
    par.nx = nx;
    par.ny = ny;
    par.nz = nz;
    par.n_cycles = 10u;
    par.n_cmfd_outer = 8u;
    par.n_cmfd_inner = 6u;
    par.hx = h;
    par.hy = h;
    par.hz = h;
    for (int f = 0; f < 6; f++) {
        par.bc_type[f] = BM_NUCLEAR_BC_ZERO_FLUX;
        par.albedo[f] = 0.0f;
    }
    par.chi1 = 1.0f;
    par.chi2 = 0.0f;
    par.omega = 1.30f;
    par.tol = 1e-6f;
    return par;
}

static bm_nuclear_subchannel_params make_sub_p(uint32_t B, uint32_t nz)
{
    bm_nuclear_subchannel_params par;
    memset(&par, 0, sizeof par);
    par.batch = B;
    par.nz = nz;
    par.dz = 3.66f / (float)nz;
    par.a_flow = 8.79e-5f;
    par.d_hyd = 1.18e-2f;
    par.r_fuel = 4.10e-3f;
    par.t_gap = 8.5e-5f;
    par.t_clad = 5.7e-4f;
    par.gravity = 9.80665f;
    par.f_rough = 1e-4f;
    par.v_gj = 0.2f;
    par.beta_l = 0.002f;
    par.alpha_doppler = -3e-5f;
    par.alpha_mod = 1.5e-4f;
    return par;
}

static bm_nuclear_adjoint_params make_adj_p(uint32_t nx, uint32_t ny,
                                            uint32_t nz, uint32_t G, uint32_t P)
{
    bm_nuclear_adjoint_params par;
    memset(&par, 0, sizeof par);
    par.nx = nx;
    par.ny = ny;
    par.nz = nz;
    par.n_groups = G;
    par.n_perturbs = P;
    par.max_outer = 64u;
    par.n_inner = 4u;
    par.dx = 10.0f;
    par.dy = 10.0f;
    par.dz = 10.0f;
    for (int f = 0; f < 6; f++) {
        par.bc_type[f] = BM_NUCLEAR_BC_ZERO_FLUX;
        par.albedo[f] = 0.0f;
    }
    par.beta_phys = 0.0065f;
    par.omega = 1.35f;
    par.tol = 1e-6f;
    return par;
}

// ---------------------------------------------------------------------------
// 1. Parameter & Data Validation (Strict ARG > NONFINITE > RANGE Priority)
// ---------------------------------------------------------------------------

static void test_validation_all(void)
{
    CHECK(bm_nuclear_diff3d_params_check(NULL) == BM_ERR_ARG, "diff3d NULL");
    CHECK(bm_nuclear_deplete_params_check(NULL) == BM_ERR_ARG, "dep NULL");
    CHECK(bm_nuclear_kinetics_params_check(NULL) == BM_ERR_ARG, "kin NULL");
    CHECK(bm_nuclear_nem3d_params_check(NULL) == BM_ERR_ARG, "nem NULL");
    CHECK(bm_nuclear_subchannel_params_check(NULL) == BM_ERR_ARG, "sub NULL");
    CHECK(bm_nuclear_adjoint_params_check(NULL) == BM_ERR_ARG, "adj NULL");

    // Diff3D: NONFINITE beats RANGE, derived dx^2 overflow -> RANGE
    bm_nuclear_diff3d_params dp = make_diff3d_p(8u, 8u, 8u, 2u);
    CHECK(bm_nuclear_diff3d_params_check(&dp) == BM_OK, "diff3d valid");
    dp.flags = 99u;
    CHECK(bm_nuclear_diff3d_params_check(&dp) == BM_ERR_ARG, "diff3d bad flag");
    dp.flags = 0u;
    dp.bc_type[2] = 9u;
    CHECK(bm_nuclear_diff3d_params_check(&dp) == BM_ERR_ARG, "diff3d bad bc");
    dp.bc_type[2] = BM_NUCLEAR_BC_ZERO_FLUX;
    dp.nx = 2u;
    dp.dx = NAN;
    CHECK(bm_nuclear_diff3d_params_check(&dp) == BM_ERR_NONFINITE,
          "diff3d NONFINITE > RANGE");
    dp = make_diff3d_p(8u, 8u, 8u, 2u);
    dp.dx = 1e-25f; // dx*dx -> 0 / inv_dx2 -> Inf
    CHECK(bm_nuclear_diff3d_params_check(&dp) == BM_ERR_RANGE,
          "diff3d derived dx^2 range");

    // Deplete
    bm_nuclear_deplete_params depp = make_deplete_p(4u, 8u, 10.0f);
    CHECK(bm_nuclear_deplete_params_check(&depp) == BM_OK, "dep valid");
    depp.mode = (bm_nuclear_deplete_mode)7;
    CHECK(bm_nuclear_deplete_params_check(&depp) == BM_ERR_ARG, "dep bad mode");
    depp.mode = BM_NUCLEAR_DEPLETE_BATCH_MAT;
    depp.batch = 0u;
    depp.dt = INFINITY;
    CHECK(bm_nuclear_deplete_params_check(&depp) == BM_ERR_NONFINITE,
          "dep NONFINITE > RANGE");

    // Kinetics
    bm_nuclear_kinetics_params kp = make_kinetics_p(4u, 16u, 0.01f);
    CHECK(bm_nuclear_kinetics_params_check(&kp) == BM_OK, "kin valid");
    kp.batch = 0u;
    kp.alpha_doppler = NAN;
    CHECK(bm_nuclear_kinetics_params_check(&kp) == BM_ERR_NONFINITE,
          "kin NONFINITE > RANGE");
    kp = make_kinetics_p(4u, 16u, 0.01f);
    kp.lambda_gen = 1e-40f;
    CHECK(bm_nuclear_kinetics_params_check(&kp) == BM_ERR_RANGE,
          "kin derived inv_lam range");

    // NEM3D
    bm_nuclear_nem3d_params np = make_nem3d_p(8u, 8u, 8u, 20.0f);
    CHECK(bm_nuclear_nem3d_params_check(&np) == BM_OK, "nem valid");
    np.hx = NAN;
    np.nx = 1u;
    CHECK(bm_nuclear_nem3d_params_check(&np) == BM_ERR_NONFINITE,
          "nem NONFINITE > RANGE");
    np = make_nem3d_p(8u, 8u, 8u, 1e25f);
    CHECK(bm_nuclear_nem3d_params_check(&np) == BM_ERR_RANGE,
          "nem derived hx^2 range");

    // Subchannel
    bm_nuclear_subchannel_params sp = make_sub_p(4u, 8u);
    CHECK(bm_nuclear_subchannel_params_check(&sp) == BM_OK, "sub valid");
    sp.rho_f = 500.0f;
    sp.rho_g = 600.0f;
    CHECK(bm_nuclear_subchannel_params_check(&sp) == BM_ERR_RANGE,
          "sub rho_g >= rho_f");
    sp.alpha_mod = NAN;
    CHECK(bm_nuclear_subchannel_params_check(&sp) == BM_ERR_NONFINITE,
          "sub NONFINITE > RANGE");

    // Adjoint
    bm_nuclear_adjoint_params ap = make_adj_p(8u, 8u, 8u, 2u, 4u);
    CHECK(bm_nuclear_adjoint_params_check(&ap) == BM_OK, "adj valid");
    ap.beta_phys = -1.0f;
    ap.tol = NAN;
    CHECK(bm_nuclear_adjoint_params_check(&ap) == BM_ERR_NONFINITE,
          "adj NONFINITE > RANGE");

    // Data overlap & NONFINITE > RANGE checks on CPU entry points
    float buf[64];
    for (int i = 0; i < 64; i++) buf[i] = 1.0f;
    bm_nuclear_deplete_params d1 = make_deplete_p(2u, 2u, 1.0f);
    float n0[4] = {-1.0f, 1.0f, 1.0f, 1.0f};
    float amat[8] = {-1.0f, 0.0f, 1.0f, 0.0f, -1.0f, 0.0f, NAN, 0.0f};
    float nout[4];
    CHECK(bm_cpu_nuclear_deplete_f32(n0, amat, NULL, NULL, n0, NULL, &d1,
                                     NULL) == BM_ERR_ARG,
          "dep overlap rejected");
    CHECK(bm_cpu_nuclear_deplete_f32(n0, amat, NULL, NULL, nout, NULL, &d1,
                                     NULL) == BM_ERR_NONFINITE,
          "dep data NONFINITE > RANGE");
    amat[6] = 1.0f;
    CHECK(bm_cpu_nuclear_deplete_f32(n0, amat, NULL, NULL, nout, NULL, &d1,
                                     NULL) == BM_ERR_RANGE,
          "dep negative n0 RANGE");
    (void)buf;
}

// ---------------------------------------------------------------------------
// 2. Pillar 1: 3D Multi-Group Diffusion Analytical Buckling & Parity Proofs
// ---------------------------------------------------------------------------

static void test_cpu_diff3d_physics(void)
{
    // A. Exact 1-Group Bare Homogeneous Cube Buckling Theorem
    uint32_t N = 28u;
    size_t nc = (size_t)N * N * N;
    float L = 160.0f, h = L / (float)N;
    bm_nuclear_diff3d_params par = make_diff3d_p(N, N, N, 1u);
    par.dx = par.dy = par.dz = h;
    par.max_outer = 140u;
    par.tol = 2e-7f;

    float *d = (float *)malloc(nc * sizeof(float));
    float *sr = (float *)malloc(nc * sizeof(float));
    float *nsf = (float *)malloc(nc * sizeof(float));
    float *phi = (float *)malloc(nc * sizeof(float));
    float *pwr = (float *)malloc(nc * sizeof(float));
    float chi1[1] = {1.0f};
    float keff = 0.0f, res = 0.0f;
    for (size_t i = 0u; i < nc; i++) {
        d[i] = 1.5f;
        sr[i] = 0.025f;
        nsf[i] = 0.032f;
    }
    bm_nuclear_info info;
    bm_status st = bm_cpu_nuclear_diff3d_f32(d, sr, nsf, NULL, chi1, NULL, phi,
                                             pwr, &keff, &res, &par, &info);
    CHECK(st == BM_OK, "diff3d 1g status %d", st);

    double bg2_cont = 3.0 * (NUC_PI / (double)L) * (NUC_PI / (double)L);
    double s_half = sin(NUC_PI / (2.0 * (double)N));
    double bg2_disc = 3.0 * (4.0 / ((double)h * (double)h)) * s_half * s_half;
    double k_cont = 0.032 / (0.025 + 1.5 * bg2_cont);
    double k_disc = 0.032 / (0.025 + 1.5 * bg2_disc);
    CHECK(fabs((double)keff - k_cont) < 1e-4,
          "1g keff=%.7f vs cont=%.7f (err=%.2e)", keff, k_cont,
          fabs((double)keff - k_cont));
    CHECK(fabs((double)keff - k_disc) < 1e-6,
          "1g keff=%.7f vs disc=%.7f (err=%.2e)", keff, k_disc,
          fabs((double)keff - k_disc));
    CHECK(res < 1e-5f, "1g res=%.2e", res);
    int all_pos = 1;
    for (size_t i = 0u; i < nc; i++) {
        if (!(phi[i] > 0.0f)) all_pos = 0;
    }
    CHECK(all_pos, "1g flux strictly positive");
    free(d); free(sr); free(nsf); free(phi); free(pwr);

    // B. Exact 2-Group Bare Homogeneous Parallelepiped Buckling + 1T == 10T
    uint32_t nx = 16u, ny = 12u, nz = 10u;
    size_t nc2 = (size_t)nx * ny * nz;
    float hx = 10.0f, hy = 12.0f, hz = 14.0f;
    bm_nuclear_diff3d_params par2 = make_diff3d_p(nx, ny, nz, 2u);
    par2.dx = hx;
    par2.dy = hy;
    par2.dz = hz;
    par2.max_outer = 120u;
    par2.tol = 1e-6f;

    float *d2 = (float *)malloc(2u * nc2 * sizeof(float));
    float *sr2 = (float *)malloc(2u * nc2 * sizeof(float));
    float *nsf2 = (float *)malloc(2u * nc2 * sizeof(float));
    float *ss2 = (float *)calloc(4u * nc2, sizeof(float));
    float *phi_1t = (float *)malloc(2u * nc2 * sizeof(float));
    float *phi_10t = (float *)malloc(2u * nc2 * sizeof(float));
    float chi2[2] = {1.0f, 0.0f};
    for (size_t i = 0u; i < nc2; i++) {
        d2[i] = 1.5f;
        d2[nc2 + i] = 0.4f;
        sr2[i] = 0.026f;
        sr2[nc2 + i] = 0.080f;
        nsf2[i] = 0.0085f;
        nsf2[nc2 + i] = 0.135f;
        ss2[1u * nc2 + i] = 0.017f; // g_from=0 -> g_to=1
    }
    float k_1t = 0.0f, r_1t = 0.0f, k_10t = 0.0f, r_10t = 0.0f;
    par2.threads = 1u;
    CHECK(bm_cpu_nuclear_diff3d_f32(d2, sr2, nsf2, ss2, chi2, NULL, phi_1t,
                                    NULL, &k_1t, &r_1t, &par2, NULL) == BM_OK,
          "diff3d 2g 1T");
    par2.threads = 0u;
    CHECK(bm_cpu_nuclear_diff3d_f32(d2, sr2, nsf2, ss2, chi2, NULL, phi_10t,
                                    NULL, &k_10t, &r_10t, &par2, NULL) == BM_OK,
          "diff3d 2g 10T");

    double Lx = (double)nx * hx, Ly = (double)ny * hy, Lz = (double)nz * hz;
    double bg2_2c = (NUC_PI / Lx) * (NUC_PI / Lx) +
                    (NUC_PI / Ly) * (NUC_PI / Ly) +
                    (NUC_PI / Lz) * (NUC_PI / Lz);
    double sx = sin(NUC_PI / (2.0 * nx)), sy = sin(NUC_PI / (2.0 * ny)),
           sz = sin(NUC_PI / (2.0 * nz));
    double bg2_2d = (4.0 / (hx * hx)) * sx * sx + (4.0 / (hy * hy)) * sy * sy +
                    (4.0 / (hz * hz)) * sz * sz;
    double k2_cont =
        (0.0085 + 0.135 * (0.017 / (0.080 + 0.4 * bg2_2c))) /
        (0.026 + 1.5 * bg2_2c);
    double k2_disc =
        (0.0085 + 0.135 * (0.017 / (0.080 + 0.4 * bg2_2d))) /
        (0.026 + 1.5 * bg2_2d);
    CHECK(fabs((double)k_1t - k2_cont) < 7e-4,
          "2g keff=%.7f vs cont=%.7f", k_1t, k2_cont);
    CHECK(fabs((double)k_1t - k2_disc) < 1e-6,
          "2g keff=%.7f vs disc=%.7f (err=%.2e)", k_1t, k2_disc,
          fabs((double)k_1t - k2_disc));
    CHECK(r_1t < 1e-5f && r_10t < 1e-5f, "2g res=%.2e/%.2e", r_1t, r_10t);
    CHECK(fabs((double)k_1t - (double)k_10t) < 1e-6 &&
              rel_l2(phi_1t, phi_10t, 2u * nc2) < 1e-6,
          "diff3d 2g 1T==10T");

    // C. Odd/prime 4-group upscattering + mixed reflective/vacuum/albedo BCs
    uint32_t ox = 13u, oy = 11u, oz = 9u, G4 = 4u;
    size_t onc = (size_t)ox * oy * oz;
    bm_nuclear_diff3d_params par4 = make_diff3d_p(ox, oy, oz, G4);
    par4.bc_type[0] = BM_NUCLEAR_BC_REFLECTIVE;
    par4.bc_type[1] = BM_NUCLEAR_BC_VACUUM;
    par4.bc_type[2] = BM_NUCLEAR_BC_ALBEDO;
    par4.albedo[2] = 0.25f;
    par4.wielandt_shift = 0.25f;
    par4.max_outer = 140u;
    float *d4 = (float *)malloc(G4 * onc * sizeof(float));
    float *sr4 = (float *)malloc(G4 * onc * sizeof(float));
    float *nsf4 = (float *)malloc(G4 * onc * sizeof(float));
    float *ss4 = (float *)calloc(G4 * G4 * onc, sizeof(float));
    float *phi4 = (float *)malloc(G4 * onc * sizeof(float));
    float chi4[4] = {0.75f, 0.25f, 0.0f, 0.0f};
    for (uint32_t g = 0u; g < G4; g++) {
        for (size_t i = 0u; i < onc; i++) {
            d4[g * onc + i] = 1.6f - 0.3f * (float)g;
            sr4[g * onc + i] = 0.03f + 0.02f * (float)g;
            nsf4[g * onc + i] = 0.01f + 0.04f * (float)g;
        }
    }
    for (size_t i = 0u; i < onc; i++) {
        ss4[(0u * G4 + 1u) * onc + i] = 0.018f;
        ss4[(1u * G4 + 2u) * onc + i] = 0.022f;
        ss4[(2u * G4 + 3u) * onc + i] = 0.025f;
        ss4[(3u * G4 + 2u) * onc + i] = 0.004f; // thermal upscattering
    }
    float k4 = 0.0f, r4 = 0.0f;
    CHECK(bm_cpu_nuclear_diff3d_f32(d4, sr4, nsf4, ss4, chi4, NULL, phi4, NULL,
                                    &k4, &r4, &par4, NULL) == BM_OK,
          "diff3d 4g odd+wielandt");
    CHECK(k4 > 0.5f && k4 < 2.5f && r4 < 1e-5f, "4g k=%.6f res=%.2e", k4, r4);

    free(d2); free(sr2); free(nsf2); free(ss2); free(phi_1t); free(phi_10t);
    free(d4); free(sr4); free(nsf4); free(ss4); free(phi4);
}

// ---------------------------------------------------------------------------
// 3. Pillar 2: CRAM-16 Bateman Depletion Analytical & Stiffness Proofs
// ---------------------------------------------------------------------------

static void test_cpu_deplete_physics(void)
{
    // A. Exact 3-nuclide analytical Bateman decay chain + 10-decade stiffness
    // Chain: N1 --(lam1)--> N2 --(lam2)--> N3 (stable)
    double lam1 = 1e6, lam2 = 0.25; // stiffness ratio > 1e10 vs stable
    float dt = 2.0f;
    float a3[9] = {
        -(float)lam1, 0.0f,         0.0f,
         (float)lam1, -(float)lam2, 0.0f,
         0.0f,         (float)lam2, 0.0f,
    };
    float n0_3[3] = {1.0f, 0.0f, 0.0f};
    float nout_3[3], tot_3[1];
    bm_nuclear_deplete_params p3 = make_deplete_p(1u, 3u, dt);
    CHECK(bm_cpu_nuclear_deplete_f32(n0_3, a3, NULL, NULL, nout_3, tot_3, &p3,
                                     NULL) == BM_OK,
          "bateman 3-chain ok");
    double ex1 = exp(-lam1 * dt);
    double ex2 = (lam1 / (lam2 - lam1)) * (exp(-lam1 * dt) - exp(-lam2 * dt));
    double ex3 = 1.0 - ex1 - ex2;
    CHECK(fabs((double)nout_3[0] - ex1) < 1e-6, "N1 err=%.2e",
          fabs((double)nout_3[0] - ex1));
    CHECK(fabs((double)nout_3[1] - ex2) < 1e-5, "N2=%.7f ex=%.7f", nout_3[1],
          ex2);
    CHECK(fabs((double)nout_3[2] - ex3) < 1e-5, "N3=%.7f ex=%.7f", nout_3[2],
          ex3);
    CHECK(fabs((double)tot_3[0] - 1.0) < 1e-6, "3-chain atom conservation");

    // B. Closed 16-nuclide non-fission decay+capture chain atom conservation
    //    spanning 10 decades of rates (1e-4 to 1e6 s^-1)
    uint32_t M16 = 16u;
    float a16[256];
    memset(a16, 0, sizeof a16);
    for (uint32_t i = 0u; i + 1u < M16; i++) {
        double rate = pow(10.0, 6.0 - 10.0 * (double)i / 14.0);
        a16[i * M16 + i] = -(float)rate;
        a16[(i + 1u) * M16 + i] = (float)rate;
    }
    float n0_16[16], nout_16[16], tot_16[1];
    double init_sum = 0.0;
    for (uint32_t i = 0u; i < M16; i++) {
        n0_16[i] = (i == 0u) ? 10.0f : (0.1f * (float)i);
        init_sum += n0_16[i];
    }
    bm_nuclear_deplete_params p16 = make_deplete_p(1u, M16, 5.0f);
    CHECK(bm_cpu_nuclear_deplete_f32(n0_16, a16, NULL, NULL, nout_16, tot_16,
                                     &p16, NULL) == BM_OK,
          "16-nuclide stiff conservation");
    CHECK(fabs((double)tot_16[0] - init_sum) / init_sum < 1e-5,
          "16-nuclide conservation err=%.2e",
          fabs((double)tot_16[0] - init_sum) / init_sum);

    // C. Exact Xenon-135 & Samarium-149 equilibrium poison concentrations
    // Constant fission source modeled as dummy nuclide 0 with rate 0 (source=1)
    // Nuclides: 0=FuelConst, 1=I135, 2=Xe135, 3=Pm149, 4=Sm149
    double phi_th = 3.0e14;
    double gam_I = 0.0639, gam_Xe = 0.00237, gam_Pm = 0.0108;
    double lam_I = log(2.0) / (6.57 * 3600.0);
    double lam_Xe = log(2.0) / (9.14 * 3600.0);
    double sig_Xe = 2.65e6 * 1e-24 * phi_th;
    double lam_Pm = log(2.0) / (53.08 * 3600.0);
    double sig_Sm = 4.1e4 * 1e-24 * phi_th;
    // Scale concentrations by 1/sf so numbers are O(1..1e6)
    float ax[25];
    memset(ax, 0, sizeof ax);
    ax[1u * 5u + 0u] = (float)gam_I;
    ax[1u * 5u + 1u] = -(float)lam_I;
    ax[2u * 5u + 0u] = (float)gam_Xe;
    ax[2u * 5u + 1u] = (float)lam_I;
    ax[2u * 5u + 2u] = -(float)(lam_Xe + sig_Xe);
    ax[3u * 5u + 0u] = (float)gam_Pm;
    ax[3u * 5u + 3u] = -(float)lam_Pm;
    ax[4u * 5u + 3u] = (float)lam_Pm;
    ax[4u * 5u + 4u] = -(float)sig_Sm;
    float n0_x[5] = {1.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float nout_x[5];
    bm_nuclear_deplete_params px = make_deplete_p(1u, 5u, 40.0f * 86400.0f);
    CHECK(bm_cpu_nuclear_deplete_f32(n0_x, ax, NULL, NULL, nout_x, NULL, &px,
                                     NULL) == BM_OK,
          "Xe/Sm equilibrium");
    double xe_eq = (gam_I + gam_Xe) / (lam_Xe + sig_Xe);
    double sm_eq = gam_Pm / sig_Sm;
    CHECK(fabs((double)nout_x[2] - xe_eq) / xe_eq < 1e-5,
          "Xe-135 eq rel=%.2e", fabs((double)nout_x[2] - xe_eq) / xe_eq);
    CHECK(fabs((double)nout_x[4] - sm_eq) / sm_eq < 1e-5,
          "Sm-149 eq rel=%.2e", fabs((double)nout_x[4] - sm_eq) / sm_eq);

    // D. FLUX_LIB mode & 1T == 10T parity
    uint32_t B = 64u, M = 16u;
    float *n0_b = (float *)malloc((size_t)B * M * sizeof(float));
    float *flx_b = (float *)malloc(B * sizeof(float));
    float *a_dec = (float *)calloc((size_t)M * M, sizeof(float));
    float *a_xs = (float *)calloc((size_t)M * M, sizeof(float));
    float *o1 = (float *)malloc((size_t)B * M * sizeof(float));
    float *o10 = (float *)malloc((size_t)B * M * sizeof(float));
    for (uint32_t i = 0u; i + 1u < M; i++) {
        a_dec[i * M + i] = -0.01f * (float)(i + 1u);
        a_dec[(i + 1u) * M + i] = 0.01f * (float)(i + 1u);
        a_xs[i * M + i] = -0.005f;
        a_xs[(i + 1u) * M + i] = 0.005f;
    }
    for (uint32_t b = 0u; b < B; b++) {
        flx_b[b] = 1.0f + 0.1f * (float)b;
        for (uint32_t i = 0u; i < M; i++) {
            n0_b[b * M + i] = (i == 0u) ? 1.0f : 0.05f;
        }
    }
    bm_nuclear_deplete_params pf = make_deplete_p(B, M, 10.0f);
    pf.mode = BM_NUCLEAR_DEPLETE_FLUX_LIB;
    pf.threads = 1u;
    CHECK(bm_cpu_nuclear_deplete_f32(n0_b, a_dec, a_xs, flx_b, o1, NULL, &pf,
                                     NULL) == BM_OK,
          "dep flux_lib 1T");
    pf.threads = 0u;
    CHECK(bm_cpu_nuclear_deplete_f32(n0_b, a_dec, a_xs, flx_b, o10, NULL, &pf,
                                     NULL) == BM_OK,
          "dep flux_lib 10T");
    CHECK(rel_l2(o1, o10, (size_t)B * M) < 1e-7, "dep 1T == 10T");
    free(n0_b); free(flx_b); free(a_dec); free(a_xs); free(o1); free(o10);
}

// ---------------------------------------------------------------------------
// 4. Pillar 3: Stiff Kinetics (Steady-State, Prompt Jump, Inhour, Fuchs-Hansen)
// ---------------------------------------------------------------------------

static void test_cpu_kinetics_physics(void)
{
    const float beta[6] = {0.000215f, 0.001424f, 0.001274f,
                           0.002568f, 0.000748f, 0.000273f};
    const float lam[6] = {0.0124f, 0.0305f, 0.111f, 0.301f, 1.14f, 3.01f};
    double beta_tot = 0.0;
    for (int i = 0; i < 6; i++) beta_tot += beta[i];

    // A. Exact critical steady-state invariance (rho = 0, kappa = 0)
    bm_nuclear_kinetics_params p_ss = make_kinetics_p(1u, 200u, 0.1f);
    p_ss.kappa_power = 0.0f;
    p_ss.flags = BM_NUCLEAR_KIN_FLAG_INIT_EQUIL;
    float y0_ss[8] = {2.5f, 0, 0, 0, 0, 0, 0, 600.0f};
    float rho_ss[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float yout_ss[8];
    CHECK(bm_cpu_nuclear_kinetics_f32(y0_ss, beta, lam, rho_ss, NULL, yout_ss,
                                      NULL, NULL, NULL, &p_ss, NULL) == BM_OK,
          "kin steady state ok");
    CHECK(fabs((double)yout_ss[0] - 2.5) / 2.5 < 1e-6,
          "kin steady state err=%.2e", fabs((double)yout_ss[0] - 2.5) / 2.5);

    // B. Exact Prompt-Jump Approximation (+0.5 beta and -0.5 beta)
    bm_nuclear_kinetics_params p_pj = make_kinetics_p(2u, 20u, 0.001f);
    p_pj.lambda_gen = 1e-5f;
    p_pj.alpha_doppler = 0.0f;
    p_pj.kappa_power = 0.0f;
    p_pj.flags = BM_NUCLEAR_KIN_FLAG_INIT_EQUIL;
    float y0_pj[16] = {1.0f, 0, 0, 0, 0, 0, 0, 600.0f,
                       1.0f, 0, 0, 0, 0, 0, 0, 600.0f};
    float rho_pj[8] = {0.5f * (float)beta_tot,  0.0f, 0.0f, 0.0f,
                       -0.5f * (float)beta_tot, 0.0f, 0.0f, 0.0f};
    float yout_pj[16];
    CHECK(bm_cpu_nuclear_kinetics_f32(y0_pj, beta, lam, rho_pj, NULL, yout_pj,
                                      NULL, NULL, NULL, &p_pj, NULL) == BM_OK,
          "kin prompt jump ok");
    CHECK(fabs((double)yout_pj[0] - 2.0) / 2.0 < 0.015,
          "prompt jump +0.5b got=%.5f ex=2.0", yout_pj[0]);
    CHECK(fabs((double)yout_pj[8] - (2.0 / 3.0)) / (2.0 / 3.0) < 0.015,
          "prompt jump -0.5b got=%.5f ex=0.6667", yout_pj[8]);

    // C. Exact Nordheim / Inhour Asymptotic Reactor Period (t in [100, 120] s)
    double rho_inh = 0.002;
    double lo = 0.0, hi = 10.0;
    for (int it = 0; it < 100; it++) {
        double mid = 0.5 * (lo + hi);
        double f = 1e-4 * mid - rho_inh;
        for (int i = 0; i < 6; i++) f += mid * beta[i] / (mid + lam[i]);
        if (f < 0.0) lo = mid;
        else hi = mid;
    }
    double w_exact = 0.5 * (lo + hi);
    bm_nuclear_kinetics_params p_ih = make_kinetics_p(1u, 2400u, 0.05f);
    p_ih.alpha_doppler = 0.0f;
    p_ih.kappa_power = 0.0f;
    p_ih.flags = BM_NUCLEAR_KIN_FLAG_INIT_EQUIL;
    float y0_ih[8] = {1.0f, 0, 0, 0, 0, 0, 0, 600.0f};
    float rho_ih[4] = {(float)rho_inh, 0.0f, 0.0f, 0.0f};
    float yout_ih[8];
    float *tr_ih = (float *)malloc(2400u * sizeof(float));
    CHECK(bm_cpu_nuclear_kinetics_f32(y0_ih, beta, lam, rho_ih, NULL, yout_ih,
                                      NULL, NULL, tr_ih, &p_ih, NULL) == BM_OK,
          "kin inhour ok");
    double w_num = log((double)tr_ih[2399] / (double)tr_ih[1999]) / 20.0;
    CHECK(fabs(w_num - w_exact) / w_exact < 2e-4,
          "Inhour omega=%.7f vs exact=%.7f (rel=%.2e)", w_num, w_exact,
          fabs(w_num - w_exact) / w_exact);
    free(tr_ih);

    // D. Exact Fuchs-Hansen Super-Prompt-Critical Pulse Energy Conservation
    bm_nuclear_kinetics_params p_fh = make_kinetics_p(1u, 800u, 0.0005f);
    p_fh.lambda_gen = 1e-4f;
    p_fh.alpha_doppler = -0.002f;
    p_fh.kappa_power = 1e5f;
    p_fh.heat_cap = 1e5f;
    p_fh.h_cool = 0.0f; // adiabatic
    p_fh.t_ref = 600.0f;
    float zero_b[6] = {0}, ones_l[6] = {1, 1, 1, 1, 1, 1};
    float y0_fh[8] = {1.0f, 0, 0, 0, 0, 0, 0, 600.0f};
    float rho_fh[4] = {0.015f, 0.0f, 0.0f, 0.0f};
    float yout_fh[8], pk_fh[1], en_fh[1];
    CHECK(bm_cpu_nuclear_kinetics_f32(y0_fh, zero_b, ones_l, rho_fh, NULL,
                                      yout_fh, pk_fh, en_fh, NULL, &p_fh,
                                      NULL) == BM_OK,
          "kin fuchs-hansen ok");
    double e_temp = 1e5 * ((double)yout_fh[7] - 600.0);
    CHECK(fabs((double)en_fh[0] - e_temp) / e_temp < 1e-5,
          "Fuchs-Hansen energy conservation rel=%.2e",
          fabs((double)en_fh[0] - e_temp) / e_temp);
    double sqTp = sqrt(600.0) - 0.015 / (-0.002);
    double Tp = sqTp * sqTp;
    double pk_ex =
        1.0 + (1e5 / (1e5 * 1e-4)) *
                  ((0.015 - (-0.002) * sqrt(600.0)) * (Tp - 600.0) +
                   (2.0 / 3.0) * (-0.002) * (pow(Tp, 1.5) - pow(600.0, 1.5)));
    CHECK(fabs((double)pk_fh[0] - pk_ex) / pk_ex < 2e-3,
          "Fuchs-Hansen peak=%.2f vs exact=%.2f", pk_fh[0], pk_ex);
}

// ---------------------------------------------------------------------------
// 5. Pillar 4: 3D Two-Group NEM Buckling, Balance, Symmetry & ADF Proofs
// ---------------------------------------------------------------------------

static void test_cpu_nem3d_physics(void)
{
    uint32_t N = 8u;
    size_t nn = (size_t)N * N * N;
    float L = 160.0f, h = L / (float)N; // coarse 20 cm assembly nodes!
    bm_nuclear_nem3d_params par = make_nem3d_p(N, N, N, h);

    float *d = (float *)malloc(2u * nn * sizeof(float));
    float *sr = (float *)malloc(2u * nn * sizeof(float));
    float *nsf = (float *)malloc(2u * nn * sizeof(float));
    float *s12 = (float *)malloc(nn * sizeof(float));
    float *phi = (float *)malloc(2u * nn * sizeof(float));
    float *jx = (float *)malloc(2u * (N + 1u) * N * N * sizeof(float));
    float *jy = (float *)malloc(2u * N * (N + 1u) * N * sizeof(float));
    float *jz = (float *)malloc(2u * N * N * (N + 1u) * sizeof(float));
    float *pwr = (float *)malloc(nn * sizeof(float));
    float kfq[4];
    for (size_t i = 0u; i < nn; i++) {
        d[i] = 1.5f;
        d[nn + i] = 0.4f;
        sr[i] = 0.026f;
        sr[nn + i] = 0.080f;
        nsf[i] = 0.0085f;
        nsf[nn + i] = 0.135f;
        s12[i] = 0.017f;
    }
    CHECK(bm_cpu_nuclear_nem3d_f32(d, sr, nsf, s12, NULL, NULL, phi, jx, jy, jz,
                                   pwr, kfq, &par, NULL) == BM_OK,
          "nem3d coarse 8^3 ok");

    double bg2 = 3.0 * (NUC_PI / (double)L) * (NUC_PI / (double)L);
    double k_exact = (0.0085 + 0.135 * (0.017 / (0.080 + 0.4 * bg2))) /
                     (0.026 + 1.5 * bg2);
    CHECK(fabs((double)kfq[0] - k_exact) < 1e-4,
          "NEM 8^3 keff=%.7f vs exact=%.7f (err=%.2e)", kfq[0], k_exact,
          fabs((double)kfq[0] - k_exact));
    CHECK(kfq[2] < 1e-5f, "NEM node balance rel err=%.2e", kfq[2]);
    CHECK(kfq[1] > 1.0f && kfq[1] < 5.0f, "NEM peaking factor Fq=%.4f", kfq[1]);

    // Quarter-core symmetry check across X, Y, Z mirrors
    double sym_err = 0.0;
    for (uint32_t g = 0u; g < 2u; g++) {
        for (uint32_t iz = 0u; iz < N; iz++) {
            for (uint32_t iy = 0u; iy < N; iy++) {
                for (uint32_t ix = 0u; ix < N; ix++) {
                    size_t i0 = g * nn + (iz * N + iy) * N + ix;
                    size_t ix_m = g * nn + (iz * N + iy) * N + (N - 1u - ix);
                    size_t iy_m = g * nn + (iz * N + (N - 1u - iy)) * N + ix;
                    size_t iz_m = g * nn + ((N - 1u - iz) * N + iy) * N + ix;
                    double ex = fabs(phi[i0] - phi[ix_m]);
                    double ey = fabs(phi[i0] - phi[iy_m]);
                    double ez = fabs(phi[i0] - phi[iz_m]);
                    if (ex > sym_err) sym_err = ex;
                    if (ey > sym_err) sym_err = ey;
                    if (ez > sym_err) sym_err = ez;
                }
            }
        }
    }
    CHECK(sym_err < 1e-5, "NEM quarter-core symmetry err=%.2e", sym_err);

    // Non-trivial ADFs + 1T == 10T parity
    float *adf = (float *)malloc(12u * nn * sizeof(float));
    for (size_t i = 0u; i < 12u * nn; i++) {
        adf[i] = (i & 1u) ? 1.08f : 0.96f;
    }
    float *phi_1t = (float *)malloc(2u * nn * sizeof(float));
    float *phi_10t = (float *)malloc(2u * nn * sizeof(float));
    float kfq1[4], kfq10[4];
    par.threads = 1u;
    CHECK(bm_cpu_nuclear_nem3d_f32(d, sr, nsf, s12, NULL, adf, phi_1t, NULL,
                                   NULL, NULL, NULL, kfq1, &par, NULL) == BM_OK,
          "nem3d adf 1T");
    par.threads = 0u;
    CHECK(bm_cpu_nuclear_nem3d_f32(d, sr, nsf, s12, NULL, adf, phi_10t, NULL,
                                   NULL, NULL, NULL, kfq10, &par,
                                   NULL) == BM_OK,
          "nem3d adf 10T");
    CHECK(fabs(kfq1[0] - kfq10[0]) < 1e-6 &&
              rel_l2(phi_1t, phi_10t, 2u * nn) < 1e-6 && kfq1[2] < 1e-5f,
          "nem3d adf 1T==10T & balance=%.2e", kfq1[2]);

    free(d); free(sr); free(nsf); free(s12); free(phi); free(jx); free(jy);
    free(jz); free(pwr); free(adf); free(phi_1t); free(phi_10t);
}

// ---------------------------------------------------------------------------
// 6. Pillar 5: Subchannel First-Law Enthalpy, Parabolic Pin & Void Proofs
// ---------------------------------------------------------------------------

static void test_cpu_subchannel_physics(void)
{
    uint32_t B = 4u, nz = 32u;
    bm_nuclear_subchannel_params par = make_sub_p(B, nz);
    par.k_fuel0 = 3.2f;
    par.k_fuel_t = 0.0f; // constant k_fuel for exact analytical parabolic proof

    float *qlin = (float *)malloc((size_t)B * nz * sizeof(float));
    float chan[16] = {
        0.35f, 1.30e6f, 15.5e6f, 1.0f, // ch0: subcooled -> saturated transition
        0.35f, 1.30e6f, 15.5e6f, 0.2f, // ch1: purely subcooled
        0.25f, 1.60e6f, 15.5e6f, 1.5f, // ch2: high-void boiling
        0.35f, 1.30e6f, 15.5e6f, 0.0f, // ch3: zero power
    };
    for (uint32_t b = 0u; b < B; b++) {
        for (uint32_t k = 0u; k < nz; k++) {
            // Cosine axial power shape for ch0..2, uniform for ch0 check
            double zf = ((double)k + 0.5) / (double)nz;
            qlin[b * nz + k] =
                (b == 0u) ? 25000.0f : (float)(30000.0 * sin(NUC_PI * zf));
        }
    }
    size_t bnz = (size_t)B * nz;
    float *h_o = (float *)malloc(bnz * sizeof(float));
    float *p_o = (float *)malloc(bnz * sizeof(float));
    float *v_o = (float *)malloc(bnz * sizeof(float));
    float *t_o = (float *)malloc(bnz * 5u * sizeof(float));
    float *dn_o = (float *)malloc(bnz * sizeof(float));
    float *fb_o = (float *)malloc(bnz * sizeof(float));
    float csum[16];
    bm_nuclear_info info;
    CHECK(bm_cpu_nuclear_subchannel_f32(qlin, chan, h_o, p_o, v_o, t_o, dn_o,
                                        fb_o, csum, &par, &info) == BM_OK,
          "subchannel ok");

    // A. Exact axial first-law enthalpy conservation across all 4 channels
    for (uint32_t b = 0u; b < B; b++) {
        double q_tot = 0.0;
        for (uint32_t k = 0u; k < nz; k++) {
            q_tot += (double)qlin[b * nz + k] * (double)chan[b * 4u + 3u] *
                     (double)par.dz;
        }
        double dh_meas = (double)chan[b * 4u + 0u] *
                         ((double)csum[b * 4u + 0u] - (double)chan[b * 4u + 1u]);
        double denom = q_tot > 1.0 ? q_tot : 1.0;
        CHECK(fabs(dh_meas - q_tot) / denom < 1e-6,
              "ch%u enthalpy cons rel=%.2e", b, fabs(dh_meas - q_tot) / denom);
    }

    // B. Exact analytical parabolic radial fuel profile T(r) - T_s = q'''(R^2-r^2)/(4k)
    // On ch0 (uniform q' = 25000 W/m), check T_0 - T_4 vs exact (1 - (4/5)^2)*q'/(4*pi*k)!
    double q_prime = 25000.0;
    double q_vol = q_prime / (NUC_PI * (double)par.r_fuel * (double)par.r_fuel);
    double dt_cl_exact =
        q_vol * (double)par.r_fuel * (double)par.r_fuel / (4.0 * 3.2);
    double dt_0_4_exact = dt_cl_exact * (16.0 / 25.0);
    double dt_0_4_meas = (double)t_o[0] - (double)t_o[4];
    CHECK(fabs(dt_0_4_meas - dt_0_4_exact) / dt_0_4_exact < 1e-6,
          "parabolic radial fuel profile err=%.2e",
          fabs(dt_0_4_meas - dt_0_4_exact) / dt_0_4_exact);
    // Check T_surf reconstruction: T_4 - T_s = dt_cl_exact * (9/25)
    // At zero power (ch3): all 5 rings == T_bulk!
    CHECK(fabs((double)t_o[3u * nz * 5u + 0u] - (double)t_o[3u * nz * 5u + 4u]) <
              1e-5,
          "zero power flat radial T");

    // C. Void fraction bounds (ch1 purely subcooled -> alpha == 0, ch2 boiling -> 0 < alpha <= 1)
    int sub_zero = 1, boil_pos = 0, bounds_ok = 1;
    for (uint32_t k = 0u; k < nz; k++) {
        if (v_o[1u * nz + k] != 0.0f) sub_zero = 0;
        if (v_o[2u * nz + k] > 0.0f) boil_pos = 1;
        for (uint32_t b = 0u; b < B; b++) {
            float a = v_o[b * nz + k];
            if (a < 0.0f || a > 1.0f) bounds_ok = 0;
        }
    }
    CHECK(sub_zero && boil_pos && bounds_ok,
          "void bounds ok (sub0=%d boil=%d bnd=%d)", sub_zero, boil_pos,
          bounds_ok);

    free(qlin); free(h_o); free(p_o); free(v_o); free(t_o); free(dn_o);
    free(fb_o);
}

// ---------------------------------------------------------------------------
// 7. Pillar 6: Adjoint Eigenvalue Equality, Adjoint Identity & Perturbation
// ---------------------------------------------------------------------------

static void test_cpu_adjoint_physics(void)
{
    uint32_t nx = 10u, ny = 10u, nz = 8u, G = 2u;
    size_t nc = (size_t)nx * ny * nz;
    size_t gnc = (size_t)G * nc;
    float *d = (float *)malloc(gnc * sizeof(float));
    float *sr = (float *)malloc(gnc * sizeof(float));
    float *nsf = (float *)malloc(gnc * sizeof(float));
    float *ss = (float *)calloc((size_t)G * G * nc, sizeof(float));
    float chi[2] = {0.95f, 0.05f};
    // Two-zone heterogeneous core (inner high-enrichment, outer low-enrichment)
    for (uint32_t iz = 0u; iz < nz; iz++) {
        for (uint32_t iy = 0u; iy < ny; iy++) {
            for (uint32_t ix = 0u; ix < nx; ix++) {
                size_t id = (size_t)iz * nx * ny + (size_t)iy * nx + ix;
                int inner = (ix >= 2u && ix < 8u && iy >= 2u && iy < 8u);
                d[id] = inner ? 1.45f : 1.60f;
                d[nc + id] = inner ? 0.38f : 0.44f;
                sr[id] = inner ? 0.025f : 0.028f;
                sr[nc + id] = inner ? 0.085f : 0.065f;
                nsf[id] = inner ? 0.009f : 0.006f;
                nsf[nc + id] = inner ? 0.145f : 0.095f;
                ss[(0u * G + 1u) * nc + id] = inner ? 0.017f : 0.020f;
                ss[(1u * G + 0u) * nc + id] = 0.001f; // small upscattering
            }
        }
    }

    // Solve forward problem
    bm_nuclear_diff3d_params dp = make_diff3d_p(nx, ny, nz, G);
    dp.max_outer = 120u;
    dp.tol = 1e-6f;
    float *phi_fwd = (float *)malloc(gnc * sizeof(float));
    float k_fwd = 0.0f, r_fwd = 0.0f;
    CHECK(bm_cpu_nuclear_diff3d_f32(d, sr, nsf, ss, chi, NULL, phi_fwd, NULL,
                                    &k_fwd, &r_fwd, &dp, NULL) == BM_OK,
          "adj fwd solve");

    // Create 4 small perturbations: p0=d_sr, p1=d_nsf, p2=d_diff, p3=d_scat
    uint32_t P = 4u;
    float *d_sr = (float *)calloc((size_t)P * gnc, sizeof(float));
    float *d_nsf = (float *)calloc((size_t)P * gnc, sizeof(float));
    float *d_diff = (float *)calloc((size_t)P * gnc, sizeof(float));
    float *d_scat = (float *)calloc((size_t)P * G * G * nc, sizeof(float));
    for (size_t id = 0u; id < nc; id++) {
        d_sr[0u * gnc + nc + id] = 1e-4f;      // thermal absorber rod worth
        d_nsf[1u * gnc + nc + id] = 1e-4f;     // thermal fission boost
        d_diff[2u * gnc + id] = 2e-3f;         // fast diffusion increase
        d_scat[3u * G * G * nc + 1u * nc + id] = 1e-4f; // downscatter boost
    }

    bm_nuclear_adjoint_params ap = make_adj_p(nx, ny, nz, G, P);
    ap.max_outer = 120u;
    ap.tol = 1e-6f;
    ap.keff_fwd = k_fwd;
    float *phi_adj = (float *)malloc(gnc * sizeof(float));
    float drho[4], kin[4];
    float inv_v[2] = {1e-7f, 4.5e-6f};
    CHECK(bm_cpu_nuclear_adjoint_f32(d, sr, nsf, ss, chi, NULL, inv_v, phi_fwd,
                                     d_sr, d_nsf, d_diff, d_scat, phi_adj, drho,
                                     kin, &ap, NULL) == BM_OK,
          "adj solve ok");

    // A. Exact forward-adjoint eigenvalue equality |k^* - k| < 1e-5
    CHECK(fabs((double)kin[0] - (double)k_fwd) < 1e-5,
          "k_adj=%.7f vs k_fwd=%.7f (diff=%.2e)", kin[0], k_fwd,
          fabs((double)kin[0] - (double)k_fwd));
    CHECK(kin[3] < 1e-5f, "adj res=%.2e", kin[3]);
    // With chi_d == NULL (defaults to chi), beta_eff == beta_phys identically!
    CHECK(fabs((double)kin[1] - (double)ap.beta_phys) < 1e-6,
          "beta_eff=%.7f vs beta_phys=%.7f", kin[1], ap.beta_phys);
    CHECK(kin[2] > 0.0f, "lambda_eff=%.3e > 0", kin[2]);

    // B. Exact Adjoint Identity <phi^*, L phi> == <L^* phi^*, phi>
    // Verify using the discrete operator directly (L phi and L^* phi^*)
    double inner_L = 0.0, inner_Lt = 0.0;
    double inv_dx2 = 1.0 / ((double)dp.dx * dp.dx);
    double inv_dy2 = 1.0 / ((double)dp.dy * dp.dy);
    double inv_dz2 = 1.0 / ((double)dp.dz * dp.dz);
    size_t xy = (size_t)nx * ny;
    for (uint32_t g = 0u; g < G; g++) {
        for (uint32_t iz = 0u; iz < nz; iz++) {
            for (uint32_t iy = 0u; iy < ny; iy++) {
                for (uint32_t ix = 0u; ix < nx; ix++) {
                    size_t id = (size_t)iz * xy + (size_t)iy * nx + ix;
                    size_t off = (size_t)g * nc + id;
                    double dc = d[off];
                    double cxm = ix > 0u ? (2.0 * dc * d[off - 1u] / (dc + d[off - 1u])) * inv_dx2 : 0.0;
                    double cxp = ix + 1u < nx ? (2.0 * dc * d[off + 1u] / (dc + d[off + 1u])) * inv_dx2 : 0.0;
                    double cym = iy > 0u ? (2.0 * dc * d[off - nx] / (dc + d[off - nx])) * inv_dy2 : 0.0;
                    double cyp = iy + 1u < ny ? (2.0 * dc * d[off + nx] / (dc + d[off + nx])) * inv_dy2 : 0.0;
                    double czm = iz > 0u ? (2.0 * dc * d[off - xy] / (dc + d[off - xy])) * inv_dz2 : 0.0;
                    double czp = iz + 1u < nz ? (2.0 * dc * d[off + xy] / (dc + d[off + xy])) * inv_dz2 : 0.0;
                    double bc = 0.0;
                    if (ix == 0u || ix + 1u == nx) bc += 2.0 * dc * inv_dx2;
                    if (iy == 0u || iy + 1u == ny) bc += 2.0 * dc * inv_dy2;
                    if (iz == 0u || iz + 1u == nz) bc += 2.0 * dc * inv_dz2;
                    double diag = sr[off] + cxm + cxp + cym + cyp + czm + czp + bc;
                    double l_f = diag * phi_fwd[off];
                    double l_a = diag * phi_adj[off];
                    if (ix > 0u) { l_f -= cxm * phi_fwd[off - 1u]; l_a -= cxm * phi_adj[off - 1u]; }
                    if (ix + 1u < nx) { l_f -= cxp * phi_fwd[off + 1u]; l_a -= cxp * phi_adj[off + 1u]; }
                    if (iy > 0u) { l_f -= cym * phi_fwd[off - nx]; l_a -= cym * phi_adj[off - nx]; }
                    if (iy + 1u < ny) { l_f -= cyp * phi_fwd[off + nx]; l_a -= cyp * phi_adj[off + nx]; }
                    if (iz > 0u) { l_f -= czm * phi_fwd[off - xy]; l_a -= czm * phi_adj[off - xy]; }
                    if (iz + 1u < nz) { l_f -= czp * phi_fwd[off + xy]; l_a -= czp * phi_adj[off + xy]; }
                    uint32_t gp = 1u - g;
                    l_f -= ss[(gp * G + g) * nc + id] * phi_fwd[gp * nc + id];
                    l_a -= ss[(g * G + gp) * nc + id] * phi_adj[gp * nc + id];
                    inner_L += phi_adj[off] * l_f;
                    inner_Lt += l_a * phi_fwd[off];
                }
            }
        }
    }
    CHECK(fabs(inner_L - inner_Lt) / fabs(inner_L) < 1e-6,
          "Adjoint identity rel=%.2e", fabs(inner_L - inner_Lt) / fabs(inner_L));

    // C. Exact First-Order Perturbation Worth vs Direct Finite-Difference Re-Solve (< 1%)
    float *tmp = (float *)malloc(gnc * sizeof(float));
    float *tmp_s = (float *)malloc((size_t)G * G * nc * sizeof(float));
    float *phi_p = (float *)malloc(gnc * sizeof(float));
    for (uint32_t pid = 0u; pid < P; pid++) {
        const float *dp_d = d, *dp_sr = sr, *dp_nsf = nsf, *dp_ss = ss;
        if (pid == 0u) {
            for (size_t i = 0u; i < gnc; i++) tmp[i] = sr[i] + d_sr[pid * gnc + i];
            dp_sr = tmp;
        } else if (pid == 1u) {
            for (size_t i = 0u; i < gnc; i++) tmp[i] = nsf[i] + d_nsf[pid * gnc + i];
            dp_nsf = tmp;
        } else if (pid == 2u) {
            for (size_t i = 0u; i < gnc; i++) tmp[i] = d[i] + d_diff[pid * gnc + i];
            dp_d = tmp;
        } else {
            for (size_t i = 0u; i < (size_t)G * G * nc; i++) {
                tmp_s[i] = ss[i] + d_scat[pid * G * G * nc + i];
            }
            dp_ss = tmp_s;
        }
        float kp = 0.0f;
        CHECK(bm_cpu_nuclear_diff3d_f32(dp_d, dp_sr, dp_nsf, dp_ss, chi,
                                        phi_fwd, phi_p, NULL, &kp, NULL, &dp,
                                        NULL) == BM_OK,
              "fd re-solve p%u", pid);
        double drho_fd = (1.0 / (double)k_fwd) - (1.0 / (double)kp);
        double rel = fabs((double)drho[pid] - drho_fd) / fabs(drho_fd);
        CHECK(rel < 0.01, "pert %u drho=%.6e vs fd=%.6e (rel=%.3e)", pid,
              drho[pid], drho_fd, rel);
    }

    free(d); free(sr); free(nsf); free(ss); free(phi_fwd); free(phi_adj);
    free(d_sr); free(d_nsf); free(d_diff); free(d_scat);
    free(tmp); free(tmp_s); free(phi_p);
}

// ---------------------------------------------------------------------------
// 8. 4-Thread CPU TSan Concurrency Stress
// ---------------------------------------------------------------------------

static void *cpu_tsan_worker(void *arg)
{
    int tid = *(int *)arg;
    // Deplete
    bm_nuclear_deplete_params dp = make_deplete_p(8u, 8u, 1.0f);
    dp.threads = 2u;
    float n0[64], amat[512], nout[64];
    memset(amat, 0, sizeof amat);
    for (int b = 0; b < 8; b++) {
        for (int i = 0; i < 8; i++) {
            n0[b * 8 + i] = 1.0f + 0.01f * (float)tid;
            amat[b * 64 + i * 8 + i] = -0.1f * (float)(i + 1);
            if (i + 1 < 8) amat[b * 64 + (i + 1) * 8 + i] = 0.1f * (float)(i + 1);
        }
    }
    bm_status st = bm_cpu_nuclear_deplete_f32(n0, amat, NULL, NULL, nout, NULL,
                                              &dp, NULL);
    CHECK(st == BM_OK, "tsan cpu dep tid=%d", tid);

    // Kinetics
    bm_nuclear_kinetics_params kp = make_kinetics_p(8u, 16u, 0.01f);
    kp.threads = 2u;
    kp.flags = BM_NUCLEAR_KIN_FLAG_INIT_EQUIL;
    float y0[64], yout[64], rbuf[32];
    const float beta[6] = {0.000215f, 0.001424f, 0.001274f,
                           0.002568f, 0.000748f, 0.000273f};
    const float lam[6] = {0.0124f, 0.0305f, 0.111f, 0.301f, 1.14f, 3.01f};
    for (int b = 0; b < 8; b++) {
        memset(y0 + b * 8, 0, 8 * sizeof(float));
        y0[b * 8 + 0] = 1.0f;
        y0[b * 8 + 7] = 600.0f;
        rbuf[b * 4 + 0] = 0.001f;
        rbuf[b * 4 + 1] = 0.0f;
        rbuf[b * 4 + 2] = 0.0f;
        rbuf[b * 4 + 3] = 0.0f;
    }
    st = bm_cpu_nuclear_kinetics_f32(y0, beta, lam, rbuf, NULL, yout, NULL,
                                     NULL, NULL, &kp, NULL);
    CHECK(st == BM_OK, "tsan cpu kin tid=%d", tid);

    // Subchannel
    bm_nuclear_subchannel_params sp = make_sub_p(8u, 8u);
    sp.threads = 2u;
    float ql[64], ch[32], ho[64], po[64], vo[64], to[320];
    for (int i = 0; i < 64; i++) ql[i] = 20000.0f;
    for (int b = 0; b < 8; b++) {
        ch[b * 4 + 0] = 0.35f;
        ch[b * 4 + 1] = 1.30e6f;
        ch[b * 4 + 2] = 15.5e6f;
        ch[b * 4 + 3] = 1.0f;
    }
    st = bm_cpu_nuclear_subchannel_f32(ql, ch, ho, po, vo, to, NULL, NULL, NULL,
                                       &sp, NULL);
    CHECK(st == BM_OK, "tsan cpu sub tid=%d", tid);
    return NULL;
}

static void fill_hetero_diff_xs(uint32_t nx, uint32_t ny, uint32_t nz,
                                uint32_t G, float *d, float *sr, float *nsf,
                                float *ss, float *chi);

static void test_cpu_audit_hardening(void)
{
    // 1. FLUX_LIB NONFINITE > RANGE when flux_in < 0 AND n0/a_xs has NaN
    {
        bm_nuclear_deplete_params dp = make_deplete_p(2u, 2u, 10.0f);
        dp.mode = BM_NUCLEAR_DEPLETE_FLUX_LIB;
        float n0_buf[4] = {NAN, 1.0f, 1.0f, 1.0f};
        float adec[4] = {-1.0f, 0.0f, 1.0f, 0.0f};
        float axs[4] = {-0.1f, 0.0f, 0.1f, 0.0f};
        float flx[2] = {-5.0f, -2.0f};
        float nout[4];
        bm_status rc1 = bm_cpu_nuclear_deplete_f32(n0_buf, adec, axs, flx, nout,
                                                   NULL, &dp, NULL);
        CHECK(rc1 == BM_ERR_NONFINITE, "flux_lib NAN>RNG n0 got=%d", rc1);
        n0_buf[0] = 1.0f;
        axs[3] = INFINITY;
        bm_status rc2 = bm_cpu_nuclear_deplete_f32(n0_buf, adec, axs, flx, nout,
                                                   NULL, &dp, NULL);
        CHECK(rc2 == BM_ERR_NONFINITE, "flux_lib NAN>RNG axs got=%d", rc2);
    }

    // 2. Kinetics NONFINITE > RANGE when beta < 0 AND y0 has NaN
    {
        bm_nuclear_kinetics_params kp = make_kinetics_p(2u, 8u, 0.01f);
        float bad_beta[6] = {-0.001f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        float lam[6] = {0.01f, 0.03f, 0.1f, 0.3f, 1.0f, 3.0f};
        float y0_buf[16];
        memset(y0_buf, 0, sizeof y0_buf);
        y0_buf[0] = 1.0f;
        y0_buf[7] = 600.0f;
        y0_buf[8] = NAN;
        y0_buf[15] = 600.0f;
        float rbuf[8] = {0};
        float yout[16];
        bm_status rc = bm_cpu_nuclear_kinetics_f32(y0_buf, bad_beta, lam, rbuf,
                                                   NULL, yout, NULL, NULL, NULL,
                                                   &kp, NULL);
        CHECK(rc == BM_ERR_NONFINITE, "kin NAN>RNG beta<0 got=%d", rc);
    }

    // 3. Extreme-stiffness CRAM-16 Bateman depletion (|A * dt| = 1e22 > 1.8e19)
    {
        bm_nuclear_deplete_params dp = make_deplete_p(1u, 3u, 1e5f);
        float amat[9] = {
            -1e17f, 0.0f,  0.0f,
             1e17f, -1e-6f, 0.0f,
             0.0f,   1e-6f, 0.0f,
        };
        float n0_buf[3] = {1.0f, 0.0f, 0.0f};
        float nout[3], tot[1];
        bm_status rc = bm_cpu_nuclear_deplete_f32(n0_buf, amat, NULL, NULL,
                                                  nout, tot, &dp, NULL);
        double ex2 = exp(-0.1);
        double ex3 = 1.0 - ex2;
        CHECK(rc == BM_OK, "stiff 1e22 cpu rc=%d", rc);
        CHECK(fabs((double)nout[0]) < 1e-6 &&
                  fabs((double)nout[1] - ex2) < 1e-5 &&
                  fabs((double)nout[2] - ex3) < 1e-5 &&
                  fabs((double)tot[0] - 1.0) < 1e-5,
              "stiff 1e22 cpu vals=%.3e %.6f %.6f tot=%.6f", nout[0], nout[1],
              nout[2], tot[0]);
    }

    // 4. Extreme-scale phi_init = 1e25f in diff3d
    {
        uint32_t nx = 6u, ny = 6u, nz = 6u, G = 2u;
        size_t nc = 216u, gnc = 432u;
        bm_nuclear_diff3d_params dp = make_diff3d_p(nx, ny, nz, G);
        float *d = (float *)malloc(gnc * 4u), *sr = (float *)malloc(gnc * 4u);
        float *nsf = (float *)malloc(gnc * 4u), *ss = (float *)malloc(4u * nc * 4u);
        float *phi_hi = (float *)malloc(gnc * 4u);
        float *phi_a = (float *)malloc(gnc * 4u), *phi_b = (float *)malloc(gnc * 4u);
        float chi[2], ka = 0.0f, kb = 0.0f;
        fill_hetero_diff_xs(nx, ny, nz, G, d, sr, nsf, ss, chi);
        for (size_t i = 0u; i < gnc; i++) phi_hi[i] = 1e25f;
        CHECK(bm_cpu_nuclear_diff3d_f32(d, sr, nsf, ss, chi, NULL, phi_a, NULL,
                                        &ka, NULL, &dp, NULL) == BM_OK,
              "diff ref");
        CHECK(bm_cpu_nuclear_diff3d_f32(d, sr, nsf, ss, chi, phi_hi, phi_b,
                                        NULL, &kb, NULL, &dp, NULL) == BM_OK,
              "diff phi_init=1e25");
        CHECK(fabs((double)ka - (double)kb) < 1e-5, "diff 1e25 k=%.6f vs %.6f",
              kb, ka);
        free(d); free(sr); free(nsf); free(ss); free(phi_hi); free(phi_a);
        free(phi_b);
    }
}

static void test_cpu_tsan_stress(void)
{
    pthread_t th[4];
    int ids[4] = {0, 1, 2, 3};
    for (int i = 0; i < 4; i++) pthread_create(&th[i], NULL, cpu_tsan_worker, &ids[i]);
    for (int i = 0; i < 4; i++) pthread_join(th[i], NULL);
}


// ---------------------------------------------------------------------------
// 9. Hardware Metal Buffer & Canary Helpers
// ---------------------------------------------------------------------------

static id<MTLBuffer> make_shared_buf(id<MTLDevice> dev, size_t bytes)
{
    size_t sz = bytes > 0u ? bytes : 16u;
    id<MTLBuffer> b = [dev newBufferWithLength:sz
                                       options:MTLResourceStorageModeShared];
    CHECK(b != nil, "newBufferWithLength(%zu)", sz);
    if (b) memset([b contents], 0, sz);
    return b;
}

static id<MTLBuffer> make_shared_from(id<MTLDevice> dev, const void *src,
                                      size_t bytes)
{
    id<MTLBuffer> b = make_shared_buf(dev, bytes);
    if (b && src && bytes > 0u) memcpy([b contents], src, bytes);
    return b;
}

static id<MTLBuffer> make_private_from(id<MTLDevice> dev,
                                       id<MTLCommandQueue> q, const void *src,
                                       size_t bytes)
{
    size_t sz = bytes > 0u ? bytes : 16u;
    id<MTLBuffer> pb = [dev newBufferWithLength:sz
                                        options:MTLResourceStorageModePrivate];
    CHECK(pb != nil, "newPrivate(%zu)", sz);
    if (!pb) return nil;
    if (src && bytes > 0u) {
        id<MTLBuffer> st = make_shared_from(dev, src, bytes);
        id<MTLCommandBuffer> cb = [q commandBuffer];
        id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
        [bl copyFromBuffer:st
              sourceOffset:0u
                  toBuffer:pb
         destinationOffset:0u
                      size:bytes];
        [bl endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
    }
    return pb;
}

static void read_private_buf(id<MTLDevice> dev, id<MTLCommandQueue> q,
                             id<MTLBuffer> pb, void *dst, size_t bytes)
{
    id<MTLBuffer> st = make_shared_buf(dev, bytes);
    id<MTLCommandBuffer> cb = [q commandBuffer];
    id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
    [bl copyFromBuffer:pb
          sourceOffset:0u
              toBuffer:st
     destinationOffset:0u
                  size:bytes];
    [bl endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    memcpy(dst, [st contents], bytes);
}

static bm_nuclear_buf mk_nb(id<MTLBuffer> b, size_t off)
{
    bm_nuclear_buf r;
    r.buf = (__bridge void *)b;
    r.off = off;
    return r;
}

static bm_nuclear_buf mk_null_nb(void)
{
    bm_nuclear_buf r;
    r.buf = NULL;
    r.off = 0u;
    return r;
}

static id<MTLBuffer> make_canary_buf(id<MTLDevice> dev, size_t off,
                                     size_t payload, const void *src)
{
    size_t tail = 64u;
    size_t total = off + payload + tail;
    id<MTLBuffer> b = [dev newBufferWithLength:total
                                       options:MTLResourceStorageModeShared];
    CHECK(b != nil, "canary buf(%zu)", total);
    if (!b) return nil;
    uint8_t *raw = (uint8_t *)[b contents];
    memset(raw, 0xA5, total);
    if (src && payload > 0u) memcpy(raw + off, src, payload);
    return b;
}

static void check_canary_buf(id<MTLBuffer> b, size_t off, size_t payload,
                             const char *tag)
{
    const uint8_t *raw = (const uint8_t *)[b contents];
    size_t total = [b length];
    int ok = 1;
    for (size_t i = 0u; i < off; i++) {
        if (raw[i] != 0xA5u) ok = 0;
    }
    for (size_t i = off + payload; i < total; i++) {
        if (raw[i] != 0xA5u) ok = 0;
    }
    CHECK(ok, "canary clobbered on %s (off=%zu payload=%zu)", tag, off, payload);
}

static void fill_hetero_diff_xs(uint32_t nx, uint32_t ny, uint32_t nz,
                                uint32_t G, float *d, float *sr, float *nsf,
                                float *ss, float *chi)
{
    size_t nc = (size_t)nx * ny * nz;
    memset(ss, 0, (size_t)G * G * nc * sizeof(float));
    if (G == 2u) {
        chi[0] = 0.96f;
        chi[1] = 0.04f;
    } else {
        for (uint32_t g = 0u; g < G; g++) {
            chi[g] = (g == 0u) ? 0.70f : (g == 1u ? 0.25f : 0.05f / (float)(G - 2u));
        }
    }
    for (uint32_t iz = 0u; iz < nz; iz++) {
        for (uint32_t iy = 0u; iy < ny; iy++) {
            for (uint32_t ix = 0u; ix < nx; ix++) {
                size_t id = ((size_t)iz * ny + iy) * nx + ix;
                int inner = (ix >= nx / 4u && ix < (3u * nx) / 4u &&
                             iy >= ny / 4u && iy < (3u * ny) / 4u);
                for (uint32_t g = 0u; g < G; g++) {
                    float fg = (float)g / (float)(G > 1u ? G - 1u : 1u);
                    d[g * nc + id] = (inner ? 1.50f : 1.65f) - 1.10f * fg;
                    sr[g * nc + id] = (inner ? 0.024f : 0.028f) + 0.055f * fg;
                    nsf[g * nc + id] =
                        (inner ? 0.009f : 0.006f) + (inner ? 0.135f : 0.095f) * fg;
                    if (g + 1u < G) {
                        ss[(g * G + (g + 1u)) * nc + id] = inner ? 0.017f : 0.020f;
                    }
                    if (g > 0u && G == 2u) {
                        ss[(g * G + (g - 1u)) * nc + id] = 0.0008f;
                    }
                }
            }
        }
    }
}

static void fill_bateman_batch(uint32_t B, uint32_t M, uint32_t mode,
                               float *n0, float *amat, float *fmat, float *flx)
{
    memset(amat, 0,
           (mode == BM_NUCLEAR_DEPLETE_BATCH_MAT ? (size_t)B : 1u) * M * M *
               sizeof(float));
    if (fmat) memset(fmat, 0, (size_t)M * M * sizeof(float));
    uint32_t nmat = (mode == BM_NUCLEAR_DEPLETE_BATCH_MAT) ? B : 1u;
    for (uint32_t b = 0u; b < B; b++) {
        for (uint32_t i = 0u; i < M; i++) {
            n0[(size_t)b * M + i] =
                (i == 0u) ? (1.0f + 0.02f * (float)(b & 15u))
                          : (0.05f / (float)(i + 1u));
        }
        if (flx) flx[b] = 1.0f + 0.1f * (float)(b & 7u);
    }
    for (uint32_t b = 0u; b < nmat; b++) {
        float *A = amat + (size_t)b * M * M;
        float sc = 1.0f + 0.03f * (float)(b & 7u);
        for (uint32_t i = 0u; i < M; i++) {
            float lam = (i % 5u == 2u) ? (2.1e-5f * sc)
                                       : (1.0e-7f * (float)(i + 1u) * sc);
            A[i * M + i] = -lam;
            if (i + 1u < M) A[(i + 1u) * M + i] = 0.85f * lam;
            if (i + 2u < M && (i & 1u)) A[(i + 2u) * M + i] = 0.15f * lam;
        }
    }
    if (fmat) {
        for (uint32_t i = 0u; i < M; i++) {
            float sig = 2.0e-6f * (float)((i % 4u) + 1u);
            fmat[i * M + i] = -sig;
            if (i + 1u < M) fmat[(i + 1u) * M + i] = 0.7f * sig;
            if (i == 0u && M >= 4u) {
                fmat[2u * M + 0u] += 0.2f * sig;
                fmat[3u * M + 0u] += 0.1f * sig;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 10. HW Parity: 1T == 10T == GPU == HETERO == AUTO Across All 6 Pillars
// ---------------------------------------------------------------------------

static void test_gpu_parity_all(id<MTLDevice> dev, bm_gpu_nuclear *ctxs[4])
{
    // --- Pillar 1: diff3d (2g mixed odd/even 11x9x7 + 4g 8x8x8 + phi_init + NULL opt) ---
    {
        uint32_t dims[2][4] = {{11u, 9u, 7u, 2u}, {8u, 8u, 8u, 4u}};
        for (int tc = 0; tc < 2; tc++) {
            uint32_t nx = dims[tc][0], ny = dims[tc][1], nz = dims[tc][2],
                     G = dims[tc][3];
            size_t nc = (size_t)nx * ny * nz, gnc = (size_t)G * nc;
            bm_nuclear_diff3d_params par = make_diff3d_p(nx, ny, nz, G);
            par.max_outer = 100u;
            float *d = (float *)malloc(gnc * sizeof(float));
            float *sr = (float *)malloc(gnc * sizeof(float));
            float *nsf = (float *)malloc(gnc * sizeof(float));
            float *ss = (float *)malloc((size_t)G * G * nc * sizeof(float));
            float *chi = (float *)malloc((size_t)G * sizeof(float));
            float *pinit = (float *)malloc(gnc * sizeof(float));
            fill_hetero_diff_xs(nx, ny, nz, G, d, sr, nsf, ss, chi);
            for (size_t i = 0u; i < gnc; i++) {
                pinit[i] = 0.5f + 0.01f * (float)(i & 7u);
            }

            float *phi_cpu = (float *)malloc(gnc * sizeof(float));
            float *pwr_cpu = (float *)malloc(nc * sizeof(float));
            float k_cpu = 0.0f, r_cpu = 0.0f;
            bm_nuclear_info icpu, icpu_np;
            CHECK(bm_cpu_nuclear_diff3d_f32(d, sr, nsf, ss, chi,
                                            tc ? pinit : NULL, phi_cpu, pwr_cpu,
                                            &k_cpu, &r_cpu, &par,
                                            &icpu) == BM_OK,
                  "diff cpu %d", tc);
            CHECK(bm_cpu_nuclear_diff3d_f32(d, sr, nsf, ss, chi,
                                            tc ? pinit : NULL, phi_cpu, NULL,
                                            &k_cpu, &r_cpu, &par,
                                            &icpu_np) == BM_OK,
                  "diff cpu np %d", tc);
            CHECK(fabs(icpu.total_value - icpu_np.total_value) < 1e-6 &&
                      fabs(icpu.aux_value - icpu_np.aux_value) < 1e-6,
                  "diff cpu info parity NULL power_out");

            id<MTLBuffer> bd = make_shared_from(dev, d, gnc * 4u);
            id<MTLBuffer> bsr = make_shared_from(dev, sr, gnc * 4u);
            id<MTLBuffer> bnsf = make_shared_from(dev, nsf, gnc * 4u);
            id<MTLBuffer> bss =
                make_shared_from(dev, ss, (size_t)G * G * nc * 4u);
            id<MTLBuffer> bchi = make_shared_from(dev, chi, (size_t)G * 4u);
            id<MTLBuffer> bpi = make_shared_from(dev, pinit, gnc * 4u);
            id<MTLBuffer> bphi = make_shared_buf(dev, gnc * 4u);
            id<MTLBuffer> bpwr = make_shared_buf(dev, nc * 4u);
            id<MTLBuffer> bk = make_shared_buf(dev, 4u);
            id<MTLBuffer> br = make_shared_buf(dev, 4u);

            bm_nuclear_mode modes[3] = {BM_NUCLEAR_CPU, BM_NUCLEAR_GPU,
                                        BM_NUCLEAR_AUTO};
            for (int m = 0; m < 3; m++) {
                bm_gpu_nuclear *c = ctxs[modes[m]];
                bm_nuclear_info ig, ig_np;
                CHECK(bm_gpu_nuclear_diff3d_f32(
                          c, mk_nb(bd, 0), mk_nb(bsr, 0), mk_nb(bnsf, 0),
                          mk_nb(bss, 0), mk_nb(bchi, 0),
                          tc ? mk_nb(bpi, 0) : mk_null_nb(), mk_nb(bphi, 0),
                          mk_nb(bpwr, 0), mk_nb(bk, 0), mk_nb(br, 0), &par,
                          &ig) == BM_OK,
                      "diff mode %d tc %d", m, tc);
                float kg = *(const float *)[bk contents];
                CHECK(fabs((double)kg - (double)k_cpu) < 1e-5,
                      "diff tc=%d m=%d keff=%.7f cpu=%.7f", tc, m, kg, k_cpu);
                CHECK(rel_l2((const float *)[bphi contents], phi_cpu, gnc) <
                          5e-4,
                      "diff tc=%d m=%d phi rel=%.2e", tc, m,
                      rel_l2((const float *)[bphi contents], phi_cpu, gnc));
                CHECK(rel_l2((const float *)[bpwr contents], pwr_cpu, nc) <
                          5e-4,
                      "diff tc=%d m=%d pwr rel=%.2e", tc, m,
                      rel_l2((const float *)[bpwr contents], pwr_cpu, nc));
                CHECK(fabs(ig.total_value - icpu.total_value) < 1e-5 &&
                          fabs(ig.output_rms - icpu.output_rms) < 5e-4,
                      "diff tc=%d m=%d info", tc, m);
                CHECK(bm_gpu_nuclear_diff3d_f32(
                          c, mk_nb(bd, 0), mk_nb(bsr, 0), mk_nb(bnsf, 0),
                          mk_nb(bss, 0), mk_nb(bchi, 0),
                          tc ? mk_nb(bpi, 0) : mk_null_nb(), mk_nb(bphi, 0),
                          mk_null_nb(), mk_nb(bk, 0), mk_null_nb(), &par,
                          &ig_np) == BM_OK,
                      "diff np mode %d tc %d", m, tc);
                CHECK(fabs(ig.total_value - ig_np.total_value) < 1e-6 &&
                          fabs(ig.output_rms - ig_np.output_rms) < 1e-6,
                      "diff gpu info parity NULL opt");
            }
            free(d); free(sr); free(nsf); free(ss); free(chi); free(pinit);
            free(phi_cpu); free(pwr_cpu);
        }
    }

    // --- Pillar 2: deplete (M=16 BATCH, M=32 FLUX, M=48 BATCH, M=64 FLUX) ---
    {
        uint32_t cfgs[4][3] = {
            {64u, 16u, BM_NUCLEAR_DEPLETE_BATCH_MAT},
            {64u, 32u, BM_NUCLEAR_DEPLETE_FLUX_LIB},
            {32u, 48u, BM_NUCLEAR_DEPLETE_BATCH_MAT},
            {32u, 64u, BM_NUCLEAR_DEPLETE_FLUX_LIB},
        };
        for (int tc = 0; tc < 4; tc++) {
            uint32_t B = cfgs[tc][0], M = cfgs[tc][1], dmode = cfgs[tc][2];
            bm_nuclear_deplete_params par = make_deplete_p(B, M, 86400.0f);
            par.mode = (bm_nuclear_deplete_mode)dmode;
            size_t amat_n =
                (dmode == BM_NUCLEAR_DEPLETE_BATCH_MAT ? (size_t)B : 1u) * M *
                M;
            float *n0 = (float *)malloc((size_t)B * M * 4u);
            float *amat = (float *)malloc(amat_n * 4u);
            float *fmat = (dmode == BM_NUCLEAR_DEPLETE_FLUX_LIB)
                              ? (float *)malloc((size_t)M * M * 4u)
                              : NULL;
            float *flx = (dmode == BM_NUCLEAR_DEPLETE_FLUX_LIB)
                             ? (float *)malloc((size_t)B * 4u)
                             : NULL;
            fill_bateman_batch(B, M, dmode, n0, amat, fmat, flx);

            float *nout_c = (float *)malloc((size_t)B * M * 4u);
            float *bu_c = (float *)malloc((size_t)B * 4u);
            bm_nuclear_info icpu;
            CHECK(bm_cpu_nuclear_deplete_f32(n0, amat, fmat, flx, nout_c, bu_c,
                                             &par, &icpu) == BM_OK,
                  "dep cpu tc=%d", tc);

            id<MTLBuffer> bn0 = make_shared_from(dev, n0, (size_t)B * M * 4u);
            id<MTLBuffer> ba = make_shared_from(dev, amat, amat_n * 4u);
            id<MTLBuffer> bf =
                fmat ? make_shared_from(dev, fmat, (size_t)M * M * 4u) : nil;
            id<MTLBuffer> bflx =
                flx ? make_shared_from(dev, flx, (size_t)B * 4u) : nil;
            id<MTLBuffer> bnout = make_shared_buf(dev, (size_t)B * M * 4u);
            id<MTLBuffer> bbu = make_shared_buf(dev, (size_t)B * 4u);

            bm_nuclear_mode modes[4] = {BM_NUCLEAR_CPU, BM_NUCLEAR_GPU,
                                        BM_NUCLEAR_HETERO, BM_NUCLEAR_AUTO};
            for (int m = 0; m < 4; m++) {
                bm_gpu_nuclear *c = ctxs[modes[m]];
                bm_nuclear_info ig, ig_nb;
                CHECK(bm_gpu_nuclear_deplete_f32(
                          c, mk_nb(bn0, 0), mk_nb(ba, 0),
                          bf ? mk_nb(bf, 0) : mk_null_nb(),
                          bflx ? mk_nb(bflx, 0) : mk_null_nb(),
                          mk_nb(bnout, 0), mk_nb(bbu, 0), &par, &ig) == BM_OK,
                      "dep tc=%d m=%d", tc, m);
                CHECK(rel_l2((const float *)[bnout contents], nout_c,
                             (size_t)B * M) < 1e-5,
                      "dep tc=%d m=%d nout rel=%.2e", tc, m,
                      rel_l2((const float *)[bnout contents], nout_c,
                             (size_t)B * M));
                CHECK(rel_l2((const float *)[bbu contents], bu_c, B) < 1e-5,
                      "dep tc=%d m=%d bu rel=%.2e", tc, m,
                      rel_l2((const float *)[bbu contents], bu_c, B));
                CHECK(fabs(ig.total_value - icpu.total_value) /
                              (fabs(icpu.total_value) + 1e-9) <
                          1e-5,
                      "dep tc=%d m=%d info total", tc, m);
                CHECK(bm_gpu_nuclear_deplete_f32(
                          c, mk_nb(bn0, 0), mk_nb(ba, 0),
                          bf ? mk_nb(bf, 0) : mk_null_nb(),
                          bflx ? mk_nb(bflx, 0) : mk_null_nb(),
                          mk_nb(bnout, 0), mk_null_nb(), &par, &ig_nb) == BM_OK,
                      "dep nb tc=%d m=%d", tc, m);
                CHECK(fabs(ig.total_value - ig_nb.total_value) < 1e-5,
                      "dep info parity NULL total_atoms");
            }
            free(n0); free(amat); free(fmat); free(flx); free(nout_c);
            free(bu_c);
        }
    }

    // --- Pillar 3: kinetics (tabulated + parametric rho, INIT_EQUIL, NULL opt) ---
    {
        uint32_t B = 64u, nt = 64u;
        const float beta[6] = {0.000215f, 0.001424f, 0.001274f,
                               0.002568f, 0.000748f, 0.000273f};
        const float lam[6] = {0.0124f, 0.0305f, 0.111f, 0.301f, 1.14f, 3.01f};
        float *y0 = (float *)calloc((size_t)B * 8u, 4u);
        float *rp = (float *)malloc((size_t)B * 4u * 4u);
        float *rt = (float *)malloc((size_t)B * (nt + 1u) * 4u);
        for (uint32_t b = 0u; b < B; b++) {
            y0[b * 8u + 0u] = 1.0f + 0.05f * (float)(b & 7u);
            y0[b * 8u + 7u] = 580.0f + 2.0f * (float)(b & 15u);
            rp[b * 4u + 0u] = 0.002f + 0.0002f * (float)(b & 7u);
            rp[b * 4u + 1u] = 0.0005f;
            rp[b * 4u + 2u] = 0.2f;
            rp[b * 4u + 3u] = 0.0f;
            for (uint32_t s = 0u; s <= nt; s++) {
                rt[b * (nt + 1u) + s] =
                    0.0015f * sinf(0.1f * (float)s) + 0.0005f * (float)(b & 3u);
            }
        }
        for (int use_tab = 0; use_tab < 2; use_tab++) {
            bm_nuclear_kinetics_params par = make_kinetics_p(B, nt, 0.005f);
            par.flags = BM_NUCLEAR_KIN_FLAG_INIT_EQUIL;
            float *yc = (float *)malloc((size_t)B * 8u * 4u);
            float *pkc = (float *)malloc((size_t)B * 4u);
            float *enc = (float *)malloc((size_t)B * 4u);
            float *trc = (float *)malloc((size_t)B * nt * 4u);
            bm_nuclear_info icpu;
            CHECK(bm_cpu_nuclear_kinetics_f32(y0, beta, lam, rp,
                                              use_tab ? rt : NULL, yc, pkc, enc,
                                              trc, &par, &icpu) == BM_OK,
                  "kin cpu tab=%d", use_tab);

            id<MTLBuffer> by0 = make_shared_from(dev, y0, (size_t)B * 8u * 4u);
            id<MTLBuffer> bb = make_shared_from(dev, beta, 24u);
            id<MTLBuffer> bl = make_shared_from(dev, lam, 24u);
            id<MTLBuffer> brp = make_shared_from(dev, rp, (size_t)B * 16u);
            id<MTLBuffer> brt =
                make_shared_from(dev, rt, (size_t)B * (nt + 1u) * 4u);
            id<MTLBuffer> byo = make_shared_buf(dev, (size_t)B * 8u * 4u);
            id<MTLBuffer> bpk = make_shared_buf(dev, (size_t)B * 4u);
            id<MTLBuffer> ben = make_shared_buf(dev, (size_t)B * 4u);
            id<MTLBuffer> btr = make_shared_buf(dev, (size_t)B * nt * 4u);

            bm_nuclear_mode modes[4] = {BM_NUCLEAR_CPU, BM_NUCLEAR_GPU,
                                        BM_NUCLEAR_HETERO, BM_NUCLEAR_AUTO};
            for (int m = 0; m < 4; m++) {
                bm_gpu_nuclear *c = ctxs[modes[m]];
                bm_nuclear_info ig, ig_no;
                CHECK(bm_gpu_nuclear_kinetics_f32(
                          c, mk_nb(by0, 0), mk_nb(bb, 0), mk_nb(bl, 0),
                          mk_nb(brp, 0), use_tab ? mk_nb(brt, 0) : mk_null_nb(),
                          mk_nb(byo, 0), mk_nb(bpk, 0), mk_nb(ben, 0),
                          mk_nb(btr, 0), &par, &ig) == BM_OK,
                      "kin tab=%d m=%d", use_tab, m);
                CHECK(rel_l2((const float *)[byo contents], yc,
                             (size_t)B * 8u) < 1e-5,
                      "kin tab=%d m=%d y rel=%.2e", use_tab, m,
                      rel_l2((const float *)[byo contents], yc,
                             (size_t)B * 8u));
                CHECK(rel_l2((const float *)[bpk contents], pkc, B) < 1e-5 &&
                          rel_l2((const float *)[ben contents], enc, B) <
                              1e-5 &&
                          rel_l2((const float *)[btr contents], trc,
                                 (size_t)B * nt) < 1e-5,
                      "kin tab=%d m=%d aux", use_tab, m);
                CHECK(fabs(ig.total_value - icpu.total_value) /
                              (fabs(icpu.total_value) + 1e-9) <
                          1e-5,
                      "kin tab=%d m=%d info total=%.6e cpu=%.6e", use_tab, m,
                      ig.total_value, icpu.total_value);
                CHECK(bm_gpu_nuclear_kinetics_f32(
                          c, mk_nb(by0, 0), mk_nb(bb, 0), mk_nb(bl, 0),
                          mk_nb(brp, 0), use_tab ? mk_nb(brt, 0) : mk_null_nb(),
                          mk_nb(byo, 0), mk_null_nb(), mk_null_nb(),
                          mk_null_nb(), &par, &ig_no) == BM_OK,
                      "kin no-opt tab=%d m=%d", use_tab, m);
                CHECK(fabs(ig.total_value - ig_no.total_value) /
                              (fabs(ig.total_value) + 1e-9) <
                          1e-5,
                      "kin info parity NULL energy_out (%.6e vs %.6e)",
                      ig.total_value, ig_no.total_value);
            }
            free(yc); free(pkc); free(enc); free(trc);
        }
        free(y0); free(rp); free(rt);
    }

    // --- Pillar 4: nem3d (hetero 10x8x6 with ADFs + currents + NULL opt) ---
    {
        uint32_t nx = 10u, ny = 8u, nz = 6u;
        size_t nn = (size_t)nx * ny * nz;
        bm_nuclear_nem3d_params par = make_nem3d_p(nx, ny, nz, 20.0f);
        float *d = (float *)malloc(2u * nn * 4u);
        float *sr = (float *)malloc(2u * nn * 4u);
        float *nsf = (float *)malloc(2u * nn * 4u);
        float *s12 = (float *)malloc(nn * 4u);
        float *adf = (float *)malloc(12u * nn * 4u);
        for (uint32_t iz = 0u; iz < nz; iz++) {
            for (uint32_t iy = 0u; iy < ny; iy++) {
                for (uint32_t ix = 0u; ix < nx; ix++) {
                    size_t id = ((size_t)iz * ny + iy) * nx + ix;
                    int inner = (ix >= 2u && ix < 8u && iy >= 2u && iy < 6u);
                    d[id] = inner ? 1.48f : 1.56f;
                    d[nn + id] = inner ? 0.39f : 0.43f;
                    sr[id] = inner ? 0.025f : 0.027f;
                    sr[nn + id] = inner ? 0.082f : 0.072f;
                    nsf[id] = inner ? 0.0088f : 0.0072f;
                    nsf[nn + id] = inner ? 0.140f : 0.115f;
                    s12[id] = inner ? 0.017f : 0.019f;
                }
            }
        }
        for (size_t i = 0u; i < 12u * nn; i++) {
            adf[i] = (i & 1u) ? 1.06f : 0.95f;
        }

        float *phic = (float *)malloc(2u * nn * 4u);
        float *jxc = (float *)malloc(2u * (nx + 1u) * ny * nz * 4u);
        float *jyc = (float *)malloc(2u * nx * (ny + 1u) * nz * 4u);
        float *jzc = (float *)malloc(2u * nx * ny * (nz + 1u) * 4u);
        float *pwrc = (float *)malloc(nn * 4u);
        float kfqc[4];
        bm_nuclear_info icpu;
        CHECK(bm_cpu_nuclear_nem3d_f32(d, sr, nsf, s12, NULL, adf, phic, jxc,
                                       jyc, jzc, pwrc, kfqc, &par,
                                       &icpu) == BM_OK,
              "nem cpu");

        id<MTLBuffer> bd = make_shared_from(dev, d, 2u * nn * 4u);
        id<MTLBuffer> bsr = make_shared_from(dev, sr, 2u * nn * 4u);
        id<MTLBuffer> bnsf = make_shared_from(dev, nsf, 2u * nn * 4u);
        id<MTLBuffer> bs12 = make_shared_from(dev, s12, nn * 4u);
        id<MTLBuffer> badf = make_shared_from(dev, adf, 12u * nn * 4u);
        id<MTLBuffer> bphi = make_shared_buf(dev, 2u * nn * 4u);
        id<MTLBuffer> bjx = make_shared_buf(dev, 2u * (nx + 1u) * ny * nz * 4u);
        id<MTLBuffer> bjy = make_shared_buf(dev, 2u * nx * (ny + 1u) * nz * 4u);
        id<MTLBuffer> bjz = make_shared_buf(dev, 2u * nx * ny * (nz + 1u) * 4u);
        id<MTLBuffer> bpwr = make_shared_buf(dev, nn * 4u);
        id<MTLBuffer> bkfq = make_shared_buf(dev, 16u);

        bm_nuclear_mode modes[3] = {BM_NUCLEAR_CPU, BM_NUCLEAR_GPU,
                                    BM_NUCLEAR_AUTO};
        for (int m = 0; m < 3; m++) {
            bm_gpu_nuclear *c = ctxs[modes[m]];
            bm_nuclear_info ig;
            CHECK(bm_gpu_nuclear_nem3d_f32(
                      c, mk_nb(bd, 0), mk_nb(bsr, 0), mk_nb(bnsf, 0),
                      mk_nb(bs12, 0), mk_null_nb(), mk_nb(badf, 0),
                      mk_nb(bphi, 0), mk_nb(bjx, 0), mk_nb(bjy, 0),
                      mk_nb(bjz, 0), mk_nb(bpwr, 0), mk_nb(bkfq, 0), &par,
                      &ig) == BM_OK,
                  "nem m=%d", m);
            const float *kg = (const float *)[bkfq contents];
            CHECK(fabs((double)kg[0] - (double)kfqc[0]) < 1e-5,
                  "nem m=%d keff=%.7f cpu=%.7f", m, kg[0], kfqc[0]);
            CHECK(kg[2] < 1e-5f, "nem m=%d balance=%.2e", m, kg[2]);
            CHECK(rel_l2((const float *)[bphi contents], phic, 2u * nn) <
                          1e-4 &&
                      rel_l2((const float *)[bjx contents], jxc,
                             2u * (nx + 1u) * ny * nz) < 1e-4 &&
                      rel_l2((const float *)[bpwr contents], pwrc, nn) < 1e-4,
                  "nem m=%d field parity", m);
            CHECK(fabs(ig.total_value - icpu.total_value) < 1e-5 &&
                      fabs(ig.aux_value - icpu.aux_value) < 5e-4,
                  "nem m=%d info", m);
        }
        free(d); free(sr); free(nsf); free(s12); free(adf);
        free(phic); free(jxc); free(jyc); free(jzc); free(pwrc);
    }

    // --- Pillar 5: subchannel (k_fuel_t > 0 Kirchhoff-log + boiling + NULL opt) ---
    {
        uint32_t B = 64u, nz = 32u;
        size_t bnz = (size_t)B * nz;
        bm_nuclear_subchannel_params par = make_sub_p(B, nz);
        par.k_fuel0 = 3.8f;
        par.k_fuel_t = 2.5e-4f;
        float *qlin = (float *)malloc(bnz * 4u);
        float *chan = (float *)malloc((size_t)B * 16u);
        for (uint32_t b = 0u; b < B; b++) {
            chan[b * 4u + 0u] = 0.28f + 0.01f * (float)(b & 15u);
            chan[b * 4u + 1u] = 1.28e6f + 2.0e4f * (float)(b & 7u);
            chan[b * 4u + 2u] = 15.5e6f;
            chan[b * 4u + 3u] =
                (b == 3u) ? 0.0f : (0.6f + 0.15f * (float)(b & 7u));
            for (uint32_t k = 0u; k < nz; k++) {
                double zf = ((double)k + 0.5) / (double)nz;
                qlin[b * nz + k] = (float)(28000.0 * sin(NUC_PI * zf));
            }
        }
        float *hc = (float *)malloc(bnz * 4u);
        float *pc = (float *)malloc(bnz * 4u);
        float *vc = (float *)malloc(bnz * 4u);
        float *tc = (float *)malloc(bnz * 5u * 4u);
        float *dnc = (float *)malloc(bnz * 4u);
        float *fbc = (float *)malloc(bnz * 4u);
        float *csc = (float *)malloc((size_t)B * 16u);
        bm_nuclear_info icpu;
        CHECK(bm_cpu_nuclear_subchannel_f32(qlin, chan, hc, pc, vc, tc, dnc,
                                            fbc, csc, &par, &icpu) == BM_OK,
              "sub cpu");

        id<MTLBuffer> bq = make_shared_from(dev, qlin, bnz * 4u);
        id<MTLBuffer> bc = make_shared_from(dev, chan, (size_t)B * 16u);
        id<MTLBuffer> bh = make_shared_buf(dev, bnz * 4u);
        id<MTLBuffer> bp = make_shared_buf(dev, bnz * 4u);
        id<MTLBuffer> bv = make_shared_buf(dev, bnz * 4u);
        id<MTLBuffer> bt = make_shared_buf(dev, bnz * 20u);
        id<MTLBuffer> bdn = make_shared_buf(dev, bnz * 4u);
        id<MTLBuffer> bfb = make_shared_buf(dev, bnz * 4u);
        id<MTLBuffer> bcs = make_shared_buf(dev, (size_t)B * 16u);

        bm_nuclear_mode modes[4] = {BM_NUCLEAR_CPU, BM_NUCLEAR_GPU,
                                    BM_NUCLEAR_HETERO, BM_NUCLEAR_AUTO};
        for (int m = 0; m < 4; m++) {
            bm_gpu_nuclear *c = ctxs[modes[m]];
            bm_nuclear_info ig, ig_no;
            CHECK(bm_gpu_nuclear_subchannel_f32(
                      c, mk_nb(bq, 0), mk_nb(bc, 0), mk_nb(bh, 0),
                      mk_nb(bp, 0), mk_nb(bv, 0), mk_nb(bt, 0), mk_nb(bdn, 0),
                      mk_nb(bfb, 0), mk_nb(bcs, 0), &par, &ig) == BM_OK,
                  "sub m=%d", m);
            CHECK(rel_l2((const float *)[bh contents], hc, bnz) < 1e-5 &&
                      rel_l2((const float *)[bp contents], pc, bnz) < 1e-5 &&
                      rel_l2((const float *)[bv contents], vc, bnz) < 1e-4 &&
                      rel_l2((const float *)[bt contents], tc, bnz * 5u) <
                          1e-5 &&
                      rel_l2((const float *)[bdn contents], dnc, bnz) < 1e-4 &&
                      rel_l2((const float *)[bfb contents], fbc, bnz) < 1e-4 &&
                      rel_l2((const float *)[bcs contents], csc,
                             (size_t)B * 4u) < 1e-5,
                  "sub m=%d field parity", m);
            CHECK(fabs(ig.total_value - icpu.total_value) /
                              (fabs(icpu.total_value) + 1e-9) <
                          1e-5 &&
                      fabs(ig.aux_value - icpu.aux_value) /
                              (fabs(icpu.aux_value) + 1e-9) <
                          1e-4,
                  "sub m=%d info (%.4e/%.4e vs %.4e/%.4e)", m, ig.total_value,
                  ig.aux_value, icpu.total_value, icpu.aux_value);
            CHECK(bm_gpu_nuclear_subchannel_f32(
                      c, mk_nb(bq, 0), mk_nb(bc, 0), mk_nb(bh, 0),
                      mk_nb(bp, 0), mk_nb(bv, 0), mk_nb(bt, 0), mk_null_nb(),
                      mk_null_nb(), mk_null_nb(), &par, &ig_no) == BM_OK,
                  "sub no-opt m=%d", m);
            CHECK(fabs(ig.total_value - ig_no.total_value) /
                              (fabs(ig.total_value) + 1e-9) <
                          1e-5 &&
                      fabs(ig.aux_value - ig_no.aux_value) /
                              (fabs(ig.aux_value) + 1e-9) <
                          1e-4,
                  "sub info parity NULL csum");
        }
        free(qlin); free(chan); free(hc); free(pc); free(vc); free(tc);
        free(dnc); free(fbc); free(csc);
    }

    // --- Pillar 6: adjoint (10x8x8, G=2, P=8, all 4 d_* + chi_d + inv_v) ---
    {
        uint32_t nx = 10u, ny = 8u, nz = 8u, G = 2u, P = 8u;
        size_t nc = (size_t)nx * ny * nz, gnc = (size_t)G * nc;
        float *d = (float *)malloc(gnc * 4u);
        float *sr = (float *)malloc(gnc * 4u);
        float *nsf = (float *)malloc(gnc * 4u);
        float *ss = (float *)malloc((size_t)G * G * nc * 4u);
        float chi[2], chid[2] = {1.0f, 0.0f}, inv_v[2] = {1e-7f, 4.5e-6f};
        fill_hetero_diff_xs(nx, ny, nz, G, d, sr, nsf, ss, chi);

        bm_nuclear_diff3d_params dp = make_diff3d_p(nx, ny, nz, G);
        dp.max_outer = 100u;
        float *pfwd = (float *)malloc(gnc * 4u);
        float kfwd = 0.0f;
        CHECK(bm_cpu_nuclear_diff3d_f32(d, sr, nsf, ss, chi, NULL, pfwd, NULL,
                                        &kfwd, NULL, &dp, NULL) == BM_OK,
              "adj fwd");

        float *dsr = (float *)calloc((size_t)P * gnc, 4u);
        float *dnsf = (float *)calloc((size_t)P * gnc, 4u);
        float *ddiff = (float *)calloc((size_t)P * gnc, 4u);
        float *dscat = (float *)calloc((size_t)P * G * G * nc, 4u);
        for (uint32_t pid = 0u; pid < P; pid++) {
            for (size_t id = 0u; id < nc; id++) {
                dsr[pid * gnc + nc + id] = 1e-4f * (float)((pid % 3u) + 1u);
                dnsf[pid * gnc + nc + id] = 5e-5f * (float)((pid % 2u) + 1u);
                ddiff[pid * gnc + id] = 1e-3f * (float)((pid % 4u) + 1u);
                dscat[pid * G * G * nc + nc + id] = 5e-5f * (float)(pid + 1u);
            }
        }
        bm_nuclear_adjoint_params ap = make_adj_p(nx, ny, nz, G, P);
        ap.max_outer = 100u;
        ap.keff_fwd = kfwd;
        float *padjc = (float *)malloc(gnc * 4u);
        float *drhoc = (float *)malloc((size_t)P * 4u);
        float kinc[4];
        bm_nuclear_info icpu;
        CHECK(bm_cpu_nuclear_adjoint_f32(d, sr, nsf, ss, chi, chid, inv_v, pfwd,
                                         dsr, dnsf, ddiff, dscat, padjc, drhoc,
                                         kinc, &ap, &icpu) == BM_OK,
              "adj cpu");

        id<MTLBuffer> bd = make_shared_from(dev, d, gnc * 4u);
        id<MTLBuffer> bsr = make_shared_from(dev, sr, gnc * 4u);
        id<MTLBuffer> bnsf = make_shared_from(dev, nsf, gnc * 4u);
        id<MTLBuffer> bss =
            make_shared_from(dev, ss, (size_t)G * G * nc * 4u);
        id<MTLBuffer> bchi = make_shared_from(dev, chi, 8u);
        id<MTLBuffer> bchid = make_shared_from(dev, chid, 8u);
        id<MTLBuffer> binvv = make_shared_from(dev, inv_v, 8u);
        id<MTLBuffer> bpfwd = make_shared_from(dev, pfwd, gnc * 4u);
        id<MTLBuffer> bdsr = make_shared_from(dev, dsr, (size_t)P * gnc * 4u);
        id<MTLBuffer> bdnsf = make_shared_from(dev, dnsf, (size_t)P * gnc * 4u);
        id<MTLBuffer> bdd = make_shared_from(dev, ddiff, (size_t)P * gnc * 4u);
        id<MTLBuffer> bds =
            make_shared_from(dev, dscat, (size_t)P * G * G * nc * 4u);
        id<MTLBuffer> bpadj = make_shared_buf(dev, gnc * 4u);
        id<MTLBuffer> bdrho = make_shared_buf(dev, (size_t)P * 4u);
        id<MTLBuffer> bkin = make_shared_buf(dev, 16u);

        bm_nuclear_mode modes[4] = {BM_NUCLEAR_CPU, BM_NUCLEAR_GPU,
                                    BM_NUCLEAR_HETERO, BM_NUCLEAR_AUTO};
        for (int m = 0; m < 4; m++) {
            bm_gpu_nuclear *c = ctxs[modes[m]];
            bm_nuclear_info ig;
            CHECK(bm_gpu_nuclear_adjoint_f32(
                      c, mk_nb(bd, 0), mk_nb(bsr, 0), mk_nb(bnsf, 0),
                      mk_nb(bss, 0), mk_nb(bchi, 0), mk_nb(bchid, 0),
                      mk_nb(binvv, 0), mk_nb(bpfwd, 0), mk_nb(bdsr, 0),
                      mk_nb(bdnsf, 0), mk_nb(bdd, 0), mk_nb(bds, 0),
                      mk_nb(bpadj, 0), mk_nb(bdrho, 0), mk_nb(bkin, 0), &ap,
                      &ig) == BM_OK,
                  "adj m=%d", m);
            const float *kg = (const float *)[bkin contents];
            CHECK(fabs((double)kg[0] - (double)kinc[0]) < 1e-5 &&
                      fabs((double)kg[1] - (double)kinc[1]) < 1e-5 &&
                      fabs((double)kg[2] - (double)kinc[2]) /
                              fabs((double)kinc[2]) <
                          1e-4,
                  "adj m=%d kin (%.6f/%.6f/%.3e vs %.6f/%.6f/%.3e)", m, kg[0],
                  kg[1], kg[2], kinc[0], kinc[1], kinc[2]);
            CHECK(rel_l2((const float *)[bpadj contents], padjc, gnc) < 5e-4,
                  "adj m=%d phi rel=%.2e", m,
                  rel_l2((const float *)[bpadj contents], padjc, gnc));
            CHECK(rel_l2((const float *)[bdrho contents], drhoc, P) < 5e-4,
                  "adj m=%d drho rel=%.2e", m,
                  rel_l2((const float *)[bdrho contents], drhoc, P));
            CHECK(fabs(ig.total_value - icpu.total_value) < 1e-5 &&
                      fabs(ig.aux_value - icpu.aux_value) < 1e-5,
                  "adj m=%d info", m);
        }
        free(d); free(sr); free(nsf); free(ss); free(pfwd);
        free(dsr); free(dnsf); free(ddiff); free(dscat); free(padjc);
        free(drhoc);
    }
}

// ---------------------------------------------------------------------------
// 11. Private Buffers (4 Modes), NONFINITE > RANGE on Private, & Error Guards
// ---------------------------------------------------------------------------

static void test_gpu_private_and_errors(id<MTLDevice> dev,
                                        id<MTLCommandQueue> q,
                                        bm_gpu_nuclear *ctxs[4])
{
    bm_gpu_nuclear *c_cpu = ctxs[BM_NUCLEAR_CPU];
    bm_gpu_nuclear *c_gpu = ctxs[BM_NUCLEAR_GPU];
    bm_gpu_nuclear *c_het = ctxs[BM_NUCLEAR_HETERO];
    bm_gpu_nuclear *c_auto = ctxs[BM_NUCLEAR_AUTO];

    // --- A. Pillar 1 diff3d private + NONFINITE > RANGE + undersized opt under CPU ---
    {
        uint32_t nx = 6u, ny = 6u, nz = 6u, G = 2u;
        size_t nc = 216u, gnc = 432u;
        bm_nuclear_diff3d_params par = make_diff3d_p(nx, ny, nz, G);
        float *d = (float *)malloc(gnc * 4u);
        float *sr = (float *)malloc(gnc * 4u);
        float *nsf = (float *)malloc(gnc * 4u);
        float *ss = (float *)malloc(4u * nc * 4u);
        float chi[2];
        fill_hetero_diff_xs(nx, ny, nz, G, d, sr, nsf, ss, chi);
        float *phic = (float *)malloc(gnc * 4u);
        float kc = 0.0f;
        bm_nuclear_info icpu;
        CHECK(bm_cpu_nuclear_diff3d_f32(d, sr, nsf, ss, chi, NULL, phic, NULL,
                                        &kc, NULL, &par, &icpu) == BM_OK,
              "priv diff cpu");

        id<MTLBuffer> pd = make_private_from(dev, q, d, gnc * 4u);
        id<MTLBuffer> psr = make_private_from(dev, q, sr, gnc * 4u);
        id<MTLBuffer> pnsf = make_private_from(dev, q, nsf, gnc * 4u);
        id<MTLBuffer> pss = make_private_from(dev, q, ss, 4u * nc * 4u);
        id<MTLBuffer> pchi = make_private_from(dev, q, chi, 8u);
        id<MTLBuffer> pphi = make_private_from(dev, q, NULL, gnc * 4u);
        id<MTLBuffer> pk = make_private_from(dev, q, NULL, 4u);

        CHECK(bm_gpu_nuclear_diff3d_f32(
                  c_cpu, mk_nb(pd, 0), mk_nb(psr, 0), mk_nb(pnsf, 0),
                  mk_nb(pss, 0), mk_nb(pchi, 0), mk_null_nb(), mk_nb(pphi, 0),
                  mk_null_nb(), mk_nb(pk, 0), mk_null_nb(), &par,
                  NULL) == BM_ERR_ARG,
              "priv diff CPU->ARG");
        CHECK(bm_gpu_nuclear_diff3d_f32(
                  c_het, mk_nb(pd, 0), mk_nb(psr, 0), mk_nb(pnsf, 0),
                  mk_nb(pss, 0), mk_nb(pchi, 0), mk_null_nb(), mk_nb(pphi, 0),
                  mk_null_nb(), mk_nb(pk, 0), mk_null_nb(), &par,
                  NULL) == BM_ERR_ARG,
              "priv diff HETERO->ARG");
        bm_gpu_nuclear *okc[2] = {c_gpu, c_auto};
        for (int m = 0; m < 2; m++) {
            bm_nuclear_info ig;
            CHECK(bm_gpu_nuclear_diff3d_f32(
                      okc[m], mk_nb(pd, 0), mk_nb(psr, 0), mk_nb(pnsf, 0),
                      mk_nb(pss, 0), mk_nb(pchi, 0), mk_null_nb(),
                      mk_nb(pphi, 0), mk_null_nb(), mk_nb(pk, 0), mk_null_nb(),
                      &par, &ig) == BM_OK,
                  "priv diff ok %d", m);
            float kg = 0.0f;
            read_private_buf(dev, q, pk, &kg, 4u);
            CHECK(fabs((double)kg - (double)kc) < 1e-5 &&
                      fabs(ig.total_value - icpu.total_value) < 1e-5,
                  "priv diff val %d", m);
        }
        d[10] = -1.0f;
        id<MTLBuffer> pd_rng = make_private_from(dev, q, d, gnc * 4u);
        bm_nuclear_info ie;
        CHECK(bm_gpu_nuclear_diff3d_f32(
                  c_gpu, mk_nb(pd_rng, 0), mk_nb(psr, 0), mk_nb(pnsf, 0),
                  mk_nb(pss, 0), mk_nb(pchi, 0), mk_null_nb(), mk_nb(pphi, 0),
                  mk_null_nb(), mk_nb(pk, 0), mk_null_nb(), &par,
                  NULL) == BM_ERR_RANGE,
              "priv diff RNG null");
        CHECK(bm_gpu_nuclear_diff3d_f32(
                  c_gpu, mk_nb(pd_rng, 0), mk_nb(psr, 0), mk_nb(pnsf, 0),
                  mk_nb(pss, 0), mk_nb(pchi, 0), mk_null_nb(), mk_nb(pphi, 0),
                  mk_null_nb(), mk_nb(pk, 0), mk_null_nb(), &par,
                  &ie) == BM_ERR_RANGE,
              "priv diff RNG info");
        sr[5] = NAN;
        id<MTLBuffer> psr_nan = make_private_from(dev, q, sr, gnc * 4u);
        CHECK(bm_gpu_nuclear_diff3d_f32(
                  c_gpu, mk_nb(pd_rng, 0), mk_nb(psr_nan, 0), mk_nb(pnsf, 0),
                  mk_nb(pss, 0), mk_nb(pchi, 0), mk_null_nb(), mk_nb(pphi, 0),
                  mk_null_nb(), mk_nb(pk, 0), mk_null_nb(), &par,
                  NULL) == BM_ERR_NONFINITE,
              "priv diff NAN>RNG null");
        CHECK(bm_gpu_nuclear_diff3d_f32(
                  c_gpu, mk_nb(pd_rng, 0), mk_nb(psr_nan, 0), mk_nb(pnsf, 0),
                  mk_nb(pss, 0), mk_nb(pchi, 0), mk_null_nb(), mk_nb(pphi, 0),
                  mk_null_nb(), mk_nb(pk, 0), mk_null_nb(), &par,
                  &ie) == BM_ERR_NONFINITE,
              "priv diff NAN>RNG info");

        d[10] = 1.5f;
        sr[5] = 0.025f;
        id<MTLBuffer> sd = make_shared_from(dev, d, gnc * 4u);
        id<MTLBuffer> ssr = make_shared_from(dev, sr, gnc * 4u);
        id<MTLBuffer> snsf = make_shared_from(dev, nsf, gnc * 4u);
        id<MTLBuffer> sss = make_shared_from(dev, ss, 4u * nc * 4u);
        id<MTLBuffer> schi = make_shared_from(dev, chi, 8u);
        id<MTLBuffer> sphi = make_shared_buf(dev, gnc * 4u);
        id<MTLBuffer> sk = make_shared_buf(dev, 4u);
        id<MTLBuffer> tiny = make_shared_buf(dev, 16u);
        CHECK(bm_gpu_nuclear_diff3d_f32(
                  c_cpu, mk_nb(sd, 0), mk_nb(ssr, 0), mk_nb(snsf, 0),
                  mk_nb(sss, 0), mk_nb(schi, 0), mk_null_nb(), mk_nb(sphi, 0),
                  mk_nb(tiny, 0), mk_nb(sk, 0), mk_null_nb(), &par,
                  NULL) == BM_ERR_ARG,
              "diff tiny opt CPU");
        CHECK(bm_gpu_nuclear_diff3d_f32(
                  c_cpu, mk_nb(sd, 2u), mk_nb(ssr, 0), mk_nb(snsf, 0),
                  mk_nb(sss, 0), mk_nb(schi, 0), mk_null_nb(), mk_nb(sphi, 0),
                  mk_null_nb(), mk_nb(sk, 0), mk_null_nb(), &par,
                  NULL) == BM_ERR_ARG,
              "diff unaligned off=2");
        CHECK(bm_gpu_nuclear_diff3d_f32(
                  c_cpu, mk_nb(sd, SIZE_MAX - 16u), mk_nb(ssr, 0),
                  mk_nb(snsf, 0), mk_nb(sss, 0), mk_nb(schi, 0), mk_null_nb(),
                  mk_nb(sphi, 0), mk_null_nb(), mk_nb(sk, 0), mk_null_nb(),
                  &par, NULL) == BM_ERR_ARG,
              "diff wrap off");
        CHECK(bm_gpu_nuclear_diff3d_f32(
                  c_gpu, mk_nb(sd, 0), mk_nb(ssr, 0), mk_nb(snsf, 0),
                  mk_nb(sss, 0), mk_nb(schi, 0), mk_null_nb(), mk_nb(sd, 0),
                  mk_null_nb(), mk_nb(sk, 0), mk_null_nb(), &par,
                  NULL) == BM_ERR_ARG,
              "diff overlap");
        CHECK(bm_gpu_nuclear_diff3d_f32(
                  NULL, mk_nb(sd, 0), mk_nb(ssr, 0), mk_nb(snsf, 0),
                  mk_nb(sss, 0), mk_nb(schi, 0), mk_null_nb(), mk_nb(sphi, 0),
                  mk_null_nb(), mk_nb(sk, 0), mk_null_nb(), &par,
                  NULL) == BM_ERR_ARG,
              "diff null ctx");
        free(d); free(sr); free(nsf); free(ss); free(phic);
    }

    // --- B. Pillar 2 deplete private + NONFINITE > RANGE + tiny opt CPU ---
    {
        uint32_t B = 16u, M = 16u;
        bm_nuclear_deplete_params par = make_deplete_p(B, M, 3600.0f);
        float *n0 = (float *)malloc((size_t)B * M * 4u);
        float *amat = (float *)malloc((size_t)B * M * M * 4u);
        fill_bateman_batch(B, M, par.mode, n0, amat, NULL, NULL);
        float *ncpu = (float *)malloc((size_t)B * M * 4u);
        bm_nuclear_info icpu;
        CHECK(bm_cpu_nuclear_deplete_f32(n0, amat, NULL, NULL, ncpu, NULL, &par,
                                         &icpu) == BM_OK,
              "priv dep cpu");
        id<MTLBuffer> pn0 = make_private_from(dev, q, n0, (size_t)B * M * 4u);
        id<MTLBuffer> pa =
            make_private_from(dev, q, amat, (size_t)B * M * M * 4u);
        id<MTLBuffer> po = make_private_from(dev, q, NULL, (size_t)B * M * 4u);
        CHECK(bm_gpu_nuclear_deplete_f32(
                  c_cpu, mk_nb(pn0, 0), mk_nb(pa, 0), mk_null_nb(),
                  mk_null_nb(), mk_nb(po, 0), mk_null_nb(), &par,
                  NULL) == BM_ERR_ARG,
              "priv dep CPU");
        CHECK(bm_gpu_nuclear_deplete_f32(
                  c_het, mk_nb(pn0, 0), mk_nb(pa, 0), mk_null_nb(),
                  mk_null_nb(), mk_nb(po, 0), mk_null_nb(), &par,
                  NULL) == BM_ERR_ARG,
              "priv dep HETERO");
        bm_nuclear_info ig;
        CHECK(bm_gpu_nuclear_deplete_f32(
                  c_auto, mk_nb(pn0, 0), mk_nb(pa, 0), mk_null_nb(),
                  mk_null_nb(), mk_nb(po, 0), mk_null_nb(), &par, &ig) == BM_OK,
              "priv dep AUTO");
        float *ngpu = (float *)malloc((size_t)B * M * 4u);
        read_private_buf(dev, q, po, ngpu, (size_t)B * M * 4u);
        CHECK(rel_l2(ngpu, ncpu, (size_t)B * M) < 1e-5 &&
                  fabs(ig.total_value - icpu.total_value) < 1e-4,
              "priv dep parity");
        n0[3] = -0.1f;
        id<MTLBuffer> pn0_r = make_private_from(dev, q, n0, (size_t)B * M * 4u);
        CHECK(bm_gpu_nuclear_deplete_f32(
                  c_gpu, mk_nb(pn0_r, 0), mk_nb(pa, 0), mk_null_nb(),
                  mk_null_nb(), mk_nb(po, 0), mk_null_nb(), &par,
                  NULL) == BM_ERR_RANGE,
              "priv dep RNG");
        amat[7] = INFINITY;
        id<MTLBuffer> pa_n =
            make_private_from(dev, q, amat, (size_t)B * M * M * 4u);
        CHECK(bm_gpu_nuclear_deplete_f32(
                  c_gpu, mk_nb(pn0_r, 0), mk_nb(pa_n, 0), mk_null_nb(),
                  mk_null_nb(), mk_nb(po, 0), mk_null_nb(), &par,
                  NULL) == BM_ERR_NONFINITE,
              "priv dep NAN>RNG");
        n0[3] = 1.0f;
        amat[7] = 0.0f;
        id<MTLBuffer> sn0 = make_shared_from(dev, n0, (size_t)B * M * 4u);
        id<MTLBuffer> sa = make_shared_from(dev, amat, (size_t)B * M * M * 4u);
        id<MTLBuffer> so = make_shared_buf(dev, (size_t)B * M * 4u);
        id<MTLBuffer> tiny = make_shared_buf(dev, 8u);
        CHECK(bm_gpu_nuclear_deplete_f32(
                  c_cpu, mk_nb(sn0, 0), mk_nb(sa, 0), mk_null_nb(),
                  mk_null_nb(), mk_nb(so, 0), mk_nb(tiny, 0), &par,
                  NULL) == BM_ERR_ARG,
              "dep tiny opt CPU");
        free(n0); free(amat); free(ncpu); free(ngpu);
    }

    // --- C. Pillar 3 kinetics private + NONFINITE > RANGE ---
    {
        uint32_t B = 16u, nt = 16u;
        bm_nuclear_kinetics_params par = make_kinetics_p(B, nt, 0.01f);
        par.flags = BM_NUCLEAR_KIN_FLAG_INIT_EQUIL;
        const float beta[6] = {0.000215f, 0.001424f, 0.001274f,
                               0.002568f, 0.000748f, 0.000273f};
        const float lam[6] = {0.0124f, 0.0305f, 0.111f, 0.301f, 1.14f, 3.01f};
        float *y0 = (float *)calloc((size_t)B * 8u, 4u);
        float *rp = (float *)calloc((size_t)B * 4u, 4u);
        for (uint32_t b = 0u; b < B; b++) {
            y0[b * 8u] = 1.0f;
            y0[b * 8u + 7u] = 600.0f;
            rp[b * 4u] = 0.001f;
        }
        float *yc = (float *)malloc((size_t)B * 8u * 4u);
        bm_nuclear_info icpu;
        CHECK(bm_cpu_nuclear_kinetics_f32(y0, beta, lam, rp, NULL, yc, NULL,
                                          NULL, NULL, &par, &icpu) == BM_OK,
              "priv kin cpu");

        id<MTLBuffer> py0 = make_private_from(dev, q, y0, (size_t)B * 32u);
        id<MTLBuffer> pb = make_private_from(dev, q, beta, 24u);
        id<MTLBuffer> pl = make_private_from(dev, q, lam, 24u);
        id<MTLBuffer> prp = make_private_from(dev, q, rp, (size_t)B * 16u);
        id<MTLBuffer> pyo = make_private_from(dev, q, NULL, (size_t)B * 32u);
        CHECK(bm_gpu_nuclear_kinetics_f32(
                  c_cpu, mk_nb(py0, 0), mk_nb(pb, 0), mk_nb(pl, 0),
                  mk_nb(prp, 0), mk_null_nb(), mk_nb(pyo, 0), mk_null_nb(),
                  mk_null_nb(), mk_null_nb(), &par, NULL) == BM_ERR_ARG,
              "priv kin CPU");
        CHECK(bm_gpu_nuclear_kinetics_f32(
                  c_het, mk_nb(py0, 0), mk_nb(pb, 0), mk_nb(pl, 0),
                  mk_nb(prp, 0), mk_null_nb(), mk_nb(pyo, 0), mk_null_nb(),
                  mk_null_nb(), mk_null_nb(), &par, NULL) == BM_ERR_ARG,
              "priv kin HETERO");
        bm_nuclear_info ig;
        CHECK(bm_gpu_nuclear_kinetics_f32(
                  c_auto, mk_nb(py0, 0), mk_nb(pb, 0), mk_nb(pl, 0),
                  mk_nb(prp, 0), mk_null_nb(), mk_nb(pyo, 0), mk_null_nb(),
                  mk_null_nb(), mk_null_nb(), &par, &ig) == BM_OK,
              "priv kin AUTO");
        float *yg = (float *)malloc((size_t)B * 8u * 4u);
        read_private_buf(dev, q, pyo, yg, (size_t)B * 32u);
        CHECK(rel_l2(yg, yc, (size_t)B * 8u) < 1e-5 &&
                  fabs(ig.total_value - icpu.total_value) /
                          (fabs(icpu.total_value) + 1e-9) <
                      1e-5,
              "priv kin parity");
        y0[7] = -5.0f;
        id<MTLBuffer> py0_r = make_private_from(dev, q, y0, (size_t)B * 32u);
        CHECK(bm_gpu_nuclear_kinetics_f32(
                  c_gpu, mk_nb(py0_r, 0), mk_nb(pb, 0), mk_nb(pl, 0),
                  mk_nb(prp, 0), mk_null_nb(), mk_nb(pyo, 0), mk_null_nb(),
                  mk_null_nb(), mk_null_nb(), &par, NULL) == BM_ERR_RANGE,
              "priv kin RNG");
        rp[2] = NAN;
        id<MTLBuffer> prp_n = make_private_from(dev, q, rp, (size_t)B * 16u);
        CHECK(bm_gpu_nuclear_kinetics_f32(
                  c_gpu, mk_nb(py0_r, 0), mk_nb(pb, 0), mk_nb(pl, 0),
                  mk_nb(prp_n, 0), mk_null_nb(), mk_nb(pyo, 0), mk_null_nb(),
                  mk_null_nb(), mk_null_nb(), &par, NULL) == BM_ERR_NONFINITE,
              "priv kin NAN>RNG");
        free(y0); free(rp); free(yc); free(yg);
    }

    // --- D. Pillar 4 nem3d private + NONFINITE > RANGE ---
    {
        uint32_t N = 6u;
        size_t nn = 216u;
        bm_nuclear_nem3d_params par = make_nem3d_p(N, N, N, 20.0f);
        float *d = (float *)malloc(2u * nn * 4u);
        float *sr = (float *)malloc(2u * nn * 4u);
        float *nsf = (float *)malloc(2u * nn * 4u);
        float *s12 = (float *)malloc(nn * 4u);
        for (size_t i = 0u; i < nn; i++) {
            d[i] = 1.5f; d[nn + i] = 0.4f;
            sr[i] = 0.026f; sr[nn + i] = 0.08f;
            nsf[i] = 0.0085f; nsf[nn + i] = 0.135f;
            s12[i] = 0.017f;
        }
        id<MTLBuffer> pd = make_private_from(dev, q, d, 2u * nn * 4u);
        id<MTLBuffer> psr = make_private_from(dev, q, sr, 2u * nn * 4u);
        id<MTLBuffer> pnsf = make_private_from(dev, q, nsf, 2u * nn * 4u);
        id<MTLBuffer> ps12 = make_private_from(dev, q, s12, nn * 4u);
        id<MTLBuffer> pphi = make_private_from(dev, q, NULL, 2u * nn * 4u);
        id<MTLBuffer> pkfq = make_private_from(dev, q, NULL, 16u);
        CHECK(bm_gpu_nuclear_nem3d_f32(
                  c_cpu, mk_nb(pd, 0), mk_nb(psr, 0), mk_nb(pnsf, 0),
                  mk_nb(ps12, 0), mk_null_nb(), mk_null_nb(), mk_nb(pphi, 0),
                  mk_null_nb(), mk_null_nb(), mk_null_nb(), mk_null_nb(),
                  mk_nb(pkfq, 0), &par, NULL) == BM_ERR_ARG,
              "priv nem CPU");
        CHECK(bm_gpu_nuclear_nem3d_f32(
                  c_het, mk_nb(pd, 0), mk_nb(psr, 0), mk_nb(pnsf, 0),
                  mk_nb(ps12, 0), mk_null_nb(), mk_null_nb(), mk_nb(pphi, 0),
                  mk_null_nb(), mk_null_nb(), mk_null_nb(), mk_null_nb(),
                  mk_nb(pkfq, 0), &par, NULL) == BM_ERR_ARG,
              "priv nem HETERO");
        bm_nuclear_info ig;
        CHECK(bm_gpu_nuclear_nem3d_f32(
                  c_auto, mk_nb(pd, 0), mk_nb(psr, 0), mk_nb(pnsf, 0),
                  mk_nb(ps12, 0), mk_null_nb(), mk_null_nb(), mk_nb(pphi, 0),
                  mk_null_nb(), mk_null_nb(), mk_null_nb(), mk_null_nb(),
                  mk_nb(pkfq, 0), &par, &ig) == BM_OK,
              "priv nem AUTO");
        d[2] = 0.0f;
        id<MTLBuffer> pd_r = make_private_from(dev, q, d, 2u * nn * 4u);
        CHECK(bm_gpu_nuclear_nem3d_f32(
                  c_gpu, mk_nb(pd_r, 0), mk_nb(psr, 0), mk_nb(pnsf, 0),
                  mk_nb(ps12, 0), mk_null_nb(), mk_null_nb(), mk_nb(pphi, 0),
                  mk_null_nb(), mk_null_nb(), mk_null_nb(), mk_null_nb(),
                  mk_nb(pkfq, 0), &par, NULL) == BM_ERR_RANGE,
              "priv nem RNG");
        s12[5] = NAN;
        id<MTLBuffer> ps12_n = make_private_from(dev, q, s12, nn * 4u);
        CHECK(bm_gpu_nuclear_nem3d_f32(
                  c_gpu, mk_nb(pd_r, 0), mk_nb(psr, 0), mk_nb(pnsf, 0),
                  mk_nb(ps12_n, 0), mk_null_nb(), mk_null_nb(), mk_nb(pphi, 0),
                  mk_null_nb(), mk_null_nb(), mk_null_nb(), mk_null_nb(),
                  mk_nb(pkfq, 0), &par, NULL) == BM_ERR_NONFINITE,
              "priv nem NAN>RNG");
        free(d); free(sr); free(nsf); free(s12);
    }

    // --- E. Pillar 5 subchannel private + NONFINITE > RANGE ---
    {
        uint32_t B = 16u, nz = 16u;
        size_t bnz = 256u;
        bm_nuclear_subchannel_params par = make_sub_p(B, nz);
        float *ql = (float *)malloc(bnz * 4u);
        float *ch = (float *)malloc((size_t)B * 16u);
        for (size_t i = 0u; i < bnz; i++) ql[i] = 22000.0f;
        for (uint32_t b = 0u; b < B; b++) {
            ch[b * 4u + 0u] = 0.35f; ch[b * 4u + 1u] = 1.30e6f;
            ch[b * 4u + 2u] = 15.5e6f; ch[b * 4u + 3u] = 1.0f;
        }
        id<MTLBuffer> pq = make_private_from(dev, q, ql, bnz * 4u);
        id<MTLBuffer> pc = make_private_from(dev, q, ch, (size_t)B * 16u);
        id<MTLBuffer> ph = make_private_from(dev, q, NULL, bnz * 4u);
        id<MTLBuffer> pp = make_private_from(dev, q, NULL, bnz * 4u);
        id<MTLBuffer> pv = make_private_from(dev, q, NULL, bnz * 4u);
        id<MTLBuffer> pt = make_private_from(dev, q, NULL, bnz * 20u);
        CHECK(bm_gpu_nuclear_subchannel_f32(
                  c_cpu, mk_nb(pq, 0), mk_nb(pc, 0), mk_nb(ph, 0), mk_nb(pp, 0),
                  mk_nb(pv, 0), mk_nb(pt, 0), mk_null_nb(), mk_null_nb(),
                  mk_null_nb(), &par, NULL) == BM_ERR_ARG,
              "priv sub CPU");
        CHECK(bm_gpu_nuclear_subchannel_f32(
                  c_het, mk_nb(pq, 0), mk_nb(pc, 0), mk_nb(ph, 0), mk_nb(pp, 0),
                  mk_nb(pv, 0), mk_nb(pt, 0), mk_null_nb(), mk_null_nb(),
                  mk_null_nb(), &par, NULL) == BM_ERR_ARG,
              "priv sub HETERO");
        bm_nuclear_info ig;
        CHECK(bm_gpu_nuclear_subchannel_f32(
                  c_auto, mk_nb(pq, 0), mk_nb(pc, 0), mk_nb(ph, 0),
                  mk_nb(pp, 0), mk_nb(pv, 0), mk_nb(pt, 0), mk_null_nb(),
                  mk_null_nb(), mk_null_nb(), &par, &ig) == BM_OK,
              "priv sub AUTO");
        ch[0] = 0.0f;
        id<MTLBuffer> pc_r = make_private_from(dev, q, ch, (size_t)B * 16u);
        CHECK(bm_gpu_nuclear_subchannel_f32(
                  c_gpu, mk_nb(pq, 0), mk_nb(pc_r, 0), mk_nb(ph, 0),
                  mk_nb(pp, 0), mk_nb(pv, 0), mk_nb(pt, 0), mk_null_nb(),
                  mk_null_nb(), mk_null_nb(), &par, NULL) == BM_ERR_RANGE,
              "priv sub RNG");
        ql[9] = NAN;
        id<MTLBuffer> pq_n = make_private_from(dev, q, ql, bnz * 4u);
        CHECK(bm_gpu_nuclear_subchannel_f32(
                  c_gpu, mk_nb(pq_n, 0), mk_nb(pc_r, 0), mk_nb(ph, 0),
                  mk_nb(pp, 0), mk_nb(pv, 0), mk_nb(pt, 0), mk_null_nb(),
                  mk_null_nb(), mk_null_nb(), &par, NULL) == BM_ERR_NONFINITE,
              "priv sub NAN>RNG");
        free(ql); free(ch);
    }

    // --- F. Pillar 6 adjoint private + NONFINITE > RANGE ---
    {
        uint32_t nx = 6u, ny = 6u, nz = 6u, G = 2u, P = 2u;
        size_t nc = 216u, gnc = 432u;
        float *d = (float *)malloc(gnc * 4u), *sr = (float *)malloc(gnc * 4u);
        float *nsf = (float *)malloc(gnc * 4u), *ss = (float *)malloc(4u * nc * 4u);
        float chi[2];
        fill_hetero_diff_xs(nx, ny, nz, G, d, sr, nsf, ss, chi);
        float *pfwd = (float *)malloc(gnc * 4u);
        for (size_t i = 0u; i < gnc; i++) pfwd[i] = 1.0f;
        float *dsr = (float *)calloc((size_t)P * gnc, 4u);
        dsr[nc] = 1e-4f;
        bm_nuclear_adjoint_params ap = make_adj_p(nx, ny, nz, G, P);
        ap.keff_fwd = 1.0f;
        id<MTLBuffer> pd = make_private_from(dev, q, d, gnc * 4u);
        id<MTLBuffer> psr = make_private_from(dev, q, sr, gnc * 4u);
        id<MTLBuffer> pnsf = make_private_from(dev, q, nsf, gnc * 4u);
        id<MTLBuffer> pss = make_private_from(dev, q, ss, 4u * nc * 4u);
        id<MTLBuffer> pchi = make_private_from(dev, q, chi, 8u);
        id<MTLBuffer> ppf = make_private_from(dev, q, pfwd, gnc * 4u);
        id<MTLBuffer> pdsr = make_private_from(dev, q, dsr, (size_t)P * gnc * 4u);
        id<MTLBuffer> ppa = make_private_from(dev, q, NULL, gnc * 4u);
        id<MTLBuffer> pdr = make_private_from(dev, q, NULL, (size_t)P * 4u);
        id<MTLBuffer> pkin = make_private_from(dev, q, NULL, 16u);
        CHECK(bm_gpu_nuclear_adjoint_f32(
                  c_cpu, mk_nb(pd, 0), mk_nb(psr, 0), mk_nb(pnsf, 0),
                  mk_nb(pss, 0), mk_nb(pchi, 0), mk_null_nb(), mk_null_nb(),
                  mk_nb(ppf, 0), mk_nb(pdsr, 0), mk_null_nb(), mk_null_nb(),
                  mk_null_nb(), mk_nb(ppa, 0), mk_nb(pdr, 0), mk_nb(pkin, 0),
                  &ap, NULL) == BM_ERR_ARG,
              "priv adj CPU");
        CHECK(bm_gpu_nuclear_adjoint_f32(
                  c_het, mk_nb(pd, 0), mk_nb(psr, 0), mk_nb(pnsf, 0),
                  mk_nb(pss, 0), mk_nb(pchi, 0), mk_null_nb(), mk_null_nb(),
                  mk_nb(ppf, 0), mk_nb(pdsr, 0), mk_null_nb(), mk_null_nb(),
                  mk_null_nb(), mk_nb(ppa, 0), mk_nb(pdr, 0), mk_nb(pkin, 0),
                  &ap, NULL) == BM_ERR_ARG,
              "priv adj HETERO");
        bm_nuclear_info ig;
        CHECK(bm_gpu_nuclear_adjoint_f32(
                  c_auto, mk_nb(pd, 0), mk_nb(psr, 0), mk_nb(pnsf, 0),
                  mk_nb(pss, 0), mk_nb(pchi, 0), mk_null_nb(), mk_null_nb(),
                  mk_nb(ppf, 0), mk_nb(pdsr, 0), mk_null_nb(), mk_null_nb(),
                  mk_null_nb(), mk_nb(ppa, 0), mk_nb(pdr, 0), mk_nb(pkin, 0),
                  &ap, &ig) == BM_OK,
              "priv adj AUTO");
        d[4] = -1.0f;
        id<MTLBuffer> pd_r = make_private_from(dev, q, d, gnc * 4u);
        CHECK(bm_gpu_nuclear_adjoint_f32(
                  c_gpu, mk_nb(pd_r, 0), mk_nb(psr, 0), mk_nb(pnsf, 0),
                  mk_nb(pss, 0), mk_nb(pchi, 0), mk_null_nb(), mk_null_nb(),
                  mk_nb(ppf, 0), mk_nb(pdsr, 0), mk_null_nb(), mk_null_nb(),
                  mk_null_nb(), mk_nb(ppa, 0), mk_nb(pdr, 0), mk_nb(pkin, 0),
                  &ap, NULL) == BM_ERR_RANGE,
              "priv adj RNG");
        dsr[2] = NAN;
        id<MTLBuffer> pdsr_n =
            make_private_from(dev, q, dsr, (size_t)P * gnc * 4u);
        CHECK(bm_gpu_nuclear_adjoint_f32(
                  c_gpu, mk_nb(pd_r, 0), mk_nb(psr, 0), mk_nb(pnsf, 0),
                  mk_nb(pss, 0), mk_nb(pchi, 0), mk_null_nb(), mk_null_nb(),
                  mk_nb(ppf, 0), mk_nb(pdsr_n, 0), mk_null_nb(), mk_null_nb(),
                  mk_null_nb(), mk_nb(ppa, 0), mk_nb(pdr, 0), mk_nb(pkin, 0),
                  &ap, NULL) == BM_ERR_NONFINITE,
              "priv adj NAN>RNG");
        free(d); free(sr); free(nsf); free(ss); free(pfwd); free(dsr);
    }
}

// ---------------------------------------------------------------------------
// 12. Single-CB 6-Op _encode Chain (off4=4u Canaries) & 8 In-Flight CBs
// ---------------------------------------------------------------------------

static void test_gpu_encode_chain_and_inflight(id<MTLDevice> dev,
                                               id<MTLCommandQueue> q,
                                               bm_gpu_nuclear *ctx)
{
    const size_t off4 = 4u;
    const size_t sum_bytes = (size_t)BM_NUCLEAR_SUMMARY_WORDS * sizeof(uint32_t);

    // 1. diff3d (6x6x6, G=2)
    uint32_t dnx = 6u, dny = 6u, dnz = 6u, dG = 2u;
    size_t dnc = 216u, dgnc = 432u;
    bm_nuclear_diff3d_params dp = make_diff3d_p(dnx, dny, dnz, dG);
    float *dd = (float *)malloc(dgnc * 4u), *dsr = (float *)malloc(dgnc * 4u);
    float *dnsf = (float *)malloc(dgnc * 4u), *dss = (float *)malloc(4u * dnc * 4u);
    float dchi[2];
    fill_hetero_diff_xs(dnx, dny, dnz, dG, dd, dsr, dnsf, dss, dchi);
    float *dphi_c = (float *)malloc(dgnc * 4u), *dpwr_c = (float *)malloc(dnc * 4u);
    float dk_c = 0.0f;
    CHECK(bm_cpu_nuclear_diff3d_f32(dd, dsr, dnsf, dss, dchi, NULL, dphi_c,
                                    dpwr_c, &dk_c, NULL, &dp, NULL) == BM_OK,
          "enc diff cpu");

    // 2. deplete (B=16, M=16)
    bm_nuclear_deplete_params depp = make_deplete_p(16u, 16u, 3600.0f);
    float *dn0 = (float *)malloc(256u * 4u), *dam = (float *)malloc(4096u * 4u);
    fill_bateman_batch(16u, 16u, depp.mode, dn0, dam, NULL, NULL);
    float *dnout_c = (float *)malloc(256u * 4u), *dbu_c = (float *)malloc(16u * 4u);
    CHECK(bm_cpu_nuclear_deplete_f32(dn0, dam, NULL, NULL, dnout_c, dbu_c,
                                     &depp, NULL) == BM_OK,
          "enc dep cpu");

    // 3. kinetics (B=16, nt=16)
    bm_nuclear_kinetics_params kinp = make_kinetics_p(16u, 16u, 0.01f);
    kinp.flags = BM_NUCLEAR_KIN_FLAG_INIT_EQUIL;
    const float kbeta[6] = {0.000215f, 0.001424f, 0.001274f,
                            0.002568f, 0.000748f, 0.000273f};
    const float klam[6] = {0.0124f, 0.0305f, 0.111f, 0.301f, 1.14f, 3.01f};
    float *ky0 = (float *)calloc(128u, 4u), *krp = (float *)calloc(64u, 4u);
    for (uint32_t b = 0u; b < 16u; b++) {
        ky0[b * 8u] = 1.0f;
        ky0[b * 8u + 7u] = 600.0f;
        krp[b * 4u] = 0.0015f;
    }
    float *kyo_c = (float *)malloc(128u * 4u);
    CHECK(bm_cpu_nuclear_kinetics_f32(ky0, kbeta, klam, krp, NULL, kyo_c, NULL,
                                      NULL, NULL, &kinp, NULL) == BM_OK,
          "enc kin cpu");

    // 4. nem3d (6x6x6)
    bm_nuclear_nem3d_params nemp = make_nem3d_p(6u, 6u, 6u, 20.0f);
    float *ns12 = (float *)malloc(dnc * 4u);
    for (size_t i = 0u; i < dnc; i++) ns12[i] = 0.017f;
    float *nphi_c = (float *)malloc(dgnc * 4u), nkfq_c[4];
    CHECK(bm_cpu_nuclear_nem3d_f32(dd, dsr, dnsf, ns12, NULL, NULL, nphi_c,
                                   NULL, NULL, NULL, NULL, nkfq_c, &nemp,
                                   NULL) == BM_OK,
          "enc nem cpu");

    // 5. subchannel (B=16, nz=16)
    bm_nuclear_subchannel_params subp = make_sub_p(16u, 16u);
    float *sql = (float *)malloc(256u * 4u), *sch = (float *)malloc(64u * 4u);
    for (size_t i = 0u; i < 256u; i++) sql[i] = 24000.0f;
    for (uint32_t b = 0u; b < 16u; b++) {
        sch[b * 4u + 0u] = 0.35f; sch[b * 4u + 1u] = 1.30e6f;
        sch[b * 4u + 2u] = 15.5e6f; sch[b * 4u + 3u] = 1.0f;
    }
    float *sh_c = (float *)malloc(256u * 4u), *sp_c = (float *)malloc(256u * 4u);
    float *sv_c = (float *)malloc(256u * 4u), *st_c = (float *)malloc(1280u * 4u);
    CHECK(bm_cpu_nuclear_subchannel_f32(sql, sch, sh_c, sp_c, sv_c, st_c, NULL,
                                        NULL, NULL, &subp, NULL) == BM_OK,
          "enc sub cpu");

    // 6. adjoint (6x6x6, G=2, P=2)
    bm_nuclear_adjoint_params adjp = make_adj_p(6u, 6u, 6u, 2u, 2u);
    adjp.keff_fwd = dk_c;
    float *adsr = (float *)calloc(2u * dgnc, 4u);
    for (size_t i = 0u; i < dnc; i++) {
        adsr[dnc + i] = 1e-4f;
        adsr[dgnc + dnc + i] = 2e-4f;
    }
    float *aphi_c = (float *)malloc(dgnc * 4u), adrho_c[2], akin_c[4];
    CHECK(bm_cpu_nuclear_adjoint_f32(dd, dsr, dnsf, dss, dchi, NULL, NULL,
                                     dphi_c, adsr, NULL, NULL, NULL, aphi_c,
                                     adrho_c, akin_c, &adjp, NULL) == BM_OK,
          "enc adj cpu");

    id<MTLBuffer> b_dd = make_canary_buf(dev, off4, dgnc * 4u, dd);
    id<MTLBuffer> b_dsr = make_canary_buf(dev, off4, dgnc * 4u, dsr);
    id<MTLBuffer> b_dnsf = make_canary_buf(dev, off4, dgnc * 4u, dnsf);
    id<MTLBuffer> b_dss = make_canary_buf(dev, off4, 4u * dnc * 4u, dss);
    id<MTLBuffer> b_dchi = make_canary_buf(dev, off4, 8u, dchi);
    id<MTLBuffer> b_dphi = make_canary_buf(dev, off4, dgnc * 4u, NULL);
    id<MTLBuffer> b_dpwr = make_canary_buf(dev, off4, dnc * 4u, NULL);
    id<MTLBuffer> b_dk = make_canary_buf(dev, off4, 4u, NULL);
    id<MTLBuffer> b_dsum = make_canary_buf(dev, off4, sum_bytes, NULL);

    id<MTLBuffer> b_dn0 = make_canary_buf(dev, off4, 256u * 4u, dn0);
    id<MTLBuffer> b_dam = make_canary_buf(dev, off4, 4096u * 4u, dam);
    id<MTLBuffer> b_dnout = make_canary_buf(dev, off4, 256u * 4u, NULL);
    id<MTLBuffer> b_dbu = make_canary_buf(dev, off4, 16u * 4u, NULL);
    id<MTLBuffer> b_depsum = make_canary_buf(dev, off4, sum_bytes, NULL);

    id<MTLBuffer> b_ky0 = make_canary_buf(dev, off4, 128u * 4u, ky0);
    id<MTLBuffer> b_kb = make_canary_buf(dev, off4, 24u, kbeta);
    id<MTLBuffer> b_kl = make_canary_buf(dev, off4, 24u, klam);
    id<MTLBuffer> b_krp = make_canary_buf(dev, off4, 64u * 4u, krp);
    id<MTLBuffer> b_kyo = make_canary_buf(dev, off4, 128u * 4u, NULL);
    id<MTLBuffer> b_ksum = make_canary_buf(dev, off4, sum_bytes, NULL);

    id<MTLBuffer> b_ns12 = make_canary_buf(dev, off4, dnc * 4u, ns12);
    id<MTLBuffer> b_nphi = make_canary_buf(dev, off4, dgnc * 4u, NULL);
    id<MTLBuffer> b_nkfq = make_canary_buf(dev, off4, 16u, NULL);
    id<MTLBuffer> b_nsum = make_canary_buf(dev, off4, sum_bytes, NULL);

    id<MTLBuffer> b_sql = make_canary_buf(dev, off4, 256u * 4u, sql);
    id<MTLBuffer> b_sch = make_canary_buf(dev, off4, 64u * 4u, sch);
    id<MTLBuffer> b_sh = make_canary_buf(dev, off4, 256u * 4u, NULL);
    id<MTLBuffer> b_sp = make_canary_buf(dev, off4, 256u * 4u, NULL);
    id<MTLBuffer> b_sv = make_canary_buf(dev, off4, 256u * 4u, NULL);
    id<MTLBuffer> b_st = make_canary_buf(dev, off4, 1280u * 4u, NULL);
    id<MTLBuffer> b_ssum = make_canary_buf(dev, off4, sum_bytes, NULL);

    id<MTLBuffer> b_adsr = make_canary_buf(dev, off4, 2u * dgnc * 4u, adsr);
    id<MTLBuffer> b_aphi = make_canary_buf(dev, off4, dgnc * 4u, NULL);
    id<MTLBuffer> b_adrho = make_canary_buf(dev, off4, 8u, NULL);
    id<MTLBuffer> b_akin = make_canary_buf(dev, off4, 16u, NULL);
    id<MTLBuffer> b_asum = make_canary_buf(dev, off4, sum_bytes, NULL);

    // Pre-encoder atomicity check: bad params must fail without touching CB
    id<MTLCommandBuffer> cb = [q commandBuffer];
    bm_nuclear_diff3d_params bad_dp = dp;
    bad_dp.flags = 0x100u;
    CHECK(bm_gpu_nuclear_diff3d_f32_encode(
              ctx, (__bridge void *)cb, mk_nb(b_dd, off4), mk_nb(b_dsr, off4),
              mk_nb(b_dnsf, off4), mk_nb(b_dss, off4), mk_nb(b_dchi, off4),
              mk_null_nb(), mk_nb(b_dphi, off4), mk_nb(b_dpwr, off4),
              mk_nb(b_dk, off4), mk_null_nb(), mk_nb(b_dsum, off4),
              &bad_dp) == BM_ERR_ARG,
          "pre-encoder bad diff3d->ARG");
    bad_dp = dp;
    bad_dp.nx = 0u;
    CHECK(bm_gpu_nuclear_diff3d_f32_encode(
              ctx, (__bridge void *)cb, mk_nb(b_dd, off4), mk_nb(b_dsr, off4),
              mk_nb(b_dnsf, off4), mk_nb(b_dss, off4), mk_nb(b_dchi, off4),
              mk_null_nb(), mk_nb(b_dphi, off4), mk_nb(b_dpwr, off4),
              mk_nb(b_dk, off4), mk_null_nb(), mk_nb(b_dsum, off4),
              &bad_dp) == BM_ERR_RANGE,
          "pre-encoder bad diff3d->RANGE");

    // Chain ALL 6 _encode APIs into ONE MTLCommandBuffer (adjoint consumes b_dphi)
    CHECK(bm_gpu_nuclear_diff3d_f32_encode(
              ctx, (__bridge void *)cb, mk_nb(b_dd, off4), mk_nb(b_dsr, off4),
              mk_nb(b_dnsf, off4), mk_nb(b_dss, off4), mk_nb(b_dchi, off4),
              mk_null_nb(), mk_nb(b_dphi, off4), mk_nb(b_dpwr, off4),
              mk_nb(b_dk, off4), mk_null_nb(), mk_nb(b_dsum, off4),
              &dp) == BM_OK,
          "chain 1 diff3d");
    CHECK(bm_gpu_nuclear_deplete_f32_encode(
              ctx, (__bridge void *)cb, mk_nb(b_dn0, off4), mk_nb(b_dam, off4),
              mk_null_nb(), mk_null_nb(), mk_nb(b_dnout, off4),
              mk_nb(b_dbu, off4), mk_nb(b_depsum, off4), &depp) == BM_OK,
          "chain 2 deplete");
    CHECK(bm_gpu_nuclear_kinetics_f32_encode(
              ctx, (__bridge void *)cb, mk_nb(b_ky0, off4), mk_nb(b_kb, off4),
              mk_nb(b_kl, off4), mk_nb(b_krp, off4), mk_null_nb(),
              mk_nb(b_kyo, off4), mk_null_nb(), mk_null_nb(), mk_null_nb(),
              mk_nb(b_ksum, off4), &kinp) == BM_OK,
          "chain 3 kinetics");
    CHECK(bm_gpu_nuclear_nem3d_f32_encode(
              ctx, (__bridge void *)cb, mk_nb(b_dd, off4), mk_nb(b_dsr, off4),
              mk_nb(b_dnsf, off4), mk_nb(b_ns12, off4), mk_null_nb(),
              mk_null_nb(), mk_nb(b_nphi, off4), mk_null_nb(), mk_null_nb(),
              mk_null_nb(), mk_null_nb(), mk_nb(b_nkfq, off4),
              mk_nb(b_nsum, off4), &nemp) == BM_OK,
          "chain 4 nem3d");
    CHECK(bm_gpu_nuclear_subchannel_f32_encode(
              ctx, (__bridge void *)cb, mk_nb(b_sql, off4), mk_nb(b_sch, off4),
              mk_nb(b_sh, off4), mk_nb(b_sp, off4), mk_nb(b_sv, off4),
              mk_nb(b_st, off4), mk_null_nb(), mk_null_nb(), mk_null_nb(),
              mk_nb(b_ssum, off4), &subp) == BM_OK,
          "chain 5 subchannel");
    CHECK(bm_gpu_nuclear_adjoint_f32_encode(
              ctx, (__bridge void *)cb, mk_nb(b_dd, off4), mk_nb(b_dsr, off4),
              mk_nb(b_dnsf, off4), mk_nb(b_dss, off4), mk_nb(b_dchi, off4),
              mk_null_nb(), mk_null_nb(), mk_nb(b_dphi, off4),
              mk_nb(b_adsr, off4), mk_null_nb(), mk_null_nb(), mk_null_nb(),
              mk_nb(b_aphi, off4), mk_nb(b_adrho, off4), mk_nb(b_akin, off4),
              mk_nb(b_asum, off4), &adjp) == BM_OK,
          "chain 6 adjoint");

    [cb commit];
    [cb waitUntilCompleted];
    CHECK([cb status] == MTLCommandBufferStatusCompleted, "chain CB completed");

    check_canary_buf(b_dphi, off4, dgnc * 4u, "dphi");
    check_canary_buf(b_dpwr, off4, dnc * 4u, "dpwr");
    check_canary_buf(b_dk, off4, 4u, "dk");
    check_canary_buf(b_dsum, off4, sum_bytes, "dsum");
    check_canary_buf(b_dnout, off4, 256u * 4u, "dnout");
    check_canary_buf(b_dbu, off4, 16u * 4u, "dbu");
    check_canary_buf(b_depsum, off4, sum_bytes, "depsum");
    check_canary_buf(b_kyo, off4, 128u * 4u, "kyo");
    check_canary_buf(b_ksum, off4, sum_bytes, "ksum");
    check_canary_buf(b_nphi, off4, dgnc * 4u, "nphi");
    check_canary_buf(b_nkfq, off4, 16u, "nkfq");
    check_canary_buf(b_nsum, off4, sum_bytes, "nsum");
    check_canary_buf(b_sh, off4, 256u * 4u, "sh");
    check_canary_buf(b_sp, off4, 256u * 4u, "sp");
    check_canary_buf(b_sv, off4, 256u * 4u, "sv");
    check_canary_buf(b_st, off4, 1280u * 4u, "st");
    check_canary_buf(b_ssum, off4, sum_bytes, "ssum");
    check_canary_buf(b_aphi, off4, dgnc * 4u, "aphi");
    check_canary_buf(b_adrho, off4, 8u, "adrho");
    check_canary_buf(b_akin, off4, 16u, "akin");
    check_canary_buf(b_asum, off4, sum_bytes, "asum");

    const uint32_t *sd = (const uint32_t *)((const uint8_t *)[b_dsum contents] + off4);
    const uint32_t *sdep = (const uint32_t *)((const uint8_t *)[b_depsum contents] + off4);
    const uint32_t *sk = (const uint32_t *)((const uint8_t *)[b_ksum contents] + off4);
    const uint32_t *sn = (const uint32_t *)((const uint8_t *)[b_nsum contents] + off4);
    const uint32_t *ssu = (const uint32_t *)((const uint8_t *)[b_ssum contents] + off4);
    const uint32_t *sa = (const uint32_t *)((const uint8_t *)[b_asum contents] + off4);
    CHECK(sd[5] == 0u && sdep[5] == 0u && sk[5] == 0u && sn[5] == 0u &&
              ssu[5] == 0u && sa[5] == 0u,
          "all 6 chain summary status==0 (%u %u %u %u %u %u)", sd[5], sdep[5],
          sk[5], sn[5], ssu[5], sa[5]);
    CHECK(fabs((double)*(const float *)((const uint8_t *)[b_dk contents] + off4) -
               (double)dk_c) < 1e-5,
          "chain diff k");
    CHECK(rel_l2((const float *)((const uint8_t *)[b_dnout contents] + off4),
                 dnout_c, 256u) < 1e-5,
          "chain dep");
    CHECK(rel_l2((const float *)((const uint8_t *)[b_kyo contents] + off4),
                 kyo_c, 128u) < 1e-5,
          "chain kin");
    CHECK(fabs((double)*(const float *)((const uint8_t *)[b_nkfq contents] +
                                        off4) -
               (double)nkfq_c[0]) < 1e-5,
          "chain nem k");
    CHECK(rel_l2((const float *)((const uint8_t *)[b_st contents] + off4), st_c,
                 1280u) < 1e-5,
          "chain sub");
    CHECK(rel_l2((const float *)((const uint8_t *)[b_adrho contents] + off4),
                 adrho_c, 2u) < 5e-4,
          "chain adj drho");

    // 8 concurrent in-flight CBs exercising the MTLSharedEvent scratch pool
    id<MTLCommandBuffer> cbs[8];
    id<MTLBuffer> outs[8];
    for (int i = 0; i < 8; i++) {
        outs[i] = make_shared_buf(dev, 256u * 4u);
        cbs[i] = [q commandBuffer];
        CHECK(bm_gpu_nuclear_deplete_f32_encode(
                  ctx, (__bridge void *)cbs[i], mk_nb(b_dn0, off4),
                  mk_nb(b_dam, off4), mk_null_nb(), mk_null_nb(),
                  mk_nb(outs[i], 0), mk_null_nb(), mk_null_nb(),
                  &depp) == BM_OK,
              "inflight encode %d", i);
        [cbs[i] commit];
    }
    for (int i = 0; i < 8; i++) {
        [cbs[i] waitUntilCompleted];
        CHECK([cbs[i] status] == MTLCommandBufferStatusCompleted,
              "inflight %d done", i);
        CHECK(rel_l2((const float *)[outs[i] contents], dnout_c, 256u) < 1e-5,
              "inflight %d parity", i);
    }

    free(dd); free(dsr); free(dnsf); free(dss); free(dphi_c); free(dpwr_c);
    free(dn0); free(dam); free(dnout_c); free(dbu_c);
    free(ky0); free(krp); free(kyo_c); free(ns12); free(nphi_c);
    free(sql); free(sch); free(sh_c); free(sp_c); free(sv_c); free(st_c);
    free(adsr); free(aphi_c);
}

// ---------------------------------------------------------------------------
// 13. HETERO Splits (0.01/0.50/0.99), Unaligned Fallback & 66-Call Recal
// ---------------------------------------------------------------------------

static void test_gpu_hetero_splits_and_recal(id<MTLDevice> dev,
                                             bm_gpu_nuclear *c_het)
{
    CHECK(bm_gpu_nuclear_set_split(NULL, 0.5f) == BM_ERR_ARG, "split null");
    CHECK(bm_gpu_nuclear_set_split(c_het, -0.1f) == BM_ERR_RANGE, "split -0.1");
    CHECK(bm_gpu_nuclear_set_split(c_het, 1.0f) == BM_ERR_RANGE, "split 1.0");
    CHECK(bm_gpu_nuclear_set_split(c_het, 1.1f) == BM_ERR_RANGE, "split 1.1");
    CHECK(bm_gpu_nuclear_set_split(c_het, NAN) == BM_ERR_NONFINITE, "split nan");
    CHECK(bm_gpu_nuclear_set_split(c_het, INFINITY) == BM_ERR_NONFINITE,
          "split inf");

    // 1. Deplete: extreme splits + tiny B=1,3 + 66-call recal (info == NULL)
    {
        uint32_t B = 512u, M = 16u;
        bm_nuclear_deplete_params par = make_deplete_p(B, M, 86400.0f);
        float *n0 = (float *)malloc((size_t)B * M * 4u);
        float *am = (float *)malloc((size_t)B * M * M * 4u);
        fill_bateman_batch(B, M, par.mode, n0, am, NULL, NULL);
        float *nc = (float *)malloc((size_t)B * M * 4u);
        CHECK(bm_cpu_nuclear_deplete_f32(n0, am, NULL, NULL, nc, NULL, &par,
                                         NULL) == BM_OK,
              "het dep cpu");
        id<MTLBuffer> bn0 = make_shared_from(dev, n0, (size_t)B * M * 4u);
        id<MTLBuffer> bam = make_shared_from(dev, am, (size_t)B * M * M * 4u);
        id<MTLBuffer> bo = make_shared_buf(dev, (size_t)B * M * 4u);

        float splits[3] = {0.01f, 0.50f, 0.99f};
        for (int s = 0; s < 3; s++) {
            CHECK(bm_gpu_nuclear_set_split(c_het, splits[s]) == BM_OK,
                  "set_split %.2f", splits[s]);
            CHECK(bm_gpu_nuclear_deplete_f32(c_het, mk_nb(bn0, 0),
                                             mk_nb(bam, 0), mk_null_nb(),
                                             mk_null_nb(), mk_nb(bo, 0),
                                             mk_null_nb(), &par, NULL) == BM_OK,
                  "het dep split %d", s);
            CHECK(rel_l2((const float *)[bo contents], nc, (size_t)B * M) <
                      1e-5,
                  "het dep split %.2f parity", splits[s]);
        }
        CHECK(bm_gpu_nuclear_set_split(c_het, 0.0f) == BM_OK, "reset split");
        uint32_t tinys[2] = {1u, 3u};
        for (int ti = 0; ti < 2; ti++) {
            bm_nuclear_deplete_params tp = make_deplete_p(tinys[ti], M, 86400.0f);
            CHECK(bm_gpu_nuclear_deplete_f32(c_het, mk_nb(bn0, 0),
                                             mk_nb(bam, 0), mk_null_nb(),
                                             mk_null_nb(), mk_nb(bo, 0),
                                             mk_null_nb(), &tp, NULL) == BM_OK,
                  "het dep tiny %u", tinys[ti]);
            CHECK(rel_l2((const float *)[bo contents], nc,
                         (size_t)tinys[ti] * M) < 1e-5,
                  "het dep tiny %u parity", tinys[ti]);
        }
        for (int call = 0; call < 66; call++) {
            CHECK(bm_gpu_nuclear_deplete_f32(c_het, mk_nb(bn0, 0),
                                             mk_nb(bam, 0), mk_null_nb(),
                                             mk_null_nb(), mk_nb(bo, 0),
                                             mk_null_nb(), &par, NULL) == BM_OK,
                  "dep recal %d", call);
            if (call == 0 || call == 2 || call == 63 || call == 65) {
                CHECK(rel_l2((const float *)[bo contents], nc, (size_t)B * M) <
                          1e-5,
                      "dep recal %d parity", call);
            }
        }
        free(n0); free(am); free(nc);
    }

    // 2. Kinetics: extreme splits + 66-call recal (info == NULL)
    {
        uint32_t B = 512u, nt = 32u;
        bm_nuclear_kinetics_params par = make_kinetics_p(B, nt, 0.005f);
        par.flags = BM_NUCLEAR_KIN_FLAG_INIT_EQUIL;
        const float beta[6] = {0.000215f, 0.001424f, 0.001274f,
                               0.002568f, 0.000748f, 0.000273f};
        const float lam[6] = {0.0124f, 0.0305f, 0.111f, 0.301f, 1.14f, 3.01f};
        float *y0 = (float *)calloc((size_t)B * 8u, 4u);
        float *rp = (float *)calloc((size_t)B * 4u, 4u);
        for (uint32_t b = 0u; b < B; b++) {
            y0[b * 8u] = 1.0f;
            y0[b * 8u + 7u] = 600.0f;
            rp[b * 4u] = 0.001f + 1e-5f * (float)(b & 31u);
        }
        float *yc = (float *)malloc((size_t)B * 8u * 4u);
        CHECK(bm_cpu_nuclear_kinetics_f32(y0, beta, lam, rp, NULL, yc, NULL,
                                          NULL, NULL, &par, NULL) == BM_OK,
              "het kin cpu");
        id<MTLBuffer> by0 = make_shared_from(dev, y0, (size_t)B * 32u);
        id<MTLBuffer> bb = make_shared_from(dev, beta, 24u);
        id<MTLBuffer> bl = make_shared_from(dev, lam, 24u);
        id<MTLBuffer> brp = make_shared_from(dev, rp, (size_t)B * 16u);
        id<MTLBuffer> byo = make_shared_buf(dev, (size_t)B * 32u);

        float splits[3] = {0.01f, 0.50f, 0.99f};
        for (int s = 0; s < 3; s++) {
            CHECK(bm_gpu_nuclear_set_split(c_het, splits[s]) == BM_OK,
                  "kin set_split");
            CHECK(bm_gpu_nuclear_kinetics_f32(
                      c_het, mk_nb(by0, 0), mk_nb(bb, 0), mk_nb(bl, 0),
                      mk_nb(brp, 0), mk_null_nb(), mk_nb(byo, 0), mk_null_nb(),
                      mk_null_nb(), mk_null_nb(), &par, NULL) == BM_OK,
                  "het kin split %d", s);
            CHECK(rel_l2((const float *)[byo contents], yc, (size_t)B * 8u) <
                      1e-5,
                  "het kin split %d parity", s);
        }
        CHECK(bm_gpu_nuclear_set_split(c_het, 0.0f) == BM_OK, "kin reset split");
        for (int call = 0; call < 66; call++) {
            CHECK(bm_gpu_nuclear_kinetics_f32(
                      c_het, mk_nb(by0, 0), mk_nb(bb, 0), mk_nb(bl, 0),
                      mk_nb(brp, 0), mk_null_nb(), mk_nb(byo, 0), mk_null_nb(),
                      mk_null_nb(), mk_null_nb(), &par, NULL) == BM_OK,
                  "kin recal %d", call);
            if (call == 0 || call == 2 || call == 63 || call == 65) {
                CHECK(rel_l2((const float *)[byo contents], yc,
                             (size_t)B * 8u) < 1e-5,
                      "kin recal %d parity", call);
            }
        }
        free(y0); free(rp); free(yc);
    }

    // 3. Subchannel: extreme splits + 66-call recal (info == NULL)
    {
        uint32_t B = 512u, nz = 16u;
        size_t bnz = (size_t)B * nz;
        bm_nuclear_subchannel_params par = make_sub_p(B, nz);
        float *ql = (float *)malloc(bnz * 4u);
        float *ch = (float *)malloc((size_t)B * 16u);
        for (size_t i = 0u; i < bnz; i++) {
            ql[i] = 20000.0f + 10.0f * (float)(i & 63u);
        }
        for (uint32_t b = 0u; b < B; b++) {
            ch[b * 4u + 0u] = 0.35f; ch[b * 4u + 1u] = 1.30e6f;
            ch[b * 4u + 2u] = 15.5e6f; ch[b * 4u + 3u] = 1.0f;
        }
        float *hc = (float *)malloc(bnz * 4u), *pc = (float *)malloc(bnz * 4u);
        float *vc = (float *)malloc(bnz * 4u), *tc = (float *)malloc(bnz * 20u);
        CHECK(bm_cpu_nuclear_subchannel_f32(ql, ch, hc, pc, vc, tc, NULL, NULL,
                                            NULL, &par, NULL) == BM_OK,
              "het sub cpu");
        id<MTLBuffer> bq = make_shared_from(dev, ql, bnz * 4u);
        id<MTLBuffer> bc = make_shared_from(dev, ch, (size_t)B * 16u);
        id<MTLBuffer> bh = make_shared_buf(dev, bnz * 4u);
        id<MTLBuffer> bp = make_shared_buf(dev, bnz * 4u);
        id<MTLBuffer> bv = make_shared_buf(dev, bnz * 4u);
        id<MTLBuffer> bt = make_shared_buf(dev, bnz * 20u);

        float splits[3] = {0.01f, 0.50f, 0.99f};
        for (int s = 0; s < 3; s++) {
            CHECK(bm_gpu_nuclear_set_split(c_het, splits[s]) == BM_OK,
                  "sub set_split");
            CHECK(bm_gpu_nuclear_subchannel_f32(
                      c_het, mk_nb(bq, 0), mk_nb(bc, 0), mk_nb(bh, 0),
                      mk_nb(bp, 0), mk_nb(bv, 0), mk_nb(bt, 0), mk_null_nb(),
                      mk_null_nb(), mk_null_nb(), &par, NULL) == BM_OK,
                  "het sub split %d", s);
            CHECK(rel_l2((const float *)[bt contents], tc, bnz * 5u) < 1e-5,
                  "het sub split %d parity", s);
        }
        CHECK(bm_gpu_nuclear_set_split(c_het, 0.0f) == BM_OK, "sub reset split");
        for (int call = 0; call < 66; call++) {
            CHECK(bm_gpu_nuclear_subchannel_f32(
                      c_het, mk_nb(bq, 0), mk_nb(bc, 0), mk_nb(bh, 0),
                      mk_nb(bp, 0), mk_nb(bv, 0), mk_nb(bt, 0), mk_null_nb(),
                      mk_null_nb(), mk_null_nb(), &par, NULL) == BM_OK,
                  "sub recal %d", call);
            if (call == 0 || call == 2 || call == 63 || call == 65) {
                CHECK(rel_l2((const float *)[bt contents], tc, bnz * 5u) < 1e-5,
                      "sub recal %d parity", call);
            }
        }
        free(ql); free(ch); free(hc); free(pc); free(vc); free(tc);
    }
}

// ---------------------------------------------------------------------------
// 14. 4-Thread Shared-Handle GPU/HETERO TSan Stress
// ---------------------------------------------------------------------------

typedef struct {
    id<MTLDevice> dev;
    bm_gpu_nuclear *c_het;
    int tid;
} gpu_tsan_arg;

static void *gpu_tsan_worker(void *varg)
{
    @autoreleasepool {
        gpu_tsan_arg *a = (gpu_tsan_arg *)varg;
        uint32_t B = 32u, M = 16u;
        bm_nuclear_deplete_params dp = make_deplete_p(B, M, 3600.0f);
        float *n0 = (float *)malloc((size_t)B * M * 4u);
        float *am = (float *)malloc((size_t)B * M * M * 4u);
        fill_bateman_batch(B, M, dp.mode, n0, am, NULL, NULL);
        id<MTLBuffer> bn0 = make_shared_from(a->dev, n0, (size_t)B * M * 4u);
        id<MTLBuffer> bam = make_shared_from(a->dev, am, (size_t)B * M * M * 4u);
        id<MTLBuffer> bo = make_shared_buf(a->dev, (size_t)B * M * 4u);

        for (int it = 0; it < 4; it++) {
            if ((a->tid + it) % 2 == 0) {
                bm_gpu_nuclear_set_split(a->c_het, (it & 1) ? 0.5f : 0.0f);
            }
            bm_nuclear_info info;
            CHECK(bm_gpu_nuclear_deplete_f32(
                      a->c_het, mk_nb(bn0, 0), mk_nb(bam, 0), mk_null_nb(),
                      mk_null_nb(), mk_nb(bo, 0), mk_null_nb(), &dp,
                      &info) == BM_OK,
                  "gpu tsan tid=%d it=%d", a->tid, it);
        }
        free(n0); free(am);
    }
    return NULL;
}

static void test_hw_audit_hardening(id<MTLDevice> dev, id<MTLCommandQueue> q,
                                    bm_gpu_nuclear *ctxs[4])
{
    (void)q;
    bm_gpu_nuclear *c_gpu = ctxs[BM_NUCLEAR_GPU];
    bm_gpu_nuclear *c_het = ctxs[BM_NUCLEAR_HETERO];

    // 1. Stiff CRAM-16 |A*dt| = 1e22 on GPU & HETERO for M=16 (sg32) & M=40 (tg64)
    {
        uint32_t ms[2] = {16u, 40u};
        for (int mi = 0; mi < 2; mi++) {
            uint32_t B = 64u, M = ms[mi];
            bm_nuclear_deplete_params dp = make_deplete_p(B, M, 1e5f);
            float *n0 = (float *)calloc((size_t)B * M, 4u);
            float *am = (float *)calloc((size_t)B * M * M, 4u);
            for (uint32_t b = 0u; b < B; b++) {
                n0[(size_t)b * M + 0u] = 1.0f + 0.01f * (float)(b & 7u);
                float *A = am + (size_t)b * M * M;
                A[0u * M + 0u] = -1e17f;
                A[1u * M + 0u] = 1e17f;
                A[1u * M + 1u] = -1e-6f;
                A[2u * M + 1u] = 1e-6f;
                for (uint32_t i = 3u; i + 1u < M; i++) {
                    A[i * M + i] = -2e-6f;
                    A[(i + 1u) * M + i] = 2e-6f;
                }
            }
            float *ncpu = (float *)malloc((size_t)B * M * 4u);
            CHECK(bm_cpu_nuclear_deplete_f32(n0, am, NULL, NULL, ncpu, NULL,
                                             &dp, NULL) == BM_OK,
                  "hw stiff cpu M=%u", M);
            id<MTLBuffer> bn0 = make_shared_from(dev, n0, (size_t)B * M * 4u);
            id<MTLBuffer> bam =
                make_shared_from(dev, am, (size_t)B * M * M * 4u);
            id<MTLBuffer> bo = make_shared_buf(dev, (size_t)B * M * 4u);
            bm_status r_gpu = bm_gpu_nuclear_deplete_f32(
                c_gpu, mk_nb(bn0, 0), mk_nb(bam, 0), mk_null_nb(), mk_null_nb(),
                mk_nb(bo, 0), mk_null_nb(), &dp, NULL);
            CHECK(r_gpu == BM_OK, "hw stiff gpu M=%u rc=%d", M, r_gpu);
            CHECK(rel_l2((const float *)[bo contents], ncpu, (size_t)B * M) <
                      1e-5,
                  "hw stiff gpu M=%u parity=%.2e", M,
                  rel_l2((const float *)[bo contents], ncpu, (size_t)B * M));
            bm_status r_het = bm_gpu_nuclear_deplete_f32(
                c_het, mk_nb(bn0, 0), mk_nb(bam, 0), mk_null_nb(), mk_null_nb(),
                mk_nb(bo, 0), mk_null_nb(), &dp, NULL);
            CHECK(r_het == BM_OK &&
                      rel_l2((const float *)[bo contents], ncpu,
                             (size_t)B * M) < 1e-5,
                  "hw stiff hetero M=%u", M);
            free(n0); free(am); free(ncpu);
        }
    }

    // 2. Extreme-scale phi_init = 1e25f in GPU diff3d
    {
        uint32_t nx = 6u, ny = 6u, nz = 6u, G = 2u;
        size_t nc = 216u, gnc = 432u;
        bm_nuclear_diff3d_params dp = make_diff3d_p(nx, ny, nz, G);
        float *d = (float *)malloc(gnc * 4u), *sr = (float *)malloc(gnc * 4u);
        float *nsf = (float *)malloc(gnc * 4u), *ss = (float *)malloc(4u * nc * 4u);
        float *phi_hi = (float *)malloc(gnc * 4u), *phi_c = (float *)malloc(gnc * 4u);
        float chi[2], kc = 0.0f;
        fill_hetero_diff_xs(nx, ny, nz, G, d, sr, nsf, ss, chi);
        for (size_t i = 0u; i < gnc; i++) phi_hi[i] = 1e25f;
        CHECK(bm_cpu_nuclear_diff3d_f32(d, sr, nsf, ss, chi, phi_hi, phi_c,
                                        NULL, &kc, NULL, &dp, NULL) == BM_OK,
              "hw 1e25 cpu");
        id<MTLBuffer> bd = make_shared_from(dev, d, gnc * 4u);
        id<MTLBuffer> bsr = make_shared_from(dev, sr, gnc * 4u);
        id<MTLBuffer> bnsf = make_shared_from(dev, nsf, gnc * 4u);
        id<MTLBuffer> bss = make_shared_from(dev, ss, 4u * nc * 4u);
        id<MTLBuffer> bchi = make_shared_from(dev, chi, 8u);
        id<MTLBuffer> bpi = make_shared_from(dev, phi_hi, gnc * 4u);
        id<MTLBuffer> bpo = make_shared_buf(dev, gnc * 4u);
        id<MTLBuffer> bk = make_shared_buf(dev, 4u);
        bm_status rg = bm_gpu_nuclear_diff3d_f32(
            c_gpu, mk_nb(bd, 0), mk_nb(bsr, 0), mk_nb(bnsf, 0), mk_nb(bss, 0),
            mk_nb(bchi, 0), mk_nb(bpi, 0), mk_nb(bpo, 0), mk_null_nb(),
            mk_nb(bk, 0), mk_null_nb(), &dp, NULL);
        float kg = *(const float *)[bk contents];
        CHECK(rg == BM_OK && fabs((double)kg - (double)kc) < 1e-5,
              "hw 1e25 gpu rc=%d kg=%.6f kc=%.6f", rg, kg, kc);
        free(d); free(sr); free(nsf); free(ss); free(phi_hi); free(phi_c);
    }

    // 3. Adjoint HETERO P=64 split (0.01/0.50/0.99) + NONFINITE > RANGE
    {
        uint32_t nx = 6u, ny = 6u, nz = 6u, G = 2u, npert = 64u;
        size_t nc = 216u, gnc = 432u;
        float *d = (float *)malloc(gnc * 4u), *sr = (float *)malloc(gnc * 4u);
        float *nsf = (float *)malloc(gnc * 4u), *ss = (float *)malloc(4u * nc * 4u);
        float chi[2];
        fill_hetero_diff_xs(nx, ny, nz, G, d, sr, nsf, ss, chi);
        bm_nuclear_diff3d_params dp = make_diff3d_p(nx, ny, nz, G);
        float *pfwd = (float *)malloc(gnc * 4u);
        float kfwd = 0.0f;
        CHECK(bm_cpu_nuclear_diff3d_f32(d, sr, nsf, ss, chi, NULL, pfwd, NULL,
                                        &kfwd, NULL, &dp, NULL) == BM_OK,
              "adj64 fwd");
        float *dsr = (float *)calloc((size_t)npert * gnc, 4u);
        float *ddiff = (float *)calloc((size_t)npert * gnc, 4u);
        for (uint32_t idx = 0u; idx < npert; idx++) {
            for (size_t id = 0u; id < nc; id++) {
                dsr[(size_t)idx * gnc + nc + id] =
                    1e-4f * (float)((idx % 7u) + 1u);
                ddiff[(size_t)idx * gnc + id] =
                    5e-4f * (float)((idx % 5u) + 1u);
            }
        }
        bm_nuclear_adjoint_params ap = make_adj_p(nx, ny, nz, G, npert);
        ap.keff_fwd = kfwd;
        float *padj_c = (float *)malloc(gnc * 4u);
        float *drho_c = (float *)malloc((size_t)npert * 4u);
        float kin_c[4];
        CHECK(bm_cpu_nuclear_adjoint_f32(d, sr, nsf, ss, chi, NULL, NULL, pfwd,
                                         dsr, NULL, ddiff, NULL, padj_c, drho_c,
                                         kin_c, &ap, NULL) == BM_OK,
              "adj64 cpu");

        id<MTLBuffer> bd = make_shared_from(dev, d, gnc * 4u);
        id<MTLBuffer> bsr = make_shared_from(dev, sr, gnc * 4u);
        id<MTLBuffer> bnsf = make_shared_from(dev, nsf, gnc * 4u);
        id<MTLBuffer> bss = make_shared_from(dev, ss, 4u * nc * 4u);
        id<MTLBuffer> bchi = make_shared_from(dev, chi, 8u);
        id<MTLBuffer> bpf = make_shared_from(dev, pfwd, gnc * 4u);
        id<MTLBuffer> bdsr =
            make_shared_from(dev, dsr, (size_t)npert * gnc * 4u);
        id<MTLBuffer> bdd =
            make_shared_from(dev, ddiff, (size_t)npert * gnc * 4u);
        id<MTLBuffer> bpa = make_shared_buf(dev, gnc * 4u);
        id<MTLBuffer> bdr = make_shared_buf(dev, (size_t)npert * 4u);
        id<MTLBuffer> bkn = make_shared_buf(dev, 16u);

        float splits[3] = {0.01f, 0.50f, 0.99f};
        for (int si = 0; si < 3; si++) {
            CHECK(bm_gpu_nuclear_set_split(c_het, splits[si]) == BM_OK,
                  "adj64 set_split");
            bm_nuclear_info ih;
            bm_status rh = bm_gpu_nuclear_adjoint_f32(
                c_het, mk_nb(bd, 0), mk_nb(bsr, 0), mk_nb(bnsf, 0),
                mk_nb(bss, 0), mk_nb(bchi, 0), mk_null_nb(), mk_null_nb(),
                mk_nb(bpf, 0), mk_nb(bdsr, 0), mk_null_nb(), mk_nb(bdd, 0),
                mk_null_nb(), mk_nb(bpa, 0), mk_nb(bdr, 0), mk_nb(bkn, 0), &ap,
                &ih);
            CHECK(rh == BM_OK && ih.gpu_items > 0u && ih.cpu_items > 0u &&
                      ih.gpu_items + ih.cpu_items == npert,
                  "adj64 split %.2f rc=%d g=%u c=%u", splits[si], rh,
                  ih.gpu_items, ih.cpu_items);
            CHECK(rel_l2((const float *)[bdr contents], drho_c, npert) < 5e-4,
                  "adj64 split %.2f drho rel=%.2e", splits[si],
                  rel_l2((const float *)[bdr contents], drho_c, npert));
        }
        CHECK(bm_gpu_nuclear_set_split(c_het, 0.0f) == BM_OK,
              "adj64 reset split");

        // NONFINITE > RANGE on HETERO P=64 when d_in < 0 AND d_sr has NaN
        ((float *)[bd contents])[0] = -1.0f;
        ((float *)[bdsr contents])[40u * gnc + 5u] = NAN;
        bm_status r_nf = bm_gpu_nuclear_adjoint_f32(
            c_het, mk_nb(bd, 0), mk_nb(bsr, 0), mk_nb(bnsf, 0), mk_nb(bss, 0),
            mk_nb(bchi, 0), mk_null_nb(), mk_null_nb(), mk_nb(bpf, 0),
            mk_nb(bdsr, 0), mk_null_nb(), mk_nb(bdd, 0), mk_null_nb(),
            mk_nb(bpa, 0), mk_nb(bdr, 0), mk_nb(bkn, 0), &ap, NULL);
        CHECK(r_nf == BM_ERR_NONFINITE, "adj64 hetero NAN>RNG got=%d", r_nf);

        free(d); free(sr); free(nsf); free(ss); free(pfwd); free(dsr);
        free(ddiff); free(padj_c); free(drho_c);
    }
}

static void test_gpu_tsan_stress(id<MTLDevice> dev, bm_gpu_nuclear *c_het)
{
    pthread_t th[4];
    gpu_tsan_arg args[4];
    for (int i = 0; i < 4; i++) {
        args[i].dev = dev;
        args[i].c_het = c_het;
        args[i].tid = i;
        pthread_create(&th[i], NULL, gpu_tsan_worker, &args[i]);
    }
    for (int i = 0; i < 4; i++) pthread_join(th[i], NULL);
    bm_gpu_nuclear_set_split(c_het, 0.0f);
}

// ---------------------------------------------------------------------------
// Entry Point
// ---------------------------------------------------------------------------

int main(int argc, char **argv)
{
    @autoreleasepool {
        int run_hw = (argc > 1 && strcmp(argv[1], "hw") == 0);
        if (!run_hw) {
            test_validation_all();
            test_cpu_diff3d_physics();
            test_cpu_deplete_physics();
            test_cpu_kinetics_physics();
            test_cpu_nem3d_physics();
            test_cpu_subchannel_physics();
            test_cpu_adjoint_physics();
            test_cpu_audit_hardening();
            test_cpu_tsan_stress();
            if (g_fails == 0) {
                printf("test_nuclear (cpu): ALL PASSED\n");
                return 0;
            }
            fprintf(stderr, "test_nuclear (cpu): %d FAILURES\n", g_fails);
            return 1;
        }

        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) {
            fprintf(stderr, "No Metal device\n");
            return 77;
        }
        id<MTLCommandQueue> q = [dev newCommandQueue];
        CHECK(q != nil, "newCommandQueue");

        bm_gpu_nuclear *ctxs[4] = {NULL, NULL, NULL, NULL};
        int all_ok = 1;
        for (int m = 0; m < 4; m++) {
            char err[256] = {0};
            bm_status st = bm_gpu_nuclear_create(
                (__bridge void *)dev, (__bridge void *)q, (bm_nuclear_mode)m,
                &ctxs[m], err, sizeof err);
            CHECK(st == BM_OK && ctxs[m] != NULL,
                  "bm_gpu_nuclear_create(%d): %s", m, err);
            if (st != BM_OK || !ctxs[m]) all_ok = 0;
        }
        if (all_ok) {
            test_gpu_parity_all(dev, ctxs);
            test_gpu_private_and_errors(dev, q, ctxs);
            test_gpu_encode_chain_and_inflight(dev, q, ctxs[BM_NUCLEAR_GPU]);
            test_gpu_hetero_splits_and_recal(dev, ctxs[BM_NUCLEAR_HETERO]);
            test_hw_audit_hardening(dev, q, ctxs);
            test_gpu_tsan_stress(dev, ctxs[BM_NUCLEAR_HETERO]);
        }
        for (int m = 0; m < 4; m++) bm_gpu_nuclear_free(ctxs[m]);
        if (g_fails == 0) {
            printf("test_nuclear (hw): ALL PASSED\n");
            return 0;
        }
        fprintf(stderr, "test_nuclear (hw): %d FAILURES\n", g_fails);
        return 1;
    }
}
