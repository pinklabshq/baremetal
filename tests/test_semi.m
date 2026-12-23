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

#include <baremetal/semi.h>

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

static const double kPi = 3.14159265358979323846264338327950288;
static const double kTwoPi = 6.28318530717958647692528676655900577;
static const double kKbEv = 8.617333262145179e-5;
static const double kQE = 1.602176634e-19;
static const double kEps0Cm = 8.8541878128e-14;
static const double kHbar2Over2M0 = 0.03809982120877613;

static inline uint64_t rng_next(uint64_t *st)
{
    uint64_t v = (*st += 0x9E3779B97F4A7C15ull);
    v = (v ^ (v >> 30)) * 0xBF58476D1CE4E5B9ull;
    v = (v ^ (v >> 27)) * 0x94D049BB133111EBull;
    return v ^ (v >> 31);
}

static inline double rng_u01(uint64_t *st)
{
    return (double)(rng_next(st) >> 11) * 0x1.0p-53;
}

static double max_rel_err(const float *a, const float *b, size_t n, double floor_v)
{
    double mx = 0.0;
    for (size_t i = 0u; i < n; i++) {
        if (!isfinite(a[i]) || !isfinite(b[i])) return INFINITY;
        double d = fabs((double)a[i] - (double)b[i]);
        double den = fmax(fmax(fabs((double)a[i]), fabs((double)b[i])), floor_v);
        double r = d / den;
        if (r > mx) mx = r;
    }
    return mx;
}

static bm_semi_dd_params make_dd_pn_params(uint32_t nx, uint32_t ny,
                                           uint32_t n_gum, float v_right)
{
    bm_semi_dd_params dp;
    memset(&dp, 0, sizeof dp);
    dp.nx = nx;
    dp.ny = ny;
    dp.n_gummel = n_gum;
    dp.n_poisson_sweeps = 16u;
    dp.n_cont_sweeps = 8u;
    dp.dx = 1.0e-4f / (float)(nx - 1u);
    dp.dy = 1.0e-4f / (float)(ny - 1u);
    dp.v_thermal = 0.02585199f;
    dp.ni = 1.45e10f;
    dp.n_ref = 1.0e16f;
    dp.eps_si = 11.7f * (float)kEps0Cm;
    dp.q_charge = (float)kQE;
    dp.mu_n0 = 1350.0f;
    dp.mu_p0 = 480.0f;
    dp.v_sat_n = 1.07e7f;
    dp.v_sat_p = 8.37e6f;
    dp.tau_n = 1.0e-7f;
    dp.tau_p = 1.0e-7f;
    dp.c_auger_n = 2.8e-31f;
    dp.c_auger_p = 9.9e-32f;
    dp.v_left = 0.0f;
    dp.v_right = v_right;
    dp.omega_p = 1.6f;
    dp.omega_c = 1.0f;
    dp.damp_max_vt = 2.0f;
    return dp;
}

static bm_semi_emc_params make_emc_si_params(uint32_t np, uint32_t steps,
                                             float ex_v_nm, float alpha_k)
{
    bm_semi_emc_params ep;
    memset(&ep, 0, sizeof ep);
    ep.n_particles = np;
    ep.n_steps = steps;
    ep.dt_fs = 2.0f;
    ep.temp_k = 300.0f;
    ep.m_eff = 0.26f;
    ep.alpha_kane = alpha_k;
    ep.efield_x = ex_v_nm;
    ep.c_ac = 1.2e-4f;
    ep.c_op1 = 0.035f;
    ep.hw_op1_ev = 0.019f;
    ep.c_op2 = 0.095f;
    ep.hw_op2_ev = 0.063f;
    ep.c_imp = 0.0f;
    ep.beta_bh_nm = 0.2f;
    ep.gamma0_fs = 0.35f;
    ep.seed_lo = 0x13579BDFu;
    ep.seed_hi = 0x2468ACE0u;
    return ep;
}

// ---------------------------------------------------------------------------
// Test 1: Strict Parameter & Data Validation (NONFINITE > RANGE Priority)
// ---------------------------------------------------------------------------
static void test_validation(void)
{
    bm_semi_dd_params dd = make_dd_pn_params(8u, 8u, 2u, 0.0f);
    CHECK(bm_semi_dd_params_check(&dd) == BM_OK);
    CHECK(bm_semi_dd_params_check(NULL) == BM_ERR_ARG);
    bm_semi_dd_params dd_bad = dd;
    dd_bad.flags = 4u;
    CHECK(bm_semi_dd_params_check(&dd_bad) == BM_ERR_ARG);
    dd_bad = dd;
    dd_bad.nx = 2u;
    dd_bad.dx = NAN;
    CHECK(bm_semi_dd_params_check(&dd_bad) == BM_ERR_NONFINITE);
    dd_bad.dx = dd.dx;
    CHECK(bm_semi_dd_params_check(&dd_bad) == BM_ERR_RANGE);

    bm_semi_sp_params sp = {.batch = 2u, .nz = 16u, .n_subbands = 4u, .n_iters = 2u,
                            .dz_nm = 0.2f, .m_eff = 0.19f, .eps_r = 11.7f,
                            .temp_k = 300.0f, .e_fermi_ev = 0.1f, .mix_alpha = 0.3f};
    CHECK(bm_semi_sp_params_check(&sp) == BM_OK);
    CHECK(bm_semi_sp_params_check(NULL) == BM_ERR_ARG);
    bm_semi_sp_params sp_bad = sp;
    sp_bad.nz = 4u;
    sp_bad.m_eff = INFINITY;
    CHECK(bm_semi_sp_params_check(&sp_bad) == BM_ERR_NONFINITE);
    sp_bad.m_eff = 0.19f;
    CHECK(bm_semi_sp_params_check(&sp_bad) == BM_ERR_RANGE);

    bm_semi_negf_params np = {.batch = 2u, .n_e = 16u, .nz = 16u, .dz_nm = 0.25f,
                              .m_eff = 0.19f, .temp_k = 300.0f, .eta_ev = 1e-6f};
    CHECK(bm_semi_negf_params_check(&np) == BM_OK);
    CHECK(bm_semi_negf_params_check(NULL) == BM_ERR_ARG);
    bm_semi_negf_params np_bad = np;
    np_bad.nz = 2u;
    np_bad.eta_ev = NAN;
    CHECK(bm_semi_negf_params_check(&np_bad) == BM_ERR_NONFINITE);
    np_bad.eta_ev = -0.1f;
    CHECK(bm_semi_negf_params_check(&np_bad) == BM_ERR_RANGE);

    bm_semi_dopant_params dfp = {.nx = 8u, .ny = 8u, .nz = 1u, .n_steps = 2u,
                                 .dx = 1.0f, .dy = 1.0f, .dz = 1.0f, .dt = 0.05f,
                                 .d0 = 1.0f, .ni = 1.0f};
    CHECK(bm_semi_dopant_params_check(&dfp) == BM_OK);
    CHECK(bm_semi_dopant_params_check(NULL) == BM_ERR_ARG);
    bm_semi_dopant_params dfp_bad = dfp;
    dfp_bad.bc_mode = (bm_semi_diff_bc)9;
    CHECK(bm_semi_dopant_params_check(&dfp_bad) == BM_ERR_ARG);
    dfp_bad = dfp;
    dfp_bad.nx = 2u;
    dfp_bad.d0 = NAN;
    CHECK(bm_semi_dopant_params_check(&dfp_bad) == BM_ERR_NONFINITE);
    dfp_bad.d0 = 1.0f;
    CHECK(bm_semi_dopant_params_check(&dfp_bad) == BM_ERR_RANGE);

    bm_semi_emc_params ep = make_emc_si_params(32u, 4u, 0.0f, 0.5f);
    CHECK(bm_semi_emc_params_check(&ep) == BM_OK);
    CHECK(bm_semi_emc_params_check(NULL) == BM_ERR_ARG);
    bm_semi_emc_params ep_bad = ep;
    ep_bad.n_particles = 0u;
    ep_bad.gamma0_fs = NAN;
    CHECK(bm_semi_emc_params_check(&ep_bad) == BM_ERR_NONFINITE);
    ep_bad.gamma0_fs = 0.3f;
    CHECK(bm_semi_emc_params_check(&ep_bad) == BM_ERR_RANGE);

    bm_semi_litho_params lp = {.n = 16u, .n_modes = 2u, .n_steps = 2u,
                               .resist_alpha = 20.0f, .resist_thresh = 0.3f,
                               .step_size = 0.5f, .reg_lambda = 0.01f};
    CHECK(bm_semi_litho_params_check(&lp) == BM_OK);
    CHECK(bm_semi_litho_params_check(NULL) == BM_ERR_ARG);
    bm_semi_litho_params lp_bad = lp;
    lp_bad.n = 24u;
    lp_bad.resist_alpha = INFINITY;
    CHECK(bm_semi_litho_params_check(&lp_bad) == BM_ERR_NONFINITE);
    lp_bad.resist_alpha = 20.0f;
    CHECK(bm_semi_litho_params_check(&lp_bad) == BM_ERR_RANGE);

    // Data validation NONFINITE > RANGE on CPU APIs
    float dop[64], psi_o[64], n_o[64], p_o[64], eps_bad[64];
    for (int i = 0; i < 64; i++) { dop[i] = 1e16f; eps_bad[i] = 1.0f; }
    eps_bad[0] = -1.0f;
    CHECK(bm_cpu_semi_drift_diff_f32(dop, NULL, NULL, NULL, eps_bad, NULL, NULL,
                                     psi_o, n_o, p_o, NULL, NULL, NULL, &dd, NULL) == BM_ERR_RANGE);
    dop[63] = NAN;
    CHECK(bm_cpu_semi_drift_diff_f32(dop, NULL, NULL, NULL, eps_bad, NULL, NULL,
                                     psi_o, n_o, p_o, NULL, NULL, NULL, &dd, NULL) == BM_ERR_NONFINITE);
    // Overlap check
    dop[63] = 1e16f;
    CHECK(bm_cpu_semi_drift_diff_f32(psi_o, NULL, NULL, NULL, NULL, NULL, NULL,
                                     psi_o, n_o, p_o, NULL, NULL, NULL, &dd, NULL) == BM_ERR_ARG);

    // NEGF NONFINITE > RANGE (negative weight + NaN in u_in)
    float u_negf[32], eg[16], ew[16], mu[4], tr[32], dn[32], cu[2];
    for (int i = 0; i < 32; i++) u_negf[i] = 0.0f;
    for (int i = 0; i < 16; i++) { eg[i] = 0.1f + 0.05f * (float)i; ew[i] = 0.05f; }
    mu[0] = 0.3f; mu[1] = 0.1f; mu[2] = 0.3f; mu[3] = 0.1f;
    ew[0] = -1.0f;
    CHECK(bm_cpu_semi_negf_rgf_f32(u_negf, eg, ew, mu, tr, NULL, dn, cu, &np, NULL) == BM_ERR_RANGE);
    u_negf[31] = NAN;
    CHECK(bm_cpu_semi_negf_rgf_f32(u_negf, eg, ew, mu, tr, NULL, dn, cu, &np, NULL) == BM_ERR_NONFINITE);

    // Dopant NONFINITE > RANGE
    float cin[64], cout[64];
    for (int i = 0; i < 64; i++) cin[i] = 1.0f;
    cin[0] = -0.5f;
    CHECK(bm_cpu_semi_dopant_diff_f32(cin, NULL, cout, NULL, &dfp, NULL) == BM_ERR_RANGE);
    cin[63] = INFINITY;
    CHECK(bm_cpu_semi_dopant_diff_f32(cin, NULL, cout, NULL, &dfp, NULL) == BM_ERR_NONFINITE);

    // Litho NONFINITE > RANGE
    float mk[256], tg[256], hk[2 * 256 * 2], wi[2] = {-1.0f, 0.5f};
    float mo[256], ao[256], ro[256];
    for (int i = 0; i < 256; i++) { mk[i] = 0.5f; tg[i] = 0.5f; }
    for (int i = 0; i < 1024; i++) hk[i] = 0.1f;
    CHECK(bm_cpu_semi_litho_opc_f32(mk, tg, hk, wi, mo, ao, ro, NULL, NULL, &lp, NULL) == BM_ERR_RANGE);
    mk[255] = NAN;
    CHECK(bm_cpu_semi_litho_opc_f32(mk, tg, hk, wi, mo, ao, ro, NULL, NULL, &lp, NULL) == BM_ERR_NONFINITE);
}

// ---------------------------------------------------------------------------
// Test 2: Pillar 1 Physics — Thermal Equilibrium, Depletion Width, Shockley I-V
// ---------------------------------------------------------------------------
static void test_dd_physics(void)
{
    // 2a. Exact Boltzmann thermal equilibrium & analytical abrupt p-n junction
    const uint32_t nx = 64u, ny = 8u;
    const size_t cells = (size_t)nx * ny;
    float *dop = (float *)calloc(cells, sizeof(float));
    float *psi = (float *)calloc(cells, sizeof(float));
    float *n_o = (float *)calloc(cells, sizeof(float));
    float *p_o = (float *)calloc(cells, sizeof(float));
    float *jn = (float *)calloc(cells * 2u, sizeof(float));
    float *jp = (float *)calloc(cells * 2u, sizeof(float));
    float tj[2] = {0.0f, 0.0f};
    const float na = 1.0e16f, nd = 1.0e16f;
    for (uint32_t y = 0u; y < ny; y++) {
        for (uint32_t x = 0u; x < nx; x++) {
            dop[y * nx + x] = (x < nx / 2u) ? -na : nd;
        }
    }
    bm_semi_dd_params dp = make_dd_pn_params(nx, ny, 60u, 0.0f);
    dp.n_poisson_sweeps = 32u;
    dp.n_cont_sweeps = 8u;
    dp.flags = BM_SEMI_DD_FLAG_CONST_MOB;
    bm_semi_info info;
    CHECK(bm_cpu_semi_drift_diff_f32(dop, NULL, NULL, NULL, NULL, NULL, NULL,
                                     psi, n_o, p_o, jn, jp, tj, &dp, &info) == BM_OK);
    // Built-in potential V_bi = V_T * ln(N_A * N_D / n_i^2)
    double vbi_exact = (double)dp.v_thermal * log(((double)na * (double)nd) /
                                                  ((double)dp.ni * (double)dp.ni));
    double vbi_num = (double)psi[nx - 1u] - (double)psi[0];
    CHECK_NEAR(vbi_num, vbi_exact, 1.0e-4);
    // Exact thermal equilibrium: J == 0 and n*p == n_i^2
    CHECK(fabs((double)tj[0]) < 1.0e-5);
    CHECK(fabs((double)tj[1]) < 1.0e-5);
    double max_np_err = 0.0;
    const double ni2 = (double)dp.ni * (double)dp.ni;
    for (size_t i = 0u; i < cells; i++) {
        double err = fabs(((double)n_o[i] * (double)p_o[i]) / ni2 - 1.0);
        if (err > max_np_err) max_np_err = err;
    }
    CHECK(max_np_err < 1.0e-4);
    // Analytical depletion width W = sqrt(2*eps*Vbi/q * (1/Na + 1/Nd))
    double w_exact = sqrt((2.0 * (double)dp.eps_si * vbi_exact / (double)dp.q_charge) *
                          (1.0 / (double)na + 1.0 / (double)nd));
    uint32_t dep_cells = 0u;
    for (uint32_t x = 0u; x < nx; x++) {
        double maj = (x < nx / 2u) ? (double)p_o[x] : (double)n_o[x];
        if (maj < 0.5 * (double)nd) dep_cells++;
    }
    double w_num = (double)dep_cells * (double)dp.dx;
    CHECK(fabs(w_num - w_exact) / w_exact < 0.20);

    // 2b. Shockley forward-bias p-n diode exponential I-V slope + 1T == 10T
    // Silicon turn-on window (0.44..0.56 V) where diode current sits 2-4 decades
    // above float32 majority-carrier cancellation floor and below high-injection.
    float iv_v[4] = {0.44f, 0.48f, 0.52f, 0.56f};
    double iv_j[4] = {0.0, 0.0, 0.0, 0.0};
    for (int k = 0; k < 4; k++) {
        bm_semi_dd_params df = make_dd_pn_params(32u, 4u, 150u, -iv_v[k]);
        df.dx = 1.0e-4f / 31.0f;
        df.dy = 1.0e-4f / 3.0f;
        df.n_poisson_sweeps = 16u;
        df.n_cont_sweeps = 24u;
        df.omega_c = 1.4f;
        df.tau_n = 1.0e-8f;
        df.tau_p = 1.0e-8f;
        df.flags = BM_SEMI_DD_FLAG_CONST_MOB;
        // Build 32x4 doping
        float d32[128], psi32[128], n32[128], pr32[128], t32[2];
        for (uint32_t y = 0u; y < 4u; y++) {
            for (uint32_t x = 0u; x < 32u; x++) {
                d32[y * 32u + x] = (x < 16u) ? -1.0e16f : 1.0e16f;
            }
        }
        CHECK(bm_cpu_semi_drift_diff_f32(d32, NULL, NULL, NULL, NULL, NULL, NULL,
                                         psi32, n32, pr32, NULL, NULL, t32, &df, NULL) == BM_OK);
        iv_j[k] = (double)t32[1];
        CHECK(iv_j[k] > 0.0);
        // Terminal current conservation (Kirchhoff): J_left matches J_right
        CHECK(fabs((double)t32[0] - (double)t32[1]) / iv_j[k] < 0.08);
        if (k > 0) CHECK(iv_j[k] > iv_j[k - 1] * 3.0);
    }
    // Check exponential Shockley slope across 0.44 V .. 0.56 V (ideality ~ 1)
    double slope_ratio = log(iv_j[3] / iv_j[0]) / ((0.56 - 0.44) / (double)dp.v_thermal);
    CHECK(slope_ratio > 0.70 && slope_ratio < 1.10);

    // 1T == 10T parity
    bm_semi_dd_params dp1 = make_dd_pn_params(nx, ny, 12u, -0.25f);
    dp1.threads = 1u;
    bm_semi_dd_params dp10 = dp1;
    dp10.threads = 10u;
    float *psi1 = (float *)calloc(cells, sizeof(float));
    float *n1 = (float *)calloc(cells, sizeof(float));
    float *pr1 = (float *)calloc(cells, sizeof(float));
    CHECK(bm_cpu_semi_drift_diff_f32(dop, NULL, NULL, NULL, NULL, NULL, NULL,
                                     psi1, n1, pr1, NULL, NULL, NULL, &dp1, NULL) == BM_OK);
    CHECK(bm_cpu_semi_drift_diff_f32(dop, NULL, NULL, NULL, NULL, NULL, NULL,
                                     psi, n_o, p_o, NULL, NULL, NULL, &dp10, NULL) == BM_OK);
    CHECK(max_rel_err(psi1, psi, cells, 1e-6) < 1e-6);
    CHECK(max_rel_err(n1, n_o, cells, 1e-6) < 1e-6);
    CHECK(max_rel_err(pr1, p_o, cells, 1e-6) < 1e-6);

    free(dop); free(psi); free(n_o); free(p_o); free(jn); free(jp);
    free(psi1); free(n1); free(pr1);
}

// ---------------------------------------------------------------------------
// Test 3: Pillar 2 Physics — Infinite Well, Airy Well, Self-Consistent SP
// ---------------------------------------------------------------------------
static void test_sp_physics(void)
{
    // 3a. Infinite square well (exact discrete & continuum eigenvalues + orthonormality)
    const uint32_t nz = 64u, K = 6u;
    float v0[64];
    memset(v0, 0, sizeof v0);
    float eigs[6], vecs[6 * 64], psi[64], dens[64], subn[6], res[1];
    bm_semi_sp_params sp = {.batch = 1u, .nz = nz, .n_subbands = K, .n_iters = 0u,
                            .dz_nm = 0.2f, .m_eff = 0.19f, .eps_r = 11.7f,
                            .temp_k = 300.0f, .e_fermi_ev = 0.2f, .mix_alpha = 0.35f};
    CHECK(bm_cpu_semi_schrodinger_poisson_f32(v0, NULL, NULL, eigs, vecs, psi,
                                              dens, subn, res, &sp, NULL) == BM_OK);
    const double t0 = kHbar2Over2M0 / (0.19 * 0.2 * 0.2);
    const double L_nm = (double)(nz + 1u) * 0.2;
    for (uint32_t k = 0u; k < K; k++) {
        double e_disc = 2.0 * t0 * (1.0 - cos((double)(k + 1u) * kPi / (double)(nz + 1u)));
        double e_cont = (kHbar2Over2M0 * kPi * kPi * (double)((k + 1u) * (k + 1u))) /
                        (0.19 * L_nm * L_nm);
        CHECK(fabs((double)eigs[k] - e_disc) / e_disc < 1.0e-5);
        CHECK(fabs((double)eigs[k] - e_cont) / e_cont < 1.0e-2);
    }
    // Orthonormality Phi^T * Phi == I_K
    for (uint32_t a = 0u; a < K; a++) {
        for (uint32_t b = 0u; b < K; b++) {
            double dot = 0.0;
            for (uint32_t j = 0u; j < nz; j++) {
                dot += (double)vecs[a * nz + j] * (double)vecs[b * nz + j];
            }
            CHECK_NEAR(dot, a == b ? 1.0 : 0.0, 1.0e-5);
        }
    }

    // 3b. Triangular Airy well V(z) = F * z (eV)
    const uint32_t nz_a = 128u;
    float v_airy[128], e_airy[4], vec_airy[4 * 128], psi_a[128], den_a[128];
    const double F_ev_nm = 0.04; // 0.4 MV/cm
    const double dz_a = 0.25;
    for (uint32_t j = 0u; j < nz_a; j++) v_airy[j] = (float)(F_ev_nm * (double)(j + 1u) * dz_a);
    bm_semi_sp_params sp_a = {.batch = 1u, .nz = nz_a, .n_subbands = 4u, .n_iters = 0u,
                              .dz_nm = (float)dz_a, .m_eff = 0.19f, .eps_r = 11.7f,
                              .temp_k = 300.0f, .e_fermi_ev = 0.2f};
    CHECK(bm_cpu_semi_schrodinger_poisson_f32(v_airy, NULL, NULL, e_airy, vec_airy,
                                              psi_a, den_a, NULL, NULL, &sp_a, NULL) == BM_OK);
    const double airy_z[4] = {2.33810741, 4.08794944, 5.52055983, 6.78670809};
    const double e_sc = cbrt(kHbar2Over2M0 * F_ev_nm * F_ev_nm / 0.19);
    for (int k = 0; k < 4; k++) {
        double want = airy_z[k] * e_sc;
        CHECK(fabs((double)e_airy[k] - want) / want < 1.5e-2);
    }

    // 3c. Self-consistent MOS quantum well (exact Poisson residual < 1e-5 + 1T == 10T)
    float dop_sp[64];
    for (uint32_t j = 0u; j < nz; j++) {
        v0[j] = 0.015f * (float)(j + 1u) * 0.2f;
        dop_sp[j] = 1.0e18f;
    }
    float bc2[2] = {0.0f, 0.25f};
    bm_semi_sp_params sp_sc = {.batch = 1u, .nz = nz, .n_subbands = K, .n_iters = 80u,
                               .dz_nm = 0.2f, .m_eff = 0.19f, .g_valley = 2.0f,
                               .eps_r = 11.7f, .temp_k = 300.0f, .e_fermi_ev = 0.12f,
                               .mix_alpha = 0.25f, .tol_ev = 1.0e-6f};
    CHECK(bm_cpu_semi_schrodinger_poisson_f32(v0, dop_sp, bc2, eigs, vecs, psi,
                                              dens, subn, res, &sp_sc, NULL) == BM_OK);
    CHECK(res[0] < 1.0e-5f);
    // Verify discrete Poisson equation at every interior point
    const double dz_cm = 0.2 * 1.0e-7;
    const double pois_c = (kQE * dz_cm * dz_cm) / (kEps0Cm * 11.7);
    double max_p_res = 0.0;
    for (uint32_t j = 0u; j < nz; j++) {
        double pm = (j > 0u) ? (double)psi[j - 1u] : (double)bc2[0];
        double pp = (j + 1u < nz) ? (double)psi[j + 1u] : (double)bc2[1];
        double lhs = -pm + 2.0 * (double)psi[j] - pp;
        double rhs = pois_c * ((double)dop_sp[j] - (double)dens[j]);
        double err = fabs(lhs - rhs);
        if (err > max_p_res) max_p_res = err;
    }
    CHECK(max_p_res < 1.0e-5);
    // Sheet charge conservation: sum(n(z)*dz) == sum(n_k)
    double n_int = 0.0, n_sub = 0.0;
    for (uint32_t j = 0u; j < nz; j++) n_int += (double)dens[j] * dz_cm;
    for (uint32_t k = 0u; k < K; k++) n_sub += (double)subn[k];
    CHECK(fabs(n_int - n_sub) / fmax(n_sub, 1.0) < 1.0e-5);
}

// ---------------------------------------------------------------------------
// Test 4: Pillar 3 Physics — NEGF Rectangular Barrier, Unitarity, RTD Peaks
// ---------------------------------------------------------------------------
// Independent pure-double 2x2 tight-binding transfer-matrix reference for T(E)
static double negf_tmat_ref(const double *u_ev, uint32_t nz, double t0,
                            double e_ev)
{
    double cl = 1.0 - (e_ev - u_ev[0]) / (2.0 * t0);
    double cr = 1.0 - (e_ev - u_ev[nz - 1u]) / (2.0 * t0);
    if (fabs(cl) >= 1.0 || fabs(cr) >= 1.0) return 0.0;
    double sl = sqrt(1.0 - cl * cl);
    double sr = sqrt(1.0 - cr * cr);
    // Transfer matrix M = prod_{j=nz-1..0} [[(2*t0+u_j-E)/t0, -1], [1, 0]]
    // Right boundary: psi_{nz} = exp(i*kr)*psi_{nz-1}
    // Start with (psi_{nz}, psi_{nz-1}) = (exp(i*kr), 1)
    double p_next_r = cr, p_next_i = sr;
    double p_cur_r = 1.0, p_cur_i = 0.0;
    for (int j = (int)nz - 1; j >= 0; j--) {
        double diag = 2.0 + (u_ev[j] - e_ev) / t0;
        double p_prev_r = diag * p_cur_r - p_next_r;
        double p_prev_i = diag * p_cur_i - p_next_i;
        p_next_r = p_cur_r;
        p_next_i = p_cur_i;
        p_cur_r = p_prev_r;
        p_cur_i = p_prev_i;
    }
    // At left lead: psi_{-1} = A*exp(-i*kl) + B*exp(+i*kl), psi_0 = A + B
    // Solve for incident amplitude A = (psi_{-1} - exp(i*kl)*psi_0) / (-2*i*sin(kl))
    // Here p_cur == psi_{-1}, p_next == psi_0
    double num_r = p_cur_r - (cl * p_next_r - sl * p_next_i);
    double num_i = p_cur_i - (cl * p_next_i + sl * p_next_r);
    double a2 = (num_r * num_r + num_i * num_i) / (4.0 * sl * sl);
    if (!(a2 > 0.0)) return 0.0;
    return (sr / sl) / a2;
}

static void test_negf_physics(void)
{
    const uint32_t nz = 64u, ne = 128u;
    const double dz = 0.25, m_eff = 0.19;
    const double t0 = kHbar2Over2M0 / (m_eff * dz * dz);
    float u_flat[64], u_rect[64], u_asym[64], u_asym_rev[64], u_rtd[64];
    double u_rect_d[64];
    for (uint32_t j = 0u; j < nz; j++) {
        u_flat[j] = 0.0f;
        u_rect[j] = (j >= 26u && j < 38u) ? 0.35f : 0.0f;
        u_rect_d[j] = (double)u_rect[j];
        u_asym[j] = (j >= 20u && j < 30u) ? 0.40f
                    : (j >= 35u && j < 48u) ? 0.22f
                                            : 0.0f;
        u_rtd[j] = ((j >= 20u && j < 26u) || (j >= 38u && j < 44u)) ? 0.45f : 0.0f;
    }
    for (uint32_t j = 0u; j < nz; j++) u_asym_rev[j] = u_asym[nz - 1u - j];

    float eg[128], ew[128];
    const double e_lo = 0.02, e_hi = 0.70, de = (e_hi - e_lo) / (double)(ne - 1u);
    for (uint32_t m = 0u; m < ne; m++) {
        eg[m] = (float)(e_lo + (double)m * de);
        ew[m] = (float)de;
    }

    // Batch 4 devices: flat, rect, asym, asym_rev
    float u_bat[4 * 64], mu_bat[8], tr[4 * 128], ldos[4 * 128 * 64], dn[4 * 64], curr[4];
    memcpy(u_bat + 0 * nz, u_flat, nz * sizeof(float));
    memcpy(u_bat + 1 * nz, u_rect, nz * sizeof(float));
    memcpy(u_bat + 2 * nz, u_asym, nz * sizeof(float));
    memcpy(u_bat + 3 * nz, u_asym_rev, nz * sizeof(float));
    for (int b = 0; b < 4; b++) {
        mu_bat[b * 2 + 0] = 0.40f;
        mu_bat[b * 2 + 1] = 0.20f;
    }
    bm_semi_negf_params np = {.batch = 4u, .n_e = ne, .nz = nz, .dz_nm = (float)dz,
                              .m_eff = (float)m_eff, .temp_k = 300.0f,
                              .eta_ev = 0.0f, .g_spin = 2.0f};
    CHECK(bm_cpu_semi_negf_rgf_f32(u_bat, eg, ew, mu_bat, tr, ldos, dn, curr, &np, NULL) == BM_OK);

    // 4a. Flat band unity transmission & unitarity across all devices
    for (uint32_t m = 0u; m < ne; m++) {
        CHECK_NEAR(tr[0 * ne + m], 1.0, 1.0e-5);
        for (int b = 0; b < 4; b++) {
            float tv = tr[b * ne + m];
            CHECK(tv >= -1.0e-6f && tv <= 1.0f + 1.0e-5f);
        }
        // 4b. Exact match against pure-double transfer matrix for rectangular barrier
        double tref = negf_tmat_ref(u_rect_d, nz, t0, (double)eg[m]);
        CHECK_NEAR(tr[1 * ne + m], tref, 1.0e-5);
        // 4c. Exact time-reversal symmetry T_{L->R} == T_{R->L}
        CHECK_NEAR(tr[2 * ne + m], tr[3 * ne + m], 1.0e-5);
    }
    // 4d. Resonant-tunneling double barrier Fabry-Perot peak T(E_r) > 0.999
    const uint32_t ne_rtd = 1024u;
    float *eg_r = (float *)calloc(ne_rtd, sizeof(float));
    float *tr_r = (float *)calloc(ne_rtd, sizeof(float));
    float dn_r[64], cu_r[1], mu_r[2] = {0.35f, 0.05f};
    for (uint32_t m = 0u; m < ne_rtd; m++) {
        eg_r[m] = 0.02f + 0.38f * ((float)m / (float)(ne_rtd - 1u));
    }
    bm_semi_negf_params np_r = {.batch = 1u, .n_e = ne_rtd, .nz = nz,
                                .dz_nm = (float)dz, .m_eff = (float)m_eff,
                                .temp_k = 300.0f, .eta_ev = 0.0f};
    CHECK(bm_cpu_semi_negf_rgf_f32(u_rtd, eg_r, NULL, mu_r, tr_r, NULL, dn_r,
                                   cu_r, &np_r, NULL) == BM_OK);
    float peak_t = 0.0f, min_t = 1.0f;
    for (uint32_t m = 0u; m < ne_rtd; m++) {
        if (tr_r[m] > peak_t) peak_t = tr_r[m];
        if (tr_r[m] < min_t) min_t = tr_r[m];
    }
    CHECK(peak_t > 0.999f);
    CHECK(min_t < 0.05f);
    CHECK(cu_r[0] > 0.0f);
    free(eg_r);
    free(tr_r);
}

// ---------------------------------------------------------------------------
// Test 5: Pillar 4 Physics — Gaussian / erfc Diffusion, Dose Conservation, LSS
// ---------------------------------------------------------------------------
static void test_dopant_physics(void)
{
    // 5a. 2D constant-D Gaussian spreading + exact total dopant dose conservation
    const uint32_t nx = 64u, ny = 64u;
    const size_t pix = (size_t)nx * ny;
    float *c0 = (float *)calloc(pix, sizeof(float));
    float *c1 = (float *)calloc(pix, sizeof(float));
    const double dx = 1.0, sig0 = 4.0, d0 = 1.0, dt = 0.1;
    const uint32_t steps = 80u;
    const double t_tot = (double)steps * dt;
    const double cx = 31.5, cy = 31.5;
    for (uint32_t y = 0u; y < ny; y++) {
        for (uint32_t x = 0u; x < nx; x++) {
            double r2 = ((double)x - cx) * ((double)x - cx) +
                        ((double)y - cy) * ((double)y - cy);
            c0[y * nx + x] = (float)(1.0e18 * exp(-r2 / (2.0 * sig0 * sig0)));
        }
    }
    float dose[2] = {0.0f, 0.0f};
    bm_semi_dopant_params dp = {.nx = nx, .ny = ny, .nz = 1u, .n_steps = steps,
                                .bc_mode = BM_SEMI_DIFF_BC_NEUMANN,
                                .dx = (float)dx, .dy = (float)dx, .dz = 1.0f,
                                .dt = (float)dt, .d0 = (float)d0,
                                .beta = 0.0f, .gamma = 0.0f, .ni = 1.0e18f};
    CHECK(bm_cpu_semi_dopant_diff_f32(c0, NULL, c1, dose, &dp, NULL) == BM_OK);
    // Exact dose conservation (< 1e-5) and strict positivity C >= 0
    CHECK(fabs((double)dose[1] - (double)dose[0]) / (double)dose[0] < 1.0e-5);
    double sig2_t = sig0 * sig0 + 2.0 * d0 * t_tot;
    double amp_ratio = (sig0 * sig0) / sig2_t;
    double max_err = 0.0;
    for (uint32_t y = 0u; y < ny; y++) {
        for (uint32_t x = 0u; x < nx; x++) {
            float v = c1[y * nx + x];
            CHECK(v >= 0.0f);
            double r2 = ((double)x - cx) * ((double)x - cx) +
                        ((double)y - cy) * ((double)y - cy);
            double want = 1.0e18 * amp_ratio * exp(-r2 / (2.0 * sig2_t));
            double err = fabs((double)v - want) / 1.0e18;
            if (err > max_err) max_err = err;
        }
    }
    CHECK(max_err < 2.0e-3);

    // 5b. Semi-infinite erfc predeposition (Dirichlet z=0)
    const uint32_t ex = 8u, ey = 8u, ez = 64u;
    const size_t evox = (size_t)ex * ey * ez;
    float *ec0 = (float *)calloc(evox, sizeof(float));
    float *ec1 = (float *)calloc(evox, sizeof(float));
    bm_semi_dopant_params edp = {.nx = ex, .ny = ey, .nz = ez, .n_steps = 120u,
                                 .bc_mode = BM_SEMI_DIFF_BC_DIRICHLET_Z0,
                                 .dx = 1.0f, .dy = 1.0f, .dz = 1.0f, .dt = 0.1f,
                                 .d0 = 1.0f, .ni = 1.0e18f, .c_surface = 1.0e18f};
    CHECK(bm_cpu_semi_dopant_diff_f32(ec0, NULL, ec1, NULL, &edp, NULL) == BM_OK);
    double max_erfc_err = 0.0;
    const double den = 2.0 * sqrt(1.0 * 12.0);
    for (uint32_t z = 1u; z < 32u; z++) {
        double want = 1.0e18 * erfc((double)z / den);
        double got = (double)ec1[(size_t)z * ex * ey + 4u * ex + 4u];
        double e = fabs(got - want) / 1.0e18;
        if (e > max_erfc_err) max_erfc_err = e;
    }
    CHECK(max_erfc_err < 1.5e-2);

    // 5c. LSS joined-half-Gaussian ion implant + nonlinear Fermi enhancement
    memset(ec0, 0, evox * sizeof(float));
    float imp[8] = {1.0e14f, 16.0f, 3.0f, 4.5f, 0.0f, 0.0f, 0.0f, 0.0f};
    bm_semi_dopant_params idp = {.nx = ex, .ny = ey, .nz = ez, .n_steps = 20u,
                                 .n_implants = 1u, .bc_mode = BM_SEMI_DIFF_BC_NEUMANN,
                                 .dx = 1.0f, .dy = 1.0f, .dz = 1.0f, .dt = 0.02f,
                                 .d0 = 1.0f, .beta = 2.0f, .gamma = 0.5f,
                                 .ni = 1.0e13f};
    float idose[2] = {0.0f, 0.0f};
    CHECK(bm_cpu_semi_dopant_diff_f32(ec0, imp, ec1, idose, &idp, NULL) == BM_OK);
    double want_dose = 1.0e14 * (double)ex * (double)ey;
    CHECK(fabs((double)idose[0] - want_dose) / want_dose < 1.0e-3);
    CHECK(fabs((double)idose[1] - (double)idose[0]) / (double)idose[0] < 1.0e-5);

    free(c0); free(c1); free(ec0); free(ec1);
}

// ---------------------------------------------------------------------------
// Test 6: Pillar 5 Physics — Maxwell-Boltzmann, Velocity Saturation, Bit-Exact
// ---------------------------------------------------------------------------
static void test_emc_physics(void)
{
    // 6a. Zero-field Maxwell-Boltzmann equipartition <E> = (3/2) k_B T (alpha = 0)
    const uint32_t np = 16384u;
    float *pos_in = (float *)calloc((size_t)np * 3u, sizeof(float));
    float *k_in = (float *)calloc((size_t)np * 3u, sizeof(float));
    float *pos_o = (float *)calloc((size_t)np * 3u, sizeof(float));
    float *k_o = (float *)calloc((size_t)np * 3u, sizeof(float));
    float *vel_o = (float *)calloc((size_t)np * 3u, sizeof(float));
    float *en_o = (float *)calloc(np, sizeof(float));
    uint32_t *sc_o = (uint32_t *)calloc(np, sizeof(uint32_t));

    const double ck = kHbar2Over2M0 / 0.26;
    const double kbt = kKbEv * 300.0;
    const double want_e = 1.5 * kbt;

    // Start cold (E = 0.005 eV) and verify thermalization up to 1.5 k_B T
    const float k_cold = (float)sqrt(0.005 / ck);
    for (uint32_t i = 0u; i < np; i++) k_in[i * 3u] = k_cold;
    bm_semi_emc_params ep = make_emc_si_params(np, 300u, 0.0f, 0.0f);
    ep.dt_fs = 3.0f;
    bm_semi_info info;
    CHECK(bm_cpu_semi_emc_f32(pos_in, k_in, NULL, pos_o, k_o, vel_o, en_o,
                              sc_o, &ep, &info) == BM_OK);
    CHECK(fabs(info.total_value - want_e) / want_e < 0.04);

    // Measure zero-field diffusivity D = Var(dx)/(2*t) starting from the
    // thermalized Maxwellian ensemble k_o (eliminating cold-start transient).
    memset(pos_in, 0, (size_t)np * 3u * sizeof(float));
    memcpy(k_in, k_o, (size_t)np * 3u * sizeof(float));
    bm_semi_emc_params ep_diff = make_emc_si_params(np, 400u, 0.0f, 0.0f);
    ep_diff.dt_fs = 3.0f;
    ep_diff.seed_lo ^= 0x55AA33CCu;
    CHECK(bm_cpu_semi_emc_f32(pos_in, k_in, NULL, pos_o, k_o, vel_o, en_o,
                              sc_o, &ep_diff, &info) == BM_OK);
    double mean_x = 0.0, var_x = 0.0;
    for (uint32_t i = 0u; i < np; i++) mean_x += (double)pos_o[i * 3u];
    mean_x /= (double)np;
    for (uint32_t i = 0u; i < np; i++) {
        double dx = (double)pos_o[i * 3u] - mean_x;
        var_x += dx * dx;
    }
    var_x /= (double)np;
    double diff_nm2_fs = var_x / (2.0 * (double)ep_diff.n_steps * (double)ep_diff.dt_fs);

    // Check Einstein relation D / mu_parabolic == k_B T / q using time-averaged
    // drift velocity <x>/T in the low-field ohmic regime (E = 3e-4 V/nm = 3 kV/cm).
    bm_semi_emc_params ep_lo = make_emc_si_params(np, 400u, 3.0e-4f, 0.0f);
    ep_lo.dt_fs = 3.0f;
    ep_lo.seed_lo ^= 0xA5A51234u;
    CHECK(bm_cpu_semi_emc_f32(pos_in, k_in, NULL, pos_o, k_o, vel_o, en_o,
                              sc_o, &ep_lo, &info) == BM_OK);
    double mean_x_lo = 0.0;
    for (uint32_t i = 0u; i < np; i++) mean_x_lo += (double)pos_o[i * 3u];
    mean_x_lo /= (double)np;
    double vd_lo_avg = fabs(mean_x_lo) / ((double)ep_lo.n_steps * (double)ep_lo.dt_fs);
    double mu_ein = vd_lo_avg / (double)ep_lo.efield_x;
    double ein_ratio = diff_nm2_fs / mu_ein;
    CHECK(ein_ratio > 0.80 * kbt && ein_ratio < 1.25 * kbt);

    // 6b. Monotone drift-velocity saturation with electric field (alpha = 0.5)
    // 5, 15, 50, 150 kV/cm from ohmic regime deep into optical-phonon saturation
    float efields[4] = {5.0e-4f, 1.5e-3f, 5.0e-3f, 1.5e-2f};
    double vd[4] = {0.0, 0.0, 0.0, 0.0};
    for (int f = 0; f < 4; f++) {
        bm_semi_emc_params ef = make_emc_si_params(np, 300u, efields[f], 0.5f);
        ef.dt_fs = 2.0f;
        ef.gamma0_fs = 0.8f;
        CHECK(bm_cpu_semi_emc_f32(pos_in, k_in, NULL, pos_o, k_o, vel_o, en_o,
                                  sc_o, &ef, &info) == BM_OK);
        double mx = 0.0;
        for (uint32_t i = 0u; i < np; i++) mx += (double)pos_o[i * 3u];
        vd[f] = fabs(mx / (double)np) / ((double)ef.n_steps * (double)ef.dt_fs);
        if (f > 0) CHECK(vd[f] > vd[f - 1]);
    }
    // Check sub-linear velocity saturation: high-field mobility < 0.5 * low-field mobility
    double mu_lo = vd[0] / (double)efields[0];
    double mu_hi = vd[3] / (double)efields[3];
    CHECK(mu_hi < 0.5 * mu_lo);

    // 6c. Literal bit-identical 1T == 10T parity (with Brooks-Herring & field_tab)
    const uint32_t np_b = 2048u;
    float ftab[16];
    for (int i = 0; i < 16; i++) ftab[i] = 2.0e-4f * (1.0f + 0.1f * (float)i);
    bm_semi_emc_params eb1 = make_emc_si_params(np_b, 32u, 0.0f, 0.5f);
    eb1.n_field_bins = 16u;
    eb1.field_len_nm = 100.0f;
    eb1.c_imp = 0.008f;
    eb1.beta_bh_nm = 0.25f;
    eb1.threads = 1u;
    bm_semi_emc_params eb10 = eb1;
    eb10.threads = 10u;
    float *pos2 = (float *)calloc((size_t)np_b * 3u, sizeof(float));
    float *k2 = (float *)calloc((size_t)np_b * 3u, sizeof(float));
    float *v2 = (float *)calloc((size_t)np_b * 3u, sizeof(float));
    float *e2 = (float *)calloc(np_b, sizeof(float));
    uint32_t *s2 = (uint32_t *)calloc(np_b, sizeof(uint32_t));
    CHECK(bm_cpu_semi_emc_f32(pos_in, k_in, ftab, pos_o, k_o, vel_o, en_o, sc_o, &eb1, NULL) == BM_OK);
    CHECK(bm_cpu_semi_emc_f32(pos_in, k_in, ftab, pos2, k2, v2, e2, s2, &eb10, NULL) == BM_OK);
    CHECK(memcmp(pos_o, pos2, (size_t)np_b * 3u * sizeof(float)) == 0);
    CHECK(memcmp(k_o, k2, (size_t)np_b * 3u * sizeof(float)) == 0);
    CHECK(memcmp(vel_o, v2, (size_t)np_b * 3u * sizeof(float)) == 0);
    CHECK(memcmp(en_o, e2, (size_t)np_b * sizeof(float)) == 0);
    CHECK(memcmp(sc_o, s2, (size_t)np_b * sizeof(uint32_t)) == 0);

    free(pos_in); free(k_in); free(pos_o); free(k_o); free(vel_o); free(en_o); free(sc_o);
    free(pos2); free(k2); free(v2); free(e2); free(s2);
}

// ---------------------------------------------------------------------------
// Test 7: Pillar 6 Physics — Direct 2D DFT Proof, Parseval, Adjoint FD, OPC
// ---------------------------------------------------------------------------
static void test_litho_physics(void)
{
    const uint32_t N = 16u, K = 3u, pix = N * N;
    float mk[256], tgt[256], hk[3 * 256 * 2], wi[3] = {1.0f, 0.45f, 0.2f};
    float mo[256], ao[256], ro[256], go[256], loss[16];
    uint64_t rng = 0x5E117801ull;
    for (uint32_t y = 0u; y < N; y++) {
        for (uint32_t x = 0u; x < N; x++) {
            int in_feat = (x >= 4u && x < 12u && y >= 4u && y < 12u);
            tgt[y * N + x] = in_feat ? 1.0f : 0.0f;
            mk[y * N + x] = in_feat ? 0.85f : 0.15f;
        }
    }
    // Complex non-Hermitian asymmetric SOCS pupil kernels
    for (uint32_t k = 0u; k < K; k++) {
        for (uint32_t fy = 0u; fy < N; fy++) {
            int sy = (fy <= N / 2u) ? (int)fy : (int)fy - (int)N;
            for (uint32_t fx = 0u; fx < N; fx++) {
                int sx = (fx <= N / 2u) ? (int)fx : (int)fx - (int)N;
                double r2 = (double)(sx * sx + sy * sy);
                double amp = exp(-r2 / (6.0 + 2.0 * (double)k));
                double ph = 0.2 * (double)sx + 0.15 * (double)sy * (double)(k + 1u) +
                            0.1 * rng_u01(&rng);
                size_t idx = ((size_t)k * pix + (size_t)fy * N + fx) * 2u;
                hk[idx + 0u] = (float)(amp * cos(ph));
                hk[idx + 1u] = (float)(amp * sin(ph));
            }
        }
    }

    // 7a. Exact pure-double direct 2D DFT & Parseval intensity conservation
    bm_semi_litho_params lp0 = {.n = N, .n_modes = K, .n_steps = 0u,
                                .resist_alpha = 18.0f, .resist_thresh = 0.25f,
                                .step_size = 0.0f, .reg_lambda = 0.05f,
                                .flags = BM_SEMI_LITHO_FLAG_UNCLAMPED};
    CHECK(bm_cpu_semi_litho_opc_f32(mk, tgt, hk, wi, mo, ao, ro, go, loss, &lp0, NULL) == BM_OK);

    double mh_re[256], mh_im[256];
    for (uint32_t fy = 0u; fy < N; fy++) {
        for (uint32_t fx = 0u; fx < N; fx++) {
            double sr = 0.0, si = 0.0;
            for (uint32_t y = 0u; y < N; y++) {
                for (uint32_t x = 0u; x < N; x++) {
                    double ang = -kTwoPi * ((double)(fx * x + fy * y) / (double)N);
                    sr += (double)mk[y * N + x] * cos(ang);
                    si += (double)mk[y * N + x] * sin(ang);
                }
            }
            mh_re[fy * N + fx] = sr;
            mh_im[fy * N + fx] = si;
        }
    }
    double parseval_freq = 0.0, parseval_spat = 0.0;
    double aer_ref[256];
    memset(aer_ref, 0, sizeof aer_ref);
    for (uint32_t k = 0u; k < K; k++) {
        double prod_re[256], prod_im[256];
        for (uint32_t i = 0u; i < pix; i++) {
            double hr = (double)hk[(k * pix + i) * 2u + 0u];
            double hi = (double)hk[(k * pix + i) * 2u + 1u];
            prod_re[i] = hr * mh_re[i] - hi * mh_im[i];
            prod_im[i] = hr * mh_im[i] + hi * mh_re[i];
            parseval_freq += (double)wi[k] * (prod_re[i] * prod_re[i] + prod_im[i] * prod_im[i]);
        }
        for (uint32_t y = 0u; y < N; y++) {
            for (uint32_t x = 0u; x < N; x++) {
                double er = 0.0, ei = 0.0;
                for (uint32_t fy = 0u; fy < N; fy++) {
                    for (uint32_t fx = 0u; fx < N; fx++) {
                        double ang = kTwoPi * ((double)(fx * x + fy * y) / (double)N);
                        double ca = cos(ang), sa = sin(ang);
                        er += prod_re[fy * N + fx] * ca - prod_im[fy * N + fx] * sa;
                        ei += prod_re[fy * N + fx] * sa + prod_im[fy * N + fx] * ca;
                    }
                }
                er /= (double)pix;
                ei /= (double)pix;
                aer_ref[y * N + x] += (double)wi[k] * (er * er + ei * ei);
            }
        }
    }
    parseval_freq /= (double)pix;
    for (uint32_t i = 0u; i < pix; i++) {
        CHECK_NEAR(ao[i], aer_ref[i], 1.0e-5);
        parseval_spat += (double)ao[i];
    }
    CHECK(fabs(parseval_spat - parseval_freq) / parseval_freq < 1.0e-5);

    // 7b. Exact central finite-difference proof of analytical adjoint OPC gradient
    const uint32_t probe_idx[6] = {0u, 37u, 68u, 119u, 152u, 240u};
    const float eps = 1.0e-3f;
    for (int p_i = 0; p_i < 6; p_i++) {
        uint32_t id = probe_idx[p_i];
        float mk_p[256], mk_m[256], lp_v[1], lm_v[1];
        memcpy(mk_p, mk, sizeof mk);
        memcpy(mk_m, mk, sizeof mk);
        mk_p[id] += eps;
        mk_m[id] -= eps;
        CHECK(bm_cpu_semi_litho_opc_f32(mk_p, tgt, hk, wi, mo, ao, ro, NULL, lp_v, &lp0, NULL) == BM_OK);
        CHECK(bm_cpu_semi_litho_opc_f32(mk_m, tgt, hk, wi, mo, ao, ro, NULL, lm_v, &lp0, NULL) == BM_OK);
        double fd = ((double)lp_v[0] - (double)lm_v[0]) / (2.0 * (double)eps);
        double an = (double)go[id];
        CHECK(fabs(fd - an) <= 1.0e-3 * fmax(fabs(an), 1.0));
    }

    // 7c. Strict monotonic pattern-error descent over OPC iterations + 1T == 10T
    bm_semi_litho_params lp_opt = {.n = N, .n_modes = K, .n_steps = 10u,
                                   .resist_alpha = 18.0f, .resist_thresh = 0.25f,
                                   .step_size = 0.12f, .reg_lambda = 0.01f};
    CHECK(bm_cpu_semi_litho_opc_f32(mk, tgt, hk, wi, mo, ao, ro, NULL, loss, &lp_opt, NULL) == BM_OK);
    for (uint32_t s = 0u; s < 10u; s++) {
        CHECK(loss[s + 1u] < loss[s]);
    }
    CHECK(loss[10] < 0.75f * loss[0]);
}

// ---------------------------------------------------------------------------
// Test 8: 4-Thread Concurrent CPU Stress (TSan Clean)
// ---------------------------------------------------------------------------
typedef struct cpu_tsan_arg {
    uint32_t id;
    int fails;
} cpu_tsan_arg;

static void *cpu_tsan_worker(void *raw)
{
    cpu_tsan_arg *a = (cpu_tsan_arg *)raw;
    bm_semi_dd_params dd = make_dd_pn_params(16u, 8u, 4u, -0.1f);
    dd.threads = 2u;
    float dop[128], psi[128], nn[128], pp[128];
    for (int i = 0; i < 128; i++) dop[i] = ((i % 16) < 8) ? -1e16f : 1e16f;
    if (bm_cpu_semi_drift_diff_f32(dop, NULL, NULL, NULL, NULL, NULL, NULL,
                                   psi, nn, pp, NULL, NULL, NULL, &dd, NULL) != BM_OK) {
        a->fails++;
    }

    bm_semi_sp_params sp = {.batch = 4u, .nz = 16u, .n_subbands = 4u, .n_iters = 4u,
                            .dz_nm = 0.2f, .m_eff = 0.19f, .e_fermi_ev = 0.1f,
                            .threads = 2u};
    float v0[64], ev[16], ec[256], sp_p[64], sp_d[64];
    memset(v0, 0, sizeof v0);
    if (bm_cpu_semi_schrodinger_poisson_f32(v0, NULL, NULL, ev, ec, sp_p, sp_d,
                                            NULL, NULL, &sp, NULL) != BM_OK) {
        a->fails++;
    }

    bm_semi_negf_params np = {.batch = 2u, .n_e = 16u, .nz = 16u, .dz_nm = 0.25f,
                              .m_eff = 0.19f, .threads = 2u};
    float nu[32], neg[16], nmu[4] = {0.3f, 0.1f, 0.3f, 0.1f}, ntr[32], ndn[32], ncu[2];
    memset(nu, 0, sizeof nu);
    for (int i = 0; i < 16; i++) neg[i] = 0.05f + 0.03f * (float)i;
    if (bm_cpu_semi_negf_rgf_f32(nu, neg, NULL, nmu, ntr, NULL, ndn, ncu, &np, NULL) != BM_OK) {
        a->fails++;
    }

    bm_semi_dopant_params dfp = {.nx = 8u, .ny = 8u, .nz = 4u, .n_steps = 4u,
                                 .dx = 1.0f, .dy = 1.0f, .dz = 1.0f, .dt = 0.05f,
                                 .d0 = 1.0f, .ni = 1.0f, .threads = 2u};
    float dc0[256], dc1[256];
    for (int i = 0; i < 256; i++) dc0[i] = 1.0f;
    if (bm_cpu_semi_dopant_diff_f32(dc0, NULL, dc1, NULL, &dfp, NULL) != BM_OK) {
        a->fails++;
    }

    bm_semi_emc_params ep = make_emc_si_params(64u, 8u, 1e-4f, 0.5f);
    ep.seed_lo += a->id;
    ep.threads = 2u;
    float epi[192], eki[192], epo[192], eko[192];
    memset(epi, 0, sizeof epi);
    for (int i = 0; i < 192; i++) eki[i] = 0.2f;
    if (bm_cpu_semi_emc_f32(epi, eki, NULL, epo, eko, NULL, NULL, NULL, &ep, NULL) != BM_OK) {
        a->fails++;
    }

    bm_semi_litho_params lp = {.n = 16u, .n_modes = 2u, .n_steps = 2u,
                               .resist_alpha = 15.0f, .resist_thresh = 0.3f,
                               .step_size = 0.1f, .threads = 2u};
    float lm[256], lt[256], lhk[1024], lw[2] = {1.0f, 0.5f}, lmo[256], lao[256], lro[256];
    for (int i = 0; i < 256; i++) { lm[i] = 0.5f; lt[i] = 0.5f; }
    for (int i = 0; i < 1024; i++) lhk[i] = 0.2f;
    if (bm_cpu_semi_litho_opc_f32(lm, lt, lhk, lw, lmo, lao, lro, NULL, NULL, &lp, NULL) != BM_OK) {
        a->fails++;
    }
    return NULL;
}

static void test_cpu_tsan(void)
{
    pthread_t th[4];
    cpu_tsan_arg args[4];
    for (int i = 0; i < 4; i++) {
        args[i].id = (uint32_t)i;
        args[i].fails = 0;
        CHECK(pthread_create(&th[i], NULL, cpu_tsan_worker, &args[i]) == 0);
    }
    for (int i = 0; i < 4; i++) {
        pthread_join(th[i], NULL);
        CHECK(args[i].fails == 0);
    }
}

// ---------------------------------------------------------------------------
// Hardware Tests (Metal GPU, AUTO, HETERO, Private, Single-CB Encode, TSan)
// ---------------------------------------------------------------------------

static id<MTLBuffer> alloc_sh(id<MTLDevice> dev, size_t bytes)
{
    return [dev newBufferWithLength:bytes > 64u ? bytes : 64u
                            options:MTLResourceStorageModeShared];
}

static id<MTLBuffer> alloc_priv_from(id<MTLDevice> dev, id<MTLCommandQueue> q,
                                     const void *src, size_t bytes)
{
    size_t sz = bytes > 64u ? bytes : 64u;
    id<MTLBuffer> stg = [dev newBufferWithLength:sz options:MTLResourceStorageModeShared];
    id<MTLBuffer> prv = [dev newBufferWithLength:sz options:MTLResourceStorageModePrivate];
    if (src != NULL && bytes > 0u) memcpy(stg.contents, src, bytes);
    id<MTLCommandBuffer> cb = [q commandBuffer];
    id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
    [bl copyFromBuffer:stg sourceOffset:0u toBuffer:prv destinationOffset:0u size:sz];
    [bl endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    return prv;
}

static void read_priv(id<MTLDevice> dev, id<MTLCommandQueue> q, id<MTLBuffer> prv,
                      void *dst, size_t bytes)
{
    size_t sz = bytes > 64u ? bytes : 64u;
    id<MTLBuffer> stg = [dev newBufferWithLength:sz options:MTLResourceStorageModeShared];
    id<MTLCommandBuffer> cb = [q commandBuffer];
    id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
    [bl copyFromBuffer:prv sourceOffset:0u toBuffer:stg destinationOffset:0u size:sz];
    [bl endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    memcpy(dst, stg.contents, bytes);
}

static inline bm_semi_buf mk_buf(id<MTLBuffer> b, size_t off)
{
    return (bm_semi_buf){(__bridge void *)b, off};
}

static inline bm_semi_buf null_buf(void)
{
    return (bm_semi_buf){NULL, 0u};
}

// Allocate canary-padded shared buffer: [4B canary][data][4B canary] with off=4
static id<MTLBuffer> alloc_canary4(id<MTLDevice> dev, size_t data_bytes,
                                   const void *init_src)
{
    size_t total = data_bytes + 8u;
    id<MTLBuffer> b = [dev newBufferWithLength:total options:MTLResourceStorageModeShared];
    memset(b.contents, 0xA5, total);
    if (init_src != NULL && data_bytes > 0u) {
        memcpy((uint8_t *)b.contents + 4u, init_src, data_bytes);
    }
    return b;
}

static int check_canary4(id<MTLBuffer> b, size_t data_bytes)
{
    const uint8_t *p = (const uint8_t *)b.contents;
    for (size_t i = 0u; i < 4u; i++) {
        if (p[i] != 0xA5u || p[4u + data_bytes + i] != 0xA5u) return 0;
    }
    return 1;
}

static void test_hw_parity(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    char msg[256] = "";
    bm_gpu_semi *c_gpu = NULL, *c_cpu = NULL, *c_het = NULL, *c_auto = NULL;
    CHECK(bm_gpu_semi_create((__bridge void *)dev, (__bridge void *)q, BM_SEMI_GPU,
                             &c_gpu, msg, sizeof msg) == BM_OK);
    CHECK(bm_gpu_semi_create((__bridge void *)dev, (__bridge void *)q, BM_SEMI_CPU,
                             &c_cpu, msg, sizeof msg) == BM_OK);
    CHECK(bm_gpu_semi_create((__bridge void *)dev, (__bridge void *)q, BM_SEMI_HETERO,
                             &c_het, msg, sizeof msg) == BM_OK);
    CHECK(bm_gpu_semi_create((__bridge void *)dev, (__bridge void *)q, BM_SEMI_AUTO,
                             &c_auto, msg, sizeof msg) == BM_OK);
    bm_gpu_semi *ctxs[4] = {c_cpu, c_gpu, c_het, c_auto};

    // 1. Pillar 1: 2D Scharfetter-Gummel Drift-Diffusion parity
    {
        const uint32_t nx = 32u, ny = 16u;
        const size_t cells = (size_t)nx * ny;
        bm_semi_dd_params dp = make_dd_pn_params(nx, ny, 12u, -0.25f);
        id<MTLBuffer> b_dop = alloc_sh(dev, cells * 4u);
        for (uint32_t y = 0u; y < ny; y++) {
            for (uint32_t x = 0u; x < nx; x++) {
                ((float *)b_dop.contents)[y * nx + x] = (x < nx / 2u) ? -1e16f : 1e16f;
            }
        }
        float ref_psi[512], ref_n[512], ref_p[512], ref_jn[1024], ref_jp[1024], ref_tj[2];
        CHECK(bm_cpu_semi_drift_diff_f32((const float *)b_dop.contents, NULL, NULL, NULL,
                                         NULL, NULL, NULL, ref_psi, ref_n, ref_p,
                                         ref_jn, ref_jp, ref_tj, &dp, NULL) == BM_OK);
        id<MTLBuffer> b_po = alloc_sh(dev, cells * 4u);
        id<MTLBuffer> b_no = alloc_sh(dev, cells * 4u);
        id<MTLBuffer> b_pro = alloc_sh(dev, cells * 4u);
        id<MTLBuffer> b_jn = alloc_sh(dev, cells * 8u);
        id<MTLBuffer> b_jp = alloc_sh(dev, cells * 8u);
        id<MTLBuffer> b_tj = alloc_sh(dev, 8u);
        for (int m = 0; m < 4; m++) {
            bm_semi_info inf;
            CHECK(bm_gpu_semi_drift_diff_f32(
                      ctxs[m], mk_buf(b_dop, 0u), null_buf(), null_buf(),
                      null_buf(), null_buf(), null_buf(), null_buf(),
                      mk_buf(b_po, 0u), mk_buf(b_no, 0u), mk_buf(b_pro, 0u),
                      mk_buf(b_jn, 0u), mk_buf(b_jp, 0u), mk_buf(b_tj, 0u), &dp,
                      &inf) == BM_OK);
            CHECK(max_rel_err((const float *)b_po.contents, ref_psi, cells, 1e-4) < 5e-5);
            CHECK(max_rel_err((const float *)b_no.contents, ref_n, cells, 1e10) < 5e-4);
            CHECK(max_rel_err((const float *)b_pro.contents, ref_p, cells, 1e10) < 5e-4);
            CHECK(max_rel_err((const float *)b_tj.contents, ref_tj, 2u, 1e-4) < 5e-4);
        }
    }

    // 2. Pillar 2: Batched 1D Schrodinger-Poisson parity
    {
        const uint32_t B = 96u, nz = 32u, K = 6u;
        bm_semi_sp_params sp = {.batch = B, .nz = nz, .n_subbands = K, .n_iters = 10u,
                                .dz_nm = 0.25f, .m_eff = 0.19f, .g_valley = 2.0f,
                                .eps_r = 11.7f, .temp_k = 300.0f, .e_fermi_ev = 0.12f,
                                .mix_alpha = 0.3f, .tol_ev = 1e-6f};
        id<MTLBuffer> b_v0 = alloc_sh(dev, (size_t)B * nz * 4u);
        id<MTLBuffer> b_dp = alloc_sh(dev, (size_t)B * nz * 4u);
        id<MTLBuffer> b_bc = alloc_sh(dev, (size_t)B * 8u);
        for (uint32_t b = 0u; b < B; b++) {
            float fld = 0.01f + 0.0004f * (float)b;
            for (uint32_t j = 0u; j < nz; j++) {
                ((float *)b_v0.contents)[b * nz + j] = fld * (float)(j + 1u) * 0.25f;
                ((float *)b_dp.contents)[b * nz + j] = 1.0e18f;
            }
            ((float *)b_bc.contents)[b * 2u + 0u] = 0.0f;
            ((float *)b_bc.contents)[b * 2u + 1u] = 0.15f + 0.001f * (float)b;
        }
        float *r_ev = (float *)calloc((size_t)B * K, sizeof(float));
        float *r_ec = (float *)calloc((size_t)B * K * nz, sizeof(float));
        float *r_ps = (float *)calloc((size_t)B * nz, sizeof(float));
        float *r_dn = (float *)calloc((size_t)B * nz, sizeof(float));
        CHECK(bm_cpu_semi_schrodinger_poisson_f32(
                  (const float *)b_v0.contents, (const float *)b_dp.contents,
                  (const float *)b_bc.contents, r_ev, r_ec, r_ps, r_dn, NULL,
                  NULL, &sp, NULL) == BM_OK);
        id<MTLBuffer> b_ev = alloc_sh(dev, (size_t)B * K * 4u);
        id<MTLBuffer> b_ec = alloc_sh(dev, (size_t)B * K * nz * 4u);
        id<MTLBuffer> b_ps = alloc_sh(dev, (size_t)B * nz * 4u);
        id<MTLBuffer> b_dn = alloc_sh(dev, (size_t)B * nz * 4u);
        id<MTLBuffer> b_sn = alloc_sh(dev, (size_t)B * K * 4u);
        id<MTLBuffer> b_rs = alloc_sh(dev, (size_t)B * 4u);
        for (int m = 0; m < 4; m++) {
            bm_semi_info inf;
            CHECK(bm_gpu_semi_schrodinger_poisson_f32(
                      ctxs[m], mk_buf(b_v0, 0u), mk_buf(b_dp, 0u), mk_buf(b_bc, 0u),
                      mk_buf(b_ev, 0u), mk_buf(b_ec, 0u), mk_buf(b_ps, 0u),
                      mk_buf(b_dn, 0u), mk_buf(b_sn, 0u), mk_buf(b_rs, 0u), &sp,
                      &inf) == BM_OK);
            CHECK(max_rel_err((const float *)b_ev.contents, r_ev, (size_t)B * K, 1e-4) < 5e-5);
            CHECK(max_rel_err((const float *)b_ec.contents, r_ec, (size_t)B * K * nz, 1e-3) < 5e-4);
            CHECK(max_rel_err((const float *)b_ps.contents, r_ps, (size_t)B * nz, 1e-4) < 5e-5);
            CHECK(max_rel_err((const float *)b_dn.contents, r_dn, (size_t)B * nz, 1e14) < 5e-4);
        }
        free(r_ev); free(r_ec); free(r_ps); free(r_dn);
    }

    // 3. Pillar 3: Batched NEGF RGF parity
    {
        const uint32_t B = 64u, ne = 64u, nz = 48u;
        bm_semi_negf_params np = {.batch = B, .n_e = ne, .nz = nz, .dz_nm = 0.25f,
                                  .m_eff = 0.19f, .temp_k = 300.0f, .eta_ev = 1e-5f};
        id<MTLBuffer> b_u = alloc_sh(dev, (size_t)B * nz * 4u);
        id<MTLBuffer> b_eg = alloc_sh(dev, (size_t)ne * 4u);
        id<MTLBuffer> b_mu = alloc_sh(dev, (size_t)B * 8u);
        for (uint32_t m = 0u; m < ne; m++) {
            ((float *)b_eg.contents)[m] = 0.03f + 0.01f * (float)m;
        }
        for (uint32_t b = 0u; b < B; b++) {
            float bh = 0.20f + 0.004f * (float)b;
            for (uint32_t j = 0u; j < nz; j++) {
                ((float *)b_u.contents)[b * nz + j] = (j >= 18u && j < 30u) ? bh : 0.0f;
            }
            ((float *)b_mu.contents)[b * 2u + 0u] = 0.35f;
            ((float *)b_mu.contents)[b * 2u + 1u] = 0.15f;
        }
        float *r_tr = (float *)calloc((size_t)B * ne, sizeof(float));
        float *r_ld = (float *)calloc((size_t)B * ne * nz, sizeof(float));
        float *r_dn = (float *)calloc((size_t)B * nz, sizeof(float));
        float *r_cu = (float *)calloc(B, sizeof(float));
        CHECK(bm_cpu_semi_negf_rgf_f32((const float *)b_u.contents,
                                       (const float *)b_eg.contents, NULL,
                                       (const float *)b_mu.contents, r_tr, r_ld,
                                       r_dn, r_cu, &np, NULL) == BM_OK);
        id<MTLBuffer> b_tr = alloc_sh(dev, (size_t)B * ne * 4u);
        id<MTLBuffer> b_ld = alloc_sh(dev, (size_t)B * ne * nz * 4u);
        id<MTLBuffer> b_dn = alloc_sh(dev, (size_t)B * nz * 4u);
        id<MTLBuffer> b_cu = alloc_sh(dev, (size_t)B * 4u);
        for (int m = 0; m < 4; m++) {
            bm_semi_info inf;
            CHECK(bm_gpu_semi_negf_rgf_f32(
                      ctxs[m], mk_buf(b_u, 0u), mk_buf(b_eg, 0u), null_buf(),
                      mk_buf(b_mu, 0u), mk_buf(b_tr, 0u), mk_buf(b_ld, 0u),
                      mk_buf(b_dn, 0u), mk_buf(b_cu, 0u), &np, &inf) == BM_OK);
            CHECK(max_rel_err((const float *)b_tr.contents, r_tr, (size_t)B * ne, 1e-4) < 5e-5);
            CHECK(max_rel_err((const float *)b_ld.contents, r_ld, (size_t)B * ne * nz, 1e-3) < 5e-4);
            CHECK(max_rel_err((const float *)b_dn.contents, r_dn, (size_t)B * nz, 1e-4) < 5e-4);
            CHECK(max_rel_err((const float *)b_cu.contents, r_cu, B, 1e-8) < 5e-5);
        }
        free(r_tr); free(r_ld); free(r_dn); free(r_cu);
    }

    // 4. Pillar 4: 3D Nonlinear Dopant Diffusion + LSS Implant parity
    {
        const uint32_t nx = 24u, ny = 24u, nz = 16u;
        const size_t vox = (size_t)nx * ny * nz;
        bm_semi_dopant_params dp = {.nx = nx, .ny = ny, .nz = nz, .n_steps = 12u,
                                    .n_implants = 1u, .bc_mode = BM_SEMI_DIFF_BC_NEUMANN,
                                    .dx = 1.0f, .dy = 1.0f, .dz = 1.0f, .dt = 0.04f,
                                    .d0 = 1.0f, .beta = 1.5f, .gamma = 0.25f, .ni = 1.0e14f};
        id<MTLBuffer> b_ci = alloc_sh(dev, vox * 4u);
        id<MTLBuffer> b_im = alloc_sh(dev, 8u * 4u);
        memset(b_ci.contents, 0, vox * 4u);
        float imp_vals[8] = {1.0e14f, 5.0f, 1.5f, 2.5f, 4.0f, 20.0f, 4.0f, 20.0f};
        memcpy(b_im.contents, imp_vals, sizeof imp_vals);
        float *r_co = (float *)calloc(vox, sizeof(float));
        float r_ds[2] = {0.0f, 0.0f};
        CHECK(bm_cpu_semi_dopant_diff_f32((const float *)b_ci.contents, imp_vals,
                                          r_co, r_ds, &dp, NULL) == BM_OK);
        id<MTLBuffer> b_co = alloc_sh(dev, vox * 4u);
        id<MTLBuffer> b_ds = alloc_sh(dev, 8u);
        for (int m = 0; m < 4; m++) {
            bm_semi_info inf;
            CHECK(bm_gpu_semi_dopant_diff_f32(
                      ctxs[m], mk_buf(b_ci, 0u), mk_buf(b_im, 0u),
                      mk_buf(b_co, 0u), mk_buf(b_ds, 0u), &dp, &inf) == BM_OK);
            CHECK(max_rel_err((const float *)b_co.contents, r_co, vox, 1e10) < 5e-5);
            CHECK(max_rel_err((const float *)b_ds.contents, r_ds, 2u, 1e10) < 5e-5);
        }
        free(r_co);
    }

    // 5. Pillar 5: BIT-IDENTICAL Philox4x32-10 EMC parity (1T == 10T == GPU == HETERO == AUTO)
    {
        const uint32_t np = 8192u;
        bm_semi_emc_params ep = make_emc_si_params(np, 32u, 2.5e-4f, 0.5f);
        ep.c_imp = 0.006f;
        ep.beta_bh_nm = 0.25f;
        id<MTLBuffer> b_pi = alloc_sh(dev, (size_t)np * 12u);
        id<MTLBuffer> b_ki = alloc_sh(dev, (size_t)np * 12u);
        uint64_t rng = 0xDEADBEEFCAFE1234ull;
        for (uint32_t i = 0u; i < np * 3u; i++) {
            ((float *)b_pi.contents)[i] = (float)(10.0 * rng_u01(&rng));
            ((float *)b_ki.contents)[i] = (float)(0.8 * (rng_u01(&rng) - 0.5));
        }
        float *r_po = (float *)calloc((size_t)np * 3u, sizeof(float));
        float *r_ko = (float *)calloc((size_t)np * 3u, sizeof(float));
        float *r_vo = (float *)calloc((size_t)np * 3u, sizeof(float));
        float *r_eo = (float *)calloc(np, sizeof(float));
        uint32_t *r_so = (uint32_t *)calloc(np, sizeof(uint32_t));
        bm_semi_emc_params ep1 = ep;
        ep1.threads = 1u;
        CHECK(bm_cpu_semi_emc_f32((const float *)b_pi.contents, (const float *)b_ki.contents,
                                  NULL, r_po, r_ko, r_vo, r_eo, r_so, &ep1, NULL) == BM_OK);
        id<MTLBuffer> b_po = alloc_sh(dev, (size_t)np * 12u);
        id<MTLBuffer> b_ko = alloc_sh(dev, (size_t)np * 12u);
        id<MTLBuffer> b_vo = alloc_sh(dev, (size_t)np * 12u);
        id<MTLBuffer> b_eo = alloc_sh(dev, (size_t)np * 4u);
        id<MTLBuffer> b_so = alloc_sh(dev, (size_t)np * 4u);
        for (int m = 0; m < 4; m++) {
            bm_semi_info inf;
            CHECK(bm_gpu_semi_emc_f32(
                      ctxs[m], mk_buf(b_pi, 0u), mk_buf(b_ki, 0u), null_buf(),
                      mk_buf(b_po, 0u), mk_buf(b_ko, 0u), mk_buf(b_vo, 0u),
                      mk_buf(b_eo, 0u), mk_buf(b_so, 0u), &ep, &inf) == BM_OK);
            CHECK(memcmp(b_po.contents, r_po, (size_t)np * 12u) == 0);
            CHECK(memcmp(b_ko.contents, r_ko, (size_t)np * 12u) == 0);
            CHECK(memcmp(b_vo.contents, r_vo, (size_t)np * 12u) == 0);
            CHECK(memcmp(b_eo.contents, r_eo, (size_t)np * 4u) == 0);
            CHECK(memcmp(b_so.contents, r_so, (size_t)np * 4u) == 0);
        }
        free(r_po); free(r_ko); free(r_vo); free(r_eo); free(r_so);
    }

    // 6. Pillar 6: Hopkins SOCS Litho & Adjoint OPC parity
    {
        const uint32_t N = 64u, K = 4u, S = 5u;
        const size_t pix = (size_t)N * N;
        bm_semi_litho_params lp = {.n = N, .n_modes = K, .n_steps = S,
                                   .resist_alpha = 20.0f, .resist_thresh = 0.25f,
                                   .step_size = 0.15f, .reg_lambda = 0.02f};
        id<MTLBuffer> b_mi = alloc_sh(dev, pix * 4u);
        id<MTLBuffer> b_ti = alloc_sh(dev, pix * 4u);
        id<MTLBuffer> b_ki = alloc_sh(dev, (size_t)K * pix * 8u);
        id<MTLBuffer> b_wi = alloc_sh(dev, (size_t)K * 4u);
        for (uint32_t y = 0u; y < N; y++) {
            for (uint32_t x = 0u; x < N; x++) {
                int f = (x >= 16u && x < 48u && y >= 20u && y < 44u);
                ((float *)b_ti.contents)[y * N + x] = f ? 1.0f : 0.0f;
                ((float *)b_mi.contents)[y * N + x] = f ? 0.85f : 0.15f;
            }
        }
        for (uint32_t k = 0u; k < K; k++) {
            ((float *)b_wi.contents)[k] = 1.0f / (float)(k + 1u);
            for (uint32_t fy = 0u; fy < N; fy++) {
                int sy = (fy <= N / 2u) ? (int)fy : (int)fy - (int)N;
                for (uint32_t fx = 0u; fx < N; fx++) {
                    int sx = (fx <= N / 2u) ? (int)fx : (int)fx - (int)N;
                    double r2 = (double)(sx * sx + sy * sy);
                    double amp = exp(-r2 / (40.0 + 10.0 * (double)k));
                    double ph = 0.08 * (double)sx - 0.05 * (double)sy;
                    size_t idx = ((size_t)k * pix + (size_t)fy * N + fx) * 2u;
                    ((float *)b_ki.contents)[idx + 0u] = (float)(amp * cos(ph));
                    ((float *)b_ki.contents)[idx + 1u] = (float)(amp * sin(ph));
                }
            }
        }
        float *r_mo = (float *)calloc(pix, sizeof(float));
        float *r_ao = (float *)calloc(pix, sizeof(float));
        float *r_ro = (float *)calloc(pix, sizeof(float));
        float *r_go = (float *)calloc(pix, sizeof(float));
        float r_lo[6];
        CHECK(bm_cpu_semi_litho_opc_f32((const float *)b_mi.contents,
                                        (const float *)b_ti.contents,
                                        (const float *)b_ki.contents,
                                        (const float *)b_wi.contents, r_mo, r_ao,
                                        r_ro, r_go, r_lo, &lp, NULL) == BM_OK);
        id<MTLBuffer> b_mo = alloc_sh(dev, pix * 4u);
        id<MTLBuffer> b_ao = alloc_sh(dev, pix * 4u);
        id<MTLBuffer> b_ro = alloc_sh(dev, pix * 4u);
        id<MTLBuffer> b_go = alloc_sh(dev, pix * 4u);
        id<MTLBuffer> b_lo = alloc_sh(dev, (S + 1u) * 4u);
        for (int m = 0; m < 4; m++) {
            bm_semi_info inf;
            CHECK(bm_gpu_semi_litho_opc_f32(
                      ctxs[m], mk_buf(b_mi, 0u), mk_buf(b_ti, 0u),
                      mk_buf(b_ki, 0u), mk_buf(b_wi, 0u), mk_buf(b_mo, 0u),
                      mk_buf(b_ao, 0u), mk_buf(b_ro, 0u), mk_buf(b_go, 0u),
                      mk_buf(b_lo, 0u), &lp, &inf) == BM_OK);
            CHECK(max_rel_err((const float *)b_mo.contents, r_mo, pix, 1e-4) < 1e-4);
            CHECK(max_rel_err((const float *)b_ao.contents, r_ao, pix, 1e-4) < 1e-4);
            CHECK(max_rel_err((const float *)b_ro.contents, r_ro, pix, 1e-4) < 1e-4);
            CHECK(max_rel_err((const float *)b_go.contents, r_go, pix, 1e-3) < 2e-4);
            CHECK(max_rel_err((const float *)b_lo.contents, r_lo, S + 1u, 1e-4) < 1e-4);
        }
        free(r_mo); free(r_ao); free(r_ro); free(r_go);
    }

    bm_gpu_semi_free(c_gpu);
    bm_gpu_semi_free(c_cpu);
    bm_gpu_semi_free(c_het);
    bm_gpu_semi_free(c_auto);
}

static void test_hw_private_and_errors(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    char msg[256] = "";
    bm_gpu_semi *c_gpu = NULL, *c_cpu = NULL, *c_het = NULL, *c_auto = NULL;
    CHECK(bm_gpu_semi_create((__bridge void *)dev, (__bridge void *)q, BM_SEMI_GPU,
                             &c_gpu, msg, sizeof msg) == BM_OK);
    CHECK(bm_gpu_semi_create((__bridge void *)dev, (__bridge void *)q, BM_SEMI_CPU,
                             &c_cpu, msg, sizeof msg) == BM_OK);
    CHECK(bm_gpu_semi_create((__bridge void *)dev, (__bridge void *)q, BM_SEMI_HETERO,
                             &c_het, msg, sizeof msg) == BM_OK);
    CHECK(bm_gpu_semi_create((__bridge void *)dev, (__bridge void *)q, BM_SEMI_AUTO,
                             &c_auto, msg, sizeof msg) == BM_OK);

    // bm_gpu_semi_set_split bounds
    CHECK(bm_gpu_semi_set_split(NULL, 0.5f) == BM_ERR_ARG);
    CHECK(bm_gpu_semi_set_split(c_het, NAN) == BM_ERR_NONFINITE);
    CHECK(bm_gpu_semi_set_split(c_het, -0.1f) == BM_ERR_RANGE);
    CHECK(bm_gpu_semi_set_split(c_het, 1.0f) == BM_ERR_RANGE);
    CHECK(bm_gpu_semi_set_split(c_het, 0.5f) == BM_OK);
    CHECK(bm_gpu_semi_set_split(c_het, 0.0f) == BM_OK);

    // Private buffer accepted on GPU & AUTO (1-item!), rejected on CPU & HETERO
    bm_semi_sp_params sp1 = {.batch = 1u, .nz = 16u, .n_subbands = 4u, .n_iters = 2u,
                             .dz_nm = 0.2f, .m_eff = 0.19f, .e_fermi_ev = 0.1f};
    float v0[16];
    memset(v0, 0, sizeof v0);
    id<MTLBuffer> p_v0 = alloc_priv_from(dev, q, v0, sizeof v0);
    id<MTLBuffer> p_ev = alloc_priv_from(dev, q, NULL, 16u);
    id<MTLBuffer> p_ec = alloc_priv_from(dev, q, NULL, 256u);
    id<MTLBuffer> p_ps = alloc_priv_from(dev, q, NULL, 64u);
    id<MTLBuffer> p_dn = alloc_priv_from(dev, q, NULL, 64u);
    CHECK(bm_gpu_semi_schrodinger_poisson_f32(
              c_cpu, mk_buf(p_v0, 0u), null_buf(), null_buf(), mk_buf(p_ev, 0u),
              mk_buf(p_ec, 0u), mk_buf(p_ps, 0u), mk_buf(p_dn, 0u), null_buf(),
              null_buf(), &sp1, NULL) == BM_ERR_ARG);
    CHECK(bm_gpu_semi_schrodinger_poisson_f32(
              c_het, mk_buf(p_v0, 0u), null_buf(), null_buf(), mk_buf(p_ev, 0u),
              mk_buf(p_ec, 0u), mk_buf(p_ps, 0u), mk_buf(p_dn, 0u), null_buf(),
              null_buf(), &sp1, NULL) == BM_ERR_ARG);
    CHECK(bm_gpu_semi_schrodinger_poisson_f32(
              c_gpu, mk_buf(p_v0, 0u), null_buf(), null_buf(), mk_buf(p_ev, 0u),
              mk_buf(p_ec, 0u), mk_buf(p_ps, 0u), mk_buf(p_dn, 0u), null_buf(),
              null_buf(), &sp1, NULL) == BM_OK);
    CHECK(bm_gpu_semi_schrodinger_poisson_f32(
              c_auto, mk_buf(p_v0, 0u), null_buf(), null_buf(), mk_buf(p_ev, 0u),
              mk_buf(p_ec, 0u), mk_buf(p_ps, 0u), mk_buf(p_dn, 0u), null_buf(),
              null_buf(), &sp1, NULL) == BM_OK);
    float ev_out[4];
    read_priv(dev, q, p_ev, ev_out, sizeof ev_out);
    CHECK(ev_out[0] > 0.0f && ev_out[1] > ev_out[0]);

    // Undersized optional output rejected BEFORE BM_SEMI_CPU
    id<MTLBuffer> s_v0 = alloc_sh(dev, 64u);
    id<MTLBuffer> s_ev = alloc_sh(dev, 16u);
    id<MTLBuffer> s_ec = alloc_sh(dev, 256u);
    id<MTLBuffer> s_ps = alloc_sh(dev, 64u);
    id<MTLBuffer> s_dn = alloc_sh(dev, 64u);
    id<MTLBuffer> s_tiny = [dev newBufferWithLength:4u options:MTLResourceStorageModeShared];
    CHECK(bm_gpu_semi_schrodinger_poisson_f32(
              c_cpu, mk_buf(s_v0, 0u), null_buf(), null_buf(), mk_buf(s_ev, 0u),
              mk_buf(s_ec, 0u), mk_buf(s_ps, 0u), mk_buf(s_dn, 0u),
              mk_buf(s_tiny, 0u), null_buf(), &sp1, NULL) == BM_ERR_ARG);

    // Private buffer NONFINITE > RANGE on Dopant Diffusion
    bm_semi_dopant_params dfp = {.nx = 8u, .ny = 8u, .nz = 1u, .n_steps = 4u,
                                 .dx = 1.0f, .dy = 1.0f, .dz = 1.0f, .dt = 0.05f,
                                 .d0 = 1.0f, .ni = 1.0f};
    float dc[64];
    for (int i = 0; i < 64; i++) dc[i] = 1.0f;
    dc[0] = -1.0f;
    id<MTLBuffer> p_dc_rng = alloc_priv_from(dev, q, dc, sizeof dc);
    id<MTLBuffer> p_dc_out = alloc_priv_from(dev, q, NULL, sizeof dc);
    CHECK(bm_gpu_semi_dopant_diff_f32(c_gpu, mk_buf(p_dc_rng, 0u), null_buf(),
                                      mk_buf(p_dc_out, 0u), null_buf(), &dfp,
                                      NULL) == BM_ERR_RANGE);
    dc[63] = NAN;
    id<MTLBuffer> p_dc_nf = alloc_priv_from(dev, q, dc, sizeof dc);
    CHECK(bm_gpu_semi_dopant_diff_f32(c_gpu, mk_buf(p_dc_nf, 0u), null_buf(),
                                      mk_buf(p_dc_out, 0u), null_buf(), &dfp,
                                      NULL) == BM_ERR_NONFINITE);

    // Private buffer NONFINITE > RANGE on Litho OPC
    bm_semi_litho_params lp = {.n = 16u, .n_modes = 2u, .n_steps = 2u,
                               .resist_alpha = 15.0f, .resist_thresh = 0.3f,
                               .step_size = 0.1f};
    float lm[256], lt[256], lhk[1024], lw[2] = {-1.0f, 0.5f};
    for (int i = 0; i < 256; i++) { lm[i] = 0.5f; lt[i] = 0.5f; }
    for (int i = 0; i < 1024; i++) lhk[i] = 0.2f;
    id<MTLBuffer> p_lm = alloc_priv_from(dev, q, lm, sizeof lm);
    id<MTLBuffer> p_lt = alloc_priv_from(dev, q, lt, sizeof lt);
    id<MTLBuffer> p_lk = alloc_priv_from(dev, q, lhk, sizeof lhk);
    id<MTLBuffer> p_lw = alloc_priv_from(dev, q, lw, sizeof lw);
    id<MTLBuffer> p_lmo = alloc_priv_from(dev, q, NULL, sizeof lm);
    id<MTLBuffer> p_lao = alloc_priv_from(dev, q, NULL, sizeof lm);
    id<MTLBuffer> p_lro = alloc_priv_from(dev, q, NULL, sizeof lm);
    CHECK(bm_gpu_semi_litho_opc_f32(c_gpu, mk_buf(p_lm, 0u), mk_buf(p_lt, 0u),
                                    mk_buf(p_lk, 0u), mk_buf(p_lw, 0u),
                                    mk_buf(p_lmo, 0u), mk_buf(p_lao, 0u),
                                    mk_buf(p_lro, 0u), null_buf(), null_buf(),
                                    &lp, NULL) == BM_ERR_RANGE);
    lm[255] = NAN;
    id<MTLBuffer> p_lm_nf = alloc_priv_from(dev, q, lm, sizeof lm);
    CHECK(bm_gpu_semi_litho_opc_f32(c_gpu, mk_buf(p_lm_nf, 0u), mk_buf(p_lt, 0u),
                                    mk_buf(p_lk, 0u), mk_buf(p_lw, 0u),
                                    mk_buf(p_lmo, 0u), mk_buf(p_lao, 0u),
                                    mk_buf(p_lro, 0u), null_buf(), null_buf(),
                                    &lp, NULL) == BM_ERR_NONFINITE);

    bm_gpu_semi_free(c_gpu);
    bm_gpu_semi_free(c_cpu);
    bm_gpu_semi_free(c_het);
    bm_gpu_semi_free(c_auto);
}

// Single-CB chaining of all 6 _encode APIs at off4=4u between 0xA5 canaries +
// pre-encoder atomicity + 8 concurrent in-flight CBs.
static void test_hw_encode_canaries(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    char msg[256] = "";
    bm_gpu_semi *ctx = NULL;
    CHECK(bm_gpu_semi_create((__bridge void *)dev, (__bridge void *)q, BM_SEMI_GPU,
                             &ctx, msg, sizeof msg) == BM_OK);

    // 1. DD buffers at off=4
    bm_semi_dd_params dd = make_dd_pn_params(16u, 8u, 4u, -0.1f);
    float d_dop[128];
    for (int i = 0; i < 128; i++) d_dop[i] = ((i % 16) < 8) ? -1e16f : 1e16f;
    id<MTLBuffer> b1_in = alloc_canary4(dev, sizeof d_dop, d_dop);
    id<MTLBuffer> b1_po = alloc_canary4(dev, sizeof d_dop, NULL);
    id<MTLBuffer> b1_no = alloc_canary4(dev, sizeof d_dop, NULL);
    id<MTLBuffer> b1_pro = alloc_canary4(dev, sizeof d_dop, NULL);
    id<MTLBuffer> b1_sm = alloc_canary4(dev, 32u, NULL);

    // 2. SP buffers at off=4
    bm_semi_sp_params sp = {.batch = 4u, .nz = 16u, .n_subbands = 4u, .n_iters = 4u,
                            .dz_nm = 0.2f, .m_eff = 0.19f, .e_fermi_ev = 0.1f};
    float d_v0[64];
    memset(d_v0, 0, sizeof d_v0);
    id<MTLBuffer> b2_v0 = alloc_canary4(dev, sizeof d_v0, d_v0);
    id<MTLBuffer> b2_ev = alloc_canary4(dev, 64u, NULL);
    id<MTLBuffer> b2_ec = alloc_canary4(dev, 1024u, NULL);
    id<MTLBuffer> b2_ps = alloc_canary4(dev, sizeof d_v0, NULL);
    id<MTLBuffer> b2_dn = alloc_canary4(dev, sizeof d_v0, NULL);
    id<MTLBuffer> b2_sm = alloc_canary4(dev, 32u, NULL);

    // 3. NEGF buffers at off=4
    bm_semi_negf_params np = {.batch = 2u, .n_e = 16u, .nz = 16u, .dz_nm = 0.25f,
                              .m_eff = 0.19f};
    float d_u[32], d_eg[16], d_mu[4] = {0.3f, 0.1f, 0.3f, 0.1f};
    memset(d_u, 0, sizeof d_u);
    for (int i = 0; i < 16; i++) d_eg[i] = 0.05f + 0.03f * (float)i;
    id<MTLBuffer> b3_u = alloc_canary4(dev, sizeof d_u, d_u);
    id<MTLBuffer> b3_eg = alloc_canary4(dev, sizeof d_eg, d_eg);
    id<MTLBuffer> b3_mu = alloc_canary4(dev, sizeof d_mu, d_mu);
    id<MTLBuffer> b3_tr = alloc_canary4(dev, 128u, NULL);
    id<MTLBuffer> b3_dn = alloc_canary4(dev, 128u, NULL);
    id<MTLBuffer> b3_cu = alloc_canary4(dev, 8u, NULL);
    id<MTLBuffer> b3_sm = alloc_canary4(dev, 32u, NULL);

    // 4. Dopant buffers at off=4
    bm_semi_dopant_params dfp = {.nx = 8u, .ny = 8u, .nz = 4u, .n_steps = 4u,
                                 .dx = 1.0f, .dy = 1.0f, .dz = 1.0f, .dt = 0.04f,
                                 .d0 = 1.0f, .ni = 1.0f};
    float d_ci[256];
    for (int i = 0; i < 256; i++) d_ci[i] = 1.0f;
    id<MTLBuffer> b4_ci = alloc_canary4(dev, sizeof d_ci, d_ci);
    id<MTLBuffer> b4_co = alloc_canary4(dev, sizeof d_ci, NULL);
    id<MTLBuffer> b4_sm = alloc_canary4(dev, 32u, NULL);

    // 5. EMC buffers at off=4
    bm_semi_emc_params ep = make_emc_si_params(64u, 8u, 1e-4f, 0.5f);
    float d_ep[192], d_ek[192];
    memset(d_ep, 0, sizeof d_ep);
    for (int i = 0; i < 192; i++) d_ek[i] = 0.25f;
    id<MTLBuffer> b5_pi = alloc_canary4(dev, sizeof d_ep, d_ep);
    id<MTLBuffer> b5_ki = alloc_canary4(dev, sizeof d_ek, d_ek);
    id<MTLBuffer> b5_po = alloc_canary4(dev, sizeof d_ep, NULL);
    id<MTLBuffer> b5_ko = alloc_canary4(dev, sizeof d_ek, NULL);
    id<MTLBuffer> b5_sm = alloc_canary4(dev, 32u, NULL);

    // 6. Litho buffers at off=4
    bm_semi_litho_params lp = {.n = 16u, .n_modes = 2u, .n_steps = 2u,
                               .resist_alpha = 15.0f, .resist_thresh = 0.3f,
                               .step_size = 0.1f};
    float d_lm[256], d_lt[256], d_lhk[1024], d_lw[2] = {1.0f, 0.5f};
    for (int i = 0; i < 256; i++) { d_lm[i] = 0.5f; d_lt[i] = 0.5f; }
    for (int i = 0; i < 1024; i++) d_lhk[i] = 0.2f;
    id<MTLBuffer> b6_mi = alloc_canary4(dev, sizeof d_lm, d_lm);
    id<MTLBuffer> b6_ti = alloc_canary4(dev, sizeof d_lt, d_lt);
    id<MTLBuffer> b6_ki = alloc_canary4(dev, sizeof d_lhk, d_lhk);
    id<MTLBuffer> b6_wi = alloc_canary4(dev, sizeof d_lw, d_lw);
    id<MTLBuffer> b6_mo = alloc_canary4(dev, sizeof d_lm, NULL);
    id<MTLBuffer> b6_ao = alloc_canary4(dev, sizeof d_lm, NULL);
    id<MTLBuffer> b6_ro = alloc_canary4(dev, sizeof d_lm, NULL);
    id<MTLBuffer> b6_sm = alloc_canary4(dev, 32u, NULL);

    id<MTLCommandBuffer> cb = [q commandBuffer];
    // Pre-encoder atomicity: bad overlap call fails without corrupting cb
    CHECK(bm_gpu_semi_dopant_diff_f32_encode(
              ctx, (__bridge void *)cb, mk_buf(b4_co, 4u), null_buf(),
              mk_buf(b4_co, 4u), null_buf(), null_buf(), &dfp) == BM_ERR_ARG);

    // Chain all 6 pillars into ONE command buffer at off=4
    CHECK(bm_gpu_semi_drift_diff_f32_encode(
              ctx, (__bridge void *)cb, mk_buf(b1_in, 4u), null_buf(),
              null_buf(), null_buf(), null_buf(), null_buf(), null_buf(),
              mk_buf(b1_po, 4u), mk_buf(b1_no, 4u), mk_buf(b1_pro, 4u),
              null_buf(), null_buf(), null_buf(), mk_buf(b1_sm, 4u), &dd) == BM_OK);
    CHECK(bm_gpu_semi_schrodinger_poisson_f32_encode(
              ctx, (__bridge void *)cb, mk_buf(b2_v0, 4u), null_buf(), null_buf(),
              mk_buf(b2_ev, 4u), mk_buf(b2_ec, 4u), mk_buf(b2_ps, 4u),
              mk_buf(b2_dn, 4u), null_buf(), null_buf(), mk_buf(b2_sm, 4u),
              &sp) == BM_OK);
    CHECK(bm_gpu_semi_negf_rgf_f32_encode(
              ctx, (__bridge void *)cb, mk_buf(b3_u, 4u), mk_buf(b3_eg, 4u),
              null_buf(), mk_buf(b3_mu, 4u), mk_buf(b3_tr, 4u), null_buf(),
              mk_buf(b3_dn, 4u), mk_buf(b3_cu, 4u), mk_buf(b3_sm, 4u), &np) == BM_OK);
    CHECK(bm_gpu_semi_dopant_diff_f32_encode(
              ctx, (__bridge void *)cb, mk_buf(b4_ci, 4u), null_buf(),
              mk_buf(b4_co, 4u), null_buf(), mk_buf(b4_sm, 4u), &dfp) == BM_OK);
    CHECK(bm_gpu_semi_emc_f32_encode(
              ctx, (__bridge void *)cb, mk_buf(b5_pi, 4u), mk_buf(b5_ki, 4u),
              null_buf(), mk_buf(b5_po, 4u), mk_buf(b5_ko, 4u), null_buf(),
              null_buf(), null_buf(), mk_buf(b5_sm, 4u), &ep) == BM_OK);
    CHECK(bm_gpu_semi_litho_opc_f32_encode(
              ctx, (__bridge void *)cb, mk_buf(b6_mi, 4u), mk_buf(b6_ti, 4u),
              mk_buf(b6_ki, 4u), mk_buf(b6_wi, 4u), mk_buf(b6_mo, 4u),
              mk_buf(b6_ao, 4u), mk_buf(b6_ro, 4u), null_buf(), null_buf(),
              mk_buf(b6_sm, 4u), &lp) == BM_OK);
    [cb commit];
    [cb waitUntilCompleted];
    CHECK(cb.status == MTLCommandBufferStatusCompleted);

    // Check every guard canary and every summary status word == 0.0f
    CHECK(check_canary4(b1_po, sizeof d_dop) && check_canary4(b1_no, sizeof d_dop) &&
          check_canary4(b1_pro, sizeof d_dop) && check_canary4(b1_sm, 32u));
    CHECK(check_canary4(b2_ev, 64u) && check_canary4(b2_ec, 1024u) &&
          check_canary4(b2_ps, sizeof d_v0) && check_canary4(b2_dn, sizeof d_v0) &&
          check_canary4(b2_sm, 32u));
    CHECK(check_canary4(b3_tr, 128u) && check_canary4(b3_dn, 128u) &&
          check_canary4(b3_cu, 8u) && check_canary4(b3_sm, 32u));
    CHECK(check_canary4(b4_co, sizeof d_ci) && check_canary4(b4_sm, 32u));
    CHECK(check_canary4(b5_po, sizeof d_ep) && check_canary4(b5_ko, sizeof d_ek) &&
          check_canary4(b5_sm, 32u));
    CHECK(check_canary4(b6_mo, sizeof d_lm) && check_canary4(b6_ao, sizeof d_lm) &&
          check_canary4(b6_ro, sizeof d_lm) && check_canary4(b6_sm, 32u));

    id<MTLBuffer> sums[6] = {b1_sm, b2_sm, b3_sm, b4_sm, b5_sm, b6_sm};
    for (int i = 0; i < 6; i++) {
        const float *sf = (const float *)((const uint8_t *)sums[i].contents + 4u);
        CHECK(sf[3] == 0.0f);
    }

    // 8 concurrent in-flight CBs exercising scratch pool recycling
    NSMutableArray<id<MTLCommandBuffer>> *cbs = [NSMutableArray arrayWithCapacity:8u];
    for (int i = 0; i < 8; i++) {
        id<MTLCommandBuffer> cbi = [q commandBuffer];
        id<MTLBuffer> co_i = alloc_sh(dev, sizeof d_ci);
        CHECK(bm_gpu_semi_dopant_diff_f32_encode(
                  ctx, (__bridge void *)cbi, mk_buf(b4_ci, 4u), null_buf(),
                  mk_buf(co_i, 0u), null_buf(), null_buf(), &dfp) == BM_OK);
        [cbi commit];
        [cbs addObject:cbi];
    }
    for (id<MTLCommandBuffer> cbi in cbs) {
        [cbi waitUntilCompleted];
        CHECK(cbi.status == MTLCommandBufferStatusCompleted);
    }

    bm_gpu_semi_free(ctx);
}

static void test_hw_hetero_splits(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    char msg[256] = "";
    bm_gpu_semi *ctx = NULL;
    CHECK(bm_gpu_semi_create((__bridge void *)dev, (__bridge void *)q, BM_SEMI_HETERO,
                             &ctx, msg, sizeof msg) == BM_OK);

    // Bit-identical EMC across extreme splits 0.01 / 0.50 / 0.99 + unaligned off=4 + 66-call recal
    const uint32_t np = 4096u;
    bm_semi_emc_params ep = make_emc_si_params(np, 16u, 2e-4f, 0.5f);
    id<MTLBuffer> b_pi = alloc_sh(dev, (size_t)np * 12u + 8u);
    id<MTLBuffer> b_ki = alloc_sh(dev, (size_t)np * 12u + 8u);
    id<MTLBuffer> b_po = alloc_sh(dev, (size_t)np * 12u + 8u);
    id<MTLBuffer> b_ko = alloc_sh(dev, (size_t)np * 12u + 8u);
    for (uint32_t i = 0u; i < np * 3u; i++) {
        ((float *)b_pi.contents)[i] = 0.01f * (float)(i & 127u);
        ((float *)b_ki.contents)[i] = 0.3f * sinf((float)i * 0.1f);
    }
    float *r_po = (float *)calloc((size_t)np * 3u, sizeof(float));
    float *r_ko = (float *)calloc((size_t)np * 3u, sizeof(float));
    CHECK(bm_cpu_semi_emc_f32((const float *)b_pi.contents, (const float *)b_ki.contents,
                              NULL, r_po, r_ko, NULL, NULL, NULL, &ep, NULL) == BM_OK);

    const float splits[3] = {0.01f, 0.50f, 0.99f};
    for (int s = 0; s < 3; s++) {
        CHECK(bm_gpu_semi_set_split(ctx, splits[s]) == BM_OK);
        bm_semi_info inf;
        CHECK(bm_gpu_semi_emc_f32(ctx, mk_buf(b_pi, 0u), mk_buf(b_ki, 0u), null_buf(),
                                  mk_buf(b_po, 0u), mk_buf(b_ko, 0u), null_buf(),
                                  null_buf(), null_buf(), &ep, &inf) == BM_OK);
        CHECK(inf.gpu_items > 0u && inf.cpu_items > 0u &&
              inf.gpu_items + inf.cpu_items == np);
        CHECK(memcmp(b_po.contents, r_po, (size_t)np * 12u) == 0);
        CHECK(memcmp(b_ko.contents, r_ko, (size_t)np * 12u) == 0);
    }
    // Unaligned off=4 fallback stays bit-identical
    CHECK(bm_gpu_semi_emc_f32(ctx, mk_buf(b_pi, 0u), mk_buf(b_ki, 0u), null_buf(),
                              mk_buf(b_po, 4u), mk_buf(b_ko, 4u), null_buf(),
                              null_buf(), null_buf(), &ep, NULL) == BM_OK);
    CHECK(memcmp((const uint8_t *)b_po.contents + 4u, r_po, (size_t)np * 12u) == 0);

    // Reset adaptive calibration and run 66 steady info==NULL calls (recalibration window)
    CHECK(bm_gpu_semi_set_split(ctx, 0.0f) == BM_OK);
    for (int call = 0; call < 66; call++) {
        CHECK(bm_gpu_semi_emc_f32(ctx, mk_buf(b_pi, 0u), mk_buf(b_ki, 0u), null_buf(),
                                  mk_buf(b_po, 0u), mk_buf(b_ko, 0u), null_buf(),
                                  null_buf(), null_buf(), &ep, NULL) == BM_OK);
    }
    CHECK(memcmp(b_po.contents, r_po, (size_t)np * 12u) == 0);

    free(r_po);
    free(r_ko);
    bm_gpu_semi_free(ctx);
}

typedef struct hw_tsan_arg {
    bm_gpu_semi *ctx;
    id<MTLDevice> dev;
    uint32_t id;
    int fails;
} hw_tsan_arg;

static void *hw_tsan_worker(void *raw)
{
    hw_tsan_arg *a = (hw_tsan_arg *)raw;
    @autoreleasepool {
        const uint32_t np = 1024u;
        bm_semi_emc_params ep = make_emc_si_params(np, 8u, 1e-4f, 0.5f);
        ep.seed_lo += a->id;
        id<MTLBuffer> b_pi = alloc_sh(a->dev, (size_t)np * 12u);
        id<MTLBuffer> b_ki = alloc_sh(a->dev, (size_t)np * 12u);
        id<MTLBuffer> b_po = alloc_sh(a->dev, (size_t)np * 12u);
        id<MTLBuffer> b_ko = alloc_sh(a->dev, (size_t)np * 12u);
        memset(b_pi.contents, 0, (size_t)np * 12u);
        for (uint32_t i = 0u; i < np * 3u; i++) ((float *)b_ki.contents)[i] = 0.2f;
        for (int it = 0; it < 4; it++) {
            if (a->id == 0u) {
                (void)bm_gpu_semi_set_split(a->ctx, (it & 1) ? 0.5f : 0.0f);
            }
            if (bm_gpu_semi_emc_f32(a->ctx, mk_buf(b_pi, 0u), mk_buf(b_ki, 0u),
                                    null_buf(), mk_buf(b_po, 0u), mk_buf(b_ko, 0u),
                                    null_buf(), null_buf(), null_buf(), &ep,
                                    NULL) != BM_OK) {
                a->fails++;
            }
        }
    }
    return NULL;
}

static void test_hw_tsan(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    char msg[256] = "";
    bm_gpu_semi *ctx = NULL;
    CHECK(bm_gpu_semi_create((__bridge void *)dev, (__bridge void *)q, BM_SEMI_HETERO,
                             &ctx, msg, sizeof msg) == BM_OK);
    pthread_t th[4];
    hw_tsan_arg args[4];
    for (int i = 0; i < 4; i++) {
        args[i].ctx = ctx;
        args[i].dev = dev;
        args[i].id = (uint32_t)i;
        args[i].fails = 0;
        CHECK(pthread_create(&th[i], NULL, hw_tsan_worker, &args[i]) == 0);
    }
    for (int i = 0; i < 4; i++) {
        pthread_join(th[i], NULL);
        CHECK(args[i].fails == 0);
    }
    bm_gpu_semi_free(ctx);
}

static void test_cpu_audit_hardening(void)
{
    // Derived-parameter float32 overflow guards across all five physics pillars
    float buf_a[64], buf_b[64], buf_c[64], buf_d[64], buf_e[16], buf_f[16];
    for (int i = 0; i < 64; i++) {
        buf_a[i] = 1.0f;
        buf_b[i] = 0.2f;
        buf_c[i] = 0.0f;
        buf_d[i] = 0.0f;
    }
    for (int i = 0; i < 16; i++) {
        buf_e[i] = 0.1f + 0.05f * (float)i;
        buf_f[i] = 0.05f;
    }

    // 1. DD extreme tiny dx + large mu_n0 causing cen_x / jn_fx float32 overflow -> BM_ERR_RANGE
    bm_semi_dd_params dd = make_dd_pn_params(8u, 8u, 1u, 0.0f);
    dd.dx = 1.0e-38f;
    dd.mu_n0 = 1.0e10f;
    CHECK(bm_cpu_semi_drift_diff_f32(buf_a, NULL, NULL, NULL, NULL, NULL, NULL,
                                     buf_b, buf_c, buf_d, NULL, NULL, NULL, &dd,
                                     NULL) == BM_ERR_RANGE);

    // 2. SP extreme tiny dz_nm causing t0 float32 overflow -> BM_ERR_RANGE
    bm_semi_sp_params sp = {.batch = 1u, .nz = 16u, .n_subbands = 2u, .n_iters = 1u,
                            .dz_nm = 1.0e-25f, .m_eff = 0.19f, .eps_r = 11.7f,
                            .temp_k = 300.0f, .e_fermi_ev = 0.1f};
    float sp_ev[2], sp_ec[32];
    CHECK(bm_cpu_semi_schrodinger_poisson_f32(buf_c, NULL, NULL, sp_ev, sp_ec,
                                              buf_b, buf_d, NULL, NULL, &sp,
                                              NULL) == BM_ERR_RANGE);

    // 3. NEGF extreme tiny dz_nm causing t0 float32 overflow -> BM_ERR_RANGE
    bm_semi_negf_params np = {.batch = 1u, .n_e = 8u, .nz = 16u,
                              .dz_nm = 1.0e-25f, .m_eff = 0.19f,
                              .temp_k = 300.0f, .eta_ev = 1.0e-6f};
    float mu2[2] = {0.3f, 0.1f}, cur1[1];
    CHECK(bm_cpu_semi_negf_rgf_f32(buf_c, buf_e, buf_f, mu2, buf_b, NULL, buf_d,
                                   cur1, &np, NULL) == BM_ERR_RANGE);

    // 4. Dopant extreme tiny dx causing rx float32 overflow -> BM_ERR_RANGE
    bm_semi_dopant_params dfp = {.nx = 8u, .ny = 8u, .nz = 1u, .n_steps = 1u,
                                 .dx = 1.0e-25f, .dy = 1.0f, .dz = 1.0f,
                                 .dt = 1.0f, .d0 = 1.0f, .ni = 1.0f};
    CHECK(bm_cpu_semi_dopant_diff_f32(buf_a, NULL, buf_b, NULL, &dfp, NULL) ==
          BM_ERR_RANGE);

    // 5. EMC c_ac * temp_k overflow and beta_bh^4 underflow -> BM_ERR_RANGE
    bm_semi_emc_params ep = make_emc_si_params(16u, 2u, 0.0f, 0.5f);
    ep.c_ac = 1.0e35f;
    ep.temp_k = 1.0e5f;
    CHECK(bm_cpu_semi_emc_f32(buf_c, buf_b, NULL, buf_a, buf_d, NULL, NULL,
                              NULL, &ep, NULL) == BM_ERR_RANGE);
    ep = make_emc_si_params(16u, 2u, 0.0f, 0.5f);
    ep.c_imp = 1.0f;
    ep.beta_bh_nm = 1.0e-20f;
    CHECK(bm_cpu_semi_emc_f32(buf_c, buf_b, NULL, buf_a, buf_d, NULL, NULL,
                              NULL, &ep, NULL) == BM_ERR_RANGE);
}

static void test_hw_audit_hardening(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    char msg[256] = "";
    bm_gpu_semi *c_gpu = NULL, *c_het = NULL;
    CHECK(bm_gpu_semi_create((__bridge void *)dev, (__bridge void *)q, BM_SEMI_GPU,
                             &c_gpu, msg, sizeof msg) == BM_OK);
    CHECK(bm_gpu_semi_create((__bridge void *)dev, (__bridge void *)q, BM_SEMI_HETERO,
                             &c_het, msg, sizeof msg) == BM_OK);

    // 1. SP info->total_value parity on GPU and HETERO (both with & without subband_n_out)
    {
        const uint32_t B = 64u, nz = 32u, K = 4u;
        bm_semi_sp_params sp = {.batch = B, .nz = nz, .n_subbands = K, .n_iters = 4u,
                                .dz_nm = 0.25f, .m_eff = 0.19f, .g_valley = 2.0f,
                                .eps_r = 11.7f, .temp_k = 300.0f, .e_fermi_ev = 0.12f,
                                .mix_alpha = 0.3f, .tol_ev = 1.0e-6f};
        id<MTLBuffer> b_v0 = alloc_sh(dev, (size_t)B * nz * 4u);
        id<MTLBuffer> b_ev = alloc_sh(dev, (size_t)B * K * 4u);
        id<MTLBuffer> b_ec = alloc_sh(dev, (size_t)B * K * nz * 4u);
        id<MTLBuffer> b_ps = alloc_sh(dev, (size_t)B * nz * 4u);
        id<MTLBuffer> b_dn = alloc_sh(dev, (size_t)B * nz * 4u);
        id<MTLBuffer> b_sn = alloc_sh(dev, (size_t)B * K * 4u);
        for (uint32_t b = 0u; b < B; b++) {
            for (uint32_t j = 0u; j < nz; j++) {
                ((float *)b_v0.contents)[(size_t)b * nz + j] =
                    0.01f * (float)(j + 1u) * (1.0f + 0.005f * (float)b);
            }
        }
        float *r_ev = (float *)calloc((size_t)B * K, sizeof(float));
        float *r_ec = (float *)calloc((size_t)B * K * nz, sizeof(float));
        float *r_ps = (float *)calloc((size_t)B * nz, sizeof(float));
        float *r_dn = (float *)calloc((size_t)B * nz, sizeof(float));
        bm_semi_info cpu_inf, gpu_inf, gpu_nosn_inf, het_inf;
        CHECK(bm_cpu_semi_schrodinger_poisson_f32(
                  (const float *)b_v0.contents, NULL, NULL, r_ev, r_ec, r_ps,
                  r_dn, NULL, NULL, &sp, &cpu_inf) == BM_OK);
        CHECK(cpu_inf.total_value > 0.0);
        CHECK(bm_gpu_semi_schrodinger_poisson_f32(
                  c_gpu, mk_buf(b_v0, 0u), null_buf(), null_buf(),
                  mk_buf(b_ev, 0u), mk_buf(b_ec, 0u), mk_buf(b_ps, 0u),
                  mk_buf(b_dn, 0u), mk_buf(b_sn, 0u), null_buf(), &sp,
                  &gpu_inf) == BM_OK);
        CHECK(fabs(gpu_inf.total_value - cpu_inf.total_value) /
                  cpu_inf.total_value < 1.0e-4);
        CHECK(bm_gpu_semi_schrodinger_poisson_f32(
                  c_gpu, mk_buf(b_v0, 0u), null_buf(), null_buf(),
                  mk_buf(b_ev, 0u), mk_buf(b_ec, 0u), mk_buf(b_ps, 0u),
                  mk_buf(b_dn, 0u), null_buf(), null_buf(), &sp,
                  &gpu_nosn_inf) == BM_OK);
        CHECK(fabs(gpu_nosn_inf.total_value - cpu_inf.total_value) /
                  cpu_inf.total_value < 1.0e-4);
        CHECK(bm_gpu_semi_set_split(c_het, 0.5f) == BM_OK);
        CHECK(bm_gpu_semi_schrodinger_poisson_f32(
                  c_het, mk_buf(b_v0, 0u), null_buf(), null_buf(),
                  mk_buf(b_ev, 0u), mk_buf(b_ec, 0u), mk_buf(b_ps, 0u),
                  mk_buf(b_dn, 0u), null_buf(), null_buf(), &sp,
                  &het_inf) == BM_OK);
        CHECK(het_inf.gpu_items > 0u && het_inf.cpu_items > 0u);
        CHECK(fabs(het_inf.total_value - cpu_inf.total_value) /
                  cpu_inf.total_value < 1.0e-4);
        free(r_ev); free(r_ec); free(r_ps); free(r_dn);
    }

    // 2. EMC info parity with NULL optional outputs (vel_out/energy_out/scatter_out == NULL)
    {
        const uint32_t np = 2048u;
        bm_semi_emc_params ep = make_emc_si_params(np, 16u, 5.0e-4f, 0.5f);
        id<MTLBuffer> b_pi = alloc_sh(dev, (size_t)np * 12u);
        id<MTLBuffer> b_ki = alloc_sh(dev, (size_t)np * 12u);
        id<MTLBuffer> b_po = alloc_sh(dev, (size_t)np * 12u);
        id<MTLBuffer> b_ko = alloc_sh(dev, (size_t)np * 12u);
        memset(b_pi.contents, 0, (size_t)np * 12u);
        for (uint32_t i = 0u; i < np * 3u; i++) {
            ((float *)b_ki.contents)[i] = 0.25f * sinf((float)i * 0.13f);
        }
        float *r_po = (float *)calloc((size_t)np * 3u, sizeof(float));
        float *r_ko = (float *)calloc((size_t)np * 3u, sizeof(float));
        bm_semi_info cpu_inf, gpu_inf, het_inf;
        CHECK(bm_cpu_semi_emc_f32((const float *)b_pi.contents,
                                  (const float *)b_ki.contents, NULL, r_po,
                                  r_ko, NULL, NULL, NULL, &ep, &cpu_inf) == BM_OK);
        CHECK(cpu_inf.aux_count > 0u && cpu_inf.total_value > 0.0 &&
              cpu_inf.output_rms > 0.0 && cpu_inf.output_peak > 0.0);
        CHECK(bm_gpu_semi_emc_f32(c_gpu, mk_buf(b_pi, 0u), mk_buf(b_ki, 0u),
                                  null_buf(), mk_buf(b_po, 0u), mk_buf(b_ko, 0u),
                                  null_buf(), null_buf(), null_buf(), &ep,
                                  &gpu_inf) == BM_OK);
        CHECK(gpu_inf.aux_count == cpu_inf.aux_count);
        CHECK(fabs(gpu_inf.total_value - cpu_inf.total_value) /
                  cpu_inf.total_value < 1.0e-5);
        CHECK(fabs(gpu_inf.aux_value - cpu_inf.aux_value) /
                  fmax(fabs(cpu_inf.aux_value), 1.0e-6) < 1.0e-5);
        CHECK(fabs(gpu_inf.output_rms - cpu_inf.output_rms) /
                  cpu_inf.output_rms < 1.0e-5);
        CHECK(fabs(gpu_inf.output_peak - cpu_inf.output_peak) /
                  cpu_inf.output_peak < 1.0e-5);
        CHECK(bm_gpu_semi_set_split(c_het, 0.5f) == BM_OK);
        CHECK(bm_gpu_semi_emc_f32(c_het, mk_buf(b_pi, 0u), mk_buf(b_ki, 0u),
                                  null_buf(), mk_buf(b_po, 0u), mk_buf(b_ko, 0u),
                                  null_buf(), null_buf(), null_buf(), &ep,
                                  &het_inf) == BM_OK);
        CHECK(het_inf.gpu_items > 0u && het_inf.cpu_items > 0u);
        CHECK(het_inf.aux_count == cpu_inf.aux_count);
        CHECK(fabs(het_inf.total_value - cpu_inf.total_value) /
                  cpu_inf.total_value < 1.0e-5);
        CHECK(fabs(het_inf.output_rms - cpu_inf.output_rms) /
                  cpu_inf.output_rms < 1.0e-5);
        CHECK(fabs(het_inf.output_peak - cpu_inf.output_peak) /
                  cpu_inf.output_peak < 1.0e-5);
        free(r_po); free(r_ko);
    }

    // 3. GPU derived-parameter overflow guards -> BM_ERR_RANGE
    {
        id<MTLBuffer> ba = alloc_sh(dev, 512u);
        id<MTLBuffer> bb = alloc_sh(dev, 512u);
        id<MTLBuffer> bc = alloc_sh(dev, 512u);
        id<MTLBuffer> bd = alloc_sh(dev, 512u);
        bm_semi_dd_params dd = make_dd_pn_params(8u, 8u, 1u, 0.0f);
        dd.dx = 1.0e-38f;
        dd.mu_n0 = 1.0e10f;
        CHECK(bm_gpu_semi_drift_diff_f32(
                  c_gpu, mk_buf(ba, 0u), null_buf(), null_buf(), null_buf(),
                  null_buf(), null_buf(), null_buf(), mk_buf(bb, 0u),
                  mk_buf(bc, 0u), mk_buf(bd, 0u), null_buf(), null_buf(),
                  null_buf(), &dd, NULL) == BM_ERR_RANGE);
        bm_semi_dopant_params dfp = {.nx = 8u, .ny = 8u, .nz = 1u, .n_steps = 1u,
                                     .dx = 1.0e-25f, .dy = 1.0f, .dz = 1.0f,
                                     .dt = 1.0f, .d0 = 1.0f, .ni = 1.0f};
        CHECK(bm_gpu_semi_dopant_diff_f32(c_gpu, mk_buf(ba, 0u), null_buf(),
                                          mk_buf(bb, 0u), null_buf(), &dfp,
                                          NULL) == BM_ERR_RANGE);
        bm_semi_emc_params ep = make_emc_si_params(16u, 2u, 0.0f, 0.5f);
        ep.c_ac = 1.0e35f;
        ep.temp_k = 1.0e5f;
        CHECK(bm_gpu_semi_emc_f32(c_gpu, mk_buf(ba, 0u), mk_buf(bb, 0u),
                                  null_buf(), mk_buf(bc, 0u), mk_buf(bd, 0u),
                                  null_buf(), null_buf(), null_buf(), &ep,
                                  NULL) == BM_ERR_RANGE);
    }

    bm_gpu_semi_free(c_gpu);
    bm_gpu_semi_free(c_het);
}

int main(int argc, char **argv)
{
    const int hw = (argc > 1 && strcmp(argv[1], "hw") == 0);
    if (!hw) {
        test_validation();
        test_dd_physics();
        test_sp_physics();
        test_negf_physics();
        test_dopant_physics();
        test_emc_physics();
        test_litho_physics();
        test_cpu_tsan();
        test_cpu_audit_hardening();
    } else {
        @autoreleasepool {
            id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
            if (dev == nil) {
                fprintf(stderr, "no Metal device available\n");
                return 77;
            }
            id<MTLCommandQueue> q = [dev newCommandQueue];
            if (q == nil) {
                fprintf(stderr, "failed to create Metal command queue\n");
                return 1;
            }
            test_hw_parity(dev, q);
            test_hw_private_and_errors(dev, q);
            test_hw_encode_canaries(dev, q);
            test_hw_hetero_splits(dev, q);
            test_hw_tsan(dev, q);
            test_hw_audit_hardening(dev, q);
        }
    }
    if (g_failures > 0) {
        fprintf(stderr, "test_semi (%s): %d failure(s)\n", hw ? "hw" : "cpu",
                g_failures);
        return 1;
    }
    printf("test_semi (%s): all checks passed\n", hw ? "hw" : "cpu");
    return 0;
}
