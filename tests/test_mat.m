// SPDX-License-Identifier: Apache-2.0
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <baremetal/mat.h>

#define MAT_PI 3.14159265358979323846264338327950288
#define MAT_TWO_PI 6.28318530717958647692528676655900577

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
        double d = (double)a[i] - (double)b[i];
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
        double d = fabs((double)a[i] - (double)b[i]);
        if (d > mx) mx = d;
    }
    return mx;
}

static void make_rot_zyx(double a, double b, double g, float r[9])
{
    double ca = cos(a), sa = sin(a), cb = cos(b), sb = sin(b), cg = cos(g),
           sg = sin(g);
    r[0] = (float)(ca * cb);
    r[1] = (float)(ca * sb * sg - sa * cg);
    r[2] = (float)(ca * sb * cg + sa * sg);
    r[3] = (float)(sa * cb);
    r[4] = (float)(sa * sb * sg + ca * cg);
    r[5] = (float)(sa * sb * cg - ca * sg);
    r[6] = (float)(-sb);
    r[7] = (float)(cb * sg);
    r[8] = (float)(cb * cg);
}

// Smooth metallic Cu-like Finnis-Sinclair EAM potential with C^3 zero cutoff.
static void build_cu_eam_tables(uint32_t nr, uint32_t nrho, float r_cut,
                                float rho_max, float *phi_t, float *rho_t,
                                float *emb_t)
{
    for (uint32_t k = 0u; k < nr; k++) {
        double r = (double)r_cut * (double)k / (double)(nr - 1u);
        double u = 1.0 - r / (double)r_cut;
        double sw = u * u * u * u; // smooth C^3 cutoff at r = r_cut
        double rr = r < 1.0 ? 1.0 : r;
        phi_t[k] = (float)(1.8 * exp(-1.6 * (rr - 2.55)) * sw -
                           0.35 * exp(-0.8 * (rr - 2.55)) * sw);
        rho_t[k] = (float)(1.2 * exp(-1.1 * (rr - 2.55)) * sw);
    }
    phi_t[nr - 1u] = 0.0f;
    rho_t[nr - 1u] = 0.0f;
    for (uint32_t k = 0u; k < nrho; k++) {
        double rh = (double)rho_max * (double)k / (double)(nrho - 1u);
        emb_t[k] = (float)(-1.6 * sqrt(rh + 0.25) + 0.04 * rh * rh);
    }
}

static void build_fcc_lattice(uint32_t nc, double a, float *pos, uint64_t *seed,
                              double jitter)
{
    static const double bas[4][3] = {
        {0.0, 0.0, 0.0}, {0.5, 0.5, 0.0}, {0.5, 0.0, 0.5}, {0.0, 0.5, 0.5}};
    size_t idx = 0u;
    for (uint32_t iz = 0u; iz < nc; iz++) {
        for (uint32_t iy = 0u; iy < nc; iy++) {
            for (uint32_t ix = 0u; ix < nc; ix++) {
                for (int b = 0; b < 4; b++) {
                    double x = ((double)ix + bas[b][0]) * a;
                    double y = ((double)iy + bas[b][1]) * a;
                    double z = ((double)iz + bas[b][2]) * a;
                    if (jitter > 0.0 && seed != NULL) {
                        x += jitter * (2.0 * rng_u01(seed) - 1.0);
                        y += jitter * (2.0 * rng_u01(seed) - 1.0);
                        z += jitter * (2.0 * rng_u01(seed) - 1.0);
                    }
                    pos[idx * 3u + 0u] = (float)x;
                    pos[idx * 3u + 1u] = (float)y;
                    pos[idx * 3u + 2u] = (float)z;
                    idx++;
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 1. Descriptor & Data Validation (Strict NONFINITE > RANGE > ARG)
// ---------------------------------------------------------------------------

static void test_validation(void)
{
    bm_mat_params p = {0u, 0u};
    CHECK(bm_mat_params_check(NULL) == BM_OK, "NULL params");
    CHECK(bm_mat_params_check(&p) == BM_OK, "default params");
    p.flags = 1u;
    CHECK(bm_mat_params_check(&p) == BM_ERR_ARG, "bad param flags");
    p.flags = 0u;
    p.threads = BM_MAT_MAX_THREADS + 1u;
    CHECK(bm_mat_params_check(&p) == BM_ERR_RANGE, "bad param threads");

    // Cahn-Hilliard: NONFINITE > RANGE
    bm_mat_ch_desc ch = bm_mat_ch_desc_default(1u, 1u, 16u, 16u, 2u, BM_MAT_CH_ASYM_01);
    CHECK(bm_mat_ch_desc_check(NULL) == BM_ERR_ARG, "ch NULL");
    CHECK(bm_mat_ch_desc_check(&ch) == BM_OK, "ch valid");
    ch.nx = 18u;
    CHECK(bm_mat_ch_desc_check(&ch) == BM_ERR_ARG, "ch non-pow2");
    ch.nx = 16u;
    ch.dt = -1.0f;
    ch.kappa = NAN;
    CHECK(bm_mat_ch_desc_check(&ch) == BM_ERR_NONFINITE, "ch NONFINITE > RANGE");
    ch.kappa = 0.5f;
    CHECK(bm_mat_ch_desc_check(&ch) == BM_ERR_RANGE, "ch RANGE");

    // Allen-Cahn: NONFINITE > RANGE
    bm_mat_ac_desc ac = bm_mat_ac_desc_default(1u, 16u, 16u, 4u, 2u);
    CHECK(bm_mat_ac_desc_check(&ac) == BM_OK, "ac valid");
    ac.dt = -1.0f;
    ac.gamma = INFINITY;
    CHECK(bm_mat_ac_desc_check(&ac) == BM_ERR_NONFINITE, "ac NONFINITE > RANGE");
    ac.gamma = 1.0f;
    CHECK(bm_mat_ac_desc_check(&ac) == BM_ERR_RANGE, "ac RANGE");

    // Homogenization: NONFINITE > RANGE + data priority
    bm_mat_homog_desc hm = bm_mat_homog_desc_default(1u, 16u, 16u, 4u, BM_MAT_HOMOG_BASIC);
    CHECK(bm_mat_homog_desc_check(&hm) == BM_OK, "homog valid");
    hm.dx = -1.0f;
    hm.macro_strain[2] = NAN;
    CHECK(bm_mat_homog_desc_check(&hm) == BM_ERR_NONFINITE, "homog NONFINITE > RANGE");
    hm.macro_strain[2] = 0.0f;
    CHECK(bm_mat_homog_desc_check(&hm) == BM_ERR_RANGE, "homog RANGE");
    hm.dx = 1.0f;
    float lam[256], mu[256], eps[768], ms[6];
    for (int i = 0; i < 256; i++) { lam[i] = 10.0f; mu[i] = 5.0f; }
    mu[0] = -1.0f; // RANGE
    lam[200] = NAN; // NONFINITE (must win!)
    CHECK(bm_cpu_mat_fft_homog_f32(&hm, lam, mu, eps, NULL, ms, NULL, NULL) ==
              BM_ERR_NONFINITE,
          "homog data NONFINITE > RANGE");
    lam[200] = 10.0f;
    CHECK(bm_cpu_mat_fft_homog_f32(&hm, lam, mu, eps, NULL, ms, NULL, NULL) ==
              BM_ERR_RANGE,
          "homog data RANGE");

    // Crystal plasticity: NONFINITE > RANGE on desc and data
    bm_mat_cp_desc cp = bm_mat_cp_desc_default(4u, 2u, BM_MAT_CP_FCC);
    CHECK(bm_mat_cp_desc_check(&cp) == BM_OK, "cp valid");
    cp.poisson_nu = 0.6f;
    cp.h0 = NAN;
    CHECK(bm_mat_cp_desc_check(&cp) == BM_ERR_NONFINITE, "cp NONFINITE > RANGE");
    cp.h0 = 100.0f;
    CHECK(bm_mat_cp_desc_check(&cp) == BM_ERR_RANGE, "cp RANGE");
    cp.poisson_nu = 0.3f;
    float ri[36], gi[48], vg[36], ro[36], go[48], so[24];
    memset(vg, 0, sizeof vg);
    for (int b = 0; b < 4; b++) {
        make_rot_zyx(0.1 * b, 0.2, 0.3, ri + b * 9);
        for (int a = 0; a < 12; a++) gi[b * 12 + a] = 50.0f;
    }
    gi[0] = -5.0f; // RANGE
    vg[35] = NAN;  // NONFINITE (must win!)
    CHECK(bm_cpu_mat_crystal_plast_f32(&cp, ri, gi, NULL, vg, ro, go, so, NULL,
                                       NULL, NULL) == BM_ERR_NONFINITE,
          "cp data NONFINITE > RANGE");
    vg[35] = 0.0f;
    CHECK(bm_cpu_mat_crystal_plast_f32(&cp, ri, gi, NULL, vg, ro, go, so, NULL,
                                       NULL, NULL) == BM_ERR_RANGE,
          "cp data RANGE g<=0");
    gi[0] = 50.0f;
    ri[0] = 2.0f; // non-orthogonal R -> RANGE
    CHECK(bm_cpu_mat_crystal_plast_f32(&cp, ri, gi, NULL, vg, ro, go, so, NULL,
                                       NULL, NULL) == BM_ERR_RANGE,
          "cp data RANGE bad R");
    CHECK(bm_cpu_mat_crystal_plast_f32(&cp, ri, gi, NULL, vg, ri, go, so, NULL,
                                       NULL, NULL) == BM_ERR_ARG,
          "cp overlap");

    // EAM: NONFINITE > RANGE
    bm_mat_eam_desc em = bm_mat_eam_desc_default(8u, 16u, 16u, 12.0f, 5.0f, 10.0f);
    CHECK(bm_mat_eam_desc_check(&em) == BM_OK, "eam valid");
    em.r_cut = 7.0f; // 2*r_cut > box_x
    em.rho_max = NAN;
    CHECK(bm_mat_eam_desc_check(&em) == BM_ERR_NONFINITE, "eam NONFINITE > RANGE");
    em.rho_max = 10.0f;
    CHECK(bm_mat_eam_desc_check(&em) == BM_ERR_RANGE, "eam RANGE 2*rc>box");

    // XRD: NONFINITE > RANGE on desc and data
    bm_mat_xrd_desc xd = bm_mat_xrd_desc_default(8u, 2u, 16u, BM_MAT_XRD_HIST);
    CHECK(bm_mat_xrd_desc_check(&xd) == BM_OK, "xrd valid");
    xd.r_max = -1.0f;
    CHECK(bm_mat_xrd_desc_check(&xd) == BM_ERR_RANGE, "xrd RANGE");
    xd.r_max = NAN;
    CHECK(bm_mat_xrd_desc_check(&xd) == BM_ERR_NONFINITE, "xrd NONFINITE");
    xd.r_max = 20.0f;
    float xp[24] = {0}, xff[32], xq[16], xout[16];
    uint32_t xsp[8] = {0, 1, 0, 1, 0, 1, 0, 1};
    for (int i = 0; i < 32; i++) xff[i] = 1.0f;
    for (int i = 0; i < 16; i++) xq[i] = 0.5f * i;
    xsp[0] = 99u; // RANGE
    xq[15] = NAN; // NONFINITE (must win!)
    CHECK(bm_cpu_mat_debye_xrd_f32(&xd, xp, xsp, xff, xq, xout, NULL, NULL) ==
              BM_ERR_NONFINITE,
          "xrd data NONFINITE > RANGE");
    xq[15] = 7.5f;
    CHECK(bm_cpu_mat_debye_xrd_f32(&xd, xp, xsp, xff, xq, xout, NULL, NULL) ==
              BM_ERR_RANGE,
          "xrd data RANGE bad species");
    CHECK(bm_cpu_mat_debye_xrd_f32(&xd, xp, NULL, xff, xq, xout, NULL, NULL) ==
              BM_ERR_ARG,
          "xrd multi-species NULL species");
}

// ---------------------------------------------------------------------------
// 2. Pillar 1 CPU Physics Proofs: Cahn-Hilliard
// ---------------------------------------------------------------------------

static void test_cpu_cahn_hilliard(void)
{
    uint64_t seed = 17401ull;
    // (a) Mass conservation & Lyapunov free-energy monotonicity (ASYM_01 and SYM_11)
    for (int pot = 0; pot < 2; pot++) {
        bm_mat_ch_desc d = bm_mat_ch_desc_default(
            1u, 1u, 64u, 64u, 1u,
            pot == 0 ? BM_MAT_CH_ASYM_01 : BM_MAT_CH_SYM_11);
        d.dt = 0.2f;
        d.kappa = 0.5f;
        d.well_w = 2.0f;
        d.s_stab = (pot == 0) ? 1.0f : 4.0f; // >= W/2 and >= 2W
        const size_t N = 64u * 64u;
        float *c0 = (float *)malloc(N * sizeof(float));
        float *c1 = (float *)malloc(N * sizeof(float));
        double mean0 = 0.0;
        for (size_t i = 0u; i < N; i++) {
            float base = (pot == 0) ? 0.5f : 0.0f;
            c0[i] = base + 0.15f * (float)(2.0 * rng_u01(&seed) - 1.0);
            mean0 += c0[i];
        }
        mean0 /= (double)N;
        double prev_fe = INFINITY;
        for (int s = 0; s < 20; s++) {
            bm_mat_info inf;
            CHECK(bm_cpu_mat_cahn_hilliard_f32(&d, c0, c1, NULL, &inf) == BM_OK,
                  "ch step %d pot %d", s, pot);
            CHECK(fabs(inf.mean_conc - mean0) < 1e-6,
                  "ch mass conservation err=%.3e", fabs(inf.mean_conc - mean0));
            if (s > 0) {
                CHECK(inf.free_energy <= prev_fe + 1e-5,
                      "ch Lyapunov violation pot=%d s=%d: %.6f > %.6f", pot, s,
                      inf.free_energy, prev_fe);
            }
            prev_fe = inf.free_energy;
            memcpy(c0, c1, N * sizeof(float));
        }
        free(c0);
        free(c1);
    }

    // (b) Exact linear-stability dispersion growth rate omega(k) = M*k^2*(-f''(c0) - kappa*k^2)
    {
        const uint32_t N = 64u;
        bm_mat_ch_desc d = bm_mat_ch_desc_default(1u, 1u, N, N, 20u, BM_MAT_CH_ASYM_01);
        d.dt = 1e-3f;
        d.mobility = 1.0f;
        d.kappa = 0.2f;
        d.well_w = 4.0f; // f''(0.5) = -W/4 = -1.0 -> -f''(0.5) = +1.0
        d.s_stab = 2.0f;
        d.dx = 1.0f;
        d.dy = 1.0f;
        const int mode_m = 4; // k = 2*pi*4 / 64 = pi/8 ~ 0.3927, -f'' - kappa*k^2 > 0!
        const double k = MAT_TWO_PI * mode_m / (double)N;
        const double k2 = k * k;
        const double omega = d.mobility * k2 * (0.25 * d.well_w - d.kappa * k2);
        const double eps = 1e-4;
        float *ci = (float *)malloc((size_t)N * N * sizeof(float));
        float *co1 = (float *)malloc((size_t)N * N * sizeof(float));
        float *co10 = (float *)malloc((size_t)N * N * sizeof(float));
        for (uint32_t y = 0u; y < N; y++) {
            for (uint32_t x = 0u; x < N; x++) {
                ci[y * N + x] = (float)(0.5 + eps * cos(k * (double)x));
            }
        }
        bm_mat_params p1 = {1u, 0u}, p10 = {10u, 0u};
        CHECK(bm_cpu_mat_cahn_hilliard_f32(&d, ci, co1, &p1, NULL) == BM_OK, "ch disp 1T");
        CHECK(bm_cpu_mat_cahn_hilliard_f32(&d, ci, co10, &p10, NULL) == BM_OK, "ch disp 10T");
        CHECK(rel_l2(co1, co10, (size_t)N * N) < 1e-6, "ch 1T==10T");
        double amp = 0.0;
        for (uint32_t x = 0u; x < N; x++) {
            amp += ((double)co1[x] - 0.5) * cos(k * (double)x);
        }
        amp *= 2.0 / (double)N;
        const double exp_growth = eps * exp(omega * (double)d.n_steps * d.dt);
        CHECK(fabs(amp - exp_growth) / exp_growth < 5e-3,
              "ch dispersion got=%.8e want=%.8e", amp, exp_growth);
        free(ci); free(co1); free(co10);
    }

    // (c) 3D Cahn-Hilliard mass conservation & 1T == 10T
    {
        bm_mat_ch_desc d = bm_mat_ch_desc_default(2u, 16u, 16u, 16u, 5u, BM_MAT_CH_ASYM_01);
        const size_t tot = 2u * 16u * 16u * 16u;
        float *ci = (float *)malloc(tot * sizeof(float));
        float *c1 = (float *)malloc(tot * sizeof(float));
        float *c10 = (float *)malloc(tot * sizeof(float));
        double m0 = 0.0;
        for (size_t i = 0u; i < tot; i++) {
            ci[i] = 0.5f + 0.1f * (float)(2.0 * rng_u01(&seed) - 1.0);
            m0 += ci[i];
        }
        m0 /= (double)tot;
        bm_mat_params p1 = {1u, 0u}, p10 = {10u, 0u};
        bm_mat_info inf;
        CHECK(bm_cpu_mat_cahn_hilliard_f32(&d, ci, c1, &p1, &inf) == BM_OK, "ch 3D 1T");
        CHECK(bm_cpu_mat_cahn_hilliard_f32(&d, ci, c10, &p10, NULL) == BM_OK, "ch 3D 10T");
        CHECK(fabs(inf.mean_conc - m0) < 1e-6, "ch 3D mass err=%.3e", fabs(inf.mean_conc - m0));
        CHECK(rel_l2(c1, c10, tot) < 1e-6, "ch 3D 1T==10T");
        free(ci); free(c1); free(c10);
    }
}

// ---------------------------------------------------------------------------
// 3. Pillar 2 CPU Physics Proofs: Allen-Cahn Grain Growth
// ---------------------------------------------------------------------------

static void test_cpu_allen_cahn(void)
{
    // (a) Exact flat-interface stationary profile: tanh(x / sqrt(2*kappa/alpha))
    {
        const uint32_t nx = 128u, ny = 8u;
        bm_mat_ac_desc d = bm_mat_ac_desc_default(1u, ny, nx, 1u, 40u);
        d.dt = 0.05f;
        d.mobility = 1.0f;
        d.kappa = 2.0f;
        d.alpha = 1.0f;
        d.beta = 1.0f;
        d.gamma = 0.0f;
        const double xi = sqrt(2.0 * d.kappa / d.alpha); // = 2.0
        float *ei = (float *)malloc((size_t)ny * nx * sizeof(float));
        float *eo = (float *)malloc((size_t)ny * nx * sizeof(float));
        for (uint32_t y = 0u; y < ny; y++) {
            for (uint32_t x = 0u; x < nx; x++) {
                double dx1 = (double)x - 32.0;
                double dx2 = (double)x - 96.0;
                double v = tanh(dx1 / xi) - tanh(dx2 / xi) - 1.0;
                ei[y * nx + x] = (float)v;
            }
        }
        CHECK(bm_cpu_mat_allen_cahn_f32(&d, ei, eo, NULL, NULL) == BM_OK, "ac tanh");
        double err = max_abs_diff(ei, eo, (size_t)ny * nx);
        CHECK(err < 2e-2, "ac flat tanh drift=%.3e", err);
        free(ei); free(eo);
    }

    // (b) Exact analytical shrinking-circle curvature law: R^2(t) = R0^2 - 2*L*kappa*t
    {
        const uint32_t N = 128u;
        bm_mat_ac_desc d = bm_mat_ac_desc_default(1u, N, N, 1u, 80u);
        d.dt = 0.05f;
        d.mobility = 1.0f;
        d.kappa = 1.0f;
        d.alpha = 0.5f;
        d.beta = 0.5f;
        d.gamma = 0.0f;
        const double xi = sqrt(2.0 * d.kappa / d.alpha);
        const double R0 = 28.0;
        float *e0 = (float *)malloc((size_t)N * N * sizeof(float));
        float *e1 = (float *)malloc((size_t)N * N * sizeof(float));
        float *e2 = (float *)malloc((size_t)N * N * sizeof(float));
        for (uint32_t y = 0u; y < N; y++) {
            for (uint32_t x = 0u; x < N; x++) {
                double r = hypot((double)x - 64.0, (double)y - 64.0);
                e0[y * N + x] = (float)tanh((R0 - r) / xi);
            }
        }
        // Evolve t1 = 4.0 (80 steps), then t2 = 12.0 (+160 steps)
        CHECK(bm_cpu_mat_allen_cahn_f32(&d, e0, e1, NULL, NULL) == BM_OK, "ac circ t1");
        d.n_steps = 160u;
        CHECK(bm_cpu_mat_allen_cahn_f32(&d, e1, e2, NULL, NULL) == BM_OK, "ac circ t2");
        double a1 = 0.0, a2 = 0.0;
        for (size_t i = 0u; i < (size_t)N * N; i++) {
            a1 += 0.5 * ((double)e1[i] + 1.0);
            a2 += 0.5 * ((double)e2[i] + 1.0);
        }
        double r1_sq = a1 / MAT_PI, r2_sq = a2 / MAT_PI;
        double dt_span = 160.0 * d.dt;
        double rate_got = (r1_sq - r2_sq) / dt_span;
        double rate_want = 2.0 * d.mobility * d.kappa;
        CHECK(fabs(rate_got - rate_want) / rate_want < 0.05,
              "ac shrinking circle d(R^2)/dt got=%.4f want=%.4f", rate_got,
              rate_want);
        free(e0); free(e1); free(e2);
    }

    // (c) Multi-order-parameter 2D + 3D & 1T == 10T parity
    {
        uint64_t seed = 17402ull;
        bm_mat_ac_desc d = bm_mat_ac_desc_default(8u, 16u, 16u, 6u, 5u);
        d.dt = 0.02f;
        const size_t tot = (size_t)d.n_orders * d.nz * d.ny * d.nx;
        float *ei = (float *)malloc(tot * sizeof(float));
        float *o1 = (float *)malloc(tot * sizeof(float));
        float *o10 = (float *)malloc(tot * sizeof(float));
        for (size_t i = 0u; i < tot; i++) ei[i] = (float)rng_u01(&seed);
        bm_mat_params p1 = {1u, 0u}, p10 = {10u, 0u};
        CHECK(bm_cpu_mat_allen_cahn_f32(&d, ei, o1, &p1, NULL) == BM_OK, "ac 3D 1T");
        CHECK(bm_cpu_mat_allen_cahn_f32(&d, ei, o10, &p10, NULL) == BM_OK, "ac 3D 10T");
        CHECK(rel_l2(o1, o10, tot) < 1e-6, "ac 3D 1T==10T");
        free(ei); free(o1); free(o10);
    }
}

// ---------------------------------------------------------------------------
// 4. Pillar 3 CPU Physics Proofs: FFT Lippmann-Schwinger Homogenization
// ---------------------------------------------------------------------------

static void test_cpu_fft_homog(void)
{
    const uint32_t N = 64u;
    const size_t vox = (size_t)N * N;
    float *lam = (float *)malloc(vox * sizeof(float));
    float *mu = (float *)malloc(vox * sizeof(float));
    float *eps = (float *)malloc(3u * vox * sizeof(float));
    float *sig = (float *)malloc(3u * vox * sizeof(float));
    float ms[6];

    // (a) Exact 1D laminate closed forms (Reuss series + Voigt parallel)
    const double l1 = 12.0, m1 = 4.0, l2 = 40.0, m2 = 16.0;
    for (uint32_t y = 0u; y < N; y++) {
        for (uint32_t x = 0u; x < N; x++) {
            int p2 = (x >= N / 2u);
            lam[y * N + x] = (float)(p2 ? l2 : l1);
            mu[y * N + x] = (float)(p2 ? m2 : m1);
        }
    }
    // Series uniaxial (normal to x): E_xx = 0.01 -> exact harmonic mean of (lam + 2*mu)
    bm_mat_homog_desc d = bm_mat_homog_desc_default(1u, N, N, 60u, BM_MAT_HOMOG_CG);
    d.macro_strain[0] = 0.01f;
    d.macro_strain[1] = 0.0f;
    d.macro_strain[2] = 0.0f;
    bm_mat_info inf;
    CHECK(bm_cpu_mat_fft_homog_f32(&d, lam, mu, eps, sig, ms, NULL, &inf) == BM_OK,
          "homog laminate series xx");
    const double c11_series = 2.0 / (1.0 / (l1 + 2.0 * m1) + 1.0 / (l2 + 2.0 * m2));
    CHECK(fabs((double)ms[0] - c11_series * 0.01) / (c11_series * 0.01) < 1e-5,
          "homog series xx got=%.6f want=%.6f", ms[0], c11_series * 0.01);
    CHECK(inf.eq_residual < 1e-5, "homog series xx eq_res=%.3e", inf.eq_residual);

    // Series shear: E_xy = 0.01 -> exact Reuss harmonic mean 2 / (0.5/m1 + 0.5/m2)
    d.macro_strain[0] = 0.0f;
    d.macro_strain[2] = 0.01f;
    CHECK(bm_cpu_mat_fft_homog_f32(&d, lam, mu, eps, NULL, ms, NULL, &inf) == BM_OK,
          "homog laminate shear");
    const double mu_reuss = 2.0 / (1.0 / m1 + 1.0 / m2);
    CHECK(fabs((double)ms[2] - 2.0 * mu_reuss * 0.01) / (2.0 * mu_reuss * 0.01) < 1e-5,
          "homog Reuss shear got=%.6f want=%.6f", ms[2], 2.0 * mu_reuss * 0.01);

    // Parallel Voigt (layers along y, zero lambda, uniaxial E_xx = 0.01)
    for (uint32_t y = 0u; y < N; y++) {
        for (uint32_t x = 0u; x < N; x++) {
            int p2 = (y >= N / 2u);
            lam[y * N + x] = 0.0f;
            mu[y * N + x] = (float)(p2 ? m2 : m1);
        }
    }
    d.macro_strain[0] = 0.01f;
    d.macro_strain[2] = 0.0f;
    CHECK(bm_cpu_mat_fft_homog_f32(&d, lam, mu, eps, NULL, ms, NULL, &inf) == BM_OK,
          "homog laminate Voigt");
    const double mu_voigt = 0.5 * (m1 + m2);
    CHECK(fabs((double)ms[0] - 2.0 * mu_voigt * 0.01) / (2.0 * mu_voigt * 0.01) < 1e-5,
          "homog Voigt xx got=%.6f want=%.6f", ms[0], 2.0 * mu_voigt * 0.01);

    // (b) Circular inclusion composite: strict Voigt-Reuss bounds, BASIC == CG, 1T == 10T
    double f2 = 0.0;
    for (uint32_t y = 0u; y < N; y++) {
        for (uint32_t x = 0u; x < N; x++) {
            double r = hypot((double)x - 32.0, (double)y - 32.0);
            int inc = (r < 18.0);
            if (inc) f2 += 1.0;
            lam[y * N + x] = (float)(inc ? 50.0 : 10.0);
            mu[y * N + x] = (float)(inc ? 25.0 : 5.0);
        }
    }
    f2 /= (double)vox;
    const double f1 = 1.0 - f2;
    const double m_reuss = 1.0 / (f1 / 5.0 + f2 / 25.0);
    const double m_voigt = f1 * 5.0 + f2 * 25.0;
    d.macro_strain[0] = 0.0f; d.macro_strain[1] = 0.0f; d.macro_strain[2] = 0.01f;
    d.solver = BM_MAT_HOMOG_CG; d.n_iters = 40u;
    float ms_cg[6], ms_bas[6];
    float *eps_b = (float *)malloc(3u * vox * sizeof(float));
    bm_mat_params p1 = {1u, 0u}, p10 = {10u, 0u};
    CHECK(bm_cpu_mat_fft_homog_f32(&d, lam, mu, eps, NULL, ms_cg, &p1, &inf) == BM_OK,
          "homog comp CG 1T");
    double mu_eff = (double)ms_cg[2] / (2.0 * 0.01);
    CHECK(mu_eff >= m_reuss - 1e-4 && mu_eff <= m_voigt + 1e-4,
          "homog Voigt-Reuss bound: %.4f not in [%.4f, %.4f]", mu_eff, m_reuss, m_voigt);
    CHECK(inf.eq_residual < 1e-4, "homog comp CG eq_res=%.3e", inf.eq_residual);

    d.solver = BM_MAT_HOMOG_BASIC; d.n_iters = 120u;
    CHECK(bm_cpu_mat_fft_homog_f32(&d, lam, mu, eps_b, NULL, ms_bas, &p10, &inf) == BM_OK,
          "homog comp BASIC 10T");
    CHECK(fabs(ms_cg[2] - ms_bas[2]) / fabs(ms_cg[2]) < 1e-4,
          "homog BASIC==CG: %.6f vs %.6f", ms_bas[2], ms_cg[2]);
    CHECK(inf.eq_residual < 1e-4, "homog comp BASIC eq_res=%.3e", inf.eq_residual);

    // (c) 3D homogenization (16^3) BASIC & CG
    bm_mat_homog_desc d3 = bm_mat_homog_desc_default(16u, 16u, 16u, 25u, BM_MAT_HOMOG_CG);
    d3.macro_strain[0] = 0.01f; d3.macro_strain[5] = 0.005f;
    const size_t v3 = 16u * 16u * 16u;
    float *l3 = (float *)malloc(v3 * sizeof(float));
    float *m3 = (float *)malloc(v3 * sizeof(float));
    float *e3 = (float *)malloc(6u * v3 * sizeof(float));
    for (uint32_t z = 0u; z < 16u; z++) {
        for (uint32_t y = 0u; y < 16u; y++) {
            for (uint32_t x = 0u; x < 16u; x++) {
                int inc = (x < 8u && y < 8u && z < 8u);
                size_t o = ((size_t)z * 16u + y) * 16u + x;
                l3[o] = inc ? 40.0f : 12.0f;
                m3[o] = inc ? 20.0f : 6.0f;
            }
        }
    }
    CHECK(bm_cpu_mat_fft_homog_f32(&d3, l3, m3, e3, NULL, ms, NULL, &inf) == BM_OK,
          "homog 3D CG");
    CHECK(inf.eq_residual < 1e-4, "homog 3D CG eq_res=%.3e", inf.eq_residual);

    free(lam); free(mu); free(eps); free(sig); free(eps_b);
    free(l3); free(m3); free(e3);
}

// ---------------------------------------------------------------------------
// 5. Pillar 4 CPU Physics Proofs: Crystal Plasticity
// ---------------------------------------------------------------------------

static void cp_double_ref(const bm_mat_cp_desc *d, const float *ri,
                          const float *gi, const float *si, const float *vg,
                          double *ro, double *go, double *so, double *dpo)
{
    static const double fcc_m[12][3] = {
        {1,1,1},{1,1,1},{1,1,1},{-1,1,1},{-1,1,1},{-1,1,1},
        {1,-1,1},{1,-1,1},{1,-1,1},{1,1,-1},{1,1,-1},{1,1,-1}};
    static const double fcc_s[12][3] = {
        {0,1,-1},{-1,0,1},{1,-1,0},{0,1,-1},{1,0,1},{-1,-1,0},
        {0,1,1},{-1,0,1},{1,1,0},{0,1,1},{1,0,1},{1,-1,0}};
    static const double bcc_m[12][3] = {
        {0,1,1},{0,1,1},{0,1,-1},{0,1,-1},{1,0,1},{1,0,1},
        {1,0,-1},{1,0,-1},{1,1,0},{1,1,0},{1,-1,0},{1,-1,0}};
    static const double bcc_s[12][3] = {
        {1,-1,1},{-1,-1,1},{1,1,1},{-1,1,1},{-1,1,1},{-1,-1,1},
        {1,1,1},{1,-1,1},{-1,1,1},{-1,1,-1},{1,1,1},{1,1,-1}};
    const double inv_s6 = 1.0 / sqrt(6.0);
    const double (*mt)[3] = (d->lattice == BM_MAT_CP_FCC) ? fcc_m : bcc_m;
    const double (*st)[3] = (d->lattice == BM_MAT_CP_FCC) ? fcc_s : bcc_s;
    double p[12][6], q[12][3];
    for (int a = 0; a < 12; a++) {
        double s0 = st[a][0], s1 = st[a][1], s2 = st[a][2];
        double m0 = mt[a][0], m1 = mt[a][1], m2 = mt[a][2];
        p[a][0] = s0 * m0 * inv_s6;
        p[a][1] = s1 * m1 * inv_s6;
        p[a][2] = s2 * m2 * inv_s6;
        p[a][3] = 0.5 * (s1 * m2 + s2 * m1) * inv_s6;
        p[a][4] = 0.5 * (s0 * m2 + s2 * m0) * inv_s6;
        p[a][5] = 0.5 * (s0 * m1 + s1 * m0) * inv_s6;
        q[a][0] = 0.5 * (s2 * m1 - s1 * m2) * inv_s6;
        q[a][1] = 0.5 * (s0 * m2 - s2 * m0) * inv_s6;
        q[a][2] = 0.5 * (s1 * m0 - s0 * m1) * inv_s6;
    }
    const double E = d->young_e, nu = d->poisson_nu;
    const double mu = E / (2.0 * (1.0 + nu));
    const double lam = E * nu / ((1.0 + nu) * (1.0 - 2.0 * nu));
    const double inv_m = 1.0 / d->rate_sens_m;
    const double g_min = fmax(1e-7 * d->g_sat, 1e-30);
    const int per_step = (d->flags & BM_MAT_CP_VEL_GRAD_PER_STEP) != 0u;

    for (uint32_t b = 0u; b < d->n_grains; b++) {
        double R[9], g[12], sc[6] = {0}, dpc[6] = {0};
        for (int i = 0; i < 9; i++) R[i] = ri[b * 9 + i];
        for (int a = 0; a < 12; a++) g[a] = gi[b * 12 + a];
        if (si != NULL) {
            double sl[6], M[9];
            for (int i = 0; i < 6; i++) sl[i] = si[b * 6 + i];
            for (int j = 0; j < 3; j++) {
                M[0 + j] = sl[0]*R[j] + sl[5]*R[3+j] + sl[4]*R[6+j];
                M[3 + j] = sl[5]*R[j] + sl[1]*R[3+j] + sl[3]*R[6+j];
                M[6 + j] = sl[4]*R[j] + sl[3]*R[3+j] + sl[2]*R[6+j];
            }
            sc[0] = R[0]*M[0]+R[3]*M[3]+R[6]*M[6];
            sc[1] = R[1]*M[1]+R[4]*M[4]+R[7]*M[7];
            sc[2] = R[2]*M[2]+R[5]*M[5]+R[8]*M[8];
            sc[3] = R[1]*M[2]+R[4]*M[5]+R[7]*M[8];
            sc[4] = R[0]*M[2]+R[3]*M[5]+R[6]*M[8];
            sc[5] = R[0]*M[1]+R[3]*M[4]+R[6]*M[7];
        }
        for (uint32_t step = 0u; step < d->n_steps; step++) {
            const float *vp =
                vg + (per_step ? ((size_t)b * d->n_steps + step) * 9u
                               : (size_t)b * 9u);
            double L[9], LR[9], Lc[9];
            for (int i = 0; i < 9; i++) L[i] = vp[i];
            for (int i = 0; i < 3; i++)
                for (int j = 0; j < 3; j++)
                    LR[i*3+j] = L[i*3]*R[j] + L[i*3+1]*R[3+j] + L[i*3+2]*R[6+j];
            for (int i = 0; i < 3; i++)
                for (int j = 0; j < 3; j++)
                    Lc[i*3+j] = R[i]*LR[j] + R[3+i]*LR[3+j] + R[6+i]*LR[6+j];
            double Dc[6] = {Lc[0], Lc[4], Lc[8], 0.5*(Lc[5]+Lc[7]), 0.5*(Lc[2]+Lc[6]), 0.5*(Lc[1]+Lc[3])};
            double Wc[3] = {0.5*(Lc[7]-Lc[5]), 0.5*(Lc[2]-Lc[6]), 0.5*(Lc[3]-Lc[1])};
            double ltr = lam * d->dt * (Dc[0]+Dc[1]+Dc[2]);
            double stv[6];
            for (int i = 0; i < 6; i++)
                stv[i] = sc[i] + 2.0 * mu * d->dt * Dc[i] + (i < 3 ? ltr : 0.0);
            double dp0[6] = {0}, wp[3] = {0}, hdg[12], shdg = 0.0;
            for (int a = 0; a < 12; a++) {
                double tau = stv[0]*p[a][0] + stv[1]*p[a][1] + stv[2]*p[a][2] +
                             2.0*(stv[3]*p[a][3] + stv[4]*p[a][4] + stv[5]*p[a][5]);
                double rat = fabs(tau) / g[a];
                double dga = rat > 0.0 ? fmin(d->gamma0_dot * d->dt * pow(rat, inv_m), (double)d->max_slip_inc) : 0.0;
                double dg = tau < 0.0 ? -dga : dga;
                for (int i = 0; i < 6; i++) dp0[i] += dg * p[a][i];
                for (int i = 0; i < 3; i++) wp[i] += dg * q[a][i];
                double diff = 1.0 - g[a] / d->g_sat;
                double ha = (d->voce_a == 0.0f) ? (double)d->h0
                                                : (fabs(diff) > 0.0 ? d->h0 * pow(fabs(diff), d->voce_a) : 0.0);
                if (diff < 0.0) ha = -ha;
                hdg[a] = ha * dga;
                shdg += hdg[a];
            }
            for (int i = 0; i < 6; i++) sc[i] = stv[i] - 2.0 * mu * dp0[i];
            for (int a = 0; a < 12; a++) {
                g[a] = fmax(g[a] + d->latent_q * shdg + (1.0 - d->latent_q) * hdg[a], g_min);
            }
            double w[3] = {d->dt*Wc[0]-wp[0], d->dt*Wc[1]-wp[1], d->dt*Wc[2]-wp[2]};
            double th = sqrt(w[0]*w[0]+w[1]*w[1]+w[2]*w[2]);
            double cA = th < 1e-4 ? (1.0 - th*th/6.0) : (sin(th)/th);
            double cB = th < 1e-4 ? (0.5 - th*th/24.0) : ((1.0 - cos(th))/(th*th));
            double dR[9] = {
                1.0-cB*(w[1]*w[1]+w[2]*w[2]), cB*w[0]*w[1]-cA*w[2], cB*w[0]*w[2]+cA*w[1],
                cB*w[0]*w[1]+cA*w[2], 1.0-cB*(w[0]*w[0]+w[2]*w[2]), cB*w[1]*w[2]-cA*w[0],
                cB*w[0]*w[2]-cA*w[1], cB*w[1]*w[2]+cA*w[0], 1.0-cB*(w[0]*w[0]+w[1]*w[1])};
            double Rn[9];
            for (int i = 0; i < 3; i++)
                for (int j = 0; j < 3; j++)
                    Rn[i*3+j] = R[i*3]*dR[j] + R[i*3+1]*dR[3+j] + R[i*3+2]*dR[6+j];
            memcpy(R, Rn, sizeof R);
            if (step + 1u == d->n_steps) {
                for (int i = 0; i < 6; i++) dpc[i] = dp0[i] / d->dt;
            }
        }
        double M[9];
        for (int i = 0; i < 3; i++) {
            M[i*3+0] = R[i*3]*sc[0]+R[i*3+1]*sc[5]+R[i*3+2]*sc[4];
            M[i*3+1] = R[i*3]*sc[5]+R[i*3+1]*sc[1]+R[i*3+2]*sc[3];
            M[i*3+2] = R[i*3]*sc[4]+R[i*3+1]*sc[3]+R[i*3+2]*sc[2];
        }
        so[b*6+0] = M[0]*R[0]+M[1]*R[1]+M[2]*R[2];
        so[b*6+1] = M[3]*R[3]+M[4]*R[4]+M[5]*R[5];
        so[b*6+2] = M[6]*R[6]+M[7]*R[7]+M[8]*R[8];
        so[b*6+3] = M[3]*R[6]+M[4]*R[7]+M[5]*R[8];
        so[b*6+4] = M[0]*R[6]+M[1]*R[7]+M[2]*R[8];
        so[b*6+5] = M[0]*R[3]+M[1]*R[4]+M[2]*R[5];
        if (dpo != NULL) {
            for (int i = 0; i < 3; i++) {
                M[i*3+0] = R[i*3]*dpc[0]+R[i*3+1]*dpc[5]+R[i*3+2]*dpc[4];
                M[i*3+1] = R[i*3]*dpc[5]+R[i*3+1]*dpc[1]+R[i*3+2]*dpc[3];
                M[i*3+2] = R[i*3]*dpc[4]+R[i*3+1]*dpc[3]+R[i*3+2]*dpc[2];
            }
            dpo[b*6+0] = M[0]*R[0]+M[1]*R[1]+M[2]*R[2];
            dpo[b*6+1] = M[3]*R[3]+M[4]*R[4]+M[5]*R[5];
            dpo[b*6+2] = M[6]*R[6]+M[7]*R[7]+M[8]*R[8];
            dpo[b*6+3] = M[3]*R[6]+M[4]*R[7]+M[5]*R[8];
            dpo[b*6+4] = M[0]*R[6]+M[1]*R[7]+M[2]*R[8];
            dpo[b*6+5] = M[0]*R[3]+M[1]*R[4]+M[2]*R[5];
        }
        memcpy(ro + b * 9, R, sizeof R);
        memcpy(go + b * 12, g, sizeof g);
    }
}

static void test_cpu_crystal_plast(void)
{
    // (a) Exact uniaxial Schmid law check on FCC grain at R = I under [1, 0, 0] stress
    {
        bm_mat_cp_desc d = bm_mat_cp_desc_default(1u, 1u, BM_MAT_CP_FCC);
        d.dt = 1e-4f; d.rate_sens_m = 0.25f; d.gamma0_dot = 1.0f;
        float ri[9] = {1,0,0, 0,1,0, 0,0,1};
        float gi[12], si[6] = {100.0f, 0, 0, 0, 0, 0}, vg[9] = {0};
        for (int a = 0; a < 12; a++) gi[a] = 100.0f;
        // Make only slip system 1 ((-1,0,1)/sqrt(2), (1,1,1)/sqrt(3)) soft so it dominates!
        // Its Schmid factor along [1,0,0] is |s_x * m_x| = 1/sqrt(6).
        for (int a = 0; a < 12; a++) gi[a] = 1e6f;
        gi[1] = 100.0f;
        float ro[9], go[12], so[6], dpo[6];
        CHECK(bm_cpu_mat_crystal_plast_f32(&d, ri, gi, si, vg, ro, go, so, dpo, NULL, NULL) == BM_OK,
              "cp schmid");
        double sf = 1.0 / sqrt(6.0);
        double gdot_want = -d.gamma0_dot * pow(sf, 4.0); // s_x*m_x = -1/sqrt(6)
        double dpxx_want = gdot_want * (-sf);
        CHECK(fabs((double)dpo[0] - dpxx_want) / fabs(dpxx_want) < 1e-5,
              "cp Schmid Dp_xx got=%.6e want=%.6e", dpo[0], dpxx_want);
        CHECK(fabs(dpo[0] + dpo[1] + dpo[2]) < 1e-6, "cp Schmid tr(Dp)=0");
    }

    // (b) Pure-double parity, tr(Dp) == 0, SO(3) orthogonality, FCC & BCC, 1T == 10T
    uint64_t seed = 17404ull;
    for (int lat = 0; lat < 2; lat++) {
        const uint32_t B = 67u; // non-multiple of 4
        bm_mat_cp_desc d = bm_mat_cp_desc_default(
            B, 32u, lat == 0 ? BM_MAT_CP_FCC : BM_MAT_CP_BCC);
        d.dt = 1e-3f; d.rate_sens_m = 0.1f;
        float *ri = (float *)malloc((size_t)B * 9u * sizeof(float));
        float *gi = (float *)malloc((size_t)B * 12u * sizeof(float));
        float *vg = (float *)malloc((size_t)B * 9u * sizeof(float));
        float *ro1 = (float *)malloc((size_t)B * 9u * sizeof(float));
        float *go1 = (float *)malloc((size_t)B * 12u * sizeof(float));
        float *so1 = (float *)malloc((size_t)B * 6u * sizeof(float));
        float *dp1 = (float *)malloc((size_t)B * 6u * sizeof(float));
        float *ro10 = (float *)malloc((size_t)B * 9u * sizeof(float));
        float *go10 = (float *)malloc((size_t)B * 12u * sizeof(float));
        float *so10 = (float *)malloc((size_t)B * 6u * sizeof(float));
        float *dp10 = (float *)malloc((size_t)B * 6u * sizeof(float));
        double *rod = (double *)malloc((size_t)B * 9u * sizeof(double));
        double *god = (double *)malloc((size_t)B * 12u * sizeof(double));
        double *sod = (double *)malloc((size_t)B * 6u * sizeof(double));
        double *dpd = (double *)malloc((size_t)B * 6u * sizeof(double));

        for (uint32_t b = 0u; b < B; b++) {
            make_rot_zyx(rng_u01(&seed) * 6.0, rng_u01(&seed) * 3.0,
                         rng_u01(&seed) * 6.0, ri + b * 9u);
            for (int a = 0; a < 12; a++) gi[b * 12u + a] = 45.0f + 5.0f * (float)rng_u01(&seed);
            // Volume-preserving uniaxial tension + shear + spin
            float ed = 0.05f + 0.02f * (float)rng_u01(&seed);
            float sh = 0.03f * (float)(2.0 * rng_u01(&seed) - 1.0);
            float sp = 0.1f * (float)(2.0 * rng_u01(&seed) - 1.0);
            float *v = vg + b * 9u;
            v[0] = ed; v[1] = sh - sp; v[2] = 0.01f;
            v[3] = sh + sp; v[4] = -0.5f * ed; v[5] = -0.01f;
            v[6] = -0.01f; v[7] = 0.01f; v[8] = -0.5f * ed;
        }
        bm_mat_params p1 = {1u, 0u}, p10 = {10u, 0u};
        bm_mat_info inf;
        CHECK(bm_cpu_mat_crystal_plast_f32(&d, ri, gi, NULL, vg, ro1, go1, so1, dp1, &p1, &inf) == BM_OK,
              "cp 1T lat=%d", lat);
        CHECK(bm_cpu_mat_crystal_plast_f32(&d, ri, gi, NULL, vg, ro10, go10, so10, dp10, &p10, NULL) == BM_OK,
              "cp 10T lat=%d", lat);
        cp_double_ref(&d, ri, gi, NULL, vg, rod, god, sod, dpd);

        float *sod_f = (float *)malloc((size_t)B * 6u * sizeof(float));
        float *rod_f = (float *)malloc((size_t)B * 9u * sizeof(float));
        for (size_t i = 0u; i < (size_t)B * 6u; i++) sod_f[i] = (float)sod[i];
        for (size_t i = 0u; i < (size_t)B * 9u; i++) rod_f[i] = (float)rod[i];

        CHECK(rel_l2(so1, sod_f, (size_t)B * 6u) < 1e-5,
              "cp double stress parity lat=%d err=%.3e", lat, rel_l2(so1, sod_f, (size_t)B * 6u));
        CHECK(rel_l2(ro1, rod_f, (size_t)B * 9u) < 1e-5,
              "cp double R parity lat=%d err=%.3e", lat, rel_l2(ro1, rod_f, (size_t)B * 9u));
        CHECK(rel_l2(so1, so10, (size_t)B * 6u) < 1e-6, "cp 1T==10T");
        CHECK(inf.max_rot_orth_err < 1e-5, "cp SO(3) orth=%.3e", inf.max_rot_orth_err);
        for (uint32_t b = 0u; b < B; b++) {
            float tr = dp1[b * 6u + 0u] + dp1[b * 6u + 1u] + dp1[b * 6u + 2u];
            CHECK(fabsf(tr) < 1e-5f, "cp tr(Dp) b=%u tr=%.3e", b, tr);
            const float *r = ro1 + b * 9u;
            double det = (double)r[0]*(r[4]*r[8]-r[5]*r[7]) - (double)r[1]*(r[3]*r[8]-r[5]*r[6]) + (double)r[2]*(r[3]*r[7]-r[4]*r[6]);
            CHECK(fabs(det - 1.0) < 1e-5, "cp det(R)=%.6f", det);
        }
        free(ri); free(gi); free(vg); free(ro1); free(go1); free(so1); free(dp1);
        free(ro10); free(go10); free(so10); free(dp10);
        free(rod); free(god); free(sod); free(dpd); free(sod_f); free(rod_f);
    }
}

// ---------------------------------------------------------------------------
// 6. Pillar 5 CPU Physics Proofs: EAM Many-Body Potentials
// ---------------------------------------------------------------------------

static double eval_hermite_d(const float *y, uint32_t K, double xmax,
                             int zero_end, int clamp_lin, double x,
                             double *der_o)
{
    double h = xmax / (double)(K - 1u);
    if (x <= 0.0) {
        double m0 = -1.5 * y[0] + 2.0 * y[1] - 0.5 * y[2];
        if (der_o) *der_o = m0 / h;
        return y[0];
    }
    double u = x / h;
    if (u >= (double)(K - 1u)) {
        if (clamp_lin) {
            double me = zero_end ? 0.0 : (1.5*y[K-1]-2.0*y[K-2]+0.5*y[K-3]);
            if (der_o) *der_o = me / h;
            return (double)y[K - 1u] + (me / h) * (x - xmax);
        }
        if (der_o) *der_o = 0.0;
        return 0.0;
    }
    uint32_t k = (uint32_t)u;
    if (k + 1u >= K) k = K - 2u;
    double t = u - (double)k;
    double m0 = (k == 0u) ? (-1.5*y[0]+2.0*y[1]-0.5*y[2]) : (0.5*(y[k+1]-y[k-1]));
    double m1 = (k + 1u == K - 1u)
                    ? (zero_end ? 0.0 : (1.5*y[K-1]-2.0*y[K-2]+0.5*y[K-3]))
                    : (0.5*(y[k+2]-y[k]));
    double dy = (double)y[k + 1u] - (double)y[k];
    double c0 = y[k], c1 = m0, c2 = 3.0*dy - 2.0*m0 - m1, c3 = -2.0*dy + m0 + m1;
    if (der_o) *der_o = (c1 + t * (2.0 * c2 + 3.0 * c3 * t)) / h;
    return c0 + t * (c1 + t * (c2 + t * c3));
}

static void eam_double_ref(const bm_mat_eam_desc *d, const float *pos,
                           const float *phi_t, const float *rho_t,
                           const float *emb_t, double *f_out, double *e_out,
                           double vir_out[6])
{
    const uint32_t N = d->n_atoms;
    double *rho = (double *)calloc(N, sizeof(double));
    double *Fi = (double *)calloc(N, sizeof(double));
    double *fp = (double *)calloc(N, sizeof(double));
    double L[3] = {d->box_x, d->box_y, d->box_z};
    for (uint32_t i = 0u; i < N; i++) {
        for (uint32_t j = 0u; j < N; j++) {
            if (i == j) continue;
            double dx = (double)pos[i*3+0] - pos[j*3+0]; dx -= L[0] * rint(dx / L[0]);
            double dy = (double)pos[i*3+1] - pos[j*3+1]; dy -= L[1] * rint(dy / L[1]);
            double dz = (double)pos[i*3+2] - pos[j*3+2]; dz -= L[2] * rint(dz / L[2]);
            double r = sqrt(dx*dx + dy*dy + dz*dz);
            if (r > 0.0 && r < d->r_cut) {
                rho[i] += eval_hermite_d(rho_t, d->n_r, d->r_cut, 1, 0, r, NULL);
            }
        }
        Fi[i] = eval_hermite_d(emb_t, d->n_rho, d->rho_max, 0, 1, rho[i], &fp[i]);
    }
    memset(vir_out, 0, 6u * sizeof(double));
    for (uint32_t i = 0u; i < N; i++) {
        double fx = 0.0, fy = 0.0, fz = 0.0, ep = 0.0;
        for (uint32_t j = 0u; j < N; j++) {
            if (i == j) continue;
            double dx = (double)pos[i*3+0] - pos[j*3+0]; dx -= L[0] * rint(dx / L[0]);
            double dy = (double)pos[i*3+1] - pos[j*3+1]; dy -= L[1] * rint(dy / L[1]);
            double dz = (double)pos[i*3+2] - pos[j*3+2]; dz -= L[2] * rint(dz / L[2]);
            double r = sqrt(dx*dx + dy*dy + dz*dz);
            if (r > 0.0 && r < d->r_cut) {
                double dp = 0.0, dr = 0.0;
                double pv = eval_hermite_d(phi_t, d->n_r, d->r_cut, 1, 0, r, &dp);
                (void)eval_hermite_d(rho_t, d->n_r, d->r_cut, 1, 0, r, &dr);
                double gij = -(dp + (fp[i] + fp[j]) * dr) / r;
                double lfx = gij * dx, lfy = gij * dy, lfz = gij * dz;
                fx += lfx; fy += lfy; fz += lfz; ep += pv;
                vir_out[0] += 0.5 * dx * lfx; vir_out[1] += 0.5 * dy * lfy;
                vir_out[2] += 0.5 * dz * lfz; vir_out[3] += 0.5 * dx * lfy;
                vir_out[4] += 0.5 * dx * lfz; vir_out[5] += 0.5 * dy * lfz;
            }
        }
        f_out[i*3+0] = fx; f_out[i*3+1] = fy; f_out[i*3+2] = fz;
        e_out[i] = Fi[i] + 0.5 * ep;
    }
    free(rho); free(Fi); free(fp);
}

static void test_cpu_eam(void)
{
    uint64_t seed = 17405ull;
    const uint32_t nc = 4u; // 4*4^3 = 256 atoms, L = 14.46, rc = 4.6 -> 3x3x3 cells!
    const uint32_t N = 4u * nc * nc * nc;
    const double a = 3.615;
    bm_mat_eam_desc d = bm_mat_eam_desc_default(N, 512u, 512u, (float)(nc * a), 4.6f, 20.0f);
    float *pos = (float *)malloc((size_t)N * 3u * sizeof(float));
    float *phi = (float *)malloc(d.n_r * sizeof(float));
    float *rho = (float *)malloc(d.n_r * sizeof(float));
    float *emb = (float *)malloc(d.n_rho * sizeof(float));
    float *f1 = (float *)malloc((size_t)N * 3u * sizeof(float));
    float *e1 = (float *)malloc((size_t)N * sizeof(float));
    float *f10 = (float *)malloc((size_t)N * 3u * sizeof(float));
    float *e10 = (float *)malloc((size_t)N * sizeof(float));
    float vir1[6], vir10[6];
    build_cu_eam_tables(d.n_r, d.n_rho, d.r_cut, d.rho_max, phi, rho, emb);
    build_fcc_lattice(nc, a, pos, &seed, 0.18);

    bm_mat_params p1 = {1u, 0u}, p10 = {10u, 0u};
    bm_mat_info inf;
    CHECK(bm_cpu_mat_eam_f32(&d, pos, phi, rho, emb, f1, e1, vir1, &p1, &inf) == BM_OK, "eam 1T");
    CHECK(bm_cpu_mat_eam_f32(&d, pos, phi, rho, emb, f10, e10, vir10, &p10, NULL) == BM_OK, "eam 10T");
    CHECK(rel_l2(f1, f10, (size_t)N * 3u) < 1e-6, "eam F 1T==10T");
    CHECK(rel_l2(e1, e10, N) < 1e-6, "eam E 1T==10T");

    // (a) Pure-double O(N^2) reference parity
    double *fd = (double *)malloc((size_t)N * 3u * sizeof(double));
    double *ed = (double *)malloc((size_t)N * sizeof(double));
    double vd[6];
    eam_double_ref(&d, pos, phi, rho, emb, fd, ed, vd);
    float *fdf = (float *)malloc((size_t)N * 3u * sizeof(float));
    float *edf = (float *)malloc((size_t)N * sizeof(float));
    float vdf[6];
    for (size_t i = 0u; i < (size_t)N * 3u; i++) fdf[i] = (float)fd[i];
    for (size_t i = 0u; i < N; i++) edf[i] = (float)ed[i];
    for (int m = 0; m < 6; m++) vdf[m] = (float)vd[m];
    CHECK(rel_l2(f1, fdf, (size_t)N * 3u) < 1e-5, "eam double F err=%.3e", rel_l2(f1, fdf, (size_t)N * 3u));
    CHECK(rel_l2(e1, edf, N) < 1e-5, "eam double E err=%.3e", rel_l2(e1, edf, N));
    CHECK(rel_l2(vir1, vdf, 6u) < 1e-5, "eam double vir err=%.3e", rel_l2(vir1, vdf, 6u));

    // (b) Exact Newton's 3rd Law: sum_i F_i == 0
    double sumf[3] = {0, 0, 0};
    for (uint32_t i = 0u; i < N; i++) {
        sumf[0] += f1[i * 3u + 0u];
        sumf[1] += f1[i * 3u + 1u];
        sumf[2] += f1[i * 3u + 2u];
    }
    CHECK(fmax(fabs(sumf[0]), fmax(fabs(sumf[1]), fabs(sumf[2]))) < 1e-4,
          "eam Newton 3rd law sumF=(%.3e, %.3e, %.3e)", sumf[0], sumf[1], sumf[2]);

    // (c) Central finite differences on analytic forces (6 perturbed coordinates)
    const double delta = 5e-4;
    for (int test_i = 0; test_i < 6; test_i++) {
        uint32_t ai = (uint32_t)(test_i * 37u) % N;
        int ax = test_i % 3;
        float orig = pos[ai * 3u + ax];
        float xp = (float)((double)orig + delta);
        float xm = (float)((double)orig - delta);
        pos[ai * 3u + ax] = xp;
        eam_double_ref(&d, pos, phi, rho, emb, fd, ed, vd);
        double ep = 0.0; for (uint32_t i = 0u; i < N; i++) ep += ed[i];
        pos[ai * 3u + ax] = xm;
        eam_double_ref(&d, pos, phi, rho, emb, fd, ed, vd);
        double em = 0.0; for (uint32_t i = 0u; i < N; i++) em += ed[i];
        pos[ai * 3u + ax] = orig;
        double f_fd = -(ep - em) / ((double)xp - (double)xm);
        double f_an = f1[ai * 3u + ax];
        CHECK(fabs(f_an - f_fd) / (fabs(f_fd) + 1e-3) < 1e-4,
              "eam FD atom=%u ax=%d an=%.6f fd=%.6f", ai, ax, f_an, f_fd);
    }

    // (d) Exact Virial Theorem: tr(W) == -dE/d(eps) under uniform dilation
    {
        const double eps_s = 1e-4;
        float *pos_s = (float *)malloc((size_t)N * 3u * sizeof(float));
        bm_mat_eam_desc ds = d;
        ds.box_x = (float)(d.box_x * (1.0 + eps_s));
        ds.box_y = (float)(d.box_y * (1.0 + eps_s));
        ds.box_z = (float)(d.box_z * (1.0 + eps_s));
        for (size_t i = 0u; i < (size_t)N * 3u; i++) pos_s[i] = (float)(pos[i] * (1.0 + eps_s));
        eam_double_ref(&ds, pos_s, phi, rho, emb, fd, ed, vd);
        double ep = 0.0; for (uint32_t i = 0u; i < N; i++) ep += ed[i];

        ds.box_x = (float)(d.box_x * (1.0 - eps_s));
        ds.box_y = (float)(d.box_y * (1.0 - eps_s));
        ds.box_z = (float)(d.box_z * (1.0 - eps_s));
        for (size_t i = 0u; i < (size_t)N * 3u; i++) pos_s[i] = (float)(pos[i] * (1.0 - eps_s));
        eam_double_ref(&ds, pos_s, phi, rho, emb, fd, ed, vd);
        double em = 0.0; for (uint32_t i = 0u; i < N; i++) em += ed[i];
        free(pos_s);

        double tr_w = (double)vir1[0] + vir1[1] + vir1[2];
        double dE_deps = -(ep - em) / (2.0 * eps_s);
        CHECK(fabs(tr_w - dE_deps) / (fabs(dE_deps) + 1.0) < 2e-4,
              "eam virial theorem tr(W)=%.5f -dE/deps=%.5f", tr_w, dE_deps);
    }

    free(pos); free(phi); free(rho); free(emb);
    free(f1); free(e1); free(f10); free(e10);
    free(fd); free(ed); free(fdf); free(edf);
}

// ---------------------------------------------------------------------------
// 7. Pillar 6 CPU Physics Proofs: Debye Scattering Powder XRD
// ---------------------------------------------------------------------------

static void test_cpu_debye_xrd(void)
{
    // (a) Multi-species pure-double parity + exact q -> 0 forward-scattering limit
    uint64_t seed = 17406ull;
    const uint32_t N = 128u, S = 3u, Q = 64u;
    float *pos = (float *)malloc((size_t)N * 3u * sizeof(float));
    uint32_t *sp = (uint32_t *)malloc(N * sizeof(uint32_t));
    float *ff = (float *)malloc((size_t)S * Q * sizeof(float));
    float *qv = (float *)malloc(Q * sizeof(float));
    float *out_dir1 = (float *)malloc(Q * sizeof(float));
    float *out_dir10 = (float *)malloc(Q * sizeof(float));
    float *out_hist = (float *)malloc(Q * sizeof(float));
    float *ref_f = (float *)malloc(Q * sizeof(float));

    for (uint32_t i = 0u; i < N; i++) {
        pos[i*3+0] = (float)(12.0 * rng_u01(&seed));
        pos[i*3+1] = (float)(12.0 * rng_u01(&seed));
        pos[i*3+2] = (float)(12.0 * rng_u01(&seed));
        sp[i] = i % S;
    }
    for (uint32_t k = 0u; k < Q; k++) qv[k] = 0.12f * (float)k;
    for (uint32_t s = 0u; s < S; s++) {
        for (uint32_t k = 0u; k < Q; k++) {
            ff[s * Q + k] = (float)((10.0 + 4.0 * s) * exp(-0.02 * qv[k] * qv[k]));
        }
    }
    double sum_f0 = 0.0;
    for (uint32_t i = 0u; i < N; i++) sum_f0 += ff[sp[i] * Q + 0u];
    double i0_exact = sum_f0 * sum_f0;

    // Independent pure-double reference
    for (uint32_t k = 0u; k < Q; k++) {
        double q = qv[k], tot = 0.0;
        for (uint32_t i = 0u; i < N; i++) {
            double fi = ff[sp[i] * Q + k];
            tot += fi * fi;
            for (uint32_t j = i + 1u; j < N; j++) {
                double dx = (double)pos[i*3] - pos[j*3];
                double dy = (double)pos[i*3+1] - pos[j*3+1];
                double dz = (double)pos[i*3+2] - pos[j*3+2];
                double qr = q * sqrt(dx*dx + dy*dy + dz*dz);
                double sc = fabs(qr) < 1e-8 ? 1.0 : sin(qr) / qr;
                tot += 2.0 * fi * (double)ff[sp[j] * Q + k] * sc;
            }
        }
        ref_f[k] = (float)tot;
    }

    bm_mat_xrd_desc dd = bm_mat_xrd_desc_default(N, S, Q, BM_MAT_XRD_DIRECT);
    bm_mat_params p1 = {1u, 0u}, p10 = {10u, 0u};
    bm_mat_info inf;
    CHECK(bm_cpu_mat_debye_xrd_f32(&dd, pos, sp, ff, qv, out_dir1, &p1, &inf) == BM_OK, "xrd dir 1T");
    CHECK(bm_cpu_mat_debye_xrd_f32(&dd, pos, sp, ff, qv, out_dir10, &p10, NULL) == BM_OK, "xrd dir 10T");
    CHECK(rel_l2(out_dir1, ref_f, Q) < 1e-5, "xrd dir double parity err=%.3e", rel_l2(out_dir1, ref_f, Q));
    CHECK(rel_l2(out_dir1, out_dir10, Q) < 1e-6, "xrd dir 1T==10T");
    CHECK(fabs(inf.zero_q_intensity - i0_exact) / i0_exact < 1e-5,
          "xrd dir I(0) got=%.4f want=%.4f", inf.zero_q_intensity, i0_exact);

    bm_mat_xrd_desc dh = bm_mat_xrd_desc_default(N, S, Q, BM_MAT_XRD_HIST);
    dh.n_bins = 8192u;
    dh.r_max = 25.0f;
    CHECK(bm_cpu_mat_debye_xrd_f32(&dh, pos, sp, ff, qv, out_hist, NULL, &inf) == BM_OK, "xrd hist");
    CHECK(fabs(inf.zero_q_intensity - i0_exact) / i0_exact < 1e-5,
          "xrd hist I(0) got=%.4f want=%.4f", inf.zero_q_intensity, i0_exact);
    CHECK(rel_l2(out_hist, ref_f, Q) < 5e-4, "xrd hist vs direct err=%.3e", rel_l2(out_hist, ref_f, Q));
    free(pos); free(sp); free(ff); free(qv);
    free(out_dir1); free(out_dir10); free(out_hist); free(ref_f);

    // (b) Synthetic FCC Cu nanocrystal Bragg peaks: (111), (200), (220), (311)
    {
        const uint32_t nc = 5u; // 500 atoms
        const uint32_t nfcc = 4u * nc * nc * nc;
        const double a = 3.615;
        const uint32_t nq = 400u;
        float *pf = (float *)malloc((size_t)nfcc * 3u * sizeof(float));
        float *qgrid = (float *)malloc(nq * sizeof(float));
        float *ff1 = (float *)malloc(nq * sizeof(float));
        float *iq = (float *)malloc(nq * sizeof(float));
        build_fcc_lattice(nc, a, pf, NULL, 0.0);
        for (uint32_t k = 0u; k < nq; k++) {
            qgrid[k] = 2.4f + 3.8f * (float)k / (float)(nq - 1u); // [2.4, 6.2]
            ff1[k] = 1.0f;
        }
        bm_mat_xrd_desc dfcc = bm_mat_xrd_desc_default(nfcc, 1u, nq, BM_MAT_XRD_HIST);
        dfcc.n_bins = 4096u;
        dfcc.r_max = 35.0f;
        CHECK(bm_cpu_mat_debye_xrd_f32(&dfcc, pf, NULL, ff1, qgrid, iq, NULL, NULL) == BM_OK,
              "xrd fcc");
        const double hkl_sq[4] = {3.0, 4.0, 8.0, 11.0}; // (111),(200),(220),(311)
        for (int p = 0; p < 4; p++) {
            double q_want = (MAT_TWO_PI / a) * sqrt(hkl_sq[p]);
            double pk_val = -1.0, pk_q = 0.0;
            for (uint32_t k = 0u; k < nq; k++) {
                if (fabs((double)qgrid[k] - q_want) < 0.25 && iq[k] > pk_val) {
                    pk_val = iq[k];
                    pk_q = qgrid[k];
                }
            }
            CHECK(fabs(pk_q - q_want) < 0.03 && pk_val > 2.0 * (double)nfcc,
                  "xrd FCC peak %d got q=%.3f (I=%.1f) want q=%.3f", p, pk_q, pk_val, q_want);
        }
        free(pf); free(qgrid); free(ff1); free(iq);
    }
}

// ---------------------------------------------------------------------------
// 8. 4-Thread CPU TSan Concurrency Stress
// ---------------------------------------------------------------------------

static void *cpu_tsan_worker(void *arg)
{
    uint64_t seed = 17490ull + (uint64_t)(uintptr_t)arg;
    // Run small versions of all 6 CPU ops concurrently
    {
        bm_mat_ch_desc d = bm_mat_ch_desc_default(1u, 1u, 16u, 16u, 3u, BM_MAT_CH_ASYM_01);
        float ci[256], co[256];
        for (int i = 0; i < 256; i++) ci[i] = 0.5f + 0.05f * (float)rng_u01(&seed);
        bm_mat_params p = {2u, 0u};
        CHECK(bm_cpu_mat_cahn_hilliard_f32(&d, ci, co, &p, NULL) == BM_OK, "tsan ch");
    }
    {
        bm_mat_ac_desc d = bm_mat_ac_desc_default(1u, 16u, 16u, 4u, 3u);
        float ei[1024], eo[1024];
        for (int i = 0; i < 1024; i++) ei[i] = (float)rng_u01(&seed);
        bm_mat_params p = {2u, 0u};
        CHECK(bm_cpu_mat_allen_cahn_f32(&d, ei, eo, &p, NULL) == BM_OK, "tsan ac");
    }
    {
        bm_mat_homog_desc d = bm_mat_homog_desc_default(1u, 16u, 16u, 4u, BM_MAT_HOMOG_CG);
        float l[256], m[256], e[768], ms[6];
        for (int i = 0; i < 256; i++) { l[i] = (i & 1) ? 20.0f : 10.0f; m[i] = (i & 1) ? 10.0f : 5.0f; }
        bm_mat_params p = {2u, 0u};
        CHECK(bm_cpu_mat_fft_homog_f32(&d, l, m, e, NULL, ms, &p, NULL) == BM_OK, "tsan hom");
    }
    {
        bm_mat_cp_desc d = bm_mat_cp_desc_default(16u, 4u, BM_MAT_CP_FCC);
        float ri[144], gi[192], vg[144], ro[144], go[192], so[96];
        memset(vg, 0, sizeof vg);
        for (int b = 0; b < 16; b++) {
            make_rot_zyx(0.1 * b, 0.2, 0.3, ri + b * 9);
            for (int a = 0; a < 12; a++) gi[b * 12 + a] = 50.0f;
            vg[b * 9 + 0] = 0.02f; vg[b * 9 + 4] = -0.01f; vg[b * 9 + 8] = -0.01f;
        }
        bm_mat_params p = {2u, 0u};
        CHECK(bm_cpu_mat_crystal_plast_f32(&d, ri, gi, NULL, vg, ro, go, so, NULL, &p, NULL) == BM_OK,
              "tsan cp");
    }
    {
        bm_mat_eam_desc d = bm_mat_eam_desc_default(32u, 32u, 32u, 7.23f, 3.0f, 15.0f);
        float pos[96], phi[32], rho[32], emb[32], fo[96], eo[32];
        build_cu_eam_tables(32u, 32u, d.r_cut, d.rho_max, phi, rho, emb);
        build_fcc_lattice(2u, 3.615, pos, &seed, 0.05);
        bm_mat_params p = {2u, 0u};
        CHECK(bm_cpu_mat_eam_f32(&d, pos, phi, rho, emb, fo, eo, NULL, &p, NULL) == BM_OK, "tsan eam");
    }
    {
        bm_mat_xrd_desc d = bm_mat_xrd_desc_default(32u, 1u, 16u, BM_MAT_XRD_HIST);
        d.n_bins = 256u; d.r_max = 15.0f;
        float pos[96], ff[16], qv[16], io[16];
        build_fcc_lattice(2u, 3.615, pos, &seed, 0.05);
        for (int i = 0; i < 16; i++) { ff[i] = 1.0f; qv[i] = 0.4f * i; }
        bm_mat_params p = {2u, 0u};
        CHECK(bm_cpu_mat_debye_xrd_f32(&d, pos, NULL, ff, qv, io, &p, NULL) == BM_OK, "tsan xrd");
    }
    return NULL;
}

static void test_cpu_tsan(void)
{
    pthread_t th[4];
    for (int i = 0; i < 4; i++) pthread_create(&th[i], NULL, cpu_tsan_worker, (void *)(uintptr_t)i);
    for (int i = 0; i < 4; i++) pthread_join(th[i], NULL);
}

// ---------------------------------------------------------------------------
// 9. Metal GPU, AUTO, CPU-via-GPU, Private, _encode, HETERO, and TSan HW Tests
// ---------------------------------------------------------------------------

static id<MTLBuffer> make_shared_buf(id<MTLDevice> dev, const void *src,
                                     size_t bytes)
{
    size_t alloc = bytes > 0u ? bytes : 4u;
    id<MTLBuffer> b =
        [dev newBufferWithLength:alloc options:MTLResourceStorageModeShared];
    CHECK(b != nil, "alloc shared %zu failed", alloc);
    if (b != nil) {
        if (src != NULL && bytes > 0u) memcpy(b.contents, src, bytes);
        else memset(b.contents, 0, alloc);
    }
    return b;
}

static id<MTLBuffer> make_private_buf(id<MTLDevice> dev,
                                      id<MTLCommandQueue> q, const void *src,
                                      size_t bytes)
{
    size_t alloc = bytes > 0u ? bytes : 4u;
    id<MTLBuffer> priv =
        [dev newBufferWithLength:alloc options:MTLResourceStorageModePrivate];
    CHECK(priv != nil, "alloc private %zu failed", alloc);
    if (priv == nil) return nil;
    id<MTLBuffer> stg = make_shared_buf(dev, src, alloc);
    id<MTLCommandBuffer> cb = [q commandBuffer];
    id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
    [bl copyFromBuffer:stg
          sourceOffset:0
              toBuffer:priv
     destinationOffset:0
                  size:alloc];
    [bl endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    return priv;
}

static void read_private_buf(id<MTLDevice> dev, id<MTLCommandQueue> q,
                             id<MTLBuffer> priv, void *dst, size_t bytes)
{
    id<MTLBuffer> stg =
        [dev newBufferWithLength:bytes options:MTLResourceStorageModeShared];
    id<MTLCommandBuffer> cb = [q commandBuffer];
    id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
    [bl copyFromBuffer:priv
          sourceOffset:0
              toBuffer:stg
     destinationOffset:0
                  size:bytes];
    [bl endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    memcpy(dst, stg.contents, bytes);
}

static id<MTLBuffer> make_canary_buf(id<MTLDevice> dev, size_t off,
                                     const void *src, size_t bytes,
                                     size_t tail)
{
    size_t total = off + bytes + tail;
    id<MTLBuffer> b =
        [dev newBufferWithLength:total options:MTLResourceStorageModeShared];
    CHECK(b != nil, "alloc canary %zu failed", total);
    if (b != nil) {
        memset(b.contents, 0xA5, total);
        if (src != NULL && bytes > 0u) {
            memcpy((uint8_t *)b.contents + off, src, bytes);
        } else if (bytes > 0u) {
            memset((uint8_t *)b.contents + off, 0, bytes);
        }
    }
    return b;
}

static void check_canaries(id<MTLBuffer> b, size_t off, size_t bytes,
                           size_t tail, const char *tag)
{
    const uint8_t *p = (const uint8_t *)b.contents;
    int bad_lead = 0, bad_tail = 0;
    for (size_t i = 0u; i < off; i++) {
        if (p[i] != 0xA5u) { bad_lead = 1; break; }
    }
    for (size_t i = off + bytes; i < off + bytes + tail; i++) {
        if (p[i] != 0xA5u) { bad_tail = 1; break; }
    }
    CHECK(!bad_lead && !bad_tail, "canary corrupted (%s): lead=%d tail=%d", tag,
          bad_lead, bad_tail);
}

static void test_gpu_create_and_split(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    char msg[256] = {0};
    bm_gpu_mat *ctx = NULL;
    CHECK(bm_gpu_mat_create(NULL, NULL, BM_MAT_GPU, &ctx, msg,
                            sizeof msg) == BM_OK,
          "create default dev/q: %s", msg);
    bm_gpu_mat_free(ctx);
    ctx = NULL;
    CHECK(bm_gpu_mat_create((__bridge void *)dev, (__bridge void *)q,
                            (bm_mat_mode)99, &ctx, msg, sizeof msg) == BM_ERR_ARG,
          "create bad mode");
    CHECK(bm_gpu_mat_create((__bridge void *)dev, (__bridge void *)q,
                            BM_MAT_GPU, NULL, msg, sizeof msg) == BM_ERR_ARG,
          "create NULL out");

    CHECK(bm_gpu_mat_create((__bridge void *)dev, (__bridge void *)q,
                            BM_MAT_HETERO, &ctx, msg, sizeof msg) == BM_OK,
          "create hetero: %s", msg);
    CHECK(bm_gpu_mat_set_split(NULL, 0.5f) == BM_ERR_ARG, "split NULL");
    CHECK(bm_gpu_mat_set_split(ctx, NAN) == BM_ERR_NONFINITE, "split NaN");
    CHECK(bm_gpu_mat_set_split(ctx, INFINITY) == BM_ERR_NONFINITE, "split Inf");
    CHECK(bm_gpu_mat_set_split(ctx, -0.1f) == BM_ERR_RANGE, "split <0");
    CHECK(bm_gpu_mat_set_split(ctx, 1.0f) == BM_ERR_RANGE, "split ==1");
    CHECK(bm_gpu_mat_set_split(ctx, 0.01f) == BM_OK, "split 0.01");
    CHECK(bm_gpu_mat_set_split(ctx, 0.99f) == BM_OK, "split 0.99");
    CHECK(bm_gpu_mat_set_split(ctx, 0.0f) == BM_OK, "split reset 0");
    bm_gpu_mat_free(ctx);

    // Check buffer length / overlap validation runs BEFORE CPU dispatch in BM_MAT_CPU
    bm_gpu_mat *cpu_ctx = NULL;
    CHECK(bm_gpu_mat_create((__bridge void *)dev, (__bridge void *)q,
                            BM_MAT_CPU, &cpu_ctx, msg, sizeof msg) == BM_OK,
          "create cpu: %s", msg);
    bm_mat_ch_desc ch = bm_mat_ch_desc_default(1u, 1u, 16u, 16u, 1u, BM_MAT_CH_ASYM_01);
    id<MTLBuffer> tiny = make_shared_buf(dev, NULL, 16u);
    id<MTLBuffer> okb = make_shared_buf(dev, NULL, 256u * sizeof(float));
    CHECK(bm_gpu_mat_cahn_hilliard_f32(cpu_ctx, &ch, (__bridge void *)tiny,
                                       (__bridge void *)okb, NULL, NULL) ==
              BM_ERR_ARG,
          "cpu mode truncated buf rejected");
    CHECK(bm_gpu_mat_cahn_hilliard_f32(cpu_ctx, &ch, (__bridge void *)okb,
                                       (__bridge void *)okb, NULL, NULL) ==
              BM_ERR_ARG,
          "cpu mode overlap buf rejected");
    bm_gpu_mat_free(cpu_ctx);
}

static void test_hw_all6_parity(id<MTLDevice> dev, bm_gpu_mat *ctxs[4])
{
    uint64_t seed = 17410ull;

    // --- 1. Cahn-Hilliard: 2D batched ASYM & SYM, 1024x1024 transposed, 3D 16^3 ---
    for (int pot = 0; pot < 2; pot++) {
        const uint32_t B = 4u, ny = 64u, nx = 64u;
        const size_t n = (size_t)B * ny * nx;
        bm_mat_ch_desc d = bm_mat_ch_desc_default(
            B, 1u, ny, nx, 6u,
            pot == 0 ? BM_MAT_CH_ASYM_01 : BM_MAT_CH_SYM_11);
        float *ci = (float *)malloc(n * sizeof(float));
        float *ref = (float *)malloc(n * sizeof(float));
        for (size_t i = 0u; i < n; i++) {
            ci[i] = (pot == 0 ? 0.5f : 0.0f) + 0.12f * (float)(2.0 * rng_u01(&seed) - 1.0);
        }
        CHECK(bm_cpu_mat_cahn_hilliard_f32(&d, ci, ref, NULL, NULL) == BM_OK, "ch ref");
        id<MTLBuffer> bi = make_shared_buf(dev, ci, n * sizeof(float));
        id<MTLBuffer> bo = make_shared_buf(dev, NULL, n * sizeof(float));
        for (int m = 0; m < 4; m++) {
            bm_mat_info inf;
            CHECK(bm_gpu_mat_cahn_hilliard_f32(ctxs[m], &d, (__bridge void *)bi,
                                               (__bridge void *)bo, NULL, &inf) == BM_OK,
                  "ch 2D pot=%d mode=%d", pot, m);
            double e = rel_l2((const float *)bo.contents, ref, n);
            CHECK(e < 2e-5, "ch 2D parity pot=%d mode=%d err=%.3e", pot, m, e);
            CHECK(inf.gpu_items + inf.cpu_items == B, "ch items m=%d", m);
        }
        free(ci); free(ref);
    }
    // 1024x1024 transposed Y-col path
    {
        const uint32_t ny = 1024u, nx = 1024u;
        const size_t n = (size_t)ny * nx;
        bm_mat_ch_desc d = bm_mat_ch_desc_default(1u, 1u, ny, nx, 2u, BM_MAT_CH_ASYM_01);
        float *ci = (float *)malloc(n * sizeof(float));
        float *ref = (float *)malloc(n * sizeof(float));
        for (size_t i = 0u; i < n; i++) ci[i] = 0.5f + 0.05f * sinf(0.03f * (float)(i & 1023u));
        CHECK(bm_cpu_mat_cahn_hilliard_f32(&d, ci, ref, NULL, NULL) == BM_OK, "ch 1024 ref");
        id<MTLBuffer> bi = make_shared_buf(dev, ci, n * sizeof(float));
        id<MTLBuffer> bo = make_shared_buf(dev, NULL, n * sizeof(float));
        CHECK(bm_gpu_mat_cahn_hilliard_f32(ctxs[BM_MAT_GPU], &d, (__bridge void *)bi,
                                           (__bridge void *)bo, NULL, NULL) == BM_OK,
              "ch 1024 gpu");
        double e = rel_l2((const float *)bo.contents, ref, n);
        CHECK(e < 5e-5, "ch 1024 parity err=%.3e", e);
        free(ci); free(ref);
    }
    // 3D Cahn-Hilliard 16x16x16 batch=2
    {
        const uint32_t B = 2u, nz = 16u, ny = 16u, nx = 16u;
        const size_t n = (size_t)B * nz * ny * nx;
        bm_mat_ch_desc d = bm_mat_ch_desc_default(B, nz, ny, nx, 3u, BM_MAT_CH_SYM_11);
        float *ci = (float *)malloc(n * sizeof(float));
        float *ref = (float *)malloc(n * sizeof(float));
        for (size_t i = 0u; i < n; i++) ci[i] = 0.15f * (float)(2.0 * rng_u01(&seed) - 1.0);
        CHECK(bm_cpu_mat_cahn_hilliard_f32(&d, ci, ref, NULL, NULL) == BM_OK, "ch 3D ref");
        id<MTLBuffer> bi = make_shared_buf(dev, ci, n * sizeof(float));
        id<MTLBuffer> bo = make_shared_buf(dev, NULL, n * sizeof(float));
        for (int m = 0; m < 4; m++) {
            CHECK(bm_gpu_mat_cahn_hilliard_f32(ctxs[m], &d, (__bridge void *)bi,
                                               (__bridge void *)bo, NULL, NULL) == BM_OK,
                  "ch 3D mode=%d", m);
            CHECK(rel_l2((const float *)bo.contents, ref, n) < 3e-5,
                  "ch 3D parity mode=%d err=%.3e", m, rel_l2((const float *)bo.contents, ref, n));
        }
        free(ci); free(ref);
    }

    // --- 2. Allen-Cahn: tb4_p8 (P=8), tb2_p16 (P=12), gen 2D (P=20), 3D (P=4) ---
    const struct { uint32_t nz, ny, nx, P, steps; } ac_cases[4] = {
        {1u, 64u, 64u, 8u, 8u},
        {1u, 64u, 64u, 12u, 6u},
        {1u, 48u, 48u, 20u, 3u},
        {16u, 16u, 16u, 4u, 3u},
    };
    for (int ci = 0; ci < 4; ci++) {
        bm_mat_ac_desc d = bm_mat_ac_desc_default(
            ac_cases[ci].nz, ac_cases[ci].ny, ac_cases[ci].nx,
            ac_cases[ci].P, ac_cases[ci].steps);
        const size_t n = (size_t)d.n_orders * d.nz * d.ny * d.nx;
        float *ei = (float *)malloc(n * sizeof(float));
        float *ref = (float *)malloc(n * sizeof(float));
        for (size_t i = 0u; i < n; i++) ei[i] = 0.4f * (float)rng_u01(&seed);
        CHECK(bm_cpu_mat_allen_cahn_f32(&d, ei, ref, NULL, NULL) == BM_OK, "ac ref %d", ci);
        id<MTLBuffer> bi = make_shared_buf(dev, ei, n * sizeof(float));
        id<MTLBuffer> bo = make_shared_buf(dev, NULL, n * sizeof(float));
        for (int m = 0; m < 4; m++) {
            bm_mat_info inf;
            CHECK(bm_gpu_mat_allen_cahn_f32(ctxs[m], &d, (__bridge void *)bi,
                                            (__bridge void *)bo, NULL, &inf) == BM_OK,
                  "ac case=%d mode=%d", ci, m);
            double e = rel_l2((const float *)bo.contents, ref, n);
            CHECK(e < 2e-5, "ac parity case=%d mode=%d err=%.3e", ci, m, e);
        }
        free(ei); free(ref);
    }

    // --- 3. FFT Homogenization: 2D BASIC & CG, 2D 1024x1024 CG, 3D BASIC & CG ---
    for (int is3d = 0; is3d < 2; is3d++) {
        for (int solv = 0; solv < 2; solv++) {
            const uint32_t nz = is3d ? 16u : 1u, ny = is3d ? 16u : 64u, nx = is3d ? 16u : 64u;
            const uint32_t nc = is3d ? 6u : 3u;
            const size_t nv = (size_t)nz * ny * nx;
            bm_mat_homog_desc d = bm_mat_homog_desc_default(
                nz, ny, nx, 6u,
                solv == 0 ? BM_MAT_HOMOG_BASIC : BM_MAT_HOMOG_CG);
            d.macro_strain[0] = 0.01f; d.macro_strain[1] = -0.003f; d.macro_strain[5] = 0.004f;
            float *lam = (float *)malloc(nv * sizeof(float));
            float *mu = (float *)malloc(nv * sizeof(float));
            float *eref = (float *)malloc(nc * nv * sizeof(float));
            float *sref = (float *)malloc(nc * nv * sizeof(float));
            float mref[6];
            for (size_t i = 0u; i < nv; i++) {
                int stiff = ((i % nx) < nx / 3u) && (((i / nx) % ny) < ny / 2u);
                lam[i] = stiff ? 80.0f : 20.0f;
                mu[i] = stiff ? 40.0f : 10.0f;
            }
            CHECK(bm_cpu_mat_fft_homog_f32(&d, lam, mu, eref, sref, mref, NULL, NULL) == BM_OK,
                  "homog ref");
            id<MTLBuffer> bl = make_shared_buf(dev, lam, nv * sizeof(float));
            id<MTLBuffer> bm = make_shared_buf(dev, mu, nv * sizeof(float));
            id<MTLBuffer> be = make_shared_buf(dev, NULL, nc * nv * sizeof(float));
            id<MTLBuffer> bs = make_shared_buf(dev, NULL, nc * nv * sizeof(float));
            id<MTLBuffer> bms = make_shared_buf(dev, NULL, 6u * sizeof(float));
            for (int m = 0; m < 4; m++) {
                bm_mat_info inf;
                CHECK(bm_gpu_mat_fft_homog_f32(ctxs[m], &d, (__bridge void *)bl,
                                               (__bridge void *)bm, (__bridge void *)be,
                                               (__bridge void *)bs, (__bridge void *)bms,
                                               NULL, &inf) == BM_OK,
                      "homog 3d=%d solv=%d mode=%d", is3d, solv, m);
                CHECK(rel_l2((const float *)be.contents, eref, nc * nv) < 2e-4,
                      "homog eps 3d=%d solv=%d m=%d err=%.3e", is3d, solv, m,
                      rel_l2((const float *)be.contents, eref, nc * nv));
                CHECK(rel_l2((const float *)bs.contents, sref, nc * nv) < 2e-4,
                      "homog sig 3d=%d solv=%d m=%d err=%.3e", is3d, solv, m,
                      rel_l2((const float *)bs.contents, sref, nc * nv));
                CHECK(rel_l2((const float *)bms.contents, mref, 6u) < 1e-4,
                      "homog ms 3d=%d solv=%d m=%d err=%.3e", is3d, solv, m,
                      rel_l2((const float *)bms.contents, mref, 6u));
            }
            free(lam); free(mu); free(eref); free(sref);
        }
    }
    // 1024x1024 CG transposed FFT check
    {
        const uint32_t ny = 1024u, nx = 1024u;
        const size_t nv = (size_t)ny * nx;
        bm_mat_homog_desc d = bm_mat_homog_desc_default(1u, ny, nx, 2u, BM_MAT_HOMOG_CG);
        float *lam = (float *)malloc(nv * sizeof(float));
        float *mu = (float *)malloc(nv * sizeof(float));
        float *eref = (float *)malloc(3u * nv * sizeof(float));
        float mref[6];
        for (size_t i = 0u; i < nv; i++) {
            int stiff = ((i & 1023u) < 256u);
            lam[i] = stiff ? 60.0f : 20.0f;
            mu[i] = stiff ? 30.0f : 10.0f;
        }
        CHECK(bm_cpu_mat_fft_homog_f32(&d, lam, mu, eref, NULL, mref, NULL, NULL) == BM_OK,
              "homog 1024 ref");
        id<MTLBuffer> bl = make_shared_buf(dev, lam, nv * sizeof(float));
        id<MTLBuffer> bm = make_shared_buf(dev, mu, nv * sizeof(float));
        id<MTLBuffer> be = make_shared_buf(dev, NULL, 3u * nv * sizeof(float));
        id<MTLBuffer> bms = make_shared_buf(dev, NULL, 6u * sizeof(float));
        CHECK(bm_gpu_mat_fft_homog_f32(ctxs[BM_MAT_GPU], &d, (__bridge void *)bl,
                                       (__bridge void *)bm, (__bridge void *)be,
                                       NULL, (__bridge void *)bms, NULL, NULL) == BM_OK,
              "homog 1024 gpu");
        CHECK(rel_l2((const float *)be.contents, eref, 3u * nv) < 2e-4,
              "homog 1024 eps err=%.3e", rel_l2((const float *)be.contents, eref, 3u * nv));
        CHECK(rel_l2((const float *)bms.contents, mref, 6u) < 1e-4,
              "homog 1024 ms err=%.3e", rel_l2((const float *)bms.contents, mref, 6u));
        free(lam); free(mu); free(eref);
    }

    // --- 4. Crystal Plasticity: FCC & BCC, per-step vel_grad, stress_in + dp_out ---
    for (int lat = 0; lat < 2; lat++) {
        const uint32_t B = 259u, S = 12u;
        bm_mat_cp_desc d = bm_mat_cp_desc_default(
            B, S, lat == 0 ? BM_MAT_CP_FCC : BM_MAT_CP_BCC);
        if (lat == 1) d.flags = BM_MAT_CP_VEL_GRAD_PER_STEP;
        const size_t vgn = (lat == 1) ? ((size_t)B * S * 9u) : ((size_t)B * 9u);
        float *ri = (float *)malloc((size_t)B * 9u * sizeof(float));
        float *gi = (float *)malloc((size_t)B * 12u * sizeof(float));
        float *si = (float *)malloc((size_t)B * 6u * sizeof(float));
        float *vg = (float *)malloc(vgn * sizeof(float));
        float *ro_ref = (float *)malloc((size_t)B * 9u * sizeof(float));
        float *go_ref = (float *)malloc((size_t)B * 12u * sizeof(float));
        float *so_ref = (float *)malloc((size_t)B * 6u * sizeof(float));
        float *dp_ref = (float *)malloc((size_t)B * 6u * sizeof(float));
        for (uint32_t b = 0u; b < B; b++) {
            make_rot_zyx(rng_u01(&seed) * 6.0, rng_u01(&seed) * 3.0,
                         rng_u01(&seed) * 6.0, ri + b * 9u);
            for (int a = 0; a < 12; a++) gi[b * 12u + a] = 45.0f + 5.0f * (float)rng_u01(&seed);
            for (int c = 0; c < 6; c++) si[b * 6u + c] = 10.0f * (float)(2.0 * rng_u01(&seed) - 1.0);
        }
        for (size_t i = 0u; i < vgn / 9u; i++) {
            float ed = 0.04f;
            float *v = vg + i * 9u;
            memset(v, 0, 9u * sizeof(float));
            v[0] = ed; v[4] = -0.5f * ed; v[8] = -0.5f * ed; v[1] = 0.01f; v[3] = -0.01f;
        }
        CHECK(bm_cpu_mat_crystal_plast_f32(&d, ri, gi, si, vg, ro_ref, go_ref,
                                           so_ref, dp_ref, NULL, NULL) == BM_OK,
              "cp ref lat=%d", lat);
        id<MTLBuffer> bri = make_shared_buf(dev, ri, (size_t)B * 9u * sizeof(float));
        id<MTLBuffer> bgi = make_shared_buf(dev, gi, (size_t)B * 12u * sizeof(float));
        id<MTLBuffer> bsi = make_shared_buf(dev, si, (size_t)B * 6u * sizeof(float));
        id<MTLBuffer> bvg = make_shared_buf(dev, vg, vgn * sizeof(float));
        id<MTLBuffer> bro = make_shared_buf(dev, NULL, (size_t)B * 9u * sizeof(float));
        id<MTLBuffer> bgo = make_shared_buf(dev, NULL, (size_t)B * 12u * sizeof(float));
        id<MTLBuffer> bso = make_shared_buf(dev, NULL, (size_t)B * 6u * sizeof(float));
        id<MTLBuffer> bdp = make_shared_buf(dev, NULL, (size_t)B * 6u * sizeof(float));
        for (int m = 0; m < 4; m++) {
            bm_mat_info inf;
            CHECK(bm_gpu_mat_crystal_plast_f32(
                      ctxs[m], &d, (__bridge void *)bri, (__bridge void *)bgi,
                      (__bridge void *)bsi, (__bridge void *)bvg,
                      (__bridge void *)bro, (__bridge void *)bgo,
                      (__bridge void *)bso, (__bridge void *)bdp, NULL, &inf) == BM_OK,
                  "cp lat=%d m=%d", lat, m);
            CHECK(rel_l2((const float *)bso.contents, so_ref, (size_t)B * 6u) < 2e-5,
                  "cp sig parity lat=%d m=%d err=%.3e", lat, m,
                  rel_l2((const float *)bso.contents, so_ref, (size_t)B * 6u));
            CHECK(rel_l2((const float *)bro.contents, ro_ref, (size_t)B * 9u) < 2e-5,
                  "cp R parity lat=%d m=%d err=%.3e", lat, m,
                  rel_l2((const float *)bro.contents, ro_ref, (size_t)B * 9u));
            CHECK(rel_l2((const float *)bgo.contents, go_ref, (size_t)B * 12u) < 2e-5,
                  "cp g parity lat=%d m=%d err=%.3e", lat, m,
                  rel_l2((const float *)bgo.contents, go_ref, (size_t)B * 12u));
            CHECK(rel_l2((const float *)bdp.contents, dp_ref, (size_t)B * 6u) < 2e-5,
                  "cp dp parity lat=%d m=%d err=%.3e", lat, m,
                  rel_l2((const float *)bdp.contents, dp_ref, (size_t)B * 6u));
            CHECK(inf.gpu_items + inf.cpu_items == B, "cp items m=%d", m);
        }
        free(ri); free(gi); free(si); free(vg);
        free(ro_ref); free(go_ref); free(so_ref); free(dp_ref);
    }

    // --- 5. EAM: N=500 jittered FCC with and without virial across all 4 modes ---
    {
        const uint32_t nc = 5u, N = 4u * nc * nc * nc; // 500 atoms
        const double a = 3.615;
        bm_mat_eam_desc d = bm_mat_eam_desc_default(N, 512u, 512u, (float)(nc * a), 4.6f, 20.0f);
        float *pos = (float *)malloc((size_t)N * 3u * sizeof(float));
        float *phi = (float *)malloc(d.n_r * sizeof(float));
        float *rho = (float *)malloc(d.n_r * sizeof(float));
        float *emb = (float *)malloc(d.n_rho * sizeof(float));
        float *fref = (float *)malloc((size_t)N * 3u * sizeof(float));
        float *eref = (float *)malloc(N * sizeof(float));
        float vref[6];
        build_cu_eam_tables(d.n_r, d.n_rho, d.r_cut, d.rho_max, phi, rho, emb);
        build_fcc_lattice(nc, a, pos, &seed, 0.16);
        CHECK(bm_cpu_mat_eam_f32(&d, pos, phi, rho, emb, fref, eref, vref, NULL, NULL) == BM_OK,
              "eam ref");
        id<MTLBuffer> bp = make_shared_buf(dev, pos, (size_t)N * 3u * sizeof(float));
        id<MTLBuffer> bph = make_shared_buf(dev, phi, d.n_r * sizeof(float));
        id<MTLBuffer> brh = make_shared_buf(dev, rho, d.n_r * sizeof(float));
        id<MTLBuffer> bem = make_shared_buf(dev, emb, d.n_rho * sizeof(float));
        id<MTLBuffer> bfo = make_shared_buf(dev, NULL, (size_t)N * 3u * sizeof(float));
        id<MTLBuffer> beo = make_shared_buf(dev, NULL, N * sizeof(float));
        id<MTLBuffer> bvo = make_shared_buf(dev, NULL, 6u * sizeof(float));
        for (int m = 0; m < 4; m++) {
            bm_mat_info inf;
            CHECK(bm_gpu_mat_eam_f32(ctxs[m], &d, (__bridge void *)bp,
                                     (__bridge void *)bph, (__bridge void *)brh,
                                     (__bridge void *)bem, (__bridge void *)bfo,
                                     (__bridge void *)beo, (__bridge void *)bvo,
                                     NULL, &inf) == BM_OK,
                  "eam mode=%d", m);
            CHECK(rel_l2((const float *)bfo.contents, fref, (size_t)N * 3u) < 2e-5,
                  "eam F parity m=%d err=%.3e", m,
                  rel_l2((const float *)bfo.contents, fref, (size_t)N * 3u));
            CHECK(rel_l2((const float *)beo.contents, eref, N) < 2e-5,
                  "eam E parity m=%d err=%.3e", m,
                  rel_l2((const float *)beo.contents, eref, N));
            CHECK(rel_l2((const float *)bvo.contents, vref, 6u) < 5e-5,
                  "eam vir parity m=%d err=%.3e", m,
                  rel_l2((const float *)bvo.contents, vref, 6u));
            CHECK(inf.gpu_items + inf.cpu_items == N, "eam items m=%d", m);
            // Also verify virial_out == NULL works
            CHECK(bm_gpu_mat_eam_f32(ctxs[m], &d, (__bridge void *)bp,
                                     (__bridge void *)bph, (__bridge void *)brh,
                                     (__bridge void *)bem, (__bridge void *)bfo,
                                     (__bridge void *)beo, NULL, NULL, NULL) == BM_OK,
                  "eam NULL vir m=%d", m);
        }
        free(pos); free(phi); free(rho); free(emb); free(fref); free(eref);
    }

    // --- 6. Debye XRD: DIRECT, HIST SRAM (nb=1024), HIST global (nb=8192) ---
    const struct { bm_mat_xrd_method meth; uint32_t N, S, Q, nb; } xrd_cases[3] = {
        {BM_MAT_XRD_DIRECT, 256u, 3u, 128u, 0u},
        {BM_MAT_XRD_HIST, 512u, 2u, 256u, 1024u},
        {BM_MAT_XRD_HIST, 256u, 2u, 128u, 8192u}, // 3 * 8193 > 7680 -> global fallback!
    };
    for (int xc = 0; xc < 3; xc++) {
        bm_mat_xrd_desc d = bm_mat_xrd_desc_default(
            xrd_cases[xc].N, xrd_cases[xc].S, xrd_cases[xc].Q, xrd_cases[xc].meth);
        if (d.method == BM_MAT_XRD_HIST) { d.n_bins = xrd_cases[xc].nb; d.r_max = 25.0f; }
        float *pos = (float *)malloc((size_t)d.n_atoms * 3u * sizeof(float));
        uint32_t *sp = (uint32_t *)malloc(d.n_atoms * sizeof(uint32_t));
        float *ff = (float *)malloc((size_t)d.n_species * d.n_q * sizeof(float));
        float *qv = (float *)malloc(d.n_q * sizeof(float));
        float *ref = (float *)malloc(d.n_q * sizeof(float));
        for (uint32_t i = 0u; i < d.n_atoms; i++) {
            pos[i*3+0] = (float)(12.0 * rng_u01(&seed));
            pos[i*3+1] = (float)(12.0 * rng_u01(&seed));
            pos[i*3+2] = (float)(12.0 * rng_u01(&seed));
            sp[i] = i % d.n_species;
        }
        for (uint32_t k = 0u; k < d.n_q; k++) qv[k] = 0.08f * (float)k;
        for (uint32_t s = 0u; s < d.n_species; s++)
            for (uint32_t k = 0u; k < d.n_q; k++)
                ff[s * d.n_q + k] = (float)((8.0 + 3.0 * s) * exp(-0.02 * qv[k] * qv[k]));
        CHECK(bm_cpu_mat_debye_xrd_f32(&d, pos, sp, ff, qv, ref, NULL, NULL) == BM_OK,
              "xrd ref xc=%d", xc);
        id<MTLBuffer> bp = make_shared_buf(dev, pos, (size_t)d.n_atoms * 3u * sizeof(float));
        id<MTLBuffer> bsp = make_shared_buf(dev, sp, d.n_atoms * sizeof(uint32_t));
        id<MTLBuffer> bff = make_shared_buf(dev, ff, (size_t)d.n_species * d.n_q * sizeof(float));
        id<MTLBuffer> bq = make_shared_buf(dev, qv, d.n_q * sizeof(float));
        id<MTLBuffer> bo = make_shared_buf(dev, NULL, d.n_q * sizeof(float));
        for (int m = 0; m < 4; m++) {
            bm_mat_info inf;
            CHECK(bm_gpu_mat_debye_xrd_f32(ctxs[m], &d, (__bridge void *)bp,
                                           (__bridge void *)bsp, (__bridge void *)bff,
                                           (__bridge void *)bq, (__bridge void *)bo,
                                           NULL, &inf) == BM_OK,
                  "xrd xc=%d mode=%d", xc, m);
            double e = rel_l2((const float *)bo.contents, ref, d.n_q);
            CHECK(e < 3e-5, "xrd parity xc=%d mode=%d err=%.3e", xc, m, e);
        }
        free(pos); free(sp); free(ff); free(qv); free(ref);
    }
}

// AUTO must take the CPU arm below its measured crossover and the GPU above
// it. The route is asserted on info.gpu_ns, which is 0.0 when no command
// buffer ran, and the CPU-route output is compared byte for byte against the
// same call issued in BM_MAT_CPU.
static void auto_route_check(const char *what, bm_status st,
                             const bm_mat_info *inf, int expect_cpu,
                             const void *auto_out, const void *cpu_out,
                             size_t bytes)
{
    CHECK(st == BM_OK, "%s AUTO status %d", what, (int)st);
    if (expect_cpu) {
        CHECK(inf->gpu_ns == 0.0, "%s AUTO ran a command buffer (gpu_ns=%.1f)",
              what, inf->gpu_ns);
        CHECK(inf->gpu_items == 0u, "%s AUTO gpu_items=%llu", what,
              (unsigned long long)inf->gpu_items);
        CHECK(inf->cpu_items > 0u, "%s AUTO cpu_items=0", what);
        CHECK(memcmp(auto_out, cpu_out, bytes) == 0,
              "%s AUTO output != CPU arm output", what);
    } else {
        CHECK(inf->gpu_ns > 0.0, "%s AUTO took no command buffer (gpu_ns=%.1f)",
              what, inf->gpu_ns);
        CHECK(inf->gpu_items > 0u, "%s AUTO gpu_items=0", what);
    }
}

static void test_hw_auto_cpu_arm(id<MTLDevice> dev, bm_gpu_mat *auto_ctx,
                                 bm_gpu_mat *cpu_ctx)
{
    uint64_t seed = 17440ull;
    bm_mat_params par = {0u, 0u};
    bm_mat_info ia, ic;

    // 1. Cahn-Hilliard: batch 2 at 32x32x2 steps is 4096 point-steps, below the
    //    cut; batch 1 at 256x256x4 steps is 262144, above it.
    for (int big = 0; big < 2; big++) {
        const uint32_t B = big ? 1u : 2u, side = big ? 256u : 32u;
        const uint32_t steps = big ? 4u : 2u;
        bm_mat_ch_desc d = bm_mat_ch_desc_default(B, 1u, side, side, steps,
                                                  BM_MAT_CH_ASYM_01);
        const size_t n = (size_t)B * side * side;
        float *ci = (float *)malloc(n * sizeof(float));
        for (size_t i = 0u; i < n; i++)
            ci[i] = 0.5f + 0.12f * (float)(2.0 * rng_u01(&seed) - 1.0);
        id<MTLBuffer> bi = make_shared_buf(dev, ci, n * sizeof(float));
        id<MTLBuffer> ba = make_shared_buf(dev, NULL, n * sizeof(float));
        id<MTLBuffer> bc = make_shared_buf(dev, NULL, n * sizeof(float));
        bm_status s1 = bm_gpu_mat_cahn_hilliard_f32(auto_ctx, &d,
                                                    (__bridge void *)bi,
                                                    (__bridge void *)ba, &par, &ia);
        bm_status s2 = bm_gpu_mat_cahn_hilliard_f32(cpu_ctx, &d,
                                                    (__bridge void *)bi,
                                                    (__bridge void *)bc, &par, &ic);
        CHECK(s2 == BM_OK, "ch cpu arm status %d", (int)s2);
        auto_route_check(big ? "ch big" : "ch small", s1, &ia, !big,
                         ba.contents, bc.contents, n * sizeof(float));
        free(ci);
    }

    // 2. Allen-Cahn: 2 orders at 32x32 over one step is 2048 point-steps,
    //    below the cut; 1024x1024 over 32 steps is 33.5e6, above it.
    for (int big = 0; big < 2; big++) {
        const uint32_t side = big ? 1024u : 32u, orders = big ? 1u : 2u;
        const uint32_t steps = big ? 32u : 1u;
        bm_mat_ac_desc d = bm_mat_ac_desc_default(1u, side, side, orders, steps);
        const size_t n = (size_t)orders * side * side;
        float *ei = (float *)malloc(n * sizeof(float));
        for (size_t i = 0u; i < n; i++) ei[i] = (float)rng_u01(&seed);
        id<MTLBuffer> bi = make_shared_buf(dev, ei, n * sizeof(float));
        id<MTLBuffer> ba = make_shared_buf(dev, NULL, n * sizeof(float));
        id<MTLBuffer> bc = make_shared_buf(dev, NULL, n * sizeof(float));
        bm_status s1 = bm_gpu_mat_allen_cahn_f32(auto_ctx, &d,
                                                  (__bridge void *)bi,
                                                  (__bridge void *)ba, &par, &ia);
        bm_status s2 = bm_gpu_mat_allen_cahn_f32(cpu_ctx, &d,
                                                  (__bridge void *)bi,
                                                  (__bridge void *)bc, &par, &ic);
        CHECK(s2 == BM_OK, "ac cpu arm status %d", (int)s2);
        auto_route_check(big ? "ac big" : "ac small", s1, &ia, !big,
                         ba.contents, bc.contents, n * sizeof(float));
        free(ei);
    }

    // 3. FFT homogenization: 64x64 over 4 iterations is 49152 work units on a
    //    4096-voxel grid, just inside both the work cut and the grid ceiling;
    //    128x128 over 2 iterations is 49152 as well but on a 16384-voxel grid,
    //    above the ceiling, where the CPU arm is level with the GPU from two
    //    iterations up; 64x64 over 60 iterations is 737280, above the cut.
    for (int row = 0; row < 3; row++) {
        const uint32_t side = row == 1 ? 128u : 64u;
        const uint32_t iters = row == 0 ? 4u : (row == 1 ? 2u : 60u);
        bm_mat_homog_desc d = bm_mat_homog_desc_default(1u, side, side, iters,
                                                        BM_MAT_HOMOG_CG);
        const size_t vox = (size_t)side * side, nc = 3u;
        float *lam = (float *)malloc(vox * sizeof(float));
        float *mu = (float *)malloc(vox * sizeof(float));
        for (size_t i = 0u; i < vox; i++) {
            const int p2 = ((i % side) >= side / 2u);
            lam[i] = p2 ? 40.0f : 12.0f;
            mu[i] = p2 ? 16.0f : 4.0f;
        }
        id<MTLBuffer> bl = make_shared_buf(dev, lam, vox * sizeof(float));
        id<MTLBuffer> bm = make_shared_buf(dev, mu, vox * sizeof(float));
        id<MTLBuffer> ba = make_shared_buf(dev, NULL, nc * vox * sizeof(float));
        id<MTLBuffer> bc = make_shared_buf(dev, NULL, nc * vox * sizeof(float));
        id<MTLBuffer> msa = make_shared_buf(dev, NULL, 24u);
        id<MTLBuffer> msc = make_shared_buf(dev, NULL, 24u);
        bm_status s1 = bm_gpu_mat_fft_homog_f32(auto_ctx, &d,
                                                (__bridge void *)bl,
                                                (__bridge void *)bm,
                                                (__bridge void *)ba, NULL,
                                                (__bridge void *)msa, &par, &ia);
        bm_status s2 = bm_gpu_mat_fft_homog_f32(cpu_ctx, &d,
                                                (__bridge void *)bl,
                                                (__bridge void *)bm,
                                                (__bridge void *)bc, NULL,
                                                (__bridge void *)msc, &par, &ic);
        CHECK(s2 == BM_OK, "homog cpu arm status %d row=%d", (int)s2, row);
        auto_route_check(row == 0 ? "homog small"
                                  : (row == 1 ? "homog wide" : "homog big"),
                         s1, &ia, row == 0, ba.contents, bc.contents,
                         nc * vox * sizeof(float));
        free(lam);
        free(mu);
    }

    // 4. Crystal plasticity: 256 grains over 2 steps is 512 grain-steps on a
    //    grain count below 2048, so the CPU arm takes it; 4096 grains over 2
    //    steps is 8192 grain-steps, inside the work cut but above that grain
    //    count, where AUTO already splits the call with HETERO and the CPU arm
    //    does not lead that split; 1024 grains over 128 steps is 131072, above
    //    the work cut, where its lead over the GPU has fallen to 1.1x.
    for (int row = 0; row < 3; row++) {
        const uint32_t B = row == 0 ? 256u : (row == 1 ? 4096u : 1024u);
        const uint32_t steps = row == 0 ? 2u : (row == 1 ? 2u : 128u);
        bm_mat_cp_desc d = bm_mat_cp_desc_default(B, steps, BM_MAT_CP_FCC);
        float *ri = (float *)malloc((size_t)B * 9u * sizeof(float));
        float *gi = (float *)malloc((size_t)B * 12u * sizeof(float));
        float *vg = (float *)calloc((size_t)B * 9u, sizeof(float));
        for (uint32_t i = 0u; i < B; i++) {
            make_rot_zyx(0.01 * (double)(i % 97u), 0.2, 0.3, ri + i * 9u);
            for (int a = 0; a < 12; a++) gi[i * 12u + (uint32_t)a] = 100.0f;
            vg[i * 9u + 0u] = 1e-3f;
            vg[i * 9u + 4u] = -5e-4f;
            vg[i * 9u + 8u] = -5e-4f;
        }
        id<MTLBuffer> bri = make_shared_buf(dev, ri, (size_t)B * 9u * sizeof(float));
        id<MTLBuffer> bgi = make_shared_buf(dev, gi, (size_t)B * 12u * sizeof(float));
        id<MTLBuffer> bvg = make_shared_buf(dev, vg, (size_t)B * 9u * sizeof(float));
        id<MTLBuffer> roa = make_shared_buf(dev, NULL, (size_t)B * 9u * sizeof(float));
        id<MTLBuffer> roc = make_shared_buf(dev, NULL, (size_t)B * 9u * sizeof(float));
        id<MTLBuffer> goa = make_shared_buf(dev, NULL, (size_t)B * 12u * sizeof(float));
        id<MTLBuffer> goc = make_shared_buf(dev, NULL, (size_t)B * 12u * sizeof(float));
        id<MTLBuffer> soa = make_shared_buf(dev, NULL, (size_t)B * 6u * sizeof(float));
        id<MTLBuffer> soc = make_shared_buf(dev, NULL, (size_t)B * 6u * sizeof(float));
        bm_status s1 = bm_gpu_mat_crystal_plast_f32(
            auto_ctx, &d, (__bridge void *)bri, (__bridge void *)bgi, NULL,
            (__bridge void *)bvg, (__bridge void *)roa, (__bridge void *)goa,
            (__bridge void *)soa, NULL, &par, &ia);
        bm_status s2 = bm_gpu_mat_crystal_plast_f32(
            cpu_ctx, &d, (__bridge void *)bri, (__bridge void *)bgi, NULL,
            (__bridge void *)bvg, (__bridge void *)roc, (__bridge void *)goc,
            (__bridge void *)soc, NULL, &par, &ic);
        CHECK(s2 == BM_OK, "cp cpu arm status %d row=%d", (int)s2, row);
        auto_route_check(row == 0 ? "cp small"
                                  : (row == 1 ? "cp split" : "cp big"),
                         s1, &ia, row == 0, roa.contents, roc.contents,
                         (size_t)B * 9u * sizeof(float));
        if (row == 1) {
            CHECK(ia.cpu_items + ia.gpu_items == B, "cp split items %llu",
                  (unsigned long long)(ia.cpu_items + ia.gpu_items));
        }
        free(ri);
        free(gi);
        free(vg);
    }

    // 5. EAM: 32 atoms at 5.5 neighbours is 176 units, below the cut; 4000
    //    atoms at 34.5 neighbours is 138000, above it and still below the
    //    HETERO threshold.
    for (int big = 0; big < 2; big++) {
        const uint32_t nc = big ? 10u : 2u;
        const uint32_t N = 4u * nc * nc * nc;
        const float rc = big ? 4.6f : 2.5f;
        const double a = 3.615;
        bm_mat_eam_desc d =
            bm_mat_eam_desc_default(N, 64u, 64u, (float)((double)nc * a), rc, 20.0f);
        CHECK(bm_mat_eam_desc_check(&d) == BM_OK, "eam desc big=%d", big);
        float *pos = (float *)malloc((size_t)N * 3u * sizeof(float));
        float *phi = (float *)malloc(d.n_r * sizeof(float));
        float *rho = (float *)malloc(d.n_r * sizeof(float));
        float *emb = (float *)malloc(d.n_rho * sizeof(float));
        build_cu_eam_tables(d.n_r, d.n_rho, d.r_cut, d.rho_max, phi, rho, emb);
        build_fcc_lattice(nc, a, pos, &seed, 0.05);
        id<MTLBuffer> bp = make_shared_buf(dev, pos, (size_t)N * 3u * sizeof(float));
        id<MTLBuffer> bph = make_shared_buf(dev, phi, d.n_r * sizeof(float));
        id<MTLBuffer> brh = make_shared_buf(dev, rho, d.n_r * sizeof(float));
        id<MTLBuffer> bem = make_shared_buf(dev, emb, d.n_rho * sizeof(float));
        id<MTLBuffer> fa = make_shared_buf(dev, NULL, (size_t)N * 3u * sizeof(float));
        id<MTLBuffer> fc = make_shared_buf(dev, NULL, (size_t)N * 3u * sizeof(float));
        id<MTLBuffer> ea = make_shared_buf(dev, NULL, (size_t)N * sizeof(float));
        id<MTLBuffer> ec = make_shared_buf(dev, NULL, (size_t)N * sizeof(float));
        bm_status s1 = bm_gpu_mat_eam_f32(
            auto_ctx, &d, (__bridge void *)bp, (__bridge void *)bph,
            (__bridge void *)brh, (__bridge void *)bem, (__bridge void *)fa,
            (__bridge void *)ea, NULL, &par, &ia);
        bm_status s2 = bm_gpu_mat_eam_f32(
            cpu_ctx, &d, (__bridge void *)bp, (__bridge void *)bph,
            (__bridge void *)brh, (__bridge void *)bem, (__bridge void *)fc,
            (__bridge void *)ec, NULL, &par, &ic);
        CHECK(s2 == BM_OK, "eam cpu arm status %d", (int)s2);
        auto_route_check(big ? "eam big" : "eam small", s1, &ia, !big,
                         fa.contents, fc.contents, (size_t)N * 3u * sizeof(float));
        free(pos);
        free(phi);
        free(rho);
        free(emb);
    }
    // 6. Debye XRD: 32 atoms over 16 q-vectors is 16384 pairwise sinc terms,
    //    below the DIRECT cut; 128 atoms over 400 q-vectors is 6.5e6, above it.
    //    HIST has no CPU arm at any measured size, so it stays on the GPU even
    //    when it is small.
    for (int row = 0; row < 3; row++) {
        const uint32_t N = row == 0 ? 32u : (row == 1 ? 128u : 1024u);
        const uint32_t Q = row == 0 ? 16u : 400u;
        const bm_mat_xrd_method method =
            row == 2 ? BM_MAT_XRD_HIST : BM_MAT_XRD_DIRECT;
        bm_mat_xrd_desc d = bm_mat_xrd_desc_default(N, 2u, Q, method);
        if (method == BM_MAT_XRD_HIST) {
            d.n_bins = 4096u;
            d.r_max = 40.0f;
        }
        float *pos = (float *)malloc((size_t)N * 3u * sizeof(float));
        uint32_t *sp = (uint32_t *)malloc((size_t)N * sizeof(uint32_t));
        float *ff = (float *)malloc((size_t)2u * Q * sizeof(float));
        float *qv = (float *)malloc((size_t)Q * sizeof(float));
        for (uint32_t i = 0u; i < N; i++) {
            pos[i * 3u + 0u] = (float)(40.0 * rng_u01(&seed));
            pos[i * 3u + 1u] = (float)(40.0 * rng_u01(&seed));
            pos[i * 3u + 2u] = (float)(40.0 * rng_u01(&seed));
            sp[i] = i % 2u;
        }
        for (uint32_t k = 0u; k < Q; k++) qv[k] = 0.12f * (float)k;
        for (uint32_t s = 0u; s < 2u; s++)
            for (uint32_t k = 0u; k < Q; k++)
                ff[s * Q + k] = (float)((10.0 + 4.0 * s) * exp(-0.02 * qv[k] * qv[k]));
        id<MTLBuffer> bp = make_shared_buf(dev, pos, (size_t)N * 3u * sizeof(float));
        id<MTLBuffer> bsp = make_shared_buf(dev, sp, (size_t)N * sizeof(uint32_t));
        id<MTLBuffer> bff = make_shared_buf(dev, ff, (size_t)2u * Q * sizeof(float));
        id<MTLBuffer> bq = make_shared_buf(dev, qv, (size_t)Q * sizeof(float));
        id<MTLBuffer> oa = make_shared_buf(dev, NULL, (size_t)Q * sizeof(float));
        id<MTLBuffer> oc = make_shared_buf(dev, NULL, (size_t)Q * sizeof(float));
        bm_status s1 = bm_gpu_mat_debye_xrd_f32(
            auto_ctx, &d, (__bridge void *)bp, (__bridge void *)bsp,
            (__bridge void *)bff, (__bridge void *)bq, (__bridge void *)oa,
            &par, &ia);
        bm_status s2 = bm_gpu_mat_debye_xrd_f32(
            cpu_ctx, &d, (__bridge void *)bp, (__bridge void *)bsp,
            (__bridge void *)bff, (__bridge void *)bq, (__bridge void *)oc,
            &par, &ic);
        CHECK(s2 == BM_OK, "xrd cpu arm status %d row=%d", (int)s2, row);
        const char *what = row == 0 ? "xrd direct small"
                                    : (row == 1 ? "xrd direct big"
                                                : "xrd hist");
        auto_route_check(what, s1, &ia, row == 0, oa.contents, oc.contents,
                         (size_t)Q * sizeof(float));
        free(pos);
        free(sp);
        free(ff);
        free(qv);
    }
}

static void test_hw_private_and_errors(id<MTLDevice> dev, id<MTLCommandQueue> q,
                                       bm_gpu_mat *ctxs[4])
{
    uint64_t seed = 17420ull;

    // 1. Cahn-Hilliard private matrix + NaN check
    {
        bm_mat_ch_desc d = bm_mat_ch_desc_default(1u, 1u, 32u, 32u, 3u, BM_MAT_CH_ASYM_01);
        float ci[1024], ref[1024], got[1024];
        for (int i = 0; i < 1024; i++) ci[i] = 0.5f + 0.1f * (float)(2.0 * rng_u01(&seed) - 1.0);
        CHECK(bm_cpu_mat_cahn_hilliard_f32(&d, ci, ref, NULL, NULL) == BM_OK, "priv ch ref");
        id<MTLBuffer> pi = make_private_buf(dev, q, ci, sizeof ci);
        id<MTLBuffer> po = make_private_buf(dev, q, NULL, sizeof got);
        CHECK(bm_gpu_mat_cahn_hilliard_f32(ctxs[BM_MAT_CPU], &d, (__bridge void *)pi, (__bridge void *)po, NULL, NULL) == BM_ERR_ARG, "priv ch CPU");
        CHECK(bm_gpu_mat_cahn_hilliard_f32(ctxs[BM_MAT_HETERO], &d, (__bridge void *)pi, (__bridge void *)po, NULL, NULL) == BM_ERR_ARG, "priv ch HETERO");
        CHECK(bm_gpu_mat_cahn_hilliard_f32(ctxs[BM_MAT_GPU], &d, (__bridge void *)pi, (__bridge void *)po, NULL, NULL) == BM_OK, "priv ch GPU");
        read_private_buf(dev, q, po, got, sizeof got);
        CHECK(rel_l2(got, ref, 1024u) < 2e-5, "priv ch GPU parity");
        CHECK(bm_gpu_mat_cahn_hilliard_f32(ctxs[BM_MAT_AUTO], &d, (__bridge void *)pi, (__bridge void *)po, NULL, NULL) == BM_OK, "priv ch AUTO");
        ci[500] = NAN;
        id<MTLBuffer> pnan = make_private_buf(dev, q, ci, sizeof ci);
        CHECK(bm_gpu_mat_cahn_hilliard_f32(ctxs[BM_MAT_GPU], &d, (__bridge void *)pnan, (__bridge void *)po, NULL, NULL) == BM_ERR_NONFINITE, "priv ch NaN");
    }

    // 2. Allen-Cahn private matrix + NaN check
    {
        bm_mat_ac_desc d = bm_mat_ac_desc_default(1u, 32u, 32u, 4u, 4u);
        float ei[4096], ref[4096], got[4096];
        for (int i = 0; i < 4096; i++) ei[i] = 0.5f * (float)rng_u01(&seed);
        CHECK(bm_cpu_mat_allen_cahn_f32(&d, ei, ref, NULL, NULL) == BM_OK, "priv ac ref");
        id<MTLBuffer> pi = make_private_buf(dev, q, ei, sizeof ei);
        id<MTLBuffer> po = make_private_buf(dev, q, NULL, sizeof got);
        CHECK(bm_gpu_mat_allen_cahn_f32(ctxs[BM_MAT_CPU], &d, (__bridge void *)pi, (__bridge void *)po, NULL, NULL) == BM_ERR_ARG, "priv ac CPU");
        CHECK(bm_gpu_mat_allen_cahn_f32(ctxs[BM_MAT_HETERO], &d, (__bridge void *)pi, (__bridge void *)po, NULL, NULL) == BM_ERR_ARG, "priv ac HETERO");
        CHECK(bm_gpu_mat_allen_cahn_f32(ctxs[BM_MAT_GPU], &d, (__bridge void *)pi, (__bridge void *)po, NULL, NULL) == BM_OK, "priv ac GPU");
        read_private_buf(dev, q, po, got, sizeof got);
        CHECK(rel_l2(got, ref, 4096u) < 2e-5, "priv ac GPU parity");
        CHECK(bm_gpu_mat_allen_cahn_f32(ctxs[BM_MAT_AUTO], &d, (__bridge void *)pi, (__bridge void *)po, NULL, NULL) == BM_OK, "priv ac AUTO");
        ei[777] = INFINITY;
        id<MTLBuffer> pnan = make_private_buf(dev, q, ei, sizeof ei);
        CHECK(bm_gpu_mat_allen_cahn_f32(ctxs[BM_MAT_GPU], &d, (__bridge void *)pnan, (__bridge void *)po, NULL, NULL) == BM_ERR_NONFINITE, "priv ac Inf");
    }

    // 3. FFT Homogenization private matrix (auto lambda0/mu0) + NONFINITE > RANGE
    {
        bm_mat_homog_desc d = bm_mat_homog_desc_default(1u, 32u, 32u, 4u, BM_MAT_HOMOG_CG);
        float lam[1024], mu[1024], eref[3072], egot[3072], mref[6], mgot[6];
        for (int i = 0; i < 1024; i++) {
            lam[i] = (i & 15) < 4 ? 60.0f : 20.0f;
            mu[i] = (i & 15) < 4 ? 30.0f : 10.0f;
        }
        CHECK(bm_cpu_mat_fft_homog_f32(&d, lam, mu, eref, NULL, mref, NULL, NULL) == BM_OK, "priv hom ref");
        id<MTLBuffer> pl = make_private_buf(dev, q, lam, sizeof lam);
        id<MTLBuffer> pm = make_private_buf(dev, q, mu, sizeof mu);
        id<MTLBuffer> pe = make_private_buf(dev, q, NULL, sizeof egot);
        id<MTLBuffer> pms = make_private_buf(dev, q, NULL, sizeof mgot);
        CHECK(bm_gpu_mat_fft_homog_f32(ctxs[BM_MAT_CPU], &d, (__bridge void *)pl, (__bridge void *)pm, (__bridge void *)pe, NULL, (__bridge void *)pms, NULL, NULL) == BM_ERR_ARG, "priv hom CPU");
        CHECK(bm_gpu_mat_fft_homog_f32(ctxs[BM_MAT_HETERO], &d, (__bridge void *)pl, (__bridge void *)pm, (__bridge void *)pe, NULL, (__bridge void *)pms, NULL, NULL) == BM_ERR_ARG, "priv hom HETERO");
        CHECK(bm_gpu_mat_fft_homog_f32(ctxs[BM_MAT_GPU], &d, (__bridge void *)pl, (__bridge void *)pm, (__bridge void *)pe, NULL, (__bridge void *)pms, NULL, NULL) == BM_OK, "priv hom GPU");
        read_private_buf(dev, q, pe, egot, sizeof egot);
        read_private_buf(dev, q, pms, mgot, sizeof mgot);
        CHECK(rel_l2(egot, eref, 3072u) < 2e-4, "priv hom eps parity");
        CHECK(rel_l2(mgot, mref, 6u) < 1e-4, "priv hom ms parity");
        CHECK(bm_gpu_mat_fft_homog_f32(ctxs[BM_MAT_AUTO], &d, (__bridge void *)pl, (__bridge void *)pm, (__bridge void *)pe, NULL, (__bridge void *)pms, NULL, NULL) == BM_OK, "priv hom AUTO");

        // Strict NONFINITE > RANGE on private buffers
        mu[0] = -1.0f;
        lam[1023] = NAN;
        id<MTLBuffer> pl_nan = make_private_buf(dev, q, lam, sizeof lam);
        id<MTLBuffer> pm_rng = make_private_buf(dev, q, mu, sizeof mu);
        CHECK(bm_gpu_mat_fft_homog_f32(ctxs[BM_MAT_GPU], &d, (__bridge void *)pl_nan, (__bridge void *)pm_rng, (__bridge void *)pe, NULL, (__bridge void *)pms, NULL, NULL) == BM_ERR_NONFINITE,
              "priv hom NONFINITE > RANGE");
        CHECK(bm_gpu_mat_fft_homog_f32(ctxs[BM_MAT_GPU], &d, (__bridge void *)pl, (__bridge void *)pm_rng, (__bridge void *)pe, NULL, (__bridge void *)pms, NULL, NULL) == BM_ERR_RANGE,
              "priv hom RANGE");
    }

    // 4. Crystal Plasticity private matrix + NONFINITE > RANGE
    {
        const uint32_t B = 64u;
        bm_mat_cp_desc d = bm_mat_cp_desc_default(B, 4u, BM_MAT_CP_FCC);
        float ri[64*9], gi[64*12], vg[64*9], ro[64*9], go[64*12], so[64*6], sgot[64*6];
        memset(vg, 0, sizeof vg);
        for (uint32_t b = 0u; b < B; b++) {
            make_rot_zyx(0.1 * b, 0.2, 0.3, ri + b * 9u);
            for (int a = 0; a < 12; a++) gi[b * 12u + a] = 50.0f;
            vg[b * 9u + 0] = 0.03f; vg[b * 9u + 4] = -0.015f; vg[b * 9u + 8] = -0.015f;
        }
        CHECK(bm_cpu_mat_crystal_plast_f32(&d, ri, gi, NULL, vg, ro, go, so, NULL, NULL, NULL) == BM_OK, "priv cp ref");
        id<MTLBuffer> pri = make_private_buf(dev, q, ri, sizeof ri);
        id<MTLBuffer> pgi = make_private_buf(dev, q, gi, sizeof gi);
        id<MTLBuffer> pvg = make_private_buf(dev, q, vg, sizeof vg);
        id<MTLBuffer> pro = make_private_buf(dev, q, NULL, sizeof ro);
        id<MTLBuffer> pgo = make_private_buf(dev, q, NULL, sizeof go);
        id<MTLBuffer> pso = make_private_buf(dev, q, NULL, sizeof so);
        CHECK(bm_gpu_mat_crystal_plast_f32(ctxs[BM_MAT_CPU], &d, (__bridge void *)pri, (__bridge void *)pgi, NULL, (__bridge void *)pvg, (__bridge void *)pro, (__bridge void *)pgo, (__bridge void *)pso, NULL, NULL, NULL) == BM_ERR_ARG, "priv cp CPU");
        CHECK(bm_gpu_mat_crystal_plast_f32(ctxs[BM_MAT_HETERO], &d, (__bridge void *)pri, (__bridge void *)pgi, NULL, (__bridge void *)pvg, (__bridge void *)pro, (__bridge void *)pgo, (__bridge void *)pso, NULL, NULL, NULL) == BM_ERR_ARG, "priv cp HETERO");
        CHECK(bm_gpu_mat_crystal_plast_f32(ctxs[BM_MAT_GPU], &d, (__bridge void *)pri, (__bridge void *)pgi, NULL, (__bridge void *)pvg, (__bridge void *)pro, (__bridge void *)pgo, (__bridge void *)pso, NULL, NULL, NULL) == BM_OK, "priv cp GPU");
        read_private_buf(dev, q, pso, sgot, sizeof sgot);
        CHECK(rel_l2(sgot, so, B * 6u) < 2e-5, "priv cp GPU parity");
        CHECK(bm_gpu_mat_crystal_plast_f32(ctxs[BM_MAT_AUTO], &d, (__bridge void *)pri, (__bridge void *)pgi, NULL, (__bridge void *)pvg, (__bridge void *)pro, (__bridge void *)pgo, (__bridge void *)pso, NULL, NULL, NULL) == BM_OK, "priv cp AUTO");

        gi[0] = -1.0f;
        vg[B * 9u - 1u] = NAN;
        id<MTLBuffer> pgi_rng = make_private_buf(dev, q, gi, sizeof gi);
        id<MTLBuffer> pvg_nan = make_private_buf(dev, q, vg, sizeof vg);
        CHECK(bm_gpu_mat_crystal_plast_f32(ctxs[BM_MAT_GPU], &d, (__bridge void *)pri, (__bridge void *)pgi_rng, NULL, (__bridge void *)pvg_nan, (__bridge void *)pro, (__bridge void *)pgo, (__bridge void *)pso, NULL, NULL, NULL) == BM_ERR_NONFINITE,
              "priv cp NONFINITE > RANGE");
        CHECK(bm_gpu_mat_crystal_plast_f32(ctxs[BM_MAT_GPU], &d, (__bridge void *)pri, (__bridge void *)pgi_rng, NULL, (__bridge void *)pvg, (__bridge void *)pro, (__bridge void *)pgo, (__bridge void *)pso, NULL, NULL, NULL) == BM_ERR_RANGE,
              "priv cp RANGE");
    }

    // 5. EAM private matrix + NaN check
    {
        const uint32_t nc = 3u, N = 4u * nc * nc * nc;
        bm_mat_eam_desc d = bm_mat_eam_desc_default(N, 64u, 64u, (float)(nc * 3.615), 4.6f, 20.0f);
        float pos[108*3], phi[64], rho[64], emb[64], fref[108*3], eref[108], fgot[108*3];
        build_cu_eam_tables(64u, 64u, d.r_cut, d.rho_max, phi, rho, emb);
        build_fcc_lattice(nc, 3.615, pos, &seed, 0.12);
        CHECK(bm_cpu_mat_eam_f32(&d, pos, phi, rho, emb, fref, eref, NULL, NULL, NULL) == BM_OK, "priv eam ref");
        id<MTLBuffer> pp = make_private_buf(dev, q, pos, sizeof pos);
        id<MTLBuffer> pph = make_private_buf(dev, q, phi, sizeof phi);
        id<MTLBuffer> prh = make_private_buf(dev, q, rho, sizeof rho);
        id<MTLBuffer> pem = make_private_buf(dev, q, emb, sizeof emb);
        id<MTLBuffer> pfo = make_private_buf(dev, q, NULL, sizeof fgot);
        id<MTLBuffer> peo = make_private_buf(dev, q, NULL, sizeof eref);
        CHECK(bm_gpu_mat_eam_f32(ctxs[BM_MAT_CPU], &d, (__bridge void *)pp, (__bridge void *)pph, (__bridge void *)prh, (__bridge void *)pem, (__bridge void *)pfo, (__bridge void *)peo, NULL, NULL, NULL) == BM_ERR_ARG, "priv eam CPU");
        CHECK(bm_gpu_mat_eam_f32(ctxs[BM_MAT_HETERO], &d, (__bridge void *)pp, (__bridge void *)pph, (__bridge void *)prh, (__bridge void *)pem, (__bridge void *)pfo, (__bridge void *)peo, NULL, NULL, NULL) == BM_ERR_ARG, "priv eam HETERO");
        CHECK(bm_gpu_mat_eam_f32(ctxs[BM_MAT_GPU], &d, (__bridge void *)pp, (__bridge void *)pph, (__bridge void *)prh, (__bridge void *)pem, (__bridge void *)pfo, (__bridge void *)peo, NULL, NULL, NULL) == BM_OK, "priv eam GPU");
        read_private_buf(dev, q, pfo, fgot, sizeof fgot);
        CHECK(rel_l2(fgot, fref, N * 3u) < 2e-5, "priv eam GPU parity");
        CHECK(bm_gpu_mat_eam_f32(ctxs[BM_MAT_AUTO], &d, (__bridge void *)pp, (__bridge void *)pph, (__bridge void *)prh, (__bridge void *)pem, (__bridge void *)pfo, (__bridge void *)peo, NULL, NULL, NULL) == BM_OK, "priv eam AUTO");
        pos[9] = NAN;
        id<MTLBuffer> pp_nan = make_private_buf(dev, q, pos, sizeof pos);
        CHECK(bm_gpu_mat_eam_f32(ctxs[BM_MAT_GPU], &d, (__bridge void *)pp_nan, (__bridge void *)pph, (__bridge void *)prh, (__bridge void *)pem, (__bridge void *)pfo, (__bridge void *)peo, NULL, NULL, NULL) == BM_ERR_NONFINITE, "priv eam NaN");
    }

    // 6. Debye XRD private matrix + NONFINITE > RANGE
    {
        bm_mat_xrd_desc d = bm_mat_xrd_desc_default(64u, 2u, 32u, BM_MAT_XRD_HIST);
        d.n_bins = 512u; d.r_max = 20.0f;
        float pos[64*3], ff[64], qv[32], ref[32], got[32];
        uint32_t sp[64];
        for (uint32_t i = 0u; i < 64u; i++) {
            pos[i*3] = (float)(10.0 * rng_u01(&seed));
            pos[i*3+1] = (float)(10.0 * rng_u01(&seed));
            pos[i*3+2] = (float)(10.0 * rng_u01(&seed));
            sp[i] = i & 1u;
        }
        for (int i = 0; i < 32; i++) { qv[i] = 0.2f * i; ff[i] = 10.0f; ff[32 + i] = 14.0f; }
        CHECK(bm_cpu_mat_debye_xrd_f32(&d, pos, sp, ff, qv, ref, NULL, NULL) == BM_OK, "priv xrd ref");
        id<MTLBuffer> pp = make_private_buf(dev, q, pos, sizeof pos);
        id<MTLBuffer> psp = make_private_buf(dev, q, sp, sizeof sp);
        id<MTLBuffer> pff = make_private_buf(dev, q, ff, sizeof ff);
        id<MTLBuffer> pq = make_private_buf(dev, q, qv, sizeof qv);
        id<MTLBuffer> po = make_private_buf(dev, q, NULL, sizeof got);
        CHECK(bm_gpu_mat_debye_xrd_f32(ctxs[BM_MAT_CPU], &d, (__bridge void *)pp, (__bridge void *)psp, (__bridge void *)pff, (__bridge void *)pq, (__bridge void *)po, NULL, NULL) == BM_ERR_ARG, "priv xrd CPU");
        CHECK(bm_gpu_mat_debye_xrd_f32(ctxs[BM_MAT_HETERO], &d, (__bridge void *)pp, (__bridge void *)psp, (__bridge void *)pff, (__bridge void *)pq, (__bridge void *)po, NULL, NULL) == BM_ERR_ARG, "priv xrd HETERO");
        CHECK(bm_gpu_mat_debye_xrd_f32(ctxs[BM_MAT_GPU], &d, (__bridge void *)pp, (__bridge void *)psp, (__bridge void *)pff, (__bridge void *)pq, (__bridge void *)po, NULL, NULL) == BM_OK, "priv xrd GPU");
        read_private_buf(dev, q, po, got, sizeof got);
        CHECK(rel_l2(got, ref, 32u) < 3e-5, "priv xrd GPU parity");
        CHECK(bm_gpu_mat_debye_xrd_f32(ctxs[BM_MAT_AUTO], &d, (__bridge void *)pp, (__bridge void *)psp, (__bridge void *)pff, (__bridge void *)pq, (__bridge void *)po, NULL, NULL) == BM_OK, "priv xrd AUTO");

        sp[0] = 5u;
        qv[31] = NAN;
        id<MTLBuffer> psp_rng = make_private_buf(dev, q, sp, sizeof sp);
        id<MTLBuffer> pq_nan = make_private_buf(dev, q, qv, sizeof qv);
        CHECK(bm_gpu_mat_debye_xrd_f32(ctxs[BM_MAT_GPU], &d, (__bridge void *)pp, (__bridge void *)psp_rng, (__bridge void *)pff, (__bridge void *)pq_nan, (__bridge void *)po, NULL, NULL) == BM_ERR_NONFINITE,
              "priv xrd NONFINITE > RANGE");
        CHECK(bm_gpu_mat_debye_xrd_f32(ctxs[BM_MAT_GPU], &d, (__bridge void *)pp, (__bridge void *)psp_rng, (__bridge void *)pff, (__bridge void *)pq, (__bridge void *)po, NULL, NULL) == BM_ERR_RANGE,
              "priv xrd RANGE");
    }
}

static void test_hw_single_cb_encode_canaries_and_inflight(id<MTLDevice> dev,
                                                         id<MTLCommandQueue> q,
                                                         bm_gpu_mat *gpu_ctx)
{
    uint64_t seed = 17430ull;
    const size_t off = 4u, tail = 64u; // non-16B-aligned off4=4u!

    // Prepare inputs and CPU references for ALL SIX pillars at large-enough fast-path shapes
    bm_mat_ch_desc ch_d = bm_mat_ch_desc_default(1u, 1u, 128u, 128u, 4u, BM_MAT_CH_ASYM_01);
    const size_t ch_n = 128u * 128u;
    float *ch_in = (float *)malloc(ch_n * sizeof(float));
    float *ch_ref = (float *)malloc(ch_n * sizeof(float));
    for (size_t i = 0u; i < ch_n; i++) ch_in[i] = 0.5f + 0.1f * (float)(2.0 * rng_u01(&seed) - 1.0);
    CHECK(bm_cpu_mat_cahn_hilliard_f32(&ch_d, ch_in, ch_ref, NULL, NULL) == BM_OK, "enc ch ref");

    bm_mat_ac_desc ac_d = bm_mat_ac_desc_default(1u, 64u, 64u, 8u, 8u);
    const size_t ac_n = 8u * 64u * 64u;
    float *ac_in = (float *)malloc(ac_n * sizeof(float));
    float *ac_ref = (float *)malloc(ac_n * sizeof(float));
    for (size_t i = 0u; i < ac_n; i++) ac_in[i] = 0.4f * (float)rng_u01(&seed);
    CHECK(bm_cpu_mat_allen_cahn_f32(&ac_d, ac_in, ac_ref, NULL, NULL) == BM_OK, "enc ac ref");

    bm_mat_homog_desc hm_d = bm_mat_homog_desc_default(1u, 64u, 64u, 4u, BM_MAT_HOMOG_CG);
    const size_t hm_nv = 64u * 64u;
    float *hm_l = (float *)malloc(hm_nv * sizeof(float));
    float *hm_m = (float *)malloc(hm_nv * sizeof(float));
    float *hm_eref = (float *)malloc(3u * hm_nv * sizeof(float));
    float *hm_sref = (float *)malloc(3u * hm_nv * sizeof(float));
    float hm_mref[6];
    for (size_t i = 0u; i < hm_nv; i++) {
        hm_l[i] = (i & 31u) < 10u ? 60.0f : 20.0f;
        hm_m[i] = (i & 31u) < 10u ? 30.0f : 10.0f;
    }
    CHECK(bm_cpu_mat_fft_homog_f32(&hm_d, hm_l, hm_m, hm_eref, hm_sref, hm_mref, NULL, NULL) == BM_OK, "enc hm ref");

    bm_mat_cp_desc cp_d = bm_mat_cp_desc_default(256u, 8u, BM_MAT_CP_FCC);
    float *cp_ri = (float *)malloc(256u * 9u * sizeof(float));
    float *cp_gi = (float *)malloc(256u * 12u * sizeof(float));
    float *cp_vg = (float *)malloc(256u * 9u * sizeof(float));
    float *cp_ro = (float *)malloc(256u * 9u * sizeof(float));
    float *cp_go = (float *)malloc(256u * 12u * sizeof(float));
    float *cp_so = (float *)malloc(256u * 6u * sizeof(float));
    float *cp_dp = (float *)malloc(256u * 6u * sizeof(float));
    memset(cp_vg, 0, 256u * 9u * sizeof(float));
    for (uint32_t b = 0u; b < 256u; b++) {
        make_rot_zyx(0.05 * b, 0.2, 0.3, cp_ri + b * 9u);
        for (int a = 0; a < 12; a++) cp_gi[b * 12u + a] = 50.0f;
        cp_vg[b * 9u + 0] = 0.04f; cp_vg[b * 9u + 4] = -0.02f; cp_vg[b * 9u + 8] = -0.02f;
    }
    CHECK(bm_cpu_mat_crystal_plast_f32(&cp_d, cp_ri, cp_gi, NULL, cp_vg, cp_ro, cp_go, cp_so, cp_dp, NULL, NULL) == BM_OK, "enc cp ref");

    const uint32_t eam_nc = 4u, eam_N = 256u;
    bm_mat_eam_desc em_d = bm_mat_eam_desc_default(eam_N, 128u, 128u, (float)(eam_nc * 3.615), 4.6f, 20.0f);
    float *em_pos = (float *)malloc(eam_N * 3u * sizeof(float));
    float *em_phi = (float *)malloc(128u * sizeof(float));
    float *em_rho = (float *)malloc(128u * sizeof(float));
    float *em_emb = (float *)malloc(128u * sizeof(float));
    float *em_fref = (float *)malloc(eam_N * 3u * sizeof(float));
    float *em_eref = (float *)malloc(eam_N * sizeof(float));
    float em_vref[6];
    build_cu_eam_tables(128u, 128u, em_d.r_cut, em_d.rho_max, em_phi, em_rho, em_emb);
    build_fcc_lattice(eam_nc, 3.615, em_pos, &seed, 0.14);
    CHECK(bm_cpu_mat_eam_f32(&em_d, em_pos, em_phi, em_rho, em_emb, em_fref, em_eref, em_vref, NULL, NULL) == BM_OK, "enc em ref");

    bm_mat_xrd_desc xd_d = bm_mat_xrd_desc_default(256u, 2u, 128u, BM_MAT_XRD_HIST);
    xd_d.n_bins = 1024u; xd_d.r_max = 25.0f;
    float *xd_pos = (float *)malloc(256u * 3u * sizeof(float));
    uint32_t *xd_sp = (uint32_t *)malloc(256u * sizeof(uint32_t));
    float *xd_ff = (float *)malloc(2u * 128u * sizeof(float));
    float *xd_q = (float *)malloc(128u * sizeof(float));
    float *xd_ref = (float *)malloc(128u * sizeof(float));
    for (uint32_t i = 0u; i < 256u; i++) {
        xd_pos[i*3] = (float)(10.0 * rng_u01(&seed));
        xd_pos[i*3+1] = (float)(10.0 * rng_u01(&seed));
        xd_pos[i*3+2] = (float)(10.0 * rng_u01(&seed));
        xd_sp[i] = i & 1u;
    }
    for (uint32_t k = 0u; k < 128u; k++) {
        xd_q[k] = 0.1f * (float)k;
        xd_ff[k] = 10.0f; xd_ff[128u + k] = 15.0f;
    }
    CHECK(bm_cpu_mat_debye_xrd_f32(&xd_d, xd_pos, xd_sp, xd_ff, xd_q, xd_ref, NULL, NULL) == BM_OK, "enc xd ref");

    // Canary-wrapped buffers at off4 = 4u
    id<MTLBuffer> b_ch_i = make_canary_buf(dev, off, ch_in, ch_n * 4u, tail);
    id<MTLBuffer> b_ch_o = make_canary_buf(dev, off, NULL, ch_n * 4u, tail);
    id<MTLBuffer> b_ch_s = make_canary_buf(dev, off, NULL, 16u, tail);

    id<MTLBuffer> b_ac_i = make_canary_buf(dev, off, ac_in, ac_n * 4u, tail);
    id<MTLBuffer> b_ac_o = make_canary_buf(dev, off, NULL, ac_n * 4u, tail);
    id<MTLBuffer> b_ac_s = make_canary_buf(dev, off, NULL, 16u, tail);

    id<MTLBuffer> b_hm_l = make_canary_buf(dev, off, hm_l, hm_nv * 4u, tail);
    id<MTLBuffer> b_hm_m = make_canary_buf(dev, off, hm_m, hm_nv * 4u, tail);
    id<MTLBuffer> b_hm_e = make_canary_buf(dev, off, NULL, 3u * hm_nv * 4u, tail);
    id<MTLBuffer> b_hm_sg = make_canary_buf(dev, off, NULL, 3u * hm_nv * 4u, tail);
    id<MTLBuffer> b_hm_ms = make_canary_buf(dev, off, NULL, 24u, tail);
    id<MTLBuffer> b_hm_s = make_canary_buf(dev, off, NULL, 16u, tail);

    id<MTLBuffer> b_cp_ri = make_canary_buf(dev, off, cp_ri, 256u * 9u * 4u, tail);
    id<MTLBuffer> b_cp_gi = make_canary_buf(dev, off, cp_gi, 256u * 12u * 4u, tail);
    id<MTLBuffer> b_cp_vg = make_canary_buf(dev, off, cp_vg, 256u * 9u * 4u, tail);
    id<MTLBuffer> b_cp_ro = make_canary_buf(dev, off, NULL, 256u * 9u * 4u, tail);
    id<MTLBuffer> b_cp_go = make_canary_buf(dev, off, NULL, 256u * 12u * 4u, tail);
    id<MTLBuffer> b_cp_so = make_canary_buf(dev, off, NULL, 256u * 6u * 4u, tail);
    id<MTLBuffer> b_cp_dp = make_canary_buf(dev, off, NULL, 256u * 6u * 4u, tail);
    id<MTLBuffer> b_cp_s = make_canary_buf(dev, off, NULL, 16u, tail);

    id<MTLBuffer> b_em_p = make_canary_buf(dev, off, em_pos, eam_N * 3u * 4u, tail);
    id<MTLBuffer> b_em_ph = make_canary_buf(dev, off, em_phi, 128u * 4u, tail);
    id<MTLBuffer> b_em_rh = make_canary_buf(dev, off, em_rho, 128u * 4u, tail);
    id<MTLBuffer> b_em_eb = make_canary_buf(dev, off, em_emb, 128u * 4u, tail);
    id<MTLBuffer> b_em_fo = make_canary_buf(dev, off, NULL, eam_N * 3u * 4u, tail);
    id<MTLBuffer> b_em_eo = make_canary_buf(dev, off, NULL, eam_N * 4u, tail);
    id<MTLBuffer> b_em_vo = make_canary_buf(dev, off, NULL, 24u, tail);
    id<MTLBuffer> b_em_s = make_canary_buf(dev, off, NULL, 16u, tail);

    id<MTLBuffer> b_xd_p = make_canary_buf(dev, off, xd_pos, 256u * 3u * 4u, tail);
    id<MTLBuffer> b_xd_sp = make_canary_buf(dev, off, xd_sp, 256u * 4u, tail);
    id<MTLBuffer> b_xd_ff = make_canary_buf(dev, off, xd_ff, 256u * 4u, tail);
    id<MTLBuffer> b_xd_q = make_canary_buf(dev, off, xd_q, 128u * 4u, tail);
    id<MTLBuffer> b_xd_o = make_canary_buf(dev, off, NULL, 128u * 4u, tail);
    id<MTLBuffer> b_xd_s = make_canary_buf(dev, off, NULL, 16u, tail);

    // (a) Single MTLCommandBuffer chaining ALL SIX _encode APIs + pre-encoder atomicity check
    id<MTLCommandBuffer> cb = [q commandBuffer];
    CHECK(bm_gpu_mat_cahn_hilliard_f32_encode(gpu_ctx, (__bridge void *)cb, &ch_d,
              (__bridge void *)b_ch_i, off, (__bridge void *)b_ch_o, off,
              (__bridge void *)b_ch_s, off) == BM_OK, "enc ch");
    // Pre-encoder atomicity: rejected calls (unaligned offset=2) must NOT corrupt cb!
    CHECK(bm_gpu_mat_allen_cahn_f32_encode(gpu_ctx, (__bridge void *)cb, &ac_d,
              (__bridge void *)b_ac_i, 2u, (__bridge void *)b_ac_o, off,
              (__bridge void *)b_ac_s, off) == BM_ERR_ARG, "enc ac bad align");
    CHECK(bm_gpu_mat_allen_cahn_f32_encode(gpu_ctx, (__bridge void *)cb, &ac_d,
              (__bridge void *)b_ac_i, off, (__bridge void *)b_ac_o, off,
              (__bridge void *)b_ac_s, off) == BM_OK, "enc ac");
    CHECK(bm_gpu_mat_fft_homog_f32_encode(gpu_ctx, (__bridge void *)cb, &hm_d,
              (__bridge void *)b_hm_l, off, (__bridge void *)b_hm_m, off,
              (__bridge void *)b_hm_e, off, (__bridge void *)b_hm_sg, off,
              (__bridge void *)b_hm_ms, off, (__bridge void *)b_hm_s, off) == BM_OK, "enc hm");
    CHECK(bm_gpu_mat_crystal_plast_f32_encode(gpu_ctx, (__bridge void *)cb, &cp_d,
              (__bridge void *)b_cp_ri, off, (__bridge void *)b_cp_gi, off,
              NULL, 0u, (__bridge void *)b_cp_vg, off, (__bridge void *)b_cp_ro, off,
              (__bridge void *)b_cp_go, off, (__bridge void *)b_cp_so, off,
              (__bridge void *)b_cp_dp, off, (__bridge void *)b_cp_s, off) == BM_OK, "enc cp");
    CHECK(bm_gpu_mat_eam_f32_encode(gpu_ctx, (__bridge void *)cb, &em_d,
              (__bridge void *)b_em_p, off, (__bridge void *)b_em_ph, off,
              (__bridge void *)b_em_rh, off, (__bridge void *)b_em_eb, off,
              (__bridge void *)b_em_fo, off, (__bridge void *)b_em_eo, off,
              (__bridge void *)b_em_vo, off, (__bridge void *)b_em_s, off) == BM_OK, "enc em");
    CHECK(bm_gpu_mat_debye_xrd_f32_encode(gpu_ctx, (__bridge void *)cb, &xd_d,
              (__bridge void *)b_xd_p, off, (__bridge void *)b_xd_sp, off,
              (__bridge void *)b_xd_ff, off, (__bridge void *)b_xd_q, off,
              (__bridge void *)b_xd_o, off, (__bridge void *)b_xd_s, off) == BM_OK, "enc xd");
    [cb commit];
    [cb waitUntilCompleted];
    CHECK(cb.status == MTLCommandBufferStatusCompleted, "single CB failed: %lu", (unsigned long)cb.status);

    check_canaries(b_ch_o, off, ch_n * 4u, tail, "ch_o");
    check_canaries(b_ch_s, off, 16u, tail, "ch_s");
    check_canaries(b_ac_o, off, ac_n * 4u, tail, "ac_o");
    check_canaries(b_ac_s, off, 16u, tail, "ac_s");
    check_canaries(b_hm_e, off, 3u * hm_nv * 4u, tail, "hm_e");
    check_canaries(b_hm_sg, off, 3u * hm_nv * 4u, tail, "hm_sg");
    check_canaries(b_hm_ms, off, 24u, tail, "hm_ms");
    check_canaries(b_hm_s, off, 16u, tail, "hm_s");
    check_canaries(b_cp_ro, off, 256u * 9u * 4u, tail, "cp_ro");
    check_canaries(b_cp_go, off, 256u * 12u * 4u, tail, "cp_go");
    check_canaries(b_cp_so, off, 256u * 6u * 4u, tail, "cp_so");
    check_canaries(b_cp_dp, off, 256u * 6u * 4u, tail, "cp_dp");
    check_canaries(b_cp_s, off, 16u, tail, "cp_s");
    check_canaries(b_em_fo, off, eam_N * 3u * 4u, tail, "em_fo");
    check_canaries(b_em_eo, off, eam_N * 4u, tail, "em_eo");
    check_canaries(b_em_vo, off, 24u, tail, "em_vo");
    check_canaries(b_em_s, off, 16u, tail, "em_s");
    check_canaries(b_xd_o, off, 128u * 4u, tail, "xd_o");
    check_canaries(b_xd_s, off, 16u, tail, "xd_s");

    CHECK(rel_l2((const float *)((uint8_t *)b_ch_o.contents + off), ch_ref, ch_n) < 2e-5, "enc ch parity");
    CHECK(rel_l2((const float *)((uint8_t *)b_ac_o.contents + off), ac_ref, ac_n) < 2e-5, "enc ac parity");
    CHECK(rel_l2((const float *)((uint8_t *)b_hm_e.contents + off), hm_eref, 3u * hm_nv) < 2e-4, "enc hm parity");
    CHECK(rel_l2((const float *)((uint8_t *)b_cp_so.contents + off), cp_so, 256u * 6u) < 2e-5, "enc cp parity");
    CHECK(rel_l2((const float *)((uint8_t *)b_em_fo.contents + off), em_fref, eam_N * 3u) < 2e-5, "enc em parity");
    CHECK(rel_l2((const float *)((uint8_t *)b_xd_o.contents + off), xd_ref, 128u) < 3e-5, "enc xd parity");

    id<MTLBuffer> sums[6] = {b_ch_s, b_ac_s, b_hm_s, b_cp_s, b_em_s, b_xd_s};
    for (int k = 0; k < 6; k++) {
        const float *sf = (const float *)((uint8_t *)sums[k].contents + off);
        CHECK(sf[3] == 0.0f && isfinite(sf[0]) && isfinite(sf[1]),
              "enc summary %d: [%.3f, %.3f, %.3f, %.1f]", k, sf[0], sf[1], sf[2], sf[3]);
    }

    // Verify _encode summary status codes for NONFINITE (1.0f) and RANGE (2.0f)
    {
        float bad_l[256], bad_m[256];
        for (int i = 0; i < 256; i++) { bad_l[i] = 20.0f; bad_m[i] = 10.0f; }
        bad_m[0] = -1.0f;
        bm_mat_homog_desc hd = bm_mat_homog_desc_default(1u, 16u, 16u, 2u, BM_MAT_HOMOG_BASIC);
        id<MTLBuffer> bl = make_shared_buf(dev, bad_l, sizeof bad_l);
        id<MTLBuffer> bm = make_shared_buf(dev, bad_m, sizeof bad_m);
        id<MTLBuffer> be = make_shared_buf(dev, NULL, 3u * sizeof bad_l);
        id<MTLBuffer> bms = make_shared_buf(dev, NULL, 24u);
        id<MTLBuffer> bs1 = make_shared_buf(dev, NULL, 16u);
        id<MTLBuffer> bs2 = make_shared_buf(dev, NULL, 16u);
        bad_l[255] = NAN;
        id<MTLBuffer> bl_nan = make_shared_buf(dev, bad_l, sizeof bad_l);
        id<MTLCommandBuffer> ecb = [q commandBuffer];
        CHECK(bm_gpu_mat_fft_homog_f32_encode(gpu_ctx, (__bridge void *)ecb, &hd,
                  (__bridge void *)bl, 0u, (__bridge void *)bm, 0u,
                  (__bridge void *)be, 0u, NULL, 0u, (__bridge void *)bms, 0u,
                  (__bridge void *)bs1, 0u) == BM_OK, "enc range");
        CHECK(bm_gpu_mat_fft_homog_f32_encode(gpu_ctx, (__bridge void *)ecb, &hd,
                  (__bridge void *)bl_nan, 0u, (__bridge void *)bm, 0u,
                  (__bridge void *)be, 0u, NULL, 0u, (__bridge void *)bms, 0u,
                  (__bridge void *)bs2, 0u) == BM_OK, "enc nonfin");
        [ecb commit];
        [ecb waitUntilCompleted];
        CHECK(((const float *)bs1.contents)[3] == 2.0f, "enc summary RANGE=%.1f", ((const float *)bs1.contents)[3]);
        CHECK(((const float *)bs2.contents)[3] == 1.0f, "enc summary NONFINITE=%.1f", ((const float *)bs2.contents)[3]);
    }

    // (b) 10 concurrent in-flight CBs exercising per-slot MTLSharedEvent recycling
    id<MTLCommandBuffer> cbs[10];
    id<MTLBuffer> outs_ch[10], outs_em[10], outs_xd[10];
    for (int i = 0; i < 10; i++) {
        outs_ch[i] = make_shared_buf(dev, NULL, ch_n * 4u);
        outs_em[i] = make_shared_buf(dev, NULL, eam_N * 3u * 4u);
        outs_xd[i] = make_shared_buf(dev, NULL, 128u * 4u);
        cbs[i] = [q commandBuffer];
        CHECK(bm_gpu_mat_cahn_hilliard_f32_encode(gpu_ctx, (__bridge void *)cbs[i], &ch_d,
                  (__bridge void *)b_ch_i, off, (__bridge void *)outs_ch[i], 0u,
                  NULL, 0u) == BM_OK, "inflight ch %d", i);
        CHECK(bm_gpu_mat_eam_f32_encode(gpu_ctx, (__bridge void *)cbs[i], &em_d,
                  (__bridge void *)b_em_p, off, (__bridge void *)b_em_ph, off,
                  (__bridge void *)b_em_rh, off, (__bridge void *)b_em_eb, off,
                  (__bridge void *)outs_em[i], 0u, (__bridge void *)b_em_eo, off,
                  NULL, 0u, NULL, 0u) == BM_OK, "inflight em %d", i);
        CHECK(bm_gpu_mat_debye_xrd_f32_encode(gpu_ctx, (__bridge void *)cbs[i], &xd_d,
                  (__bridge void *)b_xd_p, off, (__bridge void *)b_xd_sp, off,
                  (__bridge void *)b_xd_ff, off, (__bridge void *)b_xd_q, off,
                  (__bridge void *)outs_xd[i], 0u, NULL, 0u) == BM_OK, "inflight xd %d", i);
        [cbs[i] commit];
    }
    for (int i = 0; i < 10; i++) {
        [cbs[i] waitUntilCompleted];
        CHECK(cbs[i].status == MTLCommandBufferStatusCompleted, "inflight cb %d", i);
        CHECK(rel_l2((const float *)outs_ch[i].contents, ch_ref, ch_n) < 2e-5, "inflight ch par %d", i);
        CHECK(rel_l2((const float *)outs_em[i].contents, em_fref, eam_N * 3u) < 2e-5, "inflight em par %d", i);
        CHECK(rel_l2((const float *)outs_xd[i].contents, xd_ref, 128u) < 3e-5, "inflight xd par %d", i);
    }

    free(ch_in); free(ch_ref); free(ac_in); free(ac_ref);
    free(hm_l); free(hm_m); free(hm_eref); free(hm_sref);
    free(cp_ri); free(cp_gi); free(cp_vg); free(cp_ro); free(cp_go); free(cp_so); free(cp_dp);
    free(em_pos); free(em_phi); free(em_rho); free(em_emb); free(em_fref); free(em_eref);
    free(xd_pos); free(xd_sp); free(xd_ff); free(xd_q); free(xd_ref);
}

static void test_hw_hetero_splits_and_66_recal(id<MTLDevice> dev,
                                               bm_gpu_mat *het_ctx)
{
    uint64_t seed = 17440ull;
    const float splits[4] = {0.01f, 0.50f, 0.99f, 0.0f};

    // 1. Cahn-Hilliard batch=8 across splits + 66-call steady info == NULL
    {
        bm_mat_ch_desc d = bm_mat_ch_desc_default(8u, 1u, 32u, 32u, 2u, BM_MAT_CH_ASYM_01);
        const size_t n = 8u * 32u * 32u;
        float *ci = (float *)malloc(n * sizeof(float));
        float *ref = (float *)malloc(n * sizeof(float));
        for (size_t i = 0u; i < n; i++) ci[i] = 0.5f + 0.08f * (float)(2.0 * rng_u01(&seed) - 1.0);
        CHECK(bm_cpu_mat_cahn_hilliard_f32(&d, ci, ref, NULL, NULL) == BM_OK, "het ch ref");
        id<MTLBuffer> bi = make_shared_buf(dev, ci, n * sizeof(float));
        id<MTLBuffer> bo = make_shared_buf(dev, NULL, n * sizeof(float));
        for (int s = 0; s < 4; s++) {
            CHECK(bm_gpu_mat_set_split(het_ctx, splits[s]) == BM_OK, "set split ch");
            bm_mat_info inf;
            CHECK(bm_gpu_mat_cahn_hilliard_f32(het_ctx, &d, (__bridge void *)bi,
                                               (__bridge void *)bo, NULL, &inf) == BM_OK,
                  "het ch split=%.2f", splits[s]);
            CHECK(rel_l2((const float *)bo.contents, ref, n) < 2e-5, "het ch parity s=%d", s);
            CHECK(inf.gpu_items + inf.cpu_items == 8u, "het ch items");
        }
        for (int it = 0; it < 66; it++) {
            CHECK(bm_gpu_mat_cahn_hilliard_f32(het_ctx, &d, (__bridge void *)bi,
                                               (__bridge void *)bo, NULL, NULL) == BM_OK,
                  "het ch recal %d", it);
        }
        CHECK(rel_l2((const float *)bo.contents, ref, n) < 2e-5, "het ch 66 recal parity");
        free(ci); free(ref);
    }

    // 2. Crystal Plasticity B=512 across splits + tiny B=7 fallback + 66-call recal
    {
        const uint32_t B = 512u;
        bm_mat_cp_desc d = bm_mat_cp_desc_default(B, 4u, BM_MAT_CP_FCC);
        float *ri = (float *)malloc(B * 9u * sizeof(float));
        float *gi = (float *)malloc(B * 12u * sizeof(float));
        float *vg = (float *)malloc(B * 9u * sizeof(float));
        float *ro = (float *)malloc(B * 9u * sizeof(float));
        float *go = (float *)malloc(B * 12u * sizeof(float));
        float *so = (float *)malloc(B * 6u * sizeof(float));
        memset(vg, 0, B * 9u * sizeof(float));
        for (uint32_t b = 0u; b < B; b++) {
            make_rot_zyx(0.03 * b, 0.2, 0.3, ri + b * 9u);
            for (int a = 0; a < 12; a++) gi[b * 12u + a] = 50.0f;
            vg[b * 9u] = 0.03f; vg[b * 9u + 4] = -0.015f; vg[b * 9u + 8] = -0.015f;
        }
        CHECK(bm_cpu_mat_crystal_plast_f32(&d, ri, gi, NULL, vg, ro, go, so, NULL, NULL, NULL) == BM_OK, "het cp ref");
        id<MTLBuffer> bri = make_shared_buf(dev, ri, B * 9u * 4u);
        id<MTLBuffer> bgi = make_shared_buf(dev, gi, B * 12u * 4u);
        id<MTLBuffer> bvg = make_shared_buf(dev, vg, B * 9u * 4u);
        id<MTLBuffer> bro = make_shared_buf(dev, NULL, B * 9u * 4u);
        id<MTLBuffer> bgo = make_shared_buf(dev, NULL, B * 12u * 4u);
        id<MTLBuffer> bso = make_shared_buf(dev, NULL, B * 6u * 4u);
        for (int s = 0; s < 4; s++) {
            CHECK(bm_gpu_mat_set_split(het_ctx, splits[s]) == BM_OK, "set split cp");
            bm_mat_info inf;
            CHECK(bm_gpu_mat_crystal_plast_f32(het_ctx, &d, (__bridge void *)bri,
                      (__bridge void *)bgi, NULL, (__bridge void *)bvg,
                      (__bridge void *)bro, (__bridge void *)bgo,
                      (__bridge void *)bso, NULL, NULL, &inf) == BM_OK,
                  "het cp s=%d", s);
            CHECK(rel_l2((const float *)bso.contents, so, B * 6u) < 2e-5, "het cp par s=%d", s);
            CHECK(inf.gpu_items + inf.cpu_items == B, "het cp items");
        }
        for (int it = 0; it < 66; it++) {
            CHECK(bm_gpu_mat_crystal_plast_f32(het_ctx, &d, (__bridge void *)bri,
                      (__bridge void *)bgi, NULL, (__bridge void *)bvg,
                      (__bridge void *)bro, (__bridge void *)bgo,
                      (__bridge void *)bso, NULL, NULL, NULL) == BM_OK,
                  "het cp recal %d", it);
        }
        CHECK(rel_l2((const float *)bso.contents, so, B * 6u) < 2e-5, "het cp 66 recal par");
        // Tiny B=7 unaligned fallback
        bm_mat_cp_desc d7 = d; d7.n_grains = 7u;
        CHECK(bm_gpu_mat_crystal_plast_f32(het_ctx, &d7, (__bridge void *)bri,
                  (__bridge void *)bgi, NULL, (__bridge void *)bvg,
                  (__bridge void *)bro, (__bridge void *)bgo,
                  (__bridge void *)bso, NULL, NULL, NULL) == BM_OK, "het cp B=7");
        CHECK(rel_l2((const float *)bso.contents, so, 7u * 6u) < 2e-5, "het cp B=7 par");
        free(ri); free(gi); free(vg); free(ro); free(go); free(so);
    }

    // 3. EAM N=256 across splits + 66-call recal
    {
        const uint32_t nc = 4u, N = 256u;
        bm_mat_eam_desc d = bm_mat_eam_desc_default(N, 128u, 128u, (float)(nc * 3.615), 4.6f, 20.0f);
        float *pos = (float *)malloc(N * 3u * sizeof(float));
        float *phi = (float *)malloc(128u * sizeof(float));
        float *rho = (float *)malloc(128u * sizeof(float));
        float *emb = (float *)malloc(128u * sizeof(float));
        float *fref = (float *)malloc(N * 3u * sizeof(float));
        float *eref = (float *)malloc(N * sizeof(float));
        float vref[6];
        build_cu_eam_tables(128u, 128u, d.r_cut, d.rho_max, phi, rho, emb);
        build_fcc_lattice(nc, 3.615, pos, &seed, 0.12);
        CHECK(bm_cpu_mat_eam_f32(&d, pos, phi, rho, emb, fref, eref, vref, NULL, NULL) == BM_OK, "het eam ref");
        id<MTLBuffer> bp = make_shared_buf(dev, pos, N * 3u * 4u);
        id<MTLBuffer> bph = make_shared_buf(dev, phi, 128u * 4u);
        id<MTLBuffer> brh = make_shared_buf(dev, rho, 128u * 4u);
        id<MTLBuffer> bem = make_shared_buf(dev, emb, 128u * 4u);
        id<MTLBuffer> bfo = make_shared_buf(dev, NULL, N * 3u * 4u);
        id<MTLBuffer> beo = make_shared_buf(dev, NULL, N * 4u);
        id<MTLBuffer> bvo = make_shared_buf(dev, NULL, 24u);
        for (int s = 0; s < 4; s++) {
            CHECK(bm_gpu_mat_set_split(het_ctx, splits[s]) == BM_OK, "set split eam");
            bm_mat_info inf;
            CHECK(bm_gpu_mat_eam_f32(het_ctx, &d, (__bridge void *)bp,
                      (__bridge void *)bph, (__bridge void *)brh,
                      (__bridge void *)bem, (__bridge void *)bfo,
                      (__bridge void *)beo, (__bridge void *)bvo, NULL, &inf) == BM_OK,
                  "het eam s=%d", s);
            CHECK(rel_l2((const float *)bfo.contents, fref, N * 3u) < 2e-5, "het eam F par s=%d", s);
            CHECK(rel_l2((const float *)bvo.contents, vref, 6u) < 5e-5, "het eam V par s=%d", s);
            CHECK(inf.gpu_items + inf.cpu_items == N, "het eam items");
        }
        for (int it = 0; it < 66; it++) {
            CHECK(bm_gpu_mat_eam_f32(het_ctx, &d, (__bridge void *)bp,
                      (__bridge void *)bph, (__bridge void *)brh,
                      (__bridge void *)bem, (__bridge void *)bfo,
                      (__bridge void *)beo, (__bridge void *)bvo, NULL, NULL) == BM_OK,
                  "het eam recal %d", it);
        }
        CHECK(rel_l2((const float *)bfo.contents, fref, N * 3u) < 2e-5, "het eam 66 recal par");
        free(pos); free(phi); free(rho); free(emb); free(fref); free(eref);
    }

    // 4. Debye XRD DIRECT & HIST across splits + 66-call recal
    for (int meth = 0; meth < 2; meth++) {
        const uint32_t N = 256u, S = 2u, Q = 128u;
        bm_mat_xrd_desc d = bm_mat_xrd_desc_default(
            N, S, Q, meth == 0 ? BM_MAT_XRD_DIRECT : BM_MAT_XRD_HIST);
        if (meth == 1) { d.n_bins = 512u; d.r_max = 25.0f; }
        float *pos = (float *)malloc(N * 3u * sizeof(float));
        uint32_t *sp = (uint32_t *)malloc(N * sizeof(uint32_t));
        float *ff = (float *)malloc(S * Q * sizeof(float));
        float *qv = (float *)malloc(Q * sizeof(float));
        float *ref = (float *)malloc(Q * sizeof(float));
        for (uint32_t i = 0u; i < N; i++) {
            pos[i*3] = (float)(10.0 * rng_u01(&seed));
            pos[i*3+1] = (float)(10.0 * rng_u01(&seed));
            pos[i*3+2] = (float)(10.0 * rng_u01(&seed));
            sp[i] = i & 1u;
        }
        for (uint32_t k = 0u; k < Q; k++) {
            qv[k] = 0.08f * (float)k;
            ff[k] = 10.0f; ff[Q + k] = 14.0f;
        }
        CHECK(bm_cpu_mat_debye_xrd_f32(&d, pos, sp, ff, qv, ref, NULL, NULL) == BM_OK, "het xrd ref");
        id<MTLBuffer> bp = make_shared_buf(dev, pos, N * 3u * 4u);
        id<MTLBuffer> bsp = make_shared_buf(dev, sp, N * 4u);
        id<MTLBuffer> bff = make_shared_buf(dev, ff, S * Q * 4u);
        id<MTLBuffer> bq = make_shared_buf(dev, qv, Q * 4u);
        id<MTLBuffer> bo = make_shared_buf(dev, NULL, Q * 4u);
        for (int s = 0; s < 4; s++) {
            CHECK(bm_gpu_mat_set_split(het_ctx, splits[s]) == BM_OK, "set split xrd");
            bm_mat_info inf;
            CHECK(bm_gpu_mat_debye_xrd_f32(het_ctx, &d, (__bridge void *)bp,
                      (__bridge void *)bsp, (__bridge void *)bff,
                      (__bridge void *)bq, (__bridge void *)bo, NULL, &inf) == BM_OK,
                  "het xrd meth=%d s=%d", meth, s);
            CHECK(rel_l2((const float *)bo.contents, ref, Q) < 3e-5,
                  "het xrd par meth=%d s=%d err=%.3e", meth, s,
                  rel_l2((const float *)bo.contents, ref, Q));
        }
        for (int it = 0; it < 66; it++) {
            CHECK(bm_gpu_mat_debye_xrd_f32(het_ctx, &d, (__bridge void *)bp,
                      (__bridge void *)bsp, (__bridge void *)bff,
                      (__bridge void *)bq, (__bridge void *)bo, NULL, NULL) == BM_OK,
                  "het xrd recal meth=%d it=%d", meth, it);
        }
        CHECK(rel_l2((const float *)bo.contents, ref, Q) < 3e-5, "het xrd 66 recal par");
        free(pos); free(sp); free(ff); free(qv); free(ref);
    }
}

typedef struct gpu_tsan_arg {
    id<MTLDevice> dev;
    id<MTLCommandQueue> q;
    bm_gpu_mat *gpu_ctx;
    bm_gpu_mat *het_ctx;
    int tid;
} gpu_tsan_arg;

static void *gpu_tsan_worker(void *raw)
{
    @autoreleasepool {
        gpu_tsan_arg *a = (gpu_tsan_arg *)raw;
        uint64_t seed = 17499ull + (uint64_t)a->tid * 97ull;

        bm_mat_ch_desc ch = bm_mat_ch_desc_default(2u, 1u, 32u, 32u, 2u, BM_MAT_CH_ASYM_01);
        float ci[2048];
        for (int i = 0; i < 2048; i++) ci[i] = 0.5f + 0.05f * (float)rng_u01(&seed);
        id<MTLBuffer> bci = make_shared_buf(a->dev, ci, sizeof ci);
        id<MTLBuffer> bco = make_shared_buf(a->dev, NULL, sizeof ci);

        bm_mat_cp_desc cp = bm_mat_cp_desc_default(128u, 4u, BM_MAT_CP_FCC);
        float ri[128*9], gi[128*12], vg[128*9];
        memset(vg, 0, sizeof vg);
        for (int b = 0; b < 128; b++) {
            make_rot_zyx(0.05 * b, 0.2, 0.3, ri + b * 9);
            for (int s = 0; s < 12; s++) gi[b * 12 + s] = 50.0f;
            vg[b * 9] = 0.02f; vg[b * 9 + 4] = -0.01f; vg[b * 9 + 8] = -0.01f;
        }
        id<MTLBuffer> bri = make_shared_buf(a->dev, ri, sizeof ri);
        id<MTLBuffer> bgi = make_shared_buf(a->dev, gi, sizeof gi);
        id<MTLBuffer> bvg = make_shared_buf(a->dev, vg, sizeof vg);
        id<MTLBuffer> bro = make_shared_buf(a->dev, NULL, sizeof ri);
        id<MTLBuffer> bgo = make_shared_buf(a->dev, NULL, sizeof gi);
        id<MTLBuffer> bso = make_shared_buf(a->dev, NULL, 128u * 6u * 4u);

        bm_mat_xrd_desc xd = bm_mat_xrd_desc_default(128u, 1u, 64u, BM_MAT_XRD_HIST);
        xd.n_bins = 256u; xd.r_max = 20.0f;
        float xp[128*3], xff[64], xq[64];
        for (int i = 0; i < 384; i++) xp[i] = (float)(10.0 * rng_u01(&seed));
        for (int i = 0; i < 64; i++) { xff[i] = 1.0f; xq[i] = 0.1f * i; }
        id<MTLBuffer> bxp = make_shared_buf(a->dev, xp, sizeof xp);
        id<MTLBuffer> bxff = make_shared_buf(a->dev, xff, sizeof xff);
        id<MTLBuffer> bxq = make_shared_buf(a->dev, xq, sizeof xq);
        id<MTLBuffer> bxo = make_shared_buf(a->dev, NULL, sizeof xq);

        for (int it = 0; it < 4; it++) {
            CHECK(bm_gpu_mat_set_split(a->het_ctx, (it & 1) ? 0.5f : 0.0f) == BM_OK, "tsan split");
            CHECK(bm_gpu_mat_cahn_hilliard_f32(a->het_ctx, &ch, (__bridge void *)bci,
                                               (__bridge void *)bco, NULL, NULL) == BM_OK,
                  "tsan gpu ch");
            CHECK(bm_gpu_mat_crystal_plast_f32(a->het_ctx, &cp, (__bridge void *)bri,
                      (__bridge void *)bgi, NULL, (__bridge void *)bvg,
                      (__bridge void *)bro, (__bridge void *)bgo,
                      (__bridge void *)bso, NULL, NULL, NULL) == BM_OK,
                  "tsan gpu cp");
            CHECK(bm_gpu_mat_debye_xrd_f32(a->het_ctx, &xd, (__bridge void *)bxp,
                      NULL, (__bridge void *)bxff, (__bridge void *)bxq,
                      (__bridge void *)bxo, NULL, NULL) == BM_OK,
                  "tsan gpu xrd");
            id<MTLCommandBuffer> cb = [a->q commandBuffer];
            CHECK(bm_gpu_mat_cahn_hilliard_f32_encode(a->gpu_ctx, (__bridge void *)cb,
                      &ch, (__bridge void *)bci, 0u, (__bridge void *)bco, 0u,
                      NULL, 0u) == BM_OK, "tsan enc");
            [cb commit];
            [cb waitUntilCompleted];
        }
    }
    return NULL;
}

static void test_hw_gpu_tsan(id<MTLDevice> dev, id<MTLCommandQueue> q,
                             bm_gpu_mat *gpu_ctx, bm_gpu_mat *het_ctx)
{
    pthread_t th[4];
    gpu_tsan_arg args[4];
    for (int i = 0; i < 4; i++) {
        args[i].dev = dev;
        args[i].q = q;
        args[i].gpu_ctx = gpu_ctx;
        args[i].het_ctx = het_ctx;
        args[i].tid = i;
        pthread_create(&th[i], NULL, gpu_tsan_worker, &args[i]);
    }
    for (int i = 0; i < 4; i++) pthread_join(th[i], NULL);
}

static void test_cpu_audit_hardening(void)
{
    // 1. FFT Homogenization extreme-scale moduli (alpha0 must not underflow to 0)
    {
        bm_mat_homog_desc hd =
            bm_mat_homog_desc_default(1u, 16u, 16u, 4u, BM_MAT_HOMOG_CG);
        hd.macro_strain[0] = 1e-20f;
        hd.macro_strain[1] = 0.0f;
        hd.macro_strain[2] = 0.0f;
        float lam[256], mu[256], eps[768], sig[768], ms[6];
        for (int i = 0; i < 256; i++) {
            lam[i] = (i & 15) < 8 ? 2.0e20f : 1.0e20f;
            mu[i] = (i & 15) < 8 ? 1.0e20f : 5.0e19f;
        }
        CHECK(bm_cpu_mat_fft_homog_f32(&hd, lam, mu, eps, sig, ms, NULL, NULL) ==
                  BM_OK,
              "audit cpu homog extreme scale");
        // Harmonic mean of (lam + 2*mu): 4e20 and 2e20 -> 2 / (1/4e20 + 1/2e20) = 8/3e20
        const double want_s0 = (8.0 / 3.0) * 1.0;
        CHECK(isfinite(ms[0]) && fabs((double)ms[0] - want_s0) / want_s0 < 2e-2,
              "audit cpu homog alpha0 extreme got=%.6f want=%.6f", ms[0],
              want_s0);
    }

    // 2. Crystal plasticity g_a / g_sat overflow must report NONFINITE
    {
        bm_mat_cp_desc cd = bm_mat_cp_desc_default(4u, 2u, BM_MAT_CP_FCC);
        cd.g_sat = 1e-10f;
        cd.voce_a = 1.5f;
        float ri[36], gi[48], vg[36], ro[36], go[48], so[24];
        memset(vg, 0, sizeof vg);
        for (int b = 0; b < 4; b++) {
            make_rot_zyx(0.1 * b, 0.2, 0.3, ri + b * 9);
            for (int a = 0; a < 12; a++) gi[b * 12 + a] = 1e35f;
            vg[b * 9 + 0] = 0.05f;
            vg[b * 9 + 4] = -0.025f;
            vg[b * 9 + 8] = -0.025f;
        }
        CHECK(bm_cpu_mat_crystal_plast_f32(&cd, ri, gi, NULL, vg, ro, go, so,
                                           NULL, NULL, NULL) ==
                  BM_ERR_NONFINITE,
              "audit cpu cp g/g_sat overflow");
    }

    // 3. EAM extreme coordinates (+/-3e38) & huge box/rcut ratio (no UBSan overflow)
    {
        bm_mat_eam_desc ed =
            bm_mat_eam_desc_default(8u, 32u, 32u, 10.0f, 3.0f, 10.0f);
        float phi[32], rho[32], emb[32], pos[24], fo[24], eo[8];
        build_cu_eam_tables(32u, 32u, ed.r_cut, ed.rho_max, phi, rho, emb);
        for (int i = 0; i < 8; i++) {
            pos[i * 3 + 0] = (i & 1) ? 3.0e38f : -3.0e38f;
            pos[i * 3 + 1] = 1.25f * (float)i;
            pos[i * 3 + 2] = 0.5f * (float)i;
        }
        CHECK(bm_cpu_mat_eam_f32(&ed, pos, phi, rho, emb, fo, eo, NULL, NULL,
                                 NULL) == BM_OK,
              "audit cpu eam extreme wrap");
        bm_mat_eam_desc ed_big =
            bm_mat_eam_desc_default(8u, 32u, 32u, 1.0e25f, 1.0f, 10.0f);
        for (int i = 0; i < 24; i++) pos[i] = 0.5f * (float)i;
        CHECK(bm_cpu_mat_eam_f32(&ed_big, pos, phi, rho, emb, fo, eo, NULL,
                                 NULL, NULL) == BM_OK,
              "audit cpu eam huge box ratio");
    }

    // 4. Debye XRD extreme q*r (> 1e6), q==0 with r~1e20, and r_max=1e25
    {
        const uint32_t N = 16u, Q = 8u;
        float pos[16 * 3], ff[8], qv[8], out_dir[8], out_hist[8];
        for (uint32_t i = 0u; i < N; i++) {
            pos[i * 3 + 0] = (float)i * 1.0e20f;
            pos[i * 3 + 1] = 0.0f;
            pos[i * 3 + 2] = 0.0f;
        }
        for (uint32_t k = 0u; k < Q; k++) {
            ff[k] = 2.0f;
            qv[k] = (k == 0u) ? 0.0f : (1.0e3f * (float)k);
        }
        bm_mat_xrd_desc dd =
            bm_mat_xrd_desc_default(N, 1u, Q, BM_MAT_XRD_DIRECT);
        CHECK(bm_cpu_mat_debye_xrd_f32(&dd, pos, NULL, ff, qv, out_dir, NULL,
                                       NULL) == BM_OK,
              "audit cpu xrd direct extreme");
        const double i0_want = (double)N * 2.0 * (double)N * 2.0;
        CHECK(fabs((double)out_dir[0] - i0_want) / i0_want < 1e-5,
              "audit cpu xrd direct q=0 extreme got=%.4f want=%.4f", out_dir[0],
              i0_want);
        for (uint32_t k = 1u; k < Q; k++) {
            CHECK(isfinite(out_dir[k]), "audit cpu xrd direct k=%u finite", k);
        }

        // Large q*r > 1e6 with finite moderate coordinates vs scalar sinf(qr)/(qr)
        for (uint32_t i = 0u; i < N; i++) {
            pos[i * 3 + 0] = 2.5f * (float)i;
            pos[i * 3 + 1] = 0.7f * (float)(i & 3u);
            pos[i * 3 + 2] = 0.3f * (float)(i >> 2u);
        }
        for (uint32_t k = 0u; k < Q; k++) qv[k] = (k == 0u) ? 0.0f : (2.0e5f * (float)k);
        CHECK(bm_cpu_mat_debye_xrd_f32(&dd, pos, NULL, ff, qv, out_dir, NULL,
                                       NULL) == BM_OK,
              "audit cpu xrd high qr direct");
        for (uint32_t k = 0u; k < Q; k++) {
            double ref = (double)N * 4.0;
            for (uint32_t i = 0u; i < N; i++) {
                for (uint32_t j = i + 1u; j < N; j++) {
                    double dx = (double)pos[i * 3] - pos[j * 3];
                    double dy = (double)pos[i * 3 + 1] - pos[j * 3 + 1];
                    double dz = (double)pos[i * 3 + 2] - pos[j * 3 + 2];
                    float qr = qv[k] * sqrtf((float)(dx * dx + dy * dy + dz * dz));
                    double sc = (qv[k] == 0.0f) ? 1.0 : (double)(sinf(qr) / qr);
                    ref += 8.0 * sc;
                }
            }
            CHECK(fabs((double)out_dir[k] - ref) / (fabs(ref) + 1.0) < 1e-4,
                  "audit cpu xrd high qr k=%u got=%.5f want=%.5f", k,
                  out_dir[k], ref);
        }

        // Histogram mode with r_max = 1e25 (rmax2 overflows float)
        bm_mat_xrd_desc dh =
            bm_mat_xrd_desc_default(N, 1u, Q, BM_MAT_XRD_HIST);
        dh.n_bins = 256u;
        dh.r_max = 1.0e25f;
        for (uint32_t i = 0u; i < N; i++) {
            pos[i * 3 + 0] = (float)i * 1.0e22f;
            pos[i * 3 + 1] = 0.0f;
            pos[i * 3 + 2] = 0.0f;
        }
        for (uint32_t k = 0u; k < Q; k++) qv[k] = (k == 0u) ? 0.0f : (1.0e-22f * (float)k);
        CHECK(bm_cpu_mat_debye_xrd_f32(&dh, pos, NULL, ff, qv, out_hist, NULL,
                                       NULL) == BM_OK,
              "audit cpu xrd hist rmax overflow");
        CHECK(fabs((double)out_hist[0] - i0_want) / i0_want < 1e-4,
              "audit cpu xrd hist q=0 extreme got=%.4f want=%.4f", out_hist[0],
              i0_want);
    }
}

static void test_hw_audit_hardening(id<MTLDevice> dev, id<MTLCommandQueue> q,
                                    bm_gpu_mat *gpu_ctx)
{
    (void)q;
    // 1. GPU Homogenization extreme-scale alpha0 + RANGE preservation under CG blowup
    {
        bm_mat_homog_desc hd =
            bm_mat_homog_desc_default(1u, 16u, 16u, 12u, BM_MAT_HOMOG_CG);
        hd.macro_strain[0] = 1e-20f;
        float lam[256], mu[256], eref[768], mref[6];
        for (int i = 0; i < 256; i++) {
            lam[i] = (i & 15) < 8 ? 2.0e20f : 1.0e20f;
            mu[i] = (i & 15) < 8 ? 1.0e20f : 5.0e19f;
        }
        CHECK(bm_cpu_mat_fft_homog_f32(&hd, lam, mu, eref, NULL, mref, NULL,
                                       NULL) == BM_OK,
              "audit hw homog ref");
        id<MTLBuffer> bl = make_shared_buf(dev, lam, sizeof lam);
        id<MTLBuffer> bm = make_shared_buf(dev, mu, sizeof mu);
        id<MTLBuffer> be = make_shared_buf(dev, NULL, sizeof eref);
        id<MTLBuffer> bms = make_shared_buf(dev, NULL, sizeof mref);
        CHECK(bm_gpu_mat_fft_homog_f32(gpu_ctx, &hd, (__bridge void *)bl,
                                       (__bridge void *)bm, (__bridge void *)be,
                                       NULL, (__bridge void *)bms, NULL,
                                       NULL) == BM_OK,
              "audit hw homog extreme");
        CHECK(rel_l2((const float *)bms.contents, mref, 6u) < 1e-3,
              "audit hw homog extreme parity");

        // Negative modulus with high CG iters must stay BM_ERR_RANGE (not NONFINITE)
        mu[0] = -1000.0f;
        for (int i = 1; i < 256; i++) { lam[i] = 20.0f; mu[i] = 10.0f; }
        lam[0] = 20.0f;
        hd.macro_strain[0] = 0.01f;
        id<MTLBuffer> bl2 = make_shared_buf(dev, lam, sizeof lam);
        id<MTLBuffer> bm2 = make_shared_buf(dev, mu, sizeof mu);
        CHECK(bm_gpu_mat_fft_homog_f32(gpu_ctx, &hd, (__bridge void *)bl2,
                                       (__bridge void *)bm2,
                                       (__bridge void *)be, NULL,
                                       (__bridge void *)bms, NULL, NULL) ==
                  BM_ERR_RANGE,
              "audit hw homog RANGE preserved under CG");
    }

    // 2. GPU Crystal Plasticity g/g_sat overflow -> BM_ERR_NONFINITE
    {
        bm_mat_cp_desc cd = bm_mat_cp_desc_default(4u, 2u, BM_MAT_CP_FCC);
        cd.g_sat = 1e-10f;
        cd.voce_a = 1.5f;
        float ri[36], gi[48], vg[36];
        memset(vg, 0, sizeof vg);
        for (int b = 0; b < 4; b++) {
            make_rot_zyx(0.1 * b, 0.2, 0.3, ri + b * 9);
            for (int a = 0; a < 12; a++) gi[b * 12 + a] = 1e35f;
            vg[b * 9 + 0] = 0.05f;
            vg[b * 9 + 4] = -0.025f;
            vg[b * 9 + 8] = -0.025f;
        }
        id<MTLBuffer> bri = make_shared_buf(dev, ri, sizeof ri);
        id<MTLBuffer> bgi = make_shared_buf(dev, gi, sizeof gi);
        id<MTLBuffer> bvg = make_shared_buf(dev, vg, sizeof vg);
        id<MTLBuffer> bro = make_shared_buf(dev, NULL, sizeof ri);
        id<MTLBuffer> bgo = make_shared_buf(dev, NULL, sizeof gi);
        id<MTLBuffer> bso = make_shared_buf(dev, NULL, 24u * sizeof(float));
        CHECK(bm_gpu_mat_crystal_plast_f32(
                  gpu_ctx, &cd, (__bridge void *)bri, (__bridge void *)bgi,
                  NULL, (__bridge void *)bvg, (__bridge void *)bro,
                  (__bridge void *)bgo, (__bridge void *)bso, NULL, NULL,
                  NULL) == BM_ERR_NONFINITE,
              "audit hw cp g/g_sat overflow");
    }

    // 3. GPU EAM extreme wrap (+/-3e38 with L=1e-2 overflow + large multi-box parity)
    {
        bm_mat_eam_desc ed =
            bm_mat_eam_desc_default(8u, 32u, 32u, 10.0f, 3.0f, 10.0f);
        float phi[32], rho[32], emb[32], pos[24], fref[24], eref[8];
        build_cu_eam_tables(32u, 32u, ed.r_cut, ed.rho_max, phi, rho, emb);
        for (int i = 0; i < 8; i++) {
            pos[i * 3 + 0] = (i & 1) ? (50003.7f + 0.4f * (float)i)
                                     : (-50002.3f - 0.3f * (float)i);
            pos[i * 3 + 1] = 1.25f * (float)i;
            pos[i * 3 + 2] = 0.5f * (float)i;
        }
        CHECK(bm_cpu_mat_eam_f32(&ed, pos, phi, rho, emb, fref, eref, NULL,
                                 NULL, NULL) == BM_OK,
              "audit hw eam ref");
        id<MTLBuffer> bp = make_shared_buf(dev, pos, sizeof pos);
        id<MTLBuffer> bph = make_shared_buf(dev, phi, sizeof phi);
        id<MTLBuffer> brh = make_shared_buf(dev, rho, sizeof rho);
        id<MTLBuffer> bem = make_shared_buf(dev, emb, sizeof emb);
        id<MTLBuffer> bfo = make_shared_buf(dev, NULL, sizeof pos);
        id<MTLBuffer> beo = make_shared_buf(dev, NULL, sizeof eref);
        CHECK(bm_gpu_mat_eam_f32(gpu_ctx, &ed, (__bridge void *)bp,
                                 (__bridge void *)bph, (__bridge void *)brh,
                                 (__bridge void *)bem, (__bridge void *)bfo,
                                 (__bridge void *)beo, NULL, NULL, NULL) ==
                  BM_OK,
              "audit hw eam multi-box wrap");
        CHECK(rel_l2((const float *)bfo.contents, fref, 24u) < 1e-5,
              "audit hw eam multi-box wrap parity");

        // Overflowing x / L = +/-Inf (x = +/-3e38, L = 1e-2) must succeed with finite outputs
        bm_mat_eam_desc ed_inf =
            bm_mat_eam_desc_default(8u, 32u, 32u, 1.0e-2f, 3.0e-3f, 10.0f);
        for (int i = 0; i < 8; i++) {
            pos[i * 3 + 0] = (i & 1) ? 3.0e38f : -3.0e38f;
            pos[i * 3 + 1] = 1.0e-3f * (float)i;
            pos[i * 3 + 2] = 5.0e-4f * (float)i;
        }
        CHECK(bm_cpu_mat_eam_f32(&ed_inf, pos, phi, rho, emb, fref, eref, NULL,
                                 NULL, NULL) == BM_OK,
              "audit cpu eam x/L inf wrap");
        id<MTLBuffer> bp_inf = make_shared_buf(dev, pos, sizeof pos);
        CHECK(bm_gpu_mat_eam_f32(gpu_ctx, &ed_inf, (__bridge void *)bp_inf,
                                 (__bridge void *)bph, (__bridge void *)brh,
                                 (__bridge void *)bem, (__bridge void *)bfo,
                                 (__bridge void *)beo, NULL, NULL, NULL) ==
                  BM_OK,
              "audit hw eam x/L inf wrap");
    }

    // 4. GPU Debye XRD extreme q=0 with r~1e20, r_max=1e25, and RANGE preservation
    {
        const uint32_t N = 16u, Q = 8u;
        float pos[16 * 3], ff[8], qv[8], ref_dir[8], ref_hist[8];
        for (uint32_t i = 0u; i < N; i++) {
            pos[i * 3 + 0] = (float)i * 1.0e20f;
            pos[i * 3 + 1] = 0.0f;
            pos[i * 3 + 2] = 0.0f;
        }
        for (uint32_t k = 0u; k < Q; k++) {
            ff[k] = 2.0f;
            qv[k] = (k == 0u) ? 0.0f : (1.0e3f * (float)k);
        }
        bm_mat_xrd_desc dd =
            bm_mat_xrd_desc_default(N, 1u, Q, BM_MAT_XRD_DIRECT);
        CHECK(bm_cpu_mat_debye_xrd_f32(&dd, pos, NULL, ff, qv, ref_dir, NULL,
                                       NULL) == BM_OK,
              "audit hw xrd dir ref");
        id<MTLBuffer> bp = make_shared_buf(dev, pos, sizeof pos);
        id<MTLBuffer> bff = make_shared_buf(dev, ff, sizeof ff);
        id<MTLBuffer> bq = make_shared_buf(dev, qv, sizeof qv);
        id<MTLBuffer> bo = make_shared_buf(dev, NULL, sizeof qv);
        CHECK(bm_gpu_mat_debye_xrd_f32(gpu_ctx, &dd, (__bridge void *)bp, NULL,
                                       (__bridge void *)bff,
                                       (__bridge void *)bq, (__bridge void *)bo,
                                       NULL, NULL) == BM_OK,
              "audit hw xrd dir extreme");
        CHECK(rel_l2((const float *)bo.contents, ref_dir, Q) < 1e-4,
              "audit hw xrd dir extreme parity");

        bm_mat_xrd_desc dh =
            bm_mat_xrd_desc_default(N, 1u, Q, BM_MAT_XRD_HIST);
        dh.n_bins = 256u;
        dh.r_max = 1.0e25f;
        for (uint32_t i = 0u; i < N; i++) pos[i * 3 + 0] = (float)i * 1.0e22f;
        for (uint32_t k = 0u; k < Q; k++) qv[k] = (k == 0u) ? 0.0f : (1.0e-22f * (float)k);
        CHECK(bm_cpu_mat_debye_xrd_f32(&dh, pos, NULL, ff, qv, ref_hist, NULL,
                                       NULL) == BM_OK,
              "audit hw xrd hist ref");
        id<MTLBuffer> bp2 = make_shared_buf(dev, pos, sizeof pos);
        id<MTLBuffer> bq2 = make_shared_buf(dev, qv, sizeof qv);
        CHECK(bm_gpu_mat_debye_xrd_f32(gpu_ctx, &dh, (__bridge void *)bp2, NULL,
                                       (__bridge void *)bff,
                                       (__bridge void *)bq2,
                                       (__bridge void *)bo, NULL, NULL) ==
                  BM_OK,
              "audit hw xrd hist extreme");
        CHECK(rel_l2((const float *)bo.contents, ref_hist, Q) < 1e-4,
              "audit hw xrd hist extreme parity");

        // Negative extreme q must stay BM_ERR_RANGE (not NONFINITE)
        qv[1] = -1.0e38f;
        id<MTLBuffer> bq_rng = make_shared_buf(dev, qv, sizeof qv);
        CHECK(bm_gpu_mat_debye_xrd_f32(gpu_ctx, &dd, (__bridge void *)bp, NULL,
                                       (__bridge void *)bff,
                                       (__bridge void *)bq_rng,
                                       (__bridge void *)bo, NULL, NULL) ==
                  BM_ERR_RANGE,
              "audit hw xrd RANGE preserved");
    }
}

static int run_hw_suite(void)
{
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (dev == nil) {
            fprintf(stderr, "No Metal device available; skipping mat_hw\n");
            return 77;
        }
        id<MTLCommandQueue> q = [dev newCommandQueue];
        CHECK(q != nil, "newCommandQueue failed");
        if (q == nil) return 1;

        test_gpu_create_and_split(dev, q);

        bm_gpu_mat *ctxs[4] = {NULL, NULL, NULL, NULL};
        char msg[256] = {0};
        for (int m = 0; m < 4; m++) {
            CHECK(bm_gpu_mat_create((__bridge void *)dev, (__bridge void *)q,
                                    (bm_mat_mode)m, &ctxs[m], msg,
                                    sizeof msg) == BM_OK,
                  "create mode %d: %s", m, msg);
        }
        if (g_fails == 0) {
            test_hw_all6_parity(dev, ctxs);
            test_hw_auto_cpu_arm(dev, ctxs[BM_MAT_AUTO], ctxs[BM_MAT_CPU]);
            test_hw_private_and_errors(dev, q, ctxs);
            test_hw_single_cb_encode_canaries_and_inflight(dev, q, ctxs[BM_MAT_GPU]);
            test_hw_hetero_splits_and_66_recal(dev, ctxs[BM_MAT_HETERO]);
            test_hw_gpu_tsan(dev, q, ctxs[BM_MAT_GPU], ctxs[BM_MAT_HETERO]);
            test_hw_audit_hardening(dev, q, ctxs[BM_MAT_GPU]);
        }
        for (int m = 0; m < 4; m++) bm_gpu_mat_free(ctxs[m]);
    }
    return g_fails == 0 ? 0 : 1;
}

int main(int argc, char **argv)
{
    if (argc > 1 && strcmp(argv[1], "hw") == 0) {
        int rc = run_hw_suite();
        if (rc == 0) printf("test_mat hw: PASS\n");
        return rc;
    }
    test_validation();
    test_cpu_cahn_hilliard();
    test_cpu_allen_cahn();
    test_cpu_fft_homog();
    test_cpu_crystal_plast();
    test_cpu_eam();
    test_cpu_debye_xrd();
    test_cpu_audit_hardening();
    test_cpu_tsan();
    if (g_fails == 0) {
        printf("test_mat cpu: PASS\n");
        return 0;
    }
    fprintf(stderr, "test_mat cpu: %d FAILURES\n", g_fails);
    return 1;
}
