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

#include <baremetal/gr.h>

#define GR_T_PI 3.14159265358979323846264338327950288
#define GR_T_TWO_PI 6.28318530717958647692528676655900577
#define GR_T_FOUR_PI 12.56637061435917295385057353311801154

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

// Helper: fill flat Minkowski 3D BSSN state [24, N]
static void init_flat_bssn(float *st, size_t N)
{
    memset(st, 0, (size_t)BM_GR_BSSN_FIELDS * N * sizeof(float));
    for (size_t i = 0u; i < N; i++) {
        st[1u * N + i] = 1.0f;  // gt_xx
        st[4u * N + i] = 1.0f;  // gt_yy
        st[6u * N + i] = 1.0f;  // gt_zz
        st[17u * N + i] = 1.0f; // alpha
    }
}

// Helper: primitive -> conservative Valencia GRHD at one cell
static void prim_to_cons_one(double rho, double vx, double vy, double pr,
                             double psi4, double gam, float *D_o, float *Sx_o,
                             float *Sy_o, float *tau_o)
{
    double v2 = psi4 * (vx * vx + vy * vy);
    double W = 1.0 / sqrt(1.0 - v2);
    double sg = psi4 * sqrt(psi4);
    double h = 1.0 + (gam / (gam - 1.0)) * (pr / rho);
    double rhW2 = rho * h * W * W;
    *D_o = (float)(sg * rho * W);
    *Sx_o = (float)(sg * rhW2 * psi4 * vx);
    *Sy_o = (float)(sg * rhW2 * psi4 * vy);
    *tau_o = (float)(sg * (rhW2 - pr - rho * W));
}

// ---------------------------------------------------------------------------
// 1. Parameter & Data Validation (NONFINITE > RANGE > ARG)
// ---------------------------------------------------------------------------

static void test_validation(void)
{
    // Kerr ray
    bm_gr_kerr_ray_params kr =
        bm_gr_kerr_ray_params_default(16u, 64u, 1.0f, 0.5f, 30.0f, 1.2f);
    CHECK(bm_gr_kerr_ray_params_check(&kr) == BM_OK);
    CHECK(bm_gr_kerr_ray_params_check(NULL) == BM_ERR_ARG);
    kr.flags = 1u;
    CHECK(bm_gr_kerr_ray_params_check(&kr) == BM_ERR_ARG);
    kr.flags = 0u;
    kr.threads = BM_GR_MAX_THREADS + 1u;
    CHECK(bm_gr_kerr_ray_params_check(&kr) == BM_ERR_ARG);
    kr.threads = 0u;
    kr.n_steps = 0u;
    kr.spin = NAN;
    CHECK(bm_gr_kerr_ray_params_check(&kr) == BM_ERR_NONFINITE);
    kr.spin = 0.999f;
    kr.n_steps = 64u;
    CHECK(bm_gr_kerr_ray_params_check(&kr) == BM_ERR_RANGE);

    // BSSN
    bm_gr_bssn_params bs =
        bm_gr_bssn_params_default(8u, 8u, 8u, 2u, 0.2f, 0.02f);
    CHECK(bm_gr_bssn_params_check(&bs) == BM_OK);
    CHECK(bm_gr_bssn_params_check(NULL) == BM_ERR_ARG);
    bs.nx = 4u;
    bs.dt = INFINITY;
    CHECK(bm_gr_bssn_params_check(&bs) == BM_ERR_NONFINITE);
    bs.dt = 0.02f;
    CHECK(bm_gr_bssn_params_check(&bs) == BM_ERR_RANGE);

    // PN waveform
    bm_gr_pn_waveform_params pn =
        bm_gr_pn_waveform_params_default(8u, 64u, 0.5f);
    CHECK(bm_gr_pn_waveform_params_check(&pn) == BM_OK);
    pn.pn_order = 9u;
    pn.x_isco = NAN;
    CHECK(bm_gr_pn_waveform_params_check(&pn) == BM_ERR_NONFINITE);
    pn.x_isco = 0.16f;
    CHECK(bm_gr_pn_waveform_params_check(&pn) == BM_ERR_RANGE);

    // Matched filter
    bm_gr_matched_filter_params mf =
        bm_gr_matched_filter_params_default(4u, 64u, 2u, 30u, 8u, 0.25f);
    CHECK(bm_gr_matched_filter_params_check(&mf) == BM_OK);
    mf.n_fft = 100u;
    mf.df = -INFINITY;
    CHECK(bm_gr_matched_filter_params_check(&mf) == BM_ERR_NONFINITE);
    mf.df = 0.25f;
    CHECK(bm_gr_matched_filter_params_check(&mf) == BM_ERR_RANGE);

    // TOV
    bm_gr_tov_params tv =
        bm_gr_tov_params_default(8u, 64u, 0.05f, 100.0f, 2.0f);
    CHECK(bm_gr_tov_params_check(&tv) == BM_OK);
    tv.n_steps = 4u;
    tv.eos_k[0] = NAN;
    CHECK(bm_gr_tov_params_check(&tv) == BM_ERR_NONFINITE);
    tv.eos_k[0] = -1.0f;
    tv.n_steps = 64u;
    CHECK(bm_gr_tov_params_check(&tv) == BM_ERR_RANGE);

    // Hydro
    bm_gr_hydro_params hy =
        bm_gr_hydro_params_default(16u, 1u, 4u, 0.05f, 0.01f, 5.0f / 3.0f);
    CHECK(bm_gr_hydro_params_check(&hy) == BM_OK);
    hy.nx = 2u;
    hy.gamma_eos = NAN;
    CHECK(bm_gr_hydro_params_check(&hy) == BM_ERR_NONFINITE);
    hy.gamma_eos = 0.5f;
    hy.nx = 16u;
    CHECK(bm_gr_hydro_params_check(&hy) == BM_ERR_RANGE);

    // Data-level NONFINITE > RANGE & overlap checks
    float k_in[4] = {1000.0f, 0.0f, NAN, 0.0f};
    float k_out[16];
    bm_gr_kerr_ray_params kr2 =
        bm_gr_kerr_ray_params_default(2u, 16u, 1.0f, 0.0f, 20.0f, 1.5f);
    CHECK(bm_cpu_gr_kerr_ray_f32(k_in, k_out, NULL, &kr2, NULL) ==
          BM_ERR_NONFINITE);
    k_in[2] = 0.0f;
    CHECK(bm_cpu_gr_kerr_ray_f32(k_in, k_out, NULL, &kr2, NULL) == BM_ERR_RANGE);
    CHECK(bm_cpu_gr_kerr_ray_f32(k_out, k_out, NULL, &kr2, NULL) == BM_ERR_ARG);

    // Matched-filter data NONFINITE > RANGE (bad psd + NaN template -> NONFINITE)
    float s_fd[66], h_fd[66], psd_v[33], trig[4];
    uint32_t pidx[1];
    memset(s_fd, 0, sizeof s_fd);
    memset(h_fd, 0, sizeof h_fd);
    for (int i = 0; i < 33; i++) psd_v[i] = 1.0f;
    psd_v[5] = -1.0f;
    h_fd[20] = NAN;
    bm_gr_matched_filter_params mf2 =
        bm_gr_matched_filter_params_default(1u, 64u, 2u, 30u, 4u, 1.0f);
    CHECK(bm_cpu_gr_matched_filter_f32(s_fd, h_fd, psd_v, trig, pidx, NULL,
                                       &mf2, NULL) == BM_ERR_NONFINITE);
    h_fd[20] = 1.0f;
    CHECK(bm_cpu_gr_matched_filter_f32(s_fd, h_fd, psd_v, trig, pidx, NULL,
                                       &mf2, NULL) == BM_ERR_RANGE);
}

// ---------------------------------------------------------------------------
// 2. Pillar 1 Proofs: Kerr Photon Sphere, ISCO, Invariants, Einstein Deflection
// ---------------------------------------------------------------------------

static void test_kerr_ray_proofs(void)
{
    // Exact Bardeen-Press-Teukolsky ISCO
    CHECK(fabs(bm_gr_kerr_isco(1.0, 0.0, 0u) - 6.0) < 1e-12);
    CHECK(fabs(bm_gr_kerr_isco(2.5, 0.0, 1u) - 15.0) < 1e-12);
    double isco_pro = bm_gr_kerr_isco(1.0, 0.998, 0u);
    double isco_ret = bm_gr_kerr_isco(1.0, 0.998, 1u);
    CHECK(isco_pro > 1.23 && isco_pro < 1.245);
    CHECK(isco_ret > 8.99 && isco_ret < 9.00);
    CHECK(fabs(bm_gr_kerr_isco(1.0, 1.0, 0u) - 1.0) < 1e-6);
    CHECK(fabs(bm_gr_kerr_isco(1.0, 1.0, 1u) - 9.0) < 1e-6);

    // Exact Schwarzschild photon-sphere critical impact parameter b_c = 3*sqrt(3)*M
    const double bc = 3.0 * sqrt(3.0);
    float ps_in[4] = {
        (float)(bc * (1.0 - 1e-4)), 0.0f,
        (float)(bc * (1.0 + 1e-4)), 0.0f,
    };
    float ps_out[16];
    uint32_t ps_st[2] = {99u, 99u};
    bm_gr_kerr_ray_params kps =
        bm_gr_kerr_ray_params_default(2u, 4096u, 1.0f, 0.0f, 50.0f,
                                      (float)(0.5 * GR_T_PI));
    kps.r_disk_out = 0.0f;
    kps.r_escape = 50.0f;
    kps.step_size = 0.025f;
    CHECK(bm_cpu_gr_kerr_ray_f32(ps_in, ps_out, ps_st, &kps, NULL) == BM_OK);
    CHECK(ps_st[0] == BM_GR_RAY_CAPTURED);
    CHECK(ps_st[1] == BM_GR_RAY_ESCAPED);

    // Weak-field Einstein deflection Delta phi = 4M / b
    float defl_in[4] = {80.0f, 0.0f, 120.0f, 0.0f};
    float defl_out[16];
    uint32_t defl_st[2];
    bm_gr_kerr_ray_params kdef =
        bm_gr_kerr_ray_params_default(2u, 4096u, 1.0f, 0.0f, 1500.0f,
                                      (float)(0.5 * GR_T_PI));
    kdef.r_disk_out = 0.0f;
    kdef.r_escape = 1500.0f;
    kdef.step_size = 0.03f;
    CHECK(bm_cpu_gr_kerr_ray_f32(defl_in, defl_out, defl_st, &kdef, NULL) ==
          BM_OK);
    CHECK(defl_st[0] == BM_GR_RAY_ESCAPED && defl_st[1] == BM_GR_RAY_ESCAPED);
    for (int k = 0; k < 2; k++) {
        double bv = (double)defl_in[2 * k];
        double straight = GR_T_PI - 2.0 * asin(bv / 1500.0);
        double phi_num = fabs((double)defl_out[8 * k + 2]);
        double excess = phi_num - straight;
        // Exact Einstein 1PN + 2PN deflection: 4M/b + 15*pi*M^2/(4*b^2)
        double einstein_2pn = 4.0 / bv + (15.0 * GR_T_PI) / (4.0 * bv * bv);
        CHECK(fabs(excess - einstein_2pn) / einstein_2pn < 5e-3);
        // Exact double-precision Schwarzschild deflection integral
        double u0 = 1.0 / 1500.0, um = 1.0 / bv;
        for (int it = 0; it < 20; it++) {
            double f = 1.0 - bv * bv * um * um * (1.0 - 2.0 * um);
            double df = -bv * bv * (2.0 * um - 6.0 * um * um);
            um -= f / df;
        }
        double phi_ex = 0.0;
        const int nt = 2000;
        const double dtv = 1.0 / (double)nt;
        for (int ti = 0; ti < nt; ti++) {
            double tv = ((double)ti + 0.5) * dtv;
            double uv = um - (um - u0) * tv * tv;
            double dudt = 2.0 * (um - u0) * tv;
            double rad = 1.0 - bv * bv * uv * uv * (1.0 - 2.0 * uv);
            phi_ex += 2.0 * bv * dudt / sqrt(rad > 1e-30 ? rad : 1e-30) * dtv;
        }
        CHECK(fabs(phi_num - phi_ex) < 5e-6);
        CHECK(defl_out[8 * k + 5] < 1e-5f); // H invariant
    }

    // Spinning Kerr a = 0.9M thin-disk imaging: invariants + 1T == 10T + double parity
    const uint32_t nr = 128u;
    float *rin = (float *)malloc((size_t)nr * 2u * sizeof(float));
    float *o1 = (float *)malloc((size_t)nr * 8u * sizeof(float));
    float *o10 = (float *)malloc((size_t)nr * 8u * sizeof(float));
    uint32_t *s1 = (uint32_t *)malloc((size_t)nr * sizeof(uint32_t));
    uint32_t *s10 = (uint32_t *)malloc((size_t)nr * sizeof(uint32_t));
    uint64_t seed = 18201ull;
    for (uint32_t i = 0u; i < nr; i++) {
        rin[2u * i] = (float)((rng_u01(&seed) - 0.5) * 20.0);
        rin[2u * i + 1u] = (float)((rng_u01(&seed) - 0.5) * 20.0);
    }
    bm_gr_kerr_ray_params kd =
        bm_gr_kerr_ray_params_default(nr, 512u, 1.0f, 0.9f, 40.0f, 1.15f);
    kd.r_disk_out = 18.0f;
    kd.step_size = 0.04f;
    kd.threads = 1u;
    bm_gr_info i1, i10;
    CHECK(bm_cpu_gr_kerr_ray_f32(rin, o1, s1, &kd, &i1) == BM_OK);
    kd.threads = 10u;
    CHECK(bm_cpu_gr_kerr_ray_f32(rin, o10, s10, &kd, &i10) == BM_OK);
    CHECK(max_abs_diff(o1, o10, (size_t)nr * 8u) == 0.0);
    CHECK(memcmp(s1, s10, (size_t)nr * sizeof(uint32_t)) == 0);
    CHECK(i1.counts[BM_GR_RAY_DISK] > 10u);
    CHECK(i1.counts[BM_GR_RAY_CAPTURED] > 5u);
    double sin_t = sin(1.15), cos_t = cos(1.15);
    for (uint32_t i = 0u; i < nr; i++) {
        double al = (double)rin[2u * i], be = (double)rin[2u * i + 1u];
        double q_exp = be * be + cos_t * cos_t * (al * al - 0.81);
        double lz_exp = -al * sin_t;
        CHECK(o1[8u * i + 5u] < 1e-5f);
        CHECK(fabs((double)o1[8u * i + 6u] - q_exp) / (fabs(q_exp) + 1.0) < 1e-5);
        CHECK(fabs((double)o1[8u * i + 7u] - lz_exp) < 1e-5);
        if (s1[i] == BM_GR_RAY_DISK) {
            CHECK(o1[8u * i + 3u] > 0.0f && o1[8u * i + 4u] >= 0.0f);
        }
    }
    free(rin);
    free(o1);
    free(o10);
    free(s1);
    free(s10);
}

// ---------------------------------------------------------------------------
// 3. Pillar 2 Proofs: Minkowski, det/tr Invariance, Linear GW c=1, O(dx^4)
// ---------------------------------------------------------------------------

static void test_bssn_proofs(void)
{
    // Exact flat Minkowski stationary vacuum (Periodic & Sommerfeld)
    const uint32_t n0 = 12u;
    const size_t N0 = (size_t)n0 * n0 * n0;
    float *st_in = (float *)malloc(24u * N0 * sizeof(float));
    float *st_out = (float *)malloc(24u * N0 * sizeof(float));
    float *cons = (float *)malloc(4u * N0 * sizeof(float));
    init_flat_bssn(st_in, N0);

    bm_gr_bssn_params bp =
        bm_gr_bssn_params_default(n0, n0, n0, 6u, 0.2f, 0.02f);
    bm_gr_info bi;
    CHECK(bm_cpu_gr_bssn_f32(st_in, st_out, cons, &bp, &bi) == BM_OK);
    CHECK(max_abs_diff(st_in, st_out, 24u * N0) < 1e-12);
    CHECK(bi.total_value < 1e-12 && bi.aux_value < 1e-12);

    bp.bc = BM_GR_BSSN_BC_SOMMERFELD;
    CHECK(bm_cpu_gr_bssn_f32(st_in, st_out, cons, &bp, &bi) == BM_OK);
    CHECK(max_abs_diff(st_in, st_out, 24u * N0) < 1e-12);
    CHECK(bi.total_value < 1e-12 && bi.aux_value < 1e-12);
    free(st_in);
    free(st_out);
    free(cons);

    // Exact linearized weak-field TT GW propagation at phase speed c = 1
    const uint32_t gx = 8u, gy = 8u, gz = 32u;
    const size_t NG = (size_t)gx * gy * gz;
    float *gw_in = (float *)malloc(24u * NG * sizeof(float));
    float *gw_out = (float *)malloc(24u * NG * sizeof(float));
    float *gw_c = (float *)malloc(4u * NG * sizeof(float));
    init_flat_bssn(gw_in, NG);
    const double Lz = 4.0, dz = Lz / (double)gz, kw = GR_T_TWO_PI / Lz;
    const double amp = 1e-3;
    // Traveling wave h_xx = -h_yy = A cos(k(z - t)), At_xx = -0.5 * dh_xx/dt = -0.5 A k sin(k z)
    for (uint32_t z = 0u; z < gz; z++) {
        double zv = (double)z * dz;
        double h = amp * cos(kw * zv);
        double dhdt = amp * kw * sin(kw * zv);
        double at = -0.5 * dhdt;
        for (uint32_t y = 0u; y < gy; y++) {
            for (uint32_t x = 0u; x < gx; x++) {
                size_t idx = ((size_t)z * gy + y) * gx + x;
                gw_in[1u * NG + idx] = (float)(1.0 + h);
                gw_in[4u * NG + idx] = (float)(1.0 - h);
                gw_in[8u * NG + idx] = (float)at;
                gw_in[11u * NG + idx] = (float)(-at);
            }
        }
    }
    const uint32_t gw_steps = 40u;
    const double gw_dt = 1.0 / (double)gw_steps; // T_total = 1.0 (quarter wavelength of Lz=4)
    bm_gr_bssn_params bgw =
        bm_gr_bssn_params_default(gx, gy, gz, gw_steps, (float)dz, (float)gw_dt);
    bgw.ko_sigma = 0.0f;
    bm_gr_info gi;
    CHECK(bm_cpu_gr_bssn_f32(gw_in, gw_out, gw_c, &bgw, &gi) == BM_OK);
    double max_wave_err = 0.0, max_det_err = 0.0, max_tr_err = 0.0;
    for (uint32_t z = 0u; z < gz; z++) {
        double zv = (double)z * dz;
        double h_exp = amp * cos(kw * (zv - 1.0));
        size_t idx = (size_t)z * gy * gx;
        double h_got = (double)gw_out[1u * NG + idx] - 1.0;
        double werr = fabs(h_got - h_exp) / amp;
        if (werr > max_wave_err) max_wave_err = werr;
        double gt[6];
        for (int a = 0; a < 6; a++) gt[a] = (double)gw_out[(1u + (uint32_t)a) * NG + idx];
        double det = gt[0] * (gt[3] * gt[5] - gt[4] * gt[4]) -
                     gt[1] * (gt[1] * gt[5] - gt[4] * gt[2]) +
                     gt[2] * (gt[1] * gt[4] - gt[3] * gt[2]);
        if (fabs(det - 1.0) > max_det_err) max_det_err = fabs(det - 1.0);
        double trA = gw_out[8u * NG + idx] / gt[0] +
                     gw_out[11u * NG + idx] / gt[3] +
                     gw_out[13u * NG + idx] / gt[5];
        if (fabs(trA) > max_tr_err) max_tr_err = fabs(trA);
    }
    CHECK(max_wave_err < 2e-3);
    CHECK(max_det_err < 1e-6);
    CHECK(max_tr_err < 1e-6);
    CHECK(gi.total_value < 2e-5 && gi.aux_value < 2e-5);
    free(gw_in);
    free(gw_out);
    free(gw_c);

    // Exact O(dx^4) constraint convergence on Apples-with-Apples periodic Gauge Wave
    // ds^2 = -H dt^2 + H dx^2 + dy^2 + dz^2, H(x,t) = 1 - A sin(2*pi*(x - t)/L)
    double h_rms_arr[3] = {0.0, 0.0, 0.0};
    double m_rms_arr[3] = {0.0, 0.0, 0.0};
    const uint32_t nxs[3] = {16u, 24u, 36u};
    const double Lg = 16.0;
    for (int lvl = 0; lvl < 3; lvl++) {
        uint32_t nx = nxs[lvl], ny = 8u, nz = 8u;
        size_t Nl = (size_t)nx * ny * nz;
        float *in_l = (float *)malloc(24u * Nl * sizeof(float));
        float *out_l = (float *)malloc(24u * Nl * sizeof(float));
        init_flat_bssn(in_l, Nl);
        double dx = Lg / (double)nx;
        double kg = GR_T_TWO_PI / Lg;
        double A = 0.35;
        for (uint32_t z = 0u; z < nz; z++) {
            for (uint32_t y = 0u; y < ny; y++) {
                for (uint32_t x = 0u; x < nx; x++) {
                    size_t idx = ((size_t)z * ny + y) * nx + x;
                    double xv = (double)x * dx;
                    double s = sin(kg * xv);
                    double c = cos(kg * xv);
                    double H = 1.0 - A * s;
                    double dHx = -A * kg * c;
                    double dHt = +A * kg * c;
                    double phi = log(H) / 12.0;
                    double gtxx = pow(H, 2.0 / 3.0);
                    double gtyy = pow(H, -1.0 / 3.0);
                    double Kxx = -dHt / (2.0 * sqrt(H));
                    double K = Kxx / H;
                    double Atxx = (2.0 / 3.0) * pow(H, -1.0 / 3.0) * Kxx;
                    double Atyy = -(1.0 / 3.0) * pow(H, -4.0 / 3.0) * Kxx;
                    double Gamx = (2.0 / 3.0) * pow(H, -5.0 / 3.0) * dHx;
                    in_l[0u * Nl + idx] = (float)phi;
                    in_l[1u * Nl + idx] = (float)gtxx;
                    in_l[4u * Nl + idx] = (float)gtyy;
                    in_l[6u * Nl + idx] = (float)gtyy;
                    in_l[7u * Nl + idx] = (float)K;
                    in_l[8u * Nl + idx] = (float)Atxx;
                    in_l[11u * Nl + idx] = (float)Atyy;
                    in_l[13u * Nl + idx] = (float)Atyy;
                    in_l[14u * Nl + idx] = (float)Gamx;
                    in_l[17u * Nl + idx] = (float)sqrt(H);
                }
            }
        }
        bm_gr_bssn_params bl =
            bm_gr_bssn_params_default(nx, ny, nz, 1u, (float)dx,
                                      (float)(0.05 * dx));
        bl.ko_sigma = 0.0f;
        bm_gr_info il;
        CHECK(bm_cpu_gr_bssn_f32(in_l, out_l, NULL, &bl, &il) == BM_OK);
        h_rms_arr[lvl] = il.total_value;
        m_rms_arr[lvl] = il.aux_value;
        free(in_l);
        free(out_l);
    }
    // 4th-order FD convergence: log(err_coarse / err_fine) / log(1.5) -> 4.0
    double ord_h0 = log(h_rms_arr[0] / h_rms_arr[1]) / log(1.5);
    double ord_h1 = log(h_rms_arr[1] / h_rms_arr[2]) / log(1.5);
    double ord_m0 = log(m_rms_arr[0] / m_rms_arr[1]) / log(1.5);
    double ord_m1 = log(m_rms_arr[1] / m_rms_arr[2]) / log(1.5);
    CHECK(ord_h0 > 3.5 && ord_h1 > 3.7);
    CHECK(ord_m0 > 3.5 && ord_m1 > 3.7);
}

// ---------------------------------------------------------------------------
// 4. Pillar 3 Proofs: Peters-Mathews 0PN Chirp, Chirp-Mass Scaling, Energy Bal
// ---------------------------------------------------------------------------

static void test_pn_waveform_proofs(void)
{
    // Exact Peters-Mathews 0PN quadrupole chirp law:
    // t_coal = 5 * M / (256 * nu * x0^4), f(t) = f0 * (1 - t/t_c)^(-3/8)
    const double m1 = 1.4, m2 = 1.4, M = m1 + m2, nu = (m1 * m2) / (M * M);
    const double x0 = 0.03;
    const double t_coal = (5.0 * M) / (256.0 * nu * pow(x0, 4.0));
    const uint32_t T = 256u;
    const double dt = (0.5 * t_coal) / (double)(T - 1u);

    // Pair 0: equal mass (1.4, 1.4); Pair 1: unequal mass with IDENTICAL chirp mass M_c!
    double mc = M * pow(nu, 0.6);
    double q_ratio = 0.5;
    double nu2 = q_ratio / ((1.0 + q_ratio) * (1.0 + q_ratio));
    double M2 = mc / pow(nu2, 0.6);
    double m1_b = M2 / (1.0 + q_ratio), m2_b = M2 - m1_b;
    // Match initial GW frequency f0 = x0^(3/2) / (pi * M) -> x0_b = x0 * (M2/M)^(2/3)
    double x0_b = x0 * pow(M2 / M, 2.0 / 3.0);

    float bin[16] = {
        (float)m1,   (float)m2,   0.0f, 0.0f, 100.0f, 0.0f, (float)x0,   0.0f,
        (float)m1_b, (float)m2_b, 0.0f, 0.0f, 100.0f, 0.0f, (float)x0_b, 0.0f,
    };
    float *hp = (float *)malloc(2u * T * sizeof(float));
    float *hc = (float *)malloc(2u * T * sizeof(float));
    float *xo = (float *)malloc(2u * T * sizeof(float));
    float *pho = (float *)malloc(2u * T * sizeof(float));

    bm_gr_pn_waveform_params pp =
        bm_gr_pn_waveform_params_default(2u, T, (float)dt);
    pp.pn_order = 0u;
    pp.n_substeps = 4u;
    CHECK(bm_cpu_gr_pn_waveform_f32(bin, hp, hc, xo, pho, &pp, NULL) == BM_OK);

    double max_f_err = 0.0, max_mc_err = 0.0;
    double f0 = pow(x0, 1.5) / (GR_T_PI * M);
    for (uint32_t t = 0u; t < T; t++) {
        double tv = (double)t * dt;
        double f_exact = f0 * pow(1.0 - tv / t_coal, -3.0 / 8.0);
        double f_got0 = pow((double)xo[t], 1.5) / (GR_T_PI * M);
        double f_got1 = pow((double)xo[T + t], 1.5) / (GR_T_PI * M2);
        double e0 = fabs(f_got0 - f_exact) / f_exact;
        double e1 = fabs(f_got1 - f_got0) / f_exact;
        if (e0 > max_f_err) max_f_err = e0;
        if (e1 > max_mc_err) max_mc_err = e1;
        if (t > 0u) CHECK(xo[t] > xo[t - 1u]);
    }
    CHECK(max_f_err < 1e-4);
    CHECK(max_mc_err < 1e-4);

    // Exact Energy Balance check dE_0PN/dt = -F_0PN along trajectory
    double x_mid = (double)xo[T / 2u];
    double dxdt_num =
        ((double)xo[T / 2u + 1u] - (double)xo[T / 2u - 1u]) / (2.0 * dt);
    double dEdx_0 = -0.5 * M * nu;
    double F_0 = (32.0 / 5.0) * nu * nu * pow(x_mid, 5.0);
    double bal_err = fabs(dEdx_0 * dxdt_num + F_0) / F_0;
    CHECK(bal_err < 5e-4);

    // Full 3.5PN aligned-spin 1T == 10T + monotone frequency chirp
    const uint32_t nb = 32u;
    float *bins = (float *)malloc((size_t)nb * 8u * sizeof(float));
    float *hp1 = (float *)malloc((size_t)nb * T * sizeof(float));
    float *hc1 = (float *)malloc((size_t)nb * T * sizeof(float));
    float *hp10 = (float *)malloc((size_t)nb * T * sizeof(float));
    float *hc10 = (float *)malloc((size_t)nb * T * sizeof(float));
    float *x1 = (float *)malloc((size_t)nb * T * sizeof(float));
    uint64_t seed = 18203ull;
    for (uint32_t b = 0u; b < nb; b++) {
        bins[8u * b + 0u] = 10.0f + 20.0f * (float)rng_u01(&seed);
        bins[8u * b + 1u] = 5.0f + 15.0f * (float)rng_u01(&seed);
        bins[8u * b + 2u] = (float)(2.0 * rng_u01(&seed) - 1.0) * 0.9f;
        bins[8u * b + 3u] = (float)(2.0 * rng_u01(&seed) - 1.0) * 0.9f;
        bins[8u * b + 4u] = 500.0f;
        bins[8u * b + 5u] = (float)(rng_u01(&seed) * GR_T_PI);
        bins[8u * b + 6u] = 0.04f + 0.03f * (float)rng_u01(&seed);
        bins[8u * b + 7u] = (float)(rng_u01(&seed) * GR_T_TWO_PI);
    }
    bm_gr_pn_waveform_params p35 =
        bm_gr_pn_waveform_params_default(nb, T, 5.0f);
    p35.pn_order = 7u;
    p35.threads = 1u;
    bm_gr_info i1, i10;
    CHECK(bm_cpu_gr_pn_waveform_f32(bins, hp1, hc1, x1, NULL, &p35, &i1) ==
          BM_OK);
    p35.threads = 10u;
    CHECK(bm_cpu_gr_pn_waveform_f32(bins, hp10, hc10, NULL, NULL, &p35, &i10) ==
          BM_OK);
    CHECK(max_abs_diff(hp1, hp10, (size_t)nb * T) == 0.0);
    CHECK(max_abs_diff(hc1, hc10, (size_t)nb * T) == 0.0);
    for (uint32_t b = 0u; b < nb; b++) {
        for (uint32_t t = 1u; t < T; t++) {
            CHECK(x1[b * T + t] >= x1[b * T + t - 1u]);
        }
    }

    free(hp);
    free(hc);
    free(xo);
    free(pho);
    free(bins);
    free(hp1);
    free(hc1);
    free(hp10);
    free(hc10);
    free(x1);
}

// ---------------------------------------------------------------------------
// 5. Pillar 4 Proofs: Parseval Norm, Optimal SNR, Exact Sample & Allen Chi^2
// ---------------------------------------------------------------------------

static void test_matched_filter_proofs(void)
{
    const uint32_t nfft = 1024u, half = nfft >> 1u, stride_c = half + 1u;
    const uint32_t K = 4u, kmin = 16u, kmax = 480u, pbins = 16u;
    const float df = 0.25f;

    float *psd = (float *)malloc(stride_c * sizeof(float));
    float *hbank = (float *)calloc((size_t)K * 2u * stride_c, sizeof(float));
    float *s_sig = (float *)calloc(2u * stride_c, sizeof(float));
    float *s_gl = (float *)calloc(2u * stride_c, sizeof(float));
    float *trig = (float *)malloc(K * 4u * sizeof(float));
    uint32_t *pidx = (uint32_t *)malloc(K * sizeof(uint32_t));
    float *ts = (float *)malloc((size_t)K * 2u * nfft * sizeof(float));

    for (uint32_t m = 0u; m < stride_c; m++) {
        double f = ((double)m + 1.0) * (double)df;
        psd[m] = (float)(1.0 + 0.05 * pow(f / 40.0, -4.0) + 0.1 * (f / 100.0));
    }
    // Realistic inspiral chirp templates ~ f^(-7/6) * exp(i * Psi(f))
    double ref_sig[4];
    for (uint32_t k = 0u; k < K; k++) {
        double ssq = 0.0;
        double mc = 1.0 + 0.4 * (double)k;
        for (uint32_t m = kmin; m <= kmax; m++) {
            double f = (double)m * (double)df;
            double amp = pow(f / 40.0, -7.0 / 6.0);
            double ph = 12.0 * mc * pow(f / 40.0, -5.0 / 3.0);
            double hr = amp * cos(ph), hi = amp * sin(ph);
            hbank[(k * stride_c + m) * 2u + 0u] = (float)hr;
            hbank[(k * stride_c + m) * 2u + 1u] = (float)hi;
            ssq += 4.0 * (double)df * (hr * hr + hi * hi) / (double)psd[m];
        }
        ref_sig[k] = sqrt(ssq);
    }

    // Inject exact matched signal for template k = 2 at sample j0 = 317, SNR = 18.5, phase = 0.73
    const uint32_t j0 = 317u;
    const double rho_inj = 18.5, phi_inj = 0.73;
    for (uint32_t m = kmin; m <= kmax; m++) {
        double hr = (double)hbank[(2u * stride_c + m) * 2u + 0u];
        double hi = (double)hbank[(2u * stride_c + m) * 2u + 1u];
        double ang = phi_inj - GR_T_TWO_PI * (double)(m * j0) / (double)nfft;
        double ca = cos(ang), sa = sin(ang);
        double sc = rho_inj / ref_sig[2];
        s_sig[2u * m + 0u] = (float)(sc * (hr * ca - hi * sa));
        s_sig[2u * m + 1u] = (float)(sc * (hr * sa + hi * ca));
    }

    bm_gr_matched_filter_params mp =
        bm_gr_matched_filter_params_default(K, nfft, kmin, kmax, pbins, df);
    CHECK(bm_cpu_gr_matched_filter_f32(s_sig, hbank, psd, trig, pidx, ts, &mp,
                                       NULL) == BM_OK);
    for (uint32_t k = 0u; k < K; k++) {
        CHECK(fabs((double)trig[4u * k + 0u] - ref_sig[k]) / ref_sig[k] < 1e-6);
    }
    CHECK(pidx[2] == j0);
    CHECK(fabs((double)trig[4u * 2u + 1u] - rho_inj) < 1e-4);
    CHECK(fabs((double)trig[4u * 2u + 2u] - phi_inj) < 1e-4);
    CHECK(trig[4u * 2u + 3u] < 1e-5f); // Exact Allen chi^2_r == 0 for matched signal!

    // Glitch impulse (narrowband burst in high frequencies) -> elevated Allen chi^2_r >> 1
    for (uint32_t m = 350u; m <= 420u; m++) {
        double ang = -GR_T_TWO_PI * (double)(m * j0) / (double)nfft;
        s_gl[2u * m + 0u] = (float)(5.0 * cos(ang));
        s_gl[2u * m + 1u] = (float)(5.0 * sin(ang));
    }
    CHECK(bm_cpu_gr_matched_filter_f32(s_gl, hbank, psd, trig, pidx, NULL, &mp,
                                       NULL) == BM_OK);
    CHECK(trig[4u * 2u + 3u] > 10.0f);

    free(psd);
    free(hbank);
    free(s_sig);
    free(s_gl);
    free(trig);
    free(pidx);
    free(ts);
}

// ---------------------------------------------------------------------------
// 6. Pillar 5 Proofs: Schwarzschild Interior, Buchdahl, Polytropic n=1 & k_2
// ---------------------------------------------------------------------------

static void test_tov_proofs(void)
{
    // Exact constant-density Schwarzschild interior solution & Buchdahl C < 4/9
    const double rho0 = 1.0e-3;
    float q_vals[5] = {0.05f, 0.20f, 0.50f, 2.0f, 20.0f};
    float pc_in[5];
    for (int i = 0; i < 5; i++) pc_in[i] = (float)((double)q_vals[i] * rho0);
    float tov_inc[40];
    bm_gr_tov_params ti =
        bm_gr_tov_params_default(5u, 4096u, 0.02f, (float)rho0, 2.0f);
    ti.eos_mode = BM_GR_EOS_INCOMPRESSIBLE;
    CHECK(bm_cpu_gr_tov_f32(pc_in, tov_inc, &ti, NULL) == BM_OK);
    for (int i = 0; i < 5; i++) {
        double q = (double)q_vals[i];
        double C_ex = (2.0 * q * (1.0 + 2.0 * q)) / ((1.0 + 3.0 * q) * (1.0 + 3.0 * q));
        double R_ex = sqrt((3.0 * C_ex) / (GR_T_FOUR_PI * rho0));
        double M_ex = C_ex * R_ex;
        CHECK(fabs((double)tov_inc[8 * i + 0] - M_ex) / M_ex < 2e-5);
        CHECK(fabs((double)tov_inc[8 * i + 1] - R_ex) / R_ex < 2e-5);
        CHECK(fabs((double)tov_inc[8 * i + 2] - C_ex) / C_ex < 2e-5);
        CHECK(tov_inc[8 * i + 2] < (float)(4.0 / 9.0)); // Strict Buchdahl bound
    }

    // Exact Newtonian polytropic n = 1 (Gamma = 2) radius R = sqrt(pi * K / 2)
    // and exact tidal Love number k_2 = (15 - pi^2) / (2 * pi^2) ~= 0.25990888
    const double K_le = 100.0;
    float rho_le[1] = {1.0e-7f};
    float out_le[8];
    bm_gr_tov_params tl =
        bm_gr_tov_params_default(1u, 4096u, 0.02f, (float)K_le, 2.0f);
    CHECK(bm_cpu_gr_tov_f32(rho_le, out_le, &tl, NULL) == BM_OK);
    double R_le = sqrt(GR_T_PI * K_le * 0.5);
    double k2_le = (15.0 - GR_T_PI * GR_T_PI) / (2.0 * GR_T_PI * GR_T_PI);
    CHECK(fabs((double)out_le[1] - R_le) / R_le < 2e-4);
    CHECK(fabs((double)out_le[3] - k2_le) / k2_le < 2e-3);
    double lam_check =
        (2.0 / 3.0) * (double)out_le[3] / pow((double)out_le[2], 5.0);
    CHECK(fabs((double)out_le[4] - lam_check) / lam_check < 1e-5);

    // Piecewise polytrope (2 segments) 1T == 10T parity
    const uint32_t ns = 64u;
    float *rhos = (float *)malloc(ns * sizeof(float));
    float *o1 = (float *)malloc(ns * 8u * sizeof(float));
    float *o10 = (float *)malloc(ns * 8u * sizeof(float));
    for (uint32_t i = 0u; i < ns; i++) {
        rhos[i] = 5e-4f + 2.5e-3f * (float)i / (float)ns;
    }
    bm_gr_tov_params tp =
        bm_gr_tov_params_default(ns, 1024u, 0.04f, 100.0f, 2.0f);
    tp.n_eos_segs = 2u;
    tp.eos_rho_div[1] = 1.5e-3f;
    tp.eos_gamma[1] = 2.6f;
    tp.eos_k[1] = (float)(100.0 * pow(1.5e-3, 2.0 - 2.6));
    tp.threads = 1u;
    CHECK(bm_cpu_gr_tov_f32(rhos, o1, &tp, NULL) == BM_OK);
    tp.threads = 10u;
    CHECK(bm_cpu_gr_tov_f32(rhos, o10, &tp, NULL) == BM_OK);
    CHECK(max_abs_diff(o1, o10, (size_t)ns * 8u) == 0.0);
    free(rhos);
    free(o1);
    free(o10);
}

// ---------------------------------------------------------------------------
// 7. Pillar 6 Proofs: W=50 C2P Identity, Mass Conservation, Relativistic Sod
// ---------------------------------------------------------------------------

static void test_hydro_proofs(void)
{
    // Exact C2P/P2C invertibility up to Lorentz factor W = 50
    const double gam = 5.0 / 3.0;
    const uint32_t nw = 5u;
    const double W_vals[5] = {1.0, 2.0, 10.0, 25.0, 50.0};
    float cons_w[4 * 5], cons_o[4 * 5], prim_o[5 * 5];
    for (uint32_t i = 0u; i < nw; i++) {
        double W = W_vals[i];
        double v = sqrt(1.0 - 1.0 / (W * W));
        prim_to_cons_one(1.2, v * 0.8, v * 0.6, 0.5 + 0.3 * i, 1.0, gam,
                         &cons_w[0u * nw + i], &cons_w[1u * nw + i],
                         &cons_w[2u * nw + i], &cons_w[3u * nw + i]);
    }
    bm_gr_hydro_params hc2p =
        bm_gr_hydro_params_default(nw, 1u, 0u, 0.1f, 0.01f, (float)gam);
    hc2p.op = BM_GR_HYDRO_C2P_ONLY;
    CHECK(bm_cpu_gr_hydro_f32(cons_w, NULL, cons_o, prim_o, &hc2p, NULL) ==
          BM_OK);
    for (uint32_t i = 0u; i < nw; i++) {
        double rho_r = (double)prim_o[0u * nw + i];
        double vx_r = (double)prim_o[1u * nw + i];
        double vy_r = (double)prim_o[2u * nw + i];
        double pr_r = (double)prim_o[3u * nw + i];
        double W_r = (double)prim_o[4u * nw + i];
        double h_r = 1.0 + (gam / (gam - 1.0)) * (pr_r / rho_r);
        double rhW2 = rho_r * h_r * W_r * W_r;
        double D2 = rho_r * W_r;
        double Sx2 = rhW2 * vx_r;
        double Sy2 = rhW2 * vy_r;
        double tau2 = rhW2 - pr_r - rho_r * W_r;
        double scale = fabs((double)cons_w[3u * nw + i]) +
                       fabs((double)cons_w[0u * nw + i]) + 1.0;
        double err = fmax(fmax(fabs(D2 - (double)cons_w[0u * nw + i]),
                               fabs(Sx2 - (double)cons_w[1u * nw + i])),
                          fmax(fabs(Sy2 - (double)cons_w[2u * nw + i]),
                               fabs(tau2 - (double)cons_w[3u * nw + i]))) /
                     scale;
        CHECK(err < 1e-6);
        CHECK(prim_o[4u * nw + i] >= 1.0f);
        CHECK(fabs(W_r - W_vals[i]) / W_vals[i] < 2e-4);
    }

    // Exact 1D Relativistic Sod Shock-Tube (Marti & Muller Problem 1)
    const uint32_t nx = 256u;
    float *sc_in = (float *)malloc(4u * nx * sizeof(float));
    float *sc_out = (float *)malloc(4u * nx * sizeof(float));
    float *sp_out = (float *)malloc(5u * nx * sizeof(float));
    for (uint32_t i = 0u; i < nx; i++) {
        double rho = i < nx / 2u ? 10.0 : 1.0;
        double pr = i < nx / 2u ? 13.33 : 1e-4;
        prim_to_cons_one(rho, 0.0, 0.0, pr, 1.0, gam, &sc_in[0u * nx + i],
                         &sc_in[1u * nx + i], &sc_in[2u * nx + i],
                         &sc_in[3u * nx + i]);
    }
    bm_gr_hydro_params hsod =
        bm_gr_hydro_params_default(nx, 1u, 120u, 1.0f / (float)nx,
                                   0.35f / (float)nx, (float)gam);
    hsod.bc = BM_GR_HYDRO_BC_OUTFLOW;
    bm_gr_info hsi;
    CHECK(bm_cpu_gr_hydro_f32(sc_in, NULL, sc_out, sp_out, &hsod, &hsi) ==
          BM_OK);
    float max_rho = 0.0f, max_vx = 0.0f;
    uint32_t shock_front = nx / 2u;
    for (uint32_t i = 0u; i < nx; i++) {
        CHECK(sp_out[0u * nx + i] > 0.0f);
        CHECK(sp_out[3u * nx + i] > 0.0f);
        CHECK(sp_out[4u * nx + i] >= 1.0f);
        CHECK(fabsf(sp_out[1u * nx + i]) < 1.0f);
        if (i > nx / 2u && sp_out[0u * nx + i] > max_rho) {
            max_rho = sp_out[0u * nx + i];
        }
        if (sp_out[1u * nx + i] > max_vx) max_vx = sp_out[1u * nx + i];
        if (i > nx / 2u && sp_out[0u * nx + i] > 1.5f) shock_front = i;
    }
    double t_end = 120.0 * (0.35 / (double)nx);
    double shock_speed = ((double)(shock_front - nx / 2u) / (double)nx) / t_end;
    CHECK(max_rho > 3.5f);         // Relativistic blast-wave density compression
    CHECK(max_vx > 0.5f);          // Relativistic outflow velocity
    CHECK(hsi.aux_value > 1.2);    // Lorentz factor W > 1.2
    CHECK(shock_speed < 1.0 && shock_speed > 0.5); // Subluminal shock speed < c
    free(sc_in);
    free(sc_out);
    free(sp_out);

    // Exact Total Baryon Rest-Mass Conservation in 2D Periodic GRHD + 1T == 10T
    const uint32_t nx2 = 32u, ny2 = 32u;
    const size_t N2 = (size_t)nx2 * ny2;
    float *c2_in = (float *)malloc(4u * N2 * sizeof(float));
    float *c2_1 = (float *)malloc(4u * N2 * sizeof(float));
    float *p2_1 = (float *)malloc(5u * N2 * sizeof(float));
    float *c2_10 = (float *)malloc(4u * N2 * sizeof(float));
    float *p2_10 = (float *)malloc(5u * N2 * sizeof(float));
    double mass0 = 0.0;
    const double dx2 = 1.0 / (double)nx2;
    for (uint32_t y = 0u; y < ny2; y++) {
        for (uint32_t x = 0u; x < nx2; x++) {
            size_t idx = (size_t)y * nx2 + x;
            double sx = sin(GR_T_TWO_PI * (double)x * dx2);
            double cy = cos(GR_T_TWO_PI * (double)y * dx2);
            double rho = 1.5 + 0.5 * sx * cy;
            double vx = 0.3 * cy, vy = -0.25 * sx;
            double pr = 1.0 + 0.4 * sx;
            prim_to_cons_one(rho, vx, vy, pr, 1.0, gam, &c2_in[0u * N2 + idx],
                             &c2_in[1u * N2 + idx], &c2_in[2u * N2 + idx],
                             &c2_in[3u * N2 + idx]);
            mass0 += (double)c2_in[0u * N2 + idx] * dx2 * dx2;
        }
    }
    bm_gr_hydro_params h2d =
        bm_gr_hydro_params_default(nx2, ny2, 12u, (float)dx2,
                                   (float)(0.2 * dx2), (float)gam);
    h2d.bc = BM_GR_HYDRO_BC_PERIODIC;
    h2d.threads = 1u;
    bm_gr_info hi1, hi10;
    CHECK(bm_cpu_gr_hydro_f32(c2_in, NULL, c2_1, p2_1, &h2d, &hi1) == BM_OK);
    h2d.threads = 10u;
    CHECK(bm_cpu_gr_hydro_f32(c2_in, NULL, c2_10, p2_10, &h2d, &hi10) == BM_OK);
    CHECK(max_abs_diff(c2_1, c2_10, 4u * N2) == 0.0);
    CHECK(max_abs_diff(p2_1, p2_10, 5u * N2) == 0.0);
    CHECK(fabs(hi1.total_value - mass0) / mass0 < 1e-5);
    free(c2_in);
    free(c2_1);
    free(p2_1);
    free(c2_10);
    free(p2_10);
}

// ---------------------------------------------------------------------------
// 8. 4-Thread Concurrent CPU TSan Stress
// ---------------------------------------------------------------------------

typedef struct cpu_tsan_arg {
    int tid;
    int ok;
} cpu_tsan_arg;

static void *cpu_tsan_worker(void *arg)
{
    cpu_tsan_arg *a = (cpu_tsan_arg *)arg;
    a->ok = 1;
    // Kerr ray
    float kr_in[32], kr_out[128];
    for (int i = 0; i < 16; i++) {
        kr_in[2 * i] = -6.0f + (float)i * 0.8f;
        kr_in[2 * i + 1] = 2.0f + 0.1f * (float)a->tid;
    }
    bm_gr_kerr_ray_params kp =
        bm_gr_kerr_ray_params_default(16u, 64u, 1.0f, 0.7f, 30.0f, 1.2f);
    kp.threads = 2u;
    if (bm_cpu_gr_kerr_ray_f32(kr_in, kr_out, NULL, &kp, NULL) != BM_OK) {
        a->ok = 0;
    }
    // TOV
    float tv_in[16], tv_out[128];
    for (int i = 0; i < 16; i++) tv_in[i] = 1e-3f + 1e-4f * (float)(i + a->tid);
    bm_gr_tov_params tp =
        bm_gr_tov_params_default(16u, 256u, 0.08f, 100.0f, 2.0f);
    tp.threads = 2u;
    if (bm_cpu_gr_tov_f32(tv_in, tv_out, &tp, NULL) != BM_OK) a->ok = 0;
    // PN
    float pn_in[64], hp[8 * 32], hc[8 * 32];
    for (int i = 0; i < 8; i++) {
        pn_in[8 * i + 0] = 10.0f + (float)i;
        pn_in[8 * i + 1] = 10.0f;
        pn_in[8 * i + 2] = 0.2f;
        pn_in[8 * i + 3] = -0.1f;
        pn_in[8 * i + 4] = 100.0f;
        pn_in[8 * i + 5] = 0.5f;
        pn_in[8 * i + 6] = 0.05f;
        pn_in[8 * i + 7] = 0.1f * (float)a->tid;
    }
    bm_gr_pn_waveform_params pp =
        bm_gr_pn_waveform_params_default(8u, 32u, 2.0f);
    pp.threads = 2u;
    if (bm_cpu_gr_pn_waveform_f32(pn_in, hp, hc, NULL, NULL, &pp, NULL) !=
        BM_OK) {
        a->ok = 0;
    }
    return NULL;
}

static void test_cpu_tsan_stress(void)
{
    pthread_t th[4];
    cpu_tsan_arg args[4];
    for (int i = 0; i < 4; i++) {
        args[i].tid = i;
        args[i].ok = 0;
        pthread_create(&th[i], NULL, cpu_tsan_worker, &args[i]);
    }
    for (int i = 0; i < 4; i++) {
        pthread_join(th[i], NULL);
        CHECK(args[i].ok == 1);
    }
}

// ---------------------------------------------------------------------------
// 9. Hardware Suite (test_gr hw): Parity, Private Buffers, Canaries, TSan
// ---------------------------------------------------------------------------

static id<MTLBuffer> make_shared(id<MTLDevice> dev, size_t bytes)
{
    size_t sz = bytes > 64u ? bytes : 64u;
    return [dev newBufferWithLength:sz options:MTLResourceStorageModeShared];
}

static id<MTLBuffer> make_private_from(id<MTLDevice> dev, id<MTLCommandQueue> q,
                                       const void *src, size_t bytes)
{
    size_t sz = bytes > 64u ? bytes : 64u;
    id<MTLBuffer> stg =
        [dev newBufferWithLength:sz options:MTLResourceStorageModeShared];
    if (src != NULL && bytes > 0u) memcpy(stg.contents, src, bytes);
    id<MTLBuffer> prv =
        [dev newBufferWithLength:sz options:MTLResourceStorageModePrivate];
    id<MTLCommandBuffer> cb = [q commandBuffer];
    id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
    [bl copyFromBuffer:stg sourceOffset:0u toBuffer:prv destinationOffset:0u size:sz];
    [bl endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    return prv;
}

static void read_private_to(id<MTLDevice> dev, id<MTLCommandQueue> q,
                            id<MTLBuffer> prv, void *dst, size_t bytes)
{
    id<MTLBuffer> stg =
        [dev newBufferWithLength:bytes > 64u ? bytes : 64u
                         options:MTLResourceStorageModeShared];
    id<MTLCommandBuffer> cb = [q commandBuffer];
    id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
    [bl copyFromBuffer:prv
          sourceOffset:0u
              toBuffer:stg
     destinationOffset:0u
                  size:bytes];
    [bl endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    memcpy(dst, stg.contents, bytes);
}

static id<MTLBuffer> make_canary_buf(id<MTLDevice> dev, size_t off,
                                     size_t payload, size_t tail)
{
    size_t total = off + payload + tail;
    id<MTLBuffer> b =
        [dev newBufferWithLength:total options:MTLResourceStorageModeShared];
    memset(b.contents, 0xA5, total);
    return b;
}

static int check_canaries(id<MTLBuffer> b, size_t off, size_t payload,
                          size_t tail)
{
    const uint8_t *ptr = (const uint8_t *)b.contents;
    for (size_t i = 0u; i < off; i++) {
        if (ptr[i] != 0xA5u) return 0;
    }
    for (size_t i = 0u; i < tail; i++) {
        if (ptr[off + payload + i] != 0xA5u) return 0;
    }
    return 1;
}

static inline bm_gr_buf mbuf(id<MTLBuffer> b, size_t off)
{
    return (bm_gr_buf){(__bridge void *)b, off};
}

static inline bm_gr_buf mnull(void) { return (bm_gr_buf){NULL, 0u}; }

static void test_hw_parity(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    bm_gpu_gr *ctx_gpu = NULL, *ctx_het = NULL, *ctx_auto = NULL,
              *ctx_cpu = NULL;
    char msg[256] = "";
    CHECK(bm_gpu_gr_create((__bridge void *)dev, (__bridge void *)q, BM_GR_GPU,
                           &ctx_gpu, msg, sizeof msg) == BM_OK);
    CHECK(bm_gpu_gr_create((__bridge void *)dev, (__bridge void *)q,
                           BM_GR_HETERO, &ctx_het, msg, sizeof msg) == BM_OK);
    CHECK(bm_gpu_gr_create((__bridge void *)dev, (__bridge void *)q, BM_GR_AUTO,
                           &ctx_auto, msg, sizeof msg) == BM_OK);
    CHECK(bm_gpu_gr_create((__bridge void *)dev, (__bridge void *)q, BM_GR_CPU,
                           &ctx_cpu, msg, sizeof msg) == BM_OK);
    if (!ctx_gpu || !ctx_het || !ctx_auto || !ctx_cpu) return;

    uint64_t seed = 18299ull;

    // 1. Kerr Ray parity (CPU == GPU == HETERO == AUTO + info)
    {
        const uint32_t nr = 512u;
        bm_gr_kerr_ray_params kp =
            bm_gr_kerr_ray_params_default(nr, 256u, 1.0f, 0.85f, 35.0f, 1.25f);
        kp.r_disk_out = 18.0f;
        kp.step_size = 0.05f;
        id<MTLBuffer> bin = make_shared(dev, nr * 2u * 4u);
        id<MTLBuffer> bout_c = make_shared(dev, nr * 8u * 4u);
        id<MTLBuffer> bout_g = make_shared(dev, nr * 8u * 4u);
        id<MTLBuffer> bout_h = make_shared(dev, nr * 8u * 4u);
        id<MTLBuffer> bst_c = make_shared(dev, nr * 4u);
        id<MTLBuffer> bst_g = make_shared(dev, nr * 4u);
        id<MTLBuffer> bst_h = make_shared(dev, nr * 4u);
        float *ri = (float *)bin.contents;
        for (uint32_t i = 0u; i < nr; i++) {
            ri[2u * i] = (float)((rng_u01(&seed) - 0.5) * 20.0);
            ri[2u * i + 1u] = (float)((rng_u01(&seed) - 0.5) * 20.0);
        }
        bm_gr_info ic, ig, ih;
        CHECK(bm_gpu_gr_kerr_ray_f32(ctx_cpu, mbuf(bin, 0u), mbuf(bout_c, 0u),
                                     mbuf(bst_c, 0u), &kp, &ic) == BM_OK);
        CHECK(bm_gpu_gr_kerr_ray_f32(ctx_gpu, mbuf(bin, 0u), mbuf(bout_g, 0u),
                                     mbuf(bst_g, 0u), &kp, &ig) == BM_OK);
        CHECK(bm_gpu_gr_kerr_ray_f32(ctx_het, mbuf(bin, 0u), mbuf(bout_h, 0u),
                                     mbuf(bst_h, 0u), &kp, &ih) == BM_OK);
        CHECK(rel_l2_diff((const float *)bout_g.contents,
                          (const float *)bout_c.contents, nr * 8u) < 1e-5);
        CHECK(rel_l2_diff((const float *)bout_h.contents,
                          (const float *)bout_c.contents, nr * 8u) < 1e-5);
        CHECK(fabs(ig.total_value - ic.total_value) /
                  (fabs(ic.total_value) + 1e-6) <
              1e-4);
        CHECK(fabs(ih.output_rms - ic.output_rms) / (ic.output_rms + 1e-6) <
              1e-4);
        CHECK(ig.counts[2] == ic.counts[2] && ih.counts[2] == ic.counts[2]);
    }

    // 2. BSSNOK 3D parity (CPU == GPU == AUTO + constraints + info)
    {
        const uint32_t nx = 16u, ny = 16u, nz = 16u;
        const size_t N = (size_t)nx * ny * nz;
        bm_gr_bssn_params bp =
            bm_gr_bssn_params_default(nx, ny, nz, 4u, 1.0f / 16.0f, 0.005f);
        id<MTLBuffer> bin = make_shared(dev, 24u * N * 4u);
        id<MTLBuffer> bout_c = make_shared(dev, 24u * N * 4u);
        id<MTLBuffer> bout_g = make_shared(dev, 24u * N * 4u);
        id<MTLBuffer> bco_c = make_shared(dev, 4u * N * 4u);
        id<MTLBuffer> bco_g = make_shared(dev, 4u * N * 4u);
        float *st = (float *)bin.contents;
        init_flat_bssn(st, N);
        for (uint32_t z = 0u; z < nz; z++) {
            double h = 2e-3 * sin(GR_T_TWO_PI * (double)z / (double)nz);
            for (uint32_t y = 0u; y < ny; y++) {
                for (uint32_t x = 0u; x < nx; x++) {
                    size_t idx = ((size_t)z * ny + y) * nx + x;
                    st[1u * N + idx] = (float)(1.0 + h);
                    st[4u * N + idx] = (float)(1.0 - h);
                }
            }
        }
        bm_gr_info ic, ig;
        CHECK(bm_gpu_gr_bssn_f32(ctx_cpu, mbuf(bin, 0u), mbuf(bout_c, 0u),
                                 mbuf(bco_c, 0u), &bp, &ic) == BM_OK);
        CHECK(bm_gpu_gr_bssn_f32(ctx_gpu, mbuf(bin, 0u), mbuf(bout_g, 0u),
                                 mbuf(bco_g, 0u), &bp, &ig) == BM_OK);
        CHECK(max_abs_diff((const float *)bout_g.contents,
                           (const float *)bout_c.contents, 24u * N) < 1e-5);
        CHECK(max_abs_diff((const float *)bco_g.contents,
                           (const float *)bco_c.contents, 4u * N) < 1e-4);
        CHECK(fabs(ig.total_value - ic.total_value) < 1e-4);
        CHECK(fabs(ig.output_rms - ic.output_rms) < 1e-5);
    }

    // 3. 3.5PN Waveform parity (CPU == GPU == HETERO == AUTO + optional x/phase)
    {
        const uint32_t B = 128u, T = 128u;
        bm_gr_pn_waveform_params pp =
            bm_gr_pn_waveform_params_default(B, T, 4.0f);
        id<MTLBuffer> bin = make_shared(dev, B * 8u * 4u);
        id<MTLBuffer> hp_c = make_shared(dev, B * T * 4u);
        id<MTLBuffer> hc_c = make_shared(dev, B * T * 4u);
        id<MTLBuffer> hp_g = make_shared(dev, B * T * 4u);
        id<MTLBuffer> hc_g = make_shared(dev, B * T * 4u);
        id<MTLBuffer> hp_h = make_shared(dev, B * T * 4u);
        id<MTLBuffer> hc_h = make_shared(dev, B * T * 4u);
        id<MTLBuffer> xo_g = make_shared(dev, B * T * 4u);
        id<MTLBuffer> pho_g = make_shared(dev, B * T * 4u);
        float *bi = (float *)bin.contents;
        for (uint32_t b = 0u; b < B; b++) {
            bi[8u * b + 0u] = 10.0f + 15.0f * (float)rng_u01(&seed);
            bi[8u * b + 1u] = 8.0f + 12.0f * (float)rng_u01(&seed);
            bi[8u * b + 2u] = (float)(2.0 * rng_u01(&seed) - 1.0) * 0.8f;
            bi[8u * b + 3u] = (float)(2.0 * rng_u01(&seed) - 1.0) * 0.8f;
            bi[8u * b + 4u] = 200.0f;
            bi[8u * b + 5u] = (float)(rng_u01(&seed) * GR_T_PI);
            bi[8u * b + 6u] = 0.04f + 0.03f * (float)rng_u01(&seed);
            bi[8u * b + 7u] = (float)(rng_u01(&seed) * GR_T_TWO_PI);
        }
        bm_gr_info ic, ig, ih;
        CHECK(bm_gpu_gr_pn_waveform_f32(ctx_cpu, mbuf(bin, 0u), mbuf(hp_c, 0u),
                                        mbuf(hc_c, 0u), mnull(), mnull(), &pp,
                                        &ic) == BM_OK);
        CHECK(bm_gpu_gr_pn_waveform_f32(ctx_gpu, mbuf(bin, 0u), mbuf(hp_g, 0u),
                                        mbuf(hc_g, 0u), mbuf(xo_g, 0u),
                                        mbuf(pho_g, 0u), &pp, &ig) == BM_OK);
        CHECK(bm_gpu_gr_pn_waveform_f32(ctx_het, mbuf(bin, 0u), mbuf(hp_h, 0u),
                                        mbuf(hc_h, 0u), mnull(), mnull(), &pp,
                                        &ih) == BM_OK);
        CHECK(rel_l2_diff((const float *)hp_g.contents,
                          (const float *)hp_c.contents, B * T) < 1e-5);
        CHECK(rel_l2_diff((const float *)hc_g.contents,
                          (const float *)hc_c.contents, B * T) < 1e-5);
        CHECK(rel_l2_diff((const float *)hp_h.contents,
                          (const float *)hp_c.contents, B * T) < 1e-5);
        CHECK(fabs(ig.total_value - ic.total_value) /
                  (fabs(ic.total_value) + 1e-6) <
              1e-4);
        CHECK(fabs(ih.aux_value - ic.aux_value) / (ic.aux_value + 1e-6) < 1e-4);
    }

    // 4. Matched-Filter parity across ALL 3 GPU FFT tiers: N = 1024 (small), 8192 (4-way), 16384 (Bailey)
    const uint32_t mf_lens[3] = {1024u, 8192u, 16384u};
    for (int ti = 0; ti < 3; ti++) {
        const uint32_t nfft = mf_lens[ti];
        const uint32_t stride_c = (nfft >> 1u) + 1u;
        const uint32_t K = 8u;
        bm_gr_matched_filter_params mp = bm_gr_matched_filter_params_default(
            K, nfft, 16u, (nfft >> 1u) - 32u, 16u, 0.25f);
        id<MTLBuffer> bs = make_shared(dev, 2u * stride_c * 4u);
        id<MTLBuffer> bh = make_shared(dev, K * 2u * stride_c * 4u);
        id<MTLBuffer> bpsd = make_shared(dev, stride_c * 4u);
        id<MTLBuffer> btr_c = make_shared(dev, K * 4u * 4u);
        id<MTLBuffer> bpi_c = make_shared(dev, K * 4u);
        id<MTLBuffer> bts_c = make_shared(dev, K * 2u * nfft * 4u);
        id<MTLBuffer> btr_g = make_shared(dev, K * 4u * 4u);
        id<MTLBuffer> bpi_g = make_shared(dev, K * 4u);
        id<MTLBuffer> bts_g = make_shared(dev, K * 2u * nfft * 4u);
        float *ps = (float *)bpsd.contents;
        float *sf = (float *)bs.contents;
        float *hf = (float *)bh.contents;
        memset(sf, 0, 2u * stride_c * 4u);
        memset(hf, 0, K * 2u * stride_c * 4u);
        for (uint32_t m = 0u; m < stride_c; m++) {
            ps[m] = 1.0f + 0.01f * (float)m / (float)stride_c;
        }
        for (uint32_t k = 0u; k < K; k++) {
            for (uint32_t m = mp.k_min; m <= mp.k_max; m++) {
                double f = (double)m / (double)nfft;
                double amp = pow(f + 0.01, -0.8);
                double ph = (5.0 + 1.3 * (double)k) * f * 20.0;
                hf[(k * stride_c + m) * 2u + 0u] = (float)(amp * cos(ph));
                hf[(k * stride_c + m) * 2u + 1u] = (float)(amp * sin(ph));
            }
        }
        uint32_t j_inj = nfft / 3u + 19u;
        for (uint32_t m = mp.k_min; m <= mp.k_max; m++) {
            double hr = (double)hf[(3u * stride_c + m) * 2u + 0u];
            double hi = (double)hf[(3u * stride_c + m) * 2u + 1u];
            double ang = 0.5 - GR_T_TWO_PI * (double)(m * j_inj) / (double)nfft;
            double ca = cos(ang), sa = sin(ang);
            sf[2u * m + 0u] = (float)(hr * ca - hi * sa);
            sf[2u * m + 1u] = (float)(hr * sa + hi * ca);
        }
        bm_gr_info ic, ig;
        CHECK(bm_gpu_gr_matched_filter_f32(
                  ctx_cpu, mbuf(bs, 0u), mbuf(bh, 0u), mbuf(bpsd, 0u),
                  mbuf(btr_c, 0u), mbuf(bpi_c, 0u), mbuf(bts_c, 0u), &mp,
                  &ic) == BM_OK);
        CHECK(bm_gpu_gr_matched_filter_f32(
                  ctx_gpu, mbuf(bs, 0u), mbuf(bh, 0u), mbuf(bpsd, 0u),
                  mbuf(btr_g, 0u), mbuf(bpi_g, 0u), mbuf(bts_g, 0u), &mp,
                  &ig) == BM_OK);
        CHECK(rel_l2_diff((const float *)bts_g.contents,
                          (const float *)bts_c.contents, K * 2u * nfft) < 1e-5);
        CHECK(rel_l2_diff((const float *)btr_g.contents,
                          (const float *)btr_c.contents, K * 4u) < 1e-4);
        CHECK(((const uint32_t *)bpi_g.contents)[3] == j_inj);
        CHECK(((const float *)btr_g.contents)[4u * 3u + 3u] < 1e-4f);
        CHECK(fabs(ig.total_value - ic.total_value) / (ic.total_value + 1e-6) <
              1e-4);
    }

    // 5. TOV parity (CPU == GPU == HETERO, polytrope + incompressible)
    {
        const uint32_t ns = 256u;
        bm_gr_tov_params tp =
            bm_gr_tov_params_default(ns, 512u, 0.04f, 100.0f, 2.0f);
        id<MTLBuffer> bin = make_shared(dev, ns * 4u);
        id<MTLBuffer> bo_c = make_shared(dev, ns * 8u * 4u);
        id<MTLBuffer> bo_g = make_shared(dev, ns * 8u * 4u);
        id<MTLBuffer> bo_h = make_shared(dev, ns * 8u * 4u);
        float *rh = (float *)bin.contents;
        for (uint32_t i = 0u; i < ns; i++) {
            rh[i] = 2e-4f + 3e-3f * (float)i / (float)ns;
        }
        bm_gr_info ic, ig, ih;
        CHECK(bm_gpu_gr_tov_f32(ctx_cpu, mbuf(bin, 0u), mbuf(bo_c, 0u), &tp,
                                &ic) == BM_OK);
        CHECK(bm_gpu_gr_tov_f32(ctx_gpu, mbuf(bin, 0u), mbuf(bo_g, 0u), &tp,
                                &ig) == BM_OK);
        CHECK(bm_gpu_gr_tov_f32(ctx_het, mbuf(bin, 0u), mbuf(bo_h, 0u), &tp,
                                &ih) == BM_OK);
        CHECK(rel_l2_diff((const float *)bo_g.contents,
                          (const float *)bo_c.contents, ns * 8u) < 2e-5);
        CHECK(rel_l2_diff((const float *)bo_h.contents,
                          (const float *)bo_c.contents, ns * 8u) < 2e-5);
        CHECK(fabs(ig.total_value - ic.total_value) / ic.total_value < 1e-4);
        CHECK(fabs(ih.aux_value - ic.aux_value) / ic.aux_value < 1e-4);
    }

    // 6. Valencia GRHD 2D curved + W=50 C2P GPU parity
    {
        const uint32_t nx = 32u, ny = 32u;
        const size_t N = (size_t)nx * ny;
        const double gam = 5.0 / 3.0;
        bm_gr_hydro_params hp = bm_gr_hydro_params_default(
            nx, ny, 8u, 1.0f / 32.0f, 0.2f / 32.0f, (float)gam);
        hp.bc = BM_GR_HYDRO_BC_PERIODIC;
        id<MTLBuffer> bcin = make_shared(dev, 4u * N * 4u);
        id<MTLBuffer> bmet = make_shared(dev, 2u * N * 4u);
        id<MTLBuffer> bco_c = make_shared(dev, 4u * N * 4u);
        id<MTLBuffer> bpo_c = make_shared(dev, 5u * N * 4u);
        id<MTLBuffer> bco_g = make_shared(dev, 4u * N * 4u);
        id<MTLBuffer> bpo_g = make_shared(dev, 5u * N * 4u);
        float *ci = (float *)bcin.contents;
        float *mt = (float *)bmet.contents;
        for (uint32_t y = 0u; y < ny; y++) {
            for (uint32_t x = 0u; x < nx; x++) {
                size_t idx = (size_t)y * nx + x;
                double sx = sin(GR_T_TWO_PI * (double)x / (double)nx);
                double cy = cos(GR_T_TWO_PI * (double)y / (double)ny);
                double alp = 1.0 - 0.05 * sx;
                double psi4 = 1.0 + 0.04 * cy;
                mt[idx] = (float)alp;
                mt[N + idx] = (float)psi4;
                prim_to_cons_one(1.2 + 0.3 * sx, 0.25 * cy, -0.2 * sx,
                                 0.8 + 0.2 * cy, psi4, gam, &ci[0u * N + idx],
                                 &ci[1u * N + idx], &ci[2u * N + idx],
                                 &ci[3u * N + idx]);
            }
        }
        bm_gr_info ic, ig;
        CHECK(bm_gpu_gr_hydro_f32(ctx_cpu, mbuf(bcin, 0u), mbuf(bmet, 0u),
                                  mbuf(bco_c, 0u), mbuf(bpo_c, 0u), &hp,
                                  &ic) == BM_OK);
        CHECK(bm_gpu_gr_hydro_f32(ctx_gpu, mbuf(bcin, 0u), mbuf(bmet, 0u),
                                  mbuf(bco_g, 0u), mbuf(bpo_g, 0u), &hp,
                                  &ig) == BM_OK);
        CHECK(rel_l2_diff((const float *)bco_g.contents,
                          (const float *)bco_c.contents, 4u * N) < 1e-5);
        CHECK(rel_l2_diff((const float *)bpo_g.contents,
                          (const float *)bpo_c.contents, 5u * N) < 1e-5);
        CHECK(fabs(ig.total_value - ic.total_value) / ic.total_value < 1e-4);

        // GPU C2P W = 50 exact invertibility
        bm_gr_hydro_params h50 =
            bm_gr_hydro_params_default(4u, 1u, 0u, 0.1f, 0.01f, (float)gam);
        h50.op = BM_GR_HYDRO_C2P_ONLY;
        id<MTLBuffer> c50 = make_shared(dev, 16u * 4u);
        id<MTLBuffer> co50 = make_shared(dev, 16u * 4u);
        id<MTLBuffer> po50 = make_shared(dev, 20u * 4u);
        float *c5 = (float *)c50.contents;
        const double ws[4] = {2.0, 10.0, 30.0, 50.0};
        for (int i = 0; i < 4; i++) {
            double v = sqrt(1.0 - 1.0 / (ws[i] * ws[i]));
            prim_to_cons_one(1.0, v, 0.0, 1.0, 1.0, gam, &c5[0 + i], &c5[4 + i],
                             &c5[8 + i], &c5[12 + i]);
        }
        CHECK(bm_gpu_gr_hydro_f32(ctx_gpu, mbuf(c50, 0u), mnull(),
                                  mbuf(co50, 0u), mbuf(po50, 0u), &h50,
                                  NULL) == BM_OK);
        const float *po = (const float *)po50.contents;
        CHECK(fabs((double)po[16 + 3] - 50.0) / 50.0 < 2e-4);
        id<MTLBuffer> poc50 = make_shared(dev, 20u * 4u);
        CHECK(bm_gpu_gr_hydro_f32(ctx_cpu, mbuf(c50, 0u), mnull(),
                                  mbuf(co50, 0u), mbuf(poc50, 0u), &h50,
                                  NULL) == BM_OK);
        CHECK(rel_l2_diff(po, (const float *)poc50.contents, 20u) < 1e-6);
    }

    bm_gpu_gr_free(ctx_gpu);
    bm_gpu_gr_free(ctx_het);
    bm_gpu_gr_free(ctx_auto);
    bm_gpu_gr_free(ctx_cpu);
}

// AUTO must reach the CPU arm on the shapes below the cut and a command-buffer
// arm above it. bm_gr_info.gpu_ns stays 0.0 when no command buffer ran, so the
// route is asserted on that rather than on wall time; the CPU-route output is
// then memcmp'd against the explicit BM_GR_CPU engine, which is the same
// function on the same input. Shapes here are held-out (not the ones the cut
// points were fitted on); see reports/10wh/10wh-aerogr.md.
static void test_hw_auto_routes(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    printf("[gr_hw] AUTO route: CPU arm below the cut, GPU/HETERO above...\n");
    bm_gpu_gr *g_auto = NULL, *g_cpu = NULL, *g_gpu = NULL;
    char msg[256] = "";
    CHECK(bm_gpu_gr_create((__bridge void *)dev, (__bridge void *)q, BM_GR_AUTO,
                           &g_auto, msg, sizeof msg) == BM_OK);
    CHECK(bm_gpu_gr_create((__bridge void *)dev, (__bridge void *)q, BM_GR_CPU,
                           &g_cpu, msg, sizeof msg) == BM_OK);
    CHECK(bm_gpu_gr_create((__bridge void *)dev, (__bridge void *)q, BM_GR_GPU,
                           &g_gpu, msg, sizeof msg) == BM_OK);
    if (!g_auto || !g_cpu || !g_gpu) return;
    uint64_t sd = 9137ull;

    // 1. matched_filter: CPU while K <= 8, or while the FFT is <= 512 points
    //    and K <= 256. Small (2, 256) is CPU; large (256, 4096) is GPU.
    for (int tag = 0; tag < 2; tag++) {
        const int small = (tag == 0);
        const uint32_t K = small ? 2u : 256u, nfft = small ? 256u : 4096u;
        const uint32_t half = (nfft >> 1u) + 1u;
        bm_gr_matched_filter_params mp = bm_gr_matched_filter_params_default(
            K, nfft, 2u, (nfft >> 1u) - 2u, 8u, 1.0f);
        id<MTLBuffer> bs = make_shared(dev, (size_t)half * 8u);
        id<MTLBuffer> bh = make_shared(dev, (size_t)K * half * 8u);
        id<MTLBuffer> bp = make_shared(dev, (size_t)half * 4u);
        id<MTLBuffer> btr = make_shared(dev, (size_t)K * 16u);
        id<MTLBuffer> bpi = make_shared(dev, (size_t)K * 4u);
        id<MTLBuffer> ctr = make_shared(dev, (size_t)K * 16u);
        id<MTLBuffer> cpi = make_shared(dev, (size_t)K * 4u);
        float *sp = (float *)bs.contents, *hp = (float *)bh.contents;
        float *pp = (float *)bp.contents;
        for (uint32_t m = 0u; m < half; m++) {
            sp[2u * m] = (float)(rng_u01(&sd) - 0.5);
            sp[2u * m + 1u] = (float)(rng_u01(&sd) - 0.5);
            pp[m] = 1.0f + 0.5f * (float)rng_u01(&sd);
        }
        for (size_t i = 0u; i < (size_t)K * half * 2u; i++) {
            hp[i] = (float)(rng_u01(&sd) - 0.5);
        }
        bm_gr_info ia;
        memset(&ia, 0, sizeof ia);
        CHECK(bm_gpu_gr_matched_filter_f32(g_auto, mbuf(bs, 0u), mbuf(bh, 0u),
                                           mbuf(bp, 0u), mbuf(btr, 0u),
                                           mbuf(bpi, 0u), mnull(), &mp,
                                           &ia) == BM_OK);
        if (small) {
            CHECK(bm_gpu_gr_matched_filter_f32(
                      g_cpu, mbuf(bs, 0u), mbuf(bh, 0u), mbuf(bp, 0u),
                      mbuf(ctr, 0u), mbuf(cpi, 0u), mnull(), &mp,
                      NULL) == BM_OK);
            CHECK(ia.gpu_ns == 0.0 && ia.gpu_items == 0u && ia.cpu_items == K);
            CHECK(memcmp(btr.contents, ctr.contents, (size_t)K * 16u) == 0);
            CHECK(memcmp(bpi.contents, cpi.contents, (size_t)K * 4u) == 0);
        } else {
            CHECK(ia.gpu_ns > 0.0);
        }
    }

    // 2. TOV: CPU while n_stars <= 128. (4, 512) is CPU, (1024, 512) is not.
    for (int tag = 0; tag < 2; tag++) {
        const int small = (tag == 0);
        const uint32_t N = small ? 4u : 1024u;
        bm_gr_tov_params tp =
            bm_gr_tov_params_default(N, 512u, 0.04f, 100.0f, 2.0f);
        id<MTLBuffer> bin = make_shared(dev, (size_t)N * 4u);
        id<MTLBuffer> bo = make_shared(dev, (size_t)N * 32u);
        id<MTLBuffer> co = make_shared(dev, (size_t)N * 32u);
        float *rh = (float *)bin.contents;
        for (uint32_t i = 0u; i < N; i++) {
            rh[i] = 2e-4f + 3e-3f * (float)(i % 64u) / 64.0f;
        }
        bm_gr_info ia;
        memset(&ia, 0, sizeof ia);
        CHECK(bm_gpu_gr_tov_f32(g_auto, mbuf(bin, 0u), mbuf(bo, 0u), &tp,
                                &ia) == BM_OK);
        if (small) {
            CHECK(bm_gpu_gr_tov_f32(g_cpu, mbuf(bin, 0u), mbuf(co, 0u), &tp,
                                    NULL) == BM_OK);
            CHECK(ia.gpu_ns == 0.0 && ia.gpu_items == 0u && ia.cpu_items == N);
            CHECK(memcmp(bo.contents, co.contents, (size_t)N * 32u) == 0);
        } else {
            CHECK(ia.gpu_ns > 0.0);
        }
    }

    // 3. PN waveform: CPU while n_templates <= 16. (1, 256) is CPU,
    //    (256, 1024) is not.
    for (int tag = 0; tag < 2; tag++) {
        const int small = (tag == 0);
        const uint32_t B = small ? 1u : 256u, T = small ? 256u : 1024u;
        bm_gr_pn_waveform_params pp =
            bm_gr_pn_waveform_params_default(B, T, 1.0f / 1024.0f);
        id<MTLBuffer> bin = make_shared(dev, (size_t)B * 32u);
        id<MTLBuffer> hp = make_shared(dev, (size_t)B * T * 4u);
        id<MTLBuffer> hc = make_shared(dev, (size_t)B * T * 4u);
        id<MTLBuffer> cp = make_shared(dev, (size_t)B * T * 4u);
        id<MTLBuffer> cc = make_shared(dev, (size_t)B * T * 4u);
        float *bi = (float *)bin.contents;
        for (uint32_t b = 0u; b < B; b++) {
            bi[8u * b + 0u] = 10.0f + 15.0f * (float)rng_u01(&sd);
            bi[8u * b + 1u] = 8.0f + 12.0f * (float)rng_u01(&sd);
            bi[8u * b + 2u] = 0.0f;
            bi[8u * b + 3u] = 0.0f;
            bi[8u * b + 4u] = 200.0f;
            bi[8u * b + 5u] = 0.3f;
            bi[8u * b + 6u] = 0.1f;
            bi[8u * b + 7u] = 0.0f;
        }
        bm_gr_info ia;
        memset(&ia, 0, sizeof ia);
        CHECK(bm_gpu_gr_pn_waveform_f32(g_auto, mbuf(bin, 0u), mbuf(hp, 0u),
                                        mbuf(hc, 0u), mnull(), mnull(), &pp,
                                        &ia) == BM_OK);
        if (small) {
            CHECK(bm_gpu_gr_pn_waveform_f32(g_cpu, mbuf(bin, 0u), mbuf(cp, 0u),
                                            mbuf(cc, 0u), mnull(), mnull(),
                                            &pp, NULL) == BM_OK);
            CHECK(ia.gpu_ns == 0.0 && ia.gpu_items == 0u && ia.cpu_items == B);
            CHECK(memcmp(hp.contents, cp.contents, (size_t)B * T * 4u) == 0);
            CHECK(memcmp(hc.contents, cc.contents, (size_t)B * T * 4u) == 0);
        } else {
            CHECK(ia.gpu_ns > 0.0);
        }
    }

    // 4. Kerr ray: CPU while n_rays <= 1024. (32, 200) and (1024, 4096) are
    //    CPU, (16384, 200) is not. The middle case is there because n_steps
    //    raises both engines together: 1024 rays with 20x the steps still
    //    belongs to the CPU.
    for (int tag = 0; tag < 3; tag++) {
        const uint32_t nr = tag == 0 ? 32u : (tag == 1 ? 1024u : 16384u);
        bm_gr_kerr_ray_params kp =
            bm_gr_kerr_ray_params_default(nr, tag == 1 ? 4096u : 200u, 1.0f, 0.9f,
                                          100.0f, 1.4f);
        kp.r_disk_in = 0.0f;
        kp.r_disk_out = 30.0f;
        id<MTLBuffer> bin = make_shared(dev, (size_t)nr * 8u);
        id<MTLBuffer> bo = make_shared(dev, (size_t)nr * 32u);
        id<MTLBuffer> bs = make_shared(dev, (size_t)nr * 4u);
        id<MTLBuffer> co = make_shared(dev, (size_t)nr * 32u);
        id<MTLBuffer> cs = make_shared(dev, (size_t)nr * 4u);
        float *ri = (float *)bin.contents;
        for (uint32_t i = 0u; i < nr; i++) {
            ri[2u * i] = (float)((rng_u01(&sd) - 0.5) * 20.0);
            ri[2u * i + 1u] = (float)((rng_u01(&sd) - 0.5) * 20.0);
        }
        bm_gr_info ia;
        memset(&ia, 0, sizeof ia);
        CHECK(bm_gpu_gr_kerr_ray_f32(g_auto, mbuf(bin, 0u), mbuf(bo, 0u),
                                     mbuf(bs, 0u), &kp, &ia) == BM_OK);
        if (tag < 2) {
            CHECK(bm_gpu_gr_kerr_ray_f32(g_cpu, mbuf(bin, 0u), mbuf(co, 0u),
                                         mbuf(cs, 0u), &kp, NULL) == BM_OK);
            CHECK(ia.gpu_ns == 0.0 && ia.gpu_items == 0u && ia.cpu_items == nr);
            CHECK(memcmp(bo.contents, co.contents, (size_t)nr * 32u) == 0);
            CHECK(memcmp(bs.contents, cs.contents, (size_t)nr * 4u) == 0);
        } else {
            CHECK(ia.gpu_ns > 0.0);
            (void)g_gpu;
        }
    }

    bm_gpu_gr_free(g_auto);
    bm_gpu_gr_free(g_cpu);
    bm_gpu_gr_free(g_gpu);
}

static void test_hw_private_and_errors(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    bm_gpu_gr *ctx_gpu = NULL, *ctx_het = NULL, *ctx_auto = NULL,
              *ctx_cpu = NULL;
    char msg[256] = "";
    CHECK(bm_gpu_gr_create((__bridge void *)dev, (__bridge void *)q, BM_GR_GPU,
                           &ctx_gpu, msg, sizeof msg) == BM_OK);
    CHECK(bm_gpu_gr_create((__bridge void *)dev, (__bridge void *)q,
                           BM_GR_HETERO, &ctx_het, msg, sizeof msg) == BM_OK);
    CHECK(bm_gpu_gr_create((__bridge void *)dev, (__bridge void *)q, BM_GR_AUTO,
                           &ctx_auto, msg, sizeof msg) == BM_OK);
    CHECK(bm_gpu_gr_create((__bridge void *)dev, (__bridge void *)q, BM_GR_CPU,
                           &ctx_cpu, msg, sizeof msg) == BM_OK);

    // 4-mode MTLStorageModePrivate matrix on TOV
    float star_host[16];
    for (int i = 0; i < 16; i++) star_host[i] = 1e-3f + 1e-4f * (float)i;
    id<MTLBuffer> sh_in = make_shared(dev, 16u * 4u);
    memcpy(sh_in.contents, star_host, sizeof star_host);
    id<MTLBuffer> sh_out = make_shared(dev, 16u * 8u * 4u);
    id<MTLBuffer> pr_in = make_private_from(dev, q, star_host, sizeof star_host);
    id<MTLBuffer> pr_out = make_private_from(dev, q, NULL, 16u * 8u * 4u);

    bm_gr_tov_params tp =
        bm_gr_tov_params_default(16u, 256u, 0.05f, 100.0f, 2.0f);
    CHECK(bm_gpu_gr_tov_f32(ctx_cpu, mbuf(pr_in, 0u), mbuf(sh_out, 0u), &tp,
                            NULL) == BM_ERR_ARG);
    CHECK(bm_gpu_gr_tov_f32(ctx_het, mbuf(sh_in, 0u), mbuf(pr_out, 0u), &tp,
                            NULL) == BM_ERR_ARG);
    CHECK(bm_gpu_gr_tov_f32(ctx_gpu, mbuf(pr_in, 0u), mbuf(pr_out, 0u), &tp,
                            NULL) == BM_OK);
    CHECK(bm_gpu_gr_tov_f32(ctx_auto, mbuf(pr_in, 0u), mbuf(pr_out, 0u), &tp,
                            NULL) == BM_OK);
    float priv_res[128], cpu_res[128];
    read_private_to(dev, q, pr_out, priv_res, sizeof priv_res);
    CHECK(bm_cpu_gr_tov_f32(star_host, cpu_res, &tp, NULL) == BM_OK);
    CHECK(rel_l2_diff(priv_res, cpu_res, 128u) < 2e-5);

    // Undersized optional output rejected BEFORE eff == BM_GR_CPU
    id<MTLBuffer> tiny_opt =
        [dev newBufferWithLength:4u options:MTLResourceStorageModeShared];
    bm_gr_kerr_ray_params kp =
        bm_gr_kerr_ray_params_default(16u, 32u, 1.0f, 0.5f, 30.0f, 1.2f);
    id<MTLBuffer> kr_in = make_shared(dev, 16u * 2u * 4u);
    id<MTLBuffer> kr_out = make_shared(dev, 16u * 8u * 4u);
    memset(kr_in.contents, 0, 16u * 2u * 4u);
    CHECK(bm_gpu_gr_kerr_ray_f32(ctx_cpu, mbuf(kr_in, 0u), mbuf(kr_out, 0u),
                                 mbuf(tiny_opt, 0u), &kp, NULL) == BM_ERR_ARG);

    // Private-buffer NONFINITE > RANGE on GPU
    float bad_stars[16];
    for (int i = 0; i < 16; i++) bad_stars[i] = 1e-3f;
    bad_stars[2] = -1.0f;
    bad_stars[9] = NAN;
    id<MTLBuffer> pr_bad = make_private_from(dev, q, bad_stars, sizeof bad_stars);
    CHECK(bm_gpu_gr_tov_f32(ctx_gpu, mbuf(pr_bad, 0u), mbuf(pr_out, 0u), &tp,
                            NULL) == BM_ERR_NONFINITE);
    bad_stars[9] = 1e-3f;
    pr_bad = make_private_from(dev, q, bad_stars, sizeof bad_stars);
    CHECK(bm_gpu_gr_tov_f32(ctx_gpu, mbuf(pr_bad, 0u), mbuf(pr_out, 0u), &tp,
                            NULL) == BM_ERR_RANGE);

    // Single-thread NaN inside multi-simdgroup GPU kernels (must NOT deadlock!)
    // 1. PN waveform (32T)
    bm_gr_pn_waveform_params pp =
        bm_gr_pn_waveform_params_default(32u, 32u, 2.0f);
    id<MTLBuffer> pbin = make_shared(dev, 32u * 8u * 4u);
    id<MTLBuffer> php = make_shared(dev, 32u * 32u * 4u);
    id<MTLBuffer> phc = make_shared(dev, 32u * 32u * 4u);
    float *pb = (float *)pbin.contents;
    for (int i = 0; i < 32; i++) {
        pb[8 * i + 0] = 10.0f; pb[8 * i + 1] = 10.0f;
        pb[8 * i + 2] = 0.0f;  pb[8 * i + 3] = 0.0f;
        pb[8 * i + 4] = 100.0f; pb[8 * i + 5] = 0.5f;
        pb[8 * i + 6] = 0.05f; pb[8 * i + 7] = 0.0f;
    }
    pb[8 * 17 + 6] = NAN;
    CHECK(bm_gpu_gr_pn_waveform_f32(ctx_gpu, mbuf(pbin, 0u), mbuf(php, 0u),
                                    mbuf(phc, 0u), mnull(), mnull(), &pp,
                                    NULL) == BM_ERR_NONFINITE);

    // 2. Matched filter (256T) single-element NaN + bad psd -> NONFINITE wins, zero deadlock
    bm_gr_matched_filter_params mp =
        bm_gr_matched_filter_params_default(2u, 512u, 4u, 200u, 8u, 1.0f);
    uint32_t sc = 257u;
    id<MTLBuffer> ms = make_shared(dev, 2u * sc * 4u);
    id<MTLBuffer> mh = make_shared(dev, 2u * 2u * sc * 4u);
    id<MTLBuffer> mpsd = make_shared(dev, sc * 4u);
    id<MTLBuffer> mtr = make_shared(dev, 2u * 4u * 4u);
    id<MTLBuffer> mpi = make_shared(dev, 2u * 4u);
    memset(ms.contents, 0, 2u * sc * 4u);
    memset(mh.contents, 0, 2u * 2u * sc * 4u);
    for (uint32_t m = 0u; m < sc; m++) ((float *)mpsd.contents)[m] = 1.0f;
    ((float *)mpsd.contents)[10] = -1.0f;
    ((float *)mh.contents)[2u * sc + 55u] = NAN;
    CHECK(bm_gpu_gr_matched_filter_f32(ctx_gpu, mbuf(ms, 0u), mbuf(mh, 0u),
                                       mbuf(mpsd, 0u), mbuf(mtr, 0u),
                                       mbuf(mpi, 0u), mnull(), &mp,
                                       NULL) == BM_ERR_NONFINITE);

    bm_gpu_gr_free(ctx_gpu);
    bm_gpu_gr_free(ctx_het);
    bm_gpu_gr_free(ctx_auto);
    bm_gpu_gr_free(ctx_cpu);
}

static void test_hw_single_cb_canaries(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    bm_gpu_gr *ctx = NULL;
    char msg[256] = "";
    CHECK(bm_gpu_gr_create((__bridge void *)dev, (__bridge void *)q, BM_GR_GPU,
                           &ctx, msg, sizeof msg) == BM_OK);
    if (!ctx) return;

    const size_t off4 = 4u;
    const size_t tail = 64u;
    const size_t sum_b = BM_GR_SUMMARY_WORDS * 4u;

    // Prepare all 6 pillars' inputs & canary-guarded outputs at off4 = 4u
    // 1. Kerr ray
    bm_gr_kerr_ray_params kp =
        bm_gr_kerr_ray_params_default(32u, 64u, 1.0f, 0.7f, 30.0f, 1.2f);
    id<MTLBuffer> k_in = make_canary_buf(dev, off4, 32u * 2u * 4u, tail);
    id<MTLBuffer> k_out = make_canary_buf(dev, off4, 32u * 8u * 4u, tail);
    id<MTLBuffer> k_st = make_canary_buf(dev, off4, 32u * 4u, tail);
    id<MTLBuffer> k_sum = make_canary_buf(dev, off4, sum_b, tail);
    float *kf = (float *)((uint8_t *)k_in.contents + off4);
    for (int i = 0; i < 32; i++) {
        kf[2 * i] = -8.0f + 0.5f * (float)i;
        kf[2 * i + 1] = 2.0f;
    }

    // 2. BSSN
    bm_gr_bssn_params bp =
        bm_gr_bssn_params_default(8u, 8u, 8u, 2u, 0.25f, 0.02f);
    size_t bn = 512u;
    id<MTLBuffer> b_in = make_canary_buf(dev, off4, 24u * bn * 4u, tail);
    id<MTLBuffer> b_out = make_canary_buf(dev, off4, 24u * bn * 4u, tail);
    id<MTLBuffer> b_co = make_canary_buf(dev, off4, 4u * bn * 4u, tail);
    id<MTLBuffer> b_sum = make_canary_buf(dev, off4, sum_b, tail);
    init_flat_bssn((float *)((uint8_t *)b_in.contents + off4), bn);

    // 3. PN waveform
    bm_gr_pn_waveform_params pp =
        bm_gr_pn_waveform_params_default(32u, 64u, 2.0f);
    id<MTLBuffer> pn_in = make_canary_buf(dev, off4, 32u * 8u * 4u, tail);
    id<MTLBuffer> pn_hp = make_canary_buf(dev, off4, 32u * 64u * 4u, tail);
    id<MTLBuffer> pn_hc = make_canary_buf(dev, off4, 32u * 64u * 4u, tail);
    id<MTLBuffer> pn_x = make_canary_buf(dev, off4, 32u * 64u * 4u, tail);
    id<MTLBuffer> pn_ph = make_canary_buf(dev, off4, 32u * 64u * 4u, tail);
    id<MTLBuffer> pn_sum = make_canary_buf(dev, off4, sum_b, tail);
    float *pnf = (float *)((uint8_t *)pn_in.contents + off4);
    for (int i = 0; i < 32; i++) {
        pnf[8 * i + 0] = 10.0f; pnf[8 * i + 1] = 10.0f;
        pnf[8 * i + 2] = 0.2f;  pnf[8 * i + 3] = -0.1f;
        pnf[8 * i + 4] = 100.0f; pnf[8 * i + 5] = 0.7f;
        pnf[8 * i + 6] = 0.05f; pnf[8 * i + 7] = 0.0f;
    }

    // 4. Matched filter
    bm_gr_matched_filter_params mp =
        bm_gr_matched_filter_params_default(4u, 256u, 4u, 120u, 8u, 0.5f);
    size_t msc = 129u;
    id<MTLBuffer> m_s = make_canary_buf(dev, off4, 2u * msc * 4u, tail);
    id<MTLBuffer> m_h = make_canary_buf(dev, off4, 4u * 2u * msc * 4u, tail);
    id<MTLBuffer> m_psd = make_canary_buf(dev, off4, msc * 4u, tail);
    id<MTLBuffer> m_tr = make_canary_buf(dev, off4, 4u * 4u * 4u, tail);
    id<MTLBuffer> m_pi = make_canary_buf(dev, off4, 4u * 4u, tail);
    id<MTLBuffer> m_ts = make_canary_buf(dev, off4, 4u * 2u * 256u * 4u, tail);
    id<MTLBuffer> m_sum = make_canary_buf(dev, off4, sum_b, tail);
    memset((uint8_t *)m_s.contents + off4, 0, 2u * msc * 4u);
    memset((uint8_t *)m_h.contents + off4, 0, 4u * 2u * msc * 4u);
    float *mps = (float *)((uint8_t *)m_psd.contents + off4);
    float *msf = (float *)((uint8_t *)m_s.contents + off4);
    float *mhf = (float *)((uint8_t *)m_h.contents + off4);
    for (size_t i = 0u; i < msc; i++) mps[i] = 1.0f;
    for (uint32_t k = 0u; k < 4u; k++) {
        for (uint32_t m = 4u; m <= 120u; m++) {
            mhf[(k * msc + m) * 2u] = 1.0f / (float)m;
            if (k == 0u) msf[2u * m] = 1.0f / (float)m;
        }
    }

    // 5. TOV
    bm_gr_tov_params tp =
        bm_gr_tov_params_default(16u, 256u, 0.06f, 100.0f, 2.0f);
    id<MTLBuffer> t_in = make_canary_buf(dev, off4, 16u * 4u, tail);
    id<MTLBuffer> t_out = make_canary_buf(dev, off4, 16u * 8u * 4u, tail);
    id<MTLBuffer> t_sum = make_canary_buf(dev, off4, sum_b, tail);
    float *tf = (float *)((uint8_t *)t_in.contents + off4);
    for (int i = 0; i < 16; i++) tf[i] = 1e-3f + 5e-5f * (float)i;

    // 6. Hydro
    bm_gr_hydro_params hp =
        bm_gr_hydro_params_default(16u, 16u, 4u, 0.1f, 0.02f, 5.0f / 3.0f);
    hp.bc = BM_GR_HYDRO_BC_PERIODIC;
    size_t hn = 256u;
    id<MTLBuffer> h_in = make_canary_buf(dev, off4, 4u * hn * 4u, tail);
    id<MTLBuffer> h_co = make_canary_buf(dev, off4, 4u * hn * 4u, tail);
    id<MTLBuffer> h_po = make_canary_buf(dev, off4, 5u * hn * 4u, tail);
    id<MTLBuffer> h_sum = make_canary_buf(dev, off4, sum_b, tail);
    float *hcf = (float *)((uint8_t *)h_in.contents + off4);
    for (size_t i = 0u; i < hn; i++) {
        prim_to_cons_one(1.0, 0.1, 0.0, 0.5, 1.0, 5.0 / 3.0, &hcf[0 * hn + i],
                         &hcf[1 * hn + i], &hcf[2 * hn + i], &hcf[3 * hn + i]);
    }

    // Encode ALL SIX into ONE single MTLCommandBuffer!
    id<MTLCommandBuffer> cb = [q commandBuffer];
    CHECK(bm_gpu_gr_kerr_ray_f32_encode(ctx, (__bridge void *)cb,
                                        mbuf(k_in, off4), mbuf(k_out, off4),
                                        mbuf(k_st, off4), mbuf(k_sum, off4),
                                        &kp) == BM_OK);
    CHECK(bm_gpu_gr_bssn_f32_encode(ctx, (__bridge void *)cb, mbuf(b_in, off4),
                                    mbuf(b_out, off4), mbuf(b_co, off4),
                                    mbuf(b_sum, off4), &bp) == BM_OK);
    CHECK(bm_gpu_gr_pn_waveform_f32_encode(
              ctx, (__bridge void *)cb, mbuf(pn_in, off4), mbuf(pn_hp, off4),
              mbuf(pn_hc, off4), mbuf(pn_x, off4), mbuf(pn_ph, off4),
              mbuf(pn_sum, off4), &pp) == BM_OK);
    CHECK(bm_gpu_gr_matched_filter_f32_encode(
              ctx, (__bridge void *)cb, mbuf(m_s, off4), mbuf(m_h, off4),
              mbuf(m_psd, off4), mbuf(m_tr, off4), mbuf(m_pi, off4),
              mbuf(m_ts, off4), mbuf(m_sum, off4), &mp) == BM_OK);
    CHECK(bm_gpu_gr_tov_f32_encode(ctx, (__bridge void *)cb, mbuf(t_in, off4),
                                   mbuf(t_out, off4), mbuf(t_sum, off4),
                                   &tp) == BM_OK);
    CHECK(bm_gpu_gr_hydro_f32_encode(ctx, (__bridge void *)cb, mbuf(h_in, off4),
                                     mnull(), mbuf(h_co, off4),
                                     mbuf(h_po, off4), mbuf(h_sum, off4),
                                     &hp) == BM_OK);
    // Pre-encoder atomicity: failing encode with invalid params does NOT corrupt cb
    bm_gr_tov_params bad_tp = tp;
    bad_tp.dr = -1.0f;
    CHECK(bm_gpu_gr_tov_f32_encode(ctx, (__bridge void *)cb, mbuf(t_in, off4),
                                   mbuf(t_out, off4), mnull(),
                                   &bad_tp) == BM_ERR_RANGE);
    [cb commit];
    [cb waitUntilCompleted];
    CHECK(cb.status == MTLCommandBufferStatusCompleted);

    // Verify ZERO canary corruption across all 19 output & summary buffers!
    CHECK(check_canaries(k_out, off4, 32u * 8u * 4u, tail));
    CHECK(check_canaries(k_st, off4, 32u * 4u, tail));
    CHECK(check_canaries(k_sum, off4, sum_b, tail));
    CHECK(check_canaries(b_out, off4, 24u * bn * 4u, tail));
    CHECK(check_canaries(b_co, off4, 4u * bn * 4u, tail));
    CHECK(check_canaries(b_sum, off4, sum_b, tail));
    CHECK(check_canaries(pn_hp, off4, 32u * 64u * 4u, tail));
    CHECK(check_canaries(pn_hc, off4, 32u * 64u * 4u, tail));
    CHECK(check_canaries(pn_x, off4, 32u * 64u * 4u, tail));
    CHECK(check_canaries(pn_ph, off4, 32u * 64u * 4u, tail));
    CHECK(check_canaries(pn_sum, off4, sum_b, tail));
    CHECK(check_canaries(m_tr, off4, 4u * 4u * 4u, tail));
    CHECK(check_canaries(m_pi, off4, 4u * 4u, tail));
    CHECK(check_canaries(m_ts, off4, 4u * 2u * 256u * 4u, tail));
    CHECK(check_canaries(m_sum, off4, sum_b, tail));
    CHECK(check_canaries(t_out, off4, 16u * 8u * 4u, tail));
    CHECK(check_canaries(t_sum, off4, sum_b, tail));
    CHECK(check_canaries(h_co, off4, 4u * hn * 4u, tail));
    CHECK(check_canaries(h_po, off4, 5u * hn * 4u, tail));
    CHECK(check_canaries(h_sum, off4, sum_b, tail));

    // Verify all 6 summary status codes == 0.0f
    const float *s_k = (const float *)((uint8_t *)k_sum.contents + off4);
    const float *s_b = (const float *)((uint8_t *)b_sum.contents + off4);
    const float *s_p = (const float *)((uint8_t *)pn_sum.contents + off4);
    const float *s_m = (const float *)((uint8_t *)m_sum.contents + off4);
    const float *s_t = (const float *)((uint8_t *)t_sum.contents + off4);
    const float *s_h = (const float *)((uint8_t *)h_sum.contents + off4);
    CHECK(s_k[3] == 0.0f && s_b[3] == 0.0f && s_p[3] == 0.0f);
    CHECK(s_m[3] == 0.0f && s_t[3] == 0.0f && s_h[3] == 0.0f);

    // 10 concurrent in-flight CBs exercising scratch pool recycling without addCompletedHandler
    id<MTLCommandBuffer> cbs[10];
    id<MTLBuffer> outs[10];
    for (int i = 0; i < 10; i++) {
        outs[i] = make_shared(dev, 16u * 8u * 4u);
        cbs[i] = [q commandBuffer];
        CHECK(bm_gpu_gr_tov_f32_encode(ctx, (__bridge void *)cbs[i],
                                       mbuf(t_in, off4), mbuf(outs[i], 0u),
                                       mnull(), &tp) == BM_OK);
        [cbs[i] commit];
    }
    for (int i = 0; i < 10; i++) {
        [cbs[i] waitUntilCompleted];
        CHECK(cbs[i].status == MTLCommandBufferStatusCompleted);
        CHECK(max_abs_diff((const float *)outs[i].contents,
                           (const float *)((uint8_t *)t_out.contents + off4),
                           16u * 8u) == 0.0);
    }

    bm_gpu_gr_free(ctx);
}

static void test_hw_hetero_splits_and_recal(id<MTLDevice> dev,
                                            id<MTLCommandQueue> q)
{
    bm_gpu_gr *ctx = NULL;
    char msg[256] = "";
    CHECK(bm_gpu_gr_create((__bridge void *)dev, (__bridge void *)q,
                           BM_GR_HETERO, &ctx, msg, sizeof msg) == BM_OK);
    if (!ctx) return;

    // Split override validation
    CHECK(bm_gpu_gr_set_split(NULL, 0.5f) == BM_ERR_ARG);
    CHECK(bm_gpu_gr_set_split(ctx, NAN) == BM_ERR_NONFINITE);
    CHECK(bm_gpu_gr_set_split(ctx, -0.1f) == BM_ERR_RANGE);
    CHECK(bm_gpu_gr_set_split(ctx, 1.0f) == BM_ERR_RANGE);

    const uint32_t ns = 256u;
    bm_gr_tov_params tp =
        bm_gr_tov_params_default(ns, 256u, 0.05f, 100.0f, 2.0f);
    id<MTLBuffer> bin = make_shared(dev, ns * 4u);
    id<MTLBuffer> bo_ref = make_shared(dev, ns * 8u * 4u);
    id<MTLBuffer> bo_h = make_shared(dev, ns * 8u * 4u);
    float *rh = (float *)bin.contents;
    for (uint32_t i = 0u; i < ns; i++) {
        rh[i] = 5e-4f + 2e-3f * (float)i / (float)ns;
    }
    CHECK(bm_cpu_gr_tov_f32(rh, (float *)bo_ref.contents, &tp, NULL) == BM_OK);

    const float splits[3] = {0.01f, 0.50f, 0.99f};
    for (int si = 0; si < 3; si++) {
        CHECK(bm_gpu_gr_set_split(ctx, splits[si]) == BM_OK);
        bm_gr_info hi;
        CHECK(bm_gpu_gr_tov_f32(ctx, mbuf(bin, 0u), mbuf(bo_h, 0u), &tp,
                                &hi) == BM_OK);
        CHECK(hi.gpu_items > 0u && hi.cpu_items > 0u &&
              hi.gpu_items + hi.cpu_items == ns);
        CHECK(rel_l2_diff((const float *)bo_h.contents,
                          (const float *)bo_ref.contents, ns * 8u) < 2e-5);
    }

    // Unaligned small batch N = 1 fallback cleanly succeeds
    bm_gr_tov_params tp1 =
        bm_gr_tov_params_default(1u, 256u, 0.05f, 100.0f, 2.0f);
    CHECK(bm_gpu_gr_set_split(ctx, 0.5f) == BM_OK);
    CHECK(bm_gpu_gr_tov_f32(ctx, mbuf(bin, 0u), mbuf(bo_h, 0u), &tp1, NULL) ==
          BM_OK);

    // Reset override and run 66-call info == NULL steady HETERO recalibration
    CHECK(bm_gpu_gr_set_split(ctx, 0.0f) == BM_OK);
    for (int c = 0; c < 66; c++) {
        CHECK(bm_gpu_gr_tov_f32(ctx, mbuf(bin, 0u), mbuf(bo_h, 0u), &tp,
                                NULL) == BM_OK);
    }
    CHECK(rel_l2_diff((const float *)bo_h.contents,
                      (const float *)bo_ref.contents, ns * 8u) < 2e-5);

    bm_gpu_gr_free(ctx);
}

typedef struct hw_tsan_arg {
    bm_gpu_gr *ctx;
    id<MTLDevice> dev;
    int tid;
    int ok;
} hw_tsan_arg;

static void *hw_tsan_worker(void *arg)
{
    hw_tsan_arg *a = (hw_tsan_arg *)arg;
    a->ok = 1;
    bm_gr_tov_params tp =
        bm_gr_tov_params_default(64u, 128u, 0.06f, 100.0f, 2.0f);
    id<MTLBuffer> bi = make_shared(a->dev, 64u * 4u);
    id<MTLBuffer> bo = make_shared(a->dev, 64u * 8u * 4u);
    float *rh = (float *)bi.contents;
    for (int i = 0; i < 64; i++) rh[i] = 8e-4f + 2e-5f * (float)(i + a->tid);
    for (int it = 0; it < 4; it++) {
        if ((it & 1) == 0 && a->tid == 0) {
            (void)bm_gpu_gr_set_split(a->ctx, it == 0 ? 0.5f : 0.0f);
        }
        if (bm_gpu_gr_tov_f32(a->ctx, mbuf(bi, 0u), mbuf(bo, 0u), &tp, NULL) !=
            BM_OK) {
            a->ok = 0;
        }
    }
    return NULL;
}

static void test_hw_tsan_stress(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    bm_gpu_gr *ctx = NULL;
    char msg[256] = "";
    CHECK(bm_gpu_gr_create((__bridge void *)dev, (__bridge void *)q,
                           BM_GR_HETERO, &ctx, msg, sizeof msg) == BM_OK);
    if (!ctx) return;
    pthread_t th[4];
    hw_tsan_arg args[4];
    for (int i = 0; i < 4; i++) {
        args[i].ctx = ctx;
        args[i].dev = dev;
        args[i].tid = i;
        args[i].ok = 0;
        pthread_create(&th[i], NULL, hw_tsan_worker, &args[i]);
    }
    for (int i = 0; i < 4; i++) {
        pthread_join(th[i], NULL);
        CHECK(args[i].ok == 1);
    }
    bm_gpu_gr_free(ctx);
}

static void test_cpu_audit_hardening(void)
{
    // 1. Derived-parameter underflow/overflow checks (BSSN, Kerr, Hydro, TOV)
    bm_gr_bssn_params b_tiny =
        bm_gr_bssn_params_default(8u, 8u, 8u, 1u, 1e-20f, 1e-22f);
    CHECK(bm_gr_bssn_params_check(&b_tiny) == BM_ERR_RANGE);

    bm_gr_kerr_ray_params k_huge =
        bm_gr_kerr_ray_params_default(4u, 8u, 1e20f, 0.5e20f, 30e20f, 1.2f);
    CHECK(bm_gr_kerr_ray_params_check(&k_huge) == BM_ERR_RANGE);

    bm_gr_hydro_params h_tiny =
        bm_gr_hydro_params_default(8u, 1u, 1u, 1e-40f, 1e-42f, 5.0f / 3.0f);
    CHECK(bm_gr_hydro_params_check(&h_tiny) == BM_ERR_RANGE);

    bm_gr_tov_params tv_ovf =
        bm_gr_tov_params_default(4u, 32u, 0.05f, 1e35f, 2.0f);
    tv_ovf.n_eos_segs = 2u;
    tv_ovf.eos_rho_div[1] = 1e5f;
    tv_ovf.eos_gamma[1] = 3.0f;
    tv_ovf.eos_k[1] = 1e30f;
    CHECK(bm_gr_tov_params_check(&tv_ovf) == BM_ERR_RANGE);

    // 2. Kerr U0 nonfinite priority parity (alpha = 1e25f -> NONFINITE, not RANGE)
    bm_gr_kerr_ray_params kp =
        bm_gr_kerr_ray_params_default(2u, 16u, 1.0f, 0.5f, 30.0f, 1.2f);
    float kr_in[4] = {1e25f, 0.0f, 5.0f, 2.0f};
    float kr_out[16];
    CHECK(bm_cpu_gr_kerr_ray_f32(kr_in, kr_out, NULL, &kp, NULL) ==
          BM_ERR_NONFINITE);

    // 3. PN waveform extreme mass/distance overflow -> NONFINITE (never silent Inf)
    bm_gr_pn_waveform_params pp =
        bm_gr_pn_waveform_params_default(2u, 16u, 1.0f);
    float pn_in[16] = {
        1e15f, 1e15f, 0.0f, 0.0f, 1e-30f, 0.5f, 0.05f, 0.0f,
        10.0f, 10.0f, 0.0f, 0.0f, 100.0f, 0.5f, 0.05f, 0.0f,
    };
    float pn_hp[32], pn_hc[32];
    CHECK(bm_cpu_gr_pn_waveform_f32(pn_in, pn_hp, pn_hc, NULL, NULL, &pp,
                                    NULL) == BM_ERR_NONFINITE);

    // 4. TOV huge central density overflow -> NONFINITE, exact piecewise boundary
    bm_gr_tov_params tp =
        bm_gr_tov_params_default(2u, 64u, 0.05f, 100.0f, 2.0f);
    float st_ovf[2] = {1e25f, 1e-3f};
    float tv_out[16];
    CHECK(bm_cpu_gr_tov_f32(st_ovf, tv_out, &tp, NULL) == BM_ERR_NONFINITE);

    // 5. Matched-filter large sig_sq (> 8.5e37f where 1/sig_sq FTZs on GPU)
    bm_gr_matched_filter_params mp =
        bm_gr_matched_filter_params_default(1u, 128u, 4u, 60u, 8u, 1.0f);
    float mf_s[130], mf_h[130], mf_psd[65], mf_tr[4];
    uint32_t mf_idx[1];
    memset(mf_s, 0, sizeof mf_s);
    memset(mf_h, 0, sizeof mf_h);
    for (int i = 0; i < 65; i++) mf_psd[i] = 1e-20f;
    for (uint32_t m = 4u; m <= 60u; m++) {
        mf_h[2u * m] = 1e8f;
        mf_s[2u * m] = 1e-10f;
    }
    CHECK(bm_cpu_gr_matched_filter_f32(mf_s, mf_h, mf_psd, mf_tr, mf_idx, NULL,
                                       &mp, NULL) == BM_OK);
    CHECK(isfinite(mf_tr[0]) && isfinite(mf_tr[1]) && isfinite(mf_tr[3]) &&
          mf_tr[3] < 1e-3f);
}

static void test_hw_audit_hardening(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    bm_gpu_gr *ctx_gpu = NULL;
    char msg[256] = "";
    CHECK(bm_gpu_gr_create((__bridge void *)dev, (__bridge void *)q, BM_GR_GPU,
                           &ctx_gpu, msg, sizeof msg) == BM_OK);
    if (!ctx_gpu) return;

    // 1. Kerr U0 nonfinite priority on GPU matches CPU
    bm_gr_kerr_ray_params kp =
        bm_gr_kerr_ray_params_default(4u, 16u, 1.0f, 0.5f, 30.0f, 1.2f);
    id<MTLBuffer> k_in = make_shared(dev, 4u * 2u * 4u);
    id<MTLBuffer> k_out = make_shared(dev, 4u * 8u * 4u);
    float *kf = (float *)k_in.contents;
    for (int i = 0; i < 4; i++) { kf[2 * i] = 5.0f; kf[2 * i + 1] = 2.0f; }
    kf[0] = 1e25f;
    CHECK(bm_gpu_gr_kerr_ray_f32(ctx_gpu, mbuf(k_in, 0u), mbuf(k_out, 0u),
                                 mnull(), &kp, NULL) == BM_ERR_NONFINITE);

    // 2. PN waveform large mass (m1=m2=1e25f, safe nu=f1*f2) succeeds AND dl=1e-38f -> NONFINITE
    bm_gr_pn_waveform_params pp =
        bm_gr_pn_waveform_params_default(4u, 16u, 1.0f);
    id<MTLBuffer> pn_in = make_shared(dev, 4u * 8u * 4u);
    id<MTLBuffer> pn_hp = make_shared(dev, 4u * 16u * 4u);
    id<MTLBuffer> pn_hc = make_shared(dev, 4u * 16u * 4u);
    float *pf = (float *)pn_in.contents;
    for (int i = 0; i < 4; i++) {
        pf[8 * i + 0] = 1e25f; pf[8 * i + 1] = 1e25f;
        pf[8 * i + 2] = 0.0f;  pf[8 * i + 3] = 0.0f;
        pf[8 * i + 4] = 1e26f; pf[8 * i + 5] = 0.5f;
        pf[8 * i + 6] = 0.05f; pf[8 * i + 7] = 0.0f;
    }
    CHECK(bm_gpu_gr_pn_waveform_f32(ctx_gpu, mbuf(pn_in, 0u), mbuf(pn_hp, 0u),
                                    mbuf(pn_hc, 0u), mnull(), mnull(), &pp,
                                    NULL) == BM_OK);
    float cpu_hp[64], cpu_hc[64];
    CHECK(bm_cpu_gr_pn_waveform_f32(pf, cpu_hp, cpu_hc, NULL, NULL, &pp,
                                    NULL) == BM_OK);
    CHECK(rel_l2_diff((const float *)pn_hp.contents, cpu_hp, 64u) < 1e-4);

    pf[4] = 1e-30f;
    CHECK(bm_gpu_gr_pn_waveform_f32(ctx_gpu, mbuf(pn_in, 0u), mbuf(pn_hp, 0u),
                                    mbuf(pn_hc, 0u), mnull(), mnull(), &pp,
                                    NULL) == BM_ERR_NONFINITE);

    // 3. Matched-filter FTZ guard (sig_sq ~ 2.28e38f > 1/FLT_MIN) on both small & 8K GPU kernels
    const uint32_t ftz_lens[2] = {128u, 8192u};
    for (int li = 0; li < 2; li++) {
        uint32_t nfft = ftz_lens[li];
        uint32_t stride_c = (nfft >> 1u) + 1u;
        bm_gr_matched_filter_params mp =
            bm_gr_matched_filter_params_default(1u, nfft, 4u, 60u, 8u, 1.0f);
        id<MTLBuffer> bs = make_shared(dev, 2u * stride_c * 4u);
        id<MTLBuffer> bh = make_shared(dev, 2u * stride_c * 4u);
        id<MTLBuffer> bp = make_shared(dev, stride_c * 4u);
        id<MTLBuffer> btr = make_shared(dev, 4u * 4u);
        id<MTLBuffer> bpi = make_shared(dev, 4u);
        memset(bs.contents, 0, 2u * stride_c * 4u);
        memset(bh.contents, 0, 2u * stride_c * 4u);
        float *sptr = (float *)bs.contents;
        float *hptr = (float *)bh.contents;
        float *pptr = (float *)bp.contents;
        for (uint32_t m = 0u; m < stride_c; m++) pptr[m] = 1e-20f;
        for (uint32_t m = 4u; m <= 60u; m++) {
            hptr[2u * m] = 1e8f;
            // Deliberate mismatch on upper half so true chi^2_r >> 0 (catches FTZ zeroing!)
            sptr[2u * m] = (m <= 32u) ? 1e-10f : -1e-10f;
        }
        float cpu_tr[4];
        uint32_t cpu_pi[1];
        CHECK(bm_cpu_gr_matched_filter_f32(sptr, hptr, pptr, cpu_tr, cpu_pi,
                                           NULL, &mp, NULL) == BM_OK);
        CHECK(bm_gpu_gr_matched_filter_f32(ctx_gpu, mbuf(bs, 0u), mbuf(bh, 0u),
                                           mbuf(bp, 0u), mbuf(btr, 0u),
                                           mbuf(bpi, 0u), mnull(), &mp,
                                           NULL) == BM_OK);
        const float *gtr = (const float *)btr.contents;
        CHECK(isfinite(gtr[3]) && cpu_tr[3] > 1.0f);
        CHECK(fabs((double)gtr[3] - (double)cpu_tr[3]) / (double)cpu_tr[3] <
              1e-2);
    }

    // 4. TOV huge central density -> NONFINITE on GPU (parity with CPU)
    bm_gr_tov_params tp =
        bm_gr_tov_params_default(4u, 64u, 0.05f, 100.0f, 2.0f);
    id<MTLBuffer> tin = make_shared(dev, 4u * 4u);
    id<MTLBuffer> tout = make_shared(dev, 4u * 8u * 4u);
    float *tptr = (float *)tin.contents;
    tptr[0] = 1e25f; tptr[1] = 1e-3f; tptr[2] = 1e-3f; tptr[3] = 1e-3f;
    CHECK(bm_gpu_gr_tov_f32(ctx_gpu, mbuf(tin, 0u), mbuf(tout, 0u), &tp,
                            NULL) == BM_ERR_NONFINITE);

    bm_gpu_gr_free(ctx_gpu);
}

int main(int argc, char **argv)
{
    int run_hw = (argc > 1 && strcmp(argv[1], "hw") == 0);
    if (!run_hw) {
        test_validation();
        test_kerr_ray_proofs();
        test_bssn_proofs();
        test_pn_waveform_proofs();
        test_matched_filter_proofs();
        test_tov_proofs();
        test_hydro_proofs();
        test_cpu_tsan_stress();
        test_cpu_audit_hardening();
    } else {
        @autoreleasepool {
            id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
            if (dev == nil) return 77;
            id<MTLCommandQueue> q = [dev newCommandQueue];
            CHECK(q != nil);
            if (q != nil) {
                test_hw_parity(dev, q);
                test_hw_auto_routes(dev, q);
                test_hw_private_and_errors(dev, q);
                test_hw_single_cb_canaries(dev, q);
                test_hw_hetero_splits_and_recal(dev, q);
                test_hw_tsan_stress(dev, q);
                test_hw_audit_hardening(dev, q);
            }
        }
    }
    if (g_failures != 0) {
        fprintf(stderr, "test_gr (%s): %d failure(s)\n",
                run_hw ? "hw" : "cpu", g_failures);
        return 1;
    }
    printf("test_gr (%s): all checks passed\n", run_hw ? "hw" : "cpu");
    return 0;
}
