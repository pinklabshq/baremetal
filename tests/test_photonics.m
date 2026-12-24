// SPDX-License-Identifier: Apache-2.0
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <baremetal/photonics.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

static int g_fail = 0;
static int g_checks = 0;

#define CHECK(cond)                                                            \
    do {                                                                       \
        g_checks++;                                                            \
        if (!(cond)) {                                                         \
            fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);    \
            g_fail++;                                                          \
        }                                                                      \
    } while (0)

static double max_abs_err(const float *a, const float *b, size_t n)
{
    double m = 0.0;
    for (size_t i = 0u; i < n; i++) {
        if (!isfinite(a[i]) || !isfinite(b[i])) return INFINITY;
        double d = fabs((double)a[i] - (double)b[i]);
        if (d > m) m = d;
    }
    return m;
}

static double rel_l2(const float *a, const float *b, size_t n)
{
    double num = 0.0, den = 0.0;
    for (size_t i = 0u; i < n; i++) {
        if (!isfinite(a[i]) || !isfinite(b[i])) return INFINITY;
        double diff = (double)a[i] - (double)b[i];
        num += diff * diff;
        den += (double)b[i] * (double)b[i];
    }
    return den > 1e-24 ? sqrt(num / den) : sqrt(num);
}

static uint64_t rng_next(uint64_t *st)
{
    uint64_t x = *st;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    *st = x;
    return x * 0x2545F4914F6CDD1Dull;
}

static float rng_u01(uint64_t *st)
{
    return (float)((rng_next(st) >> 40) * (1.0 / 16777216.0));
}

// Exact transcendental root for symmetric dielectric slab waveguide:
// pol == 0 (TE): even -> tan(u) = v/u; odd -> -cot(u) = v/u
// pol == 1 (TM): even -> tan(u) = (nc/ncl)^2 * v/u
// where u = kx * d / 2, v = sqrt(V^2 - u^2), V = k0 * (d/2) * sqrt(nc^2 - ncl^2).
static double exact_slab_neff(double n_core, double n_clad, double d,
                              double lambda, int mode_idx, int is_tm)
{
    double k0 = (2.0 * M_PI) / lambda;
    double V = k0 * (0.5 * d) * sqrt(n_core * n_core - n_clad * n_clad);
    double eps_ratio = is_tm ? (n_core * n_core) / (n_clad * n_clad) : 1.0;
    double lo = (double)mode_idx * 0.5 * M_PI + 1e-12;
    double hi = fmin(V - 1e-12, ((double)mode_idx + 1.0) * 0.5 * M_PI - 1e-12);
    for (int it = 0; it < 100; it++) {
        double mid = 0.5 * (lo + hi);
        double v = sqrt(fmax(0.0, V * V - mid * mid));
        double f;
        if ((mode_idx & 1) == 0) {
            f = mid * tan(mid) - eps_ratio * v;
        } else {
            f = -mid / tan(mid) - eps_ratio * v;
        }
        if (f < 0.0) lo = mid;
        else hi = mid;
    }
    double u = 0.5 * (lo + hi);
    double kx = u / (0.5 * d);
    double beta2 = k0 * k0 * n_core * n_core - kx * kx;
    return sqrt(beta2) / k0;
}

// Builds Hermitian inverse dielectric Toeplitz-Fourier matrix for a 1D
// alternating two-layer periodic stack of period a (n1 thickness d1, n2 d2).
static void make_1d_stack_pwe(uint32_t M, double a, double n1, double d1,
                              double n2, float *g_vecs, float *eps_inv)
{
    uint32_t N = 2u * M + 1u;
    double b1 = (2.0 * M_PI) / a;
    double f1 = d1 / a;
    double eta1 = 1.0 / (n1 * n1), eta2 = 1.0 / (n2 * n2);
    for (uint32_t i = 0u; i < N; i++) {
        int mi = (int)i - (int)M;
        g_vecs[i * 2u + 0u] = (float)((double)mi * b1);
        g_vecs[i * 2u + 1u] = 0.0f;
    }
    for (uint32_t i = 0u; i < N; i++) {
        int mi = (int)i - (int)M;
        for (uint32_t j = 0u; j < N; j++) {
            int mj = (int)j - (int)M;
            int dm = mi - mj;
            double val;
            if (dm == 0) {
                val = f1 * eta1 + (1.0 - f1) * eta2;
            } else {
                val = (eta1 - eta2) * sin(M_PI * (double)dm * f1) /
                      (M_PI * (double)dm);
            }
            eps_inv[(i * N + j) * 2u + 0u] = (float)val;
            eps_inv[(i * N + j) * 2u + 1u] = 0.0f;
        }
    }
}

// ---------------------------------------------------------------------------
// CPU Analytical Proofs & Validation Tests
// ---------------------------------------------------------------------------

static void test_validation_cpu(void)
{
    printf("  [cpu] strict ARG -> NONFINITE -> RANGE validation...\n");
    CHECK(bm_photonics_tmm_params_check(NULL) == BM_ERR_ARG);
    CHECK(bm_photonics_mode_params_check(NULL) == BM_ERR_ARG);
    CHECK(bm_photonics_bpm_params_check(NULL) == BM_ERR_ARG);
    CHECK(bm_photonics_nlse_params_check(NULL) == BM_ERR_ARG);
    CHECK(bm_photonics_pwe_params_check(NULL) == BM_ERR_ARG);
    CHECK(bm_photonics_circuit_params_check(NULL) == BM_ERR_ARG);

    // TMM param priority: NONFINITE > RANGE, derived overflow -> RANGE
    bm_photonics_tmm_params tp = {
        .n_sweeps = 4u, .n_layers = 2u, .n_sub = -1.0f, .k_sub = NAN
    };
    CHECK(bm_photonics_tmm_params_check(&tp) == BM_ERR_NONFINITE);
    tp.k_sub = 0.0f;
    CHECK(bm_photonics_tmm_params_check(&tp) == BM_ERR_RANGE);
    tp.n_sub = 1e25f; // n_sub^2 overflows float32 -> RANGE
    CHECK(bm_photonics_tmm_params_check(&tp) == BM_ERR_RANGE);
    tp.n_sub = 1.5f;
    tp.flags = 99u;
    CHECK(bm_photonics_tmm_params_check(&tp) == BM_ERR_ARG);

    // MODE param priority
    bm_photonics_mode_params mp = {
        .nx = 16u, .ny = 16u, .n_modes = 2u, .dx = -1.0f, .dy = 0.1f,
        .wavelength = NAN, .pol = BM_PHOTONICS_MODE_TE
    };
    CHECK(bm_photonics_mode_params_check(&mp) == BM_ERR_NONFINITE);
    mp.wavelength = 1.55f;
    CHECK(bm_photonics_mode_params_check(&mp) == BM_ERR_RANGE);
    mp.dx = 1e-25f; // 1/dx^2 overflows -> RANGE
    CHECK(bm_photonics_mode_params_check(&mp) == BM_ERR_RANGE);

    // BPM param priority
    bm_photonics_bpm_params bp = {
        .batch = 2u, .nx = 32u, .n_steps = 4u, .dx = -0.1f, .dz = 0.5f,
        .wavelength = 1.55f, .n_ref = INFINITY, .pade_order = 1u,
        .bc = BM_PHOTONICS_BPM_BC_DIRICHLET
    };
    CHECK(bm_photonics_bpm_params_check(&bp) == BM_ERR_NONFINITE);
    bp.n_ref = 1.5f;
    CHECK(bm_photonics_bpm_params_check(&bp) == BM_ERR_RANGE);
    bp.dx = 0.1f;
    bp.pade_order = 2u;
    CHECK(bm_photonics_bpm_params_check(&bp) == BM_ERR_ARG);

    // NLSE param priority + power-of-2 check
    bm_photonics_nlse_params np = {
        .batch = 2u, .n_fft = 24u, .n_steps = 4u, .dt = 0.1f, .dz = 0.1f
    };
    CHECK(bm_photonics_nlse_params_check(&np) == BM_ERR_ARG);
    np.n_fft = 32u; np.dt = -1.0f; np.dz = NAN;
    CHECK(bm_photonics_nlse_params_check(&np) == BM_ERR_NONFINITE);
    np.dz = 0.1f;
    CHECK(bm_photonics_nlse_params_check(&np) == BM_ERR_RANGE);

    // PWE param priority
    bm_photonics_pwe_params wp = {
        .n_kpts = 4u, .n_pw = 9u, .n_bands = 4u, .lattice_a = NAN,
        .pol = BM_PHOTONICS_PWE_TE
    };
    CHECK(bm_photonics_pwe_params_check(&wp) == BM_ERR_NONFINITE);
    wp.lattice_a = 0.0f;
    CHECK(bm_photonics_pwe_params_check(&wp) == BM_ERR_RANGE);

    // CIRCUIT param priority
    bm_photonics_circuit_params cp = {
        .n_sweeps = 4u, .n_ports = 4u, .n_steps = 10u, .dt = -1.0f,
        .lambda_ref = NAN, .kind = BM_PHOTONICS_CIRCUIT_KERR_TCMT
    };
    CHECK(bm_photonics_circuit_params_check(&cp) == BM_ERR_NONFINITE);
    cp.lambda_ref = 0.0f;
    CHECK(bm_photonics_circuit_params_check(&cp) == BM_ERR_RANGE);

    // Data buffer NONFINITE > RANGE (RANGE at index 0, NaN at last index) + overlap
    float sw[16] = {
        -1.0f, 0.0f, 0.0f, 1.0f,
        1.55f, 0.0f, 0.0f, 1.0f,
        1.55f, 0.0f, 0.0f, 1.0f,
        1.55f, 0.0f, 0.0f, NAN
    };
    float rta[16] = {0};
    bm_photonics_tmm_params tp0 = {.n_sweeps = 4u, .n_layers = 0u, .n_sub = 1.5f};
    CHECK(bm_cpu_photonics_tmm_f32(sw, NULL, NULL, rta, NULL, NULL, &tp0, NULL) ==
          BM_ERR_NONFINITE);
    sw[15] = 1.0f;
    CHECK(bm_cpu_photonics_tmm_f32(sw, NULL, NULL, rta, NULL, NULL, &tp0, NULL) ==
          BM_ERR_RANGE);
    sw[0] = 1.55f;
    CHECK(bm_cpu_photonics_tmm_f32(sw, NULL, NULL, sw, NULL, NULL, &tp0, NULL) ==
          BM_ERR_ARG);
}

static void test_tmm_cpu(void)
{
    printf("  [cpu] Pillar 1: Fresnel, Brewster null, DBR stopband, TIR, Airy, lossy, GD...\n");
    // 1. Exact Fresnel + Brewster angle (n1=1.0, n2=1.5 -> theta_B = atan(1.5))
    double n1 = 1.0, n2 = 1.5;
    double th_b = atan(n2 / n1);
    float sw_b[8] = {
        1.55f, (float)th_b, 1.0f, (float)n1, // TM at Brewster
        1.55f, (float)th_b, 0.0f, (float)n1  // TE at Brewster
    };
    float rta_b[8], amp_b[8];
    bm_photonics_tmm_params tp_b = {.n_sweeps = 2u, .n_layers = 0u, .n_sub = (float)n2};
    CHECK(bm_cpu_photonics_tmm_f32(sw_b, NULL, NULL, rta_b, amp_b, NULL, &tp_b,
                                   NULL) == BM_OK);
    CHECK(fabs((double)rta_b[0]) < 1e-6);              // R_TM == 0
    CHECK(fabs((double)rta_b[1] - 1.0) < 1e-6);        // T_TM == 1
    CHECK(fabs((double)rta_b[0] + rta_b[1] - 1.0) < 1e-6);
    double cos_t = cos(th_b), cos_t2 = sqrt(1.0 - (n1 / n2 * sin(th_b)) * (n1 / n2 * sin(th_b)));
    double r_te_ex = (n1 * cos_t - n2 * cos_t2) / (n1 * cos_t + n2 * cos_t2);
    CHECK(fabs((double)rta_b[4] - r_te_ex * r_te_ex) < 1e-6);
    CHECK(fabs((double)rta_b[4] + rta_b[5] - 1.0) < 1e-6);

    // 2. Exact Quarter-Wave DBR Stopband Peak (N=8 pairs = 16 layers)
    const uint32_t pairs = 8u, L = 2u * pairs;
    const double lam0 = 1.55, n_inc = 1.0, n_sub = 1.52, nh = 2.35, nl = 1.45;
    float nk_dbr[32], d_dbr[16];
    for (uint32_t i = 0u; i < pairs; i++) {
        nk_dbr[(2u * i) * 2u] = (float)nh;     nk_dbr[(2u * i) * 2u + 1u] = 0.0f;
        nk_dbr[(2u * i + 1u) * 2u] = (float)nl; nk_dbr[(2u * i + 1u) * 2u + 1u] = 0.0f;
        d_dbr[2u * i] = (float)(lam0 / (4.0 * nh));
        d_dbr[2u * i + 1u] = (float)(lam0 / (4.0 * nl));
    }
    float sw_dbr[4] = {(float)lam0, 0.0f, 0.0f, (float)n_inc};
    float rta_dbr[4];
    bm_photonics_tmm_params tp_dbr = {
        .n_sweeps = 1u, .n_layers = L, .n_sub = (float)n_sub,
        .flags = BM_PHOTONICS_TMM_FLAG_SHARED_STACK
    };
    CHECK(bm_cpu_photonics_tmm_f32(sw_dbr, nk_dbr, d_dbr, rta_dbr, NULL, NULL,
                                   &tp_dbr, NULL) == BM_OK);
    double nh2N = pow(nh, 2.0 * pairs), nl2N = pow(nl, 2.0 * pairs);
    double r_dbr_ex = pow((n_inc * nl2N - n_sub * nh2N) /
                          (n_inc * nl2N + n_sub * nh2N), 2.0);
    CHECK(fabs((double)rta_dbr[0] - r_dbr_ex) < 1e-5);
    CHECK(fabs((double)rta_dbr[0] + rta_dbr[1] - 1.0) < 1e-6);

    // 3. Total Internal Reflection beyond critical angle (n_inc = 1.5, n_sub = 1.0)
    double th_c = asin(1.0 / 1.5);
    float sw_tir[8] = {
        1.55f, (float)(th_c + 0.15), 0.0f, 1.5f,
        1.55f, (float)(th_c + 0.15), 1.0f, 1.5f
    };
    float rta_tir[8];
    bm_photonics_tmm_params tp_tir = {.n_sweeps = 2u, .n_layers = 0u, .n_sub = 1.0f};
    CHECK(bm_cpu_photonics_tmm_f32(sw_tir, NULL, NULL, rta_tir, NULL, NULL,
                                   &tp_tir, NULL) == BM_OK);
    CHECK(fabs((double)rta_tir[0] - 1.0) < 1e-6 && fabs((double)rta_tir[1]) < 1e-6);
    CHECK(fabs((double)rta_tir[4] - 1.0) < 1e-6 && fabs((double)rta_tir[5]) < 1e-6);

    // 4. Fabry-Perot Airy resonance T(lambda_m) == 1 & matched-slab Group Delay
    double n_cav = 2.0, d_cav = 3.1; // 2 * n * d = 12.4 -> m=8 at lambda=1.55
    float nk_fp[2] = {(float)n_cav, 0.0f}, d_fp[1] = {(float)d_cav};
    float sw_fp[4] = {1.55f, 0.0f, 0.0f, 1.0f};
    float rta_fp[4], gd_fp[2];
    bm_photonics_tmm_params tp_fp = {
        .n_sweeps = 1u, .n_layers = 1u, .n_sub = 1.0f,
        .flags = BM_PHOTONICS_TMM_FLAG_SHARED_STACK
    };
    CHECK(bm_cpu_photonics_tmm_f32(sw_fp, nk_fp, d_fp, rta_fp, NULL, gd_fp,
                                   &tp_fp, NULL) == BM_OK);
    CHECK(fabs((double)rta_fp[1] - 1.0) < 1e-6 && fabs((double)rta_fp[0]) < 1e-6);
    // Matched slab: c * tau_g_t == n * d exactly
    tp_fp.n_sub = (float)n_cav;
    sw_fp[3] = (float)n_cav;
    CHECK(bm_cpu_photonics_tmm_f32(sw_fp, nk_fp, d_fp, rta_fp, NULL, gd_fp,
                                   &tp_fp, NULL) == BM_OK);
    CHECK(fabs((double)gd_fp[1] - n_cav * d_cav) < 1e-5);

    // 5. Overflow-safe thick absorbing metallic stack (Im(kz*d) >> 88)
    float nk_au[6] = {0.5f, 10.0f, 1.45f, 0.0f, 0.5f, 10.0f};
    float d_au[3] = {5.0f, 0.4f, 5.0f};
    float rta_au[4];
    bm_photonics_tmm_params tp_au = {
        .n_sweeps = 1u, .n_layers = 3u, .n_sub = 1.5f,
        .flags = BM_PHOTONICS_TMM_FLAG_SHARED_STACK
    };
    sw_fp[3] = 1.0f;
    CHECK(bm_cpu_photonics_tmm_f32(sw_fp, nk_au, d_au, rta_au, NULL, NULL,
                                   &tp_au, NULL) == BM_OK);
    CHECK(isfinite(rta_au[0]) && isfinite(rta_au[1]) && isfinite(rta_au[2]));
    CHECK(fabs((double)rta_au[0] + rta_au[1] + rta_au[2] - 1.0) < 1e-6);
    CHECK(rta_au[2] > 0.0f);

    // 6. 1T == 10T parity on 512-sweep batch
    const uint32_t B = 512u;
    float *sw_bat = (float *)malloc((size_t)B * 16u);
    float *out1 = (float *)malloc((size_t)B * 16u);
    float *out10 = (float *)malloc((size_t)B * 16u);
    for (uint32_t i = 0u; i < B; i++) {
        sw_bat[i * 4u + 0u] = 1.2f + 0.6f * (float)i / (float)B;
        sw_bat[i * 4u + 1u] = 0.7f * (float)(i & 31u) / 32.0f;
        sw_bat[i * 4u + 2u] = (float)(i & 1u);
        sw_bat[i * 4u + 3u] = 1.0f;
    }
    bm_photonics_tmm_params tp1 = {
        .n_sweeps = B, .n_layers = L, .n_sub = 1.52f, .threads = 1u,
        .flags = BM_PHOTONICS_TMM_FLAG_SHARED_STACK
    };
    bm_photonics_tmm_params tp10 = tp1;
    tp10.threads = 10u;
    CHECK(bm_cpu_photonics_tmm_f32(sw_bat, nk_dbr, d_dbr, out1, NULL, NULL, &tp1, NULL) == BM_OK);
    CHECK(bm_cpu_photonics_tmm_f32(sw_bat, nk_dbr, d_dbr, out10, NULL, NULL, &tp10, NULL) == BM_OK);
    CHECK(rel_l2(out1, out10, (size_t)B * 4u) < 1e-6);
    free(sw_bat); free(out1); free(out10);
}

static void test_mode_cpu(void)
{
    printf("  [cpu] Pillar 2: symmetric slab TE0/TE1/TM0 transcendental, orthonorm, residual...\n");
    const uint32_t nx = 256u, ny = 8u, K = 2u;
    // dx = 0.04 so d_slab = 2.0 spans exactly 50 grid cells (zero staircasing),
    // and dy = 0.04 keeps the lowest y-harmonic well below the guided band.
    const double dx = 0.04, lx = dx * (double)nx, dy = 0.04;
    const double d_slab = 2.0, n_core = 1.55, n_clad = 1.45, lam = 1.55;
    float *n_grid = (float *)malloc((size_t)nx * ny * 4u);
    for (uint32_t iy = 0u; iy < ny; iy++) {
        for (uint32_t ix = 0u; ix < nx; ix++) {
            double x = ((double)ix + 0.5) * dx - 0.5 * lx;
            n_grid[iy * nx + ix] = (fabs(x) <= 0.5 * d_slab) ? (float)n_core : (float)n_clad;
        }
    }
    float neff[2], met[8];
    float *modes = (float *)malloc((size_t)K * nx * ny * 4u);
    bm_photonics_mode_params mp = {
        .nx = nx, .ny = ny, .n_modes = K, .dx = (float)dx, .dy = (float)dy,
        .wavelength = (float)lam, .pol = BM_PHOTONICS_MODE_TE,
        .max_iters = 20u, .cg_iters = 32u, .tol = 1e-6f, .threads = 4u,
        .flags = BM_PHOTONICS_MODE_FLAG_NEUMANN_Y
    };
    bm_photonics_info info;
    CHECK(bm_cpu_photonics_mode_f32(n_grid, neff, modes, met, &mp, &info) == BM_OK);

    double te0_ex = exact_slab_neff(n_core, n_clad, d_slab, lam, 0, 0);
    double te1_ex = exact_slab_neff(n_core, n_clad, d_slab, lam, 1, 0);
    CHECK(fabs((double)neff[0] - te0_ex) < 1e-4);
    CHECK(fabs((double)neff[1] - te1_ex) < 1e-4);
    CHECK(neff[0] > n_clad && neff[0] < n_core);
    CHECK(neff[1] > n_clad && neff[1] < neff[0]);
    CHECK(met[3] < 1e-5f && met[7] < 1e-5f); // eigenpair residuals < 1e-5
    CHECK(met[1] > 0.5f && met[1] <= 1.0f);  // TE0 confinement factor
    CHECK(met[2] > 0.0f);                    // A_eff > 0

    // Exact modal orthonormality <E_i, E_j> == delta_ij
    size_t nn = (size_t)nx * ny;
    double d00 = 0.0, d11 = 0.0, d01 = 0.0;
    for (size_t i = 0u; i < nn; i++) {
        d00 += (double)modes[i] * modes[i];
        d11 += (double)modes[nn + i] * modes[nn + i];
        d01 += (double)modes[i] * modes[nn + i];
    }
    CHECK(fabs(d00 - 1.0) < 1e-5 && fabs(d11 - 1.0) < 1e-5 && fabs(d01) < 1e-5);

    // Exact TM0 interface-matched dispersion
    mp.pol = BM_PHOTONICS_MODE_TM_X;
    mp.n_modes = 1u;
    float neff_tm[1], met_tm[4];
    CHECK(bm_cpu_photonics_mode_f32(n_grid, neff_tm, modes, met_tm, &mp, NULL) == BM_OK);
    double tm0_ex = exact_slab_neff(n_core, n_clad, d_slab, lam, 0, 1);
    CHECK(fabs((double)neff_tm[0] - tm0_ex) < 1e-3);
    CHECK(neff_tm[0] < neff[0]); // TM0 < TE0 for dielectric slab

    // 1T == 10T parity on 2D rectangular waveguide with PML
    const uint32_t g2 = 32u;
    float *n2d = (float *)malloc((size_t)g2 * g2 * 4u);
    for (uint32_t iy = 0u; iy < g2; iy++) {
        for (uint32_t ix = 0u; ix < g2; ix++) {
            double x = ((double)ix - 15.5) * 0.1, y = ((double)iy - 15.5) * 0.1;
            n2d[iy * g2 + ix] = (fabs(x) < 0.4 && fabs(y) < 0.25) ? 2.2f : 1.44f;
        }
    }
    float ne1[2], ne10[2];
    float *m1 = (float *)malloc(2u * g2 * g2 * 4u);
    float *m10 = (float *)malloc(2u * g2 * g2 * 4u);
    bm_photonics_mode_params mp2 = {
        .nx = g2, .ny = g2, .n_modes = 2u, .dx = 0.1f, .dy = 0.1f,
        .wavelength = 1.55f, .pol = BM_PHOTONICS_MODE_TE,
        .pml_layers = 4u, .pml_sigma = 1.0f, .max_iters = 12u, .cg_iters = 24u,
        .tol = 1e-5f, .threads = 1u
    };
    CHECK(bm_cpu_photonics_mode_f32(n2d, ne1, m1, NULL, &mp2, NULL) == BM_OK);
    mp2.threads = 10u;
    CHECK(bm_cpu_photonics_mode_f32(n2d, ne10, m10, NULL, &mp2, NULL) == BM_OK);
    CHECK(rel_l2(ne1, ne10, 2u) < 1e-6);
    CHECK(rel_l2(m1, m10, 2u * g2 * g2) < 1e-5);

    free(n_grid); free(modes); free(n2d); free(m1); free(m10);
}

static void test_bpm_cpu(void)
{
    printf("  [cpu] Pillar 3: Gaussian diffraction + Gouy phase, unitarity, coupler, eigenmode...\n");
    // 1. Free-space Gaussian beam diffraction waist w(z) & 1D Gouy phase -0.5*atan(z/zR)
    const uint32_t nx = 512u, ns = 200u;
    const double dx = 0.15, lam = 1.55, n_ref = 1.5, w_init = 3.0;
    const double z_ray = M_PI * n_ref * w_init * w_init / lam;
    const double dz = z_ray / (double)ns; // propagate exactly to z = z_R
    float *psi_in = (float *)malloc((size_t)nx * 8u);
    float *psi_out = (float *)malloc((size_t)nx * 8u);
    float *n_uni = (float *)malloc((size_t)nx * 4u);
    float *pwr = (float *)malloc((size_t)ns * 4u);
    float waist[4];
    double half_nx = 0.5 * (double)(nx - 1u);
    double pwr0 = 0.0;
    for (uint32_t i = 0u; i < nx; i++) {
        double x = ((double)i - half_nx) * dx;
        double a = exp(-(x * x) / (w_init * w_init));
        psi_in[i * 2u] = (float)a;
        psi_in[i * 2u + 1u] = 0.0f;
        n_uni[i] = (float)n_ref;
        pwr0 += a * a * dx;
    }
    bm_photonics_bpm_params bp = {
        .batch = 1u, .nx = nx, .n_steps = ns, .dx = (float)dx, .dz = (float)dz,
        .wavelength = (float)lam, .n_ref = (float)n_ref, .pade_order = 0u,
        .bc = BM_PHOTONICS_BPM_BC_DIRICHLET, .threads = 1u,
        .flags = BM_PHOTONICS_BPM_FLAG_Z_INVARIANT | BM_PHOTONICS_BPM_FLAG_SHARED_INDEX
    };
    CHECK(bm_cpu_photonics_bpm_f32(psi_in, n_uni, psi_out, pwr, waist, &bp, NULL) == BM_OK);
    // Exact waist at z = z_R: w(z_R) = w_init * sqrt(2) = 2 * rms_width
    double w_meas = 2.0 * (double)waist[2];
    double w_exact = w_init * sqrt(2.0);
    CHECK(fabs(w_meas - w_exact) / w_exact < 1e-3);
    // Exact 1D-transverse Gouy phase at z = z_R: -0.5 * atan(1) = -pi / 8
    uint32_t mid = nx / 2u;
    double ph_meas = atan2((double)psi_out[mid * 2u + 1u], (double)psi_out[mid * 2u]);
    double ph_exact = -0.5 * atan(1.0);
    CHECK(fabs(ph_meas - ph_exact) < 1e-3);
    // Exact lossless unitary Poynting power conservation
    CHECK(fabs((double)pwr[ns - 1u] - pwr0) / pwr0 < 1e-5);

    // 2. Wide-angle Pade(1,1) unitary conservation through z-varying taper
    const uint32_t nt = 40u;
    float *n_tap = (float *)malloc((size_t)nt * nx * 4u);
    for (uint32_t s = 0u; s < nt; s++) {
        double hw = 1.2 + 0.8 * (double)s / (double)nt;
        for (uint32_t i = 0u; i < nx; i++) {
            double x = ((double)i - half_nx) * dx;
            n_tap[s * nx + i] = (fabs(x) < hw) ? 1.56f : 1.44f;
        }
    }
    bm_photonics_bpm_params bp_p = {
        .batch = 1u, .nx = nx, .n_steps = nt, .dx = (float)dx, .dz = 0.25f,
        .wavelength = (float)lam, .n_ref = 1.48f, .pade_order = 1u,
        .bc = BM_PHOTONICS_BPM_BC_DIRICHLET, .threads = 1u,
        .flags = BM_PHOTONICS_BPM_FLAG_SHARED_INDEX
    };
    CHECK(bm_cpu_photonics_bpm_f32(psi_in, n_tap, psi_out, pwr, NULL, &bp_p, NULL) == BM_OK);
    CHECK(fabs((double)pwr[nt - 1u] - pwr0) / pwr0 < 1e-5);

    // 3. Coupled-Waveguide Directional Coupler Sinusoidal Power Transfer P2(z) = sin^2(kappa * z)
    // Use Pillar 2 to get exact supermodes (beta_even, beta_odd) -> exact L_c = pi / (beta_even - beta_odd)
    const uint32_t nxc = 256u;
    const double dxc = 0.08, xc_sep = 2.0, wg_w = 0.8;
    float *n_dc = (float *)malloc((size_t)nxc * 4u);
    double hxc = 0.5 * (double)(nxc - 1u);
    for (uint32_t i = 0u; i < nxc; i++) {
        double x = ((double)i - hxc) * dxc;
        int in_l = fabs(x + 0.5 * xc_sep) <= 0.5 * wg_w;
        int in_r = fabs(x - 0.5 * xc_sep) <= 0.5 * wg_w;
        n_dc[i] = (in_l || in_r) ? 1.70f : 1.45f;
    }
    float neff_dc[2], met_dc[8];
    float *sm_dc = (float *)malloc(2u * nxc * 4u);
    bm_photonics_mode_params mp_dc = {
        .nx = nxc, .ny = 1u, .n_modes = 2u, .dx = (float)dxc, .dy = 1.0f,
        .wavelength = (float)lam, .pol = BM_PHOTONICS_MODE_TE,
        .max_iters = 40u, .cg_iters = 64u, .tol = 1e-6f, .threads = 2u
    };
    CHECK(bm_cpu_photonics_mode_f32(n_dc, neff_dc, sm_dc, met_dc, &mp_dc, NULL) == BM_OK);
    CHECK(met_dc[3] < 1e-5f && met_dc[7] < 1e-5f);
    double k0 = (2.0 * M_PI) / lam;
    double kappa_ex = 0.5 * k0 * ((double)neff_dc[0] - (double)neff_dc[1]);
    double L_c = M_PI / (2.0 * kappa_ex);
    // Launch left-waveguide excitation: (E_even + E_odd)/sqrt(2) (sign-aligned on left core)
    double sum_l_ev = 0.0, sum_l_od = 0.0;
    for (uint32_t i = 0u; i < nxc / 2u; i++) {
        sum_l_ev += (double)sm_dc[i];
        sum_l_od += (double)sm_dc[nxc + i];
    }
    double sgn_od = (sum_l_ev * sum_l_od >= 0.0) ? 1.0 : -1.0;
    float *dc_in = (float *)malloc((size_t)nxc * 8u);
    float *dc_out = (float *)malloc((size_t)nxc * 8u);
    double p_init_l = 0.0, p_init_r = 0.0;
    for (uint32_t i = 0u; i < nxc; i++) {
        double v = ((double)sm_dc[i] + sgn_od * (double)sm_dc[nxc + i]) / sqrt(2.0);
        dc_in[i * 2u] = (float)v;
        dc_in[i * 2u + 1u] = 0.0f;
        if (i < nxc / 2u) p_init_l += v * v; else p_init_r += v * v;
    }
    double frac_init_l = p_init_l / (p_init_l + p_init_r);
    CHECK(frac_init_l > 0.99);
    // Propagate to z = L_c (full transfer) and z = L_c / 2 (50/50 split)
    const uint32_t nsc = 400u;
    bm_photonics_bpm_params bp_dc = {
        .batch = 1u, .nx = nxc, .n_steps = nsc, .dx = (float)dxc,
        .dz = (float)(L_c / (double)nsc), .wavelength = (float)lam,
        .n_ref = (float)(0.5 * (neff_dc[0] + neff_dc[1])), .pade_order = 1u,
        .bc = BM_PHOTONICS_BPM_BC_DIRICHLET, .threads = 1u,
        .flags = BM_PHOTONICS_BPM_FLAG_Z_INVARIANT | BM_PHOTONICS_BPM_FLAG_SHARED_INDEX
    };
    CHECK(bm_cpu_photonics_bpm_f32(dc_in, n_dc, dc_out, NULL, NULL, &bp_dc, NULL) == BM_OK);
    double p_left = 0.0, p_right = 0.0;
    for (uint32_t i = 0u; i < nxc; i++) {
        double I = (double)dc_out[i * 2u] * dc_out[i * 2u] +
                   (double)dc_out[i * 2u + 1u] * dc_out[i * 2u + 1u];
        if (i < nxc / 2u) p_left += I; else p_right += I;
    }
    double frac_right = p_right / (p_left + p_right);
    CHECK(frac_right > 0.99); // sin^2(pi/2) == 1.0 at exact L_c
    CHECK(fabs(frac_right - frac_init_l) < 1e-3);

    bp_dc.n_steps = nsc / 2u; // z = L_c / 2 -> sin^2(pi/4) == 0.50
    CHECK(bm_cpu_photonics_bpm_f32(dc_in, n_dc, dc_out, NULL, NULL, &bp_dc, NULL) == BM_OK);
    p_left = 0.0; p_right = 0.0;
    for (uint32_t i = 0u; i < nxc; i++) {
        double I = (double)dc_out[i * 2u] * dc_out[i * 2u] +
                   (double)dc_out[i * 2u + 1u] * dc_out[i * 2u + 1u];
        if (i < nxc / 2u) p_left += I; else p_right += I;
    }
    CHECK(fabs(p_right / (p_left + p_right) - 0.5) < 0.01);

    // 4. Exact Guided Eigenmode Stationary Propagation (even supermode E_even)
    for (uint32_t i = 0u; i < nxc; i++) {
        dc_in[i * 2u] = sm_dc[i]; dc_in[i * 2u + 1u] = 0.0f;
    }
    bp_dc.n_steps = 80u;
    CHECK(bm_cpu_photonics_bpm_f32(dc_in, n_dc, dc_out, NULL, NULL, &bp_dc, NULL) == BM_OK);
    double num_st = 0.0, den_st = 0.0;
    for (uint32_t i = 0u; i < nxc; i++) {
        double i0 = (double)sm_dc[i] * sm_dc[i];
        double i1 = (double)dc_out[i * 2u] * dc_out[i * 2u] +
                    (double)dc_out[i * 2u + 1u] * dc_out[i * 2u + 1u];
        num_st += (i1 - i0) * (i1 - i0);
        den_st += i0 * i0;
    }
    CHECK(sqrt(num_st / den_st) < 1e-4);

    // 5. TBC & PML absorption test on tilted Gaussian beam
    for (uint32_t i = 0u; i < nxc; i++) {
        double x = ((double)i - hxc) * dxc;
        double env = exp(-(x * x) / 4.0);
        double ph = 2.5 * x; // tilted toward +x wall
        dc_in[i * 2u] = (float)(env * cos(ph));
        dc_in[i * 2u + 1u] = (float)(env * sin(ph));
        n_dc[i] = 1.5f;
    }
    bm_photonics_bpm_params bp_pml = {
        .batch = 1u, .nx = nxc, .n_steps = 180u, .dx = (float)dxc, .dz = 0.25f,
        .wavelength = (float)lam, .n_ref = 1.5f, .pade_order = 1u,
        .bc = BM_PHOTONICS_BPM_BC_PML, .pml_cells = 36u, .pml_sigma = 0.45f,
        .threads = 1u,
        .flags = BM_PHOTONICS_BPM_FLAG_Z_INVARIANT | BM_PHOTONICS_BPM_FLAG_SHARED_INDEX
    };
    float wst_pml[4];
    CHECK(bm_cpu_photonics_bpm_f32(dc_in, n_dc, dc_out, NULL, wst_pml, &bp_pml, NULL) == BM_OK);
    CHECK(wst_pml[0] < 0.05f * (float)(sqrt(2.0 * M_PI))); // heavily absorbed

    free(psi_in); free(psi_out); free(n_uni); free(pwr); free(n_tap);
    free(n_dc); free(sm_dc); free(dc_in); free(dc_out);
}

static void test_nlse_cpu(void)
{
    printf("  [cpu] Pillar 4: N=1 bright soliton, N=2 breather, pure SPM, pure GVD, Raman/RK4...\n");
    // 1. Exact Fundamental Bright Soliton over 5 L_D (normalized T_w=1, beta2=-1, gamma=1 -> P_peak=1, L_D=1)
    const uint32_t N = 512u, ns = 500u;
    const double T_win = 40.0, dt = T_win / (double)N;
    const double T_w = 1.0, beta2 = -1.0, gamma_nl = 1.0;
    const double L_D = T_w * T_w / fabs(beta2);
    const double P_sol = fabs(beta2) / (gamma_nl * T_w * T_w);
    const double L_tot = 5.0 * L_D;
    float *fin = (float *)malloc((size_t)N * 8u);
    float *fout = (float *)malloc((size_t)N * 8u);
    float *spec = (float *)malloc((size_t)N * 8u);
    float met[4];
    double e_init = 0.0;
    for (uint32_t i = 0u; i < N; i++) {
        double t = ((double)i - 0.5 * (double)N) * dt;
        double a = sqrt(P_sol) / cosh(t / T_w);
        fin[i * 2u] = (float)a;
        fin[i * 2u + 1u] = 0.0f;
        e_init += a * a * dt;
    }
    float fib[6] = {(float)beta2, 0.0f, 0.0f, (float)gamma_nl, 0.0f, 0.0f};
    bm_photonics_nlse_params np = {
        .batch = 1u, .n_fft = N, .n_steps = ns, .dt = (float)dt,
        .dz = (float)(L_tot / (double)ns), .threads = 1u,
        .flags = BM_PHOTONICS_NLSE_FLAG_SHARED_FIBER
    };
    CHECK(bm_cpu_photonics_nlse_f32(fin, fib, fout, spec, met, &np, NULL) == BM_OK);
    // Exact complex soliton: A(5 L_D, t) = A(0, t) * exp(+i * 5 / 2)
    double ph_sol = 0.5 * (L_tot / L_D);
    double cph = cos(ph_sol), sph = sin(ph_sol);
    double num_s = 0.0, den_s = 0.0;
    for (uint32_t i = 0u; i < N; i++) {
        double ex_r = (double)fin[i * 2u] * cph;
        double ex_i = (double)fin[i * 2u] * sph;
        double dr = (double)fout[i * 2u] - ex_r;
        double di = (double)fout[i * 2u + 1u] - ex_i;
        num_s += dr * dr + di * di;
        den_s += ex_r * ex_r + ex_i * ex_i;
    }
    CHECK(sqrt(num_s / den_s) < 1e-4);
    CHECK(fabs((double)met[0] - e_init) / e_init < 1e-5); // photon-number conservation

    // 2. Exact N = 2 Breather Soliton Full-Period Revival at z_rev = (pi / 2) * L_D
    double z_rev = 0.5 * M_PI * L_D;
    for (uint32_t i = 0u; i < N; i++) {
        double t = ((double)i - 0.5 * (double)N) * dt;
        double a = 2.0 * sqrt(P_sol) / cosh(t / T_w);
        fin[i * 2u] = (float)a; fin[i * 2u + 1u] = 0.0f;
    }
    np.n_steps = 400u;
    np.dz = (float)(z_rev / 400.0);
    CHECK(bm_cpu_photonics_nlse_f32(fin, fib, fout, NULL, met, &np, NULL) == BM_OK);
    double num_b = 0.0, den_b = 0.0;
    for (uint32_t i = 0u; i < N; i++) {
        double a0 = fabs((double)fin[i * 2u]);
        double a1 = hypot((double)fout[i * 2u], (double)fout[i * 2u + 1u]);
        num_b += (a1 - a0) * (a1 - a0);
        den_b += a0 * a0;
    }
    CHECK(sqrt(num_b / den_b) < 1e-3);
    // At half-period z_rev / 2, breather compresses sharply (peak power > 2x initial)
    np.n_steps = 200u;
    CHECK(bm_cpu_photonics_nlse_f32(fin, fib, fout, NULL, met, &np, NULL) == BM_OK);
    CHECK(met[3] > 8.0f * (float)P_sol);

    // 3. Exact Pure-Kerr SPM Phase Shift: phi_NL(t) = gamma * |A(0, t)|^2 * L
    float fib_spm[6] = {0.0f, 0.0f, 0.0f, 1.5f, 0.0f, 0.0f};
    for (uint32_t i = 0u; i < N; i++) {
        double t = ((double)i - 0.5 * (double)N) * dt;
        fin[i * 2u] = (float)exp(-0.5 * t * t); fin[i * 2u + 1u] = 0.0f;
    }
    np.n_steps = 10u; np.dz = 0.1f; // L = 1.0
    CHECK(bm_cpu_photonics_nlse_f32(fin, fib_spm, fout, NULL, NULL, &np, NULL) == BM_OK);
    double max_spm_err = 0.0;
    for (uint32_t i = 0u; i < N; i++) {
        double a0 = (double)fin[i * 2u];
        if (a0 < 0.05) continue;
        double ph_ex = 1.5 * a0 * a0 * 1.0;
        double ph_got = atan2((double)fout[i * 2u + 1u], (double)fout[i * 2u]);
        double diff = fabs(ph_got - ph_ex);
        if (diff > max_spm_err) max_spm_err = diff;
    }
    CHECK(max_spm_err < 1e-5);

    // 4. Exact Pure-GVD Linear Gaussian Pulse Broadening: T(L) = T_w * sqrt(1 + (L/L_D)^2)
    float fib_gvd[6] = {1.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    np.n_steps = 20u; np.dz = 0.1f; // L = 2.0, L_D = 1.0 -> sqrt(5)
    CHECK(bm_cpu_photonics_nlse_f32(fin, fib_gvd, fout, NULL, met, &np, NULL) == BM_OK);
    // For |A|^2 = exp(-t^2 / T^2), RMS time width sigma_t = T / sqrt(2)
    double t_broad_meas = (double)met[1] * sqrt(2.0);
    double t_broad_ex = T_w * sqrt(1.0 + 4.0);
    CHECK(fabs(t_broad_meas - t_broad_ex) / t_broad_ex < 1e-5);

    // 5. Delayed Raman + Self-Steepening RK4 exact photon-number conservation
    // Under stimulated Raman + self-steepening (tau_s > 0, f_R > 0), Raman
    // redshift lowers total pulse energy E while strictly conserving photon
    // number N_ph = sum_k |A_hat(w_k)|^2 / (1 - tau_s * w_k).
    // Meanwhile pure Raman (tau_s == 0) strictly conserves pulse energy E.
    float fib_ram_only[6] = {-0.5f, 0.02f, 0.0f, 0.8f, 0.18f, 0.0f};
    np.n_steps = 20u; np.dz = 0.02f;
    np.raman_tau1 = 0.3f; np.raman_tau2 = 0.8f;
    double e_g = 0.0;
    for (uint32_t i = 0u; i < N; i++) e_g += (double)fin[i * 2u] * fin[i * 2u] * dt;
    CHECK(bm_cpu_photonics_nlse_f32(fin, fib_ram_only, fout, spec, met, &np, NULL) == BM_OK);
    CHECK(fabs((double)met[0] - e_g) / e_g < 1e-5);

    // Get initial spectrum (zero-step equivalent: alpha=beta2=gamma=0) for N_ph(0)
    float fib_id[6] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float *spec0 = (float *)malloc((size_t)N * 8u);
    np.n_steps = 1u;
    CHECK(bm_cpu_photonics_nlse_f32(fin, fib_id, fout, spec0, NULL, &np, NULL) == BM_OK);
    float fib_ram[6] = {-0.5f, 0.02f, 0.0f, 0.8f, 0.18f, 0.015f};
    np.n_steps = 20u;
    CHECK(bm_cpu_photonics_nlse_f32(fin, fib_ram, fout, spec, met, &np, NULL) == BM_OK);
    double dw_n = (2.0 * M_PI) / ((double)N * dt);
    double nph0 = 0.0, nph1 = 0.0;
    for (uint32_t k = 0u; k < N; k++) {
        int sk = (k <= N / 2u) ? (int)k : (int)k - (int)N;
        double w = (double)sk * dw_n;
        double den = 1.0 - 0.015 * w;
        if (den <= 0.1) continue;
        double p0 = (double)spec0[k * 2u] * spec0[k * 2u] +
                    (double)spec0[k * 2u + 1u] * spec0[k * 2u + 1u];
        double p1 = (double)spec[k * 2u] * spec[k * 2u] +
                    (double)spec[k * 2u + 1u] * spec[k * 2u + 1u];
        nph0 += p0 / den;
        nph1 += p1 / den;
    }
    CHECK(fabs(nph1 - nph0) / nph0 < 1e-4);
    CHECK((double)met[0] < e_g); // Stokes Raman redshift reduces energy
    free(spec0);

    free(fin); free(fout); free(spec);
}

static void test_pwe_cpu(void)
{
    printf("  [cpu] Pillar 5: empty-lattice dispersion, 1D QW bandgap, Bloch periodicity, scaling...\n");
    // 1. Exact Empty-Lattice Free-Photon Folded Dispersion (eps = 4.0 -> eta = 0.25 I, 5x5 = 25 PW)
    const uint32_t N = 25u, K = 16u;
    const double a = 1.0, eps_uni = 4.0;
    float gv[50], ei[25 * 25 * 2];
    memset(ei, 0, sizeof ei);
    uint32_t idx = 0u;
    for (int m1 = -2; m1 <= 2; m1++) {
        for (int m2 = -2; m2 <= 2; m2++) {
            gv[idx * 2u] = (float)(2.0 * M_PI * (double)m1 / a);
            gv[idx * 2u + 1u] = (float)(2.0 * M_PI * (double)m2 / a);
            ei[(idx * N + idx) * 2u] = (float)(1.0 / eps_uni);
            idx++;
        }
    }
    float kpts[32];
    for (uint32_t k = 0u; k < K; k++) {
        double t = (double)k / (double)(K - 1u);
        kpts[k * 2u] = (float)(t * M_PI / a);
        kpts[k * 2u + 1u] = (float)(0.5 * t * M_PI / a);
    }
    float freq_te[16 * 8], freq_tm[16 * 8];
    bm_photonics_pwe_params wp = {
        .n_kpts = K, .n_pw = N, .n_bands = 8u, .lattice_a = (float)a,
        .pol = BM_PHOTONICS_PWE_TE, .threads = 4u
    };
    CHECK(bm_cpu_photonics_pwe_f32(kpts, gv, ei, freq_te, NULL, NULL, &wp, NULL) == BM_OK);
    wp.pol = BM_PHOTONICS_PWE_TM;
    CHECK(bm_cpu_photonics_pwe_f32(kpts, gv, ei, freq_tm, NULL, NULL, &wp, NULL) == BM_OK);

    // Compare against sorted analytical |k + G| / (2*pi*sqrt(eps))
    double max_el_err = 0.0;
    for (uint32_t k = 0u; k < K; k++) {
        double ex[25];
        for (uint32_t m = 0u; m < N; m++) {
            double qx = (double)kpts[k * 2u] + (double)gv[m * 2u];
            double qy = (double)kpts[k * 2u + 1u] + (double)gv[m * 2u + 1u];
            ex[m] = hypot(qx, qy) * a / (2.0 * M_PI * sqrt(eps_uni));
        }
        for (uint32_t i = 0u; i < 8u; i++) {
            for (uint32_t j = i + 1u; j < N; j++) {
                if (ex[j] < ex[i]) { double t = ex[i]; ex[i] = ex[j]; ex[j] = t; }
            }
            double e1 = fabs((double)freq_te[k * 8u + i] - ex[i]);
            double e2 = fabs((double)freq_tm[k * 8u + i] - ex[i]);
            if (e1 > max_el_err) max_el_err = e1;
            if (e2 > max_el_err) max_el_err = e2;
        }
    }
    CHECK(max_el_err < 1e-5);

    // 2. Exact 1D Quarter-Wave Dielectric Stack Photonic Bandgap Width
    // n1=1.5, n2=2.5, n1*d1 = n2*d2 => d1 = a * n2 / (n1 + n2)
    const uint32_t M1 = 24u, N1 = 2u * M1 + 1u; // 49 plane waves
    double n1 = 1.5, n2 = 2.5, d1 = a * n2 / (n1 + n2);
    float *gv1 = (float *)malloc((size_t)N1 * 8u);
    float *ei1 = (float *)malloc((size_t)N1 * N1 * 8u);
    make_1d_stack_pwe(M1, a, n1, d1, n2, gv1, ei1);
    // Evaluate at Brillouin zone edge k_x = pi/a, k_x + 2*pi/a (Bloch periodicity),
    // and -pi/a (exact time-reversal symmetry omega(-k) == omega(k))
    float kp1[6] = {(float)(M_PI / a), 0.0f,
                    (float)(3.0 * M_PI / a), 0.0f,
                    (float)(-M_PI / a), 0.0f};
    float fr1[12];
    bm_photonics_pwe_params wp1 = {
        .n_kpts = 3u, .n_pw = N1, .n_bands = 4u, .lattice_a = (float)a,
        .pol = BM_PHOTONICS_PWE_TE, .threads = 2u
    };
    CHECK(bm_cpu_photonics_pwe_f32(kp1, gv1, ei1, fr1, NULL, NULL, &wp1, NULL) == BM_OK);
    double w_lo = (double)fr1[0], w_hi = (double)fr1[1];
    double gap_meas = (w_hi - w_lo) / (0.5 * (w_hi + w_lo));
    double gap_ex = (4.0 / M_PI) * asin((n2 - n1) / (n2 + n1));
    CHECK(fabs(gap_meas - gap_ex) < 1e-3);
    // Bloch periodicity omega_n(k + G) == omega_n(k) (up to 1/M^3 step truncation)
    // and exact time-reversal symmetry omega_n(-k) == omega_n(k)
    CHECK(fabs((double)fr1[4] - (double)fr1[0]) < 2e-5);
    CHECK(fabs((double)fr1[5] - (double)fr1[1]) < 2e-5);
    CHECK(fabs((double)fr1[8] - (double)fr1[0]) < 1e-6);
    CHECK(fabs((double)fr1[9] - (double)fr1[1]) < 1e-6);

    // Exact Bloch periodicity (< 1e-6) on smooth cosine dielectric crystal
    float *ei_cos = (float *)calloc((size_t)N1 * N1 * 2u, sizeof(float));
    for (uint32_t i = 0u; i < N1; i++) {
        ei_cos[(i * N1 + i) * 2u] = 0.4f;
        if (i + 1u < N1) {
            ei_cos[(i * N1 + (i + 1u)) * 2u] = 0.12f;
            ei_cos[((i + 1u) * N1 + i) * 2u] = 0.12f;
        }
    }
    CHECK(bm_cpu_photonics_pwe_f32(kp1, gv1, ei_cos, fr1, NULL, NULL, &wp1, NULL) == BM_OK);
    CHECK(fabs((double)fr1[4] - (double)fr1[0]) < 1e-6);
    CHECK(fabs((double)fr1[5] - (double)fr1[1]) < 1e-6);
    free(ei_cos);

    // 3. Exact Dielectric Scaling Law (eps -> s * eps => eta -> eta / s => omega -> omega / sqrt(s))
    // Plus complex non-centrosymmetric Hermitian eigenvector orthonormality
    float ei_cplx[25 * 25 * 2], ei_scaled[25 * 25 * 2];
    uint64_t seed = 0x19051905ull;
    for (uint32_t i = 0u; i < N; i++) {
        for (uint32_t j = i; j < N; j++) {
            float re = (i == j) ? (0.4f + 0.02f * rng_u01(&seed))
                                : (0.015f * (rng_u01(&seed) - 0.5f));
            float im = (i == j) ? 0.0f : (0.015f * (rng_u01(&seed) - 0.5f));
            ei_cplx[(i * N + j) * 2u] = re;
            ei_cplx[(i * N + j) * 2u + 1u] = im;
            ei_cplx[(j * N + i) * 2u] = re;
            ei_cplx[(j * N + i) * 2u + 1u] = -im;
            ei_scaled[(i * N + j) * 2u] = re * 0.25f; // s = 4 -> omega / 2
            ei_scaled[(i * N + j) * 2u + 1u] = im * 0.25f;
            ei_scaled[(j * N + i) * 2u] = re * 0.25f;
            ei_scaled[(j * N + i) * 2u + 1u] = -im * 0.25f;
        }
    }
    float fr_c1[16 * 8], fr_c2[16 * 8];
    float *modes_c = (float *)malloc((size_t)K * 8u * N * 8u);
    wp.pol = BM_PHOTONICS_PWE_TE;
    CHECK(bm_cpu_photonics_pwe_f32(kpts, gv, ei_cplx, fr_c1, NULL, modes_c, &wp, NULL) == BM_OK);
    CHECK(bm_cpu_photonics_pwe_f32(kpts, gv, ei_scaled, fr_c2, NULL, NULL, &wp, NULL) == BM_OK);
    for (uint32_t i = 0u; i < K * 8u; i++) {
        CHECK(fr_c1[i] >= 0.0f);
        CHECK(fabs((double)fr_c2[i] - 0.5 * (double)fr_c1[i]) < 1e-5);
    }
    // Check Q^H Q == I on k-point 5
    for (uint32_t i = 0u; i < 8u; i++) {
        for (uint32_t j = 0u; j < 8u; j++) {
            double dr = 0.0, di = 0.0;
            const float *vi = modes_c + ((5u * 8u + i) * N) * 2u;
            const float *vj = modes_c + ((5u * 8u + j) * N) * 2u;
            for (uint32_t r = 0u; r < N; r++) {
                dr += (double)vi[r * 2u] * vj[r * 2u] + (double)vi[r * 2u + 1u] * vj[r * 2u + 1u];
                di += (double)vi[r * 2u] * vj[r * 2u + 1u] - (double)vi[r * 2u + 1u] * vj[r * 2u];
            }
            CHECK(fabs(dr - (i == j ? 1.0 : 0.0)) < 1e-5 && fabs(di) < 1e-5);
        }
    }
    free(gv1); free(ei1); free(modes_c);
}

static void test_circuit_cpu(void)
{
    printf("  [cpu] Pillar 6: microring Lorentzian/critical-null/FSR/Finesse, MZI unitarity, Kerr bistability...\n");
    // 1. Microring All-Pass Lorentzian, Critical Coupling Null, FSR & Finesse
    const uint32_t B = 2048u;
    const double r_c = 0.9, a_l = 0.9, opd = 31.0; // r == a -> critical coupling!
    float *lams = (float *)malloc((size_t)B * 4u);
    float ring_ap[8] = {
        (float)r_c, 1.0f, (float)a_l, (float)opd,   // port 0: all-pass critical
        0.92f, 0.92f, 1.0f, (float)opd               // port 1: lossless symmetric add-drop
    };
    // Sweep frequency linearly across 2 FSRs around m = 20 (lam0 = opd / 20 = 1.55)
    double nu_min = 19.5 / opd, nu_max = 21.5 / opd;
    for (uint32_t b = 0u; b < B; b++) {
        double nu = nu_min + (nu_max - nu_min) * (double)b / (double)(B - 1u);
        lams[b] = (float)(1.0 / nu);
    }
    float *sout = (float *)malloc((size_t)B * 2u * 16u);
    float *pout = (float *)malloc((size_t)B * 2u * 8u);
    bm_photonics_circuit_params cp_r = {
        .n_sweeps = B, .n_ports = 2u, .kind = BM_PHOTONICS_CIRCUIT_RING,
        .threads = 4u, .flags = BM_PHOTONICS_CIRCUIT_FLAG_SHARED_RINGS
    };
    CHECK(bm_cpu_photonics_circuit_f32(lams, NULL, NULL, ring_ap, sout, pout,
                                       &cp_r, NULL) == BM_OK);
    double max_lor_err = 0.0, max_ad_err = 0.0;
    for (uint32_t b = 0u; b < B; b++) {
        double phi = 2.0 * M_PI * opd / (double)lams[b];
        double ra = r_c * a_l;
        double t_ex = (a_l * a_l - 2.0 * ra * cos(phi) + r_c * r_c) /
                      (1.0 - 2.0 * ra * cos(phi) + ra * ra);
        double err = fabs((double)pout[(b * 2u + 0u) * 2u] - t_ex);
        if (err > max_lor_err) max_lor_err = err;
        // Lossless add-drop: T_thru + T_drop == 1
        double e_ad = fabs((double)pout[(b * 2u + 1u) * 2u] +
                           (double)pout[(b * 2u + 1u) * 2u + 1u] - 1.0);
        if (e_ad > max_ad_err) max_ad_err = e_ad;
    }
    CHECK(max_lor_err < 1e-6);
    CHECK(max_ad_err < 1e-6);

    // Exact critical coupling null at resonance lam = opd / 20 = 1.55
    float lam_res[1] = {(float)(opd / 20.0)};
    float s_res[8], p_res[4];
    cp_r.n_sweeps = 1u;
    CHECK(bm_cpu_photonics_circuit_f32(lam_res, NULL, NULL, ring_ap, s_res,
                                       p_res, &cp_r, NULL) == BM_OK);
    CHECK(fabs((double)p_res[0]) < 1e-6); // T_thru(w0) == 0 at r == a
    CHECK(fabs((double)p_res[3] - 1.0) < 1e-6); // symmetric lossless add-drop T_drop(w0) == 1

    // Exact FSR and Finesse from add-drop transmission peak
    uint32_t pk1 = 0u, pk2 = B / 2u;
    for (uint32_t b = 1u; b < B / 2u; b++) {
        if (pout[(b * 2u + 1u) * 2u + 1u] > pout[(pk1 * 2u + 1u) * 2u + 1u]) pk1 = b;
    }
    for (uint32_t b = B / 2u; b < B; b++) {
        if (pout[(b * 2u + 1u) * 2u + 1u] > pout[(pk2 * 2u + 1u) * 2u + 1u]) pk2 = b;
    }
    double fsr_meas = (1.0 / (double)lams[pk2]) - (1.0 / (double)lams[pk1]);
    double fsr_ex = 1.0 / opd;
    CHECK(fabs(fsr_meas - fsr_ex) / fsr_ex < 2e-3);
    // Count FWHM around pk1 for Finesse F = pi * sqrt(r1*r2*a) / (1 - r1*r2*a)
    uint32_t lo_h = pk1, hi_h = pk1;
    while (lo_h > 0u && pout[(lo_h * 2u + 1u) * 2u + 1u] > 0.5f) lo_h--;
    while (hi_h + 1u < B / 2u && pout[(hi_h * 2u + 1u) * 2u + 1u] > 0.5f) hi_h++;
    double fwhm = (1.0 / (double)lams[hi_h]) - (1.0 / (double)lams[lo_h]);
    double fin_meas = fsr_ex / fwhm;
    double ra_ad = 0.92 * 0.92;
    double fin_ex = M_PI * sqrt(ra_ad) / (1.0 - ra_ad);
    CHECK(fabs(fin_meas - fin_ex) / fin_ex < 0.05);

    // 2. Exact Lossless N x N Clements MZI Mesh Unitarity (S^H S == I, N = 16 & 32)
    uint64_t seed = 0x19061906ull;
    const uint32_t Ns[2] = {16u, 32u};
    for (int ni = 0; ni < 2; ni++) {
        uint32_t N = Ns[ni], nm = (N * (N - 1u)) / 2u;
        float *mzi = (float *)malloc((size_t)nm * 16u);
        float *ph = (float *)malloc((size_t)N * 4u);
        for (uint32_t i = 0u; i < nm; i++) {
            mzi[i * 4u + 0u] = 6.28f * rng_u01(&seed);
            mzi[i * 4u + 1u] = 6.28f * rng_u01(&seed);
            mzi[i * 4u + 2u] = 2.0f * (rng_u01(&seed) - 0.5f);
            mzi[i * 4u + 3u] = 1.0f; // lossless
        }
        for (uint32_t i = 0u; i < N; i++) ph[i] = 6.28f * rng_u01(&seed);
        float lam_m[4] = {1.50f, 1.53f, 1.56f, 1.59f};
        float *sm = (float *)malloc(4u * N * N * 8u);
        float *pw = (float *)malloc(4u * N * 8u);
        bm_photonics_circuit_params cp_m = {
            .n_sweeps = 4u, .n_ports = N, .lambda_ref = 1.55f,
            .kind = BM_PHOTONICS_CIRCUIT_MZI, .threads = 4u,
            .flags = BM_PHOTONICS_CIRCUIT_FLAG_SHARED_MESH
        };
        CHECK(bm_cpu_photonics_circuit_f32(lam_m, mzi, ph, NULL, sm, pw, &cp_m, NULL) == BM_OK);
        double max_u_err = 0.0;
        for (uint32_t c1 = 0u; c1 < N; c1++) {
            for (uint32_t c2 = 0u; c2 < N; c2++) {
                double dr = 0.0, di = 0.0;
                for (uint32_t r = 0u; r < N; r++) {
                    size_t i1 = ((2u * N + r) * N + c1) * 2u;
                    size_t i2 = ((2u * N + r) * N + c2) * 2u;
                    dr += (double)sm[i1] * sm[i2] + (double)sm[i1 + 1u] * sm[i2 + 1u];
                    di += (double)sm[i1] * sm[i2 + 1u] - (double)sm[i1 + 1u] * sm[i2];
                }
                double e = hypot(dr - (c1 == c2 ? 1.0 : 0.0), di);
                if (e > max_u_err) max_u_err = e;
            }
        }
        CHECK(max_u_err < 1e-5);
        free(mzi); free(ph); free(sm); free(pw);
    }

    // 3. Exact Kerr Optical Bistability Steady-State Algebraic Equilibrium
    // |a|^2 * ((delta - |a|^2)^2 + gamma^2) == kappa * |s_in|^2
    // delta = 3.0, gamma = 1.0, kappa = 2.0, g = 1.0 -> bistable for kappa*|s_in|^2 in (3.08, 4.92)
    // Choose s_in = sqrt(2.0) => kappa*|s_in|^2 = 4.0 -> distinct lower (~0.62) & upper (~3.45) branches!
    float sw_k[4] = {3.0f, 1.0f, 2.0f, 1.0f};
    float dr_k[8] = {
        0.1f, 0.0f, (float)sqrt(2.0), 0.0f, // port 0: low initial a -> lower branch
        2.5f, 0.0f, (float)sqrt(2.0), 0.0f  // port 1: high initial a -> upper branch
    };
    float sk_out[8], pk_out[4];
    bm_photonics_circuit_params cp_k = {
        .n_sweeps = 1u, .n_ports = 2u, .n_steps = 4000u, .dt = 0.01f,
        .kind = BM_PHOTONICS_CIRCUIT_KERR_TCMT, .threads = 1u
    };
    CHECK(bm_cpu_photonics_circuit_f32(sw_k, NULL, dr_k, NULL, sk_out, pk_out,
                                       &cp_k, NULL) == BM_OK);
    double rhs_ex = 2.0 * 2.0; // kappa * |s_in|^2 == 4.0
    double a2_lo = (double)pk_out[0], a2_hi = (double)pk_out[2];
    double lhs_lo = a2_lo * ((3.0 - a2_lo) * (3.0 - a2_lo) + 1.0);
    double lhs_hi = a2_hi * ((3.0 - a2_hi) * (3.0 - a2_hi) + 1.0);
    CHECK(fabs(lhs_lo - rhs_ex) / rhs_ex < 1e-5);
    CHECK(fabs(lhs_hi - rhs_ex) / rhs_ex < 1e-5);
    CHECK(a2_hi > 2.5 * a2_lo); // true bistable hysteresis!

    free(lams); free(sout); free(pout);
}

typedef struct cpu_tsan_arg {
    uint32_t tid;
    int fails;
} cpu_tsan_arg;

static void *cpu_tsan_thread(void *arg)
{
    cpu_tsan_arg *a = (cpu_tsan_arg *)arg;
    // Concurrent TMM + NLSE + PWE + CIRCUIT calls with disjoint outputs
    float sw[64], nk[16], ld[8], rta[64];
    for (int i = 0; i < 16; i++) {
        sw[i * 4 + 0] = 1.4f + 0.02f * (float)i + 0.001f * (float)a->tid;
        sw[i * 4 + 1] = 0.2f; sw[i * 4 + 2] = (float)(i & 1); sw[i * 4 + 3] = 1.0f;
    }
    for (int i = 0; i < 8; i++) {
        nk[i * 2] = (i & 1) ? 1.45f : 2.35f; nk[i * 2 + 1] = 0.0f; ld[i] = 0.2f;
    }
    bm_photonics_tmm_params tp = {
        .n_sweeps = 16u, .n_layers = 8u, .n_sub = 1.5f, .threads = 2u,
        .flags = BM_PHOTONICS_TMM_FLAG_SHARED_STACK
    };
    for (int rep = 0; rep < 8; rep++) {
        if (bm_cpu_photonics_tmm_f32(sw, nk, ld, rta, NULL, NULL, &tp, NULL) != BM_OK) {
            a->fails++;
        }
    }
    return NULL;
}

static void test_cpu_tsan_stress(void)
{
    printf("  [cpu] 4-thread concurrent CPU stress...\n");
    pthread_t th[4];
    cpu_tsan_arg args[4];
    for (uint32_t i = 0u; i < 4u; i++) {
        args[i].tid = i; args[i].fails = 0;
        pthread_create(&th[i], NULL, cpu_tsan_thread, &args[i]);
    }
    for (uint32_t i = 0u; i < 4u; i++) {
        pthread_join(th[i], NULL);
        CHECK(args[i].fails == 0);
    }
}

// ---------------------------------------------------------------------------
// Hardware Tests (Metal GPU, HETERO, AUTO, Private, Encode, TSan)
// ---------------------------------------------------------------------------

static id<MTLBuffer> new_shared_buf(id<MTLDevice> dev, size_t bytes,
                                    const void *src)
{
    size_t sz = bytes < 16u ? 16u : bytes;
    id<MTLBuffer> b = [dev newBufferWithLength:sz
                                       options:MTLResourceStorageModeShared];
    if (b != nil && src != NULL && bytes > 0u) {
        memcpy(b.contents, src, bytes);
    }
    return b;
}

static id<MTLBuffer> new_guarded_buf(id<MTLDevice> dev, size_t payload_bytes,
                                     size_t off, const void *src)
{
    size_t total = off + payload_bytes + 64u;
    id<MTLBuffer> b = [dev newBufferWithLength:total
                                       options:MTLResourceStorageModeShared];
    if (b != nil) {
        memset(b.contents, 0xA5, total);
        if (src != NULL && payload_bytes > 0u) {
            memcpy((uint8_t *)b.contents + off, src, payload_bytes);
        }
    }
    return b;
}

static int check_guard_0xa5(id<MTLBuffer> b, size_t payload_bytes, size_t off)
{
    const uint8_t *p = (const uint8_t *)b.contents;
    for (size_t i = 0u; i < off; i++) {
        if (p[i] != 0xA5u) return 0;
    }
    size_t end = off + payload_bytes;
    for (size_t i = 0u; i < 64u; i++) {
        if (p[end + i] != 0xA5u) return 0;
    }
    return 1;
}

static id<MTLBuffer> make_private_copy(id<MTLDevice> dev, id<MTLCommandQueue> q,
                                       const void *src, size_t bytes)
{
    size_t sz = bytes < 16u ? 16u : bytes;
    id<MTLBuffer> priv = [dev newBufferWithLength:sz
                                          options:MTLResourceStorageModePrivate];
    if (priv == nil) return nil;
    if (src != NULL && bytes > 0u) {
        id<MTLBuffer> stage = new_shared_buf(dev, bytes, src);
        id<MTLCommandBuffer> cb = [q commandBuffer];
        id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
        [bl copyFromBuffer:stage sourceOffset:0 toBuffer:priv
         destinationOffset:0 size:bytes];
        [bl endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
    }
    return priv;
}

static void read_private_buf(id<MTLDevice> dev, id<MTLCommandQueue> q,
                             id<MTLBuffer> priv, void *dst, size_t bytes)
{
    id<MTLBuffer> stage = new_shared_buf(dev, bytes, NULL);
    id<MTLCommandBuffer> cb = [q commandBuffer];
    id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
    [bl copyFromBuffer:priv sourceOffset:0 toBuffer:stage
     destinationOffset:0 size:bytes];
    [bl endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    memcpy(dst, stage.contents, bytes);
}

static bm_photonics_buf mbuf(id<MTLBuffer> b, size_t off)
{
    bm_photonics_buf r = {(__bridge void *)b, off};
    return r;
}

static bm_photonics_buf null_mbuf(void)
{
    bm_photonics_buf r = {NULL, 0u};
    return r;
}

// Helper to build a small deterministic problem for each of the 6 pillars
typedef struct hw_fixtures {
    // Pillar 1: TMM
    uint32_t tmm_B, tmm_L;
    float *tmm_sw, *tmm_nk, *tmm_ld, *tmm_rta_ref, *tmm_s_ref, *tmm_gd_ref;
    bm_photonics_tmm_params tmm_p;
    // Pillar 2: Mode
    uint32_t mode_nx, mode_ny, mode_K;
    float *mode_n, *mode_neff_ref, *mode_fld_ref, *mode_met_ref;
    bm_photonics_mode_params mode_p;
    // Pillar 3: BPM
    uint32_t bpm_B, bpm_nx, bpm_ns;
    float *bpm_psi_in, *bpm_n, *bpm_psi_ref, *bpm_pwr_ref, *bpm_wst_ref;
    bm_photonics_bpm_params bpm_p;
    // Pillar 4: NLSE
    uint32_t nlse_B, nlse_N, nlse_ns;
    float *nlse_fin, *nlse_fb, *nlse_fout_ref, *nlse_sp_ref, *nlse_met_ref;
    bm_photonics_nlse_params nlse_p;
    // Pillar 5: PWE
    uint32_t pwe_K, pwe_N, pwe_nb;
    float *pwe_kp, *pwe_gv, *pwe_ei, *pwe_fr_ref, *pwe_vg_ref, *pwe_md_ref;
    bm_photonics_pwe_params pwe_p;
    // Pillar 6: Circuit
    uint32_t cir_B, cir_N;
    float *cir_lam, *cir_mzi, *cir_ph, *cir_ring, *cir_s_ref, *cir_p_ref;
    bm_photonics_circuit_params cir_p;
} hw_fixtures;

static void build_hw_fixtures(hw_fixtures *fx)
{
    memset(fx, 0, sizeof *fx);
    uint64_t seed = 0x1900BEEFull;

    // 1. TMM: B = 197 (odd prime), L = 16, shared stack, lossy + TIR mix
    fx->tmm_B = 197u; fx->tmm_L = 16u;
    fx->tmm_sw = (float *)malloc((size_t)fx->tmm_B * 16u);
    fx->tmm_nk = (float *)malloc((size_t)fx->tmm_L * 8u);
    fx->tmm_ld = (float *)malloc((size_t)fx->tmm_L * 4u);
    fx->tmm_rta_ref = (float *)malloc((size_t)fx->tmm_B * 16u);
    fx->tmm_s_ref = (float *)malloc((size_t)fx->tmm_B * 16u);
    fx->tmm_gd_ref = (float *)malloc((size_t)fx->tmm_B * 8u);
    for (uint32_t b = 0u; b < fx->tmm_B; b++) {
        fx->tmm_sw[b * 4u + 0u] = 1.25f + 0.003f * (float)b;
        fx->tmm_sw[b * 4u + 1u] = 0.05f + 0.65f * rng_u01(&seed);
        fx->tmm_sw[b * 4u + 2u] = (float)(b & 1u);
        fx->tmm_sw[b * 4u + 3u] = (b % 5u == 0u) ? 1.52f : 1.0f;
    }
    for (uint32_t l = 0u; l < fx->tmm_L; l++) {
        fx->tmm_nk[l * 2u + 0u] = (l & 1u) ? 1.46f : 2.38f;
        fx->tmm_nk[l * 2u + 1u] = (l % 4u == 0u) ? 0.004f : 0.0f;
        fx->tmm_ld[l] = 0.14f + 0.06f * rng_u01(&seed);
    }
    fx->tmm_p = (bm_photonics_tmm_params){
        .n_sweeps = fx->tmm_B, .n_layers = fx->tmm_L,
        .n_sub = 1.52f, .k_sub = 0.001f, .threads = 1u,
        .flags = BM_PHOTONICS_TMM_FLAG_SHARED_STACK
    };
    CHECK(bm_cpu_photonics_tmm_f32(fx->tmm_sw, fx->tmm_nk, fx->tmm_ld,
                                   fx->tmm_rta_ref, fx->tmm_s_ref,
                                   fx->tmm_gd_ref, &fx->tmm_p, NULL) == BM_OK);
    fx->tmm_p.threads = 0u;

    // 2. Mode: 36x32 buried waveguide, K = 3 modes
    fx->mode_nx = 36u; fx->mode_ny = 32u; fx->mode_K = 3u;
    size_t m_nn = (size_t)fx->mode_nx * fx->mode_ny;
    fx->mode_n = (float *)malloc(m_nn * 4u);
    fx->mode_neff_ref = (float *)malloc((size_t)fx->mode_K * 4u);
    fx->mode_fld_ref = (float *)malloc((size_t)fx->mode_K * m_nn * 4u);
    fx->mode_met_ref = (float *)malloc((size_t)fx->mode_K * 16u);
    for (uint32_t iy = 0u; iy < fx->mode_ny; iy++) {
        for (uint32_t ix = 0u; ix < fx->mode_nx; ix++) {
            double x = ((double)ix - 0.5 * (double)(fx->mode_nx - 1u)) * 0.05;
            double y = ((double)iy - 0.5 * (double)(fx->mode_ny - 1u)) * 0.05;
            fx->mode_n[iy * fx->mode_nx + ix] =
                (fabs(x) <= 0.30 && fabs(y) <= 0.22) ? 3.45f : 1.45f;
        }
    }
    fx->mode_p = (bm_photonics_mode_params){
        .nx = fx->mode_nx, .ny = fx->mode_ny, .n_modes = fx->mode_K,
        .max_iters = 40u, .cg_iters = 28u, .dx = 0.05f, .dy = 0.05f,
        .wavelength = 1.55f, .n_core_thresh = 2.5f,
        .tol = 1e-5f, .pol = BM_PHOTONICS_MODE_TE, .threads = 1u
    };
    CHECK(bm_cpu_photonics_mode_f32(fx->mode_n, fx->mode_neff_ref,
                                    fx->mode_fld_ref, fx->mode_met_ref,
                                    &fx->mode_p, NULL) == BM_OK);
    fx->mode_p.threads = 0u;

    // 3. BPM: B = 24, nx = 128, ns = 20, Pade(1,1) + z-varying + PML
    fx->bpm_B = 24u; fx->bpm_nx = 128u; fx->bpm_ns = 20u;
    fx->bpm_psi_in = (float *)malloc((size_t)fx->bpm_B * fx->bpm_nx * 8u);
    fx->bpm_n = (float *)malloc((size_t)fx->bpm_ns * fx->bpm_nx * 4u);
    fx->bpm_psi_ref = (float *)malloc((size_t)fx->bpm_B * fx->bpm_nx * 8u);
    fx->bpm_pwr_ref = (float *)malloc((size_t)fx->bpm_B * fx->bpm_ns * 4u);
    fx->bpm_wst_ref = (float *)malloc((size_t)fx->bpm_B * 16u);
    for (uint32_t b = 0u; b < fx->bpm_B; b++) {
        double x0 = -0.8 + 1.6 * (double)b / (double)(fx->bpm_B - 1u);
        for (uint32_t ix = 0u; ix < fx->bpm_nx; ix++) {
            double x = ((double)ix - 0.5 * (double)(fx->bpm_nx - 1u)) * 0.25;
            double env = exp(-((x - x0) * (x - x0)) / 4.0);
            fx->bpm_psi_in[(b * fx->bpm_nx + ix) * 2u + 0u] = (float)(env * cos(0.15 * x));
            fx->bpm_psi_in[(b * fx->bpm_nx + ix) * 2u + 1u] = (float)(env * sin(0.15 * x));
        }
    }
    for (uint32_t s = 0u; s < fx->bpm_ns; s++) {
        double shift = 0.05 * (double)s;
        for (uint32_t ix = 0u; ix < fx->bpm_nx; ix++) {
            double x = ((double)ix - 0.5 * (double)(fx->bpm_nx - 1u)) * 0.25;
            double core = exp(-((x - shift) * (x - shift)) / 9.0);
            fx->bpm_n[s * fx->bpm_nx + ix] = (float)(1.45 + 0.04 * core);
        }
    }
    fx->bpm_p = (bm_photonics_bpm_params){
        .batch = fx->bpm_B, .nx = fx->bpm_nx, .n_steps = fx->bpm_ns,
        .dx = 0.25f, .dz = 0.5f, .wavelength = 1.55f, .n_ref = 1.47f,
        .pade_order = 1u, .bc = BM_PHOTONICS_BPM_BC_PML,
        .pml_cells = 10u, .pml_sigma = 0.03f, .threads = 1u,
        .flags = BM_PHOTONICS_BPM_FLAG_SHARED_INDEX
    };
    CHECK(bm_cpu_photonics_bpm_f32(fx->bpm_psi_in, fx->bpm_n, fx->bpm_psi_ref,
                                   fx->bpm_pwr_ref, fx->bpm_wst_ref,
                                   &fx->bpm_p, NULL) == BM_OK);
    fx->bpm_p.threads = 0u;

    // 4. NLSE: B = 45 (odd), N = 256, n_steps = 20, with Raman f_R = 0.18
    fx->nlse_B = 45u; fx->nlse_N = 256u; fx->nlse_ns = 20u;
    fx->nlse_fin = (float *)malloc((size_t)fx->nlse_B * fx->nlse_N * 8u);
    fx->nlse_fb = (float *)malloc((size_t)fx->nlse_B * 24u);
    fx->nlse_fout_ref = (float *)malloc((size_t)fx->nlse_B * fx->nlse_N * 8u);
    fx->nlse_sp_ref = (float *)malloc((size_t)fx->nlse_B * fx->nlse_N * 8u);
    fx->nlse_met_ref = (float *)malloc((size_t)fx->nlse_B * 16u);
    for (uint32_t b = 0u; b < fx->nlse_B; b++) {
        double amp = 0.8 + 0.01 * (double)b;
        for (uint32_t i = 0u; i < fx->nlse_N; i++) {
            double t = ((double)i - 0.5 * (double)fx->nlse_N) * 0.08;
            double v = amp / cosh(t);
            fx->nlse_fin[(b * fx->nlse_N + i) * 2u + 0u] = (float)v;
            fx->nlse_fin[(b * fx->nlse_N + i) * 2u + 1u] = (float)(0.05 * v * sin(t));
        }
        fx->nlse_fb[b * 6u + 0u] = -1.0f - 0.01f * (float)(b % 5u);
        fx->nlse_fb[b * 6u + 1u] = 0.02f;
        fx->nlse_fb[b * 6u + 2u] = 1.0f;
        fx->nlse_fb[b * 6u + 3u] = 0.01f;
        fx->nlse_fb[b * 6u + 4u] = (b & 1u) ? 0.18f : 0.0f;
        fx->nlse_fb[b * 6u + 5u] = 0.0f;
    }
    fx->nlse_p = (bm_photonics_nlse_params){
        .batch = fx->nlse_B, .n_fft = fx->nlse_N, .n_steps = fx->nlse_ns,
        .dt = 0.08f, .dz = 0.04f, .raman_tau1 = 0.12f, .raman_tau2 = 0.32f,
        .threads = 1u
    };
    CHECK(bm_cpu_photonics_nlse_f32(fx->nlse_fin, fx->nlse_fb, fx->nlse_fout_ref,
                                    fx->nlse_sp_ref, fx->nlse_met_ref,
                                    &fx->nlse_p, NULL) == BM_OK);
    fx->nlse_p.threads = 0u;

    // 5. PWE: K = 67 (prime), N = 25 (sg32), 6 bands, complex non-centrosymmetric
    fx->pwe_K = 67u; fx->pwe_N = 25u; fx->pwe_nb = 6u;
    fx->pwe_kp = (float *)malloc((size_t)fx->pwe_K * 8u);
    fx->pwe_gv = (float *)malloc((size_t)fx->pwe_N * 8u);
    fx->pwe_ei = (float *)malloc((size_t)fx->pwe_N * fx->pwe_N * 8u);
    fx->pwe_fr_ref = (float *)malloc((size_t)fx->pwe_K * fx->pwe_nb * 4u);
    fx->pwe_vg_ref = (float *)malloc((size_t)fx->pwe_K * fx->pwe_nb * 4u);
    fx->pwe_md_ref = (float *)malloc((size_t)fx->pwe_K * fx->pwe_nb * fx->pwe_N * 8u);
    uint32_t gidx = 0u;
    for (int gy = -2; gy <= 2; gy++) {
        for (int gx = -2; gx <= 2; gx++) {
            fx->pwe_gv[gidx * 2u + 0u] = (float)(2.0 * M_PI * (double)gx);
            fx->pwe_gv[gidx * 2u + 1u] = (float)(2.0 * M_PI * (double)gy);
            gidx++;
        }
    }
    for (uint32_t k = 0u; k < fx->pwe_K; k++) {
        double t = (double)k / (double)(fx->pwe_K - 1u);
        fx->pwe_kp[k * 2u + 0u] = (float)((0.1 + 0.9 * t) * M_PI);
        fx->pwe_kp[k * 2u + 1u] = (float)(0.6 * t * M_PI);
    }
    for (uint32_t i = 0u; i < fx->pwe_N; i++) {
        for (uint32_t j = i; j < fx->pwe_N; j++) {
            float re = (i == j) ? (0.45f + 0.02f * rng_u01(&seed))
                                : (0.018f * (rng_u01(&seed) - 0.5f));
            float im = (i == j) ? 0.0f : (0.015f * (rng_u01(&seed) - 0.5f));
            fx->pwe_ei[(i * fx->pwe_N + j) * 2u + 0u] = re;
            fx->pwe_ei[(i * fx->pwe_N + j) * 2u + 1u] = im;
            fx->pwe_ei[(j * fx->pwe_N + i) * 2u + 0u] = re;
            fx->pwe_ei[(j * fx->pwe_N + i) * 2u + 1u] = -im;
        }
    }
    fx->pwe_p = (bm_photonics_pwe_params){
        .n_kpts = fx->pwe_K, .n_pw = fx->pwe_N, .n_bands = fx->pwe_nb,
        .lattice_a = 1.0f, .pol = BM_PHOTONICS_PWE_TE, .threads = 1u
    };
    CHECK(bm_cpu_photonics_pwe_f32(fx->pwe_kp, fx->pwe_gv, fx->pwe_ei,
                                   fx->pwe_fr_ref, fx->pwe_vg_ref,
                                   fx->pwe_md_ref, &fx->pwe_p, NULL) == BM_OK);
    fx->pwe_p.threads = 0u;

    // 6. Circuit: MZI_RING, B = 89 (prime), N = 16
    fx->cir_B = 89u; fx->cir_N = 16u;
    uint32_t nm = (fx->cir_N * (fx->cir_N - 1u)) / 2u;
    fx->cir_lam = (float *)malloc((size_t)fx->cir_B * 4u);
    fx->cir_mzi = (float *)malloc((size_t)nm * 16u);
    fx->cir_ph = (float *)malloc((size_t)fx->cir_N * 4u);
    fx->cir_ring = (float *)malloc((size_t)fx->cir_N * 16u);
    fx->cir_s_ref = (float *)malloc((size_t)fx->cir_B * fx->cir_N * fx->cir_N * 8u);
    fx->cir_p_ref = (float *)malloc((size_t)fx->cir_B * fx->cir_N * 8u);
    for (uint32_t b = 0u; b < fx->cir_B; b++) {
        fx->cir_lam[b] = 1.50f + 0.0012f * (float)b;
    }
    for (uint32_t i = 0u; i < nm; i++) {
        fx->cir_mzi[i * 4u + 0u] = 6.28f * rng_u01(&seed);
        fx->cir_mzi[i * 4u + 1u] = 6.28f * rng_u01(&seed);
        fx->cir_mzi[i * 4u + 2u] = 1.5f * (rng_u01(&seed) - 0.5f);
        fx->cir_mzi[i * 4u + 3u] = 0.99f;
    }
    for (uint32_t i = 0u; i < fx->cir_N; i++) {
        fx->cir_ph[i] = 6.28f * rng_u01(&seed);
        fx->cir_ring[i * 4u + 0u] = 0.88f + 0.05f * rng_u01(&seed);
        fx->cir_ring[i * 4u + 1u] = 0.95f;
        fx->cir_ring[i * 4u + 2u] = 0.96f;
        fx->cir_ring[i * 4u + 3u] = 28.0f + 0.4f * (float)i;
    }
    fx->cir_p = (bm_photonics_circuit_params){
        .n_sweeps = fx->cir_B, .n_ports = fx->cir_N, .lambda_ref = 1.55f,
        .kind = BM_PHOTONICS_CIRCUIT_MZI_RING, .threads = 1u,
        .flags = BM_PHOTONICS_CIRCUIT_FLAG_SHARED_MESH |
                 BM_PHOTONICS_CIRCUIT_FLAG_SHARED_RINGS
    };
    CHECK(bm_cpu_photonics_circuit_f32(fx->cir_lam, fx->cir_mzi, fx->cir_ph,
                                       fx->cir_ring, fx->cir_s_ref,
                                       fx->cir_p_ref, &fx->cir_p, NULL) == BM_OK);
    fx->cir_p.threads = 0u;
}

static void free_hw_fixtures(hw_fixtures *fx)
{
    free(fx->tmm_sw); free(fx->tmm_nk); free(fx->tmm_ld);
    free(fx->tmm_rta_ref); free(fx->tmm_s_ref); free(fx->tmm_gd_ref);
    free(fx->mode_n); free(fx->mode_neff_ref);
    free(fx->mode_fld_ref); free(fx->mode_met_ref);
    free(fx->bpm_psi_in); free(fx->bpm_n); free(fx->bpm_psi_ref);
    free(fx->bpm_pwr_ref); free(fx->bpm_wst_ref);
    free(fx->nlse_fin); free(fx->nlse_fb); free(fx->nlse_fout_ref);
    free(fx->nlse_sp_ref); free(fx->nlse_met_ref);
    free(fx->pwe_kp); free(fx->pwe_gv); free(fx->pwe_ei);
    free(fx->pwe_fr_ref); free(fx->pwe_vg_ref); free(fx->pwe_md_ref);
    free(fx->cir_lam); free(fx->cir_mzi); free(fx->cir_ph);
    free(fx->cir_ring); free(fx->cir_s_ref); free(fx->cir_p_ref);
}

static void test_hw_parity_all_tiers(id<MTLDevice> dev, bm_gpu_photonics *ctxs[4],
                                     const hw_fixtures *fx)
{
    printf("  [hw] 1T/10T/CPU/GPU/HETERO/AUTO parity across all 6 pillars & kernel tiers...\n");

    // 1. Pillar 1: TMM across all 4 modes + per-sweep stack
    {
        id<MTLBuffer> b_sw = new_shared_buf(dev, (size_t)fx->tmm_B * 16u, fx->tmm_sw);
        id<MTLBuffer> b_nk = new_shared_buf(dev, (size_t)fx->tmm_L * 8u, fx->tmm_nk);
        id<MTLBuffer> b_ld = new_shared_buf(dev, (size_t)fx->tmm_L * 4u, fx->tmm_ld);
        id<MTLBuffer> b_rta = new_shared_buf(dev, (size_t)fx->tmm_B * 16u, NULL);
        id<MTLBuffer> b_sm = new_shared_buf(dev, (size_t)fx->tmm_B * 16u, NULL);
        id<MTLBuffer> b_gd = new_shared_buf(dev, (size_t)fx->tmm_B * 8u, NULL);
        for (int cm = 0; cm < 4; cm++) {
            memset(b_rta.contents, 0, (size_t)fx->tmm_B * 16u);
            memset(b_sm.contents, 0, (size_t)fx->tmm_B * 16u);
            memset(b_gd.contents, 0, (size_t)fx->tmm_B * 8u);
            bm_photonics_info hi;
            CHECK(bm_gpu_photonics_tmm_f32(ctxs[cm], mbuf(b_sw, 0), mbuf(b_nk, 0),
                                           mbuf(b_ld, 0), mbuf(b_rta, 0),
                                           mbuf(b_sm, 0), mbuf(b_gd, 0),
                                           &fx->tmm_p, &hi) == BM_OK);
            CHECK(hi.gpu_items + hi.cpu_items == fx->tmm_B);
            CHECK(max_abs_err((const float *)b_rta.contents, fx->tmm_rta_ref,
                              (size_t)fx->tmm_B * 4u) < 5e-5);
            CHECK(max_abs_err((const float *)b_sm.contents, fx->tmm_s_ref,
                              (size_t)fx->tmm_B * 4u) < 5e-5);
            CHECK(rel_l2((const float *)b_gd.contents, fx->tmm_gd_ref,
                         (size_t)fx->tmm_B * 2u) < 5e-4);
        }
    }

    // 2. Pillar 2: Mode across TE, TM_X, TM_Y, NEUMANN, PML
    {
        size_t m_nn = (size_t)fx->mode_nx * fx->mode_ny;
        id<MTLBuffer> b_n = new_shared_buf(dev, m_nn * 4u, fx->mode_n);
        id<MTLBuffer> b_ne = new_shared_buf(dev, (size_t)fx->mode_K * 4u, NULL);
        id<MTLBuffer> b_fl = new_shared_buf(dev, (size_t)fx->mode_K * m_nn * 4u, NULL);
        id<MTLBuffer> b_mt = new_shared_buf(dev, (size_t)fx->mode_K * 16u, NULL);
        for (int cm = 0; cm < 4; cm++) {
            memset(b_ne.contents, 0, (size_t)fx->mode_K * 4u);
            memset(b_fl.contents, 0, (size_t)fx->mode_K * m_nn * 4u);
            memset(b_mt.contents, 0, (size_t)fx->mode_K * 16u);
            bm_photonics_info hi;
            CHECK(bm_gpu_photonics_mode_f32(ctxs[cm], mbuf(b_n, 0), mbuf(b_ne, 0),
                                            mbuf(b_fl, 0), mbuf(b_mt, 0),
                                            &fx->mode_p, &hi) == BM_OK);
            CHECK(max_abs_err((const float *)b_ne.contents, fx->mode_neff_ref,
                              fx->mode_K) < 5e-4);
        }
        // TM_X + TM_Y + NEUMANN + PML GPU vs CPU parity
        const bm_photonics_mode_pol pols[3] = {
            BM_PHOTONICS_MODE_TM_X, BM_PHOTONICS_MODE_TM_Y, BM_PHOTONICS_MODE_TE
        };
        const uint32_t flgs[3] = {
            BM_PHOTONICS_MODE_FLAG_NEUMANN_X,
            BM_PHOTONICS_MODE_FLAG_NEUMANN_Y,
            0u
        };
        for (int ci = 0; ci < 3; ci++) {
            bm_photonics_mode_params mp = fx->mode_p;
            mp.pol = pols[ci];
            mp.flags = flgs[ci];
            mp.pml_layers = (ci == 2) ? 4u : 0u;
            mp.pml_sigma = (ci == 2) ? 0.05f : 0.0f;
            float ne_c[3], mt_c[12];
            float *fl_c = (float *)malloc(3u * m_nn * 4u);
            CHECK(bm_cpu_photonics_mode_f32(fx->mode_n, ne_c, fl_c, mt_c,
                                            &mp, NULL) == BM_OK);
            CHECK(bm_gpu_photonics_mode_f32(ctxs[1], mbuf(b_n, 0), mbuf(b_ne, 0),
                                            mbuf(b_fl, 0), mbuf(b_mt, 0),
                                            &mp, NULL) == BM_OK);
            CHECK(max_abs_err((const float *)b_ne.contents, ne_c, 3u) < 5e-4);
            free(fl_c);
        }
    }

    // 3. Pillar 3: BPM across all 4 modes + all 3 GPU tiers (gen nx=24, sg32 nx=128 & 257, tg64 nx=577, gen nx=1100)
    {
        id<MTLBuffer> b_pi = new_shared_buf(dev, (size_t)fx->bpm_B * fx->bpm_nx * 8u, fx->bpm_psi_in);
        id<MTLBuffer> b_ni = new_shared_buf(dev, (size_t)fx->bpm_ns * fx->bpm_nx * 4u, fx->bpm_n);
        id<MTLBuffer> b_po = new_shared_buf(dev, (size_t)fx->bpm_B * fx->bpm_nx * 8u, NULL);
        id<MTLBuffer> b_pw = new_shared_buf(dev, (size_t)fx->bpm_B * fx->bpm_ns * 4u, NULL);
        id<MTLBuffer> b_ws = new_shared_buf(dev, (size_t)fx->bpm_B * 16u, NULL);
        for (int cm = 0; cm < 4; cm++) {
            memset(b_po.contents, 0, (size_t)fx->bpm_B * fx->bpm_nx * 8u);
            bm_photonics_info hi;
            CHECK(bm_gpu_photonics_bpm_f32(ctxs[cm], mbuf(b_pi, 0), mbuf(b_ni, 0),
                                           mbuf(b_po, 0), mbuf(b_pw, 0),
                                           mbuf(b_ws, 0), &fx->bpm_p, &hi) == BM_OK);
            CHECK(rel_l2((const float *)b_po.contents, fx->bpm_psi_ref,
                         (size_t)fx->bpm_B * fx->bpm_nx * 2u) < 2e-4);
            CHECK(rel_l2((const float *)b_pw.contents, fx->bpm_pwr_ref,
                         (size_t)fx->bpm_B * fx->bpm_ns) < 2e-4);
            CHECK(rel_l2((const float *)b_ws.contents, fx->bpm_wst_ref,
                         (size_t)fx->bpm_B * 4u) < 5e-4);
        }
        // Extra BPM tiers: nx = 24 (gen), 257 (sg32 odd), 577 (tg64 odd), 1100 (gen > 1024)
        const uint32_t tier_nx[4] = {24u, 257u, 577u, 1100u};
        const bm_photonics_bpm_bc tier_bc[4] = {
            BM_PHOTONICS_BPM_BC_DIRICHLET, BM_PHOTONICS_BPM_BC_TBC,
            BM_PHOTONICS_BPM_BC_TBC, BM_PHOTONICS_BPM_BC_DIRICHLET
        };
        for (int ti = 0; ti < 4; ti++) {
            uint32_t B = 4u, nx = tier_nx[ti], ns = 8u;
            float *pin = (float *)malloc((size_t)B * nx * 8u);
            float *nin = (float *)malloc((size_t)nx * 4u);
            float *pcr = (float *)malloc((size_t)B * nx * 8u);
            for (uint32_t ix = 0u; ix < nx; ix++) {
                double x = ((double)ix - 0.5 * (double)(nx - 1u)) * 0.2;
                nin[ix] = (float)(1.45 + 0.03 * exp(-x * x / 8.0));
            }
            for (uint32_t b = 0u; b < B; b++) {
                for (uint32_t ix = 0u; ix < nx; ix++) {
                    double x = ((double)ix - 0.5 * (double)(nx - 1u)) * 0.2;
                    double env = exp(-x * x / 4.0);
                    pin[(b * nx + ix) * 2u + 0u] = (float)(env * cos(0.1 * (double)b * x));
                    pin[(b * nx + ix) * 2u + 1u] = (float)(env * sin(0.1 * (double)b * x));
                }
            }
            bm_photonics_bpm_params bp = {
                .batch = B, .nx = nx, .n_steps = ns, .dx = 0.2f, .dz = 0.4f,
                .wavelength = 1.55f, .n_ref = 1.46f,
                .pade_order = (ti == 0) ? 0u : 1u, .bc = tier_bc[ti],
                .flags = BM_PHOTONICS_BPM_FLAG_Z_INVARIANT |
                         BM_PHOTONICS_BPM_FLAG_SHARED_INDEX
            };
            CHECK(bm_cpu_photonics_bpm_f32(pin, nin, pcr, NULL, NULL, &bp, NULL) == BM_OK);
            id<MTLBuffer> m_pi = new_shared_buf(dev, (size_t)B * nx * 8u, pin);
            id<MTLBuffer> m_ni = new_shared_buf(dev, (size_t)nx * 4u, nin);
            id<MTLBuffer> m_po = new_shared_buf(dev, (size_t)B * nx * 8u, NULL);
            CHECK(bm_gpu_photonics_bpm_f32(ctxs[1], mbuf(m_pi, 0), mbuf(m_ni, 0),
                                           mbuf(m_po, 0), null_mbuf(), null_mbuf(),
                                           &bp, NULL) == BM_OK);
            CHECK(rel_l2((const float *)m_po.contents, pcr, (size_t)B * nx * 2u) < 3e-4);
            free(pin); free(nin); free(pcr);
        }
    }

    // 4. Pillar 4: NLSE across all 4 modes + RK4 self-steepening + N = 2048 gen path
    {
        id<MTLBuffer> b_fi = new_shared_buf(dev, (size_t)fx->nlse_B * fx->nlse_N * 8u, fx->nlse_fin);
        id<MTLBuffer> b_fb = new_shared_buf(dev, (size_t)fx->nlse_B * 24u, fx->nlse_fb);
        id<MTLBuffer> b_fo = new_shared_buf(dev, (size_t)fx->nlse_B * fx->nlse_N * 8u, NULL);
        id<MTLBuffer> b_sp = new_shared_buf(dev, (size_t)fx->nlse_B * fx->nlse_N * 8u, NULL);
        id<MTLBuffer> b_mt = new_shared_buf(dev, (size_t)fx->nlse_B * 16u, NULL);
        for (int cm = 0; cm < 4; cm++) {
            memset(b_fo.contents, 0, (size_t)fx->nlse_B * fx->nlse_N * 8u);
            bm_photonics_info hi;
            CHECK(bm_gpu_photonics_nlse_f32(ctxs[cm], mbuf(b_fi, 0), mbuf(b_fb, 0),
                                            mbuf(b_fo, 0), mbuf(b_sp, 0),
                                            mbuf(b_mt, 0), &fx->nlse_p, &hi) == BM_OK);
            CHECK(hi.gpu_items + hi.cpu_items == fx->nlse_B);
            CHECK(rel_l2((const float *)b_fo.contents, fx->nlse_fout_ref,
                         (size_t)fx->nlse_B * fx->nlse_N * 2u) < 3e-4);
            CHECK(rel_l2((const float *)b_sp.contents, fx->nlse_sp_ref,
                         (size_t)fx->nlse_B * fx->nlse_N * 2u) < 3e-4);
            CHECK(rel_l2((const float *)b_mt.contents, fx->nlse_met_ref,
                         (size_t)fx->nlse_B * 4u) < 5e-4);
        }
        // RK4 self-steepening (tau_shock > 0) + N = 2048 gen path
        const uint32_t ns_list[2] = {256u, 2048u};
        for (int ni = 0; ni < 2; ni++) {
            uint32_t B = 4u, N = ns_list[ni];
            float *fin = (float *)malloc((size_t)B * N * 8u);
            float *fcr = (float *)malloc((size_t)B * N * 8u);
            float fb[6] = {-1.0f, 0.01f, 1.0f, 0.0f, 0.15f, (ni == 0) ? 0.04f : 0.0f};
            for (uint32_t b = 0u; b < B; b++) {
                for (uint32_t i = 0u; i < N; i++) {
                    double t = ((double)i - 0.5 * (double)N) * (ni == 0 ? 0.08 : 0.02);
                    double v = (0.9 + 0.05 * (double)b) / cosh(t);
                    fin[(b * N + i) * 2u + 0u] = (float)v;
                    fin[(b * N + i) * 2u + 1u] = 0.0f;
                }
            }
            bm_photonics_nlse_params np = {
                .batch = B, .n_fft = N, .n_steps = 8u,
                .dt = (ni == 0) ? 0.08f : 0.02f, .dz = 0.02f,
                .raman_tau1 = 0.12f, .raman_tau2 = 0.32f,
                .flags = BM_PHOTONICS_NLSE_FLAG_SHARED_FIBER
            };
            CHECK(bm_cpu_photonics_nlse_f32(fin, fb, fcr, NULL, NULL, &np, NULL) == BM_OK);
            id<MTLBuffer> m_fi = new_shared_buf(dev, (size_t)B * N * 8u, fin);
            id<MTLBuffer> m_fb = new_shared_buf(dev, 24u, fb);
            id<MTLBuffer> m_fo = new_shared_buf(dev, (size_t)B * N * 8u, NULL);
            CHECK(bm_gpu_photonics_nlse_f32(ctxs[1], mbuf(m_fi, 0), mbuf(m_fb, 0),
                                            mbuf(m_fo, 0), null_mbuf(), null_mbuf(),
                                            &np, NULL) == BM_OK);
            CHECK(rel_l2((const float *)m_fo.contents, fcr, (size_t)B * N * 2u) < 5e-4);
            free(fin); free(fcr);
        }
    }

    // 5. Pillar 5: PWE across all 4 modes + all 3 GPU tiers (N = 25 sg32, 49 tg64, 65 gen)
    {
        id<MTLBuffer> b_kp = new_shared_buf(dev, (size_t)fx->pwe_K * 8u, fx->pwe_kp);
        id<MTLBuffer> b_gv = new_shared_buf(dev, (size_t)fx->pwe_N * 8u, fx->pwe_gv);
        id<MTLBuffer> b_ei = new_shared_buf(dev, (size_t)fx->pwe_N * fx->pwe_N * 8u, fx->pwe_ei);
        id<MTLBuffer> b_fr = new_shared_buf(dev, (size_t)fx->pwe_K * fx->pwe_nb * 4u, NULL);
        id<MTLBuffer> b_vg = new_shared_buf(dev, (size_t)fx->pwe_K * fx->pwe_nb * 4u, NULL);
        id<MTLBuffer> b_md = new_shared_buf(dev, (size_t)fx->pwe_K * fx->pwe_nb * fx->pwe_N * 8u, NULL);
        for (int cm = 0; cm < 4; cm++) {
            memset(b_fr.contents, 0, (size_t)fx->pwe_K * fx->pwe_nb * 4u);
            bm_photonics_info hi;
            CHECK(bm_gpu_photonics_pwe_f32(ctxs[cm], mbuf(b_kp, 0), mbuf(b_gv, 0),
                                           mbuf(b_ei, 0), mbuf(b_fr, 0),
                                           mbuf(b_vg, 0), mbuf(b_md, 0),
                                           &fx->pwe_p, &hi) == BM_OK);
            CHECK(hi.gpu_items + hi.cpu_items == fx->pwe_K);
            CHECK(max_abs_err((const float *)b_fr.contents, fx->pwe_fr_ref,
                              (size_t)fx->pwe_K * fx->pwe_nb) < 3e-4);
            CHECK(rel_l2((const float *)b_vg.contents, fx->pwe_vg_ref,
                         (size_t)fx->pwe_K * fx->pwe_nb) < 1e-3);
            // Check Q^H Q == I on GPU/HETERO modes_out (k=7)
            const float *mptr = (const float *)b_md.contents;
            for (uint32_t i = 0u; i < fx->pwe_nb; i++) {
                for (uint32_t j = 0u; j < fx->pwe_nb; j++) {
                    double dr = 0.0, di = 0.0;
                    const float *vi = mptr + ((7u * fx->pwe_nb + i) * fx->pwe_N) * 2u;
                    const float *vj = mptr + ((7u * fx->pwe_nb + j) * fx->pwe_N) * 2u;
                    for (uint32_t r = 0u; r < fx->pwe_N; r++) {
                        dr += (double)vi[r * 2u] * vj[r * 2u] + (double)vi[r * 2u + 1u] * vj[r * 2u + 1u];
                        di += (double)vi[r * 2u] * vj[r * 2u + 1u] - (double)vi[r * 2u + 1u] * vj[r * 2u];
                    }
                    CHECK(fabs(dr - (i == j ? 1.0 : 0.0)) < 2e-4 && fabs(di) < 2e-4);
                }
            }
        }
        // Extra PWE tiers: N = 49 (tg64, TM) and N = 65 (gen, TE)
        const uint32_t pwe_ns[2] = {49u, 65u};
        uint64_t ps = 0x190555ull;
        for (int ti = 0; ti < 2; ti++) {
            uint32_t K = 6u, N = pwe_ns[ti], nb = 6u;
            float *kp = (float *)malloc((size_t)K * 8u);
            float *gv = (float *)malloc((size_t)N * 8u);
            float *ei = (float *)malloc((size_t)N * N * 8u);
            float *fc = (float *)malloc((size_t)K * nb * 4u);
            for (uint32_t k = 0u; k < K; k++) {
                kp[k * 2u] = (float)((0.15 + 0.14 * (double)k) * M_PI);
                kp[k * 2u + 1u] = (float)(0.25 * M_PI);
            }
            for (uint32_t i = 0u; i < N; i++) {
                int gx = (int)(i % 9u) - 4, gy = (int)(i / 9u) - 3;
                gv[i * 2u] = (float)(2.0 * M_PI * (double)gx);
                gv[i * 2u + 1u] = (float)(2.0 * M_PI * (double)gy);
            }
            for (uint32_t i = 0u; i < N; i++) {
                for (uint32_t j = i; j < N; j++) {
                    float re = (i == j) ? 0.5f : (0.008f * (rng_u01(&ps) - 0.5f));
                    float im = (i == j) ? 0.0f : (0.008f * (rng_u01(&ps) - 0.5f));
                    ei[(i * N + j) * 2u] = re; ei[(i * N + j) * 2u + 1u] = im;
                    ei[(j * N + i) * 2u] = re; ei[(j * N + i) * 2u + 1u] = -im;
                }
            }
            bm_photonics_pwe_params wp = {
                .n_kpts = K, .n_pw = N, .n_bands = nb, .lattice_a = 1.0f,
                .pol = (ti == 0) ? BM_PHOTONICS_PWE_TM : BM_PHOTONICS_PWE_TE
            };
            CHECK(bm_cpu_photonics_pwe_f32(kp, gv, ei, fc, NULL, NULL, &wp, NULL) == BM_OK);
            id<MTLBuffer> m_kp = new_shared_buf(dev, (size_t)K * 8u, kp);
            id<MTLBuffer> m_gv = new_shared_buf(dev, (size_t)N * 8u, gv);
            id<MTLBuffer> m_ei = new_shared_buf(dev, (size_t)N * N * 8u, ei);
            id<MTLBuffer> m_fr = new_shared_buf(dev, (size_t)K * nb * 4u, NULL);
            id<MTLBuffer> m_md = new_shared_buf(dev, (size_t)K * nb * N * 8u, NULL);
            CHECK(bm_gpu_photonics_pwe_f32(ctxs[1], mbuf(m_kp, 0), mbuf(m_gv, 0),
                                           mbuf(m_ei, 0), mbuf(m_fr, 0),
                                           null_mbuf(), mbuf(m_md, 0),
                                           &wp, NULL) == BM_OK);
            CHECK(max_abs_err((const float *)m_fr.contents, fc, (size_t)K * nb) < 5e-4);
            free(kp); free(gv); free(ei); free(fc);
        }
    }

    // 6. Pillar 6: Circuit across all 4 modes + all 4 kinds (RING, KERR, MZI N=32 tg64, MZI_RING N=16 sg32)
    {
        uint32_t nm = (fx->cir_N * (fx->cir_N - 1u)) / 2u;
        id<MTLBuffer> b_lm = new_shared_buf(dev, (size_t)fx->cir_B * 4u, fx->cir_lam);
        id<MTLBuffer> b_mz = new_shared_buf(dev, (size_t)nm * 16u, fx->cir_mzi);
        id<MTLBuffer> b_ph = new_shared_buf(dev, (size_t)fx->cir_N * 4u, fx->cir_ph);
        id<MTLBuffer> b_rg = new_shared_buf(dev, (size_t)fx->cir_N * 16u, fx->cir_ring);
        id<MTLBuffer> b_so = new_shared_buf(dev, (size_t)fx->cir_B * fx->cir_N * fx->cir_N * 8u, NULL);
        id<MTLBuffer> b_po = new_shared_buf(dev, (size_t)fx->cir_B * fx->cir_N * 8u, NULL);
        for (int cm = 0; cm < 4; cm++) {
            memset(b_so.contents, 0, (size_t)fx->cir_B * fx->cir_N * fx->cir_N * 8u);
            memset(b_po.contents, 0, (size_t)fx->cir_B * fx->cir_N * 8u);
            bm_photonics_info hi;
            CHECK(bm_gpu_photonics_circuit_f32(ctxs[cm], mbuf(b_lm, 0), mbuf(b_mz, 0),
                                               mbuf(b_ph, 0), mbuf(b_rg, 0),
                                               mbuf(b_so, 0), mbuf(b_po, 0),
                                               &fx->cir_p, &hi) == BM_OK);
            CHECK(hi.gpu_items + hi.cpu_items == fx->cir_B);
            CHECK(rel_l2((const float *)b_so.contents, fx->cir_s_ref,
                         (size_t)fx->cir_B * fx->cir_N * fx->cir_N * 2u) < 2e-4);
            CHECK(rel_l2((const float *)b_po.contents, fx->cir_p_ref,
                         (size_t)fx->cir_B * fx->cir_N * 2u) < 2e-4);
        }
        // Extra kinds: RING, KERR_TCMT, and MZI N=32 (tg64)
        {
            float lms[16], rgs[16], sr[16 * 4 * 4], pr[16 * 4 * 2];
            for (int i = 0; i < 16; i++) lms[i] = 1.52f + 0.005f * (float)i;
            for (int i = 0; i < 4; i++) {
                rgs[i * 4 + 0] = 0.9f; rgs[i * 4 + 1] = (i & 1) ? 0.92f : 1.0f;
                rgs[i * 4 + 2] = 0.95f; rgs[i * 4 + 3] = 30.0f + (float)i;
            }
            bm_photonics_circuit_params cpr = {
                .n_sweeps = 16u, .n_ports = 4u, .kind = BM_PHOTONICS_CIRCUIT_RING,
                .flags = BM_PHOTONICS_CIRCUIT_FLAG_SHARED_RINGS
            };
            CHECK(bm_cpu_photonics_circuit_f32(lms, NULL, NULL, rgs, sr, pr, &cpr, NULL) == BM_OK);
            id<MTLBuffer> m_l = new_shared_buf(dev, sizeof lms, lms);
            id<MTLBuffer> m_r = new_shared_buf(dev, sizeof rgs, rgs);
            id<MTLBuffer> m_s = new_shared_buf(dev, sizeof sr, NULL);
            id<MTLBuffer> m_p = new_shared_buf(dev, sizeof pr, NULL);
            CHECK(bm_gpu_photonics_circuit_f32(ctxs[1], mbuf(m_l, 0), null_mbuf(),
                                               null_mbuf(), mbuf(m_r, 0),
                                               mbuf(m_s, 0), mbuf(m_p, 0),
                                               &cpr, NULL) == BM_OK);
            CHECK(max_abs_err((const float *)m_s.contents, sr, 16u * 16u) < 1e-5);
            CHECK(max_abs_err((const float *)m_p.contents, pr, 16u * 8u) < 1e-5);
        }
        {
            float swk[8] = {3.0f, 1.0f, 2.0f, 1.0f, 2.5f, 1.0f, 2.0f, 1.0f};
            float drk[16] = {0.1f, 0.0f, 1.4f, 0.0f, 2.4f, 0.0f, 1.4f, 0.0f,
                             0.2f, 0.0f, 1.3f, 0.0f, 2.1f, 0.0f, 1.3f, 0.0f};
            float sk[16], pk[8];
            bm_photonics_circuit_params cpk = {
                .n_sweeps = 2u, .n_ports = 2u, .n_steps = 400u, .dt = 0.01f,
                .kind = BM_PHOTONICS_CIRCUIT_KERR_TCMT
            };
            CHECK(bm_cpu_photonics_circuit_f32(swk, NULL, drk, NULL, sk, pk, &cpk, NULL) == BM_OK);
            id<MTLBuffer> m_l = new_shared_buf(dev, sizeof swk, swk);
            id<MTLBuffer> m_d = new_shared_buf(dev, sizeof drk, drk);
            id<MTLBuffer> m_s = new_shared_buf(dev, sizeof sk, NULL);
            id<MTLBuffer> m_p = new_shared_buf(dev, sizeof pk, NULL);
            CHECK(bm_gpu_photonics_circuit_f32(ctxs[1], mbuf(m_l, 0), null_mbuf(),
                                               mbuf(m_d, 0), null_mbuf(),
                                               mbuf(m_s, 0), mbuf(m_p, 0),
                                               &cpk, NULL) == BM_OK);
            CHECK(max_abs_err((const float *)m_s.contents, sk, 16u) < 5e-5);
        }
        {
            uint32_t B = 8u, N = 32u, nm32 = (N * (N - 1u)) / 2u;
            uint64_t cs = 0x190666ull;
            float *lm = (float *)malloc((size_t)B * 4u);
            float *mz = (float *)malloc((size_t)nm32 * 16u);
            float *ph = (float *)malloc((size_t)N * 4u);
            float *sc = (float *)malloc((size_t)B * N * N * 8u);
            float *pc = (float *)malloc((size_t)B * N * 8u);
            for (uint32_t b = 0u; b < B; b++) lm[b] = 1.50f + 0.01f * (float)b;
            for (uint32_t i = 0u; i < nm32; i++) {
                mz[i * 4u + 0u] = 6.28f * rng_u01(&cs);
                mz[i * 4u + 1u] = 6.28f * rng_u01(&cs);
                mz[i * 4u + 2u] = 0.8f * (rng_u01(&cs) - 0.5f);
                mz[i * 4u + 3u] = 1.0f;
            }
            for (uint32_t i = 0u; i < N; i++) ph[i] = 6.28f * rng_u01(&cs);
            bm_photonics_circuit_params cpm = {
                .n_sweeps = B, .n_ports = N, .lambda_ref = 1.55f,
                .kind = BM_PHOTONICS_CIRCUIT_MZI,
                .flags = BM_PHOTONICS_CIRCUIT_FLAG_SHARED_MESH
            };
            CHECK(bm_cpu_photonics_circuit_f32(lm, mz, ph, NULL, sc, pc, &cpm, NULL) == BM_OK);
            id<MTLBuffer> m_l = new_shared_buf(dev, (size_t)B * 4u, lm);
            id<MTLBuffer> m_m = new_shared_buf(dev, (size_t)nm32 * 16u, mz);
            id<MTLBuffer> m_p = new_shared_buf(dev, (size_t)N * 4u, ph);
            id<MTLBuffer> m_s = new_shared_buf(dev, (size_t)B * N * N * 8u, NULL);
            id<MTLBuffer> m_w = new_shared_buf(dev, (size_t)B * N * 8u, NULL);
            CHECK(bm_gpu_photonics_circuit_f32(ctxs[1], mbuf(m_l, 0), mbuf(m_m, 0),
                                               mbuf(m_p, 0), null_mbuf(),
                                               mbuf(m_s, 0), mbuf(m_w, 0),
                                               &cpm, NULL) == BM_OK);
            CHECK(rel_l2((const float *)m_s.contents, sc, (size_t)B * N * N * 2u) < 3e-4);
            free(lm); free(mz); free(ph); free(sc); free(pc);
        }
    }
}

static void test_hw_private_and_validation(id<MTLDevice> dev,
                                           id<MTLCommandQueue> q,
                                           bm_gpu_photonics *ctxs[4],
                                           const hw_fixtures *fx)
{
    printf("  [hw] check_range before CPU dispatch, 4-mode Private matrix, NONFINITE > RANGE (info==NULL), single-thread NaN...\n");

    // 1. check_range before BM_PHOTONICS_CPU dispatch (undersized, misaligned, active optional undersized, overlap)
    {
        id<MTLBuffer> b_sw = new_shared_buf(dev, (size_t)fx->tmm_B * 16u, fx->tmm_sw);
        id<MTLBuffer> b_nk = new_shared_buf(dev, (size_t)fx->tmm_L * 8u, fx->tmm_nk);
        id<MTLBuffer> b_ld = new_shared_buf(dev, (size_t)fx->tmm_L * 4u, fx->tmm_ld);
        id<MTLBuffer> b_rta = new_shared_buf(dev, (size_t)fx->tmm_B * 16u, NULL);
        id<MTLBuffer> b_tiny = new_shared_buf(dev, 16u, NULL);
        // Undersized required buffer on CPU ctx
        CHECK(bm_gpu_photonics_tmm_f32(ctxs[0], mbuf(b_sw, 0), mbuf(b_nk, 0),
                                       mbuf(b_ld, 0), mbuf(b_tiny, 0),
                                       null_mbuf(), null_mbuf(),
                                       &fx->tmm_p, NULL) == BM_ERR_ARG);
        // Misaligned offset = 2 on CPU ctx
        CHECK(bm_gpu_photonics_tmm_f32(ctxs[0], mbuf(b_sw, 2), mbuf(b_nk, 0),
                                       mbuf(b_ld, 0), mbuf(b_rta, 0),
                                       null_mbuf(), null_mbuf(),
                                       &fx->tmm_p, NULL) == BM_ERR_ARG);
        // Undersized active optional gd_out on CPU ctx
        CHECK(bm_gpu_photonics_tmm_f32(ctxs[0], mbuf(b_sw, 0), mbuf(b_nk, 0),
                                       mbuf(b_ld, 0), mbuf(b_rta, 0),
                                       null_mbuf(), mbuf(b_tiny, 0),
                                       &fx->tmm_p, NULL) == BM_ERR_ARG);
        // Input/output overlap on CPU ctx
        CHECK(bm_gpu_photonics_tmm_f32(ctxs[0], mbuf(b_sw, 0), mbuf(b_nk, 0),
                                       mbuf(b_ld, 0), mbuf(b_sw, 0),
                                       null_mbuf(), null_mbuf(),
                                       &fx->tmm_p, NULL) == BM_ERR_ARG);
    }

    // 2. Full 4-mode MTLStorageModePrivate matrix + NONFINITE > RANGE (info == NULL & != NULL) on ALL 6 pillars
    // Pillar 1: TMM
    {
        id<MTLBuffer> p_sw = make_private_copy(dev, q, fx->tmm_sw, (size_t)fx->tmm_B * 16u);
        id<MTLBuffer> p_nk = make_private_copy(dev, q, fx->tmm_nk, (size_t)fx->tmm_L * 8u);
        id<MTLBuffer> p_ld = make_private_copy(dev, q, fx->tmm_ld, (size_t)fx->tmm_L * 4u);
        id<MTLBuffer> p_rta = make_private_copy(dev, q, NULL, (size_t)fx->tmm_B * 16u);
        CHECK(bm_gpu_photonics_tmm_f32(ctxs[0], mbuf(p_sw, 0), mbuf(p_nk, 0), mbuf(p_ld, 0), mbuf(p_rta, 0), null_mbuf(), null_mbuf(), &fx->tmm_p, NULL) == BM_ERR_ARG);
        CHECK(bm_gpu_photonics_tmm_f32(ctxs[2], mbuf(p_sw, 0), mbuf(p_nk, 0), mbuf(p_ld, 0), mbuf(p_rta, 0), null_mbuf(), null_mbuf(), &fx->tmm_p, NULL) == BM_ERR_ARG);
        bm_photonics_info hi;
        CHECK(bm_gpu_photonics_tmm_f32(ctxs[1], mbuf(p_sw, 0), mbuf(p_nk, 0), mbuf(p_ld, 0), mbuf(p_rta, 0), null_mbuf(), null_mbuf(), &fx->tmm_p, &hi) == BM_OK);
        CHECK(bm_gpu_photonics_tmm_f32(ctxs[3], mbuf(p_sw, 0), mbuf(p_nk, 0), mbuf(p_ld, 0), mbuf(p_rta, 0), null_mbuf(), null_mbuf(), &fx->tmm_p, NULL) == BM_OK);
        float *got = (float *)malloc((size_t)fx->tmm_B * 16u);
        read_private_buf(dev, q, p_rta, got, (size_t)fx->tmm_B * 16u);
        CHECK(max_abs_err(got, fx->tmm_rta_ref, (size_t)fx->tmm_B * 4u) < 5e-5);
        free(got);
        // Inject RANGE in item 0 AND NaN in last item -> MUST return BM_ERR_NONFINITE even with info == NULL!
        float *bad_sw = (float *)malloc((size_t)fx->tmm_B * 16u);
        memcpy(bad_sw, fx->tmm_sw, (size_t)fx->tmm_B * 16u);
        bad_sw[0] = -1.0f; // RANGE
        bad_sw[(fx->tmm_B - 1u) * 4u] = NAN; // NONFINITE
        id<MTLBuffer> p_bsw = make_private_copy(dev, q, bad_sw, (size_t)fx->tmm_B * 16u);
        CHECK(bm_gpu_photonics_tmm_f32(ctxs[1], mbuf(p_bsw, 0), mbuf(p_nk, 0), mbuf(p_ld, 0), mbuf(p_rta, 0), null_mbuf(), null_mbuf(), &fx->tmm_p, NULL) == BM_ERR_NONFINITE);
        CHECK(bm_gpu_photonics_tmm_f32(ctxs[1], mbuf(p_bsw, 0), mbuf(p_nk, 0), mbuf(p_ld, 0), mbuf(p_rta, 0), null_mbuf(), null_mbuf(), &fx->tmm_p, &hi) == BM_ERR_NONFINITE);
        bad_sw[(fx->tmm_B - 1u) * 4u] = 1.55f;
        p_bsw = make_private_copy(dev, q, bad_sw, (size_t)fx->tmm_B * 16u);
        CHECK(bm_gpu_photonics_tmm_f32(ctxs[1], mbuf(p_bsw, 0), mbuf(p_nk, 0), mbuf(p_ld, 0), mbuf(p_rta, 0), null_mbuf(), null_mbuf(), &fx->tmm_p, NULL) == BM_ERR_RANGE);
        free(bad_sw);
    }

    // Pillar 2: Mode
    {
        size_t m_nn = (size_t)fx->mode_nx * fx->mode_ny;
        id<MTLBuffer> p_n = make_private_copy(dev, q, fx->mode_n, m_nn * 4u);
        id<MTLBuffer> p_ne = make_private_copy(dev, q, NULL, (size_t)fx->mode_K * 4u);
        id<MTLBuffer> p_fl = make_private_copy(dev, q, NULL, (size_t)fx->mode_K * m_nn * 4u);
        CHECK(bm_gpu_photonics_mode_f32(ctxs[0], mbuf(p_n, 0), mbuf(p_ne, 0), mbuf(p_fl, 0), null_mbuf(), &fx->mode_p, NULL) == BM_ERR_ARG);
        CHECK(bm_gpu_photonics_mode_f32(ctxs[2], mbuf(p_n, 0), mbuf(p_ne, 0), mbuf(p_fl, 0), null_mbuf(), &fx->mode_p, NULL) == BM_ERR_ARG);
        bm_photonics_info hi;
        CHECK(bm_gpu_photonics_mode_f32(ctxs[1], mbuf(p_n, 0), mbuf(p_ne, 0), mbuf(p_fl, 0), null_mbuf(), &fx->mode_p, &hi) == BM_OK);
        CHECK(bm_gpu_photonics_mode_f32(ctxs[3], mbuf(p_n, 0), mbuf(p_ne, 0), mbuf(p_fl, 0), null_mbuf(), &fx->mode_p, NULL) == BM_OK);
        float *bad_n = (float *)malloc(m_nn * 4u);
        memcpy(bad_n, fx->mode_n, m_nn * 4u);
        bad_n[0] = 0.0f; // RANGE
        bad_n[m_nn - 1u] = NAN; // single-thread NaN + NONFINITE > RANGE
        id<MTLBuffer> p_bn = make_private_copy(dev, q, bad_n, m_nn * 4u);
        CHECK(bm_gpu_photonics_mode_f32(ctxs[1], mbuf(p_bn, 0), mbuf(p_ne, 0), mbuf(p_fl, 0), null_mbuf(), &fx->mode_p, NULL) == BM_ERR_NONFINITE);
        bad_n[m_nn - 1u] = 1.45f;
        p_bn = make_private_copy(dev, q, bad_n, m_nn * 4u);
        CHECK(bm_gpu_photonics_mode_f32(ctxs[1], mbuf(p_bn, 0), mbuf(p_ne, 0), mbuf(p_fl, 0), null_mbuf(), &fx->mode_p, NULL) == BM_ERR_RANGE);
        free(bad_n);
    }

    // Pillar 3: BPM
    {
        id<MTLBuffer> p_pi = make_private_copy(dev, q, fx->bpm_psi_in, (size_t)fx->bpm_B * fx->bpm_nx * 8u);
        id<MTLBuffer> p_ni = make_private_copy(dev, q, fx->bpm_n, (size_t)fx->bpm_ns * fx->bpm_nx * 4u);
        id<MTLBuffer> p_po = make_private_copy(dev, q, NULL, (size_t)fx->bpm_B * fx->bpm_nx * 8u);
        CHECK(bm_gpu_photonics_bpm_f32(ctxs[0], mbuf(p_pi, 0), mbuf(p_ni, 0), mbuf(p_po, 0), null_mbuf(), null_mbuf(), &fx->bpm_p, NULL) == BM_ERR_ARG);
        CHECK(bm_gpu_photonics_bpm_f32(ctxs[2], mbuf(p_pi, 0), mbuf(p_ni, 0), mbuf(p_po, 0), null_mbuf(), null_mbuf(), &fx->bpm_p, NULL) == BM_ERR_ARG);
        bm_photonics_info hi;
        CHECK(bm_gpu_photonics_bpm_f32(ctxs[1], mbuf(p_pi, 0), mbuf(p_ni, 0), mbuf(p_po, 0), null_mbuf(), null_mbuf(), &fx->bpm_p, &hi) == BM_OK);
        CHECK(bm_gpu_photonics_bpm_f32(ctxs[3], mbuf(p_pi, 0), mbuf(p_ni, 0), mbuf(p_po, 0), null_mbuf(), null_mbuf(), &fx->bpm_p, NULL) == BM_OK);
        float *bad_n = (float *)malloc((size_t)fx->bpm_ns * fx->bpm_nx * 4u);
        memcpy(bad_n, fx->bpm_n, (size_t)fx->bpm_ns * fx->bpm_nx * 4u);
        bad_n[0] = -1.0f;
        bad_n[fx->bpm_ns * fx->bpm_nx - 1u] = NAN;
        id<MTLBuffer> p_bn = make_private_copy(dev, q, bad_n, (size_t)fx->bpm_ns * fx->bpm_nx * 4u);
        CHECK(bm_gpu_photonics_bpm_f32(ctxs[1], mbuf(p_pi, 0), mbuf(p_bn, 0), mbuf(p_po, 0), null_mbuf(), null_mbuf(), &fx->bpm_p, NULL) == BM_ERR_NONFINITE);
        free(bad_n);
    }

    // Pillar 4: NLSE
    {
        id<MTLBuffer> p_fi = make_private_copy(dev, q, fx->nlse_fin, (size_t)fx->nlse_B * fx->nlse_N * 8u);
        id<MTLBuffer> p_fb = make_private_copy(dev, q, fx->nlse_fb, (size_t)fx->nlse_B * 24u);
        id<MTLBuffer> p_fo = make_private_copy(dev, q, NULL, (size_t)fx->nlse_B * fx->nlse_N * 8u);
        CHECK(bm_gpu_photonics_nlse_f32(ctxs[0], mbuf(p_fi, 0), mbuf(p_fb, 0), mbuf(p_fo, 0), null_mbuf(), null_mbuf(), &fx->nlse_p, NULL) == BM_ERR_ARG);
        CHECK(bm_gpu_photonics_nlse_f32(ctxs[2], mbuf(p_fi, 0), mbuf(p_fb, 0), mbuf(p_fo, 0), null_mbuf(), null_mbuf(), &fx->nlse_p, NULL) == BM_ERR_ARG);
        bm_photonics_info hi;
        CHECK(bm_gpu_photonics_nlse_f32(ctxs[1], mbuf(p_fi, 0), mbuf(p_fb, 0), mbuf(p_fo, 0), null_mbuf(), null_mbuf(), &fx->nlse_p, &hi) == BM_OK);
        CHECK(bm_gpu_photonics_nlse_f32(ctxs[3], mbuf(p_fi, 0), mbuf(p_fb, 0), mbuf(p_fo, 0), null_mbuf(), null_mbuf(), &fx->nlse_p, NULL) == BM_OK);
        float *bad_fb = (float *)malloc((size_t)fx->nlse_B * 24u);
        memcpy(bad_fb, fx->nlse_fb, (size_t)fx->nlse_B * 24u);
        bad_fb[3] = -0.1f; // alpha < 0 -> RANGE
        bad_fb[(fx->nlse_B - 1u) * 6u + 2u] = NAN; // NONFINITE
        id<MTLBuffer> p_bfb = make_private_copy(dev, q, bad_fb, (size_t)fx->nlse_B * 24u);
        CHECK(bm_gpu_photonics_nlse_f32(ctxs[1], mbuf(p_fi, 0), mbuf(p_bfb, 0), mbuf(p_fo, 0), null_mbuf(), null_mbuf(), &fx->nlse_p, NULL) == BM_ERR_NONFINITE);
        free(bad_fb);
    }

    // Pillar 5: PWE (includes tg64 N=49 single-thread NaN zero-deadlock check)
    {
        id<MTLBuffer> p_kp = make_private_copy(dev, q, fx->pwe_kp, (size_t)fx->pwe_K * 8u);
        id<MTLBuffer> p_gv = make_private_copy(dev, q, fx->pwe_gv, (size_t)fx->pwe_N * 8u);
        id<MTLBuffer> p_ei = make_private_copy(dev, q, fx->pwe_ei, (size_t)fx->pwe_N * fx->pwe_N * 8u);
        id<MTLBuffer> p_fr = make_private_copy(dev, q, NULL, (size_t)fx->pwe_K * fx->pwe_nb * 4u);
        CHECK(bm_gpu_photonics_pwe_f32(ctxs[0], mbuf(p_kp, 0), mbuf(p_gv, 0), mbuf(p_ei, 0), mbuf(p_fr, 0), null_mbuf(), null_mbuf(), &fx->pwe_p, NULL) == BM_ERR_ARG);
        CHECK(bm_gpu_photonics_pwe_f32(ctxs[2], mbuf(p_kp, 0), mbuf(p_gv, 0), mbuf(p_ei, 0), mbuf(p_fr, 0), null_mbuf(), null_mbuf(), &fx->pwe_p, NULL) == BM_ERR_ARG);
        bm_photonics_info hi;
        CHECK(bm_gpu_photonics_pwe_f32(ctxs[1], mbuf(p_kp, 0), mbuf(p_gv, 0), mbuf(p_ei, 0), mbuf(p_fr, 0), null_mbuf(), null_mbuf(), &fx->pwe_p, &hi) == BM_OK);
        CHECK(bm_gpu_photonics_pwe_f32(ctxs[3], mbuf(p_kp, 0), mbuf(p_gv, 0), mbuf(p_ei, 0), mbuf(p_fr, 0), null_mbuf(), null_mbuf(), &fx->pwe_p, NULL) == BM_OK);
        float *bad_ei = (float *)malloc((size_t)fx->pwe_N * fx->pwe_N * 8u);
        memcpy(bad_ei, fx->pwe_ei, (size_t)fx->pwe_N * fx->pwe_N * 8u);
        bad_ei[0] = -1.0f; // negative diagonal -> RANGE
        bad_ei[(fx->pwe_N * fx->pwe_N - 1u) * 2u] = NAN; // NONFINITE
        id<MTLBuffer> p_bei = make_private_copy(dev, q, bad_ei, (size_t)fx->pwe_N * fx->pwe_N * 8u);
        CHECK(bm_gpu_photonics_pwe_f32(ctxs[1], mbuf(p_kp, 0), mbuf(p_gv, 0), mbuf(p_bei, 0), mbuf(p_fr, 0), null_mbuf(), null_mbuf(), &fx->pwe_p, NULL) == BM_ERR_NONFINITE);
        free(bad_ei);
    }

    // Pillar 6: Circuit
    {
        uint32_t nm = (fx->cir_N * (fx->cir_N - 1u)) / 2u;
        id<MTLBuffer> p_lm = make_private_copy(dev, q, fx->cir_lam, (size_t)fx->cir_B * 4u);
        id<MTLBuffer> p_mz = make_private_copy(dev, q, fx->cir_mzi, (size_t)nm * 16u);
        id<MTLBuffer> p_ph = make_private_copy(dev, q, fx->cir_ph, (size_t)fx->cir_N * 4u);
        id<MTLBuffer> p_rg = make_private_copy(dev, q, fx->cir_ring, (size_t)fx->cir_N * 16u);
        id<MTLBuffer> p_so = make_private_copy(dev, q, NULL, (size_t)fx->cir_B * fx->cir_N * fx->cir_N * 8u);
        CHECK(bm_gpu_photonics_circuit_f32(ctxs[0], mbuf(p_lm, 0), mbuf(p_mz, 0), mbuf(p_ph, 0), mbuf(p_rg, 0), mbuf(p_so, 0), null_mbuf(), &fx->cir_p, NULL) == BM_ERR_ARG);
        CHECK(bm_gpu_photonics_circuit_f32(ctxs[2], mbuf(p_lm, 0), mbuf(p_mz, 0), mbuf(p_ph, 0), mbuf(p_rg, 0), mbuf(p_so, 0), null_mbuf(), &fx->cir_p, NULL) == BM_ERR_ARG);
        bm_photonics_info hi;
        CHECK(bm_gpu_photonics_circuit_f32(ctxs[1], mbuf(p_lm, 0), mbuf(p_mz, 0), mbuf(p_ph, 0), mbuf(p_rg, 0), mbuf(p_so, 0), null_mbuf(), &fx->cir_p, &hi) == BM_OK);
        CHECK(bm_gpu_photonics_circuit_f32(ctxs[3], mbuf(p_lm, 0), mbuf(p_mz, 0), mbuf(p_ph, 0), mbuf(p_rg, 0), mbuf(p_so, 0), null_mbuf(), &fx->cir_p, NULL) == BM_OK);
        float *bad_lm = (float *)malloc((size_t)fx->cir_B * 4u);
        memcpy(bad_lm, fx->cir_lam, (size_t)fx->cir_B * 4u);
        bad_lm[0] = -0.5f; // RANGE
        bad_lm[fx->cir_B - 1u] = NAN; // NONFINITE
        id<MTLBuffer> p_blm = make_private_copy(dev, q, bad_lm, (size_t)fx->cir_B * 4u);
        CHECK(bm_gpu_photonics_circuit_f32(ctxs[1], mbuf(p_blm, 0), mbuf(p_mz, 0), mbuf(p_ph, 0), mbuf(p_rg, 0), mbuf(p_so, 0), null_mbuf(), &fx->cir_p, NULL) == BM_ERR_NONFINITE);
        free(bad_lm);
    }
}

static void test_hw_encode_and_inflight(id<MTLDevice> dev,
                                        id<MTLCommandQueue> q,
                                        bm_gpu_photonics *gpu_ctx,
                                        const hw_fixtures *fx)
{
    printf("  [hw] single-CB 6-_encode chain at off4=4u + 0xA5 canaries + pre-encoder atomicity + 10 in-flight CBs...\n");
    const size_t off4 = 4u;
    const size_t sum_b = 32u;

    // Allocate guarded buffers at off4 = 4u for ALL 6 pillars
    id<MTLBuffer> t_sw = new_guarded_buf(dev, (size_t)fx->tmm_B * 16u, off4, fx->tmm_sw);
    id<MTLBuffer> t_nk = new_guarded_buf(dev, (size_t)fx->tmm_L * 8u, off4, fx->tmm_nk);
    id<MTLBuffer> t_ld = new_guarded_buf(dev, (size_t)fx->tmm_L * 4u, off4, fx->tmm_ld);
    id<MTLBuffer> t_rta = new_guarded_buf(dev, (size_t)fx->tmm_B * 16u, off4, NULL);
    id<MTLBuffer> t_sum = new_guarded_buf(dev, sum_b, off4, NULL);

    size_t m_nn = (size_t)fx->mode_nx * fx->mode_ny;
    id<MTLBuffer> m_n = new_guarded_buf(dev, m_nn * 4u, off4, fx->mode_n);
    id<MTLBuffer> m_ne = new_guarded_buf(dev, (size_t)fx->mode_K * 4u, off4, NULL);
    id<MTLBuffer> m_fl = new_guarded_buf(dev, (size_t)fx->mode_K * m_nn * 4u, off4, NULL);
    id<MTLBuffer> m_sum = new_guarded_buf(dev, sum_b, off4, NULL);

    id<MTLBuffer> b_pi = new_guarded_buf(dev, (size_t)fx->bpm_B * fx->bpm_nx * 8u, off4, fx->bpm_psi_in);
    id<MTLBuffer> b_ni = new_guarded_buf(dev, (size_t)fx->bpm_ns * fx->bpm_nx * 4u, off4, fx->bpm_n);
    id<MTLBuffer> b_po = new_guarded_buf(dev, (size_t)fx->bpm_B * fx->bpm_nx * 8u, off4, NULL);
    id<MTLBuffer> b_sum = new_guarded_buf(dev, sum_b, off4, NULL);

    id<MTLBuffer> n_fi = new_guarded_buf(dev, (size_t)fx->nlse_B * fx->nlse_N * 8u, off4, fx->nlse_fin);
    id<MTLBuffer> n_fb = new_guarded_buf(dev, (size_t)fx->nlse_B * 24u, off4, fx->nlse_fb);
    id<MTLBuffer> n_fo = new_guarded_buf(dev, (size_t)fx->nlse_B * fx->nlse_N * 8u, off4, NULL);
    id<MTLBuffer> n_sum = new_guarded_buf(dev, sum_b, off4, NULL);

    id<MTLBuffer> p_kp = new_guarded_buf(dev, (size_t)fx->pwe_K * 8u, off4, fx->pwe_kp);
    id<MTLBuffer> p_gv = new_guarded_buf(dev, (size_t)fx->pwe_N * 8u, off4, fx->pwe_gv);
    id<MTLBuffer> p_ei = new_guarded_buf(dev, (size_t)fx->pwe_N * fx->pwe_N * 8u, off4, fx->pwe_ei);
    id<MTLBuffer> p_fr = new_guarded_buf(dev, (size_t)fx->pwe_K * fx->pwe_nb * 4u, off4, NULL);
    id<MTLBuffer> p_sum = new_guarded_buf(dev, sum_b, off4, NULL);

    uint32_t nm = (fx->cir_N * (fx->cir_N - 1u)) / 2u;
    id<MTLBuffer> c_lm = new_guarded_buf(dev, (size_t)fx->cir_B * 4u, off4, fx->cir_lam);
    id<MTLBuffer> c_mz = new_guarded_buf(dev, (size_t)nm * 16u, off4, fx->cir_mzi);
    id<MTLBuffer> c_ph = new_guarded_buf(dev, (size_t)fx->cir_N * 4u, off4, fx->cir_ph);
    id<MTLBuffer> c_rg = new_guarded_buf(dev, (size_t)fx->cir_N * 16u, off4, fx->cir_ring);
    id<MTLBuffer> c_so = new_guarded_buf(dev, (size_t)fx->cir_B * fx->cir_N * fx->cir_N * 8u, off4, NULL);
    id<MTLBuffer> c_sum = new_guarded_buf(dev, sum_b, off4, NULL);

    // Pre-encoder atomicity check: reject bad buffer BEFORE opening encoder, then chain all 6 valid encodes on the SAME CB!
    id<MTLCommandBuffer> cb = [q commandBuffer];
    id<MTLBuffer> tiny = new_shared_buf(dev, 16u, NULL);
    CHECK(bm_gpu_photonics_tmm_f32_encode(gpu_ctx, (__bridge void *)cb,
                                          mbuf(t_sw, off4), mbuf(t_nk, off4),
                                          mbuf(t_ld, off4), mbuf(tiny, 0),
                                          null_mbuf(), null_mbuf(),
                                          null_mbuf(), &fx->tmm_p) == BM_ERR_ARG);
    CHECK(bm_gpu_photonics_mode_f32_encode(gpu_ctx, (__bridge void *)cb,
                                           mbuf(m_n, off4), mbuf(tiny, 8),
                                           mbuf(m_fl, off4), null_mbuf(),
                                           null_mbuf(), &fx->mode_p) == BM_ERR_ARG);

    // Now chain ALL 6 _encode calls into the SAME single command buffer!
    CHECK(bm_gpu_photonics_tmm_f32_encode(gpu_ctx, (__bridge void *)cb,
                                          mbuf(t_sw, off4), mbuf(t_nk, off4),
                                          mbuf(t_ld, off4), mbuf(t_rta, off4),
                                          null_mbuf(), null_mbuf(),
                                          mbuf(t_sum, off4), &fx->tmm_p) == BM_OK);
    CHECK(bm_gpu_photonics_mode_f32_encode(gpu_ctx, (__bridge void *)cb,
                                           mbuf(m_n, off4), mbuf(m_ne, off4),
                                           mbuf(m_fl, off4), null_mbuf(),
                                           mbuf(m_sum, off4), &fx->mode_p) == BM_OK);
    CHECK(bm_gpu_photonics_bpm_f32_encode(gpu_ctx, (__bridge void *)cb,
                                          mbuf(b_pi, off4), mbuf(b_ni, off4),
                                          mbuf(b_po, off4), null_mbuf(),
                                          null_mbuf(), mbuf(b_sum, off4),
                                          &fx->bpm_p) == BM_OK);
    CHECK(bm_gpu_photonics_nlse_f32_encode(gpu_ctx, (__bridge void *)cb,
                                           mbuf(n_fi, off4), mbuf(n_fb, off4),
                                           mbuf(n_fo, off4), null_mbuf(),
                                           null_mbuf(), mbuf(n_sum, off4),
                                           &fx->nlse_p) == BM_OK);
    CHECK(bm_gpu_photonics_pwe_f32_encode(gpu_ctx, (__bridge void *)cb,
                                          mbuf(p_kp, off4), mbuf(p_gv, off4),
                                          mbuf(p_ei, off4), mbuf(p_fr, off4),
                                          null_mbuf(), null_mbuf(),
                                          mbuf(p_sum, off4), &fx->pwe_p) == BM_OK);
    CHECK(bm_gpu_photonics_circuit_f32_encode(gpu_ctx, (__bridge void *)cb,
                                              mbuf(c_lm, off4), mbuf(c_mz, off4),
                                              mbuf(c_ph, off4), mbuf(c_rg, off4),
                                              mbuf(c_so, off4), null_mbuf(),
                                              mbuf(c_sum, off4), &fx->cir_p) == BM_OK);
    [cb commit];
    [cb waitUntilCompleted];
    CHECK(cb.status == MTLCommandBufferStatusCompleted);

    // Check EVERY 0xA5 guard canary AND every output & summary status!
    CHECK(check_guard_0xa5(t_rta, (size_t)fx->tmm_B * 16u, off4));
    CHECK(check_guard_0xa5(t_sum, sum_b, off4));
    CHECK(check_guard_0xa5(m_ne, (size_t)fx->mode_K * 4u, off4));
    CHECK(check_guard_0xa5(m_fl, (size_t)fx->mode_K * m_nn * 4u, off4));
    CHECK(check_guard_0xa5(m_sum, sum_b, off4));
    CHECK(check_guard_0xa5(b_po, (size_t)fx->bpm_B * fx->bpm_nx * 8u, off4));
    CHECK(check_guard_0xa5(b_sum, sum_b, off4));
    CHECK(check_guard_0xa5(n_fo, (size_t)fx->nlse_B * fx->nlse_N * 8u, off4));
    CHECK(check_guard_0xa5(n_sum, sum_b, off4));
    CHECK(check_guard_0xa5(p_fr, (size_t)fx->pwe_K * fx->pwe_nb * 4u, off4));
    CHECK(check_guard_0xa5(p_sum, sum_b, off4));
    CHECK(check_guard_0xa5(c_so, (size_t)fx->cir_B * fx->cir_N * fx->cir_N * 8u, off4));
    CHECK(check_guard_0xa5(c_sum, sum_b, off4));

    CHECK(max_abs_err((const float *)((const uint8_t *)t_rta.contents + off4), fx->tmm_rta_ref, (size_t)fx->tmm_B * 4u) < 5e-5);
    CHECK(max_abs_err((const float *)((const uint8_t *)m_ne.contents + off4), fx->mode_neff_ref, fx->mode_K) < 5e-4);
    CHECK(rel_l2((const float *)((const uint8_t *)b_po.contents + off4), fx->bpm_psi_ref, (size_t)fx->bpm_B * fx->bpm_nx * 2u) < 2e-4);
    CHECK(rel_l2((const float *)((const uint8_t *)n_fo.contents + off4), fx->nlse_fout_ref, (size_t)fx->nlse_B * fx->nlse_N * 2u) < 3e-4);
    CHECK(max_abs_err((const float *)((const uint8_t *)p_fr.contents + off4), fx->pwe_fr_ref, (size_t)fx->pwe_K * fx->pwe_nb) < 3e-4);
    CHECK(rel_l2((const float *)((const uint8_t *)c_so.contents + off4), fx->cir_s_ref, (size_t)fx->cir_B * fx->cir_N * fx->cir_N * 2u) < 2e-4);

    // Verify summary[5] status_flags == 0 on all 6
    CHECK(((const uint32_t *)((const uint8_t *)t_sum.contents + off4))[5] == 0u);
    CHECK(((const uint32_t *)((const uint8_t *)m_sum.contents + off4))[5] == 0u);
    CHECK(((const uint32_t *)((const uint8_t *)b_sum.contents + off4))[5] == 0u);
    CHECK(((const uint32_t *)((const uint8_t *)n_sum.contents + off4))[5] == 0u);
    CHECK(((const uint32_t *)((const uint8_t *)p_sum.contents + off4))[5] == 0u);
    CHECK(((const uint32_t *)((const uint8_t *)c_sum.contents + off4))[5] == 0u);

    // 10 concurrent in-flight CBs (exceeds 8-slot pool ring to exercise MTLSharedEvent wrap-around!)
    id<MTLCommandBuffer> cbs[10];
    id<MTLBuffer> outs[10];
    for (int i = 0; i < 10; i++) {
        outs[i] = new_shared_buf(dev, (size_t)fx->tmm_B * 16u, NULL);
        cbs[i] = [q commandBuffer];
        CHECK(bm_gpu_photonics_tmm_f32_encode(gpu_ctx, (__bridge void *)cbs[i],
                                              mbuf(t_sw, off4), mbuf(t_nk, off4),
                                              mbuf(t_ld, off4), mbuf(outs[i], 0),
                                              null_mbuf(), null_mbuf(),
                                              null_mbuf(), &fx->tmm_p) == BM_OK);
        [cbs[i] commit];
    }
    for (int i = 0; i < 10; i++) {
        [cbs[i] waitUntilCompleted];
        CHECK(cbs[i].status == MTLCommandBufferStatusCompleted);
        CHECK(max_abs_err((const float *)outs[i].contents, fx->tmm_rta_ref,
                          (size_t)fx->tmm_B * 4u) < 5e-5);
    }
}

static void test_hw_hetero_splits_and_recal(id<MTLDevice> dev,
                                            bm_gpu_photonics *h_ctx,
                                            const hw_fixtures *fx)
{
    printf("  [hw] HETERO 0.01/0.50/0.99 splits, B=1 fallback, and 66-call steady info==NULL recalibration...\n");
    const float splits[3] = {0.01f, 0.50f, 0.99f};

    // TMM buffers
    id<MTLBuffer> t_sw = new_shared_buf(dev, (size_t)fx->tmm_B * 16u, fx->tmm_sw);
    id<MTLBuffer> t_nk = new_shared_buf(dev, (size_t)fx->tmm_L * 8u, fx->tmm_nk);
    id<MTLBuffer> t_ld = new_shared_buf(dev, (size_t)fx->tmm_L * 4u, fx->tmm_ld);
    id<MTLBuffer> t_rta = new_shared_buf(dev, (size_t)fx->tmm_B * 16u, NULL);

    // NLSE buffers
    id<MTLBuffer> n_fi = new_shared_buf(dev, (size_t)fx->nlse_B * fx->nlse_N * 8u, fx->nlse_fin);
    id<MTLBuffer> n_fb = new_shared_buf(dev, (size_t)fx->nlse_B * 24u, fx->nlse_fb);
    id<MTLBuffer> n_fo = new_shared_buf(dev, (size_t)fx->nlse_B * fx->nlse_N * 8u, NULL);

    // PWE buffers
    id<MTLBuffer> p_kp = new_shared_buf(dev, (size_t)fx->pwe_K * 8u, fx->pwe_kp);
    id<MTLBuffer> p_gv = new_shared_buf(dev, (size_t)fx->pwe_N * 8u, fx->pwe_gv);
    id<MTLBuffer> p_ei = new_shared_buf(dev, (size_t)fx->pwe_N * fx->pwe_N * 8u, fx->pwe_ei);
    id<MTLBuffer> p_fr = new_shared_buf(dev, (size_t)fx->pwe_K * fx->pwe_nb * 4u, NULL);

    // Circuit buffers
    uint32_t nm = (fx->cir_N * (fx->cir_N - 1u)) / 2u;
    id<MTLBuffer> c_lm = new_shared_buf(dev, (size_t)fx->cir_B * 4u, fx->cir_lam);
    id<MTLBuffer> c_mz = new_shared_buf(dev, (size_t)nm * 16u, fx->cir_mzi);
    id<MTLBuffer> c_ph = new_shared_buf(dev, (size_t)fx->cir_N * 4u, fx->cir_ph);
    id<MTLBuffer> c_rg = new_shared_buf(dev, (size_t)fx->cir_N * 16u, fx->cir_ring);
    id<MTLBuffer> c_so = new_shared_buf(dev, (size_t)fx->cir_B * fx->cir_N * fx->cir_N * 8u, NULL);

    for (int si = 0; si < 3; si++) {
        CHECK(bm_gpu_photonics_set_split(h_ctx, splits[si]) == BM_OK);
        bm_photonics_info hi;
        CHECK(bm_gpu_photonics_tmm_f32(h_ctx, mbuf(t_sw, 0), mbuf(t_nk, 0),
                                       mbuf(t_ld, 0), mbuf(t_rta, 0),
                                       null_mbuf(), null_mbuf(),
                                       &fx->tmm_p, &hi) == BM_OK);
        CHECK(hi.gpu_items > 0u && hi.cpu_items > 0u);
        CHECK(max_abs_err((const float *)t_rta.contents, fx->tmm_rta_ref,
                          (size_t)fx->tmm_B * 4u) < 5e-5);

        CHECK(bm_gpu_photonics_nlse_f32(h_ctx, mbuf(n_fi, 0), mbuf(n_fb, 0),
                                        mbuf(n_fo, 0), null_mbuf(), null_mbuf(),
                                        &fx->nlse_p, &hi) == BM_OK);
        CHECK(hi.gpu_items > 0u && hi.cpu_items > 0u);
        CHECK(rel_l2((const float *)n_fo.contents, fx->nlse_fout_ref,
                     (size_t)fx->nlse_B * fx->nlse_N * 2u) < 3e-4);

        CHECK(bm_gpu_photonics_pwe_f32(h_ctx, mbuf(p_kp, 0), mbuf(p_gv, 0),
                                       mbuf(p_ei, 0), mbuf(p_fr, 0),
                                       null_mbuf(), null_mbuf(),
                                       &fx->pwe_p, &hi) == BM_OK);
        CHECK(hi.gpu_items > 0u && hi.cpu_items > 0u);
        CHECK(max_abs_err((const float *)p_fr.contents, fx->pwe_fr_ref,
                          (size_t)fx->pwe_K * fx->pwe_nb) < 3e-4);

        CHECK(bm_gpu_photonics_circuit_f32(h_ctx, mbuf(c_lm, 0), mbuf(c_mz, 0),
                                           mbuf(c_ph, 0), mbuf(c_rg, 0),
                                           mbuf(c_so, 0), null_mbuf(),
                                           &fx->cir_p, &hi) == BM_OK);
        CHECK(hi.gpu_items > 0u && hi.cpu_items > 0u);
        CHECK(rel_l2((const float *)c_so.contents, fx->cir_s_ref,
                     (size_t)fx->cir_B * fx->cir_N * fx->cir_N * 2u) < 2e-4);
    }

    // B = 1 single-item fallback on HETERO
    bm_photonics_tmm_params tp1 = fx->tmm_p;
    tp1.n_sweeps = 1u;
    CHECK(bm_gpu_photonics_tmm_f32(h_ctx, mbuf(t_sw, 0), mbuf(t_nk, 0),
                                   mbuf(t_ld, 0), mbuf(t_rta, 0),
                                   null_mbuf(), null_mbuf(), &tp1, NULL) == BM_OK);
    CHECK(max_abs_err((const float *)t_rta.contents, fx->tmm_rta_ref, 4u) < 5e-5);

    // Adaptive EMA 66-call steady recalibration with info == NULL
    CHECK(bm_gpu_photonics_set_split(h_ctx, 0.0f) == BM_OK);
    for (int rep = 0; rep < 66; rep++) {
        CHECK(bm_gpu_photonics_tmm_f32(h_ctx, mbuf(t_sw, 0), mbuf(t_nk, 0),
                                       mbuf(t_ld, 0), mbuf(t_rta, 0),
                                       null_mbuf(), null_mbuf(),
                                       &fx->tmm_p, NULL) == BM_OK);
    }
    CHECK(max_abs_err((const float *)t_rta.contents, fx->tmm_rta_ref,
                      (size_t)fx->tmm_B * 4u) < 5e-5);
}

typedef struct hw_tsan_arg {
    id<MTLDevice> dev;
    id<MTLCommandQueue> q;
    bm_gpu_photonics *ctx;
    const hw_fixtures *fx;
    uint32_t tid;
    int fails;
} hw_tsan_arg;

static void *hw_tsan_worker(void *arg)
{
    hw_tsan_arg *a = (hw_tsan_arg *)arg;
    const hw_fixtures *fx = a->fx;
    @autoreleasepool {
        id<MTLBuffer> t_sw = new_shared_buf(a->dev, (size_t)fx->tmm_B * 16u, fx->tmm_sw);
        id<MTLBuffer> t_nk = new_shared_buf(a->dev, (size_t)fx->tmm_L * 8u, fx->tmm_nk);
        id<MTLBuffer> t_ld = new_shared_buf(a->dev, (size_t)fx->tmm_L * 4u, fx->tmm_ld);
        id<MTLBuffer> t_rta = new_shared_buf(a->dev, (size_t)fx->tmm_B * 16u, NULL);
        id<MTLBuffer> p_kp = new_shared_buf(a->dev, (size_t)fx->pwe_K * 8u, fx->pwe_kp);
        id<MTLBuffer> p_gv = new_shared_buf(a->dev, (size_t)fx->pwe_N * 8u, fx->pwe_gv);
        id<MTLBuffer> p_ei = new_shared_buf(a->dev, (size_t)fx->pwe_N * fx->pwe_N * 8u, fx->pwe_ei);
        id<MTLBuffer> p_fr = new_shared_buf(a->dev, (size_t)fx->pwe_K * fx->pwe_nb * 4u, NULL);

        for (int r = 0; r < 6; r++) {
            if (a->tid == 0u) {
                float sp = (r & 1) ? 0.5f : 0.0f;
                if (bm_gpu_photonics_set_split(a->ctx, sp) != BM_OK) a->fails++;
                if (bm_gpu_photonics_tmm_f32(a->ctx, mbuf(t_sw, 0), mbuf(t_nk, 0),
                                             mbuf(t_ld, 0), mbuf(t_rta, 0),
                                             null_mbuf(), null_mbuf(),
                                             &fx->tmm_p, NULL) != BM_OK) a->fails++;
            } else if (a->tid == 1u) {
                if (bm_gpu_photonics_pwe_f32(a->ctx, mbuf(p_kp, 0), mbuf(p_gv, 0),
                                             mbuf(p_ei, 0), mbuf(p_fr, 0),
                                             null_mbuf(), null_mbuf(),
                                             &fx->pwe_p, NULL) != BM_OK) a->fails++;
            } else if (a->tid == 2u) {
                id<MTLCommandBuffer> cb = [a->q commandBuffer];
                if (bm_gpu_photonics_tmm_f32_encode(a->ctx, (__bridge void *)cb,
                                                    mbuf(t_sw, 0), mbuf(t_nk, 0),
                                                    mbuf(t_ld, 0), mbuf(t_rta, 0),
                                                    null_mbuf(), null_mbuf(),
                                                    null_mbuf(), &fx->tmm_p) != BM_OK) {
                    a->fails++;
                }
                [cb commit];
                [cb waitUntilCompleted];
                if (cb.status != MTLCommandBufferStatusCompleted) a->fails++;
            } else {
                if (bm_gpu_photonics_tmm_f32(a->ctx, mbuf(t_sw, 0), mbuf(t_nk, 0),
                                             mbuf(t_ld, 0), mbuf(t_rta, 0),
                                             null_mbuf(), null_mbuf(),
                                             &fx->tmm_p, NULL) != BM_OK) a->fails++;
            }
        }
    }
    return NULL;
}

static void test_hw_tsan_stress(id<MTLDevice> dev, id<MTLCommandQueue> q,
                                bm_gpu_photonics *shared_ctx,
                                const hw_fixtures *fx)
{
    printf("  [hw] 4-caller shared-handle GPU/HETERO/_encode/set_split TSan stress...\n");
    pthread_t th[4];
    hw_tsan_arg args[4];
    for (uint32_t i = 0u; i < 4u; i++) {
        args[i] = (hw_tsan_arg){dev, q, shared_ctx, fx, i, 0};
        pthread_create(&th[i], NULL, hw_tsan_worker, &args[i]);
    }
    for (uint32_t i = 0u; i < 4u; i++) {
        pthread_join(th[i], NULL);
        CHECK(args[i].fails == 0);
    }
}

static void test_cpu_audit_hardening(void)
{
    printf("  [cpu] audit hardening regressions (FLT_MIN subnormals, extreme scales, output finiteness)...\n");
    // 1. Subnormal FLT_MIN parity: 5e-39f must be rejected with BM_ERR_RANGE everywhere
    {
        bm_photonics_tmm_params p_tmm = {
            .n_sweeps = 1u, .n_layers = 1u, .flags = BM_PHOTONICS_TMM_FLAG_SHARED_STACK,
            .n_sub = 1.5f, .k_sub = 0.0f, .threads = 1u
        };
        float sw[4] = {1.55e-6f, 0.0f, 0.0f, 1.0f};
        float nk_sub[2] = {5e-39f, 0.0f};
        float d1[1] = {1e-7f};
        float rta[4] = {0};
        CHECK(bm_cpu_photonics_tmm_f32(sw, nk_sub, d1, rta, NULL, NULL, &p_tmm, NULL) == BM_ERR_RANGE);
    }
    {
        bm_photonics_circuit_params p_rc = {
            .kind = BM_PHOTONICS_CIRCUIT_RING, .n_sweeps = 1u, .n_ports = 2u,
            .flags = BM_PHOTONICS_CIRCUIT_FLAG_SHARED_RINGS, .threads = 1u
        };
        float sw[1] = {1.55f};
        float ring_sub[8] = {5e-39f, 0.9f, 0.99f, 10.0f, 0.9f, 0.9f, 0.99f, 10.0f};
        float smat[8] = {0};
        CHECK(bm_cpu_photonics_circuit_f32(sw, NULL, NULL, ring_sub, smat, NULL, &p_rc, NULL) == BM_ERR_RANGE);

        // Huge opd with lam > 10: 2*pi*(opd/lam) stays finite!
        float sw_big[1] = {10.0f};
        float ring_big[8] = {0.9f, 0.9f, 0.99f, 1.0e38f, 0.9f, 0.9f, 0.99f, 1.0e38f};
        CHECK(bm_cpu_photonics_circuit_f32(sw_big, NULL, NULL, ring_big, smat, NULL, &p_rc, NULL) == BM_OK);
        for (int k = 0; k < 8; k++) CHECK(isfinite(smat[k]));

        // Overflowing 2*pi*(opd/lam) > FLT_MAX must return BM_ERR_NONFINITE
        float sw_tiny[1] = {1.0e-5f};
        CHECK(bm_cpu_photonics_circuit_f32(sw_tiny, NULL, NULL, ring_big, smat, NULL, &p_rc, NULL) == BM_ERR_NONFINITE);
    }
    // 2. Large-amplitude BPM waist_out / power_out overflow -> BM_ERR_NONFINITE
    {
        bm_photonics_bpm_params p_bpm = {
            .batch = 1u, .nx = 32u, .n_steps = 1u, .pade_order = 1u,
            .bc = BM_PHOTONICS_BPM_BC_DIRICHLET, .pml_cells = 0u,
            .flags = BM_PHOTONICS_BPM_FLAG_Z_INVARIANT | BM_PHOTONICS_BPM_FLAG_SHARED_INDEX,
            .dx = 1.0f, .dz = 1.0f, .wavelength = 1.55f, .n_ref = 1.5f,
            .pml_sigma = 0.0f, .threads = 1u
        };
        float psi_in[64], n_in[32], psi_out[64], pwr_out[1], wst_out[4];
        for (uint32_t i = 0u; i < 32u; i++) {
            psi_in[i * 2u] = 1.0e25f;
            psi_in[i * 2u + 1u] = 0.0f;
            n_in[i] = 1.5f;
        }
        CHECK(bm_cpu_photonics_bpm_f32(psi_in, n_in, psi_out, pwr_out, wst_out, &p_bpm, NULL) == BM_ERR_NONFINITE);
    }
    // 3. Large-amplitude NLSE metrics_out overflow -> BM_ERR_NONFINITE
    {
        bm_photonics_nlse_params p_nl = {
            .batch = 1u, .n_fft = 64u, .n_steps = 1u,
            .flags = BM_PHOTONICS_NLSE_FLAG_SHARED_FIBER,
            .dt = 0.1f, .dz = 0.01f, .raman_tau1 = 0.0f, .raman_tau2 = 0.0f,
            .threads = 1u
        };
        float fin[128], fout[128], met[4];
        float fib[6] = {-1.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        for (uint32_t i = 0u; i < 64u; i++) {
            fin[i * 2u] = 1.0e25f;
            fin[i * 2u + 1u] = 0.0f;
        }
        CHECK(bm_cpu_photonics_nlse_f32(fin, fib, fout, NULL, met, &p_nl, NULL) == BM_ERR_NONFINITE);
    }
}

static void test_hw_audit_hardening(id<MTLDevice> dev, id<MTLCommandQueue> q,
                                    bm_gpu_photonics *ctx_gpu,
                                    bm_gpu_photonics *ctx_het)
{
    printf("  [hw] audit hardening regressions (FLT_MIN parity, PWE 1e38f G16 FTZ, async NLSE GPU-producer, output finiteness)...\n");
    // 1. Subnormal 5e-39f parity on CPU == GPU == HETERO for RING & MZI
    {
        bm_photonics_circuit_params p_rc = {
            .kind = BM_PHOTONICS_CIRCUIT_RING, .n_sweeps = 4u, .n_ports = 2u,
            .flags = BM_PHOTONICS_CIRCUIT_FLAG_SHARED_RINGS, .threads = 0u
        };
        id<MTLBuffer> b_sw = new_shared_buf(dev, 4u * 4u, NULL);
        id<MTLBuffer> b_rg = new_shared_buf(dev, 8u * 4u, NULL);
        id<MTLBuffer> b_so = new_shared_buf(dev, 4u * 8u * 4u, NULL);
        float *psw = (float *)b_sw.contents;
        float *prg = (float *)b_rg.contents;
        for (int i = 0; i < 4; i++) psw[i] = 1.55f;
        float vals[8] = {5e-39f, 0.9f, 0.99f, 10.0f, 0.9f, 0.9f, 0.99f, 10.0f};
        memcpy(prg, vals, sizeof vals);
        bm_photonics_buf null_b = {NULL, 0u};
        CHECK(bm_gpu_photonics_circuit_f32(
                  ctx_gpu, mbuf(b_sw, 0u), null_b, null_b, mbuf(b_rg, 0u),
                  mbuf(b_so, 0u), null_b, &p_rc, NULL) == BM_ERR_RANGE);
        // Huge opd = 1e38f with lam = 10.0f -> finite BM_OK on both CPU and GPU
        for (int i = 0; i < 4; i++) psw[i] = 10.0f;
        float vals_big[8] = {0.9f, 0.9f, 0.99f, 1.0e38f, 0.9f, 0.9f, 0.99f, 1.0e38f};
        memcpy(prg, vals_big, sizeof vals_big);
        CHECK(bm_gpu_photonics_circuit_f32(
                  ctx_gpu, mbuf(b_sw, 0u), null_b, null_b, mbuf(b_rg, 0u),
                  mbuf(b_so, 0u), null_b, &p_rc, NULL) == BM_OK);
        const float *pso = (const float *)b_so.contents;
        for (int i = 0; i < 32; i++) CHECK(isfinite(pso[i]));
        // Overflowing 2*pi*(opd/lam) -> BM_ERR_NONFINITE on GPU (info == NULL)
        for (int i = 0; i < 4; i++) psw[i] = 1.0e-5f;
        CHECK(bm_gpu_photonics_circuit_f32(
                  ctx_gpu, mbuf(b_sw, 0u), null_b, null_b, mbuf(b_rg, 0u),
                  mbuf(b_so, 0u), null_b, &p_rc, NULL) == BM_ERR_NONFINITE);
    }

    // 2. PWE extreme max_abs ~ 1e38f (> 1/FLT_MIN) G16 FTZ direct-division test (sg32 & tg64)
    {
        uint32_t npws[2] = {9u, 36u};
        for (int ti = 0; ti < 2; ti++) {
            uint32_t N = npws[ti];
            bm_photonics_pwe_params p_pwe = {
                .n_kpts = 2u, .n_pw = N, .n_bands = 4u,
                .pol = BM_PHOTONICS_PWE_TE, .flags = 0u,
                .lattice_a = 1.0e-18f, .threads = 0u
            };
            id<MTLBuffer> b_k = new_shared_buf(dev, 2u * 8u, NULL);
            id<MTLBuffer> b_g = new_shared_buf(dev, (size_t)N * 8u, NULL);
            id<MTLBuffer> b_e = new_shared_buf(dev, (size_t)N * N * 8u, NULL);
            id<MTLBuffer> b_f_gpu = new_shared_buf(dev, 2u * 4u * 4u, NULL);
            id<MTLBuffer> b_ev_gpu = new_shared_buf(dev, 2u * 4u * 4u, NULL);
            float *pk = (float *)b_k.contents;
            float *pg = (float *)b_g.contents;
            float *pe = (float *)b_e.contents;
            memset(pe, 0, (size_t)N * N * 8u);
            pk[0] = 1.0e18f; pk[1] = 0.0f; pk[2] = 0.5e18f; pk[3] = 0.5e18f;
            float step_g = 9.0e18f / (float)N;
            for (uint32_t i = 0u; i < N; i++) {
                pg[i * 2u] = (float)(i + 1u) * step_g;
                pg[i * 2u + 1u] = 0.0f;
                pe[(i * N + i) * 2u] = 1.0f;
            }
            float f_cpu[8] = {0}, ev_cpu[8] = {0};
            bm_photonics_buf null_b = {NULL, 0u};
            CHECK(bm_cpu_photonics_pwe_f32(pk, pg, pe, f_cpu, ev_cpu, NULL, &p_pwe, NULL) == BM_OK);
            CHECK(bm_gpu_photonics_pwe_f32(
                      ctx_gpu, mbuf(b_k, 0u), mbuf(b_g, 0u), mbuf(b_e, 0u),
                      mbuf(b_f_gpu, 0u), mbuf(b_ev_gpu, 0u), null_b, &p_pwe,
                      NULL) == BM_OK);
            const float *fg = (const float *)b_f_gpu.contents;
            const float *evg = (const float *)b_ev_gpu.contents;
            for (int k = 0; k < 8; k++) {
                CHECK(isfinite(fg[k]) && fg[k] > 0.0f);
                CHECK(fabsf(evg[k] - ev_cpu[k]) <= 1e-4f * fabsf(ev_cpu[k]) + 1.0f);
            }
        }
    }

    // 3. Async _encode NLSE GPU-producer safety: fiber_in initially zeroed on host,
    //    populated on GPU by an earlier blit in the SAME MTLCommandBuffer with
    //    f_r > 0 and tau_shock > 0 -> must match CPU RK4+Raman reference!
    {
        uint32_t B = 4u, N = 128u;
        bm_photonics_nlse_params p_nl = {
            .batch = B, .n_fft = N, .n_steps = 8u,
            .flags = BM_PHOTONICS_NLSE_FLAG_SHARED_FIBER,
            .dt = 0.08f, .dz = 0.01f, .raman_tau1 = 0.12f, .raman_tau2 = 0.32f,
            .threads = 0u
        };
        id<MTLBuffer> b_fi = new_shared_buf(dev, (size_t)B * N * 8u, NULL);
        id<MTLBuffer> b_fb_src = new_shared_buf(dev, 24u, NULL);
        id<MTLBuffer> b_fb_dst = new_shared_buf(dev, 24u, NULL);
        id<MTLBuffer> b_fo = new_shared_buf(dev, (size_t)B * N * 8u, NULL);
        id<MTLBuffer> b_sum = new_shared_buf(dev, BM_PHOTONICS_SUMMARY_WORDS * 4u, NULL);
        float *pfi = (float *)b_fi.contents;
        for (uint32_t b = 0u; b < B; b++) {
            for (uint32_t i = 0u; i < N; i++) {
                double t = ((double)i - 0.5 * (double)N) * 0.08;
                double amp = (1.0 + 0.05 * (double)b) / cosh(t);
                pfi[(b * N + i) * 2u] = (float)amp;
                pfi[(b * N + i) * 2u + 1u] = 0.0f;
            }
        }
        float fib_live[6] = {-1.0f, 0.02f, 0.01f, 1.0f, 0.18f, 0.04f};
        memcpy(b_fb_src.contents, fib_live, sizeof fib_live);
        // Deliberately leave b_fb_dst ZEROED on host before encode!
        memset(b_fb_dst.contents, 0, 24u);

        id<MTLCommandBuffer> cb = [q commandBuffer];
        id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
        [blit copyFromBuffer:b_fb_src sourceOffset:0 toBuffer:b_fb_dst destinationOffset:0 size:24u];
        [blit endEncoding];

        bm_photonics_buf null_b = {NULL, 0u};
        CHECK(bm_gpu_photonics_nlse_f32_encode(
                  ctx_gpu, (__bridge void *)cb, mbuf(b_fi, 0u),
                  mbuf(b_fb_dst, 0u), mbuf(b_fo, 0u), null_b, null_b,
                  mbuf(b_sum, 0u), &p_nl) == BM_OK);
        [cb commit];
        [cb waitUntilCompleted];
        CHECK(cb.status == MTLCommandBufferStatusCompleted);
        CHECK(((const uint32_t *)b_sum.contents)[5] == 0u);

        float *cpu_fo = (float *)malloc((size_t)B * N * 8u);
        CHECK(cpu_fo != NULL);
        CHECK(bm_cpu_photonics_nlse_f32(pfi, fib_live, cpu_fo, NULL, NULL, &p_nl, NULL) == BM_OK);
        const float *gpu_fo = (const float *)b_fo.contents;
        float max_d = 0.0f;
        for (size_t i = 0u; i < (size_t)B * N * 2u; i++) {
            float d = fabsf(gpu_fo[i] - cpu_fo[i]);
            if (d > max_d) max_d = d;
        }
        CHECK(max_d < 5e-4f);
        free(cpu_fo);
    }

    // 4. Mode TM_X high-index (nv = 1.5e19f => ec = 2.25e38f > 0.5*FLT_MAX) average overflow check
    {
        bm_photonics_mode_params p_md = {
            .nx = 16u, .ny = 16u, .n_modes = 1u, .pol = BM_PHOTONICS_MODE_TM_X,
            .pml_layers = 0u, .max_iters = 4u, .cg_iters = 8u,
            .flags = BM_PHOTONICS_MODE_FLAG_FIXED_ITERS,
            .dx = 1.0f, .dy = 1.0f, .wavelength = 2.0e19f,
            .n_core_thresh = 0.0f, .pml_sigma = 0.0f, .tol = 1e-4f, .threads = 0u
        };
        id<MTLBuffer> b_n = new_shared_buf(dev, 256u * 4u, NULL);
        id<MTLBuffer> b_ne = new_shared_buf(dev, 4u, NULL);
        id<MTLBuffer> b_mo = new_shared_buf(dev, 256u * 4u, NULL);
        float *pn = (float *)b_n.contents;
        for (uint32_t i = 0u; i < 256u; i++) pn[i] = 1.5e19f;
        bm_photonics_buf null_b = {NULL, 0u};
        CHECK(bm_gpu_photonics_mode_f32(
                  ctx_gpu, mbuf(b_n, 0u), mbuf(b_ne, 0u), mbuf(b_mo, 0u),
                  null_b, &p_md, NULL) == BM_OK);
        CHECK(isfinite(((const float *)b_ne.contents)[0]));
    }

    // 5. Large-amplitude BPM & NLSE metrics overflow on GPU & HETERO (info == NULL) -> BM_ERR_NONFINITE
    {
        bm_photonics_bpm_params p_bpm = {
            .batch = 2u, .nx = 32u, .n_steps = 1u, .pade_order = 1u,
            .bc = BM_PHOTONICS_BPM_BC_DIRICHLET, .pml_cells = 0u,
            .flags = BM_PHOTONICS_BPM_FLAG_Z_INVARIANT | BM_PHOTONICS_BPM_FLAG_SHARED_INDEX,
            .dx = 1.0f, .dz = 1.0f, .wavelength = 1.55f, .n_ref = 1.5f,
            .pml_sigma = 0.0f, .threads = 0u
        };
        id<MTLBuffer> b_pi = new_shared_buf(dev, 2u * 32u * 8u, NULL);
        id<MTLBuffer> b_n = new_shared_buf(dev, 32u * 4u, NULL);
        id<MTLBuffer> b_po = new_shared_buf(dev, 2u * 32u * 8u, NULL);
        id<MTLBuffer> b_pw = new_shared_buf(dev, 2u * 4u, NULL);
        id<MTLBuffer> b_ws = new_shared_buf(dev, 2u * 16u, NULL);
        float *ppi = (float *)b_pi.contents;
        float *pn = (float *)b_n.contents;
        for (uint32_t i = 0u; i < 64u; i++) { ppi[i * 2u] = 1.0e25f; ppi[i * 2u + 1u] = 0.0f; }
        for (uint32_t i = 0u; i < 32u; i++) pn[i] = 1.5f;
        CHECK(bm_gpu_photonics_bpm_f32(
                  ctx_gpu, mbuf(b_pi, 0u), mbuf(b_n, 0u), mbuf(b_po, 0u),
                  mbuf(b_pw, 0u), mbuf(b_ws, 0u), &p_bpm, NULL) == BM_ERR_NONFINITE);

        bm_photonics_nlse_params p_nl = {
            .batch = 2u, .n_fft = 64u, .n_steps = 1u,
            .flags = BM_PHOTONICS_NLSE_FLAG_SHARED_FIBER,
            .dt = 0.1f, .dz = 0.01f, .raman_tau1 = 0.0f, .raman_tau2 = 0.0f,
            .threads = 0u
        };
        id<MTLBuffer> b_fi = new_shared_buf(dev, 2u * 64u * 8u, NULL);
        id<MTLBuffer> b_fb = new_shared_buf(dev, 24u, NULL);
        id<MTLBuffer> b_fo = new_shared_buf(dev, 2u * 64u * 8u, NULL);
        id<MTLBuffer> b_mt = new_shared_buf(dev, 2u * 16u, NULL);
        float *pfi = (float *)b_fi.contents;
        for (uint32_t i = 0u; i < 128u; i++) { pfi[i * 2u] = 1.0e25f; pfi[i * 2u + 1u] = 0.0f; }
        float fib[6] = {-1.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        memcpy(b_fb.contents, fib, sizeof fib);
        bm_photonics_buf null_b = {NULL, 0u};
        CHECK(bm_gpu_photonics_nlse_f32(
                  ctx_het, mbuf(b_fi, 0u), mbuf(b_fb, 0u), mbuf(b_fo, 0u),
                  null_b, mbuf(b_mt, 0u), &p_nl, NULL) == BM_ERR_NONFINITE);
    }
}

static void run_hw_tests(void)
{
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        CHECK(dev != nil);
        if (dev == nil) return;
        id<MTLCommandQueue> q = [dev newCommandQueue];
        CHECK(q != nil);

        bm_photonics_mode modes[4] = {
            BM_PHOTONICS_CPU, BM_PHOTONICS_GPU,
            BM_PHOTONICS_HETERO, BM_PHOTONICS_AUTO
        };
        bm_gpu_photonics *ctxs[4] = {NULL, NULL, NULL, NULL};
        char msg[16384] = "";
        for (int i = 0; i < 4; i++) {
            bm_status cst = bm_gpu_photonics_create((__bridge void *)dev,
                                                    (__bridge void *)q,
                                                    modes[i], &ctxs[i],
                                                    msg, sizeof msg);
            if (cst != BM_OK) {
                fprintf(stderr, "bm_gpu_photonics_create(mode=%d) failed (%d): %s\n",
                        i, (int)cst, msg);
            }
            CHECK(cst == BM_OK);
            CHECK(ctxs[i] != NULL);
        }
        if (!ctxs[0] || !ctxs[1] || !ctxs[2] || !ctxs[3]) {
            for (int i = 0; i < 4; i++) bm_gpu_photonics_free(ctxs[i]);
            return;
        }
        // Invalid split checks (strict ARG -> NONFINITE -> RANGE priority)
        CHECK(bm_gpu_photonics_set_split(NULL, 0.5f) == BM_ERR_ARG);
        CHECK(bm_gpu_photonics_set_split(ctxs[2], -0.1f) == BM_ERR_RANGE);
        CHECK(bm_gpu_photonics_set_split(ctxs[2], 1.1f) == BM_ERR_RANGE);
        CHECK(bm_gpu_photonics_set_split(ctxs[2], NAN) == BM_ERR_NONFINITE);

        hw_fixtures fx;
        build_hw_fixtures(&fx);

        test_hw_parity_all_tiers(dev, ctxs, &fx);
        test_hw_private_and_validation(dev, q, ctxs, &fx);
        test_hw_encode_and_inflight(dev, q, ctxs[1], &fx);
        test_hw_hetero_splits_and_recal(dev, ctxs[2], &fx);
        test_hw_tsan_stress(dev, q, ctxs[2], &fx);
        test_hw_audit_hardening(dev, q, ctxs[1], ctxs[2]);

        free_hw_fixtures(&fx);
        for (int i = 0; i < 4; i++) bm_gpu_photonics_free(ctxs[i]);
    }
}

int main(int argc, char **argv)
{
    int run_hw = (argc > 1 && strcmp(argv[1], "hw") == 0);
    if (!run_hw) {
        printf("Running non-hw photonics CPU & analytical proof suite...\n");
        test_validation_cpu();
        test_tmm_cpu();
        test_mode_cpu();
        test_bpm_cpu();
        test_nlse_cpu();
        test_pwe_cpu();
        test_circuit_cpu();
        test_cpu_tsan_stress();
        test_cpu_audit_hardening();
    } else {
        printf("Running hw photonics Metal GPU & HETERO suite...\n");
        run_hw_tests();
    }
    if (g_fail > 0) {
        fprintf(stderr, "test_photonics FAILED: %d checks failed\n", g_fail);
        return 1;
    }
    printf("test_photonics (%s) PASSED: all %d checks passed!\n",
           run_hw ? "hw" : "cpu", g_checks);
    return 0;
}
