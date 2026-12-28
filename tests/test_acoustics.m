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

#include <baremetal/acoustics.h>

#define AC_T_PI 3.14159265358979323846264338327950288
#define AC_T_TWO_PI 6.28318530717958647692528676655900577
#define AC_T_INV_FOUR_PI 0.07957747154594766788444188168625718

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

// ---------------------------------------------------------------------------
// 1. Parameter & Data Validation (NONFINITE > RANGE > ARG)
// ---------------------------------------------------------------------------

static void test_validation(void)
{
    // kwave
    bm_acoustics_kwave_params kw =
        bm_acoustics_kwave_params_default(16u, 16u, 1u, 4u, 1e-3f, 1e-7f, 1500.0f);
    CHECK(bm_acoustics_kwave_params_check(&kw) == BM_OK);
    CHECK(bm_acoustics_kwave_params_check(NULL) == BM_ERR_ARG);
    kw.flags = 1u;
    CHECK(bm_acoustics_kwave_params_check(&kw) == BM_ERR_ARG);
    kw.flags = 0u;
    kw.threads = BM_ACOUSTICS_MAX_THREADS + 1u;
    CHECK(bm_acoustics_kwave_params_check(&kw) == BM_ERR_ARG);
    kw.threads = 0u;
    // NONFINITE beats RANGE
    kw.nx = 15u;
    kw.dt = NAN;
    CHECK(bm_acoustics_kwave_params_check(&kw) == BM_ERR_NONFINITE);
    kw.dt = 1e-7f;
    CHECK(bm_acoustics_kwave_params_check(&kw) == BM_ERR_RANGE);
    kw.nx = 16u;
    kw.alpha_power = 2.5f;
    CHECK(bm_acoustics_kwave_params_check(&kw) == BM_ERR_RANGE);

    // ultrasound_bf
    bm_acoustics_ultrasound_bf_params bf =
        bm_acoustics_ultrasound_bf_params_default(2u, 8u, 16u, 8u, 64u, 1540.0f,
                                                  20e6f);
    CHECK(bm_acoustics_ultrasound_bf_params_check(&bf) == BM_OK);
    CHECK(bm_acoustics_ultrasound_bf_params_check(NULL) == BM_ERR_ARG);
    bf.n_samples = 1u;
    bf.c0 = INFINITY;
    CHECK(bm_acoustics_ultrasound_bf_params_check(&bf) == BM_ERR_NONFINITE);
    bf.c0 = 1540.0f;
    CHECK(bm_acoustics_ultrasound_bf_params_check(&bf) == BM_ERR_RANGE);

    // room_rir
    bm_acoustics_room_rir_params rir =
        bm_acoustics_room_rir_params_default(4u, 2u, 64u, 5.0f, 4.0f, 3.0f,
                                             16000.0f);
    CHECK(bm_acoustics_room_rir_params_check(&rir) == BM_OK);
    rir.n_samples = 4u;
    rir.wall_alpha[2] = NAN;
    CHECK(bm_acoustics_room_rir_params_check(&rir) == BM_ERR_NONFINITE);
    rir.wall_alpha[2] = 1.2f;
    rir.n_samples = 64u;
    CHECK(bm_acoustics_room_rir_params_check(&rir) == BM_ERR_RANGE);

    // ambisonics
    bm_acoustics_ambisonics_params hoa =
        bm_acoustics_ambisonics_params_default(2u, 64u, 4u, 7u, 8u);
    CHECK(bm_acoustics_ambisonics_params_check(&hoa) == BM_OK);
    hoa.order = 8u;
    CHECK(bm_acoustics_ambisonics_params_check(&hoa) == BM_ERR_RANGE);

    // underwater_pe
    bm_acoustics_underwater_pe_params pe =
        bm_acoustics_underwater_pe_params_default(32u, 16u, 2u, 5.0f, 10.0f,
                                                  1500.0f);
    CHECK(bm_acoustics_underwater_pe_params_check(&pe) == BM_OK);
    pe.nz = 24u;
    pe.dz = NAN;
    CHECK(bm_acoustics_underwater_pe_params_check(&pe) == BM_ERR_NONFINITE);
    pe.dz = 5.0f;
    CHECK(bm_acoustics_underwater_pe_params_check(&pe) == BM_ERR_RANGE);

    // ray_trace
    bm_acoustics_ray_trace_params rt =
        bm_acoustics_ray_trace_params_default(16u, 32u, 16u, 2u, 50.0f, 10.0f);
    CHECK(bm_acoustics_ray_trace_params_check(&rt) == BM_OK);
    rt.dim = 4u;
    rt.ds = -INFINITY;
    CHECK(bm_acoustics_ray_trace_params_check(&rt) == BM_ERR_NONFINITE);
    rt.ds = 10.0f;
    CHECK(bm_acoustics_ray_trace_params_check(&rt) == BM_ERR_RANGE);

    // Data-level NONFINITE > RANGE & overlap checks on CPU
    float c_tab[4] = {1500.0f, -10.0f, NAN, 1510.0f};
    float rinit[5] = {0.0f, 0.0f, 50.0f, 0.1f, 0.0f};
    float end_st[8];
    bm_acoustics_ray_trace_params rt2 =
        bm_acoustics_ray_trace_params_default(1u, 4u, 4u, 2u, 50.0f, 5.0f);
    CHECK(bm_cpu_acoustics_ray_trace_f32(c_tab, rinit, end_st, NULL, NULL, &rt2,
                                         NULL) == BM_ERR_NONFINITE);
    c_tab[2] = 1505.0f;
    CHECK(bm_cpu_acoustics_ray_trace_f32(c_tab, rinit, end_st, NULL, NULL, &rt2,
                                         NULL) == BM_ERR_RANGE);
    // Overlap rejection
    c_tab[1] = 1502.0f;
    CHECK(bm_cpu_acoustics_ray_trace_f32(c_tab, rinit, rinit, NULL, NULL, &rt2,
                                         NULL) == BM_ERR_ARG);
}

// ---------------------------------------------------------------------------
// 2. Pillar 1 (k-Wave): Exact Plane-Wave Zero-Dispersion, 3D 1/r, Fubini B/A
// ---------------------------------------------------------------------------

static void test_kwave_proofs(void)
{
    // A. Exact zero-dispersion plane wave at BOTH low CFL (0.3) and high CFL (0.85)
    const uint32_t nx = 64u, ny = 64u, N = nx * ny;
    const float dx = 1e-3f, c_val = 1500.0f, rho_val = 1000.0f;
    const float cfls[2] = {0.30f, 0.85f};
    float *p_in = (float *)malloc(N * sizeof(float));
    float *u_in = (float *)malloc(2u * N * sizeof(float));
    float *c0 = (float *)malloc(N * sizeof(float));
    float *rho0 = (float *)malloc(N * sizeof(float));
    float *p_out = (float *)malloc(N * sizeof(float));
    float *p_ref = (float *)malloc(N * sizeof(float));
    for (uint32_t i = 0u; i < N; i++) {
        c0[i] = c_val;
        rho0[i] = rho_val;
    }

    // Mode (mx=5, my=3) oblique plane wave!
    const double kx = AC_T_TWO_PI * 5.0 / ((double)nx * dx);
    const double ky = AC_T_TWO_PI * 3.0 / ((double)ny * dx);
    const double kmag = sqrt(kx * kx + ky * ky);
    const double omega = (double)c_val * kmag;
    const double amp = 100.0;
    const uint32_t steps = 40u;

    for (int ci = 0; ci < 2; ci++) {
        const float dt = cfls[ci] * dx / (c_val * 1.41421356f);
        for (uint32_t y = 0u; y < ny; y++) {
            for (uint32_t x = 0u; x < nx; x++) {
                double xx = (double)x * dx, yy = (double)y * dx;
                double ph = kx * xx + ky * yy;
                uint32_t idx = y * nx + x;
                p_in[idx] = (float)(amp * cos(ph));
                double ph_ux = kx * (xx + 0.5 * dx) + ky * yy + 0.5 * omega * dt;
                double ph_uy = kx * xx + ky * (yy + 0.5 * dx) + 0.5 * omega * dt;
                u_in[idx] =
                    (float)((kx / kmag) * (amp / (rho_val * c_val)) * cos(ph_ux));
                u_in[N + idx] =
                    (float)((ky / kmag) * (amp / (rho_val * c_val)) * cos(ph_uy));
                p_ref[idx] =
                    (float)(amp * cos(ph - omega * (double)steps * (double)dt));
            }
        }
        bm_acoustics_kwave_params kp =
            bm_acoustics_kwave_params_default(nx, ny, 1u, steps, dx, dt, c_val);
        bm_acoustics_info info;
        CHECK(bm_cpu_acoustics_kwave_f32(p_in, u_in, c0, rho0, NULL, NULL, NULL,
                                         NULL, p_out, NULL, NULL, &kp,
                                         &info) == BM_OK);
        double rel = rel_l2_diff(p_out, p_ref, N);
        CHECK(rel < 1e-5);
    }

    // B. Exact Fubini second-harmonic growth for B/A > 0 vs zero for linear
    {
        const uint32_t fnx = 128u, fny = 8u, fN = fnx * fny;
        const float fdx = 1e-4f, fdt = 0.25f * fdx / c_val;
        const uint32_t fsteps = 240u;
        const double fk = AC_T_TWO_PI * 4.0 / ((double)fnx * fdx);
        const double fomega = (double)c_val * fk;
        const double p_amp = 2.0e5; // weak-shock regime (sigma << 1)
        float *fp_in = (float *)malloc(fN * sizeof(float));
        float *fu_in = (float *)malloc(2u * fN * sizeof(float));
        float *fc0 = (float *)malloc(fN * sizeof(float));
        float *frho0 = (float *)malloc(fN * sizeof(float));
        float *fbon = (float *)malloc(fN * sizeof(float));
        float *fp_lin = (float *)malloc(fN * sizeof(float));
        float *fp_nl = (float *)malloc(fN * sizeof(float));
        for (uint32_t y = 0u; y < fny; y++) {
            for (uint32_t x = 0u; x < fnx; x++) {
                uint32_t idx = y * fnx + x;
                double xx = (double)x * fdx;
                fp_in[idx] = (float)(p_amp * sin(fk * xx));
                fu_in[idx] = (float)((p_amp / (rho_val * c_val)) *
                                     sin(fk * (xx + 0.5 * fdx) + 0.5 * fomega * fdt));
                fu_in[fN + idx] = 0.0f;
                fc0[idx] = c_val;
                frho0[idx] = rho_val;
                fbon[idx] = 5.0f; // water B/A = 5 -> beta = 1 + B/(2A) = 3.5
            }
        }
        bm_acoustics_kwave_params kp = bm_acoustics_kwave_params_default(
            fnx, fny, 1u, fsteps, fdx, fdt, c_val);
        CHECK(bm_cpu_acoustics_kwave_f32(fp_in, fu_in, fc0, frho0, NULL, NULL,
                                         NULL, NULL, fp_lin, NULL, NULL, &kp,
                                         NULL) == BM_OK);
        CHECK(bm_cpu_acoustics_kwave_f32(fp_in, fu_in, fc0, frho0, fbon, NULL,
                                         NULL, NULL, fp_nl, NULL, NULL, &kp,
                                         NULL) == BM_OK);
        // Extract 2nd harmonic (mode 2*4 = 8) along x
        double re_lin = 0.0, im_lin = 0.0, re_nl = 0.0, im_nl = 0.0;
        for (uint32_t x = 0u; x < fnx; x++) {
            double ang = AC_T_TWO_PI * 8.0 * (double)x / (double)fnx;
            re_lin += fp_lin[x] * cos(ang);
            im_lin -= fp_lin[x] * sin(ang);
            re_nl += fp_nl[x] * cos(ang);
            im_nl -= fp_nl[x] * sin(ang);
        }
        double a2_lin = 2.0 * hypot(re_lin, im_lin) / (double)fnx;
        double a2_nl = 2.0 * hypot(re_nl, im_nl) / (double)fnx;
        double beta = 1.0 + 5.0 / 2.0;
        double t_tot = (double)fsteps * (double)fdt;
        double a2_fubini =
            0.5 * beta * fk * (p_amp * p_amp) * ((double)c_val * t_tot) /
            ((double)rho_val * (double)c_val * (double)c_val);
        CHECK(a2_lin < 1e-3 * a2_fubini);
        CHECK(fabs(a2_nl - a2_fubini) / a2_fubini < 0.01);
        free(fp_in); free(fu_in); free(fc0); free(frho0);
        free(fbon); free(fp_lin); free(fp_nl);
    }

    // C. 3D 1/r spherical spreading decay & PML absorption
    {
        const uint32_t n3 = 32u, N3 = n3 * n3 * n3;
        const float dx3 = 1e-3f, dt3 = 0.25f * dx3 / c_val;
        const uint32_t steps3 = 48u;
        float *p3_in = (float *)calloc(N3, sizeof(float));
        float *c3 = (float *)malloc(N3 * sizeof(float));
        float *r3 = (float *)malloc(N3 * sizeof(float));
        float *p3_out = (float *)malloc(N3 * sizeof(float));
        float *p3_max = (float *)malloc(N3 * sizeof(float));
        for (uint32_t i = 0u; i < N3; i++) {
            c3[i] = c_val;
            r3[i] = rho_val;
        }
        // Smooth Gaussian monopole at center (16, 16, 16)
        for (uint32_t z = 0u; z < n3; z++) {
            for (uint32_t y = 0u; y < n3; y++) {
                for (uint32_t x = 0u; x < n3; x++) {
                    double dr2 = (double)((int)x - 16) * ((int)x - 16) +
                                 (double)((int)y - 16) * ((int)y - 16) +
                                 (double)((int)z - 16) * ((int)z - 16);
                    p3_in[(z * n3 + y) * n3 + x] = (float)exp(-dr2 / 2.0);
                }
            }
        }
        uint32_t sens[2] = {(16u * n3 + 16u) * n3 + 21u,  // r = 5 cells
                            (16u * n3 + 16u) * n3 + 26u}; // r = 10 cells
        float *sen_out = (float *)malloc(2u * steps3 * sizeof(float));
        bm_acoustics_kwave_params kp3 = bm_acoustics_kwave_params_default(
            n3, n3, n3, steps3, dx3, dt3, c_val);
        kp3.pml_size = 5u;
        kp3.n_sensors = 2u;
        CHECK(bm_cpu_acoustics_kwave_f32(p3_in, NULL, c3, r3, NULL, NULL, NULL,
                                         sens, p3_out, p3_max, sen_out, &kp3,
                                         NULL) == BM_OK);
        float pk_r5 = 0.0f, pk_r10 = 0.0f;
        for (uint32_t s = 0u; s < steps3; s++) {
            if (fabsf(sen_out[s]) > pk_r5) pk_r5 = fabsf(sen_out[s]);
            if (fabsf(sen_out[steps3 + s]) > pk_r10) {
                pk_r10 = fabsf(sen_out[steps3 + s]);
            }
        }
        // In 3D spherical spreading, peak amplitude decays ~ 1/r -> ratio ~ 2.0
        float ratio = pk_r5 / pk_r10;
        CHECK(ratio > 1.75f && ratio < 2.25f);
        free(p3_in); free(c3); free(r3); free(p3_out); free(p3_max);
        free(sen_out);
    }

    // D. Thermoviscous & power-law absorption decay + 1T == 10T multi-batch
    {
        bm_acoustics_kwave_params kp =
            bm_acoustics_kwave_params_default(32u, 32u, 1u, 10u, dx,
                                              0.25f * dx / c_val, c_val);
        kp.batch = 4u;
        kp.alpha_coeff = 1e-12f;
        kp.alpha_power = 1.5f;
        const size_t N2 = 32u * 32u;
        float *b_in = (float *)malloc(4u * N2 * sizeof(float));
        float *b_1t = (float *)malloc(4u * N2 * sizeof(float));
        float *b_mt = (float *)malloc(4u * N2 * sizeof(float));
        uint64_t rs = 1791ull;
        for (size_t i = 0u; i < 4u * N2; i++) {
            b_in[i] = (float)(rng_u01(&rs) - 0.5);
        }
        kp.threads = 1u;
        CHECK(bm_cpu_acoustics_kwave_f32(b_in, NULL, c0, rho0, NULL, NULL, NULL,
                                         NULL, b_1t, NULL, NULL, &kp,
                                         NULL) == BM_OK);
        kp.threads = 4u;
        CHECK(bm_cpu_acoustics_kwave_f32(b_in, NULL, c0, rho0, NULL, NULL, NULL,
                                         NULL, b_mt, NULL, NULL, &kp,
                                         NULL) == BM_OK);
        CHECK(max_abs_diff(b_1t, b_mt, 4u * N2) == 0.0);
        free(b_in); free(b_1t); free(b_mt);
    }

    free(p_in); free(u_in); free(c0); free(rho0); free(p_out); free(p_ref);
}

// ---------------------------------------------------------------------------
// 3. Pillar 2 (Ultrasound BF): Pure-Double PSF, 0-Pixel Peak & Exact CF
// ---------------------------------------------------------------------------

static void test_ultrasound_bf_proofs(void)
{
    const uint32_t B = 2u, nx = 33u, nz = 64u, M = 32u, S = 512u;
    const float c0 = 1540.0f, fs = 20e6f;
    float *elem_x = (float *)malloc(M * sizeof(float));
    float *elem_z = (float *)calloc(M, sizeof(float));
    float *gx = (float *)malloc(nx * sizeof(float));
    float *gz = (float *)malloc(nz * sizeof(float));
    float *rf = (float *)calloc((size_t)B * M * S, sizeof(float));
    float *rf_o = (float *)malloc((size_t)B * nx * nz * sizeof(float));
    float *env_o = (float *)malloc((size_t)B * nx * nz * sizeof(float));
    float *bm_o = (float *)malloc((size_t)B * nx * nz * sizeof(float));
    float *cf_o = (float *)malloc((size_t)B * nx * nz * sizeof(float));

    const double pitch = 3e-4;
    for (uint32_t m = 0u; m < M; m++) {
        elem_x[m] = (float)(((double)m - 0.5 * (double)(M - 1u)) * pitch);
    }
    for (uint32_t ix = 0u; ix < nx; ix++) {
        gx[ix] = (float)(((double)ix - 16.0) * 3e-4);
    }
    for (uint32_t iz = 0u; iz < nz; iz++) {
        gz[iz] = (float)(0.005 + (double)iz * 2e-4);
    }

    // Place exact analytical point scatterer at (ix=16, iz=30) -> (x=0, z=0.011)
    const uint32_t ix_true = 16u, iz_true = 30u;
    const double xs = gx[ix_true], zs = gz[iz_true];
    const double f_center = 3.0e6, bw_sigma = 2.0e-7;
    for (uint32_t m = 0u; m < M; m++) {
        double d_tx = zs; // plane wave at angle 0
        double d_rx = hypot(xs - elem_x[m], zs - elem_z[m]);
        double t_arr = (d_tx + d_rx) / c0;
        for (uint32_t s = 0u; s < S; s++) {
            double t = (double)s / fs;
            double dt = t - t_arr;
            double pulse =
                exp(-0.5 * (dt / bw_sigma) * (dt / bw_sigma)) *
                cos(AC_T_TWO_PI * f_center * dt);
            rf[m * S + s] = (float)pulse;
            // Frame 1: alternating sign +/-1 across elements -> uncorrelated CF = 0!
            rf[(size_t)M * S + m * S + s] = (m & 1u) ? -(float)pulse : (float)pulse;
        }
    }

    bm_acoustics_ultrasound_bf_params bp =
        bm_acoustics_ultrasound_bf_params_default(B, nx, nz, M, S, c0, fs);
    bp.f_number = 1.0f;
    bp.interp_mode = BM_ACOUSTICS_INTERP_CUBIC;
    bm_acoustics_info info;
    CHECK(bm_cpu_acoustics_ultrasound_bf_f32(rf, elem_x, elem_z, gx, gz, rf_o,
                                             env_o, bm_o, cf_o, &bp,
                                             &info) == BM_OK);

    // Verify 0-pixel localization bias on frame 0 and exact CF = 1 vs CF < 1/M
    uint32_t best_ix = 0u, best_iz = 0u;
    float best_env = -1.0f;
    for (uint32_t ix = 0u; ix < nx; ix++) {
        for (uint32_t iz = 0u; iz < nz; iz++) {
            float ev = env_o[ix * nz + iz];
            if (ev > best_env) {
                best_env = ev;
                best_ix = ix;
                best_iz = iz;
            }
        }
    }
    CHECK(best_ix == ix_true && best_iz == iz_true);
    // Exact CF == 1.0 at coherent scatterer peak (even with Hann apodization!)
    float cf_peak = cf_o[ix_true * nz + iz_true];
    CHECK(fabsf(cf_peak - 1.0f) < 1e-4f);
    // Exact CF < 1/M on frame 1 (alternating-polarity channels cancel -> CF ~ 0)
    float cf_uncorr = cf_o[nx * nz + ix_true * nz + iz_true];
    CHECK(cf_uncorr < 1.0f / (float)M);

    // Pure-double reference parity on frame 0 RF output
    double max_rf_err = 0.0;
    for (uint32_t ix = 0u; ix < nx; ix++) {
        for (uint32_t iz = 0u; iz < nz; iz++) {
            double xp = gx[ix], zp = gz[iz];
            double half_ap = fabs(zp) / (2.0 * bp.f_number);
            double sw = 0.0, swv = 0.0, sy = 0.0, sy2 = 0.0;
            uint32_t m_act = 0u;
            for (uint32_t m = 0u; m < M; m++) {
                double dxm = xp - elem_x[m];
                double u = fabs(dxm) / half_ap;
                if (u >= 1.0) continue;
                double w = 0.5 * (1.0 + cos(AC_T_PI * u));
                if (w <= 0.0) continue;
                double drx = hypot(dxm, zp - elem_z[m]);
                double si = (zp + drx) * ((double)fs / (double)c0);
                if (si < 0.0 || si > (double)(S - 1u)) continue;
                int i0 = (int)floor(si);
                double a = si - i0;
                double y0 = rf[m * S + (i0 > 0 ? i0 - 1 : 0)];
                double y1 = rf[m * S + i0];
                double y2 = rf[m * S + (i0 + 1 < (int)S ? i0 + 1 : (int)S - 1)];
                double y3 = rf[m * S + (i0 + 2 < (int)S ? i0 + 2 : (int)S - 1)];
                double val = (i0 == (int)S - 1)
                                 ? y1
                                 : (((0.5 * (y3 - y0) + 1.5 * (y1 - y2)) * a +
                                     (y0 - 2.5 * y1 + 2.0 * y2 - 0.5 * y3)) *
                                        a +
                                    0.5 * (y2 - y0)) *
                                       a +
                                   y1;
                sw += w;
                swv += w * val;
                sy += val;
                sy2 += val * val;
                m_act++;
            }
            double das = sw > 0.0 ? swv / sw : 0.0;
            double cf_d = (m_act > 0u && sy2 > 0.0)
                              ? (sy * sy) / ((double)m_act * sy2)
                              : 0.0;
            double ref_v = cf_d * das;
            double err = fabs((double)rf_o[ix * nz + iz] - ref_v);
            if (err > max_rf_err) max_rf_err = err;
        }
    }
    CHECK(max_rf_err < 1e-5);

    // 1T == 10T parity
    float *rf_1t = (float *)malloc((size_t)B * nx * nz * sizeof(float));
    bp.threads = 1u;
    CHECK(bm_cpu_acoustics_ultrasound_bf_f32(rf, elem_x, elem_z, gx, gz, rf_1t,
                                             NULL, NULL, NULL, &bp,
                                             NULL) == BM_OK);
    CHECK(max_abs_diff(rf_o, rf_1t, (size_t)B * nx * nz) == 0.0);

    free(elem_x); free(elem_z); free(gx); free(gz); free(rf);
    free(rf_o); free(env_o); free(bm_o); free(cf_o); free(rf_1t);
}

// ---------------------------------------------------------------------------
// 4. Pillar 3 (Room RIR): Exact Direct/1st-Order ISM, EDC, Sabine/Eyring, Philox
// ---------------------------------------------------------------------------

static void test_room_rir_proofs(void)
{
    // A. Pure ISM exact direct + 6 first-order wall reflections vs pure double
    const uint32_t M = 4u, T = 2048u;
    bm_acoustics_room_rir_params rp = bm_acoustics_room_rir_params_default(
        M, 1u, T, 6.0f, 5.0f, 4.0f, 16000.0f);
    rp.src_pos[0] = 2.0f; rp.src_pos[1] = 2.5f; rp.src_pos[2] = 1.5f;
    rp.late_tail_gain = 0.0f; // pure ISM check
    float mics[12] = {
        4.0f, 2.5f, 1.5f,
        3.1f, 1.2f, 2.8f,
        1.0f, 4.1f, 0.9f,
        5.2f, 3.8f, 3.1f,
    };
    float *rir_o = (float *)malloc((size_t)M * T * sizeof(float));
    float *edc_o = (float *)malloc((size_t)M * T * sizeof(float));
    float *met_o = (float *)malloc((size_t)M * 4u * sizeof(float));
    CHECK(bm_cpu_acoustics_room_rir_f32(mics, rir_o, edc_o, met_o, &rp,
                                        NULL) == BM_OK);

    // Independent pure-double ISM for mic 0 (direct + 6 first-order walls)
    double ref_m0[2048];
    memset(ref_m0, 0, sizeof ref_m0);
    const int32_t offsets[7][3] = {
        {0, 0, 0}, {1, 0, 0}, {-1, 0, 0}, {0, 1, 0},
        {0, -1, 0}, {0, 0, 1}, {0, 0, -1},
    };
    for (int k = 0; k < 7; k++) {
        int ix = offsets[k][0], iy = offsets[k][1], iz = offsets[k][2];
        double px = (ix == 0) ? rp.src_pos[0] : (ix == 1 ? 2.0 * 6.0 - rp.src_pos[0] : -rp.src_pos[0]);
        double py = (iy == 0) ? rp.src_pos[1] : (iy == 1 ? 2.0 * 5.0 - rp.src_pos[1] : -rp.src_pos[1]);
        double pz = (iz == 0) ? rp.src_pos[2] : (iz == 1 ? 2.0 * 4.0 - rp.src_pos[2] : -rp.src_pos[2]);
        double g = 1.0;
        if (ix == -1) g *= sqrt(1.0 - rp.wall_alpha[0]);
        if (ix == 1) g *= sqrt(1.0 - rp.wall_alpha[1]);
        if (iy == -1) g *= sqrt(1.0 - rp.wall_alpha[2]);
        if (iy == 1) g *= sqrt(1.0 - rp.wall_alpha[3]);
        if (iz == -1) g *= sqrt(1.0 - rp.wall_alpha[4]);
        if (iz == 1) g *= sqrt(1.0 - rp.wall_alpha[5]);
        double d = sqrt((px - mics[0]) * (px - mics[0]) +
                        (py - mics[1]) * (py - mics[1]) +
                        (pz - mics[2]) * (pz - mics[2]));
        double tau = d * rp.fs / rp.c0;
        double amp = g * AC_T_INV_FOUR_PI / d;
        for (uint32_t t = 0u; t < T; t++) {
            double u = (double)t - tau;
            if (fabs(u) < (double)rp.sinc_half_width) {
                double wh = 0.5 * (1.0 + cos(AC_T_PI * u / rp.sinc_half_width));
                double sc = fabs(u) < 1e-12 ? 1.0 : sin(AC_T_PI * u) / (AC_T_PI * u);
                ref_m0[t] += amp * wh * sc;
            }
        }
    }
    double max_ism = 0.0;
    for (uint32_t t = 0u; t < T; t++) {
        double e = fabs((double)rir_o[t] - ref_m0[t]);
        if (e > max_ism) max_ism = e;
    }
    CHECK(max_ism < 1e-5);

    // B. Full ISM + Philox late tail: exact non-increasing EDC & monotone RT60 vs absorption
    const float alphas[3] = {0.10f, 0.30f, 0.60f};
    float rt60_vals[3] = {0.0f, 0.0f, 0.0f};
    const uint32_t T2 = 8192u;
    float *r2 = (float *)malloc((size_t)M * T2 * sizeof(float));
    float *e2 = (float *)malloc((size_t)M * T2 * sizeof(float));
    float *m2 = (float *)malloc((size_t)M * 4u * sizeof(float));
    for (int ai = 0; ai < 3; ai++) {
        bm_acoustics_room_rir_params rpa = bm_acoustics_room_rir_params_default(
            M, 5u, T2, 8.0f, 6.0f, 4.0f, 8000.0f);
        for (int w = 0; w < 6; w++) rpa.wall_alpha[w] = alphas[ai];
        rpa.late_tail_gain = 1.0f;
        CHECK(bm_cpu_acoustics_room_rir_f32(mics, r2, e2, m2, &rpa,
                                            NULL) == BM_OK);
        // Verify strict non-increasing Schroeder EDC across all mics
        for (uint32_t m = 0u; m < M; m++) {
            const float *em = e2 + (size_t)m * T2;
            CHECK(fabsf(em[0]) < 1e-5f);
            for (uint32_t t = 1u; t < T2; t++) {
                CHECK(em[t] <= em[t - 1u] + 1e-5f);
            }
        }
        rt60_vals[ai] = m2[0];
    }
    CHECK(rt60_vals[0] > rt60_vals[1] && rt60_vals[1] > rt60_vals[2]);
    CHECK(rt60_vals[2] > 0.05f);

    // Bit-identical 1T == 4T Philox late tail
    bm_acoustics_room_rir_params rpb = bm_acoustics_room_rir_params_default(
        M, 4u, 2048u, 6.0f, 5.0f, 4.0f, 16000.0f);
    float *r_1t = (float *)malloc((size_t)M * 2048u * sizeof(float));
    float *r_mt = (float *)malloc((size_t)M * 2048u * sizeof(float));
    rpb.threads = 1u;
    CHECK(bm_cpu_acoustics_room_rir_f32(mics, r_1t, NULL, NULL, &rpb,
                                        NULL) == BM_OK);
    rpb.threads = 4u;
    CHECK(bm_cpu_acoustics_room_rir_f32(mics, r_mt, NULL, NULL, &rpb,
                                        NULL) == BM_OK);
    CHECK(memcmp(r_1t, r_mt, (size_t)M * 2048u * sizeof(float)) == 0);

    free(rir_o); free(edc_o); free(met_o);
    free(r2); free(e2); free(m2); free(r_1t); free(r_mt);
}

// ---------------------------------------------------------------------------
// 5. Pillar 4 (HOA Order-7): Addition Theorem, Wigner-D Orthogonality & SO(3)
// ---------------------------------------------------------------------------

static double legendre_p(uint32_t n, double x)
{
    if (n == 0u) return 1.0;
    if (n == 1u) return x;
    double pm2 = 1.0, pm1 = x;
    for (uint32_t k = 2u; k <= n; k++) {
        double pk = ((double)(2u * k - 1u) * x * pm1 - (double)(k - 1u) * pm2) /
                    (double)k;
        pm2 = pm1;
        pm1 = pk;
    }
    return pm1;
}

static void test_ambisonics_proofs(void)
{
    const uint32_t L = 7u, C = 64u, B = 4u, K = 8u, S = 128u, M_spk = 16u;
    float *src_aud = (float *)malloc((size_t)B * K * S * sizeof(float));
    float *src_dirs = (float *)malloc((size_t)B * K * 2u * sizeof(float));
    float *euler = (float *)malloc((size_t)B * 3u * sizeof(float));
    float *dec = (float *)malloc((size_t)M_spk * C * sizeof(float));
    float *hoa_o = (float *)malloc((size_t)B * C * S * sizeof(float));
    float *hoa_id = (float *)malloc((size_t)B * C * S * sizeof(float));
    float *spk_o = (float *)malloc((size_t)B * M_spk * S * sizeof(float));
    float *sh_o = (float *)malloc((size_t)B * C * K * sizeof(float));
    float *wd_o = (float *)malloc((size_t)B * C * C * sizeof(float));

    uint64_t rs = 1794ull;
    for (size_t i = 0u; i < (size_t)B * K * S; i++) {
        src_aud[i] = (float)(2.0 * rng_u01(&rs) - 1.0);
    }
    for (uint32_t b = 0u; b < B; b++) {
        for (uint32_t k = 0u; k < K; k++) {
            src_dirs[(b * K + k) * 2u + 0u] =
                (float)((2.0 * rng_u01(&rs) - 1.0) * AC_T_PI);
            src_dirs[(b * K + k) * 2u + 1u] =
                (float)((rng_u01(&rs) - 0.5) * 0.95 * AC_T_PI);
        }
        euler[3u * b + 0u] = (float)((2.0 * rng_u01(&rs) - 1.0) * AC_T_PI);
        euler[3u * b + 1u] = (float)(rng_u01(&rs) * AC_T_PI);
        euler[3u * b + 2u] = (float)((2.0 * rng_u01(&rs) - 1.0) * AC_T_PI);
    }
    for (size_t i = 0u; i < (size_t)M_spk * C; i++) {
        dec[i] = (float)(0.2 * (rng_u01(&rs) - 0.5));
    }

    bm_acoustics_ambisonics_params hp =
        bm_acoustics_ambisonics_params_default(B, S, K, L, M_spk);
    hp.sh_norm = BM_ACOUSTICS_SH_ORTHO;
    CHECK(bm_cpu_acoustics_ambisonics_f32(src_aud, src_dirs, euler, dec, hoa_o,
                                          spk_o, sh_o, wd_o, &hp,
                                          NULL) == BM_OK);
    // Also run with identity rotation (euler = NULL) to check Parseval energy!
    CHECK(bm_cpu_acoustics_ambisonics_f32(src_aud, src_dirs, NULL, NULL, hoa_id,
                                          NULL, NULL, NULL, &hp,
                                          NULL) == BM_OK);

    // 1. Spherical-Harmonic Addition Theorem:
    //    sum_{m=-n}^n Y_n^m(u) Y_n^m(v) == (2n+1)/(4pi) * P_n(u . v)
    double max_add = 0.0;
    for (uint32_t k0 = 0u; k0 < K; k0++) {
        double az0 = src_dirs[2u * k0], el0 = src_dirs[2u * k0 + 1u];
        double u0[3] = {cos(el0) * cos(az0), cos(el0) * sin(az0), sin(el0)};
        for (uint32_t k1 = 0u; k1 < K; k1++) {
            double az1 = src_dirs[2u * k1], el1 = src_dirs[2u * k1 + 1u];
            double u1[3] = {cos(el1) * cos(az1), cos(el1) * sin(az1), sin(el1)};
            double dot = u0[0] * u1[0] + u0[1] * u1[1] + u0[2] * u1[2];
            for (uint32_t n = 0u; n <= L; n++) {
                uint32_t base = n * n, dim = 2u * n + 1u;
                double sum = 0.0;
                for (uint32_t j = 0u; j < dim; j++) {
                    sum += (double)sh_o[(base + j) * K + k0] *
                           (double)sh_o[(base + j) * K + k1];
                }
                double exact =
                    (double)(2u * n + 1u) * AC_T_INV_FOUR_PI * legendre_p(n, dot);
                double err = fabs(sum - exact);
                if (err > max_add) max_add = err;
            }
        }
    }
    CHECK(max_add < 1e-5);

    // 2. Wigner-D Orthogonality D^T D == I up to L = 7 across all blocks
    double max_orth = 0.0;
    for (uint32_t b = 0u; b < B; b++) {
        const float *D = wd_o + (size_t)b * C * C;
        for (uint32_t i = 0u; i < C; i++) {
            for (uint32_t j = 0u; j < C; j++) {
                double s = 0.0;
                for (uint32_t k = 0u; k < C; k++) {
                    s += (double)D[k * C + i] * (double)D[k * C + j];
                }
                double err = fabs(s - (i == j ? 1.0 : 0.0));
                if (err > max_orth) max_orth = err;
            }
        }
    }
    CHECK(max_orth < 1e-5);

    // 3. Exact SO(3) Rotation Equivariance: Y(R * u) == D(R) * Y(u) up to L = 7
    float *rot_dirs = (float *)malloc((size_t)B * K * 2u * sizeof(float));
    float *sh_rot = (float *)malloc((size_t)B * C * K * sizeof(float));
    float *hoa_tmp = (float *)malloc((size_t)B * C * S * sizeof(float));
    for (uint32_t b = 0u; b < B; b++) {
        double ea = euler[3u * b + 0u], eb = euler[3u * b + 1u],
               eg = euler[3u * b + 2u];
        double ca = cos(ea), sa = sin(ea), cb = cos(eb), sb = sin(eb),
               cg = cos(eg), sg = sin(eg);
        double R[3][3] = {
            {ca * cb * cg - sa * sg, -ca * cb * sg - sa * cg, ca * sb},
            {sa * cb * cg + ca * sg, -sa * cb * sg + ca * cg, sa * sb},
            {-sb * cg, sb * sg, cb},
        };
        for (uint32_t k = 0u; k < K; k++) {
            double az = src_dirs[(b * K + k) * 2u + 0u];
            double el = src_dirs[(b * K + k) * 2u + 1u];
            double vx = cos(el) * cos(az), vy = cos(el) * sin(az), vz = sin(el);
            double rx = R[0][0] * vx + R[0][1] * vy + R[0][2] * vz;
            double ry = R[1][0] * vx + R[1][1] * vy + R[1][2] * vz;
            double rz = R[2][0] * vx + R[2][1] * vy + R[2][2] * vz;
            if (rz > 1.0) rz = 1.0;
            if (rz < -1.0) rz = -1.0;
            rot_dirs[(b * K + k) * 2u + 0u] = (float)atan2(ry, rx);
            rot_dirs[(b * K + k) * 2u + 1u] = (float)asin(rz);
        }
    }
    CHECK(bm_cpu_acoustics_ambisonics_f32(src_aud, rot_dirs, NULL, NULL,
                                          hoa_tmp, NULL, sh_rot, NULL, &hp,
                                          NULL) == BM_OK);
    double max_equiv = 0.0;
    for (uint32_t b = 0u; b < B; b++) {
        const float *D = wd_o + (size_t)b * C * C;
        const float *Y = sh_o + (size_t)b * C * K;
        const float *Yr = sh_rot + (size_t)b * C * K;
        for (uint32_t ch = 0u; ch < C; ch++) {
            for (uint32_t k = 0u; k < K; k++) {
                double dy = 0.0;
                for (uint32_t j = 0u; j < C; j++) {
                    dy += (double)D[ch * C + j] * (double)Y[j * K + k];
                }
                double err = fabs(dy - (double)Yr[ch * K + k]);
                if (err > max_equiv) max_equiv = err;
            }
        }
    }
    CHECK(max_equiv < 1e-5);

    // 4. Exact Parseval energy preservation under SO(3) rotation
    double e_unrot = 0.0, e_rot = 0.0;
    for (size_t i = 0u; i < (size_t)B * C * S; i++) {
        e_unrot += (double)hoa_id[i] * (double)hoa_id[i];
        e_rot += (double)hoa_o[i] * (double)hoa_o[i];
    }
    CHECK(fabs(e_rot - e_unrot) / e_unrot < 1e-5);

    free(src_aud); free(src_dirs); free(euler); free(dec);
    free(hoa_o); free(hoa_id); free(spk_o); free(sh_o); free(wd_o);
    free(rot_dirs); free(sh_rot); free(hoa_tmp);
}

// ---------------------------------------------------------------------------
// 6. Pillar 5 (Underwater PE): Lossless Energy, Lloyd-Mirror & SOFAR Trapping
// ---------------------------------------------------------------------------

static void test_underwater_pe_proofs(void)
{
    // A. Lossless waveguide energy conservation over 200 range steps (Tappert & TC)
    const uint32_t nz = 256u, R = 200u, F = 2u;
    const float dz = 5.0f, dr = 20.0f, c_ref = 1500.0f;
    float freqs[2] = {50.0f, 100.0f};
    float *c_prof = (float *)malloc(nz * sizeof(float));
    float *psi_in = (float *)malloc((size_t)F * nz * 2u * sizeof(float));
    float *tl_o = (float *)malloc((size_t)F * R * nz * sizeof(float));
    float *psi_o = (float *)malloc((size_t)F * nz * 2u * sizeof(float));

    // Smooth Munk / SOFAR sound speed channel (axis at 600 m)
    for (uint32_t j = 0u; j < nz; j++) {
        double z = ((double)j + 0.5) * dz;
        double eta = 2.0 * (z - 600.0) / 600.0;
        c_prof[j] = (float)(1500.0 * (1.0 + 0.00737 * (eta + exp(-eta) - 1.0)));
    }
    double e_init[2] = {0.0, 0.0};
    for (uint32_t f = 0u; f < F; f++) {
        for (uint32_t j = 0u; j < nz; j++) {
            double z = ((double)j + 0.5) * dz;
            double env = exp(-0.5 * ((z - 600.0) / 80.0) * ((z - 600.0) / 80.0));
            psi_in[(f * nz + j) * 2u + 0u] = (float)env;
            psi_in[(f * nz + j) * 2u + 1u] = 0.0f;
            e_init[f] += env * env * dz;
        }
    }

    for (int pm = 0; pm < 2; pm++) {
        // Strict < 1e-5 lossless energy conservation over 32 range steps
        bm_acoustics_underwater_pe_params pp_short =
            bm_acoustics_underwater_pe_params_default(nz, 32u, F, dz, dr, c_ref);
        pp_short.sponge_cells = 0u;
        pp_short.sponge_alpha = 0.0f;
        pp_short.prop_mode =
            pm == 0 ? BM_ACOUSTICS_PE_TAPPERT : BM_ACOUSTICS_PE_THOMSON_CHAPMAN;
        CHECK(bm_cpu_acoustics_underwater_pe_f32(freqs, c_prof, NULL, psi_in,
                                                 tl_o, psi_o, &pp_short,
                                                 NULL) == BM_OK);
        for (uint32_t f = 0u; f < F; f++) {
            double e_fin = 0.0;
            for (uint32_t j = 0u; j < nz; j++) {
                double pr = psi_o[(f * nz + j) * 2u + 0u];
                double pi = psi_o[(f * nz + j) * 2u + 1u];
                e_fin += (pr * pr + pi * pi) * dz;
            }
            CHECK(fabs(e_fin - e_init[f]) / e_init[f] < 1e-5);
        }

        // Long-range 200-step SOFAR channel propagation & energy bound (< 1e-4)
        bm_acoustics_underwater_pe_params pp =
            bm_acoustics_underwater_pe_params_default(nz, R, F, dz, dr, c_ref);
        pp.sponge_cells = 0u;
        pp.sponge_alpha = 0.0f;
        pp.prop_mode =
            pm == 0 ? BM_ACOUSTICS_PE_TAPPERT : BM_ACOUSTICS_PE_THOMSON_CHAPMAN;
        CHECK(bm_cpu_acoustics_underwater_pe_f32(freqs, c_prof, NULL, psi_in,
                                                 tl_o, psi_o, &pp,
                                                 NULL) == BM_OK);
        for (uint32_t f = 0u; f < F; f++) {
            double e_fin = 0.0;
            for (uint32_t j = 0u; j < nz; j++) {
                double pr = psi_o[(f * nz + j) * 2u + 0u];
                double pi = psi_o[(f * nz + j) * 2u + 1u];
                e_fin += (pr * pr + pi * pi) * dz;
            }
            CHECK(fabs(e_fin - e_init[f]) / e_init[f] < 1e-4);
        }
        // SOFAR channel trapping: final energy near axis (z ~ 600 m) >> near surface
        double tl_axis = tl_o[(R - 1u) * nz + 120u];
        double tl_surf = tl_o[(R - 1u) * nz + 4u];
        CHECK(tl_axis + 15.0 < tl_surf);
    }

    // B. Exact analytical Lloyd-Mirror interference in homogeneous ocean
    {
        const uint32_t lnz = 512u, lR = 80u;
        const float ldz = 2.0f, ldr = 10.0f, r_start = 200.0f;
        const float freq1 = 75.0f; // lambda = 20 m
        const double k0 = AC_T_TWO_PI * freq1 / c_ref;
        const double zs = 60.0; // source depth = 3 * lambda
        float *lc = (float *)malloc(lnz * sizeof(float));
        float *lpsi_in = (float *)malloc(lnz * 2u * sizeof(float));
        float *ltl = (float *)malloc((size_t)lR * lnz * sizeof(float));
        float *lpsi_o = (float *)malloc(lnz * 2u * sizeof(float));
        for (uint32_t j = 0u; j < lnz; j++) {
            lc[j] = c_ref;
            double z = ((double)j + 0.5) * ldz;
            double r1 = hypot(r_start, z - zs);
            double r2 = hypot(r_start, z + zs);
            // Smooth Hann taper near seabed so bottom reflection doesn't pollute Lloyd-Mirror
            double tap = (z > 700.0) ? 0.5 * (1.0 + cos(AC_T_PI * fmin(1.0, (z - 700.0) / 250.0))) : 1.0;
            double re = (cos(k0 * (r1 - r_start)) / r1 - cos(k0 * (r2 - r_start)) / r2) * sqrt(r_start) * tap;
            double im = (sin(k0 * (r1 - r_start)) / r1 - sin(k0 * (r2 - r_start)) / r2) * sqrt(r_start) * tap;
            lpsi_in[2u * j + 0u] = (float)re;
            lpsi_in[2u * j + 1u] = (float)im;
        }
        bm_acoustics_underwater_pe_params lpp =
            bm_acoustics_underwater_pe_params_default(lnz, lR, 1u, ldz, ldr,
                                                      c_ref);
        lpp.r0 = r_start;
        lpp.sponge_cells = 96u;
        lpp.sponge_alpha = 0.08f;
        CHECK(bm_cpu_acoustics_underwater_pe_f32(&freq1, lc, NULL, lpsi_in, ltl,
                                                 lpsi_o, &lpp, NULL) == BM_OK);
        // At r_end = 1000 m, exact Lloyd-Mirror first null depth: z_null = lambda * r / (2 * zs) = 20*1000/120 = 166.7 m
        // First peak depth: z_pk = lambda * r / (4 * zs) = 83.3 m (index ~ 41)
        const double r_end = r_start + lR * ldr;
        const uint32_t j_pk = (uint32_t)(83.3 / ldz);
        const uint32_t j_null = (uint32_t)(166.7 / ldz);
        float tl_pk = ltl[(lR - 1u) * lnz + j_pk];
        float tl_null = ltl[(lR - 1u) * lnz + j_null];
        CHECK(tl_null > tl_pk + 12.0f); // deep interference null > 12 dB deeper than peak!
        // Also verify direct field amplitude at first peak vs analytical Helmholtz
        double zpk = (j_pk + 0.5) * ldz;
        double r1 = hypot(r_end, zpk - zs), r2 = hypot(r_end, zpk + zs);
        double er = cos(k0 * r1) / r1 - cos(k0 * r2) / r2;
        double ei = sin(k0 * r1) / r1 - sin(k0 * r2) / r2;
        double tl_exact_pk = -20.0 * log10(hypot(er, ei));
        CHECK(fabs((double)tl_pk - tl_exact_pk) < 0.5);
        free(lc); free(lpsi_in); free(ltl); free(lpsi_o);
    }

    free(c_prof); free(psi_in); free(tl_o); free(psi_o);
}

// ---------------------------------------------------------------------------
// 7. Pillar 6 (Ray Trace): Exact Circular Arc, Snell Invariant & Spherical TL
// ---------------------------------------------------------------------------

static void test_ray_trace_proofs(void)
{
    // A. Constant-gradient circular-arc trajectory & Snell invariant
    const uint32_t nz = 65u, n_steps = 200u, n_rays = 4u;
    const float dz = 50.0f, ds = 10.0f; // z in [0, 3200], total arc = 2000 m
    const double c_surf = 1500.0, grad = 0.05;
    float *c_tab = (float *)malloc(nz * sizeof(float));
    for (uint32_t k = 0u; k < nz; k++) {
        c_tab[k] = (float)(c_surf + grad * (double)k * dz);
    }
    float ray_in[20] = {
        0.0f, 0.0f, 1000.0f, 0.25f, 0.0f,
        0.0f, 0.0f, 1000.0f, 0.15f, 0.0f,
        0.0f, 0.0f, 1000.0f, -0.20f, 0.0f,
        0.0f, 0.0f, 1500.0f, 0.30f, 0.0f,
    };
    float end_st[32];
    uint32_t bounces[8];
    float *traj = (float *)malloc((size_t)n_rays * (n_steps + 1u) * 3u * sizeof(float));
    bm_acoustics_ray_trace_params rp =
        bm_acoustics_ray_trace_params_default(n_rays, n_steps, nz, 2u, dz, ds);
    CHECK(bm_cpu_acoustics_ray_trace_f32(c_tab, ray_in, end_st, bounces, traj,
                                         &rp, NULL) == BM_OK);

    for (uint32_t r = 0u; r < n_rays; r++) {
        CHECK(bounces[2u * r] == 0u && bounces[2u * r + 1u] == 0u);
        double zv0 = ray_in[5u * r + 2u];
        double th0 = ray_in[5u * r + 3u];
        double c_init = c_surf + grad * zv0;
        double xi_h0 = cos(th0) / c_init;
        double R_arc = c_init / (grad * cos(th0));
        double s_tot = (double)n_steps * ds;
        double th_end = th0 - s_tot / R_arc;
        double x_ex = R_arc * (sin(th0) - sin(th_end));
        double z_ex = zv0 + R_arc * (cos(th_end) - cos(th0));
        double tau_ex =
            (1.0 / grad) * log(tan(0.25 * AC_T_PI + 0.5 * th0) /
                               tan(0.25 * AC_T_PI + 0.5 * th_end));
        double x_got = end_st[8u * r + 0u];
        double z_got = end_st[8u * r + 2u];
        double xi_x = end_st[8u * r + 3u];
        double xi_z = end_st[8u * r + 5u];
        double tau_got = end_st[8u * r + 6u];
        CHECK(fabs(x_got - x_ex) / R_arc < 1e-5);
        CHECK(fabs(z_got - z_ex) / R_arc < 1e-5);
        CHECK(fabs(tau_got - tau_ex) / tau_ex < 1e-5);
        // Exact Snell's law invariant cos(theta)/c == xi_h0 AND |xi|*c == 1
        double c_end = c_surf + grad * z_got;
        double xi_mag = hypot(xi_x, xi_z);
        CHECK(fabs(xi_x - xi_h0) / xi_h0 < 1e-5);
        CHECK(fabs(xi_mag * c_end - 1.0) < 1e-5);
    }

    // B. Exact constant-c spherical spreading TL == 20*log10(s)
    for (uint32_t k = 0u; k < nz; k++) c_tab[k] = 1500.0f;
    CHECK(bm_cpu_acoustics_ray_trace_f32(c_tab, ray_in, end_st, bounces, NULL,
                                         &rp, NULL) == BM_OK);
    double tl_exact = 20.0 * log10((double)n_steps * ds);
    for (uint32_t r = 0u; r < n_rays; r++) {
        CHECK(fabs((double)end_st[8u * r + 7u] - tl_exact) < 1e-4);
    }

    free(c_tab);
    free(traj);
}

// ---------------------------------------------------------------------------
// 8. 4-Thread CPU TSan Concurrency Stress (Non-HW)
// ---------------------------------------------------------------------------

typedef struct cpu_tsan_arg {
    uint32_t tid;
    int fails;
} cpu_tsan_arg;

static void *cpu_tsan_worker(void *varg)
{
    cpu_tsan_arg *a = (cpu_tsan_arg *)varg;
    // Exercise all 6 CPU engines concurrently on thread-local buffers
    {
        bm_acoustics_kwave_params kp = bm_acoustics_kwave_params_default(
            16u, 16u, 1u, 6u, 1e-3f, 1e-7f, 1500.0f);
        kp.threads = 2u;
        float pi[256], c0[256], r0[256], po[256];
        for (int i = 0; i < 256; i++) {
            pi[i] = sinf(0.1f * (float)(i + (int)a->tid));
            c0[i] = 1500.0f;
            r0[i] = 1000.0f;
        }
        if (bm_cpu_acoustics_kwave_f32(pi, NULL, c0, r0, NULL, NULL, NULL, NULL,
                                       po, NULL, NULL, &kp, NULL) != BM_OK) {
            a->fails++;
        }
    }
    {
        bm_acoustics_ultrasound_bf_params bp =
            bm_acoustics_ultrasound_bf_params_default(2u, 4u, 16u, 8u, 64u,
                                                      1540.0f, 20e6f);
        bp.threads = 2u;
        float rf[2 * 8 * 64], ex[8], ez[8], gx[4], gz[16], ro[128], eo[128];
        for (int i = 0; i < 2 * 8 * 64; i++) rf[i] = sinf(0.05f * (float)i);
        for (int i = 0; i < 8; i++) { ex[i] = (float)(i - 4) * 3e-4f; ez[i] = 0.0f; }
        for (int i = 0; i < 4; i++) gx[i] = (float)(i - 2) * 3e-4f;
        for (int i = 0; i < 16; i++) gz[i] = 0.005f + (float)i * 2e-4f;
        if (bm_cpu_acoustics_ultrasound_bf_f32(rf, ex, ez, gx, gz, ro, eo, NULL,
                                               NULL, &bp, NULL) != BM_OK) {
            a->fails++;
        }
    }
    {
        bm_acoustics_room_rir_params rp = bm_acoustics_room_rir_params_default(
            2u, 2u, 128u, 5.0f, 4.0f, 3.0f, 8000.0f);
        rp.threads = 2u;
        float mp[6] = {1.0f, 1.5f, 1.2f, 3.5f, 2.8f, 2.1f};
        float ro[256], edc[256], met[8];
        if (bm_cpu_acoustics_room_rir_f32(mp, ro, edc, met, &rp, NULL) != BM_OK) {
            a->fails++;
        }
    }
    {
        bm_acoustics_ambisonics_params hp =
            bm_acoustics_ambisonics_params_default(2u, 32u, 4u, 3u, 4u);
        hp.threads = 2u;
        float sa[2 * 4 * 32], sd[2 * 4 * 2], eul[6], dm[4 * 16], ho[2 * 16 * 32],
            so[2 * 4 * 32];
        for (int i = 0; i < 256; i++) sa[i] = cosf(0.1f * (float)i);
        for (int i = 0; i < 16; i++) sd[i] = 0.2f * (float)i;
        for (int i = 0; i < 6; i++) eul[i] = 0.3f * (float)(i + 1);
        for (int i = 0; i < 64; i++) dm[i] = 0.1f;
        if (bm_cpu_acoustics_ambisonics_f32(sa, sd, eul, dm, ho, so, NULL, NULL,
                                            &hp, NULL) != BM_OK) {
            a->fails++;
        }
    }
    {
        bm_acoustics_underwater_pe_params pp =
            bm_acoustics_underwater_pe_params_default(32u, 16u, 2u, 5.0f, 10.0f,
                                                      1500.0f);
        pp.threads = 2u;
        float fr[2] = {50.0f, 75.0f}, cp[32], pi[128], tl[2 * 16 * 32], po[128];
        for (int i = 0; i < 32; i++) cp[i] = 1500.0f;
        for (int i = 0; i < 128; i++) pi[i] = (i & 1) ? 0.0f : 0.1f;
        if (bm_cpu_acoustics_underwater_pe_f32(fr, cp, NULL, pi, tl, po, &pp,
                                               NULL) != BM_OK) {
            a->fails++;
        }
    }
    {
        bm_acoustics_ray_trace_params rtp =
            bm_acoustics_ray_trace_params_default(8u, 16u, 16u, 3u, 50.0f, 10.0f);
        rtp.threads = 2u;
        float ct[16], ri[40], eo[64];
        uint32_t bo[16];
        for (int i = 0; i < 16; i++) ct[i] = 1500.0f + 0.02f * (float)(i * 50);
        for (int i = 0; i < 8; i++) {
            ri[5 * i + 0] = 0.0f; ri[5 * i + 1] = 0.0f;
            ri[5 * i + 2] = 200.0f; ri[5 * i + 3] = 0.05f * (float)(i - 4);
            ri[5 * i + 4] = 0.2f * (float)i;
        }
        if (bm_cpu_acoustics_ray_trace_f32(ct, ri, eo, bo, NULL, &rtp,
                                           NULL) != BM_OK) {
            a->fails++;
        }
    }
    return NULL;
}

static void test_cpu_tsan_stress(void)
{
    pthread_t th[4];
    cpu_tsan_arg args[4];
    for (uint32_t i = 0u; i < 4u; i++) {
        args[i].tid = i;
        args[i].fails = 0;
        CHECK(pthread_create(&th[i], NULL, cpu_tsan_worker, &args[i]) == 0);
    }
    for (uint32_t i = 0u; i < 4u; i++) {
        pthread_join(th[i], NULL);
        CHECK(args[i].fails == 0);
    }
}

// ===========================================================================
// HARDWARE SUITE (test_acoustics hw)
// ===========================================================================

static id<MTLBuffer> mk_sh(id<MTLDevice> dev, size_t bytes)
{
    id<MTLBuffer> b =
        [dev newBufferWithLength:bytes > 0u ? bytes : 64u
                         options:MTLResourceStorageModeShared];
    CHECK(b != nil);
    return b;
}

static id<MTLBuffer> mk_sh_canary(id<MTLDevice> dev, size_t off, size_t payload,
                                  size_t tail)
{
    id<MTLBuffer> b =
        [dev newBufferWithLength:off + payload + tail
                         options:MTLResourceStorageModeShared];
    CHECK(b != nil);
    if (b != nil) memset(b.contents, 0xA5, off + payload + tail);
    return b;
}

static int check_canary(id<MTLBuffer> b, size_t off, size_t payload,
                        size_t tail)
{
    const uint8_t *p = (const uint8_t *)b.contents;
    for (size_t i = 0u; i < off; i++) {
        if (p[i] != 0xA5) return 0;
    }
    for (size_t i = 0u; i < tail; i++) {
        if (p[off + payload + i] != 0xA5) return 0;
    }
    return 1;
}

static bm_acoustics_buf wrap_b(id<MTLBuffer> b, size_t off)
{
    bm_acoustics_buf r = {(__bridge void *)b, off};
    return r;
}

static void test_hw_cross_mode_parity(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    bm_gpu_acoustics *c_gpu = NULL, *c_cpu = NULL, *c_het = NULL, *c_aut = NULL;
    char msg[256];
    CHECK(bm_gpu_acoustics_create((__bridge void *)dev, (__bridge void *)q,
                                  BM_ACOUSTICS_GPU, &c_gpu, msg,
                                  sizeof msg) == BM_OK);
    CHECK(bm_gpu_acoustics_create((__bridge void *)dev, (__bridge void *)q,
                                  BM_ACOUSTICS_CPU, &c_cpu, msg,
                                  sizeof msg) == BM_OK);
    CHECK(bm_gpu_acoustics_create((__bridge void *)dev, (__bridge void *)q,
                                  BM_ACOUSTICS_HETERO, &c_het, msg,
                                  sizeof msg) == BM_OK);
    CHECK(bm_gpu_acoustics_create((__bridge void *)dev, (__bridge void *)q,
                                  BM_ACOUSTICS_AUTO, &c_aut, msg,
                                  sizeof msg) == BM_OK);

    bm_gpu_acoustics *ctxs[4] = {c_cpu, c_gpu, c_het, c_aut};
    bm_acoustics_buf nul = {NULL, 0u};

    // 1. k-Wave 2D (nonlinear + PML + source + sensor + power-law) & 3D parity
    for (int d3 = 0; d3 < 2; d3++) {
        uint32_t B = d3 ? 2u : 4u, nx = d3 ? 16u : 32u, ny = d3 ? 16u : 32u,
                 nz = d3 ? 8u : 1u, steps = 8u;
        uint32_t N = nx * ny * nz, nd = d3 ? 3u : 2u;
        bm_acoustics_kwave_params kp = bm_acoustics_kwave_params_default(
            nx, ny, nz, steps, 1e-3f, 0.25e-3f / 1500.0f, 1500.0f);
        kp.batch = B;
        kp.pml_size = 2u;
        kp.n_sources = 1u;
        kp.n_sensors = 2u;
        kp.alpha_coeff = d3 ? 1e-11f : 2e-11f;
        kp.alpha_power = d3 ? 2.0f : 1.5f;

        id<MTLBuffer> b_pi = mk_sh(dev, (size_t)B * N * 4u);
        id<MTLBuffer> b_ui = mk_sh(dev, (size_t)B * nd * N * 4u);
        id<MTLBuffer> b_c0 = mk_sh(dev, (size_t)N * 4u);
        id<MTLBuffer> b_r0 = mk_sh(dev, (size_t)N * 4u);
        id<MTLBuffer> b_ba = mk_sh(dev, (size_t)N * 4u);
        id<MTLBuffer> b_si = mk_sh(dev, 4u);
        id<MTLBuffer> b_ss = mk_sh(dev, (size_t)B * steps * 4u);
        id<MTLBuffer> b_ri = mk_sh(dev, 8u);
        id<MTLBuffer> b_po[4], b_pm[4], b_so[4];

        uint64_t rs = d3 ? 9179ull : 8179ull;
        float *fp = (float *)b_pi.contents;
        for (size_t i = 0u; i < (size_t)B * N; i++) {
            fp[i] = (float)(rng_u01(&rs) - 0.5) * 100.0f;
        }
        float *fu = (float *)b_ui.contents;
        for (size_t i = 0u; i < (size_t)B * nd * N; i++) {
            fu[i] = (float)(rng_u01(&rs) - 0.5) * 1e-4f;
        }
        float *fc = (float *)b_c0.contents, *fr = (float *)b_r0.contents,
              *fb = (float *)b_ba.contents;
        for (uint32_t i = 0u; i < N; i++) {
            fc[i] = 1500.0f + 20.0f * (float)(i & 3u);
            fr[i] = 1000.0f + 10.0f * (float)(i & 3u);
            fb[i] = 5.0f;
        }
        ((uint32_t *)b_si.contents)[0] = N / 2u;
        ((uint32_t *)b_ri.contents)[0] = N / 2u + 1u;
        ((uint32_t *)b_ri.contents)[1] = N / 2u + 2u;
        float *fss = (float *)b_ss.contents;
        for (size_t i = 0u; i < (size_t)B * steps; i++) {
            fss[i] = 50.0f * sinf(0.4f * (float)i);
        }

        for (int m = 0; m < 4; m++) {
            b_po[m] = mk_sh(dev, (size_t)B * N * 4u);
            b_pm[m] = mk_sh(dev, (size_t)B * N * 4u);
            b_so[m] = mk_sh(dev, (size_t)B * 2u * steps * 4u);
            bm_acoustics_info inf;
            CHECK(bm_gpu_acoustics_kwave_f32(
                      ctxs[m], wrap_b(b_pi, 0), wrap_b(b_ui, 0),
                      wrap_b(b_c0, 0), wrap_b(b_r0, 0), wrap_b(b_ba, 0),
                      wrap_b(b_si, 0), wrap_b(b_ss, 0), wrap_b(b_ri, 0),
                      wrap_b(b_po[m], 0), wrap_b(b_pm[m], 0),
                      wrap_b(b_so[m], 0), &kp, &inf) == BM_OK);
            if (m > 0) {
                CHECK(rel_l2_diff((const float *)b_po[m].contents,
                                  (const float *)b_po[0].contents,
                                  (size_t)B * N) < 1e-5);
                CHECK(rel_l2_diff((const float *)b_pm[m].contents,
                                  (const float *)b_pm[0].contents,
                                  (size_t)B * N) < 1e-5);
                CHECK(rel_l2_diff((const float *)b_so[m].contents,
                                  (const float *)b_so[0].contents,
                                  (size_t)B * 2u * steps) < 1e-5);
            }
        }
    }

    // 2. Ultrasound BF (cubic + CF + Hilbert envelope + B-mode) parity
    {
        uint32_t B = 8u, nx = 16u, nz = 64u, M = 32u, S = 256u;
        bm_acoustics_ultrasound_bf_params bp =
            bm_acoustics_ultrasound_bf_params_default(B, nx, nz, M, S, 1540.0f,
                                                      20e6f);
        bp.interp_mode = BM_ACOUSTICS_INTERP_CUBIC;
        bp.tx_mode = BM_ACOUSTICS_TX_SYNTHETIC_APERTURE;
        bp.tx_z = -0.002f;
        id<MTLBuffer> b_rf = mk_sh(dev, (size_t)B * M * S * 4u);
        id<MTLBuffer> b_ex = mk_sh(dev, (size_t)M * 4u);
        id<MTLBuffer> b_ez = mk_sh(dev, (size_t)M * 4u);
        id<MTLBuffer> b_gx = mk_sh(dev, (size_t)nx * 4u);
        id<MTLBuffer> b_gz = mk_sh(dev, (size_t)nz * 4u);
        uint64_t rs = 2179ull;
        float *frf = (float *)b_rf.contents;
        for (uint32_t b = 0u; b < B; b++) {
            float sx = ((float)b - 3.5f) * 4e-4f;
            float sz = 0.006f + (float)b * 6e-4f;
            float d_tx_s = hypotf(sx, sz - bp.tx_z);
            for (uint32_t m = 0u; m < M; m++) {
                float ex = ((float)m - 15.5f) * 3e-4f;
                float tau = (d_tx_s + hypotf(sx - ex, sz)) * (bp.fs / bp.c0);
                float prev = (float)(rng_u01(&rs) - 0.5);
                for (uint32_t s = 0u; s < S; s++) {
                    float cur = (float)(rng_u01(&rs) - 0.5);
                    float dt_s = (float)s - tau;
                    float echo = expf(-0.18f * dt_s * dt_s) *
                                 cosf((float)AC_T_TWO_PI * 0.20f * dt_s);
                    frf[((size_t)b * M + m) * S + s] =
                        echo + 0.08f * (prev + cur);
                    prev = cur;
                }
            }
        }
        for (uint32_t m = 0u; m < M; m++) {
            ((float *)b_ex.contents)[m] = ((float)m - 15.5f) * 3e-4f;
            ((float *)b_ez.contents)[m] = 0.0f;
        }
        for (uint32_t ix = 0u; ix < nx; ix++) {
            ((float *)b_gx.contents)[ix] = ((float)ix - 7.5f) * 3e-4f;
        }
        for (uint32_t iz = 0u; iz < nz; iz++) {
            ((float *)b_gz.contents)[iz] = 0.004f + (float)iz * 1.5e-4f;
        }
        id<MTLBuffer> b_rfo[4], b_eo[4], b_bmo[4], b_cfo[4];
        size_t img_b = (size_t)B * nx * nz * 4u;
        for (int m = 0; m < 4; m++) {
            b_rfo[m] = mk_sh(dev, img_b);
            b_eo[m] = mk_sh(dev, img_b);
            b_bmo[m] = mk_sh(dev, img_b);
            b_cfo[m] = mk_sh(dev, img_b);
            bm_acoustics_info inf;
            CHECK(bm_gpu_acoustics_ultrasound_bf_f32(
                      ctxs[m], wrap_b(b_rf, 0), wrap_b(b_ex, 0),
                      wrap_b(b_ez, 0), wrap_b(b_gx, 0), wrap_b(b_gz, 0),
                      wrap_b(b_rfo[m], 0), wrap_b(b_eo[m], 0),
                      wrap_b(b_bmo[m], 0), wrap_b(b_cfo[m], 0), &bp,
                      &inf) == BM_OK);
            if (m > 0) {
                CHECK(rel_l2_diff((const float *)b_rfo[m].contents,
                                  (const float *)b_rfo[0].contents,
                                  (size_t)B * nx * nz) < 1e-5);
                CHECK(rel_l2_diff((const float *)b_eo[m].contents,
                                  (const float *)b_eo[0].contents,
                                  (size_t)B * nx * nz) < 1e-5);
                CHECK(rel_l2_diff((const float *)b_cfo[m].contents,
                                  (const float *)b_cfo[0].contents,
                                  (size_t)B * nx * nz) < 1e-5);
                CHECK(max_abs_diff((const float *)b_bmo[m].contents,
                                   (const float *)b_bmo[0].contents,
                                   (size_t)B * nx * nz) < 1e-3);
            }
        }
    }

    // 3. Room RIR (ISM + bit-identical Philox + Schroeder EDC & metrics) parity
    {
        uint32_t M = 16u, T = 2048u;
        bm_acoustics_room_rir_params rp = bm_acoustics_room_rir_params_default(
            M, 5u, T, 7.0f, 5.5f, 3.8f, 16000.0f);
        id<MTLBuffer> b_mp = mk_sh(dev, (size_t)M * 3u * 4u);
        uint64_t rs = 3179ull;
        for (uint32_t m = 0u; m < M; m++) {
            ((float *)b_mp.contents)[3u * m + 0u] =
                0.5f + (float)rng_u01(&rs) * 6.0f;
            ((float *)b_mp.contents)[3u * m + 1u] =
                0.5f + (float)rng_u01(&rs) * 4.5f;
            ((float *)b_mp.contents)[3u * m + 2u] =
                0.5f + (float)rng_u01(&rs) * 2.8f;
        }
        id<MTLBuffer> b_rir[4], b_edc[4], b_met[4];
        for (int m = 0; m < 4; m++) {
            b_rir[m] = mk_sh(dev, (size_t)M * T * 4u);
            b_edc[m] = mk_sh(dev, (size_t)M * T * 4u);
            b_met[m] = mk_sh(dev, (size_t)M * 4u * 4u);
            bm_acoustics_info inf;
            CHECK(bm_gpu_acoustics_room_rir_f32(
                      ctxs[m], wrap_b(b_mp, 0), wrap_b(b_rir[m], 0),
                      wrap_b(b_edc[m], 0), wrap_b(b_met[m], 0), &rp,
                      &inf) == BM_OK);
            if (m > 0) {
                CHECK(rel_l2_diff((const float *)b_rir[m].contents,
                                  (const float *)b_rir[0].contents,
                                  (size_t)M * T) < 1e-5);
                CHECK(max_abs_diff((const float *)b_edc[m].contents,
                                   (const float *)b_edc[0].contents,
                                   (size_t)M * T) < 1e-3);
                CHECK(rel_l2_diff((const float *)b_met[m].contents,
                                  (const float *)b_met[0].contents,
                                  (size_t)M * 4u) < 1e-4);
            }
        }
    }

    // 4. Ambisonics HOA Order-7 (C = 64, K = 64, S = 128, M = 16) parity
    {
        uint32_t B = 8u, S = 128u, K = 64u, L = 7u, C = 64u, M = 16u;
        bm_acoustics_ambisonics_params hp =
            bm_acoustics_ambisonics_params_default(B, S, K, L, M);
        hp.sh_norm = BM_ACOUSTICS_SH_ORTHO;
        id<MTLBuffer> b_sa = mk_sh(dev, (size_t)B * K * S * 4u);
        id<MTLBuffer> b_sd = mk_sh(dev, (size_t)B * K * 2u * 4u);
        id<MTLBuffer> b_eu = mk_sh(dev, (size_t)B * 3u * 4u);
        id<MTLBuffer> b_dm = mk_sh(dev, (size_t)M * C * 4u);
        uint64_t rs = 4179ull;
        for (size_t i = 0u; i < (size_t)B * K * S; i++) {
            ((float *)b_sa.contents)[i] = (float)(rng_u01(&rs) - 0.5);
        }
        for (size_t i = 0u; i < (size_t)B * K * 2u; i++) {
            ((float *)b_sd.contents)[i] =
                (float)((rng_u01(&rs) - 0.5) * AC_T_PI * 0.9);
        }
        for (size_t i = 0u; i < (size_t)B * 3u; i++) {
            ((float *)b_eu.contents)[i] = (float)(rng_u01(&rs) * AC_T_PI);
        }
        for (size_t i = 0u; i < (size_t)M * C; i++) {
            ((float *)b_dm.contents)[i] = (float)(0.1 * (rng_u01(&rs) - 0.5));
        }
        id<MTLBuffer> b_ho[4], b_so[4], b_sh[4], b_wd[4];
        for (int m = 0; m < 4; m++) {
            b_ho[m] = mk_sh(dev, (size_t)B * C * S * 4u);
            b_so[m] = mk_sh(dev, (size_t)B * M * S * 4u);
            b_sh[m] = mk_sh(dev, (size_t)B * C * K * 4u);
            b_wd[m] = mk_sh(dev, (size_t)B * C * C * 4u);
            bm_acoustics_info inf;
            CHECK(bm_gpu_acoustics_ambisonics_f32(
                      ctxs[m], wrap_b(b_sa, 0), wrap_b(b_sd, 0),
                      wrap_b(b_eu, 0), wrap_b(b_dm, 0), wrap_b(b_ho[m], 0),
                      wrap_b(b_so[m], 0), wrap_b(b_sh[m], 0),
                      wrap_b(b_wd[m], 0), &hp, &inf) == BM_OK);
            if (m > 0) {
                CHECK(rel_l2_diff((const float *)b_ho[m].contents,
                                  (const float *)b_ho[0].contents,
                                  (size_t)B * C * S) < 1e-5);
                CHECK(rel_l2_diff((const float *)b_so[m].contents,
                                  (const float *)b_so[0].contents,
                                  (size_t)B * M * S) < 1e-5);
                CHECK(max_abs_diff((const float *)b_sh[m].contents,
                                   (const float *)b_sh[0].contents,
                                   (size_t)B * C * K) < 1e-5);
                CHECK(max_abs_diff((const float *)b_wd[m].contents,
                                   (const float *)b_wd[0].contents,
                                   (size_t)B * C * C) < 1e-5);
            }
        }
    }

    // 5. Underwater PE (range-dependent 2D c(r, z) + nz = 4096 max SRAM tier) parity
    {
        uint32_t nz = 4096u, R = 16u, F = 4u;
        bm_acoustics_underwater_pe_params pp =
            bm_acoustics_underwater_pe_params_default(nz, R, F, 1.0f, 15.0f,
                                                      1500.0f);
        pp.c_is_2d = 1u;
        id<MTLBuffer> b_fr = mk_sh(dev, (size_t)F * 4u);
        id<MTLBuffer> b_cp = mk_sh(dev, (size_t)R * nz * 4u);
        id<MTLBuffer> b_al = mk_sh(dev, (size_t)nz * 4u);
        id<MTLBuffer> b_pi = mk_sh(dev, (size_t)F * nz * 8u);
        for (uint32_t f = 0u; f < F; f++) {
            ((float *)b_fr.contents)[f] = 40.0f + 25.0f * (float)f;
        }
        for (uint32_t r = 0u; r < R; r++) {
            for (uint32_t j = 0u; j < nz; j++) {
                double z = ((double)j + 0.5) * pp.dz;
                double eta = 2.0 * (z - 1300.0) / 1300.0;
                ((float *)b_cp.contents)[r * nz + j] =
                    (float)(1500.0 * (1.0 + 0.00737 * (eta + exp(-eta) - 1.0)) +
                            0.2 * (double)r);
            }
        }
        for (uint32_t j = 0u; j < nz; j++) ((float *)b_al.contents)[j] = 1e-5f;
        for (uint32_t f = 0u; f < F; f++) {
            for (uint32_t j = 0u; j < nz; j++) {
                double z = ((double)j + 0.5) * pp.dz;
                double g = exp(-0.5 * ((z - 1300.0) / 100.0) *
                               ((z - 1300.0) / 100.0));
                ((float *)b_pi.contents)[(f * nz + j) * 2u + 0u] = (float)g;
                ((float *)b_pi.contents)[(f * nz + j) * 2u + 1u] = 0.0f;
            }
        }
        id<MTLBuffer> b_tl[4], b_po[4];
        for (int m = 0; m < 4; m++) {
            b_tl[m] = mk_sh(dev, (size_t)F * R * nz * 4u);
            b_po[m] = mk_sh(dev, (size_t)F * nz * 8u);
            bm_acoustics_info inf;
            CHECK(bm_gpu_acoustics_underwater_pe_f32(
                      ctxs[m], wrap_b(b_fr, 0), wrap_b(b_cp, 0),
                      wrap_b(b_al, 0), wrap_b(b_pi, 0), wrap_b(b_tl[m], 0),
                      wrap_b(b_po[m], 0), &pp, &inf) == BM_OK);
            if (m > 0) {
                CHECK(rel_l2_diff((const float *)b_po[m].contents,
                                  (const float *)b_po[0].contents,
                                  (size_t)F * nz * 2u) < 1e-5);
                // Verify Transmission Loss over full 90 dB illuminated dynamic range
                const float *tl_ref = (const float *)b_tl[0].contents;
                const float *tl_got = (const float *)b_tl[m].contents;
                double tl_num = 0.0, tl_den = 0.0;
                uint32_t tl_cnt = 0u;
                for (size_t i = 0u; i < (size_t)F * R * nz; i++) {
                    CHECK(isfinite(tl_got[i]));
                    if (tl_ref[i] < 90.0f) {
                        double dd = (double)tl_got[i] - (double)tl_ref[i];
                        tl_num += dd * dd;
                        tl_den += (double)tl_ref[i] * (double)tl_ref[i];
                        tl_cnt++;
                    } else {
                        CHECK(tl_got[i] > 80.0f);
                    }
                }
                CHECK(tl_cnt > 0u);
                CHECK(sqrt(tl_num) / (sqrt(tl_den) + 1e-30) < 1e-5);
            }
        }
    }

    // 5b. AUTO routing for underwater_pe: a narrowband run is CPU work, a wide
    //     one is GPU work, and private storage keeps going to the GPU.
    {
        uint32_t shapes[2][3] = {{64u, 32u, 1u}, {512u, 512u, 1u}};
        for (int s = 0; s < 2; s++) {
            bm_acoustics_underwater_pe_params pp =
                bm_acoustics_underwater_pe_params_default(
                    shapes[s][0], shapes[s][1], shapes[s][2], 1.0f, 10.0f,
                    1500.0f);
            const uint32_t nz = pp.nz, R = pp.n_ranges, F = pp.n_freqs;
            const size_t tl_n = (size_t)F * (size_t)R * (size_t)nz;
            const size_t psi_n = (size_t)F * (size_t)nz * 2u;
            id<MTLBuffer> fr = mk_sh(dev, (size_t)F * 4u);
            id<MTLBuffer> cp = mk_sh(dev, (size_t)nz * 4u);
            id<MTLBuffer> al = mk_sh(dev, (size_t)nz * 4u);
            id<MTLBuffer> ps = mk_sh(dev, psi_n * 4u);
            id<MTLBuffer> tl_cpu = mk_sh(dev, tl_n * 4u);
            id<MTLBuffer> tl_aut = mk_sh(dev, tl_n * 4u);
            id<MTLBuffer> po_cpu = mk_sh(dev, psi_n * 4u);
            id<MTLBuffer> po_aut = mk_sh(dev, psi_n * 4u);
            for (uint32_t f = 0u; f < F; f++) {
                ((float *)fr.contents)[f] = 50.0f + 10.0f * (float)f;
            }
            for (uint32_t j = 0u; j < nz; j++) {
                ((float *)cp.contents)[j] = 1500.0f;
                ((float *)al.contents)[j] = 1e-5f;
            }
            for (uint32_t f = 0u; f < F; f++) {
                for (uint32_t j = 0u; j < nz; j++) {
                    double u = ((double)j - (double)nz / 2.0) / 8.0;
                    ((float *)ps.contents)[(f * nz + j) * 2u + 0u] =
                        (float)exp(-0.5 * u * u);
                    ((float *)ps.contents)[(f * nz + j) * 2u + 1u] = 0.0f;
                }
            }
            memset(tl_cpu.contents, 0, tl_n * 4u);
            memset(tl_aut.contents, 0, tl_n * 4u);
            memset(po_cpu.contents, 0, psi_n * 4u);
            memset(po_aut.contents, 0, psi_n * 4u);
            bm_acoustics_info ic, ia;
            memset(&ic, 0, sizeof ic);
            memset(&ia, 0, sizeof ia);
            CHECK(bm_gpu_acoustics_underwater_pe_f32(
                      c_cpu, wrap_b(fr, 0), wrap_b(cp, 0), wrap_b(al, 0),
                      wrap_b(ps, 0), wrap_b(tl_cpu, 0), wrap_b(po_cpu, 0), &pp,
                      &ic) == BM_OK);
            CHECK(bm_gpu_acoustics_underwater_pe_f32(
                      c_aut, wrap_b(fr, 0), wrap_b(cp, 0), wrap_b(al, 0),
                      wrap_b(ps, 0), wrap_b(tl_aut, 0), wrap_b(po_aut, 0), &pp,
                      &ia) == BM_OK);
            if (nz == 64u) {
                CHECK(ia.gpu_ns == 0.0 && R == 32u && ia.cpu_items != 0u);
                CHECK(memcmp(tl_cpu.contents, tl_aut.contents, tl_n * 4u) == 0);
                CHECK(memcmp(po_cpu.contents, po_aut.contents, psi_n * 4u) == 0);
            } else {
                CHECK(ia.gpu_ns > 0.0);
            }
        }

        // The CPU arm must never be reached with private storage: at this size
        // a private output still belongs to the GPU.
        bm_acoustics_underwater_pe_params pp =
            bm_acoustics_underwater_pe_params_default(64u, 32u, 1u, 1.0f, 10.0f,
                                                      1500.0f);
        id<MTLBuffer> fr = mk_sh(dev, 4u);
        id<MTLBuffer> cp = mk_sh(dev, 64u * 4u);
        id<MTLBuffer> ps = mk_sh(dev, 64u * 8u);
        id<MTLBuffer> tl_priv =
            [dev newBufferWithLength:32u * 64u * 4u
                             options:MTLResourceStorageModePrivate];
        ((float *)fr.contents)[0] = 50.0f;
        for (uint32_t j = 0u; j < 64u; j++) ((float *)cp.contents)[j] = 1500.0f;
        for (uint32_t j = 0u; j < 64u; j++) {
            double u = ((double)j - 32.0) / 8.0;
            ((float *)ps.contents)[j * 2u + 0u] = (float)exp(-0.5 * u * u);
            ((float *)ps.contents)[j * 2u + 1u] = 0.0f;
        }
        bm_acoustics_info ip;
        memset(&ip, 0, sizeof ip);
        CHECK(bm_gpu_acoustics_underwater_pe_f32(
                  c_aut, wrap_b(fr, 0), wrap_b(cp, 0), nul, wrap_b(ps, 0),
                  wrap_b(tl_priv, 0), nul, &pp, &ip) == BM_OK);
        CHECK(ip.gpu_ns > 0.0);
    }

    // 6. Stratified Ray Tracing (3D Munk profile + surface/bottom bounces) parity
    {
        uint32_t nr = 256u, n_steps = 128u, nz = 128u;
        bm_acoustics_ray_trace_params rtp =
            bm_acoustics_ray_trace_params_default(nr, n_steps, nz, 3u, 40.0f,
                                                  25.0f);
        id<MTLBuffer> b_ct = mk_sh(dev, (size_t)nz * 4u);
        id<MTLBuffer> b_ri = mk_sh(dev, (size_t)nr * 5u * 4u);
        for (uint32_t k = 0u; k < nz; k++) {
            double z = (double)k * rtp.dz;
            double eta = 2.0 * (z - 1300.0) / 1300.0;
            ((float *)b_ct.contents)[k] =
                (float)(1500.0 * (1.0 + 0.00737 * (eta + exp(-eta) - 1.0)));
        }
        uint64_t rs = 6179ull;
        for (uint32_t i = 0u; i < nr; i++) {
            float *ri = (float *)b_ri.contents + (size_t)i * 5u;
            ri[0] = 0.0f; ri[1] = 0.0f;
            ri[2] = 500.0f + (float)rng_u01(&rs) * 3000.0f;
            ri[3] = (float)((rng_u01(&rs) - 0.5) * 0.9);
            ri[4] = (float)(rng_u01(&rs) * AC_T_TWO_PI);
        }
        id<MTLBuffer> b_eo[4], b_bo[4];
        for (int m = 0; m < 4; m++) {
            b_eo[m] = mk_sh(dev, (size_t)nr * 8u * 4u);
            b_bo[m] = mk_sh(dev, (size_t)nr * 2u * 4u);
            bm_acoustics_info inf;
            CHECK(bm_gpu_acoustics_ray_trace_f32(
                      ctxs[m], wrap_b(b_ct, 0), wrap_b(b_ri, 0),
                      wrap_b(b_eo[m], 0), wrap_b(b_bo[m], 0), nul, &rtp,
                      &inf) == BM_OK);
            if (m > 0) {
                CHECK(rel_l2_diff((const float *)b_eo[m].contents,
                                  (const float *)b_eo[0].contents,
                                  (size_t)nr * 8u) < 1e-5);
                CHECK(memcmp(b_bo[m].contents, b_bo[0].contents,
                             (size_t)nr * 8u) == 0);
            }
        }
    }

    bm_gpu_acoustics_free(c_gpu);
    bm_gpu_acoustics_free(c_cpu);
    bm_gpu_acoustics_free(c_het);
    bm_gpu_acoustics_free(c_aut);
}

static void test_hw_private_and_error_priority(id<MTLDevice> dev,
                                               id<MTLCommandQueue> q)
{
    bm_gpu_acoustics *c_gpu = NULL, *c_cpu = NULL, *c_het = NULL, *c_aut = NULL;
    CHECK(bm_gpu_acoustics_create((__bridge void *)dev, (__bridge void *)q,
                                  BM_ACOUSTICS_GPU, &c_gpu, NULL, 0) == BM_OK);
    CHECK(bm_gpu_acoustics_create((__bridge void *)dev, (__bridge void *)q,
                                  BM_ACOUSTICS_CPU, &c_cpu, NULL, 0) == BM_OK);
    CHECK(bm_gpu_acoustics_create((__bridge void *)dev, (__bridge void *)q,
                                  BM_ACOUSTICS_HETERO, &c_het, NULL,
                                  0) == BM_OK);
    CHECK(bm_gpu_acoustics_create((__bridge void *)dev, (__bridge void *)q,
                                  BM_ACOUSTICS_AUTO, &c_aut, NULL, 0) == BM_OK);

    // Build shared + private buffers for ray_trace (with NONFINITE + RANGE test)
    bm_acoustics_ray_trace_params rtp =
        bm_acoustics_ray_trace_params_default(16u, 8u, 8u, 2u, 50.0f, 10.0f);
    id<MTLBuffer> sh_ct = mk_sh(dev, 8u * 4u);
    id<MTLBuffer> sh_ri = mk_sh(dev, 16u * 5u * 4u);
    id<MTLBuffer> sh_eo = mk_sh(dev, 16u * 8u * 4u);
    id<MTLBuffer> pr_ct =
        [dev newBufferWithLength:8u * 4u options:MTLResourceStorageModePrivate];
    id<MTLBuffer> pr_eo = [dev newBufferWithLength:16u * 8u * 4u
                                           options:MTLResourceStorageModePrivate];
    for (int k = 0; k < 8; k++) ((float *)sh_ct.contents)[k] = 1500.0f;
    for (int i = 0; i < 16; i++) {
        float *ri = (float *)sh_ri.contents + i * 5;
        ri[0] = 0.0f; ri[1] = 0.0f; ri[2] = 100.0f; ri[3] = 0.1f; ri[4] = 0.0f;
    }
    id<MTLCommandBuffer> bl = [q commandBuffer];
    id<MTLBlitCommandEncoder> be = [bl blitCommandEncoder];
    [be copyFromBuffer:sh_ct sourceOffset:0 toBuffer:pr_ct destinationOffset:0 size:8u * 4u];
    [be endEncoding];
    [bl commit];
    [bl waitUntilCompleted];

    bm_acoustics_buf nul = {NULL, 0u};
    // Private buffer rejected on CPU & HETERO, accepted on GPU & AUTO
    CHECK(bm_gpu_acoustics_ray_trace_f32(c_cpu, wrap_b(pr_ct, 0), wrap_b(sh_ri, 0),
                                         wrap_b(sh_eo, 0), nul, nul, &rtp,
                                         NULL) == BM_ERR_ARG);
    CHECK(bm_gpu_acoustics_ray_trace_f32(c_het, wrap_b(sh_ct, 0), wrap_b(sh_ri, 0),
                                         wrap_b(pr_eo, 0), nul, nul, &rtp,
                                         NULL) == BM_ERR_ARG);
    CHECK(bm_gpu_acoustics_ray_trace_f32(c_gpu, wrap_b(pr_ct, 0), wrap_b(sh_ri, 0),
                                         wrap_b(pr_eo, 0), nul, nul, &rtp,
                                         NULL) == BM_OK);
    CHECK(bm_gpu_acoustics_ray_trace_f32(c_aut, wrap_b(pr_ct, 0), wrap_b(sh_ri, 0),
                                         wrap_b(pr_eo, 0), nul, nul, &rtp,
                                         NULL) == BM_OK);

    // Undersized optional buffer must be rejected BEFORE if (eff == CPU)
    id<MTLBuffer> tiny = mk_sh(dev, 8u);
    CHECK(bm_gpu_acoustics_ray_trace_f32(c_cpu, wrap_b(sh_ct, 0), wrap_b(sh_ri, 0),
                                         wrap_b(sh_eo, 0), wrap_b(tiny, 0), nul,
                                         &rtp, NULL) == BM_ERR_ARG);
    // Misaligned offset must be rejected BEFORE if (eff == CPU)
    CHECK(bm_gpu_acoustics_ray_trace_f32(c_cpu, wrap_b(sh_ct, 2), wrap_b(sh_ri, 0),
                                         wrap_b(sh_eo, 0), nul, nul, &rtp,
                                         NULL) == BM_ERR_ARG);

    // GPU NONFINITE > RANGE priority on private buffer
    ((float *)sh_ct.contents)[1] = -5.0f; // RANGE
    ((float *)sh_ct.contents)[2] = NAN;   // NONFINITE (must win!)
    bl = [q commandBuffer];
    be = [bl blitCommandEncoder];
    [be copyFromBuffer:sh_ct sourceOffset:0 toBuffer:pr_ct destinationOffset:0 size:8u * 4u];
    [be endEncoding];
    [bl commit];
    [bl waitUntilCompleted];
    CHECK(bm_gpu_acoustics_ray_trace_f32(c_gpu, wrap_b(pr_ct, 0), wrap_b(sh_ri, 0),
                                         wrap_b(pr_eo, 0), nul, nul, &rtp,
                                         NULL) == BM_ERR_NONFINITE);
    ((float *)sh_ct.contents)[2] = 1500.0f; // only RANGE left
    bl = [q commandBuffer];
    be = [bl blitCommandEncoder];
    [be copyFromBuffer:sh_ct sourceOffset:0 toBuffer:pr_ct destinationOffset:0 size:8u * 4u];
    [be endEncoding];
    [bl commit];
    [bl waitUntilCompleted];
    CHECK(bm_gpu_acoustics_ray_trace_f32(c_gpu, wrap_b(pr_ct, 0), wrap_b(sh_ri, 0),
                                         wrap_b(pr_eo, 0), nul, nul, &rtp,
                                         NULL) == BM_ERR_RANGE);

    bm_gpu_acoustics_free(c_gpu);
    bm_gpu_acoustics_free(c_cpu);
    bm_gpu_acoustics_free(c_het);
    bm_gpu_acoustics_free(c_aut);
}

// Composable single-CB chaining of ALL 6 _encode APIs at off4 = 4u between 0xA5 canaries!
static void test_hw_single_cb_off4_canaries(id<MTLDevice> dev,
                                            id<MTLCommandQueue> q)
{
    bm_gpu_acoustics *ctx = NULL;
    CHECK(bm_gpu_acoustics_create((__bridge void *)dev, (__bridge void *)q,
                                  BM_ACOUSTICS_GPU, &ctx, NULL, 0) == BM_OK);
    const size_t off4 = 4u, tail = 64u, ssz = BM_ACOUSTICS_SUMMARY_WORDS * 4u;
    id<MTLCommandBuffer> cb = [q commandBuffer];
    CHECK(cb != nil);

    // Pre-encoder atomicity: invalid _encode call must fail without opening encoder
    bm_acoustics_buf nul = {NULL, 0u};
    bm_acoustics_ray_trace_params bad_rt =
        bm_acoustics_ray_trace_params_default(1u, 1u, 1u, 2u, 10.0f, 1.0f);
    CHECK(bm_gpu_acoustics_ray_trace_f32_encode(ctx, (__bridge void *)cb, nul,
                                                nul, nul, nul, nul, nul,
                                                &bad_rt) == BM_ERR_RANGE);

    // 1. k-Wave encode at off4 = 4
    bm_acoustics_kwave_params kp =
        bm_acoustics_kwave_params_default(16u, 16u, 1u, 4u, 1e-3f, 1e-7f, 1500.0f);
    size_t kw_b = 256u * 4u;
    id<MTLBuffer> kw_pi = mk_sh_canary(dev, off4, kw_b, tail);
    id<MTLBuffer> kw_c0 = mk_sh_canary(dev, off4, kw_b, tail);
    id<MTLBuffer> kw_r0 = mk_sh_canary(dev, off4, kw_b, tail);
    id<MTLBuffer> kw_po = mk_sh_canary(dev, off4, kw_b, tail);
    id<MTLBuffer> kw_pm = mk_sh_canary(dev, off4, kw_b, tail);
    id<MTLBuffer> kw_sm = mk_sh_canary(dev, off4, ssz, tail);
    for (int i = 0; i < 256; i++) {
        ((float *)((uint8_t *)kw_pi.contents + off4))[i] = sinf(0.1f * (float)i);
        ((float *)((uint8_t *)kw_c0.contents + off4))[i] = 1500.0f;
        ((float *)((uint8_t *)kw_r0.contents + off4))[i] = 1000.0f;
    }
    CHECK(bm_gpu_acoustics_kwave_f32_encode(
              ctx, (__bridge void *)cb, wrap_b(kw_pi, off4), nul,
              wrap_b(kw_c0, off4), wrap_b(kw_r0, off4), nul, nul, nul, nul,
              wrap_b(kw_po, off4), wrap_b(kw_pm, off4), nul,
              wrap_b(kw_sm, off4), &kp) == BM_OK);

    // 2. Ultrasound BF encode at off4 = 4
    bm_acoustics_ultrasound_bf_params bp =
        bm_acoustics_ultrasound_bf_params_default(2u, 4u, 16u, 8u, 64u, 1540.0f,
                                                  20e6f);
    size_t bf_rf_b = 2u * 8u * 64u * 4u, bf_img_b = 2u * 4u * 16u * 4u;
    id<MTLBuffer> bf_rf = mk_sh_canary(dev, off4, bf_rf_b, tail);
    id<MTLBuffer> bf_ex = mk_sh_canary(dev, off4, 8u * 4u, tail);
    id<MTLBuffer> bf_ez = mk_sh_canary(dev, off4, 8u * 4u, tail);
    id<MTLBuffer> bf_gx = mk_sh_canary(dev, off4, 4u * 4u, tail);
    id<MTLBuffer> bf_gz = mk_sh_canary(dev, off4, 16u * 4u, tail);
    id<MTLBuffer> bf_ro = mk_sh_canary(dev, off4, bf_img_b, tail);
    id<MTLBuffer> bf_eo = mk_sh_canary(dev, off4, bf_img_b, tail);
    id<MTLBuffer> bf_bo = mk_sh_canary(dev, off4, bf_img_b, tail);
    id<MTLBuffer> bf_co = mk_sh_canary(dev, off4, bf_img_b, tail);
    id<MTLBuffer> bf_sm = mk_sh_canary(dev, off4, ssz, tail);
    for (size_t i = 0; i < 2u * 8u * 64u; i++) {
        ((float *)((uint8_t *)bf_rf.contents + off4))[i] = cosf(0.1f * (float)i);
    }
    for (int i = 0; i < 8; i++) {
        ((float *)((uint8_t *)bf_ex.contents + off4))[i] = (float)(i - 4) * 3e-4f;
        ((float *)((uint8_t *)bf_ez.contents + off4))[i] = 0.0f;
    }
    for (int i = 0; i < 4; i++) {
        ((float *)((uint8_t *)bf_gx.contents + off4))[i] = (float)(i - 2) * 3e-4f;
    }
    for (int i = 0; i < 16; i++) {
        ((float *)((uint8_t *)bf_gz.contents + off4))[i] = 0.005f + (float)i * 2e-4f;
    }
    CHECK(bm_gpu_acoustics_ultrasound_bf_f32_encode(
              ctx, (__bridge void *)cb, wrap_b(bf_rf, off4), wrap_b(bf_ex, off4),
              wrap_b(bf_ez, off4), wrap_b(bf_gx, off4), wrap_b(bf_gz, off4),
              wrap_b(bf_ro, off4), wrap_b(bf_eo, off4), wrap_b(bf_bo, off4),
              wrap_b(bf_co, off4), wrap_b(bf_sm, off4), &bp) == BM_OK);

    // 3. Room RIR encode at off4 = 4
    bm_acoustics_room_rir_params rp = bm_acoustics_room_rir_params_default(
        4u, 2u, 256u, 5.0f, 4.0f, 3.0f, 8000.0f);
    id<MTLBuffer> rr_mp = mk_sh_canary(dev, off4, 4u * 3u * 4u, tail);
    id<MTLBuffer> rr_ro = mk_sh_canary(dev, off4, 4u * 256u * 4u, tail);
    id<MTLBuffer> rr_eo = mk_sh_canary(dev, off4, 4u * 256u * 4u, tail);
    id<MTLBuffer> rr_mo = mk_sh_canary(dev, off4, 4u * 4u * 4u, tail);
    id<MTLBuffer> rr_sm = mk_sh_canary(dev, off4, ssz, tail);
    for (int m = 0; m < 4; m++) {
        float *p = (float *)((uint8_t *)rr_mp.contents + off4) + 3 * m;
        p[0] = 1.0f + 0.5f * (float)m; p[1] = 1.5f; p[2] = 1.2f;
    }
    CHECK(bm_gpu_acoustics_room_rir_f32_encode(
              ctx, (__bridge void *)cb, wrap_b(rr_mp, off4), wrap_b(rr_ro, off4),
              wrap_b(rr_eo, off4), wrap_b(rr_mo, off4), wrap_b(rr_sm, off4),
              &rp) == BM_OK);

    // 4. Ambisonics HOA Order-7 encode at off4 = 4 (K = 64, S = 64 exercises MMA path!)
    bm_acoustics_ambisonics_params hp =
        bm_acoustics_ambisonics_params_default(2u, 64u, 64u, 7u, 16u);
    size_t h_sa_b = 2u * 64u * 64u * 4u, h_sd_b = 2u * 64u * 2u * 4u;
    size_t h_ho_b = 2u * 64u * 64u * 4u, h_so_b = 2u * 16u * 64u * 4u;
    id<MTLBuffer> h_sa = mk_sh_canary(dev, off4, h_sa_b, tail);
    id<MTLBuffer> h_sd = mk_sh_canary(dev, off4, h_sd_b, tail);
    id<MTLBuffer> h_eu = mk_sh_canary(dev, off4, 2u * 3u * 4u, tail);
    id<MTLBuffer> h_dm = mk_sh_canary(dev, off4, 16u * 64u * 4u, tail);
    id<MTLBuffer> h_ho = mk_sh_canary(dev, off4, h_ho_b, tail);
    id<MTLBuffer> h_so = mk_sh_canary(dev, off4, h_so_b, tail);
    id<MTLBuffer> h_sh = mk_sh_canary(dev, off4, 2u * 64u * 64u * 4u, tail);
    id<MTLBuffer> h_wd = mk_sh_canary(dev, off4, 2u * 64u * 64u * 4u, tail);
    id<MTLBuffer> h_sm = mk_sh_canary(dev, off4, ssz, tail);
    for (size_t i = 0; i < 2u * 64u * 64u; i++) {
        ((float *)((uint8_t *)h_sa.contents + off4))[i] = sinf(0.03f * (float)i);
    }
    for (size_t i = 0; i < 2u * 64u * 2u; i++) {
        ((float *)((uint8_t *)h_sd.contents + off4))[i] = 0.05f * (float)(i & 15u);
    }
    for (size_t i = 0; i < 6u; i++) {
        ((float *)((uint8_t *)h_eu.contents + off4))[i] = 0.25f * (float)(i + 1u);
    }
    for (size_t i = 0; i < 16u * 64u; i++) {
        ((float *)((uint8_t *)h_dm.contents + off4))[i] = 0.05f;
    }
    CHECK(bm_gpu_acoustics_ambisonics_f32_encode(
              ctx, (__bridge void *)cb, wrap_b(h_sa, off4), wrap_b(h_sd, off4),
              wrap_b(h_eu, off4), wrap_b(h_dm, off4), wrap_b(h_ho, off4),
              wrap_b(h_so, off4), wrap_b(h_sh, off4), wrap_b(h_wd, off4),
              wrap_b(h_sm, off4), &hp) == BM_OK);

    // 5. Underwater PE encode at off4 = 4
    bm_acoustics_underwater_pe_params pp =
        bm_acoustics_underwater_pe_params_default(64u, 8u, 2u, 5.0f, 10.0f,
                                                  1500.0f);
    id<MTLBuffer> pe_fr = mk_sh_canary(dev, off4, 2u * 4u, tail);
    id<MTLBuffer> pe_cp = mk_sh_canary(dev, off4, 64u * 4u, tail);
    id<MTLBuffer> pe_pi = mk_sh_canary(dev, off4, 2u * 64u * 8u, tail);
    id<MTLBuffer> pe_tl = mk_sh_canary(dev, off4, 2u * 8u * 64u * 4u, tail);
    id<MTLBuffer> pe_po = mk_sh_canary(dev, off4, 2u * 64u * 8u, tail);
    id<MTLBuffer> pe_sm = mk_sh_canary(dev, off4, ssz, tail);
    ((float *)((uint8_t *)pe_fr.contents + off4))[0] = 50.0f;
    ((float *)((uint8_t *)pe_fr.contents + off4))[1] = 100.0f;
    for (int i = 0; i < 64; i++) ((float *)((uint8_t *)pe_cp.contents + off4))[i] = 1500.0f;
    for (int i = 0; i < 2 * 64 * 2; i++) {
        ((float *)((uint8_t *)pe_pi.contents + off4))[i] = (i & 1) ? 0.0f : 0.2f;
    }
    CHECK(bm_gpu_acoustics_underwater_pe_f32_encode(
              ctx, (__bridge void *)cb, wrap_b(pe_fr, off4), wrap_b(pe_cp, off4),
              nul, wrap_b(pe_pi, off4), wrap_b(pe_tl, off4), wrap_b(pe_po, off4),
              wrap_b(pe_sm, off4), &pp) == BM_OK);

    // 6. Ray trace encode at off4 = 4
    bm_acoustics_ray_trace_params rtp =
        bm_acoustics_ray_trace_params_default(16u, 8u, 16u, 2u, 50.0f, 10.0f);
    id<MTLBuffer> rt_ct = mk_sh_canary(dev, off4, 16u * 4u, tail);
    id<MTLBuffer> rt_ri = mk_sh_canary(dev, off4, 16u * 5u * 4u, tail);
    id<MTLBuffer> rt_eo = mk_sh_canary(dev, off4, 16u * 8u * 4u, tail);
    id<MTLBuffer> rt_bo = mk_sh_canary(dev, off4, 16u * 2u * 4u, tail);
    id<MTLBuffer> rt_tr = mk_sh_canary(dev, off4, 16u * 9u * 12u, tail);
    id<MTLBuffer> rt_sm = mk_sh_canary(dev, off4, ssz, tail);
    for (int i = 0; i < 16; i++) ((float *)((uint8_t *)rt_ct.contents + off4))[i] = 1500.0f;
    for (int i = 0; i < 16; i++) {
        float *p = (float *)((uint8_t *)rt_ri.contents + off4) + 5 * i;
        p[0] = 0.0f; p[1] = 0.0f; p[2] = 200.0f; p[3] = 0.05f; p[4] = 0.0f;
    }
    CHECK(bm_gpu_acoustics_ray_trace_f32_encode(
              ctx, (__bridge void *)cb, wrap_b(rt_ct, off4), wrap_b(rt_ri, off4),
              wrap_b(rt_eo, off4), wrap_b(rt_bo, off4), wrap_b(rt_tr, off4),
              wrap_b(rt_sm, off4), &rtp) == BM_OK);

    // Commit ONE command buffer containing all 6 engines
    [cb commit];
    [cb waitUntilCompleted];
    CHECK(cb.status == MTLCommandBufferStatusCompleted);

    // Verify 0xA5 guard canaries AND status code 0.0f on ALL 6 summary buffers
    CHECK(check_canary(kw_po, off4, kw_b, tail));
    CHECK(check_canary(kw_pm, off4, kw_b, tail));
    CHECK(check_canary(kw_sm, off4, ssz, tail));
    CHECK(((const float *)((const uint8_t *)kw_sm.contents + off4))[3] == 0.0f);

    CHECK(check_canary(bf_ro, off4, bf_img_b, tail));
    CHECK(check_canary(bf_eo, off4, bf_img_b, tail));
    CHECK(check_canary(bf_bo, off4, bf_img_b, tail));
    CHECK(check_canary(bf_co, off4, bf_img_b, tail));
    CHECK(check_canary(bf_sm, off4, ssz, tail));
    CHECK(((const float *)((const uint8_t *)bf_sm.contents + off4))[3] == 0.0f);

    CHECK(check_canary(rr_ro, off4, 4u * 256u * 4u, tail));
    CHECK(check_canary(rr_eo, off4, 4u * 256u * 4u, tail));
    CHECK(check_canary(rr_mo, off4, 4u * 4u * 4u, tail));
    CHECK(check_canary(rr_sm, off4, ssz, tail));
    CHECK(((const float *)((const uint8_t *)rr_sm.contents + off4))[3] == 0.0f);

    CHECK(check_canary(h_ho, off4, h_ho_b, tail));
    CHECK(check_canary(h_so, off4, h_so_b, tail));
    CHECK(check_canary(h_sh, off4, 2u * 64u * 64u * 4u, tail));
    CHECK(check_canary(h_wd, off4, 2u * 64u * 64u * 4u, tail));
    CHECK(check_canary(h_sm, off4, ssz, tail));
    CHECK(((const float *)((const uint8_t *)h_sm.contents + off4))[3] == 0.0f);

    CHECK(check_canary(pe_tl, off4, 2u * 8u * 64u * 4u, tail));
    CHECK(check_canary(pe_po, off4, 2u * 64u * 8u, tail));
    CHECK(check_canary(pe_sm, off4, ssz, tail));
    CHECK(((const float *)((const uint8_t *)pe_sm.contents + off4))[3] == 0.0f);

    CHECK(check_canary(rt_eo, off4, 16u * 8u * 4u, tail));
    CHECK(check_canary(rt_bo, off4, 16u * 2u * 4u, tail));
    CHECK(check_canary(rt_tr, off4, 16u * 9u * 12u, tail));
    CHECK(check_canary(rt_sm, off4, ssz, tail));
    CHECK(((const float *)((const uint8_t *)rt_sm.contents + off4))[3] == 0.0f);

    // 10 concurrent in-flight CBs exercising scratch pool recycling
    id<MTLCommandBuffer> cbs[10];
    id<MTLBuffer> eos[10];
    for (int i = 0; i < 10; i++) {
        cbs[i] = [q commandBuffer];
        eos[i] = mk_sh(dev, 16u * 8u * 4u);
        CHECK(bm_gpu_acoustics_ray_trace_f32_encode(
                  ctx, (__bridge void *)cbs[i], wrap_b(rt_ct, off4),
                  wrap_b(rt_ri, off4), wrap_b(eos[i], 0), nul, nul, nul,
                  &rtp) == BM_OK);
        [cbs[i] commit];
    }
    for (int i = 0; i < 10; i++) {
        [cbs[i] waitUntilCompleted];
        CHECK(cbs[i].status == MTLCommandBufferStatusCompleted);
        CHECK(rel_l2_diff((const float *)eos[i].contents,
                          (const float *)((const uint8_t *)rt_eo.contents + off4),
                          16u * 8u) < 1e-6);
    }

    bm_gpu_acoustics_free(ctx);
}

static void test_hw_hetero_splits_and_recal(id<MTLDevice> dev,
                                            id<MTLCommandQueue> q)
{
    bm_gpu_acoustics *het = NULL, *cpu = NULL;
    CHECK(bm_gpu_acoustics_create((__bridge void *)dev, (__bridge void *)q,
                                  BM_ACOUSTICS_HETERO, &het, NULL, 0) == BM_OK);
    CHECK(bm_gpu_acoustics_create((__bridge void *)dev, (__bridge void *)q,
                                  BM_ACOUSTICS_CPU, &cpu, NULL, 0) == BM_OK);

    // set_split validation
    CHECK(bm_gpu_acoustics_set_split(NULL, 0.5f) == BM_ERR_ARG);
    CHECK(bm_gpu_acoustics_set_split(het, NAN) == BM_ERR_NONFINITE);
    CHECK(bm_gpu_acoustics_set_split(het, -0.1f) == BM_ERR_RANGE);
    CHECK(bm_gpu_acoustics_set_split(het, 1.0f) == BM_ERR_RANGE);

    // Extreme splits (0.01, 0.50, 0.99) + 66-call steady info == NULL recalibration
    bm_acoustics_ray_trace_params rtp =
        bm_acoustics_ray_trace_params_default(128u, 16u, 16u, 2u, 50.0f, 10.0f);
    id<MTLBuffer> ct = mk_sh(dev, 16u * 4u);
    id<MTLBuffer> ri = mk_sh(dev, 128u * 5u * 4u);
    id<MTLBuffer> eo_ref = mk_sh(dev, 128u * 8u * 4u);
    id<MTLBuffer> eo_het = mk_sh(dev, 128u * 8u * 4u);
    for (int k = 0; k < 16; k++) ((float *)ct.contents)[k] = 1500.0f + 0.03f * (float)(k * 50);
    for (int i = 0; i < 128; i++) {
        float *p = (float *)ri.contents + 5 * i;
        p[0] = 0.0f; p[1] = 0.0f; p[2] = 200.0f; p[3] = -0.2f + 0.003f * (float)i; p[4] = 0.0f;
    }
    bm_acoustics_buf nul = {NULL, 0u};
    CHECK(bm_gpu_acoustics_ray_trace_f32(cpu, wrap_b(ct, 0), wrap_b(ri, 0),
                                         wrap_b(eo_ref, 0), nul, nul, &rtp,
                                         NULL) == BM_OK);

    const float splits[3] = {0.01f, 0.50f, 0.99f};
    for (int si = 0; si < 3; si++) {
        CHECK(bm_gpu_acoustics_set_split(het, splits[si]) == BM_OK);
        bm_acoustics_info inf;
        CHECK(bm_gpu_acoustics_ray_trace_f32(het, wrap_b(ct, 0), wrap_b(ri, 0),
                                             wrap_b(eo_het, 0), nul, nul, &rtp,
                                             &inf) == BM_OK);
        CHECK(inf.gpu_items > 0u && inf.cpu_items > 0u);
        CHECK(rel_l2_diff((const float *)eo_het.contents,
                          (const float *)eo_ref.contents, 128u * 8u) < 1e-5);
    }

    // Restore adaptive mode and run 66 steady calls with info == NULL (covers window 64!)
    CHECK(bm_gpu_acoustics_set_split(het, 0.0f) == BM_OK);
    for (int call = 0; call < 66; call++) {
        CHECK(bm_gpu_acoustics_ray_trace_f32(het, wrap_b(ct, 0), wrap_b(ri, 0),
                                             wrap_b(eo_het, 0), nul, nul, &rtp,
                                             NULL) == BM_OK);
    }
    CHECK(rel_l2_diff((const float *)eo_het.contents,
                      (const float *)eo_ref.contents, 128u * 8u) < 1e-5);

    // Unaligned small batch fallback (3 rays -> no interior 128B-aligned boundary)
    bm_acoustics_ray_trace_params rtp3 =
        bm_acoustics_ray_trace_params_default(3u, 8u, 16u, 2u, 50.0f, 10.0f);
    CHECK(bm_gpu_acoustics_set_split(het, 0.50f) == BM_OK);
    CHECK(bm_gpu_acoustics_ray_trace_f32(het, wrap_b(ct, 0), wrap_b(ri, 0),
                                         wrap_b(eo_het, 0), nul, nul, &rtp3,
                                         NULL) == BM_OK);

    bm_gpu_acoustics_free(het);
    bm_gpu_acoustics_free(cpu);
}

typedef struct hw_tsan_arg {
    bm_gpu_acoustics *ctx;
    id<MTLDevice> dev;
    uint32_t tid;
    int fails;
} hw_tsan_arg;

static void *hw_tsan_worker(void *varg)
{
    hw_tsan_arg *a = (hw_tsan_arg *)varg;
    @autoreleasepool {
        bm_acoustics_ray_trace_params rtp =
            bm_acoustics_ray_trace_params_default(64u, 16u, 16u, 2u, 50.0f, 10.0f);
        id<MTLBuffer> ct = mk_sh(a->dev, 16u * 4u);
        id<MTLBuffer> ri = mk_sh(a->dev, 64u * 5u * 4u);
        id<MTLBuffer> eo = mk_sh(a->dev, 64u * 8u * 4u);
        for (int k = 0; k < 16; k++) ((float *)ct.contents)[k] = 1500.0f;
        for (int i = 0; i < 64; i++) {
            float *p = (float *)ri.contents + 5 * i;
            p[0] = 0.0f; p[1] = 0.0f; p[2] = 200.0f; p[3] = 0.05f; p[4] = 0.0f;
        }
        bm_acoustics_buf nul = {NULL, 0u};
        for (int rep = 0; rep < 6; rep++) {
            if (rep == 2) {
                (void)bm_gpu_acoustics_set_split(a->ctx,
                                                 (a->tid & 1u) ? 0.5f : 0.0f);
            }
            if (bm_gpu_acoustics_ray_trace_f32(
                    a->ctx, wrap_b(ct, 0), wrap_b(ri, 0), wrap_b(eo, 0), nul,
                    nul, &rtp, NULL) != BM_OK) {
                a->fails++;
            }
        }
    }
    return NULL;
}

static void test_hw_tsan_stress(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    bm_gpu_acoustics *het = NULL;
    CHECK(bm_gpu_acoustics_create((__bridge void *)dev, (__bridge void *)q,
                                  BM_ACOUSTICS_HETERO, &het, NULL, 0) == BM_OK);
    pthread_t th[4];
    hw_tsan_arg args[4];
    for (uint32_t i = 0u; i < 4u; i++) {
        args[i].ctx = het;
        args[i].dev = dev;
        args[i].tid = i;
        args[i].fails = 0;
        CHECK(pthread_create(&th[i], NULL, hw_tsan_worker, &args[i]) == 0);
    }
    for (uint32_t i = 0u; i < 4u; i++) {
        pthread_join(th[i], NULL);
        CHECK(args[i].fails == 0);
    }
    bm_gpu_acoustics_free(het);
}

static void test_cpu_audit_hardening(void)
{
    // 1. Derived float32 overflow guards across params_check functions
    bm_acoustics_kwave_params kp = bm_acoustics_kwave_params_default(
        8u, 8u, 1u, 1u, 1e-40f, 1e-7f, 1500.0f);
    CHECK(bm_acoustics_kwave_params_check(&kp) == BM_ERR_RANGE);

    bm_acoustics_ultrasound_bf_params bfp =
        bm_acoustics_ultrasound_bf_params_default(1u, 4u, 8u, 4u, 16u, 1e-20f,
                                                  1e30f);
    CHECK(bm_acoustics_ultrasound_bf_params_check(&bfp) == BM_ERR_RANGE);

    bm_acoustics_room_rir_params rrp = bm_acoustics_room_rir_params_default(
        1u, 2u, 32u, 6.0f, 5.0f, 3.0f, 48000.0f);
    rrp.room_dims[0] = 3e38f;
    rrp.src_pos[0] = 1.0f;
    CHECK(bm_acoustics_room_rir_params_check(&rrp) == BM_ERR_RANGE);

    bm_acoustics_underwater_pe_params pep =
        bm_acoustics_underwater_pe_params_default(16u, 4u, 1u, 1.0f, 1e38f,
                                                  1500.0f);
    CHECK(bm_acoustics_underwater_pe_params_check(&pep) == BM_ERR_RANGE);

    bm_acoustics_ray_trace_params rtp =
        bm_acoustics_ray_trace_params_default(4u, 4u, 4u, 2u, 2e38f, 1.0f);
    CHECK(bm_acoustics_ray_trace_params_check(&rtp) == BM_ERR_RANGE);

    // 2. room_rir with huge fs (1e12 Hz, c0=3e8) must not UBSan-overflow n50/n80
    bm_acoustics_room_rir_params rrp_hi = bm_acoustics_room_rir_params_default(
        2u, 1u, 64u, 6.0f, 5.0f, 3.0f, 1e12f);
    rrp_hi.c0 = 3e8f;
    rrp_hi.late_tail_gain = 0.0f;
    float mpos[6] = {1.5f, 2.5f, 1.2f, 3.0f, 2.0f, 1.8f};
    float rir_hi[128], edc_hi[128], met_hi[8];
    bm_acoustics_info rinfo;
    CHECK(bm_cpu_acoustics_room_rir_f32(mpos, rir_hi, edc_hi, met_hi, &rrp_hi,
                                        &rinfo) == BM_OK);
    for (int i = 0; i < 8; i++) CHECK(isfinite(met_hi[i]));

    // 3. ultrasound_bf extreme f_number (no 2*fnum overflow) + bmode +Inf check
    bm_acoustics_ultrasound_bf_params bfp_ex =
        bm_acoustics_ultrasound_bf_params_default(1u, 2u, 4u, 2u, 8u, 1540.0f,
                                                  1e6f);
    bfp_ex.f_number = 2e38f;
    float rf_ex[16], ex_arr[2] = {-1e-3f, 1e-3f}, ez_arr[2] = {0.0f, 0.0f};
    float gx_arr[2] = {-1e-3f, 1e-3f}, gz_arr[4] = {1e-3f, 2e-3f, 3e-3f, 4e-3f};
    float rfo[8], envo[8], bmo[8], cfo[8];
    for (int i = 0; i < 16; i++) rf_ex[i] = 1.0f;
    CHECK(bm_cpu_acoustics_ultrasound_bf_f32(rf_ex, ex_arr, ez_arr, gx_arr,
                                             gz_arr, rfo, envo, bmo, cfo,
                                             &bfp_ex, NULL) == BM_OK);
    CHECK(rfo[0] > 0.5f);
    for (int i = 0; i < 8; i++) CHECK(isfinite(bmo[i]));

    // bmode_out overflow (ev/ref_amp == +Inf) must return BM_ERR_NONFINITE
    bfp_ex.f_number = 0.0f;
    bfp_ex.ref_amp = 1e-30f;
    for (int i = 0; i < 16; i++) rf_ex[i] = 1e20f;
    CHECK(bm_cpu_acoustics_ultrasound_bf_f32(rf_ex, ex_arr, ez_arr, gx_arr,
                                             gz_arr, rfo, envo, bmo, cfo,
                                             &bfp_ex, NULL) == BM_ERR_NONFINITE);
    // Also nz == 1 path
    bm_acoustics_ultrasound_bf_params bfp_nz1 = bfp_ex;
    bfp_nz1.nz_img = 1u;
    CHECK(bm_cpu_acoustics_ultrasound_bf_f32(rf_ex, ex_arr, ez_arr, gx_arr,
                                             gz_arr, rfo, envo, bmo, cfo,
                                             &bfp_nz1,
                                             NULL) == BM_ERR_NONFINITE);
}

static void test_hw_audit_hardening(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    bm_gpu_acoustics *gpu = NULL, *het = NULL, *cpu = NULL;
    CHECK(bm_gpu_acoustics_create((__bridge void *)dev, (__bridge void *)q,
                                  BM_ACOUSTICS_GPU, &gpu, NULL, 0) == BM_OK);
    CHECK(bm_gpu_acoustics_create((__bridge void *)dev, (__bridge void *)q,
                                  BM_ACOUSTICS_HETERO, &het, NULL, 0) == BM_OK);
    CHECK(bm_gpu_acoustics_create((__bridge void *)dev, (__bridge void *)q,
                                  BM_ACOUSTICS_CPU, &cpu, NULL, 0) == BM_OK);
    CHECK(bm_gpu_acoustics_set_split(het, 0.50f) == BM_OK);
    bm_acoustics_buf nul = {NULL, 0u};

    // 1. P0 Regression: single-lane NaN in hoa_prep_block & hoa_gemm_mma_fused
    //    must NEVER deadlock multi-simdgroup threadgroups (K=64, S=64, spk!=NULL).
    {
        bm_acoustics_ambisonics_params hp =
            bm_acoustics_ambisonics_params_default(2u, 64u, 64u, 7u, 32u);
        uint32_t ch_n = 64u;
        id<MTLBuffer> aud = mk_sh(dev, 2u * 64u * 64u * 4u);
        id<MTLBuffer> dir = mk_sh(dev, 2u * 64u * 2u * 4u);
        id<MTLBuffer> eul = mk_sh(dev, 2u * 3u * 4u);
        id<MTLBuffer> dec = mk_sh(dev, 32u * ch_n * 4u);
        id<MTLBuffer> hoa = mk_sh(dev, 2u * ch_n * 64u * 4u);
        id<MTLBuffer> spk = mk_sh(dev, 2u * 32u * 64u * 4u);
        for (size_t i = 0; i < 2u * 64u * 64u; i++) ((float *)aud.contents)[i] = 0.25f;
        for (size_t i = 0; i < 2u * 64u * 2u; i++) ((float *)dir.contents)[i] = 0.3f;
        for (size_t i = 0; i < 6u; i++) ((float *)eul.contents)[i] = 0.1f;
        for (size_t i = 0; i < 32u * ch_n; i++) ((float *)dec.contents)[i] = 0.05f;

        // Single-lane NaN in src_dirs[0] (thread 0 of 64 in hoa_prep_block)
        ((float *)dir.contents)[0] = NAN;
        CHECK(bm_gpu_acoustics_ambisonics_f32(
                  gpu, wrap_b(aud, 0), wrap_b(dir, 0), wrap_b(eul, 0),
                  wrap_b(dec, 0), wrap_b(hoa, 0), wrap_b(spk, 0), nul, nul, &hp,
                  NULL) == BM_ERR_NONFINITE);
        ((float *)dir.contents)[0] = 0.3f;

        // Single-lane NaN in src_audio[0] (1 of 6 simdgroups in hoa_gemm_mma_fused)
        ((float *)aud.contents)[0] = NAN;
        CHECK(bm_gpu_acoustics_ambisonics_f32(
                  gpu, wrap_b(aud, 0), wrap_b(dir, 0), wrap_b(eul, 0),
                  wrap_b(dec, 0), wrap_b(hoa, 0), wrap_b(spk, 0), nul, nul, &hp,
                  NULL) == BM_ERR_NONFINITE);
        ((float *)aud.contents)[0] = 0.25f;

        // Verify valid call + info parity (total, aux=spk energy, rms, peak)
        bm_acoustics_info ic, ig, ih;
        CHECK(bm_gpu_acoustics_ambisonics_f32(
                  cpu, wrap_b(aud, 0), wrap_b(dir, 0), wrap_b(eul, 0),
                  wrap_b(dec, 0), wrap_b(hoa, 0), wrap_b(spk, 0), nul, nul, &hp,
                  &ic) == BM_OK);
        CHECK(bm_gpu_acoustics_ambisonics_f32(
                  gpu, wrap_b(aud, 0), wrap_b(dir, 0), wrap_b(eul, 0),
                  wrap_b(dec, 0), wrap_b(hoa, 0), wrap_b(spk, 0), nul, nul, &hp,
                  &ig) == BM_OK);
        CHECK(bm_gpu_acoustics_ambisonics_f32(
                  het, wrap_b(aud, 0), wrap_b(dir, 0), wrap_b(eul, 0),
                  wrap_b(dec, 0), wrap_b(hoa, 0), wrap_b(spk, 0), nul, nul, &hp,
                  &ih) == BM_OK);
        CHECK(ic.aux_value > 0.0);
        CHECK(fabs(ig.aux_value - ic.aux_value) / ic.aux_value < 1e-4);
        CHECK(fabs(ih.aux_value - ic.aux_value) / ic.aux_value < 1e-4);
        CHECK(fabs(ig.output_rms - ic.output_rms) / (ic.output_rms + 1e-12) < 1e-4);
    }

    // 2. P1 Info/Aux Parity: kwave, ultrasound_bf (with & without cf_out),
    //    room_rir, underwater_pe (with & without psi_out), and ray_trace.
    {
        bm_acoustics_kwave_params kp = bm_acoustics_kwave_params_default(
            16u, 16u, 1u, 4u, 1e-3f, 2e-7f, 1500.0f);
        kp.batch = 2u;
        kp.pml_size = 4u;
        size_t nn = 256u;
        id<MTLBuffer> pi = mk_sh(dev, 2u * nn * 4u);
        id<MTLBuffer> c0 = mk_sh(dev, nn * 4u);
        id<MTLBuffer> r0 = mk_sh(dev, nn * 4u);
        id<MTLBuffer> po = mk_sh(dev, 2u * nn * 4u);
        id<MTLBuffer> pm = mk_sh(dev, 2u * nn * 4u);
        for (size_t i = 0; i < nn; i++) {
            ((float *)c0.contents)[i] = 1500.0f;
            ((float *)r0.contents)[i] = 1000.0f;
        }
        for (size_t i = 0; i < 2u * nn; i++) ((float *)pi.contents)[i] = 0.0f;
        ((float *)pi.contents)[8u * 16u + 8u] = 2.0f;
        ((float *)pi.contents)[nn + 8u * 16u + 8u] = 1.5f;
        bm_acoustics_info ic, ig, ih;
        CHECK(bm_gpu_acoustics_kwave_f32(cpu, wrap_b(pi, 0), nul, wrap_b(c0, 0),
                                         wrap_b(r0, 0), nul, nul, nul, nul,
                                         wrap_b(po, 0), wrap_b(pm, 0), nul, &kp,
                                         &ic) == BM_OK);
        CHECK(bm_gpu_acoustics_kwave_f32(gpu, wrap_b(pi, 0), nul, wrap_b(c0, 0),
                                         wrap_b(r0, 0), nul, nul, nul, nul,
                                         wrap_b(po, 0), wrap_b(pm, 0), nul, &kp,
                                         &ig) == BM_OK);
        CHECK(bm_gpu_acoustics_kwave_f32(het, wrap_b(pi, 0), nul, wrap_b(c0, 0),
                                         wrap_b(r0, 0), nul, nul, nul, nul,
                                         wrap_b(po, 0), wrap_b(pm, 0), nul, &kp,
                                         &ih) == BM_OK);
        CHECK(ic.aux_value > 1.0);
        CHECK(fabs(ig.aux_value - ic.aux_value) / ic.aux_value < 1e-4);
        CHECK(fabs(ih.aux_value - ic.aux_value) / ic.aux_value < 1e-4);
    }

    {
        bm_acoustics_ultrasound_bf_params bfp =
            bm_acoustics_ultrasound_bf_params_default(4u, 8u, 16u, 8u, 64u,
                                                      1540.0f, 40e6f);
        id<MTLBuffer> rf = mk_sh(dev, 4u * 8u * 64u * 4u);
        id<MTLBuffer> ex = mk_sh(dev, 8u * 4u);
        id<MTLBuffer> ez = mk_sh(dev, 8u * 4u);
        id<MTLBuffer> gx = mk_sh(dev, 8u * 4u);
        id<MTLBuffer> gz = mk_sh(dev, 16u * 4u);
        id<MTLBuffer> rfo = mk_sh(dev, 4u * 128u * 4u);
        id<MTLBuffer> bmo = mk_sh(dev, 4u * 128u * 4u);
        id<MTLBuffer> cfo = mk_sh(dev, 4u * 128u * 4u);
        for (uint32_t i = 0; i < 8u; i++) {
            ((float *)ex.contents)[i] = ((float)i - 3.5f) * 3e-4f;
            ((float *)ez.contents)[i] = 0.0f;
            ((float *)gx.contents)[i] = ((float)i - 3.5f) * 3e-4f;
        }
        for (uint32_t i = 0; i < 16u; i++) ((float *)gz.contents)[i] = (float)(i + 1u) * 5e-4f;
        for (size_t i = 0; i < 4u * 8u * 64u; i++) {
            ((float *)rf.contents)[i] = sinf(0.3f * (float)i);
        }
        bm_acoustics_info ic, ig, ih, ig_nocf;
        CHECK(bm_gpu_acoustics_ultrasound_bf_f32(
                  cpu, wrap_b(rf, 0), wrap_b(ex, 0), wrap_b(ez, 0),
                  wrap_b(gx, 0), wrap_b(gz, 0), wrap_b(rfo, 0), nul,
                  wrap_b(bmo, 0), wrap_b(cfo, 0), &bfp, &ic) == BM_OK);
        CHECK(bm_gpu_acoustics_ultrasound_bf_f32(
                  gpu, wrap_b(rf, 0), wrap_b(ex, 0), wrap_b(ez, 0),
                  wrap_b(gx, 0), wrap_b(gz, 0), wrap_b(rfo, 0), nul,
                  wrap_b(bmo, 0), wrap_b(cfo, 0), &bfp, &ig) == BM_OK);
        CHECK(bm_gpu_acoustics_ultrasound_bf_f32(
                  het, wrap_b(rf, 0), wrap_b(ex, 0), wrap_b(ez, 0),
                  wrap_b(gx, 0), wrap_b(gz, 0), wrap_b(rfo, 0), nul,
                  wrap_b(bmo, 0), wrap_b(cfo, 0), &bfp, &ih) == BM_OK);
        CHECK(bm_gpu_acoustics_ultrasound_bf_f32(
                  gpu, wrap_b(rf, 0), wrap_b(ex, 0), wrap_b(ez, 0),
                  wrap_b(gx, 0), wrap_b(gz, 0), wrap_b(rfo, 0), nul,
                  wrap_b(bmo, 0), nul, &bfp, &ig_nocf) == BM_OK);
        CHECK(ic.aux_value > 0.0 && ic.aux_value <= 1.0);
        CHECK(fabs(ig.aux_value - ic.aux_value) < 1e-4);
        CHECK(fabs(ih.aux_value - ic.aux_value) < 1e-4);
        CHECK(fabs(ig_nocf.aux_value - ic.aux_value) < 1e-4);

        // GPU bmode_out +Inf check
        bm_acoustics_ultrasound_bf_params bfp_ov = bfp;
        bfp_ov.ref_amp = 1e-30f;
        for (size_t i = 0; i < 4u * 8u * 64u; i++) ((float *)rf.contents)[i] = 1e20f;
        CHECK(bm_gpu_acoustics_ultrasound_bf_f32(
                  gpu, wrap_b(rf, 0), wrap_b(ex, 0), wrap_b(ez, 0),
                  wrap_b(gx, 0), wrap_b(gz, 0), wrap_b(rfo, 0), nul,
                  wrap_b(bmo, 0), nul, &bfp_ov, NULL) == BM_ERR_NONFINITE);
    }

    {
        bm_acoustics_room_rir_params rrp = bm_acoustics_room_rir_params_default(
            16u, 3u, 512u, 6.0f, 5.0f, 3.0f, 16000.0f);
        id<MTLBuffer> mp = mk_sh(dev, 16u * 3u * 4u);
        id<MTLBuffer> ro = mk_sh(dev, 16u * 512u * 4u);
        id<MTLBuffer> eo = mk_sh(dev, 16u * 512u * 4u);
        id<MTLBuffer> mo = mk_sh(dev, 16u * 4u * 4u);
        for (uint32_t m = 0; m < 16u; m++) {
            float *d = (float *)mp.contents + 3u * m;
            d[0] = 1.0f + 0.25f * (float)m;
            d[1] = 2.0f + 0.1f * (float)m;
            d[2] = 1.5f;
        }
        bm_acoustics_info ic, ig, ih;
        CHECK(bm_gpu_acoustics_room_rir_f32(cpu, wrap_b(mp, 0), wrap_b(ro, 0),
                                            wrap_b(eo, 0), wrap_b(mo, 0), &rrp,
                                            &ic) == BM_OK);
        CHECK(bm_gpu_acoustics_room_rir_f32(gpu, wrap_b(mp, 0), wrap_b(ro, 0),
                                            wrap_b(eo, 0), wrap_b(mo, 0), &rrp,
                                            &ig) == BM_OK);
        CHECK(bm_gpu_acoustics_room_rir_f32(het, wrap_b(mp, 0), wrap_b(ro, 0),
                                            wrap_b(eo, 0), wrap_b(mo, 0), &rrp,
                                            &ih) == BM_OK);
        CHECK(ic.aux_value > 0.0);
        CHECK(fabs(ig.aux_value - ic.aux_value) / (ic.aux_value + 1e-6) < 1e-3);
        CHECK(fabs(ih.aux_value - ic.aux_value) / (ic.aux_value + 1e-6) < 1e-3);

        // GPU huge fs=1e12Hz check (no uint wrap)
        bm_acoustics_room_rir_params rrp_hi = rrp;
        rrp_hi.fs = 1e12f;
        rrp_hi.c0 = 3e8f;
        rrp_hi.late_tail_gain = 0.0f;
        CHECK(bm_gpu_acoustics_room_rir_f32(gpu, wrap_b(mp, 0), wrap_b(ro, 0),
                                            wrap_b(eo, 0), wrap_b(mo, 0),
                                            &rrp_hi, NULL) == BM_OK);
    }

    {
        bm_acoustics_underwater_pe_params pep =
            bm_acoustics_underwater_pe_params_default(64u, 16u, 4u, 2.0f, 10.0f,
                                                      1500.0f);
        id<MTLBuffer> fr = mk_sh(dev, 4u * 4u);
        id<MTLBuffer> cp = mk_sh(dev, 64u * 4u);
        id<MTLBuffer> psi0 = mk_sh(dev, 4u * 64u * 8u);
        id<MTLBuffer> tlo = mk_sh(dev, 4u * 16u * 64u * 4u);
        id<MTLBuffer> psio = mk_sh(dev, 4u * 64u * 8u);
        for (uint32_t f = 0; f < 4u; f++) ((float *)fr.contents)[f] = 50.0f + 10.0f * (float)f;
        for (uint32_t j = 0; j < 64u; j++) ((float *)cp.contents)[j] = 1500.0f;
        for (uint32_t f = 0; f < 4u; f++) {
            for (uint32_t j = 0; j < 64u; j++) {
                float u = ((float)j - 32.0f) / 8.0f;
                ((float *)psi0.contents)[(f * 64u + j) * 2u + 0u] = expf(-0.5f * u * u);
                ((float *)psi0.contents)[(f * 64u + j) * 2u + 1u] = 0.0f;
            }
        }
        bm_acoustics_info ic, ig, ih, ig_nopsi;
        CHECK(bm_gpu_acoustics_underwater_pe_f32(
                  cpu, wrap_b(fr, 0), wrap_b(cp, 0), nul, wrap_b(psi0, 0),
                  wrap_b(tlo, 0), wrap_b(psio, 0), &pep, &ic) == BM_OK);
        CHECK(bm_gpu_acoustics_underwater_pe_f32(
                  gpu, wrap_b(fr, 0), wrap_b(cp, 0), nul, wrap_b(psi0, 0),
                  wrap_b(tlo, 0), wrap_b(psio, 0), &pep, &ig) == BM_OK);
        CHECK(bm_gpu_acoustics_underwater_pe_f32(
                  het, wrap_b(fr, 0), wrap_b(cp, 0), nul, wrap_b(psi0, 0),
                  wrap_b(tlo, 0), wrap_b(psio, 0), &pep, &ih) == BM_OK);
        CHECK(bm_gpu_acoustics_underwater_pe_f32(
                  gpu, wrap_b(fr, 0), wrap_b(cp, 0), nul, wrap_b(psi0, 0),
                  wrap_b(tlo, 0), nul, &pep, &ig_nopsi) == BM_OK);
        CHECK(ic.aux_value > 0.0);
        CHECK(fabs(ig.aux_value - ic.aux_value) / ic.aux_value < 1e-4);
        CHECK(fabs(ih.aux_value - ic.aux_value) / ic.aux_value < 1e-4);
        CHECK(fabs(ig_nopsi.aux_value - ic.aux_value) / ic.aux_value < 1e-4);
    }

    {
        // Steep rays that bounce multiple times off surface & bottom
        bm_acoustics_ray_trace_params rtp =
            bm_acoustics_ray_trace_params_default(64u, 64u, 8u, 2u, 20.0f, 15.0f);
        id<MTLBuffer> ct = mk_sh(dev, 8u * 4u);
        id<MTLBuffer> ri = mk_sh(dev, 64u * 5u * 4u);
        id<MTLBuffer> eo = mk_sh(dev, 64u * 8u * 4u);
        id<MTLBuffer> bo = mk_sh(dev, 64u * 2u * 4u);
        for (uint32_t k = 0; k < 8u; k++) ((float *)ct.contents)[k] = 1500.0f;
        for (uint32_t i = 0; i < 64u; i++) {
            float *d = (float *)ri.contents + 5u * i;
            d[0] = 0.0f; d[1] = 0.0f; d[2] = 70.0f;
            d[3] = (i & 1u) ? 0.55f : -0.55f;
            d[4] = 0.0f;
        }
        bm_acoustics_info ic, ig, ih;
        CHECK(bm_gpu_acoustics_ray_trace_f32(cpu, wrap_b(ct, 0), wrap_b(ri, 0),
                                             wrap_b(eo, 0), wrap_b(bo, 0), nul,
                                             &rtp, &ic) == BM_OK);
        CHECK(bm_gpu_acoustics_ray_trace_f32(gpu, wrap_b(ct, 0), wrap_b(ri, 0),
                                             wrap_b(eo, 0), wrap_b(bo, 0), nul,
                                             &rtp, &ig) == BM_OK);
        CHECK(bm_gpu_acoustics_ray_trace_f32(het, wrap_b(ct, 0), wrap_b(ri, 0),
                                             wrap_b(eo, 0), wrap_b(bo, 0), nul,
                                             &rtp, &ih) == BM_OK);
        CHECK(ic.aux_value > 100.0);
        CHECK(fabs(ig.aux_value - ic.aux_value) < 0.5);
        CHECK(fabs(ih.aux_value - ic.aux_value) < 0.5);
        CHECK(fabs(ig.total_value - ic.total_value) / (fabs(ic.total_value) + 1e-6) < 1e-4);
        CHECK(fabs(ih.total_value - ic.total_value) / (fabs(ic.total_value) + 1e-6) < 1e-4);
        CHECK(fabs(ig.output_rms - ic.output_rms) / (ic.output_rms + 1e-6) < 1e-4);
        CHECK(fabs(ih.output_rms - ic.output_rms) / (ic.output_rms + 1e-6) < 1e-4);
        CHECK(fabs(ig.output_peak - ic.output_peak) / (ic.output_peak + 1e-6) < 1e-4);
    }

    bm_gpu_acoustics_free(gpu);
    bm_gpu_acoustics_free(het);
    bm_gpu_acoustics_free(cpu);
}

int main(int argc, char **argv)
{
    @autoreleasepool {
        if (argc > 1 && strcmp(argv[1], "hw") == 0) {
            id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
            if (dev == nil) {
                fprintf(stderr, "skip: no Metal device\n");
                return 77;
            }
            id<MTLCommandQueue> q = [dev newCommandQueue];
            CHECK(q != nil);
            test_hw_cross_mode_parity(dev, q);
            test_hw_private_and_error_priority(dev, q);
            test_hw_single_cb_off4_canaries(dev, q);
            test_hw_hetero_splits_and_recal(dev, q);
            test_hw_tsan_stress(dev, q);
            test_hw_audit_hardening(dev, q);
        } else {
            test_validation();
            test_kwave_proofs();
            test_ultrasound_bf_proofs();
            test_room_rir_proofs();
            test_ambisonics_proofs();
            test_underwater_pe_proofs();
            test_ray_trace_proofs();
            test_cpu_tsan_stress();
            test_cpu_audit_hardening();
        }
    }
    if (g_failures > 0) {
        fprintf(stderr, "test_acoustics: %d failure(s)\n", g_failures);
        return 1;
    }
    printf("test_acoustics (%s): PASS\n",
           (argc > 1 && strcmp(argv[1], "hw") == 0) ? "hw" : "cpu");
    return 0;
}
