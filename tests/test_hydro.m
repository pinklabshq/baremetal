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

#include <baremetal/hydro.h>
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

static double rel_l2_f32_vs_f64(const float *a, const double *b, size_t n)
{
    double num = 0.0, den = 0.0;
    for (size_t i = 0u; i < n; i++) {
        if (!isfinite(a[i]) || !isfinite(b[i])) return INFINITY;
        double d = (double)a[i] - b[i];
        num += d * d;
        den += b[i] * b[i];
    }
    return sqrt(num) / (sqrt(den) + 1.0e-12);
}

// Exponential integral E_1(u) = W(u) (Theis well function) in pure double.
static double theis_well_fn(double u)
{
    if (u <= 0.0) return INFINITY;
    if (u < 1.0) {
        const double gamma_e = 0.5772156649015328606;
        double sum = -gamma_e - log(u);
        double term = 1.0;
        for (int k = 1; k <= 40; k++) {
            term *= -u / (double)k;
            sum -= term / (double)k;
        }
        return sum;
    }
    // Continued fraction for E_1(u), u >= 1
    double b = u + 1.0, c = 1.0e30, d = 1.0 / b, h = d;
    for (int i = 1; i <= 80; i++) {
        double a = -(double)i * (double)i;
        b += 2.0;
        d = a * d + b;
        if (fabs(d) < 1.0e-30) d = 1.0e-30;
        c = b + a / c;
        if (fabs(c) < 1.0e-30) c = 1.0e-30;
        d = 1.0 / d;
        double del = d * c;
        h *= del;
        if (fabs(del - 1.0) < 1.0e-14) break;
    }
    return h * exp(-u);
}

// ---------------------------------------------------------------------------
// CPU Validation Matrix (NONFINITE > RANGE > ARG + Derived-Product + Overlap)
// ---------------------------------------------------------------------------

static void test_cpu_validation(void)
{
    // 1. SWE2D
    {
        bm_hydro_swe2d_params pm = bm_hydro_swe2d_params_default(8u, 8u, 4u, 1.0f, 1.0f, 0.05f);
        CHECK(bm_hydro_swe2d_params_check(&pm) == BM_OK);
        CHECK(bm_hydro_swe2d_params_check(NULL) == BM_ERR_ARG);
        bm_hydro_swe2d_params bad = pm;
        bad.nx = 3u;
        CHECK(bm_hydro_swe2d_params_check(&bad) == BM_ERR_ARG);
        bad = pm;
        bad.flags = BM_HYDRO_SWE2D_FLAG_OUTFLOW | BM_HYDRO_SWE2D_FLAG_PERIODIC;
        CHECK(bm_hydro_swe2d_params_check(&bad) == BM_ERR_ARG);
        // NONFINITE > RANGE
        bad = pm;
        bad.dx = -1.0f;
        bad.rain_const = NAN;
        CHECK(bm_hydro_swe2d_params_check(&bad) == BM_ERR_NONFINITE);
        bad = pm;
        bad.dx = -1.0f;
        CHECK(bm_hydro_swe2d_params_check(&bad) == BM_ERR_RANGE);
        // Derived-product +Inf guard (dx * dy == +Inf)
        bad = pm;
        bad.dx = 1.0e25f;
        bad.dy = 1.0e25f;
        CHECK(bm_hydro_swe2d_params_check(&bad) == BM_ERR_RANGE);

        float arr[64], out[64];
        for (int i = 0; i < 64; i++) arr[i] = 1.0f;
        // Overlap rejection
        CHECK(bm_cpu_hydro_swe2d_f32(arr, arr, arr, arr, NULL, NULL, arr, out, out, NULL, &pm, NULL) == BM_ERR_ARG);
        // Input NONFINITE > RANGE
        float hi[64], qxi[64], qyi[64], zbi[64], ho[64], qxo[64], qyo[64];
        for (int i = 0; i < 64; i++) { hi[i] = 1.0f; qxi[i] = 0.0f; qyi[i] = 0.0f; zbi[i] = 0.0f; }
        hi[0] = -0.5f;
        CHECK(bm_cpu_hydro_swe2d_f32(hi, qxi, qyi, zbi, NULL, NULL, ho, qxo, qyo, NULL, &pm, NULL) == BM_ERR_RANGE);
        hi[63] = NAN;
        CHECK(bm_cpu_hydro_swe2d_f32(hi, qxi, qyi, zbi, NULL, NULL, ho, qxo, qyo, NULL, &pm, NULL) == BM_ERR_NONFINITE);
    }
    // 2. Saint-Venant
    {
        bm_hydro_saint_venant_params pm = bm_hydro_saint_venant_params_default(4u, 16u, 4u, 10.0f, 0.2f);
        CHECK(bm_hydro_saint_venant_params_check(&pm) == BM_OK);
        bm_hydro_saint_venant_params bad = pm;
        bad.bc_mode = 99u;
        CHECK(bm_hydro_saint_venant_params_check(&bad) == BM_ERR_ARG);
        bad = pm;
        bad.dx = -1.0f;
        bad.dt = INFINITY;
        CHECK(bm_hydro_saint_venant_params_check(&bad) == BM_ERR_NONFINITE);
        bad = pm;
        bad.dt = 0.0f;
        CHECK(bm_hydro_saint_venant_params_check(&bad) == BM_ERR_RANGE);
    }
    // 3. Richards
    {
        bm_hydro_richards_params pm = bm_hydro_richards_params_default(4u, 16u, 4u, 0.05f, 10.0f);
        CHECK(bm_hydro_richards_params_check(&pm) == BM_OK);
        bm_hydro_richards_params bad = pm;
        bad.top_bc = 5u;
        CHECK(bm_hydro_richards_params_check(&bad) == BM_ERR_ARG);
        bad = pm;
        bad.dz = -1.0f;
        bad.tol = NAN;
        CHECK(bm_hydro_richards_params_check(&bad) == BM_ERR_NONFINITE);
        bad = pm;
        bad.dz = 1.0e25f;
        CHECK(bm_hydro_richards_params_check(&bad) == BM_ERR_RANGE);
    }
    // 4. Aquifer
    {
        bm_hydro_aquifer_params pm = bm_hydro_aquifer_params_default(8u, 8u, 16u, 10.0f, 10.0f, 100.0f);
        CHECK(bm_hydro_aquifer_params_check(&pm) == BM_OK);
        bm_hydro_aquifer_params bad = pm;
        bad.omega_sor = 2.0f;
        CHECK(bm_hydro_aquifer_params_check(&bad) == BM_ERR_RANGE);
        bad.tol = NAN;
        CHECK(bm_hydro_aquifer_params_check(&bad) == BM_ERR_NONFINITE);
    }
    // 5. Runoff
    {
        bm_hydro_runoff_params pm = bm_hydro_runoff_params_default(4u, 16u, 1.0f);
        CHECK(bm_hydro_runoff_params_check(&pm) == BM_OK);
        bm_hydro_runoff_params bad = pm;
        bad.dt_hr = NAN;
        CHECK(bm_hydro_runoff_params_check(&bad) == BM_ERR_NONFINITE);
        bad.dt_hr = 1.0e36f;
        CHECK(bm_hydro_runoff_params_check(&bad) == BM_ERR_RANGE);
    }
    // 6. Sediment
    {
        bm_hydro_sediment_params pm = bm_hydro_sediment_params_default(8u, 8u, 4u, 1.0f, 1.0f, 0.05f);
        CHECK(bm_hydro_sediment_params_check(&pm) == BM_OK);
        bm_hydro_sediment_params bad = pm;
        bad.porosity = 1.0f;
        CHECK(bm_hydro_sediment_params_check(&bad) == BM_ERR_RANGE);
        bad.d50 = NAN;
        CHECK(bm_hydro_sediment_params_check(&bad) == BM_ERR_NONFINITE);
        bad = pm;
        bad.rho_s = 900.0f;
        CHECK(bm_hydro_sediment_params_check(&bad) == BM_ERR_RANGE);
    }
}

// ---------------------------------------------------------------------------
// Pillar 1 CPU Physics: Lake-at-Rest (Submerged + Emergent Island), Wetting/
// Drying, Ritter & Stoker Dam-Break, Volume Conservation, Ultra-Shallow
// Semi-Implicit Manning Stability, Pure-Double Parity & 1T == 10T
// ---------------------------------------------------------------------------

static void test_cpu_swe2d(void)
{
    // 1a. Exact Lake-at-Rest C-Property over submerged bump + emergent island
    {
        const uint32_t nx = 32u, ny = 32u, n = nx * ny;
        float h_in[1024], qx_in[1024], qy_in[1024], zb[1024];
        float h_out[1024], qx_out[1024], qy_out[1024], sum_out[8];
        const float eta0 = 1.2f;
        for (uint32_t j = 0u; j < ny; j++) {
            for (uint32_t i = 0u; i < nx; i++) {
                float x = ((float)i + 0.5f) / (float)nx;
                float y = ((float)j + 0.5f) / (float)ny;
                // Submerged bump centered at (0.3, 0.5), emergent island at (0.72, 0.5)
                float d1 = (x - 0.3f) * (x - 0.3f) + (y - 0.5f) * (y - 0.5f);
                float d2 = (x - 0.72f) * (x - 0.72f) + (y - 0.5f) * (y - 0.5f);
                float zv = 0.6f * expf(-d1 * 40.0f) + 1.8f * expf(-d2 * 50.0f);
                uint32_t idx = j * nx + i;
                zb[idx] = zv;
                h_in[idx] = zv < eta0 ? (eta0 - zv) : 0.0f;
                qx_in[idx] = 0.0f;
                qy_in[idx] = 0.0f;
            }
        }
        bm_hydro_swe2d_params pm = bm_hydro_swe2d_params_default(nx, ny, 40u, 1.0f, 1.0f, 0.05f);
        CHECK(bm_cpu_hydro_swe2d_f32(h_in, qx_in, qy_in, zb, NULL, NULL, h_out, qx_out, qy_out, sum_out, &pm, NULL) == BM_OK);
        double max_h_err = max_abs_diff_f32(h_out, h_in, n);
        double max_q = 0.0;
        for (uint32_t i = 0u; i < n; i++) {
            double qm = hypot((double)qx_out[i], (double)qy_out[i]);
            if (qm > max_q) max_q = qm;
        }
        CHECK(max_h_err < 1.0e-6);
        CHECK(max_q < 1.0e-6);
    }

    // 1b. Exact 1D Stoker (wet-over-wet) & Ritter (wet-over-dry) Dam-Break + Volume Conservation
    {
        const uint32_t nx = 256u, ny = 4u, n = nx * ny;
        const float dx = 1.0f, dt = 0.04f, g = 9.80665f;
        const uint32_t n_steps = 80u;
        float h_in[1024], qx_in[1024], qy_in[1024], zb[1024];
        float h_out[1024], qx_out[1024], qy_out[1024], sum_out[8];
        const float hL = 2.0f, hR = 0.5f;
        for (uint32_t j = 0u; j < ny; j++) {
            for (uint32_t i = 0u; i < nx; i++) {
                uint32_t idx = j * nx + i;
                h_in[idx] = (i < nx / 2u) ? hL : hR;
                qx_in[idx] = 0.0f;
                qy_in[idx] = 0.0f;
                zb[idx] = 0.0f;
            }
        }
        bm_hydro_swe2d_params pm = bm_hydro_swe2d_params_default(nx, ny, n_steps, dx, dx, dt);
        pm.manning_const = 0.0f;
        CHECK(bm_cpu_hydro_swe2d_f32(h_in, qx_in, qy_in, zb, NULL, NULL, h_out, qx_out, qy_out, sum_out, &pm, NULL) == BM_OK);
        // Solve exact Stoker shock height h_star:
        // u_star = 2*(sqrt(g*hL) - sqrt(g*h_star)) = (h_star - hR)*sqrt(0.5*g*(1/h_star + 1/hR))
        double hs = 1.0;
        for (int it = 0; it < 40; it++) {
            double cL = sqrt((double)g * hL), cs = sqrt((double)g * hs);
            double fL = 2.0 * (cL - cs);
            double rt = sqrt(0.5 * (double)g * (1.0 / hs + 1.0 / (double)hR));
            double fR = (hs - (double)hR) * rt;
            double f = fL - fR;
            double df = -sqrt((double)g / hs) - rt +
                        (hs - (double)hR) * (0.25 * (double)g / (hs * hs * rt));
            hs -= f / df;
        }
        // Sample middle of constant star region just downstream of dam x = 128 + 3
        float h_sim = h_out[1u * nx + nx / 2u + 3u];
        CHECK(fabs((double)h_sim - hs) / hs < 2.0e-2);
        CHECK(sum_out[3] < 1.0e-5f); // Global volume conservation

        // Ritter wet-over-dry dam-break: dry right half hR = 0, exact h(x0, t) = (4/9)*hL
        // and leading dry-bed wave speed = 2*sqrt(g*hL)
        for (uint32_t i = 0u; i < n; i++) {
            h_in[i] = ((i % nx) < nx / 2u) ? hL : 0.0f;
            qx_in[i] = 0.0f;
            qy_in[i] = 0.0f;
        }
        pm.n_steps = 200u;
        CHECK(bm_cpu_hydro_swe2d_f32(h_in, qx_in, qy_in, zb, NULL, NULL, h_out, qx_out, qy_out, sum_out, &pm, NULL) == BM_OK);
        for (uint32_t i = 0u; i < n; i++) CHECK(h_out[i] >= 0.0f);
        double h_rit_x0 = (4.0 / 9.0) * (double)hL;
        CHECK(fabs((double)h_out[1u * nx + nx / 2u] - h_rit_x0) / h_rit_x0 < 3.0e-2);
        uint32_t front_i = nx / 2u;
        for (uint32_t i = nx / 2u; i < nx; i++) {
            if (h_out[1u * nx + i] > 1.0e-3f) front_i = i;
        }
        double x_front_ex = (double)(nx / 2u) + 2.0 * sqrt((double)g * (double)hL) * ((double)pm.n_steps * (double)dt);
        CHECK(fabs((double)front_i - x_front_ex) / (x_front_ex - (double)(nx / 2u)) < 1.5e-1);
        CHECK(sum_out[3] < 1.0e-5f);
    }

    // 1c. Ultra-Shallow Film (h = 1e-4 m) Semi-Implicit Manning Decay + Rainfall Conservation
    {
        const uint32_t nx = 16u, ny = 16u, n = nx * ny;
        float h_in[256], qx_in[256], qy_in[256], zb[256], h_out[256], qx_out[256], qy_out[256], sum_out[8];
        const float h0 = 1.0e-4f, u0 = 0.2f, nm = 0.03f, dt = 0.1f, g = 9.80665f;
        for (uint32_t i = 0u; i < n; i++) {
            h_in[i] = h0; qx_in[i] = h0 * u0; qy_in[i] = 0.0f; zb[i] = 0.0f;
        }
        bm_hydro_swe2d_params pm = bm_hydro_swe2d_params_default(nx, ny, 1u, 1.0f, 1.0f, dt);
        pm.manning_const = nm;
        pm.flags = BM_HYDRO_SWE2D_FLAG_PERIODIC;
        CHECK(bm_cpu_hydro_swe2d_f32(h_in, qx_in, qy_in, zb, NULL, NULL, h_out, qx_out, qy_out, sum_out, &pm, NULL) == BM_OK);
        double gam = ((double)dt * (double)g * (double)nm * (double)nm * (double)u0) / pow((double)h0, 4.0 / 3.0);
        double qx_exact = ((double)h0 * (double)u0) / (1.0 + gam);
        CHECK(fabs((double)qx_out[0] - qx_exact) / (qx_exact + 1.0e-12) < 1.0e-5);

        // Rainfall conservation + 1T == 10T parity
        pm.flags = 0u;
        pm.n_steps = 16u;
        pm.rain_const = 2.0e-4f;
        for (uint32_t i = 0u; i < n; i++) {
            h_in[i] = 0.3f + 0.05f * sinf((float)i * 0.2f);
            qx_in[i] = 0.02f; qy_in[i] = -0.01f;
            zb[i] = 0.1f * cosf((float)(i % nx) * 0.3f);
        }
        float h1[256], qx1[256], qy1[256], h10[256], qx10[256], qy10[256];
        pm.threads = 1u;
        CHECK(bm_cpu_hydro_swe2d_f32(h_in, qx_in, qy_in, zb, NULL, NULL, h1, qx1, qy1, sum_out, &pm, NULL) == BM_OK);
        CHECK(sum_out[3] < 1.0e-5f);
        pm.threads = 10u;
        CHECK(bm_cpu_hydro_swe2d_f32(h_in, qx_in, qy_in, zb, NULL, NULL, h10, qx10, qy10, NULL, &pm, NULL) == BM_OK);
        CHECK(max_abs_diff_f32(h1, h10, n) == 0.0);
        CHECK(max_abs_diff_f32(qx1, qx10, n) == 0.0);
    }
}

// ---------------------------------------------------------------------------
// Pillar 2 CPU Physics: Manning Normal-Depth Equilibrium, Belanger Hydraulic
// Jump, Froude/Celerity, Reach Mass Conservation, 1T == 10T
// ---------------------------------------------------------------------------

static void test_cpu_saint_venant(void)
{
    // 2a. Exact Analytical Manning Uniform Normal-Depth Equilibrium (trapezoidal)
    {
        const uint32_t B = 4u, N = 64u;
        float y_in[256], q_in[256], cfg[32], y_out[256], q_out[256], stats[32];
        const double g = 9.80665;
        for (uint32_t r = 0u; r < B; r++) {
            double bw = 4.0 + (double)r;
            double m = 0.5 * (double)r; // rectangular for r=0, trapezoidal for r>0
            double s0 = 0.001 + 0.0005 * (double)r;
            double nm = 0.025;
            double yn = 1.5;
            double area = (bw + m * yn) * yn;
            double perim = bw + 2.0 * yn * sqrt(1.0 + m * m);
            double rh = area / perim;
            double qn = (1.0 / nm) * area * pow(rh, 2.0 / 3.0) * sqrt(s0);
            float *cf = cfg + r * 8u;
            cf[0] = (float)bw; cf[1] = (float)m; cf[2] = (float)s0; cf[3] = (float)nm;
            cf[4] = (float)qn; cf[5] = (float)yn; cf[6] = 0.0f; cf[7] = (float)yn;
            for (uint32_t i = 0u; i < N; i++) {
                y_in[r * N + i] = (float)yn;
                q_in[r * N + i] = (float)qn;
            }
        }
        bm_hydro_saint_venant_params pm = bm_hydro_saint_venant_params_default(B, N, 64u, 5.0f, 0.25f);
        CHECK(bm_cpu_hydro_saint_venant_f32(y_in, q_in, cfg, NULL, NULL, NULL, NULL, y_out, q_out, stats, &pm, NULL) == BM_OK);
        CHECK(rel_l2_f32(y_out, y_in, B * N) < 1.0e-5);
        CHECK(rel_l2_f32(q_out, q_in, B * N) < 1.0e-5);
        // Verify exact wave celerity & Froude number on reach 0
        double bw0 = 4.0, yn0 = 1.5, a0 = bw0 * yn0;
        double c_ex = sqrt(g * a0 / bw0);
        double fr_ex = ((double)q_in[0] / a0) / c_ex;
        CHECK(fabs((double)stats[5] - c_ex) / c_ex < 1.0e-5);
        CHECK(fabs((double)stats[4] - fr_ex) / fr_ex < 1.0e-5);
    }

    // 2b. Exact Analytical Belanger Hydraulic Jump Sequent Depth Ratio
    {
        const uint32_t B = 1u, N = 128u;
        float y_in[128], q_in[128], cfg[8], y_out[128], q_out[128], stats[8];
        const double g = 9.80665, y1 = 0.5, fr1 = 3.0;
        const double u1 = fr1 * sqrt(g * y1), q1 = u1 * y1;
        const double y2_exact = 0.5 * y1 * (-1.0 + sqrt(1.0 + 8.0 * fr1 * fr1));
        cfg[0] = 1.0f; cfg[1] = 0.0f; cfg[2] = 0.0f; cfg[3] = 0.0f;
        cfg[4] = (float)q1; cfg[5] = (float)y2_exact; cfg[6] = 0.0f; cfg[7] = (float)y1;
        for (uint32_t i = 0u; i < N; i++) {
            y_in[i] = (i < N / 2u) ? (float)y1 : (float)y2_exact;
            q_in[i] = (float)q1;
        }
        bm_hydro_saint_venant_params pm = bm_hydro_saint_venant_params_default(B, N, 200u, 1.0f, 0.05f);
        pm.bc_mode = BM_HYDRO_SV_BC_SUPERCRITICAL;
        CHECK(bm_cpu_hydro_saint_venant_f32(y_in, q_in, cfg, NULL, NULL, NULL, NULL, y_out, q_out, stats, &pm, NULL) == BM_OK);
        // Check upstream supercritical depth and downstream subcritical sequent depth
        double y_up_sim = (double)y_out[16];
        double y_dn_sim = (double)y_out[N - 16u];
        double ratio_sim = y_dn_sim / y_up_sim;
        double ratio_ex = y2_exact / y1;
        CHECK(fabs(ratio_sim - ratio_ex) / ratio_ex < 1.0e-2);
    }

    // 2c. Closed-Wall Exact Mass Conservation + 1T == 10T Parity
    {
        const uint32_t B = 16u, N = 64u;
        float y_in[1024], q_in[1024], cfg[128], y1[1024], q1[1024], y10[1024], q10[1024], stats[128];
        for (uint32_t r = 0u; r < B; r++) {
            float *cf = cfg + r * 8u;
            cf[0] = 5.0f; cf[1] = 0.5f; cf[2] = 0.0f; cf[3] = 0.02f;
            cf[4] = 0.0f; cf[5] = 0.0f; cf[6] = 0.0f; cf[7] = 0.0f;
            for (uint32_t i = 0u; i < N; i++) {
                y_in[r * N + i] = 1.0f + 0.3f * expf(-((float)i - 32.0f) * ((float)i - 32.0f) * 0.02f);
                q_in[r * N + i] = 0.0f;
            }
        }
        bm_hydro_saint_venant_params pm = bm_hydro_saint_venant_params_default(B, N, 32u, 2.0f, 0.1f);
        pm.bc_mode = BM_HYDRO_SV_BC_WALL;
        pm.threads = 1u;
        CHECK(bm_cpu_hydro_saint_venant_f32(y_in, q_in, cfg, NULL, NULL, NULL, NULL, y1, q1, stats, &pm, NULL) == BM_OK);
        for (uint32_t r = 0u; r < B; r++) CHECK(stats[r * 8u + 6u] < 1.0e-5f);
        pm.threads = 10u;
        CHECK(bm_cpu_hydro_saint_venant_f32(y_in, q_in, cfg, NULL, NULL, NULL, NULL, y10, q10, NULL, &pm, NULL) == BM_OK);
        CHECK(max_abs_diff_f32(y1, y10, B * N) == 0.0);
        CHECK(max_abs_diff_f32(q1, q10, B * N) == 0.0);
    }
}

// ---------------------------------------------------------------------------
// Pillar 3 CPU Physics: Hydrostatic Capillary Equilibrium, Celia Global
// Moisture Conservation, Bounds, Philip sqrt(t) Sorptivity, Saturated Darcy
// ---------------------------------------------------------------------------

static void test_cpu_richards(void)
{
    // 3a. Exact Hydrostatic Capillary Equilibrium (psi(z) + z = const => 0 flux)
    {
        const uint32_t B = 2u, N = 32u;
        const float dz = 0.05f, H0 = -0.2f;
        float psi_in[64], cfg[16], psi_out[64], th_out[64], bal[16];
        for (uint32_t c = 0u; c < B; c++) {
            float *cf = cfg + c * 8u;
            cf[0] = 0.08f; cf[1] = 0.43f; cf[2] = 3.6f; cf[3] = 1.56f; cf[4] = 2.89e-5f;
            cf[5] = H0 - (float)N * dz; // top outer face z = N*dz
            cf[6] = H0;                 // bottom outer face z = 0
            cf[7] = 0.0f;
            for (uint32_t k = 0u; k < N; k++) {
                float zk = ((float)k + 0.5f) * dz;
                psi_in[c * N + k] = H0 - zk;
            }
        }
        bm_hydro_richards_params pm = bm_hydro_richards_params_default(B, N, 20u, dz, 30.0f);
        pm.top_bc = BM_HYDRO_RICHARDS_TOP_DIRICHLET;
        pm.bot_bc = BM_HYDRO_RICHARDS_BOT_DIRICHLET;
        CHECK(bm_cpu_hydro_richards_f32(psi_in, cfg, NULL, psi_out, th_out, bal, &pm, NULL) == BM_OK);
        CHECK(max_abs_diff_f32(psi_out, psi_in, B * N) < 1.0e-6);
        CHECK(fabsf(bal[2]) < 1.0e-6f);
        CHECK(fabsf(bal[3]) < 1.0e-6f);
    }

    // 3b. Celia Global Moisture Conservation + Bounds + Root Uptake + Philip sqrt(t)
    {
        const uint32_t B = 4u, N = 64u;
        const float dz = 0.02f, dt = 20.0f;
        float psi_in[256], cfg[32], root_in[256], psi_out[256], th_out[256], bal[32];
        for (uint32_t c = 0u; c < B; c++) {
            float *cf = cfg + c * 8u;
            cf[0] = 0.078f; cf[1] = 0.43f; cf[2] = 3.6f; cf[3] = 1.56f; cf[4] = 2.89e-5f;
            cf[5] = -0.02f; cf[6] = -1.5f; cf[7] = 1.0e-5f;
            for (uint32_t k = 0u; k < N; k++) {
                psi_in[c * N + k] = -1.5f;
                root_in[c * N + k] = (k >= N / 2u) ? 2.0e-7f : 0.0f;
            }
        }
        bm_hydro_richards_params pm = bm_hydro_richards_params_default(B, N, 32u, dz, dt);
        pm.max_picard = 16u;
        pm.tol = 1.0e-6f;
        pm.top_bc = BM_HYDRO_RICHARDS_TOP_DIRICHLET;
        pm.bot_bc = BM_HYDRO_RICHARDS_BOT_FREE_DRAINAGE;
        CHECK(bm_cpu_hydro_richards_f32(psi_in, cfg, root_in, psi_out, th_out, bal, &pm, NULL) == BM_OK);
        for (uint32_t c = 0u; c < B; c++) {
            CHECK(bal[c * 8u + 6u] < 1.0e-5f);
            for (uint32_t k = 0u; k < N; k++) {
                float tv = th_out[c * N + k];
                CHECK(tv >= 0.078f - 1.0e-6f && tv <= 0.43f + 1.0e-6f);
            }
        }

        // Philip short-time infiltration sorptivity scaling I(t) ~ S * sqrt(t)
        // Run T1 = 10 steps and T2 = 40 steps (4x time => ~2x cumulative infiltration!)
        float bal1[8], bal4[8];
        pm.n_cols = 1u;
        pm.n_steps = 10u;
        pm.dt = 10.0f;
        CHECK(bm_cpu_hydro_richards_f32(psi_in, cfg, NULL, psi_out, th_out, bal1, &pm, NULL) == BM_OK);
        pm.n_steps = 40u;
        CHECK(bm_cpu_hydro_richards_f32(psi_in, cfg, NULL, psi_out, th_out, bal4, &pm, NULL) == BM_OK);
        double ratio_i = (double)bal4[2] / (double)bal1[2];
        CHECK(ratio_i > 1.75 && ratio_i < 2.25); // sqrt(4) = 2.0 (plus small gravity term A*t)
    }

    // 3c. Saturated Constant-Flux Darcy Limit
    {
        const uint32_t N = 32u;
        const float dz = 0.05f, L = (float)N * dz, ks = 1.5e-4f;
        const float psi_bot = 0.5f, psi_top = 1.3f;
        float psi_in[32], cfg[8], psi_out[32], th_out[32], bal[8];
        cfg[0] = 0.05f; cfg[1] = 0.40f; cfg[2] = 2.0f; cfg[3] = 2.0f; cfg[4] = ks;
        cfg[5] = psi_top; cfg[6] = psi_bot; cfg[7] = 0.0f;
        for (uint32_t k = 0u; k < N; k++) {
            float zk = ((float)k + 0.5f) * dz;
            psi_in[k] = psi_bot + (psi_top - psi_bot) * (zk / L);
        }
        bm_hydro_richards_params pm = bm_hydro_richards_params_default(1u, N, 10u, dz, 10.0f);
        pm.top_bc = BM_HYDRO_RICHARDS_TOP_DIRICHLET;
        pm.bot_bc = BM_HYDRO_RICHARDS_BOT_DIRICHLET;
        CHECK(bm_cpu_hydro_richards_f32(psi_in, cfg, NULL, psi_out, th_out, bal, &pm, NULL) == BM_OK);
        CHECK(max_abs_diff_f32(psi_out, psi_in, N) < 1.0e-5);
        double q_exact = (double)ks * (((double)psi_top - (double)psi_bot) / (double)L + 1.0);
        double infil_exact = q_exact * 100.0;
        CHECK(fabs((double)bal[2] - infil_exact) / infil_exact < 1.0e-5);
        CHECK(fabs((double)bal[3] - infil_exact) / infil_exact < 1.0e-5);
    }
}

// ---------------------------------------------------------------------------
// Pillar 4 CPU Physics: Dupuit-Forchheimer Unconfined Parabola, Thiem Radial
// Drawdown, Theis Transient Well Function W(u), River Leakage, PCG & RB-SOR
// ---------------------------------------------------------------------------

static void test_cpu_aquifer(void)
{
    // 4a. Exact Analytical Dupuit-Forchheimer Unconfined Parabolic Free Surface
    // h^2(x) = h1^2 - (h1^2 - h2^2) * x / L (to < 1e-5!)
    {
        const uint32_t nx = 33u, ny = 8u, n = nx * ny;
        float h_init[264], k_in[264], bc[264], h_out[264], qx[264], qy[264], sum_o[8];
        const double h1 = 10.0, h2 = 4.0;
        for (uint32_t j = 0u; j < ny; j++) {
            for (uint32_t i = 0u; i < nx; i++) {
                uint32_t idx = j * nx + i;
                k_in[idx] = 1.0e-3f;
                bc[idx] = (i == 0u || i + 1u == nx) ? 1.0f : 0.0f;
                double frac = (double)i / (double)(nx - 1u);
                h_init[idx] = (float)(h1 + (h2 - h1) * frac);
            }
        }
        bm_hydro_aquifer_params pm = bm_hydro_aquifer_params_default(nx, ny, 256u, 10.0f, 10.0f, 0.0f);
        pm.flags = BM_HYDRO_AQUIFER_FLAG_UNCONFINED | BM_HYDRO_AQUIFER_FLAG_STEADY;
        pm.n_picard = 16u;
        pm.tol = 1.0e-7f;
        CHECK(bm_cpu_hydro_aquifer_f32(h_init, k_in, NULL, NULL, bc, NULL, NULL, h_out, qx, qy, sum_o, &pm, NULL) == BM_OK);
        double ref[264];
        for (uint32_t j = 0u; j < ny; j++) {
            for (uint32_t i = 0u; i < nx; i++) {
                double frac = (double)i / (double)(nx - 1u);
                ref[j * nx + i] = sqrt(h1 * h1 - (h1 * h1 - h2 * h2) * frac);
            }
        }
        CHECK(rel_l2_f32_vs_f64(h_out, ref, n) < 1.0e-5);
        CHECK(sum_o[5] < 1.0e-5f); // Discrete global mass-budget residual
    }

    // 4b. Exact Analytical Thiem Steady-State Radial Well Drawdown (to < 1e-2)
    {
        const uint32_t nx = 65u, ny = 65u, n = nx * ny;
        float *h_init = (float *)calloc(n, 4u);
        float *t_in = (float *)calloc(n, 4u);
        float *w_in = (float *)calloc(n, 4u);
        float *bc = (float *)calloc(n, 4u);
        float *h_out = (float *)calloc(n, 4u);
        float sum_o[8];
        const double dx = 10.0, T_val = 0.01, Q_pump = 0.05, H_ref = 50.0, R_ref = 320.0;
        const uint32_t cx = nx / 2u, cy = ny / 2u;
        for (uint32_t j = 0u; j < ny; j++) {
            for (uint32_t i = 0u; i < nx; i++) {
                uint32_t idx = j * nx + i;
                t_in[idx] = (float)T_val;
                double r = hypot(((double)i - (double)cx) * dx, ((double)j - (double)cy) * dx);
                int is_edge = (i == 0u || i + 1u == nx || j == 0u || j + 1u == ny);
                bc[idx] = is_edge ? 1.0f : 0.0f;
                h_init[idx] = is_edge
                                  ? (float)(H_ref + (Q_pump / (2.0 * M_PI * T_val)) * log(r / R_ref))
                                  : (float)H_ref;
            }
        }
        w_in[cy * nx + cx] = (float)(-Q_pump / (dx * dx));
        bm_hydro_aquifer_params pm = bm_hydro_aquifer_params_default(nx, ny, 400u, (float)dx, (float)dx, 0.0f);
        pm.flags = BM_HYDRO_AQUIFER_FLAG_STEADY;
        pm.tol = 1.0e-7f;
        CHECK(bm_cpu_hydro_aquifer_f32(h_init, t_in, NULL, w_in, bc, NULL, NULL, h_out, NULL, NULL, sum_o, &pm, NULL) == BM_OK);
        CHECK(sum_o[5] < 1.0e-5f);
        // Check h(r2) - h(r1) = (Q / (2*pi*T)) * ln(r2 / r1) at r1 = 80m, r2 = 200m
        double h_r1 = (double)h_out[cy * nx + cx + 8u];
        double h_r2 = (double)h_out[cy * nx + cx + 20u];
        double diff_sim = h_r2 - h_r1;
        double diff_ex = (Q_pump / (2.0 * M_PI * T_val)) * log(200.0 / 80.0);
        CHECK(fabs(diff_sim - diff_ex) / diff_ex < 1.0e-2);

        // Verify RB-SOR mode also agrees cleanly with PCG on a transient + river-leakage problem
        float *h_sor = (float *)calloc(n, 4u);
        float *rc = (float *)calloc(n, 4u);
        float *rs = (float *)calloc(n, 4u);
        for (uint32_t i = 0u; i < n; i++) {
            rc[i] = ((i % nx) == 10u) ? 1.0e-5f : 0.0f;
            rs[i] = 48.0f;
        }
        bm_hydro_aquifer_params pt = bm_hydro_aquifer_params_default(nx, ny, 256u, (float)dx, (float)dx, 1000.0f);
        pt.storage_s = 1.0e-3f;
        pt.n_steps = 4u;
        CHECK(bm_cpu_hydro_aquifer_f32(h_init, t_in, NULL, w_in, bc, rc, rs, h_out, NULL, NULL, NULL, &pt, NULL) == BM_OK);
        pt.flags = BM_HYDRO_AQUIFER_FLAG_RB_SOR;
        pt.n_iters = 256u;
        CHECK(bm_cpu_hydro_aquifer_f32(h_init, t_in, NULL, w_in, bc, rc, rs, h_sor, NULL, NULL, NULL, &pt, NULL) == BM_OK);
        CHECK(rel_l2_f32(h_out, h_sor, n) < 1.0e-4);

        free(h_init); free(t_in); free(w_in); free(bc); free(h_out); free(h_sor); free(rc); free(rs);
    }

    // 4c. Exact Analytical Theis Transient Well-Function W(u) Drawdown Parity
    {
        const uint32_t nx = 65u, ny = 65u, n = nx * ny;
        float *h_init = (float *)calloc(n, 4u);
        float *t_in = (float *)calloc(n, 4u);
        float *w_in = (float *)calloc(n, 4u);
        float *bc = (float *)calloc(n, 4u);
        float *h_out = (float *)calloc(n, 4u);
        const double dx = 20.0, T_val = 0.01, S_val = 1.0e-3, Q_pump = 0.02, H0 = 100.0;
        const double dt = 100.0;
        const uint32_t n_steps = 20u; // total t = 2000 s (u_bnd = 5.12 -> W(u_bnd) < 0.001)
        const uint32_t cx = nx / 2u, cy = ny / 2u;
        for (uint32_t j = 0u; j < ny; j++) {
            for (uint32_t i = 0u; i < nx; i++) {
                uint32_t idx = j * nx + i;
                t_in[idx] = (float)T_val;
                h_init[idx] = (float)H0;
                bc[idx] = (i == 0u || i + 1u == nx || j == 0u || j + 1u == ny) ? 1.0f : 0.0f;
            }
        }
        w_in[cy * nx + cx] = (float)(-Q_pump / (dx * dx));
        bm_hydro_aquifer_params pm = bm_hydro_aquifer_params_default(nx, ny, 200u, (float)dx, (float)dx, (float)dt);
        pm.storage_s = (float)S_val;
        pm.n_steps = n_steps;
        pm.tol = 1.0e-7f;
        CHECK(bm_cpu_hydro_aquifer_f32(h_init, t_in, NULL, w_in, bc, NULL, NULL, h_out, NULL, NULL, NULL, &pm, NULL) == BM_OK);
        double t_tot = dt * (double)n_steps;
        // Check drawdown at r = 100 m (5 cells from well) and r = 160 m (8 cells)
        double r_obs = 5.0 * dx;
        double u_obs = (r_obs * r_obs * S_val) / (4.0 * T_val * t_tot);
        double dd_theis = (Q_pump / (4.0 * M_PI * T_val)) * theis_well_fn(u_obs);
        double dd_sim = H0 - (double)h_out[cy * nx + cx + 5u];
        CHECK(fabs(dd_sim - dd_theis) / dd_theis < 5.0e-2);
        free(h_init); free(t_in); free(w_in); free(bc); free(h_out);
    }
}

// ---------------------------------------------------------------------------
// Pillar 5 CPU Physics: SCS-CN Formula, Linear Reservoir Exponential Recession,
// Nash Cascade Peak Time, Muskingum-Cunge Volume Conservation, Snowpack Balance
// ---------------------------------------------------------------------------

static void test_cpu_runoff(void)
{
    // 5a. Exact SCS Curve-Number Analytical Runoff Formula (< 1e-6) + Snowpack Closure
    {
        const uint32_t B = 4u, Nt = 16u;
        float precip[64], temp[64], cfg[64], q_out[64], ro_out[64], swe_out[64], stats[32];
        memset(cfg, 0, sizeof cfg);
        for (uint32_t b = 0u; b < B; b++) {
            float cn = 60.0f + 10.0f * (float)b; // 60, 70, 80, 90
            float *cf = cfg + b * 16u;
            cf[0] = cn; cf[1] = 0.2f; cf[2] = 0.0f; cf[3] = 0.0f; cf[4] = 2.0f;
            cf[5] = 10.0f; // initial SWE = 10 mm
            cf[6] = 0.0f; cf[7] = 1.0f; cf[8] = 1.0f; cf[10] = 0.0f; cf[14] = 254.0f;
            for (uint32_t t = 0u; t < Nt; t++) {
                precip[b * Nt + t] = (t < 4u) ? 5.0f : (t < 10u ? 12.0f : 0.0f);
                temp[b * Nt + t] = (t < 4u) ? -3.0f : 8.0f; // snows t=0..3, melts t=4..
            }
        }
        bm_hydro_runoff_params pm = bm_hydro_runoff_params_default(B, Nt, 1.0f);
        CHECK(bm_cpu_hydro_runoff_f32(precip, temp, cfg, q_out, ro_out, swe_out, stats, &pm, NULL) == BM_OK);
        for (uint32_t b = 0u; b < B; b++) {
            // All 10 mm init SWE + 20 mm snowfall = 30 mm melts at 16 mm/hr -> fully melted!
            double p_eff = 10.0 + 4.0 * 5.0 + 6.0 * 12.0; // = 102 mm
            double cn = 60.0 + 10.0 * (double)b;
            double smax = 254.0 * (100.0 / cn - 1.0);
            double ia = 0.2 * smax;
            double q_ex = p_eff > ia ? ((p_eff - ia) * (p_eff - ia)) / (p_eff - ia + smax) : 0.0;
            CHECK(fabs((double)stats[b * 8u + 3u] - q_ex) / (q_ex + 1.0e-12) < 1.0e-6);
            CHECK(stats[b * 8u + 7u] < 1.0e-5f); // Snowpack water-balance closure
        }
    }

    // 5b. Exact Linear Reservoir Analytical Exponential Recession Q(t) = Q0*exp(-t/K) (< 1e-5)
    {
        const uint32_t B = 8u, Nt = 64u;
        float precip[512], temp[512], cfg[128], q_out[512];
        memset(precip, 0, sizeof precip);
        memset(temp, 0, sizeof temp);
        memset(cfg, 0, sizeof cfg);
        const float dt = 0.5f, k_res = 8.0f, s0 = 40.0f;
        for (uint32_t b = 0u; b < B; b++) {
            float *cf = cfg + b * 16u;
            cf[0] = 100.0f; cf[6] = k_res; cf[7] = 1.0f; cf[8] = 1.0f; cf[9] = s0;
        }
        bm_hydro_runoff_params pm = bm_hydro_runoff_params_default(B, Nt, dt);
        pm.flags = BM_HYDRO_RUNOFF_FLAG_INST_RES;
        CHECK(bm_cpu_hydro_runoff_f32(precip, temp, cfg, q_out, NULL, NULL, NULL, &pm, NULL) == BM_OK);
        double q0 = (double)s0 / (double)k_res;
        for (uint32_t t = 0u; t < Nt; t++) {
            double tt = (double)(t + 1u) * (double)dt;
            double q_ex = q0 * exp(-tt / (double)k_res);
            CHECK(fabs((double)q_out[t] - q_ex) / (q_ex + 1.0e-12) < 1.0e-5);
            // Also verify 4-wide NEON vector parity across all 8 basins
            CHECK(fabs((double)q_out[5u * Nt + t] - q_ex) / (q_ex + 1.0e-12) < 1.0e-5);
        }
    }

    // 5c. Exact Nash Cascade Peak Time t_p = (N - 1) * K
    {
        const uint32_t Nt = 600u;
        const float dt = 0.05f, k_res = 4.0f;
        const uint32_t N_nash = 4u; // expected t_p = 3 * 4 = 12.0 hr (step ~240)
        float precip[600], temp[600], cfg[16], q_out[600], stats[8];
        memset(precip, 0, sizeof precip);
        memset(temp, 0, sizeof temp);
        memset(cfg, 0, sizeof cfg);
        precip[0] = 20.0f; // impulse at t = 0
        for (uint32_t t = 0u; t < Nt; t++) temp[t] = 10.0f;
        cfg[0] = 100.0f; cfg[6] = k_res; cfg[7] = (float)N_nash; cfg[8] = 1.0f;
        bm_hydro_runoff_params pm = bm_hydro_runoff_params_default(1u, Nt, dt);
        pm.flags = BM_HYDRO_RUNOFF_FLAG_INST_RES;
        CHECK(bm_cpu_hydro_runoff_f32(precip, temp, cfg, q_out, NULL, NULL, stats, &pm, NULL) == BM_OK);
        double tp_sim = ((double)stats[6] + 1.0) * (double)dt;
        double tp_ex = (double)(N_nash - 1u) * (double)k_res;
        CHECK(fabs(tp_sim - tp_ex) <= 0.15);
    }

    // 5d. Muskingum-Cunge Hydrograph Volume Conservation (< 1e-5) + Non-Negativity
    {
        const uint32_t B = 8u, Nt = 512u;
        float precip[4096], temp[4096], cfg[128], q_out[4096];
        memset(cfg, 0, sizeof cfg);
        double in_vol[8];
        for (uint32_t b = 0u; b < B; b++) {
            float *cf = cfg + b * 16u;
            cf[0] = 100.0f; // CN=100 impervious
            cf[6] = 0.0f;   // bypass soil reservoir
            cf[10] = 2.5f + 0.5f * (float)b; // mc_k
            cf[11] = 0.2f;                    // mc_x
            in_vol[b] = 0.0;
            for (uint32_t t = 0u; t < Nt; t++) {
                float p_val = (t >= 10u && t < 30u)
                                  ? 10.0f * sinf((float)(t - 10u) * 3.14159265f / 20.0f)
                                  : 0.0f;
                precip[b * Nt + t] = p_val;
                temp[b * Nt + t] = 15.0f;
                in_vol[b] += (double)p_val;
            }
        }
        bm_hydro_runoff_params pm = bm_hydro_runoff_params_default(B, Nt, 0.5f);
        CHECK(bm_cpu_hydro_runoff_f32(precip, temp, cfg, q_out, NULL, NULL, NULL, &pm, NULL) == BM_OK);
        for (uint32_t b = 0u; b < B; b++) {
            double out_vol = 0.0;
            for (uint32_t t = 0u; t < Nt; t++) {
                CHECK(q_out[b * Nt + t] >= -1.0e-7f);
                out_vol += (double)q_out[b * Nt + t] * 0.5;
            }
            CHECK(fabs(out_vol - in_vol[b]) / in_vol[b] < 1.0e-5);
        }
        // Also test Todini mass-conservative variable-parameter Muskingum-Cunge
        for (uint32_t b = 0u; b < B; b++) cfg[b * 16u + 15u] = 10.0f;
        pm.flags = BM_HYDRO_RUNOFF_FLAG_VAR_MC;
        CHECK(bm_cpu_hydro_runoff_f32(precip, temp, cfg, q_out, NULL, NULL, NULL, &pm, NULL) == BM_OK);
        for (uint32_t b = 0u; b < B; b++) {
            double out_vol = 0.0;
            for (uint32_t t = 0u; t < Nt; t++) {
                CHECK(q_out[b * Nt + t] >= -1.0e-7f);
                out_vol += (double)q_out[b * Nt + t] * 0.5;
            }
            CHECK(fabs(out_vol - in_vol[b]) / in_vol[b] < 5.0e-3);
        }
    }
}

// ---------------------------------------------------------------------------
// Pillar 6 CPU Physics: 2D Gaussian Plume Variance Growth & Peak Attenuation,
// Solute Mass Conservation & Maximum Principle, Bit-Exact Shields Critical
// Threshold, Exner Bed-Volume Conservation
// ---------------------------------------------------------------------------

static void test_cpu_sediment(void)
{
    // 6a. Exact 2D Gaussian Advection-Dispersion Variance Growth + Peak Attenuation
    //     + Solute Mass Conservation + Maximum Principle + Bit-Exact Shields Threshold
    {
        const uint32_t nx = 64u, ny = 64u, n = nx * ny;
        float *hi = (float *)malloc(n * 4u);
        float *ui = (float *)malloc(n * 4u);
        float *vi = (float *)malloc(n * 4u);
        float *ci = (float *)malloc(n * 4u);
        float *zi = (float *)malloc(n * 4u);
        float *co = (float *)malloc(n * 4u);
        float *zo = (float *)malloc(n * 4u);
        float *qbx = (float *)malloc(n * 4u);
        float *qby = (float *)malloc(n * 4u);
        float sum_o[8];

        const double dx = 1.0, dy = 1.0, dt = 0.05;
        const double u0 = 0.4, dL = 0.6, dT = 0.25, sig0 = 4.0;
        const double x0 = 24.0, y0 = 32.0;
        for (uint32_t j = 0u; j < ny; j++) {
            for (uint32_t i = 0u; i < nx; i++) {
                uint32_t idx = j * nx + i;
                hi[idx] = 2.0f;
                ui[idx] = (float)u0;
                vi[idx] = 0.0f;
                double rx = ((double)i - x0) * dx, ry = ((double)j - y0) * dy;
                ci[idx] = (float)exp(-0.5 * (rx * rx + ry * ry) / (sig0 * sig0));
                zi[idx] = 0.5f + 0.1f * sinf((float)i * 0.2f);
            }
        }
        // Check Shields parameter at u0 = 0.4, h = 2, n = 0.02, d50 = 0.002:
        // theta_s = (0.0004 * 0.16) / (1.65 * 0.002 * 1.26) = 0.0154 < 0.047!
        bm_hydro_sediment_params pm = bm_hydro_sediment_params_default(nx, ny, 80u, (float)dx, (float)dy, (float)dt);
        pm.d_long = (float)dL;
        pm.d_trans = (float)dT;
        pm.manning_n = 0.02f;
        pm.d50 = 2.0e-3f;
        pm.theta_crit = 0.047f;
        CHECK(bm_cpu_hydro_sediment_f32(hi, ui, vi, ci, zi, co, zo, qbx, qby, sum_o, &pm, NULL) == BM_OK);

        // Bit-exact Shields threshold: qb == 0.0f and zb == zi bit-for-bit!
        uint32_t bed_mism = 0u, qb_nz = 0u;
        for (uint32_t i = 0u; i < n; i++) {
            if (qbx[i] != 0.0f || qby[i] != 0.0f) qb_nz++;
            if (zo[i] != zi[i]) bed_mism++;
            CHECK(co[i] >= -1.0e-6f && co[i] <= 1.0f + 1.0e-6f); // Maximum principle
        }
        CHECK(qb_nz == 0u);
        CHECK(bed_mism == 0u);
        CHECK(sum_o[2] < 1.0e-5f); // Solute mass conservation

        // Verify analytical 2D Gaussian variance growth & peak attenuation (< 1e-2 / < 1e-3)
        double t_tot = dt * 80.0;
        double m0 = 0.0, mx = 0.0, my = 0.0, cpk = 0.0;
        for (uint32_t j = 0u; j < ny; j++) {
            for (uint32_t i = 0u; i < nx; i++) {
                double cv = (double)co[j * nx + i];
                m0 += cv; mx += cv * (double)i * dx; my += cv * (double)j * dy;
                if (cv > cpk) cpk = cv;
            }
        }
        double cx = mx / m0, cy = my / m0;
        double var_x = 0.0, var_y = 0.0;
        for (uint32_t j = 0u; j < ny; j++) {
            for (uint32_t i = 0u; i < nx; i++) {
                double cv = (double)co[j * nx + i];
                double rx = (double)i * dx - cx, ry = (double)j * dy - cy;
                var_x += cv * rx * rx; var_y += cv * ry * ry;
            }
        }
        var_x /= m0; var_y /= m0;
        double var_x_ex = sig0 * sig0 + 2.0 * dL * t_tot;
        double var_y_ex = sig0 * sig0 + 2.0 * dT * t_tot;
        double pk_ex = (sig0 * sig0) / sqrt(var_x_ex * var_y_ex);
        CHECK(fabs(cx - (x0 + u0 * t_tot)) < 0.05);
        CHECK(fabs(var_x - var_x_ex) / var_x_ex < 2.0e-2);
        CHECK(fabs(var_y - var_y_ex) / var_y_ex < 2.0e-2);
        CHECK(fabs(cpk - pk_ex) / pk_ex < 2.0e-2);

        // 6b. Above-threshold Meyer-Peter-Muller & Exner Bed-Volume Conservation
        for (uint32_t j = 0u; j < ny; j++) {
            for (uint32_t i = 0u; i < nx; i++) {
                uint32_t idx = j * nx + i;
                // Spatially varying strong velocity -> active erosion & deposition
                ui[idx] = 2.0f + 0.6f * sinf((float)i * 0.25f);
                vi[idx] = 0.3f * cosf((float)j * 0.25f);
            }
        }
        pm.manning_n = 0.035f;
        pm.d50 = 1.0e-3f;
        pm.beta_slope = 0.5f;
        pm.n_steps = 32u;
        pm.dt = 0.02f;
        CHECK(bm_cpu_hydro_sediment_f32(hi, ui, vi, ci, zi, co, zo, qbx, qby, sum_o, &pm, NULL) == BM_OK);
        CHECK(sum_o[7] > 0.0f);       // Active bedload transport qb_max > 0
        CHECK(sum_o[5] < 1.0e-5f);    // Exact Exner total bed-volume conservation
        CHECK(max_abs_diff_f32(zo, zi, n) > 1.0e-5); // Bed actually evolved

        free(hi); free(ui); free(vi); free(ci); free(zi); free(co); free(zo); free(qbx); free(qby);
    }
}

// ---------------------------------------------------------------------------
// 4-Thread CPU Concurrency Stress (TSan Clean)
// ---------------------------------------------------------------------------

static void *cpu_stress_worker(void *arg)
{
    uint32_t tid = *(uint32_t *)arg;
    // Exercise SWE2D + Saint-Venant + Richards + Aquifer + Runoff + Sediment concurrently
    float a[64], b[64], c[64], d[64], o1[64], o2[64], o3[64];
    for (int i = 0; i < 64; i++) {
        a[i] = 1.0f + 0.01f * (float)tid;
        b[i] = 0.05f;
        c[i] = 0.0f;
        d[i] = 0.1f * sinf((float)i * 0.3f);
    }
    bm_hydro_swe2d_params sw = bm_hydro_swe2d_params_default(8u, 8u, 4u, 1.0f, 1.0f, 0.02f);
    sw.threads = 1u;
    CHECK(bm_cpu_hydro_swe2d_f32(a, b, c, d, NULL, NULL, o1, o2, o3, NULL, &sw, NULL) == BM_OK);

    float cfg_r[32];
    for (int r = 0; r < 4; r++) {
        float *cf = cfg_r + r * 8;
        cf[0] = 0.08f; cf[1] = 0.43f; cf[2] = 3.6f; cf[3] = 1.56f;
        cf[4] = 2.89e-5f; cf[5] = -0.1f; cf[6] = -1.0f; cf[7] = 0.0f;
    }
    for (int i = 0; i < 64; i++) a[i] = -1.0f;
    bm_hydro_richards_params rp = bm_hydro_richards_params_default(4u, 16u, 4u, 0.05f, 10.0f);
    rp.threads = 1u;
    CHECK(bm_cpu_hydro_richards_f32(a, cfg_r, NULL, o1, o2, NULL, &rp, NULL) == BM_OK);

    float rcfg[64];
    memset(rcfg, 0, sizeof rcfg);
    for (int r = 0; r < 4; r++) {
        rcfg[r * 16 + 0] = 75.0f; rcfg[r * 16 + 1] = 0.2f; rcfg[r * 16 + 6] = 4.0f;
        rcfg[r * 16 + 7] = 1.0f; rcfg[r * 16 + 8] = 1.0f; rcfg[r * 16 + 10] = 2.0f; rcfg[r * 16 + 11] = 0.2f;
    }
    for (int i = 0; i < 64; i++) { a[i] = 5.0f; b[i] = 12.0f; }
    bm_hydro_runoff_params runp = bm_hydro_runoff_params_default(4u, 16u, 1.0f);
    runp.threads = 1u;
    CHECK(bm_cpu_hydro_runoff_f32(a, b, rcfg, o1, NULL, NULL, NULL, &runp, NULL) == BM_OK);
    return NULL;
}

static void test_cpu_concurrency(void)
{
    pthread_t th[4];
    uint32_t ids[4] = {0u, 1u, 2u, 3u};
    for (int i = 0; i < 4; i++) pthread_create(&th[i], NULL, cpu_stress_worker, &ids[i]);
    for (int i = 0; i < 4; i++) pthread_join(th[i], NULL);
}


// ---------------------------------------------------------------------------
// Pure-Double Reference Parity (< 1e-5) & 1T == 10T CPU Parity (All 6 Pillars)
// ---------------------------------------------------------------------------

static void vgm_eval_f64(double psi, double thr, double ths, double alp,
                         double nvg, double mvg, double ksat,
                         double *th, double *cap, double *kv)
{
    if (psi >= 0.0) { *th = ths; *cap = 0.0; *kv = ksat; return; }
    double a = alp * (-psi);
    double u = pow(a, nvg);
    double opu = 1.0 + u;
    double se = pow(opu, -mvg);
    double c = (ths - thr) * alp * (nvg - 1.0) * se * pow(a, nvg - 1.0) / opu;
    double br = 1.0 - pow(u / opu, mvg);
    double kr = sqrt(se) * br * br;
    *th = thr + (ths - thr) * se;
    *cap = c;
    *kv = ksat * kr;
}

static void swe_flux_f64(double hL, double uL, double vL,
                         double hR, double uR, double vR, double g,
                         double *fh, double *fq, double *ft)
{
    if (hL <= 0.0 && hR <= 0.0) { *fh = 0.0; *fq = 0.0; *ft = 0.0; return; }
    double cL = hL > 0.0 ? sqrt(g * hL) : 0.0;
    double cR = hR > 0.0 ? sqrt(g * hR) : 0.0;
    double qL = hL * uL, qR = hR * uR;
    double fl = qL * uL + 0.5 * g * hL * hL;
    double fr = qR * uR + 0.5 * g * hR * hR;
    double sL, sR;
    if (hL <= 0.0) { sL = uR - 2.0 * cR; sR = uR + cR; }
    else if (hR <= 0.0) { sL = uL - cL; sR = uL + 2.0 * cL; }
    else {
        double us = 0.5 * (uL + uR) + cL - cR;
        double cs = 0.5 * (cL + cR) + 0.25 * (uL - uR);
        sL = fmin(uL - cL, us - cs);
        sR = fmax(uR + cR, us + cs);
    }
    if (sL >= 0.0) { *fh = qL; *fq = fl; }
    else if (sR <= 0.0) { *fh = qR; *fq = fr; }
    else {
        double ds = sR - sL;
        *fh = (sR * qL - sL * qR + sL * sR * (hR - hL)) / ds;
        *fq = (sR * fl - sL * fr + sL * sR * (qR - qL)) / ds;
    }
    *ft = (*fh >= 0.0) ? (*fh * vL) : (*fh * vR);
}

static void sv_flux_f64(double yL, double uL, double bL,
                        double yR, double uR, double bR,
                        double m, double g, double *fa, double *fq)
{
    if (yL <= 0.0 && yR <= 0.0) { *fa = 0.0; *fq = 0.0; return; }
    double aL = (bL + m * yL) * yL, aR = (bR + m * yR) * yR;
    double qL = aL * uL, qR = aR * uR;
    double cL = yL > 0.0 ? sqrt((g * aL) / (bL + 2.0 * m * yL)) : 0.0;
    double cR = yR > 0.0 ? sqrt((g * aR) / (bR + 2.0 * m * yR)) : 0.0;
    double fl = qL * uL + g * yL * yL * (0.5 * bL + (1.0 / 3.0) * m * yL);
    double fr = qR * uR + g * yR * yR * (0.5 * bR + (1.0 / 3.0) * m * yR);
    double sL, sR;
    if (yL <= 0.0) { sL = uR - 2.0 * cR; sR = uR + cR; }
    else if (yR <= 0.0) { sL = uL - cL; sR = uL + 2.0 * cL; }
    else {
        double us = 0.5 * (uL + uR) + cL - cR;
        double cs = 0.5 * (cL + cR) + 0.25 * (uL - uR);
        sL = fmin(uL - cL, us - cs);
        sR = fmax(uR + cR, us + cs);
    }
    if (sL >= 0.0) { *fa = qL; *fq = fl; }
    else if (sR <= 0.0) { *fa = qR; *fq = fr; }
    else {
        double ds = sR - sL;
        *fa = (sR * qL - sL * qR + sL * sR * (aR - aL)) / ds;
        *fq = (sR * fl - sL * fr + sL * sR * (qR - qL)) / ds;
    }
}

static inline double minmod_f64(double a, double b)
{
    if (a * b <= 0.0) return 0.0;
    return fabs(a) < fabs(b) ? a : b;
}

static void test_cpu_double_parity_and_1t_10t(void)
{
    // 1. SWE2D pure-double parity + 1T == 10T
    {
        const uint32_t nx = 16u, ny = 16u, n = nx * ny, steps = 6u;
        const double dx = 2.0, dy = 2.0, dt = 0.05, g = 9.80665, hd = 1e-4, nm = 0.025, rain = 1e-4;
        float hi[256], qxi[256], qyi[256], zbi[256];
        float h1[256], qx1[256], qy1[256], h10[256], qx10[256], qy10[256];
        double hd0[256], qxd0[256], qyd0[256], hd1[256], qxd1[256], qyd1[256], hd2[256], qxd2[256], qyd2[256];
        for (uint32_t j = 0u; j < ny; j++) {
            for (uint32_t i = 0u; i < nx; i++) {
                uint32_t idx = j * nx + i;
                double zb = 0.15 * sin((double)i * 0.4) * cos((double)j * 0.35);
                double h = 1.2 + 0.25 * exp(-0.08 * ((double)i - 7.5) * ((double)i - 7.5)
                                            - 0.08 * ((double)j - 7.5) * ((double)j - 7.5));
                hi[idx] = (float)h; qxi[idx] = 0.15f; qyi[idx] = -0.1f; zbi[idx] = (float)zb;
                hd0[idx] = (double)hi[idx]; qxd0[idx] = (double)qxi[idx]; qyd0[idx] = (double)qyi[idx];
            }
        }
        bm_hydro_swe2d_params pm = bm_hydro_swe2d_params_default(nx, ny, steps, (float)dx, (float)dy, (float)dt);
        pm.manning_const = (float)nm; pm.rain_const = (float)rain; pm.h_dry = (float)hd;
        pm.threads = 1u;
        CHECK(bm_cpu_hydro_swe2d_f32(hi, qxi, qyi, zbi, NULL, NULL, h1, qx1, qy1, NULL, &pm, NULL) == BM_OK);
        pm.threads = 10u;
        CHECK(bm_cpu_hydro_swe2d_f32(hi, qxi, qyi, zbi, NULL, NULL, h10, qx10, qy10, NULL, &pm, NULL) == BM_OK);
        CHECK(max_abs_diff_f32(h1, h10, n) < 1.0e-6);
        CHECK(max_abs_diff_f32(qx1, qx10, n) < 1.0e-6);

        // Pure double SSP-RK2 reference
        for (uint32_t st = 0u; st < steps; st++) {
            for (int stg = 0; stg < 2; stg++) {
                const double *sh = (stg == 0) ? hd0 : hd1;
                const double *sqx = (stg == 0) ? qxd0 : qxd1;
                const double *sqy = (stg == 0) ? qyd0 : qyd1;
                double *dh = (stg == 0) ? hd1 : hd2;
                double *dqx = (stg == 0) ? qxd1 : qxd2;
                double *dqy = (stg == 0) ? qyd1 : qyd2;
                for (uint32_t j = 0u; j < ny; j++) {
                    for (uint32_t i = 0u; i < nx; i++) {
                        uint32_t idx = j * nx + i;
                        double hC = sh[idx], qxC = sqx[idx], qyC = sqy[idx], zC = (double)zbi[idx];
                        double uC = hC > hd ? qxC / hC : 0.0, vC = hC > hd ? qyC / hC : 0.0;
                        double hL = hC, uL = -uC, vL = vC, zL = zC;
                        if (i > 0u) { uint32_t k = idx - 1u; hL = sh[k]; uL = hL > hd ? sqx[k] / hL : 0.0; vL = hL > hd ? sqy[k] / hL : 0.0; zL = (double)zbi[k]; }
                        double hR = hC, uR = -uC, vR = vC, zR = zC;
                        if (i + 1u < nx) { uint32_t k = idx + 1u; hR = sh[k]; uR = hR > hd ? sqx[k] / hR : 0.0; vR = hR > hd ? sqy[k] / hR : 0.0; zR = (double)zbi[k]; }
                        double hB = hC, uB = uC, vB = -vC, zB = zC;
                        if (j > 0u) { uint32_t k = idx - nx; hB = sh[k]; uB = hB > hd ? sqx[k] / hB : 0.0; vB = hB > hd ? sqy[k] / hB : 0.0; zB = (double)zbi[k]; }
                        double hT = hC, uT = uC, vT = -vC, zT = zC;
                        if (j + 1u < ny) { uint32_t k = idx + nx; hT = sh[k]; uT = hT > hd ? sqx[k] / hT : 0.0; vT = hT > hd ? sqy[k] / hT : 0.0; zT = (double)zbi[k]; }
                        double zxm = fmax(zL, zC), zxp = fmax(zC, zR), zym = fmax(zB, zC), zyp = fmax(zC, zT);
                        double hLxm = fmax(0.0, hL + zL - zxm), hCxm = fmax(0.0, hC + zC - zxm);
                        double hCxp = fmax(0.0, hC + zC - zxp), hRxp = fmax(0.0, hR + zR - zxp);
                        double hBym = fmax(0.0, hB + zB - zym), hCym = fmax(0.0, hC + zC - zym);
                        double hCyp = fmax(0.0, hC + zC - zyp), hTyp = fmax(0.0, hT + zT - zyp);
                        double fLh, fLq, fLt, fRh, fRq, fRt, gBh, gBq, gBt, gTh, gTq, gTt;
                        swe_flux_f64(hLxm, uL, vL, hCxm, uC, vC, g, &fLh, &fLq, &fLt);
                        swe_flux_f64(hCxp, uC, vC, hRxp, uR, vR, g, &fRh, &fRq, &fRt);
                        swe_flux_f64(hBym, vB, uB, hCym, vC, uC, g, &gBh, &gBq, &gBt);
                        swe_flux_f64(hCyp, vC, uC, hTyp, vT, uT, g, &gTh, &gTq, &gTt);
                        double hn = hC - (dt / dx) * (fRh - fLh) - (dt / dy) * (gTh - gBh) + dt * rain;
                        double qxn = qxC - (dt / dx) * ((fRq - 0.5 * g * hCxp * hCxp) - (fLq - 0.5 * g * hCxm * hCxm)) - (dt / dy) * (gTt - gBt);
                        double qyn = qyC - (dt / dy) * ((gTq - 0.5 * g * hCyp * hCyp) - (gBq - 0.5 * g * hCym * hCym)) - (dt / dx) * (fRt - fLt);
                        if (hn <= 0.0) { hn = 0.0; qxn = 0.0; qyn = 0.0; }
                        if (stg == 1) {
                            hn = 0.5 * (hd0[idx] + hn); qxn = 0.5 * (qxd0[idx] + qxn); qyn = 0.5 * (qyd0[idx] + qyn);
                            if (hn <= hd) { qxn = 0.0; qyn = 0.0; }
                            else {
                                double sp = hypot(qxn, qyn) / hn;
                                double dn = 1.0 + (dt * g * nm * nm * sp) / pow(hn, 4.0 / 3.0);
                                qxn /= dn; qyn /= dn;
                            }
                        }
                        dh[idx] = hn; dqx[idx] = qxn; dqy[idx] = qyn;
                    }
                }
            }
            memcpy(hd0, hd2, sizeof hd0); memcpy(qxd0, qxd2, sizeof qxd0); memcpy(qyd0, qyd2, sizeof qyd0);
        }
        CHECK(rel_l2_f32_vs_f64(h1, hd0, n) < 1.0e-5);
        CHECK(rel_l2_f32_vs_f64(qx1, qxd0, n) < 1.0e-5);
        CHECK(rel_l2_f32_vs_f64(qy1, qyd0, n) < 1.0e-5);
    }

    // 2. Saint-Venant pure-double parity + 1T == 10T
    {
        const uint32_t R = 16u, N = 32u, steps = 10u;
        const double dx = 5.0, dt = 0.1, g = 9.80665, yd = 1e-4;
        float yi[512], qi[512], cfg[128], y1[512], q1[512], y10[512], q10[512];
        for (uint32_t r = 0u; r < R; r++) {
            float *cf = cfg + r * 8u;
            cf[0] = 6.0f; cf[1] = 1.5f; cf[2] = 0.001f; cf[3] = 0.025f;
            cf[4] = 25.0f; cf[5] = 0.0f; cf[6] = 0.0f; cf[7] = 0.0f;
            for (uint32_t i = 0u; i < N; i++) {
                yi[r * N + i] = 1.6f + 0.2f * expf(-0.08f * (float)(i - 10) * (float)(i - 10));
                qi[r * N + i] = 22.0f;
            }
        }
        bm_hydro_saint_venant_params pm = bm_hydro_saint_venant_params_default(R, N, steps, (float)dx, (float)dt);
        pm.threads = 1u;
        CHECK(bm_cpu_hydro_saint_venant_f32(yi, qi, cfg, NULL, NULL, NULL, NULL, y1, q1, NULL, &pm, NULL) == BM_OK);
        pm.threads = 10u;
        CHECK(bm_cpu_hydro_saint_venant_f32(yi, qi, cfg, NULL, NULL, NULL, NULL, y10, q10, NULL, &pm, NULL) == BM_OK);
        CHECK(max_abs_diff_f32(y1, y10, R * N) == 0.0);
        CHECK(max_abs_diff_f32(q1, q10, R * N) == 0.0);

        // Pure double reference for reach 0
        double b = 6.0, m = 1.5, s0 = 0.001, nm = 0.025, qup = 25.0, sh = sqrt(1.0 + m * m);
        double a0[32], q0[32], a1[32], q1d[32], yv[32], uv[32];
        for (uint32_t i = 0u; i < N; i++) {
            double y = (double)yi[i]; a0[i] = (b + m * y) * y; q0[i] = (double)qi[i];
        }
        for (uint32_t st = 0u; st < steps; st++) {
            for (uint32_t i = 0u; i < N; i++) {
                yv[i] = (2.0 * a0[i]) / (b + sqrt(b * b + 4.0 * m * a0[i]));
                uv[i] = yv[i] > yd ? q0[i] / a0[i] : 0.0;
            }
            for (uint32_t i = 0u; i < N; i++) {
                double fLa, fLq, fRa, fRq;
                if (i == 0u) {
                    double ag = (b + m * yv[0]) * yv[0];
                    sv_flux_f64(yv[0], qup / ag, b, yv[0], uv[0], b, m, g, &fLa, &fLq);
                } else {
                    double yL = yv[i - 1u], uL = uv[i - 1u], yR = yv[i], uR = uv[i];
                    if (i >= 2u) { yL = fmax(0.0, yL + 0.5 * minmod_f64(yL - yv[i - 2u], yv[i] - yL)); uL += 0.5 * minmod_f64(uL - uv[i - 2u], uv[i] - uL); }
                    if (i + 1u < N) { yR = fmax(0.0, yR - 0.5 * minmod_f64(yv[i] - yv[i - 1u], yv[i + 1u] - yv[i])); uR -= 0.5 * minmod_f64(uv[i] - uv[i - 1u], uv[i + 1u] - uv[i]); }
                    sv_flux_f64(yL, uL, b, yR, uR, b, m, g, &fLa, &fLq);
                }
                if (i + 1u == N) {
                    sv_flux_f64(yv[i], uv[i], b, yv[i], uv[i], b, m, g, &fRa, &fRq);
                } else {
                    double yL = yv[i], uL = uv[i], yR = yv[i + 1u], uR = uv[i + 1u];
                    if (i >= 1u) { yL = fmax(0.0, yL + 0.5 * minmod_f64(yv[i] - yv[i - 1u], yR - yv[i])); uL += 0.5 * minmod_f64(uv[i] - uv[i - 1u], uR - uv[i]); }
                    if (i + 2u < N) { yR = fmax(0.0, yR - 0.5 * minmod_f64(yR - yv[i], yv[i + 2u] - yR)); uR -= 0.5 * minmod_f64(uR - uv[i], uv[i + 2u] - uR); }
                    sv_flux_f64(yL, uL, b, yR, uR, b, m, g, &fRa, &fRq);
                }
                double an = a0[i] - (dt / dx) * (fRa - fLa);
                double qn = q0[i] - (dt / dx) * (fRq - fLq) + dt * g * a0[i] * s0;
                double yn = (2.0 * an) / (b + sqrt(b * b + 4.0 * m * an));
                double rh = an / (b + 2.0 * yn * sh);
                qn /= (1.0 + (dt * g * nm * nm * fabs(uv[i])) / pow(rh, 4.0 / 3.0));
                a1[i] = an; q1d[i] = qn;
            }
            memcpy(a0, a1, sizeof a0); memcpy(q0, q1d, sizeof q0);
        }
        double yref[32];
        for (uint32_t i = 0u; i < N; i++) yref[i] = (2.0 * a0[i]) / (b + sqrt(b * b + 4.0 * m * a0[i]));
        CHECK(rel_l2_f32_vs_f64(y1, yref, N) < 1.0e-5);
        CHECK(rel_l2_f32_vs_f64(q1, q0, N) < 1.0e-5);
    }

    // 3. Richards pure-double parity + 1T == 10T
    {
        const uint32_t C = 16u, N = 32u, steps = 8u;
        const double dz = 0.04, dt = 20.0;
        float psi_in[512], cfg[128], po1[512], to1[512], po10[512], to10[512];
        for (uint32_t c = 0u; c < C; c++) {
            float *cf = cfg + c * 8u;
            cf[0] = 0.078f; cf[1] = 0.43f; cf[2] = 3.6f; cf[3] = 1.56f;
            cf[4] = 2.89e-5f; cf[5] = -0.05f; cf[6] = -1.2f; cf[7] = 0.0f;
            for (uint32_t k = 0u; k < N; k++) psi_in[c * N + k] = -1.2f;
        }
        bm_hydro_richards_params pm = bm_hydro_richards_params_default(C, N, steps, (float)dz, (float)dt);
        pm.max_picard = 12u; pm.tol = 1e-6f;
        pm.threads = 1u;
        CHECK(bm_cpu_hydro_richards_f32(psi_in, cfg, NULL, po1, to1, NULL, &pm, NULL) == BM_OK);
        pm.threads = 10u;
        CHECK(bm_cpu_hydro_richards_f32(psi_in, cfg, NULL, po10, to10, NULL, &pm, NULL) == BM_OK);
        CHECK(max_abs_diff_f32(po1, po10, C * N) == 0.0);
        CHECK(max_abs_diff_f32(to1, to10, C * N) == 0.0);

        // Pure double modified-Picard reference for col 0
        double thr = (double)cfg[0], ths = (double)cfg[1], alp = (double)cfg[2], nvg = (double)cfg[3];
        double ks = (double)cfg[4], ptop = (double)cfg[5], mvg = 1.0 - 1.0 / nvg, dz2 = dz * dz;
        double kt_bc, dummy1, dummy2;
        vgm_eval_f64(ptop, thr, ths, alp, nvg, mvg, ks, &dummy1, &dummy2, &kt_bc);
        double psi[32], th[32], cap[32], kv[32], thn[32], psin[32], cp[32], rp[32];
        for (uint32_t k = 0u; k < N; k++) {
            psi[k] = (double)psi_in[k];
            vgm_eval_f64(psi[k], thr, ths, alp, nvg, mvg, ks, &th[k], &cap[k], &kv[k]);
        }
        for (uint32_t st = 0u; st < steps; st++) {
            memcpy(thn, th, sizeof th); memcpy(psin, psi, sizeof psi);
            for (uint32_t it = 0u; it < 12u; it++) {
                for (uint32_t k = 0u; k < N; k++) vgm_eval_f64(psi[k], thr, ths, alp, nvg, mvg, ks, &th[k], &cap[k], &kv[k]);
                double pc = 0.0, pr = 0.0;
                for (uint32_t k = 0u; k < N; k++) {
                    double ak = 0.0, ck = 0.0, dk = cap[k] / dt, qb, qt;
                    if (k == 0u) qb = kv[0];
                    else { double km = 0.5 * (kv[k - 1u] + kv[k]); qb = km * ((psi[k] - psi[k - 1u]) / dz + 1.0); ak = -km / dz2; dk += km / dz2; }
                    if (k + 1u == N) { double kt = 0.5 * (kv[k] + kt_bc); qt = kt * ((ptop - psi[k]) / (0.5 * dz) + 1.0); dk += 2.0 * kt / dz2; }
                    else { double kp = 0.5 * (kv[k] + kv[k + 1u]); qt = kp * ((psi[k + 1u] - psi[k]) / dz + 1.0); ck = -kp / dz2; dk += kp / dz2; }
                    double res = (qt - qb) / dz - (th[k] - thn[k]) / dt;
                    double dn = dk - ak * pc;
                    pc = ck / dn; pr = (res - ak * pr) / dn;
                    cp[k] = pc; rp[k] = pr;
                }
                double dnxt = 0.0, mxd = 0.0;
                for (int ki = (int)N - 1; ki >= 0; ki--) {
                    double dp = rp[ki] - cp[ki] * dnxt; dnxt = dp; psi[ki] += dp;
                    if (fabs(dp) > mxd) mxd = fabs(dp);
                }
                if (mxd <= 1e-6) break;
            }
            for (uint32_t k = 0u; k < N; k++) vgm_eval_f64(psi[k], thr, ths, alp, nvg, mvg, ks, &th[k], &cap[k], &kv[k]);
        }
        CHECK(rel_l2_f32_vs_f64(po1, psi, N) < 1.0e-5);
        CHECK(rel_l2_f32_vs_f64(to1, th, N) < 1.0e-5);
    }

    // 4. Aquifer pure-double parity + 1T == 10T (Dupuit analytical double already checked,
    //    now also verify 1T == 10T on 2D heterogeneous transient confined problem)
    {
        const uint32_t nx = 32u, ny = 32u, n = nx * ny;
        float hi[1024], ti[1024], wi[1024], bc[1024], h1[1024], h10[1024];
        for (uint32_t j = 0u; j < ny; j++) {
            for (uint32_t i = 0u; i < nx; i++) {
                uint32_t idx = j * nx + i;
                hi[idx] = 20.0f;
                ti[idx] = 0.01f * (1.0f + 0.3f * sinf((float)i * 0.3f) * cosf((float)j * 0.25f));
                wi[idx] = (i == 16u && j == 16u) ? -1e-4f : 0.0f;
                bc[idx] = (i == 0u || i + 1u == nx) ? 1.0f : 0.0f;
            }
        }
        bm_hydro_aquifer_params pm = bm_hydro_aquifer_params_default(nx, ny, 200u, 10.0f, 10.0f, 500.0f);
        pm.storage_s = 1e-3f; pm.n_steps = 3u; pm.tol = 1e-7f;
        pm.threads = 1u;
        CHECK(bm_cpu_hydro_aquifer_f32(hi, ti, NULL, wi, bc, NULL, NULL, h1, NULL, NULL, NULL, &pm, NULL) == BM_OK);
        pm.threads = 10u;
        CHECK(bm_cpu_hydro_aquifer_f32(hi, ti, NULL, wi, bc, NULL, NULL, h10, NULL, NULL, NULL, &pm, NULL) == BM_OK);
        CHECK(rel_l2_f32(h1, h10, n) < 1.0e-5);
    }

    // 5. Runoff pure-double parity + 1T == 10T
    {
        const uint32_t B = 24u, Nt = 64u;
        float pr[1536], tm[1536], cfg[384], q1[1536], q10[1536];
        memset(cfg, 0, sizeof cfg);
        for (uint32_t b = 0u; b < B; b++) {
            float *cf = cfg + b * 16u;
            cf[0] = 75.0f; cf[1] = 0.2f; cf[2] = 0.0f; cf[3] = 0.5f; cf[4] = 1.5f; cf[5] = 8.0f;
            cf[6] = 4.0f; cf[7] = 2.0f; cf[8] = 1.0f; cf[9] = 2.0f;
            cf[10] = 3.0f; cf[11] = 0.2f; cf[12] = 0.5f; cf[13] = 12.0f; cf[14] = 254.0f;
            for (uint32_t t = 0u; t < Nt; t++) {
                pr[b * Nt + t] = (t < 24u) ? (4.0f + 2.0f * sinf((float)t * 0.4f)) : 0.0f;
                tm[b * Nt + t] = -2.0f + 0.35f * (float)t;
            }
        }
        bm_hydro_runoff_params pm = bm_hydro_runoff_params_default(B, Nt, 0.5f);
        pm.threads = 1u;
        CHECK(bm_cpu_hydro_runoff_f32(pr, tm, cfg, q1, NULL, NULL, NULL, &pm, NULL) == BM_OK);
        pm.threads = 10u;
        CHECK(bm_cpu_hydro_runoff_f32(pr, tm, cfg, q10, NULL, NULL, NULL, &pm, NULL) == BM_OK);
        CHECK(max_abs_diff_f32(q1, q10, B * Nt) == 0.0);

        // Pure double reference for basin 0
        double dt = 0.5, smax = 254.0 * (100.0 / 75.0 - 1.0), ia = 0.2 * smax;
        double swe = 8.0, pcum = 0.0, qcp = 0.0, s1 = 2.0, s2 = 2.0;
        double exr = exp(-dt / 4.0), omr = 1.0 - exr;
        double asc = 12.0 * (1000.0 / 3600.0);
        double km = 3.0, xe = 0.2;
        if (2.0 * km * xe > dt) xe = dt / (2.0 * km);
        if (2.0 * km * (1.0 - xe) < dt) km = dt / (2.0 * (1.0 - xe));
        double dn = 2.0 * km * (1.0 - xe) + dt;
        double c0 = fmax(0.0, (dt - 2.0 * km * xe) / dn);
        double c1 = fmax(0.0, (dt + 2.0 * km * xe) / dn);
        double c2 = fmax(0.0, (2.0 * km * (1.0 - xe) - dt) / dn);
        double cs = c0 + c1 + c2; c0 /= cs; c1 /= cs; c2 /= cs;
        double ip = 0.5, qp = 0.5, qref[64];
        for (uint32_t t = 0u; t < Nt; t++) {
            double pt = (double)pr[t], tt = (double)tm[t], pl = 0.0;
            if (tt <= 0.0) swe += pt; else pl = pt;
            double melt = 0.0;
            if (tt > 0.5 && swe > 0.0) { melt = fmin(1.5 * (tt - 0.5) * dt, swe); swe -= melt; }
            pcum += pl + melt;
            double qcum = pcum > ia ? ((pcum - ia) * (pcum - ia)) / (pcum - ia + smax) : 0.0;
            double dq = fmax(0.0, qcum - qcp); qcp = qcum;
            double inf = dq / dt;
            double n1 = s1 * exr + inf * 4.0 * omr; double q1a = fmax(0.0, inf + (s1 - n1) / dt); s1 = n1;
            double n2 = s2 * exr + q1a * 4.0 * omr; double q2a = fmax(0.0, q1a + (s2 - n2) / dt); s2 = n2;
            double iq = q2a * asc;
            double qc = c0 * iq + c1 * ip + c2 * qp;
            ip = iq; qp = qc; qref[t] = qc;
        }
        CHECK(rel_l2_f32_vs_f64(q1, qref, Nt) < 1.0e-5);
    }

    // 6. Sediment pure-double parity + 1T == 10T
    {
        const uint32_t nx = 16u, ny = 16u, n = nx * ny, steps = 6u;
        const double dx = 1.0, dy = 1.0, dt = 0.02;
        float hi[256], ui[256], vi[256], ci[256], zi[256];
        float c1[256], zb1t[256], c10[256], zb10t[256];
        for (uint32_t j = 0u; j < ny; j++) {
            for (uint32_t i = 0u; i < nx; i++) {
                uint32_t idx = j * nx + i;
                hi[idx] = 2.0f;
                ui[idx] = 1.6f + 0.3f * sinf((float)i * 0.4f);
                vi[idx] = 0.25f * cosf((float)j * 0.4f);
                ci[idx] = expf(-0.1f * ((float)i - 7.5f) * ((float)i - 7.5f)
                               - 0.1f * ((float)j - 7.5f) * ((float)j - 7.5f));
                zi[idx] = 0.5f + 0.05f * cosf((float)i * 0.3f);
            }
        }
        bm_hydro_sediment_params pm = bm_hydro_sediment_params_default(nx, ny, steps, (float)dx, (float)dy, (float)dt);
        pm.d_long = 0.3f; pm.d_trans = 0.1f; pm.k_decay = 0.05f;
        pm.manning_n = 0.03f; pm.d50 = 1e-3f; pm.beta_slope = 0.4f;
        pm.threads = 1u;
        CHECK(bm_cpu_hydro_sediment_f32(hi, ui, vi, ci, zi, c1, zb1t, NULL, NULL, NULL, &pm, NULL) == BM_OK);
        pm.threads = 10u;
        CHECK(bm_cpu_hydro_sediment_f32(hi, ui, vi, ci, zi, c10, zb10t, NULL, NULL, NULL, &pm, NULL) == BM_OK);
        CHECK(max_abs_diff_f32(c1, c10, n) < 1.0e-6);
        CHECK(max_abs_diff_f32(zb1t, zb10t, n) < 1.0e-6);

        // Pure double reference (matches SSP-RK2 TVD-MUSCL + Exner)
        double dxx[256], dyy[256], dxy[256], qbx[256], qby[256], qbm[256];
        double cd0[256], zd0[256], cd1[256], zd1[256], cd2[256], zd2[256];
        double sh_den = 1.65 * 1e-3, mpm_sc = 8.0 * sqrt(9.80665 * 1.65 * 1e-3) * 1e-3;
        double om_por = 0.6, dec = exp(-0.05 * dt);
        for (uint32_t i = 0u; i < n; i++) {
            double h = (double)hi[i], u = (double)ui[i], v = (double)vi[i], sp = hypot(u, v);
            double ex = u / sp, ey = v / sp;
            dxx[i] = 0.3 * ex * ex + 0.1 * ey * ey;
            dyy[i] = 0.3 * ey * ey + 0.1 * ex * ex;
            dxy[i] = (0.3 - 0.1) * ex * ey;
            double ths = (0.03 * 0.03 * sp * sp) / (sh_den * cbrt(h));
            if (ths > 0.047) { qbm[i] = mpm_sc * pow(ths - 0.047, 1.5); qbx[i] = qbm[i] * ex; qby[i] = qbm[i] * ey; }
            else { qbm[i] = 0.0; qbx[i] = 0.0; qby[i] = 0.0; }
            cd0[i] = (double)ci[i]; zd0[i] = (double)zi[i];
        }
        for (uint32_t st = 0u; st < steps; st++) {
            for (int stg = 0; stg < 2; stg++) {
                const double *cs = (stg == 0) ? cd0 : cd1;
                const double *zs = (stg == 0) ? zd0 : zd1;
                double *cd = (stg == 0) ? cd1 : cd2;
                double *zd = (stg == 0) ? zd1 : zd2;
                for (uint32_t j = 0u; j < ny; j++) {
                    for (uint32_t i = 0u; i < nx; i++) {
                        uint32_t idx = j * nx + i;
                        double hC = (double)hi[idx], uC = (double)ui[idx], vC = (double)vi[idx];
                        double fCL = 0.0, fCR = 0.0, fBL = 0.0, fBR = 0.0;
                        double gCB = 0.0, gCT = 0.0, gBB = 0.0, gBT = 0.0;
                        if (i > 0u) {
                            uint32_t iL = idx - 1u;
                            uint32_t iLL = (i >= 2u) ? (idx - 2u) : iL;
                            uint32_t iR = (i + 1u < nx) ? (idx + 1u) : idx;
                            double qx = 0.5 * ((double)hi[iL] * (double)ui[iL] + hC * uC);
                            double cf = qx >= 0.0 ? cs[iL] + 0.5 * minmod_f64(cs[iL] - cs[iLL], cs[idx] - cs[iL])
                                                  : cs[idx] - 0.5 * minmod_f64(cs[idx] - cs[iL], cs[iR] - cs[idx]);
                            double hf = 0.5 * ((double)hi[iL] + hC);
                            double dxxf = 0.5 * (dxx[iL] + dxx[idx]), dxyf = 0.5 * (dxy[iL] + dxy[idx]);
                            uint32_t jm = j > 0u ? j - 1u : 0u, jp = j + 1u < ny ? j + 1u : ny - 1u;
                            double dcdy = (cs[jp * nx + i] + cs[jp * nx + i - 1u] - cs[jm * nx + i] - cs[jm * nx + i - 1u]) / (4.0 * dy);
                            fCL = qx * cf - hf * (dxxf * (cs[idx] - cs[iL]) / dx + dxyf * dcdy);
                            double ua = 0.5 * ((double)ui[iL] + uC);
                            fBL = (ua >= 0.0 ? qbx[iL] : qbx[idx]) - 0.4 * 0.5 * (qbm[iL] + qbm[idx]) * ((zs[idx] - zs[iL]) / dx);
                        }
                        if (i + 1u < nx) {
                            uint32_t iR = idx + 1u;
                            uint32_t iL = (i > 0u) ? (idx - 1u) : idx;
                            uint32_t iRR = (i + 2u < nx) ? (idx + 2u) : iR;
                            double qx = 0.5 * (hC * uC + (double)hi[iR] * (double)ui[iR]);
                            double cf = qx >= 0.0 ? cs[idx] + 0.5 * minmod_f64(cs[idx] - cs[iL], cs[iR] - cs[idx])
                                                  : cs[iR] - 0.5 * minmod_f64(cs[iR] - cs[idx], cs[iRR] - cs[iR]);
                            double hf = 0.5 * (hC + (double)hi[iR]);
                            double dxxf = 0.5 * (dxx[idx] + dxx[iR]), dxyf = 0.5 * (dxy[idx] + dxy[iR]);
                            uint32_t jm = j > 0u ? j - 1u : 0u, jp = j + 1u < ny ? j + 1u : ny - 1u;
                            double dcdy = (cs[jp * nx + i + 1u] + cs[jp * nx + i] - cs[jm * nx + i + 1u] - cs[jm * nx + i]) / (4.0 * dy);
                            fCR = qx * cf - hf * (dxxf * (cs[iR] - cs[idx]) / dx + dxyf * dcdy);
                            double ua = 0.5 * (uC + (double)ui[iR]);
                            fBR = (ua >= 0.0 ? qbx[idx] : qbx[iR]) - 0.4 * 0.5 * (qbm[idx] + qbm[iR]) * ((zs[iR] - zs[idx]) / dx);
                        }
                        if (j > 0u) {
                            uint32_t iB = idx - nx;
                            uint32_t iBB = (j >= 2u) ? (idx - 2u * nx) : iB;
                            uint32_t iT = (j + 1u < ny) ? (idx + nx) : idx;
                            double qy = 0.5 * ((double)hi[iB] * (double)vi[iB] + hC * vC);
                            double cf = qy >= 0.0 ? cs[iB] + 0.5 * minmod_f64(cs[iB] - cs[iBB], cs[idx] - cs[iB])
                                                  : cs[idx] - 0.5 * minmod_f64(cs[idx] - cs[iB], cs[iT] - cs[idx]);
                            double hf = 0.5 * ((double)hi[iB] + hC);
                            double dyyf = 0.5 * (dyy[iB] + dyy[idx]), dxyf = 0.5 * (dxy[iB] + dxy[idx]);
                            uint32_t im = i > 0u ? i - 1u : 0u, ip = i + 1u < nx ? i + 1u : nx - 1u;
                            double dcdx = (cs[j * nx + ip] + cs[(j - 1u) * nx + ip] - cs[j * nx + im] - cs[(j - 1u) * nx + im]) / (4.0 * dx);
                            gCB = qy * cf - hf * (dyyf * (cs[idx] - cs[iB]) / dy + dxyf * dcdx);
                            double va = 0.5 * ((double)vi[iB] + vC);
                            gBB = (va >= 0.0 ? qby[iB] : qby[idx]) - 0.4 * 0.5 * (qbm[iB] + qbm[idx]) * ((zs[idx] - zs[iB]) / dy);
                        }
                        if (j + 1u < ny) {
                            uint32_t iT = idx + nx;
                            uint32_t iB = (j > 0u) ? (idx - nx) : idx;
                            uint32_t iTT = (j + 2u < ny) ? (idx + 2u * nx) : iT;
                            double qy = 0.5 * (hC * vC + (double)hi[iT] * (double)vi[iT]);
                            double cf = qy >= 0.0 ? cs[idx] + 0.5 * minmod_f64(cs[idx] - cs[iB], cs[iT] - cs[idx])
                                                  : cs[iT] - 0.5 * minmod_f64(cs[iT] - cs[idx], cs[iTT] - cs[iT]);
                            double hf = 0.5 * (hC + (double)hi[iT]);
                            double dyyf = 0.5 * (dyy[idx] + dyy[iT]), dxyf = 0.5 * (dxy[idx] + dxy[iT]);
                            uint32_t im = i > 0u ? i - 1u : 0u, ip = i + 1u < nx ? i + 1u : nx - 1u;
                            double dcdx = (cs[(j + 1u) * nx + ip] + cs[j * nx + ip] - cs[(j + 1u) * nx + im] - cs[j * nx + im]) / (4.0 * dx);
                            gCT = qy * cf - hf * (dyyf * (cs[iT] - cs[idx]) / dy + dxyf * dcdx);
                            double va = 0.5 * (vC + (double)vi[iT]);
                            gBT = (va >= 0.0 ? qby[idx] : qby[iT]) - 0.4 * 0.5 * (qbm[idx] + qbm[iT]) * ((zs[iT] - zs[idx]) / dy);
                        }
                        double cn = (hC * cs[idx] - (dt / dx) * (fCR - fCL) - (dt / dy) * (gCT - gCB)) / hC;
                        double zn = zs[idx] - (dt / (dx * om_por)) * (fBR - fBL) - (dt / (dy * om_por)) * (gBT - gBB);
                        if (stg == 1) { cn = 0.5 * (cd0[idx] + cn) * dec; zn = 0.5 * (zd0[idx] + zn); }
                        cd[idx] = cn; zd[idx] = zn;
                    }
                }
            }
            memcpy(cd0, cd2, sizeof cd0); memcpy(zd0, zd2, sizeof zd0);
        }
        CHECK(rel_l2_f32_vs_f64(c1, cd0, n) < 1.0e-5);
        CHECK(rel_l2_f32_vs_f64(zb1t, zd0, n) < 1.0e-5);
    }
}



// ---------------------------------------------------------------------------
// Hardware Test Helpers
// ---------------------------------------------------------------------------

static inline bm_hydro_buf hb(id<MTLBuffer> b, size_t off)
{
    bm_hydro_buf r = {(__bridge void *)b, off};
    return r;
}

static inline bm_hydro_buf hb0(id<MTLBuffer> b) { return hb(b, 0u); }
static inline bm_hydro_buf hbn(void)
{
    bm_hydro_buf r = {NULL, 0u};
    return r;
}

static id<MTLBuffer> make_shared_f32(id<MTLDevice> dev, const float *src, size_t n)
{
    size_t bytes = n * sizeof(float);
    if (bytes < 4u) bytes = 4u;
    id<MTLBuffer> b = [dev newBufferWithLength:bytes options:MTLResourceStorageModeShared];
    CHECK(b != nil);
    if (src != NULL) memcpy(b.contents, src, n * sizeof(float));
    else memset(b.contents, 0, bytes);
    return b;
}

static id<MTLBuffer> make_private_f32(id<MTLDevice> dev, id<MTLCommandQueue> q,
                                      const float *src, size_t n)
{
    size_t bytes = n * sizeof(float);
    if (bytes < 4u) bytes = 4u;
    id<MTLBuffer> priv = [dev newBufferWithLength:bytes options:MTLResourceStorageModePrivate];
    CHECK(priv != nil);
    if (src != NULL) {
        id<MTLBuffer> stg = make_shared_f32(dev, src, n);
        id<MTLCommandBuffer> cb = [q commandBuffer];
        id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
        [bl copyFromBuffer:stg sourceOffset:0 toBuffer:priv destinationOffset:0 size:bytes];
        [bl endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
    }
    return priv;
}

static void read_private_f32(id<MTLDevice> dev, id<MTLCommandQueue> q,
                             id<MTLBuffer> priv, float *dst, size_t n)
{
    size_t bytes = n * sizeof(float);
    id<MTLBuffer> stg = [dev newBufferWithLength:bytes options:MTLResourceStorageModeShared];
    CHECK(stg != nil);
    id<MTLCommandBuffer> cb = [q commandBuffer];
    id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
    [bl copyFromBuffer:priv sourceOffset:0 toBuffer:stg destinationOffset:0 size:bytes];
    [bl endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    memcpy(dst, stg.contents, bytes);
}

static id<MTLBuffer> make_canary_buf(id<MTLDevice> dev, size_t payload_bytes)
{
    id<MTLBuffer> b = [dev newBufferWithLength:payload_bytes + 8u
                                       options:MTLResourceStorageModeShared];
    CHECK(b != nil);
    memset(b.contents, 0xA5, payload_bytes + 8u);
    return b;
}

static void check_canaries(id<MTLBuffer> b, size_t payload_bytes)
{
    const uint8_t *raw = (const uint8_t *)b.contents;
    for (size_t i = 0u; i < 4u; i++) {
        CHECK(raw[i] == 0xA5u);
        CHECK(raw[4u + payload_bytes + i] == 0xA5u);
    }
}

// ---------------------------------------------------------------------------
// HW 1: 1T == 10T == GPU == HETERO == AUTO Parity Across All 6 Pillars & Tiers
// ---------------------------------------------------------------------------

static void test_hw_parity(bm_gpu_hydro *ctxs[4], id<MTLDevice> dev)
{
    bm_gpu_hydro *ctx_gpu = ctxs[1];
    bm_gpu_hydro *ctx_auto = ctxs[3];

    // 1. SWE2D (HLLC + SSP-RK2 + optional manning/rain + summary + NULL info, & Rusanov + 1st-order)
    {
        const uint32_t nx = 32u, ny = 32u, n = nx * ny, steps = 12u;
        float *hi = (float *)malloc(n * 4u), *qxi = (float *)malloc(n * 4u);
        float *qyi = (float *)malloc(n * 4u), *zbi = (float *)malloc(n * 4u);
        float *mni = (float *)malloc(n * 4u), *rni = (float *)malloc(n * 4u);
        float *hc = (float *)malloc(n * 4u), *qxc = (float *)malloc(n * 4u), *qyc = (float *)malloc(n * 4u);
        float sum_c[8];
        for (uint32_t j = 0u; j < ny; j++) {
            for (uint32_t i = 0u; i < nx; i++) {
                uint32_t idx = j * nx + i;
                zbi[idx] = 0.15f * sinf((float)i * 0.25f) * cosf((float)j * 0.2f);
                hi[idx] = 1.1f + 0.3f * expf(-0.04f * ((float)i - 15.0f) * ((float)i - 15.0f)
                                             - 0.04f * ((float)j - 15.0f) * ((float)j - 15.0f));
                qxi[idx] = 0.2f; qyi[idx] = -0.1f;
                mni[idx] = 0.02f + 0.005f * ((float)i / (float)nx);
                rni[idx] = 1.0e-4f;
            }
        }
        bm_hydro_swe2d_params pm = bm_hydro_swe2d_params_default(nx, ny, steps, 2.0f, 2.0f, 0.04f);
        bm_hydro_info ic = {0}, ig = {0};
        CHECK(bm_cpu_hydro_swe2d_f32(hi, qxi, qyi, zbi, mni, rni, hc, qxc, qyc, sum_c, &pm, &ic) == BM_OK);

        id<MTLBuffer> bh = make_shared_f32(dev, hi, n), bqx = make_shared_f32(dev, qxi, n);
        id<MTLBuffer> bqy = make_shared_f32(dev, qyi, n), bzb = make_shared_f32(dev, zbi, n);
        id<MTLBuffer> bmn = make_shared_f32(dev, mni, n), brn = make_shared_f32(dev, rni, n);
        id<MTLBuffer> bho = make_shared_f32(dev, NULL, n), bqxo = make_shared_f32(dev, NULL, n);
        id<MTLBuffer> bqyo = make_shared_f32(dev, NULL, n), bsum = make_shared_f32(dev, NULL, 8u);

        CHECK(bm_gpu_hydro_swe2d_f32(ctx_gpu, hb0(bh), hb0(bqx), hb0(bqy), hb0(bzb), hb0(bmn), hb0(brn),
                                     hb0(bho), hb0(bqxo), hb0(bqyo), hb0(bsum), &pm, &ig) == BM_OK);
        CHECK(rel_l2_f32((const float *)bho.contents, hc, n) < 1.0e-5);
        CHECK(rel_l2_f32((const float *)bqxo.contents, qxc, n) < 1.0e-5);
        CHECK(rel_l2_f32((const float *)bqyo.contents, qyc, n) < 1.0e-5);
        CHECK(rel_l2_f32((const float *)bsum.contents, sum_c, 8u) < 1.0e-4);
        CHECK(fabs(ig.total_value - ic.total_value) / (fabs(ic.total_value) + 1e-6) < 1e-4);

        // info == NULL + Rusanov + first-order + periodic + AUTO
        pm.flags = BM_HYDRO_SWE2D_FLAG_RUSANOV | BM_HYDRO_SWE2D_FLAG_FIRST_ORDER | BM_HYDRO_SWE2D_FLAG_PERIODIC;
        CHECK(bm_cpu_hydro_swe2d_f32(hi, qxi, qyi, zbi, NULL, NULL, hc, qxc, qyc, NULL, &pm, NULL) == BM_OK);
        CHECK(bm_gpu_hydro_swe2d_f32(ctx_auto, hb0(bh), hb0(bqx), hb0(bqy), hb0(bzb), hbn(), hbn(),
                                     hb0(bho), hb0(bqxo), hb0(bqyo), hbn(), &pm, NULL) == BM_OK);
        CHECK(rel_l2_f32((const float *)bho.contents, hc, n) < 1.0e-5);

        free(hi); free(qxi); free(qyi); free(zbi); free(mni); free(rni);
        free(hc); free(qxc); free(qyc);
    }

    // 2a. Saint-Venant TG-SRAM tier (R=32, N=64) across CPU, GPU, HETERO, AUTO
    {
        const uint32_t R = 32u, N = 64u, Nt = 16u, tot = R * N;
        float *yi = (float *)malloc(tot * 4u), *qi = (float *)malloc(tot * 4u);
        float *cfg = (float *)malloc(R * 8u * 4u), *s0 = (float *)malloc(tot * 4u);
        float *mn = (float *)malloc(tot * 4u), *bw = (float *)malloc(tot * 4u);
        float *qup = (float *)malloc(R * Nt * 4u);
        float *yc = (float *)malloc(tot * 4u), *qc = (float *)malloc(tot * 4u), *stc = (float *)malloc(R * 8u * 4u);
        for (uint32_t r = 0u; r < R; r++) {
            float *cf = cfg + r * 8u;
            cf[0] = 5.0f + 0.1f * (float)r; cf[1] = 1.0f; cf[2] = 0.001f; cf[3] = 0.025f;
            cf[4] = 20.0f; cf[5] = 0.0f; cf[6] = 0.01f; cf[7] = 0.0f;
            for (uint32_t i = 0u; i < N; i++) {
                yi[r * N + i] = 1.4f + 0.2f * sinf((float)i * 0.15f + (float)r * 0.1f);
                qi[r * N + i] = 18.0f + 0.2f * (float)r;
                s0[r * N + i] = 0.001f;
                mn[r * N + i] = 0.025f;
                bw[r * N + i] = cf[0] + 0.02f * (float)i;
            }
            for (uint32_t s = 0u; s < Nt; s++) qup[r * Nt + s] = 20.0f + 2.0f * sinf((float)s * 0.3f);
        }
        bm_hydro_saint_venant_params pm = bm_hydro_saint_venant_params_default(R, N, Nt, 5.0f, 0.1f);
        bm_hydro_info ic = {0};
        CHECK(bm_cpu_hydro_saint_venant_f32(yi, qi, cfg, s0, mn, bw, qup, yc, qc, stc, &pm, &ic) == BM_OK);

        id<MTLBuffer> by = make_shared_f32(dev, yi, tot), bq = make_shared_f32(dev, qi, tot);
        id<MTLBuffer> bcfg = make_shared_f32(dev, cfg, R * 8u), bs0 = make_shared_f32(dev, s0, tot);
        id<MTLBuffer> bmn = make_shared_f32(dev, mn, tot), bbw = make_shared_f32(dev, bw, tot);
        id<MTLBuffer> bqup = make_shared_f32(dev, qup, R * Nt);
        id<MTLBuffer> byo = make_shared_f32(dev, NULL, tot), bqo = make_shared_f32(dev, NULL, tot);
        id<MTLBuffer> bsto = make_shared_f32(dev, NULL, R * 8u);

        for (int mi = 0; mi < 4; mi++) {
            bm_hydro_info im = {0};
            CHECK(bm_gpu_hydro_saint_venant_f32(ctxs[mi], hb0(by), hb0(bq), hb0(bcfg), hb0(bs0), hb0(bmn),
                                                hb0(bbw), hb0(bqup), hb0(byo), hb0(bqo), hb0(bsto),
                                                &pm, &im) == BM_OK);
            CHECK(rel_l2_f32((const float *)byo.contents, yc, tot) < 1.0e-5);
            CHECK(rel_l2_f32((const float *)bqo.contents, qc, tot) < 1.0e-5);
            CHECK(rel_l2_f32((const float *)bsto.contents, stc, R * 8u) < 1.0e-4);
            CHECK(bm_gpu_hydro_saint_venant_f32(ctxs[mi], hb0(by), hb0(bq), hb0(bcfg), hbn(), hbn(),
                                                hbn(), hbn(), hb0(byo), hb0(bqo), hbn(),
                                                &pm, NULL) == BM_OK);
        }
        free(yi); free(qi); free(cfg); free(s0); free(mn); free(bw); free(qup);
        free(yc); free(qc); free(stc);
    }

    // 2b. Saint-Venant Global Fallback tier (N = 1100 > 1024)
    {
        const uint32_t R = 4u, N = 1100u, Nt = 6u, tot = R * N;
        float *yi = (float *)malloc(tot * 4u), *qi = (float *)malloc(tot * 4u);
        float *cfg = (float *)malloc(R * 8u * 4u);
        float *yc = (float *)malloc(tot * 4u), *qc = (float *)malloc(tot * 4u);
        for (uint32_t r = 0u; r < R; r++) {
            float *cf = cfg + r * 8u;
            cf[0] = 8.0f; cf[1] = 1.0f; cf[2] = 0.001f; cf[3] = 0.025f;
            cf[4] = 28.0f; cf[5] = 0.0f; cf[6] = 0.0f; cf[7] = 0.0f;
            for (uint32_t i = 0u; i < N; i++) {
                yi[r * N + i] = 1.5f + 0.1f * sinf((float)i * 0.05f);
                qi[r * N + i] = 25.0f;
            }
        }
        bm_hydro_saint_venant_params pm = bm_hydro_saint_venant_params_default(R, N, Nt, 5.0f, 0.1f);
        CHECK(bm_cpu_hydro_saint_venant_f32(yi, qi, cfg, NULL, NULL, NULL, NULL, yc, qc, NULL, &pm, NULL) == BM_OK);
        id<MTLBuffer> by = make_shared_f32(dev, yi, tot), bq = make_shared_f32(dev, qi, tot);
        id<MTLBuffer> bcfg = make_shared_f32(dev, cfg, R * 8u);
        id<MTLBuffer> byo = make_shared_f32(dev, NULL, tot), bqo = make_shared_f32(dev, NULL, tot);
        bm_hydro_info ig = {0};
        CHECK(bm_gpu_hydro_saint_venant_f32(ctx_gpu, hb0(by), hb0(bq), hb0(bcfg), hbn(), hbn(),
                                            hbn(), hbn(), hb0(byo), hb0(bqo), hbn(),
                                            &pm, &ig) == BM_OK);
        CHECK(rel_l2_f32((const float *)byo.contents, yc, tot) < 1.0e-5);
        CHECK(rel_l2_f32((const float *)bqo.contents, qc, tot) < 1.0e-5);
        free(yi); free(qi); free(cfg); free(yc); free(qc);
    }

    // 3a. Richards SG32 TG-SRAM PCR tier (C=32, N=64) across CPU, GPU, HETERO, AUTO
    {
        const uint32_t C = 32u, N = 64u, Nt = 10u, tot = C * N;
        float *psi = (float *)malloc(tot * 4u), *cfg = (float *)malloc(C * 8u * 4u);
        float *rt = (float *)malloc(tot * 4u);
        float *pc = (float *)malloc(tot * 4u), *tc = (float *)malloc(tot * 4u), *bc = (float *)malloc(C * 8u * 4u);
        for (uint32_t c = 0u; c < C; c++) {
            float *cf = cfg + c * 8u;
            cf[0] = 0.078f; cf[1] = 0.43f; cf[2] = 3.6f; cf[3] = 1.56f;
            cf[4] = 2.89e-5f; cf[5] = -0.05f - 0.005f * (float)c; cf[6] = -1.2f; cf[7] = 1.0e-5f;
            for (uint32_t k = 0u; k < N; k++) {
                psi[c * N + k] = -1.2f;
                rt[c * N + k] = (k >= N / 2u) ? 1.0e-7f : 0.0f;
            }
        }
        bm_hydro_richards_params pm = bm_hydro_richards_params_default(C, N, Nt, 0.03f, 20.0f);
        pm.max_picard = 12u; pm.tol = 1e-6f;
        CHECK(bm_cpu_hydro_richards_f32(psi, cfg, rt, pc, tc, bc, &pm, NULL) == BM_OK);

        id<MTLBuffer> bp = make_shared_f32(dev, psi, tot), bcfg = make_shared_f32(dev, cfg, C * 8u);
        id<MTLBuffer> brt = make_shared_f32(dev, rt, tot);
        id<MTLBuffer> bpo = make_shared_f32(dev, NULL, tot), bto = make_shared_f32(dev, NULL, tot);
        id<MTLBuffer> bbal = make_shared_f32(dev, NULL, C * 8u);

        for (int mi = 0; mi < 4; mi++) {
            bm_hydro_info im = {0};
            CHECK(bm_gpu_hydro_richards_f32(ctxs[mi], hb0(bp), hb0(bcfg), hb0(brt), hb0(bpo), hb0(bto), hb0(bbal),
                                            &pm, &im) == BM_OK);
            CHECK(rel_l2_f32((const float *)bpo.contents, pc, tot) < 1.0e-4);
            CHECK(rel_l2_f32((const float *)bto.contents, tc, tot) < 1.0e-4);
            CHECK(bm_gpu_hydro_richards_f32(ctxs[mi], hb0(bp), hb0(bcfg), hbn(), hb0(bpo), hb0(bto), hbn(),
                                            &pm, NULL) == BM_OK);
        }
        free(psi); free(cfg); free(rt); free(pc); free(tc); free(bc);
    }

    // 3b. Richards Global Fallback tier (N = 300 > 256)
    {
        const uint32_t C = 4u, N = 300u, Nt = 6u, tot = C * N;
        float *psi = (float *)malloc(tot * 4u), *cfg = (float *)malloc(C * 8u * 4u);
        float *pc = (float *)malloc(tot * 4u), *tc = (float *)malloc(tot * 4u);
        for (uint32_t c = 0u; c < C; c++) {
            float *cf = cfg + c * 8u;
            cf[0] = 0.078f; cf[1] = 0.43f; cf[2] = 3.6f; cf[3] = 1.56f;
            cf[4] = 2.89e-5f; cf[5] = -0.05f; cf[6] = -1.2f; cf[7] = 0.0f;
            for (uint32_t k = 0u; k < N; k++) psi[c * N + k] = -1.2f;
        }
        bm_hydro_richards_params pm = bm_hydro_richards_params_default(C, N, Nt, 0.02f, 15.0f);
        CHECK(bm_cpu_hydro_richards_f32(psi, cfg, NULL, pc, tc, NULL, &pm, NULL) == BM_OK);
        id<MTLBuffer> bp = make_shared_f32(dev, psi, tot), bcfg = make_shared_f32(dev, cfg, C * 8u);
        id<MTLBuffer> bpo = make_shared_f32(dev, NULL, tot), bto = make_shared_f32(dev, NULL, tot);
        bm_hydro_info ig = {0};
        CHECK(bm_gpu_hydro_richards_f32(ctx_gpu, hb0(bp), hb0(bcfg), hbn(), hb0(bpo), hb0(bto), hbn(),
                                        &pm, &ig) == BM_OK);
        CHECK(rel_l2_f32((const float *)bpo.contents, pc, tot) < 1.0e-5);
        CHECK(rel_l2_f32((const float *)bto.contents, tc, tot) < 1.0e-5);
        free(psi); free(cfg); free(pc); free(tc);
    }

    // 4. Aquifer: Confined PCG + RB-SOR + Unconfined Dupuit-Boussinesq
    {
        const uint32_t nx = 32u, ny = 32u, n = nx * ny;
        float *hi = (float *)malloc(n * 4u), *tk = (float *)malloc(n * 4u), *zb = (float *)malloc(n * 4u);
        float *wi = (float *)malloc(n * 4u), *bc = (float *)malloc(n * 4u);
        float *rc = (float *)malloc(n * 4u), *rs = (float *)malloc(n * 4u);
        float *hc = (float *)malloc(n * 4u), *qxc = (float *)malloc(n * 4u), *qyc = (float *)malloc(n * 4u);
        float sum_c[8];
        for (uint32_t j = 0u; j < ny; j++) {
            for (uint32_t i = 0u; i < nx; i++) {
                uint32_t idx = j * nx + i;
                hi[idx] = 15.0f - 4.0f * ((float)i / (float)(nx - 1u));
                tk[idx] = 5.0e-3f * (1.0f + 0.25f * sinf((float)i * 0.2f));
                zb[idx] = 2.0f;
                wi[idx] = (i == 16u && j == 16u) ? -2.0e-4f : 0.0f;
                bc[idx] = (i == 0u || i + 1u == nx) ? 1.0f : 0.0f;
                rc[idx] = (j == 10u) ? 1.0e-5f : 0.0f;
                rs[idx] = 13.0f;
            }
        }
        id<MTLBuffer> bhi = make_shared_f32(dev, hi, n), btk = make_shared_f32(dev, tk, n);
        id<MTLBuffer> bzb = make_shared_f32(dev, zb, n), bwi = make_shared_f32(dev, wi, n);
        id<MTLBuffer> bbc = make_shared_f32(dev, bc, n), brc = make_shared_f32(dev, rc, n);
        id<MTLBuffer> brs = make_shared_f32(dev, rs, n);
        id<MTLBuffer> bho = make_shared_f32(dev, NULL, n), bqxo = make_shared_f32(dev, NULL, n);
        id<MTLBuffer> bqyo = make_shared_f32(dev, NULL, n), bsum = make_shared_f32(dev, NULL, 8u);

        bm_hydro_aquifer_params pm = bm_hydro_aquifer_params_default(nx, ny, 200u, 10.0f, 10.0f, 500.0f);
        pm.storage_s = 1.0e-3f; pm.n_steps = 3u; pm.tol = 1.0e-7f;
        CHECK(bm_cpu_hydro_aquifer_f32(hi, tk, NULL, wi, bc, rc, rs, hc, qxc, qyc, sum_c, &pm, NULL) == BM_OK);
        bm_hydro_info ig = {0};
        CHECK(bm_gpu_hydro_aquifer_f32(ctx_gpu, hb0(bhi), hb0(btk), hbn(), hb0(bwi), hb0(bbc), hb0(brc), hb0(brs),
                                       hb0(bho), hb0(bqxo), hb0(bqyo), hb0(bsum), &pm, &ig) == BM_OK);
        CHECK(rel_l2_f32((const float *)bho.contents, hc, n) < 1.0e-5);
        CHECK(rel_l2_f32((const float *)bqxo.contents, qxc, n) < 1.0e-4);
        CHECK(rel_l2_f32((const float *)bqyo.contents, qyc, n) < 1.0e-4);

        // Unconfined Dupuit-Boussinesq PCG + info == NULL
        pm.flags = BM_HYDRO_AQUIFER_FLAG_UNCONFINED | BM_HYDRO_AQUIFER_FLAG_STEADY;
        pm.n_picard = 10u; pm.n_steps = 1u;
        CHECK(bm_cpu_hydro_aquifer_f32(hi, tk, zb, wi, bc, NULL, NULL, hc, NULL, NULL, NULL, &pm, NULL) == BM_OK);
        CHECK(bm_gpu_hydro_aquifer_f32(ctx_gpu, hb0(bhi), hb0(btk), hb0(bzb), hb0(bwi), hb0(bbc), hbn(), hbn(),
                                       hb0(bho), hbn(), hbn(), hbn(), &pm, NULL) == BM_OK);
        CHECK(rel_l2_f32((const float *)bho.contents, hc, n) < 1.0e-5);

        // RB-SOR
        pm.flags = BM_HYDRO_AQUIFER_FLAG_RB_SOR | BM_HYDRO_AQUIFER_FLAG_STEADY;
        pm.n_iters = 200u; pm.omega_sor = 1.6f;
        CHECK(bm_cpu_hydro_aquifer_f32(hi, tk, NULL, wi, bc, NULL, NULL, hc, NULL, NULL, NULL, &pm, NULL) == BM_OK);
        CHECK(bm_gpu_hydro_aquifer_f32(ctx_gpu, hb0(bhi), hb0(btk), hbn(), hb0(bwi), hb0(bbc), hbn(), hbn(),
                                       hb0(bho), hbn(), hbn(), hbn(), &pm, &ig) == BM_OK);
        CHECK(rel_l2_f32((const float *)bho.contents, hc, n) < 1.0e-5);

        free(hi); free(tk); free(zb); free(wi); free(bc); free(rc); free(rs);
        free(hc); free(qxc); free(qyc);
    }

    // 5. Runoff across CPU, GPU, HETERO, AUTO (constant & variable MC)
    {
        const uint32_t B = 64u, Nt = 96u, tot = B * Nt;
        float *pr = (float *)malloc(tot * 4u), *tm = (float *)malloc(tot * 4u);
        float *cfg = (float *)calloc(B * 16u, 4u);
        float *qc = (float *)malloc(tot * 4u), *roc = (float *)malloc(tot * 4u);
        float *swc = (float *)malloc(tot * 4u), *stc = (float *)malloc(B * 8u * 4u);
        for (uint32_t b = 0u; b < B; b++) {
            float *cf = cfg + b * 16u;
            cf[0] = 70.0f + 0.3f * (float)b; cf[1] = 0.2f; cf[2] = 0.0f; cf[3] = 0.5f;
            cf[4] = 1.5f; cf[5] = 6.0f; cf[6] = 4.0f; cf[7] = 2.0f; cf[8] = 1.0f;
            cf[9] = 1.0f; cf[10] = 2.5f; cf[11] = 0.2f; cf[12] = 0.2f; cf[13] = 10.0f; cf[14] = 254.0f;
            for (uint32_t t = 0u; t < Nt; t++) {
                pr[b * Nt + t] = (t < 30u) ? (3.0f + 2.0f * sinf((float)t * 0.3f)) : 0.0f;
                tm[b * Nt + t] = -2.0f + 0.25f * (float)t;
            }
        }
        bm_hydro_runoff_params pm = bm_hydro_runoff_params_default(B, Nt, 0.5f);
        CHECK(bm_cpu_hydro_runoff_f32(pr, tm, cfg, qc, roc, swc, stc, &pm, NULL) == BM_OK);

        id<MTLBuffer> bpr = make_shared_f32(dev, pr, tot), btm = make_shared_f32(dev, tm, tot);
        id<MTLBuffer> bcfg = make_shared_f32(dev, cfg, B * 16u);
        id<MTLBuffer> bqo = make_shared_f32(dev, NULL, tot), bro = make_shared_f32(dev, NULL, tot);
        id<MTLBuffer> bsw = make_shared_f32(dev, NULL, tot), bst = make_shared_f32(dev, NULL, B * 8u);

        for (int mi = 0; mi < 4; mi++) {
            bm_hydro_info im = {0};
            CHECK(bm_gpu_hydro_runoff_f32(ctxs[mi], hb0(bpr), hb0(btm), hb0(bcfg), hb0(bqo), hb0(bro), hb0(bsw), hb0(bst),
                                          &pm, &im) == BM_OK);
            CHECK(rel_l2_f32((const float *)bqo.contents, qc, tot) < 1.0e-5);
            CHECK(rel_l2_f32((const float *)bro.contents, roc, tot) < 1.0e-5);
            CHECK(rel_l2_f32((const float *)bsw.contents, swc, tot) < 1.0e-5);
            CHECK(rel_l2_f32((const float *)bst.contents, stc, B * 8u) < 1.0e-4);
            CHECK(bm_gpu_hydro_runoff_f32(ctxs[mi], hb0(bpr), hb0(btm), hb0(bcfg), hb0(bqo), hbn(), hbn(), hbn(),
                                          &pm, NULL) == BM_OK);
        }
        pm.flags = BM_HYDRO_RUNOFF_FLAG_VAR_MC;
        CHECK(bm_cpu_hydro_runoff_f32(pr, tm, cfg, qc, NULL, NULL, NULL, &pm, NULL) == BM_OK);
        CHECK(bm_gpu_hydro_runoff_f32(ctx_gpu, hb0(bpr), hb0(btm), hb0(bcfg), hb0(bqo), hbn(), hbn(), hbn(),
                                      &pm, NULL) == BM_OK);
        CHECK(rel_l2_f32((const float *)bqo.contents, qc, tot) < 1.0e-5);

        free(pr); free(tm); free(cfg); free(qc); free(roc); free(swc); free(stc);
    }

    // 6. Sediment across CPU vs GPU (minmod + van Leer + periodic)
    {
        const uint32_t nx = 32u, ny = 32u, n = nx * ny, steps = 16u;
        float *hi = (float *)malloc(n * 4u), *ui = (float *)malloc(n * 4u), *vi = (float *)malloc(n * 4u);
        float *ci = (float *)malloc(n * 4u), *zi = (float *)malloc(n * 4u);
        float *cc = (float *)malloc(n * 4u), *zc = (float *)malloc(n * 4u);
        float *qbxc = (float *)malloc(n * 4u), *qbyc = (float *)malloc(n * 4u), sum_c[8];
        for (uint32_t j = 0u; j < ny; j++) {
            for (uint32_t i = 0u; i < nx; i++) {
                uint32_t idx = j * nx + i;
                hi[idx] = 2.0f;
                ui[idx] = 1.8f + 0.3f * sinf((float)i * 0.25f);
                vi[idx] = 0.25f * cosf((float)j * 0.25f);
                ci[idx] = expf(-0.05f * ((float)i - 15.0f) * ((float)i - 15.0f)
                               - 0.05f * ((float)j - 15.0f) * ((float)j - 15.0f));
                zi[idx] = 0.5f + 0.05f * sinf((float)i * 0.2f);
            }
        }
        bm_hydro_sediment_params pm = bm_hydro_sediment_params_default(nx, ny, steps, 1.0f, 1.0f, 0.02f);
        pm.d_long = 0.4f; pm.d_trans = 0.15f; pm.k_decay = 0.05f;
        pm.manning_n = 0.03f; pm.d50 = 1.0e-3f; pm.beta_slope = 0.5f;
        CHECK(bm_cpu_hydro_sediment_f32(hi, ui, vi, ci, zi, cc, zc, qbxc, qbyc, sum_c, &pm, NULL) == BM_OK);

        id<MTLBuffer> bh = make_shared_f32(dev, hi, n), bu = make_shared_f32(dev, ui, n);
        id<MTLBuffer> bv = make_shared_f32(dev, vi, n), bc = make_shared_f32(dev, ci, n);
        id<MTLBuffer> bz = make_shared_f32(dev, zi, n);
        id<MTLBuffer> bco = make_shared_f32(dev, NULL, n), bzo = make_shared_f32(dev, NULL, n);
        id<MTLBuffer> bqx = make_shared_f32(dev, NULL, n), bqy = make_shared_f32(dev, NULL, n);
        id<MTLBuffer> bsum = make_shared_f32(dev, NULL, 8u);

        bm_hydro_info ig = {0};
        CHECK(bm_gpu_hydro_sediment_f32(ctx_gpu, hb0(bh), hb0(bu), hb0(bv), hb0(bc), hb0(bz),
                                        hb0(bco), hb0(bzo), hb0(bqx), hb0(bqy), hb0(bsum), &pm, &ig) == BM_OK);
        CHECK(rel_l2_f32((const float *)bco.contents, cc, n) < 1.0e-5);
        CHECK(rel_l2_f32((const float *)bzo.contents, zc, n) < 1.0e-5);
        CHECK(rel_l2_f32((const float *)bqx.contents, qbxc, n) < 1.0e-5);
        CHECK(rel_l2_f32((const float *)bqy.contents, qbyc, n) < 1.0e-5);
        CHECK(rel_l2_f32((const float *)bsum.contents, sum_c, 8u) < 1.0e-4);

        pm.flags = BM_HYDRO_SED_FLAG_VAN_LEER | BM_HYDRO_SED_FLAG_PERIODIC;
        CHECK(bm_cpu_hydro_sediment_f32(hi, ui, vi, ci, zi, cc, zc, NULL, NULL, NULL, &pm, NULL) == BM_OK);
        CHECK(bm_gpu_hydro_sediment_f32(ctx_gpu, hb0(bh), hb0(bu), hb0(bv), hb0(bc), hb0(bz),
                                        hb0(bco), hb0(bzo), hbn(), hbn(), hbn(), &pm, NULL) == BM_OK);
        CHECK(rel_l2_f32((const float *)bco.contents, cc, n) < 1.0e-5);
        CHECK(rel_l2_f32((const float *)bzo.contents, zc, n) < 1.0e-5);

        free(hi); free(ui); free(vi); free(ci); free(zi);
        free(cc); free(zc); free(qbxc); free(qbyc);
    }
}

// ---------------------------------------------------------------------------
// HW 2: check_range Before CPU Dispatch + Strict 4-Mode MTLStorageModePrivate
//       Matrix (CPU/HETERO reject -> BM_ERR_ARG; GPU/AUTO valid + RANGE +
//       NONFINITE + simultaneous RANGE+NONFINITE at info == NULL)
// ---------------------------------------------------------------------------

static void test_hw_validation_and_private(bm_gpu_hydro *ctxs[4], id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    bm_gpu_hydro *ctx_cpu = ctxs[0];
    bm_gpu_hydro *ctx_gpu = ctxs[1];
    bm_gpu_hydro *ctx_het = ctxs[2];
    bm_gpu_hydro *ctx_auto = ctxs[3];

    // Strict check_range BEFORE if (eff == BM_HYDRO_CPU) (short buf, offset wrap, overlap)
    {
        id<MTLBuffer> tiny = make_shared_f32(dev, NULL, 4u);
        id<MTLBuffer> ok = make_shared_f32(dev, NULL, 64u);
        bm_hydro_swe2d_params sw = bm_hydro_swe2d_params_default(8u, 8u, 2u, 1.0f, 1.0f, 0.02f);
        CHECK(bm_gpu_hydro_swe2d_f32(ctx_cpu, hb0(tiny), hb0(ok), hb0(ok), hb0(ok), hbn(), hbn(),
                                     hb0(ok), hb0(ok), hb0(ok), hbn(), &sw, NULL) == BM_ERR_ARG);
        CHECK(bm_gpu_hydro_swe2d_f32(ctx_cpu, hb(ok, SIZE_MAX - 8u), hb0(ok), hb0(ok), hb0(ok), hbn(), hbn(),
                                     hb0(ok), hb0(ok), hb0(ok), hbn(), &sw, NULL) == BM_ERR_ARG);
        CHECK(bm_gpu_hydro_swe2d_f32(ctx_cpu, hb0(ok), hb0(ok), hb0(ok), hb0(ok), hbn(), hbn(),
                                     hb0(ok), hb0(ok), hb0(ok), hbn(), &sw, NULL) == BM_ERR_ARG);

        bm_hydro_runoff_params rp = bm_hydro_runoff_params_default(4u, 16u, 1.0f);
        CHECK(bm_gpu_hydro_runoff_f32(ctx_cpu, hb0(tiny), hb0(ok), hb0(ok), hb0(ok), hbn(), hbn(), hbn(),
                                      &rp, NULL) == BM_ERR_ARG);
        CHECK(bm_gpu_hydro_runoff_f32(ctx_cpu, hb(ok, SIZE_MAX - 4u), hb0(ok), hb0(ok), hb0(ok), hbn(), hbn(), hbn(),
                                      &rp, NULL) == BM_ERR_ARG);
    }

    // Pillar 1: SWE2D 4-Mode Private Matrix
    {
        const uint32_t n = 64u;
        float h_ok[64], h_rng[64], h_nan[64], h_both[64], zero_v[64], hc[64], qxc[64], qyc[64], out_p[64];
        for (uint32_t i = 0u; i < n; i++) { h_ok[i] = 1.0f; zero_v[i] = 0.0f; }
        memcpy(h_rng, h_ok, sizeof h_ok); h_rng[3] = -1.0f;
        memcpy(h_nan, h_ok, sizeof h_ok); h_nan[51] = NAN;
        memcpy(h_both, h_ok, sizeof h_ok); h_both[3] = -1.0f; h_both[51] = NAN;

        bm_hydro_swe2d_params pm = bm_hydro_swe2d_params_default(8u, 8u, 4u, 1.0f, 1.0f, 0.02f);
        CHECK(bm_cpu_hydro_swe2d_f32(h_ok, zero_v, zero_v, zero_v, NULL, NULL, hc, qxc, qyc, NULL, &pm, NULL) == BM_OK);

        id<MTLBuffer> b_z = make_private_f32(dev, q, zero_v, n);
        id<MTLBuffer> bo1 = make_private_f32(dev, q, NULL, n);
        id<MTLBuffer> bo2 = make_private_f32(dev, q, NULL, n);
        id<MTLBuffer> bo3 = make_private_f32(dev, q, NULL, n);
        id<MTLBuffer> bh_ok = make_private_f32(dev, q, h_ok, n);

        // CPU & HETERO reject Private with BM_ERR_ARG
        CHECK(bm_gpu_hydro_swe2d_f32(ctx_cpu, hb0(bh_ok), hb0(b_z), hb0(b_z), hb0(b_z), hbn(), hbn(),
                                     hb0(bo1), hb0(bo2), hb0(bo3), hbn(), &pm, NULL) == BM_ERR_ARG);
        CHECK(bm_gpu_hydro_swe2d_f32(ctx_het, hb0(bh_ok), hb0(b_z), hb0(b_z), hb0(b_z), hbn(), hbn(),
                                     hb0(bo1), hb0(bo2), hb0(bo3), hbn(), &pm, NULL) == BM_ERR_ARG);
        // AUTO & GPU accept Private
        CHECK(bm_gpu_hydro_swe2d_f32(ctx_auto, hb0(bh_ok), hb0(b_z), hb0(b_z), hb0(b_z), hbn(), hbn(),
                                     hb0(bo1), hb0(bo2), hb0(bo3), hbn(), &pm, NULL) == BM_OK);
        read_private_f32(dev, q, bo1, out_p, n);
        CHECK(rel_l2_f32(out_p, hc, n) < 1.0e-5);

        id<MTLBuffer> bh_rng = make_private_f32(dev, q, h_rng, n);
        CHECK(bm_gpu_hydro_swe2d_f32(ctx_gpu, hb0(bh_rng), hb0(b_z), hb0(b_z), hb0(b_z), hbn(), hbn(),
                                     hb0(bo1), hb0(bo2), hb0(bo3), hbn(), &pm, NULL) == BM_ERR_RANGE);
        id<MTLBuffer> bh_nan = make_private_f32(dev, q, h_nan, n);
        CHECK(bm_gpu_hydro_swe2d_f32(ctx_gpu, hb0(bh_nan), hb0(b_z), hb0(b_z), hb0(b_z), hbn(), hbn(),
                                     hb0(bo1), hb0(bo2), hb0(bo3), hbn(), &pm, NULL) == BM_ERR_NONFINITE);
        id<MTLBuffer> bh_both = make_private_f32(dev, q, h_both, n);
        CHECK(bm_gpu_hydro_swe2d_f32(ctx_gpu, hb0(bh_both), hb0(b_z), hb0(b_z), hb0(b_z), hbn(), hbn(),
                                     hb0(bo1), hb0(bo2), hb0(bo3), hbn(), &pm, NULL) == BM_ERR_NONFINITE);
    }

    // Pillar 2: Saint-Venant 4-Mode Private Matrix
    {
        const uint32_t R = 4u, N = 16u, tot = R * N;
        float y_ok[64], y_rng[64], y_nan[64], y_both[64], q_v[64], cfg[32], yc[64], qc[64], out_p[64];
        for (uint32_t r = 0u; r < R; r++) {
            float *cf = cfg + r * 8u;
            cf[0] = 5.0f; cf[1] = 1.0f; cf[2] = 0.001f; cf[3] = 0.025f;
            cf[4] = 10.0f; cf[5] = 0.0f; cf[6] = 0.0f; cf[7] = 0.0f;
            for (uint32_t i = 0u; i < N; i++) { y_ok[r * N + i] = 1.2f; q_v[r * N + i] = 10.0f; }
        }
        memcpy(y_rng, y_ok, sizeof y_ok); y_rng[2] = -0.5f;
        memcpy(y_nan, y_ok, sizeof y_ok); y_nan[50] = NAN;
        memcpy(y_both, y_ok, sizeof y_ok); y_both[2] = -0.5f; y_both[50] = NAN;

        bm_hydro_saint_venant_params pm = bm_hydro_saint_venant_params_default(R, N, 6u, 5.0f, 0.1f);
        CHECK(bm_cpu_hydro_saint_venant_f32(y_ok, q_v, cfg, NULL, NULL, NULL, NULL, yc, qc, NULL, &pm, NULL) == BM_OK);

        id<MTLBuffer> bq = make_private_f32(dev, q, q_v, tot), bcfg = make_private_f32(dev, q, cfg, R * 8u);
        id<MTLBuffer> byo = make_private_f32(dev, q, NULL, tot), bqo = make_private_f32(dev, q, NULL, tot);
        id<MTLBuffer> by_ok = make_private_f32(dev, q, y_ok, tot);

        CHECK(bm_gpu_hydro_saint_venant_f32(ctx_cpu, hb0(by_ok), hb0(bq), hb0(bcfg), hbn(), hbn(), hbn(), hbn(),
                                            hb0(byo), hb0(bqo), hbn(), &pm, NULL) == BM_ERR_ARG);
        CHECK(bm_gpu_hydro_saint_venant_f32(ctx_het, hb0(by_ok), hb0(bq), hb0(bcfg), hbn(), hbn(), hbn(), hbn(),
                                            hb0(byo), hb0(bqo), hbn(), &pm, NULL) == BM_ERR_ARG);
        CHECK(bm_gpu_hydro_saint_venant_f32(ctx_auto, hb0(by_ok), hb0(bq), hb0(bcfg), hbn(), hbn(), hbn(), hbn(),
                                            hb0(byo), hb0(bqo), hbn(), &pm, NULL) == BM_OK);
        read_private_f32(dev, q, byo, out_p, tot);
        CHECK(rel_l2_f32(out_p, yc, tot) < 1.0e-5);

        id<MTLBuffer> by_rng = make_private_f32(dev, q, y_rng, tot);
        CHECK(bm_gpu_hydro_saint_venant_f32(ctx_gpu, hb0(by_rng), hb0(bq), hb0(bcfg), hbn(), hbn(), hbn(), hbn(),
                                            hb0(byo), hb0(bqo), hbn(), &pm, NULL) == BM_ERR_RANGE);
        id<MTLBuffer> by_nan = make_private_f32(dev, q, y_nan, tot);
        CHECK(bm_gpu_hydro_saint_venant_f32(ctx_gpu, hb0(by_nan), hb0(bq), hb0(bcfg), hbn(), hbn(), hbn(), hbn(),
                                            hb0(byo), hb0(bqo), hbn(), &pm, NULL) == BM_ERR_NONFINITE);
        id<MTLBuffer> by_both = make_private_f32(dev, q, y_both, tot);
        CHECK(bm_gpu_hydro_saint_venant_f32(ctx_gpu, hb0(by_both), hb0(bq), hb0(bcfg), hbn(), hbn(), hbn(), hbn(),
                                            hb0(byo), hb0(bqo), hbn(), &pm, NULL) == BM_ERR_NONFINITE);
    }

    // Pillar 3: Richards 4-Mode Private Matrix
    {
        const uint32_t C = 4u, N = 16u, tot = C * N;
        float psi_ok[64], psi_nan[64], cfg_ok[32], cfg_rng[32], pc[64], tc[64], out_p[64];
        for (uint32_t c = 0u; c < C; c++) {
            float *cf = cfg_ok + c * 8u;
            cf[0] = 0.08f; cf[1] = 0.43f; cf[2] = 3.6f; cf[3] = 1.56f;
            cf[4] = 2.89e-5f; cf[5] = -0.1f; cf[6] = -1.0f; cf[7] = 0.0f;
            for (uint32_t k = 0u; k < N; k++) psi_ok[c * N + k] = -1.0f;
        }
        memcpy(cfg_rng, cfg_ok, sizeof cfg_ok); cfg_rng[4] = -1.0f;
        memcpy(psi_nan, psi_ok, sizeof psi_ok); psi_nan[55] = NAN;

        bm_hydro_richards_params pm = bm_hydro_richards_params_default(C, N, 6u, 0.04f, 15.0f);
        CHECK(bm_cpu_hydro_richards_f32(psi_ok, cfg_ok, NULL, pc, tc, NULL, &pm, NULL) == BM_OK);

        id<MTLBuffer> bp_ok = make_private_f32(dev, q, psi_ok, tot);
        id<MTLBuffer> bp_nan = make_private_f32(dev, q, psi_nan, tot);
        id<MTLBuffer> bc_ok = make_private_f32(dev, q, cfg_ok, C * 8u);
        id<MTLBuffer> bc_rng = make_private_f32(dev, q, cfg_rng, C * 8u);
        id<MTLBuffer> bpo = make_private_f32(dev, q, NULL, tot), bto = make_private_f32(dev, q, NULL, tot);

        CHECK(bm_gpu_hydro_richards_f32(ctx_cpu, hb0(bp_ok), hb0(bc_ok), hbn(), hb0(bpo), hb0(bto), hbn(), &pm, NULL) == BM_ERR_ARG);
        CHECK(bm_gpu_hydro_richards_f32(ctx_het, hb0(bp_ok), hb0(bc_ok), hbn(), hb0(bpo), hb0(bto), hbn(), &pm, NULL) == BM_ERR_ARG);
        CHECK(bm_gpu_hydro_richards_f32(ctx_auto, hb0(bp_ok), hb0(bc_ok), hbn(), hb0(bpo), hb0(bto), hbn(), &pm, NULL) == BM_OK);
        read_private_f32(dev, q, bpo, out_p, tot);
        CHECK(rel_l2_f32(out_p, pc, tot) < 1.0e-4);

        CHECK(bm_gpu_hydro_richards_f32(ctx_gpu, hb0(bp_ok), hb0(bc_rng), hbn(), hb0(bpo), hb0(bto), hbn(), &pm, NULL) == BM_ERR_RANGE);
        CHECK(bm_gpu_hydro_richards_f32(ctx_gpu, hb0(bp_nan), hb0(bc_ok), hbn(), hb0(bpo), hb0(bto), hbn(), &pm, NULL) == BM_ERR_NONFINITE);
        CHECK(bm_gpu_hydro_richards_f32(ctx_gpu, hb0(bp_nan), hb0(bc_rng), hbn(), hb0(bpo), hb0(bto), hbn(), &pm, NULL) == BM_ERR_NONFINITE);
    }

    // Pillar 4: Aquifer 4-Mode Private Matrix
    {
        const uint32_t n = 64u;
        float hi[64], tk_ok[64], tk_rng[64], tk_nan[64], tk_both[64], bc[64], hc[64], out_p[64];
        for (uint32_t i = 0u; i < n; i++) {
            hi[i] = 10.0f; tk_ok[i] = 0.01f;
            bc[i] = ((i % 8u) == 0u || (i % 8u) == 7u) ? 1.0f : 0.0f;
        }
        memcpy(tk_rng, tk_ok, sizeof tk_ok); tk_rng[5] = -0.01f;
        memcpy(tk_nan, tk_ok, sizeof tk_ok); tk_nan[42] = NAN;
        memcpy(tk_both, tk_ok, sizeof tk_ok); tk_both[5] = -0.01f; tk_both[42] = NAN;

        bm_hydro_aquifer_params pm = bm_hydro_aquifer_params_default(8u, 8u, 64u, 10.0f, 10.0f, 500.0f);
        CHECK(bm_cpu_hydro_aquifer_f32(hi, tk_ok, NULL, NULL, bc, NULL, NULL, hc, NULL, NULL, NULL, &pm, NULL) == BM_OK);

        id<MTLBuffer> bhi = make_private_f32(dev, q, hi, n), bbc = make_private_f32(dev, q, bc, n);
        id<MTLBuffer> bho = make_private_f32(dev, q, NULL, n);
        id<MTLBuffer> bt_ok = make_private_f32(dev, q, tk_ok, n);

        CHECK(bm_gpu_hydro_aquifer_f32(ctx_cpu, hb0(bhi), hb0(bt_ok), hbn(), hbn(), hb0(bbc), hbn(), hbn(),
                                       hb0(bho), hbn(), hbn(), hbn(), &pm, NULL) == BM_ERR_ARG);
        CHECK(bm_gpu_hydro_aquifer_f32(ctx_het, hb0(bhi), hb0(bt_ok), hbn(), hbn(), hb0(bbc), hbn(), hbn(),
                                       hb0(bho), hbn(), hbn(), hbn(), &pm, NULL) == BM_ERR_ARG);
        CHECK(bm_gpu_hydro_aquifer_f32(ctx_auto, hb0(bhi), hb0(bt_ok), hbn(), hbn(), hb0(bbc), hbn(), hbn(),
                                       hb0(bho), hbn(), hbn(), hbn(), &pm, NULL) == BM_OK);
        read_private_f32(dev, q, bho, out_p, n);
        CHECK(rel_l2_f32(out_p, hc, n) < 1.0e-5);

        id<MTLBuffer> bt_rng = make_private_f32(dev, q, tk_rng, n);
        CHECK(bm_gpu_hydro_aquifer_f32(ctx_gpu, hb0(bhi), hb0(bt_rng), hbn(), hbn(), hb0(bbc), hbn(), hbn(),
                                       hb0(bho), hbn(), hbn(), hbn(), &pm, NULL) == BM_ERR_RANGE);
        id<MTLBuffer> bt_nan = make_private_f32(dev, q, tk_nan, n);
        CHECK(bm_gpu_hydro_aquifer_f32(ctx_gpu, hb0(bhi), hb0(bt_nan), hbn(), hbn(), hb0(bbc), hbn(), hbn(),
                                       hb0(bho), hbn(), hbn(), hbn(), &pm, NULL) == BM_ERR_NONFINITE);
        id<MTLBuffer> bt_both = make_private_f32(dev, q, tk_both, n);
        CHECK(bm_gpu_hydro_aquifer_f32(ctx_gpu, hb0(bhi), hb0(bt_both), hbn(), hbn(), hb0(bbc), hbn(), hbn(),
                                       hb0(bho), hbn(), hbn(), hbn(), &pm, NULL) == BM_ERR_NONFINITE);
    }

    // Pillar 5: Runoff 4-Mode Private Matrix
    {
        const uint32_t B = 4u, Nt = 32u, tot = B * Nt;
        float pr_ok[128], pr_rng[128], pr_nan[128], pr_both[128], tm[128], cfg[64], qc[128], out_p[128];
        memset(cfg, 0, sizeof cfg);
        for (uint32_t b = 0u; b < B; b++) {
            cfg[b * 16u + 0u] = 75.0f; cfg[b * 16u + 1u] = 0.2f; cfg[b * 16u + 6u] = 3.0f;
            cfg[b * 16u + 7u] = 1.0f; cfg[b * 16u + 8u] = 1.0f; cfg[b * 16u + 10u] = 2.0f;
            cfg[b * 16u + 11u] = 0.2f;
            for (uint32_t t = 0u; t < Nt; t++) { pr_ok[b * Nt + t] = 5.0f; tm[b * Nt + t] = 10.0f; }
        }
        memcpy(pr_rng, pr_ok, sizeof pr_ok); pr_rng[4] = -2.0f;
        memcpy(pr_nan, pr_ok, sizeof pr_ok); pr_nan[115] = NAN;
        memcpy(pr_both, pr_ok, sizeof pr_ok); pr_both[4] = -2.0f; pr_both[115] = NAN;

        bm_hydro_runoff_params pm = bm_hydro_runoff_params_default(B, Nt, 1.0f);
        CHECK(bm_cpu_hydro_runoff_f32(pr_ok, tm, cfg, qc, NULL, NULL, NULL, &pm, NULL) == BM_OK);

        id<MTLBuffer> btm = make_private_f32(dev, q, tm, tot), bcfg = make_private_f32(dev, q, cfg, B * 16u);
        id<MTLBuffer> bqo = make_private_f32(dev, q, NULL, tot);
        id<MTLBuffer> bp_ok = make_private_f32(dev, q, pr_ok, tot);

        CHECK(bm_gpu_hydro_runoff_f32(ctx_cpu, hb0(bp_ok), hb0(btm), hb0(bcfg), hb0(bqo), hbn(), hbn(), hbn(), &pm, NULL) == BM_ERR_ARG);
        CHECK(bm_gpu_hydro_runoff_f32(ctx_het, hb0(bp_ok), hb0(btm), hb0(bcfg), hb0(bqo), hbn(), hbn(), hbn(), &pm, NULL) == BM_ERR_ARG);
        CHECK(bm_gpu_hydro_runoff_f32(ctx_auto, hb0(bp_ok), hb0(btm), hb0(bcfg), hb0(bqo), hbn(), hbn(), hbn(), &pm, NULL) == BM_OK);
        read_private_f32(dev, q, bqo, out_p, tot);
        CHECK(rel_l2_f32(out_p, qc, tot) < 1.0e-5);

        id<MTLBuffer> bp_rng = make_private_f32(dev, q, pr_rng, tot);
        CHECK(bm_gpu_hydro_runoff_f32(ctx_gpu, hb0(bp_rng), hb0(btm), hb0(bcfg), hb0(bqo), hbn(), hbn(), hbn(), &pm, NULL) == BM_ERR_RANGE);
        id<MTLBuffer> bp_nan = make_private_f32(dev, q, pr_nan, tot);
        CHECK(bm_gpu_hydro_runoff_f32(ctx_gpu, hb0(bp_nan), hb0(btm), hb0(bcfg), hb0(bqo), hbn(), hbn(), hbn(), &pm, NULL) == BM_ERR_NONFINITE);
        id<MTLBuffer> bp_both = make_private_f32(dev, q, pr_both, tot);
        CHECK(bm_gpu_hydro_runoff_f32(ctx_gpu, hb0(bp_both), hb0(btm), hb0(bcfg), hb0(bqo), hbn(), hbn(), hbn(), &pm, NULL) == BM_ERR_NONFINITE);
    }

    // Pillar 6: Sediment 4-Mode Private Matrix
    {
        const uint32_t n = 64u;
        float hi[64], ui[64], vi[64], ci_ok[64], ci_rng[64], ci_nan[64], ci_both[64], zi[64];
        float cc[64], zc[64], out_p[64];
        for (uint32_t i = 0u; i < n; i++) {
            hi[i] = 2.0f; ui[i] = 0.5f; vi[i] = 0.1f; ci_ok[i] = 0.5f; zi[i] = 0.2f;
        }
        memcpy(ci_rng, ci_ok, sizeof ci_ok); ci_rng[7] = -1.0f;
        memcpy(ci_nan, ci_ok, sizeof ci_ok); ci_nan[60] = NAN;
        memcpy(ci_both, ci_ok, sizeof ci_ok); ci_both[7] = -1.0f; ci_both[60] = NAN;

        bm_hydro_sediment_params pm = bm_hydro_sediment_params_default(8u, 8u, 4u, 1.0f, 1.0f, 0.02f);
        CHECK(bm_cpu_hydro_sediment_f32(hi, ui, vi, ci_ok, zi, cc, zc, NULL, NULL, NULL, &pm, NULL) == BM_OK);

        id<MTLBuffer> bh = make_private_f32(dev, q, hi, n), bu = make_private_f32(dev, q, ui, n);
        id<MTLBuffer> bv = make_private_f32(dev, q, vi, n), bz = make_private_f32(dev, q, zi, n);
        id<MTLBuffer> bco = make_private_f32(dev, q, NULL, n), bzo = make_private_f32(dev, q, NULL, n);
        id<MTLBuffer> bc_ok = make_private_f32(dev, q, ci_ok, n);

        CHECK(bm_gpu_hydro_sediment_f32(ctx_cpu, hb0(bh), hb0(bu), hb0(bv), hb0(bc_ok), hb0(bz),
                                        hb0(bco), hb0(bzo), hbn(), hbn(), hbn(), &pm, NULL) == BM_ERR_ARG);
        CHECK(bm_gpu_hydro_sediment_f32(ctx_het, hb0(bh), hb0(bu), hb0(bv), hb0(bc_ok), hb0(bz),
                                        hb0(bco), hb0(bzo), hbn(), hbn(), hbn(), &pm, NULL) == BM_ERR_ARG);
        CHECK(bm_gpu_hydro_sediment_f32(ctx_auto, hb0(bh), hb0(bu), hb0(bv), hb0(bc_ok), hb0(bz),
                                        hb0(bco), hb0(bzo), hbn(), hbn(), hbn(), &pm, NULL) == BM_OK);
        read_private_f32(dev, q, bco, out_p, n);
        CHECK(rel_l2_f32(out_p, cc, n) < 1.0e-5);

        id<MTLBuffer> bc_rng = make_private_f32(dev, q, ci_rng, n);
        CHECK(bm_gpu_hydro_sediment_f32(ctx_gpu, hb0(bh), hb0(bu), hb0(bv), hb0(bc_rng), hb0(bz),
                                        hb0(bco), hb0(bzo), hbn(), hbn(), hbn(), &pm, NULL) == BM_ERR_RANGE);
        id<MTLBuffer> bc_nan = make_private_f32(dev, q, ci_nan, n);
        CHECK(bm_gpu_hydro_sediment_f32(ctx_gpu, hb0(bh), hb0(bu), hb0(bv), hb0(bc_nan), hb0(bz),
                                        hb0(bco), hb0(bzo), hbn(), hbn(), hbn(), &pm, NULL) == BM_ERR_NONFINITE);
        id<MTLBuffer> bc_both = make_private_f32(dev, q, ci_both, n);
        CHECK(bm_gpu_hydro_sediment_f32(ctx_gpu, hb0(bh), hb0(bu), hb0(bv), hb0(bc_both), hb0(bz),
                                        hb0(bco), hb0(bzo), hbn(), hbn(), hbn(), &pm, NULL) == BM_ERR_NONFINITE);
    }
}

// ---------------------------------------------------------------------------
// HW 3: Single-CB Chaining of All 6 _encode APIs at off4=4u with 0xA5 Canaries
//       + Pre-Encoder Atomicity + 8 Concurrent In-Flight CBs
// ---------------------------------------------------------------------------

static void test_hw_single_cb_encode_and_inflight(bm_gpu_hydro *ctx, id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    const size_t off4 = 4u;
    const size_t n64 = 64u, b64 = n64 * 4u, sum_b = BM_HYDRO_SUMMARY_WORDS * 4u;

    float swe_h[64], swe_z[64], sv_y[64], sv_q[64], sv_cfg[32];
    float rich_psi[64], rich_cfg[32], aq_h[64], aq_k[64], aq_bc[64];
    float run_pr[64], run_tm[64], run_cfg[64];
    float sed_h[64], sed_u[64], sed_v[64], sed_c[64], sed_z[64];
    memset(run_cfg, 0, sizeof run_cfg);
    for (uint32_t i = 0u; i < 64u; i++) {
        swe_h[i] = 1.2f + 0.1f * sinf((float)i * 0.2f);
        swe_z[i] = 0.0f;
        sv_y[i] = 1.4f; sv_q[i] = 12.0f;
        rich_psi[i] = -1.1f;
        aq_h[i] = 10.0f; aq_k[i] = 0.01f;
        aq_bc[i] = ((i % 8u) == 0u || (i % 8u) == 7u) ? 1.0f : 0.0f;
        run_pr[i] = 4.0f; run_tm[i] = 10.0f;
        sed_h[i] = 2.0f; sed_u[i] = 0.6f; sed_v[i] = 0.1f; sed_c[i] = 0.5f; sed_z[i] = 0.3f;
    }
    for (uint32_t r = 0u; r < 4u; r++) {
        sv_cfg[r*8+0] = 5.0f; sv_cfg[r*8+1] = 1.0f; sv_cfg[r*8+2] = 0.001f; sv_cfg[r*8+3] = 0.025f;
        sv_cfg[r*8+4] = 12.0f; sv_cfg[r*8+5] = 0.0f; sv_cfg[r*8+6] = 0.0f; sv_cfg[r*8+7] = 0.0f;
        rich_cfg[r*8+0] = 0.08f; rich_cfg[r*8+1] = 0.43f; rich_cfg[r*8+2] = 3.6f; rich_cfg[r*8+3] = 1.56f;
        rich_cfg[r*8+4] = 2.89e-5f; rich_cfg[r*8+5] = -0.05f; rich_cfg[r*8+6] = -1.1f; rich_cfg[r*8+7] = 0.0f;
        run_cfg[r*16+0] = 75.0f; run_cfg[r*16+1] = 0.2f; run_cfg[r*16+6] = 3.0f;
        run_cfg[r*16+7] = 1.0f; run_cfg[r*16+8] = 1.0f; run_cfg[r*16+10] = 2.0f; run_cfg[r*16+11] = 0.2f;
    }

    bm_hydro_swe2d_params pm_swe = bm_hydro_swe2d_params_default(8u, 8u, 4u, 1.0f, 1.0f, 0.02f);
    bm_hydro_saint_venant_params pm_sv = bm_hydro_saint_venant_params_default(4u, 16u, 6u, 5.0f, 0.1f);
    bm_hydro_richards_params pm_ri = bm_hydro_richards_params_default(4u, 16u, 4u, 0.04f, 15.0f);
    bm_hydro_aquifer_params pm_aq = bm_hydro_aquifer_params_default(8u, 8u, 40u, 10.0f, 10.0f, 500.0f);
    bm_hydro_runoff_params pm_ru = bm_hydro_runoff_params_default(4u, 16u, 1.0f);
    bm_hydro_sediment_params pm_sd = bm_hydro_sediment_params_default(8u, 8u, 4u, 1.0f, 1.0f, 0.02f);

    float ref_swe[64], ref_sv[64], ref_ri[64], ref_aq[64], ref_ru[64], ref_sd[64], tmpA[64], tmpB[64];
    bm_hydro_info i_swe = {0}, i_sv = {0}, i_ri = {0}, i_aq = {0}, i_ru = {0}, i_sd = {0};
    CHECK(bm_cpu_hydro_swe2d_f32(swe_h, swe_z, swe_z, swe_z, NULL, NULL, ref_swe, tmpA, tmpB, NULL, &pm_swe, &i_swe) == BM_OK);
    CHECK(bm_cpu_hydro_saint_venant_f32(sv_y, sv_q, sv_cfg, NULL, NULL, NULL, NULL, ref_sv, tmpA, NULL, &pm_sv, &i_sv) == BM_OK);
    CHECK(bm_cpu_hydro_richards_f32(rich_psi, rich_cfg, NULL, ref_ri, tmpA, NULL, &pm_ri, &i_ri) == BM_OK);
    CHECK(bm_cpu_hydro_aquifer_f32(aq_h, aq_k, NULL, NULL, aq_bc, NULL, NULL, ref_aq, NULL, NULL, NULL, &pm_aq, &i_aq) == BM_OK);
    CHECK(bm_cpu_hydro_runoff_f32(run_pr, run_tm, run_cfg, ref_ru, NULL, NULL, NULL, &pm_ru, &i_ru) == BM_OK);
    CHECK(bm_cpu_hydro_sediment_f32(sed_h, sed_u, sed_v, sed_c, sed_z, ref_sd, tmpA, NULL, NULL, NULL, &pm_sd, &i_sd) == BM_OK);

    id<MTLBuffer> bswe_h = make_shared_f32(dev, swe_h, n64), bswe_z = make_shared_f32(dev, swe_z, n64);
    id<MTLBuffer> bsv_y = make_shared_f32(dev, sv_y, n64), bsv_q = make_shared_f32(dev, sv_q, n64), bsv_c = make_shared_f32(dev, sv_cfg, 32u);
    id<MTLBuffer> bri_p = make_shared_f32(dev, rich_psi, n64), bri_c = make_shared_f32(dev, rich_cfg, 32u);
    id<MTLBuffer> baq_h = make_shared_f32(dev, aq_h, n64), baq_k = make_shared_f32(dev, aq_k, n64), baq_b = make_shared_f32(dev, aq_bc, n64);
    id<MTLBuffer> bru_p = make_shared_f32(dev, run_pr, n64), bru_t = make_shared_f32(dev, run_tm, n64), bru_c = make_shared_f32(dev, run_cfg, 64u);
    id<MTLBuffer> bsd_h = make_shared_f32(dev, sed_h, n64), bsd_u = make_shared_f32(dev, sed_u, n64), bsd_v = make_shared_f32(dev, sed_v, n64);
    id<MTLBuffer> bsd_c = make_shared_f32(dev, sed_c, n64), bsd_z = make_shared_f32(dev, sed_z, n64);

    id<MTLBuffer> o_swe_h = make_canary_buf(dev, b64), o_swe_qx = make_canary_buf(dev, b64), o_swe_qy = make_canary_buf(dev, b64), s_swe = make_canary_buf(dev, sum_b);
    id<MTLBuffer> o_sv_y = make_canary_buf(dev, b64), o_sv_q = make_canary_buf(dev, b64), s_sv = make_canary_buf(dev, sum_b);
    id<MTLBuffer> o_ri_p = make_canary_buf(dev, b64), o_ri_t = make_canary_buf(dev, b64), s_ri = make_canary_buf(dev, sum_b);
    id<MTLBuffer> o_aq_h = make_canary_buf(dev, b64), s_aq = make_canary_buf(dev, sum_b);
    id<MTLBuffer> o_ru_q = make_canary_buf(dev, b64), s_ru = make_canary_buf(dev, sum_b);
    id<MTLBuffer> o_sd_c = make_canary_buf(dev, b64), o_sd_z = make_canary_buf(dev, b64), s_sd = make_canary_buf(dev, sum_b);

    id<MTLCommandBuffer> cb = [q commandBuffer];
    CHECK(cb != nil);
    CHECK(bm_gpu_hydro_swe2d_f32_encode(ctx, (__bridge void *)cb, hb0(bswe_h), hb0(bswe_z), hb0(bswe_z), hb0(bswe_z), hbn(), hbn(),
                                        hb(o_swe_h, off4), hb(o_swe_qx, off4), hb(o_swe_qy, off4), hbn(),
                                        hb(s_swe, off4), &pm_swe) == BM_OK);
    CHECK(bm_gpu_hydro_saint_venant_f32_encode(ctx, (__bridge void *)cb, hb0(bsv_y), hb0(bsv_q), hb0(bsv_c), hbn(), hbn(), hbn(), hbn(),
                                               hb(o_sv_y, off4), hb(o_sv_q, off4), hbn(),
                                               hb(s_sv, off4), &pm_sv) == BM_OK);
    CHECK(bm_gpu_hydro_richards_f32_encode(ctx, (__bridge void *)cb, hb0(bri_p), hb0(bri_c), hbn(),
                                           hb(o_ri_p, off4), hb(o_ri_t, off4), hbn(),
                                           hb(s_ri, off4), &pm_ri) == BM_OK);
    CHECK(bm_gpu_hydro_aquifer_f32_encode(ctx, (__bridge void *)cb, hb0(baq_h), hb0(baq_k), hbn(), hbn(), hb0(baq_b), hbn(), hbn(),
                                          hb(o_aq_h, off4), hbn(), hbn(), hbn(),
                                          hb(s_aq, off4), &pm_aq) == BM_OK);
    CHECK(bm_gpu_hydro_runoff_f32_encode(ctx, (__bridge void *)cb, hb0(bru_p), hb0(bru_t), hb0(bru_c),
                                         hb(o_ru_q, off4), hbn(), hbn(), hbn(),
                                         hb(s_ru, off4), &pm_ru) == BM_OK);
    CHECK(bm_gpu_hydro_sediment_f32_encode(ctx, (__bridge void *)cb, hb0(bsd_h), hb0(bsd_u), hb0(bsd_v), hb0(bsd_c), hb0(bsd_z),
                                           hb(o_sd_c, off4), hb(o_sd_z, off4), hbn(), hbn(), hbn(),
                                           hb(s_sd, off4), &pm_sd) == BM_OK);
    [cb commit];
    [cb waitUntilCompleted];
    CHECK(cb.status == MTLCommandBufferStatusCompleted);

    check_canaries(o_swe_h, b64); check_canaries(o_swe_qx, b64); check_canaries(o_swe_qy, b64); check_canaries(s_swe, sum_b);
    check_canaries(o_sv_y, b64);  check_canaries(o_sv_q, b64);   check_canaries(s_sv, sum_b);
    check_canaries(o_ri_p, b64);  check_canaries(o_ri_t, b64);   check_canaries(s_ri, sum_b);
    check_canaries(o_aq_h, b64);  check_canaries(s_aq, sum_b);
    check_canaries(o_ru_q, b64);  check_canaries(s_ru, sum_b);
    check_canaries(o_sd_c, b64);  check_canaries(o_sd_z, b64);   check_canaries(s_sd, sum_b);

    CHECK(rel_l2_f32((const float *)((const uint8_t *)o_swe_h.contents + off4), ref_swe, n64) < 1e-5);
    CHECK(rel_l2_f32((const float *)((const uint8_t *)o_sv_y.contents + off4), ref_sv, n64) < 1e-5);
    CHECK(rel_l2_f32((const float *)((const uint8_t *)o_ri_p.contents + off4), ref_ri, n64) < 1e-4);
    CHECK(rel_l2_f32((const float *)((const uint8_t *)o_aq_h.contents + off4), ref_aq, n64) < 1e-5);
    CHECK(rel_l2_f32((const float *)((const uint8_t *)o_ru_q.contents + off4), ref_ru, n64) < 1e-5);
    CHECK(rel_l2_f32((const float *)((const uint8_t *)o_sd_c.contents + off4), ref_sd, n64) < 1e-5);

    const uint32_t *sw_s = (const uint32_t *)((const uint8_t *)s_swe.contents + off4);
    const uint32_t *sv_s = (const uint32_t *)((const uint8_t *)s_sv.contents + off4);
    const uint32_t *ri_s = (const uint32_t *)((const uint8_t *)s_ri.contents + off4);
    const uint32_t *aq_s = (const uint32_t *)((const uint8_t *)s_aq.contents + off4);
    const uint32_t *ru_s = (const uint32_t *)((const uint8_t *)s_ru.contents + off4);
    const uint32_t *sd_s = (const uint32_t *)((const uint8_t *)s_sd.contents + off4);
    CHECK(sw_s[11] == 0u && sv_s[11] == 0u && ri_s[11] == 0u && aq_s[11] == 0u && ru_s[11] == 0u && sd_s[11] == 0u);
    CHECK(sw_s[4] == i_swe.cpu_items && sv_s[4] == i_sv.cpu_items && ri_s[4] == i_ri.cpu_items);
    CHECK(aq_s[4] == i_aq.cpu_items && ru_s[4] == i_ru.cpu_items && sd_s[4] == i_sd.cpu_items);

    // Pre-encoder atomicity: invalid args rejected before touching CB
    {
        id<MTLCommandBuffer> cb_err = [q commandBuffer];
        CHECK(bm_gpu_hydro_swe2d_f32_encode(ctx, (__bridge void *)cb_err, hb(bswe_h, 2u), hb0(bswe_z), hb0(bswe_z), hb0(bswe_z),
                                            hbn(), hbn(), hb(o_swe_h, off4), hb(o_swe_qx, off4), hb(o_swe_qy, off4), hbn(),
                                            hbn(), &pm_swe) == BM_ERR_ARG);
        CHECK(bm_gpu_hydro_runoff_f32_encode(ctx, (__bridge void *)cb_err, hb0(bru_p), hb0(bru_t), hb0(bru_c),
                                             hb(o_ru_q, off4), hbn(), hbn(), hbn(), hbn(), NULL) == BM_ERR_ARG);
        CHECK(bm_gpu_hydro_runoff_f32_encode(ctx, (__bridge void *)cb_err, hb0(bru_p), hb0(bru_t), hb0(bru_c),
                                             hb(o_ru_q, off4), hbn(), hbn(), hbn(), hb(s_ru, off4), &pm_ru) == BM_OK);
        [cb_err commit];
        [cb_err waitUntilCompleted];
        CHECK(cb_err.status == MTLCommandBufferStatusCompleted);
    }

    // 8 concurrent in-flight CBs submitted back-to-back
    {
        id<MTLCommandBuffer> cbs[8];
        id<MTLBuffer> outs[8];
        for (int k = 0; k < 8; k++) {
            outs[k] = make_shared_f32(dev, NULL, n64);
            cbs[k] = [q commandBuffer];
            CHECK(bm_gpu_hydro_runoff_f32_encode(ctx, (__bridge void *)cbs[k], hb0(bru_p), hb0(bru_t), hb0(bru_c),
                                                 hb0(outs[k]), hbn(), hbn(), hbn(), hbn(), &pm_ru) == BM_OK);
            [cbs[k] commit];
        }
        for (int k = 0; k < 8; k++) {
            [cbs[k] waitUntilCompleted];
            CHECK(cbs[k].status == MTLCommandBufferStatusCompleted);
            CHECK(rel_l2_f32((const float *)outs[k].contents, ref_ru, n64) < 1e-5);
        }
    }
}

// ---------------------------------------------------------------------------
// HW 4: Extreme HETERO Splits (0.01/0.50/0.99), Unaligned Fallback,
//       set_split Validation, and 66-Call Steady info==NULL Recalibration
// ---------------------------------------------------------------------------

static void test_hw_hetero_splits_and_recal(bm_gpu_hydro *ctx_het, id<MTLDevice> dev)
{
    // set_split validation (ARG, NONFINITE, RANGE, OK)
    CHECK(bm_gpu_hydro_set_split(NULL, 0.5f) == BM_ERR_ARG);
    CHECK(bm_gpu_hydro_set_split(ctx_het, NAN) == BM_ERR_NONFINITE);
    CHECK(bm_gpu_hydro_set_split(ctx_het, INFINITY) == BM_ERR_NONFINITE);
    CHECK(bm_gpu_hydro_set_split(ctx_het, -0.01f) == BM_ERR_RANGE);
    CHECK(bm_gpu_hydro_set_split(ctx_het, 1.0f) == BM_ERR_RANGE);
    CHECK(bm_gpu_hydro_set_split(ctx_het, 1.01f) == BM_ERR_RANGE);
    CHECK(bm_gpu_hydro_set_split(ctx_het, 0.0f) == BM_OK);

    const float splits[3] = {0.01f, 0.50f, 0.99f};
    {
        const uint32_t R = 64u, N = 32u, Nt = 8u, tot = R * N;
        float *yi = (float *)malloc(tot * 4u), *qi = (float *)malloc(tot * 4u), *cfg = (float *)malloc(R * 8u * 4u);
        float *yc = (float *)malloc(tot * 4u), *qc = (float *)malloc(tot * 4u);
        for (uint32_t r = 0u; r < R; r++) {
            float *cf = cfg + r * 8u;
            cf[0] = 6.0f; cf[1] = 1.0f; cf[2] = 0.001f; cf[3] = 0.025f;
            cf[4] = 18.0f; cf[5] = 0.0f; cf[6] = 0.0f; cf[7] = 0.0f;
            for (uint32_t i = 0u; i < N; i++) { yi[r * N + i] = 1.3f; qi[r * N + i] = 18.0f; }
        }
        bm_hydro_saint_venant_params pm = bm_hydro_saint_venant_params_default(R, N, Nt, 5.0f, 0.1f);
        CHECK(bm_cpu_hydro_saint_venant_f32(yi, qi, cfg, NULL, NULL, NULL, NULL, yc, qc, NULL, &pm, NULL) == BM_OK);
        id<MTLBuffer> by = make_shared_f32(dev, yi, tot), bq = make_shared_f32(dev, qi, tot), bc = make_shared_f32(dev, cfg, R * 8u);
        id<MTLBuffer> byo = make_shared_f32(dev, NULL, tot), bqo = make_shared_f32(dev, NULL, tot);
        for (int s = 0; s < 3; s++) {
            CHECK(bm_gpu_hydro_set_split(ctx_het, splits[s]) == BM_OK);
            bm_hydro_info info = {0};
            CHECK(bm_gpu_hydro_saint_venant_f32(ctx_het, hb0(by), hb0(bq), hb0(bc), hbn(), hbn(), hbn(), hbn(),
                                                hb0(byo), hb0(bqo), hbn(), &pm, &info) == BM_OK);
            CHECK(rel_l2_f32((const float *)byo.contents, yc, tot) < 1e-5);
        }
        free(yi); free(qi); free(cfg); free(yc); free(qc);
    }

    {
        const uint32_t C = 64u, N = 32u, Nt = 6u, tot = C * N;
        float *psi = (float *)malloc(tot * 4u), *cfg = (float *)malloc(C * 8u * 4u);
        float *pc = (float *)malloc(tot * 4u), *tc = (float *)malloc(tot * 4u);
        for (uint32_t c = 0u; c < C; c++) {
            float *cf = cfg + c * 8u;
            cf[0] = 0.08f; cf[1] = 0.43f; cf[2] = 3.6f; cf[3] = 1.56f;
            cf[4] = 2.89e-5f; cf[5] = -0.05f; cf[6] = -1.2f; cf[7] = 0.0f;
            for (uint32_t k = 0u; k < N; k++) psi[c * N + k] = -1.2f;
        }
        bm_hydro_richards_params pm = bm_hydro_richards_params_default(C, N, Nt, 0.04f, 15.0f);
        CHECK(bm_cpu_hydro_richards_f32(psi, cfg, NULL, pc, tc, NULL, &pm, NULL) == BM_OK);
        id<MTLBuffer> bp = make_shared_f32(dev, psi, tot), bc = make_shared_f32(dev, cfg, C * 8u);
        id<MTLBuffer> bpo = make_shared_f32(dev, NULL, tot), bto = make_shared_f32(dev, NULL, tot);
        for (int s = 0; s < 3; s++) {
            CHECK(bm_gpu_hydro_set_split(ctx_het, splits[s]) == BM_OK);
            CHECK(bm_gpu_hydro_richards_f32(ctx_het, hb0(bp), hb0(bc), hbn(), hb0(bpo), hb0(bto), hbn(),
                                            &pm, NULL) == BM_OK);
            CHECK(rel_l2_f32((const float *)bpo.contents, pc, tot) < 1e-4);
        }
        free(psi); free(cfg); free(pc); free(tc);
    }

    // Runoff: extreme splits + unaligned fallback + 66-call steady info==NULL recalibration
    {
        const uint32_t B = 64u, Nt = 64u, tot = B * Nt;
        float *pr = (float *)malloc(tot * 4u), *tm = (float *)malloc(tot * 4u), *cfg = (float *)calloc(B * 16u, 4u);
        float *qc = (float *)malloc(tot * 4u);
        for (uint32_t b = 0u; b < B; b++) {
            cfg[b*16+0] = 78.0f; cfg[b*16+1] = 0.2f; cfg[b*16+6] = 3.0f;
            cfg[b*16+7] = 1.0f; cfg[b*16+8] = 1.0f; cfg[b*16+10] = 2.0f; cfg[b*16+11] = 0.2f;
            for (uint32_t t = 0u; t < Nt; t++) { pr[b * Nt + t] = 5.0f; tm[b * Nt + t] = 12.0f; }
        }
        bm_hydro_runoff_params pm = bm_hydro_runoff_params_default(B, Nt, 0.5f);
        CHECK(bm_cpu_hydro_runoff_f32(pr, tm, cfg, qc, NULL, NULL, NULL, &pm, NULL) == BM_OK);
        id<MTLBuffer> bpr = make_shared_f32(dev, pr, tot), btm = make_shared_f32(dev, tm, tot), bcfg = make_shared_f32(dev, cfg, B * 16u);
        id<MTLBuffer> bqo = make_shared_f32(dev, NULL, tot);
        for (int s = 0; s < 3; s++) {
            CHECK(bm_gpu_hydro_set_split(ctx_het, splits[s]) == BM_OK);
            CHECK(bm_gpu_hydro_runoff_f32(ctx_het, hb0(bpr), hb0(btm), hb0(bcfg), hb0(bqo), hbn(), hbn(), hbn(),
                                          &pm, NULL) == BM_OK);
            CHECK(rel_l2_f32((const float *)bqo.contents, qc, tot) < 1e-5);
        }

        // Unaligned fallback (B=8, Nt=17 -> item_bytes=68 -> align_step=32 > B)
        bm_hydro_runoff_params pu = bm_hydro_runoff_params_default(8u, 17u, 0.5f);
        float qu_c[136];
        CHECK(bm_cpu_hydro_runoff_f32(pr, tm, cfg, qu_c, NULL, NULL, NULL, &pu, NULL) == BM_OK);
        CHECK(bm_gpu_hydro_set_split(ctx_het, 0.5f) == BM_OK);
        CHECK(bm_gpu_hydro_runoff_f32(ctx_het, hb0(bpr), hb0(btm), hb0(bcfg), hb0(bqo), hbn(), hbn(), hbn(),
                                      &pu, NULL) == BM_OK);
        CHECK(rel_l2_f32((const float *)bqo.contents, qu_c, 136u) < 1e-5);

        // 66-call steady info == NULL recalibration
        CHECK(bm_gpu_hydro_set_split(ctx_het, 0.0f) == BM_OK);
        for (uint32_t k = 0u; k < 66u; k++) {
            CHECK(bm_gpu_hydro_runoff_f32(ctx_het, hb0(bpr), hb0(btm), hb0(bcfg), hb0(bqo), hbn(), hbn(), hbn(),
                                          &pm, NULL) == BM_OK);
        }
        CHECK(rel_l2_f32((const float *)bqo.contents, qc, tot) < 1e-5);
        free(pr); free(tm); free(cfg); free(qc);
    }
}

// ---------------------------------------------------------------------------
// HW 5: 4-Caller Shared-Handle GPU / HETERO / _encode / set_split TSan Stress
// ---------------------------------------------------------------------------

typedef struct hw_stress_ctx {
    bm_gpu_hydro *ctx_het;
    id<MTLDevice> dev;
    id<MTLCommandQueue> q;
    uint32_t tid;
} hw_stress_ctx;

static void *hw_stress_worker(void *arg)
{
    @autoreleasepool {
        hw_stress_ctx *sc = (hw_stress_ctx *)arg;
        const uint32_t B = 16u, Nt = 32u, tot = B * Nt;
        float pr[512], tm[512], cfg[256];
        memset(cfg, 0, sizeof cfg);
        for (uint32_t b = 0u; b < B; b++) {
            cfg[b*16+0] = 75.0f; cfg[b*16+1] = 0.2f; cfg[b*16+6] = 3.0f;
            cfg[b*16+7] = 1.0f; cfg[b*16+8] = 1.0f; cfg[b*16+10] = 2.0f; cfg[b*16+11] = 0.2f;
            for (uint32_t t = 0u; t < Nt; t++) { pr[b * Nt + t] = 4.0f; tm[b * Nt + t] = 10.0f; }
        }
        id<MTLBuffer> bpr = make_shared_f32(sc->dev, pr, tot);
        id<MTLBuffer> btm = make_shared_f32(sc->dev, tm, tot);
        id<MTLBuffer> bcfg = make_shared_f32(sc->dev, cfg, B * 16u);
        id<MTLBuffer> bqo = make_shared_f32(sc->dev, NULL, tot);
        bm_hydro_runoff_params pm = bm_hydro_runoff_params_default(B, Nt, 0.5f);

        for (int it = 0; it < 4; it++) {
            if (sc->tid == 0u || sc->tid == 1u) {
                CHECK(bm_gpu_hydro_runoff_f32(sc->ctx_het, hb0(bpr), hb0(btm), hb0(bcfg), hb0(bqo),
                                              hbn(), hbn(), hbn(), &pm, NULL) == BM_OK);
            } else if (sc->tid == 2u) {
                id<MTLCommandBuffer> cb = [sc->q commandBuffer];
                CHECK(bm_gpu_hydro_runoff_f32_encode(sc->ctx_het, (__bridge void *)cb, hb0(bpr), hb0(btm), hb0(bcfg),
                                                     hb0(bqo), hbn(), hbn(), hbn(), hbn(), &pm) == BM_OK);
                [cb commit];
                [cb waitUntilCompleted];
                CHECK(cb.status == MTLCommandBufferStatusCompleted);
            } else {
                CHECK(bm_gpu_hydro_set_split(sc->ctx_het, (it & 1) ? 0.5f : 0.0f) == BM_OK);
                CHECK(bm_gpu_hydro_runoff_f32(sc->ctx_het, hb0(bpr), hb0(btm), hb0(bcfg), hb0(bqo),
                                              hbn(), hbn(), hbn(), &pm, NULL) == BM_OK);
            }
        }
    }
    return NULL;
}

static void test_hw_concurrency_tsan(bm_gpu_hydro *ctx_het, id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    pthread_t th[4];
    hw_stress_ctx args[4];
    for (uint32_t i = 0u; i < 4u; i++) {
        args[i].ctx_het = ctx_het; args[i].dev = dev; args[i].q = q; args[i].tid = i;
        pthread_create(&th[i], NULL, hw_stress_worker, &args[i]);
    }
    for (uint32_t i = 0u; i < 4u; i++) pthread_join(th[i], NULL);
    CHECK(bm_gpu_hydro_set_split(ctx_het, 0.0f) == BM_OK);
}

static void test_cpu_audit_hardening(void)
{
    // 1. Subnormal < FLT_MIN rejected consistently with Metal G16 FTZ
    {
        bm_hydro_swe2d_params sw = bm_hydro_swe2d_params_default(8u, 8u, 2u, 1.0f, 1.0f, 0.05f);
        bm_hydro_swe2d_params bad = sw;
        bad.dx = 4.0e-39f; // subnormal (< FLT_MIN)
        CHECK(bm_hydro_swe2d_params_check(&bad) == BM_ERR_RANGE);
        bad = sw;
        bad.dt = 1.0e20f;
        bad.rain_const = 1.0e25f; // dt * rain_const == +Inf
        CHECK(bm_hydro_swe2d_params_check(&bad) == BM_ERR_RANGE);
    }

    // 2. Sediment derived bounds ((dt/dx)/om_por, mpm_scale) & extreme velocity overflow
    {
        bm_hydro_sediment_params sp = bm_hydro_sediment_params_default(8u, 8u, 2u, 1.0f, 1.0f, 0.05f);
        bm_hydro_sediment_params bad = sp;
        bad.dx = 1.0e-20f;
        bad.dt = 1.0e15f;
        bad.porosity = 0.99999f; // (dt/dx)/om_por == +Inf
        CHECK(bm_hydro_sediment_params_check(&bad) == BM_ERR_RANGE);
        bad = sp;
        bad.d50 = 1.0e10f;
        bad.mpm_coeff = 1.0e30f; // mpm_scale == +Inf
        CHECK(bm_hydro_sediment_params_check(&bad) == BM_ERR_RANGE);

        float hi[64], ui[64], vi[64], ci[64], zi[64], co[64], zo[64];
        for (int i = 0; i < 64; i++) {
            hi[i] = 2.0f; ui[i] = 1.0e25f; vi[i] = 0.0f; ci[i] = 0.5f; zi[i] = 0.2f;
        }
        CHECK(bm_cpu_hydro_sediment_f32(hi, ui, vi, ci, zi, co, zo, NULL, NULL, NULL, &sp, NULL) == BM_ERR_NONFINITE);
    }

    // 3. Aquifer face transmissivity / diagonal overflow -> BM_ERR_NONFINITE
    {
        bm_hydro_aquifer_params aq = bm_hydro_aquifer_params_default(8u, 8u, 8u, 0.01f, 0.01f, 100.0f);
        float hi[64], tk[64], bc[64], ho[64];
        for (int i = 0; i < 64; i++) {
            hi[i] = 10.0f; tk[i] = 1.0e36f;
            bc[i] = ((i % 8) == 0 || (i % 8) == 7) ? 1.0f : 0.0f;
        }
        CHECK(bm_cpu_hydro_aquifer_f32(hi, tk, NULL, NULL, bc, NULL, NULL, ho, NULL, NULL, NULL, &aq, NULL) == BM_ERR_NONFINITE);
        // Subnormal tk rejected as BM_ERR_RANGE
        tk[10] = 4.0e-39f;
        for (int i = 0; i < 64; i++) if (i != 10) tk[i] = 1.0e-3f;
        CHECK(bm_cpu_hydro_aquifer_f32(hi, tk, NULL, NULL, bc, NULL, NULL, ho, NULL, NULL, NULL, &aq, NULL) == BM_ERR_RANGE);
    }

    // 4. Runoff derived s_max / ddf_dt overflow -> BM_ERR_NONFINITE (both NEON-4 and scalar)
    {
        bm_hydro_runoff_params rp = bm_hydro_runoff_params_default(4u, 8u, 1.0f);
        float pr[32], tm[32], cfg[64], qo[32];
        memset(cfg, 0, sizeof cfg);
        for (int i = 0; i < 32; i++) { pr[i] = 1.0f; tm[i] = 10.0f; }
        for (int b = 0; b < 4; b++) {
            cfg[b * 16 + 0] = 1.0e-18f; // cn
            cfg[b * 16 + 1] = 0.2f;
            cfg[b * 16 + 14] = 1.0e25f; // cn_scale * (100 / cn) == +Inf
        }
        CHECK(bm_cpu_hydro_runoff_f32(pr, tm, cfg, qo, NULL, NULL, NULL, &rp, NULL) == BM_ERR_NONFINITE);
    }
}

static void test_hw_audit_hardening(bm_gpu_hydro *ctx_gpu, id<MTLDevice> dev)
{
    // 1. Aquifer tk = 1e36f overflow & subnormal tk parity on GPU
    {
        bm_hydro_aquifer_params aq = bm_hydro_aquifer_params_default(8u, 8u, 8u, 0.01f, 0.01f, 100.0f);
        float hi[64], tk[64], bc[64];
        for (int i = 0; i < 64; i++) {
            hi[i] = 10.0f; tk[i] = 1.0e36f;
            bc[i] = ((i % 8) == 0 || (i % 8) == 7) ? 1.0f : 0.0f;
        }
        id<MTLBuffer> bhi = make_shared_f32(dev, hi, 64u);
        id<MTLBuffer> btk = make_shared_f32(dev, tk, 64u);
        id<MTLBuffer> bbc = make_shared_f32(dev, bc, 64u);
        id<MTLBuffer> bho = make_shared_f32(dev, NULL, 64u);
        CHECK(bm_gpu_hydro_aquifer_f32(ctx_gpu, hb0(bhi), hb0(btk), hbn(), hbn(), hb0(bbc), hbn(), hbn(),
                                       hb0(bho), hbn(), hbn(), hbn(), &aq, NULL) == BM_ERR_NONFINITE);
        for (int i = 0; i < 64; i++) ((float *)btk.contents)[i] = (i == 10) ? 4.0e-39f : 1.0e-3f;
        CHECK(bm_gpu_hydro_aquifer_f32(ctx_gpu, hb0(bhi), hb0(btk), hbn(), hbn(), hb0(bbc), hbn(), hbn(),
                                       hb0(bho), hbn(), hbn(), hbn(), &aq, NULL) == BM_ERR_RANGE);
    }

    // 2. Sediment extreme velocity overflow on GPU -> BM_ERR_NONFINITE
    {
        bm_hydro_sediment_params sp = bm_hydro_sediment_params_default(8u, 8u, 2u, 1.0f, 1.0f, 0.05f);
        float hi[64], ui[64], vi[64], ci[64], zi[64];
        for (int i = 0; i < 64; i++) {
            hi[i] = 2.0f; ui[i] = 1.0e25f; vi[i] = 0.0f; ci[i] = 0.5f; zi[i] = 0.2f;
        }
        id<MTLBuffer> bh = make_shared_f32(dev, hi, 64u);
        id<MTLBuffer> bu = make_shared_f32(dev, ui, 64u);
        id<MTLBuffer> bv = make_shared_f32(dev, vi, 64u);
        id<MTLBuffer> bc = make_shared_f32(dev, ci, 64u);
        id<MTLBuffer> bz = make_shared_f32(dev, zi, 64u);
        id<MTLBuffer> bco = make_shared_f32(dev, NULL, 64u);
        id<MTLBuffer> bzo = make_shared_f32(dev, NULL, 64u);
        CHECK(bm_gpu_hydro_sediment_f32(ctx_gpu, hb0(bh), hb0(bu), hb0(bv), hb0(bc), hb0(bz),
                                        hb0(bco), hb0(bzo), hbn(), hbn(), hbn(), &sp, NULL) == BM_ERR_NONFINITE);
    }

    // 3. Runoff derived s_max overflow on GPU -> BM_ERR_NONFINITE
    {
        bm_hydro_runoff_params rp = bm_hydro_runoff_params_default(4u, 8u, 1.0f);
        float pr[32], tm[32], cfg[64];
        memset(cfg, 0, sizeof cfg);
        for (int i = 0; i < 32; i++) { pr[i] = 1.0f; tm[i] = 10.0f; }
        for (int b = 0; b < 4; b++) {
            cfg[b * 16 + 0] = 1.0e-18f;
            cfg[b * 16 + 1] = 0.2f;
            cfg[b * 16 + 14] = 1.0e25f;
        }
        id<MTLBuffer> bpr = make_shared_f32(dev, pr, 32u);
        id<MTLBuffer> btm = make_shared_f32(dev, tm, 32u);
        id<MTLBuffer> bcfg = make_shared_f32(dev, cfg, 64u);
        id<MTLBuffer> bqo = make_shared_f32(dev, NULL, 32u);
        CHECK(bm_gpu_hydro_runoff_f32(ctx_gpu, hb0(bpr), hb0(btm), hb0(bcfg), hb0(bqo),
                                      hbn(), hbn(), hbn(), &rp, NULL) == BM_ERR_NONFINITE);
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
        bm_hydro_mode modes[4] = {BM_HYDRO_CPU, BM_HYDRO_GPU, BM_HYDRO_HETERO, BM_HYDRO_AUTO};
        bm_gpu_hydro *ctxs[4] = {NULL, NULL, NULL, NULL};
        for (int i = 0; i < 4; i++) {
            bm_status st = bm_gpu_hydro_create((__bridge void *)dev, (__bridge void *)q,
                                               modes[i], &ctxs[i], msg, sizeof msg);
            if (st != BM_OK) {
                fprintf(stderr, "bm_gpu_hydro_create(mode=%d) failed: %s\n", i, msg);
                exit(1);
            }
        }
        test_hw_parity(ctxs, dev);
        test_hw_validation_and_private(ctxs, dev, q);
        test_hw_single_cb_encode_and_inflight(ctxs[1], dev, q);
        test_hw_hetero_splits_and_recal(ctxs[2], dev);
        test_hw_concurrency_tsan(ctxs[2], dev, q);
        test_hw_audit_hardening(ctxs[1], dev);
        for (int i = 0; i < 4; i++) bm_gpu_hydro_free(ctxs[i]);
        bm_gpu_hydro_free(NULL);
    }
}

int main(int argc, char **argv)
{
    int hw_mode = (argc > 1 && strcmp(argv[1], "hw") == 0);
    if (!hw_mode) {
        test_cpu_validation();
        test_cpu_swe2d();
        test_cpu_saint_venant();
        test_cpu_richards();
        test_cpu_aquifer();
        test_cpu_runoff();
        test_cpu_sediment();
        test_cpu_double_parity_and_1t_10t();
        test_cpu_concurrency();
        test_cpu_audit_hardening();
    } else {
        run_hw_suite();
    }
    int fails = atomic_load(&g_failures);
    int checks = atomic_load(&g_checks);
    if (fails != 0) {
        fprintf(stderr, "FAILED: %d/%d checks failed\n", fails, checks);
        return 1;
    }
    printf("PASS (%s): %d checks\n", hw_mode ? "hw" : "cpu", checks);
    return 0;
}
