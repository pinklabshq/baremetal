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

#include <baremetal/geodyn.h>
#include <baremetal/status.h>

static int g_failures = 0;

#define CHECK(cond)                                                            \
    do {                                                                       \
        if (!(cond)) {                                                         \
            fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);    \
            g_failures++;                                                      \
        }                                                                      \
    } while (0)

#define TG_PI 3.14159265358979323846
#define TG_HALF_PI 1.57079632679489661923
#define TG_TWO_PI 6.28318530717958647692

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

// ---------------------------------------------------------------------------
// Analytical Helpers (Pure Double): SolCx, SolKz, Kelvin kei_0
// ---------------------------------------------------------------------------

static void solve_dense_8x8(double A[8][8], double b[8], double x[8])
{
    double M[8][9];
    for (int i = 0; i < 8; i++) {
        for (int j = 0; j < 8; j++) M[i][j] = A[i][j];
        M[i][8] = b[i];
    }
    for (int col = 0; col < 8; col++) {
        int piv = col;
        for (int r = col + 1; r < 8; r++) {
            if (fabs(M[r][col]) > fabs(M[piv][col])) piv = r;
        }
        if (piv != col) {
            for (int j = col; j < 9; j++) {
                double t = M[col][j]; M[col][j] = M[piv][j]; M[piv][j] = t;
            }
        }
        for (int r = col + 1; r < 8; r++) {
            double f = M[r][col] / M[col][col];
            for (int j = col; j < 9; j++) M[r][j] -= f * M[col][j];
        }
    }
    for (int i = 7; i >= 0; i--) {
        double s = M[i][8];
        for (int j = i + 1; j < 8; j++) s -= M[i][j] * x[j];
        x[i] = s / M[i][i];
    }
}

static void solve_dense_4x4(double A[4][4], double b[4], double x[4])
{
    double M[4][5];
    for (int i = 0; i < 4; i++) {
        for (int j = 0; j < 4; j++) M[i][j] = A[i][j];
        M[i][4] = b[i];
    }
    for (int col = 0; col < 4; col++) {
        int piv = col;
        for (int r = col + 1; r < 4; r++) {
            if (fabs(M[r][col]) > fabs(M[piv][col])) piv = r;
        }
        if (piv != col) {
            for (int j = col; j < 5; j++) {
                double t = M[col][j]; M[col][j] = M[piv][j]; M[piv][j] = t;
            }
        }
        for (int r = col + 1; r < 4; r++) {
            double f = M[r][col] / M[col][col];
            for (int j = col; j < 5; j++) M[r][j] -= f * M[col][j];
        }
    }
    for (int i = 3; i >= 0; i--) {
        double s = M[i][4];
        for (int j = i + 1; j < 4; j++) s -= M[i][j] * x[j];
        x[i] = s / M[i][i];
    }
}

// Exact analytical SolCx (Zhong 1996 / May & Moresi 2008):
// eta = etaA on x < 0.5, etaB on x >= 0.5; fy = -sin(pi*y)*cos(pi*x), free-slip.
static void solcx_coeffs(double etaA, double etaB, double c_out[8])
{
    const double k = TG_PI;
    const double k2 = k * k, k3 = k2 * k, k4 = k2 * k2;
    // Particular solution on each half: Phi_p(x) = -sin(k*x) / (4*eta*k^3)
    double A[8][8];
    double rhs[8];
    memset(A, 0, sizeof A);
    memset(rhs, 0, sizeof rhs);
    // Basis on left (i=0..3) and right (i=4..7):
    // [e^{k(x-xc)}, e^{-k(x-xc)}, (x-xc)e^{k(x-xc)}, (x-xc)e^{-k(x-xc)}]
    // Evaluate d^m/dx^m of basis at offset s = x - xc
    double bases[3][4][4]; // [loc: 0=x0(-0.5), 1=xc(0.0), 2=x1(+0.5)][deriv 0..3][basis 0..3]
    double locs[3] = {-0.5, 0.0, 0.5};
    for (int li = 0; li < 3; li++) {
        double s = locs[li];
        double ep = exp(k * s), em = exp(-k * s);
        double km[4] = {1.0, k, k2, k3};
        for (int d = 0; d < 4; d++) {
            bases[li][d][0] = km[d] * ep;
            bases[li][d][1] = ((d & 1) ? -1.0 : 1.0) * km[d] * em;
            bases[li][d][2] = (s * km[d] + (double)d * (d > 0 ? km[d - 1] : 0.0)) * ep;
            bases[li][d][3] = ((d & 1) ? -1.0 : 1.0) *
                              (s * km[d] - (double)d * (d > 0 ? km[d - 1] : 0.0)) * em;
        }
    }
    // Particular derivs at x = 0, 0.5, 1:
    // Phi_p = -sin(kx)/(4*eta*k^3), Phi_p' = -cos(kx)/(4*eta*k^2),
    // Phi_p'' = sin(kx)/(4*eta*k), Phi_p''' = cos(kx)/(4*eta)
    // Row 0: Phi_L(0) = 0
    for (int j = 0; j < 4; j++) A[0][j] = bases[0][0][j];
    rhs[0] = 0.0;
    // Row 1: Phi_L''(0) = 0
    for (int j = 0; j < 4; j++) A[1][j] = bases[0][2][j];
    rhs[1] = 0.0;
    // Row 2: Phi_R(1) = 0
    for (int j = 0; j < 4; j++) A[2][4 + j] = bases[2][0][j];
    rhs[2] = 0.0;
    // Row 3: Phi_R''(1) = 0
    for (int j = 0; j < 4; j++) A[3][4 + j] = bases[2][2][j];
    rhs[3] = 0.0;
    // Row 4: [Phi](0.5) = 0 (Phi_p = +sin(kx)/(4*eta*k^3))
    for (int j = 0; j < 4; j++) { A[4][j] = bases[1][0][j]; A[4][4 + j] = -bases[1][0][j]; }
    rhs[4] = -( 1.0 / (4.0 * etaA * k3) - 1.0 / (4.0 * etaB * k3) );
    // Row 5: [Phi'](0.5) = 0 (Phi_p'(0.5) = 0 on both sides)
    for (int j = 0; j < 4; j++) { A[5][j] = bases[1][1][j]; A[5][4 + j] = -bases[1][1][j]; }
    rhs[5] = 0.0;
    // Row 6: [eta*(Phi'' + k^2 Phi)](0.5) = 0 (shear stress continuity)
    // Note Phi_p''(0.5) + k^2 Phi_p(0.5) = (1/(4*eta*k) - 1/(4*eta*k)) = 0!
    for (int j = 0; j < 4; j++) {
        A[6][j] = etaA * (bases[1][2][j] + k2 * bases[1][0][j]);
        A[6][4 + j] = -etaB * (bases[1][2][j] + k2 * bases[1][0][j]);
    }
    rhs[6] = 0.0;
    // Row 7: [eta*(Phi''' - 3 k^2 Phi')](0.5) = 0 (normal stress continuity; Phi_p'''(0.5) = Phi_p'(0.5) = 0!)
    (void)k4;
    for (int j = 0; j < 4; j++) {
        A[7][j] = etaA * (bases[1][3][j] - 3.0 * k2 * bases[1][1][j]);
        A[7][4 + j] = -etaB * (bases[1][3][j] - 3.0 * k2 * bases[1][1][j]);
    }
    rhs[7] = 0.0;
    solve_dense_8x8(A, rhs, c_out);
}

static void solcx_eval(double x, double y, double etaA, double etaB,
                       const double c[8], double *ux_o, double *uy_o)
{
    const double k = TG_PI, k2 = k * k, k3 = k2 * k;
    int right = (x >= 0.5);
    double eta = right ? etaB : etaA;
    const double *cc = right ? (c + 4) : c;
    double s = x - 0.5;
    double ep = exp(k * s), em = exp(-k * s);
    double phi = cc[0] * ep + cc[1] * em + cc[2] * s * ep + cc[3] * s * em +
                 sin(k * x) / (4.0 * eta * k3);
    double phip = cc[0] * k * ep - cc[1] * k * em +
                  cc[2] * (1.0 + k * s) * ep + cc[3] * (1.0 - k * s) * em +
                  cos(k * x) / (4.0 * eta * k2);
    // psi = Phi(x) * sin(k*y) => ux = dpsi/dy = k*Phi*cos(ky), uy = -dpsi/dx = -Phi'*sin(ky)
    if (ux_o) *ux_o = k * phi * cos(k * y);
    if (uy_o) *uy_o = -phip * sin(k * y);
}

// Exact analytical SolKz: eta(y) = exp(2*B*y), fy = -sin(pi*y)*cos(pi*x), free-slip.
static void solkz_eval_grid(uint32_t nx, uint32_t ny, double B, double *ux_ref,
                            double *uy_ref)
{
    // Streamfunction psi(x,y) = sin(k*x) * Y(y), k = pi:
    // PDE: eta*(Y'''' - 2 k^2 Y'' + k^4 Y) + 2*eta'*(Y''' - k^2 Y') + eta''*(Y'' + k^2 Y) = -k * sin(k*y)
    // With eta(y) = exp(2*B*y):
    // Divide by exp(2*B*y): L[Y] = -k * exp(-2*B*y) * sin(k*y)
    // Characteristic roots of (r^2 - k^2)^2 + 4*B*r*(r^2 - k^2) + 4*B^2*(r^2 + k^2) = 0
    // Factor: (r + B)^2 = B^2 + k^2 +/- 2*i*B*k => r = -B +/- (a +/- i*b)
    // where a + i*b = sqrt((B^2 + k^2) + 2*i*B*k)
    const double k = TG_PI, k2 = k * k;
    double re_z = B * B + k2, im_z = 2.0 * B * k;
    double mag_z = hypot(re_z, im_z);
    double ar = sqrt(0.5 * (mag_z + re_z));
    double bi = sqrt(0.5 * (mag_z - re_z));
    // 4 real homogeneous basis functions:
    // e^{(-B+ar)y} cos(bi*y), e^{(-B+ar)y} sin(bi*y), e^{(-B-ar)y} cos(bi*y), e^{(-B-ar)y} sin(bi*y)
    double alphas[4] = {-B + ar, -B + ar, -B - ar, -B - ar};
    int is_sin[4] = {0, 1, 0, 1};

    // Particular solution Y_p(y) = exp(-2*B*y) * (P*sin(k*y) + Q*cos(k*y))
    // Plug z_p = -2*B + i*k into poly P(r) = (r^2 - k^2)^2 + 4*B*r*(r^2 - k^2) + 4*B^2*(r^2 + k^2):
    double rr = -2.0 * B, ri = k;
    double r2r = rr * rr - ri * ri, r2i = 2.0 * rr * ri;
    double mr = r2r - k2, mi = r2i;
    double m2r = mr * mr - mi * mi, m2i = 2.0 * mr * mi;
    double rmr = rr * mr - ri * mi, rmi = rr * mi + ri * mr;
    double pr = m2r + 4.0 * B * rmr + 4.0 * B * B * (r2r + k2);
    double pi_ = m2i + 4.0 * B * rmi + 4.0 * B * B * r2i;
    // L[exp(r*y)] = P(r)*exp(r*y). We want Im(C * P(r) * exp((-2B+ik)y)) = +k * exp(-2By) * sin(ky)
    // i.e. C * P(r) = +k => C = +k / P(r)
    double pmag2 = pr * pr + pi_ * pi_;
    double cr = k * pr / pmag2, ci = -k * pi_ / pmag2;
    // Y_p(y) = Im((cr + i*ci)*exp(-2By)*(cos(ky) + i*sin(ky))) = exp(-2By)*(cr*sin(ky) + ci*cos(ky))
    double P = cr, Q = ci;

    double A[4][4], rhs[4];
    double ybc[2] = {0.0, 1.0};
    for (int bi_idx = 0; bi_idx < 2; bi_idx++) {
        double y = ybc[bi_idx];
        double e2 = exp(-2.0 * B * y), sk = sin(k * y), ck = cos(k * y);
        double yp = e2 * (P * sk + Q * ck);
        double yp1 = e2 * ((-2.0 * B * P - k * Q) * sk + (-2.0 * B * Q + k * P) * ck);
        double yp2 = e2 * (((4.0 * B * B - k2) * P + 4.0 * B * k * Q) * sk +
                           ((4.0 * B * B - k2) * Q - 4.0 * B * k * P) * ck);
        (void)yp1;
        for (int j = 0; j < 4; j++) {
            double al = alphas[j];
            double ea = exp(al * y), cb = cos(bi * y), sb = sin(bi * y);
            double v0 = is_sin[j] ? ea * sb : ea * cb;
            double v2 = is_sin[j]
                            ? ea * ((al * al - bi * bi) * sb + 2.0 * al * bi * cb)
                            : ea * ((al * al - bi * bi) * cb - 2.0 * al * bi * sb);
            A[bi_idx * 2 + 0][j] = v0;
            A[bi_idx * 2 + 1][j] = v2;
        }
        rhs[bi_idx * 2 + 0] = -yp;
        rhs[bi_idx * 2 + 1] = -yp2;
    }
    double coef[4];
    solve_dense_4x4(A, rhs, coef);

    double hx = 1.0 / (double)nx, hy = 1.0 / (double)ny;
    for (uint32_t j = 0u; j < ny; j++) {
        double y = ((double)j + 0.5) * hy;
        double e2 = exp(-2.0 * B * y), sk = sin(k * y), ck = cos(k * y);
        double Y1 = e2 * ((-2.0 * B * P - k * Q) * sk + (-2.0 * B * Q + k * P) * ck);
        for (int q = 0; q < 4; q++) {
            double al = alphas[q], ea = exp(al * y), cb = cos(bi * y), sb = sin(bi * y);
            Y1 += coef[q] * (is_sin[q] ? ea * (al * sb + bi * cb) : ea * (al * cb - bi * sb));
        }
        for (uint32_t i = 0u; i <= nx; i++) {
            double x = (double)i * hx;
            ux_ref[(size_t)j * (nx + 1u) + i] = sin(k * x) * Y1;
        }
    }
    for (uint32_t j = 0u; j <= ny; j++) {
        double y = (double)j * hy;
        double e2 = exp(-2.0 * B * y), sk = sin(k * y), ck = cos(k * y);
        double Y0 = e2 * (P * sk + Q * ck);
        for (int q = 0; q < 4; q++) {
            double al = alphas[q], ea = exp(al * y), cb = cos(bi * y), sb = sin(bi * y);
            Y0 += coef[q] * (is_sin[q] ? ea * sb : ea * cb);
        }
        for (uint32_t i = 0u; i < nx; i++) {
            double x = ((double)i + 0.5) * hx;
            uy_ref[(size_t)j * nx + i] = -k * cos(k * x) * Y0;
        }
    }
}

// Exact Kelvin function kei_0(x) for 2D axisymmetric point-load plate flexure
static double kelvin_kei0(double x)
{
    if (x <= 0.0) return -0.25 * TG_PI;
    if (x <= 8.0) {
        const double euler_g = 0.5772156649015328606;
        double log_x2 = log(0.5 * x) + euler_g;
        double t = 0.25 * x * x;
        double ber = 1.0, bei = 0.0;
        double s_bei = 0.0;
        double term = 1.0, H = 0.0;
        for (int k = 1; k <= 30; k++) {
            term *= t / ((double)k * (double)k);
            H += 1.0 / (double)k;
            int r = k & 3;
            if (r == 0) { ber += term; }
            else if (r == 1) { bei += term; s_bei += term * H; }
            else if (r == 2) { ber -= term; }
            else { bei -= term; s_bei -= term * H; }
        }
        return -log_x2 * bei - 0.25 * TG_PI * ber + s_bei;
    } else {
        double sq = sqrt(TG_PI / (2.0 * x)) * exp(-x / sqrt(2.0));
        double beta = x / sqrt(2.0) + TG_PI / 8.0;
        double f_re = 1.0, f_im = 0.0;
        double num = 1.0, den = 1.0;
        for (int n = 1; n <= 10; n++) {
            double f = 2.0 * (double)n - 1.0;
            num *= -(f * f);
            den *= (double)n * 8.0 * x;
            double ang = -0.25 * TG_PI * (double)n;
            f_re += (num / den) * cos(ang);
            f_im += (num / den) * sin(ang);
        }
        return sq * (-sin(beta) * f_re + cos(beta) * f_im);
    }
}

// ---------------------------------------------------------------------------
// 1. Strict Validation Priority (NONFINITE > RANGE > ARG) & Overlap Tests
// ---------------------------------------------------------------------------

static void test_validation_all_pillars(void)
{
    printf("[test_geodyn] validation & priority (NONFINITE > RANGE > ARG)...\n");

    // Pillar 1: Stokes
    CHECK(bm_geodyn_stokes_params_check(NULL) == BM_ERR_ARG);
    bm_geodyn_stokes_params par_st = bm_geodyn_stokes_params_default(8u, 8u, 1u, 4u);
    CHECK(bm_geodyn_stokes_params_check(&par_st) == BM_OK);
    bm_geodyn_stokes_params bad_st = par_st;
    bad_st.lx = -1.0f; bad_st.omega_u = NAN;
    CHECK(bm_geodyn_stokes_params_check(&bad_st) == BM_ERR_NONFINITE);
    bad_st = par_st; bad_st.lx = -1.0f;
    CHECK(bm_geodyn_stokes_params_check(&bad_st) == BM_ERR_RANGE);
    bad_st = par_st; bad_st.flags = 0x80u;
    CHECK(bm_geodyn_stokes_params_check(&bad_st) == BM_ERR_ARG);
    bad_st = par_st; bad_st.nx = 2u;
    CHECK(bm_geodyn_stokes_params_check(&bad_st) == BM_ERR_ARG);

    // Stokes data buffer NONFINITE > RANGE & overlap
    float eta_s[64], fx_s[64], fy_s[64], ux_s[72], uy_s[72], pr_s[64];
    for (int i = 0; i < 64; i++) { eta_s[i] = 1.0f; fx_s[i] = 0.0f; fy_s[i] = 0.0f; }
    eta_s[5] = -2.0f; fx_s[10] = NAN;
    CHECK(bm_cpu_geodyn_stokes_f32(eta_s, fx_s, fy_s, NULL, NULL, ux_s, uy_s, NULL, pr_s, NULL, NULL, &par_st, NULL) == BM_ERR_NONFINITE);
    fx_s[10] = 0.0f;
    CHECK(bm_cpu_geodyn_stokes_f32(eta_s, fx_s, fy_s, NULL, NULL, ux_s, uy_s, NULL, pr_s, NULL, NULL, &par_st, NULL) == BM_ERR_RANGE);
    eta_s[5] = 1.0f;
    CHECK(bm_cpu_geodyn_stokes_f32(eta_s, fx_s, fy_s, NULL, NULL, ux_s, uy_s, NULL, eta_s, NULL, NULL, &par_st, NULL) == BM_ERR_ARG);

    // Pillar 2: Okada
    CHECK(bm_geodyn_okada_params_check(NULL) == BM_ERR_ARG);
    bm_geodyn_okada_params par_ok = bm_geodyn_okada_params_default(4u, 2u);
    CHECK(bm_geodyn_okada_params_check(&par_ok) == BM_OK);
    bm_geodyn_okada_params bad_ok = par_ok;
    bad_ok.shear_mu = -1.0f; bad_ok.friction_mu = INFINITY;
    CHECK(bm_geodyn_okada_params_check(&bad_ok) == BM_ERR_NONFINITE);
    bad_ok = par_ok; bad_ok.shear_mu = -1.0f;
    CHECK(bm_geodyn_okada_params_check(&bad_ok) == BM_ERR_RANGE);
    bad_ok = par_ok; bad_ok.flags = 1u;
    CHECK(bm_geodyn_okada_params_check(&bad_ok) == BM_ERR_ARG);

    float obs_v[12] = {0,0,0, 100,0,-10, 0,100,-20, -100,50,0};
    float flt_v[24] = {0};
    for (int f = 0; f < 2; f++) {
        flt_v[f*12+2] = 5000.0f; flt_v[f*12+3] = 2000.0f; flt_v[f*12+4] = 1000.0f;
        flt_v[f*12+6] = 0.7f; flt_v[f*12+7] = 1.0f;
    }
    float dsp_v[12];
    flt_v[2] = -10.0f; obs_v[8] = NAN;
    CHECK(bm_cpu_geodyn_okada_f32(obs_v, flt_v, dsp_v, NULL, NULL, NULL, &par_ok, NULL) == BM_ERR_NONFINITE);
    obs_v[8] = -20.0f;
    CHECK(bm_cpu_geodyn_okada_f32(obs_v, flt_v, dsp_v, NULL, NULL, NULL, &par_ok, NULL) == BM_ERR_RANGE);
    flt_v[2] = 5000.0f; obs_v[2] = 5.0f; // z > 0 above free surface
    CHECK(bm_cpu_geodyn_okada_f32(obs_v, flt_v, dsp_v, NULL, NULL, NULL, &par_ok, NULL) == BM_ERR_RANGE);
    obs_v[2] = 0.0f;
    CHECK(bm_cpu_geodyn_okada_f32(obs_v, flt_v, obs_v, NULL, NULL, NULL, &par_ok, NULL) == BM_ERR_ARG);

    // Pillar 3: Flexure
    CHECK(bm_geodyn_flexure_params_check(NULL) == BM_ERR_ARG);
    bm_geodyn_flexure_params par_fl = bm_geodyn_flexure_params_default(8u, 8u, 16u, 1000.0f, 1000.0f);
    CHECK(bm_geodyn_flexure_params_check(&par_fl) == BM_OK);
    bm_geodyn_flexure_params bad_fl = par_fl;
    bad_fl.poisson = 0.6f; bad_fl.dx = NAN;
    CHECK(bm_geodyn_flexure_params_check(&bad_fl) == BM_ERR_NONFINITE);
    bad_fl = par_fl; bad_fl.poisson = 0.6f;
    CHECK(bm_geodyn_flexure_params_check(&bad_fl) == BM_ERR_RANGE);
    bad_fl = par_fl; bad_fl.nx = 10u; bad_fl.flags = BM_GEODYN_FLEX_FLAG_SPECTRAL;
    CHECK(bm_geodyn_flexure_params_check(&bad_fl) == BM_ERR_ARG);

    float ld_v[64], di_v[64], wo_v[64];
    for (int i = 0; i < 64; i++) { ld_v[i] = 1e6f; di_v[i] = 1e22f; }
    di_v[3] = -1.0f; ld_v[7] = NAN;
    CHECK(bm_cpu_geodyn_flexure_f32(ld_v, di_v, wo_v, NULL, NULL, NULL, &par_fl, NULL) == BM_ERR_NONFINITE);
    ld_v[7] = 1e6f;
    CHECK(bm_cpu_geodyn_flexure_f32(ld_v, di_v, wo_v, NULL, NULL, NULL, &par_fl, NULL) == BM_ERR_RANGE);
    di_v[3] = 1e22f;
    CHECK(bm_cpu_geodyn_flexure_f32(ld_v, di_v, ld_v, NULL, NULL, NULL, &par_fl, NULL) == BM_ERR_ARG);

    // Pillar 4: Subduction
    CHECK(bm_geodyn_subduction_params_check(NULL) == BM_ERR_ARG);
    bm_geodyn_subduction_params par_sb = bm_geodyn_subduction_params_default(8u, 8u, 4u, 5000.0f, 5000.0f, 1e11f);
    CHECK(bm_geodyn_subduction_params_check(&par_sb) == BM_OK);
    bm_geodyn_subduction_params bad_sb = par_sb;
    bad_sb.v_slab = -1.0f; bad_sb.dt = NAN;
    CHECK(bm_geodyn_subduction_params_check(&bad_sb) == BM_ERR_NONFINITE);
    bad_sb = par_sb; bad_sb.v_slab = -1.0f;
    CHECK(bm_geodyn_subduction_params_check(&bad_sb) == BM_ERR_RANGE);
    bad_sb = par_sb; bad_sb.flags = BM_GEODYN_SUB_FLAG_CUSTOM_VEL | BM_GEODYN_SUB_FLAG_ZERO_VEL;
    CHECK(bm_geodyn_subduction_params_check(&bad_sb) == BM_ERR_ARG);
    bad_sb = par_sb; bad_sb.bc_type[2] = 99u;
    CHECK(bm_geodyn_subduction_params_check(&bad_sb) == BM_ERR_ARG);
    float tin_s[64], tout_s[64];
    for (int i = 0; i < 64; i++) tin_s[i] = 1000.0f;
    tin_s[4] = NAN;
    CHECK(bm_cpu_geodyn_subduction_f32(tin_s, NULL, NULL, NULL, tout_s, NULL, NULL, NULL, NULL, NULL, &par_sb, NULL) == BM_ERR_NONFINITE);
    tin_s[4] = 1000.0f;
    CHECK(bm_cpu_geodyn_subduction_f32(tin_s, NULL, NULL, NULL, tin_s, NULL, NULL, NULL, NULL, NULL, &par_sb, NULL) == BM_ERR_ARG);

    // Pillar 5: Viscoelastic
    CHECK(bm_geodyn_viscoelastic_params_check(NULL) == BM_ERR_ARG);
    bm_geodyn_viscoelastic_params par_vs = bm_geodyn_viscoelastic_params_default(4u, 8u, 100.0f);
    CHECK(bm_geodyn_viscoelastic_params_check(&par_vs) == BM_OK);
    bm_geodyn_viscoelastic_params bad_vs = par_vs;
    bad_vs.dt = -1.0f; bad_vs.rad_damping = NAN;
    CHECK(bm_geodyn_viscoelastic_params_check(&bad_vs) == BM_ERR_NONFINITE);
    bad_vs = par_vs; bad_vs.dt = -1.0f;
    CHECK(bm_geodyn_viscoelastic_params_check(&bad_vs) == BM_ERR_RANGE);
    float cfg_v[64], sr_v[32], so_v[32], mo_v[32];
    for (int b = 0; b < 4; b++) {
        float *r = cfg_v + b * 16;
        r[0]=3e10f; r[1]=1e19f; r[2]=0; r[3]=0; r[4]=1e7f; r[5]=0; r[6]=5e7f; r[7]=0.6f;
        r[8]=0.01f; r[9]=0.015f; r[10]=0.01f; r[11]=1e-6f; r[12]=1e-6f; r[13]=1e4f; r[14]=0; r[15]=0;
    }
    for (int i = 0; i < 32; i++) sr_v[i] = 0.0f;
    cfg_v[0] = -1.0f; sr_v[15] = NAN;
    CHECK(bm_cpu_geodyn_viscoelastic_f32(cfg_v, sr_v, so_v, mo_v, NULL, NULL, &par_vs, NULL) == BM_ERR_NONFINITE);
    sr_v[15] = 0.0f;
    CHECK(bm_cpu_geodyn_viscoelastic_f32(cfg_v, sr_v, so_v, mo_v, NULL, NULL, &par_vs, NULL) == BM_ERR_RANGE);
    cfg_v[0] = 3e10f;
    CHECK(bm_cpu_geodyn_viscoelastic_f32(cfg_v, sr_v, so_v, so_v, NULL, NULL, &par_vs, NULL) == BM_ERR_ARG);

    // Pillar 6: GIA
    CHECK(bm_geodyn_gia_params_check(NULL) == BM_ERR_ARG);
    bm_geodyn_gia_params par_gi = bm_geodyn_gia_params_default(8u, 8u, 4u, 1e6f, 1e6f, 3.15576e10f);
    CHECK(bm_geodyn_gia_params_check(&par_gi) == BM_OK);
    bm_geodyn_gia_params bad_gi = par_gi;
    bad_gi.eta_1 = -1.0f; bad_gi.lx = NAN;
    CHECK(bm_geodyn_gia_params_check(&bad_gi) == BM_ERR_NONFINITE);
    bad_gi = par_gi; bad_gi.eta_1 = -1.0f;
    CHECK(bm_geodyn_gia_params_check(&bad_gi) == BM_ERR_RANGE);
    bad_gi = par_gi; bad_gi.nx = 12u;
    CHECK(bm_geodyn_gia_params_check(&bad_gi) == BM_ERR_ARG);
    float ice_v[64], oc_v[64], up_v[64], ge_v[64], rs_v[64];
    for (int i = 0; i < 64; i++) { ice_v[i] = 100.0f; oc_v[i] = 0.5f; }
    oc_v[2] = 1.5f; ice_v[9] = NAN;
    CHECK(bm_cpu_geodyn_gia_f32(ice_v, NULL, oc_v, up_v, ge_v, rs_v, NULL, NULL, NULL, &par_gi, NULL) == BM_ERR_NONFINITE);
    ice_v[9] = 100.0f;
    CHECK(bm_cpu_geodyn_gia_f32(ice_v, NULL, oc_v, up_v, ge_v, rs_v, NULL, NULL, NULL, &par_gi, NULL) == BM_ERR_RANGE);
    oc_v[2] = 0.5f;
    CHECK(bm_cpu_geodyn_gia_f32(ice_v, NULL, oc_v, up_v, up_v, rs_v, NULL, NULL, NULL, &par_gi, NULL) == BM_ERR_ARG);
}

// ---------------------------------------------------------------------------
// 2. Pillar 1: Stokes SolCx, SolKz, Rest State, 3D, Thermal, 1T == 10T
// ---------------------------------------------------------------------------

static void test_stokes_physics(void)
{
    printf("[test_geodyn] Pillar 1: Stokes (SolCx, SolKz, rest, 3D, thermal)...\n");

    // A) Zero-force rest state
    {
        uint32_t nx = 16u, ny = 16u, n = nx * ny;
        float *eta = (float *)malloc(n * 4u);
        float *fx = (float *)calloc(n, 4u), *fy = (float *)calloc(n, 4u);
        float *ux = (float *)malloc((size_t)(nx + 1u) * ny * 4u);
        float *uy = (float *)malloc((size_t)nx * (ny + 1u) * 4u);
        float *pr = (float *)malloc(n * 4u);
        for (uint32_t i = 0u; i < n; i++) eta[i] = 1.0f + (float)(i & 7u);
        bm_geodyn_stokes_params sp = bm_geodyn_stokes_params_default(nx, ny, 1u, 12u);
        CHECK(bm_cpu_geodyn_stokes_f32(eta, fx, fy, NULL, NULL, ux, uy, NULL, pr, NULL, NULL, &sp, NULL) == BM_OK);
        double mx = 0.0;
        for (size_t i = 0u; i < (size_t)(nx + 1u) * ny; i++) if (fabs(ux[i]) > mx) mx = fabs(ux[i]);
        for (size_t i = 0u; i < (size_t)nx * (ny + 1u); i++) if (fabs(uy[i]) > mx) mx = fabs(uy[i]);
        for (size_t i = 0u; i < n; i++) if (fabs(pr[i]) > mx) mx = fabs(pr[i]);
        CHECK(mx < 1.0e-12);
        free(eta); free(fx); free(fy); free(ux); free(uy); free(pr);
    }

    // B) Exact analytical SolCx (100x discontinuous viscosity jump) + O(h^2) convergence
    double solcx_coef[8];
    solcx_coeffs(1.0, 100.0, solcx_coef);
    double errs[3] = {0.0, 0.0, 0.0};
    uint32_t dims[3] = {16u, 32u, 64u};
    for (int di = 0; di < 3; di++) {
        uint32_t N = dims[di], n = N * N;
        double h = 1.0 / (double)N;
        float *eta = (float *)malloc(n * 4u);
        float *fx = (float *)calloc(n, 4u);
        float *fy = (float *)malloc(n * 4u);
        float *ux = (float *)malloc((size_t)(N + 1u) * N * 4u);
        float *uy = (float *)malloc((size_t)N * (N + 1u) * 4u);
        float *pr = (float *)malloc(n * 4u);
        float sum_s[8];
        for (uint32_t j = 0u; j < N; j++) {
            double y = ((double)j + 0.5) * h;
            for (uint32_t i = 0u; i < N; i++) {
                double x = ((double)i + 0.5) * h;
                eta[j * N + i] = x < 0.5 ? 1.0f : 100.0f;
                fy[j * N + i] = (float)(-sin(TG_PI * y) * cos(TG_PI * x));
            }
        }
        bm_geodyn_stokes_params sp = bm_geodyn_stokes_params_default(N, N, 1u, 32u);
        bm_geodyn_info info;
        CHECK(bm_cpu_geodyn_stokes_f32(eta, fx, fy, NULL, NULL, ux, uy, NULL, pr, NULL, sum_s, &sp, &info) == BM_OK);
        CHECK(sum_s[1] < 1.0e-5f); // exact discrete incompressibility
        CHECK(sum_s[0] < 2.0e-4f); // float32 roundoff floor for 100x jump at N=64

        double *ux_ex = (double *)malloc((size_t)(N + 1u) * N * sizeof(double));
        double *uy_ex = (double *)malloc((size_t)N * (N + 1u) * sizeof(double));
        for (uint32_t j = 0u; j < N; j++) {
            double y = ((double)j + 0.5) * h;
            for (uint32_t i = 0u; i <= N; i++) {
                solcx_eval((double)i * h, y, 1.0, 100.0, solcx_coef, &ux_ex[j * (N + 1u) + i], NULL);
            }
        }
        for (uint32_t j = 0u; j <= N; j++) {
            double y = (double)j * h;
            for (uint32_t i = 0u; i < N; i++) {
                solcx_eval(((double)i + 0.5) * h, y, 1.0, 100.0, solcx_coef, NULL, &uy_ex[j * N + i]);
            }
        }
        double eu = rel_l2_f32_vs_f64(ux, ux_ex, (size_t)(N + 1u) * N);
        double ev = rel_l2_f32_vs_f64(uy, uy_ex, (size_t)N * (N + 1u));
        errs[di] = 0.5 * (eu + ev);
        printf("  SolCx N=%u: rel_l2_ux=%.4e rel_l2_uy=%.4e div=%.3e\n", N, eu, ev, sum_s[1]);

        // 1T == 10T parity at N = 32
        if (N == 32u) {
            float *ux1 = (float *)malloc((size_t)(N + 1u) * N * 4u);
            float *uy1 = (float *)malloc((size_t)N * (N + 1u) * 4u);
            float *pr1 = (float *)malloc(n * 4u);
            bm_geodyn_stokes_params sp1 = sp;
            sp1.threads = 1u;
            CHECK(bm_cpu_geodyn_stokes_f32(eta, fx, fy, NULL, NULL, ux1, uy1, NULL, pr1, NULL, NULL, &sp1, NULL) == BM_OK);
            CHECK(rel_l2_f32(ux, ux1, (size_t)(N + 1u) * N) < 1.0e-6);
            CHECK(rel_l2_f32(uy, uy1, (size_t)N * (N + 1u)) < 1.0e-6);
            CHECK(rel_l2_f32(pr, pr1, n) < 1.0e-6);
            free(ux1); free(uy1); free(pr1);
        }
        free(eta); free(fx); free(fy); free(ux); free(uy); free(pr);
        free(ux_ex); free(uy_ex);
    }
    CHECK(errs[2] < 4.0e-3);
    CHECK(errs[0] / errs[1] > 3.7);
    CHECK(errs[1] / errs[2] > 3.7);

    // C) Exact analytical SolKz (100x exponential viscosity)
    {
        uint32_t N = 32u, n = N * N;
        double h = 1.0 / (double)N, B = 0.5 * log(100.0);
        float *eta = (float *)malloc(n * 4u), *fx = (float *)calloc(n, 4u), *fy = (float *)malloc(n * 4u);
        float *ux = (float *)malloc((size_t)(N + 1u) * N * 4u);
        float *uy = (float *)malloc((size_t)N * (N + 1u) * 4u);
        float *pr = (float *)malloc(n * 4u);
        float sum_s[8];
        for (uint32_t j = 0u; j < N; j++) {
            double y = ((double)j + 0.5) * h;
            for (uint32_t i = 0u; i < N; i++) {
                double x = ((double)i + 0.5) * h;
                eta[j * N + i] = (float)exp(2.0 * B * y);
                fy[j * N + i] = (float)(-sin(TG_PI * y) * cos(TG_PI * x));
            }
        }
        bm_geodyn_stokes_params sp = bm_geodyn_stokes_params_default(N, N, 1u, 32u);
        CHECK(bm_cpu_geodyn_stokes_f32(eta, fx, fy, NULL, NULL, ux, uy, NULL, pr, NULL, sum_s, &sp, NULL) == BM_OK);
        double *ux_ex = (double *)malloc((size_t)(N + 1u) * N * sizeof(double));
        double *uy_ex = (double *)malloc((size_t)N * (N + 1u) * sizeof(double));
        solkz_eval_grid(N, N, B, ux_ex, uy_ex);
        CHECK(rel_l2_f32_vs_f64(ux, ux_ex, (size_t)(N + 1u) * N) < 4.0e-3);
        CHECK(rel_l2_f32_vs_f64(uy, uy_ex, (size_t)N * (N + 1u)) < 4.0e-3);
        CHECK(sum_s[1] < 1.0e-5f);
        free(eta); free(fx); free(fy); free(ux); free(uy); free(pr);
        free(ux_ex); free(uy_ex);
    }

    // D) Thermal buoyancy + thermal advection-diffusion step + 3D Stokes
    {
        uint32_t nx = 8u, ny = 8u, nz = 4u, n = nx * ny * nz;
        float *eta = (float *)malloc(n * 4u), *fx = (float *)calloc(n, 4u);
        float *fy = (float *)calloc(n, 4u), *fz = (float *)calloc(n, 4u);
        float *tin = (float *)malloc(n * 4u), *tout = (float *)malloc(n * 4u);
        float *ux = (float *)malloc((size_t)(nx + 1u) * ny * nz * 4u);
        float *uy = (float *)malloc((size_t)nx * (ny + 1u) * nz * 4u);
        float *uz = (float *)malloc((size_t)nx * ny * (nz + 1u) * 4u);
        float *pr = (float *)malloc(n * 4u);
        float sum3[8];
        for (uint32_t i = 0u; i < n; i++) {
            eta[i] = 1.0f + 0.5f * (float)(i % 5u);
            tin[i] = 1.0f + 0.2f * sinf((float)i * 0.3f);
            fz[i] = 0.1f * cosf((float)i * 0.2f);
        }
        bm_geodyn_stokes_params sp3 = bm_geodyn_stokes_params_default(nx, ny, nz, 16u);
        sp3.buoy_coeff = 2.0f; sp3.t_ref = 1.0f;
        sp3.kappa_t = 0.01f; sp3.dt = 1.0e-3f;
        sp3.flags = BM_GEODYN_STOKES_FLAG_THERMAL_STEP | BM_GEODYN_STOKES_FLAG_NOSLIP;
        CHECK(bm_cpu_geodyn_stokes_f32(eta, fx, fy, fz, tin, ux, uy, uz, pr, tout, sum3, &sp3, NULL) == BM_OK);
        CHECK(sum3[1] < 1.0e-2f);
        CHECK(sum3[2] > 0.0f);
        free(eta); free(fx); free(fy); free(fz); free(tin); free(tout);
        free(ux); free(uy); free(uz); free(pr);
    }
}

// ---------------------------------------------------------------------------
// 3. Pillar 2: Okada Mogi Limit, 2D Screw, Free-Surface Traction-Free, FD Grad
// ---------------------------------------------------------------------------

static void test_okada_physics(void)
{
    printf("[test_geodyn] Pillar 2: Okada (Mogi, 2D screw, free-surface, FD grad, dCFS)...\n");

    // A) Exact Mogi point-source limit: 3 orthogonal tensile patches at depth d = 5000 m
    {
        float d = 5000.0f, L = 300.0f, u3 = 1.0f;
        float flts[36];
        memset(flts, 0, sizeof flts);
        // Patch 0: vertical striking North (normal = East)
        flts[2]=d; flts[3]=L; flts[4]=L; flts[5]=0.0f; flts[6]=(float)TG_HALF_PI; flts[9]=u3;
        // Patch 1: vertical striking East (normal = South)
        flts[12+2]=d; flts[12+3]=L; flts[12+4]=L; flts[12+5]=(float)TG_HALF_PI; flts[12+6]=(float)TG_HALF_PI; flts[12+9]=u3;
        // Patch 2: near-horizontal (dip = 1e-3 rad, normal ~ Up)
        flts[24+2]=d; flts[24+3]=L; flts[24+4]=L; flts[24+5]=0.0f; flts[24+6]=1.0e-3f; flts[24+9]=u3;

        float obs[3] = {12000.0f, 9000.0f, 0.0f};
        float dsp[3];
        bm_geodyn_okada_params op = bm_geodyn_okada_params_default(1u, 3u);
        op.lame_lambda = 3.0e10f; op.shear_mu = 3.0e10f; // nu = 0.25
        CHECK(bm_cpu_geodyn_okada_f32(obs, flts, dsp, NULL, NULL, NULL, &op, NULL) == BM_OK);
        double r = hypot(obs[0], obs[1]), R = hypot(r, d);
        double A = (double)L * (double)L * (double)u3;
        double nu = 0.25;
        double ur = (dsp[0] * obs[0] + dsp[1] * obs[1]) / r;
        double ur_ex = ((1.0 + nu) / TG_PI) * A * r / (R * R * R);
        double uz_ex = ((1.0 + nu) / TG_PI) * A * d / (R * R * R);
        CHECK(fabs(ur - ur_ex) / fabs(ur_ex) < 2.0e-3);
        CHECK(fabs(dsp[2] - uz_ex) / fabs(uz_ex) < 2.0e-3);
    }

    // B) Exact 2D infinite vertical strike-slip screw dislocation: u_x(y) = (s/pi)*(atan(y/d1)-atan(y/d2))
    {
        float flt[12] = {0};
        // Strike East (phi = pi/2) => e1 = (+1, 0, 0), e2 = (0, +1, 0)
        flt[2] = 2500.0f; flt[3] = 2.0e6f; flt[4] = 3000.0f; // d1 = 1000, d2 = 4000
        flt[5] = (float)TG_HALF_PI; flt[6] = (float)TG_HALF_PI; flt[7] = 2.0f;
        float obs[9] = {0.0f, 1500.0f, 0.0f, 0.0f, -1500.0f, 0.0f, 0.0f, 6000.0f, 0.0f};
        float dsp[9];
        bm_geodyn_okada_params op = bm_geodyn_okada_params_default(3u, 1u);
        CHECK(bm_cpu_geodyn_okada_f32(obs, flt, dsp, NULL, NULL, NULL, &op, NULL) == BM_OK);
        // Antisymmetry u_x(-y) = -u_x(y) and exact analytical magnitude
        CHECK(fabs(dsp[0] + dsp[3]) < 1.0e-5);
        double ex0 = (2.0 / TG_PI) * (atan(1500.0 / 1000.0) - atan(1500.0 / 4000.0));
        double ex2 = (2.0 / TG_PI) * (atan(6000.0 / 1000.0) - atan(6000.0 / 4000.0));
        CHECK(fabs(fabs((double)dsp[0]) - ex0) / ex0 < 1.0e-3);
        CHECK(fabs(fabs((double)dsp[6]) - ex2) / ex2 < 1.0e-3);
    }

    // C) Exact free-surface traction-free (sxz = syz = szz = 0 at z = 0) across all modes & dips incl 89.99 & 90 deg
    {
        double dips_deg[5] = {15.0, 35.0, 60.0, 89.99, 90.0};
        float obs[6] = {3200.0f, -2100.0f, 0.0f, -1800.0f, 4500.0f, 0.0f};
        bm_geodyn_okada_params op = bm_geodyn_okada_params_default(2u, 1u);
        op.lame_lambda = 3.2e10f; op.shear_mu = 2.8e10f;
        for (int di = 0; di < 5; di++) {
            for (int mode = 0; mode < 3; mode++) {
                float flt[12] = {0};
                flt[0] = 200.0f; flt[1] = -300.0f; flt[2] = 6000.0f;
                flt[3] = 8000.0f; flt[4] = 4000.0f;
                flt[5] = 0.6f; flt[6] = (float)(dips_deg[di] * TG_PI / 180.0);
                flt[7 + mode] = 1.5f;
                float dsp[6], grd[18], strs[12], cfs[2];
                CHECK(bm_cpu_geodyn_okada_f32(obs, flt, dsp, grd, strs, cfs, &op, NULL) == BM_OK);
                for (int o = 0; o < 2; o++) {
                    double szz = fabs((double)strs[o * 6 + 2]) / (double)op.shear_mu;
                    double sxz = fabs((double)strs[o * 6 + 4]) / (double)op.shear_mu;
                    double syz = fabs((double)strs[o * 6 + 5]) / (double)op.shear_mu;
                    CHECK(szz < 1.0e-5);
                    CHECK(sxz < 1.0e-5);
                    CHECK(syz < 1.0e-5);
                }
            }
        }
    }

    // D) Subsurface central-FD gradient consistency & 1T == 10T parity
    {
        float flt[12] = {100.0f, -200.0f, 7000.0f, 6000.0f, 3500.0f, 0.4f, 0.9f, 1.2f, -0.7f, 0.3f, 0.0f, 0.0f};
        float h = 5.0f;
        float cx = 2500.0f, cy = -1700.0f, cz = -2200.0f;
        float obs[21] = {
            cx, cy, cz,
            cx + h, cy, cz, cx - h, cy, cz,
            cx, cy + h, cz, cx, cy - h, cz,
            cx, cy, cz + h, cx, cy, cz - h
        };
        float dsp[21], grd[63], strs[42], cfs[7];
        bm_geodyn_okada_params op = bm_geodyn_okada_params_default(7u, 1u);
        op.friction_mu = 0.4f;
        CHECK(bm_cpu_geodyn_okada_f32(obs, flt, dsp, grd, strs, cfs, &op, NULL) == BM_OK);
        for (int comp = 0; comp < 3; comp++) {
            double fd_x = ((double)dsp[1*3+comp] - (double)dsp[2*3+comp]) / (2.0 * h);
            double fd_y = ((double)dsp[3*3+comp] - (double)dsp[4*3+comp]) / (2.0 * h);
            double fd_z = ((double)dsp[5*3+comp] - (double)dsp[6*3+comp]) / (2.0 * h);
            double sc = fabs(fd_x) + fabs(fd_y) + fabs(fd_z) + 1.0e-8;
            CHECK(fabs((double)grd[comp*3+0] - fd_x) / sc < 2.0e-3);
            CHECK(fabs((double)grd[comp*3+1] - fd_y) / sc < 2.0e-3);
            CHECK(fabs((double)grd[comp*3+2] - fd_z) / sc < 2.0e-3);
        }
        // 1T == 10T on 256 stations x 8 faults
        uint32_t no = 256u, nf = 8u;
        float *o2 = (float *)malloc((size_t)no * 3u * 4u);
        float *f2 = (float *)malloc((size_t)nf * 12u * 4u);
        float *d1 = (float *)malloc((size_t)no * 3u * 4u), *d10 = (float *)malloc((size_t)no * 3u * 4u);
        float *c1 = (float *)malloc((size_t)no * 4u), *c10 = (float *)malloc((size_t)no * 4u);
        for (uint32_t i = 0u; i < no; i++) {
            o2[i*3+0] = -1e4f + 80.0f * (float)i;
            o2[i*3+1] = 5000.0f * sinf((float)i * 0.1f);
            o2[i*3+2] = -500.0f * (float)(i & 3u);
        }
        for (uint32_t f = 0u; f < nf; f++) {
            float *r = f2 + f * 12u;
            r[0]=500.0f*(float)f; r[1]=-300.0f*(float)f; r[2]=5000.0f;
            r[3]=3000.0f; r[4]=2000.0f; r[5]=0.3f*(float)f;
            r[6]=0.4f + 0.12f*(float)f; r[7]=1.0f; r[8]=-0.5f; r[9]=0.2f; r[10]=0; r[11]=0;
        }
        bm_geodyn_okada_params op1 = bm_geodyn_okada_params_default(no, nf);
        op1.threads = 1u;
        bm_geodyn_okada_params op10 = op1; op10.threads = 10u;
        CHECK(bm_cpu_geodyn_okada_f32(o2, f2, d1, NULL, NULL, c1, &op1, NULL) == BM_OK);
        CHECK(bm_cpu_geodyn_okada_f32(o2, f2, d10, NULL, NULL, c10, &op10, NULL) == BM_OK);
        CHECK(max_abs_diff_f32(d1, d10, (size_t)no * 3u) == 0.0);
        CHECK(max_abs_diff_f32(c1, c10, no) == 0.0);
        free(o2); free(f2); free(d1); free(d10); free(c1); free(c10);
    }
}

// ---------------------------------------------------------------------------
// 4. Pillar 3: Flexure (1D Line Load, 2D kei_0, Airy, Buoyancy, Variable-D)
// ---------------------------------------------------------------------------

static void test_flexure_physics(void)
{
    printf("[test_geodyn] Pillar 3: Flexure (1D line, 2D kei0, Airy, buoyancy, var-D)...\n");

    // A) Local Airy isostasy limit (D = 0 => w = q / (drho * g) in 1 iter)
    {
        uint32_t nx = 32u, ny = 32u, n = nx * ny;
        float *q = (float *)malloc(n * 4u), *w = (float *)malloc(n * 4u);
        float fsum[8];
        for (uint32_t i = 0u; i < n; i++) q[i] = 1.0e7f * (1.0f + 0.5f * sinf((float)i * 0.2f));
        bm_geodyn_flexure_params fp = bm_geodyn_flexure_params_default(nx, ny, 32u, 2000.0f, 2000.0f);
        fp.d_const = 0.0f;
        CHECK(bm_cpu_geodyn_flexure_f32(q, NULL, w, NULL, NULL, fsum, &fp, NULL) == BM_OK);
        double kr = 2300.0 * 9.81;
        double mx = 0.0;
        for (uint32_t i = 0u; i < n; i++) {
            double ex = (double)q[i] / kr;
            double e = fabs((double)w[i] - ex) / fabs(ex);
            if (e > mx) mx = e;
        }
        CHECK(mx < 1.0e-5);
        CHECK(fsum[4] < 1.0e-5f); // exact global buoyancy balance
        CHECK(fsum[7] <= 2.0f);
        free(q); free(w);
    }

    // B) 1D Line-load exact analytical closed form + 2D axisymmetric Kelvin kei_0(r/alpha)
    {
        uint32_t nx = 128u, ny = 128u, n = nx * ny;
        float dx = 5000.0f, dy = 5000.0f;
        double D = 1.0e22, drho = 2300.0, g = 9.81, kr = drho * g;
        float *q = (float *)calloc(n, 4u), *w_sp = (float *)malloc(n * 4u), *w_cg = (float *)malloc(n * 4u);
        float fsum[8];

        // 1D line load along x = nx/2 (uniform in y)
        double V0 = 1.0e12; // N/m
        for (uint32_t j = 0u; j < ny; j++) q[j * nx + nx / 2u] = (float)(V0 / dx);
        bm_geodyn_flexure_params fp_sp = bm_geodyn_flexure_params_default(nx, ny, 256u, dx, dy);
        fp_sp.d_const = (float)D; fp_sp.flags = BM_GEODYN_FLEX_FLAG_SPECTRAL;
        CHECK(bm_cpu_geodyn_flexure_f32(q, NULL, w_sp, NULL, NULL, fsum, &fp_sp, NULL) == BM_OK);
        CHECK(fsum[4] < 1.0e-5f);
        double alpha1 = pow(4.0 * D / kr, 0.25);
        double num1 = 0.0, den1 = 0.0;
        for (uint32_t i = 0u; i < nx; i++) {
            double x = fabs(((double)i - (double)(nx / 2u)) * dx);
            double u = x / alpha1;
            double ex = (V0 * alpha1 * alpha1 * alpha1 / (8.0 * D)) * exp(-u) * (cos(u) + sin(u));
            double diff = (double)w_sp[i] - ex;
            num1 += diff * diff; den1 += ex * ex;
        }
        CHECK(sqrt(num1 / den1) < 5.0e-3);

        // 2D axisymmetric point load at center -> Kelvin kei_0(r / alpha2)
        memset(q, 0, n * 4u);
        double P = 1.0e16; // N
        q[(ny / 2u) * nx + (nx / 2u)] = (float)(P / ((double)dx * (double)dy));
        CHECK(bm_cpu_geodyn_flexure_f32(q, NULL, w_sp, NULL, NULL, fsum, &fp_sp, NULL) == BM_OK);
        CHECK(fsum[4] < 1.0e-5f);
        bm_geodyn_flexure_params fp_cg = bm_geodyn_flexure_params_default(nx, ny, 1200u, dx, dy);
        fp_cg.d_const = (float)D; fp_cg.tol = 1.0e-5f;
        CHECK(bm_cpu_geodyn_flexure_f32(q, NULL, w_cg, NULL, NULL, NULL, &fp_cg, NULL) == BM_OK);
        CHECK(rel_l2_f32(w_sp, w_cg, n) < 1.0e-4);

        double alpha2 = pow(D / kr, 0.25);
        double num2 = 0.0, den2 = 0.0;
        for (uint32_t j = 0u; j < ny; j++) {
            for (uint32_t i = 0u; i < nx; i++) {
                double rx = ((double)i - (double)(nx / 2u)) * dx;
                double ry = ((double)j - (double)(ny / 2u)) * dy;
                double r = hypot(rx, ry);
                if (r < 2.0 * dx || r > 40.0 * dx) continue;
                double ex = -(P / (TG_TWO_PI * kr * alpha2 * alpha2)) * kelvin_kei0(r / alpha2);
                double diff = (double)w_sp[j * nx + i] - ex;
                num2 += diff * diff; den2 += ex * ex;
            }
        }
        CHECK(sqrt(num2 / den2) < 8.0e-3);
        free(q); free(w_sp); free(w_cg);
    }

    // C) Variable D(x,y) PCG + clamped BC + moments + fiber stress + yield cap + 1T == 10T
    {
        uint32_t nx = 32u, ny = 32u, n = nx * ny;
        float *q = (float *)malloc(n * 4u), *da = (float *)malloc(n * 4u);
        float *w1 = (float *)malloc(n * 4u), *w10 = (float *)malloc(n * 4u);
        float *mom = (float *)malloc(n * 3u * 4u), *str = (float *)malloc(n * 4u);
        float fsum[8];
        for (uint32_t j = 0u; j < ny; j++) {
            for (uint32_t i = 0u; i < nx; i++) {
                size_t idx = (size_t)j * nx + i;
                double rx = (double)i - 16.0, ry = (double)j - 16.0;
                q[idx] = (float)(3.0e7 * exp(-(rx * rx + ry * ry) / 18.0));
                da[idx] = (float)(1.0e21 * (1.0 + 4.0 * ((double)i / (double)nx)));
            }
        }
        bm_geodyn_flexure_params fp = bm_geodyn_flexure_params_default(nx, ny, 600u, 5000.0f, 5000.0f);
        fp.yield_stress = 1.0e8f;
        fp.flags = BM_GEODYN_FLEX_FLAG_CLAMPED_BC;
        fp.threads = 1u;
        CHECK(bm_cpu_geodyn_flexure_f32(q, da, w1, mom, str, fsum, &fp, NULL) == BM_OK);
        CHECK(fsum[5] <= fp.yield_stress + 1.0f);
        CHECK(fsum[6] < 1.0e-5f);
        fp.threads = 10u;
        CHECK(bm_cpu_geodyn_flexure_f32(q, da, w10, NULL, NULL, NULL, &fp, NULL) == BM_OK);
        CHECK(rel_l2_f32(w1, w10, n) < 1.0e-6);
        free(q); free(da); free(w1); free(w10); free(mom); free(str);
    }
}

// ---------------------------------------------------------------------------
// 5. Pillar 4: Subduction (Half-Space Cooling, Peclet BL, Batchelor, Energy)
// ---------------------------------------------------------------------------

static void test_subduction_physics(void)
{
    printf("[test_geodyn] Pillar 4: Subduction (erf cooling, Peclet BL, Batchelor, energy)...\n");

    // A) Exact 1D half-space cooling: T(z,t) = Ts + (Tm - Ts)*erf(z / (2*sqrt(kappa*t)))
    {
        uint32_t nx = 16u, ny = 64u, n = nx * ny;
        float dz = 2000.0f, dx = 2000.0f;
        float rho = 3300.0f, cp = 1250.0f, kc = 3.0f;
        double kap = kc / (rho * cp);
        uint32_t nsteps = 80u;
        float dt = 1.0e12f; // total t = 8e13 s ~ 2.5 Myr => 2*sqrt(kap*t) ~ 15.2 km << 126 km
        float *ti = (float *)malloc(n * 4u), *to = (float *)malloc(n * 4u);
        for (uint32_t j = 0u; j < ny; j++) {
            for (uint32_t i = 0u; i < nx; i++) {
                ti[j * nx + i] = (j == 0u) ? 273.15f : 1623.15f;
            }
        }
        bm_geodyn_subduction_params sp = bm_geodyn_subduction_params_default(nx, ny, nsteps, dx, dz, dt);
        sp.rho = rho; sp.cp = cp; sp.k_cond = kc; sp.v_slab = 0.0f;
        sp.bc_type[0] = BM_GEODYN_SUB_BC_ADIABATIC;
        sp.bc_type[1] = BM_GEODYN_SUB_BC_ADIABATIC;
        sp.bc_type[2] = BM_GEODYN_SUB_BC_DIRICHLET;
        sp.bc_type[3] = BM_GEODYN_SUB_BC_DIRICHLET;
        sp.flags = BM_GEODYN_SUB_FLAG_ZERO_VEL;
        CHECK(bm_cpu_geodyn_subduction_f32(ti, NULL, NULL, NULL, to, NULL, NULL, NULL, NULL, NULL, &sp, NULL) == BM_OK);
        double t_tot = (double)nsteps * (double)dt;
        double num = 0.0, den = 0.0;
        for (uint32_t j = 0u; j < ny; j++) {
            double z = (double)j * dz;
            double ex = 273.15 + (1623.15 - 273.15) * erf(z / (2.0 * sqrt(kap * t_tot)));
            double d = (double)to[j * nx + 8u] - ex;
            num += d * d; den += ex * ex;
        }
        CHECK(sqrt(num / den) < 6.0e-3);
        free(ti); free(to);
    }

    // B) Exact 1D steady Peclet advection-diffusion boundary layer
    {
        uint32_t nx = 64u, ny = 8u, n = nx * ny;
        float dx = 1000.0f, dz = 1000.0f, L = (float)(nx - 1u) * dx;
        float rho = 3300.0f, cp = 1250.0f, kc = 3.0f;
        double kap = kc / (rho * cp);
        double Pe = 4.0;
        float u0 = (float)(Pe * kap / L);
        float *ti = (float *)malloc(n * 4u), *to = (float *)malloc(n * 4u);
        float *vx = (float *)malloc(n * 4u), *vz = (float *)calloc(n, 4u);
        for (uint32_t j = 0u; j < ny; j++) {
            for (uint32_t i = 0u; i < nx; i++) {
                ti[j * nx + i] = (float)i / (float)(nx - 1u);
                vx[j * nx + i] = u0;
            }
        }
        bm_geodyn_subduction_params sp = bm_geodyn_subduction_params_default(nx, ny, 200u, dx, dz, 5.0e13f);
        sp.rho = rho; sp.cp = cp; sp.k_cond = kc;
        sp.bc_type[0] = BM_GEODYN_SUB_BC_DIRICHLET;
        sp.bc_type[1] = BM_GEODYN_SUB_BC_DIRICHLET;
        sp.bc_type[2] = BM_GEODYN_SUB_BC_ADIABATIC;
        sp.bc_type[3] = BM_GEODYN_SUB_BC_ADIABATIC;
        sp.flags = BM_GEODYN_SUB_FLAG_CUSTOM_VEL;
        CHECK(bm_cpu_geodyn_subduction_f32(ti, NULL, vx, vz, to, NULL, NULL, NULL, NULL, NULL, &sp, NULL) == BM_OK);
        double num = 0.0, den = 0.0;
        for (uint32_t i = 0u; i < nx; i++) {
            double xr = (double)i / (double)(nx - 1u);
            double ex = (exp(Pe * xr) - 1.0) / (exp(Pe) - 1.0);
            double d = (double)to[4u * nx + i] - ex;
            num += d * d; den += ex * ex;
        }
        CHECK(sqrt(num / den) < 2.0e-2);
        free(ti); free(to); free(vx); free(vz);
    }

    // C) Exact Batchelor corner-flow BCs + incompressibility + adiabatic global energy conservation + 1T==10T
    {
        uint32_t nx = 48u, ny = 32u, n = nx * ny;
        float dx = 5000.0f, dz = 5000.0f;
        float *ti = (float *)malloc(n * 4u), *to1 = (float *)malloc(n * 4u), *to10 = (float *)malloc(n * 4u);
        float *vx = (float *)malloc(n * 4u), *vz = (float *)malloc(n * 4u);
        float *hf = (float *)malloc(nx * 4u), *geo = (float *)malloc(ny * 4u);
        float ssum[8];
        for (uint32_t j = 0u; j < ny; j++) {
            for (uint32_t i = 0u; i < nx; i++) ti[j * nx + i] = 300.0f + 40.0f * (float)j;
        }
        bm_geodyn_subduction_params sp = bm_geodyn_subduction_params_default(nx, ny, 16u, dx, dz, 3.0e12f);
        sp.v_slab = 1.5e-9f; sp.dip_rad = (float)(TG_PI / 4.0);
        sp.h_override = 25000.0f; sp.shear_tau = 3.0e7f; sp.h_rad_uniform = 1.0e-6f;
        sp.threads = 1u;
        CHECK(bm_cpu_geodyn_subduction_f32(ti, NULL, NULL, NULL, to1, vx, vz, hf, geo, ssum, &sp, NULL) == BM_OK);
        sp.threads = 10u;
        CHECK(bm_cpu_geodyn_subduction_f32(ti, NULL, NULL, NULL, to10, NULL, NULL, NULL, NULL, NULL, &sp, NULL) == BM_OK);
        CHECK(rel_l2_f32(to1, to10, n) < 1.0e-6);

        // Check overriding plate zero velocity & slab velocity & wedge divergence
        CHECK(fabs(vx[2u * nx + 30u]) < 1.0e-12 && fabs(vz[2u * nx + 30u]) < 1.0e-12);
        CHECK(fabs(vx[10u * nx + 2u] - sp.v_slab * cosf(sp.dip_rad)) < 1.0e-12);
        // Interior wedge divergence (away from corner singularity)
        double max_div = 0.0;
        for (uint32_t j = 10u; j < ny - 2u; j++) {
            for (uint32_t i = j + 6u; i < nx - 2u; i++) {
                double dvx = ((double)vx[j * nx + i + 1u] - (double)vx[j * nx + i - 1u]) / (2.0 * dx);
                double dvz = ((double)vz[(j + 1u) * nx + i] - (double)vz[(j - 1u) * nx + i]) / (2.0 * dz);
                double d = fabs(dvx + dvz) / (sp.v_slab / dx);
                if (d > max_div) max_div = d;
            }
        }
        CHECK(max_div < 5.0e-3);

        // Exact adiabatic energy conservation (all 4 walls ADIABATIC, ZERO_VEL)
        bm_geodyn_subduction_params sp_ad = sp;
        for (int k = 0; k < 4; k++) sp_ad.bc_type[k] = BM_GEODYN_SUB_BC_ADIABATIC;
        sp_ad.flags = BM_GEODYN_SUB_FLAG_ZERO_VEL;
        sp_ad.h_rad_uniform = 2.0e-6f; sp_ad.shear_tau = 0.0f;
        CHECK(bm_cpu_geodyn_subduction_f32(ti, NULL, NULL, NULL, to1, NULL, NULL, NULL, NULL, ssum, &sp_ad, NULL) == BM_OK);
        double e_err = fabs(((double)ssum[6] - (double)ssum[5]) - (double)ssum[7]) / fabs((double)ssum[6]);
        CHECK(e_err < 1.0e-5);

        free(ti); free(to1); free(to10); free(vx); free(vz); free(hf); free(geo);
    }
}

// ---------------------------------------------------------------------------
// 6. Pillar 5: Viscoelastic (Maxwell, Burgers, Creep, R&S Aging/Slip, SDIRK2)
// ---------------------------------------------------------------------------

static void test_viscoelastic_physics(void)
{
    printf("[test_geodyn] Pillar 5: Viscoelastic (Maxwell, Burgers, Creep, R&S, SDIRK2)...\n");

    // A) Exact Maxwell stress relaxation + Burgers Prony relaxation + R&S steady state (aging & slip)
    {
        uint32_t B = 64u, Nt = 100u;
        float dt = 1.0e6f; // 100 steps => 1e8 s
        float *cfg = (float *)calloc((size_t)B * 16u, 4u);
        float *so = (float *)malloc((size_t)B * Nt * 4u);
        float *mo = (float *)malloc((size_t)B * Nt * 4u);
        float *st = (float *)malloc((size_t)B * 8u * 4u);
        for (uint32_t b = 0u; b < B; b++) {
            float *r = cfg + b * 16u;
            r[0] = 3.0e10f; r[1] = 1.5e18f; // tau_M = 5e7 s
            r[2] = (b & 1u) ? 6.0e10f : 0.0f; // odd patches: 4-element Burgers
            r[3] = (b & 1u) ? 3.0e17f : 0.0f; // tau_K = 5e6 s
            r[4] = 2.0e7f; r[5] = 0.0f; r[6] = 5.0e7f; r[7] = 0.60f;
            r[8] = 0.010f; r[9] = 0.015f; r[10] = 0.02f; r[11] = 1.0e-6f;
            r[12] = 2.0e-6f; r[13] = 5000.0f; r[14] = 0.0f; r[15] = 0.0f;
        }
        bm_geodyn_viscoelastic_params vp = bm_geodyn_viscoelastic_params_default(B, Nt, dt);
        CHECK(bm_cpu_geodyn_viscoelastic_f32(cfg, NULL, so, mo, NULL, st, &vp, NULL) == BM_OK);

        // Check Maxwell exact relaxation at final time t = 1e8 s
        double t_fin = (double)Nt * (double)dt;
        double ex_max = 2.0e7 * exp(-t_fin / 5.0e7);
        CHECK(fabs((double)so[0 * Nt + (Nt - 1u)] - ex_max) / ex_max < 1.0e-5);

        // Check Burgers exact 2-mode Prony relaxation
        double Gm = 3.0e10, em = 1.5e18, Gk = 6.0e10, ek = 3.0e17;
        double rm = Gm/em, rk = Gk/ek, rmk = Gm/ek;
        double sum_r = rm + rk + rmk, prod_r = rm * rk;
        double disc = hypot(rk + rmk - rm, 2.0 * sqrt(rm * rmk));
        double l1 = 0.5 * (sum_r + disc), l2 = prod_r / l1;
        double w1 = (l1 - rk) / disc, w2 = 1.0 - w1;
        double ex_burg = 2.0e7 * (w1 * exp(-l1 * t_fin) + w2 * exp(-l2 * t_fin));
        CHECK(fabs((double)so[1 * Nt + (Nt - 1u)] - ex_burg) / ex_burg < 1.0e-5);

        // Check R&S steady state mu_ss = mu0 + (a - b)*ln(V/V0) for Aging law
        double mu_ss = 0.60 + (0.010 - 0.015) * log(2.0);
        CHECK(fabs((double)mo[0 * Nt + (Nt - 1u)] - mu_ss) < 1.0e-6);

        // Check R&S Slip law steady state too!
        vp.flags = BM_GEODYN_VISCO_FLAG_SLIP_LAW;
        CHECK(bm_cpu_geodyn_viscoelastic_f32(cfg, NULL, so, mo, NULL, st, &vp, NULL) == BM_OK);
        CHECK(fabs((double)mo[0 * Nt + (Nt - 1u)] - mu_ss) < 1.0e-6);

        // Check exact Burgers Creep compliance J(t)
        vp.flags = BM_GEODYN_VISCO_FLAG_CREEP;
        CHECK(bm_cpu_geodyn_viscoelastic_f32(cfg, NULL, so, mo, NULL, st, &vp, NULL) == BM_OK);
        double ex_creep = 2.0e7 * (1.0/Gm + t_fin/em + (1.0/Gk)*(1.0 - exp(-t_fin * Gk / ek)));
        CHECK(fabs((double)so[1 * Nt + (Nt - 1u)] - ex_creep) / ex_creep < 1.0e-5);

        // Check exact elastic limit
        vp.flags = BM_GEODYN_VISCO_FLAG_ELASTIC;
        CHECK(bm_cpu_geodyn_viscoelastic_f32(cfg, NULL, so, mo, NULL, st, &vp, NULL) == BM_OK);
        CHECK(fabs((double)so[0 * Nt + (Nt - 1u)] - 2.0e7) < 1.0e-2);

        // Coupled spring-slider SDIRK2 + 1T == 10T
        for (uint32_t b = 0u; b < B; b++) {
            cfg[b*16+14] = 1.0e6f; // k_spring (Pa/m)
            cfg[b*16+15] = 1.0e-6f; // V_plate (m/s)
            cfg[b*16+4] = 3.0e7f;  // sig0
        }
        float *vo1 = (float *)malloc((size_t)B * Nt * 4u), *vo10 = (float *)malloc((size_t)B * Nt * 4u);
        float *mo1 = (float *)malloc((size_t)B * Nt * 4u);
        vp.flags = 0u; vp.dt = 10.0f; vp.threads = 1u;
        CHECK(bm_cpu_geodyn_viscoelastic_f32(cfg, NULL, so, mo1, vo1, st, &vp, NULL) == BM_OK);
        vp.threads = 10u;
        CHECK(bm_cpu_geodyn_viscoelastic_f32(cfg, NULL, so, mo, vo10, st, &vp, NULL) == BM_OK);
        CHECK(max_abs_diff_f32(vo1, vo10, (size_t)B * Nt) == 0.0);
        CHECK(max_abs_diff_f32(mo1, mo, (size_t)B * Nt) == 0.0);
        CHECK(vo1[Nt - 1u] > 0.0f && isfinite(vo1[Nt - 1u]));

        free(cfg); free(so); free(mo); free(st); free(vo1); free(vo10); free(mo1);
    }
}

// ---------------------------------------------------------------------------
// 7. Pillar 6: Spectral GIA (Exact Mode Relaxation, Eustatic Mass, Fluid Limit)
// ---------------------------------------------------------------------------

static void test_gia_physics(void)
{
    printf("[test_geodyn] Pillar 6: GIA (mode relaxation, mass balance, fluid limit)...\n");

    // A) Single Fourier cosine load -> exact exponential relaxation + fluid equilibrium
    {
        uint32_t nx = 32u, ny = 32u, n = nx * ny;
        float lx = 2.0e6f, ly = 2.0e6f;
        float *ice = (float *)malloc(n * 4u);
        float *up = (float *)malloc(n * 4u), *ge = (float *)malloc(n * 4u), *rs = (float *)malloc(n * 4u);
        float *hu = (float *)malloc(n * 4u), *hv = (float *)malloc(n * 4u);
        for (uint32_t j = 0u; j < ny; j++) {
            for (uint32_t i = 0u; i < nx; i++) {
                ice[j * nx + i] = 1000.0f * cosf(2.0f * (float)TG_TWO_PI * (float)i / (float)nx);
            }
        }
        uint32_t nt = 20u;
        float dt = 3.15576e10f; // 1 kyr per step -> 20 kyr
        bm_geodyn_gia_params gp = bm_geodyn_gia_params_default(nx, ny, nt, lx, ly, dt);
        gp.rigidity_d = 1.0e23f; gp.eta_1 = 1.0e21f; gp.h_elastic = 0.0f;
        CHECK(bm_cpu_geodyn_gia_f32(ice, NULL, NULL, up, ge, rs, hu, hv, NULL, &gp, NULL) == BM_OK);
        double kx = 2.0 * TG_TWO_PI / (double)lx;
        double deff = 3300.0 * 9.81 + 1.0e23 * pow(kx, 4.0);
        double tau = (2.0 * 1.0e21 * kx) / deff;
        double w_eq = -(917.0 * 9.81 * 1000.0) / deff;
        double ex_amp = w_eq * (1.0 - exp(-((double)nt * dt) / tau));
        CHECK(fabs((double)up[0] - ex_amp) / fabs(ex_amp) < 1.0e-4);

        // Fluid equilibrium limit: D = 0, small eta_1 => t >> tau => u_r -> -(rho_i/rho_m)*I
        bm_geodyn_gia_params gp_fl = bm_geodyn_gia_params_default(nx, ny, 16u, lx, ly, 3.15576e11f);
        gp_fl.rigidity_d = 0.0f; gp_fl.eta_1 = 1.0e19f; gp_fl.h_elastic = 0.0f;
        CHECK(bm_cpu_geodyn_gia_f32(ice, NULL, NULL, up, ge, rs, NULL, NULL, NULL, &gp_fl, NULL) == BM_OK);
        double fl_ex = -(917.0 / 3300.0) * 1000.0;
        CHECK(fabs((double)up[0] - fl_ex) / fabs(fl_ex) < 1.0e-4);

        free(ice); free(up); free(ge); free(rs); free(hu); free(hv);
    }

    // B) Gravitationally self-consistent Sea-Level Equation: exact eustatic water-mass conservation + 2-mode + 1T==10T
    {
        uint32_t nx = 64u, ny = 64u, n = nx * ny;
        float *ice = (float *)calloc(n, 4u), *oc = (float *)malloc(n * 4u);
        float *up1 = (float *)malloc(n * 4u), *ge1 = (float *)malloc(n * 4u), *rs1 = (float *)malloc(n * 4u);
        float *up10 = (float *)malloc(n * 4u), *ge10 = (float *)malloc(n * 4u), *rs10 = (float *)malloc(n * 4u);
        float gsum[8];
        for (uint32_t j = 0u; j < ny; j++) {
            for (uint32_t i = 0u; i < nx; i++) {
                double rx = (double)i - 32.0, ry = (double)j - 32.0, r = hypot(rx, ry);
                if (r < 12.0) { ice[j * nx + i] = (float)(2000.0 * (1.0 - r / 12.0)); oc[j * nx + i] = 0.0f; }
                else { oc[j * nx + i] = 1.0f; }
            }
        }
        bm_geodyn_gia_params gp = bm_geodyn_gia_params_default(nx, ny, 8u, 4.0e6f, 4.0e6f, 3.15576e10f);
        gp.n_sle_iters = 3u; gp.eta_2 = 5.0e21f; gp.mode_w1 = 0.6f; gp.h_elastic = 0.05f;
        gp.threads = 1u;
        CHECK(bm_cpu_geodyn_gia_f32(ice, NULL, oc, up1, ge1, rs1, NULL, NULL, gsum, &gp, NULL) == BM_OK);
        CHECK(gsum[6] < 1.0e-5f); // exact eustatic water-mass conservation!
        CHECK(gsum[4] > 0.0f && gsum[5] < 0.0f); // positive ice load -> negative ocean water mass change
        gp.threads = 10u;
        CHECK(bm_cpu_geodyn_gia_f32(ice, NULL, oc, up10, ge10, rs10, NULL, NULL, NULL, &gp, NULL) == BM_OK);
        CHECK(rel_l2_f32(up1, up10, n) < 1.0e-6);
        CHECK(rel_l2_f32(ge1, ge10, n) < 1.0e-6);
        CHECK(rel_l2_f32(rs1, rs10, n) < 1.0e-6);
        free(ice); free(oc); free(up1); free(ge1); free(rs1); free(up10); free(ge10); free(rs10);
    }
}

// ---------------------------------------------------------------------------
// 8. Extreme Scales (FTZ / Overflow) & 4-Thread CPU TSan Stress
// ---------------------------------------------------------------------------

typedef struct cpu_tsan_arg {
    int tid;
    int fails;
} cpu_tsan_arg;

static void *cpu_tsan_worker(void *varg)
{
    cpu_tsan_arg *a = (cpu_tsan_arg *)varg;
    // Exercise all 6 CPU pillars concurrently with disjoint outputs
    {
        uint32_t N = 16u, n = N * N;
        float eta[256], fx[256], fy[256], ux[272], uy[272], pr[256];
        for (uint32_t i = 0u; i < n; i++) { eta[i] = 1.0f + 0.1f * (float)a->tid; fx[i] = 0.0f; fy[i] = sinf((float)i * 0.1f); }
        bm_geodyn_stokes_params sp = bm_geodyn_stokes_params_default(N, N, 1u, 6u);
        if (bm_cpu_geodyn_stokes_f32(eta, fx, fy, NULL, NULL, ux, uy, NULL, pr, NULL, NULL, &sp, NULL) != BM_OK) a->fails++;
    }
    {
        float obs[96], flt[24] = {0}, dsp[96], cfs[32];
        for (int i = 0; i < 32; i++) { obs[i*3]=1000.0f*(float)(i-16); obs[i*3+1]=500.0f*(float)a->tid; obs[i*3+2]=-200.0f; }
        for (int f = 0; f < 2; f++) { flt[f*12+2]=4000.0f; flt[f*12+3]=2000.0f; flt[f*12+4]=1000.0f; flt[f*12+6]=0.8f; flt[f*12+7]=1.0f; }
        bm_geodyn_okada_params op = bm_geodyn_okada_params_default(32u, 2u);
        if (bm_cpu_geodyn_okada_f32(obs, flt, dsp, NULL, NULL, cfs, &op, NULL) != BM_OK) a->fails++;
    }
    {
        float q[256], w[256];
        for (int i = 0; i < 256; i++) q[i] = 1e6f * cosf((float)(i + a->tid));
        bm_geodyn_flexure_params fp = bm_geodyn_flexure_params_default(16u, 16u, 16u, 2000.0f, 2000.0f);
        fp.flags = (a->tid & 1) ? BM_GEODYN_FLEX_FLAG_SPECTRAL : 0u;
        if (bm_cpu_geodyn_flexure_f32(q, NULL, w, NULL, NULL, NULL, &fp, NULL) != BM_OK) a->fails++;
    }
    {
        float ti[256], to[256];
        for (int i = 0; i < 256; i++) ti[i] = 500.0f + (float)i;
        bm_geodyn_subduction_params sb = bm_geodyn_subduction_params_default(16u, 16u, 4u, 5000.0f, 5000.0f, 1e12f);
        if (bm_cpu_geodyn_subduction_f32(ti, NULL, NULL, NULL, to, NULL, NULL, NULL, NULL, NULL, &sb, NULL) != BM_OK) a->fails++;
    }
    {
        float cfg[256] = {0}, so[128], mo[128];
        for (int b = 0; b < 16; b++) {
            float *r = cfg + b * 16;
            r[0]=3e10f; r[1]=1e18f; r[4]=1e7f; r[6]=5e7f; r[7]=0.6f; r[8]=0.01f; r[9]=0.012f;
            r[10]=0.01f; r[11]=1e-6f; r[12]=1e-6f; r[13]=1e4f;
        }
        bm_geodyn_viscoelastic_params vp = bm_geodyn_viscoelastic_params_default(16u, 8u, 1e5f);
        if (bm_cpu_geodyn_viscoelastic_f32(cfg, NULL, so, mo, NULL, NULL, &vp, NULL) != BM_OK) a->fails++;
    }
    {
        float ice[256], up[256], ge[256], rs[256];
        for (int i = 0; i < 256; i++) ice[i] = 500.0f * sinf((float)(i + a->tid));
        bm_geodyn_gia_params gp = bm_geodyn_gia_params_default(16u, 16u, 4u, 1e6f, 1e6f, 3e10f);
        if (bm_cpu_geodyn_gia_f32(ice, NULL, NULL, up, ge, rs, NULL, NULL, NULL, &gp, NULL) != BM_OK) a->fails++;
    }
    return NULL;
}

static void test_cpu_audit_hardening(void)
{
    printf("[test_geodyn] CPU audit hardening (derived +Inf, min-scale harm4, Airy/GIA 0*Inf, Burgers/RS log)...\n");

    // 1. Derived-product +Inf rejection across validators (1/+Inf == 0 blindspots)
    {
        bm_geodyn_stokes_params sp = bm_geodyn_stokes_params_default(8u, 8u, 1u, 4u);
        sp.lx = 1.0e25f;
        CHECK(bm_geodyn_stokes_params_check(&sp) == BM_ERR_RANGE);

        bm_geodyn_flexure_params fp = bm_geodyn_flexure_params_default(8u, 8u, 8u, 1.0e25f, 1000.0f);
        CHECK(bm_geodyn_flexure_params_check(&fp) == BM_ERR_RANGE);

        bm_geodyn_subduction_params sb = bm_geodyn_subduction_params_default(8u, 8u, 2u, 1.0e25f, 5000.0f, 1.0e11f);
        CHECK(bm_geodyn_subduction_params_check(&sb) == BM_ERR_RANGE);

        bm_geodyn_subduction_params sb2 = bm_geodyn_subduction_params_default(8u, 8u, 2u, 5000.0f, 5000.0f, 1.0e11f);
        sb2.shear_tau = 1.0e35f; sb2.v_slab = 1.0e10f;
        CHECK(bm_geodyn_subduction_params_check(&sb2) == BM_ERR_RANGE);

        bm_geodyn_gia_params gp = bm_geodyn_gia_params_default(8u, 8u, 2u, 1.0e-22f, 1.0e6f, 1.0e10f);
        CHECK(bm_geodyn_gia_params_check(&gp) == BM_ERR_RANGE);
    }

    // 2. Stokes extreme viscosity contrast (1e-18 vs 1e18 -> min-scale harm4/inv_s)
    //    and diagonal overflow detection (eta = 1e35f with small hx -> BM_ERR_NONFINITE)
    {
        uint32_t N = 8u, n = N * N;
        float eta[64], fx[64], fy[64], ux[72], uy[72], pr[64], ssum[8];
        for (uint32_t j = 0u; j < N; j++) {
            for (uint32_t i = 0u; i < N; i++) {
                eta[j * N + i] = (i < 4u) ? 1.0e-18f : 1.0e18f;
                fx[j * N + i] = 0.0f;
                fy[j * N + i] = -1.0e-15f;
            }
        }
        bm_geodyn_stokes_params sp = bm_geodyn_stokes_params_default(N, N, 1u, 4u);
        CHECK(bm_cpu_geodyn_stokes_f32(eta, fx, fy, NULL, NULL, ux, uy, NULL, pr, NULL, ssum, &sp, NULL) == BM_OK);
        for (uint32_t i = 0u; i < 8u; i++) CHECK(isfinite(ssum[i]));

        for (uint32_t i = 0u; i < n; i++) eta[i] = 1.0e35f;
        sp.lx = 1.0e-4f; sp.ly = 1.0e-4f;
        CHECK(bm_cpu_geodyn_stokes_f32(eta, fx, fy, NULL, NULL, ux, uy, NULL, pr, NULL, ssum, &sp, NULL) == BM_ERR_NONFINITE);
    }

    // 3. Flexure pure Airy (d_const = 0) with lam^2 == +Inf (c0^2 finite, 0 * +Inf must NOT become NaN)
    {
        float q[64], w[64], mom[192], str[64], fsum[8];
        for (int i = 0; i < 64; i++) q[i] = 1.0e5f;
        bm_geodyn_flexure_params fp = bm_geodyn_flexure_params_default(8u, 8u, 8u, 5.0e-10f, 5.0e-10f);
        fp.d_const = 0.0f;
        fp.flags = BM_GEODYN_FLEX_FLAG_SPECTRAL;
        CHECK(bm_cpu_geodyn_flexure_f32(q, NULL, w, mom, str, fsum, &fp, NULL) == BM_OK);
        for (int i = 0; i < 64; i++) CHECK(isfinite(w[i]));
        for (int i = 0; i < 8; i++) CHECK(isfinite(fsum[i]));
    }

    // 4. Viscoelastic overflow-free Burgers Prony (rm*rmk > FLT_MAX) & extreme V_init/V0 R&S log ratio
    {
        float cfg[64] = {0}, so[32], mo[32], st[32];
        for (int b = 0; b < 4; b++) {
            float *r = cfg + b * 16;
            r[0] = 1.0e24f; r[1] = 1.0e2f;   // rm = 1e22
            r[2] = 1.0e24f; r[3] = 1.0e2f;   // rk = 1e22, rmk = 1e22 => rm*rmk = 1e44 > FLT_MAX!
            r[4] = 1.0e6f;  r[5] = 0.0f;
            r[6] = 5.0e7f;  r[7] = 0.6f;
            r[8] = 0.01f;   r[9] = 0.015f;
            r[10] = 1.0e-20f; // Dc
            r[11] = 1.0e-25f; // V0
            r[12] = 1.0e18f;  // V_init => V_init / V0 = 1e43 > FLT_MAX!
            r[13] = 1.0e-5f;
        }
        bm_geodyn_viscoelastic_params vp = bm_geodyn_viscoelastic_params_default(4u, 8u, 1.0e-22f);
        CHECK(bm_cpu_geodyn_viscoelastic_f32(cfg, NULL, so, mo, NULL, st, &vp, NULL) == BM_OK);
        for (int i = 0; i < 32; i++) { CHECK(isfinite(so[i])); CHECK(isfinite(mo[i])); CHECK(isfinite(st[i])); }
    }

    // 5. GIA rigidity_d = 0 with small lx (k^4 == +Inf => 0 * +Inf must NOT become NaN)
    {
        float ice[64], up[64], ge[64], rs[64], gsum[8];
        for (int i = 0; i < 64; i++) ice[i] = 100.0f * sinf((float)i * 0.2f);
        bm_geodyn_gia_params gp = bm_geodyn_gia_params_default(8u, 8u, 2u, 1.0e-9f, 1.0e-9f, 1.0e5f);
        gp.rigidity_d = 0.0f;
        CHECK(bm_cpu_geodyn_gia_f32(ice, NULL, NULL, up, ge, rs, NULL, NULL, gsum, &gp, NULL) == BM_OK);
        for (int i = 0; i < 64; i++) CHECK(isfinite(up[i]) && isfinite(ge[i]) && isfinite(rs[i]));
        for (int i = 0; i < 8; i++) CHECK(isfinite(gsum[i]));
    }
}

static void test_extreme_scales_and_cpu_tsan(void)
{
    printf("[test_geodyn] extreme scales & 4-thread CPU TSan stress...\n");

    // Subnormal / huge finite loads in Flexure
    {
        float q[64], w[64];
        for (int i = 0; i < 64; i++) q[i] = 1.0e-35f * (float)(i + 1);
        bm_geodyn_flexure_params fp = bm_geodyn_flexure_params_default(8u, 8u, 8u, 1000.0f, 1000.0f);
        CHECK(bm_cpu_geodyn_flexure_f32(q, NULL, w, NULL, NULL, NULL, &fp, NULL) == BM_OK);
        for (int i = 0; i < 64; i++) CHECK(isfinite(w[i]));
        for (int i = 0; i < 64; i++) q[i] = 1.0e38f;
        bm_status st = bm_cpu_geodyn_flexure_f32(q, NULL, w, NULL, NULL, NULL, &fp, NULL);
        CHECK(st == BM_OK || st == BM_ERR_NONFINITE);
    }

    // 4-thread CPU TSan stress
    pthread_t th[4];
    cpu_tsan_arg args[4];
    for (int t = 0; t < 4; t++) {
        args[t].tid = t; args[t].fails = 0;
        CHECK(pthread_create(&th[t], NULL, cpu_tsan_worker, &args[t]) == 0);
    }
    for (int t = 0; t < 4; t++) {
        pthread_join(th[t], NULL);
        CHECK(args[t].fails == 0);
    }
}

// ---------------------------------------------------------------------------
// Hardware Tests (test_geodyn hw):
//   - 1T / 10T / GPU / HETERO / AUTO parity across all 6 pillars
//   - Strict 4-mode MTLStorageModePrivate matrix + NONFINITE > RANGE (info==NULL)
//   - Single-CB chaining of ALL SIX _encode APIs at off4=4u between 0xA5 canaries
//     + pre-encoder atomicity + 8 concurrent in-flight CBs
//   - Extreme 0.01/0.50/0.99 HETERO splits + unaligned fallback + 66-call recal
//   - 4-caller shared-handle GPU/HETERO/_encode/set_split TSan stress
// ---------------------------------------------------------------------------

static id<MTLBuffer> mk_shared(id<MTLDevice> dev, size_t bytes)
{
    return [dev newBufferWithLength:bytes options:MTLResourceStorageModeShared];
}

static id<MTLBuffer> mk_private_from(id<MTLDevice> dev, id<MTLCommandQueue> q,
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

static id<MTLBuffer> mk_guarded(id<MTLDevice> dev, size_t payload_bytes,
                                const void *init_data)
{
    const size_t total = 4u + payload_bytes + 64u;
    id<MTLBuffer> b = [dev newBufferWithLength:total options:MTLResourceStorageModeShared];
    memset(b.contents, 0xA5, total);
    if (init_data != NULL) {
        memcpy((uint8_t *)b.contents + 4u, init_data, payload_bytes);
    }
    return b;
}

static int check_guards(id<MTLBuffer> b, size_t payload_bytes)
{
    const uint8_t *raw = (const uint8_t *)b.contents;
    for (size_t i = 0u; i < 4u; i++) if (raw[i] != 0xA5u) return 0;
    for (size_t i = 0u; i < 64u; i++) if (raw[4u + payload_bytes + i] != 0xA5u) return 0;
    return 1;
}

static inline bm_geodyn_buf gbuf(id<MTLBuffer> b, size_t off)
{
    bm_geodyn_buf r = {(__bridge void *)b, off};
    return r;
}

static void test_hw_parity_all_six(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    printf("[geodyn_hw] 1T / 10T / GPU / HETERO / AUTO parity across all 6 pillars...\n");
    bm_gpu_geodyn *c_gpu = NULL, *c_cpu = NULL, *c_het = NULL, *c_aut = NULL;
    char msg[256];
    CHECK(bm_gpu_geodyn_create((__bridge void *)dev, (__bridge void *)q, BM_GEODYN_GPU, &c_gpu, msg, sizeof msg) == BM_OK);
    CHECK(bm_gpu_geodyn_create((__bridge void *)dev, (__bridge void *)q, BM_GEODYN_CPU, &c_cpu, msg, sizeof msg) == BM_OK);
    CHECK(bm_gpu_geodyn_create((__bridge void *)dev, (__bridge void *)q, BM_GEODYN_HETERO, &c_het, msg, sizeof msg) == BM_OK);
    CHECK(bm_gpu_geodyn_create((__bridge void *)dev, (__bridge void *)q, BM_GEODYN_AUTO, &c_aut, msg, sizeof msg) == BM_OK);

    // Pillar 1: 2D SolCx + thermal step AND 3D Stokes
    {
        uint32_t N = 32u, n = N * N, nu = (N + 1u) * N, nv = N * (N + 1u);
        id<MTLBuffer> b_eta = mk_shared(dev, n * 4u), b_fx = mk_shared(dev, n * 4u);
        id<MTLBuffer> b_fy = mk_shared(dev, n * 4u), b_ti = mk_shared(dev, n * 4u);
        id<MTLBuffer> b_ux_c = mk_shared(dev, nu * 4u), b_uy_c = mk_shared(dev, nv * 4u);
        id<MTLBuffer> b_pr_c = mk_shared(dev, n * 4u), b_to_c = mk_shared(dev, n * 4u), b_ss_c = mk_shared(dev, 32u);
        id<MTLBuffer> b_ux_g = mk_shared(dev, nu * 4u), b_uy_g = mk_shared(dev, nv * 4u);
        id<MTLBuffer> b_pr_g = mk_shared(dev, n * 4u), b_to_g = mk_shared(dev, n * 4u), b_ss_g = mk_shared(dev, 32u);
        float *eta = (float *)b_eta.contents, *fx = (float *)b_fx.contents;
        float *fy = (float *)b_fy.contents, *ti = (float *)b_ti.contents;
        for (uint32_t j = 0u; j < N; j++) {
            float y = ((float)j + 0.5f) / (float)N;
            for (uint32_t i = 0u; i < N; i++) {
                float x = ((float)i + 0.5f) / (float)N;
                eta[j * N + i] = x < 0.5f ? 1.0f : 50.0f;
                fx[j * N + i] = 0.0f;
                fy[j * N + i] = -sinf((float)TG_PI * y) * cosf((float)TG_PI * x);
                ti[j * N + i] = 1.0f + 0.3f * sinf((float)TG_PI * x) * sinf((float)TG_PI * y);
            }
        }
        bm_geodyn_stokes_params sp = bm_geodyn_stokes_params_default(N, N, 1u, 16u);
        sp.buoy_coeff = 0.5f; sp.t_ref = 1.0f; sp.kappa_t = 0.01f; sp.dt = 1.0e-3f;
        sp.flags = BM_GEODYN_STOKES_FLAG_THERMAL_STEP;
        bm_geodyn_buf z = {NULL, 0u};
        bm_geodyn_info ic, ig;
        CHECK(bm_gpu_geodyn_stokes_f32(c_cpu, gbuf(b_eta,0), gbuf(b_fx,0), gbuf(b_fy,0), z, gbuf(b_ti,0),
                                       gbuf(b_ux_c,0), gbuf(b_uy_c,0), z, gbuf(b_pr_c,0), gbuf(b_to_c,0),
                                       gbuf(b_ss_c,0), &sp, &ic) == BM_OK);
        CHECK(bm_gpu_geodyn_stokes_f32(c_gpu, gbuf(b_eta,0), gbuf(b_fx,0), gbuf(b_fy,0), z, gbuf(b_ti,0),
                                       gbuf(b_ux_g,0), gbuf(b_uy_g,0), z, gbuf(b_pr_g,0), gbuf(b_to_g,0),
                                       gbuf(b_ss_g,0), &sp, &ig) == BM_OK);
        CHECK(rel_l2_f32((float *)b_ux_g.contents, (float *)b_ux_c.contents, nu) < 1.0e-5);
        CHECK(rel_l2_f32((float *)b_uy_g.contents, (float *)b_uy_c.contents, nv) < 1.0e-5);
        CHECK(rel_l2_f32((float *)b_pr_g.contents, (float *)b_pr_c.contents, n) < 1.0e-5);
        CHECK(rel_l2_f32((float *)b_to_g.contents, (float *)b_to_c.contents, n) < 1.0e-5);
        CHECK(rel_l2_f32((float *)b_ss_g.contents, (float *)b_ss_c.contents, 8u) < 5.0e-5);

        // 3D Stokes GPU == CPU parity
        uint32_t nx3 = 8u, ny3 = 8u, nz3 = 4u, n3 = nx3 * ny3 * nz3;
        id<MTLBuffer> eta3 = mk_shared(dev, n3*4u), fx3 = mk_shared(dev, n3*4u), fy3 = mk_shared(dev, n3*4u), fz3 = mk_shared(dev, n3*4u);
        id<MTLBuffer> ux3c = mk_shared(dev, 9*8*4*4u), uy3c = mk_shared(dev, 8*9*4*4u), uz3c = mk_shared(dev, 8*8*5*4u), pr3c = mk_shared(dev, n3*4u);
        id<MTLBuffer> ux3g = mk_shared(dev, 9*8*4*4u), uy3g = mk_shared(dev, 8*9*4*4u), uz3g = mk_shared(dev, 8*8*5*4u), pr3g = mk_shared(dev, n3*4u);
        for (uint32_t i = 0u; i < n3; i++) {
            ((float *)eta3.contents)[i] = 1.0f + 0.3f * (float)(i % 4u);
            ((float *)fx3.contents)[i] = 0.0f;
            ((float *)fy3.contents)[i] = sinf((float)i * 0.2f);
            ((float *)fz3.contents)[i] = cosf((float)i * 0.15f);
        }
        bm_geodyn_stokes_params sp3 = bm_geodyn_stokes_params_default(nx3, ny3, nz3, 8u);
        CHECK(bm_gpu_geodyn_stokes_f32(c_cpu, gbuf(eta3,0), gbuf(fx3,0), gbuf(fy3,0), gbuf(fz3,0), z,
                                       gbuf(ux3c,0), gbuf(uy3c,0), gbuf(uz3c,0), gbuf(pr3c,0), z, z, &sp3, NULL) == BM_OK);
        CHECK(bm_gpu_geodyn_stokes_f32(c_gpu, gbuf(eta3,0), gbuf(fx3,0), gbuf(fy3,0), gbuf(fz3,0), z,
                                       gbuf(ux3g,0), gbuf(uy3g,0), gbuf(uz3g,0), gbuf(pr3g,0), z, z, &sp3, NULL) == BM_OK);
        CHECK(rel_l2_f32((float *)ux3g.contents, (float *)ux3c.contents, 9*8*4u) < 1.0e-5);
        CHECK(rel_l2_f32((float *)uy3g.contents, (float *)uy3c.contents, 8*9*4u) < 1.0e-5);
        CHECK(rel_l2_f32((float *)uz3g.contents, (float *)uz3c.contents, 8*8*5u) < 1.0e-5);
        CHECK(rel_l2_f32((float *)pr3g.contents, (float *)pr3c.contents, n3) < 1.0e-5);
    }

    // Pillar 2: Okada CPU == GPU == HETERO == AUTO (surface, subsurface, near-vertical & vertical dips)
    {
        uint32_t no = 2048u, nf = 16u;
        id<MTLBuffer> b_obs = mk_shared(dev, no * 3u * 4u), b_flt = mk_shared(dev, nf * 12u * 4u);
        id<MTLBuffer> d_c = mk_shared(dev, no*3u*4u), g_c = mk_shared(dev, no*9u*4u), s_c = mk_shared(dev, no*6u*4u), f_c = mk_shared(dev, no*4u);
        id<MTLBuffer> d_g = mk_shared(dev, no*3u*4u), g_g = mk_shared(dev, no*9u*4u), s_g = mk_shared(dev, no*6u*4u), f_g = mk_shared(dev, no*4u);
        id<MTLBuffer> d_h = mk_shared(dev, no*3u*4u), g_h = mk_shared(dev, no*9u*4u), s_h = mk_shared(dev, no*6u*4u), f_h = mk_shared(dev, no*4u);
        float *obs = (float *)b_obs.contents, *flt = (float *)b_flt.contents;
        for (uint32_t i = 0u; i < no; i++) {
            obs[i*3+0] = -2e4f + 20.0f * (float)i;
            obs[i*3+1] = 1e4f * sinf((float)i * 0.05f);
            obs[i*3+2] = (i & 3u) == 0u ? 0.0f : -500.0f * (float)(i & 3u);
        }
        for (uint32_t f = 0u; f < nf; f++) {
            float *r = flt + f * 12u;
            r[0] = -3000.0f + 400.0f * (float)f; r[1] = 2000.0f * cosf((float)f);
            r[2] = 6000.0f; r[3] = 4000.0f; r[4] = 2500.0f; r[5] = 0.4f * (float)f;
            r[6] = (f == 0u) ? (float)TG_HALF_PI : (f == 1u ? (float)(89.99 * TG_PI / 180.0) : (0.3f + 0.08f * (float)f));
            r[7] = 1.2f; r[8] = -0.6f; r[9] = 0.25f; r[10] = 0.0f; r[11] = 0.0f;
        }
        bm_geodyn_okada_params op = bm_geodyn_okada_params_default(no, nf);
        op.friction_mu = 0.4f;
        bm_geodyn_info ic, ig, ih;
        CHECK(bm_gpu_geodyn_okada_f32(c_cpu, gbuf(b_obs,0), gbuf(b_flt,0), gbuf(d_c,0), gbuf(g_c,0), gbuf(s_c,0), gbuf(f_c,0), &op, &ic) == BM_OK);
        CHECK(bm_gpu_geodyn_okada_f32(c_gpu, gbuf(b_obs,0), gbuf(b_flt,0), gbuf(d_g,0), gbuf(g_g,0), gbuf(s_g,0), gbuf(f_g,0), &op, &ig) == BM_OK);
        CHECK(bm_gpu_geodyn_okada_f32(c_het, gbuf(b_obs,0), gbuf(b_flt,0), gbuf(d_h,0), gbuf(g_h,0), gbuf(s_h,0), gbuf(f_h,0), &op, &ih) == BM_OK);
        CHECK(rel_l2_f32((float *)d_g.contents, (float *)d_c.contents, no * 3u) < 1.0e-5);
        CHECK(rel_l2_f32((float *)g_g.contents, (float *)g_c.contents, no * 9u) < 1.0e-5);
        CHECK(rel_l2_f32((float *)s_g.contents, (float *)s_c.contents, no * 6u) < 5.0e-5);
        CHECK(rel_l2_f32((float *)f_g.contents, (float *)f_c.contents, no) < 5.0e-5);
        CHECK(rel_l2_f32((float *)d_h.contents, (float *)d_c.contents, no * 3u) < 1.0e-5);
        CHECK(rel_l2_f32((float *)f_h.contents, (float *)f_c.contents, no) < 5.0e-5);
        CHECK(ih.gpu_items + ih.cpu_items == no);
        CHECK(bm_gpu_geodyn_okada_f32(c_aut, gbuf(b_obs,0), gbuf(b_flt,0), gbuf(d_h,0), gbuf(g_h,0), gbuf(s_h,0), gbuf(f_h,0), &op, NULL) == BM_OK);
        CHECK(rel_l2_f32((float *)d_h.contents, (float *)d_c.contents, no * 3u) < 1.0e-5);
    }

    // Pillar 3: Flexure Spectral + Variable-D Clamped PCG GPU == CPU parity
    {
        uint32_t nx = 64u, ny = 64u, n = nx * ny;
        id<MTLBuffer> b_q = mk_shared(dev, n*4u), b_d = mk_shared(dev, n*4u);
        id<MTLBuffer> wc = mk_shared(dev, n*4u), mc = mk_shared(dev, n*3u*4u), sc = mk_shared(dev, n*4u), fsc = mk_shared(dev, 32u);
        id<MTLBuffer> wg = mk_shared(dev, n*4u), mg = mk_shared(dev, n*3u*4u), sg = mk_shared(dev, n*4u), fsg = mk_shared(dev, 32u);
        for (uint32_t j = 0u; j < ny; j++) {
            for (uint32_t i = 0u; i < nx; i++) {
                double rx = (double)i - 32.0, ry = (double)j - 32.0;
                ((float *)b_q.contents)[j*nx+i] = (float)(2.0e7 * exp(-(rx*rx + ry*ry) / 36.0));
                ((float *)b_d.contents)[j*nx+i] = (float)(1.0e21 * (1.0 + 3.0 * ((double)i / nx)));
            }
        }
        // Spectral
        bm_geodyn_flexure_params fp_sp = bm_geodyn_flexure_params_default(nx, ny, 64u, 5000.0f, 5000.0f);
        fp_sp.d_const = 2.0e21f; fp_sp.flags = BM_GEODYN_FLEX_FLAG_SPECTRAL;
        bm_geodyn_buf z = {NULL, 0u};
        CHECK(bm_gpu_geodyn_flexure_f32(c_cpu, gbuf(b_q,0), z, gbuf(wc,0), gbuf(mc,0), gbuf(sc,0), gbuf(fsc,0), &fp_sp, NULL) == BM_OK);
        CHECK(bm_gpu_geodyn_flexure_f32(c_gpu, gbuf(b_q,0), z, gbuf(wg,0), gbuf(mg,0), gbuf(sg,0), gbuf(fsg,0), &fp_sp, NULL) == BM_OK);
        CHECK(rel_l2_f32((float *)wg.contents, (float *)wc.contents, n) < 1.0e-5);
        CHECK(rel_l2_f32((float *)mg.contents, (float *)mc.contents, n * 3u) < 2.0e-5);
        CHECK(rel_l2_f32((float *)sg.contents, (float *)sc.contents, n) < 1.0e-5);
        // Variable-D Clamped PCG (1-iter exact Ap check + converged solve)
        bm_geodyn_flexure_params fp_cg1 = bm_geodyn_flexure_params_default(nx, ny, 1u, 5000.0f, 5000.0f);
        fp_cg1.flags = BM_GEODYN_FLEX_FLAG_CLAMPED_BC | BM_GEODYN_FLEX_FLAG_FIXED_ITERS;
        CHECK(bm_gpu_geodyn_flexure_f32(c_cpu, gbuf(b_q,0), gbuf(b_d,0), gbuf(wc,0), z, z, z, &fp_cg1, NULL) == BM_OK);
        CHECK(bm_gpu_geodyn_flexure_f32(c_gpu, gbuf(b_q,0), gbuf(b_d,0), gbuf(wg,0), z, z, z, &fp_cg1, NULL) == BM_OK);
        CHECK(rel_l2_f32((float *)wg.contents, (float *)wc.contents, n) < 1.0e-6);

        bm_geodyn_flexure_params fp_cg = bm_geodyn_flexure_params_default(nx, ny, 600u, 5000.0f, 5000.0f);
        fp_cg.flags = BM_GEODYN_FLEX_FLAG_CLAMPED_BC;
        fp_cg.yield_stress = 5.0e7f;
        CHECK(bm_gpu_geodyn_flexure_f32(c_cpu, gbuf(b_q,0), gbuf(b_d,0), gbuf(wc,0), gbuf(mc,0), gbuf(sc,0), gbuf(fsc,0), &fp_cg, NULL) == BM_OK);
        CHECK(bm_gpu_geodyn_flexure_f32(c_gpu, gbuf(b_q,0), gbuf(b_d,0), gbuf(wg,0), gbuf(mg,0), gbuf(sg,0), gbuf(fsg,0), &fp_cg, NULL) == BM_OK);
        CHECK(rel_l2_f32((float *)wg.contents, (float *)wc.contents, n) < 1.0e-5);
        CHECK(rel_l2_f32((float *)mg.contents, (float *)mc.contents, n * 3u) < 1.5e-4);
        CHECK(rel_l2_f32((float *)sg.contents, (float *)sc.contents, n) < 1.0e-5);
        CHECK(rel_l2_f32((float *)fsg.contents, (float *)fsc.contents, 8u) < 5.0e-5);
    }

    // Pillar 4: Subduction Batchelor + Wang-PCR ADI GPU == CPU parity (test both N <= 128 and N = 256!)
    {
        uint32_t nx = 256u, ny = 64u, n = nx * ny;
        id<MTLBuffer> b_ti = mk_shared(dev, n*4u), b_hr = mk_shared(dev, n*4u);
        id<MTLBuffer> toc = mk_shared(dev, n*4u), vxc = mk_shared(dev, n*4u), vzc = mk_shared(dev, n*4u);
        id<MTLBuffer> hfc = mk_shared(dev, nx*4u), sgc = mk_shared(dev, ny*4u), ssc = mk_shared(dev, 32u);
        id<MTLBuffer> tog = mk_shared(dev, n*4u), vxg = mk_shared(dev, n*4u), vzg = mk_shared(dev, n*4u);
        id<MTLBuffer> hfg = mk_shared(dev, nx*4u), sgg = mk_shared(dev, ny*4u), ssg = mk_shared(dev, 32u);
        for (uint32_t j = 0u; j < ny; j++) {
            for (uint32_t i = 0u; i < nx; i++) {
                ((float *)b_ti.contents)[j*nx+i] = 273.15f + 20.0f * (float)j;
                ((float *)b_hr.contents)[j*nx+i] = 1.0e-6f * expf(-0.05f * (float)j);
            }
        }
        bm_geodyn_subduction_params sp = bm_geodyn_subduction_params_default(nx, ny, 16u, 3000.0f, 3000.0f, 2.0e12f);
        sp.v_slab = 1.5e-9f; sp.h_override = 24000.0f; sp.shear_tau = 2.0e7f;
        bm_geodyn_buf z = {NULL, 0u};
        CHECK(bm_gpu_geodyn_subduction_f32(c_cpu, gbuf(b_ti,0), gbuf(b_hr,0), z, z, gbuf(toc,0), gbuf(vxc,0), gbuf(vzc,0), gbuf(hfc,0), gbuf(sgc,0), gbuf(ssc,0), &sp, NULL) == BM_OK);
        CHECK(bm_gpu_geodyn_subduction_f32(c_gpu, gbuf(b_ti,0), gbuf(b_hr,0), z, z, gbuf(tog,0), gbuf(vxg,0), gbuf(vzg,0), gbuf(hfg,0), gbuf(sgg,0), gbuf(ssg,0), &sp, NULL) == BM_OK);
        CHECK(rel_l2_f32((float *)tog.contents, (float *)toc.contents, n) < 1.0e-5);
        CHECK(rel_l2_f32((float *)vxg.contents, (float *)vxc.contents, n) < 1.0e-5);
        CHECK(rel_l2_f32((float *)vzg.contents, (float *)vzc.contents, n) < 1.0e-5);
        CHECK(rel_l2_f32((float *)hfg.contents, (float *)hfc.contents, nx) < 5.0e-5);
        CHECK(rel_l2_f32((float *)sgg.contents, (float *)sgc.contents, ny) < 1.0e-5);
        CHECK(rel_l2_f32((float *)ssg.contents, (float *)ssc.contents, 8u) < 5.0e-5);
    }

    // Pillar 5: Viscoelastic (Maxwell + Burgers + SDIRK2 + Creep + Slip) CPU == GPU == HETERO
    {
        uint32_t B = 2048u, Nt = 64u;
        id<MTLBuffer> b_cfg = mk_shared(dev, B*16u*4u);
        id<MTLBuffer> sc = mk_shared(dev, B*Nt*4u), mc = mk_shared(dev, B*Nt*4u), vc = mk_shared(dev, B*Nt*4u), stc = mk_shared(dev, B*8u*4u);
        id<MTLBuffer> sg = mk_shared(dev, B*Nt*4u), mg = mk_shared(dev, B*Nt*4u), vg = mk_shared(dev, B*Nt*4u), stg = mk_shared(dev, B*8u*4u);
        id<MTLBuffer> sh = mk_shared(dev, B*Nt*4u), mh = mk_shared(dev, B*Nt*4u), vh = mk_shared(dev, B*Nt*4u), sth = mk_shared(dev, B*8u*4u);
        float *cfg = (float *)b_cfg.contents;
        memset(cfg, 0, B * 16u * 4u);
        for (uint32_t b = 0u; b < B; b++) {
            float *r = cfg + b * 16u;
            r[0]=3.0e10f; r[1]=1.0e18f + 1.0e16f*(float)(b & 31u);
            r[2]=(b & 1u) ? 5.0e10f : 0.0f; r[3]=(b & 1u) ? 2.0e17f : 0.0f;
            r[4]=2.5e7f; r[5]=1.0e-13f; r[6]=5.0e7f; r[7]=0.60f;
            r[8]=0.010f; r[9]=0.015f; r[10]=0.02f; r[11]=1.0e-6f;
            r[12]=1.2e-6f; r[13]=1.0e4f;
            r[14]=(b & 2u) ? 1.0e6f : 0.0f; r[15]=(b & 2u) ? 1.0e-6f : 0.0f;
        }
        bm_geodyn_viscoelastic_params vp = bm_geodyn_viscoelastic_params_default(B, Nt, 50.0f);
        bm_geodyn_buf z = {NULL, 0u};
        bm_geodyn_info ic, ig, ih;
        CHECK(bm_gpu_geodyn_viscoelastic_f32(c_cpu, gbuf(b_cfg,0), z, gbuf(sc,0), gbuf(mc,0), gbuf(vc,0), gbuf(stc,0), &vp, &ic) == BM_OK);
        CHECK(bm_gpu_geodyn_viscoelastic_f32(c_gpu, gbuf(b_cfg,0), z, gbuf(sg,0), gbuf(mg,0), gbuf(vg,0), gbuf(stg,0), &vp, &ig) == BM_OK);
        CHECK(bm_gpu_geodyn_viscoelastic_f32(c_het, gbuf(b_cfg,0), z, gbuf(sh,0), gbuf(mh,0), gbuf(vh,0), gbuf(sth,0), &vp, &ih) == BM_OK);
        CHECK(rel_l2_f32((float *)sg.contents, (float *)sc.contents, (size_t)B * Nt) < 1.0e-5);
        CHECK(rel_l2_f32((float *)mg.contents, (float *)mc.contents, (size_t)B * Nt) < 1.0e-5);
        CHECK(rel_l2_f32((float *)vg.contents, (float *)vc.contents, (size_t)B * Nt) < 1.0e-5);
        CHECK(rel_l2_f32((float *)stg.contents, (float *)stc.contents, (size_t)B * 8u) < 1.0e-5);
        CHECK(rel_l2_f32((float *)sh.contents, (float *)sc.contents, (size_t)B * Nt) < 1.0e-5);
        CHECK(rel_l2_f32((float *)mh.contents, (float *)mc.contents, (size_t)B * Nt) < 1.0e-5);
        CHECK(ih.gpu_items + ih.cpu_items == B);
    }

    // Pillar 6: Spectral GIA 2-mode + SLE + Horizontal Displacements GPU == CPU parity
    {
        uint32_t nx = 64u, ny = 64u, n = nx * ny;
        id<MTLBuffer> b_ice = mk_shared(dev, n*4u), b_oc = mk_shared(dev, n*4u);
        id<MTLBuffer> upc = mk_shared(dev, n*4u), gec = mk_shared(dev, n*4u), rsc = mk_shared(dev, n*4u), huc = mk_shared(dev, n*4u), hvc = mk_shared(dev, n*4u), gsc = mk_shared(dev, 32u);
        id<MTLBuffer> upg = mk_shared(dev, n*4u), geg = mk_shared(dev, n*4u), rsg = mk_shared(dev, n*4u), hug = mk_shared(dev, n*4u), hvg = mk_shared(dev, n*4u), gsg = mk_shared(dev, 32u);
        for (uint32_t j = 0u; j < ny; j++) {
            for (uint32_t i = 0u; i < nx; i++) {
                double r = hypot((double)i - 32.0, (double)j - 32.0);
                ((float *)b_ice.contents)[j*nx+i] = r < 14.0 ? (float)(2000.0 * (1.0 - r / 14.0)) : 0.0f;
                ((float *)b_oc.contents)[j*nx+i] = r < 14.0 ? 0.0f : 1.0f;
            }
        }
        bm_geodyn_gia_params gp = bm_geodyn_gia_params_default(nx, ny, 8u, 4.0e6f, 4.0e6f, 3.15576e10f);
        gp.n_sle_iters = 2u; gp.eta_2 = 4.0e21f; gp.mode_w1 = 0.55f; gp.h_elastic = 0.05f;
        bm_geodyn_buf z = {NULL, 0u};
        CHECK(bm_gpu_geodyn_gia_f32(c_cpu, gbuf(b_ice,0), z, gbuf(b_oc,0), gbuf(upc,0), gbuf(gec,0), gbuf(rsc,0), gbuf(huc,0), gbuf(hvc,0), gbuf(gsc,0), &gp, NULL) == BM_OK);
        CHECK(bm_gpu_geodyn_gia_f32(c_gpu, gbuf(b_ice,0), z, gbuf(b_oc,0), gbuf(upg,0), gbuf(geg,0), gbuf(rsg,0), gbuf(hug,0), gbuf(hvg,0), gbuf(gsg,0), &gp, NULL) == BM_OK);
        CHECK(rel_l2_f32((float *)upg.contents, (float *)upc.contents, n) < 1.0e-5);
        CHECK(rel_l2_f32((float *)geg.contents, (float *)gec.contents, n) < 1.0e-5);
        CHECK(rel_l2_f32((float *)rsg.contents, (float *)rsc.contents, n) < 1.0e-5);
        CHECK(rel_l2_f32((float *)hug.contents, (float *)huc.contents, n) < 1.0e-5);
        CHECK(rel_l2_f32((float *)hvg.contents, (float *)hvc.contents, n) < 1.0e-5);
        CHECK(rel_l2_f32((float *)gsg.contents, (float *)gsc.contents, 8u) < 5.0e-5);
    }

    bm_gpu_geodyn_free(c_gpu); bm_gpu_geodyn_free(c_cpu);
    bm_gpu_geodyn_free(c_het); bm_gpu_geodyn_free(c_aut);
}

static void test_hw_private_matrix(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    printf("[geodyn_hw] strict 4-mode MTLStorageModePrivate + NONFINITE > RANGE (info==NULL)...\n");
    bm_gpu_geodyn *c_gpu = NULL, *c_cpu = NULL, *c_het = NULL, *c_aut = NULL;
    CHECK(bm_gpu_geodyn_create((__bridge void *)dev, (__bridge void *)q, BM_GEODYN_GPU, &c_gpu, NULL, 0u) == BM_OK);
    CHECK(bm_gpu_geodyn_create((__bridge void *)dev, (__bridge void *)q, BM_GEODYN_CPU, &c_cpu, NULL, 0u) == BM_OK);
    CHECK(bm_gpu_geodyn_create((__bridge void *)dev, (__bridge void *)q, BM_GEODYN_HETERO, &c_het, NULL, 0u) == BM_OK);
    CHECK(bm_gpu_geodyn_create((__bridge void *)dev, (__bridge void *)q, BM_GEODYN_AUTO, &c_aut, NULL, 0u) == BM_OK);
    bm_geodyn_buf z = {NULL, 0u};

    // 1. Stokes private matrix + NONFINITE > RANGE with info == NULL
    {
        float eta[64], fx[64], fy[64];
        for (int i = 0; i < 64; i++) { eta[i] = 1.0f; fx[i] = 0.0f; fy[i] = 0.5f; }
        id<MTLBuffer> pe = mk_private_from(dev, q, eta, 256u);
        id<MTLBuffer> px = mk_private_from(dev, q, fx, 256u);
        id<MTLBuffer> py = mk_private_from(dev, q, fy, 256u);
        id<MTLBuffer> pu = [dev newBufferWithLength:72*4u options:MTLResourceStorageModePrivate];
        id<MTLBuffer> pv = [dev newBufferWithLength:72*4u options:MTLResourceStorageModePrivate];
        id<MTLBuffer> pp = [dev newBufferWithLength:64*4u options:MTLResourceStorageModePrivate];
        bm_geodyn_stokes_params sp = bm_geodyn_stokes_params_default(8u, 8u, 1u, 4u);
        CHECK(bm_gpu_geodyn_stokes_f32(c_cpu, gbuf(pe,0), gbuf(px,0), gbuf(py,0), z, z, gbuf(pu,0), gbuf(pv,0), z, gbuf(pp,0), z, z, &sp, NULL) == BM_ERR_ARG);
        CHECK(bm_gpu_geodyn_stokes_f32(c_het, gbuf(pe,0), gbuf(px,0), gbuf(py,0), z, z, gbuf(pu,0), gbuf(pv,0), z, gbuf(pp,0), z, z, &sp, NULL) == BM_ERR_ARG);
        CHECK(bm_gpu_geodyn_stokes_f32(c_gpu, gbuf(pe,0), gbuf(px,0), gbuf(py,0), z, z, gbuf(pu,0), gbuf(pv,0), z, gbuf(pp,0), z, z, &sp, NULL) == BM_OK);
        CHECK(bm_gpu_geodyn_stokes_f32(c_aut, gbuf(pe,0), gbuf(px,0), gbuf(py,0), z, z, gbuf(pu,0), gbuf(pv,0), z, gbuf(pp,0), z, z, &sp, NULL) == BM_OK);
        // Poison private: eta=-1 (RANGE) + fx=NaN (NONFINITE) with info==NULL
        eta[3] = -1.0f; fx[9] = NAN;
        id<MTLBuffer> pe_bad = mk_private_from(dev, q, eta, 256u);
        id<MTLBuffer> px_nan = mk_private_from(dev, q, fx, 256u);
        CHECK(bm_gpu_geodyn_stokes_f32(c_gpu, gbuf(pe_bad,0), gbuf(px_nan,0), gbuf(py,0), z, z, gbuf(pu,0), gbuf(pv,0), z, gbuf(pp,0), z, z, &sp, NULL) == BM_ERR_NONFINITE);
        CHECK(bm_gpu_geodyn_stokes_f32(c_gpu, gbuf(pe_bad,0), gbuf(px,0), gbuf(py,0), z, z, gbuf(pu,0), gbuf(pv,0), z, gbuf(pp,0), z, z, &sp, NULL) == BM_ERR_RANGE);
    }

    // 2. Okada private matrix + NONFINITE > RANGE with info == NULL
    {
        float obs[12] = {0,0,0, 500,0,-100, 0,500,0, -500,500,-50};
        float flt[12] = {0,0,4000,2000,1000,0.5f,0.8f,1.0f,0,0,0,0};
        id<MTLBuffer> po = mk_private_from(dev, q, obs, sizeof obs);
        id<MTLBuffer> pf = mk_private_from(dev, q, flt, sizeof flt);
        id<MTLBuffer> pd = [dev newBufferWithLength:sizeof obs options:MTLResourceStorageModePrivate];
        bm_geodyn_okada_params op = bm_geodyn_okada_params_default(4u, 1u);
        CHECK(bm_gpu_geodyn_okada_f32(c_cpu, gbuf(po,0), gbuf(pf,0), gbuf(pd,0), z, z, z, &op, NULL) == BM_ERR_ARG);
        CHECK(bm_gpu_geodyn_okada_f32(c_het, gbuf(po,0), gbuf(pf,0), gbuf(pd,0), z, z, z, &op, NULL) == BM_ERR_ARG);
        CHECK(bm_gpu_geodyn_okada_f32(c_gpu, gbuf(po,0), gbuf(pf,0), gbuf(pd,0), z, z, z, &op, NULL) == BM_OK);
        CHECK(bm_gpu_geodyn_okada_f32(c_aut, gbuf(po,0), gbuf(pf,0), gbuf(pd,0), z, z, z, &op, NULL) == BM_OK);
        flt[2] = -5.0f; obs[11] = NAN;
        id<MTLBuffer> pf_rng = mk_private_from(dev, q, flt, sizeof flt);
        id<MTLBuffer> po_nan = mk_private_from(dev, q, obs, sizeof obs);
        CHECK(bm_gpu_geodyn_okada_f32(c_gpu, gbuf(po_nan,0), gbuf(pf_rng,0), gbuf(pd,0), z, z, z, &op, NULL) == BM_ERR_NONFINITE);
        CHECK(bm_gpu_geodyn_okada_f32(c_gpu, gbuf(po,0), gbuf(pf_rng,0), gbuf(pd,0), z, z, z, &op, NULL) == BM_ERR_RANGE);
    }

    // 3. Flexure private matrix + NONFINITE > RANGE with info == NULL
    {
        float qd[64], dd[64];
        for (int i = 0; i < 64; i++) { qd[i] = 1e6f; dd[i] = 1e21f; }
        id<MTLBuffer> pq = mk_private_from(dev, q, qd, 256u);
        id<MTLBuffer> pd = mk_private_from(dev, q, dd, 256u);
        id<MTLBuffer> pw = [dev newBufferWithLength:256u options:MTLResourceStorageModePrivate];
        bm_geodyn_flexure_params fp = bm_geodyn_flexure_params_default(8u, 8u, 8u, 1000.0f, 1000.0f);
        CHECK(bm_gpu_geodyn_flexure_f32(c_cpu, gbuf(pq,0), gbuf(pd,0), gbuf(pw,0), z, z, z, &fp, NULL) == BM_ERR_ARG);
        CHECK(bm_gpu_geodyn_flexure_f32(c_het, gbuf(pq,0), gbuf(pd,0), gbuf(pw,0), z, z, z, &fp, NULL) == BM_ERR_ARG);
        CHECK(bm_gpu_geodyn_flexure_f32(c_gpu, gbuf(pq,0), gbuf(pd,0), gbuf(pw,0), z, z, z, &fp, NULL) == BM_OK);
        CHECK(bm_gpu_geodyn_flexure_f32(c_aut, gbuf(pq,0), gbuf(pd,0), gbuf(pw,0), z, z, z, &fp, NULL) == BM_OK);
        dd[4] = -10.0f; qd[7] = NAN;
        id<MTLBuffer> pd_rng = mk_private_from(dev, q, dd, 256u);
        id<MTLBuffer> pq_nan = mk_private_from(dev, q, qd, 256u);
        CHECK(bm_gpu_geodyn_flexure_f32(c_gpu, gbuf(pq_nan,0), gbuf(pd_rng,0), gbuf(pw,0), z, z, z, &fp, NULL) == BM_ERR_NONFINITE);
        CHECK(bm_gpu_geodyn_flexure_f32(c_gpu, gbuf(pq,0), gbuf(pd_rng,0), gbuf(pw,0), z, z, z, &fp, NULL) == BM_ERR_RANGE);
    }

    // 4. Subduction private matrix
    {
        float ti[64]; for (int i = 0; i < 64; i++) ti[i] = 800.0f;
        id<MTLBuffer> pti = mk_private_from(dev, q, ti, 256u);
        id<MTLBuffer> pto = [dev newBufferWithLength:256u options:MTLResourceStorageModePrivate];
        bm_geodyn_subduction_params sb = bm_geodyn_subduction_params_default(8u, 8u, 2u, 5000.0f, 5000.0f, 1e12f);
        CHECK(bm_gpu_geodyn_subduction_f32(c_cpu, gbuf(pti,0), z, z, z, gbuf(pto,0), z, z, z, z, z, &sb, NULL) == BM_ERR_ARG);
        CHECK(bm_gpu_geodyn_subduction_f32(c_het, gbuf(pti,0), z, z, z, gbuf(pto,0), z, z, z, z, z, &sb, NULL) == BM_ERR_ARG);
        CHECK(bm_gpu_geodyn_subduction_f32(c_gpu, gbuf(pti,0), z, z, z, gbuf(pto,0), z, z, z, z, z, &sb, NULL) == BM_OK);
        CHECK(bm_gpu_geodyn_subduction_f32(c_aut, gbuf(pti,0), z, z, z, gbuf(pto,0), z, z, z, z, z, &sb, NULL) == BM_OK);
        ti[11] = INFINITY;
        id<MTLBuffer> pti_nan = mk_private_from(dev, q, ti, 256u);
        CHECK(bm_gpu_geodyn_subduction_f32(c_gpu, gbuf(pti_nan,0), z, z, z, gbuf(pto,0), z, z, z, z, z, &sb, NULL) == BM_ERR_NONFINITE);
    }

    // 5. Viscoelastic private matrix + NONFINITE > RANGE with info == NULL
    {
        float cfg[64] = {0}, sr[32] = {0};
        for (int b = 0; b < 4; b++) {
            float *r = cfg + b * 16;
            r[0]=3e10f; r[1]=1e18f; r[4]=1e7f; r[6]=5e7f; r[7]=0.6f; r[8]=0.01f; r[9]=0.012f;
            r[10]=0.01f; r[11]=1e-6f; r[12]=1e-6f; r[13]=1e4f;
        }
        id<MTLBuffer> pc = mk_private_from(dev, q, cfg, sizeof cfg);
        id<MTLBuffer> psr = mk_private_from(dev, q, sr, sizeof sr);
        id<MTLBuffer> pso = [dev newBufferWithLength:sizeof sr options:MTLResourceStorageModePrivate];
        id<MTLBuffer> pmo = [dev newBufferWithLength:sizeof sr options:MTLResourceStorageModePrivate];
        bm_geodyn_viscoelastic_params vp = bm_geodyn_viscoelastic_params_default(4u, 8u, 100.0f);
        CHECK(bm_gpu_geodyn_viscoelastic_f32(c_cpu, gbuf(pc,0), gbuf(psr,0), gbuf(pso,0), gbuf(pmo,0), z, z, &vp, NULL) == BM_ERR_ARG);
        CHECK(bm_gpu_geodyn_viscoelastic_f32(c_het, gbuf(pc,0), gbuf(psr,0), gbuf(pso,0), gbuf(pmo,0), z, z, &vp, NULL) == BM_ERR_ARG);
        CHECK(bm_gpu_geodyn_viscoelastic_f32(c_gpu, gbuf(pc,0), gbuf(psr,0), gbuf(pso,0), gbuf(pmo,0), z, z, &vp, NULL) == BM_OK);
        CHECK(bm_gpu_geodyn_viscoelastic_f32(c_aut, gbuf(pc,0), gbuf(psr,0), gbuf(pso,0), gbuf(pmo,0), z, z, &vp, NULL) == BM_OK);
        cfg[0] = -1.0f; sr[20] = NAN;
        id<MTLBuffer> pc_rng = mk_private_from(dev, q, cfg, sizeof cfg);
        id<MTLBuffer> psr_nan = mk_private_from(dev, q, sr, sizeof sr);
        CHECK(bm_gpu_geodyn_viscoelastic_f32(c_gpu, gbuf(pc_rng,0), gbuf(psr_nan,0), gbuf(pso,0), gbuf(pmo,0), z, z, &vp, NULL) == BM_ERR_NONFINITE);
        CHECK(bm_gpu_geodyn_viscoelastic_f32(c_gpu, gbuf(pc_rng,0), gbuf(psr,0), gbuf(pso,0), gbuf(pmo,0), z, z, &vp, NULL) == BM_ERR_RANGE);
    }

    // 6. GIA private matrix + NONFINITE > RANGE with info == NULL
    {
        float ice[64], oc[64];
        for (int i = 0; i < 64; i++) { ice[i] = 500.0f; oc[i] = 0.5f; }
        id<MTLBuffer> pi = mk_private_from(dev, q, ice, 256u);
        id<MTLBuffer> po = mk_private_from(dev, q, oc, 256u);
        id<MTLBuffer> pu = [dev newBufferWithLength:256u options:MTLResourceStorageModePrivate];
        id<MTLBuffer> pg = [dev newBufferWithLength:256u options:MTLResourceStorageModePrivate];
        id<MTLBuffer> pr = [dev newBufferWithLength:256u options:MTLResourceStorageModePrivate];
        bm_geodyn_gia_params gp = bm_geodyn_gia_params_default(8u, 8u, 2u, 1e6f, 1e6f, 3e10f);
        CHECK(bm_gpu_geodyn_gia_f32(c_cpu, gbuf(pi,0), z, gbuf(po,0), gbuf(pu,0), gbuf(pg,0), gbuf(pr,0), z, z, z, &gp, NULL) == BM_ERR_ARG);
        CHECK(bm_gpu_geodyn_gia_f32(c_het, gbuf(pi,0), z, gbuf(po,0), gbuf(pu,0), gbuf(pg,0), gbuf(pr,0), z, z, z, &gp, NULL) == BM_ERR_ARG);
        CHECK(bm_gpu_geodyn_gia_f32(c_gpu, gbuf(pi,0), z, gbuf(po,0), gbuf(pu,0), gbuf(pg,0), gbuf(pr,0), z, z, z, &gp, NULL) == BM_OK);
        CHECK(bm_gpu_geodyn_gia_f32(c_aut, gbuf(pi,0), z, gbuf(po,0), gbuf(pu,0), gbuf(pg,0), gbuf(pr,0), z, z, z, &gp, NULL) == BM_OK);
        oc[3] = 2.0f; ice[12] = NAN;
        id<MTLBuffer> po_rng = mk_private_from(dev, q, oc, 256u);
        id<MTLBuffer> pi_nan = mk_private_from(dev, q, ice, 256u);
        CHECK(bm_gpu_geodyn_gia_f32(c_gpu, gbuf(pi_nan,0), z, gbuf(po_rng,0), gbuf(pu,0), gbuf(pg,0), gbuf(pr,0), z, z, z, &gp, NULL) == BM_ERR_NONFINITE);
        CHECK(bm_gpu_geodyn_gia_f32(c_gpu, gbuf(pi,0), z, gbuf(po_rng,0), gbuf(pu,0), gbuf(pg,0), gbuf(pr,0), z, z, z, &gp, NULL) == BM_ERR_RANGE);
    }

    bm_gpu_geodyn_free(c_gpu); bm_gpu_geodyn_free(c_cpu);
    bm_gpu_geodyn_free(c_het); bm_gpu_geodyn_free(c_aut);
}

static void test_hw_single_cb_chaining_and_guards(id<MTLDevice> dev,
                                                  id<MTLCommandQueue> q)
{
    printf("[geodyn_hw] single-CB 6-pillar chaining at off4=4u with 0xA5 guards & 8 in-flight CBs...\n");
    bm_gpu_geodyn *ctx = NULL;
    CHECK(bm_gpu_geodyn_create((__bridge void *)dev, (__bridge void *)q, BM_GEODYN_GPU, &ctx, NULL, 0u) == BM_OK);
    const size_t off4 = 4u;
    bm_geodyn_buf z = {NULL, 0u};

    // Prepare inputs & guarded outputs at off4 = 4u for ALL 6 pillars
    float st_eta[64], st_fx[64], st_fy[64];
    for (int i = 0; i < 64; i++) { st_eta[i] = 1.0f + (float)(i & 3); st_fx[i] = 0.0f; st_fy[i] = sinf((float)i * 0.2f); }
    id<MTLBuffer> g_st_e = mk_guarded(dev, 256u, st_eta), g_st_x = mk_guarded(dev, 256u, st_fx), g_st_y = mk_guarded(dev, 256u, st_fy);
    id<MTLBuffer> g_st_ux = mk_guarded(dev, 72*4u, NULL), g_st_uy = mk_guarded(dev, 72*4u, NULL), g_st_pr = mk_guarded(dev, 256u, NULL);
    id<MTLBuffer> g_st_sm = mk_guarded(dev, 48u, NULL);
    bm_geodyn_stokes_params sp = bm_geodyn_stokes_params_default(8u, 8u, 1u, 8u);

    float ok_obs[96], ok_flt[12] = {0,0,5000,3000,1500,0.4f,0.9f,1.0f,-0.4f,0.2f,0,0};
    for (int i = 0; i < 32; i++) { ok_obs[i*3]=-3000.0f+200.0f*(float)i; ok_obs[i*3+1]=800.0f; ok_obs[i*3+2]=-100.0f; }
    id<MTLBuffer> g_ok_o = mk_guarded(dev, sizeof ok_obs, ok_obs), g_ok_f = mk_guarded(dev, sizeof ok_flt, ok_flt);
    id<MTLBuffer> g_ok_d = mk_guarded(dev, sizeof ok_obs, NULL), g_ok_c = mk_guarded(dev, 32*4u, NULL), g_ok_sm = mk_guarded(dev, 48u, NULL);
    bm_geodyn_okada_params op = bm_geodyn_okada_params_default(32u, 1u);

    float fl_q[256]; for (int i = 0; i < 256; i++) fl_q[i] = 1.0e7f * cosf((float)i * 0.1f);
    id<MTLBuffer> g_fl_q = mk_guarded(dev, sizeof fl_q, fl_q), g_fl_w = mk_guarded(dev, sizeof fl_q, NULL), g_fl_sm = mk_guarded(dev, 48u, NULL);
    bm_geodyn_flexure_params fp = bm_geodyn_flexure_params_default(16u, 16u, 16u, 2000.0f, 2000.0f);
    fp.flags = BM_GEODYN_FLEX_FLAG_SPECTRAL;

    float sb_t[256]; for (int i = 0; i < 256; i++) sb_t[i] = 300.0f + 5.0f * (float)i;
    id<MTLBuffer> g_sb_i = mk_guarded(dev, sizeof sb_t, sb_t), g_sb_o = mk_guarded(dev, sizeof sb_t, NULL), g_sb_sm = mk_guarded(dev, 48u, NULL);
    bm_geodyn_subduction_params sbp = bm_geodyn_subduction_params_default(16u, 16u, 4u, 4000.0f, 4000.0f, 1e12f);

    float vs_cfg[256] = {0};
    for (int b = 0; b < 16; b++) {
        float *r = vs_cfg + b*16;
        r[0]=3e10f; r[1]=1e18f; r[4]=1e7f; r[6]=5e7f; r[7]=0.6f; r[8]=0.01f; r[9]=0.012f;
        r[10]=0.01f; r[11]=1e-6f; r[12]=1e-6f; r[13]=1e4f;
    }
    id<MTLBuffer> g_vs_c = mk_guarded(dev, sizeof vs_cfg, vs_cfg);
    id<MTLBuffer> g_vs_s = mk_guarded(dev, 16*16*4u, NULL), g_vs_m = mk_guarded(dev, 16*16*4u, NULL), g_vs_sm = mk_guarded(dev, 48u, NULL);
    bm_geodyn_viscoelastic_params vp = bm_geodyn_viscoelastic_params_default(16u, 16u, 100.0f);

    float gi_i[256], gi_o[256];
    for (int i = 0; i < 256; i++) { gi_i[i] = (i < 64) ? 1000.0f : 0.0f; gi_o[i] = (i < 64) ? 0.0f : 1.0f; }
    id<MTLBuffer> g_gi_i = mk_guarded(dev, sizeof gi_i, gi_i), g_gi_oc = mk_guarded(dev, sizeof gi_o, gi_o);
    id<MTLBuffer> g_gi_up = mk_guarded(dev, sizeof gi_i, NULL), g_gi_ge = mk_guarded(dev, sizeof gi_i, NULL);
    id<MTLBuffer> g_gi_rs = mk_guarded(dev, sizeof gi_i, NULL), g_gi_sm = mk_guarded(dev, 48u, NULL);
    bm_geodyn_gia_params gp = bm_geodyn_gia_params_default(16u, 16u, 4u, 2e6f, 2e6f, 3e10f);

    id<MTLCommandBuffer> cb = [q commandBuffer];

    // Pre-encoder atomicity check: invalid misaligned off=2u must fail BEFORE opening encoder!
    CHECK(bm_gpu_geodyn_stokes_f32_encode(ctx, (__bridge void *)cb, gbuf(g_st_e, 2u), gbuf(g_st_x, off4), gbuf(g_st_y, off4), z, z,
                                          gbuf(g_st_ux, off4), gbuf(g_st_uy, off4), z, gbuf(g_st_pr, off4), z, z, gbuf(g_st_sm, off4), &sp) == BM_ERR_ARG);
    CHECK(bm_gpu_geodyn_okada_f32_encode(ctx, (__bridge void *)cb, gbuf(g_ok_o, off4), gbuf(g_ok_f, off4), gbuf(g_ok_o, off4), z, z, z, z, &op) == BM_ERR_ARG);

    // Chain all 6 valid encoders into the SAME single command buffer!
    CHECK(bm_gpu_geodyn_stokes_f32_encode(ctx, (__bridge void *)cb, gbuf(g_st_e, off4), gbuf(g_st_x, off4), gbuf(g_st_y, off4), z, z,
                                          gbuf(g_st_ux, off4), gbuf(g_st_uy, off4), z, gbuf(g_st_pr, off4), z, z, gbuf(g_st_sm, off4), &sp) == BM_OK);
    CHECK(bm_gpu_geodyn_okada_f32_encode(ctx, (__bridge void *)cb, gbuf(g_ok_o, off4), gbuf(g_ok_f, off4), gbuf(g_ok_d, off4), z, z,
                                         gbuf(g_ok_c, off4), gbuf(g_ok_sm, off4), &op) == BM_OK);
    CHECK(bm_gpu_geodyn_flexure_f32_encode(ctx, (__bridge void *)cb, gbuf(g_fl_q, off4), z, gbuf(g_fl_w, off4), z, z, z,
                                           gbuf(g_fl_sm, off4), &fp) == BM_OK);
    CHECK(bm_gpu_geodyn_subduction_f32_encode(ctx, (__bridge void *)cb, gbuf(g_sb_i, off4), z, z, z, gbuf(g_sb_o, off4), z, z, z, z, z,
                                              gbuf(g_sb_sm, off4), &sbp) == BM_OK);
    CHECK(bm_gpu_geodyn_viscoelastic_f32_encode(ctx, (__bridge void *)cb, gbuf(g_vs_c, off4), z, gbuf(g_vs_s, off4), gbuf(g_vs_m, off4),
                                                z, z, gbuf(g_vs_sm, off4), &vp) == BM_OK);
    CHECK(bm_gpu_geodyn_gia_f32_encode(ctx, (__bridge void *)cb, gbuf(g_gi_i, off4), z, gbuf(g_gi_oc, off4), gbuf(g_gi_up, off4),
                                       gbuf(g_gi_ge, off4), gbuf(g_gi_rs, off4), z, z, z, gbuf(g_gi_sm, off4), &gp) == BM_OK);
    [cb commit];
    [cb waitUntilCompleted];
    CHECK(cb.status == MTLCommandBufferStatusCompleted);

    // Verify ALL 0xA5 guard canaries intact
    CHECK(check_guards(g_st_ux, 72*4u) && check_guards(g_st_uy, 72*4u) && check_guards(g_st_pr, 256u) && check_guards(g_st_sm, 48u));
    CHECK(check_guards(g_ok_d, sizeof ok_obs) && check_guards(g_ok_c, 32*4u) && check_guards(g_ok_sm, 48u));
    CHECK(check_guards(g_fl_w, sizeof fl_q) && check_guards(g_fl_sm, 48u));
    CHECK(check_guards(g_sb_o, sizeof sb_t) && check_guards(g_sb_sm, 48u));
    CHECK(check_guards(g_vs_s, 16*16*4u) && check_guards(g_vs_m, 16*16*4u) && check_guards(g_vs_sm, 48u));
    CHECK(check_guards(g_gi_up, sizeof gi_i) && check_guards(g_gi_ge, sizeof gi_i) && check_guards(g_gi_rs, sizeof gi_i) && check_guards(g_gi_sm, 48u));

    // Verify all 6 summary buffers have status == 0.0f & raw_flags == 0u & expected items
    id<MTLBuffer> sums[6] = {g_st_sm, g_ok_sm, g_fl_sm, g_sb_sm, g_vs_sm, g_gi_sm};
    uint32_t exp_items[6] = {64u, 32u, 256u, 256u, 16u, 256u};
    for (int k = 0; k < 6; k++) {
        const float *sf = (const float *)((const uint8_t *)sums[k].contents + off4);
        const uint32_t *su = (const uint32_t *)((const uint8_t *)sums[k].contents + off4);
        CHECK(sf[3] == 0.0f);
        CHECK(su[11] == 0u);
        CHECK(su[4] == exp_items[k]);
        CHECK(isfinite(sf[0]) && isfinite(sf[2]) && isfinite(sf[10]));
    }

    // 8 concurrent in-flight CBs sharing one handle (tests per-slot MTLSharedEvent scratch pool!)
    id<MTLCommandBuffer> cbs[8];
    id<MTLBuffer> outs_fl[8];
    for (int k = 0; k < 8; k++) {
        outs_fl[k] = mk_shared(dev, sizeof fl_q);
        cbs[k] = [q commandBuffer];
        CHECK(bm_gpu_geodyn_flexure_f32_encode(ctx, (__bridge void *)cbs[k], gbuf(g_fl_q, off4), z,
                                               gbuf(outs_fl[k], 0u), z, z, z, z, &fp) == BM_OK);
    }
    for (int k = 0; k < 8; k++) [cbs[k] commit];
    for (int k = 0; k < 8; k++) {
        [cbs[k] waitUntilCompleted];
        CHECK(cbs[k].status == MTLCommandBufferStatusCompleted);
        CHECK(rel_l2_f32((float *)outs_fl[k].contents, (float *)((uint8_t *)g_fl_w.contents + off4), 256u) < 1.0e-6);
    }

    bm_gpu_geodyn_free(ctx);
}

static void test_hw_hetero_splits_and_recal(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    printf("[geodyn_hw] extreme 0.01/0.50/0.99 HETERO splits + unaligned fallback + 66-call recal...\n");
    bm_gpu_geodyn *ctx = NULL;
    CHECK(bm_gpu_geodyn_create((__bridge void *)dev, (__bridge void *)q, BM_GEODYN_HETERO, &ctx, NULL, 0u) == BM_OK);
    CHECK(bm_gpu_geodyn_set_split(NULL, 0.5f) == BM_ERR_ARG);
    CHECK(bm_gpu_geodyn_set_split(ctx, NAN) == BM_ERR_NONFINITE);
    CHECK(bm_gpu_geodyn_set_split(ctx, -0.1f) == BM_ERR_RANGE);
    CHECK(bm_gpu_geodyn_set_split(ctx, 1.0f) == BM_ERR_RANGE);

    // Okada extreme splits & unaligned fallback & 66-call info==NULL recalibration
    {
        uint32_t no = 2048u, nf = 8u;
        id<MTLBuffer> bo = mk_shared(dev, no*3u*4u + 16u), bf = mk_shared(dev, nf*12u*4u);
        id<MTLBuffer> bd_ref = mk_shared(dev, no*3u*4u), bd_tst = mk_shared(dev, no*3u*4u + 16u);
        for (uint32_t i = 0u; i < no; i++) {
            float *p = (float *)bo.contents + i*3u;
            p[0] = -1e4f + 10.0f*(float)i; p[1] = 2000.0f*cosf((float)i*0.02f); p[2] = -200.0f;
        }
        for (uint32_t f = 0u; f < nf; f++) {
            float *r = (float *)bf.contents + f*12u;
            memset(r, 0, 48u);
            r[0]=500.0f*(float)f; r[2]=5000.0f; r[3]=3000.0f; r[4]=2000.0f; r[5]=0.3f*(float)f; r[6]=0.8f; r[7]=1.0f;
        }
        bm_geodyn_okada_params op = bm_geodyn_okada_params_default(no, nf);
        bm_geodyn_buf z = {NULL, 0u};
        CHECK(bm_cpu_geodyn_okada_f32((float *)bo.contents, (float *)bf.contents, (float *)bd_ref.contents, NULL, NULL, NULL, &op, NULL) == BM_OK);

        float fracs[3] = {0.01f, 0.50f, 0.99f};
        for (int fi = 0; fi < 3; fi++) {
            CHECK(bm_gpu_geodyn_set_split(ctx, fracs[fi]) == BM_OK);
            bm_geodyn_info inf;
            CHECK(bm_gpu_geodyn_okada_f32(ctx, gbuf(bo,0), gbuf(bf,0), gbuf(bd_tst,0), z, z, z, &op, &inf) == BM_OK);
            CHECK(inf.gpu_items > 0u && inf.cpu_items > 0u);
            CHECK(rel_l2_f32((float *)bd_tst.contents, (float *)bd_ref.contents, no * 3u) < 1.0e-5);
        }
        // Unaligned off=4u on output -> safe fallback without cacheline tearing
        CHECK(bm_gpu_geodyn_set_split(ctx, 0.50f) == BM_OK);
        CHECK(bm_gpu_geodyn_okada_f32(ctx, gbuf(bo,0), gbuf(bf,0), gbuf(bd_tst, 4u), z, z, z, &op, NULL) == BM_OK);
        CHECK(rel_l2_f32((float *)((uint8_t *)bd_tst.contents + 4u), (float *)bd_ref.contents, no * 3u) < 1.0e-5);

        // 66-call steady adaptive recalibration with info == NULL
        CHECK(bm_gpu_geodyn_set_split(ctx, 0.0f) == BM_OK);
        for (int k = 0; k < 66; k++) {
            CHECK(bm_gpu_geodyn_okada_f32(ctx, gbuf(bo,0), gbuf(bf,0), gbuf(bd_tst,0), z, z, z, &op, NULL) == BM_OK);
        }
        CHECK(rel_l2_f32((float *)bd_tst.contents, (float *)bd_ref.contents, no * 3u) < 1.0e-5);
    }

    // Viscoelastic extreme splits + 66-call info == NULL recalibration
    {
        uint32_t B = 2048u, Nt = 32u;
        id<MTLBuffer> bc = mk_shared(dev, B*16u*4u);
        id<MTLBuffer> bs_ref = mk_shared(dev, B*Nt*4u), bm_ref = mk_shared(dev, B*Nt*4u);
        id<MTLBuffer> bs_tst = mk_shared(dev, B*Nt*4u), bm_tst = mk_shared(dev, B*Nt*4u);
        memset(bc.contents, 0, B*16u*4u);
        for (uint32_t b = 0u; b < B; b++) {
            float *r = (float *)bc.contents + b*16u;
            r[0]=3e10f; r[1]=1e18f; r[4]=1e7f; r[6]=5e7f; r[7]=0.6f; r[8]=0.01f; r[9]=0.015f;
            r[10]=0.01f; r[11]=1e-6f; r[12]=1.5e-6f; r[13]=1e4f;
        }
        bm_geodyn_viscoelastic_params vp = bm_geodyn_viscoelastic_params_default(B, Nt, 100.0f);
        bm_geodyn_buf z = {NULL, 0u};
        CHECK(bm_cpu_geodyn_viscoelastic_f32((float *)bc.contents, NULL, (float *)bs_ref.contents, (float *)bm_ref.contents, NULL, NULL, &vp, NULL) == BM_OK);
        float fracs[3] = {0.01f, 0.50f, 0.99f};
        for (int fi = 0; fi < 3; fi++) {
            CHECK(bm_gpu_geodyn_set_split(ctx, fracs[fi]) == BM_OK);
            bm_geodyn_info inf;
            CHECK(bm_gpu_geodyn_viscoelastic_f32(ctx, gbuf(bc,0), z, gbuf(bs_tst,0), gbuf(bm_tst,0), z, z, &vp, &inf) == BM_OK);
            CHECK(inf.gpu_items > 0u && inf.cpu_items > 0u);
            CHECK(rel_l2_f32((float *)bs_tst.contents, (float *)bs_ref.contents, B * Nt) < 1.0e-5);
        }
        CHECK(bm_gpu_geodyn_set_split(ctx, 0.0f) == BM_OK);
        for (int k = 0; k < 66; k++) {
            CHECK(bm_gpu_geodyn_viscoelastic_f32(ctx, gbuf(bc,0), z, gbuf(bs_tst,0), gbuf(bm_tst,0), z, z, &vp, NULL) == BM_OK);
        }
        CHECK(rel_l2_f32((float *)bs_tst.contents, (float *)bs_ref.contents, B * Nt) < 1.0e-5);
    }

    bm_gpu_geodyn_free(ctx);
}

typedef struct hw_tsan_arg {
    id<MTLDevice> dev;
    id<MTLCommandQueue> q;
    bm_gpu_geodyn *ctx;
    int tid;
    int fails;
} hw_tsan_arg;

static void *hw_tsan_worker(void *varg)
{
    hw_tsan_arg *a = (hw_tsan_arg *)varg;
    @autoreleasepool {
        bm_geodyn_buf z = {NULL, 0u};
        for (int iter = 0; iter < 4; iter++) {
            if (a->tid == 0) {
                float f = (iter & 1) ? 0.5f : 0.0f;
                if (bm_gpu_geodyn_set_split(a->ctx, f) != BM_OK) a->fails++;
                id<MTLBuffer> bo = mk_shared(a->dev, 512*3*4u), bf = mk_shared(a->dev, 4*12*4u), bd = mk_shared(a->dev, 512*3*4u);
                for (int i = 0; i < 512; i++) { float *p=(float*)bo.contents+i*3; p[0]=(float)i*10.0f; p[1]=500.0f; p[2]=-100.0f; }
                memset(bf.contents, 0, 4*12*4u);
                for (int f2=0; f2<4; f2++) { float *r=(float*)bf.contents+f2*12; r[2]=4000; r[3]=2000; r[4]=1000; r[6]=0.8f; r[7]=1.0f; }
                bm_geodyn_okada_params op = bm_geodyn_okada_params_default(512u, 4u);
                if (bm_gpu_geodyn_okada_f32(a->ctx, gbuf(bo,0), gbuf(bf,0), gbuf(bd,0), z, z, z, &op, NULL) != BM_OK) a->fails++;
            } else if (a->tid == 1) {
                id<MTLBuffer> bc = mk_shared(a->dev, 512*16*4u), bs = mk_shared(a->dev, 512*16*4u), bm = mk_shared(a->dev, 512*16*4u);
                memset(bc.contents, 0, 512*16*4u);
                for (int b=0; b<512; b++) { float *r=(float*)bc.contents+b*16; r[0]=3e10f; r[1]=1e18f; r[4]=1e7f; r[6]=5e7f; r[7]=0.6f; r[8]=0.01f; r[9]=0.012f; r[10]=0.01f; r[11]=1e-6f; r[12]=1e-6f; r[13]=1e4f; }
                bm_geodyn_viscoelastic_params vp = bm_geodyn_viscoelastic_params_default(512u, 16u, 100.0f);
                if (bm_gpu_geodyn_viscoelastic_f32(a->ctx, gbuf(bc,0), z, gbuf(bs,0), gbuf(bm,0), z, z, &vp, NULL) != BM_OK) a->fails++;
            } else if (a->tid == 2) {
                id<MTLBuffer> bq = mk_shared(a->dev, 256*4u), bw = mk_shared(a->dev, 256*4u);
                for (int i=0; i<256; i++) ((float*)bq.contents)[i] = 1e6f;
                bm_geodyn_flexure_params fp = bm_geodyn_flexure_params_default(16u, 16u, 8u, 2000.0f, 2000.0f);
                fp.flags = BM_GEODYN_FLEX_FLAG_SPECTRAL;
                id<MTLCommandBuffer> cb = [a->q commandBuffer];
                if (bm_gpu_geodyn_flexure_f32_encode(a->ctx, (__bridge void *)cb, gbuf(bq,0), z, gbuf(bw,0), z, z, z, z, &fp) != BM_OK) a->fails++;
                [cb commit]; [cb waitUntilCompleted];
            } else {
                id<MTLBuffer> bi = mk_shared(a->dev, 256*4u), bu = mk_shared(a->dev, 256*4u), bg = mk_shared(a->dev, 256*4u), br = mk_shared(a->dev, 256*4u);
                for (int i=0; i<256; i++) ((float*)bi.contents)[i] = 400.0f * sinf((float)i);
                bm_geodyn_gia_params gp = bm_geodyn_gia_params_default(16u, 16u, 2u, 1e6f, 1e6f, 3e10f);
                if (bm_gpu_geodyn_gia_f32(a->ctx, gbuf(bi,0), z, z, gbuf(bu,0), gbuf(bg,0), gbuf(br,0), z, z, z, &gp, NULL) != BM_OK) a->fails++;
            }
        }
    }
    return NULL;
}

static void test_hw_tsan_concurrency(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    printf("[geodyn_hw] 4-caller shared-handle GPU/HETERO/_encode/set_split TSan stress...\n");
    bm_gpu_geodyn *ctx = NULL;
    CHECK(bm_gpu_geodyn_create((__bridge void *)dev, (__bridge void *)q, BM_GEODYN_HETERO, &ctx, NULL, 0u) == BM_OK);
    pthread_t th[4];
    hw_tsan_arg args[4];
    for (int t = 0; t < 4; t++) {
        args[t].dev = dev; args[t].q = q; args[t].ctx = ctx; args[t].tid = t; args[t].fails = 0;
        CHECK(pthread_create(&th[t], NULL, hw_tsan_worker, &args[t]) == 0);
    }
    for (int t = 0; t < 4; t++) {
        pthread_join(th[t], NULL);
        CHECK(args[t].fails == 0);
    }
    bm_gpu_geodyn_free(ctx);
}

static void test_hw_audit_hardening(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    printf("[geodyn_hw] GPU audit hardening (min-scale harm4, Airy/GIA 0*Inf, Burgers/RS log, diag overflow)...\n");
    bm_gpu_geodyn *c_gpu = NULL;
    CHECK(bm_gpu_geodyn_create((__bridge void *)dev, (__bridge void *)q, BM_GEODYN_GPU, &c_gpu, NULL, 0u) == BM_OK);
    bm_geodyn_buf zbuf = {NULL, 0u};

    // 1. Stokes GPU extreme contrast (1e-18 vs 1e18) & diagonal overflow detection
    {
        uint32_t N = 8u, n = N * N;
        id<MTLBuffer> be = mk_shared(dev, n * 4u), bx = mk_shared(dev, n * 4u), by = mk_shared(dev, n * 4u);
        id<MTLBuffer> bu = mk_shared(dev, 72 * 4u), bv = mk_shared(dev, 72 * 4u), bp = mk_shared(dev, n * 4u), bs = mk_shared(dev, 32u);
        for (uint32_t j = 0u; j < N; j++) {
            for (uint32_t i = 0u; i < N; i++) {
                ((float *)be.contents)[j * N + i] = (i < 4u) ? 1.0e-18f : 1.0e18f;
                ((float *)bx.contents)[j * N + i] = 0.0f;
                ((float *)by.contents)[j * N + i] = -1.0e-15f;
            }
        }
        bm_geodyn_stokes_params sp = bm_geodyn_stokes_params_default(N, N, 1u, 4u);
        CHECK(bm_gpu_geodyn_stokes_f32(c_gpu, gbuf(be,0), gbuf(bx,0), gbuf(by,0), zbuf, zbuf,
                                       gbuf(bu,0), gbuf(bv,0), zbuf, gbuf(bp,0), zbuf, gbuf(bs,0), &sp, NULL) == BM_OK);
        for (uint32_t i = 0u; i < 8u; i++) CHECK(isfinite(((float *)bs.contents)[i]));

        for (uint32_t i = 0u; i < n; i++) ((float *)be.contents)[i] = 1.0e35f;
        sp.lx = 1.0e-4f; sp.ly = 1.0e-4f;
        CHECK(bm_gpu_geodyn_stokes_f32(c_gpu, gbuf(be,0), gbuf(bx,0), gbuf(by,0), zbuf, zbuf,
                                       gbuf(bu,0), gbuf(bv,0), zbuf, gbuf(bp,0), zbuf, gbuf(bs,0), &sp, NULL) == BM_ERR_NONFINITE);
    }

    // 2. Flexure GPU Airy d_const = 0 with lam^2 == +Inf (0 * +Inf guard)
    {
        id<MTLBuffer> bq = mk_shared(dev, 64 * 4u), bw = mk_shared(dev, 64 * 4u), bfs = mk_shared(dev, 32u);
        for (int i = 0; i < 64; i++) ((float *)bq.contents)[i] = 1.0e5f;
        bm_geodyn_flexure_params fp = bm_geodyn_flexure_params_default(8u, 8u, 8u, 5.0e-10f, 5.0e-10f);
        fp.d_const = 0.0f; fp.flags = BM_GEODYN_FLEX_FLAG_SPECTRAL;
        CHECK(bm_gpu_geodyn_flexure_f32(c_gpu, gbuf(bq,0), zbuf, gbuf(bw,0), zbuf, zbuf, gbuf(bfs,0), &fp, NULL) == BM_OK);
        for (int i = 0; i < 64; i++) CHECK(isfinite(((float *)bw.contents)[i]));
        for (int i = 0; i < 8; i++) CHECK(isfinite(((float *)bfs.contents)[i]));
    }

    // 3. Viscoelastic GPU overflow-free Burgers Prony & extreme V_init/V0 R&S log ratio
    {
        id<MTLBuffer> bc = mk_shared(dev, 64 * 4u), bso = mk_shared(dev, 32 * 4u), bmo = mk_shared(dev, 32 * 4u), bst = mk_shared(dev, 32 * 4u);
        memset(bc.contents, 0, 64 * 4u);
        for (int b = 0; b < 4; b++) {
            float *r = (float *)bc.contents + b * 16;
            r[0] = 1.0e24f; r[1] = 1.0e2f; r[2] = 1.0e24f; r[3] = 1.0e2f;
            r[4] = 1.0e6f; r[6] = 5.0e7f; r[7] = 0.6f; r[8] = 0.01f; r[9] = 0.015f;
            r[10] = 1.0e-20f; r[11] = 1.0e-25f; r[12] = 1.0e18f; r[13] = 1.0e-5f;
        }
        bm_geodyn_viscoelastic_params vp = bm_geodyn_viscoelastic_params_default(4u, 8u, 1.0e-22f);
        CHECK(bm_gpu_geodyn_viscoelastic_f32(c_gpu, gbuf(bc,0), zbuf, gbuf(bso,0), gbuf(bmo,0), zbuf, gbuf(bst,0), &vp, NULL) == BM_OK);
        for (int i = 0; i < 32; i++) {
            CHECK(isfinite(((float *)bso.contents)[i]));
            CHECK(isfinite(((float *)bmo.contents)[i]));
            CHECK(isfinite(((float *)bst.contents)[i]));
        }
    }

    // 4. GIA GPU rigidity_d = 0 with small lx (0 * +Inf guard)
    {
        id<MTLBuffer> bi = mk_shared(dev, 64 * 4u), bu = mk_shared(dev, 64 * 4u), bg = mk_shared(dev, 64 * 4u), br = mk_shared(dev, 64 * 4u), bgs = mk_shared(dev, 32u);
        for (int i = 0; i < 64; i++) ((float *)bi.contents)[i] = 100.0f * sinf((float)i * 0.2f);
        bm_geodyn_gia_params gp = bm_geodyn_gia_params_default(8u, 8u, 2u, 1.0e-9f, 1.0e-9f, 1.0e5f);
        gp.rigidity_d = 0.0f;
        CHECK(bm_gpu_geodyn_gia_f32(c_gpu, gbuf(bi,0), zbuf, zbuf, gbuf(bu,0), gbuf(bg,0), gbuf(br,0), zbuf, zbuf, gbuf(bgs,0), &gp, NULL) == BM_OK);
        for (int i = 0; i < 64; i++) CHECK(isfinite(((float *)bu.contents)[i]) && isfinite(((float *)bg.contents)[i]) && isfinite(((float *)br.contents)[i]));
        for (int i = 0; i < 8; i++) CHECK(isfinite(((float *)bgs.contents)[i]));
    }

    bm_gpu_geodyn_free(c_gpu);
}

static void run_hw_tests(void)
{
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (dev == nil) {
            fprintf(stderr, "No Metal device available\n");
            g_failures++;
            return;
        }
        id<MTLCommandQueue> q = [dev newCommandQueue];
        CHECK(q != nil);
        test_hw_parity_all_six(dev, q);
        test_hw_private_matrix(dev, q);
        test_hw_single_cb_chaining_and_guards(dev, q);
        test_hw_hetero_splits_and_recal(dev, q);
        test_hw_audit_hardening(dev, q);
        test_hw_tsan_concurrency(dev, q);
    }
}

int main(int argc, char **argv)
{
    if (argc > 1 && strcmp(argv[1], "hw") == 0) {
        run_hw_tests();
    } else {
        test_validation_all_pillars();
        test_stokes_physics();
        test_okada_physics();
        test_flexure_physics();
        test_subduction_physics();
        test_viscoelastic_physics();
        test_gia_physics();
        test_cpu_audit_hardening();
        test_extreme_scales_and_cpu_tsan();
    }
    if (g_failures != 0) {
        fprintf(stderr, "test_geodyn: %d failures\n", g_failures);
        return 1;
    }
    printf("test_geodyn (%s): ALL PASSED\n",
           (argc > 1 && strcmp(argv[1], "hw") == 0) ? "hw" : "cpu");
    return 0;
}
