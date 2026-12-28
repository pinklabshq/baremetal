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

#include <baremetal/aero.h>
#include <baremetal/status.h>

static int g_failures = 0;

#define CHECK(cond)                                                            \
    do {                                                                       \
        if (!(cond)) {                                                         \
            fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);    \
            g_failures++;                                                      \
        }                                                                      \
    } while (0)

#define T_PI 3.14159265358979323846
#define T_HALF_PI 1.57079632679489661923

static float max_abs_diff_f32(const float *a, const float *b, size_t n)
{
    float mx = 0.0f;
    for (size_t i = 0u; i < n; i++) {
        if (!isfinite(a[i]) || !isfinite(b[i])) return INFINITY;
        float d = fabsf(a[i] - b[i]);
        if (d > mx) mx = d;
    }
    return mx;
}

static float max_rel_diff_f32(const float *a, const float *b, size_t n,
                              float floor_v)
{
    float mx = 0.0f;
    for (size_t i = 0u; i < n; i++) {
        if (!isfinite(a[i]) || !isfinite(b[i])) return INFINITY;
        float den = fmaxf(fmaxf(fabsf(a[i]), fabsf(b[i])), floor_v);
        float d = fabsf(a[i] - b[i]) / den;
        if (d > mx) mx = d;
    }
    return mx;
}

// ---------------------------------------------------------------------------
// Analytical Geometry & Test Fixture Builders
// ---------------------------------------------------------------------------

static void build_vlm_wing(uint32_t nx, uint32_t ny, double span,
                           double root_chord, int elliptic, float *v1_xyz,
                           float *v2_xyz, float *cp_xyz, float *nrm_xyz,
                           float *area, float *s_ref_out, float *c_ref_out)
{
    double s_tot = 0.0;
    uint32_t idx = 0u;
    for (uint32_t j = 0u; j < ny; j++) {
        double th0 = (T_PI * (double)j) / (double)ny;
        double th1 = (T_PI * (double)(j + 1u)) / (double)ny;
        double y0 = elliptic ? (-0.5 * span * cos(th0))
                             : (-0.5 * span + (span * (double)j) / (double)ny);
        double y1 = elliptic
                        ? (-0.5 * span * cos(th1))
                        : (-0.5 * span + (span * (double)(j + 1u)) / (double)ny);
        double ym = 0.5 * (y0 + y1);
        double dy = y1 - y0;
        double c0 = elliptic ? (root_chord * sqrt(fmax(0.0, 1.0 - (2.0 * y0 / span) * (2.0 * y0 / span)))) : root_chord;
        double c1 = elliptic ? (root_chord * sqrt(fmax(0.0, 1.0 - (2.0 * y1 / span) * (2.0 * y1 / span)))) : root_chord;
        double cm = elliptic ? (root_chord * sqrt(fmax(0.0, 1.0 - (2.0 * ym / span) * (2.0 * ym / span)))) : root_chord;
        if (c0 < 1.0e-3 * root_chord) c0 = 1.0e-3 * root_chord;
        if (c1 < 1.0e-3 * root_chord) c1 = 1.0e-3 * root_chord;
        double xle0 = -0.25 * c0, xle1 = -0.25 * c1, xlem = -0.25 * cm;
        for (uint32_t i = 0u; i < nx; i++) {
            double f_bv = ((double)i + 0.25) / (double)nx;
            double f_cp = ((double)i + 0.75) / (double)nx;
            v1_xyz[idx * 3u + 0u] = (float)(xle0 + f_bv * c0);
            v1_xyz[idx * 3u + 1u] = (float)y0;
            v1_xyz[idx * 3u + 2u] = 0.0f;
            v2_xyz[idx * 3u + 0u] = (float)(xle1 + f_bv * c1);
            v2_xyz[idx * 3u + 1u] = (float)y1;
            v2_xyz[idx * 3u + 2u] = 0.0f;
            cp_xyz[idx * 3u + 0u] = (float)(xlem + f_cp * cm);
            cp_xyz[idx * 3u + 1u] = (float)ym;
            cp_xyz[idx * 3u + 2u] = 0.0f;
            nrm_xyz[idx * 3u + 0u] = 0.0f;
            nrm_xyz[idx * 3u + 1u] = 0.0f;
            nrm_xyz[idx * 3u + 2u] = 1.0f;
            double ap = (cm / (double)nx) * dy;
            area[idx] = (float)ap;
            s_tot += ap;
            idx++;
        }
    }
    *s_ref_out = (float)s_tot;
    *c_ref_out = (float)(s_tot / span);
}

static void build_naca4_airfoil(uint32_t n_panels, double m_cam, double p_cam,
                                double thick, float *nodes_xy)
{
    uint32_t half = n_panels / 2u;
    for (uint32_t i = 0u; i <= n_panels; i++) {
        double beta = (2.0 * T_PI * (double)i) / (double)n_panels;
        double xc = 0.5 * (1.0 + cos(beta));
        double yt = 5.0 * thick *
                    (0.2969 * sqrt(xc) - 0.1260 * xc - 0.3516 * xc * xc +
                     0.2843 * xc * xc * xc - 0.1036 * xc * xc * xc * xc);
        double yc = 0.0, dyc = 0.0;
        if (m_cam > 0.0 && p_cam > 0.0) {
            if (xc < p_cam) {
                yc = (m_cam / (p_cam * p_cam)) * (2.0 * p_cam * xc - xc * xc);
                dyc = (2.0 * m_cam / (p_cam * p_cam)) * (p_cam - xc);
            } else {
                double om = 1.0 - p_cam;
                yc = (m_cam / (om * om)) *
                     ((1.0 - 2.0 * p_cam) + 2.0 * p_cam * xc - xc * xc);
                dyc = (2.0 * m_cam / (om * om)) * (p_cam - xc);
            }
        }
        double th = atan(dyc);
        double x, y;
        if (i == 0u || i == n_panels) {
            x = 1.0;
            y = 0.0;
        } else if (i < half) {
            x = xc + yt * sin(th);
            y = yc - yt * cos(th);
        } else if (i == half) {
            x = 0.0;
            y = 0.0;
        } else {
            x = xc - yt * sin(th);
            y = yc + yt * cos(th);
        }
        nodes_xy[i * 2u + 0u] = (float)x;
        nodes_xy[i * 2u + 1u] = (float)y;
    }
}

static void build_bl_profile(uint32_t S, double beta_apg, float *s_arc,
                             float *ue)
{
    for (uint32_t k = 0u; k < S; k++) {
        double s = (double)k / (double)(S - 1u);
        s_arc[k] = (float)s;
        double u = 1.0 - beta_apg * s;
        if (u < 0.05) u = 0.05;
        ue[k] = (float)u;
    }
}

static void build_ll_wing(uint32_t M, double c_root, int elliptic,
                          double twist_tip, float *chord, float *twist)
{
    for (uint32_t k = 0u; k < M; k++) {
        double th = ((double)(k + 1u) * T_PI) / (double)(M + 1u);
        double eta = fabs(cos(th));
        chord[k] = (float)(elliptic ? (c_root * sin(th)) : c_root);
        twist[k] = (float)(twist_tip * eta);
    }
}

static void build_bemt_ideal_turbine(uint32_t Nr, uint32_t nb, double r_hub,
                                     double r_tip, double tsr_des, double cd0,
                                     float *blade)
{
    double dr = (r_tip - r_hub) / (double)Nr;
    const double cla = 2.0 * T_PI;
    const double alpha_des = 0.10;
    const double cl_des = cla * alpha_des;
    for (uint32_t j = 0u; j < Nr; j++) {
        double r = r_hub + ((double)j + 0.5) * dr;
        double lr = tsr_des * (r / r_tip);
        double a = 1.0 / 3.0;
        double ap = 0.5 * (sqrt(1.0 + (4.0 / (lr * lr)) * a * (1.0 - a)) - 1.0);
        double phi = atan2(1.0 - a, lr * (1.0 + ap));
        double sp = sin(phi), cp = cos(phi);
        double ch = (8.0 * T_PI * r * a * sp * sp) /
                    ((double)nb * (1.0 - a) * cl_des * cp);
        if (ch < 0.02) ch = 0.02;
        if (ch > 0.25 * r_tip) ch = 0.25 * r_tip;
        blade[j * 8u + 0u] = (float)r;
        blade[j * 8u + 1u] = (float)dr;
        blade[j * 8u + 2u] = (float)ch;
        blade[j * 8u + 3u] = (float)(phi - alpha_des);
        blade[j * 8u + 4u] = 0.0f;
        blade[j * 8u + 5u] = (float)cla;
        blade[j * 8u + 6u] = (float)cd0;
        blade[j * 8u + 7u] = 0.0f;
    }
}

static void build_bemt_hover_rotor(uint32_t Nr, double r_hub, double r_tip,
                                   double cd0, float *blade)
{
    double dr = (r_tip - r_hub) / (double)Nr;
    for (uint32_t j = 0u; j < Nr; j++) {
        double r = r_hub + ((double)j + 0.5) * dr;
        double x = r / r_tip;
        blade[j * 8u + 0u] = (float)r;
        blade[j * 8u + 1u] = (float)dr;
        blade[j * 8u + 2u] = (float)(0.08 * r_tip);
        blade[j * 8u + 3u] = (float)(0.16 / fmax(x, 0.30));
        blade[j * 8u + 4u] = 0.0f;
        blade[j * 8u + 5u] = (float)(2.0 * T_PI);
        blade[j * 8u + 6u] = (float)cd0;
        blade[j * 8u + 7u] = 0.0f;
    }
}

// Hodges & Pierce 2-DOF typical-section pitch-plunge matrices (Nm = 2)
static void build_typical_section_2dof(double rho_ref, double b_semi,
                                       double w_th, float *M, float *K,
                                       float *Q1, float *Q2, float *Qc,
                                       float *Qc1)
{
    const double mu = 20.0, x_th = 0.25, r_th2 = 0.5, a_h = -0.2;
    const double w_h = 0.4 * w_th;
    const double m_sec = mu * T_PI * rho_ref * b_semi * b_semi;
    const double S_th = m_sec * b_semi * x_th;
    const double I_th = m_sec * b_semi * b_semi * r_th2;
    const double K_h = m_sec * w_h * w_h;
    const double K_th = I_th * w_th * w_th;

    // Generalized coords: q = [h/b, theta]^T (nondimensional plunge + pitch)
    M[0] = (float)(m_sec * b_semi * b_semi);
    M[1] = (float)(S_th * b_semi);
    M[2] = (float)(S_th * b_semi);
    M[3] = (float)I_th;

    K[0] = (float)(K_h * b_semi * b_semi);
    K[1] = 0.0f;
    K[2] = 0.0f;
    K[3] = (float)K_th;

    // Non-circulatory Q2 (added mass: 0.5*rho*b^2 * Q2 * q'')
    // L_nc = -pi*rho*b^2 * (h'' + U*th' - b*a_h*th'')
    // M_nc = -pi*rho*b^2 * (-b*a_h*h'' + U*b*(0.5-a_h)*th' + b^2*(1/8+a_h^2)*th'')
    // In generalized force Q_gen = [b*L, M]^T = 0.5*rho*b^2*Q2*q'' + 0.5*rho*U*b*Q1*q' + ...
    const double c_nc = 2.0 * T_PI * b_semi * b_semi;
    Q2[0] = (float)(-c_nc);
    Q2[1] = (float)(c_nc * a_h);
    Q2[2] = (float)(c_nc * a_h);
    Q2[3] = (float)(-c_nc * (0.125 + a_h * a_h));

    Q1[0] = 0.0f;
    Q1[1] = (float)(-c_nc);
    Q1[2] = 0.0f;
    Q1[3] = (float)(-c_nc * (0.5 - a_h));

    // Circulatory Qc (0.5*rho*U^2*C(k)*Qc*q) & Qc1 (0.5*rho*U*b*C(k)*Qc1*q')
    // L_c = -2*pi*rho*U*b*C(k)*(h' + U*th + b*(0.5-a_h)*th')
    // M_c = b*(0.5+a_h)*(-L_c) = 2*pi*rho*U*b^2*(0.5+a_h)*C(k)*(...)
    const double c_circ = 4.0 * T_PI * b_semi * b_semi;
    const double ea = 0.5 + a_h;
    const double eb = 0.5 - a_h;
    Qc[0] = 0.0f;
    Qc[1] = (float)(-c_circ);
    Qc[2] = 0.0f;
    Qc[3] = (float)(c_circ * ea);

    Qc1[0] = (float)(-c_circ);
    Qc1[1] = (float)(-c_circ * eb);
    Qc1[2] = (float)(c_circ * ea);
    Qc1[3] = (float)(c_circ * ea * eb);
}

// ---------------------------------------------------------------------------
// Pure-Double Reference Implementations
// ---------------------------------------------------------------------------

static void ref_dense_lu_solve_d(const double *A_in, const double *b_in,
                                 double *x_out, uint32_t n)
{
    double *A = (double *)malloc((size_t)n * n * sizeof(double));
    double *b = (double *)malloc((size_t)n * sizeof(double));
    memcpy(A, A_in, (size_t)n * n * sizeof(double));
    memcpy(b, b_in, (size_t)n * sizeof(double));
    for (uint32_t k = 0u; k < n; k++) {
        uint32_t pr = k;
        double bv = fabs(A[k * n + k]);
        for (uint32_t i = k + 1u; i < n; i++) {
            double v = fabs(A[i * n + k]);
            if (v > bv) {
                bv = v;
                pr = i;
            }
        }
        if (pr != k) {
            for (uint32_t j = k; j < n; j++) {
                double t = A[k * n + j];
                A[k * n + j] = A[pr * n + j];
                A[pr * n + j] = t;
            }
            double tb = b[k];
            b[k] = b[pr];
            b[pr] = tb;
        }
        double akk = A[k * n + k];
        for (uint32_t i = k + 1u; i < n; i++) {
            double lik = A[i * n + k] / akk;
            for (uint32_t j = k + 1u; j < n; j++) A[i * n + j] -= lik * A[k * n + j];
            b[i] -= lik * b[k];
        }
    }
    for (uint32_t ii = n; ii > 0u; ii--) {
        uint32_t i = ii - 1u;
        double s = b[i];
        for (uint32_t j = i + 1u; j < n; j++) s -= A[i * n + j] * x_out[j];
        x_out[i] = s / A[i * n + i];
    }
    free(A);
    free(b);
}

static void ref_theodorsen_d(double k, double *F_out, double *G_out)
{
    if (k <= 1.0e-12) {
        *F_out = 1.0;
        *G_out = 0.0;
        return;
    }
    if (k > 1.0e5) {
        *F_out = 0.5;
        *G_out = -0.0625 / k;
        return;
    }
    double J0 = j0(k), J1 = j1(k), Y0 = y0(k), Y1 = y1(k);
    double ar = J1, ai = -Y1;
    double br = J1 + Y0, bi = J0 - Y1;
    double den = br * br + bi * bi;
    *F_out = (ar * br + ai * bi) / den;
    *G_out = (ai * br - ar * bi) / den;
}

static void ref_vlm_single_d(const float *v1, const float *v2, const float *cp,
                             const float *nrm, const float *area,
                             const float *cond, uint32_t N, double s_ref,
                             double b_ref, double c_ref, double eps2,
                             double *gam_out, double *CL_out, double *CDi_out)
{
    double *A = (double *)malloc((size_t)N * N * sizeof(double));
    double *T = (double *)malloc((size_t)N * N * sizeof(double));
    double *rhs = (double *)malloc((size_t)N * sizeof(double));
    const double inv4pi = 1.0 / (4.0 * T_PI);
    const double inv2pi = 1.0 / (2.0 * T_PI);
    for (uint32_t i = 0u; i < N; i++) {
        double px = cp[i * 3u], py = cp[i * 3u + 1u], pz = cp[i * 3u + 2u];
        double nx = nrm[i * 3u], ny = nrm[i * 3u + 1u], nz = nrm[i * 3u + 2u];
        double nn = sqrt(nx * nx + ny * ny + nz * nz);
        nx /= nn;
        ny /= nn;
        nz /= nn;
        double myi = 0.5 * ((double)v1[i * 3u + 1u] + (double)v2[i * 3u + 1u]);
        double mzi = 0.5 * ((double)v1[i * 3u + 2u] + (double)v2[i * 3u + 2u]);
        double byi = (double)v2[i * 3u + 1u] - (double)v1[i * 3u + 1u];
        double bzi = (double)v2[i * 3u + 2u] - (double)v1[i * 3u + 2u];
        for (uint32_t j = 0u; j < N; j++) {
            double r1x = px - v1[j * 3u], r1y = py - v1[j * 3u + 1u],
                   r1z = pz - v1[j * 3u + 2u];
            double r2x = px - v2[j * 3u], r2y = py - v2[j * 3u + 1u],
                   r2z = pz - v2[j * 3u + 2u];
            double nr1 = sqrt(r1x * r1x + r1y * r1y + r1z * r1z + eps2);
            double nr2 = sqrt(r2x * r2x + r2y * r2y + r2z * r2z + eps2);
            double cx = r1y * r2z - r1z * r2y;
            double cy = r1z * r2x - r1x * r2z;
            double cz = r1x * r2y - r1y * r2x;
            double c2 = cx * cx + cy * cy + cz * cz;
            double r0x = r1x - r2x, r0y = r1y - r2y, r0z = r1z - r2z;
            double r0_2 = r0x * r0x + r0y * r0y + r0z * r0z;
            double dot12 = r1x * r2x + r1y * r2y + r1z * r2z;
            double fac = (nr1 + nr2) / (nr1 * nr2 * (nr1 * nr2 + dot12) +
                                        eps2 * r0_2 + 1.0e-30);
            if (c2 < 1.0e-30) fac = 0.0;
            double vx = cx * fac, vy = cy * fac, vz = cz * fac;
            double rho2 = r2y * r2y + r2z * r2z;
            double d2 = (r2x > 0.0 ? (nr2 * rho2) / (nr2 + r2x)
                                   : nr2 * (nr2 - r2x)) +
                        eps2;
            vy += (-r2z) / d2;
            vz += r2y / d2;
            double rho1 = r1y * r1y + r1z * r1z;
            double d1 = (r1x > 0.0 ? (nr1 * rho1) / (nr1 + r1x)
                                   : nr1 * (nr1 - r1x)) +
                        eps2;
            vy -= (-r1z) / d1;
            vz -= r1y / d1;
            A[i * N + j] = inv4pi * (vx * nx + vy * ny + vz * nz);

            double dy2 = myi - v2[j * 3u + 1u], dz2 = mzi - v2[j * 3u + 2u];
            double dy1 = myi - v1[j * 3u + 1u], dz1 = mzi - v1[j * 3u + 2u];
            double t2 = (dy2 * byi + dz2 * bzi) / (dy2 * dy2 + dz2 * dz2 + eps2);
            double t1 = (dy1 * byi + dz1 * bzi) / (dy1 * dy1 + dz1 * dz1 + eps2);
            T[i * N + j] = -(t2 - t1) * inv2pi;
        }
        double al = cond[0], be = cond[1], ph = cond[2], qh = cond[3],
               rh = cond[4], vi = cond[5];
        double vx0 = vi * cos(al) * cos(be), vy0 = -vi * sin(be),
               vz0 = vi * sin(al) * cos(be);
        double ox = 2.0 * vi * ph / b_ref, oy = 2.0 * vi * qh / c_ref,
               oz = 2.0 * vi * rh / b_ref;
        double vlx = vx0 - (oy * pz - oz * py);
        double vly = vy0 - (oz * px - ox * pz);
        double vlz = vz0 - (ox * py - oy * px);
        rhs[i] = -(vlx * nx + vly * ny + vlz * nz);
    }
    ref_dense_lu_solve_d(A, rhs, gam_out, N);
    double al = cond[0], be = cond[1], vi = cond[5];
    double ca = cos(al), sa = sin(al), cb = cos(be), sb = sin(be);
    double qS = 0.5 * vi * vi * s_ref;
    double fx = 0.0, fz = 0.0, di = 0.0;
    for (uint32_t i = 0u; i < N; i++) {
        double bx = v2[i * 3u] - v1[i * 3u];
        double by = v2[i * 3u + 1u] - v1[i * 3u + 1u];
        double bz = v2[i * 3u + 2u] - v1[i * 3u + 2u];
        double vx0 = vi * ca * cb, vy0 = -vi * sb, vz0 = vi * sa * cb;
        fx += gam_out[i] * (vy0 * bz - vz0 * by);
        fz += gam_out[i] * (vx0 * by - vy0 * bx);
        double tsum = 0.0;
        for (uint32_t j = 0u; j < N; j++) tsum += T[i * N + j] * gam_out[j];
        di += 0.5 * gam_out[i] * tsum;
        (void)area;
    }
    *CL_out = (-fx * sa + fz * ca) / qS;
    *CDi_out = di / qS;
    free(A);
    free(T);
    free(rhs);
}

static void ref_panel2d_single_d(const float *xy, uint32_t N, double alpha,
                                 double *gam_out, double *cl_circ_out)
{
    uint32_t M = N + 2u;
    double *A = (double *)calloc((size_t)M * M, sizeof(double));
    double *rhs = (double *)calloc((size_t)M, sizeof(double));
    double *sol = (double *)calloc((size_t)M, sizeof(double));
    double *dx = (double *)calloc(N, sizeof(double));
    double *dy = (double *)calloc(N, sizeof(double));
    double *L = (double *)calloc(N, sizeof(double));
    double *ct = (double *)calloc(N, sizeof(double));
    double *st = (double *)calloc(N, sizeof(double));
    double *tx = (double *)calloc(N + 1u, sizeof(double));
    double *ty = (double *)calloc(N + 1u, sizeof(double));
    double *W = (double *)calloc(N + 1u, sizeof(double));
    double xmin = xy[0], xmax = xy[0];
    for (uint32_t i = 0u; i <= N; i++) {
        if (xy[i * 2u] < xmin) xmin = xy[i * 2u];
        if (xy[i * 2u] > xmax) xmax = xy[i * 2u];
    }
    for (uint32_t j = 0u; j < N; j++) {
        dx[j] = (double)xy[(j + 1u) * 2u] - (double)xy[j * 2u];
        dy[j] = (double)xy[(j + 1u) * 2u + 1u] - (double)xy[j * 2u + 1u];
        L[j] = hypot(dx[j], dy[j]);
        ct[j] = dx[j] / L[j];
        st[j] = dy[j] / L[j];
    }
    for (uint32_t i = 0u; i <= N; i++) {
        double vx = (i == 0u ? 0.5 * dx[0]
                             : (i == N ? 0.5 * dx[N - 1u]
                                       : 0.5 * (dx[i - 1u] + dx[i])));
        double vy = (i == 0u ? 0.5 * dy[0]
                             : (i == N ? 0.5 * dy[N - 1u]
                                       : 0.5 * (dy[i - 1u] + dy[i])));
        W[i] = hypot(vx, vy);
        tx[i] = vx / W[i];
        ty[i] = vy / W[i];
    }
    const double inv2pi = 1.0 / (2.0 * T_PI);
    for (uint32_t i = 0u; i <= N; i++) {
        double px = i == 0u ? (xy[0] + 0.25 * dx[0])
                            : (i == N ? (xy[N * 2u] - 0.25 * dx[N - 1u])
                                      : (double)xy[i * 2u]);
        double py = i == 0u ? (xy[1] + 0.25 * dy[0])
                            : (i == N ? (xy[N * 2u + 1u] - 0.25 * dy[N - 1u])
                                      : (double)xy[i * 2u + 1u]);
        double ti_x = tx[i], ti_y = ty[i];
        for (uint32_t j = 0u; j < N; j++) {
            if (i == 0u && j == 0u) {
                A[i * M + 0u] += -0.375;
                A[i * M + 1u] += -0.125;
                continue;
            }
            if (i == N && j == N - 1u) {
                A[i * M + (N - 1u)] += -0.125;
                A[i * M + N] += -0.375;
                continue;
            }
            double tj_ti = ct[j] * ti_x + st[j] * ti_y;
            double nj_ti = (-st[j]) * ti_x + ct[j] * ti_y;
            if (i >= 1u && i < N && (j == i || j == i - 1u)) {
                double ua = j == i ? -0.25 : 0.0;
                double ub = j == i ? 0.0 : -0.25;
                double wa = j == i ? ((log(L[j]) - 1.0) * inv2pi) : -inv2pi;
                double wb = j == i ? inv2pi : (-(log(L[j]) - 1.0) * inv2pi);
                A[i * M + j] += ua * tj_ti + wa * nj_ti;
                A[i * M + j + 1u] += ub * tj_ti + wb * nj_ti;
                continue;
            }
            double rx = px - (double)xy[j * 2u];
            double ry = py - (double)xy[j * 2u + 1u];
            double xi = rx * ct[j] + ry * st[j];
            double eta = -rx * st[j] + ry * ct[j];
            double xim = xi - L[j];
            double ell = 0.5 * log((xim * xim + eta * eta) / (xi * xi + eta * eta));
            double beta = atan2(eta * L[j], xi * xim + eta * eta);
            double inv2piL = inv2pi / L[j];
            double ub = (xi * beta + eta * ell) * inv2piL;
            double wb = (L[j] + xi * ell - eta * beta) * inv2piL;
            double ua = beta * inv2pi - ub;
            double wa = ell * inv2pi - wb;
            A[i * M + j] += ua * tj_ti + wa * nj_ti;
            A[i * M + j + 1u] += ub * tj_ti + wb * nj_ti;
        }
        A[i * M + (N + 1u)] = 1.0;
        rhs[i] = -(cos(alpha) * ti_x + sin(alpha) * ti_y);
    }
    for (uint32_t k = 0u; k <= N; k++) {
        double s = 0.0;
        for (uint32_t i = 0u; i <= N; i++) {
            if (i != k) s += W[i] * A[i * M + k];
        }
        A[k * M + k] = -s / W[k];
    }
    A[(N + 1u) * M + 0u] = 1.0;
    A[(N + 1u) * M + N] = 1.0;
    rhs[N + 1u] = 0.0;
    ref_dense_lu_solve_d(A, rhs, sol, M);
    double gint = 0.0;
    for (uint32_t i = 0u; i <= N; i++) gam_out[i] = sol[i];
    for (uint32_t j = 0u; j < N; j++) {
        gint += 0.5 * (sol[j] + sol[j + 1u]) * L[j];
    }
    *cl_circ_out = (2.0 * gint) / (xmax - xmin);
    free(A);
    free(rhs);
    free(sol);
    free(dx);
    free(dy);
    free(L);
    free(ct);
    free(st);
    free(tx);
    free(ty);
    free(W);
}

// ---------------------------------------------------------------------------
// Non-HW Test 1: Strict Parameter, Data (NONFINITE > RANGE > ARG) & Overlap
// ---------------------------------------------------------------------------

static void test_validation_and_overlaps(void)
{
    printf("[test_aero] validation, NONFINITE>RANGE>ARG & overlap checks...\n");

    // 1. Theodorsen scalar API
    float f_v = 0.0f, g_v = 0.0f;
    CHECK(bm_aero_theodorsen_f32(0.0f, &f_v, &g_v) == BM_OK);
    CHECK(fabsf(f_v - 1.0f) < 1e-6f && fabsf(g_v) < 1e-6f);
    CHECK(bm_aero_theodorsen_f32(1.0e6f, &f_v, &g_v) == BM_OK);
    CHECK(fabsf(f_v - 0.5f) < 1e-5f && fabsf(g_v) < 1e-5f);
    CHECK(bm_aero_theodorsen_f32(0.5f, NULL, &g_v) == BM_ERR_ARG);
    CHECK(bm_aero_theodorsen_f32(NAN, &f_v, &g_v) == BM_ERR_NONFINITE);
    CHECK(bm_aero_theodorsen_f32(INFINITY, &f_v, &g_v) == BM_ERR_NONFINITE);
    CHECK(bm_aero_theodorsen_f32(-0.1f, &f_v, &g_v) == BM_ERR_RANGE);

    // 2. Param checks across all 6 pillars (NONFINITE > RANGE > ARG)
    bm_aero_vlm_params vp = bm_aero_vlm_params_default(8u, 2u, 10.0f, 5.0f, 2.0f);
    CHECK(bm_aero_vlm_params_check(&vp) == BM_OK);
    CHECK(bm_aero_vlm_params_check(NULL) == BM_ERR_ARG);
    vp.n_panels = 0u;
    CHECK(bm_aero_vlm_params_check(&vp) == BM_ERR_RANGE);
    vp.n_panels = 8u;
    vp.s_ref = NAN;
    CHECK(bm_aero_vlm_params_check(&vp) == BM_ERR_NONFINITE);
    vp.s_ref = -1.0f;
    CHECK(bm_aero_vlm_params_check(&vp) == BM_ERR_RANGE);
    vp.s_ref = 10.0f;
    vp.core_rad = -1.0f;
    CHECK(bm_aero_vlm_params_check(&vp) == BM_ERR_RANGE);

    bm_aero_panel2d_params p2p =
        bm_aero_panel2d_params_default(4u, 16u, BM_AERO_COMP_INCOMP);
    CHECK(bm_aero_panel2d_params_check(&p2p) == BM_OK);
    p2p.n_panels = 3u;
    CHECK(bm_aero_panel2d_params_check(&p2p) == BM_ERR_RANGE);
    p2p.n_panels = 16u;
    p2p.x_ref = INFINITY;
    CHECK(bm_aero_panel2d_params_check(&p2p) == BM_ERR_NONFINITE);
    p2p.x_ref = 0.25f;
    p2p.comp = (bm_aero_panel2d_comp)99;
    CHECK(bm_aero_panel2d_params_check(&p2p) == BM_ERR_RANGE);

    bm_aero_bl_params blp = bm_aero_bl_params_default(4u, 16u);
    CHECK(bm_aero_bl_params_check(&blp) == BM_OK);
    blp.n_stations = 1u;
    CHECK(bm_aero_bl_params_check(&blp) == BM_ERR_RANGE);
    blp.n_stations = 16u;
    blp.h_sep_turb = NAN;
    CHECK(bm_aero_bl_params_check(&blp) == BM_ERR_NONFINITE);
    blp.h_sep_turb = 1.0f;
    CHECK(bm_aero_bl_params_check(&blp) == BM_ERR_RANGE);

    bm_aero_ll_params llp = bm_aero_ll_params_default(4u, 16u);
    CHECK(bm_aero_ll_params_check(&llp) == BM_OK);
    llp.n_polar = 1u;
    CHECK(bm_aero_ll_params_check(&llp) == BM_ERR_RANGE);
    llp.n_polar = 0u;
    llp.tol = NAN;
    CHECK(bm_aero_ll_params_check(&llp) == BM_ERR_NONFINITE);
    llp.tol = -1e-5f;
    CHECK(bm_aero_ll_params_check(&llp) == BM_ERR_RANGE);

    bm_aero_bemt_params bp = bm_aero_bemt_params_default(
        4u, 16u, 3u, BM_AERO_BEMT_TURBINE, 0.2f, 2.0f);
    CHECK(bm_aero_bemt_params_check(&bp) == BM_OK);
    bp.r_hub = 2.0f;
    CHECK(bm_aero_bemt_params_check(&bp) == BM_ERR_RANGE);
    bp.r_hub = NAN;
    CHECK(bm_aero_bemt_params_check(&bp) == BM_ERR_NONFINITE);

    bm_aero_flutter_params fp = bm_aero_flutter_params_default(8u, 2u);
    fp.n_speeds = 4u;
    CHECK(bm_aero_flutter_params_check(&fp) == BM_OK);
    fp.n_speeds = 3u;
    CHECK(bm_aero_flutter_params_check(&fp) == BM_ERR_RANGE);
    fp.n_speeds = 4u;
    fp.tol = INFINITY;
    CHECK(bm_aero_flutter_params_check(&fp) == BM_ERR_NONFINITE);

    // 3. Data validation NONFINITE > RANGE priority + pointer overlap across all 6
    // VLM
    {
        uint32_t N = 8u, C = 2u;
        float v1[24], v2[24], cp[24], nrm[24], ar[8], sref, cref;
        build_vlm_wing(2u, 4u, 4.0, 1.0, 0, v1, v2, cp, nrm, ar, &sref, &cref);
        float cond[12] = {0.08f, 0, 0, 0, 0, 50.0f, 0.08f, 0, 0, 0, 0, -5.0f};
        float gam[16], dcp[16], co[16];
        bm_aero_vlm_params vpar = bm_aero_vlm_params_default(N, C, sref, 4.0f, cref);
        CHECK(bm_cpu_aero_vlm_f32(v1, v2, cp, nrm, ar, cond, gam, dcp, co, NULL,
                                  &vpar, NULL) == BM_ERR_RANGE);
        cond[0] = NAN; // both NaN and negative V_inf present -> NONFINITE wins!
        CHECK(bm_cpu_aero_vlm_f32(v1, v2, cp, nrm, ar, cond, gam, dcp, co, NULL,
                                  &vpar, NULL) == BM_ERR_NONFINITE);
        cond[0] = 0.08f;
        cond[11] = 50.0f;
        // Overlap gamma_out == dcp_out -> BM_ERR_ARG
        CHECK(bm_cpu_aero_vlm_f32(v1, v2, cp, nrm, ar, cond, gam, gam, co, NULL,
                                  &vpar, NULL) == BM_ERR_ARG);
    }
    // Panel2D
    {
        uint32_t B = 2u, N = 16u;
        float xy[2 * 17 * 2], al[2] = {0.05f, 0.05f}, mc[2] = {0.2f, 1.1f};
        build_naca4_airfoil(N, 0.0, 0.0, 0.12, xy);
        build_naca4_airfoil(N, 0.0, 0.0, 0.12, xy + 34u);
        float gam[34], cp_o[32], co[16];
        bm_aero_panel2d_params ppar = bm_aero_panel2d_params_default(
            B, N, BM_AERO_COMP_PRANDTL_GLAUERT);
        CHECK(bm_cpu_aero_panel2d_f32(xy, al, mc, gam, NULL, cp_o, co, &ppar,
                                      NULL) == BM_ERR_RANGE);
        al[0] = NAN;
        CHECK(bm_cpu_aero_panel2d_f32(xy, al, mc, gam, NULL, cp_o, co, &ppar,
                                      NULL) == BM_ERR_NONFINITE);
        al[0] = 0.05f;
        mc[1] = 0.3f;
        CHECK(bm_cpu_aero_panel2d_f32(xy, al, mc, gam, cp_o, cp_o, co, &ppar,
                                      NULL) == BM_ERR_ARG);
    }
    // BL
    {
        uint32_t B = 2u, S = 16u;
        float sa[32], ue[32], re[2] = {1e5f, -10.0f};
        build_bl_profile(S, 0.0, sa, ue);
        build_bl_profile(S, 0.0, sa + S, ue + S);
        float th[32], hv[32], cf[32], sm[16];
        bm_aero_bl_params bpar = bm_aero_bl_params_default(B, S);
        CHECK(bm_cpu_aero_bl_f32(sa, ue, re, th, hv, cf, sm, &bpar, NULL) ==
              BM_ERR_RANGE);
        ue[3] = NAN;
        CHECK(bm_cpu_aero_bl_f32(sa, ue, re, th, hv, cf, sm, &bpar, NULL) ==
              BM_ERR_NONFINITE);
        ue[3] = 1.0f;
        re[1] = 1e5f;
        CHECK(bm_cpu_aero_bl_f32(sa, ue, re, th, th, cf, sm, &bpar, NULL) ==
              BM_ERR_ARG);
    }
    // Lifting-Line
    {
        uint32_t B = 2u, M = 8u;
        float ch[16], tw[16], cfg[16] = {10, 50, 0.08f, 6.283185f, 0, 0, 0.01f, 0,
                                         -2, 50, 0.08f, 6.283185f, 0, 0, 0.01f, 0};
        build_ll_wing(M, 1.0, 1, 0.0, ch, tw);
        build_ll_wing(M, 1.0, 1, 0.0, ch + M, tw + M);
        float gam[16], wo[16];
        bm_aero_ll_params lpar = bm_aero_ll_params_default(B, M);
        CHECK(bm_cpu_aero_lifting_line_f32(ch, tw, cfg, NULL, NULL, NULL, gam,
                                           NULL, NULL, NULL, wo, &lpar,
                                           NULL) == BM_ERR_RANGE);
        ch[0] = NAN;
        CHECK(bm_cpu_aero_lifting_line_f32(ch, tw, cfg, NULL, NULL, NULL, gam,
                                           NULL, NULL, NULL, wo, &lpar,
                                           NULL) == BM_ERR_NONFINITE);
        ch[0] = 0.5f;
        cfg[8] = 10.0f;
        CHECK(bm_cpu_aero_lifting_line_f32(ch, tw, cfg, NULL, NULL, NULL, gam,
                                           gam, NULL, NULL, wo, &lpar, NULL) ==
              BM_ERR_ARG);
    }
    // BEMT
    {
        uint32_t B = 2u, Nr = 8u;
        float bl[64], op[8] = {10, 6, 0, 1.225f, -1.0f, 6, 0, 1.225f};
        build_bemt_ideal_turbine(Nr, 3u, 0.2, 2.0, 7.0, 0.01, bl);
        float phi[16], pf[16];
        bm_aero_bemt_params bpar = bm_aero_bemt_params_default(
            B, Nr, 3u, BM_AERO_BEMT_TURBINE, 0.2f, 2.0f);
        CHECK(bm_cpu_aero_bemt_f32(bl, NULL, op, phi, NULL, NULL, NULL, NULL,
                                   pf, &bpar, NULL) == BM_ERR_RANGE);
        op[1] = NAN;
        CHECK(bm_cpu_aero_bemt_f32(bl, NULL, op, phi, NULL, NULL, NULL, NULL,
                                   pf, &bpar, NULL) == BM_ERR_NONFINITE);
        op[1] = 6.0f;
        op[4] = 10.0f;
        CHECK(bm_cpu_aero_bemt_f32(bl, NULL, op, phi, phi, NULL, NULL, NULL, pf,
                                   &bpar, NULL) == BM_ERR_ARG);
    }
    // Flutter
    {
        uint32_t B = 2u, Nm = 2u;
        float M[4], K[4], Q1[4], Q2[4], Qc[4], Qc1[4];
        build_typical_section_2dof(1.225, 0.5, 50.0, M, K, Q1, Q2, Qc, Qc1);
        float fl[8] = {30.0f, 1.225f, 0.5f, 0.0f, -5.0f, 1.225f, 0.5f, 0.0f};
        float om[4], dm[4];
        bm_aero_flutter_params fpar = bm_aero_flutter_params_default(B, Nm);
        fpar.n_speeds = 1u;
        fpar.flags = BM_AERO_FLUTTER_FLAG_SHARED_MATS;
        CHECK(bm_cpu_aero_flutter_pk_f32(M, NULL, K, NULL, Q1, Q2, Qc, Qc1, fl,
                                         om, dm, NULL, NULL, NULL, &fpar,
                                         NULL) == BM_ERR_RANGE);
        fl[0] = NAN;
        CHECK(bm_cpu_aero_flutter_pk_f32(M, NULL, K, NULL, Q1, Q2, Qc, Qc1, fl,
                                         om, dm, NULL, NULL, NULL, &fpar,
                                         NULL) == BM_ERR_NONFINITE);
        fl[0] = 30.0f;
        fl[4] = 40.0f;
        CHECK(bm_cpu_aero_flutter_pk_f32(M, NULL, K, NULL, Q1, Q2, Qc, Qc1, fl,
                                         om, om, NULL, NULL, NULL, &fpar,
                                         NULL) == BM_ERR_ARG);
    }
}

// ---------------------------------------------------------------------------
// Non-HW Test 2: Pillar 1 (3D VLM) Analytical Physics & Pure-Double Parity
// ---------------------------------------------------------------------------

static void test_pillar1_vlm_cpu(void)
{
    printf("[test_aero] Pillar 1 (3D VLM) physics & double parity...\n");
    // 1. High-AR rectangular wing thin-airfoil lift-slope limit (AR = 20)
    {
        const uint32_t nx = 4u, ny = 24u, N = nx * ny, C = 2u;
        float *v1 = (float *)malloc(N * 3u * 4u);
        float *v2 = (float *)malloc(N * 3u * 4u);
        float *cp = (float *)malloc(N * 3u * 4u);
        float *nrm = (float *)malloc(N * 3u * 4u);
        float *ar = (float *)malloc(N * 4u);
        float sref = 0.0f, cref = 0.0f;
        build_vlm_wing(nx, ny, 20.0, 1.0, 0, v1, v2, cp, nrm, ar, &sref, &cref);
        float cond[12] = {0.0f, 0, 0, 0, 0, 50.0f, 0.08726646f, 0, 0, 0, 0, 50.0f};
        float *gam1 = (float *)malloc(C * N * 4u);
        float *gam10 = (float *)malloc(C * N * 4u);
        float *dcp = (float *)malloc(C * N * 4u);
        float co1[16], co10[16];
        bm_aero_vlm_params vp = bm_aero_vlm_params_default(N, C, sref, 20.0f, cref);
        vp.threads = 1u;
        bm_aero_info info;
        CHECK(bm_cpu_aero_vlm_f32(v1, v2, cp, nrm, ar, cond, gam1, dcp, co1,
                                  NULL, &vp, &info) == BM_OK);
        vp.threads = 10u;
        CHECK(bm_cpu_aero_vlm_f32(v1, v2, cp, nrm, ar, cond, gam10, dcp, co10,
                                  NULL, &vp, NULL) == BM_OK);
        CHECK(max_abs_diff_f32(gam1, gam10, C * N) < 1e-5f);
        CHECK(max_abs_diff_f32(co1, co10, C * 8u) < 1e-5f);
        double dcl_da = (double)(co1[8] - co1[0]) / 0.08726646;
        // Finite-AR Prandtl lift slope ~ 2*pi*AR / (AR + 2) = 5.712, near 2*pi
        CHECK(dcl_da > 5.4 && dcl_da < 2.0 * T_PI);
        // Exact left-right symmetry at beta=p=r=0: CY=Cl=Cn=0
        CHECK(fabsf(co1[10]) < 1e-5f && fabsf(co1[11]) < 1e-5f &&
              fabsf(co1[13]) < 1e-5f);
        CHECK(co1[15] < 1e-5f); // linear residual

        // Pure-double reference parity on condition 1
        double *g_ref = (double *)malloc(N * sizeof(double));
        double cl_ref = 0.0, cdi_ref = 0.0;
        ref_vlm_single_d(v1, v2, cp, nrm, ar, cond + 6, N, sref, 20.0, cref,
                         1e-10, g_ref, &cl_ref, &cdi_ref);
        double max_g_err = 0.0;
        for (uint32_t i = 0u; i < N; i++) {
            double e = fabs((double)gam1[N + i] - g_ref[i]) /
                       fmax(1.0, fabs(g_ref[i]));
            if (e > max_g_err) max_g_err = e;
        }
        CHECK(max_g_err < 1e-5);
        CHECK(fabs((double)co1[8] - cl_ref) < 1e-5);
        CHECK(fabs((double)co1[9] - cdi_ref) < 1e-5);
        free(g_ref);
        free(v1);
        free(v2);
        free(cp);
        free(nrm);
        free(ar);
        free(gam1);
        free(gam10);
        free(dcp);
    }

    // 2. Prandtl elliptic wing minimum induced drag (e ~ 1.0, CDi = CL^2 / (pi*AR))
    {
        const uint32_t nx = 2u, ny = 32u, N = nx * ny, C = 1u;
        float *v1 = (float *)malloc(N * 3u * 4u);
        float *v2 = (float *)malloc(N * 3u * 4u);
        float *cp = (float *)malloc(N * 3u * 4u);
        float *nrm = (float *)malloc(N * 3u * 4u);
        float *ar = (float *)malloc(N * 4u);
        float sref = 0.0f, cref = 0.0f;
        build_vlm_wing(nx, ny, 10.0, 1.5, 1, v1, v2, cp, nrm, ar, &sref, &cref);
        float cond[6] = {0.08726646f, 0, 0, 0, 0, 50.0f};
        float *gam = (float *)malloc(N * 4u);
        float co[8];
        bm_aero_vlm_params vp = bm_aero_vlm_params_default(N, C, sref, 10.0f, cref);
        CHECK(bm_cpu_aero_vlm_f32(v1, v2, cp, nrm, ar, cond, gam, NULL, co,
                                  NULL, &vp, NULL) == BM_OK);
        double AR_eff = 100.0 / (double)sref;
        double cdi_prandtl = ((double)co[0] * (double)co[0]) / (T_PI * AR_eff);
        double e_osw = (double)co[6];
        CHECK(e_osw > 0.96 && e_osw < 1.04);
        CHECK(fabs((double)co[1] - cdi_prandtl) / cdi_prandtl < 0.04);
        free(v1);
        free(v2);
        free(cp);
        free(nrm);
        free(ar);
        free(gam);
    }
}

// ---------------------------------------------------------------------------
// Non-HW Test 3: Pillar 2 (2D Vortex-Panel) Physics & Pure-Double Parity
// ---------------------------------------------------------------------------

static void test_pillar2_panel2d_cpu(void)
{
    printf("[test_aero] Pillar 2 (2D Vortex-Panel) physics & double parity...\n");
    const uint32_t B = 4u, N = 128u;
    float *xy = (float *)malloc((size_t)B * (N + 1u) * 2u * 4u);
    build_naca4_airfoil(N, 0.0, 0.0, 0.12, xy + 0u * (N + 1u) * 2u);
    build_naca4_airfoil(N, 0.0, 0.0, 0.12, xy + 1u * (N + 1u) * 2u);
    build_naca4_airfoil(N, 0.0, 0.0, 0.12, xy + 2u * (N + 1u) * 2u);
    build_naca4_airfoil(N, 0.02, 0.4, 0.12, xy + 3u * (N + 1u) * 2u);
    float al[4] = {0.0f, 0.08726646f, -0.08726646f, 0.08726646f};
    float *gam1 = (float *)malloc((size_t)B * (N + 1u) * 4u);
    float *gam10 = (float *)malloc((size_t)B * (N + 1u) * 4u);
    float *vt = (float *)malloc((size_t)B * N * 4u);
    float *cp = (float *)malloc((size_t)B * N * 4u);
    float co1[32], co10[32];

    bm_aero_panel2d_params ppar =
        bm_aero_panel2d_params_default(B, N, BM_AERO_COMP_INCOMP);
    ppar.threads = 1u;
    CHECK(bm_cpu_aero_panel2d_f32(xy, al, NULL, gam1, vt, cp, co1, &ppar,
                                  NULL) == BM_OK);
    ppar.threads = 10u;
    CHECK(bm_cpu_aero_panel2d_f32(xy, al, NULL, gam10, vt, cp, co10, &ppar,
                                  NULL) == BM_OK);
    CHECK(max_abs_diff_f32(gam1, gam10, (size_t)B * (N + 1u)) < 1e-6f);
    CHECK(max_abs_diff_f32(co1, co10, 32u) < 1e-6f);

    // Case 0: Symmetric NACA 0012 at alpha = 0 -> Cl == 0, Cm_c/4 == 0
    CHECK(fabsf(co1[0]) < 1e-5f && fabsf(co1[1]) < 1e-5f && fabsf(co1[2]) < 1e-5f);
    // Case 1 vs Case 2: Exact antisymmetry Cl(-alpha) == -Cl(alpha), matches XFOIL ~0.603
    CHECK(fabsf(co1[8] - 0.603f) < 0.01f);
    CHECK(fabsf(co1[8] - co1[9]) / fabsf(co1[8]) < 0.01f); // Cl_circ == Cl_cp
    CHECK(fabsf(co1[8] + co1[16]) < 1e-5f);
    // Case 3: Cambered NACA 2412 at 5 deg -> matches XFOIL ~0.862, nose-down Cm < 0
    CHECK(fabsf(co1[24] - 0.862f) < 0.015f);
    CHECK(co1[26] < -0.03f);
    for (uint32_t b = 0u; b < B; b++) {
        CHECK(co1[b * 8u + 5u] < 1e-6f); // exact Kutta |g0 + gN|
        CHECK(co1[b * 8u + 6u] < 1e-5f); // linear residual
    }

    // Pure-double reference parity on NACA 2412
    double *gd = (double *)malloc((N + 1u) * sizeof(double));
    double cl_d = 0.0;
    ref_panel2d_single_d(xy + 3u * (N + 1u) * 2u, N, 0.08726646, gd, &cl_d);
    double max_e = 0.0;
    for (uint32_t i = 0u; i <= N; i++) {
        double e = fabs((double)gam1[3u * (N + 1u) + i] - gd[i]);
        if (e > max_e) max_e = e;
    }
    CHECK(max_e < 1e-4);
    CHECK(fabs((double)co1[24] - cl_d) < 1e-4);

    // SHARED_GEOM & Prandtl-Glauert / Karman-Tsien compressible scaling (M = 0.5)
    float mach[3] = {0.5f, 0.5f, 0.5f};
    float al3[3] = {0.0f, 0.08726646f, -0.08726646f};
    float co_pg[24], co_kt[24];
    bm_aero_panel2d_params sp =
        bm_aero_panel2d_params_default(3u, N, BM_AERO_COMP_PRANDTL_GLAUERT);
    sp.flags = BM_AERO_PANEL2D_FLAG_SHARED_GEOM;
    CHECK(bm_cpu_aero_panel2d_f32(xy, al3, mach, gam1, NULL, cp, co_pg, &sp,
                                  NULL) == BM_OK);
    double beta = sqrt(1.0 - 0.25);
    CHECK(fabs((double)co_pg[8] - (double)co1[8] / beta) < 1e-4);
    CHECK(fabs((double)co_pg[9] - (double)co1[9] / beta) < 1e-4);
    sp.comp = BM_AERO_COMP_KARMAN_TSIEN;
    CHECK(bm_cpu_aero_panel2d_f32(xy, al3, mach, gam1, NULL, cp, co_kt, &sp,
                                  NULL) == BM_OK);
    CHECK(co_kt[9] > co_pg[9]); // Karman-Tsien amplifies suction peaks slightly beyond PG

    free(gd);
    free(xy);
    free(gam1);
    free(gam10);
    free(vt);
    free(cp);
}

// ---------------------------------------------------------------------------
// Non-HW Test 4: Pillar 3 (Integral BL) Blasius, Turbulent & APG Separation
// ---------------------------------------------------------------------------

static void test_pillar3_bl_cpu(void)
{
    printf("[test_aero] Pillar 3 (Integral BL) Blasius, turbulent & APG...\n");
    const uint32_t B = 5u, S = 256u;
    float *sa = (float *)malloc((size_t)B * S * 4u);
    float *ue = (float *)malloc((size_t)B * S * 4u);
    float re[5] = {1.0e5f, 5.0e6f, 2.0e6f, 2.0e6f, 2.0e6f};
    build_bl_profile(S, 0.0, sa + 0u * S, ue + 0u * S);  // laminar Blasius
    build_bl_profile(S, 0.0, sa + 1u * S, ue + 1u * S);  // turbulent flat plate
    build_bl_profile(S, 0.58, sa + 2u * S, ue + 2u * S); // mild APG separation
    build_bl_profile(S, 0.68, sa + 3u * S, ue + 3u * S); // moderate APG
    build_bl_profile(S, 0.78, sa + 4u * S, ue + 4u * S); // strong APG

    float *th1 = (float *)malloc((size_t)B * S * 4u);
    float *hv1 = (float *)malloc((size_t)B * S * 4u);
    float *cf1 = (float *)malloc((size_t)B * S * 4u);
    float *th10 = (float *)malloc((size_t)B * S * 4u);
    float *hv10 = (float *)malloc((size_t)B * S * 4u);
    float *cf10 = (float *)malloc((size_t)B * S * 4u);
    float sm1[40], sm10[40];

    bm_aero_bl_params bpar = bm_aero_bl_params_default(B, S);
    bpar.threads = 1u;
    bm_aero_info info;
    CHECK(bm_cpu_aero_bl_f32(sa, ue, re, th1, hv1, cf1, sm1, &bpar, &info) ==
          BM_OK);
    bpar.threads = 10u;
    CHECK(bm_cpu_aero_bl_f32(sa, ue, re, th10, hv10, cf10, sm10, &bpar, NULL) ==
          BM_OK);
    CHECK(max_abs_diff_f32(th1, th10, (size_t)B * S) < 1e-7f);
    CHECK(max_abs_diff_f32(cf1, cf10, (size_t)B * S) < 1e-7f);
    CHECK(max_abs_diff_f32(sm1, sm10, 40u) < 1e-7f);

    // summary_out[b*8+0..7] = [cd_sy, s_tr, s_sep, cf_int, theta_te, h_te, regime, sep_flag]
    // Case 0: Exact Blasius flat-plate laminar analytical laws at Re = 1e5
    double blas_th = 0.664115 / sqrt(1.0e5);
    double blas_cf = 0.664115 / sqrt(1.0e5);
    CHECK(sm1[6] == 0.0f); // pure laminar regime (no transition)
    CHECK(sm1[7] == 0.0f); // attached (no separation)
    CHECK(fabs((double)sm1[4] - blas_th) / blas_th < 0.005);
    CHECK(fabs((double)cf1[S - 1u] - blas_cf) / blas_cf < 0.005);
    CHECK(fabs((double)sm1[0] - 2.0 * blas_th) / (2.0 * blas_th) < 0.005);
    CHECK(fabs((double)sm1[5] - 2.591) < 0.01);

    // Case 1: Turbulent flat-plate at Re = 5e6 (Michel transition + Schlichting Cf)
    double sch_cf = 0.0592 * pow(5.0e6, -0.2);
    CHECK(sm1[8u + 1u] > 0.0f && sm1[8u + 1u] < 0.45f); // Michel s_tr ~ 0.408
    CHECK(fabs((double)cf1[1u * S + (S - 1u)] - sch_cf) / sch_cf < 0.10);
    CHECK(sm1[8u + 5u] > 1.2f && sm1[8u + 5u] < 1.6f); // turbulent h_te

    // Cases 2, 3, 4: Monotonic upstream separation shift under stronger APG
    float s_sep_mild = sm1[2u * 8u + 2u];
    float s_sep_mod = sm1[3u * 8u + 2u];
    float s_sep_str = sm1[4u * 8u + 2u];
    CHECK(sm1[2u * 8u + 7u] == 1.0f && sm1[3u * 8u + 7u] == 1.0f &&
          sm1[4u * 8u + 7u] == 1.0f);
    CHECK(s_sep_str > 0.0f && s_sep_str < s_sep_mod && s_sep_mod < s_sep_mild);

    // Forced transition at x_tr_forced = 0.10 triggers turbulent flow even at Re=1e5
    bpar.x_tr_forced = 0.10f;
    CHECK(bm_cpu_aero_bl_f32(sa, ue, re, th10, hv10, cf10, sm10, &bpar, NULL) ==
          BM_OK);
    CHECK(sm10[1] > 0.09f && sm10[1] < 0.12f);
    CHECK(sm10[0] > sm1[0]); // turbulent drag > laminar drag

    free(sa);
    free(ue);
    free(th1);
    free(hv1);
    free(cf1);
    free(th10);
    free(hv10);
    free(cf10);
}


// ---------------------------------------------------------------------------
// Non-HW Test 5: Pillar 4 (Nonlinear Lifting-Line) Glauert & Stall Polar
// ---------------------------------------------------------------------------

static void test_pillar4_ll_cpu(void)
{
    printf("[test_aero] Pillar 4 (Lifting-Line) Glauert & nonlinear stall...\n");
    const uint32_t B = 3u, M = 32u;
    float ch[3 * 32], tw[3 * 32], cfg[3 * 8];
    const double span = 10.0, c_root = 1.5, vinf = 50.0, a0 = 2.0 * T_PI;
    // Case 0: Ideal elliptic linear wing -> exact Glauert closed form
    build_ll_wing(M, c_root, 1, 0.0, ch + 0u * M, tw + 0u * M);
    // Case 1: Elliptic wing with nonlinear stall roll-off at high alpha
    build_ll_wing(M, c_root, 1, 0.0, ch + 1u * M, tw + 1u * M);
    // Case 2: Rectangular twisted wing
    build_ll_wing(M, 1.0, 0, -0.05, ch + 2u * M, tw + 2u * M);

    float cfg_init[24] = {
        (float)span, (float)vinf, 0.10f, (float)a0, 0.0f, 0.0f,  0.008f, 0.004f,
        (float)span, (float)vinf, 0.28f, (float)a0, 0.0f, 18.0f, 0.008f, 0.004f,
        (float)span, (float)vinf, 0.12f, (float)a0, 0.0f, 0.0f,  0.008f, 0.004f,
    };
    memcpy(cfg, cfg_init, sizeof cfg);

    float g1[3 * 32], g10[3 * 32], aeff[3 * 32], cls[3 * 32], cdis[3 * 32];
    float wo1[24], wo10[24];
    bm_aero_ll_params lpar = bm_aero_ll_params_default(B, M);
    lpar.threads = 1u;
    bm_aero_info info;
    CHECK(bm_cpu_aero_lifting_line_f32(ch, tw, cfg, NULL, NULL, NULL, g1, aeff,
                                       cls, cdis, wo1, &lpar, &info) == BM_OK);
    lpar.threads = 10u;
    CHECK(bm_cpu_aero_lifting_line_f32(ch, tw, cfg, NULL, NULL, NULL, g10, NULL,
                                       NULL, NULL, wo10, &lpar, NULL) == BM_OK);
    CHECK(max_abs_diff_f32(g1, g10, B * M) < 1e-6f);
    CHECK(max_abs_diff_f32(wo1, wo10, 24u) < 1e-6f);
    CHECK(info.counts[1] == B);

    // Case 0: Exact Glauert elliptic wing analytical closed form!
    // S_exact = (pi/4) * span * c_root, AR = span^2 / S_exact = 4*span/(pi*c_root)
    double s_exact = 0.25 * T_PI * span * c_root;
    double ar_exact = (span * span) / s_exact;
    double cl_exact = (a0 * 0.10) / (1.0 + a0 / (T_PI * ar_exact));
    double cdi_exact = (cl_exact * cl_exact) / (T_PI * ar_exact);
    CHECK(fabs((double)wo1[5] - s_exact) < 1e-4);
    CHECK(fabs((double)wo1[4] - ar_exact) < 1e-4);
    CHECK(fabs((double)wo1[0] - cl_exact) < 1e-5);
    CHECK(fabs((double)wo1[1] - cdi_exact) < 1e-5);
    CHECK(fabs((double)wo1[3] - 1.0) < 1e-5); // exact Oswald e = 1.0000!
    CHECK(wo1[6] < 1e-5f);                    // Newton residual

    // Case 1: Nonlinear stall roll-off strictly reduces CL below linear Glauert
    double cl_lin_hi = (a0 * 0.28) / (1.0 + a0 / (T_PI * ar_exact));
    CHECK(wo1[8] > 0.5f && (double)wo1[8] < cl_lin_hi - 0.05);
    CHECK(wo1[14] < 1e-5f);

    // Case 2: Rectangular wing has Oswald efficiency strictly < 1
    CHECK(wo1[19] > 0.80f && wo1[19] < 0.995f);

    // Tabulated polar test (linear table matching a0 = 2*pi must match Case 0!)
    float pa[9], pcl[9], pcd[9];
    for (int i = 0; i < 9; i++) {
        pa[i] = -0.4f + 0.1f * (float)i;
        pcl[i] = (float)(a0 * (double)pa[i]);
        pcd[i] = 0.008f + 0.004f * pcl[i] * pcl[i];
    }
    bm_aero_ll_params tpar = bm_aero_ll_params_default(1u, M);
    tpar.n_polar = 9u;
    float g_tab[32], wo_tab[8];
    CHECK(bm_cpu_aero_lifting_line_f32(ch, tw, cfg, pa, pcl, pcd, g_tab, NULL,
                                       NULL, NULL, wo_tab, &tpar, NULL) ==
          BM_OK);
    CHECK(fabsf(wo_tab[0] - wo1[0]) < 1e-5f);
    CHECK(fabsf(wo_tab[1] - wo1[1]) < 1e-5f);
}

// ---------------------------------------------------------------------------
// Non-HW Test 6: Pillar 5 (Rotor & Turbine BEMT) Betz Limit & Hover FM
// ---------------------------------------------------------------------------

static void test_pillar5_bemt_cpu(void)
{
    printf("[test_aero] Pillar 5 (BEMT) Betz limit, hover FM & propeller...\n");
    const uint32_t Nr = 48u;
    // 1. Ideal zero-drag wind turbine (no tip loss -> approaches Betz 16/27, never exceeds!)
    {
        const uint32_t B = 7u;
        float blade[48 * 8];
        build_bemt_ideal_turbine(Nr, 3u, 0.10, 5.0, 7.0, 0.0, blade);
        float op[7 * 4];
        for (uint32_t b = 0u; b < B; b++) {
            float tsr = 4.0f + (float)b;
            op[b * 4u + 0u] = 10.0f;
            op[b * 4u + 1u] = (tsr * 10.0f) / 5.0f;
            op[b * 4u + 2u] = 0.0f;
            op[b * 4u + 3u] = 1.225f;
        }
        float phi1[7 * 48], phi10[7 * 48], a_o[7 * 48], ap_o[7 * 48];
        float dt_o[7 * 48], dq_o[7 * 48], pf1[7 * 8], pf10[7 * 8];
        bm_aero_bemt_params bpar = bm_aero_bemt_params_default(
            B, Nr, 3u, BM_AERO_BEMT_TURBINE, 0.10f, 5.0f);
        bpar.flags = BM_AERO_BEMT_FLAG_NO_TIP_LOSS;
        bpar.threads = 1u;
        bm_aero_info info;
        CHECK(bm_cpu_aero_bemt_f32(blade, NULL, op, phi1, a_o, ap_o, dt_o, dq_o,
                                   pf1, &bpar, &info) == BM_OK);
        bpar.threads = 10u;
        CHECK(bm_cpu_aero_bemt_f32(blade, NULL, op, phi10, NULL, NULL, NULL,
                                   NULL, pf10, &bpar, NULL) == BM_OK);
        CHECK(max_abs_diff_f32(phi1, phi10, B * Nr) < 1e-6f);
        CHECK(max_abs_diff_f32(pf1, pf10, B * 8u) < 1e-6f);
        CHECK(info.counts[1] == B);
        const double betz = 16.0 / 27.0;
        for (uint32_t b = 0u; b < B; b++) {
            CHECK((double)pf1[b * 8u + 5u] <= betz + 1e-3); // never exceeds Betz!
            CHECK(pf1[b * 8u + 7u] < 1e-5f);                // |R(phi)| converged
        }
        // Design TSR = 7 (b = 3) approaches Betz 16/27 = 0.5926
        CHECK(pf1[3u * 8u + 5u] > 0.55f);

        // With Prandtl tip-loss enabled, CP strictly drops below no-tip-loss
        bpar.flags = 0u;
        CHECK(bm_cpu_aero_bemt_f32(blade, NULL, op, phi10, NULL, NULL, NULL,
                                   NULL, pf10, &bpar, NULL) == BM_OK);
        CHECK(pf10[3u * 8u + 5u] < pf1[3u * 8u + 5u]);
    }

    // 2. Ideal zero-drag hovering rotor (FM -> 1.0) & propulsive forward flight
    {
        float blade[48 * 8];
        build_bemt_hover_rotor(Nr, 0.30, 2.0, 0.0, blade);
        float op[2 * 4] = {
            0.0f,  100.0f, 0.0f,  1.225f, // pure hover (V_inf == 0)
            30.0f, 100.0f, 0.12f, 1.225f, // forward flight propeller
        };
        float phi[2 * 48], pf[2 * 8];
        bm_aero_bemt_params bpar = bm_aero_bemt_params_default(
            2u, Nr, 4u, BM_AERO_BEMT_PROPELLER, 0.30f, 2.0f);
        bpar.flags = BM_AERO_BEMT_FLAG_NO_TIP_LOSS;
        CHECK(bm_cpu_aero_bemt_f32(blade, NULL, op, phi, NULL, NULL, NULL, NULL,
                                   pf, &bpar, NULL) == BM_OK);
        // Hover Figure of Merit -> ~1.0 (ideal zero profile drag)
        CHECK(pf[0] > 0.0f && pf[2] > 0.0f);
        CHECK(pf[6] > 0.94f && pf[6] < 1.01f);
        CHECK(pf[7] < 1e-5f);
        // Forward-flight propeller: positive thrust, power, and propulsive efficiency
        CHECK(pf[8] > 0.0f && pf[10] > 0.0f && pf[14] > 0.70f && pf[14] < 1.01f);
        CHECK(pf[15] < 1e-5f);

        // Viterna post-stall polar test
        float ps[4] = {0.24f, 0.04f, 1.1f, 1.8f};
        CHECK(bm_cpu_aero_bemt_f32(blade, ps, op, phi, NULL, NULL, NULL, NULL,
                                   pf, &bpar, NULL) == BM_OK);
        CHECK(pf[7] < 1e-5f && pf[15] < 1e-5f);
    }
}

// ---------------------------------------------------------------------------
// Non-HW Test 7: Pillar 6 (Theodorsen & p-k Flutter) Analytical Proofs
// ---------------------------------------------------------------------------

static void test_pillar6_flutter_cpu(void)
{
    printf("[test_aero] Pillar 6 (Theodorsen & p-k Flutter) physics proofs...\n");
    // 1. Exact Theodorsen C(k) parity against double Bessel Hankel across 6 decades
    const double ks[12] = {0.01, 0.05, 0.1, 0.2,  0.5,  1.0,
                           2.0,  3.0,  5.0, 10.0, 50.0, 500.0};
    for (int i = 0; i < 12; i++) {
        float ff = 0.0f, gf = 0.0f;
        double fd = 0.0, gd = 0.0;
        CHECK(bm_aero_theodorsen_f32((float)ks[i], &ff, &gf) == BM_OK);
        ref_theodorsen_d(ks[i], &fd, &gd);
        CHECK(fabs((double)ff - fd) < 2e-6);
        CHECK(fabs((double)gf - gd) < 2e-6);
    }

    // 2. Exact vacuum structural frequency recovery at rho = 0 (g_m == 0)
    const double rho_ref = 1.225, b_semi = 0.5, w_th = 50.0;
    float M[4], K[4], Q1[4], Q2[4], Qc[4], Qc1[4];
    build_typical_section_2dof(rho_ref, b_semi, w_th, M, K, Q1, Q2, Qc, Qc1);
    {
        float fl_vac[4] = {20.0f, 0.0f, (float)b_semi, 0.0f};
        float om[2], dm[2], ko[2], cko[4], fo[4];
        bm_aero_flutter_params fpar = bm_aero_flutter_params_default(1u, 2u);
        fpar.n_speeds = 1u;
        CHECK(bm_cpu_aero_flutter_pk_f32(M, NULL, K, NULL, Q1, Q2, Qc, Qc1,
                                         fl_vac, om, dm, ko, cko, fo, &fpar,
                                         NULL) == BM_OK);
        // Exact analytical 2x2 eigenvalues of M^-1 K:
        double detM = (double)M[0] * (double)M[3] - (double)M[1] * (double)M[2];
        double a00 = (double)M[3] * (double)K[0] / detM;
        double a11 = (double)M[0] * (double)K[3] / detM;
        double detA = ((double)K[0] * (double)K[3]) / detM;
        double trA = a00 + a11;
        double disc = sqrt(trA * trA - 4.0 * detA);
        double w1 = sqrt(0.5 * (trA - disc));
        double w2 = sqrt(0.5 * (trA + disc));
        CHECK(fabs((double)om[0] - w1) / w1 < 1e-5);
        CHECK(fabs((double)om[1] - w2) / w2 < 1e-5);
        CHECK(fabsf(dm[0]) < 1e-5f && fabsf(dm[1]) < 1e-5f);
    }

    // 3. Hodges & Pierce 2-DOF typical-section flutter boundary speed sweep
    {
        const uint32_t ns = 32u, B = ns;
        float fl[32 * 4];
        for (uint32_t i = 0u; i < ns; i++) {
            float U = 25.0f + 1.5f * (float)i; // 25..71.5 m/s (b*w_th = 25 m/s)
            fl[i * 4u + 0u] = U;
            fl[i * 4u + 1u] = (float)rho_ref;
            fl[i * 4u + 2u] = (float)b_semi;
            fl[i * 4u + 3u] = 0.0f;
        }
        float om1[64], dm1[64], om10[64], dm10[64], ko[64], cko[128], fo1[4], fo10[4];
        bm_aero_flutter_params fpar = bm_aero_flutter_params_default(B, 2u);
        fpar.n_speeds = ns;
        fpar.flags = BM_AERO_FLUTTER_FLAG_SHARED_MATS;
        fpar.threads = 1u;
        bm_aero_info info;
        CHECK(bm_cpu_aero_flutter_pk_f32(M, NULL, K, NULL, Q1, Q2, Qc, Qc1, fl,
                                         om1, dm1, ko, cko, fo1, &fpar,
                                         &info) == BM_OK);
        fpar.threads = 10u;
        CHECK(bm_cpu_aero_flutter_pk_f32(M, NULL, K, NULL, Q1, Q2, Qc, Qc1, fl,
                                         om10, dm10, NULL, NULL, fo10, &fpar,
                                         NULL) == BM_OK);
        CHECK(max_abs_diff_f32(om1, om10, 64u) < 1e-6f);
        CHECK(max_abs_diff_f32(dm1, dm10, 64u) < 1e-6f);
        CHECK(max_abs_diff_f32(fo1, fo10, 4u) < 1e-6f);

        // Exact analytical 2-DOF typical-section k-method flutter boundary
        // (mu=20, x_th=0.25, r_th^2=0.5, a_h=-0.2, w_h/w_th=0.4):
        // U_f/(b*w_th) = 2.44070, omega_f = 38.6425 rad/s, k_f = 0.31667
        double u_nd = (double)fo1[0] / (b_semi * w_th);
        CHECK(fo1[0] > 0.0f);
        CHECK(fabs(u_nd - 2.4407) < 0.01);
        CHECK(fabs((double)fo1[1] - 38.6425) < 0.1);
        CHECK(fabs((double)fo1[2] - 0.31667) < 0.002);
        CHECK(info.counts[1] > 0u); // unstable speed points detected
    }
}

// ---------------------------------------------------------------------------
// Non-HW Test 8: 4-Thread CPU TSan Concurrency Stress Across All 6 Pillars
// ---------------------------------------------------------------------------

static void *cpu_tsan_worker(void *arg)
{
    uint32_t tid = (uint32_t)(uintptr_t)arg;
    for (int it = 0; it < 4; it++) {
        // VLM
        float v1[48], v2[48], cp[48], nrm[48], ar[16], sref, cref;
        build_vlm_wing(2u, 8u, 6.0, 1.0, 0, v1, v2, cp, nrm, ar, &sref, &cref);
        float cond[12] = {0.06f, 0, 0, 0, 0, 40.0f, 0.10f, 0, 0, 0, 0, 40.0f};
        float gam[32], co[16];
        bm_aero_vlm_params vp = bm_aero_vlm_params_default(16u, 2u, sref, 6.0f, cref);
        vp.threads = 2u;
        CHECK(bm_cpu_aero_vlm_f32(v1, v2, cp, nrm, ar, cond, gam, NULL, co,
                                  NULL, &vp, NULL) == BM_OK);
        // Panel2D
        float xy[17 * 2], al[2] = {0.04f + 0.01f * (float)tid, 0.08f};
        build_naca4_airfoil(16u, 0.02, 0.4, 0.12, xy);
        float pg[34], pcp[32], pco[16];
        bm_aero_panel2d_params ppar =
            bm_aero_panel2d_params_default(2u, 16u, BM_AERO_COMP_INCOMP);
        ppar.flags = BM_AERO_PANEL2D_FLAG_SHARED_GEOM;
        ppar.threads = 2u;
        CHECK(bm_cpu_aero_panel2d_f32(xy, al, NULL, pg, NULL, pcp, pco, &ppar,
                                      NULL) == BM_OK);
        // BL
        float sa[64], ue[64], re[2] = {1e5f, 3e6f};
        build_bl_profile(32u, 0.0, sa, ue);
        build_bl_profile(32u, 0.2, sa + 32u, ue + 32u);
        float th[64], hv[64], cf[64], sm[16];
        bm_aero_bl_params bpar = bm_aero_bl_params_default(2u, 32u);
        bpar.threads = 2u;
        CHECK(bm_cpu_aero_bl_f32(sa, ue, re, th, hv, cf, sm, &bpar, NULL) ==
              BM_OK);
        // Lifting-Line
        float ch[32], tw[32], cfg[16] = {10, 50, 0.09f, 6.283f, 0, 0, 0.01f, 0,
                                         10, 50, 0.11f, 6.283f, 0, 4, 0.01f, 0};
        build_ll_wing(16u, 1.2, 1, 0.0, ch, tw);
        build_ll_wing(16u, 1.2, 1, 0.0, ch + 16u, tw + 16u);
        float lg[32], lw[16];
        bm_aero_ll_params lpar = bm_aero_ll_params_default(2u, 16u);
        lpar.threads = 2u;
        CHECK(bm_cpu_aero_lifting_line_f32(ch, tw, cfg, NULL, NULL, NULL, lg,
                                           NULL, NULL, NULL, lw, &lpar,
                                           NULL) == BM_OK);
        // BEMT
        float bl[16 * 8], op[8] = {10, 14, 0, 1.225f, 12, 16, 0, 1.225f};
        build_bemt_ideal_turbine(16u, 3u, 0.2, 2.0, 7.0, 0.01, bl);
        float phi[32], pf[16];
        bm_aero_bemt_params mpar = bm_aero_bemt_params_default(
            2u, 16u, 3u, BM_AERO_BEMT_TURBINE, 0.2f, 2.0f);
        mpar.threads = 2u;
        CHECK(bm_cpu_aero_bemt_f32(bl, NULL, op, phi, NULL, NULL, NULL, NULL,
                                   pf, &mpar, NULL) == BM_OK);
        // Flutter
        float M[4], K[4], Q1[4], Q2[4], Qc[4], Qc1[4];
        build_typical_section_2dof(1.225, 0.5, 50.0, M, K, Q1, Q2, Qc, Qc1);
        float fl[8] = {35.0f, 1.225f, 0.5f, 0, 55.0f, 1.225f, 0.5f, 0};
        float om[4], dm[4];
        bm_aero_flutter_params fpar = bm_aero_flutter_params_default(2u, 2u);
        fpar.n_speeds = 2u;
        fpar.flags = BM_AERO_FLUTTER_FLAG_SHARED_MATS;
        fpar.threads = 2u;
        CHECK(bm_cpu_aero_flutter_pk_f32(M, NULL, K, NULL, Q1, Q2, Qc, Qc1, fl,
                                         om, dm, NULL, NULL, NULL, &fpar,
                                         NULL) == BM_OK);
    }
    return NULL;
}

static void test_cpu_tsan_stress(void)
{
    printf("[test_aero] 4-thread CPU TSan stress across all 6 pillars...\n");
    pthread_t th[4];
    for (uintptr_t t = 0u; t < 4u; t++) {
        CHECK(pthread_create(&th[t], NULL, cpu_tsan_worker, (void *)t) == 0);
    }
    for (int t = 0; t < 4; t++) pthread_join(th[t], NULL);
}

static void build_block_flutter_system(uint32_t n_modes, float *M, float *K,
                                       float *Q1, float *Q2, float *Qc,
                                       float *Qc1)
{
    size_t nn = (size_t)n_modes * (size_t)n_modes;
    memset(M, 0, nn * sizeof(float));
    memset(K, 0, nn * sizeof(float));
    memset(Q1, 0, nn * sizeof(float));
    memset(Q2, 0, nn * sizeof(float));
    memset(Qc, 0, nn * sizeof(float));
    memset(Qc1, 0, nn * sizeof(float));
    for (uint32_t blk = 0u; blk + 1u < n_modes; blk += 2u) {
        float bm[4], bk[4], bq1[4], bq2[4], bqc[4], bqc1[4];
        build_typical_section_2dof(1.225, 0.5, 42.0 + 4.5 * (double)(blk / 2u),
                                   bm, bk, bq1, bq2, bqc, bqc1);
        for (uint32_t r = 0u; r < 2u; r++) {
            for (uint32_t c = 0u; c < 2u; c++) {
                size_t dst = (size_t)(blk + r) * n_modes + (blk + c);
                size_t src = (size_t)r * 2u + c;
                M[dst] = bm[src];
                K[dst] = bk[src];
                Q1[dst] = bq1[src];
                Q2[dst] = bq2[src];
                Qc[dst] = bqc[src];
                Qc1[dst] = bqc1[src];
            }
        }
    }
}

static void test_cpu_audit_hardening(void)
{
    printf("[test_aero] CPU audit hardening (core_rad clamp, BL RMS, NONFINITE > RANGE, Nm=20)...\n");
    // 1. VLM subnormal core_rad = 1e-25f clamp (no 0/0 NaN underflow)
    {
        const uint32_t nx = 2u, ny = 8u, N = nx * ny, C = 2u;
        float v1[48], v2[48], cp[48], nr[48], ar[16], sref, cref;
        build_vlm_wing(nx, ny, 6.0, 1.0, 0, v1, v2, cp, nr, ar, &sref, &cref);
        float cond[12] = {0.06f, 0.0f, 0.0f, 0.0f, 0.0f, 40.0f,
                          0.10f, 0.02f, 0.0f, 0.0f, 0.0f, 45.0f};
        float g_sub[32], c_sub[16], g_ref[32], c_ref[16];
        bm_aero_vlm_params vp = bm_aero_vlm_params_default(N, C, sref, 6.0f, cref);
        vp.core_rad = 1.0e-10f;
        CHECK(bm_cpu_aero_vlm_f32(v1, v2, cp, nr, ar, cond, g_ref, NULL, c_ref,
                                  NULL, &vp, NULL) == BM_OK);
        vp.core_rad = 1.0e-25f;
        CHECK(bm_cpu_aero_vlm_f32(v1, v2, cp, nr, ar, cond, g_sub, NULL, c_sub,
                                  NULL, &vp, NULL) == BM_OK);
        CHECK(max_rel_diff_f32(g_sub, g_ref, C * N, 1.0f) < 1e-5f);
        CHECK(max_rel_diff_f32(c_sub, c_ref, C * 8u, 1.0f) < 1e-5f);
    }

    // 2. BL k == 0 output_rms exact B * S accounting (small S=4 amplifies k==0)
    {
        const uint32_t B = 2u, S = 4u;
        float sa[8], ue[8], re[2] = {2.0e5f, 1.5e6f};
        build_bl_profile(S, 0.0, sa, ue);
        build_bl_profile(S, 0.15, sa + S, ue + S);
        float th[8], hv[8], cf[8], sm[16];
        bm_aero_bl_params bp = bm_aero_bl_params_default(B, S);
        bm_aero_info info;
        CHECK(bm_cpu_aero_bl_f32(sa, ue, re, th, hv, cf, sm, &bp, &info) == BM_OK);
        double ssq = 0.0, pk = 0.0;
        for (uint32_t i = 0u; i < B * S; i++) {
            ssq += (double)th[i] * (double)th[i];
            if ((double)th[i] > pk) pk = (double)th[i];
        }
        double exact_rms = sqrt(ssq / (double)(B * S));
        CHECK(fabs(info.output_rms - exact_rms) <= 1e-6 * fmax(exact_rms, 1e-9));
        CHECK(fabs(info.output_peak - pk) <= 1e-6 * fmax(pk, 1e-9));
    }

    // 3. Lifting-Line NONFINITE > RANGE priority (polar RANGE + wing NaN; cross-batch)
    {
        const uint32_t B = 2u, M = 16u;
        float ch[32], tw[32], cfg[16] = {10, 50, 0.08f, 6.283f, 0, 0, 0.01f, 0,
                                         10, 50, 0.10f, 6.283f, 0, 0, 0.01f, 0};
        build_ll_wing(M, 1.2, 1, 0.0, ch, tw);
        build_ll_wing(M, 1.2, 1, 0.0, ch + M, tw + M);
        float pa[4] = {-0.2f, 0.0f, 0.2f, 0.4f};
        float pcl[4] = {-1.2f, 0.0f, 1.2f, 1.4f};
        float pcd[4] = {0.01f, -0.05f, 0.02f, 0.05f}; // RANGE: negative cd
        float g_out[32], w_out[16];
        bm_aero_ll_params lp = bm_aero_ll_params_default(B, M);
        lp.n_polar = 4u;
        ch[M + 5u] = NAN;
        CHECK(bm_cpu_aero_lifting_line_f32(ch, tw, cfg, pa, pcl, pcd, g_out,
                                           NULL, NULL, NULL, w_out, &lp,
                                           NULL) == BM_ERR_NONFINITE);
        // Non-monotone polar_alpha (RANGE) + Inf in twist -> NONFINITE
        ch[M + 5u] = 1.0f;
        pcd[1] = 0.01f;
        pa[2] = -0.05f;
        tw[3] = INFINITY;
        CHECK(bm_cpu_aero_lifting_line_f32(ch, tw, cfg, pa, pcl, pcd, g_out,
                                           NULL, NULL, NULL, w_out, &lp,
                                           NULL) == BM_ERR_NONFINITE);
        // Analytic polar: batch 0 RANGE (span <= 0) + batch 1 NaN -> NONFINITE
        lp.n_polar = 0u;
        tw[3] = 0.0f;
        cfg[0] = -2.0f;
        ch[2u * M - 1u] = NAN;
        CHECK(bm_cpu_aero_lifting_line_f32(ch, tw, cfg, NULL, NULL, NULL, g_out,
                                           NULL, NULL, NULL, w_out, &lp,
                                           NULL) == BM_ERR_NONFINITE);
    }

    // 4. BEMT NONFINITE > RANGE priority (blade RANGE + op NaN; cross-batch)
    {
        const uint32_t B = 2u, Nr = 16u;
        float bl[16 * 8], op[8] = {10, 14, 0, 1.225f, 12, 16, 0, 1.225f};
        float phi[32], pf[16];
        build_bemt_ideal_turbine(Nr, 3u, 0.2, 2.0, 7.0, 0.01, bl);
        bm_aero_bemt_params bp = bm_aero_bemt_params_default(
            B, Nr, 3u, BM_AERO_BEMT_TURBINE, 0.2f, 2.0f);
        bl[2] = -0.1f; // blade chord <= 0 (RANGE)
        op[4] = NAN;   // op[1].v_inf = NaN (NONFINITE)
        CHECK(bm_cpu_aero_bemt_f32(bl, NULL, op, phi, NULL, NULL, NULL, NULL,
                                   pf, &bp, NULL) == BM_ERR_NONFINITE);
        // Valid blade: batch 0 RANGE + batch 1 Inf -> NONFINITE
        build_bemt_ideal_turbine(Nr, 3u, 0.2, 2.0, 7.0, 0.01, bl);
        op[1] = -5.0f;
        op[4] = 12.0f;
        op[7] = INFINITY;
        CHECK(bm_cpu_aero_bemt_f32(bl, NULL, op, phi, NULL, NULL, NULL, NULL,
                                   pf, &bp, NULL) == BM_ERR_NONFINITE);
    }

    // 5. Panel2D cross-batch NONFINITE > RANGE priority
    {
        const uint32_t B = 2u, N = 16u;
        float xy[2 * 17 * 2];
        build_naca4_airfoil(N, 0.02, 0.4, 0.12, xy);
        build_naca4_airfoil(N, 0.02, 0.4, 0.12, xy + (N + 1u) * 2u);
        float al[2] = {0.05f, NAN};
        float mc[2] = {0.99f, 0.30f}; // batch 0 RANGE (>= 0.95), batch 1 NaN
        float gam[2 * 17], cp[2 * 16], co[2 * 8];
        bm_aero_panel2d_params pp = bm_aero_panel2d_params_default(
            B, N, BM_AERO_COMP_PRANDTL_GLAUERT);
        CHECK(bm_cpu_aero_panel2d_f32(xy, al, mc, gam, NULL, cp, co, &pp,
                                      NULL) == BM_ERR_NONFINITE);
    }

    // 6. Flutter NONFINITE > RANGE priority AND Nm = 20 (> 16) system
    {
        const uint32_t Nm = 20u, B = 4u;
        size_t nn = (size_t)Nm * Nm;
        float *M = (float *)malloc(nn * 4u), *K = (float *)malloc(nn * 4u);
        float *Q1 = (float *)malloc(nn * 4u), *Q2 = (float *)malloc(nn * 4u);
        float *Qc = (float *)malloc(nn * 4u), *Qc1 = (float *)malloc(nn * 4u);
        build_block_flutter_system(Nm, M, K, Q1, Q2, Qc, Qc1);
        float fl[16] = {30.0f, 1.225f, 0.5f, 0.0f, 40.0f, 1.225f, 0.5f, 0.0f,
                        50.0f, 1.225f, 0.5f, 0.0f, 60.0f, 1.225f, 0.5f, 0.0f};
        float om[4 * 20], dm[4 * 20], ko[4 * 20], cko[4 * 40], fo[4];
        bm_aero_flutter_params fp = bm_aero_flutter_params_default(B, Nm);
        fp.n_speeds = B;
        fp.flags = BM_AERO_FLUTTER_FLAG_SHARED_MATS;
        CHECK(bm_cpu_aero_flutter_pk_f32(M, NULL, K, NULL, Q1, Q2, Qc, Qc1, fl,
                                         om, dm, ko, cko, fo, &fp,
                                         NULL) == BM_OK);
        for (uint32_t i = 0u; i < B * Nm; i++) {
            CHECK(isfinite(om[i]) && om[i] > 0.0f && isfinite(dm[i]));
        }
        // Cross-batch RANGE (U <= 0 in case 0) + NaN (rho in case 3) -> NONFINITE
        fl[0] = -10.0f;
        fl[13] = NAN;
        CHECK(bm_cpu_aero_flutter_pk_f32(M, NULL, K, NULL, Q1, Q2, Qc, Qc1, fl,
                                         om, dm, NULL, NULL, NULL, &fp,
                                         NULL) == BM_ERR_NONFINITE);
        free(M); free(K); free(Q1); free(Q2); free(Qc); free(Qc1);
    }
}


// ===========================================================================
// HW Tests (`test_aero hw`): GPU, HETERO, AUTO, Private, Single-CB, TSan
// ===========================================================================

static id<MTLBuffer> make_shared_buf(id<MTLDevice> dev, const void *src,
                                     size_t bytes)
{
    size_t cap = bytes < 16u ? 16u : bytes;
    id<MTLBuffer> b =
        [dev newBufferWithLength:cap options:MTLResourceStorageModeShared];
    if (b != nil && src != NULL && bytes > 0u) memcpy(b.contents, src, bytes);
    return b;
}

static id<MTLBuffer> make_private_buf(id<MTLDevice> dev,
                                      id<MTLCommandQueue> q, const void *src,
                                      size_t bytes)
{
    size_t cap = bytes < 16u ? 16u : bytes;
    id<MTLBuffer> priv =
        [dev newBufferWithLength:cap options:MTLResourceStorageModePrivate];
    if (priv == nil || src == NULL || bytes == 0u) return priv;
    id<MTLBuffer> stg = make_shared_buf(dev, src, bytes);
    id<MTLCommandBuffer> cb = [q commandBuffer];
    id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
    [bl copyFromBuffer:stg sourceOffset:0 toBuffer:priv destinationOffset:0 size:bytes];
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
    [bl copyFromBuffer:priv sourceOffset:0 toBuffer:stg destinationOffset:0 size:bytes];
    [bl endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    memcpy(dst, stg.contents, bytes);
}

static bm_aero_buf wrap_buf(id<MTLBuffer> b, size_t off)
{
    bm_aero_buf ab;
    ab.buf = (__bridge void *)b;
    ab.off = off;
    return ab;
}

static id<MTLBuffer> make_canary_buf(id<MTLDevice> dev, size_t off, size_t payload,
                                     size_t tail)
{
    size_t tot = off + payload + tail;
    id<MTLBuffer> b =
        [dev newBufferWithLength:tot options:MTLResourceStorageModeShared];
    memset(b.contents, 0xA5, tot);
    return b;
}

static int check_canaries(id<MTLBuffer> b, size_t off, size_t payload,
                          size_t tail)
{
    const uint8_t *p = (const uint8_t *)b.contents;
    for (size_t i = 0u; i < off; i++) if (p[i] != 0xA5u) return 0;
    for (size_t i = off + payload; i < off + payload + tail; i++) {
        if (p[i] != 0xA5u) return 0;
    }
    return 1;
}

static void test_hw_parity(id<MTLDevice> dev, bm_gpu_aero *g_gpu,
                           bm_gpu_aero *g_het, bm_gpu_aero *g_auto,
                           bm_gpu_aero *g_cpu)
{
    printf("[aero_hw] 1T/10T/GPU/HETERO/AUTO parity across all 6 pillars...\n");
    bm_gpu_aero *ctxs[4] = {g_cpu, g_gpu, g_het, g_auto};
    bm_aero_buf nb = {NULL, 0u};

    // 1. VLM (N=64, C=16, including aic_out)
    {
        const uint32_t nx = 4u, ny = 16u, N = nx * ny, C = 16u;
        float *v1 = (float *)malloc(N * 12u), *v2 = (float *)malloc(N * 12u);
        float *cp = (float *)malloc(N * 12u), *nr = (float *)malloc(N * 12u);
        float *ar = (float *)malloc(N * 4u), sref, cref;
        build_vlm_wing(nx, ny, 10.0, 1.5, 1, v1, v2, cp, nr, ar, &sref, &cref);
        float cond[16 * 6];
        for (uint32_t c = 0u; c < C; c++) {
            cond[c * 6u + 0u] = -0.04f + 0.01f * (float)c;
            cond[c * 6u + 1u] = 0.005f * (float)(c % 3u);
            cond[c * 6u + 2u] = 0.001f * (float)(c % 2u);
            cond[c * 6u + 3u] = 0.002f * (float)(c % 3u);
            cond[c * 6u + 4u] = -0.001f * (float)(c % 2u);
            cond[c * 6u + 5u] = 45.0f + (float)c;
        }
        float *g_ref = (float *)malloc(C * N * 4u), *d_ref = (float *)malloc(C * N * 4u);
        float *c_ref = (float *)malloc(C * 32u), *a_ref = (float *)malloc(N * N * 4u);
        bm_aero_vlm_params vp = bm_aero_vlm_params_default(N, C, sref, 10.0f, cref);
        CHECK(bm_cpu_aero_vlm_f32(v1, v2, cp, nr, ar, cond, g_ref, d_ref, c_ref,
                                  a_ref, &vp, NULL) == BM_OK);
        id<MTLBuffer> bv1 = make_shared_buf(dev, v1, N * 12u);
        id<MTLBuffer> bv2 = make_shared_buf(dev, v2, N * 12u);
        id<MTLBuffer> bcp = make_shared_buf(dev, cp, N * 12u);
        id<MTLBuffer> bnr = make_shared_buf(dev, nr, N * 12u);
        id<MTLBuffer> bar = make_shared_buf(dev, ar, N * 4u);
        id<MTLBuffer> bcd = make_shared_buf(dev, cond, C * 24u);
        id<MTLBuffer> bg = make_shared_buf(dev, NULL, C * N * 4u);
        id<MTLBuffer> bd = make_shared_buf(dev, NULL, C * N * 4u);
        id<MTLBuffer> bco = make_shared_buf(dev, NULL, C * 32u);
        id<MTLBuffer> ba = make_shared_buf(dev, NULL, N * N * 4u);
        for (int m = 0; m < 4; m++) {
            memset(bg.contents, 0, C * N * 4u);
            memset(bco.contents, 0, C * 32u);
            bm_aero_info info;
            CHECK(bm_gpu_aero_vlm_f32(ctxs[m], wrap_buf(bv1, 0), wrap_buf(bv2, 0),
                                      wrap_buf(bcp, 0), wrap_buf(bnr, 0),
                                      wrap_buf(bar, 0), wrap_buf(bcd, 0),
                                      wrap_buf(bg, 0), wrap_buf(bd, 0),
                                      wrap_buf(bco, 0), wrap_buf(ba, 0), &vp,
                                      &info) == BM_OK);
            CHECK(max_rel_diff_f32((const float *)bg.contents, g_ref, C * N, 1.0f) < 1e-4f);
            CHECK(max_rel_diff_f32((const float *)bco.contents, c_ref, C * 8u, 1.0f) < 1e-4f);
            CHECK(max_rel_diff_f32((const float *)ba.contents, a_ref, N * N, 1.0f) < 1e-4f);
            CHECK(info.gpu_items + info.cpu_items == C);
        }
        free(v1); free(v2); free(cp); free(nr); free(ar);
        free(g_ref); free(d_ref); free(c_ref); free(a_ref);
    }

    // 2. Panel2D (N=64, B=24, unshared & SHARED_GEOM + Karman-Tsien)
    for (int sh = 0; sh < 2; sh++) {
        const uint32_t B = 24u, N = 64u;
        const uint32_t ng = sh ? 1u : B;
        float *xy = (float *)malloc((size_t)ng * (N + 1u) * 8u);
        for (uint32_t g = 0u; g < ng; g++) {
            build_naca4_airfoil(N, 0.01 * (double)(g % 3u), 0.4,
                                0.10 + 0.01 * (double)(g % 3u),
                                xy + (size_t)g * (N + 1u) * 2u);
        }
        float al[24], mc[24];
        for (uint32_t b = 0u; b < B; b++) {
            al[b] = -0.05f + 0.008f * (float)b;
            mc[b] = 0.2f + 0.015f * (float)b;
        }
        float *g_ref = (float *)malloc((size_t)B * (N + 1u) * 4u);
        float *v_ref = (float *)malloc((size_t)B * N * 4u);
        float *c_ref = (float *)malloc((size_t)B * N * 4u);
        float co_ref[24 * 8];
        bm_aero_panel2d_params pp = bm_aero_panel2d_params_default(
            B, N, sh ? BM_AERO_COMP_KARMAN_TSIEN : BM_AERO_COMP_PRANDTL_GLAUERT);
        pp.flags = sh ? BM_AERO_PANEL2D_FLAG_SHARED_GEOM : 0u;
        CHECK(bm_cpu_aero_panel2d_f32(xy, al, mc, g_ref, v_ref, c_ref, co_ref,
                                      &pp, NULL) == BM_OK);
        id<MTLBuffer> bxy = make_shared_buf(dev, xy, (size_t)ng * (N + 1u) * 8u);
        id<MTLBuffer> bal = make_shared_buf(dev, al, B * 4u);
        id<MTLBuffer> bmc = make_shared_buf(dev, mc, B * 4u);
        id<MTLBuffer> bg = make_shared_buf(dev, NULL, (size_t)B * (N + 1u) * 4u);
        id<MTLBuffer> bv = make_shared_buf(dev, NULL, (size_t)B * N * 4u);
        id<MTLBuffer> bcp = make_shared_buf(dev, NULL, (size_t)B * N * 4u);
        id<MTLBuffer> bco = make_shared_buf(dev, NULL, B * 32u);
        for (int m = 0; m < 4; m++) {
            bm_aero_info info;
            CHECK(bm_gpu_aero_panel2d_f32(ctxs[m], wrap_buf(bxy, 0), wrap_buf(bal, 0),
                                          wrap_buf(bmc, 0), wrap_buf(bg, 0),
                                          wrap_buf(bv, 0), wrap_buf(bcp, 0),
                                          wrap_buf(bco, 0), &pp, &info) == BM_OK);
            CHECK(max_rel_diff_f32((const float *)bg.contents, g_ref, B * (N + 1u), 1.0f) < 1e-4f);
            CHECK(max_rel_diff_f32((const float *)bcp.contents, c_ref, B * N, 1.0f) < 2e-4f);
            CHECK(max_rel_diff_f32((const float *)bco.contents, co_ref, B * 8u, 1.0f) < 2e-4f);
            CHECK(info.gpu_items + info.cpu_items == B);
        }
        free(xy); free(g_ref); free(v_ref); free(c_ref);
    }

    // 3. BL (B=64, S=128)
    {
        const uint32_t B = 64u, S = 128u;
        float *sa = (float *)malloc((size_t)B * S * 4u);
        float *ue = (float *)malloc((size_t)B * S * 4u);
        float re[64];
        for (uint32_t b = 0u; b < B; b++) {
            build_bl_profile(S, 0.01 * (double)(b % 40u), sa + b * S, ue + b * S);
            re[b] = 1.0e5f * powf(1.08f, (float)b);
        }
        float *th_r = (float *)malloc(B * S * 4u), *h_r = (float *)malloc(B * S * 4u);
        float *cf_r = (float *)malloc(B * S * 4u), sm_r[64 * 8];
        bm_aero_bl_params bp = bm_aero_bl_params_default(B, S);
        CHECK(bm_cpu_aero_bl_f32(sa, ue, re, th_r, h_r, cf_r, sm_r, &bp, NULL) == BM_OK);
        id<MTLBuffer> bsa = make_shared_buf(dev, sa, B * S * 4u);
        id<MTLBuffer> bue = make_shared_buf(dev, ue, B * S * 4u);
        id<MTLBuffer> bre = make_shared_buf(dev, re, B * 4u);
        id<MTLBuffer> bth = make_shared_buf(dev, NULL, B * S * 4u);
        id<MTLBuffer> bh = make_shared_buf(dev, NULL, B * S * 4u);
        id<MTLBuffer> bcf = make_shared_buf(dev, NULL, B * S * 4u);
        id<MTLBuffer> bsm = make_shared_buf(dev, NULL, B * 32u);
        for (int m = 0; m < 4; m++) {
            bm_aero_info info;
            CHECK(bm_gpu_aero_bl_f32(ctxs[m], wrap_buf(bsa, 0), wrap_buf(bue, 0),
                                     wrap_buf(bre, 0), wrap_buf(bth, 0),
                                     wrap_buf(bh, 0), wrap_buf(bcf, 0),
                                     wrap_buf(bsm, 0), &bp, &info) == BM_OK);
            CHECK(max_rel_diff_f32((const float *)bth.contents, th_r, B * S, 1e-4f) < 5e-4f);
            CHECK(max_rel_diff_f32((const float *)bsm.contents, sm_r, B * 8u, 1e-3f) < 5e-4f);
            CHECK(info.gpu_items + info.cpu_items == B);
        }
        free(sa); free(ue); free(th_r); free(h_r); free(cf_r);
    }

    // 4. Lifting-Line: BOTH M=32 (SRAM tier) AND M=96 (L2 tier)
    const uint32_t ll_ms[2] = {32u, 96u};
    for (int t = 0; t < 2; t++) {
        const uint32_t B = 32u, M = ll_ms[t];
        float *ch = (float *)malloc(B * M * 4u), *tw = (float *)malloc(B * M * 4u);
        float cfg[32 * 8];
        for (uint32_t b = 0u; b < B; b++) {
            build_ll_wing(M, 1.0 + 0.05 * (double)(b % 5u), (b % 2u) == 0u,
                          -0.02 * (double)(b % 3u), ch + b * M, tw + b * M);
            cfg[b * 8u + 0u] = 8.0f + 0.2f * (float)b;
            cfg[b * 8u + 1u] = 50.0f;
            cfg[b * 8u + 2u] = 0.05f + 0.005f * (float)b;
            cfg[b * 8u + 3u] = (float)(2.0 * T_PI);
            cfg[b * 8u + 4u] = -0.02f;
            cfg[b * 8u + 5u] = (b % 3u == 0u) ? 10.0f : 0.0f;
            cfg[b * 8u + 6u] = 0.008f;
            cfg[b * 8u + 7u] = 0.004f;
        }
        float *g_r = (float *)malloc(B * M * 4u), wo_r[32 * 8];
        bm_aero_ll_params lp = bm_aero_ll_params_default(B, M);
        CHECK(bm_cpu_aero_lifting_line_f32(ch, tw, cfg, NULL, NULL, NULL, g_r,
                                           NULL, NULL, NULL, wo_r, &lp,
                                           NULL) == BM_OK);
        id<MTLBuffer> bch = make_shared_buf(dev, ch, B * M * 4u);
        id<MTLBuffer> btw = make_shared_buf(dev, tw, B * M * 4u);
        id<MTLBuffer> bcf = make_shared_buf(dev, cfg, B * 32u);
        id<MTLBuffer> bg = make_shared_buf(dev, NULL, B * M * 4u);
        id<MTLBuffer> bwo = make_shared_buf(dev, NULL, B * 32u);
        for (int m = 0; m < 4; m++) {
            bm_aero_info info;
            CHECK(bm_gpu_aero_lifting_line_f32(ctxs[m], wrap_buf(bch, 0),
                                               wrap_buf(btw, 0), wrap_buf(bcf, 0),
                                               nb, nb, nb, wrap_buf(bg, 0), nb,
                                               nb, nb, wrap_buf(bwo, 0), &lp,
                                               &info) == BM_OK);
            CHECK(max_rel_diff_f32((const float *)bg.contents, g_r, B * M, 1.0f) < 2e-4f);
            CHECK(max_rel_diff_f32((const float *)bwo.contents, wo_r, B * 8u, 1.0f) < 2e-4f);
            CHECK(info.gpu_items + info.cpu_items == B);
        }
        free(ch); free(tw); free(g_r);
    }

    // 5. BEMT (Turbine & Propeller/Hover with stall polar)
    for (int reg = 0; reg < 2; reg++) {
        const uint32_t B = 64u, Nr = 48u;
        float blade[48 * 8], op[64 * 4], ps[4] = {0.25f, 0.05f, 1.1f, 1.8f};
        if (reg == 0) build_bemt_ideal_turbine(Nr, 3u, 0.2, 5.0, 7.0, 0.01, blade);
        else build_bemt_hover_rotor(Nr, 0.15, 2.0, 0.012, blade);
        for (uint32_t b = 0u; b < B; b++) {
            op[b * 4u + 0u] = reg == 0 ? (6.0f + 0.2f * (float)b) : (0.5f * (float)(b % 20u));
            op[b * 4u + 1u] = reg == 0 ? (10.0f + 0.2f * (float)b) : (80.0f + (float)b);
            op[b * 4u + 2u] = -0.02f + 0.002f * (float)(b % 20u);
            op[b * 4u + 3u] = 1.225f;
        }
        float *phi_r = (float *)malloc(B * Nr * 4u), pf_r[64 * 8];
        bm_aero_bemt_params bp = bm_aero_bemt_params_default(
            B, Nr, reg == 0 ? 3u : 4u,
            reg == 0 ? BM_AERO_BEMT_TURBINE : BM_AERO_BEMT_PROPELLER,
            reg == 0 ? 0.2f : 0.15f, reg == 0 ? 5.0f : 2.0f);
        CHECK(bm_cpu_aero_bemt_f32(blade, ps, op, phi_r, NULL, NULL, NULL, NULL,
                                   pf_r, &bp, NULL) == BM_OK);
        id<MTLBuffer> bbl = make_shared_buf(dev, blade, Nr * 32u);
        id<MTLBuffer> bps = make_shared_buf(dev, ps, 16u);
        id<MTLBuffer> bop = make_shared_buf(dev, op, B * 16u);
        id<MTLBuffer> bph = make_shared_buf(dev, NULL, B * Nr * 4u);
        id<MTLBuffer> bpf = make_shared_buf(dev, NULL, B * 32u);
        for (int m = 0; m < 4; m++) {
            bm_aero_info info;
            CHECK(bm_gpu_aero_bemt_f32(ctxs[m], wrap_buf(bbl, 0), wrap_buf(bps, 0),
                                       wrap_buf(bop, 0), wrap_buf(bph, 0), nb,
                                       nb, nb, nb, wrap_buf(bpf, 0), &bp,
                                       &info) == BM_OK);
            CHECK(max_abs_diff_f32((const float *)bph.contents, phi_r, B * Nr) < 5e-5f);
            CHECK(max_rel_diff_f32((const float *)bpf.contents, pf_r, B * 8u, 1.0f) < 2e-4f);
            CHECK(info.gpu_items + info.cpu_items == B);
        }
        free(phi_r);
    }

    // 6. Flutter p-k (B=64, Nm=4, n_speeds=16, SHARED_MATS + per-case)
    {
        const uint32_t B = 64u, Nm = 4u, ns = 16u;
        float M[16], K[16], Q1[16], Q2[16], Qc[16], Qc1[16];
        memset(M, 0, sizeof M); memset(K, 0, sizeof K);
        memset(Q1, 0, sizeof Q1); memset(Q2, 0, sizeof Q2);
        memset(Qc, 0, sizeof Qc); memset(Qc1, 0, sizeof Qc1);
        float M2[4], K2[4], q12[4], q22[4], qc2[4], qc12[4];
        build_typical_section_2dof(1.225, 0.5, 50.0, M2, K2, q12, q22, qc2, qc12);
        for (uint32_t blk = 0u; blk < 2u; blk++) {
            float sc = blk == 0u ? 1.0f : 2.2f;
            for (uint32_t r = 0u; r < 2u; r++) {
                for (uint32_t c = 0u; c < 2u; c++) {
                    uint32_t idx = (blk * 2u + r) * Nm + (blk * 2u + c);
                    M[idx] = M2[r * 2u + c];
                    K[idx] = K2[r * 2u + c] * sc * sc;
                    Q1[idx] = q12[r * 2u + c];
                    Q2[idx] = q22[r * 2u + c];
                    Qc[idx] = qc2[r * 2u + c];
                    Qc1[idx] = qc12[r * 2u + c];
                }
            }
        }
        float fl[64 * 4];
        for (uint32_t b = 0u; b < B; b++) {
            uint32_t sp = b % ns;
            fl[b * 4u + 0u] = 25.0f + 3.0f * (float)sp;
            fl[b * 4u + 1u] = 1.225f * (1.0f - 0.08f * (float)(b / ns));
            fl[b * 4u + 2u] = 0.5f;
            fl[b * 4u + 3u] = 0.0f;
        }
        float om_r[64 * 4], dm_r[64 * 4], fo_r[4 * 4];
        bm_aero_flutter_params fp = bm_aero_flutter_params_default(B, Nm);
        fp.n_speeds = ns;
        fp.flags = BM_AERO_FLUTTER_FLAG_SHARED_MATS;
        CHECK(bm_cpu_aero_flutter_pk_f32(M, NULL, K, NULL, Q1, Q2, Qc, Qc1, fl,
                                         om_r, dm_r, NULL, NULL, fo_r, &fp,
                                         NULL) == BM_OK);
        id<MTLBuffer> bM = make_shared_buf(dev, M, sizeof M);
        id<MTLBuffer> bK = make_shared_buf(dev, K, sizeof K);
        id<MTLBuffer> bQ1 = make_shared_buf(dev, Q1, sizeof Q1);
        id<MTLBuffer> bQ2 = make_shared_buf(dev, Q2, sizeof Q2);
        id<MTLBuffer> bQc = make_shared_buf(dev, Qc, sizeof Qc);
        id<MTLBuffer> bQc1 = make_shared_buf(dev, Qc1, sizeof Qc1);
        id<MTLBuffer> bfl = make_shared_buf(dev, fl, sizeof fl);
        id<MTLBuffer> bom = make_shared_buf(dev, NULL, sizeof om_r);
        id<MTLBuffer> bdm = make_shared_buf(dev, NULL, sizeof dm_r);
        id<MTLBuffer> bfo = make_shared_buf(dev, NULL, sizeof fo_r);
        for (int m = 0; m < 4; m++) {
            bm_aero_info info;
            CHECK(bm_gpu_aero_flutter_pk_f32(
                      ctxs[m], wrap_buf(bM, 0), nb, wrap_buf(bK, 0), nb,
                      wrap_buf(bQ1, 0), wrap_buf(bQ2, 0), wrap_buf(bQc, 0),
                      wrap_buf(bQc1, 0), wrap_buf(bfl, 0), wrap_buf(bom, 0),
                      wrap_buf(bdm, 0), nb, nb, wrap_buf(bfo, 0), &fp,
                      &info) == BM_OK);
            CHECK(max_rel_diff_f32((const float *)bom.contents, om_r, B * Nm, 1.0f) < 3e-4f);
            CHECK(max_abs_diff_f32((const float *)bdm.contents, dm_r, B * Nm) < 5e-4f);
            CHECK(max_rel_diff_f32((const float *)bfo.contents, fo_r, 16u, 1.0f) < 5e-4f);
            CHECK(info.gpu_items + info.cpu_items == B);
        }
    }
}

static void test_hw_private_matrix(id<MTLDevice> dev, id<MTLCommandQueue> q,
                                   bm_gpu_aero *g_gpu, bm_gpu_aero *g_het,
                                   bm_gpu_aero *g_auto, bm_gpu_aero *g_cpu)
{
    printf("[aero_hw] strict 4-mode MTLStorageModePrivate matrix + NONFINITE>RANGE...\n");
    bm_aero_buf nb = {NULL, 0u};

    // Pillar 1 (VLM) Private matrix + NONFINITE > RANGE on private
    {
        uint32_t N = 8u, C = 2u;
        float v1[24], v2[24], cp[24], nr[24], ar[8], sref, cref;
        build_vlm_wing(2u, 4u, 4.0, 1.0, 0, v1, v2, cp, nr, ar, &sref, &cref);
        float cond[12] = {0.08f, 0, 0, 0, 0, 40.0f, 0.04f, 0, 0, 0, 0, 40.0f};
        bm_aero_vlm_params vp = bm_aero_vlm_params_default(N, C, sref, 4.0f, cref);
        id<MTLBuffer> bv1 = make_private_buf(dev, q, v1, sizeof v1);
        id<MTLBuffer> bv2 = make_private_buf(dev, q, v2, sizeof v2);
        id<MTLBuffer> bcp = make_private_buf(dev, q, cp, sizeof cp);
        id<MTLBuffer> bnr = make_private_buf(dev, q, nr, sizeof nr);
        id<MTLBuffer> bar = make_private_buf(dev, q, ar, sizeof ar);
        id<MTLBuffer> bcd = make_private_buf(dev, q, cond, sizeof cond);
        id<MTLBuffer> bg = make_private_buf(dev, q, NULL, C * N * 4u);
        id<MTLBuffer> bco = make_private_buf(dev, q, NULL, C * 32u);
        CHECK(bm_gpu_aero_vlm_f32(g_cpu, wrap_buf(bv1, 0), wrap_buf(bv2, 0), wrap_buf(bcp, 0),
                                  wrap_buf(bnr, 0), wrap_buf(bar, 0), wrap_buf(bcd, 0),
                                  wrap_buf(bg, 0), nb, wrap_buf(bco, 0), nb, &vp, NULL) == BM_ERR_ARG);
        CHECK(bm_gpu_aero_vlm_f32(g_het, wrap_buf(bv1, 0), wrap_buf(bv2, 0), wrap_buf(bcp, 0),
                                  wrap_buf(bnr, 0), wrap_buf(bar, 0), wrap_buf(bcd, 0),
                                  wrap_buf(bg, 0), nb, wrap_buf(bco, 0), nb, &vp, NULL) == BM_ERR_ARG);
        CHECK(bm_gpu_aero_vlm_f32(g_gpu, wrap_buf(bv1, 0), wrap_buf(bv2, 0), wrap_buf(bcp, 0),
                                  wrap_buf(bnr, 0), wrap_buf(bar, 0), wrap_buf(bcd, 0),
                                  wrap_buf(bg, 0), nb, wrap_buf(bco, 0), nb, &vp, NULL) == BM_OK);
        CHECK(bm_gpu_aero_vlm_f32(g_auto, wrap_buf(bv1, 0), wrap_buf(bv2, 0), wrap_buf(bcp, 0),
                                  wrap_buf(bnr, 0), wrap_buf(bar, 0), wrap_buf(bcd, 0),
                                  wrap_buf(bg, 0), nb, wrap_buf(bco, 0), nb, &vp, NULL) == BM_OK);
        // Private NONFINITE > RANGE priority
        cond[11] = -5.0f;
        id<MTLBuffer> bcd_r = make_private_buf(dev, q, cond, sizeof cond);
        CHECK(bm_gpu_aero_vlm_f32(g_gpu, wrap_buf(bv1, 0), wrap_buf(bv2, 0), wrap_buf(bcp, 0),
                                  wrap_buf(bnr, 0), wrap_buf(bar, 0), wrap_buf(bcd_r, 0),
                                  wrap_buf(bg, 0), nb, wrap_buf(bco, 0), nb, &vp, NULL) == BM_ERR_RANGE);
        cond[0] = NAN;
        id<MTLBuffer> bcd_n = make_private_buf(dev, q, cond, sizeof cond);
        CHECK(bm_gpu_aero_vlm_f32(g_gpu, wrap_buf(bv1, 0), wrap_buf(bv2, 0), wrap_buf(bcp, 0),
                                  wrap_buf(bnr, 0), wrap_buf(bar, 0), wrap_buf(bcd_n, 0),
                                  wrap_buf(bg, 0), nb, wrap_buf(bco, 0), nb, &vp, NULL) == BM_ERR_NONFINITE);
    }

    // Pillar 2 (Panel2D) Private matrix
    {
        uint32_t B = 2u, N = 16u;
        float xy[17 * 2], al[2] = {0.05f, 0.08f};
        build_naca4_airfoil(N, 0.0, 0.0, 0.12, xy);
        bm_aero_panel2d_params pp =
            bm_aero_panel2d_params_default(B, N, BM_AERO_COMP_INCOMP);
        pp.flags = BM_AERO_PANEL2D_FLAG_SHARED_GEOM;
        id<MTLBuffer> bxy = make_private_buf(dev, q, xy, sizeof xy);
        id<MTLBuffer> bal = make_private_buf(dev, q, al, sizeof al);
        id<MTLBuffer> bg = make_private_buf(dev, q, NULL, B * (N + 1u) * 4u);
        id<MTLBuffer> bcp = make_private_buf(dev, q, NULL, B * N * 4u);
        id<MTLBuffer> bco = make_private_buf(dev, q, NULL, B * 32u);
        CHECK(bm_gpu_aero_panel2d_f32(g_cpu, wrap_buf(bxy, 0), wrap_buf(bal, 0), nb,
                                      wrap_buf(bg, 0), nb, wrap_buf(bcp, 0),
                                      wrap_buf(bco, 0), &pp, NULL) == BM_ERR_ARG);
        CHECK(bm_gpu_aero_panel2d_f32(g_het, wrap_buf(bxy, 0), wrap_buf(bal, 0), nb,
                                      wrap_buf(bg, 0), nb, wrap_buf(bcp, 0),
                                      wrap_buf(bco, 0), &pp, NULL) == BM_ERR_ARG);
        CHECK(bm_gpu_aero_panel2d_f32(g_gpu, wrap_buf(bxy, 0), wrap_buf(bal, 0), nb,
                                      wrap_buf(bg, 0), nb, wrap_buf(bcp, 0),
                                      wrap_buf(bco, 0), &pp, NULL) == BM_OK);
        CHECK(bm_gpu_aero_panel2d_f32(g_auto, wrap_buf(bxy, 0), wrap_buf(bal, 0), nb,
                                      wrap_buf(bg, 0), nb, wrap_buf(bcp, 0),
                                      wrap_buf(bco, 0), &pp, NULL) == BM_OK);
    }

    // Pillar 3 (BL) Private matrix + NONFINITE > RANGE
    {
        uint32_t B = 2u, S = 16u;
        float sa[32], ue[32], re[2] = {1e5f, 2e6f};
        build_bl_profile(S, 0.0, sa, ue);
        build_bl_profile(S, 0.1, sa + S, ue + S);
        bm_aero_bl_params bp = bm_aero_bl_params_default(B, S);
        id<MTLBuffer> bsa = make_private_buf(dev, q, sa, sizeof sa);
        id<MTLBuffer> bue = make_private_buf(dev, q, ue, sizeof ue);
        id<MTLBuffer> bre = make_private_buf(dev, q, re, sizeof re);
        id<MTLBuffer> bth = make_private_buf(dev, q, NULL, sizeof sa);
        id<MTLBuffer> bh = make_private_buf(dev, q, NULL, sizeof sa);
        id<MTLBuffer> bcf = make_private_buf(dev, q, NULL, sizeof sa);
        id<MTLBuffer> bsm = make_private_buf(dev, q, NULL, B * 32u);
        CHECK(bm_gpu_aero_bl_f32(g_cpu, wrap_buf(bsa, 0), wrap_buf(bue, 0), wrap_buf(bre, 0),
                                 wrap_buf(bth, 0), wrap_buf(bh, 0), wrap_buf(bcf, 0),
                                 wrap_buf(bsm, 0), &bp, NULL) == BM_ERR_ARG);
        CHECK(bm_gpu_aero_bl_f32(g_het, wrap_buf(bsa, 0), wrap_buf(bue, 0), wrap_buf(bre, 0),
                                 wrap_buf(bth, 0), wrap_buf(bh, 0), wrap_buf(bcf, 0),
                                 wrap_buf(bsm, 0), &bp, NULL) == BM_ERR_ARG);
        CHECK(bm_gpu_aero_bl_f32(g_gpu, wrap_buf(bsa, 0), wrap_buf(bue, 0), wrap_buf(bre, 0),
                                 wrap_buf(bth, 0), wrap_buf(bh, 0), wrap_buf(bcf, 0),
                                 wrap_buf(bsm, 0), &bp, NULL) == BM_OK);
        CHECK(bm_gpu_aero_bl_f32(g_auto, wrap_buf(bsa, 0), wrap_buf(bue, 0), wrap_buf(bre, 0),
                                 wrap_buf(bth, 0), wrap_buf(bh, 0), wrap_buf(bcf, 0),
                                 wrap_buf(bsm, 0), &bp, NULL) == BM_OK);
    }

    // Pillar 4 (LL) Private matrix
    {
        uint32_t B = 2u, M = 16u;
        float ch[32], tw[32], cfg[16] = {10, 50, 0.08f, 6.283f, 0, 0, 0.01f, 0,
                                         10, 50, 0.10f, 6.283f, 0, 0, 0.01f, 0};
        build_ll_wing(M, 1.0, 1, 0.0, ch, tw);
        build_ll_wing(M, 1.0, 1, 0.0, ch + M, tw + M);
        bm_aero_ll_params lp = bm_aero_ll_params_default(B, M);
        id<MTLBuffer> bch = make_private_buf(dev, q, ch, sizeof ch);
        id<MTLBuffer> btw = make_private_buf(dev, q, tw, sizeof tw);
        id<MTLBuffer> bcf = make_private_buf(dev, q, cfg, sizeof cfg);
        id<MTLBuffer> bg = make_private_buf(dev, q, NULL, sizeof ch);
        id<MTLBuffer> bwo = make_private_buf(dev, q, NULL, B * 32u);
        CHECK(bm_gpu_aero_lifting_line_f32(g_cpu, wrap_buf(bch, 0), wrap_buf(btw, 0),
                                           wrap_buf(bcf, 0), nb, nb, nb, wrap_buf(bg, 0),
                                           nb, nb, nb, wrap_buf(bwo, 0), &lp, NULL) == BM_ERR_ARG);
        CHECK(bm_gpu_aero_lifting_line_f32(g_het, wrap_buf(bch, 0), wrap_buf(btw, 0),
                                           wrap_buf(bcf, 0), nb, nb, nb, wrap_buf(bg, 0),
                                           nb, nb, nb, wrap_buf(bwo, 0), &lp, NULL) == BM_ERR_ARG);
        CHECK(bm_gpu_aero_lifting_line_f32(g_gpu, wrap_buf(bch, 0), wrap_buf(btw, 0),
                                           wrap_buf(bcf, 0), nb, nb, nb, wrap_buf(bg, 0),
                                           nb, nb, nb, wrap_buf(bwo, 0), &lp, NULL) == BM_OK);
        CHECK(bm_gpu_aero_lifting_line_f32(g_auto, wrap_buf(bch, 0), wrap_buf(btw, 0),
                                           wrap_buf(bcf, 0), nb, nb, nb, wrap_buf(bg, 0),
                                           nb, nb, nb, wrap_buf(bwo, 0), &lp, NULL) == BM_OK);
    }

    // Pillar 5 (BEMT) Private matrix
    {
        uint32_t B = 2u, Nr = 16u;
        float bl[16 * 8], op[8] = {10, 14, 0, 1.225f, 12, 16, 0, 1.225f};
        build_bemt_ideal_turbine(Nr, 3u, 0.2, 2.0, 7.0, 0.01, bl);
        bm_aero_bemt_params bp = bm_aero_bemt_params_default(
            B, Nr, 3u, BM_AERO_BEMT_TURBINE, 0.2f, 2.0f);
        id<MTLBuffer> bbl = make_private_buf(dev, q, bl, sizeof bl);
        id<MTLBuffer> bop = make_private_buf(dev, q, op, sizeof op);
        id<MTLBuffer> bph = make_private_buf(dev, q, NULL, B * Nr * 4u);
        id<MTLBuffer> bpf = make_private_buf(dev, q, NULL, B * 32u);
        CHECK(bm_gpu_aero_bemt_f32(g_cpu, wrap_buf(bbl, 0), nb, wrap_buf(bop, 0),
                                   wrap_buf(bph, 0), nb, nb, nb, nb, wrap_buf(bpf, 0),
                                   &bp, NULL) == BM_ERR_ARG);
        CHECK(bm_gpu_aero_bemt_f32(g_het, wrap_buf(bbl, 0), nb, wrap_buf(bop, 0),
                                   wrap_buf(bph, 0), nb, nb, nb, nb, wrap_buf(bpf, 0),
                                   &bp, NULL) == BM_ERR_ARG);
        CHECK(bm_gpu_aero_bemt_f32(g_gpu, wrap_buf(bbl, 0), nb, wrap_buf(bop, 0),
                                   wrap_buf(bph, 0), nb, nb, nb, nb, wrap_buf(bpf, 0),
                                   &bp, NULL) == BM_OK);
        CHECK(bm_gpu_aero_bemt_f32(g_auto, wrap_buf(bbl, 0), nb, wrap_buf(bop, 0),
                                   wrap_buf(bph, 0), nb, nb, nb, nb, wrap_buf(bpf, 0),
                                   &bp, NULL) == BM_OK);
    }

    // Pillar 6 (Flutter) Private matrix + readback check
    {
        uint32_t B = 2u, Nm = 2u;
        float M[4], K[4], Q1[4], Q2[4], Qc[4], Qc1[4];
        build_typical_section_2dof(1.225, 0.5, 50.0, M, K, Q1, Q2, Qc, Qc1);
        float fl[8] = {30, 1.225f, 0.5f, 0, 60, 1.225f, 0.5f, 0};
        bm_aero_flutter_params fp = bm_aero_flutter_params_default(B, Nm);
        fp.n_speeds = 2u;
        fp.flags = BM_AERO_FLUTTER_FLAG_SHARED_MATS;
        id<MTLBuffer> bM = make_private_buf(dev, q, M, sizeof M);
        id<MTLBuffer> bK = make_private_buf(dev, q, K, sizeof K);
        id<MTLBuffer> bQ1 = make_private_buf(dev, q, Q1, sizeof Q1);
        id<MTLBuffer> bQ2 = make_private_buf(dev, q, Q2, sizeof Q2);
        id<MTLBuffer> bQc = make_private_buf(dev, q, Qc, sizeof Qc);
        id<MTLBuffer> bQc1 = make_private_buf(dev, q, Qc1, sizeof Qc1);
        id<MTLBuffer> bfl = make_private_buf(dev, q, fl, sizeof fl);
        id<MTLBuffer> bom = make_private_buf(dev, q, NULL, B * Nm * 4u);
        id<MTLBuffer> bdm = make_private_buf(dev, q, NULL, B * Nm * 4u);
        id<MTLBuffer> bfo = make_private_buf(dev, q, NULL, 16u);
        CHECK(bm_gpu_aero_flutter_pk_f32(g_cpu, wrap_buf(bM, 0), nb, wrap_buf(bK, 0), nb,
                                         wrap_buf(bQ1, 0), wrap_buf(bQ2, 0), wrap_buf(bQc, 0),
                                         wrap_buf(bQc1, 0), wrap_buf(bfl, 0), wrap_buf(bom, 0),
                                         wrap_buf(bdm, 0), nb, nb, wrap_buf(bfo, 0), &fp, NULL) == BM_ERR_ARG);
        CHECK(bm_gpu_aero_flutter_pk_f32(g_het, wrap_buf(bM, 0), nb, wrap_buf(bK, 0), nb,
                                         wrap_buf(bQ1, 0), wrap_buf(bQ2, 0), wrap_buf(bQc, 0),
                                         wrap_buf(bQc1, 0), wrap_buf(bfl, 0), wrap_buf(bom, 0),
                                         wrap_buf(bdm, 0), nb, nb, wrap_buf(bfo, 0), &fp, NULL) == BM_ERR_ARG);
        CHECK(bm_gpu_aero_flutter_pk_f32(g_gpu, wrap_buf(bM, 0), nb, wrap_buf(bK, 0), nb,
                                         wrap_buf(bQ1, 0), wrap_buf(bQ2, 0), wrap_buf(bQc, 0),
                                         wrap_buf(bQc1, 0), wrap_buf(bfl, 0), wrap_buf(bom, 0),
                                         wrap_buf(bdm, 0), nb, nb, wrap_buf(bfo, 0), &fp, NULL) == BM_OK);
        CHECK(bm_gpu_aero_flutter_pk_f32(g_auto, wrap_buf(bM, 0), nb, wrap_buf(bK, 0), nb,
                                         wrap_buf(bQ1, 0), wrap_buf(bQ2, 0), wrap_buf(bQc, 0),
                                         wrap_buf(bQc1, 0), wrap_buf(bfl, 0), wrap_buf(bom, 0),
                                         wrap_buf(bdm, 0), nb, nb, wrap_buf(bfo, 0), &fp, NULL) == BM_OK);
        float om_rb[4];
        read_private_buf(dev, q, bom, om_rb, sizeof om_rb);
        CHECK(om_rb[0] > 10.0f && om_rb[1] > om_rb[0]);
    }
}

static void test_hw_single_cb_chain_and_canaries(id<MTLDevice> dev,
                                                 id<MTLCommandQueue> q,
                                                 bm_gpu_aero *g_gpu)
{
    printf("[aero_hw] single-CB 6-pillar _encode chain (off=4, 0xA5 canaries, 10 in-flight)...\n");
    const size_t off = 4u, tail = 28u;
    bm_aero_buf nb = {NULL, 0u};

    // Prepare compact fixtures for all 6 pillars
    float v1[48], v2[48], vcp[48], vnr[48], var[16], sref, cref;
    build_vlm_wing(2u, 8u, 6.0, 1.0, 0, v1, v2, vcp, vnr, var, &sref, &cref);
    float vcond[12] = {0.08f, 0, 0, 0, 0, 40, 0.04f, 0, 0, 0, 0, 40};
    bm_aero_vlm_params vp = bm_aero_vlm_params_default(16u, 2u, sref, 6.0f, cref);

    float pxy[33 * 2], pal[2] = {0.06f, -0.06f};
    build_naca4_airfoil(32u, 0.02, 0.4, 0.12, pxy);
    bm_aero_panel2d_params pp =
        bm_aero_panel2d_params_default(2u, 32u, BM_AERO_COMP_INCOMP);
    pp.flags = BM_AERO_PANEL2D_FLAG_SHARED_GEOM;

    float bsa[64], bue[64], bre[2] = {1e5f, 3e6f};
    build_bl_profile(32u, 0.0, bsa, bue);
    build_bl_profile(32u, 0.25, bsa + 32u, bue + 32u);
    bm_aero_bl_params blp = bm_aero_bl_params_default(2u, 32u);

    float lch[32], ltw[32], lcfg[16] = {10, 50, 0.08f, 6.283f, 0, 0, 0.01f, 0,
                                        10, 50, 0.10f, 6.283f, 0, 4, 0.01f, 0};
    build_ll_wing(16u, 1.2, 1, 0.0, lch, ltw);
    build_ll_wing(16u, 1.2, 1, 0.0, lch + 16u, ltw + 16u);
    bm_aero_ll_params lp = bm_aero_ll_params_default(2u, 16u);

    float mbl[16 * 8], mop[8] = {10, 14, 0, 1.225f, 12, 16, 0, 1.225f};
    build_bemt_ideal_turbine(16u, 3u, 0.2, 2.0, 7.0, 0.01, mbl);
    bm_aero_bemt_params bp = bm_aero_bemt_params_default(
        2u, 16u, 3u, BM_AERO_BEMT_TURBINE, 0.2f, 2.0f);

    float fM[4], fK[4], fQ1[4], fQ2[4], fQc[4], fQc1[4];
    build_typical_section_2dof(1.225, 0.5, 50.0, fM, fK, fQ1, fQ2, fQc, fQc1);
    float ffl[8] = {30, 1.225f, 0.5f, 0, 60, 1.225f, 0.5f, 0};
    bm_aero_flutter_params fp = bm_aero_flutter_params_default(2u, 2u);
    fp.n_speeds = 2u;
    fp.flags = BM_AERO_FLUTTER_FLAG_SHARED_MATS;

    // CPU references
    float vgam_r[32], vco_r[16], pgam_r[66], pcp_r[64], pco_r[16];
    float bth_r[64], bh_r[64], bcf_r[64], bsm_r[16];
    float lgam_r[32], lwo_r[16], mphi_r[32], mpf_r[16];
    float fom_r[4], fdm_r[4], ffo_r[4];
    CHECK(bm_cpu_aero_vlm_f32(v1, v2, vcp, vnr, var, vcond, vgam_r, NULL, vco_r, NULL, &vp, NULL) == BM_OK);
    CHECK(bm_cpu_aero_panel2d_f32(pxy, pal, NULL, pgam_r, NULL, pcp_r, pco_r, &pp, NULL) == BM_OK);
    CHECK(bm_cpu_aero_bl_f32(bsa, bue, bre, bth_r, bh_r, bcf_r, bsm_r, &blp, NULL) == BM_OK);
    CHECK(bm_cpu_aero_lifting_line_f32(lch, ltw, lcfg, NULL, NULL, NULL, lgam_r, NULL, NULL, NULL, lwo_r, &lp, NULL) == BM_OK);
    CHECK(bm_cpu_aero_bemt_f32(mbl, NULL, mop, mphi_r, NULL, NULL, NULL, NULL, mpf_r, &bp, NULL) == BM_OK);
    CHECK(bm_cpu_aero_flutter_pk_f32(fM, NULL, fK, NULL, fQ1, fQ2, fQc, fQc1, ffl, fom_r, fdm_r, NULL, NULL, ffo_r, &fp, NULL) == BM_OK);

    // Output canary buffers at off = 4
    id<MTLBuffer> ovg = make_canary_buf(dev, off, sizeof vgam_r, tail);
    id<MTLBuffer> ovc = make_canary_buf(dev, off, sizeof vco_r, tail);
    id<MTLBuffer> ovs = make_canary_buf(dev, off, 48u, tail);
    id<MTLBuffer> opg = make_canary_buf(dev, off, sizeof pgam_r, tail);
    id<MTLBuffer> opcp = make_canary_buf(dev, off, sizeof pcp_r, tail);
    id<MTLBuffer> opc = make_canary_buf(dev, off, sizeof pco_r, tail);
    id<MTLBuffer> ops = make_canary_buf(dev, off, 48u, tail);
    id<MTLBuffer> obth = make_canary_buf(dev, off, sizeof bth_r, tail);
    id<MTLBuffer> obh = make_canary_buf(dev, off, sizeof bh_r, tail);
    id<MTLBuffer> obcf = make_canary_buf(dev, off, sizeof bcf_r, tail);
    id<MTLBuffer> obsm = make_canary_buf(dev, off, sizeof bsm_r, tail);
    id<MTLBuffer> obs = make_canary_buf(dev, off, 48u, tail);
    id<MTLBuffer> olg = make_canary_buf(dev, off, sizeof lgam_r, tail);
    id<MTLBuffer> olw = make_canary_buf(dev, off, sizeof lwo_r, tail);
    id<MTLBuffer> ols = make_canary_buf(dev, off, 48u, tail);
    id<MTLBuffer> omph = make_canary_buf(dev, off, sizeof mphi_r, tail);
    id<MTLBuffer> ompf = make_canary_buf(dev, off, sizeof mpf_r, tail);
    id<MTLBuffer> oms = make_canary_buf(dev, off, 48u, tail);
    id<MTLBuffer> ofom = make_canary_buf(dev, off, sizeof fom_r, tail);
    id<MTLBuffer> ofdm = make_canary_buf(dev, off, sizeof fdm_r, tail);
    id<MTLBuffer> offo = make_canary_buf(dev, off, sizeof ffo_r, tail);
    id<MTLBuffer> ofs = make_canary_buf(dev, off, 48u, tail);

    id<MTLCommandBuffer> cb = [q commandBuffer];
    // Pre-encoder atomicity check: bad params must return BM_ERR_RANGE without corrupting cb!
    bm_aero_vlm_params bad_vp = vp;
    bad_vp.n_panels = 0u;
    CHECK(bm_gpu_aero_vlm_f32_encode(g_gpu, (__bridge void *)cb, nb, nb, nb, nb, nb, nb,
                                     nb, nb, nb, nb, nb, &bad_vp) == BM_ERR_RANGE);

    // Chain ALL 6 _encode APIs into ONE command buffer!
    CHECK(bm_gpu_aero_vlm_f32_encode(
              g_gpu, (__bridge void *)cb,
              wrap_buf(make_shared_buf(dev, v1, sizeof v1), 0),
              wrap_buf(make_shared_buf(dev, v2, sizeof v2), 0),
              wrap_buf(make_shared_buf(dev, vcp, sizeof vcp), 0),
              wrap_buf(make_shared_buf(dev, vnr, sizeof vnr), 0),
              wrap_buf(make_shared_buf(dev, var, sizeof var), 0),
              wrap_buf(make_shared_buf(dev, vcond, sizeof vcond), 0),
              wrap_buf(ovg, off), nb, wrap_buf(ovc, off), nb, wrap_buf(ovs, off), &vp) == BM_OK);
    CHECK(bm_gpu_aero_panel2d_f32_encode(
              g_gpu, (__bridge void *)cb,
              wrap_buf(make_shared_buf(dev, pxy, sizeof pxy), 0),
              wrap_buf(make_shared_buf(dev, pal, sizeof pal), 0), nb,
              wrap_buf(opg, off), nb, wrap_buf(opcp, off), wrap_buf(opc, off),
              wrap_buf(ops, off), &pp) == BM_OK);
    CHECK(bm_gpu_aero_bl_f32_encode(
              g_gpu, (__bridge void *)cb,
              wrap_buf(make_shared_buf(dev, bsa, sizeof bsa), 0),
              wrap_buf(make_shared_buf(dev, bue, sizeof bue), 0),
              wrap_buf(make_shared_buf(dev, bre, sizeof bre), 0),
              wrap_buf(obth, off), wrap_buf(obh, off), wrap_buf(obcf, off),
              wrap_buf(obsm, off), wrap_buf(obs, off), &blp) == BM_OK);
    CHECK(bm_gpu_aero_lifting_line_f32_encode(
              g_gpu, (__bridge void *)cb,
              wrap_buf(make_shared_buf(dev, lch, sizeof lch), 0),
              wrap_buf(make_shared_buf(dev, ltw, sizeof ltw), 0),
              wrap_buf(make_shared_buf(dev, lcfg, sizeof lcfg), 0),
              nb, nb, nb, wrap_buf(olg, off), nb, nb, nb, wrap_buf(olw, off),
              wrap_buf(ols, off), &lp) == BM_OK);
    CHECK(bm_gpu_aero_bemt_f32_encode(
              g_gpu, (__bridge void *)cb,
              wrap_buf(make_shared_buf(dev, mbl, sizeof mbl), 0), nb,
              wrap_buf(make_shared_buf(dev, mop, sizeof mop), 0),
              wrap_buf(omph, off), nb, nb, nb, nb, wrap_buf(ompf, off),
              wrap_buf(oms, off), &bp) == BM_OK);
    CHECK(bm_gpu_aero_flutter_pk_f32_encode(
              g_gpu, (__bridge void *)cb,
              wrap_buf(make_shared_buf(dev, fM, sizeof fM), 0), nb,
              wrap_buf(make_shared_buf(dev, fK, sizeof fK), 0), nb,
              wrap_buf(make_shared_buf(dev, fQ1, sizeof fQ1), 0),
              wrap_buf(make_shared_buf(dev, fQ2, sizeof fQ2), 0),
              wrap_buf(make_shared_buf(dev, fQc, sizeof fQc), 0),
              wrap_buf(make_shared_buf(dev, fQc1, sizeof fQc1), 0),
              wrap_buf(make_shared_buf(dev, ffl, sizeof ffl), 0),
              wrap_buf(ofom, off), wrap_buf(ofdm, off), nb, nb,
              wrap_buf(offo, off), wrap_buf(ofs, off), &fp) == BM_OK);
    [cb commit];
    [cb waitUntilCompleted];
    CHECK(cb.status == MTLCommandBufferStatusCompleted);

    // Check parity & untouched 0xA5 guard canaries on ALL 22 output buffers!
    CHECK(check_canaries(ovg, off, sizeof vgam_r, tail) && check_canaries(ovc, off, sizeof vco_r, tail) && check_canaries(ovs, off, 48u, tail));
    CHECK(check_canaries(opg, off, sizeof pgam_r, tail) && check_canaries(opcp, off, sizeof pcp_r, tail) && check_canaries(opc, off, sizeof pco_r, tail) && check_canaries(ops, off, 48u, tail));
    CHECK(check_canaries(obth, off, sizeof bth_r, tail) && check_canaries(obh, off, sizeof bh_r, tail) && check_canaries(obcf, off, sizeof bcf_r, tail) && check_canaries(obsm, off, sizeof bsm_r, tail) && check_canaries(obs, off, 48u, tail));
    CHECK(check_canaries(olg, off, sizeof lgam_r, tail) && check_canaries(olw, off, sizeof lwo_r, tail) && check_canaries(ols, off, 48u, tail));
    CHECK(check_canaries(omph, off, sizeof mphi_r, tail) && check_canaries(ompf, off, sizeof mpf_r, tail) && check_canaries(oms, off, 48u, tail));
    CHECK(check_canaries(ofom, off, sizeof fom_r, tail) && check_canaries(ofdm, off, sizeof fdm_r, tail) && check_canaries(offo, off, sizeof ffo_r, tail) && check_canaries(ofs, off, 48u, tail));

    CHECK(max_rel_diff_f32((const float *)((const uint8_t *)ovc.contents + off), vco_r, 16u, 1.0f) < 2e-4f);
    CHECK(max_rel_diff_f32((const float *)((const uint8_t *)opc.contents + off), pco_r, 16u, 1.0f) < 2e-4f);
    CHECK(max_rel_diff_f32((const float *)((const uint8_t *)obsm.contents + off), bsm_r, 16u, 1e-3f) < 5e-4f);
    CHECK(max_rel_diff_f32((const float *)((const uint8_t *)olw.contents + off), lwo_r, 16u, 1.0f) < 2e-4f);
    CHECK(max_rel_diff_f32((const float *)((const uint8_t *)ompf.contents + off), mpf_r, 16u, 1.0f) < 2e-4f);
    CHECK(max_rel_diff_f32((const float *)((const uint8_t *)ofom.contents + off), fom_r, 4u, 1.0f) < 3e-4f);
    id<MTLBuffer> sums[6] = {ovs, ops, obs, ols, oms, ofs};
    for (int s = 0; s < 6; s++) {
        const float *sf = (const float *)((const uint8_t *)sums[s].contents + off);
        const uint32_t *su = (const uint32_t *)((const uint8_t *)sums[s].contents + off);
        CHECK(sf[3] == 0.0f && su[4] == 2u && su[11] == 0u);
    }

    // Distinct summary error codes (NONFINITE == 1.0f vs RANGE == 2.0f)
    {
        float re_r[2] = {1e5f, -5.0f}, re_n[2] = {NAN, -5.0f};
        id<MTLBuffer> sr = make_shared_buf(dev, NULL, 48u);
        id<MTLBuffer> sn = make_shared_buf(dev, NULL, 48u);
        id<MTLCommandBuffer> ecb = [q commandBuffer];
        CHECK(bm_gpu_aero_bl_f32_encode(g_gpu, (__bridge void *)ecb,
                  wrap_buf(make_shared_buf(dev, bsa, sizeof bsa), 0),
                  wrap_buf(make_shared_buf(dev, bue, sizeof bue), 0),
                  wrap_buf(make_shared_buf(dev, re_r, sizeof re_r), 0),
                  wrap_buf(obth, off), wrap_buf(obh, off), wrap_buf(obcf, off),
                  wrap_buf(obsm, off), wrap_buf(sr, 0), &blp) == BM_OK);
        CHECK(bm_gpu_aero_bl_f32_encode(g_gpu, (__bridge void *)ecb,
                  wrap_buf(make_shared_buf(dev, bsa, sizeof bsa), 0),
                  wrap_buf(make_shared_buf(dev, bue, sizeof bue), 0),
                  wrap_buf(make_shared_buf(dev, re_n, sizeof re_n), 0),
                  wrap_buf(obth, off), wrap_buf(obh, off), wrap_buf(obcf, off),
                  wrap_buf(obsm, off), wrap_buf(sn, 0), &blp) == BM_OK);
        [ecb commit];
        [ecb waitUntilCompleted];
        CHECK(((const float *)sr.contents)[3] == 2.0f);
        CHECK(((const float *)sn.contents)[3] == 1.0f);
    }

    // 10 concurrent in-flight CBs exercising MTLSharedEvent scratch pool
    id<MTLCommandBuffer> cbs[10];
    id<MTLBuffer> outs[10];
    id<MTLBuffer> bl_in = make_shared_buf(dev, mbl, sizeof mbl);
    id<MTLBuffer> op_in = make_shared_buf(dev, mop, sizeof mop);
    for (int k = 0; k < 10; k++) {
        outs[k] = make_shared_buf(dev, NULL, sizeof mpf_r);
        id<MTLBuffer> ph = make_shared_buf(dev, NULL, sizeof mphi_r);
        cbs[k] = [q commandBuffer];
        CHECK(bm_gpu_aero_bemt_f32_encode(g_gpu, (__bridge void *)cbs[k],
                  wrap_buf(bl_in, 0), nb, wrap_buf(op_in, 0), wrap_buf(ph, 0),
                  nb, nb, nb, nb, wrap_buf(outs[k], 0), nb, &bp) == BM_OK);
        [cbs[k] commit];
    }
    for (int k = 0; k < 10; k++) {
        [cbs[k] waitUntilCompleted];
        CHECK(cbs[k].status == MTLCommandBufferStatusCompleted);
        CHECK(max_rel_diff_f32((const float *)outs[k].contents, mpf_r, 16u, 1.0f) < 2e-4f);
    }
}

static void test_hw_hetero_splits_and_recal(id<MTLDevice> dev,
                                            id<MTLCommandQueue> q)
{
    printf("[aero_hw] extreme 0.01/0.50/0.99 splits, unaligned fallback & 66-call recal...\n");
    char msg[128] = {0};
    bm_gpu_aero *het = NULL;
    CHECK(bm_gpu_aero_create((__bridge void *)dev, (__bridge void *)q,
                             BM_AERO_HETERO, &het, msg, sizeof msg) == BM_OK);
    CHECK(het != NULL);
    bm_aero_buf nb = {NULL, 0u};

    // Exercise extreme splits + unaligned fallback + 66-call steady info==NULL across BEMT & BL & LL
    const uint32_t B = 64u, Nr = 32u;
    float bl[32 * 8], op[64 * 4];
    build_bemt_ideal_turbine(Nr, 3u, 0.2, 5.0, 7.0, 0.01, bl);
    for (uint32_t b = 0u; b < B; b++) {
        op[b * 4u + 0u] = 8.0f + 0.1f * (float)b;
        op[b * 4u + 1u] = 12.0f + 0.1f * (float)b;
        op[b * 4u + 2u] = 0.0f;
        op[b * 4u + 3u] = 1.225f;
    }
    float phi_r[64 * 32], pf_r[64 * 8];
    bm_aero_bemt_params bp = bm_aero_bemt_params_default(
        B, Nr, 3u, BM_AERO_BEMT_TURBINE, 0.2f, 5.0f);
    CHECK(bm_cpu_aero_bemt_f32(bl, NULL, op, phi_r, NULL, NULL, NULL, NULL, pf_r, &bp, NULL) == BM_OK);
    id<MTLBuffer> bbl = make_shared_buf(dev, bl, sizeof bl);
    id<MTLBuffer> bop = make_shared_buf(dev, op, sizeof op);
    id<MTLBuffer> bph = make_shared_buf(dev, NULL, sizeof phi_r + 64u);
    id<MTLBuffer> bpf = make_shared_buf(dev, NULL, sizeof pf_r + 64u);

    const float splits[3] = {0.01f, 0.50f, 0.99f};
    for (int s = 0; s < 3; s++) {
        CHECK(bm_gpu_aero_set_split(het, splits[s]) == BM_OK);
        bm_aero_info info;
        CHECK(bm_gpu_aero_bemt_f32(het, wrap_buf(bbl, 0), nb, wrap_buf(bop, 0),
                                   wrap_buf(bph, 0), nb, nb, nb, nb,
                                   wrap_buf(bpf, 0), &bp, &info) == BM_OK);
        CHECK(info.gpu_items > 0u && info.cpu_items > 0u &&
              info.gpu_items + info.cpu_items == B);
        CHECK(max_rel_diff_f32((const float *)bpf.contents, pf_r, B * 8u, 1.0f) < 2e-4f);
    }
    // Unaligned off = 4 forces safe fallback to GPU (no cacheline tearing!)
    CHECK(bm_gpu_aero_set_split(het, 0.50f) == BM_OK);
    bm_aero_info uinfo;
    CHECK(bm_gpu_aero_bemt_f32(het, wrap_buf(bbl, 0), nb, wrap_buf(bop, 0),
                               wrap_buf(bph, 4u), nb, nb, nb, nb,
                               wrap_buf(bpf, 4u), &bp, &uinfo) == BM_OK);
    CHECK(uinfo.gpu_items == B && uinfo.cpu_items == 0u);
    CHECK(max_rel_diff_f32((const float *)((const uint8_t *)bpf.contents + 4u), pf_r, B * 8u, 1.0f) < 2e-4f);

    // Clear split override -> 66 steady info==NULL calls triggering periodic recalibration
    CHECK(bm_gpu_aero_set_split(het, 0.0f) == BM_OK);
    CHECK(bm_gpu_aero_set_split(het, 1.5f) == BM_ERR_RANGE);
    CHECK(bm_gpu_aero_set_split(het, NAN) == BM_ERR_NONFINITE);
    for (int call = 0; call < 66; call++) {
        CHECK(bm_gpu_aero_bemt_f32(het, wrap_buf(bbl, 0), nb, wrap_buf(bop, 0),
                                   wrap_buf(bph, 0), nb, nb, nb, nb,
                                   wrap_buf(bpf, 0), &bp, NULL) == BM_OK);
    }
    CHECK(max_rel_diff_f32((const float *)bpf.contents, pf_r, B * 8u, 1.0f) < 2e-4f);
    bm_gpu_aero_free(het);
}

typedef struct hw_tsan_arg {
    id<MTLDevice> dev;
    bm_gpu_aero *het;
    uint32_t tid;
} hw_tsan_arg;

static void *hw_tsan_worker(void *varg)
{
    hw_tsan_arg *a = (hw_tsan_arg *)varg;
    bm_aero_buf nb = {NULL, 0u};
    float bl[16 * 8], op[16 * 4];
    build_bemt_ideal_turbine(16u, 3u, 0.2, 2.0, 7.0, 0.01, bl);
    for (uint32_t b = 0u; b < 16u; b++) {
        op[b * 4u + 0u] = 9.0f + 0.1f * (float)(b + a->tid);
        op[b * 4u + 1u] = 14.0f + 0.1f * (float)b;
        op[b * 4u + 2u] = 0.0f;
        op[b * 4u + 3u] = 1.225f;
    }
    id<MTLBuffer> bbl = make_shared_buf(a->dev, bl, sizeof bl);
    id<MTLBuffer> bop = make_shared_buf(a->dev, op, sizeof op);
    id<MTLBuffer> bph = make_shared_buf(a->dev, NULL, 16u * 16u * 4u);
    id<MTLBuffer> bpf = make_shared_buf(a->dev, NULL, 16u * 32u);
    bm_aero_bemt_params bp = bm_aero_bemt_params_default(
        16u, 16u, 3u, BM_AERO_BEMT_TURBINE, 0.2f, 2.0f);

    float sa[16 * 32], ue[16 * 32], re[16];
    for (uint32_t b = 0u; b < 16u; b++) {
        build_bl_profile(32u, 0.01 * (double)b, sa + b * 32u, ue + b * 32u);
        re[b] = 1e5f + 1e5f * (float)b;
    }
    id<MTLBuffer> bsa = make_shared_buf(a->dev, sa, sizeof sa);
    id<MTLBuffer> bue = make_shared_buf(a->dev, ue, sizeof ue);
    id<MTLBuffer> bre = make_shared_buf(a->dev, re, sizeof re);
    id<MTLBuffer> bth = make_shared_buf(a->dev, NULL, sizeof sa);
    id<MTLBuffer> bh = make_shared_buf(a->dev, NULL, sizeof sa);
    id<MTLBuffer> bcf = make_shared_buf(a->dev, NULL, sizeof sa);
    id<MTLBuffer> bsm = make_shared_buf(a->dev, NULL, 16u * 32u);
    bm_aero_bl_params blp = bm_aero_bl_params_default(16u, 32u);

    for (int it = 0; it < 6; it++) {
        CHECK(bm_gpu_aero_bemt_f32(a->het, wrap_buf(bbl, 0), nb, wrap_buf(bop, 0),
                                   wrap_buf(bph, 0), nb, nb, nb, nb,
                                   wrap_buf(bpf, 0), &bp, NULL) == BM_OK);
        CHECK(bm_gpu_aero_bl_f32(a->het, wrap_buf(bsa, 0), wrap_buf(bue, 0),
                                 wrap_buf(bre, 0), wrap_buf(bth, 0),
                                 wrap_buf(bh, 0), wrap_buf(bcf, 0),
                                 wrap_buf(bsm, 0), &blp, NULL) == BM_OK);
    }
    return NULL;
}

static void test_hw_tsan_stress(id<MTLDevice> dev, bm_gpu_aero *g_het)
{
    printf("[aero_hw] 4-caller shared-handle GPU/HETERO TSan stress...\n");
    pthread_t th[4];
    hw_tsan_arg args[4];
    for (uint32_t t = 0u; t < 4u; t++) {
        args[t].dev = dev;
        args[t].het = g_het;
        args[t].tid = t;
        CHECK(pthread_create(&th[t], NULL, hw_tsan_worker, &args[t]) == 0);
    }
    for (int t = 0; t < 4; t++) pthread_join(th[t], NULL);
}

static void test_hw_audit_hardening(id<MTLDevice> dev, bm_gpu_aero *g_gpu,
                                    bm_gpu_aero *g_het)
{
    printf("[aero_hw] audit hardening (Nm=20, VLM split, core_rad, BL RMS, multi-TG NaN)...\n");
    bm_aero_buf nb = {NULL, 0u};

    // 1. Flutter Nm = 20 (> 16u GPU else-branch Hessenberg + Francis QR) parity
    {
        const uint32_t Nm = 20u, B = 16u;
        size_t nn = (size_t)Nm * Nm;
        float *M = (float *)malloc(nn * 4u), *K = (float *)malloc(nn * 4u);
        float *Q1 = (float *)malloc(nn * 4u), *Q2 = (float *)malloc(nn * 4u);
        float *Qc = (float *)malloc(nn * 4u), *Qc1 = (float *)malloc(nn * 4u);
        build_block_flutter_system(Nm, M, K, Q1, Q2, Qc, Qc1);
        float fl[16 * 4];
        for (uint32_t b = 0u; b < B; b++) {
            fl[b * 4u + 0u] = 28.0f + 2.5f * (float)b;
            fl[b * 4u + 1u] = 1.225f;
            fl[b * 4u + 2u] = 0.5f;
            fl[b * 4u + 3u] = 0.0f;
        }
        float om_r[16 * 20], dm_r[16 * 20];
        bm_aero_flutter_params fp = bm_aero_flutter_params_default(B, Nm);
        fp.n_speeds = B;
        fp.flags = BM_AERO_FLUTTER_FLAG_SHARED_MATS;
        CHECK(bm_cpu_aero_flutter_pk_f32(M, NULL, K, NULL, Q1, Q2, Qc, Qc1, fl,
                                         om_r, dm_r, NULL, NULL, NULL, &fp,
                                         NULL) == BM_OK);
        id<MTLBuffer> bM = make_shared_buf(dev, M, nn * 4u);
        id<MTLBuffer> bK = make_shared_buf(dev, K, nn * 4u);
        id<MTLBuffer> bQ1 = make_shared_buf(dev, Q1, nn * 4u);
        id<MTLBuffer> bQ2 = make_shared_buf(dev, Q2, nn * 4u);
        id<MTLBuffer> bQc = make_shared_buf(dev, Qc, nn * 4u);
        id<MTLBuffer> bQc1 = make_shared_buf(dev, Qc1, nn * 4u);
        id<MTLBuffer> bfl = make_shared_buf(dev, fl, sizeof fl);
        id<MTLBuffer> bom = make_shared_buf(dev, NULL, sizeof om_r);
        id<MTLBuffer> bdm = make_shared_buf(dev, NULL, sizeof dm_r);

        bm_aero_info ginfo, hinfo;
        CHECK(bm_gpu_aero_flutter_pk_f32(
                  g_gpu, wrap_buf(bM, 0), nb, wrap_buf(bK, 0), nb,
                  wrap_buf(bQ1, 0), wrap_buf(bQ2, 0), wrap_buf(bQc, 0),
                  wrap_buf(bQc1, 0), wrap_buf(bfl, 0), wrap_buf(bom, 0),
                  wrap_buf(bdm, 0), nb, nb, nb, &fp, &ginfo) == BM_OK);
        CHECK(max_rel_diff_f32((const float *)bom.contents, om_r, B * Nm, 1.0f) < 5e-4f);
        CHECK(max_rel_diff_f32((const float *)bdm.contents, dm_r, B * Nm, 0.05f) < 5e-4f);

        CHECK(bm_gpu_aero_set_split(g_het, 0.50f) == BM_OK);
        CHECK(bm_gpu_aero_flutter_pk_f32(
                  g_het, wrap_buf(bM, 0), nb, wrap_buf(bK, 0), nb,
                  wrap_buf(bQ1, 0), wrap_buf(bQ2, 0), wrap_buf(bQc, 0),
                  wrap_buf(bQc1, 0), wrap_buf(bfl, 0), wrap_buf(bom, 0),
                  wrap_buf(bdm, 0), nb, nb, nb, &fp, &hinfo) == BM_OK);
        CHECK(bm_gpu_aero_set_split(g_het, 0.0f) == BM_OK);
        CHECK(hinfo.gpu_items > 0u && hinfo.cpu_items > 0u &&
              hinfo.gpu_items + hinfo.cpu_items == B);
        CHECK(max_rel_diff_f32((const float *)bom.contents, om_r, B * Nm, 1.0f) < 5e-4f);
        CHECK(max_rel_diff_f32((const float *)bdm.contents, dm_r, B * Nm, 0.05f) < 5e-4f);

        // Cross-batch RANGE (case 0 U<=0) + NONFINITE (case 15 rho=NaN) on GPU & HETERO
        ((float *)bfl.contents)[0] = -5.0f;
        ((float *)bfl.contents)[15 * 4 + 1] = NAN;
        CHECK(bm_gpu_aero_flutter_pk_f32(
                  g_gpu, wrap_buf(bM, 0), nb, wrap_buf(bK, 0), nb,
                  wrap_buf(bQ1, 0), wrap_buf(bQ2, 0), wrap_buf(bQc, 0),
                  wrap_buf(bQc1, 0), wrap_buf(bfl, 0), wrap_buf(bom, 0),
                  wrap_buf(bdm, 0), nb, nb, nb, &fp, NULL) == BM_ERR_NONFINITE);
        CHECK(bm_gpu_aero_flutter_pk_f32(
                  g_het, wrap_buf(bM, 0), nb, wrap_buf(bK, 0), nb,
                  wrap_buf(bQ1, 0), wrap_buf(bQ2, 0), wrap_buf(bQc, 0),
                  wrap_buf(bQc1, 0), wrap_buf(bfl, 0), wrap_buf(bom, 0),
                  wrap_buf(bdm, 0), nb, nb, nb, &fp, NULL) == BM_ERR_NONFINITE);

        // Singular mass matrix (M == 0, Q2 == 0) in Nm=20 must return BM_ERR_RANGE without hang
        memcpy(bfl.contents, fl, sizeof fl);
        memset(bM.contents, 0, nn * 4u);
        memset(bQ2.contents, 0, nn * 4u);
        CHECK(bm_gpu_aero_flutter_pk_f32(
                  g_gpu, wrap_buf(bM, 0), nb, wrap_buf(bK, 0), nb,
                  wrap_buf(bQ1, 0), wrap_buf(bQ2, 0), wrap_buf(bQc, 0),
                  wrap_buf(bQc1, 0), wrap_buf(bfl, 0), wrap_buf(bom, 0),
                  wrap_buf(bdm, 0), nb, nb, nb, &fp, NULL) == BM_ERR_RANGE);
        free(M); free(K); free(Q1); free(Q2); free(Qc); free(Qc1);
    }

    // 2. VLM HETERO split (0.01 / 0.50 / 0.99), subnormal core_rad, and multi-TG single-lane NaN
    {
        const uint32_t nx = 4u, ny = 24u, N = nx * ny, C = 32u;
        float *v1 = (float *)malloc(N * 12u), *v2 = (float *)malloc(N * 12u);
        float *cp = (float *)malloc(N * 12u), *nr = (float *)malloc(N * 12u);
        float *ar = (float *)malloc(N * 4u), sref, cref;
        build_vlm_wing(nx, ny, 10.0, 1.5, 1, v1, v2, cp, nr, ar, &sref, &cref);
        float cond[32 * 6];
        for (uint32_t c = 0u; c < C; c++) {
            cond[c * 6u + 0u] = -0.04f + 0.006f * (float)c;
            cond[c * 6u + 1u] = 0.004f * (float)(c % 3u);
            cond[c * 6u + 2u] = 0.001f * (float)(c % 2u);
            cond[c * 6u + 3u] = 0.002f * (float)(c % 3u);
            cond[c * 6u + 4u] = -0.001f * (float)(c % 2u);
            cond[c * 6u + 5u] = 42.0f + 0.5f * (float)c;
        }
        float *g_r = (float *)malloc(C * N * 4u), *co_r = (float *)malloc(C * 32u);
        bm_aero_vlm_params vp = bm_aero_vlm_params_default(N, C, sref, 10.0f, cref);
        CHECK(bm_cpu_aero_vlm_f32(v1, v2, cp, nr, ar, cond, g_r, NULL, co_r,
                                  NULL, &vp, NULL) == BM_OK);
        id<MTLBuffer> bv1 = make_shared_buf(dev, v1, N * 12u);
        id<MTLBuffer> bv2 = make_shared_buf(dev, v2, N * 12u);
        id<MTLBuffer> bcp = make_shared_buf(dev, cp, N * 12u);
        id<MTLBuffer> bnr = make_shared_buf(dev, nr, N * 12u);
        id<MTLBuffer> bar = make_shared_buf(dev, ar, N * 4u);
        id<MTLBuffer> bcd = make_shared_buf(dev, cond, C * 24u);
        id<MTLBuffer> bg = make_shared_buf(dev, NULL, C * N * 4u);
        id<MTLBuffer> bco = make_shared_buf(dev, NULL, C * 32u);

        const float splits[3] = {0.01f, 0.50f, 0.99f};
        for (int s = 0; s < 3; s++) {
            CHECK(bm_gpu_aero_set_split(g_het, splits[s]) == BM_OK);
            bm_aero_info info;
            CHECK(bm_gpu_aero_vlm_f32(g_het, wrap_buf(bv1, 0), wrap_buf(bv2, 0),
                                      wrap_buf(bcp, 0), wrap_buf(bnr, 0),
                                      wrap_buf(bar, 0), wrap_buf(bcd, 0),
                                      wrap_buf(bg, 0), nb, wrap_buf(bco, 0),
                                      nb, &vp, &info) == BM_OK);
            CHECK(info.gpu_items > 0u && info.cpu_items > 0u &&
                  info.gpu_items + info.cpu_items == C);
            CHECK(max_rel_diff_f32((const float *)bg.contents, g_r, C * N, 1.0f) < 2e-4f);
            CHECK(max_rel_diff_f32((const float *)bco.contents, co_r, C * 8u, 1.0f) < 2e-4f);
        }
        CHECK(bm_gpu_aero_set_split(g_het, 0.0f) == BM_OK);

        // Subnormal core_rad = 1e-25f on GPU & HETERO
        vp.core_rad = 1.0e-25f;
        CHECK(bm_cpu_aero_vlm_f32(v1, v2, cp, nr, ar, cond, g_r, NULL, co_r,
                                  NULL, &vp, NULL) == BM_OK);
        CHECK(bm_gpu_aero_vlm_f32(g_gpu, wrap_buf(bv1, 0), wrap_buf(bv2, 0),
                                  wrap_buf(bcp, 0), wrap_buf(bnr, 0),
                                  wrap_buf(bar, 0), wrap_buf(bcd, 0),
                                  wrap_buf(bg, 0), nb, wrap_buf(bco, 0),
                                  nb, &vp, NULL) == BM_OK);
        CHECK(max_rel_diff_f32((const float *)bco.contents, co_r, C * 8u, 1.0f) < 2e-4f);
        CHECK(bm_gpu_aero_vlm_f32(g_het, wrap_buf(bv1, 0), wrap_buf(bv2, 0),
                                  wrap_buf(bcp, 0), wrap_buf(bnr, 0),
                                  wrap_buf(bar, 0), wrap_buf(bcd, 0),
                                  wrap_buf(bg, 0), nb, wrap_buf(bco, 0),
                                  nb, &vp, NULL) == BM_OK);
        CHECK(max_rel_diff_f32((const float *)bco.contents, co_r, C * 8u, 1.0f) < 2e-4f);

        // Multi-TG single-lane NaN deadlock regression (N = 96, last panel z = NaN)
        vp.core_rad = 0.0f;
        ((float *)bv1.contents)[(N - 1u) * 3u + 2u] = NAN;
        CHECK(bm_gpu_aero_vlm_f32(g_gpu, wrap_buf(bv1, 0), wrap_buf(bv2, 0),
                                  wrap_buf(bcp, 0), wrap_buf(bnr, 0),
                                  wrap_buf(bar, 0), wrap_buf(bcd, 0),
                                  wrap_buf(bg, 0), nb, wrap_buf(bco, 0),
                                  nb, &vp, NULL) == BM_ERR_NONFINITE);
        CHECK(bm_gpu_aero_vlm_f32(g_het, wrap_buf(bv1, 0), wrap_buf(bv2, 0),
                                  wrap_buf(bcp, 0), wrap_buf(bnr, 0),
                                  wrap_buf(bar, 0), wrap_buf(bcd, 0),
                                  wrap_buf(bg, 0), nb, wrap_buf(bco, 0),
                                  nb, &vp, NULL) == BM_ERR_NONFINITE);
        free(v1); free(v2); free(cp); free(nr); free(ar); free(g_r); free(co_r);
    }

    // 3. BL k == 0 output_rms exact CPU == GPU parity (S = 8, B = 16)
    {
        const uint32_t B = 16u, S = 8u;
        float sa[16 * 8], ue[16 * 8], re[16];
        for (uint32_t b = 0u; b < B; b++) {
            build_bl_profile(S, 0.01 * (double)b, sa + b * S, ue + b * S);
            re[b] = 1.5e5f + 1.0e5f * (float)b;
        }
        float th[16 * 8], hv[16 * 8], cf[16 * 8], sm[16 * 8];
        bm_aero_bl_params bp = bm_aero_bl_params_default(B, S);
        bm_aero_info cinfo, ginfo;
        CHECK(bm_cpu_aero_bl_f32(sa, ue, re, th, hv, cf, sm, &bp, &cinfo) == BM_OK);
        id<MTLBuffer> bsa = make_shared_buf(dev, sa, sizeof sa);
        id<MTLBuffer> bue = make_shared_buf(dev, ue, sizeof ue);
        id<MTLBuffer> bre = make_shared_buf(dev, re, sizeof re);
        id<MTLBuffer> bth = make_shared_buf(dev, NULL, sizeof th);
        id<MTLBuffer> bhv = make_shared_buf(dev, NULL, sizeof hv);
        id<MTLBuffer> bcf = make_shared_buf(dev, NULL, sizeof cf);
        id<MTLBuffer> bsm = make_shared_buf(dev, NULL, sizeof sm);
        CHECK(bm_gpu_aero_bl_f32(g_gpu, wrap_buf(bsa, 0), wrap_buf(bue, 0),
                                 wrap_buf(bre, 0), wrap_buf(bth, 0),
                                 wrap_buf(bhv, 0), wrap_buf(bcf, 0),
                                 wrap_buf(bsm, 0), &bp, &ginfo) == BM_OK);
        CHECK(fabs(cinfo.output_rms - ginfo.output_rms) <=
              2e-4 * fmax(cinfo.output_rms, 1e-9));
        CHECK(fabs(cinfo.output_peak - ginfo.output_peak) <=
              2e-4 * fmax(cinfo.output_peak, 1e-9));
    }

    // 4. Panel2D persistent multi-TG (B=80 > n_slots=64): RANGE in wave 0 + NaN in wave 1
    {
        const uint32_t B = 80u, N = 64u;
        float *xy = (float *)malloc((size_t)B * (N + 1u) * 8u);
        float al[80], mc[80];
        for (uint32_t b = 0u; b < B; b++) {
            build_naca4_airfoil(N, 0.02, 0.4, 0.12, xy + (size_t)b * (N + 1u) * 2u);
            al[b] = 0.04f;
            mc[b] = 0.30f;
        }
        mc[0] = 0.99f;  // wave 0: RANGE (>= 0.95)
        al[79] = NAN;   // wave 1: NONFINITE
        id<MTLBuffer> bxy = make_shared_buf(dev, xy, (size_t)B * (N + 1u) * 8u);
        id<MTLBuffer> bal = make_shared_buf(dev, al, sizeof al);
        id<MTLBuffer> bmc = make_shared_buf(dev, mc, sizeof mc);
        id<MTLBuffer> bg = make_shared_buf(dev, NULL, (size_t)B * (N + 1u) * 4u);
        id<MTLBuffer> bcp = make_shared_buf(dev, NULL, (size_t)B * N * 4u);
        id<MTLBuffer> bco = make_shared_buf(dev, NULL, (size_t)B * 32u);
        bm_aero_panel2d_params pp = bm_aero_panel2d_params_default(
            B, N, BM_AERO_COMP_PRANDTL_GLAUERT);
        CHECK(bm_gpu_aero_panel2d_f32(g_gpu, wrap_buf(bxy, 0), wrap_buf(bal, 0),
                                      wrap_buf(bmc, 0), wrap_buf(bg, 0), nb,
                                      wrap_buf(bcp, 0), wrap_buf(bco, 0), &pp,
                                      NULL) == BM_ERR_NONFINITE);
        CHECK(bm_gpu_aero_panel2d_f32(g_het, wrap_buf(bxy, 0), wrap_buf(bal, 0),
                                      wrap_buf(bmc, 0), wrap_buf(bg, 0), nb,
                                      wrap_buf(bcp, 0), wrap_buf(bco, 0), &pp,
                                      NULL) == BM_ERR_NONFINITE);
        free(xy);
    }

    // 5. Lifting-Line M=32 (SRAM TG=64) & M=96 (L2 persistent TG=128) NONFINITE > RANGE
    const uint32_t ll_tiers[2] = {32u, 96u};
    for (int t = 0; t < 2; t++) {
        const uint32_t B = (t == 0) ? 16u : 80u, M = ll_tiers[t];
        float *ch = (float *)malloc((size_t)B * M * 4u);
        float *tw = (float *)malloc((size_t)B * M * 4u);
        float *cfg = (float *)malloc((size_t)B * 32u);
        for (uint32_t b = 0u; b < B; b++) {
            build_ll_wing(M, 1.2, 1, 0.0, ch + (size_t)b * M, tw + (size_t)b * M);
            cfg[b * 8u + 0u] = 10.0f; cfg[b * 8u + 1u] = 50.0f;
            cfg[b * 8u + 2u] = 0.08f; cfg[b * 8u + 3u] = (float)(2.0 * T_PI);
            cfg[b * 8u + 4u] = 0.0f;  cfg[b * 8u + 5u] = 0.0f;
            cfg[b * 8u + 6u] = 0.01f; cfg[b * 8u + 7u] = 0.0f;
        }
        float pa[4] = {-0.2f, 0.0f, 0.2f, 0.4f};
        float pcl[4] = {-1.2f, 0.0f, 1.2f, 1.4f};
        float pcd[4] = {0.01f, -0.05f, 0.02f, 0.05f}; // polar RANGE
        ch[(size_t)B * M - 1u] = NAN;                 // last lane NaN
        id<MTLBuffer> bch = make_shared_buf(dev, ch, (size_t)B * M * 4u);
        id<MTLBuffer> btw = make_shared_buf(dev, tw, (size_t)B * M * 4u);
        id<MTLBuffer> bcf = make_shared_buf(dev, cfg, (size_t)B * 32u);
        id<MTLBuffer> bpa = make_shared_buf(dev, pa, sizeof pa);
        id<MTLBuffer> bpcl = make_shared_buf(dev, pcl, sizeof pcl);
        id<MTLBuffer> bpcd = make_shared_buf(dev, pcd, sizeof pcd);
        id<MTLBuffer> bg = make_shared_buf(dev, NULL, (size_t)B * M * 4u);
        id<MTLBuffer> bwo = make_shared_buf(dev, NULL, (size_t)B * 32u);

        bm_aero_ll_params lp = bm_aero_ll_params_default(B, M);
        lp.n_polar = 4u;
        CHECK(bm_gpu_aero_lifting_line_f32(
                  g_gpu, wrap_buf(bch, 0), wrap_buf(btw, 0), wrap_buf(bcf, 0),
                  wrap_buf(bpa, 0), wrap_buf(bpcl, 0), wrap_buf(bpcd, 0),
                  wrap_buf(bg, 0), nb, nb, nb, wrap_buf(bwo, 0), &lp,
                  NULL) == BM_ERR_NONFINITE);
        CHECK(bm_gpu_aero_lifting_line_f32(
                  g_het, wrap_buf(bch, 0), wrap_buf(btw, 0), wrap_buf(bcf, 0),
                  wrap_buf(bpa, 0), wrap_buf(bpcl, 0), wrap_buf(bpcd, 0),
                  wrap_buf(bg, 0), nb, nb, nb, wrap_buf(bwo, 0), &lp,
                  NULL) == BM_ERR_NONFINITE);

        // Analytic cross-batch: batch 0 span <= 0 (RANGE) + last batch twist = NaN
        lp.n_polar = 0u;
        ((float *)bch.contents)[(size_t)B * M - 1u] = 1.0f;
        ((float *)bcf.contents)[0] = -1.0f;
        ((float *)btw.contents)[(size_t)B * M - 1u] = NAN;
        CHECK(bm_gpu_aero_lifting_line_f32(
                  g_gpu, wrap_buf(bch, 0), wrap_buf(btw, 0), wrap_buf(bcf, 0),
                  nb, nb, nb, wrap_buf(bg, 0), nb, nb, nb, wrap_buf(bwo, 0),
                  &lp, NULL) == BM_ERR_NONFINITE);
        CHECK(bm_gpu_aero_lifting_line_f32(
                  g_het, wrap_buf(bch, 0), wrap_buf(btw, 0), wrap_buf(bcf, 0),
                  nb, nb, nb, wrap_buf(bg, 0), nb, nb, nb, wrap_buf(bwo, 0),
                  &lp, NULL) == BM_ERR_NONFINITE);
        free(ch); free(tw); free(cfg);
    }

    // 6. BEMT multi-TG (Nr = 96, TG = 128): blade RANGE + op NaN & cross-batch RANGE + Inf
    {
        const uint32_t B = 16u, Nr = 96u;
        float bl[96 * 8], op[16 * 4];
        build_bemt_ideal_turbine(Nr, 3u, 0.2, 5.0, 7.0, 0.01, bl);
        for (uint32_t b = 0u; b < B; b++) {
            op[b * 4u + 0u] = 10.0f;
            op[b * 4u + 1u] = 14.0f;
            op[b * 4u + 2u] = 0.0f;
            op[b * 4u + 3u] = 1.225f;
        }
        id<MTLBuffer> bbl = make_shared_buf(dev, bl, sizeof bl);
        id<MTLBuffer> bop = make_shared_buf(dev, op, sizeof op);
        id<MTLBuffer> bph = make_shared_buf(dev, NULL, (size_t)B * Nr * 4u);
        id<MTLBuffer> bpf = make_shared_buf(dev, NULL, (size_t)B * 32u);
        bm_aero_bemt_params bp = bm_aero_bemt_params_default(
            B, Nr, 3u, BM_AERO_BEMT_TURBINE, 0.2f, 5.0f);

        ((float *)bbl.contents)[2] = -0.1f;         // blade chord <= 0 (RANGE)
        ((float *)bop.contents)[(B - 1u) * 4u] = NAN;
        CHECK(bm_gpu_aero_bemt_f32(g_gpu, wrap_buf(bbl, 0), nb, wrap_buf(bop, 0),
                                   wrap_buf(bph, 0), nb, nb, nb, nb,
                                   wrap_buf(bpf, 0), &bp, NULL) == BM_ERR_NONFINITE);
        CHECK(bm_gpu_aero_bemt_f32(g_het, wrap_buf(bbl, 0), nb, wrap_buf(bop, 0),
                                   wrap_buf(bph, 0), nb, nb, nb, nb,
                                   wrap_buf(bpf, 0), &bp, NULL) == BM_ERR_NONFINITE);

        memcpy(bbl.contents, bl, sizeof bl);
        memcpy(bop.contents, op, sizeof op);
        ((float *)bop.contents)[1] = -5.0f;               // batch 0 omega <= 0 (RANGE)
        ((float *)bop.contents)[(B - 1u) * 4u + 3u] = INFINITY;
        CHECK(bm_gpu_aero_bemt_f32(g_gpu, wrap_buf(bbl, 0), nb, wrap_buf(bop, 0),
                                   wrap_buf(bph, 0), nb, nb, nb, nb,
                                   wrap_buf(bpf, 0), &bp, NULL) == BM_ERR_NONFINITE);
        CHECK(bm_gpu_aero_bemt_f32(g_het, wrap_buf(bbl, 0), nb, wrap_buf(bop, 0),
                                   wrap_buf(bph, 0), nb, nb, nb, nb,
                                   wrap_buf(bpf, 0), &bp, NULL) == BM_ERR_NONFINITE);
    }
}

// AUTO must reach the CPU arm on the shapes below each cut and must leave the
// existing GPU and HETERO arms alone above it. Both engines report gpu_ns, which
// stays 0.0 when no command buffer ran, so the route is asserted on that rather
// than on wall time. On every CPU route the output must be bit-identical to the
// explicit CPU engine: same function, same input, nothing in between.
//
// The "above" shapes are chosen to sit exactly on each pillar's HETERO batch
// threshold, because that guard is the part most likely to be broken by a later
// edit: a CPU arm that reaches past it turns a 2.5x HETERO win into a loss.
static void test_hw_auto_routes(id<MTLDevice> dev, bm_gpu_aero *g_auto,
                                bm_gpu_aero *g_cpu)
{
    printf("[aero_hw] AUTO route: CPU arm below the cut, GPU/HETERO above...\n");
    bm_aero_buf nb = {NULL, 0u};

    // 1. BL: CPU while batch <= 64 and (n_stations <= 1024 or batch <= 16).
    //    (2,16) and (64,16) are CPU; (256,32) is HETERO; (128,16) is over the
    //    batch bound; (128,2048) is over both terms.
    for (int tag = 0; tag < 4; tag++) {
        const int cpu_row = (tag < 2);
        const uint32_t B = tag == 0 ? 2u : (tag == 1 ? 64u : (tag == 2 ? 256u : 128u));
        const uint32_t S = tag == 0 ? 16u : (tag == 1 ? 16u : (tag == 2 ? 32u : 2048u));
        const size_t sz = (size_t)B * S * 4u;
        float *sa = (float *)malloc(sz), *ue = (float *)malloc(sz);
        float *re = (float *)malloc(B * 4u);
        for (uint32_t b = 0u; b < B; b++) {
            build_bl_profile(S, 0.01 * (double)(b % 40u), sa + b * S,
                             ue + b * S);
            re[b] = 1.0e5f * powf(1.05f, (float)b);
        }
        id<MTLBuffer> bsa = make_shared_buf(dev, sa, sz);
        id<MTLBuffer> bue = make_shared_buf(dev, ue, sz);
        id<MTLBuffer> bre = make_shared_buf(dev, re, B * 4u);
        id<MTLBuffer> bth = make_shared_buf(dev, NULL, sz);
        id<MTLBuffer> bh = make_shared_buf(dev, NULL, sz);
        id<MTLBuffer> bcf = make_shared_buf(dev, NULL, sz);
        id<MTLBuffer> bsm = make_shared_buf(dev, NULL, B * 32u);
        id<MTLBuffer> cth = make_shared_buf(dev, NULL, sz);
        id<MTLBuffer> ch = make_shared_buf(dev, NULL, sz);
        id<MTLBuffer> ccf = make_shared_buf(dev, NULL, sz);
        id<MTLBuffer> csm = make_shared_buf(dev, NULL, B * 32u);
        bm_aero_bl_params bp = bm_aero_bl_params_default(B, S);
        bm_aero_info ia;
        memset(&ia, 0, sizeof ia);
        CHECK(bm_gpu_aero_bl_f32(g_auto, wrap_buf(bsa, 0), wrap_buf(bue, 0),
                                 wrap_buf(bre, 0), wrap_buf(bth, 0),
                                 wrap_buf(bh, 0), wrap_buf(bcf, 0),
                                 wrap_buf(bsm, 0), &bp, &ia) == BM_OK);
        if (cpu_row) {
            CHECK(bm_gpu_aero_bl_f32(g_cpu, wrap_buf(bsa, 0), wrap_buf(bue, 0),
                                     wrap_buf(bre, 0), wrap_buf(cth, 0),
                                     wrap_buf(ch, 0), wrap_buf(ccf, 0),
                                     wrap_buf(csm, 0), &bp, NULL) == BM_OK);
            CHECK(ia.gpu_ns == 0.0 && ia.gpu_items == 0u && ia.cpu_items == B);
            CHECK(memcmp(bth.contents, cth.contents, sz) == 0);
            CHECK(memcmp(bh.contents, ch.contents, sz) == 0);
            CHECK(memcmp(bcf.contents, ccf.contents, sz) == 0);
        } else {
            CHECK(ia.gpu_ns > 0.0);
        }
        free(sa); free(ue); free(re);
    }

    // 2. Panel2D: CPU below batch 16 while n_panels <= 32 or batch*n <= 32768.
    //    (1,16) and (8,24) are CPU; (16,128) is HETERO.
    for (int tag = 0; tag < 3; tag++) {
        const int cpu_row = (tag < 2);
        const uint32_t B = tag == 0 ? 1u : (tag == 1 ? 8u : 16u);
        const uint32_t N = tag == 0 ? 16u : (tag == 1 ? 24u : 128u);
        const size_t gsz = (size_t)B * (N + 1u) * 8u;
        float *xy = (float *)malloc(gsz);
        float *al = (float *)malloc(B * 4u), *mc = (float *)malloc(B * 4u);
        for (uint32_t b = 0u; b < B; b++) {
            build_naca4_airfoil(N, 0.01 * (double)(b % 3u), 0.4,
                                0.10 + 0.01 * (double)(b % 3u),
                                xy + (size_t)b * (N + 1u) * 2u);
            al[b] = -0.02f + 0.001f * (float)b;
            mc[b] = 0.25f + 0.002f * (float)b;
        }
        id<MTLBuffer> bxy = make_shared_buf(dev, xy, gsz);
        id<MTLBuffer> bal = make_shared_buf(dev, al, B * 4u);
        id<MTLBuffer> bmc = make_shared_buf(dev, mc, B * 4u);
        id<MTLBuffer> bg = make_shared_buf(dev, NULL, (size_t)B * (N + 1u) * 4u);
        id<MTLBuffer> bv = make_shared_buf(dev, NULL, (size_t)B * N * 4u);
        id<MTLBuffer> bcp = make_shared_buf(dev, NULL, (size_t)B * N * 4u);
        id<MTLBuffer> bco = make_shared_buf(dev, NULL, B * 32u);
        id<MTLBuffer> cg = make_shared_buf(dev, NULL, (size_t)B * (N + 1u) * 4u);
        id<MTLBuffer> cv = make_shared_buf(dev, NULL, (size_t)B * N * 4u);
        id<MTLBuffer> ccp = make_shared_buf(dev, NULL, (size_t)B * N * 4u);
        id<MTLBuffer> cco = make_shared_buf(dev, NULL, B * 32u);
        bm_aero_panel2d_params pp =
            bm_aero_panel2d_params_default(B, N, BM_AERO_COMP_PRANDTL_GLAUERT);
        bm_aero_info ia;
        memset(&ia, 0, sizeof ia);
        CHECK(bm_gpu_aero_panel2d_f32(g_auto, wrap_buf(bxy, 0), wrap_buf(bal, 0),
                                      wrap_buf(bmc, 0), wrap_buf(bg, 0),
                                      wrap_buf(bv, 0), wrap_buf(bcp, 0),
                                      wrap_buf(bco, 0), &pp, &ia) == BM_OK);
        if (cpu_row) {
            CHECK(bm_gpu_aero_panel2d_f32(
                      g_cpu, wrap_buf(bxy, 0), wrap_buf(bal, 0),
                      wrap_buf(bmc, 0), wrap_buf(cg, 0), wrap_buf(cv, 0),
                      wrap_buf(ccp, 0), wrap_buf(cco, 0), &pp, NULL) == BM_OK);
            CHECK(ia.gpu_ns == 0.0 && ia.gpu_items == 0u && ia.cpu_items == B);
            CHECK(memcmp(bg.contents, cg.contents,
                         (size_t)B * (N + 1u) * 4u) == 0);
            CHECK(memcmp(bcp.contents, ccp.contents, (size_t)B * N * 4u) == 0);
            CHECK(memcmp(bco.contents, cco.contents, B * 32u) == 0);
        } else {
            CHECK(ia.gpu_ns > 0.0);
        }
        free(xy); free(al); free(mc);
    }

    // 3. Lifting line: CPU below batch 32 (the HETERO threshold), and then only
    //    while batch*n_stations <= 1048576. (4,4) is CPU; (32,16) is HETERO.
    //    Small buffers on purpose: this boundary is the batch guard, not size.
    for (int tag = 0; tag < 2; tag++) {
        const int cpu_row = (tag == 0);
        const uint32_t B = tag == 0 ? 4u : 32u, M = tag == 0 ? 4u : 16u;
        const size_t sz = (size_t)B * M * 4u;
        float *ch = (float *)malloc(sz), *tw = (float *)malloc(sz);
        float *cfg = (float *)malloc(B * 32u);
        for (uint32_t b = 0u; b < B; b++) {
            build_ll_wing(M, 1.0, 1, 0.0, ch + b * M, tw + b * M);
            cfg[b * 8u + 0u] = 10.0f;
            cfg[b * 8u + 1u] = 30.0f + 0.01f * (float)b;
            cfg[b * 8u + 2u] = -0.02f + 0.0005f * (float)b;
            cfg[b * 8u + 3u] = 6.0f;
            cfg[b * 8u + 4u] = -0.05f;
            cfg[b * 8u + 5u] = 1.2f;
            cfg[b * 8u + 6u] = 0.008f;
            cfg[b * 8u + 7u] = 0.02f;
        }
        id<MTLBuffer> bch = make_shared_buf(dev, ch, sz);
        id<MTLBuffer> btw = make_shared_buf(dev, tw, sz);
        id<MTLBuffer> bcfg = make_shared_buf(dev, cfg, B * 32u);
        id<MTLBuffer> bg = make_shared_buf(dev, NULL, sz);
        id<MTLBuffer> bwo = make_shared_buf(dev, NULL, B * 32u);
        id<MTLBuffer> cg = make_shared_buf(dev, NULL, sz);
        id<MTLBuffer> cwo = make_shared_buf(dev, NULL, B * 32u);
        bm_aero_ll_params lp = bm_aero_ll_params_default(B, M);
        bm_aero_info ia;
        memset(&ia, 0, sizeof ia);
        CHECK(bm_gpu_aero_lifting_line_f32(
                  g_auto, wrap_buf(bch, 0), wrap_buf(btw, 0), wrap_buf(bcfg, 0),
                  nb, nb, nb, wrap_buf(bg, 0), nb, nb, nb, wrap_buf(bwo, 0),
                  &lp, &ia) == BM_OK);
        if (cpu_row) {
            CHECK(bm_gpu_aero_lifting_line_f32(
                      g_cpu, wrap_buf(bch, 0), wrap_buf(btw, 0),
                      wrap_buf(bcfg, 0), nb, nb, nb, wrap_buf(cg, 0), nb, nb,
                      nb, wrap_buf(cwo, 0), &lp, NULL) == BM_OK);
            CHECK(ia.gpu_ns == 0.0 && ia.gpu_items == 0u && ia.cpu_items == B);
            CHECK(memcmp(bg.contents, cg.contents, sz) == 0);
            CHECK(memcmp(bwo.contents, cwo.contents, B * 32u) == 0);
        } else {
            CHECK(ia.gpu_ns > 0.0);
        }
        free(ch); free(tw); free(cfg);
    }

    // 4. BEMT: CPU below batch 256 while batch*n_stations <= 256. (1,4) and
    //    (1,256) are CPU; (256,8) is HETERO; (128,4) is over the work term,
    //    which is where it has to sit - at load 20 it loses on the CPU.
    for (int tag = 0; tag < 4; tag++) {
        const int cpu_row = (tag < 2);
        const uint32_t B = tag == 0 ? 1u : (tag == 1 ? 1u : (tag == 2 ? 256u : 128u));
        const uint32_t Nr = tag == 0 ? 4u : (tag == 1 ? 256u : (tag == 2 ? 8u : 4u));
        float *blade = (float *)malloc((size_t)Nr * 32u);
        float *opb = (float *)malloc(B * 16u);
        float ps[4] = {0.25f, 0.05f, 1.1f, 1.8f};
        build_bemt_ideal_turbine(Nr, 3u, 0.2, 5.0, 7.0, 0.01, blade);
        for (uint32_t b = 0u; b < B; b++) {
            opb[b * 4u + 0u] = 6.0f + 0.05f * (float)b;
            opb[b * 4u + 1u] = 10.0f + 0.05f * (float)b;
            opb[b * 4u + 2u] = -0.02f + 0.001f * (float)(b % 20u);
            opb[b * 4u + 3u] = 1.225f;
        }
        id<MTLBuffer> bbl = make_shared_buf(dev, blade, (size_t)Nr * 32u);
        id<MTLBuffer> bps = make_shared_buf(dev, ps, 16u);
        id<MTLBuffer> bop = make_shared_buf(dev, opb, B * 16u);
        id<MTLBuffer> bph = make_shared_buf(dev, NULL, (size_t)B * Nr * 4u);
        id<MTLBuffer> bpf = make_shared_buf(dev, NULL, B * 32u);
        id<MTLBuffer> cph = make_shared_buf(dev, NULL, (size_t)B * Nr * 4u);
        id<MTLBuffer> cpf = make_shared_buf(dev, NULL, B * 32u);
        bm_aero_bemt_params bp = bm_aero_bemt_params_default(
            B, Nr, 3u, BM_AERO_BEMT_TURBINE, 0.2f, 5.0f);
        bm_aero_info ia;
        memset(&ia, 0, sizeof ia);
        CHECK(bm_gpu_aero_bemt_f32(g_auto, wrap_buf(bbl, 0), wrap_buf(bps, 0),
                                   wrap_buf(bop, 0), wrap_buf(bph, 0), nb, nb,
                                   nb, nb, wrap_buf(bpf, 0), &bp, &ia) == BM_OK);
        if (cpu_row) {
            CHECK(bm_gpu_aero_bemt_f32(g_cpu, wrap_buf(bbl, 0), wrap_buf(bps, 0),
                                       wrap_buf(bop, 0), wrap_buf(cph, 0), nb,
                                       nb, nb, nb, wrap_buf(cpf, 0), &bp,
                                       NULL) == BM_OK);
            CHECK(ia.gpu_ns == 0.0 && ia.gpu_items == 0u && ia.cpu_items == B);
            CHECK(memcmp(bph.contents, cph.contents, (size_t)B * Nr * 4u) == 0);
            CHECK(memcmp(bpf.contents, cpf.contents, B * 32u) == 0);
        } else {
            CHECK(ia.gpu_ns > 0.0);
        }
        free(blade); free(opb);
    }

    // 5. Flutter p-k: CPU below batch 64 while n_modes <= 16 or
    //    batch*n_modes^3 <= 1048576. (2,4) is CPU; (64,8) is HETERO; (48,32) is
    //    over the cubic work term.
    for (int tag = 0; tag < 3; tag++) {
        const int cpu_row = (tag == 0);
        const uint32_t B = tag == 0 ? 2u : (tag == 1 ? 64u : 48u);
        const uint32_t Nm = tag == 0 ? 4u : (tag == 1 ? 8u : 32u);
        const size_t msz = (size_t)B * Nm * Nm * 4u;
        float *M = (float *)calloc(msz / 4u, 4u);
        float *K = (float *)calloc(msz / 4u, 4u);
        float *Q1 = (float *)calloc(msz / 4u, 4u);
        float *Q2 = (float *)calloc(msz / 4u, 4u);
        float *Qc = (float *)calloc(msz / 4u, 4u);
        float *Qc1 = (float *)calloc(msz / 4u, 4u);
        float *fl = (float *)malloc(B * 16u);
        for (uint32_t b = 0u; b < B; b++) {
            for (uint32_t i = 0u; i < Nm; i++) {
                double om = T_PI * 2.0 * (1.0 + 0.5 * (double)i);
                size_t d = ((size_t)b * Nm + i) * Nm + i;
                M[d] = 1.0f;
                K[d] = (float)(om * om);
                Q1[d] = 0.10f;
                Q2[d] = 1.00f;
                Qc[d] = 0.50f;
                Qc1[d] = 0.05f;
            }
            fl[b * 4u + 0u] = 20.0f + 1.5f * (float)(b % 20u);
            fl[b * 4u + 1u] = 1.225f;
            fl[b * 4u + 2u] = 0.5f;
            fl[b * 4u + 3u] = 0.0f;
        }
        id<MTLBuffer> bM = make_shared_buf(dev, M, msz);
        id<MTLBuffer> bK = make_shared_buf(dev, K, msz);
        id<MTLBuffer> bQ1 = make_shared_buf(dev, Q1, msz);
        id<MTLBuffer> bQ2 = make_shared_buf(dev, Q2, msz);
        id<MTLBuffer> bQc = make_shared_buf(dev, Qc, msz);
        id<MTLBuffer> bQc1 = make_shared_buf(dev, Qc1, msz);
        id<MTLBuffer> bfl = make_shared_buf(dev, fl, B * 16u);
        id<MTLBuffer> bom = make_shared_buf(dev, NULL, (size_t)B * Nm * 4u);
        id<MTLBuffer> bdm = make_shared_buf(dev, NULL, (size_t)B * Nm * 4u);
        id<MTLBuffer> bfo = make_shared_buf(dev, NULL, B * 16u);
        id<MTLBuffer> com = make_shared_buf(dev, NULL, (size_t)B * Nm * 4u);
        id<MTLBuffer> cdm = make_shared_buf(dev, NULL, (size_t)B * Nm * 4u);
        id<MTLBuffer> cfo = make_shared_buf(dev, NULL, B * 16u);
        bm_aero_flutter_params fp = bm_aero_flutter_params_default(B, Nm);
        bm_aero_info ia;
        memset(&ia, 0, sizeof ia);
        CHECK(bm_gpu_aero_flutter_pk_f32(
                  g_auto, wrap_buf(bM, 0), nb, wrap_buf(bK, 0), nb,
                  wrap_buf(bQ1, 0), wrap_buf(bQ2, 0), wrap_buf(bQc, 0),
                  wrap_buf(bQc1, 0), wrap_buf(bfl, 0), wrap_buf(bom, 0),
                  wrap_buf(bdm, 0), nb, nb, wrap_buf(bfo, 0), &fp,
                  &ia) == BM_OK);
        if (cpu_row) {
            CHECK(bm_gpu_aero_flutter_pk_f32(
                      g_cpu, wrap_buf(bM, 0), nb, wrap_buf(bK, 0), nb,
                      wrap_buf(bQ1, 0), wrap_buf(bQ2, 0), wrap_buf(bQc, 0),
                      wrap_buf(bQc1, 0), wrap_buf(bfl, 0), wrap_buf(com, 0),
                      wrap_buf(cdm, 0), nb, nb, wrap_buf(cfo, 0), &fp,
                      NULL) == BM_OK);
            CHECK(ia.gpu_ns == 0.0 && ia.gpu_items == 0u && ia.cpu_items == B);
            CHECK(memcmp(bom.contents, com.contents,
                         (size_t)B * Nm * 4u) == 0);
            CHECK(memcmp(bdm.contents, cdm.contents,
                         (size_t)B * Nm * 4u) == 0);
            CHECK(memcmp(bfo.contents, cfo.contents, B * 16u) == 0);
        } else {
            CHECK(ia.gpu_ns > 0.0);
        }
        free(M); free(K); free(Q1); free(Q2); free(Qc); free(Qc1); free(fl);
    }
}

static void run_hw_tests(void)
{
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (dev == nil) {
            fprintf(stderr, "SKIP: no Metal device\n");
            exit(77);
        }
        id<MTLCommandQueue> q = [dev newCommandQueue];
        char msg[256] = {0};
        bm_gpu_aero *g_gpu = NULL, *g_het = NULL, *g_auto = NULL, *g_cpu = NULL;
        bm_status cr = bm_gpu_aero_create((__bridge void *)dev, (__bridge void *)q,
                                          BM_AERO_GPU, &g_gpu, msg, sizeof msg);
        if (cr != BM_OK) fprintf(stderr, "bm_gpu_aero_create GPU failed: %s\n", msg);
        CHECK(cr == BM_OK && g_gpu != NULL);
        CHECK(bm_gpu_aero_create((__bridge void *)dev, (__bridge void *)q,
                                 BM_AERO_HETERO, &g_het, msg, sizeof msg) == BM_OK);
        CHECK(bm_gpu_aero_create((__bridge void *)dev, (__bridge void *)q,
                                 BM_AERO_AUTO, &g_auto, msg, sizeof msg) == BM_OK);
        CHECK(bm_gpu_aero_create((__bridge void *)dev, (__bridge void *)q,
                                 BM_AERO_CPU, &g_cpu, msg, sizeof msg) == BM_OK);
        CHECK(g_het != NULL && g_auto != NULL && g_cpu != NULL);
        if (g_gpu && g_het && g_auto && g_cpu) {
            test_hw_parity(dev, g_gpu, g_het, g_auto, g_cpu);
            test_hw_auto_routes(dev, g_auto, g_cpu);
            test_hw_private_matrix(dev, q, g_gpu, g_het, g_auto, g_cpu);
            test_hw_single_cb_chain_and_canaries(dev, q, g_gpu);
            test_hw_hetero_splits_and_recal(dev, q);
            test_hw_tsan_stress(dev, g_het);
            test_hw_audit_hardening(dev, g_gpu, g_het);
        }
        bm_gpu_aero_free(g_gpu);
        bm_gpu_aero_free(g_het);
        bm_gpu_aero_free(g_auto);
        bm_gpu_aero_free(g_cpu);
    }
}

int main(int argc, char **argv)
{
    if (argc >= 2 && strcmp(argv[1], "hw") == 0) {
        run_hw_tests();
    } else {
        test_validation_and_overlaps();
        test_pillar1_vlm_cpu();
        test_pillar2_panel2d_cpu();
        test_pillar3_bl_cpu();
        test_pillar4_ll_cpu();
        test_pillar5_bemt_cpu();
        test_pillar6_flutter_cpu();
        test_cpu_tsan_stress();
        test_cpu_audit_hardening();
    }
    if (g_failures != 0) {
        fprintf(stderr, "test_aero FAILED (%d failures)\n", g_failures);
        return 1;
    }
    printf("test_aero PASSED\n");
    return 0;
}
