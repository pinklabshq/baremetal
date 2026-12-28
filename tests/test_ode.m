// SPDX-License-Identifier: Apache-2.0
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <baremetal/ode.h>
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int g_fails = 0;

#define CHECK(cond, ...)                                                       \
    do {                                                                       \
        if (!(cond)) {                                                         \
            fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__);               \
            fprintf(stderr, __VA_ARGS__);                                      \
            fprintf(stderr, "\n");                                             \
            g_fails++;                                                         \
            return 1;                                                          \
        }                                                                      \
    } while (0)

#define RUN(fn)                                                                \
    do {                                                                       \
        if (fn() != 0) {                                                       \
            fprintf(stderr, "  -> test %s failed\n", #fn);                     \
            return 1;                                                          \
        }                                                                      \
    } while (0)

static uint64_t rng_next(uint64_t *s)
{
    uint64_t x = *s;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *s = x;
    return x;
}

static float rng_u01(uint64_t *s)
{
    return (float)((rng_next(s) >> 40) * (1.0 / 16777216.0));
}

static float rng_sym(uint64_t *s, float scale)
{
    return (2.0f * rng_u01(s) - 1.0f) * scale;
}

static double rel_l2_f32_f64(const float *a, const double *b, size_t n)
{
    double num = 0.0, den = 0.0;
    for (size_t i = 0u; i < n; i++) {
        double d = (double)a[i] - b[i];
        num += d * d;
        den += b[i] * b[i];
    }
    if (den < 1e-30) return sqrt(num);
    return sqrt(num / den);
}

static double rel_l2_f32(const float *a, const float *b, size_t n)
{
    double num = 0.0, den = 0.0;
    for (size_t i = 0u; i < n; i++) {
        double d = (double)a[i] - (double)b[i];
        num += d * d;
        den += (double)b[i] * (double)b[i];
    }
    if (den < 1e-30) return sqrt(num);
    return sqrt(num / den);
}

static double max_abs_f32_f64(const float *a, const double *b, size_t n)
{
    double m = 0.0;
    for (size_t i = 0u; i < n; i++) {
        double d = fabs((double)a[i] - b[i]);
        if (d > m) m = d;
    }
    return m;
}

static double max_abs_f32(const float *a, const float *b, size_t n)
{
    double m = 0.0;
    for (size_t i = 0u; i < n; i++) {
        double d = fabs((double)a[i] - (double)b[i]);
        if (d > m) m = d;
    }
    return m;
}

// ---------------------------------------------------------------------------
// Independent Pure-Double Reference Solvers (All 4 Pillars)
// ---------------------------------------------------------------------------

static void ref_rk45_rhs(bm_ode_explicit_system sys, uint32_t D, uint32_t H,
                         double t, const double *y, const double p[4],
                         const float *w, double *dy)
{
    switch (sys) {
    case BM_ODE_SYS_HARMONIC: {
        uint32_t m = D >> 1;
        double w2 = p[0] * p[0], kc = p[1], d2 = 2.0 * p[2], dec = p[3];
        for (uint32_t j = 0u; j < m; j++) {
            double q = y[2u * j], v = y[2u * j + 1u], cpl = 0.0;
            if (kc != 0.0 && m > 1u) {
                if (j > 0u) cpl += y[2u * (j - 1u)] - q;
                if (j + 1u < m) cpl += y[2u * (j + 1u)] - q;
            }
            dy[2u * j] = v - dec * q;
            dy[2u * j + 1u] = -w2 * q - d2 * v + kc * cpl;
        }
        break;
    }
    case BM_ODE_SYS_KEPLER: {
        double mu = p[0], eps2 = p[1] * p[1], j2 = p[2], drag = p[3];
        if (D == 4u) {
            double x = y[0], yy = y[1], vx = y[2], vy = y[3];
            double r2 = x * x + yy * yy + eps2;
            double ir = 1.0 / sqrt(r2);
            double fac = -mu * ir * ir * ir;
            if (j2 != 0.0) fac *= (1.0 + 1.5 * j2 * ir * ir);
            dy[0] = vx;
            dy[1] = vy;
            dy[2] = fac * x - drag * vx;
            dy[3] = fac * yy - drag * vy;
        } else {
            double x = y[0], yy = y[1], z = y[2];
            double vx = y[3], vy = y[4], vz = y[5];
            double r2 = x * x + yy * yy + z * z + eps2;
            double ir = 1.0 / sqrt(r2);
            double fac = -mu * ir * ir * ir;
            double jxy = 1.0, jz = 1.0;
            if (j2 != 0.0) {
                double zr2 = (z * z) * ir * ir;
                double c = 1.5 * j2 * ir * ir;
                jxy = 1.0 + c * (1.0 - 5.0 * zr2);
                jz = 1.0 + c * (3.0 - 5.0 * zr2);
            }
            dy[0] = vx;
            dy[1] = vy;
            dy[2] = vz;
            dy[3] = fac * jxy * x - drag * vx;
            dy[4] = fac * jxy * yy - drag * vy;
            dy[5] = fac * jz * z - drag * vz;
        }
        break;
    }
    case BM_ODE_SYS_LORENZ: {
        double x = y[0], yy = y[1], z = y[2];
        dy[0] = p[0] * (yy - x);
        dy[1] = x * (p[1] - z) - yy;
        dy[2] = x * yy - p[2] * z + p[3];
        break;
    }
    case BM_ODE_SYS_FITZHUGH: {
        double v = y[0], ww = y[1];
        dy[0] = v - (v * v * v) / 3.0 - ww + p[3];
        dy[1] = (v + p[0] - p[1] * ww) / p[2];
        break;
    }
    case BM_ODE_SYS_LOTKA_VOLTERRA: {
        double x = y[0], yy = y[1];
        dy[0] = p[0] * x - p[1] * x * yy;
        dy[1] = p[3] * x * yy - p[2] * yy;
        break;
    }
    case BM_ODE_SYS_MLP_FLOW: {
        const float *w1 = w;
        const float *wt = w1 + (size_t)H * D;
        const float *b1 = wt + H;
        const float *w2 = b1 + H;
        const float *b2 = w2 + (size_t)D * H;
        double hact[BM_ODE_RK45_MAX_DIM];
        for (uint32_t j = 0u; j < H; j++) {
            double acc = (double)b1[j] + (double)wt[j] * t;
            for (uint32_t k = 0u; k < D; k++) {
                acc += (double)w1[(size_t)j * D + k] * y[k];
            }
            hact[j] = tanh(acc);
        }
        for (uint32_t i = 0u; i < D; i++) {
            double acc = (double)b2[i];
            for (uint32_t j = 0u; j < H; j++) {
                acc += (double)w2[(size_t)i * H + j] * hact[j];
            }
            dy[i] = acc;
        }
        break;
    }
    }
}

static void ref_rk45_dopri5_f64(const float *y0, const float *sp,
                                const float *mlp_w, double *y1_out,
                                const bm_ode_rk45_params *pr)
{
    static const double C[7] = {0.0, 0.2, 0.3, 0.8, 8.0 / 9.0, 1.0, 1.0};
    static const double A[7][6] = {
        {0, 0, 0, 0, 0, 0},
        {0.2, 0, 0, 0, 0, 0},
        {3.0 / 40.0, 9.0 / 40.0, 0, 0, 0, 0},
        {44.0 / 45.0, -56.0 / 15.0, 32.0 / 9.0, 0, 0, 0},
        {19372.0 / 6561.0, -25360.0 / 2187.0, 64448.0 / 6561.0, -212.0 / 729.0,
         0, 0},
        {9017.0 / 3168.0, -355.0 / 33.0, 46732.0 / 5247.0, 49.0 / 176.0,
         -5103.0 / 18656.0, 0},
        {35.0 / 384.0, 0.0, 500.0 / 1113.0, 125.0 / 192.0, -2187.0 / 6784.0,
         11.0 / 84.0},
    };
    static const double E[7] = {71.0 / 57600.0,    0.0,
                                -71.0 / 16695.0,   71.0 / 1920.0,
                                -17253.0 / 339200.0, 22.0 / 525.0,
                                -1.0 / 40.0};
    const uint32_t D = pr->dim;
    const int shared_p = (pr->flags & BM_ODE_FLAG_SHARED_PARAMS) != 0u;
    const double dir = (pr->t1 >= pr->t0) ? 1.0 : -1.0;
    const double rtol = 1e-11, atol = 1e-13;
    for (uint32_t b = 0u; b < pr->batch; b++) {
        double y[BM_ODE_RK45_MAX_DIM], yt[BM_ODE_RK45_MAX_DIM];
        double k[7][BM_ODE_RK45_MAX_DIM];
        double p[4] = {0, 0, 0, 0};
        if (pr->system != BM_ODE_SYS_MLP_FLOW) {
            const float *src = shared_p ? sp : (sp + (size_t)b * 4u);
            for (int i = 0; i < 4; i++) p[i] = (double)src[i];
        }
        for (uint32_t d = 0u; d < D; d++) y[d] = (double)y0[(size_t)b * D + d];
        double t = (double)pr->t0;
        double t1 = (double)pr->t1;
        double span = fabs(t1 - t);
        double h = fmin(span * 0.005, 0.05);
        if (h < 1e-9) h = span * 0.1;
        ref_rk45_rhs(pr->system, D, pr->mlp_hidden, t, y, p, mlp_w, k[0]);
        for (uint32_t it = 0u; it < 2000000u && dir * (t1 - t) > 0.0; it++) {
            double rem = dir * (t1 - t);
            int last = 0;
            double hs = h;
            if (hs >= rem) {
                hs = rem;
                last = 1;
            }
            double sh = dir * hs;
            for (int s = 1; s <= 6; s++) {
                for (uint32_t d = 0u; d < D; d++) {
                    double acc = y[d];
                    for (int j = 0; j < s; j++) {
                        if (A[s][j] != 0.0) acc += sh * A[s][j] * k[j][d];
                    }
                    yt[d] = acc;
                }
                ref_rk45_rhs(pr->system, D, pr->mlp_hidden, t + C[s] * sh, yt,
                             p, mlp_w, k[s]);
            }
            double err2 = 0.0;
            for (uint32_t d = 0u; d < D; d++) {
                double e = 0.0;
                for (int s = 0; s < 7; s++) e += E[s] * k[s][d];
                double sc = atol + rtol * fmax(fabs(y[d]), fabs(yt[d]));
                double r = (sh * e) / sc;
                err2 += r * r;
            }
            double err = sqrt(err2 / (double)D);
            if (err <= 1.0) {
                t = last ? t1 : (t + sh);
                for (uint32_t d = 0u; d < D; d++) {
                    y[d] = yt[d];
                    k[0][d] = k[6][d];
                }
                if (last) break;
                double fac = (err > 1e-16) ? (0.9 * pow(err, -0.2)) : 5.0;
                h *= fmin(5.0, fmax(0.2, fac));
            } else {
                double fac = 0.9 * pow(err, -0.25);
                h *= fmax(0.1, fmin(0.5, fac));
            }
        }
        for (uint32_t d = 0u; d < D; d++) y1_out[(size_t)b * D + d] = y[d];
    }
}

static void ref_stiff_rhs(bm_ode_stiff_system sys, uint32_t D, const double *y,
                          const double p[4], double *f)
{
    switch (sys) {
    case BM_ODE_STIFF_ROBERTSON: {
        double r1 = p[0] * y[0], r2 = p[1] * y[1] * y[1],
               r3 = p[2] * y[1] * y[2];
        f[0] = -r1 + r3;
        f[1] = r1 - r3 - r2;
        f[2] = r2;
        break;
    }
    case BM_ODE_STIFF_VANDERPOL:
        f[0] = y[1];
        f[1] = p[0] * ((1.0 - y[0] * y[0]) * y[1] - y[0]);
        break;
    case BM_ODE_STIFF_OREGONATOR:
        f[0] = p[0] * (y[1] - y[0] * y[1] + y[0] - p[2] * y[0] * y[0]);
        f[1] = (1.0 / p[0]) * (-y[1] - y[0] * y[1] + y[2]);
        f[2] = p[1] * (y[0] - y[2]);
        break;
    case BM_ODE_STIFF_CHAIN: {
        double ad = p[0], lam = p[1], bnl = p[2], frc = p[3];
        double inv_d = 1.0 / (double)D;
        double gmf = (D > 2u) ? (0.25 * ad * inv_d) : 0.0;
        double ysum = 0.0;
        if (gmf != 0.0) {
            for (uint32_t j = 0u; j < D; j++) ysum += y[j];
        }
        for (uint32_t i = 0u; i < D; i++) {
            double r = (double)(i + 1u) * inv_d;
            double di = lam * r * r;
            double lap = -2.0 * y[i];
            if (i > 0u) lap += y[i - 1u];
            if (i + 1u < D) lap += y[i + 1u];
            double val = -di * y[i] + ad * lap - gmf * ysum -
                         bnl * y[i] * y[i] * y[i];
            if (i == 0u) val += frc;
            f[i] = val;
        }
        break;
    }
    }
}

static void ref_stiff_jac(bm_ode_stiff_system sys, uint32_t D, const double *y,
                          const double p[4], double *J)
{
    memset(J, 0, (size_t)D * D * sizeof(double));
    switch (sys) {
    case BM_ODE_STIFF_ROBERTSON:
        J[0] = -p[0];
        J[1] = p[2] * y[2];
        J[2] = p[2] * y[1];
        J[3] = p[0];
        J[4] = -p[2] * y[2] - 2.0 * p[1] * y[1];
        J[5] = -p[2] * y[1];
        J[6] = 0.0;
        J[7] = 2.0 * p[1] * y[1];
        J[8] = 0.0;
        break;
    case BM_ODE_STIFF_VANDERPOL:
        J[0] = 0.0;
        J[1] = 1.0;
        J[2] = p[0] * (-2.0 * y[0] * y[1] - 1.0);
        J[3] = p[0] * (1.0 - y[0] * y[0]);
        break;
    case BM_ODE_STIFF_OREGONATOR:
        J[0] = p[0] * (1.0 - y[1] - 2.0 * p[2] * y[0]);
        J[1] = p[0] * (1.0 - y[0]);
        J[2] = 0.0;
        J[3] = -y[1] / p[0];
        J[4] = (-1.0 - y[0]) / p[0];
        J[5] = 1.0 / p[0];
        J[6] = p[1];
        J[7] = 0.0;
        J[8] = -p[1];
        break;
    case BM_ODE_STIFF_CHAIN: {
        double ad = p[0], lam = p[1], bnl = p[2];
        double inv_d = 1.0 / (double)D;
        double gmf = (D > 2u) ? (0.25 * ad * inv_d) : 0.0;
        for (uint32_t i = 0u; i < D; i++) {
            double r = (double)(i + 1u) * inv_d;
            double di = lam * r * r;
            for (uint32_t j = 0u; j < D; j++) J[i * D + j] = -gmf;
            J[i * D + i] += -di - 2.0 * ad - 3.0 * bnl * y[i] * y[i];
            if (i > 0u) J[i * D + (i - 1u)] += ad;
            if (i + 1u < D) J[i * D + (i + 1u)] += ad;
        }
        break;
    }
    }
}

static void ref_lu_solve_f64(uint32_t D, const double *A_in, const double *rhs,
                             double *x)
{
    double A[BM_ODE_STIFF_MAX_DIM * BM_ODE_STIFF_MAX_DIM];
    double b[BM_ODE_STIFF_MAX_DIM];
    uint32_t piv[BM_ODE_STIFF_MAX_DIM];
    memcpy(A, A_in, (size_t)D * D * sizeof(double));
    memcpy(b, rhs, (size_t)D * sizeof(double));
    for (uint32_t i = 0u; i < D; i++) piv[i] = i;
    for (uint32_t k = 0u; k < D; k++) {
        uint32_t p = k;
        double mx = fabs(A[k * D + k]);
        for (uint32_t i = k + 1u; i < D; i++) {
            double v = fabs(A[i * D + k]);
            if (v > mx) {
                mx = v;
                p = i;
            }
        }
        if (p != k) {
            for (uint32_t j = 0u; j < D; j++) {
                double t = A[k * D + j];
                A[k * D + j] = A[p * D + j];
                A[p * D + j] = t;
            }
            double tb = b[k];
            b[k] = b[p];
            b[p] = tb;
            uint32_t tp = piv[k];
            piv[k] = piv[p];
            piv[p] = tp;
        }
        double inv = 1.0 / A[k * D + k];
        for (uint32_t i = k + 1u; i < D; i++) {
            double f = A[i * D + k] * inv;
            A[i * D + k] = f;
            for (uint32_t j = k + 1u; j < D; j++) {
                A[i * D + j] -= f * A[k * D + j];
            }
            b[i] -= f * b[k];
        }
    }
    for (int i = (int)D - 1; i >= 0; i--) {
        double s = b[i];
        for (uint32_t j = (uint32_t)i + 1u; j < D; j++) {
            s -= A[(uint32_t)i * D + j] * x[j];
        }
        x[i] = s / A[(uint32_t)i * D + (uint32_t)i];
    }
}

static void ref_stiff_ros4_f64(const float *y0, const float *sp, double *y1_out,
                               const bm_ode_stiff_params *pr)
{
    static const double GAM = 0.5728160624821349;
    static const double A21 = 0.8728805505791732;
    static const double A31 = 1.9720830308888724;
    static const double A32 = 1.8033558460910550;
    static const double GC21 = -1.2707097969391163;
    static const double GC31 = 0.4461973096456187;
    static const double GC32 = 1.9706910157504160;
    static const double GC41 = -0.6689412265712331;
    static const double GC42 = -0.1675660883592675;
    static const double GC43 = -0.4644151073362930;
    static const double M[4] = {1.9774068847011890, 1.2256166485277937,
                                0.1509176638499386, 0.7923798986815752};
    static const double E[4] = {0.2177464135953893, 0.2419884699642180,
                                -0.1255971949000476, 0.7923798986815752};
    const uint32_t D = pr->dim;
    const int shared_p = (pr->flags & BM_ODE_FLAG_SHARED_PARAMS) != 0u;
    const double dir = (pr->t1 >= pr->t0) ? 1.0 : -1.0;
    const double rtol = 1e-10, atol = 1e-12;
    for (uint32_t b = 0u; b < pr->batch; b++) {
        double y[BM_ODE_STIFF_MAX_DIM], yn[BM_ODE_STIFF_MAX_DIM];
        double f0[BM_ODE_STIFF_MAX_DIM], f2[BM_ODE_STIFF_MAX_DIM],
            f3[BM_ODE_STIFF_MAX_DIM];
        double u1[BM_ODE_STIFF_MAX_DIM], u2[BM_ODE_STIFF_MAX_DIM],
            u3[BM_ODE_STIFF_MAX_DIM], u4[BM_ODE_STIFF_MAX_DIM];
        double rhs[BM_ODE_STIFF_MAX_DIM], yt[BM_ODE_STIFF_MAX_DIM];
        double J[BM_ODE_STIFF_MAX_DIM * BM_ODE_STIFF_MAX_DIM];
        double W[BM_ODE_STIFF_MAX_DIM * BM_ODE_STIFF_MAX_DIM];
        double p[4];
        const float *src = shared_p ? sp : (sp + (size_t)b * 4u);
        for (int i = 0; i < 4; i++) p[i] = (double)src[i];
        for (uint32_t d = 0u; d < D; d++) y[d] = (double)y0[(size_t)b * D + d];
        double t = (double)pr->t0, t1 = (double)pr->t1;
        double h = fmin(fabs(t1 - t) * 1e-4, 1e-3);
        if (h < 1e-8) h = fabs(t1 - t) * 1e-2;
        for (uint32_t it = 0u; it < 500000u && dir * (t1 - t) > 0.0; it++) {
            double rem = dir * (t1 - t);
            int last = 0;
            double hs = h;
            if (hs >= rem) {
                hs = rem;
                last = 1;
            }
            double sh = dir * hs;
            double gh = GAM * sh;
            ref_stiff_rhs(pr->system, D, y, p, f0);
            ref_stiff_jac(pr->system, D, y, p, J);
            for (uint32_t i = 0u; i < D; i++) {
                for (uint32_t j = 0u; j < D; j++) {
                    W[i * D + j] = (i == j ? 1.0 : 0.0) - gh * J[i * D + j];
                }
            }
            for (uint32_t i = 0u; i < D; i++) rhs[i] = gh * f0[i];
            ref_lu_solve_f64(D, W, rhs, u1);
            for (uint32_t i = 0u; i < D; i++) yt[i] = y[i] + A21 * u1[i];
            ref_stiff_rhs(pr->system, D, yt, p, f2);
            for (uint32_t i = 0u; i < D; i++) {
                rhs[i] = gh * f2[i] + GC21 * u1[i];
            }
            ref_lu_solve_f64(D, W, rhs, u2);
            for (uint32_t i = 0u; i < D; i++) {
                yt[i] = y[i] + A31 * u1[i] + A32 * u2[i];
            }
            ref_stiff_rhs(pr->system, D, yt, p, f3);
            for (uint32_t i = 0u; i < D; i++) {
                rhs[i] = gh * f3[i] + GC31 * u1[i] + GC32 * u2[i];
            }
            ref_lu_solve_f64(D, W, rhs, u3);
            for (uint32_t i = 0u; i < D; i++) {
                rhs[i] = gh * f3[i] + GC41 * u1[i] + GC42 * u2[i] +
                         GC43 * u3[i];
            }
            ref_lu_solve_f64(D, W, rhs, u4);
            double err2 = 0.0;
            for (uint32_t i = 0u; i < D; i++) {
                yn[i] = y[i] + M[0] * u1[i] + M[1] * u2[i] + M[2] * u3[i] +
                        M[3] * u4[i];
                double e = E[0] * u1[i] + E[1] * u2[i] + E[2] * u3[i] +
                           E[3] * u4[i];
                double sc = atol + rtol * fmax(fabs(y[i]), fabs(yn[i]));
                double r = e / sc;
                err2 += r * r;
            }
            double err = sqrt(err2 / (double)D);
            if (err <= 1.0) {
                t = last ? t1 : (t + sh);
                memcpy(y, yn, D * sizeof(double));
                if (last) break;
                double fac = (err > 1e-16) ? (0.9 * pow(err, -0.25)) : 5.0;
                h *= fmin(5.0, fmax(0.2, fac));
            } else {
                double fac = 0.9 * pow(err, -0.25);
                h *= fmax(0.1, fmin(0.5, fac));
            }
        }
        for (uint32_t d = 0u; d < D; d++) y1_out[(size_t)b * D + d] = y[d];
    }
}

static void ref_adjoint_fwd_f64(const double *z0, const double *target,
                                const double *w, double *z1_out,
                                double *loss_out,
                                const bm_ode_adjoint_params *pr)
{
    const uint32_t B = pr->batch, D = pr->dim, H = pr->hidden_dim;
    const double dt = ((double)pr->t1 - (double)pr->t0) / (double)pr->n_steps;
    const double *w1 = w;
    const double *wt = w1 + (size_t)H * D;
    const double *b1 = wt + H;
    const double *w2 = b1 + H;
    const double *b2 = w2 + (size_t)D * H;
    double loss = 0.0;
    double z[BM_ODE_ADJOINT_MAX_DIM], zt[BM_ODE_ADJOINT_MAX_DIM];
    double k1[BM_ODE_ADJOINT_MAX_DIM], k2[BM_ODE_ADJOINT_MAX_DIM],
        k3[BM_ODE_ADJOINT_MAX_DIM], k4[BM_ODE_ADJOINT_MAX_DIM];
    double hact[BM_ODE_ADJOINT_MAX_HIDDEN];
#define EVAL_MLP_F64(Z_IN, T_VAL, OUT)                                         \
    do {                                                                       \
        for (uint32_t j = 0u; j < H; j++) {                                    \
            double acc = b1[j] + wt[j] * (T_VAL);                              \
            for (uint32_t d = 0u; d < D; d++)                                  \
                acc += w1[(size_t)j * D + d] * (Z_IN)[d];                      \
            hact[j] = tanh(acc);                                               \
        }                                                                      \
        for (uint32_t d = 0u; d < D; d++) {                                    \
            double acc = b2[d];                                                \
            for (uint32_t j = 0u; j < H; j++)                                  \
                acc += w2[(size_t)d * H + j] * hact[j];                        \
            (OUT)[d] = acc;                                                    \
        }                                                                      \
    } while (0)
    for (uint32_t b = 0u; b < B; b++) {
        for (uint32_t d = 0u; d < D; d++) z[d] = z0[(size_t)b * D + d];
        for (uint32_t st = 0u; st < pr->n_steps; st++) {
            double t = (double)pr->t0 + (double)st * dt;
            if (pr->scheme == BM_ODE_ADJOINT_MIDPOINT) {
                EVAL_MLP_F64(z, t, k1);
                for (uint32_t d = 0u; d < D; d++) zt[d] = z[d] + 0.5 * dt * k1[d];
                EVAL_MLP_F64(zt, t + 0.5 * dt, k2);
                for (uint32_t d = 0u; d < D; d++) z[d] += dt * k2[d];
            } else {
                EVAL_MLP_F64(z, t, k1);
                for (uint32_t d = 0u; d < D; d++) zt[d] = z[d] + 0.5 * dt * k1[d];
                EVAL_MLP_F64(zt, t + 0.5 * dt, k2);
                for (uint32_t d = 0u; d < D; d++) zt[d] = z[d] + 0.5 * dt * k2[d];
                EVAL_MLP_F64(zt, t + 0.5 * dt, k3);
                for (uint32_t d = 0u; d < D; d++) zt[d] = z[d] + dt * k3[d];
                EVAL_MLP_F64(zt, t + dt, k4);
                for (uint32_t d = 0u; d < D; d++) {
                    z[d] += (dt / 6.0) * (k1[d] + 2.0 * k2[d] + 2.0 * k3[d] + k4[d]);
                }
            }
        }
        for (uint32_t d = 0u; d < D; d++) {
            if (z1_out != NULL) z1_out[(size_t)b * D + d] = z[d];
            double diff = z[d] - target[(size_t)b * D + d];
            loss += 0.5 * diff * diff;
        }
    }
#undef EVAL_MLP_F64
    *loss_out = loss / ((double)B * (double)D);
}

static void ref_philox_normals4_f64(uint32_t c0, uint32_t c1, uint32_t tag,
                                    uint32_t k0, uint32_t k1, double out[4])
{
    uint32_t c2 = tag, c3 = 0u;
    for (int s = 0; s < 10; s++) {
        uint64_t p0 = (uint64_t)0xD2511F53u * (uint64_t)c0;
        uint64_t p1 = (uint64_t)0xCD9E8D57u * (uint64_t)c2;
        uint32_t n0 = (uint32_t)(p1 >> 32) ^ c1 ^ k0;
        uint32_t n1 = (uint32_t)p1;
        uint32_t n2 = (uint32_t)(p0 >> 32) ^ c3 ^ k1;
        uint32_t n3 = (uint32_t)p0;
        c0 = n0;
        c1 = n1;
        c2 = n2;
        c3 = n3;
        k0 += 0x9E3779B9u;
        k1 += 0xBB67AE85u;
    }
    const double two_pi = 6.28318530717958647692;
    double u0 = (double)(c0 >> 9) * (1.0 / 8388608.0) + (1.0 / 16777216.0);
    double u1 = (double)(c1 >> 9) * (1.0 / 8388608.0) + (1.0 / 16777216.0);
    double u2 = (double)(c2 >> 9) * (1.0 / 8388608.0) + (1.0 / 16777216.0);
    double u3 = (double)(c3 >> 9) * (1.0 / 8388608.0) + (1.0 / 16777216.0);
    double r0 = sqrt(-2.0 * log(u0));
    double r1 = sqrt(-2.0 * log(u2));
    out[0] = r0 * cos(two_pi * u1);
    out[1] = r0 * sin(two_pi * u1);
    out[2] = r1 * cos(two_pi * u3);
    out[3] = r1 * sin(two_pi * u3);
}

static void ref_sde_step_f64(bm_ode_sde_system sys, bm_ode_sde_scheme sch,
                             uint32_t D, double t, double dt, double sdt,
                             const double p[4], double *x, const double *z)
{
    double xp_arr[BM_ODE_SDE_MAX_DIM];
    memcpy(xp_arr, x, D * sizeof(double));
    double inv_d = 1.0 / (double)D;
    switch (sys) {
    case BM_ODE_SDE_GBM: {
        double mu = p[0], sig = p[1], kc = p[2], hs2 = 0.5 * sig * sig;
        double mx = 0.0;
        for (uint32_t d = 0u; d < D; d++) mx += xp_arr[d];
        mx *= inv_d;
        for (uint32_t d = 0u; d < D; d++) {
            double xi = xp_arr[d], dw = sdt * z[d];
            double dr = mu * xi + kc * (mx - xi);
            double xn = xi + dr * dt + sig * xi * dw;
            if (sch == BM_ODE_SDE_MILSTEIN) xn += hs2 * xi * (dw * dw - dt);
            x[d] = xn;
        }
        break;
    }
    case BM_ODE_SDE_OU: {
        double th = p[0], mb = p[1], sig = p[2], kc = p[3];
        for (uint32_t d = 0u; d < D; d++) {
            double xi = xp_arr[d];
            double cpl = (kc != 0.0) ? (xp_arr[(d + 1u) % D] - xi) : 0.0;
            double dr = th * (mb - xi) + kc * cpl;
            x[d] = xi + dr * dt + sig * sdt * z[d];
        }
        break;
    }
    case BM_ODE_SDE_CIR: {
        double kap = p[0], th = p[1], sig = p[2], kc = p[3], qs2 = 0.25 * sig * sig;
        double mx = 0.0;
        for (uint32_t d = 0u; d < D; d++) mx += fmax(xp_arr[d], 0.0);
        mx *= inv_d;
        for (uint32_t d = 0u; d < D; d++) {
            double xp = fmax(xp_arr[d], 0.0), dw = sdt * z[d];
            double dr = kap * (th - xp) + kc * (mx - xp);
            double xn = xp_arr[d] + dr * dt + sig * sqrt(xp) * dw;
            if (sch == BM_ODE_SDE_MILSTEIN) xn += qs2 * (dw * dw - dt);
            x[d] = fmax(xn, 0.0);
        }
        break;
    }
    case BM_ODE_SDE_LANGEVIN: {
        double a2 = p[0] * p[0], inv_g = 1.0 / p[1], sig = p[2], kc = p[3];
        for (uint32_t d = 0u; d < D; d++) {
            double xi = xp_arr[d], cpl = 0.0;
            if (kc != 0.0 && D > 1u) {
                cpl = xp_arr[(d + 1u) % D] + xp_arr[(d + D - 1u) % D] - 2.0 * xi;
            }
            double dr = -inv_g * xi * (xi * xi - a2) + kc * cpl;
            x[d] = xi + dr * dt + sig * sdt * z[d];
        }
        break;
    }
    case BM_ODE_SDE_FLOW_SDE: {
        double bmin = p[0], bmax = p[1], mt = p[2], st = p[3];
        double sr = fmin(1.0, fmax(0.0, 1.0 - t));
        double beta = bmin + (bmax - bmin) * sr;
        double intb = bmin * sr + 0.5 * (bmax - bmin) * sr * sr;
        double abar = exp(-intb);
        double vt = fmax(abar * st * st + (1.0 - abar), 1e-4);
        double m = sqrt(abar) * mt;
        double gs = sqrt(beta) * sdt;
        for (uint32_t d = 0u; d < D; d++) {
            double xi = xp_arr[d];
            double sc = -(xi - m) / vt;
            double dr = 0.5 * beta * xi + beta * sc;
            x[d] = xi + dr * dt + gs * z[d];
        }
        break;
    }
    }
}

static void ref_sde_f64(const float *x0, const float *sp, double *x_out,
                        double *mean_out, double *cov_out,
                        const bm_ode_sde_params *pr)
{
    const uint32_t D = pr->dim, N = pr->n_steps;
    const int anti = (pr->flags & BM_ODE_FLAG_ANTITHETIC) != 0u;
    const uint32_t ng = anti ? (pr->n_paths >> 1) : pr->n_paths;
    const double dt = ((double)pr->t1 - (double)pr->t0) / (double)N;
    const double sdt = sqrt(dt);
    const uint32_t k0 = (uint32_t)pr->seed, k1 = (uint32_t)(pr->seed >> 32);
    const uint32_t nch = (D + 3u) >> 2;
    double p[4];
    for (int i = 0; i < 4; i++) p[i] = (double)sp[i];
    double sdx[BM_ODE_SDE_MAX_DIM] = {0};
    double sdxdx[BM_ODE_SDE_MAX_DIM * BM_ODE_SDE_MAX_DIM] = {0};
    for (uint32_t g = 0u; g < ng; g++) {
        double xp[BM_ODE_SDE_MAX_DIM], xm[BM_ODE_SDE_MAX_DIM];
        double zp[BM_ODE_SDE_MAX_DIM], zm[BM_ODE_SDE_MAX_DIM];
        for (uint32_t d = 0u; d < D; d++) xp[d] = xm[d] = (double)x0[d];
        for (uint32_t st = 0u; st < N; st++) {
            double t = (double)pr->t0 + (double)st * dt;
            for (uint32_t ch = 0u; ch < nch; ch++) {
                double n4[4];
                ref_philox_normals4_f64(g, st, ch, k0, k1, n4);
                for (uint32_t r = 0u; r < 4u && ch * 4u + r < D; r++) {
                    zp[ch * 4u + r] = n4[r];
                    zm[ch * 4u + r] = -n4[r];
                }
            }
            ref_sde_step_f64(pr->system, pr->scheme, D, t, dt, sdt, p, xp, zp);
            if (anti) {
                ref_sde_step_f64(pr->system, pr->scheme, D, t, dt, sdt, p, xm,
                                 zm);
            }
        }
        uint32_t pid0 = anti ? (g * 2u) : g;
        double dxp[BM_ODE_SDE_MAX_DIM];
        for (uint32_t d = 0u; d < D; d++) {
            if (x_out != NULL) x_out[(size_t)pid0 * D + d] = xp[d];
            dxp[d] = xp[d] - (double)x0[d];
            sdx[d] += dxp[d];
        }
        for (uint32_t a = 0u; a < D; a++) {
            for (uint32_t b = 0u; b < D; b++) sdxdx[a * D + b] += dxp[a] * dxp[b];
        }
        if (anti) {
            uint32_t pid1 = pid0 + 1u;
            double dxm[BM_ODE_SDE_MAX_DIM];
            for (uint32_t d = 0u; d < D; d++) {
                if (x_out != NULL) x_out[(size_t)pid1 * D + d] = xm[d];
                dxm[d] = xm[d] - (double)x0[d];
                sdx[d] += dxm[d];
            }
            for (uint32_t a = 0u; a < D; a++) {
                for (uint32_t b = 0u; b < D; b++) {
                    sdxdx[a * D + b] += dxm[a] * dxm[b];
                }
            }
        }
    }
    double inv_n = 1.0 / (double)pr->n_paths;
    double mdx[BM_ODE_SDE_MAX_DIM];
    for (uint32_t d = 0u; d < D; d++) {
        mdx[d] = sdx[d] * inv_n;
        mean_out[d] = (double)x0[d] + mdx[d];
    }
    if (cov_out != NULL) {
        for (uint32_t a = 0u; a < D; a++) {
            for (uint32_t b = 0u; b < D; b++) {
                double cv = sdxdx[a * D + b] * inv_n - mdx[a] * mdx[b];
                if (a == b && cv < 0.0) cv = 0.0;
                cov_out[a * D + b] = cv;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Non-HW CPU Tests
// ---------------------------------------------------------------------------

static int test_validators_and_guards(void)
{
    CHECK(bm_ode_mlp_weight_count(0u, 8u) == 0u, "zero dim mlp");
    CHECK(bm_ode_mlp_weight_count(8u, 0u) == 0u, "zero hidden mlp");
    CHECK(bm_ode_mlp_weight_count(64u, 64u) == 2u * 64u * 64u + 192u,
          "64x64 mlp count");
    CHECK(bm_ode_rk45_params_check(NULL) == BM_ERR_ARG, "rk45 NULL");
    CHECK(bm_ode_stiff_params_check(NULL) == BM_ERR_ARG, "stiff NULL");
    CHECK(bm_ode_adjoint_params_check(NULL) == BM_ERR_ARG, "adj NULL");
    CHECK(bm_ode_sde_params_check(NULL) == BM_ERR_ARG, "sde NULL");

    bm_ode_rk45_params rp = {
        .batch = 8u, .dim = 4u, .method = BM_ODE_RK45_DOPRI5,
        .system = BM_ODE_SYS_KEPLER, .max_steps = 1000u,
        .t0 = 0.0f, .t1 = 1.0f, .h_init = 0.0f,
        .h_min = 1e-6f, .h_max = 0.5f, .rtol = 1e-5f, .atol = 1e-7f,
    };
    CHECK(bm_ode_rk45_params_check(&rp) == BM_OK, "valid rk45");
    bm_ode_rk45_params bad = rp;
    bad.batch = 0u;
    CHECK(bm_ode_rk45_params_check(&bad) == BM_ERR_RANGE, "batch 0");
    bad = rp;
    bad.dim = 5u;
    CHECK(bm_ode_rk45_params_check(&bad) == BM_ERR_RANGE, "kepler dim 5");
    bad = rp;
    bad.system = BM_ODE_SYS_HARMONIC;
    bad.dim = 3u;
    CHECK(bm_ode_rk45_params_check(&bad) == BM_ERR_RANGE, "harmonic odd dim");
    bad = rp;
    bad.t1 = bad.t0;
    CHECK(bm_ode_rk45_params_check(&bad) == BM_ERR_RANGE, "t0==t1");
    bad = rp;
    bad.rtol = 0.0f;
    CHECK(bm_ode_rk45_params_check(&bad) == BM_ERR_RANGE, "rtol 0");
    bad = rp;
    bad.atol = -1e-6f;
    CHECK(bm_ode_rk45_params_check(&bad) == BM_ERR_RANGE, "atol neg");
    bad = rp;
    bad.h_min = 1e-30f;
    CHECK(bm_ode_rk45_params_check(&bad) == BM_ERR_RANGE, "h_min tiny");
    bad = rp;
    bad.h_max = 1e6f;
    bad.h_min = 1e-10f;
    CHECK(bm_ode_rk45_params_check(&bad) == BM_ERR_RANGE, "h_max/h_min ratio");
    bad = rp;
    bad.t0 = NAN;
    CHECK(bm_ode_rk45_params_check(&bad) == BM_ERR_NONFINITE, "NaN t0");
    bad = rp;
    bad.flags = BM_ODE_FLAG_ANTITHETIC;
    CHECK(bm_ode_rk45_params_check(&bad) == BM_ERR_ARG, "rk45 bad flag");
    bad = rp;
    bad.threads = BM_ODE_MAX_THREADS + 1u;
    CHECK(bm_ode_rk45_params_check(&bad) == BM_ERR_RANGE, "too many threads");

    bm_ode_stiff_params sp = {
        .batch = 4u, .dim = 3u, .method = BM_ODE_STIFF_ROS4,
        .system = BM_ODE_STIFF_ROBERTSON, .max_steps = 500u,
        .t0 = 0.0f, .t1 = 10.0f, .h_init = 1e-4f,
        .h_min = 1e-8f, .h_max = 10.0f, .rtol = 1e-5f, .atol = 1e-7f,
    };
    CHECK(bm_ode_stiff_params_check(&sp) == BM_OK, "valid stiff");
    bm_ode_stiff_params sbad = sp;
    sbad.newton_iters = 17u;
    CHECK(bm_ode_stiff_params_check(&sbad) == BM_ERR_RANGE, "newton 17");
    sbad = sp;
    sbad.system = BM_ODE_STIFF_CHAIN;
    sbad.dim = 1u;
    CHECK(bm_ode_stiff_params_check(&sbad) == BM_ERR_RANGE, "chain dim 1");
    sbad = sp;
    sbad.flags = BM_ODE_FLAG_ANTITHETIC;
    CHECK(bm_ode_stiff_params_check(&sbad) == BM_ERR_ARG, "stiff bad flag");

    bm_ode_adjoint_params ap = {
        .batch = 8u, .dim = 8u, .hidden_dim = 8u, .n_steps = 4u,
        .scheme = BM_ODE_ADJOINT_RK4, .t0 = 0.0f, .t1 = 1.0f,
    };
    CHECK(bm_ode_adjoint_params_check(&ap) == BM_OK, "valid adj");
    bm_ode_adjoint_params abad = ap;
    abad.flags = 1u;
    CHECK(bm_ode_adjoint_params_check(&abad) == BM_ERR_ARG, "adj bad flag");
    abad = ap;
    abad.n_steps = BM_ODE_ADJOINT_MAX_STEPS + 1u;
    CHECK(bm_ode_adjoint_params_check(&abad) == BM_ERR_RANGE, "adj max steps");

    bm_ode_sde_params ep = {
        .n_paths = 16u, .dim = 4u, .n_steps = 10u,
        .scheme = BM_ODE_SDE_MILSTEIN, .system = BM_ODE_SDE_GBM,
        .t0 = 0.0f, .t1 = 1.0f, .seed = 12345ull,
        .flags = BM_ODE_FLAG_ANTITHETIC,
    };
    CHECK(bm_ode_sde_params_check(&ep) == BM_OK, "valid sde");
    bm_ode_sde_params ebad = ep;
    ebad.n_paths = 15u;
    CHECK(bm_ode_sde_params_check(&ebad) == BM_ERR_ARG, "odd antithetic");
    ebad = ep;
    ebad.t1 = -1.0f;
    CHECK(bm_ode_sde_params_check(&ebad) == BM_ERR_RANGE, "sde backward");

    // Partial overlap & in-place checks on CPU rk45 & stiff
    float buf[64];
    float spar[32];
    for (int i = 0; i < 32; i++) {
        buf[i] = (i % 4 == 0) ? 1.0f : ((i % 4 == 3) ? 1.0f : 0.0f);
        spar[i] = (i % 4 == 0) ? 1.0f : 0.0f;
    }
    CHECK(bm_cpu_ode_rk45_f32(buf, spar, NULL, buf + 1, NULL, NULL, NULL, &rp,
                              NULL) == BM_ERR_ARG,
          "rk45 partial overlap");
    float y_oop[32], y_ip[32];
    memcpy(y_ip, buf, 32 * sizeof(float));
    CHECK(bm_cpu_ode_rk45_f32(buf, spar, NULL, y_oop, NULL, NULL, NULL, &rp,
                              NULL) == BM_OK,
          "rk45 oop");
    CHECK(bm_cpu_ode_rk45_f32(y_ip, spar, NULL, y_ip, NULL, NULL, NULL, &rp,
                              NULL) == BM_OK,
          "rk45 inplace");
    CHECK(memcmp(y_oop, y_ip, 32 * sizeof(float)) == 0, "rk45 exact inplace");

    // Stiff partial overlap & exact in-place
    float sy[16] = {1, 0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 0, 0, 0, 0};
    float ssp[16] = {0.04f, 3e7f, 1e4f, 0, 0.04f, 3e7f, 1e4f, 0,
                     0.04f, 3e7f, 1e4f, 0, 0.04f, 3e7f, 1e4f, 0};
    CHECK(bm_cpu_ode_stiff_f32(sy, ssp, sy + 1, NULL, NULL, NULL, &sp, NULL) ==
              BM_ERR_ARG,
          "stiff partial overlap");
    float sy_oop[12], sy_ip[12];
    memcpy(sy_ip, sy, 12 * sizeof(float));
    CHECK(bm_cpu_ode_stiff_f32(sy, ssp, sy_oop, NULL, NULL, NULL, &sp, NULL) ==
              BM_OK,
          "stiff oop");
    CHECK(bm_cpu_ode_stiff_f32(sy_ip, ssp, sy_ip, NULL, NULL, NULL, &sp,
                               NULL) == BM_OK,
          "stiff inplace");
    CHECK(memcmp(sy_oop, sy_ip, 12 * sizeof(float)) == 0,
          "stiff exact inplace");

    // Extreme state (>1e12) -> BM_ERR_RANGE, NaN -> BM_ERR_NONFINITE
    float y_nan[32];
    memcpy(y_nan, buf, 32 * sizeof(float));
    y_nan[5] = NAN;
    uint32_t st_arr[8];
    CHECK(bm_cpu_ode_rk45_f32(y_nan, spar, NULL, y_oop, NULL, NULL, st_arr, &rp,
                              NULL) == BM_ERR_NONFINITE,
          "rk45 nan state");
    CHECK(st_arr[1] == BM_ODE_STATUS_NONFINITE, "rk45 nan status");
    float y_big[32];
    memcpy(y_big, buf, 32 * sizeof(float));
    y_big[0] = 2e12f;
    CHECK(bm_cpu_ode_rk45_f32(y_big, spar, NULL, y_oop, NULL, NULL, st_arr, &rp,
                              NULL) == BM_ERR_RANGE,
          "rk45 huge state");
    return 0;
}

static int test_cpu_rk45_all_systems_and_proofs(void)
{
    // 1. Exact analytical uncoupled Harmonic oscillator + exponential decay
    {
        const uint32_t B = 9u, D = 4u;
        float y0[36], y1[36], sp[36];
        double exact[36];
        const double T = 3.5;
        for (uint32_t b = 0u; b < B; b++) {
            double w = 1.2 + 0.3 * b;
            sp[b * 4u + 0u] = (float)w;
            sp[b * 4u + 1u] = 0.0f;
            sp[b * 4u + 2u] = 0.0f;
            sp[b * 4u + 3u] = 0.0f;
            for (uint32_t j = 0u; j < 2u; j++) {
                double q0 = 0.5 + 0.2 * j + 0.1 * b;
                double v0 = -0.3 + 0.4 * j;
                y0[b * D + 2u * j] = (float)q0;
                y0[b * D + 2u * j + 1u] = (float)v0;
                exact[b * D + 2u * j] = q0 * cos(w * T) + (v0 / w) * sin(w * T);
                exact[b * D + 2u * j + 1u] =
                    v0 * cos(w * T) - w * q0 * sin(w * T);
            }
        }
        for (int m = 0; m < 2; m++) {
            bm_ode_rk45_params pr = {
                .batch = B, .dim = D,
                .method = (m == 0) ? BM_ODE_RK45_DOPRI5 : BM_ODE_RK45_TSIT5,
                .system = BM_ODE_SYS_HARMONIC, .max_steps = 5000u,
                .t0 = 0.0f, .t1 = (float)T, .h_init = 0.0f,
                .h_min = 1e-6f, .h_max = 0.25f, .rtol = 1e-6f, .atol = 1e-8f,
            };
            bm_ode_info info;
            CHECK(bm_cpu_ode_rk45_f32(y0, sp, NULL, y1, NULL, NULL, NULL, &pr,
                                      &info) == BM_OK,
                  "harmonic ok");
            CHECK(info.converged_count == B && info.max_steps_count == 0u,
                  "harmonic converged");
            double rl = rel_l2_f32_f64(y1, exact, (size_t)B * D);
            CHECK(rl < 1e-4, "harmonic exact rel_l2=%.3e (m=%d)", rl, m);

            // Backward integration recovers y0
            float y_back[36];
            pr.t0 = (float)T;
            pr.t1 = 0.0f;
            CHECK(bm_cpu_ode_rk45_f32(y1, sp, NULL, y_back, NULL, NULL, NULL,
                                      &pr, NULL) == BM_OK,
                  "harmonic backward");
            double rb = rel_l2_f32(y_back, y0, (size_t)B * D);
            CHECK(rb < 1e-4, "harmonic reversible rel_l2=%.3e", rb);
        }
    }

    // 2. Exact analytical exponential decay (omega=0, decay=lambda)
    {
        const uint32_t B = 5u, D = 2u;
        float y0[10], y1[10], sp[20];
        double exact[10];
        const double T = 2.0;
        for (uint32_t b = 0u; b < B; b++) {
            double lam = 0.4 + 0.5 * b;
            sp[b * 4u + 0u] = 0.0f;
            sp[b * 4u + 1u] = 0.0f;
            sp[b * 4u + 2u] = 0.0f;
            sp[b * 4u + 3u] = (float)lam;
            y0[b * 2u] = 1.5f + 0.2f * b;
            y0[b * 2u + 1u] = 0.0f;
            exact[b * 2u] = (double)y0[b * 2u] * exp(-lam * T);
            exact[b * 2u + 1u] = 0.0;
        }
        bm_ode_rk45_params pr = {
            .batch = B, .dim = D, .method = BM_ODE_RK45_DOPRI5,
            .system = BM_ODE_SYS_HARMONIC, .max_steps = 2000u,
            .t0 = 0.0f, .t1 = (float)T, .h_init = 0.0f,
            .h_min = 1e-6f, .h_max = 0.2f, .rtol = 1e-6f, .atol = 1e-8f,
        };
        CHECK(bm_cpu_ode_rk45_f32(y0, sp, NULL, y1, NULL, NULL, NULL, &pr,
                                  NULL) == BM_OK,
              "exp decay ok");
        double rl = rel_l2_f32_f64(y1, exact, (size_t)B * D);
        CHECK(rl < 1e-4, "exp decay rel_l2=%.3e", rl);
    }

    // 3. Kepler 2-body energy & angular momentum conservation over 5 orbits
    {
        const uint32_t B = 13u, D = 4u;
        float y0[52], y1[52], sp[52];
        double ref[52];
        for (uint32_t b = 0u; b < B; b++) {
            double ecc = 0.05 * (b % 10u); // 0.00 .. 0.45
            double mu = 1.0 + 0.1 * (b % 3u);
            sp[b * 4u + 0u] = (float)mu;
            sp[b * 4u + 1u] = 0.0f;
            sp[b * 4u + 2u] = 0.0f;
            sp[b * 4u + 3u] = 0.0f;
            // Perihelion at (1 - e, 0) with v = (0, sqrt(mu*(1+e)/(1-e)))
            double r0 = 1.0 - ecc;
            double v0 = sqrt(mu * (1.0 + ecc) / r0);
            y0[b * 4u + 0u] = (float)r0;
            y0[b * 4u + 1u] = 0.0f;
            y0[b * 4u + 2u] = 0.0f;
            y0[b * 4u + 3u] = (float)v0;
        }
        bm_ode_rk45_params pr = {
            .batch = B, .dim = D, .method = BM_ODE_RK45_DOPRI5,
            .system = BM_ODE_SYS_KEPLER, .max_steps = 50000u,
            .t0 = 0.0f, .t1 = (float)(10.0 * M_PI), .h_init = 0.0f,
            .h_min = 1e-6f, .h_max = 0.25f, .rtol = 1e-6f, .atol = 1e-8f,
        };
        ref_rk45_dopri5_f64(y0, sp, NULL, ref, &pr);
        for (int m = 0; m < 2; m++) {
            pr.method = (m == 0) ? BM_ODE_RK45_DOPRI5 : BM_ODE_RK45_TSIT5;
            uint32_t steps[13], rej[13], stat[13];
            CHECK(bm_cpu_ode_rk45_f32(y0, sp, NULL, y1, steps, rej, stat, &pr,
                                      NULL) == BM_OK,
                  "kepler 5-orbit");
            for (uint32_t b = 0u; b < B; b++) {
                CHECK(stat[b] == BM_ODE_STATUS_OK && steps[b] > 10u,
                      "kepler stat");
                double mu = (double)sp[b * 4u];
                double r0 = hypot(y0[b * 4u], y0[b * 4u + 1u]);
                double v0sq = (double)y0[b * 4u + 2u] * y0[b * 4u + 2u] +
                              (double)y0[b * 4u + 3u] * y0[b * 4u + 3u];
                double E0 = 0.5 * v0sq - mu / r0;
                double L0 = (double)y0[b * 4u] * y0[b * 4u + 3u] -
                            (double)y0[b * 4u + 1u] * y0[b * 4u + 2u];
                double r1 = hypot(y1[b * 4u], y1[b * 4u + 1u]);
                double v1sq = (double)y1[b * 4u + 2u] * y1[b * 4u + 2u] +
                              (double)y1[b * 4u + 3u] * y1[b * 4u + 3u];
                double E1 = 0.5 * v1sq - mu / r1;
                double L1 = (double)y1[b * 4u] * y1[b * 4u + 3u] -
                            (double)y1[b * 4u + 1u] * y1[b * 4u + 2u];
                CHECK(fabs((E1 - E0) / E0) < 1e-4,
                      "kepler energy drift %.3e", fabs((E1 - E0) / E0));
                CHECK(fabs((L1 - L0) / L0) < 1e-4,
                      "kepler angmom drift %.3e", fabs((L1 - L0) / L0));
            }
            double rl = rel_l2_f32_f64(y1, ref, (size_t)B * D);
            // Over 5 full orbits (10*pi rad) in FP32, secular Kepler period
            // sensitivity amplifies ~1e-5 energy drift by ~1.5*10*pi (~47x).
            CHECK(rl < 1.5e-3, "kepler 5-orbit parity %.3e", rl);
        }
    }

    // 4. All remaining systems (Kepler 6D, Lorenz, FitzHugh, LV, MLP_FLOW)
    uint64_t rng = 0x126001ull;
    // Kepler 6D + J2
    {
        const uint32_t B = 7u, D = 6u;
        float y0[42], y1[42], sp[4] = {1.0f, 0.01f, 0.002f, 0.001f};
        double ref[42];
        for (uint32_t b = 0u; b < B; b++) {
            y0[b * 6u + 0u] = 1.0f + 0.1f * b;
            y0[b * 6u + 1u] = 0.0f;
            y0[b * 6u + 2u] = 0.15f;
            y0[b * 6u + 3u] = 0.0f;
            y0[b * 6u + 4u] = 0.95f;
            y0[b * 6u + 5u] = 0.1f;
        }
        bm_ode_rk45_params pr = {
            .batch = B, .dim = D, .method = BM_ODE_RK45_DOPRI5,
            .system = BM_ODE_SYS_KEPLER, .max_steps = 5000u,
            .t0 = 0.0f, .t1 = 4.0f, .h_init = 0.0f,
            .h_min = 1e-6f, .h_max = 0.25f, .rtol = 1e-6f, .atol = 1e-8f,
            .flags = BM_ODE_FLAG_SHARED_PARAMS,
        };
        ref_rk45_dopri5_f64(y0, sp, NULL, ref, &pr);
        CHECK(bm_cpu_ode_rk45_f32(y0, sp, NULL, y1, NULL, NULL, NULL, &pr,
                                  NULL) == BM_OK,
              "kepler 6d");
        CHECK(rel_l2_f32_f64(y1, ref, (size_t)B * D) < 1e-4, "kepler 6d ref");
    }
    // Lorenz-63 (short Lyapunov window t=1.5)
    {
        const uint32_t B = 17u, D = 3u;
        float y0[51], y1[51], sp[68];
        double ref[51];
        for (uint32_t b = 0u; b < B; b++) {
            sp[b * 4u + 0u] = 10.0f;
            sp[b * 4u + 1u] = 28.0f + 0.1f * b;
            sp[b * 4u + 2u] = 8.0f / 3.0f;
            sp[b * 4u + 3u] = 0.05f * (float)(b % 3u);
            y0[b * 3u + 0u] = 1.0f + 0.2f * b;
            y0[b * 3u + 1u] = 1.0f;
            y0[b * 3u + 2u] = 1.0f;
        }
        bm_ode_rk45_params pr = {
            .batch = B, .dim = D, .method = BM_ODE_RK45_TSIT5,
            .system = BM_ODE_SYS_LORENZ, .max_steps = 5000u,
            .t0 = 0.0f, .t1 = 1.5f, .h_init = 0.0f,
            .h_min = 1e-6f, .h_max = 0.1f, .rtol = 1e-6f, .atol = 1e-8f,
        };
        ref_rk45_dopri5_f64(y0, sp, NULL, ref, &pr);
        CHECK(bm_cpu_ode_rk45_f32(y0, sp, NULL, y1, NULL, NULL, NULL, &pr,
                                  NULL) == BM_OK,
              "lorenz");
        CHECK(rel_l2_f32_f64(y1, ref, (size_t)B * D) < 1e-4, "lorenz ref");
    }
    // FitzHugh-Nagumo + Lotka-Volterra
    {
        float y0[14], y1[14], sp[4] = {0.7f, 0.8f, 12.5f, 0.5f};
        double ref[14];
        for (int i = 0; i < 14; i++) y0[i] = 0.2f + 0.1f * i;
        bm_ode_rk45_params pr = {
            .batch = 7u, .dim = 2u, .method = BM_ODE_RK45_DOPRI5,
            .system = BM_ODE_SYS_FITZHUGH, .max_steps = 5000u,
            .t0 = 0.0f, .t1 = 10.0f, .h_init = 0.0f,
            .h_min = 1e-6f, .h_max = 0.5f, .rtol = 1e-6f, .atol = 1e-8f,
            .flags = BM_ODE_FLAG_SHARED_PARAMS,
        };
        ref_rk45_dopri5_f64(y0, sp, NULL, ref, &pr);
        CHECK(bm_cpu_ode_rk45_f32(y0, sp, NULL, y1, NULL, NULL, NULL, &pr,
                                  NULL) == BM_OK,
              "fitzhugh");
        CHECK(rel_l2_f32_f64(y1, ref, 14u) < 1e-4, "fitzhugh ref");

        float sp_lv[4] = {1.1f, 0.4f, 0.4f, 0.1f};
        pr.system = BM_ODE_SYS_LOTKA_VOLTERRA;
        pr.t1 = 6.0f;
        ref_rk45_dopri5_f64(y0, sp_lv, NULL, ref, &pr);
        CHECK(bm_cpu_ode_rk45_f32(y0, sp_lv, NULL, y1, NULL, NULL, NULL, &pr,
                                  NULL) == BM_OK,
              "lv");
        CHECK(rel_l2_f32_f64(y1, ref, 14u) < 1e-4, "lv ref");
    }
    // MLP_FLOW
    {
        const uint32_t B = 9u, D = 8u, H = 12u;
        size_t nw = bm_ode_mlp_weight_count(D, H);
        float *w = (float *)malloc(nw * sizeof(float));
        float y0[72], y1[72];
        double ref[72];
        for (size_t i = 0u; i < nw; i++) w[i] = rng_sym(&rng, 0.25f);
        for (uint32_t i = 0u; i < B * D; i++) y0[i] = rng_sym(&rng, 1.0f);
        bm_ode_rk45_params pr = {
            .batch = B, .dim = D, .method = BM_ODE_RK45_DOPRI5,
            .system = BM_ODE_SYS_MLP_FLOW, .mlp_hidden = H, .max_steps = 2000u,
            .t0 = 0.0f, .t1 = 1.0f, .h_init = 0.0f,
            .h_min = 1e-6f, .h_max = 0.25f, .rtol = 1e-6f, .atol = 1e-8f,
        };
        ref_rk45_dopri5_f64(y0, NULL, w, ref, &pr);
        CHECK(bm_cpu_ode_rk45_f32(y0, NULL, w, y1, NULL, NULL, NULL, &pr,
                                  NULL) == BM_OK,
              "mlp flow");
        CHECK(rel_l2_f32_f64(y1, ref, (size_t)B * D) < 1e-4, "mlp flow ref");
        free(w);
    }

    // 5. MAX_STEPS status contract
    {
        float y0[12] = {1, 0, 0, 1, 1, 0, 0, 1, 1, 0, 0, 1};
        float y1[12], sp[4] = {1.0f, 0, 0, 0};
        uint32_t steps[3], rej[3], stat[3];
        bm_ode_rk45_params pr = {
            .batch = 3u, .dim = 4u, .method = BM_ODE_RK45_DOPRI5,
            .system = BM_ODE_SYS_KEPLER, .max_steps = 2u,
            .t0 = 0.0f, .t1 = 50.0f, .h_init = 0.05f,
            .h_min = 1e-6f, .h_max = 0.2f, .rtol = 1e-6f, .atol = 1e-8f,
            .flags = BM_ODE_FLAG_SHARED_PARAMS,
        };
        bm_ode_info info;
        CHECK(bm_cpu_ode_rk45_f32(y0, sp, NULL, y1, steps, rej, stat, &pr,
                                  &info) == BM_OK,
              "max_steps returns BM_OK");
        CHECK(info.max_steps_count == 3u && info.converged_count == 0u,
              "max_steps counts");
        for (int i = 0; i < 3; i++) {
            CHECK(stat[i] == BM_ODE_STATUS_MAX_STEPS, "stat max_steps");
        }
    }
    return 0;
}

static int test_cpu_stiff_all_systems_and_pivots(void)
{
    // 1. Robertson chemical kinetics t in [0, 1e4]: mass conservation + double parity
    //    across ROS4, SDIRK34, Analytical Jacobian, and FD Jacobian + odd batch (5)
    {
        const uint32_t B = 5u, D = 3u;
        float y0[15], y1[15], sp[20];
        double ref[15];
        for (uint32_t b = 0u; b < B; b++) {
            y0[b * 3u + 0u] = 1.0f - 0.02f * b;
            y0[b * 3u + 1u] = 0.0f;
            y0[b * 3u + 2u] = 0.02f * b;
            sp[b * 4u + 0u] = 0.04f;
            sp[b * 4u + 1u] = 3.0e7f;
            sp[b * 4u + 2u] = 1.0e4f;
            sp[b * 4u + 3u] = 0.0f;
        }
        bm_ode_stiff_params pr = {
            .batch = B, .dim = D, .method = BM_ODE_STIFF_ROS4,
            .system = BM_ODE_STIFF_ROBERTSON, .max_steps = 5000u,
            .t0 = 0.0f, .t1 = 10000.0f, .h_init = 1e-4f,
            .h_min = 1e-7f, .h_max = 1000.0f, .rtol = 1e-5f, .atol = 1e-8f,
        };
        ref_stiff_ros4_f64(y0, sp, ref, &pr);
        for (int m = 0; m < 2; m++) {
            for (int fd = 0; fd < 2; fd++) {
                pr.method = (m == 0) ? BM_ODE_STIFF_ROS4 : BM_ODE_STIFF_SDIRK34;
                pr.flags = fd ? BM_ODE_FLAG_FD_JACOBIAN : 0u;
                uint32_t steps[5], stat[5];
                bm_ode_info info;
                CHECK(bm_cpu_ode_stiff_f32(y0, sp, y1, steps, NULL, stat, &pr,
                                           &info) == BM_OK,
                      "robertson m=%d fd=%d", m, fd);
                CHECK(info.converged_count == B, "robertson converged");
                for (uint32_t b = 0u; b < B; b++) {
                    double sum = (double)y1[b * 3u] + (double)y1[b * 3u + 1u] +
                                 (double)y1[b * 3u + 2u];
                    CHECK(fabs(sum - 1.0) < 1e-5,
                          "robertson mass conservation %.3e (m=%d fd=%d)",
                          fabs(sum - 1.0), m, fd);
                    CHECK(steps[b] < 400u, "robertson stiff efficiency steps=%u",
                          steps[b]);
                }
                double rl = rel_l2_f32_f64(y1, ref, (size_t)B * D);
                CHECK(rl < 2e-4, "robertson parity %.3e (m=%d fd=%d)", rl, m,
                      fd);
            }
        }
    }

    // 2. Stiff Van der Pol (mu=100..250) and Oregonator
    {
        float y0[6] = {2.0f, 0.0f, 1.8f, 0.1f, 2.1f, -0.2f};
        float sp[12] = {100.0f, 0, 0, 0, 200.0f, 0, 0, 0, 250.0f, 0, 0, 0};
        float y1[6];
        double ref[6];
        bm_ode_stiff_params pr = {
            .batch = 3u, .dim = 2u, .method = BM_ODE_STIFF_ROS4,
            .system = BM_ODE_STIFF_VANDERPOL, .max_steps = 10000u,
            .t0 = 0.0f, .t1 = 2.0f, .h_init = 1e-4f,
            .h_min = 1e-7f, .h_max = 0.5f, .rtol = 1e-5f, .atol = 1e-7f,
        };
        ref_stiff_ros4_f64(y0, sp, ref, &pr);
        for (int m = 0; m < 2; m++) {
            pr.method = (m == 0) ? BM_ODE_STIFF_ROS4 : BM_ODE_STIFF_SDIRK34;
            CHECK(bm_cpu_ode_stiff_f32(y0, sp, y1, NULL, NULL, NULL, &pr,
                                       NULL) == BM_OK,
                  "vdp m=%d", m);
            double rl = rel_l2_f32_f64(y1, ref, 6u);
            CHECK(rl < 5e-4, "vdp parity %.3e (m=%d)", rl, m);
        }

        float yo0[9] = {1, 2, 3, 1.5f, 1.5f, 2.5f, 0.8f, 2.2f, 2.8f};
        float spo[4] = {77.27f, 0.161f, 8.375e-6f, 0.0f};
        float yo1[9];
        double refo[9];
        bm_ode_stiff_params pro = {
            .batch = 3u, .dim = 3u, .method = BM_ODE_STIFF_ROS4,
            .system = BM_ODE_STIFF_OREGONATOR, .max_steps = 10000u,
            .t0 = 0.0f, .t1 = 1.0f, .h_init = 1e-4f,
            .h_min = 1e-7f, .h_max = 0.1f, .rtol = 1e-5f, .atol = 1e-7f,
            .flags = BM_ODE_FLAG_SHARED_PARAMS,
        };
        ref_stiff_ros4_f64(yo0, spo, refo, &pro);
        CHECK(bm_cpu_ode_stiff_f32(yo0, spo, yo1, NULL, NULL, NULL, &pro,
                                   NULL) == BM_OK,
              "oregonator");
        CHECK(rel_l2_f32_f64(yo1, refo, 9u) < 5e-4, "oregonator ref");
    }

    // 3. Dense Stiff Chain: exact diagonal exp(-d_i*t) AND coupled dense D=16,32
    {
        const uint32_t D = 16u;
        float y0[16], y1[16];
        double exact[16];
        const double lam = 80.0, T = 0.5;
        float sp_diag[4] = {0.0f, (float)lam, 0.0f, 0.0f};
        for (uint32_t i = 0u; i < D; i++) {
            y0[i] = 0.5f + 0.05f * (float)i;
            double r = (double)(i + 1u) / (double)D;
            exact[i] = (double)y0[i] * exp(-lam * r * r * T);
        }
        bm_ode_stiff_params pr = {
            .batch = 1u, .dim = D, .method = BM_ODE_STIFF_ROS4,
            .system = BM_ODE_STIFF_CHAIN, .max_steps = 5000u,
            .t0 = 0.0f, .t1 = (float)T, .h_init = 1e-3f,
            .h_min = 1e-7f, .h_max = 0.1f, .rtol = 1e-6f, .atol = 1e-8f,
            .flags = BM_ODE_FLAG_SHARED_PARAMS,
        };
        CHECK(bm_cpu_ode_stiff_f32(y0, sp_diag, y1, NULL, NULL, NULL, &pr,
                                   NULL) == BM_OK,
              "chain diagonal");
        CHECK(rel_l2_f32_f64(y1, exact, D) < 1e-4, "chain diagonal exact");

        // Dense coupled linear + nonlinear D=16 and D=32 (ROS4 + SDIRK34 + FD)
        uint32_t dims[2] = {16u, 32u};
        for (int di = 0; di < 2; di++) {
            uint32_t dc = dims[di];
            float cy0[3 * 32], cy1[3 * 32];
            double cref[3 * 32];
            float spc[4] = {0.8f, 120.0f, 0.15f, 0.25f};
            for (uint32_t b = 0u; b < 3u; b++) {
                for (uint32_t i = 0u; i < dc; i++) {
                    cy0[b * dc + i] = 0.3f * sinf(0.4f * (float)(i + b + 1u));
                }
            }
            bm_ode_stiff_params pc = {
                .batch = 3u, .dim = dc, .method = BM_ODE_STIFF_ROS4,
                .system = BM_ODE_STIFF_CHAIN, .max_steps = 5000u,
                .t0 = 0.0f, .t1 = 0.5f, .h_init = 1e-3f,
                .h_min = 1e-7f, .h_max = 0.1f, .rtol = 1e-5f, .atol = 1e-7f,
                .flags = BM_ODE_FLAG_SHARED_PARAMS,
            };
            ref_stiff_ros4_f64(cy0, spc, cref, &pc);
            for (int m = 0; m < 2; m++) {
                pc.method = (m == 0) ? BM_ODE_STIFF_ROS4 : BM_ODE_STIFF_SDIRK34;
                pc.flags = BM_ODE_FLAG_SHARED_PARAMS |
                           ((di == 0 && m == 0) ? BM_ODE_FLAG_FD_JACOBIAN : 0u);
                CHECK(bm_cpu_ode_stiff_f32(cy0, spc, cy1, NULL, NULL, NULL, &pc,
                                           NULL) == BM_OK,
                      "chain D=%u m=%d", dc, m);
                double rl = rel_l2_f32_f64(cy1, cref, (size_t)3u * dc);
                CHECK(rl < 3e-4, "chain D=%u m=%d parity %.3e", dc, m, rl);
            }
        }
    }

    // 4. NEON +Inf Pivot Trap (must return BM_ERR_NONFINITE, NOT BM_OK!)
    {
        // 4-wide NEON Robertson path (batch = 4): inject huge y1 causing 3e7*y1^2 = +Inf
        // in Jacobian/RHS so NEON pivot check sees +Inf (vcgtq_f32(+Inf, min_piv) == true!).
        float y0[12] = {1, 0, 0, 1, 1e11f, 0, 1, 0, 0, 1, 0, 0};
        float sp[16] = {0.04f, 3e7f, 1e4f, 0, 0.04f, 1e9f, 1e4f, 0,
                        0.04f, 3e7f, 1e4f, 0, 0.04f, 3e7f, 1e4f, 0};
        // Note: y1 = 1e11 <= 1e12 passes initial state guard, but k2*y1*y1 = 1e9*1e22 = 1e31,
        // and on 1e11 * 1e9 = 1e20 -> W matrix / RHS overflows to +Inf cleanly during step!
        // Also test direct 1e11.9f state with k2=1e9f -> y1^2 * k2 = 1e32.8, stage overflow -> +Inf!
        y0[4] = 5.0e11f;
        float y1[12];
        uint32_t stat[4];
        bm_ode_stiff_params pr = {
            .batch = 4u, .dim = 3u, .method = BM_ODE_STIFF_ROS4,
            .system = BM_ODE_STIFF_ROBERTSON, .max_steps = 100u,
            .t0 = 0.0f, .t1 = 1.0f, .h_init = 1e-2f,
            .h_min = 1e-6f, .h_max = 1.0f, .rtol = 1e-4f, .atol = 1e-6f,
        };
        bm_status st =
            bm_cpu_ode_stiff_f32(y0, sp, y1, NULL, NULL, stat, &pr, NULL);
        CHECK(st == BM_ERR_NONFINITE || st == BM_ERR_RANGE,
              "neon +Inf trap must reject, got %d", (int)st);
        // Directly provoke +Inf inside 4-wide NEON Robertson:
        // y1=9.9e11 (<=1e12), k2=9.9e8 (<=1e9), gh=0.57*1e6 -> gh*k2*y1^2 = +Inf!
        y0[4] = 9.9e11f;
        sp[5] = 9.9e8f;
        pr.t1 = 1.0e6f;
        pr.h_init = 1.0e6f;
        pr.h_max = 1.0e6f;
        pr.h_min = 1.0e-4f;
        st = bm_cpu_ode_stiff_f32(y0, sp, y1, NULL, NULL, stat, &pr, NULL);
        CHECK(st == BM_ERR_NONFINITE,
              "neon +Inf pivot must return BM_ERR_NONFINITE, got %d", (int)st);
        CHECK(stat[1] == BM_ODE_STATUS_NONFINITE,
              "neon +Inf pivot traj status=%u", stat[1]);

        // Also provoke +Inf in D=8 STIFF_CHAIN cubic term: y[0] = 5e11, beta_nl = 1e6 -> y^3*bnl = +Inf
        float cy0[8] = {5.0e11f, 0, 0, 0, 0, 0, 0, 0};
        float cy1[8];
        float csp[4] = {0.0f, 1.0f, 1.0e6f, 0.0f};
        bm_ode_stiff_params pc = {
            .batch = 1u, .dim = 8u, .method = BM_ODE_STIFF_ROS4,
            .system = BM_ODE_STIFF_CHAIN, .max_steps = 100u,
            .t0 = 0.0f, .t1 = 1.0f, .h_init = 1e-2f,
            .h_min = 1e-6f, .h_max = 1.0f, .rtol = 1e-4f, .atol = 1e-6f,
            .flags = BM_ODE_FLAG_SHARED_PARAMS,
        };
        st = bm_cpu_ode_stiff_f32(cy0, csp, cy1, NULL, NULL, NULL, &pc, NULL);
        CHECK(st == BM_ERR_NONFINITE,
              "chain NEON +Inf pivot must return BM_ERR_NONFINITE, got %d",
              (int)st);
    }

    // 5. Explicit-vs-Implicit Stiff Stability Proof (eigenvalue lambda = -5000, t in [0, 0.5]):
    //    Explicit DOPRI5 stability limit h <= 3.3/5000 = 6.6e-4 requires >750 steps
    //    (hits MAX_STEPS at cap=250), while L-stable ROS4 finishes cleanly in <50 steps!
    {
        float ey0[2] = {1.0f, 0.0f}, ey1[2], esp[4] = {0.0f, 0.0f, 0.0f, 5000.0f};
        uint32_t estp[1], estat[1];
        bm_ode_rk45_params epr = {
            .batch = 1u, .dim = 2u, .method = BM_ODE_RK45_DOPRI5,
            .system = BM_ODE_SYS_HARMONIC, .max_steps = 250u,
            .t0 = 0.0f, .t1 = 0.5f, .h_init = 1e-4f,
            .h_min = 1e-7f, .h_max = 0.5f, .rtol = 1e-4f, .atol = 1e-6f,
            .flags = BM_ODE_FLAG_SHARED_PARAMS,
        };
        CHECK(bm_cpu_ode_rk45_f32(ey0, esp, NULL, ey1, estp, NULL, estat, &epr,
                                  NULL) == BM_OK,
              "stiff explicit probe");
        CHECK(estat[0] == BM_ODE_STATUS_MAX_STEPS,
              "explicit RK45 must hit MAX_STEPS on lambda=-5000 (got %u)",
              estat[0]);

        float iy0[2] = {0.0f, 1.0f}, iy1[2], isp[4] = {0.0f, 5000.0f, 0.0f, 0.0f};
        uint32_t istp[1], istat[1];
        bm_ode_stiff_params ipr = {
            .batch = 1u, .dim = 2u, .method = BM_ODE_STIFF_ROS4,
            .system = BM_ODE_STIFF_CHAIN, .max_steps = 250u,
            .t0 = 0.0f, .t1 = 0.5f, .h_init = 1e-4f,
            .h_min = 1e-7f, .h_max = 0.5f, .rtol = 1e-4f, .atol = 1e-6f,
            .flags = BM_ODE_FLAG_SHARED_PARAMS,
        };
        CHECK(bm_cpu_ode_stiff_f32(iy0, isp, iy1, istp, NULL, istat, &ipr,
                                   NULL) == BM_OK,
              "stiff implicit probe");
        CHECK(istat[0] == BM_ODE_STATUS_OK && istp[0] < 60u &&
                  fabsf(iy1[1]) < 1e-5f,
              "L-stable ROS4 solves lambda=-5000 in %u steps (y=%.3e)",
              istp[0], iy1[1]);
    }
    return 0;
}

static int test_cpu_adjoint_finite_diff_proof(void)
{
    uint64_t rng = 0x126AD1ull;
    // Test BOTH RK4 and Midpoint against exact central finite differences on EVERY weight + z0!
    for (int sc = 0; sc < 2; sc++) {
        const uint32_t B = 5u, D = 7u, H = 9u, N = 10u;
        const size_t nw = bm_ode_mlp_weight_count(D, H);
        float *z0 = (float *)malloc((size_t)B * D * sizeof(float));
        float *tgt = (float *)malloc((size_t)B * D * sizeof(float));
        float *w = (float *)malloc(nw * sizeof(float));
        float *z1 = (float *)malloc((size_t)B * D * sizeof(float));
        float *dz0 = (float *)malloc((size_t)B * D * sizeof(float));
        float *dw = (float *)malloc(nw * sizeof(float));
        double *z0_d = (double *)malloc((size_t)B * D * sizeof(double));
        double *tgt_d = (double *)malloc((size_t)B * D * sizeof(double));
        double *w_d = (double *)malloc(nw * sizeof(double));
        double *z1_d = (double *)malloc((size_t)B * D * sizeof(double));
        double *fd_dw = (double *)malloc(nw * sizeof(double));
        double *fd_dz0 = (double *)malloc((size_t)B * D * sizeof(double));

        for (size_t i = 0u; i < (size_t)B * D; i++) {
            z0[i] = rng_sym(&rng, 0.7f);
            tgt[i] = rng_sym(&rng, 0.7f);
            z0_d[i] = (double)z0[i];
            tgt_d[i] = (double)tgt[i];
        }
        for (size_t i = 0u; i < nw; i++) {
            w[i] = rng_sym(&rng, 0.3f);
            w_d[i] = (double)w[i];
        }
        bm_ode_adjoint_params pr = {
            .batch = B, .dim = D, .hidden_dim = H, .n_steps = N,
            .scheme = (sc == 0) ? BM_ODE_ADJOINT_RK4 : BM_ODE_ADJOINT_MIDPOINT,
            .t0 = 0.0f, .t1 = 0.8f,
        };
        float loss = 0.0f;
        bm_ode_info info;
        CHECK(bm_cpu_ode_adjoint_f32(z0, tgt, w, z1, dz0, dw, &loss, &pr,
                                     &info) == BM_OK,
              "adjoint cpu sc=%d", sc);
        double ref_loss = 0.0;
        ref_adjoint_fwd_f64(z0_d, tgt_d, w_d, z1_d, &ref_loss, &pr);
        CHECK(rel_l2_f32_f64(z1, z1_d, (size_t)B * D) < 1e-5,
              "adjoint z1 parity sc=%d", sc);
        CHECK(fabs((double)loss - ref_loss) < 1e-5,
              "adjoint loss parity sc=%d", sc);
        CHECK(fabs(info.mean_loss - ref_loss) < 1e-5, "adjoint info loss");

        const double eps = 1e-5;
        for (size_t i = 0u; i < nw; i++) {
            double orig = w_d[i], lp = 0.0, lm = 0.0;
            w_d[i] = orig + eps;
            ref_adjoint_fwd_f64(z0_d, tgt_d, w_d, NULL, &lp, &pr);
            w_d[i] = orig - eps;
            ref_adjoint_fwd_f64(z0_d, tgt_d, w_d, NULL, &lm, &pr);
            w_d[i] = orig;
            fd_dw[i] = (lp - lm) / (2.0 * eps);
        }
        for (size_t i = 0u; i < (size_t)B * D; i++) {
            double orig = z0_d[i], lp = 0.0, lm = 0.0;
            z0_d[i] = orig + eps;
            ref_adjoint_fwd_f64(z0_d, tgt_d, w_d, NULL, &lp, &pr);
            z0_d[i] = orig - eps;
            ref_adjoint_fwd_f64(z0_d, tgt_d, w_d, NULL, &lm, &pr);
            z0_d[i] = orig;
            fd_dz0[i] = (lp - lm) / (2.0 * eps);
        }
        // Continuous adjoint matches discrete FD up to O(dt^p) truncation error:
        // RK4 (N=10, dt=0.08) -> < 1e-4; Midpoint (O(dt^2)) -> < 2e-3!
        double dw_rl = rel_l2_f32_f64(dw, fd_dw, nw);
        double dz_rl = rel_l2_f32_f64(dz0, fd_dz0, (size_t)B * D);
        double tol = (sc == 0) ? 1e-4 : 2e-3;
        CHECK(dw_rl < tol, "adjoint FD dw sc=%d rel_l2=%.3e (tol=%.1e)", sc,
              dw_rl, tol);
        CHECK(dz_rl < tol, "adjoint FD dz0 sc=%d rel_l2=%.3e (tol=%.1e)", sc,
              dz_rl, tol);

        free(z0);
        free(tgt);
        free(w);
        free(z1);
        free(dz0);
        free(dw);
        free(z0_d);
        free(tgt_d);
        free(w_d);
        free(z1_d);
        free(fd_dw);
        free(fd_dz0);
    }
    return 0;
}

static int test_cpu_sde_all_systems_and_strong_order(void)
{
    // 1. Pathwise bit-aligned parity vs pure-double across all 5 systems
    bm_ode_sde_system syss[5] = {BM_ODE_SDE_GBM, BM_ODE_SDE_OU, BM_ODE_SDE_CIR,
                                 BM_ODE_SDE_LANGEVIN, BM_ODE_SDE_FLOW_SDE};
    float sps[5][4] = {
        {0.05f, 0.25f, 0.15f, 0.0f},
        {1.5f, 0.8f, 0.3f, 0.2f},
        {2.0f, 0.5f, 0.25f, 0.1f},
        {1.0f, 1.0f, 0.2f, 0.15f},
        {0.1f, 2.0f, 0.5f, 0.4f},
    };
    uint32_t dims[5] = {4u, 3u, 5u, 4u, 6u};
    for (int si = 0; si < 5; si++) {
        uint32_t D = dims[si];
        uint32_t Np = 64u;
        float x0[16], mean[16], cov[256];
        double rmean[16], rcov[256];
        for (uint32_t d = 0u; d < D; d++) x0[d] = 0.8f + 0.1f * d;
        float *xout = (float *)malloc((size_t)Np * D * sizeof(float));
        double *rxout = (double *)malloc((size_t)Np * D * sizeof(double));
        bm_ode_sde_params pr = {
            .n_paths = Np, .dim = D, .n_steps = 40u,
            .scheme = (si % 2 == 0) ? BM_ODE_SDE_MILSTEIN
                                    : BM_ODE_SDE_EULER_MARUYAMA,
            .system = syss[si], .t0 = 0.0f, .t1 = 1.0f,
            .seed = 0x126500ull + (uint64_t)si,
            .flags = (si == 1) ? 0u : BM_ODE_FLAG_ANTITHETIC,
        };
        ref_sde_f64(x0, sps[si], rxout, rmean, rcov, &pr);
        CHECK(bm_cpu_ode_sde_f32(x0, sps[si], xout, mean, cov, &pr, NULL) ==
                  BM_OK,
              "sde sys=%d", si);
        CHECK(rel_l2_f32_f64(xout, rxout, (size_t)Np * D) < 1e-5,
              "sde pathwise sys=%d", si);
        CHECK(rel_l2_f32_f64(mean, rmean, D) < 1e-5, "sde mean sys=%d", si);
        CHECK(rel_l2_f32_f64(cov, rcov, (size_t)D * D) < 1e-4,
              "sde cov sys=%d", si);
        free(xout);
        free(rxout);
    }

    // 2. Analytical closed-form GBM & OU mean and variance (N=32768 antithetic)
    {
        float x0[2] = {1.5f, 2.0f};
        float sp_gbm[4] = {0.08f, 0.25f, 0.0f, 0.0f};
        float mean[2], cov[4];
        bm_ode_sde_params pr = {
            .n_paths = 32768u, .dim = 2u, .n_steps = 100u,
            .scheme = BM_ODE_SDE_MILSTEIN, .system = BM_ODE_SDE_GBM,
            .t0 = 0.0f, .t1 = 1.0f, .seed = 0x999126ull,
            .flags = BM_ODE_FLAG_ANTITHETIC,
        };
        CHECK(bm_cpu_ode_sde_f32(x0, sp_gbm, NULL, mean, cov, &pr, NULL) ==
                  BM_OK,
              "gbm closed form");
        for (int d = 0; d < 2; d++) {
            double em = (double)x0[d] * exp(0.08);
            double ev = em * em * (exp(0.25 * 0.25) - 1.0);
            CHECK(fabs((double)mean[d] - em) / em < 5e-3,
                  "gbm mean d=%d got=%.5f exp=%.5f", d, mean[d], em);
            CHECK(fabs((double)cov[d * 2 + d] - ev) / ev < 3e-2,
                  "gbm var d=%d got=%.5f exp=%.5f", d, cov[d * 2 + d], ev);
        }

        float sp_ou[4] = {1.5f, 0.8f, 0.3f, 0.0f};
        pr.system = BM_ODE_SDE_OU;
        CHECK(bm_cpu_ode_sde_f32(x0, sp_ou, NULL, mean, cov, &pr, NULL) ==
                  BM_OK,
              "ou closed form");
        for (int d = 0; d < 2; d++) {
            double em = (double)x0[d] * exp(-1.5) + 0.8 * (1.0 - exp(-1.5));
            double ev = (0.09 / 3.0) * (1.0 - exp(-3.0));
            CHECK(fabs((double)mean[d] - em) < 5e-3,
                  "ou mean d=%d got=%.5f exp=%.5f", d, mean[d], em);
            CHECK(fabs((double)cov[d * 2 + d] - ev) / ev < 3e-2,
                  "ou var d=%d got=%.5f exp=%.5f", d, cov[d * 2 + d], ev);
        }
    }

    // 3. Exact Strong Convergence Order Proof: Milstein O(dt) vs EM O(sqrt(dt))
    //    For each n_steps in {8, 16, 32, 64}, compute exact GBM driven by the
    //    IDENTICAL Philox Brownian trajectory W_T = sum(sqrt(dt) * Z_k).
    {
        const uint32_t Np = 4096u;
        const float x0[1] = {1.0f};
        const float sp[4] = {0.1f, 0.6f, 0.0f, 0.0f}; // large sigma exposes O(dt) vs O(sqrt(dt))
        const uint64_t seed = 0x57B001ull;
        const uint32_t k0 = (uint32_t)seed, k1 = (uint32_t)(seed >> 32);
        const uint32_t nsteps[4] = {8u, 16u, 32u, 64u};
        double err_em[4], err_mil[4];
        float *x_em = (float *)malloc(Np * sizeof(float));
        float *x_mil = (float *)malloc(Np * sizeof(float));
        for (int li = 0; li < 4; li++) {
            uint32_t N = nsteps[li];
            double dt = 1.0 / (double)N;
            double sdt = sqrt(dt);
            bm_ode_sde_params pr = {
                .n_paths = Np, .dim = 1u, .n_steps = N,
                .scheme = BM_ODE_SDE_EULER_MARUYAMA, .system = BM_ODE_SDE_GBM,
                .t0 = 0.0f, .t1 = 1.0f, .seed = seed, .flags = 0u,
            };
            float m_tmp[1];
            CHECK(bm_cpu_ode_sde_f32(x0, sp, x_em, m_tmp, NULL, &pr, NULL) ==
                      BM_OK,
                  "strong em");
            pr.scheme = BM_ODE_SDE_MILSTEIN;
            CHECK(bm_cpu_ode_sde_f32(x0, sp, x_mil, m_tmp, NULL, &pr, NULL) ==
                      BM_OK,
                  "strong mil");
            double sem = 0.0, smil = 0.0;
            for (uint32_t p = 0u; p < Np; p++) {
                double wt = 0.0;
                for (uint32_t st = 0u; st < N; st++) {
                    double n4[4];
                    ref_philox_normals4_f64(p, st, 0u, k0, k1, n4);
                    wt += sdt * n4[0];
                }
                double x_exact = exp((0.1 - 0.5 * 0.36) * 1.0 + 0.6 * wt);
                sem += fabs((double)x_em[p] - x_exact);
                smil += fabs((double)x_mil[p] - x_exact);
            }
            err_em[li] = sem / (double)Np;
            err_mil[li] = smil / (double)Np;
        }
        double slope_em = log2(err_em[0] / err_em[3]) / 3.0;
        double slope_mil = log2(err_mil[0] / err_mil[3]) / 3.0;
        CHECK(slope_em > 0.42 && slope_em < 0.58,
              "EM strong order=%.3f (expected ~0.5)", slope_em);
        CHECK(slope_mil > 0.88 && slope_mil < 1.12,
              "Milstein strong order=%.3f (expected ~1.0)", slope_mil);
        CHECK(err_mil[3] < 0.25 * err_em[3],
              "Milstein strictly beats EM at N=64 (%.4e vs %.4e)", err_mil[3],
              err_em[3]);
        free(x_em);
        free(x_mil);
    }
    return 0;
}

typedef struct cpu_tsan_ctx {
    uint32_t tid;
    int fail;
} cpu_tsan_ctx;

static void *cpu_tsan_worker(void *arg)
{
    cpu_tsan_ctx *c = (cpu_tsan_ctx *)arg;
    // Run all 4 pillars concurrently from 4 independent threads
    float y0[16] = {1, 0, 0, 1, 1.1f, 0, 0, 0.95f, 0.9f, 0, 0, 1.05f, 1, 0, 0, 1};
    float y1[16], sp[4] = {1.0f, 0, 0, 0};
    bm_ode_rk45_params rp = {
        .batch = 4u, .dim = 4u, .method = BM_ODE_RK45_DOPRI5,
        .system = BM_ODE_SYS_KEPLER, .max_steps = 2000u,
        .t0 = 0.0f, .t1 = 2.0f, .h_init = 0.0f,
        .h_min = 1e-6f, .h_max = 0.2f, .rtol = 1e-5f, .atol = 1e-7f,
        .threads = 2u, .flags = BM_ODE_FLAG_SHARED_PARAMS,
    };
    float sy0[12] = {1, 0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0};
    float sy1[12], ssp[4] = {0.04f, 3e7f, 1e4f, 0};
    bm_ode_stiff_params stp = {
        .batch = 4u, .dim = 3u, .method = BM_ODE_STIFF_ROS4,
        .system = BM_ODE_STIFF_ROBERTSON, .max_steps = 2000u,
        .t0 = 0.0f, .t1 = 100.0f, .h_init = 1e-4f,
        .h_min = 1e-7f, .h_max = 50.0f, .rtol = 1e-5f, .atol = 1e-7f,
        .threads = 2u, .flags = BM_ODE_FLAG_SHARED_PARAMS,
    };
    float z0[32], tgt[32], z1[32], dz0[32], w[120], dw[120], loss = 0.0f;
    for (int i = 0; i < 32; i++) {
        z0[i] = 0.1f * (float)((i + (int)c->tid) % 7);
        tgt[i] = 0.2f;
    }
    for (int i = 0; i < 120; i++) w[i] = 0.05f * (float)((i % 5) - 2);
    bm_ode_adjoint_params ap = {
        .batch = 4u, .dim = 8u, .hidden_dim = 6u, .n_steps = 4u,
        .scheme = BM_ODE_ADJOINT_RK4, .t0 = 0.0f, .t1 = 0.5f, .threads = 2u,
    };
    float sx0[4] = {1, 1, 1, 1}, smean[4], scov[16];
    float esp[4] = {0.05f, 0.2f, 0.1f, 0};
    bm_ode_sde_params ep = {
        .n_paths = 256u, .dim = 4u, .n_steps = 20u,
        .scheme = BM_ODE_SDE_MILSTEIN, .system = BM_ODE_SDE_GBM,
        .t0 = 0.0f, .t1 = 1.0f, .seed = 777ull + c->tid, .threads = 2u,
        .flags = BM_ODE_FLAG_ANTITHETIC,
    };
    for (int it = 0; it < 4; it++) {
        if (bm_cpu_ode_rk45_f32(y0, sp, NULL, y1, NULL, NULL, NULL, &rp,
                                NULL) != BM_OK ||
            bm_cpu_ode_stiff_f32(sy0, ssp, sy1, NULL, NULL, NULL, &stp,
                                 NULL) != BM_OK ||
            bm_cpu_ode_adjoint_f32(z0, tgt, w, z1, dz0, dw, &loss, &ap,
                                   NULL) != BM_OK ||
            bm_cpu_ode_sde_f32(sx0, esp, NULL, smean, scov, &ep, NULL) !=
                BM_OK) {
            c->fail = 1;
            return NULL;
        }
    }
    return NULL;
}

static int test_cpu_4thread_tsan(void)
{
    pthread_t th[4];
    cpu_tsan_ctx ctx[4];
    for (uint32_t i = 0u; i < 4u; i++) {
        ctx[i].tid = i;
        ctx[i].fail = 0;
        CHECK(pthread_create(&th[i], NULL, cpu_tsan_worker, &ctx[i]) == 0,
              "pthread create");
    }
    for (uint32_t i = 0u; i < 4u; i++) {
        pthread_join(th[i], NULL);
        CHECK(ctx[i].fail == 0, "cpu tsan worker %u failed", i);
    }
    return 0;
}

// ---------------------------------------------------------------------------
// Hardware Metal GPU & Whole-Machine Tests (`test_ode hw`)
// ---------------------------------------------------------------------------

static id<MTLBuffer> make_shared(id<MTLDevice> dev, size_t bytes,
                                 const void *src)
{
    id<MTLBuffer> b =
        [dev newBufferWithLength:(bytes > 0u ? bytes : 16u)
                         options:MTLResourceStorageModeShared];
    if (b != nil && src != NULL && bytes > 0u) memcpy(b.contents, src, bytes);
    return b;
}

static id<MTLBuffer> make_private_copy(id<MTLDevice> dev,
                                       id<MTLCommandQueue> q, size_t bytes,
                                       const void *src)
{
    size_t len = bytes > 0u ? bytes : 16u;
    id<MTLBuffer> prv =
        [dev newBufferWithLength:len options:MTLResourceStorageModePrivate];
    if (prv == nil) return nil;
    if (src != NULL && bytes > 0u) {
        id<MTLBuffer> stg = make_shared(dev, len, src);
        id<MTLCommandBuffer> cb = [q commandBuffer];
        id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
        [bl copyFromBuffer:stg
                 sourceOffset:0u
                     toBuffer:prv
            destinationOffset:0u
                         size:bytes];
        [bl endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
    }
    return prv;
}

static void read_private(id<MTLDevice> dev, id<MTLCommandQueue> q,
                         id<MTLBuffer> prv, size_t bytes, void *dst)
{
    id<MTLBuffer> stg =
        [dev newBufferWithLength:bytes options:MTLResourceStorageModeShared];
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
                                     size_t payload_bytes, size_t tail_bytes,
                                     const void *src)
{
    size_t tot = off + payload_bytes + tail_bytes;
    id<MTLBuffer> b =
        [dev newBufferWithLength:tot options:MTLResourceStorageModeShared];
    memset(b.contents, 0xA5, tot);
    if (src != NULL && payload_bytes > 0u) {
        memcpy((uint8_t *)b.contents + off, src, payload_bytes);
    }
    return b;
}

static int check_canaries(id<MTLBuffer> b, size_t off, size_t payload_bytes,
                          size_t tail_bytes, const char *label)
{
    const uint8_t *p = (const uint8_t *)b.contents;
    for (size_t i = 0u; i < off; i++) {
        CHECK(p[i] == 0xA5u, "%s leading canary corrupt at %zu (0x%02x)", label,
              i, p[i]);
    }
    for (size_t i = 0u; i < tail_bytes; i++) {
        CHECK(p[off + payload_bytes + i] == 0xA5u,
              "%s trailing canary corrupt at +%zu (0x%02x)", label, i,
              p[off + payload_bytes + i]);
    }
    return 0;
}

static int test_hw_create_and_split(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    char msg[256] = {0};
    bm_gpu_ode *eng = NULL;
    CHECK(bm_gpu_ode_create((__bridge void *)dev, (__bridge void *)q,
                            BM_ODE_GPU, NULL, msg, sizeof msg) == BM_ERR_ARG,
          "create NULL out");
    CHECK(bm_gpu_ode_create((__bridge void *)dev, (__bridge void *)q,
                            (bm_ode_mode)99, &eng, msg, sizeof msg) ==
              BM_ERR_ARG,
          "create bad mode");
    CHECK(bm_gpu_ode_create((__bridge void *)dev, (__bridge void *)q,
                            BM_ODE_HETERO, &eng, msg, sizeof msg) == BM_OK,
          "create hetero: %s", msg);
    CHECK(bm_gpu_ode_set_split(NULL, 0.5f) == BM_ERR_ARG, "split NULL");
    CHECK(bm_gpu_ode_set_split(eng, -0.1f) == BM_ERR_ARG, "split <0");
    CHECK(bm_gpu_ode_set_split(eng, 1.0f) == BM_ERR_ARG, "split ==1");
    CHECK(bm_gpu_ode_set_split(eng, NAN) == BM_ERR_ARG, "split NaN");
    CHECK(bm_gpu_ode_set_split(eng, 0.5f) == BM_OK, "split 0.5");
    CHECK(bm_gpu_ode_set_split(eng, 0.0f) == BM_OK, "split 0.0 reset");
    bm_gpu_ode_free(eng);
    bm_gpu_ode_free(NULL);
    return 0;
}

static int test_hw_all_kernels_parity(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    char msg[256] = {0};
    bm_gpu_ode *gpu = NULL;
    CHECK(bm_gpu_ode_create((__bridge void *)dev, (__bridge void *)q,
                            BM_ODE_GPU, &gpu, msg, sizeof msg) == BM_OK,
          "create gpu: %s", msg);

    uint64_t rng = 0x126601ull;

    // 1. RK45: kepler4, lorenz3, gen (harmonic 6D, kepler 6D, fitzhugh, lv, mlp_flow)
    {
        const uint32_t B = 65u;
        // Kepler4
        float *y0 = (float *)malloc(B * 4u * sizeof(float));
        float *sp = (float *)malloc(B * 4u * sizeof(float));
        float *y_cpu = (float *)malloc(B * 4u * sizeof(float));
        uint32_t *st_c = (uint32_t *)malloc(B * sizeof(uint32_t));
        uint32_t *sc_c = (uint32_t *)malloc(B * sizeof(uint32_t));
        for (uint32_t b = 0u; b < B; b++) {
            double e = 0.05 * (b % 8u);
            y0[b * 4u + 0u] = (float)(1.0 - e);
            y0[b * 4u + 1u] = 0.0f;
            y0[b * 4u + 2u] = 0.0f;
            y0[b * 4u + 3u] = (float)sqrt((1.0 + e) / (1.0 - e));
            sp[b * 4u + 0u] = 1.0f;
            sp[b * 4u + 1u] = 0.0f;
            sp[b * 4u + 2u] = 0.001f * (b % 3u);
            sp[b * 4u + 3u] = 0.0f;
        }
        bm_ode_rk45_params pr = {
            .batch = B, .dim = 4u, .method = BM_ODE_RK45_DOPRI5,
            .system = BM_ODE_SYS_KEPLER, .max_steps = 10000u,
            .t0 = 0.0f, .t1 = 10.0f, .h_init = 0.0f,
            .h_min = 1e-6f, .h_max = 0.25f, .rtol = 1e-6f, .atol = 1e-8f,
        };
        id<MTLBuffer> by0 = make_shared(dev, B * 4u * 4u, y0);
        id<MTLBuffer> bsp = make_shared(dev, B * 4u * 4u, sp);
        id<MTLBuffer> by1 = make_shared(dev, B * 4u * 4u, NULL);
        id<MTLBuffer> bsteps = make_shared(dev, B * 4u, NULL);
        id<MTLBuffer> bstat = make_shared(dev, B * 4u, NULL);
        for (int m = 0; m < 2; m++) {
            pr.method = (m == 0) ? BM_ODE_RK45_DOPRI5 : BM_ODE_RK45_TSIT5;
            CHECK(bm_cpu_ode_rk45_f32(y0, sp, NULL, y_cpu, sc_c, NULL, st_c,
                                      &pr, NULL) == BM_OK,
                  "cpu kepler4");
            bm_ode_info gi;
            CHECK(bm_gpu_ode_rk45_f32(gpu, (__bridge void *)by0,
                                      (__bridge void *)bsp, NULL,
                                      (__bridge void *)by1,
                                      (__bridge void *)bsteps, NULL,
                                      (__bridge void *)bstat, &pr, &gi) ==
                      BM_OK,
                  "gpu kepler4");
            CHECK(gi.converged_count == B && gi.gpu_batch == B,
                  "gpu kepler4 info");
            double rl = rel_l2_f32((const float *)by1.contents, y_cpu, B * 4u);
            CHECK(rl < 2e-5, "gpu vs cpu kepler4 m=%d rel_l2=%.3e", m, rl);
        }
        free(y0);
        free(sp);
        free(y_cpu);
        free(st_c);
        free(sc_c);

        // Lorenz3
        float ly0[3 * 33], lsp[4 * 33], lyc[3 * 33];
        for (uint32_t b = 0u; b < 33u; b++) {
            ly0[b * 3u + 0u] = 1.0f + 0.1f * b;
            ly0[b * 3u + 1u] = 1.0f;
            ly0[b * 3u + 2u] = 1.0f;
            lsp[b * 4u + 0u] = 10.0f;
            lsp[b * 4u + 1u] = 28.0f;
            lsp[b * 4u + 2u] = 8.0f / 3.0f;
            lsp[b * 4u + 3u] = 0.0f;
        }
        bm_ode_rk45_params lpr = {
            .batch = 33u, .dim = 3u, .method = BM_ODE_RK45_TSIT5,
            .system = BM_ODE_SYS_LORENZ, .max_steps = 5000u,
            .t0 = 0.0f, .t1 = 1.5f, .h_init = 0.0f,
            .h_min = 1e-6f, .h_max = 0.1f, .rtol = 1e-6f, .atol = 1e-8f,
        };
        CHECK(bm_cpu_ode_rk45_f32(ly0, lsp, NULL, lyc, NULL, NULL, NULL, &lpr,
                                  NULL) == BM_OK,
              "cpu lorenz");
        id<MTLBuffer> bly0 = make_shared(dev, sizeof ly0, ly0);
        id<MTLBuffer> blsp = make_shared(dev, sizeof lsp, lsp);
        id<MTLBuffer> bly1 = make_shared(dev, sizeof ly0, NULL);
        CHECK(bm_gpu_ode_rk45_f32(gpu, (__bridge void *)bly0,
                                  (__bridge void *)blsp, NULL,
                                  (__bridge void *)bly1, NULL, NULL, NULL, &lpr,
                                  NULL) == BM_OK,
              "gpu lorenz");
        CHECK(rel_l2_f32((const float *)bly1.contents, lyc, 99u) < 2e-5,
              "gpu vs cpu lorenz");

        // Gen kernel: MLP_FLOW (D=8, H=12) + HARMONIC (D=6)
        const uint32_t MD = 8u, MH = 12u, MB = 19u;
        size_t nw = bm_ode_mlp_weight_count(MD, MH);
        float *mw = (float *)malloc(nw * sizeof(float));
        float *my0 = (float *)malloc(MB * MD * sizeof(float));
        float *myc = (float *)malloc(MB * MD * sizeof(float));
        for (size_t i = 0u; i < nw; i++) mw[i] = rng_sym(&rng, 0.25f);
        for (uint32_t i = 0u; i < MB * MD; i++) my0[i] = rng_sym(&rng, 0.8f);
        bm_ode_rk45_params mpr = {
            .batch = MB, .dim = MD, .method = BM_ODE_RK45_DOPRI5,
            .system = BM_ODE_SYS_MLP_FLOW, .mlp_hidden = MH, .max_steps = 2000u,
            .t0 = 0.0f, .t1 = 1.0f, .h_init = 0.0f,
            .h_min = 1e-6f, .h_max = 0.2f, .rtol = 1e-6f, .atol = 1e-8f,
        };
        CHECK(bm_cpu_ode_rk45_f32(my0, NULL, mw, myc, NULL, NULL, NULL, &mpr,
                                  NULL) == BM_OK,
              "cpu mlp flow");
        id<MTLBuffer> bmy0 = make_shared(dev, MB * MD * 4u, my0);
        id<MTLBuffer> bmw = make_shared(dev, nw * 4u, mw);
        id<MTLBuffer> bmy1 = make_shared(dev, MB * MD * 4u, NULL);
        CHECK(bm_gpu_ode_rk45_f32(gpu, (__bridge void *)bmy0, NULL,
                                  (__bridge void *)bmw, (__bridge void *)bmy1,
                                  NULL, NULL, NULL, &mpr, NULL) == BM_OK,
              "gpu mlp flow");
        CHECK(rel_l2_f32((const float *)bmy1.contents, myc, MB * MD) < 1e-5,
              "gpu vs cpu mlp flow");
        free(mw);
        free(my0);
        free(myc);
    }

    // 2. Stiff: small (Robertson D=3, VDP D=2), sg16 (Chain D=5, 16), sg32 (Chain D=17, 32)
    //    across ROS4, SDIRK34, and FD_JACOBIAN
    {
        // Robertson D=3
        float y0[3 * 33], sp[4] = {0.04f, 3e7f, 1e4f, 0.0f}, yc[3 * 33];
        for (uint32_t b = 0u; b < 33u; b++) {
            y0[b * 3u + 0u] = 1.0f - 0.005f * b;
            y0[b * 3u + 1u] = 0.0f;
            y0[b * 3u + 2u] = 0.005f * b;
        }
        bm_ode_stiff_params pr = {
            .batch = 33u, .dim = 3u, .method = BM_ODE_STIFF_ROS4,
            .system = BM_ODE_STIFF_ROBERTSON, .max_steps = 5000u,
            .t0 = 0.0f, .t1 = 10000.0f, .h_init = 1e-4f,
            .h_min = 1e-7f, .h_max = 1000.0f, .rtol = 1e-5f, .atol = 1e-8f,
            .flags = BM_ODE_FLAG_SHARED_PARAMS,
        };
        id<MTLBuffer> by0 = make_shared(dev, sizeof y0, y0);
        id<MTLBuffer> bsp = make_shared(dev, sizeof sp, sp);
        id<MTLBuffer> by1 = make_shared(dev, sizeof y0, NULL);
        for (int m = 0; m < 2; m++) {
            for (int fd = 0; fd < 2; fd++) {
                pr.method = (m == 0) ? BM_ODE_STIFF_ROS4 : BM_ODE_STIFF_SDIRK34;
                pr.flags = BM_ODE_FLAG_SHARED_PARAMS |
                           (fd ? BM_ODE_FLAG_FD_JACOBIAN : 0u);
                CHECK(bm_cpu_ode_stiff_f32(y0, sp, yc, NULL, NULL, NULL, &pr,
                                           NULL) == BM_OK,
                      "cpu rob");
                CHECK(bm_gpu_ode_stiff_f32(gpu, (__bridge void *)by0,
                                           (__bridge void *)bsp,
                                           (__bridge void *)by1, NULL, NULL,
                                           NULL, &pr, NULL) == BM_OK,
                      "gpu rob m=%d fd=%d", m, fd);
                double rl = rel_l2_f32((const float *)by1.contents, yc, 99u);
                CHECK(rl < 2e-4, "gpu vs cpu rob m=%d fd=%d rl=%.3e", m, fd,
                      rl);
            }
        }

        // Chain across D = 4 (small), 5 & 16 (sg16), 17 & 32 (sg32)
        uint32_t cdims[5] = {4u, 5u, 16u, 17u, 32u};
        float csp[4] = {0.8f, 120.0f, 0.15f, 0.2f};
        id<MTLBuffer> bcsp = make_shared(dev, sizeof csp, csp);
        for (int di = 0; di < 5; di++) {
            uint32_t D = cdims[di], B = 17u;
            float *cy0 = (float *)malloc(B * D * sizeof(float));
            float *cyc = (float *)malloc(B * D * sizeof(float));
            for (uint32_t b = 0u; b < B; b++) {
                for (uint32_t d = 0u; d < D; d++) {
                    cy0[b * D + d] = 0.4f * cosf(0.3f * (float)(b + d + 1u));
                }
            }
            id<MTLBuffer> bcy0 = make_shared(dev, B * D * 4u, cy0);
            id<MTLBuffer> bcy1 = make_shared(dev, B * D * 4u, NULL);
            for (int m = 0; m < 2; m++) {
                bm_ode_stiff_params pc = {
                    .batch = B, .dim = D,
                    .method =
                        (m == 0) ? BM_ODE_STIFF_ROS4 : BM_ODE_STIFF_SDIRK34,
                    .system = BM_ODE_STIFF_CHAIN, .max_steps = 5000u,
                    .t0 = 0.0f, .t1 = 0.5f, .h_init = 1e-3f,
                    .h_min = 1e-7f, .h_max = 0.1f, .rtol = 1e-5f, .atol = 1e-7f,
                    .flags = BM_ODE_FLAG_SHARED_PARAMS |
                             ((di == 2 && m == 0) ? BM_ODE_FLAG_FD_JACOBIAN
                                                  : 0u),
                };
                CHECK(bm_cpu_ode_stiff_f32(cy0, csp, cyc, NULL, NULL, NULL, &pc,
                                           NULL) == BM_OK,
                      "cpu chain D=%u m=%d", D, m);
                CHECK(bm_gpu_ode_stiff_f32(gpu, (__bridge void *)bcy0,
                                           (__bridge void *)bcsp,
                                           (__bridge void *)bcy1, NULL, NULL,
                                           NULL, &pc, NULL) == BM_OK,
                      "gpu chain D=%u m=%d", D, m);
                double rl =
                    rel_l2_f32((const float *)bcy1.contents, cyc, B * D);
                CHECK(rl < 2e-4, "gpu vs cpu chain D=%u m=%d rl=%.3e", D, m,
                      rl);
            }
            free(cy0);
            free(cyc);
        }
    }

    // 3. Adjoint: adj_sgm64 padded (D=13, H=19 and the unaligned shapes below),
    //    adj_sgm64 (D=64, H=64), adj_sgm128 square (D=128, H=128) &
    //    non-square (D=96, H=72).
    {
        uint32_t cfgs[8][3] = {
            {17u, 13u, 19u},
            {17u, 5u, 6u},
            {17u, 6u, 13u},
            {17u, 20u, 26u},
            {17u, 26u, 30u},
            {33u, 64u, 64u},
            {19u, 128u, 128u},
            {33u, 96u, 72u},
        };
        for (int ci = 0; ci < 8; ci++) {
            uint32_t B = cfgs[ci][0], D = cfgs[ci][1], H = cfgs[ci][2];
            size_t nw = bm_ode_mlp_weight_count(D, H);
            float *z0 = (float *)malloc(B * D * sizeof(float));
            float *tgt = (float *)malloc(B * D * sizeof(float));
            float *w = (float *)malloc(nw * sizeof(float));
            float *z1c = (float *)malloc(B * D * sizeof(float));
            float *dz0c = (float *)malloc(B * D * sizeof(float));
            float *dwc = (float *)malloc(nw * sizeof(float));
            for (size_t i = 0u; i < (size_t)B * D; i++) {
                z0[i] = rng_sym(&rng, 0.5f);
                tgt[i] = rng_sym(&rng, 0.5f);
            }
            for (size_t i = 0u; i < nw; i++) {
                w[i] = rng_sym(&rng, 0.15f / sqrtf((float)H));
            }
            id<MTLBuffer> bz0 = make_shared(dev, B * D * 4u, z0);
            id<MTLBuffer> btgt = make_shared(dev, B * D * 4u, tgt);
            id<MTLBuffer> bw = make_shared(dev, nw * 4u, w);
            id<MTLBuffer> bz1 = make_shared(dev, B * D * 4u, NULL);
            id<MTLBuffer> bdz0 = make_shared(dev, B * D * 4u, NULL);
            id<MTLBuffer> bdw = make_shared(dev, nw * 4u, NULL);
            id<MTLBuffer> bloss = make_shared(dev, 4u, NULL);

            for (int sc = 0; sc < 2; sc++) {
                bm_ode_adjoint_params ap = {
                    .batch = B, .dim = D, .hidden_dim = H, .n_steps = 8u,
                    .scheme =
                        (sc == 0) ? BM_ODE_ADJOINT_RK4 : BM_ODE_ADJOINT_MIDPOINT,
                    .t0 = 0.0f, .t1 = 0.5f,
                };
                float lc = 0.0f;
                CHECK(bm_cpu_ode_adjoint_f32(z0, tgt, w, z1c, dz0c, dwc, &lc,
                                             &ap, NULL) == BM_OK,
                      "cpu adj ci=%d sc=%d", ci, sc);
                bm_ode_info gi;
                CHECK(bm_gpu_ode_adjoint_f32(
                          gpu, (__bridge void *)bz0, (__bridge void *)btgt,
                          (__bridge void *)bw, (__bridge void *)bz1,
                          (__bridge void *)bdz0, (__bridge void *)bdw,
                          (__bridge void *)bloss, &ap, &gi) == BM_OK,
                      "gpu adj ci=%d sc=%d", ci, sc);
                double rz1 =
                    rel_l2_f32((const float *)bz1.contents, z1c, B * D);
                double rdz =
                    rel_l2_f32((const float *)bdz0.contents, dz0c, B * D);
                double rdw = rel_l2_f32((const float *)bdw.contents, dwc, nw);
                float lg = *(const float *)bloss.contents;
                CHECK(rz1 < 1e-4, "adj z1 ci=%d sc=%d rl=%.3e", ci, sc, rz1);
                CHECK(rdz < 2e-4, "adj dz0 ci=%d sc=%d rl=%.3e", ci, sc, rdz);
                CHECK(rdw < 2e-4, "adj dw ci=%d sc=%d rl=%.3e", ci, sc, rdw);
                CHECK(fabsf(lg - lc) < 1e-5f, "adj loss ci=%d sc=%d", ci, sc);
            }
            free(z0);
            free(tgt);
            free(w);
            free(z1c);
            free(dz0c);
            free(dwc);
        }
    }

    // 4. SDE: sde_d4 (D=4 all 5 systems) and sde_gen (D=8, D=13)
    {
        uint32_t sdims[3] = {4u, 8u, 13u};
        float sp[4] = {0.06f, 0.25f, 0.12f, 0.0f};
        for (int si = 0; si < 3; si++) {
            uint32_t D = sdims[si], Np = 1024u;
            float x0[16], mc[16], cc[256];
            for (uint32_t d = 0u; d < D; d++) x0[d] = 1.0f + 0.05f * d;
            float *xc = (float *)malloc((size_t)Np * D * sizeof(float));
            bm_ode_sde_params ep = {
                .n_paths = Np, .dim = D, .n_steps = 40u,
                .scheme = BM_ODE_SDE_MILSTEIN, .system = BM_ODE_SDE_GBM,
                .t0 = 0.0f, .t1 = 1.0f, .seed = 0x126900ull + (uint64_t)si,
                .flags = BM_ODE_FLAG_ANTITHETIC,
            };
            CHECK(bm_cpu_ode_sde_f32(x0, sp, xc, mc, cc, &ep, NULL) == BM_OK,
                  "cpu sde D=%u", D);
            id<MTLBuffer> bx0 = make_shared(dev, D * 4u, x0);
            id<MTLBuffer> bsp = make_shared(dev, 16u, sp);
            id<MTLBuffer> bxo = make_shared(dev, (size_t)Np * D * 4u, NULL);
            id<MTLBuffer> bm = make_shared(dev, D * 4u, NULL);
            id<MTLBuffer> bc = make_shared(dev, (size_t)D * D * 4u, NULL);
            CHECK(bm_gpu_ode_sde_f32(gpu, (__bridge void *)bx0,
                                     (__bridge void *)bsp, (__bridge void *)bxo,
                                     (__bridge void *)bm, (__bridge void *)bc,
                                     &ep, NULL) == BM_OK,
                  "gpu sde D=%u", D);
            CHECK(rel_l2_f32((const float *)bxo.contents, xc, (size_t)Np * D) <
                      1e-5,
                  "gpu vs cpu sde xout D=%u", D);
            CHECK(rel_l2_f32((const float *)bm.contents, mc, D) < 1e-5,
                  "gpu vs cpu sde mean D=%u", D);
            CHECK(rel_l2_f32((const float *)bc.contents, cc, (size_t)D * D) <
                      1e-4,
                  "gpu vs cpu sde cov D=%u", D);
            free(xc);
        }
    }

    // 5. df_from_u32 precision past 2^24 (16,777,218 paths, 1 step, D=1, x_out=NULL)
    {
        float x0[1] = {1.0f};
        float sp[4] = {0.1f, 0.2f, 0.0f, 0.0f};
        id<MTLBuffer> bx0 = make_shared(dev, 4u, x0);
        id<MTLBuffer> bsp = make_shared(dev, 16u, sp);
        id<MTLBuffer> bm = make_shared(dev, 4u, NULL);
        id<MTLBuffer> bc = make_shared(dev, 4u, NULL);
        bm_ode_sde_params ep = {
            .n_paths = 16777218u, .dim = 1u, .n_steps = 1u,
            .scheme = BM_ODE_SDE_EULER_MARUYAMA, .system = BM_ODE_SDE_GBM,
            .t0 = 0.0f, .t1 = 0.1f, .seed = 0x16777218ull,
            .flags = BM_ODE_FLAG_ANTITHETIC,
        };
        CHECK(bm_gpu_ode_sde_f32(gpu, (__bridge void *)bx0,
                                 (__bridge void *)bsp, NULL,
                                 (__bridge void *)bm, (__bridge void *)bc, &ep,
                                 NULL) == BM_OK,
              "df_from_u32 >2^24 paths");
        // For antithetic 1-step EM GBM: E[X] = x0*(1 + mu*dt) = 1.01 EXACTLY!
        // Because +Z and -Z cancel to zero! So any float32 truncation of
        // 16777218 -> 16777216 in the denominator would shift mean by 2/16777218!
        float got_m = *(const float *)bm.contents;
        CHECK(fabsf(got_m - 1.01f) < 1e-6f,
              "df_from_u32 >2^24 exact mean got=%.8f exp=1.01", got_m);
    }

    bm_gpu_ode_free(gpu);
    return 0;
}

static int test_hw_distinct_summary_errors(id<MTLDevice> dev,
                                           id<MTLCommandQueue> q)
{
    char msg[256] = {0};
    bm_gpu_ode *gpu = NULL;
    CHECK(bm_gpu_ode_create((__bridge void *)dev, (__bridge void *)q,
                            BM_ODE_GPU, &gpu, msg, sizeof msg) == BM_OK,
          "create gpu: %s", msg);

    // RK45: NaN -> summary[3] == 1.0f; huge > 1e12 -> summary[3] == 2.0f
    {
        float y_nf[4] = {NAN, 0, 0, 1};
        float y_rg[4] = {2e12f, 0, 0, 1};
        float sp[4] = {1.0f, 0, 0, 0};
        id<MTLBuffer> bsp = make_shared(dev, 16u, sp);
        id<MTLBuffer> by1 = make_shared(dev, 16u, NULL);
        id<MTLBuffer> bsum = make_shared(dev, 16u, NULL);
        bm_ode_rk45_params pr = {
            .batch = 1u, .dim = 4u, .method = BM_ODE_RK45_DOPRI5,
            .system = BM_ODE_SYS_KEPLER, .max_steps = 100u,
            .t0 = 0.0f, .t1 = 1.0f, .h_init = 0.01f,
            .h_min = 1e-6f, .h_max = 0.1f, .rtol = 1e-5f, .atol = 1e-7f,
            .flags = BM_ODE_FLAG_SHARED_PARAMS,
        };
        id<MTLBuffer> bnf = make_shared(dev, 16u, y_nf);
        id<MTLBuffer> brg = make_shared(dev, 16u, y_rg);
        CHECK(bm_gpu_ode_rk45_f32(gpu, (__bridge void *)bnf,
                                  (__bridge void *)bsp, NULL,
                                  (__bridge void *)by1, NULL, NULL, NULL, &pr,
                                  NULL) == BM_ERR_NONFINITE,
              "gpu rk45 nonfinite");
        CHECK(bm_gpu_ode_rk45_f32(gpu, (__bridge void *)brg,
                                  (__bridge void *)bsp, NULL,
                                  (__bridge void *)by1, NULL, NULL, NULL, &pr,
                                  NULL) == BM_ERR_RANGE,
              "gpu rk45 range");

        // _encode summary_out[3] distinct codes
        id<MTLCommandBuffer> cb = [q commandBuffer];
        CHECK(bm_gpu_ode_rk45_f32_encode(
                  gpu, (__bridge void *)cb, (__bridge void *)bnf, 0u,
                  (__bridge void *)bsp, 0u, NULL, 0u, (__bridge void *)by1, 0u,
                  NULL, 0u, NULL, 0u, NULL, 0u, (__bridge void *)bsum, 0u,
                  &pr) == BM_OK,
              "encode rk45 nf");
        [cb commit];
        [cb waitUntilCompleted];
        CHECK(((const float *)bsum.contents)[3] == 1.0f,
              "encode rk45 summary[3]==1.0f");

        cb = [q commandBuffer];
        CHECK(bm_gpu_ode_rk45_f32_encode(
                  gpu, (__bridge void *)cb, (__bridge void *)brg, 0u,
                  (__bridge void *)bsp, 0u, NULL, 0u, (__bridge void *)by1, 0u,
                  NULL, 0u, NULL, 0u, NULL, 0u, (__bridge void *)bsum, 0u,
                  &pr) == BM_OK,
              "encode rk45 rg");
        [cb commit];
        [cb waitUntilCompleted];
        CHECK(((const float *)bsum.contents)[3] == 2.0f,
              "encode rk45 summary[3]==2.0f");
    }

    // Stiff, Adjoint, SDE distinct error checks on sync GPU
    {
        float sy_nf[3] = {NAN, 0, 0}, sy_rg[3] = {2e12f, 0, 0};
        float ssp[4] = {0.04f, 3e7f, 1e4f, 0};
        id<MTLBuffer> bsp = make_shared(dev, 16u, ssp);
        id<MTLBuffer> by1 = make_shared(dev, 12u, NULL);
        id<MTLBuffer> bnf = make_shared(dev, 12u, sy_nf);
        id<MTLBuffer> brg = make_shared(dev, 12u, sy_rg);
        bm_ode_stiff_params pr = {
            .batch = 1u, .dim = 3u, .method = BM_ODE_STIFF_ROS4,
            .system = BM_ODE_STIFF_ROBERTSON, .max_steps = 100u,
            .t0 = 0.0f, .t1 = 1.0f, .h_init = 1e-3f,
            .h_min = 1e-6f, .h_max = 1.0f, .rtol = 1e-5f, .atol = 1e-7f,
            .flags = BM_ODE_FLAG_SHARED_PARAMS,
        };
        CHECK(bm_gpu_ode_stiff_f32(gpu, (__bridge void *)bnf,
                                   (__bridge void *)bsp, (__bridge void *)by1,
                                   NULL, NULL, NULL, &pr, NULL) ==
                  BM_ERR_NONFINITE,
              "gpu stiff nf");
        CHECK(bm_gpu_ode_stiff_f32(gpu, (__bridge void *)brg,
                                   (__bridge void *)bsp, (__bridge void *)by1,
                                   NULL, NULL, NULL, &pr, NULL) == BM_ERR_RANGE,
              "gpu stiff range");

        // Adjoint nonfinite & range
        size_t nw = bm_ode_mlp_weight_count(4u, 4u);
        float z_nf[4] = {NAN, 0, 0, 0}, z_rg[4] = {2e12f, 0, 0, 0};
        float tgt[4] = {0, 0, 0, 0}, w[44] = {0};
        id<MTLBuffer> bt = make_shared(dev, 16u, tgt);
        id<MTLBuffer> bw = make_shared(dev, nw * 4u, w);
        id<MTLBuffer> bz1 = make_shared(dev, 16u, NULL);
        id<MTLBuffer> bdw = make_shared(dev, nw * 4u, NULL);
        id<MTLBuffer> bznf = make_shared(dev, 16u, z_nf);
        id<MTLBuffer> bzrg = make_shared(dev, 16u, z_rg);
        bm_ode_adjoint_params ap = {
            .batch = 1u, .dim = 4u, .hidden_dim = 4u, .n_steps = 2u,
            .scheme = BM_ODE_ADJOINT_RK4, .t0 = 0.0f, .t1 = 0.5f,
        };
        CHECK(bm_gpu_ode_adjoint_f32(gpu, (__bridge void *)bznf,
                                     (__bridge void *)bt, (__bridge void *)bw,
                                     (__bridge void *)bz1, NULL,
                                     (__bridge void *)bdw, NULL, &ap, NULL) ==
                  BM_ERR_NONFINITE,
              "gpu adj nf");
        CHECK(bm_gpu_ode_adjoint_f32(gpu, (__bridge void *)bzrg,
                                     (__bridge void *)bt, (__bridge void *)bw,
                                     (__bridge void *)bz1, NULL,
                                     (__bridge void *)bdw, NULL, &ap, NULL) ==
                  BM_ERR_RANGE,
              "gpu adj range");

        // SDE nonfinite & range (negative sigma -> BM_ERR_RANGE)
        float sx[2] = {1.0f, 1.0f}, esp_nf[4] = {NAN, 0.2f, 0, 0},
              esp_rg[4] = {0.1f, -0.2f, 0, 0};
        id<MTLBuffer> bsx = make_shared(dev, 8u, sx);
        id<MTLBuffer> bsnf = make_shared(dev, 16u, esp_nf);
        id<MTLBuffer> bsrg = make_shared(dev, 16u, esp_rg);
        id<MTLBuffer> bsm = make_shared(dev, 8u, NULL);
        bm_ode_sde_params ep = {
            .n_paths = 4u, .dim = 2u, .n_steps = 4u,
            .scheme = BM_ODE_SDE_MILSTEIN, .system = BM_ODE_SDE_GBM,
            .t0 = 0.0f, .t1 = 1.0f, .seed = 1ull,
        };
        CHECK(bm_gpu_ode_sde_f32(gpu, (__bridge void *)bsx,
                                 (__bridge void *)bsnf, NULL,
                                 (__bridge void *)bsm, NULL, &ep, NULL) ==
                  BM_ERR_NONFINITE,
              "gpu sde nf");
        CHECK(bm_gpu_ode_sde_f32(gpu, (__bridge void *)bsx,
                                 (__bridge void *)bsrg, NULL,
                                 (__bridge void *)bsm, NULL, &ep, NULL) ==
                  BM_ERR_RANGE,
              "gpu sde range");
    }

    bm_gpu_ode_free(gpu);
    return 0;
}

static int test_hw_private_buffer_matrix(id<MTLDevice> dev,
                                         id<MTLCommandQueue> q)
{
    char msg[256] = {0};
    bm_gpu_ode *e_gpu = NULL, *e_auto = NULL, *e_cpu = NULL, *e_het = NULL;
    CHECK(bm_gpu_ode_create((__bridge void *)dev, (__bridge void *)q,
                            BM_ODE_GPU, &e_gpu, msg, sizeof msg) == BM_OK,
          "gpu");
    CHECK(bm_gpu_ode_create((__bridge void *)dev, (__bridge void *)q,
                            BM_ODE_AUTO, &e_auto, msg, sizeof msg) == BM_OK,
          "auto");
    CHECK(bm_gpu_ode_create((__bridge void *)dev, (__bridge void *)q,
                            BM_ODE_CPU, &e_cpu, msg, sizeof msg) == BM_OK,
          "cpu");
    CHECK(bm_gpu_ode_create((__bridge void *)dev, (__bridge void *)q,
                            BM_ODE_HETERO, &e_het, msg, sizeof msg) == BM_OK,
          "het");

    // Test BOTH minimal 1-trajectory (B=1) AND normal (B=33) across ALL 4 pillars!
    uint32_t batches[2] = {1u, 33u};
    for (int bi = 0; bi < 2; bi++) {
        uint32_t B = batches[bi];

        // Pillar 1: RK45 (all 6 slots: y0, sp, y1, steps, rej, stat)
        {
            float y0[33 * 4], yc[33 * 4], ygot[33 * 4], sp[4] = {1.0f, 0, 0, 0};
            for (uint32_t b = 0u; b < B; b++) {
                y0[b * 4u + 0u] = 1.0f;
                y0[b * 4u + 1u] = 0.0f;
                y0[b * 4u + 2u] = 0.0f;
                y0[b * 4u + 3u] = 1.0f;
            }
            bm_ode_rk45_params pr = {
                .batch = B, .dim = 4u, .method = BM_ODE_RK45_DOPRI5,
                .system = BM_ODE_SYS_KEPLER, .max_steps = 2000u,
                .t0 = 0.0f, .t1 = 2.0f, .h_init = 0.0f,
                .h_min = 1e-6f, .h_max = 0.2f, .rtol = 1e-5f, .atol = 1e-7f,
                .flags = BM_ODE_FLAG_SHARED_PARAMS,
            };
            CHECK(bm_cpu_ode_rk45_f32(y0, sp, NULL, yc, NULL, NULL, NULL, &pr,
                                      NULL) == BM_OK,
                  "priv rk45 ref");
            id<MTLBuffer> sh[6] = {
                make_shared(dev, B * 16u, y0), make_shared(dev, 16u, sp),
                make_shared(dev, B * 16u, NULL), make_shared(dev, B * 4u, NULL),
                make_shared(dev, B * 4u, NULL), make_shared(dev, B * 4u, NULL),
            };
            id<MTLBuffer> pv[6] = {
                make_private_copy(dev, q, B * 16u, y0),
                make_private_copy(dev, q, 16u, sp),
                make_private_copy(dev, q, B * 16u, NULL),
                make_private_copy(dev, q, B * 4u, NULL),
                make_private_copy(dev, q, B * 4u, NULL),
                make_private_copy(dev, q, B * 4u, NULL),
            };
            // Every single slot private must fail on CPU and HETERO
            for (int slot = 0; slot < 6; slot++) {
                id<MTLBuffer> b[6];
                for (int k = 0; k < 6; k++) b[k] = (k == slot) ? pv[k] : sh[k];
                CHECK(bm_gpu_ode_rk45_f32(
                          e_cpu, (__bridge void *)b[0], (__bridge void *)b[1],
                          NULL, (__bridge void *)b[2], (__bridge void *)b[3],
                          (__bridge void *)b[4], (__bridge void *)b[5], &pr,
                          NULL) == BM_ERR_ARG,
                      "rk45 cpu reject priv slot=%d B=%u", slot, B);
                CHECK(bm_gpu_ode_rk45_f32(
                          e_het, (__bridge void *)b[0], (__bridge void *)b[1],
                          NULL, (__bridge void *)b[2], (__bridge void *)b[3],
                          (__bridge void *)b[4], (__bridge void *)b[5], &pr,
                          NULL) == BM_ERR_ARG,
                      "rk45 het reject priv slot=%d B=%u", slot, B);
            }
            // All-private must succeed on GPU and AUTO (even at B=1!)
            bm_gpu_ode *ok_engs[2] = {e_gpu, e_auto};
            for (int ei = 0; ei < 2; ei++) {
                CHECK(bm_gpu_ode_rk45_f32(
                          ok_engs[ei], (__bridge void *)pv[0],
                          (__bridge void *)pv[1], NULL, (__bridge void *)pv[2],
                          (__bridge void *)pv[3], (__bridge void *)pv[4],
                          (__bridge void *)pv[5], &pr, NULL) == BM_OK,
                      "rk45 all-priv ei=%d B=%u", ei, B);
                read_private(dev, q, pv[2], B * 16u, ygot);
                CHECK(rel_l2_f32(ygot, yc, B * 4u) < 2e-5,
                      "rk45 all-priv parity ei=%d B=%u", ei, B);
            }
        }

        // Pillar 2: Stiff (all 6 slots: y0, sp, y1, steps, rej, stat)
        {
            float y0[33 * 3], yc[33 * 3], ygot[33 * 3],
                sp[4] = {0.04f, 3e7f, 1e4f, 0};
            for (uint32_t b = 0u; b < B; b++) {
                y0[b * 3u + 0u] = 1.0f;
                y0[b * 3u + 1u] = 0.0f;
                y0[b * 3u + 2u] = 0.0f;
            }
            bm_ode_stiff_params pr = {
                .batch = B, .dim = 3u, .method = BM_ODE_STIFF_ROS4,
                .system = BM_ODE_STIFF_ROBERTSON, .max_steps = 2000u,
                .t0 = 0.0f, .t1 = 100.0f, .h_init = 1e-4f,
                .h_min = 1e-7f, .h_max = 50.0f, .rtol = 1e-5f, .atol = 1e-7f,
                .flags = BM_ODE_FLAG_SHARED_PARAMS,
            };
            CHECK(bm_cpu_ode_stiff_f32(y0, sp, yc, NULL, NULL, NULL, &pr,
                                       NULL) == BM_OK,
                  "priv stiff ref");
            id<MTLBuffer> sh[6] = {
                make_shared(dev, B * 12u, y0), make_shared(dev, 16u, sp),
                make_shared(dev, B * 12u, NULL), make_shared(dev, B * 4u, NULL),
                make_shared(dev, B * 4u, NULL), make_shared(dev, B * 4u, NULL),
            };
            id<MTLBuffer> pv[6] = {
                make_private_copy(dev, q, B * 12u, y0),
                make_private_copy(dev, q, 16u, sp),
                make_private_copy(dev, q, B * 12u, NULL),
                make_private_copy(dev, q, B * 4u, NULL),
                make_private_copy(dev, q, B * 4u, NULL),
                make_private_copy(dev, q, B * 4u, NULL),
            };
            for (int slot = 0; slot < 6; slot++) {
                id<MTLBuffer> b[6];
                for (int k = 0; k < 6; k++) b[k] = (k == slot) ? pv[k] : sh[k];
                CHECK(bm_gpu_ode_stiff_f32(
                          e_cpu, (__bridge void *)b[0], (__bridge void *)b[1],
                          (__bridge void *)b[2], (__bridge void *)b[3],
                          (__bridge void *)b[4], (__bridge void *)b[5], &pr,
                          NULL) == BM_ERR_ARG,
                      "stiff cpu reject priv slot=%d B=%u", slot, B);
                CHECK(bm_gpu_ode_stiff_f32(
                          e_het, (__bridge void *)b[0], (__bridge void *)b[1],
                          (__bridge void *)b[2], (__bridge void *)b[3],
                          (__bridge void *)b[4], (__bridge void *)b[5], &pr,
                          NULL) == BM_ERR_ARG,
                      "stiff het reject priv slot=%d B=%u", slot, B);
            }
            bm_gpu_ode *ok_engs[2] = {e_gpu, e_auto};
            for (int ei = 0; ei < 2; ei++) {
                CHECK(bm_gpu_ode_stiff_f32(
                          ok_engs[ei], (__bridge void *)pv[0],
                          (__bridge void *)pv[1], (__bridge void *)pv[2],
                          (__bridge void *)pv[3], (__bridge void *)pv[4],
                          (__bridge void *)pv[5], &pr, NULL) == BM_OK,
                      "stiff all-priv ei=%d B=%u", ei, B);
                read_private(dev, q, pv[2], B * 12u, ygot);
                CHECK(rel_l2_f32(ygot, yc, B * 3u) < 2e-4,
                      "stiff all-priv parity ei=%d B=%u", ei, B);
            }
        }

        // Pillar 3: Adjoint (all 7 slots: z0, tgt, w, z1, dz0, dw, loss)
        {
            const uint32_t D = 8u, H = 8u;
            size_t nw = bm_ode_mlp_weight_count(D, H);
            float z0[33 * 8], tgt[33 * 8], z1c[33 * 8], z1g[33 * 8];
            float w[256], dwc[256], dwg[256];
            for (uint32_t i = 0u; i < B * D; i++) {
                z0[i] = 0.1f * (float)(i % 5u);
                tgt[i] = 0.2f;
            }
            for (size_t i = 0u; i < nw; i++) w[i] = 0.05f * (float)((int)(i % 3u) - 1);
            bm_ode_adjoint_params ap = {
                .batch = B, .dim = D, .hidden_dim = H, .n_steps = 4u,
                .scheme = BM_ODE_ADJOINT_RK4, .t0 = 0.0f, .t1 = 0.5f,
            };
            CHECK(bm_cpu_ode_adjoint_f32(z0, tgt, w, z1c, NULL, dwc, NULL, &ap,
                                         NULL) == BM_OK,
                  "priv adj ref");
            id<MTLBuffer> sh[7] = {
                make_shared(dev, B * D * 4u, z0),
                make_shared(dev, B * D * 4u, tgt),
                make_shared(dev, nw * 4u, w),
                make_shared(dev, B * D * 4u, NULL),
                make_shared(dev, B * D * 4u, NULL),
                make_shared(dev, nw * 4u, NULL),
                make_shared(dev, 4u, NULL),
            };
            id<MTLBuffer> pv[7] = {
                make_private_copy(dev, q, B * D * 4u, z0),
                make_private_copy(dev, q, B * D * 4u, tgt),
                make_private_copy(dev, q, nw * 4u, w),
                make_private_copy(dev, q, B * D * 4u, NULL),
                make_private_copy(dev, q, B * D * 4u, NULL),
                make_private_copy(dev, q, nw * 4u, NULL),
                make_private_copy(dev, q, 4u, NULL),
            };
            for (int slot = 0; slot < 7; slot++) {
                id<MTLBuffer> b[7];
                for (int k = 0; k < 7; k++) b[k] = (k == slot) ? pv[k] : sh[k];
                CHECK(bm_gpu_ode_adjoint_f32(
                          e_cpu, (__bridge void *)b[0], (__bridge void *)b[1],
                          (__bridge void *)b[2], (__bridge void *)b[3],
                          (__bridge void *)b[4], (__bridge void *)b[5],
                          (__bridge void *)b[6], &ap, NULL) == BM_ERR_ARG,
                      "adj cpu reject priv slot=%d B=%u", slot, B);
                CHECK(bm_gpu_ode_adjoint_f32(
                          e_het, (__bridge void *)b[0], (__bridge void *)b[1],
                          (__bridge void *)b[2], (__bridge void *)b[3],
                          (__bridge void *)b[4], (__bridge void *)b[5],
                          (__bridge void *)b[6], &ap, NULL) == BM_ERR_ARG,
                      "adj het reject priv slot=%d B=%u", slot, B);
            }
            bm_gpu_ode *ok_engs[2] = {e_gpu, e_auto};
            for (int ei = 0; ei < 2; ei++) {
                CHECK(bm_gpu_ode_adjoint_f32(
                          ok_engs[ei], (__bridge void *)pv[0],
                          (__bridge void *)pv[1], (__bridge void *)pv[2],
                          (__bridge void *)pv[3], (__bridge void *)pv[4],
                          (__bridge void *)pv[5], (__bridge void *)pv[6], &ap,
                          NULL) == BM_OK,
                      "adj all-priv ei=%d B=%u", ei, B);
                read_private(dev, q, pv[3], B * D * 4u, z1g);
                read_private(dev, q, pv[5], nw * 4u, dwg);
                CHECK(rel_l2_f32(z1g, z1c, B * D) < 1e-4, "adj priv z1");
                CHECK(rel_l2_f32(dwg, dwc, nw) < 2e-4, "adj priv dw");
            }
        }

        // Pillar 4: SDE (all 5 slots: x0, sp, x_out, mean, cov; N=1 non-anti & N=64 anti)
        {
            uint32_t Np = (bi == 0) ? 1u : 64u;
            uint32_t D = 4u;
            float x0[4] = {1, 1.1f, 0.9f, 1.2f};
            float sp[4] = {0.05f, 0.2f, 0.1f, 0};
            float mc[4], mg[4];
            bm_ode_sde_params ep = {
                .n_paths = Np, .dim = D, .n_steps = 10u,
                .scheme = BM_ODE_SDE_MILSTEIN, .system = BM_ODE_SDE_GBM,
                .t0 = 0.0f, .t1 = 1.0f, .seed = 126u,
                .flags = (bi == 0) ? 0u : BM_ODE_FLAG_ANTITHETIC,
            };
            CHECK(bm_cpu_ode_sde_f32(x0, sp, NULL, mc, NULL, &ep, NULL) ==
                      BM_OK,
                  "priv sde ref");
            id<MTLBuffer> sh[5] = {
                make_shared(dev, D * 4u, x0), make_shared(dev, 16u, sp),
                make_shared(dev, (size_t)Np * D * 4u, NULL),
                make_shared(dev, D * 4u, NULL),
                make_shared(dev, (size_t)D * D * 4u, NULL),
            };
            id<MTLBuffer> pv[5] = {
                make_private_copy(dev, q, D * 4u, x0),
                make_private_copy(dev, q, 16u, sp),
                make_private_copy(dev, q, (size_t)Np * D * 4u, NULL),
                make_private_copy(dev, q, D * 4u, NULL),
                make_private_copy(dev, q, (size_t)D * D * 4u, NULL),
            };
            for (int slot = 0; slot < 5; slot++) {
                id<MTLBuffer> b[5];
                for (int k = 0; k < 5; k++) b[k] = (k == slot) ? pv[k] : sh[k];
                CHECK(bm_gpu_ode_sde_f32(
                          e_cpu, (__bridge void *)b[0], (__bridge void *)b[1],
                          (__bridge void *)b[2], (__bridge void *)b[3],
                          (__bridge void *)b[4], &ep, NULL) == BM_ERR_ARG,
                      "sde cpu reject priv slot=%d N=%u", slot, Np);
                CHECK(bm_gpu_ode_sde_f32(
                          e_het, (__bridge void *)b[0], (__bridge void *)b[1],
                          (__bridge void *)b[2], (__bridge void *)b[3],
                          (__bridge void *)b[4], &ep, NULL) == BM_ERR_ARG,
                      "sde het reject priv slot=%d N=%u", slot, Np);
            }
            bm_gpu_ode *ok_engs[2] = {e_gpu, e_auto};
            for (int ei = 0; ei < 2; ei++) {
                CHECK(bm_gpu_ode_sde_f32(
                          ok_engs[ei], (__bridge void *)pv[0],
                          (__bridge void *)pv[1], (__bridge void *)pv[2],
                          (__bridge void *)pv[3], (__bridge void *)pv[4], &ep,
                          NULL) == BM_OK,
                      "sde all-priv ei=%d N=%u", ei, Np);
                read_private(dev, q, pv[3], D * 4u, mg);
                CHECK(rel_l2_f32(mg, mc, D) < 1e-5,
                      "sde all-priv parity ei=%d N=%u", ei, Np);
            }
        }
    }

    bm_gpu_ode_free(e_gpu);
    bm_gpu_ode_free(e_auto);
    bm_gpu_ode_free(e_cpu);
    bm_gpu_ode_free(e_het);
    return 0;
}

static int test_hw_hetero_extreme_splits_and_recal(id<MTLDevice> dev,
                                                   id<MTLCommandQueue> q)
{
    char msg[256] = {0};
    bm_gpu_ode *het = NULL;
    CHECK(bm_gpu_ode_create((__bridge void *)dev, (__bridge void *)q,
                            BM_ODE_HETERO, &het, msg, sizeof msg) == BM_OK,
          "create het: %s", msg);

    float splits[3] = {0.01f, 0.99f, 0.0f};

    // 1. RK45 Lorenz odd batch (131) + second shape key (257) for recalibration
    for (int si = 0; si < 3; si++) {
        CHECK(bm_gpu_ode_set_split(het, splits[si]) == BM_OK, "set split");
        uint32_t bs[2] = {131u, 257u};
        for (int bi = 0; bi < 2; bi++) {
            uint32_t B = bs[bi];
            float *y0 = (float *)malloc(B * 3u * sizeof(float));
            float *yc = (float *)malloc(B * 3u * sizeof(float));
            float sp[4] = {10.0f, 28.0f, 8.0f / 3.0f, 0.0f};
            for (uint32_t b = 0u; b < B; b++) {
                y0[b * 3u + 0u] = 1.0f + 0.02f * b;
                y0[b * 3u + 1u] = 1.0f;
                y0[b * 3u + 2u] = 1.0f;
            }
            bm_ode_rk45_params pr = {
                .batch = B, .dim = 3u, .method = BM_ODE_RK45_DOPRI5,
                .system = BM_ODE_SYS_LORENZ, .max_steps = 5000u,
                .t0 = 0.0f, .t1 = 1.0f, .h_init = 0.0f,
                .h_min = 1e-6f, .h_max = 0.1f, .rtol = 1e-5f, .atol = 1e-7f,
                .flags = BM_ODE_FLAG_SHARED_PARAMS,
            };
            CHECK(bm_cpu_ode_rk45_f32(y0, sp, NULL, yc, NULL, NULL, NULL, &pr,
                                      NULL) == BM_OK,
                  "het rk45 ref");
            id<MTLBuffer> by0 = make_shared(dev, B * 12u, y0);
            id<MTLBuffer> bsp = make_shared(dev, 16u, sp);
            id<MTLBuffer> by1 = make_shared(dev, B * 12u, NULL);
            bm_ode_info info;
            CHECK(bm_gpu_ode_rk45_f32(het, (__bridge void *)by0,
                                      (__bridge void *)bsp, NULL,
                                      (__bridge void *)by1, NULL, NULL, NULL,
                                      &pr, &info) == BM_OK,
                  "het rk45 s=%.2f B=%u", splits[si], B);
            CHECK(info.gpu_batch + info.cpu_batch == B, "het rk45 sum");
            CHECK(rel_l2_f32((const float *)by1.contents, yc, B * 3u) < 5e-5,
                  "het rk45 parity s=%.2f B=%u", splits[si], B);
            free(y0);
            free(yc);
        }
    }

    // 2. Stiff Chain D=16 odd batch (131) across extreme splits
    for (int si = 0; si < 3; si++) {
        CHECK(bm_gpu_ode_set_split(het, splits[si]) == BM_OK, "set split");
        uint32_t B = 131u, D = 16u;
        float *y0 = (float *)malloc(B * D * sizeof(float));
        float *yc = (float *)malloc(B * D * sizeof(float));
        float sp[4] = {0.5f, 80.0f, 0.1f, 0.1f};
        for (uint32_t i = 0u; i < B * D; i++) y0[i] = 0.25f * sinf(0.1f * i);
        bm_ode_stiff_params pr = {
            .batch = B, .dim = D, .method = BM_ODE_STIFF_ROS4,
            .system = BM_ODE_STIFF_CHAIN, .max_steps = 2000u,
            .t0 = 0.0f, .t1 = 0.3f, .h_init = 1e-3f,
            .h_min = 1e-7f, .h_max = 0.1f, .rtol = 1e-5f, .atol = 1e-7f,
            .flags = BM_ODE_FLAG_SHARED_PARAMS,
        };
        CHECK(bm_cpu_ode_stiff_f32(y0, sp, yc, NULL, NULL, NULL, &pr, NULL) ==
                  BM_OK,
              "het stiff ref");
        id<MTLBuffer> by0 = make_shared(dev, B * D * 4u, y0);
        id<MTLBuffer> bsp = make_shared(dev, 16u, sp);
        id<MTLBuffer> by1 = make_shared(dev, B * D * 4u, NULL);
        bm_ode_info info;
        CHECK(bm_gpu_ode_stiff_f32(het, (__bridge void *)by0,
                                   (__bridge void *)bsp, (__bridge void *)by1,
                                   NULL, NULL, NULL, &pr, &info) == BM_OK,
              "het stiff s=%.2f", splits[si]);
        CHECK(info.gpu_batch + info.cpu_batch == B, "het stiff sum");
        CHECK(rel_l2_f32((const float *)by1.contents, yc, B * D) < 2e-4,
              "het stiff parity s=%.2f", splits[si]);
        free(y0);
        free(yc);
    }

    // 3. Adjoint odd batch (67, D=32, H=32) across extreme splits
    for (int si = 0; si < 3; si++) {
        CHECK(bm_gpu_ode_set_split(het, splits[si]) == BM_OK, "set split");
        uint32_t B = 67u, D = 32u, H = 32u;
        size_t nw = bm_ode_mlp_weight_count(D, H);
        float *z0 = (float *)malloc(B * D * sizeof(float));
        float *tgt = (float *)malloc(B * D * sizeof(float));
        float *w = (float *)malloc(nw * sizeof(float));
        float *z1c = (float *)malloc(B * D * sizeof(float));
        float *dz0c = (float *)malloc(B * D * sizeof(float));
        float *dwc = (float *)malloc(nw * sizeof(float));
        float lc = 0.0f;
        uint64_t rng = 0x777126ull;
        for (size_t i = 0u; i < (size_t)B * D; i++) {
            z0[i] = rng_sym(&rng, 0.5f);
            tgt[i] = rng_sym(&rng, 0.5f);
        }
        for (size_t i = 0u; i < nw; i++) w[i] = rng_sym(&rng, 0.04f);
        bm_ode_adjoint_params ap = {
            .batch = B, .dim = D, .hidden_dim = H, .n_steps = 6u,
            .scheme = BM_ODE_ADJOINT_RK4, .t0 = 0.0f, .t1 = 0.5f,
        };
        CHECK(bm_cpu_ode_adjoint_f32(z0, tgt, w, z1c, dz0c, dwc, &lc, &ap,
                                     NULL) == BM_OK,
              "het adj ref");
        id<MTLBuffer> bz0 = make_shared(dev, B * D * 4u, z0);
        id<MTLBuffer> btgt = make_shared(dev, B * D * 4u, tgt);
        id<MTLBuffer> bw = make_shared(dev, nw * 4u, w);
        id<MTLBuffer> bz1 = make_shared(dev, B * D * 4u, NULL);
        id<MTLBuffer> bdz0 = make_shared(dev, B * D * 4u, NULL);
        id<MTLBuffer> bdw = make_shared(dev, nw * 4u, NULL);
        id<MTLBuffer> bloss = make_shared(dev, 4u, NULL);
        bm_ode_info info;
        CHECK(bm_gpu_ode_adjoint_f32(
                  het, (__bridge void *)bz0, (__bridge void *)btgt,
                  (__bridge void *)bw, (__bridge void *)bz1,
                  (__bridge void *)bdz0, (__bridge void *)bdw,
                  (__bridge void *)bloss, &ap, &info) == BM_OK,
              "het adj s=%.2f", splits[si]);
        CHECK(info.gpu_batch + info.cpu_batch == B, "het adj sum");
        CHECK(rel_l2_f32((const float *)bz1.contents, z1c, B * D) < 1e-4,
              "het adj z1 s=%.2f", splits[si]);
        CHECK(rel_l2_f32((const float *)bdz0.contents, dz0c, B * D) < 2e-4,
              "het adj dz0 s=%.2f", splits[si]);
        CHECK(rel_l2_f32((const float *)bdw.contents, dwc, nw) < 2e-4,
              "het adj dw s=%.2f", splits[si]);
        CHECK(fabsf(*(const float *)bloss.contents - lc) < 1e-5f,
              "het adj loss s=%.2f", splits[si]);
        free(z0);
        free(tgt);
        free(w);
        free(z1c);
        free(dz0c);
        free(dwc);
    }

    // 4. SDE antithetic Milstein (N=514, D=4, with x_out and cov_out) across extreme splits
    for (int si = 0; si < 3; si++) {
        CHECK(bm_gpu_ode_set_split(het, splits[si]) == BM_OK, "set split");
        uint32_t Np = 514u, D = 4u;
        float x0[4] = {1, 1.2f, 0.8f, 1.1f}, sp[4] = {0.05f, 0.25f, 0.1f, 0};
        float mc[4], cc[16];
        float *xc = (float *)malloc((size_t)Np * D * sizeof(float));
        bm_ode_sde_params ep = {
            .n_paths = Np, .dim = D, .n_steps = 30u,
            .scheme = BM_ODE_SDE_MILSTEIN, .system = BM_ODE_SDE_GBM,
            .t0 = 0.0f, .t1 = 1.0f, .seed = 0x514126ull,
            .flags = BM_ODE_FLAG_ANTITHETIC,
        };
        CHECK(bm_cpu_ode_sde_f32(x0, sp, xc, mc, cc, &ep, NULL) == BM_OK,
              "het sde ref");
        id<MTLBuffer> bx0 = make_shared(dev, 16u, x0);
        id<MTLBuffer> bsp = make_shared(dev, 16u, sp);
        id<MTLBuffer> bxo = make_shared(dev, (size_t)Np * D * 4u, NULL);
        id<MTLBuffer> bm = make_shared(dev, 16u, NULL);
        id<MTLBuffer> bc = make_shared(dev, 64u, NULL);
        bm_ode_info info;
        CHECK(bm_gpu_ode_sde_f32(het, (__bridge void *)bx0,
                                 (__bridge void *)bsp, (__bridge void *)bxo,
                                 (__bridge void *)bm, (__bridge void *)bc, &ep,
                                 &info) == BM_OK,
              "het sde s=%.2f", splits[si]);
        CHECK(info.gpu_batch + info.cpu_batch == Np, "het sde sum");
        CHECK(rel_l2_f32((const float *)bxo.contents, xc, (size_t)Np * D) < 1e-5,
              "het sde xout s=%.2f", splits[si]);
        CHECK(rel_l2_f32((const float *)bm.contents, mc, D) < 1e-5,
              "het sde mean s=%.2f", splits[si]);
        CHECK(rel_l2_f32((const float *)bc.contents, cc, D * D) < 1e-4,
              "het sde cov s=%.2f", splits[si]);
        if (si == 2) {
            // Exercise 66 back-to-back adaptive calls with info == NULL to verify
            // fast shared-event spin + 64-call periodic recalibration transition!
            for (int rep = 0; rep < 66; rep++) {
                CHECK(bm_gpu_ode_sde_f32(het, (__bridge void *)bx0,
                                         (__bridge void *)bsp,
                                         (__bridge void *)bxo,
                                         (__bridge void *)bm,
                                         (__bridge void *)bc, &ep, NULL) ==
                          BM_OK,
                      "het sde recal rep=%d", rep);
            }
            CHECK(rel_l2_f32((const float *)bm.contents, mc, D) < 1e-5,
                  "het sde post-recal mean");
            CHECK(rel_l2_f32((const float *)bc.contents, cc, D * D) < 1e-4,
                  "het sde post-recal cov");
        }
        free(xc);
    }

    bm_gpu_ode_free(het);
    return 0;
}

static int test_hw_single_cb_chaining_and_canaries(id<MTLDevice> dev,
                                                   id<MTLCommandQueue> q)
{
    char msg[256] = {0};
    bm_gpu_ode *gpu = NULL;
    CHECK(bm_gpu_ode_create((__bridge void *)dev, (__bridge void *)q,
                            BM_ODE_GPU, &gpu, msg, sizeof msg) == BM_OK,
          "create gpu: %s", msg);

    const size_t off4 = 4u;
    const size_t tail = 64u;

    // Prepare all 4 pillars with off4 = 4u and 0xA5 guard canaries placed IMMEDIATELY
    // after off4 + documented_bytes on EVERY single output buffer!
    // 1. RK45 (B=9, D=4)
    float ry0[36], ryc[36], rsp[4] = {1.0f, 0, 0, 0};
    for (int b = 0; b < 9; b++) {
        ry0[b * 4 + 0] = 1.0f;
        ry0[b * 4 + 1] = 0.0f;
        ry0[b * 4 + 2] = 0.0f;
        ry0[b * 4 + 3] = 1.0f;
    }
    bm_ode_rk45_params rpr = {
        .batch = 9u, .dim = 4u, .method = BM_ODE_RK45_DOPRI5,
        .system = BM_ODE_SYS_KEPLER, .max_steps = 2000u,
        .t0 = 0.0f, .t1 = 2.0f, .h_init = 0.0f,
        .h_min = 1e-6f, .h_max = 0.2f, .rtol = 1e-5f, .atol = 1e-7f,
        .flags = BM_ODE_FLAG_SHARED_PARAMS,
    };
    CHECK(bm_cpu_ode_rk45_f32(ry0, rsp, NULL, ryc, NULL, NULL, NULL, &rpr,
                              NULL) == BM_OK,
          "chain rk45 ref");
    id<MTLBuffer> b_ry0 = make_canary_buf(dev, off4, sizeof ry0, tail, ry0);
    id<MTLBuffer> b_rsp = make_canary_buf(dev, off4, sizeof rsp, tail, rsp);
    id<MTLBuffer> b_ry1 = make_canary_buf(dev, off4, sizeof ry0, tail, NULL);
    id<MTLBuffer> b_rstp = make_canary_buf(dev, off4, 9u * 4u, tail, NULL);
    id<MTLBuffer> b_rrej = make_canary_buf(dev, off4, 9u * 4u, tail, NULL);
    id<MTLBuffer> b_rsta = make_canary_buf(dev, off4, 9u * 4u, tail, NULL);
    id<MTLBuffer> b_rsum = make_canary_buf(dev, off4, 16u, tail, NULL);

    // 2. Stiff (B=7, D=3)
    float sy0[21], syc[21], ssp[4] = {0.04f, 3e7f, 1e4f, 0};
    for (int b = 0; b < 7; b++) {
        sy0[b * 3 + 0] = 1.0f;
        sy0[b * 3 + 1] = 0.0f;
        sy0[b * 3 + 2] = 0.0f;
    }
    bm_ode_stiff_params spr = {
        .batch = 7u, .dim = 3u, .method = BM_ODE_STIFF_ROS4,
        .system = BM_ODE_STIFF_ROBERTSON, .max_steps = 2000u,
        .t0 = 0.0f, .t1 = 100.0f, .h_init = 1e-4f,
        .h_min = 1e-7f, .h_max = 50.0f, .rtol = 1e-5f, .atol = 1e-7f,
        .flags = BM_ODE_FLAG_SHARED_PARAMS,
    };
    CHECK(bm_cpu_ode_stiff_f32(sy0, ssp, syc, NULL, NULL, NULL, &spr, NULL) ==
              BM_OK,
          "chain stiff ref");
    id<MTLBuffer> b_sy0 = make_canary_buf(dev, off4, sizeof sy0, tail, sy0);
    id<MTLBuffer> b_ssp = make_canary_buf(dev, off4, sizeof ssp, tail, ssp);
    id<MTLBuffer> b_sy1 = make_canary_buf(dev, off4, sizeof sy0, tail, NULL);
    id<MTLBuffer> b_sstp = make_canary_buf(dev, off4, 7u * 4u, tail, NULL);
    id<MTLBuffer> b_srej = make_canary_buf(dev, off4, 7u * 4u, tail, NULL);
    id<MTLBuffer> b_ssta = make_canary_buf(dev, off4, 7u * 4u, tail, NULL);
    id<MTLBuffer> b_ssum = make_canary_buf(dev, off4, 16u, tail, NULL);

    // 3. Adjoint (B=5, D=8, H=8)
    size_t nw = bm_ode_mlp_weight_count(8u, 8u);
    float az0[40], atgt[40], az1c[40], adz0c[40], aw[200], adwc[200], alc = 0;
    for (int i = 0; i < 40; i++) {
        az0[i] = 0.1f * (i % 5);
        atgt[i] = 0.2f;
    }
    for (size_t i = 0u; i < nw; i++) aw[i] = 0.04f * (float)((int)(i % 3u) - 1);
    bm_ode_adjoint_params apr = {
        .batch = 5u, .dim = 8u, .hidden_dim = 8u, .n_steps = 4u,
        .scheme = BM_ODE_ADJOINT_RK4, .t0 = 0.0f, .t1 = 0.5f,
    };
    CHECK(bm_cpu_ode_adjoint_f32(az0, atgt, aw, az1c, adz0c, adwc, &alc, &apr,
                                 NULL) == BM_OK,
          "chain adj ref");
    id<MTLBuffer> b_az0 = make_canary_buf(dev, off4, sizeof az0, tail, az0);
    id<MTLBuffer> b_atgt = make_canary_buf(dev, off4, sizeof atgt, tail, atgt);
    id<MTLBuffer> b_aw = make_canary_buf(dev, off4, nw * 4u, tail, aw);
    id<MTLBuffer> b_az1 = make_canary_buf(dev, off4, sizeof az0, tail, NULL);
    id<MTLBuffer> b_adz0 = make_canary_buf(dev, off4, sizeof az0, tail, NULL);
    id<MTLBuffer> b_adw = make_canary_buf(dev, off4, nw * 4u, tail, NULL);
    id<MTLBuffer> b_aloss = make_canary_buf(dev, off4, 4u, tail, NULL);
    id<MTLBuffer> b_asum = make_canary_buf(dev, off4, 16u, tail, NULL);

    // 4. SDE (N=64, D=4)
    float ex0[4] = {1, 1.1f, 0.9f, 1.2f}, esp[4] = {0.05f, 0.2f, 0.1f, 0};
    float exc[256], emc[4], ecc[16];
    bm_ode_sde_params epr = {
        .n_paths = 64u, .dim = 4u, .n_steps = 20u,
        .scheme = BM_ODE_SDE_MILSTEIN, .system = BM_ODE_SDE_GBM,
        .t0 = 0.0f, .t1 = 1.0f, .seed = 0xCA00126ull,
        .flags = BM_ODE_FLAG_ANTITHETIC,
    };
    CHECK(bm_cpu_ode_sde_f32(ex0, esp, exc, emc, ecc, &epr, NULL) == BM_OK,
          "chain sde ref");
    id<MTLBuffer> b_ex0 = make_canary_buf(dev, off4, 16u, tail, ex0);
    id<MTLBuffer> b_esp = make_canary_buf(dev, off4, 16u, tail, esp);
    id<MTLBuffer> b_exo = make_canary_buf(dev, off4, 64u * 16u, tail, NULL);
    id<MTLBuffer> b_em = make_canary_buf(dev, off4, 16u, tail, NULL);
    id<MTLBuffer> b_ec = make_canary_buf(dev, off4, 64u, tail, NULL);
    id<MTLBuffer> b_esum = make_canary_buf(dev, off4, 16u, tail, NULL);

    // Negative offset/alignment checks BEFORE opening encoders on cb
    id<MTLCommandBuffer> cb = [q commandBuffer];
    CHECK(bm_gpu_ode_rk45_f32_encode(
              gpu, (__bridge void *)cb, (__bridge void *)b_ry0, 2u,
              (__bridge void *)b_rsp, off4, NULL, 0u, (__bridge void *)b_ry1,
              off4, NULL, 0u, NULL, 0u, NULL, 0u, NULL, 0u, &rpr) == BM_ERR_ARG,
          "unaligned off=2u rejected");

    // Chain ALL 4 pillars in ONE single MTLCommandBuffer!
    CHECK(bm_gpu_ode_rk45_f32_encode(
              gpu, (__bridge void *)cb, (__bridge void *)b_ry0, off4,
              (__bridge void *)b_rsp, off4, NULL, 0u, (__bridge void *)b_ry1,
              off4, (__bridge void *)b_rstp, off4, (__bridge void *)b_rrej,
              off4, (__bridge void *)b_rsta, off4, (__bridge void *)b_rsum,
              off4, &rpr) == BM_OK,
          "chain encode rk45");
    CHECK(bm_gpu_ode_stiff_f32_encode(
              gpu, (__bridge void *)cb, (__bridge void *)b_sy0, off4,
              (__bridge void *)b_ssp, off4, (__bridge void *)b_sy1, off4,
              (__bridge void *)b_sstp, off4, (__bridge void *)b_srej, off4,
              (__bridge void *)b_ssta, off4, (__bridge void *)b_ssum, off4,
              &spr) == BM_OK,
          "chain encode stiff");
    CHECK(bm_gpu_ode_adjoint_f32_encode(
              gpu, (__bridge void *)cb, (__bridge void *)b_az0, off4,
              (__bridge void *)b_atgt, off4, (__bridge void *)b_aw, off4,
              (__bridge void *)b_az1, off4, (__bridge void *)b_adz0, off4,
              (__bridge void *)b_adw, off4, (__bridge void *)b_aloss, off4,
              (__bridge void *)b_asum, off4, &apr) == BM_OK,
          "chain encode adj");
    CHECK(bm_gpu_ode_sde_f32_encode(
              gpu, (__bridge void *)cb, (__bridge void *)b_ex0, off4,
              (__bridge void *)b_esp, off4, (__bridge void *)b_exo, off4,
              (__bridge void *)b_em, off4, (__bridge void *)b_ec, off4,
              (__bridge void *)b_esum, off4, &epr) == BM_OK,
          "chain encode sde");
    [cb commit];
    [cb waitUntilCompleted];
    CHECK(cb.status == MTLCommandBufferStatusCompleted, "single-CB completed");

    // Verify EVERY single canary byte across all 19 output buffers!
    if (check_canaries(b_ry1, off4, sizeof ry0, tail, "ry1") ||
        check_canaries(b_rstp, off4, 9u * 4u, tail, "rstp") ||
        check_canaries(b_rrej, off4, 9u * 4u, tail, "rrej") ||
        check_canaries(b_rsta, off4, 9u * 4u, tail, "rsta") ||
        check_canaries(b_rsum, off4, 16u, tail, "rsum") ||
        check_canaries(b_sy1, off4, sizeof sy0, tail, "sy1") ||
        check_canaries(b_sstp, off4, 7u * 4u, tail, "sstp") ||
        check_canaries(b_srej, off4, 7u * 4u, tail, "srej") ||
        check_canaries(b_ssta, off4, 7u * 4u, tail, "ssta") ||
        check_canaries(b_ssum, off4, 16u, tail, "ssum") ||
        check_canaries(b_az1, off4, sizeof az0, tail, "az1") ||
        check_canaries(b_adz0, off4, sizeof az0, tail, "adz0") ||
        check_canaries(b_adw, off4, nw * 4u, tail, "adw") ||
        check_canaries(b_aloss, off4, 4u, tail, "aloss") ||
        check_canaries(b_asum, off4, 16u, tail, "asum") ||
        check_canaries(b_exo, off4, 64u * 16u, tail, "exo") ||
        check_canaries(b_em, off4, 16u, tail, "em") ||
        check_canaries(b_ec, off4, 64u, tail, "ec") ||
        check_canaries(b_esum, off4, 16u, tail, "esum")) {
        bm_gpu_ode_free(gpu);
        return 1;
    }

    // Verify numerical parity + summary[3] == 0.0f on all 4 pillars
    CHECK(rel_l2_f32((const float *)((const uint8_t *)b_ry1.contents + off4),
                     ryc, 36u) < 2e-5,
          "chain ry1");
    CHECK(((const float *)((const uint8_t *)b_rsum.contents + off4))[3] == 0.0f,
          "chain rsum ok");
    CHECK(rel_l2_f32((const float *)((const uint8_t *)b_sy1.contents + off4),
                     syc, 21u) < 2e-4,
          "chain sy1");
    CHECK(((const float *)((const uint8_t *)b_ssum.contents + off4))[3] == 0.0f,
          "chain ssum ok");
    CHECK(rel_l2_f32((const float *)((const uint8_t *)b_az1.contents + off4),
                     az1c, 40u) < 1e-4,
          "chain az1");
    CHECK(rel_l2_f32((const float *)((const uint8_t *)b_adw.contents + off4),
                     adwc, nw) < 2e-4,
          "chain adw");
    CHECK(((const float *)((const uint8_t *)b_asum.contents + off4))[3] == 0.0f,
          "chain asum ok");
    CHECK(rel_l2_f32((const float *)((const uint8_t *)b_em.contents + off4),
                     emc, 4u) < 1e-5,
          "chain em");
    CHECK(((const float *)((const uint8_t *)b_esum.contents + off4))[3] == 0.0f,
          "chain esum ok");

    bm_gpu_ode_free(gpu);
    return 0;
}

typedef struct hw_tsan_ctx {
    id<MTLDevice> dev;
    id<MTLCommandQueue> q;
    bm_gpu_ode *het;
    bm_gpu_ode *gpu;
    uint32_t tid;
    int fail;
} hw_tsan_ctx;

static void *hw_tsan_worker(void *arg)
{
    @autoreleasepool {
        hw_tsan_ctx *c = (hw_tsan_ctx *)arg;
        float y0[32 * 4], sp[4] = {1.0f, 0, 0, 0};
        for (int b = 0; b < 32; b++) {
            y0[b * 4 + 0] = 1.0f;
            y0[b * 4 + 1] = 0.0f;
            y0[b * 4 + 2] = 0.0f;
            y0[b * 4 + 3] = 1.0f;
        }
        id<MTLBuffer> by0 = make_shared(c->dev, sizeof y0, y0);
        id<MTLBuffer> bsp = make_shared(c->dev, 16u, sp);
        id<MTLBuffer> by1 = make_shared(c->dev, sizeof y0, NULL);
        bm_ode_rk45_params rpr = {
            .batch = 32u, .dim = 4u, .method = BM_ODE_RK45_DOPRI5,
            .system = BM_ODE_SYS_KEPLER, .max_steps = 2000u,
            .t0 = 0.0f, .t1 = 1.5f, .h_init = 0.0f,
            .h_min = 1e-6f, .h_max = 0.2f, .rtol = 1e-5f, .atol = 1e-7f,
            .flags = BM_ODE_FLAG_SHARED_PARAMS,
        };

        float ex0[4] = {1, 1, 1, 1}, esp[4] = {0.05f, 0.2f, 0.1f, 0};
        id<MTLBuffer> bx0 = make_shared(c->dev, 16u, ex0);
        id<MTLBuffer> besp = make_shared(c->dev, 16u, esp);
        id<MTLBuffer> bm = make_shared(c->dev, 16u, NULL);
        bm_ode_sde_params epr = {
            .n_paths = 256u, .dim = 4u, .n_steps = 16u,
            .scheme = BM_ODE_SDE_MILSTEIN, .system = BM_ODE_SDE_GBM,
            .t0 = 0.0f, .t1 = 1.0f, .seed = 1000ull + c->tid,
            .flags = BM_ODE_FLAG_ANTITHETIC,
        };

        for (int it = 0; it < 4; it++) {
            if (bm_gpu_ode_rk45_f32(c->het, (__bridge void *)by0,
                                    (__bridge void *)bsp, NULL,
                                    (__bridge void *)by1, NULL, NULL, NULL,
                                    &rpr, NULL) != BM_OK) {
                c->fail = 1;
                return NULL;
            }
            if (bm_gpu_ode_sde_f32(c->het, (__bridge void *)bx0,
                                   (__bridge void *)besp, NULL,
                                   (__bridge void *)bm, NULL, &epr,
                                   NULL) != BM_OK) {
                c->fail = 1;
                return NULL;
            }
            id<MTLCommandBuffer> cb = [c->q commandBuffer];
            if (bm_gpu_ode_rk45_f32_encode(
                    c->gpu, (__bridge void *)cb, (__bridge void *)by0, 0u,
                    (__bridge void *)bsp, 0u, NULL, 0u, (__bridge void *)by1,
                    0u, NULL, 0u, NULL, 0u, NULL, 0u, NULL, 0u, &rpr) !=
                BM_OK) {
                c->fail = 1;
                return NULL;
            }
            [cb commit];
            [cb waitUntilCompleted];
            if (cb.status != MTLCommandBufferStatusCompleted) {
                c->fail = 1;
                return NULL;
            }
        }
    }
    return NULL;
}

static int test_hw_4caller_shared_handle_tsan(id<MTLDevice> dev,
                                              id<MTLCommandQueue> q)
{
    char msg[256] = {0};
    bm_gpu_ode *het = NULL, *gpu = NULL;
    CHECK(bm_gpu_ode_create((__bridge void *)dev, (__bridge void *)q,
                            BM_ODE_HETERO, &het, msg, sizeof msg) == BM_OK,
          "create het: %s", msg);
    CHECK(bm_gpu_ode_create((__bridge void *)dev, (__bridge void *)q,
                            BM_ODE_GPU, &gpu, msg, sizeof msg) == BM_OK,
          "create gpu: %s", msg);
    pthread_t th[4];
    hw_tsan_ctx ctx[4];
    for (uint32_t i = 0u; i < 4u; i++) {
        ctx[i].dev = dev;
        ctx[i].q = q;
        ctx[i].het = het;
        ctx[i].gpu = gpu;
        ctx[i].tid = i;
        ctx[i].fail = 0;
        CHECK(pthread_create(&th[i], NULL, hw_tsan_worker, &ctx[i]) == 0,
              "hw pthread create");
    }
    for (uint32_t i = 0u; i < 4u; i++) {
        pthread_join(th[i], NULL);
        CHECK(ctx[i].fail == 0, "hw tsan worker %u failed", i);
    }
    bm_gpu_ode_free(het);
    bm_gpu_ode_free(gpu);
    return 0;
}

static int test_hw_large_adjoint_and_stiff_reg_paths(id<MTLDevice> dev,
                                                     id<MTLCommandQueue> q)
{
    char msg[256] = {0};
    bm_gpu_ode *gpu = NULL;
    CHECK(bm_gpu_ode_create((__bridge void *)dev, (__bridge void *)q,
                            BM_ODE_GPU, &gpu, msg, sizeof msg) == BM_OK,
          "create gpu: %s", msg);

    // 1. Large-batch adjoint paths:
    //    (a) use_f128 full (B=260, D=128, H=128, RK4 + Midpoint)
    //    (b) use_f128 partial-SG (B=260, D=96, H=72, RK4)
    //    (c) use_l2_mm non-mult-of-8 (B=260, D=70, H=68, RK4 + Midpoint)
    //    (d) use_l2_mm direct-w BK=64 (B=256, D=192, H=192, RK4)
    struct {
        uint32_t B, D, H, N;
        bm_ode_adjoint_scheme sch;
    } acases[6] = {
        {260u, 128u, 128u, 4u, BM_ODE_ADJOINT_RK4},
        {260u, 128u, 128u, 4u, BM_ODE_ADJOINT_MIDPOINT},
        {260u, 96u, 72u, 3u, BM_ODE_ADJOINT_RK4},
        {260u, 70u, 68u, 2u, BM_ODE_ADJOINT_RK4},
        {260u, 70u, 68u, 2u, BM_ODE_ADJOINT_MIDPOINT},
        {256u, 192u, 192u, 2u, BM_ODE_ADJOINT_RK4},
    };
    for (int ci = 0; ci < 6; ci++) {
        uint32_t B = acases[ci].B, D = acases[ci].D, H = acases[ci].H;
        size_t nw = bm_ode_mlp_weight_count(D, H);
        float *z0 = (float *)malloc((size_t)B * D * sizeof(float));
        float *tgt = (float *)malloc((size_t)B * D * sizeof(float));
        float *w = (float *)malloc(nw * sizeof(float));
        float *z1c = (float *)malloc((size_t)B * D * sizeof(float));
        float *dz0c = (float *)malloc((size_t)B * D * sizeof(float));
        float *dwc = (float *)malloc(nw * sizeof(float));
        float lc = 0.0f;
        uint64_t rng = 0x51260000ull + (uint64_t)ci * 17ull;
        for (size_t i = 0u; i < (size_t)B * D; i++) {
            z0[i] = rng_sym(&rng, 0.5f);
            tgt[i] = rng_sym(&rng, 0.5f);
        }
        float wsc = 0.25f / sqrtf((float)H);
        for (size_t i = 0u; i < nw; i++) w[i] = rng_sym(&rng, wsc);
        bm_ode_adjoint_params ap = {
            .batch = B, .dim = D, .hidden_dim = H, .n_steps = acases[ci].N,
            .scheme = acases[ci].sch, .t0 = 0.0f, .t1 = 0.5f,
        };
        CHECK(bm_cpu_ode_adjoint_f32(z0, tgt, w, z1c, dz0c, dwc, &lc, &ap,
                                     NULL) == BM_OK,
              "cpu large adj ci=%d", ci);
        id<MTLBuffer> bz0 = make_shared(dev, (size_t)B * D * 4u, z0);
        id<MTLBuffer> btgt = make_shared(dev, (size_t)B * D * 4u, tgt);
        id<MTLBuffer> bw = make_shared(dev, nw * 4u, w);
        id<MTLBuffer> bz1 = make_shared(dev, (size_t)B * D * 4u, NULL);
        id<MTLBuffer> bdz0 = make_shared(dev, (size_t)B * D * 4u, NULL);
        id<MTLBuffer> bdw = make_shared(dev, nw * 4u, NULL);
        id<MTLBuffer> bloss = make_shared(dev, 4u, NULL);
        CHECK(bm_gpu_ode_adjoint_f32(
                  gpu, (__bridge void *)bz0, (__bridge void *)btgt,
                  (__bridge void *)bw, (__bridge void *)bz1,
                  (__bridge void *)bdz0, (__bridge void *)bdw,
                  (__bridge void *)bloss, &ap, NULL) == BM_OK,
              "gpu large adj ci=%d", ci);
        CHECK(rel_l2_f32((const float *)bz1.contents, z1c, (size_t)B * D) <
                  1e-4,
              "gpu large adj z1 ci=%d", ci);
        CHECK(rel_l2_f32((const float *)bdz0.contents, dz0c, (size_t)B * D) <
                  2e-4,
              "gpu large adj dz0 ci=%d", ci);
        CHECK(rel_l2_f32((const float *)bdw.contents, dwc, nw) < 2e-4,
              "gpu large adj dw ci=%d", ci);
        CHECK(fabsf(*(const float *)bloss.contents - lc) < 1e-5f,
              "gpu large adj loss ci=%d", ci);

        // On case 0 (use_f128 B=260, D=128, H=128), also verify:
        // (i) all-MTLStorageModePrivate, (ii) off4=4u + 0xA5 canaries, (iii) NaN guard!
        if (ci == 0) {
            id<MTLBuffer> pz0 = make_private_copy(dev, q, (size_t)B * D * 4u, z0);
            id<MTLBuffer> ptg = make_private_copy(dev, q, (size_t)B * D * 4u, tgt);
            id<MTLBuffer> pw = make_private_copy(dev, q, nw * 4u, w);
            id<MTLBuffer> pz1 = make_private_copy(dev, q, (size_t)B * D * 4u, NULL);
            id<MTLBuffer> pdz0 = make_private_copy(dev, q, (size_t)B * D * 4u, NULL);
            id<MTLBuffer> pdw = make_private_copy(dev, q, nw * 4u, NULL);
            id<MTLBuffer> pl = make_private_copy(dev, q, 4u, NULL);
            CHECK(bm_gpu_ode_adjoint_f32(
                      gpu, (__bridge void *)pz0, (__bridge void *)ptg,
                      (__bridge void *)pw, (__bridge void *)pz1,
                      (__bridge void *)pdz0, (__bridge void *)pdw,
                      (__bridge void *)pl, &ap, NULL) == BM_OK,
                  "f128 all-private");
            float *dwg = (float *)malloc(nw * sizeof(float));
            read_private(dev, q, pdw, nw * 4u, dwg);
            CHECK(rel_l2_f32(dwg, dwc, nw) < 2e-4, "f128 all-private dw");
            free(dwg);

            const size_t off4 = 4u, tail = 64u;
            id<MTLBuffer> cz0 = make_canary_buf(dev, off4, (size_t)B * D * 4u, tail, z0);
            id<MTLBuffer> ctg = make_canary_buf(dev, off4, (size_t)B * D * 4u, tail, tgt);
            id<MTLBuffer> cw = make_canary_buf(dev, off4, nw * 4u, tail, w);
            id<MTLBuffer> cz1 = make_canary_buf(dev, off4, (size_t)B * D * 4u, tail, NULL);
            id<MTLBuffer> cdz0 = make_canary_buf(dev, off4, (size_t)B * D * 4u, tail, NULL);
            id<MTLBuffer> cdw = make_canary_buf(dev, off4, nw * 4u, tail, NULL);
            id<MTLBuffer> cl = make_canary_buf(dev, off4, 4u, tail, NULL);
            id<MTLBuffer> csum = make_canary_buf(dev, off4, 16u, tail, NULL);
            id<MTLCommandBuffer> cb = [q commandBuffer];
            CHECK(bm_gpu_ode_adjoint_f32_encode(
                      gpu, (__bridge void *)cb, (__bridge void *)cz0, off4,
                      (__bridge void *)ctg, off4, (__bridge void *)cw, off4,
                      (__bridge void *)cz1, off4, (__bridge void *)cdz0, off4,
                      (__bridge void *)cdw, off4, (__bridge void *)cl, off4,
                      (__bridge void *)csum, off4, &ap) == BM_OK,
                  "f128 encode off4");
            [cb commit];
            [cb waitUntilCompleted];
            CHECK(cb.status == MTLCommandBufferStatusCompleted, "f128 cb ok");
            if (check_canaries(cz1, off4, (size_t)B * D * 4u, tail, "f128 z1") != 0) return 1;
            if (check_canaries(cdz0, off4, (size_t)B * D * 4u, tail, "f128 dz0") != 0) return 1;
            if (check_canaries(cdw, off4, nw * 4u, tail, "f128 dw") != 0) return 1;
            if (check_canaries(cl, off4, 4u, tail, "f128 loss") != 0) return 1;
            if (check_canaries(csum, off4, 16u, tail, "f128 sum") != 0) return 1;
            CHECK(rel_l2_f32((const float *)((const uint8_t *)cdw.contents + off4),
                             dwc, nw) < 2e-4,
                  "f128 off4 dw parity");

            // NaN injection -> BM_ERR_NONFINITE
            ((float *)bz0.contents)[131u * D + 7u] = NAN;
            CHECK(bm_gpu_ode_adjoint_f32(
                      gpu, (__bridge void *)bz0, (__bridge void *)btgt,
                      (__bridge void *)bw, (__bridge void *)bz1,
                      (__bridge void *)bdz0, (__bridge void *)bdw,
                      (__bridge void *)bloss, &ap, NULL) == BM_ERR_NONFINITE,
                  "f128 nan guard");
        }
        free(z0);
        free(tgt);
        free(w);
        free(z1c);
        free(dz0c);
        free(dwc);
    }

    // 2. Zero-TG-SRAM named-register dense pivoted LU ROS4 paths (D=16, D=32)
    uint32_t rdims[2] = {16u, 32u};
    for (int di = 0; di < 2; di++) {
        uint32_t B = 65u, D = rdims[di];
        float *y0 = (float *)malloc((size_t)B * D * sizeof(float));
        float *yc = (float *)malloc((size_t)B * D * sizeof(float));
        float sp[4] = {0.8f, 120.0f, 0.15f, 0.2f};
        for (uint32_t b = 0u; b < B; b++) {
            for (uint32_t d = 0u; d < D; d++) {
                y0[(size_t)b * D + d] = 0.25f * sinf(0.13f * (float)(b * D + d));
            }
        }
        bm_ode_stiff_params pr = {
            .batch = B, .dim = D, .method = BM_ODE_STIFF_ROS4,
            .system = BM_ODE_STIFF_CHAIN, .max_steps = 2000u,
            .t0 = 0.0f, .t1 = 0.35f, .h_init = 1e-3f,
            .h_min = 1e-7f, .h_max = 0.1f, .rtol = 1e-5f, .atol = 1e-7f,
            .flags = BM_ODE_FLAG_SHARED_PARAMS,
        };
        CHECK(bm_cpu_ode_stiff_f32(y0, sp, yc, NULL, NULL, NULL, &pr, NULL) ==
                  BM_OK,
              "cpu stiff reg D=%u", D);
        id<MTLBuffer> by0 = make_shared(dev, (size_t)B * D * 4u, y0);
        id<MTLBuffer> bsp = make_shared(dev, 16u, sp);
        id<MTLBuffer> by1 = make_shared(dev, (size_t)B * D * 4u, NULL);
        CHECK(bm_gpu_ode_stiff_f32(gpu, (__bridge void *)by0,
                                   (__bridge void *)bsp, (__bridge void *)by1,
                                   NULL, NULL, NULL, &pr, NULL) == BM_OK,
              "gpu stiff reg D=%u", D);
        CHECK(rel_l2_f32((const float *)by1.contents, yc, (size_t)B * D) < 2e-4,
              "gpu stiff reg parity D=%u", D);
        ((float *)by0.contents)[33u * D + 5u] = NAN;
        CHECK(bm_gpu_ode_stiff_f32(gpu, (__bridge void *)by0,
                                   (__bridge void *)bsp, (__bridge void *)by1,
                                   NULL, NULL, NULL, &pr, NULL) ==
                  BM_ERR_NONFINITE,
              "gpu stiff reg nan D=%u", D);
        free(y0);
        free(yc);
    }

    bm_gpu_ode_free(gpu);
    return 0;
}

// AUTO routing per integrator: below the measured batch crossover the CPU arm must run
// and produce the CPU engine's bytes; at and above it the GPU arm must run and produce
// the GPU engine's bytes. Asserts the route through info.gpu_batch / info.cpu_batch /
// info.gpu_ns (0.0 when no command buffer ran), never a time.
static int test_hw_auto_routes(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    char msg[256] = {0};
    bm_gpu_ode *e_gpu = NULL, *e_auto = NULL, *e_cpu = NULL;
    CHECK(bm_gpu_ode_create((__bridge void *)dev, (__bridge void *)q, BM_ODE_GPU,
                            &e_gpu, msg, sizeof msg) == BM_OK, "auto route: gpu engine");
    CHECK(bm_gpu_ode_create((__bridge void *)dev, (__bridge void *)q, BM_ODE_AUTO,
                            &e_auto, msg, sizeof msg) == BM_OK, "auto route: auto engine");
    CHECK(bm_gpu_ode_create((__bridge void *)dev, (__bridge void *)q, BM_ODE_CPU,
                            &e_cpu, msg, sizeof msg) == BM_OK, "auto route: cpu engine");

    const uint32_t small_b = 8u, large_b = 8192u;
    for (int arm = 0; arm < 2; arm++) {
        const uint32_t B = arm == 0 ? small_b : large_b;
        const uint32_t D = 4u;
        const size_t ybytes = (size_t)B * D * 4u;
        const size_t pbytes = (size_t)B * 4u * 4u;
        float *y0 = (float *)malloc(ybytes);
        float *yc = (float *)malloc(ybytes);
        float *ya = (float *)malloc(ybytes);
        float *yg = (float *)malloc(ybytes);
        float *sp = (float *)malloc(pbytes);
        CHECK(y0 != NULL && yc != NULL && ya != NULL && yg != NULL && sp != NULL,
              "auto route: alloc");
        for (uint32_t i = 0u; i < B; i++) {
            for (uint32_t d = 0u; d < D; d++)
                y0[(size_t)i * D + d] = 0.05f * (float)(d + 1u) + 0.01f * (float)(i % 7u);
            sp[i * 4u + 0u] = 1.0f;
            sp[i * 4u + 1u] = 0.1f;
            sp[i * 4u + 2u] = 0.0f;
            sp[i * 4u + 3u] = 0.0f;
        }

        // rk45 ------------------------------------------------------------
        {
            bm_ode_rk45_params pr = {.batch = B, .dim = D,
                                     .method = BM_ODE_RK45_DOPRI5,
                                     .system = BM_ODE_SYS_HARMONIC,
                                     .mlp_hidden = 0u, .max_steps = 2000u,
                                     .t0 = 0.0f, .t1 = 1.0f, .h_init = 0.0f,
                                     .h_min = 1e-6f, .h_max = 0.1f, .rtol = 1e-6f,
                                     .atol = 1e-8f, .threads = 0u, .flags = 0u};
            bm_ode_info ci, ai, gi;
            memset(&ci, 0, sizeof ci);
            memset(&ai, 0, sizeof ai);
            memset(&gi, 0, sizeof gi);
            CHECK(bm_cpu_ode_rk45_f32(y0, sp, NULL, yc, NULL, NULL, NULL, &pr, &ci) ==
                      BM_OK, "rk45 auto route: cpu ref B=%u", B);
            id<MTLBuffer> by0 = make_shared(dev, ybytes, y0);
            id<MTLBuffer> bsp = make_shared(dev, pbytes, sp);
            id<MTLBuffer> bya = make_shared(dev, ybytes, NULL);
            CHECK(by0 != nil && bsp != nil && bya != nil, "rk45 auto route: bufs");
            CHECK(bm_gpu_ode_rk45_f32(e_auto, (__bridge void *)by0,
                                      (__bridge void *)bsp, NULL,
                                      (__bridge void *)bya, NULL, NULL, NULL, &pr,
                                      &ai) == BM_OK, "rk45 auto route: auto B=%u", B);
            memcpy(ya, bya.contents, ybytes);
            if (arm == 0) {
                CHECK(ai.gpu_batch == 0u && ai.cpu_batch == B,
                      "rk45 AUTO must use the CPU arm at batch %u (gpu_batch=%u)", B,
                      ai.gpu_batch);
                CHECK(ai.gpu_ns == 0.0,
                      "rk45 AUTO CPU arm must not run a command buffer");
                CHECK(memcmp(ya, yc, ybytes) == 0,
                      "rk45 AUTO CPU arm must match the CPU engine");
            } else {
                CHECK(ai.gpu_batch == B,
                      "rk45 AUTO must use the GPU arm at batch %u (gpu_batch=%u)", B,
                      ai.gpu_batch);
                id<MTLBuffer> byg = make_shared(dev, ybytes, NULL);
                CHECK(byg != nil, "rk45 auto route: gpu out buf");
                id<MTLBuffer> bg0 = make_shared(dev, ybytes, y0);
                CHECK(bg0 != nil, "rk45 auto route: gpu in buf");
                CHECK(bm_gpu_ode_rk45_f32(e_gpu, (__bridge void *)bg0,
                                          (__bridge void *)bsp, NULL,
                                          (__bridge void *)byg, NULL, NULL, NULL, &pr,
                                          &gi) == BM_OK,
                      "rk45 auto route: gpu ref B=%u", B);
                memcpy(yg, byg.contents, ybytes);
                CHECK(memcmp(ya, yg, ybytes) == 0,
                      "rk45 AUTO GPU arm must match the GPU engine");
            }
        }

        // stiff -----------------------------------------------------------
        {
            bm_ode_stiff_params ps = {.batch = B, .dim = D,
                                      .method = BM_ODE_STIFF_ROS4,
                                      .system = BM_ODE_STIFF_CHAIN,
                                      .max_steps = 2000u, .newton_iters = 0u,
                                      .t0 = 0.0f, .t1 = 1.0f, .h_init = 0.0f,
                                      .h_min = 1e-6f, .h_max = 0.1f, .rtol = 1e-6f,
                                      .atol = 1e-8f, .threads = 0u, .flags = 0u};
            for (uint32_t i = 0u; i < B; i++) {
                sp[i * 4u + 0u] = 0.5f;
                sp[i * 4u + 1u] = 1.0f;
                sp[i * 4u + 2u] = 0.1f;
            }
            bm_ode_info ci, ai, gi;
            memset(&ci, 0, sizeof ci);
            memset(&ai, 0, sizeof ai);
            memset(&gi, 0, sizeof gi);
            CHECK(bm_cpu_ode_stiff_f32(y0, sp, yc, NULL, NULL, NULL, &ps, &ci) == BM_OK,
                  "stiff auto route: cpu ref B=%u", B);
            id<MTLBuffer> by0 = make_shared(dev, ybytes, y0);
            id<MTLBuffer> bsp = make_shared(dev, pbytes, sp);
            id<MTLBuffer> bya = make_shared(dev, ybytes, NULL);
            CHECK(by0 != nil && bsp != nil && bya != nil, "stiff auto route: bufs");
            CHECK(bm_gpu_ode_stiff_f32(e_auto, (__bridge void *)by0,
                                       (__bridge void *)bsp, (__bridge void *)bya,
                                       NULL, NULL, NULL, &ps, &ai) == BM_OK,
                  "stiff auto route: auto B=%u", B);
            memcpy(ya, bya.contents, ybytes);
            if (arm == 0) {
                CHECK(ai.gpu_batch == 0u && ai.cpu_batch == B,
                      "stiff AUTO must use the CPU arm at batch %u (gpu_batch=%u)", B,
                      ai.gpu_batch);
                CHECK(ai.gpu_ns == 0.0,
                      "stiff AUTO CPU arm must not run a command buffer");
                CHECK(memcmp(ya, yc, ybytes) == 0,
                      "stiff AUTO CPU arm must match the CPU engine");
            } else {
                CHECK(ai.gpu_batch == B,
                      "stiff AUTO must use the GPU arm at batch %u (gpu_batch=%u)", B,
                      ai.gpu_batch);
                id<MTLBuffer> byg = make_shared(dev, ybytes, NULL);
                id<MTLBuffer> bg0 = make_shared(dev, ybytes, y0);
                CHECK(byg != nil && bg0 != nil, "stiff auto route: gpu bufs");
                CHECK(bm_gpu_ode_stiff_f32(e_gpu, (__bridge void *)bg0,
                                           (__bridge void *)bsp,
                                           (__bridge void *)byg, NULL, NULL, NULL, &ps,
                                           &gi) == BM_OK,
                      "stiff auto route: gpu ref B=%u", B);
                memcpy(yg, byg.contents, ybytes);
                CHECK(memcmp(ya, yg, ybytes) == 0,
                      "stiff AUTO GPU arm must match the GPU engine");
            }
        }

        // adjoint ---------------------------------------------------------
        {
            const uint32_t hid = 8u;
            const size_t nw = bm_ode_mlp_weight_count(D, hid);
            float *mw = (float *)malloc(nw * 4u);
            float *dw = (float *)malloc(nw * 4u);
            float *tgt = (float *)malloc(ybytes);
            CHECK(mw != NULL && dw != NULL && tgt != NULL, "adjoint auto route: alloc");
            for (size_t i = 0u; i < nw; i++)
                mw[i] = 0.02f * (float)((int)(i % 17u) - 8);
            for (size_t i = 0u; i < (size_t)B * D; i++) tgt[i] = 0.1f;
            bm_ode_adjoint_params pa = {.batch = B, .dim = D, .hidden_dim = hid,
                                        .n_steps = 64u,
                                        .scheme = BM_ODE_ADJOINT_RK4,
                                        .t0 = 0.0f, .t1 = 1.0f, .threads = 0u,
                                        .flags = 0u};
            float loss = 0.0f;
            bm_ode_info ci, ai, gi;
            memset(&ci, 0, sizeof ci);
            memset(&ai, 0, sizeof ai);
            memset(&gi, 0, sizeof gi);
            CHECK(bm_cpu_ode_adjoint_f32(y0, tgt, mw, yc, NULL, dw, &loss, &pa, &ci) ==
                      BM_OK, "adjoint auto route: cpu ref B=%u", B);
            id<MTLBuffer> by0 = make_shared(dev, ybytes, y0);
            id<MTLBuffer> btgt = make_shared(dev, ybytes, tgt);
            id<MTLBuffer> bw = make_shared(dev, nw * 4u, mw);
            id<MTLBuffer> bya = make_shared(dev, ybytes, NULL);
            id<MTLBuffer> bdw = make_shared(dev, nw * 4u, NULL);
            CHECK(by0 != nil && btgt != nil && bw != nil && bya != nil && bdw != nil,
                  "adjoint auto route: bufs");
            CHECK(bm_gpu_ode_adjoint_f32(e_auto, (__bridge void *)by0,
                                         (__bridge void *)btgt, (__bridge void *)bw,
                                         (__bridge void *)bya, NULL,
                                         (__bridge void *)bdw, NULL, &pa, &ai) == BM_OK,
                  "adjoint auto route: auto B=%u", B);
            memcpy(ya, bya.contents, ybytes);
            if (arm == 0) {
                CHECK(ai.gpu_batch == 0u && ai.cpu_batch == B,
                      "adjoint AUTO must use the CPU arm at batch %u (gpu_batch=%u)", B,
                      ai.gpu_batch);
                CHECK(ai.gpu_ns == 0.0,
                      "adjoint AUTO CPU arm must not run a command buffer");
                CHECK(memcmp(ya, yc, ybytes) == 0,
                      "adjoint AUTO CPU arm must match the CPU engine");
            } else {
                CHECK(ai.gpu_batch == B,
                      "adjoint AUTO must use the GPU arm at batch %u (gpu_batch=%u)", B,
                      ai.gpu_batch);
                id<MTLBuffer> byg = make_shared(dev, ybytes, NULL);
                id<MTLBuffer> bg0 = make_shared(dev, ybytes, y0);
                id<MTLBuffer> bdw2 = make_shared(dev, nw * 4u, NULL);
                CHECK(byg != nil && bg0 != nil && bdw2 != nil,
                      "adjoint auto route: gpu bufs");
                CHECK(bm_gpu_ode_adjoint_f32(e_gpu, (__bridge void *)bg0,
                                             (__bridge void *)btgt,
                                             (__bridge void *)bw,
                                             (__bridge void *)byg, NULL,
                                             (__bridge void *)bdw2, NULL, &pa,
                                             &gi) == BM_OK,
                      "adjoint auto route: gpu ref B=%u", B);
                memcpy(yg, byg.contents, ybytes);
                CHECK(memcmp(ya, yg, ybytes) == 0,
                      "adjoint AUTO GPU arm must match the GPU engine");
            }
            free(mw);
            free(dw);
            free(tgt);
        }

        // sde -------------------------------------------------------------
        {
            const size_t covbytes = (size_t)D * D * 4u;
            float *cov = (float *)malloc(covbytes);
            float *mean_c = (float *)malloc((size_t)D * 4u);
            float *mean_g = (float *)malloc((size_t)D * 4u);
            CHECK(cov != NULL && mean_c != NULL && mean_g != NULL,
                  "sde auto route: alloc");
            memset(mean_c, 0, (size_t)D * 4u);
            memset(mean_g, 0, (size_t)D * 4u);
            for (uint32_t i = 0u; i < B; i++) {
                sp[i * 4u + 0u] = 0.05f;
                sp[i * 4u + 1u] = 0.2f;
                sp[i * 4u + 2u] = 0.0f;
                sp[i * 4u + 3u] = 0.0f;
            }
            bm_ode_sde_params pd = {.n_paths = B, .dim = D, .n_steps = 64u,
                                    .scheme = BM_ODE_SDE_MILSTEIN,
                                    .system = BM_ODE_SDE_GBM, .t0 = 0.0f,
                                    .t1 = 1.0f, .seed = 12345ull, .threads = 0u,
                                    .flags = 0u};
            bm_ode_info ci, ai, gi;
            memset(&ci, 0, sizeof ci);
            memset(&ai, 0, sizeof ai);
            memset(&gi, 0, sizeof gi);
            CHECK(bm_cpu_ode_sde_f32(y0, sp, yc, mean_c, cov, &pd, &ci) == BM_OK,
                  "sde auto route: cpu ref B=%u", B);
            id<MTLBuffer> by0 = make_shared(dev, ybytes, y0);
            id<MTLBuffer> bsp = make_shared(dev, pbytes, sp);
            id<MTLBuffer> bya = make_shared(dev, ybytes, NULL);
            id<MTLBuffer> bcov = make_shared(dev, covbytes, NULL);
            id<MTLBuffer> bmean = make_shared(dev, (size_t)D * 4u, mean_g);
            CHECK(by0 != nil && bsp != nil && bya != nil && bcov != nil &&
                      bmean != nil,
                  "sde auto route: bufs");
            CHECK(bm_gpu_ode_sde_f32(e_auto, (__bridge void *)by0,
                                     (__bridge void *)bsp, (__bridge void *)bya,
                                     (__bridge void *)bmean, (__bridge void *)bcov,
                                     &pd, &ai) == BM_OK,
                  "sde auto route: auto B=%u", B);
            memcpy(ya, bya.contents, ybytes);
            if (arm == 0) {
                CHECK(ai.gpu_batch == 0u && ai.cpu_batch == B,
                      "sde AUTO must use the CPU arm at %u paths (gpu_batch=%u)", B,
                      ai.gpu_batch);
                CHECK(ai.gpu_ns == 0.0,
                      "sde AUTO CPU arm must not run a command buffer");
                CHECK(memcmp(ya, yc, ybytes) == 0,
                      "sde AUTO CPU arm must match the CPU engine");
            } else {
                CHECK(ai.gpu_batch == B,
                      "sde AUTO must use the GPU arm at %u paths (gpu_batch=%u)", B,
                      ai.gpu_batch);
                id<MTLBuffer> byg = make_shared(dev, ybytes, NULL);
                id<MTLBuffer> bg0 = make_shared(dev, ybytes, y0);
                id<MTLBuffer> bcov2 = make_shared(dev, covbytes, NULL);
                id<MTLBuffer> bmean2 = make_shared(dev, (size_t)D * 4u, mean_g);
                CHECK(byg != nil && bg0 != nil && bcov2 != nil && bmean2 != nil,
                      "sde auto route: gpu bufs");
                CHECK(bm_gpu_ode_sde_f32(e_gpu, (__bridge void *)bg0,
                                         (__bridge void *)bsp,
                                         (__bridge void *)byg,
                                         (__bridge void *)bmean2,
                                         (__bridge void *)bcov2, &pd, &gi) == BM_OK,
                      "sde auto route: gpu ref B=%u", B);
                memcpy(yg, byg.contents, ybytes);
                CHECK(memcmp(ya, yg, ybytes) == 0,
                      "sde AUTO GPU arm must match the GPU engine");
            }
            free(cov); free(mean_c); free(mean_g);
        }

        free(y0); free(yc); free(ya); free(yg); free(sp);
    }

    // 7. Adjoint dim floor. Its CPU arm starts at dim 26: below that the GPU arm is
    // faster once the machine is saturated, and a dim >= 32 stiff exclusion cannot fire
    // at all (see the comment on ODE_AUTO_ADJOINT_CPU_MIN_DIM).
    {
        const uint32_t hid = 8u, Nt = 64u;
        // dim 16 is below the adjoint floor, dim 30 is above it; both stay under the
        // batch*dim < 4096 work cut.
        const uint32_t dims[2] = {16u, 30u};
        const int want_cpu[2] = {0, 1};
        for (int k = 0; k < 2; k++) {
            const uint32_t B = 128u, D = dims[k];
            const size_t ybytes = (size_t)B * D * 4u;
            const size_t nw = bm_ode_mlp_weight_count(D, hid);
            float *y0 = (float *)calloc(ybytes, 1u);
            float *tgt = (float *)calloc(ybytes, 1u);
            float *mw = (float *)calloc(nw * 4u, 1u);
            CHECK(y0 != NULL && tgt != NULL && mw != NULL, "adjoint dim rule: alloc");
            bm_ode_adjoint_params pa = {.batch = B, .dim = D, .hidden_dim = hid,
                                        .n_steps = Nt,
                                        .scheme = BM_ODE_ADJOINT_RK4,
                                        .t0 = 0.0f, .t1 = 1.0f, .threads = 0u};
            id<MTLBuffer> by0 = make_shared(dev, ybytes, y0);
            id<MTLBuffer> btgt = make_shared(dev, ybytes, tgt);
            id<MTLBuffer> bw = make_shared(dev, nw * 4u, mw);
            id<MTLBuffer> bya = make_shared(dev, ybytes, NULL);
            id<MTLBuffer> bdw = make_shared(dev, nw * 4u, NULL);
            bm_ode_info ai;
            memset(&ai, 0, sizeof ai);
            CHECK(bm_gpu_ode_adjoint_f32(e_auto, (__bridge void *)by0,
                                         (__bridge void *)btgt, (__bridge void *)bw,
                                         (__bridge void *)bya, NULL,
                                         (__bridge void *)bdw, NULL, &pa, &ai) == BM_OK,
                  "adjoint dim rule: run dim %u", D);
            if (want_cpu[k]) {
                CHECK(ai.gpu_batch == 0u && ai.cpu_batch == B,
                      "adjoint AUTO must use the CPU arm at dim %u (gpu_batch=%u)", D,
                      ai.gpu_batch);
            } else {
                CHECK(ai.gpu_batch == B,
                      "adjoint AUTO must use the GPU arm at dim %u (gpu_batch=%u)", D,
                      ai.gpu_batch);
            }
            free(y0);
            free(tgt);
            free(mw);
        }
    }

    bm_gpu_ode_free(e_gpu);
    bm_gpu_ode_free(e_auto);
    bm_gpu_ode_free(e_cpu);
    return 0;
}

static int run_hw_suite(void)
{
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (dev == nil) {
            fprintf(stderr, "No Metal device available\n");
            return 77;
        }
        id<MTLCommandQueue> q = [dev newCommandQueue];
        CHECK(q != nil, "newCommandQueue");
        if (test_hw_create_and_split(dev, q) != 0) return 1;
        if (test_hw_all_kernels_parity(dev, q) != 0) return 1;
        if (test_hw_large_adjoint_and_stiff_reg_paths(dev, q) != 0) return 1;
        if (test_hw_distinct_summary_errors(dev, q) != 0) return 1;
        if (test_hw_private_buffer_matrix(dev, q) != 0) return 1;
        if (test_hw_hetero_extreme_splits_and_recal(dev, q) != 0) return 1;
        if (test_hw_single_cb_chaining_and_canaries(dev, q) != 0) return 1;
        if (test_hw_4caller_shared_handle_tsan(dev, q) != 0) return 1;
        if (test_hw_auto_routes(dev, q) != 0) return 1;
    }
    printf("ode_hw: all checks passed\n");
    return 0;
}

int main(int argc, char **argv)
{
    if (argc > 1 && strcmp(argv[1], "hw") == 0) {
        return run_hw_suite();
    }
    (void)max_abs_f32_f64;
    (void)max_abs_f32;
    RUN(test_validators_and_guards);
    RUN(test_cpu_rk45_all_systems_and_proofs);
    RUN(test_cpu_stiff_all_systems_and_pivots);
    RUN(test_cpu_adjoint_finite_diff_proof);
    RUN(test_cpu_sde_all_systems_and_strong_order);
    RUN(test_cpu_4thread_tsan);
    printf("test_ode: all non-hw checks passed\n");
    return g_fails == 0 ? 0 : 1;
}
