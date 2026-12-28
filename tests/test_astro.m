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

#include <baremetal/astro.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

// Constants that are exact in float, so the double references see the same
// values as the float descriptors.
#define MU_EARTH 398600.4375
#define R_EARTH 6378.137
#define J2_EARTH 1.08262668e-3
#define J3_EARTH -2.53265649e-6
#define J4_EARTH -1.61962159e-6
#define OMEGA_EARTH ((double)7.2921159e-5f)
#define OD_THETA0 ((double)0.2f)

static int g_fail = 0;

#define CHECK(cond, ...)                                                       \
    do {                                                                       \
        if (!(cond)) {                                                         \
            fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__);               \
            fprintf(stderr, __VA_ARGS__);                                      \
            fprintf(stderr, "\n");                                             \
            g_fail++;                                                          \
            return;                                                            \
        }                                                                      \
    } while (0)

#define CHECK_CONT(cond, ...)                                                  \
    do {                                                                       \
        if (!(cond)) {                                                         \
            fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__);               \
            fprintf(stderr, __VA_ARGS__);                                      \
            fprintf(stderr, "\n");                                             \
            g_fail++;                                                          \
        }                                                                      \
    } while (0)

static inline uint64_t sm64(uint64_t *s)
{
    uint64_t z = (*s += 0x9E3779B97F4A7C15ull);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}

static inline double rng_f01(uint64_t *s)
{
    return (double)(sm64(s) >> 11) * 0x1.0p-53;
}

static inline double rng_range(uint64_t *s, double lo, double hi)
{
    return lo + (hi - lo) * rng_f01(s);
}

static double rel_l2_f32_f64(const float *got, const double *ref, size_t n)
{
    double num = 0.0, den = 0.0;
    for (size_t i = 0u; i < n; i++) {
        if (!isfinite(got[i]) || !isfinite(ref[i])) return INFINITY;
        double d = (double)got[i] - ref[i];
        num += d * d;
        den += ref[i] * ref[i];
    }
    return sqrt(num) / (sqrt(den) + 1e-300);
}

static double rel_l2_f32_f32(const float *a, const float *b, size_t n)
{
    double num = 0.0, den = 0.0;
    for (size_t i = 0u; i < n; i++) {
        if (!isfinite(a[i]) || !isfinite(b[i])) return INFINITY;
        double d = (double)a[i] - (double)b[i];
        num += d * d;
        den += (double)b[i] * (double)b[i];
    }
    return sqrt(num) / (sqrt(den) + 1e-300);
}

static inline double dot3(const double *a, const double *b)
{
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

static inline void cross3(const double *a, const double *b, double *c)
{
    c[0] = a[1] * b[2] - a[2] * b[1];
    c[1] = a[2] * b[0] - a[0] * b[2];
    c[2] = a[0] * b[1] - a[1] * b[0];
}

static inline double norm3(const double *a)
{
    return sqrt(dot3(a, a));
}

// ---------------------------------------------------------------------------
// Independent double references
// ---------------------------------------------------------------------------

static void elements_to_rv(double mu, double a, double e, double inc,
                           double raan, double argp, double nu, double *x)
{
    double p = a * (1.0 - e * e);
    double r = p / (1.0 + e * cos(nu));
    double rp[2] = {r * cos(nu), r * sin(nu)};
    double vp[2] = {-sqrt(mu / p) * sin(nu), sqrt(mu / p) * (e + cos(nu))};
    double cO = cos(raan), sO = sin(raan), ci = cos(inc), si = sin(inc);
    double cw = cos(argp), sw = sin(argp);
    double P[3] = {cO * cw - sO * sw * ci, sO * cw + cO * sw * ci, sw * si};
    double Q[3] = {-cO * sw - sO * cw * ci, -sO * sw + cO * cw * ci, cw * si};
    for (int i = 0; i < 3; i++) {
        x[i] = rp[0] * P[i] + rp[1] * Q[i];
        x[i + 3] = vp[0] * P[i] + vp[1] * Q[i];
    }
}

// Classical anomaly two-body propagation (elliptic or hyperbolic), the
// reference for the universal-variable solver.
static int ref_kepler(const double *x0, double dt, double mu, double *x1)
{
    const double *r = x0, *v = x0 + 3;
    double r0 = norm3(r), v2 = dot3(v, v), rv = dot3(r, v);
    double alpha = 2.0 / r0 - v2 / mu;
    double f, g, fd, gd;
    double r1v[3];
    if (alpha > 0.0) {
        double a = 1.0 / alpha, n = sqrt(mu * alpha * alpha * alpha);
        double ec = 1.0 - r0 * alpha, es = rv / sqrt(mu * a);
        double e = hypot(ec, es);
        double E0 = atan2(es, ec);
        double M0 = E0 - es;
        double P = 2.0 * M_PI / n;
        double dtr = dt - nearbyint(dt / P) * P;
        double M1 = M0 + n * dtr;
        double E = e > 0.8 ? M1 + (M1 >= 0 ? 0.5 : -0.5) : M1 + e * sin(M1);
        for (int it = 0; it < 200; it++) {
            double fE = E - e * sin(E) - M1;
            double dE = fE / (1.0 - e * cos(E));
            E -= dE;
            if (fabs(dE) < 1e-15 * (1.0 + fabs(E))) break;
        }
        double dE = E - E0;
        f = 1.0 - a / r0 * (1.0 - cos(dE));
        g = dtr - (dE - sin(dE)) / n;
        for (int i = 0; i < 3; i++) r1v[i] = f * r[i] + g * v[i];
        double r1 = norm3(r1v);
        fd = -sqrt(mu * a) * sin(dE) / (r1 * r0);
        gd = 1.0 - a / r1 * (1.0 - cos(dE));
    } else if (alpha < 0.0) {
        double a = 1.0 / alpha, n = sqrt(-mu * alpha * alpha * alpha);
        double ech = 1.0 - r0 * alpha, esh = rv / sqrt(-mu * a);
        double e = sqrt(ech * ech - esh * esh);
        double H0 = asinh(esh / e);
        double M0 = e * sinh(H0) - H0;
        double M1 = M0 + n * dt;
        double H = asinh(M1 / e);
        for (int it = 0; it < 200; it++) {
            double fH = e * sinh(H) - H - M1;
            double dH = fH / (e * cosh(H) - 1.0);
            H -= dH;
            if (fabs(dH) < 1e-15 * (1.0 + fabs(H))) break;
        }
        double dH = H - H0;
        f = 1.0 - a / r0 * (1.0 - cosh(dH));
        g = dt - (sinh(dH) - dH) / n;
        for (int i = 0; i < 3; i++) r1v[i] = f * r[i] + g * v[i];
        double r1 = norm3(r1v);
        fd = -sqrt(-mu * a) * sinh(dH) / (r1 * r0);
        gd = 1.0 - a / r1 * (1.0 - cosh(dH));
    } else {
        return 1;
    }
    for (int i = 0; i < 3; i++) {
        x1[i] = r1v[i];
        x1[i + 3] = fd * r[i] + gd * v[i];
    }
    return 0;
}

typedef struct ref_field {
    double mu, r_eq, j2, j3, j4, c22, s22, omega, theta0, rho0, h0, scale_h;
} ref_field;

static void ref_accel(const ref_field *F, const double *x, double t, double bc,
                      double *a)
{
    const double *r = x, *v = x + 3;
    double rn = norm3(r);
    double m = F->mu / (rn * rn);
    for (int i = 0; i < 3; i++) a[i] = -m * r[i] / rn;
    double u = r[2] / rn;
    double terms[3] = {F->j2, F->j3, F->j4};
    for (int n = 2; n <= 4; n++) {
        double Jn = terms[n - 2];
        if (Jn == 0.0) continue;
        double P0 = 1.0, P1 = u, Pn = 0.0, dPn = 0.0;
        double Pm = P0, Pc = P1;
        for (int k = 2; k <= n; k++) {
            double Pk = ((2.0 * k - 1.0) * u * Pc - (k - 1.0) * Pm) / k;
            Pm = Pc;
            Pc = Pk;
        }
        Pn = Pc;
        dPn = n * (u * Pn - Pm) / (u * u - 1.0);
        double qn = pow(F->r_eq / rn, (double)n);
        double A = Jn * qn * ((n + 1.0) * Pn + u * dPn);
        double B = Jn * qn * dPn;
        for (int i = 0; i < 3; i++) a[i] += m * A * r[i] / rn;
        a[2] -= m * B;
    }
    if (F->c22 != 0.0 || F->s22 != 0.0) {
        double th = F->theta0 + F->omega * t;
        double c = cos(th), s = sin(th);
        double xb = c * r[0] + s * r[1], yb = c * r[1] - s * r[0];
        double Q = F->c22 * (xb * xb - yb * yb) + 2.0 * F->s22 * xb * yb;
        double gx = 2.0 * (F->c22 * xb + F->s22 * yb);
        double gy = 2.0 * (F->s22 * xb - F->c22 * yb);
        double f = 3.0 * F->mu * F->r_eq * F->r_eq / pow(rn, 5.0);
        double f5 = 5.0 * f * Q / (rn * rn);
        double abx = f * gx - f5 * xb, aby = f * gy - f5 * yb;
        a[0] += c * abx - s * aby;
        a[1] += s * abx + c * aby;
        a[2] -= f5 * r[2];
    }
    if (F->rho0 > 0.0) {
        double w[3] = {v[0] + F->omega * r[1], v[1] - F->omega * r[0], v[2]};
        double wn = norm3(w);
        double rho = F->rho0 * exp(-(rn - F->r_eq - F->h0) / F->scale_h);
        for (int i = 0; i < 3; i++) a[i] += -0.5 * bc * rho * wn * w[i];
    }
}

// E - omega h_z with the zonal and sectorial potential: conserved without
// drag, and drag against the co-rotating atmosphere only lowers it.
static double ref_jacobi(const ref_field *F, const double *x, double t)
{
    double rn = norm3(x), u = x[2] / rn, q = F->r_eq / rn;
    double p2 = 1.5 * u * u - 0.5, p3 = u * (2.5 * u * u - 1.5);
    double p4 = (4.375 * u * u - 3.75) * u * u + 0.375;
    double U = F->mu / rn *
               (1.0 - F->j2 * q * q * p2 - F->j3 * q * q * q * p3 -
                F->j4 * q * q * q * q * p4);
    double th = F->theta0 + F->omega * t, c = cos(th), s = sin(th);
    double xb = c * x[0] + s * x[1], yb = c * x[1] - s * x[0];
    U += 3.0 * F->mu * F->r_eq * F->r_eq *
         (F->c22 * (xb * xb - yb * yb) + 2.0 * F->s22 * xb * yb) /
         pow(rn, 5.0);
    double hz = x[0] * x[4] - x[1] * x[3];
    return 0.5 * dot3(x + 3, x + 3) - U - F->omega * hz;
}

static void ref_propagate(const ref_field *F, int rk4, double dt,
                          uint32_t steps, const double *x0, double bc,
                          double *x1)
{
    double x[6];
    memcpy(x, x0, sizeof x);
    const double w1 = 1.0 / (2.0 - cbrt(2.0)), w0 = -cbrt(2.0) * w1;
    for (uint32_t s = 0u; s < steps; s++) {
        double t = (double)s * dt;
        if (!rk4) {
            const double c[4] = {0.5 * w1, 0.5 * (w0 + w1), 0.5 * (w0 + w1),
                                 0.5 * w1};
            const double d[3] = {w1, w0, w1};
            double tc = 0.0;
            for (int k = 0; k < 4; k++) {
                for (int i = 0; i < 3; i++) x[i] += c[k] * dt * x[i + 3];
                tc += c[k];
                if (k == 3) break;
                double a[3];
                ref_accel(F, x, t + tc * dt, bc, a);
                for (int i = 0; i < 3; i++) x[i + 3] += d[k] * dt * a[i];
            }
        } else {
            double k1[6], k2[6], k3[6], k4[6], y[6], a[3];
            ref_accel(F, x, t, bc, a);
            for (int i = 0; i < 3; i++) {
                k1[i] = x[i + 3];
                k1[i + 3] = a[i];
            }
            for (int i = 0; i < 6; i++) y[i] = x[i] + 0.5 * dt * k1[i];
            ref_accel(F, y, t + 0.5 * dt, bc, a);
            for (int i = 0; i < 3; i++) {
                k2[i] = y[i + 3];
                k2[i + 3] = a[i];
            }
            for (int i = 0; i < 6; i++) y[i] = x[i] + 0.5 * dt * k2[i];
            ref_accel(F, y, t + 0.5 * dt, bc, a);
            for (int i = 0; i < 3; i++) {
                k3[i] = y[i + 3];
                k3[i + 3] = a[i];
            }
            for (int i = 0; i < 6; i++) y[i] = x[i] + dt * k3[i];
            ref_accel(F, y, t + dt, bc, a);
            for (int i = 0; i < 3; i++) {
                k4[i] = y[i + 3];
                k4[i + 3] = a[i];
            }
            for (int i = 0; i < 6; i++) {
                x[i] += dt / 6.0 * (k1[i] + 2.0 * (k2[i] + k3[i]) + k4[i]);
            }
        }
    }
    memcpy(x1, x, sizeof x);
}

// Chan's series for the isotropic 2D Gaussian over a disk, independent of
// the library's Foster quadrature.
// P(K > m) for K ~ Poisson(b), summed directly when it is the small side.
static double poisson_tail(double b, uint32_t m)
{
    double lb = log(b);
    if ((double)m < b) {
        double head = 0.0;
        for (uint32_t k = 0u; k <= m; k++) {
            head += exp(-b + (double)k * lb - lgamma((double)k + 1.0));
        }
        return fmax(0.0, 1.0 - head);
    }
    double sum = 0.0;
    for (uint32_t k = m + 1u;; k++) {
        double t = exp(-b + (double)k * lb - lgamma((double)k + 1.0));
        sum += t;
        if (t <= 1e-18 * sum || t == 0.0) break;
    }
    return sum;
}

static double ref_pc_chan(double d, double R, double sigma)
{
    double a = 0.5 * (d / sigma) * (d / sigma);
    double b = 0.5 * (R / sigma) * (R / sigma);
    double la = a > 0.0 ? log(a) : -INFINITY;
    double sum = 0.0;
    uint32_t mmax = (uint32_t)(a + 14.0 * sqrt(a) + 60.0);
    for (uint32_t m = 0u; m <= mmax; m++) {
        double lp = m == 0u ? -a : -a + (double)m * la - lgamma((double)m + 1.0);
        double w = exp(lp);
        if (w == 0.0) continue;
        sum += w * poisson_tail(b, m);
    }
    return fmin(sum, 1.0);
}

static void ref_hermite_min(const double *p0, const double *v0,
                            const double *p1, const double *v1, double dtk,
                            double *dmin, double *s_out)
{
    double A[3], B[3], C[3], D[3];
    for (int q = 0; q < 3; q++) {
        A[q] = p0[q];
        B[q] = dtk * v0[q];
        C[q] = 3.0 * (p1[q] - p0[q]) - dtk * (2.0 * v0[q] + v1[q]);
        D[q] = 2.0 * (p0[q] - p1[q]) + dtk * (v0[q] + v1[q]);
    }
    double best = INFINITY, bs = 0.0;
    for (int i = 0; i <= 2000; i++) {
        double s = (double)i / 2000.0, f = 0.0;
        for (int q = 0; q < 3; q++) {
            double p = A[q] + s * (B[q] + s * (C[q] + s * D[q]));
            f += p * p;
        }
        if (f < best) {
            best = f;
            bs = s;
        }
    }
    double lo = fmax(0.0, bs - 1.0 / 2000.0), hi = fmin(1.0, bs + 1.0 / 2000.0);
    for (int it = 0; it < 200; it++) {
        double m1 = lo + (hi - lo) / 3.0, m2 = hi - (hi - lo) / 3.0;
        double f1 = 0.0, f2 = 0.0;
        for (int q = 0; q < 3; q++) {
            double a = A[q] + m1 * (B[q] + m1 * (C[q] + m1 * D[q]));
            double b = A[q] + m2 * (B[q] + m2 * (C[q] + m2 * D[q]));
            f1 += a * a;
            f2 += b * b;
        }
        if (f1 < f2) hi = m2;
        else lo = m1;
    }
    double s = 0.5 * (lo + hi), f = 0.0;
    for (int q = 0; q < 3; q++) {
        double p = A[q] + s * (B[q] + s * (C[q] + s * D[q]));
        f += p * p;
    }
    *dmin = sqrt(fmin(f, best));
    *s_out = s;
}

static void station_frame(const float *st, double theta, double om,
                          double *rs, double *vs, double *up, double *ea,
                          double *no)
{
    double c = cos(theta), s = sin(theta);
    rs[0] = c * st[0] - s * st[1];
    rs[1] = s * st[0] + c * st[1];
    rs[2] = st[2];
    vs[0] = -om * rs[1];
    vs[1] = om * rs[0];
    vs[2] = 0.0;
    double rn = norm3(rs);
    for (int i = 0; i < 3; i++) up[i] = rs[i] / rn;
    double h = hypot(up[0], up[1]);
    ea[0] = -up[1] / h;
    ea[1] = up[0] / h;
    ea[2] = 0.0;
    cross3(up, ea, no);
}

static void ref_measure(const double *x, const float *st, double t,
                        double om, double th0, double *m)
{
    double rs[3], vs[3], up[3], ea[3], no[3];
    station_frame(st, th0 + om * t, om, rs, vs, up, ea, no);
    double rho[3], w[3];
    for (int i = 0; i < 3; i++) {
        rho[i] = x[i] - rs[i];
        w[i] = x[i + 3] - vs[i];
    }
    double rn = norm3(rho);
    double pe = dot3(rho, ea), pn = dot3(rho, no), pu = dot3(rho, up);
    m[0] = rn;
    m[1] = dot3(rho, w) / rn;
    m[2] = atan2(pe, pn);
    m[3] = atan2(pu, hypot(pe, pn));
}

static void random_leo_e(uint64_t *rng, double emax, double *x)
{
    double a = R_EARTH + rng_range(rng, 400.0, 1500.0);
    double e = rng_range(rng, 0.0, emax);
    elements_to_rv(MU_EARTH, a, e, rng_range(rng, 0.1, 3.0),
                   rng_range(rng, 0.0, 2.0 * M_PI),
                   rng_range(rng, 0.0, 2.0 * M_PI),
                   rng_range(rng, 0.0, 2.0 * M_PI), x);
}

static void random_leo(uint64_t *rng, double *x)
{
    random_leo_e(rng, 0.02, x);
}

// ---------------------------------------------------------------------------
// Validators
// ---------------------------------------------------------------------------

static void test_validators(void)
{
    bm_astro_params pr = {0u, 0u};
    CHECK_CONT(bm_astro_params_check(NULL) == BM_OK, "null params");
    pr.threads = BM_ASTRO_MAX_THREADS + 1u;
    CHECK_CONT(bm_astro_params_check(&pr) == BM_ERR_RANGE, "threads");
    pr.threads = 0u;
    pr.flags = 1u;
    CHECK_CONT(bm_astro_params_check(&pr) == BM_ERR_ARG, "flags");

    bm_astro_kepler_desc kd = {16u, 0u, (float)MU_EARTH};
    CHECK_CONT(bm_astro_kepler_desc_check(&kd) == BM_OK, "kepler ok");
    kd.n = 0u;
    CHECK_CONT(bm_astro_kepler_desc_check(&kd) == BM_ERR_RANGE, "kepler n");
    kd.n = 16u;
    kd.mu = -1.0f;
    CHECK_CONT(bm_astro_kepler_desc_check(&kd) == BM_ERR_ARG, "kepler mu");
    kd.mu = NAN;
    CHECK_CONT(bm_astro_kepler_desc_check(&kd) == BM_ERR_ARG, "kepler mu nan");
    CHECK_CONT(bm_astro_kepler_desc_check(NULL) == BM_ERR_ARG, "kepler null");

    bm_astro_propagate_desc pd;
    memset(&pd, 0, sizeof pd);
    pd.n = 4u;
    pd.n_steps = 8u;
    pd.dt = 10.0f;
    pd.mu = (float)MU_EARTH;
    pd.r_eq = (float)R_EARTH;
    CHECK_CONT(bm_astro_propagate_desc_check(&pd) == BM_OK, "prop ok");
    pd.integrator = (bm_astro_integrator)7;
    CHECK_CONT(bm_astro_propagate_desc_check(&pd) == BM_ERR_ARG, "integ");
    pd.integrator = BM_ASTRO_INTEG_YOSHIDA4;
    pd.rho0 = 1e-9f;
    pd.scale_h = 60.0f;
    CHECK_CONT(bm_astro_propagate_desc_check(&pd) == BM_ERR_ARG,
               "yoshida with drag");
    pd.integrator = BM_ASTRO_INTEG_AUTO;
    CHECK_CONT(bm_astro_propagate_desc_check(&pd) == BM_OK, "auto drag");
    pd.scale_h = 0.0f;
    CHECK_CONT(bm_astro_propagate_desc_check(&pd) == BM_ERR_ARG, "scale_h");
    pd.rho0 = 0.0f;
    pd.dt = 0.0f;
    CHECK_CONT(bm_astro_propagate_desc_check(&pd) == BM_ERR_ARG, "dt zero");
    pd.dt = 10.0f;
    pd.n_steps = BM_ASTRO_MAX_STEPS + 1u;
    CHECK_CONT(bm_astro_propagate_desc_check(&pd) == BM_ERR_RANGE, "steps");

    bm_astro_lambert_desc ld = {8u, 0u, 0u, (float)MU_EARTH};
    CHECK_CONT(bm_astro_lambert_desc_check(&ld) == BM_OK, "lambert ok");
    ld.flags = BM_ASTRO_LAMBERT_RIGHT_BRANCH;
    CHECK_CONT(bm_astro_lambert_desc_check(&ld) == BM_ERR_ARG,
               "right branch zero revs");
    ld.revs = BM_ASTRO_MAX_REVS + 1u;
    CHECK_CONT(bm_astro_lambert_desc_check(&ld) == BM_ERR_RANGE, "revs");
    ld.revs = 1u;
    ld.flags = 8u;
    CHECK_CONT(bm_astro_lambert_desc_check(&ld) == BM_ERR_ARG, "flags");

    bm_astro_conjunction_desc cd = {4u, 16u, 8u, 4u, 0u, (float)MU_EARTH,
                                    600.0f, 5.0f, 0.01f, 0.1f};
    CHECK_CONT(bm_astro_conjunction_desc_check(&cd) == BM_OK, "conj ok");
    cd.n_intervals = BM_ASTRO_MAX_INTERVALS + 1u;
    CHECK_CONT(bm_astro_conjunction_desc_check(&cd) == BM_ERR_RANGE, "K");
    cd.n_intervals = 256u;
    cd.n_primary = BM_ASTRO_MAX_OBJECTS;
    cd.n_catalog = BM_ASTRO_MAX_OBJECTS;
    CHECK_CONT(bm_astro_conjunction_desc_check(&cd) == BM_ERR_RANGE,
               "scratch cap");
    cd.n_primary = 4u;
    cd.n_catalog = 16u;
    cd.sigma = 0.0f;
    CHECK_CONT(bm_astro_conjunction_desc_check(&cd) == BM_ERR_ARG, "sigma");

    bm_astro_od_desc od;
    memset(&od, 0, sizeof od);
    od.n_batch = 2u;
    od.n_obs = 8u;
    od.n_stations = 2u;
    od.max_iter = 10u;
    od.mu = (float)MU_EARTH;
    od.sigma_range = 0.01f;
    od.sigma_range_rate = 1e-5f;
    od.sigma_angle = 1e-4f;
    CHECK_CONT(bm_astro_od_desc_check(&od) == BM_OK, "od ok");
    od.flags = BM_ASTRO_OD_RANGE;
    od.n_obs = 5u;
    CHECK_CONT(bm_astro_od_desc_check(&od) == BM_ERR_RANGE,
               "od too few measurements");
    od.n_obs = 6u;
    CHECK_CONT(bm_astro_od_desc_check(&od) == BM_OK, "od range only");
    od.flags = 16u;
    CHECK_CONT(bm_astro_od_desc_check(&od) == BM_ERR_ARG, "od flags");
}

// ---------------------------------------------------------------------------
// Kepler
// ---------------------------------------------------------------------------

static void make_kepler_set(uint64_t seed, uint32_t n, float *x, float *dt)
{
    uint64_t rng = seed;
    for (uint32_t i = 0u; i < n; i++) {
        double s[6];
        double a, e, dtv;
        int hyper = (i % 5u) == 4u;
        if (!hyper) {
            a = R_EARTH + rng_range(&rng, 300.0, 40000.0);
            e = rng_range(&rng, 0.0, 0.9);
            if (a * (1.0 - e) < R_EARTH + 150.0) e = 1.0 - (R_EARTH + 150.0) / a;
            double per = 2.0 * M_PI * sqrt(a * a * a / MU_EARTH);
            dtv = rng_range(&rng, -3.0, 3.0) * per;
        } else {
            e = rng_range(&rng, 1.1, 3.0);
            a = -rng_range(&rng, 8000.0, 60000.0);
            dtv = rng_range(&rng, -20000.0, 20000.0);
        }
        double numax = hyper ? 0.8 * acos(-1.0 / e) : M_PI;
        elements_to_rv(MU_EARTH, a, e, rng_range(&rng, 0.0, M_PI),
                       rng_range(&rng, 0.0, 2.0 * M_PI),
                       rng_range(&rng, 0.0, 2.0 * M_PI),
                       rng_range(&rng, -numax, numax), s);
        for (int k = 0; k < 6; k++) x[i * 6u + k] = (float)s[k];
        dt[i] = (float)dtv;
    }
}

static void kepler_reference(uint32_t n, const float *x, const float *dt,
                             double *ref)
{
    for (uint32_t i = 0u; i < n; i++) {
        double s[6];
        for (int k = 0; k < 6; k++) s[k] = (double)x[i * 6u + k];
        ref_kepler(s, (double)dt[i], MU_EARTH, ref + i * 6u);
    }
}

static void test_cpu_kepler(void)
{
    const uint32_t n = 4096u;
    float *x = malloc(n * 24u), *dt = malloc(n * 4u), *out = malloc(n * 24u);
    float *back = malloc(n * 24u), *ndt = malloc(n * 4u);
    double *ref = malloc(n * 48u);
    CHECK(x && dt && out && back && ndt && ref, "alloc");
    make_kepler_set(0x137u, n, x, dt);
    kepler_reference(n, x, dt, ref);
    bm_astro_kepler_desc kd = {n, 0u, (float)MU_EARTH};
    bm_astro_kepler_info info;
    bm_status st = bm_cpu_astro_kepler_f32(&kd, x, dt, out, NULL, NULL, &info);
    CHECK_CONT(st == BM_OK, "kepler status %d", st);
    double e = rel_l2_f32_f64(out, ref, n * 6u);
    CHECK_CONT(e < 1e-6, "kepler cpu vs classical reference rel_l2 %.3e", e);
    CHECK_CONT(info.max_lagrange_residual < 1e-12,
               "lagrange identity %.3e", info.max_lagrange_residual);
    CHECK_CONT(info.max_energy_drift < 2e-6, "energy %.3e",
               info.max_energy_drift);
    CHECK_CONT(info.max_momentum_drift < 2e-6, "momentum %.3e",
               info.max_momentum_drift);

    // Eccentricity vector (Laplace-Runge-Lenz) conservation.
    double worst = 0.0;
    for (uint32_t i = 0u; i < n; i++) {
        double ev[2][3];
        for (int w = 0; w < 2; w++) {
            double s[6];
            for (int k = 0; k < 6; k++) {
                s[k] = (double)(w == 0 ? x[i * 6u + k] : out[i * 6u + k]);
            }
            double h[3], vxh[3];
            cross3(s, s + 3, h);
            cross3(s + 3, h, vxh);
            double rn = norm3(s);
            for (int k = 0; k < 3; k++) {
                ev[w][k] = vxh[k] / MU_EARTH - s[k] / rn;
            }
        }
        double d[3] = {ev[1][0] - ev[0][0], ev[1][1] - ev[0][1],
                       ev[1][2] - ev[0][2]};
        worst = fmax(worst, norm3(d));
    }
    CHECK_CONT(worst < 5e-6, "eccentricity vector drift %.3e", worst);

    // Reversibility: +dt then -dt returns to the start.
    for (uint32_t i = 0u; i < n; i++) ndt[i] = -dt[i];
    st = bm_cpu_astro_kepler_f32(&kd, out, ndt, back, NULL, NULL, NULL);
    CHECK_CONT(st == BM_OK, "reverse status");
    e = rel_l2_f32_f32(back, x, n * 6u);
    CHECK_CONT(e < 2e-6, "time reversibility rel_l2 %.3e", e);

    // Non-finite input and a degenerate state.
    x[3] = NAN;
    st = bm_cpu_astro_kepler_f32(&kd, x, dt, out, NULL, NULL, NULL);
    CHECK_CONT(st == BM_ERR_NONFINITE, "nan status %d", st);
    CHECK_CONT(out[0] == 0.0f && out[5] == 0.0f, "nan item zeroed");
    for (int k = 0; k < 6; k++) x[k] = 0.0f;
    st = bm_cpu_astro_kepler_f32(&kd, x, dt, out, NULL, NULL, NULL);
    CHECK_CONT(st == BM_ERR_RANGE, "zero radius status %d", st);
    st = bm_cpu_astro_kepler_f32(&kd, x, dt, x, NULL, NULL, NULL);
    CHECK_CONT(st == BM_ERR_ARG, "aliasing rejected");
    free(x);
    free(dt);
    free(out);
    free(back);
    free(ndt);
    free(ref);
}

static void test_cpu_kepler_stm(void)
{
    const uint32_t n = 64u;
    float *x = malloc(n * 24u), *dt = malloc(n * 4u), *out = malloc(n * 24u);
    float *stm = malloc(n * 144u);
    CHECK(x && dt && out && stm, "alloc");
    make_kepler_set(0xA57u, n, x, dt);
    bm_astro_kepler_desc kd = {n, 0u, (float)MU_EARTH};
    bm_status st = bm_cpu_astro_kepler_f32(&kd, x, dt, out, stm, NULL, NULL);
    CHECK(st == BM_OK, "stm status %d", st);
    double worst = 0.0, worst_det = 0.0;
    for (uint32_t i = 0u; i < n; i++) {
        double s[6];
        for (int k = 0; k < 6; k++) s[k] = (double)x[i * 6u + k];
        double fd[36];
        for (int j = 0; j < 6; j++) {
            double h = 1e-6 * norm3(j < 3 ? s : s + 3);
            double sp[6], sm[6], xp[6], xm[6];
            memcpy(sp, s, sizeof sp);
            memcpy(sm, s, sizeof sm);
            sp[j] += h;
            sm[j] -= h;
            ref_kepler(sp, (double)dt[i], MU_EARTH, xp);
            ref_kepler(sm, (double)dt[i], MU_EARTH, xm);
            for (int r = 0; r < 6; r++) fd[r * 6 + j] = (xp[r] - xm[r]) / (2 * h);
        }
        double num = 0.0, den = 0.0;
        double M[36];
        for (int k = 0; k < 36; k++) {
            double g = (double)stm[i * 36u + k];
            M[k] = g;
            num += (g - fd[k]) * (g - fd[k]);
            den += fd[k] * fd[k];
        }
        worst = fmax(worst, sqrt(num / den));
        // det = 1 to within what float rounding of the entries allows: the
        // first-order bound u * sum |inv(M)_ji M_ij| with the symplectic
        // inverse inv(M) = -J M^T J.
        double cond = 0.0;
        for (int r = 0; r < 6; r++) {
            for (int c = 0; c < 6; c++) {
                int rr = r < 3 ? r + 3 : r - 3, cc = c < 3 ? c + 3 : c - 3;
                double sgn = (r < 3) == (c < 3) ? 1.0 : -1.0;
                double inv_cr = sgn * M[rr * 6 + cc];
                cond += fabs(inv_cr * M[r * 6 + c]);
            }
        }
        double det = 1.0;
        for (int c = 0; c < 6; c++) {
            int piv = c;
            for (int r = c + 1; r < 6; r++) {
                if (fabs(M[r * 6 + c]) > fabs(M[piv * 6 + c])) piv = r;
            }
            if (piv != c) {
                for (int k = 0; k < 6; k++) {
                    double t = M[c * 6 + k];
                    M[c * 6 + k] = M[piv * 6 + k];
                    M[piv * 6 + k] = t;
                }
                det = -det;
            }
            det *= M[c * 6 + c];
            for (int r = c + 1; r < 6; r++) {
                double f = M[r * 6 + c] / M[c * 6 + c];
                for (int k = c; k < 6; k++) M[r * 6 + k] -= f * M[c * 6 + k];
            }
        }
        worst_det = fmax(worst_det, fabs(det - 1.0) / (4.0 * 0x1.0p-24 * cond));
    }
    CHECK_CONT(worst < 1e-4, "stm vs central differences rel %.3e", worst);
    CHECK_CONT(worst_det < 1.0,
               "stm determinant |det - 1| over its float rounding bound %.3e",
               worst_det);
    free(x);
    free(dt);
    free(out);
    free(stm);
}

// ---------------------------------------------------------------------------
// Gravity-field propagation
// ---------------------------------------------------------------------------

static bm_astro_propagate_desc earth_prop_desc(uint32_t n, uint32_t steps,
                                               float dt, int tess, int drag)
{
    bm_astro_propagate_desc d;
    memset(&d, 0, sizeof d);
    d.n = n;
    d.n_steps = steps;
    d.integrator = drag ? BM_ASTRO_INTEG_RK4 : BM_ASTRO_INTEG_YOSHIDA4;
    d.dt = dt;
    d.mu = (float)MU_EARTH;
    d.r_eq = (float)R_EARTH;
    d.j2 = (float)J2_EARTH;
    d.j3 = (float)J3_EARTH;
    d.j4 = (float)J4_EARTH;
    d.omega = (float)OMEGA_EARTH;
    if (tess) {
        d.c22 = 1.57446e-6f;
        d.s22 = -9.03803e-7f;
        d.theta0 = 0.3f;
    }
    if (drag) {
        d.rho0 = 2.0e-5f;
        d.h0 = 300.0f;
        d.scale_h = 60.0f;
    }
    return d;
}

static ref_field field_of(const bm_astro_propagate_desc *d)
{
    ref_field F = {d->mu,     d->r_eq,   d->j2,    d->j3,   d->j4,
                   d->c22,    d->s22,    d->omega, d->theta0, d->rho0,
                   d->h0,     d->scale_h};
    return F;
}

static void prop_reference(const bm_astro_propagate_desc *d, const float *x,
                           const float *bc, double *ref)
{
    ref_field F = field_of(d);
    int rk4 = d->integrator == BM_ASTRO_INTEG_RK4 || d->rho0 > 0.0f;
    for (uint32_t i = 0u; i < d->n; i++) {
        double s[6];
        for (int k = 0; k < 6; k++) s[k] = (double)x[i * 6u + k];
        ref_propagate(&F, rk4, (double)d->dt, d->n_steps, s,
                      bc ? (double)bc[i] : 0.0, ref + i * 6u);
    }
}

static void test_cpu_propagate(void)
{
    const uint32_t n = 67u;
    float *x = malloc(n * 24u), *out = malloc(n * 24u), *bc = malloc(n * 4u);
    double *ref = malloc(n * 48u);
    CHECK(x && out && bc && ref, "alloc");
    uint64_t rng = 0x5137u;
    for (uint32_t i = 0u; i < n; i++) {
        double s[6];
        random_leo(&rng, s);
        for (int k = 0; k < 6; k++) x[i * 6u + k] = (float)s[k];
        bc[i] = (float)rng_range(&rng, 0.005, 0.02);
    }
    for (int cfg = 0; cfg < 3; cfg++) {
        bm_astro_propagate_desc d =
            earth_prop_desc(n, 400u, 20.0f, cfg >= 1, cfg == 2);
        bm_astro_propagate_info info;
        bm_status st = bm_cpu_astro_propagate_f32(&d, x, cfg == 2 ? bc : NULL,
                                                  out, NULL, &info);
        CHECK_CONT(st == BM_OK, "prop cfg %d status %d", cfg, st);
        prop_reference(&d, x, cfg == 2 ? bc : NULL, ref);
        double e = rel_l2_f32_f64(out, ref, n * 6u);
        CHECK_CONT(e < 1e-5, "prop cfg %d vs double reference rel_l2 %.3e", cfg,
                   e);
        if (cfg < 2) {
            CHECK_CONT(info.max_energy_drift < 2e-6,
                       "cfg %d Jacobi energy drift %.3e", cfg,
                       info.max_energy_drift);
        }
        if (cfg == 0) {
            CHECK_CONT(info.max_hz_drift < 2e-6, "h_z drift %.3e",
                       info.max_hz_drift);
        }
        CHECK_CONT(info.min_radius > R_EARTH && info.min_radius < 9000.0,
                   "min radius %.3f", info.min_radius);
        if (cfg == 2) {
            // Drag lowers the Jacobi energy of every satellite.
            ref_field F = field_of(&d);
            double t_end = (double)d.dt * (double)d.n_steps;
            double drag_sum = 0.0;
            for (uint32_t i = 0u; i < n; i++) {
                double s0[6], s1[6];
                for (int k = 0; k < 6; k++) {
                    s0[k] = (double)x[i * 6u + k];
                    s1[k] = (double)out[i * 6u + k];
                }
                double e0 = ref_jacobi(&F, s0, 0.0);
                double e1 = ref_jacobi(&F, s1, t_end);
                if (!(e1 < e0 + 1e-6 * fabs(e0))) {
                    CHECK_CONT(0, "drag raised energy of item %u", i);
                    break;
                }
                drag_sum += e1 - e0;
            }
            CHECK_CONT(drag_sum < 0.0, "drag energy change %.3e", drag_sum);
        }
    }

    bm_astro_propagate_desc d = earth_prop_desc(n, 400u, 20.0f, 0, 0);
    d.integrator = BM_ASTRO_INTEG_RK4;
    bm_status st = bm_cpu_astro_propagate_f32(&d, x, NULL, out, NULL, NULL);
    prop_reference(&d, x, NULL, ref);
    CHECK_CONT(st == BM_OK && rel_l2_f32_f64(out, ref, n * 6u) < 1e-5,
               "rk4 without drag");

    // A satellite falling through the body is a range error.
    float plunge[6] = {7000.0f, 0.0f, 0.0f, -7.0f, 0.1f, 0.0f};
    d = earth_prop_desc(1u, 200u, 10.0f, 0, 0);
    st = bm_cpu_astro_propagate_f32(&d, plunge, NULL, out, NULL, NULL);
    CHECK_CONT(st == BM_ERR_RANGE, "plunge status %d", st);
    d = earth_prop_desc(n, 10u, 10.0f, 0, 1);
    bc[3] = -1.0f;
    st = bm_cpu_astro_propagate_f32(&d, x, bc, out, NULL, NULL);
    CHECK_CONT(st == BM_ERR_RANGE, "negative bc status %d", st);
    // Non-finite state outranks negative ballistic coefficient on the same item.
    float saved_x18 = x[18];
    x[18] = NAN;
    st = bm_cpu_astro_propagate_f32(&d, x, bc, out, NULL, NULL);
    CHECK_CONT(st == BM_ERR_NONFINITE, "nan state + neg bc status %d", st);
    x[18] = saved_x18;
    bc[3] = NAN;
    st = bm_cpu_astro_propagate_f32(&d, x, bc, out, NULL, NULL);
    CHECK_CONT(st == BM_ERR_NONFINITE, "nan bc status %d", st);
    st = bm_cpu_astro_propagate_f32(&d, x, NULL, out, NULL, NULL);
    CHECK_CONT(st == BM_ERR_ARG, "drag needs bc");
    free(x);
    free(out);
    free(bc);
    free(ref);
}

static double raan_of(const float *s)
{
    double r[3] = {s[0], s[1], s[2]}, v[3] = {s[3], s[4], s[5]}, h[3];
    cross3(r, v, h);
    return atan2(h[0], -h[1]);
}

static double argp_of(const float *s)
{
    double r[3] = {s[0], s[1], s[2]}, v[3] = {s[3], s[4], s[5]}, h[3], e[3],
           nn[3], vxh[3];
    cross3(r, v, h);
    cross3(v, h, vxh);
    double rn = norm3(r);
    for (int k = 0; k < 3; k++) e[k] = vxh[k] / MU_EARTH - r[k] / rn;
    nn[0] = -h[1];
    nn[1] = h[0];
    nn[2] = 0.0;
    double c = dot3(nn, e) / (norm3(nn) * norm3(e));
    double w = acos(fmax(-1.0, fmin(1.0, c)));
    return e[2] < 0.0 ? 2.0 * M_PI - w : w;
}

static double unwrap(double prev, double cur)
{
    while (cur - prev > M_PI) cur -= 2.0 * M_PI;
    while (cur - prev < -M_PI) cur += 2.0 * M_PI;
    return cur;
}

// Orbit-averaged secular J2 node and perigee rates against
// dOmega/dt = -3/2 n J2 (R/p)^2 cos i and
// domega/dt = 3/4 n J2 (R/p)^2 (5 cos^2 i - 1).
static void test_cpu_j2_secular(void)
{
    const double a = R_EARTH + 2000.0, e = 0.15, inc = 50.0 * M_PI / 180.0;
    double s0[6];
    elements_to_rv(MU_EARTH, a, e, inc, 0.4, 1.0, 0.0, s0);
    float x[6], y[6];
    for (int k = 0; k < 6; k++) x[k] = (float)s0[k];
    const double n = sqrt(MU_EARTH / (a * a * a));
    const double per = 2.0 * M_PI / n;
    const uint32_t chunks = 64u, orbits = 30u, sub = 8u;
    const float dt = (float)(per / (double)(chunks * sub));
    bm_astro_propagate_desc d = earth_prop_desc(1u, sub, dt, 0, 0);
    d.j3 = 0.0f;
    d.j4 = 0.0f;
    double first_O = 0.0, first_w = 0.0, last_O = 0.0, last_w = 0.0;
    double pO = raan_of(x), pw = argp_of(x);
    for (uint32_t c = 0u; c < chunks * orbits; c++) {
        bm_status st = bm_cpu_astro_propagate_f32(&d, x, NULL, y, NULL, NULL);
        CHECK(st == BM_OK, "chunk %u status %d", c, st);
        memcpy(x, y, sizeof x);
        double O = unwrap(pO, raan_of(x)), w = unwrap(pw, argp_of(x));
        pO = O;
        pw = w;
        if (c < chunks) {
            first_O += O;
            first_w += w;
        }
        if (c >= chunks * (orbits - 1u)) {
            last_O += O;
            last_w += w;
        }
    }
    double span = per * (double)(orbits - 1u);
    double rO = (last_O - first_O) / (double)chunks / span;
    double rw = (last_w - first_w) / (double)chunks / span;
    double p = a * (1.0 - e * e), q = R_EARTH / p;
    double aO = -1.5 * n * J2_EARTH * q * q * cos(inc);
    double aw = 0.75 * n * J2_EARTH * q * q * (5.0 * cos(inc) * cos(inc) - 1.0);
    CHECK_CONT(fabs(rO - aO) < 0.01 * fabs(aO),
               "RAAN rate %.6e vs analytic %.6e", rO, aO);
    CHECK_CONT(fabs(rw - aw) < 0.02 * fabs(aw),
               "perigee rate %.6e vs analytic %.6e", rw, aw);
}

// ---------------------------------------------------------------------------
// Lambert
// ---------------------------------------------------------------------------

typedef struct lam_case {
    float r1[3], r2[3], tof;
} lam_case;

static void make_lambert_set(uint64_t seed, uint32_t n, uint32_t revs,
                             float *r1, float *r2, float *tof)
{
    uint64_t rng = seed;
    for (uint32_t i = 0u; i < n; i++) {
        double a = R_EARTH + rng_range(&rng, 500.0, 30000.0);
        double e = rng_range(&rng, 0.0, 0.6);
        if (a * (1.0 - e) < R_EARTH + 200.0) e = 1.0 - (R_EARTH + 200.0) / a;
        double s[6], s1[6];
        elements_to_rv(MU_EARTH, a, e, rng_range(&rng, 0.0, M_PI),
                       rng_range(&rng, 0.0, 2.0 * M_PI),
                       rng_range(&rng, 0.0, 2.0 * M_PI),
                       rng_range(&rng, 0.0, 2.0 * M_PI), s);
        double per = 2.0 * M_PI * sqrt(a * a * a / MU_EARTH);
        double frac = rng_range(&rng, 0.05, 0.95);
        if (fabs(frac - 0.5) < 0.03) frac += 0.06;
        double t = ((double)revs + frac) * per;
        ref_kepler(s, t, MU_EARTH, s1);
        for (int k = 0; k < 3; k++) {
            r1[i * 3u + k] = (float)s[k];
            r2[i * 3u + k] = (float)s1[k];
        }
        tof[i] = (float)t;
    }
}

static double lambert_roundtrip(uint32_t n, const float *r1, const float *r2,
                                const float *tof, const float *v1,
                                const float *v2, double *vel_err)
{
    double worst = 0.0, wv = 0.0;
    for (uint32_t i = 0u; i < n; i++) {
        double s[6], o[6];
        for (int k = 0; k < 3; k++) {
            s[k] = (double)r1[i * 3u + k];
            s[k + 3] = (double)v1[i * 3u + k];
        }
        ref_kepler(s, (double)tof[i], MU_EARTH, o);
        double dr = 0.0, dv = 0.0, rr = 0.0, vv = 0.0;
        for (int k = 0; k < 3; k++) {
            double a = o[k] - (double)r2[i * 3u + k];
            double b = o[k + 3] - (double)v2[i * 3u + k];
            dr += a * a;
            dv += b * b;
            rr += (double)r2[i * 3u + k] * r2[i * 3u + k];
            vv += (double)v2[i * 3u + k] * v2[i * 3u + k];
        }
        worst = fmax(worst, sqrt(dr / rr));
        wv = fmax(wv, sqrt(dv / vv));
    }
    *vel_err = wv;
    return worst;
}

static void test_cpu_lambert(void)
{
    const uint32_t n = 2048u;
    float *r1 = malloc(n * 12u), *r2 = malloc(n * 12u), *tof = malloc(n * 4u);
    float *v1 = malloc(n * 12u), *v2 = malloc(n * 12u);
    CHECK(r1 && r2 && tof && v1 && v2, "alloc");
    for (uint32_t revs = 0u; revs <= 2u; revs++) {
        make_lambert_set(0x1A3u + revs, n, revs, r1, r2, tof);
        for (int branch = 0; branch < (revs > 0u ? 2 : 1); branch++) {
            bm_astro_lambert_desc ld = {
                n, revs, branch ? BM_ASTRO_LAMBERT_RIGHT_BRANCH : 0u,
                (float)MU_EARTH};
            bm_astro_lambert_info info;
            bm_status st =
                bm_cpu_astro_lambert_f32(&ld, r1, r2, tof, v1, v2, NULL, &info);
            CHECK_CONT(st == BM_OK || (revs > 0u && st == BM_ERR_RANGE),
                       "lambert revs %u status %d", revs, st);
            if (revs == 0u) {
                double ve = 0.0;
                double re = lambert_roundtrip(n, r1, r2, tof, v1, v2, &ve);
                CHECK_CONT(re < 2e-5 && ve < 2e-5,
                           "lambert check by propagation %.3e / %.3e", re, ve);
                CHECK_CONT(info.failed == 0u && info.max_iterations <= 12u,
                           "failed %u iters %u", info.failed,
                           info.max_iterations);
            } else {
                // Each multi-revolution solution lands on r2 at tof.
                uint32_t good = 0u;
                for (uint32_t i = 0u; i < n; i++) {
                    if (v1[i * 3u] == 0.0f && v1[i * 3u + 1u] == 0.0f) continue;
                    double ve = 0.0;
                    double re = lambert_roundtrip(1u, r1 + i * 3u, r2 + i * 3u,
                                                  tof + i, v1 + i * 3u,
                                                  v2 + i * 3u, &ve);
                    if (re < 2e-4 && ve < 2e-4) good++;
                }
                CHECK_CONT(good + info.failed == n && good > n / 2u,
                           "revs %u branch %d good %u failed %u", revs, branch,
                           good, info.failed);
            }
        }
    }

    // Retrograde: transfers clockwise about +z.
    float a1[3] = {7000.0f, 0.0f, 0.0f}, a2[3] = {0.0f, 9000.0f, 300.0f};
    float t1 = 3000.0f, w1[3], w2[3];
    bm_astro_lambert_desc ld = {1u, 0u, BM_ASTRO_LAMBERT_RETROGRADE,
                                (float)MU_EARTH};
    bm_status st = bm_cpu_astro_lambert_f32(&ld, a1, a2, &t1, w1, w2, NULL, NULL);
    double ve = 0.0, re = lambert_roundtrip(1u, a1, a2, &t1, w1, w2, &ve);
    double hz = (double)a1[0] * w1[1] - (double)a1[1] * w1[0];
    CHECK_CONT(st == BM_OK && re < 1e-5 && hz < 0.0,
               "retrograde st %d err %.3e hz %.3e", st, re, hz);

    // Hohmann: the transfer that ends at true anomaly 179 deg of the
    // Hohmann ellipse reproduces the first burn exactly.
    const double R1 = 7000.0, R2 = 42164.0, at = 0.5 * (R1 + R2);
    const double et = (R2 - R1) / (R2 + R1), nu = 179.0 * M_PI / 180.0;
    double E = 2.0 * atan(sqrt((1.0 - et) / (1.0 + et)) * tan(0.5 * nu));
    double tt = (E - et * sin(E)) / sqrt(MU_EARTH / (at * at * at));
    double pt = at * (1.0 - et * et), rr = pt / (1.0 + et * cos(nu));
    float h1[3] = {(float)R1, 0.0f, 0.0f};
    float h2[3] = {(float)(rr * cos(nu)), (float)(rr * sin(nu)), 0.0f};
    float ht = (float)tt, hv1[3], hv2[3];
    ld.flags = 0u;
    st = bm_cpu_astro_lambert_f32(&ld, h1, h2, &ht, hv1, hv2, NULL, NULL);
    double dv_h = sqrt(MU_EARTH / R1) * (sqrt(2.0 * R2 / (R1 + R2)) - 1.0);
    double dv_l = hypot(hv1[0], hv1[1]) - sqrt(MU_EARTH / R1);
    CHECK_CONT(st == BM_OK && fabs(dv_l - dv_h) < 2e-5 * dv_h,
               "hohmann dv %.9f vs %.9f", dv_l, dv_h);
    CHECK_CONT(fabs(hv1[0]) < 1e-4f * fabsf(hv1[1]), "hohmann burn tangential");

    // Infeasible multi-revolution time of flight.
    float short_t = 600.0f;
    ld.revs = 3u;
    bm_astro_lambert_info info;
    st = bm_cpu_astro_lambert_f32(&ld, a1, a2, &short_t, w1, w2, NULL, &info);
    CHECK_CONT(st == BM_ERR_RANGE && info.failed == 1u && w1[0] == 0.0f,
               "infeasible st %d failed %u", st, info.failed);
    free(r1);
    free(r2);
    free(tof);
    free(v1);
    free(v2);
}

// ---------------------------------------------------------------------------
// Conjunction screening
// ---------------------------------------------------------------------------

typedef struct conj_set {
    uint32_t np, nc;
    float *prim, *cat;
} conj_set;

// Catalog objects are built to pass near a primary at a chosen time, plus
// unrelated background traffic.
static conj_set make_conj_set(uint64_t seed, uint32_t np, uint32_t nc,
                              double window, double thr, double emax)
{
    conj_set cs = {np, nc, malloc(np * 24u), malloc(nc * 24u)};
    uint64_t rng = seed;
    double (*ps)[6] = malloc(sizeof(double[6]) * np);
    for (uint32_t p = 0u; p < np; p++) {
        random_leo_e(&rng, emax, ps[p]);
        for (int k = 0; k < 6; k++) cs.prim[p * 6u + k] = (float)ps[p][k];
    }
    for (uint32_t c = 0u; c < nc; c++) {
        double s[6];
        if ((c % 3u) != 2u) {
            uint32_t p = (uint32_t)(sm64(&rng) % np);
            double tstar = rng_range(&rng, 0.05, 0.95) * window;
            double at[6];
            ref_kepler(ps[p], tstar, MU_EARTH, at);
            double rn = norm3(at);
            double ur[3] = {at[0] / rn, at[1] / rn, at[2] / rn};
            double ang = rng_range(&rng, 0.2, 2.5);
            double ca = cos(ang), sa = sin(ang), v[3], uxv[3];
            cross3(ur, at + 3, uxv);
            double ud = dot3(ur, at + 3);
            for (int k = 0; k < 3; k++) {
                v[k] = at[k + 3] * ca + uxv[k] * sa + ur[k] * ud * (1.0 - ca);
            }
            double off = rng_range(&rng, 0.0, 2.0 * thr);
            double dir[3] = {rng_range(&rng, -1, 1), rng_range(&rng, -1, 1),
                             rng_range(&rng, -1, 1)};
            double dn = norm3(dir);
            double at2[6];
            for (int k = 0; k < 3; k++) {
                at2[k] = at[k] + off * dir[k] / dn;
                at2[k + 3] = v[k];
            }
            ref_kepler(at2, -tstar, MU_EARTH, s);
        } else {
            random_leo(&rng, s);
        }
        for (int k = 0; k < 6; k++) cs.cat[c * 6u + k] = (float)s[k];
    }
    free(ps);
    return cs;
}

static void free_conj_set(conj_set *cs)
{
    free(cs->prim);
    free(cs->cat);
}

// Brute force: every pair, every interval, no filters.
static uint32_t conj_bruteforce(const conj_set *cs,
                                const bm_astro_conjunction_desc *d,
                                double *miss, double *tca)
{
    const uint32_t K = d->n_intervals, no = cs->np + cs->nc;
    const double dtk = (double)d->t_window / K;
    double *eph = malloc(sizeof(double) * no * (K + 1u) * 6u);
    for (uint32_t o = 0u; o < no; o++) {
        const float *s = o < cs->np ? cs->prim + o * 6u
                                    : cs->cat + (o - cs->np) * 6u;
        double x0[6];
        for (int k = 0; k < 6; k++) x0[k] = s[k];
        for (uint32_t k = 0u; k <= K; k++) {
            ref_kepler(x0, dtk * k, MU_EARTH, eph + ((size_t)o * (K + 1u) + k) * 6u);
        }
    }
    uint32_t events = 0u;
    for (uint32_t p = 0u; p < cs->np; p++) {
        for (uint32_t c = 0u; c < cs->nc; c++) {
            double best = INFINITY, bt = 0.0;
            for (uint32_t k = 0u; k < K; k++) {
                const double *a0 = eph + ((size_t)p * (K + 1u) + k) * 6u;
                const double *b0 =
                    eph + ((size_t)(cs->np + c) * (K + 1u) + k) * 6u;
                double p0[3], v0[3], p1[3], v1[3];
                for (int q = 0; q < 3; q++) {
                    p0[q] = a0[q] - b0[q];
                    v0[q] = a0[q + 3] - b0[q + 3];
                    p1[q] = a0[q + 6] - b0[q + 6];
                    v1[q] = a0[q + 9] - b0[q + 9];
                }
                double dm, s;
                ref_hermite_min(p0, v0, p1, v1, dtk, &dm, &s);
                if (dm < best) {
                    best = dm;
                    bt = (k + s) * dtk;
                }
            }
            miss[(size_t)p * cs->nc + c] = best;
            tca[(size_t)p * cs->nc + c] = bt;
            if (best < (double)d->threshold) events++;
        }
    }
    free(eph);
    return events;
}

static void test_cpu_conjunction(void)
{
    const uint32_t np = 24u, nc = 400u, cap = 64u;
    bm_astro_conjunction_desc d = {np,   nc,   48u,  cap,   0u, (float)MU_EARTH,
                                   3000.0f, 10.0f, 0.02f, 0.2f};
    conj_set cs = make_conj_set(0xC137u, np, nc, d.t_window, d.threshold,
                                 0.02);
    uint32_t *cnt = malloc(np * 4u), *idx = malloc(np * cap * 4u);
    float *data = malloc(np * cap * 16u);
    double *miss = malloc(sizeof(double) * np * nc);
    double *tca = malloc(sizeof(double) * np * nc);
    CHECK(cnt && idx && data && miss && tca, "alloc");
    uint32_t ref_events = conj_bruteforce(&cs, &d, miss, tca);
    bm_astro_conjunction_info info;
    bm_status st = bm_cpu_astro_conjunction_f32(&d, cs.prim, cs.cat, NULL, NULL,
                                                cnt, idx, data, NULL, &info);
    CHECK_CONT(st == BM_OK, "conj status %d", st);
    CHECK_CONT(info.events == ref_events && ref_events > 50u,
               "events %llu vs brute force %u", (unsigned long long)info.events,
               ref_events);
    uint32_t matched = 0u;
    double worst_d = 0.0, worst_t = 0.0;
    for (uint32_t p = 0u; p < np; p++) {
        uint32_t k = 0u;
        for (uint32_t c = 0u; c < nc; c++) {
            if (!(miss[(size_t)p * nc + c] < (double)d.threshold)) continue;
            if (k < cnt[p] && idx[p * cap + k] == c) {
                const float *e = data + (size_t)(p * cap + k) * 4u;
                worst_d = fmax(worst_d, fabs(e[1] - miss[(size_t)p * nc + c]));
                worst_t = fmax(worst_t, fabs(e[0] - tca[(size_t)p * nc + c]));
                double pc = ref_pc_chan(miss[(size_t)p * nc + c],
                                        d.hard_body_radius,
                                        sqrt(2.0) * d.sigma);
                if (pc > 1e-30 &&
                    fabs((double)e[2] - pc) > 1e-5 * pc + 1e-37) {
                    CHECK_CONT(0, "pc %.9e vs chan %.9e", e[2], pc);
                }
                matched++;
            }
            k++;
        }
        CHECK_CONT(k == cnt[p], "primary %u count %u vs %u", p, cnt[p], k);
        for (uint32_t s = cnt[p]; s < cap; s++) {
            if (idx[p * cap + s] != 0xFFFFFFFFu ||
                data[(size_t)(p * cap + s) * 4u + 1u] != 0.0f) {
                CHECK_CONT(0, "unused slot not cleared");
                break;
            }
        }
    }
    CHECK_CONT(matched == ref_events, "matched %u of %u (recall, ordering)",
               matched, ref_events);
    CHECK_CONT(worst_d < 1e-5, "miss distance error %.3e km", worst_d);
    CHECK_CONT(worst_t < 1e-2, "tca error %.3e s", worst_t);

    // Overflow keeps the counts and reports BM_ERR_RANGE.
    bm_astro_conjunction_desc d2 = d;
    d2.max_events = 1u;
    st = bm_cpu_astro_conjunction_f32(&d2, cs.prim, cs.cat, NULL, NULL, cnt,
                                      idx, data, NULL, &info);
    CHECK_CONT(st == BM_ERR_RANGE && info.overflow > 0u &&
                   info.events == ref_events,
               "overflow st %d overflow %u", st, info.overflow);

    // Invalid sigma and non-finite catalog states.
    float *sig = malloc(nc * 4u);
    for (uint32_t c = 0u; c < nc; c++) sig[c] = 0.2f;
    sig[7] = -1.0f;
    st = bm_cpu_astro_conjunction_f32(&d, cs.prim, cs.cat, NULL, sig, cnt, idx,
                                      data, NULL, NULL);
    CHECK_CONT(st == BM_ERR_RANGE, "negative sigma st %d", st);
    sig[7] = 0.2f;
    cs.cat[5] = NAN;
    st = bm_cpu_astro_conjunction_f32(&d, cs.prim, cs.cat, NULL, sig, cnt, idx,
                                      data, NULL, NULL);
    CHECK_CONT(st == BM_ERR_NONFINITE, "nan catalog st %d", st);
    free(sig);
    free_conj_set(&cs);
    free(cnt);
    free(idx);
    free(data);
    free(miss);
    free(tca);
}

// Collision probability against Chan's series, and the closest approach of
// two circular orbits that cross at a node.
static void test_cpu_conjunction_geometry(void)
{
    const double R = R_EARTH + 700.0, vc = sqrt(MU_EARTH / R);
    const double tstar = 1234.5, n = vc / R, delta = 0.35;
    double a[6], b[6], at[6], bt[6];
    // Both reach the +x axis at t*: a in the equator, b inclined 60 deg and
    // 0.35 km higher at the crossing.
    double xa[6] = {R, 0.0, 0.0, 0.0, vc, 0.0};
    double rb = R + delta, vb = sqrt(MU_EARTH / rb);
    double xb[6] = {rb, 0.0, 0.0, 0.0, vb * 0.5, vb * sqrt(3.0) * 0.5};
    ref_kepler(xa, -tstar, MU_EARTH, a);
    ref_kepler(xb, -tstar, MU_EARTH, b);
    (void)at;
    (void)bt;
    (void)n;
    float p[6], c[6];
    for (int k = 0; k < 6; k++) {
        p[k] = (float)a[k];
        c[k] = (float)b[k];
    }
    bm_astro_conjunction_desc d = {1u,    1u,    60u,  4u,   0u, (float)MU_EARTH,
                                   3000.0f, 5.0f, 0.01f, 0.05f};
    uint32_t cnt = 0u, idx[4];
    float data[16];
    bm_status st = bm_cpu_astro_conjunction_f32(&d, p, c, NULL, NULL, &cnt, idx,
                                                data, NULL, NULL);
    CHECK_CONT(st == BM_OK && cnt == 1u && idx[0] == 0u, "crossing event st %d",
               st);
    CHECK_CONT(fabs(data[0] - tstar) < 0.05, "tca %.4f vs %.4f", data[0], tstar);
    CHECK_CONT(fabs(data[1] - delta) < 2e-3, "miss %.6f vs %.6f", data[1],
               delta);
    double rel = sqrt((vc - 0.5 * vb) * (vc - 0.5 * vb) + 0.75 * vb * vb);
    CHECK_CONT(fabs(data[3] - rel) < 1e-3 * rel, "relative speed %.6f vs %.6f",
               data[3], rel);

    const double cases[][3] = {{0.0, 0.01, 0.05},  {0.02, 0.01, 0.05},
                               {0.3, 0.02, 0.1},   {0.05, 0.5, 0.2},
                               {1.0, 0.01, 0.2},   {2.0, 0.2, 0.3}};
    for (size_t i = 0u; i < sizeof cases / sizeof cases[0]; i++) {
        bm_astro_conjunction_desc dd = d;
        dd.hard_body_radius = (float)cases[i][1];
        dd.sigma = (float)(cases[i][2] / sqrt(2.0));
        dd.threshold = 50.0f;
        double xb2[6] = {R + cases[i][0], 0.0, 0.0, 0.0, 0.0, 0.0};
        double vb2 = sqrt(MU_EARTH / xb2[0]);
        xb2[4] = 0.5 * vb2;
        xb2[5] = vb2 * sqrt(3.0) * 0.5;
        ref_kepler(xb2, -tstar, MU_EARTH, b);
        for (int k = 0; k < 6; k++) c[k] = (float)b[k];
        st = bm_cpu_astro_conjunction_f32(&dd, p, c, NULL, NULL, &cnt, idx,
                                          data, NULL, NULL);
        double ref = ref_pc_chan((double)data[1], cases[i][1], cases[i][2]);
        CHECK_CONT(st == BM_OK && cnt == 1u &&
                       fabs((double)data[2] - ref) <= 2e-5 * ref + 1e-30,
                   "pc case %zu %.9e vs chan %.9e", i, data[2], ref);
    }
}

// ---------------------------------------------------------------------------
// Batch orbit determination
// ---------------------------------------------------------------------------

typedef struct od_set {
    uint32_t nb, n_obs, n_st;
    float *truth, *guess, *obs, *st;
} od_set;

static od_set make_od_set(uint64_t seed, uint32_t nb, uint32_t n_obs,
                          double arc, double pos_err, double vel_err)
{
    od_set s = {nb, n_obs, 6u, malloc(nb * 24u), malloc(nb * 24u),
                malloc((size_t)nb * n_obs * 24u), malloc(6u * 12u)};
    const double lat[6] = {0.6, -0.4, 0.1, 0.9, -0.8, 0.3};
    const double lon[6] = {0.0, 1.1, 2.3, 3.4, 4.6, 5.5};
    for (uint32_t i = 0u; i < s.n_st; i++) {
        s.st[i * 3u] = (float)(R_EARTH * cos(lat[i]) * cos(lon[i]));
        s.st[i * 3u + 1u] = (float)(R_EARTH * cos(lat[i]) * sin(lon[i]));
        s.st[i * 3u + 2u] = (float)(R_EARTH * sin(lat[i]));
    }
    uint64_t rng = seed;
    for (uint32_t b = 0u; b < nb; b++) {
        double x[6];
        random_leo(&rng, x);
        for (int k = 0; k < 6; k++) {
            s.truth[b * 6u + k] = (float)x[k];
            x[k] = (double)s.truth[b * 6u + k];
            double e = k < 3 ? pos_err : vel_err;
            s.guess[b * 6u + k] = (float)(x[k] + rng_range(&rng, -e, e));
        }
        for (uint32_t k = 0u; k < n_obs; k++) {
            float *ob = s.obs + ((size_t)b * n_obs + k) * 6u;
            double t = arc * (double)k / (double)(n_obs - 1u);
            uint32_t si = (b + k) % s.n_st;
            double xt[6], m[4];
            ref_kepler(x, (double)(float)t, MU_EARTH, xt);
            ref_measure(xt, s.st + si * 3u, (double)(float)t, OMEGA_EARTH, OD_THETA0,
                        m);
            ob[0] = (float)t;
            ob[1] = (float)si;
            ob[2] = (float)m[0];
            ob[3] = (float)m[1];
            ob[4] = (float)m[2];
            ob[5] = (float)m[3];
        }
    }
    return s;
}

static void free_od_set(od_set *s)
{
    free(s->truth);
    free(s->guess);
    free(s->obs);
    free(s->st);
}

static bm_astro_od_desc od_desc_of(const od_set *s)
{
    bm_astro_od_desc d;
    memset(&d, 0, sizeof d);
    d.n_batch = s->nb;
    d.n_obs = s->n_obs;
    d.n_stations = s->n_st;
    d.max_iter = 30u;
    d.mu = (float)MU_EARTH;
    d.omega = (float)OMEGA_EARTH;
    d.theta0 = 0.2f;
    d.sigma_range = 0.01f;
    d.sigma_range_rate = 1e-5f;
    d.sigma_angle = 1e-4f;
    d.tol = 1e-10f;
    return d;
}

// Covariance (J^T W J)^-1 at the truth from central-difference Jacobians.
static void od_reference_cov(const od_set *s, const bm_astro_od_desc *d,
                             uint32_t b, double *P)
{
    double N[36] = {0};
    double x[6];
    for (int k = 0; k < 6; k++) x[k] = (double)s->truth[b * 6u + k];
    const double sg[4] = {d->sigma_range, d->sigma_range_rate, d->sigma_angle,
                          d->sigma_angle};
    for (uint32_t k = 0u; k < s->n_obs; k++) {
        const float *ob = s->obs + ((size_t)b * s->n_obs + k) * 6u;
        double J[4][6];
        for (int j = 0; j < 6; j++) {
            double h = j < 3 ? 1e-3 : 1e-6, xp[6], xm[6], yp[6], ym[6], mp[4],
                   mm[4];
            memcpy(xp, x, sizeof xp);
            memcpy(xm, x, sizeof xm);
            xp[j] += h;
            xm[j] -= h;
            ref_kepler(xp, ob[0], MU_EARTH, yp);
            ref_kepler(xm, ob[0], MU_EARTH, ym);
            ref_measure(yp, s->st + (uint32_t)ob[1] * 3u, ob[0], OMEGA_EARTH,
                        OD_THETA0, mp);
            ref_measure(ym, s->st + (uint32_t)ob[1] * 3u, ob[0], OMEGA_EARTH,
                        OD_THETA0, mm);
            for (int m = 0; m < 4; m++) {
                double dm = mp[m] - mm[m];
                if (m == 2) dm -= 2.0 * M_PI * nearbyint(dm / (2.0 * M_PI));
                J[m][j] = dm / (2.0 * h) / sg[m];
            }
        }
        for (int m = 0; m < 4; m++) {
            for (int p = 0; p < 6; p++) {
                for (int q = 0; q < 6; q++) N[p * 6 + q] += J[m][p] * J[m][q];
            }
        }
    }
    // Invert by Gauss-Jordan.
    double A[72];
    for (int r = 0; r < 6; r++) {
        for (int c = 0; c < 6; c++) {
            A[r * 12 + c] = N[r * 6 + c];
            A[r * 12 + 6 + c] = r == c ? 1.0 : 0.0;
        }
    }
    for (int c = 0; c < 6; c++) {
        int piv = c;
        for (int r = c + 1; r < 6; r++) {
            if (fabs(A[r * 12 + c]) > fabs(A[piv * 12 + c])) piv = r;
        }
        for (int k = 0; k < 12; k++) {
            double t = A[c * 12 + k];
            A[c * 12 + k] = A[piv * 12 + k];
            A[piv * 12 + k] = t;
        }
        double inv = 1.0 / A[c * 12 + c];
        for (int k = 0; k < 12; k++) A[c * 12 + k] *= inv;
        for (int r = 0; r < 6; r++) {
            if (r == c) continue;
            double f = A[r * 12 + c];
            for (int k = 0; k < 12; k++) A[r * 12 + k] -= f * A[c * 12 + k];
        }
    }
    for (int r = 0; r < 6; r++) {
        for (int c = 0; c < 6; c++) P[r * 6 + c] = A[r * 12 + 6 + c];
    }
}

static int chol6_ok(const float *M)
{
    double L[36] = {0};
    for (int i = 0; i < 6; i++) {
        for (int j = 0; j <= i; j++) {
            double s = (double)M[i * 6 + j];
            double scale = sqrt(fabs((double)M[i * 7] * (double)M[j * 7]));
            if (fabs((double)M[i * 6 + j] - (double)M[j * 6 + i]) >
                1e-4 * scale) {
                return 0;
            }
            for (int k = 0; k < j; k++) s -= L[i * 6 + k] * L[j * 6 + k];
            if (i == j) {
                if (!(s > 0.0)) return 0;
                L[i * 6 + i] = sqrt(s);
            } else {
                L[i * 6 + j] = s / L[j * 6 + j];
            }
        }
    }
    return 1;
}

static void test_cpu_od(void)
{
    od_set s = make_od_set(0x0D137u, 24u, 64u, 5400.0, 5.0, 5e-3);
    bm_astro_od_desc d = od_desc_of(&s);
    float *x = malloc(s.nb * 24u), *cov = malloc(s.nb * 144u),
          *stats = malloc(s.nb * 16u);
    CHECK(x && cov && stats, "alloc");
    bm_astro_od_info info;
    bm_status st = bm_cpu_astro_batch_od_f32(&d, s.guess, s.obs, s.st, x, cov,
                                             stats, NULL, &info);
    CHECK_CONT(st == BM_OK, "od status %d", st);
    double e = rel_l2_f32_f32(x, s.truth, s.nb * 6u);
    CHECK_CONT(e < 1e-6, "noiseless recovery rel_l2 %.3e", e);
    CHECK_CONT(info.not_converged == 0u, "not converged %u", info.not_converged);
    double worst_cov = 0.0;
    for (uint32_t b = 0u; b < s.nb; b++) {
        const float *sb = stats + b * 4u;
        CHECK_CONT(sb[1] < sb[0] && sb[1] < 1.0f && sb[3] == 1.0f,
                   "sat %u cost %.3e -> %.3e conv %.0f", b, sb[0], sb[1], sb[3]);
        CHECK_CONT(chol6_ok(cov + b * 36u), "sat %u covariance not SPD", b);
        double P[36], num = 0.0, den = 0.0;
        od_reference_cov(&s, &d, b, P);
        for (int k = 0; k < 36; k++) {
            double dd = (double)cov[b * 36u + k] - P[k];
            num += dd * dd;
            den += P[k] * P[k];
        }
        worst_cov = fmax(worst_cov, sqrt(num / den));
    }
    CHECK_CONT(worst_cov < 1e-3, "covariance vs finite-difference %.3e",
               worst_cov);

    // The cost never rises from one iteration count to the next.
    {
        float prev[8], sx[8 * 6], sst[8 * 4];
        bm_astro_od_desc dm = d;
        dm.n_batch = 8u;
        dm.tol = 0.0f;
        int mono = 1;
        for (uint32_t it = 1u; it <= 10u; it++) {
            dm.max_iter = it;
            st = bm_cpu_astro_batch_od_f32(&dm, s.guess, s.obs, s.st, sx, NULL,
                                           sst, NULL, NULL);
            for (uint32_t b = 0u; b < 8u; b++) {
                if (st != BM_OK || (it > 1u && sst[b * 4u + 1u] > prev[b])) {
                    mono = 0;
                }
                prev[b] = sst[b * 4u + 1u];
            }
        }
        CHECK_CONT(mono, "cost rose with more iterations");
    }

    // Angles only, and range only.
    d.flags = BM_ASTRO_OD_ANGLES;
    st = bm_cpu_astro_batch_od_f32(&d, s.guess, s.obs, s.st, x, NULL, NULL,
                                   NULL, NULL);
    e = rel_l2_f32_f32(x, s.truth, s.nb * 6u);
    CHECK_CONT(st == BM_OK && e < 1e-5, "angles-only rel_l2 %.3e st %d", e, st);
    d.flags = BM_ASTRO_OD_RANGE;
    st = bm_cpu_astro_batch_od_f32(&d, s.guess, s.obs, s.st, x, NULL, NULL,
                                   NULL, NULL);
    e = rel_l2_f32_f32(x, s.truth, s.nb * 6u);
    CHECK_CONT(st == BM_OK && e < 1e-5, "range-only rel_l2 %.3e st %d", e, st);
    d.flags = 0u;

    s.obs[1] = 6.0f;
    st = bm_cpu_astro_batch_od_f32(&d, s.guess, s.obs, s.st, x, NULL, NULL,
                                   NULL, NULL);
    CHECK_CONT(st == BM_ERR_RANGE, "bad station st %d", st);
    s.obs[1] = -1.0f;
    st = bm_cpu_astro_batch_od_f32(&d, s.guess, s.obs, s.st, x, NULL, NULL,
                                   NULL, NULL);
    CHECK_CONT(st == BM_ERR_RANGE, "negative station st %d", st);
    s.obs[1] = 0.5f;
    st = bm_cpu_astro_batch_od_f32(&d, s.guess, s.obs, s.st, x, NULL, NULL,
                                   NULL, NULL);
    CHECK_CONT(st == BM_ERR_RANGE, "fractional station st %d", st);
    s.obs[1] = NAN;
    st = bm_cpu_astro_batch_od_f32(&d, s.guess, s.obs, s.st, x, NULL, NULL,
                                   NULL, NULL);
    CHECK_CONT(st == BM_ERR_NONFINITE, "nan observation st %d", st);
    // Non-finite station coordinates return BM_ERR_NONFINITE and outrank a
    // range error on an earlier observation of the same satellite.
    s.obs[1] = 6.0f;
    float saved_st = s.st[3];
    s.st[3] = NAN;
    st = bm_cpu_astro_batch_od_f32(&d, s.guess, s.obs, s.st, x, NULL, NULL,
                                   NULL, NULL);
    CHECK_CONT(st == BM_ERR_NONFINITE, "bad station idx + nan station st %d",
               st);
    s.st[3] = saved_st;
    free(x);
    free(cov);
    free(stats);
    free_od_set(&s);
}

// ---------------------------------------------------------------------------
// Four CPU callers at once
// ---------------------------------------------------------------------------

typedef struct cpu_stress_arg {
    int id;
    int ok;
} cpu_stress_arg;

static void *cpu_stress_main(void *p)
{
    cpu_stress_arg *a = (cpu_stress_arg *)p;
    const uint32_t n = 512u;
    float *x = malloc(n * 24u), *dt = malloc(n * 4u), *o1 = malloc(n * 24u),
          *o2 = malloc(n * 24u);
    make_kepler_set(0x77u + (uint64_t)a->id, n, x, dt);
    bm_astro_kepler_desc kd = {n, 0u, (float)MU_EARTH};
    bm_astro_params pr = {4u, 0u};
    a->ok = 1;
    for (int it = 0; it < 6; it++) {
        if (bm_cpu_astro_kepler_f32(&kd, x, dt, o1, NULL, &pr, NULL) != BM_OK) {
            a->ok = 0;
        }
        if (bm_cpu_astro_kepler_f32(&kd, x, dt, o2, NULL, NULL, NULL) != BM_OK ||
            memcmp(o1, o2, n * 24u) != 0) {
            a->ok = 0;
        }
    }
    uint64_t rng = 0x99u + (uint64_t)a->id;
    for (uint32_t i = 0u; i < n; i++) {
        double s[6];
        random_leo(&rng, s);
        for (int k = 0; k < 6; k++) x[i * 6u + k] = (float)s[k];
    }
    bm_astro_propagate_desc pd = earth_prop_desc(n, 40u, 20.0f, 1, 0);
    for (int it = 0; it < 3; it++) {
        if (bm_cpu_astro_propagate_f32(&pd, x, NULL, o1, &pr, NULL) != BM_OK ||
            bm_cpu_astro_propagate_f32(&pd, x, NULL, o2, NULL, NULL) != BM_OK ||
            memcmp(o1, o2, n * 24u) != 0) {
            a->ok = 0;
        }
    }
    free(x);
    free(dt);
    free(o1);
    free(o2);
    return NULL;
}

static void test_cpu_tsan_stress(void)
{
    pthread_t th[4];
    cpu_stress_arg args[4];
    for (int i = 0; i < 4; i++) {
        args[i].id = i;
        args[i].ok = 0;
        pthread_create(&th[i], NULL, cpu_stress_main, &args[i]);
    }
    for (int i = 0; i < 4; i++) {
        pthread_join(th[i], NULL);
        CHECK_CONT(args[i].ok, "cpu caller %d", i);
    }
}

// ---------------------------------------------------------------------------
// Metal GPU and unified-memory split (hw)
// ---------------------------------------------------------------------------

static id<MTLBuffer> shared_copy(id<MTLDevice> dev, const void *src,
                                 size_t bytes)
{
    id<MTLBuffer> b = [dev newBufferWithLength:bytes > 0u ? bytes : 4u
                                       options:MTLResourceStorageModeShared];
    if (b != nil && src != NULL) memcpy(b.contents, src, bytes);
    return b;
}

static id<MTLBuffer> private_copy(id<MTLDevice> dev, id<MTLCommandQueue> q,
                                  id<MTLBuffer> src)
{
    id<MTLBuffer> b = [dev newBufferWithLength:src.length
                                       options:MTLResourceStorageModePrivate];
    id<MTLCommandBuffer> cb = [q commandBuffer];
    id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
    [bl copyFromBuffer:src sourceOffset:0 toBuffer:b destinationOffset:0
                  size:src.length];
    [bl endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    return b;
}

static void read_private(id<MTLDevice> dev, id<MTLCommandQueue> q,
                         id<MTLBuffer> src, void *dst, size_t bytes)
{
    id<MTLBuffer> b = [dev newBufferWithLength:src.length
                                       options:MTLResourceStorageModeShared];
    id<MTLCommandBuffer> cb = [q commandBuffer];
    id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
    [bl copyFromBuffer:src sourceOffset:0 toBuffer:b destinationOffset:0
                  size:src.length];
    [bl endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    memcpy(dst, b.contents, bytes);
}

static bm_gpu_astro *make_ctx(id<MTLDevice> dev, id<MTLCommandQueue> q,
                              bm_astro_mode mode)
{
    bm_gpu_astro *ctx = NULL;
    char msg[256] = {0};
    bm_status st = bm_gpu_astro_create((__bridge void *)dev, (__bridge void *)q,
                                       mode, &ctx, msg, sizeof msg);
    if (st != BM_OK) fprintf(stderr, "create failed: %d %s\n", st, msg);
    return ctx;
}

#define B(x) ((__bridge void *)(x))

static void test_hw_gpu_parity(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    bm_gpu_astro *g = make_ctx(dev, q, BM_ASTRO_GPU);
    CHECK(g != NULL, "gpu ctx");

    // Kepler with and without the state transition matrix.
    {
        const uint32_t n = 20000u;
        float *x = malloc(n * 24u), *dt = malloc(n * 4u);
        double *ref = malloc(n * 48u);
        make_kepler_set(0x6137u, n, x, dt);
        kepler_reference(n, x, dt, ref);
        id<MTLBuffer> bx = shared_copy(dev, x, n * 24u);
        id<MTLBuffer> bd = shared_copy(dev, dt, n * 4u);
        id<MTLBuffer> bo = shared_copy(dev, NULL, n * 24u);
        id<MTLBuffer> bs = shared_copy(dev, NULL, n * 144u);
        bm_astro_kepler_desc kd = {n, 0u, (float)MU_EARTH};
        bm_astro_kepler_info info;
        bm_status st = bm_gpu_astro_kepler_f32(g, &kd, B(bx), B(bd), B(bo),
                                               B(bs), NULL, &info);
        CHECK_CONT(st == BM_OK, "gpu kepler st %d", st);
        double e = rel_l2_f32_f64((float *)bo.contents, ref, n * 6u);
        CHECK_CONT(e < 1e-5, "gpu kepler vs double reference rel_l2 %.3e", e);
        CHECK_CONT(info.max_lagrange_residual < 1e-4 && info.gpu_ns > 0.0,
                   "gpu lagrange %.3e", info.max_lagrange_residual);
        float *cpu_out = malloc(n * 24u);
        float *stm = malloc(n * 144u);
        CHECK(cpu_out && stm, "alloc");
        bm_cpu_astro_kepler_f32(&kd, x, dt, cpu_out, stm, NULL, NULL);
        free(cpu_out);
        double worst = 0.0;
        for (uint32_t i = 0u; i < n; i++) {
            worst = fmax(worst, rel_l2_f32_f32((float *)bs.contents + i * 36u,
                                               stm + i * 36u, 36u));
        }
        CHECK_CONT(worst < 2e-3, "gpu stm vs cpu worst item rel %.3e", worst);
        free(stm);
        free(x);
        free(dt);
        free(ref);
    }

    // Gravity field: zonal, tesseral, drag.
    for (int cfg = 0; cfg < 3; cfg++) {
        const uint32_t n = 1000u;
        float *x = malloc(n * 24u), *bc = malloc(n * 4u);
        double *ref = malloc(n * 48u);
        uint64_t rng = 0x9137u;
        for (uint32_t i = 0u; i < n; i++) {
            double s[6];
            random_leo(&rng, s);
            for (int k = 0; k < 6; k++) x[i * 6u + k] = (float)s[k];
            bc[i] = (float)rng_range(&rng, 0.005, 0.02);
        }
        bm_astro_propagate_desc d =
            earth_prop_desc(n, 300u, 20.0f, cfg >= 1, cfg == 2);
        prop_reference(&d, x, cfg == 2 ? bc : NULL, ref);
        id<MTLBuffer> bx = shared_copy(dev, x, n * 24u);
        id<MTLBuffer> bb = shared_copy(dev, bc, n * 4u);
        id<MTLBuffer> bo = shared_copy(dev, NULL, n * 24u);
        bm_astro_propagate_info info;
        bm_status st = bm_gpu_astro_propagate_f32(g, &d, B(bx), B(bb), B(bo),
                                                  NULL, &info);
        double e = rel_l2_f32_f64((float *)bo.contents, ref, n * 6u);
        CHECK_CONT(st == BM_OK && e < 1e-4,
                   "gpu propagate cfg %d st %d rel_l2 %.3e", cfg, st, e);
        if (cfg == 0) {
            CHECK_CONT(info.max_energy_drift < 1e-5 && info.max_hz_drift < 1e-5,
                       "gpu energy %.3e hz %.3e", info.max_energy_drift,
                       info.max_hz_drift);
        }
        free(x);
        free(bc);
        free(ref);
    }

    // Lambert, zero and one revolution.
    for (uint32_t revs = 0u; revs <= 1u; revs++) {
        const uint32_t n = 8192u;
        float *r1 = malloc(n * 12u), *r2 = malloc(n * 12u), *tof = malloc(n * 4u);
        float *c1 = malloc(n * 12u), *c2 = malloc(n * 12u);
        make_lambert_set(0x2137u + revs, n, revs, r1, r2, tof);
        bm_astro_lambert_desc ld = {n, revs, 0u, (float)MU_EARTH};
        bm_status cst =
            bm_cpu_astro_lambert_f32(&ld, r1, r2, tof, c1, c2, NULL, NULL);
        id<MTLBuffer> b1 = shared_copy(dev, r1, n * 12u);
        id<MTLBuffer> b2 = shared_copy(dev, r2, n * 12u);
        id<MTLBuffer> bt = shared_copy(dev, tof, n * 4u);
        id<MTLBuffer> o1 = shared_copy(dev, NULL, n * 12u);
        id<MTLBuffer> o2 = shared_copy(dev, NULL, n * 12u);
        bm_astro_lambert_info info;
        bm_status st = bm_gpu_astro_lambert_f32(g, &ld, B(b1), B(b2), B(bt),
                                                B(o1), B(o2), NULL, &info);
        CHECK_CONT(st == cst, "gpu lambert st %d vs cpu %d", st, cst);
        double e1 = rel_l2_f32_f32((float *)o1.contents, c1, n * 3u);
        double e2 = rel_l2_f32_f32((float *)o2.contents, c2, n * 3u);
        CHECK_CONT(e1 < 1e-4 && e2 < 1e-4, "gpu lambert revs %u %.3e %.3e",
                   revs, e1, e2);
        free(r1);
        free(r2);
        free(tof);
        free(c1);
        free(c2);
    }

    // Conjunction screening against the CPU engine, on general LEO primaries
    // and on near-circular ones, whose apsis shells are thin enough that a
    // poorly conditioned eccentricity would drop real events.
    for (int set = 0; set < 2; set++) {
        const uint32_t np = set == 0 ? 40u : 96u;
        const uint32_t nc = set == 0 ? 3000u : 6000u, cap = 64u;
        bm_astro_conjunction_desc d = {np,      nc,    64u,   cap,  0u,
                                       (float)MU_EARTH, 3000.0f, 10.0f,
                                       0.02f,   0.2f};
        conj_set cs = make_conj_set(set == 0 ? 0x3137u : 0x5137u, np, nc,
                                    d.t_window, d.threshold,
                                    set == 0 ? 0.02 : 1e-3);
        uint32_t *cc = malloc(np * 4u), *ci = malloc(np * cap * 4u);
        float *cdat = malloc(np * cap * 16u);
        bm_astro_conjunction_info cinfo, ginfo;
        bm_status cst = bm_cpu_astro_conjunction_f32(
            &d, cs.prim, cs.cat, NULL, NULL, cc, ci, cdat, NULL, &cinfo);
        id<MTLBuffer> bp = shared_copy(dev, cs.prim, np * 24u);
        id<MTLBuffer> bcat = shared_copy(dev, cs.cat, nc * 24u);
        id<MTLBuffer> gc = shared_copy(dev, NULL, np * 4u);
        id<MTLBuffer> gi = shared_copy(dev, NULL, np * cap * 4u);
        id<MTLBuffer> gd = shared_copy(dev, NULL, np * cap * 16u);
        bm_status st = bm_gpu_astro_conjunction_f32(
            g, &d, B(bp), B(bcat), NULL, NULL, B(gc), B(gi), B(gd), NULL,
            &ginfo);
        CHECK_CONT(st == BM_OK && cst == BM_OK, "gpu conj st %d cpu %d", st,
                   cst);
        const uint32_t *gcnt = (const uint32_t *)gc.contents;
        const uint32_t *gidx = (const uint32_t *)gi.contents;
        const float *gdat = (const float *)gd.contents;
        uint32_t mismatch = 0u, borderline = 0u;
        double wd = 0.0, wt = 0.0;
        for (uint32_t p = 0u; p < np; p++) {
            uint32_t a = 0u, b = 0u;
            while (a < cc[p] || b < gcnt[p]) {
                uint32_t ia = a < cc[p] ? ci[p * cap + a] : UINT32_MAX;
                uint32_t ib = b < gcnt[p] ? gidx[p * cap + b] : UINT32_MAX;
                if (ia == ib) {
                    const float *ea = cdat + (size_t)(p * cap + a) * 4u;
                    const float *eb = gdat + (size_t)(p * cap + b) * 4u;
                    wd = fmax(wd, fabs(ea[1] - eb[1]));
                    wt = fmax(wt, fabs(ea[0] - eb[0]));
                    a++;
                    b++;
                } else {
                    const float *e = ia < ib ? cdat + (size_t)(p * cap + a) * 4u
                                             : gdat + (size_t)(p * cap + b) * 4u;
                    if (fabs(e[1] - d.threshold) < 0.02f) borderline++;
                    else mismatch++;
                    if (ia < ib) a++;
                    else b++;
                }
            }
        }
        CHECK_CONT(mismatch == 0u, "gpu conj set %d mismatches %u (+%u at "
                                   "the threshold)",
                   set, mismatch, borderline);
        CHECK_CONT(wd < 0.02 && wt < 0.05,
                   "gpu conj set %d miss err %.3e tca %.3e", set, wd, wt);
        CHECK_CONT(ginfo.events + borderline >= cinfo.events &&
                       ginfo.events <= cinfo.events + borderline,
                   "events gpu %llu cpu %llu",
                   (unsigned long long)ginfo.events,
                   (unsigned long long)cinfo.events);
        free(cc);
        free(ci);
        free(cdat);
        free_conj_set(&cs);
    }

    // Batch orbit determination.
    {
        od_set s = make_od_set(0x4137u, 300u, 64u, 5400.0, 5.0, 5e-3);
        bm_astro_od_desc d = od_desc_of(&s);
        float *cx = malloc(s.nb * 24u), *ccov = malloc(s.nb * 144u);
        bm_cpu_astro_batch_od_f32(&d, s.guess, s.obs, s.st, cx, ccov, NULL,
                                  NULL, NULL);
        id<MTLBuffer> bg = shared_copy(dev, s.guess, s.nb * 24u);
        id<MTLBuffer> bob = shared_copy(dev, s.obs, (size_t)s.nb * 64u * 24u);
        id<MTLBuffer> bst = shared_copy(dev, s.st, 6u * 12u);
        id<MTLBuffer> bx = shared_copy(dev, NULL, s.nb * 24u);
        id<MTLBuffer> bcv = shared_copy(dev, NULL, s.nb * 144u);
        id<MTLBuffer> bss = shared_copy(dev, NULL, s.nb * 16u);
        bm_astro_od_info info;
        bm_status st = bm_gpu_astro_batch_od_f32(g, &d, B(bg), B(bob), B(bst),
                                                 B(bx), B(bcv), B(bss), NULL,
                                                 &info);
        double e = rel_l2_f32_f32((float *)bx.contents, s.truth, s.nb * 6u);
        CHECK_CONT(st == BM_OK && e < 1e-4, "gpu od st %d truth rel_l2 %.3e",
                   st, e);
        double worst = 0.0;
        for (uint32_t b = 0u; b < s.nb; b++) {
            CHECK_CONT(chol6_ok((float *)bcv.contents + b * 36u),
                       "gpu cov %u not SPD", b);
            worst = fmax(worst, rel_l2_f32_f32((float *)bcv.contents + b * 36u,
                                               ccov + b * 36u, 36u));
        }
        CHECK_CONT(worst < 5e-2, "gpu covariance vs cpu worst rel %.3e",
                   worst);
        CHECK_CONT(info.not_converged == 0u, "gpu od not converged %u",
                   info.not_converged);
        free(cx);
        free(ccov);
        free_od_set(&s);
    }
    bm_gpu_astro_free(g);
}

static void test_hw_private_matrix(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    bm_gpu_astro *ctx[4] = {make_ctx(dev, q, BM_ASTRO_AUTO),
                            make_ctx(dev, q, BM_ASTRO_GPU),
                            make_ctx(dev, q, BM_ASTRO_CPU),
                            make_ctx(dev, q, BM_ASTRO_HETERO)};
    CHECK(ctx[0] && ctx[1] && ctx[2] && ctx[3], "ctx");
    for (uint32_t n = 1u; n <= 333u; n += 332u) {
        float *x = malloc(n * 24u), *dt = malloc(n * 4u), *ref = malloc(n * 24u),
              *got = malloc(n * 24u);
        make_kepler_set(0x8137u + n, n, x, dt);
        id<MTLBuffer> bx = shared_copy(dev, x, n * 24u);
        id<MTLBuffer> bd = shared_copy(dev, dt, n * 4u);
        id<MTLBuffer> bo = shared_copy(dev, NULL, n * 24u);
        bm_astro_kepler_desc kd = {n, 0u, (float)MU_EARTH};
        CHECK_CONT(bm_gpu_astro_kepler_f32(ctx[1], &kd, B(bx), B(bd), B(bo),
                                           NULL, NULL, NULL) == BM_OK,
                   "shared ref");
        memcpy(ref, bo.contents, n * 24u);
        for (int slot = 0; slot < 3; slot++) {
            id<MTLBuffer> px = slot == 0 ? private_copy(dev, q, bx) : bx;
            id<MTLBuffer> pd = slot == 1 ? private_copy(dev, q, bd) : bd;
            id<MTLBuffer> po =
                slot == 2 ? [dev newBufferWithLength:n * 24u
                                             options:MTLResourceStorageModePrivate]
                          : shared_copy(dev, NULL, n * 24u);
            for (int m = 0; m < 4; m++) {
                bm_status st = bm_gpu_astro_kepler_f32(ctx[m], &kd, B(px), B(pd),
                                                       B(po), NULL, NULL, NULL);
                if (m >= 2) {
                    CHECK_CONT(st == BM_ERR_ARG, "mode %d slot %d n %u st %d", m,
                               slot, n, st);
                    continue;
                }
                CHECK_CONT(st == BM_OK, "mode %d slot %d n %u st %d", m, slot, n,
                           st);
                if (slot == 2) read_private(dev, q, po, got, n * 24u);
                else memcpy(got, po.contents, n * 24u);
                CHECK_CONT(memcmp(got, ref, n * 24u) == 0,
                           "private result mode %d slot %d n %u", m, slot, n);
            }
        }
        // Private buffers through the other operations on the GPU.
        bm_astro_propagate_desc pd = earth_prop_desc(n, 20u, 20.0f, 1, 0);
        uint64_t rng = 0x8138u + n;
        for (uint32_t i = 0u; i < n; i++) {
            double sv[6];
            random_leo(&rng, sv);
            for (int k = 0; k < 6; k++) x[i * 6u + k] = (float)sv[k];
        }
        id<MTLBuffer> lx = shared_copy(dev, x, n * 24u);
        id<MTLBuffer> px = private_copy(dev, q, lx);
        id<MTLBuffer> po = [dev newBufferWithLength:n * 24u
                                            options:MTLResourceStorageModePrivate];
        CHECK_CONT(bm_gpu_astro_propagate_f32(ctx[0], &pd, B(px), NULL, B(po),
                                              NULL, NULL) == BM_OK,
                   "private propagate");
        CHECK_CONT(bm_gpu_astro_propagate_f32(ctx[3], &pd, B(px), NULL, B(po),
                                              NULL, NULL) == BM_ERR_ARG,
                   "hetero rejects private propagate");
        free(x);
        free(dt);
        free(ref);
        free(got);
    }
    for (int m = 0; m < 4; m++) bm_gpu_astro_free(ctx[m]);
}

static void test_hw_hetero_splits(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    bm_gpu_astro *h = make_ctx(dev, q, BM_ASTRO_HETERO);
    CHECK(h != NULL, "hetero ctx");
    const uint32_t n = 4099u;
    float *x = malloc(n * 24u), *dt = malloc(n * 4u);
    double *ref = malloc(n * 48u);
    make_kepler_set(0xB137u, n, x, dt);
    kepler_reference(n, x, dt, ref);
    id<MTLBuffer> bx = shared_copy(dev, x, n * 24u);
    id<MTLBuffer> bd = shared_copy(dev, dt, n * 4u);
    id<MTLBuffer> bo = shared_copy(dev, NULL, n * 24u);
    bm_astro_kepler_desc kd = {n, 0u, (float)MU_EARTH};

    const uint32_t nl = 2053u;
    float *r1 = malloc(nl * 12u), *r2 = malloc(nl * 12u), *tof = malloc(nl * 4u);
    make_lambert_set(0xB138u, nl, 0u, r1, r2, tof);
    id<MTLBuffer> b1 = shared_copy(dev, r1, nl * 12u);
    id<MTLBuffer> b2 = shared_copy(dev, r2, nl * 12u);
    id<MTLBuffer> bt = shared_copy(dev, tof, nl * 4u);
    id<MTLBuffer> v1 = shared_copy(dev, NULL, nl * 12u);
    id<MTLBuffer> v2 = shared_copy(dev, NULL, nl * 12u);
    bm_astro_lambert_desc ld = {nl, 0u, 0u, (float)MU_EARTH};

    od_set s = make_od_set(0xB139u, 37u, 40u, 4000.0, 3.0, 3e-3);
    bm_astro_od_desc od = od_desc_of(&s);
    id<MTLBuffer> og = shared_copy(dev, s.guess, s.nb * 24u);
    id<MTLBuffer> oo = shared_copy(dev, s.obs, (size_t)s.nb * 40u * 24u);
    id<MTLBuffer> os = shared_copy(dev, s.st, 6u * 12u);
    id<MTLBuffer> ox = shared_copy(dev, NULL, s.nb * 24u);
    id<MTLBuffer> oc = shared_copy(dev, NULL, s.nb * 144u);

    const uint32_t npr = 517u;
    float *px = malloc(npr * 24u);
    double *pref = malloc(npr * 48u);
    uint64_t rng = 0xB13Au;
    for (uint32_t i = 0u; i < npr; i++) {
        double sv[6];
        random_leo(&rng, sv);
        for (int k = 0; k < 6; k++) px[i * 6u + k] = (float)sv[k];
    }
    bm_astro_propagate_desc pd = earth_prop_desc(npr, 100u, 20.0f, 1, 0);
    prop_reference(&pd, px, NULL, pref);
    id<MTLBuffer> pbx = shared_copy(dev, px, npr * 24u);
    id<MTLBuffer> pbo = shared_copy(dev, NULL, npr * 24u);

    const float splits[3] = {0.01f, 0.99f, 0.0f};
    for (int si = 0; si < 3; si++) {
        CHECK_CONT(bm_gpu_astro_set_split(h, splits[si]) == BM_OK, "set split");
        const int calls = splits[si] > 0.0f ? 2 : 66;
        for (int c = 0; c < calls; c++) {
            memset(bo.contents, 0, n * 24u);
            bm_astro_kepler_info ki;
            bm_status st = bm_gpu_astro_kepler_f32(
                h, &kd, B(bx), B(bd), B(bo), NULL, NULL, c == 0 ? &ki : NULL);
            double e = rel_l2_f32_f64((float *)bo.contents, ref, n * 6u);
            if (st != BM_OK || !(e < 1e-5)) {
                CHECK_CONT(0, "split %.2f call %d kepler st %d rel %.3e",
                           splits[si], c, st, e);
                break;
            }
            st = bm_gpu_astro_lambert_f32(h, &ld, B(b1), B(b2), B(bt), B(v1),
                                          B(v2), NULL, NULL);
            double ve = 0.0;
            double re = lambert_roundtrip(nl, r1, r2, tof,
                                          (const float *)v1.contents,
                                          (const float *)v2.contents, &ve);
            if (st != BM_OK || !(re < 1e-4 && ve < 1e-4)) {
                CHECK_CONT(0, "split %.2f call %d lambert st %d %.3e %.3e",
                           splits[si], c, st, re, ve);
                break;
            }
            st = bm_gpu_astro_propagate_f32(h, &pd, B(pbx), NULL, B(pbo), NULL,
                                            NULL);
            e = rel_l2_f32_f64((float *)pbo.contents, pref, npr * 6u);
            if (st != BM_OK || !(e < 1e-4)) {
                CHECK_CONT(0, "split %.2f call %d propagate st %d rel %.3e",
                           splits[si], c, st, e);
                break;
            }
            if (c < 3 || c == calls - 1) {
                bm_astro_od_info oi;
                st = bm_gpu_astro_batch_od_f32(h, &od, B(og), B(oo), B(os),
                                               B(ox), B(oc), NULL, NULL, &oi);
                e = rel_l2_f32_f32((float *)ox.contents, s.truth, s.nb * 6u);
                if (st != BM_OK || !(e < 1e-4)) {
                    CHECK_CONT(0, "split %.2f call %d od st %d rel %.3e",
                               splits[si], c, st, e);
                    break;
                }
            }
        }
    }
    CHECK_CONT(bm_gpu_astro_set_split(h, 1.0f) == BM_ERR_ARG, "split 1.0");
    CHECK_CONT(bm_gpu_astro_set_split(h, NAN) == BM_ERR_ARG, "split nan");
    free(x);
    free(dt);
    free(ref);
    free(r1);
    free(r2);
    free(tof);
    free(px);
    free(pref);
    free_od_set(&s);
    bm_gpu_astro_free(h);
}

// Buffers laid out as 0xA5 guard | payload at offset 4 | 0xA5 guard.
static id<MTLBuffer> guarded(id<MTLDevice> dev, const void *src, size_t bytes)
{
    id<MTLBuffer> b = [dev newBufferWithLength:bytes + 68u
                                       options:MTLResourceStorageModeShared];
    memset(b.contents, 0xA5, bytes + 68u);
    if (src != NULL) memcpy((char *)b.contents + 4u, src, bytes);
    return b;
}

static int guards_intact(id<MTLBuffer> b, size_t bytes)
{
    const unsigned char *p = (const unsigned char *)b.contents;
    for (size_t i = 0u; i < 4u; i++) {
        if (p[i] != 0xA5u) return 0;
    }
    for (size_t i = 4u + bytes; i < bytes + 68u; i++) {
        if (p[i] != 0xA5u) return 0;
    }
    return 1;
}

static void test_hw_single_cb_encode(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    bm_gpu_astro *g = make_ctx(dev, q, BM_ASTRO_GPU);
    CHECK(g != NULL, "ctx");
    const uint32_t n = 777u;
    float *x = malloc(n * 24u), *dt = malloc(n * 4u);
    make_kepler_set(0xE137u, n, x, dt);
    float *r1 = malloc(n * 12u), *r2 = malloc(n * 12u), *tof = malloc(n * 4u);
    make_lambert_set(0xE138u, n, 0u, r1, r2, tof);
    const uint32_t np = 9u, nc = 700u, cap = 128u;
    bm_astro_conjunction_desc cd = {np,  nc,   32u,  cap,   0u, (float)MU_EARTH,
                                    2400.0f, 10.0f, 0.02f, 0.2f};
    conj_set cs = make_conj_set(0xE139u, np, nc, cd.t_window, cd.threshold,
                                 0.02);
    od_set s = make_od_set(0xE13Au, 33u, 37u, 4000.0, 3.0, 3e-3);
    bm_astro_od_desc od = od_desc_of(&s);
    bm_astro_kepler_desc kd = {n, 0u, (float)MU_EARTH};
    bm_astro_propagate_desc pd = earth_prop_desc(n, 50u, 15.0f, 1, 0);
    bm_astro_lambert_desc ld = {n, 0u, 0u, (float)MU_EARTH};

    id<MTLBuffer> kx = guarded(dev, x, n * 24u), kt = guarded(dev, dt, n * 4u);
    id<MTLBuffer> ko = guarded(dev, NULL, n * 24u);
    id<MTLBuffer> km = guarded(dev, NULL, n * 144u);
    id<MTLBuffer> po = guarded(dev, NULL, n * 24u);
    id<MTLBuffer> l1 = guarded(dev, r1, n * 12u), l2 = guarded(dev, r2, n * 12u);
    id<MTLBuffer> lt = guarded(dev, tof, n * 4u);
    id<MTLBuffer> lv1 = guarded(dev, NULL, n * 12u);
    id<MTLBuffer> lv2 = guarded(dev, NULL, n * 12u);
    id<MTLBuffer> cp = guarded(dev, cs.prim, np * 24u);
    id<MTLBuffer> cc = guarded(dev, cs.cat, nc * 24u);
    id<MTLBuffer> ccnt = guarded(dev, NULL, np * 4u);
    id<MTLBuffer> cidx = guarded(dev, NULL, np * cap * 4u);
    id<MTLBuffer> cdat = guarded(dev, NULL, np * cap * 16u);
    id<MTLBuffer> og = guarded(dev, s.guess, s.nb * 24u);
    id<MTLBuffer> oob = guarded(dev, s.obs, (size_t)s.nb * s.n_obs * 24u);
    id<MTLBuffer> ost = guarded(dev, s.st, 6u * 12u);
    id<MTLBuffer> ox = guarded(dev, NULL, s.nb * 24u);
    id<MTLBuffer> ocv = guarded(dev, NULL, s.nb * 144u);
    id<MTLBuffer> oss = guarded(dev, NULL, s.nb * 16u);
    id<MTLBuffer> sum[5];
    for (int i = 0; i < 5; i++) sum[i] = guarded(dev, NULL, 16u);

    id<MTLCommandBuffer> cb = [q commandBuffer];
    bm_status st[5];
    st[0] = bm_gpu_astro_kepler_f32_encode(g, B(cb), &kd, B(kx), 4u, B(kt), 4u,
                                           B(ko), 4u, B(km), 4u, B(sum[0]), 4u,
                                           NULL);
    st[1] = bm_gpu_astro_propagate_f32_encode(g, B(cb), &pd, B(ko), 4u, NULL,
                                              0u, B(po), 4u, B(sum[1]), 4u,
                                              NULL);
    st[2] = bm_gpu_astro_lambert_f32_encode(g, B(cb), &ld, B(l1), 4u, B(l2), 4u,
                                            B(lt), 4u, B(lv1), 4u, B(lv2), 4u,
                                            B(sum[2]), 4u, NULL);
    st[3] = bm_gpu_astro_conjunction_f32_encode(
        g, B(cb), &cd, B(cp), 4u, B(cc), 4u, NULL, 0u, NULL, 0u, B(ccnt), 4u,
        B(cidx), 4u, B(cdat), 4u, B(sum[3]), 4u, NULL);
    st[4] = bm_gpu_astro_batch_od_f32_encode(
        g, B(cb), &od, B(og), 4u, B(oob), 4u, B(ost), 4u, B(ox), 4u, B(ocv), 4u,
        B(oss), 4u, B(sum[4]), 4u, NULL);
    for (int i = 0; i < 5; i++) CHECK_CONT(st[i] == BM_OK, "encode %d st %d", i, st[i]);
    [cb commit];
    [cb waitUntilCompleted];
    CHECK(cb.status == MTLCommandBufferStatusCompleted, "cb status");

    // The same work through the synchronous calls.
    id<MTLBuffer> rx = shared_copy(dev, x, n * 24u), rt = shared_copy(dev, dt, n * 4u);
    id<MTLBuffer> ro = shared_copy(dev, NULL, n * 24u);
    id<MTLBuffer> rm = shared_copy(dev, NULL, n * 144u);
    id<MTLBuffer> rpo = shared_copy(dev, NULL, n * 24u);
    bm_gpu_astro_kepler_f32(g, &kd, B(rx), B(rt), B(ro), B(rm), NULL, NULL);
    bm_gpu_astro_propagate_f32(g, &pd, B(ro), NULL, B(rpo), NULL, NULL);
    id<MTLBuffer> rl1 = shared_copy(dev, r1, n * 12u), rl2 = shared_copy(dev, r2, n * 12u);
    id<MTLBuffer> rlt = shared_copy(dev, tof, n * 4u);
    id<MTLBuffer> rv1 = shared_copy(dev, NULL, n * 12u), rv2 = shared_copy(dev, NULL, n * 12u);
    bm_gpu_astro_lambert_f32(g, &ld, B(rl1), B(rl2), B(rlt), B(rv1), B(rv2), NULL,
                             NULL);
    id<MTLBuffer> rcp = shared_copy(dev, cs.prim, np * 24u);
    id<MTLBuffer> rcc = shared_copy(dev, cs.cat, nc * 24u);
    id<MTLBuffer> rcn = shared_copy(dev, NULL, np * 4u);
    id<MTLBuffer> rci = shared_copy(dev, NULL, np * cap * 4u);
    id<MTLBuffer> rcd = shared_copy(dev, NULL, np * cap * 16u);
    bm_gpu_astro_conjunction_f32(g, &cd, B(rcp), B(rcc), NULL, NULL, B(rcn),
                                 B(rci), B(rcd), NULL, NULL);
    id<MTLBuffer> rog = shared_copy(dev, s.guess, s.nb * 24u);
    id<MTLBuffer> roo = shared_copy(dev, s.obs, (size_t)s.nb * s.n_obs * 24u);
    id<MTLBuffer> ros = shared_copy(dev, s.st, 6u * 12u);
    id<MTLBuffer> rox = shared_copy(dev, NULL, s.nb * 24u);
    id<MTLBuffer> rocv = shared_copy(dev, NULL, s.nb * 144u);
    id<MTLBuffer> ross = shared_copy(dev, NULL, s.nb * 16u);
    bm_gpu_astro_batch_od_f32(g, &od, B(rog), B(roo), B(ros), B(rox), B(rocv),
                              B(ross), NULL, NULL);

    struct {
        id<MTLBuffer> enc, ref;
        size_t bytes;
        const char *name;
    } cmp[] = {{ko, ro, n * 24u, "kepler"},       {km, rm, n * 144u, "stm"},
               {po, rpo, n * 24u, "propagate"},   {lv1, rv1, n * 12u, "v1"},
               {lv2, rv2, n * 12u, "v2"},         {ccnt, rcn, np * 4u, "count"},
               {cidx, rci, np * cap * 4u, "index"},
               {cdat, rcd, np * cap * 16u, "events"},
               {ox, rox, s.nb * 24u, "od state"}, {ocv, rocv, s.nb * 144u, "cov"},
               {oss, ross, s.nb * 16u, "od stats"}};
    for (size_t i = 0u; i < sizeof cmp / sizeof cmp[0]; i++) {
        CHECK_CONT(memcmp((char *)cmp[i].enc.contents + 4u, cmp[i].ref.contents,
                          cmp[i].bytes) == 0,
                   "encode chain %s differs from the synchronous call",
                   cmp[i].name);
        CHECK_CONT(guards_intact(cmp[i].enc, cmp[i].bytes), "%s guard bytes",
                   cmp[i].name);
    }
    id<MTLBuffer> ins[] = {kx, kt, l1, l2, lt, cp, cc, og, oob, ost};
    size_t inb[] = {n * 24u, n * 4u, n * 12u, n * 12u, n * 4u,
                    np * 24u, nc * 24u, s.nb * 24u, (size_t)s.nb * s.n_obs * 24u,
                    6u * 12u};
    for (size_t i = 0u; i < sizeof ins / sizeof ins[0]; i++) {
        CHECK_CONT(guards_intact(ins[i], inb[i]), "input %zu guard", i);
    }
    for (int i = 0; i < 5; i++) {
        const float *sv = (const float *)((char *)sum[i].contents + 4u);
        CHECK_CONT(sv[3] == 0.0f && guards_intact(sum[i], 16u),
                   "summary %d code %.0f", i, sv[3]);
    }
    const float *s3 = (const float *)((char *)sum[3].contents + 4u);
    uint64_t total = 0u;
    for (uint32_t p = 0u; p < np; p++) total += ((uint32_t *)rcn.contents)[p];
    CHECK_CONT((uint64_t)s3[0] == total && total > 0u, "summary events %.0f vs %llu",
               s3[0], (unsigned long long)total);

    // Overlapping output ranges are rejected before encoding.
    id<MTLCommandBuffer> cb2 = [q commandBuffer];
    CHECK_CONT(bm_gpu_astro_kepler_f32_encode(g, B(cb2), &kd, B(kx), 4u, B(kt),
                                              4u, B(ko), 4u, B(ko), 8u, NULL,
                                              0u, NULL) == BM_ERR_ARG,
               "overlapping outputs");
    CHECK_CONT(bm_gpu_astro_kepler_f32_encode(g, B(cb2), &kd, B(kx), 4u, B(kt),
                                              4u, B(ko), 4u, NULL, 0u, B(ko),
                                              20u, NULL) == BM_ERR_ARG,
               "summary inside output");
    CHECK_CONT(bm_gpu_astro_kepler_f32_encode(g, B(cb2), &kd, B(kx), 2u, B(kt),
                                              4u, B(ko), 4u, NULL, 0u, NULL,
                                              0u, NULL) == BM_ERR_ARG,
               "unaligned offset");
    [cb2 commit];
    [cb2 waitUntilCompleted];

    free(x);
    free(dt);
    free(r1);
    free(r2);
    free(tof);
    free_conj_set(&cs);
    free_od_set(&s);
    bm_gpu_astro_free(g);
}

static void test_hw_nonfinite_vs_range(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    bm_gpu_astro *g = make_ctx(dev, q, BM_ASTRO_GPU);
    CHECK(g != NULL, "ctx");
    const uint32_t n = 64u;
    float *x = malloc(n * 24u), *dt = malloc(n * 4u);
    make_kepler_set(0xF137u, n, x, dt);
    x[13] = NAN;
    id<MTLBuffer> bx = shared_copy(dev, x, n * 24u);
    id<MTLBuffer> bd = shared_copy(dev, dt, n * 4u);
    id<MTLBuffer> bo = shared_copy(dev, NULL, n * 24u);
    id<MTLBuffer> sb = shared_copy(dev, NULL, 16u);
    bm_astro_kepler_desc kd = {n, 0u, (float)MU_EARTH};
    bm_astro_kepler_info info;
    CHECK_CONT(bm_gpu_astro_kepler_f32(g, &kd, B(bx), B(bd), B(bo), NULL, NULL,
                                       &info) == BM_ERR_NONFINITE,
               "kepler nan");
    id<MTLCommandBuffer> cb = [q commandBuffer];
    bm_gpu_astro_kepler_f32_encode(g, B(cb), &kd, B(bx), 0u, B(bd), 0u, B(bo),
                                   0u, NULL, 0u, B(sb), 0u, NULL);
    [cb commit];
    [cb waitUntilCompleted];
    CHECK_CONT(((float *)sb.contents)[3] == 1.0f, "nan summary code %.0f",
               ((float *)sb.contents)[3]);
    CHECK_CONT(((float *)bo.contents)[12] == 0.0f, "nan item zeroed");

    float r1[6] = {7000, 0, 0, 7000, 100, 0}, r2[6] = {0, 8000, 0, -8000, 10, 0};
    float tof[2] = {2000.0f, -5.0f};
    id<MTLBuffer> l1 = shared_copy(dev, r1, 24u), l2 = shared_copy(dev, r2, 24u);
    id<MTLBuffer> lt = shared_copy(dev, tof, 8u);
    id<MTLBuffer> v1 = shared_copy(dev, NULL, 24u), v2 = shared_copy(dev, NULL, 24u);
    bm_astro_lambert_desc ld = {2u, 0u, 0u, (float)MU_EARTH};
    bm_astro_lambert_info li;
    CHECK_CONT(bm_gpu_astro_lambert_f32(g, &ld, B(l1), B(l2), B(lt), B(v1),
                                        B(v2), NULL, &li) == BM_ERR_RANGE &&
                   li.failed == 1u,
               "lambert range failed %u", li.failed);
    cb = [q commandBuffer];
    bm_gpu_astro_lambert_f32_encode(g, B(cb), &ld, B(l1), 0u, B(l2), 0u, B(lt),
                                    0u, B(v1), 0u, B(v2), 0u, B(sb), 0u, NULL);
    [cb commit];
    [cb waitUntilCompleted];
    const float *sv = (const float *)sb.contents;
    CHECK_CONT(sv[3] == 2.0f && sv[2] == 1.0f, "range code %.0f failed %.0f",
               sv[3], sv[2]);
    // A non-finite item outranks a range error in the same call.
    ((float *)lt.contents)[0] = NAN;
    CHECK_CONT(bm_gpu_astro_lambert_f32(g, &ld, B(l1), B(l2), B(lt), B(v1),
                                        B(v2), NULL, NULL) == BM_ERR_NONFINITE,
               "nan outranks range");

    // GPU batch OD: non-finite station outranks an invalid station index.
    {
        od_set os = make_od_set(0xF138u, 4u, 16u, 3600.0, 2.0, 2e-3);
        bm_astro_od_desc od = od_desc_of(&os);
        os.obs[1] = 9.0f;
        os.st[3] = NAN;
        id<MTLBuffer> og = shared_copy(dev, os.guess, os.nb * 24u);
        id<MTLBuffer> oo = shared_copy(dev, os.obs, (size_t)os.nb * 16u * 24u);
        id<MTLBuffer> ost = shared_copy(dev, os.st, 6u * 12u);
        id<MTLBuffer> ox = shared_copy(dev, NULL, os.nb * 24u);
        CHECK_CONT(bm_gpu_astro_batch_od_f32(g, &od, B(og), B(oo), B(ost),
                                             B(ox), NULL, NULL, NULL,
                                             NULL) == BM_ERR_NONFINITE,
                   "gpu od nan station outranks bad idx");
        free_od_set(&os);
    }
    free(x);
    free(dt);
    bm_gpu_astro_free(g);
}

typedef struct gpu_stress_arg {
    bm_gpu_astro *gpu, *het;
    id<MTLDevice> dev;
    id<MTLCommandQueue> q;
    int id;
    int ok;
} gpu_stress_arg;

static void *gpu_stress_main(void *p)
{
    gpu_stress_arg *a = (gpu_stress_arg *)p;
    @autoreleasepool {
        const uint32_t n = 1500u + 7u * (uint32_t)a->id;
        float *x = malloc(n * 24u), *dt = malloc(n * 4u), *ref = malloc(n * 24u);
        make_kepler_set(0x5157u + (uint64_t)a->id, n, x, dt);
        bm_astro_kepler_desc kd = {n, 0u, (float)MU_EARTH};
        bm_cpu_astro_kepler_f32(&kd, x, dt, ref, NULL, NULL, NULL);
        id<MTLBuffer> bx = shared_copy(a->dev, x, n * 24u);
        id<MTLBuffer> bd = shared_copy(a->dev, dt, n * 4u);
        id<MTLBuffer> bo = shared_copy(a->dev, NULL, n * 24u);
        id<MTLBuffer> be = shared_copy(a->dev, NULL, n * 24u);
        a->ok = 1;
        for (int it = 0; it < 12; it++) {
            bm_gpu_astro *ctx = (it & 1) ? a->het : a->gpu;
            if (bm_gpu_astro_kepler_f32(ctx, &kd, B(bx), B(bd), B(bo), NULL,
                                        NULL, NULL) != BM_OK ||
                !(rel_l2_f32_f32((float *)bo.contents, ref, n * 6u) < 1e-5)) {
                a->ok = 0;
            }
            id<MTLCommandBuffer> cb = [a->q commandBuffer];
            if (bm_gpu_astro_kepler_f32_encode(a->gpu, B(cb), &kd, B(bx), 0u,
                                               B(bd), 0u, B(be), 0u, NULL, 0u,
                                               NULL, 0u, NULL) != BM_OK) {
                a->ok = 0;
            }
            [cb commit];
            [cb waitUntilCompleted];
            if (!(rel_l2_f32_f32((float *)be.contents, ref, n * 6u) < 1e-5)) {
                a->ok = 0;
            }
        }
        free(x);
        free(dt);
        free(ref);
    }
    return NULL;
}

static void test_hw_gpu_tsan_stress(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    bm_gpu_astro *gpu = make_ctx(dev, q, BM_ASTRO_GPU);
    bm_gpu_astro *het = make_ctx(dev, q, BM_ASTRO_HETERO);
    CHECK(gpu && het, "ctx");
    pthread_t th[4];
    gpu_stress_arg args[4];
    for (int i = 0; i < 4; i++) {
        args[i].gpu = gpu;
        args[i].het = het;
        args[i].dev = dev;
        args[i].q = q;
        args[i].id = i;
        args[i].ok = 0;
        pthread_create(&th[i], NULL, gpu_stress_main, &args[i]);
    }
    for (int i = 0; i < 4; i++) {
        pthread_join(th[i], NULL);
        CHECK_CONT(args[i].ok, "gpu caller %d", i);
    }
    bm_gpu_astro_free(gpu);
    bm_gpu_astro_free(het);
}

// ---------------------------------------------------------------------------
// AUTO routing (hw)
// ---------------------------------------------------------------------------

// AUTO must hand each call to the engine that is cheaper on it, and must produce
// that engine's own output byte for byte. info.gpu_ns is 0.0 exactly when no
// command buffer ran, so it is the route assertion; no wall-clock timing is
// asserted here. The shapes straddle both cuts: descend and ascend across them
// at 1, 4, 100 and 1000 steps.
static void test_hw_auto_route(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    bm_gpu_astro *c_auto = make_ctx(dev, q, BM_ASTRO_AUTO);
    bm_gpu_astro *c_gpu = make_ctx(dev, q, BM_ASTRO_GPU);
    bm_gpu_astro *c_cpu = make_ctx(dev, q, BM_ASTRO_CPU);
    CHECK(c_auto && c_gpu && c_cpu, "auto route ctx");

    static const struct {
        uint32_t n, steps;
        int gpu;
    } prop_rows[] = {
        {128u, 100u, 0},  {256u, 100u, 1},   {1024u, 100u, 1},
        {4096u, 4u, 1},   {16384u, 4u, 1},   {65536u, 1u, 1},
        {8u, 1000u, 0},   {1024u, 1000u, 1}, {6000u, 1u, 0},
        {7000u, 1u, 0},
    };
    for (size_t r = 0; r < sizeof prop_rows / sizeof prop_rows[0]; r++) {
        const uint32_t n = prop_rows[r].n;
        float *x = malloc((size_t)n * 24u);
        uint64_t rng = 0xA0C0ull + 31u * (uint64_t)n + prop_rows[r].steps;
        for (uint32_t i = 0u; i < n; i++) {
            double sv[6];
            random_leo(&rng, sv);
            for (int k = 0; k < 6; k++) x[i * 6u + k] = (float)sv[k];
        }
        bm_astro_propagate_desc pd =
            earth_prop_desc(n, prop_rows[r].steps, 10.0f, 0, 0);
        id<MTLBuffer> bx = shared_copy(dev, x, (size_t)n * 24u);
        id<MTLBuffer> b_auto = shared_copy(dev, NULL, (size_t)n * 24u);
        id<MTLBuffer> b_eng = shared_copy(dev, NULL, (size_t)n * 24u);
        bm_astro_propagate_info info;
        memset(&info, 0, sizeof info);
        CHECK_CONT(bm_gpu_astro_propagate_f32(c_auto, &pd, B(bx), NULL,
                                              B(b_auto), NULL,
                                              &info) == BM_OK,
                   "auto prop n %u", n);
        CHECK_CONT((info.gpu_ns > 0.0) == (prop_rows[r].gpu != 0),
                   "auto prop routed %s at n %u steps %u (gpu_ns %.0f)",
                   info.gpu_ns > 0.0 ? "GPU" : "CPU", n, prop_rows[r].steps,
                   info.gpu_ns);
        bm_gpu_astro *eng = prop_rows[r].gpu ? c_gpu : c_cpu;
        CHECK_CONT(bm_gpu_astro_propagate_f32(eng, &pd, B(bx), NULL, B(b_eng),
                                              NULL, NULL) == BM_OK,
                   "engine prop n %u", n);
        CHECK_CONT(memcmp(b_auto.contents, b_eng.contents,
                          (size_t)n * 24u) == 0,
                   "auto prop output n %u steps %u is not the routed engine's",
                   n, prop_rows[r].steps);
        free(x);
    }

    static const struct {
        uint32_t n;
        int gpu;
    } kepler_rows[] = {
        {1024u, 0}, {4096u, 0}, {5000u, 1}, {8192u, 1}, {16384u, 1},
        {65536u, 1},
    };
    for (size_t r = 0; r < sizeof kepler_rows / sizeof kepler_rows[0]; r++) {
        const uint32_t n = kepler_rows[r].n;
        float *x = malloc((size_t)n * 24u), *dt = malloc((size_t)n * 4u);
        make_kepler_set(0xB17Eull + n, n, x, dt);
        bm_astro_kepler_desc kd = {n, 0u, (float)MU_EARTH};
        id<MTLBuffer> bx = shared_copy(dev, x, (size_t)n * 24u);
        id<MTLBuffer> bd = shared_copy(dev, dt, (size_t)n * 4u);
        id<MTLBuffer> b_auto = shared_copy(dev, NULL, (size_t)n * 24u);
        id<MTLBuffer> b_eng = shared_copy(dev, NULL, (size_t)n * 24u);
        bm_astro_kepler_info info;
        memset(&info, 0, sizeof info);
        CHECK_CONT(bm_gpu_astro_kepler_f32(c_auto, &kd, B(bx), B(bd),
                                           B(b_auto), NULL, NULL,
                                           &info) == BM_OK,
                   "auto kepler n %u", n);
        CHECK_CONT((info.gpu_ns > 0.0) == (kepler_rows[r].gpu != 0),
                   "auto kepler routed %s at n %u (gpu_ns %.0f)",
                   info.gpu_ns > 0.0 ? "GPU" : "CPU", n, info.gpu_ns);
        bm_gpu_astro *eng = kepler_rows[r].gpu ? c_gpu : c_cpu;
        CHECK_CONT(bm_gpu_astro_kepler_f32(eng, &kd, B(bx), B(bd), B(b_eng),
                                           NULL, NULL, NULL) == BM_OK,
                   "engine kepler n %u", n);
        CHECK_CONT(memcmp(b_auto.contents, b_eng.contents,
                          (size_t)n * 24u) == 0,
                   "auto kepler output n %u is not the routed engine's", n);
        free(x);
        free(dt);
    }

    bm_gpu_astro_free(c_auto);
    bm_gpu_astro_free(c_gpu);
    bm_gpu_astro_free(c_cpu);
}

int main(int argc, char **argv)
{
    @autoreleasepool {
        if (argc > 1 && strcmp(argv[1], "hw") == 0) {
            id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
            if (dev == nil) {
                fprintf(stderr, "no Metal device\n");
                return 77;
            }
            id<MTLCommandQueue> q = [dev newCommandQueue];
            if (q == nil) return 1;
            test_hw_gpu_parity(dev, q);
            test_hw_private_matrix(dev, q);
            test_hw_hetero_splits(dev, q);
            test_hw_single_cb_encode(dev, q);
            test_hw_nonfinite_vs_range(dev, q);
            test_hw_gpu_tsan_stress(dev, q);
            test_hw_auto_route(dev, q);
            if (g_fail == 0) printf("test_astro hw: PASS\n");
            return g_fail == 0 ? 0 : 1;
        }
        test_validators();
        test_cpu_kepler();
        test_cpu_kepler_stm();
        test_cpu_propagate();
        test_cpu_j2_secular();
        test_cpu_lambert();
        test_cpu_conjunction();
        test_cpu_conjunction_geometry();
        test_cpu_od();
        test_cpu_tsan_stress();
        if (g_fail == 0) printf("test_astro cpu: PASS\n");
        return g_fail == 0 ? 0 : 1;
    }
}
