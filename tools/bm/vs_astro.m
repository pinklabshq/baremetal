// SPDX-License-Identifier: Apache-2.0
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <MetalPerformanceShaders/MetalPerformanceShaders.h>
#import <MetalPerformanceShadersGraph/MetalPerformanceShadersGraph.h>
#include <dispatch/dispatch.h>

#include <float.h>
#include <limits.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "vs.h"

#include <baremetal/astro.h>
#include <baremetal/status.h>
#include <baremetal/timing.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

#define AV_TRIAL_SAMPLES 5
#define AV_TRIAL_WARM_NS 8000000ull
#define AV_SPIN_TIMEOUT_NS 60000000000ull
#define AV_GCD_PARTS 10u
#define AV_MAX_MEM_BYTES ((size_t)6u << 30)

// Float-exact constants: the double references see the descriptors' values.
#define AV_MU 398600.4375
#define AV_RE 6378.137
#define AV_J2 1.08262668e-3
#define AV_J3 -2.53265649e-6
#define AV_J4 -1.61962159e-6
#define AV_OMEGA ((double)7.2921159e-5f)
#define AV_THETA0 ((double)0.2f)
#define AV_OD_STATIONS 6u
#define AV_OD_ITERS 20u
#define AV_KEP_GRAPH_ITERS 10
#define AV_LAM_GRAPH_ITERS 6

typedef enum av_case {
    AV_KEPLER_HETERO = 0,
    AV_PROP_HETERO = 1,
    AV_PROP_GPU = 2,
    AV_LAMBERT_HETERO = 3,
    AV_CONJ_GPU = 4,
    AV_OD_GPU = 5,
} av_case;

typedef enum av_cand_kind {
    AV_CAND_GCD = 0,
    AV_CAND_MPSG = 1,
    AV_CAND_GCD32 = 2,
} av_cand_kind;

static id<MTLDevice> g_av_dev;
static id<MTLCommandQueue> g_av_queue;
static id<MTLSharedEvent> g_av_ev;
static uint64_t g_av_sig;

static bm_status open_av_metal(char *message, size_t message_size)
{
    if (g_av_dev != nil) return BM_OK;
    id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
    if (dev == nil) {
        snprintf(message, message_size, "this machine has no Metal device");
        return BM_ERR_METAL;
    }
    id<MTLCommandQueue> q = [dev newCommandQueue];
    id<MTLSharedEvent> ev = [dev newSharedEvent];
    if (q == nil || ev == nil) {
        snprintf(message, message_size,
                 "Metal refused command queue or shared event");
        return BM_ERR_METAL;
    }
    g_av_dev = dev;
    g_av_queue = q;
    g_av_ev = ev;
    return BM_OK;
}

static inline int mul_sz_ovf(size_t a, size_t b, size_t *out)
{
    if (a != 0u && b > SIZE_MAX / a) return 1;
    *out = a * b;
    return 0;
}

static inline int add_sz_ovf(size_t a, size_t b, size_t *out)
{
    if (b > SIZE_MAX - a) return 1;
    *out = a + b;
    return 0;
}

static int cmp_double(const void *a, const void *b)
{
    double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}

static double median_double(double *a, int n)
{
    qsort(a, (size_t)n, sizeof(double), cmp_double);
    return (n & 1) ? a[n / 2] : 0.5 * (a[n / 2 - 1] + a[n / 2]);
}

static double shown_4g(double v)
{
    char buf[32];
    snprintf(buf, sizeof buf, "%.4g", v);
    return strtod(buf, NULL);
}

static id<MTLBuffer> new_shared_buf(size_t bytes)
{
    return [g_av_dev newBufferWithLength:(bytes > 0u ? bytes : 64u)
                                 options:MTLResourceStorageModeShared];
}

static bm_status wait_cb_av(id<MTLCommandBuffer> cb, int use_event)
{
    if (use_event) {
        uint64_t sig = ++g_av_sig;
        [cb encodeSignalEvent:g_av_ev value:sig];
        [cb commit];
        uint64_t t0 = bm_cpu_now_ns();
        while (g_av_ev.signaledValue < sig) {
            __asm__ volatile("yield");
            if (bm_cpu_now_ns() - t0 > AV_SPIN_TIMEOUT_NS) {
                [cb waitUntilCompleted];
                break;
            }
        }
        return cb.status == MTLCommandBufferStatusError ? BM_ERR_GPU : BM_OK;
    }
    [cb commit];
    [cb waitUntilCompleted];
    return cb.status == MTLCommandBufferStatusCompleted ? BM_OK : BM_ERR_GPU;
}

static int check_f32_vs_f64_100pct(const float *got, const double *ref,
                                   size_t n, double tol, char *txt,
                                   size_t txt_sz)
{
    double num = 0.0, den = 0.0, ma = 0.0;
    for (size_t i = 0u; i < n; i++) {
        if (!isfinite(got[i]) || !isfinite(ref[i])) {
            snprintf(txt, txt_sz, "non-finite at idx %zu", i);
            return 0;
        }
        double d = (double)got[i] - ref[i];
        double ad = fabs(d);
        if (ad > ma) ma = ad;
        num += d * d;
        den += ref[i] * ref[i];
    }
    double rl = sqrt(num) / (sqrt(den) + 1e-300);
    int ok = isfinite(rl) && (rl <= tol);
    snprintf(txt, txt_sz, "rel_l2=%.3e max_abs=%.3e (%zu elems)", rl, ma, n);
    return ok;
}

static inline uint64_t av_rng(uint64_t *s)
{
    uint64_t z = (*s += 0x9E3779B97F4A7C15ull);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}

static inline double av_uni(uint64_t *s, double lo, double hi)
{
    return lo + (hi - lo) * ((double)(av_rng(s) >> 11) * 0x1.0p-53);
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
// Pure-double algorithms: the references, and the 10-core GCD baselines
// ---------------------------------------------------------------------------

static void av_elements(double mu, double a, double e, double inc, double raan,
                        double argp, double nu, double *x)
{
    double p = a * (1.0 - e * e);
    double r = p / (1.0 + e * cos(nu));
    double rp0 = r * cos(nu), rp1 = r * sin(nu);
    double vp0 = -sqrt(mu / p) * sin(nu), vp1 = sqrt(mu / p) * (e + cos(nu));
    double cO = cos(raan), sO = sin(raan), ci = cos(inc), si = sin(inc);
    double cw = cos(argp), sw = sin(argp);
    double P[3] = {cO * cw - sO * sw * ci, sO * cw + cO * sw * ci, sw * si};
    double Q[3] = {-cO * sw - sO * cw * ci, -sO * sw + cO * cw * ci, cw * si};
    for (int i = 0; i < 3; i++) {
        x[i] = rp0 * P[i] + rp1 * Q[i];
        x[i + 3] = vp0 * P[i] + vp1 * Q[i];
    }
}

// Two-body propagation by the classical eccentric or hyperbolic anomaly.
static int av_kepler_d(const double *x0, double dt, double mu, double *x1)
{
    const double *r = x0, *v = x0 + 3;
    double r0 = norm3(r), v2 = dot3(v, v), rv = dot3(r, v);
    double alpha = 2.0 / r0 - v2 / mu;
    double f, g, fd, gd, r1v[3];
    if (!(r0 > 0.0) || !isfinite(alpha) || alpha == 0.0) return 1;
    if (alpha > 0.0) {
        double a = 1.0 / alpha, n = sqrt(mu * alpha * alpha * alpha);
        double ec = 1.0 - r0 * alpha, es = rv / sqrt(mu * a);
        double e = hypot(ec, es), E0 = atan2(es, ec);
        double P = 2.0 * M_PI / n;
        double dtr = dt - nearbyint(dt / P) * P;
        double M1 = E0 - es + n * dtr;
        double E = e > 0.8 ? M1 + (M1 >= 0.0 ? 0.5 : -0.5) : M1 + e * sin(M1);
        for (int it = 0; it < 100; it++) {
            double dE = (E - e * sin(E) - M1) / (1.0 - e * cos(E));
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
    } else {
        double a = 1.0 / alpha, n = sqrt(-mu * alpha * alpha * alpha);
        double ech = 1.0 - r0 * alpha, esh = rv / sqrt(-mu * a);
        double e = sqrt(ech * ech - esh * esh);
        double H0 = asinh(esh / e);
        double M1 = e * sinh(H0) - H0 + n * dt;
        double H = asinh(M1 / e);
        for (int it = 0; it < 100; it++) {
            double dH = (e * sinh(H) - H - M1) / (e * cosh(H) - 1.0);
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
    }
    for (int i = 0; i < 3; i++) {
        x1[i] = r1v[i];
        x1[i + 3] = fd * r[i] + gd * v[i];
    }
    return isfinite(x1[0] + x1[1] + x1[2] + x1[3] + x1[4] + x1[5]) ? 0 : 1;
}

static void av_zonal_accel_d(const double *r, double mu, double re, double j2,
                             double j3, double j4, double *a)
{
    double rr = dot3(r, r), rn = sqrt(rr), ir = 1.0 / rn, m = mu / rr;
    double u = r[2] * ir, u2 = u * u, q = re * ir, q2 = q * q;
    double p2 = 1.5 * u2 - 0.5, dp2 = 3.0 * u;
    double p3 = u * (2.5 * u2 - 1.5), dp3 = 7.5 * u2 - 1.5;
    double p4 = (4.375 * u2 - 3.75) * u2 + 0.375, dp4 = u * (17.5 * u2 - 7.5);
    double t2 = j2 * q2, t3 = j3 * q2 * q, t4 = j4 * q2 * q2;
    double A = t2 * (3.0 * p2 + u * dp2) + t3 * (4.0 * p3 + u * dp3) +
               t4 * (5.0 * p4 + u * dp4);
    double B = t2 * dp2 + t3 * dp3 + t4 * dp4;
    for (int i = 0; i < 3; i++) a[i] = (-m + m * A) * r[i] * ir;
    a[2] -= m * B;
}

// Fourth-order Yoshida (drift-kick-drift) over J2/J3/J4 zonal gravity.
static void av_prop_d(const double *x0, uint32_t steps, double dt, double mu,
                      double re, double j2, double j3, double j4, double *x1)
{
    const double w1 = 1.0 / (2.0 - cbrt(2.0)), w0 = -cbrt(2.0) * w1;
    const double c[4] = {0.5 * w1, 0.5 * (w0 + w1), 0.5 * (w0 + w1), 0.5 * w1};
    const double d[3] = {w1, w0, w1};
    double x[6];
    memcpy(x, x0, sizeof x);
    for (uint32_t s = 0u; s < steps; s++) {
        for (int k = 0; k < 4; k++) {
            for (int i = 0; i < 3; i++) x[i] += c[k] * dt * x[i + 3];
            if (k == 3) break;
            double a[3];
            av_zonal_accel_d(x, mu, re, j2, j3, j4, a);
            for (int i = 0; i < 3; i++) x[i + 3] += d[k] * dt * a[i];
        }
    }
    memcpy(x1, x, sizeof x);
}

// Izzo (2015) zero-revolution Lambert with Householder iterations.
static double av_hyp2f1b(double x)
{
    double s = 1.0, c = 1.0;
    for (int j = 0; j < 200; j++) {
        c = c * (3.0 + j) * (1.0 + j) / (2.5 + j) * x / (j + 1.0);
        s += c;
        if (fabs(c) < 1e-15) break;
    }
    return s;
}

static double av_x2tof(double x, double lam)
{
    double dist = fabs(x - 1.0);
    if (dist < 0.2 && dist > 0.01) {
        double a = 1.0 / (1.0 - x * x);
        if (a > 0.0) {
            double al = 2.0 * acos(x), be = 2.0 * asin(sqrt(lam * lam / a));
            if (lam < 0.0) be = -be;
            return a * sqrt(a) * ((al - sin(al)) - (be - sin(be))) * 0.5;
        }
        double al = 2.0 * acosh(x), be = 2.0 * asinh(sqrt(-lam * lam / a));
        if (lam < 0.0) be = -be;
        return -a * sqrt(-a) * ((be - sinh(be)) - (al - sinh(al))) * 0.5;
    }
    double K = lam * lam, E = x * x - 1.0, rho = fabs(E);
    double z = sqrt(1.0 + K * E);
    if (dist < 0.01) {
        double eta = z - lam * x;
        double sh = 0.5 * (1.0 - lam - x * eta);
        double Q = 4.0 / 3.0 * av_hyp2f1b(sh);
        return (eta * eta * eta * Q + 4.0 * lam * eta) * 0.5;
    }
    double y = sqrt(rho), gg = x * z - lam * E, d;
    if (E < 0.0) d = acos(fmax(-1.0, fmin(1.0, gg)));
    else d = log(y * (z - lam * x) + gg);
    return (x - lam * z - d / y) / E;
}

static int av_lambert_d(const double *r1, const double *r2, double tof,
                        double mu, double *v1, double *v2)
{
    double c3[3] = {r2[0] - r1[0], r2[1] - r1[1], r2[2] - r1[2]};
    double c = norm3(c3), R1 = norm3(r1), R2 = norm3(r2);
    double s = 0.5 * (c + R1 + R2);
    double ir1[3], ir2[3], ih[3], it1[3], it2[3];
    for (int i = 0; i < 3; i++) {
        ir1[i] = r1[i] / R1;
        ir2[i] = r2[i] / R2;
    }
    cross3(ir1, ir2, ih);
    double hn = norm3(ih);
    if (!(hn > 0.0) || !(tof > 0.0)) return 1;
    for (int i = 0; i < 3; i++) ih[i] /= hn;
    double lam = sqrt(fmax(0.0, 1.0 - c / s));
    if (ih[2] < 0.0) {
        lam = -lam;
        cross3(ir1, ih, it1);
        cross3(ir2, ih, it2);
    } else {
        cross3(ih, ir1, it1);
        cross3(ih, ir2, it2);
    }
    double n1 = norm3(it1), n2 = norm3(it2);
    for (int i = 0; i < 3; i++) {
        it1[i] /= n1;
        it2[i] /= n2;
    }
    double T = sqrt(2.0 * mu / (s * s * s)) * tof;
    double l2 = lam * lam, l3 = l2 * lam;
    double T00 = acos(lam) + lam * sqrt(1.0 - l2), T1 = 2.0 / 3.0 * (1.0 - l3);
    double x;
    if (T >= T00) x = -(T - T00) / (T - T00 + 4.0);
    else if (T <= T1) x = T1 * (T1 - T) / (0.4 * (1.0 - l2 * l3) * T) + 1.0;
    else x = pow(T / T00, 0.69314718055994529 / log(T1 / T00)) - 1.0;
    for (int it = 0; it < 30; it++) {
        double tf = av_x2tof(x, lam);
        double umx2 = 1.0 - x * x, y = sqrt(1.0 - l2 * umx2);
        double y2 = y * y, y3 = y2 * y;
        double DT = (3.0 * tf * x - 2.0 + 2.0 * l3 * x / y) / umx2;
        double DDT = (3.0 * tf + 5.0 * x * DT + 2.0 * (1.0 - l2) * l3 / y3) / umx2;
        double DDDT = (7.0 * x * DDT + 8.0 * DT -
                       6.0 * (1.0 - l2) * l2 * l3 * x / (y3 * y2)) /
                      umx2;
        double delta = tf - T, DT2 = DT * DT;
        double xn = x - delta * (DT2 - delta * DDT * 0.5) /
                            (DT * (DT2 - delta * DDT) + DDDT * delta * delta / 6.0);
        double err = fabs(x - xn);
        x = xn;
        if (!isfinite(x)) return 1;
        if (err < 1e-14) break;
    }
    double gam = sqrt(mu * s * 0.5), rho = (R1 - R2) / c;
    double sig = sqrt(fmax(0.0, 1.0 - rho * rho));
    double y = sqrt(1.0 - l2 + l2 * x * x);
    double vr1 = gam * ((lam * y - x) - rho * (lam * y + x)) / R1;
    double vr2 = -gam * ((lam * y - x) + rho * (lam * y + x)) / R2;
    double vt = gam * sig * (y + lam * x);
    for (int i = 0; i < 3; i++) {
        v1[i] = vr1 * ir1[i] + vt / R1 * it1[i];
        v2[i] = vr2 * ir2[i] + vt / R2 * it2[i];
    }
    return 0;
}

// Float32 twins of the three algorithms above, the gcd10.f32 baselines.
static int av_kepler_f(const float *x0, float dt, float mu, float *x1)
{
    const float *r = x0, *v = x0 + 3;
    float r0 = sqrtf(r[0] * r[0] + r[1] * r[1] + r[2] * r[2]);
    float v2 = v[0] * v[0] + v[1] * v[1] + v[2] * v[2];
    float rv = r[0] * v[0] + r[1] * v[1] + r[2] * v[2];
    float alpha = 2.0f / r0 - v2 / mu;
    float f, g, fd, gd, r1v[3];
    if (!(r0 > 0.0f) || !isfinite(alpha) || alpha == 0.0f) return 1;
    if (alpha > 0.0f) {
        float a = 1.0f / alpha, n = sqrtf(mu * alpha * alpha * alpha);
        float ec = 1.0f - r0 * alpha, es = rv / sqrtf(mu * a);
        float e = hypotf(ec, es), E0 = atan2f(es, ec);
        float P = 6.28318531f / n;
        float dtr = fmaf(-nearbyintf(dt / P), P, dt);
        float M1 = E0 - es + n * dtr;
        float E = e > 0.8f ? M1 + (M1 >= 0.0f ? 0.5f : -0.5f)
                           : M1 + e * sinf(M1);
        for (int it = 0; it < 50; it++) {
            float dE = (E - e * sinf(E) - M1) / (1.0f - e * cosf(E));
            E -= dE;
            if (fabsf(dE) < 1e-7f * (1.0f + fabsf(E))) break;
        }
        float dE = E - E0;
        f = 1.0f - a / r0 * (1.0f - cosf(dE));
        g = dtr - (dE - sinf(dE)) / n;
        for (int i = 0; i < 3; i++) r1v[i] = f * r[i] + g * v[i];
        float r1 = sqrtf(r1v[0] * r1v[0] + r1v[1] * r1v[1] + r1v[2] * r1v[2]);
        fd = -sqrtf(mu * a) * sinf(dE) / (r1 * r0);
        gd = 1.0f - a / r1 * (1.0f - cosf(dE));
    } else {
        float a = 1.0f / alpha, n = sqrtf(-mu * alpha * alpha * alpha);
        float ech = 1.0f - r0 * alpha, esh = rv / sqrtf(-mu * a);
        float e = sqrtf(ech * ech - esh * esh);
        float H0 = asinhf(esh / e);
        float M1 = e * sinhf(H0) - H0 + n * dt;
        float H = asinhf(M1 / e);
        for (int it = 0; it < 50; it++) {
            float dH = (e * sinhf(H) - H - M1) / (e * coshf(H) - 1.0f);
            H -= dH;
            if (fabsf(dH) < 1e-7f * (1.0f + fabsf(H))) break;
        }
        float dH = H - H0;
        f = 1.0f - a / r0 * (1.0f - coshf(dH));
        g = dt - (sinhf(dH) - dH) / n;
        for (int i = 0; i < 3; i++) r1v[i] = f * r[i] + g * v[i];
        float r1 = sqrtf(r1v[0] * r1v[0] + r1v[1] * r1v[1] + r1v[2] * r1v[2]);
        fd = -sqrtf(-mu * a) * sinhf(dH) / (r1 * r0);
        gd = 1.0f - a / r1 * (1.0f - coshf(dH));
    }
    for (int i = 0; i < 3; i++) {
        x1[i] = r1v[i];
        x1[i + 3] = fd * r[i] + gd * v[i];
    }
    return isfinite(x1[0] + x1[1] + x1[2] + x1[3] + x1[4] + x1[5]) ? 0 : 1;
}

static void av_zonal_accel_f(const float *r, float mu, float re, float j2,
                             float j3, float j4, float *a)
{
    float rr = r[0] * r[0] + r[1] * r[1] + r[2] * r[2];
    float rn = sqrtf(rr), ir = 1.0f / rn, m = mu / rr;
    float u = r[2] * ir, u2 = u * u, q = re * ir, q2 = q * q;
    float p2 = 1.5f * u2 - 0.5f, dp2 = 3.0f * u;
    float p3 = u * (2.5f * u2 - 1.5f), dp3 = 7.5f * u2 - 1.5f;
    float p4 = (4.375f * u2 - 3.75f) * u2 + 0.375f;
    float dp4 = u * (17.5f * u2 - 7.5f);
    float t2 = j2 * q2, t3 = j3 * q2 * q, t4 = j4 * q2 * q2;
    float A = t2 * (3.0f * p2 + u * dp2) + t3 * (4.0f * p3 + u * dp3) +
              t4 * (5.0f * p4 + u * dp4);
    float B = t2 * dp2 + t3 * dp3 + t4 * dp4;
    for (int i = 0; i < 3; i++) a[i] = (-m + m * A) * r[i] * ir;
    a[2] -= m * B;
}

static void av_prop_f(const float *x0, uint32_t steps, float dt, float mu,
                      float re, float j2, float j3, float j4, float *x1)
{
    const float w1 = 1.35120719f, w0 = -1.70241438f;
    const float c[4] = {0.5f * w1 * dt, 0.5f * (w0 + w1) * dt,
                        0.5f * (w0 + w1) * dt, 0.5f * w1 * dt};
    const float d[3] = {w1 * dt, w0 * dt, w1 * dt};
    float x[6];
    memcpy(x, x0, sizeof x);
    for (uint32_t s = 0u; s < steps; s++) {
        for (int k = 0; k < 4; k++) {
            for (int i = 0; i < 3; i++) x[i] += c[k] * x[i + 3];
            if (k == 3) break;
            float a[3];
            av_zonal_accel_f(x, mu, re, j2, j3, j4, a);
            for (int i = 0; i < 3; i++) x[i + 3] += d[k] * a[i];
        }
    }
    memcpy(x1, x, sizeof x);
}

static float av_hyp2f1b_f(float x)
{
    float s = 1.0f, c = 1.0f;
    for (int j = 0; j < 100; j++) {
        c = c * (3.0f + (float)j) * (1.0f + (float)j) / (2.5f + (float)j) * x /
            ((float)j + 1.0f);
        s += c;
        if (fabsf(c) < 1e-8f) break;
    }
    return s;
}

static float av_x2tof_f(float x, float lam)
{
    float dist = fabsf(x - 1.0f);
    if (dist < 0.2f && dist > 0.01f) {
        float a = 1.0f / (1.0f - x * x);
        if (a > 0.0f) {
            float al = 2.0f * acosf(x), be = 2.0f * asinf(sqrtf(lam * lam / a));
            if (lam < 0.0f) be = -be;
            return a * sqrtf(a) * ((al - sinf(al)) - (be - sinf(be))) * 0.5f;
        }
        float al = 2.0f * acoshf(x), be = 2.0f * asinhf(sqrtf(-lam * lam / a));
        if (lam < 0.0f) be = -be;
        return -a * sqrtf(-a) * ((be - sinhf(be)) - (al - sinhf(al))) * 0.5f;
    }
    float K = lam * lam, E = x * x - 1.0f, rho = fabsf(E);
    float z = sqrtf(1.0f + K * E);
    if (dist < 0.01f) {
        float eta = z - lam * x;
        float sh = 0.5f * (1.0f - lam - x * eta);
        float Q = 4.0f / 3.0f * av_hyp2f1b_f(sh);
        return (eta * eta * eta * Q + 4.0f * lam * eta) * 0.5f;
    }
    float y = sqrtf(rho), gg = x * z - lam * E, d;
    if (E < 0.0f) d = acosf(fmaxf(-1.0f, fminf(1.0f, gg)));
    else d = logf(y * (z - lam * x) + gg);
    return (x - lam * z - d / y) / E;
}

static void cross3f(const float *a, const float *b, float *c)
{
    c[0] = a[1] * b[2] - a[2] * b[1];
    c[1] = a[2] * b[0] - a[0] * b[2];
    c[2] = a[0] * b[1] - a[1] * b[0];
}

static float norm3f(const float *a)
{
    return sqrtf(a[0] * a[0] + a[1] * a[1] + a[2] * a[2]);
}

static int av_lambert_f(const float *r1, const float *r2, float tof, float mu,
                        float *v1, float *v2)
{
    float c3[3] = {r2[0] - r1[0], r2[1] - r1[1], r2[2] - r1[2]};
    float c = norm3f(c3), R1 = norm3f(r1), R2 = norm3f(r2);
    float s = 0.5f * (c + R1 + R2);
    float ir1[3], ir2[3], ih[3], it1[3], it2[3];
    for (int i = 0; i < 3; i++) {
        ir1[i] = r1[i] / R1;
        ir2[i] = r2[i] / R2;
    }
    cross3f(ir1, ir2, ih);
    float hn = norm3f(ih);
    if (!(hn > 0.0f) || !(tof > 0.0f)) return 1;
    for (int i = 0; i < 3; i++) ih[i] /= hn;
    float lam = sqrtf(fmaxf(0.0f, 1.0f - c / s));
    if (ih[2] < 0.0f) {
        lam = -lam;
        cross3f(ir1, ih, it1);
        cross3f(ir2, ih, it2);
    } else {
        cross3f(ih, ir1, it1);
        cross3f(ih, ir2, it2);
    }
    float n1 = norm3f(it1), n2 = norm3f(it2);
    for (int i = 0; i < 3; i++) {
        it1[i] /= n1;
        it2[i] /= n2;
    }
    float T = sqrtf(2.0f * mu / (s * s * s)) * tof;
    float l2 = lam * lam, l3 = l2 * lam;
    float T00 = acosf(lam) + lam * sqrtf(1.0f - l2);
    float T1 = 2.0f / 3.0f * (1.0f - l3);
    float x;
    if (T >= T00) x = -(T - T00) / (T - T00 + 4.0f);
    else if (T <= T1) x = T1 * (T1 - T) / (0.4f * (1.0f - l2 * l3) * T) + 1.0f;
    else x = powf(T / T00, 0.693147181f / logf(T1 / T00)) - 1.0f;
    for (int it = 0; it < 15; it++) {
        float tf = av_x2tof_f(x, lam);
        float umx2 = 1.0f - x * x, y = sqrtf(1.0f - l2 * umx2);
        float y2 = y * y, y3 = y2 * y;
        float DT = (3.0f * tf * x - 2.0f + 2.0f * l3 * x / y) / umx2;
        float DDT =
            (3.0f * tf + 5.0f * x * DT + 2.0f * (1.0f - l2) * l3 / y3) / umx2;
        float DDDT = (7.0f * x * DDT + 8.0f * DT -
                      6.0f * (1.0f - l2) * l2 * l3 * x / (y3 * y2)) /
                     umx2;
        float delta = tf - T, DT2 = DT * DT;
        float xn = x - delta * (DT2 - delta * DDT * 0.5f) /
                           (DT * (DT2 - delta * DDT) +
                            DDDT * delta * delta / 6.0f);
        float err = fabsf(x - xn);
        x = xn;
        if (!isfinite(x)) return 1;
        if (err < 1e-6f) break;
    }
    float gam = sqrtf(mu * s * 0.5f), rho = (R1 - R2) / c;
    float sig = sqrtf(fmaxf(0.0f, 1.0f - rho * rho));
    float y = sqrtf(1.0f - l2 + l2 * x * x);
    float vr1 = gam * ((lam * y - x) - rho * (lam * y + x)) / R1;
    float vr2 = -gam * ((lam * y - x) + rho * (lam * y + x)) / R2;
    float vt = gam * sig * (y + lam * x);
    for (int i = 0; i < 3; i++) {
        v1[i] = vr1 * ir1[i] + vt / R1 * it1[i];
        v2[i] = vr2 * ir2[i] + vt / R2 * it2[i];
    }
    return 0;
}

// Foster collision probability (64-point Gauss-Legendre of the radial
// integral of the scaled Bessel I0) for the reference's check of ours.
static double av_gl_x[64], av_gl_w[64];

static void av_build_gl64(void)
{
    for (int i = 0; i < 32; i++) {
        double x = cos(M_PI * (i + 0.75) / 64.5), dp = 1.0;
        for (int it = 0; it < 100; it++) {
            double p0 = 1.0, p1 = x;
            for (int k = 2; k <= 64; k++) {
                double p2 = ((2.0 * k - 1.0) * x * p1 - (k - 1.0) * p0) / k;
                p0 = p1;
                p1 = p2;
            }
            dp = 64.0 * (x * p1 - p0) / (x * x - 1.0);
            double dx = p1 / dp;
            x -= dx;
            if (fabs(dx) < 1e-16) break;
        }
        double w = 2.0 / ((1.0 - x * x) * dp * dp);
        av_gl_x[i] = -x;
        av_gl_w[i] = w;
        av_gl_x[63 - i] = x;
        av_gl_w[63 - i] = w;
    }
}

static double av_i0e(double x)
{
    if (x < 30.0) {
        double q = 0.25 * x * x, t = 1.0, s = 1.0;
        for (int k = 1; k < 200; k++) {
            t *= q / ((double)k * (double)k);
            s += t;
            if (t < 1e-17 * s) break;
        }
        return s * exp(-x);
    }
    double ix = 1.0 / x, t = 1.0, s = 1.0;
    for (int k = 1; k <= 20; k++) {
        double a = 2.0 * k - 1.0;
        t *= a * a / (8.0 * k) * ix;
        s += t;
    }
    return s / sqrt(2.0 * M_PI * x);
}

static double av_pc(double d, double R, double sg)
{
    if (!(R > 0.0)) return 0.0;
    double c = fmin(d, R);
    double reach = sqrt((d - c) * (d - c) + 100.0 * sg * sg);
    double lo = fmax(0.0, d - reach), hi = fmin(R, d + 10.0 * sg);
    if (!(hi > lo)) return 0.0;
    double half = 0.5 * (hi - lo), mid = 0.5 * (hi + lo), is2 = 1.0 / (sg * sg);
    double acc = 0.0;
    for (int i = 0; i < 64; i++) {
        double rho = mid + half * av_gl_x[i];
        double e2 = (rho - c) * (rho + c - 2.0 * d);
        acc += av_gl_w[i] * rho * exp(-0.5 * e2 * is2) * av_i0e(rho * d * is2);
    }
    return fmin(1.0, exp(-0.5 * (d - c) * (d - c) * is2) * acc * half * is2);
}

// Smallest |p(s)| over s in [0, 1] of the cubic Hermite relative motion:
// nine samples, then Newton on d|p|^2/ds from the best one.
static double av_hermite_min(const double *p0, const double *v0,
                             const double *p1, const double *v1, double dtk,
                             double *s_out, double *speed)
{
    double A[3], B[3], C[3], D[3];
    for (int q = 0; q < 3; q++) {
        A[q] = p0[q];
        B[q] = dtk * v0[q];
        C[q] = 3.0 * (p1[q] - p0[q]) - dtk * (2.0 * v0[q] + v1[q]);
        D[q] = 2.0 * (p0[q] - p1[q]) + dtk * (v0[q] + v1[q]);
    }
    double bs = 0.0, bf = INFINITY;
    for (int i = 0; i <= 8; i++) {
        double s = 0.125 * i, f = 0.0;
        for (int q = 0; q < 3; q++) {
            double p = A[q] + s * (B[q] + s * (C[q] + s * D[q]));
            f += p * p;
        }
        if (f < bf) {
            bf = f;
            bs = s;
        }
    }
    double s = bs;
    for (int it = 0; it < 12; it++) {
        double g = 0.0, gp = 0.0;
        for (int q = 0; q < 3; q++) {
            double p = A[q] + s * (B[q] + s * (C[q] + s * D[q]));
            double dp = B[q] + s * (2.0 * C[q] + 3.0 * s * D[q]);
            g += p * dp;
            gp += dp * dp + p * (2.0 * C[q] + 6.0 * s * D[q]);
        }
        if (!(gp > 0.0)) break;
        double sn = fmin(1.0, fmax(0.0, s - g / gp));
        double ds = fabs(sn - s);
        s = sn;
        if (ds < 1e-13) break;
    }
    double f = 0.0;
    for (int q = 0; q < 3; q++) {
        double p = A[q] + s * (B[q] + s * (C[q] + s * D[q]));
        f += p * p;
    }
    if (!(f <= bf)) {
        s = bs;
        f = bf;
    }
    double sp = 0.0;
    for (int q = 0; q < 3; q++) {
        double dp = B[q] + s * (2.0 * C[q] + 3.0 * s * D[q]);
        sp += dp * dp;
    }
    *s_out = s;
    *speed = sqrt(sp) / dtk;
    return sqrt(f);
}

// Station frame and the four measurements of state x at time t.
static void av_measure(const double *x, const float *st, double t,
                       double *m)
{
    double th = AV_THETA0 + AV_OMEGA * t, c = cos(th), s = sin(th);
    double rs[3] = {c * st[0] - s * st[1], s * st[0] + c * st[1], st[2]};
    double vs[3] = {-AV_OMEGA * rs[1], AV_OMEGA * rs[0], 0.0};
    double rn = norm3(rs), up[3] = {rs[0] / rn, rs[1] / rn, rs[2] / rn};
    double h = hypot(up[0], up[1]);
    double ea[3] = {-up[1] / h, up[0] / h, 0.0}, no[3];
    cross3(up, ea, no);
    double rho[3], w[3];
    for (int i = 0; i < 3; i++) {
        rho[i] = x[i] - rs[i];
        w[i] = x[i + 3] - vs[i];
    }
    double rl = norm3(rho);
    double pe = dot3(rho, ea), pn = dot3(rho, no), pu = dot3(rho, up);
    m[0] = rl;
    m[1] = dot3(rho, w) / rl;
    m[2] = atan2(pe, pn);
    m[3] = atan2(pu, hypot(pe, pn));
}

static int av_chol6_inv(const double *N, double *P)
{
    double L[36] = {0};
    for (int i = 0; i < 6; i++) {
        for (int j = 0; j <= i; j++) {
            double s = N[i * 6 + j];
            for (int k = 0; k < j; k++) s -= L[i * 6 + k] * L[j * 6 + k];
            if (i == j) {
                if (!(s > 0.0)) return 1;
                L[i * 6 + i] = sqrt(s);
            } else {
                L[i * 6 + j] = s / L[j * 6 + j];
            }
        }
    }
    for (int col = 0; col < 6; col++) {
        double y[6], x[6];
        for (int i = 0; i < 6; i++) {
            double s = i == col ? 1.0 : 0.0;
            for (int k = 0; k < i; k++) s -= L[i * 6 + k] * y[k];
            y[i] = s / L[i * 6 + i];
        }
        for (int i = 5; i >= 0; i--) {
            double s = y[i];
            for (int k = i + 1; k < 6; k++) s -= L[k * 6 + i] * x[k];
            x[i] = s / L[i * 6 + i];
        }
        for (int i = 0; i < 6; i++) P[i * 6 + col] = x[i];
    }
    return 0;
}

// Universal-variable two-body state and its 6x6 transition matrix (the
// baseline's analytic Jacobian): chi by Newton, gradients of f, g, fdot, gdot
// through the implicit chi(r0, v0).
static void av_stumpff(double z, double *c)
{
    if (fabs(z) < 1.0) {
        double t[4] = {0.5, 1.0 / 6.0, 1.0 / 24.0, 1.0 / 120.0};
        for (int i = 0; i < 4; i++) {
            double term = t[i], sum = term;
            for (int k = 1; k < 12; k++) {
                term *= -z / ((2.0 * k + 2.0 + i) * (2.0 * k + 1.0 + i));
                sum += term;
            }
            c[i] = sum;
        }
        return;
    }
    if (z > 0.0) {
        double q = sqrt(z);
        c[0] = (1.0 - cos(q)) / z;
        c[1] = (q - sin(q)) / (z * q);
    } else {
        double q = sqrt(-z);
        c[0] = (cosh(q) - 1.0) / (-z);
        c[1] = (sinh(q) - q) / (-z * q);
    }
    c[2] = (0.5 - c[0]) / z;
    c[3] = (1.0 / 6.0 - c[1]) / z;
}

static int av_uv_stm(const double *x0, double dt, double mu, double *y,
                     double *phi)
{
    const double *rv0 = x0, *vv0 = x0 + 3;
    const double r0 = norm3(rv0), sqmu = sqrt(mu);
    const double sig0 = dot3(rv0, vv0) / sqmu;
    const double al = 2.0 / r0 - dot3(vv0, vv0) / mu;
    if (!(r0 > 0.0) || !isfinite(al)) return 1;
    double chi = al > 0.0 ? sqmu * al * dt : sqmu * dt / r0, c[4];
    double u0 = 1.0, u1 = 0.0, u2 = 0.0, u3 = 0.0, r = r0;
    int conv = 0;
    for (int it = 0; it < 60 && !conv; it++) {
        av_stumpff(al * chi * chi, c);
        u2 = chi * chi * c[0];
        u3 = chi * chi * chi * c[1];
        u1 = chi - al * u3;
        u0 = 1.0 - al * u2;
        r = r0 * u0 + sig0 * u1 + u2;
        double F = r0 * u1 + sig0 * u2 + u3 - sqmu * dt;
        double d = F / r;
        chi -= d;
        if (!isfinite(chi)) return 1;
        conv = fabs(d) <= 1e-13 * (1.0 + fabs(chi));
    }
    if (!conv) return 1;
    av_stumpff(al * chi * chi, c);
    const double x2 = chi * chi;
    u2 = x2 * c[0];
    u3 = x2 * chi * c[1];
    const double u4 = x2 * x2 * c[2], u5 = x2 * x2 * chi * c[3];
    u1 = chi - al * u3;
    u0 = 1.0 - al * u2;
    r = r0 * u0 + sig0 * u1 + u2;
    if (!(r > 0.0)) return 1;
    const double f = 1.0 - u2 / r0, g = (r0 * u1 + sig0 * u2) / sqmu;
    const double fd = -sqmu * u1 / (r * r0), gd = 1.0 - u2 / r;
    const double du1a = 0.5 * (u3 - chi * u2);
    const double du2a = 0.5 * (2.0 * u4 - chi * u3);
    const double du3a = 0.5 * (3.0 * u5 - chi * u4);
    const double ka = r0 * du1a + sig0 * du2a + du3a;
    double g_r0[6], g_sig[6], g_al[6];
    for (int i = 0; i < 3; i++) {
        g_r0[i] = rv0[i] / r0;
        g_r0[i + 3] = 0.0;
        g_sig[i] = vv0[i] / sqmu;
        g_sig[i + 3] = rv0[i] / sqmu;
        g_al[i] = -2.0 * rv0[i] / (r0 * r0 * r0);
        g_al[i + 3] = -2.0 * vv0[i] / mu;
    }
    double gf[6], gg[6], gfd[6], ggd[6];
    for (int j = 0; j < 6; j++) {
        double gchi = -(u1 * g_r0[j] + u2 * g_sig[j] + ka * g_al[j]) / r;
        double gu1 = u0 * gchi + du1a * g_al[j];
        double gu2 = u1 * gchi + du2a * g_al[j];
        double gr = g_r0[j] + u1 * g_sig[j] + sig0 * gu1 +
                    (1.0 - al * r0) * gu2 - u2 * (r0 * g_al[j] + al * g_r0[j]);
        gf[j] = -gu2 / r0 + u2 / (r0 * r0) * g_r0[j];
        gg[j] = (u1 * g_r0[j] + r0 * gu1 + u2 * g_sig[j] + sig0 * gu2) / sqmu;
        gfd[j] = -sqmu / (r * r0) * gu1 - fd * (gr / r + g_r0[j] / r0);
        ggd[j] = -gu2 / r + u2 / (r * r) * gr;
    }
    for (int i = 0; i < 3; i++) {
        y[i] = f * rv0[i] + g * vv0[i];
        y[i + 3] = fd * rv0[i] + gd * vv0[i];
        for (int j = 0; j < 6; j++) {
            double br = j < 3 ? (j == i ? f : 0.0) : (j - 3 == i ? g : 0.0);
            double bv = j < 3 ? (j == i ? fd : 0.0) : (j - 3 == i ? gd : 0.0);
            phi[i * 6 + j] = br + rv0[i] * gf[j] + vv0[i] * gg[j];
            phi[(i + 3) * 6 + j] = bv + rv0[i] * gfd[j] + vv0[i] * ggd[j];
        }
    }
    return isfinite(y[0] + y[1] + y[2] + y[3] + y[4] + y[5]) ? 0 : 1;
}

// Weighted residuals and their Jacobian at x: central differences of the
// whole two-body solution for the reference, or for the baseline the
// analytic transition matrix times central differences of the measurement.
static double av_od_normal(const double *x, const float *obs, uint32_t n_obs,
                           const float *stations, const double *sig,
                           int analytic, double *N, double *b)
{
    const double hs[6] = {1e-3, 1e-3, 1e-3, 1e-6, 1e-6, 1e-6};
    double cost = 0.0;
    memset(N, 0, 36u * sizeof(double));
    memset(b, 0, 6u * sizeof(double));
    for (uint32_t k = 0u; k < n_obs; k++) {
        const float *ob = obs + (size_t)k * 6u;
        const float *st = stations + (size_t)(uint32_t)ob[1] * 3u;
        double t = (double)ob[0], y[6], m[4], J[4][6];
        if (analytic) {
            double phi[36], H[4][6];
            if (av_uv_stm(x, t, AV_MU, y, phi)) return INFINITY;
            av_measure(y, st, t, m);
            for (int j = 0; j < 6; j++) {
                double yp[6], ym[6], mp[4], mm[4];
                memcpy(yp, y, sizeof yp);
                memcpy(ym, y, sizeof ym);
                yp[j] += hs[j];
                ym[j] -= hs[j];
                av_measure(yp, st, t, mp);
                av_measure(ym, st, t, mm);
                for (int q = 0; q < 4; q++) {
                    double dm = mp[q] - mm[q];
                    if (q == 2) dm -= 2.0 * M_PI * nearbyint(dm / (2.0 * M_PI));
                    H[q][j] = dm / (2.0 * hs[j]) / sig[q];
                }
            }
            for (int q = 0; q < 4; q++) {
                for (int j = 0; j < 6; j++) {
                    double acc = 0.0;
                    for (int i = 0; i < 6; i++) acc += H[q][i] * phi[i * 6 + j];
                    J[q][j] = acc;
                }
            }
        } else {
            if (av_kepler_d(x, t, AV_MU, y)) return INFINITY;
            av_measure(y, st, t, m);
            for (int j = 0; j < 6; j++) {
                double xp[6], xm[6], yp[6], ym[6], mp[4], mm[4];
                memcpy(xp, x, sizeof xp);
                memcpy(xm, x, sizeof xm);
                xp[j] += hs[j];
                xm[j] -= hs[j];
                if (av_kepler_d(xp, t, AV_MU, yp) ||
                    av_kepler_d(xm, t, AV_MU, ym)) {
                    return INFINITY;
                }
                av_measure(yp, st, t, mp);
                av_measure(ym, st, t, mm);
                for (int q = 0; q < 4; q++) {
                    double dm = mp[q] - mm[q];
                    if (q == 2) dm -= 2.0 * M_PI * nearbyint(dm / (2.0 * M_PI));
                    J[q][j] = dm / (2.0 * hs[j]) / sig[q];
                }
            }
        }
        for (int q = 0; q < 4; q++) {
            double res = (double)ob[2 + q] - m[q];
            if (q == 2) res -= 2.0 * M_PI * nearbyint(res / (2.0 * M_PI));
            res /= sig[q];
            cost += res * res;
            for (int p = 0; p < 6; p++) {
                b[p] += J[q][p] * res;
                for (int r = 0; r < 6; r++) N[p * 6 + r] += J[q][p] * J[q][r];
            }
        }
    }
    return cost;
}

// Levenberg-Marquardt for one epoch state; returns the covariance at the end.
static int av_od_d(const float *guess, const float *obs, uint32_t n_obs,
                   const float *stations, const double *sig, int analytic,
                   double *x_out, double *cov)
{
    double x[6], N[36], b[6];
    for (int i = 0; i < 6; i++) x[i] = (double)guess[i];
    double cost = av_od_normal(x, obs, n_obs, stations, sig, analytic, N, b);
    if (!isfinite(cost)) return 1;
    double lam = 1e-3;
    for (uint32_t it = 0u; it < AV_OD_ITERS; it++) {
        double A[36], P[36], dx[6];
        memcpy(A, N, sizeof A);
        for (int i = 0; i < 6; i++) A[i * 7] += lam * N[i * 7];
        if (av_chol6_inv(A, P)) {
            lam *= 10.0;
            continue;
        }
        for (int i = 0; i < 6; i++) {
            dx[i] = 0.0;
            for (int j = 0; j < 6; j++) dx[i] += P[i * 6 + j] * b[j];
        }
        double xn[6], Nn[36], bn[6];
        for (int i = 0; i < 6; i++) xn[i] = x[i] + dx[i];
        double cn =
            av_od_normal(xn, obs, n_obs, stations, sig, analytic, Nn, bn);
        if (isfinite(cn) && cn < cost) {
            double drop = cost - cn;
            memcpy(x, xn, sizeof x);
            memcpy(N, Nn, sizeof N);
            memcpy(b, bn, sizeof b);
            cost = cn;
            lam = fmax(lam * 0.1, 1e-12);
            if (drop <= 1e-10 * (cost + drop)) break;
        } else if (isfinite(cn) && cn <= cost * (1.0 + 1e-12)) {
            break;
        } else {
            lam *= 10.0;
            if (lam > 1e12) break;
        }
    }
    memcpy(x_out, x, sizeof x);
    return av_chol6_inv(N, cov);
}

// ---------------------------------------------------------------------------
// MPSGraph steps and candidates (L1/L0/exL1/exL0 + .ev, no forLoop)
// ---------------------------------------------------------------------------

@interface BMVsAstroStep : NSObject
@property(nonatomic, strong) MPSGraph *graph;
@property(nonatomic, strong) MPSGraphExecutable *exec;
@property(nonatomic, strong) MPSGraphExecutionDescriptor *execDesc;
@property(nonatomic, strong)
    NSDictionary<MPSGraphTensor *, MPSGraphTensorData *> *feeds;
@property(nonatomic, strong)
    NSDictionary<MPSGraphTensor *, MPSGraphTensorData *> *res;
@property(nonatomic, strong) NSArray<MPSGraphTensorData *> *execIn;
@property(nonatomic, strong) NSArray<MPSGraphTensorData *> *execOut;
@end

@implementation BMVsAstroStep
@end

@interface BMVsAstroCand : NSObject
@property(nonatomic, copy) NSString *name;
@property(nonatomic) av_cand_kind kind;
@property(nonatomic) int useEvent;
@property(nonatomic, strong) NSArray<BMVsAstroStep *> *steps;
@end

@implementation BMVsAstroCand
@end

static BMVsAstroStep *compile_av_step(
    MPSGraph *g, NSDictionary<MPSGraphTensor *, MPSGraphTensorData *> *feeds,
    NSDictionary<MPSGraphTensor *, MPSGraphTensorData *> *res,
    MPSGraphOptimization opt, int use_exec)
{
    MPSGraphCompilationDescriptor *cd = [MPSGraphCompilationDescriptor new];
    cd.optimizationLevel = opt;
    BMVsAstroStep *s = [BMVsAstroStep new];
    s.graph = g;
    s.feeds = feeds;
    s.res = res;
    if (use_exec) {
        NSMutableDictionary<MPSGraphTensor *, MPSGraphShapedType *> *ft =
            [NSMutableDictionary new];
        for (MPSGraphTensor *k in feeds) {
            MPSGraphTensorData *td = feeds[k];
            ft[k] = [[MPSGraphShapedType alloc] initWithShape:td.shape
                                                     dataType:td.dataType];
        }
        MPSGraphDevice *gdev = [MPSGraphDevice deviceWithMTLDevice:g_av_dev];
        MPSGraphExecutable *exec = nil;
        @try {
            exec = [g compileWithDevice:gdev
                                  feeds:ft
                          targetTensors:res.allKeys
                       targetOperations:nil
                  compilationDescriptor:cd];
        } @catch (NSException *ex) {
            (void)ex;
            return nil;
        }
        if (exec == nil) return nil;
        NSMutableArray<MPSGraphTensorData *> *in_a = [NSMutableArray new];
        for (MPSGraphTensor *t in exec.feedTensors) {
            MPSGraphTensorData *d = feeds[t];
            if (d == nil) return nil;
            [in_a addObject:d];
        }
        NSMutableArray<MPSGraphTensorData *> *out_a = [NSMutableArray new];
        for (MPSGraphTensor *t in exec.targetTensors) {
            MPSGraphTensorData *d = res[t];
            if (d == nil) return nil;
            [out_a addObject:d];
        }
        s.exec = exec;
        s.execIn = in_a;
        s.execOut = out_a;
    } else {
        MPSGraphExecutionDescriptor *ed = [MPSGraphExecutionDescriptor new];
        ed.compilationDescriptor = cd;
        s.execDesc = ed;
    }
    return s;
}

static BMVsAstroStep *clone_av_step(
    BMVsAstroStep *tmpl,
    NSDictionary<MPSGraphTensor *, MPSGraphTensorData *> *feeds,
    NSDictionary<MPSGraphTensor *, MPSGraphTensorData *> *res)
{
    if (tmpl == nil) return nil;
    BMVsAstroStep *s = [BMVsAstroStep new];
    s.graph = tmpl.graph;
    s.exec = tmpl.exec;
    s.execDesc = tmpl.execDesc;
    s.feeds = feeds;
    s.res = res;
    if (tmpl.exec != nil) {
        NSMutableArray<MPSGraphTensorData *> *in_a = [NSMutableArray new];
        for (MPSGraphTensor *t in tmpl.exec.feedTensors) {
            MPSGraphTensorData *d = feeds[t];
            if (d == nil) return nil;
            [in_a addObject:d];
        }
        NSMutableArray<MPSGraphTensorData *> *out_a = [NSMutableArray new];
        for (MPSGraphTensor *t in tmpl.exec.targetTensors) {
            MPSGraphTensorData *d = res[t];
            if (d == nil) return nil;
            [out_a addObject:d];
        }
        s.execIn = in_a;
        s.execOut = out_a;
    }
    return s;
}

static void encode_av_step(MPSCommandBuffer *mcb, BMVsAstroStep *s)
{
    if (s.exec != nil) {
        [s.exec encodeToCommandBuffer:mcb
                          inputsArray:s.execIn
                         resultsArray:s.execOut
                  executionDescriptor:nil];
    } else {
        [s.graph encodeToCommandBuffer:mcb
                                 feeds:s.feeds
                      targetOperations:nil
                     resultsDictionary:s.res
                   executionDescriptor:s.execDesc];
    }
}

typedef MPSGraphTensor *GT;
#define G_ADD(a, b) [g additionWithPrimaryTensor:(a) secondaryTensor:(b) name:nil]
#define G_SUB(a, b) [g subtractionWithPrimaryTensor:(a) secondaryTensor:(b) name:nil]
#define G_MUL(a, b) \
    [g multiplicationWithPrimaryTensor:(a) secondaryTensor:(b) name:nil]
#define G_DIV(a, b) [g divisionWithPrimaryTensor:(a) secondaryTensor:(b) name:nil]
#define G_C(v) [g constantWithScalar:(double)(v) dataType:MPSDataTypeFloat32]
#define G_SQRT(a) [g squareRootWithTensor:(a) name:nil]
#define G_ABS(a) [g absoluteWithTensor:(a) name:nil]
#define G_NEG(a) [g negativeWithTensor:(a) name:nil]
#define G_SQ(a) [g squareWithTensor:(a) name:nil]
#define G_SIN(a) [g sinWithTensor:(a) name:nil]
#define G_COS(a) [g cosWithTensor:(a) name:nil]
#define G_SINH(a) [g sinhWithTensor:(a) name:nil]
#define G_COSH(a) [g coshWithTensor:(a) name:nil]
#define G_ACOS(a) [g acosWithTensor:(a) name:nil]
#define G_LOG(a) [g logarithmWithTensor:(a) name:nil]
#define G_POW(a, b) [g powerWithPrimaryTensor:(a) secondaryTensor:(b) name:nil]
#define G_SIGN(a) [g signWithTensor:(a) name:nil]
#define G_RINT(a) [g rintWithTensor:(a) name:nil]
#define G_MAX(a, b) [g maximumWithPrimaryTensor:(a) secondaryTensor:(b) name:nil]
#define G_MIN(a, b) [g minimumWithPrimaryTensor:(a) secondaryTensor:(b) name:nil]
#define G_GT(a, b) \
    [g greaterThanWithPrimaryTensor:(a) secondaryTensor:(b) name:nil]
#define G_GE(a, b)                                                             \
    [g greaterThanOrEqualToWithPrimaryTensor:(a) secondaryTensor:(b) name:nil]
#define G_LT(a, b) [g lessThanWithPrimaryTensor:(a) secondaryTensor:(b) name:nil]
#define G_AND(a, b) [g logicalANDWithPrimaryTensor:(a) secondaryTensor:(b) name:nil]
#define G_SEL(p, a, b)                                                         \
    [g selectWithPredicateTensor:(p) truePredicateTensor:(a)                   \
              falsePredicateTensor:(b) name:nil]

static GT g_dot3(MPSGraph *g, GT __strong const *a, GT __strong const *b)
{
    return G_ADD(G_ADD(G_MUL(a[0], b[0]), G_MUL(a[1], b[1])), G_MUL(a[2], b[2]));
}

// Stumpff c2(z), c3(z): series for |z| < 1, half-angle closed forms beyond.
static void g_stumpff(MPSGraph *g, GT z, GT __strong *c2, GT __strong *c3)
{
    static const double s2[7] = {1.0 / 2.0,        1.0 / 24.0,
                                 1.0 / 720.0,      1.0 / 40320.0,
                                 1.0 / 3628800.0,  1.0 / 479001600.0,
                                 1.0 / 87178291200.0};
    static const double s3[7] = {1.0 / 6.0,          1.0 / 120.0,
                                 1.0 / 5040.0,       1.0 / 362880.0,
                                 1.0 / 39916800.0,   1.0 / 6227020800.0,
                                 1.0 / 1307674368000.0};
    GT mz = G_NEG(z);
    GT a2 = G_C(s2[6]), a3 = G_C(s3[6]);
    for (int k = 5; k >= 0; k--) {
        a2 = G_ADD(G_C(s2[k]), G_MUL(mz, a2));
        a3 = G_ADD(G_C(s3[k]), G_MUL(mz, a3));
    }
    GT az = G_ABS(z), x = G_SQRT(az), hx = G_MUL(x, G_C(0.5));
    GT pos = G_GT(z, G_C(0.0));
    GT h2 = G_SEL(pos, G_SQ(G_SIN(hx)), G_SQ(G_SINH(hx)));
    GT b2 = G_DIV(G_MUL(h2, G_C(2.0)), az);
    GT h3 = G_SEL(pos, G_SUB(x, G_SIN(x)), G_SUB(G_SINH(x), x));
    GT b3 = G_DIV(h3, G_MUL(az, x));
    GT small = G_LT(az, G_C(1.0));
    *c2 = G_SEL(small, a2, b2);
    *c3 = G_SEL(small, a3, b3);
}

// Universal-variable Kepler with whole elliptic periods removed and a fixed
// number of Laguerre-Conway steps.
static void g_kepler(MPSGraph *g, GT __strong const *r,
                     GT __strong const *v, GT dt, double mu, int iters,
                     GT __strong *ro, GT __strong *vo)
{
    GT r0 = G_SQRT(g_dot3(g, r, r)), v2 = g_dot3(g, v, v);
    GT rv = g_dot3(g, r, v), sqmu = G_C(sqrt(mu));
    GT sig0 = G_DIV(rv, sqmu);
    GT alpha = G_SUB(G_DIV(G_C(2.0), r0), G_DIV(v2, G_C(mu)));
    GT ar = G_MUL(alpha, r0);
    GT ell = G_GT(ar, G_C(1e-6)), hyp = G_LT(ar, G_C(-1e-6));
    GT per = G_DIV(G_C(2.0 * M_PI),
                   G_MUL(sqmu, G_MUL(alpha, G_SQRT(G_ABS(alpha)))));
    GT kper = G_SEL(ell, G_RINT(G_DIV(dt, per)), G_C(0.0));
    GT dtr = G_SUB(dt, G_MUL(G_SEL(ell, kper, G_C(0.0)),
                             G_SEL(ell, per, G_C(0.0))));
    GT chi_e = G_MUL(G_MUL(sqmu, alpha), dtr);
    GT sg = G_SEL(G_GE(dtr, G_C(0.0)), G_C(1.0), G_C(-1.0));
    GT a = G_DIV(G_C(1.0), alpha);
    GT oma = G_SUB(G_C(1.0), ar);
    GT den = G_ADD(rv, G_MUL(G_MUL(sg, G_SQRT(G_ABS(G_MUL(G_C(mu), a)))), oma));
    GT arg = G_DIV(G_MUL(G_C(-2.0 * mu), G_MUL(alpha, dtr)), den);
    GT chi_p = G_DIV(G_MUL(sqmu, dtr), r0);
    GT chi_h = G_MUL(G_MUL(sg, G_SQRT(G_ABS(a))),
                     G_LOG(G_MAX(arg, G_C(1e-30))));
    // The logarithmic hyperbolic guess holds for long spans (arg > 1); the
    // linear one is better below that and whenever it is the smaller.
    chi_h = G_SEL([g logicalANDWithPrimaryTensor:G_GT(arg, G_C(1.0))
                                 secondaryTensor:G_LT(G_ABS(chi_h),
                                                      G_ABS(chi_p))
                                            name:nil],
                  chi_h, chi_p);
    GT chi = G_SEL(ell, chi_e, G_SEL(hyp, chi_h, chi_p));
    GT target = G_MUL(sqmu, dtr);
    for (int it = 0; it < iters; it++) {
        GT c2, c3, chi2 = G_SQ(chi);
        g_stumpff(g, G_MUL(alpha, chi2), &c2, &c3);
        GT u2 = G_MUL(chi2, c2), u3 = G_MUL(G_MUL(chi2, chi), c3);
        GT u1 = G_SUB(chi, G_MUL(alpha, u3));
        GT u0 = G_SUB(G_C(1.0), G_MUL(alpha, u2));
        GT F = G_SUB(G_ADD(G_ADD(G_MUL(r0, u1), G_MUL(sig0, u2)), u3), target);
        GT Fp = G_ADD(G_ADD(G_MUL(r0, u0), G_MUL(sig0, u1)), u2);
        GT Fpp = G_ADD(G_MUL(sig0, u0), G_MUL(oma, u1));
        GT disc = G_ABS(G_SUB(G_MUL(G_C(16.0), G_SQ(Fp)),
                              G_MUL(G_C(20.0), G_MUL(F, Fpp))));
        GT dn = G_ADD(Fp, G_MUL(G_SIGN(Fp), G_SQRT(disc)));
        chi = G_SUB(chi, G_DIV(G_MUL(G_C(5.0), F), dn));
    }
    GT c2, c3, chi2 = G_SQ(chi);
    g_stumpff(g, G_MUL(alpha, chi2), &c2, &c3);
    GT u2 = G_MUL(chi2, c2), u3 = G_MUL(G_MUL(chi2, chi), c3);
    GT u1 = G_SUB(chi, G_MUL(alpha, u3));
    GT u0 = G_SUB(G_C(1.0), G_MUL(alpha, u2));
    GT rr = G_ADD(G_ADD(G_MUL(r0, u0), G_MUL(sig0, u1)), u2);
    GT f = G_SUB(G_C(1.0), G_DIV(u2, r0));
    GT gg = G_DIV(G_ADD(G_MUL(r0, u1), G_MUL(sig0, u2)), sqmu);
    GT fd = G_NEG(G_DIV(G_MUL(sqmu, u1), G_MUL(rr, r0)));
    GT gd = G_SUB(G_C(1.0), G_DIV(u2, rr));
    for (int i = 0; i < 3; i++) {
        ro[i] = G_ADD(G_MUL(f, r[i]), G_MUL(gg, v[i]));
        vo[i] = G_ADD(G_MUL(fd, r[i]), G_MUL(gd, v[i]));
    }
}

static void g_split_state(MPSGraph *g, GT x, GT __strong *r,
                          GT __strong *v)
{
    for (int i = 0; i < 3; i++) {
        r[i] = [g sliceTensor:x dimension:1 start:i length:1 name:nil];
        v[i] = [g sliceTensor:x dimension:1 start:i + 3 length:1 name:nil];
    }
}

static GT g_join_state(MPSGraph *g, GT __strong const *r,
                       GT __strong const *v)
{
    return [g concatTensors:@[r[0], r[1], r[2], v[0], v[1], v[2]]
                  dimension:1
                       name:nil];
}

static void g_zonal_accel(MPSGraph *g, GT __strong const *r, double mu,
                          double re, double j2, double j3, double j4,
                          GT __strong *a)
{
    GT rr = g_dot3(g, r, r), ir = [g reciprocalWithTensor:G_SQRT(rr) name:nil];
    GT m = G_DIV(G_C(mu), rr);
    GT u = G_MUL(r[2], ir), u2 = G_SQ(u);
    GT q = G_MUL(G_C(re), ir), q2 = G_SQ(q);
    GT p2 = G_SUB(G_MUL(G_C(1.5), u2), G_C(0.5)), dp2 = G_MUL(G_C(3.0), u);
    GT p3 = G_MUL(u, G_SUB(G_MUL(G_C(2.5), u2), G_C(1.5)));
    GT dp3 = G_SUB(G_MUL(G_C(7.5), u2), G_C(1.5));
    GT p4 = G_ADD(G_MUL(G_SUB(G_MUL(G_C(4.375), u2), G_C(3.75)), u2),
                  G_C(0.375));
    GT dp4 = G_MUL(u, G_SUB(G_MUL(G_C(17.5), u2), G_C(7.5)));
    GT t2 = G_MUL(G_C(j2), q2), t3 = G_MUL(G_C(j3), G_MUL(q2, q));
    GT t4 = G_MUL(G_C(j4), G_SQ(q2));
    GT A = G_ADD(G_ADD(G_MUL(t2, G_ADD(G_MUL(G_C(3.0), p2), G_MUL(u, dp2))),
                       G_MUL(t3, G_ADD(G_MUL(G_C(4.0), p3), G_MUL(u, dp3)))),
                 G_MUL(t4, G_ADD(G_MUL(G_C(5.0), p4), G_MUL(u, dp4))));
    GT B = G_ADD(G_ADD(G_MUL(t2, dp2), G_MUL(t3, dp3)), G_MUL(t4, dp4));
    GT k = G_MUL(G_MUL(G_SUB(A, G_C(1.0)), m), ir);
    for (int i = 0; i < 3; i++) a[i] = G_MUL(k, r[i]);
    a[2] = G_SUB(a[2], G_MUL(m, B));
}

// Izzo's Lancaster-form time of flight and its first three derivatives.
static void g_x2tof(MPSGraph *g, GT x, GT lam, GT __strong *T,
                    GT __strong *DT, GT __strong *DDT, GT __strong *DDDT)
{
    GT l2 = G_SQ(lam), l3 = G_MUL(l2, lam);
    GT E = G_MUL(G_SUB(x, G_C(1.0)), G_ADD(x, G_C(1.0)));
    GT z = G_SQRT(G_ADD(G_C(1.0), G_MUL(l2, E)));
    GT y = G_SQRT(G_ABS(E));
    GT gg = G_SUB(G_MUL(x, z), G_MUL(lam, E));
    GT de = G_ACOS([g clampWithTensor:gg
                       minValueTensor:G_C(-1.0)
                       maxValueTensor:G_C(1.0)
                                 name:nil]);
    GT dh = G_LOG(G_MAX(G_ADD(G_MUL(y, G_SUB(z, G_MUL(lam, x))), gg),
                        G_C(1e-30)));
    GT d = G_SEL(G_LT(E, G_C(0.0)), de, dh);
    *T = G_DIV(G_SUB(G_SUB(x, G_MUL(lam, z)), G_DIV(d, y)), E);
    GT umx2 = G_NEG(E), yy = z;
    GT y2 = G_SQ(yy), y3 = G_MUL(y2, yy);
    GT oml2 = G_SUB(G_C(1.0), l2);
    *DT = G_DIV(G_ADD(G_SUB(G_MUL(G_MUL(G_C(3.0), *T), x), G_C(2.0)),
                      G_DIV(G_MUL(G_MUL(G_C(2.0), l3), x), yy)),
                umx2);
    *DDT = G_DIV(G_ADD(G_ADD(G_MUL(G_C(3.0), *T), G_MUL(G_MUL(G_C(5.0), x), *DT)),
                       G_DIV(G_MUL(G_MUL(G_C(2.0), oml2), l3), y3)),
                 umx2);
    *DDDT = G_DIV(
        G_SUB(G_ADD(G_MUL(G_MUL(G_C(7.0), x), *DDT), G_MUL(G_C(8.0), *DT)),
              G_DIV(G_MUL(G_MUL(G_MUL(G_C(6.0), oml2), G_MUL(l2, l3)), x),
                    G_MUL(y3, y2))),
        umx2);
}

static void g_cross(MPSGraph *g, GT __strong const *a,
                    GT __strong const *b, GT __strong *c)
{
    c[0] = G_SUB(G_MUL(a[1], b[2]), G_MUL(a[2], b[1]));
    c[1] = G_SUB(G_MUL(a[2], b[0]), G_MUL(a[0], b[2]));
    c[2] = G_SUB(G_MUL(a[0], b[1]), G_MUL(a[1], b[0]));
}

// ---------------------------------------------------------------------------
// State
// ---------------------------------------------------------------------------

typedef struct av_state {
    av_case which;
    int corrupt;
    uint32_t calls;
    bm_gpu_astro *ctx;
    bm_astro_kepler_desc kd;
    bm_astro_propagate_desc pd;
    bm_astro_lambert_desc ld;
    bm_astro_conjunction_desc cd;
    bm_astro_od_desc od;
    uint32_t n;
    id<MTLBuffer> in[2][3];
    id<MTLBuffer> out[2][3];
    size_t in_bytes[3], out_bytes[3];
    int n_in, n_out;
    id<MTLBuffer> tmp[2];
    double *ref;
    size_t ref_n;
    double tol;
    // Conjunction reference events and the 10-core baseline's scratch.
    uint32_t *ref_count, *ref_index;
    double *ref_data;
    double *eph, *sph, *aps;
    NSMutableArray<BMVsAstroCand *> *cands;
    int base_idx;
} av_state;

static void av_release(void *ptr)
{
    av_state *st = (av_state *)ptr;
    if (st == NULL) return;
    bm_gpu_astro_free(st->ctx);
    for (int s = 0; s < 2; s++) {
        for (int i = 0; i < 3; i++) {
            st->in[s][i] = nil;
            st->out[s][i] = nil;
        }
        st->tmp[s] = nil;
    }
    free(st->ref);
    free(st->ref_count);
    free(st->ref_index);
    free(st->ref_data);
    free(st->eph);
    free(st->sph);
    free(st->aps);
    st->cands = nil;
    free(st);
}

static inline const float *in_f(const av_state *st, int side, int i)
{
    return (const float *)st->in[side][i].contents;
}

static inline float *out_f(const av_state *st, int side, int i)
{
    return (float *)st->out[side][i].contents;
}

// ---------------------------------------------------------------------------
// 10-core GCD baselines (zero malloc per call)
// ---------------------------------------------------------------------------

static void gcd_parts(uint32_t n, void (^body)(uint32_t lo, uint32_t hi))
{
    dispatch_apply(AV_GCD_PARTS,
                   dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0),
                   ^(size_t p) {
                       uint32_t lo = (uint32_t)((uint64_t)n * p / AV_GCD_PARTS);
                       uint32_t hi =
                           (uint32_t)((uint64_t)n * (p + 1u) / AV_GCD_PARTS);
                       body(lo, hi);
                   });
}

static void run_gcd_kepler(const av_state *st, int side, double *dref)
{
    const float *x = in_f(st, side, 0), *dt = in_f(st, side, 1);
    float *o = out_f(st, side, 0);
    gcd_parts(st->n, ^(uint32_t lo, uint32_t hi) {
        for (uint32_t i = lo; i < hi; i++) {
            double s[6], y[6];
            for (int k = 0; k < 6; k++) s[k] = (double)x[i * 6u + k];
            if (av_kepler_d(s, (double)dt[i], AV_MU, y)) {
                for (int k = 0; k < 6; k++) y[k] = NAN;
            }
            for (int k = 0; k < 6; k++) {
                if (dref != NULL) dref[i * 6u + k] = y[k];
                else o[i * 6u + k] = (float)y[k];
            }
        }
    });
}

static void run_gcd_prop(const av_state *st, int side, double *dref)
{
    const float *x = in_f(st, side, 0);
    float *o = out_f(st, side, 0);
    const bm_astro_propagate_desc *d = &st->pd;
    gcd_parts(st->n, ^(uint32_t lo, uint32_t hi) {
        for (uint32_t i = lo; i < hi; i++) {
            double s[6], y[6];
            for (int k = 0; k < 6; k++) s[k] = (double)x[i * 6u + k];
            av_prop_d(s, d->n_steps, (double)d->dt, (double)d->mu,
                      (double)d->r_eq, (double)d->j2, (double)d->j3,
                      (double)d->j4, y);
            for (int k = 0; k < 6; k++) {
                if (dref != NULL) dref[i * 6u + k] = y[k];
                else o[i * 6u + k] = (float)y[k];
            }
        }
    });
}

static void run_gcd_lambert(const av_state *st, int side, double *dref)
{
    const float *r1 = in_f(st, side, 0), *r2 = in_f(st, side, 1),
                *tof = in_f(st, side, 2);
    float *o1 = out_f(st, side, 0), *o2 = out_f(st, side, 1);
    const uint32_t n = st->n;
    gcd_parts(n, ^(uint32_t lo, uint32_t hi) {
        for (uint32_t i = lo; i < hi; i++) {
            double a[3], b[3], v1[3], v2[3];
            for (int k = 0; k < 3; k++) {
                a[k] = (double)r1[i * 3u + k];
                b[k] = (double)r2[i * 3u + k];
            }
            if (av_lambert_d(a, b, (double)tof[i], AV_MU, v1, v2)) {
                for (int k = 0; k < 3; k++) v1[k] = v2[k] = NAN;
            }
            for (int k = 0; k < 3; k++) {
                if (dref != NULL) {
                    dref[i * 3u + k] = v1[k];
                    dref[(size_t)n * 3u + i * 3u + k] = v2[k];
                } else {
                    o1[i * 3u + k] = (float)v1[k];
                    o2[i * 3u + k] = (float)v2[k];
                }
            }
        }
    });
}

static void run_gcd32_kepler(const av_state *st, int side)
{
    const float *x = in_f(st, side, 0), *dt = in_f(st, side, 1);
    float *o = out_f(st, side, 0);
    gcd_parts(st->n, ^(uint32_t lo, uint32_t hi) {
        for (uint32_t i = lo; i < hi; i++) {
            float *y = o + (size_t)i * 6u;
            if (av_kepler_f(x + (size_t)i * 6u, dt[i], (float)AV_MU, y)) {
                for (int k = 0; k < 6; k++) y[k] = NAN;
            }
        }
    });
}

static void run_gcd32_prop(const av_state *st, int side)
{
    const float *x = in_f(st, side, 0);
    float *o = out_f(st, side, 0);
    const bm_astro_propagate_desc *d = &st->pd;
    gcd_parts(st->n, ^(uint32_t lo, uint32_t hi) {
        for (uint32_t i = lo; i < hi; i++) {
            av_prop_f(x + (size_t)i * 6u, d->n_steps, d->dt, d->mu, d->r_eq,
                      d->j2, d->j3, d->j4, o + (size_t)i * 6u);
        }
    });
}

static void run_gcd32_lambert(const av_state *st, int side)
{
    const float *r1 = in_f(st, side, 0), *r2 = in_f(st, side, 1),
                *tof = in_f(st, side, 2);
    float *o1 = out_f(st, side, 0), *o2 = out_f(st, side, 1);
    gcd_parts(st->n, ^(uint32_t lo, uint32_t hi) {
        for (uint32_t i = lo; i < hi; i++) {
            float *a = o1 + (size_t)i * 3u, *b = o2 + (size_t)i * 3u;
            if (av_lambert_f(r1 + (size_t)i * 3u, r2 + (size_t)i * 3u, tof[i],
                             (float)AV_MU, a, b)) {
                for (int k = 0; k < 3; k++) a[k] = b[k] = NAN;
            }
        }
    });
}

// Screening as ours does it: apsis shells, convex hulls of each interval's
// Bezier control points, and the cubic Hermite closest approach of every
// surviving interval. Events go to (count, index, data) in ascending catalog
// order, in double when dcount is given.
static void run_gcd_conj(const av_state *st, int side, uint32_t *dcount,
                         uint32_t *dindex, double *ddata)
{
    const bm_astro_conjunction_desc *d = &st->cd;
    const uint32_t np = d->n_primary, nc = d->n_catalog, K = d->n_intervals;
    const uint32_t cap = d->max_events, no = np + nc;
    const double dtk = (double)d->t_window / K, thr = (double)d->threshold;
    const double sg = sqrt(2.0) * (double)d->sigma;
    const double hbr = (double)d->hard_body_radius;
    const float *prim = in_f(st, side, 0), *cat = in_f(st, side, 1);
    double *eph = st->eph, *sph = st->sph, *aps = st->aps;
    gcd_parts(no, ^(uint32_t lo, uint32_t hi) {
        for (uint32_t o = lo; o < hi; o++) {
            const float *s = o < np ? prim + (size_t)o * 6u
                                    : cat + (size_t)(o - np) * 6u;
            double x0[6];
            for (int k = 0; k < 6; k++) x0[k] = (double)s[k];
            double *e = eph + (size_t)o * (K + 1u) * 6u;
            for (uint32_t k = 0u; k <= K; k++) {
                if (av_kepler_d(x0, dtk * k, AV_MU, e + (size_t)k * 6u)) {
                    for (int q = 0; q < 6; q++) e[(size_t)k * 6u + q] = NAN;
                }
            }
            double h[3], ev[3], vxh[3], rn = norm3(x0);
            cross3(x0, x0 + 3, h);
            cross3(x0 + 3, h, vxh);
            for (int q = 0; q < 3; q++) ev[q] = vxh[q] / AV_MU - x0[q] / rn;
            double ecc = norm3(ev), p = dot3(h, h) / AV_MU;
            aps[o * 2u] = p / (1.0 + ecc);
            aps[o * 2u + 1u] = ecc < 1.0 ? p / (1.0 - ecc) : INFINITY;
            for (uint32_t k = 0u; k < K; k++) {
                const double *a0 = e + (size_t)k * 6u, *a1 = a0 + 6u;
                double cp[4][3];
                for (int q = 0; q < 3; q++) {
                    cp[0][q] = a0[q];
                    cp[1][q] = a0[q] + a0[q + 3] * dtk / 3.0;
                    cp[2][q] = a1[q] - a1[q + 3] * dtk / 3.0;
                    cp[3][q] = a1[q];
                }
                double c[3], rad = 0.0;
                for (int q = 0; q < 3; q++) {
                    c[q] = 0.25 * (cp[0][q] + cp[1][q] + cp[2][q] + cp[3][q]);
                }
                for (int j = 0; j < 4; j++) {
                    double dd[3] = {cp[j][0] - c[0], cp[j][1] - c[1],
                                    cp[j][2] - c[2]};
                    rad = fmax(rad, norm3(dd));
                }
                double *sp = sph + ((size_t)o * K + k) * 4u;
                sp[0] = c[0];
                sp[1] = c[1];
                sp[2] = c[2];
                sp[3] = rad * (1.0 + 1e-12) + 1e-9;
            }
        }
    });
    uint32_t *ocount = dcount ? dcount : (uint32_t *)st->out[side][0].contents;
    uint32_t *oindex = dindex ? dindex : (uint32_t *)st->out[side][1].contents;
    float *odata = (float *)st->out[side][2].contents;
    dispatch_apply(np, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0),
                   ^(size_t pi) {
        const uint32_t p = (uint32_t)pi;
        const double *ep = eph + (size_t)p * (K + 1u) * 6u;
        const double *sp = sph + (size_t)p * K * 4u;
        uint32_t cnt = 0u;
        for (uint32_t c = 0u; c < nc; c++) {
            const uint32_t o = np + c;
            if (fmax(aps[p * 2u], aps[o * 2u]) -
                    fmin(aps[p * 2u + 1u], aps[o * 2u + 1u]) >
                thr) {
                continue;
            }
            const double *ec = eph + (size_t)o * (K + 1u) * 6u;
            const double *sc = sph + (size_t)o * K * 4u;
            double bd = INFINITY, bt = 0.0, bv = 0.0;
            for (uint32_t k = 0u; k < K; k++) {
                const double *a = sp + (size_t)k * 4u, *b = sc + (size_t)k * 4u;
                double dx = a[0] - b[0], dy = a[1] - b[1], dz = a[2] - b[2];
                double lim = a[3] + b[3] + thr;
                if (dx * dx + dy * dy + dz * dz > lim * lim) continue;
                const double *a0 = ep + (size_t)k * 6u, *b0 = ec + (size_t)k * 6u;
                double p0[3], v0[3], p1[3], v1[3];
                for (int q = 0; q < 3; q++) {
                    p0[q] = a0[q] - b0[q];
                    v0[q] = a0[q + 3] - b0[q + 3];
                    p1[q] = a0[q + 6] - b0[q + 6];
                    v1[q] = a0[q + 9] - b0[q + 9];
                }
                double s, spd;
                double dm = av_hermite_min(p0, v0, p1, v1, dtk, &s, &spd);
                if (dm < bd) {
                    bd = dm;
                    bt = ((double)k + s) * dtk;
                    bv = spd;
                }
            }
            if (!(bd < thr)) continue;
            if (cnt < cap) {
                size_t slot = (size_t)p * cap + cnt;
                double pc = av_pc(bd, hbr, sg);
                oindex[slot] = c;
                if (ddata != NULL) {
                    ddata[slot * 4u] = bt;
                    ddata[slot * 4u + 1u] = bd;
                    ddata[slot * 4u + 2u] = pc;
                    ddata[slot * 4u + 3u] = bv;
                } else {
                    odata[slot * 4u] = (float)bt;
                    odata[slot * 4u + 1u] = (float)bd;
                    odata[slot * 4u + 2u] = (float)pc;
                    odata[slot * 4u + 3u] = (float)bv;
                }
            }
            cnt++;
        }
        ocount[p] = cnt;
        for (uint32_t s = cnt; s < cap; s++) {
            size_t slot = (size_t)p * cap + s;
            oindex[slot] = 0xFFFFFFFFu;
            if (ddata != NULL) {
                memset(ddata + slot * 4u, 0, 4u * sizeof(double));
            } else {
                memset(odata + slot * 4u, 0, 4u * sizeof(float));
            }
        }
    });
}

static void run_gcd_od(const av_state *st, int side, double *dref)
{
    const bm_astro_od_desc *d = &st->od;
    const float *guess = in_f(st, side, 0), *obs = in_f(st, side, 1),
                *stations = in_f(st, side, 2);
    float *xo = out_f(st, side, 0), *co = out_f(st, side, 1);
    const uint32_t nb = d->n_batch, n_obs = d->n_obs;
    const double sigs[4] = {(double)d->sigma_range,
                            (double)d->sigma_range_rate,
                            (double)d->sigma_angle, (double)d->sigma_angle};
    const double *sig = sigs;
    gcd_parts(nb, ^(uint32_t lo, uint32_t hi) {
        for (uint32_t b = lo; b < hi; b++) {
            double x[6], P[36];
            if (av_od_d(guess + (size_t)b * 6u, obs + (size_t)b * n_obs * 6u,
                        n_obs, stations, sig, dref == NULL, x, P)) {
                for (int k = 0; k < 6; k++) x[k] = NAN;
                for (int k = 0; k < 36; k++) P[k] = NAN;
            }
            for (int k = 0; k < 6; k++) {
                if (dref != NULL) dref[(size_t)b * 6u + k] = x[k];
                else xo[(size_t)b * 6u + k] = (float)x[k];
            }
            for (int k = 0; k < 36; k++) {
                if (dref != NULL) {
                    dref[(size_t)nb * 6u + (size_t)b * 36u + k] = P[k];
                } else {
                    co[(size_t)b * 36u + k] = (float)P[k];
                }
            }
        }
    });
}

// ---------------------------------------------------------------------------
// MPSGraph candidates
// ---------------------------------------------------------------------------

static const MPSGraphOptimization k_opts[4] = {
    MPSGraphOptimizationLevel1, MPSGraphOptimizationLevel0,
    MPSGraphOptimizationLevel1, MPSGraphOptimizationLevel0};
static const int k_execs[4] = {0, 0, 1, 1};
static NSString *const k_names[4] = {@"mpsg.L1", @"mpsg.L0", @"mpsg.exL1",
                                     @"mpsg.exL0"};

static MPSGraphTensorData *td_of(id<MTLBuffer> b, NSArray<NSNumber *> *shape)
{
    return [[MPSGraphTensorData alloc] initWithMTLBuffer:b
                                                   shape:shape
                                                dataType:MPSDataTypeFloat32];
}

static void add_single_step_cands(
    av_state *st, MPSGraph *g,
    NSDictionary<MPSGraphTensor *, MPSGraphTensorData *> *feeds,
    NSDictionary<MPSGraphTensor *, MPSGraphTensorData *> *res)
{
    for (int i = 0; i < 4; i++) {
        BMVsAstroStep *step = compile_av_step(g, feeds, res, k_opts[i], k_execs[i]);
        if (step == nil) continue;
        BMVsAstroCand *cnd = [BMVsAstroCand new];
        cnd.name = k_names[i];
        cnd.kind = AV_CAND_MPSG;
        cnd.steps = @[step];
        [st->cands addObject:cnd];
    }
}

static void add_mpsg_kepler(av_state *st)
{
    const uint32_t n = st->n;
    MPSGraph *g = [MPSGraph new];
    GT x = [g placeholderWithShape:@[@(n), @6]
                          dataType:MPSDataTypeFloat32
                              name:@"x"];
    GT dt = [g placeholderWithShape:@[@(n), @1]
                           dataType:MPSDataTypeFloat32
                               name:@"dt"];
    GT r[3], v[3], ro[3], vo[3];
    g_split_state(g, x, r, v);
    g_kepler(g, r, v, dt, AV_MU, AV_KEP_GRAPH_ITERS, ro, vo);
    GT y = g_join_state(g, ro, vo);
    add_single_step_cands(
        st, g,
        @{x : td_of(st->in[VS_BASE][0], @[@(n), @6]),
          dt : td_of(st->in[VS_BASE][1], @[@(n), @1])},
        @{y : td_of(st->out[VS_BASE][0], @[@(n), @6])});
}

// U Yoshida steps per graph, encoded n_steps / U times in one command buffer
// and ping-ponged through two scratch buffers.
static void add_mpsg_prop(av_state *st)
{
    const uint32_t n = st->n, S = st->pd.n_steps;
    uint32_t U = 16u;
    while (U > 1u && (S % U) != 0u) U >>= 1u;
    const bm_astro_propagate_desc *d = &st->pd;
    MPSGraph *g = [MPSGraph new];
    GT x = [g placeholderWithShape:@[@(n), @6]
                          dataType:MPSDataTypeFloat32
                              name:@"x"];
    GT r[3], v[3];
    g_split_state(g, x, r, v);
    const double w1 = 1.0 / (2.0 - cbrt(2.0)), w0 = -cbrt(2.0) * w1;
    const double c[4] = {0.5 * w1, 0.5 * (w0 + w1), 0.5 * (w0 + w1), 0.5 * w1};
    const double kk[3] = {w1, w0, w1};
    const double dt = (double)d->dt;
    for (uint32_t s = 0u; s < U; s++) {
        for (int k = 0; k < 4; k++) {
            GT cd = G_C(c[k] * dt);
            for (int i = 0; i < 3; i++) r[i] = G_ADD(r[i], G_MUL(cd, v[i]));
            if (k == 3) break;
            GT a[3];
            g_zonal_accel(g, r, (double)d->mu, (double)d->r_eq, (double)d->j2,
                          (double)d->j3, (double)d->j4, a);
            GT kd = G_C(kk[k] * dt);
            for (int i = 0; i < 3; i++) v[i] = G_ADD(v[i], G_MUL(kd, a[i]));
        }
    }
    GT y = g_join_state(g, r, v);
    NSArray<NSNumber *> *sh = @[@(n), @6];
    MPSGraphTensorData *tin = td_of(st->in[VS_BASE][0], sh);
    MPSGraphTensorData *tout = td_of(st->out[VS_BASE][0], sh);
    MPSGraphTensorData *ta = td_of(st->tmp[0], sh);
    MPSGraphTensorData *tb = td_of(st->tmp[1], sh);
    const uint32_t calls = S / U;
    for (int i = 0; i < 4; i++) {
        MPSGraphTensorData *src0 = tin;
        MPSGraphTensorData *dst0 = calls == 1u ? tout : ta;
        BMVsAstroStep *first =
            compile_av_step(g, @{x : src0}, @{y : dst0}, k_opts[i], k_execs[i]);
        if (first == nil) continue;
        NSMutableArray<BMVsAstroStep *> *steps = [NSMutableArray new];
        [steps addObject:first];
        MPSGraphTensorData *cur = dst0;
        int ok = 1;
        for (uint32_t c2 = 1u; c2 < calls; c2++) {
            MPSGraphTensorData *nxt =
                c2 + 1u == calls ? tout : (cur == ta ? tb : ta);
            BMVsAstroStep *s2 = clone_av_step(first, @{x : cur}, @{y : nxt});
            if (s2 == nil) {
                ok = 0;
                break;
            }
            [steps addObject:s2];
            cur = nxt;
        }
        if (!ok) continue;
        BMVsAstroCand *cnd = [BMVsAstroCand new];
        cnd.name = [NSString stringWithFormat:@"%@.u%u", k_names[i], U];
        cnd.kind = AV_CAND_MPSG;
        cnd.steps = steps;
        [st->cands addObject:cnd];
    }
}

static void add_mpsg_lambert(av_state *st)
{
    const uint32_t n = st->n;
    MPSGraph *g = [MPSGraph new];
    NSArray<NSNumber *> *s3 = @[@(n), @3], *s1 = @[@(n), @1];
    GT pr1 = [g placeholderWithShape:s3 dataType:MPSDataTypeFloat32 name:@"r1"];
    GT pr2 = [g placeholderWithShape:s3 dataType:MPSDataTypeFloat32 name:@"r2"];
    GT ptf = [g placeholderWithShape:s1 dataType:MPSDataTypeFloat32 name:@"t"];
    GT r1[3], r2[3];
    for (int i = 0; i < 3; i++) {
        r1[i] = [g sliceTensor:pr1 dimension:1 start:i length:1 name:nil];
        r2[i] = [g sliceTensor:pr2 dimension:1 start:i length:1 name:nil];
    }
    GT cv[3] = {G_SUB(r2[0], r1[0]), G_SUB(r2[1], r1[1]), G_SUB(r2[2], r1[2])};
    GT c = G_SQRT(g_dot3(g, cv, cv));
    GT R1 = G_SQRT(g_dot3(g, r1, r1)), R2 = G_SQRT(g_dot3(g, r2, r2));
    GT s = G_MUL(G_ADD(G_ADD(c, R1), R2), G_C(0.5));
    GT ir1[3], ir2[3], ih[3], t1a[3], t2a[3], t1b[3], t2b[3];
    for (int i = 0; i < 3; i++) {
        ir1[i] = G_DIV(r1[i], R1);
        ir2[i] = G_DIV(r2[i], R2);
    }
    g_cross(g, ir1, ir2, ih);
    GT hn = G_SQRT(g_dot3(g, ih, ih));
    for (int i = 0; i < 3; i++) ih[i] = G_DIV(ih[i], hn);
    GT lam0 = G_SQRT(G_MAX(G_SUB(G_C(1.0), G_DIV(c, s)), G_C(0.0)));
    GT up = G_GE(ih[2], G_C(0.0));
    GT lam = G_SEL(up, lam0, G_NEG(lam0));
    g_cross(g, ih, ir1, t1a);
    g_cross(g, ih, ir2, t2a);
    g_cross(g, ir1, ih, t1b);
    g_cross(g, ir2, ih, t2b);
    GT it1[3], it2[3];
    for (int i = 0; i < 3; i++) {
        it1[i] = G_SEL(up, t1a[i], t1b[i]);
        it2[i] = G_SEL(up, t2a[i], t2b[i]);
    }
    GT n1 = G_SQRT(g_dot3(g, it1, it1)), n2 = G_SQRT(g_dot3(g, it2, it2));
    for (int i = 0; i < 3; i++) {
        it1[i] = G_DIV(it1[i], n1);
        it2[i] = G_DIV(it2[i], n2);
    }
    GT T = G_MUL(G_SQRT(G_DIV(G_C(2.0 * AV_MU), G_MUL(G_SQ(s), s))), ptf);
    GT l2 = G_SQ(lam), l3 = G_MUL(l2, lam);
    GT T00 = G_ADD(G_ACOS(lam),
                   G_MUL(lam, G_SQRT(G_MAX(G_SUB(G_C(1.0), l2), G_C(0.0)))));
    GT T1 = G_MUL(G_C(2.0 / 3.0), G_SUB(G_C(1.0), l3));
    GT xa = G_NEG(G_DIV(G_SUB(T, T00), G_ADD(G_SUB(T, T00), G_C(4.0))));
    GT xb = G_ADD(G_DIV(G_MUL(T1, G_SUB(T1, T)),
                        G_MUL(G_MUL(G_C(0.4), G_SUB(G_C(1.0), G_MUL(l2, l3))), T)),
                  G_C(1.0));
    GT xc = G_SUB(G_POW(G_DIV(T, T00),
                        G_DIV(G_C(0.69314718055994529), G_LOG(G_DIV(T1, T00)))),
                  G_C(1.0));
    GT x = G_SEL(G_GE(T, T00), xa, G_SEL(G_LT(T, T1), xb, xc));
    for (int it = 0; it < AV_LAM_GRAPH_ITERS; it++) {
        GT tf, DT, DDT, DDDT;
        g_x2tof(g, x, lam, &tf, &DT, &DDT, &DDDT);
        GT dl = G_SUB(tf, T), DT2 = G_SQ(DT);
        GT num = G_MUL(dl, G_SUB(DT2, G_MUL(G_MUL(dl, DDT), G_C(0.5))));
        GT den = G_ADD(G_MUL(DT, G_SUB(DT2, G_MUL(dl, DDT))),
                       G_MUL(G_MUL(DDDT, G_SQ(dl)), G_C(1.0 / 6.0)));
        x = G_SUB(x, G_DIV(num, den));
    }
    GT gam = G_SQRT(G_MUL(G_C(0.5 * AV_MU), s));
    GT rho = G_DIV(G_SUB(R1, R2), c);
    GT sig = G_SQRT(G_MAX(G_SUB(G_C(1.0), G_SQ(rho)), G_C(0.0)));
    GT y = G_SQRT(G_ADD(G_SUB(G_C(1.0), l2), G_MUL(l2, G_SQ(x))));
    GT ly = G_MUL(lam, y);
    GT vr1 = G_DIV(G_MUL(gam, G_SUB(G_SUB(ly, x), G_MUL(rho, G_ADD(ly, x)))), R1);
    GT vr2 = G_NEG(
        G_DIV(G_MUL(gam, G_ADD(G_SUB(ly, x), G_MUL(rho, G_ADD(ly, x)))), R2));
    GT vt = G_MUL(G_MUL(gam, sig), G_ADD(y, G_MUL(lam, x)));
    GT vt1 = G_DIV(vt, R1), vt2 = G_DIV(vt, R2);
    GT v1[3], v2[3];
    for (int i = 0; i < 3; i++) {
        v1[i] = G_ADD(G_MUL(vr1, ir1[i]), G_MUL(vt1, it1[i]));
        v2[i] = G_ADD(G_MUL(vr2, ir2[i]), G_MUL(vt2, it2[i]));
    }
    GT o1 = [g concatTensors:@[v1[0], v1[1], v1[2]] dimension:1 name:nil];
    GT o2 = [g concatTensors:@[v2[0], v2[1], v2[2]] dimension:1 name:nil];
    add_single_step_cands(
        st, g,
        @{pr1 : td_of(st->in[VS_BASE][0], s3),
          pr2 : td_of(st->in[VS_BASE][1], s3),
          ptf : td_of(st->in[VS_BASE][2], s1)},
        @{o1 : td_of(st->out[VS_BASE][0], s3),
          o2 : td_of(st->out[VS_BASE][1], s3)});
}

// ---------------------------------------------------------------------------
// Sampling
// ---------------------------------------------------------------------------

static bm_status run_base_cand(const av_state *st, BMVsAstroCand *cnd,
                               int use_event)
{
    if (cnd.kind == AV_CAND_GCD) {
        switch (st->which) {
        case AV_KEPLER_HETERO: run_gcd_kepler(st, VS_BASE, NULL); break;
        case AV_PROP_HETERO:
        case AV_PROP_GPU: run_gcd_prop(st, VS_BASE, NULL); break;
        case AV_LAMBERT_HETERO: run_gcd_lambert(st, VS_BASE, NULL); break;
        case AV_CONJ_GPU: run_gcd_conj(st, VS_BASE, NULL, NULL, NULL); break;
        case AV_OD_GPU: run_gcd_od(st, VS_BASE, NULL); break;
        }
        return BM_OK;
    }
    if (cnd.kind == AV_CAND_GCD32) {
        switch (st->which) {
        case AV_KEPLER_HETERO: run_gcd32_kepler(st, VS_BASE); break;
        case AV_PROP_HETERO:
        case AV_PROP_GPU: run_gcd32_prop(st, VS_BASE); break;
        case AV_LAMBERT_HETERO: run_gcd32_lambert(st, VS_BASE); break;
        case AV_CONJ_GPU:
        case AV_OD_GPU: return BM_ERR_ARG;
        }
        return BM_OK;
    }
    @autoreleasepool {
        id<MTLCommandBuffer> raw = [g_av_queue commandBuffer];
        if (raw == nil) return BM_ERR_METAL;
        MPSCommandBuffer *mcb =
            [MPSCommandBuffer commandBufferWithCommandBuffer:raw];
        for (BMVsAstroStep *s in cnd.steps) encode_av_step(mcb, s);
        return wait_cb_av(mcb, use_event);
    }
}

#define AV_B(side, i) ((__bridge void *)st->in[side][i])
#define AV_O(side, i) ((__bridge void *)st->out[side][i])

static bm_status run_ours_once(const av_state *st)
{
    switch (st->which) {
    case AV_KEPLER_HETERO:
        return bm_gpu_astro_kepler_f32(st->ctx, &st->kd, AV_B(VS_OURS, 0),
                                       AV_B(VS_OURS, 1), AV_O(VS_OURS, 0),
                                       NULL, NULL, NULL);
    case AV_PROP_HETERO:
    case AV_PROP_GPU:
        return bm_gpu_astro_propagate_f32(st->ctx, &st->pd, AV_B(VS_OURS, 0),
                                          NULL, AV_O(VS_OURS, 0), NULL, NULL);
    case AV_LAMBERT_HETERO:
        return bm_gpu_astro_lambert_f32(st->ctx, &st->ld, AV_B(VS_OURS, 0),
                                        AV_B(VS_OURS, 1), AV_B(VS_OURS, 2),
                                        AV_O(VS_OURS, 0), AV_O(VS_OURS, 1),
                                        NULL, NULL);
    case AV_CONJ_GPU:
        return bm_gpu_astro_conjunction_f32(
            st->ctx, &st->cd, AV_B(VS_OURS, 0), AV_B(VS_OURS, 1), NULL, NULL,
            AV_O(VS_OURS, 0), AV_O(VS_OURS, 1), AV_O(VS_OURS, 2), NULL, NULL);
    case AV_OD_GPU:
        return bm_gpu_astro_batch_od_f32(
            st->ctx, &st->od, AV_B(VS_OURS, 0), AV_B(VS_OURS, 1),
            AV_B(VS_OURS, 2), AV_O(VS_OURS, 0), AV_O(VS_OURS, 1), NULL, NULL,
            NULL);
    }
    return BM_ERR_ARG;
}

static bm_status av_sample(void *ptr, int side, uint32_t calls, uint64_t *ns)
{
    const av_state *st = (const av_state *)ptr;
    BMVsAstroCand *base = st->cands[(NSUInteger)st->base_idx];
    uint64_t t0 = bm_cpu_now_ns();
    for (uint32_t c = 0u; c < calls; c++) {
        bm_status s = side == VS_OURS ? run_ours_once(st)
                                      : run_base_cand(st, base, base.useEvent);
        if (s != BM_OK) return s;
    }
    *ns = bm_cpu_now_ns() - t0;
    return BM_OK;
}

static bm_status trial_cand(const av_state *st, BMVsAstroCand *cnd,
                            int use_event, double *ns_out)
{
    uint64_t wt0 = bm_cpu_now_ns();
    for (int w = 0; w < 16; w++) {
        bm_status s = run_base_cand(st, cnd, use_event);
        if (s != BM_OK) return s;
        if (w >= 1 && bm_cpu_now_ns() - wt0 >= AV_TRIAL_WARM_NS) break;
    }
    double samples[AV_TRIAL_SAMPLES];
    for (int r = 0; r < AV_TRIAL_SAMPLES; r++) {
        uint64_t t0 = bm_cpu_now_ns();
        bm_status s = run_base_cand(st, cnd, use_event);
        if (s != BM_OK) return s;
        samples[r] = (double)(bm_cpu_now_ns() - t0);
    }
    *ns_out = median_double(samples, AV_TRIAL_SAMPLES);
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Checks of one side's outputs against the pure-double reference
// ---------------------------------------------------------------------------

// Every event must match the double screen. Miss distances agree to 20 m,
// about 3e-6 of a LEO radius and the float32 two-body position error over
// the window; pairs whose miss is that close to the threshold may fall on
// either side of it.
static int check_conj(const av_state *st, int side, char *txt, size_t txt_sz)
{
    const bm_astro_conjunction_desc *d = &st->cd;
    const uint32_t np = d->n_primary, cap = d->max_events;
    const double thr = (double)d->threshold, band = 2e-2;
    const double sg = sqrt(2.0) * (double)d->sigma;
    const uint32_t *cnt = (const uint32_t *)st->out[side][0].contents;
    const uint32_t *idx = (const uint32_t *)st->out[side][1].contents;
    const float *dat = (const float *)st->out[side][2].contents;
    uint64_t matched = 0u, border = 0u, bad = 0u;
    double wd = 0.0, wt = 0.0, wp = 0.0, wv = 0.0;
    for (uint32_t p = 0u; p < np; p++) {
        uint32_t rc = st->ref_count[p], oc = cnt[p];
        if (rc > cap || oc > cap) {
            bad++;
            continue;
        }
        uint32_t a = 0u, b = 0u;
        while (a < rc || b < oc) {
            size_t ra = (size_t)p * cap + a, ob = (size_t)p * cap + b;
            uint32_t ia = a < rc ? st->ref_index[ra] : UINT32_MAX;
            uint32_t ib = b < oc ? idx[ob] : UINT32_MAX;
            if (ia == ib) {
                const double *e = st->ref_data + ra * 4u;
                const float *f = dat + ob * 4u;
                double dd = fabs((double)f[1] - e[1]);
                double dv = fabs((double)f[3] - e[3]) / fmax(e[3], 1e-9);
                double dtol = 0.05 + 0.01 / fmax(e[3], 1e-3);
                double dt = fabs((double)f[0] - e[0]) / dtol;
                double pr = av_pc((double)f[1], (double)d->hard_body_radius, sg);
                double dp = fabs((double)f[2] - pr) / (1e-3 * pr + 1e-30);
                if (!(dd <= band) || !(dt <= 1.0) || !(dv <= 1e-3) ||
                    !(dp <= 1.0)) {
                    bad++;
                }
                wd = fmax(wd, isfinite(dd) ? dd : INFINITY);
                wt = fmax(wt, isfinite(dt) ? dt : INFINITY);
                wv = fmax(wv, isfinite(dv) ? dv : INFINITY);
                wp = fmax(wp, isfinite(dp) ? dp : INFINITY);
                matched++;
                a++;
                b++;
            } else if (ia < ib) {
                if (fabs(st->ref_data[ra * 4u + 1u] - thr) <= band) border++;
                else bad++;
                a++;
            } else {
                if (fabs((double)dat[ob * 4u + 1u] - thr) <= band) border++;
                else bad++;
                b++;
            }
        }
        for (uint32_t s = oc; s < cap; s++) {
            size_t ob = (size_t)p * cap + s;
            if (idx[ob] != 0xFFFFFFFFu || dat[ob * 4u] != 0.0f ||
                dat[ob * 4u + 1u] != 0.0f || dat[ob * 4u + 2u] != 0.0f ||
                dat[ob * 4u + 3u] != 0.0f) {
                bad++;
            }
        }
    }
    snprintf(txt, txt_sz,
             "events=%llu threshold-band=%llu bad=%llu max|dmiss|=%.2e km "
             "tca=%.2f spd=%.1e pc=%.2f",
             (unsigned long long)matched, (unsigned long long)border,
             (unsigned long long)bad, wd, wt, wv, wp);
    return bad == 0u && matched > 0u;
}

static int check_side(const av_state *st, int side, char *txt, size_t txt_sz)
{
    switch (st->which) {
    case AV_KEPLER_HETERO:
    case AV_PROP_HETERO:
    case AV_PROP_GPU:
        return check_f32_vs_f64_100pct(out_f(st, side, 0), st->ref,
                                       (size_t)st->n * 6u, st->tol, txt,
                                       txt_sz);
    case AV_LAMBERT_HETERO: {
        char t1[96], t2[96];
        int a = check_f32_vs_f64_100pct(out_f(st, side, 0), st->ref,
                                        (size_t)st->n * 3u, st->tol, t1,
                                        sizeof t1);
        int b = check_f32_vs_f64_100pct(out_f(st, side, 1),
                                        st->ref + (size_t)st->n * 3u,
                                        (size_t)st->n * 3u, st->tol, t2,
                                        sizeof t2);
        snprintf(txt, txt_sz, "v1 %s; v2 %s", t1, t2);
        return a && b;
    }
    case AV_CONJ_GPU: return check_conj(st, side, txt, txt_sz);
    case AV_OD_GPU: {
        char t1[96], t2[96];
        const size_t nb = st->od.n_batch;
        int a = check_f32_vs_f64_100pct(out_f(st, side, 0), st->ref, nb * 6u,
                                        st->tol, t1, sizeof t1);
        int b = check_f32_vs_f64_100pct(out_f(st, side, 1), st->ref + nb * 6u,
                                        nb * 36u, 2e-2, t2, sizeof t2);
        snprintf(txt, txt_sz, "x0 %s; cov %s", t1, t2);
        return a && b;
    }
    }
    snprintf(txt, txt_sz, "unknown case");
    return 0;
}

static void corrupt_side(const av_state *st, int side)
{
    if (st->which == AV_CONJ_GPU) {
        out_f(st, side, 2)[0] = NAN;
    } else {
        out_f(st, side, 0)[0] = NAN;
    }
}

static void clear_outputs(const av_state *st, int side)
{
    for (int i = 0; i < st->n_out; i++) {
        memset(st->out[side][i].contents, 0, st->out_bytes[i]);
    }
}

// ---------------------------------------------------------------------------
// Inputs
// ---------------------------------------------------------------------------

static void random_leo(uint64_t *rng, double *x)
{
    double a = AV_RE + av_uni(rng, 400.0, 1500.0);
    av_elements(AV_MU, a, av_uni(rng, 0.0, 0.02), av_uni(rng, 0.1, 3.0),
                av_uni(rng, 0.0, 2.0 * M_PI), av_uni(rng, 0.0, 2.0 * M_PI),
                av_uni(rng, 0.0, 2.0 * M_PI), x);
}

static void fill_kepler(av_state *st, float *x, float *dt)
{
    uint64_t rng = 0x137A57u;
    for (uint32_t i = 0u; i < st->n; i++) {
        double s[6], a, e, t;
        int hyper = (av_rng(&rng) % 100u) < 15u;
        if (!hyper) {
            a = AV_RE + av_uni(&rng, 300.0, 36000.0);
            e = av_uni(&rng, 0.0, 0.75);
            if (a * (1.0 - e) < AV_RE + 200.0) e = 1.0 - (AV_RE + 200.0) / a;
            t = av_uni(&rng, -2.0, 2.0) * 2.0 * M_PI * sqrt(a * a * a / AV_MU);
        } else {
            e = av_uni(&rng, 1.2, 2.5);
            a = -av_uni(&rng, 10000.0, 50000.0);
            t = av_uni(&rng, -15000.0, 15000.0);
        }
        double numax = hyper ? 0.7 * acos(-1.0 / e) : M_PI;
        av_elements(AV_MU, a, e, av_uni(&rng, 0.0, M_PI),
                    av_uni(&rng, 0.0, 2.0 * M_PI),
                    av_uni(&rng, 0.0, 2.0 * M_PI),
                    av_uni(&rng, -numax, numax), s);
        for (int k = 0; k < 6; k++) x[i * 6u + k] = (float)s[k];
        dt[i] = (float)t;
    }
}

static void fill_prop(av_state *st, float *x)
{
    uint64_t rng = 0x137B0Bu;
    for (uint32_t i = 0u; i < st->n; i++) {
        double s[6];
        random_leo(&rng, s);
        for (int k = 0; k < 6; k++) x[i * 6u + k] = (float)s[k];
    }
}

static void fill_lambert(av_state *st, float *r1, float *r2, float *tof)
{
    uint64_t rng = 0x137C3Du;
    for (uint32_t i = 0u; i < st->n; i++) {
        for (;;) {
            double a = AV_RE + av_uni(&rng, 500.0, 30000.0);
            double e = av_uni(&rng, 0.0, 0.6);
            if (a * (1.0 - e) < AV_RE + 200.0) e = 1.0 - (AV_RE + 200.0) / a;
            double s[6], s1[6];
            av_elements(AV_MU, a, e, av_uni(&rng, 0.0, 0.45 * M_PI),
                        av_uni(&rng, 0.0, 2.0 * M_PI),
                        av_uni(&rng, 0.0, 2.0 * M_PI),
                        av_uni(&rng, 0.0, 2.0 * M_PI), s);
            double t = av_uni(&rng, 0.05, 0.95) * 2.0 * M_PI *
                       sqrt(a * a * a / AV_MU);
            if (av_kepler_d(s, t, AV_MU, s1)) continue;
            double h[3];
            cross3(s, s1, h);
            double ang = atan2(norm3(h), dot3(s, s1));
            if (h[2] < 0.0) ang = 2.0 * M_PI - ang;
            if (fabs(ang - M_PI) < 5.0 * M_PI / 180.0 ||
                ang < 5.0 * M_PI / 180.0 || ang > 355.0 * M_PI / 180.0) {
                continue;
            }
            for (int k = 0; k < 3; k++) {
                r1[i * 3u + k] = (float)s[k];
                r2[i * 3u + k] = (float)s1[k];
            }
            tof[i] = (float)t;
            break;
        }
    }
}

// Half the catalog is built to pass a primary within twice the threshold at
// a random time in the window; the rest is unrelated traffic.
static void fill_conj(av_state *st, float *prim, float *cat)
{
    const bm_astro_conjunction_desc *d = &st->cd;
    const uint32_t np = d->n_primary, nc = d->n_catalog;
    uint64_t rng = 0x137D1Eu;
    for (uint32_t p = 0u; p < np; p++) {
        double s[6];
        random_leo(&rng, s);
        for (int k = 0; k < 6; k++) prim[p * 6u + k] = (float)s[k];
    }
    for (uint32_t c = 0u; c < nc; c++) {
        double s[6];
        if ((c & 1u) == 0u) {
            uint32_t p = (c / 2u) % np;
            double ps[6], at[6], at2[6];
            for (int k = 0; k < 6; k++) ps[k] = (double)prim[p * 6u + k];
            double tstar = av_uni(&rng, 0.05, 0.95) * (double)d->t_window;
            av_kepler_d(ps, tstar, AV_MU, at);
            double rn = norm3(at), ur[3] = {at[0] / rn, at[1] / rn, at[2] / rn};
            double ang = av_uni(&rng, 0.2, 2.8), ca = cos(ang), sa = sin(ang);
            double uxv[3], ud = dot3(ur, at + 3);
            cross3(ur, at + 3, uxv);
            double dir[3] = {av_uni(&rng, -1, 1), av_uni(&rng, -1, 1),
                             av_uni(&rng, -1, 1)};
            double dn = norm3(dir), off = av_uni(&rng, 0.0, 2.0) * d->threshold;
            for (int k = 0; k < 3; k++) {
                at2[k] = at[k] + off * dir[k] / dn;
                at2[k + 3] = at[k + 3] * ca + uxv[k] * sa + ur[k] * ud * (1.0 - ca);
            }
            av_kepler_d(at2, -tstar, AV_MU, s);
        } else {
            random_leo(&rng, s);
        }
        for (int k = 0; k < 6; k++) cat[c * 6u + k] = (float)s[k];
    }
}

static void fill_od(av_state *st, float *guess, float *obs, float *stations)
{
    const bm_astro_od_desc *d = &st->od;
    const double lat[AV_OD_STATIONS] = {0.6, -0.4, 0.1, 0.9, -0.8, 0.3};
    const double lon[AV_OD_STATIONS] = {0.0, 1.1, 2.3, 3.4, 4.6, 5.5};
    for (uint32_t i = 0u; i < AV_OD_STATIONS; i++) {
        stations[i * 3u] = (float)(AV_RE * cos(lat[i]) * cos(lon[i]));
        stations[i * 3u + 1u] = (float)(AV_RE * cos(lat[i]) * sin(lon[i]));
        stations[i * 3u + 2u] = (float)(AV_RE * sin(lat[i]));
    }
    uint64_t rng = 0x137E0Du;
    for (uint32_t b = 0u; b < d->n_batch; b++) {
        double x[6];
        random_leo(&rng, x);
        for (int k = 0; k < 6; k++) {
            x[k] = (double)(float)x[k];
            double e = k < 3 ? 5.0 : 5e-3;
            guess[b * 6u + k] = (float)(x[k] + av_uni(&rng, -e, e));
        }
        for (uint32_t k = 0u; k < d->n_obs; k++) {
            float *ob = obs + ((size_t)b * d->n_obs + k) * 6u;
            double t = (double)(float)(5400.0 * k / (d->n_obs - 1u));
            uint32_t si = (b + k) % AV_OD_STATIONS;
            double xt[6], m[4];
            av_kepler_d(x, t, AV_MU, xt);
            av_measure(xt, stations + si * 3u, t, m);
            ob[0] = (float)t;
            ob[1] = (float)si;
            for (int q = 0; q < 4; q++) ob[2 + q] = (float)m[q];
        }
    }
}

// ---------------------------------------------------------------------------
// vs_astro_prepare
// ---------------------------------------------------------------------------

static bm_status prep_fail(av_state *st, bm_status s, char *message,
                           size_t message_size, const char *fmt,
                           const char *name)
{
    av_release(st);
    snprintf(message, message_size, fmt, name);
    return s;
}

bm_status vs_astro_prepare(const vs_request *request, vs_pair *pair,
                           char *message, size_t message_size)
{
    memset(pair, 0, sizeof *pair);
    bm_status status = open_av_metal(message, message_size);
    if (status != BM_OK) return status;
    static dispatch_once_t gl_once;
    dispatch_once(&gl_once, ^{
        av_build_gl64();
    });

    av_state *st = (av_state *)calloc(1u, sizeof *st);
    if (st == NULL) {
        snprintf(message, message_size, "host allocation failed");
        return BM_ERR_MEMORY;
    }
    st->corrupt = request->corrupt;
    st->calls = 1u;
    st->cands = [NSMutableArray new];

    for (int di = 0; di < request->dim_count; di++) {
        if (request->dims[di] == 0u ||
            request->dims[di] > (uint64_t)UINT32_MAX - 1u) {
            av_release(st);
            snprintf(message, message_size,
                     "%s: dimension %d (%llu) out of valid range",
                     request->name, di, (unsigned long long)request->dims[di]);
            return BM_ERR_ARG;
        }
    }

    bm_astro_mode mode = BM_ASTRO_GPU;
    double ideal_bytes = 0.0, ideal_flops = 0.0;
    size_t extra = 0u;
    const char *name = request->name;
    if (strcmp(name, "astro.hetero.kepler_solve.f32") == 0) {
        if (request->dim_count != 1) {
            return prep_fail(st, BM_ERR_ARG, message, message_size,
                             "%s expects N", name);
        }
        st->which = AV_KEPLER_HETERO;
        st->n = (uint32_t)request->dims[0];
        st->kd = (bm_astro_kepler_desc){st->n, 0u, (float)AV_MU};
        if (bm_astro_kepler_desc_check(&st->kd) != BM_OK) {
            return prep_fail(st, BM_ERR_ARG, message, message_size,
                             "%s: invalid size", name);
        }
        mode = BM_ASTRO_HETERO;
        st->tol = 1e-5;
        st->n_in = 2;
        st->n_out = 1;
        st->in_bytes[0] = (size_t)st->n * 24u;
        st->in_bytes[1] = (size_t)st->n * 4u;
        st->out_bytes[0] = (size_t)st->n * 24u;
        st->ref_n = (size_t)st->n * 6u;
        ideal_bytes = (double)st->n * 52.0;
        ideal_flops = (double)st->n * 560.0;
    } else if (strcmp(name, "astro.hetero.propagate_j4.f32") == 0 ||
               strcmp(name, "gpu.astro.propagate_j4.f32") == 0) {
        if (request->dim_count != 2) {
            return prep_fail(st, BM_ERR_ARG, message, message_size,
                             "%s expects NxSTEPS", name);
        }
        int het = name[0] == 'a';
        st->which = het ? AV_PROP_HETERO : AV_PROP_GPU;
        st->n = (uint32_t)request->dims[0];
        memset(&st->pd, 0, sizeof st->pd);
        st->pd.n = st->n;
        st->pd.n_steps = (uint32_t)request->dims[1];
        st->pd.integrator = BM_ASTRO_INTEG_YOSHIDA4;
        st->pd.dt = 20.0f;
        st->pd.mu = (float)AV_MU;
        st->pd.r_eq = (float)AV_RE;
        st->pd.j2 = (float)AV_J2;
        st->pd.j3 = (float)AV_J3;
        st->pd.j4 = (float)AV_J4;
        if (bm_astro_propagate_desc_check(&st->pd) != BM_OK) {
            return prep_fail(st, BM_ERR_ARG, message, message_size,
                             "%s: invalid size", name);
        }
        mode = het ? BM_ASTRO_HETERO : BM_ASTRO_GPU;
        st->tol = 1e-4;
        st->n_in = 1;
        st->n_out = 1;
        st->in_bytes[0] = st->out_bytes[0] = (size_t)st->n * 24u;
        st->ref_n = (size_t)st->n * 6u;
        extra = 2u * st->in_bytes[0];
        ideal_bytes = (double)st->n * 48.0;
        ideal_flops = (double)st->n * (double)st->pd.n_steps * 3.0 * 75.0;
    } else if (strcmp(name, "astro.hetero.lambert.f32") == 0) {
        if (request->dim_count != 1) {
            return prep_fail(st, BM_ERR_ARG, message, message_size,
                             "%s expects N", name);
        }
        st->which = AV_LAMBERT_HETERO;
        st->n = (uint32_t)request->dims[0];
        st->ld = (bm_astro_lambert_desc){st->n, 0u, 0u, (float)AV_MU};
        if (bm_astro_lambert_desc_check(&st->ld) != BM_OK) {
            return prep_fail(st, BM_ERR_ARG, message, message_size,
                             "%s: invalid size", name);
        }
        mode = BM_ASTRO_HETERO;
        st->tol = 1e-4;
        st->n_in = 3;
        st->n_out = 2;
        st->in_bytes[0] = st->in_bytes[1] = (size_t)st->n * 12u;
        st->in_bytes[2] = (size_t)st->n * 4u;
        st->out_bytes[0] = st->out_bytes[1] = (size_t)st->n * 12u;
        st->ref_n = (size_t)st->n * 6u;
        ideal_bytes = (double)st->n * 52.0;
        ideal_flops = (double)st->n * 900.0;
    } else if (strcmp(name, "gpu.astro.conjunction.f32") == 0) {
        if (request->dim_count != 2) {
            return prep_fail(st, BM_ERR_ARG, message, message_size,
                             "%s expects PRIMARYxCATALOG", name);
        }
        st->which = AV_CONJ_GPU;
        // Every other catalog object is aimed at one primary, so a primary
        // sees about catalog/primary/2 events; the slots hold twice that.
        uint32_t slots = 64u;
        while (slots < BM_ASTRO_MAX_EVENTS &&
               (uint64_t)slots * request->dims[0] < request->dims[1]) {
            slots *= 2u;
        }
        st->cd = (bm_astro_conjunction_desc){(uint32_t)request->dims[0],
                                             (uint32_t)request->dims[1],
                                             64u,
                                             slots,
                                             0u,
                                             (float)AV_MU,
                                             3000.0f,
                                             10.0f,
                                             0.02f,
                                             0.2f};
        if (bm_astro_conjunction_desc_check(&st->cd) != BM_OK) {
            return prep_fail(st, BM_ERR_ARG, message, message_size,
                             "%s: invalid size", name);
        }
        const size_t np = st->cd.n_primary, nc = st->cd.n_catalog;
        const size_t K = st->cd.n_intervals, cap = st->cd.max_events;
        st->n = (uint32_t)np;
        st->n_in = 2;
        st->n_out = 3;
        st->in_bytes[0] = np * 24u;
        st->in_bytes[1] = nc * 24u;
        st->out_bytes[0] = np * 4u;
        st->out_bytes[1] = np * cap * 4u;
        st->out_bytes[2] = np * cap * 16u;
        size_t no = np + nc, e1 = 0u, e2 = 0u, e3 = 0u, e4 = 0u;
        if (mul_sz_ovf(no * (K + 1u), 48u, &e1) ||
            mul_sz_ovf(no * K, 32u, &e2) || mul_sz_ovf(np * cap, 44u, &e3) ||
            add_sz_ovf(e1, e2, &e4) || add_sz_ovf(e4, e3, &extra)) {
            return prep_fail(st, BM_ERR_MEMORY, message, message_size,
                             "%s: requested working set exceeds 6 GiB cap",
                             name);
        }
        ideal_bytes = (double)(np + nc) * 24.0 + (double)np * cap * 20.0;
        ideal_flops = (double)no * (K + 1u) * 200.0 + (double)np * nc * K * 10.0;
    } else if (strcmp(name, "gpu.astro.batch_od.f32") == 0) {
        if (request->dim_count != 2) {
            return prep_fail(st, BM_ERR_ARG, message, message_size,
                             "%s expects BATCHxOBS", name);
        }
        st->which = AV_OD_GPU;
        memset(&st->od, 0, sizeof st->od);
        st->od.n_batch = (uint32_t)request->dims[0];
        st->od.n_obs = (uint32_t)request->dims[1];
        st->od.n_stations = AV_OD_STATIONS;
        st->od.max_iter = AV_OD_ITERS;
        st->od.mu = (float)AV_MU;
        st->od.omega = (float)AV_OMEGA;
        st->od.theta0 = (float)AV_THETA0;
        st->od.sigma_range = 0.01f;
        st->od.sigma_range_rate = 1e-5f;
        st->od.sigma_angle = 1e-4f;
        st->od.tol = 1e-6f;
        if (bm_astro_od_desc_check(&st->od) != BM_OK) {
            return prep_fail(st, BM_ERR_ARG, message, message_size,
                             "%s: invalid size", name);
        }
        const size_t nb = st->od.n_batch, no = st->od.n_obs;
        st->n = (uint32_t)nb;
        st->tol = 1e-4;
        st->n_in = 3;
        st->n_out = 2;
        st->in_bytes[0] = nb * 24u;
        if (mul_sz_ovf(nb * no, 24u, &st->in_bytes[1])) {
            return prep_fail(st, BM_ERR_MEMORY, message, message_size,
                             "%s: requested working set exceeds 6 GiB cap",
                             name);
        }
        st->in_bytes[2] = AV_OD_STATIONS * 12u;
        st->out_bytes[0] = nb * 24u;
        st->out_bytes[1] = nb * 144u;
        st->ref_n = nb * 42u;
        ideal_bytes = (double)nb * (24.0 + 24.0 * no + 168.0);
        ideal_flops = (double)nb * 10.0 * no * (300.0 + 4.0 * 6.0 * 7.0);
    } else {
        return prep_fail(st, BM_ERR_ARG, message, message_size,
                         "unknown astro case %s", name);
    }

    size_t est = 0u, ref_bytes = 0u;
    for (int i = 0; i < 3; i++) {
        size_t t = 0u;
        if (mul_sz_ovf(st->in_bytes[i] + st->out_bytes[i], 2u, &t) ||
            add_sz_ovf(est, t, &est)) {
            est = SIZE_MAX;
            break;
        }
    }
    if (est == SIZE_MAX || mul_sz_ovf(st->ref_n, sizeof(double), &ref_bytes) ||
        add_sz_ovf(est, ref_bytes, &est) || add_sz_ovf(est, extra, &est) ||
        est > AV_MAX_MEM_BYTES) {
        return prep_fail(st, BM_ERR_MEMORY, message, message_size,
                         "%s: requested working set exceeds 6 GiB cap", name);
    }

    @autoreleasepool {
        for (int s = 0; s < 2; s++) {
            for (int i = 0; i < st->n_in; i++) {
                st->in[s][i] = new_shared_buf(st->in_bytes[i]);
                if (st->in[s][i] == nil) {
                    return prep_fail(st, BM_ERR_MEMORY, message, message_size,
                                     "%s: Metal buffer allocation failed",
                                     name);
                }
            }
            for (int i = 0; i < st->n_out; i++) {
                st->out[s][i] = new_shared_buf(st->out_bytes[i]);
                if (st->out[s][i] == nil) {
                    return prep_fail(st, BM_ERR_MEMORY, message, message_size,
                                     "%s: Metal buffer allocation failed",
                                     name);
                }
            }
        }
        if (st->which == AV_PROP_HETERO || st->which == AV_PROP_GPU) {
            st->tmp[0] = new_shared_buf(st->in_bytes[0]);
            st->tmp[1] = new_shared_buf(st->in_bytes[0]);
            if (st->tmp[0] == nil || st->tmp[1] == nil) {
                return prep_fail(st, BM_ERR_MEMORY, message, message_size,
                                 "%s: Metal buffer allocation failed", name);
            }
        }
        char cmsg[256] = {0};
        status = bm_gpu_astro_create((__bridge void *)g_av_dev,
                                     (__bridge void *)g_av_queue, mode,
                                     &st->ctx, cmsg, sizeof cmsg);
        if (status != BM_OK) {
            av_release(st);
            snprintf(message, message_size, "%s: context failed (%s)", name,
                     cmsg);
            return status;
        }

        // Inputs, filled once on the base side and copied to ours.
        float *b0 = (float *)st->in[VS_BASE][0].contents;
        float *b1 = st->n_in > 1 ? (float *)st->in[VS_BASE][1].contents : NULL;
        float *b2 = st->n_in > 2 ? (float *)st->in[VS_BASE][2].contents : NULL;
        switch (st->which) {
        case AV_KEPLER_HETERO: fill_kepler(st, b0, b1); break;
        case AV_PROP_HETERO:
        case AV_PROP_GPU: fill_prop(st, b0); break;
        case AV_LAMBERT_HETERO: fill_lambert(st, b0, b1, b2); break;
        case AV_CONJ_GPU: fill_conj(st, b0, b1); break;
        case AV_OD_GPU: fill_od(st, b0, b1, b2); break;
        }
        for (int i = 0; i < st->n_in; i++) {
            memcpy(st->in[VS_OURS][i].contents, st->in[VS_BASE][i].contents,
                   st->in_bytes[i]);
        }

        // Pure-double reference, once, before any timing.
        if (st->which == AV_CONJ_GPU) {
            const size_t np = st->cd.n_primary, nc = st->cd.n_catalog;
            const size_t K = st->cd.n_intervals, cap = st->cd.max_events;
            st->eph = (double *)malloc((np + nc) * (K + 1u) * 6u * sizeof(double));
            st->sph = (double *)malloc((np + nc) * K * 4u * sizeof(double));
            st->aps = (double *)malloc((np + nc) * 2u * sizeof(double));
            st->ref_count = (uint32_t *)malloc(np * sizeof(uint32_t));
            st->ref_index = (uint32_t *)malloc(np * cap * sizeof(uint32_t));
            st->ref_data = (double *)malloc(np * cap * 4u * sizeof(double));
            if (st->eph == NULL || st->sph == NULL || st->aps == NULL ||
                st->ref_count == NULL || st->ref_index == NULL ||
                st->ref_data == NULL) {
                return prep_fail(st, BM_ERR_MEMORY, message, message_size,
                                 "%s: pure-double reference OOM", name);
            }
            run_gcd_conj(st, VS_BASE, st->ref_count, st->ref_index,
                         st->ref_data);
        } else {
            st->ref = (double *)malloc(st->ref_n * sizeof(double));
            if (st->ref == NULL) {
                return prep_fail(st, BM_ERR_MEMORY, message, message_size,
                                 "%s: pure-double reference OOM", name);
            }
            switch (st->which) {
            case AV_KEPLER_HETERO: run_gcd_kepler(st, VS_BASE, st->ref); break;
            case AV_PROP_HETERO:
            case AV_PROP_GPU: run_gcd_prop(st, VS_BASE, st->ref); break;
            case AV_LAMBERT_HETERO: run_gcd_lambert(st, VS_BASE, st->ref); break;
            case AV_OD_GPU: run_gcd_od(st, VS_BASE, st->ref); break;
            case AV_CONJ_GPU: break;
            }
        }

        // Ours, checked on 100% of its outputs.
        clear_outputs(st, VS_OURS);
        status = run_ours_once(st);
        if (status != BM_OK) {
            av_release(st);
            snprintf(message, message_size, "%s: ours failed (%s)", name,
                     bm_status_str(status));
            return status;
        }
        if (st->corrupt == VS_OURS) corrupt_side(st, VS_OURS);
        pair->check_pass[VS_OURS] =
            check_side(st, VS_OURS, pair->check[VS_OURS],
                       sizeof pair->check[VS_OURS]);

        // Baseline candidates: 10-core GCD in double and, where the algorithm
        // has a float32 form, in float; MPSGraph where the computation has a
        // graph form.
        BMVsAstroCand *gcd = [BMVsAstroCand new];
        gcd.name = @"gcd10.f64";
        gcd.kind = AV_CAND_GCD;
        [st->cands addObject:gcd];
        if (st->which != AV_CONJ_GPU && st->which != AV_OD_GPU) {
            BMVsAstroCand *g32 = [BMVsAstroCand new];
            g32.name = @"gcd10.f32";
            g32.kind = AV_CAND_GCD32;
            [st->cands addObject:g32];
        }
        switch (st->which) {
        case AV_KEPLER_HETERO: add_mpsg_kepler(st); break;
        case AV_PROP_HETERO:
        case AV_PROP_GPU: add_mpsg_prop(st); break;
        case AV_LAMBERT_HETERO: add_mpsg_lambert(st); break;
        case AV_CONJ_GPU:
        case AV_OD_GPU: break;
        }

        int best_ci = -1, best_gpu_ci = -1;
        double best_shown = INFINITY, best_gpu_shown = INFINITY;
        size_t used = 0u;
        pair->trials[0] = '\0';
        for (NSUInteger ci = 0u; ci < st->cands.count; ci++) {
            BMVsAstroCand *cnd = st->cands[ci];
            clear_outputs(st, VS_BASE);
            bm_status rs = run_base_cand(st, cnd, 0);
            int cpass = 0;
            char ctxt[sizeof pair->check[0]] = "";
            if (rs == BM_OK) cpass = check_side(st, VS_BASE, ctxt, sizeof ctxt);
            double ns = INFINITY;
            if (rs == BM_OK && cpass) {
                if (trial_cand(st, cnd, 0, &ns) != BM_OK) ns = INFINITY;
            }
            double sh = isfinite(ns) ? shown_4g(ns) : INFINITY;
            if (used < sizeof pair->trials) {
                char val[32];
                if (rs != BM_OK) snprintf(val, sizeof val, "error");
                else if (!cpass) snprintf(val, sizeof val, "check-fail");
                else snprintf(val, sizeof val, "%.4g", ns);
                int nw = snprintf(pair->trials + used, sizeof pair->trials - used,
                                  "%s%s=%s", ci == 0u ? "" : " ",
                                  cnd.name.UTF8String, val);
                if (nw > 0) {
                    size_t add = (size_t)nw, rem = sizeof pair->trials - used;
                    used += add < rem ? add : rem;
                }
            }
            if (sh < best_shown) {
                best_shown = sh;
                best_ci = (int)ci;
            }
            if (cnd.kind == AV_CAND_MPSG && sh < best_gpu_shown) {
                best_gpu_shown = sh;
                best_gpu_ci = (int)ci;
            }
        }
        if (best_ci < 0) {
            av_release(st);
            snprintf(message, message_size,
                     "%s: no baseline passed verification (%s)", name,
                     pair->trials);
            return BM_ERR_GPU;
        }
        if (best_gpu_ci >= 0 && isfinite(best_gpu_shown)) {
            BMVsAstroCand *gc = st->cands[(NSUInteger)best_gpu_ci];
            double ev_ns = INFINITY;
            if (trial_cand(st, gc, 1, &ev_ns) == BM_OK && isfinite(ev_ns)) {
                if (used < sizeof pair->trials) {
                    snprintf(pair->trials + used, sizeof pair->trials - used,
                             " %s.ev=%.4g", gc.name.UTF8String, ev_ns);
                }
                if (shown_4g(ev_ns) < best_shown) {
                    best_shown = shown_4g(ev_ns);
                    best_ci = best_gpu_ci;
                    gc.useEvent = 1;
                }
            }
        }
        st->base_idx = best_ci;
        BMVsAstroCand *win = st->cands[(NSUInteger)best_ci];
        snprintf(pair->base_call, sizeof pair->base_call, "%s%s",
                 win.name.UTF8String, win.useEvent ? ".ev" : "");

        clear_outputs(st, VS_BASE);
        status = run_base_cand(st, win, win.useEvent);
        if (status != BM_OK) {
            av_release(st);
            snprintf(message, message_size, "%s: winning base failed", name);
            return status;
        }
        if (st->corrupt == VS_BASE) corrupt_side(st, VS_BASE);
        pair->check_pass[VS_BASE] =
            check_side(st, VS_BASE, pair->check[VS_BASE],
                       sizeof pair->check[VS_BASE]);

        // The split calibrates over its first calls: run them before timing.
        if (mode == BM_ASTRO_HETERO && pair->check_pass[VS_OURS]) {
            for (int w = 0; w < 20; w++) (void)run_ours_once(st);
        }

        pair->state = st;
        pair->sample = av_sample;
        pair->release = av_release;
        pair->bytes = ideal_bytes;
        pair->flops = ideal_flops;
        pair->calls = st->calls;
        return BM_OK;
    }
}
