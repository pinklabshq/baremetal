// SPDX-License-Identifier: Apache-2.0
#define ACCELERATE_NEW_LAPACK 1
#import <Accelerate/Accelerate.h>
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <MetalPerformanceShaders/MetalPerformanceShaders.h>
#import <MetalPerformanceShadersGraph/MetalPerformanceShadersGraph.h>

#include <dispatch/dispatch.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "vs.h"

#include <baremetal/ode.h>
#include <baremetal/status.h>
#include <baremetal/timing.h>

#define ODEVS_CPU_THREADS 10u
#define ODEVS_TRIAL_SAMPLES 3
#define ODEVS_TRIAL_WARM_NS 15000000ull
#define ODEVS_SPIN_TIMEOUT_NS 60000000000ull
#define ODEVS_MAX_CANDS 8
#define ODEVS_MAX_RAM_BYTES (6ull << 30)

typedef enum odevs_kind {
    OVS_GPU_KEPLER = 0,
    OVS_HETERO_LORENZ = 1,
    OVS_GPU_ROBERTSON = 2,
    OVS_GPU_STIFF_CHAIN = 3,
    OVS_GPU_ADJOINT = 4,
    OVS_HETERO_SDE = 5,
} odevs_kind;

typedef enum odevs_cand {
    OC_GCD_10C = 0,
    OC_ACCEL_10C = 1,
    OC_CPU_1T = 2,
    OC_ACCEL_1T = 3,
    OC_MPSG_L1 = 4,
    OC_MPSG_L0 = 5,
    OC_MPSG_EX_L1 = 6,
    OC_MPSG_EX_L0 = 7,
} odevs_cand;

static id<MTLDevice> g_ovs_dev;
static id<MTLCommandQueue> g_ovs_q;
static id<MTLSharedEvent> g_ovs_ev;
static uint64_t g_ovs_sig;

static bm_status ovs_open_metal(char *message, size_t message_size)
{
    if (g_ovs_dev != nil) return BM_OK;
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
    g_ovs_dev = dev;
    g_ovs_q = q;
    g_ovs_ev = ev;
    return BM_OK;
}

static inline int is_mpsg_cand(odevs_cand c)
{
    return c >= OC_MPSG_L1 && c <= OC_MPSG_EX_L0;
}

static inline uint64_t sm64(uint64_t *s)
{
    uint64_t z = (*s += 0x9E3779B97F4A7C15ull);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}

static inline double rng_u01(uint64_t *s)
{
    return (double)(sm64(s) >> 11) * 0x1.0p-53;
}

static inline double rng_sym(uint64_t *s)
{
    return 2.0 * rng_u01(s) - 1.0;
}

static int cmp_double(const void *a, const void *b)
{
    double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}

static double shown_4g(double ns)
{
    char buf[64];
    snprintf(buf, sizeof buf, "%.4g", ns);
    return strtod(buf, NULL);
}

static id<MTLBuffer> alloc_shared(size_t bytes)
{
    size_t sz = bytes > 64u ? bytes : 64u;
    return [g_ovs_dev newBufferWithLength:sz
                                  options:MTLResourceStorageModeShared];
}

static bm_status wait_mps_cb(MPSCommandBuffer *mcb)
{
    const uint64_t sig = ++g_ovs_sig;
    [mcb encodeSignalEvent:g_ovs_ev value:sig];
    [mcb commit];
    const uint64_t t0 = bm_cpu_now_ns();
    while (g_ovs_ev.signaledValue < sig) {
        if (bm_cpu_now_ns() - t0 > ODEVS_SPIN_TIMEOUT_NS) {
            [mcb waitUntilCompleted];
            break;
        }
        __asm__ volatile("yield");
    }
    return mcb.status == MTLCommandBufferStatusError ? BM_ERR_GPU : BM_OK;
}

// Strict && check across 100% of elements against pure-double reference.
static void check_f32_strict(const float *got, const double *ref, size_t n,
                             double tol_rel, double tol_abs_scale, int *pass,
                             double *rel_out, double *max_out)
{
    double e2 = 0.0, r2 = 0.0, ma = 0.0, mr = 0.0;
    for (size_t i = 0u; i < n; i++) {
        const double g = (double)got[i];
        const double r = ref[i];
        if (!isfinite(g) || !isfinite(r)) {
            *pass = 0;
            *rel_out = INFINITY;
            *max_out = INFINITY;
            return;
        }
        const double df = fabs(g - r);
        e2 += df * df;
        r2 += r * r;
        if (df > ma) ma = df;
        const double ar = fabs(r);
        if (ar > mr) mr = ar;
    }
    const double rl = sqrt(e2) / (sqrt(r2) + 1e-12);
    const double lim = tol_abs_scale * (mr > 1.0 ? mr : 1.0);
    *rel_out = rl;
    *max_out = ma;
    *pass = (rl <= tol_rel) && (ma <= lim);
}

// ---------------------------------------------------------------------------
// Independent Pure-Double Reference Solvers
// ---------------------------------------------------------------------------

static void ref_kepler4_f64(const float y0_f[4], const float sp_f[4], double t1,
                            double out[4])
{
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
    double mu = sp_f[0], eps2 = (double)sp_f[1] * sp_f[1], j2 = sp_f[2],
           drag = sp_f[3];
    double y[4] = {y0_f[0], y0_f[1], y0_f[2], y0_f[3]};
    double k[7][4], yt[4];
#define KEP_RHS(Y, K)                                                          \
    do {                                                                       \
        double r2 = (Y)[0] * (Y)[0] + (Y)[1] * (Y)[1] + eps2;                  \
        double ir = 1.0 / sqrt(r2), ir2 = ir * ir;                             \
        double fac = -mu * ir2 * ir * (1.0 + 1.5 * j2 * ir2);                  \
        (K)[0] = (Y)[2];                                                       \
        (K)[1] = (Y)[3];                                                       \
        (K)[2] = fac * (Y)[0] - drag * (Y)[2];                                 \
        (K)[3] = fac * (Y)[1] - drag * (Y)[3];                                 \
    } while (0)
    KEP_RHS(y, k[0]);
    double t = 0.0, h = 0.02;
    for (int it = 0; it < 200000 && t < t1; it++) {
        double rem = t1 - t;
        int last = 0;
        double hs = h;
        if (hs >= rem) { hs = rem; last = 1; }
        for (int s = 1; s <= 6; s++) {
            for (int d = 0; d < 4; d++) {
                double a = y[d];
                for (int j = 0; j < s; j++) a += hs * A[s][j] * k[j][d];
                yt[d] = a;
            }
            KEP_RHS(yt, k[s]);
        }
        double e2 = 0.0;
        for (int d = 0; d < 4; d++) {
            double e = 0.0;
            for (int s = 0; s < 7; s++) e += E[s] * k[s][d];
            double sc = 1e-12 + 1e-10 * fmax(fabs(y[d]), fabs(yt[d]));
            double r = (hs * e) / sc;
            e2 += r * r;
        }
        double err = sqrt(e2 * 0.25);
        if (err <= 1.0) {
            t = last ? t1 : (t + hs);
            memcpy(y, yt, sizeof y);
            memcpy(k[0], k[6], sizeof k[0]);
            if (last) break;
            h *= fmin(5.0, fmax(0.2, err > 1e-16 ? 0.9 * pow(err, -0.2) : 5.0));
        } else {
            h *= fmax(0.1, fmin(0.5, 0.9 * pow(err, -0.25)));
        }
    }
#undef KEP_RHS
    memcpy(out, y, sizeof y);
}

static void ref_lorenz3_f64(const float y0_f[3], const float sp_f[4], double t1,
                            double out[3])
{
    double sg = sp_f[0], rh = sp_f[1], bt = sp_f[2], fr = sp_f[3];
    double y[3] = {y0_f[0], y0_f[1], y0_f[2]};
    const int N = 600;
    const double dt = t1 / (double)N;
#define LOR_RHS(Y, K)                                                          \
    do {                                                                       \
        (K)[0] = sg * ((Y)[1] - (Y)[0]);                                       \
        (K)[1] = (Y)[0] * (rh - (Y)[2]) - (Y)[1];                              \
        (K)[2] = (Y)[0] * (Y)[1] - bt * (Y)[2] + fr;                           \
    } while (0)
    for (int s = 0; s < N; s++) {
        double k1[3], k2[3], k3[3], k4[3], yt[3];
        LOR_RHS(y, k1);
        for (int d = 0; d < 3; d++) yt[d] = y[d] + 0.5 * dt * k1[d];
        LOR_RHS(yt, k2);
        for (int d = 0; d < 3; d++) yt[d] = y[d] + 0.5 * dt * k2[d];
        LOR_RHS(yt, k3);
        for (int d = 0; d < 3; d++) yt[d] = y[d] + dt * k3[d];
        LOR_RHS(yt, k4);
        for (int d = 0; d < 3; d++) {
            y[d] += (dt / 6.0) * (k1[d] + 2.0 * k2[d] + 2.0 * k3[d] + k4[d]);
        }
    }
#undef LOR_RHS
    memcpy(out, y, sizeof y);
}

static void ref_lu_solve_d(uint32_t D, const double *A_in, const double *rhs,
                           double *x)
{
    double A[32 * 32], b[32];
    memcpy(A, A_in, (size_t)D * D * sizeof(double));
    memcpy(b, rhs, (size_t)D * sizeof(double));
    for (uint32_t k = 0u; k < D; k++) {
        uint32_t p = k;
        double mx = fabs(A[k * D + k]);
        for (uint32_t i = k + 1u; i < D; i++) {
            double v = fabs(A[i * D + k]);
            if (v > mx) { mx = v; p = i; }
        }
        if (p != k) {
            for (uint32_t j = 0u; j < D; j++) {
                double t = A[k * D + j]; A[k * D + j] = A[p * D + j]; A[p * D + j] = t;
            }
            double tb = b[k]; b[k] = b[p]; b[p] = tb;
        }
        double inv = 1.0 / A[k * D + k];
        for (uint32_t i = k + 1u; i < D; i++) {
            double f = A[i * D + k] * inv;
            A[i * D + k] = f;
            for (uint32_t j = k + 1u; j < D; j++) A[i * D + j] -= f * A[k * D + j];
            b[i] -= f * b[k];
        }
    }
    for (int i = (int)D - 1; i >= 0; i--) {
        double s = b[i];
        for (uint32_t j = (uint32_t)i + 1u; j < D; j++) s -= A[(uint32_t)i * D + j] * x[j];
        x[i] = s / A[(uint32_t)i * D + (uint32_t)i];
    }
}

static void ref_stiff_ros4_one_f64(bm_ode_stiff_system sys, uint32_t D,
                                   const float *y0_f, const float sp_f[4],
                                   double t1, double *out)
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
    double p[4] = {sp_f[0], sp_f[1], sp_f[2], sp_f[3]};
    double y[32], yn[32], f0[32], f2[32], f3[32], u1[32], u2[32], u3[32],
        u4[32], rhs[32], yt[32], J[32 * 32], W[32 * 32];
    for (uint32_t i = 0u; i < D; i++) y[i] = y0_f[i];
    double t = 0.0, h = (sys == BM_ODE_STIFF_ROBERTSON) ? 1e-4 : 1e-3;
    const double rtol = 1e-9, atol = 1e-11;
    for (int it = 0; it < 200000 && t < t1; it++) {
        double rem = t1 - t;
        int last = 0;
        double hs = h;
        if (hs >= rem) { hs = rem; last = 1; }
        double gh = GAM * hs;
        memset(J, 0, (size_t)D * D * sizeof(double));
        if (sys == BM_ODE_STIFF_ROBERTSON) {
            double r1 = p[0] * y[0], r2 = p[1] * y[1] * y[1], r3 = p[2] * y[1] * y[2];
            f0[0] = -r1 + r3; f0[1] = r1 - r3 - r2; f0[2] = r2;
            J[0] = -p[0]; J[1] = p[2] * y[2]; J[2] = p[2] * y[1];
            J[3] = p[0]; J[4] = -p[2] * y[2] - 2.0 * p[1] * y[1]; J[5] = -p[2] * y[1];
            J[7] = 2.0 * p[1] * y[1];
        } else {
            double ad = p[0], lam = p[1], bnl = p[2], frc = p[3];
            double inv_d = 1.0 / (double)D, gmf = (D > 2u) ? (0.25 * ad * inv_d) : 0.0;
            double ysum = 0.0;
            for (uint32_t j = 0u; j < D; j++) ysum += y[j];
            for (uint32_t i = 0u; i < D; i++) {
                double r = (double)(i + 1u) * inv_d, di = lam * r * r;
                double lap = -2.0 * y[i] + (i > 0u ? y[i - 1u] : 0.0) +
                             (i + 1u < D ? y[i + 1u] : 0.0);
                f0[i] = -di * y[i] + ad * lap - gmf * ysum - bnl * y[i] * y[i] * y[i] +
                        (i == 0u ? frc : 0.0);
                for (uint32_t j = 0u; j < D; j++) J[i * D + j] = -gmf;
                J[i * D + i] += -di - 2.0 * ad - 3.0 * bnl * y[i] * y[i];
                if (i > 0u) J[i * D + i - 1u] += ad;
                if (i + 1u < D) J[i * D + i + 1u] += ad;
            }
        }
        for (uint32_t i = 0u; i < D; i++) {
            for (uint32_t j = 0u; j < D; j++) {
                W[i * D + j] = (i == j ? 1.0 : 0.0) - gh * J[i * D + j];
            }
            rhs[i] = gh * f0[i];
        }
        ref_lu_solve_d(D, W, rhs, u1);
        for (uint32_t i = 0u; i < D; i++) yt[i] = y[i] + A21 * u1[i];
        if (sys == BM_ODE_STIFF_ROBERTSON) {
            double r1 = p[0] * yt[0], r2 = p[1] * yt[1] * yt[1], r3 = p[2] * yt[1] * yt[2];
            f2[0] = -r1 + r3; f2[1] = r1 - r3 - r2; f2[2] = r2;
        } else {
            double ad = p[0], lam = p[1], bnl = p[2], frc = p[3];
            double inv_d = 1.0 / (double)D, gmf = (D > 2u) ? (0.25 * ad * inv_d) : 0.0;
            double ysum = 0.0;
            for (uint32_t j = 0u; j < D; j++) ysum += yt[j];
            for (uint32_t i = 0u; i < D; i++) {
                double r = (double)(i + 1u) * inv_d, di = lam * r * r;
                double lap = -2.0 * yt[i] + (i > 0u ? yt[i - 1u] : 0.0) +
                             (i + 1u < D ? yt[i + 1u] : 0.0);
                f2[i] = -di * yt[i] + ad * lap - gmf * ysum - bnl * yt[i] * yt[i] * yt[i] +
                        (i == 0u ? frc : 0.0);
            }
        }
        for (uint32_t i = 0u; i < D; i++) rhs[i] = gh * f2[i] + GC21 * u1[i];
        ref_lu_solve_d(D, W, rhs, u2);
        for (uint32_t i = 0u; i < D; i++) yt[i] = y[i] + A31 * u1[i] + A32 * u2[i];
        if (sys == BM_ODE_STIFF_ROBERTSON) {
            double r1 = p[0] * yt[0], r2 = p[1] * yt[1] * yt[1], r3 = p[2] * yt[1] * yt[2];
            f3[0] = -r1 + r3; f3[1] = r1 - r3 - r2; f3[2] = r2;
        } else {
            double ad = p[0], lam = p[1], bnl = p[2], frc = p[3];
            double inv_d = 1.0 / (double)D, gmf = (D > 2u) ? (0.25 * ad * inv_d) : 0.0;
            double ysum = 0.0;
            for (uint32_t j = 0u; j < D; j++) ysum += yt[j];
            for (uint32_t i = 0u; i < D; i++) {
                double r = (double)(i + 1u) * inv_d, di = lam * r * r;
                double lap = -2.0 * yt[i] + (i > 0u ? yt[i - 1u] : 0.0) +
                             (i + 1u < D ? yt[i + 1u] : 0.0);
                f3[i] = -di * yt[i] + ad * lap - gmf * ysum - bnl * yt[i] * yt[i] * yt[i] +
                        (i == 0u ? frc : 0.0);
            }
        }
        for (uint32_t i = 0u; i < D; i++) rhs[i] = gh * f3[i] + GC31 * u1[i] + GC32 * u2[i];
        ref_lu_solve_d(D, W, rhs, u3);
        for (uint32_t i = 0u; i < D; i++) {
            rhs[i] = gh * f3[i] + GC41 * u1[i] + GC42 * u2[i] + GC43 * u3[i];
        }
        ref_lu_solve_d(D, W, rhs, u4);
        double e2 = 0.0;
        for (uint32_t i = 0u; i < D; i++) {
            yn[i] = y[i] + M[0] * u1[i] + M[1] * u2[i] + M[2] * u3[i] + M[3] * u4[i];
            double e = E[0] * u1[i] + E[1] * u2[i] + E[2] * u3[i] + E[3] * u4[i];
            double sc = atol + rtol * fmax(fabs(y[i]), fabs(yn[i]));
            double r = e / sc;
            e2 += r * r;
        }
        double err = sqrt(e2 / (double)D);
        if (err <= 1.0) {
            t = last ? t1 : (t + hs);
            memcpy(y, yn, D * sizeof(double));
            if (last) break;
            h *= fmin(5.0, fmax(0.2, err > 1e-16 ? 0.9 * pow(err, -0.25) : 5.0));
        } else {
            h *= fmax(0.1, fmin(0.5, 0.9 * pow(err, -0.25)));
        }
    }
    memcpy(out, y, D * sizeof(double));
}

// ---------------------------------------------------------------------------
// Zero-Malloc Preallocated CPU & Apple Accelerate Baselines
// ---------------------------------------------------------------------------

static void cpu_kepler_dopri5_range(const float *y0, const float *sp,
                                    float *y1, uint32_t b0, uint32_t b1,
                                    float t1, float rtol, float atol,
                                    uint32_t max_steps)
{
    static const float A[7][6] = {
        {0, 0, 0, 0, 0, 0},
        {0.2f, 0, 0, 0, 0, 0},
        {3.0f / 40.0f, 9.0f / 40.0f, 0, 0, 0, 0},
        {44.0f / 45.0f, -56.0f / 15.0f, 32.0f / 9.0f, 0, 0, 0},
        {19372.0f / 6561.0f, -25360.0f / 2187.0f, 64448.0f / 6561.0f,
         -212.0f / 729.0f, 0, 0},
        {9017.0f / 3168.0f, -355.0f / 33.0f, 46732.0f / 5247.0f, 49.0f / 176.0f,
         -5103.0f / 18656.0f, 0},
        {35.0f / 384.0f, 0.0f, 500.0f / 1113.0f, 125.0f / 192.0f,
         -2187.0f / 6784.0f, 11.0f / 84.0f},
    };
    static const float E[7] = {71.0f / 57600.0f,    0.0f,
                               -71.0f / 16695.0f,   71.0f / 1920.0f,
                               -17253.0f / 339200.0f, 22.0f / 525.0f,
                               -1.0f / 40.0f};
    for (uint32_t b = b0; b < b1; b++) {
        const float *p = sp + (size_t)b * 4u;
        float mu = p[0], eps2 = p[1] * p[1], j2 = p[2], drag = p[3];
        float y[4], yt[4], k[7][4];
        memcpy(y, y0 + (size_t)b * 4u, 16u);
#define KEP_F(Y, K)                                                            \
    do {                                                                       \
        float r2 = (Y)[0] * (Y)[0] + (Y)[1] * (Y)[1] + eps2;                   \
        float ir = 1.0f / sqrtf(r2), ir2 = ir * ir;                            \
        float fac = -mu * ir2 * ir * (1.0f + 1.5f * j2 * ir2);                 \
        (K)[0] = (Y)[2]; (K)[1] = (Y)[3];                                      \
        (K)[2] = fac * (Y)[0] - drag * (Y)[2];                                 \
        (K)[3] = fac * (Y)[1] - drag * (Y)[3];                                 \
    } while (0)
        KEP_F(y, k[0]);
        float t = 0.0f, h = fminf(0.01f * t1, 0.25f), err_prev = 1e-4f;
        int prev_rej = 0;
        for (uint32_t it = 0u; it < max_steps && t < t1; it++) {
            float rem = t1 - t;
            int last = 0;
            float hs = h;
            if (hs >= rem) { hs = rem; last = 1; }
            for (int s = 1; s <= 6; s++) {
                for (int d = 0; d < 4; d++) {
                    float a = y[d];
                    for (int j = 0; j < s; j++) a = fmaf(hs * A[s][j], k[j][d], a);
                    yt[d] = a;
                }
                KEP_F(yt, k[s]);
            }
            float e2 = 0.0f;
            for (int d = 0; d < 4; d++) {
                float e = 0.0f;
                for (int s = 0; s < 7; s++) e = fmaf(E[s], k[s][d], e);
                float sc = fmaf(rtol, fmaxf(fabsf(y[d]), fabsf(yt[d])), atol);
                float r = (hs * e) / sc;
                e2 = fmaf(r, r, e2);
            }
            float err = sqrtf(e2 * 0.25f);
            if (err <= 1.0f) {
                t = last ? t1 : (t + hs);
                memcpy(y, yt, 16u);
                memcpy(k[0], k[6], 16u);
                if (last) break;
                float fac = (err > 1e-10f)
                                ? (0.9f * powf(err, -0.14f) *
                                   powf(err_prev, 0.08f))
                                : 5.0f;
                if (prev_rej && fac > 1.0f) fac = 1.0f;
                h = fminf(0.25f, fmaxf(1e-6f, hs * fminf(5.0f, fmaxf(0.2f, fac))));
                err_prev = fmaxf(err, 1e-4f);
                prev_rej = 0;
            } else {
                float fac = 0.9f * powf(err, -0.2f);
                h = fmaxf(1e-6f, hs * fminf(0.9f, fmaxf(0.2f, fac)));
                prev_rej = 1;
            }
        }
#undef KEP_F
        memcpy(y1 + (size_t)b * 4u, y, 16u);
    }
}

static void cpu_lorenz_tsit5_range(const float *y0, const float *sp, float *y1,
                                   uint32_t b0, uint32_t b1, float t1,
                                   float rtol, float atol, uint32_t max_steps)
{
    static const float A[7][6] = {
        {0, 0, 0, 0, 0, 0},
        {0.161f, 0, 0, 0, 0, 0},
        {-0.008480655492356989f, 0.335480655492357f, 0, 0, 0, 0},
        {2.8971530571054935f, -6.359448489975075f, 4.3622954328695815f, 0, 0, 0},
        {5.325864828439257f, -11.748883564062828f, 7.4955393428898365f,
         -0.09249506636175525f, 0, 0},
        {5.86145544294642f, -12.92096931784711f, 8.159367898576159f,
         -0.071584973281401f, -0.028269050394068383f, 0},
        {0.09646076681806523f, 0.01f, 0.4798896504144996f, 1.379008574103742f,
         -3.290069515436081f, 2.324710524099774f},
    };
    static const float E[7] = {0.001780011052226f,  0.000816434459657f,
                               -0.007880878010262f, 0.144711007173263f,
                               -0.582357165452555f, 0.458082105929187f,
                               -1.0f / 66.0f};
    for (uint32_t b = b0; b < b1; b++) {
        const float *p = sp + (size_t)b * 4u;
        float sg = p[0], rh = p[1], bt = p[2], fr = p[3];
        float y[3], yt[3], k[7][3];
        memcpy(y, y0 + (size_t)b * 3u, 12u);
#define LOR_F(Y, K)                                                            \
    do {                                                                       \
        (K)[0] = sg * ((Y)[1] - (Y)[0]);                                       \
        (K)[1] = (Y)[0] * (rh - (Y)[2]) - (Y)[1];                              \
        (K)[2] = (Y)[0] * (Y)[1] - bt * (Y)[2] + fr;                           \
    } while (0)
        LOR_F(y, k[0]);
        float t = 0.0f, h = 0.015f, err_prev = 1e-4f;
        int prev_rej = 0;
        for (uint32_t it = 0u; it < max_steps && t < t1; it++) {
            float rem = t1 - t;
            int last = 0;
            float hs = h;
            if (hs >= rem) { hs = rem; last = 1; }
            for (int s = 1; s <= 6; s++) {
                for (int d = 0; d < 3; d++) {
                    float a = y[d];
                    for (int j = 0; j < s; j++) a = fmaf(hs * A[s][j], k[j][d], a);
                    yt[d] = a;
                }
                LOR_F(yt, k[s]);
            }
            float e2 = 0.0f;
            for (int d = 0; d < 3; d++) {
                float e = 0.0f;
                for (int s = 0; s < 7; s++) e = fmaf(E[s], k[s][d], e);
                float sc = fmaf(rtol, fmaxf(fabsf(y[d]), fabsf(yt[d])), atol);
                float r = (hs * e) / sc;
                e2 = fmaf(r, r, e2);
            }
            float err = sqrtf(e2 * (1.0f / 3.0f));
            if (err <= 1.0f) {
                t = last ? t1 : (t + hs);
                memcpy(y, yt, 12u);
                memcpy(k[0], k[6], 12u);
                if (last) break;
                float fac = (err > 1e-10f)
                                ? (0.9f * powf(err, -0.14f) *
                                   powf(err_prev, 0.08f))
                                : 5.0f;
                if (prev_rej && fac > 1.0f) fac = 1.0f;
                h = fminf(0.1f, fmaxf(1e-6f, hs * fminf(5.0f, fmaxf(0.2f, fac))));
                err_prev = fmaxf(err, 1e-4f);
                prev_rej = 0;
            } else {
                float fac = 0.9f * powf(err, -0.2f);
                h = fmaxf(1e-6f, hs * fminf(0.9f, fmaxf(0.2f, fac)));
                prev_rej = 1;
            }
        }
#undef LOR_F
        memcpy(y1 + (size_t)b * 3u, y, 12u);
    }
}

static void lu_factor_f(uint32_t D, float *A, uint32_t *piv)
{
    for (uint32_t i = 0u; i < D; i++) piv[i] = i;
    for (uint32_t k = 0u; k < D; k++) {
        uint32_t p = k;
        float mx = fabsf(A[k * D + k]);
        for (uint32_t i = k + 1u; i < D; i++) {
            float v = fabsf(A[i * D + k]);
            if (v > mx) { mx = v; p = i; }
        }
        if (p != k) {
            for (uint32_t j = 0u; j < D; j++) {
                float t = A[k * D + j]; A[k * D + j] = A[p * D + j]; A[p * D + j] = t;
            }
            uint32_t tp = piv[k]; piv[k] = piv[p]; piv[p] = tp;
        }
        float inv = 1.0f / A[k * D + k];
        for (uint32_t i = k + 1u; i < D; i++) {
            float f = A[i * D + k] * inv;
            A[i * D + k] = f;
            for (uint32_t j = k + 1u; j < D; j++) {
                A[i * D + j] = fmaf(-f, A[k * D + j], A[i * D + j]);
            }
        }
    }
}

static void lu_solve_f(uint32_t D, const float *LU, const uint32_t *piv,
                       const float *rhs, float *x)
{
    for (uint32_t i = 0u; i < D; i++) x[i] = rhs[piv[i]];
    for (uint32_t i = 1u; i < D; i++) {
        float s = x[i];
        for (uint32_t j = 0u; j < i; j++) s = fmaf(-LU[i * D + j], x[j], s);
        x[i] = s;
    }
    for (int i = (int)D - 1; i >= 0; i--) {
        float s = x[i];
        for (uint32_t j = (uint32_t)i + 1u; j < D; j++) {
            s = fmaf(-LU[(uint32_t)i * D + j], x[j], s);
        }
        x[i] = s / LU[(uint32_t)i * D + (uint32_t)i];
    }
}

static void cpu_stiff_ros4_range(bm_ode_stiff_system sys, uint32_t D,
                                 int use_lapack, const float *y0,
                                 const float *sp, float *y1, uint32_t b0,
                                 uint32_t b1, float t1, float h_init,
                                 float h_max, float rtol, float atol,
                                 uint32_t max_steps)
{
    static const float GAM = 0.5728160624821349f;
    static const float A21 = 0.8728805505791732f;
    static const float A31 = 1.9720830308888724f;
    static const float A32 = 1.8033558460910550f;
    static const float GC21 = -1.2707097969391163f;
    static const float GC31 = 0.4461973096456187f;
    static const float GC32 = 1.9706910157504160f;
    static const float GC41 = -0.6689412265712331f;
    static const float GC42 = -0.1675660883592675f;
    static const float GC43 = -0.4644151073362930f;
    static const float M[4] = {1.9774068847011890f, 1.2256166485277937f,
                               0.1509176638499386f, 0.7923798986815752f};
    static const float E[4] = {0.2177464135953893f, 0.2419884699642180f,
                               -0.1255971949000476f, 0.7923798986815752f};
    const float inv_d = 1.0f / (float)D;
    __LAPACK_int ld = (__LAPACK_int)D, nrhs1 = 1, info = 0;
    char trans_t = 'T'; // row-major matrix passed as col-major transpose!
    for (uint32_t b = b0; b < b1; b++) {
        const float *p = sp + (size_t)b * 4u;
        float y[32], yn[32], f0[32], f2[32], f3[32], u1[32], u2[32], u3[32],
            u4[32], rhs[32], yt[32], W[32 * 32];
        uint32_t piv[32];
        __LAPACK_int ipiv[32];
        memcpy(y, y0 + (size_t)b * D, D * sizeof(float));
        float t = 0.0f, h = h_init;
        int prev_rej = 0;
        for (uint32_t it = 0u; it < max_steps && t < t1; it++) {
            float rem = t1 - t;
            int last = 0;
            float hs = h;
            if (hs >= rem) { hs = rem; last = 1; }
            float gh = GAM * hs;
            if (sys == BM_ODE_STIFF_ROBERTSON) {
                float r1 = p[0] * y[0], r2 = p[1] * y[1] * y[1], r3 = p[2] * y[1] * y[2];
                f0[0] = -r1 + r3; f0[1] = r1 - r3 - r2; f0[2] = r2;
                W[0] = 1.0f + gh * p[0]; W[1] = -gh * p[2] * y[2]; W[2] = -gh * p[2] * y[1];
                W[3] = -gh * p[0]; W[4] = 1.0f + gh * (p[2] * y[2] + 2.0f * p[1] * y[1]); W[5] = gh * p[2] * y[1];
                W[6] = 0.0f; W[7] = -gh * 2.0f * p[1] * y[1]; W[8] = 1.0f;
            } else {
                float ad = p[0], lam = p[1], bnl = p[2], frc = p[3];
                float gmf = (D > 2u) ? (0.25f * ad * inv_d) : 0.0f;
                float ysum = 0.0f;
                for (uint32_t j = 0u; j < D; j++) ysum += y[j];
                for (uint32_t i = 0u; i < D; i++) {
                    float r = (float)(i + 1u) * inv_d, di = lam * r * r;
                    float lap = -2.0f * y[i] + (i > 0u ? y[i - 1u] : 0.0f) +
                                (i + 1u < D ? y[i + 1u] : 0.0f);
                    f0[i] = -di * y[i] + ad * lap - gmf * ysum - bnl * y[i] * y[i] * y[i] +
                            (i == 0u ? frc : 0.0f);
                    for (uint32_t j = 0u; j < D; j++) W[i * D + j] = gh * gmf;
                    W[i * D + i] += 1.0f + gh * (di + 2.0f * ad + 3.0f * bnl * y[i] * y[i]);
                    if (i > 0u) W[i * D + i - 1u] -= gh * ad;
                    if (i + 1u < D) W[i * D + i + 1u] -= gh * ad;
                }
            }
            if (use_lapack) {
                sgetrf_(&ld, &ld, W, &ld, ipiv, &info);
                for (uint32_t i = 0u; i < D; i++) u1[i] = gh * f0[i];
                sgetrs_(&trans_t, &ld, &nrhs1, W, &ld, ipiv, u1, &ld, &info);
            } else {
                lu_factor_f(D, W, piv);
                for (uint32_t i = 0u; i < D; i++) rhs[i] = gh * f0[i];
                lu_solve_f(D, W, piv, rhs, u1);
            }
            for (uint32_t i = 0u; i < D; i++) yt[i] = fmaf(A21, u1[i], y[i]);
            if (sys == BM_ODE_STIFF_ROBERTSON) {
                float r1 = p[0] * yt[0], r2 = p[1] * yt[1] * yt[1], r3 = p[2] * yt[1] * yt[2];
                f2[0] = -r1 + r3; f2[1] = r1 - r3 - r2; f2[2] = r2;
            } else {
                float ad = p[0], lam = p[1], bnl = p[2], frc = p[3];
                float gmf = (D > 2u) ? (0.25f * ad * inv_d) : 0.0f;
                float ysum = 0.0f;
                for (uint32_t j = 0u; j < D; j++) ysum += yt[j];
                for (uint32_t i = 0u; i < D; i++) {
                    float r = (float)(i + 1u) * inv_d, di = lam * r * r;
                    float lap = -2.0f * yt[i] + (i > 0u ? yt[i - 1u] : 0.0f) +
                                (i + 1u < D ? yt[i + 1u] : 0.0f);
                    f2[i] = -di * yt[i] + ad * lap - gmf * ysum - bnl * yt[i] * yt[i] * yt[i] +
                            (i == 0u ? frc : 0.0f);
                }
            }
            if (use_lapack) {
                for (uint32_t i = 0u; i < D; i++) u2[i] = fmaf(GC21, u1[i], gh * f2[i]);
                sgetrs_(&trans_t, &ld, &nrhs1, W, &ld, ipiv, u2, &ld, &info);
            } else {
                for (uint32_t i = 0u; i < D; i++) rhs[i] = fmaf(GC21, u1[i], gh * f2[i]);
                lu_solve_f(D, W, piv, rhs, u2);
            }
            for (uint32_t i = 0u; i < D; i++) yt[i] = fmaf(A32, u2[i], fmaf(A31, u1[i], y[i]));
            if (sys == BM_ODE_STIFF_ROBERTSON) {
                float r1 = p[0] * yt[0], r2 = p[1] * yt[1] * yt[1], r3 = p[2] * yt[1] * yt[2];
                f3[0] = -r1 + r3; f3[1] = r1 - r3 - r2; f3[2] = r2;
            } else {
                float ad = p[0], lam = p[1], bnl = p[2], frc = p[3];
                float gmf = (D > 2u) ? (0.25f * ad * inv_d) : 0.0f;
                float ysum = 0.0f;
                for (uint32_t j = 0u; j < D; j++) ysum += yt[j];
                for (uint32_t i = 0u; i < D; i++) {
                    float r = (float)(i + 1u) * inv_d, di = lam * r * r;
                    float lap = -2.0f * yt[i] + (i > 0u ? yt[i - 1u] : 0.0f) +
                                (i + 1u < D ? yt[i + 1u] : 0.0f);
                    f3[i] = -di * yt[i] + ad * lap - gmf * ysum - bnl * yt[i] * yt[i] * yt[i] +
                            (i == 0u ? frc : 0.0f);
                }
            }
            if (use_lapack) {
                for (uint32_t i = 0u; i < D; i++) {
                    u3[i] = fmaf(GC32, u2[i], fmaf(GC31, u1[i], gh * f3[i]));
                    u4[i] = fmaf(GC42, u2[i], fmaf(GC41, u1[i], gh * f3[i]));
                }
                sgetrs_(&trans_t, &ld, &nrhs1, W, &ld, ipiv, u3, &ld, &info);
                for (uint32_t i = 0u; i < D; i++) u4[i] = fmaf(GC43, u3[i], u4[i]);
                sgetrs_(&trans_t, &ld, &nrhs1, W, &ld, ipiv, u4, &ld, &info);
            } else {
                for (uint32_t i = 0u; i < D; i++) {
                    rhs[i] = fmaf(GC32, u2[i], fmaf(GC31, u1[i], gh * f3[i]));
                }
                lu_solve_f(D, W, piv, rhs, u3);
                for (uint32_t i = 0u; i < D; i++) {
                    rhs[i] = fmaf(GC43, u3[i], fmaf(GC42, u2[i], fmaf(GC41, u1[i], gh * f3[i])));
                }
                lu_solve_f(D, W, piv, rhs, u4);
            }
            float e2 = 0.0f;
            for (uint32_t i = 0u; i < D; i++) {
                yn[i] = y[i] + M[0] * u1[i] + M[1] * u2[i] + M[2] * u3[i] + M[3] * u4[i];
                float e = E[0] * u1[i] + E[1] * u2[i] + E[2] * u3[i] + E[3] * u4[i];
                float sc = fmaf(rtol, fmaxf(fabsf(y[i]), fabsf(yn[i])), atol);
                float r = e / sc;
                e2 = fmaf(r, r, e2);
            }
            float err = sqrtf(e2 * inv_d);
            if (err <= 1.0f) {
                t = last ? t1 : (t + hs);
                memcpy(y, yn, D * sizeof(float));
                if (last) break;
                float fac = (err > 1e-10f) ? (0.9f * powf(err, -0.25f)) : 5.0f;
                if (prev_rej && fac > 1.0f) fac = 1.0f;
                h = fminf(h_max, fmaxf(1e-7f, hs * fminf(5.0f, fmaxf(0.2f, fac))));
                prev_rej = 0;
            } else {
                float fac = 0.9f * powf(err, -0.25f);
                h = fmaxf(1e-7f, hs * fminf(0.5f, fmaxf(0.1f, fac)));
                prev_rej = 1;
            }
        }
        memcpy(y1 + (size_t)b * D, y, D * sizeof(float));
    }
}

// Preallocated 10-core Apple Accelerate (cblas_sgemm + vvtanhf) Neural-ODE Adjoint
static void accel_adjoint_rk4(uint32_t B, uint32_t D, uint32_t N, float t0,
                              float t1, const float *z0, const float *target,
                              const float *w, float *z1_out, float *dz0_out,
                              float *dw_out, float *loss_out, float *scratch,
                              size_t thr_stride, double *dw_thr,
                              double *loss_thr)
{
    const uint32_t H = D;
    const size_t np = bm_ode_mlp_weight_count(D, H);
    const float *w1 = w;
    const float *wt = w1 + (size_t)H * D;
    const float *b1 = wt + H;
    const float *w2 = b1 + H;
    const float *b2 = w2 + (size_t)D * H;
    const float dt = (t1 - t0) / (float)N;
    const float hb = -dt;
    const float inv_bd = 1.0f / ((float)B * (float)D);
    const uint32_t n_thr = ODEVS_CPU_THREADS;

    dispatch_apply(n_thr, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0),
                   ^(size_t tid) {
        uint32_t lo = (uint32_t)(((uint64_t)B * tid) / n_thr);
        uint32_t hi = (uint32_t)(((uint64_t)B * (tid + 1u)) / n_thr);
        double *ldw = dw_thr + tid * np;
        memset(ldw, 0, np * sizeof(double));
        loss_thr[tid] = 0.0;
        if (lo >= hi) return;
        const uint32_t m = hi - lo;
        const int mi = (int)m, di = (int)D, hi_i = (int)H;
        const int m_h = (int)(m * H);
        float *base = scratch + tid * thr_stride;
        float *Z = base;
        float *Zt = Z + (size_t)m * D;
        float *A = Zt + (size_t)m * D;
        float *At = A + (size_t)m * D;
        float *Ha = At + (size_t)m * D;
        float *G1 = Ha + (size_t)m * H;
        float *K1 = G1 + (size_t)m * H;
        float *K2 = K1 + (size_t)m * D;
        float *K3 = K2 + (size_t)m * D;
        float *K4 = K3 + (size_t)m * D;
        float *L1 = K4 + (size_t)m * D;
        float *L2 = L1 + (size_t)m * D;
        float *L3 = L2 + (size_t)m * D;
        float *L4 = L3 + (size_t)m * D;
        float *dW1 = L4 + (size_t)m * D;
        float *dW2 = dW1 + (size_t)H * D;
        double *l_w1 = ldw;
        double *l_wt = l_w1 + (size_t)H * D;
        double *l_b1 = l_wt + H;
        double *l_w2 = l_b1 + H;
        double *l_b2 = l_w2 + (size_t)D * H;

        memcpy(Z, z0 + (size_t)lo * D, (size_t)m * D * sizeof(float));

#define ACCEL_FWD(ZIN, TVAL, FOUT)                                             \
    do {                                                                       \
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, mi, hi_i, di,     \
                    1.0f, (ZIN), di, w1, di, 0.0f, Ha, hi_i);                  \
        for (uint32_t r = 0u; r < m; r++) {                                    \
            float *row = Ha + (size_t)r * H;                                   \
            for (uint32_t j = 0u; j < H; j++) row[j] += b1[j] + wt[j] * (TVAL);\
        }                                                                      \
        vvtanhf(Ha, Ha, &m_h);                                                 \
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, mi, di, hi_i,     \
                    1.0f, Ha, hi_i, w2, hi_i, 0.0f, (FOUT), di);               \
        for (uint32_t r = 0u; r < m; r++) {                                    \
            float *row = (FOUT) + (size_t)r * D;                               \
            for (uint32_t d = 0u; d < D; d++) row[d] += b2[d];                 \
        }                                                                      \
    } while (0)

        for (uint32_t st = 0u; st < N; st++) {
            float t = fmaf((float)st, dt, t0);
            ACCEL_FWD(Z, t, K1);
            for (size_t i = 0u; i < (size_t)m * D; i++) Zt[i] = fmaf(0.5f * dt, K1[i], Z[i]);
            ACCEL_FWD(Zt, t + 0.5f * dt, K2);
            for (size_t i = 0u; i < (size_t)m * D; i++) Zt[i] = fmaf(0.5f * dt, K2[i], Z[i]);
            ACCEL_FWD(Zt, t + 0.5f * dt, K3);
            for (size_t i = 0u; i < (size_t)m * D; i++) Zt[i] = fmaf(dt, K3[i], Z[i]);
            ACCEL_FWD(Zt, t + dt, K4);
            for (size_t i = 0u; i < (size_t)m * D; i++) {
                Z[i] += (dt * (1.0f / 6.0f)) * (K1[i] + 2.0f * K2[i] + 2.0f * K3[i] + K4[i]);
            }
        }
        memcpy(z1_out + (size_t)lo * D, Z, (size_t)m * D * sizeof(float));
        double lsum = 0.0;
        const float *tptr = target + (size_t)lo * D;
        for (size_t i = 0u; i < (size_t)m * D; i++) {
            float diff = Z[i] - tptr[i];
            lsum += 0.5 * (double)diff * (double)diff;
            A[i] = diff * inv_bd;
        }
        loss_thr[tid] = lsum * (double)inv_bd;

#define ACCEL_VJP(ZIN, AIN, TVAL, FOUT, AOUT, WGT)                             \
    do {                                                                       \
        ACCEL_FWD((ZIN), (TVAL), (FOUT));                                      \
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, mi, hi_i, di,   \
                    1.0f, (AIN), di, w2, hi_i, 0.0f, G1, hi_i);                \
        for (size_t i = 0u; i < (size_t)m * H; i++) {                          \
            G1[i] *= (1.0f - Ha[i] * Ha[i]);                                   \
        }                                                                      \
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, mi, di, hi_i,   \
                    -1.0f, G1, hi_i, w1, di, 0.0f, (AOUT), di);                \
        const float sc_w = -(WGT);                                             \
        cblas_sgemm(CblasRowMajor, CblasTrans, CblasNoTrans, di, hi_i, mi,     \
                    sc_w, (AIN), di, Ha, hi_i, 0.0f, dW2, hi_i);               \
        cblas_sgemm(CblasRowMajor, CblasTrans, CblasNoTrans, hi_i, di, mi,     \
                    sc_w, G1, hi_i, (ZIN), di, 0.0f, dW1, di);                 \
        for (size_t i = 0u; i < (size_t)D * H; i++) l_w2[i] += (double)dW2[i]; \
        for (size_t i = 0u; i < (size_t)H * D; i++) l_w1[i] += (double)dW1[i]; \
        for (uint32_t d = 0u; d < D; d++) {                                    \
            double s = 0.0;                                                    \
            for (uint32_t r = 0u; r < m; r++) s += (double)(AIN)[(size_t)r * D + d];\
            l_b2[d] += (double)sc_w * s;                                       \
        }                                                                      \
        for (uint32_t j = 0u; j < H; j++) {                                    \
            double s = 0.0;                                                    \
            for (uint32_t r = 0u; r < m; r++) s += (double)G1[(size_t)r * H + j];\
            l_b1[j] += (double)sc_w * s;                                       \
            l_wt[j] += (double)sc_w * (double)(TVAL) * s;                      \
        }                                                                      \
    } while (0)

        for (int st = (int)N - 1; st >= 0; st--) {
            float ts = fmaf((float)(st + 1), dt, t0);
            ACCEL_VJP(Z, A, ts, K1, L1, hb * (1.0f / 6.0f));
            for (size_t i = 0u; i < (size_t)m * D; i++) {
                Zt[i] = fmaf(0.5f * hb, K1[i], Z[i]);
                At[i] = fmaf(0.5f * hb, L1[i], A[i]);
            }
            ACCEL_VJP(Zt, At, ts + 0.5f * hb, K2, L2, hb * (1.0f / 3.0f));
            for (size_t i = 0u; i < (size_t)m * D; i++) {
                Zt[i] = fmaf(0.5f * hb, K2[i], Z[i]);
                At[i] = fmaf(0.5f * hb, L2[i], A[i]);
            }
            ACCEL_VJP(Zt, At, ts + 0.5f * hb, K3, L3, hb * (1.0f / 3.0f));
            for (size_t i = 0u; i < (size_t)m * D; i++) {
                Zt[i] = fmaf(hb, K3[i], Z[i]);
                At[i] = fmaf(hb, L3[i], A[i]);
            }
            ACCEL_VJP(Zt, At, ts + hb, K4, L4, hb * (1.0f / 6.0f));
            for (size_t i = 0u; i < (size_t)m * D; i++) {
                Z[i] += (hb * (1.0f / 6.0f)) * (K1[i] + 2.0f * K2[i] + 2.0f * K3[i] + K4[i]);
                A[i] += (hb * (1.0f / 6.0f)) * (L1[i] + 2.0f * L2[i] + 2.0f * L3[i] + L4[i]);
            }
        }
        memcpy(dz0_out + (size_t)lo * D, A, (size_t)m * D * sizeof(float));
#undef ACCEL_FWD
#undef ACCEL_VJP
    });

    double tot_loss = 0.0;
    for (uint32_t t = 0u; t < n_thr; t++) tot_loss += loss_thr[t];
    *loss_out = (float)tot_loss;
    for (size_t i = 0u; i < np; i++) {
        double s = 0.0;
        for (uint32_t t = 0u; t < n_thr; t++) s += dw_thr[t * np + i];
        dw_out[i] = (float)s;
    }
}

// 10-core Apple Accelerate vForce + Philox4x32-10 Antithetic Milstein GBM
static inline void philox4_u32(uint32_t c0, uint32_t c1, uint32_t k0,
                               uint32_t k1, uint32_t out[4])
{
    uint32_t c2 = 0u, c3 = 0u;
    for (int s = 0; s < 10; s++) {
        uint64_t p0 = (uint64_t)0xD2511F53u * (uint64_t)c0;
        uint64_t p1 = (uint64_t)0xCD9E8D57u * (uint64_t)c2;
        uint32_t n0 = (uint32_t)(p1 >> 32) ^ c1 ^ k0;
        uint32_t n1 = (uint32_t)p1;
        uint32_t n2 = (uint32_t)(p0 >> 32) ^ c3 ^ k1;
        uint32_t n3 = (uint32_t)p0;
        c0 = n0; c1 = n1; c2 = n2; c3 = n3;
        k0 += 0x9E3779B9u; k1 += 0xBB67AE85u;
    }
    out[0] = c0; out[1] = c1; out[2] = c2; out[3] = c3;
}

static void cpu_sde_milstein_gbm_d4(uint32_t n_paths, uint32_t n_steps,
                                    const float x0[4], const float sp[4],
                                    uint64_t seed, int use_vforce,
                                    float mean_out[4], float cov_out[16])
{
    const uint32_t ng = n_paths >> 1;
    const float dt = 1.0f / (float)n_steps;
    const float sdt = sqrtf(dt);
    const float mu = sp[0], sig = sp[1], kc = sp[2], hs2 = 0.5f * sig * sig;
    const uint32_t k0 = (uint32_t)seed, k1 = (uint32_t)(seed >> 32);
    const uint32_t n_thr = ODEVS_CPU_THREADS;
    double sdx[ODEVS_CPU_THREADS][4];
    double sdxdx[ODEVS_CPU_THREADS][16];
    memset(sdx, 0, sizeof sdx);
    memset(sdxdx, 0, sizeof sdxdx);
    double *sdx_p = &sdx[0][0];
    double *sdxdx_p = &sdxdx[0][0];

    dispatch_apply(n_thr, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0),
                   ^(size_t tid) {
        uint32_t lo = (uint32_t)(((uint64_t)ng * tid) / n_thr);
        uint32_t hi = (uint32_t)(((uint64_t)ng * (tid + 1u)) / n_thr);
        double ldx[4] = {0}, ldxdx[16] = {0};
        if (use_vforce) {
            const uint32_t B = 64u;
            float xp[64][4], xm[64][4];
            float u0a[128], u1a[128], lga[128], sna[128], csa[128], rda[128];
            for (uint32_t g0 = lo; g0 < hi; g0 += B) {
                uint32_t cnt = (hi - g0 < B) ? (hi - g0) : B;
                int cnt2 = (int)(cnt * 2u);
                for (uint32_t i = 0u; i < cnt; i++) {
                    for (int d = 0; d < 4; d++) xp[i][d] = xm[i][d] = x0[d];
                }
                for (uint32_t st = 0u; st < n_steps; st++) {
                    for (uint32_t i = 0u; i < cnt; i++) {
                        uint32_t c[4];
                        philox4_u32(g0 + i, st, k0, k1, c);
                        u0a[2u * i] = fmaf((float)(c[0] >> 9), 0x1.0p-23f, 0x1.0p-24f);
                        u1a[2u * i] = fmaf((float)(c[1] >> 9), 0x1.0p-23f, 0x1.0p-24f) * 6.2831853071795865f;
                        u0a[2u * i + 1u] = fmaf((float)(c[2] >> 9), 0x1.0p-23f, 0x1.0p-24f);
                        u1a[2u * i + 1u] = fmaf((float)(c[3] >> 9), 0x1.0p-23f, 0x1.0p-24f) * 6.2831853071795865f;
                    }
                    vvlogf(lga, u0a, &cnt2);
                    vvsincosf(sna, csa, u1a, &cnt2);
                    for (int j = 0; j < cnt2; j++) lga[j] = -2.0f * lga[j];
                    vvsqrtf(rda, lga, &cnt2);
                    for (uint32_t i = 0u; i < cnt; i++) {
                        float z[4] = {rda[2u * i] * csa[2u * i], rda[2u * i] * sna[2u * i],
                                      rda[2u * i + 1u] * csa[2u * i + 1u],
                                      rda[2u * i + 1u] * sna[2u * i + 1u]};
                        float mxp = 0.25f * (xp[i][0] + xp[i][1] + xp[i][2] + xp[i][3]);
                        float mxm = 0.25f * (xm[i][0] + xm[i][1] + xm[i][2] + xm[i][3]);
                        for (int d = 0; d < 4; d++) {
                            float dw = sdt * z[d];
                            float dw2 = dw * dw - dt;
                            float xpi = xp[i][d], xmi = xm[i][d];
                            xp[i][d] = xpi + (mu * xpi + kc * (mxp - xpi)) * dt +
                                       sig * xpi * dw + hs2 * xpi * dw2;
                            xm[i][d] = xmi + (mu * xmi + kc * (mxm - xmi)) * dt -
                                       sig * xmi * dw + hs2 * xmi * dw2;
                        }
                    }
                }
                for (uint32_t i = 0u; i < cnt; i++) {
                    double dp[4], dm[4];
                    for (int d = 0; d < 4; d++) {
                        dp[d] = (double)xp[i][d] - (double)x0[d];
                        dm[d] = (double)xm[i][d] - (double)x0[d];
                        ldx[d] += dp[d] + dm[d];
                    }
                    for (int a = 0; a < 4; a++) {
                        for (int b = 0; b < 4; b++) {
                            ldxdx[a * 4 + b] += dp[a] * dp[b] + dm[a] * dm[b];
                        }
                    }
                }
            }
        } else {
            for (uint32_t g = lo; g < hi; g++) {
                float xp[4] = {x0[0], x0[1], x0[2], x0[3]};
                float xm[4] = {x0[0], x0[1], x0[2], x0[3]};
                for (uint32_t st = 0u; st < n_steps; st++) {
                    uint32_t c[4];
                    philox4_u32(g, st, k0, k1, c);
                    float u0 = fmaf((float)(c[0] >> 9), 0x1.0p-23f, 0x1.0p-24f);
                    float u1 = fmaf((float)(c[1] >> 9), 0x1.0p-23f, 0x1.0p-24f) * 6.2831853071795865f;
                    float u2 = fmaf((float)(c[2] >> 9), 0x1.0p-23f, 0x1.0p-24f);
                    float u3 = fmaf((float)(c[3] >> 9), 0x1.0p-23f, 0x1.0p-24f) * 6.2831853071795865f;
                    float r0 = sqrtf(-2.0f * logf(u0));
                    float r1 = sqrtf(-2.0f * logf(u2));
                    float z[4] = {r0 * cosf(u1), r0 * sinf(u1), r1 * cosf(u3), r1 * sinf(u3)};
                    float mxp = 0.25f * (xp[0] + xp[1] + xp[2] + xp[3]);
                    float mxm = 0.25f * (xm[0] + xm[1] + xm[2] + xm[3]);
                    for (int d = 0; d < 4; d++) {
                        float dw = sdt * z[d], dw2 = dw * dw - dt;
                        float xpi = xp[d], xmi = xm[d];
                        xp[d] = xpi + (mu * xpi + kc * (mxp - xpi)) * dt +
                                sig * xpi * dw + hs2 * xpi * dw2;
                        xm[d] = xmi + (mu * xmi + kc * (mxm - xmi)) * dt -
                                sig * xmi * dw + hs2 * xmi * dw2;
                    }
                }
                double dp[4], dm[4];
                for (int d = 0; d < 4; d++) {
                    dp[d] = (double)xp[d] - (double)x0[d];
                    dm[d] = (double)xm[d] - (double)x0[d];
                    ldx[d] += dp[d] + dm[d];
                }
                for (int a = 0; a < 4; a++) {
                    for (int b = 0; b < 4; b++) {
                        ldxdx[a * 4 + b] += dp[a] * dp[b] + dm[a] * dm[b];
                    }
                }
            }
        }
        for (int d = 0; d < 4; d++) sdx_p[tid * 4u + (size_t)d] = ldx[d];
        for (int k = 0; k < 16; k++) sdxdx_p[tid * 16u + (size_t)k] = ldxdx[k];
    });
    double tot_dx[4] = {0}, tot_dxdx[16] = {0};
    for (uint32_t t = 0u; t < n_thr; t++) {
        for (int d = 0; d < 4; d++) tot_dx[d] += sdx[t][d];
        for (int k = 0; k < 16; k++) tot_dxdx[k] += sdxdx[t][k];
    }
    double inv_n = 1.0 / (double)n_paths;
    double mdx[4];
    for (int d = 0; d < 4; d++) {
        mdx[d] = tot_dx[d] * inv_n;
        mean_out[d] = (float)((double)x0[d] + mdx[d]);
    }
    for (int a = 0; a < 4; a++) {
        for (int b = 0; b < 4; b++) {
            double cv = tot_dxdx[a * 4 + b] * inv_n - mdx[a] * mdx[b];
            if (a == b && cv < 0.0) cv = 0.0;
            cov_out[a * 4 + b] = (float)cv;
        }
    }
}

// ---------------------------------------------------------------------------
// MPSGraph Bundle Helpers (L1 / L0 / exL1 / exL0 + .ev)
// ---------------------------------------------------------------------------

typedef struct ovs_mps_bundle {
    MPSGraph *g;
    MPSGraphExecutionDescriptor *ed_l1;
    MPSGraphExecutionDescriptor *ed_l0;
    MPSGraphExecutable *ex_l1;
    MPSGraphExecutable *ex_l0;
    NSArray<MPSGraphTensor *> *feed_order;
    NSArray<MPSGraphTensor *> *target_order;
} ovs_mps_bundle;

typedef struct ovs_mps_args {
    NSDictionary<MPSGraphTensor *, MPSGraphTensorData *> *feeds;
    NSDictionary<MPSGraphTensor *, MPSGraphTensorData *> *results;
    NSArray<MPSGraphTensorData *> *ex_l1_in;
    NSArray<MPSGraphTensorData *> *ex_l1_out;
    NSArray<MPSGraphTensorData *> *ex_l0_in;
    NSArray<MPSGraphTensorData *> *ex_l0_out;
} ovs_mps_args;

static void ovs_bundle_clear(ovs_mps_bundle *b)
{
    b->g = nil; b->ed_l1 = nil; b->ed_l0 = nil;
    b->ex_l1 = nil; b->ex_l0 = nil;
    b->feed_order = nil; b->target_order = nil;
}

static void ovs_args_clear(ovs_mps_args *a)
{
    a->feeds = nil; a->results = nil;
    a->ex_l1_in = nil; a->ex_l1_out = nil;
    a->ex_l0_in = nil; a->ex_l0_out = nil;
}

static int ovs_bundle_compile(ovs_mps_bundle *b, MPSGraph *g,
                              NSArray<MPSGraphTensor *> *feeds,
                              NSArray<MPSGraphShapedType *> *feed_types,
                              NSArray<MPSGraphTensor *> *targets)
{
    b->g = g;
    b->feed_order = feeds;
    b->target_order = targets;
    MPSGraphCompilationDescriptor *cd1 = [[MPSGraphCompilationDescriptor alloc] init];
    cd1.optimizationLevel = MPSGraphOptimizationLevel1;
    MPSGraphCompilationDescriptor *cd0 = [[MPSGraphCompilationDescriptor alloc] init];
    cd0.optimizationLevel = MPSGraphOptimizationLevel0;
    b->ed_l1 = [[MPSGraphExecutionDescriptor alloc] init];
    b->ed_l1.compilationDescriptor = cd1;
    b->ed_l0 = [[MPSGraphExecutionDescriptor alloc] init];
    b->ed_l0.compilationDescriptor = cd0;

    NSMutableDictionary<MPSGraphTensor *, MPSGraphShapedType *> *fdict =
        [NSMutableDictionary dictionaryWithCapacity:feeds.count];
    for (NSUInteger i = 0u; i < feeds.count; i++) fdict[feeds[i]] = feed_types[i];
    MPSGraphDevice *mdev = [MPSGraphDevice deviceWithMTLDevice:g_ovs_dev];
    b->ex_l1 = [g compileWithDevice:mdev feeds:fdict targetTensors:targets
                   targetOperations:nil compilationDescriptor:cd1];
    b->ex_l0 = [g compileWithDevice:mdev feeds:fdict targetTensors:targets
                   targetOperations:nil compilationDescriptor:cd0];
    return (b->g != nil);
}

static NSArray<MPSGraphTensorData *> *ovs_map_order(
    NSArray<MPSGraphTensor *> *want, NSArray<MPSGraphTensor *> *src_t,
    NSArray<MPSGraphTensorData *> *src_d)
{
    NSMutableArray<MPSGraphTensorData *> *out =
        [NSMutableArray arrayWithCapacity:want.count];
    for (MPSGraphTensor *wt in want) {
        MPSGraphTensorData *found = nil;
        for (NSUInteger i = 0u; i < src_t.count; i++) {
            if (src_t[i] == wt) { found = src_d[i]; break; }
        }
        if (found == nil) return nil;
        [out addObject:found];
    }
    return out;
}

static void ovs_build_args(const ovs_mps_bundle *b,
                           NSArray<MPSGraphTensorData *> *in_vals,
                           NSArray<MPSGraphTensorData *> *out_vals,
                           ovs_mps_args *dst)
{
    NSMutableDictionary<MPSGraphTensor *, MPSGraphTensorData *> *fd =
        [NSMutableDictionary dictionaryWithCapacity:b->feed_order.count];
    for (NSUInteger i = 0u; i < b->feed_order.count; i++) fd[b->feed_order[i]] = in_vals[i];
    NSMutableDictionary<MPSGraphTensor *, MPSGraphTensorData *> *rd =
        [NSMutableDictionary dictionaryWithCapacity:b->target_order.count];
    for (NSUInteger i = 0u; i < b->target_order.count; i++) rd[b->target_order[i]] = out_vals[i];
    dst->feeds = fd;
    dst->results = rd;
    dst->ex_l1_in = b->ex_l1 ? ovs_map_order(b->ex_l1.feedTensors, b->feed_order, in_vals) : nil;
    dst->ex_l1_out = b->ex_l1 ? ovs_map_order(b->ex_l1.targetTensors, b->target_order, out_vals) : nil;
    dst->ex_l0_in = b->ex_l0 ? ovs_map_order(b->ex_l0.feedTensors, b->feed_order, in_vals) : nil;
    dst->ex_l0_out = b->ex_l0 ? ovs_map_order(b->ex_l0.targetTensors, b->target_order, out_vals) : nil;
}

static bm_status ovs_encode_bundle(MPSCommandBuffer *mcb, const ovs_mps_bundle *b,
                                   const ovs_mps_args *a, odevs_cand c)
{
    if (c == OC_MPSG_L1) {
        [b->g encodeToCommandBuffer:mcb feeds:a->feeds targetOperations:nil
                  resultsDictionary:a->results executionDescriptor:b->ed_l1];
        return BM_OK;
    }
    if (c == OC_MPSG_L0) {
        [b->g encodeToCommandBuffer:mcb feeds:a->feeds targetOperations:nil
                  resultsDictionary:a->results executionDescriptor:b->ed_l0];
        return BM_OK;
    }
    if (c == OC_MPSG_EX_L1) {
        if (!b->ex_l1 || !a->ex_l1_in || !a->ex_l1_out) return BM_ERR_UNSUPPORTED;
        [b->ex_l1 encodeToCommandBuffer:mcb inputsArray:a->ex_l1_in
                           resultsArray:a->ex_l1_out executionDescriptor:nil];
        return BM_OK;
    }
    if (!b->ex_l0 || !a->ex_l0_in || !a->ex_l0_out) return BM_ERR_UNSUPPORTED;
    [b->ex_l0 encodeToCommandBuffer:mcb inputsArray:a->ex_l0_in
                       resultsArray:a->ex_l0_out executionDescriptor:nil];
    return BM_OK;
}

// 1. MPSGraph Batched Kepler4 RK4 (80 steps via forLoopWithNumberOfIterations)
static int build_mpsg_kepler(uint32_t B, float t1, id<MTLBuffer> by0,
                             id<MTLBuffer> bsp, id<MTLBuffer> by1,
                             ovs_mps_bundle *bun, ovs_mps_args *args)
{
    MPSGraph *g = [[MPSGraph alloc] init];
    NSArray<NSNumber *> *sh4 = @[ @(B), @4 ];
    MPSGraphTensor *y0 = [g placeholderWithShape:sh4 dataType:MPSDataTypeFloat32 name:@"y0"];
    MPSGraphTensor *sp = [g placeholderWithShape:sh4 dataType:MPSDataTypeFloat32 name:@"sp"];

    MPSGraphTensor *mu = [g sliceTensor:sp dimension:1 start:0 length:1 name:nil];
    MPSGraphTensor *j2 = [g sliceTensor:sp dimension:1 start:2 length:1 name:nil];
    MPSGraphTensor *c_neg1 = [g constantWithScalar:-1.0 dataType:MPSDataTypeFloat32];
    MPSGraphTensor *c_1p5 = [g constantWithScalar:1.5 dataType:MPSDataTypeFloat32];
    MPSGraphTensor *c_1 = [g constantWithScalar:1.0 dataType:MPSDataTypeFloat32];
    MPSGraphTensor *c_half = [g constantWithScalar:0.5 dataType:MPSDataTypeFloat32];
    MPSGraphTensor *c_2 = [g constantWithScalar:2.0 dataType:MPSDataTypeFloat32];
    MPSGraphTensor *c_dt = [g constantWithScalar:(double)t1 / 80.0 dataType:MPSDataTypeFloat32];
    MPSGraphTensor *c_hdt = [g constantWithScalar:(double)t1 / 160.0 dataType:MPSDataTypeFloat32];
    MPSGraphTensor *c_dt6 = [g constantWithScalar:(double)t1 / 480.0 dataType:MPSDataTypeFloat32];
    MPSGraphTensor *neg_mu = [g multiplicationWithPrimaryTensor:c_neg1 secondaryTensor:mu name:nil];
    MPSGraphTensor *c15_j2 = [g multiplicationWithPrimaryTensor:c_1p5 secondaryTensor:j2 name:nil];

    MPSGraphTensor *(^rhs)(MPSGraphTensor *) = ^MPSGraphTensor *(MPSGraphTensor *y) {
        MPSGraphTensor *pos = [g sliceTensor:y dimension:1 start:0 length:2 name:nil];
        MPSGraphTensor *vel = [g sliceTensor:y dimension:1 start:2 length:2 name:nil];
        MPSGraphTensor *r2 = [g reductionSumWithTensor:[g squareWithTensor:pos name:nil] axes:@[@1] name:nil];
        MPSGraphTensor *ir = [g reciprocalSquareRootWithTensor:r2 name:nil];
        MPSGraphTensor *ir2 = [g squareWithTensor:ir name:nil];
        MPSGraphTensor *fac = [g multiplicationWithPrimaryTensor:[g multiplicationWithPrimaryTensor:neg_mu secondaryTensor:ir2 name:nil]
                                                 secondaryTensor:ir name:nil];
        MPSGraphTensor *j2f = [g additionWithPrimaryTensor:c_1
                                           secondaryTensor:[g multiplicationWithPrimaryTensor:c15_j2 secondaryTensor:ir2 name:nil]
                                                      name:nil];
        MPSGraphTensor *acc = [g multiplicationWithPrimaryTensor:pos
                                                 secondaryTensor:[g multiplicationWithPrimaryTensor:fac secondaryTensor:j2f name:nil]
                                                            name:nil];
        return [g concatTensors:@[vel, acc] dimension:1 name:nil];
    };
    (void)c_half;

    MPSGraphTensor *n_it = [g constantWithScalar:80 dataType:MPSDataTypeInt32];
    NSArray<MPSGraphTensor *> *res = [g forLoopWithNumberOfIterations:n_it
                                                 initialBodyArguments:@[y0]
                                                                 body:^NSArray<MPSGraphTensor *> *(MPSGraphTensor *idx, NSArray<MPSGraphTensor *> *ia) {
        (void)idx;
        MPSGraphTensor *y = ia[0];
        MPSGraphTensor *k1 = rhs(y);
        MPSGraphTensor *y2 = [g additionWithPrimaryTensor:y secondaryTensor:[g multiplicationWithPrimaryTensor:c_hdt secondaryTensor:k1 name:nil] name:nil];
        MPSGraphTensor *k2 = rhs(y2);
        MPSGraphTensor *y3 = [g additionWithPrimaryTensor:y secondaryTensor:[g multiplicationWithPrimaryTensor:c_hdt secondaryTensor:k2 name:nil] name:nil];
        MPSGraphTensor *k3 = rhs(y3);
        MPSGraphTensor *y4 = [g additionWithPrimaryTensor:y secondaryTensor:[g multiplicationWithPrimaryTensor:c_dt secondaryTensor:k3 name:nil] name:nil];
        MPSGraphTensor *k4 = rhs(y4);
        MPSGraphTensor *ks = [g additionWithPrimaryTensor:[g additionWithPrimaryTensor:k1 secondaryTensor:k4 name:nil]
                                          secondaryTensor:[g multiplicationWithPrimaryTensor:c_2 secondaryTensor:[g additionWithPrimaryTensor:k2 secondaryTensor:k3 name:nil] name:nil]
                                                     name:nil];
        MPSGraphTensor *yn = [g additionWithPrimaryTensor:y secondaryTensor:[g multiplicationWithPrimaryTensor:c_dt6 secondaryTensor:ks name:nil] name:nil];
        return @[yn];
    } name:@"kepler_loop"];

    MPSGraphShapedType *st4 = [[MPSGraphShapedType alloc] initWithShape:sh4 dataType:MPSDataTypeFloat32];
    if (!ovs_bundle_compile(bun, g, @[y0, sp], @[st4, st4], @[res[0]])) return 0;
    MPSGraphTensorData *d0 = [[MPSGraphTensorData alloc] initWithMTLBuffer:by0 shape:sh4 dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *dp = [[MPSGraphTensorData alloc] initWithMTLBuffer:bsp shape:sh4 dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *d1 = [[MPSGraphTensorData alloc] initWithMTLBuffer:by1 shape:sh4 dataType:MPSDataTypeFloat32];
    ovs_build_args(bun, @[d0, dp], @[d1], args);
    return 1;
}

// 2. MPSGraph Batched Lorenz-63 RK4 (96 steps via forLoopWithNumberOfIterations)
static int build_mpsg_lorenz(uint32_t B, float t1, id<MTLBuffer> by0,
                             id<MTLBuffer> bsp, id<MTLBuffer> by1,
                             ovs_mps_bundle *bun, ovs_mps_args *args)
{
    MPSGraph *g = [[MPSGraph alloc] init];
    NSArray<NSNumber *> *sh3 = @[ @(B), @3 ];
    NSArray<NSNumber *> *sh4 = @[ @(B), @4 ];
    MPSGraphTensor *y0 = [g placeholderWithShape:sh3 dataType:MPSDataTypeFloat32 name:@"y0"];
    MPSGraphTensor *sp = [g placeholderWithShape:sh4 dataType:MPSDataTypeFloat32 name:@"sp"];
    MPSGraphTensor *sg = [g sliceTensor:sp dimension:1 start:0 length:1 name:nil];
    MPSGraphTensor *rh = [g sliceTensor:sp dimension:1 start:1 length:1 name:nil];
    MPSGraphTensor *bt = [g sliceTensor:sp dimension:1 start:2 length:1 name:nil];
    MPSGraphTensor *c_2 = [g constantWithScalar:2.0 dataType:MPSDataTypeFloat32];
    MPSGraphTensor *c_dt = [g constantWithScalar:(double)t1 / 128.0 dataType:MPSDataTypeFloat32];
    MPSGraphTensor *c_hdt = [g constantWithScalar:(double)t1 / 256.0 dataType:MPSDataTypeFloat32];
    MPSGraphTensor *c_dt6 = [g constantWithScalar:(double)t1 / 768.0 dataType:MPSDataTypeFloat32];

    MPSGraphTensor *(^rhs)(MPSGraphTensor *) = ^MPSGraphTensor *(MPSGraphTensor *y) {
        MPSGraphTensor *x = [g sliceTensor:y dimension:1 start:0 length:1 name:nil];
        MPSGraphTensor *yy = [g sliceTensor:y dimension:1 start:1 length:1 name:nil];
        MPSGraphTensor *z = [g sliceTensor:y dimension:1 start:2 length:1 name:nil];
        MPSGraphTensor *dx = [g multiplicationWithPrimaryTensor:sg secondaryTensor:[g subtractionWithPrimaryTensor:yy secondaryTensor:x name:nil] name:nil];
        MPSGraphTensor *dy = [g subtractionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:x secondaryTensor:[g subtractionWithPrimaryTensor:rh secondaryTensor:z name:nil] name:nil]
                                             secondaryTensor:yy name:nil];
        MPSGraphTensor *dz = [g subtractionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:x secondaryTensor:yy name:nil]
                                             secondaryTensor:[g multiplicationWithPrimaryTensor:bt secondaryTensor:z name:nil] name:nil];
        return [g concatTensors:@[dx, dy, dz] dimension:1 name:nil];
    };

    MPSGraphTensor *n_it = [g constantWithScalar:128 dataType:MPSDataTypeInt32];
    NSArray<MPSGraphTensor *> *res = [g forLoopWithNumberOfIterations:n_it
                                                 initialBodyArguments:@[y0]
                                                                 body:^NSArray<MPSGraphTensor *> *(MPSGraphTensor *idx, NSArray<MPSGraphTensor *> *ia) {
        (void)idx;
        MPSGraphTensor *y = ia[0];
        MPSGraphTensor *k1 = rhs(y);
        MPSGraphTensor *k2 = rhs([g additionWithPrimaryTensor:y secondaryTensor:[g multiplicationWithPrimaryTensor:c_hdt secondaryTensor:k1 name:nil] name:nil]);
        MPSGraphTensor *k3 = rhs([g additionWithPrimaryTensor:y secondaryTensor:[g multiplicationWithPrimaryTensor:c_hdt secondaryTensor:k2 name:nil] name:nil]);
        MPSGraphTensor *k4 = rhs([g additionWithPrimaryTensor:y secondaryTensor:[g multiplicationWithPrimaryTensor:c_dt secondaryTensor:k3 name:nil] name:nil]);
        MPSGraphTensor *ks = [g additionWithPrimaryTensor:[g additionWithPrimaryTensor:k1 secondaryTensor:k4 name:nil]
                                          secondaryTensor:[g multiplicationWithPrimaryTensor:c_2 secondaryTensor:[g additionWithPrimaryTensor:k2 secondaryTensor:k3 name:nil] name:nil]
                                                     name:nil];
        return @[[g additionWithPrimaryTensor:y secondaryTensor:[g multiplicationWithPrimaryTensor:c_dt6 secondaryTensor:ks name:nil] name:nil]];
    } name:@"lorenz_loop"];

    MPSGraphShapedType *st3 = [[MPSGraphShapedType alloc] initWithShape:sh3 dataType:MPSDataTypeFloat32];
    MPSGraphShapedType *st4 = [[MPSGraphShapedType alloc] initWithShape:sh4 dataType:MPSDataTypeFloat32];
    if (!ovs_bundle_compile(bun, g, @[y0, sp], @[st3, st4], @[res[0]])) return 0;
    MPSGraphTensorData *d0 = [[MPSGraphTensorData alloc] initWithMTLBuffer:by0 shape:sh3 dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *dp = [[MPSGraphTensorData alloc] initWithMTLBuffer:bsp shape:sh4 dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *d1 = [[MPSGraphTensorData alloc] initWithMTLBuffer:by1 shape:sh3 dataType:MPSDataTypeFloat32];
    ovs_build_args(bun, @[d0, dp], @[d1], args);
    return 1;
}

// 3. MPSGraph Batched Stiff Robertson Log-Spaced ROS4 (96 steps + exact 3x3 Cramer solve)
static int build_mpsg_robertson(uint32_t B, float t1, id<MTLBuffer> by0,
                                id<MTLBuffer> bsp, id<MTLBuffer> by1,
                                ovs_mps_bundle *bun, ovs_mps_args *args)
{
    const int N = 96;
    float h_sched[96];
    double r = pow((double)t1 / 1e-4, 1.0 / (double)N);
    double sum_h = 0.0, cur = 1e-4;
    for (int i = 0; i < N; i++) {
        h_sched[i] = (float)cur;
        sum_h += cur;
        cur *= r;
    }
    float scale_h = (float)((double)t1 / sum_h);
    for (int i = 0; i < N; i++) h_sched[i] *= scale_h;

    MPSGraph *g = [[MPSGraph alloc] init];
    NSArray<NSNumber *> *sh3 = @[ @(B), @3 ];
    NSArray<NSNumber *> *sh4 = @[ @(B), @4 ];
    MPSGraphTensor *y0 = [g placeholderWithShape:sh3 dataType:MPSDataTypeFloat32 name:@"y0"];
    MPSGraphTensor *sp = [g placeholderWithShape:sh4 dataType:MPSDataTypeFloat32 name:@"sp"];
    MPSGraphTensor *k1p = [g sliceTensor:sp dimension:1 start:0 length:1 name:nil];
    MPSGraphTensor *k2p = [g sliceTensor:sp dimension:1 start:1 length:1 name:nil];
    MPSGraphTensor *k3p = [g sliceTensor:sp dimension:1 start:2 length:1 name:nil];
    MPSGraphTensor *h_tbl = [g constantWithData:[NSData dataWithBytes:h_sched length:sizeof h_sched]
                                          shape:@[@(N)] dataType:MPSDataTypeFloat32];
    MPSGraphTensor *c_1 = [g constantWithScalar:1.0 dataType:MPSDataTypeFloat32];
    MPSGraphTensor *c_2 = [g constantWithScalar:2.0 dataType:MPSDataTypeFloat32];
    MPSGraphTensor *c_gam = [g constantWithScalar:0.5728160624821349 dataType:MPSDataTypeFloat32];
    MPSGraphTensor *c_a21 = [g constantWithScalar:0.8728805505791732 dataType:MPSDataTypeFloat32];
    MPSGraphTensor *c_a31 = [g constantWithScalar:1.9720830308888724 dataType:MPSDataTypeFloat32];
    MPSGraphTensor *c_a32 = [g constantWithScalar:1.8033558460910550 dataType:MPSDataTypeFloat32];
    MPSGraphTensor *c_gc21 = [g constantWithScalar:-1.2707097969391163 dataType:MPSDataTypeFloat32];
    MPSGraphTensor *c_gc31 = [g constantWithScalar:0.4461973096456187 dataType:MPSDataTypeFloat32];
    MPSGraphTensor *c_gc32 = [g constantWithScalar:1.9706910157504160 dataType:MPSDataTypeFloat32];
    MPSGraphTensor *c_gc41 = [g constantWithScalar:-0.6689412265712331 dataType:MPSDataTypeFloat32];
    MPSGraphTensor *c_gc42 = [g constantWithScalar:-0.1675660883592675 dataType:MPSDataTypeFloat32];
    MPSGraphTensor *c_gc43 = [g constantWithScalar:-0.4644151073362930 dataType:MPSDataTypeFloat32];
    MPSGraphTensor *c_m0 = [g constantWithScalar:1.9774068847011890 dataType:MPSDataTypeFloat32];
    MPSGraphTensor *c_m1 = [g constantWithScalar:1.2256166485277937 dataType:MPSDataTypeFloat32];
    MPSGraphTensor *c_m2 = [g constantWithScalar:0.1509176638499386 dataType:MPSDataTypeFloat32];
    MPSGraphTensor *c_m3 = [g constantWithScalar:0.7923798986815752 dataType:MPSDataTypeFloat32];

    MPSGraphTensor *(^rob_f)(MPSGraphTensor *) = ^MPSGraphTensor *(MPSGraphTensor *y) {
        MPSGraphTensor *ya = [g sliceTensor:y dimension:1 start:0 length:1 name:nil];
        MPSGraphTensor *yb = [g sliceTensor:y dimension:1 start:1 length:1 name:nil];
        MPSGraphTensor *yc = [g sliceTensor:y dimension:1 start:2 length:1 name:nil];
        MPSGraphTensor *r1 = [g multiplicationWithPrimaryTensor:k1p secondaryTensor:ya name:nil];
        MPSGraphTensor *r2 = [g multiplicationWithPrimaryTensor:k2p secondaryTensor:[g squareWithTensor:yb name:nil] name:nil];
        MPSGraphTensor *r3 = [g multiplicationWithPrimaryTensor:k3p secondaryTensor:[g multiplicationWithPrimaryTensor:yb secondaryTensor:yc name:nil] name:nil];
        MPSGraphTensor *f0 = [g subtractionWithPrimaryTensor:r3 secondaryTensor:r1 name:nil];
        MPSGraphTensor *f1 = [g subtractionWithPrimaryTensor:[g subtractionWithPrimaryTensor:r1 secondaryTensor:r3 name:nil] secondaryTensor:r2 name:nil];
        return [g concatTensors:@[f0, f1, r2] dimension:1 name:nil];
    };

    MPSGraphTensor *n_it = [g constantWithScalar:N dataType:MPSDataTypeInt32];
    NSArray<MPSGraphTensor *> *res = [g forLoopWithNumberOfIterations:n_it
                                                 initialBodyArguments:@[y0]
                                                                 body:^NSArray<MPSGraphTensor *> *(MPSGraphTensor *idx, NSArray<MPSGraphTensor *> *ia) {
        MPSGraphTensor *y = ia[0];
        MPSGraphTensor *h = [g gatherWithUpdatesTensor:h_tbl indicesTensor:idx axis:0 batchDimensions:0 name:nil];
        MPSGraphTensor *gh = [g multiplicationWithPrimaryTensor:c_gam secondaryTensor:h name:nil];
        MPSGraphTensor *yb = [g sliceTensor:y dimension:1 start:1 length:1 name:nil];
        MPSGraphTensor *yc = [g sliceTensor:y dimension:1 start:2 length:1 name:nil];
        // W = I - gh*J: W20=0, W22=1 -> exact 3x3 closed-form inverse!
        MPSGraphTensor *w00 = [g additionWithPrimaryTensor:c_1 secondaryTensor:[g multiplicationWithPrimaryTensor:gh secondaryTensor:k1p name:nil] name:nil];
        MPSGraphTensor *gh_k3_y2 = [g multiplicationWithPrimaryTensor:gh secondaryTensor:[g multiplicationWithPrimaryTensor:k3p secondaryTensor:yc name:nil] name:nil];
        MPSGraphTensor *gh_k3_y1 = [g multiplicationWithPrimaryTensor:gh secondaryTensor:[g multiplicationWithPrimaryTensor:k3p secondaryTensor:yb name:nil] name:nil];
        MPSGraphTensor *gh_2k2_y1 = [g multiplicationWithPrimaryTensor:gh secondaryTensor:[g multiplicationWithPrimaryTensor:c_2 secondaryTensor:[g multiplicationWithPrimaryTensor:k2p secondaryTensor:yb name:nil] name:nil] name:nil];
        MPSGraphTensor *w01 = [g negativeWithTensor:gh_k3_y2 name:nil];
        MPSGraphTensor *w02 = [g negativeWithTensor:gh_k3_y1 name:nil];
        MPSGraphTensor *w10 = [g negativeWithTensor:[g multiplicationWithPrimaryTensor:gh secondaryTensor:k1p name:nil] name:nil];
        MPSGraphTensor *w11 = [g additionWithPrimaryTensor:c_1 secondaryTensor:[g additionWithPrimaryTensor:gh_k3_y2 secondaryTensor:gh_2k2_y1 name:nil] name:nil];
        MPSGraphTensor *w12 = gh_k3_y1;
        MPSGraphTensor *w21 = [g negativeWithTensor:gh_2k2_y1 name:nil];
        // Cofactors (exploiting w20=0, w22=1):
        MPSGraphTensor *c00 = [g subtractionWithPrimaryTensor:w11 secondaryTensor:[g multiplicationWithPrimaryTensor:w12 secondaryTensor:w21 name:nil] name:nil];
        MPSGraphTensor *c01 = [g subtractionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:w02 secondaryTensor:w21 name:nil] secondaryTensor:w01 name:nil];
        MPSGraphTensor *c02 = [g subtractionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:w01 secondaryTensor:w12 name:nil] secondaryTensor:[g multiplicationWithPrimaryTensor:w02 secondaryTensor:w11 name:nil] name:nil];
        MPSGraphTensor *c10 = [g negativeWithTensor:w10 name:nil];
        MPSGraphTensor *c11 = w00;
        MPSGraphTensor *c12 = [g subtractionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:w02 secondaryTensor:w10 name:nil] secondaryTensor:[g multiplicationWithPrimaryTensor:w00 secondaryTensor:w12 name:nil] name:nil];
        MPSGraphTensor *c20 = [g multiplicationWithPrimaryTensor:w10 secondaryTensor:w21 name:nil];
        MPSGraphTensor *c21 = [g negativeWithTensor:[g multiplicationWithPrimaryTensor:w00 secondaryTensor:w21 name:nil] name:nil];
        MPSGraphTensor *c22 = [g subtractionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:w00 secondaryTensor:w11 name:nil] secondaryTensor:[g multiplicationWithPrimaryTensor:w01 secondaryTensor:w10 name:nil] name:nil];
        MPSGraphTensor *det = [g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:w00 secondaryTensor:c00 name:nil]
                                           secondaryTensor:[g multiplicationWithPrimaryTensor:w10 secondaryTensor:c01 name:nil] name:nil];
        MPSGraphTensor *idet = [g reciprocalWithTensor:det name:nil];

        MPSGraphTensor *(^solve3)(MPSGraphTensor *) = ^MPSGraphTensor *(MPSGraphTensor *rhs) {
            MPSGraphTensor *r0 = [g sliceTensor:rhs dimension:1 start:0 length:1 name:nil];
            MPSGraphTensor *r1 = [g sliceTensor:rhs dimension:1 start:1 length:1 name:nil];
            MPSGraphTensor *r2 = [g sliceTensor:rhs dimension:1 start:2 length:1 name:nil];
            MPSGraphTensor *x0 = [g multiplicationWithPrimaryTensor:idet secondaryTensor:[g additionWithPrimaryTensor:[g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:c00 secondaryTensor:r0 name:nil] secondaryTensor:[g multiplicationWithPrimaryTensor:c01 secondaryTensor:r1 name:nil] name:nil] secondaryTensor:[g multiplicationWithPrimaryTensor:c02 secondaryTensor:r2 name:nil] name:nil] name:nil];
            MPSGraphTensor *x1 = [g multiplicationWithPrimaryTensor:idet secondaryTensor:[g additionWithPrimaryTensor:[g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:c10 secondaryTensor:r0 name:nil] secondaryTensor:[g multiplicationWithPrimaryTensor:c11 secondaryTensor:r1 name:nil] name:nil] secondaryTensor:[g multiplicationWithPrimaryTensor:c12 secondaryTensor:r2 name:nil] name:nil] name:nil];
            MPSGraphTensor *x2 = [g multiplicationWithPrimaryTensor:idet secondaryTensor:[g additionWithPrimaryTensor:[g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:c20 secondaryTensor:r0 name:nil] secondaryTensor:[g multiplicationWithPrimaryTensor:c21 secondaryTensor:r1 name:nil] name:nil] secondaryTensor:[g multiplicationWithPrimaryTensor:c22 secondaryTensor:r2 name:nil] name:nil] name:nil];
            return [g concatTensors:@[x0, x1, x2] dimension:1 name:nil];
        };

        MPSGraphTensor *f0 = rob_f(y);
        MPSGraphTensor *u1 = solve3([g multiplicationWithPrimaryTensor:gh secondaryTensor:f0 name:nil]);
        MPSGraphTensor *y2 = [g additionWithPrimaryTensor:y secondaryTensor:[g multiplicationWithPrimaryTensor:c_a21 secondaryTensor:u1 name:nil] name:nil];
        MPSGraphTensor *f2 = rob_f(y2);
        MPSGraphTensor *u2 = solve3([g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:gh secondaryTensor:f2 name:nil]
                                                 secondaryTensor:[g multiplicationWithPrimaryTensor:c_gc21 secondaryTensor:u1 name:nil] name:nil]);
        MPSGraphTensor *y3 = [g additionWithPrimaryTensor:[g additionWithPrimaryTensor:y secondaryTensor:[g multiplicationWithPrimaryTensor:c_a31 secondaryTensor:u1 name:nil] name:nil]
                                          secondaryTensor:[g multiplicationWithPrimaryTensor:c_a32 secondaryTensor:u2 name:nil] name:nil];
        MPSGraphTensor *f3 = rob_f(y3);
        MPSGraphTensor *ghf3 = [g multiplicationWithPrimaryTensor:gh secondaryTensor:f3 name:nil];
        MPSGraphTensor *u3 = solve3([g additionWithPrimaryTensor:[g additionWithPrimaryTensor:ghf3 secondaryTensor:[g multiplicationWithPrimaryTensor:c_gc31 secondaryTensor:u1 name:nil] name:nil]
                                                 secondaryTensor:[g multiplicationWithPrimaryTensor:c_gc32 secondaryTensor:u2 name:nil] name:nil]);
        MPSGraphTensor *u4 = solve3([g additionWithPrimaryTensor:[g additionWithPrimaryTensor:[g additionWithPrimaryTensor:ghf3 secondaryTensor:[g multiplicationWithPrimaryTensor:c_gc41 secondaryTensor:u1 name:nil] name:nil]
                                                                              secondaryTensor:[g multiplicationWithPrimaryTensor:c_gc42 secondaryTensor:u2 name:nil] name:nil]
                                                 secondaryTensor:[g multiplicationWithPrimaryTensor:c_gc43 secondaryTensor:u3 name:nil] name:nil]);
        MPSGraphTensor *dy = [g additionWithPrimaryTensor:[g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:c_m0 secondaryTensor:u1 name:nil]
                                                                       secondaryTensor:[g multiplicationWithPrimaryTensor:c_m1 secondaryTensor:u2 name:nil] name:nil]
                                          secondaryTensor:[g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:c_m2 secondaryTensor:u3 name:nil]
                                                                       secondaryTensor:[g multiplicationWithPrimaryTensor:c_m3 secondaryTensor:u4 name:nil] name:nil] name:nil];
        return @[[g additionWithPrimaryTensor:y secondaryTensor:dy name:nil]];
    } name:@"rob_loop"];

    MPSGraphShapedType *st3 = [[MPSGraphShapedType alloc] initWithShape:sh3 dataType:MPSDataTypeFloat32];
    MPSGraphShapedType *st4 = [[MPSGraphShapedType alloc] initWithShape:sh4 dataType:MPSDataTypeFloat32];
    if (!ovs_bundle_compile(bun, g, @[y0, sp], @[st3, st4], @[res[0]])) return 0;
    MPSGraphTensorData *d0 = [[MPSGraphTensorData alloc] initWithMTLBuffer:by0 shape:sh3 dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *dp = [[MPSGraphTensorData alloc] initWithMTLBuffer:bsp shape:sh4 dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *d1 = [[MPSGraphTensorData alloc] initWithMTLBuffer:by1 shape:sh3 dataType:MPSDataTypeFloat32];
    ovs_build_args(bun, @[d0, dp], @[d1], args);
    return 1;
}

// 4. MPSGraph Autodiff Neural-ODE (exact N-step RK4 + gradientForPrimaryTensor)
static int build_mpsg_adjoint(uint32_t B, uint32_t D, uint32_t N, float t0,
                              float t1, id<MTLBuffer> bz0, id<MTLBuffer> btgt,
                              id<MTLBuffer> bw, id<MTLBuffer> bz1,
                              id<MTLBuffer> bdz0, id<MTLBuffer> bdw,
                              id<MTLBuffer> bloss, ovs_mps_bundle *bun,
                              ovs_mps_args *args)
{
    const uint32_t H = D;
    const size_t np = bm_ode_mlp_weight_count(D, H);
    MPSGraph *g = [[MPSGraph alloc] init];
    NSArray<NSNumber *> *sh_bd = @[ @(B), @(D) ];
    NSArray<NSNumber *> *sh_w = @[ @(np) ];
    MPSGraphTensor *z0 = [g placeholderWithShape:sh_bd dataType:MPSDataTypeFloat32 name:@"z0"];
    MPSGraphTensor *tgt = [g placeholderWithShape:sh_bd dataType:MPSDataTypeFloat32 name:@"tgt"];
    MPSGraphTensor *w = [g placeholderWithShape:sh_w dataType:MPSDataTypeFloat32 name:@"w"];

    NSInteger hd = (NSInteger)((size_t)H * D);
    MPSGraphTensor *w1 = [g reshapeTensor:[g sliceTensor:w dimension:0 start:0 length:hd name:nil]
                                withShape:@[@(H), @(D)] name:nil];
    MPSGraphTensor *w1T = [g transposeTensor:w1 dimension:0 withDimension:1 name:nil];
    MPSGraphTensor *wt = [g reshapeTensor:[g sliceTensor:w dimension:0 start:hd length:(NSInteger)H name:nil]
                                withShape:@[@1, @(H)] name:nil];
    MPSGraphTensor *b1 = [g reshapeTensor:[g sliceTensor:w dimension:0 start:(hd + (NSInteger)H) length:(NSInteger)H name:nil]
                                withShape:@[@1, @(H)] name:nil];
    MPSGraphTensor *w2 = [g reshapeTensor:[g sliceTensor:w dimension:0 start:(hd + 2 * (NSInteger)H) length:hd name:nil]
                                withShape:@[@(D), @(H)] name:nil];
    MPSGraphTensor *w2T = [g transposeTensor:w2 dimension:0 withDimension:1 name:nil];
    MPSGraphTensor *b2 = [g reshapeTensor:[g sliceTensor:w dimension:0 start:(2 * hd + 2 * (NSInteger)H) length:(NSInteger)D name:nil]
                                withShape:@[@1, @(D)] name:nil];

    double dt = ((double)t1 - (double)t0) / (double)N;
    MPSGraphTensor *c_dt = [g constantWithScalar:dt dataType:MPSDataTypeFloat32];
    MPSGraphTensor *c_hdt = [g constantWithScalar:0.5 * dt dataType:MPSDataTypeFloat32];
    MPSGraphTensor *c_dt6 = [g constantWithScalar:dt / 6.0 dataType:MPSDataTypeFloat32];
    MPSGraphTensor *c_2 = [g constantWithScalar:2.0 dataType:MPSDataTypeFloat32];

    MPSGraphTensor *(^mlp)(MPSGraphTensor *, double) = ^MPSGraphTensor *(MPSGraphTensor *z, double tv) {
        MPSGraphTensor *c_t = [g constantWithScalar:tv dataType:MPSDataTypeFloat32];
        MPSGraphTensor *mm1 = [g matrixMultiplicationWithPrimaryTensor:z secondaryTensor:w1T name:nil];
        MPSGraphTensor *tb = [g additionWithPrimaryTensor:b1 secondaryTensor:[g multiplicationWithPrimaryTensor:wt secondaryTensor:c_t name:nil] name:nil];
        MPSGraphTensor *h = [g tanhWithTensor:[g additionWithPrimaryTensor:mm1 secondaryTensor:tb name:nil] name:nil];
        MPSGraphTensor *mm2 = [g matrixMultiplicationWithPrimaryTensor:h secondaryTensor:w2T name:nil];
        return [g additionWithPrimaryTensor:mm2 secondaryTensor:b2 name:nil];
    };

    MPSGraphTensor *z = z0;
    for (uint32_t st = 0u; st < N; st++) {
        double tv = (double)t0 + (double)st * dt;
        MPSGraphTensor *k1 = mlp(z, tv);
        MPSGraphTensor *k2 = mlp([g additionWithPrimaryTensor:z secondaryTensor:[g multiplicationWithPrimaryTensor:c_hdt secondaryTensor:k1 name:nil] name:nil], tv + 0.5 * dt);
        MPSGraphTensor *k3 = mlp([g additionWithPrimaryTensor:z secondaryTensor:[g multiplicationWithPrimaryTensor:c_hdt secondaryTensor:k2 name:nil] name:nil], tv + 0.5 * dt);
        MPSGraphTensor *k4 = mlp([g additionWithPrimaryTensor:z secondaryTensor:[g multiplicationWithPrimaryTensor:c_dt secondaryTensor:k3 name:nil] name:nil], tv + dt);
        MPSGraphTensor *ks = [g additionWithPrimaryTensor:[g additionWithPrimaryTensor:k1 secondaryTensor:k4 name:nil]
                                          secondaryTensor:[g multiplicationWithPrimaryTensor:c_2 secondaryTensor:[g additionWithPrimaryTensor:k2 secondaryTensor:k3 name:nil] name:nil] name:nil];
        z = [g additionWithPrimaryTensor:z secondaryTensor:[g multiplicationWithPrimaryTensor:c_dt6 secondaryTensor:ks name:nil] name:nil];
    }
    MPSGraphTensor *diff = [g subtractionWithPrimaryTensor:z secondaryTensor:tgt name:nil];
    MPSGraphTensor *c_half = [g constantWithScalar:0.5 dataType:MPSDataTypeFloat32];
    MPSGraphTensor *loss = [g multiplicationWithPrimaryTensor:c_half
                                              secondaryTensor:[g meanOfTensor:[g squareWithTensor:diff name:nil] axes:@[@0, @1] name:nil]
                                                         name:nil];
    NSDictionary<MPSGraphTensor *, MPSGraphTensor *> *grads =
        [g gradientForPrimaryTensor:loss withTensors:@[z0, w] name:nil];
    MPSGraphTensor *dz0 = grads[z0];
    MPSGraphTensor *dw = grads[w];
    if (dz0 == nil || dw == nil) return 0;
    MPSGraphTensor *loss1 = [g reshapeTensor:loss withShape:@[@1] name:nil];

    MPSGraphShapedType *st_bd = [[MPSGraphShapedType alloc] initWithShape:sh_bd dataType:MPSDataTypeFloat32];
    MPSGraphShapedType *st_w = [[MPSGraphShapedType alloc] initWithShape:sh_w dataType:MPSDataTypeFloat32];
    if (!ovs_bundle_compile(bun, g, @[z0, tgt, w], @[st_bd, st_bd, st_w],
                            @[z, dz0, dw, loss1])) {
        return 0;
    }
    MPSGraphTensorData *d_z0 = [[MPSGraphTensorData alloc] initWithMTLBuffer:bz0 shape:sh_bd dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *d_tgt = [[MPSGraphTensorData alloc] initWithMTLBuffer:btgt shape:sh_bd dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *d_w = [[MPSGraphTensorData alloc] initWithMTLBuffer:bw shape:sh_w dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *d_z1 = [[MPSGraphTensorData alloc] initWithMTLBuffer:bz1 shape:sh_bd dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *d_dz0 = [[MPSGraphTensorData alloc] initWithMTLBuffer:bdz0 shape:sh_bd dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *d_dw = [[MPSGraphTensorData alloc] initWithMTLBuffer:bdw shape:sh_w dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *d_l = [[MPSGraphTensorData alloc] initWithMTLBuffer:bloss shape:@[@1] dataType:MPSDataTypeFloat32];
    ovs_build_args(bun, @[d_z0, d_tgt, d_w], @[d_z1, d_dz0, d_dw, d_l], args);
    return 1;
}

// 5. MPSGraph Batched Antithetic Coupled Milstein GBM SDE (forLoopWithNumberOfIterations)
static int build_mpsg_sde(uint32_t n_paths, uint32_t n_steps, const float x0[4],
                          const float sp[4], id<MTLBuffer> bstate,
                          id<MTLBuffer> bmean, id<MTLBuffer> bcov,
                          ovs_mps_bundle *bun, ovs_mps_args *args)
{
    const uint32_t half_n = n_paths >> 1;
    MPSGraph *g = [[MPSGraph alloc] init];
    // Philox state tensor shape [7] int32 (Apple MPSGraph Philox state)
    MPSGraphTensor *st_init = [g randomPhiloxStateTensorWithSeed:126001 name:nil];
    NSArray<NSNumber *> *sh_st = st_init.shape;
    if (sh_st == nil) return 0;
    MPSGraphTensor *st_ph = [g placeholderWithShape:sh_st dataType:st_init.dataType name:@"rng"];
    // Populate bstate with seed via one-shot run? Simpler: seed directly from st_init inside graph!
    (void)bstate;

    MPSGraphTensor *x0_t = [g constantWithData:[NSData dataWithBytes:x0 length:16u]
                                         shape:@[@1, @4] dataType:MPSDataTypeFloat32];
    MPSGraphTensor *x_init = [g broadcastTensor:x0_t toShape:@[@(half_n), @4] name:nil];
    double dt = 1.0 / (double)n_steps, sdt = sqrt(dt);
    MPSGraphTensor *c_dt = [g constantWithScalar:dt dataType:MPSDataTypeFloat32];
    MPSGraphTensor *c_mu = [g constantWithScalar:sp[0] dataType:MPSDataTypeFloat32];
    MPSGraphTensor *c_sig_sdt = [g constantWithScalar:(double)sp[1] * sdt dataType:MPSDataTypeFloat32];
    MPSGraphTensor *c_kc = [g constantWithScalar:sp[2] dataType:MPSDataTypeFloat32];
    MPSGraphTensor *c_hs2 = [g constantWithScalar:0.5 * (double)sp[1] * sp[1] dataType:MPSDataTypeFloat32];
    MPSGraphTensor *c_sdt = [g constantWithScalar:sdt dataType:MPSDataTypeFloat32];

    MPSGraphRandomOpDescriptor *rd = [MPSGraphRandomOpDescriptor
        descriptorWithDistribution:MPSGraphRandomDistributionNormal
                          dataType:MPSDataTypeFloat32];
    rd.mean = 0.0f;
    rd.standardDeviation = 1.0f;
    rd.samplingMethod = MPSGraphRandomNormalSamplingBoxMuller;

    MPSGraphTensor *n_it = [g constantWithScalar:(int)n_steps dataType:MPSDataTypeInt32];
    NSArray<MPSGraphTensor *> *res = [g forLoopWithNumberOfIterations:n_it
                                                 initialBodyArguments:@[x_init, x_init, st_init]
                                                                 body:^NSArray<MPSGraphTensor *> *(MPSGraphTensor *idx, NSArray<MPSGraphTensor *> *ia) {
        (void)idx;
        MPSGraphTensor *xp = ia[0], *xm = ia[1], *rst = ia[2];
        NSArray<MPSGraphTensor *> *rp = [g randomTensorWithShape:@[@(half_n), @4]
                                                      descriptor:rd
                                                     stateTensor:rst name:nil];
        MPSGraphTensor *z = rp[0], *nst = rp[1];
        MPSGraphTensor *dw = [g multiplicationWithPrimaryTensor:z secondaryTensor:c_sdt name:nil];
        MPSGraphTensor *dw2_dt = [g subtractionWithPrimaryTensor:[g squareWithTensor:dw name:nil] secondaryTensor:c_dt name:nil];
        MPSGraphTensor *mil_f = [g multiplicationWithPrimaryTensor:c_hs2 secondaryTensor:dw2_dt name:nil];
        MPSGraphTensor *sig_dw = [g multiplicationWithPrimaryTensor:c_sig_sdt secondaryTensor:z name:nil];

        MPSGraphTensor *mxp = [g meanOfTensor:xp axes:@[@1] name:nil];
        MPSGraphTensor *drp = [g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:c_mu secondaryTensor:xp name:nil]
                                           secondaryTensor:[g multiplicationWithPrimaryTensor:c_kc secondaryTensor:[g subtractionWithPrimaryTensor:mxp secondaryTensor:xp name:nil] name:nil] name:nil];
        MPSGraphTensor *xpn = [g additionWithPrimaryTensor:[g additionWithPrimaryTensor:xp secondaryTensor:[g multiplicationWithPrimaryTensor:drp secondaryTensor:c_dt name:nil] name:nil]
                                           secondaryTensor:[g multiplicationWithPrimaryTensor:xp secondaryTensor:[g additionWithPrimaryTensor:sig_dw secondaryTensor:mil_f name:nil] name:nil] name:nil];

        MPSGraphTensor *mxm = [g meanOfTensor:xm axes:@[@1] name:nil];
        MPSGraphTensor *drm = [g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:c_mu secondaryTensor:xm name:nil]
                                           secondaryTensor:[g multiplicationWithPrimaryTensor:c_kc secondaryTensor:[g subtractionWithPrimaryTensor:mxm secondaryTensor:xm name:nil] name:nil] name:nil];
        MPSGraphTensor *xmn = [g additionWithPrimaryTensor:[g additionWithPrimaryTensor:xm secondaryTensor:[g multiplicationWithPrimaryTensor:drm secondaryTensor:c_dt name:nil] name:nil]
                                           secondaryTensor:[g multiplicationWithPrimaryTensor:xm secondaryTensor:[g subtractionWithPrimaryTensor:mil_f secondaryTensor:sig_dw name:nil] name:nil] name:nil];
        return @[xpn, xmn, nst];
    } name:@"sde_loop"];

    MPSGraphTensor *xall = [g concatTensors:@[res[0], res[1]] dimension:0 name:nil];
    MPSGraphTensor *mean = [g reshapeTensor:[g meanOfTensor:xall axes:@[@0] name:nil] withShape:@[@4] name:nil];
    MPSGraphTensor *dx = [g subtractionWithPrimaryTensor:xall secondaryTensor:[g reshapeTensor:mean withShape:@[@1, @4] name:nil] name:nil];
    MPSGraphTensor *dxT = [g transposeTensor:dx dimension:0 withDimension:1 name:nil];
    MPSGraphTensor *invN = [g constantWithScalar:1.0 / (double)n_paths dataType:MPSDataTypeFloat32];
    MPSGraphTensor *cov = [g multiplicationWithPrimaryTensor:invN
                                             secondaryTensor:[g matrixMultiplicationWithPrimaryTensor:dxT secondaryTensor:dx name:nil] name:nil];

    // Dummy 1-float feed so MPSGraph feeds dictionary is non-empty
    MPSGraphTensor *dum_ph = [g placeholderWithShape:@[@1] dataType:MPSDataTypeFloat32 name:@"dum"];
    MPSGraphTensor *mean_d = [g additionWithPrimaryTensor:mean secondaryTensor:[g multiplicationWithPrimaryTensor:dum_ph secondaryTensor:[g constantWithScalar:0.0 dataType:MPSDataTypeFloat32] name:nil] name:nil];
    (void)st_ph;
    MPSGraphShapedType *st1 = [[MPSGraphShapedType alloc] initWithShape:@[@1] dataType:MPSDataTypeFloat32];
    if (!ovs_bundle_compile(bun, g, @[dum_ph], @[st1], @[mean_d, cov])) return 0;
    id<MTLBuffer> bdum = alloc_shared(64u);
    memset(bdum.contents, 0, 64u);
    MPSGraphTensorData *d_in = [[MPSGraphTensorData alloc] initWithMTLBuffer:bdum shape:@[@1] dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *d_m = [[MPSGraphTensorData alloc] initWithMTLBuffer:bmean shape:@[@4] dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *d_c = [[MPSGraphTensorData alloc] initWithMTLBuffer:bcov shape:@[@4, @4] dataType:MPSDataTypeFloat32];
    ovs_build_args(bun, @[d_in], @[d_m, d_c], args);
    return 1;
}

// ---------------------------------------------------------------------------
// Unified vs_ode State, Execution, Verification, and Preparation
// ---------------------------------------------------------------------------

typedef struct odevs_state {
    odevs_kind kind;
    odevs_cand base_cand;
    uint32_t B;
    uint32_t D;
    uint32_t N;
    bm_gpu_ode *eng;
    bm_ode_rk45_params rpr;
    bm_ode_stiff_params spr;
    bm_ode_adjoint_params apr;
    bm_ode_sde_params epr;

    // Shared GPU buffers for ours
    id<MTLBuffer> o_y0, o_sp, o_y1;
    id<MTLBuffer> o_z0, o_tgt, o_w, o_z1, o_dz0, o_dw, o_loss;
    id<MTLBuffer> o_x0, o_mean, o_cov;

    // Base CPU arrays (preallocated, zero-malloc in timed loops!)
    float *b_y0, *b_sp, *b_y1;
    float *b_z0, *b_tgt, *b_w, *b_z1, *b_dz0, *b_dw, b_loss;
    float *b_adj_scratch;
    size_t b_adj_stride;
    double *b_dw_thr, *b_loss_thr;
    float b_x0[4], b_sde_sp[4], b_mean[4], b_cov[16];

    // MPSGraph buffers & bundle
    int has_mpsg;
    id<MTLBuffer> mg_y0, mg_sp, mg_y1;
    id<MTLBuffer> mg_z0, mg_tgt, mg_w, mg_z1, mg_dz0, mg_dw, mg_loss;
    id<MTLBuffer> mg_mean, mg_cov;
    ovs_mps_bundle mg_bun;
    ovs_mps_args mg_args;
} odevs_state;

static const char *odevs_cand_name(odevs_kind k, odevs_cand c)
{
    switch (c) {
    case OC_GCD_10C: return "10c.gcd";
    case OC_ACCEL_10C:
        if (k == OVS_GPU_STIFF_CHAIN) return "10c.newlapack";
        if (k == OVS_GPU_ADJOINT) return "10c.cblas+vforce";
        return "10c.vforce";
    case OC_CPU_1T: return "1t.cpu";
    case OC_ACCEL_1T: return "1t.newlapack";
    case OC_MPSG_L1: return "mpsg.l1.ev";
    case OC_MPSG_L0: return "mpsg.l0.ev";
    case OC_MPSG_EX_L1: return "mpsg.exl1.ev";
    case OC_MPSG_EX_L0: return "mpsg.exl0.ev";
    }
    return "unknown";
}

static void odevs_release(void *p)
{
    odevs_state *st = (odevs_state *)p;
    if (st == NULL) return;
    @autoreleasepool {
        if (st->eng != NULL) bm_gpu_ode_free(st->eng);
        free(st->b_y0); free(st->b_sp); free(st->b_y1);
        free(st->b_z0); free(st->b_tgt); free(st->b_w);
        free(st->b_z1); free(st->b_dz0); free(st->b_dw);
        free(st->b_adj_scratch); free(st->b_dw_thr); free(st->b_loss_thr);
        st->o_y0 = nil; st->o_sp = nil; st->o_y1 = nil;
        st->o_z0 = nil; st->o_tgt = nil; st->o_w = nil;
        st->o_z1 = nil; st->o_dz0 = nil; st->o_dw = nil; st->o_loss = nil;
        st->o_x0 = nil; st->o_mean = nil; st->o_cov = nil;
        st->mg_y0 = nil; st->mg_sp = nil; st->mg_y1 = nil;
        st->mg_z0 = nil; st->mg_tgt = nil; st->mg_w = nil;
        st->mg_z1 = nil; st->mg_dz0 = nil; st->mg_dw = nil; st->mg_loss = nil;
        st->mg_mean = nil; st->mg_cov = nil;
        ovs_bundle_clear(&st->mg_bun);
        ovs_args_clear(&st->mg_args);
        free(st);
    }
}

static bm_status run_ours_once(odevs_state *st)
{
    switch (st->kind) {
    case OVS_GPU_KEPLER:
    case OVS_HETERO_LORENZ:
        return bm_gpu_ode_rk45_f32(st->eng, (__bridge void *)st->o_y0,
                                   (__bridge void *)st->o_sp, NULL,
                                   (__bridge void *)st->o_y1, NULL, NULL, NULL,
                                   &st->rpr, NULL);
    case OVS_GPU_ROBERTSON:
    case OVS_GPU_STIFF_CHAIN:
        return bm_gpu_ode_stiff_f32(st->eng, (__bridge void *)st->o_y0,
                                    (__bridge void *)st->o_sp,
                                    (__bridge void *)st->o_y1, NULL, NULL, NULL,
                                    &st->spr, NULL);
    case OVS_GPU_ADJOINT:
        return bm_gpu_ode_adjoint_f32(
            st->eng, (__bridge void *)st->o_z0, (__bridge void *)st->o_tgt,
            (__bridge void *)st->o_w, (__bridge void *)st->o_z1,
            (__bridge void *)st->o_dz0, (__bridge void *)st->o_dw,
            (__bridge void *)st->o_loss, &st->apr, NULL);
    case OVS_HETERO_SDE:
        return bm_gpu_ode_sde_f32(st->eng, (__bridge void *)st->o_x0,
                                  (__bridge void *)st->o_sp, NULL,
                                  (__bridge void *)st->o_mean,
                                  (__bridge void *)st->o_cov, &st->epr, NULL);
    }
    return BM_ERR_ARG;
}

static bm_status run_base_cand(odevs_state *st, odevs_cand c)
{
    if (is_mpsg_cand(c)) {
        @autoreleasepool {
            MPSCommandBuffer *mcb = [MPSCommandBuffer commandBufferFromCommandQueue:g_ovs_q];
            if (mcb == nil) return BM_ERR_METAL;
            bm_status es = ovs_encode_bundle(mcb, &st->mg_bun, &st->mg_args, c);
            if (es != BM_OK) return es;
            return wait_mps_cb(mcb);
        }
    }
    const uint32_t B = st->B, D = st->D;
    const uint32_t nt = (c == OC_CPU_1T || c == OC_ACCEL_1T) ? 1u : ODEVS_CPU_THREADS;
    switch (st->kind) {
    case OVS_GPU_KEPLER:
        if (nt == 1u) {
            cpu_kepler_dopri5_range(st->b_y0, st->b_sp, st->b_y1, 0u, B,
                                    st->rpr.t1, st->rpr.rtol, st->rpr.atol,
                                    st->rpr.max_steps);
        } else {
            dispatch_apply(nt, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), ^(size_t t) {
                uint32_t lo = (uint32_t)(((uint64_t)B * t) / nt);
                uint32_t hi = (uint32_t)(((uint64_t)B * (t + 1u)) / nt);
                cpu_kepler_dopri5_range(st->b_y0, st->b_sp, st->b_y1, lo, hi,
                                        st->rpr.t1, st->rpr.rtol, st->rpr.atol,
                                        st->rpr.max_steps);
            });
        }
        return BM_OK;
    case OVS_HETERO_LORENZ:
        if (nt == 1u) {
            cpu_lorenz_tsit5_range(st->b_y0, st->b_sp, st->b_y1, 0u, B,
                                   st->rpr.t1, st->rpr.rtol, st->rpr.atol,
                                   st->rpr.max_steps);
        } else {
            dispatch_apply(nt, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), ^(size_t t) {
                uint32_t lo = (uint32_t)(((uint64_t)B * t) / nt);
                uint32_t hi = (uint32_t)(((uint64_t)B * (t + 1u)) / nt);
                cpu_lorenz_tsit5_range(st->b_y0, st->b_sp, st->b_y1, lo, hi,
                                       st->rpr.t1, st->rpr.rtol, st->rpr.atol,
                                       st->rpr.max_steps);
            });
        }
        return BM_OK;
    case OVS_GPU_ROBERTSON:
    case OVS_GPU_STIFF_CHAIN: {
        int use_lp = (c == OC_ACCEL_10C || c == OC_ACCEL_1T);
        if (nt == 1u) {
            cpu_stiff_ros4_range(st->spr.system, D, use_lp, st->b_y0, st->b_sp,
                                 st->b_y1, 0u, B, st->spr.t1, st->spr.h_init,
                                 st->spr.h_max, st->spr.rtol, st->spr.atol,
                                 st->spr.max_steps);
        } else {
            dispatch_apply(nt, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), ^(size_t t) {
                uint32_t lo = (uint32_t)(((uint64_t)B * t) / nt);
                uint32_t hi = (uint32_t)(((uint64_t)B * (t + 1u)) / nt);
                cpu_stiff_ros4_range(st->spr.system, D, use_lp, st->b_y0, st->b_sp,
                                     st->b_y1, lo, hi, st->spr.t1, st->spr.h_init,
                                     st->spr.h_max, st->spr.rtol, st->spr.atol,
                                     st->spr.max_steps);
            });
        }
        return BM_OK;
    }
    case OVS_GPU_ADJOINT:
        accel_adjoint_rk4(B, D, st->N, st->apr.t0, st->apr.t1, st->b_z0,
                          st->b_tgt, st->b_w, st->b_z1, st->b_dz0, st->b_dw,
                          &st->b_loss, st->b_adj_scratch, st->b_adj_stride,
                          st->b_dw_thr, st->b_loss_thr);
        return BM_OK;
    case OVS_HETERO_SDE:
        cpu_sde_milstein_gbm_d4(B, st->N, st->b_x0, st->b_sde_sp, st->epr.seed,
                                (c == OC_ACCEL_10C), st->b_mean, st->b_cov);
        return BM_OK;
    }
    return BM_ERR_ARG;
}

static bm_status odevs_sample(void *state, int side, uint32_t calls, uint64_t *ns)
{
    odevs_state *st = (odevs_state *)state;
    const uint64_t t0 = bm_cpu_now_ns();
    for (uint32_t i = 0u; i < calls; i++) {
        bm_status rc = (side == VS_OURS) ? run_ours_once(st)
                                         : run_base_cand(st, st->base_cand);
        if (rc != BM_OK) return rc;
    }
    *ns = bm_cpu_now_ns() - t0;
    return BM_OK;
}

static void verify_ode_outputs(const odevs_state *st, const float *o0,
                               const float *o1, const float *o2,
                               const double *r0, const double *r1,
                               const double *r2, int *pass, char *desc,
                               size_t dsz)
{
    if (st->kind == OVS_GPU_ADJOINT) {
        size_t n_bd = (size_t)st->B * st->D;
        size_t np = bm_ode_mlp_weight_count(st->D, st->D);
        int p0 = 0, p1 = 0, p2 = 0;
        double rl0 = 0, ma0 = 0, rl1 = 0, ma1 = 0, rl2 = 0, ma2 = 0;
        check_f32_strict(o0, r0, n_bd, 5e-4, 3e-3, &p0, &rl0, &ma0);
        check_f32_strict(o1, r1, n_bd, 5e-4, 3e-3, &p1, &rl1, &ma1);
        check_f32_strict(o2, r2, np, 5e-4, 3e-3, &p2, &rl2, &ma2);
        *pass = p0 && p1 && p2;
        snprintf(desc, dsz,
                 "z1=%.2e dz0=%.2e dw=%.2e (max=%.2e) vs f64",
                 rl0, rl1, rl2, fmax(ma0, fmax(ma1, ma2)));
    } else if (st->kind == OVS_HETERO_SDE) {
        // Scale-aware Monte Carlo tolerance for independent RNG streams on MPSGraph
        double s_tol = fmax(5e-3, 8.0 / sqrt((double)st->B));
        int p0 = 0, p1 = 0;
        double rl0 = 0, ma0 = 0, rl1 = 0, ma1 = 0;
        check_f32_strict(o0, r0, 4u, s_tol, s_tol, &p0, &rl0, &ma0);
        check_f32_strict(o1, r1, 16u, 3.0 * s_tol, s_tol, &p1, &rl1, &ma1);
        *pass = p0 && p1;
        snprintf(desc, dsz, "mean=%.2e cov=%.2e (max=%.2e) vs f64",
                 rl0, rl1, fmax(ma0, ma1));
    } else {
        size_t n = (size_t)st->B * st->D;
        double rl = 0, ma = 0;
        check_f32_strict(o0, r0, n, 5e-4, 3e-3, pass, &rl, &ma);
        snprintf(desc, dsz, "rel_l2=%.2e max_abs=%.2e vs f64", rl, ma);
    }
}

bm_status vs_ode_prepare(const vs_request *request, vs_pair *pair,
                         char *message, size_t message_size)
{
    if (request == NULL || pair == NULL) return BM_ERR_ARG;
    @autoreleasepool {
        bm_status ms = ovs_open_metal(message, message_size);
        if (ms != BM_OK) return ms;

        odevs_kind kind;
        uint32_t B = 0u, D = 0u, N = 0u;
        if (strcmp(request->name, "gpu.ode.rk45_kepler.f32") == 0) {
            if (request->dim_count != 1 || request->dims[0] == 0u) {
                snprintf(message, message_size, "expected 1 dim: B");
                return BM_ERR_ARG;
            }
            kind = OVS_GPU_KEPLER;
            B = (uint32_t)request->dims[0];
            D = 4u;
        } else if (strcmp(request->name, "ode.hetero.rk45_lorenz.f32") == 0) {
            if (request->dim_count != 1 || request->dims[0] == 0u) {
                snprintf(message, message_size, "expected 1 dim: B");
                return BM_ERR_ARG;
            }
            kind = OVS_HETERO_LORENZ;
            B = (uint32_t)request->dims[0];
            D = 3u;
        } else if (strcmp(request->name, "gpu.ode.stiff_robertson.f32") == 0) {
            if (request->dim_count != 1 || request->dims[0] == 0u) {
                snprintf(message, message_size, "expected 1 dim: B");
                return BM_ERR_ARG;
            }
            kind = OVS_GPU_ROBERTSON;
            B = (uint32_t)request->dims[0];
            D = 3u;
        } else if (strcmp(request->name, "gpu.ode.stiff_chain.f32") == 0) {
            if (request->dim_count != 2 || request->dims[0] == 0u ||
                request->dims[1] < 2u || request->dims[1] > BM_ODE_STIFF_MAX_DIM) {
                snprintf(message, message_size, "expected 2 dims: BxD (2<=D<=32)");
                return BM_ERR_ARG;
            }
            kind = OVS_GPU_STIFF_CHAIN;
            B = (uint32_t)request->dims[0];
            D = (uint32_t)request->dims[1];
        } else if (strcmp(request->name, "gpu.ode.neural_adjoint.f32") == 0) {
            if (request->dim_count != 3 || request->dims[0] == 0u ||
                request->dims[1] == 0u || request->dims[1] > BM_ODE_ADJOINT_MAX_DIM ||
                request->dims[2] == 0u || request->dims[2] > BM_ODE_ADJOINT_MAX_STEPS) {
                snprintf(message, message_size, "expected 3 dims: BxDxN");
                return BM_ERR_ARG;
            }
            kind = OVS_GPU_ADJOINT;
            B = (uint32_t)request->dims[0];
            D = (uint32_t)request->dims[1];
            N = (uint32_t)request->dims[2];
        } else if (strcmp(request->name, "ode.hetero.sde_milstein.f32") == 0) {
            if (request->dim_count != 2 || request->dims[0] < 2u ||
                (request->dims[0] & 1u) != 0u || request->dims[1] == 0u ||
                request->dims[1] > BM_ODE_SDE_MAX_STEPS) {
                snprintf(message, message_size, "expected 2 dims: N_paths(even)xN_steps");
                return BM_ERR_ARG;
            }
            kind = OVS_HETERO_SDE;
            B = (uint32_t)request->dims[0];
            D = 4u;
            N = (uint32_t)request->dims[1];
        } else {
            snprintf(message, message_size, "unknown ode case: %s", request->name);
            return BM_ERR_ARG;
        }

        // Strict <= 6 GiB working-set RAM guard BEFORE any allocation.
        uint64_t est_ram = 0ull;
        if (kind == OVS_GPU_ADJOINT) {
            size_t np = bm_ode_mlp_weight_count(D, D);
            est_ram = (uint64_t)B * D * 4ull * 30ull + (uint64_t)np * 4ull * 30ull;
        } else if (kind == OVS_HETERO_SDE) {
            est_ram = (uint64_t)B * 4ull * 16ull;
        } else {
            est_ram = (uint64_t)B * (D + 4u) * 4ull * 12ull;
        }
        if (est_ram > ODEVS_MAX_RAM_BYTES) {
            snprintf(message, message_size,
                     "estimated working set %.2f GiB exceeds 6 GiB cap",
                     (double)est_ram / (double)(1ull << 30));
            return BM_ERR_RANGE;
        }

        odevs_state *st = (odevs_state *)calloc(1u, sizeof *st);
        if (st == NULL) return BM_ERR_MEMORY;
        st->kind = kind;
        st->B = B;
        st->D = D;
        st->N = N;

        bm_ode_mode mode = (kind == OVS_HETERO_LORENZ || kind == OVS_HETERO_SDE)
                               ? BM_ODE_HETERO
                               : BM_ODE_GPU;
        ms = bm_gpu_ode_create((__bridge void *)g_ovs_dev,
                               (__bridge void *)g_ovs_q, mode, &st->eng,
                               message, message_size);
        if (ms != BM_OK) {
            odevs_release(st);
            return ms;
        }

        double *ref0 = NULL, *ref1 = NULL, *ref2 = NULL;
        __block int ref_oom = 0;

        if (kind == OVS_GPU_KEPLER || kind == OVS_HETERO_LORENZ ||
            kind == OVS_GPU_ROBERTSON || kind == OVS_GPU_STIFF_CHAIN) {
            size_t n_y = (size_t)B * D;
            size_t n_sp = (size_t)B * 4u;
            st->b_y0 = (float *)malloc(n_y * sizeof(float));
            st->b_sp = (float *)malloc(n_sp * sizeof(float));
            st->b_y1 = (float *)calloc(n_y, sizeof(float));
            ref0 = (double *)malloc(n_y * sizeof(double));
            st->o_y0 = alloc_shared(n_y * sizeof(float));
            st->o_sp = alloc_shared(n_sp * sizeof(float));
            st->o_y1 = alloc_shared(n_y * sizeof(float));
            if (!st->b_y0 || !st->b_sp || !st->b_y1 || !ref0 ||
                !st->o_y0 || !st->o_sp || !st->o_y1) {
                free(ref0);
                odevs_release(st);
                return BM_ERR_MEMORY;
            }
            if (kind == OVS_GPU_KEPLER) {
                st->rpr = (bm_ode_rk45_params){
                    .batch = B, .dim = 4u, .method = BM_ODE_RK45_DOPRI5,
                    .system = BM_ODE_SYS_KEPLER, .max_steps = 4096u,
                    .t0 = 0.0f, .t1 = (float)(2.0 * M_PI), .h_init = 0.0f,
                    .h_min = 1e-6f, .h_max = 0.25f, .rtol = 1e-5f, .atol = 1e-7f,
                };
            } else if (kind == OVS_HETERO_LORENZ) {
                st->rpr = (bm_ode_rk45_params){
                    .batch = B, .dim = 3u, .method = BM_ODE_RK45_TSIT5,
                    .system = BM_ODE_SYS_LORENZ, .max_steps = 4096u,
                    .t0 = 0.0f, .t1 = 1.0f, .h_init = 0.0f,
                    .h_min = 1e-6f, .h_max = 0.1f, .rtol = 1e-5f, .atol = 1e-7f,
                };
            } else if (kind == OVS_GPU_ROBERTSON) {
                st->spr = (bm_ode_stiff_params){
                    .batch = B, .dim = 3u, .method = BM_ODE_STIFF_ROS4,
                    .system = BM_ODE_STIFF_ROBERTSON, .max_steps = 2048u,
                    .t0 = 0.0f, .t1 = 10000.0f, .h_init = 1e-4f,
                    .h_min = 1e-7f, .h_max = 1000.0f, .rtol = 1e-5f, .atol = 1e-8f,
                };
            } else {
                st->spr = (bm_ode_stiff_params){
                    .batch = B, .dim = D, .method = BM_ODE_STIFF_ROS4,
                    .system = BM_ODE_STIFF_CHAIN, .max_steps = 2048u,
                    .t0 = 0.0f, .t1 = 0.5f, .h_init = 1e-3f,
                    .h_min = 1e-7f, .h_max = 0.1f, .rtol = 1e-5f, .atol = 1e-7f,
                };
            }

            // Generate deterministic inputs + pure-double references in parallel
            dispatch_apply(ODEVS_CPU_THREADS,
                           dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0),
                           ^(size_t tid) {
                uint32_t lo = (uint32_t)(((uint64_t)B * tid) / ODEVS_CPU_THREADS);
                uint32_t hi = (uint32_t)(((uint64_t)B * (tid + 1u)) / ODEVS_CPU_THREADS);
                for (uint32_t b = lo; b < hi; b++) {
                    uint64_t s = 0x1260000ull + (uint64_t)kind * 10000000ull + (uint64_t)b;
                    float *yb = st->b_y0 + (size_t)b * D;
                    float *pb = st->b_sp + (size_t)b * 4u;
                    if (kind == OVS_GPU_KEPLER) {
                        double ecc = 0.05 + 0.30 * rng_u01(&s);
                        double mu = 0.9 + 0.2 * rng_u01(&s);
                        double r0 = 1.0 - ecc;
                        double v0 = sqrt(mu * (1.0 + ecc) / r0);
                        double ang = 2.0 * M_PI * rng_u01(&s);
                        double ca = cos(ang), sa = sin(ang);
                        yb[0] = (float)(r0 * ca);
                        yb[1] = (float)(r0 * sa);
                        yb[2] = (float)(-v0 * sa);
                        yb[3] = (float)(v0 * ca);
                        pb[0] = (float)mu; pb[1] = 0.0f; pb[2] = 0.001f; pb[3] = 0.0f;
                        ref_kepler4_f64(yb, pb, (double)st->rpr.t1, ref0 + (size_t)b * 4u);
                    } else if (kind == OVS_HETERO_LORENZ) {
                        yb[0] = (float)(1.0 + 4.0 * rng_sym(&s));
                        yb[1] = (float)(1.0 + 4.0 * rng_sym(&s));
                        yb[2] = (float)(10.0 + 6.0 * rng_sym(&s));
                        pb[0] = 10.0f;
                        pb[1] = (float)(27.5 + 1.0 * rng_u01(&s));
                        pb[2] = 8.0f / 3.0f;
                        pb[3] = 0.0f;
                        ref_lorenz3_f64(yb, pb, (double)st->rpr.t1, ref0 + (size_t)b * 3u);
                    } else if (kind == OVS_GPU_ROBERTSON) {
                        double c = 0.05 * rng_u01(&s);
                        yb[0] = (float)(1.0 - c); yb[1] = 0.0f; yb[2] = (float)c;
                        pb[0] = (float)(0.035 + 0.01 * rng_u01(&s));
                        pb[1] = (float)(2.5e7 + 1.0e7 * rng_u01(&s));
                        pb[2] = (float)(0.9e4 + 0.2e4 * rng_u01(&s));
                        pb[3] = 0.0f;
                        ref_stiff_ros4_one_f64(BM_ODE_STIFF_ROBERTSON, 3u, yb, pb,
                                               (double)st->spr.t1, ref0 + (size_t)b * 3u);
                    } else {
                        for (uint32_t d = 0u; d < D; d++) {
                            yb[d] = (float)(0.4 * rng_sym(&s));
                        }
                        pb[0] = (float)(0.6 + 0.4 * rng_u01(&s));
                        pb[1] = (float)(80.0 + 70.0 * rng_u01(&s));
                        pb[2] = (float)(0.1 + 0.1 * rng_u01(&s));
                        pb[3] = (float)(0.1 + 0.2 * rng_u01(&s));
                        ref_stiff_ros4_one_f64(BM_ODE_STIFF_CHAIN, D, yb, pb,
                                               (double)st->spr.t1, ref0 + (size_t)b * D);
                    }
                }
            });
            memcpy(st->o_y0.contents, st->b_y0, n_y * sizeof(float));
            memcpy(st->o_sp.contents, st->b_sp, n_sp * sizeof(float));

            if (kind == OVS_GPU_KEPLER || kind == OVS_HETERO_LORENZ ||
                kind == OVS_GPU_ROBERTSON) {
                st->mg_y0 = alloc_shared(n_y * sizeof(float));
                st->mg_sp = alloc_shared(n_sp * sizeof(float));
                st->mg_y1 = alloc_shared(n_y * sizeof(float));
                if (st->mg_y0 && st->mg_sp && st->mg_y1) {
                    memcpy(st->mg_y0.contents, st->b_y0, n_y * sizeof(float));
                    memcpy(st->mg_sp.contents, st->b_sp, n_sp * sizeof(float));
                    if (kind == OVS_GPU_KEPLER) {
                        st->has_mpsg = build_mpsg_kepler(B, st->rpr.t1, st->mg_y0,
                                                         st->mg_sp, st->mg_y1,
                                                         &st->mg_bun, &st->mg_args);
                    } else if (kind == OVS_HETERO_LORENZ) {
                        st->has_mpsg = build_mpsg_lorenz(B, st->rpr.t1, st->mg_y0,
                                                         st->mg_sp, st->mg_y1,
                                                         &st->mg_bun, &st->mg_args);
                    } else {
                        st->has_mpsg = build_mpsg_robertson(B, st->spr.t1, st->mg_y0,
                                                            st->mg_sp, st->mg_y1,
                                                            &st->mg_bun, &st->mg_args);
                    }
                }
            }
        } else if (kind == OVS_GPU_ADJOINT) {
            size_t n_bd = (size_t)B * D;
            size_t np = bm_ode_mlp_weight_count(D, D);
            st->apr = (bm_ode_adjoint_params){
                .batch = B, .dim = D, .hidden_dim = D, .n_steps = N,
                .scheme = BM_ODE_ADJOINT_RK4, .t0 = 0.0f, .t1 = 1.0f,
            };
            st->b_z0 = (float *)malloc(n_bd * sizeof(float));
            st->b_tgt = (float *)malloc(n_bd * sizeof(float));
            st->b_w = (float *)malloc(np * sizeof(float));
            st->b_z1 = (float *)calloc(n_bd, sizeof(float));
            st->b_dz0 = (float *)calloc(n_bd, sizeof(float));
            st->b_dw = (float *)calloc(np, sizeof(float));
            uint32_t max_m = (B + ODEVS_CPU_THREADS - 1u) / ODEVS_CPU_THREADS;
            st->b_adj_stride = (size_t)max_m * D * 14u + (size_t)D * D * 2u;
            st->b_adj_scratch = (float *)malloc(st->b_adj_stride * ODEVS_CPU_THREADS * sizeof(float));
            st->b_dw_thr = (double *)malloc(np * ODEVS_CPU_THREADS * sizeof(double));
            st->b_loss_thr = (double *)malloc(ODEVS_CPU_THREADS * sizeof(double));
            ref0 = (double *)malloc(n_bd * sizeof(double));
            ref1 = (double *)malloc(n_bd * sizeof(double));
            ref2 = (double *)calloc(np, sizeof(double));
            st->o_z0 = alloc_shared(n_bd * sizeof(float));
            st->o_tgt = alloc_shared(n_bd * sizeof(float));
            st->o_w = alloc_shared(np * sizeof(float));
            st->o_z1 = alloc_shared(n_bd * sizeof(float));
            st->o_dz0 = alloc_shared(n_bd * sizeof(float));
            st->o_dw = alloc_shared(np * sizeof(float));
            st->o_loss = alloc_shared(64u);
            if (!st->b_z0 || !st->b_tgt || !st->b_w || !st->b_z1 || !st->b_dz0 ||
                !st->b_dw || !st->b_adj_scratch || !st->b_dw_thr || !st->b_loss_thr ||
                !ref0 || !ref1 || !ref2 || !st->o_z0 || !st->o_tgt || !st->o_w ||
                !st->o_z1 || !st->o_dz0 || !st->o_dw || !st->o_loss) {
                free(ref0); free(ref1); free(ref2);
                odevs_release(st);
                return BM_ERR_MEMORY;
            }
            uint64_t s = 0x126AD100ull;
            float wscale = 0.25f / sqrtf((float)D);
            for (size_t i = 0u; i < n_bd; i++) {
                st->b_z0[i] = (float)(0.6 * rng_sym(&s));
                st->b_tgt[i] = (float)(0.6 * rng_sym(&s));
            }
            for (size_t i = 0u; i < np; i++) st->b_w[i] = (float)(wscale * rng_sym(&s));
            memcpy(st->o_z0.contents, st->b_z0, n_bd * sizeof(float));
            memcpy(st->o_tgt.contents, st->b_tgt, n_bd * sizeof(float));
            memcpy(st->o_w.contents, st->b_w, np * sizeof(float));

            // Pure-double independent reference via 10-core parallel RK4 adjoint
            double *ref_dw_thr = (double *)calloc(np * ODEVS_CPU_THREADS, sizeof(double));
            if (ref_dw_thr == NULL) {
                free(ref0); free(ref1); free(ref2);
                odevs_release(st);
                return BM_ERR_MEMORY;
            }
            dispatch_apply(ODEVS_CPU_THREADS,
                           dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0),
                           ^(size_t tid) {
                uint32_t lo = (uint32_t)(((uint64_t)B * tid) / ODEVS_CPU_THREADS);
                uint32_t hi = (uint32_t)(((uint64_t)B * (tid + 1u)) / ODEVS_CPU_THREADS);
                double *ldw = ref_dw_thr + tid * np;
                const float *w1 = st->b_w;
                const float *wt = w1 + (size_t)D * D;
                const float *b1 = wt + D;
                const float *w2 = b1 + D;
                const float *b2 = w2 + (size_t)D * D;
                double *lw1 = ldw, *lwt = lw1 + (size_t)D * D, *lb1 = lwt + D,
                       *lw2 = lb1 + D, *lb2 = lw2 + (size_t)D * D;
                const double dt = 1.0 / (double)N, hb = -dt;
                const double inv_bd = 1.0 / ((double)B * (double)D);
                double z[256], zt[256], a[256], at[256], ha[256], g1[256];
                double k1[256], k2[256], k3[256], k4[256];
                double l1[256], l2[256], l3[256], l4[256];
#define RFWD(ZI, TV, FO)                                                       \
    do {                                                                       \
        for (uint32_t j = 0u; j < D; j++) {                                    \
            double acc = (double)b1[j] + (double)wt[j] * (TV);                 \
            for (uint32_t k = 0u; k < D; k++) acc += (double)w1[(size_t)j * D + k] * (ZI)[k];\
            ha[j] = tanh(acc);                                                 \
        }                                                                      \
        for (uint32_t i = 0u; i < D; i++) {                                    \
            double acc = (double)b2[i];                                        \
            for (uint32_t j = 0u; j < D; j++) acc += (double)w2[(size_t)i * D + j] * ha[j];\
            (FO)[i] = acc;                                                     \
        }                                                                      \
    } while (0)
#define RVJP(ZI, AI, TV, FO, AO, WG)                                           \
    do {                                                                       \
        RFWD((ZI), (TV), (FO));                                                \
        for (uint32_t j = 0u; j < D; j++) {                                    \
            double s = 0.0;                                                    \
            for (uint32_t i = 0u; i < D; i++) s += (AI)[i] * (double)w2[(size_t)i * D + j];\
            g1[j] = s * (1.0 - ha[j] * ha[j]);                                 \
        }                                                                      \
        for (uint32_t i = 0u; i < D; i++) {                                    \
            double s = 0.0;                                                    \
            for (uint32_t j = 0u; j < D; j++) s += g1[j] * (double)w1[(size_t)j * D + i];\
            (AO)[i] = -s;                                                      \
        }                                                                      \
        double sw = -(WG);                                                     \
        for (uint32_t i = 0u; i < D; i++) {                                    \
            double sai = sw * (AI)[i];                                         \
            lb2[i] += sai;                                                     \
            for (uint32_t j = 0u; j < D; j++) lw2[(size_t)i * D + j] += sai * ha[j];\
        }                                                                      \
        for (uint32_t j = 0u; j < D; j++) {                                    \
            double sg = sw * g1[j];                                            \
            lb1[j] += sg;                                                      \
            lwt[j] += sg * (TV);                                               \
            for (uint32_t k = 0u; k < D; k++) lw1[(size_t)j * D + k] += sg * (ZI)[k];\
        }                                                                      \
    } while (0)
                for (uint32_t b = lo; b < hi; b++) {
                    for (uint32_t d = 0u; d < D; d++) z[d] = (double)st->b_z0[(size_t)b * D + d];
                    for (uint32_t s_i = 0u; s_i < N; s_i++) {
                        double tv = (double)s_i * dt;
                        RFWD(z, tv, k1);
                        for (uint32_t d = 0u; d < D; d++) zt[d] = z[d] + 0.5 * dt * k1[d];
                        RFWD(zt, tv + 0.5 * dt, k2);
                        for (uint32_t d = 0u; d < D; d++) zt[d] = z[d] + 0.5 * dt * k2[d];
                        RFWD(zt, tv + 0.5 * dt, k3);
                        for (uint32_t d = 0u; d < D; d++) zt[d] = z[d] + dt * k3[d];
                        RFWD(zt, tv + dt, k4);
                        for (uint32_t d = 0u; d < D; d++) {
                            z[d] += (dt / 6.0) * (k1[d] + 2.0 * k2[d] + 2.0 * k3[d] + k4[d]);
                        }
                    }
                    for (uint32_t d = 0u; d < D; d++) {
                        ref0[(size_t)b * D + d] = z[d];
                        a[d] = (z[d] - (double)st->b_tgt[(size_t)b * D + d]) * inv_bd;
                    }
                    for (int s_i = (int)N - 1; s_i >= 0; s_i--) {
                        double ts = (double)(s_i + 1) * dt;
                        RVJP(z, a, ts, k1, l1, hb / 6.0);
                        for (uint32_t d = 0u; d < D; d++) { zt[d] = z[d] + 0.5 * hb * k1[d]; at[d] = a[d] + 0.5 * hb * l1[d]; }
                        RVJP(zt, at, ts + 0.5 * hb, k2, l2, hb / 3.0);
                        for (uint32_t d = 0u; d < D; d++) { zt[d] = z[d] + 0.5 * hb * k2[d]; at[d] = a[d] + 0.5 * hb * l2[d]; }
                        RVJP(zt, at, ts + 0.5 * hb, k3, l3, hb / 3.0);
                        for (uint32_t d = 0u; d < D; d++) { zt[d] = z[d] + hb * k3[d]; at[d] = a[d] + hb * l3[d]; }
                        RVJP(zt, at, ts + hb, k4, l4, hb / 6.0);
                        for (uint32_t d = 0u; d < D; d++) {
                            z[d] += (hb / 6.0) * (k1[d] + 2.0 * k2[d] + 2.0 * k3[d] + k4[d]);
                            a[d] += (hb / 6.0) * (l1[d] + 2.0 * l2[d] + 2.0 * l3[d] + l4[d]);
                        }
                    }
                    for (uint32_t d = 0u; d < D; d++) ref1[(size_t)b * D + d] = a[d];
                }
#undef RFWD
#undef RVJP
            });
            for (size_t i = 0u; i < np; i++) {
                double s_w = 0.0;
                for (uint32_t t = 0u; t < ODEVS_CPU_THREADS; t++) s_w += ref_dw_thr[t * np + i];
                ref2[i] = s_w;
            }
            free(ref_dw_thr);

            st->mg_z0 = alloc_shared(n_bd * sizeof(float));
            st->mg_tgt = alloc_shared(n_bd * sizeof(float));
            st->mg_w = alloc_shared(np * sizeof(float));
            st->mg_z1 = alloc_shared(n_bd * sizeof(float));
            st->mg_dz0 = alloc_shared(n_bd * sizeof(float));
            st->mg_dw = alloc_shared(np * sizeof(float));
            st->mg_loss = alloc_shared(64u);
            if (st->mg_z0 && st->mg_tgt && st->mg_w && st->mg_z1 &&
                st->mg_dz0 && st->mg_dw && st->mg_loss) {
                memcpy(st->mg_z0.contents, st->b_z0, n_bd * sizeof(float));
                memcpy(st->mg_tgt.contents, st->b_tgt, n_bd * sizeof(float));
                memcpy(st->mg_w.contents, st->b_w, np * sizeof(float));
                st->has_mpsg = build_mpsg_adjoint(B, D, N, 0.0f, 1.0f, st->mg_z0,
                                                  st->mg_tgt, st->mg_w, st->mg_z1,
                                                  st->mg_dz0, st->mg_dw, st->mg_loss,
                                                  &st->mg_bun, &st->mg_args);
            }
        } else {
            // OVS_HETERO_SDE: coupled 4D antithetic Milstein GBM
            st->b_x0[0] = 1.0f; st->b_x0[1] = 1.1f; st->b_x0[2] = 0.9f; st->b_x0[3] = 1.2f;
            st->b_sde_sp[0] = 0.06f; st->b_sde_sp[1] = 0.25f; st->b_sde_sp[2] = 0.15f; st->b_sde_sp[3] = 0.0f;
            st->epr = (bm_ode_sde_params){
                .n_paths = B, .dim = 4u, .n_steps = N,
                .scheme = BM_ODE_SDE_MILSTEIN, .system = BM_ODE_SDE_GBM,
                .t0 = 0.0f, .t1 = 1.0f, .seed = 0x1265DE01ull,
                .flags = BM_ODE_FLAG_ANTITHETIC,
            };
            st->o_x0 = alloc_shared(16u);
            st->o_sp = alloc_shared(16u);
            st->o_mean = alloc_shared(16u);
            st->o_cov = alloc_shared(64u);
            ref0 = (double *)calloc(4u, sizeof(double));
            ref1 = (double *)calloc(16u, sizeof(double));
            if (!st->o_x0 || !st->o_sp || !st->o_mean || !st->o_cov || !ref0 || !ref1) {
                free(ref0); free(ref1);
                odevs_release(st);
                return BM_ERR_MEMORY;
            }
            memcpy(st->o_x0.contents, st->b_x0, 16u);
            memcpy(st->o_sp.contents, st->b_sde_sp, 16u);

            // Pure-double independent reference for coupled antithetic Milstein GBM
            const uint32_t ng = B >> 1;
            const double dt = 1.0 / (double)N, sdt = sqrt(dt);
            const double mu = st->b_sde_sp[0], sig = st->b_sde_sp[1],
                         kc = st->b_sde_sp[2], hs2 = 0.5 * sig * sig;
            const uint32_t k0 = (uint32_t)st->epr.seed, k1 = (uint32_t)(st->epr.seed >> 32);
            double rdx[ODEVS_CPU_THREADS][4];
            double rdxdx[ODEVS_CPU_THREADS][16];
            memset(rdx, 0, sizeof rdx);
            memset(rdxdx, 0, sizeof rdxdx);
            double *rdx_p = &rdx[0][0];
            double *rdxdx_p = &rdxdx[0][0];
            dispatch_apply(ODEVS_CPU_THREADS,
                           dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0),
                           ^(size_t tid) {
                uint32_t lo = (uint32_t)(((uint64_t)ng * tid) / ODEVS_CPU_THREADS);
                uint32_t hi = (uint32_t)(((uint64_t)ng * (tid + 1u)) / ODEVS_CPU_THREADS);
                double ldx[4] = {0}, ldxdx[16] = {0};
                for (uint32_t g = lo; g < hi; g++) {
                    double xp[4] = {st->b_x0[0], st->b_x0[1], st->b_x0[2], st->b_x0[3]};
                    double xm[4] = {st->b_x0[0], st->b_x0[1], st->b_x0[2], st->b_x0[3]};
                    for (uint32_t s_i = 0u; s_i < N; s_i++) {
                        uint32_t c[4];
                        philox4_u32(g, s_i, k0, k1, c);
                        double u0 = (double)(c[0] >> 9) * (1.0 / 8388608.0) + (1.0 / 16777216.0);
                        double u1 = ((double)(c[1] >> 9) * (1.0 / 8388608.0) + (1.0 / 16777216.0)) * 6.28318530717958647692;
                        double u2 = (double)(c[2] >> 9) * (1.0 / 8388608.0) + (1.0 / 16777216.0);
                        double u3 = ((double)(c[3] >> 9) * (1.0 / 8388608.0) + (1.0 / 16777216.0)) * 6.28318530717958647692;
                        double r0 = sqrt(-2.0 * log(u0)), r1 = sqrt(-2.0 * log(u2));
                        double z[4] = {r0 * cos(u1), r0 * sin(u1), r1 * cos(u3), r1 * sin(u3)};
                        double mxp = 0.25 * (xp[0] + xp[1] + xp[2] + xp[3]);
                        double mxm = 0.25 * (xm[0] + xm[1] + xm[2] + xm[3]);
                        for (int d = 0; d < 4; d++) {
                            double dw = sdt * z[d], dw2 = dw * dw - dt;
                            double xpi = xp[d], xmi = xm[d];
                            xp[d] = xpi + (mu * xpi + kc * (mxp - xpi)) * dt +
                                    sig * xpi * dw + hs2 * xpi * dw2;
                            xm[d] = xmi + (mu * xmi + kc * (mxm - xmi)) * dt -
                                    sig * xmi * dw + hs2 * xmi * dw2;
                        }
                    }
                    double dp[4], dm[4];
                    for (int d = 0; d < 4; d++) {
                        dp[d] = xp[d] - (double)st->b_x0[d];
                        dm[d] = xm[d] - (double)st->b_x0[d];
                        ldx[d] += dp[d] + dm[d];
                    }
                    for (int a = 0; a < 4; a++) {
                        for (int b = 0; b < 4; b++) {
                            ldxdx[a * 4 + b] += dp[a] * dp[b] + dm[a] * dm[b];
                        }
                    }
                }
                for (int d = 0; d < 4; d++) rdx_p[tid * 4u + (size_t)d] = ldx[d];
                for (int k = 0; k < 16; k++) rdxdx_p[tid * 16u + (size_t)k] = ldxdx[k];
            });
            double tdx[4] = {0}, tdxdx[16] = {0}, mdx[4];
            for (uint32_t t = 0u; t < ODEVS_CPU_THREADS; t++) {
                for (int d = 0; d < 4; d++) tdx[d] += rdx[t][d];
                for (int k = 0; k < 16; k++) tdxdx[k] += rdxdx[t][k];
            }
            double inv_n = 1.0 / (double)B;
            for (int d = 0; d < 4; d++) {
                mdx[d] = tdx[d] * inv_n;
                ref0[d] = (double)st->b_x0[d] + mdx[d];
            }
            for (int a = 0; a < 4; a++) {
                for (int b = 0; b < 4; b++) {
                    double cv = tdxdx[a * 4 + b] * inv_n - mdx[a] * mdx[b];
                    if (a == b && cv < 0.0) cv = 0.0;
                    ref1[a * 4 + b] = cv;
                }
            }

            st->mg_mean = alloc_shared(64u);
            st->mg_cov = alloc_shared(64u);
            if (st->mg_mean && st->mg_cov) {
                st->has_mpsg = build_mpsg_sde(B, N, st->b_x0, st->b_sde_sp, nil,
                                              st->mg_mean, st->mg_cov,
                                              &st->mg_bun, &st->mg_args);
            }
        }
        if (ref_oom) {
            free(ref0); free(ref1); free(ref2);
            odevs_release(st);
            return BM_ERR_MEMORY;
        }

        // Run OURS once and verify 100% of elements against pure-double reference.
        ms = run_ours_once(st);
        if (ms != BM_OK) {
            free(ref0); free(ref1); free(ref2);
            snprintf(message, message_size, "ours execution failed (%d)", (int)ms);
            odevs_release(st);
            return ms;
        }
        float *oo0 = NULL, *oo1 = NULL, *oo2 = NULL;
        if (kind == OVS_GPU_ADJOINT) {
            oo0 = (float *)st->o_z1.contents;
            oo1 = (float *)st->o_dz0.contents;
            oo2 = (float *)st->o_dw.contents;
        } else if (kind == OVS_HETERO_SDE) {
            oo0 = (float *)st->o_mean.contents;
            oo1 = (float *)st->o_cov.contents;
        } else {
            oo0 = (float *)st->o_y1.contents;
        }
        if (request->corrupt == VS_OURS && oo0) oo0[0] = NAN;
        verify_ode_outputs(st, oo0, oo1, oo2, ref0, ref1, ref2,
                           &pair->check_pass[VS_OURS], pair->check[VS_OURS],
                           sizeof pair->check[VS_OURS]);

        // Enumerate, verify, and trial all base candidates; pick fastest passing.
        odevs_cand cands[ODEVS_MAX_CANDS];
        int ncands = 0;
        if (kind == OVS_GPU_STIFF_CHAIN) {
            cands[ncands++] = OC_ACCEL_10C;
            cands[ncands++] = OC_GCD_10C;
            cands[ncands++] = OC_ACCEL_1T;
        } else if (kind == OVS_GPU_ADJOINT) {
            cands[ncands++] = OC_ACCEL_10C;
        } else if (kind == OVS_HETERO_SDE) {
            cands[ncands++] = OC_ACCEL_10C;
            cands[ncands++] = OC_GCD_10C;
        } else {
            cands[ncands++] = OC_GCD_10C;
            cands[ncands++] = OC_CPU_1T;
        }
        if (st->has_mpsg) {
            cands[ncands++] = OC_MPSG_L1;
            cands[ncands++] = OC_MPSG_L0;
            cands[ncands++] = OC_MPSG_EX_L1;
            cands[ncands++] = OC_MPSG_EX_L0;
        }

        double best_shown = INFINITY;
        int best_idx = -1, best_pass = 0;
        char best_chk[160] = "no passing baseline";
        size_t tpos = 0u;
        pair->trials[0] = '\0';

        for (int ci = 0; ci < ncands; ci++) {
            odevs_cand c = cands[ci];
            const uint64_t vt0 = bm_cpu_now_ns();
            bm_status bs = run_base_cand(st, c);
            const uint64_t verify_ns = bm_cpu_now_ns() - vt0;
            int c_pass = 0;
            char c_chk[160] = "failed";
            if (bs == BM_OK) {
                float *bo0 = NULL, *bo1 = NULL, *bo2 = NULL;
                if (is_mpsg_cand(c)) {
                    if (kind == OVS_GPU_ADJOINT) {
                        bo0 = (float *)st->mg_z1.contents;
                        bo1 = (float *)st->mg_dz0.contents;
                        bo2 = (float *)st->mg_dw.contents;
                    } else if (kind == OVS_HETERO_SDE) {
                        bo0 = (float *)st->mg_mean.contents;
                        bo1 = (float *)st->mg_cov.contents;
                    } else {
                        bo0 = (float *)st->mg_y1.contents;
                    }
                } else {
                    if (kind == OVS_GPU_ADJOINT) {
                        bo0 = st->b_z1; bo1 = st->b_dz0; bo2 = st->b_dw;
                    } else if (kind == OVS_HETERO_SDE) {
                        bo0 = st->b_mean; bo1 = st->b_cov;
                    } else {
                        bo0 = st->b_y1;
                    }
                }
                if (request->corrupt == VS_BASE && bo0) bo0[0] = NAN;
                verify_ode_outputs(st, bo0, bo1, bo2, ref0, ref1, ref2,
                                   &c_pass, c_chk, sizeof c_chk);
            }
            double med_ns = INFINITY;
            if (bs == BM_OK && (c_pass || request->corrupt == VS_BASE)) {
                if (verify_ns >= 500000000ull) {
                    med_ns = (double)verify_ns;
                } else {
                    uint64_t w0 = bm_cpu_now_ns();
                    int w_runs = 0;
                    while (w_runs < 1 ||
                           (bm_cpu_now_ns() - w0 < ODEVS_TRIAL_WARM_NS && w_runs < 3)) {
                        if (run_base_cand(st, c) != BM_OK) break;
                        w_runs++;
                    }
                    double samples[ODEVS_TRIAL_SAMPLES];
                    int ok_s = 1;
                    for (int r = 0; r < ODEVS_TRIAL_SAMPLES; r++) {
                        uint64_t t0 = bm_cpu_now_ns();
                        if (run_base_cand(st, c) != BM_OK) { ok_s = 0; break; }
                        samples[r] = (double)(bm_cpu_now_ns() - t0);
                    }
                    if (ok_s) {
                        qsort(samples, ODEVS_TRIAL_SAMPLES, sizeof(double), cmp_double);
                        med_ns = samples[ODEVS_TRIAL_SAMPLES / 2];
                    }
                }
            }
            const char *cname = odevs_cand_name(kind, c);
            if (tpos + 32u < sizeof pair->trials) {
                int nwr = snprintf(pair->trials + tpos, sizeof pair->trials - tpos,
                                   "%s%s=%.4g", tpos > 0u ? " " : "", cname,
                                   isfinite(med_ns) ? med_ns : INFINITY);
                if (nwr > 0) tpos += (size_t)nwr;
            }
            double sh = isfinite(med_ns) ? shown_4g(med_ns) : INFINITY;
            if ((c_pass && (!best_pass || sh < best_shown)) || best_idx < 0) {
                best_shown = sh;
                best_idx = ci;
                best_pass = c_pass;
                snprintf(best_chk, sizeof best_chk, "%s", c_chk);
            }
        }

        free(ref0); free(ref1); free(ref2);

        if (best_idx < 0) {
            snprintf(message, message_size, "no baseline candidate succeeded");
            odevs_release(st);
            return BM_ERR_UNSUPPORTED;
        }
        st->base_cand = cands[best_idx];
        snprintf(pair->base_call, sizeof pair->base_call, "%s",
                 odevs_cand_name(kind, st->base_cand));
        pair->check_pass[VS_BASE] = best_pass;
        snprintf(pair->check[VS_BASE], sizeof pair->check[VS_BASE], "%s", best_chk);

        // Honest problem-minimum bytes & arithmetic FLOPs
        const double dB = (double)B, dD = (double)D, dN = (double)N;
        if (kind == OVS_GPU_KEPLER) {
            pair->bytes = dB * 12.0 * 4.0; // y0[4] + sp[4] + y1[4]
            pair->flops = dB * 38.0 * 6.0 * 30.0; // ~38 adaptive DOPRI5 steps x 6 stages x 30 FLOPs
        } else if (kind == OVS_HETERO_LORENZ) {
            pair->bytes = dB * 10.0 * 4.0;
            pair->flops = dB * 45.0 * 6.0 * 24.0;
        } else if (kind == OVS_GPU_ROBERTSON) {
            pair->bytes = dB * 10.0 * 4.0;
            pair->flops = dB * 55.0 * 140.0; // ~55 ROS4 steps x (Jac + 3x3 LU + 4 solves + 3 RHS)
        } else if (kind == OVS_GPU_STIFF_CHAIN) {
            pair->bytes = dB * (2.0 * dD + 4.0) * 4.0;
            double lu_fl = (2.0 / 3.0) * dD * dD * dD + 8.0 * dD * dD + 20.0 * dD;
            pair->flops = dB * 32.0 * lu_fl;
        } else if (kind == OVS_GPU_ADJOINT) {
            size_t np = bm_ode_mlp_weight_count(D, D);
            pair->bytes = (4.0 * dB * dD + 2.0 * (double)np) * 4.0;
            // Forward 4 stages (2 GEMMs each = 16 B D^2) + Backward 4 stages (5 GEMMs each = 40 B D^2)
            pair->flops = dN * 56.0 * dB * dD * dD;
        } else {
            pair->bytes = (4.0 + 4.0 + 4.0 + 16.0) * 4.0; // zero-materialization!
            pair->flops = dB * dN * 140.0; // Philox + Box-Muller + 4D coupled Milstein
        }
        pair->calls = 1u;
        pair->state = st;
        pair->sample = odevs_sample;
        pair->release = odevs_release;
        return BM_OK;
    }
}
