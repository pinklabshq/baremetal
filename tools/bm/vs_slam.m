// SPDX-License-Identifier: Apache-2.0
#define ACCELERATE_NEW_LAPACK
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

#include <baremetal/slam.h>
#include <baremetal/status.h>
#include <baremetal/timing.h>

#define SLAMVS_CPU_THREADS 10u
#define SLAMVS_TRIAL_SAMPLES 3
#define SLAMVS_TRIAL_WARM_NS 15000000ull
#define SLAMVS_SPIN_TIMEOUT_NS 60000000000ull
#define SLAMVS_MAX_CANDS 6
#define SLAMVS_MAX_RAM_BYTES (6ull << 30)
#define SLAMVS_DAMP_FLOOR 1e-6f

typedef enum slamvs_kind {
    SVS_HETERO_IMU = 0,
    SVS_GPU_REPROJ = 1,
    SVS_HETERO_REPROJ = 2,
    SVS_GPU_BA = 3,
    SVS_HETERO_BA = 4,
    SVS_GPU_PGO = 5,
} slamvs_kind;

typedef enum slamvs_cand {
    SC_GCD_10C = 0,
    SC_MPSG_L1 = 1,
    SC_MPSG_L0 = 2,
    SC_MPSG_EX_L1 = 3,
    SC_MPSG_EX_L0 = 4,
    SC_ACC_DENSE_SCHUR = 5,
    SC_ACC_SPARSE_CG = 6,
} slamvs_cand;

static id<MTLDevice> g_svs_dev;
static id<MTLCommandQueue> g_svs_q;
static id<MTLSharedEvent> g_svs_ev;
static uint64_t g_svs_sig;

static bm_status svs_open_metal(char *message, size_t message_size)
{
    if (g_svs_dev != nil) return BM_OK;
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
    g_svs_dev = dev;
    g_svs_q = q;
    g_svs_ev = ev;
    return BM_OK;
}

static void silent_sparse_err(const char *msg) { (void)msg; }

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

static inline double rng_sym(uint64_t *s, double mag)
{
    return (2.0 * rng_f01(s) - 1.0) * mag;
}

static int cmp_double(const void *a, const void *b)
{
    double x = *(const double *)a;
    double y = *(const double *)b;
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
    return [g_svs_dev newBufferWithLength:sz
                                  options:MTLResourceStorageModeShared];
}

static bm_status wait_mps_cb(MPSCommandBuffer *mcb)
{
    uint64_t sig = ++g_svs_sig;
    [mcb encodeSignalEvent:g_svs_ev value:sig];
    [mcb commit];
    uint64_t t0 = bm_cpu_now_ns();
    while (g_svs_ev.signaledValue < sig) {
        if (bm_cpu_now_ns() - t0 > SLAMVS_SPIN_TIMEOUT_NS) {
            [mcb waitUntilCompleted];
            break;
        }
        __asm__ volatile("yield");
    }
    return mcb.status == MTLCommandBufferStatusError ? BM_ERR_GPU : BM_OK;
}

// Strict && 100%-element vector verification against pure-double reference.
static void check_vec_strict(const float *got, const double *ref, size_t n,
                             double tol_rel, double tol_abs, int *pass_out,
                             double *rel_out, double *mabs_out)
{
    double num = 0.0, den = 0.0, ma = 0.0, mref = 0.0;
    int nf = 0;
    for (size_t i = 0; i < n; i++) {
        if (!isfinite(got[i]) || !isfinite(ref[i])) {
            nf = 1;
            break;
        }
        double d = (double)got[i] - ref[i];
        double ad = fabs(d);
        double ar = fabs(ref[i]);
        if (ad > ma) ma = ad;
        if (ar > mref) mref = ar;
        num += d * d;
        den += ref[i] * ref[i];
    }
    double rl = nf ? INFINITY : (sqrt(num) / (sqrt(den) + 1e-12));
    if (nf) ma = INFINITY;
    *rel_out = rl;
    *mabs_out = ma;
    *pass_out = (!nf && rl < tol_rel && ma < tol_abs + tol_rel * mref);
}

// ---------------------------------------------------------------------------
// Pure-double Lie-Group & Reference Helpers (Independent of libbaremetal)
// ---------------------------------------------------------------------------

static inline void d_m3_skew(const double w[3], double m[9])
{
    m[0] = 0.0;   m[1] = -w[2]; m[2] = w[1];
    m[3] = w[2];  m[4] = 0.0;   m[5] = -w[0];
    m[6] = -w[1]; m[7] = w[0];  m[8] = 0.0;
}

static inline void d_m3_mul(const double a[9], const double b[9], double c[9])
{
    double t[9];
    for (int r = 0; r < 3; r++)
        for (int k = 0; k < 3; k++)
            t[r * 3 + k] = a[r * 3 + 0] * b[k] + a[r * 3 + 1] * b[3 + k] +
                           a[r * 3 + 2] * b[6 + k];
    memcpy(c, t, sizeof t);
}

static inline void d_m3_mv(const double a[9], const double v[3], double o[3])
{
    double x = a[0] * v[0] + a[1] * v[1] + a[2] * v[2];
    double y = a[3] * v[0] + a[4] * v[1] + a[5] * v[2];
    double z = a[6] * v[0] + a[7] * v[1] + a[8] * v[2];
    o[0] = x; o[1] = y; o[2] = z;
}

static inline void d_m3_t(const double a[9], double t[9])
{
    for (int r = 0; r < 3; r++)
        for (int c = 0; c < 3; c++) t[c * 3 + r] = a[r * 3 + c];
}

static void d_so3_exp(const double w[3], double r[9])
{
    double th2 = w[0] * w[0] + w[1] * w[1] + w[2] * w[2];
    double a, b;
    if (th2 < 1e-8) {
        a = 1.0 - th2 / 6.0 + th2 * th2 / 120.0;
        b = 0.5 - th2 / 24.0 + th2 * th2 / 720.0;
    } else {
        double th = sqrt(th2);
        double sh = sin(0.5 * th);
        a = sin(th) / th;
        b = (2.0 * sh * sh) / th2;
    }
    double wx[9], wx2[9];
    d_m3_skew(w, wx);
    d_m3_mul(wx, wx, wx2);
    for (int i = 0; i < 9; i++)
        r[i] = ((i % 4 == 0) ? 1.0 : 0.0) + a * wx[i] + b * wx2[i];
}

static void d_so3_log(const double r[9], double w[3])
{
    double vx = 0.5 * (r[7] - r[5]);
    double vy = 0.5 * (r[2] - r[6]);
    double vz = 0.5 * (r[3] - r[1]);
    double s = sqrt(vx * vx + vy * vy + vz * vz);
    double c = 0.5 * (r[0] + r[4] + r[8] - 1.0);
    if (c > 1.0) c = 1.0;
    if (c < -1.0) c = -1.0;
    double th = atan2(s, c);
    if (th < 1e-7) {
        double k = 1.0 + th * th / 6.0;
        w[0] = k * vx; w[1] = k * vy; w[2] = k * vz;
        return;
    }
    if (s > 1e-7) {
        double k = th / s;
        w[0] = k * vx; w[1] = k * vy; w[2] = k * vz;
        return;
    }
    double d0 = 0.5 * (r[0] + 1.0), d1 = 0.5 * (r[4] + 1.0), d2 = 0.5 * (r[8] + 1.0);
    double ax[3] = {0, 0, 0};
    if (d0 >= d1 && d0 >= d2) {
        ax[0] = sqrt(fmax(d0, 0.0));
        ax[1] = (r[1] + r[3]) / (4.0 * ax[0]);
        ax[2] = (r[2] + r[6]) / (4.0 * ax[0]);
    } else if (d1 >= d0 && d1 >= d2) {
        ax[1] = sqrt(fmax(d1, 0.0));
        ax[0] = (r[1] + r[3]) / (4.0 * ax[1]);
        ax[2] = (r[5] + r[7]) / (4.0 * ax[1]);
    } else {
        ax[2] = sqrt(fmax(d2, 0.0));
        ax[0] = (r[2] + r[6]) / (4.0 * ax[2]);
        ax[1] = (r[5] + r[7]) / (4.0 * ax[2]);
    }
    double n = sqrt(ax[0] * ax[0] + ax[1] * ax[1] + ax[2] * ax[2]);
    if (n > 0.0) { ax[0] /= n; ax[1] /= n; ax[2] /= n; }
    w[0] = th * ax[0]; w[1] = th * ax[1]; w[2] = th * ax[2];
}

static void d_so3_jr(const double w[3], double jr[9])
{
    double th2 = w[0] * w[0] + w[1] * w[1] + w[2] * w[2];
    double a, b;
    if (th2 < 1e-8) {
        a = 0.5 - th2 / 24.0 + th2 * th2 / 720.0;
        b = 1.0 / 6.0 - th2 / 120.0 + th2 * th2 / 5040.0;
    } else {
        double th = sqrt(th2);
        double sh = sin(0.5 * th);
        a = (2.0 * sh * sh) / th2;
        b = (th - sin(th)) / (th2 * th);
    }
    double wx[9], wx2[9];
    d_m3_skew(w, wx);
    d_m3_mul(wx, wx, wx2);
    for (int i = 0; i < 9; i++)
        jr[i] = ((i % 4 == 0) ? 1.0 : 0.0) - a * wx[i] + b * wx2[i];
}

static void d_so3_jr_inv(const double w[3], double jri[9])
{
    double th2 = w[0] * w[0] + w[1] * w[1] + w[2] * w[2];
    double c;
    if (th2 < 1e-6) {
        c = 1.0 / 12.0 + th2 / 720.0 + th2 * th2 / 30240.0;
    } else {
        double th = sqrt(th2);
        double ht = 0.5 * th;
        double st = sin(ht);
        c = fabs(st) < 1e-12 ? (1.0 / th2)
                             : (1.0 - ht * cos(ht) / st) / th2;
    }
    double wx[9], wx2[9];
    d_m3_skew(w, wx);
    d_m3_mul(wx, wx, wx2);
    for (int i = 0; i < 9; i++)
        jri[i] = ((i % 4 == 0) ? 1.0 : 0.0) + 0.5 * wx[i] + c * wx2[i];
}

static void d_se3_exp(const double xi[6], double t[12])
{
    double nphi[3] = {-xi[0], -xi[1], -xi[2]};
    double jl[9];
    d_so3_exp(xi, t);
    d_so3_jr(nphi, jl);
    d_m3_mv(jl, xi + 3, t + 9);
}

static void d_se3_log(const double t[12], double xi[6])
{
    double nphi[3], jli[9];
    d_so3_log(t, xi);
    nphi[0] = -xi[0]; nphi[1] = -xi[1]; nphi[2] = -xi[2];
    d_so3_jr_inv(nphi, jli);
    d_m3_mv(jli, t + 9, xi + 3);
}

static void d_se3_compose(const double a[12], const double b[12], double o[12])
{
    double r[9], tr[3];
    d_m3_mul(a, b, r);
    d_m3_mv(a, b + 9, tr);
    memcpy(o, r, sizeof r);
    o[9] = tr[0] + a[9]; o[10] = tr[1] + a[10]; o[11] = tr[2] + a[11];
}

static void d_se3_inv(const double a[12], double o[12])
{
    double rt[9], ti[3];
    d_m3_t(a, rt);
    d_m3_mv(rt, a + 9, ti);
    memcpy(o, rt, sizeof rt);
    o[9] = -ti[0]; o[10] = -ti[1]; o[11] = -ti[2];
}

static inline void d_eval_loss(bm_slam_loss loss, double delta, double s,
                               double *rho, double *w)
{
    if (loss == BM_SLAM_LOSS_L2) {
        *rho = s; *w = 1.0;
    } else if (loss == BM_SLAM_LOSS_HUBER) {
        double d2 = delta * delta;
        if (s <= d2) { *rho = s; *w = 1.0; }
        else { double r = sqrt(s); *rho = 2.0 * delta * r - d2; *w = sqrt(delta / r); }
    } else {
        double d2 = delta * delta;
        double u = s / d2;
        *rho = d2 * log1p(u);
        *w = 1.0 / sqrt(1.0 + u);
    }
}

// Parallel pure-double reference for IMU preintegration (with atomic OOM safety)
static int ref_imu_f64_parallel(
    const bm_slam_imu_desc *desc, const float *gyro, const float *accel,
    const float *bias_g, const float *bias_a, double *dr_out, double *dv_out,
    double *dp_out, double *cov_out, double *jac_out)
{
    const uint32_t B = desc->batch, N = desc->n_samples;
    const double dt = (double)desc->dt;
    const double sg2 = (double)desc->sigma_g * (double)desc->sigma_g;
    const double sa2 = (double)desc->sigma_a * (double)desc->sigma_a;
    dispatch_queue_t dq =
        dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0);
    dispatch_apply(SLAMVS_CPU_THREADS, dq, ^(size_t tid) {
        uint32_t b0 = (uint32_t)(((uint64_t)B * tid) / SLAMVS_CPU_THREADS);
        uint32_t b1 = (uint32_t)(((uint64_t)B * (tid + 1u)) / SLAMVS_CPU_THREADS);
        for (uint32_t b = b0; b < b1; b++) {
            double dr[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
            double dv[3] = {0, 0, 0}, dp[3] = {0, 0, 0};
            double bg[3] = {bias_g[b * 3], bias_g[b * 3 + 1], bias_g[b * 3 + 2]};
            double ba[3] = {bias_a[b * 3], bias_a[b * 3 + 1], bias_a[b * 3 + 2]};
            double P[81]; memset(P, 0, sizeof P);
            double jrg[9] = {0}, jvg[9] = {0}, jva[9] = {0}, jpg[9] = {0}, jpa[9] = {0};
            for (uint32_t k = 0; k < N; k++) {
                size_t si = ((size_t)b * N + k) * 3u;
                double w[3] = {(double)gyro[si] - bg[0],
                               (double)gyro[si + 1] - bg[1],
                               (double)gyro[si + 2] - bg[2]};
                double a[3] = {(double)accel[si] - ba[0],
                               (double)accel[si + 1] - ba[1],
                               (double)accel[si + 2] - ba[2]};
                double phi[3] = {w[0] * dt, w[1] * dt, w[2] * dt};
                double dR[9], dRt[9], jr[9];
                d_so3_exp(phi, dR); d_m3_t(dR, dRt); d_so3_jr(phi, jr);

                double ax[9], rax[9];
                d_m3_skew(a, ax); d_m3_mul(dr, ax, rax);

                // Covariance
                double A[81]; memset(A, 0, sizeof A);
                for (int r = 0; r < 3; r++) {
                    for (int c = 0; c < 3; c++) {
                        A[r * 9 + c] = dRt[r * 3 + c];
                        A[(r + 3) * 9 + c] = -rax[r * 3 + c] * dt;
                        A[(r + 6) * 9 + c] = -0.5 * rax[r * 3 + c] * dt * dt;
                    }
                    A[(r + 3) * 9 + (r + 3)] = 1.0;
                    A[(r + 6) * 9 + (r + 3)] = dt;
                    A[(r + 6) * 9 + (r + 6)] = 1.0;
                }
                double AP[81], Pn[81];
                for (int r = 0; r < 9; r++)
                    for (int c = 0; c < 9; c++) {
                        double s = 0.0;
                        for (int m = 0; m < 9; m++) s += A[r * 9 + m] * P[m * 9 + c];
                        AP[r * 9 + c] = s;
                    }
                for (int r = 0; r < 9; r++)
                    for (int c = 0; c < 9; c++) {
                        double s = 0.0;
                        for (int m = 0; m < 9; m++) s += AP[r * 9 + m] * A[c * 9 + m];
                        Pn[r * 9 + c] = s;
                    }
                double ng = sg2 * dt, na = sa2 * dt;
                double jrt[9], jj[9]; d_m3_t(jr, jrt); d_m3_mul(jr, jrt, jj);
                for (int r = 0; r < 3; r++) {
                    for (int c = 0; c < 3; c++) {
                        Pn[r * 9 + c] += ng * jj[r * 3 + c];
                        double rr = (r == c) ? 1.0 : 0.0;
                        Pn[(r + 3) * 9 + (c + 3)] += na * rr;
                        Pn[(r + 3) * 9 + (c + 6)] += 0.5 * na * dt * rr;
                        Pn[(r + 6) * 9 + (c + 3)] += 0.5 * na * dt * rr;
                        Pn[(r + 6) * 9 + (c + 6)] += 0.25 * na * dt * dt * rr;
                    }
                }
                for (int r = 0; r < 9; r++)
                    for (int c = 0; c < 9; c++)
                        P[r * 9 + c] = 0.5 * (Pn[r * 9 + c] + Pn[c * 9 + r]);

                // Bias Jacobians
                double rax_jrg[9], dj[9];
                d_m3_mul(rax, jrg, rax_jrg);
                double hd = 0.5 * dt * dt;
                for (int i = 0; i < 9; i++) {
                    jpg[i] += jvg[i] * dt - hd * rax_jrg[i];
                    jpa[i] += jva[i] * dt - hd * dr[i];
                    jvg[i] -= dt * rax_jrg[i];
                    jva[i] -= dt * dr[i];
                }
                d_m3_mul(dRt, jrg, dj);
                for (int i = 0; i < 9; i++) jrg[i] = dj[i] - jr[i] * dt;

                double ra[3], drn[9];
                d_m3_mv(dr, a, ra);
                for (int i = 0; i < 3; i++) {
                    dp[i] += dv[i] * dt + hd * ra[i];
                    dv[i] += ra[i] * dt;
                }
                d_m3_mul(dr, dR, drn);
                memcpy(dr, drn, sizeof dr);
            }
            memcpy(dr_out + (size_t)b * 9u, dr, 9 * sizeof(double));
            memcpy(dv_out + (size_t)b * 3u, dv, 3 * sizeof(double));
            memcpy(dp_out + (size_t)b * 3u, dp, 3 * sizeof(double));
            memcpy(cov_out + (size_t)b * 81u, P, 81 * sizeof(double));
            double *jo = jac_out + (size_t)b * 45u;
            memcpy(jo + 0, jrg, 9 * sizeof(double));
            memcpy(jo + 9, jvg, 9 * sizeof(double));
            memcpy(jo + 18, jva, 9 * sizeof(double));
            memcpy(jo + 27, jpg, 9 * sizeof(double));
            memcpy(jo + 36, jpa, 9 * sizeof(double));
        }
    });
    return 1;
}

// Parallel pure-double reference for Reprojection + Huber + Jacobians
static void ref_reproj_f64_parallel(
    const bm_slam_reproj_desc *desc, const float *poses, const float *points,
    const uint32_t *obs_cam, const uint32_t *obs_pt, const float *obs_uv,
    double *res_out, double *jc_out, double *jp_out, double *w_out,
    double *cost_out, double *rmse_out)
{
    const uint32_t no = desc->n_obs;
    const double fx = desc->intr.fx, fy = desc->intr.fy;
    const double cx = desc->intr.cx, cy = desc->intr.cy;
    const double k1 = desc->intr.k1, k2 = desc->intr.k2;
    const double p1 = desc->intr.p1, p2 = desc->intr.p2;
    const double hd = desc->huber_delta;
    const bm_slam_loss loss = desc->loss;
    double p_cost[SLAMVS_CPU_THREADS] = {0};
    double p_sq[SLAMVS_CPU_THREADS] = {0};
    double *p_cost_p = p_cost, *p_sq_p = p_sq;
    dispatch_queue_t dq =
        dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0);
    dispatch_apply(SLAMVS_CPU_THREADS, dq, ^(size_t tid) {
        uint32_t k0 = (uint32_t)(((uint64_t)no * tid) / SLAMVS_CPU_THREADS);
        uint32_t k1_i = (uint32_t)(((uint64_t)no * (tid + 1u)) / SLAMVS_CPU_THREADS);
        double lc = 0.0, lsq = 0.0;
        for (uint32_t k = k0; k < k1_i; k++) {
            uint32_t ci = obs_cam[k], pi = obs_pt[k];
            const float *T = poses + (size_t)ci * 12u;
            const float *P = points + (size_t)pi * 3u;
            double X = T[0] * (double)P[0] + T[1] * (double)P[1] + T[2] * (double)P[2] + T[9];
            double Y = T[3] * (double)P[0] + T[4] * (double)P[1] + T[5] * (double)P[2] + T[10];
            double Z = T[6] * (double)P[0] + T[7] * (double)P[1] + T[8] * (double)P[2] + T[11];
            double iz = 1.0 / Z, x = X * iz, y = Y * iz;
            double x2 = x * x, y2 = y * y, xy = x * y, r2 = x2 + y2;
            double rad = 1.0 + r2 * (k1 + k2 * r2);
            double xd = x * rad + 2.0 * p1 * xy + p2 * (r2 + 2.0 * x2);
            double yd = y * rad + p1 * (r2 + 2.0 * y2) + 2.0 * p2 * xy;
            double eu = fx * xd + cx - (double)obs_uv[2u * (size_t)k];
            double ev = fy * yd + cy - (double)obs_uv[2u * (size_t)k + 1u];
            double s = eu * eu + ev * ev;
            double rho, w;
            d_eval_loss(loss, hd, s, &rho, &w);
            lc += 0.5 * rho; lsq += s;
            if (res_out) { res_out[2u * (size_t)k] = w * eu; res_out[2u * (size_t)k + 1u] = w * ev; }
            if (w_out) w_out[k] = w;
            if (jc_out || jp_out) {
                double dr = k1 + 2.0 * k2 * r2;
                double d00 = rad + 2.0 * x2 * dr + 2.0 * p1 * y + 6.0 * p2 * x;
                double d01 = 2.0 * xy * dr + 2.0 * p1 * x + 2.0 * p2 * y;
                double d11 = rad + 2.0 * y2 * dr + 6.0 * p1 * y + 2.0 * p2 * x;
                double j00 = w * fx * iz * d00, j01 = w * fx * iz * d01;
                double j02 = -(j00 * x + j01 * y);
                double j10 = w * fy * iz * d01, j11 = w * fy * iz * d11;
                double j12 = -(j10 * x + j11 * y);
                if (jc_out) {
                    double *jc = jc_out + (size_t)k * 12u;
                    jc[0] = -j01 * Z + j02 * Y; jc[1] = j00 * Z - j02 * X;
                    jc[2] = -j00 * Y + j01 * X; jc[3] = j00; jc[4] = j01; jc[5] = j02;
                    jc[6] = -j11 * Z + j12 * Y; jc[7] = j10 * Z - j12 * X;
                    jc[8] = -j10 * Y + j11 * X; jc[9] = j10; jc[10] = j11; jc[11] = j12;
                }
                if (jp_out) {
                    double *jp = jp_out + (size_t)k * 6u;
                    jp[0] = j00 * T[0] + j01 * T[3] + j02 * T[6];
                    jp[1] = j00 * T[1] + j01 * T[4] + j02 * T[7];
                    jp[2] = j00 * T[2] + j01 * T[5] + j02 * T[8];
                    jp[3] = j10 * T[0] + j11 * T[3] + j12 * T[6];
                    jp[4] = j10 * T[1] + j11 * T[4] + j12 * T[7];
                    jp[5] = j10 * T[2] + j11 * T[5] + j12 * T[8];
                }
            }
        }
        p_cost_p[tid] = lc;
        p_sq_p[tid] = lsq;
    });
    double tc = 0.0, tsq = 0.0;
    for (uint32_t t = 0; t < SLAMVS_CPU_THREADS; t++) { tc += p_cost[t]; tsq += p_sq[t]; }
    if (cost_out) *cost_out = tc;
    if (rmse_out) *rmse_out = sqrt(tsq / (double)no);
}

static double ref_pgo_cost_f64_parallel(
    const bm_slam_pgo_desc *desc, const float *poses, const uint32_t *ei,
    const uint32_t *ej, const float *emeas, const float *einfo)
{
    const uint32_t ne = desc->n_edges;
    const bm_slam_loss loss = desc->loss;
    const double hd = desc->huber_delta;
    double p_cost[SLAMVS_CPU_THREADS] = {0};
    double *p_cost_p = p_cost;
    dispatch_queue_t dq =
        dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0);
    dispatch_apply(SLAMVS_CPU_THREADS, dq, ^(size_t tid) {
        uint32_t e0 = (uint32_t)(((uint64_t)ne * tid) / SLAMVS_CPU_THREADS);
        uint32_t e1 = (uint32_t)(((uint64_t)ne * (tid + 1u)) / SLAMVS_CPU_THREADS);
        double lc = 0.0;
        for (uint32_t e = e0; e < e1; e++) {
            double tu[12], tv[12], zm[12];
            for (int i = 0; i < 12; i++) {
                tu[i] = poses[(size_t)ei[e] * 12u + i];
                tv[i] = poses[(size_t)ej[e] * 12u + i];
                zm[i] = emeas[(size_t)e * 12u + i];
            }
            double tui[12], trel[12], zmi[12], et[12], ev[6];
            d_se3_inv(tu, tui); d_se3_compose(tui, tv, trel);
            d_se3_inv(zm, zmi); d_se3_compose(zmi, trel, et);
            d_se3_log(et, ev);
            double om[36];
            if (einfo) {
                const float *pk = einfo + (size_t)e * 21u;
                int idx = 0;
                for (int r = 0; r < 6; r++)
                    for (int c = r; c < 6; c++) om[r * 6 + c] = om[c * 6 + r] = pk[idx++];
            } else {
                memset(om, 0, sizeof om);
                for (int i = 0; i < 6; i++) om[i * 6 + i] = 1.0;
            }
            double s = 0.0;
            for (int r = 0; r < 6; r++) {
                double row = 0.0;
                for (int c = 0; c < 6; c++) row += om[r * 6 + c] * ev[c];
                s += ev[r] * row;
            }
            double rho, w;
            d_eval_loss(loss, hd, fmax(s, 0.0), &rho, &w);
            lc += 0.5 * rho;
        }
        p_cost_p[tid] = lc;
    });
    double tc = 0.0;
    for (uint32_t t = 0; t < SLAMVS_CPU_THREADS; t++) tc += p_cost[t];
    return tc;
}

// ---------------------------------------------------------------------------
// FP32 Helpers & 10-Core Zero-Malloc GCD Baselines (All 4 Pillars)
// ---------------------------------------------------------------------------

static inline int s6_idx(int r, int c)
{
    if (r > c) { int t = r; r = c; c = t; }
    return r * 6 - (r * (r - 1)) / 2 + (c - r);
}

static inline void f_chol3_inv(const float a[6], float inv[6])
{
    float l00 = sqrtf(fmaxf(a[0], 1e-30f));
    float l10 = a[1] / l00, l20 = a[2] / l00;
    float l11 = sqrtf(fmaxf(a[3] - l10 * l10, 1e-30f));
    float l21 = (a[4] - l20 * l10) / l11;
    float l22 = sqrtf(fmaxf(a[5] - l20 * l20 - l21 * l21, 1e-30f));
    float m00 = 1.0f / l00, m11 = 1.0f / l11, m22 = 1.0f / l22;
    float m10 = -l10 * m00 * m11;
    float m21 = -l21 * m11 * m22;
    float m20 = -(l20 * m00 + l21 * m10) * m22;
    inv[0] = m00 * m00 + m10 * m10 + m20 * m20;
    inv[1] = m10 * m11 + m20 * m21;
    inv[2] = m20 * m22;
    inv[3] = m11 * m11 + m21 * m21;
    inv[4] = m21 * m22;
    inv[5] = m22 * m22;
}

static inline void f_chol6_inv(const float a[21], float inv[21])
{
    float l[6][6] = {{0}};
    for (int i = 0; i < 6; i++)
        for (int j = 0; j <= i; j++) {
            float s = a[s6_idx(j, i)];
            for (int k = 0; k < j; k++) s -= l[i][k] * l[j][k];
            l[i][j] = (i == j) ? sqrtf(fmaxf(s, 1e-30f)) : (s / l[j][j]);
        }
    float m[6][6] = {{0}};
    for (int i = 0; i < 6; i++) {
        m[i][i] = 1.0f / l[i][i];
        for (int j = 0; j < i; j++) {
            float s = 0.0f;
            for (int k = j; k < i; k++) s += l[i][k] * m[k][j];
            m[i][j] = -s * m[i][i];
        }
    }
    int idx = 0;
    for (int r = 0; r < 6; r++)
        for (int c = r; c < 6; c++) {
            float s = 0.0f;
            for (int k = c; k < 6; k++) s += m[k][r] * m[k][c];
            inv[idx++] = s;
        }
}

static inline void f_s6_mv(const float m[21], const float v[6], float o[6])
{
    o[0] = m[0]*v[0] + m[1]*v[1] + m[2]*v[2] + m[3]*v[3] + m[4]*v[4] + m[5]*v[5];
    o[1] = m[1]*v[0] + m[6]*v[1] + m[7]*v[2] + m[8]*v[3] + m[9]*v[4] + m[10]*v[5];
    o[2] = m[2]*v[0] + m[7]*v[1] + m[11]*v[2] + m[12]*v[3] + m[13]*v[4] + m[14]*v[5];
    o[3] = m[3]*v[0] + m[8]*v[1] + m[12]*v[2] + m[15]*v[3] + m[16]*v[4] + m[17]*v[5];
    o[4] = m[4]*v[0] + m[9]*v[1] + m[13]*v[2] + m[16]*v[3] + m[18]*v[4] + m[19]*v[5];
    o[5] = m[5]*v[0] + m[10]*v[1] + m[14]*v[2] + m[17]*v[3] + m[19]*v[4] + m[20]*v[5];
}

static inline void f_eval_loss(bm_slam_loss loss, float hd, float s,
                               float *rho, float *w)
{
    if (loss == BM_SLAM_LOSS_L2) { *rho = s; *w = 1.0f; }
    else if (loss == BM_SLAM_LOSS_HUBER) {
        float d2 = hd * hd;
        if (s <= d2) { *rho = s; *w = 1.0f; }
        else { float r = sqrtf(s); *rho = 2.0f * hd * r - d2; *w = sqrtf(hd / r); }
    } else {
        float d2 = hd * hd, u = s / d2;
        *rho = d2 * log1pf(u);
        *w = 1.0f / sqrtf(1.0f + u);
    }
}

static inline void f_m3_mul(const float a[9], const float b[9], float o[9])
{
    float t[9];
    for (int r = 0; r < 3; r++)
        for (int c = 0; c < 3; c++)
            t[r * 3 + c] = a[r * 3] * b[c] + a[r * 3 + 1] * b[3 + c] + a[r * 3 + 2] * b[6 + c];
    memcpy(o, t, sizeof t);
}

static inline void f_m3_mul_bt(const float a[9], const float b[9], float o[9])
{
    float t[9];
    for (int r = 0; r < 3; r++)
        for (int c = 0; c < 3; c++)
            t[r * 3 + c] = a[r * 3] * b[c * 3] + a[r * 3 + 1] * b[c * 3 + 1] + a[r * 3 + 2] * b[c * 3 + 2];
    memcpy(o, t, sizeof t);
}

static inline void f_m3_mul_at(const float a[9], const float b[9], float o[9])
{
    float t[9];
    for (int r = 0; r < 3; r++)
        for (int c = 0; c < 3; c++)
            t[r * 3 + c] = a[r] * b[c] + a[3 + r] * b[3 + c] + a[6 + r] * b[6 + c];
    memcpy(o, t, sizeof t);
}

// 10-Core Zero-Malloc GCD Baseline 1: Forster IMU Preintegration
static void gcd_imu_run(const bm_slam_imu_desc *desc, const float *gyro,
                        const float *accel, const float *bg_arr,
                        const float *ba_arr, float *dr_out, float *dv_out,
                        float *dp_out, float *cov_out, float *jac_out)
{
    const uint32_t B = desc->batch, N = desc->n_samples;
    const float dt = desc->dt;
    const float hdt = 0.5f * dt, hdt2 = 0.5f * dt * dt;
    const float sg2_dt = desc->sigma_g * desc->sigma_g * dt;
    const float sa2_dt = desc->sigma_a * desc->sigma_a * dt;
    dispatch_queue_t dq =
        dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0);
    dispatch_apply(SLAMVS_CPU_THREADS, dq, ^(size_t tid) {
        uint32_t b0 = (uint32_t)(((uint64_t)B * tid) / SLAMVS_CPU_THREADS);
        uint32_t b1 = (uint32_t)(((uint64_t)B * (tid + 1u)) / SLAMVS_CPU_THREADS);
        for (uint32_t b = b0; b < b1; b++) {
            float dR[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
            float dv[3] = {0, 0, 0}, dp[3] = {0, 0, 0};
            float bg[3] = {bg_arr[b * 3], bg_arr[b * 3 + 1], bg_arr[b * 3 + 2]};
            float ba[3] = {ba_arr[b * 3], ba_arr[b * 3 + 1], ba_arr[b * 3 + 2]};
            float c00[9] = {0}, c01[9] = {0}, c02[9] = {0};
            float c11[9] = {0}, c12[9] = {0}, c22[9] = {0};
            float jrg[9] = {0}, jvg[9] = {0}, jva[9] = {0}, jpg[9] = {0}, jpa[9] = {0};
            const float *gp = gyro + (size_t)b * N * 3u;
            const float *ap = accel + (size_t)b * N * 3u;
            for (uint32_t k = 0; k < N; k++) {
                float w[3] = {gp[3 * k] - bg[0], gp[3 * k + 1] - bg[1], gp[3 * k + 2] - bg[2]};
                float a[3] = {ap[3 * k] - ba[0], ap[3 * k + 1] - ba[1], ap[3 * k + 2] - ba[2]};
                float phi[3] = {w[0] * dt, w[1] * dt, w[2] * dt};
                float dRs[9], jrs[9];
                bm_slam_so3_exp_f32(phi, dRs);
                bm_slam_so3_jr_f32(phi, jrs);

                float ax[9] = {0, -a[2], a[1], a[2], 0, -a[0], -a[1], a[0], 0};
                float dax[9], fvr[9];
                f_m3_mul(dR, ax, dax);
                for (int i = 0; i < 9; i++) fvr[i] = -dax[i] * dt;

                // Bias Jacobians
                float abg[9], njr[9];
                f_m3_mul(fvr, jrg, abg);
                for (int i = 0; i < 9; i++) {
                    jpg[i] += jvg[i] * dt + abg[i] * hdt;
                    jpa[i] += jva[i] * dt - dR[i] * hdt2;
                    jvg[i] += abg[i];
                    jva[i] -= dR[i] * dt;
                }
                f_m3_mul_at(dRs, jrg, njr);
                for (int i = 0; i < 9; i++) jrg[i] = njr[i] - jrs[i] * dt;

                // 9x9 Block Covariance
                float frr[9];
                for (int r = 0; r < 3; r++)
                    for (int c = 0; c < 3; c++) frr[r * 3 + c] = dRs[c * 3 + r];
                float vrc00[9], prc00[9], vrc01[9], prc01[9], vrc02[9], prc02[9];
                float c00vt[9], c00pt[9], c01tpt[9], t0[9], t1[9], qrr[9];
                float n00[9], n01[9], n02[9], n11[9], n12[9], n22[9];
                f_m3_mul(fvr, c00, vrc00);
                f_m3_mul(fvr, c01, vrc01);
                f_m3_mul(fvr, c02, vrc02);
                f_m3_mul_bt(c00, fvr, c00vt);
                for (int i = 0; i < 9; i++) {
                    prc00[i] = vrc00[i] * hdt;
                    prc01[i] = vrc01[i] * hdt;
                    prc02[i] = vrc02[i] * hdt;
                    c00pt[i] = c00vt[i] * hdt;
                }
                f_m3_mul(frr, c00, t0);
                f_m3_mul_bt(t0, frr, n00);
                f_m3_mul_bt(jrs, jrs, qrr);
                for (int i = 0; i < 9; i++) n00[i] += sg2_dt * qrr[i];

                for (int i = 0; i < 9; i++) t0[i] = c00vt[i] + c01[i];
                f_m3_mul(frr, t0, n01);
                for (int i = 0; i < 9; i++) t0[i] = c00pt[i] + c01[i] * dt + c02[i];
                f_m3_mul(frr, t0, n02);

                f_m3_mul_bt(vrc00, fvr, t0);
                for (int r = 0; r < 3; r++)
                    for (int c = 0; c < 3; c++)
                        n11[r * 3 + c] = t0[r * 3 + c] + vrc01[r * 3 + c] +
                                         vrc01[c * 3 + r] + c11[r * 3 + c];
                n11[0] += sa2_dt; n11[4] += sa2_dt; n11[8] += sa2_dt;

                f_m3_mul_bt(vrc00, fvr, t0);
                for (int i = 0; i < 9; i++) t0[i] *= hdt;
                f_m3_mul_at(c01, fvr, c01tpt);
                for (int i = 0; i < 9; i++) c01tpt[i] *= hdt;
                for (int i = 0; i < 9; i++)
                    n12[i] = t0[i] + vrc01[i] * dt + vrc02[i] + c01tpt[i] +
                             c11[i] * dt + c12[i];
                n12[0] += sa2_dt * hdt; n12[4] += sa2_dt * hdt; n12[8] += sa2_dt * hdt;

                f_m3_mul_bt(prc00, fvr, t1);
                for (int i = 0; i < 9; i++) t1[i] *= hdt;
                for (int r = 0; r < 3; r++)
                    for (int c = 0; c < 3; c++) {
                        int idx = r * 3 + c, tr = c * 3 + r;
                        n22[idx] = t1[idx] +
                                   dt * (prc01[idx] + prc01[tr] + c12[idx] + c12[tr]) +
                                   prc02[idx] + prc02[tr] +
                                   dt * dt * c11[idx] + c22[idx];
                    }
                const float na_pp = sa2_dt * hdt * hdt;
                n22[0] += na_pp; n22[4] += na_pp; n22[8] += na_pp;

                for (int r = 0; r < 3; r++)
                    for (int c = 0; c < 3; c++) {
                        int i0 = r * 3 + c, i1 = c * 3 + r;
                        c00[i0] = 0.5f * (n00[i0] + n00[i1]);
                        c11[i0] = 0.5f * (n11[i0] + n11[i1]);
                        c22[i0] = 0.5f * (n22[i0] + n22[i1]);
                        c01[i0] = n01[i0]; c02[i0] = n02[i0]; c12[i0] = n12[i0];
                    }

                // State propagation
                float ra[3] = {
                    dR[0]*a[0] + dR[1]*a[1] + dR[2]*a[2],
                    dR[3]*a[0] + dR[4]*a[1] + dR[5]*a[2],
                    dR[6]*a[0] + dR[7]*a[1] + dR[8]*a[2],
                };
                for (int i = 0; i < 3; i++) {
                    dp[i] += dv[i] * dt + ra[i] * hdt2;
                    dv[i] += ra[i] * dt;
                }
                f_m3_mul(dR, dRs, dR);
            }
            memcpy(dr_out + (size_t)b * 9u, dR, 9 * sizeof(float));
            memcpy(dv_out + (size_t)b * 3u, dv, 3 * sizeof(float));
            memcpy(dp_out + (size_t)b * 3u, dp, 3 * sizeof(float));
            float *co = cov_out + (size_t)b * 81u;
            for (int r = 0; r < 3; r++)
                for (int c = 0; c < 3; c++) {
                    co[r * 9 + c] = c00[r * 3 + c];
                    co[r * 9 + (c + 3)] = c01[r * 3 + c];
                    co[r * 9 + (c + 6)] = c02[r * 3 + c];
                    co[(r + 3) * 9 + c] = c01[c * 3 + r];
                    co[(r + 3) * 9 + (c + 3)] = c11[r * 3 + c];
                    co[(r + 3) * 9 + (c + 6)] = c12[r * 3 + c];
                    co[(r + 6) * 9 + c] = c02[c * 3 + r];
                    co[(r + 6) * 9 + (c + 3)] = c12[c * 3 + r];
                    co[(r + 6) * 9 + (c + 6)] = c22[r * 3 + c];
                }
            float *jo = jac_out + (size_t)b * 45u;
            memcpy(jo + 0, jrg, 9 * sizeof(float));
            memcpy(jo + 9, jvg, 9 * sizeof(float));
            memcpy(jo + 18, jva, 9 * sizeof(float));
            memcpy(jo + 27, jpg, 9 * sizeof(float));
            memcpy(jo + 36, jpa, 9 * sizeof(float));
        }
    });
}

// 10-Core Zero-Malloc GCD Baseline 2: Brown-Conrady Reprojection + Huber + Jacobians
static void gcd_reproj_run(
    const bm_slam_reproj_desc *desc, const float *poses, const float *points,
    const uint32_t *obs_cam, const uint32_t *obs_pt, const float *obs_uv,
    float *res_out, float *jc_out, float *jp_out, float *w_out)
{
    const uint32_t no = desc->n_obs;
    const float fx = desc->intr.fx, fy = desc->intr.fy;
    const float cx = desc->intr.cx, cy = desc->intr.cy;
    const float k1 = desc->intr.k1, k2 = desc->intr.k2;
    const float p1 = desc->intr.p1, p2 = desc->intr.p2;
    const float hd = desc->huber_delta;
    const bm_slam_loss loss = desc->loss;
    dispatch_queue_t dq =
        dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0);
    dispatch_apply(SLAMVS_CPU_THREADS, dq, ^(size_t tid) {
        uint32_t k0 = (uint32_t)(((uint64_t)no * tid) / SLAMVS_CPU_THREADS);
        uint32_t k1_i = (uint32_t)(((uint64_t)no * (tid + 1u)) / SLAMVS_CPU_THREADS);
        for (uint32_t k = k0; k < k1_i; k++) {
            uint32_t ci = obs_cam[k], pi = obs_pt[k];
            const float *T = poses + (size_t)ci * 12u;
            const float *P = points + (size_t)pi * 3u;
            float px = P[0], py = P[1], pz = P[2];
            float X = T[0]*px + T[1]*py + T[2]*pz + T[9];
            float Y = T[3]*px + T[4]*py + T[5]*pz + T[10];
            float Z = T[6]*px + T[7]*py + T[8]*pz + T[11];
            float iz = 1.0f / Z, x = X * iz, y = Y * iz;
            float x2 = x * x, y2 = y * y, xy = x * y, r2 = x2 + y2;
            float rad = 1.0f + r2 * (k1 + k2 * r2);
            float xd = x * rad + 2.0f * p1 * xy + p2 * (r2 + 2.0f * x2);
            float yd = y * rad + p1 * (r2 + 2.0f * y2) + 2.0f * p2 * xy;
            float eu = fx * xd + cx - obs_uv[2u * (size_t)k];
            float ev = fy * yd + cy - obs_uv[2u * (size_t)k + 1u];
            float rho, w;
            f_eval_loss(loss, hd, eu * eu + ev * ev, &rho, &w);
            res_out[2u * (size_t)k] = w * eu;
            res_out[2u * (size_t)k + 1u] = w * ev;
            w_out[k] = w;
            float dr = k1 + 2.0f * k2 * r2;
            float d00 = rad + 2.0f * x2 * dr + 2.0f * p1 * y + 6.0f * p2 * x;
            float d01 = 2.0f * xy * dr + 2.0f * p1 * x + 2.0f * p2 * y;
            float d11 = rad + 2.0f * y2 * dr + 6.0f * p1 * y + 2.0f * p2 * x;
            float j00 = w * fx * iz * d00, j01 = w * fx * iz * d01;
            float j02 = -(j00 * x + j01 * y);
            float j10 = w * fy * iz * d01, j11 = w * fy * iz * d11;
            float j12 = -(j10 * x + j11 * y);
            float *jc = jc_out + (size_t)k * 12u;
            jc[0] = -j01*Z + j02*Y; jc[1] = j00*Z - j02*X; jc[2] = -j00*Y + j01*X;
            jc[3] = j00; jc[4] = j01; jc[5] = j02;
            jc[6] = -j11*Z + j12*Y; jc[7] = j10*Z - j12*X; jc[8] = -j10*Y + j11*X;
            jc[9] = j10; jc[10] = j11; jc[11] = j12;
            float *jp = jp_out + (size_t)k * 6u;
            jp[0] = j00*T[0] + j01*T[3] + j02*T[6];
            jp[1] = j00*T[1] + j01*T[4] + j02*T[7];
            jp[2] = j00*T[2] + j01*T[5] + j02*T[8];
            jp[3] = j10*T[0] + j11*T[3] + j12*T[6];
            jp[4] = j10*T[1] + j11*T[4] + j12*T[7];
            jp[5] = j10*T[2] + j11*T[5] + j12*T[8];
        }
    });
}

// ---------------------------------------------------------------------------
// Pre-Allocated Zero-Malloc BA & PGO Baselines (GCD 10-Core + Accelerate)
// ---------------------------------------------------------------------------

typedef struct ba_base_ctx {
    uint32_t nc, np, no, nf, n_free;
    uint32_t *pt_off;     // [np + 1]
    uint32_t *obs_cam;    // [no]
    float *obs_uv;        // [no * 2]
    float *obs_jac;       // [no * 8]
    float *u_tls;         // [SLAMVS_CPU_THREADS * nc * 21]
    float *gc_tls;        // [SLAMVS_CPU_THREADS * nc * 6]
    float *u_blk;         // [nc * 21]
    float *ud_blk;        // [nc * 21]
    float *m_inv;         // [nc * 21]
    float *g_c;           // [nc * 6]
    float *v_blk;         // [np * 6]
    float *v_inv;         // [np * 6]
    float *g_p;           // [np * 3]
    float *b_s;           // [nc * 6]
    float *dc;            // [nc * 6]
    float *r_v;           // [nc * 6]
    float *z_v;           // [nc * 6]
    float *p_v;           // [nc * 6]
    float *q_v;           // [nc * 6]
    float *q_tls;         // [SLAMVS_CPU_THREADS * nc * 6]
    float *poses_tr;      // [nc * 12]
    float *pts_tr;        // [np * 3]
    // Dense Schur matrix S [(6*n_free) x (6*n_free)] column-major for Accelerate sposv_
    int has_dense;
    float *s_dense;
    float *b_dense;
} ba_base_ctx;

static void ba_base_free(ba_base_ctx *b)
{
    free(b->pt_off); free(b->obs_cam); free(b->obs_uv); free(b->obs_jac);
    free(b->u_tls); free(b->gc_tls); free(b->u_blk); free(b->ud_blk);
    free(b->m_inv); free(b->g_c); free(b->v_blk); free(b->v_inv); free(b->g_p);
    free(b->b_s); free(b->dc); free(b->r_v); free(b->z_v); free(b->p_v);
    free(b->q_v); free(b->q_tls); free(b->poses_tr); free(b->pts_tr);
    free(b->s_dense); free(b->b_dense);
    memset(b, 0, sizeof *b);
}

static int ba_base_init(ba_base_ctx *b, const bm_slam_ba_desc *desc,
                        const uint32_t *oc, const uint32_t *op,
                        const float *uv, int allow_dense)
{
    memset(b, 0, sizeof *b);
    b->nc = desc->n_cams; b->np = desc->n_pts; b->no = desc->n_obs;
    b->nf = desc->n_fixed_cams; b->n_free = b->nc - b->nf;
    const size_t nc = b->nc, np = b->np, no = b->no;
    b->pt_off = (uint32_t *)calloc(np + 1u, sizeof(uint32_t));
    uint32_t *cur = (uint32_t *)malloc(np * sizeof(uint32_t));
    b->obs_cam = (uint32_t *)malloc(no * sizeof(uint32_t));
    b->obs_uv = (float *)malloc(no * 2u * sizeof(float));
    b->obs_jac = (float *)malloc(no * 8u * sizeof(float));
    b->u_tls = (float *)malloc((size_t)SLAMVS_CPU_THREADS * nc * 21u * sizeof(float));
    b->gc_tls = (float *)malloc((size_t)SLAMVS_CPU_THREADS * nc * 6u * sizeof(float));
    b->u_blk = (float *)malloc(nc * 21u * sizeof(float));
    b->ud_blk = (float *)malloc(nc * 21u * sizeof(float));
    b->m_inv = (float *)malloc(nc * 21u * sizeof(float));
    b->g_c = (float *)malloc(nc * 6u * sizeof(float));
    b->v_blk = (float *)malloc(np * 6u * sizeof(float));
    b->v_inv = (float *)malloc(np * 6u * sizeof(float));
    b->g_p = (float *)malloc(np * 3u * sizeof(float));
    b->b_s = (float *)malloc(nc * 6u * sizeof(float));
    b->dc = (float *)malloc(nc * 6u * sizeof(float));
    b->r_v = (float *)malloc(nc * 6u * sizeof(float));
    b->z_v = (float *)malloc(nc * 6u * sizeof(float));
    b->p_v = (float *)malloc(nc * 6u * sizeof(float));
    b->q_v = (float *)malloc(nc * 6u * sizeof(float));
    b->q_tls = (float *)malloc((size_t)SLAMVS_CPU_THREADS * nc * 6u * sizeof(float));
    b->poses_tr = (float *)malloc(nc * 12u * sizeof(float));
    b->pts_tr = (float *)malloc(np * 3u * sizeof(float));
    if (!b->pt_off || !cur || !b->obs_cam || !b->obs_uv || !b->obs_jac ||
        !b->u_tls || !b->gc_tls || !b->u_blk || !b->ud_blk || !b->m_inv ||
        !b->g_c || !b->v_blk || !b->v_inv || !b->g_p || !b->b_s || !b->dc ||
        !b->r_v || !b->z_v || !b->p_v || !b->q_v || !b->q_tls || !b->poses_tr ||
        !b->pts_tr) {
        free(cur);
        ba_base_free(b);
        return 0;
    }
    for (size_t k = 0; k < no; k++) b->pt_off[op[k] + 1u]++;
    for (size_t p = 0; p < np; p++) {
        b->pt_off[p + 1u] += b->pt_off[p];
        cur[p] = b->pt_off[p];
    }
    for (size_t k = 0; k < no; k++) {
        uint32_t dst = cur[op[k]]++;
        b->obs_cam[dst] = oc[k];
        b->obs_uv[2u * (size_t)dst] = uv[2u * k];
        b->obs_uv[2u * (size_t)dst + 1u] = uv[2u * k + 1u];
    }
    free(cur);
    if (allow_dense && b->n_free * 6u <= 6144u) {
        size_t n = (size_t)b->n_free * 6u;
        b->s_dense = (float *)malloc(n * n * sizeof(float));
        b->b_dense = (float *)malloc(n * sizeof(float));
        if (b->s_dense && b->b_dense) b->has_dense = 1;
        else { free(b->s_dense); free(b->b_dense); b->s_dense = b->b_dense = NULL; }
    }
    return 1;
}

static double ba_base_linearize(ba_base_ctx *b, const bm_slam_ba_desc *desc,
                                const float *poses, const float *points)
{
    const uint32_t nc = b->nc, np = b->np, nf = b->nf;
    const float fx = desc->intr.fx, fy = desc->intr.fy;
    const float cx = desc->intr.cx, cy = desc->intr.cy;
    const float k1 = desc->intr.k1, k2 = desc->intr.k2;
    const float p1 = desc->intr.p1, p2 = desc->intr.p2;
    const float hd = desc->huber_delta;
    const bm_slam_loss loss = desc->loss;
    double costs[SLAMVS_CPU_THREADS] = {0};
    double *costs_p = costs;
    dispatch_queue_t dq =
        dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0);
    dispatch_apply(SLAMVS_CPU_THREADS, dq, ^(size_t tid) {
        float *ul = b->u_tls + tid * (size_t)nc * 21u;
        float *gl = b->gc_tls + tid * (size_t)nc * 6u;
        memset(ul, 0, (size_t)nc * 21u * sizeof(float));
        memset(gl, 0, (size_t)nc * 6u * sizeof(float));
        uint32_t p0 = (uint32_t)(((uint64_t)np * tid) / SLAMVS_CPU_THREADS);
        uint32_t p1_i = (uint32_t)(((uint64_t)np * (tid + 1u)) / SLAMVS_CPU_THREADS);
        double lc = 0.0;
        for (uint32_t p = p0; p < p1_i; p++) {
            float px = points[3u * (size_t)p], py = points[3u * (size_t)p + 1u],
                  pz = points[3u * (size_t)p + 2u];
            float vb[6] = {0}, gp[3] = {0};
            uint32_t m0 = b->pt_off[p], m1 = b->pt_off[p + 1u];
            for (uint32_t m = m0; m < m1; m++) {
                uint32_t ci = b->obs_cam[m];
                const float *T = poses + (size_t)ci * 12u;
                float X = T[0]*px + T[1]*py + T[2]*pz + T[9];
                float Y = T[3]*px + T[4]*py + T[5]*pz + T[10];
                float Z = T[6]*px + T[7]*py + T[8]*pz + T[11];
                float iz = 1.0f / Z, x = X * iz, y = Y * iz;
                float x2 = x * x, y2 = y * y, xy = x * y, r2 = x2 + y2;
                float rad = 1.0f + r2 * (k1 + k2 * r2);
                float xd = x * rad + 2.0f * p1 * xy + p2 * (r2 + 2.0f * x2);
                float yd = y * rad + p1 * (r2 + 2.0f * y2) + 2.0f * p2 * xy;
                float eu = fx * xd + cx - b->obs_uv[2u * (size_t)m];
                float ev = fy * yd + cy - b->obs_uv[2u * (size_t)m + 1u];
                float rho, w;
                f_eval_loss(loss, hd, eu * eu + ev * ev, &rho, &w);
                lc += 0.5 * (double)rho;
                float dr = k1 + 2.0f * k2 * r2;
                float d00 = rad + 2.0f * x2 * dr + 2.0f * p1 * y + 6.0f * p2 * x;
                float d01 = 2.0f * xy * dr + 2.0f * p1 * x + 2.0f * p2 * y;
                float d11 = rad + 2.0f * y2 * dr + 6.0f * p1 * y + 2.0f * p2 * x;
                float j00 = w * fx * iz * d00, j01 = w * fx * iz * d01;
                float j02 = -(j00 * x + j01 * y);
                float j10 = w * fy * iz * d01, j11 = w * fy * iz * d11;
                float j12 = -(j10 * x + j11 * y);
                float ru = w * eu, rv = w * ev;
                float *oj = b->obs_jac + (size_t)m * 8u;
                oj[0]=j00; oj[1]=j01; oj[2]=j10; oj[3]=j11;
                oj[4]=X; oj[5]=Y; oj[6]=Z; oj[7]=iz;
                float b00 = j00*T[0] + j01*T[3] + j02*T[6];
                float b01 = j00*T[1] + j01*T[4] + j02*T[7];
                float b02 = j00*T[2] + j01*T[5] + j02*T[8];
                float b10 = j10*T[0] + j11*T[3] + j12*T[6];
                float b11 = j10*T[1] + j11*T[4] + j12*T[7];
                float b12 = j10*T[2] + j11*T[5] + j12*T[8];
                vb[0] += b00*b00 + b10*b10; vb[1] += b00*b01 + b10*b11; vb[2] += b00*b02 + b10*b12;
                vb[3] += b01*b01 + b11*b11; vb[4] += b01*b02 + b11*b12; vb[5] += b02*b02 + b12*b12;
                gp[0] -= b00*ru + b10*rv; gp[1] -= b01*ru + b11*rv; gp[2] -= b02*ru + b12*rv;
                if (ci >= nf) {
                    float a0[6] = {-j01*Z+j02*Y, j00*Z-j02*X, -j00*Y+j01*X, j00, j01, j02};
                    float a1[6] = {-j11*Z+j12*Y, j10*Z-j12*X, -j10*Y+j11*X, j10, j11, j12};
                    float *uc = ul + (size_t)ci * 21u;
                    float *gc = gl + (size_t)ci * 6u;
                    int idx = 0;
                    for (int r = 0; r < 6; r++) {
                        gc[r] -= a0[r]*ru + a1[r]*rv;
                        for (int c = r; c < 6; c++) uc[idx++] += a0[r]*a0[c] + a1[r]*a1[c];
                    }
                }
            }
            memcpy(b->v_blk + (size_t)p * 6u, vb, sizeof vb);
            memcpy(b->g_p + (size_t)p * 3u, gp, sizeof gp);
        }
        costs_p[tid] = lc;
    });
    memset(b->u_blk, 0, (size_t)nc * 21u * sizeof(float));
    memset(b->g_c, 0, (size_t)nc * 6u * sizeof(float));
    double tc = 0.0;
    for (uint32_t t = 0; t < SLAMVS_CPU_THREADS; t++) {
        tc += costs[t];
        const float *ul = b->u_tls + (size_t)t * nc * 21u;
        const float *gl = b->gc_tls + (size_t)t * nc * 6u;
        for (size_t i = 0; i < (size_t)nc * 21u; i++) b->u_blk[i] += ul[i];
        for (size_t i = 0; i < (size_t)nc * 6u; i++) b->g_c[i] += gl[i];
    }
    return tc;
}

static double ba_base_trial_cost(ba_base_ctx *b, const bm_slam_ba_desc *desc,
                                 const float *poses, const float *points)
{
    const uint32_t np = b->np;
    const float fx = desc->intr.fx, fy = desc->intr.fy;
    const float cx = desc->intr.cx, cy = desc->intr.cy;
    const float k1 = desc->intr.k1, k2 = desc->intr.k2;
    const float p1 = desc->intr.p1, p2 = desc->intr.p2;
    const float hd = desc->huber_delta;
    const bm_slam_loss loss = desc->loss;
    double costs[SLAMVS_CPU_THREADS] = {0};
    double *costs_p = costs;
    dispatch_queue_t dq =
        dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0);
    dispatch_apply(SLAMVS_CPU_THREADS, dq, ^(size_t tid) {
        uint32_t p0 = (uint32_t)(((uint64_t)np * tid) / SLAMVS_CPU_THREADS);
        uint32_t p1_i = (uint32_t)(((uint64_t)np * (tid + 1u)) / SLAMVS_CPU_THREADS);
        double lc = 0.0;
        for (uint32_t p = p0; p < p1_i; p++) {
            float px = points[3u * (size_t)p], py = points[3u * (size_t)p + 1u],
                  pz = points[3u * (size_t)p + 2u];
            uint32_t m0 = b->pt_off[p], m1 = b->pt_off[p + 1u];
            for (uint32_t m = m0; m < m1; m++) {
                const float *T = poses + (size_t)b->obs_cam[m] * 12u;
                float X = T[0]*px + T[1]*py + T[2]*pz + T[9];
                float Y = T[3]*px + T[4]*py + T[5]*pz + T[10];
                float Z = T[6]*px + T[7]*py + T[8]*pz + T[11];
                if (Z < desc->min_depth) { costs_p[tid] = INFINITY; return; }
                float iz = 1.0f / Z, x = X * iz, y = Y * iz;
                float x2 = x * x, y2 = y * y, xy = x * y, r2 = x2 + y2;
                float rad = 1.0f + r2 * (k1 + k2 * r2);
                float xd = x * rad + 2.0f * p1 * xy + p2 * (r2 + 2.0f * x2);
                float yd = y * rad + p1 * (r2 + 2.0f * y2) + 2.0f * p2 * xy;
                float eu = fx * xd + cx - b->obs_uv[2u * (size_t)m];
                float ev = fy * yd + cy - b->obs_uv[2u * (size_t)m + 1u];
                float rho, w;
                f_eval_loss(loss, hd, eu * eu + ev * ev, &rho, &w);
                lc += 0.5 * (double)rho;
            }
        }
        costs_p[tid] = lc;
    });
    double tc = 0.0;
    for (uint32_t t = 0; t < SLAMVS_CPU_THREADS; t++) tc += costs[t];
    return tc;
}

static void ba_base_pt_op(ba_base_ctx *b, uint32_t mode, float lambda,
                          const float *poses, const float *points,
                          const float *x_cam, float *q_acc, float *pts_tr,
                          double *pred_out)
{
    const uint32_t nc = b->nc, np = b->np, nf = b->nf;
    double preds[SLAMVS_CPU_THREADS] = {0};
    double *preds_p = preds;
    dispatch_queue_t dq =
        dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0);
    dispatch_apply(SLAMVS_CPU_THREADS, dq, ^(size_t tid) {
        float *ql = b->q_tls + tid * (size_t)nc * 6u;
        if (mode != 2u) memset(ql, 0, (size_t)nc * 6u * sizeof(float));
        uint32_t p0 = (uint32_t)(((uint64_t)np * tid) / SLAMVS_CPU_THREADS);
        uint32_t p1_i = (uint32_t)(((uint64_t)np * (tid + 1u)) / SLAMVS_CPU_THREADS);
        double lp = 0.0;
        for (uint32_t p = p0; p < p1_i; p++) {
            uint32_t m0 = b->pt_off[p], m1 = b->pt_off[p + 1u];
            float *vi = b->v_inv + (size_t)p * 6u;
            const float *gp = b->g_p + (size_t)p * 3u;
            float vp[3];
            if (mode == 0u) {
                const float *vb = b->v_blk + (size_t)p * 6u;
                float vd[6] = {vb[0], vb[1], vb[2], vb[3], vb[4], vb[5]};
                vd[0] += lambda * fmaxf(vb[0], SLAMVS_DAMP_FLOOR);
                vd[3] += lambda * fmaxf(vb[3], SLAMVS_DAMP_FLOOR);
                vd[5] += lambda * fmaxf(vb[5], SLAMVS_DAMP_FLOOR);
                f_chol3_inv(vd, vi);
                vp[0] = vi[0]*gp[0] + vi[1]*gp[1] + vi[2]*gp[2];
                vp[1] = vi[1]*gp[0] + vi[3]*gp[1] + vi[4]*gp[2];
                vp[2] = vi[2]*gp[0] + vi[4]*gp[1] + vi[5]*gp[2];
            } else {
                float tp[3] = {0, 0, 0};
                for (uint32_t m = m0; m < m1; m++) {
                    uint32_t ci = b->obs_cam[m];
                    if (ci < nf) continue;
                    const float *T = poses + (size_t)ci * 12u;
                    const float *xc = x_cam + (size_t)ci * 6u;
                    const float *oj = b->obs_jac + (size_t)m * 8u;
                    float j00=oj[0], j01=oj[1], j10=oj[2], j11=oj[3];
                    float X=oj[4], Y=oj[5], Z=oj[6], iz=oj[7];
                    float x=X*iz, y=Y*iz;
                    float j02 = -(j00*x + j01*y), j12 = -(j10*x + j11*y);
                    float dpx = xc[1]*Z - xc[2]*Y + xc[3];
                    float dpy = xc[2]*X - xc[0]*Z + xc[4];
                    float dpz = xc[0]*Y - xc[1]*X + xc[5];
                    float u0 = j00*dpx + j01*dpy + j02*dpz;
                    float u1 = j10*dpx + j11*dpy + j12*dpz;
                    float qcx = j00*u0 + j10*u1, qcy = j01*u0 + j11*u1, qcz = j02*u0 + j12*u1;
                    tp[0] += T[0]*qcx + T[3]*qcy + T[6]*qcz;
                    tp[1] += T[1]*qcx + T[4]*qcy + T[7]*qcz;
                    tp[2] += T[2]*qcx + T[5]*qcy + T[8]*qcz;
                }
                if (mode == 2u) {
                    float r0 = gp[0]-tp[0], r1 = gp[1]-tp[1], r2 = gp[2]-tp[2];
                    float dp0 = vi[0]*r0 + vi[1]*r1 + vi[2]*r2;
                    float dp1 = vi[1]*r0 + vi[3]*r1 + vi[4]*r2;
                    float dp2 = vi[2]*r0 + vi[4]*r1 + vi[5]*r2;
                    const float *vb = b->v_blk + (size_t)p * 6u;
                    float d0 = lambda * fmaxf(vb[0], SLAMVS_DAMP_FLOOR);
                    float d1 = lambda * fmaxf(vb[3], SLAMVS_DAMP_FLOOR);
                    float d2 = lambda * fmaxf(vb[5], SLAMVS_DAMP_FLOOR);
                    lp += 0.5 * ((double)dp0*(gp[0]+d0*dp0) + (double)dp1*(gp[1]+d1*dp1) +
                                 (double)dp2*(gp[2]+d2*dp2));
                    pts_tr[3u*(size_t)p+0u] = points[3u*(size_t)p+0u] + dp0;
                    pts_tr[3u*(size_t)p+1u] = points[3u*(size_t)p+1u] + dp1;
                    pts_tr[3u*(size_t)p+2u] = points[3u*(size_t)p+2u] + dp2;
                    continue;
                }
                vp[0] = vi[0]*tp[0] + vi[1]*tp[1] + vi[2]*tp[2];
                vp[1] = vi[1]*tp[0] + vi[3]*tp[1] + vi[4]*tp[2];
                vp[2] = vi[2]*tp[0] + vi[4]*tp[1] + vi[5]*tp[2];
            }
            for (uint32_t m = m0; m < m1; m++) {
                uint32_t ci = b->obs_cam[m];
                if (ci < nf) continue;
                const float *T = poses + (size_t)ci * 12u;
                const float *oj = b->obs_jac + (size_t)m * 8u;
                float qcx = T[0]*vp[0] + T[1]*vp[1] + T[2]*vp[2];
                float qcy = T[3]*vp[0] + T[4]*vp[1] + T[5]*vp[2];
                float qcz = T[6]*vp[0] + T[7]*vp[1] + T[8]*vp[2];
                float j00=oj[0], j01=oj[1], j10=oj[2], j11=oj[3];
                float X=oj[4], Y=oj[5], Z=oj[6], iz=oj[7];
                float x=X*iz, y=Y*iz;
                float j02 = -(j00*x + j01*y), j12 = -(j10*x + j11*y);
                float v0 = j00*qcx + j01*qcy + j02*qcz;
                float v1 = j10*qcx + j11*qcy + j12*qcz;
                float g0 = j00*v0 + j10*v1, g1 = j01*v0 + j11*v1, g2 = j02*v0 + j12*v1;
                float *qc = ql + (size_t)ci * 6u;
                qc[0] += Y*g2 - Z*g1; qc[1] += Z*g0 - X*g2; qc[2] += X*g1 - Y*g0;
                qc[3] += g0; qc[4] += g1; qc[5] += g2;
            }
        }
        preds_p[tid] = lp;
    });
    if (mode != 2u) {
        for (uint32_t t = 0; t < SLAMVS_CPU_THREADS; t++) {
            const float *ql = b->q_tls + (size_t)t * nc * 6u;
            for (size_t i = (size_t)nf * 6u; i < (size_t)nc * 6u; i++) q_acc[i] -= ql[i];
        }
    } else if (pred_out) {
        double tp = 0.0;
        for (uint32_t t = 0; t < SLAMVS_CPU_THREADS; t++) tp += preds[t];
        *pred_out = tp;
    }
}

// 10-Core Zero-Malloc GCD Baseline 3A: Matrix-Free Schur-Complement BA (PCG)
// AND Baseline 3B: Accelerate $NEWLAPACK Dense Schur BA (sposv_ when use_dense=1)
static bm_status ba_base_run(ba_base_ctx *b, const bm_slam_ba_desc *desc,
                             const float *poses_in, const float *pts_in,
                             float *poses_out, float *pts_out, int use_dense)
{
    const uint32_t nc = b->nc, np = b->np, nf = b->nf, n_free = b->n_free;
    const size_t n6 = (size_t)nc * 6u;
    memcpy(poses_out, poses_in, (size_t)nc * 12u * sizeof(float));
    memcpy(pts_out, pts_in, (size_t)np * 3u * sizeof(float));
    static const int d6[6] = {0, 6, 11, 15, 18, 20};
    float lambda = desc->lambda_init > 0.0f ? desc->lambda_init : 1e-3f;
    float nu = 2.0f;
    double cost_cur = 0.0;
    int need_lin = 1;
    const uint32_t max_lm = desc->max_lm_iters;
    const uint32_t max_pcg = desc->max_pcg_iters;
    const double pcg_rtol = (double)desc->pcg_rtol;

    for (uint32_t it = 0; it < max_lm; it++) {
        if (need_lin) {
            cost_cur = ba_base_linearize(b, desc, poses_out, pts_out);
            need_lin = 0;
        }
        // Damping & RHS
        for (uint32_t c = 0; c < nc; c++) {
            float *ud = b->ud_blk + (size_t)c * 21u;
            float *mi = b->m_inv + (size_t)c * 21u;
            if (c < nf) {
                memset(ud, 0, 21u * sizeof(float));
                memset(mi, 0, 21u * sizeof(float));
                memset(b->b_s + (size_t)c * 6u, 0, 6u * sizeof(float));
            } else {
                const float *ub = b->u_blk + (size_t)c * 21u;
                memcpy(ud, ub, 21u * sizeof(float));
                for (int d = 0; d < 6; d++) ud[d6[d]] += lambda * fmaxf(ub[d6[d]], SLAMVS_DAMP_FLOOR);
                f_chol6_inv(ud, mi);
                memcpy(b->b_s + (size_t)c * 6u, b->g_c + (size_t)c * 6u, 6u * sizeof(float));
            }
        }
        ba_base_pt_op(b, 0u, lambda, poses_out, pts_out, NULL, b->b_s, NULL, NULL);
        memset(b->dc, 0, n6 * sizeof(float));
        memset(b->r_v, 0, n6 * sizeof(float));

        if (use_dense && b->has_dense) {
            // Assemble exact dense Schur complement S = U_d - W V_d^{-1} W^T
            // in column-major lower-triangle layout, then solve via Accelerate sposv_!
            const size_t N = (size_t)n_free * 6u;
            memset(b->s_dense, 0, N * N * sizeof(float));
            for (uint32_t c = nf; c < nc; c++) {
                const float *ud = b->ud_blk + (size_t)c * 21u;
                size_t cb = (size_t)(c - nf) * 6u;
                int idx = 0;
                for (int r = 0; r < 6; r++)
                    for (int k = r; k < 6; k++) {
                        float val = ud[idx++];
                        b->s_dense[(cb + (size_t)r) * N + (cb + (size_t)k)] = val;
                        b->s_dense[(cb + (size_t)k) * N + (cb + (size_t)r)] = val;
                    }
            }
            // Accumulate -W_p V_p^{-1} W_p^T across landmarks on 10 cores (row-block partitioned by camera!)
            // Partition free cameras [0, n_free) across 10 threads so writes to columns of S are 100% disjoint!
            dispatch_queue_t dq =
                dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0);
            dispatch_apply(SLAMVS_CPU_THREADS, dq, ^(size_t tid) {
                uint32_t c0 = (uint32_t)(((uint64_t)n_free * tid) / SLAMVS_CPU_THREADS);
                uint32_t c1 = (uint32_t)(((uint64_t)n_free * (tid + 1u)) / SLAMVS_CPU_THREADS);
                if (c0 >= c1) return;
                for (uint32_t p = 0; p < np; p++) {
                    uint32_t m0 = b->pt_off[p], m1 = b->pt_off[p + 1u];
                    int has_mine = 0;
                    for (uint32_t m = m0; m < m1; m++) {
                        uint32_t ci = b->obs_cam[m];
                        if (ci >= nf && (ci - nf) >= c0 && (ci - nf) < c1) { has_mine = 1; break; }
                    }
                    if (!has_mine) continue;
                    const float *vi = b->v_inv + (size_t)p * 6u;
                    // Build W_k (6x3) for each observation m of point p
                    for (uint32_t ma = m0; ma < m1; ma++) {
                        uint32_t ca = b->obs_cam[ma];
                        if (ca < nf || (ca - nf) < c0 || (ca - nf) >= c1) continue;
                        const float *Ta = poses_out + (size_t)ca * 12u;
                        const float *oja = b->obs_jac + (size_t)ma * 8u;
                        float j00=oja[0], j01=oja[1], j10=oja[2], j11=oja[3];
                        float X=oja[4], Y=oja[5], Z=oja[6], iz=oja[7];
                        float x=X*iz, y=Y*iz, j02=-(j00*x+j01*y), j12=-(j10*x+j11*y);
                        float a0[6]={-j01*Z+j02*Y, j00*Z-j02*X, -j00*Y+j01*X, j00, j01, j02};
                        float a1[6]={-j11*Z+j12*Y, j10*Z-j12*X, -j10*Y+j11*X, j10, j11, j12};
                        float b0[3]={j00*Ta[0]+j01*Ta[3]+j02*Ta[6], j00*Ta[1]+j01*Ta[4]+j02*Ta[7], j00*Ta[2]+j01*Ta[5]+j02*Ta[8]};
                        float b1[3]={j10*Ta[0]+j11*Ta[3]+j12*Ta[6], j10*Ta[1]+j11*Ta[4]+j12*Ta[7], j10*Ta[2]+j11*Ta[5]+j12*Ta[8]};
                        float wa_vi[6][3];
                        for (int r = 0; r < 6; r++) {
                            float w0 = a0[r]*b0[0] + a1[r]*b1[0];
                            float w1 = a0[r]*b0[1] + a1[r]*b1[1];
                            float w2 = a0[r]*b0[2] + a1[r]*b1[2];
                            wa_vi[r][0] = vi[0]*w0 + vi[1]*w1 + vi[2]*w2;
                            wa_vi[r][1] = vi[1]*w0 + vi[3]*w1 + vi[4]*w2;
                            wa_vi[r][2] = vi[2]*w0 + vi[4]*w1 + vi[5]*w2;
                        }
                        size_t col_base = (size_t)(ca - nf) * 6u;
                        for (uint32_t mb = m0; mb < m1; mb++) {
                            uint32_t cb = b->obs_cam[mb];
                            if (cb < nf || cb < ca) continue; // lower triangle (row >= col)
                            const float *Tb = poses_out + (size_t)cb * 12u;
                            const float *ojb = b->obs_jac + (size_t)mb * 8u;
                            float k00=ojb[0], k01=ojb[1], k10=ojb[2], k11=ojb[3];
                            float Xb=ojb[4], Yb=ojb[5], Zb=ojb[6], izb=ojb[7];
                            float xb=Xb*izb, yb=Yb*izb, k02=-(k00*xb+k01*yb), k12=-(k10*xb+k11*yb);
                            float c0v[6]={-k01*Zb+k02*Yb, k00*Zb-k02*Xb, -k00*Yb+k01*Xb, k00, k01, k02};
                            float c1v[6]={-k11*Zb+k12*Yb, k10*Zb-k12*Xb, -k10*Yb+k11*Xb, k10, k11, k12};
                            float d0v[3]={k00*Tb[0]+k01*Tb[3]+k02*Tb[6], k00*Tb[1]+k01*Tb[4]+k02*Tb[7], k00*Tb[2]+k01*Tb[5]+k02*Tb[8]};
                            float d1v[3]={k10*Tb[0]+k11*Tb[3]+k12*Tb[6], k10*Tb[1]+k11*Tb[4]+k12*Tb[7], k10*Tb[2]+k11*Tb[5]+k12*Tb[8]};
                            size_t row_base = (size_t)(cb - nf) * 6u;
                            for (int rr = 0; rr < 6; rr++) {
                                float wb0 = c0v[rr]*d0v[0] + c1v[rr]*d1v[0];
                                float wb1 = c0v[rr]*d0v[1] + c1v[rr]*d1v[1];
                                float wb2 = c0v[rr]*d0v[2] + c1v[rr]*d1v[2];
                                for (int cc = 0; cc < 6; cc++) {
                                    b->s_dense[(col_base + (size_t)cc) * N + (row_base + (size_t)rr)] -=
                                        wa_vi[cc][0]*wb0 + wa_vi[cc][1]*wb1 + wa_vi[cc][2]*wb2;
                                }
                            }
                        }
                    }
                }
            });
            memcpy(b->b_dense, b->b_s + (size_t)nf * 6u, N * sizeof(float));
            char uplo = 'L';
            __LAPACK_int n_lap = (__LAPACK_int)N, nrhs = 1, info_lap = 0;
            sposv_(&uplo, &n_lap, &nrhs, b->s_dense, &n_lap, b->b_dense, &n_lap, &info_lap);
            if (info_lap == 0) {
                memcpy(b->dc + (size_t)nf * 6u, b->b_dense, N * sizeof(float));
            }
        } else {
            // 10-Core Zero-Malloc Matrix-Free Block-Jacobi PCG
            memcpy(b->r_v, b->b_s, n6 * sizeof(float));
            double b2 = 0.0, rz = 0.0;
            for (uint32_t c = nf; c < nc; c++) {
                const float *rc = b->r_v + (size_t)c * 6u;
                float *zc = b->z_v + (size_t)c * 6u;
                f_s6_mv(b->m_inv + (size_t)c * 21u, rc, zc);
                memcpy(b->p_v + (size_t)c * 6u, zc, 6u * sizeof(float));
                for (int d = 0; d < 6; d++) {
                    b2 += (double)rc[d] * rc[d];
                    rz += (double)rc[d] * zc[d];
                }
            }
            const double tol2 = pcg_rtol * pcg_rtol * b2;
            if (b2 > 0.0 && isfinite(rz) && rz > 0.0) {
                for (uint32_t pit = 0; pit < max_pcg; pit++) {
                    for (uint32_t c = 0; c < nc; c++) {
                        float *qc = b->q_v + (size_t)c * 6u;
                        if (c < nf) memset(qc, 0, 6u * sizeof(float));
                        else f_s6_mv(b->ud_blk + (size_t)c * 21u, b->p_v + (size_t)c * 6u, qc);
                    }
                    ba_base_pt_op(b, 1u, lambda, poses_out, pts_out, b->p_v, b->q_v, NULL, NULL);
                    double pq = 0.0;
                    for (size_t i = (size_t)nf * 6u; i < n6; i++)
                        pq += (double)b->p_v[i] * b->q_v[i];
                    if (!isfinite(pq) || pq <= 0.0) break;
                    float alpha = (float)(rz / pq);
                    if (!isfinite(alpha)) break;
                    double r2 = 0.0, rz_n = 0.0;
                    for (uint32_t c = nf; c < nc; c++) {
                        float *dcc = b->dc + (size_t)c * 6u;
                        float *rc = b->r_v + (size_t)c * 6u;
                        const float *pc = b->p_v + (size_t)c * 6u;
                        const float *qc = b->q_v + (size_t)c * 6u;
                        for (int d = 0; d < 6; d++) {
                            dcc[d] += alpha * pc[d];
                            rc[d] -= alpha * qc[d];
                            r2 += (double)rc[d] * rc[d];
                        }
                        float *zc = b->z_v + (size_t)c * 6u;
                        f_s6_mv(b->m_inv + (size_t)c * 21u, rc, zc);
                        for (int d = 0; d < 6; d++) rz_n += (double)rc[d] * zc[d];
                    }
                    if (!isfinite(r2) || r2 <= tol2 || !isfinite(rz_n) || rz_n <= 0.0) break;
                    float beta = (float)(rz_n / rz);
                    for (size_t i = (size_t)nf * 6u; i < n6; i++)
                        b->p_v[i] = b->z_v[i] + beta * b->p_v[i];
                    rz = rz_n;
                }
            }
        }

        // Retract cameras & back-substitute landmarks
        double pred_c = 0.0, pred_p = 0.0;
        for (uint32_t c = 0; c < nc; c++) {
            float *pt = b->poses_tr + (size_t)c * 12u;
            const float *po = poses_out + (size_t)c * 12u;
            if (c < nf) { memcpy(pt, po, 12u * sizeof(float)); continue; }
            const float *dcc = b->dc + (size_t)c * 6u;
            const float *gc = b->g_c + (size_t)c * 6u;
            const float *rc = b->r_v + (size_t)c * 6u;
            const float *ub = b->u_blk + (size_t)c * 21u;
            for (int d = 0; d < 6; d++) {
                float da = lambda * fmaxf(ub[d6[d]], SLAMVS_DAMP_FLOOR);
                pred_c += 0.5 * (double)dcc[d] * (double)(gc[d] + da * dcc[d] + rc[d]);
            }
            float dT[12];
            bm_slam_se3_exp_f32(dcc, dT);
            bm_slam_se3_compose_f32(dT, po, pt);
        }
        ba_base_pt_op(b, 2u, lambda, poses_out, pts_out, b->dc, NULL, b->pts_tr, &pred_p);
        double cost_tr = ba_base_trial_cost(b, desc, b->poses_tr, b->pts_tr);
        double pred = pred_c + pred_p;
        if (isfinite(cost_tr) && pred > 0.0 && cost_tr <= cost_cur) {
            double rho = (cost_cur - cost_tr) / pred;
            memcpy(poses_out, b->poses_tr, (size_t)nc * 12u * sizeof(float));
            memcpy(pts_out, b->pts_tr, (size_t)np * 3u * sizeof(float));
            cost_cur = cost_tr;
            need_lin = 1;
            double t = 2.0 * fmin(rho, 1.0) - 1.0;
            lambda = fmaxf(1e-7f, (float)((double)lambda * fmax(1.0 / 3.0, 1.0 - t * t * t)));
            nu = 2.0f;
        } else {
            lambda = fminf(1e7f, lambda * nu);
            nu = fminf(nu * 2.0f, 1e6f);
        }
    }
    return BM_OK;
}

// Pre-Allocated Zero-Malloc PGO Baselines (GCD 10-Core + Accelerate SparseSolve)
typedef struct pgo_base_ctx {
    uint32_t np, ne, nf, n_free;
    // Node-CSR for zero-atomic matrix-free GCD PGO
    uint32_t *node_off; // [np + 1]
    uint32_t *adj_e;    // [2 * ne]
    uint32_t *adj_n;    // [2 * ne]
    float *h_ii;        // [ne * 21]
    float *h_jj;        // [ne * 21]
    float *h_ij;        // [ne * 36]
    float *g_i;         // [ne * 6]
    float *g_j;         // [ne * 6]
    float *h_diag;      // [np * 21]
    float *h_damp;      // [np * 21]
    float *m_inv;       // [np * 21]
    float *grad;        // [np * 6]
    float *dx;          // [np * 6]
    float *r_v;         // [np * 6]
    float *z_v;         // [np * 6]
    float *p_v;         // [np * 6]
    float *q_v;         // [np * 6]
    float *poses_tr;    // [np * 12]
    // Accelerate SparseSolve pre-built CSC sparsity structure (6*n_free symmetric lower!)
    int has_sparse;
    long *csc_starts;     // [6*n_free + 1]
    int *csc_rows;        // [nnz]
    float *csc_vals;      // [nnz]
    // Block-level CSC map for zero-search O(1) scatter per node/edge!
    uint32_t *blk_off;    // [n_free + 1] unique lower neighbors (c_blk <= r_blk, including diag)
    uint32_t *blk_row;    // [n_blk_entries]
    uint32_t *edge_bidx;  // [ne] block index for off-diagonal edge (u, v) or UINT32_MAX if anchored/self
    float *sp_rhs;        // [6*n_free]
    float *sp_sol;        // [6*n_free]
} pgo_base_ctx;

static void pgo_base_free(pgo_base_ctx *p)
{
    free(p->node_off); free(p->adj_e); free(p->adj_n);
    free(p->h_ii); free(p->h_jj); free(p->h_ij); free(p->g_i); free(p->g_j);
    free(p->h_diag); free(p->h_damp); free(p->m_inv); free(p->grad);
    free(p->dx); free(p->r_v); free(p->z_v); free(p->p_v); free(p->q_v);
    free(p->poses_tr);
    free(p->csc_starts); free(p->csc_rows); free(p->csc_vals);
    free(p->blk_off); free(p->blk_row); free(p->edge_bidx);
    free(p->sp_rhs); free(p->sp_sol);
    memset(p, 0, sizeof *p);
}

static int cmp_u32(const void *a, const void *b)
{
    uint32_t x = *(const uint32_t *)a, y = *(const uint32_t *)b;
    return (x > y) - (x < y);
}

static int pgo_base_init(pgo_base_ctx *p, const bm_slam_pgo_desc *desc,
                         const uint32_t *ei, const uint32_t *ej)
{
    memset(p, 0, sizeof *p);
    p->np = desc->n_poses; p->ne = desc->n_edges;
    p->nf = desc->n_fixed_poses; p->n_free = p->np - p->nf;
    const size_t np = p->np, ne = p->ne;
    p->node_off = (uint32_t *)calloc(np + 1u, sizeof(uint32_t));
    uint32_t *cur = (uint32_t *)malloc(np * sizeof(uint32_t));
    p->adj_e = (uint32_t *)malloc(2u * ne * sizeof(uint32_t));
    p->adj_n = (uint32_t *)malloc(2u * ne * sizeof(uint32_t));
    p->h_ii = (float *)malloc(ne * 21u * sizeof(float));
    p->h_jj = (float *)malloc(ne * 21u * sizeof(float));
    p->h_ij = (float *)malloc(ne * 36u * sizeof(float));
    p->g_i = (float *)malloc(ne * 6u * sizeof(float));
    p->g_j = (float *)malloc(ne * 6u * sizeof(float));
    p->h_diag = (float *)malloc(np * 21u * sizeof(float));
    p->h_damp = (float *)malloc(np * 21u * sizeof(float));
    p->m_inv = (float *)malloc(np * 21u * sizeof(float));
    p->grad = (float *)malloc(np * 6u * sizeof(float));
    p->dx = (float *)malloc(np * 6u * sizeof(float));
    p->r_v = (float *)malloc(np * 6u * sizeof(float));
    p->z_v = (float *)malloc(np * 6u * sizeof(float));
    p->p_v = (float *)malloc(np * 6u * sizeof(float));
    p->q_v = (float *)malloc(np * 6u * sizeof(float));
    p->poses_tr = (float *)malloc(np * 12u * sizeof(float));
    if (!p->node_off || !cur || !p->adj_e || !p->adj_n || !p->h_ii || !p->h_jj ||
        !p->h_ij || !p->g_i || !p->g_j || !p->h_diag || !p->h_damp || !p->m_inv ||
        !p->grad || !p->dx || !p->r_v || !p->z_v || !p->p_v || !p->q_v || !p->poses_tr) {
        free(cur);
        pgo_base_free(p);
        return 0;
    }
    for (size_t e = 0; e < ne; e++) {
        p->node_off[ei[e] + 1u]++;
        p->node_off[ej[e] + 1u]++;
    }
    for (size_t i = 0; i < np; i++) {
        p->node_off[i + 1u] += p->node_off[i];
        cur[i] = p->node_off[i];
    }
    for (size_t e = 0; e < ne; e++) {
        uint32_t u = ei[e], v = ej[e];
        uint32_t pu = cur[u]++; p->adj_e[pu] = ((uint32_t)e << 1u) | 0u; p->adj_n[pu] = v;
        uint32_t pv = cur[v]++; p->adj_e[pv] = ((uint32_t)e << 1u) | 1u; p->adj_n[pv] = u;
    }
    free(cur);

    // Build symmetric lower-triangle CSC sparsity pattern for Accelerate SparseSolve!
    const uint32_t nf = p->nf, n_free = p->n_free;
    p->blk_off = (uint32_t *)calloc((size_t)n_free + 1u, sizeof(uint32_t));
    // Upper bound on lower block entries: n_free (diagonals) + ne (off-diags)
    uint32_t *tmp_rows = (uint32_t *)malloc(((size_t)n_free + ne) * sizeof(uint32_t));
    p->edge_bidx = (uint32_t *)malloc(ne * sizeof(uint32_t));
    p->sp_rhs = (float *)malloc((size_t)n_free * 6u * sizeof(float));
    p->sp_sol = (float *)malloc((size_t)n_free * 6u * sizeof(float));
    if (p->blk_off && tmp_rows && p->edge_bidx && p->sp_rhs && p->sp_sol) {
        size_t total_b = 0;
        for (uint32_t c = 0; c < n_free; c++) {
            p->blk_off[c] = (uint32_t)total_b;
            uint32_t u = c + nf;
            uint32_t m0 = p->node_off[u], m1 = p->node_off[u + 1u];
            tmp_rows[total_b++] = c; // diagonal block
            size_t start = total_b;
            for (uint32_t m = m0; m < m1; m++) {
                uint32_t v = p->adj_n[m];
                if (v > u) tmp_rows[total_b++] = v - nf;
            }
            if (total_b > start) {
                qsort(tmp_rows + start, total_b - start, sizeof(uint32_t), cmp_u32);
                // Deduplicate parallel edges
                size_t w = start;
                for (size_t k = start; k < total_b; k++) {
                    if (k == start || tmp_rows[k] != tmp_rows[w - 1u]) tmp_rows[w++] = tmp_rows[k];
                }
                total_b = w;
            }
        }
        p->blk_off[n_free] = (uint32_t)total_b;
        p->blk_row = (uint32_t *)malloc(total_b * sizeof(uint32_t));
        if (p->blk_row) {
            memcpy(p->blk_row, tmp_rows, total_b * sizeof(uint32_t));
            // Map each edge (u, v) to its lower block index
            for (size_t e = 0; e < ne; e++) {
                uint32_t u = ei[e], v = ej[e];
                if (u < nf || v < nf || u == v) { p->edge_bidx[e] = UINT32_MAX; continue; }
                uint32_t c = (u < v ? u : v) - nf;
                uint32_t r = (u < v ? v : u) - nf;
                uint32_t b0 = p->blk_off[c], b1 = p->blk_off[c + 1u];
                uint32_t found = UINT32_MAX;
                for (uint32_t bi = b0 + 1u; bi < b1; bi++) {
                    if (p->blk_row[bi] == r) { found = bi; break; }
                }
                p->edge_bidx[e] = found;
            }
            // Build scalar CSC starts & rows for 6*n_free columns
            const size_t N6 = (size_t)n_free * 6u;
            p->csc_starts = (long *)malloc((N6 + 1u) * sizeof(long));
            long nnz = 0;
            for (uint32_t c = 0; c < n_free; c++) {
                uint32_t n_off = (p->blk_off[c + 1u] - p->blk_off[c]) - 1u;
                for (int d = 0; d < 6; d++) {
                    p->csc_starts[(size_t)c * 6u + (size_t)d] = nnz;
                    nnz += (long)(6 - d) + (long)n_off * 6l;
                }
            }
            p->csc_starts[N6] = nnz;
            p->csc_rows = (int *)malloc((size_t)nnz * sizeof(int));
            p->csc_vals = (float *)malloc((size_t)nnz * sizeof(float));
            if (p->csc_rows && p->csc_vals) {
                for (uint32_t c = 0; c < n_free; c++) {
                    uint32_t b0 = p->blk_off[c], b1 = p->blk_off[c + 1u];
                    for (int d = 0; d < 6; d++) {
                        long pos = p->csc_starts[(size_t)c * 6u + (size_t)d];
                        for (int r = d; r < 6; r++) p->csc_rows[pos++] = (int)(c * 6u + (uint32_t)r);
                        for (uint32_t bi = b0 + 1u; bi < b1; bi++) {
                            uint32_t rb = p->blk_row[bi];
                            for (int r = 0; r < 6; r++) p->csc_rows[pos++] = (int)(rb * 6u + (uint32_t)r);
                        }
                    }
                }
                p->has_sparse = 1;
            }
        }
    }
    free(tmp_rows);
    return 1;
}

static inline void f_se3_adj(const float t[12], float ad[36])
{
    float tx[9] = {0, -t[11], t[10], t[11], 0, -t[9], -t[10], t[9], 0};
    float txr[9];
    f_m3_mul(tx, t, txr);
    memset(ad, 0, 36 * sizeof(float));
    for (int r = 0; r < 3; r++)
        for (int c = 0; c < 3; c++) {
            ad[r * 6 + c] = t[r * 3 + c];
            ad[(r + 3) * 6 + c] = txr[r * 3 + c];
            ad[(r + 3) * 6 + (c + 3)] = t[r * 3 + c];
        }
}

static inline void f_m6_mul(const float a[36], const float b[36], float o[36])
{
    for (int r = 0; r < 6; r++)
        for (int c = 0; c < 6; c++) {
            float s = 0.0f;
            for (int k = 0; k < 6; k++) s += a[r * 6 + k] * b[k * 6 + c];
            o[r * 6 + c] = s;
        }
}

static inline void f_m6_at_b(const float a[36], const float b[36], float o[36])
{
    for (int r = 0; r < 6; r++)
        for (int c = 0; c < 6; c++) {
            float s = 0.0f;
            for (int k = 0; k < 6; k++) s += a[k * 6 + r] * b[k * 6 + c];
            o[r * 6 + c] = s;
        }
}

static double pgo_base_linearize(pgo_base_ctx *p, const bm_slam_pgo_desc *desc,
                                 const float *poses, const uint32_t *ei,
                                 const uint32_t *ej, const float *emeas,
                                 const float *einfo)
{
    const uint32_t ne = p->ne, np = p->np, nf = p->nf;
    const bm_slam_loss loss = desc->loss;
    const float hd = desc->huber_delta;
    double costs[SLAMVS_CPU_THREADS] = {0};
    double *costs_p = costs;
    dispatch_queue_t dq =
        dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0);
    dispatch_apply(SLAMVS_CPU_THREADS, dq, ^(size_t tid) {
        uint32_t e0 = (uint32_t)(((uint64_t)ne * tid) / SLAMVS_CPU_THREADS);
        uint32_t e1 = (uint32_t)(((uint64_t)ne * (tid + 1u)) / SLAMVS_CPU_THREADS);
        double lc = 0.0;
        for (uint32_t e = e0; e < e1; e++) {
            uint32_t u = ei[e], v = ej[e];
            const float *tu = poses + (size_t)u * 12u;
            const float *tv = poses + (size_t)v * 12u;
            const float *zm = emeas + (size_t)e * 12u;
            float tui[12], trel[12], zmi[12], et[12], ev[6];
            bm_slam_se3_inverse_f32(tu, tui); bm_slam_se3_compose_f32(tui, tv, trel);
            bm_slam_se3_inverse_f32(zm, zmi); bm_slam_se3_compose_f32(zmi, trel, et);
            bm_slam_se3_log_f32(et, ev);
            float om[36], ome[6];
            if (einfo) {
                const float *pk = einfo + (size_t)e * 21u;
                int idx = 0;
                for (int r = 0; r < 6; r++)
                    for (int c = r; c < 6; c++) om[r * 6 + c] = om[c * 6 + r] = pk[idx++];
            } else {
                memset(om, 0, sizeof om);
                for (int i = 0; i < 6; i++) om[i * 6 + i] = 1.0f;
            }
            float s = 0.0f;
            for (int r = 0; r < 6; r++) {
                float sum = 0.0f;
                for (int c = 0; c < 6; c++) sum += om[r * 6 + c] * ev[c];
                ome[r] = sum; s += ev[r] * sum;
            }
            float rho, w;
            f_eval_loss(loss, hd, fmaxf(s, 0.0f), &rho, &w);
            lc += 0.5 * (double)rho;
            float w2 = w * w;
            for (int k = 0; k < 36; k++) om[k] *= w2;
            for (int d = 0; d < 6; d++) ome[d] *= w2;
            float jj[36], tji[12], adj[36], ji[36];
            bm_slam_se3_jr_inv_f32(ev, jj);
            bm_slam_se3_inverse_f32(trel, tji);
            f_se3_adj(tji, adj);
            f_m6_mul(jj, adj, ji);
            for (int k = 0; k < 36; k++) ji[k] = -ji[k];
            float om_ji[36], om_jj[36], hii[36], hjj[36], hij[36];
            f_m6_mul(om, ji, om_ji); f_m6_mul(om, jj, om_jj);
            f_m6_at_b(ji, om_ji, hii); f_m6_at_b(jj, om_jj, hjj); f_m6_at_b(ji, om_jj, hij);
            int idx = 0;
            for (int r = 0; r < 6; r++)
                for (int c = r; c < 6; c++) {
                    p->h_ii[(size_t)e * 21u + idx] = 0.5f * (hii[r * 6 + c] + hii[c * 6 + r]);
                    p->h_jj[(size_t)e * 21u + idx] = 0.5f * (hjj[r * 6 + c] + hjj[c * 6 + r]);
                    idx++;
                }
            memcpy(p->h_ij + (size_t)e * 36u, hij, 36 * sizeof(float));
            for (int r = 0; r < 6; r++) {
                float si = 0.0f, sj = 0.0f;
                for (int k = 0; k < 6; k++) { si += ji[k * 6 + r] * ome[k]; sj += jj[k * 6 + r] * ome[k]; }
                p->g_i[(size_t)e * 6u + r] = -si;
                p->g_j[(size_t)e * 6u + r] = -sj;
            }
        }
        costs_p[tid] = lc;
    });
    dispatch_apply(SLAMVS_CPU_THREADS, dq, ^(size_t tid) {
        uint32_t u0 = (uint32_t)(((uint64_t)np * tid) / SLAMVS_CPU_THREADS);
        uint32_t u1 = (uint32_t)(((uint64_t)np * (tid + 1u)) / SLAMVS_CPU_THREADS);
        for (uint32_t u = u0; u < u1; u++) {
            float *hd_u = p->h_diag + (size_t)u * 21u;
            float *gu = p->grad + (size_t)u * 6u;
            memset(hd_u, 0, 21u * sizeof(float));
            memset(gu, 0, 6u * sizeof(float));
            if (u < nf) continue;
            uint32_t m0 = p->node_off[u], m1 = p->node_off[u + 1u];
            for (uint32_t m = m0; m < m1; m++) {
                uint32_t enc = p->adj_e[m], e = enc >> 1u, side = enc & 1u;
                const float *hb = side == 0u ? (p->h_ii + (size_t)e * 21u) : (p->h_jj + (size_t)e * 21u);
                const float *gb = side == 0u ? (p->g_i + (size_t)e * 6u) : (p->g_j + (size_t)e * 6u);
                for (int k = 0; k < 21; k++) hd_u[k] += hb[k];
                for (int k = 0; k < 6; k++) gu[k] += gb[k];
            }
        }
    });
    double tc = 0.0;
    for (uint32_t t = 0; t < SLAMVS_CPU_THREADS; t++) tc += costs[t];
    return tc;
}

static double pgo_base_trial_cost(pgo_base_ctx *p, const bm_slam_pgo_desc *desc,
                                  const float *poses, const uint32_t *ei,
                                  const uint32_t *ej, const float *emeas,
                                  const float *einfo)
{
    const uint32_t ne = p->ne;
    const bm_slam_loss loss = desc->loss;
    const float hd = desc->huber_delta;
    double costs[SLAMVS_CPU_THREADS] = {0};
    double *costs_p = costs;
    dispatch_queue_t dq =
        dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0);
    dispatch_apply(SLAMVS_CPU_THREADS, dq, ^(size_t tid) {
        uint32_t e0 = (uint32_t)(((uint64_t)ne * tid) / SLAMVS_CPU_THREADS);
        uint32_t e1 = (uint32_t)(((uint64_t)ne * (tid + 1u)) / SLAMVS_CPU_THREADS);
        double lc = 0.0;
        for (uint32_t e = e0; e < e1; e++) {
            float tui[12], trel[12], zmi[12], et[12], ev[6];
            bm_slam_se3_inverse_f32(poses + (size_t)ei[e] * 12u, tui);
            bm_slam_se3_compose_f32(tui, poses + (size_t)ej[e] * 12u, trel);
            bm_slam_se3_inverse_f32(emeas + (size_t)e * 12u, zmi);
            bm_slam_se3_compose_f32(zmi, trel, et);
            bm_slam_se3_log_f32(et, ev);
            float s = 0.0f;
            if (einfo) {
                const float *pk = einfo + (size_t)e * 21u;
                float om[36]; int idx = 0;
                for (int r = 0; r < 6; r++)
                    for (int c = r; c < 6; c++) om[r * 6 + c] = om[c * 6 + r] = pk[idx++];
                for (int r = 0; r < 6; r++) {
                    float sum = 0.0f;
                    for (int c = 0; c < 6; c++) sum += om[r * 6 + c] * ev[c];
                    s += ev[r] * sum;
                }
            } else {
                for (int d = 0; d < 6; d++) s += ev[d] * ev[d];
            }
            float rho, w;
            f_eval_loss(loss, hd, fmaxf(s, 0.0f), &rho, &w);
            lc += 0.5 * (double)rho;
        }
        costs_p[tid] = lc;
    });
    double tc = 0.0;
    for (uint32_t t = 0; t < SLAMVS_CPU_THREADS; t++) tc += costs[t];
    return tc;
}

static bm_status pgo_base_run(pgo_base_ctx *p, const bm_slam_pgo_desc *desc,
                              const float *poses_in, const uint32_t *ei,
                              const uint32_t *ej, const float *emeas,
                              const float *einfo, float *poses_out,
                              int use_sparse)
{
    const uint32_t np = p->np, nf = p->nf, n_free = p->n_free;
    const size_t n6 = (size_t)np * 6u;
    memcpy(poses_out, poses_in, (size_t)np * 12u * sizeof(float));
    static const int d6[6] = {0, 6, 11, 15, 18, 20};
    float lambda = desc->lambda_init > 0.0f ? desc->lambda_init : 1e-3f;
    float nu = 2.0f;
    double cost_cur = 0.0;
    int need_lin = 1;
    const uint32_t max_lm = desc->max_lm_iters;
    const uint32_t max_pcg = desc->max_pcg_iters;
    const double pcg_rtol = (double)desc->pcg_rtol;
    dispatch_queue_t dq =
        dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0);

    for (uint32_t it = 0; it < max_lm; it++) {
        if (need_lin) {
            cost_cur = pgo_base_linearize(p, desc, poses_out, ei, ej, emeas, einfo);
            need_lin = 0;
        }
        dispatch_apply(SLAMVS_CPU_THREADS, dq, ^(size_t tid) {
            uint32_t u0 = (uint32_t)(((uint64_t)np * tid) / SLAMVS_CPU_THREADS);
            uint32_t u1 = (uint32_t)(((uint64_t)np * (tid + 1u)) / SLAMVS_CPU_THREADS);
            for (uint32_t u = u0; u < u1; u++) {
                float *hd = p->h_damp + (size_t)u * 21u;
                float *mi = p->m_inv + (size_t)u * 21u;
                if (u < nf) { memset(hd, 0, 21u * sizeof(float)); memset(mi, 0, 21u * sizeof(float)); }
                else {
                    const float *hb = p->h_diag + (size_t)u * 21u;
                    memcpy(hd, hb, 21u * sizeof(float));
                    for (int d = 0; d < 6; d++) hd[d6[d]] += lambda * fmaxf(hb[d6[d]], SLAMVS_DAMP_FLOOR);
                    f_chol6_inv(hd, mi);
                }
            }
        });
        memset(p->dx, 0, n6 * sizeof(float));
        memset(p->r_v, 0, n6 * sizeof(float));

        if (use_sparse && p->has_sparse) {
            const size_t N6 = (size_t)n_free * 6u;
            // Fill symmetric lower-triangle CSC values in parallel by column block (zero atomics!)
            dispatch_apply(SLAMVS_CPU_THREADS, dq, ^(size_t tid) {
                uint32_t c0 = (uint32_t)(((uint64_t)n_free * tid) / SLAMVS_CPU_THREADS);
                uint32_t c1 = (uint32_t)(((uint64_t)n_free * (tid + 1u)) / SLAMVS_CPU_THREADS);
                for (uint32_t c = c0; c < c1; c++) {
                    uint32_t u = c + nf;
                    uint32_t b0 = p->blk_off[c], b1 = p->blk_off[c + 1u];
                    const float *hd = p->h_damp + (size_t)u * 21u;
                    for (int d = 0; d < 6; d++) {
                        long pos = p->csc_starts[(size_t)c * 6u + (size_t)d];
                        for (int r = d; r < 6; r++) p->csc_vals[pos++] = hd[s6_idx(d, r)];
                        for (uint32_t bi = b0 + 1u; bi < b1; bi++) {
                            for (int r = 0; r < 6; r++) p->csc_vals[pos++] = 0.0f;
                        }
                    }
                    // Add off-diagonal edge blocks incident to u with neighbor v > u
                    uint32_t m0 = p->node_off[u], m1 = p->node_off[u + 1u];
                    for (uint32_t m = m0; m < m1; m++) {
                        uint32_t v = p->adj_n[m];
                        if (v <= u) continue;
                        uint32_t enc = p->adj_e[m], e = enc >> 1u, side = enc & 1u;
                        uint32_t bi = p->edge_bidx[e];
                        if (bi == UINT32_MAX) continue;
                        uint32_t slot = bi - (b0 + 1u);
                        const float *hij = p->h_ij + (size_t)e * 36u;
                        // Column is u (side==0 -> H_ji = H_ij^T at row v, col u; side==1 -> H_ij at row v, col u!)
                        // Wait: if side==0, u is ei[e], v is ej[e], so H_{v,u} = H_{ji} = H_{ij}^T -> (r, d) = hij[d*6 + r]!
                        // If side==1, u is ej[e], v is ei[e], so H_{v,u} = H_{ij} -> (r, d) = hij[r*6 + d]!
                        for (int d = 0; d < 6; d++) {
                            long base = p->csc_starts[(size_t)c * 6u + (size_t)d] +
                                        (long)(6 - d) + (long)slot * 6l;
                            for (int r = 0; r < 6; r++) {
                                p->csc_vals[base + r] +=
                                    (side == 0u) ? hij[d * 6 + r] : hij[r * 6 + d];
                            }
                        }
                    }
                }
            });
            SparseAttributes_t attrs = {.kind = SparseSymmetric,
                                        .triangle = SparseLowerTriangle};
            SparseMatrixStructure struc = {
                .rowCount = (int)N6, .columnCount = (int)N6,
                .columnStarts = p->csc_starts, .rowIndices = p->csc_rows,
                .attributes = attrs, .blockSize = 1,
            };
            SparseMatrix_Float A = {.structure = struc, .data = p->csc_vals};
            memcpy(p->sp_rhs, p->grad + (size_t)nf * 6u, N6 * sizeof(float));
            memset(p->sp_sol, 0, N6 * sizeof(float));
            DenseVector_Float bv = {.count = (int)N6, .data = p->sp_rhs};
            DenseVector_Float xv = {.count = (int)N6, .data = p->sp_sol};
            SparseCGOptions opts;
            memset(&opts, 0, sizeof opts);
            opts.reportError = silent_sparse_err;
            opts.maxIterations = (int)max_pcg;
            opts.rtol = pcg_rtol;
            SparseIterativeMethod meth = SparseConjugateGradient(opts);
            SparseSolve(meth, A, bv, xv, SparsePreconditionerDiagonal);
            memcpy(p->dx + (size_t)nf * 6u, p->sp_sol, N6 * sizeof(float));
        } else {
            // 10-Core Zero-Malloc Matrix-Free 6x6 Block-Jacobi PCG
            memcpy(p->r_v, p->grad, n6 * sizeof(float));
            double b2 = 0.0, rz = 0.0;
            for (uint32_t u = nf; u < np; u++) {
                const float *ru = p->r_v + (size_t)u * 6u;
                float *zu = p->z_v + (size_t)u * 6u;
                f_s6_mv(p->m_inv + (size_t)u * 21u, ru, zu);
                memcpy(p->p_v + (size_t)u * 6u, zu, 6u * sizeof(float));
                for (int d = 0; d < 6; d++) {
                    b2 += (double)ru[d] * ru[d];
                    rz += (double)ru[d] * zu[d];
                }
            }
            const double tol2 = pcg_rtol * pcg_rtol * b2;
            if (b2 > 0.0 && isfinite(rz) && rz > 0.0) {
                for (uint32_t pit = 0; pit < max_pcg; pit++) {
                    dispatch_apply(SLAMVS_CPU_THREADS, dq, ^(size_t tid) {
                        uint32_t u0 = (uint32_t)(((uint64_t)np * tid) / SLAMVS_CPU_THREADS);
                        uint32_t u1 = (uint32_t)(((uint64_t)np * (tid + 1u)) / SLAMVS_CPU_THREADS);
                        for (uint32_t u = u0; u < u1; u++) {
                            float *qu = p->q_v + (size_t)u * 6u;
                            if (u < nf) { memset(qu, 0, 6u * sizeof(float)); continue; }
                            f_s6_mv(p->h_damp + (size_t)u * 21u, p->p_v + (size_t)u * 6u, qu);
                            uint32_t m0 = p->node_off[u], m1 = p->node_off[u + 1u];
                            for (uint32_t m = m0; m < m1; m++) {
                                uint32_t v = p->adj_n[m];
                                if (v < nf) continue;
                                uint32_t enc = p->adj_e[m], e = enc >> 1u, side = enc & 1u;
                                const float *pv = p->p_v + (size_t)v * 6u;
                                const float *hij = p->h_ij + (size_t)e * 36u;
                                if (side == 0u) {
                                    for (int r = 0; r < 6; r++) {
                                        float s = 0.0f;
                                        for (int k = 0; k < 6; k++) s += hij[r * 6 + k] * pv[k];
                                        qu[r] += s;
                                    }
                                } else {
                                    for (int r = 0; r < 6; r++) {
                                        float s = 0.0f;
                                        for (int k = 0; k < 6; k++) s += hij[k * 6 + r] * pv[k];
                                        qu[r] += s;
                                    }
                                }
                            }
                        }
                    });
                    double pq = 0.0;
                    for (size_t i = (size_t)nf * 6u; i < n6; i++)
                        pq += (double)p->p_v[i] * p->q_v[i];
                    if (!isfinite(pq) || pq <= 0.0) break;
                    float alpha = (float)(rz / pq);
                    if (!isfinite(alpha)) break;
                    double r2 = 0.0, rz_n = 0.0;
                    for (uint32_t u = nf; u < np; u++) {
                        float *dxu = p->dx + (size_t)u * 6u;
                        float *ru = p->r_v + (size_t)u * 6u;
                        const float *pu = p->p_v + (size_t)u * 6u;
                        const float *qu = p->q_v + (size_t)u * 6u;
                        for (int d = 0; d < 6; d++) {
                            dxu[d] += alpha * pu[d];
                            ru[d] -= alpha * qu[d];
                            r2 += (double)ru[d] * ru[d];
                        }
                        float *zu = p->z_v + (size_t)u * 6u;
                        f_s6_mv(p->m_inv + (size_t)u * 21u, ru, zu);
                        for (int d = 0; d < 6; d++) rz_n += (double)ru[d] * zu[d];
                    }
                    if (!isfinite(r2) || r2 <= tol2 || !isfinite(rz_n) || rz_n <= 0.0) break;
                    float beta = (float)(rz_n / rz);
                    for (size_t i = (size_t)nf * 6u; i < n6; i++)
                        p->p_v[i] = p->z_v[i] + beta * p->p_v[i];
                    rz = rz_n;
                }
            }
        }

        // Retract poses (right-perturbation T_i * Exp(dx_i); anchors bit-identical!)
        double preds[SLAMVS_CPU_THREADS] = {0};
    double *preds_p = preds;
        dispatch_apply(SLAMVS_CPU_THREADS, dq, ^(size_t tid) {
            uint32_t u0 = (uint32_t)(((uint64_t)np * tid) / SLAMVS_CPU_THREADS);
            uint32_t u1 = (uint32_t)(((uint64_t)np * (tid + 1u)) / SLAMVS_CPU_THREADS);
            double lp = 0.0;
            for (uint32_t u = u0; u < u1; u++) {
                float *pt = p->poses_tr + (size_t)u * 12u;
                const float *po = poses_out + (size_t)u * 12u;
                if (u < nf) { memcpy(pt, po, 12u * sizeof(float)); continue; }
                const float *dxu = p->dx + (size_t)u * 6u;
                const float *gu = p->grad + (size_t)u * 6u;
                const float *ru = p->r_v + (size_t)u * 6u;
                const float *hb = p->h_diag + (size_t)u * 21u;
                for (int d = 0; d < 6; d++) {
                    float da = lambda * fmaxf(hb[d6[d]], SLAMVS_DAMP_FLOOR);
                    lp += 0.5 * (double)dxu[d] * (double)(gu[d] + da * dxu[d] + ru[d]);
                }
                float dT[12];
                bm_slam_se3_exp_f32(dxu, dT);
                bm_slam_se3_compose_f32(po, dT, pt);
            }
            preds_p[tid] = lp;
        });
        double pred = 0.0;
        for (uint32_t t = 0; t < SLAMVS_CPU_THREADS; t++) pred += preds[t];
        double cost_tr = pgo_base_trial_cost(p, desc, p->poses_tr, ei, ej, emeas, einfo);
        if (isfinite(cost_tr) && pred > 0.0 && cost_tr <= cost_cur) {
            double rho = (cost_cur - cost_tr) / pred;
            memcpy(poses_out, p->poses_tr, (size_t)np * 12u * sizeof(float));
            cost_cur = cost_tr;
            need_lin = 1;
            double t = 2.0 * fmin(rho, 1.0) - 1.0;
            lambda = fmaxf(1e-7f, (float)((double)lambda * fmax(1.0 / 3.0, 1.0 - t * t * t)));
            nu = 2.0f;
        } else {
            lambda = fminf(1e7f, lambda * nu);
            nu = fminf(nu * 2.0f, 1e6f);
        }
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// MPSGraph Baselines (L1 / L0 / exL1 / exL0 + Shared-Event .ev Spin Wait)
// ---------------------------------------------------------------------------

typedef struct mpsg_reproj_ctx {
    MPSGraph *graph;
    MPSGraphExecutable *ex_l1;
    MPSGraphExecutable *ex_l0;
    MPSGraphTensor *t_poses, *t_pts;
    MPSGraphTensor *t_res, *t_jc, *t_jp, *t_w;
    id<MTLBuffer> poses_b, pts_b, res_b, jc_b, jp_b, w_b;
    MPSGraphTensorData *td_poses, *td_pts, *td_res, *td_jc, *td_jp, *td_w;
    NSArray<MPSGraphTensorData *> *ex1_in, *ex1_out, *ex0_in, *ex0_out;
} mpsg_reproj_ctx;

static void mpsg_reproj_free(mpsg_reproj_ctx *m)
{
    m->graph = nil; m->ex_l1 = nil; m->ex_l0 = nil;
    m->t_poses = nil; m->t_pts = nil;
    m->t_res = nil; m->t_jc = nil; m->t_jp = nil; m->t_w = nil;
    m->poses_b = nil; m->pts_b = nil; m->res_b = nil;
    m->jc_b = nil; m->jp_b = nil; m->w_b = nil;
    m->td_poses = nil; m->td_pts = nil; m->td_res = nil;
    m->td_jc = nil; m->td_jp = nil; m->td_w = nil;
    m->ex1_in = nil; m->ex1_out = nil; m->ex0_in = nil; m->ex0_out = nil;
}

static NSArray<MPSGraphTensorData *> *map_ex_tensors(
    NSArray<MPSGraphTensor *> *ordered,
    NSDictionary<MPSGraphTensor *, MPSGraphTensorData *> *dict)
{
    NSMutableArray<MPSGraphTensorData *> *arr =
        [NSMutableArray arrayWithCapacity:ordered.count];
    for (MPSGraphTensor *t in ordered) {
        MPSGraphTensorData *td = dict[t];
        if (td == nil) return nil;
        [arr addObject:td];
    }
    return arr;
}

static int mpsg_reproj_build(mpsg_reproj_ctx *m, const bm_slam_reproj_desc *d,
                             const float *poses, const float *points,
                             const uint32_t *oc, const uint32_t *op,
                             const float *uv)
{
    mpsg_reproj_free(m);
    const uint32_t nc = d->n_cams, np = d->n_pts, no = d->n_obs;
    if ((uint64_t)no > 4194304ull) return 0;
    @autoreleasepool {
        @try {
            MPSGraph *g = [[MPSGraph alloc] init];
            NSNumber *n_nc = @(nc), *n_np = @(np), *n_no = @(no);
            MPSGraphTensor *tp = [g placeholderWithShape:@[ n_nc, @12 ]
                                                dataType:MPSDataTypeFloat32
                                                    name:@"poses"];
            MPSGraphTensor *tx = [g placeholderWithShape:@[ n_np, @3 ]
                                                dataType:MPSDataTypeFloat32
                                                    name:@"pts"];
            int32_t *ic = (int32_t *)malloc((size_t)no * sizeof(int32_t));
            int32_t *ip = (int32_t *)malloc((size_t)no * sizeof(int32_t));
            if (!ic || !ip) { free(ic); free(ip); return 0; }
            for (uint32_t k = 0; k < no; k++) { ic[k] = (int32_t)oc[k]; ip[k] = (int32_t)op[k]; }
            MPSGraphTensor *tic = [g constantWithData:[NSData dataWithBytes:ic length:(size_t)no * 4u]
                                                shape:@[ n_no ]
                                             dataType:MPSDataTypeInt32];
            MPSGraphTensor *tip = [g constantWithData:[NSData dataWithBytes:ip length:(size_t)no * 4u]
                                                shape:@[ n_no ]
                                             dataType:MPSDataTypeInt32];
            free(ic); free(ip);
            MPSGraphTensor *tuv = [g constantWithData:[NSData dataWithBytes:uv length:(size_t)no * 8u]
                                                shape:@[ n_no, @2 ]
                                             dataType:MPSDataTypeFloat32];

            MPSGraphTensor *T = [g gatherWithUpdatesTensor:tp indicesTensor:tic axis:0 batchDimensions:0 name:nil];
            MPSGraphTensor *P = [g gatherWithUpdatesTensor:tx indicesTensor:tip axis:0 batchDimensions:0 name:nil];
            MPSGraphTensor *R = [g reshapeTensor:[g sliceTensor:T dimension:1 start:0 length:9 name:nil]
                                       withShape:@[ n_no, @3, @3 ] name:nil];
            MPSGraphTensor *tv = [g sliceTensor:T dimension:1 start:9 length:3 name:nil];
            MPSGraphTensor *Pc = [g additionWithPrimaryTensor:
                                        [g reshapeTensor:[g matrixMultiplicationWithPrimaryTensor:R
                                                                                  secondaryTensor:[g reshapeTensor:P withShape:@[ n_no, @3, @1 ] name:nil]
                                                                                             name:nil]
                                               withShape:@[ n_no, @3 ] name:nil]
                                              secondaryTensor:tv name:nil];
            MPSGraphTensor *X = [g sliceTensor:Pc dimension:1 start:0 length:1 name:nil];
            MPSGraphTensor *Y = [g sliceTensor:Pc dimension:1 start:1 length:1 name:nil];
            MPSGraphTensor *Z = [g sliceTensor:Pc dimension:1 start:2 length:1 name:nil];
            MPSGraphTensor *iz = [g reciprocalWithTensor:Z name:nil];
            MPSGraphTensor *x = [g multiplicationWithPrimaryTensor:X secondaryTensor:iz name:nil];
            MPSGraphTensor *y = [g multiplicationWithPrimaryTensor:Y secondaryTensor:iz name:nil];
            MPSGraphTensor *x2 = [g squareWithTensor:x name:nil];
            MPSGraphTensor *y2 = [g squareWithTensor:y name:nil];
            MPSGraphTensor *xy = [g multiplicationWithPrimaryTensor:x secondaryTensor:y name:nil];
            MPSGraphTensor *r2 = [g additionWithPrimaryTensor:x2 secondaryTensor:y2 name:nil];

            MPSGraphTensor *c1 = [g constantWithScalar:1.0 dataType:MPSDataTypeFloat32];
            MPSGraphTensor *c2 = [g constantWithScalar:2.0 dataType:MPSDataTypeFloat32];
            MPSGraphTensor *c6 = [g constantWithScalar:6.0 dataType:MPSDataTypeFloat32];
            MPSGraphTensor *ck1 = [g constantWithScalar:d->intr.k1 dataType:MPSDataTypeFloat32];
            MPSGraphTensor *ck2 = [g constantWithScalar:d->intr.k2 dataType:MPSDataTypeFloat32];
            MPSGraphTensor *cp1 = [g constantWithScalar:d->intr.p1 dataType:MPSDataTypeFloat32];
            MPSGraphTensor *cp2 = [g constantWithScalar:d->intr.p2 dataType:MPSDataTypeFloat32];
            MPSGraphTensor *cfx = [g constantWithScalar:d->intr.fx dataType:MPSDataTypeFloat32];
            MPSGraphTensor *cfy = [g constantWithScalar:d->intr.fy dataType:MPSDataTypeFloat32];
            MPSGraphTensor *ccx = [g constantWithScalar:d->intr.cx dataType:MPSDataTypeFloat32];
            MPSGraphTensor *ccy = [g constantWithScalar:d->intr.cy dataType:MPSDataTypeFloat32];

            MPSGraphTensor *rad = [g additionWithPrimaryTensor:c1 secondaryTensor:
                                      [g multiplicationWithPrimaryTensor:r2 secondaryTensor:
                                          [g additionWithPrimaryTensor:ck1 secondaryTensor:
                                              [g multiplicationWithPrimaryTensor:ck2 secondaryTensor:r2 name:nil] name:nil] name:nil] name:nil];
            MPSGraphTensor *xd = [g additionWithPrimaryTensor:
                                     [g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:x secondaryTensor:rad name:nil]
                                                  secondaryTensor:[g multiplicationWithPrimaryTensor:[g multiplicationWithPrimaryTensor:c2 secondaryTensor:cp1 name:nil]
                                                                                     secondaryTensor:xy name:nil] name:nil]
                                              secondaryTensor:[g multiplicationWithPrimaryTensor:cp2 secondaryTensor:
                                                  [g additionWithPrimaryTensor:r2 secondaryTensor:[g multiplicationWithPrimaryTensor:c2 secondaryTensor:x2 name:nil] name:nil] name:nil] name:nil];
            MPSGraphTensor *yd = [g additionWithPrimaryTensor:
                                     [g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:y secondaryTensor:rad name:nil]
                                                  secondaryTensor:[g multiplicationWithPrimaryTensor:cp1 secondaryTensor:
                                                      [g additionWithPrimaryTensor:r2 secondaryTensor:[g multiplicationWithPrimaryTensor:c2 secondaryTensor:y2 name:nil] name:nil] name:nil] name:nil]
                                              secondaryTensor:[g multiplicationWithPrimaryTensor:[g multiplicationWithPrimaryTensor:c2 secondaryTensor:cp2 name:nil]
                                                                                 secondaryTensor:xy name:nil] name:nil];
            MPSGraphTensor *u_obs = [g sliceTensor:tuv dimension:1 start:0 length:1 name:nil];
            MPSGraphTensor *v_obs = [g sliceTensor:tuv dimension:1 start:1 length:1 name:nil];
            MPSGraphTensor *eu = [g subtractionWithPrimaryTensor:[g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:cfx secondaryTensor:xd name:nil] secondaryTensor:ccx name:nil]
                                                 secondaryTensor:u_obs name:nil];
            MPSGraphTensor *ev = [g subtractionWithPrimaryTensor:[g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:cfy secondaryTensor:yd name:nil] secondaryTensor:ccy name:nil]
                                                 secondaryTensor:v_obs name:nil];
            MPSGraphTensor *s = [g additionWithPrimaryTensor:[g squareWithTensor:eu name:nil]
                                             secondaryTensor:[g squareWithTensor:ev name:nil] name:nil];
            MPSGraphTensor *w = c1;
            if (d->loss == BM_SLAM_LOSS_HUBER) {
                MPSGraphTensor *cd = [g constantWithScalar:d->huber_delta dataType:MPSDataTypeFloat32];
                MPSGraphTensor *cd2 = [g constantWithScalar:d->huber_delta * d->huber_delta dataType:MPSDataTypeFloat32];
                MPSGraphTensor *r = [g squareRootWithTensor:[g maximumWithPrimaryTensor:s secondaryTensor:cd2 name:nil] name:nil];
                MPSGraphTensor *wh = [g squareRootWithTensor:[g divisionWithPrimaryTensor:cd secondaryTensor:r name:nil] name:nil];
                w = [g selectWithPredicateTensor:[g lessThanOrEqualToWithPrimaryTensor:s secondaryTensor:cd2 name:nil]
                             truePredicateTensor:c1 falsePredicateTensor:wh name:nil];
            } else if (d->loss == BM_SLAM_LOSS_CAUCHY) {
                MPSGraphTensor *id2 = [g constantWithScalar:(1.0 / ((double)d->huber_delta * d->huber_delta)) dataType:MPSDataTypeFloat32];
                w = [g reciprocalWithTensor:[g squareRootWithTensor:[g additionWithPrimaryTensor:c1 secondaryTensor:[g multiplicationWithPrimaryTensor:s secondaryTensor:id2 name:nil] name:nil] name:nil] name:nil];
            }
            MPSGraphTensor *w_out = [g reshapeTensor:w withShape:@[ n_no ] name:@"w_out"];
            MPSGraphTensor *res_out = [g concatTensors:@[
                [g multiplicationWithPrimaryTensor:w secondaryTensor:eu name:nil],
                [g multiplicationWithPrimaryTensor:w secondaryTensor:ev name:nil],
            ] dimension:1 name:@"res_out"];

            MPSGraphTensor *dr = [g additionWithPrimaryTensor:ck1 secondaryTensor:[g multiplicationWithPrimaryTensor:[g multiplicationWithPrimaryTensor:c2 secondaryTensor:ck2 name:nil] secondaryTensor:r2 name:nil] name:nil];
            MPSGraphTensor *d00 = [g additionWithPrimaryTensor:
                                      [g additionWithPrimaryTensor:rad secondaryTensor:[g multiplicationWithPrimaryTensor:[g multiplicationWithPrimaryTensor:c2 secondaryTensor:x2 name:nil] secondaryTensor:dr name:nil] name:nil]
                                               secondaryTensor:[g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:[g multiplicationWithPrimaryTensor:c2 secondaryTensor:cp1 name:nil] secondaryTensor:y name:nil]
                                                                            secondaryTensor:[g multiplicationWithPrimaryTensor:[g multiplicationWithPrimaryTensor:c6 secondaryTensor:cp2 name:nil] secondaryTensor:x name:nil] name:nil] name:nil];
            MPSGraphTensor *d01 = [g additionWithPrimaryTensor:
                                      [g multiplicationWithPrimaryTensor:[g multiplicationWithPrimaryTensor:c2 secondaryTensor:xy name:nil] secondaryTensor:dr name:nil]
                                               secondaryTensor:[g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:[g multiplicationWithPrimaryTensor:c2 secondaryTensor:cp1 name:nil] secondaryTensor:x name:nil]
                                                                            secondaryTensor:[g multiplicationWithPrimaryTensor:[g multiplicationWithPrimaryTensor:c2 secondaryTensor:cp2 name:nil] secondaryTensor:y name:nil] name:nil] name:nil];
            MPSGraphTensor *d11 = [g additionWithPrimaryTensor:
                                      [g additionWithPrimaryTensor:rad secondaryTensor:[g multiplicationWithPrimaryTensor:[g multiplicationWithPrimaryTensor:c2 secondaryTensor:y2 name:nil] secondaryTensor:dr name:nil] name:nil]
                                               secondaryTensor:[g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:[g multiplicationWithPrimaryTensor:c6 secondaryTensor:cp1 name:nil] secondaryTensor:y name:nil]
                                                                            secondaryTensor:[g multiplicationWithPrimaryTensor:[g multiplicationWithPrimaryTensor:c2 secondaryTensor:cp2 name:nil] secondaryTensor:x name:nil] name:nil] name:nil];
            MPSGraphTensor *wfxiz = [g multiplicationWithPrimaryTensor:[g multiplicationWithPrimaryTensor:w secondaryTensor:cfx name:nil] secondaryTensor:iz name:nil];
            MPSGraphTensor *wfyiz = [g multiplicationWithPrimaryTensor:[g multiplicationWithPrimaryTensor:w secondaryTensor:cfy name:nil] secondaryTensor:iz name:nil];
            MPSGraphTensor *j00 = [g multiplicationWithPrimaryTensor:wfxiz secondaryTensor:d00 name:nil];
            MPSGraphTensor *j01 = [g multiplicationWithPrimaryTensor:wfxiz secondaryTensor:d01 name:nil];
            MPSGraphTensor *j02 = [g negativeWithTensor:[g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:j00 secondaryTensor:x name:nil]
                                                                     secondaryTensor:[g multiplicationWithPrimaryTensor:j01 secondaryTensor:y name:nil] name:nil] name:nil];
            MPSGraphTensor *j10 = [g multiplicationWithPrimaryTensor:wfyiz secondaryTensor:d01 name:nil];
            MPSGraphTensor *j11 = [g multiplicationWithPrimaryTensor:wfyiz secondaryTensor:d11 name:nil];
            MPSGraphTensor *j12 = [g negativeWithTensor:[g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:j10 secondaryTensor:x name:nil]
                                                                     secondaryTensor:[g multiplicationWithPrimaryTensor:j11 secondaryTensor:y name:nil] name:nil] name:nil];

            MPSGraphTensor *jc_out = [g concatTensors:@[
                [g subtractionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:j02 secondaryTensor:Y name:nil] secondaryTensor:[g multiplicationWithPrimaryTensor:j01 secondaryTensor:Z name:nil] name:nil],
                [g subtractionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:j00 secondaryTensor:Z name:nil] secondaryTensor:[g multiplicationWithPrimaryTensor:j02 secondaryTensor:X name:nil] name:nil],
                [g subtractionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:j01 secondaryTensor:X name:nil] secondaryTensor:[g multiplicationWithPrimaryTensor:j00 secondaryTensor:Y name:nil] name:nil],
                j00, j01, j02,
                [g subtractionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:j12 secondaryTensor:Y name:nil] secondaryTensor:[g multiplicationWithPrimaryTensor:j11 secondaryTensor:Z name:nil] name:nil],
                [g subtractionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:j10 secondaryTensor:Z name:nil] secondaryTensor:[g multiplicationWithPrimaryTensor:j12 secondaryTensor:X name:nil] name:nil],
                [g subtractionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:j11 secondaryTensor:X name:nil] secondaryTensor:[g multiplicationWithPrimaryTensor:j10 secondaryTensor:Y name:nil] name:nil],
                j10, j11, j12,
            ] dimension:1 name:@"jc_out"];

            MPSGraphTensor *J23 = [g reshapeTensor:[g concatTensors:@[ j00, j01, j02, j10, j11, j12 ] dimension:1 name:nil]
                                         withShape:@[ n_no, @2, @3 ] name:nil];
            MPSGraphTensor *jp_out = [g reshapeTensor:[g matrixMultiplicationWithPrimaryTensor:J23 secondaryTensor:R name:nil]
                                            withShape:@[ n_no, @6 ] name:@"jp_out"];

            m->poses_b = alloc_shared((size_t)nc * 48u);
            m->pts_b = alloc_shared((size_t)np * 12u);
            m->res_b = alloc_shared((size_t)no * 8u);
            m->jc_b = alloc_shared((size_t)no * 48u);
            m->jp_b = alloc_shared((size_t)no * 24u);
            m->w_b = alloc_shared((size_t)no * 4u);
            if (!m->poses_b || !m->pts_b || !m->res_b || !m->jc_b || !m->jp_b || !m->w_b) {
                mpsg_reproj_free(m); return 0;
            }
            memcpy(m->poses_b.contents, poses, (size_t)nc * 48u);
            memcpy(m->pts_b.contents, points, (size_t)np * 12u);
            m->td_poses = [[MPSGraphTensorData alloc] initWithMTLBuffer:m->poses_b shape:@[ n_nc, @12 ] dataType:MPSDataTypeFloat32];
            m->td_pts = [[MPSGraphTensorData alloc] initWithMTLBuffer:m->pts_b shape:@[ n_np, @3 ] dataType:MPSDataTypeFloat32];
            m->td_res = [[MPSGraphTensorData alloc] initWithMTLBuffer:m->res_b shape:@[ n_no, @2 ] dataType:MPSDataTypeFloat32];
            m->td_jc = [[MPSGraphTensorData alloc] initWithMTLBuffer:m->jc_b shape:@[ n_no, @12 ] dataType:MPSDataTypeFloat32];
            m->td_jp = [[MPSGraphTensorData alloc] initWithMTLBuffer:m->jp_b shape:@[ n_no, @6 ] dataType:MPSDataTypeFloat32];
            m->td_w = [[MPSGraphTensorData alloc] initWithMTLBuffer:m->w_b shape:@[ n_no ] dataType:MPSDataTypeFloat32];

            MPSGraphDevice *mdev = [MPSGraphDevice deviceWithMTLDevice:g_svs_dev];
            NSDictionary *fdict = @{
                tp : [[MPSGraphShapedType alloc] initWithShape:@[ n_nc, @12 ] dataType:MPSDataTypeFloat32],
                tx : [[MPSGraphShapedType alloc] initWithShape:@[ n_np, @3 ] dataType:MPSDataTypeFloat32],
            };
            NSArray *targs = @[ res_out, jc_out, jp_out, w_out ];
            NSDictionary *in_map = @{tp : m->td_poses, tx : m->td_pts};
            NSDictionary *out_map = @{res_out : m->td_res, jc_out : m->td_jc, jp_out : m->td_jp, w_out : m->td_w};

            MPSGraphCompilationDescriptor *cd1 = [[MPSGraphCompilationDescriptor alloc] init];
            cd1.optimizationLevel = MPSGraphOptimizationLevel1;
            m->ex_l1 = [g compileWithDevice:mdev feeds:fdict targetTensors:targs targetOperations:nil compilationDescriptor:cd1];
            if (m->ex_l1) {
                m->ex1_in = map_ex_tensors(m->ex_l1.feedTensors, in_map);
                m->ex1_out = map_ex_tensors(m->ex_l1.targetTensors, out_map);
            }
            MPSGraphCompilationDescriptor *cd0 = [[MPSGraphCompilationDescriptor alloc] init];
            cd0.optimizationLevel = MPSGraphOptimizationLevel0;
            m->ex_l0 = [g compileWithDevice:mdev feeds:fdict targetTensors:targs targetOperations:nil compilationDescriptor:cd0];
            if (m->ex_l0) {
                m->ex0_in = map_ex_tensors(m->ex_l0.feedTensors, in_map);
                m->ex0_out = map_ex_tensors(m->ex_l0.targetTensors, out_map);
            }

            m->graph = g; m->t_poses = tp; m->t_pts = tx;
            m->t_res = res_out; m->t_jc = jc_out; m->t_jp = jp_out; m->t_w = w_out;
            return 1;
        } @catch (NSException *ex) {
            (void)ex;
            mpsg_reproj_free(m);
            return 0;
        }
    }
}

static bm_status mpsg_reproj_run(mpsg_reproj_ctx *m, slamvs_cand cand)
{
    @autoreleasepool {
        MPSCommandBuffer *mcb = [MPSCommandBuffer commandBufferFromCommandQueue:g_svs_q];
        if (mcb == nil) return BM_ERR_METAL;
        if (cand == SC_MPSG_EX_L1 || cand == SC_MPSG_EX_L0) {
            MPSGraphExecutable *ex = (cand == SC_MPSG_EX_L1) ? m->ex_l1 : m->ex_l0;
            NSArray *inA = (cand == SC_MPSG_EX_L1) ? m->ex1_in : m->ex0_in;
            NSArray *outA = (cand == SC_MPSG_EX_L1) ? m->ex1_out : m->ex0_out;
            if (!ex || !inA || !outA) return BM_ERR_UNSUPPORTED;
            MPSGraphExecutableExecutionDescriptor *ed = [[MPSGraphExecutableExecutionDescriptor alloc] init];
            [ex encodeToCommandBuffer:mcb inputsArray:inA resultsArray:outA executionDescriptor:ed];
        } else {
            MPSGraphExecutionDescriptor *ed = [[MPSGraphExecutionDescriptor alloc] init];
            MPSGraphCompilationDescriptor *cd = [[MPSGraphCompilationDescriptor alloc] init];
            cd.optimizationLevel = (cand == SC_MPSG_L1) ? MPSGraphOptimizationLevel1 : MPSGraphOptimizationLevel0;
            ed.compilationDescriptor = cd;
            [m->graph encodeToCommandBuffer:mcb
                                      feeds:@{m->t_poses : m->td_poses, m->t_pts : m->td_pts}
                           targetOperations:nil
                          resultsDictionary:@{
                              m->t_res : m->td_res, m->t_jc : m->td_jc,
                              m->t_jp : m->td_jp, m->t_w : m->td_w
                          }
                        executionDescriptor:ed];
        }
        return wait_mps_cb(mcb);
    }
}

// MPSGraph Baseline for Batched Forster IMU Preintegration (forLoop over N samples)
typedef struct mpsg_imu_ctx {
    MPSGraph *graph;
    MPSGraphExecutable *ex_l1;
    MPSGraphExecutable *ex_l0;
    MPSGraphTensor *t_g, *t_a, *t_bg, *t_ba;
    MPSGraphTensor *t_dr, *t_dv, *t_dp, *t_cov, *t_jac;
    id<MTLBuffer> g_b, a_b, bg_b, ba_b, dr_b, dv_b, dp_b, cov_b, jac_b;
    MPSGraphTensorData *td_g, *td_a, *td_bg, *td_ba;
    MPSGraphTensorData *td_dr, *td_dv, *td_dp, *td_cov, *td_jac;
    NSArray<MPSGraphTensorData *> *ex1_in, *ex1_out, *ex0_in, *ex0_out;
} mpsg_imu_ctx;

static void mpsg_imu_free(mpsg_imu_ctx *m)
{
    m->graph = nil; m->ex_l1 = nil; m->ex_l0 = nil;
    m->t_g = nil; m->t_a = nil; m->t_bg = nil; m->t_ba = nil;
    m->t_dr = nil; m->t_dv = nil; m->t_dp = nil; m->t_cov = nil; m->t_jac = nil;
    m->g_b = nil; m->a_b = nil; m->bg_b = nil; m->ba_b = nil;
    m->dr_b = nil; m->dv_b = nil; m->dp_b = nil; m->cov_b = nil; m->jac_b = nil;
    m->td_g = nil; m->td_a = nil; m->td_bg = nil; m->td_ba = nil;
    m->td_dr = nil; m->td_dv = nil; m->td_dp = nil; m->td_cov = nil; m->td_jac = nil;
    m->ex1_in = nil; m->ex1_out = nil; m->ex0_in = nil; m->ex0_out = nil;
}

static MPSGraphTensor *mps_skew3(MPSGraph *g, MPSGraphTensor *v, NSNumber *nB)
{
    // v: [B, 3] -> skew: [B, 3, 3]
    MPSGraphTensor *z = [g constantWithScalar:0.0 shape:@[ nB, @1 ] dataType:MPSDataTypeFloat32];
    MPSGraphTensor *vx = [g sliceTensor:v dimension:1 start:0 length:1 name:nil];
    MPSGraphTensor *vy = [g sliceTensor:v dimension:1 start:1 length:1 name:nil];
    MPSGraphTensor *vz = [g sliceTensor:v dimension:1 start:2 length:1 name:nil];
    MPSGraphTensor *nvx = [g negativeWithTensor:vx name:nil];
    MPSGraphTensor *nvy = [g negativeWithTensor:vy name:nil];
    MPSGraphTensor *nvz = [g negativeWithTensor:vz name:nil];
    MPSGraphTensor *flat = [g concatTensors:@[ z, nvz, vy, vz, z, nvx, nvy, vx, z ] dimension:1 name:nil];
    return [g reshapeTensor:flat withShape:@[ nB, @3, @3 ] name:nil];
}

static int mpsg_imu_build(mpsg_imu_ctx *m, const bm_slam_imu_desc *d,
                          const float *gyro, const float *accel,
                          const float *bg, const float *ba)
{
    mpsg_imu_free(m);
    const uint32_t B = d->batch, N = d->n_samples;
    @autoreleasepool {
        @try {
            MPSGraph *g = [[MPSGraph alloc] init];
            NSNumber *nB = @(B), *nN = @(N);
            MPSGraphTensor *tg = [g placeholderWithShape:@[ nB, nN, @3 ] dataType:MPSDataTypeFloat32 name:@"g"];
            MPSGraphTensor *ta = [g placeholderWithShape:@[ nB, nN, @3 ] dataType:MPSDataTypeFloat32 name:@"a"];
            MPSGraphTensor *tbg = [g placeholderWithShape:@[ nB, @3 ] dataType:MPSDataTypeFloat32 name:@"bg"];
            MPSGraphTensor *tba = [g placeholderWithShape:@[ nB, @3 ] dataType:MPSDataTypeFloat32 name:@"ba"];

            // Pre-transpose gyro/accel to [N, B, 3] for contiguous step slicing
            MPSGraphTensor *gT = [g transposeTensor:tg dimension:0 withDimension:1 name:nil];
            MPSGraphTensor *aT = [g transposeTensor:ta dimension:0 withDimension:1 name:nil];
            float eye3[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
            MPSGraphTensor *I3_1 = [g constantWithData:[NSData dataWithBytes:eye3 length:36] shape:@[ @1, @3, @3 ] dataType:MPSDataTypeFloat32];
            MPSGraphTensor *I3 = [g broadcastTensor:I3_1 toShape:@[ nB, @3, @3 ] name:nil];
            MPSGraphTensor *Z3 = [g constantWithScalar:0.0 shape:@[ nB, @3 ] dataType:MPSDataTypeFloat32];
            MPSGraphTensor *Z33 = [g constantWithScalar:0.0 shape:@[ nB, @3, @3 ] dataType:MPSDataTypeFloat32];
            MPSGraphTensor *Z99 = [g constantWithScalar:0.0 shape:@[ nB, @9, @9 ] dataType:MPSDataTypeFloat32];

            MPSGraphTensor *c_dt = [g constantWithScalar:d->dt dataType:MPSDataTypeFloat32];
            MPSGraphTensor *c_hdt = [g constantWithScalar:(0.5 * d->dt) dataType:MPSDataTypeFloat32];
            MPSGraphTensor *c_hdt2 = [g constantWithScalar:(0.5 * d->dt * d->dt) dataType:MPSDataTypeFloat32];
            MPSGraphTensor *c_ndt = [g constantWithScalar:(-d->dt) dataType:MPSDataTypeFloat32];
            MPSGraphTensor *c_nhdt2 = [g constantWithScalar:(-0.5 * d->dt * d->dt) dataType:MPSDataTypeFloat32];
            MPSGraphTensor *c_sg2dt = [g constantWithScalar:(d->sigma_g * d->sigma_g * d->dt) dataType:MPSDataTypeFloat32];
            MPSGraphTensor *c_sa2dt = [g constantWithScalar:(d->sigma_a * d->sigma_a * d->dt) dataType:MPSDataTypeFloat32];
            MPSGraphTensor *c_sa2hdt = [g constantWithScalar:(d->sigma_a * d->sigma_a * d->dt * 0.5 * d->dt) dataType:MPSDataTypeFloat32];
            MPSGraphTensor *c_sa2hdt2 = [g constantWithScalar:(d->sigma_a * d->sigma_a * d->dt * 0.25 * d->dt * d->dt) dataType:MPSDataTypeFloat32];
            MPSGraphTensor *c_1 = [g constantWithScalar:1.0 dataType:MPSDataTypeFloat32];
            MPSGraphTensor *c_half = [g constantWithScalar:0.5 dataType:MPSDataTypeFloat32];
            MPSGraphTensor *c_eps = [g constantWithScalar:1e-4 dataType:MPSDataTypeFloat32];
            MPSGraphTensor *c_1_6 = [g constantWithScalar:(1.0/6.0) dataType:MPSDataTypeFloat32];
            MPSGraphTensor *c_1_24 = [g constantWithScalar:(1.0/24.0) dataType:MPSDataTypeFloat32];
            MPSGraphTensor *c_1_120 = [g constantWithScalar:(1.0/120.0) dataType:MPSDataTypeFloat32];
            MPSGraphTensor *c_dt_I3 = [g multiplicationWithPrimaryTensor:c_dt secondaryTensor:I3 name:nil];
            MPSGraphTensor *c_sa_vv = [g multiplicationWithPrimaryTensor:c_sa2dt secondaryTensor:I3 name:nil];
            MPSGraphTensor *c_sa_vp = [g multiplicationWithPrimaryTensor:c_sa2hdt secondaryTensor:I3 name:nil];
            MPSGraphTensor *c_sa_pp = [g multiplicationWithPrimaryTensor:c_sa2hdt2 secondaryTensor:I3 name:nil];

            MPSGraphTensor *lo = [g constantWithScalar:0 dataType:MPSDataTypeInt32];
            MPSGraphTensor *hi = [g constantWithScalar:(double)N dataType:MPSDataTypeInt32];
            MPSGraphTensor *step = [g constantWithScalar:1 dataType:MPSDataTypeInt32];

            // State: [0]=dR[B,3,3], [1]=dv[B,3], [2]=dp[B,3], [3]=P[B,9,9],
            //        [4]=jrg, [5]=jvg, [6]=jva, [7]=jpg, [8]=jpa (each [B,3,3])
            NSArray<MPSGraphTensor *> *initState = @[ I3, Z3, Z3, Z99, Z33, Z33, Z33, Z33, Z33 ];
            NSArray<MPSGraphTensor *> *finalState =
                [g forLoopWithLowerBound:lo upperBound:hi step:step
                     initialBodyArguments:initState
                                     body:^NSArray<MPSGraphTensor *> *(MPSGraphTensor *idx,
                                                                       NSArray<MPSGraphTensor *> *st) {
                MPSGraphTensor *dR = st[0], *dv = st[1], *dp = st[2], *P = st[3];
                MPSGraphTensor *jrg = st[4], *jvg = st[5], *jva = st[6], *jpg = st[7], *jpa = st[8];
                MPSGraphTensor *gk = [g reshapeTensor:[g gatherWithUpdatesTensor:gT indicesTensor:idx axis:0 batchDimensions:0 name:nil] withShape:@[ nB, @3 ] name:nil];
                MPSGraphTensor *ak = [g reshapeTensor:[g gatherWithUpdatesTensor:aT indicesTensor:idx axis:0 batchDimensions:0 name:nil] withShape:@[ nB, @3 ] name:nil];
                MPSGraphTensor *w = [g subtractionWithPrimaryTensor:gk secondaryTensor:tbg name:nil];
                MPSGraphTensor *a = [g subtractionWithPrimaryTensor:ak secondaryTensor:tba name:nil];
                MPSGraphTensor *phi = [g multiplicationWithPrimaryTensor:w secondaryTensor:c_dt name:nil];
                MPSGraphTensor *th2 = [g reductionSumWithTensor:[g squareWithTensor:phi name:nil] axes:@[ @1 ] name:nil];
                MPSGraphTensor *th2_3 = [g reshapeTensor:th2 withShape:@[ nB, @1, @1 ] name:nil];
                MPSGraphTensor *th_safe = [g squareRootWithTensor:[g maximumWithPrimaryTensor:th2_3 secondaryTensor:c_eps name:nil] name:nil];
                MPSGraphTensor *th2_safe = [g maximumWithPrimaryTensor:th2_3 secondaryTensor:c_eps name:nil];
                MPSGraphTensor *is_sm = [g lessThanWithPrimaryTensor:th2_3 secondaryTensor:c_eps name:nil];
                MPSGraphTensor *ca = [g selectWithPredicateTensor:is_sm
                    truePredicateTensor:[g subtractionWithPrimaryTensor:c_1 secondaryTensor:[g multiplicationWithPrimaryTensor:th2_3 secondaryTensor:c_1_6 name:nil] name:nil]
                    falsePredicateTensor:[g divisionWithPrimaryTensor:[g sinWithTensor:th_safe name:nil] secondaryTensor:th_safe name:nil] name:nil];
                MPSGraphTensor *sh = [g sinWithTensor:[g multiplicationWithPrimaryTensor:c_half secondaryTensor:th_safe name:nil] name:nil];
                MPSGraphTensor *cb = [g selectWithPredicateTensor:is_sm
                    truePredicateTensor:[g subtractionWithPrimaryTensor:c_half secondaryTensor:[g multiplicationWithPrimaryTensor:th2_3 secondaryTensor:c_1_24 name:nil] name:nil]
                    falsePredicateTensor:[g divisionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:[g constantWithScalar:2.0 dataType:MPSDataTypeFloat32] secondaryTensor:[g squareWithTensor:sh name:nil] name:nil] secondaryTensor:th2_safe name:nil] name:nil];
                MPSGraphTensor *cc = [g selectWithPredicateTensor:is_sm
                    truePredicateTensor:[g subtractionWithPrimaryTensor:c_1_6 secondaryTensor:[g multiplicationWithPrimaryTensor:th2_3 secondaryTensor:c_1_120 name:nil] name:nil]
                    falsePredicateTensor:[g divisionWithPrimaryTensor:[g subtractionWithPrimaryTensor:th_safe secondaryTensor:[g sinWithTensor:th_safe name:nil] name:nil]
                                                      secondaryTensor:[g multiplicationWithPrimaryTensor:th2_safe secondaryTensor:th_safe name:nil] name:nil] name:nil];
                MPSGraphTensor *px = mps_skew3(g, phi, nB);
                MPSGraphTensor *px2 = [g matrixMultiplicationWithPrimaryTensor:px secondaryTensor:px name:nil];
                MPSGraphTensor *dRs = [g additionWithPrimaryTensor:I3 secondaryTensor:[g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:ca secondaryTensor:px name:nil] secondaryTensor:[g multiplicationWithPrimaryTensor:cb secondaryTensor:px2 name:nil] name:nil] name:nil];
                MPSGraphTensor *dRst = [g transposeTensor:dRs dimension:1 withDimension:2 name:nil];
                MPSGraphTensor *jr = [g additionWithPrimaryTensor:I3 secondaryTensor:[g subtractionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:cc secondaryTensor:px2 name:nil] secondaryTensor:[g multiplicationWithPrimaryTensor:cb secondaryTensor:px name:nil] name:nil] name:nil];

                MPSGraphTensor *ax = mps_skew3(g, a, nB);
                MPSGraphTensor *dax = [g matrixMultiplicationWithPrimaryTensor:dR secondaryTensor:ax name:nil];
                MPSGraphTensor *fvr = [g multiplicationWithPrimaryTensor:c_ndt secondaryTensor:dax name:nil];
                MPSGraphTensor *fpr = [g multiplicationWithPrimaryTensor:c_nhdt2 secondaryTensor:dax name:nil];

                // Build 9x9 transition A and noise Q
                MPSGraphTensor *row0 = [g concatTensors:@[ dRst, Z33, Z33 ] dimension:2 name:nil];
                MPSGraphTensor *row1 = [g concatTensors:@[ fvr, I3, Z33 ] dimension:2 name:nil];
                MPSGraphTensor *row2 = [g concatTensors:@[ fpr, c_dt_I3, I3 ] dimension:2 name:nil];
                MPSGraphTensor *A9 = [g concatTensors:@[ row0, row1, row2 ] dimension:1 name:nil];
                MPSGraphTensor *A9t = [g transposeTensor:A9 dimension:1 withDimension:2 name:nil];
                MPSGraphTensor *jrT = [g transposeTensor:jr dimension:1 withDimension:2 name:nil];
                MPSGraphTensor *q00 = [g multiplicationWithPrimaryTensor:c_sg2dt secondaryTensor:[g matrixMultiplicationWithPrimaryTensor:jr secondaryTensor:jrT name:nil] name:nil];
                MPSGraphTensor *qr0 = [g concatTensors:@[ q00, Z33, Z33 ] dimension:2 name:nil];
                MPSGraphTensor *qr1 = [g concatTensors:@[ Z33, c_sa_vv, c_sa_vp ] dimension:2 name:nil];
                MPSGraphTensor *qr2 = [g concatTensors:@[ Z33, c_sa_vp, c_sa_pp ] dimension:2 name:nil];
                MPSGraphTensor *Q9 = [g concatTensors:@[ qr0, qr1, qr2 ] dimension:1 name:nil];
                MPSGraphTensor *Pn = [g additionWithPrimaryTensor:[g matrixMultiplicationWithPrimaryTensor:[g matrixMultiplicationWithPrimaryTensor:A9 secondaryTensor:P name:nil] secondaryTensor:A9t name:nil]
                                                  secondaryTensor:Q9 name:nil];
                MPSGraphTensor *Pn_sym = [g multiplicationWithPrimaryTensor:c_half secondaryTensor:[g additionWithPrimaryTensor:Pn secondaryTensor:[g transposeTensor:Pn dimension:1 withDimension:2 name:nil] name:nil] name:nil];

                // Bias Jacobians
                MPSGraphTensor *abg = [g matrixMultiplicationWithPrimaryTensor:fvr secondaryTensor:jrg name:nil];
                MPSGraphTensor *jpg_n = [g additionWithPrimaryTensor:jpg secondaryTensor:[g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:jvg secondaryTensor:c_dt name:nil] secondaryTensor:[g multiplicationWithPrimaryTensor:abg secondaryTensor:c_hdt name:nil] name:nil] name:nil];
                MPSGraphTensor *jpa_n = [g additionWithPrimaryTensor:jpa secondaryTensor:[g subtractionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:jva secondaryTensor:c_dt name:nil] secondaryTensor:[g multiplicationWithPrimaryTensor:dR secondaryTensor:c_hdt2 name:nil] name:nil] name:nil];
                MPSGraphTensor *jvg_n = [g additionWithPrimaryTensor:jvg secondaryTensor:abg name:nil];
                MPSGraphTensor *jva_n = [g subtractionWithPrimaryTensor:jva secondaryTensor:[g multiplicationWithPrimaryTensor:dR secondaryTensor:c_dt name:nil] name:nil];
                MPSGraphTensor *jrg_n = [g subtractionWithPrimaryTensor:[g matrixMultiplicationWithPrimaryTensor:dRst secondaryTensor:jrg name:nil] secondaryTensor:[g multiplicationWithPrimaryTensor:jr secondaryTensor:c_dt name:nil] name:nil];

                // State propagation
                MPSGraphTensor *ra = [g reshapeTensor:[g matrixMultiplicationWithPrimaryTensor:dR secondaryTensor:[g reshapeTensor:a withShape:@[ nB, @3, @1 ] name:nil] name:nil] withShape:@[ nB, @3 ] name:nil];
                MPSGraphTensor *dp_n = [g additionWithPrimaryTensor:dp secondaryTensor:[g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:dv secondaryTensor:c_dt name:nil] secondaryTensor:[g multiplicationWithPrimaryTensor:ra secondaryTensor:c_hdt2 name:nil] name:nil] name:nil];
                MPSGraphTensor *dv_n = [g additionWithPrimaryTensor:dv secondaryTensor:[g multiplicationWithPrimaryTensor:ra secondaryTensor:c_dt name:nil] name:nil];
                MPSGraphTensor *dR_n = [g matrixMultiplicationWithPrimaryTensor:dR secondaryTensor:dRs name:nil];
                return @[ dR_n, dv_n, dp_n, Pn_sym, jrg_n, jvg_n, jva_n, jpg_n, jpa_n ];
            } name:@"imu_loop"];

            MPSGraphTensor *dr_o = [g reshapeTensor:finalState[0] withShape:@[ nB, @9 ] name:@"dr"];
            MPSGraphTensor *dv_o = finalState[1];
            MPSGraphTensor *dp_o = finalState[2];
            MPSGraphTensor *cov_o = [g reshapeTensor:finalState[3] withShape:@[ nB, @81 ] name:@"cov"];
            MPSGraphTensor *jac_o = [g concatTensors:@[
                [g reshapeTensor:finalState[4] withShape:@[ nB, @9 ] name:nil],
                [g reshapeTensor:finalState[5] withShape:@[ nB, @9 ] name:nil],
                [g reshapeTensor:finalState[6] withShape:@[ nB, @9 ] name:nil],
                [g reshapeTensor:finalState[7] withShape:@[ nB, @9 ] name:nil],
                [g reshapeTensor:finalState[8] withShape:@[ nB, @9 ] name:nil],
            ] dimension:1 name:@"jac"];

            m->g_b = alloc_shared((size_t)B * N * 12u);
            m->a_b = alloc_shared((size_t)B * N * 12u);
            m->bg_b = alloc_shared((size_t)B * 12u);
            m->ba_b = alloc_shared((size_t)B * 12u);
            m->dr_b = alloc_shared((size_t)B * 36u);
            m->dv_b = alloc_shared((size_t)B * 12u);
            m->dp_b = alloc_shared((size_t)B * 12u);
            m->cov_b = alloc_shared((size_t)B * 81u * 4u);
            m->jac_b = alloc_shared((size_t)B * 45u * 4u);
            if (!m->g_b || !m->a_b || !m->bg_b || !m->ba_b || !m->dr_b ||
                !m->dv_b || !m->dp_b || !m->cov_b || !m->jac_b) {
                mpsg_imu_free(m); return 0;
            }
            memcpy(m->g_b.contents, gyro, (size_t)B * N * 12u);
            memcpy(m->a_b.contents, accel, (size_t)B * N * 12u);
            memcpy(m->bg_b.contents, bg, (size_t)B * 12u);
            memcpy(m->ba_b.contents, ba, (size_t)B * 12u);

            m->td_g = [[MPSGraphTensorData alloc] initWithMTLBuffer:m->g_b shape:@[ nB, nN, @3 ] dataType:MPSDataTypeFloat32];
            m->td_a = [[MPSGraphTensorData alloc] initWithMTLBuffer:m->a_b shape:@[ nB, nN, @3 ] dataType:MPSDataTypeFloat32];
            m->td_bg = [[MPSGraphTensorData alloc] initWithMTLBuffer:m->bg_b shape:@[ nB, @3 ] dataType:MPSDataTypeFloat32];
            m->td_ba = [[MPSGraphTensorData alloc] initWithMTLBuffer:m->ba_b shape:@[ nB, @3 ] dataType:MPSDataTypeFloat32];
            m->td_dr = [[MPSGraphTensorData alloc] initWithMTLBuffer:m->dr_b shape:@[ nB, @9 ] dataType:MPSDataTypeFloat32];
            m->td_dv = [[MPSGraphTensorData alloc] initWithMTLBuffer:m->dv_b shape:@[ nB, @3 ] dataType:MPSDataTypeFloat32];
            m->td_dp = [[MPSGraphTensorData alloc] initWithMTLBuffer:m->dp_b shape:@[ nB, @3 ] dataType:MPSDataTypeFloat32];
            m->td_cov = [[MPSGraphTensorData alloc] initWithMTLBuffer:m->cov_b shape:@[ nB, @81 ] dataType:MPSDataTypeFloat32];
            m->td_jac = [[MPSGraphTensorData alloc] initWithMTLBuffer:m->jac_b shape:@[ nB, @45 ] dataType:MPSDataTypeFloat32];

            MPSGraphDevice *mdev = [MPSGraphDevice deviceWithMTLDevice:g_svs_dev];
            NSDictionary *fdict = @{
                tg : [[MPSGraphShapedType alloc] initWithShape:@[ nB, nN, @3 ] dataType:MPSDataTypeFloat32],
                ta : [[MPSGraphShapedType alloc] initWithShape:@[ nB, nN, @3 ] dataType:MPSDataTypeFloat32],
                tbg : [[MPSGraphShapedType alloc] initWithShape:@[ nB, @3 ] dataType:MPSDataTypeFloat32],
                tba : [[MPSGraphShapedType alloc] initWithShape:@[ nB, @3 ] dataType:MPSDataTypeFloat32],
            };
            NSArray *targs = @[ dr_o, dv_o, dp_o, cov_o, jac_o ];
            NSDictionary *in_map = @{tg : m->td_g, ta : m->td_a, tbg : m->td_bg, tba : m->td_ba};
            NSDictionary *out_map = @{dr_o : m->td_dr, dv_o : m->td_dv, dp_o : m->td_dp, cov_o : m->td_cov, jac_o : m->td_jac};

            MPSGraphCompilationDescriptor *cd1 = [[MPSGraphCompilationDescriptor alloc] init];
            cd1.optimizationLevel = MPSGraphOptimizationLevel1;
            m->ex_l1 = [g compileWithDevice:mdev feeds:fdict targetTensors:targs targetOperations:nil compilationDescriptor:cd1];
            if (m->ex_l1) {
                m->ex1_in = map_ex_tensors(m->ex_l1.feedTensors, in_map);
                m->ex1_out = map_ex_tensors(m->ex_l1.targetTensors, out_map);
            }
            MPSGraphCompilationDescriptor *cd0 = [[MPSGraphCompilationDescriptor alloc] init];
            cd0.optimizationLevel = MPSGraphOptimizationLevel0;
            m->ex_l0 = [g compileWithDevice:mdev feeds:fdict targetTensors:targs targetOperations:nil compilationDescriptor:cd0];
            if (m->ex_l0) {
                m->ex0_in = map_ex_tensors(m->ex_l0.feedTensors, in_map);
                m->ex0_out = map_ex_tensors(m->ex_l0.targetTensors, out_map);
            }
            m->graph = g; m->t_g = tg; m->t_a = ta; m->t_bg = tbg; m->t_ba = tba;
            m->t_dr = dr_o; m->t_dv = dv_o; m->t_dp = dp_o; m->t_cov = cov_o; m->t_jac = jac_o;
            return 1;
        } @catch (NSException *ex) {
            (void)ex;
            mpsg_imu_free(m);
            return 0;
        }
    }
}

static bm_status mpsg_imu_run(mpsg_imu_ctx *m, slamvs_cand cand)
{
    @autoreleasepool {
        MPSCommandBuffer *mcb = [MPSCommandBuffer commandBufferFromCommandQueue:g_svs_q];
        if (mcb == nil) return BM_ERR_METAL;
        if (cand == SC_MPSG_EX_L1 || cand == SC_MPSG_EX_L0) {
            MPSGraphExecutable *ex = (cand == SC_MPSG_EX_L1) ? m->ex_l1 : m->ex_l0;
            NSArray *inA = (cand == SC_MPSG_EX_L1) ? m->ex1_in : m->ex0_in;
            NSArray *outA = (cand == SC_MPSG_EX_L1) ? m->ex1_out : m->ex0_out;
            if (!ex || !inA || !outA) return BM_ERR_UNSUPPORTED;
            MPSGraphExecutableExecutionDescriptor *ed = [[MPSGraphExecutableExecutionDescriptor alloc] init];
            [ex encodeToCommandBuffer:mcb inputsArray:inA resultsArray:outA executionDescriptor:ed];
        } else {
            MPSGraphExecutionDescriptor *ed = [[MPSGraphExecutionDescriptor alloc] init];
            MPSGraphCompilationDescriptor *cd = [[MPSGraphCompilationDescriptor alloc] init];
            cd.optimizationLevel = (cand == SC_MPSG_L1) ? MPSGraphOptimizationLevel1 : MPSGraphOptimizationLevel0;
            ed.compilationDescriptor = cd;
            [m->graph encodeToCommandBuffer:mcb
                                      feeds:@{m->t_g : m->td_g, m->t_a : m->td_a, m->t_bg : m->td_bg, m->t_ba : m->td_ba}
                           targetOperations:nil
                          resultsDictionary:@{
                              m->t_dr : m->td_dr, m->t_dv : m->td_dv,
                              m->t_dp : m->td_dp, m->t_cov : m->td_cov, m->t_jac : m->td_jac
                          }
                        executionDescriptor:ed];
        }
        return wait_mps_cb(mcb);
    }
}

// ---------------------------------------------------------------------------
// Head-to-Head Pair State, Sampler, Release, & Prepare (All 6 Cases)
// ---------------------------------------------------------------------------

typedef struct slamvs_state {
    slamvs_kind kind;
    slamvs_cand base_cand;
    bm_gpu_slam *ours_ctx;

    bm_slam_imu_desc imu_d;
    bm_slam_reproj_desc reproj_d;
    bm_slam_ba_desc ba_d;
    bm_slam_pgo_desc pgo_d;

    // Shared GPU/HETERO Metal buffers for ours
    id<MTLBuffer> b_g, b_a, b_bg, b_ba, b_dr, b_dv, b_dp, b_cov, b_jac;
    id<MTLBuffer> b_poses, b_pts, b_oc, b_op, b_uv, b_res, b_jc, b_jp, b_w;
    id<MTLBuffer> b_pout, b_xout;
    id<MTLBuffer> b_ei, b_ej, b_em, b_einf;

    // Separate host copies for base (each side has its own inputs & outputs!)
    float *h_g, *h_a, *h_bg, *h_ba, *h_dr, *h_dv, *h_dp, *h_cov, *h_jac;
    float *h_poses, *h_pts, *h_uv, *h_res, *h_jc, *h_jp, *h_w;
    uint32_t *h_oc, *h_op;
    float *h_pout, *h_xout;
    uint32_t *h_ei, *h_ej;
    float *h_em, *h_einf;

    ba_base_ctx ba_base;
    int has_ba_base;
    pgo_base_ctx pgo_base;
    int has_pgo_base;
    mpsg_reproj_ctx mpsg_reproj;
    int has_mpsg_reproj;
    mpsg_imu_ctx mpsg_imu;
    int has_mpsg_imu;
} slamvs_state;

static int parse_slam_kind(const char *name, slamvs_kind *out)
{
    if (strcmp(name, "slam.hetero.imu_preint.f32") == 0) { *out = SVS_HETERO_IMU; return 1; }
    if (strcmp(name, "gpu.slam.reproj_jac.f32") == 0) { *out = SVS_GPU_REPROJ; return 1; }
    if (strcmp(name, "slam.hetero.reproj_jac.f32") == 0) { *out = SVS_HETERO_REPROJ; return 1; }
    if (strcmp(name, "gpu.slam.ba_schur_lm.f32") == 0) { *out = SVS_GPU_BA; return 1; }
    if (strcmp(name, "slam.hetero.ba_schur_lm.f32") == 0) { *out = SVS_HETERO_BA; return 1; }
    if (strcmp(name, "gpu.slam.pgo_se3.f32") == 0) { *out = SVS_GPU_PGO; return 1; }
    return 0;
}

static const char *svs_cand_name(slamvs_kind k, slamvs_cand c)
{
    if (c == SC_GCD_10C) {
        if (k == SVS_HETERO_IMU) return "gcd.imu.10c";
        if (k == SVS_GPU_REPROJ || k == SVS_HETERO_REPROJ) return "gcd.reproj.10c";
        if (k == SVS_GPU_BA || k == SVS_HETERO_BA) return "gcd.ba_pcg.10c";
        return "gcd.pgo.10c";
    }
    if (c == SC_MPSG_L1) return "mpsg.L1.ev";
    if (c == SC_MPSG_L0) return "mpsg.L0.ev";
    if (c == SC_MPSG_EX_L1) return "mpsg.exL1.ev";
    if (c == SC_MPSG_EX_L0) return "mpsg.exL0.ev";
    if (c == SC_ACC_DENSE_SCHUR) return "acc.schur.dense";
    return "acc.sparse.cg";
}

static bm_status run_ours_once(slamvs_state *st)
{
    if (st->kind == SVS_HETERO_IMU) {
        return bm_gpu_slam_imu_preint_f32(
            st->ours_ctx, &st->imu_d, (__bridge void *)st->b_g,
            (__bridge void *)st->b_a, NULL, (__bridge void *)st->b_bg,
            (__bridge void *)st->b_ba, (__bridge void *)st->b_dr,
            (__bridge void *)st->b_dv, (__bridge void *)st->b_dp,
            (__bridge void *)st->b_cov, (__bridge void *)st->b_jac, NULL, NULL);
    }
    if (st->kind == SVS_GPU_REPROJ || st->kind == SVS_HETERO_REPROJ) {
        return bm_gpu_slam_reproj_jac_f32(
            st->ours_ctx, &st->reproj_d, (__bridge void *)st->b_poses,
            (__bridge void *)st->b_pts, (__bridge void *)st->b_oc,
            (__bridge void *)st->b_op, (__bridge void *)st->b_uv,
            (__bridge void *)st->b_res, (__bridge void *)st->b_jc,
            (__bridge void *)st->b_jp, (__bridge void *)st->b_w, NULL, NULL);
    }
    if (st->kind == SVS_GPU_BA || st->kind == SVS_HETERO_BA) {
        return bm_gpu_slam_ba_lm_f32(
            st->ours_ctx, &st->ba_d, (__bridge void *)st->b_poses,
            (__bridge void *)st->b_pts, (__bridge void *)st->b_oc,
            (__bridge void *)st->b_op, (__bridge void *)st->b_uv,
            (__bridge void *)st->b_pout, (__bridge void *)st->b_xout, NULL, NULL);
    }
    return bm_gpu_slam_pgo_lm_f32(
        st->ours_ctx, &st->pgo_d, (__bridge void *)st->b_poses,
        (__bridge void *)st->b_ei, (__bridge void *)st->b_ej,
        (__bridge void *)st->b_em, (__bridge void *)st->b_einf,
        (__bridge void *)st->b_pout, NULL, NULL);
}

static bm_status run_base_cand(slamvs_state *st, slamvs_cand cand)
{
    if (st->kind == SVS_HETERO_IMU) {
        if (cand == SC_GCD_10C) {
            gcd_imu_run(&st->imu_d, st->h_g, st->h_a, st->h_bg, st->h_ba,
                        st->h_dr, st->h_dv, st->h_dp, st->h_cov, st->h_jac);
            return BM_OK;
        }
        return mpsg_imu_run(&st->mpsg_imu, cand);
    }
    if (st->kind == SVS_GPU_REPROJ || st->kind == SVS_HETERO_REPROJ) {
        if (cand == SC_GCD_10C) {
            gcd_reproj_run(&st->reproj_d, st->h_poses, st->h_pts, st->h_oc,
                           st->h_op, st->h_uv, st->h_res, st->h_jc, st->h_jp,
                           st->h_w);
            return BM_OK;
        }
        return mpsg_reproj_run(&st->mpsg_reproj, cand);
    }
    if (st->kind == SVS_GPU_BA || st->kind == SVS_HETERO_BA) {
        return ba_base_run(&st->ba_base, &st->ba_d, st->h_poses, st->h_pts,
                           st->h_pout, st->h_xout,
                           cand == SC_ACC_DENSE_SCHUR ? 1 : 0);
    }
    return pgo_base_run(&st->pgo_base, &st->pgo_d, st->h_poses, st->h_ei,
                        st->h_ej, st->h_em, st->h_einf, st->h_pout,
                        cand == SC_ACC_SPARSE_CG ? 1 : 0);
}

static bm_status slamvs_sample(void *vstate, int side, uint32_t calls,
                               uint64_t *ns)
{
    slamvs_state *st = (slamvs_state *)vstate;
    uint64_t total = 0ull;
    for (uint32_t c = 0u; c < calls; c++) {
        const uint64_t t0 = bm_cpu_now_ns();
        bm_status s = (side == VS_OURS) ? run_ours_once(st)
                                        : run_base_cand(st, st->base_cand);
        const uint64_t t1 = bm_cpu_now_ns();
        if (s != BM_OK) return s;
        total += (t1 - t0);
    }
    *ns = total;
    return BM_OK;
}

static void slamvs_release(void *vstate)
{
    slamvs_state *st = (slamvs_state *)vstate;
    if (!st) return;
    bm_gpu_slam_free(st->ours_ctx);
    if (st->has_ba_base) ba_base_free(&st->ba_base);
    if (st->has_pgo_base) pgo_base_free(&st->pgo_base);
    if (st->has_mpsg_reproj) mpsg_reproj_free(&st->mpsg_reproj);
    if (st->has_mpsg_imu) mpsg_imu_free(&st->mpsg_imu);
    st->b_g = nil; st->b_a = nil; st->b_bg = nil; st->b_ba = nil;
    st->b_dr = nil; st->b_dv = nil; st->b_dp = nil; st->b_cov = nil; st->b_jac = nil;
    st->b_poses = nil; st->b_pts = nil; st->b_oc = nil; st->b_op = nil; st->b_uv = nil;
    st->b_res = nil; st->b_jc = nil; st->b_jp = nil; st->b_w = nil;
    st->b_pout = nil; st->b_xout = nil;
    st->b_ei = nil; st->b_ej = nil; st->b_em = nil; st->b_einf = nil;
    free(st->h_g); free(st->h_a); free(st->h_bg); free(st->h_ba);
    free(st->h_dr); free(st->h_dv); free(st->h_dp); free(st->h_cov); free(st->h_jac);
    free(st->h_poses); free(st->h_pts); free(st->h_oc); free(st->h_op); free(st->h_uv);
    free(st->h_res); free(st->h_jc); free(st->h_jp); free(st->h_w);
    free(st->h_pout); free(st->h_xout);
    free(st->h_ei); free(st->h_ej); free(st->h_em); free(st->h_einf);
    free(st);
}

// Synthetic realistic multi-view BA/Reproj generator
static int gen_multiview_scene(uint32_t nc, uint32_t nf, uint32_t np,
                               uint32_t no, bm_slam_intrinsics intr,
                               float *poses_out, float *pts_out,
                               uint32_t *oc_out, uint32_t *op_out,
                               float *uv_out, uint64_t seed)
{
    uint64_t rng = seed;
    float *poses_gt = (float *)malloc((size_t)nc * 12u * sizeof(float));
    float *pts_gt = (float *)malloc((size_t)np * 3u * sizeof(float));
    if (poses_gt == NULL || pts_gt == NULL) {
        free(poses_gt);
        free(pts_gt);
        return 0;
    }
    for (uint32_t c = 0; c < nc; c++) {
        double ang = (2.0 * M_PI * (double)c) / (double)nc;
        double elev = 0.2 * sin(3.0 * ang);
        double cam_w[3] = {8.0 * cos(ang), 8.0 * sin(ang), 2.0 * elev};
        double fwd[3] = {-cam_w[0], -cam_w[1], -cam_w[2]};
        double fn = sqrt(fwd[0]*fwd[0] + fwd[1]*fwd[1] + fwd[2]*fwd[2]);
        fwd[0] /= fn; fwd[1] /= fn; fwd[2] /= fn;
        double up[3] = {0.0, 0.0, 1.0};
        double right[3] = {fwd[1]*up[2] - fwd[2]*up[1], fwd[2]*up[0] - fwd[0]*up[2], fwd[0]*up[1] - fwd[1]*up[0]};
        double rn = sqrt(right[0]*right[0] + right[1]*right[1] + right[2]*right[2]);
        right[0] /= rn; right[1] /= rn; right[2] /= rn;
        double down[3] = {fwd[1]*right[2] - fwd[2]*right[1], fwd[2]*right[0] - fwd[0]*right[2], fwd[0]*right[1] - fwd[1]*right[0]};
        double T[12] = {
            right[0], right[1], right[2], down[0], down[1], down[2], fwd[0], fwd[1], fwd[2],
            -(right[0]*cam_w[0] + right[1]*cam_w[1] + right[2]*cam_w[2]),
            -(down[0]*cam_w[0] + down[1]*cam_w[1] + down[2]*cam_w[2]),
            -(fwd[0]*cam_w[0] + fwd[1]*cam_w[1] + fwd[2]*cam_w[2]),
        };
        for (int i = 0; i < 12; i++) poses_gt[(size_t)c * 12u + i] = (float)T[i];
        if (c < nf) {
            memcpy(poses_out + (size_t)c * 12u, poses_gt + (size_t)c * 12u, 12u * sizeof(float));
        } else {
            double xi[6] = {rng_sym(&rng, 0.025), rng_sym(&rng, 0.025), rng_sym(&rng, 0.025),
                            rng_sym(&rng, 0.06), rng_sym(&rng, 0.06), rng_sym(&rng, 0.06)};
            double dT[12], Tp[12];
            d_se3_exp(xi, dT); d_se3_compose(dT, T, Tp);
            for (int i = 0; i < 12; i++) poses_out[(size_t)c * 12u + i] = (float)Tp[i];
        }
    }
    for (uint32_t p = 0; p < np; p++) {
        double x = rng_sym(&rng, 2.0), y = rng_sym(&rng, 2.0), z = rng_sym(&rng, 1.5);
        pts_gt[(size_t)p * 3u + 0u] = (float)x;
        pts_gt[(size_t)p * 3u + 1u] = (float)y;
        pts_gt[(size_t)p * 3u + 2u] = (float)z;
        pts_out[(size_t)p * 3u + 0u] = (float)(x + rng_sym(&rng, 0.08));
        pts_out[(size_t)p * 3u + 1u] = (float)(y + rng_sym(&rng, 0.08));
        pts_out[(size_t)p * 3u + 2u] = (float)(z + rng_sym(&rng, 0.08));
    }
    uint32_t stride_c = (nc > 16u ? (nc / 16u) : 1u) | 1u;
    while (stride_c > 1u) {
        uint32_t a = nc, b = stride_c;
        while (b != 0u) { uint32_t t = a % b; a = b; b = t; }
        if (a == 1u) break;
        stride_c -= 2u;
    }
    for (uint32_t k = 0; k < no; k++) {
        uint32_t pi = k % np;
        uint32_t obs_i = k / np;
        uint32_t ci = (pi + obs_i * stride_c) % nc;
        oc_out[k] = ci; op_out[k] = pi;
        const float *T = poses_gt + (size_t)ci * 12u;
        const float *P = pts_gt + (size_t)pi * 3u;
        double X = T[0]*(double)P[0] + T[1]*(double)P[1] + T[2]*(double)P[2] + T[9];
        double Y = T[3]*(double)P[0] + T[4]*(double)P[1] + T[5]*(double)P[2] + T[10];
        double Z = T[6]*(double)P[0] + T[7]*(double)P[1] + T[8]*(double)P[2] + T[11];
        double xn = X / Z, yn = Y / Z, r2 = xn*xn + yn*yn;
        double rad = 1.0 + r2 * ((double)intr.k1 + (double)intr.k2 * r2);
        double xd = xn*rad + 2.0*(double)intr.p1*xn*yn + (double)intr.p2*(r2 + 2.0*xn*xn);
        double yd = yn*rad + (double)intr.p1*(r2 + 2.0*yn*yn) + 2.0*(double)intr.p2*xn*yn;
        uv_out[2u * (size_t)k + 0u] = (float)((double)intr.fx * xd + (double)intr.cx);
        uv_out[2u * (size_t)k + 1u] = (float)((double)intr.fy * yd + (double)intr.cy);
    }
    free(poses_gt); free(pts_gt);
    return 1;
}

// Synthetic realistic 3D loop-closed pose graph generator
static int gen_pgo_graph(uint32_t np, uint32_t ne, uint32_t nf,
                         float *poses_init, uint32_t *ei, uint32_t *ej,
                         float *emeas, float *einfo, uint64_t seed)
{
    uint64_t rng = seed;
    float *poses_gt = (float *)malloc((size_t)np * 12u * sizeof(float));
    if (poses_gt == NULL) return 0;
    for (uint32_t i = 0; i < np; i++) {
        double a = (2.0 * M_PI * (double)i) / (double)np;
        double xi[6] = {0.2 * sin(2.0 * a), 0.15 * cos(3.0 * a), a,
                        20.0 * cos(a), 20.0 * sin(a), 1.5 * sin(4.0 * a)};
        double R[9]; d_so3_exp(xi, R);
        double T[12]; memcpy(T, R, 9 * sizeof(double));
        T[9] = xi[3]; T[10] = xi[4]; T[11] = xi[5];
        for (int k = 0; k < 12; k++) poses_gt[(size_t)i * 12u + k] = (float)T[k];
        if (i < nf) {
            memcpy(poses_init + (size_t)i * 12u, poses_gt + (size_t)i * 12u, 12u * sizeof(float));
        } else {
            double dxi[6] = {rng_sym(&rng, 0.04), rng_sym(&rng, 0.04), rng_sym(&rng, 0.04),
                             rng_sym(&rng, 0.12), rng_sym(&rng, 0.12), rng_sym(&rng, 0.12)};
            double dT[12], Tp[12];
            d_se3_exp(dxi, dT); d_se3_compose(T, dT, Tp);
            for (int k = 0; k < 12; k++) poses_init[(size_t)i * 12u + k] = (float)Tp[k];
        }
    }
    for (uint32_t e = 0; e < ne; e++) {
        uint32_t u, v;
        if (e < np) {
            u = e; v = (e + 1u) % np;
        } else {
            uint32_t lc = e - np;
            uint32_t hop = 4u + ((lc / np + 1u) * (np / 8u > 1u ? np / 8u : 2u)) % (np - 2u);
            u = lc % np;
            v = (u + hop) % np;
            if (u == v) v = (u + 1u) % np;
        }
        ei[e] = u; ej[e] = v;
        double tu[12], tv[12], tui[12], rel[12];
        for (int k = 0; k < 12; k++) {
            tu[k] = poses_gt[(size_t)u * 12u + k];
            tv[k] = poses_gt[(size_t)v * 12u + k];
        }
        d_se3_inv(tu, tui); d_se3_compose(tui, tv, rel);
        for (int k = 0; k < 12; k++) emeas[(size_t)e * 12u + k] = (float)rel[k];
        float *pk = einfo + (size_t)e * 21u;
        memset(pk, 0, 21u * sizeof(float));
        const float diag[6] = {15.0f, 12.0f, 10.0f, 5.0f, 6.0f, 7.0f};
        int idx = 0;
        for (int r = 0; r < 6; r++)
            for (int c = r; c < 6; c++) pk[idx++] = (r == c) ? diag[r] : 0.0f;
    }
    free(poses_gt);
    return 1;
}

static int check_ba_solution(const bm_slam_ba_desc *desc, const float *poses_in,
                             const float *poses_out, const float *pts_out,
                             const uint32_t *oc, const uint32_t *op,
                             const float *uv, double cost_init,
                             double *cost_out, double *rmse_out, char *msg,
                             size_t msg_sz)
{
    int nf = 0;
    for (size_t i = 0; i < (size_t)desc->n_cams * 12u; i++)
        if (!isfinite(poses_out[i])) { nf = 1; break; }
    for (size_t i = 0; !nf && i < (size_t)desc->n_pts * 3u; i++)
        if (!isfinite(pts_out[i])) { nf = 1; break; }
    int anchor_ok =
        !nf && (memcmp(poses_out, poses_in,
                       (size_t)desc->n_fixed_cams * 12u * sizeof(float)) == 0);
    double cost_f = INFINITY, rmse_f = INFINITY;
    if (!nf) {
        bm_slam_reproj_desc rd = {
            desc->n_cams, desc->n_pts, desc->n_obs, desc->intr,
            desc->loss, desc->huber_delta, desc->min_depth, 0u
        };
        ref_reproj_f64_parallel(&rd, poses_out, pts_out, oc, op, uv,
                                NULL, NULL, NULL, NULL, &cost_f, &rmse_f);
    }
    if (cost_out) *cost_out = cost_f;
    if (rmse_out) *rmse_out = rmse_f;
    int pass = (!nf && anchor_ok && isfinite(cost_f) &&
                cost_f < cost_init * 0.25 && rmse_f < 5.0);
    snprintf(msg, msg_sz, "cost=%.3e/%.3e rmse=%.3fpx anc=%d",
             cost_f, cost_init, rmse_f, anchor_ok);
    return pass;
}

static int check_pgo_solution(const bm_slam_pgo_desc *desc,
                              const float *poses_in, const float *poses_out,
                              const uint32_t *ei, const uint32_t *ej,
                              const float *em, const float *einf,
                              double cost_init, double *cost_out, char *msg,
                              size_t msg_sz)
{
    int nf = 0;
    double max_orth = 0.0;
    for (uint32_t i = 0; i < desc->n_poses && !nf; i++) {
        const float *T = poses_out + (size_t)i * 12u;
        for (int k = 0; k < 12; k++) if (!isfinite(T[k])) { nf = 1; break; }
        if (nf) break;
        for (int r = 0; r < 3; r++)
            for (int c = 0; c < 3; c++) {
                double s = (double)T[r]*T[c] + (double)T[3+r]*T[3+c] + (double)T[6+r]*T[6+c];
                double e = fabs(s - (r == c ? 1.0 : 0.0));
                if (e > max_orth) max_orth = e;
            }
    }
    int anchor_ok =
        !nf && (memcmp(poses_out, poses_in,
                       (size_t)desc->n_fixed_poses * 12u * sizeof(float)) == 0);
    double cost_f = nf ? INFINITY
                       : ref_pgo_cost_f64_parallel(desc, poses_out, ei, ej, em, einf);
    if (cost_out) *cost_out = cost_f;
    int pass = (!nf && anchor_ok && max_orth < 1e-4 && isfinite(cost_f) &&
                cost_f < cost_init * 0.25);
    snprintf(msg, msg_sz, "cost=%.3e/%.3e orth=%.1e anc=%d",
             cost_f, cost_init, max_orth, anchor_ok);
    return pass;
}

bm_status vs_slam_prepare(const vs_request *request, vs_pair *pair,
                          char *message, size_t message_size)
{
    memset(pair, 0, sizeof *pair);
    slamvs_kind kind;
    if (!parse_slam_kind(request->name, &kind)) {
        snprintf(message, message_size, "unknown slam case: %s", request->name);
        return BM_ERR_ARG;
    }
    const int want_dims =
        (kind == SVS_GPU_REPROJ || kind == SVS_HETERO_REPROJ) ? 1
        : (kind == SVS_HETERO_IMU || kind == SVS_GPU_PGO)     ? 2
                                                              : 3;
    if (request->dim_count != want_dims) {
        snprintf(message, message_size, "%s expects %d dimension(s)",
                 request->name, want_dims);
        return BM_ERR_ARG;
    }
    bm_status st_m = svs_open_metal(message, message_size);
    if (st_m != BM_OK) return st_m;

    slamvs_state *st = (slamvs_state *)calloc(1u, sizeof(slamvs_state));
    if (!st) {
        snprintf(message, message_size, "out of memory allocating slam state");
        return BM_ERR_MEMORY;
    }
    st->kind = kind;

    const bm_slam_mode mode =
        (kind == SVS_HETERO_IMU || kind == SVS_HETERO_REPROJ ||
         kind == SVS_HETERO_BA)
            ? BM_SLAM_HETERO
            : BM_SLAM_GPU;
    bm_status cs = bm_gpu_slam_create((__bridge void *)g_svs_dev,
                                      (__bridge void *)g_svs_q, mode,
                                      &st->ours_ctx, message, message_size);
    if (cs != BM_OK) { slamvs_release(st); return cs; }

    slamvs_cand cands[SLAMVS_MAX_CANDS];
    int ncands = 0;
    double ref_cost_init = 0.0;
    double *ref_a = NULL, *ref_b = NULL, *ref_c = NULL, *ref_d = NULL, *ref_e = NULL;

    // -----------------------------------------------------------------------
    // Case Setup per Kind (strict <= 6 GiB RAM budget)
    // -----------------------------------------------------------------------
    if (kind == SVS_HETERO_IMU) {
        uint64_t B = request->dims[0], N = request->dims[1];
        if (B < 1 || N < 1 || B * N > (1ull << 24)) {
            snprintf(message, message_size, "IMU dimensions out of range");
            slamvs_release(st); return BM_ERR_RANGE;
        }
        uint64_t est = B * N * 96ull + B * 2400ull;
        if (est > SLAMVS_MAX_RAM_BYTES) {
            snprintf(message, message_size, "IMU problem exceeds 6 GiB budget");
            slamvs_release(st); return BM_ERR_RANGE;
        }
        st->imu_d = (bm_slam_imu_desc){(uint32_t)B, (uint32_t)N, 0.005f, 0.015f, 0.08f, 0u};
        size_t s_ga = (size_t)B * (size_t)N * 12u;
        st->b_g = alloc_shared(s_ga); st->b_a = alloc_shared(s_ga);
        st->b_bg = alloc_shared((size_t)B * 12u); st->b_ba = alloc_shared((size_t)B * 12u);
        st->b_dr = alloc_shared((size_t)B * 36u); st->b_dv = alloc_shared((size_t)B * 12u);
        st->b_dp = alloc_shared((size_t)B * 12u);
        st->b_cov = alloc_shared((size_t)B * 81u * 4u);
        st->b_jac = alloc_shared((size_t)B * 45u * 4u);
        st->h_g = (float *)malloc(s_ga); st->h_a = (float *)malloc(s_ga);
        st->h_bg = (float *)malloc((size_t)B * 12u); st->h_ba = (float *)malloc((size_t)B * 12u);
        st->h_dr = (float *)malloc((size_t)B * 36u); st->h_dv = (float *)malloc((size_t)B * 12u);
        st->h_dp = (float *)malloc((size_t)B * 12u);
        st->h_cov = (float *)malloc((size_t)B * 81u * 4u);
        st->h_jac = (float *)malloc((size_t)B * 45u * 4u);
        ref_a = (double *)malloc((size_t)B * 9u * sizeof(double));
        ref_b = (double *)malloc((size_t)B * 3u * sizeof(double));
        ref_c = (double *)malloc((size_t)B * 3u * sizeof(double));
        ref_d = (double *)malloc((size_t)B * 81u * sizeof(double));
        ref_e = (double *)malloc((size_t)B * 45u * sizeof(double));
        if (!st->b_g || !st->b_a || !st->b_bg || !st->b_ba || !st->b_dr ||
            !st->b_dv || !st->b_dp || !st->b_cov || !st->b_jac || !st->h_g ||
            !st->h_a || !st->h_bg || !st->h_ba || !st->h_dr || !st->h_dv ||
            !st->h_dp || !st->h_cov || !st->h_jac || !ref_a || !ref_b ||
            !ref_c || !ref_d || !ref_e) {
            free(ref_a); free(ref_b); free(ref_c); free(ref_d); free(ref_e);
            snprintf(message, message_size, "OOM allocating IMU buffers");
            slamvs_release(st); return BM_ERR_MEMORY;
        }
        uint64_t rng = 0x51A301ull ^ (B << 12) ^ N;
        for (size_t i = 0; i < (size_t)B * (size_t)N * 3u; i++) {
            st->h_g[i] = (float)rng_sym(&rng, 1.2);
            st->h_a[i] = (float)rng_sym(&rng, 8.0);
        }
        for (size_t i = 0; i < (size_t)B * 3u; i++) {
            st->h_bg[i] = (float)rng_sym(&rng, 0.03);
            st->h_ba[i] = (float)rng_sym(&rng, 0.15);
        }
        memcpy(st->b_g.contents, st->h_g, s_ga);
        memcpy(st->b_a.contents, st->h_a, s_ga);
        memcpy(st->b_bg.contents, st->h_bg, (size_t)B * 12u);
        memcpy(st->b_ba.contents, st->h_ba, (size_t)B * 12u);
        ref_imu_f64_parallel(&st->imu_d, st->h_g, st->h_a, st->h_bg, st->h_ba,
                             ref_a, ref_b, ref_c, ref_d, ref_e);
        cands[ncands++] = SC_GCD_10C;
        if (B <= 32768ull && N <= 200ull &&
            mpsg_imu_build(&st->mpsg_imu, &st->imu_d, st->h_g, st->h_a,
                           st->h_bg, st->h_ba)) {
            st->has_mpsg_imu = 1;
            cands[ncands++] = SC_MPSG_L1;
            cands[ncands++] = SC_MPSG_L0;
            cands[ncands++] = SC_MPSG_EX_L1;
            cands[ncands++] = SC_MPSG_EX_L0;
        }
        pair->bytes = (double)B * ((double)N * 24.0 + 588.0);
        pair->flops = (double)B * (double)N * 950.0;
    } else if (kind == SVS_GPU_REPROJ || kind == SVS_HETERO_REPROJ) {
        uint64_t no = request->dims[0];
        if (no < 1 || no > (1ull << 24)) {
            snprintf(message, message_size, "Reproj n_obs out of range");
            slamvs_release(st); return BM_ERR_RANGE;
        }
        uint32_t nc = (uint32_t)(no / 512ull);
        if (nc < 32u) nc = 32u;
        if (nc > 2048u) nc = 2048u;
        uint32_t np = (uint32_t)(no / 6ull);
        if (np < 256u) np = 256u;
        uint64_t est = no * 360ull;
        if (est > SLAMVS_MAX_RAM_BYTES) {
            snprintf(message, message_size, "Reproj problem exceeds 6 GiB budget");
            slamvs_release(st); return BM_ERR_RANGE;
        }
        bm_slam_intrinsics intr = {620.0f, 625.0f, 320.0f, 240.0f, -0.11f, 0.03f, 0.0015f, -0.001f};
        st->reproj_d = (bm_slam_reproj_desc){
            nc, np, (uint32_t)no, intr, BM_SLAM_LOSS_HUBER, 1.5f, 0.05f, 0u
        };
        st->b_poses = alloc_shared((size_t)nc * 48u);
        st->b_pts = alloc_shared((size_t)np * 12u);
        st->b_oc = alloc_shared((size_t)no * 4u);
        st->b_op = alloc_shared((size_t)no * 4u);
        st->b_uv = alloc_shared((size_t)no * 8u);
        st->b_res = alloc_shared((size_t)no * 8u);
        st->b_jc = alloc_shared((size_t)no * 48u);
        st->b_jp = alloc_shared((size_t)no * 24u);
        st->b_w = alloc_shared((size_t)no * 4u);
        st->h_poses = (float *)malloc((size_t)nc * 48u);
        st->h_pts = (float *)malloc((size_t)np * 12u);
        st->h_oc = (uint32_t *)malloc((size_t)no * 4u);
        st->h_op = (uint32_t *)malloc((size_t)no * 4u);
        st->h_uv = (float *)malloc((size_t)no * 8u);
        st->h_res = (float *)malloc((size_t)no * 8u);
        st->h_jc = (float *)malloc((size_t)no * 48u);
        st->h_jp = (float *)malloc((size_t)no * 24u);
        st->h_w = (float *)malloc((size_t)no * 4u);
        ref_a = (double *)malloc((size_t)no * 2u * sizeof(double));
        ref_b = (double *)malloc((size_t)no * 12u * sizeof(double));
        ref_c = (double *)malloc((size_t)no * 6u * sizeof(double));
        ref_d = (double *)malloc((size_t)no * sizeof(double));
        if (!st->b_poses || !st->b_pts || !st->b_oc || !st->b_op || !st->b_uv ||
            !st->b_res || !st->b_jc || !st->b_jp || !st->b_w || !st->h_poses ||
            !st->h_pts || !st->h_oc || !st->h_op || !st->h_uv || !st->h_res ||
            !st->h_jc || !st->h_jp || !st->h_w || !ref_a || !ref_b || !ref_c || !ref_d) {
            free(ref_a); free(ref_b); free(ref_c); free(ref_d);
            snprintf(message, message_size, "OOM allocating Reproj buffers");
            slamvs_release(st); return BM_ERR_MEMORY;
        }
        if (!gen_multiview_scene(nc, 2u, np, (uint32_t)no, intr, st->h_poses,
                                 st->h_pts, st->h_oc, st->h_op, st->h_uv,
                                 0x51A302ull ^ no)) {
            free(ref_a); free(ref_b); free(ref_c); free(ref_d);
            snprintf(message, message_size, "OOM generating Reproj scene");
            slamvs_release(st); return BM_ERR_MEMORY;
        }
        memcpy(st->b_poses.contents, st->h_poses, (size_t)nc * 48u);
        memcpy(st->b_pts.contents, st->h_pts, (size_t)np * 12u);
        memcpy(st->b_oc.contents, st->h_oc, (size_t)no * 4u);
        memcpy(st->b_op.contents, st->h_op, (size_t)no * 4u);
        memcpy(st->b_uv.contents, st->h_uv, (size_t)no * 8u);
        ref_reproj_f64_parallel(&st->reproj_d, st->h_poses, st->h_pts, st->h_oc,
                                st->h_op, st->h_uv, ref_a, ref_b, ref_c, ref_d,
                                NULL, NULL);
        cands[ncands++] = SC_GCD_10C;
        if (mpsg_reproj_build(&st->mpsg_reproj, &st->reproj_d, st->h_poses,
                              st->h_pts, st->h_oc, st->h_op, st->h_uv)) {
            st->has_mpsg_reproj = 1;
            cands[ncands++] = SC_MPSG_L1;
            cands[ncands++] = SC_MPSG_L0;
            cands[ncands++] = SC_MPSG_EX_L1;
            cands[ncands++] = SC_MPSG_EX_L0;
        }
        pair->bytes = (double)no * 112.0 + (double)nc * 48.0 + (double)np * 12.0;
        pair->flops = (double)no * 130.0;
    } else if (kind == SVS_GPU_BA || kind == SVS_HETERO_BA) {
        uint64_t nc = request->dims[0], np = request->dims[1], no = request->dims[2];
        if (nc < 4 || np < 16 || no < np || nc > 16384 || np > (1ull << 22) || no > (1ull << 24)) {
            snprintf(message, message_size, "BA dimensions out of range");
            slamvs_release(st); return BM_ERR_RANGE;
        }
        uint64_t est = no * 180ull + np * 120ull + nc * 2000ull +
                       (nc <= 1024 ? (nc * 6ull) * (nc * 6ull) * 4ull : 0ull);
        if (est > SLAMVS_MAX_RAM_BYTES) {
            snprintf(message, message_size, "BA problem exceeds 6 GiB budget");
            slamvs_release(st); return BM_ERR_RANGE;
        }
        bm_slam_intrinsics intr = {620.0f, 625.0f, 320.0f, 240.0f, -0.10f, 0.025f, 0.001f, -0.001f};
        st->ba_d = (bm_slam_ba_desc){
            (uint32_t)nc, (uint32_t)np, (uint32_t)no, 2u, intr,
            BM_SLAM_LOSS_HUBER, 2.0f, 0.05f, 5u, 20u, 1e-3f, 1e-7f, 1e7f,
            1e-3f, 1e-6f, 1e-6f, BM_SLAM_BA_FIXED_ITERS
        };
        st->b_poses = alloc_shared((size_t)nc * 48u);
        st->b_pts = alloc_shared((size_t)np * 12u);
        st->b_oc = alloc_shared((size_t)no * 4u);
        st->b_op = alloc_shared((size_t)no * 4u);
        st->b_uv = alloc_shared((size_t)no * 8u);
        st->b_pout = alloc_shared((size_t)nc * 48u);
        st->b_xout = alloc_shared((size_t)np * 12u);
        st->h_poses = (float *)malloc((size_t)nc * 48u);
        st->h_pts = (float *)malloc((size_t)np * 12u);
        st->h_oc = (uint32_t *)malloc((size_t)no * 4u);
        st->h_op = (uint32_t *)malloc((size_t)no * 4u);
        st->h_uv = (float *)malloc((size_t)no * 8u);
        st->h_pout = (float *)malloc((size_t)nc * 48u);
        st->h_xout = (float *)malloc((size_t)np * 12u);
        if (!st->b_poses || !st->b_pts || !st->b_oc || !st->b_op || !st->b_uv ||
            !st->b_pout || !st->b_xout || !st->h_poses || !st->h_pts ||
            !st->h_oc || !st->h_op || !st->h_uv || !st->h_pout || !st->h_xout) {
            snprintf(message, message_size, "OOM allocating BA buffers");
            slamvs_release(st); return BM_ERR_MEMORY;
        }
        if (!gen_multiview_scene((uint32_t)nc, 2u, (uint32_t)np, (uint32_t)no,
                                 intr, st->h_poses, st->h_pts, st->h_oc,
                                 st->h_op, st->h_uv, 0x51A303ull ^ no)) {
            snprintf(message, message_size, "OOM generating BA scene");
            slamvs_release(st); return BM_ERR_MEMORY;
        }
        memcpy(st->b_poses.contents, st->h_poses, (size_t)nc * 48u);
        memcpy(st->b_pts.contents, st->h_pts, (size_t)np * 12u);
        memcpy(st->b_oc.contents, st->h_oc, (size_t)no * 4u);
        memcpy(st->b_op.contents, st->h_op, (size_t)no * 4u);
        memcpy(st->b_uv.contents, st->h_uv, (size_t)no * 8u);
        bm_slam_reproj_desc rd_init = {
            (uint32_t)nc, (uint32_t)np, (uint32_t)no, intr,
            BM_SLAM_LOSS_HUBER, 2.0f, 0.05f, 0u
        };
        ref_reproj_f64_parallel(&rd_init, st->h_poses, st->h_pts, st->h_oc,
                                st->h_op, st->h_uv, NULL, NULL, NULL, NULL,
                                &ref_cost_init, NULL);
        int allow_dense = (nc <= 1024ull);
        if (!ba_base_init(&st->ba_base, &st->ba_d, st->h_oc, st->h_op,
                          st->h_uv, allow_dense)) {
            snprintf(message, message_size, "OOM allocating BA baseline");
            slamvs_release(st); return BM_ERR_MEMORY;
        }
        st->has_ba_base = 1;
        cands[ncands++] = SC_GCD_10C;
        if (st->ba_base.has_dense) cands[ncands++] = SC_ACC_DENSE_SCHUR;
        // Ideal memory bytes: 5 LM iters * (lin + 20 PCG Schur matvecs * 2 passes + backsub/trial)
        pair->bytes = (double)st->ba_d.max_lm_iters *
                      ((double)no * (64.0 + (double)st->ba_d.max_pcg_iters * 64.0));
        pair->flops = (double)st->ba_d.max_lm_iters *
                      ((double)no * (380.0 + (double)st->ba_d.max_pcg_iters * 140.0));
    } else {
        uint64_t np = request->dims[0], ne = request->dims[1];
        if (np < 4 || ne < np || np > (1ull << 20) || ne > (1ull << 22)) {
            snprintf(message, message_size, "PGO dimensions out of range");
            slamvs_release(st); return BM_ERR_RANGE;
        }
        uint64_t est = ne * 1200ull + np * 1200ull;
        if (est > SLAMVS_MAX_RAM_BYTES) {
            snprintf(message, message_size, "PGO problem exceeds 6 GiB budget");
            slamvs_release(st); return BM_ERR_RANGE;
        }
        st->pgo_d = (bm_slam_pgo_desc){
            (uint32_t)np, (uint32_t)ne, 1u, BM_SLAM_LOSS_L2, 1.0f,
            5u, 24u, 1e-3f, 1e-7f, 1e7f, 1e-4f, 1e-7f, 1e-6f,
            BM_SLAM_PGO_FIXED_ITERS
        };
        st->b_poses = alloc_shared((size_t)np * 48u);
        st->b_ei = alloc_shared((size_t)ne * 4u);
        st->b_ej = alloc_shared((size_t)ne * 4u);
        st->b_em = alloc_shared((size_t)ne * 48u);
        st->b_einf = alloc_shared((size_t)ne * 84u);
        st->b_pout = alloc_shared((size_t)np * 48u);
        st->h_poses = (float *)malloc((size_t)np * 48u);
        st->h_ei = (uint32_t *)malloc((size_t)ne * 4u);
        st->h_ej = (uint32_t *)malloc((size_t)ne * 4u);
        st->h_em = (float *)malloc((size_t)ne * 48u);
        st->h_einf = (float *)malloc((size_t)ne * 84u);
        st->h_pout = (float *)malloc((size_t)np * 48u);
        if (!st->b_poses || !st->b_ei || !st->b_ej || !st->b_em || !st->b_einf ||
            !st->b_pout || !st->h_poses || !st->h_ei || !st->h_ej || !st->h_em ||
            !st->h_einf || !st->h_pout) {
            snprintf(message, message_size, "OOM allocating PGO buffers");
            slamvs_release(st); return BM_ERR_MEMORY;
        }
        if (!gen_pgo_graph((uint32_t)np, (uint32_t)ne, 1u, st->h_poses, st->h_ei,
                           st->h_ej, st->h_em, st->h_einf, 0x51A304ull ^ ne)) {
            snprintf(message, message_size, "OOM generating PGO graph");
            slamvs_release(st); return BM_ERR_MEMORY;
        }
        memcpy(st->b_poses.contents, st->h_poses, (size_t)np * 48u);
        memcpy(st->b_ei.contents, st->h_ei, (size_t)ne * 4u);
        memcpy(st->b_ej.contents, st->h_ej, (size_t)ne * 4u);
        memcpy(st->b_em.contents, st->h_em, (size_t)ne * 48u);
        memcpy(st->b_einf.contents, st->h_einf, (size_t)ne * 84u);
        ref_cost_init = ref_pgo_cost_f64_parallel(
            &st->pgo_d, st->h_poses, st->h_ei, st->h_ej, st->h_em, st->h_einf);
        if (!pgo_base_init(&st->pgo_base, &st->pgo_d, st->h_ei, st->h_ej)) {
            snprintf(message, message_size, "OOM allocating PGO baseline");
            slamvs_release(st); return BM_ERR_MEMORY;
        }
        st->has_pgo_base = 1;
        cands[ncands++] = SC_GCD_10C;
        if (st->pgo_base.has_sparse) cands[ncands++] = SC_ACC_SPARSE_CG;
        pair->bytes = (double)st->pgo_d.max_lm_iters *
                      ((double)ne * (460.0 + (double)st->pgo_d.max_pcg_iters * 192.0));
        pair->flops = (double)st->pgo_d.max_lm_iters *
                      ((double)ne * (3200.0 + (double)st->pgo_d.max_pcg_iters * 144.0));
    }

    // -----------------------------------------------------------------------
    // Run & Verify Ours (100%-element pure-double strict && check + --corrupt)
    // -----------------------------------------------------------------------
    bm_status os = run_ours_once(st);
    if (os != BM_OK) {
        free(ref_a); free(ref_b); free(ref_c); free(ref_d); free(ref_e);
        snprintf(message, message_size, "ours failed (%s)", bm_status_str(os));
        slamvs_release(st); return os;
    }
    if (kind == SVS_HETERO_IMU) {
        float *dr = (float *)st->b_dr.contents;
        if (request->corrupt == VS_OURS) dr[0] = NAN;
        int p0=0, p1=0, p2=0, p3=0, p4=0;
        double r0, a0, r1, a1, r2, a2, r3, a3, r4, a4;
        size_t B = st->imu_d.batch;
        check_vec_strict(dr, ref_a, B * 9u, 1e-4, 1e-3, &p0, &r0, &a0);
        check_vec_strict((const float *)st->b_dv.contents, ref_b, B * 3u, 1e-4, 1e-3, &p1, &r1, &a1);
        check_vec_strict((const float *)st->b_dp.contents, ref_c, B * 3u, 1e-4, 1e-3, &p2, &r2, &a2);
        check_vec_strict((const float *)st->b_cov.contents, ref_d, B * 81u, 1e-4, 1e-3, &p3, &r3, &a3);
        check_vec_strict((const float *)st->b_jac.contents, ref_e, B * 45u, 1e-4, 1e-3, &p4, &r4, &a4);
        pair->check_pass[VS_OURS] = p0 && p1 && p2 && p3 && p4;
        snprintf(pair->check[VS_OURS], sizeof pair->check[VS_OURS],
                 "dR=%.2e dv=%.2e cov=%.2e jac=%.2e", r0, r1, r3, r4);
    } else if (kind == SVS_GPU_REPROJ || kind == SVS_HETERO_REPROJ) {
        float *rp = (float *)st->b_res.contents;
        if (request->corrupt == VS_OURS) rp[0] = NAN;
        int p0=0, p1=0, p2=0, p3=0;
        double r0, a0, r1, a1, r2, a2, r3, a3;
        size_t no = st->reproj_d.n_obs;
        check_vec_strict(rp, ref_a, no * 2u, 1e-4, 1e-3, &p0, &r0, &a0);
        check_vec_strict((const float *)st->b_jc.contents, ref_b, no * 12u, 1e-4, 1e-3, &p1, &r1, &a1);
        check_vec_strict((const float *)st->b_jp.contents, ref_c, no * 6u, 1e-4, 1e-3, &p2, &r2, &a2);
        check_vec_strict((const float *)st->b_w.contents, ref_d, no, 1e-4, 1e-3, &p3, &r3, &a3);
        pair->check_pass[VS_OURS] = p0 && p1 && p2 && p3;
        snprintf(pair->check[VS_OURS], sizeof pair->check[VS_OURS],
                 "res=%.2e jc=%.2e jp=%.2e w=%.2e", r0, r1, r2, r3);
    } else if (kind == SVS_GPU_BA || kind == SVS_HETERO_BA) {
        float *po = (float *)st->b_pout.contents;
        if (request->corrupt == VS_OURS) po[0] = NAN;
        double cf = 0.0, rmse = 0.0;
        pair->check_pass[VS_OURS] = check_ba_solution(
            &st->ba_d, st->h_poses, po, (const float *)st->b_xout.contents,
            st->h_oc, st->h_op, st->h_uv, ref_cost_init, &cf, &rmse,
            pair->check[VS_OURS], sizeof pair->check[VS_OURS]);
    } else {
        float *po = (float *)st->b_pout.contents;
        if (request->corrupt == VS_OURS) po[0] = NAN;
        double cf = 0.0;
        pair->check_pass[VS_OURS] = check_pgo_solution(
            &st->pgo_d, st->h_poses, po, st->h_ei, st->h_ej, st->h_em,
            st->h_einf, ref_cost_init, &cf, pair->check[VS_OURS],
            sizeof pair->check[VS_OURS]);
    }

    // -----------------------------------------------------------------------
    // Trial & Verify Every Base Candidate; Select Fastest Passing Baseline
    // -----------------------------------------------------------------------
    double best_shown = INFINITY;
    int best_idx = -1, best_pass = 0;
    char best_chk[160] = "no passing baseline";
    size_t tpos = 0u;
    pair->trials[0] = '\0';

    for (int ci = 0; ci < ncands; ci++) {
        slamvs_cand c = cands[ci];
        bm_status bs = run_base_cand(st, c);
        int c_pass = 0;
        char c_chk[160] = "failed";
        if (bs == BM_OK) {
            if (kind == SVS_HETERO_IMU) {
                int is_m = (c >= SC_MPSG_L1 && c <= SC_MPSG_EX_L0);
                float *dr = is_m ? (float *)st->mpsg_imu.dr_b.contents : st->h_dr;
                float *dv = is_m ? (float *)st->mpsg_imu.dv_b.contents : st->h_dv;
                float *dp = is_m ? (float *)st->mpsg_imu.dp_b.contents : st->h_dp;
                float *cv = is_m ? (float *)st->mpsg_imu.cov_b.contents : st->h_cov;
                float *jc = is_m ? (float *)st->mpsg_imu.jac_b.contents : st->h_jac;
                if (request->corrupt == VS_BASE) dr[0] = NAN;
                int p0=0, p1=0, p2=0, p3=0, p4=0;
                double r0, a0, r1, a1, r2, a2, r3, a3, r4, a4;
                size_t B = st->imu_d.batch;
                check_vec_strict(dr, ref_a, B * 9u, 1e-4, 1e-3, &p0, &r0, &a0);
                check_vec_strict(dv, ref_b, B * 3u, 1e-4, 1e-3, &p1, &r1, &a1);
                check_vec_strict(dp, ref_c, B * 3u, 1e-4, 1e-3, &p2, &r2, &a2);
                check_vec_strict(cv, ref_d, B * 81u, 1e-4, 1e-3, &p3, &r3, &a3);
                check_vec_strict(jc, ref_e, B * 45u, 1e-4, 1e-3, &p4, &r4, &a4);
                c_pass = p0 && p1 && p2 && p3 && p4;
                snprintf(c_chk, sizeof c_chk, "dR=%.2e dv=%.2e cov=%.2e jac=%.2e", r0, r1, r3, r4);
            } else if (kind == SVS_GPU_REPROJ || kind == SVS_HETERO_REPROJ) {
                int is_m = (c >= SC_MPSG_L1 && c <= SC_MPSG_EX_L0);
                float *rp = is_m ? (float *)st->mpsg_reproj.res_b.contents : st->h_res;
                float *jc = is_m ? (float *)st->mpsg_reproj.jc_b.contents : st->h_jc;
                float *jp = is_m ? (float *)st->mpsg_reproj.jp_b.contents : st->h_jp;
                float *wp = is_m ? (float *)st->mpsg_reproj.w_b.contents : st->h_w;
                if (request->corrupt == VS_BASE) rp[0] = NAN;
                int p0=0, p1=0, p2=0, p3=0;
                double r0, a0, r1, a1, r2, a2, r3, a3;
                size_t no = st->reproj_d.n_obs;
                check_vec_strict(rp, ref_a, no * 2u, 1e-4, 1e-3, &p0, &r0, &a0);
                check_vec_strict(jc, ref_b, no * 12u, 1e-4, 1e-3, &p1, &r1, &a1);
                check_vec_strict(jp, ref_c, no * 6u, 1e-4, 1e-3, &p2, &r2, &a2);
                check_vec_strict(wp, ref_d, no, 1e-4, 1e-3, &p3, &r3, &a3);
                c_pass = p0 && p1 && p2 && p3;
                snprintf(c_chk, sizeof c_chk, "res=%.2e jc=%.2e jp=%.2e w=%.2e", r0, r1, r2, r3);
            } else if (kind == SVS_GPU_BA || kind == SVS_HETERO_BA) {
                if (request->corrupt == VS_BASE) st->h_pout[0] = NAN;
                double cf = 0.0, rmse = 0.0;
                c_pass = check_ba_solution(
                    &st->ba_d, st->h_poses, st->h_pout, st->h_xout, st->h_oc,
                    st->h_op, st->h_uv, ref_cost_init, &cf, &rmse, c_chk,
                    sizeof c_chk);
            } else {
                if (request->corrupt == VS_BASE) st->h_pout[0] = NAN;
                double cf = 0.0;
                c_pass = check_pgo_solution(
                    &st->pgo_d, st->h_poses, st->h_pout, st->h_ei, st->h_ej,
                    st->h_em, st->h_einf, ref_cost_init, &cf, c_chk,
                    sizeof c_chk);
            }
        }
        double med_ns = INFINITY;
        if (bs == BM_OK && (c_pass || request->corrupt == VS_BASE)) {
            uint64_t w0 = bm_cpu_now_ns();
            int w_runs = 0;
            while (w_runs < 1 ||
                   (bm_cpu_now_ns() - w0 < SLAMVS_TRIAL_WARM_NS && w_runs < 3)) {
                if (run_base_cand(st, c) != BM_OK) break;
                w_runs++;
            }
            double samples[SLAMVS_TRIAL_SAMPLES];
            int ok_s = 1;
            for (int r = 0; r < SLAMVS_TRIAL_SAMPLES; r++) {
                uint64_t t0 = bm_cpu_now_ns();
                if (run_base_cand(st, c) != BM_OK) { ok_s = 0; break; }
                uint64_t t1 = bm_cpu_now_ns();
                samples[r] = (double)(t1 - t0);
            }
            if (ok_s) {
                qsort(samples, SLAMVS_TRIAL_SAMPLES, sizeof(double), cmp_double);
                med_ns = samples[SLAMVS_TRIAL_SAMPLES / 2];
            }
        }
        const char *cname = svs_cand_name(kind, c);
        if (tpos + 32u < sizeof pair->trials) {
            int nwr = snprintf(pair->trials + tpos, sizeof pair->trials - tpos,
                               "%s%s=%.4g", tpos > 0u ? " " : "", cname,
                               isfinite(med_ns) ? med_ns : INFINITY);
            if (nwr > 0) tpos += (size_t)nwr;
        }
        double sh = isfinite(med_ns) ? shown_4g(med_ns) : INFINITY;
        if ((c_pass && (!best_pass || sh < best_shown)) ||
            (best_idx < 0) ||
            (request->corrupt == VS_BASE && sh < best_shown)) {
            best_shown = sh;
            best_idx = ci;
            best_pass = c_pass;
            snprintf(best_chk, sizeof best_chk, "%s", c_chk);
        }
    }

    free(ref_a); free(ref_b); free(ref_c); free(ref_d); free(ref_e);

    if (best_idx < 0) {
        snprintf(message, message_size, "no baseline candidate succeeded");
        slamvs_release(st);
        return BM_ERR_UNSUPPORTED;
    }
    st->base_cand = cands[best_idx];
    snprintf(pair->base_call, sizeof pair->base_call, "%s",
             svs_cand_name(kind, st->base_cand));
    pair->check_pass[VS_BASE] = best_pass;
    snprintf(pair->check[VS_BASE], sizeof pair->check[VS_BASE], "%s", best_chk);
    pair->calls = 1u;
    pair->state = st;
    pair->sample = slamvs_sample;
    pair->release = slamvs_release;
    return BM_OK;
}
