// SPDX-License-Identifier: Apache-2.0
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <baremetal/slam.h>

static int g_fails = 0;

#define CHECK(cond, ...)                                                       \
    do {                                                                       \
        if (!(cond)) {                                                         \
            fprintf(stderr, "FAIL [%s:%d]: ", __FILE__, __LINE__);             \
            fprintf(stderr, __VA_ARGS__);                                      \
            fprintf(stderr, "\n");                                             \
            g_fails++;                                                         \
        }                                                                      \
    } while (0)

typedef struct rng_state {
    uint64_t s;
} rng_state;

static uint64_t rng_u64(rng_state *r)
{
    uint64_t z = (r->s += 0x9e3779b97f4a7c15ull);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    return z ^ (z >> 31);
}

static double rng_f01(rng_state *r)
{
    return (double)(rng_u64(r) >> 11) * (1.0 / 9007199254740992.0);
}

static double rng_sym(rng_state *r, double mag)
{
    return (2.0 * rng_f01(r) - 1.0) * mag;
}

static double rel_l2_f32_vs_f64(const float *got, const double *ref, size_t n,
                                double *max_abs_out)
{
    double num = 0.0, den = 0.0, ma = 0.0;
    for (size_t i = 0; i < n; i++) {
        if (!isfinite(got[i]) || !isfinite(ref[i])) {
            if (max_abs_out) *max_abs_out = INFINITY;
            return INFINITY;
        }
        double d = (double)got[i] - ref[i];
        double a = fabs(d);
        if (a > ma) ma = a;
        num += d * d;
        den += ref[i] * ref[i];
    }
    if (max_abs_out) *max_abs_out = ma;
    return sqrt(num) / (sqrt(den) + 1e-12);
}

static double rel_l2_f32(const float *a, const float *b, size_t n,
                         double *max_abs_out)
{
    double num = 0.0, den = 0.0, ma = 0.0;
    for (size_t i = 0; i < n; i++) {
        if (!isfinite(a[i]) || !isfinite(b[i])) {
            if (max_abs_out) *max_abs_out = INFINITY;
            return INFINITY;
        }
        double d = (double)a[i] - (double)b[i];
        double ad = fabs(d);
        if (ad > ma) ma = ad;
        num += d * d;
        den += (double)b[i] * (double)b[i];
    }
    if (max_abs_out) *max_abs_out = ma;
    return sqrt(num) / (sqrt(den) + 1e-12);
}

// ===========================================================================
// Pure-double Independent Reference Implementations (Zero Shared Library Code)
// ===========================================================================

static void d_m3_eye(double r[9])
{
    memset(r, 0, 9 * sizeof(double));
    r[0] = r[4] = r[8] = 1.0;
}

static void d_m3_skew(const double w[3], double m[9])
{
    m[0] = 0.0;   m[1] = -w[2]; m[2] = w[1];
    m[3] = w[2];  m[4] = 0.0;   m[5] = -w[0];
    m[6] = -w[1]; m[7] = w[0];  m[8] = 0.0;
}

static void d_m3_mul(const double a[9], const double b[9], double c[9])
{
    double t[9];
    for (int r = 0; r < 3; r++) {
        for (int k = 0; k < 3; k++) {
            t[r * 3 + k] = a[r * 3 + 0] * b[0 * 3 + k] +
                           a[r * 3 + 1] * b[1 * 3 + k] +
                           a[r * 3 + 2] * b[2 * 3 + k];
        }
    }
    memcpy(c, t, sizeof t);
}

static void d_m3_mv(const double a[9], const double v[3], double o[3])
{
    double x = a[0] * v[0] + a[1] * v[1] + a[2] * v[2];
    double y = a[3] * v[0] + a[4] * v[1] + a[5] * v[2];
    double z = a[6] * v[0] + a[7] * v[1] + a[8] * v[2];
    o[0] = x; o[1] = y; o[2] = z;
}

static void d_m3_t(const double a[9], double t[9])
{
    for (int r = 0; r < 3; r++)
        for (int c = 0; c < 3; c++) t[c * 3 + r] = a[r * 3 + c];
}

static void d_so3_exp(const double w[3], double r[9])
{
    double th2 = w[0] * w[0] + w[1] * w[1] + w[2] * w[2];
    double a, b;
    if (th2 < 1e-10) {
        a = 1.0 - th2 / 6.0 + th2 * th2 / 120.0;
        b = 0.5 - th2 / 24.0 + th2 * th2 / 720.0;
    } else {
        double th = sqrt(th2);
        a = sin(th) / th;
        b = (1.0 - cos(th)) / th2;
    }
    double wx[9], wx2[9];
    d_m3_skew(w, wx);
    d_m3_mul(wx, wx, wx2);
    for (int i = 0; i < 9; i++) {
        r[i] = ((i % 4 == 0) ? 1.0 : 0.0) + a * wx[i] + b * wx2[i];
    }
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
    double d0 = 0.5 * (r[0] + 1.0);
    double d1 = 0.5 * (r[4] + 1.0);
    double d2 = 0.5 * (r[8] + 1.0);
    double ax[3] = {0.0, 0.0, 0.0};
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
    if (n > 0.0) {
        ax[0] /= n; ax[1] /= n; ax[2] /= n;
    }
    w[0] = th * ax[0]; w[1] = th * ax[1]; w[2] = th * ax[2];
}

static void d_so3_jr(const double w[3], double jr[9])
{
    double th2 = w[0] * w[0] + w[1] * w[1] + w[2] * w[2];
    double a, b;
    if (th2 < 1e-10) {
        a = 0.5 - th2 / 24.0 + th2 * th2 / 720.0;
        b = 1.0 / 6.0 - th2 / 120.0 + th2 * th2 / 5040.0;
    } else {
        double th = sqrt(th2);
        a = (1.0 - cos(th)) / th2;
        b = (th - sin(th)) / (th2 * th);
    }
    double wx[9], wx2[9];
    d_m3_skew(w, wx);
    d_m3_mul(wx, wx, wx2);
    for (int i = 0; i < 9; i++) {
        jr[i] = ((i % 4 == 0) ? 1.0 : 0.0) - a * wx[i] + b * wx2[i];
    }
}

static void d_so3_jr_inv(const double w[3], double jri[9])
{
    double th2 = w[0] * w[0] + w[1] * w[1] + w[2] * w[2];
    double c;
    if (th2 < 1e-10) {
        c = 1.0 / 12.0 + th2 / 720.0;
    } else {
        double th = sqrt(th2);
        double ht = 0.5 * th;
        double st = sin(ht);
        c = (fabs(st) < 1e-12)
                ? (1.0 / th2)
                : (1.0 / th2 - (1.0 + cos(th)) / (2.0 * th * sin(th)));
    }
    double wx[9], wx2[9];
    d_m3_skew(w, wx);
    d_m3_mul(wx, wx, wx2);
    for (int i = 0; i < 9; i++) {
        jri[i] = ((i % 4 == 0) ? 1.0 : 0.0) + 0.5 * wx[i] + c * wx2[i];
    }
}

static void d_se3_exp(const double xi[6], double t[12])
{
    double phi[3] = {xi[0], xi[1], xi[2]};
    double rho[3] = {xi[3], xi[4], xi[5]};
    double nphi[3] = {-phi[0], -phi[1], -phi[2]};
    double jl[9];
    d_so3_exp(phi, t);
    d_so3_jr(nphi, jl);
    d_m3_mv(jl, rho, t + 9);
}

static void d_se3_log(const double t[12], double xi[6])
{
    double phi[3], nphi[3], jli[9];
    d_so3_log(t, phi);
    nphi[0] = -phi[0]; nphi[1] = -phi[1]; nphi[2] = -phi[2];
    d_so3_jr_inv(nphi, jli);
    xi[0] = phi[0]; xi[1] = phi[1]; xi[2] = phi[2];
    d_m3_mv(jli, t + 9, xi + 3);
}

static void d_se3_compose(const double a[12], const double b[12], double o[12])
{
    double r[9], tr[3];
    d_m3_mul(a, b, r);
    d_m3_mv(a, b + 9, tr);
    memcpy(o, r, sizeof r);
    o[9] = tr[0] + a[9];
    o[10] = tr[1] + a[10];
    o[11] = tr[2] + a[11];
}

static void d_se3_inv(const double a[12], double o[12])
{
    double rt[9], ti[3];
    d_m3_t(a, rt);
    d_m3_mv(rt, a + 9, ti);
    memcpy(o, rt, sizeof rt);
    o[9] = -ti[0]; o[10] = -ti[1]; o[11] = -ti[2];
}

static void d_se3_ql(const double phi[3], const double rho[3], double q[9])
{
    double px[9], rx[9], px2[9], pr[9], rp[9], prp[9], p2r[9], rp2[9], prp2[9],
        p2rp[9];
    d_m3_skew(phi, px); d_m3_skew(rho, rx);
    d_m3_mul(px, px, px2); d_m3_mul(px, rx, pr); d_m3_mul(rx, px, rp);
    d_m3_mul(pr, px, prp); d_m3_mul(px2, rx, p2r); d_m3_mul(rx, px2, rp2);
    d_m3_mul(pr, px2, prp2); d_m3_mul(p2r, px, p2rp);
    double th2 = phi[0] * phi[0] + phi[1] * phi[1] + phi[2] * phi[2];
    double c1, c2, c3;
    if (th2 < 1e-6) {
        double th4 = th2 * th2;
        c1 = 1.0 / 6.0 - th2 / 120.0 + th4 / 5040.0;
        c2 = 1.0 / 24.0 - th2 / 720.0 + th4 / 40320.0;
        c3 = 1.0 / 120.0 - th2 / 2520.0 + th4 / 120960.0;
    } else {
        double th = sqrt(th2);
        double st = sin(th), ct = cos(th);
        double t3 = th2 * th, t4 = th2 * th2, t5 = t4 * th;
        c1 = (th - st) / t3;
        c2 = (th2 + 2.0 * ct - 2.0) / (2.0 * t4);
        c3 = (2.0 * th - 3.0 * st + th * ct) / (2.0 * t5);
    }
    for (int i = 0; i < 9; i++) {
        q[i] = 0.5 * rx[i] + c1 * (pr[i] + rp[i] + prp[i]) +
               c2 * (p2r[i] + rp2[i] - 3.0 * prp[i]) +
               c3 * (prp2[i] + p2rp[i]);
    }
}

static void d_se3_jr_inv(const double xi[6], double out[36])
{
    double phi[3] = {xi[0], xi[1], xi[2]};
    double nphi[3] = {-xi[0], -xi[1], -xi[2]};
    double nrho[3] = {-xi[3], -xi[4], -xi[5]};
    double jri[9], qr[9], tmp[9], ll[9];
    d_so3_jr_inv(phi, jri);
    d_se3_ql(nphi, nrho, qr);
    d_m3_mul(jri, qr, tmp);
    d_m3_mul(tmp, jri, ll);
    memset(out, 0, 36 * sizeof(double));
    for (int r = 0; r < 3; r++) {
        for (int c = 0; c < 3; c++) {
            out[r * 6 + c] = jri[r * 3 + c];
            out[(r + 3) * 6 + c] = -ll[r * 3 + c];
            out[(r + 3) * 6 + (c + 3)] = jri[r * 3 + c];
        }
    }
}

static inline void d_eval_loss(bm_slam_loss loss, double delta, double s,
                               double *rho, double *w)
{
    if (loss == BM_SLAM_LOSS_L2) {
        *rho = s; *w = 1.0;
    } else if (loss == BM_SLAM_LOSS_HUBER) {
        double d2 = delta * delta;
        if (s <= d2) {
            *rho = s; *w = 1.0;
        } else {
            double r = sqrt(s);
            *rho = 2.0 * delta * r - d2;
            *w = sqrt(delta / r);
        }
    } else {
        double d2 = delta * delta;
        double u = s / d2;
        *rho = d2 * log1p(u);
        *w = 1.0 / sqrt(1.0 + u);
    }
}

// Pure-double Pillar 1 Reference: Forster On-Manifold IMU Preintegration
static void ref_imu_preint_f64(
    const bm_slam_imu_desc *desc, const float *gyro, const float *accel,
    const float *dt_arr, const float *bias_g, const float *bias_a,
    double *dr_out, double *dv_out, double *dp_out, double *cov_out,
    double *jac_out)
{
    const uint32_t B = desc->batch, N = desc->n_samples;
    const double sg2 = (double)desc->sigma_g * (double)desc->sigma_g;
    const double sa2 = (double)desc->sigma_a * (double)desc->sigma_a;
    for (uint32_t b = 0; b < B; b++) {
        double dr[9], dv[3] = {0, 0, 0}, dp[3] = {0, 0, 0};
        d_m3_eye(dr);
        double bg[3] = {0, 0, 0}, ba[3] = {0, 0, 0};
        if (bias_g) {
            bg[0] = bias_g[b * 3 + 0];
            bg[1] = bias_g[b * 3 + 1];
            bg[2] = bias_g[b * 3 + 2];
        }
        if (bias_a) {
            ba[0] = bias_a[b * 3 + 0];
            ba[1] = bias_a[b * 3 + 1];
            ba[2] = bias_a[b * 3 + 2];
        }
        double P[81]; memset(P, 0, sizeof P);
        double jrg[9], jvg[9], jva[9], jpg[9], jpa[9];
        memset(jrg, 0, sizeof jrg); memset(jvg, 0, sizeof jvg);
        memset(jva, 0, sizeof jva); memset(jpg, 0, sizeof jpg);
        memset(jpa, 0, sizeof jpa);

        for (uint32_t k = 0; k < N; k++) {
            size_t si = ((size_t)b * N + k) * 3u;
            double dt = dt_arr ? (double)dt_arr[(size_t)b * N + k]
                               : (double)desc->dt;
            double w[3] = {(double)gyro[si + 0] - bg[0],
                           (double)gyro[si + 1] - bg[1],
                           (double)gyro[si + 2] - bg[2]};
            double a[3] = {(double)accel[si + 0] - ba[0],
                           (double)accel[si + 1] - ba[1],
                           (double)accel[si + 2] - ba[2]};
            double phi[3] = {w[0] * dt, w[1] * dt, w[2] * dt};
            double dR[9], dRt[9], jr[9];
            d_so3_exp(phi, dR);
            d_m3_t(dR, dRt);
            d_so3_jr(phi, jr);

            if (cov_out) {
                double ax[9], rax[9];
                d_m3_skew(a, ax);
                d_m3_mul(dr, ax, rax);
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
                for (int r = 0; r < 9; r++) {
                    for (int c = 0; c < 9; c++) {
                        double s = 0.0;
                        for (int m = 0; m < 9; m++) s += A[r * 9 + m] * P[m * 9 + c];
                        AP[r * 9 + c] = s;
                    }
                }
                for (int r = 0; r < 9; r++) {
                    for (int c = 0; c < 9; c++) {
                        double s = 0.0;
                        for (int m = 0; m < 9; m++) s += AP[r * 9 + m] * A[c * 9 + m];
                        Pn[r * 9 + c] = s;
                    }
                }
                double ng = sg2 * dt;
                double na = sa2 * dt;
                double drt[9]; d_m3_t(dr, drt);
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
            }
            if (jac_out) {
                double ax[9], rax[9], rax_jrg[9];
                d_m3_skew(a, ax);
                d_m3_mul(dr, ax, rax);
                d_m3_mul(rax, jrg, rax_jrg);
                double hd = 0.5 * dt * dt;
                for (int i = 0; i < 9; i++) {
                    jpg[i] += jvg[i] * dt - hd * rax_jrg[i];
                    jpa[i] += jva[i] * dt - hd * dr[i];
                    jvg[i] -= dt * rax_jrg[i];
                    jva[i] -= dt * dr[i];
                }
                double dj[9];
                d_m3_mul(dRt, jrg, dj);
                for (int i = 0; i < 9; i++) jrg[i] = dj[i] - jr[i] * dt;
            }
            double ra[3];
            d_m3_mv(dr, a, ra);
            double hd = 0.5 * dt * dt;
            for (int i = 0; i < 3; i++) {
                dp[i] += dv[i] * dt + hd * ra[i];
                dv[i] += ra[i] * dt;
            }
            double drn[9];
            d_m3_mul(dr, dR, drn);
            memcpy(dr, drn, sizeof dr);
        }
        memcpy(dr_out + (size_t)b * 9u, dr, 9 * sizeof(double));
        memcpy(dv_out + (size_t)b * 3u, dv, 3 * sizeof(double));
        memcpy(dp_out + (size_t)b * 3u, dp, 3 * sizeof(double));
        if (cov_out) memcpy(cov_out + (size_t)b * 81u, P, 81 * sizeof(double));
        if (jac_out) {
            double *jo = jac_out + (size_t)b * 45u;
            memcpy(jo + 0, jrg, 9 * sizeof(double));
            memcpy(jo + 9, jvg, 9 * sizeof(double));
            memcpy(jo + 18, jva, 9 * sizeof(double));
            memcpy(jo + 27, jpg, 9 * sizeof(double));
            memcpy(jo + 36, jpa, 9 * sizeof(double));
        }
    }
}

// Pure-double Pillar 2 Reference: Brown-Conrady Reprojection + IRLS + Jacobians
static void ref_reproj_jac_f64(
    const bm_slam_reproj_desc *desc, const float *poses, const float *points,
    const uint32_t *obs_cam, const uint32_t *obs_pt, const float *obs_uv,
    double *res_out, double *jc_out, double *jp_out, double *w_out,
    double *cost_out, double *rmse_out)
{
    double fx = desc->intr.fx, fy = desc->intr.fy;
    double cx = desc->intr.cx, cy = desc->intr.cy;
    double k1 = desc->intr.k1, k2 = desc->intr.k2;
    double p1 = desc->intr.p1, p2 = desc->intr.p2;
    double cost = 0.0, sq = 0.0;
    for (uint32_t k = 0; k < desc->n_obs; k++) {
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
        double eu = fx * xd + cx - (double)obs_uv[2u * k];
        double ev = fy * yd + cy - (double)obs_uv[2u * k + 1u];
        double s = eu * eu + ev * ev;
        double rho, w;
        d_eval_loss(desc->loss, (double)desc->huber_delta, s, &rho, &w);
        cost += 0.5 * rho;
        sq += s;
        res_out[2u * k] = w * eu;
        res_out[2u * k + 1u] = w * ev;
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
    if (cost_out) *cost_out = cost;
    if (rmse_out) *rmse_out = sqrt(sq / (double)desc->n_obs);
}

// Pure-double explicitly assembled dense Schur complement S = U_d - W V_d^{-1} W^T
static void ref_dense_schur_matvec_f64(
    const bm_slam_ba_desc *desc, const float *poses, const float *points,
    const uint32_t *obs_cam, const uint32_t *obs_pt, const float *obs_uv,
    float lambda, const float *x_in, double *y_out)
{
    const uint32_t nc = desc->n_cams, np = desc->n_pts, no = desc->n_obs;
    const uint32_t nf = desc->n_fixed_cams;
    const size_t n6 = (size_t)nc * 6u;
    double *S = (double *)calloc(n6 * n6, sizeof(double));
    double *V = (double *)calloc((size_t)np * 9u, sizeof(double));
    double *W = (double *)calloc(n6 * (size_t)np * 3u, sizeof(double));
    double fx = desc->intr.fx, fy = desc->intr.fy;
    double cx = desc->intr.cx, cy = desc->intr.cy;
    double k1 = desc->intr.k1, k2 = desc->intr.k2;
    double p1 = desc->intr.p1, p2 = desc->intr.p2;

    for (uint32_t k = 0; k < no; k++) {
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
        double eu = fx * xd + cx - (double)obs_uv[2u * k];
        double ev = fy * yd + cy - (double)obs_uv[2u * k + 1u];
        double rho, w;
        d_eval_loss(desc->loss, (double)desc->huber_delta, eu * eu + ev * ev, &rho, &w);
        double dr = k1 + 2.0 * k2 * r2;
        double d00 = rad + 2.0 * x2 * dr + 2.0 * p1 * y + 6.0 * p2 * x;
        double d01 = 2.0 * xy * dr + 2.0 * p1 * x + 2.0 * p2 * y;
        double d11 = rad + 2.0 * y2 * dr + 6.0 * p1 * y + 2.0 * p2 * x;
        double j00 = w * fx * iz * d00, j01 = w * fx * iz * d01;
        double j02 = -(j00 * x + j01 * y);
        double j10 = w * fy * iz * d01, j11 = w * fy * iz * d11;
        double j12 = -(j10 * x + j11 * y);
        double A[2][6] = {
            {-j01 * Z + j02 * Y, j00 * Z - j02 * X, -j00 * Y + j01 * X, j00, j01, j02},
            {-j11 * Z + j12 * Y, j10 * Z - j12 * X, -j10 * Y + j11 * X, j10, j11, j12},
        };
        double B[2][3] = {
            {j00 * T[0] + j01 * T[3] + j02 * T[6],
             j00 * T[1] + j01 * T[4] + j02 * T[7],
             j00 * T[2] + j01 * T[5] + j02 * T[8]},
            {j10 * T[0] + j11 * T[3] + j12 * T[6],
             j10 * T[1] + j11 * T[4] + j12 * T[7],
             j10 * T[2] + j11 * T[5] + j12 * T[8]},
        };
        double *vp = V + (size_t)pi * 9u;
        for (int r = 0; r < 3; r++)
            for (int c = 0; c < 3; c++)
                vp[r * 3 + c] += B[0][r] * B[0][c] + B[1][r] * B[1][c];
        if (ci >= nf) {
            for (int r = 0; r < 6; r++) {
                for (int c = 0; c < 6; c++) {
                    S[(ci * 6 + r) * n6 + (ci * 6 + c)] +=
                        A[0][r] * A[0][c] + A[1][r] * A[1][c];
                }
                for (int c = 0; c < 3; c++) {
                    W[(ci * 6 + r) * ((size_t)np * 3u) + (pi * 3 + c)] +=
                        A[0][r] * B[0][c] + A[1][r] * B[1][c];
                }
            }
        }
    }
    for (uint32_t ci = nf; ci < nc; ci++) {
        for (int d = 0; d < 6; d++) {
            size_t i = (size_t)ci * 6u + (size_t)d;
            S[i * n6 + i] += (double)lambda * fmax(S[i * n6 + i], 1e-6);
        }
    }
    for (uint32_t pi = 0; pi < np; pi++) {
        double *vp = V + (size_t)pi * 9u;
        for (int d = 0; d < 3; d++) {
            vp[d * 3 + d] += (double)lambda * fmax(vp[d * 3 + d], 1e-6);
        }
        // Invert 3x3 symmetric SPD block via cofactor formula
        double a = vp[0], b = vp[1], c = vp[2], d = vp[4], e = vp[5], f = vp[8];
        double c00 = d * f - e * e, c01 = c * e - b * f, c02 = b * e - c * d;
        double c11 = a * f - c * c, c12 = b * c - a * e, c22 = a * d - b * b;
        double det = a * c00 + b * c01 + c * c02;
        double vi[3][3] = {
            {c00 / det, c01 / det, c02 / det},
            {c01 / det, c11 / det, c12 / det},
            {c02 / det, c12 / det, c22 / det},
        };
        for (size_t r = (size_t)nf * 6u; r < n6; r++) {
            double wr[3] = {W[r * ((size_t)np * 3u) + pi * 3 + 0],
                            W[r * ((size_t)np * 3u) + pi * 3 + 1],
                            W[r * ((size_t)np * 3u) + pi * 3 + 2]};
            if (wr[0] == 0.0 && wr[1] == 0.0 && wr[2] == 0.0) continue;
            double vwr[3] = {
                vi[0][0] * wr[0] + vi[0][1] * wr[1] + vi[0][2] * wr[2],
                vi[1][0] * wr[0] + vi[1][1] * wr[1] + vi[1][2] * wr[2],
                vi[2][0] * wr[0] + vi[2][1] * wr[1] + vi[2][2] * wr[2],
            };
            for (size_t c = (size_t)nf * 6u; c < n6; c++) {
                double wc[3] = {W[c * ((size_t)np * 3u) + pi * 3 + 0],
                                W[c * ((size_t)np * 3u) + pi * 3 + 1],
                                W[c * ((size_t)np * 3u) + pi * 3 + 2]};
                S[r * n6 + c] -=
                    vwr[0] * wc[0] + vwr[1] * wc[1] + vwr[2] * wc[2];
            }
        }
    }
    for (size_t r = 0; r < n6; r++) {
        double sum = 0.0;
        if (r >= (size_t)nf * 6u) {
            for (size_t c = (size_t)nf * 6u; c < n6; c++) {
                sum += S[r * n6 + c] * (double)x_in[c];
            }
        }
        y_out[r] = sum;
    }
    free(S); free(V); free(W);
}

// Pure-double Pillar 4 Cost Reference for PGO
static double ref_pgo_cost_f64(const bm_slam_pgo_desc *desc, const float *poses,
                               const uint32_t *ei, const uint32_t *ej,
                               const float *emeas, const float *einfo)
{
    double cost = 0.0;
    for (uint32_t e = 0; e < desc->n_edges; e++) {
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
                for (int c = r; c < 6; c++)
                    om[r * 6 + c] = om[c * 6 + r] = pk[idx++];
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
        d_eval_loss(desc->loss, (double)desc->huber_delta, fmax(s, 0.0), &rho, &w);
        cost += 0.5 * rho;
    }
    return cost;
}

// Synthetic multi-view BA generator with exact ground-truth poses, landmarks, & uv.
typedef struct syn_ba_scene {
    bm_slam_ba_desc desc;
    float *poses_gt;
    float *pts_gt;
    float *poses_init;
    float *pts_init;
    uint32_t *obs_cam;
    uint32_t *obs_pt;
    float *obs_uv;
} syn_ba_scene;

static void syn_ba_free(syn_ba_scene *s)
{
    free(s->poses_gt); free(s->pts_gt); free(s->poses_init); free(s->pts_init);
    free(s->obs_cam); free(s->obs_pt); free(s->obs_uv);
    memset(s, 0, sizeof *s);
}

static void syn_ba_make(syn_ba_scene *s, uint32_t nc, uint32_t nf, uint32_t np,
                        uint32_t obs_per_pt, int with_dist, double pose_noise,
                        double pt_noise, uint64_t seed)
{
    memset(s, 0, sizeof *s);
    rng_state rng = {seed};
    uint32_t no = np * obs_per_pt;
    s->desc.n_cams = nc;
    s->desc.n_pts = np;
    s->desc.n_obs = no;
    s->desc.n_fixed_cams = nf;
    s->desc.intr.fx = 600.0f; s->desc.intr.fy = 605.0f;
    s->desc.intr.cx = 320.0f; s->desc.intr.cy = 240.0f;
    s->desc.intr.k1 = with_dist ? -0.12f : 0.0f;
    s->desc.intr.k2 = with_dist ? 0.04f : 0.0f;
    s->desc.intr.p1 = with_dist ? 0.002f : 0.0f;
    s->desc.intr.p2 = with_dist ? -0.0015f : 0.0f;
    s->desc.loss = BM_SLAM_LOSS_L2;
    s->desc.huber_delta = 2.0f;
    s->desc.min_depth = 0.05f;
    s->desc.max_lm_iters = 25u;
    s->desc.max_pcg_iters = 64u;
    s->desc.lambda_init = 1e-3f;
    s->desc.lambda_min = 1e-7f;
    s->desc.lambda_max = 1e7f;
    s->desc.pcg_rtol = 1e-4f;
    s->desc.cost_rtol = 1e-9f;
    s->desc.grad_tol = 1e-7f;

    s->poses_gt = (float *)malloc((size_t)nc * 12u * sizeof(float));
    s->poses_init = (float *)malloc((size_t)nc * 12u * sizeof(float));
    s->pts_gt = (float *)malloc((size_t)np * 3u * sizeof(float));
    s->pts_init = (float *)malloc((size_t)np * 3u * sizeof(float));
    s->obs_cam = (uint32_t *)malloc((size_t)no * sizeof(uint32_t));
    s->obs_pt = (uint32_t *)malloc((size_t)no * sizeof(uint32_t));
    s->obs_uv = (float *)malloc((size_t)no * 2u * sizeof(float));

    // Cameras arranged on a circle of radius 6.0 looking toward the origin.
    for (uint32_t c = 0; c < nc; c++) {
        double ang = (2.0 * M_PI * (double)c) / (double)nc;
        double elev = 0.15 * sin(2.0 * ang);
        double cam_w[3] = {6.0 * cos(ang), 6.0 * sin(ang), 1.5 * elev};
        double fwd[3] = {-cam_w[0], -cam_w[1], -cam_w[2]};
        double fn = sqrt(fwd[0] * fwd[0] + fwd[1] * fwd[1] + fwd[2] * fwd[2]);
        fwd[0] /= fn; fwd[1] /= fn; fwd[2] /= fn;
        double up[3] = {0.0, 0.0, 1.0};
        double right[3] = {fwd[1] * up[2] - fwd[2] * up[1],
                           fwd[2] * up[0] - fwd[0] * up[2],
                           fwd[0] * up[1] - fwd[1] * up[0]};
        double rn = sqrt(right[0] * right[0] + right[1] * right[1] + right[2] * right[2]);
        right[0] /= rn; right[1] /= rn; right[2] /= rn;
        double down[3] = {fwd[1] * right[2] - fwd[2] * right[1],
                          fwd[2] * right[0] - fwd[0] * right[2],
                          fwd[0] * right[1] - fwd[1] * right[0]};
        // Rows of R_cw are right, down, fwd; t_cw = -R_cw * cam_w
        double T[12] = {
            right[0], right[1], right[2],
            down[0],  down[1],  down[2],
            fwd[0],   fwd[1],   fwd[2],
            -(right[0] * cam_w[0] + right[1] * cam_w[1] + right[2] * cam_w[2]),
            -(down[0] * cam_w[0] + down[1] * cam_w[1] + down[2] * cam_w[2]),
            -(fwd[0] * cam_w[0] + fwd[1] * cam_w[1] + fwd[2] * cam_w[2]),
        };
        for (int i = 0; i < 12; i++) s->poses_gt[c * 12u + i] = (float)T[i];
        if (c < nf || pose_noise == 0.0) {
            memcpy(s->poses_init + c * 12u, s->poses_gt + c * 12u,
                   12u * sizeof(float));
        } else {
            double xi[6] = {
                rng_sym(&rng, pose_noise * 0.5), rng_sym(&rng, pose_noise * 0.5),
                rng_sym(&rng, pose_noise * 0.5), rng_sym(&rng, pose_noise),
                rng_sym(&rng, pose_noise),       rng_sym(&rng, pose_noise),
            };
            double dT[12], Tp[12];
            d_se3_exp(xi, dT);
            d_se3_compose(dT, T, Tp);
            for (int i = 0; i < 12; i++) s->poses_init[c * 12u + i] = (float)Tp[i];
        }
    }
    // 3D points inside cube [-1.5, 1.5]^3 (always Z > 3.0 in every camera!)
    for (uint32_t p = 0; p < np; p++) {
        double x = rng_sym(&rng, 1.5);
        double y = rng_sym(&rng, 1.5);
        double z = rng_sym(&rng, 1.2);
        s->pts_gt[p * 3u + 0] = (float)x;
        s->pts_gt[p * 3u + 1] = (float)y;
        s->pts_gt[p * 3u + 2] = (float)z;
        s->pts_init[p * 3u + 0] = (float)(x + rng_sym(&rng, pt_noise));
        s->pts_init[p * 3u + 1] = (float)(y + rng_sym(&rng, pt_noise));
        s->pts_init[p * 3u + 2] = (float)(z + rng_sym(&rng, pt_noise));
    }
    uint32_t step = nc / obs_per_pt > 0u ? (nc / obs_per_pt) : 1u;
    while (step > 1u) {
        uint32_t a = nc, b = step;
        while (b != 0u) { uint32_t t = a % b; a = b; b = t; }
        if (a == 1u) break;
        step--;
    }
    uint32_t k = 0;
    for (uint32_t p = 0; p < np; p++) {
        uint32_t base = p % nc;
        for (uint32_t j = 0; j < obs_per_pt; j++) {
            uint32_t ci = (base + j * step) % nc;
            s->obs_cam[k] = ci;
            s->obs_pt[k] = p;
            const float *T = s->poses_gt + ci * 12u;
            const float *P = s->pts_gt + p * 3u;
            double X = T[0] * (double)P[0] + T[1] * (double)P[1] + T[2] * (double)P[2] + T[9];
            double Y = T[3] * (double)P[0] + T[4] * (double)P[1] + T[5] * (double)P[2] + T[10];
            double Z = T[6] * (double)P[0] + T[7] * (double)P[1] + T[8] * (double)P[2] + T[11];
            double xn = X / Z, yn = Y / Z;
            double x2 = xn * xn, y2 = yn * yn, xy = xn * yn, r2 = x2 + y2;
            double rad = 1.0 + r2 * ((double)s->desc.intr.k1 + (double)s->desc.intr.k2 * r2);
            double xd = xn * rad + 2.0 * (double)s->desc.intr.p1 * xy +
                        (double)s->desc.intr.p2 * (r2 + 2.0 * x2);
            double yd = yn * rad + (double)s->desc.intr.p1 * (r2 + 2.0 * y2) +
                        2.0 * (double)s->desc.intr.p2 * xy;
            s->obs_uv[2u * k + 0] = (float)((double)s->desc.intr.fx * xd + (double)s->desc.intr.cx);
            s->obs_uv[2u * k + 1] = (float)((double)s->desc.intr.fy * yd + (double)s->desc.intr.cy);
            k++;
        }
    }
}

// Synthetic 3D loop-closed Pose-Graph generator
typedef struct syn_pgo_graph {
    bm_slam_pgo_desc desc;
    float *poses_gt;
    float *poses_init;
    uint32_t *edge_i;
    uint32_t *edge_j;
    float *edge_meas;
    float *edge_info;
} syn_pgo_graph;

static void syn_pgo_free(syn_pgo_graph *g)
{
    free(g->poses_gt); free(g->poses_init); free(g->edge_i); free(g->edge_j);
    free(g->edge_meas); free(g->edge_info);
    memset(g, 0, sizeof *g);
}

static void syn_pgo_make(syn_pgo_graph *g, uint32_t n_poses, uint32_t nf,
                         double drift_mag, double meas_noise, int with_info,
                         uint64_t seed)
{
    memset(g, 0, sizeof *g);
    rng_state rng = {seed};
    // Edges: odometry (i -> i+1) + loop closures (i -> (i + n_poses/4)%n_poses) + wrap (n-1 -> 0)
    uint32_t n_edges = n_poses + (n_poses >= 8u ? n_poses / 2u : 0u);
    g->desc.n_poses = n_poses;
    g->desc.n_edges = n_edges;
    g->desc.n_fixed_poses = nf;
    g->desc.loss = BM_SLAM_LOSS_L2;
    g->desc.huber_delta = 1.0f;
    g->desc.max_lm_iters = 25u;
    g->desc.max_pcg_iters = 64u;
    g->desc.lambda_init = 1e-3f;
    g->desc.lambda_min = 1e-7f;
    g->desc.lambda_max = 1e7f;
    g->desc.pcg_rtol = 1e-4f;
    g->desc.cost_rtol = 1e-9f;
    g->desc.grad_tol = 1e-7f;

    g->poses_gt = (float *)malloc((size_t)n_poses * 12u * sizeof(float));
    g->poses_init = (float *)malloc((size_t)n_poses * 12u * sizeof(float));
    g->edge_i = (uint32_t *)malloc((size_t)n_edges * sizeof(uint32_t));
    g->edge_j = (uint32_t *)malloc((size_t)n_edges * sizeof(uint32_t));
    g->edge_meas = (float *)malloc((size_t)n_edges * 12u * sizeof(float));
    g->edge_info = with_info
                       ? (float *)malloc((size_t)n_edges * 21u * sizeof(float))
                       : NULL;

    for (uint32_t i = 0; i < n_poses; i++) {
        double a = (2.0 * M_PI * (double)i) / (double)n_poses;
        double xi_gt[6] = {0.2 * sin(a), 0.15 * cos(2.0 * a), a,
                           5.0 * cos(a), 5.0 * sin(a), 0.6 * sin(3.0 * a)};
        double R[9];
        d_so3_exp(xi_gt, R);
        double T[12];
        memcpy(T, R, 9 * sizeof(double));
        T[9] = xi_gt[3]; T[10] = xi_gt[4]; T[11] = xi_gt[5];
        for (int k = 0; k < 12; k++) g->poses_gt[i * 12u + k] = (float)T[k];
        if (i < nf || drift_mag == 0.0) {
            memcpy(g->poses_init + i * 12u, g->poses_gt + i * 12u,
                   12u * sizeof(float));
        } else {
            double dxi[6] = {
                rng_sym(&rng, drift_mag * 0.4), rng_sym(&rng, drift_mag * 0.4),
                rng_sym(&rng, drift_mag * 0.4), rng_sym(&rng, drift_mag),
                rng_sym(&rng, drift_mag),       rng_sym(&rng, drift_mag),
            };
            double dT[12], Tp[12];
            d_se3_exp(dxi, dT);
            d_se3_compose(T, dT, Tp);
            for (int k = 0; k < 12; k++) g->poses_init[i * 12u + k] = (float)Tp[k];
        }
    }
    uint32_t e = 0;
    for (uint32_t i = 0; i < n_poses; i++) {
        g->edge_i[e] = i;
        g->edge_j[e] = (i + 1u) % n_poses;
        e++;
    }
    for (uint32_t i = 0; e < n_edges; i++) {
        g->edge_i[e] = (i * 2u) % n_poses;
        g->edge_j[e] = (i * 2u + n_poses / 4u + 1u) % n_poses;
        e++;
    }
    for (uint32_t k = 0; k < n_edges; k++) {
        double tu[12], tv[12], tui[12], rel[12];
        for (int m = 0; m < 12; m++) {
            tu[m] = g->poses_gt[g->edge_i[k] * 12u + m];
            tv[m] = g->poses_gt[g->edge_j[k] * 12u + m];
        }
        d_se3_inv(tu, tui);
        d_se3_compose(tui, tv, rel);
        if (meas_noise > 0.0) {
            double nxi[6] = {
                rng_sym(&rng, meas_noise * 0.5), rng_sym(&rng, meas_noise * 0.5),
                rng_sym(&rng, meas_noise * 0.5), rng_sym(&rng, meas_noise),
                rng_sym(&rng, meas_noise),       rng_sym(&rng, meas_noise),
            };
            double nT[12], rn[12];
            d_se3_exp(nxi, nT);
            d_se3_compose(rel, nT, rn);
            memcpy(rel, rn, sizeof rel);
        }
        for (int m = 0; m < 12; m++) g->edge_meas[k * 12u + m] = (float)rel[m];
        if (g->edge_info) {
            float *pk = g->edge_info + k * 21u;
            memset(pk, 0, 21u * sizeof(float));
            // Anisotropic SPD information: diag(12, 10, 8, 4, 5, 6) + small off-diag
            const float diag[6] = {12.0f, 10.0f, 8.0f, 4.0f, 5.0f, 6.0f};
            int idx = 0;
            for (int r = 0; r < 6; r++) {
                for (int c = r; c < 6; c++) {
                    if (r == c) pk[idx] = diag[r];
                    else if (c == r + 1) pk[idx] = 0.25f;
                    idx++;
                }
            }
        }
    }
}

// ===========================================================================
// Non-HW Tests (CPU, Lie-Group Algebra, Analytical Proofs, & 4-Thread TSan)
// ===========================================================================

static void test_validators_and_negatives(void)
{
    bm_slam_imu_desc idesc = {4, 8, 0.01f, 0.01f, 0.02f, 0u};
    CHECK(bm_slam_imu_desc_check(&idesc) == BM_OK, "valid imu desc");
    bm_slam_imu_desc bad_i = idesc;
    bad_i.batch = 0; CHECK(bm_slam_imu_desc_check(&bad_i) == BM_ERR_RANGE, "imu batch=0");
    bad_i = idesc; bad_i.n_samples = 0; CHECK(bm_slam_imu_desc_check(&bad_i) == BM_ERR_RANGE, "imu n=0");
    bad_i = idesc; bad_i.dt = -1.0f; CHECK(bm_slam_imu_desc_check(&bad_i) == BM_ERR_RANGE, "imu dt<0");
    bad_i = idesc; bad_i.sigma_g = -0.1f; CHECK(bm_slam_imu_desc_check(&bad_i) == BM_ERR_RANGE, "imu sg<0");
    bad_i = idesc; bad_i.flags = 1u; CHECK(bm_slam_imu_desc_check(&bad_i) == BM_ERR_ARG, "imu bad flags");
    bad_i = idesc; bad_i.batch = 0x40000000u; bad_i.n_samples = 16u;
    CHECK(bm_slam_imu_desc_check(&bad_i) == BM_ERR_RANGE, "imu overflow");

    bm_slam_reproj_desc rdesc = {
        4, 8, 16, {500, 500, 320, 240, 0, 0, 0, 0}, BM_SLAM_LOSS_HUBER, 1.5f, 1e-3f, 0u
    };
    CHECK(bm_slam_reproj_desc_check(&rdesc) == BM_OK, "valid reproj desc");
    bm_slam_reproj_desc bad_r = rdesc;
    bad_r.n_obs = 0; CHECK(bm_slam_reproj_desc_check(&bad_r) == BM_ERR_RANGE, "reproj n_obs=0");
    bad_r = rdesc; bad_r.intr.fx = 0.0f; CHECK(bm_slam_reproj_desc_check(&bad_r) == BM_ERR_RANGE, "reproj fx=0");
    bad_r = rdesc; bad_r.huber_delta = 0.0f; CHECK(bm_slam_reproj_desc_check(&bad_r) == BM_ERR_RANGE, "reproj delta=0");
    bad_r = rdesc; bad_r.min_depth = -0.1f; CHECK(bm_slam_reproj_desc_check(&bad_r) == BM_ERR_RANGE, "reproj min_depth<0");
    bad_r = rdesc; bad_r.loss = (bm_slam_loss)9; CHECK(bm_slam_reproj_desc_check(&bad_r) == BM_ERR_ARG, "reproj bad loss");

    bm_slam_ba_desc bdesc = {
        4, 8, 16, 1, {500, 500, 320, 240, 0, 0, 0, 0}, BM_SLAM_LOSS_L2, 1.0f, 1e-3f,
        5, 10, 1e-3f, 1e-7f, 1e7f, 1e-3f, 1e-6f, 1e-6f, 0u
    };
    CHECK(bm_slam_ba_desc_check(&bdesc) == BM_OK, "valid ba desc");
    bm_slam_ba_desc bad_b = bdesc;
    bad_b.n_fixed_cams = 4; CHECK(bm_slam_ba_desc_check(&bad_b) == BM_ERR_RANGE, "ba n_fixed>=n_cams");
    bad_b = bdesc; bad_b.lambda_min = 10.0f; bad_b.lambda_max = 1.0f;
    CHECK(bm_slam_ba_desc_check(&bad_b) == BM_ERR_RANGE, "ba lmin>lmax");
    bad_b = bdesc; bad_b.flags = 4u; CHECK(bm_slam_ba_desc_check(&bad_b) == BM_ERR_ARG, "ba bad flags");

    bm_slam_pgo_desc pdesc = {
        4, 6, 1, BM_SLAM_LOSS_L2, 1.0f, 5, 10, 1e-3f, 1e-7f, 1e7f, 1e-3f, 1e-6f, 1e-6f, 0u
    };
    CHECK(bm_slam_pgo_desc_check(&pdesc) == BM_OK, "valid pgo desc");
    bm_slam_pgo_desc bad_p = pdesc;
    bad_p.n_fixed_poses = 4; CHECK(bm_slam_pgo_desc_check(&bad_p) == BM_ERR_RANGE, "pgo n_fixed>=n_poses");
    bad_p = pdesc; bad_p.n_poses = 1; CHECK(bm_slam_pgo_desc_check(&bad_p) == BM_ERR_RANGE, "pgo n_poses<2");
    bad_p = pdesc; bad_p.n_edges = 0; CHECK(bm_slam_pgo_desc_check(&bad_p) == BM_ERR_RANGE, "pgo n_edges=0");

    // Overlap rejection (both M*M out-out and M*N out-in, including partial overlap)
    float buf[2048];
    memset(buf, 0, sizeof buf);
    for (int i = 0; i < 4; i++) {
        buf[i * 12 + 0] = 1.0f; buf[i * 12 + 4] = 1.0f; buf[i * 12 + 8] = 1.0f;
        buf[i * 12 + 11] = 5.0f;
    }
    CHECK(bm_cpu_slam_imu_preint_f32(&idesc, buf, buf + 100, NULL, NULL, NULL,
                                     buf + 200, buf + 200, buf + 300, NULL, NULL,
                                     NULL, NULL) == BM_ERR_ARG, "imu out-out overlap");
    CHECK(bm_cpu_slam_imu_preint_f32(&idesc, buf, buf + 100, NULL, NULL, NULL,
                                     buf + 10, buf + 200, buf + 300, NULL, NULL,
                                     NULL, NULL) == BM_ERR_ARG, "imu out-in partial overlap");
    uint32_t oc[16] = {0}, op[16] = {0};
    CHECK(bm_cpu_slam_reproj_jac_f32(&rdesc, buf, buf + 64, oc, op, buf + 128,
                                     buf + 128, NULL, NULL, NULL, NULL, NULL) == BM_ERR_ARG,
          "reproj out-in overlap");
    CHECK(bm_cpu_slam_reproj_jac_f32(&rdesc, buf, buf + 64, oc, op, buf + 128,
                                     buf + 200, buf + 204, NULL, NULL, NULL, NULL) == BM_ERR_ARG,
          "reproj out-out partial overlap");
    CHECK(bm_cpu_slam_ba_lm_f32(&bdesc, buf, buf + 64, oc, op, buf + 128,
                                buf, buf + 256, NULL, NULL) == BM_ERR_ARG,
          "ba poses alias");
    CHECK(bm_cpu_slam_ba_lm_f32(&bdesc, buf, buf + 64, oc, op, buf + 128,
                                buf + 256, buf + 260, NULL, NULL) == BM_ERR_ARG,
          "ba out-out overlap");
    uint32_t ei[6] = {0, 1, 2, 3, 0, 1}, ej[6] = {1, 2, 3, 0, 2, 3};
    CHECK(bm_cpu_slam_pgo_lm_f32(&pdesc, buf, ei, ej, buf + 64, NULL,
                                 buf, NULL, NULL) == BM_ERR_ARG, "pgo poses alias");

    // Non-finite, non-positive dt, non-positive depth, OOB indices, extreme float ratios
    float g[96] = {0}, a[96] = {0}, dt[32];
    for (int i = 0; i < 32; i++) dt[i] = 0.01f;
    float dr[36], dv[12], dp[12];
    dt[5] = -0.001f;
    CHECK(bm_cpu_slam_imu_preint_f32(&idesc, g, a, dt, NULL, NULL, dr, dv, dp,
                                     NULL, NULL, NULL, NULL) == BM_ERR_RANGE, "imu dt<=0");
    dt[5] = 0.01f; g[3] = NAN;
    CHECK(bm_cpu_slam_imu_preint_f32(&idesc, g, a, dt, NULL, NULL, dr, dv, dp,
                                     NULL, NULL, NULL, NULL) == BM_ERR_NONFINITE, "imu NaN");
    g[3] = 1e35f; dt[1] = 1e5f;
    CHECK(bm_cpu_slam_imu_preint_f32(&idesc, g, a, dt, NULL, NULL, dr, dv, dp,
                                     NULL, NULL, NULL, NULL) == BM_ERR_NONFINITE, "imu overflow -> nonfinite");
    g[3] = 0.0f; dt[1] = 1e20f;
    CHECK(bm_cpu_slam_imu_preint_f32(&idesc, g, a, dt, NULL, NULL, dr, dv, dp,
                                     NULL, NULL, NULL, NULL) == BM_ERR_RANGE, "imu huge dt -> range");

    float poses[48] = {0}, pts[24] = {0}, uv[32] = {0}, res[32];
    for (int c = 0; c < 4; c++) {
        poses[c * 12 + 0] = poses[c * 12 + 4] = poses[c * 12 + 8] = 1.0f;
        poses[c * 12 + 11] = 2.0f;
    }
    pts[2] = -3.0f; // Z = -1.0 < min_depth!
    CHECK(bm_cpu_slam_reproj_jac_f32(&rdesc, poses, pts, oc, op, uv, res,
                                     NULL, NULL, NULL, NULL, NULL) == BM_ERR_RANGE,
          "reproj Z < min_depth");
    pts[2] = 0.0f; oc[0] = 99u;
    CHECK(bm_cpu_slam_reproj_jac_f32(&rdesc, poses, pts, oc, op, uv, res,
                                     NULL, NULL, NULL, NULL, NULL) == BM_ERR_RANGE,
          "reproj OOB cam");
    oc[0] = 0u; uv[0] = NAN;
    CHECK(bm_cpu_slam_reproj_jac_f32(&rdesc, poses, pts, oc, op, uv, res,
                                     NULL, NULL, NULL, NULL, NULL) == BM_ERR_NONFINITE,
          "reproj NaN uv");
    uv[0] = 0.0f; pts[0] = 1e30f; pts[2] = -1.998f; // extreme ratio -> overflow in r2/s
    bm_status erst = bm_cpu_slam_reproj_jac_f32(&rdesc, poses, pts, oc, op, uv, res,
                                                NULL, NULL, NULL, NULL, NULL);
    CHECK(erst == BM_ERR_NONFINITE || erst == BM_ERR_RANGE,
          "reproj extreme ratio rejected (st=%d)", (int)erst);
}

static void test_lie_group_proofs(void)
{
    const double angles[] = {0.0, 1e-7, 1e-5, 1e-4, 0.05, 0.5, 1.8,
                             M_PI - 1e-4, M_PI};
    const double axes[3][3] = {
        {1.0 / sqrt(3.0), 1.0 / sqrt(3.0), 1.0 / sqrt(3.0)},
        {0.0, 1.0, 0.0},
        {-0.6, 0.0, 0.8},
    };
    for (size_t ai = 0; ai < sizeof(angles) / sizeof(angles[0]); ai++) {
        double th = angles[ai];
        const double *ax = axes[ai % 3];
        float w[3] = {(float)(th * ax[0]), (float)(th * ax[1]),
                      (float)(th * ax[2])};
        float R[9], w_back[3], R_back[9];
        bm_slam_so3_exp_f32(w, R);
        // Check R^T R == I and det(R) == +1
        double max_orth = 0.0;
        for (int r = 0; r < 3; r++) {
            for (int c = 0; c < 3; c++) {
                double s = (double)R[0 * 3 + r] * R[0 * 3 + c] +
                           (double)R[1 * 3 + r] * R[1 * 3 + c] +
                           (double)R[2 * 3 + r] * R[2 * 3 + c];
                double e = fabs(s - ((r == c) ? 1.0 : 0.0));
                if (e > max_orth) max_orth = e;
            }
        }
        double det = (double)R[0] * ((double)R[4] * R[8] - (double)R[5] * R[7]) -
                     (double)R[1] * ((double)R[3] * R[8] - (double)R[5] * R[6]) +
                     (double)R[2] * ((double)R[3] * R[7] - (double)R[4] * R[6]);
        CHECK(max_orth < 1e-5, "SO(3) orth err=%.3e at th=%.6f", max_orth, th);
        CHECK(fabs(det - 1.0) < 1e-5, "SO(3) det=%.7f at th=%.6f", det, th);

        bm_slam_so3_log_f32(R, w_back);
        bm_slam_so3_exp_f32(w_back, R_back);
        double re = 0.0;
        for (int i = 0; i < 9; i++) {
            double d = fabs((double)R[i] - (double)R_back[i]);
            if (d > re) re = d;
        }
        CHECK(re < 2e-5, "Exp(Log(R))==R err=%.3e at th=%.6f", re, th);
        if (th < M_PI - 1e-3) {
            double we = 0.0;
            for (int i = 0; i < 3; i++) {
                double d = fabs((double)w[i] - (double)w_back[i]);
                if (d > we) we = d;
            }
            CHECK(we < 2e-5, "Log(Exp(w))==w err=%.3e at th=%.6f", we, th);
        }
        if (th < M_PI - 1e-2) {
            float jr[9], jri[9];
            bm_slam_so3_jr_f32(w, jr);
            bm_slam_so3_jr_inv_f32(w, jri);
            double me = 0.0;
            for (int r = 0; r < 3; r++) {
                for (int c = 0; c < 3; c++) {
                    double s = 0.0;
                    for (int k = 0; k < 3; k++) s += (double)jr[r * 3 + k] * jri[k * 3 + c];
                    double e = fabs(s - ((r == c) ? 1.0 : 0.0));
                    if (e > me) me = e;
                }
            }
            CHECK(me < 1e-5, "Jr*Jr_inv==I err=%.3e at th=%.6f", me, th);
        }
    }

    // SE(3) Log(Exp(xi)) == xi, T * T^{-1} == I, and central-FD verification of SE(3) Jr^{-1}
    const double test_xis[3][6] = {
        {1e-6, -2e-6, 1.5e-6, 0.3, -0.4, 0.2},
        {0.25, -0.4, 0.35, 1.2, -0.7, 0.9},
        {-0.8, 0.9, -0.5, -1.5, 2.1, 0.4},
    };
    for (int t = 0; t < 3; t++) {
        float xi[6], T[12], Ti[12], Id[12], xi_back[6], jri[36];
        for (int i = 0; i < 6; i++) xi[i] = (float)test_xis[t][i];
        bm_slam_se3_exp_f32(xi, T);
        bm_slam_se3_inverse_f32(T, Ti);
        bm_slam_se3_compose_f32(T, Ti, Id);
        double ie = 0.0;
        for (int r = 0; r < 3; r++) {
            for (int c = 0; c < 3; c++) {
                double e = fabs((double)Id[r * 3 + c] - ((r == c) ? 1.0 : 0.0));
                if (e > ie) ie = e;
            }
            double et = fabs((double)Id[9 + r]);
            if (et > ie) ie = et;
        }
        CHECK(ie < 1e-5, "SE(3) T*T^{-1}==I err=%.3e", ie);
        bm_slam_se3_log_f32(T, xi_back);
        double xe = 0.0;
        for (int i = 0; i < 6; i++) {
            double d = fabs((double)xi[i] - (double)xi_back[i]);
            if (d > xe) xe = d;
        }
        CHECK(xe < 2e-5, "SE(3) Log(Exp(xi))==xi err=%.3e", xe);

        // Central FD for SE(3) right-Jacobian inverse:
        // d/d(delta) Log(Exp(xi) * Exp(delta)) |_{delta=0} = Jr^{-1}(xi)
        bm_slam_se3_jr_inv_f32(xi, jri);
        double td[12], fd[36];
        d_se3_exp(test_xis[t], td);
        const double h = 1e-6;
        for (int col = 0; col < 6; col++) {
            double dp[6] = {0}, dm[6] = {0};
            dp[col] = h; dm[col] = -h;
            double dTp[12], dTm[12], Tp[12], Tm[12], lp[6], lm[6];
            d_se3_exp(dp, dTp); d_se3_compose(td, dTp, Tp); d_se3_log(Tp, lp);
            d_se3_exp(dm, dTm); d_se3_compose(td, dTm, Tm); d_se3_log(Tm, lm);
            for (int row = 0; row < 6; row++) {
                fd[row * 6 + col] = (lp[row] - lm[row]) / (2.0 * h);
            }
        }
        double je = rel_l2_f32_vs_f64(jri, fd, 36, NULL);
        CHECK(je < 2e-5, "SE(3) Jr^{-1} vs central FD rel_l2=%.3e (case %d)", je, t);
        double jri_d[36];
        d_se3_jr_inv(test_xis[t], jri_d);
        double jd = rel_l2_f32_vs_f64(jri, jri_d, 36, NULL);
        CHECK(jd < 1e-5, "SE(3) Jr^{-1} vs pure-double rel_l2=%.3e (case %d)", jd, t);
    }
}

static void test_pillar1_imu_cpu(void)
{
    // Analytical Proof A: Constant acceleration, zero angular rate
    {
        const uint32_t N = 100;
        const float dt = 0.01f;
        const float Ttot = (float)N * dt;
        float gyro[300], accel[300], dr[9], dv[3], dp[3];
        for (uint32_t k = 0; k < N; k++) {
            gyro[k * 3 + 0] = gyro[k * 3 + 1] = gyro[k * 3 + 2] = 0.0f;
            accel[k * 3 + 0] = 1.5f; accel[k * 3 + 1] = -2.0f; accel[k * 3 + 2] = 3.25f;
        }
        bm_slam_imu_desc d = {1, N, dt, 0.01f, 0.05f, 0u};
        CHECK(bm_cpu_slam_imu_preint_f32(&d, gyro, accel, NULL, NULL, NULL,
                                         dr, dv, dp, NULL, NULL, NULL, NULL) == BM_OK,
              "imu const-accel ok");
        const double a[3] = {1.5, -2.0, 3.25};
        for (int i = 0; i < 3; i++) {
            CHECK(fabs((double)dv[i] - a[i] * Ttot) < 1e-5, "const-accel dv[%d]", i);
            CHECK(fabs((double)dp[i] - 0.5 * a[i] * Ttot * Ttot) < 1e-5, "const-accel dp[%d]", i);
        }
    }
    // Analytical Proof B: Constant yaw rate omega=(0,0,wz), body accel=(ax,0,0)
    // Exact discrete integration vs continuous integral: as dt -> 0,
    // R(T) = Rz(wz*T), v(T) = (ax/wz)*(sin(wz*T), 1-cos(wz*T), 0)
    {
        const uint32_t N = 2000;
        const float dt = 0.0005f;
        const double Ttot = (double)N * (double)dt;
        const double wz = 1.2, ax = 2.0;
        float *gyro = (float *)malloc(N * 3u * sizeof(float));
        float *accel = (float *)malloc(N * 3u * sizeof(float));
        for (uint32_t k = 0; k < N; k++) {
            gyro[k * 3 + 0] = 0.0f; gyro[k * 3 + 1] = 0.0f; gyro[k * 3 + 2] = (float)wz;
            accel[k * 3 + 0] = (float)ax; accel[k * 3 + 1] = 0.0f; accel[k * 3 + 2] = 0.0f;
        }
        float dr[9], dv[3], dp[3];
        bm_slam_imu_desc d = {1, N, dt, 0.0f, 0.0f, 0u};
        CHECK(bm_cpu_slam_imu_preint_f32(&d, gyro, accel, NULL, NULL, NULL,
                                         dr, dv, dp, NULL, NULL, NULL, NULL) == BM_OK,
              "imu const-rate turn ok");
        double v_exact[3] = {(ax / wz) * sin(wz * Ttot),
                             (ax / wz) * (1.0 - cos(wz * Ttot)), 0.0};
        double p_exact[3] = {(ax / (wz * wz)) * (1.0 - cos(wz * Ttot)),
                             (ax / (wz * wz)) * (wz * Ttot - sin(wz * Ttot)), 0.0};
        CHECK(fabs((double)dr[0] - cos(wz * Ttot)) < 5e-4, "turn R00");
        CHECK(fabs((double)dv[0] - v_exact[0]) < 2e-3, "turn vx");
        CHECK(fabs((double)dv[1] - v_exact[1]) < 2e-3, "turn vy");
        CHECK(fabs((double)dp[0] - p_exact[0]) < 2e-3, "turn px");
        CHECK(fabs((double)dp[1] - p_exact[1]) < 2e-3, "turn py");
        free(gyro); free(accel);
    }
    // Pure-double Parity + 9x9 Symmetry & PSD + Central-FD Bias Jacobians
    {
        const uint32_t B = 64, N = 50;
        rng_state rng = {0x125001ull};
        float *gyro = (float *)malloc((size_t)B * N * 3u * sizeof(float));
        float *accel = (float *)malloc((size_t)B * N * 3u * sizeof(float));
        float *dt_arr = (float *)malloc((size_t)B * N * sizeof(float));
        float *bg = (float *)malloc((size_t)B * 3u * sizeof(float));
        float *ba = (float *)malloc((size_t)B * 3u * sizeof(float));
        for (size_t i = 0; i < (size_t)B * N * 3u; i++) {
            gyro[i] = (float)rng_sym(&rng, 1.5);
            accel[i] = (float)rng_sym(&rng, 10.0);
        }
        for (size_t i = 0; i < (size_t)B * N; i++)
            dt_arr[i] = (float)(0.004 + 0.004 * rng_f01(&rng));
        for (size_t i = 0; i < (size_t)B * 3u; i++) {
            bg[i] = (float)rng_sym(&rng, 0.05);
            ba[i] = (float)rng_sym(&rng, 0.2);
        }
        float *dr = (float *)malloc((size_t)B * 9u * sizeof(float));
        float *dv = (float *)malloc((size_t)B * 3u * sizeof(float));
        float *dp = (float *)malloc((size_t)B * 3u * sizeof(float));
        float *cov = (float *)malloc((size_t)B * 81u * sizeof(float));
        float *jac = (float *)malloc((size_t)B * 45u * sizeof(float));

        double *dr_r = (double *)malloc((size_t)B * 9u * sizeof(double));
        double *dv_r = (double *)malloc((size_t)B * 3u * sizeof(double));
        double *dp_r = (double *)malloc((size_t)B * 3u * sizeof(double));
        double *cov_r = (double *)malloc((size_t)B * 81u * sizeof(double));
        double *jac_r = (double *)malloc((size_t)B * 45u * sizeof(double));

        bm_slam_imu_desc d = {B, N, 0.005f, 0.015f, 0.08f, 0u};
        CHECK(bm_cpu_slam_imu_preint_f32(&d, gyro, accel, dt_arr, bg, ba,
                                         dr, dv, dp, cov, jac, NULL, NULL) == BM_OK,
              "imu cpu full ok");
        ref_imu_preint_f64(&d, gyro, accel, dt_arr, bg, ba,
                           dr_r, dv_r, dp_r, cov_r, jac_r);

        CHECK(rel_l2_f32_vs_f64(dr, dr_r, (size_t)B * 9u, NULL) < 1e-5, "imu dR parity");
        CHECK(rel_l2_f32_vs_f64(dv, dv_r, (size_t)B * 3u, NULL) < 1e-5, "imu dv parity");
        CHECK(rel_l2_f32_vs_f64(dp, dp_r, (size_t)B * 3u, NULL) < 1e-5, "imu dp parity");
        CHECK(rel_l2_f32_vs_f64(cov, cov_r, (size_t)B * 81u, NULL) < 1e-5, "imu cov parity");
        CHECK(rel_l2_f32_vs_f64(jac, jac_r, (size_t)B * 45u, NULL) < 1e-5, "imu jac parity");

        // Verify 9x9 covariance exact symmetry & positive definiteness (Cholesky!)
        for (uint32_t b = 0; b < B; b++) {
            const float *P = cov + (size_t)b * 81u;
            double max_asym = 0.0;
            for (int r = 0; r < 9; r++)
                for (int c = r + 1; c < 9; c++) {
                    double e = fabs((double)P[r * 9 + c] - (double)P[c * 9 + r]);
                    if (e > max_asym) max_asym = e;
                }
            CHECK(max_asym < 1e-6, "imu cov sym err=%.3e (b=%u)", max_asym, b);
            // Cholesky on P + 1e-12*I proves PSD
            double L[9][9] = {{0}};
            int psd_ok = 1;
            for (int i = 0; i < 9; i++) {
                for (int j = 0; j <= i; j++) {
                    double s = (double)P[i * 9 + j] + (i == j ? 1e-12 : 0.0);
                    for (int k = 0; k < j; k++) s -= L[i][k] * L[j][k];
                    if (i == j) {
                        if (s < 0.0) { psd_ok = 0; break; }
                        L[i][j] = sqrt(s);
                    } else {
                        L[i][j] = s / L[j][j];
                    }
                }
            }
            CHECK(psd_ok, "imu cov PSD failed at b=%u", b);
        }

        // Central FD verification of ALL 5 bias Jacobian blocks (dR/dbg, dv/dbg, dv/dba, dp/dbg, dp/dba)
        const double h = 1e-5;
        bm_slam_imu_desc d1 = {1, N, 0.005f, 0.015f, 0.08f, 0u};
        double fd_j[45] = {0};
        for (int col = 0; col < 3; col++) {
            float bg_p[3] = {bg[0], bg[1], bg[2]}, bg_m[3] = {bg[0], bg[1], bg[2]};
            bg_p[col] = (float)((double)bg[col] + h);
            bg_m[col] = (float)((double)bg[col] - h);
            // Use pure-double forward pass at exact perturbed float biases to avoid f32 cancellation
            double drp[9], dvp[3], dpp[3], drm[9], dvm[3], dpm[3];
            // Perturb in double cleanly:
            double bg_pd[3] = {bg[0], bg[1], bg[2]}, bg_md[3] = {bg[0], bg[1], bg[2]};
            bg_pd[col] += h; bg_md[col] -= h;
            float gyro_p[150], gyro_m[150];
            for (uint32_t k = 0; k < N * 3u; k++) {
                gyro_p[k] = gyro[k]; gyro_m[k] = gyro[k];
            }
            // Shift gyro by -h/+h on component col to implement exact double bias shift
            float bg0[3] = {bg[0], bg[1], bg[2]};
            float bgp_f[3] = {(float)bg_pd[0], (float)bg_pd[1], (float)bg_pd[2]};
            float bgm_f[3] = {(float)bg_md[0], (float)bg_md[1], (float)bg_md[2]};
            double dhp = (double)bgp_f[col] - (double)bgm_f[col];
            ref_imu_preint_f64(&d1, gyro_p, accel, dt_arr, bgp_f, ba, drp, dvp, dpp, NULL, NULL);
            ref_imu_preint_f64(&d1, gyro_m, accel, dt_arr, bgm_f, ba, drm, dvm, dpm, NULL, NULL);
            // Log(R_m^T * R_p) / dhp == dR/dbg[:, col]
            double drm_t[9], drel[9], wrel[3];
            d_m3_t(drm, drm_t); d_m3_mul(drm_t, drp, drel); d_so3_log(drel, wrel);
            for (int r = 0; r < 3; r++) {
                fd_j[0 + r * 3 + col] = wrel[r] / dhp;
                fd_j[9 + r * 3 + col] = (dvp[r] - dvm[r]) / dhp;
                fd_j[27 + r * 3 + col] = (dpp[r] - dpm[r]) / dhp;
            }
            // Perturb ba[col]
            float bap_f[3] = {ba[0], ba[1], ba[2]}, bam_f[3] = {ba[0], ba[1], ba[2]};
            bap_f[col] = (float)((double)ba[col] + 1e-4);
            bam_f[col] = (float)((double)ba[col] - 1e-4);
            double dha = (double)bap_f[col] - (double)bam_f[col];
            ref_imu_preint_f64(&d1, gyro, accel, dt_arr, bg0, bap_f, drp, dvp, dpp, NULL, NULL);
            ref_imu_preint_f64(&d1, gyro, accel, dt_arr, bg0, bam_f, drm, dvm, dpm, NULL, NULL);
            for (int r = 0; r < 3; r++) {
                fd_j[18 + r * 3 + col] = (dvp[r] - dvm[r]) / dha;
                fd_j[36 + r * 3 + col] = (dpp[r] - dpm[r]) / dha;
            }
        }
        double je = rel_l2_f32_vs_f64(jac, fd_j, 45, NULL);
        CHECK(je < 5e-4, "imu 5x(3x3) bias Jacobians vs central FD rel_l2=%.3e", je);

        free(gyro); free(accel); free(dt_arr); free(bg); free(ba);
        free(dr); free(dv); free(dp); free(cov); free(jac);
        free(dr_r); free(dv_r); free(dp_r); free(cov_r); free(jac_r);
    }
}

static void test_pillar2_reproj_cpu(void)
{
    syn_ba_scene sc;
    syn_ba_make(&sc, 12, 2, 128, 6, 1, 0.12, 0.15, 0x125002ull);
    const uint32_t no = sc.desc.n_obs;
    float *res = (float *)malloc((size_t)no * 2u * sizeof(float));
    float *jc = (float *)malloc((size_t)no * 12u * sizeof(float));
    float *jp = (float *)malloc((size_t)no * 6u * sizeof(float));
    float *w = (float *)malloc((size_t)no * sizeof(float));
    double *res_r = (double *)malloc((size_t)no * 2u * sizeof(double));
    double *jc_r = (double *)malloc((size_t)no * 12u * sizeof(double));
    double *jp_r = (double *)malloc((size_t)no * 6u * sizeof(double));
    double *w_r = (double *)malloc((size_t)no * sizeof(double));

    const bm_slam_loss losses[3] = {
        BM_SLAM_LOSS_L2, BM_SLAM_LOSS_HUBER, BM_SLAM_LOSS_CAUCHY
    };
    for (int li = 0; li < 3; li++) {
        bm_slam_reproj_desc rd = {
            sc.desc.n_cams, sc.desc.n_pts, no, sc.desc.intr,
            losses[li], 1.5f, 0.05f, 0u
        };
        bm_slam_reproj_info info;
        CHECK(bm_cpu_slam_reproj_jac_f32(&rd, sc.poses_init, sc.pts_init,
                                         sc.obs_cam, sc.obs_pt, sc.obs_uv,
                                         res, jc, jp, w, NULL, &info) == BM_OK,
              "reproj cpu loss=%d", li);
        double cost_r = 0.0, rmse_r = 0.0;
        ref_reproj_jac_f64(&rd, sc.poses_init, sc.pts_init, sc.obs_cam,
                           sc.obs_pt, sc.obs_uv, res_r, jc_r, jp_r, w_r,
                           &cost_r, &rmse_r);
        CHECK(rel_l2_f32_vs_f64(res, res_r, (size_t)no * 2u, NULL) < 1e-5,
              "reproj res parity loss=%d", li);
        CHECK(rel_l2_f32_vs_f64(jc, jc_r, (size_t)no * 12u, NULL) < 1e-5,
              "reproj j_cam parity loss=%d", li);
        CHECK(rel_l2_f32_vs_f64(jp, jp_r, (size_t)no * 6u, NULL) < 1e-5,
              "reproj j_pt parity loss=%d", li);
        CHECK(rel_l2_f32_vs_f64(w, w_r, no, NULL) < 1e-5,
              "reproj w parity loss=%d", li);
        CHECK(fabs(info.total_cost - cost_r) / (fabs(cost_r) + 1e-12) < 1e-5,
              "reproj cost parity loss=%d", li);
        CHECK(fabs(info.rmse_px - rmse_r) / (fabs(rmse_r) + 1e-12) < 1e-5,
              "reproj rmse parity loss=%d", li);
    }

    // Exact Central-FD proof of 2x6 camera & 2x3 landmark Jacobians (with Brown-Conrady!)
    bm_slam_reproj_desc rd_l2 = {
        sc.desc.n_cams, sc.desc.n_pts, no, sc.desc.intr,
        BM_SLAM_LOSS_L2, 1.5f, 0.05f, 0u
    };
    CHECK(bm_cpu_slam_reproj_jac_f32(&rd_l2, sc.poses_init, sc.pts_init,
                                     sc.obs_cam, sc.obs_pt, sc.obs_uv,
                                     res, jc, jp, w, NULL, NULL) == BM_OK,
          "reproj L2 for FD");
    const double h = 1e-6;
    for (uint32_t k = 0; k < 24u; k++) {
        uint32_t ci = sc.obs_cam[k], pi = sc.obs_pt[k];
        double T[12], P[3];
        for (int i = 0; i < 12; i++) T[i] = sc.poses_init[ci * 12u + i];
        for (int i = 0; i < 3; i++) P[i] = sc.pts_init[pi * 3u + i];
        double fd_c[12], fd_p[6];
        for (int col = 0; col < 6; col++) {
            double dp[6] = {0}, dm[6] = {0};
            dp[col] = h; dm[col] = -h;
            double dTp[12], dTm[12], Tp[12], Tm[12];
            d_se3_exp(dp, dTp); d_se3_compose(dTp, T, Tp);
            d_se3_exp(dm, dTm); d_se3_compose(dTm, T, Tm);
            double uv_p[2], uv_m[2];
            const double *Ts[2] = {Tp, Tm};
            double *uvs[2] = {uv_p, uv_m};
            for (int s = 0; s < 2; s++) {
                double X = Ts[s][0] * P[0] + Ts[s][1] * P[1] + Ts[s][2] * P[2] + Ts[s][9];
                double Y = Ts[s][3] * P[0] + Ts[s][4] * P[1] + Ts[s][5] * P[2] + Ts[s][10];
                double Z = Ts[s][6] * P[0] + Ts[s][7] * P[1] + Ts[s][8] * P[2] + Ts[s][11];
                double x = X / Z, y = Y / Z, r2 = x * x + y * y;
                double rad = 1.0 + r2 * ((double)rd_l2.intr.k1 + (double)rd_l2.intr.k2 * r2);
                double xd = x * rad + 2.0 * rd_l2.intr.p1 * x * y + rd_l2.intr.p2 * (r2 + 2.0 * x * x);
                double yd = y * rad + rd_l2.intr.p1 * (r2 + 2.0 * y * y) + 2.0 * rd_l2.intr.p2 * x * y;
                uvs[s][0] = rd_l2.intr.fx * xd + rd_l2.intr.cx;
                uvs[s][1] = rd_l2.intr.fy * yd + rd_l2.intr.cy;
            }
            fd_c[0 * 6 + col] = (uv_p[0] - uv_m[0]) / (2.0 * h);
            fd_c[1 * 6 + col] = (uv_p[1] - uv_m[1]) / (2.0 * h);
        }
        for (int col = 0; col < 3; col++) {
            double Pp[3] = {P[0], P[1], P[2]}, Pm[3] = {P[0], P[1], P[2]};
            Pp[col] += h; Pm[col] -= h;
            double uv_p[2], uv_m[2];
            const double *Ps[2] = {Pp, Pm};
            double *uvs[2] = {uv_p, uv_m};
            for (int s = 0; s < 2; s++) {
                double X = T[0] * Ps[s][0] + T[1] * Ps[s][1] + T[2] * Ps[s][2] + T[9];
                double Y = T[3] * Ps[s][0] + T[4] * Ps[s][1] + T[5] * Ps[s][2] + T[10];
                double Z = T[6] * Ps[s][0] + T[7] * Ps[s][1] + T[8] * Ps[s][2] + T[11];
                double x = X / Z, y = Y / Z, r2 = x * x + y * y;
                double rad = 1.0 + r2 * ((double)rd_l2.intr.k1 + (double)rd_l2.intr.k2 * r2);
                double xd = x * rad + 2.0 * rd_l2.intr.p1 * x * y + rd_l2.intr.p2 * (r2 + 2.0 * x * x);
                double yd = y * rad + rd_l2.intr.p1 * (r2 + 2.0 * y * y) + 2.0 * rd_l2.intr.p2 * x * y;
                uvs[s][0] = rd_l2.intr.fx * xd + rd_l2.intr.cx;
                uvs[s][1] = rd_l2.intr.fy * yd + rd_l2.intr.cy;
            }
            fd_p[0 * 3 + col] = (uv_p[0] - uv_m[0]) / (2.0 * h);
            fd_p[1 * 3 + col] = (uv_p[1] - uv_m[1]) / (2.0 * h);
        }
        CHECK(rel_l2_f32_vs_f64(jc + k * 12u, fd_c, 12, NULL) < 1e-5, "j_cam FD k=%u", k);
        CHECK(rel_l2_f32_vs_f64(jp + k * 6u, fd_p, 6, NULL) < 1e-5, "j_pt FD k=%u", k);
    }

    free(res); free(jc); free(jp); free(w);
    free(res_r); free(jc_r); free(jp_r); free(w_r);
    syn_ba_free(&sc);
}

static void test_pillar3_ba_cpu(void)
{
    // Proof A: Exact Dense vs Matrix-Free Schur-Complement Equivalence!
    {
        syn_ba_scene sc;
        syn_ba_make(&sc, 12, 2, 80, 6, 1, 0.08, 0.10, 0x125003ull);
        rng_state rng = {0x999125ull};
        const size_t n6 = (size_t)sc.desc.n_cams * 6u;
        float *x_in = (float *)malloc(n6 * sizeof(float));
        float *y_mf = (float *)malloc(n6 * sizeof(float));
        double *y_dense = (double *)malloc(n6 * sizeof(double));
        for (size_t i = 0; i < n6; i++) x_in[i] = (float)rng_sym(&rng, 2.0);
        const float lambda = 0.05f;
        CHECK(bm_cpu_slam_ba_schur_matvec_f32(
                  &sc.desc, sc.poses_init, sc.pts_init, sc.obs_cam, sc.obs_pt,
                  sc.obs_uv, lambda, x_in, y_mf, NULL) == BM_OK,
              "ba schur matvec ok");
        ref_dense_schur_matvec_f64(&sc.desc, sc.poses_init, sc.pts_init,
                                   sc.obs_cam, sc.obs_pt, sc.obs_uv, lambda,
                                   x_in, y_dense);
        double rl = rel_l2_f32_vs_f64(y_mf, y_dense, n6, NULL);
        CHECK(rl < 1e-5, "matrix-free vs dense Schur matvec rel_l2=%.3e", rl);
        // Fixed camera rows must be identically 0
        for (size_t i = 0; i < (size_t)sc.desc.n_fixed_cams * 6u; i++) {
            CHECK(y_mf[i] == 0.0f, "schur fixed row %zu == 0", i);
        }
        free(x_in); free(y_mf); free(y_dense);
        syn_ba_free(&sc);
    }

    // Proof B: Synthetic Multi-View Camera + Landmark Recovery (reproj_rmse < 1e-3 px!)
    {
        syn_ba_scene sc;
        syn_ba_make(&sc, 10, 2, 160, 6, 1, 0.08, 0.12, 0x125004ull);
        float *pout = (float *)malloc((size_t)sc.desc.n_cams * 12u * sizeof(float));
        float *xout = (float *)malloc((size_t)sc.desc.n_pts * 3u * sizeof(float));
        bm_slam_ba_info info;
        CHECK(bm_cpu_slam_ba_lm_f32(&sc.desc, sc.poses_init, sc.pts_init,
                                    sc.obs_cam, sc.obs_pt, sc.obs_uv, pout,
                                    xout, NULL, &info) == BM_OK,
              "cpu ba recovery ok");
        CHECK(info.cost_final <= info.cost_init, "ba monotonic cost");
        CHECK(memcmp(pout, sc.poses_init,
                     (size_t)sc.desc.n_fixed_cams * 12u * sizeof(float)) == 0,
              "ba fixed cameras bit-identical");

        // Evaluate final reprojection RMSE in pure double
        bm_slam_reproj_desc rd = {
            sc.desc.n_cams, sc.desc.n_pts, sc.desc.n_obs, sc.desc.intr,
            BM_SLAM_LOSS_L2, 2.0f, 0.05f, 0u
        };
        double *res_d = (double *)malloc((size_t)sc.desc.n_obs * 2u * sizeof(double));
        double cost_f = 0.0, rmse_f = 0.0;
        ref_reproj_jac_f64(&rd, pout, xout, sc.obs_cam, sc.obs_pt, sc.obs_uv,
                           res_d, NULL, NULL, NULL, &cost_f, &rmse_f);
        CHECK(rmse_f < 1e-3, "BA synthetic recovery reproj_rmse=%.6e px (< 1e-3)", rmse_f);
        CHECK(rel_l2_f32(pout, sc.poses_gt, (size_t)sc.desc.n_cams * 12u, NULL) < 1e-4,
              "BA recovered ground-truth poses");
        CHECK(rel_l2_f32(xout, sc.pts_gt, (size_t)sc.desc.n_pts * 3u, NULL) < 1e-4,
              "BA recovered ground-truth landmarks");

        // Robust Huber BA with injected outliers
        sc.desc.loss = BM_SLAM_LOSS_HUBER;
        sc.desc.huber_delta = 1.5f;
        for (uint32_t k = 0; k < sc.desc.n_obs; k += 25u) sc.obs_uv[2u * k] += 40.0f;
        bm_slam_ba_info hinfo;
        CHECK(bm_cpu_slam_ba_lm_f32(&sc.desc, sc.poses_init, sc.pts_init,
                                    sc.obs_cam, sc.obs_pt, sc.obs_uv, pout,
                                    xout, NULL, &hinfo) == BM_OK,
              "cpu ba huber ok");
        CHECK(hinfo.cost_final < hinfo.cost_init * 0.25, "huber ba drops cost cleanly");

        free(res_d); free(pout); free(xout);
        syn_ba_free(&sc);
    }
}

static void test_pillar4_pgo_cpu(void)
{
    // Proof A: Exact Zero-Residual Fixed Point on Noiseless Loop-Closed 3D Trajectory
    {
        syn_pgo_graph g;
        syn_pgo_make(&g, 32, 1, 0.0, 0.0, 1, 0x125005ull);
        float *pout = (float *)malloc((size_t)g.desc.n_poses * 12u * sizeof(float));
        bm_slam_pgo_info info;
        CHECK(bm_cpu_slam_pgo_lm_f32(&g.desc, g.poses_init, g.edge_i, g.edge_j,
                                     g.edge_meas, g.edge_info, pout, NULL,
                                     &info) == BM_OK,
              "pgo noiseless ok");
        CHECK(info.cost_init < 1e-10 && info.cost_final < 1e-10,
              "pgo zero-residual fixed point init=%.3e final=%.3e",
              info.cost_init, info.cost_final);
        CHECK(memcmp(pout, g.poses_init, 12u * sizeof(float)) == 0,
              "pgo anchor T_0 bit-identical");
        CHECK(rel_l2_f32(pout, g.poses_gt, (size_t)g.desc.n_poses * 12u, NULL) < 1e-6,
              "pgo noiseless stays at fixed point");
        free(pout);
        syn_pgo_free(&g);
    }
    // Proof B: Perturbed 3D Loop-Closed Graph Recovery + Anchor Invariance + Huber
    {
        syn_pgo_graph g;
        syn_pgo_make(&g, 48, 2, 0.15, 0.0, 1, 0x125006ull);
        float *pout = (float *)malloc((size_t)g.desc.n_poses * 12u * sizeof(float));
        bm_slam_pgo_info info;
        CHECK(bm_cpu_slam_pgo_lm_f32(&g.desc, g.poses_init, g.edge_i, g.edge_j,
                                     g.edge_meas, g.edge_info, pout, NULL,
                                     &info) == BM_OK,
              "pgo perturbed recovery ok");
        double c_init_d = ref_pgo_cost_f64(&g.desc, g.poses_init, g.edge_i,
                                           g.edge_j, g.edge_meas, g.edge_info);
        double c_fin_d = ref_pgo_cost_f64(&g.desc, pout, g.edge_i, g.edge_j,
                                          g.edge_meas, g.edge_info);
        CHECK(fabs(info.cost_init - c_init_d) / (c_init_d + 1e-12) < 1e-4,
              "pgo cost_init parity");
        CHECK(fabs(info.cost_final - c_fin_d) <= 1e-5 + 1e-4 * c_fin_d,
              "pgo cost_final parity (got=%.3e ref=%.3e)", info.cost_final, c_fin_d);
        CHECK(info.cost_final < 1e-4 * info.cost_init,
              "pgo loop-closure reduces cost init=%.4f final=%.6e",
              info.cost_init, info.cost_final);
        CHECK(rel_l2_f32(pout, g.poses_gt, (size_t)g.desc.n_poses * 12u, NULL) < 5e-4,
              "pgo recovered 3D ground-truth poses");
        CHECK(memcmp(pout, g.poses_init,
                     (size_t)g.desc.n_fixed_poses * 12u * sizeof(float)) == 0,
              "pgo anchors T_0..T_1 bit-identical");

        // Noisy measurements + Huber loss
        syn_pgo_graph gn;
        syn_pgo_make(&gn, 48, 1, 0.20, 0.015, 0, 0x125007ull);
        gn.desc.loss = BM_SLAM_LOSS_HUBER;
        gn.desc.huber_delta = 0.5f;
        bm_slam_pgo_info hinfo;
        CHECK(bm_cpu_slam_pgo_lm_f32(&gn.desc, gn.poses_init, gn.edge_i,
                                     gn.edge_j, gn.edge_meas, NULL, pout, NULL,
                                     &hinfo) == BM_OK,
              "pgo noisy huber ok");
        CHECK(hinfo.cost_final < 0.25 * hinfo.cost_init, "pgo noisy huber cost drop");
        CHECK(memcmp(pout, gn.poses_init, 12u * sizeof(float)) == 0,
              "pgo noisy huber anchor bit-identical");
        free(pout);
        syn_pgo_free(&g);
        syn_pgo_free(&gn);
    }
}

typedef struct cpu_tsan_arg {
    int tid;
    int fails;
} cpu_tsan_arg;

static void *cpu_tsan_worker(void *vp)
{
    cpu_tsan_arg *a = (cpu_tsan_arg *)vp;
    bm_slam_params prm = {2u, 0u};
    // Pillar 1
    {
        const uint32_t B = 32, N = 25;
        float *g = (float *)calloc((size_t)B * N * 3u, sizeof(float));
        float *ac = (float *)calloc((size_t)B * N * 3u, sizeof(float));
        for (size_t i = 0; i < (size_t)B * N * 3u; i++) {
            g[i] = 0.05f * (float)((i + (size_t)a->tid) % 7);
            ac[i] = 0.3f * (float)((i + (size_t)a->tid) % 5);
        }
        float dr[32 * 9], dv[32 * 3], dp[32 * 3], cov[32 * 81], jac[32 * 45];
        bm_slam_imu_desc d = {B, N, 0.01f, 0.01f, 0.05f, 0u};
        if (bm_cpu_slam_imu_preint_f32(&d, g, ac, NULL, NULL, NULL,
                                       dr, dv, dp, cov, jac, &prm, NULL) != BM_OK) a->fails++;
        free(g); free(ac);
    }
    // Pillar 2 + 3
    {
        syn_ba_scene sc;
        syn_ba_make(&sc, 8, 2, 48, 4, 1, 0.05, 0.08, 0x2000ull + (uint64_t)a->tid);
        sc.desc.max_lm_iters = 6u;
        float *res = (float *)malloc((size_t)sc.desc.n_obs * 2u * sizeof(float));
        float *pout = (float *)malloc((size_t)sc.desc.n_cams * 12u * sizeof(float));
        float *xout = (float *)malloc((size_t)sc.desc.n_pts * 3u * sizeof(float));
        bm_slam_reproj_desc rd = {
            sc.desc.n_cams, sc.desc.n_pts, sc.desc.n_obs, sc.desc.intr,
            BM_SLAM_LOSS_HUBER, 1.5f, 0.05f, 0u
        };
        if (bm_cpu_slam_reproj_jac_f32(&rd, sc.poses_init, sc.pts_init, sc.obs_cam,
                                       sc.obs_pt, sc.obs_uv, res, NULL, NULL, NULL,
                                       &prm, NULL) != BM_OK) a->fails++;
        if (bm_cpu_slam_ba_lm_f32(&sc.desc, sc.poses_init, sc.pts_init, sc.obs_cam,
                                  sc.obs_pt, sc.obs_uv, pout, xout, &prm, NULL) != BM_OK)
            a->fails++;
        free(res); free(pout); free(xout);
        syn_ba_free(&sc);
    }
    // Pillar 4
    {
        syn_pgo_graph g;
        syn_pgo_make(&g, 24, 1, 0.1, 0.0, 1, 0x3000ull + (uint64_t)a->tid);
        g.desc.max_lm_iters = 6u;
        float *pout = (float *)malloc((size_t)g.desc.n_poses * 12u * sizeof(float));
        if (bm_cpu_slam_pgo_lm_f32(&g.desc, g.poses_init, g.edge_i, g.edge_j,
                                   g.edge_meas, g.edge_info, pout, &prm, NULL) != BM_OK)
            a->fails++;
        free(pout);
        syn_pgo_free(&g);
    }
    return NULL;
}

static void test_cpu_tsan_stress(void)
{
    pthread_t th[4];
    cpu_tsan_arg args[4];
    for (int i = 0; i < 4; i++) {
        args[i].tid = i; args[i].fails = 0;
        pthread_create(&th[i], NULL, cpu_tsan_worker, &args[i]);
    }
    for (int i = 0; i < 4; i++) {
        pthread_join(th[i], NULL);
        CHECK(args[i].fails == 0, "cpu tsan thread %d fails=%d", i, args[i].fails);
    }
}

// ===========================================================================
// Hardware Tests (Metal GPU, HETERO, Private-Buffer Matrix, _encode, & TSan)
// ===========================================================================

static id<MTLBuffer> mk_sh(id<MTLDevice> dev, const void *src, size_t bytes)
{
    size_t sz = bytes > 0u ? bytes : 16u;
    id<MTLBuffer> b = [dev newBufferWithLength:sz options:MTLResourceStorageModeShared];
    if (src != NULL && bytes > 0u) memcpy(b.contents, src, bytes);
    else memset(b.contents, 0, sz);
    return b;
}

static id<MTLBuffer> mk_priv(id<MTLDevice> dev, id<MTLCommandQueue> q,
                             const void *src, size_t bytes)
{
    size_t sz = bytes > 0u ? bytes : 16u;
    id<MTLBuffer> p = [dev newBufferWithLength:sz options:MTLResourceStorageModePrivate];
    if (src != NULL && bytes > 0u) {
        id<MTLBuffer> st = mk_sh(dev, src, bytes);
        id<MTLCommandBuffer> cb = [q commandBuffer];
        id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
        [bl copyFromBuffer:st sourceOffset:0 toBuffer:p destinationOffset:0 size:bytes];
        [bl endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
    }
    return p;
}

static void rd_priv(id<MTLDevice> dev, id<MTLCommandQueue> q, id<MTLBuffer> p,
                    void *dst, size_t bytes)
{
    id<MTLBuffer> st = [dev newBufferWithLength:bytes options:MTLResourceStorageModeShared];
    id<MTLCommandBuffer> cb = [q commandBuffer];
    id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
    [bl copyFromBuffer:p sourceOffset:0 toBuffer:st destinationOffset:0 size:bytes];
    [bl endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    memcpy(dst, st.contents, bytes);
}

static id<MTLBuffer> mk_canary(id<MTLDevice> dev, size_t off, size_t doc_bytes)
{
    const size_t pad = 64u;
    id<MTLBuffer> b = [dev newBufferWithLength:off + doc_bytes + pad
                                       options:MTLResourceStorageModeShared];
    memset(b.contents, 0xA5, b.length);
    return b;
}

static void check_canary(id<MTLBuffer> b, size_t off, size_t doc_bytes,
                         const char *tag)
{
    const uint8_t *p = (const uint8_t *)b.contents;
    int bad_head = 0, bad_tail = 0;
    for (size_t i = 0; i < off; i++) if (p[i] != 0xA5) bad_head++;
    for (size_t i = off + doc_bytes; i < b.length; i++) if (p[i] != 0xA5) bad_tail++;
    CHECK(bad_head == 0 && bad_tail == 0,
          "canary %s violated: head=%d tail=%d (off=%zu doc=%zu)",
          tag, bad_head, bad_tail, off, doc_bytes);
}

static void test_hw_all_pillars_parity(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    char msg[256];
    bm_gpu_slam *c_gpu = NULL, *c_auto = NULL, *c_het = NULL;
    CHECK(bm_gpu_slam_create((__bridge void *)dev, (__bridge void *)q,
                             BM_SLAM_GPU, &c_gpu, msg, sizeof msg) == BM_OK,
          "create GPU: %s", msg);
    CHECK(bm_gpu_slam_create((__bridge void *)dev, (__bridge void *)q,
                             BM_SLAM_AUTO, &c_auto, msg, sizeof msg) == BM_OK,
          "create AUTO: %s", msg);
    CHECK(bm_gpu_slam_create((__bridge void *)dev, (__bridge void *)q,
                             BM_SLAM_HETERO, &c_het, msg, sizeof msg) == BM_OK,
          "create HETERO: %s", msg);
    if (!c_gpu || !c_auto || !c_het) return;

    bm_gpu_slam *ctxs[3] = {c_gpu, c_auto, c_het};
    const char *mnames[3] = {"GPU", "AUTO", "HETERO"};

    // 1) Pillar 1: IMU Preintegration (ragged B=389, N=43 + dt_arr + biases + cov + jac)
    {
        const uint32_t B = 389, N = 43;
        rng_state rng = {0x125101ull};
        float *gyro = (float *)malloc((size_t)B * N * 3u * sizeof(float));
        float *accel = (float *)malloc((size_t)B * N * 3u * sizeof(float));
        float *dt_arr = (float *)malloc((size_t)B * N * sizeof(float));
        float *bg = (float *)malloc((size_t)B * 3u * sizeof(float));
        float *ba = (float *)malloc((size_t)B * 3u * sizeof(float));
        for (size_t i = 0; i < (size_t)B * N * 3u; i++) {
            gyro[i] = (float)rng_sym(&rng, 1.2);
            accel[i] = (float)rng_sym(&rng, 9.0);
        }
        for (size_t i = 0; i < (size_t)B * N; i++) dt_arr[i] = (float)(0.005 + 0.003 * rng_f01(&rng));
        for (size_t i = 0; i < (size_t)B * 3u; i++) {
            bg[i] = (float)rng_sym(&rng, 0.04);
            ba[i] = (float)rng_sym(&rng, 0.15);
        }
        bm_slam_imu_desc d = {B, N, 0.005f, 0.015f, 0.08f, 0u};
        double *dr_r = (double *)malloc((size_t)B * 9u * sizeof(double));
        double *dv_r = (double *)malloc((size_t)B * 3u * sizeof(double));
        double *dp_r = (double *)malloc((size_t)B * 3u * sizeof(double));
        double *cov_r = (double *)malloc((size_t)B * 81u * sizeof(double));
        double *jac_r = (double *)malloc((size_t)B * 45u * sizeof(double));
        ref_imu_preint_f64(&d, gyro, accel, dt_arr, bg, ba, dr_r, dv_r, dp_r, cov_r, jac_r);

        id<MTLBuffer> gb = mk_sh(dev, gyro, (size_t)B * N * 12u);
        id<MTLBuffer> ab = mk_sh(dev, accel, (size_t)B * N * 12u);
        id<MTLBuffer> db = mk_sh(dev, dt_arr, (size_t)B * N * 4u);
        id<MTLBuffer> bgb = mk_sh(dev, bg, (size_t)B * 12u);
        id<MTLBuffer> bab = mk_sh(dev, ba, (size_t)B * 12u);
        id<MTLBuffer> drb = mk_sh(dev, NULL, (size_t)B * 36u);
        id<MTLBuffer> dvb = mk_sh(dev, NULL, (size_t)B * 12u);
        id<MTLBuffer> dpb = mk_sh(dev, NULL, (size_t)B * 12u);
        id<MTLBuffer> covb = mk_sh(dev, NULL, (size_t)B * 81u * 4u);
        id<MTLBuffer> jacb = mk_sh(dev, NULL, (size_t)B * 45u * 4u);

        for (int m = 0; m < 3; m++) {
            bm_slam_imu_info info;
            CHECK(bm_gpu_slam_imu_preint_f32(
                      ctxs[m], &d, (__bridge void *)gb, (__bridge void *)ab,
                      (__bridge void *)db, (__bridge void *)bgb, (__bridge void *)bab,
                      (__bridge void *)drb, (__bridge void *)dvb, (__bridge void *)dpb,
                      (__bridge void *)covb, (__bridge void *)jacb, NULL, &info) == BM_OK,
                  "hw imu %s ok", mnames[m]);
            CHECK(rel_l2_f32_vs_f64((const float *)drb.contents, dr_r, (size_t)B * 9u, NULL) < 1e-4, "hw imu dR %s", mnames[m]);
            CHECK(rel_l2_f32_vs_f64((const float *)dvb.contents, dv_r, (size_t)B * 3u, NULL) < 1e-4, "hw imu dv %s", mnames[m]);
            CHECK(rel_l2_f32_vs_f64((const float *)dpb.contents, dp_r, (size_t)B * 3u, NULL) < 1e-4, "hw imu dp %s", mnames[m]);
            CHECK(rel_l2_f32_vs_f64((const float *)covb.contents, cov_r, (size_t)B * 81u, NULL) < 1e-4, "hw imu cov %s", mnames[m]);
            CHECK(rel_l2_f32_vs_f64((const float *)jacb.contents, jac_r, (size_t)B * 45u, NULL) < 1e-4, "hw imu jac %s", mnames[m]);
        }
        free(gyro); free(accel); free(dt_arr); free(bg); free(ba);
        free(dr_r); free(dv_r); free(dp_r); free(cov_r); free(jac_r);
    }

    // 2) Pillar 2: Reprojection + IRLS + Jacobians (ragged 16397 obs, L2/Huber/Cauchy)
    {
        syn_ba_scene sc;
        syn_ba_make(&sc, 16, 2, 2733, 6, 1, 0.10, 0.12, 0x125102ull);
        const uint32_t no = sc.desc.n_obs;
        id<MTLBuffer> pb = mk_sh(dev, sc.poses_init, (size_t)sc.desc.n_cams * 48u);
        id<MTLBuffer> xb = mk_sh(dev, sc.pts_init, (size_t)sc.desc.n_pts * 12u);
        id<MTLBuffer> ocb = mk_sh(dev, sc.obs_cam, (size_t)no * 4u);
        id<MTLBuffer> opb = mk_sh(dev, sc.obs_pt, (size_t)no * 4u);
        id<MTLBuffer> uvb = mk_sh(dev, sc.obs_uv, (size_t)no * 8u);
        id<MTLBuffer> rb = mk_sh(dev, NULL, (size_t)no * 8u);
        id<MTLBuffer> jcb = mk_sh(dev, NULL, (size_t)no * 48u);
        id<MTLBuffer> jpb = mk_sh(dev, NULL, (size_t)no * 24u);
        id<MTLBuffer> wb = mk_sh(dev, NULL, (size_t)no * 4u);

        double *res_r = (double *)malloc((size_t)no * 2u * sizeof(double));
        double *jc_r = (double *)malloc((size_t)no * 12u * sizeof(double));
        double *jp_r = (double *)malloc((size_t)no * 6u * sizeof(double));
        double *w_r = (double *)malloc((size_t)no * sizeof(double));

        const bm_slam_loss losses[3] = {
            BM_SLAM_LOSS_L2, BM_SLAM_LOSS_HUBER, BM_SLAM_LOSS_CAUCHY
        };
        for (int li = 0; li < 3; li++) {
            bm_slam_reproj_desc rd = {
                sc.desc.n_cams, sc.desc.n_pts, no, sc.desc.intr,
                losses[li], 1.5f, 0.05f, 0u
            };
            double cost_r = 0.0, rmse_r = 0.0;
            ref_reproj_jac_f64(&rd, sc.poses_init, sc.pts_init, sc.obs_cam,
                               sc.obs_pt, sc.obs_uv, res_r, jc_r, jp_r, w_r,
                               &cost_r, &rmse_r);
            for (int m = 0; m < 3; m++) {
                bm_slam_reproj_info info;
                CHECK(bm_gpu_slam_reproj_jac_f32(
                          ctxs[m], &rd, (__bridge void *)pb, (__bridge void *)xb,
                          (__bridge void *)ocb, (__bridge void *)opb,
                          (__bridge void *)uvb, (__bridge void *)rb,
                          (__bridge void *)jcb, (__bridge void *)jpb,
                          (__bridge void *)wb, NULL, &info) == BM_OK,
                      "hw reproj %s loss=%d ok", mnames[m], li);
                CHECK(rel_l2_f32_vs_f64((const float *)rb.contents, res_r, (size_t)no * 2u, NULL) < 1e-4, "hw reproj res");
                CHECK(rel_l2_f32_vs_f64((const float *)jcb.contents, jc_r, (size_t)no * 12u, NULL) < 1e-4, "hw reproj jc");
                CHECK(rel_l2_f32_vs_f64((const float *)jpb.contents, jp_r, (size_t)no * 6u, NULL) < 1e-4, "hw reproj jp");
                CHECK(rel_l2_f32_vs_f64((const float *)wb.contents, w_r, no, NULL) < 1e-4, "hw reproj w");
                CHECK(fabs(info.total_cost - cost_r) / (cost_r + 1e-12) < 1e-4, "hw reproj cost");
                CHECK(fabs(info.rmse_px - rmse_r) / (rmse_r + 1e-12) < 1e-4, "hw reproj rmse");
            }
        }
        free(res_r); free(jc_r); free(jp_r); free(w_r);
        syn_ba_free(&sc);
    }

    // 3) Pillar 3: Single-CB GPU & HETERO BA Synthetic Camera+Landmark Recovery (< 1e-3 px RMSE)
    {
        syn_ba_scene sc;
        syn_ba_make(&sc, 16, 2, 512, 6, 1, 0.08, 0.12, 0x125103ull);
        const uint32_t no = sc.desc.n_obs;
        id<MTLBuffer> pin = mk_sh(dev, sc.poses_init, (size_t)sc.desc.n_cams * 48u);
        id<MTLBuffer> xin = mk_sh(dev, sc.pts_init, (size_t)sc.desc.n_pts * 12u);
        id<MTLBuffer> ocb = mk_sh(dev, sc.obs_cam, (size_t)no * 4u);
        id<MTLBuffer> opb = mk_sh(dev, sc.obs_pt, (size_t)no * 4u);
        id<MTLBuffer> uvb = mk_sh(dev, sc.obs_uv, (size_t)no * 8u);
        id<MTLBuffer> pout = mk_sh(dev, NULL, (size_t)sc.desc.n_cams * 48u);
        id<MTLBuffer> xout = mk_sh(dev, NULL, (size_t)sc.desc.n_pts * 12u);
        double *res_d = (double *)malloc((size_t)no * 2u * sizeof(double));
        bm_slam_reproj_desc rd = {
            sc.desc.n_cams, sc.desc.n_pts, no, sc.desc.intr,
            BM_SLAM_LOSS_L2, 2.0f, 0.05f, 0u
        };

        bm_gpu_slam_set_split(c_het, 0.6f); // force true GPU+CPU split on 512 pts
        for (int m = 0; m < 3; m++) {
            bm_slam_ba_info info;
            CHECK(bm_gpu_slam_ba_lm_f32(
                      ctxs[m], &sc.desc, (__bridge void *)pin, (__bridge void *)xin,
                      (__bridge void *)ocb, (__bridge void *)opb,
                      (__bridge void *)uvb, (__bridge void *)pout,
                      (__bridge void *)xout, NULL, &info) == BM_OK,
                  "hw ba %s ok", mnames[m]);
            CHECK(info.cost_final <= info.cost_init, "hw ba monotonic %s", mnames[m]);
            CHECK(memcmp(pout.contents, sc.poses_init,
                         (size_t)sc.desc.n_fixed_cams * 48u) == 0,
                  "hw ba fixed cams bit-identical %s", mnames[m]);
            double cf = 0.0, rmse = 0.0;
            ref_reproj_jac_f64(&rd, (const float *)pout.contents,
                               (const float *)xout.contents, sc.obs_cam,
                               sc.obs_pt, sc.obs_uv, res_d, NULL, NULL, NULL,
                               &cf, &rmse);
            CHECK(rmse < 1e-3, "hw ba %s reproj_rmse=%.6e (< 1e-3)", mnames[m], rmse);
            double prl = rel_l2_f32((const float *)pout.contents, sc.poses_gt,
                                    (size_t)sc.desc.n_cams * 12u, NULL);
            double xrl = rel_l2_f32((const float *)xout.contents, sc.pts_gt,
                                    (size_t)sc.desc.n_pts * 3u, NULL);
            CHECK(prl < 1e-4, "hw ba %s pose gt recovery (rel_l2=%.3e)", mnames[m], prl);
            CHECK(xrl < 1e-4, "hw ba %s point gt recovery (rel_l2=%.3e)", mnames[m], xrl);
        }

        // Regression test: single-CB GPU BA early convergence via cost_rtol must
        // commit the converged step once and not re-retract poses on remaining
        // unrolled LM iterations. Add 0.5 px measurement noise so the minimum
        // cost is strictly positive (~250) and rel_dec <= cost_rtol deterministically
        // triggers early exit well before max_lm_iters.
        {
            bm_slam_ba_desc ed = sc.desc;
            ed.flags = 0u; // allow early exit via cost_rtol
            ed.max_lm_iters = 10u;
            ed.cost_rtol = 0.05f;
            float *uv_noisy = (float *)malloc((size_t)no * 2u * sizeof(float));
            float *cpu_p = (float *)malloc((size_t)ed.n_cams * 48u);
            float *cpu_x = (float *)malloc((size_t)ed.n_pts * 12u);
            CHECK(uv_noisy != NULL && cpu_p != NULL && cpu_x != NULL,
                  "hw ba early-rtol alloc");
            rng_state nrng = {0x125109ull};
            for (size_t i = 0; i < (size_t)no * 2u; i++) {
                uv_noisy[i] = sc.obs_uv[i] + (float)rng_sym(&nrng, 0.5);
            }
            id<MTLBuffer> uvn_b = mk_sh(dev, uv_noisy, (size_t)no * 8u);
            bm_slam_ba_info cinfo, ginfo;
            CHECK(bm_cpu_slam_ba_lm_f32(&ed, sc.poses_init, sc.pts_init,
                                        sc.obs_cam, sc.obs_pt, uv_noisy,
                                        cpu_p, cpu_x, NULL, &cinfo) == BM_OK,
                  "hw ba early-rtol cpu ok");
            CHECK(bm_gpu_slam_ba_lm_f32(
                      c_gpu, &ed, (__bridge void *)pin, (__bridge void *)xin,
                      (__bridge void *)ocb, (__bridge void *)opb,
                      (__bridge void *)uvn_b, (__bridge void *)pout,
                      (__bridge void *)xout, NULL, &ginfo) == BM_OK,
                  "hw ba early-rtol gpu ok");
            CHECK(cinfo.converged == 1 && cinfo.lm_iters < ed.max_lm_iters,
                  "hw ba early-rtol cpu exited early (conv=%d iters=%u/%u)",
                  cinfo.converged, cinfo.lm_iters, ed.max_lm_iters);
            CHECK(ginfo.converged == 1 && ginfo.lm_iters < ed.max_lm_iters,
                  "hw ba early-rtol gpu exited early (conv=%d iters=%u/%u)",
                  ginfo.converged, ginfo.lm_iters, ed.max_lm_iters);
            double cf_gpu = 0.0, rmse_gpu = 0.0;
            ref_reproj_jac_f64(&rd, (const float *)pout.contents,
                               (const float *)xout.contents, sc.obs_cam,
                               sc.obs_pt, uv_noisy, res_d, NULL, NULL, NULL,
                               &cf_gpu, &rmse_gpu);
            CHECK(fabs(ginfo.cost_final - cf_gpu) <= 1e-3 + 1e-3 * cf_gpu,
                  "hw ba early-rtol cost matches output (info=%.6e true=%.6e)",
                  ginfo.cost_final, cf_gpu);
            CHECK(rel_l2_f32((const float *)pout.contents, cpu_p,
                             (size_t)ed.n_cams * 12u, NULL) < 1e-3,
                  "hw ba early-rtol pose parity vs cpu");
            CHECK(rel_l2_f32((const float *)xout.contents, cpu_x,
                             (size_t)ed.n_pts * 3u, NULL) < 1e-3,
                  "hw ba early-rtol point parity vs cpu");
            free(uv_noisy);
            free(cpu_p);
            free(cpu_x);
        }

        bm_gpu_slam_set_split(c_het, 0.0f);
        free(res_d);
        syn_ba_free(&sc);
    }

    // 4) Pillar 4: Single-CB GPU SE(3) PGO (Noiseless Fixed Point + Perturbed Loop Recovery)
    {
        syn_pgo_graph g;
        syn_pgo_make(&g, 64, 2, 0.15, 0.0, 1, 0x125104ull);
        id<MTLBuffer> pin = mk_sh(dev, g.poses_init, (size_t)g.desc.n_poses * 48u);
        id<MTLBuffer> eib = mk_sh(dev, g.edge_i, (size_t)g.desc.n_edges * 4u);
        id<MTLBuffer> ejb = mk_sh(dev, g.edge_j, (size_t)g.desc.n_edges * 4u);
        id<MTLBuffer> emb = mk_sh(dev, g.edge_meas, (size_t)g.desc.n_edges * 48u);
        id<MTLBuffer> infb = mk_sh(dev, g.edge_info, (size_t)g.desc.n_edges * 84u);
        id<MTLBuffer> pout = mk_sh(dev, NULL, (size_t)g.desc.n_poses * 48u);
        for (int m = 0; m < 2; m++) {
            bm_slam_pgo_info info;
            CHECK(bm_gpu_slam_pgo_lm_f32(
                      ctxs[m], &g.desc, (__bridge void *)pin, (__bridge void *)eib,
                      (__bridge void *)ejb, (__bridge void *)emb,
                      (__bridge void *)infb, (__bridge void *)pout, NULL, &info) == BM_OK,
                  "hw pgo %s ok", mnames[m]);
            double c_fin = ref_pgo_cost_f64(&g.desc, (const float *)pout.contents,
                                            g.edge_i, g.edge_j, g.edge_meas, g.edge_info);
            CHECK(info.cost_final < 1e-4 * info.cost_init,
                  "hw pgo %s cost drop init=%.4f fin=%.6e",
                  mnames[m], info.cost_init, info.cost_final);
            CHECK(fabs(info.cost_final - c_fin) <= 1e-5 + 1e-3 * c_fin,
                  "hw pgo %s cost parity (got=%.3e ref=%.3e)",
                  mnames[m], info.cost_final, c_fin);
            CHECK(rel_l2_f32((const float *)pout.contents, g.poses_gt,
                             (size_t)g.desc.n_poses * 12u, NULL) < 5e-4,
                  "hw pgo %s gt recovery", mnames[m]);
            CHECK(memcmp(pout.contents, g.poses_init,
                         (size_t)g.desc.n_fixed_poses * 48u) == 0,
                  "hw pgo %s anchor bit-identical", mnames[m]);
        }
        syn_pgo_free(&g);
    }

    bm_gpu_slam_free(c_gpu);
    bm_gpu_slam_free(c_auto);
    bm_gpu_slam_free(c_het);
}

static void test_hw_negative_and_breakdown(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    char msg[256];
    bm_gpu_slam *ctx = NULL;
    CHECK(bm_gpu_slam_create((__bridge void *)dev, (__bridge void *)q,
                             BM_SLAM_GPU, &ctx, msg, sizeof msg) == BM_OK,
          "create gpu neg: %s", msg);
    if (!ctx) return;

    // BA NaN -> sync BM_ERR_NONFINITE, _encode summary[3] == 1.0f
    // BA Z <= min_depth -> sync BM_ERR_RANGE, _encode summary[3] == 2.0f
    syn_ba_scene sc;
    syn_ba_make(&sc, 4, 1, 8, 2, 0, 0.01, 0.01, 0x125201ull);
    sc.desc.max_lm_iters = 3u;
    id<MTLBuffer> pin = mk_sh(dev, sc.poses_init, (size_t)sc.desc.n_cams * 48u);
    id<MTLBuffer> xin = mk_sh(dev, sc.pts_init, (size_t)sc.desc.n_pts * 12u);
    id<MTLBuffer> ocb = mk_sh(dev, sc.obs_cam, (size_t)sc.desc.n_obs * 4u);
    id<MTLBuffer> opb = mk_sh(dev, sc.obs_pt, (size_t)sc.desc.n_obs * 4u);
    id<MTLBuffer> uvb = mk_sh(dev, sc.obs_uv, (size_t)sc.desc.n_obs * 8u);
    id<MTLBuffer> pout = mk_sh(dev, NULL, (size_t)sc.desc.n_cams * 48u);
    id<MTLBuffer> xout = mk_sh(dev, NULL, (size_t)sc.desc.n_pts * 12u);
    id<MTLBuffer> sumb = mk_sh(dev, NULL, 64u);

    // Unaligned offset (2u) must fail BM_ERR_ARG
    {
        id<MTLCommandBuffer> cb = [q commandBuffer];
        CHECK(bm_gpu_slam_ba_lm_f32_encode(
                  ctx, (__bridge void *)cb, &sc.desc, (__bridge void *)pin, 2u,
                  (__bridge void *)xin, 0u, (__bridge void *)ocb, 0u,
                  (__bridge void *)opb, 0u, (__bridge void *)uvb, 0u,
                  (__bridge void *)pout, 0u, (__bridge void *)xout, 0u,
                  (__bridge void *)sumb, 0u, NULL) == BM_ERR_ARG,
              "ba encode unaligned off=2 -> BM_ERR_ARG");
    }

    // Inject NaN in obs_uv[0]
    float saved_uv = ((float *)uvb.contents)[0];
    ((float *)uvb.contents)[0] = NAN;
    CHECK(bm_gpu_slam_ba_lm_f32(
              ctx, &sc.desc, (__bridge void *)pin, (__bridge void *)xin,
              (__bridge void *)ocb, (__bridge void *)opb, (__bridge void *)uvb,
              (__bridge void *)pout, (__bridge void *)xout, NULL, NULL) == BM_ERR_NONFINITE,
          "gpu ba NaN -> BM_ERR_NONFINITE");
    {
        id<MTLCommandBuffer> cb = [q commandBuffer];
        CHECK(bm_gpu_slam_ba_lm_f32_encode(
                  ctx, (__bridge void *)cb, &sc.desc, (__bridge void *)pin, 0u,
                  (__bridge void *)xin, 0u, (__bridge void *)ocb, 0u,
                  (__bridge void *)opb, 0u, (__bridge void *)uvb, 0u,
                  (__bridge void *)pout, 0u, (__bridge void *)xout, 0u,
                  (__bridge void *)sumb, 0u, NULL) == BM_OK,
              "gpu ba NaN encode ok");
        [cb commit];
        [cb waitUntilCompleted];
        CHECK(((const float *)sumb.contents)[3] == 1.0f,
              "gpu ba NaN summary[3]==1.0f (got %.1f)", ((const float *)sumb.contents)[3]);
    }
    ((float *)uvb.contents)[0] = saved_uv;

    // Inject OOB camera index -> BM_ERR_RANGE + summary[3] == 2.0f
    uint32_t saved_oc = ((uint32_t *)ocb.contents)[0];
    ((uint32_t *)ocb.contents)[0] = 999u;
    CHECK(bm_gpu_slam_ba_lm_f32(
              ctx, &sc.desc, (__bridge void *)pin, (__bridge void *)xin,
              (__bridge void *)ocb, (__bridge void *)opb, (__bridge void *)uvb,
              (__bridge void *)pout, (__bridge void *)xout, NULL, NULL) == BM_ERR_RANGE,
          "gpu ba OOB cam -> BM_ERR_RANGE");
    {
        id<MTLCommandBuffer> cb = [q commandBuffer];
        CHECK(bm_gpu_slam_ba_lm_f32_encode(
                  ctx, (__bridge void *)cb, &sc.desc, (__bridge void *)pin, 0u,
                  (__bridge void *)xin, 0u, (__bridge void *)ocb, 0u,
                  (__bridge void *)opb, 0u, (__bridge void *)uvb, 0u,
                  (__bridge void *)pout, 0u, (__bridge void *)xout, 0u,
                  (__bridge void *)sumb, 0u, NULL) == BM_OK,
              "gpu ba OOB encode ok");
        [cb commit];
        [cb waitUntilCompleted];
        CHECK(((const float *)sumb.contents)[3] == 2.0f,
              "gpu ba OOB summary[3]==2.0f (got %.1f)", ((const float *)sumb.contents)[3]);
    }
    ((uint32_t *)ocb.contents)[0] = saved_oc;
    syn_ba_free(&sc);

    // PGO NaN & OOB edge_i breakdown checks
    syn_pgo_graph g;
    syn_pgo_make(&g, 8, 1, 0.05, 0.0, 0, 0x125202ull);
    g.desc.max_lm_iters = 3u;
    id<MTLBuffer> ppin = mk_sh(dev, g.poses_init, (size_t)g.desc.n_poses * 48u);
    id<MTLBuffer> eib = mk_sh(dev, g.edge_i, (size_t)g.desc.n_edges * 4u);
    id<MTLBuffer> ejb = mk_sh(dev, g.edge_j, (size_t)g.desc.n_edges * 4u);
    id<MTLBuffer> emb = mk_sh(dev, g.edge_meas, (size_t)g.desc.n_edges * 48u);
    id<MTLBuffer> ppout = mk_sh(dev, NULL, (size_t)g.desc.n_poses * 48u);
    float s0 = ((float *)emb.contents)[0];
    ((float *)emb.contents)[0] = NAN;
    CHECK(bm_gpu_slam_pgo_lm_f32(ctx, &g.desc, (__bridge void *)ppin,
                                 (__bridge void *)eib, (__bridge void *)ejb,
                                 (__bridge void *)emb, NULL,
                                 (__bridge void *)ppout, NULL, NULL) == BM_ERR_NONFINITE,
          "gpu pgo NaN -> BM_ERR_NONFINITE");
    {
        id<MTLCommandBuffer> cb = [q commandBuffer];
        CHECK(bm_gpu_slam_pgo_lm_f32_encode(
                  ctx, (__bridge void *)cb, &g.desc, (__bridge void *)ppin, 0u,
                  (__bridge void *)eib, 0u, (__bridge void *)ejb, 0u,
                  (__bridge void *)emb, 0u, NULL, 0u, (__bridge void *)ppout, 0u,
                  (__bridge void *)sumb, 0u, NULL) == BM_OK, "pgo NaN encode");
        [cb commit]; [cb waitUntilCompleted];
        CHECK(((const float *)sumb.contents)[3] == 1.0f, "pgo NaN summary[3]==1.0f");
    }
    ((float *)emb.contents)[0] = s0;
    uint32_t e0 = ((uint32_t *)eib.contents)[0];
    ((uint32_t *)eib.contents)[0] = 999u;
    CHECK(bm_gpu_slam_pgo_lm_f32(ctx, &g.desc, (__bridge void *)ppin,
                                 (__bridge void *)eib, (__bridge void *)ejb,
                                 (__bridge void *)emb, NULL,
                                 (__bridge void *)ppout, NULL, NULL) == BM_ERR_RANGE,
          "gpu pgo OOB edge -> BM_ERR_RANGE");
    {
        id<MTLCommandBuffer> cb = [q commandBuffer];
        CHECK(bm_gpu_slam_pgo_lm_f32_encode(
                  ctx, (__bridge void *)cb, &g.desc, (__bridge void *)ppin, 0u,
                  (__bridge void *)eib, 0u, (__bridge void *)ejb, 0u,
                  (__bridge void *)emb, 0u, NULL, 0u, (__bridge void *)ppout, 0u,
                  (__bridge void *)sumb, 0u, NULL) == BM_OK, "pgo OOB encode");
        [cb commit]; [cb waitUntilCompleted];
        CHECK(((const float *)sumb.contents)[3] == 2.0f, "pgo OOB summary[3]==2.0f");
    }
    ((uint32_t *)eib.contents)[0] = e0;
    syn_pgo_free(&g);
    bm_gpu_slam_free(ctx);
}

static void test_hw_private_buffer_matrix(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    char msg[256];
    bm_gpu_slam *c_gpu = NULL, *c_auto = NULL, *c_cpu = NULL, *c_het = NULL;
    CHECK(bm_gpu_slam_create((__bridge void *)dev, (__bridge void *)q, BM_SLAM_GPU, &c_gpu, msg, sizeof msg) == BM_OK, "priv GPU");
    CHECK(bm_gpu_slam_create((__bridge void *)dev, (__bridge void *)q, BM_SLAM_AUTO, &c_auto, msg, sizeof msg) == BM_OK, "priv AUTO");
    CHECK(bm_gpu_slam_create((__bridge void *)dev, (__bridge void *)q, BM_SLAM_CPU, &c_cpu, msg, sizeof msg) == BM_OK, "priv CPU");
    CHECK(bm_gpu_slam_create((__bridge void *)dev, (__bridge void *)q, BM_SLAM_HETERO, &c_het, msg, sizeof msg) == BM_OK, "priv HET");
    if (!c_gpu || !c_auto || !c_cpu || !c_het) return;

    // 1) Minimal 1-element IMU (B=1, N=1) — all 10 slots tested!
    {
        bm_slam_imu_desc d = {1, 1, 0.01f, 0.01f, 0.02f, 0u};
        float g[3] = {0.1f, -0.2f, 0.3f}, a[3] = {1.0f, 2.0f, -0.5f}, dt[1] = {0.01f};
        float bg[3] = {0.01f, 0.0f, -0.01f}, ba[3] = {0.02f, -0.01f, 0.0f};
        double dr_r[9], dv_r[3], dp_r[3], cov_r[81], jac_r[45];
        ref_imu_preint_f64(&d, g, a, dt, bg, ba, dr_r, dv_r, dp_r, cov_r, jac_r);

        id<MTLBuffer> sh[10] = {
            mk_sh(dev, g, 12u), mk_sh(dev, a, 12u), mk_sh(dev, dt, 4u),
            mk_sh(dev, bg, 12u), mk_sh(dev, ba, 12u), mk_sh(dev, NULL, 36u),
            mk_sh(dev, NULL, 12u), mk_sh(dev, NULL, 12u),
            mk_sh(dev, NULL, 81u * 4u), mk_sh(dev, NULL, 45u * 4u),
        };
        id<MTLBuffer> pr[10] = {
            mk_priv(dev, q, g, 12u), mk_priv(dev, q, a, 12u), mk_priv(dev, q, dt, 4u),
            mk_priv(dev, q, bg, 12u), mk_priv(dev, q, ba, 12u), mk_priv(dev, q, NULL, 36u),
            mk_priv(dev, q, NULL, 12u), mk_priv(dev, q, NULL, 12u),
            mk_priv(dev, q, NULL, 81u * 4u), mk_priv(dev, q, NULL, 45u * 4u),
        };
        // ALL-private MUST succeed on GPU and AUTO (never CPU shortcut!)
        CHECK(bm_gpu_slam_imu_preint_f32(
                  c_gpu, &d, (__bridge void *)pr[0], (__bridge void *)pr[1],
                  (__bridge void *)pr[2], (__bridge void *)pr[3], (__bridge void *)pr[4],
                  (__bridge void *)pr[5], (__bridge void *)pr[6], (__bridge void *)pr[7],
                  (__bridge void *)pr[8], (__bridge void *)pr[9], NULL, NULL) == BM_OK,
              "imu 1x1 all-private GPU ok");
        CHECK(bm_gpu_slam_imu_preint_f32(
                  c_auto, &d, (__bridge void *)pr[0], (__bridge void *)pr[1],
                  (__bridge void *)pr[2], (__bridge void *)pr[3], (__bridge void *)pr[4],
                  (__bridge void *)pr[5], (__bridge void *)pr[6], (__bridge void *)pr[7],
                  (__bridge void *)pr[8], (__bridge void *)pr[9], NULL, NULL) == BM_OK,
              "imu 1x1 all-private AUTO ok");
        float dr_got[9];
        rd_priv(dev, q, pr[5], dr_got, 36u);
        CHECK(rel_l2_f32_vs_f64(dr_got, dr_r, 9, NULL) < 1e-5, "imu 1x1 private dR exact");

        // Full-slot rejection: EVERY single slot private -> BM_ERR_ARG on CPU and HETERO
        for (int s = 0; s < 10; s++) {
            id<MTLBuffer> b[10];
            for (int i = 0; i < 10; i++) b[i] = (i == s) ? pr[i] : sh[i];
            CHECK(bm_gpu_slam_imu_preint_f32(
                      c_cpu, &d, (__bridge void *)b[0], (__bridge void *)b[1],
                      (__bridge void *)b[2], (__bridge void *)b[3], (__bridge void *)b[4],
                      (__bridge void *)b[5], (__bridge void *)b[6], (__bridge void *)b[7],
                      (__bridge void *)b[8], (__bridge void *)b[9], NULL, NULL) == BM_ERR_ARG,
                  "imu CPU reject private slot %d", s);
            CHECK(bm_gpu_slam_imu_preint_f32(
                      c_het, &d, (__bridge void *)b[0], (__bridge void *)b[1],
                      (__bridge void *)b[2], (__bridge void *)b[3], (__bridge void *)b[4],
                      (__bridge void *)b[5], (__bridge void *)b[6], (__bridge void *)b[7],
                      (__bridge void *)b[8], (__bridge void *)b[9], NULL, NULL) == BM_ERR_ARG,
                  "imu HET reject private slot %d", s);
        }
    }

    // 2) Minimal 1-element Reproj (1 cam, 1 pt, 1 obs) — all 9 slots tested!
    {
        bm_slam_reproj_desc d = {
            1, 1, 1, {500, 500, 320, 240, -0.1f, 0.02f, 0.001f, -0.001f},
            BM_SLAM_LOSS_HUBER, 1.5f, 0.05f, 0u
        };
        float pose[12] = {1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 4};
        float pt[3] = {0.3f, -0.2f, 0.5f}, uv[2] = {350.0f, 210.0f};
        uint32_t oc[1] = {0}, op[1] = {0};
        id<MTLBuffer> sh[9] = {
            mk_sh(dev, pose, 48u), mk_sh(dev, pt, 12u), mk_sh(dev, oc, 4u),
            mk_sh(dev, op, 4u), mk_sh(dev, uv, 8u), mk_sh(dev, NULL, 8u),
            mk_sh(dev, NULL, 48u), mk_sh(dev, NULL, 24u), mk_sh(dev, NULL, 4u),
        };
        id<MTLBuffer> pr[9] = {
            mk_priv(dev, q, pose, 48u), mk_priv(dev, q, pt, 12u), mk_priv(dev, q, oc, 4u),
            mk_priv(dev, q, op, 4u), mk_priv(dev, q, uv, 8u), mk_priv(dev, q, NULL, 8u),
            mk_priv(dev, q, NULL, 48u), mk_priv(dev, q, NULL, 24u), mk_priv(dev, q, NULL, 4u),
        };
        CHECK(bm_gpu_slam_reproj_jac_f32(
                  c_gpu, &d, (__bridge void *)pr[0], (__bridge void *)pr[1],
                  (__bridge void *)pr[2], (__bridge void *)pr[3], (__bridge void *)pr[4],
                  (__bridge void *)pr[5], (__bridge void *)pr[6], (__bridge void *)pr[7],
                  (__bridge void *)pr[8], NULL, NULL) == BM_OK,
              "reproj 1x1x1 all-private GPU ok");
        CHECK(bm_gpu_slam_reproj_jac_f32(
                  c_auto, &d, (__bridge void *)pr[0], (__bridge void *)pr[1],
                  (__bridge void *)pr[2], (__bridge void *)pr[3], (__bridge void *)pr[4],
                  (__bridge void *)pr[5], (__bridge void *)pr[6], (__bridge void *)pr[7],
                  (__bridge void *)pr[8], NULL, NULL) == BM_OK,
              "reproj 1x1x1 all-private AUTO ok");
        for (int s = 0; s < 9; s++) {
            id<MTLBuffer> b[9];
            for (int i = 0; i < 9; i++) b[i] = (i == s) ? pr[i] : sh[i];
            CHECK(bm_gpu_slam_reproj_jac_f32(
                      c_cpu, &d, (__bridge void *)b[0], (__bridge void *)b[1],
                      (__bridge void *)b[2], (__bridge void *)b[3], (__bridge void *)b[4],
                      (__bridge void *)b[5], (__bridge void *)b[6], (__bridge void *)b[7],
                      (__bridge void *)b[8], NULL, NULL) == BM_ERR_ARG,
                  "reproj CPU reject private slot %d", s);
            CHECK(bm_gpu_slam_reproj_jac_f32(
                      c_het, &d, (__bridge void *)b[0], (__bridge void *)b[1],
                      (__bridge void *)b[2], (__bridge void *)b[3], (__bridge void *)b[4],
                      (__bridge void *)b[5], (__bridge void *)b[6], (__bridge void *)b[7],
                      (__bridge void *)b[8], NULL, NULL) == BM_ERR_ARG,
                  "reproj HET reject private slot %d", s);
        }
    }

    // 3) Minimal BA (2 cams, 1 fixed, 1 pt, 2 obs) — all 7 slots tested!
    {
        syn_ba_scene sc;
        syn_ba_make(&sc, 2, 1, 1, 2, 0, 0.02, 0.02, 0x125303ull);
        sc.desc.max_lm_iters = 4u;
        id<MTLBuffer> sh[7] = {
            mk_sh(dev, sc.poses_init, 96u), mk_sh(dev, sc.pts_init, 12u),
            mk_sh(dev, sc.obs_cam, 8u), mk_sh(dev, sc.obs_pt, 8u),
            mk_sh(dev, sc.obs_uv, 16u), mk_sh(dev, NULL, 96u), mk_sh(dev, NULL, 12u),
        };
        id<MTLBuffer> pr[7] = {
            mk_priv(dev, q, sc.poses_init, 96u), mk_priv(dev, q, sc.pts_init, 12u),
            mk_priv(dev, q, sc.obs_cam, 8u), mk_priv(dev, q, sc.obs_pt, 8u),
            mk_priv(dev, q, sc.obs_uv, 16u), mk_priv(dev, q, NULL, 96u), mk_priv(dev, q, NULL, 12u),
        };
        CHECK(bm_gpu_slam_ba_lm_f32(
                  c_gpu, &sc.desc, (__bridge void *)pr[0], (__bridge void *)pr[1],
                  (__bridge void *)pr[2], (__bridge void *)pr[3], (__bridge void *)pr[4],
                  (__bridge void *)pr[5], (__bridge void *)pr[6], NULL, NULL) == BM_OK,
              "ba 2x1x2 all-private GPU ok");
        CHECK(bm_gpu_slam_ba_lm_f32(
                  c_auto, &sc.desc, (__bridge void *)pr[0], (__bridge void *)pr[1],
                  (__bridge void *)pr[2], (__bridge void *)pr[3], (__bridge void *)pr[4],
                  (__bridge void *)pr[5], (__bridge void *)pr[6], NULL, NULL) == BM_OK,
              "ba 2x1x2 all-private AUTO ok");
        for (int s = 0; s < 7; s++) {
            id<MTLBuffer> b[7];
            for (int i = 0; i < 7; i++) b[i] = (i == s) ? pr[i] : sh[i];
            CHECK(bm_gpu_slam_ba_lm_f32(
                      c_cpu, &sc.desc, (__bridge void *)b[0], (__bridge void *)b[1],
                      (__bridge void *)b[2], (__bridge void *)b[3], (__bridge void *)b[4],
                      (__bridge void *)b[5], (__bridge void *)b[6], NULL, NULL) == BM_ERR_ARG,
                  "ba CPU reject private slot %d", s);
            CHECK(bm_gpu_slam_ba_lm_f32(
                      c_het, &sc.desc, (__bridge void *)b[0], (__bridge void *)b[1],
                      (__bridge void *)b[2], (__bridge void *)b[3], (__bridge void *)b[4],
                      (__bridge void *)b[5], (__bridge void *)b[6], NULL, NULL) == BM_ERR_ARG,
                  "ba HET reject private slot %d", s);
        }
        syn_ba_free(&sc);
    }

    // 4) Minimal PGO (2 poses, 1 fixed, 2 edges) — all 6 slots tested!
    {
        syn_pgo_graph g;
        syn_pgo_make(&g, 2, 1, 0.05, 0.0, 1, 0x125304ull);
        g.desc.max_lm_iters = 4u;
        id<MTLBuffer> sh[6] = {
            mk_sh(dev, g.poses_init, 96u), mk_sh(dev, g.edge_i, (size_t)g.desc.n_edges * 4u),
            mk_sh(dev, g.edge_j, (size_t)g.desc.n_edges * 4u),
            mk_sh(dev, g.edge_meas, (size_t)g.desc.n_edges * 48u),
            mk_sh(dev, g.edge_info, (size_t)g.desc.n_edges * 84u),
            mk_sh(dev, NULL, 96u),
        };
        id<MTLBuffer> pr[6] = {
            mk_priv(dev, q, g.poses_init, 96u), mk_priv(dev, q, g.edge_i, (size_t)g.desc.n_edges * 4u),
            mk_priv(dev, q, g.edge_j, (size_t)g.desc.n_edges * 4u),
            mk_priv(dev, q, g.edge_meas, (size_t)g.desc.n_edges * 48u),
            mk_priv(dev, q, g.edge_info, (size_t)g.desc.n_edges * 84u),
            mk_priv(dev, q, NULL, 96u),
        };
        CHECK(bm_gpu_slam_pgo_lm_f32(
                  c_gpu, &g.desc, (__bridge void *)pr[0], (__bridge void *)pr[1],
                  (__bridge void *)pr[2], (__bridge void *)pr[3],
                  (__bridge void *)pr[4], (__bridge void *)pr[5], NULL, NULL) == BM_OK,
              "pgo 2x2 all-private GPU ok");
        CHECK(bm_gpu_slam_pgo_lm_f32(
                  c_auto, &g.desc, (__bridge void *)pr[0], (__bridge void *)pr[1],
                  (__bridge void *)pr[2], (__bridge void *)pr[3],
                  (__bridge void *)pr[4], (__bridge void *)pr[5], NULL, NULL) == BM_OK,
              "pgo 2x2 all-private AUTO ok");
        for (int s = 0; s < 6; s++) {
            id<MTLBuffer> b[6];
            for (int i = 0; i < 6; i++) b[i] = (i == s) ? pr[i] : sh[i];
            CHECK(bm_gpu_slam_pgo_lm_f32(
                      c_cpu, &g.desc, (__bridge void *)b[0], (__bridge void *)b[1],
                      (__bridge void *)b[2], (__bridge void *)b[3],
                      (__bridge void *)b[4], (__bridge void *)b[5], NULL, NULL) == BM_ERR_ARG,
                  "pgo CPU reject private slot %d", s);
            CHECK(bm_gpu_slam_pgo_lm_f32(
                      c_het, &g.desc, (__bridge void *)b[0], (__bridge void *)b[1],
                      (__bridge void *)b[2], (__bridge void *)b[3],
                      (__bridge void *)b[4], (__bridge void *)b[5], NULL, NULL) == BM_ERR_ARG,
                  "pgo HET reject private slot %d", s);
        }
        syn_pgo_free(&g);
    }

    bm_gpu_slam_free(c_gpu);
    bm_gpu_slam_free(c_auto);
    bm_gpu_slam_free(c_cpu);
    bm_gpu_slam_free(c_het);
}

static void test_hw_hetero_extreme_splits(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    char msg[256];
    bm_gpu_slam *het = NULL;
    CHECK(bm_gpu_slam_create((__bridge void *)dev, (__bridge void *)q,
                             BM_SLAM_HETERO, &het, msg, sizeof msg) == BM_OK,
          "create het extreme: %s", msg);
    if (!het) return;

    const float splits[3] = {0.01f, 0.99f, 0.0f};
    // Odd IMU batch B=513, N=31
    {
        const uint32_t B = 513, N = 31;
        rng_state rng = {0x125401ull};
        float *g = (float *)malloc((size_t)B * N * 12u);
        float *a = (float *)malloc((size_t)B * N * 12u);
        for (size_t i = 0; i < (size_t)B * N * 3u; i++) {
            g[i] = (float)rng_sym(&rng, 0.9);
            a[i] = (float)rng_sym(&rng, 6.0);
        }
        bm_slam_imu_desc d = {B, N, 0.008f, 0.01f, 0.04f, 0u};
        double *dr_r = (double *)malloc((size_t)B * 9u * sizeof(double));
        double *dv_r = (double *)malloc((size_t)B * 3u * sizeof(double));
        double *dp_r = (double *)malloc((size_t)B * 3u * sizeof(double));
        ref_imu_preint_f64(&d, g, a, NULL, NULL, NULL, dr_r, dv_r, dp_r, NULL, NULL);
        id<MTLBuffer> gb = mk_sh(dev, g, (size_t)B * N * 12u);
        id<MTLBuffer> ab = mk_sh(dev, a, (size_t)B * N * 12u);
        id<MTLBuffer> drb = mk_sh(dev, NULL, (size_t)B * 36u);
        id<MTLBuffer> dvb = mk_sh(dev, NULL, (size_t)B * 12u);
        id<MTLBuffer> dpb = mk_sh(dev, NULL, (size_t)B * 12u);
        for (int si = 0; si < 3; si++) {
            bm_gpu_slam_set_split(het, splits[si]);
            for (int rep = 0; rep < (si == 2 ? 8 : 1); rep++) {
                CHECK(bm_gpu_slam_imu_preint_f32(
                          het, &d, (__bridge void *)gb, (__bridge void *)ab,
                          NULL, NULL, NULL, (__bridge void *)drb,
                          (__bridge void *)dvb, (__bridge void *)dpb, NULL, NULL,
                          NULL, NULL) == BM_OK,
                      "imu het split=%.2f", splits[si]);
            }
            CHECK(rel_l2_f32_vs_f64((const float *)drb.contents, dr_r, (size_t)B * 9u, NULL) < 1e-4, "imu het dR %.2f", splits[si]);
            CHECK(rel_l2_f32_vs_f64((const float *)dpb.contents, dp_r, (size_t)B * 3u, NULL) < 1e-4, "imu het dp %.2f", splits[si]);
        }
        // Shape-key transition (smaller B=257)
        d.batch = 257;
        CHECK(bm_gpu_slam_imu_preint_f32(
                  het, &d, (__bridge void *)gb, (__bridge void *)ab, NULL, NULL,
                  NULL, (__bridge void *)drb, (__bridge void *)dvb,
                  (__bridge void *)dpb, NULL, NULL, NULL, NULL) == BM_OK,
              "imu het shape transition");
        free(g); free(a); free(dr_r); free(dv_r); free(dp_r);
    }

    // Odd Reproj (n_obs = 4099) & Odd BA (n_pts = 321)
    {
        syn_ba_scene sc;
        syn_ba_make(&sc, 12, 2, 321, 6, 1, 0.06, 0.08, 0x125402ull);
        const uint32_t no = sc.desc.n_obs;
        id<MTLBuffer> pin = mk_sh(dev, sc.poses_init, (size_t)sc.desc.n_cams * 48u);
        id<MTLBuffer> xin = mk_sh(dev, sc.pts_init, (size_t)sc.desc.n_pts * 12u);
        id<MTLBuffer> ocb = mk_sh(dev, sc.obs_cam, (size_t)no * 4u);
        id<MTLBuffer> opb = mk_sh(dev, sc.obs_pt, (size_t)no * 4u);
        id<MTLBuffer> uvb = mk_sh(dev, sc.obs_uv, (size_t)no * 8u);
        id<MTLBuffer> rb = mk_sh(dev, NULL, (size_t)no * 8u);
        id<MTLBuffer> pout = mk_sh(dev, NULL, (size_t)sc.desc.n_cams * 48u);
        id<MTLBuffer> xout = mk_sh(dev, NULL, (size_t)sc.desc.n_pts * 12u);

        bm_slam_reproj_desc rd = {
            sc.desc.n_cams, sc.desc.n_pts, no, sc.desc.intr,
            BM_SLAM_LOSS_CAUCHY, 2.0f, 0.05f, 0u
        };
        double *res_r = (double *)malloc((size_t)no * 2u * sizeof(double));
        ref_reproj_jac_f64(&rd, sc.poses_init, sc.pts_init, sc.obs_cam,
                           sc.obs_pt, sc.obs_uv, res_r, NULL, NULL, NULL, NULL, NULL);

        for (int si = 0; si < 3; si++) {
            bm_gpu_slam_set_split(het, splits[si]);
            CHECK(bm_gpu_slam_reproj_jac_f32(
                      het, &rd, (__bridge void *)pin, (__bridge void *)xin,
                      (__bridge void *)ocb, (__bridge void *)opb,
                      (__bridge void *)uvb, (__bridge void *)rb, NULL, NULL, NULL,
                      NULL, NULL) == BM_OK,
                  "reproj het split=%.2f", splits[si]);
            CHECK(rel_l2_f32_vs_f64((const float *)rb.contents, res_r, (size_t)no * 2u, NULL) < 1e-4,
                  "reproj het parity %.2f", splits[si]);

            bm_slam_ba_info binfo;
            CHECK(bm_gpu_slam_ba_lm_f32(
                      het, &sc.desc, (__bridge void *)pin, (__bridge void *)xin,
                      (__bridge void *)ocb, (__bridge void *)opb,
                      (__bridge void *)uvb, (__bridge void *)pout,
                      (__bridge void *)xout, NULL, &binfo) == BM_OK,
                  "ba het split=%.2f", splits[si]);
            CHECK(binfo.cost_final < binfo.cost_init * 1e-3,
                  "ba het split=%.2f cost drop", splits[si]);
        }
        free(res_r);
        syn_ba_free(&sc);
    }
    bm_gpu_slam_free(het);
}

static void test_hw_single_cb_encode_canaries(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    char msg[256];
    bm_gpu_slam *ctx = NULL;
    CHECK(bm_gpu_slam_create((__bridge void *)dev, (__bridge void *)q,
                             BM_SLAM_GPU, &ctx, msg, sizeof msg) == BM_OK,
          "create encode ctx: %s", msg);
    if (!ctx) return;

    const size_t off4 = 4u;

    // 1) IMU
    const uint32_t B = 64, N = 20;
    rng_state rng = {0x125501ull};
    float *g = (float *)malloc((size_t)B * N * 12u);
    float *a = (float *)malloc((size_t)B * N * 12u);
    for (size_t i = 0; i < (size_t)B * N * 3u; i++) {
        g[i] = (float)rng_sym(&rng, 0.8);
        a[i] = (float)rng_sym(&rng, 5.0);
    }
    bm_slam_imu_desc idesc = {B, N, 0.01f, 0.01f, 0.05f, 0u};
    double *dr_r = (double *)malloc((size_t)B * 9u * sizeof(double));
    double *dv_r = (double *)malloc((size_t)B * 3u * sizeof(double));
    double *dp_r = (double *)malloc((size_t)B * 3u * sizeof(double));
    ref_imu_preint_f64(&idesc, g, a, NULL, NULL, NULL, dr_r, dv_r, dp_r, NULL, NULL);
    id<MTLBuffer> gb = mk_sh(dev, g, (size_t)B * N * 12u);
    id<MTLBuffer> ab = mk_sh(dev, a, (size_t)B * N * 12u);
    id<MTLBuffer> drb = mk_canary(dev, off4, (size_t)B * 36u);
    id<MTLBuffer> dvb = mk_canary(dev, off4, (size_t)B * 12u);
    id<MTLBuffer> dpb = mk_canary(dev, off4, (size_t)B * 12u);
    id<MTLBuffer> isumb = mk_canary(dev, off4, BM_SLAM_IMU_SUMMARY_FLOATS * 4u);

    // 2) Reproj + 3) BA
    syn_ba_scene sc;
    syn_ba_make(&sc, 10, 2, 96, 5, 1, 0.06, 0.08, 0x125502ull);
    const uint32_t no = sc.desc.n_obs;
    bm_slam_reproj_desc rdesc = {
        sc.desc.n_cams, sc.desc.n_pts, no, sc.desc.intr,
        BM_SLAM_LOSS_HUBER, 1.5f, 0.05f, 0u
    };
    double *res_r = (double *)malloc((size_t)no * 2u * sizeof(double));
    double rc_r = 0.0, rr_r = 0.0;
    ref_reproj_jac_f64(&rdesc, sc.poses_init, sc.pts_init, sc.obs_cam,
                       sc.obs_pt, sc.obs_uv, res_r, NULL, NULL, NULL, &rc_r, &rr_r);
    id<MTLBuffer> bpin = mk_sh(dev, sc.poses_init, (size_t)sc.desc.n_cams * 48u);
    id<MTLBuffer> bxin = mk_sh(dev, sc.pts_init, (size_t)sc.desc.n_pts * 12u);
    id<MTLBuffer> ocb = mk_sh(dev, sc.obs_cam, (size_t)no * 4u);
    id<MTLBuffer> opb = mk_sh(dev, sc.obs_pt, (size_t)no * 4u);
    id<MTLBuffer> uvb = mk_sh(dev, sc.obs_uv, (size_t)no * 8u);
    id<MTLBuffer> rrb = mk_canary(dev, off4, (size_t)no * 8u);
    id<MTLBuffer> rsumb = mk_canary(dev, off4, BM_SLAM_REPROJ_SUMMARY_FLOATS * 4u);
    id<MTLBuffer> bpout = mk_canary(dev, off4, (size_t)sc.desc.n_cams * 48u);
    id<MTLBuffer> bxout = mk_canary(dev, off4, (size_t)sc.desc.n_pts * 12u);
    id<MTLBuffer> bsumb = mk_canary(dev, off4, BM_SLAM_BA_SUMMARY_FLOATS * 4u);

    // 4) PGO
    syn_pgo_graph pg;
    syn_pgo_make(&pg, 24, 1, 0.12, 0.0, 1, 0x125503ull);
    id<MTLBuffer> ppin = mk_sh(dev, pg.poses_init, (size_t)pg.desc.n_poses * 48u);
    id<MTLBuffer> eib = mk_sh(dev, pg.edge_i, (size_t)pg.desc.n_edges * 4u);
    id<MTLBuffer> ejb = mk_sh(dev, pg.edge_j, (size_t)pg.desc.n_edges * 4u);
    id<MTLBuffer> emb = mk_sh(dev, pg.edge_meas, (size_t)pg.desc.n_edges * 48u);
    id<MTLBuffer> infb = mk_sh(dev, pg.edge_info, (size_t)pg.desc.n_edges * 84u);
    id<MTLBuffer> ppout = mk_canary(dev, off4, (size_t)pg.desc.n_poses * 48u);
    id<MTLBuffer> psumb = mk_canary(dev, off4, BM_SLAM_PGO_SUMMARY_FLOATS * 4u);

    // Chain ALL 4 pillars into ONE MTLCommandBuffer!
    id<MTLCommandBuffer> cb = [q commandBuffer];
    CHECK(bm_gpu_slam_imu_preint_f32_encode(
              ctx, (__bridge void *)cb, &idesc, (__bridge void *)gb, 0u,
              (__bridge void *)ab, 0u, NULL, 0u, NULL, 0u, NULL, 0u,
              (__bridge void *)drb, off4, (__bridge void *)dvb, off4,
              (__bridge void *)dpb, off4, NULL, 0u, NULL, 0u,
              (__bridge void *)isumb, off4, NULL) == BM_OK,
          "chain encode imu ok");
    CHECK(bm_gpu_slam_reproj_jac_f32_encode(
              ctx, (__bridge void *)cb, &rdesc, (__bridge void *)bpin, 0u,
              (__bridge void *)bxin, 0u, (__bridge void *)ocb, 0u,
              (__bridge void *)opb, 0u, (__bridge void *)uvb, 0u,
              (__bridge void *)rrb, off4, NULL, 0u, NULL, 0u, NULL, 0u,
              (__bridge void *)rsumb, off4, NULL) == BM_OK,
          "chain encode reproj ok");
    CHECK(bm_gpu_slam_ba_lm_f32_encode(
              ctx, (__bridge void *)cb, &sc.desc, (__bridge void *)bpin, 0u,
              (__bridge void *)bxin, 0u, (__bridge void *)ocb, 0u,
              (__bridge void *)opb, 0u, (__bridge void *)uvb, 0u,
              (__bridge void *)bpout, off4, (__bridge void *)bxout, off4,
              (__bridge void *)bsumb, off4, NULL) == BM_OK,
          "chain encode ba ok");
    CHECK(bm_gpu_slam_pgo_lm_f32_encode(
              ctx, (__bridge void *)cb, &pg.desc, (__bridge void *)ppin, 0u,
              (__bridge void *)eib, 0u, (__bridge void *)ejb, 0u,
              (__bridge void *)emb, 0u, (__bridge void *)infb, 0u,
              (__bridge void *)ppout, off4, (__bridge void *)psumb, off4,
              NULL) == BM_OK,
          "chain encode pgo ok");

    [cb commit];
    [cb waitUntilCompleted];
    CHECK(cb.status == MTLCommandBufferStatusCompleted, "chained CB completed");

    // Verify ALL 0xA5 canaries untouched!
    check_canary(drb, off4, (size_t)B * 36u, "imu_dr");
    check_canary(dvb, off4, (size_t)B * 12u, "imu_dv");
    check_canary(dpb, off4, (size_t)B * 12u, "imu_dp");
    check_canary(isumb, off4, BM_SLAM_IMU_SUMMARY_FLOATS * 4u, "imu_sum");
    check_canary(rrb, off4, (size_t)no * 8u, "reproj_res");
    check_canary(rsumb, off4, BM_SLAM_REPROJ_SUMMARY_FLOATS * 4u, "reproj_sum");
    check_canary(bpout, off4, (size_t)sc.desc.n_cams * 48u, "ba_poses");
    check_canary(bxout, off4, (size_t)sc.desc.n_pts * 12u, "ba_pts");
    check_canary(bsumb, off4, BM_SLAM_BA_SUMMARY_FLOATS * 4u, "ba_sum");
    check_canary(ppout, off4, (size_t)pg.desc.n_poses * 48u, "pgo_poses");
    check_canary(psumb, off4, BM_SLAM_PGO_SUMMARY_FLOATS * 4u, "pgo_sum");

    // Verify exact parity & summary[3] == 0.0f across all 4 chained ops
    const float *dr_p = (const float *)((const uint8_t *)drb.contents + off4);
    const float *isum = (const float *)((const uint8_t *)isumb.contents + off4);
    const float *rr_p = (const float *)((const uint8_t *)rrb.contents + off4);
    const float *rsum = (const float *)((const uint8_t *)rsumb.contents + off4);
    const float *bp_p = (const float *)((const uint8_t *)bpout.contents + off4);
    const float *bsum = (const float *)((const uint8_t *)bsumb.contents + off4);
    const float *pp_p = (const float *)((const uint8_t *)ppout.contents + off4);
    const float *psum = (const float *)((const uint8_t *)psumb.contents + off4);

    CHECK(rel_l2_f32_vs_f64(dr_p, dr_r, (size_t)B * 9u, NULL) < 1e-4, "chain imu dR");
    CHECK(isum[3] == 0.0f, "chain imu status==0");
    CHECK(rel_l2_f32_vs_f64(rr_p, res_r, (size_t)no * 2u, NULL) < 1e-4, "chain reproj res");
    CHECK(rsum[3] == 0.0f, "chain reproj status==0");
    CHECK(fabs((double)rsum[0] - rc_r) / (rc_r + 1e-12) < 1e-4, "chain reproj cost");
    CHECK(bsum[3] == 0.0f && bsum[1] < bsum[0] * 1e-4, "chain ba converged & status==0");
    double cprl = rel_l2_f32(bp_p, sc.poses_gt, (size_t)sc.desc.n_cams * 12u, NULL);
    CHECK(cprl < 1e-4, "chain ba gt (rel_l2=%.3e)", cprl);
    CHECK(psum[3] == 0.0f && psum[1] < psum[0] * 1e-4, "chain pgo converged & status==0");
    CHECK(rel_l2_f32(pp_p, pg.poses_gt, (size_t)pg.desc.n_poses * 12u, NULL) < 5e-4, "chain pgo gt");

    free(g); free(a); free(dr_r); free(dv_r); free(dp_r); free(res_r);
    syn_ba_free(&sc);
    syn_pgo_free(&pg);
    bm_gpu_slam_free(ctx);
}

typedef struct hw_tsan_arg {
    id<MTLDevice> dev;
    id<MTLCommandQueue> q;
    bm_gpu_slam *shared_het;
    int tid;
    int fails;
} hw_tsan_arg;

static void *hw_tsan_worker(void *vp)
{
    hw_tsan_arg *a = (hw_tsan_arg *)vp;
    @autoreleasepool {
        if (a->tid == 0) {
            // Sync HETERO IMU
            const uint32_t B = 256, N = 20;
            float *g = (float *)calloc((size_t)B * N * 3u, sizeof(float));
            float *ac = (float *)calloc((size_t)B * N * 3u, sizeof(float));
            for (size_t i = 0; i < (size_t)B * N * 3u; i++) {
                g[i] = 0.03f * (float)(i % 5);
                ac[i] = 0.2f * (float)(i % 7);
            }
            bm_slam_imu_desc d = {B, N, 0.01f, 0.01f, 0.05f, 0u};
            id<MTLBuffer> gb = mk_sh(a->dev, g, (size_t)B * N * 12u);
            id<MTLBuffer> ab = mk_sh(a->dev, ac, (size_t)B * N * 12u);
            id<MTLBuffer> drb = mk_sh(a->dev, NULL, (size_t)B * 36u);
            id<MTLBuffer> dvb = mk_sh(a->dev, NULL, (size_t)B * 12u);
            id<MTLBuffer> dpb = mk_sh(a->dev, NULL, (size_t)B * 12u);
            for (int r = 0; r < 3; r++) {
                if (bm_gpu_slam_imu_preint_f32(
                        a->shared_het, &d, (__bridge void *)gb, (__bridge void *)ab,
                        NULL, NULL, NULL, (__bridge void *)drb,
                        (__bridge void *)dvb, (__bridge void *)dpb, NULL, NULL,
                        NULL, NULL) != BM_OK) a->fails++;
            }
            free(g); free(ac);
        } else if (a->tid == 1) {
            // Sync HETERO Reproj
            syn_ba_scene sc;
            syn_ba_make(&sc, 8, 2, 128, 4, 1, 0.05, 0.05, 0x7001ull);
            bm_slam_reproj_desc rd = {
                sc.desc.n_cams, sc.desc.n_pts, sc.desc.n_obs, sc.desc.intr,
                BM_SLAM_LOSS_HUBER, 1.5f, 0.05f, 0u
            };
            id<MTLBuffer> pb = mk_sh(a->dev, sc.poses_init, (size_t)sc.desc.n_cams * 48u);
            id<MTLBuffer> xb = mk_sh(a->dev, sc.pts_init, (size_t)sc.desc.n_pts * 12u);
            id<MTLBuffer> ocb = mk_sh(a->dev, sc.obs_cam, (size_t)sc.desc.n_obs * 4u);
            id<MTLBuffer> opb = mk_sh(a->dev, sc.obs_pt, (size_t)sc.desc.n_obs * 4u);
            id<MTLBuffer> uvb = mk_sh(a->dev, sc.obs_uv, (size_t)sc.desc.n_obs * 8u);
            id<MTLBuffer> rb = mk_sh(a->dev, NULL, (size_t)sc.desc.n_obs * 8u);
            for (int r = 0; r < 3; r++) {
                if (bm_gpu_slam_reproj_jac_f32(
                        a->shared_het, &rd, (__bridge void *)pb, (__bridge void *)xb,
                        (__bridge void *)ocb, (__bridge void *)opb,
                        (__bridge void *)uvb, (__bridge void *)rb, NULL, NULL, NULL,
                        NULL, NULL) != BM_OK) a->fails++;
            }
            syn_ba_free(&sc);
        } else if (a->tid == 2) {
            // Async _encode BA on own CB using shared handle's scratch pool
            syn_ba_scene sc;
            syn_ba_make(&sc, 8, 2, 64, 4, 1, 0.05, 0.05, 0x7002ull);
            sc.desc.max_lm_iters = 5u;
            id<MTLBuffer> pin = mk_sh(a->dev, sc.poses_init, (size_t)sc.desc.n_cams * 48u);
            id<MTLBuffer> xin = mk_sh(a->dev, sc.pts_init, (size_t)sc.desc.n_pts * 12u);
            id<MTLBuffer> ocb = mk_sh(a->dev, sc.obs_cam, (size_t)sc.desc.n_obs * 4u);
            id<MTLBuffer> opb = mk_sh(a->dev, sc.obs_pt, (size_t)sc.desc.n_obs * 4u);
            id<MTLBuffer> uvb = mk_sh(a->dev, sc.obs_uv, (size_t)sc.desc.n_obs * 8u);
            id<MTLBuffer> pout = mk_sh(a->dev, NULL, (size_t)sc.desc.n_cams * 48u);
            id<MTLBuffer> xout = mk_sh(a->dev, NULL, (size_t)sc.desc.n_pts * 12u);
            for (int r = 0; r < 3; r++) {
                id<MTLCommandBuffer> cb = [a->q commandBuffer];
                if (bm_gpu_slam_ba_lm_f32_encode(
                        a->shared_het, (__bridge void *)cb, &sc.desc,
                        (__bridge void *)pin, 0u, (__bridge void *)xin, 0u,
                        (__bridge void *)ocb, 0u, (__bridge void *)opb, 0u,
                        (__bridge void *)uvb, 0u, (__bridge void *)pout, 0u,
                        (__bridge void *)xout, 0u, NULL, 0u, NULL) != BM_OK) a->fails++;
                [cb commit]; [cb waitUntilCompleted];
            }
            syn_ba_free(&sc);
        } else {
            // Async _encode PGO on own CB using shared handle's scratch pool
            syn_pgo_graph g;
            syn_pgo_make(&g, 20, 1, 0.08, 0.0, 1, 0x7003ull);
            g.desc.max_lm_iters = 5u;
            id<MTLBuffer> pin = mk_sh(a->dev, g.poses_init, (size_t)g.desc.n_poses * 48u);
            id<MTLBuffer> eib = mk_sh(a->dev, g.edge_i, (size_t)g.desc.n_edges * 4u);
            id<MTLBuffer> ejb = mk_sh(a->dev, g.edge_j, (size_t)g.desc.n_edges * 4u);
            id<MTLBuffer> emb = mk_sh(a->dev, g.edge_meas, (size_t)g.desc.n_edges * 48u);
            id<MTLBuffer> infb = mk_sh(a->dev, g.edge_info, (size_t)g.desc.n_edges * 84u);
            id<MTLBuffer> pout = mk_sh(a->dev, NULL, (size_t)g.desc.n_poses * 48u);
            for (int r = 0; r < 3; r++) {
                id<MTLCommandBuffer> cb = [a->q commandBuffer];
                if (bm_gpu_slam_pgo_lm_f32_encode(
                        a->shared_het, (__bridge void *)cb, &g.desc,
                        (__bridge void *)pin, 0u, (__bridge void *)eib, 0u,
                        (__bridge void *)ejb, 0u, (__bridge void *)emb, 0u,
                        (__bridge void *)infb, 0u, (__bridge void *)pout, 0u,
                        NULL, 0u, NULL) != BM_OK) a->fails++;
                [cb commit]; [cb waitUntilCompleted];
            }
            syn_pgo_free(&g);
        }
    }
    return NULL;
}

static void test_hw_tsan_stress(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    char msg[256];
    bm_gpu_slam *shared = NULL;
    CHECK(bm_gpu_slam_create((__bridge void *)dev, (__bridge void *)q,
                             BM_SLAM_HETERO, &shared, msg, sizeof msg) == BM_OK,
          "create shared tsan ctx: %s", msg);
    if (!shared) return;
    pthread_t th[4];
    hw_tsan_arg args[4];
    for (int i = 0; i < 4; i++) {
        args[i].dev = dev; args[i].q = q; args[i].shared_het = shared;
        args[i].tid = i; args[i].fails = 0;
        pthread_create(&th[i], NULL, hw_tsan_worker, &args[i]);
    }
    for (int i = 0; i < 4; i++) {
        pthread_join(th[i], NULL);
        CHECK(args[i].fails == 0, "hw tsan thread %d fails=%d", i, args[i].fails);
    }
    bm_gpu_slam_free(shared);
}

int main(int argc, char **argv)
{
    if (argc > 1 && strcmp(argv[1], "hw") == 0) {
        @autoreleasepool {
            id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
            if (dev == nil) {
                fprintf(stderr, "no Metal device available\n");
                return 77;
            }
            id<MTLCommandQueue> q = [dev newCommandQueue];
            test_hw_all_pillars_parity(dev, q);
            test_hw_negative_and_breakdown(dev, q);
            test_hw_private_buffer_matrix(dev, q);
            test_hw_hetero_extreme_splits(dev, q);
            test_hw_single_cb_encode_canaries(dev, q);
            test_hw_tsan_stress(dev, q);
        }
        if (g_fails != 0) {
            fprintf(stderr, "slam_hw: %d failure(s)\n", g_fails);
            return 1;
        }
        printf("slam_hw: all checks passed\n");
        return 0;
    }

    test_validators_and_negatives();
    test_lie_group_proofs();
    test_pillar1_imu_cpu();
    test_pillar2_reproj_cpu();
    test_pillar3_ba_cpu();
    test_pillar4_pgo_cpu();
    test_cpu_tsan_stress();

    if (g_fails != 0) {
        fprintf(stderr, "test_slam: %d failure(s)\n", g_fails);
        return 1;
    }
    printf("test_slam: all non-hw checks passed\n");
    return 0;
}
