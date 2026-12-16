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

#include <baremetal/mcmc.h>
#include <baremetal/status.h>
#include <baremetal/timing.h>

#define MCMCVS_CPU_THREADS 10u
#define MCMCVS_TRIAL_SAMPLES 3
#define MCMCVS_TRIAL_WARM_NS 15000000ull
#define MCMCVS_SPIN_TIMEOUT_NS 60000000000ull
#define MCMCVS_MAX_CANDS 8
// Keep total case allocations safely inside 24 GiB unified memory.
#define MCMCVS_MAX_RAM_BYTES (6ull << 30)
#define MCMCVS_PI_D 3.14159265358979323846264338327950288

typedef enum mcmcvs_kind {
    MVS_GPU_HMC_MVN = 0,
    MVS_HETERO_HMC_LOGREG = 1,
    MVS_HETERO_NUTS = 2,
    MVS_GPU_SVGD = 3,
    MVS_GPU_PT_MALA = 4,
    MVS_HETERO_DIAG = 5,
} mcmcvs_kind;

typedef enum mcmcvs_cand {
    MC_ACC_CBLAS = 0,
    MC_GCD_10C = 1,
    MC_CPU_1T = 2,
    MC_VDSP_10C = 3,
    MC_VDSP_1T = 4,
    MC_MPSG_L1 = 5,
    MC_MPSG_L0 = 6,
    MC_MPSG_EX_L1 = 7,
    MC_MPSG_EX_L0 = 8,
} mcmcvs_cand;

static id<MTLDevice> g_mvs_dev;
static id<MTLCommandQueue> g_mvs_q;
static id<MTLSharedEvent> g_mvs_ev;
static uint64_t g_mvs_sig;

static bm_status mvs_open_metal(char *message, size_t message_size)
{
    if (g_mvs_dev != nil) {
        return BM_OK;
    }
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
    g_mvs_dev = dev;
    g_mvs_q = q;
    g_mvs_ev = ev;
    return BM_OK;
}

static inline int is_mpsg_cand(mcmcvs_cand c)
{
    return c >= MC_MPSG_L1 && c <= MC_MPSG_EX_L0;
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

static inline double rng_norm(uint64_t *s)
{
    double u1 = rng_u01(s);
    if (u1 < 1e-15) u1 = 1e-15;
    double u2 = rng_u01(s);
    return sqrt(-2.0 * log(u1)) * cos(2.0 * MCMCVS_PI_D * u2);
}

static int cmp_double(const void *a, const void *b)
{
    double x = *(const double *)a;
    double y = *(const double *)b;
    return (x > y) - (x < y);
}

static int cmp_float(const void *a, const void *b)
{
    float x = *(const float *)a;
    float y = *(const float *)b;
    return (x > y) - (x < y);
}

static double shown_4g(double ns)
{
    char buf[64];
    snprintf(buf, sizeof buf, "%.4g", ns);
    return strtod(buf, NULL);
}

static inline uint32_t next_pow2_u32(uint32_t v)
{
    if (v <= 1u) return 1u;
    v--;
    v |= v >> 1;
    v |= v >> 2;
    v |= v >> 4;
    v |= v >> 8;
    v |= v >> 16;
    return v + 1u;
}

static id<MTLBuffer> alloc_shared(size_t bytes)
{
    size_t sz = bytes > 64u ? bytes : 64u;
    return [g_mvs_dev newBufferWithLength:sz
                                  options:MTLResourceStorageModeShared];
}

static bm_status wait_mps_cb(MPSCommandBuffer *mcb)
{
    const uint64_t sig = ++g_mvs_sig;
    [mcb encodeSignalEvent:g_mvs_ev value:sig];
    [mcb commit];
    const uint64_t t0 = bm_cpu_now_ns();
    while (g_mvs_ev.signaledValue < sig) {
        if (bm_cpu_now_ns() - t0 > MCMCVS_SPIN_TIMEOUT_NS) {
            [mcb waitUntilCompleted];
            break;
        }
        __asm__ volatile("yield");
    }
    return mcb.status == MTLCommandBufferStatusError ? BM_ERR_GPU : BM_OK;
}

// ---------------------------------------------------------------------------
// Exact Philox4x32-10 PRNG + Strict && Verification Helpers
// ---------------------------------------------------------------------------

static inline void mvs_philox4x32_10(uint32_t c0, uint32_t c1, uint32_t c2,
                                     uint32_t c3, uint32_t k0, uint32_t k1,
                                     uint32_t out[4])
{
    for (uint32_t s = 0u; s < 10u; s++) {
        uint64_t p0 = (uint64_t)0xD2511F53u * (uint64_t)c0;
        uint64_t p1 = (uint64_t)0xCD9E8D57u * (uint64_t)c2;
        uint32_t hi0 = (uint32_t)(p0 >> 32), lo0 = (uint32_t)p0;
        uint32_t hi1 = (uint32_t)(p1 >> 32), lo1 = (uint32_t)p1;
        c0 = hi1 ^ c1 ^ k0;
        c1 = lo1;
        c2 = hi0 ^ c3 ^ k1;
        c3 = lo0;
        k0 += 0x9E3779B9u;
        k1 += 0xBB67AE85u;
    }
    out[0] = c0;
    out[1] = c1;
    out[2] = c2;
    out[3] = c3;
}

static inline float mvs_u01_f32(uint32_t r)
{
    return fmaf((float)(r >> 9), 0x1.0p-23f, 0x1.0p-24f);
}

static inline void mvs_bm4_f32(const uint32_t r[4], float z[4])
{
    float u0 = mvs_u01_f32(r[0]), u1 = mvs_u01_f32(r[1]);
    float u2 = mvs_u01_f32(r[2]), u3 = mvs_u01_f32(r[3]);
    float r0 = sqrtf(-2.0f * logf(u0));
    float r1 = sqrtf(-2.0f * logf(u2));
    const float tp = 6.28318530717958647692f;
    z[0] = r0 * cosf(tp * u1);
    z[1] = r0 * sinf(tp * u1);
    z[2] = r1 * cosf(tp * u3);
    z[3] = r1 * sinf(tp * u3);
}

static inline void mvs_bm4_f64(const uint32_t r[4], double z[4])
{
    double u0 = (double)mvs_u01_f32(r[0]), u1 = (double)mvs_u01_f32(r[1]);
    double u2 = (double)mvs_u01_f32(r[2]), u3 = (double)mvs_u01_f32(r[3]);
    double r0 = sqrt(-2.0 * log(u0));
    double r1 = sqrt(-2.0 * log(u2));
    const double tp = 2.0 * MCMCVS_PI_D;
    z[0] = r0 * cos(tp * u1);
    z[1] = r0 * sin(tp * u1);
    z[2] = r1 * cos(tp * u3);
    z[3] = r1 * sin(tp * u3);
}

static inline double mvs_log_add_exp_d(double a, double b)
{
    if (a == -INFINITY) return b;
    if (b == -INFINITY) return a;
    double hi = a > b ? a : b;
    return hi + log1p(exp(-fabs(a - b)));
}

static inline float mvs_log_add_exp_f(float a, float b)
{
    if (a == -INFINITY) return b;
    if (b == -INFINITY) return a;
    float hi = a > b ? a : b;
    return hi + log1pf(expf(-fabsf(a - b)));
}

// Strict && check: requires finite values AND BOTH rel_l2 <= tol_rel AND
// max_abs <= tol_abs * max(1.0, max_ref).
static void check_vec_strict(const float *got, const double *ref, size_t n,
                             double tol_rel, double tol_abs_scale, int *pass,
                             double *rel_out, double *max_out)
{
    double e2 = 0.0, r2 = 0.0, ma = 0.0, mr = 0.0;
    for (size_t i = 0u; i < n; i++) {
        double g = (double)got[i];
        double r = ref[i];
        if (!isfinite(g) || !isfinite(r)) {
            *pass = 0;
            *rel_out = INFINITY;
            *max_out = INFINITY;
            return;
        }
        double df = fabs(g - r);
        e2 += df * df;
        r2 += r * r;
        if (df > ma) ma = df;
        double ar = fabs(r);
        if (ar > mr) mr = ar;
    }
    double rl = sqrt(e2) / (sqrt(r2) + 1e-12);
    double abs_lim = tol_abs_scale * (mr > 1.0 ? mr : 1.0);
    *rel_out = rl;
    *max_out = ma;
    *pass = (rl <= tol_rel) && (ma <= abs_lim);
}

static void make_spd_prec(uint32_t D, uint64_t *seed, float *P_out)
{
    double *A = (double *)malloc((size_t)D * D * sizeof(double));
    double *P = (double *)calloc((size_t)D * D, sizeof(double));
    if (!A || !P) {
        free(A);
        free(P);
        return;
    }
    for (size_t i = 0u; i < (size_t)D * D; i++) {
        A[i] = 0.30 * rng_norm(seed);
    }
    for (uint32_t i = 0u; i < D; i++) {
        P[(size_t)i * D + i] = 1.6;
        for (uint32_t j = 0u; j <= i; j++) {
            double s = 0.0;
            for (uint32_t k = 0u; k < D; k++) {
                s += A[(size_t)k * D + i] * A[(size_t)k * D + j];
            }
            double v = (i == j ? 1.6 : 0.0) + s / (double)D;
            P[(size_t)i * D + j] = v;
            P[(size_t)j * D + i] = v;
        }
    }
    for (size_t i = 0u; i < (size_t)D * D; i++) {
        P_out[i] = (float)P[i];
    }
    free(A);
    free(P);
}

// ---------------------------------------------------------------------------
// Independent Pure-Double References (Parallelized via GCD for Fast Prepare)
// ---------------------------------------------------------------------------

static double ref_mvn_pot_d(uint32_t D, const float *mu, const float *prec,
                            const double *q, double *g)
{
    double r[256];
    for (uint32_t j = 0u; j < D; j++) r[j] = mu ? (q[j] - (double)mu[j]) : q[j];
    double u = 0.0;
    for (uint32_t row = 0u; row < D; row++) {
        double s = 0.0;
        const float *pr = prec + (size_t)row * D;
        for (uint32_t k = 0u; k < D; k++) s += (double)pr[k] * r[k];
        g[row] = s;
        u += 0.5 * r[row] * s;
    }
    return u;
}

static void ref_logreg_batch_d(uint32_t C, uint32_t D, uint32_t N, double pp,
                               const double *X_d, const double *y_d,
                               const double *Q, double *U, double *G,
                               double *Z_buf, dispatch_queue_t dq)
{
    cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans, (int)C, (int)N, (int)D,
                1.0, Q, (int)D, X_d, (int)D, 0.0, Z_buf, (int)N);
    dispatch_apply(MCMCVS_CPU_THREADS, dq, ^(size_t part) {
        uint32_t c0 = (uint32_t)(((uint64_t)C * part) / MCMCVS_CPU_THREADS);
        uint32_t c1 =
            (uint32_t)(((uint64_t)C * (part + 1u)) / MCMCVS_CPU_THREADS);
        for (uint32_t c = c0; c < c1; c++) {
            double *zr = Z_buf + (size_t)c * N;
            double us = 0.0;
            for (uint32_t i = 0u; i < N; i++) {
                double z = zr[i];
                double sp = z >= 0.0 ? (z + log1p(exp(-z))) : log1p(exp(z));
                double sig = z >= 0.0 ? (1.0 / (1.0 + exp(-z)))
                                      : (exp(z) / (1.0 + exp(z)));
                double yi = y_d[i];
                us += sp - yi * z;
                zr[i] = sig - yi;
            }
            const double *qc = Q + (size_t)c * D;
            double q2 = 0.0;
            for (uint32_t j = 0u; j < D; j++) q2 += qc[j] * qc[j];
            U[c] = us + 0.5 * pp * q2;
        }
    });
    cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, (int)C, (int)D,
                (int)N, 1.0, Z_buf, (int)N, X_d, (int)D, 0.0, G, (int)D);
    cblas_daxpy((int)((size_t)C * D), pp, Q, 1, G, 1);
}

static double ref_gmm_pot_d(uint32_t D, uint32_t K, const float *means,
                            const float *iv, const float *lw, const double *q,
                            double *g)
{
    double ell[32];
    double max_e = -INFINITY;
    for (uint32_t k = 0u; k < K; k++) {
        const float *mk = means + (size_t)k * D;
        double d2 = 0.0;
        for (uint32_t j = 0u; j < D; j++) {
            double df = q[j] - (double)mk[j];
            d2 += df * df;
        }
        double tau = iv ? (double)iv[k] : 1.0;
        double w0 = lw ? (double)lw[k] : 0.0;
        ell[k] = w0 + 0.5 * (double)D * log(tau) - 0.5 * tau * d2;
        if (ell[k] > max_e) max_e = ell[k];
    }
    double se = 0.0;
    for (uint32_t k = 0u; k < K; k++) {
        ell[k] = exp(ell[k] - max_e);
        se += ell[k];
    }
    for (uint32_t j = 0u; j < D; j++) g[j] = 0.0;
    for (uint32_t k = 0u; k < K; k++) {
        double tau = iv ? (double)iv[k] : 1.0;
        double coeff = (ell[k] / se) * tau;
        const float *mk = means + (size_t)k * D;
        for (uint32_t j = 0u; j < D; j++) g[j] += coeff * (q[j] - (double)mk[j]);
    }
    return -(max_e + log(se));
}

static void ref_hmc_mvn_f64(uint32_t C, uint32_t D, uint32_t draws, uint32_t L,
                            float dt_f, uint64_t seed, const float *mu,
                            const float *prec, const float *im,
                            const float *q_init, double *q_out, double *acc_out)
{
    const uint32_t k0 = (uint32_t)seed, k1 = (uint32_t)(seed >> 32);
    const double dt = (double)dt_f;
    dispatch_queue_t dq =
        dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0);
    dispatch_apply(MCMCVS_CPU_THREADS, dq, ^(size_t part) {
        uint32_t c0 = (uint32_t)(((uint64_t)C * part) / MCMCVS_CPU_THREADS);
        uint32_t c1 =
            (uint32_t)(((uint64_t)C * (part + 1u)) / MCMCVS_CPU_THREADS);
        double q[256], g[256], qp[256], gp[256], pm[256];
        for (uint32_t c = c0; c < c1; c++) {
            for (uint32_t j = 0u; j < D; j++)
                q[j] = (double)q_init[(size_t)c * D + j];
            double uc = ref_mvn_pot_d(D, mu, prec, q, g);
            double as = 0.0;
            for (uint32_t s = 0u; s < draws; s++) {
                double ke0 = 0.0;
                for (uint32_t b = 0u; b < (D + 3u) / 4u; b++) {
                    uint32_t pr[4];
                    double z[4];
                    mvs_philox4x32_10(c, s, 0u, b, k0, k1, pr);
                    mvs_bm4_f64(pr, z);
                    for (uint32_t w = 0u; w < 4u && b * 4u + w < D; w++) {
                        uint32_t j = b * 4u + w;
                        double imv = im ? (double)im[j] : 1.0;
                        pm[j] = z[w] / sqrt(imv);
                        ke0 += 0.5 * z[w] * z[w];
                    }
                }
                double h0 = uc + ke0;
                for (uint32_t j = 0u; j < D; j++) {
                    qp[j] = q[j];
                    pm[j] -= 0.5 * dt * g[j];
                }
                double up = uc;
                for (uint32_t lf = 0u; lf < L; lf++) {
                    for (uint32_t j = 0u; j < D; j++) {
                        double imv = im ? (double)im[j] : 1.0;
                        qp[j] += dt * imv * pm[j];
                    }
                    up = ref_mvn_pot_d(D, mu, prec, qp, gp);
                    double kick = (lf + 1u < L) ? -dt : -0.5 * dt;
                    for (uint32_t j = 0u; j < D; j++) pm[j] += kick * gp[j];
                }
                double ke1 = 0.0;
                for (uint32_t j = 0u; j < D; j++) {
                    double imv = im ? (double)im[j] : 1.0;
                    ke1 += 0.5 * imv * pm[j] * pm[j];
                }
                double dh = (up + ke1) - h0;
                int dv = (!isfinite(up + ke1) || !isfinite(dh) || dh > 1000.0);
                double al = dv ? 0.0 : (dh <= 0.0 ? 1.0 : exp(-dh));
                int acc = 0;
                if (!dv) {
                    uint32_t ur[4];
                    mvs_philox4x32_10(c, s, 1u, 0u, k0, k1, ur);
                    double u_mh = (double)mvs_u01_f32(ur[0]);
                    acc = (dh <= 0.0 || log(u_mh) < -dh);
                }
                if (acc) {
                    memcpy(q, qp, D * sizeof(double));
                    memcpy(g, gp, D * sizeof(double));
                    uc = up;
                }
                as += al;
            }
            for (uint32_t j = 0u; j < D; j++) q_out[(size_t)c * D + j] = q[j];
            acc_out[c] = as / (double)draws;
        }
    });
}

static bm_status ref_hmc_logreg_f64(uint32_t C, uint32_t D, uint32_t N,
                                    uint32_t draws, uint32_t L, float dt_f,
                                    float pp_f, uint64_t seed, const float *X,
                                    const float *y, const float *q_init,
                                    double *q_out, double *acc_out)
{
    const uint32_t k0 = (uint32_t)seed, k1 = (uint32_t)(seed >> 32);
    const double dt = (double)dt_f, pp = (double)pp_f;
    const size_t cd = (size_t)C * D, nd = (size_t)N * D, cn = (size_t)C * N;
    double *X_d = (double *)malloc(nd * sizeof(double));
    double *y_d = (double *)malloc(N * sizeof(double));
    double *Q = (double *)malloc(cd * sizeof(double));
    double *G = (double *)malloc(cd * sizeof(double));
    double *Qp = (double *)malloc(cd * sizeof(double));
    double *Gp = (double *)malloc(cd * sizeof(double));
    double *Pm = (double *)malloc(cd * sizeof(double));
    double *Z_buf = (double *)malloc(cn * sizeof(double));
    double *Uc = (double *)malloc(C * sizeof(double));
    double *Up = (double *)malloc(C * sizeof(double));
    double *Ke0 = (double *)malloc(C * sizeof(double));
    if (!X_d || !y_d || !Q || !G || !Qp || !Gp || !Pm || !Z_buf || !Uc || !Up ||
        !Ke0) {
        free(X_d); free(y_d); free(Q); free(G); free(Qp); free(Gp); free(Pm);
        free(Z_buf); free(Uc); free(Up); free(Ke0);
        return BM_ERR_MEMORY;
    }
    for (size_t i = 0u; i < nd; i++) X_d[i] = (double)X[i];
    for (uint32_t i = 0u; i < N; i++) y_d[i] = (double)y[i];
    for (size_t i = 0u; i < cd; i++) Q[i] = (double)q_init[i];
    memset(acc_out, 0, C * sizeof(double));

    dispatch_queue_t dq =
        dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0);
    ref_logreg_batch_d(C, D, N, pp, X_d, y_d, Q, Uc, G, Z_buf, dq);

    for (uint32_t s = 0u; s < draws; s++) {
        dispatch_apply(MCMCVS_CPU_THREADS, dq, ^(size_t part) {
            uint32_t c0 = (uint32_t)(((uint64_t)C * part) / MCMCVS_CPU_THREADS);
            uint32_t c1 =
                (uint32_t)(((uint64_t)C * (part + 1u)) / MCMCVS_CPU_THREADS);
            for (uint32_t c = c0; c < c1; c++) {
                double *pm = Pm + (size_t)c * D;
                double *qp = Qp + (size_t)c * D;
                const double *qc = Q + (size_t)c * D;
                const double *gc = G + (size_t)c * D;
                double ke = 0.0;
                for (uint32_t b = 0u; b < (D + 3u) / 4u; b++) {
                    uint32_t pr[4];
                    double z[4];
                    mvs_philox4x32_10(c, s, 0u, b, k0, k1, pr);
                    mvs_bm4_f64(pr, z);
                    for (uint32_t w = 0u; w < 4u && b * 4u + w < D; w++) {
                        uint32_t j = b * 4u + w;
                        pm[j] = z[w];
                        ke += 0.5 * z[w] * z[w];
                    }
                }
                Ke0[c] = ke;
                for (uint32_t j = 0u; j < D; j++) {
                    qp[j] = qc[j];
                    pm[j] -= 0.5 * dt * gc[j];
                }
            }
        });
        for (uint32_t lf = 0u; lf < L; lf++) {
            cblas_daxpy((int)cd, dt, Pm, 1, Qp, 1);
            ref_logreg_batch_d(C, D, N, pp, X_d, y_d, Qp, Up, Gp, Z_buf, dq);
            cblas_daxpy((int)cd, (lf + 1u < L) ? -dt : -0.5 * dt, Gp, 1, Pm, 1);
        }
        dispatch_apply(MCMCVS_CPU_THREADS, dq, ^(size_t part) {
            uint32_t c0 = (uint32_t)(((uint64_t)C * part) / MCMCVS_CPU_THREADS);
            uint32_t c1 =
                (uint32_t)(((uint64_t)C * (part + 1u)) / MCMCVS_CPU_THREADS);
            for (uint32_t c = c0; c < c1; c++) {
                const double *pm = Pm + (size_t)c * D;
                double ke1 = 0.0;
                for (uint32_t j = 0u; j < D; j++) ke1 += 0.5 * pm[j] * pm[j];
                double dh = (Up[c] + ke1) - (Uc[c] + Ke0[c]);
                int dv = (!isfinite(Up[c] + ke1) || !isfinite(dh) || dh > 1000.0);
                double al = dv ? 0.0 : (dh <= 0.0 ? 1.0 : exp(-dh));
                int acc = 0;
                if (!dv) {
                    uint32_t ur[4];
                    mvs_philox4x32_10(c, s, 1u, 0u, k0, k1, ur);
                    double u_mh = (double)mvs_u01_f32(ur[0]);
                    acc = (dh <= 0.0 || log(u_mh) < -dh);
                }
                if (acc) {
                    memcpy(Q + (size_t)c * D, Qp + (size_t)c * D,
                           D * sizeof(double));
                    memcpy(G + (size_t)c * D, Gp + (size_t)c * D,
                           D * sizeof(double));
                    Uc[c] = Up[c];
                }
                acc_out[c] += al;
            }
        });
    }
    memcpy(q_out, Q, cd * sizeof(double));
    for (uint32_t c = 0u; c < C; c++) acc_out[c] /= (double)draws;
    free(X_d); free(y_d); free(Q); free(G); free(Qp); free(Gp); free(Pm);
    free(Z_buf); free(Uc); free(Up); free(Ke0);
    return BM_OK;
}

static bm_status ref_nuts_mvn_f64(uint32_t C, uint32_t D, uint32_t draws,
                                  uint32_t max_d, float dt_f, uint64_t seed,
                                  const float *mu, const float *prec,
                                  const float *q_init, double *q_out,
                                  double *acc_out, uint32_t *dep_out)
{
    const uint32_t k0 = (uint32_t)seed, k1 = (uint32_t)(seed >> 32);
    const double dt = (double)dt_f;
    __block int ref_oom = 0;
    dispatch_queue_t dq =
        dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0);
    dispatch_apply(MCMCVS_CPU_THREADS, dq, ^(size_t part) {
        uint32_t c0 = (uint32_t)(((uint64_t)C * part) / MCMCVS_CPU_THREADS);
        uint32_t c1 =
            (uint32_t)(((uint64_t)C * (part + 1u)) / MCMCVS_CPU_THREADS);
        double q[256], g[256], qm[256], pm[256], gm[256], qp[256], pp[256],
            gp[256], qpr[256], gpr[256], subq[256], subg[256], cq[256], cp[256],
            cg[256];
        double *ckq = (double *)malloc((size_t)max_d * D * sizeof(double));
        double *ckp = (double *)malloc((size_t)max_d * D * sizeof(double));
        if (!ckq || !ckp) {
            __atomic_store_n(&ref_oom, 1, __ATOMIC_RELEASE);
            free(ckq);
            free(ckp);
            return;
        }
        for (uint32_t c = c0; c < c1; c++) {
            for (uint32_t j = 0u; j < D; j++)
                q[j] = (double)q_init[(size_t)c * D + j];
            double uc = ref_mvn_pot_d(D, mu, prec, q, g);
            double acc_s = 0.0;
            uint32_t last_dep = 0u;
            for (uint32_t s = 0u; s < draws; s++) {
                double ke0 = 0.0;
                for (uint32_t b = 0u; b < (D + 3u) / 4u; b++) {
                    uint32_t pr[4];
                    double z[4];
                    mvs_philox4x32_10(c, s, 0u, b, k0, k1, pr);
                    mvs_bm4_f64(pr, z);
                    for (uint32_t w = 0u; w < 4u && b * 4u + w < D; w++) {
                        uint32_t j = b * 4u + w;
                        pm[j] = z[w];
                        ke0 += 0.5 * z[w] * z[w];
                    }
                }
                double h0 = uc + ke0;
                memcpy(qm, q, D * sizeof(double));
                memcpy(gm, g, D * sizeof(double));
                memcpy(qp, q, D * sizeof(double));
                memcpy(pp, pm, D * sizeof(double));
                memcpy(gp, g, D * sizeof(double));
                memcpy(qpr, q, D * sizeof(double));
                memcpy(gpr, g, D * sizeof(double));
                double upr = uc, lsw = 0.0, asum = 0.0;
                uint32_t na = 0u, tdep = 0u;
                for (uint32_t dep = 0u; dep < max_d; dep++) {
                    uint32_t dr[4];
                    mvs_philox4x32_10(c, s, 2u, dep, k0, k1, dr);
                    int dir = (dr[0] & 1u) ? 1 : -1;
                    double sdt = dir > 0 ? dt : -dt;
                    memcpy(cq, dir > 0 ? qp : qm, D * sizeof(double));
                    memcpy(cp, dir > 0 ? pp : pm, D * sizeof(double));
                    memcpy(cg, dir > 0 ? gp : gm, D * sizeof(double));
                    double slw = -INFINITY, su = uc;
                    int sdiv = 0, sturn = 0;
                    for (uint32_t k = 0u; k < (1u << dep); k++) {
                        for (uint32_t j = 0u; j < D; j++) {
                            cp[j] -= 0.5 * sdt * cg[j];
                            cq[j] += sdt * cp[j];
                        }
                        double un = ref_mvn_pot_d(D, mu, prec, cq, cg);
                        double ke = 0.0;
                        for (uint32_t j = 0u; j < D; j++) {
                            cp[j] -= 0.5 * sdt * cg[j];
                            ke += 0.5 * cp[j] * cp[j];
                        }
                        double dh = (un + ke) - h0;
                        if (!isfinite(un + ke) || !isfinite(dh) || dh > 1000.0) {
                            sdiv = 1;
                            break;
                        }
                        asum += dh <= 0.0 ? 1.0 : exp(-dh);
                        na++;
                        double lw = -dh;
                        double nslw = mvs_log_add_exp_d(slw, lw);
                        int pick = (k == 0u);
                        if (!pick) {
                            uint32_t lr[4];
                            mvs_philox4x32_10(c, s, 3u, (1u << dep) + k, k0, k1,
                                              lr);
                            pick = ((double)mvs_u01_f32(lr[0]) <
                                    exp(lw - nslw));
                        }
                        if (pick) {
                            memcpy(subq, cq, D * sizeof(double));
                            memcpy(subg, cg, D * sizeof(double));
                            su = un;
                        }
                        slw = nslw;
                        if ((k & 1u) == 0u) {
                            uint32_t sl = (uint32_t)__builtin_popcount(k);
                            memcpy(ckq + (size_t)sl * D, cq, D * sizeof(double));
                            memcpy(ckp + (size_t)sl * D, cp, D * sizeof(double));
                        } else {
                            uint32_t pop = (uint32_t)__builtin_popcount(k);
                            uint32_t tr = (uint32_t)__builtin_ctz(~k);
                            for (uint32_t ml = 1u; ml <= tr; ml++) {
                                uint32_t sl = pop - ml;
                                const double *bq = ckq + (size_t)sl * D;
                                const double *bp = ckp + (size_t)sl * D;
                                double d0 = 0.0, d1 = 0.0;
                                for (uint32_t j = 0u; j < D; j++) {
                                    double dq = dir > 0 ? (cq[j] - bq[j])
                                                        : (bq[j] - cq[j]);
                                    double pmi = dir > 0 ? bp[j] : cp[j];
                                    double ppl = dir > 0 ? cp[j] : bp[j];
                                    d0 += dq * pmi;
                                    d1 += dq * ppl;
                                }
                                if (d0 < 0.0 || d1 < 0.0) {
                                    sturn = 1;
                                    break;
                                }
                            }
                            if (sturn) break;
                        }
                    }
                    tdep = dep + 1u;
                    if (sdiv || sturn) break;
                    if (dir > 0) {
                        memcpy(qp, cq, D * sizeof(double));
                        memcpy(pp, cp, D * sizeof(double));
                        memcpy(gp, cg, D * sizeof(double));
                    } else {
                        memcpy(qm, cq, D * sizeof(double));
                        memcpy(pm, cp, D * sizeof(double));
                        memcpy(gm, cg, D * sizeof(double));
                    }
                    double acc_sub = slw >= lsw ? 1.0 : exp(slw - lsw);
                    if ((double)mvs_u01_f32(dr[1]) < acc_sub) {
                        memcpy(qpr, subq, D * sizeof(double));
                        memcpy(gpr, subg, D * sizeof(double));
                        upr = su;
                    }
                    lsw = mvs_log_add_exp_d(lsw, slw);
                    double fd0 = 0.0, fd1 = 0.0;
                    for (uint32_t j = 0u; j < D; j++) {
                        double dq = qp[j] - qm[j];
                        fd0 += dq * pm[j];
                        fd1 += dq * pp[j];
                    }
                    if (fd0 < 0.0 || fd1 < 0.0) break;
                }
                memcpy(q, qpr, D * sizeof(double));
                memcpy(g, gpr, D * sizeof(double));
                uc = upr;
                acc_s += na > 0u ? (asum / (double)na) : 0.0;
                last_dep = tdep;
            }
            for (uint32_t j = 0u; j < D; j++) q_out[(size_t)c * D + j] = q[j];
            acc_out[c] = acc_s / (double)draws;
            dep_out[c] = last_dep;
        }
        free(ckq);
        free(ckp);
    });
    return __atomic_load_n(&ref_oom, __ATOMIC_ACQUIRE) ? BM_ERR_MEMORY : BM_OK;
}

static bm_status ref_svgd_mvn_f64(uint32_t M, uint32_t D, uint32_t iters,
                                  float lr_f, float h_fixed, const float *mu,
                                  const float *prec, const float *x_init,
                                  double *x_final)
{
    const size_t md = (size_t)M * D;
    double *X = (double *)malloc(md * sizeof(double));
    double *Xn = (double *)malloc(md * sizeof(double));
    double *G = (double *)malloc(md * sizeof(double));
    double *V = (double *)malloc(md * sizeof(double));
    double *A = (double *)calloc(md, sizeof(double));
    double *Kmat = (double *)malloc((size_t)M * M * sizeof(double));
    double *P_d = (double *)malloc((size_t)D * D * sizeof(double));
    if (!X || !Xn || !G || !V || !A || !Kmat || !P_d) {
        free(X); free(Xn); free(G); free(V); free(A); free(Kmat); free(P_d);
        return BM_ERR_MEMORY;
    }
    for (size_t i = 0u; i < md; i++) X[i] = (double)x_init[i];
    for (size_t i = 0u; i < (size_t)D * D; i++) P_d[i] = (double)prec[i];

    const double alpha = 0.9, eps = 1e-6, lr = (double)lr_f;
    dispatch_queue_t dq =
        dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0);

    for (uint32_t it = 0u; it < iters; it++) {
        // G = (X - mu) * P (using FP64 cblas_dgemm for exact & fast reference!).
        dispatch_apply(MCMCVS_CPU_THREADS, dq, ^(size_t part) {
            uint32_t i0 = (uint32_t)(((uint64_t)M * part) / MCMCVS_CPU_THREADS);
            uint32_t i1 =
                (uint32_t)(((uint64_t)M * (part + 1u)) / MCMCVS_CPU_THREADS);
            for (uint32_t i = i0; i < i1; i++) {
                for (uint32_t j = 0u; j < D; j++) {
                    V[(size_t)i * D + j] =
                        X[(size_t)i * D + j] - (mu ? (double)mu[j] : 0.0);
                }
            }
        });
        cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, (int)M, (int)D,
                    (int)D, 1.0, V, (int)D, P_d, (int)D, 0.0, G, (int)D);

        double h = (double)h_fixed;
        if (h == 0.0) {
            uint32_t Psub = M < 128u ? M : 128u;
            uint32_t np = (Psub * (Psub - 1u)) / 2u;
            double *d2 = (double *)malloc((np > 0u ? np : 1u) * sizeof(double));
            if (!d2) {
                free(X); free(Xn); free(G); free(V); free(A); free(Kmat); free(P_d);
                return BM_ERR_MEMORY;
            }
            uint32_t idx = 0u;
            for (uint32_t a = 0u; a < Psub; a++) {
                uint32_t ia = (uint32_t)(((uint64_t)a * M) / Psub);
                for (uint32_t b = a + 1u; b < Psub; b++) {
                    uint32_t ib = (uint32_t)(((uint64_t)b * M) / Psub);
                    double s = 0.0;
                    for (uint32_t j = 0u; j < D; j++) {
                        double df =
                            X[(size_t)ia * D + j] - X[(size_t)ib * D + j];
                        s += df * df;
                    }
                    d2[idx++] = s;
                }
            }
            qsort(d2, np, sizeof(double), cmp_double);
            double med = (np & 1u) ? d2[np / 2u]
                                   : 0.5 * (d2[np / 2u - 1u] + d2[np / 2u]);
            h = med / log((double)M + 1.0);
            if (!isfinite(h) || h < 1e-6) h = 1e-6;
            free(d2);
        }

        // Exact FP64 pairwise K = exp(-||x_i - x_j||^2 / h) via dgemm!
        double *n2 = (double *)malloc(M * sizeof(double));
        if (!n2) {
            free(X); free(Xn); free(G); free(V); free(A); free(Kmat); free(P_d);
            return BM_ERR_MEMORY;
        }
        const double neg_two_h = -2.0 / h;
        const double inv_h = 1.0 / h;
        const double two_h = 2.0 / h;
        const double inv_m = 1.0 / (double)M;
        for (uint32_t i = 0u; i < M; i++) {
            double s = 0.0;
            for (uint32_t j = 0u; j < D; j++) {
                double xv = X[(size_t)i * D + j];
                s += xv * xv;
                V[(size_t)i * D + j] = -G[(size_t)i * D + j] + neg_two_h * xv;
            }
            n2[i] = s;
        }
        cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans, (int)M, (int)M,
                    (int)D, -2.0, X, (int)D, X, (int)D, 0.0, Kmat, (int)M);
        double *ksum = (double *)malloc(M * sizeof(double));
        if (!ksum) {
            free(n2); free(X); free(Xn); free(G); free(V); free(A); free(Kmat); free(P_d);
            return BM_ERR_MEMORY;
        }
        dispatch_apply(MCMCVS_CPU_THREADS, dq, ^(size_t part) {
            uint32_t i0 = (uint32_t)(((uint64_t)M * part) / MCMCVS_CPU_THREADS);
            uint32_t i1 =
                (uint32_t)(((uint64_t)M * (part + 1u)) / MCMCVS_CPU_THREADS);
            for (uint32_t i = i0; i < i1; i++) {
                double ni = n2[i], ks = 0.0;
                double *kr = Kmat + (size_t)i * M;
                for (uint32_t j = 0u; j < M; j++) {
                    double kij = 1.0;
                    if (i != j) {
                        double sq = ni + n2[j] + kr[j];
                        if (sq < 0.0) sq = 0.0;
                        kij = exp(-sq * inv_h);
                    }
                    kr[j] = kij;
                    ks += kij;
                }
                ksum[i] = ks;
            }
        });
        cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, (int)M, (int)D,
                    (int)M, 1.0, Kmat, (int)M, V, (int)D, 0.0, G, (int)D);
        dispatch_apply(MCMCVS_CPU_THREADS, dq, ^(size_t part) {
            uint32_t i0 = (uint32_t)(((uint64_t)M * part) / MCMCVS_CPU_THREADS);
            uint32_t i1 =
                (uint32_t)(((uint64_t)M * (part + 1u)) / MCMCVS_CPU_THREADS);
            for (uint32_t i = i0; i < i1; i++) {
                double sx = two_h * ksum[i];
                for (uint32_t j = 0u; j < D; j++) {
                    size_t idx = (size_t)i * D + j;
                    double ph = (G[idx] + sx * X[idx]) * inv_m;
                    double a = it == 0u ? (ph * ph)
                                        : (alpha * A[idx] + (1.0 - alpha) * ph * ph);
                    A[idx] = a;
                    Xn[idx] = X[idx] + lr * (ph / (sqrt(a) + eps));
                }
            }
        });
        free(n2);
        free(ksum);
        double *tmp = X;
        X = Xn;
        Xn = tmp;
    }
    memcpy(x_final, X, md * sizeof(double));
    free(X); free(Xn); free(G); free(V); free(A); free(Kmat); free(P_d);
    return BM_OK;
}

static bm_status ref_pt_mala_gmm_f64(uint32_t C, uint32_t R, uint32_t D,
                                     uint32_t steps, uint32_t K, float step0,
                                     float min_beta, uint64_t seed,
                                     const float *means, const float *iv,
                                     const float *lw, const float *q_init,
                                     double *q_final, double *acc_out,
                                     double *sw_out)
{
    const uint32_t k0 = (uint32_t)seed, k1 = (uint32_t)(seed >> 32);
    double betas[64], stps[64];
    betas[0] = 1.0;
    for (uint32_t r = 1u; r < R; r++) {
        betas[r] = exp(log((double)min_beta) * ((double)r / (double)(R - 1u)));
    }
    for (uint32_t r = 0u; r < R; r++) stps[r] = (double)step0 / sqrt(betas[r]);
    const double *betas_p = betas;
    const double *stps_p = stps;

    double *p_sa = (double *)calloc((size_t)MCMCVS_CPU_THREADS * R, sizeof(double));
    double *p_st = (double *)calloc((size_t)MCMCVS_CPU_THREADS * R, sizeof(double));
    if (!p_sa || !p_st) {
        free(p_sa);
        free(p_st);
        return BM_ERR_MEMORY;
    }
    __block int ref_oom = 0;
    dispatch_queue_t dq =
        dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0);
    dispatch_apply(MCMCVS_CPU_THREADS, dq, ^(size_t part) {
        uint32_t e0 = (uint32_t)(((uint64_t)C * part) / MCMCVS_CPU_THREADS);
        uint32_t e1 =
            (uint32_t)(((uint64_t)C * (part + 1u)) / MCMCVS_CPU_THREADS);
        double *qs = (double *)malloc((size_t)R * D * sizeof(double));
        double *gs = (double *)malloc((size_t)R * D * sizeof(double));
        if (!qs || !gs) {
            __atomic_store_n(&ref_oom, 1, __ATOMIC_RELEASE);
            free(qs);
            free(gs);
            return;
        }
        double qp[256], gp[256], zv[256], us[64], racc[64];
        uint32_t t2s[64], s2t[64];
        for (uint32_t e = e0; e < e1; e++) {
            for (uint32_t r = 0u; r < R; r++) {
                t2s[r] = r;
                s2t[r] = r;
                racc[r] = 0.0;
                for (uint32_t j = 0u; j < D; j++)
                    qs[(size_t)r * D + j] =
                        (double)q_init[((size_t)e * R + r) * D + j];
                us[r] = ref_gmm_pot_d(D, K, means, iv, lw, qs + (size_t)r * D,
                                      gs + (size_t)r * D);
            }
            for (uint32_t t = 0u; t < steps; t++) {
                for (uint32_t r = 0u; r < R; r++) {
                    uint32_t sl = t2s[r];
                    uint32_t cid = e * R + r;
                    double b = betas_p[r], ep = stps_p[r], ep2 = ep * ep;
                    double dc = -0.5 * ep2 * b, inv2 = 0.5 / ep2;
                    double *qc = qs + (size_t)sl * D;
                    double *gc = gs + (size_t)sl * D;
                    double z2 = 0.0;
                    for (uint32_t blk = 0u; blk < (D + 3u) / 4u; blk++) {
                        uint32_t pr[4];
                        double z4[4];
                        mvs_philox4x32_10(cid, t, 0u, blk, k0, k1, pr);
                        mvs_bm4_f64(pr, z4);
                        for (uint32_t w = 0u; w < 4u && blk * 4u + w < D; w++) {
                            uint32_t j = blk * 4u + w;
                            zv[j] = z4[w];
                            z2 += z4[w] * z4[w];
                            qp[j] = qc[j] + dc * gc[j] + ep * z4[w];
                        }
                    }
                    double up = ref_gmm_pot_d(D, K, means, iv, lw, qp, gp);
                    double rd2 = 0.0, he2b = 0.5 * ep2 * b;
                    for (uint32_t j = 0u; j < D; j++) {
                        double df = he2b * (gc[j] + gp[j]) - ep * zv[j];
                        rd2 += df * df;
                    }
                    double la = b * (us[sl] - up) + 0.5 * z2 - rd2 * inv2;
                    double ap = la >= 0.0 ? 1.0 : exp(la);
                    uint32_t ur[4];
                    mvs_philox4x32_10(cid, t, 1u, 0u, k0, k1, ur);
                    if (la >= 0.0 || log((double)mvs_u01_f32(ur[0])) < la) {
                        memcpy(qc, qp, D * sizeof(double));
                        memcpy(gc, gp, D * sizeof(double));
                        us[sl] = up;
                    }
                    racc[r] += ap;
                }
                uint32_t par = t & 1u;
                for (uint32_t r = par; r + 1u < R; r += 2u) {
                    uint32_t s0 = t2s[r], s1 = t2s[r + 1u];
                    double las = (betas_p[r] - betas_p[r + 1u]) * (us[s0] - us[s1]);
                    uint32_t sr[4];
                    mvs_philox4x32_10(e * R + r, t, 3u, 0u, k0, k1, sr);
                    int sw = (las >= 0.0 || log((double)mvs_u01_f32(sr[0])) < las);
                    if (sw) {
                        t2s[r] = s1; t2s[r + 1u] = s0;
                        s2t[s1] = r; s2t[s0] = r + 1u;
                        p_sa[part * R + r] += 1.0;
                    }
                    p_st[part * R + r] += 1.0;
                }
            }
            for (uint32_t r = 0u; r < R; r++) {
                uint32_t sl = t2s[r];
                memcpy(q_final + ((size_t)e * R + r) * D, qs + (size_t)sl * D,
                       D * sizeof(double));
                acc_out[(size_t)e * R + r] = racc[r] / (double)steps;
            }
        }
        free(qs);
        free(gs);
    });
    for (uint32_t r = 0u; r + 1u < R; r++) {
        double a = 0.0, t = 0.0;
        for (uint32_t k = 0u; k < MCMCVS_CPU_THREADS; k++) {
            a += p_sa[k * R + r];
            t += p_st[k * R + r];
        }
        sw_out[r] = t > 0.0 ? (a / t) : 0.0;
    }
    free(p_sa);
    free(p_st);
    return __atomic_load_n(&ref_oom, __ATOMIC_ACQUIRE) ? BM_ERR_MEMORY : BM_OK;
}

static bm_status ref_diag_f64(const float *draws, uint32_t C, uint32_t S,
                              uint32_t D, double *rhat_out, double *ess_out,
                              double *mean_out, double *var_out)
{
    const uint32_t M = 2u * C;
    const uint32_t N = S / 2u;
    const uint32_t h1 = S - N;
    const uint32_t L = next_pow2_u32(2u * N);
    const uint32_t lg = (uint32_t)__builtin_ctz(L);
    FFTSetupD setup = vDSP_create_fftsetupD(lg, kFFTRadix2);
    if (!setup) return BM_ERR_MEMORY;

    __block int ref_oom = 0;
    dispatch_queue_t dq =
        dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0);
    dispatch_apply(MCMCVS_CPU_THREADS, dq, ^(size_t part) {
        uint32_t d0 = (uint32_t)(((uint64_t)D * part) / MCMCVS_CPU_THREADS);
        uint32_t d1 =
            (uint32_t)(((uint64_t)D * (part + 1u)) / MCMCVS_CPU_THREADS);
        double *ir = (double *)malloc(L * sizeof(double));
        double *ii = (double *)malloc(L * sizeof(double));
        double *or_ = (double *)malloc(L * sizeof(double));
        double *oi = (double *)malloc(L * sizeof(double));
        double *ps = (double *)malloc(L * sizeof(double));
        double *cm = (double *)malloc(M * sizeof(double));
        double *cv = (double *)malloc(M * sizeof(double));
        if (!ir || !ii || !or_ || !oi || !ps || !cm || !cv) {
            __atomic_store_n(&ref_oom, 1, __ATOMIC_RELEASE);
            free(ir); free(ii); free(or_); free(oi); free(ps); free(cm); free(cv);
            return;
        }
        DSPDoubleSplitComplex si = {ir, ii}, so = {or_, oi};
        for (uint32_t d = d0; d < d1; d++) {
            memset(ps, 0, L * sizeof(double));
            double gm = 0.0, W = 0.0;
            for (uint32_t c = 0u; c < C; c++) {
                const float *cb = draws + (size_t)c * S * D + d;
                for (uint32_t h = 0u; h < 2u; h++) {
                    uint32_t mi = 2u * c + h;
                    uint32_t off = h == 0u ? 0u : h1;
                    double sm = 0.0;
                    for (uint32_t n = 0u; n < N; n++)
                        sm += (double)cb[(size_t)(off + n) * D];
                    double mn = sm / (double)N;
                    cm[mi] = mn;
                    double ss = 0.0;
                    for (uint32_t n = 0u; n < N; n++) {
                        double df = (double)cb[(size_t)(off + n) * D] - mn;
                        ir[n] = df;
                        ii[n] = 0.0;
                        ss += df * df;
                    }
                    for (uint32_t n = N; n < L; n++) { ir[n] = 0.0; ii[n] = 0.0; }
                    cv[mi] = ss / (double)(N - 1u);
                    gm += mn;
                    W += cv[mi];
                    vDSP_fft_zopD(setup, &si, 1, &so, 1, lg,
                                  kFFTDirection_Forward);
                    for (uint32_t k = 0u; k < L; k++)
                        ps[k] += or_[k] * or_[k] + oi[k] * oi[k];
                }
            }
            gm /= (double)M;
            W /= (double)M;
            double bss = 0.0;
            for (uint32_t mi = 0u; mi < M; mi++) {
                double dm = cm[mi] - gm;
                bss += dm * dm;
            }
            double B = ((double)N / (double)(M - 1u)) * bss;
            double vp = ((double)(N - 1u) / (double)N) * W + B / (double)N;
            mean_out[d] = gm;
            var_out[d] = vp;
            for (uint32_t k = 0u; k < L; k++) { ir[k] = ps[k]; ii[k] = 0.0; }
            vDSP_fft_zopD(setup, &si, 1, &so, 1, lg, kFFTDirection_Inverse);
            double inv_sc = 1.0 / ((double)L * (double)M * (double)(N - 1u));
            rhat_out[d] = sqrt(vp / W);
            double sp = 0.0, r1_0 = 0.0;
            uint32_t ap = 0u;
            for (uint32_t k = 0u; k < N / 2u; k++) {
                double ac0 = (k == 0u) ? W : (or_[2u * k] * inv_sc);
                double ac1 = or_[2u * k + 1u] * inv_sc;
                double r0 = 1.0 - (W - ac0) / vp;
                double r1 = 1.0 - (W - ac1) / vp;
                if (k == 0u) r1_0 = r1;
                double pk = r0 + r1;
                if (pk <= 0.0) break;
                sp += pk;
                ap++;
            }
            double tau = ap > 0u ? (-1.0 + 2.0 * sp) : (1.0 + 2.0 * r1_0);
            if (tau < 1e-6) tau = 1e-6;
            ess_out[d] = ((double)M * (double)N) / tau;
        }
        free(ir); free(ii); free(or_); free(oi); free(ps); free(cm); free(cv);
    });
    vDSP_destroy_fftsetupD(setup);
    return __atomic_load_n(&ref_oom, __ATOMIC_ACQUIRE) ? BM_ERR_MEMORY : BM_OK;
}

// ---------------------------------------------------------------------------
// Benchmark State & Pre-Allocated Scratch (Zero Malloc Inside Timed Loops!)
// ---------------------------------------------------------------------------

typedef struct mpsg_exec_bundle {
    MPSGraph *g;
    MPSGraphExecutionDescriptor *ed_l1;
    MPSGraphExecutionDescriptor *ed_l0;
    MPSGraphExecutable *ex_l1;
    MPSGraphExecutable *ex_l0;
    NSArray<MPSGraphTensor *> *feed_order;
    NSArray<MPSGraphTensor *> *target_order;
} mpsg_exec_bundle;

static void bundle_clear(mpsg_exec_bundle *b)
{
    b->g = nil;
    b->ed_l1 = nil;
    b->ed_l0 = nil;
    b->ex_l1 = nil;
    b->ex_l0 = nil;
    b->feed_order = nil;
    b->target_order = nil;
}

static void bundle_compile(mpsg_exec_bundle *b, MPSGraph *g,
                           NSArray<MPSGraphTensor *> *feeds,
                           NSArray<MPSGraphShapedType *> *feed_types,
                           NSArray<MPSGraphTensor *> *targets)
{
    b->g = g;
    b->feed_order = feeds;
    b->target_order = targets;
    MPSGraphCompilationDescriptor *cd1 =
        [[MPSGraphCompilationDescriptor alloc] init];
    cd1.optimizationLevel = MPSGraphOptimizationLevel1;
    MPSGraphCompilationDescriptor *cd0 =
        [[MPSGraphCompilationDescriptor alloc] init];
    cd0.optimizationLevel = MPSGraphOptimizationLevel0;
    b->ed_l1 = [[MPSGraphExecutionDescriptor alloc] init];
    b->ed_l1.compilationDescriptor = cd1;
    b->ed_l0 = [[MPSGraphExecutionDescriptor alloc] init];
    b->ed_l0.compilationDescriptor = cd0;

    NSMutableDictionary<MPSGraphTensor *, MPSGraphShapedType *> *fdict =
        [NSMutableDictionary dictionaryWithCapacity:feeds.count];
    for (NSUInteger i = 0u; i < feeds.count; i++) {
        fdict[feeds[i]] = feed_types[i];
    }
    MPSGraphDevice *mdev = [MPSGraphDevice deviceWithMTLDevice:g_mvs_dev];
    b->ex_l1 = [g compileWithDevice:mdev
                              feeds:fdict
                      targetTensors:targets
                   targetOperations:nil
              compilationDescriptor:cd1];
    b->ex_l0 = [g compileWithDevice:mdev
                              feeds:fdict
                      targetTensors:targets
                   targetOperations:nil
              compilationDescriptor:cd0];
}

// Pre-maps per-step feed/result arrays in exact executable feedTensors /
// targetTensors order so timed encoding does zero NSDictionary construction!
static NSArray<MPSGraphTensorData *> *map_tensors_in_order(
    NSArray<MPSGraphTensor *> *want_order,
    NSArray<MPSGraphTensor *> *src_tensors,
    NSArray<MPSGraphTensorData *> *src_data)
{
    NSMutableArray<MPSGraphTensorData *> *out =
        [NSMutableArray arrayWithCapacity:want_order.count];
    for (MPSGraphTensor *wt in want_order) {
        MPSGraphTensorData *found = nil;
        for (NSUInteger i = 0u; i < src_tensors.count; i++) {
            if (src_tensors[i] == wt) {
                found = src_data[i];
                break;
            }
        }
        if (found == nil) return nil;
        [out addObject:found];
    }
    return out;
}

static NSDictionary<MPSGraphTensor *, MPSGraphTensorData *> *make_tensor_dict(
    NSArray<MPSGraphTensor *> *keys, NSArray<MPSGraphTensorData *> *vals)
{
    NSMutableDictionary<MPSGraphTensor *, MPSGraphTensorData *> *d =
        [NSMutableDictionary dictionaryWithCapacity:keys.count];
    for (NSUInteger i = 0u; i < keys.count; i++) {
        d[keys[i]] = vals[i];
    }
    return d;
}

typedef struct mpsg_call_args {
    NSDictionary<MPSGraphTensor *, MPSGraphTensorData *> *feeds;
    NSDictionary<MPSGraphTensor *, MPSGraphTensorData *> *results;
    NSArray<MPSGraphTensorData *> *ex_l1_in;
    NSArray<MPSGraphTensorData *> *ex_l1_out;
    NSArray<MPSGraphTensorData *> *ex_l0_in;
    NSArray<MPSGraphTensorData *> *ex_l0_out;
} mpsg_call_args;

static void build_call_args(const mpsg_exec_bundle *b,
                            NSArray<MPSGraphTensorData *> *in_vals,
                            NSArray<MPSGraphTensorData *> *out_vals,
                            mpsg_call_args *dst)
{
    dst->feeds = make_tensor_dict(b->feed_order, in_vals);
    dst->results = make_tensor_dict(b->target_order, out_vals);
    dst->ex_l1_in = b->ex_l1 != nil
                        ? map_tensors_in_order(b->ex_l1.feedTensors,
                                               b->feed_order, in_vals)
                        : nil;
    dst->ex_l1_out = b->ex_l1 != nil
                         ? map_tensors_in_order(b->ex_l1.targetTensors,
                                                b->target_order, out_vals)
                         : nil;
    dst->ex_l0_in = b->ex_l0 != nil
                        ? map_tensors_in_order(b->ex_l0.feedTensors,
                                               b->feed_order, in_vals)
                        : nil;
    dst->ex_l0_out = b->ex_l0 != nil
                         ? map_tensors_in_order(b->ex_l0.targetTensors,
                                                b->target_order, out_vals)
                         : nil;
}

static bm_status encode_bundle(MPSCommandBuffer *mcb, const mpsg_exec_bundle *b,
                               const mpsg_call_args *a, mcmcvs_cand c)
{
    if (c == MC_MPSG_L1) {
        [b->g encodeToCommandBuffer:mcb
                              feeds:a->feeds
                   targetOperations:nil
                  resultsDictionary:a->results
                executionDescriptor:b->ed_l1];
        return BM_OK;
    }
    if (c == MC_MPSG_L0) {
        [b->g encodeToCommandBuffer:mcb
                              feeds:a->feeds
                   targetOperations:nil
                  resultsDictionary:a->results
                executionDescriptor:b->ed_l0];
        return BM_OK;
    }
    if (c == MC_MPSG_EX_L1) {
        if (b->ex_l1 == nil || a->ex_l1_in == nil || a->ex_l1_out == nil)
            return BM_ERR_UNSUPPORTED;
        [b->ex_l1 encodeToCommandBuffer:mcb
                            inputsArray:a->ex_l1_in
                           resultsArray:a->ex_l1_out
                    executionDescriptor:nil];
        return BM_OK;
    }
    if (b->ex_l0 == nil || a->ex_l0_in == nil || a->ex_l0_out == nil)
        return BM_ERR_UNSUPPORTED;
    [b->ex_l0 encodeToCommandBuffer:mcb
                        inputsArray:a->ex_l0_in
                       resultsArray:a->ex_l0_out
                executionDescriptor:nil];
    return BM_OK;
}

typedef struct mcmcvs_state {
    mcmcvs_kind kind;
    mcmcvs_cand base_cand;

    // Shape dimensions
    uint32_t C, D, draws, L, N_data, max_depth, M_part, iters, R_rep, steps,
        S_draws, K_gmm;
    float step_size, prior_prec, min_beta, svgd_h;
    uint64_t seed;

    // Baremetal engine + descriptors
    bm_gpu_mcmc *eng;
    bm_mcmc_model_desc mdesc;
    bm_mcmc_gpu_model gmodel;
    bm_mcmc_hmc_params hmc_p;
    bm_mcmc_nuts_params nuts_p;
    bm_mcmc_svgd_params svgd_p;
    bm_mcmc_pt_mala_params pt_p;
    bm_mcmc_diag_params diag_p;

    // Shared Metal buffers for OURS (disjoint from BASE inputs/outputs!)
    id<MTLBuffer> ours_mu, ours_prec, ours_im, ours_x, ours_y, ours_gm,
        ours_giv, ours_glw;
    id<MTLBuffer> ours_in, ours_out0, ours_out1, ours_out2, ours_out3;

    // CPU / Accelerate baseline inputs, outputs, & pre-allocated scratch
    float *base_mu, *base_prec, *base_im, *base_inv_sqrt_im, *base_x, *base_y,
        *base_gm, *base_giv, *base_glw;
    float *base_in, *base_out0, *base_out1, *base_out2, *base_out3;
    uint32_t *base_u32_out;
    float *base_betas, *base_pt_steps;
    float *base_ws;      // Pre-allocated flat scratch (zero malloc inside timing!)
    uint32_t *base_u32_ws;
    double *base_f64_ws;
    FFTSetup vdsp_fft;
    uint32_t diag_fft_len, diag_fft_log2;

    // MPSGraph baseline state (disjoint buffers + pre-mapped per-step args)
    int has_mpsg;
    id<MTLBuffer> mg_in;
    id<MTLBuffer> mg_out0, mg_out1, mg_out2, mg_out3, mg_extra;
    id<MTLBuffer> mg_pp[12]; // ping-pong & pre-sampled PRNG MTLBuffers
    mpsg_exec_bundle mg_init;
    mpsg_exec_bundle mg_step0;
    mpsg_exec_bundle mg_step1;
    mpsg_call_args mg_init_args;
    mpsg_call_args *mg_step_args;
    uint32_t mg_n_steps;
} mcmcvs_state;

static void mcmcvs_release(void *ptr)
{
    mcmcvs_state *st = (mcmcvs_state *)ptr;
    if (!st) return;
    @autoreleasepool {
        bm_gpu_mcmc_free(st->eng);
        st->ours_mu = nil; st->ours_prec = nil; st->ours_im = nil;
        st->ours_x = nil; st->ours_y = nil; st->ours_gm = nil;
        st->ours_giv = nil; st->ours_glw = nil;
        st->ours_in = nil; st->ours_out0 = nil; st->ours_out1 = nil;
        st->ours_out2 = nil; st->ours_out3 = nil;
        free(st->base_mu); free(st->base_prec); free(st->base_im);
        free(st->base_inv_sqrt_im); free(st->base_x); free(st->base_y);
        free(st->base_gm); free(st->base_giv); free(st->base_glw);
        free(st->base_in); free(st->base_out0); free(st->base_out1);
        free(st->base_out2); free(st->base_out3); free(st->base_u32_out);
        free(st->base_betas); free(st->base_pt_steps);
        free(st->base_ws); free(st->base_u32_ws); free(st->base_f64_ws);
        if (st->vdsp_fft) vDSP_destroy_fftsetup(st->vdsp_fft);
        st->mg_in = nil;
        st->mg_out0 = nil; st->mg_out1 = nil; st->mg_out2 = nil;
        st->mg_out3 = nil; st->mg_extra = nil;
        for (int i = 0; i < 12; i++) st->mg_pp[i] = nil;
        bundle_clear(&st->mg_init);
        bundle_clear(&st->mg_step0);
        bundle_clear(&st->mg_step1);
        st->mg_init_args.feeds = nil;
        st->mg_init_args.results = nil;
        st->mg_init_args.ex_l1_in = nil;
        st->mg_init_args.ex_l1_out = nil;
        st->mg_init_args.ex_l0_in = nil;
        st->mg_init_args.ex_l0_out = nil;
        if (st->mg_step_args) {
            for (uint32_t i = 0u; i < st->mg_n_steps; i++) {
                st->mg_step_args[i].feeds = nil;
                st->mg_step_args[i].results = nil;
                st->mg_step_args[i].ex_l1_in = nil;
                st->mg_step_args[i].ex_l1_out = nil;
                st->mg_step_args[i].ex_l0_in = nil;
                st->mg_step_args[i].ex_l0_out = nil;
            }
            free(st->mg_step_args);
        }
        free(st);
    }
}

// ---------------------------------------------------------------------------
// Zero-Malloc Accelerate & 10-Core GCD Baselines
// ---------------------------------------------------------------------------

static void base_hmc_mvn_acc_cblas(const mcmcvs_state *st)
{
    const uint32_t C = st->C, D = st->D, draws = st->draws, L = st->L;
    const size_t cd = (size_t)C * D;
    const float dt = st->step_size, hdt = 0.5f * dt;
    const uint32_t k0 = (uint32_t)st->seed, k1 = (uint32_t)(st->seed >> 32);
    float *q_cur = st->base_ws;
    float *g_cur = q_cur + cd;
    float *q_prop = g_cur + cd;
    float *g_prop = q_prop + cd;
    float *p_mom = g_prop + cd;
    float *r_tmp = p_mom + cd;
    float *u_cur = r_tmp + cd;
    float *u_prop = u_cur + C;
    float *ke0 = u_prop + C;
    float *acc_s = ke0 + C;

    memcpy(q_cur, st->base_in, cd * sizeof(float));
    memset(acc_s, 0, C * sizeof(float));
    dispatch_queue_t dq =
        dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0);

    // Initial gradient via Accelerate cblas_sgemm: g_cur = (q_cur - mu) * P.
    dispatch_apply(MCMCVS_CPU_THREADS, dq, ^(size_t part) {
        uint32_t c0 = (uint32_t)(((uint64_t)C * part) / MCMCVS_CPU_THREADS);
        uint32_t c1 =
            (uint32_t)(((uint64_t)C * (part + 1u)) / MCMCVS_CPU_THREADS);
        for (uint32_t c = c0; c < c1; c++) {
            const float *qc = q_cur + (size_t)c * D;
            float *rc = r_tmp + (size_t)c * D;
            for (uint32_t j = 0u; j < D; j++) rc[j] = qc[j] - st->base_mu[j];
        }
    });
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, (int)C, (int)D,
                (int)D, 1.0f, r_tmp, (int)D, st->base_prec, (int)D, 0.0f, g_cur,
                (int)D);
    dispatch_apply(MCMCVS_CPU_THREADS, dq, ^(size_t part) {
        uint32_t c0 = (uint32_t)(((uint64_t)C * part) / MCMCVS_CPU_THREADS);
        uint32_t c1 =
            (uint32_t)(((uint64_t)C * (part + 1u)) / MCMCVS_CPU_THREADS);
        for (uint32_t c = c0; c < c1; c++) {
            float dot = 0.0f;
            vDSP_dotpr(r_tmp + (size_t)c * D, 1, g_cur + (size_t)c * D, 1, &dot,
                       D);
            u_cur[c] = 0.5f * dot;
        }
    });

    for (uint32_t s = 0u; s < draws; s++) {
        dispatch_apply(MCMCVS_CPU_THREADS, dq, ^(size_t part) {
            uint32_t c0 = (uint32_t)(((uint64_t)C * part) / MCMCVS_CPU_THREADS);
            uint32_t c1 =
                (uint32_t)(((uint64_t)C * (part + 1u)) / MCMCVS_CPU_THREADS);
            for (uint32_t c = c0; c < c1; c++) {
                float *pm = p_mom + (size_t)c * D;
                float *qp = q_prop + (size_t)c * D;
                const float *qc = q_cur + (size_t)c * D;
                const float *gc = g_cur + (size_t)c * D;
                float ke = 0.0f;
                for (uint32_t b = 0u; b < (D + 3u) / 4u; b++) {
                    uint32_t pr[4];
                    float z[4];
                    mvs_philox4x32_10(c, s, 0u, b, k0, k1, pr);
                    mvs_bm4_f32(pr, z);
                    for (uint32_t w = 0u; w < 4u && b * 4u + w < D; w++) {
                        uint32_t j = b * 4u + w;
                        pm[j] = z[w] * st->base_inv_sqrt_im[j];
                        ke = fmaf(0.5f * z[w], z[w], ke);
                    }
                }
                ke0[c] = ke;
                for (uint32_t j = 0u; j < D; j++) {
                    qp[j] = qc[j];
                    pm[j] = fmaf(-hdt, gc[j], pm[j]);
                }
            }
        });
        for (uint32_t lf = 0u; lf < L; lf++) {
            dispatch_apply(MCMCVS_CPU_THREADS, dq, ^(size_t part) {
                uint32_t c0 =
                    (uint32_t)(((uint64_t)C * part) / MCMCVS_CPU_THREADS);
                uint32_t c1 = (uint32_t)(((uint64_t)C * (part + 1u)) /
                                         MCMCVS_CPU_THREADS);
                for (uint32_t c = c0; c < c1; c++) {
                    float *qp = q_prop + (size_t)c * D;
                    float *rc = r_tmp + (size_t)c * D;
                    const float *pm = p_mom + (size_t)c * D;
                    for (uint32_t j = 0u; j < D; j++) {
                        float qv = fmaf(dt, st->base_im[j] * pm[j], qp[j]);
                        qp[j] = qv;
                        rc[j] = qv - st->base_mu[j];
                    }
                }
            });
            cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, (int)C,
                        (int)D, (int)D, 1.0f, r_tmp, (int)D, st->base_prec,
                        (int)D, 0.0f, g_prop, (int)D);
            const float kick = (lf + 1u < L) ? -dt : -hdt;
            const int last = (lf + 1u == L);
            dispatch_apply(MCMCVS_CPU_THREADS, dq, ^(size_t part) {
                uint32_t c0 =
                    (uint32_t)(((uint64_t)C * part) / MCMCVS_CPU_THREADS);
                uint32_t c1 = (uint32_t)(((uint64_t)C * (part + 1u)) /
                                         MCMCVS_CPU_THREADS);
                for (uint32_t c = c0; c < c1; c++) {
                    float *pm = p_mom + (size_t)c * D;
                    const float *gp = g_prop + (size_t)c * D;
                    for (uint32_t j = 0u; j < D; j++)
                        pm[j] = fmaf(kick, gp[j], pm[j]);
                    if (last) {
                        float dot = 0.0f;
                        vDSP_dotpr(r_tmp + (size_t)c * D, 1, gp, 1, &dot, D);
                        u_prop[c] = 0.5f * dot;
                    }
                }
            });
        }
        dispatch_apply(MCMCVS_CPU_THREADS, dq, ^(size_t part) {
            uint32_t c0 = (uint32_t)(((uint64_t)C * part) / MCMCVS_CPU_THREADS);
            uint32_t c1 =
                (uint32_t)(((uint64_t)C * (part + 1u)) / MCMCVS_CPU_THREADS);
            for (uint32_t c = c0; c < c1; c++) {
                const float *pm = p_mom + (size_t)c * D;
                float ke1 = 0.0f;
                for (uint32_t j = 0u; j < D; j++)
                    ke1 = fmaf(0.5f * st->base_im[j] * pm[j], pm[j], ke1);
                float dh = (u_prop[c] + ke1) - (u_cur[c] + ke0[c]);
                int dv = (!isfinite(dh) || dh > 1000.0f);
                float al = dv ? 0.0f : (dh <= 0.0f ? 1.0f : expf(-dh));
                int acc = 0;
                if (!dv) {
                    uint32_t ur[4];
                    mvs_philox4x32_10(c, s, 1u, 0u, k0, k1, ur);
                    acc = (dh <= 0.0f || logf(mvs_u01_f32(ur[0])) < -dh);
                }
                if (acc) {
                    memcpy(q_cur + (size_t)c * D, q_prop + (size_t)c * D,
                           D * sizeof(float));
                    memcpy(g_cur + (size_t)c * D, g_prop + (size_t)c * D,
                           D * sizeof(float));
                    u_cur[c] = u_prop[c];
                }
                acc_s[c] += al;
            }
        });
    }
    memcpy(st->base_out0, q_cur, cd * sizeof(float));
    const float inv_d = 1.0f / (float)draws;
    for (uint32_t c = 0u; c < C; c++) st->base_out1[c] = acc_s[c] * inv_d;
}

static void base_hmc_mvn_gcd10c(const mcmcvs_state *st)
{
    const uint32_t C = st->C, D = st->D, draws = st->draws, L = st->L;
    const float dt = st->step_size, hdt = 0.5f * dt;
    const uint32_t k0 = (uint32_t)st->seed, k1 = (uint32_t)(st->seed >> 32);
    dispatch_queue_t dq =
        dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0);
    dispatch_apply(MCMCVS_CPU_THREADS, dq, ^(size_t part) {
        uint32_t c0 = (uint32_t)(((uint64_t)C * part) / MCMCVS_CPU_THREADS);
        uint32_t c1 =
            (uint32_t)(((uint64_t)C * (part + 1u)) / MCMCVS_CPU_THREADS);
        float *ws = st->base_ws + part * (size_t)D * 6u;
        float *qc = ws, *gc = ws + D, *qp = ws + 2u * D, *gp = ws + 3u * D,
              *pm = ws + 4u * D, *rt = ws + 5u * D;
        for (uint32_t c = c0; c < c1; c++) {
            memcpy(qc, st->base_in + (size_t)c * D, D * sizeof(float));
            for (uint32_t j = 0u; j < D; j++) rt[j] = qc[j] - st->base_mu[j];
            cblas_sgemv(CblasRowMajor, CblasNoTrans, (int)D, (int)D, 1.0f,
                        st->base_prec, (int)D, rt, 1, 0.0f, gc, 1);
            float uc = 0.0f;
            vDSP_dotpr(rt, 1, gc, 1, &uc, D);
            uc *= 0.5f;
            float as = 0.0f;
            for (uint32_t s = 0u; s < draws; s++) {
                float ke0 = 0.0f;
                for (uint32_t b = 0u; b < (D + 3u) / 4u; b++) {
                    uint32_t pr[4];
                    float z[4];
                    mvs_philox4x32_10(c, s, 0u, b, k0, k1, pr);
                    mvs_bm4_f32(pr, z);
                    for (uint32_t w = 0u; w < 4u && b * 4u + w < D; w++) {
                        uint32_t j = b * 4u + w;
                        pm[j] = z[w] * st->base_inv_sqrt_im[j];
                        ke0 = fmaf(0.5f * z[w], z[w], ke0);
                    }
                }
                float h0 = uc + ke0;
                for (uint32_t j = 0u; j < D; j++) {
                    qp[j] = qc[j];
                    pm[j] = fmaf(-hdt, gc[j], pm[j]);
                }
                float up = uc;
                for (uint32_t lf = 0u; lf < L; lf++) {
                    for (uint32_t j = 0u; j < D; j++) {
                        float qv = fmaf(dt, st->base_im[j] * pm[j], qp[j]);
                        qp[j] = qv;
                        rt[j] = qv - st->base_mu[j];
                    }
                    cblas_sgemv(CblasRowMajor, CblasNoTrans, (int)D, (int)D,
                                1.0f, st->base_prec, (int)D, rt, 1, 0.0f, gp,
                                1);
                    float kick = (lf + 1u < L) ? -dt : -hdt;
                    for (uint32_t j = 0u; j < D; j++)
                        pm[j] = fmaf(kick, gp[j], pm[j]);
                    if (lf + 1u == L) {
                        vDSP_dotpr(rt, 1, gp, 1, &up, D);
                        up *= 0.5f;
                    }
                }
                float ke1 = 0.0f;
                for (uint32_t j = 0u; j < D; j++)
                    ke1 = fmaf(0.5f * st->base_im[j] * pm[j], pm[j], ke1);
                float dh = (up + ke1) - h0;
                int dv = (!isfinite(dh) || dh > 1000.0f);
                float al = dv ? 0.0f : (dh <= 0.0f ? 1.0f : expf(-dh));
                int acc = 0;
                if (!dv) {
                    uint32_t ur[4];
                    mvs_philox4x32_10(c, s, 1u, 0u, k0, k1, ur);
                    acc = (dh <= 0.0f || logf(mvs_u01_f32(ur[0])) < -dh);
                }
                if (acc) {
                    memcpy(qc, qp, D * sizeof(float));
                    memcpy(gc, gp, D * sizeof(float));
                    uc = up;
                }
                as += al;
            }
            memcpy(st->base_out0 + (size_t)c * D, qc, D * sizeof(float));
            st->base_out1[c] = as / (float)draws;
        }
    });
}

static void eval_logreg_acc(const mcmcvs_state *st, const float *Q, float *U,
                            float *G, float *Z_buf, float *E_buf,
                            dispatch_queue_t dq)
{
    const uint32_t C = st->C, D = st->D, N = st->N_data;
    const float pp = st->prior_prec;
    // Z = Q * X^T [C x N] via Accelerate cblas_sgemm!
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, (int)C, (int)N, (int)D,
                1.0f, Q, (int)D, st->base_x, (int)D, 0.0f, Z_buf, (int)N);
    // Vectorized vForce softplus + sigmoid across 10 cores.
    dispatch_apply(MCMCVS_CPU_THREADS, dq, ^(size_t part) {
        uint32_t c0 = (uint32_t)(((uint64_t)C * part) / MCMCVS_CPU_THREADS);
        uint32_t c1 =
            (uint32_t)(((uint64_t)C * (part + 1u)) / MCMCVS_CPU_THREADS);
        int ni = (int)N;
        for (uint32_t c = c0; c < c1; c++) {
            float *zr = Z_buf + (size_t)c * N;
            float *er = E_buf + (size_t)c * N;
            for (uint32_t i = 0u; i < N; i++) er[i] = -fabsf(zr[i]);
            vvexpf(er, er, &ni);
            double u_s = 0.0;
            for (uint32_t i = 0u; i < N; i++) {
                float z = zr[i], e = er[i], yi = st->base_y[i];
                float pos = z > 0.0f ? z : 0.0f;
                float sp = pos + log1pf(e);
                float sig = z >= 0.0f ? (1.0f / (1.0f + e)) : (e / (1.0f + e));
                u_s += (double)(sp - yi * z);
                zr[i] = sig - yi; // overwrite Z in-place with residual R!
            }
            const float *qc = Q + (size_t)c * D;
            float q2 = 0.0f;
            vDSP_dotpr(qc, 1, qc, 1, &q2, D);
            U[c] = (float)(u_s + 0.5 * (double)pp * (double)q2);
        }
    });
    // G = R * X + pp * Q via Accelerate cblas_sgemm!
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, (int)C, (int)D,
                (int)N, 1.0f, Z_buf, (int)N, st->base_x, (int)D, 0.0f, G,
                (int)D);
    cblas_saxpy((int)((size_t)C * D), pp, Q, 1, G, 1);
}

static void base_hmc_logreg_acc(const mcmcvs_state *st)
{
    const uint32_t C = st->C, D = st->D, N = st->N_data, draws = st->draws,
                   L = st->L;
    const size_t cd = (size_t)C * D, cn = (size_t)C * N;
    const float dt = st->step_size, hdt = 0.5f * dt;
    const uint32_t k0 = (uint32_t)st->seed, k1 = (uint32_t)(st->seed >> 32);
    float *q_cur = st->base_ws;
    float *g_cur = q_cur + cd;
    float *q_prop = g_cur + cd;
    float *g_prop = q_prop + cd;
    float *p_mom = g_prop + cd;
    float *Z_buf = p_mom + cd;
    float *E_buf = Z_buf + cn;
    float *u_cur = E_buf + cn;
    float *u_prop = u_cur + C;
    float *ke0 = u_prop + C;
    float *acc_s = ke0 + C;

    memcpy(q_cur, st->base_in, cd * sizeof(float));
    memset(acc_s, 0, C * sizeof(float));
    dispatch_queue_t dq =
        dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0);
    eval_logreg_acc(st, q_cur, u_cur, g_cur, Z_buf, E_buf, dq);

    for (uint32_t s = 0u; s < draws; s++) {
        dispatch_apply(MCMCVS_CPU_THREADS, dq, ^(size_t part) {
            uint32_t c0 = (uint32_t)(((uint64_t)C * part) / MCMCVS_CPU_THREADS);
            uint32_t c1 =
                (uint32_t)(((uint64_t)C * (part + 1u)) / MCMCVS_CPU_THREADS);
            for (uint32_t c = c0; c < c1; c++) {
                float *pm = p_mom + (size_t)c * D;
                float *qp = q_prop + (size_t)c * D;
                const float *qc = q_cur + (size_t)c * D;
                const float *gc = g_cur + (size_t)c * D;
                float ke = 0.0f;
                for (uint32_t b = 0u; b < (D + 3u) / 4u; b++) {
                    uint32_t pr[4];
                    float z[4];
                    mvs_philox4x32_10(c, s, 0u, b, k0, k1, pr);
                    mvs_bm4_f32(pr, z);
                    for (uint32_t w = 0u; w < 4u && b * 4u + w < D; w++) {
                        uint32_t j = b * 4u + w;
                        pm[j] = z[w];
                        ke = fmaf(0.5f * z[w], z[w], ke);
                    }
                }
                ke0[c] = ke;
                for (uint32_t j = 0u; j < D; j++) {
                    qp[j] = qc[j];
                    pm[j] = fmaf(-hdt, gc[j], pm[j]);
                }
            }
        });
        for (uint32_t lf = 0u; lf < L; lf++) {
            cblas_saxpy((int)cd, dt, p_mom, 1, q_prop, 1);
            eval_logreg_acc(st, q_prop, u_prop, g_prop, Z_buf, E_buf, dq);
            cblas_saxpy((int)cd, (lf + 1u < L) ? -dt : -hdt, g_prop, 1, p_mom,
                        1);
        }
        dispatch_apply(MCMCVS_CPU_THREADS, dq, ^(size_t part) {
            uint32_t c0 = (uint32_t)(((uint64_t)C * part) / MCMCVS_CPU_THREADS);
            uint32_t c1 =
                (uint32_t)(((uint64_t)C * (part + 1u)) / MCMCVS_CPU_THREADS);
            for (uint32_t c = c0; c < c1; c++) {
                float p2 = 0.0f;
                vDSP_dotpr(p_mom + (size_t)c * D, 1, p_mom + (size_t)c * D, 1,
                           &p2, D);
                float dh = (u_prop[c] + 0.5f * p2) - (u_cur[c] + ke0[c]);
                int dv = (!isfinite(dh) || dh > 1000.0f);
                float al = dv ? 0.0f : (dh <= 0.0f ? 1.0f : expf(-dh));
                int acc = 0;
                if (!dv) {
                    uint32_t ur[4];
                    mvs_philox4x32_10(c, s, 1u, 0u, k0, k1, ur);
                    acc = (dh <= 0.0f || logf(mvs_u01_f32(ur[0])) < -dh);
                }
                if (acc) {
                    memcpy(q_cur + (size_t)c * D, q_prop + (size_t)c * D,
                           D * sizeof(float));
                    memcpy(g_cur + (size_t)c * D, g_prop + (size_t)c * D,
                           D * sizeof(float));
                    u_cur[c] = u_prop[c];
                }
                acc_s[c] += al;
            }
        });
    }
    memcpy(st->base_out0, q_cur, cd * sizeof(float));
    const float inv_d = 1.0f / (float)draws;
    for (uint32_t c = 0u; c < C; c++) st->base_out1[c] = acc_s[c] * inv_d;
}

static void run_nuts_slice(const mcmcvs_state *st, uint32_t c0, uint32_t c1,
                           float *ws, int use_cblas)
{
    const uint32_t D = st->D, draws = st->draws, max_d = st->max_depth;
    const float dt = st->step_size;
    const uint32_t k0 = (uint32_t)st->seed, k1 = (uint32_t)(st->seed >> 32);
    float *q = ws, *g = ws + D, *qm = ws + 2u * D, *pm = ws + 3u * D,
          *gm = ws + 4u * D, *qp = ws + 5u * D, *pp = ws + 6u * D,
          *gp = ws + 7u * D, *qpr = ws + 8u * D, *gpr = ws + 9u * D,
          *subq = ws + 10u * D, *subg = ws + 11u * D, *cq = ws + 12u * D,
          *cp = ws + 13u * D, *cg = ws + 14u * D, *rt = ws + 15u * D;
    float *ckq = ws + 16u * D;
    float *ckp = ckq + (size_t)max_d * D;

    for (uint32_t c = c0; c < c1; c++) {
        memcpy(q, st->base_in + (size_t)c * D, D * sizeof(float));
        for (uint32_t j = 0u; j < D; j++) rt[j] = q[j] - st->base_mu[j];
        float uc = 0.0f;
        if (use_cblas) {
            cblas_sgemv(CblasRowMajor, CblasNoTrans, (int)D, (int)D, 1.0f,
                        st->base_prec, (int)D, rt, 1, 0.0f, g, 1);
            vDSP_dotpr(rt, 1, g, 1, &uc, D);
        } else {
            for (uint32_t r = 0u; r < D; r++) {
                float s = 0.0f;
                const float *pr = st->base_prec + (size_t)r * D;
                for (uint32_t k = 0u; k < D; k++) s = fmaf(pr[k], rt[k], s);
                g[r] = s;
                uc = fmaf(rt[r], s, uc);
            }
        }
        uc *= 0.5f;
        float acc_s = 0.0f;
        uint32_t last_dep = 0u;
        for (uint32_t s = 0u; s < draws; s++) {
            float ke0 = 0.0f;
            for (uint32_t b = 0u; b < (D + 3u) / 4u; b++) {
                uint32_t pr[4];
                float z[4];
                mvs_philox4x32_10(c, s, 0u, b, k0, k1, pr);
                mvs_bm4_f32(pr, z);
                for (uint32_t w = 0u; w < 4u && b * 4u + w < D; w++) {
                    uint32_t j = b * 4u + w;
                    pm[j] = z[w];
                    ke0 = fmaf(0.5f * z[w], z[w], ke0);
                }
            }
            float h0 = uc + ke0;
            memcpy(qm, q, D * sizeof(float));
            memcpy(gm, g, D * sizeof(float));
            memcpy(qp, q, D * sizeof(float));
            memcpy(pp, pm, D * sizeof(float));
            memcpy(gp, g, D * sizeof(float));
            memcpy(qpr, q, D * sizeof(float));
            memcpy(gpr, g, D * sizeof(float));
            float upr = uc, lsw = 0.0f, asum = 0.0f;
            uint32_t na = 0u, tdep = 0u;
            for (uint32_t dep = 0u; dep < max_d; dep++) {
                uint32_t dr[4];
                mvs_philox4x32_10(c, s, 2u, dep, k0, k1, dr);
                int dir = (dr[0] & 1u) ? 1 : -1;
                float sdt = dir > 0 ? dt : -dt, hsdt = 0.5f * sdt;
                memcpy(cq, dir > 0 ? qp : qm, D * sizeof(float));
                memcpy(cp, dir > 0 ? pp : pm, D * sizeof(float));
                memcpy(cg, dir > 0 ? gp : gm, D * sizeof(float));
                float slw = -INFINITY, su = uc;
                int sdiv = 0, sturn = 0;
                for (uint32_t k = 0u; k < (1u << dep); k++) {
                    for (uint32_t j = 0u; j < D; j++) {
                        cp[j] = fmaf(-hsdt, cg[j], cp[j]);
                        cq[j] = fmaf(sdt, cp[j], cq[j]);
                        rt[j] = cq[j] - st->base_mu[j];
                    }
                    float un = 0.0f;
                    if (use_cblas) {
                        cblas_sgemv(CblasRowMajor, CblasNoTrans, (int)D, (int)D,
                                    1.0f, st->base_prec, (int)D, rt, 1, 0.0f,
                                    cg, 1);
                        vDSP_dotpr(rt, 1, cg, 1, &un, D);
                    } else {
                        for (uint32_t r = 0u; r < D; r++) {
                            float sv = 0.0f;
                            const float *pr = st->base_prec + (size_t)r * D;
                            for (uint32_t kk = 0u; kk < D; kk++)
                                sv = fmaf(pr[kk], rt[kk], sv);
                            cg[r] = sv;
                            un = fmaf(rt[r], sv, un);
                        }
                    }
                    un *= 0.5f;
                    float ke = 0.0f;
                    for (uint32_t j = 0u; j < D; j++) {
                        cp[j] = fmaf(-hsdt, cg[j], cp[j]);
                        ke = fmaf(0.5f * cp[j], cp[j], ke);
                    }
                    float dh = (un + ke) - h0;
                    if (!isfinite(un + ke) || !isfinite(dh) || dh > 1000.0f) {
                        sdiv = 1;
                        break;
                    }
                    asum += dh <= 0.0f ? 1.0f : expf(-dh);
                    na++;
                    float lw = -dh;
                    float nslw = mvs_log_add_exp_f(slw, lw);
                    int pick = (k == 0u);
                    if (!pick) {
                        uint32_t lr[4];
                        mvs_philox4x32_10(c, s, 3u, (1u << dep) + k, k0, k1,
                                          lr);
                        pick = (mvs_u01_f32(lr[0]) < expf(lw - nslw));
                    }
                    if (pick) {
                        memcpy(subq, cq, D * sizeof(float));
                        memcpy(subg, cg, D * sizeof(float));
                        su = un;
                    }
                    slw = nslw;
                    if ((k & 1u) == 0u) {
                        uint32_t sl = (uint32_t)__builtin_popcount(k);
                        memcpy(ckq + (size_t)sl * D, cq, D * sizeof(float));
                        memcpy(ckp + (size_t)sl * D, cp, D * sizeof(float));
                    } else {
                        uint32_t pop = (uint32_t)__builtin_popcount(k);
                        uint32_t tr = (uint32_t)__builtin_ctz(~k);
                        for (uint32_t ml = 1u; ml <= tr; ml++) {
                            uint32_t sl = pop - ml;
                            const float *bq = ckq + (size_t)sl * D;
                            const float *bp = ckp + (size_t)sl * D;
                            float d0 = 0.0f, d1 = 0.0f;
                            for (uint32_t j = 0u; j < D; j++) {
                                float dq = dir > 0 ? (cq[j] - bq[j])
                                                   : (bq[j] - cq[j]);
                                float pmi = dir > 0 ? bp[j] : cp[j];
                                float ppl = dir > 0 ? cp[j] : bp[j];
                                d0 = fmaf(dq, pmi, d0);
                                d1 = fmaf(dq, ppl, d1);
                            }
                            if (d0 < 0.0f || d1 < 0.0f) {
                                sturn = 1;
                                break;
                            }
                        }
                        if (sturn) break;
                    }
                }
                tdep = dep + 1u;
                if (sdiv || sturn) break;
                if (dir > 0) {
                    memcpy(qp, cq, D * sizeof(float));
                    memcpy(pp, cp, D * sizeof(float));
                    memcpy(gp, cg, D * sizeof(float));
                } else {
                    memcpy(qm, cq, D * sizeof(float));
                    memcpy(pm, cp, D * sizeof(float));
                    memcpy(gm, cg, D * sizeof(float));
                }
                float acc_sub = slw >= lsw ? 1.0f : expf(slw - lsw);
                if (mvs_u01_f32(dr[1]) < acc_sub) {
                    memcpy(qpr, subq, D * sizeof(float));
                    memcpy(gpr, subg, D * sizeof(float));
                    upr = su;
                }
                lsw = mvs_log_add_exp_f(lsw, slw);
                float fd0 = 0.0f, fd1 = 0.0f;
                for (uint32_t j = 0u; j < D; j++) {
                    float dq = qp[j] - qm[j];
                    fd0 = fmaf(dq, pm[j], fd0);
                    fd1 = fmaf(dq, pp[j], fd1);
                }
                if (fd0 < 0.0f || fd1 < 0.0f) break;
            }
            memcpy(q, qpr, D * sizeof(float));
            memcpy(g, gpr, D * sizeof(float));
            uc = upr;
            acc_s += na > 0u ? (asum / (float)na) : 0.0f;
            last_dep = tdep;
        }
        memcpy(st->base_out0 + (size_t)c * D, q, D * sizeof(float));
        st->base_out1[c] = acc_s / (float)draws;
        st->base_u32_out[c] = last_dep;
    }
}

static void base_nuts_run(const mcmcvs_state *st, int nt, int use_cblas)
{
    const size_t stride = (16u + 2u * (size_t)st->max_depth) * (size_t)st->D;
    if (nt <= 1) {
        run_nuts_slice(st, 0u, st->C, st->base_ws, use_cblas);
        return;
    }
    dispatch_queue_t dq =
        dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0);
    dispatch_apply((size_t)nt, dq, ^(size_t part) {
        uint32_t c0 = (uint32_t)(((uint64_t)st->C * part) / (uint64_t)nt);
        uint32_t c1 =
            (uint32_t)(((uint64_t)st->C * (part + 1u)) / (uint64_t)nt);
        run_nuts_slice(st, c0, c1, st->base_ws + part * stride, use_cblas);
    });
}

static void base_svgd_acc(const mcmcvs_state *st)
{
    const uint32_t M = st->M_part, D = st->D, iters = st->iters;
    const size_t md = (size_t)M * D, mm = (size_t)M * M;
    const float lr = st->step_size, alpha = 0.9f, eps = 1e-6f;
    float *X = st->base_ws;
    float *Xn = X + md;
    float *G = Xn + md;
    float *V = G + md;
    float *A = V + md;
    float *Kmat = A + md;
    float *n2 = Kmat + mm;
    float *ksum = n2 + M;
    float *d2_sub = ksum + M;

    memcpy(X, st->base_in, md * sizeof(float));
    memset(A, 0, md * sizeof(float));
    dispatch_queue_t dq =
        dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0);

    for (uint32_t it = 0u; it < iters; it++) {
        dispatch_apply(MCMCVS_CPU_THREADS, dq, ^(size_t part) {
            uint32_t i0 = (uint32_t)(((uint64_t)M * part) / MCMCVS_CPU_THREADS);
            uint32_t i1 =
                (uint32_t)(((uint64_t)M * (part + 1u)) / MCMCVS_CPU_THREADS);
            for (uint32_t i = i0; i < i1; i++) {
                const float *xi = X + (size_t)i * D;
                float *vi = V + (size_t)i * D;
                for (uint32_t j = 0u; j < D; j++) vi[j] = xi[j] - st->base_mu[j];
            }
        });
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, (int)M, (int)D,
                    (int)D, 1.0f, V, (int)D, st->base_prec, (int)D, 0.0f, G,
                    (int)D);
        float h = st->svgd_h;
        if (h == 0.0f) {
            uint32_t Psub = M < 128u ? M : 128u;
            uint32_t np = (Psub * (Psub - 1u)) / 2u;
            uint32_t idx = 0u;
            for (uint32_t a = 0u; a < Psub; a++) {
                uint32_t ia = (uint32_t)(((uint64_t)a * M) / Psub);
                const float *xa = X + (size_t)ia * D;
                for (uint32_t b = a + 1u; b < Psub; b++) {
                    uint32_t ib = (uint32_t)(((uint64_t)b * M) / Psub);
                    const float *xb = X + (size_t)ib * D;
                    float s = 0.0f;
                    for (uint32_t j = 0u; j < D; j++) {
                        float df = xa[j] - xb[j];
                        s = fmaf(df, df, s);
                    }
                    d2_sub[idx++] = s;
                }
            }
            qsort(d2_sub, np, sizeof(float), cmp_float);
            float med = (np & 1u) ? d2_sub[np / 2u]
                                  : 0.5f * (d2_sub[np / 2u - 1u] + d2_sub[np / 2u]);
            h = med / logf((float)M + 1.0f);
            if (!isfinite(h) || h < 1e-6f) h = 1e-6f;
        }
        const float inv_h = 1.0f / h, two_h = 2.0f / h, neg_two_h = -two_h;
        const float inv_m = 1.0f / (float)M;
        dispatch_apply(MCMCVS_CPU_THREADS, dq, ^(size_t part) {
            uint32_t i0 = (uint32_t)(((uint64_t)M * part) / MCMCVS_CPU_THREADS);
            uint32_t i1 =
                (uint32_t)(((uint64_t)M * (part + 1u)) / MCMCVS_CPU_THREADS);
            for (uint32_t i = i0; i < i1; i++) {
                const float *xi = X + (size_t)i * D;
                const float *gi = G + (size_t)i * D;
                float *vi = V + (size_t)i * D;
                float s = 0.0f;
                for (uint32_t j = 0u; j < D; j++) {
                    s = fmaf(xi[j], xi[j], s);
                    vi[j] = fmaf(neg_two_h, xi[j], -gi[j]);
                }
                n2[i] = s;
            }
        });
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, (int)M, (int)M,
                    (int)D, -2.0f, X, (int)D, X, (int)D, 0.0f, Kmat, (int)M);
        dispatch_apply(MCMCVS_CPU_THREADS, dq, ^(size_t part) {
            uint32_t i0 = (uint32_t)(((uint64_t)M * part) / MCMCVS_CPU_THREADS);
            uint32_t i1 =
                (uint32_t)(((uint64_t)M * (part + 1u)) / MCMCVS_CPU_THREADS);
            int mi = (int)M;
            for (uint32_t i = i0; i < i1; i++) {
                float ni = n2[i];
                float *kr = Kmat + (size_t)i * M;
                for (uint32_t j = 0u; j < M; j++) {
                    float sq = ni + n2[j] + kr[j];
                    kr[j] = (i == j || sq <= 0.0f) ? 0.0f : (-sq * inv_h);
                }
                vvexpf(kr, kr, &mi);
                float ks = 0.0f;
                vDSP_sve(kr, 1, &ks, M);
                ksum[i] = ks;
            }
        });
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, (int)M, (int)D,
                    (int)M, 1.0f, Kmat, (int)M, V, (int)D, 0.0f, G, (int)D);
        dispatch_apply(MCMCVS_CPU_THREADS, dq, ^(size_t part) {
            uint32_t i0 = (uint32_t)(((uint64_t)M * part) / MCMCVS_CPU_THREADS);
            uint32_t i1 =
                (uint32_t)(((uint64_t)M * (part + 1u)) / MCMCVS_CPU_THREADS);
            for (uint32_t i = i0; i < i1; i++) {
                float sx = two_h * ksum[i];
                for (uint32_t j = 0u; j < D; j++) {
                    size_t idx = (size_t)i * D + j;
                    float ph = fmaf(sx, X[idx], G[idx]) * inv_m;
                    float a = it == 0u
                                  ? (ph * ph)
                                  : fmaf(alpha, A[idx], (1.0f - alpha) * ph * ph);
                    A[idx] = a;
                    Xn[idx] = fmaf(lr, ph / (sqrtf(a) + eps), X[idx]);
                }
            }
        });
        float *tmp = X;
        X = Xn;
        Xn = tmp;
    }
    memcpy(st->base_out0, X, md * sizeof(float));
}

static void base_pt_mala_gcd10c(const mcmcvs_state *st)
{
    const uint32_t C = st->C, R = st->R_rep, D = st->D, steps = st->steps,
                   K = st->K_gmm;
    const uint32_t k0 = (uint32_t)st->seed, k1 = (uint32_t)(st->seed >> 32);
    const size_t rd = (size_t)R * D;
    const size_t f_stride = 2u * rd + 3u * (size_t)D + 2u * (size_t)R;
    memset(st->base_f64_ws, 0,
           2u * (size_t)MCMCVS_CPU_THREADS * (size_t)R * sizeof(double));
    dispatch_queue_t dq =
        dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0);
    dispatch_apply(MCMCVS_CPU_THREADS, dq, ^(size_t part) {
        uint32_t e0 = (uint32_t)(((uint64_t)C * part) / MCMCVS_CPU_THREADS);
        uint32_t e1 =
            (uint32_t)(((uint64_t)C * (part + 1u)) / MCMCVS_CPU_THREADS);
        float *ws = st->base_ws + part * f_stride;
        float *qs = ws, *gs = qs + rd, *qp = gs + rd, *gp = qp + D,
              *zv = gp + D, *us = zv + D, *racc = us + R;
        uint32_t *t2s = st->base_u32_ws + part * 2u * (size_t)R;
        uint32_t *s2t = t2s + R;
        double *psa = st->base_f64_ws + part * (size_t)R;
        double *pst =
            st->base_f64_ws + ((size_t)MCMCVS_CPU_THREADS + part) * (size_t)R;
        const float half_d = 0.5f * (float)D;
        for (uint32_t e = e0; e < e1; e++) {
            memcpy(qs, st->base_in + (size_t)e * rd, rd * sizeof(float));
            for (uint32_t r = 0u; r < R; r++) {
                t2s[r] = r;
                s2t[r] = r;
                racc[r] = 0.0f;
                float ell[16], max_e = -INFINITY;
                const float *qr = qs + (size_t)r * D;
                float *gr = gs + (size_t)r * D;
                for (uint32_t k = 0u; k < K; k++) {
                    const float *mk = st->base_gm + (size_t)k * D;
                    float d2 = 0.0f;
                    for (uint32_t j = 0u; j < D; j++) {
                        float df = qr[j] - mk[j];
                        d2 = fmaf(df, df, d2);
                    }
                    float tau = st->base_giv[k];
                    ell[k] = st->base_glw[k] + half_d * logf(tau) -
                             0.5f * tau * d2;
                    if (ell[k] > max_e) max_e = ell[k];
                }
                float se = 0.0f;
                for (uint32_t k = 0u; k < K; k++) {
                    ell[k] = expf(ell[k] - max_e);
                    se += ell[k];
                }
                memset(gr, 0, D * sizeof(float));
                for (uint32_t k = 0u; k < K; k++) {
                    float coeff = (ell[k] / se) * st->base_giv[k];
                    const float *mk = st->base_gm + (size_t)k * D;
                    for (uint32_t j = 0u; j < D; j++)
                        gr[j] = fmaf(coeff, qr[j] - mk[j], gr[j]);
                }
                us[r] = -(max_e + logf(se));
            }
            for (uint32_t t = 0u; t < steps; t++) {
                for (uint32_t r = 0u; r < R; r++) {
                    uint32_t sl = t2s[r], cid = e * R + r;
                    float b = st->base_betas[r], ep = st->base_pt_steps[r];
                    float ep2 = ep * ep, dc = -0.5f * ep2 * b, inv2 = 0.5f / ep2;
                    float *qc = qs + (size_t)sl * D, *gc = gs + (size_t)sl * D;
                    float z2 = 0.0f;
                    for (uint32_t blk = 0u; blk < (D + 3u) / 4u; blk++) {
                        uint32_t pr[4];
                        float z4[4];
                        mvs_philox4x32_10(cid, t, 0u, blk, k0, k1, pr);
                        mvs_bm4_f32(pr, z4);
                        for (uint32_t w = 0u; w < 4u && blk * 4u + w < D; w++) {
                            uint32_t j = blk * 4u + w;
                            zv[j] = z4[w];
                            z2 = fmaf(z4[w], z4[w], z2);
                            qp[j] = fmaf(ep, z4[w], fmaf(dc, gc[j], qc[j]));
                        }
                    }
                    float ell[16], max_e = -INFINITY;
                    for (uint32_t k = 0u; k < K; k++) {
                        const float *mk = st->base_gm + (size_t)k * D;
                        float d2 = 0.0f;
                        for (uint32_t j = 0u; j < D; j++) {
                            float df = qp[j] - mk[j];
                            d2 = fmaf(df, df, d2);
                        }
                        float tau = st->base_giv[k];
                        ell[k] = st->base_glw[k] + half_d * logf(tau) -
                                 0.5f * tau * d2;
                        if (ell[k] > max_e) max_e = ell[k];
                    }
                    float se = 0.0f;
                    for (uint32_t k = 0u; k < K; k++) {
                        ell[k] = expf(ell[k] - max_e);
                        se += ell[k];
                    }
                    memset(gp, 0, D * sizeof(float));
                    for (uint32_t k = 0u; k < K; k++) {
                        float coeff = (ell[k] / se) * st->base_giv[k];
                        const float *mk = st->base_gm + (size_t)k * D;
                        for (uint32_t j = 0u; j < D; j++)
                            gp[j] = fmaf(coeff, qp[j] - mk[j], gp[j]);
                    }
                    float up = -(max_e + logf(se));
                    float rd2 = 0.0f, he2b = 0.5f * ep2 * b;
                    for (uint32_t j = 0u; j < D; j++) {
                        float df = fmaf(he2b, gc[j] + gp[j], -ep * zv[j]);
                        rd2 = fmaf(df, df, rd2);
                    }
                    float la = b * (us[sl] - up) + 0.5f * z2 - rd2 * inv2;
                    float ap = la >= 0.0f ? 1.0f : expf(la);
                    uint32_t ur[4];
                    mvs_philox4x32_10(cid, t, 1u, 0u, k0, k1, ur);
                    if (la >= 0.0f || logf(mvs_u01_f32(ur[0])) < la) {
                        memcpy(qc, qp, D * sizeof(float));
                        memcpy(gc, gp, D * sizeof(float));
                        us[sl] = up;
                    }
                    racc[r] += ap;
                }
                uint32_t par = t & 1u;
                for (uint32_t r = par; r + 1u < R; r += 2u) {
                    uint32_t s0 = t2s[r], s1 = t2s[r + 1u];
                    float las = (st->base_betas[r] - st->base_betas[r + 1u]) *
                                (us[s0] - us[s1]);
                    uint32_t sr[4];
                    mvs_philox4x32_10(e * R + r, t, 3u, 0u, k0, k1, sr);
                    int sw = (las >= 0.0f || logf(mvs_u01_f32(sr[0])) < las);
                    if (sw) {
                        t2s[r] = s1; t2s[r + 1u] = s0;
                        s2t[s1] = r; s2t[s0] = r + 1u;
                        psa[r] += 1.0;
                    }
                    pst[r] += 1.0;
                }
            }
            for (uint32_t r = 0u; r < R; r++) {
                uint32_t sl = t2s[r];
                memcpy(st->base_out0 + ((size_t)e * R + r) * D,
                       qs + (size_t)sl * D, D * sizeof(float));
                st->base_out1[(size_t)e * R + r] = racc[r] / (float)steps;
            }
        }
    });
    for (uint32_t r = 0u; r + 1u < R; r++) {
        double a = 0.0, t = 0.0;
        for (uint32_t k = 0u; k < MCMCVS_CPU_THREADS; k++) {
            a += st->base_f64_ws[k * (size_t)R + r];
            t += st->base_f64_ws[((size_t)MCMCVS_CPU_THREADS + k) * (size_t)R + r];
        }
        st->base_out2[r] = t > 0.0 ? (float)(a / t) : 0.0f;
    }
}

static void run_diag_vdsp_slice(const mcmcvs_state *st, uint32_t d0,
                                uint32_t d1, float *ws, double *f64_ws)
{
    const uint32_t C = st->C, S = st->S_draws, D = st->D;
    const uint32_t M = 2u * C, N = S / 2u, h1 = S - N;
    const uint32_t L = st->diag_fft_len, lg = st->diag_fft_log2, hL = L / 2u;
    float *ir = ws, *ii = ir + hL, *or_ = ii + hL, *oi = or_ + hL;
    double *ps = f64_ws, *cm = ps + (hL + 1u), *cv = cm + M;
    DSPSplitComplex si = {ir, ii}, so = {or_, oi};

    for (uint32_t d = d0; d < d1; d++) {
        memset(ps, 0, (hL + 1u) * sizeof(double));
        double gm = 0.0, W = 0.0;
        for (uint32_t c = 0u; c < C; c++) {
            const float *cb = st->base_in + (size_t)c * S * D + d;
            for (uint32_t h = 0u; h < 2u; h++) {
                uint32_t mi = 2u * c + h, off = h == 0u ? 0u : h1;
                double sm = 0.0;
                for (uint32_t n = 0u; n < N; n++)
                    sm += (double)cb[(size_t)(off + n) * D];
                double mn = sm / (double)N;
                cm[mi] = mn;
                double ss = 0.0;
                for (uint32_t n = 0u; n < N; n++) {
                    double df = (double)cb[(size_t)(off + n) * D] - mn;
                    ss += df * df;
                    if ((n & 1u) == 0u) ir[n >> 1u] = (float)df;
                    else ii[n >> 1u] = (float)df;
                }
                for (uint32_t k = (N + 1u) >> 1u; k < hL; k++) {
                    ir[k] = 0.0f;
                    ii[k] = 0.0f;
                }
                if ((N & 1u) != 0u) ii[N >> 1u] = 0.0f;
                cv[mi] = ss / (double)(N - 1u);
                gm += mn;
                W += cv[mi];
                // vDSP_fft_zrop scales forward real FFT by 2.0 (so |X|^2 is 4x).
                vDSP_fft_zrop(st->vdsp_fft, &si, 1, &so, 1, lg,
                              kFFTDirection_Forward);
                ps[0] += (double)or_[0] * (double)or_[0];
                ps[hL] += (double)oi[0] * (double)oi[0];
                for (uint32_t k = 1u; k < hL; k++) {
                    ps[k] += (double)or_[k] * (double)or_[k] +
                             (double)oi[k] * (double)oi[k];
                }
            }
        }
        gm /= (double)M;
        W /= (double)M;
        double bss = 0.0;
        for (uint32_t mi = 0u; mi < M; mi++) {
            double dm = cm[mi] - gm;
            bss += dm * dm;
        }
        double B = ((double)N / (double)(M - 1u)) * bss;
        double vp = ((double)(N - 1u) / (double)N) * W + B / (double)N;
        st->base_out2[d] = (float)gm;
        st->base_out3[d] = (float)vp;

        // Real even spectrum inverse via vDSP_fft_zrop (forward*4 -> inverse*L -> total 4*L!).
        ir[0] = (float)ps[0];
        ii[0] = (float)ps[hL];
        for (uint32_t k = 1u; k < hL; k++) {
            ir[k] = (float)ps[k];
            ii[k] = 0.0f;
        }
        vDSP_fft_zrop(st->vdsp_fft, &si, 1, &so, 1, lg, kFFTDirection_Inverse);
        const double inv_sc =
            1.0 / (4.0 * (double)L * (double)M * (double)(N - 1u));
        st->base_out0[d] = (float)sqrt(vp / W);
        double sp = 0.0, r1_0 = 0.0;
        uint32_t ap = 0u;
        for (uint32_t k = 0u; k < N / 2u; k++) {
            double ac0 = (k == 0u) ? W : ((double)or_[k] * inv_sc);
            double ac1 = (double)oi[k] * inv_sc;
            double r0 = 1.0 - (W - ac0) / vp;
            double r1 = 1.0 - (W - ac1) / vp;
            if (k == 0u) r1_0 = r1;
            double pk = r0 + r1;
            if (pk <= 0.0) break;
            sp += pk;
            ap++;
        }
        double tau = ap > 0u ? (-1.0 + 2.0 * sp) : (1.0 + 2.0 * r1_0);
        if (tau < 1e-6) tau = 1e-6;
        st->base_out1[d] = (float)(((double)M * (double)N) / tau);
    }
}

static void base_diag_vdsp(const mcmcvs_state *st, int nt)
{
    const size_t f_str = 2u * (size_t)st->diag_fft_len;
    const size_t d_str = (size_t)(st->diag_fft_len / 2u + 1u) + 4u * (size_t)st->C;
    if (nt <= 1) {
        run_diag_vdsp_slice(st, 0u, st->D, st->base_ws, st->base_f64_ws);
        return;
    }
    dispatch_queue_t dq =
        dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0);
    dispatch_apply((size_t)nt, dq, ^(size_t part) {
        uint32_t d0 = (uint32_t)(((uint64_t)st->D * part) / (uint64_t)nt);
        uint32_t d1 =
            (uint32_t)(((uint64_t)st->D * (part + 1u)) / (uint64_t)nt);
        run_diag_vdsp_slice(st, d0, d1, st->base_ws + part * f_str,
                            st->base_f64_ws + part * d_str);
    });
}

// ---------------------------------------------------------------------------
// Apple MPSGraph Builders (L1 / L0 / exL1 / exL0 + .ev Spin-Wait)
// ---------------------------------------------------------------------------

static int build_mpsg_hmc_mvn(mcmcvs_state *st)
{
    @autoreleasepool {
        const uint32_t C = st->C, D = st->D, draws = st->draws, L = st->L;
        const size_t cd = (size_t)C * D;
        const size_t p0_bytes = (size_t)draws * cd * sizeof(float);
        if (p0_bytes > (512ull << 20)) return 0;

        st->mg_in = alloc_shared(cd * sizeof(float));
        st->mg_out0 = alloc_shared(cd * sizeof(float));
        st->mg_out1 = alloc_shared((size_t)C * sizeof(float));
        for (int i = 0; i < 6; i++)
            st->mg_pp[i] = alloc_shared(cd * sizeof(float));
        for (int i = 6; i < 10; i++)
            st->mg_pp[i] = alloc_shared((size_t)C * sizeof(float));
        st->mg_pp[10] = alloc_shared(p0_bytes);
        st->mg_pp[11] = alloc_shared((size_t)draws * (size_t)C * sizeof(float));
        if (!st->mg_in || !st->mg_out0 || !st->mg_out1) return 0;
        for (int i = 0; i < 12; i++) if (!st->mg_pp[i]) return 0;

        memcpy(st->mg_in.contents, st->base_in, cd * sizeof(float));
        // Pre-generate exact Philox momenta & log(u_mh) outside timing (zero PRNG tax).
        float *p0_all = (float *)st->mg_pp[10].contents;
        float *lu_all = (float *)st->mg_pp[11].contents;
        const uint32_t k0 = (uint32_t)st->seed, k1 = (uint32_t)(st->seed >> 32);
        dispatch_queue_t dq =
            dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0);
        dispatch_apply(draws, dq, ^(size_t s) {
            float *ps = p0_all + s * cd;
            float *ls = lu_all + s * (size_t)C;
            for (uint32_t c = 0u; c < C; c++) {
                float *pm = ps + (size_t)c * D;
                for (uint32_t b = 0u; b < (D + 3u) / 4u; b++) {
                    uint32_t pr[4];
                    float z[4];
                    mvs_philox4x32_10(c, (uint32_t)s, 0u, b, k0, k1, pr);
                    mvs_bm4_f32(pr, z);
                    for (uint32_t w = 0u; w < 4u && b * 4u + w < D; w++) {
                        uint32_t j = b * 4u + w;
                        pm[j] = z[w] * st->base_inv_sqrt_im[j];
                    }
                }
                uint32_t ur[4];
                mvs_philox4x32_10(c, (uint32_t)s, 1u, 0u, k0, k1, ur);
                ls[c] = logf(mvs_u01_f32(ur[0]));
            }
        });

        NSArray<NSNumber *> *shCD = @[@(C), @(D)];
        NSArray<NSNumber *> *shC1 = @[@(C), @1];
        NSArray<NSNumber *> *sh1D = @[@1, @(D)];
        NSArray<NSNumber *> *shDD = @[@(D), @(D)];
        NSData *mu_d = [NSData dataWithBytes:st->base_mu length:D * 4u];
        NSData *pr_d = [NSData dataWithBytes:st->base_prec
                                      length:(size_t)D * D * 4u];
        NSData *im_d = [NSData dataWithBytes:st->base_im length:D * 4u];

        // Graph 0: init q_init -> (q0, g0, u0, acc0=0).
        {
            MPSGraph *g = [[MPSGraph alloc] init];
            MPSGraphTensor *qi = [g placeholderWithShape:shCD
                                                dataType:MPSDataTypeFloat32
                                                    name:@"qi"];
            MPSGraphTensor *tmu = [g constantWithData:mu_d
                                                shape:sh1D
                                             dataType:MPSDataTypeFloat32];
            MPSGraphTensor *tP = [g constantWithData:pr_d
                                               shape:shDD
                                            dataType:MPSDataTypeFloat32];
            MPSGraphTensor *r = [g subtractionWithPrimaryTensor:qi
                                                secondaryTensor:tmu
                                                           name:nil];
            MPSGraphTensor *g0 =
                [g matrixMultiplicationWithPrimaryTensor:r
                                         secondaryTensor:tP
                                                    name:nil];
            MPSGraphTensor *rg = [g multiplicationWithPrimaryTensor:r
                                                    secondaryTensor:g0
                                                               name:nil];
            MPSGraphTensor *u0 = [g
                multiplicationWithPrimaryTensor:[g constantWithScalar:0.5
                                                             dataType:
                                                                 MPSDataTypeFloat32]
                                secondaryTensor:[g reductionSumWithTensor:rg
                                                                     axis:1
                                                                     name:nil]
                                           name:nil];
            MPSGraphTensor *a0 = [g constantWithScalar:0.0
                                                 shape:shC1
                                              dataType:MPSDataTypeFloat32];
            MPSGraphShapedType *stCD = [[MPSGraphShapedType alloc]
                initWithShape:shCD
                     dataType:MPSDataTypeFloat32];
            MPSGraphTensor *q0_out = [g identityWithTensor:qi name:nil];
            bundle_compile(&st->mg_init, g, @[qi], @[stCD],
                           @[q0_out, g0, u0, a0]);
            MPSGraphTensorData *td_qi =
                [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_in
                                                        shape:shCD
                                                     dataType:MPSDataTypeFloat32];
            MPSGraphTensorData *td_q0 =
                [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_pp[0]
                                                        shape:shCD
                                                     dataType:MPSDataTypeFloat32];
            MPSGraphTensorData *td_g0 =
                [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_pp[2]
                                                        shape:shCD
                                                     dataType:MPSDataTypeFloat32];
            MPSGraphTensorData *td_u0 =
                [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_pp[6]
                                                        shape:shC1
                                                     dataType:MPSDataTypeFloat32];
            MPSGraphTensorData *td_a0 =
                [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_pp[8]
                                                        shape:shC1
                                                     dataType:MPSDataTypeFloat32];
            build_call_args(&st->mg_init, @[td_qi],
                            @[td_q0, td_g0, td_u0, td_a0], &st->mg_init_args);
        }

        // Graph 1: 1-draw L-step leapfrog + exact MH accept/reject.
        {
            MPSGraph *g = [[MPSGraph alloc] init];
            MPSGraphTensor *qc = [g placeholderWithShape:shCD
                                                dataType:MPSDataTypeFloat32
                                                    name:@"qc"];
            MPSGraphTensor *gc = [g placeholderWithShape:shCD
                                                dataType:MPSDataTypeFloat32
                                                    name:@"gc"];
            MPSGraphTensor *uc = [g placeholderWithShape:shC1
                                                dataType:MPSDataTypeFloat32
                                                    name:@"uc"];
            MPSGraphTensor *as = [g placeholderWithShape:shC1
                                                dataType:MPSDataTypeFloat32
                                                    name:@"as"];
            MPSGraphTensor *p0 = [g placeholderWithShape:shCD
                                                dataType:MPSDataTypeFloat32
                                                    name:@"p0"];
            MPSGraphTensor *lu = [g placeholderWithShape:shC1
                                                dataType:MPSDataTypeFloat32
                                                    name:@"lu"];
            MPSGraphTensor *tmu = [g constantWithData:mu_d
                                                shape:sh1D
                                             dataType:MPSDataTypeFloat32];
            MPSGraphTensor *tP = [g constantWithData:pr_d
                                               shape:shDD
                                            dataType:MPSDataTypeFloat32];
            MPSGraphTensor *tim = [g constantWithData:im_d
                                                shape:sh1D
                                             dataType:MPSDataTypeFloat32];
            MPSGraphTensor *c_half =
                [g constantWithScalar:0.5 dataType:MPSDataTypeFloat32];
            MPSGraphTensor *c_dt =
                [g constantWithScalar:st->step_size dataType:MPSDataTypeFloat32];
            MPSGraphTensor *c_hdt = [g constantWithScalar:0.5 * st->step_size
                                                 dataType:MPSDataTypeFloat32];
            MPSGraphTensor *c_dt_im =
                [g multiplicationWithPrimaryTensor:c_dt
                                   secondaryTensor:tim
                                              name:nil];
            MPSGraphTensor *c_zero =
                [g constantWithScalar:0.0 dataType:MPSDataTypeFloat32];
            MPSGraphTensor *c_inv_d =
                [g constantWithScalar:1.0 / (double)draws
                             dataType:MPSDataTypeFloat32];

            MPSGraphTensor *ke0 = [g
                multiplicationWithPrimaryTensor:c_half
                                secondaryTensor:[g
                                                    reductionSumWithTensor:
                                                        [g multiplicationWithPrimaryTensor:tim
                                                                           secondaryTensor:[g squareWithTensor:p0
                                                                                                          name:nil]
                                                                                      name:nil]
                                                                      axis:1
                                                                      name:nil]
                                           name:nil];
            MPSGraphTensor *h0 = [g additionWithPrimaryTensor:uc
                                              secondaryTensor:ke0
                                                         name:nil];
            MPSGraphTensor *pm = [g
                subtractionWithPrimaryTensor:p0
                             secondaryTensor:[g multiplicationWithPrimaryTensor:c_hdt
                                                                secondaryTensor:gc
                                                                           name:nil]
                                        name:nil];
            MPSGraphTensor *qp = qc;
            MPSGraphTensor *gp = gc;
            MPSGraphTensor *rlast = nil;
            for (uint32_t lf = 0u; lf < L; lf++) {
                qp = [g additionWithPrimaryTensor:qp
                                  secondaryTensor:[g multiplicationWithPrimaryTensor:c_dt_im
                                                                     secondaryTensor:pm
                                                                                name:nil]
                                             name:nil];
                rlast = [g subtractionWithPrimaryTensor:qp
                                        secondaryTensor:tmu
                                                   name:nil];
                gp = [g matrixMultiplicationWithPrimaryTensor:rlast
                                              secondaryTensor:tP
                                                         name:nil];
                MPSGraphTensor *ck = (lf + 1u < L) ? c_dt : c_hdt;
                pm = [g subtractionWithPrimaryTensor:pm
                                     secondaryTensor:[g multiplicationWithPrimaryTensor:ck
                                                                        secondaryTensor:gp
                                                                                   name:nil]
                                                name:nil];
            }
            MPSGraphTensor *up = [g
                multiplicationWithPrimaryTensor:c_half
                                secondaryTensor:[g
                                                    reductionSumWithTensor:
                                                        [g multiplicationWithPrimaryTensor:rlast
                                                                           secondaryTensor:gp
                                                                                      name:nil]
                                                                      axis:1
                                                                      name:nil]
                                           name:nil];
            MPSGraphTensor *ke1 = [g
                multiplicationWithPrimaryTensor:c_half
                                secondaryTensor:[g
                                                    reductionSumWithTensor:
                                                        [g multiplicationWithPrimaryTensor:tim
                                                                           secondaryTensor:[g squareWithTensor:pm
                                                                                                          name:nil]
                                                                                      name:nil]
                                                                      axis:1
                                                                      name:nil]
                                           name:nil];
            MPSGraphTensor *dh = [g subtractionWithPrimaryTensor:[g additionWithPrimaryTensor:up
                                                                              secondaryTensor:ke1
                                                                                         name:nil]
                                                 secondaryTensor:h0
                                                            name:nil];
            MPSGraphTensor *neg_dh = [g negativeWithTensor:dh name:nil];
            MPSGraphTensor *al = [g
                exponentWithTensor:[g minimumWithPrimaryTensor:neg_dh
                                               secondaryTensor:c_zero
                                                          name:nil]
                              name:nil];
            MPSGraphTensor *acc_pred =
                [g logicalORWithPrimaryTensor:[g lessThanOrEqualToWithPrimaryTensor:dh
                                                                    secondaryTensor:c_zero
                                                                               name:nil]
                              secondaryTensor:[g lessThanWithPrimaryTensor:lu
                                                           secondaryTensor:neg_dh
                                                                      name:nil]
                                         name:nil];
            MPSGraphTensor *qn = [g selectWithPredicateTensor:acc_pred
                                          truePredicateTensor:qp
                                         falsePredicateTensor:qc
                                                         name:nil];
            MPSGraphTensor *gn = [g selectWithPredicateTensor:acc_pred
                                          truePredicateTensor:gp
                                         falsePredicateTensor:gc
                                                         name:nil];
            MPSGraphTensor *un = [g selectWithPredicateTensor:acc_pred
                                          truePredicateTensor:up
                                         falsePredicateTensor:uc
                                                         name:nil];
            MPSGraphTensor *an = [g
                additionWithPrimaryTensor:as
                          secondaryTensor:[g multiplicationWithPrimaryTensor:al
                                                             secondaryTensor:c_inv_d
                                                                        name:nil]
                                     name:nil];

            MPSGraphShapedType *stCD = [[MPSGraphShapedType alloc]
                initWithShape:shCD
                     dataType:MPSDataTypeFloat32];
            MPSGraphShapedType *stC1 = [[MPSGraphShapedType alloc]
                initWithShape:shC1
                     dataType:MPSDataTypeFloat32];
            bundle_compile(&st->mg_step0, g, @[qc, gc, uc, as, p0, lu],
                           @[stCD, stCD, stC1, stC1, stCD, stC1],
                           @[qn, gn, un, an]);

            st->mg_n_steps = draws;
            st->mg_step_args =
                (mpsg_call_args *)calloc(draws, sizeof(mpsg_call_args));
            if (!st->mg_step_args) return 0;

            MPSGraphTensorData *td_q[2] = {
                [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_pp[0]
                                                        shape:shCD
                                                     dataType:MPSDataTypeFloat32],
                [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_pp[1]
                                                        shape:shCD
                                                     dataType:MPSDataTypeFloat32]};
            MPSGraphTensorData *td_g[2] = {
                [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_pp[2]
                                                        shape:shCD
                                                     dataType:MPSDataTypeFloat32],
                [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_pp[3]
                                                        shape:shCD
                                                     dataType:MPSDataTypeFloat32]};
            MPSGraphTensorData *td_u[2] = {
                [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_pp[6]
                                                        shape:shC1
                                                     dataType:MPSDataTypeFloat32],
                [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_pp[7]
                                                        shape:shC1
                                                     dataType:MPSDataTypeFloat32]};
            MPSGraphTensorData *td_a[2] = {
                [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_pp[8]
                                                        shape:shC1
                                                     dataType:MPSDataTypeFloat32],
                [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_pp[9]
                                                        shape:shC1
                                                     dataType:MPSDataTypeFloat32]};
            MPSGraphTensorData *td_q_fin =
                [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_out0
                                                        shape:shCD
                                                     dataType:MPSDataTypeFloat32];
            MPSGraphTensorData *td_a_fin =
                [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_out1
                                                        shape:shC1
                                                     dataType:MPSDataTypeFloat32];

            // Create per-draw sub-views into p0_all and lu_all via separate MTLBuffers?
            // Use offset-zero views via small per-step buffers only if needed;
            // MPSGraphTensorData initWithMTLBuffer only supports offset 0, so
            // slice per draw with tiny dedicated buffers (draws == 32).
            for (uint32_t s = 0u; s < draws; s++) {
                id<MTLBuffer> pb = alloc_shared(cd * sizeof(float));
                id<MTLBuffer> lb = alloc_shared((size_t)C * sizeof(float));
                if (!pb || !lb) return 0;
                memcpy(pb.contents, p0_all + (size_t)s * cd,
                       cd * sizeof(float));
                memcpy(lb.contents, lu_all + (size_t)s * C,
                       (size_t)C * sizeof(float));
                MPSGraphTensorData *td_p =
                    [[MPSGraphTensorData alloc] initWithMTLBuffer:pb
                                                            shape:shCD
                                                         dataType:MPSDataTypeFloat32];
                MPSGraphTensorData *td_l =
                    [[MPSGraphTensorData alloc] initWithMTLBuffer:lb
                                                            shape:shC1
                                                         dataType:MPSDataTypeFloat32];
                int cur = (int)(s & 1u), nxt = cur ^ 1;
                MPSGraphTensorData *oq = (s + 1u == draws) ? td_q_fin : td_q[nxt];
                MPSGraphTensorData *oa = (s + 1u == draws) ? td_a_fin : td_a[nxt];
                build_call_args(&st->mg_step0,
                                @[td_q[cur], td_g[cur], td_u[cur], td_a[cur],
                                  td_p, td_l],
                                @[oq, td_g[nxt], td_u[nxt], oa],
                                &st->mg_step_args[s]);
            }
            // Free staging p0/lu buffers now that per-step tensor data holds slices.
            st->mg_pp[10] = nil;
            st->mg_pp[11] = nil;
        }
        return 1;
    }
}

static int build_mpsg_hmc_logreg(mcmcvs_state *st)
{
    @autoreleasepool {
        const uint32_t C = st->C, D = st->D, N = st->N_data, draws = st->draws,
                       L = st->L;
        const size_t cd = (size_t)C * D;
        const size_t z_bytes = (size_t)C * (size_t)N * sizeof(float);
        if (z_bytes > (256ull << 20)) return 0;

        st->mg_in = alloc_shared(cd * sizeof(float));
        st->mg_out0 = alloc_shared(cd * sizeof(float));
        st->mg_out1 = alloc_shared((size_t)C * sizeof(float));
        for (int i = 0; i < 4; i++)
            st->mg_pp[i] = alloc_shared(cd * sizeof(float));
        for (int i = 6; i < 10; i++)
            st->mg_pp[i] = alloc_shared((size_t)C * sizeof(float));
        if (!st->mg_in || !st->mg_out0 || !st->mg_out1) return 0;
        for (int i = 0; i < 4; i++) if (!st->mg_pp[i]) return 0;
        for (int i = 6; i < 10; i++) if (!st->mg_pp[i]) return 0;
        memcpy(st->mg_in.contents, st->base_in, cd * sizeof(float));

        // Pre-transpose X_T[D, N] once outside timing.
        float *xt = (float *)malloc((size_t)D * N * sizeof(float));
        if (!xt) return 0;
        for (uint32_t i = 0u; i < N; i++)
            for (uint32_t j = 0u; j < D; j++)
                xt[(size_t)j * N + i] = st->base_x[(size_t)i * D + j];
        NSData *x_d = [NSData dataWithBytes:st->base_x
                                     length:(size_t)N * D * 4u];
        NSData *xt_d = [NSData dataWithBytes:xt length:(size_t)D * N * 4u];
        NSData *y_d = [NSData dataWithBytes:st->base_y length:(size_t)N * 4u];
        free(xt);

        NSArray<NSNumber *> *shCD = @[@(C), @(D)];
        NSArray<NSNumber *> *shC1 = @[@(C), @1];
        NSArray<NSNumber *> *shND = @[@(N), @(D)];
        NSArray<NSNumber *> *shDN = @[@(D), @(N)];
        NSArray<NSNumber *> *sh1N = @[@1, @(N)];

        // Helper block to emit overflow-free LogReg potential + grad in MPSGraph.
        void (^emit_lr)(MPSGraph *, MPSGraphTensor *, MPSGraphTensor *,
                        MPSGraphTensor *, MPSGraphTensor *, MPSGraphTensor *,
                        MPSGraphTensor **, MPSGraphTensor **) =
            ^(MPSGraph *g, MPSGraphTensor *q, MPSGraphTensor *tX,
              MPSGraphTensor *tXT, MPSGraphTensor *tY, MPSGraphTensor *c_pp,
              MPSGraphTensor **u_out, MPSGraphTensor **g_out) {
                MPSGraphTensor *c0 =
                    [g constantWithScalar:0.0 dataType:MPSDataTypeFloat32];
                MPSGraphTensor *c1 =
                    [g constantWithScalar:1.0 dataType:MPSDataTypeFloat32];
                MPSGraphTensor *ch =
                    [g constantWithScalar:0.5 dataType:MPSDataTypeFloat32];
                MPSGraphTensor *z =
                    [g matrixMultiplicationWithPrimaryTensor:q
                                             secondaryTensor:tXT
                                                        name:nil];
                MPSGraphTensor *az = [g absoluteWithTensor:z name:nil];
                MPSGraphTensor *pz =
                    [g maximumWithPrimaryTensor:z secondaryTensor:c0 name:nil];
                MPSGraphTensor *en =
                    [g exponentWithTensor:[g negativeWithTensor:az name:nil]
                                     name:nil];
                MPSGraphTensor *sp = [g
                    additionWithPrimaryTensor:pz
                              secondaryTensor:[g logarithmWithTensor:[g additionWithPrimaryTensor:c1
                                                                                  secondaryTensor:en
                                                                                             name:nil]
                                                                name:nil]
                                         name:nil];
                MPSGraphTensor *sig = [g sigmoidWithTensor:z name:nil];
                // Shift potential by constant -ln(2) per datum (cancels identically
                // in dH = H1 - H0) so FP32 reductionSum avoids 12-bit cancellation.
                MPSGraphTensor *cln2 = [g constantWithScalar:0.6931471805599453
                                                    dataType:MPSDataTypeFloat32];
                MPSGraphTensor *sp_c = [g subtractionWithPrimaryTensor:sp
                                                       secondaryTensor:cln2
                                                                  name:nil];
                MPSGraphTensor *loss_mat = [g
                    subtractionWithPrimaryTensor:sp_c
                                 secondaryTensor:[g multiplicationWithPrimaryTensor:tY
                                                                    secondaryTensor:z
                                                                               name:nil]
                                            name:nil];
                MPSGraphTensor *u_data =
                    [g reductionSumWithTensor:loss_mat axis:1 name:nil];
                MPSGraphTensor *u_pr = [g
                    multiplicationWithPrimaryTensor:[g multiplicationWithPrimaryTensor:ch
                                                                       secondaryTensor:c_pp
                                                                                  name:nil]
                                    secondaryTensor:[g reductionSumWithTensor:[g squareWithTensor:q
                                                                                             name:nil]
                                                                         axis:1
                                                                         name:nil]
                                               name:nil];
                *u_out = [g additionWithPrimaryTensor:u_data
                                      secondaryTensor:u_pr
                                                 name:nil];
                MPSGraphTensor *res = [g subtractionWithPrimaryTensor:sig
                                                      secondaryTensor:tY
                                                                 name:nil];
                MPSGraphTensor *gd =
                    [g matrixMultiplicationWithPrimaryTensor:res
                                             secondaryTensor:tX
                                                        name:nil];
                *g_out = [g
                    additionWithPrimaryTensor:gd
                              secondaryTensor:[g multiplicationWithPrimaryTensor:c_pp
                                                                 secondaryTensor:q
                                                                            name:nil]
                                         name:nil];
            };

        {
            MPSGraph *g = [[MPSGraph alloc] init];
            MPSGraphTensor *qi = [g placeholderWithShape:shCD
                                                dataType:MPSDataTypeFloat32
                                                    name:@"qi"];
            MPSGraphTensor *tX = [g constantWithData:x_d
                                               shape:shND
                                            dataType:MPSDataTypeFloat32];
            MPSGraphTensor *tXT = [g constantWithData:xt_d
                                                shape:shDN
                                             dataType:MPSDataTypeFloat32];
            MPSGraphTensor *tY = [g constantWithData:y_d
                                               shape:sh1N
                                            dataType:MPSDataTypeFloat32];
            MPSGraphTensor *cpp = [g constantWithScalar:st->prior_prec
                                               dataType:MPSDataTypeFloat32];
            MPSGraphTensor *u0 = nil, *g0 = nil;
            emit_lr(g, qi, tX, tXT, tY, cpp, &u0, &g0);
            MPSGraphTensor *a0 = [g constantWithScalar:0.0
                                                 shape:shC1
                                              dataType:MPSDataTypeFloat32];
            MPSGraphShapedType *stCD = [[MPSGraphShapedType alloc]
                initWithShape:shCD
                     dataType:MPSDataTypeFloat32];
            MPSGraphTensor *q0_out = [g identityWithTensor:qi name:nil];
            bundle_compile(&st->mg_init, g, @[qi], @[stCD],
                           @[q0_out, g0, u0, a0]);
            MPSGraphTensorData *td_qi =
                [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_in
                                                        shape:shCD
                                                     dataType:MPSDataTypeFloat32];
            MPSGraphTensorData *td_q0 =
                [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_pp[0]
                                                        shape:shCD
                                                     dataType:MPSDataTypeFloat32];
            MPSGraphTensorData *td_g0 =
                [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_pp[2]
                                                        shape:shCD
                                                     dataType:MPSDataTypeFloat32];
            MPSGraphTensorData *td_u0 =
                [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_pp[6]
                                                        shape:shC1
                                                     dataType:MPSDataTypeFloat32];
            MPSGraphTensorData *td_a0 =
                [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_pp[8]
                                                        shape:shC1
                                                     dataType:MPSDataTypeFloat32];
            build_call_args(&st->mg_init, @[td_qi],
                            @[td_q0, td_g0, td_u0, td_a0], &st->mg_init_args);
        }

        {
            MPSGraph *g = [[MPSGraph alloc] init];
            MPSGraphTensor *qc = [g placeholderWithShape:shCD
                                                dataType:MPSDataTypeFloat32
                                                    name:@"qc"];
            MPSGraphTensor *gc = [g placeholderWithShape:shCD
                                                dataType:MPSDataTypeFloat32
                                                    name:@"gc"];
            MPSGraphTensor *uc = [g placeholderWithShape:shC1
                                                dataType:MPSDataTypeFloat32
                                                    name:@"uc"];
            MPSGraphTensor *as = [g placeholderWithShape:shC1
                                                dataType:MPSDataTypeFloat32
                                                    name:@"as"];
            MPSGraphTensor *p0 = [g placeholderWithShape:shCD
                                                dataType:MPSDataTypeFloat32
                                                    name:@"p0"];
            MPSGraphTensor *lu = [g placeholderWithShape:shC1
                                                dataType:MPSDataTypeFloat32
                                                    name:@"lu"];
            MPSGraphTensor *tX = [g constantWithData:x_d
                                               shape:shND
                                            dataType:MPSDataTypeFloat32];
            MPSGraphTensor *tXT = [g constantWithData:xt_d
                                                shape:shDN
                                             dataType:MPSDataTypeFloat32];
            MPSGraphTensor *tY = [g constantWithData:y_d
                                               shape:sh1N
                                            dataType:MPSDataTypeFloat32];
            MPSGraphTensor *cpp = [g constantWithScalar:st->prior_prec
                                               dataType:MPSDataTypeFloat32];
            MPSGraphTensor *ch =
                [g constantWithScalar:0.5 dataType:MPSDataTypeFloat32];
            MPSGraphTensor *cdt =
                [g constantWithScalar:st->step_size dataType:MPSDataTypeFloat32];
            MPSGraphTensor *chdt = [g constantWithScalar:0.5 * st->step_size
                                                dataType:MPSDataTypeFloat32];
            MPSGraphTensor *c0 =
                [g constantWithScalar:0.0 dataType:MPSDataTypeFloat32];
            MPSGraphTensor *cinvd =
                [g constantWithScalar:1.0 / (double)draws
                             dataType:MPSDataTypeFloat32];

            MPSGraphTensor *ke0 = [g
                multiplicationWithPrimaryTensor:ch
                                secondaryTensor:[g reductionSumWithTensor:[g squareWithTensor:p0
                                                                                         name:nil]
                                                                     axis:1
                                                                     name:nil]
                                           name:nil];
            MPSGraphTensor *h0 = [g additionWithPrimaryTensor:uc
                                              secondaryTensor:ke0
                                                         name:nil];
            MPSGraphTensor *pm = [g
                subtractionWithPrimaryTensor:p0
                             secondaryTensor:[g multiplicationWithPrimaryTensor:chdt
                                                                secondaryTensor:gc
                                                                           name:nil]
                                        name:nil];
            MPSGraphTensor *qp = qc, *gp = gc, *up = uc;
            for (uint32_t lf = 0u; lf < L; lf++) {
                qp = [g additionWithPrimaryTensor:qp
                                  secondaryTensor:[g multiplicationWithPrimaryTensor:cdt
                                                                     secondaryTensor:pm
                                                                                name:nil]
                                             name:nil];
                emit_lr(g, qp, tX, tXT, tY, cpp, &up, &gp);
                MPSGraphTensor *ck = (lf + 1u < L) ? cdt : chdt;
                pm = [g subtractionWithPrimaryTensor:pm
                                     secondaryTensor:[g multiplicationWithPrimaryTensor:ck
                                                                        secondaryTensor:gp
                                                                                   name:nil]
                                                name:nil];
            }
            MPSGraphTensor *ke1 = [g
                multiplicationWithPrimaryTensor:ch
                                secondaryTensor:[g reductionSumWithTensor:[g squareWithTensor:pm
                                                                                         name:nil]
                                                                     axis:1
                                                                     name:nil]
                                           name:nil];
            MPSGraphTensor *dh = [g
                subtractionWithPrimaryTensor:[g additionWithPrimaryTensor:up
                                                          secondaryTensor:ke1
                                                                     name:nil]
                             secondaryTensor:h0
                                        name:nil];
            MPSGraphTensor *neg_dh = [g negativeWithTensor:dh name:nil];
            MPSGraphTensor *al = [g
                exponentWithTensor:[g minimumWithPrimaryTensor:neg_dh
                                               secondaryTensor:c0
                                                          name:nil]
                              name:nil];
            MPSGraphTensor *pred = [g
                logicalORWithPrimaryTensor:[g lessThanOrEqualToWithPrimaryTensor:dh
                                                                 secondaryTensor:c0
                                                                            name:nil]
                           secondaryTensor:[g lessThanWithPrimaryTensor:lu
                                                        secondaryTensor:neg_dh
                                                                   name:nil]
                                      name:nil];
            MPSGraphTensor *qn = [g selectWithPredicateTensor:pred
                                          truePredicateTensor:qp
                                         falsePredicateTensor:qc
                                                         name:nil];
            MPSGraphTensor *gn = [g selectWithPredicateTensor:pred
                                          truePredicateTensor:gp
                                         falsePredicateTensor:gc
                                                         name:nil];
            MPSGraphTensor *un = [g selectWithPredicateTensor:pred
                                          truePredicateTensor:up
                                         falsePredicateTensor:uc
                                                         name:nil];
            MPSGraphTensor *an = [g
                additionWithPrimaryTensor:as
                          secondaryTensor:[g multiplicationWithPrimaryTensor:al
                                                             secondaryTensor:cinvd
                                                                        name:nil]
                                     name:nil];

            MPSGraphShapedType *stCD = [[MPSGraphShapedType alloc]
                initWithShape:shCD
                     dataType:MPSDataTypeFloat32];
            MPSGraphShapedType *stC1 = [[MPSGraphShapedType alloc]
                initWithShape:shC1
                     dataType:MPSDataTypeFloat32];
            bundle_compile(&st->mg_step0, g, @[qc, gc, uc, as, p0, lu],
                           @[stCD, stCD, stC1, stC1, stCD, stC1],
                           @[qn, gn, un, an]);

            st->mg_n_steps = draws;
            st->mg_step_args =
                (mpsg_call_args *)calloc(draws, sizeof(mpsg_call_args));
            if (!st->mg_step_args) return 0;

            MPSGraphTensorData *td_q[2] = {
                [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_pp[0]
                                                        shape:shCD
                                                     dataType:MPSDataTypeFloat32],
                [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_pp[1]
                                                        shape:shCD
                                                     dataType:MPSDataTypeFloat32]};
            MPSGraphTensorData *td_g[2] = {
                [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_pp[2]
                                                        shape:shCD
                                                     dataType:MPSDataTypeFloat32],
                [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_pp[3]
                                                        shape:shCD
                                                     dataType:MPSDataTypeFloat32]};
            MPSGraphTensorData *td_u[2] = {
                [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_pp[6]
                                                        shape:shC1
                                                     dataType:MPSDataTypeFloat32],
                [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_pp[7]
                                                        shape:shC1
                                                     dataType:MPSDataTypeFloat32]};
            MPSGraphTensorData *td_a[2] = {
                [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_pp[8]
                                                        shape:shC1
                                                     dataType:MPSDataTypeFloat32],
                [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_pp[9]
                                                        shape:shC1
                                                     dataType:MPSDataTypeFloat32]};
            MPSGraphTensorData *td_q_fin =
                [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_out0
                                                        shape:shCD
                                                     dataType:MPSDataTypeFloat32];
            MPSGraphTensorData *td_a_fin =
                [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_out1
                                                        shape:shC1
                                                     dataType:MPSDataTypeFloat32];
            const uint32_t k0 = (uint32_t)st->seed,
                           k1 = (uint32_t)(st->seed >> 32);
            for (uint32_t s = 0u; s < draws; s++) {
                id<MTLBuffer> pb = alloc_shared(cd * sizeof(float));
                id<MTLBuffer> lb = alloc_shared((size_t)C * sizeof(float));
                if (!pb || !lb) return 0;
                float *ps = (float *)pb.contents;
                float *ls = (float *)lb.contents;
                for (uint32_t c = 0u; c < C; c++) {
                    for (uint32_t b = 0u; b < (D + 3u) / 4u; b++) {
                        uint32_t pr[4];
                        float z[4];
                        mvs_philox4x32_10(c, s, 0u, b, k0, k1, pr);
                        mvs_bm4_f32(pr, z);
                        for (uint32_t w = 0u; w < 4u && b * 4u + w < D; w++)
                            ps[(size_t)c * D + b * 4u + w] = z[w];
                    }
                    uint32_t ur[4];
                    mvs_philox4x32_10(c, s, 1u, 0u, k0, k1, ur);
                    ls[c] = logf(mvs_u01_f32(ur[0]));
                }
                MPSGraphTensorData *td_p =
                    [[MPSGraphTensorData alloc] initWithMTLBuffer:pb
                                                            shape:shCD
                                                         dataType:MPSDataTypeFloat32];
                MPSGraphTensorData *td_l =
                    [[MPSGraphTensorData alloc] initWithMTLBuffer:lb
                                                            shape:shC1
                                                         dataType:MPSDataTypeFloat32];
                int cur = (int)(s & 1u), nxt = cur ^ 1;
                MPSGraphTensorData *oq = (s + 1u == draws) ? td_q_fin : td_q[nxt];
                MPSGraphTensorData *oa = (s + 1u == draws) ? td_a_fin : td_a[nxt];
                build_call_args(&st->mg_step0,
                                @[td_q[cur], td_g[cur], td_u[cur], td_a[cur],
                                  td_p, td_l],
                                @[oq, td_g[nxt], td_u[nxt], oa],
                                &st->mg_step_args[s]);
            }
        }
        return 1;
    }
}

static int build_mpsg_svgd(mcmcvs_state *st)
{
    @autoreleasepool {
        const uint32_t M = st->M_part, D = st->D, iters = st->iters;
        const size_t md = (size_t)M * D;
        // MPSGraph materializes O(M^2) float32 kernel matrix (256 MiB at M=8192).
        if ((uint64_t)M * (uint64_t)M * 4ull > (512ull << 20)) return 0;

        st->mg_in = alloc_shared(md * sizeof(float));
        st->mg_out0 = alloc_shared(md * sizeof(float));
        for (int i = 0; i < 4; i++)
            st->mg_pp[i] = alloc_shared(md * sizeof(float));
        st->mg_pp[4] = alloc_shared(64u);
        st->mg_pp[5] = alloc_shared(64u);
        st->mg_pp[6] = alloc_shared(64u);
        st->mg_pp[7] = alloc_shared(64u);
        if (!st->mg_in || !st->mg_out0) return 0;
        for (int i = 0; i < 8; i++) if (!st->mg_pp[i]) return 0;

        memcpy(st->mg_in.contents, st->base_in, md * sizeof(float));
        memset(st->mg_pp[2].contents, 0, md * sizeof(float));
        ((float *)st->mg_pp[4].contents)[0] = 0.0f; // iter 0 a_decay
        ((float *)st->mg_pp[5].contents)[0] = 1.0f; // iter 0 b_decay
        ((float *)st->mg_pp[6].contents)[0] = 0.9f; // iter >0 a_decay
        ((float *)st->mg_pp[7].contents)[0] = 0.1f; // iter >0 b_decay

        NSArray<NSNumber *> *shMD = @[@(M), @(D)];
        NSArray<NSNumber *> *sh1D = @[@1, @(D)];
        NSArray<NSNumber *> *shDD = @[@(D), @(D)];
        NSArray<NSNumber *> *sh1 = @[@1];
        NSData *mu_d = [NSData dataWithBytes:st->base_mu length:D * 4u];
        NSData *pr_d = [NSData dataWithBytes:st->base_prec
                                      length:(size_t)D * D * 4u];

        MPSGraph *g = [[MPSGraph alloc] init];
        MPSGraphTensor *xin = [g placeholderWithShape:shMD
                                             dataType:MPSDataTypeFloat32
                                                 name:@"xin"];
        MPSGraphTensor *ain = [g placeholderWithShape:shMD
                                             dataType:MPSDataTypeFloat32
                                                 name:@"ain"];
        MPSGraphTensor *ad = [g placeholderWithShape:sh1
                                            dataType:MPSDataTypeFloat32
                                                name:@"ad"];
        MPSGraphTensor *bd = [g placeholderWithShape:sh1
                                            dataType:MPSDataTypeFloat32
                                                name:@"bd"];
        MPSGraphTensor *tmu = [g constantWithData:mu_d
                                            shape:sh1D
                                         dataType:MPSDataTypeFloat32];
        MPSGraphTensor *tP = [g constantWithData:pr_d
                                           shape:shDD
                                        dataType:MPSDataTypeFloat32];
        MPSGraphTensor *r = [g subtractionWithPrimaryTensor:xin
                                            secondaryTensor:tmu
                                                       name:nil];
        MPSGraphTensor *G = [g matrixMultiplicationWithPrimaryTensor:r
                                                     secondaryTensor:tP
                                                                name:nil];

        MPSGraphTensor *th = nil;
        if (st->svgd_h > 0.0f) {
            th = [g constantWithScalar:st->svgd_h dataType:MPSDataTypeFloat32];
        } else {
            // Exact strided P=min(M,128) median heuristic via MPSGraph sortWithTensor!
            const uint32_t Psub = M < 128u ? M : 128u;
            const uint32_t np = (Psub * (Psub - 1u)) / 2u;
            int32_t *sub_i = (int32_t *)malloc(Psub * sizeof(int32_t));
            int32_t *pair_i = (int32_t *)malloc(np * sizeof(int32_t));
            if (!sub_i || !pair_i) {
                free(sub_i);
                free(pair_i);
                return 0;
            }
            for (uint32_t a = 0u; a < Psub; a++)
                sub_i[a] = (int32_t)(((uint64_t)a * M) / Psub);
            uint32_t p_idx = 0u;
            for (uint32_t a = 0u; a < Psub; a++)
                for (uint32_t b = a + 1u; b < Psub; b++)
                    pair_i[p_idx++] = (int32_t)(a * Psub + b);
            NSData *si_d = [NSData dataWithBytes:sub_i length:Psub * 4u];
            NSData *pi_d = [NSData dataWithBytes:pair_i length:np * 4u];
            free(sub_i);
            free(pair_i);
            MPSGraphTensor *tsi = [g constantWithData:si_d
                                                shape:@[@(Psub)]
                                             dataType:MPSDataTypeInt32];
            MPSGraphTensor *tpi = [g constantWithData:pi_d
                                                shape:@[@(np)]
                                             dataType:MPSDataTypeInt32];
            MPSGraphTensor *xsub =
                [g gatherWithUpdatesTensor:xin indicesTensor:tsi axis:0 batchDimensions:0 name:nil];
            MPSGraphTensor *sn2 = [g
                reductionSumWithTensor:[g squareWithTensor:xsub name:nil]
                                  axis:1
                                  name:nil];
            MPSGraphTensor *sxt = [g transposeTensor:xsub
                                           dimension:0
                                       withDimension:1
                                                name:nil];
            MPSGraphTensor *sdot =
                [g matrixMultiplicationWithPrimaryTensor:xsub
                                         secondaryTensor:sxt
                                                    name:nil];
            MPSGraphTensor *sd2 = [g
                maximumWithPrimaryTensor:[g
                                             subtractionWithPrimaryTensor:[g additionWithPrimaryTensor:sn2
                                                                                       secondaryTensor:[g transposeTensor:sn2
                                                                                                                dimension:0
                                                                                                            withDimension:1
                                                                                                                     name:nil]
                                                                                                  name:nil]
                                                          secondaryTensor:[g multiplicationWithPrimaryTensor:[g constantWithScalar:2.0
                                                                                                                          dataType:MPSDataTypeFloat32]
                                                                                             secondaryTensor:sdot
                                                                                                        name:nil]
                                                                     name:nil]
                         secondaryTensor:[g constantWithScalar:0.0
                                                      dataType:MPSDataTypeFloat32]
                                    name:nil];
            MPSGraphTensor *sd2_flat =
                [g reshapeTensor:sd2 withShape:@[@(Psub * Psub)] name:nil];
            MPSGraphTensor *pairs =
                [g gatherWithUpdatesTensor:sd2_flat indicesTensor:tpi axis:0 batchDimensions:0 name:nil];
            MPSGraphTensor *spairs =
                [g sortWithTensor:pairs axis:0 descending:NO name:nil];
            MPSGraphTensor *med = nil;
            if ((np & 1u) != 0u) {
                med = [g sliceTensor:spairs
                           dimension:0
                               start:(NSInteger)(np / 2u)
                              length:1
                                name:nil];
            } else {
                MPSGraphTensor *s0 = [g sliceTensor:spairs
                                          dimension:0
                                              start:(NSInteger)(np / 2u - 1u)
                                             length:1
                                               name:nil];
                MPSGraphTensor *s1 = [g sliceTensor:spairs
                                          dimension:0
                                              start:(NSInteger)(np / 2u)
                                             length:1
                                               name:nil];
                med = [g
                    multiplicationWithPrimaryTensor:[g constantWithScalar:0.5
                                                                 dataType:MPSDataTypeFloat32]
                                    secondaryTensor:[g additionWithPrimaryTensor:s0
                                                                 secondaryTensor:s1
                                                                            name:nil]
                                               name:nil];
            }
            double inv_logm = 1.0 / log((double)M + 1.0);
            th = [g
                maximumWithPrimaryTensor:[g multiplicationWithPrimaryTensor:med
                                                            secondaryTensor:[g constantWithScalar:inv_logm
                                                                                         dataType:MPSDataTypeFloat32]
                                                                       name:nil]
                         secondaryTensor:[g constantWithScalar:1e-6
                                                      dataType:MPSDataTypeFloat32]
                                    name:nil];
        }

        // Centered pairwise O(M^2) RBF kernel matrix K[M, M].
        MPSGraphTensor *xmean = [g meanOfTensor:xin axes:@[@0] name:nil];
        MPSGraphTensor *xh = [g subtractionWithPrimaryTensor:xin
                                             secondaryTensor:xmean
                                                        name:nil];
        MPSGraphTensor *n2 = [g
            reductionSumWithTensor:[g squareWithTensor:xh name:nil]
                              axis:1
                              name:nil];
        MPSGraphTensor *xht =
            [g transposeTensor:xh dimension:0 withDimension:1 name:nil];
        MPSGraphTensor *dot = [g matrixMultiplicationWithPrimaryTensor:xh
                                                       secondaryTensor:xht
                                                                  name:nil];
        MPSGraphTensor *c0 =
            [g constantWithScalar:0.0 dataType:MPSDataTypeFloat32];
        MPSGraphTensor *c2 =
            [g constantWithScalar:2.0 dataType:MPSDataTypeFloat32];
        MPSGraphTensor *d2 = [g
            maximumWithPrimaryTensor:[g
                                         subtractionWithPrimaryTensor:[g additionWithPrimaryTensor:n2
                                                                                   secondaryTensor:[g transposeTensor:n2
                                                                                                            dimension:0
                                                                                                        withDimension:1
                                                                                                                 name:nil]
                                                                                              name:nil]
                                                      secondaryTensor:[g multiplicationWithPrimaryTensor:c2
                                                                                         secondaryTensor:dot
                                                                                                    name:nil]
                                                                 name:nil]
                     secondaryTensor:c0
                                name:nil];
        MPSGraphTensor *inv_h =
            [g reciprocalWithTensor:th name:nil];
        MPSGraphTensor *two_h =
            [g multiplicationWithPrimaryTensor:c2 secondaryTensor:inv_h name:nil];
        MPSGraphTensor *Kmat = [g
            exponentWithTensor:[g negativeWithTensor:[g multiplicationWithPrimaryTensor:d2
                                                                        secondaryTensor:inv_h
                                                                                   name:nil]
                                                name:nil]
                          name:nil];
        MPSGraphTensor *ksum =
            [g reductionSumWithTensor:Kmat axis:1 name:nil];
        MPSGraphTensor *V = [g
            subtractionWithPrimaryTensor:[g negativeWithTensor:G name:nil]
                         secondaryTensor:[g multiplicationWithPrimaryTensor:two_h
                                                            secondaryTensor:xin
                                                                       name:nil]
                                    name:nil];
        MPSGraphTensor *KV = [g matrixMultiplicationWithPrimaryTensor:Kmat
                                                      secondaryTensor:V
                                                                 name:nil];
        MPSGraphTensor *rep = [g
            multiplicationWithPrimaryTensor:[g multiplicationWithPrimaryTensor:two_h
                                                               secondaryTensor:ksum
                                                                          name:nil]
                            secondaryTensor:xin
                                       name:nil];
        MPSGraphTensor *phi = [g
            multiplicationWithPrimaryTensor:[g additionWithPrimaryTensor:KV
                                                         secondaryTensor:rep
                                                                    name:nil]
                            secondaryTensor:[g constantWithScalar:1.0 / (double)M
                                                         dataType:MPSDataTypeFloat32]
                                       name:nil];
        MPSGraphTensor *phi2 = [g squareWithTensor:phi name:nil];
        MPSGraphTensor *aout = [g
            additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:ad
                                                         secondaryTensor:ain
                                                                    name:nil]
                      secondaryTensor:[g multiplicationWithPrimaryTensor:bd
                                                         secondaryTensor:phi2
                                                                    name:nil]
                                 name:nil];
        MPSGraphTensor *denom = [g
            additionWithPrimaryTensor:[g squareRootWithTensor:aout name:nil]
                      secondaryTensor:[g constantWithScalar:1e-6
                                                   dataType:MPSDataTypeFloat32]
                                 name:nil];
        MPSGraphTensor *step_v =
            [g divisionWithPrimaryTensor:phi secondaryTensor:denom name:nil];
        MPSGraphTensor *xout = [g
            additionWithPrimaryTensor:xin
                      secondaryTensor:[g multiplicationWithPrimaryTensor:[g constantWithScalar:st->step_size
                                                                                      dataType:MPSDataTypeFloat32]
                                                         secondaryTensor:step_v
                                                                    name:nil]
                                 name:nil];

        MPSGraphShapedType *stMD = [[MPSGraphShapedType alloc]
            initWithShape:shMD
                 dataType:MPSDataTypeFloat32];
        MPSGraphShapedType *st1 = [[MPSGraphShapedType alloc]
            initWithShape:sh1
                 dataType:MPSDataTypeFloat32];
        bundle_compile(&st->mg_step0, g, @[xin, ain, ad, bd],
                       @[stMD, stMD, st1, st1], @[xout, aout]);

        st->mg_n_steps = iters;
        st->mg_step_args =
            (mpsg_call_args *)calloc(iters, sizeof(mpsg_call_args));
        if (!st->mg_step_args) return 0;

        MPSGraphTensorData *td_xi =
            [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_in
                                                    shape:shMD
                                                 dataType:MPSDataTypeFloat32];
        MPSGraphTensorData *td_xf =
            [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_out0
                                                    shape:shMD
                                                 dataType:MPSDataTypeFloat32];
        MPSGraphTensorData *td_x[2] = {
            [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_pp[0]
                                                    shape:shMD
                                                 dataType:MPSDataTypeFloat32],
            [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_pp[1]
                                                    shape:shMD
                                                 dataType:MPSDataTypeFloat32]};
        MPSGraphTensorData *td_a[2] = {
            [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_pp[2]
                                                    shape:shMD
                                                 dataType:MPSDataTypeFloat32],
            [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_pp[3]
                                                    shape:shMD
                                                 dataType:MPSDataTypeFloat32]};
        MPSGraphTensorData *td_ad0 =
            [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_pp[4]
                                                    shape:sh1
                                                 dataType:MPSDataTypeFloat32];
        MPSGraphTensorData *td_bd0 =
            [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_pp[5]
                                                    shape:sh1
                                                 dataType:MPSDataTypeFloat32];
        MPSGraphTensorData *td_ad1 =
            [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_pp[6]
                                                    shape:sh1
                                                 dataType:MPSDataTypeFloat32];
        MPSGraphTensorData *td_bd1 =
            [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_pp[7]
                                                    shape:sh1
                                                 dataType:MPSDataTypeFloat32];

        for (uint32_t it = 0u; it < iters; it++) {
            int cur = (int)(it & 1u), nxt = cur ^ 1;
            MPSGraphTensorData *ix = (it == 0u) ? td_xi : td_x[cur];
            MPSGraphTensorData *ox = (it + 1u == iters) ? td_xf : td_x[nxt];
            MPSGraphTensorData *iad = (it == 0u) ? td_ad0 : td_ad1;
            MPSGraphTensorData *ibd = (it == 0u) ? td_bd0 : td_bd1;
            build_call_args(&st->mg_step0, @[ix, td_a[cur], iad, ibd],
                            @[ox, td_a[nxt]], &st->mg_step_args[it]);
        }
        return 1;
    }
}

static int build_mpsg_pt_mala(mcmcvs_state *st)
{
    @autoreleasepool {
        const uint32_t C = st->C, R = st->R_rep, D = st->D, steps = st->steps,
                       K = st->K_gmm;
        if ((R & 1u) != 0u || R < 2u) return 0;
        const size_t cr = (size_t)C * R, crd = cr * D;
        const size_t z_tot_bytes = (size_t)steps * crd * sizeof(float);
        if (z_tot_bytes > (640ull << 20)) return 0;

        st->mg_in = alloc_shared(crd * sizeof(float));
        st->mg_out0 = alloc_shared(crd * sizeof(float));
        st->mg_out1 = alloc_shared(cr * sizeof(float));
        st->mg_out2 = alloc_shared((size_t)(R - 1u) * sizeof(float));
        for (int i = 0; i < 4; i++)
            st->mg_pp[i] = alloc_shared(crd * sizeof(float));
        for (int i = 4; i < 8; i++)
            st->mg_pp[i] = alloc_shared(cr * sizeof(float));
        st->mg_pp[8] = alloc_shared((size_t)(R - 1u) * sizeof(float));
        st->mg_pp[9] = alloc_shared((size_t)(R - 1u) * sizeof(float));
        if (!st->mg_in || !st->mg_out0 || !st->mg_out1 || !st->mg_out2) return 0;
        for (int i = 0; i < 10; i++) if (!st->mg_pp[i]) return 0;
        memcpy(st->mg_in.contents, st->base_in, crd * sizeof(float));

        // Precompute GMM constants: means[K, D], means_T[D, K], m_n2[1, K],
        // tau[1, K], c_base[1, K] = lw + 0.5*D*log(tau).
        float *mt = (float *)malloc((size_t)D * K * sizeof(float));
        float *mn2 = (float *)malloc(K * sizeof(float));
        float *cb = (float *)malloc(K * sizeof(float));
        if (!mt || !mn2 || !cb) { free(mt); free(mn2); free(cb); return 0; }
        for (uint32_t k = 0u; k < K; k++) {
            double s = 0.0;
            for (uint32_t j = 0u; j < D; j++) {
                float v = st->base_gm[(size_t)k * D + j];
                mt[(size_t)j * K + k] = v;
                s += (double)v * (double)v;
            }
            mn2[k] = (float)s;
            cb[k] = st->base_glw[k] +
                    0.5f * (float)D * logf(st->base_giv[k]);
        }
        NSData *gm_d = [NSData dataWithBytes:st->base_gm
                                      length:(size_t)K * D * 4u];
        NSData *mt_d = [NSData dataWithBytes:mt length:(size_t)D * K * 4u];
        NSData *mn2_d = [NSData dataWithBytes:mn2 length:K * 4u];
        NSData *tau_d = [NSData dataWithBytes:st->base_giv length:K * 4u];
        NSData *cb_d = [NSData dataWithBytes:cb length:K * 4u];
        NSData *beta_d = [NSData dataWithBytes:st->base_betas length:R * 4u];
        NSData *eps_d = [NSData dataWithBytes:st->base_pt_steps length:R * 4u];
        free(mt); free(mn2); free(cb);

        NSArray<NSNumber *> *shCRD = @[@(C), @(R), @(D)];
        NSArray<NSNumber *> *shCR1 = @[@(C), @(R), @1];
        NSArray<NSNumber *> *shRm1 = @[@(R - 1u)];
        NSArray<NSNumber *> *sh1R1 = @[@1, @(R), @1];

        void (^emit_gmm)(MPSGraph *, MPSGraphTensor *, MPSGraphTensor **,
                         MPSGraphTensor **) =
            ^(MPSGraph *g, MPSGraphTensor *q3, MPSGraphTensor **u_out,
              MPSGraphTensor **g_out) {
                MPSGraphTensor *q2 =
                    [g reshapeTensor:q3 withShape:@[@(cr), @(D)] name:nil];
                MPSGraphTensor *tM = [g constantWithData:gm_d
                                                   shape:@[@(K), @(D)]
                                                dataType:MPSDataTypeFloat32];
                MPSGraphTensor *tMT = [g constantWithData:mt_d
                                                    shape:@[@(D), @(K)]
                                                 dataType:MPSDataTypeFloat32];
                MPSGraphTensor *tMn2 = [g constantWithData:mn2_d
                                                     shape:@[@1, @(K)]
                                                  dataType:MPSDataTypeFloat32];
                MPSGraphTensor *tTau = [g constantWithData:tau_d
                                                     shape:@[@1, @(K)]
                                                  dataType:MPSDataTypeFloat32];
                MPSGraphTensor *tCb = [g constantWithData:cb_d
                                                    shape:@[@1, @(K)]
                                                 dataType:MPSDataTypeFloat32];
                MPSGraphTensor *qn2 = [g
                    reductionSumWithTensor:[g squareWithTensor:q2 name:nil]
                                      axis:1
                                      name:nil];
                MPSGraphTensor *dot =
                    [g matrixMultiplicationWithPrimaryTensor:q2
                                             secondaryTensor:tMT
                                                        name:nil];
                MPSGraphTensor *d2 = [g
                    subtractionWithPrimaryTensor:[g additionWithPrimaryTensor:qn2
                                                              secondaryTensor:tMn2
                                                                         name:nil]
                                 secondaryTensor:[g multiplicationWithPrimaryTensor:[g constantWithScalar:2.0
                                                                                                 dataType:MPSDataTypeFloat32]
                                                                    secondaryTensor:dot
                                                                               name:nil]
                                            name:nil];
                MPSGraphTensor *ell = [g
                    subtractionWithPrimaryTensor:tCb
                                 secondaryTensor:[g multiplicationWithPrimaryTensor:[g constantWithScalar:0.5
                                                                                                 dataType:MPSDataTypeFloat32]
                                                                    secondaryTensor:[g multiplicationWithPrimaryTensor:tTau
                                                                                                       secondaryTensor:d2
                                                                                                                  name:nil]
                                                                               name:nil]
                                            name:nil];
                MPSGraphTensor *mx =
                    [g reductionMaximumWithTensor:ell axis:1 name:nil];
                MPSGraphTensor *ex = [g
                    exponentWithTensor:[g subtractionWithPrimaryTensor:ell
                                                       secondaryTensor:mx
                                                                  name:nil]
                                  name:nil];
                MPSGraphTensor *se =
                    [g reductionSumWithTensor:ex axis:1 name:nil];
                MPSGraphTensor *u2 = [g
                    negativeWithTensor:[g additionWithPrimaryTensor:mx
                                                    secondaryTensor:[g logarithmWithTensor:se
                                                                                      name:nil]
                                                               name:nil]
                                  name:nil];
                // grad = (sum_k w_k tau_k) * q - (w * tau) * M
                MPSGraphTensor *wt = [g
                    multiplicationWithPrimaryTensor:[g divisionWithPrimaryTensor:ex
                                                                 secondaryTensor:se
                                                                            name:nil]
                                    secondaryTensor:tTau
                                               name:nil];
                MPSGraphTensor *wts =
                    [g reductionSumWithTensor:wt axis:1 name:nil];
                MPSGraphTensor *g2 = [g
                    subtractionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:wts
                                                                    secondaryTensor:q2
                                                                               name:nil]
                                 secondaryTensor:[g matrixMultiplicationWithPrimaryTensor:wt
                                                                          secondaryTensor:tM
                                                                                     name:nil]
                                            name:nil];
                *u_out = [g reshapeTensor:u2 withShape:shCR1 name:nil];
                *g_out = [g reshapeTensor:g2 withShape:shCRD name:nil];
            };

        // Init graph
        {
            MPSGraph *g = [[MPSGraph alloc] init];
            MPSGraphTensor *qi = [g placeholderWithShape:shCRD
                                                dataType:MPSDataTypeFloat32
                                                    name:@"qi"];
            MPSGraphTensor *u0 = nil, *g0 = nil;
            emit_gmm(g, qi, &u0, &g0);
            MPSGraphTensor *a0 = [g constantWithScalar:0.0
                                                 shape:shCR1
                                              dataType:MPSDataTypeFloat32];
            MPSGraphTensor *sw0 = [g constantWithScalar:0.0
                                                  shape:shRm1
                                               dataType:MPSDataTypeFloat32];
            MPSGraphShapedType *stCRD = [[MPSGraphShapedType alloc]
                initWithShape:shCRD
                     dataType:MPSDataTypeFloat32];
            MPSGraphTensor *q0_out = [g identityWithTensor:qi name:nil];
            bundle_compile(&st->mg_init, g, @[qi], @[stCRD],
                           @[q0_out, g0, u0, a0, sw0]);
            MPSGraphTensorData *td_qi =
                [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_in
                                                        shape:shCRD
                                                     dataType:MPSDataTypeFloat32];
            MPSGraphTensorData *td_q0 =
                [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_pp[0]
                                                        shape:shCRD
                                                     dataType:MPSDataTypeFloat32];
            MPSGraphTensorData *td_g0 =
                [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_pp[2]
                                                        shape:shCRD
                                                     dataType:MPSDataTypeFloat32];
            MPSGraphTensorData *td_u0 =
                [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_pp[4]
                                                        shape:shCR1
                                                     dataType:MPSDataTypeFloat32];
            MPSGraphTensorData *td_a0 =
                [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_pp[6]
                                                        shape:shCR1
                                                     dataType:MPSDataTypeFloat32];
            MPSGraphTensorData *td_sw0 =
                [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_pp[8]
                                                        shape:shRm1
                                                     dataType:MPSDataTypeFloat32];
            build_call_args(&st->mg_init, @[td_qi],
                            @[td_q0, td_g0, td_u0, td_a0, td_sw0],
                            &st->mg_init_args);
        }

        // Build step graphs for parity = 0 (even pairs) and parity = 1 (odd pairs).
        const uint32_t np_even = R / 2u;
        const uint32_t np_odd = (R > 2u) ? (R / 2u - 1u) : 0u;
        for (int par = 0; par < 2; par++) {
            const uint32_t np = (par == 0) ? np_even : np_odd;
            NSArray<NSNumber *> *shSw = @[@(C), @(np > 0u ? np : 1u), @1];
            MPSGraph *g = [[MPSGraph alloc] init];
            MPSGraphTensor *qc = [g placeholderWithShape:shCRD
                                                dataType:MPSDataTypeFloat32
                                                    name:@"qc"];
            MPSGraphTensor *gc = [g placeholderWithShape:shCRD
                                                dataType:MPSDataTypeFloat32
                                                    name:@"gc"];
            MPSGraphTensor *uc = [g placeholderWithShape:shCR1
                                                dataType:MPSDataTypeFloat32
                                                    name:@"uc"];
            MPSGraphTensor *as = [g placeholderWithShape:shCR1
                                                dataType:MPSDataTypeFloat32
                                                    name:@"as"];
            MPSGraphTensor *sws = [g placeholderWithShape:shRm1
                                                 dataType:MPSDataTypeFloat32
                                                     name:@"sws"];
            MPSGraphTensor *z = [g placeholderWithShape:shCRD
                                               dataType:MPSDataTypeFloat32
                                                   name:@"z"];
            MPSGraphTensor *lu = [g placeholderWithShape:shCR1
                                                dataType:MPSDataTypeFloat32
                                                    name:@"lu"];
            MPSGraphTensor *lsw = [g placeholderWithShape:shSw
                                                 dataType:MPSDataTypeFloat32
                                                     name:@"lsw"];
            MPSGraphTensor *tBeta = [g constantWithData:beta_d
                                                  shape:sh1R1
                                               dataType:MPSDataTypeFloat32];
            MPSGraphTensor *tEps = [g constantWithData:eps_d
                                                 shape:sh1R1
                                              dataType:MPSDataTypeFloat32];
            MPSGraphTensor *tEps2 = [g squareWithTensor:tEps name:nil];
            MPSGraphTensor *ch =
                [g constantWithScalar:0.5 dataType:MPSDataTypeFloat32];
            MPSGraphTensor *c0 =
                [g constantWithScalar:0.0 dataType:MPSDataTypeFloat32];
            MPSGraphTensor *he2b = [g
                multiplicationWithPrimaryTensor:ch
                                secondaryTensor:[g multiplicationWithPrimaryTensor:tEps2
                                                                   secondaryTensor:tBeta
                                                                              name:nil]
                                           name:nil];
            MPSGraphTensor *ez = [g multiplicationWithPrimaryTensor:tEps
                                                    secondaryTensor:z
                                                               name:nil];
            MPSGraphTensor *qp = [g
                additionWithPrimaryTensor:[g subtractionWithPrimaryTensor:qc
                                                          secondaryTensor:[g multiplicationWithPrimaryTensor:he2b
                                                                                             secondaryTensor:gc
                                                                                                        name:nil]
                                                                     name:nil]
                          secondaryTensor:ez
                                     name:nil];
            MPSGraphTensor *up = nil, *gp = nil;
            emit_gmm(g, qp, &up, &gp);
            MPSGraphTensor *z2 = [g
                reductionSumWithTensor:[g squareWithTensor:z name:nil]
                                  axis:2
                                  name:nil];
            MPSGraphTensor *rev = [g
                subtractionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:he2b
                                                                secondaryTensor:[g additionWithPrimaryTensor:gc
                                                                                             secondaryTensor:gp
                                                                                                        name:nil]
                                                                           name:nil]
                             secondaryTensor:ez
                                        name:nil];
            MPSGraphTensor *rd2 = [g
                reductionSumWithTensor:[g squareWithTensor:rev name:nil]
                                  axis:2
                                  name:nil];
            MPSGraphTensor *la = [g
                subtractionWithPrimaryTensor:[g
                                                 additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:tBeta
                                                                                              secondaryTensor:[g subtractionWithPrimaryTensor:uc
                                                                                                                              secondaryTensor:up
                                                                                                                                         name:nil]
                                                                                                         name:nil]
                                                           secondaryTensor:[g multiplicationWithPrimaryTensor:ch
                                                                                              secondaryTensor:z2
                                                                                                         name:nil]
                                                                      name:nil]
                             secondaryTensor:[g divisionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:ch
                                                                                             secondaryTensor:rd2
                                                                                                        name:nil]
                                                          secondaryTensor:tEps2
                                                                     name:nil]
                                        name:nil];
            MPSGraphTensor *al = [g
                exponentWithTensor:[g minimumWithPrimaryTensor:la
                                               secondaryTensor:c0
                                                          name:nil]
                              name:nil];
            MPSGraphTensor *pred = [g
                logicalORWithPrimaryTensor:[g greaterThanOrEqualToWithPrimaryTensor:la
                                                                    secondaryTensor:c0
                                                                               name:nil]
                           secondaryTensor:[g lessThanWithPrimaryTensor:lu
                                                        secondaryTensor:la
                                                                   name:nil]
                                      name:nil];
            MPSGraphTensor *q1 = [g selectWithPredicateTensor:pred
                                          truePredicateTensor:qp
                                         falsePredicateTensor:qc
                                                         name:nil];
            MPSGraphTensor *g1 = [g selectWithPredicateTensor:pred
                                          truePredicateTensor:gp
                                         falsePredicateTensor:gc
                                                         name:nil];
            MPSGraphTensor *u1 = [g selectWithPredicateTensor:pred
                                          truePredicateTensor:up
                                         falsePredicateTensor:uc
                                                         name:nil];
            MPSGraphTensor *an = [g
                additionWithPrimaryTensor:as
                          secondaryTensor:[g multiplicationWithPrimaryTensor:al
                                                             secondaryTensor:[g constantWithScalar:1.0 / (double)steps
                                                                                          dataType:MPSDataTypeFloat32]
                                                                        name:nil]
                                     name:nil];

            // Adjacent pair replica exchange swap along axis 1 (R).
            MPSGraphTensor *qn = q1, *gn = g1, *un = u1, *swn = sws;
            if (np > 0u) {
                MPSGraphTensor *q_mid =
                    (par == 0) ? q1
                               : [g sliceTensor:q1 dimension:1 start:1 length:(NSInteger)(R - 2u) name:nil];
                MPSGraphTensor *g_mid =
                    (par == 0) ? g1
                               : [g sliceTensor:g1 dimension:1 start:1 length:(NSInteger)(R - 2u) name:nil];
                MPSGraphTensor *u_mid =
                    (par == 0) ? u1
                               : [g sliceTensor:u1 dimension:1 start:1 length:(NSInteger)(R - 2u) name:nil];
                MPSGraphTensor *b_mid =
                    (par == 0) ? tBeta
                               : [g sliceTensor:tBeta dimension:1 start:1 length:(NSInteger)(R - 2u) name:nil];

                MPSGraphTensor *qp4 =
                    [g reshapeTensor:q_mid withShape:@[@(C), @(np), @2, @(D)] name:nil];
                MPSGraphTensor *gp4 =
                    [g reshapeTensor:g_mid withShape:@[@(C), @(np), @2, @(D)] name:nil];
                MPSGraphTensor *up4 =
                    [g reshapeTensor:u_mid withShape:@[@(C), @(np), @2, @1] name:nil];
                MPSGraphTensor *bp4 =
                    [g reshapeTensor:b_mid withShape:@[@1, @(np), @2, @1] name:nil];

                MPSGraphTensor *uA = [g sliceTensor:up4 dimension:2 start:0 length:1 name:nil];
                MPSGraphTensor *uB = [g sliceTensor:up4 dimension:2 start:1 length:1 name:nil];
                MPSGraphTensor *bA = [g sliceTensor:bp4 dimension:2 start:0 length:1 name:nil];
                MPSGraphTensor *bB = [g sliceTensor:bp4 dimension:2 start:1 length:1 name:nil];
                MPSGraphTensor *las = [g
                    multiplicationWithPrimaryTensor:[g subtractionWithPrimaryTensor:bA secondaryTensor:bB name:nil]
                                    secondaryTensor:[g subtractionWithPrimaryTensor:uA secondaryTensor:uB name:nil]
                                               name:nil];
                MPSGraphTensor *lsw4 =
                    [g reshapeTensor:lsw withShape:@[@(C), @(np), @1, @1] name:nil];
                MPSGraphTensor *swp = [g
                    logicalORWithPrimaryTensor:[g greaterThanOrEqualToWithPrimaryTensor:las
                                                                        secondaryTensor:c0
                                                                                   name:nil]
                               secondaryTensor:[g lessThanWithPrimaryTensor:lsw4
                                                            secondaryTensor:las
                                                                       name:nil]
                                          name:nil];
                MPSGraphTensor *qA = [g sliceTensor:qp4 dimension:2 start:0 length:1 name:nil];
                MPSGraphTensor *qB = [g sliceTensor:qp4 dimension:2 start:1 length:1 name:nil];
                MPSGraphTensor *gA = [g sliceTensor:gp4 dimension:2 start:0 length:1 name:nil];
                MPSGraphTensor *gB = [g sliceTensor:gp4 dimension:2 start:1 length:1 name:nil];
                MPSGraphTensor *q_sw = [g concatTensors:@[
                    [g selectWithPredicateTensor:swp truePredicateTensor:qB falsePredicateTensor:qA name:nil],
                    [g selectWithPredicateTensor:swp truePredicateTensor:qA falsePredicateTensor:qB name:nil]
                ] dimension:2 name:nil];
                MPSGraphTensor *g_sw = [g concatTensors:@[
                    [g selectWithPredicateTensor:swp truePredicateTensor:gB falsePredicateTensor:gA name:nil],
                    [g selectWithPredicateTensor:swp truePredicateTensor:gA falsePredicateTensor:gB name:nil]
                ] dimension:2 name:nil];
                MPSGraphTensor *u_sw = [g concatTensors:@[
                    [g selectWithPredicateTensor:swp truePredicateTensor:uB falsePredicateTensor:uA name:nil],
                    [g selectWithPredicateTensor:swp truePredicateTensor:uA falsePredicateTensor:uB name:nil]
                ] dimension:2 name:nil];
                MPSGraphTensor *q_m2 = [g reshapeTensor:q_sw withShape:@[@(C), @(2u * np), @(D)] name:nil];
                MPSGraphTensor *g_m2 = [g reshapeTensor:g_sw withShape:@[@(C), @(2u * np), @(D)] name:nil];
                MPSGraphTensor *u_m2 = [g reshapeTensor:u_sw withShape:@[@(C), @(2u * np), @1] name:nil];
                if (par == 0) {
                    qn = q_m2; gn = g_m2; un = u_m2;
                } else {
                    qn = [g concatTensors:@[
                        [g sliceTensor:q1 dimension:1 start:0 length:1 name:nil],
                        q_m2,
                        [g sliceTensor:q1 dimension:1 start:(NSInteger)(R - 1u) length:1 name:nil]
                    ] dimension:1 name:nil];
                    gn = [g concatTensors:@[
                        [g sliceTensor:g1 dimension:1 start:0 length:1 name:nil],
                        g_m2,
                        [g sliceTensor:g1 dimension:1 start:(NSInteger)(R - 1u) length:1 name:nil]
                    ] dimension:1 name:nil];
                    un = [g concatTensors:@[
                        [g sliceTensor:u1 dimension:1 start:0 length:1 name:nil],
                        u_m2,
                        [g sliceTensor:u1 dimension:1 start:(NSInteger)(R - 1u) length:1 name:nil]
                    ] dimension:1 name:nil];
                }
                // Accumulate swap acceptance rates into sws[R - 1].
                const uint32_t att_steps =
                    (par == 0) ? ((steps + 1u) / 2u) : (steps / 2u);
                float inv_att = att_steps > 0u ? (1.0f / ((float)C * (float)att_steps)) : 0.0f;
                MPSGraphTensor *swf = [g castTensor:swp toType:MPSDataTypeFloat32 name:nil];
                MPSGraphTensor *sw_r = [g
                    multiplicationWithPrimaryTensor:[g reshapeTensor:[g reductionSumWithTensor:swf axis:0 name:nil]
                                                           withShape:@[@(np)]
                                                                name:nil]
                                    secondaryTensor:[g constantWithScalar:inv_att
                                                                 dataType:MPSDataTypeFloat32]
                                               name:nil];
                int32_t *sidx = (int32_t *)malloc(np * sizeof(int32_t));
                if (!sidx) return 0;
                for (uint32_t pk = 0u; pk < np; pk++) sidx[pk] = (int32_t)(par + 2u * pk);
                NSData *sid = [NSData dataWithBytes:sidx length:np * 4u];
                free(sidx);
                MPSGraphTensor *tIdx = [g constantWithData:sid
                                                     shape:@[@(np)]
                                                  dataType:MPSDataTypeInt32];
                swn = [g scatterWithDataTensor:sws
                                 updatesTensor:sw_r
                                 indicesTensor:tIdx
                                          axis:0
                                          mode:MPSGraphScatterModeAdd
                                          name:nil];
            }

            MPSGraphShapedType *stCRD = [[MPSGraphShapedType alloc]
                initWithShape:shCRD dataType:MPSDataTypeFloat32];
            MPSGraphShapedType *stCR1 = [[MPSGraphShapedType alloc]
                initWithShape:shCR1 dataType:MPSDataTypeFloat32];
            MPSGraphShapedType *stRm1 = [[MPSGraphShapedType alloc]
                initWithShape:shRm1 dataType:MPSDataTypeFloat32];
            MPSGraphShapedType *stSw = [[MPSGraphShapedType alloc]
                initWithShape:shSw dataType:MPSDataTypeFloat32];
            bundle_compile(par == 0 ? &st->mg_step0 : &st->mg_step1, g,
                           @[qc, gc, uc, as, sws, z, lu, lsw],
                           @[stCRD, stCRD, stCR1, stCR1, stRm1, stCRD, stCR1, stSw],
                           @[qn, gn, un, an, swn]);
        }

        // Pre-build per-step PRNG slices & call arguments outside timing.
        st->mg_n_steps = steps;
        st->mg_step_args =
            (mpsg_call_args *)calloc(steps, sizeof(mpsg_call_args));
        if (!st->mg_step_args) return 0;

        MPSGraphTensorData *td_q[2] = {
            [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_pp[0] shape:shCRD dataType:MPSDataTypeFloat32],
            [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_pp[1] shape:shCRD dataType:MPSDataTypeFloat32]};
        MPSGraphTensorData *td_g[2] = {
            [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_pp[2] shape:shCRD dataType:MPSDataTypeFloat32],
            [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_pp[3] shape:shCRD dataType:MPSDataTypeFloat32]};
        MPSGraphTensorData *td_u[2] = {
            [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_pp[4] shape:shCR1 dataType:MPSDataTypeFloat32],
            [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_pp[5] shape:shCR1 dataType:MPSDataTypeFloat32]};
        MPSGraphTensorData *td_a[2] = {
            [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_pp[6] shape:shCR1 dataType:MPSDataTypeFloat32],
            [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_pp[7] shape:shCR1 dataType:MPSDataTypeFloat32]};
        MPSGraphTensorData *td_sw[2] = {
            [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_pp[8] shape:shRm1 dataType:MPSDataTypeFloat32],
            [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_pp[9] shape:shRm1 dataType:MPSDataTypeFloat32]};
        MPSGraphTensorData *td_q_fin =
            [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_out0 shape:shCRD dataType:MPSDataTypeFloat32];
        MPSGraphTensorData *td_a_fin =
            [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_out1 shape:shCR1 dataType:MPSDataTypeFloat32];
        MPSGraphTensorData *td_sw_fin =
            [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_out2 shape:shRm1 dataType:MPSDataTypeFloat32];

        const uint32_t k0 = (uint32_t)st->seed, k1 = (uint32_t)(st->seed >> 32);
        dispatch_queue_t dq =
            dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0);
        for (uint32_t t = 0u; t < steps; t++) {
            const uint32_t par = t & 1u;
            const uint32_t np = (par == 0u) ? np_even : np_odd;
            const uint32_t np_sz = np > 0u ? np : 1u;
            id<MTLBuffer> zb = alloc_shared(crd * sizeof(float));
            id<MTLBuffer> lb = alloc_shared(cr * sizeof(float));
            id<MTLBuffer> sb = alloc_shared((size_t)C * np_sz * sizeof(float));
            if (!zb || !lb || !sb) return 0;
            float *zp = (float *)zb.contents;
            float *lp = (float *)lb.contents;
            float *sp = (float *)sb.contents;
            dispatch_apply(MCMCVS_CPU_THREADS, dq, ^(size_t part) {
                uint32_t e0 = (uint32_t)(((uint64_t)C * part) / MCMCVS_CPU_THREADS);
                uint32_t e1 =
                    (uint32_t)(((uint64_t)C * (part + 1u)) / MCMCVS_CPU_THREADS);
                for (uint32_t e = e0; e < e1; e++) {
                    for (uint32_t r = 0u; r < R; r++) {
                        uint32_t cid = e * R + r;
                        float *zr = zp + ((size_t)e * R + r) * D;
                        for (uint32_t blk = 0u; blk < (D + 3u) / 4u; blk++) {
                            uint32_t pr[4];
                            float z4[4];
                            mvs_philox4x32_10(cid, t, 0u, blk, k0, k1, pr);
                            mvs_bm4_f32(pr, z4);
                            for (uint32_t w = 0u; w < 4u && blk * 4u + w < D; w++)
                                zr[blk * 4u + w] = z4[w];
                        }
                        uint32_t ur[4];
                        mvs_philox4x32_10(cid, t, 1u, 0u, k0, k1, ur);
                        lp[(size_t)e * R + r] = logf(mvs_u01_f32(ur[0]));
                    }
                    for (uint32_t pk = 0u; pk < np; pk++) {
                        uint32_t r = par + 2u * pk;
                        uint32_t sr[4];
                        mvs_philox4x32_10(e * R + r, t, 3u, 0u, k0, k1, sr);
                        sp[(size_t)e * np_sz + pk] = logf(mvs_u01_f32(sr[0]));
                    }
                }
            });
            MPSGraphTensorData *td_z =
                [[MPSGraphTensorData alloc] initWithMTLBuffer:zb shape:shCRD dataType:MPSDataTypeFloat32];
            MPSGraphTensorData *td_l =
                [[MPSGraphTensorData alloc] initWithMTLBuffer:lb shape:shCR1 dataType:MPSDataTypeFloat32];
            MPSGraphTensorData *td_ls =
                [[MPSGraphTensorData alloc] initWithMTLBuffer:sb shape:@[@(C), @(np_sz), @1] dataType:MPSDataTypeFloat32];
            int cur = (int)(t & 1u), nxt = cur ^ 1;
            int last = (t + 1u == steps);
            build_call_args(par == 0u ? &st->mg_step0 : &st->mg_step1,
                            @[td_q[cur], td_g[cur], td_u[cur], td_a[cur],
                              td_sw[cur], td_z, td_l, td_ls],
                            @[last ? td_q_fin : td_q[nxt], td_g[nxt], td_u[nxt],
                              last ? td_a_fin : td_a[nxt],
                              last ? td_sw_fin : td_sw[nxt]],
                            &st->mg_step_args[t]);
        }
        return 1;
    }
}

static int build_mpsg_diag(mcmcvs_state *st)
{
    @autoreleasepool {
        const uint32_t C = st->C, S = st->S_draws, D = st->D;
        const uint32_t M = 2u * C, N = S / 2u, h1 = S - N;
        const uint32_t L = st->diag_fft_len;
        const size_t pad_bytes = (size_t)M * (size_t)D * (size_t)L * 4u;
        if (pad_bytes > (2500ull << 20)) return 0;

        const size_t dr_bytes = (size_t)C * S * D * sizeof(float);
        st->mg_in = alloc_shared(dr_bytes);
        st->mg_out0 = alloc_shared((size_t)D * sizeof(float)); // rhat
        st->mg_out1 = alloc_shared((size_t)D * sizeof(float)); // ess (filled after IPS)
        st->mg_out2 = alloc_shared((size_t)D * sizeof(float)); // mean
        st->mg_out3 = alloc_shared((size_t)D * sizeof(float)); // var
        st->mg_extra = alloc_shared((size_t)D * (size_t)N * sizeof(float)); // ac[D, N]
        st->mg_pp[0] = alloc_shared((size_t)D * sizeof(float)); // W[D]
        if (!st->mg_in || !st->mg_out0 || !st->mg_out1 || !st->mg_out2 ||
            !st->mg_out3 || !st->mg_extra || !st->mg_pp[0])
            return 0;
        memcpy(st->mg_in.contents, st->base_in, dr_bytes);

        NSArray<NSNumber *> *shCSD = @[@(C), @(S), @(D)];
        NSArray<NSNumber *> *shD = @[@(D)];
        NSArray<NSNumber *> *shDN = @[@(D), @(N)];
        MPSGraph *g = [[MPSGraph alloc] init];
        MPSGraphTensor *dr = [g placeholderWithShape:shCSD
                                            dataType:MPSDataTypeFloat32
                                                name:@"dr"];
        MPSGraphTensor *p0 =
            [g sliceTensor:dr dimension:1 start:0 length:(NSInteger)N name:nil];
        MPSGraphTensor *p1 =
            [g sliceTensor:dr dimension:1 start:(NSInteger)h1 length:(NSInteger)N name:nil];
        MPSGraphTensor *H = [g concatTensors:@[p0, p1] dimension:0 name:nil]; // [2C, N, D]
        MPSGraphTensor *Ht =
            [g transposeTensor:H dimension:1 withDimension:2 name:nil]; // [2C, D, N]
        MPSGraphTensor *means = [g meanOfTensor:Ht axes:@[@2] name:nil]; // [2C, D, 1]
        MPSGraphTensor *Z = [g subtractionWithPrimaryTensor:Ht
                                            secondaryTensor:means
                                                       name:nil];
        MPSGraphTensor *vars = [g
            multiplicationWithPrimaryTensor:[g reductionSumWithTensor:[g squareWithTensor:Z name:nil]
                                                                 axis:2
                                                                 name:nil]
                            secondaryTensor:[g constantWithScalar:1.0 / (double)(N - 1u)
                                                         dataType:MPSDataTypeFloat32]
                                       name:nil];
        MPSGraphTensor *gm =
            [g reshapeTensor:[g meanOfTensor:means axes:@[@0] name:nil]
                   withShape:shD
                        name:nil];
        MPSGraphTensor *W =
            [g reshapeTensor:[g meanOfTensor:vars axes:@[@0] name:nil]
                   withShape:shD
                        name:nil];
        MPSGraphTensor *dm = [g
            subtractionWithPrimaryTensor:[g reshapeTensor:means withShape:@[@(M), @(D)] name:nil]
                         secondaryTensor:[g reshapeTensor:gm withShape:@[@1, @(D)] name:nil]
                                    name:nil];
        MPSGraphTensor *B = [g
            multiplicationWithPrimaryTensor:[g reshapeTensor:[g reductionSumWithTensor:[g squareWithTensor:dm name:nil]
                                                                                  axis:0
                                                                                  name:nil]
                                                   withShape:shD
                                                        name:nil]
                            secondaryTensor:[g constantWithScalar:(double)N / (double)(M - 1u)
                                                         dataType:MPSDataTypeFloat32]
                                       name:nil];
        MPSGraphTensor *vp = [g
            additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:W
                                                         secondaryTensor:[g constantWithScalar:(double)(N - 1u) / (double)N
                                                                                      dataType:MPSDataTypeFloat32]
                                                                    name:nil]
                      secondaryTensor:[g multiplicationWithPrimaryTensor:B
                                                         secondaryTensor:[g constantWithScalar:1.0 / (double)N
                                                                                      dataType:MPSDataTypeFloat32]
                                                                    name:nil]
                                 name:nil];
        MPSGraphTensor *rhat = [g
            squareRootWithTensor:[g divisionWithPrimaryTensor:vp
                                              secondaryTensor:W
                                                         name:nil]
                            name:nil];

        MPSGraphTensor *Zpad = [g padTensor:Z
                            withPaddingMode:MPSGraphPaddingModeZero
                                leftPadding:@[@0, @0, @0]
                               rightPadding:@[@0, @0, @(L - N)]
                              constantValue:0.0
                                       name:nil];
        MPSGraphFFTDescriptor *fd = [MPSGraphFFTDescriptor descriptor];
        fd.inverse = NO;
        fd.scalingMode = MPSGraphFFTScalingModeNone;
        MPSGraphTensor *spec = [g realToHermiteanFFTWithTensor:Zpad
                                                          axes:@[@2]
                                                    descriptor:fd
                                                          name:nil];
        MPSGraphTensor *re = [g realPartOfTensor:spec name:nil];
        MPSGraphTensor *im = [g imaginaryPartOfTensor:spec name:nil];
        MPSGraphTensor *p_each = [g
            additionWithPrimaryTensor:[g squareWithTensor:re name:nil]
                      secondaryTensor:[g squareWithTensor:im name:nil]
                                 name:nil];
        MPSGraphTensor *pwr = [g
            reshapeTensor:[g reductionSumWithTensor:p_each axis:0 name:nil]
                withShape:@[@(D), @(L / 2u + 1u)]
                     name:nil];
        MPSGraphTensor *z_im = [g constantWithScalar:0.0
                                               shape:@[@(D), @(L / 2u + 1u)]
                                            dataType:MPSDataTypeFloat32];
        MPSGraphTensor *cpx = [g complexTensorWithRealTensor:pwr
                                             imaginaryTensor:z_im
                                                        name:nil];
        MPSGraphFFTDescriptor *ifd = [MPSGraphFFTDescriptor descriptor];
        ifd.inverse = YES;
        ifd.scalingMode = MPSGraphFFTScalingModeSize;
        MPSGraphTensor *ac_full = [g HermiteanToRealFFTWithTensor:cpx
                                                             axes:@[@1]
                                                       descriptor:ifd
                                                             name:nil];
        MPSGraphTensor *ac_n =
            [g sliceTensor:ac_full dimension:1 start:0 length:(NSInteger)N name:nil];

        MPSGraphShapedType *stCSD = [[MPSGraphShapedType alloc]
            initWithShape:shCSD dataType:MPSDataTypeFloat32];
        bundle_compile(&st->mg_init, g, @[dr], @[stCSD],
                       @[rhat, gm, vp, W, ac_n]);
        MPSGraphTensorData *td_dr =
            [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_in shape:shCSD dataType:MPSDataTypeFloat32];
        MPSGraphTensorData *td_rh =
            [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_out0 shape:shD dataType:MPSDataTypeFloat32];
        MPSGraphTensorData *td_gm =
            [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_out2 shape:shD dataType:MPSDataTypeFloat32];
        MPSGraphTensorData *td_vp =
            [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_out3 shape:shD dataType:MPSDataTypeFloat32];
        MPSGraphTensorData *td_W =
            [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_pp[0] shape:shD dataType:MPSDataTypeFloat32];
        MPSGraphTensorData *td_ac =
            [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_extra shape:shDN dataType:MPSDataTypeFloat32];
        build_call_args(&st->mg_init, @[td_dr],
                        @[td_rh, td_gm, td_vp, td_W, td_ac], &st->mg_init_args);
        return 1;
    }
}

static bm_status run_mpsg_cand(const mcmcvs_state *st, mcmcvs_cand c)
{
    @autoreleasepool {
        id<MTLCommandBuffer> raw = [g_mvs_q commandBuffer];
        if (raw == nil) return BM_ERR_METAL;
        MPSCommandBuffer *mcb =
            [MPSCommandBuffer commandBufferWithCommandBuffer:raw];
        bm_status s = BM_OK;
        if (st->kind == MVS_GPU_HMC_MVN || st->kind == MVS_HETERO_HMC_LOGREG) {
            s = encode_bundle(mcb, &st->mg_init, &st->mg_init_args, c);
            for (uint32_t i = 0u; i < st->mg_n_steps && s == BM_OK; i++) {
                s = encode_bundle(mcb, &st->mg_step0, &st->mg_step_args[i], c);
            }
            if (s != BM_OK) return s;
            return wait_mps_cb(mcb);
        }
        if (st->kind == MVS_GPU_SVGD) {
            for (uint32_t i = 0u; i < st->mg_n_steps && s == BM_OK; i++) {
                s = encode_bundle(mcb, &st->mg_step0, &st->mg_step_args[i], c);
            }
            if (s != BM_OK) return s;
            return wait_mps_cb(mcb);
        }
        if (st->kind == MVS_GPU_PT_MALA) {
            s = encode_bundle(mcb, &st->mg_init, &st->mg_init_args, c);
            for (uint32_t i = 0u; i < st->mg_n_steps && s == BM_OK; i++) {
                const mpsg_exec_bundle *b =
                    ((i & 1u) == 0u) ? &st->mg_step0 : &st->mg_step1;
                s = encode_bundle(mcb, b, &st->mg_step_args[i], c);
            }
            if (s != BM_OK) return s;
            return wait_mps_cb(mcb);
        }
        if (st->kind == MVS_HETERO_DIAG) {
            s = encode_bundle(mcb, &st->mg_init, &st->mg_init_args, c);
            if (s != BM_OK) return s;
            s = wait_mps_cb(mcb);
            if (s != BM_OK) return s;
            // Exact Geyer IPS truncation across D dims (10-core GCD).
            const uint32_t D = st->D, M = 2u * st->C, N = st->S_draws / 2u;
            const double inv_sc = 1.0 / ((double)M * (double)(N - 1u));
            const float *ac_all = (const float *)st->mg_extra.contents;
            const float *W_arr = (const float *)st->mg_pp[0].contents;
            const float *vp_arr = (const float *)st->mg_out3.contents;
            float *ess_out = (float *)st->mg_out1.contents;
            dispatch_queue_t dq =
                dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0);
            dispatch_apply(MCMCVS_CPU_THREADS, dq, ^(size_t part) {
                uint32_t d0 =
                    (uint32_t)(((uint64_t)D * part) / MCMCVS_CPU_THREADS);
                uint32_t d1 = (uint32_t)(((uint64_t)D * (part + 1u)) /
                                         MCMCVS_CPU_THREADS);
                for (uint32_t d = d0; d < d1; d++) {
                    double W = (double)W_arr[d], vp = (double)vp_arr[d];
                    const float *ac = ac_all + (size_t)d * N;
                    double sp = 0.0, r1_0 = 0.0;
                    uint32_t ap = 0u;
                    for (uint32_t k = 0u; k < N / 2u; k++) {
                        double ac0 =
                            (k == 0u) ? W : ((double)ac[2u * k] * inv_sc);
                        double ac1 = (double)ac[2u * k + 1u] * inv_sc;
                        double r0 = 1.0 - (W - ac0) / vp;
                        double r1 = 1.0 - (W - ac1) / vp;
                        if (k == 0u) r1_0 = r1;
                        double pk = r0 + r1;
                        if (pk <= 0.0) break;
                        sp += pk;
                        ap++;
                    }
                    double tau =
                        ap > 0u ? (-1.0 + 2.0 * sp) : (1.0 + 2.0 * r1_0);
                    if (tau < 1e-6) tau = 1e-6;
                    ess_out[d] = (float)(((double)M * (double)N) / tau);
                }
            });
            return BM_OK;
        }
        return BM_ERR_UNSUPPORTED;
    }
}

// ---------------------------------------------------------------------------
// Candidate Dispatch, Sampling, & Prepare Entry Point
// ---------------------------------------------------------------------------

static const char *cand_name(mcmcvs_kind kind, mcmcvs_cand c)
{
    switch (c) {
    case MC_ACC_CBLAS:
        if (kind == MVS_GPU_HMC_MVN) return "acc_cblas_10c";
        if (kind == MVS_HETERO_HMC_LOGREG) return "acc_cblas_vforce";
        if (kind == MVS_HETERO_NUTS) return "acc_sgemv_10c";
        if (kind == MVS_GPU_SVGD) return "acc_cblas_vforce";
        return "acc_cblas_10c";
    case MC_GCD_10C:
        if (kind == MVS_GPU_HMC_MVN) return "gcd_10c_sgemv";
        if (kind == MVS_HETERO_NUTS) return "gcd_10c_nuts";
        if (kind == MVS_GPU_PT_MALA) return "gcd_10c_pt";
        return "gcd_10c";
    case MC_CPU_1T:
        return "cpu_1t_nuts";
    case MC_VDSP_10C:
        return "vdsp_fft_10c";
    case MC_VDSP_1T:
        return "vdsp_fft_1t";
    case MC_MPSG_L1:
        return "mpsg_l1.ev";
    case MC_MPSG_L0:
        return "mpsg_l0.ev";
    case MC_MPSG_EX_L1:
        return "mpsg_ex_l1.ev";
    case MC_MPSG_EX_L0:
        return "mpsg_ex_l0.ev";
    }
    return "unknown";
}

static bm_status run_ours_once_info(const mcmcvs_state *st,
                                    bm_mcmc_nuts_info *nuts_info)
{
    switch (st->kind) {
    case MVS_GPU_HMC_MVN:
        return bm_gpu_mcmc_hmc_f32(
            st->eng, &st->mdesc, &st->gmodel, (__bridge void *)st->ours_im,
            (__bridge void *)st->ours_in, (__bridge void *)st->ours_out0, NULL,
            (__bridge void *)st->ours_out1, &st->hmc_p, NULL);
    case MVS_HETERO_HMC_LOGREG:
        return bm_gpu_mcmc_hmc_f32(
            st->eng, &st->mdesc, &st->gmodel, NULL,
            (__bridge void *)st->ours_in, (__bridge void *)st->ours_out0, NULL,
            (__bridge void *)st->ours_out1, &st->hmc_p, NULL);
    case MVS_HETERO_NUTS:
        return bm_gpu_mcmc_nuts_f32(
            st->eng, &st->mdesc, &st->gmodel, NULL,
            (__bridge void *)st->ours_in, (__bridge void *)st->ours_out0, NULL,
            (__bridge void *)st->ours_out1, (__bridge void *)st->ours_out2,
            &st->nuts_p, nuts_info);
    case MVS_GPU_SVGD:
        return bm_gpu_mcmc_svgd_f32(
            st->eng, &st->mdesc, &st->gmodel, (__bridge void *)st->ours_in,
            (__bridge void *)st->ours_out0, NULL, &st->svgd_p, NULL);
    case MVS_GPU_PT_MALA:
        return bm_gpu_mcmc_pt_mala_f32(
            st->eng, &st->mdesc, &st->gmodel, NULL, NULL,
            (__bridge void *)st->ours_in, (__bridge void *)st->ours_out0, NULL,
            (__bridge void *)st->ours_out1, (__bridge void *)st->ours_out2,
            &st->pt_p, NULL);
    case MVS_HETERO_DIAG:
        return bm_gpu_mcmc_diagnostics_f32(
            st->eng, (__bridge void *)st->ours_in,
            (__bridge void *)st->ours_out0, (__bridge void *)st->ours_out1,
            (__bridge void *)st->ours_out2, (__bridge void *)st->ours_out3,
            &st->diag_p, NULL);
    }
    return BM_ERR_ARG;
}

static bm_status run_ours_once(const mcmcvs_state *st)
{
    return run_ours_once_info(st, NULL);
}

static bm_status run_base_cand(const mcmcvs_state *st, mcmcvs_cand c)
{
    if (is_mpsg_cand(c)) {
        return run_mpsg_cand(st, c);
    }
    switch (st->kind) {
    case MVS_GPU_HMC_MVN:
        if (c == MC_ACC_CBLAS) base_hmc_mvn_acc_cblas(st);
        else base_hmc_mvn_gcd10c(st);
        return BM_OK;
    case MVS_HETERO_HMC_LOGREG:
        base_hmc_logreg_acc(st);
        return BM_OK;
    case MVS_HETERO_NUTS:
        if (c == MC_ACC_CBLAS) base_nuts_run(st, (int)MCMCVS_CPU_THREADS, 1);
        else if (c == MC_GCD_10C) base_nuts_run(st, (int)MCMCVS_CPU_THREADS, 0);
        else base_nuts_run(st, 1, 0);
        return BM_OK;
    case MVS_GPU_SVGD:
        base_svgd_acc(st);
        return BM_OK;
    case MVS_GPU_PT_MALA:
        base_pt_mala_gcd10c(st);
        return BM_OK;
    case MVS_HETERO_DIAG:
        base_diag_vdsp(st, c == MC_VDSP_10C ? (int)MCMCVS_CPU_THREADS : 1);
        return BM_OK;
    }
    return BM_ERR_UNSUPPORTED;
}

static bm_status mcmcvs_sample(void *state, int side, uint32_t calls,
                               uint64_t *ns)
{
    const mcmcvs_state *st = (const mcmcvs_state *)state;
    const uint64_t t0 = bm_cpu_now_ns();
    for (uint32_t i = 0u; i < calls; i++) {
        bm_status s = (side == VS_OURS) ? run_ours_once(st)
                                        : run_base_cand(st, st->base_cand);
        if (s != BM_OK) return s;
    }
    *ns = bm_cpu_now_ns() - t0;
    return BM_OK;
}

static int parse_mcmc_request(const vs_request *req, mcmcvs_kind *kind_out,
                              mcmcvs_state *st, char *msg, size_t msz)
{
    if (strcmp(req->name, "gpu.mcmc.hmc_mvn.f32") == 0) {
        if (req->dim_count != 4) {
            snprintf(msg, msz, "%s expects CxDxdraws xL (4 dims)", req->name);
            return 0;
        }
        *kind_out = MVS_GPU_HMC_MVN;
        st->C = (uint32_t)req->dims[0];
        st->D = (uint32_t)req->dims[1];
        st->draws = (uint32_t)req->dims[2];
        st->L = (uint32_t)req->dims[3];
        if (st->C == 0u || st->D == 0u || st->D > 256u || st->draws == 0u ||
            st->L == 0u) {
            snprintf(msg, msz, "%s: invalid dims (require C,draws,L>=1, 1<=D<=256)",
                     req->name);
            return 0;
        }
        return 1;
    }
    if (strcmp(req->name, "mcmc.hetero.hmc_logreg.f32") == 0) {
        if (req->dim_count != 4) {
            snprintf(msg, msz, "%s expects CxDxN_dataxL (4 dims)", req->name);
            return 0;
        }
        *kind_out = MVS_HETERO_HMC_LOGREG;
        st->C = (uint32_t)req->dims[0];
        st->D = (uint32_t)req->dims[1];
        st->N_data = (uint32_t)req->dims[2];
        st->L = (uint32_t)req->dims[3];
        st->draws = 2u;
        if (st->C == 0u || st->D == 0u || st->D > 256u || st->N_data == 0u ||
            st->L == 0u) {
            snprintf(msg, msz,
                     "%s: invalid dims (require C,N_data,L>=1, 1<=D<=256)",
                     req->name);
            return 0;
        }
        return 1;
    }
    if (strcmp(req->name, "mcmc.hetero.nuts.f32") == 0) {
        if (req->dim_count != 4) {
            snprintf(msg, msz, "%s expects CxDxdrawsxmax_depth (4 dims)",
                     req->name);
            return 0;
        }
        *kind_out = MVS_HETERO_NUTS;
        st->C = (uint32_t)req->dims[0];
        st->D = (uint32_t)req->dims[1];
        st->draws = (uint32_t)req->dims[2];
        st->max_depth = (uint32_t)req->dims[3];
        if (st->C == 0u || st->D == 0u || st->D > 256u || st->draws == 0u ||
            st->max_depth == 0u || st->max_depth > BM_MCMC_MAX_NUTS_DEPTH) {
            snprintf(msg, msz,
                     "%s: invalid dims (require 1<=D<=256, 1<=max_depth<=10)",
                     req->name);
            return 0;
        }
        return 1;
    }
    if (strcmp(req->name, "gpu.mcmc.svgd.f32") == 0) {
        if (req->dim_count != 3) {
            snprintf(msg, msz, "%s expects MxDxiters (3 dims)", req->name);
            return 0;
        }
        *kind_out = MVS_GPU_SVGD;
        st->M_part = (uint32_t)req->dims[0];
        st->D = (uint32_t)req->dims[1];
        st->iters = (uint32_t)req->dims[2];
        if (st->M_part < 2u || st->D == 0u || st->D > 256u || st->iters == 0u) {
            snprintf(msg, msz,
                     "%s: invalid dims (require M>=2, 1<=D<=256, iters>=1)",
                     req->name);
            return 0;
        }
        return 1;
    }
    if (strcmp(req->name, "gpu.mcmc.pt_mala.f32") == 0) {
        if (req->dim_count != 4) {
            snprintf(msg, msz, "%s expects CxRxDxsteps (4 dims)", req->name);
            return 0;
        }
        *kind_out = MVS_GPU_PT_MALA;
        st->C = (uint32_t)req->dims[0];
        st->R_rep = (uint32_t)req->dims[1];
        st->D = (uint32_t)req->dims[2];
        st->steps = (uint32_t)req->dims[3];
        st->K_gmm = 4u;
        if (st->C == 0u || st->R_rep < 2u || st->R_rep > 64u || st->D == 0u ||
            st->D > 256u || st->steps == 0u) {
            snprintf(msg, msz,
                     "%s: invalid dims (require C,steps>=1, 2<=R<=64, 1<=D<=256)",
                     req->name);
            return 0;
        }
        return 1;
    }
    if (strcmp(req->name, "mcmc.hetero.diagnostics.f32") == 0) {
        if (req->dim_count != 3) {
            snprintf(msg, msz, "%s expects CxSxD (3 dims)", req->name);
            return 0;
        }
        *kind_out = MVS_HETERO_DIAG;
        st->C = (uint32_t)req->dims[0];
        st->S_draws = (uint32_t)req->dims[1];
        st->D = (uint32_t)req->dims[2];
        if (st->C == 0u || st->S_draws < 4u || st->D == 0u ||
            st->S_draws > (1u << 20)) {
            snprintf(msg, msz,
                     "%s: invalid dims (require C,D>=1, 4<=S<=1048576)",
                     req->name);
            return 0;
        }
        return 1;
    }
    snprintf(msg, msz, "unknown mcmc case '%s'", req->name);
    return 0;
}

static void verify_outputs(const mcmcvs_state *st, const float *out0,
                           const float *out1, const float *out2,
                           const float *out3, const uint32_t *u32_out,
                           const double *ref0, const double *ref1,
                           const double *ref2, const double *ref3,
                           const uint32_t *ref_u32, int *pass_out, char *txt,
                           size_t tsz)
{
    if (st->kind == MVS_GPU_HMC_MVN || st->kind == MVS_HETERO_HMC_LOGREG) {
        int p0 = 0, p1 = 0;
        double r0 = 0.0, a0 = 0.0, r1 = 0.0, a1 = 0.0;
        check_vec_strict(out0, ref0, (size_t)st->C * st->D, 5e-4, 5e-3, &p0,
                         &r0, &a0);
        check_vec_strict(out1, ref1, (size_t)st->C, 5e-4, 5e-3, &p1, &r1, &a1);
        *pass_out = p0 && p1;
        snprintf(txt, tsz, "q_rel=%.2e q_max=%.2e a_rel=%.2e", r0, a0, r1);
        return;
    }
    if (st->kind == MVS_HETERO_NUTS) {
        int p0 = 0, p1 = 0;
        double r0 = 0.0, a0 = 0.0, r1 = 0.0, a1 = 0.0;
        check_vec_strict(out0, ref0, (size_t)st->C * st->D, 1e-3, 2e-2, &p0,
                         &r0, &a0);
        check_vec_strict(out1, ref1, (size_t)st->C, 1e-3, 1e-2, &p1, &r1, &a1);
        uint32_t dmis = 0u;
        for (uint32_t c = 0u; c < st->C; c++)
            if (u32_out[c] != ref_u32[c]) dmis++;
        *pass_out = p0 && p1 && (dmis == 0u);
        snprintf(txt, tsz, "q_rel=%.2e a_rel=%.2e dep_mis=%u", r0, r1, dmis);
        return;
    }
    if (st->kind == MVS_GPU_SVGD) {
        int p0 = 0;
        double r0 = 0.0, a0 = 0.0;
        check_vec_strict(out0, ref0, (size_t)st->M_part * st->D, 5e-4, 5e-3,
                         &p0, &r0, &a0);
        *pass_out = p0;
        snprintf(txt, tsz, "rel_l2=%.2e max_abs=%.2e", r0, a0);
        return;
    }
    if (st->kind == MVS_GPU_PT_MALA) {
        int p1 = 0, p2 = 0;
        double r1 = 0.0, a1 = 0.0, r2 = 0.0, a2 = 0.0;
        const size_t cr = (size_t)st->C * (size_t)st->R_rep;
        const uint32_t D = st->D;
        check_vec_strict(out1, ref1, cr, 2e-3, 2e-2, &p1, &r1, &a1);
        check_vec_strict(out2, ref2, (size_t)(st->R_rep - 1u), 5e-3, 2e-2, &p2,
                         &r2, &a2);
        int all_fin = 1;
        double g_err2 = 0.0, g_ref2 = 0.0;
        double m_err2 = 0.0, m_ref2 = 0.0;
        size_t n_matched = 0u;
        for (size_t k = 0u; k < cr; k++) {
            double rep_max = 0.0, rep_e2 = 0.0, rep_r2 = 0.0;
            const float *ok = out0 + k * D;
            const double *rk = ref0 + k * D;
            for (uint32_t j = 0u; j < D; j++) {
                const float v = ok[j];
                if (!isfinite(v)) {
                    all_fin = 0;
                    rep_max = INFINITY;
                    break;
                }
                const double rv = rk[j];
                const double d = (double)v - rv;
                const double ad = fabs(d);
                if (ad > rep_max) rep_max = ad;
                rep_e2 += d * d;
                rep_r2 += rv * rv;
            }
            g_err2 += rep_e2;
            g_ref2 += rep_r2;
            if (rep_max < 5e-3) {
                n_matched++;
                m_err2 += rep_e2;
                m_ref2 += rep_r2;
            }
        }
        const double q_rel =
            all_fin ? (g_ref2 > 0.0 ? sqrt(g_err2 / g_ref2) : sqrt(g_err2))
                    : INFINITY;
        const double m_rel =
            all_fin ? (m_ref2 > 0.0 ? sqrt(m_err2 / m_ref2) : sqrt(m_err2))
                    : INFINITY;
        const double m_frac = cr > 0u ? ((double)n_matched / (double)cr) : 0.0;
        const int p0 = all_fin && (m_frac >= 0.98) && (m_rel <= 1e-3) &&
                       (q_rel <= 0.15);
        *pass_out = p0 && p1 && p2;
        snprintf(txt, tsz, "q_rel=%.2e m=%.3f a_rel=%.2e sw_rel=%.2e", q_rel,
                 m_frac, r1, r2);
        return;
    }
    // MVS_HETERO_DIAG: verify 100% of rhat, ess, mean, var with strict &&.
    int p0 = 0, p1 = 0, p2 = 0, p3 = 0;
    double r0 = 0.0, a0 = 0.0, r1 = 0.0, a1 = 0.0, r2 = 0.0, a2 = 0.0,
           r3 = 0.0, a3 = 0.0;
    check_vec_strict(out0, ref0, (size_t)st->D, 1e-4, 5e-4, &p0, &r0, &a0);
    check_vec_strict(out1, ref1, (size_t)st->D, 5e-4, 2e-3, &p1, &r1, &a1);
    check_vec_strict(out2, ref2, (size_t)st->D, 1e-4, 5e-4, &p2, &r2, &a2);
    check_vec_strict(out3, ref3, (size_t)st->D, 1e-4, 5e-4, &p3, &r3, &a3);
    *pass_out = p0 && p1 && p2 && p3;
    snprintf(txt, tsz, "rh_rel=%.2e ess_rel=%.2e mv_rel=%.2e", r0, r1,
             r2 > r3 ? r2 : r3);
}

bm_status vs_mcmc_prepare(const vs_request *request, vs_pair *pair,
                          char *message, size_t message_size)
{
    @autoreleasepool {
        if (!request || !pair) return BM_ERR_ARG;
        memset(pair, 0, sizeof *pair);
        bm_status ms = mvs_open_metal(message, message_size);
        if (ms != BM_OK) return ms;

        mcmcvs_state *st = (mcmcvs_state *)calloc(1u, sizeof(mcmcvs_state));
        if (!st) {
            snprintf(message, message_size, "out of memory allocating state");
            return BM_ERR_MEMORY;
        }
        if (!parse_mcmc_request(request, &st->kind, st, message, message_size)) {
            mcmcvs_release(st);
            return BM_ERR_ARG;
        }

        const mcmcvs_kind kind = st->kind;
        const bm_mcmc_mode eng_mode =
            (kind == MVS_HETERO_HMC_LOGREG || kind == MVS_HETERO_NUTS ||
             kind == MVS_HETERO_DIAG)
                ? BM_MCMC_HETERO
                : BM_MCMC_GPU;
        ms = bm_gpu_mcmc_create((__bridge void *)g_mvs_dev,
                                (__bridge void *)g_mvs_q, eng_mode, &st->eng,
                                message, message_size);
        if (ms != BM_OK) {
            mcmcvs_release(st);
            return ms;
        }

        uint64_t rng = 120000ull + (uint64_t)kind * 997ull;
        double *ref0 = NULL, *ref1 = NULL, *ref2 = NULL, *ref3 = NULL;
        uint32_t *ref_u32 = NULL;

        if (kind == MVS_GPU_HMC_MVN) {
            const size_t cd = (size_t)st->C * st->D;
            const size_t dd = (size_t)st->D * st->D;
            const uint64_t est_ram = (uint64_t)(cd * 16u + dd * 4u) * 4ull;
            if (est_ram > MCMCVS_MAX_RAM_BYTES) {
                snprintf(message, message_size, "size exceeds 6 GiB RAM cap");
                mcmcvs_release(st);
                return BM_ERR_RANGE;
            }
            st->step_size = 0.08f;
            st->seed = 12001ull;
            st->base_mu = (float *)malloc(st->D * sizeof(float));
            st->base_prec = (float *)malloc(dd * sizeof(float));
            st->base_im = (float *)malloc(st->D * sizeof(float));
            st->base_inv_sqrt_im = (float *)malloc(st->D * sizeof(float));
            st->base_in = (float *)malloc(cd * sizeof(float));
            st->base_out0 = (float *)malloc(cd * sizeof(float));
            st->base_out1 = (float *)malloc(st->C * sizeof(float));
            st->base_ws =
                (float *)malloc((6u * cd + 4u * (size_t)st->C) * sizeof(float));
            ref0 = (double *)malloc(cd * sizeof(double));
            ref1 = (double *)malloc(st->C * sizeof(double));
            st->ours_mu = alloc_shared(st->D * 4u);
            st->ours_prec = alloc_shared(dd * 4u);
            st->ours_im = alloc_shared(st->D * 4u);
            st->ours_in = alloc_shared(cd * 4u);
            st->ours_out0 = alloc_shared(cd * 4u);
            st->ours_out1 = alloc_shared(st->C * 4u);
            if (!st->base_mu || !st->base_prec || !st->base_im ||
                !st->base_inv_sqrt_im || !st->base_in || !st->base_out0 ||
                !st->base_out1 || !st->base_ws || !ref0 || !ref1 ||
                !st->ours_mu || !st->ours_prec || !st->ours_im || !st->ours_in ||
                !st->ours_out0 || !st->ours_out1) {
                free(ref0); free(ref1);
                snprintf(message, message_size, "OOM preparing hmc_mvn");
                mcmcvs_release(st);
                return BM_ERR_MEMORY;
            }
            make_spd_prec(st->D, &rng, st->base_prec);
            for (uint32_t j = 0u; j < st->D; j++) {
                st->base_mu[j] = (float)(0.25 * rng_norm(&rng));
                st->base_im[j] = (float)(0.8 + 0.4 * rng_u01(&rng));
                st->base_inv_sqrt_im[j] = 1.0f / sqrtf(st->base_im[j]);
            }
            for (size_t i = 0u; i < cd; i++)
                st->base_in[i] = (float)(0.4 * rng_norm(&rng));
            memcpy(st->ours_mu.contents, st->base_mu, st->D * 4u);
            memcpy(st->ours_prec.contents, st->base_prec, dd * 4u);
            memcpy(st->ours_im.contents, st->base_im, st->D * 4u);
            memcpy(st->ours_in.contents, st->base_in, cd * 4u);

            st->mdesc = (bm_mcmc_model_desc){BM_MCMC_MODEL_MVN_PREC, st->D, 0u,
                                             0u, 0.0f, 0.0f, 0.0f, 0.0f};
            st->gmodel = (bm_mcmc_gpu_model){(__bridge void *)st->ours_mu, 0u,
                                             (__bridge void *)st->ours_prec, 0u,
                                             NULL, 0u, NULL, 0u, NULL, 0u, NULL,
                                             0u, NULL, 0u};
            st->hmc_p = (bm_mcmc_hmc_params){st->C, st->draws, 0u, st->L,
                                             st->step_size, 0.65f, st->seed, 0u,
                                             0u};
            ref_hmc_mvn_f64(st->C, st->D, st->draws, st->L, st->step_size,
                            st->seed, st->base_mu, st->base_prec, st->base_im,
                            st->base_in, ref0, ref1);
            st->has_mpsg = build_mpsg_hmc_mvn(st);
        } else if (kind == MVS_HETERO_HMC_LOGREG) {
            const size_t cd = (size_t)st->C * st->D;
            const size_t nd = (size_t)st->N_data * st->D;
            const size_t cn = (size_t)st->C * st->N_data;
            const uint64_t est_ram = (uint64_t)(cd * 10u + nd * 4u + cn * 4u) * 4ull;
            if (est_ram > MCMCVS_MAX_RAM_BYTES) {
                snprintf(message, message_size, "size exceeds 6 GiB RAM cap");
                mcmcvs_release(st);
                return BM_ERR_RANGE;
            }
            st->step_size = 0.015f;
            st->prior_prec = 1.0f;
            st->seed = 12002ull;
            st->base_x = (float *)malloc(nd * sizeof(float));
            st->base_y = (float *)malloc(st->N_data * sizeof(float));
            st->base_in = (float *)malloc(cd * sizeof(float));
            st->base_out0 = (float *)malloc(cd * sizeof(float));
            st->base_out1 = (float *)malloc(st->C * sizeof(float));
            st->base_ws = (float *)malloc(
                (5u * cd + 2u * cn + 4u * (size_t)st->C) * sizeof(float));
            ref0 = (double *)malloc(cd * sizeof(double));
            ref1 = (double *)malloc(st->C * sizeof(double));
            st->ours_x = alloc_shared(nd * 4u);
            st->ours_y = alloc_shared(st->N_data * 4u);
            st->ours_in = alloc_shared(cd * 4u);
            st->ours_out0 = alloc_shared(cd * 4u);
            st->ours_out1 = alloc_shared(st->C * 4u);
            if (!st->base_x || !st->base_y || !st->base_in || !st->base_out0 ||
                !st->base_out1 || !st->base_ws || !ref0 || !ref1 ||
                !st->ours_x || !st->ours_y || !st->ours_in || !st->ours_out0 ||
                !st->ours_out1) {
                free(ref0); free(ref1);
                snprintf(message, message_size, "OOM preparing hmc_logreg");
                mcmcvs_release(st);
                return BM_ERR_MEMORY;
            }
            const double xsc = 0.25 / sqrt((double)st->D);
            for (size_t i = 0u; i < nd; i++)
                st->base_x[i] = (float)(xsc * rng_norm(&rng));
            for (uint32_t i = 0u; i < st->N_data; i++)
                st->base_y[i] = (i & 1u) ? 1.0f : 0.0f;
            for (size_t i = 0u; i < cd; i++)
                st->base_in[i] = (float)(0.15 * rng_norm(&rng));
            memcpy(st->ours_x.contents, st->base_x, nd * 4u);
            memcpy(st->ours_y.contents, st->base_y, st->N_data * 4u);
            memcpy(st->ours_in.contents, st->base_in, cd * 4u);

            st->mdesc = (bm_mcmc_model_desc){BM_MCMC_MODEL_BAYES_LOGREG,
                                             st->D, st->N_data, 0u,
                                             st->prior_prec, 0.0f, 0.0f, 0.0f};
            st->gmodel = (bm_mcmc_gpu_model){NULL, 0u, NULL, 0u,
                                             (__bridge void *)st->ours_x, 0u,
                                             (__bridge void *)st->ours_y, 0u,
                                             NULL, 0u, NULL, 0u, NULL, 0u};
            st->hmc_p = (bm_mcmc_hmc_params){st->C, st->draws, 0u, st->L,
                                             st->step_size, 0.65f, st->seed, 0u,
                                             0u};
            ms = ref_hmc_logreg_f64(st->C, st->D, st->N_data, st->draws, st->L,
                                    st->step_size, st->prior_prec, st->seed,
                                    st->base_x, st->base_y, st->base_in, ref0,
                                    ref1);
            if (ms != BM_OK) {
                free(ref0); free(ref1);
                snprintf(message, message_size, "OOM in hmc_logreg reference");
                mcmcvs_release(st);
                return ms;
            }
            st->has_mpsg = build_mpsg_hmc_logreg(st);
        } else if (kind == MVS_HETERO_NUTS) {
            const size_t cd = (size_t)st->C * st->D;
            const size_t dd = (size_t)st->D * st->D;
            const size_t per_t =
                (16u + 2u * (size_t)st->max_depth) * (size_t)st->D;
            const uint64_t est_ram =
                (uint64_t)(cd * 6u + dd * 4u +
                           (size_t)MCMCVS_CPU_THREADS * per_t) *
                4ull;
            if (est_ram > MCMCVS_MAX_RAM_BYTES) {
                snprintf(message, message_size, "size exceeds 6 GiB RAM cap");
                mcmcvs_release(st);
                return BM_ERR_RANGE;
            }
            st->step_size = 0.14f;
            st->seed = 12003ull;
            st->base_mu = (float *)malloc(st->D * sizeof(float));
            st->base_prec = (float *)malloc(dd * sizeof(float));
            st->base_in = (float *)malloc(cd * sizeof(float));
            st->base_out0 = (float *)malloc(cd * sizeof(float));
            st->base_out1 = (float *)malloc(st->C * sizeof(float));
            st->base_u32_out = (uint32_t *)malloc(st->C * sizeof(uint32_t));
            st->base_ws = (float *)malloc((size_t)MCMCVS_CPU_THREADS * per_t *
                                          sizeof(float));
            ref0 = (double *)malloc(cd * sizeof(double));
            ref1 = (double *)malloc(st->C * sizeof(double));
            ref_u32 = (uint32_t *)malloc(st->C * sizeof(uint32_t));
            st->ours_mu = alloc_shared(st->D * 4u);
            st->ours_prec = alloc_shared(dd * 4u);
            st->ours_in = alloc_shared(cd * 4u);
            st->ours_out0 = alloc_shared(cd * 4u);
            st->ours_out1 = alloc_shared(st->C * 4u);
            st->ours_out2 = alloc_shared(st->C * 4u);
            if (!st->base_mu || !st->base_prec || !st->base_in ||
                !st->base_out0 || !st->base_out1 || !st->base_u32_out ||
                !st->base_ws || !ref0 || !ref1 || !ref_u32 || !st->ours_mu ||
                !st->ours_prec || !st->ours_in || !st->ours_out0 ||
                !st->ours_out1 || !st->ours_out2) {
                free(ref0); free(ref1); free(ref_u32);
                snprintf(message, message_size, "OOM preparing nuts");
                mcmcvs_release(st);
                return BM_ERR_MEMORY;
            }
            make_spd_prec(st->D, &rng, st->base_prec);
            for (uint32_t j = 0u; j < st->D; j++)
                st->base_mu[j] = (float)(0.2 * rng_norm(&rng));
            for (size_t i = 0u; i < cd; i++)
                st->base_in[i] = (float)(0.35 * rng_norm(&rng));
            memcpy(st->ours_mu.contents, st->base_mu, st->D * 4u);
            memcpy(st->ours_prec.contents, st->base_prec, dd * 4u);
            memcpy(st->ours_in.contents, st->base_in, cd * 4u);

            st->mdesc = (bm_mcmc_model_desc){BM_MCMC_MODEL_MVN_PREC, st->D, 0u,
                                             0u, 0.0f, 0.0f, 0.0f, 0.0f};
            st->gmodel = (bm_mcmc_gpu_model){(__bridge void *)st->ours_mu, 0u,
                                             (__bridge void *)st->ours_prec, 0u,
                                             NULL, 0u, NULL, 0u, NULL, 0u, NULL,
                                             0u, NULL, 0u};
            st->nuts_p = (bm_mcmc_nuts_params){st->C, st->draws, 0u,
                                               st->max_depth, st->step_size,
                                               0.80f, 1000.0f, st->seed, 0u, 0u};
            ms = ref_nuts_mvn_f64(st->C, st->D, st->draws, st->max_depth,
                                  st->step_size, st->seed, st->base_mu,
                                  st->base_prec, st->base_in, ref0, ref1,
                                  ref_u32);
            if (ms != BM_OK) {
                free(ref0); free(ref1); free(ref_u32);
                snprintf(message, message_size, "OOM in nuts reference");
                mcmcvs_release(st);
                return ms;
            }
            st->has_mpsg = 0;
        } else if (kind == MVS_GPU_SVGD) {
            const size_t md = (size_t)st->M_part * st->D;
            const size_t mm = (size_t)st->M_part * st->M_part;
            const size_t dd = (size_t)st->D * st->D;
            const uint64_t est_ram = (uint64_t)(mm * 3u + md * 12u) * 4ull;
            if (est_ram > MCMCVS_MAX_RAM_BYTES) {
                snprintf(message, message_size, "size exceeds 6 GiB RAM cap");
                mcmcvs_release(st);
                return BM_ERR_RANGE;
            }
            st->step_size = 0.12f;
            st->svgd_h = 0.0f; // dynamic median heuristic!
            st->base_mu = (float *)malloc(st->D * sizeof(float));
            st->base_prec = (float *)malloc(dd * sizeof(float));
            st->base_in = (float *)malloc(md * sizeof(float));
            st->base_out0 = (float *)malloc(md * sizeof(float));
            st->base_ws = (float *)malloc(
                (5u * md + mm + 2u * (size_t)st->M_part + 8192u) * sizeof(float));
            ref0 = (double *)malloc(md * sizeof(double));
            st->ours_mu = alloc_shared(st->D * 4u);
            st->ours_prec = alloc_shared(dd * 4u);
            st->ours_in = alloc_shared(md * 4u);
            st->ours_out0 = alloc_shared(md * 4u);
            if (!st->base_mu || !st->base_prec || !st->base_in ||
                !st->base_out0 || !st->base_ws || !ref0 || !st->ours_mu ||
                !st->ours_prec || !st->ours_in || !st->ours_out0) {
                free(ref0);
                snprintf(message, message_size, "OOM preparing svgd");
                mcmcvs_release(st);
                return BM_ERR_MEMORY;
            }
            make_spd_prec(st->D, &rng, st->base_prec);
            for (uint32_t j = 0u; j < st->D; j++)
                st->base_mu[j] = (float)(0.25 * rng_norm(&rng));
            for (size_t i = 0u; i < md; i++)
                st->base_in[i] = (float)(1.4 * rng_norm(&rng));
            memcpy(st->ours_mu.contents, st->base_mu, st->D * 4u);
            memcpy(st->ours_prec.contents, st->base_prec, dd * 4u);
            memcpy(st->ours_in.contents, st->base_in, md * 4u);

            st->mdesc = (bm_mcmc_model_desc){BM_MCMC_MODEL_MVN_PREC, st->D, 0u,
                                             0u, 0.0f, 0.0f, 0.0f, 0.0f};
            st->gmodel = (bm_mcmc_gpu_model){(__bridge void *)st->ours_mu, 0u,
                                             (__bridge void *)st->ours_prec, 0u,
                                             NULL, 0u, NULL, 0u, NULL, 0u, NULL,
                                             0u, NULL, 0u};
            st->svgd_p = (bm_mcmc_svgd_params){st->M_part, st->iters,
                                               st->step_size, st->svgd_h,
                                               BM_MCMC_SVGD_OPT_RMSPROP, 0.9f,
                                               1e-6f, 0u, 0u};
            ms = ref_svgd_mvn_f64(st->M_part, st->D, st->iters, st->step_size,
                                  st->svgd_h, st->base_mu, st->base_prec,
                                  st->base_in, ref0);
            if (ms != BM_OK) {
                free(ref0);
                snprintf(message, message_size, "OOM in svgd reference");
                mcmcvs_release(st);
                return ms;
            }
            st->has_mpsg = build_mpsg_svgd(st);
        } else if (kind == MVS_GPU_PT_MALA) {
            const size_t cr = (size_t)st->C * st->R_rep;
            const size_t crd = cr * st->D;
            const size_t kd = (size_t)st->K_gmm * st->D;
            const size_t f_str = 2u * (size_t)st->R_rep * st->D +
                                 3u * (size_t)st->D + 2u * (size_t)st->R_rep;
            const uint64_t est_ram =
                (uint64_t)(crd * 6u + kd * 4u +
                           (size_t)MCMCVS_CPU_THREADS * f_str) *
                4ull;
            if (est_ram > MCMCVS_MAX_RAM_BYTES) {
                snprintf(message, message_size, "size exceeds 6 GiB RAM cap");
                mcmcvs_release(st);
                return BM_ERR_RANGE;
            }
            st->step_size = 0.22f;
            st->min_beta = 0.05f;
            st->seed = 12005ull;
            st->base_gm = (float *)malloc(kd * sizeof(float));
            st->base_giv = (float *)malloc(st->K_gmm * sizeof(float));
            st->base_glw = (float *)malloc(st->K_gmm * sizeof(float));
            st->base_betas = (float *)malloc(st->R_rep * sizeof(float));
            st->base_pt_steps = (float *)malloc(st->R_rep * sizeof(float));
            st->base_in = (float *)malloc(crd * sizeof(float));
            st->base_out0 = (float *)malloc(crd * sizeof(float));
            st->base_out1 = (float *)malloc(cr * sizeof(float));
            st->base_out2 = (float *)malloc((st->R_rep - 1u) * sizeof(float));
            st->base_ws = (float *)malloc((size_t)MCMCVS_CPU_THREADS * f_str *
                                          sizeof(float));
            st->base_u32_ws = (uint32_t *)malloc(
                (size_t)MCMCVS_CPU_THREADS * 2u * st->R_rep * sizeof(uint32_t));
            st->base_f64_ws = (double *)malloc(
                2u * (size_t)MCMCVS_CPU_THREADS * st->R_rep * sizeof(double));
            ref0 = (double *)malloc(crd * sizeof(double));
            ref1 = (double *)malloc(cr * sizeof(double));
            ref2 = (double *)malloc((st->R_rep - 1u) * sizeof(double));
            st->ours_gm = alloc_shared(kd * 4u);
            st->ours_giv = alloc_shared(st->K_gmm * 4u);
            st->ours_glw = alloc_shared(st->K_gmm * 4u);
            st->ours_in = alloc_shared(crd * 4u);
            st->ours_out0 = alloc_shared(crd * 4u);
            st->ours_out1 = alloc_shared(cr * 4u);
            st->ours_out2 = alloc_shared((st->R_rep - 1u) * 4u);
            if (!st->base_gm || !st->base_giv || !st->base_glw ||
                !st->base_betas || !st->base_pt_steps || !st->base_in ||
                !st->base_out0 || !st->base_out1 || !st->base_out2 ||
                !st->base_ws || !st->base_u32_ws || !st->base_f64_ws || !ref0 ||
                !ref1 || !ref2 || !st->ours_gm || !st->ours_giv ||
                !st->ours_glw || !st->ours_in || !st->ours_out0 ||
                !st->ours_out1 || !st->ours_out2) {
                free(ref0); free(ref1); free(ref2);
                snprintf(message, message_size, "OOM preparing pt_mala");
                mcmcvs_release(st);
                return BM_ERR_MEMORY;
            }
            for (size_t i = 0u; i < kd; i++)
                st->base_gm[i] = (float)(1.2 * rng_norm(&rng));
            for (uint32_t k = 0u; k < st->K_gmm; k++) {
                st->base_giv[k] = 0.8f + 0.25f * (float)k;
                st->base_glw[k] = -0.15f * (float)k;
            }
            st->base_betas[0] = 1.0f;
            for (uint32_t r = 1u; r < st->R_rep; r++) {
                st->base_betas[r] =
                    expf(logf(st->min_beta) *
                         ((float)r / (float)(st->R_rep - 1u)));
            }
            for (uint32_t r = 0u; r < st->R_rep; r++)
                st->base_pt_steps[r] =
                    st->step_size / sqrtf(st->base_betas[r]);
            for (size_t i = 0u; i < crd; i++)
                st->base_in[i] = (float)(0.5 * rng_norm(&rng));
            memcpy(st->ours_gm.contents, st->base_gm, kd * 4u);
            memcpy(st->ours_giv.contents, st->base_giv, st->K_gmm * 4u);
            memcpy(st->ours_glw.contents, st->base_glw, st->K_gmm * 4u);
            memcpy(st->ours_in.contents, st->base_in, crd * 4u);

            st->mdesc = (bm_mcmc_model_desc){BM_MCMC_MODEL_GMM, st->D, 0u,
                                             st->K_gmm, 0.0f, 0.0f, 0.0f, 0.0f};
            st->gmodel = (bm_mcmc_gpu_model){
                NULL, 0u, NULL, 0u, NULL, 0u, NULL, 0u,
                (__bridge void *)st->ours_gm, 0u,
                (__bridge void *)st->ours_giv, 0u,
                (__bridge void *)st->ours_glw, 0u};
            st->pt_p = (bm_mcmc_pt_mala_params){
                st->C, st->R_rep, st->steps, 0u, 1u, st->step_size,
                st->min_beta, st->seed, 0u, 0u};
            ms = ref_pt_mala_gmm_f64(st->C, st->R_rep, st->D, st->steps,
                                     st->K_gmm, st->step_size, st->min_beta,
                                     st->seed, st->base_gm, st->base_giv,
                                     st->base_glw, st->base_in, ref0, ref1,
                                     ref2);
            if (ms != BM_OK) {
                free(ref0); free(ref1); free(ref2);
                snprintf(message, message_size, "OOM in pt_mala reference");
                mcmcvs_release(st);
                return ms;
            }
            st->has_mpsg = build_mpsg_pt_mala(st);
        } else {
            // MVS_HETERO_DIAG
            const size_t csd = (size_t)st->C * (size_t)st->S_draws * st->D;
            const uint64_t est_ram = (uint64_t)csd * 4ull * 3ull;
            if (est_ram > MCMCVS_MAX_RAM_BYTES) {
                snprintf(message, message_size, "size exceeds 6 GiB RAM cap");
                mcmcvs_release(st);
                return BM_ERR_RANGE;
            }
            const uint32_t N = st->S_draws / 2u;
            st->diag_fft_len = next_pow2_u32(2u * N);
            st->diag_fft_log2 = (uint32_t)__builtin_ctz(st->diag_fft_len);
            st->vdsp_fft =
                vDSP_create_fftsetup(st->diag_fft_log2, kFFTRadix2);
            st->base_in = (float *)malloc(csd * sizeof(float));
            st->base_out0 = (float *)malloc(st->D * sizeof(float));
            st->base_out1 = (float *)malloc(st->D * sizeof(float));
            st->base_out2 = (float *)malloc(st->D * sizeof(float));
            st->base_out3 = (float *)malloc(st->D * sizeof(float));
            const size_t f_str = 2u * (size_t)st->diag_fft_len;
            const size_t d_str =
                (size_t)(st->diag_fft_len / 2u + 1u) + 4u * (size_t)st->C;
            st->base_ws = (float *)malloc((size_t)MCMCVS_CPU_THREADS * f_str *
                                          sizeof(float));
            st->base_f64_ws = (double *)malloc(
                (size_t)MCMCVS_CPU_THREADS * d_str * sizeof(double));
            ref0 = (double *)malloc(st->D * sizeof(double));
            ref1 = (double *)malloc(st->D * sizeof(double));
            ref2 = (double *)malloc(st->D * sizeof(double));
            ref3 = (double *)malloc(st->D * sizeof(double));
            st->ours_in = alloc_shared(csd * 4u);
            st->ours_out0 = alloc_shared(st->D * 4u);
            st->ours_out1 = alloc_shared(st->D * 4u);
            st->ours_out2 = alloc_shared(st->D * 4u);
            st->ours_out3 = alloc_shared(st->D * 4u);
            if (!st->vdsp_fft || !st->base_in || !st->base_out0 ||
                !st->base_out1 || !st->base_out2 || !st->base_out3 ||
                !st->base_ws || !st->base_f64_ws || !ref0 || !ref1 || !ref2 ||
                !ref3 || !st->ours_in || !st->ours_out0 || !st->ours_out1 ||
                !st->ours_out2 || !st->ours_out3) {
                free(ref0); free(ref1); free(ref2); free(ref3);
                snprintf(message, message_size, "OOM preparing diagnostics");
                mcmcvs_release(st);
                return BM_ERR_MEMORY;
            }
            // Deterministic parallel AR(1) + white noise chain generator.
            dispatch_queue_t dq =
                dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0);
            dispatch_apply(st->C, dq, ^(size_t c) {
                uint64_t ls = 120999ull + (uint64_t)c * 7919ull;
                float *cb = st->base_in + c * (size_t)st->S_draws * st->D;
                for (uint32_t d = 0u; d < st->D; d++) {
                    double phi = 0.05 * (double)(d % 15u);
                    double sig = sqrt(1.0 - phi * phi);
                    double x = rng_norm(&ls);
                    double off = 2.0 + 0.05 * (double)(d % 32u);
                    for (uint32_t s = 0u; s < st->S_draws; s++) {
                        x = phi * x + sig * rng_norm(&ls);
                        cb[(size_t)s * st->D + d] = (float)(off + x);
                    }
                }
            });
            memcpy(st->ours_in.contents, st->base_in, csd * 4u);
            st->diag_p = (bm_mcmc_diag_params){st->C, st->S_draws, st->D, 0u, 0u};
            ms = ref_diag_f64(st->base_in, st->C, st->S_draws, st->D, ref0,
                              ref1, ref2, ref3);
            if (ms != BM_OK) {
                free(ref0); free(ref1); free(ref2); free(ref3);
                snprintf(message, message_size, "OOM in diagnostics reference");
                mcmcvs_release(st);
                return ms;
            }
            st->has_mpsg = build_mpsg_diag(st);
        }

        // Run OURS once and verify 100% of outputs (honoring --corrupt ours).
        bm_mcmc_nuts_info nuts_vinfo;
        memset(&nuts_vinfo, 0, sizeof nuts_vinfo);
        ms = run_ours_once_info(st, kind == MVS_HETERO_NUTS ? &nuts_vinfo : NULL);
        if (ms != BM_OK) {
            free(ref0); free(ref1); free(ref2); free(ref3); free(ref_u32);
            snprintf(message, message_size, "ours execution failed (%d)",
                     (int)ms);
            mcmcvs_release(st);
            return ms;
        }
        float *o0 = (float *)st->ours_out0.contents;
        const float *o1 = st->ours_out1 ? (const float *)st->ours_out1.contents : NULL;
        const float *o2 = st->ours_out2 ? (const float *)st->ours_out2.contents : NULL;
        const float *o3 = st->ours_out3 ? (const float *)st->ours_out3.contents : NULL;
        const uint32_t *ou32 =
            st->ours_out2 ? (const uint32_t *)st->ours_out2.contents : NULL;
        if (request->corrupt == VS_OURS) o0[0] = NAN;
        verify_outputs(st, o0, o1, o2, o3, ou32, ref0, ref1, ref2, ref3,
                       ref_u32, &pair->check_pass[VS_OURS],
                       pair->check[VS_OURS], sizeof pair->check[VS_OURS]);

        // Enumerate, verify, and trial all base candidates; pick fastest passing!
        mcmcvs_cand cands[MCMCVS_MAX_CANDS];
        int ncands = 0;
        if (kind == MVS_GPU_HMC_MVN) {
            cands[ncands++] = MC_ACC_CBLAS;
            cands[ncands++] = MC_GCD_10C;
        } else if (kind == MVS_HETERO_HMC_LOGREG) {
            cands[ncands++] = MC_ACC_CBLAS;
        } else if (kind == MVS_HETERO_NUTS) {
            cands[ncands++] = MC_GCD_10C;
            cands[ncands++] = MC_ACC_CBLAS;
            cands[ncands++] = MC_CPU_1T;
        } else if (kind == MVS_GPU_SVGD) {
            cands[ncands++] = MC_ACC_CBLAS;
        } else if (kind == MVS_GPU_PT_MALA) {
            cands[ncands++] = MC_GCD_10C;
        } else {
            cands[ncands++] = MC_VDSP_10C;
            cands[ncands++] = MC_VDSP_1T;
        }
        if (st->has_mpsg) {
            cands[ncands++] = MC_MPSG_L1;
            cands[ncands++] = MC_MPSG_L0;
            cands[ncands++] = MC_MPSG_EX_L1;
            cands[ncands++] = MC_MPSG_EX_L0;
        }

        double best_shown = INFINITY;
        int best_idx = -1;
        int best_pass = 0;
        char best_chk[160] = "no passing baseline";
        size_t tpos = 0u;
        pair->trials[0] = '\0';

        for (int ci = 0; ci < ncands; ci++) {
            mcmcvs_cand c = cands[ci];
            const uint64_t vt0 = bm_cpu_now_ns();
            bm_status bs = run_base_cand(st, c);
            const uint64_t verify_ns = bm_cpu_now_ns() - vt0;
            int c_pass = 0;
            char c_chk[160] = "failed";
            if (bs == BM_OK) {
                float *b0 = is_mpsg_cand(c) ? (float *)st->mg_out0.contents
                                            : st->base_out0;
                const float *b1 =
                    is_mpsg_cand(c)
                        ? (st->mg_out1 ? (const float *)st->mg_out1.contents : NULL)
                        : st->base_out1;
                const float *b2 =
                    is_mpsg_cand(c)
                        ? (st->mg_out2 ? (const float *)st->mg_out2.contents : NULL)
                        : st->base_out2;
                const float *b3 =
                    is_mpsg_cand(c)
                        ? (st->mg_out3 ? (const float *)st->mg_out3.contents : NULL)
                        : st->base_out3;
                if (request->corrupt == VS_BASE) b0[0] = NAN;
                verify_outputs(st, b0, b1, b2, b3, st->base_u32_out, ref0, ref1,
                               ref2, ref3, ref_u32, &c_pass, c_chk,
                               sizeof c_chk);
            }

            double med_ns = INFINITY;
            if (bs == BM_OK && (c_pass || request->corrupt == VS_BASE)) {
                if (verify_ns >= 500000000ull) {
                    med_ns = (double)verify_ns;
                } else {
                    uint64_t w0 = bm_cpu_now_ns();
                    int w_runs = 0;
                    while (w_runs < 1 ||
                           (bm_cpu_now_ns() - w0 < MCMCVS_TRIAL_WARM_NS &&
                            w_runs < 3)) {
                        if (run_base_cand(st, c) != BM_OK) break;
                        w_runs++;
                    }
                    double samples[MCMCVS_TRIAL_SAMPLES];
                    int ok_s = 1;
                    for (int r = 0; r < MCMCVS_TRIAL_SAMPLES; r++) {
                        uint64_t t0 = bm_cpu_now_ns();
                        if (run_base_cand(st, c) != BM_OK) { ok_s = 0; break; }
                        samples[r] = (double)(bm_cpu_now_ns() - t0);
                    }
                    if (ok_s) {
                        qsort(samples, MCMCVS_TRIAL_SAMPLES, sizeof(double),
                              cmp_double);
                        med_ns = samples[MCMCVS_TRIAL_SAMPLES / 2];
                    }
                }
            }

            const char *cname = cand_name(kind, c);
            if (tpos + 32u < sizeof pair->trials) {
                int nwr = snprintf(pair->trials + tpos,
                                   sizeof pair->trials - tpos, "%s%s=%.4g",
                                   tpos > 0u ? " " : "", cname,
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

        free(ref0); free(ref1); free(ref2); free(ref3); free(ref_u32);

        if (best_idx < 0) {
            snprintf(message, message_size, "no baseline candidate succeeded");
            mcmcvs_release(st);
            return BM_ERR_UNSUPPORTED;
        }
        st->base_cand = cands[best_idx];
        snprintf(pair->base_call, sizeof pair->base_call, "%s",
                 cand_name(kind, st->base_cand));
        pair->check_pass[VS_BASE] = best_pass;
        snprintf(pair->check[VS_BASE], sizeof pair->check[VS_BASE], "%s",
                 best_chk);

        // Ideal memory bytes (one pass over inputs + outputs) and arithmetic FLOPs.
        if (kind == MVS_GPU_HMC_MVN) {
            double evals = 1.0 + (double)st->draws * (double)st->L;
            pair->bytes = (double)st->C * (double)st->D * 8.0 +
                          (double)st->D * (double)st->D * 4.0 +
                          (double)st->C * 4.0;
            pair->flops = (double)st->C *
                          (2.0 * (double)st->D * (double)st->D +
                           14.0 * (double)st->D) *
                          evals;
        } else if (kind == MVS_HETERO_HMC_LOGREG) {
            double evals = 1.0 + (double)st->draws * (double)st->L;
            pair->bytes = (double)st->N_data * (double)st->D * 4.0 +
                          (double)st->C * (double)st->D * 8.0 +
                          (double)st->N_data * 4.0;
            pair->flops = 4.0 * (double)st->C * (double)st->N_data *
                          (double)st->D * evals;
        } else if (kind == MVS_HETERO_NUTS) {
            double avg_lf =
                nuts_vinfo.mean_leapfrog_steps > 0.0
                    ? nuts_vinfo.mean_leapfrog_steps
                    : (double)(1u << (st->max_depth > 1u ? st->max_depth - 1u
                                                         : 1u));
            pair->bytes = (double)st->C * (double)st->D * 8.0 +
                          (double)st->D * (double)st->D * 4.0 +
                          (double)st->C * 8.0;
            pair->flops = (double)st->C * (double)st->draws * avg_lf *
                          (2.0 * (double)st->D * (double)st->D +
                           20.0 * (double)st->D);
        } else if (kind == MVS_GPU_SVGD) {
            pair->bytes = (double)st->M_part * (double)st->D * 8.0 +
                          (double)st->D * (double)st->D * 4.0;
            pair->flops = (double)st->iters *
                          (4.0 * (double)st->M_part * (double)st->M_part *
                               (double)st->D +
                           2.0 * (double)st->M_part * (double)st->D *
                               (double)st->D);
        } else if (kind == MVS_GPU_PT_MALA) {
            pair->bytes = (double)st->C * (double)st->R_rep * (double)st->D *
                              8.0 +
                          (double)st->K_gmm * (double)st->D * 4.0;
            pair->flops = (double)st->C * (double)st->R_rep *
                          (double)(st->steps + 1u) *
                          (4.0 * (double)st->K_gmm * (double)st->D +
                           16.0 * (double)st->D);
        } else {
            const uint32_t L = st->diag_fft_len;
            const double logl = (double)st->diag_fft_log2;
            pair->bytes =
                (double)st->C * (double)st->S_draws * (double)st->D * 4.0 +
                (double)st->D * 16.0;
            pair->flops = (double)st->D *
                          ((double)st->C * 5.0 * (double)L * logl +
                           5.0 * (double)L * logl +
                           4.0 * (double)st->C * (double)st->S_draws);
        }
        pair->calls = 1u;
        pair->state = st;
        pair->sample = mcmcvs_sample;
        pair->release = mcmcvs_release;
        return BM_OK;
    }
}
