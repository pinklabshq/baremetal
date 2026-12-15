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

#include <baremetal/opt.h>
#include <baremetal/status.h>
#include <baremetal/timing.h>

#define OPT_VS_TRIAL_SAMPLES 5
#define OPT_VS_TRIAL_WARM_NS 10000000ull
#define OPT_VS_SPIN_TIMEOUT_NS 20000000000ull
#define OPT_VS_CPU_PARTS 10u

typedef enum opt_vs_case {
    OPT_VS_GPU_KALMAN_F32 = 0,
    OPT_VS_HETERO_KALMAN_F32 = 1,
    OPT_VS_GPU_QP_F32 = 2,
    OPT_VS_HETERO_QP_F32 = 3,
    OPT_VS_CPU_NNLS_F64 = 4,
    OPT_VS_GPU_LBFGSB_F32 = 5,
} opt_vs_case;

typedef enum opt_cand_kind {
    OPT_CAND_KALMAN_ACCEL_CBLAS = 0,
    OPT_CAND_KALMAN_ACCEL_VDSP = 1,
    OPT_CAND_KALMAN_MPSG = 2,
    OPT_CAND_QP_ACCEL_SPOTRS = 3,
    OPT_CAND_QP_ACCEL_STRSV = 4,
    OPT_CAND_QP_MPSG = 5,
    OPT_CAND_NNLS_ACCEL_BPP_POTRF = 6,
    OPT_CAND_NNLS_ACCEL_BPP_DPOSV = 7,
    OPT_CAND_NNLS_ACCEL_LH = 8,
    OPT_CAND_LBFGSB_ACCEL_VFORCE = 9,
    OPT_CAND_LBFGSB_ACCEL_VFORCE_GCD = 10,
    OPT_CAND_LBFGSB_MPSG = 11,
} opt_cand_kind;

static id<MTLDevice> g_opt_dev;
static id<MTLCommandQueue> g_opt_queue;
static id<MTLSharedEvent> g_opt_ev;
static uint64_t g_opt_sig;

static bm_status open_opt_metal(char *message, size_t message_size)
{
    if (g_opt_dev != nil) {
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
    g_opt_dev = dev;
    g_opt_queue = q;
    g_opt_ev = ev;
    return BM_OK;
}

static uint64_t opt_splitmix64(uint64_t *s)
{
    uint64_t z = (*s += 0x9e3779b97f4a7c15ull);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    return z ^ (z >> 31);
}

static double opt_rng_u01(uint64_t *s)
{
    return (double)(opt_splitmix64(s) >> 11) * 0x1.0p-53;
}

static double opt_rng_sym(uint64_t *s)
{
    return 2.0 * opt_rng_u01(s) - 1.0;
}

static int opt_cmp_double(const void *a, const void *b)
{
    double x = *(const double *)a;
    double y = *(const double *)b;
    return (x > y) - (x < y);
}

static double opt_median(double *a, int n)
{
    qsort(a, (size_t)n, sizeof(double), opt_cmp_double);
    return (n & 1) ? a[n / 2] : 0.5 * (a[n / 2 - 1] + a[n / 2]);
}

static double opt_shown_4g(double v)
{
    char buf[32];
    snprintf(buf, sizeof buf, "%.4g", v);
    return strtod(buf, NULL);
}

static id<MTLBuffer> opt_new_shared(size_t bytes)
{
    return [g_opt_dev newBufferWithLength:bytes > 0u ? bytes : 16u
                                  options:MTLResourceStorageModeShared];
}

static bm_status opt_wait_cb(id<MTLCommandBuffer> cb, int use_event,
                             double *gpu_ns_out)
{
    if (use_event && gpu_ns_out == NULL) {
        uint64_t sig = ++g_opt_sig;
        [cb encodeSignalEvent:g_opt_ev value:sig];
        [cb commit];
        uint64_t t0 = bm_cpu_now_ns();
        while (g_opt_ev.signaledValue < sig) {
            __asm__ volatile("yield");
            if (bm_cpu_now_ns() - t0 > OPT_VS_SPIN_TIMEOUT_NS) {
                [cb waitUntilCompleted];
                break;
            }
        }
        return cb.status == MTLCommandBufferStatusError ? BM_ERR_GPU : BM_OK;
    }
    [cb commit];
    [cb waitUntilCompleted];
    if (cb.status != MTLCommandBufferStatusCompleted) {
        return BM_ERR_GPU;
    }
    if (gpu_ns_out != NULL) {
        CFTimeInterval s = cb.GPUStartTime, e = cb.GPUEndTime;
        *gpu_ns_out = (e > s && s > 0.0) ? (e - s) * 1e9 : 0.0;
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Deterministic Problem Generators & Pure-Double Verifiers
// ---------------------------------------------------------------------------

static void fill_kalman_batch(uint32_t B, uint32_t n, uint32_t m, uint32_t T,
                              float *F, float *H, float *Q, float *R,
                              float *x0, float *P0, float *Y)
{
    const size_t nn = (size_t)n * n;
    const size_t nm = (size_t)n * m;
    const size_t mm = (size_t)m * m;
    dispatch_queue_t dq =
        dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
    dispatch_apply((size_t)OPT_VS_CPU_PARTS, dq, ^(size_t part) {
        uint32_t b0 = (uint32_t)(((uint64_t)B * part) / OPT_VS_CPU_PARTS);
        uint32_t b1 = (uint32_t)(((uint64_t)B * (part + 1u)) / OPT_VS_CPU_PARTS);
        double *xt = (double *)malloc(n * sizeof(double));
        double *xn = (double *)malloc(n * sizeof(double));
        for (uint32_t b = b0; b < b1; b++) {
            uint64_t seed = 0x1051A001ull ^ ((uint64_t)b * 0x9e3779b97f4a7c15ull);
            float *Fb = F + (size_t)b * nn;
            float *Hb = H + (size_t)b * nm;
            float *Qb = Q + (size_t)b * nn;
            float *Rb = R + (size_t)b * mm;
            float *x0b = x0 + (size_t)b * n;
            float *P0b = P0 + (size_t)b * nn;
            float *Yb = Y + (size_t)b * T * m;
            double inv_sn = 1.0 / sqrt((double)n);
            for (uint32_t i = 0u; i < n; i++) {
                for (uint32_t j = 0u; j < n; j++) {
                    Fb[(size_t)i * n + j] =
                        (float)((i == j ? 0.88 : 0.0) +
                                0.05 * opt_rng_sym(&seed) * inv_sn);
                }
                x0b[i] = (float)(0.5 * opt_rng_sym(&seed));
                xt[i] = (double)x0b[i];
            }
            for (uint32_t i = 0u; i < m; i++) {
                for (uint32_t j = 0u; j < n; j++) {
                    Hb[(size_t)i * n + j] =
                        (float)((i == j ? 1.0 : 0.0) +
                                0.15 * opt_rng_sym(&seed) * inv_sn);
                }
            }
            for (uint32_t i = 0u; i < n; i++) {
                for (uint32_t j = i; j < n; j++) {
                    float qv = (float)(i == j ? 0.08
                                              : 0.005 * opt_rng_sym(&seed) /
                                                    (double)n);
                    float pv = (float)(i == j ? 0.50
                                              : 0.02 * opt_rng_sym(&seed) /
                                                    (double)n);
                    Qb[(size_t)i * n + j] = Qb[(size_t)j * n + i] = qv;
                    P0b[(size_t)i * n + j] = P0b[(size_t)j * n + i] = pv;
                }
            }
            for (uint32_t i = 0u; i < m; i++) {
                for (uint32_t j = i; j < m; j++) {
                    float rv = (float)(i == j ? 0.12
                                              : 0.005 * opt_rng_sym(&seed) /
                                                    (double)m);
                    Rb[(size_t)i * m + j] = Rb[(size_t)j * m + i] = rv;
                }
            }
            for (uint32_t t = 0u; t < T; t++) {
                for (uint32_t i = 0u; i < n; i++) {
                    double acc = 0.2 * opt_rng_sym(&seed);
                    for (uint32_t j = 0u; j < n; j++) {
                        acc += (double)Fb[(size_t)i * n + j] * xt[j];
                    }
                    xn[i] = acc;
                }
                memcpy(xt, xn, n * sizeof(double));
                for (uint32_t i = 0u; i < m; i++) {
                    double acc = 0.25 * opt_rng_sym(&seed);
                    for (uint32_t j = 0u; j < n; j++) {
                        acc += (double)Hb[(size_t)i * n + j] * xt[j];
                    }
                    Yb[(size_t)t * m + i] = (float)acc;
                }
            }
        }
        free(xt);
        free(xn);
    });
}

static void fill_qp_batch(uint32_t B, uint32_t n, uint32_t m, float *P,
                          float *q, float *A, float *l, float *u, float *lb,
                          float *ub)
{
    const size_t nn = (size_t)n * n;
    const size_t mn = (size_t)m * n;
    dispatch_queue_t dq =
        dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
    dispatch_apply((size_t)OPT_VS_CPU_PARTS, dq, ^(size_t part) {
        uint32_t b0 = (uint32_t)(((uint64_t)B * part) / OPT_VS_CPU_PARTS);
        uint32_t b1 = (uint32_t)(((uint64_t)B * (part + 1u)) / OPT_VS_CPU_PARTS);
        double *Bm = (double *)malloc(nn * sizeof(double));
        double *xf = (double *)malloc(n * sizeof(double));
        double inv_sn = 1.0 / sqrt((double)n);
        for (uint32_t b = b0; b < b1; b++) {
            uint64_t seed = 0x1052B003ull ^ ((uint64_t)b * 0x9e3779b97f4a7c15ull);
            float *Pb = P + (size_t)b * nn;
            float *qb = q + (size_t)b * n;
            float *Ab = A + (size_t)b * mn;
            float *lb_m = l + (size_t)b * m;
            float *ub_m = u + (size_t)b * m;
            float *lbb = lb + (size_t)b * n;
            float *ubb = ub + (size_t)b * n;
            for (size_t k = 0u; k < nn; k++) {
                Bm[k] = opt_rng_sym(&seed) * inv_sn;
            }
            for (uint32_t i = 0u; i < n; i++) {
                for (uint32_t j = i; j < n; j++) {
                    double s = (i == j) ? 0.6 : 0.0;
                    for (uint32_t r = 0u; r < n; r++) {
                        s += Bm[(size_t)r * n + i] * Bm[(size_t)r * n + j];
                    }
                    Pb[(size_t)i * n + j] = Pb[(size_t)j * n + i] = (float)s;
                }
                qb[i] = (float)opt_rng_sym(&seed);
                xf[i] = 0.25 * opt_rng_sym(&seed);
                lbb[i] = (float)(xf[i] - (0.15 + 0.45 * opt_rng_u01(&seed)));
                ubb[i] = (float)(xf[i] + (0.15 + 0.45 * opt_rng_u01(&seed)));
            }
            for (uint32_t i = 0u; i < m; i++) {
                double ax = 0.0;
                for (uint32_t j = 0u; j < n; j++) {
                    float aij = (float)(opt_rng_sym(&seed) * inv_sn);
                    Ab[(size_t)i * n + j] = aij;
                    ax += (double)aij * xf[j];
                }
                if (i % 11u == 0u && i > 0u) {
                    lb_m[i] = ub_m[i] = (float)ax;
                } else if (i % 5u == 0u) {
                    lb_m[i] = -INFINITY;
                    ub_m[i] = (float)(ax + 0.08 + 0.35 * opt_rng_u01(&seed));
                } else if (i % 5u == 1u) {
                    lb_m[i] = (float)(ax - (0.08 + 0.35 * opt_rng_u01(&seed)));
                    ub_m[i] = INFINITY;
                } else {
                    lb_m[i] = (float)(ax - (0.08 + 0.40 * opt_rng_u01(&seed)));
                    ub_m[i] = (float)(ax + (0.08 + 0.40 * opt_rng_u01(&seed)));
                }
            }
        }
        free(Bm);
        free(xf);
    });
}

static void fill_nnls_f64(uint32_t m, uint32_t n, uint32_t K, double *A,
                          double *B)
{
    uint64_t seed = 0x1053C005ull;
    double inv_sm = 1.0 / sqrt((double)m);
    for (size_t i = 0u; i < (size_t)m * n; i++) {
        A[i] = opt_rng_sym(&seed) * inv_sm;
    }
    double *Xt = (double *)calloc((size_t)n * K, sizeof(double));
    for (size_t i = 0u; i < (size_t)n * K; i++) {
        if (opt_rng_u01(&seed) < 0.40) {
            Xt[i] = 0.1 + 1.5 * opt_rng_u01(&seed);
        }
    }
    cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, (int)m, (int)K,
                (int)n, 1.0, A, (int)n, Xt, (int)K, 0.0, B, (int)K);
    for (size_t i = 0u; i < (size_t)m * K; i++) {
        B[i] += 0.08 * opt_rng_sym(&seed);
    }
    free(Xt);
}

static void fill_lbfgsb_f32(uint32_t N, uint32_t D, float *X, float *y,
                            float *lb, float *ub)
{
    uint64_t s0 = 0x1054D007ull;
    double *w_true = (double *)malloc(D * sizeof(double));
    for (uint32_t j = 0u; j < D; j++) {
        w_true[j] = 0.7 * opt_rng_sym(&s0);
        lb[j] = -0.5f;
        ub[j] = 0.5f;
    }
    double inv_sd = 1.0 / sqrt((double)D);
    dispatch_queue_t dq =
        dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
    dispatch_apply((size_t)OPT_VS_CPU_PARTS, dq, ^(size_t part) {
        uint32_t i0 = (uint32_t)(((uint64_t)N * part) / OPT_VS_CPU_PARTS);
        uint32_t i1 = (uint32_t)(((uint64_t)N * (part + 1u)) / OPT_VS_CPU_PARTS);
        uint64_t seed = 0x1054E009ull ^ ((uint64_t)part * 0x9e3779b97f4a7c15ull);
        for (uint32_t i = i0; i < i1; i++) {
            float *xr = X + (size_t)i * D;
            double z = 0.0;
            for (uint32_t j = 0u; j < D; j++) {
                float v = (float)(opt_rng_sym(&seed) * inv_sd);
                xr[j] = v;
                z += (double)v * w_true[j];
            }
            double p = 1.0 / (1.0 + exp(-2.5 * z));
            y[i] = (opt_rng_u01(&seed) < p) ? 1.0f : -1.0f;
        }
    });
    free(w_true);
}

// Pure-double reference Kalman filter for all B trajectories (parallelized via GCD)
static void compute_ref_kalman_all(uint32_t B, uint32_t n, uint32_t m,
                                   uint32_t T, const float *F, const float *H,
                                   const float *Q, const float *R,
                                   const float *x0, const float *P0,
                                   const float *Y, double *ref_x,
                                   double *ref_P)
{
    const size_t nn = (size_t)n * n;
    const size_t nm = (size_t)n * m;
    const size_t mm = (size_t)m * m;
    dispatch_queue_t dq =
        dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
    dispatch_apply((size_t)OPT_VS_CPU_PARTS, dq, ^(size_t part) {
        uint32_t b0 = (uint32_t)(((uint64_t)B * part) / OPT_VS_CPU_PARTS);
        uint32_t b1 = (uint32_t)(((uint64_t)B * (part + 1u)) / OPT_VS_CPU_PARTS);
        double *Fd = (double *)malloc(nn * sizeof(double));
        double *Hd = (double *)malloc(nm * sizeof(double));
        double *Qd = (double *)malloc(nn * sizeof(double));
        double *Rd = (double *)malloc(mm * sizeof(double));
        double *P = (double *)malloc(nn * sizeof(double));
        double *T1 = (double *)malloc(nn * sizeof(double));
        double *T2 = (double *)malloc(nn * sizeof(double));
        double *A = (double *)malloc(nn * sizeof(double));
        double *PHt = (double *)malloc(nm * sizeof(double));
        double *K = (double *)malloc(nm * sizeof(double));
        double *KR = (double *)malloc(nm * sizeof(double));
        double *S = (double *)malloc(mm * sizeof(double));
        double *x = (double *)malloc(n * sizeof(double));
        double *xp = (double *)malloc(n * sizeof(double));
        double *nu = (double *)malloc(m * sizeof(double));
        for (uint32_t b = b0; b < b1; b++) {
            const float *Fb = F + (size_t)b * nn;
            const float *Hb = H + (size_t)b * nm;
            const float *Qb = Q + (size_t)b * nn;
            const float *Rb = R + (size_t)b * mm;
            const float *x0b = x0 + (size_t)b * n;
            const float *P0b = P0 + (size_t)b * nn;
            const float *Yb = Y + (size_t)b * T * m;
            double *xo = ref_x + (size_t)b * T * n;
            double *Po = ref_P + (size_t)b * nn;
            for (size_t i = 0u; i < nn; i++) {
                Fd[i] = (double)Fb[i];
                Qd[i] = (double)Qb[i];
                P[i] = (double)P0b[i];
            }
            for (size_t i = 0u; i < nm; i++) Hd[i] = (double)Hb[i];
            for (size_t i = 0u; i < mm; i++) Rd[i] = (double)Rb[i];
            for (uint32_t i = 0u; i < n; i++) x[i] = (double)x0b[i];
            for (uint32_t t = 0u; t < T; t++) {
                cblas_dgemv(CblasRowMajor, CblasNoTrans, (int)n, (int)n, 1.0,
                            Fd, (int)n, x, 1, 0.0, xp, 1);
                cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, (int)n,
                            (int)n, (int)n, 1.0, Fd, (int)n, P, (int)n, 0.0,
                            T1, (int)n);
                memcpy(P, Qd, nn * sizeof(double));
                cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans, (int)n,
                            (int)n, (int)n, 1.0, T1, (int)n, Fd, (int)n, 1.0,
                            P, (int)n);
                for (uint32_t i = 0u; i < n; i++) {
                    for (uint32_t j = i + 1u; j < n; j++) {
                        double s = 0.5 * (P[(size_t)i * n + j] +
                                          P[(size_t)j * n + i]);
                        P[(size_t)i * n + j] = P[(size_t)j * n + i] = s;
                    }
                }
                for (uint32_t i = 0u; i < m; i++) {
                    nu[i] = (double)Yb[(size_t)t * m + i];
                }
                cblas_dgemv(CblasRowMajor, CblasNoTrans, (int)m, (int)n, -1.0,
                            Hd, (int)n, xp, 1, 1.0, nu, 1);
                cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans, (int)n,
                            (int)m, (int)n, 1.0, P, (int)n, Hd, (int)n, 0.0,
                            PHt, (int)m);
                memcpy(S, Rd, mm * sizeof(double));
                cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, (int)m,
                            (int)m, (int)n, 1.0, Hd, (int)n, PHt, (int)m, 1.0,
                            S, (int)m);
                for (uint32_t i = 0u; i < m; i++) {
                    for (uint32_t j = i + 1u; j < m; j++) {
                        double s = 0.5 * (S[(size_t)i * m + j] +
                                          S[(size_t)j * m + i]);
                        S[(size_t)i * m + j] = S[(size_t)j * m + i] = s;
                    }
                }
                // Pure-double Cholesky on S [m x m]
                for (uint32_t i = 0u; i < m; i++) {
                    for (uint32_t j = 0u; j < i; j++) {
                        double s = S[(size_t)i * m + j];
                        for (uint32_t k = 0u; k < j; k++) {
                            s -= S[(size_t)i * m + k] * S[(size_t)j * m + k];
                        }
                        S[(size_t)i * m + j] = s / S[(size_t)j * m + j];
                    }
                    double d = S[(size_t)i * m + i];
                    for (uint32_t k = 0u; k < i; k++) {
                        d -= S[(size_t)i * m + k] * S[(size_t)i * m + k];
                    }
                    S[(size_t)i * m + i] = sqrt(fmax(d, 1e-30));
                }
                memcpy(K, PHt, nm * sizeof(double));
                cblas_dtrsm(CblasRowMajor, CblasRight, CblasLower, CblasTrans,
                            CblasNonUnit, (int)n, (int)m, 1.0, S, (int)m, K,
                            (int)m);
                cblas_dtrsm(CblasRowMajor, CblasRight, CblasLower, CblasNoTrans,
                            CblasNonUnit, (int)n, (int)m, 1.0, S, (int)m, K,
                            (int)m);
                memcpy(x, xp, n * sizeof(double));
                cblas_dgemv(CblasRowMajor, CblasNoTrans, (int)n, (int)m, 1.0,
                            K, (int)m, nu, 1, 1.0, x, 1);
                memcpy(xo + (size_t)t * n, x, n * sizeof(double));

                // Joseph-form covariance update
                cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, (int)n,
                            (int)n, (int)m, -1.0, K, (int)m, Hd, (int)n, 0.0,
                            A, (int)n);
                for (uint32_t i = 0u; i < n; i++) A[(size_t)i * n + i] += 1.0;
                cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, (int)n,
                            (int)n, (int)n, 1.0, A, (int)n, P, (int)n, 0.0, T1,
                            (int)n);
                cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans, (int)n,
                            (int)n, (int)n, 1.0, T1, (int)n, A, (int)n, 0.0,
                            T2, (int)n);
                cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, (int)n,
                            (int)m, (int)m, 1.0, K, (int)m, Rd, (int)m, 0.0,
                            KR, (int)m);
                cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans, (int)n,
                            (int)n, (int)m, 1.0, KR, (int)m, K, (int)m, 1.0,
                            T2, (int)n);
                for (uint32_t i = 0u; i < n; i++) {
                    for (uint32_t j = i; j < n; j++) {
                        double s = 0.5 * (T2[(size_t)i * n + j] +
                                          T2[(size_t)j * n + i]);
                        P[(size_t)i * n + j] = P[(size_t)j * n + i] = s;
                    }
                }
            }
            memcpy(Po, P, nn * sizeof(double));
        }
        free(Fd); free(Hd); free(Qd); free(Rd); free(P); free(T1); free(T2);
        free(A); free(PHt); free(K); free(KR); free(S); free(x); free(xp);
        free(nu);
    });
}

// Pure-double 100%-element QP KKT check across all B problems (parallelized via GCD)
static void verify_qp_batch_d(uint32_t B, uint32_t n, uint32_t m,
                              const float *P, const float *q, const float *A,
                              const float *l, const float *u, const float *lb,
                              const float *ub, const float *X, const float *Y,
                              int *pass_out, char *msg, size_t msg_sz)
{
    double part_p[OPT_VS_CPU_PARTS] = {0};
    double part_d[OPT_VS_CPU_PARTS] = {0};
    double part_c[OPT_VS_CPU_PARTS] = {0};
    int part_nan[OPT_VS_CPU_PARTS] = {0};
    double *pp_p = part_p, *pp_d = part_d, *pp_c = part_c;
    int *pp_nan = part_nan;
    const size_t nn = (size_t)n * n;
    const size_t mn = (size_t)m * n;
    dispatch_queue_t dq =
        dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
    dispatch_apply((size_t)OPT_VS_CPU_PARTS, dq, ^(size_t part) {
        uint32_t b0 = (uint32_t)(((uint64_t)B * part) / OPT_VS_CPU_PARTS);
        uint32_t b1 = (uint32_t)(((uint64_t)B * (part + 1u)) / OPT_VS_CPU_PARTS);
        double *aty = (double *)malloc(n * sizeof(double));
        double mp = 0.0, md = 0.0, mc = 0.0;
        int has_nan = 0;
        for (uint32_t b = b0; b < b1 && !has_nan; b++) {
            const float *Pb = P + (size_t)b * nn;
            const float *qb = q + (size_t)b * n;
            const float *Ab = A + (size_t)b * mn;
            const float *lb_m = l + (size_t)b * m;
            const float *ub_m = u + (size_t)b * m;
            const float *lbb = lb + (size_t)b * n;
            const float *ubb = ub + (size_t)b * n;
            const float *xb = X + (size_t)b * n;
            const float *yb = Y + (size_t)b * m;
            for (uint32_t j = 0u; j < n; j++) {
                if (!isfinite(xb[j])) { has_nan = 1; break; }
                aty[j] = 0.0;
            }
            if (has_nan) break;
            for (uint32_t i = 0u; i < m; i++) {
                if (!isfinite(yb[i])) { has_nan = 1; break; }
            }
            if (has_nan) break;
            double ps = 1.0, ds = 1.0, rp = 0.0, rd = 0.0, rc = 0.0;
            for (uint32_t i = 0u; i < m; i++) {
                double ax = 0.0;
                const float *ar = Ab + (size_t)i * n;
                for (uint32_t j = 0u; j < n; j++) ax += (double)ar[j] * (double)xb[j];
                if (fabs(ax) > ps) ps = fabs(ax);
                double li = (double)lb_m[i], ui = (double)ub_m[i];
                double v = 0.0;
                if (isfinite(li) && li - ax > v) v = li - ax;
                if (isfinite(ui) && ax - ui > v) v = ax - ui;
                if (v > rp) rp = v;
                double yi = (double)yb[i];
                for (uint32_t j = 0u; j < n; j++) aty[j] += yi * (double)ar[j];
                double comp = 0.0;
                if (yi > 0.0 && isfinite(ui)) comp = fabs(yi * (ax - ui));
                else if (yi < 0.0 && isfinite(li)) comp = fabs(yi * (li - ax));
                if (comp > rc) rc = comp;
            }
            for (uint32_t j = 0u; j < n; j++) {
                double xj = (double)xb[j];
                if (fabs(xj) > ps) ps = fabs(xj);
                double lo = (double)lbb[j], hi = (double)ubb[j];
                double v = 0.0;
                if (isfinite(lo) && lo - xj > v) v = lo - xj;
                if (isfinite(hi) && xj - hi > v) v = xj - hi;
                if (v > rp) rp = v;
            }
            double btol = 1e-3 * ps + 1e-4;
            for (uint32_t i = 0u; i < n; i++) {
                double px = 0.0;
                for (uint32_t j = 0u; j < n; j++) {
                    px += 0.5 * ((double)Pb[(size_t)i * n + j] +
                                 (double)Pb[(size_t)j * n + i]) *
                          (double)xb[j];
                }
                double g = px + (double)qb[i] + aty[i];
                double sc = fmax(fabs(px), fmax(fabs((double)qb[i]), fabs(aty[i])));
                if (sc > ds) ds = sc;
                double dr = fabs(g);
                double lo = (double)lbb[i], hi = (double)ubb[i];
                if (isfinite(lo) && (double)xb[i] <= lo + btol && g > 0.0) dr = 0.0;
                if (isfinite(hi) && (double)xb[i] >= hi - btol && g < 0.0) dr = 0.0;
                if (dr > rd) rd = dr;
            }
            rp /= ps;
            rd /= ds;
            rc /= (ps * ds);
            if (rp > mp) mp = rp;
            if (rd > md) md = rd;
            if (rc > mc) mc = rc;
        }
        free(aty);
        pp_p[part] = mp;
        pp_d[part] = md;
        pp_c[part] = mc;
        pp_nan[part] = has_nan;
    });
    double wp = 0.0, wd = 0.0, wc = 0.0;
    int any_nan = 0;
    for (uint32_t p = 0u; p < OPT_VS_CPU_PARTS; p++) {
        if (part_nan[p]) any_nan = 1;
        if (part_p[p] > wp) wp = part_p[p];
        if (part_d[p] > wd) wd = part_d[p];
        if (part_c[p] > wc) wc = part_c[p];
    }
    const double lim = 5e-3;
    int ok = (!any_nan && wp <= lim && wd <= lim && wc <= lim);
    *pass_out = ok;
    if (any_nan) {
        snprintf(msg, msg_sz, "non-finite x/y (bound=kkt_f32<=5e-3)");
    } else {
        snprintf(msg, msg_sz,
                 "p=%.2e d=%.2e c=%.2e (bound=kkt_f32<=5e-3, all %u)", wp, wd,
                 wc, B);
    }
}

// Pure-double 100%-element NNLS KKT check across all K columns
static void verify_nnls_f64_d(uint32_t m, uint32_t n, uint32_t K,
                              const double *A, const double *B,
                              const double *X, int *pass_out, char *msg,
                              size_t msg_sz)
{
    double *R = (double *)malloc((size_t)m * K * sizeof(double));
    double *G = (double *)malloc((size_t)n * K * sizeof(double));
    double *C = (double *)malloc((size_t)n * K * sizeof(double));
    int any_nan = 0;
    for (size_t i = 0u; i < (size_t)n * K; i++) {
        if (!isfinite(X[i])) { any_nan = 1; break; }
    }
    if (any_nan) {
        free(R); free(G); free(C);
        *pass_out = 0;
        snprintf(msg, msg_sz, "non-finite X (bound=kkt_f64<=1e-8)");
        return;
    }
    memcpy(R, B, (size_t)m * K * sizeof(double));
    cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, (int)m, (int)K,
                (int)n, 1.0, A, (int)n, X, (int)K, -1.0, R, (int)K);
    cblas_dgemm(CblasRowMajor, CblasTrans, CblasNoTrans, (int)n, (int)K,
                (int)m, 1.0, A, (int)n, R, (int)K, 0.0, G, (int)K);
    cblas_dgemm(CblasRowMajor, CblasTrans, CblasNoTrans, (int)n, (int)K,
                (int)m, 1.0, A, (int)n, B, (int)K, 0.0, C, (int)K);
    double wp = 0.0, wd = 0.0, wc = 0.0;
    for (uint32_t col = 0u; col < K; col++) {
        double cinf = 1.0, xinf = 1.0;
        for (uint32_t j = 0u; j < n; j++) {
            double xj = X[(size_t)j * K + col];
            double cj = fabs(C[(size_t)j * K + col]);
            if (fabs(xj) > xinf) xinf = fabs(xj);
            if (cj > cinf) cinf = cj;
        }
        for (uint32_t j = 0u; j < n; j++) {
            double xj = X[(size_t)j * K + col];
            double gj = G[(size_t)j * K + col];
            double pv = xj < 0.0 ? -xj : 0.0;
            double dv = gj < 0.0 ? (-gj / cinf) : 0.0;
            double cv = fabs(xj * gj) / (cinf * xinf);
            if (pv > wp) wp = pv;
            if (dv > wd) wd = dv;
            if (cv > wc) wc = cv;
        }
    }
    free(R); free(G); free(C);
    int ok = (wp <= 1e-12 && wd <= 1e-8 && wc <= 1e-8);
    *pass_out = ok;
    snprintf(msg, msg_sz, "p=%.2e d=%.2e c=%.2e (bound=kkt_f64<=1e-8)", wp, wd,
             wc);
}

// Pure-double 100%-sample Logistic Regression projected gradient + obj check
static void verify_lbfgsb_f32_d(uint32_t N, uint32_t D, double l2,
                                const float *X, const float *y,
                                const float *lb, const float *ub,
                                const float *x, double ref_f, int *pass_out,
                                char *msg, size_t msg_sz)
{
    for (uint32_t j = 0u; j < D; j++) {
        if (!isfinite(x[j])) {
            *pass_out = 0;
            snprintf(msg, msg_sz, "non-finite x (bound=pg_f32<=2e-3)");
            return;
        }
    }
    double part_f[OPT_VS_CPU_PARTS] = {0};
    double *pp_f = part_f;
    double *part_g = (double *)calloc((size_t)OPT_VS_CPU_PARTS * D, sizeof(double));
    dispatch_queue_t dq =
        dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
    dispatch_apply((size_t)OPT_VS_CPU_PARTS, dq, ^(size_t part) {
        uint32_t i0 = (uint32_t)(((uint64_t)N * part) / OPT_VS_CPU_PARTS);
        uint32_t i1 = (uint32_t)(((uint64_t)N * (part + 1u)) / OPT_VS_CPU_PARTS);
        double *gp = part_g + part * D;
        double f_loc = 0.0;
        for (uint32_t i = i0; i < i1; i++) {
            const float *xr = X + (size_t)i * D;
            double z = 0.0;
            for (uint32_t j = 0u; j < D; j++) z += (double)xr[j] * (double)x[j];
            double yi = (double)y[i];
            double m = yi * z;
            double nm = -m;
            f_loc += (nm > 0.0) ? (nm + log1p(exp(-nm))) : log1p(exp(nm));
            double sig = (nm >= 0.0) ? (1.0 / (1.0 + exp(-nm)))
                                     : (exp(nm) / (1.0 + exp(nm)));
            double d = -yi * sig;
            for (uint32_t j = 0u; j < D; j++) gp[j] += d * (double)xr[j];
        }
        pp_f[part] = f_loc;
    });
    double f = 0.0;
    double *g = (double *)calloc(D, sizeof(double));
    for (uint32_t p = 0u; p < OPT_VS_CPU_PARTS; p++) {
        f += part_f[p];
        for (uint32_t j = 0u; j < D; j++) g[j] += part_g[(size_t)p * D + j];
    }
    free(part_g);
    double inv_n = 1.0 / (double)N;
    f *= inv_n;
    double x2 = 0.0, pg = 0.0, bviol = 0.0;
    for (uint32_t j = 0u; j < D; j++) {
        double xj = (double)x[j];
        x2 += xj * xj;
        double gj = g[j] * inv_n + l2 * xj;
        double lo = (double)lb[j], hi = (double)ub[j];
        if (lo - xj > bviol) bviol = lo - xj;
        if (xj - hi > bviol) bviol = xj - hi;
        double px = xj - gj;
        if (px < lo) px = lo;
        if (px > hi) px = hi;
        double d = fabs(px - xj);
        if (d > pg) pg = d;
    }
    f += 0.5 * l2 * x2;
    free(g);
    double df = fabs(f - ref_f) / fmax(1.0, fabs(ref_f));
    int ok = (bviol <= 1e-5 && pg <= 2e-3 && df <= 1e-3);
    *pass_out = ok;
    snprintf(msg, msg_sz, "pg=%.2e df=%.2e bv=%.1e (bound=pg<=2e-3)", pg, df,
             bviol);
}

// ---------------------------------------------------------------------------
// Candidate Object & Benchmark State
// ---------------------------------------------------------------------------

@interface BMVsOptCand : NSObject
@property(nonatomic, copy) NSString *name;
@property(nonatomic, assign) opt_cand_kind kind;
@property(nonatomic, assign) int isCpu;
@property(nonatomic, assign) int useExec;
@property(nonatomic, assign) int useEvent;

// MPSGraph primary + secondary graphs (Kalman step, QP fac+iter10, L-BFGS-B og)
@property(nonatomic, strong) MPSGraph *graph;
@property(nonatomic, strong) MPSGraphExecutable *exec;
@property(nonatomic, strong) MPSGraphExecutionDescriptor *execDesc;
@property(nonatomic, strong) NSDictionary *feeds;
@property(nonatomic, strong) NSDictionary *results;
@property(nonatomic, strong) NSArray<MPSGraphTensorData *> *execIn;
@property(nonatomic, strong) NSArray<MPSGraphTensorData *> *execOut;

// Secondary graph (QP iter10)
@property(nonatomic, strong) MPSGraph *graph2;
@property(nonatomic, strong) MPSGraphExecutable *exec2;
@property(nonatomic, strong) MPSGraphExecutionDescriptor *execDesc2;

// Prebuilt per-step / ping-pong bindings (zero alloc inside timing!)
@property(nonatomic, strong) NSArray<NSDictionary *> *stepFeeds;
@property(nonatomic, strong) NSArray<NSDictionary *> *stepResults;
@property(nonatomic, strong) NSArray<NSArray<MPSGraphTensorData *> *> *stepExecIn;
@property(nonatomic, strong) NSArray<NSArray<MPSGraphTensorData *> *> *stepExecOut;
@property(nonatomic, assign) uint32_t qpBlocks;
@property(nonatomic, assign) int qpFinalSlot;
@property(nonatomic, strong) NSArray<id<MTLBuffer>> *kalmanXSteps;
@property(nonatomic, strong) NSArray<id<MTLBuffer>> *kalmanYSteps;
@end

@implementation BMVsOptCand
@end

typedef struct opt_vs_state {
    opt_vs_case which;
    uint32_t d0, d1, d2, d3; // Kalman: B,n,m,T; QP: B,n,m; NNLS: m,n,K; LBFGSB: N,D
    int is_hetero;
    int is_cpu_case;

    bm_gpu_opt *eng;

    // Kalman descriptors & separate buffers (ours vs base)
    bm_opt_kalman_desc kdesc;
    id<MTLBuffer> o_F, o_H, o_Q, o_R, o_x0, o_P0, o_Y, o_xo, o_Po;
    id<MTLBuffer> b_F, b_FT, b_H, b_HT, b_Q, b_R, b_I, b_x0, b_P0, b_Y;
    id<MTLBuffer> b_xo, b_Po, b_P_ping, b_P_pong;
    float *kalman_cpu_ws;
    size_t kalman_cpu_ws_per_part;

    // QP descriptors & separate buffers
    bm_opt_qp_desc qdesc;
    id<MTLBuffer> o_P, o_q, o_A, o_l, o_u, o_lb, o_ub, o_qx, o_qy;
    id<MTLBuffer> b_P, b_q, b_A, b_AT, b_l, b_u, b_lb, b_ub, b_rho, b_inv_rho, b_sdiagI;
    id<MTLBuffer> b_Minv;
    id<MTLBuffer> b_qx[2], b_qzb[2], b_qyb[2], b_qzc[2], b_qyc[2];
    id<MTLBuffer> b_qx_cpu, b_qy_cpu;
    float *qp_cpu_ws;
    size_t qp_cpu_ws_per_part;
    float *qp_rho_host;

    // NNLS FP64 separate buffers (ours vs base)
    bm_opt_nnls_desc ndesc;
    double *o_nA, *o_nB, *o_nX;
    double *b_nA, *b_nB, *b_nX;
    double *b_nG, *b_nC;
    double *nnls_cpu_ws;
    size_t nnls_cpu_ws_per_part;

    // L-BFGS-B separate buffers
    bm_opt_lbfgsb_desc ldesc;
    id<MTLBuffer> o_lX, o_ly, o_llb, o_lub, o_lx;
    id<MTLBuffer> b_lX, b_lXT, b_ly, b_llb, b_lub, b_lw, b_lf, b_lg;
    float *b_lx_out;
    float *lbfgs_cpu_ws; // z[N], d[N], tmp[N]
    float *lbfgs_cpu_gpart; // [OPT_VS_CPU_PARTS * D] partial gradients for GCD
    double *lbfgs_opt_ws; // outer L-BFGS-B host scratch

    BMVsOptCand *winner;
} opt_vs_state;

// ---------------------------------------------------------------------------
// Apple Accelerate Baselines (Zero Allocation Inside Timing!)
// ---------------------------------------------------------------------------

static void run_kalman_accel(opt_vs_state *st, int use_vdsp)
{
    const uint32_t B = st->d0, n = st->d1, m = st->d2, T = st->d3;
    const size_t nn = (size_t)n * n;
    const size_t nm = (size_t)n * m;
    const size_t mm = (size_t)m * m;
    const float *F_all = (const float *)st->b_F.contents;
    const float *H_all = (const float *)st->b_H.contents;
    const float *Q_all = (const float *)st->b_Q.contents;
    const float *R_all = (const float *)st->b_R.contents;
    const float *x0_all = (const float *)st->b_x0.contents;
    const float *P0_all = (const float *)st->b_P0.contents;
    const float *Y_all = (const float *)st->b_Y.contents;
    float *xo_all = (float *)st->b_xo.contents;
    float *Po_all = (float *)st->b_Po.contents;
    float *ws_base = st->kalman_cpu_ws;
    const size_t ws_stride = st->kalman_cpu_ws_per_part;

    dispatch_queue_t dq =
        dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
    dispatch_apply((size_t)OPT_VS_CPU_PARTS, dq, ^(size_t part) {
        uint32_t b0 = (uint32_t)(((uint64_t)B * part) / OPT_VS_CPU_PARTS);
        uint32_t b1 = (uint32_t)(((uint64_t)B * (part + 1u)) / OPT_VS_CPU_PARTS);
        float *ws = ws_base + part * ws_stride;
        float *P = ws;
        float *T1 = P + nn;
        float *T2 = T1 + nn;
        float *A = T2 + nn;
        float *FT = A + nn;
        float *HT = FT + nn;
        float *PHt = HT + nm;
        float *K = PHt + nm;
        float *KR = K + nm;
        float *KT = KR + nm;
        float *S = KT + nm;
        float *x = S + mm;
        float *xp = x + n;
        float *nu = xp + n;
        __LAPACK_int lm = (__LAPACK_int)m;
        __LAPACK_int ln = (__LAPACK_int)n;
        __LAPACK_int info = 0;
        char uplo = 'U'; // row-major lower == col-major upper

        for (uint32_t b = b0; b < b1; b++) {
            const float *Fb = F_all + (size_t)b * nn;
            const float *Hb = H_all + (size_t)b * nm;
            const float *Qb = Q_all + (size_t)b * nn;
            const float *Rb = R_all + (size_t)b * mm;
            const float *x0b = x0_all + (size_t)b * n;
            const float *P0b = P0_all + (size_t)b * nn;
            const float *Yb = Y_all + (size_t)b * T * m;
            float *xo = xo_all + (size_t)b * T * n;
            float *Po = Po_all + (size_t)b * nn;
            memcpy(P, P0b, nn * sizeof(float));
            memcpy(x, x0b, n * sizeof(float));
            if (use_vdsp) {
                vDSP_mtrans(Fb, 1, FT, 1, n, n);
                vDSP_mtrans(Hb, 1, HT, 1, n, m);
            }
            for (uint32_t t = 0u; t < T; t++) {
                if (use_vdsp) {
                    vDSP_mmul(Fb, 1, x, 1, xp, 1, n, 1, n);
                    vDSP_mmul(Fb, 1, P, 1, T1, 1, n, n, n);
                    vDSP_mmul(T1, 1, FT, 1, T2, 1, n, n, n);
                    vDSP_vadd(T2, 1, Qb, 1, P, 1, nn);
                } else {
                    cblas_sgemv(CblasRowMajor, CblasNoTrans, (int)n, (int)n,
                                1.0f, Fb, (int)n, x, 1, 0.0f, xp, 1);
                    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                                (int)n, (int)n, (int)n, 1.0f, Fb, (int)n, P,
                                (int)n, 0.0f, T1, (int)n);
                    memcpy(P, Qb, nn * sizeof(float));
                    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, (int)n,
                                (int)n, (int)n, 1.0f, T1, (int)n, Fb, (int)n,
                                1.0f, P, (int)n);
                }
                for (uint32_t i = 0u; i < n; i++) {
                    for (uint32_t j = i + 1u; j < n; j++) {
                        float s = 0.5f * (P[(size_t)i * n + j] +
                                          P[(size_t)j * n + i]);
                        P[(size_t)i * n + j] = P[(size_t)j * n + i] = s;
                    }
                }
                const float *yt = Yb + (size_t)t * m;
                if (use_vdsp) {
                    vDSP_mmul(Hb, 1, xp, 1, nu, 1, m, 1, n);
                    vDSP_vsub(nu, 1, yt, 1, nu, 1, m);
                    vDSP_mmul(P, 1, HT, 1, PHt, 1, n, m, n);
                    vDSP_mmul(Hb, 1, PHt, 1, S, 1, m, m, n);
                    vDSP_vadd(S, 1, Rb, 1, S, 1, mm);
                } else {
                    memcpy(nu, yt, m * sizeof(float));
                    cblas_sgemv(CblasRowMajor, CblasNoTrans, (int)m, (int)n,
                                -1.0f, Hb, (int)n, xp, 1, 1.0f, nu, 1);
                    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, (int)n,
                                (int)m, (int)n, 1.0f, P, (int)n, Hb, (int)n,
                                0.0f, PHt, (int)m);
                    memcpy(S, Rb, mm * sizeof(float));
                    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                                (int)m, (int)m, (int)n, 1.0f, Hb, (int)n, PHt,
                                (int)m, 1.0f, S, (int)m);
                }
                for (uint32_t i = 0u; i < m; i++) {
                    for (uint32_t j = i + 1u; j < m; j++) {
                        float s = 0.5f * (S[(size_t)i * m + j] +
                                          S[(size_t)j * m + i]);
                        S[(size_t)i * m + j] = S[(size_t)j * m + i] = s;
                    }
                }
                spotrf_(&uplo, &lm, S, &lm, &info);
                memcpy(K, PHt, nm * sizeof(float));
                if (use_vdsp) {
                    // K^T is m x n col-major == K [n x m] row-major!
                    spotrs_(&uplo, &lm, &ln, S, &lm, K, &lm, &info);
                    vDSP_mmul(K, 1, nu, 1, x, 1, n, 1, m);
                    vDSP_vadd(xp, 1, x, 1, x, 1, n);
                } else {
                    cblas_strsm(CblasRowMajor, CblasRight, CblasLower,
                                CblasTrans, CblasNonUnit, (int)n, (int)m, 1.0f,
                                S, (int)m, K, (int)m);
                    cblas_strsm(CblasRowMajor, CblasRight, CblasLower,
                                CblasNoTrans, CblasNonUnit, (int)n, (int)m,
                                1.0f, S, (int)m, K, (int)m);
                    memcpy(x, xp, n * sizeof(float));
                    cblas_sgemv(CblasRowMajor, CblasNoTrans, (int)n, (int)m,
                                1.0f, K, (int)m, nu, 1, 1.0f, x, 1);
                }
                memcpy(xo + (size_t)t * n, x, n * sizeof(float));

                if (use_vdsp) {
                    vDSP_mmul(K, 1, Hb, 1, A, 1, n, n, m);
                    float neg1 = -1.0f;
                    vDSP_vsmul(A, 1, &neg1, A, 1, nn);
                    for (uint32_t i = 0u; i < n; i++) A[(size_t)i * n + i] += 1.0f;
                    vDSP_mmul(A, 1, P, 1, T1, 1, n, n, n);
                    vDSP_mtrans(A, 1, T2, 1, n, n);
                    vDSP_mmul(T1, 1, T2, 1, P, 1, n, n, n);
                    vDSP_mmul(K, 1, Rb, 1, KR, 1, n, m, m);
                    vDSP_mtrans(K, 1, KT, 1, m, n);
                    vDSP_mmul(KR, 1, KT, 1, T1, 1, n, n, m);
                    vDSP_vadd(P, 1, T1, 1, P, 1, nn);
                } else {
                    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                                (int)n, (int)n, (int)m, -1.0f, K, (int)m, Hb,
                                (int)n, 0.0f, A, (int)n);
                    for (uint32_t i = 0u; i < n; i++) A[(size_t)i * n + i] += 1.0f;
                    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                                (int)n, (int)n, (int)n, 1.0f, A, (int)n, P,
                                (int)n, 0.0f, T1, (int)n);
                    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, (int)n,
                                (int)n, (int)n, 1.0f, T1, (int)n, A, (int)n,
                                0.0f, T2, (int)n);
                    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                                (int)n, (int)m, (int)m, 1.0f, K, (int)m, Rb,
                                (int)m, 0.0f, KR, (int)m);
                    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, (int)n,
                                (int)n, (int)m, 1.0f, KR, (int)m, K, (int)m,
                                1.0f, T2, (int)n);
                    memcpy(P, T2, nn * sizeof(float));
                }
                for (uint32_t i = 0u; i < n; i++) {
                    for (uint32_t j = i + 1u; j < n; j++) {
                        float s = 0.5f * (P[(size_t)i * n + j] +
                                          P[(size_t)j * n + i]);
                        P[(size_t)i * n + j] = P[(size_t)j * n + i] = s;
                    }
                }
            }
            memcpy(Po, P, nn * sizeof(float));
        }
    });
}

static void run_qp_accel(opt_vs_state *st, int use_strsv)
{
    const uint32_t B = st->d0, n = st->d1, m = st->d2;
    const size_t nn = (size_t)n * n;
    const size_t mn = (size_t)m * n;
    const uint32_t max_iters = st->qdesc.max_iters;
    const uint32_t chk_iv = st->qdesc.check_interval;
    const float sigma = 1e-6f;
    const float alpha = 1.6f;
    const float oma = 1.0f - alpha;
    const float eps_a = (float)st->qdesc.eps_abs;
    const float eps_r = (float)st->qdesc.eps_rel;

    const float *P_all = (const float *)st->b_P.contents;
    const float *q_all = (const float *)st->b_q.contents;
    const float *A_all = (const float *)st->b_A.contents;
    const float *l_all = (const float *)st->b_l.contents;
    const float *u_all = (const float *)st->b_u.contents;
    const float *lb_all = (const float *)st->b_lb.contents;
    const float *ub_all = (const float *)st->b_ub.contents;
    const float *rho_all = st->qp_rho_host;
    float *xo_all = (float *)st->b_qx_cpu.contents;
    float *yo_all = (float *)st->b_qy_cpu.contents;
    float *ws_base = st->qp_cpu_ws;
    const size_t ws_stride = st->qp_cpu_ws_per_part;

    dispatch_queue_t dq =
        dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
    dispatch_apply((size_t)OPT_VS_CPU_PARTS, dq, ^(size_t part) {
        uint32_t b0 = (uint32_t)(((uint64_t)B * part) / OPT_VS_CPU_PARTS);
        uint32_t b1 = (uint32_t)(((uint64_t)B * (part + 1u)) / OPT_VS_CPU_PARTS);
        float *ws = ws_base + part * ws_stride;
        float *L = ws;
        float *x = L + nn;
        float *xt = x + n;
        float *g = xt + n;
        float *zb = g + n;
        float *yb = zb + n;
        float *px = yb + n;
        float *zc = px + n;
        float *yc = zc + m;
        float *ax = yc + m;
        float *w = ax + m;
        __LAPACK_int ln = (__LAPACK_int)n, nrhs = 1, info = 0;
        char uplo = 'U';

        for (uint32_t b = b0; b < b1; b++) {
            const float *Pb = P_all + (size_t)b * nn;
            const float *qb = q_all + (size_t)b * n;
            const float *Ab = A_all + (size_t)b * mn;
            const float *lb_m = l_all + (size_t)b * m;
            const float *ub_m = u_all + (size_t)b * m;
            const float *lbb = lb_all + (size_t)b * n;
            const float *ubb = ub_all + (size_t)b * n;
            float rho = rho_all[b];
            float inv_rho = 1.0f / rho;
            float sdiag = sigma + rho;

            memcpy(L, Pb, nn * sizeof(float));
            for (uint32_t i = 0u; i < n; i++) L[(size_t)i * n + i] += sdiag;
            cblas_ssyrk(CblasRowMajor, CblasLower, CblasTrans, (int)n, (int)m,
                        rho, Ab, (int)n, 1.0f, L, (int)n);
            spotrf_(&uplo, &ln, L, &ln, &info);

            memset(x, 0, n * sizeof(float));
            memset(yb, 0, n * sizeof(float));
            memset(yc, 0, m * sizeof(float));
            for (uint32_t j = 0u; j < n; j++) {
                float z = 0.0f;
                if (z < lbb[j]) z = lbb[j];
                if (z > ubb[j]) z = ubb[j];
                zb[j] = z;
            }
            for (uint32_t i = 0u; i < m; i++) {
                float z = 0.0f;
                if (z < lb_m[i]) z = lb_m[i];
                if (z > ub_m[i]) z = ub_m[i];
                zc[i] = z;
                w[i] = rho * z;
            }
            cblas_sgemv(CblasRowMajor, CblasTrans, (int)m, (int)n, 1.0f, Ab,
                        (int)n, w, 1, 0.0f, g, 1);

            for (uint32_t it = 0u; it < max_iters; it++) {
                for (uint32_t j = 0u; j < n; j++) {
                    xt[j] = fmaf(sigma, x[j], -qb[j]) + g[j] +
                            fmaf(rho, zb[j], -yb[j]);
                }
                if (use_strsv) {
                    cblas_strsv(CblasRowMajor, CblasLower, CblasNoTrans,
                                CblasNonUnit, (int)n, L, (int)n, xt, 1);
                    cblas_strsv(CblasRowMajor, CblasLower, CblasTrans,
                                CblasNonUnit, (int)n, L, (int)n, xt, 1);
                } else {
                    spotrs_(&uplo, &ln, &nrhs, L, &ln, xt, &ln, &info);
                }
                for (uint32_t j = 0u; j < n; j++) {
                    x[j] = fmaf(alpha, xt[j], oma * x[j]);
                    float vb = fmaf(alpha, xt[j], oma * zb[j]);
                    float zn = vb + inv_rho * yb[j];
                    if (zn < lbb[j]) zn = lbb[j];
                    if (zn > ubb[j]) zn = ubb[j];
                    yb[j] += rho * (vb - zn);
                    zb[j] = zn;
                }
                cblas_sgemv(CblasRowMajor, CblasNoTrans, (int)m, (int)n, 1.0f,
                            Ab, (int)n, xt, 1, 0.0f, ax, 1);
                for (uint32_t i = 0u; i < m; i++) {
                    float vc = fmaf(alpha, ax[i], oma * zc[i]);
                    float zn = vc + inv_rho * yc[i];
                    if (zn < lb_m[i]) zn = lb_m[i];
                    if (zn > ub_m[i]) zn = ub_m[i];
                    float yn = yc[i] + rho * (vc - zn);
                    zc[i] = zn;
                    yc[i] = yn;
                    w[i] = fmaf(rho, zn, -yn);
                }
                cblas_sgemv(CblasRowMajor, CblasTrans, (int)m, (int)n, 1.0f, Ab,
                            (int)n, w, 1, 0.0f, g, 1);

                if ((it + 1u) % chk_iv == 0u || it + 1u == max_iters) {
                    cblas_sgemv(CblasRowMajor, CblasNoTrans, (int)m, (int)n,
                                1.0f, Ab, (int)n, x, 1, 0.0f, ax, 1);
                    cblas_sgemv(CblasRowMajor, CblasTrans, (int)m, (int)n, 1.0f,
                                Ab, (int)n, yc, 1, 0.0f, xt, 1);
                    cblas_sgemv(CblasRowMajor, CblasNoTrans, (int)n, (int)n,
                                1.0f, Pb, (int)n, x, 1, 0.0f, px, 1);
                    float rp = 0.0f, nax = 0.0f, nz = 0.0f;
                    for (uint32_t i = 0u; i < m; i++) {
                        float v = fmaxf(fmaxf(lb_m[i] - ax[i], ax[i] - ub_m[i]),
                                        0.0f);
                        float gp = fabsf(ax[i] - zc[i]);
                        if (v > rp) rp = v;
                        if (gp > rp) rp = gp;
                        if (fabsf(ax[i]) > nax) nax = fabsf(ax[i]);
                        if (fabsf(zc[i]) > nz) nz = fabsf(zc[i]);
                    }
                    float rd = 0.0f, ds = 0.0f;
                    for (uint32_t j = 0u; j < n; j++) {
                        float v = fmaxf(fmaxf(lbb[j] - x[j], x[j] - ubb[j]),
                                        0.0f);
                        float gp = fabsf(x[j] - zb[j]);
                        if (v > rp) rp = v;
                        if (gp > rp) rp = gp;
                        if (fabsf(x[j]) > nax) nax = fabsf(x[j]);
                        if (fabsf(zb[j]) > nz) nz = fabsf(zb[j]);
                        float aty = xt[j] + yb[j];
                        float r = fabsf(px[j] + qb[j] + aty);
                        if (r > rd) rd = r;
                        float s = fmaxf(fabsf(px[j]),
                                        fmaxf(fabsf(aty), fabsf(qb[j])));
                        if (s > ds) ds = s;
                    }
                    float ps = fmaxf(nax, nz);
                    if (rp <= eps_a + eps_r * ps && rd <= eps_a + eps_r * ds) {
                        break;
                    }
                }
            }
            memcpy(xo_all + (size_t)b * n, x, n * sizeof(float));
            memcpy(yo_all + (size_t)b * m, yc, m * sizeof(float));
        }
    });
}

static void run_nnls_accel(opt_vs_state *st, opt_cand_kind kind)
{
    const uint32_t m = st->d0, n = st->d1, K = st->d2;
    const double *A = st->b_nA;
    const double *B = st->b_nB;
    double *X = st->b_nX;
    double *G = st->b_nG;
    double *C = st->b_nC;
    const double tol = st->ndesc.tol;

    // Form G = A^T A (full symmetric) and C = A^T B via Accelerate AMX/SME BLAS
    cblas_dsyrk(CblasRowMajor, CblasLower, CblasTrans, (int)n, (int)m, 1.0, A,
                (int)n, 0.0, G, (int)n);
    for (uint32_t i = 0u; i < n; i++) {
        for (uint32_t j = 0u; j < i; j++) {
            G[(size_t)j * n + i] = G[(size_t)i * n + j];
        }
    }
    cblas_dgemm(CblasRowMajor, CblasTrans, CblasNoTrans, (int)n, (int)K, (int)m,
                1.0, A, (int)n, B, (int)K, 0.0, C, (int)K);

    double *ws_base = st->nnls_cpu_ws;
    const size_t ws_stride = st->nnls_cpu_ws_per_part;
    const uint32_t parts = K < OPT_VS_CPU_PARTS ? K : OPT_VS_CPU_PARTS;
    dispatch_queue_t dq =
        dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
    dispatch_apply((size_t)parts, dq, ^(size_t part) {
        uint32_t c0 = (uint32_t)(((uint64_t)K * part) / parts);
        uint32_t c1 = (uint32_t)(((uint64_t)K * (part + 1u)) / parts);
        double *ws = ws_base + part * ws_stride;
        double *subG = ws;
        double *subR = subG + (size_t)n * n;
        double *xv = subR + n;
        double *gv = xv + n;
        double *cv = gv + n;
        uint32_t *idx = (uint32_t *)(cv + n);
        uint8_t *pass = (uint8_t *)(idx + n);

        for (uint32_t col = c0; col < c1; col++) {
            double cinf = 1.0;
            for (uint32_t j = 0u; j < n; j++) {
                double v = C[(size_t)j * K + col];
                cv[j] = v;
                if (fabs(v) > cinf) cinf = fabs(v);
                xv[j] = 0.0;
                gv[j] = -v;
                pass[j] = 0u;
            }
            double gtol = tol * cinf;

            if (kind == OPT_CAND_NNLS_ACCEL_LH) {
                // Lawson-Hanson active-set with $NEWLAPACK dpotrf_/dpotrs_
                for (uint32_t outer = 0u; outer < 3u * n; outer++) {
                    double best_neg = -gtol;
                    int best_j = -1;
                    for (uint32_t j = 0u; j < n; j++) {
                        if (!pass[j] && gv[j] < best_neg) {
                            best_neg = gv[j];
                            best_j = (int)j;
                        }
                    }
                    if (best_j < 0) break;
                    pass[best_j] = 1u;
                    for (uint32_t inner = 0u; inner < 2u * n; inner++) {
                        uint32_t np = 0u;
                        for (uint32_t j = 0u; j < n; j++) {
                            if (pass[j]) idx[np++] = j;
                        }
                        if (np == 0u) break;
                        for (uint32_t a = 0u; a < np; a++) {
                            const double *ga = G + (size_t)idx[a] * n;
                            for (uint32_t b = 0u; b < np; b++) {
                                subG[(size_t)a * np + b] = ga[idx[b]];
                            }
                            subR[a] = cv[idx[a]];
                        }
                        __LAPACK_int lnp = (__LAPACK_int)np, nrhs = 1, info = 0;
                        char uplo = 'U';
                        dpotrf_(&uplo, &lnp, subG, &lnp, &info);
                        if (info != 0) break;
                        dpotrs_(&uplo, &lnp, &nrhs, subG, &lnp, subR, &lnp,
                                &info);
                        int all_pos = 1;
                        for (uint32_t a = 0u; a < np; a++) {
                            if (subR[a] <= 0.0) { all_pos = 0; break; }
                        }
                        if (all_pos) {
                            memset(xv, 0, n * sizeof(double));
                            for (uint32_t a = 0u; a < np; a++) xv[idx[a]] = subR[a];
                            break;
                        }
                        double step = 1.0;
                        for (uint32_t a = 0u; a < np; a++) {
                            if (subR[a] <= 0.0) {
                                double xj = xv[idx[a]];
                                double s = xj / (xj - subR[a]);
                                if (s < step) step = s;
                            }
                        }
                        for (uint32_t a = 0u; a < np; a++) {
                            uint32_t j = idx[a];
                            xv[j] += step * (subR[a] - xv[j]);
                            if (xv[j] <= 1e-14) {
                                xv[j] = 0.0;
                                pass[j] = 0u;
                            }
                        }
                    }
                    memcpy(gv, cv, n * sizeof(double));
                    cblas_dgemv(CblasRowMajor, CblasNoTrans, (int)n, (int)n,
                                1.0, G, (int)n, xv, 1, -1.0, gv, 1);
                }
            } else {
                // Block Principal Pivoting (BPP) with $NEWLAPACK dpotrf_+dpotrs_ or dposv_
                for (uint32_t j = 0u; j < n; j++) {
                    if (cv[j] > 0.0) pass[j] = 1u;
                }
                uint32_t best_infeas = n + 1u;
                uint32_t stuck = 0u;
                for (uint32_t it = 0u; it < 200u; it++) {
                    uint32_t np = 0u;
                    for (uint32_t j = 0u; j < n; j++) {
                        if (pass[j]) idx[np++] = j;
                    }
                    memset(xv, 0, n * sizeof(double));
                    if (np > 0u) {
                        for (uint32_t a = 0u; a < np; a++) {
                            const double *ga = G + (size_t)idx[a] * n;
                            for (uint32_t b = 0u; b < np; b++) {
                                subG[(size_t)a * np + b] = ga[idx[b]];
                            }
                            subR[a] = cv[idx[a]];
                        }
                        __LAPACK_int lnp = (__LAPACK_int)np, nrhs = 1, info = 0;
                        char uplo = 'U';
                        if (kind == OPT_CAND_NNLS_ACCEL_BPP_DPOSV) {
                            dposv_(&uplo, &lnp, &nrhs, subG, &lnp, subR, &lnp,
                                   &info);
                        } else {
                            dpotrf_(&uplo, &lnp, subG, &lnp, &info);
                            if (info == 0) {
                                dpotrs_(&uplo, &lnp, &nrhs, subG, &lnp, subR,
                                        &lnp, &info);
                            }
                        }
                        if (info != 0) break;
                        for (uint32_t a = 0u; a < np; a++) xv[idx[a]] = subR[a];
                    }
                    // gv = G * xv - cv (only passive columns of G contribute!)
                    for (uint32_t j = 0u; j < n; j++) gv[j] = -cv[j];
                    if (np > 0u) {
                        for (uint32_t a = 0u; a < np; a++) {
                            double xa = xv[idx[a]];
                            if (xa != 0.0) {
                                cblas_daxpy((int)n, xa, G + (size_t)idx[a] * n,
                                            1, gv, 1);
                            }
                        }
                    }
                    uint32_t ninfeas = 0u;
                    int last_infeas = -1;
                    for (uint32_t j = 0u; j < n; j++) {
                        int bad = (pass[j] && xv[j] < -1e-13) ||
                                  (!pass[j] && gv[j] < -gtol);
                        if (bad) {
                            ninfeas++;
                            last_infeas = (int)j;
                        }
                    }
                    if (ninfeas == 0u) {
                        for (uint32_t j = 0u; j < n; j++) {
                            if (xv[j] < 0.0) xv[j] = 0.0;
                        }
                        break;
                    }
                    if (ninfeas < best_infeas) {
                        best_infeas = ninfeas;
                        stuck = 0u;
                    } else {
                        stuck++;
                    }
                    if (stuck <= 3u) {
                        for (uint32_t j = 0u; j < n; j++) {
                            if (pass[j] && xv[j] < -1e-13) pass[j] = 0u;
                            else if (!pass[j] && gv[j] < -gtol) pass[j] = 1u;
                        }
                    } else if (last_infeas >= 0) {
                        pass[last_infeas] ^= 1u;
                    }
                }
            }
            for (uint32_t j = 0u; j < n; j++) {
                X[(size_t)j * K + col] = xv[j] > 0.0 ? xv[j] : 0.0;
            }
        }
    });
}

// ---------------------------------------------------------------------------
// MPSGraph Compilation Helper (Always Maps BOTH feedTensors & targetTensors!)
// ---------------------------------------------------------------------------

static void add_mpsg_variants(
    NSMutableArray<BMVsOptCand *> *list, NSString *prefix, opt_cand_kind kind,
    MPSGraph *g, NSDictionary *feeds, NSDictionary *results,
    MPSGraph *g2, NSArray<NSDictionary *> *stepFeeds,
    NSArray<NSDictionary *> *stepResults)
{
    const MPSGraphOptimization opts[2] = {MPSGraphOptimizationLevel1,
                                          MPSGraphOptimizationLevel0};
    NSString *tags[2] = {@"L1", @"L0"};
    MPSGraphDevice *gdev = [MPSGraphDevice deviceWithMTLDevice:g_opt_dev];

    for (int oi = 0; oi < 2; oi++) {
        MPSGraphCompilationDescriptor *cd = [MPSGraphCompilationDescriptor new];
        cd.optimizationLevel = opts[oi];
        MPSGraphExecutionDescriptor *ed = [MPSGraphExecutionDescriptor new];
        ed.compilationDescriptor = cd;

        // Direct graph variant
        BMVsOptCand *c = [BMVsOptCand new];
        c.name = [NSString stringWithFormat:@"%@.%@", prefix, tags[oi]];
        c.kind = kind;
        c.isCpu = 0;
        c.useExec = 0;
        c.graph = g;
        c.execDesc = ed;
        c.feeds = feeds;
        c.results = results;
        c.graph2 = g2;
        c.execDesc2 = ed;
        c.stepFeeds = stepFeeds;
        c.stepResults = stepResults;
        [list addObject:c];

        // Compiled MPSGraphExecutable variant (map BOTH feedTensors & targetTensors!)
        @try {
            NSDictionary *f1 = feeds != nil ? feeds : stepFeeds.firstObject;
            NSDictionary *r1 = results != nil ? results : stepResults.firstObject;
            NSMutableDictionary<MPSGraphTensor *, MPSGraphShapedType *> *ft1 =
                [NSMutableDictionary new];
            for (MPSGraphTensor *t in f1) {
                MPSGraphTensorData *td = f1[t];
                ft1[t] = [[MPSGraphShapedType alloc] initWithShape:td.shape
                                                          dataType:td.dataType];
            }
            MPSGraphExecutable *ex1 =
                [g compileWithDevice:gdev
                               feeds:ft1
                       targetTensors:r1.allKeys
                    targetOperations:nil
               compilationDescriptor:cd];
            if (ex1 == nil) continue;

            MPSGraphExecutable *ex2 = nil;
            if (g2 != nil && stepFeeds.count > 0u) {
                NSDictionary *f2 = stepFeeds.firstObject;
                NSDictionary *r2 = stepResults.firstObject;
                NSMutableDictionary<MPSGraphTensor *, MPSGraphShapedType *> *ft2 =
                    [NSMutableDictionary new];
                for (MPSGraphTensor *t in f2) {
                    MPSGraphTensorData *td = f2[t];
                    ft2[t] = [[MPSGraphShapedType alloc]
                        initWithShape:td.shape
                             dataType:td.dataType];
                }
                ex2 = [g2 compileWithDevice:gdev
                                      feeds:ft2
                              targetTensors:r2.allKeys
                           targetOperations:nil
                      compilationDescriptor:cd];
                if (ex2 == nil) continue;
            }

            BMVsOptCand *ce = [BMVsOptCand new];
            ce.name = [NSString stringWithFormat:@"%@.ex%@", prefix, tags[oi]];
            ce.kind = kind;
            ce.isCpu = 0;
            ce.useExec = 1;
            ce.graph = g;
            ce.exec = ex1;
            ce.execDesc = ed;
            ce.graph2 = g2;
            ce.exec2 = ex2;
            ce.execDesc2 = ed;

            if (feeds != nil && results != nil) {
                NSMutableArray *oi_arr = [NSMutableArray new];
                for (MPSGraphTensor *t in ex1.feedTensors) {
                    if (feeds[t] == nil) { oi_arr = nil; break; }
                    [oi_arr addObject:feeds[t]];
                }
                NSMutableArray *oo_arr = [NSMutableArray new];
                for (MPSGraphTensor *t in ex1.targetTensors) {
                    if (results[t] == nil) { oo_arr = nil; break; }
                    [oo_arr addObject:results[t]];
                }
                if (oi_arr == nil || oo_arr == nil) continue;
                ce.execIn = oi_arr;
                ce.execOut = oo_arr;
            }
            if (stepFeeds != nil && stepResults != nil) {
                MPSGraphExecutable *sx = (ex2 != nil) ? ex2 : ex1;
                NSMutableArray *s_in = [NSMutableArray new];
                NSMutableArray *s_out = [NSMutableArray new];
                int ok = 1;
                for (NSUInteger s = 0u; s < stepFeeds.count; s++) {
                    NSDictionary *sf = stepFeeds[s];
                    NSDictionary *sr = stepResults[s];
                    NSMutableArray *ai = [NSMutableArray new];
                    for (MPSGraphTensor *t in sx.feedTensors) {
                        if (sf[t] == nil) { ok = 0; break; }
                        [ai addObject:sf[t]];
                    }
                    NSMutableArray *ao = [NSMutableArray new];
                    for (MPSGraphTensor *t in sx.targetTensors) {
                        if (sr[t] == nil) { ok = 0; break; }
                        [ao addObject:sr[t]];
                    }
                    if (!ok) break;
                    [s_in addObject:ai];
                    [s_out addObject:ao];
                }
                if (!ok) continue;
                ce.stepExecIn = s_in;
                ce.stepExecOut = s_out;
            }
            [list addObject:ce];
        } @catch (NSException *ex) {
            (void)ex;
        }
    }
}

// ---------------------------------------------------------------------------
// MPSGraph Candidate Builders (Kalman, QP ADMM, L-BFGS-B Manual & Autograd)
// ---------------------------------------------------------------------------

static void build_kalman_mpsg_cands(opt_vs_state *st,
                                    NSMutableArray<BMVsOptCand *> *list)
{
    const uint32_t B = st->d0, n = st->d1, m = st->d2, T = st->d3;
    @try {
        MPSGraph *g = [MPSGraph new];
        MPSGraphTensor *tF = [g placeholderWithShape:@[@(B), @(n), @(n)] dataType:MPSDataTypeFloat32 name:@"F"];
        MPSGraphTensor *tFT = [g placeholderWithShape:@[@(B), @(n), @(n)] dataType:MPSDataTypeFloat32 name:@"FT"];
        MPSGraphTensor *tH = [g placeholderWithShape:@[@(B), @(m), @(n)] dataType:MPSDataTypeFloat32 name:@"H"];
        MPSGraphTensor *tHT = [g placeholderWithShape:@[@(B), @(n), @(m)] dataType:MPSDataTypeFloat32 name:@"HT"];
        MPSGraphTensor *tQ = [g placeholderWithShape:@[@(B), @(n), @(n)] dataType:MPSDataTypeFloat32 name:@"Q"];
        MPSGraphTensor *tR = [g placeholderWithShape:@[@(B), @(m), @(m)] dataType:MPSDataTypeFloat32 name:@"R"];
        MPSGraphTensor *tI = [g placeholderWithShape:@[@1, @(n), @(n)] dataType:MPSDataTypeFloat32 name:@"I"];
        MPSGraphTensor *tx = [g placeholderWithShape:@[@(B), @(n), @1] dataType:MPSDataTypeFloat32 name:@"x"];
        MPSGraphTensor *tP = [g placeholderWithShape:@[@(B), @(n), @(n)] dataType:MPSDataTypeFloat32 name:@"P"];
        MPSGraphTensor *ty = [g placeholderWithShape:@[@(B), @(m), @1] dataType:MPSDataTypeFloat32 name:@"y"];
        MPSGraphTensor *half = [g constantWithScalar:0.5 dataType:MPSDataTypeFloat32];

        // Predict x & P
        MPSGraphTensor *txp = [g matrixMultiplicationWithPrimaryTensor:tF secondaryTensor:tx name:nil];
        MPSGraphTensor *tFP = [g matrixMultiplicationWithPrimaryTensor:tF secondaryTensor:tP name:nil];
        MPSGraphTensor *tFPFt = [g matrixMultiplicationWithPrimaryTensor:tFP secondaryTensor:tFT name:nil];
        MPSGraphTensor *tPp = [g additionWithPrimaryTensor:
            [g multiplicationWithPrimaryTensor:half
                               secondaryTensor:[g additionWithPrimaryTensor:tFPFt
                                                            secondaryTensor:[g transposeTensor:tFPFt dimension:1 withDimension:2 name:nil]
                                                                       name:nil]
                                          name:nil]
                                           secondaryTensor:tQ name:nil];
        // Innovation & S = H Pp H^T + R
        MPSGraphTensor *tnu = [g subtractionWithPrimaryTensor:ty
                                              secondaryTensor:[g matrixMultiplicationWithPrimaryTensor:tH secondaryTensor:txp name:nil]
                                                         name:nil];
        MPSGraphTensor *tPHt = [g matrixMultiplicationWithPrimaryTensor:tPp secondaryTensor:tHT name:nil];
        MPSGraphTensor *tHPHt = [g matrixMultiplicationWithPrimaryTensor:tH secondaryTensor:tPHt name:nil];
        MPSGraphTensor *tS = [g additionWithPrimaryTensor:
            [g multiplicationWithPrimaryTensor:half
                               secondaryTensor:[g additionWithPrimaryTensor:tHPHt
                                                            secondaryTensor:[g transposeTensor:tHPHt dimension:1 withDimension:2 name:nil]
                                                                       name:nil]
                                          name:nil]
                                          secondaryTensor:tR name:nil];
        MPSGraphTensor *tSinv = [g inverseOfTensor:tS name:nil];
        MPSGraphTensor *tK = [g matrixMultiplicationWithPrimaryTensor:tPHt secondaryTensor:tSinv name:nil];
        MPSGraphTensor *tx_new = [g additionWithPrimaryTensor:txp
                                              secondaryTensor:[g matrixMultiplicationWithPrimaryTensor:tK secondaryTensor:tnu name:nil]
                                                         name:nil];
        // Joseph-form covariance update
        MPSGraphTensor *tA = [g subtractionWithPrimaryTensor:tI
                                             secondaryTensor:[g matrixMultiplicationWithPrimaryTensor:tK secondaryTensor:tH name:nil]
                                                        name:nil];
        MPSGraphTensor *tAP = [g matrixMultiplicationWithPrimaryTensor:tA secondaryTensor:tPp name:nil];
        MPSGraphTensor *tAPAt = [g matrixMultiplicationWithPrimaryTensor:tAP
                                                         secondaryTensor:[g transposeTensor:tA dimension:1 withDimension:2 name:nil]
                                                                    name:nil];
        MPSGraphTensor *tKR = [g matrixMultiplicationWithPrimaryTensor:tK secondaryTensor:tR name:nil];
        MPSGraphTensor *tKRKt = [g matrixMultiplicationWithPrimaryTensor:tKR
                                                         secondaryTensor:[g transposeTensor:tK dimension:1 withDimension:2 name:nil]
                                                                    name:nil];
        MPSGraphTensor *tPraw = [g additionWithPrimaryTensor:tAPAt secondaryTensor:tKRKt name:nil];
        MPSGraphTensor *tP_new = [g multiplicationWithPrimaryTensor:half
                                                    secondaryTensor:[g additionWithPrimaryTensor:tPraw
                                                                                 secondaryTensor:[g transposeTensor:tPraw dimension:1 withDimension:2 name:nil]
                                                                                            name:nil]
                                                               name:nil];

        MPSGraphTensorData *dF = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->b_F shape:@[@(B), @(n), @(n)] dataType:MPSDataTypeFloat32];
        MPSGraphTensorData *dFT = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->b_FT shape:@[@(B), @(n), @(n)] dataType:MPSDataTypeFloat32];
        MPSGraphTensorData *dH = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->b_H shape:@[@(B), @(m), @(n)] dataType:MPSDataTypeFloat32];
        MPSGraphTensorData *dHT = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->b_HT shape:@[@(B), @(n), @(m)] dataType:MPSDataTypeFloat32];
        MPSGraphTensorData *dQ = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->b_Q shape:@[@(B), @(n), @(n)] dataType:MPSDataTypeFloat32];
        MPSGraphTensorData *dR = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->b_R shape:@[@(B), @(m), @(m)] dataType:MPSDataTypeFloat32];
        MPSGraphTensorData *dI = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->b_I shape:@[@1, @(n), @(n)] dataType:MPSDataTypeFloat32];
        MPSGraphTensorData *dx0 = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->b_x0 shape:@[@(B), @(n), @1] dataType:MPSDataTypeFloat32];
        MPSGraphTensorData *dP0 = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->b_P0 shape:@[@(B), @(n), @(n)] dataType:MPSDataTypeFloat32];
        MPSGraphTensorData *dPp = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->b_P_ping shape:@[@(B), @(n), @(n)] dataType:MPSDataTypeFloat32];
        MPSGraphTensorData *dPq = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->b_P_pong shape:@[@(B), @(n), @(n)] dataType:MPSDataTypeFloat32];

        // Prebuild tight-packed per-step MTLBuffers (zero padding, zero alloc in timing!)
        const float *Yp_src = (const float *)st->b_Y.contents;
        NSMutableArray<id<MTLBuffer>> *x_bufs = [NSMutableArray new];
        NSMutableArray<id<MTLBuffer>> *y_bufs = [NSMutableArray new];
        NSMutableArray<MPSGraphTensorData *> *dx_sl = [NSMutableArray new];
        NSMutableArray<MPSGraphTensorData *> *dy_sl = [NSMutableArray new];
        for (uint32_t t = 0u; t < T; t++) {
            id<MTLBuffer> xb = opt_new_shared((size_t)B * n * sizeof(float));
            id<MTLBuffer> yb = opt_new_shared((size_t)B * m * sizeof(float));
            float *yp_dst = (float *)yb.contents;
            for (uint32_t b = 0u; b < B; b++) {
                memcpy(yp_dst + (size_t)b * m,
                       Yp_src + ((size_t)b * T + t) * m, m * sizeof(float));
            }
            [x_bufs addObject:xb];
            [y_bufs addObject:yb];
            [dx_sl addObject:[[MPSGraphTensorData alloc] initWithMTLBuffer:xb
                                                                     shape:@[@(B), @(n), @1]
                                                                  dataType:MPSDataTypeFloat32]];
            [dy_sl addObject:[[MPSGraphTensorData alloc] initWithMTLBuffer:yb
                                                                     shape:@[@(B), @(m), @1]
                                                                  dataType:MPSDataTypeFloat32]];
        }

        NSMutableArray<NSDictionary *> *sFeeds = [NSMutableArray new];
        NSMutableArray<NSDictionary *> *sResults = [NSMutableArray new];
        for (uint32_t t = 0u; t < T; t++) {
            MPSGraphTensorData *xin = (t == 0u) ? dx0 : dx_sl[t - 1u];
            MPSGraphTensorData *Pin = (t == 0u) ? dP0 : ((t & 1u) ? dPp : dPq);
            MPSGraphTensorData *Pout = (t & 1u) ? dPq : dPp;
            [sFeeds addObject:@{
                tF: dF, tFT: dFT, tH: dH, tHT: dHT, tQ: dQ, tR: dR, tI: dI,
                tx: xin, tP: Pin, ty: dy_sl[t]
            }];
            [sResults addObject:@{tx_new: dx_sl[t], tP_new: Pout}];
        }
        NSUInteger before = list.count;
        add_mpsg_variants(list, @"mpsg", OPT_CAND_KALMAN_MPSG, g, nil, nil, nil,
                          sFeeds, sResults);
        for (NSUInteger ci = before; ci < list.count; ci++) {
            list[ci].kalmanXSteps = x_bufs;
            list[ci].kalmanYSteps = y_bufs;
        }
    } @catch (NSException *ex) {
        (void)ex;
    }
}

static void build_qp_mpsg_cands(opt_vs_state *st,
                                NSMutableArray<BMVsOptCand *> *list)
{
    const uint32_t B = st->d0, n = st->d1, m = st->d2;
    @try {
        // Graph 1: Batched M_inv = inverse(0.5*(P+P^T) + sdiag*I + rho * A^T A)
        MPSGraph *gf = [MPSGraph new];
        MPSGraphTensor *fP = [gf placeholderWithShape:@[@(B), @(n), @(n)] dataType:MPSDataTypeFloat32 name:@"P"];
        MPSGraphTensor *fA = [gf placeholderWithShape:@[@(B), @(m), @(n)] dataType:MPSDataTypeFloat32 name:@"A"];
        MPSGraphTensor *fAT = [gf placeholderWithShape:@[@(B), @(n), @(m)] dataType:MPSDataTypeFloat32 name:@"AT"];
        MPSGraphTensor *frho = [gf placeholderWithShape:@[@(B), @1, @1] dataType:MPSDataTypeFloat32 name:@"rho"];
        MPSGraphTensor *fsdI = [gf placeholderWithShape:@[@(B), @(n), @(n)] dataType:MPSDataTypeFloat32 name:@"sdI"];
        MPSGraphTensor *fATA = [gf matrixMultiplicationWithPrimaryTensor:fAT secondaryTensor:fA name:nil];
        MPSGraphTensor *fM = [gf additionWithPrimaryTensor:[gf additionWithPrimaryTensor:fP secondaryTensor:fsdI name:nil]
                                           secondaryTensor:[gf multiplicationWithPrimaryTensor:frho secondaryTensor:fATA name:nil]
                                                      name:nil];
        MPSGraphTensor *fMinv = [gf inverseOfTensor:fM name:nil];

        // Graph 2: 10 unrolled batched ADMM iterations
        MPSGraph *gi = [MPSGraph new];
        MPSGraphTensor *iMinv = [gi placeholderWithShape:@[@(B), @(n), @(n)] dataType:MPSDataTypeFloat32 name:@"Minv"];
        MPSGraphTensor *iq = [gi placeholderWithShape:@[@(B), @(n), @1] dataType:MPSDataTypeFloat32 name:@"q"];
        MPSGraphTensor *iA = [gi placeholderWithShape:@[@(B), @(m), @(n)] dataType:MPSDataTypeFloat32 name:@"A"];
        MPSGraphTensor *iAT = [gi placeholderWithShape:@[@(B), @(n), @(m)] dataType:MPSDataTypeFloat32 name:@"AT"];
        MPSGraphTensor *il = [gi placeholderWithShape:@[@(B), @(m), @1] dataType:MPSDataTypeFloat32 name:@"l"];
        MPSGraphTensor *iu = [gi placeholderWithShape:@[@(B), @(m), @1] dataType:MPSDataTypeFloat32 name:@"u"];
        MPSGraphTensor *ilb = [gi placeholderWithShape:@[@(B), @(n), @1] dataType:MPSDataTypeFloat32 name:@"lb"];
        MPSGraphTensor *iub = [gi placeholderWithShape:@[@(B), @(n), @1] dataType:MPSDataTypeFloat32 name:@"ub"];
        MPSGraphTensor *irho = [gi placeholderWithShape:@[@(B), @1, @1] dataType:MPSDataTypeFloat32 name:@"rho"];
        MPSGraphTensor *iirho = [gi placeholderWithShape:@[@(B), @1, @1] dataType:MPSDataTypeFloat32 name:@"irho"];
        MPSGraphTensor *ix = [gi placeholderWithShape:@[@(B), @(n), @1] dataType:MPSDataTypeFloat32 name:@"x"];
        MPSGraphTensor *izb = [gi placeholderWithShape:@[@(B), @(n), @1] dataType:MPSDataTypeFloat32 name:@"zb"];
        MPSGraphTensor *iyb = [gi placeholderWithShape:@[@(B), @(n), @1] dataType:MPSDataTypeFloat32 name:@"yb"];
        MPSGraphTensor *izc = [gi placeholderWithShape:@[@(B), @(m), @1] dataType:MPSDataTypeFloat32 name:@"zc"];
        MPSGraphTensor *iyc = [gi placeholderWithShape:@[@(B), @(m), @1] dataType:MPSDataTypeFloat32 name:@"yc"];

        MPSGraphTensor *cSig = [gi constantWithScalar:1e-6 dataType:MPSDataTypeFloat32];
        MPSGraphTensor *cAlp = [gi constantWithScalar:1.6 dataType:MPSDataTypeFloat32];
        MPSGraphTensor *cOma = [gi constantWithScalar:-0.6 dataType:MPSDataTypeFloat32];

        MPSGraphTensor *cx = ix, *czb = izb, *cyb = iyb, *czc = izc, *cyc = iyc;
        for (int k = 0; k < 10; k++) {
            MPSGraphTensor *wc = [gi subtractionWithPrimaryTensor:[gi multiplicationWithPrimaryTensor:irho secondaryTensor:czc name:nil]
                                                  secondaryTensor:cyc name:nil];
            MPSGraphTensor *wb = [gi subtractionWithPrimaryTensor:[gi multiplicationWithPrimaryTensor:irho secondaryTensor:czb name:nil]
                                                  secondaryTensor:cyb name:nil];
            MPSGraphTensor *atw = [gi matrixMultiplicationWithPrimaryTensor:iAT secondaryTensor:wc name:nil];
            MPSGraphTensor *rhs = [gi additionWithPrimaryTensor:
                [gi subtractionWithPrimaryTensor:[gi multiplicationWithPrimaryTensor:cSig secondaryTensor:cx name:nil]
                                 secondaryTensor:iq name:nil]
                                                secondaryTensor:[gi additionWithPrimaryTensor:atw secondaryTensor:wb name:nil]
                                                           name:nil];
            MPSGraphTensor *xt = [gi matrixMultiplicationWithPrimaryTensor:iMinv secondaryTensor:rhs name:nil];
            cx = [gi additionWithPrimaryTensor:[gi multiplicationWithPrimaryTensor:cAlp secondaryTensor:xt name:nil]
                               secondaryTensor:[gi multiplicationWithPrimaryTensor:cOma secondaryTensor:cx name:nil]
                                          name:nil];
            MPSGraphTensor *vb = [gi additionWithPrimaryTensor:[gi multiplicationWithPrimaryTensor:cAlp secondaryTensor:xt name:nil]
                                               secondaryTensor:[gi multiplicationWithPrimaryTensor:cOma secondaryTensor:czb name:nil]
                                                          name:nil];
            MPSGraphTensor *bpre = [gi additionWithPrimaryTensor:vb
                                                 secondaryTensor:[gi multiplicationWithPrimaryTensor:iirho secondaryTensor:cyb name:nil]
                                                            name:nil];
            MPSGraphTensor *zbn = [gi minimumWithPrimaryTensor:[gi maximumWithPrimaryTensor:bpre secondaryTensor:ilb name:nil]
                                               secondaryTensor:iub name:nil];
            cyb = [gi additionWithPrimaryTensor:cyb
                                secondaryTensor:[gi multiplicationWithPrimaryTensor:irho
                                                                    secondaryTensor:[gi subtractionWithPrimaryTensor:vb secondaryTensor:zbn name:nil]
                                                                               name:nil]
                                           name:nil];
            czb = zbn;

            MPSGraphTensor *ax = [gi matrixMultiplicationWithPrimaryTensor:iA secondaryTensor:xt name:nil];
            MPSGraphTensor *vc = [gi additionWithPrimaryTensor:[gi multiplicationWithPrimaryTensor:cAlp secondaryTensor:ax name:nil]
                                               secondaryTensor:[gi multiplicationWithPrimaryTensor:cOma secondaryTensor:czc name:nil]
                                                          name:nil];
            MPSGraphTensor *cpre = [gi additionWithPrimaryTensor:vc
                                                 secondaryTensor:[gi multiplicationWithPrimaryTensor:iirho secondaryTensor:cyc name:nil]
                                                            name:nil];
            MPSGraphTensor *zcn = [gi minimumWithPrimaryTensor:[gi maximumWithPrimaryTensor:cpre secondaryTensor:il name:nil]
                                               secondaryTensor:iu name:nil];
            cyc = [gi additionWithPrimaryTensor:cyc
                                secondaryTensor:[gi multiplicationWithPrimaryTensor:irho
                                                                    secondaryTensor:[gi subtractionWithPrimaryTensor:vc secondaryTensor:zcn name:nil]
                                                                               name:nil]
                                           name:nil];
            czc = zcn;
        }

        MPSGraphTensorData *dP = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->b_P shape:@[@(B), @(n), @(n)] dataType:MPSDataTypeFloat32];
        MPSGraphTensorData *dq = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->b_q shape:@[@(B), @(n), @1] dataType:MPSDataTypeFloat32];
        MPSGraphTensorData *dA = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->b_A shape:@[@(B), @(m), @(n)] dataType:MPSDataTypeFloat32];
        MPSGraphTensorData *dAT = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->b_AT shape:@[@(B), @(n), @(m)] dataType:MPSDataTypeFloat32];
        MPSGraphTensorData *dl = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->b_l shape:@[@(B), @(m), @1] dataType:MPSDataTypeFloat32];
        MPSGraphTensorData *du = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->b_u shape:@[@(B), @(m), @1] dataType:MPSDataTypeFloat32];
        MPSGraphTensorData *dlb = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->b_lb shape:@[@(B), @(n), @1] dataType:MPSDataTypeFloat32];
        MPSGraphTensorData *dub = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->b_ub shape:@[@(B), @(n), @1] dataType:MPSDataTypeFloat32];
        MPSGraphTensorData *drho = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->b_rho shape:@[@(B), @1, @1] dataType:MPSDataTypeFloat32];
        MPSGraphTensorData *dirho = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->b_inv_rho shape:@[@(B), @1, @1] dataType:MPSDataTypeFloat32];
        MPSGraphTensorData *dsdI = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->b_sdiagI shape:@[@(B), @(n), @(n)] dataType:MPSDataTypeFloat32];
        MPSGraphTensorData *dMinv = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->b_Minv shape:@[@(B), @(n), @(n)] dataType:MPSDataTypeFloat32];

        MPSGraphTensorData *dx[2], *dzb[2], *dyb[2], *dzc[2], *dyc[2];
        for (int s = 0; s < 2; s++) {
            dx[s] = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->b_qx[s] shape:@[@(B), @(n), @1] dataType:MPSDataTypeFloat32];
            dzb[s] = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->b_qzb[s] shape:@[@(B), @(n), @1] dataType:MPSDataTypeFloat32];
            dyb[s] = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->b_qyb[s] shape:@[@(B), @(n), @1] dataType:MPSDataTypeFloat32];
            dzc[s] = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->b_qzc[s] shape:@[@(B), @(m), @1] dataType:MPSDataTypeFloat32];
            dyc[s] = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->b_qyc[s] shape:@[@(B), @(m), @1] dataType:MPSDataTypeFloat32];
        }

        NSDictionary *facFeeds = @{fP: dP, fA: dA, fAT: dAT, frho: drho, fsdI: dsdI};
        NSDictionary *facRes = @{fMinv: dMinv};
        // Two ping-pong directions: slot 0 -> slot 1, and slot 1 -> slot 0
        NSArray<NSDictionary *> *ppFeeds = @[
            @{iMinv: dMinv, iq: dq, iA: dA, iAT: dAT, il: dl, iu: du, ilb: dlb, iub: dub,
              irho: drho, iirho: dirho, ix: dx[0], izb: dzb[0], iyb: dyb[0], izc: dzc[0], iyc: dyc[0]},
            @{iMinv: dMinv, iq: dq, iA: dA, iAT: dAT, il: dl, iu: du, ilb: dlb, iub: dub,
              irho: drho, iirho: dirho, ix: dx[1], izb: dzb[1], iyb: dyb[1], izc: dzc[1], iyc: dyc[1]},
        ];
        NSArray<NSDictionary *> *ppRes = @[
            @{cx: dx[1], czb: dzb[1], cyb: dyb[1], czc: dzc[1], cyc: dyc[1]},
            @{cx: dx[0], czb: dzb[0], cyb: dyb[0], czc: dzc[0], cyc: dyc[0]},
        ];
        add_mpsg_variants(list, @"mpsg", OPT_CAND_QP_MPSG, gf, facFeeds, facRes,
                          gi, ppFeeds, ppRes);
    } @catch (NSException *ex) {
        (void)ex;
    }
}

static void build_lbfgsb_mpsg_cands(opt_vs_state *st,
                                    NSMutableArray<BMVsOptCand *> *list)
{
    const uint32_t N = st->d0, D = st->d1;
    const double l2 = st->ldesc.l2_reg;
    MPSGraphTensorData *dX = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->b_lX shape:@[@(N), @(D)] dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *dXT = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->b_lXT shape:@[@(D), @(N)] dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *dy = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->b_ly shape:@[@(N), @1] dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *dw = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->b_lw shape:@[@(D), @1] dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *df = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->b_lf shape:@[@1] dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *dg = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->b_lg shape:@[@(D), @1] dataType:MPSDataTypeFloat32];

    // Family 1: Manual explicit logistic forward + backward graph
    @try {
        MPSGraph *g = [MPSGraph new];
        MPSGraphTensor *tX = [g placeholderWithShape:@[@(N), @(D)] dataType:MPSDataTypeFloat32 name:@"X"];
        MPSGraphTensor *tXT = [g placeholderWithShape:@[@(D), @(N)] dataType:MPSDataTypeFloat32 name:@"XT"];
        MPSGraphTensor *ty = [g placeholderWithShape:@[@(N), @1] dataType:MPSDataTypeFloat32 name:@"y"];
        MPSGraphTensor *tw = [g placeholderWithShape:@[@(D), @1] dataType:MPSDataTypeFloat32 name:@"w"];
        MPSGraphTensor *tz = [g matrixMultiplicationWithPrimaryTensor:tX secondaryTensor:tw name:nil];
        MPSGraphTensor *tneg = [g negativeWithTensor:[g multiplicationWithPrimaryTensor:ty secondaryTensor:tz name:nil] name:nil];
        MPSGraphTensor *tone = [g constantWithScalar:1.0 dataType:MPSDataTypeFloat32];
        MPSGraphTensor *tpos = [g reLUWithTensor:tneg name:nil];
        MPSGraphTensor *tabs = [g absoluteWithTensor:tneg name:nil];
        MPSGraphTensor *tloss = [g additionWithPrimaryTensor:tpos
                                             secondaryTensor:[g logarithmWithTensor:[g additionWithPrimaryTensor:tone
                                                                                                 secondaryTensor:[g exponentWithTensor:[g negativeWithTensor:tabs name:nil] name:nil]
                                                                                                            name:nil]
                                                                               name:nil]
                                                        name:nil];
        MPSGraphTensor *tmean = [g meanOfTensor:tloss axes:@[@0, @1] name:nil];
        MPSGraphTensor *tw2 = [g reductionSumWithTensor:[g squareWithTensor:tw name:nil] axes:@[@0, @1] name:nil];
        MPSGraphTensor *tf0 = [g additionWithPrimaryTensor:tmean
                                           secondaryTensor:[g multiplicationWithPrimaryTensor:tw2
                                                                              secondaryTensor:[g constantWithScalar:(0.5 * l2) dataType:MPSDataTypeFloat32]
                                                                                         name:nil]
                                                      name:nil];
        MPSGraphTensor *tf = [g reshapeTensor:tf0 withShape:@[@1] name:nil];
        MPSGraphTensor *tsig = [g sigmoidWithTensor:tneg name:nil];
        MPSGraphTensor *td = [g multiplicationWithPrimaryTensor:[g multiplicationWithPrimaryTensor:ty secondaryTensor:tsig name:nil]
                                                secondaryTensor:[g constantWithScalar:(-1.0 / (double)N) dataType:MPSDataTypeFloat32]
                                                           name:nil];
        MPSGraphTensor *tg = [g additionWithPrimaryTensor:[g matrixMultiplicationWithPrimaryTensor:tXT secondaryTensor:td name:nil]
                                          secondaryTensor:[g multiplicationWithPrimaryTensor:tw
                                                                             secondaryTensor:[g constantWithScalar:l2 dataType:MPSDataTypeFloat32]
                                                                                        name:nil]
                                                     name:nil];
        add_mpsg_variants(list, @"mpsg.man", OPT_CAND_LBFGSB_MPSG, g,
                          @{tX: dX, tXT: dXT, ty: dy, tw: dw},
                          @{tf: df, tg: dg}, nil, nil, nil);
    } @catch (NSException *ex) {
        (void)ex;
    }

    // Family 2: MPSGraph autograd
    @try {
        MPSGraph *g = [MPSGraph new];
        MPSGraphTensor *tX = [g placeholderWithShape:@[@(N), @(D)] dataType:MPSDataTypeFloat32 name:@"X"];
        MPSGraphTensor *ty = [g placeholderWithShape:@[@(N), @1] dataType:MPSDataTypeFloat32 name:@"y"];
        MPSGraphTensor *tw = [g placeholderWithShape:@[@(D), @1] dataType:MPSDataTypeFloat32 name:@"w"];
        MPSGraphTensor *tz = [g matrixMultiplicationWithPrimaryTensor:tX secondaryTensor:tw name:nil];
        MPSGraphTensor *tneg = [g negativeWithTensor:[g multiplicationWithPrimaryTensor:ty secondaryTensor:tz name:nil] name:nil];
        MPSGraphTensor *tone = [g constantWithScalar:1.0 dataType:MPSDataTypeFloat32];
        MPSGraphTensor *tpos = [g reLUWithTensor:tneg name:nil];
        MPSGraphTensor *tabs = [g absoluteWithTensor:tneg name:nil];
        MPSGraphTensor *tloss = [g additionWithPrimaryTensor:tpos
                                             secondaryTensor:[g logarithmWithTensor:[g additionWithPrimaryTensor:tone
                                                                                                 secondaryTensor:[g exponentWithTensor:[g negativeWithTensor:tabs name:nil] name:nil]
                                                                                                            name:nil]
                                                                               name:nil]
                                                        name:nil];
        MPSGraphTensor *tmean = [g meanOfTensor:tloss axes:@[@0, @1] name:nil];
        MPSGraphTensor *tw2 = [g reductionSumWithTensor:[g squareWithTensor:tw name:nil] axes:@[@0, @1] name:nil];
        MPSGraphTensor *tf0 = [g additionWithPrimaryTensor:tmean
                                           secondaryTensor:[g multiplicationWithPrimaryTensor:tw2
                                                                              secondaryTensor:[g constantWithScalar:(0.5 * l2) dataType:MPSDataTypeFloat32]
                                                                                         name:nil]
                                                      name:nil];
        NSDictionary *grads = [g gradientForPrimaryTensor:tf0 withTensors:@[tw] name:nil];
        MPSGraphTensor *tg = grads[tw];
        MPSGraphTensor *tf = [g reshapeTensor:tf0 withShape:@[@1] name:nil];
        if (tg != nil) {
            add_mpsg_variants(list, @"mpsg.auto", OPT_CAND_LBFGSB_MPSG, g,
                              @{tX: dX, ty: dy, tw: dw},
                              @{tf: df, tg: dg}, nil, nil, nil);
        }
    } @catch (NSException *ex) {
        (void)ex;
    }
}

// ---------------------------------------------------------------------------
// L-BFGS-B Apple Baseline Outer Loop (Zero Allocation Inside Timing!)
// ---------------------------------------------------------------------------

static bm_status eval_lbfgsb_cand(opt_vs_state *st, BMVsOptCand *cand,
                                  int use_event, const double *x_d,
                                  double *f_out, double *g_out,
                                  double *gpu_ns_acc)
{
    const uint32_t N = st->d0, D = st->d1;
    const float l2 = (float)st->ldesc.l2_reg;
    float *wf = (float *)st->b_lw.contents;
    for (uint32_t j = 0u; j < D; j++) wf[j] = (float)x_d[j];

    if (cand.kind == OPT_CAND_LBFGSB_ACCEL_VFORCE_GCD) {
        const float *X = (const float *)st->b_lX.contents;
        const float *y = (const float *)st->b_ly.contents;
        float *z_all = st->lbfgs_cpu_ws;
        float *d_all = z_all + N;
        float *tmp_all = d_all + N;
        float *gpart = st->lbfgs_cpu_gpart;
        double f_parts[OPT_VS_CPU_PARTS] = {0};
        double *fp = f_parts;
        const size_t nblk = (N >= 512u) ? (size_t)OPT_VS_CPU_PARTS : 1u;
        dispatch_queue_t dq =
            dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
        dispatch_apply(nblk, dq, ^(size_t blk) {
            uint32_t lo = (uint32_t)(((uint64_t)blk * N) / nblk);
            uint32_t hi = (uint32_t)(((uint64_t)(blk + 1u) * N) / nblk);
            uint32_t m = hi - lo;
            float *zb = z_all + lo;
            float *db = d_all + lo;
            float *tb = tmp_all + lo;
            float *lg = gpart + blk * (size_t)D;
            const float *xb = X + (size_t)lo * D;
            const float *yb = y + lo;
            cblas_sgemv(CblasRowMajor, CblasNoTrans, (int)m, (int)D, 1.0f, xb,
                        (int)D, wf, 1, 0.0f, zb, 1);
            vDSP_vmul(yb, 1, zb, 1, zb, 1, m);
            float neg1 = -1.0f;
            vDSP_vsmul(zb, 1, &neg1, zb, 1, m);
            vDSP_vabs(zb, 1, tb, 1, m);
            vDSP_vsmul(tb, 1, &neg1, tb, 1, m);
            int im = (int)m;
            vvexpf(db, tb, &im);
            vvlog1pf(tb, db, &im);
            double f_loc = 0.0;
            for (uint32_t i = 0u; i < m; i++) {
                float zi = zb[i];
                float pos = zi > 0.0f ? zi : 0.0f;
                f_loc += (double)(pos + tb[i]);
                float e = db[i];
                float sig =
                    (zi >= 0.0f) ? (1.0f / (1.0f + e)) : (e / (1.0f + e));
                db[i] = -yb[i] * sig;
            }
            cblas_sgemv(CblasRowMajor, CblasTrans, (int)m, (int)D, 1.0f, xb,
                        (int)D, db, 1, 0.0f, lg, 1);
            fp[blk] = f_loc;
        });
        double f_sum = 0.0;
        for (size_t blk = 0u; blk < nblk; blk++) f_sum += f_parts[blk];
        double inv_n = 1.0 / (double)N;
        double w2 = 0.0;
        for (uint32_t j = 0u; j < D; j++) {
            double gs = 0.0;
            for (size_t blk = 0u; blk < nblk; blk++) {
                gs += (double)gpart[blk * (size_t)D + j];
            }
            double wj = (double)wf[j];
            w2 += wj * wj;
            g_out[j] = gs * inv_n + (double)l2 * wj;
        }
        *f_out = f_sum * inv_n + 0.5 * (double)l2 * w2;
        return BM_OK;
    }

    if (cand.kind == OPT_CAND_LBFGSB_ACCEL_VFORCE) {
        const float *X = (const float *)st->b_lX.contents;
        const float *y = (const float *)st->b_ly.contents;
        float *z = st->lbfgs_cpu_ws;
        float *d = z + N;
        float *tmp = d + N;
        float *gf = (float *)st->b_lg.contents;
        cblas_sgemv(CblasRowMajor, CblasNoTrans, (int)N, (int)D, 1.0f, X,
                    (int)D, wf, 1, 0.0f, z, 1);
        // neg_m = -y * z into z
        vDSP_vmul(y, 1, z, 1, z, 1, N);
        float neg1 = -1.0f;
        vDSP_vsmul(z, 1, &neg1, z, 1, N);
        // Overflow-safe softplus & sigmoid using vForce vvexpf + vvlog1pf
        // tmp = -|z|; exp_neg = exp(-|z|) into d
        vDSP_vabs(z, 1, tmp, 1, N);
        vDSP_vsmul(tmp, 1, &neg1, tmp, 1, N);
        int n_int = (int)N;
        vvexpf(d, tmp, &n_int);
        // loss = max(z, 0) + log1p(d)
        vvlog1pf(tmp, d, &n_int);
        float zero = 0.0f;
        float f_sum = 0.0f;
        for (uint32_t i = 0u; i < N; i++) {
            float zi = z[i];
            float pos = zi > zero ? zi : zero;
            f_sum += pos + tmp[i];
            float e = d[i];
            float sig = (zi >= 0.0f) ? (1.0f / (1.0f + e)) : (e / (1.0f + e));
            d[i] = -y[i] * sig;
        }
        float inv_n = 1.0f / (float)N;
        cblas_sgemv(CblasRowMajor, CblasTrans, (int)N, (int)D, inv_n, X, (int)D,
                    d, 1, 0.0f, gf, 1);
        double w2 = 0.0;
        for (uint32_t j = 0u; j < D; j++) {
            double wj = (double)wf[j];
            w2 += wj * wj;
            g_out[j] = (double)gf[j] + (double)l2 * wj;
        }
        *f_out = (double)f_sum / (double)N + 0.5 * (double)l2 * w2;
        return BM_OK;
    }

    // MPSGraph GPU evaluation
    @autoreleasepool {
        MPSCommandBuffer *mcb =
            [MPSCommandBuffer commandBufferFromCommandQueue:g_opt_queue];
        if (mcb == nil) return BM_ERR_METAL;
        if (cand.useExec) {
            [cand.exec encodeToCommandBuffer:mcb
                                 inputsArray:cand.execIn
                                resultsArray:cand.execOut
                         executionDescriptor:nil];
        } else {
            [cand.graph encodeToCommandBuffer:mcb
                                        feeds:cand.feeds
                             targetOperations:nil
                            resultsDictionary:cand.results
                          executionDescriptor:cand.execDesc];
        }
        double gns = 0.0;
        bm_status rc = opt_wait_cb(mcb, use_event, gpu_ns_acc ? &gns : NULL);
        if (rc != BM_OK) return rc;
        if (gpu_ns_acc != NULL) *gpu_ns_acc += gns;
    }
    const float *ff = (const float *)st->b_lf.contents;
    const float *gf = (const float *)st->b_lg.contents;
    *f_out = (double)ff[0];
    for (uint32_t j = 0u; j < D; j++) g_out[j] = (double)gf[j];
    return BM_OK;
}

static bm_status run_lbfgsb_base(opt_vs_state *st, BMVsOptCand *cand,
                                 int use_event, double *gpu_ns_out)
{
    const uint32_t D = st->d1;
    const uint32_t m_hist = st->ldesc.history;
    const uint32_t max_iters = st->ldesc.max_iters;
    const double gtol = st->ldesc.gtol;
    const float *lb_f = (const float *)st->b_llb.contents;
    const float *ub_f = (const float *)st->b_lub.contents;

    double *ws = st->lbfgs_opt_ws;
    double *x = ws;
    double *xt = x + D;
    double *g = xt + D;
    double *gt = g + D;
    double *dir = gt + D;
    double *q_v = dir + D;
    double *S = q_v + D;
    double *Y = S + (size_t)m_hist * D;
    double *rho_h = Y + (size_t)m_hist * D;
    double *alp_h = rho_h + m_hist;
    uint8_t *active = (uint8_t *)(alp_h + m_hist);

    for (uint32_t j = 0u; j < D; j++) {
        double x0 = 0.0;
        double lo = (double)lb_f[j], hi = (double)ub_f[j];
        if (x0 < lo) x0 = lo;
        if (x0 > hi) x0 = hi;
        x[j] = x0;
    }

    double gns_acc = 0.0;
    double f = 0.0;
    bm_status rc = eval_lbfgsb_cand(st, cand, use_event, x, &f, g,
                                    gpu_ns_out ? &gns_acc : NULL);
    if (rc != BM_OK) return rc;

    uint32_t hist_cnt = 0u, hist_head = 0u;
    for (uint32_t it = 0u; it < max_iters; it++) {
        double pg = 0.0;
        for (uint32_t j = 0u; j < D; j++) {
            double lo = (double)lb_f[j], hi = (double)ub_f[j];
            double px = x[j] - g[j];
            if (px < lo) px = lo;
            if (px > hi) px = hi;
            double d = fabs(px - x[j]);
            if (d > pg) pg = d;
            active[j] = ((isfinite(lo) && x[j] <= lo + 1e-7 && g[j] > 0.0) ||
                         (isfinite(hi) && x[j] >= hi - 1e-7 && g[j] < 0.0))
                            ? 1u
                            : 0u;
            q_v[j] = active[j] ? 0.0 : g[j];
        }
        if (pg <= gtol) break;

        double gamma = 1.0;
        int got_gamma = 0;
        uint8_t valid[32] = {0};
        for (uint32_t k = 0u; k < hist_cnt; k++) {
            uint32_t slot = (hist_head + m_hist - 1u - k) % m_hist;
            const double *sk = S + (size_t)slot * D;
            const double *yk = Y + (size_t)slot * D;
            double sy = 0.0, yy = 0.0, ss = 0.0, sq = 0.0;
            for (uint32_t j = 0u; j < D; j++) {
                if (!active[j]) {
                    sy += sk[j] * yk[j];
                    yy += yk[j] * yk[j];
                    ss += sk[j] * sk[j];
                    sq += sk[j] * q_v[j];
                }
            }
            if (sy > 1e-10 * sqrt(ss * yy) && sy > 1e-20 && yy > 1e-20) {
                valid[k] = 1u;
                rho_h[k] = 1.0 / sy;
                alp_h[k] = rho_h[k] * sq;
                if (!got_gamma) { gamma = sy / yy; got_gamma = 1; }
                for (uint32_t j = 0u; j < D; j++) {
                    if (!active[j]) q_v[j] -= alp_h[k] * yk[j];
                }
            }
        }
        if (!got_gamma) {
            double gn = 0.0;
            for (uint32_t j = 0u; j < D; j++) gn += q_v[j] * q_v[j];
            gn = sqrt(gn);
            gamma = (gn > 1.0) ? (1.0 / gn) : 1.0;
        }
        for (uint32_t j = 0u; j < D; j++) dir[j] = gamma * q_v[j];
        for (uint32_t rk = hist_cnt; rk > 0u; rk--) {
            uint32_t k = rk - 1u;
            if (!valid[k]) continue;
            uint32_t slot = (hist_head + m_hist - 1u - k) % m_hist;
            const double *sk = S + (size_t)slot * D;
            const double *yk = Y + (size_t)slot * D;
            double yr = 0.0;
            for (uint32_t j = 0u; j < D; j++) {
                if (!active[j]) yr += yk[j] * dir[j];
            }
            double diff = alp_h[k] - rho_h[k] * yr;
            for (uint32_t j = 0u; j < D; j++) {
                if (!active[j]) dir[j] += diff * sk[j];
            }
        }
        double dg = 0.0, g2 = 0.0, d2 = 0.0;
        for (uint32_t j = 0u; j < D; j++) {
            double lo = (double)lb_f[j], hi = (double)ub_f[j];
            double dj = active[j] ? 0.0 : -dir[j];
            if (!active[j] && ((isfinite(lo) && x[j] <= lo + 1e-7 && dj < 0.0) ||
                               (isfinite(hi) && x[j] >= hi - 1e-7 && dj > 0.0))) {
                dj = -gamma * g[j];
            }
            dir[j] = dj;
            if (!active[j]) {
                dg += dj * g[j];
                g2 += g[j] * g[j];
                d2 += dj * dj;
            }
        }
        if (!(dg < -1e-12 * sqrt(g2 * d2))) {
            double sc = sqrt(g2) > 1.0 ? (1.0 / sqrt(g2)) : 1.0;
            for (uint32_t j = 0u; j < D; j++) {
                dir[j] = active[j] ? 0.0 : (-sc * g[j]);
            }
        }

        double step = 1.0, ft = f;
        int accepted = 0;
        for (uint32_t ls = 0u; ls < 12u; ls++) {
            double gs = 0.0;
            for (uint32_t j = 0u; j < D; j++) {
                double lo = (double)lb_f[j], hi = (double)ub_f[j];
                double xn = x[j] + step * dir[j];
                if (xn < lo) xn = lo;
                if (xn > hi) xn = hi;
                xt[j] = xn;
                gs += g[j] * (xn - x[j]);
            }
            rc = eval_lbfgsb_cand(st, cand, use_event, xt, &ft, gt,
                                  gpu_ns_out ? &gns_acc : NULL);
            if (rc != BM_OK) return rc;
            if (isfinite(ft) && ft <= f + 1e-4 * gs) {
                accepted = 1;
                break;
            }
            step *= 0.5;
        }
        if (!accepted) break;

        double sy = 0.0, ss = 0.0, yy = 0.0;
        double *sd = S + (size_t)hist_head * D;
        double *yd = Y + (size_t)hist_head * D;
        for (uint32_t j = 0u; j < D; j++) {
            double sj = xt[j] - x[j];
            double yj = gt[j] - g[j];
            sd[j] = sj;
            yd[j] = yj;
            sy += sj * yj;
            ss += sj * sj;
            yy += yj * yj;
            x[j] = xt[j];
            g[j] = gt[j];
        }
        f = ft;
        if (sy > 1e-12 * sqrt(ss * yy) && sy > 1e-24) {
            hist_head = (hist_head + 1u) % m_hist;
            if (hist_cnt < m_hist) hist_cnt++;
        }
    }

    for (uint32_t j = 0u; j < D; j++) st->b_lx_out[j] = (float)x[j];
    if (gpu_ns_out != NULL) *gpu_ns_out = gns_acc;
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Unified Candidate & Ours Execution
// ---------------------------------------------------------------------------

static bm_status run_cand_once(opt_vs_state *st, BMVsOptCand *cand,
                               int use_event, double *gpu_ns_out)
{
    switch (cand.kind) {
    case OPT_CAND_KALMAN_ACCEL_CBLAS:
        run_kalman_accel(st, 0);
        return BM_OK;
    case OPT_CAND_KALMAN_ACCEL_VDSP:
        run_kalman_accel(st, 1);
        return BM_OK;
    case OPT_CAND_KALMAN_MPSG: {
        @autoreleasepool {
            MPSCommandBuffer *mcb =
                [MPSCommandBuffer commandBufferFromCommandQueue:g_opt_queue];
            if (mcb == nil) return BM_ERR_METAL;
            const uint32_t T = st->d3;
            for (uint32_t t = 0u; t < T; t++) {
                if (cand.useExec) {
                    [cand.exec encodeToCommandBuffer:mcb
                                         inputsArray:cand.stepExecIn[t]
                                        resultsArray:cand.stepExecOut[t]
                                 executionDescriptor:nil];
                } else {
                    [cand.graph encodeToCommandBuffer:mcb
                                                feeds:cand.stepFeeds[t]
                                     targetOperations:nil
                                    resultsDictionary:cand.stepResults[t]
                                  executionDescriptor:cand.execDesc];
                }
            }
            return opt_wait_cb(mcb, use_event, gpu_ns_out);
        }
    }
    case OPT_CAND_QP_ACCEL_SPOTRS:
        run_qp_accel(st, 0);
        return BM_OK;
    case OPT_CAND_QP_ACCEL_STRSV:
        run_qp_accel(st, 1);
        return BM_OK;
    case OPT_CAND_QP_MPSG: {
        // Reset initial ADMM state into slot 0 via fast shared memset/clamp
        const uint32_t B = st->d0, n = st->d1, m = st->d2;
        memset(st->b_qx[0].contents, 0, (size_t)B * n * sizeof(float));
        memset(st->b_qyb[0].contents, 0, (size_t)B * n * sizeof(float));
        memset(st->b_qyc[0].contents, 0, (size_t)B * m * sizeof(float));
        const float *lb_p = (const float *)st->b_lb.contents;
        const float *ub_p = (const float *)st->b_ub.contents;
        const float *l_p = (const float *)st->b_l.contents;
        const float *u_p = (const float *)st->b_u.contents;
        float *zb0 = (float *)st->b_qzb[0].contents;
        float *zc0 = (float *)st->b_qzc[0].contents;
        for (size_t i = 0u; i < (size_t)B * n; i++) {
            float z = 0.0f;
            if (z < lb_p[i]) z = lb_p[i];
            if (z > ub_p[i]) z = ub_p[i];
            zb0[i] = z;
        }
        for (size_t i = 0u; i < (size_t)B * m; i++) {
            float z = 0.0f;
            if (z < l_p[i]) z = l_p[i];
            if (z > u_p[i]) z = u_p[i];
            zc0[i] = z;
        }
        @autoreleasepool {
            MPSCommandBuffer *mcb =
                [MPSCommandBuffer commandBufferFromCommandQueue:g_opt_queue];
            if (mcb == nil) return BM_ERR_METAL;
            if (cand.useExec) {
                [cand.exec encodeToCommandBuffer:mcb
                                     inputsArray:cand.execIn
                                    resultsArray:cand.execOut
                             executionDescriptor:nil];
                for (uint32_t blk = 0u; blk < cand.qpBlocks; blk++) {
                    NSUInteger s = blk & 1u;
                    [cand.exec2 encodeToCommandBuffer:mcb
                                          inputsArray:cand.stepExecIn[s]
                                         resultsArray:cand.stepExecOut[s]
                                  executionDescriptor:nil];
                }
            } else {
                [cand.graph encodeToCommandBuffer:mcb
                                            feeds:cand.feeds
                                 targetOperations:nil
                                resultsDictionary:cand.results
                              executionDescriptor:cand.execDesc];
                for (uint32_t blk = 0u; blk < cand.qpBlocks; blk++) {
                    NSUInteger s = blk & 1u;
                    [cand.graph2 encodeToCommandBuffer:mcb
                                                 feeds:cand.stepFeeds[s]
                                      targetOperations:nil
                                     resultsDictionary:cand.stepResults[s]
                                   executionDescriptor:cand.execDesc2];
                }
            }
            cand.qpFinalSlot = (int)(cand.qpBlocks & 1u);
            return opt_wait_cb(mcb, use_event, gpu_ns_out);
        }
    }
    case OPT_CAND_NNLS_ACCEL_BPP_POTRF:
    case OPT_CAND_NNLS_ACCEL_BPP_DPOSV:
    case OPT_CAND_NNLS_ACCEL_LH:
        run_nnls_accel(st, cand.kind);
        return BM_OK;
    case OPT_CAND_LBFGSB_ACCEL_VFORCE:
    case OPT_CAND_LBFGSB_ACCEL_VFORCE_GCD:
    case OPT_CAND_LBFGSB_MPSG:
        return run_lbfgsb_base(st, cand, use_event, gpu_ns_out);
    }
    return BM_ERR_UNSUPPORTED;
}

static bm_status run_ours_once(opt_vs_state *st, double *gpu_ns_out)
{
    switch (st->which) {
    case OPT_VS_GPU_KALMAN_F32:
    case OPT_VS_HETERO_KALMAN_F32:
        return bm_gpu_opt_kalman_filter(
            st->eng, &st->kdesc, (__bridge void *)st->o_F, NULL,
            (__bridge void *)st->o_H, (__bridge void *)st->o_Q,
            (__bridge void *)st->o_R, (__bridge void *)st->o_x0,
            (__bridge void *)st->o_P0, (__bridge void *)st->o_Y, NULL,
            (__bridge void *)st->o_xo, (__bridge void *)st->o_Po, NULL,
            gpu_ns_out);
    case OPT_VS_GPU_QP_F32:
    case OPT_VS_HETERO_QP_F32:
        return bm_gpu_opt_qp_admm(
            st->eng, &st->qdesc, (__bridge void *)st->o_P,
            (__bridge void *)st->o_q, (__bridge void *)st->o_A,
            (__bridge void *)st->o_l, (__bridge void *)st->o_u,
            (__bridge void *)st->o_lb, (__bridge void *)st->o_ub,
            (__bridge void *)st->o_qx, (__bridge void *)st->o_qy, NULL,
            gpu_ns_out);
    case OPT_VS_CPU_NNLS_F64:
        return bm_cpu_opt_nnls_f64(&st->ndesc, st->o_nA, st->o_nB, st->o_nX,
                                   NULL, 0u);
    case OPT_VS_GPU_LBFGSB_F32:
        return bm_gpu_opt_lbfgsb(
            st->eng, &st->ldesc, (__bridge void *)st->o_lX,
            (__bridge void *)st->o_ly, (__bridge void *)st->o_llb,
            (__bridge void *)st->o_lub, NULL, (__bridge void *)st->o_lx, NULL,
            gpu_ns_out);
    }
    return BM_ERR_UNSUPPORTED;
}

static bm_status trial_cand(opt_vs_state *st, BMVsOptCand *cand, int use_event,
                            double first_ns, double *wall_out)
{
    if (first_ns > 5e8) {
        *wall_out = first_ns;
        return BM_OK;
    }
    int reps = (first_ns > 5e7) ? 3 : OPT_VS_TRIAL_SAMPLES;
    if (first_ns < (double)OPT_VS_TRIAL_WARM_NS) {
        uint64_t tw = bm_cpu_now_ns();
        do {
            bm_status rc = run_cand_once(st, cand, use_event, NULL);
            if (rc != BM_OK) return rc;
        } while (bm_cpu_now_ns() - tw < OPT_VS_TRIAL_WARM_NS);
    }
    double samples[OPT_VS_TRIAL_SAMPLES];
    for (int i = 0; i < reps; i++) {
        uint64_t t0 = bm_cpu_now_ns();
        bm_status rc = run_cand_once(st, cand, use_event, NULL);
        uint64_t t1 = bm_cpu_now_ns();
        if (rc != BM_OK) return rc;
        samples[i] = (double)(t1 - t0);
    }
    *wall_out = opt_median(samples, reps);
    return BM_OK;
}

static bm_status opt_vs_sample(void *vstate, int side, uint32_t calls,
                               uint64_t *ns_out)
{
    opt_vs_state *st = (opt_vs_state *)vstate;
    uint64_t t0 = bm_cpu_now_ns();
    for (uint32_t c = 0u; c < calls; c++) {
        bm_status rc = (side == VS_OURS)
                           ? run_ours_once(st, NULL)
                           : run_cand_once(st, st->winner, st->winner.useEvent,
                                           NULL);
        if (rc != BM_OK) return rc;
    }
    *ns_out = bm_cpu_now_ns() - t0;
    return BM_OK;
}

static void opt_vs_release(void *vstate)
{
    if (vstate == NULL) return;
    opt_vs_state *st = (opt_vs_state *)vstate;
    @autoreleasepool {
        if (st->eng != NULL) {
            bm_gpu_opt_free(st->eng);
            st->eng = NULL;
        }
        st->o_F = nil; st->o_H = nil; st->o_Q = nil; st->o_R = nil;
        st->o_x0 = nil; st->o_P0 = nil; st->o_Y = nil; st->o_xo = nil; st->o_Po = nil;
        st->b_F = nil; st->b_FT = nil; st->b_H = nil; st->b_HT = nil;
        st->b_Q = nil; st->b_R = nil; st->b_I = nil; st->b_x0 = nil;
        st->b_P0 = nil; st->b_Y = nil; st->b_xo = nil;
        st->b_Po = nil; st->b_P_ping = nil; st->b_P_pong = nil;
        free(st->kalman_cpu_ws);

        st->o_P = nil; st->o_q = nil; st->o_A = nil; st->o_l = nil;
        st->o_u = nil; st->o_lb = nil; st->o_ub = nil; st->o_qx = nil; st->o_qy = nil;
        st->b_P = nil; st->b_q = nil; st->b_A = nil; st->b_AT = nil;
        st->b_l = nil; st->b_u = nil; st->b_lb = nil; st->b_ub = nil;
        st->b_rho = nil; st->b_inv_rho = nil; st->b_sdiagI = nil; st->b_Minv = nil;
        for (int s = 0; s < 2; s++) {
            st->b_qx[s] = nil; st->b_qzb[s] = nil; st->b_qyb[s] = nil;
            st->b_qzc[s] = nil; st->b_qyc[s] = nil;
        }
        st->b_qx_cpu = nil; st->b_qy_cpu = nil;
        free(st->qp_cpu_ws);
        free(st->qp_rho_host);

        free(st->o_nA); free(st->o_nB); free(st->o_nX);
        free(st->b_nA); free(st->b_nB); free(st->b_nX);
        free(st->b_nG); free(st->b_nC); free(st->nnls_cpu_ws);

        st->o_lX = nil; st->o_ly = nil; st->o_llb = nil; st->o_lub = nil; st->o_lx = nil;
        st->b_lX = nil; st->b_lXT = nil; st->b_ly = nil; st->b_llb = nil;
        st->b_lub = nil; st->b_lw = nil; st->b_lf = nil; st->b_lg = nil;
        free(st->b_lx_out);
        free(st->lbfgs_cpu_ws);
        free(st->lbfgs_cpu_gpart);
        free(st->lbfgs_opt_ws);

        st->winner = nil;
    }
    free(st);
}

// ---------------------------------------------------------------------------
// 100%-Element Verification Across All 6 Cases (+ --corrupt Injection!)
// ---------------------------------------------------------------------------

typedef struct opt_ref_bundle {
    double *kalman_x;
    double *kalman_P;
    double lbfgsb_ref_f;
} opt_ref_bundle;

static void verify_opt_side(opt_vs_state *st, const opt_ref_bundle *ref,
                            int side, BMVsOptCand *cand, int corrupt,
                            int *pass_out, char *msg, size_t msg_sz)
{
    if (st->which == OPT_VS_GPU_KALMAN_F32 ||
        st->which == OPT_VS_HETERO_KALMAN_F32) {
        const uint32_t B = st->d0, n = st->d1, T = st->d3;
        const size_t nn = (size_t)n * n;
        int is_tb = (side == VS_BASE && cand != nil &&
                     cand.kind == OPT_CAND_KALMAN_MPSG);
        NSArray<id<MTLBuffer>> *x_steps = is_tb ? cand.kalmanXSteps : nil;
        float *xp = (side == VS_OURS)
                        ? (float *)st->o_xo.contents
                        : (is_tb ? (float *)x_steps[0].contents
                                 : (float *)st->b_xo.contents);
        float *Pp = (side == VS_OURS)
                        ? (float *)st->o_Po.contents
                        : (is_tb ? (float *)((T & 1u) ? st->b_P_ping.contents
                                                      : st->b_P_pong.contents)
                                 : (float *)st->b_Po.contents);
        if (corrupt) xp[0] = NAN;

        double pe_x[OPT_VS_CPU_PARTS] = {0};
        double pe_P[OPT_VS_CPU_PARTS] = {0};
        int p_nan[OPT_VS_CPU_PARTS] = {0};
        double *p_ex = pe_x, *p_eP = pe_P;
        int *p_nn = p_nan;
        dispatch_queue_t dq =
            dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
        dispatch_apply((size_t)OPT_VS_CPU_PARTS, dq, ^(size_t part) {
            uint32_t b0 = (uint32_t)(((uint64_t)B * part) / OPT_VS_CPU_PARTS);
            uint32_t b1 =
                (uint32_t)(((uint64_t)B * (part + 1u)) / OPT_VS_CPU_PARTS);
            double ex = 0.0, eP = 0.0;
            int nanf = 0;
            for (uint32_t b = b0; b < b1 && !nanf; b++) {
                const double *rx = ref->kalman_x + (size_t)b * T * n;
                const double *rP = ref->kalman_P + (size_t)b * nn;
                for (uint32_t t = 0u; t < T; t++) {
                    const float *xt_buf =
                        is_tb ? ((const float *)x_steps[t].contents + (size_t)b * n)
                              : (xp + ((size_t)b * T + t) * n);
                    for (uint32_t i = 0u; i < n; i++) {
                        float v = xt_buf[i];
                        if (!isfinite(v)) { nanf = 1; break; }
                        double d = fabs((double)v - rx[(size_t)t * n + i]);
                        if (d > ex) ex = d;
                    }
                    if (nanf) break;
                }
                if (nanf) break;
                for (size_t k = 0u; k < nn; k++) {
                    float v = Pp[(size_t)b * nn + k];
                    if (!isfinite(v)) { nanf = 1; break; }
                    double d = fabs((double)v - rP[k]);
                    if (d > eP) eP = d;
                }
            }
            p_ex[part] = ex;
            p_eP[part] = eP;
            p_nn[part] = nanf;
        });
        double wx = 0.0, wP = 0.0;
        int any_nan = 0;
        for (uint32_t p = 0u; p < OPT_VS_CPU_PARTS; p++) {
            if (p_nan[p]) any_nan = 1;
            if (pe_x[p] > wx) wx = pe_x[p];
            if (pe_P[p] > wP) wP = pe_P[p];
        }
        int ok = (!any_nan && wx <= 2e-3 && wP <= 2e-3);
        *pass_out = ok;
        if (any_nan) {
            snprintf(msg, msg_sz, "non-finite x/P (bound=acc_f32<=2e-3)");
        } else {
            snprintf(msg, msg_sz, "max_x=%.2e max_P=%.2e (bound=acc_f32<=2e-3)",
                     wx, wP);
        }
        return;
    }

    if (st->which == OPT_VS_GPU_QP_F32 || st->which == OPT_VS_HETERO_QP_F32) {
        const uint32_t B = st->d0, n = st->d1, m = st->d2;
        int is_mpsg = (side == VS_BASE && cand != nil &&
                       cand.kind == OPT_CAND_QP_MPSG);
        float *xp = (side == VS_OURS)
                        ? (float *)st->o_qx.contents
                        : (is_mpsg ? (float *)st->b_qx[cand.qpFinalSlot].contents
                                   : (float *)st->b_qx_cpu.contents);
        float *yp = (side == VS_OURS)
                        ? (float *)st->o_qy.contents
                        : (is_mpsg ? (float *)st->b_qyc[cand.qpFinalSlot].contents
                                   : (float *)st->b_qy_cpu.contents);
        if (corrupt) xp[0] = NAN;
        const float *Pp = (side == VS_OURS) ? (const float *)st->o_P.contents
                                            : (const float *)st->b_P.contents;
        const float *qp = (side == VS_OURS) ? (const float *)st->o_q.contents
                                            : (const float *)st->b_q.contents;
        const float *Ap = (side == VS_OURS) ? (const float *)st->o_A.contents
                                            : (const float *)st->b_A.contents;
        const float *lp = (side == VS_OURS) ? (const float *)st->o_l.contents
                                            : (const float *)st->b_l.contents;
        const float *up = (side == VS_OURS) ? (const float *)st->o_u.contents
                                            : (const float *)st->b_u.contents;
        const float *lbp = (side == VS_OURS) ? (const float *)st->o_lb.contents
                                             : (const float *)st->b_lb.contents;
        const float *ubp = (side == VS_OURS) ? (const float *)st->o_ub.contents
                                             : (const float *)st->b_ub.contents;
        verify_qp_batch_d(B, n, m, Pp, qp, Ap, lp, up, lbp, ubp, xp, yp,
                          pass_out, msg, msg_sz);
        return;
    }

    if (st->which == OPT_VS_CPU_NNLS_F64) {
        double *Xp = (side == VS_OURS) ? st->o_nX : st->b_nX;
        const double *Ap = (side == VS_OURS) ? st->o_nA : st->b_nA;
        const double *Bp = (side == VS_OURS) ? st->o_nB : st->b_nB;
        if (corrupt) Xp[0] = NAN;
        verify_nnls_f64_d(st->d0, st->d1, st->d2, Ap, Bp, Xp, pass_out, msg,
                          msg_sz);
        return;
    }

    if (st->which == OPT_VS_GPU_LBFGSB_F32) {
        float *xp = (side == VS_OURS) ? (float *)st->o_lx.contents
                                      : st->b_lx_out;
        if (corrupt) xp[0] = NAN;
        const float *Xp = (side == VS_OURS) ? (const float *)st->o_lX.contents
                                            : (const float *)st->b_lX.contents;
        const float *yp = (side == VS_OURS) ? (const float *)st->o_ly.contents
                                            : (const float *)st->b_ly.contents;
        const float *lbp = (side == VS_OURS) ? (const float *)st->o_llb.contents
                                             : (const float *)st->b_llb.contents;
        const float *ubp = (side == VS_OURS) ? (const float *)st->o_lub.contents
                                             : (const float *)st->b_lub.contents;
        verify_lbfgsb_f32_d(st->d0, st->d1, st->ldesc.l2_reg, Xp, yp, lbp, ubp,
                            xp, ref->lbfgsb_ref_f, pass_out, msg, msg_sz);
    }
}

// ---------------------------------------------------------------------------
// Public Entry Point: vs_opt_prepare
// ---------------------------------------------------------------------------

bm_status vs_opt_prepare(const vs_request *request, vs_pair *pair,
                         char *message, size_t message_size)
{
    memset(pair, 0, sizeof *pair);
    opt_vs_case which;
    int is_hetero = 0, is_cpu = 0;
    if (strcmp(request->name, "gpu.opt.kalman.f32") == 0) {
        which = OPT_VS_GPU_KALMAN_F32;
    } else if (strcmp(request->name, "opt.hetero.kalman.f32") == 0) {
        which = OPT_VS_HETERO_KALMAN_F32;
        is_hetero = 1;
    } else if (strcmp(request->name, "gpu.opt.qp.f32") == 0) {
        which = OPT_VS_GPU_QP_F32;
    } else if (strcmp(request->name, "opt.hetero.qp.f32") == 0) {
        which = OPT_VS_HETERO_QP_F32;
        is_hetero = 1;
    } else if (strcmp(request->name, "cpu.opt.nnls.f64") == 0) {
        which = OPT_VS_CPU_NNLS_F64;
        is_cpu = 1;
    } else if (strcmp(request->name, "gpu.opt.lbfgsb.f32") == 0) {
        which = OPT_VS_GPU_LBFGSB_F32;
    } else {
        snprintf(message, message_size, "unknown opt case: %s", request->name);
        return BM_ERR_ARG;
    }

    if (!is_cpu) {
        bm_status rc = open_opt_metal(message, message_size);
        if (rc != BM_OK) return rc;
    }

    opt_vs_state *st = (opt_vs_state *)calloc(1u, sizeof *st);
    if (st == NULL) return BM_ERR_MEMORY;
    st->which = which;
    st->is_hetero = is_hetero;
    st->is_cpu_case = is_cpu;

    opt_ref_bundle ref = {0};
    double ideal_bytes = 0.0, ideal_flops = 0.0;

    @autoreleasepool {
        NSMutableArray<BMVsOptCand *> *cands = [NSMutableArray new];

        if (which == OPT_VS_GPU_KALMAN_F32 ||
            which == OPT_VS_HETERO_KALMAN_F32) {
            if (request->dim_count != 4) {
                snprintf(message, message_size,
                         "%s expects BxnxmxT (4 dims)", request->name);
                opt_vs_release(st);
                return BM_ERR_ARG;
            }
            uint32_t B = (uint32_t)request->dims[0];
            uint32_t n = (uint32_t)request->dims[1];
            uint32_t m = (uint32_t)request->dims[2];
            uint32_t T = (uint32_t)request->dims[3];
            st->d0 = B; st->d1 = n; st->d2 = m; st->d3 = T;
            st->kdesc = (bm_opt_kalman_desc){
                .batch = B, .steps = T, .state_dim = n, .meas_dim = m,
                .ctrl_dim = 0u, .shared_model = 0u, .joseph_form = 1u,
                .store_all_P = 0u};

            size_t nn = (size_t)n * n, nm = (size_t)n * m, mm = (size_t)m * m;
            st->o_F = opt_new_shared((size_t)B * nn * sizeof(float));
            st->o_H = opt_new_shared((size_t)B * nm * sizeof(float));
            st->o_Q = opt_new_shared((size_t)B * nn * sizeof(float));
            st->o_R = opt_new_shared((size_t)B * mm * sizeof(float));
            st->o_x0 = opt_new_shared((size_t)B * n * sizeof(float));
            st->o_P0 = opt_new_shared((size_t)B * nn * sizeof(float));
            st->o_Y = opt_new_shared((size_t)B * T * m * sizeof(float));
            st->o_xo = opt_new_shared((size_t)B * T * n * sizeof(float));
            st->o_Po = opt_new_shared((size_t)B * nn * sizeof(float));

            st->b_F = opt_new_shared((size_t)B * nn * sizeof(float));
            st->b_FT = opt_new_shared((size_t)B * nn * sizeof(float));
            st->b_H = opt_new_shared((size_t)B * nm * sizeof(float));
            st->b_HT = opt_new_shared((size_t)B * nm * sizeof(float));
            st->b_Q = opt_new_shared((size_t)B * nn * sizeof(float));
            st->b_R = opt_new_shared((size_t)B * mm * sizeof(float));
            st->b_I = opt_new_shared(nn * sizeof(float));
            st->b_x0 = opt_new_shared((size_t)B * n * sizeof(float));
            st->b_P0 = opt_new_shared((size_t)B * nn * sizeof(float));
            st->b_Y = opt_new_shared((size_t)B * T * m * sizeof(float));
            st->b_xo = opt_new_shared((size_t)B * T * n * sizeof(float));
            st->b_Po = opt_new_shared((size_t)B * nn * sizeof(float));
            st->b_P_ping = opt_new_shared((size_t)B * nn * sizeof(float));
            st->b_P_pong = opt_new_shared((size_t)B * nn * sizeof(float));

            st->kalman_cpu_ws_per_part = 5u * nn + 5u * nm + mm + 2u * n + m + 64u;
            st->kalman_cpu_ws = (float *)calloc(
                (size_t)OPT_VS_CPU_PARTS * st->kalman_cpu_ws_per_part,
                sizeof(float));

            fill_kalman_batch(B, n, m, T, (float *)st->o_F.contents,
                              (float *)st->o_H.contents,
                              (float *)st->o_Q.contents,
                              (float *)st->o_R.contents,
                              (float *)st->o_x0.contents,
                              (float *)st->o_P0.contents,
                              (float *)st->o_Y.contents);
            memcpy(st->b_F.contents, st->o_F.contents, st->o_F.length);
            memcpy(st->b_H.contents, st->o_H.contents, st->o_H.length);
            memcpy(st->b_Q.contents, st->o_Q.contents, st->o_Q.length);
            memcpy(st->b_R.contents, st->o_R.contents, st->o_R.length);
            memcpy(st->b_x0.contents, st->o_x0.contents, st->o_x0.length);
            memcpy(st->b_P0.contents, st->o_P0.contents, st->o_P0.length);
            memcpy(st->b_Y.contents, st->o_Y.contents, st->o_Y.length);

            // Precompute transposes outside timing (zero layout tax!)
            const float *Fp = (const float *)st->b_F.contents;
            const float *Hp = (const float *)st->b_H.contents;
            float *FTp = (float *)st->b_FT.contents;
            float *HTp = (float *)st->b_HT.contents;
            float *Ip = (float *)st->b_I.contents;
            memset(Ip, 0, nn * sizeof(float));
            for (uint32_t i = 0u; i < n; i++) Ip[(size_t)i * n + i] = 1.0f;
            for (uint32_t b = 0u; b < B; b++) {
                for (uint32_t i = 0u; i < n; i++)
                    for (uint32_t j = 0u; j < n; j++)
                        FTp[(size_t)b * nn + (size_t)j * n + i] =
                            Fp[(size_t)b * nn + (size_t)i * n + j];
                for (uint32_t i = 0u; i < m; i++)
                    for (uint32_t j = 0u; j < n; j++)
                        HTp[(size_t)b * nm + (size_t)j * m + i] =
                            Hp[(size_t)b * nm + (size_t)i * n + j];
            }

            ref.kalman_x = (double *)malloc((size_t)B * T * n * sizeof(double));
            ref.kalman_P = (double *)malloc((size_t)B * nn * sizeof(double));
            compute_ref_kalman_all(B, n, m, T, (const float *)st->o_F.contents,
                                   (const float *)st->o_H.contents,
                                   (const float *)st->o_Q.contents,
                                   (const float *)st->o_R.contents,
                                   (const float *)st->o_x0.contents,
                                   (const float *)st->o_P0.contents,
                                   (const float *)st->o_Y.contents,
                                   ref.kalman_x, ref.kalman_P);

            bm_status rc = bm_gpu_opt_create(
                (__bridge void *)g_opt_dev, (__bridge void *)g_opt_queue,
                is_hetero ? BM_OPT_HETERO : BM_OPT_GPU, &st->eng, message,
                message_size);
            if (rc != BM_OK) {
                free(ref.kalman_x); free(ref.kalman_P);
                opt_vs_release(st);
                return rc;
            }

            // Build Accelerate & MPSGraph candidates
            BMVsOptCand *c1 = [BMVsOptCand new];
            c1.name = @"accel.cblas";
            c1.kind = OPT_CAND_KALMAN_ACCEL_CBLAS;
            c1.isCpu = 1;
            [cands addObject:c1];

            BMVsOptCand *c2 = [BMVsOptCand new];
            c2.name = @"accel.vdsp";
            c2.kind = OPT_CAND_KALMAN_ACCEL_VDSP;
            c2.isCpu = 1;
            [cands addObject:c2];

            if ((uint64_t)B * (uint64_t)T <= 131072ull) {
                build_kalman_mpsg_cands(st, cands);
            }

            double dn = (double)n, dm = (double)m;
            ideal_flops = (double)B * (double)T *
                          (8.0 * dn * dn * dn + 6.0 * dn * dn * dm +
                           6.0 * dn * dm * dm + dm * dm * dm / 3.0);
            ideal_bytes = (double)B *
                          (3.0 * (double)nn + (double)nm + (double)mm + dn +
                           (double)T * dm + (double)T * dn + (double)nn) *
                          sizeof(float);

        } else if (which == OPT_VS_GPU_QP_F32 ||
                   which == OPT_VS_HETERO_QP_F32) {
            if (request->dim_count != 3) {
                snprintf(message, message_size, "%s expects Bxnxm (3 dims)",
                         request->name);
                opt_vs_release(st);
                return BM_ERR_ARG;
            }
            uint32_t B = (uint32_t)request->dims[0];
            uint32_t n = (uint32_t)request->dims[1];
            uint32_t m = (uint32_t)request->dims[2];
            st->d0 = B; st->d1 = n; st->d2 = m;
            st->qdesc = (bm_opt_qp_desc){
                .batch = B, .n = n, .m = m, .shared_pa = 0u, .max_iters = 400u,
                .check_interval = 25u, .adaptive_rho = 0u, .rho = 0.0,
                .sigma = 1e-6, .alpha = 1.6, .eps_abs = 1e-4, .eps_rel = 1e-4};

            size_t nn = (size_t)n * n, mn = (size_t)m * n;
            st->o_P = opt_new_shared((size_t)B * nn * sizeof(float));
            st->o_q = opt_new_shared((size_t)B * n * sizeof(float));
            st->o_A = opt_new_shared((size_t)B * mn * sizeof(float));
            st->o_l = opt_new_shared((size_t)B * m * sizeof(float));
            st->o_u = opt_new_shared((size_t)B * m * sizeof(float));
            st->o_lb = opt_new_shared((size_t)B * n * sizeof(float));
            st->o_ub = opt_new_shared((size_t)B * n * sizeof(float));
            st->o_qx = opt_new_shared((size_t)B * n * sizeof(float));
            st->o_qy = opt_new_shared((size_t)B * m * sizeof(float));

            st->b_P = opt_new_shared((size_t)B * nn * sizeof(float));
            st->b_q = opt_new_shared((size_t)B * n * sizeof(float));
            st->b_A = opt_new_shared((size_t)B * mn * sizeof(float));
            st->b_AT = opt_new_shared((size_t)B * mn * sizeof(float));
            st->b_l = opt_new_shared((size_t)B * m * sizeof(float));
            st->b_u = opt_new_shared((size_t)B * m * sizeof(float));
            st->b_lb = opt_new_shared((size_t)B * n * sizeof(float));
            st->b_ub = opt_new_shared((size_t)B * n * sizeof(float));
            st->b_rho = opt_new_shared((size_t)B * sizeof(float));
            st->b_inv_rho = opt_new_shared((size_t)B * sizeof(float));
            st->b_sdiagI = opt_new_shared((size_t)B * nn * sizeof(float));
            st->b_Minv = opt_new_shared((size_t)B * nn * sizeof(float));
            for (int s = 0; s < 2; s++) {
                st->b_qx[s] = opt_new_shared((size_t)B * n * sizeof(float));
                st->b_qzb[s] = opt_new_shared((size_t)B * n * sizeof(float));
                st->b_qyb[s] = opt_new_shared((size_t)B * n * sizeof(float));
                st->b_qzc[s] = opt_new_shared((size_t)B * m * sizeof(float));
                st->b_qyc[s] = opt_new_shared((size_t)B * m * sizeof(float));
            }
            st->b_qx_cpu = opt_new_shared((size_t)B * n * sizeof(float));
            st->b_qy_cpu = opt_new_shared((size_t)B * m * sizeof(float));
            st->qp_rho_host = (float *)malloc((size_t)B * sizeof(float));
            st->qp_cpu_ws_per_part = nn + 6u * n + 4u * m + 64u;
            st->qp_cpu_ws = (float *)calloc(
                (size_t)OPT_VS_CPU_PARTS * st->qp_cpu_ws_per_part,
                sizeof(float));

            fill_qp_batch(B, n, m, (float *)st->o_P.contents,
                          (float *)st->o_q.contents, (float *)st->o_A.contents,
                          (float *)st->o_l.contents, (float *)st->o_u.contents,
                          (float *)st->o_lb.contents,
                          (float *)st->o_ub.contents);
            memcpy(st->b_P.contents, st->o_P.contents, st->o_P.length);
            memcpy(st->b_q.contents, st->o_q.contents, st->o_q.length);
            memcpy(st->b_A.contents, st->o_A.contents, st->o_A.length);
            memcpy(st->b_l.contents, st->o_l.contents, st->o_l.length);
            memcpy(st->b_u.contents, st->o_u.contents, st->o_u.length);
            memcpy(st->b_lb.contents, st->o_lb.contents, st->o_lb.length);
            memcpy(st->b_ub.contents, st->o_ub.contents, st->o_ub.length);

            // Precompute exact scale-invariant rho, A^T, and sdiag*I outside timing
            const float *Pp = (const float *)st->b_P.contents;
            const float *Ap = (const float *)st->b_A.contents;
            float *ATp = (float *)st->b_AT.contents;
            float *rhop = (float *)st->b_rho.contents;
            float *irhop = (float *)st->b_inv_rho.contents;
            float *sdI = (float *)st->b_sdiagI.contents;
            memset(sdI, 0, st->b_sdiagI.length);
            for (uint32_t b = 0u; b < B; b++) {
                double trP = 0.0, a2 = 0.0;
                for (uint32_t i = 0u; i < n; i++) {
                    trP += (double)Pp[(size_t)b * nn + (size_t)i * n + i];
                }
                for (uint32_t i = 0u; i < m; i++) {
                    for (uint32_t j = 0u; j < n; j++) {
                        float av = Ap[(size_t)b * mn + (size_t)i * n + j];
                        ATp[(size_t)b * mn + (size_t)j * m + i] = av;
                        a2 += (double)av * (double)av;
                    }
                }
                double mp = trP / (double)n;
                double ma = fmax(a2 / (double)m, 0.05);
                float rv = (float)fmin(fmax(mp / ma, 0.1), 1000.0);
                st->qp_rho_host[b] = rv;
                rhop[b] = rv;
                irhop[b] = 1.0f / rv;
                for (uint32_t i = 0u; i < n; i++) {
                    sdI[(size_t)b * nn + (size_t)i * n + i] = 1e-6f + rv;
                }
            }

            bm_status rc = bm_gpu_opt_create(
                (__bridge void *)g_opt_dev, (__bridge void *)g_opt_queue,
                is_hetero ? BM_OPT_HETERO : BM_OPT_GPU, &st->eng, message,
                message_size);
            if (rc != BM_OK) {
                opt_vs_release(st);
                return rc;
            }

            BMVsOptCand *c1 = [BMVsOptCand new];
            c1.name = @"accel.spotrs";
            c1.kind = OPT_CAND_QP_ACCEL_SPOTRS;
            c1.isCpu = 1;
            [cands addObject:c1];

            BMVsOptCand *c2 = [BMVsOptCand new];
            c2.name = @"accel.strsv";
            c2.kind = OPT_CAND_QP_ACCEL_STRSV;
            c2.isCpu = 1;
            [cands addObject:c2];

            build_qp_mpsg_cands(st, cands);

            // Probe minimum 10-iter block count for MPSGraph QP candidates to pass 100% KKT
            uint32_t mpsg_blocks = 0u;
            for (BMVsOptCand *c in cands) {
                if (c.kind != OPT_CAND_QP_MPSG) continue;
                if (mpsg_blocks == 0u) {
                    const uint32_t probes[] = {5u, 8u, 12u, 18u, 25u, 40u};
                    for (size_t pi = 0u; pi < 6u; pi++) {
                        c.qpBlocks = probes[pi];
                        if (run_cand_once(st, c, 0, NULL) != BM_OK) break;
                        int ok = 0;
                        char tmp[160] = {0};
                        verify_opt_side(st, &ref, VS_BASE, c, 0, &ok, tmp,
                                        sizeof tmp);
                        if (ok) {
                            mpsg_blocks = probes[pi];
                            break;
                        }
                    }
                    if (mpsg_blocks == 0u) mpsg_blocks = 40u;
                }
                c.qpBlocks = mpsg_blocks;
            }

            double dn = (double)n, dm = (double)m;
            double nom_it = (mpsg_blocks > 0u) ? (double)(mpsg_blocks * 10u) : 100.0;
            ideal_flops = (double)B *
                          (dm * dn * dn + dn * dn * dn / 3.0 +
                           nom_it * (2.0 * dn * dn + 4.0 * dm * dn));
            ideal_bytes =
                (double)B * ((double)nn + (double)mn + 4.0 * dn + 3.0 * dm) *
                sizeof(float);

        } else if (which == OPT_VS_CPU_NNLS_F64) {
            if (request->dim_count != 3) {
                snprintf(message, message_size, "%s expects mxnxK (3 dims)",
                         request->name);
                opt_vs_release(st);
                return BM_ERR_ARG;
            }
            uint32_t m = (uint32_t)request->dims[0];
            uint32_t n = (uint32_t)request->dims[1];
            uint32_t K = (uint32_t)request->dims[2];
            st->d0 = m; st->d1 = n; st->d2 = K;
            st->ndesc = (bm_opt_nnls_desc){
                .m = m, .n = n, .k_rhs = K, .max_iters = 0u, .tol = 1e-10};

            st->o_nA = (double *)malloc((size_t)m * n * sizeof(double));
            st->o_nB = (double *)malloc((size_t)m * K * sizeof(double));
            st->o_nX = (double *)calloc((size_t)n * K, sizeof(double));
            st->b_nA = (double *)malloc((size_t)m * n * sizeof(double));
            st->b_nB = (double *)malloc((size_t)m * K * sizeof(double));
            st->b_nX = (double *)calloc((size_t)n * K, sizeof(double));
            st->b_nG = (double *)malloc((size_t)n * n * sizeof(double));
            st->b_nC = (double *)malloc((size_t)n * K * sizeof(double));
            st->nnls_cpu_ws_per_part = (size_t)n * n + 6u * n + 64u;
            st->nnls_cpu_ws = (double *)calloc(
                (size_t)OPT_VS_CPU_PARTS * st->nnls_cpu_ws_per_part,
                sizeof(double));

            fill_nnls_f64(m, n, K, st->o_nA, st->o_nB);
            memcpy(st->b_nA, st->o_nA, (size_t)m * n * sizeof(double));
            memcpy(st->b_nB, st->o_nB, (size_t)m * K * sizeof(double));

            BMVsOptCand *c1 = [BMVsOptCand new];
            c1.name = @"accel.bpp.potrf";
            c1.kind = OPT_CAND_NNLS_ACCEL_BPP_POTRF;
            c1.isCpu = 1;
            [cands addObject:c1];

            BMVsOptCand *c2 = [BMVsOptCand new];
            c2.name = @"accel.bpp.dposv";
            c2.kind = OPT_CAND_NNLS_ACCEL_BPP_DPOSV;
            c2.isCpu = 1;
            [cands addObject:c2];

            BMVsOptCand *c3 = [BMVsOptCand new];
            c3.name = @"accel.lh";
            c3.kind = OPT_CAND_NNLS_ACCEL_LH;
            c3.isCpu = 1;
            [cands addObject:c3];

            double dm = (double)m, dn = (double)n, dK = (double)K;
            ideal_flops = dm * dn * dn + 2.0 * dm * dn * dK +
                          dK * dn * dn * dn / 6.0;
            ideal_bytes = (dm * dn + dm * dK + dn * dK) * sizeof(double);

        } else if (which == OPT_VS_GPU_LBFGSB_F32) {
            if (request->dim_count != 2) {
                snprintf(message, message_size, "%s expects NxD (2 dims)",
                         request->name);
                opt_vs_release(st);
                return BM_ERR_ARG;
            }
            uint32_t N = (uint32_t)request->dims[0];
            uint32_t D = (uint32_t)request->dims[1];
            st->d0 = N; st->d1 = D;
            st->ldesc = (bm_opt_lbfgsb_desc){
                .objective = BM_OPT_OBJ_LOGISTIC, .n_samples = N, .dim = D,
                .history = 10u, .max_iters = 60u, .l2_reg = 1e-2,
                .delta = 1.0, .gtol = 1e-4, .ftol = 0.0};

            st->o_lX = opt_new_shared((size_t)N * D * sizeof(float));
            st->o_ly = opt_new_shared((size_t)N * sizeof(float));
            st->o_llb = opt_new_shared((size_t)D * sizeof(float));
            st->o_lub = opt_new_shared((size_t)D * sizeof(float));
            st->o_lx = opt_new_shared((size_t)D * sizeof(float));

            st->b_lX = opt_new_shared((size_t)N * D * sizeof(float));
            st->b_lXT = opt_new_shared((size_t)D * N * sizeof(float));
            st->b_ly = opt_new_shared((size_t)N * sizeof(float));
            st->b_llb = opt_new_shared((size_t)D * sizeof(float));
            st->b_lub = opt_new_shared((size_t)D * sizeof(float));
            st->b_lw = opt_new_shared((size_t)D * sizeof(float));
            st->b_lf = opt_new_shared(sizeof(float));
            st->b_lg = opt_new_shared((size_t)D * sizeof(float));
            st->b_lx_out = (float *)calloc(D, sizeof(float));
            st->lbfgs_cpu_ws = (float *)calloc(3u * (size_t)N, sizeof(float));
            st->lbfgs_cpu_gpart =
                (float *)calloc((size_t)OPT_VS_CPU_PARTS * D, sizeof(float));
            st->lbfgs_opt_ws = (double *)calloc(
                6u * D + 2u * (size_t)st->ldesc.history * D +
                    2u * st->ldesc.history + D + 64u,
                sizeof(double));

            fill_lbfgsb_f32(N, D, (float *)st->o_lX.contents,
                            (float *)st->o_ly.contents,
                            (float *)st->o_llb.contents,
                            (float *)st->o_lub.contents);
            memcpy(st->b_lX.contents, st->o_lX.contents, st->o_lX.length);
            memcpy(st->b_ly.contents, st->o_ly.contents, st->o_ly.length);
            memcpy(st->b_llb.contents, st->o_llb.contents, st->o_llb.length);
            memcpy(st->b_lub.contents, st->o_lub.contents, st->o_lub.length);

            // Precompute X^T outside timing for manual MPSGraph (zero layout tax!)
            const float *Xp = (const float *)st->b_lX.contents;
            float *XTp = (float *)st->b_lXT.contents;
            vDSP_mtrans(Xp, 1, XTp, 1, D, N);

            // Compute pure-double reference optimal objective
            {
                double *Xd = (double *)malloc((size_t)N * D * sizeof(double));
                double *yd = (double *)malloc((size_t)N * sizeof(double));
                double *lbd = (double *)malloc((size_t)D * sizeof(double));
                double *ubd = (double *)malloc((size_t)D * sizeof(double));
                double *xd = (double *)calloc(D, sizeof(double));
                const float *yp = (const float *)st->o_ly.contents;
                const float *lbp = (const float *)st->o_llb.contents;
                const float *ubp = (const float *)st->o_lub.contents;
                for (size_t i = 0u; i < (size_t)N * D; i++) Xd[i] = (double)Xp[i];
                for (uint32_t i = 0u; i < N; i++) yd[i] = (double)yp[i];
                for (uint32_t j = 0u; j < D; j++) {
                    lbd[j] = (double)lbp[j];
                    ubd[j] = (double)ubp[j];
                }
                bm_opt_lbfgsb_desc rd = st->ldesc;
                rd.gtol = 1e-7;
                bm_opt_lbfgsb_info ri = {0};
                bm_cpu_opt_lbfgsb_f64(&rd, Xd, yd, lbd, ubd, NULL, xd, &ri, 0u);
                ref.lbfgsb_ref_f = ri.final_obj;
                free(Xd); free(yd); free(lbd); free(ubd); free(xd);
            }

            bm_status rc = bm_gpu_opt_create(
                (__bridge void *)g_opt_dev, (__bridge void *)g_opt_queue,
                BM_OPT_GPU, &st->eng, message, message_size);
            if (rc != BM_OK) {
                opt_vs_release(st);
                return rc;
            }

            BMVsOptCand *ca = [BMVsOptCand new];
            ca.name = @"accel.vforce";
            ca.kind = OPT_CAND_LBFGSB_ACCEL_VFORCE;
            ca.isCpu = 1;
            [cands addObject:ca];

            BMVsOptCand *cag = [BMVsOptCand new];
            cag.name = @"accel.vforce.gcd";
            cag.kind = OPT_CAND_LBFGSB_ACCEL_VFORCE_GCD;
            cag.isCpu = 1;
            [cands addObject:cag];

            build_lbfgsb_mpsg_cands(st, cands);

            // Run ours once with info to get exact eval count for ideal FLOPs/bytes
            bm_opt_lbfgsb_info oi = {0};
            rc = bm_gpu_opt_lbfgsb(
                st->eng, &st->ldesc, (__bridge void *)st->o_lX,
                (__bridge void *)st->o_ly, (__bridge void *)st->o_llb,
                (__bridge void *)st->o_lub, NULL, (__bridge void *)st->o_lx,
                &oi, NULL);
            double ev =
                (rc == BM_OK && oi.evals_used > 0u) ? (double)oi.evals_used : 15.0;
            ideal_flops = ev * (4.0 * (double)N * (double)D + 12.0 * (double)N);
            ideal_bytes =
                ev * ((double)N * (double)D + (double)N + 2.0 * (double)D) *
                sizeof(float);
        }

        // Warm hetero split tracker (6 calibration calls) outside timing!
        if (is_hetero) {
            for (int w = 0; w < 7; w++) {
                bm_status wr = run_ours_once(st, NULL);
                if (wr != BM_OK) {
                    snprintf(message, message_size,
                             "%s: hetero calibration failed: %s",
                             request->name, bm_status_str(wr));
                    free(ref.kalman_x); free(ref.kalman_P);
                    opt_vs_release(st);
                    return wr;
                }
            }
        }

        // Race all Apple candidates with shown_4g tie-breaking
        BMVsOptCand *winner = nil;
        NSString *chosen_name = nil;
        double best_shown = INFINITY, best_wall = INFINITY;
        int chosen_idx = -1;
        NSMutableArray<NSString *> *trial_names = [NSMutableArray new];
        double trial_walls[32] = {0};
        double trial_shown[32] = {0};
        int trial_cnt = 0;

        int skip_slow_mpsg = 0;
        for (BMVsOptCand *cand in cands) {
            if (skip_slow_mpsg && !cand.isCpu &&
                (cand.kind == OPT_CAND_KALMAN_MPSG ||
                 cand.kind == OPT_CAND_QP_MPSG)) {
                continue;
            }
            uint64_t t0 = bm_cpu_now_ns();
            bm_status s = run_cand_once(st, cand, 0, NULL);
            double first_ns = (double)(bm_cpu_now_ns() - t0);
            if (s != BM_OK) continue;

            int pass = 0;
            char chk[160] = {0};
            verify_opt_side(st, &ref, VS_BASE, cand, 0, &pass, chk, sizeof chk);
            if (!pass) continue;

            double wns = 0.0;
            s = trial_cand(st, cand, 0, first_ns, &wns);
            if (s != BM_OK) continue;

            if (!cand.isCpu &&
                (cand.kind == OPT_CAND_KALMAN_MPSG ||
                 cand.kind == OPT_CAND_QP_MPSG) &&
                wns > 5e8 && best_wall < INFINITY && wns > 10.0 * best_wall) {
                skip_slow_mpsg = 1;
            }

            double sh = opt_shown_4g(wns);
            int idx = trial_cnt;
            if (trial_cnt < 31) {
                [trial_names addObject:cand.name];
                trial_walls[trial_cnt] = wns;
                trial_shown[trial_cnt] = sh;
                trial_cnt++;
            } else {
                idx = -1;
            }
            if (sh < best_shown || (sh == best_shown && wns < best_wall)) {
                best_shown = sh;
                best_wall = wns;
                winner = cand;
                chosen_name = cand.name;
                chosen_idx = idx;
            }
        }

        if (winner == nil) {
            snprintf(message, message_size,
                     "%s: no Apple baseline candidate passed verification",
                     request->name);
            free(ref.kalman_x); free(ref.kalman_P);
            opt_vs_release(st);
            return BM_ERR_METAL;
        }

        // Symmetric MTLSharedEvent (.ev) spin-wait trial on winning GPU baseline
        if (!winner.isCpu) {
            double ev_wall = INFINITY;
            if (trial_cand(st, winner, 1, best_wall, &ev_wall) == BM_OK) {
                NSString *ev_nm =
                    [NSString stringWithFormat:@"%@.ev", winner.name];
                double ev_sh = opt_shown_4g(ev_wall);
                int ev_idx = trial_cnt;
                if (trial_cnt < 32) {
                    [trial_names addObject:ev_nm];
                    trial_walls[trial_cnt] = ev_wall;
                    trial_shown[trial_cnt] = ev_sh;
                    trial_cnt++;
                } else {
                    ev_idx = -1;
                }
                if (ev_sh < best_shown ||
                    (ev_sh == best_shown && ev_wall < best_wall)) {
                    winner.useEvent = 1;
                    chosen_name = ev_nm;
                    chosen_idx = ev_idx;
                    best_shown = ev_sh;
                    best_wall = ev_wall;
                }
            }
        }
        st->winner = winner;

        // Clean final verified execution on BOTH sides (+ --corrupt check!)
        bm_status rc = run_ours_once(st, NULL);
        if (rc == BM_OK) {
            rc = run_cand_once(st, st->winner, st->winner.useEvent, NULL);
        }
        if (rc != BM_OK) {
            snprintf(message, message_size, "%s: final check run failed: %s",
                     request->name, bm_status_str(rc));
            free(ref.kalman_x); free(ref.kalman_P);
            opt_vs_release(st);
            return rc;
        }

        verify_opt_side(st, &ref, VS_OURS, nil, request->corrupt == VS_OURS,
                        &pair->check_pass[VS_OURS], pair->check[VS_OURS],
                        sizeof pair->check[VS_OURS]);
        verify_opt_side(st, &ref, VS_BASE, st->winner,
                        request->corrupt == VS_BASE,
                        &pair->check_pass[VS_BASE], pair->check[VS_BASE],
                        sizeof pair->check[VS_BASE]);

        pair->bytes = ideal_bytes;
        pair->flops = ideal_flops;
        pair->calls = 1u;
        snprintf(pair->base_call, sizeof pair->base_call, "%s",
                 chosen_name.UTF8String);

        // Format trials string (< 192 bytes) with winner first, then sorted
        pair->trials[0] = '\0';
        int order[32];
        uint8_t used[32] = {0};
        int ord_cnt = 0;
        if (chosen_idx >= 0 && chosen_idx < trial_cnt) {
            order[ord_cnt++] = chosen_idx;
            used[chosen_idx] = 1u;
        }
        int rem[32], rem_cnt = 0;
        for (int i = 0; i < trial_cnt; i++) {
            if (!used[i]) rem[rem_cnt++] = i;
        }
        for (int a = 0; a < rem_cnt; a++) {
            for (int b = a + 1; b < rem_cnt; b++) {
                int ia = rem[a], ib = rem[b];
                if (trial_shown[ib] < trial_shown[ia] ||
                    (trial_shown[ib] == trial_shown[ia] &&
                     trial_walls[ib] < trial_walls[ia])) {
                    rem[a] = ib;
                    rem[b] = ia;
                }
            }
        }
        for (int k = 0; k < rem_cnt; k++) order[ord_cnt++] = rem[k];
        size_t pos = 0u;
        for (int k = 0; k < ord_cnt; k++) {
            int idx = order[k];
            char entry[96];
            int elen = snprintf(entry, sizeof entry, "%s%s=%.4g",
                                pos == 0u ? "" : " ",
                                trial_names[(NSUInteger)idx].UTF8String,
                                trial_walls[idx]);
            if (elen <= 0 || (size_t)elen >= sizeof entry) continue;
            if (pos + (size_t)elen < sizeof pair->trials) {
                memcpy(pair->trials + pos, entry, (size_t)elen + 1u);
                pos += (size_t)elen;
            }
        }

        pair->state = st;
        pair->sample = opt_vs_sample;
        pair->release = opt_vs_release;
    }

    free(ref.kalman_x);
    free(ref.kalman_P);
    return BM_OK;
}
