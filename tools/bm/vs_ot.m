// SPDX-License-Identifier: Apache-2.0
#define ACCELERATE_NEW_LAPACK
#import <Accelerate/Accelerate.h>
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <MetalPerformanceShaders/MetalPerformanceShaders.h>
#import <MetalPerformanceShadersGraph/MetalPerformanceShadersGraph.h>

#include <dispatch/dispatch.h>
#include <float.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "vs.h"

#include <baremetal/ot.h>
#include <baremetal/status.h>
#include <baremetal/timing.h>

#define OTVS_CPU_THREADS 10u
#define OTVS_SK_ITERS 30u
#define OTVS_SK_EPS 1.0f
#define OTVS_DENSE_EPS 0.25f
#define OTVS_BARY_EPS 1.0f
#define OTVS_TRIAL_SAMPLES 3
#define OTVS_TRIAL_WARM_NS 15000000ull
#define OTVS_SPIN_TIMEOUT_NS 60000000000ull
#define OTVS_MAX_CANDS 8
// Keep total allocation comfortably inside 24 GiB unified memory.
#define OTVS_MAX_RAM_BYTES (8ull << 30)

typedef enum otvs_kind {
    OTVS_GPU_SINKHORN = 0,
    OTVS_HETERO_SINKHORN = 1,
    OTVS_GPU_BARYCENTRIC = 2,
    OTVS_GPU_SINKHORN_DENSE = 3,
    OTVS_HETERO_SLICED_W2 = 4,
    OTVS_GPU_AUCTION = 5,
} otvs_kind;

typedef enum otvs_cand_type {
    OC_MPSG_L1 = 0,
    OC_MPSG_L0 = 1,
    OC_MPSG_EX_L1 = 2,
    OC_MPSG_EX_L0 = 3,
    OC_ACC_GCD = 4,
    OC_GCD_10C = 5,
    OC_CPU_HUNGARIAN = 6,
} otvs_cand_type;

static id<MTLDevice> g_otvs_dev;
static id<MTLCommandQueue> g_otvs_q;
static id<MTLSharedEvent> g_otvs_ev;
static uint64_t g_otvs_sig;

static bm_status otvs_open_metal(char *message, size_t message_size)
{
    if (g_otvs_dev != nil) {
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
    g_otvs_dev = dev;
    g_otvs_q = q;
    g_otvs_ev = ev;
    return BM_OK;
}

static inline uint64_t splitmix64(uint64_t *s)
{
    uint64_t z = (*s += 0x9E3779B97F4A7C15ull);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}

static inline double rng_u01(uint64_t *s)
{
    return (double)(splitmix64(s) >> 11) * 0x1.0p-53;
}

static inline double rng_normal(uint64_t *s)
{
    double u1 = rng_u01(s);
    if (u1 < 1e-12) u1 = 1e-12;
    double u2 = rng_u01(s);
    return sqrt(-2.0 * log(u1)) * cos(6.283185307179586476925286766559 * u2);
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

static inline int otvs_mul_u64_ovf(uint64_t a, uint64_t b, uint64_t *out)
{
    if (a != 0ull && b > UINT64_MAX / a) {
        return 1;
    }
    *out = a * b;
    return 0;
}

static id<MTLBuffer> alloc_shared(size_t bytes)
{
    size_t sz = bytes > 64u ? bytes : 64u;
    return [g_otvs_dev newBufferWithLength:sz
                                   options:MTLResourceStorageModeShared];
}

static int is_gpu_cand(otvs_cand_type ct)
{
    return ct == OC_MPSG_L1 || ct == OC_MPSG_L0 || ct == OC_MPSG_EX_L1 ||
           ct == OC_MPSG_EX_L0;
}

static bm_status wait_mps_cb(MPSCommandBuffer *mcb, int use_event)
{
    if (use_event) {
        uint64_t sig = ++g_otvs_sig;
        [mcb encodeSignalEvent:g_otvs_ev value:sig];
        [mcb commit];
        uint64_t t0 = bm_cpu_now_ns();
        while (g_otvs_ev.signaledValue < sig) {
            if (bm_cpu_now_ns() - t0 > OTVS_SPIN_TIMEOUT_NS) {
                [mcb waitUntilCompleted];
                break;
            }
            __asm__ volatile("yield");
        }
        return mcb.status == MTLCommandBufferStatusError ? BM_ERR_GPU : BM_OK;
    }
    [mcb commit];
    [mcb waitUntilCompleted];
    return mcb.status == MTLCommandBufferStatusCompleted ? BM_OK : BM_ERR_GPU;
}

// ---------------------------------------------------------------------------
// Deterministic Input Generators & Independent 100%-Element Pure-Double Refs
// ---------------------------------------------------------------------------

static void gen_cloud_f32(float *dst, uint32_t n, uint32_t d, uint64_t seed,
                          float shift)
{
    const float scale = 1.0f / sqrtf((float)d);
    const size_t nblk = (n >= 512u) ? OTVS_CPU_THREADS : 1u;
    dispatch_apply(
        nblk, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
        ^(size_t blk) {
            uint32_t lo = (uint32_t)(((uint64_t)blk * n) / nblk);
            uint32_t hi = (uint32_t)(((uint64_t)(blk + 1u) * n) / nblk);
            uint64_t ls =
                seed ^ ((uint64_t)(blk + 1u) * 0xD6E8FEB86659FD93ull);
            for (uint32_t i = lo; i < hi; i++) {
                float *row = dst + (size_t)i * d;
                for (uint32_t q = 0u; q < d; q++) {
                    row[q] = (float)(rng_normal(&ls) * scale) + shift;
                }
            }
        });
}

static void gen_simplex_f32(float *w, uint32_t n, uint64_t seed)
{
    uint64_t s = seed | 1ull;
    double tot = 0.0;
    for (uint32_t i = 0u; i < n; i++) {
        double v = 0.5 + rng_u01(&s);
        w[i] = (float)v;
        tot += v;
    }
    double inv = 1.0 / tot;
    for (uint32_t i = 0u; i < n; i++) {
        w[i] = (float)((double)w[i] * inv);
    }
}

static void gen_theta_f32(float *theta, uint32_t L, uint32_t d, uint64_t seed)
{
    uint64_t s = seed | 1ull;
    for (uint32_t l = 0u; l < L; l++) {
        double n2 = 0.0;
        float *row = theta + (size_t)l * d;
        for (uint32_t q = 0u; q < d; q++) {
            double v = rng_normal(&s);
            row[q] = (float)v;
            n2 += v * v;
        }
        double inv = 1.0 / sqrt(n2 > 0.0 ? n2 : 1.0);
        for (uint32_t q = 0u; q < d; q++) {
            row[q] = (float)((double)row[q] * inv);
        }
    }
}

static void gen_dense_cost_f32(float *c, uint32_t n, uint32_t m, uint64_t seed)
{
    const size_t nblk = (n >= 128u) ? OTVS_CPU_THREADS : 1u;
    dispatch_apply(
        nblk, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
        ^(size_t blk) {
            uint32_t lo = (uint32_t)(((uint64_t)blk * n) / nblk);
            uint32_t hi = (uint32_t)(((uint64_t)(blk + 1u) * n) / nblk);
            uint64_t ls =
                seed ^ ((uint64_t)(blk + 1u) * 0x9E3779B97F4A7C15ull);
            for (uint32_t i = lo; i < hi; i++) {
                float *row = c + (size_t)i * m;
                for (uint32_t j = 0u; j < m; j++) {
                    row[j] = (float)rng_u01(&ls);
                }
            }
        });
}

// Fast 10-core pure-double 30-iter Sinkhorn reference from (X, Y) or explicit C.
// Uses tiled cblas_dgemm for C_ij in double so even 16384x16384 uses modest
// peak memory and completes in ~1-2 s during prepare.
static int ref_sinkhorn_points_f64(uint32_t n, uint32_t m, uint32_t d,
                                   const float *x, const float *y,
                                   const float *a, const float *b, double eps,
                                   uint32_t iters, double *f_out, double *g_out)
{
    double *xd = (double *)malloc((size_t)n * d * sizeof(double));
    double *yd = (double *)malloc((size_t)m * d * sizeof(double));
    double *xn = (double *)malloc((size_t)n * sizeof(double));
    double *yn = (double *)malloc((size_t)m * sizeof(double));
    double *la = (double *)malloc((size_t)n * sizeof(double));
    double *lb = (double *)malloc((size_t)m * sizeof(double));
    double *cd = (double *)malloc((size_t)n * m * sizeof(double));
    if (!xd || !yd || !xn || !yn || !la || !lb || !cd) {
        free(xd);
        free(yd);
        free(xn);
        free(yn);
        free(la);
        free(lb);
        free(cd);
        return 0;
    }
    for (uint32_t i = 0u; i < n; i++) {
        double s = 0.0;
        for (uint32_t q = 0u; q < d; q++) {
            double v = (double)x[(size_t)i * d + q];
            xd[(size_t)i * d + q] = v;
            s += v * v;
        }
        xn[i] = s;
        la[i] = log((double)a[i]);
        f_out[i] = 0.0;
    }
    for (uint32_t j = 0u; j < m; j++) {
        double s = 0.0;
        for (uint32_t q = 0u; q < d; q++) {
            double v = (double)y[(size_t)j * d + q];
            yd[(size_t)j * d + q] = v;
            s += v * v;
        }
        yn[j] = s;
        lb[j] = log((double)b[j]);
        g_out[j] = 0.0;
    }
    cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans, (int)n, (int)m, (int)d,
                -2.0, xd, (int)d, yd, (int)d, 0.0, cd, (int)m);
    const double inv_eps = 1.0 / eps;
    dispatch_apply(
        OTVS_CPU_THREADS,
        dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t blk) {
            uint32_t lo = (uint32_t)(((uint64_t)blk * n) / OTVS_CPU_THREADS);
            uint32_t hi =
                (uint32_t)(((uint64_t)(blk + 1u) * n) / OTVS_CPU_THREADS);
            for (uint32_t i = lo; i < hi; i++) {
                double *cr = cd + (size_t)i * m;
                double xni = xn[i];
                for (uint32_t j = 0u; j < m; j++) {
                    double v = xni + yn[j] + cr[j];
                    if (v < 0.0) v = 0.0;
                    cr[j] = -v * inv_eps;
                }
            }
        });
    free(xd);
    free(yd);
    free(xn);
    free(yn);

    double *cvec = (double *)malloc((size_t)(n > m ? n : m) * sizeof(double));
    double *tmp_all =
        (double *)malloc((size_t)OTVS_CPU_THREADS * (size_t)m * sizeof(double));
    if (!cvec || !tmp_all) {
        free(cvec);
        free(tmp_all);
        free(la);
        free(lb);
        free(cd);
        return 0;
    }

    for (uint32_t it = 0u; it < iters; it++) {
        for (uint32_t j = 0u; j < m; j++) cvec[j] = g_out[j] * inv_eps + lb[j];
        dispatch_apply(
            OTVS_CPU_THREADS,
            dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
            ^(size_t blk) {
                uint32_t lo =
                    (uint32_t)(((uint64_t)blk * n) / OTVS_CPU_THREADS);
                uint32_t hi =
                    (uint32_t)(((uint64_t)(blk + 1u) * n) / OTVS_CPU_THREADS);
                double *buf = tmp_all + blk * (size_t)m;
                int mi = (int)m;
                for (uint32_t i = lo; i < hi; i++) {
                    const double *cr = cd + (size_t)i * m;
                    double mx = -INFINITY;
                    for (uint32_t j = 0u; j < m; j++) {
                        double z = cr[j] + cvec[j];
                        buf[j] = z;
                        if (z > mx) mx = z;
                    }
                    for (uint32_t j = 0u; j < m; j++) buf[j] -= mx;
                    vvexp(buf, buf, &mi);
                    double s = 0.0;
                    for (uint32_t j = 0u; j < m; j++) s += buf[j];
                    f_out[i] = -eps * (mx + log(s));
                }
            });

        for (uint32_t i = 0u; i < n; i++) cvec[i] = f_out[i] * inv_eps + la[i];
        // Tiled column LSE (64 cols at a time, cache-friendly!)
        dispatch_apply(
            OTVS_CPU_THREADS,
            dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
            ^(size_t blk) {
                uint32_t lo =
                    (uint32_t)(((uint64_t)blk * m) / OTVS_CPU_THREADS);
                uint32_t hi =
                    (uint32_t)(((uint64_t)(blk + 1u) * m) / OTVS_CPU_THREADS);
                double cm[64], cl[64], zd[64];
                for (uint32_t j0 = lo; j0 < hi; j0 += 64u) {
                    uint32_t jc = (hi - j0 < 64u) ? (hi - j0) : 64u;
                    int jci = (int)jc;
                    for (uint32_t q = 0u; q < jc; q++) {
                        cm[q] = -INFINITY;
                        cl[q] = 0.0;
                    }
                    for (uint32_t i = 0u; i < n; i++) {
                        const double *cr = cd + (size_t)i * m + j0;
                        double cv = cvec[i];
                        for (uint32_t q = 0u; q < jc; q++) {
                            double z = cr[q] + cv;
                            if (z > cm[q]) {
                                if (cl[q] > 0.0) cl[q] *= exp(cm[q] - z);
                                cm[q] = z;
                                cl[q] += 1.0;
                            } else {
                                zd[q] = z - cm[q];
                                cl[q] += exp(zd[q]);
                            }
                        }
                    }
                    (void)jci;
                    for (uint32_t q = 0u; q < jc; q++) {
                        g_out[j0 + q] = -eps * (cm[q] + log(cl[q]));
                    }
                }
            });
    }

    free(tmp_all);
    free(cvec);
    free(la);
    free(lb);
    free(cd);
    return 1;
}

static int ref_sinkhorn_dense_f64(uint32_t n, uint32_t m, const float *c_in,
                                  const float *a, const float *b, double eps,
                                  uint32_t iters, double *f_out, double *g_out)
{
    double *cd = (double *)malloc((size_t)n * m * sizeof(double));
    double *la = (double *)malloc((size_t)n * sizeof(double));
    double *lb = (double *)malloc((size_t)m * sizeof(double));
    double *cvec = (double *)malloc((size_t)(n > m ? n : m) * sizeof(double));
    double *tmp_all =
        (double *)malloc((size_t)OTVS_CPU_THREADS * (size_t)m * sizeof(double));
    if (!cd || !la || !lb || !cvec || !tmp_all) {
        free(cd);
        free(la);
        free(lb);
        free(cvec);
        free(tmp_all);
        return 0;
    }
    const double inv_eps = 1.0 / eps;
    for (size_t i = 0u; i < (size_t)n * m; i++) cd[i] = -(double)c_in[i] * inv_eps;
    for (uint32_t i = 0u; i < n; i++) {
        la[i] = log((double)a[i]);
        f_out[i] = 0.0;
    }
    for (uint32_t j = 0u; j < m; j++) {
        lb[j] = log((double)b[j]);
        g_out[j] = 0.0;
    }

    for (uint32_t it = 0u; it < iters; it++) {
        for (uint32_t j = 0u; j < m; j++) cvec[j] = g_out[j] * inv_eps + lb[j];
        dispatch_apply(
            OTVS_CPU_THREADS,
            dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
            ^(size_t blk) {
                uint32_t lo =
                    (uint32_t)(((uint64_t)blk * n) / OTVS_CPU_THREADS);
                uint32_t hi =
                    (uint32_t)(((uint64_t)(blk + 1u) * n) / OTVS_CPU_THREADS);
                double *buf = tmp_all + blk * (size_t)m;
                int mi = (int)m;
                for (uint32_t i = lo; i < hi; i++) {
                    const double *cr = cd + (size_t)i * m;
                    double mx = -INFINITY;
                    for (uint32_t j = 0u; j < m; j++) {
                        double z = cr[j] + cvec[j];
                        buf[j] = z;
                        if (z > mx) mx = z;
                    }
                    for (uint32_t j = 0u; j < m; j++) buf[j] -= mx;
                    vvexp(buf, buf, &mi);
                    double s = 0.0;
                    for (uint32_t j = 0u; j < m; j++) s += buf[j];
                    f_out[i] = -eps * (mx + log(s));
                }
            });
        for (uint32_t i = 0u; i < n; i++) cvec[i] = f_out[i] * inv_eps + la[i];
        dispatch_apply(
            OTVS_CPU_THREADS,
            dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
            ^(size_t blk) {
                uint32_t lo =
                    (uint32_t)(((uint64_t)blk * m) / OTVS_CPU_THREADS);
                uint32_t hi =
                    (uint32_t)(((uint64_t)(blk + 1u) * m) / OTVS_CPU_THREADS);
                double cm[64], cl[64];
                for (uint32_t j0 = lo; j0 < hi; j0 += 64u) {
                    uint32_t jc = (hi - j0 < 64u) ? (hi - j0) : 64u;
                    for (uint32_t q = 0u; q < jc; q++) {
                        cm[q] = -INFINITY;
                        cl[q] = 0.0;
                    }
                    for (uint32_t i = 0u; i < n; i++) {
                        const double *cr = cd + (size_t)i * m + j0;
                        double cv = cvec[i];
                        for (uint32_t q = 0u; q < jc; q++) {
                            double z = cr[q] + cv;
                            if (z > cm[q]) {
                                if (cl[q] > 0.0) cl[q] *= exp(cm[q] - z);
                                cm[q] = z;
                                cl[q] += 1.0;
                            } else {
                                cl[q] += exp(z - cm[q]);
                            }
                        }
                    }
                    for (uint32_t q = 0u; q < jc; q++) {
                        g_out[j0 + q] = -eps * (cm[q] + log(cl[q]));
                    }
                }
            });
    }

    free(tmp_all);
    free(cvec);
    free(la);
    free(lb);
    free(cd);
    return 1;
}

static int ref_barycentric_f64(uint32_t n, uint32_t m, uint32_t d, uint32_t k,
                               const float *x, const float *y, const float *b,
                               const float *g, const float *v, double eps,
                               double *t_out)
{
    double *xd = (double *)malloc((size_t)n * d * sizeof(double));
    double *yd = (double *)malloc((size_t)m * d * sizeof(double));
    double *vd = (double *)malloc((size_t)m * k * sizeof(double));
    double *xn = (double *)malloc((size_t)n * sizeof(double));
    double *yn = (double *)malloc((size_t)m * sizeof(double));
    double *gv = (double *)malloc((size_t)m * sizeof(double));
    const uint32_t blk_r = 512u;
    double *w_blk = (double *)malloc((size_t)blk_r * m * sizeof(double));
    if (!xd || !yd || !vd || !xn || !yn || !gv || !w_blk) {
        free(xd);
        free(yd);
        free(vd);
        free(xn);
        free(yn);
        free(gv);
        free(w_blk);
        return 0;
    }
    const double inv_eps = 1.0 / eps;
    for (uint32_t i = 0u; i < n; i++) {
        double s = 0.0;
        for (uint32_t q = 0u; q < d; q++) {
            double val = (double)x[(size_t)i * d + q];
            xd[(size_t)i * d + q] = val;
            s += val * val;
        }
        xn[i] = s;
    }
    for (uint32_t j = 0u; j < m; j++) {
        double s = 0.0;
        for (uint32_t q = 0u; q < d; q++) {
            double val = (double)y[(size_t)j * d + q];
            yd[(size_t)j * d + q] = val;
            s += val * val;
        }
        yn[j] = s;
        gv[j] = (double)g[j] * inv_eps + log((double)b[j]);
        for (uint32_t q = 0u; q < k; q++) {
            vd[(size_t)j * k + q] = (double)v[(size_t)j * k + q];
        }
    }

    for (uint32_t r0 = 0u; r0 < n; r0 += blk_r) {
        uint32_t rc = (n - r0 < blk_r) ? (n - r0) : blk_r;
        cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans, (int)rc, (int)m,
                    (int)d, -2.0, xd + (size_t)r0 * d, (int)d, yd, (int)d, 0.0,
                    w_blk, (int)m);
        dispatch_apply(
            OTVS_CPU_THREADS,
            dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
            ^(size_t blk) {
                uint32_t lo =
                    (uint32_t)(((uint64_t)blk * rc) / OTVS_CPU_THREADS);
                uint32_t hi =
                    (uint32_t)(((uint64_t)(blk + 1u) * rc) / OTVS_CPU_THREADS);
                int mi = (int)m;
                for (uint32_t i = lo; i < hi; i++) {
                    double *wr = w_blk + (size_t)i * m;
                    double xni = xn[r0 + i];
                    double mx = -INFINITY;
                    for (uint32_t j = 0u; j < m; j++) {
                        double dist = xni + yn[j] + wr[j];
                        if (dist < 0.0) dist = 0.0;
                        double z = gv[j] - dist * inv_eps;
                        wr[j] = z;
                        if (z > mx) mx = z;
                    }
                    for (uint32_t j = 0u; j < m; j++) wr[j] -= mx;
                    vvexp(wr, wr, &mi);
                    double s = 0.0;
                    for (uint32_t j = 0u; j < m; j++) s += wr[j];
                    double inv_s = 1.0 / s;
                    for (uint32_t j = 0u; j < m; j++) wr[j] *= inv_s;
                }
            });
        cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, (int)rc, (int)k,
                    (int)m, 1.0, w_blk, (int)m, vd, (int)k, 0.0,
                    t_out + (size_t)r0 * k, (int)k);
    }

    free(w_blk);
    free(xd);
    free(yd);
    free(vd);
    free(xn);
    free(yn);
    free(gv);
    return 1;
}

static int ref_sliced_w2_f64(uint32_t n, uint32_t d, uint32_t L, const float *x,
                             const float *y, const float *theta,
                             double *proj_out, double *dist_out)
{
    double *xd = (double *)malloc((size_t)n * d * sizeof(double));
    double *yd = (double *)malloc((size_t)n * d * sizeof(double));
    double *td = (double *)malloc((size_t)L * d * sizeof(double));
    double *u = (double *)malloc((size_t)L * n * sizeof(double));
    double *v = (double *)malloc((size_t)L * n * sizeof(double));
    if (!xd || !yd || !td || !u || !v) {
        free(xd);
        free(yd);
        free(td);
        free(u);
        free(v);
        return 0;
    }
    for (size_t i = 0u; i < (size_t)n * d; i++) {
        xd[i] = (double)x[i];
        yd[i] = (double)y[i];
    }
    for (size_t i = 0u; i < (size_t)L * d; i++) td[i] = (double)theta[i];
    cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans, (int)L, (int)n, (int)d,
                1.0, td, (int)d, xd, (int)d, 0.0, u, (int)n);
    cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans, (int)L, (int)n, (int)d,
                1.0, td, (int)d, yd, (int)d, 0.0, v, (int)n);
    dispatch_apply(
        L, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
        ^(size_t l) {
            double *ul = u + l * (size_t)n;
            double *vl = v + l * (size_t)n;
            vDSP_vsortD(ul, n, 1);
            vDSP_vsortD(vl, n, 1);
            double acc = 0.0;
            for (uint32_t i = 0u; i < n; i++) {
                double df = ul[i] - vl[i];
                acc += df * df;
            }
            proj_out[l] = acc / (double)n;
        });
    double tot = 0.0;
    for (uint32_t l = 0u; l < L; l++) tot += proj_out[l];
    *dist_out = sqrt(tot / (double)L);
    free(xd);
    free(yd);
    free(td);
    free(u);
    free(v);
    return 1;
}

// Pre-allocated zero-malloc O(N^3) Exact Kuhn-Munkres / Jonker-Volgenant Hungarian!
typedef struct hungarian_ws {
    double *u;
    double *v;
    uint32_t *p;
    uint32_t *way;
    double *minv;
    uint8_t *used;
} hungarian_ws;

static int hungarian_ws_alloc(hungarian_ws *w, uint32_t n)
{
    const size_t n1 = (size_t)n + 1u;
    w->u = (double *)malloc(n1 * sizeof(double));
    w->v = (double *)malloc(n1 * sizeof(double));
    w->p = (uint32_t *)malloc(n1 * sizeof(uint32_t));
    w->way = (uint32_t *)malloc(n1 * sizeof(uint32_t));
    w->minv = (double *)malloc(n1 * sizeof(double));
    w->used = (uint8_t *)malloc(n1);
    return (w->u && w->v && w->p && w->way && w->minv && w->used);
}

static void hungarian_ws_free(hungarian_ws *w)
{
    free(w->u);
    free(w->v);
    free(w->p);
    free(w->way);
    free(w->minv);
    free(w->used);
    memset(w, 0, sizeof *w);
}

static double run_hungarian_f64(uint32_t n, const float *c, hungarian_ws *w,
                                uint32_t *assign_out)
{
    const size_t n1 = (size_t)n + 1u;
    memset(w->u, 0, n1 * sizeof(double));
    memset(w->v, 0, n1 * sizeof(double));
    memset(w->p, 0, n1 * sizeof(uint32_t));
    memset(w->way, 0, n1 * sizeof(uint32_t));

    for (uint32_t i = 1u; i <= n; i++) {
        w->p[0] = i;
        uint32_t j0 = 0u;
        for (uint32_t j = 0u; j <= n; j++) {
            w->minv[j] = DBL_MAX;
            w->used[j] = 0u;
        }
        do {
            w->used[j0] = 1u;
            uint32_t i0 = w->p[j0];
            const float *row = c + (size_t)(i0 - 1u) * n;
            const double ui0 = w->u[i0];
            double delta = DBL_MAX;
            uint32_t j1 = 0u;
            for (uint32_t j = 1u; j <= n; j++) {
                if (!w->used[j]) {
                    double cur = (double)row[j - 1u] - ui0 - w->v[j];
                    if (cur < w->minv[j]) {
                        w->minv[j] = cur;
                        w->way[j] = j0;
                    }
                    if (w->minv[j] < delta) {
                        delta = w->minv[j];
                        j1 = j;
                    }
                }
            }
            for (uint32_t j = 0u; j <= n; j++) {
                if (w->used[j]) {
                    w->u[w->p[j]] += delta;
                    w->v[j] -= delta;
                } else {
                    w->minv[j] -= delta;
                }
            }
            j0 = j1;
        } while (w->p[j0] != 0u);
        do {
            uint32_t j1 = w->way[j0];
            w->p[j0] = w->p[j1];
            j0 = j1;
        } while (j0 != 0u);
    }

    double cost = 0.0;
    for (uint32_t j = 1u; j <= n; j++) {
        if (w->p[j] > 0u) {
            uint32_t r = w->p[j] - 1u;
            uint32_t col = j - 1u;
            if (assign_out) assign_out[r] = col;
            cost += (double)c[(size_t)r * n + col];
        }
    }
    return cost;
}

// ---------------------------------------------------------------------------
// Benchmark State, MPSGraph Builders (L1/L0/exL1/exL0), & Accelerate/GCD
// ---------------------------------------------------------------------------

typedef struct otvs_state {
    otvs_kind kind;
    uint32_t n;
    uint32_t m;
    uint32_t d;
    uint32_t L;
    int corrupt;
    uint32_t calls;

    bm_gpu_ot *ctx;

    // Separate per-side Metal buffers (VS_BASE = 0, VS_OURS = 1).
    id<MTLBuffer> bx[2];
    id<MTLBuffer> by[2];
    id<MTLBuffer> ba[2];
    id<MTLBuffer> bb[2];
    id<MTLBuffer> bf[2];
    id<MTLBuffer> bg[2];
    id<MTLBuffer> bc[2];
    id<MTLBuffer> bv[2];
    id<MTLBuffer> bt[2];
    id<MTLBuffer> bth[2];
    id<MTLBuffer> bpr[2];
    id<MTLBuffer> bdist[2];
    id<MTLBuffer> basg[2];
    // Pre-computed log(a) / log(b) buffers for MPSGraph (not counted as malloc)
    id<MTLBuffer> blog_a;
    id<MTLBuffer> blog_b;

    double sw_dist[2];

    // Pure-double ground-truth references (100% of elements).
    double *ref_f;
    double *ref_g;
    double *ref_t;
    double *ref_proj;
    double ref_sw_dist;
    double ref_auc_opt;

    // Pre-built Apple MPSGraph plans (zero setup tax inside timed loop!).
    MPSGraph *mpsg;
    MPSGraphExecutionDescriptor *ed_l1;
    MPSGraphExecutionDescriptor *ed_l0;
    NSDictionary<MPSGraphTensor *, MPSGraphTensorData *> *mpsg_feeds;
    NSDictionary<MPSGraphTensor *, MPSGraphTensorData *> *mpsg_results;
    MPSGraphExecutable *ex_l1;
    MPSGraphExecutable *ex_l0;
    NSArray<MPSGraphTensorData *> *ex_l1_inputs;
    NSArray<MPSGraphTensorData *> *ex_l1_results;
    NSArray<MPSGraphTensorData *> *ex_l0_inputs;
    NSArray<MPSGraphTensorData *> *ex_l0_results;

    // Pre-allocated Accelerate & GCD scratch (ZERO malloc in timed loops!).
    float *acc_c;
    float *acc_xn;
    float *acc_yn;
    float *acc_la;
    float *acc_lb;
    float *acc_cvec;
    float *acc_tmp;
    float *acc_u;
    float *acc_v;
    uint32_t acc_bary_blk;

    // Pre-allocated 10-core GCD Auction + Hungarian scratch.
    float *auc_cred;
    float *auc_cmin;
    float *auc_price;
    uint32_t *auc_col_owner;
    uint32_t *auc_active0;
    uint32_t *auc_active1;
    uint32_t *auc_row_j;
    float *auc_row_bid;
    uint32_t *auc_col_win;
    float *auc_col_max;
    hungarian_ws hws;

    // Candidate registry.
    otvs_cand_type cands[OTVS_MAX_CANDS];
    const char *cand_names[OTVS_MAX_CANDS];
    int cand_count;
    int base_idx;
    int base_use_event;
} otvs_state;

static void otvs_release(void *vp)
{
    otvs_state *st = (otvs_state *)vp;
    if (st == NULL) return;
    bm_gpu_ot_free(st->ctx);
    for (int s = 0; s < 2; s++) {
        st->bx[s] = nil;
        st->by[s] = nil;
        st->ba[s] = nil;
        st->bb[s] = nil;
        st->bf[s] = nil;
        st->bg[s] = nil;
        st->bc[s] = nil;
        st->bv[s] = nil;
        st->bt[s] = nil;
        st->bth[s] = nil;
        st->bpr[s] = nil;
        st->bdist[s] = nil;
        st->basg[s] = nil;
    }
    st->blog_a = nil;
    st->blog_b = nil;
    free(st->ref_f);
    free(st->ref_g);
    free(st->ref_t);
    free(st->ref_proj);

    st->mpsg = nil;
    st->ed_l1 = nil;
    st->ed_l0 = nil;
    st->mpsg_feeds = nil;
    st->mpsg_results = nil;
    st->ex_l1 = nil;
    st->ex_l0 = nil;
    st->ex_l1_inputs = nil;
    st->ex_l1_results = nil;
    st->ex_l0_inputs = nil;
    st->ex_l0_results = nil;

    free(st->acc_c);
    free(st->acc_xn);
    free(st->acc_yn);
    free(st->acc_la);
    free(st->acc_lb);
    free(st->acc_cvec);
    free(st->acc_tmp);
    free(st->acc_u);
    free(st->acc_v);

    free(st->auc_cred);
    free(st->auc_cmin);
    free(st->auc_price);
    free(st->auc_col_owner);
    free(st->auc_active0);
    free(st->auc_active1);
    free(st->auc_row_j);
    free(st->auc_row_bid);
    free(st->auc_col_win);
    free(st->auc_col_max);
    hungarian_ws_free(&st->hws);
    free(st);
}

static void compile_mpsg_variants(
    otvs_state *st, MPSGraph *g,
    NSDictionary<MPSGraphTensor *, MPSGraphShapedType *> *feed_types,
    NSDictionary<MPSGraphTensor *, MPSGraphTensorData *> *feed_datas,
    NSArray<MPSGraphTensor *> *targets,
    NSDictionary<MPSGraphTensor *, MPSGraphTensorData *> *result_datas)
{
    st->mpsg = g;
    st->mpsg_feeds = feed_datas;
    st->mpsg_results = result_datas;

    MPSGraphCompilationDescriptor *cd_l1 = [MPSGraphCompilationDescriptor new];
    cd_l1.optimizationLevel = MPSGraphOptimizationLevel1;
    MPSGraphCompilationDescriptor *cd_l0 = [MPSGraphCompilationDescriptor new];
    cd_l0.optimizationLevel = MPSGraphOptimizationLevel0;

    st->ed_l1 = [MPSGraphExecutionDescriptor new];
    st->ed_l1.compilationDescriptor = cd_l1;
    st->ed_l0 = [MPSGraphExecutionDescriptor new];
    st->ed_l0.compilationDescriptor = cd_l0;

    MPSGraphDevice *gdev = [MPSGraphDevice deviceWithMTLDevice:g_otvs_dev];
    @try {
        MPSGraphExecutable *ex1 = [g compileWithDevice:gdev
                                                 feeds:feed_types
                                         targetTensors:targets
                                      targetOperations:nil
                                 compilationDescriptor:cd_l1];
        if (ex1 != nil) {
            NSMutableArray<MPSGraphTensorData *> *in1 =
                [NSMutableArray arrayWithCapacity:ex1.feedTensors.count];
            NSMutableArray<MPSGraphTensorData *> *out1 =
                [NSMutableArray arrayWithCapacity:ex1.targetTensors.count];
            int ok = 1;
            for (MPSGraphTensor *ft in ex1.feedTensors) {
                MPSGraphTensorData *td = feed_datas[ft];
                if (td == nil) {
                    ok = 0;
                    break;
                }
                [in1 addObject:td];
            }
            for (MPSGraphTensor *tt in ex1.targetTensors) {
                MPSGraphTensorData *td = result_datas[tt];
                if (td == nil) {
                    ok = 0;
                    break;
                }
                [out1 addObject:td];
            }
            if (ok) {
                st->ex_l1 = ex1;
                st->ex_l1_inputs = in1;
                st->ex_l1_results = out1;
            }
        }
    } @catch (NSException *exc) {
        (void)exc;
    }

    @try {
        MPSGraphExecutable *ex0 = [g compileWithDevice:gdev
                                                 feeds:feed_types
                                         targetTensors:targets
                                      targetOperations:nil
                                 compilationDescriptor:cd_l0];
        if (ex0 != nil) {
            NSMutableArray<MPSGraphTensorData *> *in0 =
                [NSMutableArray arrayWithCapacity:ex0.feedTensors.count];
            NSMutableArray<MPSGraphTensorData *> *out0 =
                [NSMutableArray arrayWithCapacity:ex0.targetTensors.count];
            int ok = 1;
            for (MPSGraphTensor *ft in ex0.feedTensors) {
                MPSGraphTensorData *td = feed_datas[ft];
                if (td == nil) {
                    ok = 0;
                    break;
                }
                [in0 addObject:td];
            }
            for (MPSGraphTensor *tt in ex0.targetTensors) {
                MPSGraphTensorData *td = result_datas[tt];
                if (td == nil) {
                    ok = 0;
                    break;
                }
                [out0 addObject:td];
            }
            if (ok) {
                st->ex_l0 = ex0;
                st->ex_l0_inputs = in0;
                st->ex_l0_results = out0;
            }
        }
    } @catch (NSException *exc) {
        (void)exc;
    }
}

static MPSGraphTensor *mpsg_lse(MPSGraph *g, MPSGraphTensor *z, NSInteger axis)
{
    MPSGraphTensor *mx = [g reductionMaximumWithTensor:z axis:axis name:nil];
    MPSGraphTensor *dz = [g subtractionWithPrimaryTensor:z
                                         secondaryTensor:mx
                                                    name:nil];
    MPSGraphTensor *ez = [g exponentWithTensor:dz name:nil];
    MPSGraphTensor *sm = [g reductionSumWithTensor:ez axis:axis name:nil];
    MPSGraphTensor *lg = [g logarithmWithTensor:sm name:nil];
    return [g additionWithPrimaryTensor:mx secondaryTensor:lg name:nil];
}

static void build_mpsg_sinkhorn(otvs_state *st, int from_points)
{
    const uint32_t n = st->n, m = st->m, d = st->d;
    const float eps = from_points ? OTVS_SK_EPS : OTVS_DENSE_EPS;
    @autoreleasepool {
        MPSGraph *g = [MPSGraph new];
        NSMutableDictionary<MPSGraphTensor *, MPSGraphShapedType *> *ft =
            [NSMutableDictionary dictionary];
        NSMutableDictionary<MPSGraphTensor *, MPSGraphTensorData *> *fd =
            [NSMutableDictionary dictionary];

        MPSGraphTensor *t_la = [g placeholderWithShape:@[ @(n), @1 ]
                                              dataType:MPSDataTypeFloat32
                                                  name:@"la"];
        MPSGraphTensor *t_lb = [g placeholderWithShape:@[ @1, @(m) ]
                                              dataType:MPSDataTypeFloat32
                                                  name:@"lb"];
        MPSGraphTensorData *d_la =
            [[MPSGraphTensorData alloc] initWithMTLBuffer:st->blog_a
                                                    shape:@[ @(n), @1 ]
                                                 dataType:MPSDataTypeFloat32];
        MPSGraphTensorData *d_lb =
            [[MPSGraphTensorData alloc] initWithMTLBuffer:st->blog_b
                                                    shape:@[ @1, @(m) ]
                                                 dataType:MPSDataTypeFloat32];
        ft[t_la] = [[MPSGraphShapedType alloc] initWithShape:@[ @(n), @1 ]
                                                    dataType:MPSDataTypeFloat32];
        ft[t_lb] = [[MPSGraphShapedType alloc] initWithShape:@[ @1, @(m) ]
                                                    dataType:MPSDataTypeFloat32];
        fd[t_la] = d_la;
        fd[t_lb] = d_lb;

        MPSGraphTensor *c_mat = nil;
        if (from_points) {
            MPSGraphTensor *t_x = [g placeholderWithShape:@[ @(n), @(d) ]
                                                 dataType:MPSDataTypeFloat32
                                                     name:@"X"];
            MPSGraphTensor *t_y = [g placeholderWithShape:@[ @(m), @(d) ]
                                                 dataType:MPSDataTypeFloat32
                                                     name:@"Y"];
            ft[t_x] =
                [[MPSGraphShapedType alloc] initWithShape:@[ @(n), @(d) ]
                                                 dataType:MPSDataTypeFloat32];
            ft[t_y] =
                [[MPSGraphShapedType alloc] initWithShape:@[ @(m), @(d) ]
                                                 dataType:MPSDataTypeFloat32];
            fd[t_x] = [[MPSGraphTensorData alloc]
                initWithMTLBuffer:st->bx[VS_BASE]
                            shape:@[ @(n), @(d) ]
                         dataType:MPSDataTypeFloat32];
            fd[t_y] = [[MPSGraphTensorData alloc]
                initWithMTLBuffer:st->by[VS_BASE]
                            shape:@[ @(m), @(d) ]
                         dataType:MPSDataTypeFloat32];

            MPSGraphTensor *x2 = [g reductionSumWithTensor:[g squareWithTensor:t_x
                                                                          name:nil]
                                                      axis:1
                                                      name:nil];
            MPSGraphTensor *y2 = [g reductionSumWithTensor:[g squareWithTensor:t_y
                                                                          name:nil]
                                                      axis:1
                                                      name:nil];
            y2 = [g reshapeTensor:y2 withShape:@[ @1, @(m) ] name:nil];
            MPSGraphTensor *yt = [g transposeTensor:t_y
                                          dimension:0
                                      withDimension:1
                                               name:nil];
            MPSGraphTensor *xy = [g matrixMultiplicationWithPrimaryTensor:t_x
                                                          secondaryTensor:yt
                                                                     name:nil];
            MPSGraphTensor *m2 = [g constantWithScalar:-2.0
                                              dataType:MPSDataTypeFloat32];
            MPSGraphTensor *sum_n = [g additionWithPrimaryTensor:x2
                                                 secondaryTensor:y2
                                                            name:nil];
            MPSGraphTensor *raw_c =
                [g additionWithPrimaryTensor:sum_n
                             secondaryTensor:[g multiplicationWithPrimaryTensor:xy
                                                                secondaryTensor:m2
                                                                           name:nil]
                                        name:nil];
            MPSGraphTensor *zero = [g constantWithScalar:0.0
                                                dataType:MPSDataTypeFloat32];
            c_mat = [g maximumWithPrimaryTensor:raw_c
                                secondaryTensor:zero
                                           name:nil];
        } else {
            MPSGraphTensor *t_c = [g placeholderWithShape:@[ @(n), @(m) ]
                                                 dataType:MPSDataTypeFloat32
                                                     name:@"C"];
            ft[t_c] =
                [[MPSGraphShapedType alloc] initWithShape:@[ @(n), @(m) ]
                                                 dataType:MPSDataTypeFloat32];
            fd[t_c] = [[MPSGraphTensorData alloc]
                initWithMTLBuffer:st->bc[VS_BASE]
                            shape:@[ @(n), @(m) ]
                         dataType:MPSDataTypeFloat32];
            c_mat = t_c;
        }

        MPSGraphTensor *neg_inv_eps =
            [g constantWithScalar:(-1.0 / (double)eps)
                         dataType:MPSDataTypeFloat32];
        MPSGraphTensor *inv_eps = [g constantWithScalar:(1.0 / (double)eps)
                                               dataType:MPSDataTypeFloat32];
        MPSGraphTensor *neg_eps = [g constantWithScalar:(-(double)eps)
                                               dataType:MPSDataTypeFloat32];
        MPSGraphTensor *kc =
            [g multiplicationWithPrimaryTensor:c_mat
                               secondaryTensor:neg_inv_eps
                                          name:nil];
        MPSGraphTensor *f_t = [g constantWithScalar:0.0
                                              shape:@[ @(n), @1 ]
                                           dataType:MPSDataTypeFloat32];
        MPSGraphTensor *g_t = [g constantWithScalar:0.0
                                              shape:@[ @1, @(m) ]
                                           dataType:MPSDataTypeFloat32];
        for (uint32_t it = 0u; it < OTVS_SK_ITERS; it++) {
            MPSGraphTensor *gv = [g additionWithPrimaryTensor:
                                        [g multiplicationWithPrimaryTensor:g_t
                                                           secondaryTensor:inv_eps
                                                                      name:nil]
                                              secondaryTensor:t_lb
                                                         name:nil];
            MPSGraphTensor *zf = [g additionWithPrimaryTensor:kc
                                              secondaryTensor:gv
                                                         name:nil];
            f_t = [g multiplicationWithPrimaryTensor:neg_eps
                                     secondaryTensor:mpsg_lse(g, zf, 1)
                                                name:nil];

            MPSGraphTensor *fv = [g additionWithPrimaryTensor:
                                        [g multiplicationWithPrimaryTensor:f_t
                                                           secondaryTensor:inv_eps
                                                                      name:nil]
                                              secondaryTensor:t_la
                                                         name:nil];
            MPSGraphTensor *zg = [g additionWithPrimaryTensor:kc
                                              secondaryTensor:fv
                                                         name:nil];
            g_t = [g multiplicationWithPrimaryTensor:neg_eps
                                     secondaryTensor:mpsg_lse(g, zg, 0)
                                                name:nil];
        }
        MPSGraphTensor *f_out = [g reshapeTensor:f_t
                                       withShape:@[ @(n) ]
                                            name:@"f_out"];
        MPSGraphTensor *g_out = [g reshapeTensor:g_t
                                       withShape:@[ @(m) ]
                                            name:@"g_out"];
        MPSGraphTensorData *df =
            [[MPSGraphTensorData alloc] initWithMTLBuffer:st->bf[VS_BASE]
                                                    shape:@[ @(n) ]
                                                 dataType:MPSDataTypeFloat32];
        MPSGraphTensorData *dg =
            [[MPSGraphTensorData alloc] initWithMTLBuffer:st->bg[VS_BASE]
                                                    shape:@[ @(m) ]
                                                 dataType:MPSDataTypeFloat32];
        compile_mpsg_variants(st, g, ft, fd, @[ f_out, g_out ],
                              @{f_out : df, g_out : dg});
    }
}

static void build_mpsg_barycentric(otvs_state *st)
{
    const uint32_t n = st->n, m = st->m, d = st->d;
    @autoreleasepool {
        MPSGraph *g = [MPSGraph new];
        MPSGraphTensor *t_x = [g placeholderWithShape:@[ @(n), @(d) ]
                                             dataType:MPSDataTypeFloat32
                                                 name:@"X"];
        MPSGraphTensor *t_y = [g placeholderWithShape:@[ @(m), @(d) ]
                                             dataType:MPSDataTypeFloat32
                                                 name:@"Y"];
        MPSGraphTensor *t_lb = [g placeholderWithShape:@[ @1, @(m) ]
                                              dataType:MPSDataTypeFloat32
                                                  name:@"lb"];
        MPSGraphTensor *t_g = [g placeholderWithShape:@[ @1, @(m) ]
                                             dataType:MPSDataTypeFloat32
                                                 name:@"g"];
        MPSGraphTensor *t_v = [g placeholderWithShape:@[ @(m), @(d) ]
                                             dataType:MPSDataTypeFloat32
                                                 name:@"V"];

        MPSGraphTensor *x2 =
            [g reductionSumWithTensor:[g squareWithTensor:t_x name:nil]
                                 axis:1
                                 name:nil];
        MPSGraphTensor *y2 = [g reshapeTensor:
                                    [g reductionSumWithTensor:
                                           [g squareWithTensor:t_y name:nil]
                                                         axis:1
                                                         name:nil]
                                    withShape:@[ @1, @(m) ]
                                         name:nil];
        MPSGraphTensor *yt =
            [g transposeTensor:t_y dimension:0 withDimension:1 name:nil];
        MPSGraphTensor *xy = [g matrixMultiplicationWithPrimaryTensor:t_x
                                                      secondaryTensor:yt
                                                                 name:nil];
        MPSGraphTensor *m2 = [g constantWithScalar:-2.0
                                          dataType:MPSDataTypeFloat32];
        MPSGraphTensor *raw_c = [g additionWithPrimaryTensor:
                                       [g additionWithPrimaryTensor:x2
                                                    secondaryTensor:y2
                                                               name:nil]
                                             secondaryTensor:
                                                 [g multiplicationWithPrimaryTensor:xy
                                                                    secondaryTensor:m2
                                                                               name:nil]
                                                        name:nil];
        MPSGraphTensor *c_mat =
            [g maximumWithPrimaryTensor:raw_c
                        secondaryTensor:[g constantWithScalar:0.0
                                                     dataType:MPSDataTypeFloat32]
                                   name:nil];
        MPSGraphTensor *inv_eps =
            [g constantWithScalar:(1.0 / (double)OTVS_BARY_EPS)
                         dataType:MPSDataTypeFloat32];
        MPSGraphTensor *gv =
            [g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:t_g
                                                            secondaryTensor:inv_eps
                                                                       name:nil]
                         secondaryTensor:t_lb
                                    name:nil];
        MPSGraphTensor *z =
            [g subtractionWithPrimaryTensor:gv
                            secondaryTensor:[g multiplicationWithPrimaryTensor:c_mat
                                                               secondaryTensor:inv_eps
                                                                          name:nil]
                                       name:nil];
        MPSGraphTensor *w = [g softMaxWithTensor:z axis:1 name:nil];
        MPSGraphTensor *t_out = [g matrixMultiplicationWithPrimaryTensor:w
                                                         secondaryTensor:t_v
                                                                    name:@"T"];

        NSDictionary *ft = @{
            t_x : [[MPSGraphShapedType alloc] initWithShape:@[ @(n), @(d) ]
                                                   dataType:MPSDataTypeFloat32],
            t_y : [[MPSGraphShapedType alloc] initWithShape:@[ @(m), @(d) ]
                                                   dataType:MPSDataTypeFloat32],
            t_lb : [[MPSGraphShapedType alloc] initWithShape:@[ @1, @(m) ]
                                                    dataType:MPSDataTypeFloat32],
            t_g : [[MPSGraphShapedType alloc] initWithShape:@[ @1, @(m) ]
                                                   dataType:MPSDataTypeFloat32],
            t_v : [[MPSGraphShapedType alloc] initWithShape:@[ @(m), @(d) ]
                                                   dataType:MPSDataTypeFloat32],
        };
        NSDictionary *fd = @{
            t_x : [[MPSGraphTensorData alloc] initWithMTLBuffer:st->bx[VS_BASE]
                                                          shape:@[ @(n), @(d) ]
                                                       dataType:MPSDataTypeFloat32],
            t_y : [[MPSGraphTensorData alloc] initWithMTLBuffer:st->by[VS_BASE]
                                                          shape:@[ @(m), @(d) ]
                                                       dataType:MPSDataTypeFloat32],
            t_lb : [[MPSGraphTensorData alloc] initWithMTLBuffer:st->blog_b
                                                           shape:@[ @1, @(m) ]
                                                        dataType:MPSDataTypeFloat32],
            t_g : [[MPSGraphTensorData alloc] initWithMTLBuffer:st->bg[VS_BASE]
                                                          shape:@[ @1, @(m) ]
                                                       dataType:MPSDataTypeFloat32],
            t_v : [[MPSGraphTensorData alloc] initWithMTLBuffer:st->bv[VS_BASE]
                                                          shape:@[ @(m), @(d) ]
                                                       dataType:MPSDataTypeFloat32],
        };
        MPSGraphTensorData *dt =
            [[MPSGraphTensorData alloc] initWithMTLBuffer:st->bt[VS_BASE]
                                                    shape:@[ @(n), @(d) ]
                                                 dataType:MPSDataTypeFloat32];
        compile_mpsg_variants(st, g, ft, fd, @[ t_out ], @{t_out : dt});
    }
}

static void build_mpsg_sliced_w2(otvs_state *st)
{
    const uint32_t n = st->n, d = st->d, L = st->L;
    @autoreleasepool {
        MPSGraph *g = [MPSGraph new];
        MPSGraphTensor *t_x = [g placeholderWithShape:@[ @(n), @(d) ]
                                             dataType:MPSDataTypeFloat32
                                                 name:@"X"];
        MPSGraphTensor *t_y = [g placeholderWithShape:@[ @(n), @(d) ]
                                             dataType:MPSDataTypeFloat32
                                                 name:@"Y"];
        MPSGraphTensor *t_th = [g placeholderWithShape:@[ @(L), @(d) ]
                                              dataType:MPSDataTypeFloat32
                                                  name:@"Th"];
        MPSGraphTensor *xt =
            [g transposeTensor:t_x dimension:0 withDimension:1 name:nil];
        MPSGraphTensor *yt =
            [g transposeTensor:t_y dimension:0 withDimension:1 name:nil];
        MPSGraphTensor *u = [g matrixMultiplicationWithPrimaryTensor:t_th
                                                     secondaryTensor:xt
                                                                name:nil];
        MPSGraphTensor *v = [g matrixMultiplicationWithPrimaryTensor:t_th
                                                     secondaryTensor:yt
                                                                name:nil];
        MPSGraphTensor *us = [g sortWithTensor:u
                                          axis:1
                                    descending:NO
                                          name:nil];
        MPSGraphTensor *vs = [g sortWithTensor:v
                                          axis:1
                                    descending:NO
                                          name:nil];
        MPSGraphTensor *df = [g subtractionWithPrimaryTensor:us
                                             secondaryTensor:vs
                                                        name:nil];
        MPSGraphTensor *sq = [g squareWithTensor:df name:nil];
        MPSGraphTensor *pr =
            [g reshapeTensor:[g meanOfTensor:sq axes:@[ @1 ] name:nil]
                   withShape:@[ @(L) ]
                        name:@"proj"];
        MPSGraphTensor *mn = [g meanOfTensor:pr axes:@[ @0 ] name:nil];
        MPSGraphTensor *dist =
            [g reshapeTensor:[g squareRootWithTensor:mn name:nil]
                   withShape:@[ @1 ]
                        name:@"dist"];

        NSDictionary *ft = @{
            t_x : [[MPSGraphShapedType alloc] initWithShape:@[ @(n), @(d) ]
                                                   dataType:MPSDataTypeFloat32],
            t_y : [[MPSGraphShapedType alloc] initWithShape:@[ @(n), @(d) ]
                                                   dataType:MPSDataTypeFloat32],
            t_th : [[MPSGraphShapedType alloc] initWithShape:@[ @(L), @(d) ]
                                                    dataType:MPSDataTypeFloat32],
        };
        NSDictionary *fd = @{
            t_x : [[MPSGraphTensorData alloc] initWithMTLBuffer:st->bx[VS_BASE]
                                                          shape:@[ @(n), @(d) ]
                                                       dataType:MPSDataTypeFloat32],
            t_y : [[MPSGraphTensorData alloc] initWithMTLBuffer:st->by[VS_BASE]
                                                          shape:@[ @(n), @(d) ]
                                                       dataType:MPSDataTypeFloat32],
            t_th : [[MPSGraphTensorData alloc] initWithMTLBuffer:st->bth[VS_BASE]
                                                           shape:@[ @(L), @(d) ]
                                                        dataType:MPSDataTypeFloat32],
        };
        MPSGraphTensorData *dp =
            [[MPSGraphTensorData alloc] initWithMTLBuffer:st->bpr[VS_BASE]
                                                    shape:@[ @(L) ]
                                                 dataType:MPSDataTypeFloat32];
        MPSGraphTensorData *dd =
            [[MPSGraphTensorData alloc] initWithMTLBuffer:st->bdist[VS_BASE]
                                                    shape:@[ @1 ]
                                                 dataType:MPSDataTypeFloat32];
        compile_mpsg_variants(st, g, ft, fd, @[ pr, dist ],
                              @{pr : dp, dist : dd});
    }
}

// ---------------------------------------------------------------------------
// Fair Zero-Malloc 1-Pass Accelerate / 10-Core GCD Baseline Runners
// ---------------------------------------------------------------------------

static bm_status run_mpsg_cand(otvs_state *st, otvs_cand_type ct, int use_ev)
{
    @autoreleasepool {
        MPSCommandBuffer *mcb =
            [MPSCommandBuffer commandBufferFromCommandQueue:g_otvs_q];
        if (mcb == nil) return BM_ERR_METAL;
        if (ct == OC_MPSG_L1) {
            [st->mpsg encodeToCommandBuffer:mcb
                                      feeds:st->mpsg_feeds
                           targetOperations:nil
                          resultsDictionary:st->mpsg_results
                        executionDescriptor:st->ed_l1];
        } else if (ct == OC_MPSG_L0) {
            [st->mpsg encodeToCommandBuffer:mcb
                                      feeds:st->mpsg_feeds
                           targetOperations:nil
                          resultsDictionary:st->mpsg_results
                        executionDescriptor:st->ed_l0];
        } else if (ct == OC_MPSG_EX_L1) {
            if (st->ex_l1 == nil) return BM_ERR_UNSUPPORTED;
            [st->ex_l1 encodeToCommandBuffer:mcb
                                 inputsArray:st->ex_l1_inputs
                                resultsArray:st->ex_l1_results
                         executionDescriptor:nil];
        } else if (ct == OC_MPSG_EX_L0) {
            if (st->ex_l0 == nil) return BM_ERR_UNSUPPORTED;
            [st->ex_l0 encodeToCommandBuffer:mcb
                                 inputsArray:st->ex_l0_inputs
                                resultsArray:st->ex_l0_results
                         executionDescriptor:nil];
        } else {
            return BM_ERR_ARG;
        }
        bm_status rc = wait_mps_cb(mcb, use_ev);
        if (rc == BM_OK && st->kind == OTVS_HETERO_SLICED_W2) {
            st->sw_dist[VS_BASE] = (double)*(const float *)st->bdist[VS_BASE].contents;
        }
        return rc;
    }
}

static bm_status run_acc_sinkhorn(otvs_state *st, int from_points)
{
    const uint32_t n = st->n, m = st->m, d = st->d;
    const float eps = from_points ? OTVS_SK_EPS : OTVS_DENSE_EPS;
    const float inv_eps = 1.0f / eps;
    const float *a = (const float *)st->ba[VS_BASE].contents;
    const float *b = (const float *)st->bb[VS_BASE].contents;
    float *f_out = (float *)st->bf[VS_BASE].contents;
    float *g_out = (float *)st->bg[VS_BASE].contents;
    float *c = st->acc_c;
    float *la = st->acc_la;
    float *lb = st->acc_lb;
    float *cvec = st->acc_cvec;
    float *tmp = st->acc_tmp;

    int ni = (int)n, mi = (int)m;
    vvlogf(la, a, &ni);
    vvlogf(lb, b, &mi);
    memset(f_out, 0, (size_t)n * 4u);
    memset(g_out, 0, (size_t)m * 4u);

    if (from_points) {
        const float *x = (const float *)st->bx[VS_BASE].contents;
        const float *y = (const float *)st->by[VS_BASE].contents;
        float *xn = st->acc_xn;
        float *yn = st->acc_yn;
        dispatch_apply(
            OTVS_CPU_THREADS,
            dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
            ^(size_t blk) {
                uint32_t lo =
                    (uint32_t)(((uint64_t)blk * n) / OTVS_CPU_THREADS);
                uint32_t hi =
                    (uint32_t)(((uint64_t)(blk + 1u) * n) / OTVS_CPU_THREADS);
                for (uint32_t i = lo; i < hi; i++) {
                    vDSP_svesq(x + (size_t)i * d, 1, &xn[i], d);
                }
            });
        dispatch_apply(
            OTVS_CPU_THREADS,
            dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
            ^(size_t blk) {
                uint32_t lo =
                    (uint32_t)(((uint64_t)blk * m) / OTVS_CPU_THREADS);
                uint32_t hi =
                    (uint32_t)(((uint64_t)(blk + 1u) * m) / OTVS_CPU_THREADS);
                for (uint32_t j = lo; j < hi; j++) {
                    vDSP_svesq(y + (size_t)j * d, 1, &yn[j], d);
                }
            });
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, (int)n, (int)m,
                    (int)d, -2.0f, x, (int)d, y, (int)d, 0.0f, c, (int)m);
        dispatch_apply(
            OTVS_CPU_THREADS,
            dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
            ^(size_t blk) {
                uint32_t lo =
                    (uint32_t)(((uint64_t)blk * n) / OTVS_CPU_THREADS);
                uint32_t hi =
                    (uint32_t)(((uint64_t)(blk + 1u) * n) / OTVS_CPU_THREADS);
                for (uint32_t i = lo; i < hi; i++) {
                    float *cr = c + (size_t)i * m;
                    float xni = xn[i];
                    for (uint32_t j = 0u; j < m; j++) {
                        float v = xni + yn[j] + cr[j];
                        cr[j] = (v > 0.0f ? -v : 0.0f) * inv_eps;
                    }
                }
            });
    } else {
        const float *cin = (const float *)st->bc[VS_BASE].contents;
        const float neg_ie = -inv_eps;
        dispatch_apply(
            OTVS_CPU_THREADS,
            dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
            ^(size_t blk) {
                uint32_t lo =
                    (uint32_t)(((uint64_t)blk * n) / OTVS_CPU_THREADS);
                uint32_t hi =
                    (uint32_t)(((uint64_t)(blk + 1u) * n) / OTVS_CPU_THREADS);
                size_t cnt = (size_t)(hi - lo) * m;
                vDSP_vsmul(cin + (size_t)lo * m, 1, &neg_ie,
                           c + (size_t)lo * m, 1, cnt);
            });
    }

    for (uint32_t it = 0u; it < OTVS_SK_ITERS; it++) {
        for (uint32_t j = 0u; j < m; j++) cvec[j] = g_out[j] * inv_eps + lb[j];
        dispatch_apply(
            OTVS_CPU_THREADS,
            dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
            ^(size_t blk) {
                uint32_t lo =
                    (uint32_t)(((uint64_t)blk * n) / OTVS_CPU_THREADS);
                uint32_t hi =
                    (uint32_t)(((uint64_t)(blk + 1u) * n) / OTVS_CPU_THREADS);
                float *buf = tmp + blk * (size_t)m;
                int mcnt = (int)m;
                for (uint32_t i = lo; i < hi; i++) {
                    vDSP_vadd(c + (size_t)i * m, 1, cvec, 1, buf, 1, m);
                    float mx = -INFINITY;
                    vDSP_maxv(buf, 1, &mx, m);
                    float nmx = -mx;
                    vDSP_vsadd(buf, 1, &nmx, buf, 1, m);
                    vvexpf(buf, buf, &mcnt);
                    float s = 0.0f;
                    vDSP_sve(buf, 1, &s, m);
                    f_out[i] = -eps * (mx + logf(s));
                }
            });

        for (uint32_t i = 0u; i < n; i++) cvec[i] = f_out[i] * inv_eps + la[i];
        dispatch_apply(
            OTVS_CPU_THREADS,
            dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
            ^(size_t blk) {
                uint32_t lo =
                    (uint32_t)(((uint64_t)blk * m) / OTVS_CPU_THREADS);
                uint32_t hi =
                    (uint32_t)(((uint64_t)(blk + 1u) * m) / OTVS_CPU_THREADS);
                float cm[64], cl[64];
                for (uint32_t j0 = lo; j0 < hi; j0 += 64u) {
                    uint32_t jc = (hi - j0 < 64u) ? (hi - j0) : 64u;
                    for (uint32_t q = 0u; q < jc; q++) {
                        cm[q] = -INFINITY;
                        cl[q] = 0.0f;
                    }
                    for (uint32_t i = 0u; i < n; i++) {
                        const float *cr = c + (size_t)i * m + j0;
                        float cv = cvec[i];
                        for (uint32_t q = 0u; q < jc; q++) {
                            float z = cr[q] + cv;
                            if (z > cm[q]) {
                                if (cl[q] > 0.0f) cl[q] *= expf(cm[q] - z);
                                cm[q] = z;
                                cl[q] += 1.0f;
                            } else {
                                float dz = z - cm[q];
                                if (dz > -88.0f) cl[q] += expf(dz);
                            }
                        }
                    }
                    for (uint32_t q = 0u; q < jc; q++) {
                        g_out[j0 + q] = -eps * (cm[q] + logf(cl[q]));
                    }
                }
            });
    }
    return BM_OK;
}

static bm_status run_acc_barycentric(otvs_state *st)
{
    const uint32_t n = st->n, m = st->m, d = st->d;
    const float inv_eps = 1.0f / OTVS_BARY_EPS;
    const float *x = (const float *)st->bx[VS_BASE].contents;
    const float *y = (const float *)st->by[VS_BASE].contents;
    const float *b = (const float *)st->bb[VS_BASE].contents;
    const float *g = (const float *)st->bg[VS_BASE].contents;
    const float *v = (const float *)st->bv[VS_BASE].contents;
    float *t_out = (float *)st->bt[VS_BASE].contents;
    float *xn = st->acc_xn;
    float *yn = st->acc_yn;
    float *lb = st->acc_lb;
    float *gv = st->acc_cvec;
    float *w_blk = st->acc_c;
    const uint32_t blk_r = st->acc_bary_blk;

    int mi = (int)m;
    vvlogf(lb, b, &mi);
    for (uint32_t j = 0u; j < m; j++) gv[j] = g[j] * inv_eps + lb[j];
    dispatch_apply(
        OTVS_CPU_THREADS,
        dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t blk) {
            uint32_t lo = (uint32_t)(((uint64_t)blk * n) / OTVS_CPU_THREADS);
            uint32_t hi =
                (uint32_t)(((uint64_t)(blk + 1u) * n) / OTVS_CPU_THREADS);
            for (uint32_t i = lo; i < hi; i++)
                vDSP_svesq(x + (size_t)i * d, 1, &xn[i], d);
        });
    dispatch_apply(
        OTVS_CPU_THREADS,
        dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t blk) {
            uint32_t lo = (uint32_t)(((uint64_t)blk * m) / OTVS_CPU_THREADS);
            uint32_t hi =
                (uint32_t)(((uint64_t)(blk + 1u) * m) / OTVS_CPU_THREADS);
            for (uint32_t j = lo; j < hi; j++)
                vDSP_svesq(y + (size_t)j * d, 1, &yn[j], d);
        });

    for (uint32_t r0 = 0u; r0 < n; r0 += blk_r) {
        uint32_t rc = (n - r0 < blk_r) ? (n - r0) : blk_r;
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, (int)rc, (int)m,
                    (int)d, -2.0f, x + (size_t)r0 * d, (int)d, y, (int)d, 0.0f,
                    w_blk, (int)m);
        dispatch_apply(
            OTVS_CPU_THREADS,
            dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
            ^(size_t blk) {
                uint32_t lo =
                    (uint32_t)(((uint64_t)blk * rc) / OTVS_CPU_THREADS);
                uint32_t hi =
                    (uint32_t)(((uint64_t)(blk + 1u) * rc) / OTVS_CPU_THREADS);
                int mcnt = (int)m;
                for (uint32_t i = lo; i < hi; i++) {
                    float *wr = w_blk + (size_t)i * m;
                    float xni = xn[r0 + i];
                    float mx = -INFINITY;
                    for (uint32_t j = 0u; j < m; j++) {
                        float dist = xni + yn[j] + wr[j];
                        if (dist < 0.0f) dist = 0.0f;
                        float z = gv[j] - dist * inv_eps;
                        wr[j] = z;
                        if (z > mx) mx = z;
                    }
                    float nmx = -mx;
                    vDSP_vsadd(wr, 1, &nmx, wr, 1, m);
                    vvexpf(wr, wr, &mcnt);
                    float s = 0.0f;
                    vDSP_sve(wr, 1, &s, m);
                    float inv_s = 1.0f / s;
                    vDSP_vsmul(wr, 1, &inv_s, wr, 1, m);
                }
            });
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, (int)rc, (int)d,
                    (int)m, 1.0f, w_blk, (int)m, v, (int)d, 0.0f,
                    t_out + (size_t)r0 * d, (int)d);
    }
    return BM_OK;
}

static bm_status run_acc_sliced_w2(otvs_state *st)
{
    const uint32_t n = st->n, d = st->d, L = st->L;
    const float *x = (const float *)st->bx[VS_BASE].contents;
    const float *y = (const float *)st->by[VS_BASE].contents;
    const float *th = (const float *)st->bth[VS_BASE].contents;
    float *proj = (float *)st->bpr[VS_BASE].contents;
    float *u = st->acc_u;
    float *v = st->acc_v;

    // Fresh GEMM overwrites u and v every call -> zero vDSP_vsort presorted trap!
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, (int)L, (int)n, (int)d,
                1.0f, th, (int)d, x, (int)d, 0.0f, u, (int)n);
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, (int)L, (int)n, (int)d,
                1.0f, th, (int)d, y, (int)d, 0.0f, v, (int)n);

    dispatch_apply(
        L, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t l) {
            float *ul = u + l * (size_t)n;
            float *vl = v + l * (size_t)n;
            vDSP_vsort(ul, n, 1);
            vDSP_vsort(vl, n, 1);
            float dsq = 0.0f;
            vDSP_distancesq(ul, 1, vl, 1, &dsq, n);
            proj[l] = dsq / (float)n;
        });
    double tot = 0.0;
    for (uint32_t l = 0u; l < L; l++) tot += (double)proj[l];
    st->sw_dist[VS_BASE] = sqrt(tot / (double)L);
    return BM_OK;
}

// Strong zero-malloc 10-core GCD Bertsekas epsilon-scaling Auction baseline.
static bm_status run_gcd_auction_10c(otvs_state *st)
{
    const uint32_t n = st->n;
    const float *c = (const float *)st->bc[VS_BASE].contents;
    uint32_t *assign = (uint32_t *)st->basg[VS_BASE].contents;
    float *cred = st->auc_cred;
    float *cmin = st->auc_cmin;
    float *price = st->auc_price;
    uint32_t *col_owner = st->auc_col_owner;
    uint32_t *act0 = st->auc_active0;
    uint32_t *act1 = st->auc_active1;
    uint32_t *row_j = st->auc_row_j;
    float *row_bid = st->auc_row_bid;
    uint32_t *col_win = st->auc_col_win;
    float *col_max = st->auc_col_max;

    // Row-min + col-min invariant preprocessing (10-core GCD).
    dispatch_apply(
        OTVS_CPU_THREADS,
        dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t blk) {
            uint32_t lo = (uint32_t)(((uint64_t)blk * n) / OTVS_CPU_THREADS);
            uint32_t hi =
                (uint32_t)(((uint64_t)(blk + 1u) * n) / OTVS_CPU_THREADS);
            for (uint32_t i = lo; i < hi; i++) {
                const float *sr = c + (size_t)i * n;
                float *dr = cred + (size_t)i * n;
                float rm = INFINITY;
                for (uint32_t j = 0u; j < n; j++)
                    if (sr[j] < rm) rm = sr[j];
                for (uint32_t j = 0u; j < n; j++) {
                    float v = sr[j] - rm;
                    dr[j] = v > 0.0f ? v : 0.0f;
                }
            }
        });
    for (uint32_t j = 0u; j < n; j++) cmin[j] = INFINITY;
    for (uint32_t i = 0u; i < n; i++) {
        const float *cr = cred + (size_t)i * n;
        for (uint32_t j = 0u; j < n; j++)
            if (cr[j] < cmin[j]) cmin[j] = cr[j];
    }
    double gap_sum_arr[OTVS_CPU_THREADS] = {0};
    float max_arr[OTVS_CPU_THREADS] = {0};
    double *gap_p = gap_sum_arr;
    float *max_p = max_arr;
    dispatch_apply(
        OTVS_CPU_THREADS,
        dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t blk) {
            uint32_t lo = (uint32_t)(((uint64_t)blk * n) / OTVS_CPU_THREADS);
            uint32_t hi =
                (uint32_t)(((uint64_t)(blk + 1u) * n) / OTVS_CPU_THREADS);
            double gs = 0.0;
            float mx = 0.0f;
            for (uint32_t i = lo; i < hi; i++) {
                float *cr = cred + (size_t)i * n;
                float m1 = INFINITY, m2 = INFINITY;
                for (uint32_t j = 0u; j < n; j++) {
                    float v = cr[j] - cmin[j];
                    if (v < 0.0f) v = 0.0f;
                    cr[j] = v;
                    if (v > mx) mx = v;
                    if (v < m1) {
                        m2 = m1;
                        m1 = v;
                    } else if (v < m2) {
                        m2 = v;
                    }
                }
                if (isfinite(m2)) gs += (double)(m2 - m1);
            }
            gap_p[blk] = gs;
            max_p[blk] = mx;
        });
    double tot_gap = 0.0;
    float cmax = 0.0f;
    for (uint32_t b = 0u; b < OTVS_CPU_THREADS; b++) {
        tot_gap += gap_sum_arr[b];
        if (max_arr[b] > cmax) cmax = max_arr[b];
    }
    memset(price, 0, (size_t)n * 4u);
    double mean_gap = tot_gap / (double)n;
    double eps = mean_gap > 0.0 ? mean_gap * 2.0 : (double)cmax * 0.1;
    double eps_final = (mean_gap > 0.0 ? mean_gap : (double)cmax) /
                       ((double)n * 20.0);
    if (eps_final < (double)cmax * 1e-7) eps_final = (double)cmax * 1e-7;
    if (eps < eps_final) eps = eps_final;

    const uint32_t UNASG = 0xFFFFFFFFu;
    uint32_t total_iters = 0u;
    for (;;) {
        float pmin = price[0];
        for (uint32_t j = 1u; j < n; j++)
            if (price[j] < pmin) pmin = price[j];
        if (pmin > 0.0f) {
            for (uint32_t j = 0u; j < n; j++) price[j] -= pmin;
        }
        for (uint32_t i = 0u; i < n; i++) {
            assign[i] = UNASG;
            col_owner[i] = UNASG;
            act0[i] = i;
        }
        uint32_t active = n;
        const float eps_f = (float)eps;

        while (active > 0u && total_iters < 20000u) {
            if (active >= 32u) {
                const uint32_t active_n = active;
                dispatch_apply(
                    OTVS_CPU_THREADS,
                    dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
                    ^(size_t blk) {
                        uint32_t lo = (uint32_t)(((uint64_t)blk * active_n) /
                                                 OTVS_CPU_THREADS);
                        uint32_t hi =
                            (uint32_t)(((uint64_t)(blk + 1u) * active_n) /
                                       OTVS_CPU_THREADS);
                        for (uint32_t k = lo; k < hi; k++) {
                            uint32_t i = act0[k];
                            const float *cr = cred + (size_t)i * n;
                            float v1 = INFINITY, v2 = INFINITY;
                            uint32_t j1 = 0u;
                            for (uint32_t j = 0u; j < n; j++) {
                                float a = cr[j] + price[j];
                                if (a < v1) {
                                    v2 = v1;
                                    v1 = a;
                                    j1 = j;
                                } else if (a < v2) {
                                    v2 = a;
                                }
                            }
                            float p_old = price[j1];
                            float np = p_old + (v2 - v1) + eps_f;
                            if (!(np > p_old)) np = nextafterf(p_old, INFINITY);
                            row_j[k] = j1;
                            row_bid[k] = np;
                        }
                    });
                for (uint32_t k = 0u; k < active; k++) {
                    uint32_t j = row_j[k];
                    col_win[j] = UNASG;
                    col_max[j] = -INFINITY;
                }
                for (uint32_t k = 0u; k < active; k++) {
                    uint32_t i = act0[k];
                    uint32_t j = row_j[k];
                    float bval = row_bid[k];
                    if (bval > col_max[j] ||
                        (bval == col_max[j] && i < col_win[j])) {
                        col_max[j] = bval;
                        col_win[j] = i;
                    }
                }
                uint32_t next_a = 0u;
                for (uint32_t k = 0u; k < active; k++) {
                    uint32_t i = act0[k];
                    uint32_t j = row_j[k];
                    if (col_win[j] == i) {
                        col_win[j] = UNASG;
                        price[j] = col_max[j];
                        uint32_t prev = col_owner[j];
                        col_owner[j] = i;
                        assign[i] = j;
                        if (prev != UNASG) {
                            assign[prev] = UNASG;
                            act1[next_a++] = prev;
                        }
                    } else {
                        act1[next_a++] = i;
                    }
                }
                uint32_t *tmp = act0;
                act0 = act1;
                act1 = tmp;
                active = next_a;
            } else {
                uint32_t next_a = 0u;
                for (uint32_t k = 0u; k < active; k++) {
                    uint32_t i = act0[k];
                    const float *cr = cred + (size_t)i * n;
                    float v1 = INFINITY, v2 = INFINITY;
                    uint32_t j1 = 0u;
                    for (uint32_t j = 0u; j < n; j++) {
                        float a = cr[j] + price[j];
                        if (a < v1) {
                            v2 = v1;
                            v1 = a;
                            j1 = j;
                        } else if (a < v2) {
                            v2 = a;
                        }
                    }
                    float p_old = price[j1];
                    float np = p_old + (v2 - v1) + eps_f;
                    if (!(np > p_old)) np = nextafterf(p_old, INFINITY);
                    price[j1] = np;
                    uint32_t prev = col_owner[j1];
                    col_owner[j1] = i;
                    assign[i] = j1;
                    if (prev != UNASG) {
                        assign[prev] = UNASG;
                        act1[next_a++] = prev;
                    }
                }
                uint32_t *tmp = act0;
                act0 = act1;
                act1 = tmp;
                active = next_a;
            }
            total_iters++;
        }
        if (eps <= eps_final * 1.0001 || total_iters >= 20000u) break;
        eps /= 6.0;
        if (eps < eps_final) eps = eps_final;
    }
    return BM_OK;
}

static bm_status run_base_cand(otvs_state *st, otvs_cand_type ct, int use_ev)
{
    if (is_gpu_cand(ct)) {
        return run_mpsg_cand(st, ct, use_ev);
    }
    if (ct == OC_ACC_GCD) {
        if (st->kind == OTVS_GPU_SINKHORN || st->kind == OTVS_HETERO_SINKHORN) {
            return run_acc_sinkhorn(st, 1);
        }
        if (st->kind == OTVS_GPU_SINKHORN_DENSE) {
            return run_acc_sinkhorn(st, 0);
        }
        if (st->kind == OTVS_GPU_BARYCENTRIC) {
            return run_acc_barycentric(st);
        }
        if (st->kind == OTVS_HETERO_SLICED_W2) {
            return run_acc_sliced_w2(st);
        }
    }
    if (ct == OC_GCD_10C && st->kind == OTVS_GPU_AUCTION) {
        return run_gcd_auction_10c(st);
    }
    if (ct == OC_CPU_HUNGARIAN && st->kind == OTVS_GPU_AUCTION) {
        run_hungarian_f64(st->n, (const float *)st->bc[VS_BASE].contents,
                          &st->hws, (uint32_t *)st->basg[VS_BASE].contents);
        return BM_OK;
    }
    return BM_ERR_ARG;
}

static bm_status run_ours(otvs_state *st)
{
    if (st->kind == OTVS_GPU_SINKHORN || st->kind == OTVS_HETERO_SINKHORN) {
        bm_ot_sinkhorn_params sp = {.metric = BM_OT_METRIC_L2_SQ,
                                    .eps = OTVS_SK_EPS,
                                    .max_iters = OTVS_SK_ITERS,
                                    .flags = BM_OT_SINKHORN_FIXED_ITERS};
        return bm_gpu_ot_sinkhorn_f32(
            st->ctx, st->n, st->m, st->d, (__bridge void *)st->bx[VS_OURS],
            (__bridge void *)st->by[VS_OURS], (__bridge void *)st->ba[VS_OURS],
            (__bridge void *)st->bb[VS_OURS], (__bridge void *)st->bf[VS_OURS],
            (__bridge void *)st->bg[VS_OURS], &sp, NULL);
    }
    if (st->kind == OTVS_GPU_BARYCENTRIC) {
        bm_ot_bary_params bp = {.metric = BM_OT_METRIC_L2_SQ,
                                .eps = OTVS_BARY_EPS};
        return bm_gpu_ot_barycentric_map_f32(
            st->ctx, st->n, st->m, st->d, st->d,
            (__bridge void *)st->bx[VS_OURS], (__bridge void *)st->by[VS_OURS],
            (__bridge void *)st->ba[VS_OURS], (__bridge void *)st->bb[VS_OURS],
            (__bridge void *)st->bf[VS_OURS], (__bridge void *)st->bg[VS_OURS],
            (__bridge void *)st->bv[VS_OURS], (__bridge void *)st->bt[VS_OURS],
            &bp, NULL);
    }
    if (st->kind == OTVS_GPU_SINKHORN_DENSE) {
        bm_ot_sinkhorn_params sp = {.eps = OTVS_DENSE_EPS,
                                    .max_iters = OTVS_SK_ITERS,
                                    .flags = BM_OT_SINKHORN_FIXED_ITERS};
        return bm_gpu_ot_sinkhorn_dense_f32(
            st->ctx, st->n, st->m, (__bridge void *)st->bc[VS_OURS],
            (__bridge void *)st->ba[VS_OURS], (__bridge void *)st->bb[VS_OURS],
            (__bridge void *)st->bf[VS_OURS], (__bridge void *)st->bg[VS_OURS],
            NULL, &sp, NULL);
    }
    if (st->kind == OTVS_HETERO_SLICED_W2) {
        bm_ot_sw_params swp = {.p = 2u};
        return bm_gpu_ot_sliced_wasserstein_f32(
            st->ctx, st->n, st->n, st->d, st->L,
            (__bridge void *)st->bx[VS_OURS], (__bridge void *)st->by[VS_OURS],
            NULL, NULL, (__bridge void *)st->bth[VS_OURS],
            (__bridge void *)st->bpr[VS_OURS], &st->sw_dist[VS_OURS], &swp,
            NULL);
    }
    if (st->kind == OTVS_GPU_AUCTION) {
        return bm_gpu_ot_auction_f32(
            st->ctx, st->n, (__bridge void *)st->bc[VS_OURS],
            (__bridge void *)st->basg[VS_OURS], NULL, NULL);
    }
    return BM_ERR_ARG;
}

static bm_status otvs_sample(void *vp, int side, uint32_t calls, uint64_t *ns)
{
    otvs_state *st = (otvs_state *)vp;
    uint64_t t0 = bm_cpu_now_ns();
    for (uint32_t i = 0u; i < calls; i++) {
        bm_status rc =
            (side == VS_OURS)
                ? run_ours(st)
                : run_base_cand(st, st->cands[st->base_idx], st->base_use_event);
        if (rc != BM_OK) return rc;
    }
    *ns = bm_cpu_now_ns() - t0;
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Strict 100%-Element Verification (&&: BOTH rel_l2 AND scale-aware max_abs!)
// ---------------------------------------------------------------------------

static int check_vec_strict(const float *got, const double *ref, size_t n,
                            double max_rel, double max_abs_scale,
                            double *rel_out, double *abs_out,
                            double *scale_out)
{
    double err2 = 0.0, ref2 = 0.0, max_abs = 0.0, ref_max = 0.0;
    for (size_t i = 0u; i < n; i++) {
        if (!isfinite(got[i])) {
            *rel_out = INFINITY;
            *abs_out = INFINITY;
            *scale_out = 0.0;
            return 0;
        }
        double e = fabs((double)got[i] - ref[i]);
        double r = fabs(ref[i]);
        err2 += e * e;
        ref2 += r * r;
        if (e > max_abs) max_abs = e;
        if (r > ref_max) ref_max = r;
    }
    double rel = sqrt(err2) / (sqrt(ref2) > 1e-12 ? sqrt(ref2) : 1.0);
    double lim = max_abs_scale * (1.0 + ref_max);
    *rel_out = rel;
    *abs_out = max_abs;
    *scale_out = lim;
    return (rel <= max_rel) && (max_abs <= lim);
}

static void inject_corrupt(otvs_state *st, int side)
{
    if (st->kind == OTVS_GPU_SINKHORN || st->kind == OTVS_HETERO_SINKHORN ||
        st->kind == OTVS_GPU_SINKHORN_DENSE) {
        ((float *)st->bf[side].contents)[0] = NAN;
    } else if (st->kind == OTVS_GPU_BARYCENTRIC) {
        ((float *)st->bt[side].contents)[0] = NAN;
    } else if (st->kind == OTVS_HETERO_SLICED_W2) {
        ((float *)st->bpr[side].contents)[0] = NAN;
        st->sw_dist[side] = NAN;
    } else if (st->kind == OTVS_GPU_AUCTION) {
        ((uint32_t *)st->basg[side].contents)[0] = 0xFFFFFFFFu;
    }
}

static int verify_side(otvs_state *st, int side, char *out, size_t out_sz)
{
    if (st->corrupt == side) {
        inject_corrupt(st, side);
    }
    if (st->kind == OTVS_GPU_SINKHORN || st->kind == OTVS_HETERO_SINKHORN ||
        st->kind == OTVS_GPU_SINKHORN_DENSE) {
        double rf = 0, af = 0, sf = 0, rg = 0, ag = 0, sg = 0;
        int okf = check_vec_strict((const float *)st->bf[side].contents,
                                   st->ref_f, st->n, 5e-4, 5e-4, &rf, &af, &sf);
        int okg = check_vec_strict((const float *)st->bg[side].contents,
                                   st->ref_g, st->m, 5e-4, 5e-4, &rg, &ag, &sg);
        snprintf(out, out_sz, "f_rel=%.2e f_abs=%.2e g_rel=%.2e g_abs=%.2e", rf,
                 af, rg, ag);
        return okf && okg;
    }
    if (st->kind == OTVS_GPU_BARYCENTRIC) {
        double r = 0, a = 0, s = 0;
        int ok = check_vec_strict((const float *)st->bt[side].contents,
                                  st->ref_t, (size_t)st->n * st->d, 5e-4, 5e-4,
                                  &r, &a, &s);
        snprintf(out, out_sz, "rel_l2=%.2e max_abs=%.2e (lim=%.2e)", r, a, s);
        return ok;
    }
    if (st->kind == OTVS_HETERO_SLICED_W2) {
        double r = 0, a = 0, s = 0;
        int okp = check_vec_strict((const float *)st->bpr[side].contents,
                                   st->ref_proj, st->L, 5e-4, 5e-4, &r, &a, &s);
        double d_err = fabs(st->sw_dist[side] - st->ref_sw_dist);
        double d_lim = 5e-4 * (1.0 + fabs(st->ref_sw_dist));
        int okd = isfinite(st->sw_dist[side]) && (d_err <= d_lim);
        snprintf(out, out_sz, "dist_err=%.2e proj_rel=%.2e proj_abs=%.2e",
                 d_err, r, a);
        return okp && okd;
    }
    if (st->kind == OTVS_GPU_AUCTION) {
        const uint32_t n = st->n;
        const uint32_t *asg = (const uint32_t *)st->basg[side].contents;
        const float *c = (const float *)st->bc[side].contents;
        uint8_t *seen = (uint8_t *)calloc(n, 1u);
        int bij = (seen != NULL);
        double cost = 0.0;
        if (bij) {
            for (uint32_t i = 0u; i < n; i++) {
                uint32_t j = asg[i];
                if (j >= n || seen[j]) {
                    bij = 0;
                    break;
                }
                seen[j] = 1u;
                cost += (double)c[(size_t)i * n + j];
            }
            free(seen);
        }
        double gap = cost - st->ref_auc_opt;
        double tol = 5e-3 * (1.0 + fabs(st->ref_auc_opt));
        int ok = bij && isfinite(cost) && (gap >= -1e-4) && (gap <= tol);
        snprintf(out, out_sz, "bij=%d cost=%.5f opt=%.5f gap=%.2e", bij, cost,
                 st->ref_auc_opt, gap);
        return ok;
    }
    snprintf(out, out_sz, "unknown case");
    return 0;
}

// ---------------------------------------------------------------------------
// Candidate Trial Race & Entry Point (vs_ot_prepare)
// ---------------------------------------------------------------------------

static void add_cand(otvs_state *st, otvs_cand_type ct, const char *name)
{
    if (st->cand_count < OTVS_MAX_CANDS) {
        st->cands[st->cand_count] = ct;
        st->cand_names[st->cand_count] = name;
        st->cand_count++;
    }
}

static bm_status pick_fastest_base(otvs_state *st, vs_pair *pair, char *message,
                                   size_t message_size)
{
    double best_ns = INFINITY;
    int best_idx = -1;
    int best_ev = 0;
    size_t pos = 0u;
    pair->trials[0] = '\0';

    for (int ci = 0; ci < st->cand_count; ci++) {
        otvs_cand_type ct = st->cands[ci];
        int modes = is_gpu_cand(ct) ? 2 : 1;
        for (int ev = 0; ev < modes; ev++) {
            if (run_base_cand(st, ct, ev) != BM_OK) {
                continue;
            }
            char chk[160] = "";
            if (!verify_side(st, VS_BASE, chk, sizeof chk)) {
                // Skip candidate only if not intentionally corrupting VS_BASE
                if (st->corrupt != VS_BASE) {
                    continue;
                }
            }
            uint64_t tw0 = bm_cpu_now_ns();
            while (bm_cpu_now_ns() - tw0 < OTVS_TRIAL_WARM_NS) {
                if (run_base_cand(st, ct, ev) != BM_OK) break;
            }
            double samples[OTVS_TRIAL_SAMPLES];
            int ok = 1;
            for (int s = 0; s < OTVS_TRIAL_SAMPLES; s++) {
                uint64_t t0 = bm_cpu_now_ns();
                if (run_base_cand(st, ct, ev) != BM_OK) {
                    ok = 0;
                    break;
                }
                samples[s] = (double)(bm_cpu_now_ns() - t0);
            }
            if (!ok) continue;
            qsort(samples, OTVS_TRIAL_SAMPLES, sizeof(double), cmp_double);
            double med = samples[OTVS_TRIAL_SAMPLES / 2];

            char cname[48];
            snprintf(cname, sizeof cname, "%s%s", st->cand_names[ci],
                     (is_gpu_cand(ct) && ev) ? ".ev" : "");
            if (pos < sizeof(pair->trials) - 1u) {
                int w = snprintf(pair->trials + pos, sizeof(pair->trials) - pos,
                                 "%s%s=%.4g", pos > 0u ? " " : "", cname,
                                 shown_4g(med));
                if (w > 0) pos += (size_t)w;
            }
            if (med < best_ns) {
                best_ns = med;
                best_idx = ci;
                best_ev = ev;
                snprintf(pair->base_call, sizeof(pair->base_call), "%s", cname);
            }
        }
    }

    if (best_idx < 0) {
        snprintf(message, message_size,
                 "no baseline candidate succeeded for %s",
                 pair->base_call[0] ? pair->base_call : "ot case");
        return BM_ERR_GPU;
    }
    st->base_idx = best_idx;
    st->base_use_event = best_ev;
    return BM_OK;
}

bm_status vs_ot_prepare(const vs_request *request, vs_pair *pair, char *message,
                        size_t message_size)
{
    if (request == NULL || pair == NULL || request->name == NULL) {
        snprintf(message, message_size, "invalid vs_ot_prepare arguments");
        return BM_ERR_ARG;
    }
    bm_status rc = otvs_open_metal(message, message_size);
    if (rc != BM_OK) return rc;

    otvs_kind kind;
    int need_dims = 0;
    if (strcmp(request->name, "gpu.ot.sinkhorn.f32") == 0) {
        kind = OTVS_GPU_SINKHORN;
        need_dims = 3;
    } else if (strcmp(request->name, "ot.hetero.sinkhorn.f32") == 0) {
        kind = OTVS_HETERO_SINKHORN;
        need_dims = 3;
    } else if (strcmp(request->name, "gpu.ot.barycentric.f32") == 0) {
        kind = OTVS_GPU_BARYCENTRIC;
        need_dims = 3;
    } else if (strcmp(request->name, "gpu.ot.sinkhorn_dense.f32") == 0) {
        kind = OTVS_GPU_SINKHORN_DENSE;
        need_dims = 2;
    } else if (strcmp(request->name, "ot.hetero.sliced_w2.f32") == 0) {
        kind = OTVS_HETERO_SLICED_W2;
        need_dims = 3;
    } else if (strcmp(request->name, "gpu.ot.auction.f32") == 0) {
        kind = OTVS_GPU_AUCTION;
        need_dims = 2;
    } else {
        snprintf(message, message_size, "unknown ot vs case '%s'",
                 request->name);
        return BM_ERR_ARG;
    }

    if (request->dim_count != need_dims) {
        snprintf(message, message_size, "%s expects %d dimensions, got %d",
                 request->name, need_dims, request->dim_count);
        return BM_ERR_ARG;
    }
    for (int i = 0; i < need_dims; i++) {
        if (request->dims[i] == 0ull || request->dims[i] > UINT32_MAX) {
            snprintf(message, message_size, "%s dimension %d out of range",
                     request->name, i);
            return BM_ERR_RANGE;
        }
    }

    uint32_t n = (uint32_t)request->dims[0];
    uint32_t m = 0u, d = 0u, L = 0u;
    if (kind == OTVS_GPU_SINKHORN || kind == OTVS_HETERO_SINKHORN ||
        kind == OTVS_GPU_BARYCENTRIC) {
        m = (uint32_t)request->dims[1];
        d = (uint32_t)request->dims[2];
    } else if (kind == OTVS_GPU_SINKHORN_DENSE) {
        m = (uint32_t)request->dims[1];
    } else if (kind == OTVS_HETERO_SLICED_W2) {
        m = n;
        d = (uint32_t)request->dims[1];
        L = (uint32_t)request->dims[2];
    } else if (kind == OTVS_GPU_AUCTION) {
        m = (uint32_t)request->dims[1];
        if (n != m) {
            snprintf(message, message_size,
                     "%s requires square NxN shape, got %ux%u", request->name,
                     n, m);
            return BM_ERR_ARG;
        }
    }

    // Overflow + 24 GiB RAM safety cap check.
    uint64_t est_ram = 0ull, tmp64 = 0ull;
    if (kind == OTVS_GPU_SINKHORN || kind == OTVS_HETERO_SINKHORN) {
        if (otvs_mul_u64_ovf(n, m, &tmp64) ||
            otvs_mul_u64_ovf(tmp64, 12ull, &est_ram)) {
            snprintf(message, message_size, "%s size overflow", request->name);
            return BM_ERR_RANGE;
        }
    } else if (kind == OTVS_GPU_BARYCENTRIC) {
        uint64_t nm_bytes = 0ull;
        if (otvs_mul_u64_ovf(n, d, &tmp64) ||
            otvs_mul_u64_ovf(tmp64, 32ull, &est_ram) ||
            otvs_mul_u64_ovf(n, m, &nm_bytes) ||
            otvs_mul_u64_ovf(nm_bytes, 8ull, &nm_bytes)) {
            snprintf(message, message_size, "%s size overflow", request->name);
            return BM_ERR_RANGE;
        }
        if ((uint64_t)n * (uint64_t)m <= 16384ull * 16384ull) {
            if (est_ram > UINT64_MAX - nm_bytes) {
                snprintf(message, message_size, "%s size overflow",
                         request->name);
                return BM_ERR_RANGE;
            }
            est_ram += nm_bytes;
        }
    } else if (kind == OTVS_GPU_SINKHORN_DENSE || kind == OTVS_GPU_AUCTION) {
        if (otvs_mul_u64_ovf(n, m, &tmp64) ||
            otvs_mul_u64_ovf(tmp64, 24ull, &est_ram)) {
            snprintf(message, message_size, "%s size overflow", request->name);
            return BM_ERR_RANGE;
        }
    } else if (kind == OTVS_HETERO_SLICED_W2) {
        if (otvs_mul_u64_ovf(n, L, &tmp64) ||
            otvs_mul_u64_ovf(tmp64, 28ull, &est_ram)) {
            snprintf(message, message_size, "%s size overflow", request->name);
            return BM_ERR_RANGE;
        }
    }
    if (est_ram > OTVS_MAX_RAM_BYTES) {
        snprintf(message, message_size,
                 "%s estimated memory %.2f GiB exceeds %.1f GiB safety cap",
                 request->name, (double)est_ram / (double)(1ull << 30),
                 (double)OTVS_MAX_RAM_BYTES / (double)(1ull << 30));
        return BM_ERR_RANGE;
    }

    otvs_state *st = (otvs_state *)calloc(1u, sizeof(otvs_state));
    if (st == NULL) {
        snprintf(message, message_size, "out of memory allocating otvs_state");
        return BM_ERR_MEMORY;
    }
    st->kind = kind;
    st->n = n;
    st->m = m;
    st->d = d;
    st->L = L;
    st->corrupt = request->corrupt;

    bm_ot_mode mode = (kind == OTVS_HETERO_SINKHORN ||
                       kind == OTVS_HETERO_SLICED_W2)
                          ? BM_OT_HETERO
                          : BM_OT_GPU;
    rc = bm_gpu_ot_create((__bridge void *)g_otvs_dev,
                          (__bridge void *)g_otvs_q, mode, &st->ctx, message,
                          message_size);
    if (rc != BM_OK) {
        otvs_release(st);
        return rc;
    }

    // Allocate buffers, generate deterministic inputs, build references & baselines.
    if (kind == OTVS_GPU_SINKHORN || kind == OTVS_HETERO_SINKHORN) {
        for (int s = 0; s < 2; s++) {
            st->bx[s] = alloc_shared((size_t)n * d * 4u);
            st->by[s] = alloc_shared((size_t)m * d * 4u);
            st->ba[s] = alloc_shared((size_t)n * 4u);
            st->bb[s] = alloc_shared((size_t)m * 4u);
            st->bf[s] = alloc_shared((size_t)n * 4u);
            st->bg[s] = alloc_shared((size_t)m * 4u);
            if (!st->bx[s] || !st->by[s] || !st->ba[s] || !st->bb[s] ||
                !st->bf[s] || !st->bg[s]) {
                snprintf(message, message_size,
                         "failed to allocate Metal buffers for %s",
                         request->name);
                otvs_release(st);
                return BM_ERR_MEMORY;
            }
        }
        st->blog_a = alloc_shared((size_t)n * 4u);
        st->blog_b = alloc_shared((size_t)m * 4u);
        st->ref_f = (double *)malloc((size_t)n * sizeof(double));
        st->ref_g = (double *)malloc((size_t)m * sizeof(double));
        st->acc_c = (float *)malloc((size_t)n * m * 4u);
        st->acc_xn = (float *)malloc((size_t)n * 4u);
        st->acc_yn = (float *)malloc((size_t)m * 4u);
        st->acc_la = (float *)malloc((size_t)n * 4u);
        st->acc_lb = (float *)malloc((size_t)m * 4u);
        st->acc_cvec = (float *)malloc((size_t)(n > m ? n : m) * 4u);
        st->acc_tmp = (float *)malloc((size_t)OTVS_CPU_THREADS * m * 4u);
        if (!st->blog_a || !st->blog_b || !st->ref_f || !st->ref_g ||
            !st->acc_c || !st->acc_xn || !st->acc_yn || !st->acc_la ||
            !st->acc_lb || !st->acc_cvec || !st->acc_tmp) {
            snprintf(message, message_size,
                     "out of memory allocating Sinkhorn buffers for %s",
                     request->name);
            otvs_release(st);
            return BM_ERR_MEMORY;
        }
        gen_cloud_f32((float *)st->bx[VS_BASE].contents, n, d, 0x116A01ull,
                      0.0f);
        gen_cloud_f32((float *)st->by[VS_BASE].contents, m, d, 0x116A02ull,
                      0.25f);
        gen_simplex_f32((float *)st->ba[VS_BASE].contents, n, 0x116A03ull);
        gen_simplex_f32((float *)st->bb[VS_BASE].contents, m, 0x116A04ull);
        memcpy(st->bx[VS_OURS].contents, st->bx[VS_BASE].contents,
               (size_t)n * d * 4u);
        memcpy(st->by[VS_OURS].contents, st->by[VS_BASE].contents,
               (size_t)m * d * 4u);
        memcpy(st->ba[VS_OURS].contents, st->ba[VS_BASE].contents,
               (size_t)n * 4u);
        memcpy(st->bb[VS_OURS].contents, st->bb[VS_BASE].contents,
               (size_t)m * 4u);
        int ni = (int)n, mi = (int)m;
        vvlogf((float *)st->blog_a.contents,
               (const float *)st->ba[VS_BASE].contents, &ni);
        vvlogf((float *)st->blog_b.contents,
               (const float *)st->bb[VS_BASE].contents, &mi);

        if (!ref_sinkhorn_points_f64(
                n, m, d, (const float *)st->bx[VS_BASE].contents,
                (const float *)st->by[VS_BASE].contents,
                (const float *)st->ba[VS_BASE].contents,
                (const float *)st->bb[VS_BASE].contents, OTVS_SK_EPS,
                OTVS_SK_ITERS, st->ref_f, st->ref_g)) {
            snprintf(message, message_size,
                     "out of memory computing pure-double Sinkhorn reference");
            otvs_release(st);
            return BM_ERR_MEMORY;
        }

        // Build MPSGraph explicit-cost Sinkhorn (keep under 24 GiB safely).
        if ((uint64_t)n * (uint64_t)m <= 16384ull * 16384ull) {
            build_mpsg_sinkhorn(st, 1);
            add_cand(st, OC_MPSG_L1, "mpsg.L1");
            add_cand(st, OC_MPSG_L0, "mpsg.L0");
            if (st->ex_l1) add_cand(st, OC_MPSG_EX_L1, "mpsg.exL1");
            if (st->ex_l0) add_cand(st, OC_MPSG_EX_L0, "mpsg.exL0");
        }
        add_cand(st, OC_ACC_GCD, "acc.sgemm+gcd");

        pair->bytes = ((double)(n + m) * (double)d + 2.0 * (double)(n + m)) * 4.0;
        pair->flops = 120.0 * (double)n * (double)m * (double)d;
        pair->calls = ((uint64_t)n * m >= 64000000ull) ? 1u : 2u;
    } else if (kind == OTVS_GPU_BARYCENTRIC) {
        for (int s = 0; s < 2; s++) {
            st->bx[s] = alloc_shared((size_t)n * d * 4u);
            st->by[s] = alloc_shared((size_t)m * d * 4u);
            st->ba[s] = alloc_shared((size_t)n * 4u);
            st->bb[s] = alloc_shared((size_t)m * 4u);
            st->bf[s] = alloc_shared((size_t)n * 4u);
            st->bg[s] = alloc_shared((size_t)m * 4u);
            st->bv[s] = alloc_shared((size_t)m * d * 4u);
            st->bt[s] = alloc_shared((size_t)n * d * 4u);
            if (!st->bx[s] || !st->by[s] || !st->ba[s] || !st->bb[s] ||
                !st->bf[s] || !st->bg[s] || !st->bv[s] || !st->bt[s]) {
                snprintf(message, message_size,
                         "failed to allocate Metal buffers for %s",
                         request->name);
                otvs_release(st);
                return BM_ERR_MEMORY;
            }
        }
        st->blog_b = alloc_shared((size_t)m * 4u);
        st->ref_t = (double *)malloc((size_t)n * d * sizeof(double));
        st->acc_bary_blk = (n < 1024u) ? n : 1024u;
        st->acc_c = (float *)malloc((size_t)st->acc_bary_blk * m * 4u);
        st->acc_xn = (float *)malloc((size_t)n * 4u);
        st->acc_yn = (float *)malloc((size_t)m * 4u);
        st->acc_lb = (float *)malloc((size_t)m * 4u);
        st->acc_cvec = (float *)malloc((size_t)m * 4u);
        if (!st->blog_b || !st->ref_t || !st->acc_c || !st->acc_xn ||
            !st->acc_yn || !st->acc_lb || !st->acc_cvec) {
            snprintf(message, message_size,
                     "out of memory allocating barycentric buffers for %s",
                     request->name);
            otvs_release(st);
            return BM_ERR_MEMORY;
        }
        gen_cloud_f32((float *)st->bx[VS_BASE].contents, n, d, 0x116B01ull,
                      0.0f);
        gen_cloud_f32((float *)st->by[VS_BASE].contents, m, d, 0x116B02ull,
                      0.25f);
        gen_cloud_f32((float *)st->bv[VS_BASE].contents, m, d, 0x116B05ull,
                      0.0f);
        gen_simplex_f32((float *)st->ba[VS_BASE].contents, n, 0x116B03ull);
        gen_simplex_f32((float *)st->bb[VS_BASE].contents, m, 0x116B04ull);
        uint64_t gs = 0x116B06ull;
        for (uint32_t i = 0u; i < n; i++)
            ((float *)st->bf[VS_BASE].contents)[i] =
                (float)(0.2 * rng_normal(&gs));
        for (uint32_t j = 0u; j < m; j++)
            ((float *)st->bg[VS_BASE].contents)[j] =
                (float)(0.2 * rng_normal(&gs));
        memcpy(st->bx[VS_OURS].contents, st->bx[VS_BASE].contents,
               (size_t)n * d * 4u);
        memcpy(st->by[VS_OURS].contents, st->by[VS_BASE].contents,
               (size_t)m * d * 4u);
        memcpy(st->bv[VS_OURS].contents, st->bv[VS_BASE].contents,
               (size_t)m * d * 4u);
        memcpy(st->ba[VS_OURS].contents, st->ba[VS_BASE].contents,
               (size_t)n * 4u);
        memcpy(st->bb[VS_OURS].contents, st->bb[VS_BASE].contents,
               (size_t)m * 4u);
        memcpy(st->bf[VS_OURS].contents, st->bf[VS_BASE].contents,
               (size_t)n * 4u);
        memcpy(st->bg[VS_OURS].contents, st->bg[VS_BASE].contents,
               (size_t)m * 4u);
        int mi = (int)m;
        vvlogf((float *)st->blog_b.contents,
               (const float *)st->bb[VS_BASE].contents, &mi);

        if (!ref_barycentric_f64(
                n, m, d, d, (const float *)st->bx[VS_BASE].contents,
                (const float *)st->by[VS_BASE].contents,
                (const float *)st->bb[VS_BASE].contents,
                (const float *)st->bg[VS_BASE].contents,
                (const float *)st->bv[VS_BASE].contents, OTVS_BARY_EPS,
                st->ref_t)) {
            snprintf(message, message_size,
                     "out of memory computing pure-double barycentric ref");
            otvs_release(st);
            return BM_ERR_MEMORY;
        }

        if ((uint64_t)n * (uint64_t)m <= 16384ull * 16384ull) {
            build_mpsg_barycentric(st);
            add_cand(st, OC_MPSG_L1, "mpsg.L1");
            add_cand(st, OC_MPSG_L0, "mpsg.L0");
            if (st->ex_l1) add_cand(st, OC_MPSG_EX_L1, "mpsg.exL1");
            if (st->ex_l0) add_cand(st, OC_MPSG_EX_L0, "mpsg.exL0");
        }
        add_cand(st, OC_ACC_GCD, "acc.sgemm+gcd");

        pair->bytes = (2.0 * (double)(n + m) * (double)d +
                       2.0 * (double)(n + m)) *
                      4.0;
        pair->flops = 4.0 * (double)n * (double)m * (double)d;
        pair->calls = ((uint64_t)n * m >= 64000000ull) ? 2u : 4u;
    } else if (kind == OTVS_GPU_SINKHORN_DENSE) {
        for (int s = 0; s < 2; s++) {
            st->bc[s] = alloc_shared((size_t)n * m * 4u);
            st->ba[s] = alloc_shared((size_t)n * 4u);
            st->bb[s] = alloc_shared((size_t)m * 4u);
            st->bf[s] = alloc_shared((size_t)n * 4u);
            st->bg[s] = alloc_shared((size_t)m * 4u);
            if (!st->bc[s] || !st->ba[s] || !st->bb[s] || !st->bf[s] ||
                !st->bg[s]) {
                snprintf(message, message_size,
                         "failed to allocate Metal buffers for %s",
                         request->name);
                otvs_release(st);
                return BM_ERR_MEMORY;
            }
        }
        st->blog_a = alloc_shared((size_t)n * 4u);
        st->blog_b = alloc_shared((size_t)m * 4u);
        st->ref_f = (double *)malloc((size_t)n * sizeof(double));
        st->ref_g = (double *)malloc((size_t)m * sizeof(double));
        st->acc_c = (float *)malloc((size_t)n * m * 4u);
        st->acc_la = (float *)malloc((size_t)n * 4u);
        st->acc_lb = (float *)malloc((size_t)m * 4u);
        st->acc_cvec = (float *)malloc((size_t)(n > m ? n : m) * 4u);
        st->acc_tmp = (float *)malloc((size_t)OTVS_CPU_THREADS * m * 4u);
        if (!st->blog_a || !st->blog_b || !st->ref_f || !st->ref_g ||
            !st->acc_c || !st->acc_la || !st->acc_lb || !st->acc_cvec ||
            !st->acc_tmp) {
            snprintf(message, message_size,
                     "out of memory allocating dense Sinkhorn buffers for %s",
                     request->name);
            otvs_release(st);
            return BM_ERR_MEMORY;
        }
        gen_dense_cost_f32((float *)st->bc[VS_BASE].contents, n, m,
                           0x116C01ull);
        gen_simplex_f32((float *)st->ba[VS_BASE].contents, n, 0x116C02ull);
        gen_simplex_f32((float *)st->bb[VS_BASE].contents, m, 0x116C03ull);
        memcpy(st->bc[VS_OURS].contents, st->bc[VS_BASE].contents,
               (size_t)n * m * 4u);
        memcpy(st->ba[VS_OURS].contents, st->ba[VS_BASE].contents,
               (size_t)n * 4u);
        memcpy(st->bb[VS_OURS].contents, st->bb[VS_BASE].contents,
               (size_t)m * 4u);
        int ni = (int)n, mi = (int)m;
        vvlogf((float *)st->blog_a.contents,
               (const float *)st->ba[VS_BASE].contents, &ni);
        vvlogf((float *)st->blog_b.contents,
               (const float *)st->bb[VS_BASE].contents, &mi);

        if (!ref_sinkhorn_dense_f64(
                n, m, (const float *)st->bc[VS_BASE].contents,
                (const float *)st->ba[VS_BASE].contents,
                (const float *)st->bb[VS_BASE].contents, OTVS_DENSE_EPS,
                OTVS_SK_ITERS, st->ref_f, st->ref_g)) {
            snprintf(message, message_size,
                     "out of memory computing dense Sinkhorn reference");
            otvs_release(st);
            return BM_ERR_MEMORY;
        }

        build_mpsg_sinkhorn(st, 0);
        add_cand(st, OC_MPSG_L1, "mpsg.L1");
        add_cand(st, OC_MPSG_L0, "mpsg.L0");
        if (st->ex_l1) add_cand(st, OC_MPSG_EX_L1, "mpsg.exL1");
        if (st->ex_l0) add_cand(st, OC_MPSG_EX_L0, "mpsg.exL0");
        add_cand(st, OC_ACC_GCD, "acc.vforce+gcd");

        pair->bytes = 2.0 * (double)OTVS_SK_ITERS * (double)n * (double)m * 4.0;
        pair->flops = 12.0 * (double)OTVS_SK_ITERS * (double)n * (double)m;
        pair->calls = ((uint64_t)n * m >= 16000000ull) ? 1u : 4u;
    } else if (kind == OTVS_HETERO_SLICED_W2) {
        for (int s = 0; s < 2; s++) {
            st->bx[s] = alloc_shared((size_t)n * d * 4u);
            st->by[s] = alloc_shared((size_t)n * d * 4u);
            st->bth[s] = alloc_shared((size_t)L * d * 4u);
            st->bpr[s] = alloc_shared((size_t)L * 4u);
            st->bdist[s] = alloc_shared(16u);
            if (!st->bx[s] || !st->by[s] || !st->bth[s] || !st->bpr[s] ||
                !st->bdist[s]) {
                snprintf(message, message_size,
                         "failed to allocate Metal buffers for %s",
                         request->name);
                otvs_release(st);
                return BM_ERR_MEMORY;
            }
        }
        st->ref_proj = (double *)malloc((size_t)L * sizeof(double));
        st->acc_u = (float *)malloc((size_t)L * n * 4u);
        st->acc_v = (float *)malloc((size_t)L * n * 4u);
        if (!st->ref_proj || !st->acc_u || !st->acc_v) {
            snprintf(message, message_size,
                     "out of memory allocating Sliced W2 buffers for %s",
                     request->name);
            otvs_release(st);
            return BM_ERR_MEMORY;
        }
        gen_cloud_f32((float *)st->bx[VS_BASE].contents, n, d, 0x116D01ull,
                      0.0f);
        gen_cloud_f32((float *)st->by[VS_BASE].contents, n, d, 0x116D02ull,
                      0.35f);
        gen_theta_f32((float *)st->bth[VS_BASE].contents, L, d, 0x116D03ull);
        memcpy(st->bx[VS_OURS].contents, st->bx[VS_BASE].contents,
               (size_t)n * d * 4u);
        memcpy(st->by[VS_OURS].contents, st->by[VS_BASE].contents,
               (size_t)n * d * 4u);
        memcpy(st->bth[VS_OURS].contents, st->bth[VS_BASE].contents,
               (size_t)L * d * 4u);

        if (!ref_sliced_w2_f64(n, d, L, (const float *)st->bx[VS_BASE].contents,
                               (const float *)st->by[VS_BASE].contents,
                               (const float *)st->bth[VS_BASE].contents,
                               st->ref_proj, &st->ref_sw_dist)) {
            snprintf(message, message_size,
                     "out of memory computing Sliced W2 reference");
            otvs_release(st);
            return BM_ERR_MEMORY;
        }

        build_mpsg_sliced_w2(st);
        add_cand(st, OC_MPSG_L1, "mpsg.L1");
        add_cand(st, OC_MPSG_L0, "mpsg.L0");
        if (st->ex_l1) add_cand(st, OC_MPSG_EX_L1, "mpsg.exL1");
        if (st->ex_l0) add_cand(st, OC_MPSG_EX_L0, "mpsg.exL0");
        add_cand(st, OC_ACC_GCD, "acc.sgemm+vsort");

        pair->bytes = (2.0 * (double)n * (double)d + (double)L * (double)d +
                       2.0 * (double)L * (double)n) *
                      4.0;
        pair->flops = 4.0 * (double)n * (double)d * (double)L +
                      2.0 * (double)L * (double)n * log2((double)n);
        pair->calls = (n >= 131072u) ? 1u : 2u;
    } else if (kind == OTVS_GPU_AUCTION) {
        for (int s = 0; s < 2; s++) {
            st->bc[s] = alloc_shared((size_t)n * n * 4u);
            st->basg[s] = alloc_shared((size_t)n * 4u);
            if (!st->bc[s] || !st->basg[s]) {
                snprintf(message, message_size,
                         "failed to allocate Metal buffers for %s",
                         request->name);
                otvs_release(st);
                return BM_ERR_MEMORY;
            }
        }
        st->auc_cred = (float *)malloc((size_t)n * n * 4u);
        st->auc_cmin = (float *)malloc((size_t)n * 4u);
        st->auc_price = (float *)malloc((size_t)n * 4u);
        st->auc_col_owner = (uint32_t *)malloc((size_t)n * 4u);
        st->auc_active0 = (uint32_t *)malloc((size_t)n * 4u);
        st->auc_active1 = (uint32_t *)malloc((size_t)n * 4u);
        st->auc_row_j = (uint32_t *)malloc((size_t)n * 4u);
        st->auc_row_bid = (float *)malloc((size_t)n * 4u);
        st->auc_col_win = (uint32_t *)malloc((size_t)n * 4u);
        st->auc_col_max = (float *)malloc((size_t)n * 4u);
        if (!st->auc_cred || !st->auc_cmin || !st->auc_price ||
            !st->auc_col_owner || !st->auc_active0 || !st->auc_active1 ||
            !st->auc_row_j || !st->auc_row_bid || !st->auc_col_win ||
            !st->auc_col_max || !hungarian_ws_alloc(&st->hws, n)) {
            snprintf(message, message_size,
                     "out of memory allocating Auction buffers for %s",
                     request->name);
            otvs_release(st);
            return BM_ERR_MEMORY;
        }
        gen_dense_cost_f32((float *)st->bc[VS_BASE].contents, n, n,
                           0x116E01ull);
        memcpy(st->bc[VS_OURS].contents, st->bc[VS_BASE].contents,
               (size_t)n * n * 4u);

        // Exact O(N^3) pure-double Kuhn-Munkres Hungarian reference!
        st->ref_auc_opt = run_hungarian_f64(
            n, (const float *)st->bc[VS_BASE].contents, &st->hws, NULL);

        add_cand(st, OC_GCD_10C, "gcd.auction.10c");
        if (n <= 1024u) {
            add_cand(st, OC_CPU_HUNGARIAN, "cpu.hungarian.1t");
        }

        pair->bytes = (double)n * (double)n * 4.0;
        pair->flops = 2.0 * (double)n * (double)n * log2((double)n + 2.0);
        pair->calls = (n >= 1024u) ? 1u : 4u;
    }

    // Pick fastest Apple/GCD baseline candidate via short timed trial.
    rc = pick_fastest_base(st, pair, message, message_size);
    if (rc != BM_OK) {
        otvs_release(st);
        return rc;
    }

    // Run both sides once and verify 100% of elements (applying --corrupt if requested).
    rc = run_base_cand(st, st->cands[st->base_idx], st->base_use_event);
    if (rc != BM_OK) {
        snprintf(message, message_size, "baseline run failed for %s (rc=%d)",
                 request->name, rc);
        otvs_release(st);
        return rc;
    }
    rc = run_ours(st);
    if (rc != BM_OK) {
        snprintf(message, message_size, "baremetal run failed for %s (rc=%d)",
                 request->name, rc);
        otvs_release(st);
        return rc;
    }
    pair->check_pass[VS_BASE] =
        verify_side(st, VS_BASE, pair->check[VS_BASE], sizeof pair->check[0]);
    pair->check_pass[VS_OURS] =
        verify_side(st, VS_OURS, pair->check[VS_OURS], sizeof pair->check[1]);

    pair->state = st;
    pair->sample = otvs_sample;
    pair->release = otvs_release;
    return BM_OK;
}
