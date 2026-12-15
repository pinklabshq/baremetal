// SPDX-License-Identifier: Apache-2.0
#define ACCELERATE_NEW_LAPACK
#import <Accelerate/Accelerate.h>
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <MetalPerformanceShaders/MetalPerformanceShaders.h>
#import <MetalPerformanceShadersGraph/MetalPerformanceShadersGraph.h>

#include <arm_neon.h>
#include <dispatch/dispatch.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "vs.h"

#include <baremetal/cluster.h>
#include <baremetal/status.h>
#include <baremetal/timing.h>

#define CVS_CPU_THREADS 10u
#define CVS_FIT_ITERS 10u
#define CVS_GMM_REG 1e-5
#define CVS_LR_LAMBDA 0.05
#define CVS_LR_BIAS 0.15
#define CVS_TRIAL_SAMPLES 5
#define CVS_TRIAL_WARM_NS 12000000ull
#define CVS_SPIN_TIMEOUT_NS 30000000000ull
#define CVS_MAX_CANDS 8

typedef enum cvs_kind {
    CVS_GPU_KM_ASSIGN_F32 = 0,
    CVS_HETERO_KM_FIT_F32 = 1,
    CVS_CPU_KM_ASSIGN_F64 = 2,
    CVS_GPU_GMM_EM_F32 = 3,
    CVS_HETERO_GMM_EM_F32 = 4,
    CVS_GPU_LOGREG_F32 = 5,
} cvs_kind;

typedef enum cvs_cand_type {
    CC_MPSG_L1 = 0,
    CC_MPSG_L0 = 1,
    CC_MPSG_EX_L1 = 2,
    CC_MPSG_EX_L0 = 3,
    CC_ACC_CHUNK = 4,
    CC_ACC_FULL = 5,
    CC_ACC_CBLAS = 6,
    CC_ACC_SGEMV = 7,
    CC_ACC_GCD = 8,
} cvs_cand_type;

static id<MTLDevice> g_cvs_dev;
static id<MTLCommandQueue> g_cvs_q;
static id<MTLSharedEvent> g_cvs_ev;
static uint64_t g_cvs_sig;

static bm_status cvs_open_metal(char *message, size_t message_size)
{
    if (g_cvs_dev != nil) {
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
    g_cvs_dev = dev;
    g_cvs_q = q;
    g_cvs_ev = ev;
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
    if (u1 < 1e-12) {
        u1 = 1e-12;
    }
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

static int is_gpu_cand(cvs_cand_type ct)
{
    return ct == CC_MPSG_L1 || ct == CC_MPSG_L0 || ct == CC_MPSG_EX_L1 ||
           ct == CC_MPSG_EX_L0;
}

static bm_status wait_mps_cb(MPSCommandBuffer *mcb, int use_event)
{
    if (use_event) {
        uint64_t sig = ++g_cvs_sig;
        [mcb encodeSignalEvent:g_cvs_ev value:sig];
        [mcb commit];
        uint64_t t0 = bm_cpu_now_ns();
        while (g_cvs_ev.signaledValue < sig) {
            if (bm_cpu_now_ns() - t0 > CVS_SPIN_TIMEOUT_NS) {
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

static id<MTLBuffer> alloc_shared_buf(size_t bytes)
{
    size_t sz = bytes > 0u ? bytes : 16u;
    return [g_cvs_dev newBufferWithLength:sz
                                  options:MTLResourceStorageModeShared];
}

// ---------------------------------------------------------------------------
// Deterministic Clustered / Logistic Data Generators (Well-Separated)
// ---------------------------------------------------------------------------

static void gen_clustered_f32(uint32_t n, uint32_t k, uint32_t d, uint64_t seed,
                              float *x, float *c_init)
{
    uint64_t s = seed | 1ull;
    float *centers = (float *)malloc((size_t)k * d * sizeof(float));
    for (uint32_t j = 0u; j < k; j++) {
        for (uint32_t q = 0u; q < d; q++) {
            float v = (float)(3.0 * rng_normal(&s));
            centers[(size_t)j * d + q] = v;
            c_init[(size_t)j * d + q] = v + (float)(0.25 * rng_normal(&s));
        }
    }
    const size_t nblk = (n >= 1024u) ? CVS_CPU_THREADS : 1u;
    dispatch_apply(
        nblk, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
        ^(size_t blk) {
            uint32_t lo = (uint32_t)(((uint64_t)blk * n) / nblk);
            uint32_t hi = (uint32_t)(((uint64_t)(blk + 1u) * n) / nblk);
            uint64_t ls =
                seed ^ ((uint64_t)(blk + 1u) * 0xD6E8FEB86659FD93ull);
            for (uint32_t i = lo; i < hi; i++) {
                // Guarantee every cluster gets near-equal population (0 empty).
                uint32_t cls = i % k;
                const float *cc = centers + (size_t)cls * d;
                float *xi = x + (size_t)i * d;
                for (uint32_t q = 0u; q < d; q++) {
                    xi[q] = cc[q] + (float)(0.35 * rng_normal(&ls));
                }
            }
        });
    free(centers);
}

static void gen_clustered_f64(uint32_t n, uint32_t k, uint32_t d, uint64_t seed,
                              double *x, double *c_init)
{
    uint64_t s = seed | 1ull;
    double *centers = (double *)malloc((size_t)k * d * sizeof(double));
    for (uint32_t j = 0u; j < k; j++) {
        for (uint32_t q = 0u; q < d; q++) {
            double v = 3.0 * rng_normal(&s);
            centers[(size_t)j * d + q] = v;
            c_init[(size_t)j * d + q] = v + 0.25 * rng_normal(&s);
        }
    }
    const size_t nblk = (n >= 1024u) ? CVS_CPU_THREADS : 1u;
    dispatch_apply(
        nblk, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
        ^(size_t blk) {
            uint32_t lo = (uint32_t)(((uint64_t)blk * n) / nblk);
            uint32_t hi = (uint32_t)(((uint64_t)(blk + 1u) * n) / nblk);
            uint64_t ls =
                seed ^ ((uint64_t)(blk + 1u) * 0xD6E8FEB86659FD93ull);
            for (uint32_t i = lo; i < hi; i++) {
                uint32_t cls = i % k;
                const double *cc = centers + (size_t)cls * d;
                double *xi = x + (size_t)i * d;
                for (uint32_t q = 0u; q < d; q++) {
                    xi[q] = cc[q] + 0.35 * rng_normal(&ls);
                }
            }
        });
    free(centers);
}

static void gen_logreg_f32(uint32_t n, uint32_t d, uint64_t seed, float *x,
                           float *y, float *w)
{
    uint64_t s = seed | 1ull;
    float *wtrue = (float *)malloc((size_t)d * sizeof(float));
    const float inv_sq = 1.0f / sqrtf((float)d);
    for (uint32_t q = 0u; q < d; q++) {
        wtrue[q] = (float)(rng_normal(&s)) * inv_sq;
        w[q] = (float)(0.5 * rng_normal(&s)) * inv_sq;
    }
    const size_t nblk = (n >= 1024u) ? CVS_CPU_THREADS : 1u;
    dispatch_apply(
        nblk, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
        ^(size_t blk) {
            uint32_t lo = (uint32_t)(((uint64_t)blk * n) / nblk);
            uint32_t hi = (uint32_t)(((uint64_t)(blk + 1u) * n) / nblk);
            uint64_t ls =
                seed ^ ((uint64_t)(blk + 1u) * 0x9E3779B97F4A7C15ull);
            for (uint32_t i = lo; i < hi; i++) {
                float *xi = x + (size_t)i * d;
                double z = 0.0;
                for (uint32_t q = 0u; q < d; q++) {
                    float v = (float)(0.7 * rng_normal(&ls));
                    xi[q] = v;
                    z += (double)v * (double)wtrue[q];
                }
                y[i] = (z >= 0.0) ? 1.0f : 0.0f;
            }
        });
    free(wtrue);
}

// ---------------------------------------------------------------------------
// 10-Core Independent Pure-Double References (100% of Elements Verified!)
// ---------------------------------------------------------------------------

static void ref_km_assign_f32_to_d(uint32_t n, uint32_t k, uint32_t d,
                                   const float *x, const float *c,
                                   uint32_t *labels, double *min_dist)
{
    double *cd = (double *)malloc((size_t)k * d * sizeof(double));
    for (size_t i = 0u; i < (size_t)k * d; i++) {
        cd[i] = (double)c[i];
    }
    const size_t nblk = (n >= 256u) ? CVS_CPU_THREADS : 1u;
    dispatch_apply(
        nblk, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
        ^(size_t blk) {
            uint32_t lo = (uint32_t)(((uint64_t)blk * n) / nblk);
            uint32_t hi = (uint32_t)(((uint64_t)(blk + 1u) * n) / nblk);
            double *row = (double *)malloc((size_t)d * sizeof(double));
            for (uint32_t i = lo; i < hi; i++) {
                const float *xi = x + (size_t)i * d;
                for (uint32_t q = 0u; q < d; q++) {
                    row[q] = (double)xi[q];
                }
                double bd = INFINITY;
                uint32_t bk = 0u;
                for (uint32_t j = 0u; j < k; j++) {
                    const double *cj = cd + (size_t)j * d;
                    float64x2_t a0 = vdupq_n_f64(0.0);
                    float64x2_t a1 = vdupq_n_f64(0.0);
                    uint32_t q = 0u;
                    for (; q + 4u <= d; q += 4u) {
                        float64x2_t df0 =
                            vsubq_f64(vld1q_f64(row + q), vld1q_f64(cj + q));
                        float64x2_t df1 = vsubq_f64(vld1q_f64(row + q + 2u),
                                                    vld1q_f64(cj + q + 2u));
                        a0 = vfmaq_f64(a0, df0, df0);
                        a1 = vfmaq_f64(a1, df1, df1);
                    }
                    double dist = vaddvq_f64(vaddq_f64(a0, a1));
                    for (; q < d; q++) {
                        double df = row[q] - cj[q];
                        dist += df * df;
                    }
                    if (dist < bd) {
                        bd = dist;
                        bk = j;
                    }
                }
                labels[i] = bk;
                if (min_dist != NULL) {
                    min_dist[i] = bd;
                }
            }
            free(row);
        });
    free(cd);
}

static void ref_km_assign_f64(uint32_t n, uint32_t k, uint32_t d,
                              const double *x, const double *c,
                              uint32_t *labels, double *min_dist)
{
    const size_t nblk = (n >= 256u) ? CVS_CPU_THREADS : 1u;
    dispatch_apply(
        nblk, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
        ^(size_t blk) {
            uint32_t lo = (uint32_t)(((uint64_t)blk * n) / nblk);
            uint32_t hi = (uint32_t)(((uint64_t)(blk + 1u) * n) / nblk);
            for (uint32_t i = lo; i < hi; i++) {
                const double *xi = x + (size_t)i * d;
                double bd = INFINITY;
                uint32_t bk = 0u;
                for (uint32_t j = 0u; j < k; j++) {
                    const double *cj = c + (size_t)j * d;
                    float64x2_t a0 = vdupq_n_f64(0.0);
                    float64x2_t a1 = vdupq_n_f64(0.0);
                    uint32_t q = 0u;
                    for (; q + 4u <= d; q += 4u) {
                        float64x2_t df0 =
                            vsubq_f64(vld1q_f64(xi + q), vld1q_f64(cj + q));
                        float64x2_t df1 = vsubq_f64(vld1q_f64(xi + q + 2u),
                                                    vld1q_f64(cj + q + 2u));
                        a0 = vfmaq_f64(a0, df0, df0);
                        a1 = vfmaq_f64(a1, df1, df1);
                    }
                    double dist = vaddvq_f64(vaddq_f64(a0, a1));
                    for (; q < d; q++) {
                        double df = xi[q] - cj[q];
                        dist += df * df;
                    }
                    if (dist < bd) {
                        bd = dist;
                        bk = j;
                    }
                }
                labels[i] = bk;
                min_dist[i] = bd;
            }
        });
}

static void ref_km_fit_f32_to_d(uint32_t n, uint32_t k, uint32_t d,
                                const float *x, const float *c_init,
                                uint32_t iters, double *c_out, uint32_t *labels)
{
    for (size_t i = 0u; i < (size_t)k * d; i++) {
        c_out[i] = (double)c_init[i];
    }
    double *sums = (double *)malloc((size_t)k * d * sizeof(double));
    uint64_t *cnts = (uint64_t *)malloc((size_t)k * sizeof(uint64_t));
    double *xd = (double *)malloc((size_t)n * d * sizeof(double));
    for (size_t i = 0u; i < (size_t)n * d; i++) {
        xd[i] = (double)x[i];
    }
    double *md = (double *)malloc((size_t)n * sizeof(double));
    const size_t nblk = (n >= 512u) ? CVS_CPU_THREADS : 1u;
    double *t_sums =
        (double *)malloc(nblk * (size_t)k * d * sizeof(double));
    uint64_t *t_cnts =
        (uint64_t *)malloc(nblk * (size_t)k * sizeof(uint64_t));

    for (uint32_t it = 0u; it < iters; it++) {
        ref_km_assign_f64(n, k, d, xd, c_out, labels, md);
        dispatch_apply(
            nblk, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
            ^(size_t blk) {
                uint32_t lo = (uint32_t)(((uint64_t)blk * n) / nblk);
                uint32_t hi = (uint32_t)(((uint64_t)(blk + 1u) * n) / nblk);
                double *ls = t_sums + blk * (size_t)k * d;
                uint64_t *lc = t_cnts + blk * (size_t)k;
                memset(ls, 0, (size_t)k * d * sizeof(double));
                memset(lc, 0, (size_t)k * sizeof(uint64_t));
                for (uint32_t i = lo; i < hi; i++) {
                    uint32_t lbl = labels[i];
                    lc[lbl]++;
                    const double *xi = xd + (size_t)i * d;
                    double *dst = ls + (size_t)lbl * d;
                    for (uint32_t q = 0u; q < d; q++) {
                        dst[q] += xi[q];
                    }
                }
            });
        memset(sums, 0, (size_t)k * d * sizeof(double));
        memset(cnts, 0, (size_t)k * sizeof(uint64_t));
        for (size_t blk = 0u; blk < nblk; blk++) {
            const double *ls = t_sums + blk * (size_t)k * d;
            const uint64_t *lc = t_cnts + blk * (size_t)k;
            for (uint32_t j = 0u; j < k; j++) {
                cnts[j] += lc[j];
            }
            for (size_t i = 0u; i < (size_t)k * d; i++) {
                sums[i] += ls[i];
            }
        }
        for (uint32_t j = 0u; j < k; j++) {
            if (cnts[j] > 0u) {
                double inv = 1.0 / (double)cnts[j];
                for (uint32_t q = 0u; q < d; q++) {
                    c_out[(size_t)j * d + q] = sums[(size_t)j * d + q] * inv;
                }
            }
        }
    }
    ref_km_assign_f64(n, k, d, xd, c_out, labels, md);

    free(t_sums);
    free(t_cnts);
    free(md);
    free(xd);
    free(sums);
    free(cnts);
}

static double ref_gmm_step_f32_to_d(uint32_t n, uint32_t k, uint32_t d,
                                    const float *x, const float *wi,
                                    const float *mi, const float *vi,
                                    double reg_covar, double *wo, double *mo,
                                    double *vo)
{
    const double log2pi = 1.83787706640934548356065947281123528;
    double *lw = (double *)malloc((size_t)k * sizeof(double));
    double *iv = (double *)malloc((size_t)k * d * sizeof(double));
    double *md = (double *)malloc((size_t)k * d * sizeof(double));
    double *ck = (double *)malloc((size_t)k * sizeof(double));
    for (uint32_t c = 0u; c < k; c++) {
        lw[c] = log((double)wi[c] > 1e-300 ? (double)wi[c] : 1e-300);
        double ld = 0.0;
        for (uint32_t q = 0u; q < d; q++) {
            double v = (double)vi[(size_t)c * d + q];
            if (v < reg_covar) {
                v = reg_covar;
            }
            iv[(size_t)c * d + q] = 1.0 / v;
            md[(size_t)c * d + q] = (double)mi[(size_t)c * d + q];
            ld += log2pi + log(v);
        }
        ck[c] = lw[c] - 0.5 * ld;
    }

    const size_t nblk = (n >= 256u) ? CVS_CPU_THREADS : 1u;
    double *t_ll = (double *)calloc(nblk, sizeof(double));
    double *t_nk = (double *)calloc(nblk * (size_t)k, sizeof(double));
    double *t_s1 = (double *)calloc(nblk * (size_t)k * d, sizeof(double));
    double *t_s2 = (double *)calloc(nblk * (size_t)k * d, sizeof(double));

    dispatch_apply(
        nblk, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
        ^(size_t blk) {
            uint32_t lo = (uint32_t)(((uint64_t)blk * n) / nblk);
            uint32_t hi = (uint32_t)(((uint64_t)(blk + 1u) * n) / nblk);
            double *lp = (double *)malloc((size_t)k * sizeof(double));
            double *row = (double *)malloc((size_t)d * sizeof(double));
            double *lnk = t_nk + blk * (size_t)k;
            double *ls1 = t_s1 + blk * (size_t)k * d;
            double *ls2 = t_s2 + blk * (size_t)k * d;
            double ll_acc = 0.0;
            for (uint32_t i = lo; i < hi; i++) {
                const float *xi = x + (size_t)i * d;
                for (uint32_t q = 0u; q < d; q++) {
                    row[q] = (double)xi[q];
                }
                double mx = -INFINITY;
                for (uint32_t c = 0u; c < k; c++) {
                    const double *mc = md + (size_t)c * d;
                    const double *ivc = iv + (size_t)c * d;
                    float64x2_t a0 = vdupq_n_f64(0.0);
                    float64x2_t a1 = vdupq_n_f64(0.0);
                    uint32_t q = 0u;
                    for (; q + 4u <= d; q += 4u) {
                        float64x2_t d0 =
                            vsubq_f64(vld1q_f64(row + q), vld1q_f64(mc + q));
                        float64x2_t d1 = vsubq_f64(vld1q_f64(row + q + 2u),
                                                   vld1q_f64(mc + q + 2u));
                        a0 = vfmaq_f64(a0, vmulq_f64(d0, d0),
                                       vld1q_f64(ivc + q));
                        a1 = vfmaq_f64(a1, vmulq_f64(d1, d1),
                                       vld1q_f64(ivc + q + 2u));
                    }
                    double qd = vaddvq_f64(vaddq_f64(a0, a1));
                    for (; q < d; q++) {
                        double df = row[q] - mc[q];
                        qd += df * df * ivc[q];
                    }
                    double v = ck[c] - 0.5 * qd;
                    lp[c] = v;
                    if (v > mx) {
                        mx = v;
                    }
                }
                double se = 0.0;
                for (uint32_t c = 0u; c < k; c++) {
                    lp[c] = exp(lp[c] - mx);
                    se += lp[c];
                }
                ll_acc += mx + log(se);
                double inv_se = 1.0 / se;
                for (uint32_t c = 0u; c < k; c++) {
                    double r = lp[c] * inv_se;
                    if (r < 1e-18) {
                        continue;
                    }
                    lnk[c] += r;
                    const double *mc = md + (size_t)c * d;
                    double *d1 = ls1 + (size_t)c * d;
                    double *d2 = ls2 + (size_t)c * d;
                    float64x2_t rv = vdupq_n_f64(r);
                    uint32_t q = 0u;
                    for (; q + 2u <= d; q += 2u) {
                        float64x2_t xv = vld1q_f64(row + q);
                        float64x2_t df = vsubq_f64(xv, vld1q_f64(mc + q));
                        vst1q_f64(d1 + q,
                                  vfmaq_f64(vld1q_f64(d1 + q), rv, xv));
                        vst1q_f64(
                            d2 + q,
                            vfmaq_f64(vld1q_f64(d2 + q), rv, vmulq_f64(df, df)));
                    }
                    for (; q < d; q++) {
                        double df = row[q] - mc[q];
                        d1[q] += r * row[q];
                        d2[q] += r * df * df;
                    }
                }
            }
            t_ll[blk] = ll_acc;
            free(lp);
            free(row);
        });

    double ll = 0.0;
    double *nk = (double *)calloc((size_t)k, sizeof(double));
    double *s1 = (double *)calloc((size_t)k * d, sizeof(double));
    double *s2 = (double *)calloc((size_t)k * d, sizeof(double));
    for (size_t blk = 0u; blk < nblk; blk++) {
        ll += t_ll[blk];
        for (uint32_t c = 0u; c < k; c++) {
            nk[c] += t_nk[blk * (size_t)k + c];
        }
        for (size_t i = 0u; i < (size_t)k * d; i++) {
            s1[i] += t_s1[blk * (size_t)k * d + i];
            s2[i] += t_s2[blk * (size_t)k * d + i];
        }
    }
    double ws = 0.0;
    for (uint32_t c = 0u; c < k; c++) {
        double nkc = nk[c];
        double wc = nkc > 1e-12 ? (nkc / (double)n) : 1e-12;
        wo[c] = wc;
        ws += wc;
        for (uint32_t q = 0u; q < d; q++) {
            size_t idx = (size_t)c * d + q;
            if (nkc > 1e-12) {
                double nm = s1[idx] / nkc;
                double dm = nm - md[idx];
                double nv = s2[idx] / nkc - dm * dm;
                if (nv < reg_covar) {
                    nv = reg_covar;
                }
                mo[idx] = nm;
                vo[idx] = nv;
            } else {
                mo[idx] = md[idx];
                vo[idx] = reg_covar;
            }
        }
    }
    for (uint32_t c = 0u; c < k; c++) {
        wo[c] /= ws;
    }

    free(lw);
    free(iv);
    free(md);
    free(ck);
    free(t_ll);
    free(t_nk);
    free(t_s1);
    free(t_s2);
    free(nk);
    free(s1);
    free(s2);
    return ll;
}

static double ref_logreg_f32_to_d(uint32_t n, uint32_t d, const float *x,
                                  const float *y, const float *w, double b,
                                  double lambda, double *gw, double *gb_out)
{
    double *wd = (double *)malloc((size_t)d * sizeof(double));
    for (uint32_t q = 0u; q < d; q++) {
        wd[q] = (double)w[q];
    }
    const size_t nblk = (n >= 512u) ? CVS_CPU_THREADS : 1u;
    double *t_loss = (double *)calloc(nblk, sizeof(double));
    double *t_gb = (double *)calloc(nblk, sizeof(double));
    double *t_gw = (double *)calloc(nblk * (size_t)d, sizeof(double));
    dispatch_apply(
        nblk, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
        ^(size_t blk) {
            uint32_t lo = (uint32_t)(((uint64_t)blk * n) / nblk);
            uint32_t hi = (uint32_t)(((uint64_t)(blk + 1u) * n) / nblk);
            double *lgw = t_gw + blk * (size_t)d;
            double ls = 0.0, gbs = 0.0;
            for (uint32_t i = lo; i < hi; i++) {
                const float *xi = x + (size_t)i * d;
                double z = b;
                for (uint32_t q = 0u; q < d; q++) {
                    z += (double)xi[q] * wd[q];
                }
                double yi = (double)y[i];
                double li, ri;
                if (z >= 0.0) {
                    double e = exp(-z);
                    li = z * (1.0 - yi) + log1p(e);
                    ri = (1.0 / (1.0 + e)) - yi;
                } else {
                    double e = exp(z);
                    li = -yi * z + log1p(e);
                    ri = (e / (1.0 + e)) - yi;
                }
                ls += li;
                gbs += ri;
                for (uint32_t q = 0u; q < d; q++) {
                    lgw[q] += ri * (double)xi[q];
                }
            }
            t_loss[blk] = ls;
            t_gb[blk] = gbs;
        });

    double ls = 0.0, gbs = 0.0, wn2 = 0.0;
    memset(gw, 0, (size_t)d * sizeof(double));
    for (size_t blk = 0u; blk < nblk; blk++) {
        ls += t_loss[blk];
        gbs += t_gb[blk];
        for (uint32_t q = 0u; q < d; q++) {
            gw[q] += t_gw[blk * (size_t)d + q];
        }
    }
    for (uint32_t q = 0u; q < d; q++) {
        wn2 += wd[q] * wd[q];
        gw[q] = gw[q] / (double)n + lambda * wd[q];
    }
    *gb_out = gbs / (double)n;
    free(wd);
    free(t_loss);
    free(t_gb);
    free(t_gw);
    return ls / (double)n + 0.5 * lambda * wn2;
}

// ---------------------------------------------------------------------------
// Benchmark State, MPSGraph Builders (L1/L0/exL1/exL0), & Accelerate Runners
// ---------------------------------------------------------------------------

typedef struct cvs_state {
    cvs_kind kind;
    uint32_t n;
    uint32_t k;
    uint32_t d;
    int corrupt;
    uint32_t calls;

    bm_gpu_cluster *ctx;

    // Separate per-side Metal buffers (VS_BASE = 0, VS_OURS = 1).
    id<MTLBuffer> bx[2];
    id<MTLBuffer> bci[2];
    id<MTLBuffer> bco[2];
    id<MTLBuffer> bl[2];
    id<MTLBuffer> bwi[2];
    id<MTLBuffer> bmi[2];
    id<MTLBuffer> bvi[2];
    id<MTLBuffer> bwo[2];
    id<MTLBuffer> bmo[2];
    id<MTLBuffer> bvo[2];
    id<MTLBuffer> by[2];
    id<MTLBuffer> bw[2];
    id<MTLBuffer> bgw[2];
    id<MTLBuffer> bsc[2];

    // FP64 CPU arrays (VS_BASE = 0, VS_OURS = 1).
    double *xd[2];
    double *cd[2];
    uint32_t *lbl64[2];
    double *md64[2];

    // Pure-double ground-truth references (100% of elements).
    uint32_t *ref_lbl;
    double *ref_md;
    double *ref_c;
    double *ref_w;
    double *ref_m;
    double *ref_v;
    double ref_ll;
    double *ref_gw;
    double ref_gb;
    double ref_loss;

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

    // Pre-allocated Accelerate scratch buffers (strictly outside timing!).
    uint32_t acc_chunk_b;
    int acc_full_ok;
    float *acc_dist_f32;
    float *acc_full_dist_f32;
    float *acc_xn2_f32;
    float *acc_cn2_f32;
    float *acc_cur_c_f32;
    double *acc_t_sums;
    uint64_t *acc_t_cnts;

    double *acc_dist_f64;
    double *acc_full_dist_f64;
    double *acc_xn2_f64;
    double *acc_cn2_f64;

    float *acc_x2_f32;
    float *acc_inv_v;
    float *acc_mu_iv;
    float *acc_ck;
    float *acc_gmm_lp;
    float *acc_gmm_s1;
    float *acc_gmm_s2;
    double *acc_gmm_nk;
    double *acc_gmm_ds1;
    double *acc_gmm_ds2;

    float *acc_z;
    float *acc_r;
    float *acc_tmp;
    float *acc_t_gw;
    double *acc_t_l;
    double *acc_t_gb;

    // Candidate registry.
    cvs_cand_type cands[CVS_MAX_CANDS];
    const char *cand_names[CVS_MAX_CANDS];
    int cand_count;
    int base_idx;
    int base_use_event;
} cvs_state;

static void cvs_release(void *vp)
{
    cvs_state *st = (cvs_state *)vp;
    if (st == NULL) {
        return;
    }
    bm_gpu_cluster_free(st->ctx);
    for (int s = 0; s < 2; s++) {
        st->bx[s] = nil;
        st->bci[s] = nil;
        st->bco[s] = nil;
        st->bl[s] = nil;
        st->bwi[s] = nil;
        st->bmi[s] = nil;
        st->bvi[s] = nil;
        st->bwo[s] = nil;
        st->bmo[s] = nil;
        st->bvo[s] = nil;
        st->by[s] = nil;
        st->bw[s] = nil;
        st->bgw[s] = nil;
        st->bsc[s] = nil;
        free(st->xd[s]);
        free(st->cd[s]);
        free(st->lbl64[s]);
        free(st->md64[s]);
    }
    free(st->ref_lbl);
    free(st->ref_md);
    free(st->ref_c);
    free(st->ref_w);
    free(st->ref_m);
    free(st->ref_v);
    free(st->ref_gw);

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

    free(st->acc_dist_f32);
    free(st->acc_full_dist_f32);
    free(st->acc_xn2_f32);
    free(st->acc_cn2_f32);
    free(st->acc_cur_c_f32);
    free(st->acc_t_sums);
    free(st->acc_t_cnts);
    free(st->acc_dist_f64);
    free(st->acc_full_dist_f64);
    free(st->acc_xn2_f64);
    free(st->acc_cn2_f64);
    free(st->acc_x2_f32);
    free(st->acc_inv_v);
    free(st->acc_mu_iv);
    free(st->acc_ck);
    free(st->acc_gmm_lp);
    free(st->acc_gmm_s1);
    free(st->acc_gmm_s2);
    free(st->acc_gmm_nk);
    free(st->acc_gmm_ds1);
    free(st->acc_gmm_ds2);
    free(st->acc_z);
    free(st->acc_r);
    free(st->acc_tmp);
    free(st->acc_t_gw);
    free(st->acc_t_l);
    free(st->acc_t_gb);
    free(st);
}

// Helper: compile L1/L0 executables and explicitly map both feedTensors and
// targetTensors to avoid compileWithDevice: tensor reordering traps.
static void compile_mpsg_variants(
    cvs_state *st, MPSGraph *g,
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

    MPSGraphDevice *gdev = [MPSGraphDevice deviceWithMTLDevice:g_cvs_dev];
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
                MPSGraphTensorData *d = feed_datas[ft];
                if (d == nil) {
                    ok = 0;
                    break;
                }
                [in1 addObject:d];
            }
            for (MPSGraphTensor *tt in ex1.targetTensors) {
                MPSGraphTensorData *d = result_datas[tt];
                if (d == nil) {
                    ok = 0;
                    break;
                }
                [out1 addObject:d];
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
                MPSGraphTensorData *d = feed_datas[ft];
                if (d == nil) {
                    ok = 0;
                    break;
                }
                [in0 addObject:d];
            }
            for (MPSGraphTensor *tt in ex0.targetTensors) {
                MPSGraphTensorData *d = result_datas[tt];
                if (d == nil) {
                    ok = 0;
                    break;
                }
                [out0 addObject:d];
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

static void build_mpsg_kmeans_assign(cvs_state *st)
{
    const uint32_t n = st->n, k = st->k, d = st->d;
    MPSGraph *g = [MPSGraph new];
    MPSShape *sx = @[ @(n), @(d) ];
    MPSShape *sc = @[ @(k), @(d) ];
    MPSShape *sl = @[ @(n), @1 ];

    MPSGraphTensor *tx =
        [g placeholderWithShape:sx dataType:MPSDataTypeFloat32 name:@"x"];
    MPSGraphTensor *tc =
        [g placeholderWithShape:sc dataType:MPSDataTypeFloat32 name:@"c"];
    MPSGraphTensor *tct =
        [g transposeTensor:tc dimension:0 withDimension:1 name:nil];
    MPSGraphTensor *tmm = [g matrixMultiplicationWithPrimaryTensor:tx
                                                   secondaryTensor:tct
                                                              name:nil];
    // Notice ||x||^2 is constant across k for argmin_k (||c_k||^2 - 2 x . c_k),
    // saving Apple an entire N*D squaring + reduction pass!
    MPSGraphTensor *tc2 = [g reshapeTensor:
        [g reductionSumWithTensor:[g squareWithTensor:tc name:nil]
                             axis:1
                             name:nil]
                                 withShape:@[ @1, @(k) ]
                                      name:nil];
    MPSGraphTensor *tm2 =
        [g constantWithScalar:-2.0 dataType:MPSDataTypeFloat32];
    MPSGraphTensor *td = [g additionWithPrimaryTensor:tc2
                                      secondaryTensor:
        [g multiplicationWithPrimaryTensor:tmm secondaryTensor:tm2 name:nil]
                                                 name:nil];
    MPSGraphTensor *targmin =
        [g reductionArgMinimumWithTensor:td axis:1 name:nil];

    MPSGraphTensorData *dx =
        [[MPSGraphTensorData alloc] initWithMTLBuffer:st->bx[VS_BASE]
                                                shape:sx
                                             dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *dc =
        [[MPSGraphTensorData alloc] initWithMTLBuffer:st->bci[VS_BASE]
                                                shape:sc
                                             dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *dl =
        [[MPSGraphTensorData alloc] initWithMTLBuffer:st->bl[VS_BASE]
                                                shape:sl
                                             dataType:MPSDataTypeInt32];
    NSDictionary *ftypes = @{
        tx : [[MPSGraphShapedType alloc] initWithShape:sx
                                              dataType:MPSDataTypeFloat32],
        tc : [[MPSGraphShapedType alloc] initWithShape:sc
                                              dataType:MPSDataTypeFloat32],
    };
    compile_mpsg_variants(st, g, ftypes, @{tx : dx, tc : dc}, @[ targmin ],
                          @{targmin : dl});
}

static void build_mpsg_kmeans_fit(cvs_state *st)
{
    const uint32_t n = st->n, k = st->k, d = st->d;
    MPSGraph *g = [MPSGraph new];
    MPSShape *sx = @[ @(n), @(d) ];
    MPSShape *sc = @[ @(k), @(d) ];
    MPSShape *sl = @[ @(n), @1 ];

    MPSGraphTensor *tx =
        [g placeholderWithShape:sx dataType:MPSDataTypeFloat32 name:@"x"];
    MPSGraphTensor *tc_cur =
        [g placeholderWithShape:sc dataType:MPSDataTypeFloat32 name:@"c"];
    MPSGraphTensor *tm2 =
        [g constantWithScalar:-2.0 dataType:MPSDataTypeFloat32];
    MPSGraphTensor *tzeros_kd =
        [g constantWithScalar:0.0 shape:sc dataType:MPSDataTypeFloat32];
    MPSGraphTensor *tzeros_k1 =
        [g constantWithScalar:0.0
                        shape:@[ @(k), @1 ]
                     dataType:MPSDataTypeFloat32];
    MPSGraphTensor *tones_n1 =
        [g constantWithScalar:1.0
                        shape:@[ @(n), @1 ]
                     dataType:MPSDataTypeFloat32];
    MPSGraphTensor *tone =
        [g constantWithScalar:1.0 dataType:MPSDataTypeFloat32];

    for (uint32_t it = 0u; it < CVS_FIT_ITERS; it++) {
        MPSGraphTensor *tct =
            [g transposeTensor:tc_cur dimension:0 withDimension:1 name:nil];
        MPSGraphTensor *tmm = [g matrixMultiplicationWithPrimaryTensor:tx
                                                       secondaryTensor:tct
                                                                  name:nil];
        MPSGraphTensor *tc2 = [g reshapeTensor:
            [g reductionSumWithTensor:[g squareWithTensor:tc_cur name:nil]
                                 axis:1
                                 name:nil]
                                     withShape:@[ @1, @(k) ]
                                          name:nil];
        MPSGraphTensor *td = [g additionWithPrimaryTensor:tc2
                                          secondaryTensor:
            [g multiplicationWithPrimaryTensor:tmm secondaryTensor:tm2 name:nil]
                                                     name:nil];
        MPSGraphTensor *tlbl =
            [g reductionArgMinimumWithTensor:td axis:1 name:nil];
        MPSGraphTensor *tsums =
            [g scatterNDWithDataTensor:tzeros_kd
                         updatesTensor:tx
                         indicesTensor:tlbl
                       batchDimensions:0
                                  mode:MPSGraphScatterModeAdd
                                  name:nil];
        MPSGraphTensor *tcnts =
            [g scatterNDWithDataTensor:tzeros_k1
                         updatesTensor:tones_n1
                         indicesTensor:tlbl
                       batchDimensions:0
                                  mode:MPSGraphScatterModeAdd
                                  name:nil];
        MPSGraphTensor *tden =
            [g maximumWithPrimaryTensor:tcnts secondaryTensor:tone name:nil];
        tc_cur = [g divisionWithPrimaryTensor:tsums
                              secondaryTensor:tden
                                         name:nil];
    }
    // Final assignment matching c_out.
    MPSGraphTensor *tct_f =
        [g transposeTensor:tc_cur dimension:0 withDimension:1 name:nil];
    MPSGraphTensor *tmm_f = [g matrixMultiplicationWithPrimaryTensor:tx
                                                     secondaryTensor:tct_f
                                                                name:nil];
    MPSGraphTensor *tc2_f = [g reshapeTensor:
        [g reductionSumWithTensor:[g squareWithTensor:tc_cur name:nil]
                             axis:1
                             name:nil]
                                   withShape:@[ @1, @(k) ]
                                        name:nil];
    MPSGraphTensor *td_f = [g additionWithPrimaryTensor:tc2_f
                                        secondaryTensor:
        [g multiplicationWithPrimaryTensor:tmm_f secondaryTensor:tm2 name:nil]
                                                   name:nil];
    MPSGraphTensor *tlbl_f =
        [g reductionArgMinimumWithTensor:td_f axis:1 name:nil];

    MPSGraphTensorData *dx =
        [[MPSGraphTensorData alloc] initWithMTLBuffer:st->bx[VS_BASE]
                                                shape:sx
                                             dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *dci =
        [[MPSGraphTensorData alloc] initWithMTLBuffer:st->bci[VS_BASE]
                                                shape:sc
                                             dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *dco =
        [[MPSGraphTensorData alloc] initWithMTLBuffer:st->bco[VS_BASE]
                                                shape:sc
                                             dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *dl =
        [[MPSGraphTensorData alloc] initWithMTLBuffer:st->bl[VS_BASE]
                                                shape:sl
                                             dataType:MPSDataTypeInt32];
    NSDictionary *ftypes = @{
        tx : [[MPSGraphShapedType alloc] initWithShape:sx
                                              dataType:MPSDataTypeFloat32],
        g.placeholderTensors[1] :
            [[MPSGraphShapedType alloc] initWithShape:sc
                                             dataType:MPSDataTypeFloat32],
    };
    compile_mpsg_variants(
        st, g, ftypes, @{tx : dx, g.placeholderTensors[1] : dci},
        @[ tc_cur, tlbl_f ], @{tc_cur : dco, tlbl_f : dl});
}

static void build_mpsg_gmm_em(cvs_state *st)
{
    const uint32_t n = st->n, k = st->k, d = st->d;
    MPSGraph *g = [MPSGraph new];
    MPSShape *sx = @[ @(n), @(d) ];
    MPSShape *sw = @[ @(k) ];
    MPSShape *sm = @[ @(k), @(d) ];

    MPSGraphTensor *tx =
        [g placeholderWithShape:sx dataType:MPSDataTypeFloat32 name:@"x"];
    MPSGraphTensor *tw =
        [g placeholderWithShape:sw dataType:MPSDataTypeFloat32 name:@"w"];
    MPSGraphTensor *tmu =
        [g placeholderWithShape:sm dataType:MPSDataTypeFloat32 name:@"mu"];
    MPSGraphTensor *tvar =
        [g placeholderWithShape:sm dataType:MPSDataTypeFloat32 name:@"var"];

    MPSGraphTensor *treg =
        [g constantWithScalar:CVS_GMM_REG dataType:MPSDataTypeFloat32];
    MPSGraphTensor *teps =
        [g constantWithScalar:1e-12 dataType:MPSDataTypeFloat32];
    MPSGraphTensor *thalf =
        [g constantWithScalar:-0.5 dataType:MPSDataTypeFloat32];
    MPSGraphTensor *tm2 =
        [g constantWithScalar:-2.0 dataType:MPSDataTypeFloat32];
    MPSGraphTensor *t2pi = [g
        constantWithScalar:6.283185307179586476925
                  dataType:MPSDataTypeFloat32];
    MPSGraphTensor *tinvn =
        [g constantWithScalar:1.0 / (double)n dataType:MPSDataTypeFloat32];

    MPSGraphTensor *tv =
        [g maximumWithPrimaryTensor:tvar secondaryTensor:treg name:nil];
    MPSGraphTensor *tiv = [g reciprocalWithTensor:tv name:nil];
    MPSGraphTensor *tmu_iv =
        [g multiplicationWithPrimaryTensor:tmu secondaryTensor:tiv name:nil];
    MPSGraphTensor *tmu2_iv = [g multiplicationWithPrimaryTensor:
        [g squareWithTensor:tmu name:nil]
                                                 secondaryTensor:tiv
                                                            name:nil];
    MPSGraphTensor *tlog2piv = [g logarithmWithTensor:
        [g multiplicationWithPrimaryTensor:tv secondaryTensor:t2pi name:nil]
                                                 name:nil];
    MPSGraphTensor *tconst_sum = [g reductionSumWithTensor:
        [g additionWithPrimaryTensor:tlog2piv secondaryTensor:tmu2_iv name:nil]
                                                      axis:1
                                                      name:nil];
    MPSGraphTensor *tlw = [g reshapeTensor:
        [g logarithmWithTensor:[g maximumWithPrimaryTensor:tw
                                           secondaryTensor:teps
                                                      name:nil]
                          name:nil]
                                 withShape:@[ @(k), @1 ]
                                      name:nil];
    MPSGraphTensor *tck = [g reshapeTensor:
        [g additionWithPrimaryTensor:tlw
                     secondaryTensor:[g multiplicationWithPrimaryTensor:tconst_sum
                                                        secondaryTensor:thalf
                                                                   name:nil]
                                name:nil]
                                 withShape:@[ @1, @(k) ]
                                      name:nil];

    // Zero [N, K, D] blowup: 2 GEMMs for E-step + 2 GEMMs for M-step!
    MPSGraphTensor *tx2 = [g squareWithTensor:tx name:nil];
    MPSGraphTensor *tiv_t =
        [g transposeTensor:tiv dimension:0 withDimension:1 name:nil];
    MPSGraphTensor *tmu_iv_t =
        [g transposeTensor:tmu_iv dimension:0 withDimension:1 name:nil];
    MPSGraphTensor *tq1 = [g matrixMultiplicationWithPrimaryTensor:tx2
                                                   secondaryTensor:tiv_t
                                                              name:nil];
    MPSGraphTensor *tq2 = [g matrixMultiplicationWithPrimaryTensor:tx
                                                   secondaryTensor:tmu_iv_t
                                                              name:nil];
    MPSGraphTensor *tquad = [g additionWithPrimaryTensor:tq1
                                         secondaryTensor:
        [g multiplicationWithPrimaryTensor:tq2 secondaryTensor:tm2 name:nil]
                                                    name:nil];
    MPSGraphTensor *tlogp = [g additionWithPrimaryTensor:tck
                                         secondaryTensor:
        [g multiplicationWithPrimaryTensor:tquad secondaryTensor:thalf name:nil]
                                                    name:nil];
    MPSGraphTensor *tresp = [g softMaxWithTensor:tlogp axis:1 name:nil];

    MPSGraphTensor *tnk = [g reshapeTensor:
        [g reductionSumWithTensor:tresp axis:0 name:nil]
                                 withShape:@[ @(k), @1 ]
                                      name:nil];
    MPSGraphTensor *tnk_safe =
        [g maximumWithPrimaryTensor:tnk secondaryTensor:teps name:nil];
    MPSGraphTensor *tresp_t =
        [g transposeTensor:tresp dimension:0 withDimension:1 name:nil];
    MPSGraphTensor *ts1 = [g matrixMultiplicationWithPrimaryTensor:tresp_t
                                                   secondaryTensor:tx
                                                              name:nil];
    MPSGraphTensor *ts2 = [g matrixMultiplicationWithPrimaryTensor:tresp_t
                                                   secondaryTensor:tx2
                                                              name:nil];
    MPSGraphTensor *tmu_new = [g divisionWithPrimaryTensor:ts1
                                           secondaryTensor:tnk_safe
                                                      name:nil];
    MPSGraphTensor *tvar_raw = [g subtractionWithPrimaryTensor:
        [g divisionWithPrimaryTensor:ts2 secondaryTensor:tnk_safe name:nil]
                                               secondaryTensor:
        [g squareWithTensor:tmu_new name:nil]
                                                          name:nil];
    MPSGraphTensor *tvar_new =
        [g maximumWithPrimaryTensor:tvar_raw secondaryTensor:treg name:nil];
    MPSGraphTensor *tw_raw = [g maximumWithPrimaryTensor:
        [g multiplicationWithPrimaryTensor:[g reshapeTensor:tnk
                                                  withShape:sw
                                                       name:nil]
                           secondaryTensor:tinvn
                                      name:nil]
                                         secondaryTensor:teps
                                                    name:nil];
    MPSGraphTensor *tw_new = [g divisionWithPrimaryTensor:tw_raw
                                          secondaryTensor:
        [g reductionSumWithTensor:tw_raw axis:0 name:nil]
                                                     name:nil];

    MPSGraphTensorData *dx =
        [[MPSGraphTensorData alloc] initWithMTLBuffer:st->bx[VS_BASE]
                                                shape:sx
                                             dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *dwi =
        [[MPSGraphTensorData alloc] initWithMTLBuffer:st->bwi[VS_BASE]
                                                shape:sw
                                             dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *dmi =
        [[MPSGraphTensorData alloc] initWithMTLBuffer:st->bmi[VS_BASE]
                                                shape:sm
                                             dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *dvi =
        [[MPSGraphTensorData alloc] initWithMTLBuffer:st->bvi[VS_BASE]
                                                shape:sm
                                             dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *dwo =
        [[MPSGraphTensorData alloc] initWithMTLBuffer:st->bwo[VS_BASE]
                                                shape:sw
                                             dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *dmo =
        [[MPSGraphTensorData alloc] initWithMTLBuffer:st->bmo[VS_BASE]
                                                shape:sm
                                             dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *dvo =
        [[MPSGraphTensorData alloc] initWithMTLBuffer:st->bvo[VS_BASE]
                                                shape:sm
                                             dataType:MPSDataTypeFloat32];
    NSDictionary *ftypes = @{
        tx : [[MPSGraphShapedType alloc] initWithShape:sx
                                              dataType:MPSDataTypeFloat32],
        tw : [[MPSGraphShapedType alloc] initWithShape:sw
                                              dataType:MPSDataTypeFloat32],
        tmu : [[MPSGraphShapedType alloc] initWithShape:sm
                                               dataType:MPSDataTypeFloat32],
        tvar : [[MPSGraphShapedType alloc] initWithShape:sm
                                                dataType:MPSDataTypeFloat32],
    };
    compile_mpsg_variants(
        st, g, ftypes, @{tx : dx, tw : dwi, tmu : dmi, tvar : dvi},
        @[ tw_new, tmu_new, tvar_new ],
        @{tw_new : dwo, tmu_new : dmo, tvar_new : dvo});
}

static void build_mpsg_logreg(cvs_state *st)
{
    const uint32_t n = st->n, d = st->d;
    MPSGraph *g = [MPSGraph new];
    MPSShape *sx = @[ @(n), @(d) ];
    MPSShape *sy = @[ @(n), @1 ];
    MPSShape *sw = @[ @(d) ];
    MPSShape *ssc = @[ @2 ];

    MPSGraphTensor *tx =
        [g placeholderWithShape:sx dataType:MPSDataTypeFloat32 name:@"x"];
    MPSGraphTensor *ty =
        [g placeholderWithShape:sy dataType:MPSDataTypeFloat32 name:@"y"];
    MPSGraphTensor *tw =
        [g placeholderWithShape:sw dataType:MPSDataTypeFloat32 name:@"w"];

    MPSGraphTensor *tb =
        [g constantWithScalar:CVS_LR_BIAS dataType:MPSDataTypeFloat32];
    MPSGraphTensor *tlam =
        [g constantWithScalar:CVS_LR_LAMBDA dataType:MPSDataTypeFloat32];
    MPSGraphTensor *thlam =
        [g constantWithScalar:0.5 * CVS_LR_LAMBDA dataType:MPSDataTypeFloat32];
    MPSGraphTensor *tinvn =
        [g constantWithScalar:1.0 / (double)n dataType:MPSDataTypeFloat32];
    MPSGraphTensor *tzero =
        [g constantWithScalar:0.0 dataType:MPSDataTypeFloat32];
    MPSGraphTensor *tone =
        [g constantWithScalar:1.0 dataType:MPSDataTypeFloat32];

    MPSGraphTensor *tw_col =
        [g reshapeTensor:tw withShape:@[ @(d), @1 ] name:nil];
    MPSGraphTensor *tz = [g additionWithPrimaryTensor:
        [g matrixMultiplicationWithPrimaryTensor:tx
                                 secondaryTensor:tw_col
                                            name:nil]
                                      secondaryTensor:tb
                                                 name:nil];
    MPSGraphTensor *tp = [g sigmoidWithTensor:tz name:nil];
    MPSGraphTensor *tres =
        [g subtractionWithPrimaryTensor:tp secondaryTensor:ty name:nil];
    MPSGraphTensor *txt =
        [g transposeTensor:tx dimension:0 withDimension:1 name:nil];
    MPSGraphTensor *tgw_raw = [g reshapeTensor:
        [g matrixMultiplicationWithPrimaryTensor:txt
                                 secondaryTensor:tres
                                            name:nil]
                                     withShape:sw
                                          name:nil];
    MPSGraphTensor *tgw = [g additionWithPrimaryTensor:
        [g multiplicationWithPrimaryTensor:tgw_raw secondaryTensor:tinvn name:nil]
                                       secondaryTensor:
        [g multiplicationWithPrimaryTensor:tw secondaryTensor:tlam name:nil]
                                                  name:nil];
    // Overflow-free softplus(z) - y*z = max(z,0) + log(1 + exp(-|z|)) - y*z.
    MPSGraphTensor *taz = [g absoluteWithTensor:tz name:nil];
    MPSGraphTensor *texp =
        [g exponentWithTensor:[g negativeWithTensor:taz name:nil] name:nil];
    MPSGraphTensor *tsp = [g additionWithPrimaryTensor:
        [g maximumWithPrimaryTensor:tz secondaryTensor:tzero name:nil]
                                       secondaryTensor:
        [g logarithmWithTensor:[g additionWithPrimaryTensor:tone
                                            secondaryTensor:texp
                                                       name:nil]
                          name:nil]
                                                  name:nil];
    MPSGraphTensor *tloss_i = [g subtractionWithPrimaryTensor:tsp
                                              secondaryTensor:
        [g multiplicationWithPrimaryTensor:ty secondaryTensor:tz name:nil]
                                                         name:nil];
    MPSGraphTensor *tmean_l = [g reshapeTensor:
        [g multiplicationWithPrimaryTensor:
            [g reductionSumWithTensor:tloss_i axes:@[ @0, @1 ] name:nil]
                           secondaryTensor:tinvn
                                      name:nil]
                                     withShape:@[ @1 ]
                                          name:nil];
    MPSGraphTensor *treg = [g reshapeTensor:
        [g multiplicationWithPrimaryTensor:
            [g reductionSumWithTensor:[g squareWithTensor:tw name:nil]
                                 axis:0
                                 name:nil]
                           secondaryTensor:thlam
                                      name:nil]
                                  withShape:@[ @1 ]
                                       name:nil];
    MPSGraphTensor *tloss =
        [g additionWithPrimaryTensor:tmean_l secondaryTensor:treg name:nil];
    MPSGraphTensor *tgb = [g reshapeTensor:
        [g multiplicationWithPrimaryTensor:
            [g reductionSumWithTensor:tres axes:@[ @0, @1 ] name:nil]
                           secondaryTensor:tinvn
                                      name:nil]
                                 withShape:@[ @1 ]
                                      name:nil];
    MPSGraphTensor *tsc =
        [g concatTensors:@[ tloss, tgb ] dimension:0 name:nil];

    MPSGraphTensorData *dx =
        [[MPSGraphTensorData alloc] initWithMTLBuffer:st->bx[VS_BASE]
                                                shape:sx
                                             dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *dy =
        [[MPSGraphTensorData alloc] initWithMTLBuffer:st->by[VS_BASE]
                                                shape:sy
                                             dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *dw =
        [[MPSGraphTensorData alloc] initWithMTLBuffer:st->bw[VS_BASE]
                                                shape:sw
                                             dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *dgw =
        [[MPSGraphTensorData alloc] initWithMTLBuffer:st->bgw[VS_BASE]
                                                shape:sw
                                             dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *dsc =
        [[MPSGraphTensorData alloc] initWithMTLBuffer:st->bsc[VS_BASE]
                                                shape:ssc
                                             dataType:MPSDataTypeFloat32];
    NSDictionary *ftypes = @{
        tx : [[MPSGraphShapedType alloc] initWithShape:sx
                                              dataType:MPSDataTypeFloat32],
        ty : [[MPSGraphShapedType alloc] initWithShape:sy
                                              dataType:MPSDataTypeFloat32],
        tw : [[MPSGraphShapedType alloc] initWithShape:sw
                                              dataType:MPSDataTypeFloat32],
    };
    compile_mpsg_variants(st, g, ftypes, @{tx : dx, ty : dy, tw : dw},
                          @[ tgw, tsc ], @{tgw : dgw, tsc : dsc});
}

// ---------------------------------------------------------------------------
// Accelerate CPU Baselines (cblas_sgemm / cblas_dgemm / cblas_sgemv + vDSP / vForce)
// ---------------------------------------------------------------------------

static void acc_km_assign_f32_core(const float *x, const float *c, uint32_t n,
                                   uint32_t k, uint32_t d, uint32_t *lbl,
                                   float *cn2, float *dist_buf,
                                   uint32_t chunk_b)
{
    for (uint32_t j = 0u; j < k; j++) {
        vDSP_svesq(c + (size_t)j * d, 1, &cn2[j], d);
    }
    for (uint32_t i0 = 0u; i0 < n; i0 += chunk_b) {
        uint32_t m = n - i0;
        if (m > chunk_b) {
            m = chunk_b;
        }
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, (int)m, (int)k,
                    (int)d, -2.0f, x + (size_t)i0 * d, (int)d, c, (int)d, 0.0f,
                    dist_buf, (int)k);
        const size_t nblk = (m >= 256u) ? CVS_CPU_THREADS : 1u;
        dispatch_apply(
            nblk, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
            ^(size_t blk) {
                uint32_t r0 = (uint32_t)(((uint64_t)blk * m) / nblk);
                uint32_t r1 = (uint32_t)(((uint64_t)(blk + 1u) * m) / nblk);
                for (uint32_t r = r0; r < r1; r++) {
                    const float *dr = dist_buf + (size_t)r * k;
                    float best = INFINITY;
                    uint32_t bk = 0u;
                    for (uint32_t j = 0u; j < k; j++) {
                        float dv = cn2[j] + dr[j];
                        if (dv < best) {
                            best = dv;
                            bk = j;
                        }
                    }
                    lbl[i0 + r] = bk;
                }
            });
    }
}

static void acc_km_fit_f32(cvs_state *st, int use_full)
{
    const uint32_t n = st->n, k = st->k, d = st->d;
    const float *x = (const float *)st->bx[VS_BASE].contents;
    const float *ci = (const float *)st->bci[VS_BASE].contents;
    float *co = (float *)st->bco[VS_BASE].contents;
    uint32_t *lbl = (uint32_t *)st->bl[VS_BASE].contents;
    float *dist = use_full ? st->acc_full_dist_f32 : st->acc_dist_f32;
    uint32_t cb = use_full ? n : st->acc_chunk_b;
    memcpy(co, ci, (size_t)k * d * sizeof(float));

    const size_t nblk = (n >= 512u) ? CVS_CPU_THREADS : 1u;
    for (uint32_t it = 0u; it < CVS_FIT_ITERS; it++) {
        acc_km_assign_f32_core(x, co, n, k, d, lbl, st->acc_cn2_f32, dist, cb);
        dispatch_apply(
            nblk, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
            ^(size_t blk) {
                uint32_t lo = (uint32_t)(((uint64_t)blk * n) / nblk);
                uint32_t hi = (uint32_t)(((uint64_t)(blk + 1u) * n) / nblk);
                double *ls = st->acc_t_sums + blk * (size_t)k * d;
                uint64_t *lc = st->acc_t_cnts + blk * (size_t)k;
                memset(ls, 0, (size_t)k * d * sizeof(double));
                memset(lc, 0, (size_t)k * sizeof(uint64_t));
                for (uint32_t i = lo; i < hi; i++) {
                    uint32_t c = lbl[i];
                    lc[c]++;
                    const float *xi = x + (size_t)i * d;
                    double *dst = ls + (size_t)c * d;
                    for (uint32_t q = 0u; q < d; q++) {
                        dst[q] += (double)xi[q];
                    }
                }
            });
        for (uint32_t j = 0u; j < k; j++) {
            uint64_t cnt = 0u;
            for (size_t blk = 0u; blk < nblk; blk++) {
                cnt += st->acc_t_cnts[blk * (size_t)k + j];
            }
            if (cnt > 0u) {
                double inv = 1.0 / (double)cnt;
                for (uint32_t q = 0u; q < d; q++) {
                    double s = 0.0;
                    for (size_t blk = 0u; blk < nblk; blk++) {
                        s += st->acc_t_sums[blk * (size_t)k * d +
                                            (size_t)j * d + q];
                    }
                    co[(size_t)j * d + q] = (float)(s * inv);
                }
            }
        }
    }
    acc_km_assign_f32_core(x, co, n, k, d, lbl, st->acc_cn2_f32, dist, cb);
}

static void acc_km_assign_f64(cvs_state *st, int use_full)
{
    const uint32_t n = st->n, k = st->k, d = st->d;
    const double *x = st->xd[VS_BASE];
    const double *c = st->cd[VS_BASE];
    uint32_t *lbl = st->lbl64[VS_BASE];
    double *md = st->md64[VS_BASE];
    double *xn2 = st->acc_xn2_f64;
    double *cn2 = st->acc_cn2_f64;
    double *dist = use_full ? st->acc_full_dist_f64 : st->acc_dist_f64;
    uint32_t cb = use_full ? n : st->acc_chunk_b;

    const size_t nblk_k = (k >= 64u) ? CVS_CPU_THREADS : 1u;
    dispatch_apply(
        nblk_k, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
        ^(size_t blk) {
            uint32_t j0 = (uint32_t)(((uint64_t)blk * k) / nblk_k);
            uint32_t j1 = (uint32_t)(((uint64_t)(blk + 1u) * k) / nblk_k);
            for (uint32_t j = j0; j < j1; j++) {
                vDSP_svesqD(c + (size_t)j * d, 1, &cn2[j], d);
            }
        });

    for (uint32_t i0 = 0u; i0 < n; i0 += cb) {
        uint32_t m = n - i0;
        if (m > cb) {
            m = cb;
        }
        cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans, (int)m, (int)k,
                    (int)d, -2.0, x + (size_t)i0 * d, (int)d, c, (int)d, 0.0,
                    dist, (int)k);
        const size_t nblk = (m >= 128u) ? CVS_CPU_THREADS : 1u;
        dispatch_apply(
            nblk, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
            ^(size_t blk) {
                uint32_t r0 = (uint32_t)(((uint64_t)blk * m) / nblk);
                uint32_t r1 = (uint32_t)(((uint64_t)(blk + 1u) * m) / nblk);
                for (uint32_t r = r0; r < r1; r++) {
                    double x2 = 0.0;
                    vDSP_svesqD(x + (size_t)(i0 + r) * d, 1, &x2, d);
                    xn2[i0 + r] = x2;
                    const double *dr = dist + (size_t)r * k;
                    double best = INFINITY;
                    uint32_t bk = 0u;
                    for (uint32_t j = 0u; j < k; j++) {
                        double dv = cn2[j] + dr[j];
                        if (dv < best) {
                            best = dv;
                            bk = j;
                        }
                    }
                    double dsq = x2 + best;
                    lbl[i0 + r] = bk;
                    md[i0 + r] = dsq > 0.0 ? dsq : 0.0;
                }
            });
    }
}

static void acc_gmm_em_f32(cvs_state *st)
{
    const uint32_t n = st->n, k = st->k, d = st->d;
    const float *x = (const float *)st->bx[VS_BASE].contents;
    const float *wi = (const float *)st->bwi[VS_BASE].contents;
    const float *mi = (const float *)st->bmi[VS_BASE].contents;
    const float *vi = (const float *)st->bvi[VS_BASE].contents;
    float *wo = (float *)st->bwo[VS_BASE].contents;
    float *mo = (float *)st->bmo[VS_BASE].contents;
    float *vo = (float *)st->bvo[VS_BASE].contents;
    const float log2pi = 1.83787706640934548f;

    float *inv_v = st->acc_inv_v;
    float *mu_iv = st->acc_mu_iv;
    float *ck = st->acc_ck;
    for (uint32_t c = 0u; c < k; c++) {
        double ld = 0.0;
        for (uint32_t q = 0u; q < d; q++) {
            size_t idx = (size_t)c * d + q;
            float v = vi[idx] > (float)CVS_GMM_REG ? vi[idx] : (float)CVS_GMM_REG;
            float iv = 1.0f / v;
            float m = mi[idx];
            inv_v[idx] = iv;
            mu_iv[idx] = m * iv;
            ld += (double)log2pi + log((double)v) + (double)m * (double)m * (double)iv;
        }
        double w = (double)wi[c] > 1e-30 ? (double)wi[c] : 1e-30;
        ck[c] = (float)(log(w) - 0.5 * ld);
    }

    memset(st->acc_gmm_nk, 0, (size_t)k * sizeof(double));
    memset(st->acc_gmm_ds1, 0, (size_t)k * d * sizeof(double));
    memset(st->acc_gmm_ds2, 0, (size_t)k * d * sizeof(double));

    const uint32_t cb = st->acc_chunk_b;
    float *x2 = st->acc_x2_f32;
    float *lp = st->acc_gmm_lp;
    float *s1 = st->acc_gmm_s1;
    float *s2 = st->acc_gmm_s2;

    for (uint32_t i0 = 0u; i0 < n; i0 += cb) {
        uint32_t m = n - i0;
        if (m > cb) {
            m = cb;
        }
        const float *xb = x + (size_t)i0 * d;
        vDSP_vsq(xb, 1, x2, 1, (vDSP_Length)m * d);
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, (int)m, (int)k,
                    (int)d, -0.5f, x2, (int)d, inv_v, (int)d, 0.0f, lp, (int)k);
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, (int)m, (int)k,
                    (int)d, 1.0f, xb, (int)d, mu_iv, (int)d, 1.0f, lp, (int)k);
        const size_t nblk = (m >= 128u) ? CVS_CPU_THREADS : 1u;
        dispatch_apply(
            nblk, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
            ^(size_t blk) {
                uint32_t r0 = (uint32_t)(((uint64_t)blk * m) / nblk);
                uint32_t r1 = (uint32_t)(((uint64_t)(blk + 1u) * m) / nblk);
                int ik = (int)k;
                for (uint32_t r = r0; r < r1; r++) {
                    float *row = lp + (size_t)r * k;
                    vDSP_vadd(row, 1, ck, 1, row, 1, k);
                    float mx = -INFINITY;
                    vDSP_maxv(row, 1, &mx, k);
                    float nmx = -mx;
                    vDSP_vsadd(row, 1, &nmx, row, 1, k);
                    vvexpf(row, row, &ik);
                    float se = 0.0f;
                    vDSP_sve(row, 1, &se, k);
                    float inv_se = 1.0f / se;
                    vDSP_vsmul(row, 1, &inv_se, row, 1, k);
                }
            });
        for (uint32_t r = 0u; r < m; r++) {
            const float *row = lp + (size_t)r * k;
            for (uint32_t c = 0u; c < k; c++) {
                st->acc_gmm_nk[c] += (double)row[c];
            }
        }
        cblas_sgemm(CblasRowMajor, CblasTrans, CblasNoTrans, (int)k, (int)d,
                    (int)m, 1.0f, lp, (int)k, xb, (int)d, 0.0f, s1, (int)d);
        cblas_sgemm(CblasRowMajor, CblasTrans, CblasNoTrans, (int)k, (int)d,
                    (int)m, 1.0f, lp, (int)k, x2, (int)d, 0.0f, s2, (int)d);
        for (size_t idx = 0u; idx < (size_t)k * d; idx++) {
            st->acc_gmm_ds1[idx] += (double)s1[idx];
            st->acc_gmm_ds2[idx] += (double)s2[idx];
        }
    }

    double ws = 0.0;
    for (uint32_t c = 0u; c < k; c++) {
        double nkc = st->acc_gmm_nk[c];
        double wc = nkc > 1e-12 ? (nkc / (double)n) : 1e-12;
        wo[c] = (float)wc;
        ws += wc;
        for (uint32_t q = 0u; q < d; q++) {
            size_t idx = (size_t)c * d + q;
            if (nkc > 1e-12) {
                double nm = st->acc_gmm_ds1[idx] / nkc;
                double nv = st->acc_gmm_ds2[idx] / nkc - nm * nm;
                if (nv < CVS_GMM_REG) {
                    nv = CVS_GMM_REG;
                }
                mo[idx] = (float)nm;
                vo[idx] = (float)nv;
            } else {
                mo[idx] = mi[idx];
                vo[idx] = (float)CVS_GMM_REG;
            }
        }
    }
    for (uint32_t c = 0u; c < k; c++) {
        wo[c] = (float)((double)wo[c] / ws);
    }
}

static void acc_logreg_f32(cvs_state *st, int use_gcd)
{
    const uint32_t n = st->n, d = st->d;
    const float *x = (const float *)st->bx[VS_BASE].contents;
    const float *y = (const float *)st->by[VS_BASE].contents;
    const float *w = (const float *)st->bw[VS_BASE].contents;
    float *gw = (float *)st->bgw[VS_BASE].contents;
    float *sc = (float *)st->bsc[VS_BASE].contents;
    const float bias = (float)CVS_LR_BIAS;
    const float lam = (float)CVS_LR_LAMBDA;

    if (!use_gcd) {
        float *z = st->acc_z;
        float *r = st->acc_r;
        float *tmp = st->acc_tmp;
        cblas_sgemv(CblasRowMajor, CblasNoTrans, (int)n, (int)d, 1.0f, x,
                    (int)d, w, 1, 0.0f, z, 1);
        vDSP_vsadd(z, 1, &bias, z, 1, n);
        int in_n = (int)n;
        vDSP_vabs(z, 1, tmp, 1, n);
        vDSP_vneg(tmp, 1, tmp, 1, n);
        vvexpf(tmp, tmp, &in_n);
        vvlog1pf(r, tmp, &in_n);
        double lsum = 0.0, gbsum = 0.0;
        for (uint32_t i = 0u; i < n; i++) {
            float zi = z[i], yi = y[i], e = tmp[i], sp = r[i];
            float li = (zi >= 0.0f) ? (zi * (1.0f - yi) + sp) : (-yi * zi + sp);
            float p = (zi >= 0.0f) ? (1.0f / (1.0f + e)) : (e / (1.0f + e));
            float ri = p - yi;
            r[i] = ri;
            lsum += (double)li;
            gbsum += (double)ri;
        }
        cblas_sgemv(CblasRowMajor, CblasTrans, (int)n, (int)d,
                    1.0f / (float)n, x, (int)d, r, 1, 0.0f, gw, 1);
        double wn2 = 0.0;
        for (uint32_t q = 0u; q < d; q++) {
            wn2 += (double)w[q] * (double)w[q];
            gw[q] += lam * w[q];
        }
        sc[0] = (float)(lsum / (double)n + 0.5 * CVS_LR_LAMBDA * wn2);
        sc[1] = (float)(gbsum / (double)n);
        return;
    }

    const size_t nblk = (n >= 512u) ? CVS_CPU_THREADS : 1u;
    dispatch_apply(
        nblk, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
        ^(size_t blk) {
            uint32_t lo = (uint32_t)(((uint64_t)blk * n) / nblk);
            uint32_t hi = (uint32_t)(((uint64_t)(blk + 1u) * n) / nblk);
            uint32_t m = hi - lo;
            float *zb = st->acc_z + lo;
            float *rb = st->acc_r + lo;
            float *tb = st->acc_tmp + lo;
            float *lgw = st->acc_t_gw + blk * (size_t)d;
            cblas_sgemv(CblasRowMajor, CblasNoTrans, (int)m, (int)d, 1.0f,
                        x + (size_t)lo * d, (int)d, w, 1, 0.0f, zb, 1);
            vDSP_vsadd(zb, 1, &bias, zb, 1, m);
            int im = (int)m;
            vDSP_vabs(zb, 1, tb, 1, m);
            vDSP_vneg(tb, 1, tb, 1, m);
            vvexpf(tb, tb, &im);
            vvlog1pf(rb, tb, &im);
            double lsum = 0.0, gbsum = 0.0;
            for (uint32_t i = 0u; i < m; i++) {
                float zi = zb[i], yi = y[lo + i], e = tb[i], sp = rb[i];
                float li =
                    (zi >= 0.0f) ? (zi * (1.0f - yi) + sp) : (-yi * zi + sp);
                float p = (zi >= 0.0f) ? (1.0f / (1.0f + e)) : (e / (1.0f + e));
                float ri = p - yi;
                rb[i] = ri;
                lsum += (double)li;
                gbsum += (double)ri;
            }
            cblas_sgemv(CblasRowMajor, CblasTrans, (int)m, (int)d, 1.0f,
                        x + (size_t)lo * d, (int)d, rb, 1, 0.0f, lgw, 1);
            st->acc_t_l[blk] = lsum;
            st->acc_t_gb[blk] = gbsum;
        });
    double lsum = 0.0, gbsum = 0.0, wn2 = 0.0;
    for (size_t blk = 0u; blk < nblk; blk++) {
        lsum += st->acc_t_l[blk];
        gbsum += st->acc_t_gb[blk];
    }
    const double invn = 1.0 / (double)n;
    for (uint32_t q = 0u; q < d; q++) {
        double s = 0.0;
        for (size_t blk = 0u; blk < nblk; blk++) {
            s += (double)st->acc_t_gw[blk * (size_t)d + q];
        }
        wn2 += (double)w[q] * (double)w[q];
        gw[q] = (float)(s * invn + CVS_LR_LAMBDA * (double)w[q]);
    }
    sc[0] = (float)(lsum * invn + 0.5 * CVS_LR_LAMBDA * wn2);
    sc[1] = (float)(gbsum * invn);
}

// ---------------------------------------------------------------------------
// Runners, 100%-Element Pure-Double Verification, Trial Loop, & Entry Point
// ---------------------------------------------------------------------------

static bm_status run_base_once(cvs_state *st, int ci, int use_event)
{
    const cvs_cand_type ct = st->cands[ci];
    if (is_gpu_cand(ct)) {
        @autoreleasepool {
            MPSCommandBuffer *mcb =
                [MPSCommandBuffer commandBufferFromCommandQueue:g_cvs_q];
            if (mcb == nil) {
                return BM_ERR_METAL;
            }
            if (ct == CC_MPSG_L1 || ct == CC_MPSG_L0) {
                [st->mpsg
                    encodeToCommandBuffer:mcb
                                    feeds:st->mpsg_feeds
                         targetOperations:nil
                        resultsDictionary:st->mpsg_results
                      executionDescriptor:(ct == CC_MPSG_L1 ? st->ed_l1
                                                            : st->ed_l0)];
            } else if (ct == CC_MPSG_EX_L1) {
                [st->ex_l1 encodeToCommandBuffer:mcb
                                     inputsArray:st->ex_l1_inputs
                                    resultsArray:st->ex_l1_results
                             executionDescriptor:nil];
            } else {
                [st->ex_l0 encodeToCommandBuffer:mcb
                                     inputsArray:st->ex_l0_inputs
                                    resultsArray:st->ex_l0_results
                             executionDescriptor:nil];
            }
            return wait_mps_cb(mcb, use_event);
        }
    }

    if (st->kind == CVS_GPU_KM_ASSIGN_F32) {
        const float *x = (const float *)st->bx[VS_BASE].contents;
        const float *c = (const float *)st->bci[VS_BASE].contents;
        uint32_t *lbl = (uint32_t *)st->bl[VS_BASE].contents;
        int full = (ct == CC_ACC_FULL);
        acc_km_assign_f32_core(x, c, st->n, st->k, st->d, lbl, st->acc_cn2_f32,
                               full ? st->acc_full_dist_f32 : st->acc_dist_f32,
                               full ? st->n : st->acc_chunk_b);
        return BM_OK;
    }
    if (st->kind == CVS_HETERO_KM_FIT_F32) {
        acc_km_fit_f32(st, ct == CC_ACC_FULL);
        return BM_OK;
    }
    if (st->kind == CVS_CPU_KM_ASSIGN_F64) {
        acc_km_assign_f64(st, ct == CC_ACC_FULL);
        return BM_OK;
    }
    if (st->kind == CVS_GPU_GMM_EM_F32 || st->kind == CVS_HETERO_GMM_EM_F32) {
        acc_gmm_em_f32(st);
        return BM_OK;
    }
    if (st->kind == CVS_GPU_LOGREG_F32) {
        acc_logreg_f32(st, ct == CC_ACC_GCD);
        return BM_OK;
    }
    return BM_ERR_ARG;
}

static bm_status run_ours_once(cvs_state *st)
{
    if (st->kind == CVS_GPU_KM_ASSIGN_F32) {
        return bm_gpu_cluster_kmeans_assign(
            st->ctx, st->n, st->k, st->d, (__bridge void *)st->bx[VS_OURS],
            (__bridge void *)st->bci[VS_OURS], (__bridge void *)st->bl[VS_OURS],
            NULL, NULL, NULL);
    }
    if (st->kind == CVS_HETERO_KM_FIT_F32) {
        bm_cluster_kmeans_params kp = {.dtype = BM_CLUSTER_F32,
                                       .max_iters = CVS_FIT_ITERS,
                                       .flags = BM_CLUSTER_KM_FIXED_ITERS};
        return bm_gpu_cluster_kmeans_fit(
            st->ctx, st->n, st->k, st->d, (__bridge void *)st->bx[VS_OURS],
            (__bridge void *)st->bci[VS_OURS],
            (__bridge void *)st->bco[VS_OURS], (__bridge void *)st->bl[VS_OURS],
            NULL, &kp, NULL);
    }
    if (st->kind == CVS_CPU_KM_ASSIGN_F64) {
        bm_cluster_kmeans_params kp = {.dtype = BM_CLUSTER_F64};
        return bm_cpu_cluster_kmeans_assign(
            st->n, st->k, st->d, st->xd[VS_OURS], st->cd[VS_OURS],
            st->lbl64[VS_OURS], st->md64[VS_OURS], &kp, NULL);
    }
    if (st->kind == CVS_GPU_GMM_EM_F32 || st->kind == CVS_HETERO_GMM_EM_F32) {
        bm_cluster_gmm_params gp = {.dtype = BM_CLUSTER_F32,
                                    .max_iters = 1u,
                                    .reg_covar = CVS_GMM_REG,
                                    .flags = BM_CLUSTER_GMM_FIXED_ITERS};
        return bm_gpu_cluster_gmm_em(
            st->ctx, st->n, st->k, st->d, (__bridge void *)st->bx[VS_OURS],
            (__bridge void *)st->bwi[VS_OURS],
            (__bridge void *)st->bmi[VS_OURS],
            (__bridge void *)st->bvi[VS_OURS],
            (__bridge void *)st->bwo[VS_OURS],
            (__bridge void *)st->bmo[VS_OURS],
            (__bridge void *)st->bvo[VS_OURS], &gp, NULL);
    }
    if (st->kind == CVS_GPU_LOGREG_F32) {
        bm_cluster_logreg_params lp = {.dtype = BM_CLUSTER_F32,
                                       .lambda = CVS_LR_LAMBDA};
        return bm_gpu_cluster_logreg_grad(
            st->ctx, st->n, st->d, (__bridge void *)st->bx[VS_OURS],
            (__bridge void *)st->by[VS_OURS], (__bridge void *)st->bw[VS_OURS],
            (float)CVS_LR_BIAS, (__bridge void *)st->bgw[VS_OURS],
            (__bridge void *)st->bsc[VS_OURS], &lp, NULL);
    }
    return BM_ERR_ARG;
}

static void zero_side_output(cvs_state *st, int side)
{
    if (st->bl[side] != nil) {
        memset(st->bl[side].contents, 0xFF, st->bl[side].length);
    }
    if (st->bco[side] != nil) {
        memset(st->bco[side].contents, 0, st->bco[side].length);
    }
    if (st->bwo[side] != nil) {
        memset(st->bwo[side].contents, 0, st->bwo[side].length);
    }
    if (st->bmo[side] != nil) {
        memset(st->bmo[side].contents, 0, st->bmo[side].length);
    }
    if (st->bvo[side] != nil) {
        memset(st->bvo[side].contents, 0, st->bvo[side].length);
    }
    if (st->bgw[side] != nil) {
        memset(st->bgw[side].contents, 0, st->bgw[side].length);
    }
    if (st->bsc[side] != nil) {
        memset(st->bsc[side].contents, 0, st->bsc[side].length);
    }
    if (st->lbl64[side] != NULL) {
        memset(st->lbl64[side], 0xFF, (size_t)st->n * sizeof(uint32_t));
    }
    if (st->md64[side] != NULL) {
        memset(st->md64[side], 0, (size_t)st->n * sizeof(double));
    }
}

static void verify_side(const cvs_state *st, int side, int *pass, char *text,
                        size_t text_size)
{
    *pass = 0;
    if (st->kind == CVS_GPU_KM_ASSIGN_F32) {
        const uint32_t *gl = (const uint32_t *)st->bl[side].contents;
        uint32_t mism = 0u;
        for (uint32_t i = 0u; i < st->n; i++) {
            if (gl[i] != st->ref_lbl[i]) {
                mism++;
            }
        }
        *pass = (mism == 0u);
        snprintf(text, text_size,
                 "mism=%u/%u bound=acc_f32", mism, st->n);
        return;
    }
    if (st->kind == CVS_HETERO_KM_FIT_F32) {
        const float *co = (const float *)st->bco[side].contents;
        const uint32_t *gl = (const uint32_t *)st->bl[side].contents;
        uint32_t mism = 0u;
        for (uint32_t i = 0u; i < st->n; i++) {
            if (gl[i] != st->ref_lbl[i]) {
                mism++;
            }
        }
        double max_rel = 0.0;
        int bad = 0;
        const size_t total = (size_t)st->k * st->d;
        for (size_t i = 0u; i < total; i++) {
            double v = (double)co[i];
            if (!isfinite(v)) {
                bad = 1;
                break;
            }
            double rel = fabs(v - st->ref_c[i]) / (1.0 + fabs(st->ref_c[i]));
            if (rel > max_rel) {
                max_rel = rel;
            }
        }
        *pass = (!bad && mism == 0u && max_rel <= 2e-3);
        snprintf(text, text_size,
                 "max_rel=%.3g mism=%u bound=acc_f32",
                 bad ? (double)NAN : max_rel, mism);
        return;
    }
    if (st->kind == CVS_CPU_KM_ASSIGN_F64) {
        const uint32_t *gl = st->lbl64[side];
        const double *md = st->md64[side];
        uint32_t mism = 0u;
        double max_rel = 0.0;
        int bad = 0;
        for (uint32_t i = 0u; i < st->n; i++) {
            if (gl[i] != st->ref_lbl[i]) {
                mism++;
            }
            if (!isfinite(md[i])) {
                bad = 1;
                break;
            }
            double rel =
                fabs(md[i] - st->ref_md[i]) / (1.0 + fabs(st->ref_md[i]));
            if (rel > max_rel) {
                max_rel = rel;
            }
        }
        *pass = (!bad && mism == 0u && max_rel <= 1e-11);
        snprintf(text, text_size,
                 "max_rel=%.3g mism=%u bound=acc_f64",
                 bad ? (double)NAN : max_rel, mism);
        return;
    }
    if (st->kind == CVS_GPU_GMM_EM_F32 || st->kind == CVS_HETERO_GMM_EM_F32) {
        const float *wo = (const float *)st->bwo[side].contents;
        const float *mo = (const float *)st->bmo[side].contents;
        const float *vo = (const float *)st->bvo[side].contents;
        double max_rel = 0.0;
        int bad = 0;
        for (uint32_t c = 0u; c < st->k; c++) {
            double v = (double)wo[c];
            if (!isfinite(v)) {
                bad = 1;
                break;
            }
            double rel = fabs(v - st->ref_w[c]) / (1.0 + fabs(st->ref_w[c]));
            if (rel > max_rel) {
                max_rel = rel;
            }
        }
        const size_t total = (size_t)st->k * st->d;
        for (size_t i = 0u; !bad && i < total; i++) {
            double mv = (double)mo[i];
            double vv = (double)vo[i];
            if (!isfinite(mv) || !isfinite(vv)) {
                bad = 1;
                break;
            }
            double rm = fabs(mv - st->ref_m[i]) / (1.0 + fabs(st->ref_m[i]));
            double rv = fabs(vv - st->ref_v[i]) / (1.0 + fabs(st->ref_v[i]));
            if (rm > max_rel) {
                max_rel = rm;
            }
            if (rv > max_rel) {
                max_rel = rv;
            }
        }
        *pass = (!bad && max_rel <= 2e-3);
        snprintf(text, text_size, "max_rel=%.3g bound=acc_f32",
                 bad ? (double)NAN : max_rel);
        return;
    }
    if (st->kind == CVS_GPU_LOGREG_F32) {
        const float *gw = (const float *)st->bgw[side].contents;
        const float *sc = (const float *)st->bsc[side].contents;
        double max_rel = 0.0;
        int bad = (!isfinite(sc[0]) || !isfinite(sc[1]));
        if (!bad) {
            double rl =
                fabs((double)sc[0] - st->ref_loss) / (1.0 + fabs(st->ref_loss));
            double rb =
                fabs((double)sc[1] - st->ref_gb) / (1.0 + fabs(st->ref_gb));
            max_rel = rl > rb ? rl : rb;
            for (uint32_t q = 0u; q < st->d; q++) {
                double v = (double)gw[q];
                if (!isfinite(v)) {
                    bad = 1;
                    break;
                }
                double r =
                    fabs(v - st->ref_gw[q]) / (1.0 + fabs(st->ref_gw[q]));
                if (r > max_rel) {
                    max_rel = r;
                }
            }
        }
        *pass = (!bad && max_rel <= 5e-4);
        snprintf(text, text_size, "max_rel=%.3g bound=acc_f32",
                 bad ? (double)NAN : max_rel);
    }
}

static bm_status trial_base_cand(cvs_state *st, int ci, int use_event,
                                 double est_ns, double *median_ns)
{
    // Cap GPU warmup at <= 12 ms so AGX DVFS stays at P15.
    uint64_t wt0 = bm_cpu_now_ns();
    int wcount = 0;
    while (wcount < 2 ||
           (bm_cpu_now_ns() - wt0 < CVS_TRIAL_WARM_NS && wcount < 8)) {
        bm_status rc = run_base_once(st, ci, use_event);
        if (rc != BM_OK) {
            return rc;
        }
        wcount++;
        if (est_ns > 1e8 && wcount >= 1) {
            break;
        }
    }
    int n_samp = (est_ns > 1e8) ? 3 : CVS_TRIAL_SAMPLES;
    double samples[CVS_TRIAL_SAMPLES];
    for (int i = 0; i < n_samp; i++) {
        uint64_t t0 = bm_cpu_now_ns();
        bm_status rc = run_base_once(st, ci, use_event);
        uint64_t dt = bm_cpu_now_ns() - t0;
        if (rc != BM_OK) {
            return rc;
        }
        samples[i] = (double)dt;
    }
    qsort(samples, (size_t)n_samp, sizeof(double), cmp_double);
    *median_ns = samples[n_samp / 2];
    return BM_OK;
}

static bm_status cvs_sample(void *vp, int side, uint32_t calls, uint64_t *ns)
{
    cvs_state *st = (cvs_state *)vp;
    uint64_t t0 = bm_cpu_now_ns();
    for (uint32_t c = 0u; c < calls; c++) {
        bm_status rc = (side == VS_OURS)
                           ? run_ours_once(st)
                           : run_base_once(st, st->base_idx,
                                           st->base_use_event);
        if (rc != BM_OK) {
            return rc;
        }
    }
    *ns = bm_cpu_now_ns() - t0;
    return BM_OK;
}

static int parse_cluster_kind(const char *name, cvs_kind *out)
{
    if (strcmp(name, "gpu.cluster.kmeans_assign.f32") == 0) {
        *out = CVS_GPU_KM_ASSIGN_F32;
        return 1;
    }
    if (strcmp(name, "cluster.hetero.kmeans_fit.f32") == 0) {
        *out = CVS_HETERO_KM_FIT_F32;
        return 1;
    }
    if (strcmp(name, "cpu.cluster.kmeans_assign.f64") == 0) {
        *out = CVS_CPU_KM_ASSIGN_F64;
        return 1;
    }
    if (strcmp(name, "gpu.cluster.gmm_em.f32") == 0) {
        *out = CVS_GPU_GMM_EM_F32;
        return 1;
    }
    if (strcmp(name, "cluster.hetero.gmm_em.f32") == 0) {
        *out = CVS_HETERO_GMM_EM_F32;
        return 1;
    }
    if (strcmp(name, "gpu.cluster.logreg.f32") == 0) {
        *out = CVS_GPU_LOGREG_F32;
        return 1;
    }
    return 0;
}

bm_status vs_cluster_prepare(const vs_request *request, vs_pair *pair,
                             char *message, size_t message_size)
{
    if (request == NULL || pair == NULL || request->name == NULL) {
        return BM_ERR_ARG;
    }
    cvs_kind kind;
    if (!parse_cluster_kind(request->name, &kind)) {
        snprintf(message, message_size, "unknown cluster case: %s",
                 request->name);
        return BM_ERR_ARG;
    }
    const int need_3 = (kind != CVS_GPU_LOGREG_F32);
    if ((need_3 && request->dim_count != 3) ||
        (!need_3 && request->dim_count != 2)) {
        snprintf(message, message_size,
                 "%s expects %s dimensions", request->name,
                 need_3 ? "NxKxD" : "NxD");
        return BM_ERR_ARG;
    }
    const uint32_t n = (uint32_t)request->dims[0];
    const uint32_t k = need_3 ? (uint32_t)request->dims[1] : 1u;
    const uint32_t d = need_3 ? (uint32_t)request->dims[2]
                              : (uint32_t)request->dims[1];
    if (n == 0u || k == 0u || d == 0u) {
        snprintf(message, message_size, "%s dimensions must be > 0",
                 request->name);
        return BM_ERR_ARG;
    }

    @autoreleasepool {
        bm_status rc = BM_OK;
        if (kind != CVS_CPU_KM_ASSIGN_F64) {
            rc = cvs_open_metal(message, message_size);
            if (rc != BM_OK) {
                return rc;
            }
        }

        cvs_state *st = (cvs_state *)calloc(1u, sizeof *st);
        if (st == NULL) {
            return BM_ERR_MEMORY;
        }
        st->kind = kind;
        st->n = n;
        st->k = k;
        st->d = d;
        st->corrupt = request->corrupt;

        if (kind != CVS_CPU_KM_ASSIGN_F64) {
            bm_cluster_mode mode =
                (kind == CVS_HETERO_KM_FIT_F32 ||
                 kind == CVS_HETERO_GMM_EM_F32)
                    ? BM_CLUSTER_HETERO
                    : BM_CLUSTER_GPU;
            rc = bm_gpu_cluster_create((__bridge void *)g_cvs_dev,
                                       (__bridge void *)g_cvs_q, mode, &st->ctx,
                                       message, message_size);
            if (rc != BM_OK) {
                cvs_release(st);
                return rc;
            }
        }

        // 1. Allocate per-side inputs/outputs, build pure-double reference,
        //    pre-build Apple MPSGraph & Accelerate plans strictly outside time!
        if (kind == CVS_GPU_KM_ASSIGN_F32 || kind == CVS_HETERO_KM_FIT_F32) {
            const size_t xb = (size_t)n * d * sizeof(float);
            const size_t cb = (size_t)k * d * sizeof(float);
            const size_t lb = (size_t)n * sizeof(uint32_t);
            for (int s = 0; s < 2; s++) {
                st->bx[s] = alloc_shared_buf(xb);
                st->bci[s] = alloc_shared_buf(cb);
                st->bl[s] = alloc_shared_buf(lb);
                if (kind == CVS_HETERO_KM_FIT_F32) {
                    st->bco[s] = alloc_shared_buf(cb);
                }
                if (st->bx[s] == nil || st->bci[s] == nil || st->bl[s] == nil ||
                    (kind == CVS_HETERO_KM_FIT_F32 && st->bco[s] == nil)) {
                    cvs_release(st);
                    return BM_ERR_MEMORY;
                }
            }
            gen_clustered_f32(n, k, d, 0x10401ull ^ ((uint64_t)n << 16) ^ k,
                              (float *)st->bx[VS_OURS].contents,
                              (float *)st->bci[VS_OURS].contents);
            memcpy(st->bx[VS_BASE].contents, st->bx[VS_OURS].contents, xb);
            memcpy(st->bci[VS_BASE].contents, st->bci[VS_OURS].contents, cb);

            st->ref_lbl = (uint32_t *)malloc(lb);
            if (st->ref_lbl == NULL) {
                cvs_release(st);
                return BM_ERR_MEMORY;
            }
            if (kind == CVS_GPU_KM_ASSIGN_F32) {
                ref_km_assign_f32_to_d(
                    n, k, d, (const float *)st->bx[VS_OURS].contents,
                    (const float *)st->bci[VS_OURS].contents, st->ref_lbl,
                    NULL);
                build_mpsg_kmeans_assign(st);
                pair->bytes = (double)(xb + cb + lb);
                pair->flops = 2.0 * (double)n * (double)k * (double)d;
            } else {
                st->ref_c = (double *)malloc((size_t)k * d * sizeof(double));
                if (st->ref_c == NULL) {
                    cvs_release(st);
                    return BM_ERR_MEMORY;
                }
                ref_km_fit_f32_to_d(
                    n, k, d, (const float *)st->bx[VS_OURS].contents,
                    (const float *)st->bci[VS_OURS].contents, CVS_FIT_ITERS,
                    st->ref_c, st->ref_lbl);
                build_mpsg_kmeans_fit(st);
                pair->bytes = (double)(CVS_FIT_ITERS + 1u) * (double)(xb + cb) +
                              (double)(cb + lb);
                pair->flops = (double)(CVS_FIT_ITERS + 1u) * 2.0 * (double)n *
                              (double)k * (double)d;
            }

            // Pre-allocate Accelerate scratch.
            st->acc_chunk_b = (n < 2048u) ? n : 2048u;
            st->acc_dist_f32 =
                (float *)malloc((size_t)st->acc_chunk_b * k * sizeof(float));
            st->acc_cn2_f32 = (float *)malloc((size_t)k * sizeof(float));
            if (kind == CVS_HETERO_KM_FIT_F32) {
                st->acc_t_sums = (double *)malloc(
                    CVS_CPU_THREADS * (size_t)k * d * sizeof(double));
                st->acc_t_cnts = (uint64_t *)malloc(
                    CVS_CPU_THREADS * (size_t)k * sizeof(uint64_t));
            }
            if ((uint64_t)n * k <= 67108864ull) {
                st->acc_full_dist_f32 =
                    (float *)malloc((size_t)n * k * sizeof(float));
                st->acc_full_ok = (st->acc_full_dist_f32 != NULL);
            }

            st->cands[st->cand_count] = CC_MPSG_L1;
            st->cand_names[st->cand_count++] = "mpsg.L1";
            st->cands[st->cand_count] = CC_MPSG_L0;
            st->cand_names[st->cand_count++] = "mpsg.L0";
            if (st->ex_l1 != nil) {
                st->cands[st->cand_count] = CC_MPSG_EX_L1;
                st->cand_names[st->cand_count++] = "mpsg.exL1";
            }
            if (st->ex_l0 != nil) {
                st->cands[st->cand_count] = CC_MPSG_EX_L0;
                st->cand_names[st->cand_count++] = "mpsg.exL0";
            }
            st->cands[st->cand_count] = CC_ACC_CHUNK;
            st->cand_names[st->cand_count++] = "acc.chunk";
            if (st->acc_full_ok) {
                st->cands[st->cand_count] = CC_ACC_FULL;
                st->cand_names[st->cand_count++] = "acc.full";
            }
        } else if (kind == CVS_CPU_KM_ASSIGN_F64) {
            const size_t xb = (size_t)n * d * sizeof(double);
            const size_t cb = (size_t)k * d * sizeof(double);
            const size_t lb = (size_t)n * sizeof(uint32_t);
            const size_t mb = (size_t)n * sizeof(double);
            for (int s = 0; s < 2; s++) {
                st->xd[s] = (double *)malloc(xb);
                st->cd[s] = (double *)malloc(cb);
                st->lbl64[s] = (uint32_t *)malloc(lb);
                st->md64[s] = (double *)malloc(mb);
                if (!st->xd[s] || !st->cd[s] || !st->lbl64[s] || !st->md64[s]) {
                    cvs_release(st);
                    return BM_ERR_MEMORY;
                }
            }
            gen_clustered_f64(n, k, d, 0x10464ull ^ ((uint64_t)n << 16) ^ k,
                              st->xd[VS_OURS], st->cd[VS_OURS]);
            memcpy(st->xd[VS_BASE], st->xd[VS_OURS], xb);
            memcpy(st->cd[VS_BASE], st->cd[VS_OURS], cb);

            st->ref_lbl = (uint32_t *)malloc(lb);
            st->ref_md = (double *)malloc(mb);
            if (!st->ref_lbl || !st->ref_md) {
                cvs_release(st);
                return BM_ERR_MEMORY;
            }
            ref_km_assign_f64(n, k, d, st->xd[VS_OURS], st->cd[VS_OURS],
                              st->ref_lbl, st->ref_md);

            st->acc_chunk_b = (n < 1024u) ? n : 1024u;
            st->acc_dist_f64 =
                (double *)malloc((size_t)st->acc_chunk_b * k * sizeof(double));
            st->acc_xn2_f64 = (double *)malloc(mb);
            st->acc_cn2_f64 = (double *)malloc((size_t)k * sizeof(double));
            if ((uint64_t)n * k <= 33554432ull) {
                st->acc_full_dist_f64 =
                    (double *)malloc((size_t)n * k * sizeof(double));
                st->acc_full_ok = (st->acc_full_dist_f64 != NULL);
            }
            st->cands[st->cand_count] = CC_ACC_CHUNK;
            st->cand_names[st->cand_count++] = "acc.chunk";
            if (st->acc_full_ok) {
                st->cands[st->cand_count] = CC_ACC_FULL;
                st->cand_names[st->cand_count++] = "acc.full";
            }
            pair->bytes = (double)(xb + cb + lb + mb);
            pair->flops = 2.0 * (double)n * (double)k * (double)d;
        } else if (kind == CVS_GPU_GMM_EM_F32 ||
                   kind == CVS_HETERO_GMM_EM_F32) {
            const size_t xb = (size_t)n * d * sizeof(float);
            const size_t wb = (size_t)k * sizeof(float);
            const size_t mb = (size_t)k * d * sizeof(float);
            for (int s = 0; s < 2; s++) {
                st->bx[s] = alloc_shared_buf(xb);
                st->bwi[s] = alloc_shared_buf(wb);
                st->bmi[s] = alloc_shared_buf(mb);
                st->bvi[s] = alloc_shared_buf(mb);
                st->bwo[s] = alloc_shared_buf(wb);
                st->bmo[s] = alloc_shared_buf(mb);
                st->bvo[s] = alloc_shared_buf(mb);
                if (!st->bx[s] || !st->bwi[s] || !st->bmi[s] || !st->bvi[s] ||
                    !st->bwo[s] || !st->bmo[s] || !st->bvo[s]) {
                    cvs_release(st);
                    return BM_ERR_MEMORY;
                }
            }
            gen_clustered_f32(n, k, d, 0x10477ull ^ ((uint64_t)n << 16) ^ k,
                              (float *)st->bx[VS_OURS].contents,
                              (float *)st->bmi[VS_OURS].contents);
            float *wi = (float *)st->bwi[VS_OURS].contents;
            float *vi = (float *)st->bvi[VS_OURS].contents;
            for (uint32_t c = 0u; c < k; c++) {
                wi[c] = 1.0f / (float)k;
            }
            for (size_t i = 0u; i < (size_t)k * d; i++) {
                vi[i] = 1.1f;
            }
            memcpy(st->bx[VS_BASE].contents, st->bx[VS_OURS].contents, xb);
            memcpy(st->bwi[VS_BASE].contents, wi, wb);
            memcpy(st->bmi[VS_BASE].contents, st->bmi[VS_OURS].contents, mb);
            memcpy(st->bvi[VS_BASE].contents, vi, mb);

            st->ref_w = (double *)malloc((size_t)k * sizeof(double));
            st->ref_m = (double *)malloc((size_t)k * d * sizeof(double));
            st->ref_v = (double *)malloc((size_t)k * d * sizeof(double));
            if (!st->ref_w || !st->ref_m || !st->ref_v) {
                cvs_release(st);
                return BM_ERR_MEMORY;
            }
            st->ref_ll = ref_gmm_step_f32_to_d(
                n, k, d, (const float *)st->bx[VS_OURS].contents, wi,
                (const float *)st->bmi[VS_OURS].contents, vi, CVS_GMM_REG,
                st->ref_w, st->ref_m, st->ref_v);

            build_mpsg_gmm_em(st);
            st->acc_chunk_b = (n < 4096u) ? n : 4096u;
            st->acc_x2_f32 =
                (float *)malloc((size_t)st->acc_chunk_b * d * sizeof(float));
            st->acc_inv_v = (float *)malloc(mb);
            st->acc_mu_iv = (float *)malloc(mb);
            st->acc_ck = (float *)malloc(wb);
            st->acc_gmm_lp =
                (float *)malloc((size_t)st->acc_chunk_b * k * sizeof(float));
            st->acc_gmm_s1 = (float *)malloc(mb);
            st->acc_gmm_s2 = (float *)malloc(mb);
            st->acc_gmm_nk = (double *)malloc((size_t)k * sizeof(double));
            st->acc_gmm_ds1 = (double *)malloc((size_t)k * d * sizeof(double));
            st->acc_gmm_ds2 = (double *)malloc((size_t)k * d * sizeof(double));

            st->cands[st->cand_count] = CC_MPSG_L1;
            st->cand_names[st->cand_count++] = "mpsg.L1";
            st->cands[st->cand_count] = CC_MPSG_L0;
            st->cand_names[st->cand_count++] = "mpsg.L0";
            if (st->ex_l1 != nil) {
                st->cands[st->cand_count] = CC_MPSG_EX_L1;
                st->cand_names[st->cand_count++] = "mpsg.exL1";
            }
            if (st->ex_l0 != nil) {
                st->cands[st->cand_count] = CC_MPSG_EX_L0;
                st->cand_names[st->cand_count++] = "mpsg.exL0";
            }
            st->cands[st->cand_count] = CC_ACC_CBLAS;
            st->cand_names[st->cand_count++] = "acc.cblas";

            pair->bytes = (double)(xb + 2u * wb + 4u * mb);
            pair->flops = 8.0 * (double)n * (double)k * (double)d;
        } else {
            // CVS_GPU_LOGREG_F32
            const size_t xb = (size_t)n * d * sizeof(float);
            const size_t yb = (size_t)n * sizeof(float);
            const size_t wb = (size_t)d * sizeof(float);
            for (int s = 0; s < 2; s++) {
                st->bx[s] = alloc_shared_buf(xb);
                st->by[s] = alloc_shared_buf(yb);
                st->bw[s] = alloc_shared_buf(wb);
                st->bgw[s] = alloc_shared_buf(wb);
                st->bsc[s] = alloc_shared_buf(2u * sizeof(float));
                if (!st->bx[s] || !st->by[s] || !st->bw[s] || !st->bgw[s] ||
                    !st->bsc[s]) {
                    cvs_release(st);
                    return BM_ERR_MEMORY;
                }
            }
            gen_logreg_f32(n, d, 0x10499ull ^ ((uint64_t)n << 16) ^ d,
                           (float *)st->bx[VS_OURS].contents,
                           (float *)st->by[VS_OURS].contents,
                           (float *)st->bw[VS_OURS].contents);
            memcpy(st->bx[VS_BASE].contents, st->bx[VS_OURS].contents, xb);
            memcpy(st->by[VS_BASE].contents, st->by[VS_OURS].contents, yb);
            memcpy(st->bw[VS_BASE].contents, st->bw[VS_OURS].contents, wb);

            st->ref_gw = (double *)malloc((size_t)d * sizeof(double));
            if (st->ref_gw == NULL) {
                cvs_release(st);
                return BM_ERR_MEMORY;
            }
            st->ref_loss = ref_logreg_f32_to_d(
                n, d, (const float *)st->bx[VS_OURS].contents,
                (const float *)st->by[VS_OURS].contents,
                (const float *)st->bw[VS_OURS].contents, CVS_LR_BIAS,
                CVS_LR_LAMBDA, st->ref_gw, &st->ref_gb);

            build_mpsg_logreg(st);
            st->acc_z = (float *)malloc(yb);
            st->acc_r = (float *)malloc(yb);
            st->acc_tmp = (float *)malloc(yb);
            st->acc_t_gw = (float *)malloc(CVS_CPU_THREADS * wb);
            st->acc_t_l = (double *)malloc(CVS_CPU_THREADS * sizeof(double));
            st->acc_t_gb = (double *)malloc(CVS_CPU_THREADS * sizeof(double));

            st->cands[st->cand_count] = CC_MPSG_L1;
            st->cand_names[st->cand_count++] = "mpsg.L1";
            st->cands[st->cand_count] = CC_MPSG_L0;
            st->cand_names[st->cand_count++] = "mpsg.L0";
            if (st->ex_l1 != nil) {
                st->cands[st->cand_count] = CC_MPSG_EX_L1;
                st->cand_names[st->cand_count++] = "mpsg.exL1";
            }
            if (st->ex_l0 != nil) {
                st->cands[st->cand_count] = CC_MPSG_EX_L0;
                st->cand_names[st->cand_count++] = "mpsg.exL0";
            }
            st->cands[st->cand_count] = CC_ACC_SGEMV;
            st->cand_names[st->cand_count++] = "acc.sgemv";
            st->cands[st->cand_count] = CC_ACC_GCD;
            st->cand_names[st->cand_count++] = "acc.gcd";

            pair->bytes = (double)(xb + yb + 2u * wb + 8u);
            pair->flops = 4.0 * (double)n * (double)d + 12.0 * (double)n;
        }

        // 2. Verify & trial EVERY base candidate.
        int best_ci = -1;
        int best_gpu_ci = -1;
        double best_shown = INFINITY;
        double best_gpu_shown = INFINITY;
        size_t used = 0u;
        int printed_any = 0;
        pair->trials[0] = '\0';

        for (int ci = 0; ci < st->cand_count; ci++) {
            int cpass = 0;
            char ctxt[sizeof pair->check[0]] = "";
            zero_side_output(st, VS_BASE);
            uint64_t vt0 = bm_cpu_now_ns();
            rc = run_base_once(st, ci, 0);
            double first_ns = (double)(bm_cpu_now_ns() - vt0);
            if (rc == BM_OK) {
                verify_side(st, VS_BASE, &cpass, ctxt, sizeof ctxt);
            }
            if (rc != BM_OK || !cpass) {
                continue;
            }
            double ns = INFINITY;
            if (trial_base_cand(st, ci, 0, first_ns, &ns) != BM_OK ||
                !isfinite(ns) || ns <= 0.0) {
                continue;
            }
            double sh = shown_4g(ns);
            size_t need = strlen(st->cand_names[ci]) + 18u;
            if (used + need < sizeof pair->trials) {
                used += (size_t)snprintf(pair->trials + used,
                                         sizeof pair->trials - used,
                                         "%s%s=%.4g", printed_any ? " " : "",
                                         st->cand_names[ci], ns);
                printed_any = 1;
                if (sh < best_shown) {
                    best_shown = sh;
                    best_ci = ci;
                }
                if (is_gpu_cand(st->cands[ci]) && sh < best_gpu_shown) {
                    best_gpu_shown = sh;
                    best_gpu_ci = ci;
                }
            }
        }

        if (best_ci < 0) {
            cvs_release(st);
            snprintf(message, message_size,
                     "%s: no baseline candidate passed verification",
                     request->name);
            return BM_ERR_GPU;
        }

        // Symmetric MTLSharedEvent .ev spin-wait trial on winning GPU baseline.
        st->base_idx = best_ci;
        st->base_use_event = 0;
        if (best_gpu_ci >= 0 && isfinite(best_gpu_shown)) {
            double ev_ns = INFINITY;
            if (trial_base_cand(st, best_gpu_ci, 1, best_gpu_shown, &ev_ns) ==
                    BM_OK &&
                isfinite(ev_ns) && ev_ns > 0.0) {
                char ev_tok[64];
                snprintf(ev_tok, sizeof ev_tok, "%s.ev",
                         st->cand_names[best_gpu_ci]);
                size_t need = strlen(ev_tok) + 18u;
                if (used + need < sizeof pair->trials) {
                    used += (size_t)snprintf(pair->trials + used,
                                             sizeof pair->trials - used,
                                             " %s=%.4g", ev_tok, ev_ns);
                    if (shown_4g(ev_ns) < best_shown) {
                        best_shown = shown_4g(ev_ns);
                        st->base_idx = best_gpu_ci;
                        st->base_use_event = 1;
                    }
                }
            }
        }

        if (st->base_use_event) {
            snprintf(pair->base_call, sizeof pair->base_call, "%s.ev",
                     st->cand_names[st->base_idx]);
        } else {
            snprintf(pair->base_call, sizeof pair->base_call, "%s",
                     st->cand_names[st->base_idx]);
        }

        // Final 100%-verified run of winning base candidate.
        zero_side_output(st, VS_BASE);
        rc = run_base_once(st, st->base_idx, st->base_use_event);
        if (rc != BM_OK) {
            cvs_release(st);
            return rc;
        }
        verify_side(st, VS_BASE, &pair->check_pass[VS_BASE],
                    pair->check[VS_BASE], sizeof pair->check[VS_BASE]);

        // 3. Pre-calibrate HETERO calls 0..3 strictly outside timing, then run
        //    and verify 100% of baremetal outputs.
        if (kind == CVS_HETERO_KM_FIT_F32 || kind == CVS_HETERO_GMM_EM_F32) {
            for (int w = 0; w < 4; w++) {
                rc = run_ours_once(st);
                if (rc != BM_OK) {
                    cvs_release(st);
                    return rc;
                }
            }
        }
        zero_side_output(st, VS_OURS);
        uint64_t ot0 = bm_cpu_now_ns();
        rc = run_ours_once(st);
        uint64_t ours_ns = bm_cpu_now_ns() - ot0;
        if (rc != BM_OK) {
            cvs_release(st);
            return rc;
        }
        verify_side(st, VS_OURS, &pair->check_pass[VS_OURS],
                    pair->check[VS_OURS], sizeof pair->check[VS_OURS]);

        // 4. --corrupt ours / --corrupt base fault-injection verification.
        if (st->corrupt == VS_OURS || st->corrupt == VS_BASE) {
            int cs = st->corrupt;
            if (kind == CVS_GPU_KM_ASSIGN_F32) {
                ((uint32_t *)st->bl[cs].contents)[0] ^= 1u;
            } else if (kind == CVS_HETERO_KM_FIT_F32) {
                ((float *)st->bco[cs].contents)[0] = NAN;
            } else if (kind == CVS_CPU_KM_ASSIGN_F64) {
                st->md64[cs][0] = NAN;
            } else if (kind == CVS_GPU_GMM_EM_F32 ||
                       kind == CVS_HETERO_GMM_EM_F32) {
                ((float *)st->bmo[cs].contents)[0] = NAN;
            } else {
                ((float *)st->bgw[cs].contents)[0] = NAN;
            }
            verify_side(st, cs, &pair->check_pass[cs], pair->check[cs],
                        sizeof pair->check[cs]);
        }

        uint32_t calls = 1u;
        if (ours_ns > 0ull && ours_ns < 500000ull) {
            calls = (uint32_t)(1000000ull / ours_ns);
            if (calls > 16u) {
                calls = 16u;
            }
            if (calls < 1u) {
                calls = 1u;
            }
        }
        st->calls = calls;
        pair->state = st;
        pair->sample = cvs_sample;
        pair->release = cvs_release;
        pair->calls = calls;
    }
    return BM_OK;
}
