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

#include <baremetal/knn.h>
#include <baremetal/status.h>
#include <baremetal/timing.h>

#define KNN_VS_SPIN_TIMEOUT_NS 15000000000ull
#define KNN_VS_MAX_CANDS 6
#define KNN_VS_MAX_REF_ROWS 16u
#define KNN_VS_GPU_CHUNK_BYTES (32ull * 1024ull * 1024ull)
#define KNN_VS_CPU_CHUNK_BYTES (8ull * 1024ull * 1024ull)

typedef enum knn_cand_kind {
    KNN_CAND_CBLAS = 0,
    KNN_CAND_MPS_MM = 1,
    KNN_CAND_MPSG_L1 = 2,
    KNN_CAND_MPSG_L0 = 3,
    KNN_CAND_MPSG_EX_L1 = 4,
    KNN_CAND_MPSG_EX_L0 = 5,
} knn_cand_kind;

static id<MTLDevice> g_knn_dev;
static id<MTLCommandQueue> g_knn_queue;
static id<MTLSharedEvent> g_knn_ev;
static uint64_t g_knn_sig;

static bm_status open_metal(char *message, size_t message_size)
{
    if (g_knn_dev != nil) {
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
    g_knn_dev = dev;
    g_knn_queue = q;
    g_knn_ev = ev;
    return BM_OK;
}

static uint64_t splitmix64(uint64_t *s)
{
    uint64_t z = (*s += 0x9E3779B97F4A7C15ull);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}

static inline uint16_t f32_to_f16_bits(float v)
{
    __fp16 h = (__fp16)v;
    uint16_t b = 0u;
    memcpy(&b, &h, sizeof b);
    return b;
}

static void fill_vectors(void *dst, size_t n, bm_knn_dtype dt, uint64_t seed)
{
    const size_t nblocks = (n >= 65536u) ? 10u : 1u;
    dispatch_apply(nblocks, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
                   ^(size_t blk) {
                       size_t lo = (blk * n) / nblocks;
                       size_t hi = ((blk + 1u) * n) / nblocks;
                       uint64_t s = seed ^ ((uint64_t)(blk + 1u) *
                                            0xD6E8FEB86659FD93ull);
                       if (dt == BM_KNN_F16) {
                           uint16_t *p = (uint16_t *)dst;
                           for (size_t i = lo; i < hi; i++) {
                               int32_t v =
                                   (int32_t)(splitmix64(&s) >> 54) - 512;
                               p[i] = f32_to_f16_bits((float)v * 0.0009765625f);
                           }
                       } else {
                           float *p = (float *)dst;
                           for (size_t i = lo; i < hi; i++) {
                               int32_t v =
                                   (int32_t)(splitmix64(&s) >> 50) - 8192;
                               p[i] = (float)v * 0.00006103515625f;
                           }
                       }
                   });
}

static int cmp_double(const void *a, const void *b)
{
    double x = *(const double *)a;
    double y = *(const double *)b;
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

static bm_status wait_mtl_cb(id<MTLCommandBuffer> cb, int use_event)
{
    if (use_event) {
        uint64_t sig = ++g_knn_sig;
        [cb encodeSignalEvent:g_knn_ev value:sig];
        [cb commit];
        uint64_t t0 = bm_cpu_now_ns();
        while (g_knn_ev.signaledValue < sig) {
            __asm__ volatile("yield");
            if (bm_cpu_now_ns() - t0 > KNN_VS_SPIN_TIMEOUT_NS) {
                [cb waitUntilCompleted];
                break;
            }
        }
        return cb.status == MTLCommandBufferStatusError ? BM_ERR_GPU : BM_OK;
    }
    [cb commit];
    [cb waitUntilCompleted];
    return cb.status == MTLCommandBufferStatusError ? BM_ERR_GPU : BM_OK;
}

static bm_status wait_mps_cb(MPSCommandBuffer *mcb, int use_event)
{
    if (use_event) {
        uint64_t sig = ++g_knn_sig;
        [mcb encodeSignalEvent:g_knn_ev value:sig];
        [mcb commit];
        uint64_t t0 = bm_cpu_now_ns();
        while (g_knn_ev.signaledValue < sig) {
            __asm__ volatile("yield");
            if (bm_cpu_now_ns() - t0 > KNN_VS_SPIN_TIMEOUT_NS) {
                [mcb waitUntilCompleted];
                break;
            }
        }
        return mcb.status == MTLCommandBufferStatusError ? BM_ERR_GPU : BM_OK;
    }
    [mcb commit];
    [mcb waitUntilCompleted];
    return mcb.status == MTLCommandBufferStatusError ? BM_ERR_GPU : BM_OK;
}

static int is_gpu_cand(knn_cand_kind k)
{
    return k != KNN_CAND_CBLAS;
}

static int is_mpsg_cand(knn_cand_kind k)
{
    return k == KNN_CAND_MPSG_L1 || k == KNN_CAND_MPSG_L0 ||
           k == KNN_CAND_MPSG_EX_L1 || k == KNN_CAND_MPSG_EX_L0;
}

// ============================================================================
// Fast Top-K Binary Heap & NEON Epilogue Helpers (for Apple cblas & mps.mm)
// ============================================================================

static inline int knn_better_f32(float sa, uint32_t ia, float sb, uint32_t ib,
                                 int is_min)
{
    if (is_min) {
        return (sa < sb) || (sa == sb && ia < ib);
    }
    return (sa > sb) || (sa == sb && ia < ib);
}

static inline int knn_worse_f32(float sa, uint32_t ia, float sb, uint32_t ib,
                                int is_min)
{
    return knn_better_f32(sb, ib, sa, ia, is_min);
}

static inline void heap_init(float *hs, uint32_t *hi, uint32_t k, int is_min)
{
    const float sent = is_min ? INFINITY : -INFINITY;
    for (uint32_t i = 0u; i < k; i++) {
        hs[i] = sent;
        hi[i] = UINT32_MAX;
    }
}

static inline void heap_push_replace(float *hs, uint32_t *hi, uint32_t k,
                                     float s, uint32_t idx, int is_min)
{
    if (!knn_better_f32(s, idx, hs[0], hi[0], is_min)) {
        return;
    }
    uint32_t cur = 0u;
    for (;;) {
        uint32_t l = cur * 2u + 1u;
        if (l >= k) {
            break;
        }
        uint32_t w = l;
        uint32_t r = l + 1u;
        if (r < k && knn_worse_f32(hs[r], hi[r], hs[l], hi[l], is_min)) {
            w = r;
        }
        if (!knn_worse_f32(hs[w], hi[w], s, idx, is_min)) {
            break;
        }
        hs[cur] = hs[w];
        hi[cur] = hi[w];
        cur = w;
    }
    hs[cur] = s;
    hi[cur] = idx;
}

static inline void heap_finalize_sorted(float *hs, uint32_t *hi, uint32_t k,
                                        int is_min)
{
    for (uint32_t end = k; end > 1u; end--) {
        uint32_t last = end - 1u;
        float rs = hs[0];
        uint32_t ri = hi[0];
        float s = hs[last];
        uint32_t ix = hi[last];
        hs[last] = (rs == 0.0f) ? 0.0f : rs;
        hi[last] = ri;
        uint32_t cur = 0u;
        for (;;) {
            uint32_t l = cur * 2u + 1u;
            if (l >= last) {
                break;
            }
            uint32_t w = l;
            uint32_t r = l + 1u;
            if (r < last && knn_worse_f32(hs[r], hi[r], hs[l], hi[l], is_min)) {
                w = r;
            }
            if (!knn_worse_f32(hs[w], hi[w], s, ix, is_min)) {
                break;
            }
            hs[cur] = hs[w];
            hi[cur] = hi[w];
            cur = w;
        }
        hs[cur] = s;
        hi[cur] = ix;
    }
    if (k > 0u && hs[0] == 0.0f) {
        hs[0] = 0.0f;
    }
}

static float direct_l2_row(const void *q_row, const void *d_row, uint32_t dim,
                           bm_knn_dtype dt)
{
    float32x4_t a0 = vdupq_n_f32(0.0f);
    float32x4_t a1 = vdupq_n_f32(0.0f);
    uint32_t t = 0u;
    if (dt == BM_KNN_F16) {
        const __fp16 *qp = (const __fp16 *)q_row;
        const __fp16 *dp = (const __fp16 *)d_row;
        for (; t + 8u <= dim; t += 8u) {
            float32x4_t q0 = vcvt_f32_f16(vld1_f16(qp + t));
            float32x4_t d0 = vcvt_f32_f16(vld1_f16(dp + t));
            float32x4_t df0 = vsubq_f32(q0, d0);
            a0 = vfmaq_f32(a0, df0, df0);
            float32x4_t q1 = vcvt_f32_f16(vld1_f16(qp + t + 4u));
            float32x4_t d1 = vcvt_f32_f16(vld1_f16(dp + t + 4u));
            float32x4_t df1 = vsubq_f32(q1, d1);
            a1 = vfmaq_f32(a1, df1, df1);
        }
        float sum = vaddvq_f32(vaddq_f32(a0, a1));
        for (; t < dim; t++) {
            float df = (float)qp[t] - (float)dp[t];
            sum = fmaf(df, df, sum);
        }
        return sum <= 0.0f ? 0.0f : sum;
    }
    const float *qp = (const float *)q_row;
    const float *dp = (const float *)d_row;
    for (; t + 8u <= dim; t += 8u) {
        float32x4_t df0 = vsubq_f32(vld1q_f32(qp + t), vld1q_f32(dp + t));
        a0 = vfmaq_f32(a0, df0, df0);
        float32x4_t df1 =
            vsubq_f32(vld1q_f32(qp + t + 4u), vld1q_f32(dp + t + 4u));
        a1 = vfmaq_f32(a1, df1, df1);
    }
    float sum = vaddvq_f32(vaddq_f32(a0, a1));
    for (; t < dim; t++) {
        float df = qp[t] - dp[t];
        sum = fmaf(df, df, sum);
    }
    return sum <= 0.0f ? 0.0f : sum;
}

static void compute_norms_parallel(const void *vecs, uint32_t count,
                                   uint32_t dim, uint32_t stride_elems,
                                   bm_knn_dtype dt, float *norm2_out,
                                   float *inv_norm_out)
{
    const size_t nblk = (count >= 4096u) ? 10u : 1u;
    const size_t eb = (dt == BM_KNN_F16) ? 2u : 4u;
    dispatch_apply(nblk, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
                   ^(size_t blk) {
                       uint32_t lo = (uint32_t)(((size_t)blk * count) / nblk);
                       uint32_t hi =
                           (uint32_t)((((size_t)blk + 1u) * count) / nblk);
                       for (uint32_t r = lo; r < hi; r++) {
                           const uint8_t *row = (const uint8_t *)vecs +
                                                (size_t)r * stride_elems * eb;
                           float32x4_t a0 = vdupq_n_f32(0.0f);
                           float32x4_t a1 = vdupq_n_f32(0.0f);
                           uint32_t t = 0u;
                           float s = 0.0f;
                           if (dt == BM_KNN_F16) {
                               const __fp16 *p = (const __fp16 *)row;
                               for (; t + 8u <= dim; t += 8u) {
                                   float32x4_t v0 =
                                       vcvt_f32_f16(vld1_f16(p + t));
                                   float32x4_t v1 =
                                       vcvt_f32_f16(vld1_f16(p + t + 4u));
                                   a0 = vfmaq_f32(a0, v0, v0);
                                   a1 = vfmaq_f32(a1, v1, v1);
                               }
                               s = vaddvq_f32(vaddq_f32(a0, a1));
                               for (; t < dim; t++) {
                                   float v = (float)p[t];
                                   s = fmaf(v, v, s);
                               }
                           } else {
                               const float *p = (const float *)row;
                               for (; t + 8u <= dim; t += 8u) {
                                   float32x4_t v0 = vld1q_f32(p + t);
                                   float32x4_t v1 = vld1q_f32(p + t + 4u);
                                   a0 = vfmaq_f32(a0, v0, v0);
                                   a1 = vfmaq_f32(a1, v1, v1);
                               }
                               s = vaddvq_f32(vaddq_f32(a0, a1));
                               for (; t < dim; t++) {
                                   float v = p[t];
                                   s = fmaf(v, v, s);
                               }
                           }
                           if (norm2_out != NULL) {
                               norm2_out[r] = s;
                           }
                           if (inv_norm_out != NULL) {
                               inv_norm_out[r] =
                                   (s > 0.0f) ? (1.0f / sqrtf(s)) : 0.0f;
                           }
                       }
                   });
}

// Fast NEON threshold-rejecting Top-K scan of one query row's dot-product slice
static void scan_dots_row_neon(const float *dots, uint32_t col_start,
                               uint32_t col_len, uint32_t k,
                               bm_knn_metric metric, float q_aux,
                               const float *db_aux, float *hs, uint32_t *hi)
{
    uint32_t j = 0u;
    if (metric == BM_KNN_IP) {
        for (; j + 8u <= col_len; j += 8u) {
            float32x4_t v0 = vld1q_f32(dots + j);
            float32x4_t v1 = vld1q_f32(dots + j + 4u);
            float mx = vmaxvq_f32(vmaxq_f32(v0, v1));
            if (mx >= hs[0]) {
                float tmp[8];
                vst1q_f32(tmp, v0);
                vst1q_f32(tmp + 4, v1);
                for (uint32_t u = 0u; u < 8u; u++) {
                    if (tmp[u] >= hs[0]) {
                        heap_push_replace(hs, hi, k, tmp[u], col_start + j + u,
                                          0);
                    }
                }
            }
        }
        for (; j < col_len; j++) {
            float s = dots[j];
            if (s >= hs[0]) {
                heap_push_replace(hs, hi, k, s, col_start + j, 0);
            }
        }
    } else if (metric == BM_KNN_COSINE) {
        float32x4_t vq = vdupq_n_f32(q_aux);
        for (; j + 8u <= col_len; j += 8u) {
            float32x4_t v0 = vmulq_f32(
                vmulq_f32(vld1q_f32(dots + j), vq), vld1q_f32(db_aux + j));
            float32x4_t v1 =
                vmulq_f32(vmulq_f32(vld1q_f32(dots + j + 4u), vq),
                          vld1q_f32(db_aux + j + 4u));
            float mx = vmaxvq_f32(vmaxq_f32(v0, v1));
            if (mx >= hs[0]) {
                float tmp[8];
                vst1q_f32(tmp, v0);
                vst1q_f32(tmp + 4, v1);
                for (uint32_t u = 0u; u < 8u; u++) {
                    if (tmp[u] >= hs[0]) {
                        heap_push_replace(hs, hi, k, tmp[u], col_start + j + u,
                                          0);
                    }
                }
            }
        }
        for (; j < col_len; j++) {
            float s = dots[j] * q_aux * db_aux[j];
            if (s >= hs[0]) {
                heap_push_replace(hs, hi, k, s, col_start + j, 0);
            }
        }
    } else {
        float32x4_t vq = vdupq_n_f32(q_aux);
        float32x4_t vm2 = vdupq_n_f32(-2.0f);
        float32x4_t vz = vdupq_n_f32(0.0f);
        for (; j + 8u <= col_len; j += 8u) {
            float32x4_t d0 = vmaxq_f32(
                vz, vfmaq_f32(vaddq_f32(vq, vld1q_f32(db_aux + j)), vm2,
                              vld1q_f32(dots + j)));
            float32x4_t d1 = vmaxq_f32(
                vz, vfmaq_f32(vaddq_f32(vq, vld1q_f32(db_aux + j + 4u)), vm2,
                              vld1q_f32(dots + j + 4u)));
            float mn = vminvq_f32(vminq_f32(d0, d1));
            if (mn <= hs[0]) {
                float tmp[8];
                vst1q_f32(tmp, d0);
                vst1q_f32(tmp + 4, d1);
                for (uint32_t u = 0u; u < 8u; u++) {
                    if (tmp[u] <= hs[0]) {
                        heap_push_replace(hs, hi, k, tmp[u], col_start + j + u,
                                          1);
                    }
                }
            }
        }
        for (; j < col_len; j++) {
            float d = fmaf(-2.0f, dots[j], q_aux + db_aux[j]);
            if (d < 0.0f) {
                d = 0.0f;
            }
            if (d <= hs[0]) {
                heap_push_replace(hs, hi, k, d, col_start + j, 1);
            }
        }
    }
}

// ============================================================================
// Pure-Double Reference & Strict bound=acc_f32 Verification
// ============================================================================

typedef struct knn_ref_data {
    uint32_t sample_count;
    uint32_t rows[KNN_VS_MAX_REF_ROWS];
    double *scores; // [sample_count, K]
    uint32_t *indices;
    double *tols;
} knn_ref_data;

static double exact_pair_score_f64(const void *q_row, const void *d_row,
                                   uint32_t dim, bm_knn_dtype dt,
                                   bm_knn_metric metric, double *tol_out)
{
    double dot = 0.0, abs_dot = 0.0, qn2 = 0.0, dn2 = 0.0, l2 = 0.0;
    uint32_t t = 0u;
    float64x2_t vdot = vdupq_n_f64(0.0);
    float64x2_t vabs = vdupq_n_f64(0.0);
    float64x2_t vqn2 = vdupq_n_f64(0.0);
    float64x2_t vdn2 = vdupq_n_f64(0.0);
    float64x2_t vl2 = vdupq_n_f64(0.0);
    if (dt == BM_KNN_F16) {
        const __fp16 *qp = (const __fp16 *)q_row;
        const __fp16 *dp = (const __fp16 *)d_row;
        for (; t + 4u <= dim; t += 4u) {
            float32x4_t qf = vcvt_f32_f16(vld1_f16(qp + t));
            float32x4_t df = vcvt_f32_f16(vld1_f16(dp + t));
            float64x2_t q0 = vcvt_f64_f32(vget_low_f32(qf));
            float64x2_t d0 = vcvt_f64_f32(vget_low_f32(df));
            float64x2_t q1 = vcvt_f64_f32(vget_high_f32(qf));
            float64x2_t d1 = vcvt_f64_f32(vget_high_f32(df));
            vdot = vfmaq_f64(vfmaq_f64(vdot, q0, d0), q1, d1);
            vabs = vfmaq_f64(vfmaq_f64(vabs, vabsq_f64(q0), vabsq_f64(d0)),
                             vabsq_f64(q1), vabsq_f64(d1));
            vqn2 = vfmaq_f64(vfmaq_f64(vqn2, q0, q0), q1, q1);
            vdn2 = vfmaq_f64(vfmaq_f64(vdn2, d0, d0), d1, d1);
            float64x2_t df0 = vsubq_f64(q0, d0);
            float64x2_t df1 = vsubq_f64(q1, d1);
            vl2 = vfmaq_f64(vfmaq_f64(vl2, df0, df0), df1, df1);
        }
        dot = vaddvq_f64(vdot);
        abs_dot = vaddvq_f64(vabs);
        qn2 = vaddvq_f64(vqn2);
        dn2 = vaddvq_f64(vdn2);
        l2 = vaddvq_f64(vl2);
        for (; t < dim; t++) {
            double qv = (double)(float)qp[t];
            double dv = (double)(float)dp[t];
            dot += qv * dv;
            abs_dot += fabs(qv * dv);
            qn2 += qv * qv;
            dn2 += dv * dv;
            double df = qv - dv;
            l2 += df * df;
        }
    } else {
        const float *qp = (const float *)q_row;
        const float *dp = (const float *)d_row;
        for (; t + 4u <= dim; t += 4u) {
            float32x4_t qf = vld1q_f32(qp + t);
            float32x4_t df = vld1q_f32(dp + t);
            float64x2_t q0 = vcvt_f64_f32(vget_low_f32(qf));
            float64x2_t d0 = vcvt_f64_f32(vget_low_f32(df));
            float64x2_t q1 = vcvt_f64_f32(vget_high_f32(qf));
            float64x2_t d1 = vcvt_f64_f32(vget_high_f32(df));
            vdot = vfmaq_f64(vfmaq_f64(vdot, q0, d0), q1, d1);
            vabs = vfmaq_f64(vfmaq_f64(vabs, vabsq_f64(q0), vabsq_f64(d0)),
                             vabsq_f64(q1), vabsq_f64(d1));
            vqn2 = vfmaq_f64(vfmaq_f64(vqn2, q0, q0), q1, q1);
            vdn2 = vfmaq_f64(vfmaq_f64(vdn2, d0, d0), d1, d1);
            float64x2_t df0 = vsubq_f64(q0, d0);
            float64x2_t df1 = vsubq_f64(q1, d1);
            vl2 = vfmaq_f64(vfmaq_f64(vl2, df0, df0), df1, df1);
        }
        dot = vaddvq_f64(vdot);
        abs_dot = vaddvq_f64(vabs);
        qn2 = vaddvq_f64(vqn2);
        dn2 = vaddvq_f64(vdn2);
        l2 = vaddvq_f64(vl2);
        for (; t < dim; t++) {
            double qv = (double)qp[t];
            double dv = (double)dp[t];
            dot += qv * dv;
            abs_dot += fabs(qv * dv);
            qn2 += qv * qv;
            dn2 += dv * dv;
            double df = qv - dv;
            l2 += df * df;
        }
    }
    const double eps = 1.1920928955078125e-7; // 2^-23
    const double k_fac = (double)(dim + 8u);
    if (metric == BM_KNN_IP) {
        if (tol_out != NULL) {
            *tol_out = 2.0 * eps * k_fac * (abs_dot + 1e-6);
        }
        return dot;
    }
    if (metric == BM_KNN_COSINE) {
        double denom = sqrt(qn2) * sqrt(dn2);
        double score = (denom > 0.0) ? (dot / denom) : 0.0;
        if (tol_out != NULL) {
            double inv_d = (denom > 0.0) ? (1.0 / denom) : 0.0;
            *tol_out =
                2.0 * eps * k_fac * (abs_dot * inv_d + fabs(score) + 1e-6);
        }
        return score;
    }
    if (tol_out != NULL) {
        *tol_out =
            4.0 * eps * k_fac * (qn2 + dn2 + 2.0 * abs_dot + l2 + 1e-6);
    }
    return l2;
}

static void ref_heap_push(double *hs, uint32_t *hi, double *ht, uint32_t k,
                          double s, uint32_t idx, double tol, int is_min)
{
    int bet = is_min ? (s < hs[0] || (s == hs[0] && idx < hi[0]))
                     : (s > hs[0] || (s == hs[0] && idx < hi[0]));
    if (!bet) {
        return;
    }
    uint32_t cur = 0u;
    for (;;) {
        uint32_t l = cur * 2u + 1u;
        if (l >= k) {
            break;
        }
        uint32_t w = l;
        uint32_t r = l + 1u;
        if (r < k) {
            int rw = is_min ? (hs[r] > hs[l] || (hs[r] == hs[l] && hi[r] > hi[l]))
                            : (hs[r] < hs[l] || (hs[r] == hs[l] && hi[r] > hi[l]));
            if (rw) {
                w = r;
            }
        }
        int ww = is_min ? (hs[w] > s || (hs[w] == s && hi[w] > idx))
                        : (hs[w] < s || (hs[w] == s && hi[w] > idx));
        if (!ww) {
            break;
        }
        hs[cur] = hs[w];
        hi[cur] = hi[w];
        ht[cur] = ht[w];
        cur = w;
    }
    hs[cur] = s;
    hi[cur] = idx;
    ht[cur] = tol;
}

static void ref_heap_sort(double *hs, uint32_t *hi, double *ht, uint32_t k,
                          int is_min)
{
    for (uint32_t end = k; end > 1u; end--) {
        uint32_t last = end - 1u;
        double rs = hs[0], rt = ht[0];
        uint32_t ri = hi[0];
        double s = hs[last], t = ht[last];
        uint32_t ix = hi[last];
        hs[last] = rs;
        hi[last] = ri;
        ht[last] = rt;
        uint32_t cur = 0u;
        for (;;) {
            uint32_t l = cur * 2u + 1u;
            if (l >= last) {
                break;
            }
            uint32_t w = l;
            uint32_t r = l + 1u;
            if (r < last) {
                int rw =
                    is_min ? (hs[r] > hs[l] || (hs[r] == hs[l] && hi[r] > hi[l]))
                           : (hs[r] < hs[l] || (hs[r] == hs[l] && hi[r] > hi[l]));
                if (rw) {
                    w = r;
                }
            }
            int ww = is_min ? (hs[w] > s || (hs[w] == s && hi[w] > ix))
                            : (hs[w] < s || (hs[w] == s && hi[w] > ix));
            if (!ww) {
                break;
            }
            hs[cur] = hs[w];
            hi[cur] = hi[w];
            ht[cur] = ht[w];
            cur = w;
        }
        hs[cur] = s;
        hi[cur] = ix;
        ht[cur] = t;
    }
}

static bm_status compute_ref_samples(const bm_knn_desc *desc, uint32_t m,
                                     const void *q, const void *db,
                                     knn_ref_data *ref)
{
    memset(ref, 0, sizeof *ref);
    uint32_t sc = m < KNN_VS_MAX_REF_ROWS ? m : KNN_VS_MAX_REF_ROWS;
    ref->sample_count = sc;
    for (uint32_t i = 0u; i < sc; i++) {
        if (sc == m) {
            ref->rows[i] = i;
        } else if (i == 0u) {
            ref->rows[i] = 0u;
        } else if (i + 1u == sc) {
            ref->rows[i] = m - 1u;
        } else {
            ref->rows[i] = (uint32_t)(((uint64_t)i * (m - 1u)) / (sc - 1u));
        }
    }
    const uint32_t k = desc->topk;
    ref->scores = (double *)malloc((size_t)sc * k * sizeof(double));
    ref->indices = (uint32_t *)malloc((size_t)sc * k * sizeof(uint32_t));
    ref->tols = (double *)malloc((size_t)sc * k * sizeof(double));
    if (!ref->scores || !ref->indices || !ref->tols) {
        free(ref->scores);
        free(ref->indices);
        free(ref->tols);
        memset(ref, 0, sizeof *ref);
        return BM_ERR_MEMORY;
    }

    const size_t eb = (desc->dtype == BM_KNN_F16) ? 2u : 4u;
    const uint32_t dim = desc->dim;
    const uint32_t n = desc->db_count;
    const int is_min = (desc->metric == BM_KNN_L2);
    const double sent = is_min ? INFINITY : -INFINITY;

    if (sc >= 4u) {
        dispatch_apply(
            sc, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
            ^(size_t si) {
                uint32_t r = ref->rows[si];
                const uint8_t *qr = (const uint8_t *)q + (size_t)r * dim * eb;
                double *hs = ref->scores + si * k;
                uint32_t *hi = ref->indices + si * k;
                double *ht = ref->tols + si * k;
                for (uint32_t u = 0u; u < k; u++) {
                    hs[u] = sent;
                    hi[u] = UINT32_MAX;
                    ht[u] = 0.0;
                }
                for (uint32_t j = 0u; j < n; j++) {
                    const uint8_t *dr =
                        (const uint8_t *)db + (size_t)j * dim * eb;
                    double tol = 0.0;
                    double s = exact_pair_score_f64(qr, dr, dim, desc->dtype,
                                                    desc->metric, &tol);
                    ref_heap_push(hs, hi, ht, k, s, j, tol, is_min);
                }
                ref_heap_sort(hs, hi, ht, k, is_min);
            });
    } else {
        // Parallelize across N slices when M is tiny (e.g. M = 1)
        const size_t nslices = (n >= 4096u) ? 10u : 1u;
        double *ps =
            (double *)malloc(nslices * (size_t)sc * k * sizeof(double));
        uint32_t *pi =
            (uint32_t *)malloc(nslices * (size_t)sc * k * sizeof(uint32_t));
        double *pt =
            (double *)malloc(nslices * (size_t)sc * k * sizeof(double));
        if (!ps || !pi || !pt) {
            free(ps);
            free(pi);
            free(pt);
            free(ref->scores);
            free(ref->indices);
            free(ref->tols);
            memset(ref, 0, sizeof *ref);
            return BM_ERR_MEMORY;
        }
        dispatch_apply(
            nslices, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
            ^(size_t sl) {
                uint32_t lo = (uint32_t)((sl * n) / nslices);
                uint32_t hi_n = (uint32_t)(((sl + 1u) * n) / nslices);
                for (uint32_t si = 0u; si < sc; si++) {
                    uint32_t r = ref->rows[si];
                    const uint8_t *qr =
                        (const uint8_t *)q + (size_t)r * dim * eb;
                    double *hs = ps + (sl * sc + si) * k;
                    uint32_t *hi = pi + (sl * sc + si) * k;
                    double *ht = pt + (sl * sc + si) * k;
                    for (uint32_t u = 0u; u < k; u++) {
                        hs[u] = sent;
                        hi[u] = UINT32_MAX;
                        ht[u] = 0.0;
                    }
                    for (uint32_t j = lo; j < hi_n; j++) {
                        const uint8_t *dr =
                            (const uint8_t *)db + (size_t)j * dim * eb;
                        double tol = 0.0;
                        double s = exact_pair_score_f64(
                            qr, dr, dim, desc->dtype, desc->metric, &tol);
                        ref_heap_push(hs, hi, ht, k, s, j, tol, is_min);
                    }
                }
            });
        for (uint32_t si = 0u; si < sc; si++) {
            double *hs = ref->scores + (size_t)si * k;
            uint32_t *hi = ref->indices + (size_t)si * k;
            double *ht = ref->tols + (size_t)si * k;
            for (uint32_t u = 0u; u < k; u++) {
                hs[u] = sent;
                hi[u] = UINT32_MAX;
                ht[u] = 0.0;
            }
            for (size_t sl = 0u; sl < nslices; sl++) {
                const double *phs = ps + (sl * sc + si) * k;
                const uint32_t *phi = pi + (sl * sc + si) * k;
                const double *pht = pt + (sl * sc + si) * k;
                for (uint32_t u = 0u; u < k; u++) {
                    if (phi[u] != UINT32_MAX) {
                        ref_heap_push(hs, hi, ht, k, phs[u], phi[u], pht[u],
                                      is_min);
                    }
                }
            }
            ref_heap_sort(hs, hi, ht, k, is_min);
        }
        free(ps);
        free(pi);
        free(pt);
    }
    return BM_OK;
}

static void free_ref_samples(knn_ref_data *ref)
{
    free(ref->scores);
    free(ref->indices);
    free(ref->tols);
    memset(ref, 0, sizeof *ref);
}

static void verify_knn_output(const bm_knn_desc *desc, uint32_t m,
                              const void *q, const void *db,
                              const knn_ref_data *ref, const float *got_s,
                              const uint32_t *got_i, int require_tie_order,
                              int *pass, char *txt, size_t txt_sz)
{
    const uint32_t k = desc->topk;
    const uint32_t n = desc->db_count;
    const uint32_t dim = desc->dim;
    const size_t eb = (desc->dtype == BM_KNN_F16) ? 2u : 4u;
    const int is_min = (desc->metric == BM_KNN_L2);
    double max_err = 0.0;
    double max_tol = 0.0;
    size_t exact_matches = 0u;
    size_t ref_tot = (size_t)ref->sample_count * k;

    // 1. Verify 100% of ALL M * K entries: finite, valid unique indices, sorted,
    //    and exact own-pair score within bound=acc_f32.
    for (uint32_t r = 0u; r < m; r++) {
        const uint8_t *qr = (const uint8_t *)q + (size_t)r * dim * eb;
        const float *gs = got_s + (size_t)r * k;
        const uint32_t *gi = got_i + (size_t)r * k;
        for (uint32_t u = 0u; u < k; u++) {
            if (!isfinite(gs[u])) {
                *pass = 0;
                snprintf(txt, txt_sz, "non-finite score at row=%u k=%u (%g)",
                         r, u, (double)gs[u]);
                return;
            }
            if (gi[u] >= n) {
                *pass = 0;
                snprintf(txt, txt_sz, "oob index at row=%u k=%u idx=%u (N=%u)",
                         r, u, gi[u], n);
                return;
            }
            for (uint32_t v = 0u; v < u; v++) {
                if (gi[u] == gi[v]) {
                    *pass = 0;
                    snprintf(txt, txt_sz,
                             "duplicate index at row=%u k=%u,%u idx=%u", r, v,
                             u, gi[u]);
                    return;
                }
            }
            if (u > 0u) {
                int ordered;
                if (require_tie_order) {
                    ordered = is_min
                                  ? (gs[u - 1u] < gs[u] ||
                                     (gs[u - 1u] == gs[u] && gi[u - 1u] < gi[u]))
                                  : (gs[u - 1u] > gs[u] ||
                                     (gs[u - 1u] == gs[u] && gi[u - 1u] < gi[u]));
                } else {
                    ordered = is_min ? (gs[u - 1u] <= gs[u])
                                     : (gs[u - 1u] >= gs[u]);
                }
                if (!ordered) {
                    *pass = 0;
                    snprintf(txt, txt_sz,
                             "unsorted row=%u u=%u (%g,%u) vs (%g,%u)", r, u,
                             (double)gs[u - 1u], gi[u - 1u], (double)gs[u],
                             gi[u]);
                    return;
                }
            }
            const uint8_t *dr = (const uint8_t *)db + (size_t)gi[u] * dim * eb;
            double tol = 0.0;
            double tru = exact_pair_score_f64(qr, dr, dim, desc->dtype,
                                              desc->metric, &tol);
            double err = fabs((double)gs[u] - tru);
            if (err > max_err) {
                max_err = err;
            }
            if (tol > max_tol) {
                max_tol = tol;
            }
            if (err > tol) {
                *pass = 0;
                snprintf(txt, txt_sz,
                         "row=%u k=%u idx=%u score=%g true=%g err=%.3g>%.3g", r,
                         u, gi[u], (double)gs[u], tru, err, tol);
                return;
            }
        }
    }

    // 2. Verify full-N exact Top-K optimality on all sampled reference rows.
    for (uint32_t si = 0u; si < ref->sample_count; si++) {
        uint32_t r = ref->rows[si];
        const float *gs = got_s + (size_t)r * k;
        const uint32_t *gi = got_i + (size_t)r * k;
        const double *rs = ref->scores + (size_t)si * k;
        const uint32_t *ri = ref->indices + (size_t)si * k;
        const double *rt = ref->tols + (size_t)si * k;
        for (uint32_t u = 0u; u < k; u++) {
            double err = fabs((double)gs[u] - rs[u]);
            double tol = rt[u];
            if (err > max_err) {
                max_err = err;
            }
            if (tol > max_tol) {
                max_tol = tol;
            }
            if (err > tol) {
                *pass = 0;
                snprintf(txt, txt_sz,
                         "rank miss row=%u u=%u got=%g ref=%g err=%.3g>%.3g",
                         r, u, (double)gs[u], rs[u], err, tol);
                return;
            }
            for (uint32_t v = 0u; v < k; v++) {
                if (gi[u] == ri[v]) {
                    exact_matches++;
                    break;
                }
            }
        }
    }

    *pass = 1;
    snprintf(txt, txt_sz, "max=%.2g<=%.2g (bound=acc_f32) recall=%zu/%zu",
             max_err, max_tol, exact_matches, ref_tot);
}

// ============================================================================
// Benchmark State & Apple Candidates
// ============================================================================

typedef struct knn_vs_state {
    bm_knn_desc desc;
    uint32_t m;
    bm_knn_mode ours_mode;
    int is_gpu_case;
    int corrupt;
    uint32_t calls;
    double tick_ns;

    // Candidate registry
    int cand_count;
    knn_cand_kind cands[KNN_VS_MAX_CANDS];
    const char *cand_names[KNN_VS_MAX_CANDS];
    int base_idx;
    int base_use_event;
    int ours_use_event;

    // Ours handles & buffers
    bm_cpu_knn *cpu_ours;
    bm_gpu_knn *gpu_ours;
    void *cpu_q_ours;
    float *cpu_scores_ours;
    uint32_t *cpu_indices_ours;
    id<MTLBuffer> gpu_q_ours;
    id<MTLBuffer> gpu_scores_ours;
    id<MTLBuffer> gpu_indices_ours;

    // Shared base outputs (host accessible for every base candidate)
    float *base_scores;
    uint32_t *base_indices;
    float *base_q_aux; // [M] q_norm2 (L2) or q_inv_norm (Cosine)

    // Apple Accelerate cblas baseline resources
    float *cblas_db;       // [N, D]
    float *cblas_q;        // [M, D]
    float *cblas_db_aux;   // [N]
    float *cblas_dots;     // [M, cblas_cn]
    uint32_t cblas_cn;

    // Apple MPSMatrixMultiplication baseline resources
    uint32_t mm_d_stride; // elements per row (>= D, aligned to 8)
    uint32_t mm_cn;
    id<MTLBuffer> mm_db_buf;
    id<MTLBuffer> mm_q_buf;
    id<MTLBuffer> mm_dots_buf;
    float *mm_db_aux; // [N]
    MPSMatrixMultiplication *mm_full;
    MPSMatrixMultiplication *mm_tail;

    // Apple MPSGraph baseline resources
    uint32_t g_cn;
    uint32_t g_nchunks;
    int g_has_tail;
    NSArray<id<MTLBuffer>> *g_db_bufs;
    id<MTLBuffer> g_q_buf;
    NSArray<id<MTLBuffer>> *g_aux_bufs;
    id<MTLBuffer> g_mask_full_buf;
    id<MTLBuffer> g_mask_tail_buf;
    NSArray<id<MTLBuffer>> *g_part_s_bufs;
    NSArray<id<MTLBuffer>> *g_part_i_bufs;
    MPSGraph *g_graph;
    MPSGraphExecutionDescriptor *g_ed_l1;
    MPSGraphExecutionDescriptor *g_ed_l0;
    MPSGraphExecutable *g_ex_l1;
    MPSGraphExecutable *g_ex_l0;
    NSArray<NSDictionary<MPSGraphTensor *, MPSGraphTensorData *> *> *g_feeds;
    NSArray<NSDictionary<MPSGraphTensor *, MPSGraphTensorData *> *> *g_results;
    NSArray<NSArray<MPSGraphTensorData *> *> *g_ex_l1_in;
    NSArray<NSArray<MPSGraphTensorData *> *> *g_ex_l1_out;
    NSArray<NSArray<MPSGraphTensorData *> *> *g_ex_l0_in;
    NSArray<NSArray<MPSGraphTensorData *> *> *g_ex_l0_out;
} knn_vs_state;

static void knn_vs_release(void *ptr)
{
    knn_vs_state *st = (knn_vs_state *)ptr;
    if (st == NULL) {
        return;
    }
    bm_cpu_knn_free(st->cpu_ours);
    bm_gpu_knn_free(st->gpu_ours);
    free(st->cpu_q_ours);
    free(st->cpu_scores_ours);
    free(st->cpu_indices_ours);
    free(st->base_scores);
    free(st->base_indices);
    free(st->base_q_aux);
    free(st->cblas_db);
    free(st->cblas_q);
    free(st->cblas_db_aux);
    free(st->cblas_dots);
    free(st->mm_db_aux);
    st->gpu_q_ours = nil;
    st->gpu_scores_ours = nil;
    st->gpu_indices_ours = nil;
    st->mm_db_buf = nil;
    st->mm_q_buf = nil;
    st->mm_dots_buf = nil;
    st->mm_full = nil;
    st->mm_tail = nil;
    st->g_db_bufs = nil;
    st->g_q_buf = nil;
    st->g_aux_bufs = nil;
    st->g_mask_full_buf = nil;
    st->g_mask_tail_buf = nil;
    st->g_part_s_bufs = nil;
    st->g_part_i_bufs = nil;
    st->g_graph = nil;
    st->g_ed_l1 = nil;
    st->g_ed_l0 = nil;
    st->g_ex_l1 = nil;
    st->g_ex_l0 = nil;
    st->g_feeds = nil;
    st->g_results = nil;
    st->g_ex_l1_in = nil;
    st->g_ex_l1_out = nil;
    st->g_ex_l0_in = nil;
    st->g_ex_l0_out = nil;
    free(st);
}

// ============================================================================
// Candidate Execution: Apple cblas + 10-core NEON Top-K
// ============================================================================

static void finalize_base_heaps(knn_vs_state *st, const void *q_ptr,
                                const void *db_ptr, uint32_t stride_elems,
                                const float *db_aux)
{
    const uint32_t m = st->m;
    const uint32_t k = st->desc.topk;
    const uint32_t dim = st->desc.dim;
    const bm_knn_dtype dt = st->desc.dtype;
    const int is_min = (st->desc.metric == BM_KNN_L2);
    const size_t eb = (dt == BM_KNN_F16) ? 2u : 4u;

    dispatch_apply(
        m, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
        ^(size_t r) {
            float *hs = st->base_scores + r * k;
            uint32_t *hi = st->base_indices + r * k;
            if (is_min) {
                const uint8_t *qr =
                    (const uint8_t *)q_ptr + r * stride_elems * eb;
                const float qn = st->base_q_aux[r];
                for (uint32_t u = 0u; u < k; u++) {
                    if (hi[u] < st->desc.db_count) {
                        float scale = qn + db_aux[hi[u]];
                        if (hs[u] <= 1e-3f * scale) {
                            const uint8_t *dr =
                                (const uint8_t *)db_ptr +
                                (size_t)hi[u] * stride_elems * eb;
                            hs[u] = direct_l2_row(qr, dr, dim, dt);
                        }
                    }
                }
            }
            heap_finalize_sorted(hs, hi, k, is_min);
        });
}

static bm_status run_cblas_once(knn_vs_state *st)
{
    const uint32_t m = st->m;
    const uint32_t n = st->desc.db_count;
    const uint32_t dim = st->desc.dim;
    const uint32_t k = st->desc.topk;
    const bm_knn_metric met = st->desc.metric;
    const int is_min = (met == BM_KNN_L2);

    if (met == BM_KNN_L2) {
        compute_norms_parallel(st->cblas_q, m, dim, dim, BM_KNN_F32,
                               st->base_q_aux, NULL);
    } else if (met == BM_KNN_COSINE) {
        compute_norms_parallel(st->cblas_q, m, dim, dim, BM_KNN_F32, NULL,
                               st->base_q_aux);
    }

    for (uint32_t r = 0u; r < m; r++) {
        heap_init(st->base_scores + (size_t)r * k,
                  st->base_indices + (size_t)r * k, k, is_min);
    }

    const uint32_t cn = st->cblas_cn;
    for (uint32_t c0 = 0u; c0 < n; c0 += cn) {
        uint32_t clen = (n - c0 < cn) ? (n - c0) : cn;
        const float *db_c = st->cblas_db + (size_t)c0 * dim;
        if (m == 1u) {
            cblas_sgemv(CblasRowMajor, CblasNoTrans, (int)clen, (int)dim, 1.0f,
                        db_c, (int)dim, st->cblas_q, 1, 0.0f, st->cblas_dots,
                        1);
            // Parallel 10-slice NEON scan of single query's chunk
            const size_t ns = (clen >= 4096u) ? 10u : 1u;
            if (ns == 1u) {
                scan_dots_row_neon(st->cblas_dots, c0, clen, k, met,
                                   st->base_q_aux[0], st->cblas_db_aux + c0,
                                   st->base_scores, st->base_indices);
            } else {
                float p_s[10 * BM_KNN_MAX_TOPK];
                uint32_t p_i[10 * BM_KNN_MAX_TOPK];
                float *ps_ptr = p_s;
                uint32_t *pi_ptr = p_i;
                dispatch_apply(
                    ns,
                    dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
                    ^(size_t sl) {
                        uint32_t lo = (uint32_t)((sl * clen) / ns);
                        uint32_t hi = (uint32_t)(((sl + 1u) * clen) / ns);
                        float *hs = ps_ptr + sl * k;
                        uint32_t *hi_p = pi_ptr + sl * k;
                        heap_init(hs, hi_p, k, is_min);
                        scan_dots_row_neon(st->cblas_dots + lo, c0 + lo,
                                           hi - lo, k, met, st->base_q_aux[0],
                                           st->cblas_db_aux + c0 + lo, hs,
                                           hi_p);
                    });
                for (size_t sl = 0u; sl < ns; sl++) {
                    for (uint32_t u = 0u; u < k; u++) {
                        uint32_t ix = p_i[sl * k + u];
                        if (ix != UINT32_MAX) {
                            heap_push_replace(st->base_scores, st->base_indices,
                                              k, p_s[sl * k + u], ix, is_min);
                        }
                    }
                }
            }
        } else {
            cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, (int)m,
                        (int)clen, (int)dim, 1.0f, st->cblas_q, (int)dim, db_c,
                        (int)dim, 0.0f, st->cblas_dots, (int)clen);
            dispatch_apply(
                m, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
                ^(size_t r) {
                    scan_dots_row_neon(st->cblas_dots + r * clen, c0, clen, k,
                                       met, st->base_q_aux[r],
                                       st->cblas_db_aux + c0,
                                       st->base_scores + r * k,
                                       st->base_indices + r * k);
                });
        }
    }

    finalize_base_heaps(st, st->cblas_q, st->cblas_db, dim, st->cblas_db_aux);
    return BM_OK;
}

// ============================================================================
// Candidate Execution: Apple MPSMatrixMultiplication + 10-core NEON Top-K
// ============================================================================

static bm_status run_mps_mm_once(knn_vs_state *st, int use_event)
{
    @autoreleasepool {
        const uint32_t m = st->m;
        const uint32_t n = st->desc.db_count;
        const uint32_t dim = st->desc.dim;
        const uint32_t k = st->desc.topk;
        const bm_knn_metric met = st->desc.metric;
        const bm_knn_dtype dt = st->desc.dtype;
        const int is_min = (met == BM_KNN_L2);
        const size_t eb = (dt == BM_KNN_F16) ? 2u : 4u;
        const MPSDataType mdt =
            (dt == BM_KNN_F16) ? MPSDataTypeFloat16 : MPSDataTypeFloat32;
        const size_t row_bytes = (size_t)st->mm_d_stride * eb;

        if (met == BM_KNN_L2) {
            compute_norms_parallel(st->mm_q_buf.contents, m, dim,
                                   st->mm_d_stride, dt, st->base_q_aux, NULL);
        } else if (met == BM_KNN_COSINE) {
            compute_norms_parallel(st->mm_q_buf.contents, m, dim,
                                   st->mm_d_stride, dt, NULL, st->base_q_aux);
        }

        for (uint32_t r = 0u; r < m; r++) {
            heap_init(st->base_scores + (size_t)r * k,
                      st->base_indices + (size_t)r * k, k, is_min);
        }

        MPSMatrixDescriptor *dq =
            [MPSMatrixDescriptor matrixDescriptorWithRows:m
                                                  columns:dim
                                                 rowBytes:row_bytes
                                                 dataType:mdt];
        MPSMatrix *mq = [[MPSMatrix alloc] initWithBuffer:st->mm_q_buf
                                               descriptor:dq];

        const uint32_t cn = st->mm_cn;
        const float *dots = (const float *)st->mm_dots_buf.contents;

        for (uint32_t c0 = 0u; c0 < n; c0 += cn) {
            uint32_t clen = (n - c0 < cn) ? (n - c0) : cn;
            MPSMatrixDescriptor *dd =
                [MPSMatrixDescriptor matrixDescriptorWithRows:clen
                                                      columns:dim
                                                     rowBytes:row_bytes
                                                     dataType:mdt];
            MPSMatrix *md =
                [[MPSMatrix alloc] initWithBuffer:st->mm_db_buf
                                           offset:(size_t)c0 * row_bytes
                                       descriptor:dd];
            MPSMatrixDescriptor *dc =
                [MPSMatrixDescriptor matrixDescriptorWithRows:m
                                                      columns:clen
                                                     rowBytes:(size_t)clen * 4u
                                                     dataType:MPSDataTypeFloat32];
            MPSMatrix *mc = [[MPSMatrix alloc] initWithBuffer:st->mm_dots_buf
                                                   descriptor:dc];

            id<MTLCommandBuffer> cb = [g_knn_queue commandBuffer];
            MPSMatrixMultiplication *mm =
                (clen == cn) ? st->mm_full : st->mm_tail;
            [mm encodeToCommandBuffer:cb
                           leftMatrix:mq
                          rightMatrix:md
                         resultMatrix:mc];
            bm_status s = wait_mtl_cb(cb, use_event);
            if (s != BM_OK) {
                return s;
            }

            if (m == 1u && clen >= 4096u) {
                const size_t ns = 10u;
                float p_s[10 * BM_KNN_MAX_TOPK];
                uint32_t p_i[10 * BM_KNN_MAX_TOPK];
                float *ps_ptr = p_s;
                uint32_t *pi_ptr = p_i;
                dispatch_apply(
                    ns,
                    dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
                    ^(size_t sl) {
                        uint32_t lo = (uint32_t)((sl * clen) / ns);
                        uint32_t hi = (uint32_t)(((sl + 1u) * clen) / ns);
                        float *hs = ps_ptr + sl * k;
                        uint32_t *hi_p = pi_ptr + sl * k;
                        heap_init(hs, hi_p, k, is_min);
                        scan_dots_row_neon(dots + lo, c0 + lo, hi - lo, k, met,
                                           st->base_q_aux[0],
                                           st->mm_db_aux + c0 + lo, hs, hi_p);
                    });
                for (size_t sl = 0u; sl < ns; sl++) {
                    for (uint32_t u = 0u; u < k; u++) {
                        uint32_t ix = p_i[sl * k + u];
                        if (ix != UINT32_MAX) {
                            heap_push_replace(st->base_scores, st->base_indices,
                                              k, p_s[sl * k + u], ix, is_min);
                        }
                    }
                }
            } else {
                dispatch_apply(
                    m, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
                    ^(size_t r) {
                        scan_dots_row_neon(dots + r * clen, c0, clen, k, met,
                                           st->base_q_aux[r],
                                           st->mm_db_aux + c0,
                                           st->base_scores + r * k,
                                           st->base_indices + r * k);
                    });
            }
        }

        finalize_base_heaps(st, st->mm_q_buf.contents, st->mm_db_buf.contents,
                            st->mm_d_stride, st->mm_db_aux);
        return BM_OK;
    }
}

// ============================================================================
// Candidate Setup & Execution: Apple MPSGraph (L1, L0, exL1, exL0)
// ============================================================================

static bm_status build_mpsgraph(knn_vs_state *st, const void *q_src,
                                const void *db_src)
{
    @autoreleasepool {
        const uint32_t m = st->m;
        const uint32_t n = st->desc.db_count;
        const uint32_t dim = st->desc.dim;
        const uint32_t k = st->desc.topk;
        const bm_knn_dtype dt = st->desc.dtype;
        const bm_knn_metric met = st->desc.metric;
        const size_t eb = (dt == BM_KNN_F16) ? 2u : 4u;
        const MPSDataType mdt =
            (dt == BM_KNN_F16) ? MPSDataTypeFloat16 : MPSDataTypeFloat32;

        uint64_t max_cn = KNN_VS_GPU_CHUNK_BYTES / ((uint64_t)m * 4ull);
        if (max_cn < k) {
            max_cn = k;
        }
        if (max_cn >= n) {
            st->g_cn = n;
        } else {
            // Align down to a multiple of 64
            uint32_t cn = (uint32_t)(max_cn & ~63ull);
            if (cn < k) {
                cn = k;
            }
            st->g_cn = cn;
        }
        st->g_nchunks = (n + st->g_cn - 1u) / st->g_cn;
        st->g_has_tail = ((n % st->g_cn) != 0u) ? 1 : 0;

        const size_t q_bytes = (size_t)m * dim * eb;
        const size_t chunk_db_bytes = (size_t)st->g_cn * dim * eb;
        const size_t chunk_part_bytes = (size_t)m * k * 4u;

        st->g_q_buf = [g_knn_dev newBufferWithLength:q_bytes
                                             options:MTLResourceStorageModeShared];
        if (!st->g_q_buf) {
            return BM_ERR_MEMORY;
        }
        memcpy(st->g_q_buf.contents, q_src, q_bytes);

        float *all_aux = NULL;
        if (met != BM_KNN_IP) {
            all_aux = (float *)calloc((size_t)n, sizeof(float));
            if (!all_aux) {
                return BM_ERR_MEMORY;
            }
            if (met == BM_KNN_L2) {
                compute_norms_parallel(db_src, n, dim, dim, dt, all_aux, NULL);
            } else {
                compute_norms_parallel(db_src, n, dim, dim, dt, NULL, all_aux);
            }
        }

        NSMutableArray<id<MTLBuffer>> *db_bufs =
            [NSMutableArray arrayWithCapacity:st->g_nchunks];
        NSMutableArray<id<MTLBuffer>> *aux_bufs =
            [NSMutableArray arrayWithCapacity:st->g_nchunks];
        NSMutableArray<id<MTLBuffer>> *ps_bufs =
            [NSMutableArray arrayWithCapacity:st->g_nchunks];
        NSMutableArray<id<MTLBuffer>> *pi_bufs =
            [NSMutableArray arrayWithCapacity:st->g_nchunks];

        for (uint32_t c = 0u; c < st->g_nchunks; c++) {
            id<MTLBuffer> dbb =
                [g_knn_dev newBufferWithLength:chunk_db_bytes
                                       options:MTLResourceStorageModeShared];
            id<MTLBuffer> psb =
                [g_knn_dev newBufferWithLength:chunk_part_bytes
                                       options:MTLResourceStorageModeShared];
            id<MTLBuffer> pib =
                [g_knn_dev newBufferWithLength:chunk_part_bytes
                                       options:MTLResourceStorageModeShared];
            if (!dbb || !psb || !pib) {
                free(all_aux);
                return BM_ERR_MEMORY;
            }
            uint32_t c0 = c * st->g_cn;
            uint32_t clen = (n - c0 < st->g_cn) ? (n - c0) : st->g_cn;
            memcpy(dbb.contents, (const uint8_t *)db_src + (size_t)c0 * dim * eb,
                   (size_t)clen * dim * eb);
            if (clen < st->g_cn) {
                memset((uint8_t *)dbb.contents + (size_t)clen * dim * eb, 0,
                       (size_t)(st->g_cn - clen) * dim * eb);
            }
            [db_bufs addObject:dbb];
            [ps_bufs addObject:psb];
            [pi_bufs addObject:pib];

            if (met != BM_KNN_IP) {
                id<MTLBuffer> ab = [g_knn_dev
                    newBufferWithLength:(size_t)st->g_cn * sizeof(float)
                                options:MTLResourceStorageModeShared];
                if (!ab) {
                    free(all_aux);
                    return BM_ERR_MEMORY;
                }
                memcpy(ab.contents, all_aux + c0, (size_t)clen * sizeof(float));
                if (clen < st->g_cn) {
                    memset((float *)ab.contents + clen, 0,
                           (size_t)(st->g_cn - clen) * sizeof(float));
                }
                [aux_bufs addObject:ab];
            }
        }
        free(all_aux);
        st->g_db_bufs = db_bufs;
        st->g_aux_bufs = (met != BM_KNN_IP) ? aux_bufs : nil;
        st->g_part_s_bufs = ps_bufs;
        st->g_part_i_bufs = pi_bufs;

        if (st->g_has_tail) {
            st->g_mask_full_buf = [g_knn_dev
                newBufferWithLength:(size_t)st->g_cn * sizeof(float)
                            options:MTLResourceStorageModeShared];
            st->g_mask_tail_buf = [g_knn_dev
                newBufferWithLength:(size_t)st->g_cn * sizeof(float)
                            options:MTLResourceStorageModeShared];
            if (!st->g_mask_full_buf || !st->g_mask_tail_buf) {
                return BM_ERR_MEMORY;
            }
            float *mf = (float *)st->g_mask_full_buf.contents;
            float *mt = (float *)st->g_mask_tail_buf.contents;
            uint32_t rem = n % st->g_cn;
            for (uint32_t i = 0u; i < st->g_cn; i++) {
                mf[i] = 0.0f;
                mt[i] = (i < rem) ? 0.0f : -1e30f;
            }
        }

        MPSGraph *g = [[MPSGraph alloc] init];
        NSArray<NSNumber *> *q_sh = @[@(m), @(dim)];
        NSArray<NSNumber *> *db_sh = @[@(st->g_cn), @(dim)];
        NSArray<NSNumber *> *aux_sh = @[@(1), @(st->g_cn)];
        NSArray<NSNumber *> *out_sh = @[@(m), @(k)];

        MPSGraphTensor *q_ph = [g placeholderWithShape:q_sh
                                              dataType:mdt
                                                  name:@"q"];
        MPSGraphTensor *db_ph = [g placeholderWithShape:db_sh
                                               dataType:mdt
                                                   name:@"db"];
        MPSGraphTensor *aux_ph = nil;
        MPSGraphTensor *mask_ph = nil;
        if (met != BM_KNN_IP) {
            aux_ph = [g placeholderWithShape:aux_sh
                                    dataType:MPSDataTypeFloat32
                                        name:@"db_aux"];
        }
        if (st->g_has_tail) {
            mask_ph = [g placeholderWithShape:aux_sh
                                     dataType:MPSDataTypeFloat32
                                         name:@"mask"];
        }

        MPSGraphTensor *db_t = [g transposeTensor:db_ph
                                        dimension:0
                                    withDimension:1
                                             name:@"db_t"];
        MPSGraphTensor *dot = [g matrixMultiplicationWithPrimaryTensor:q_ph
                                                       secondaryTensor:db_t
                                                                  name:@"dot"];
        if (dt == BM_KNN_F16) {
            dot = [g castTensor:dot
                         toType:MPSDataTypeFloat32
                           name:@"dot_f32"];
        }

        MPSGraphTensor *cand = dot;
        if (met == BM_KNN_COSINE) {
            MPSGraphTensor *qf =
                (dt == BM_KNN_F16)
                    ? [g castTensor:q_ph toType:MPSDataTypeFloat32 name:@"qf"]
                    : q_ph;
            MPSGraphTensor *qn2 =
                [g reductionSumWithTensor:[g multiplicationWithPrimaryTensor:qf
                                                             secondaryTensor:qf
                                                                        name:nil]
                                     axis:1
                                     name:@"qn2"];
            MPSGraphTensor *zero = [g constantWithScalar:0.0
                                                dataType:MPSDataTypeFloat32];
            MPSGraphTensor *pos = [g greaterThanWithPrimaryTensor:qn2
                                                  secondaryTensor:zero
                                                             name:nil];
            MPSGraphTensor *safe_n2 =
                [g selectWithPredicateTensor:pos
                         truePredicateTensor:qn2
                        falsePredicateTensor:[g constantWithScalar:1.0
                                                          dataType:MPSDataTypeFloat32]
                                        name:nil];
            MPSGraphTensor *qinv =
                [g selectWithPredicateTensor:pos
                         truePredicateTensor:[g reciprocalWithTensor:
                                                    [g squareRootWithTensor:safe_n2
                                                                       name:nil]
                                                                name:nil]
                        falsePredicateTensor:zero
                                        name:@"qinv"];
            cand = [g multiplicationWithPrimaryTensor:
                          [g multiplicationWithPrimaryTensor:dot
                                             secondaryTensor:qinv
                                                        name:nil]
                                      secondaryTensor:aux_ph
                                                 name:@"cos"];
        } else if (met == BM_KNN_L2) {
            MPSGraphTensor *qf =
                (dt == BM_KNN_F16)
                    ? [g castTensor:q_ph toType:MPSDataTypeFloat32 name:@"qf"]
                    : q_ph;
            MPSGraphTensor *qn2 =
                [g reductionSumWithTensor:[g multiplicationWithPrimaryTensor:qf
                                                             secondaryTensor:qf
                                                                        name:nil]
                                     axis:1
                                     name:@"qn2"];
            MPSGraphTensor *two = [g constantWithScalar:2.0
                                               dataType:MPSDataTypeFloat32];
            MPSGraphTensor *zero = [g constantWithScalar:0.0
                                                dataType:MPSDataTypeFloat32];
            MPSGraphTensor *sum_n2 = [g additionWithPrimaryTensor:qn2
                                                  secondaryTensor:aux_ph
                                                             name:nil];
            MPSGraphTensor *two_dot = [g multiplicationWithPrimaryTensor:two
                                                         secondaryTensor:dot
                                                                    name:nil];
            MPSGraphTensor *d2 =
                [g maximumWithPrimaryTensor:zero
                            secondaryTensor:[g subtractionWithPrimaryTensor:sum_n2
                                                            secondaryTensor:two_dot
                                                                       name:nil]
                                       name:@"l2"];
            cand = [g negativeWithTensor:d2 name:@"neg_l2"];
        }

        if (mask_ph != nil) {
            cand = [g additionWithPrimaryTensor:cand
                                secondaryTensor:mask_ph
                                           name:@"masked"];
        }

        NSArray<MPSGraphTensor *> *tk = [g topKWithSourceTensor:cand
                                                              k:(NSUInteger)k
                                                           name:@"topk"];
        MPSGraphTensor *out_s =
            (met == BM_KNN_L2) ? [g negativeWithTensor:tk[0] name:@"dist"]
                               : tk[0];
        MPSGraphTensor *out_i = tk[1];
        NSArray<MPSGraphTensor *> *targets = @[out_s, out_i];

        // Per-chunk tensor data arrays
        MPSGraphTensorData *td_q =
            [[MPSGraphTensorData alloc] initWithMTLBuffer:st->g_q_buf
                                                    shape:q_sh
                                                 dataType:mdt];
        MPSGraphTensorData *td_mask_full = nil;
        MPSGraphTensorData *td_mask_tail = nil;
        if (st->g_has_tail) {
            td_mask_full = [[MPSGraphTensorData alloc]
                initWithMTLBuffer:st->g_mask_full_buf
                            shape:aux_sh
                         dataType:MPSDataTypeFloat32];
            td_mask_tail = [[MPSGraphTensorData alloc]
                initWithMTLBuffer:st->g_mask_tail_buf
                            shape:aux_sh
                         dataType:MPSDataTypeFloat32];
        }

        NSMutableArray *feeds_arr =
            [NSMutableArray arrayWithCapacity:st->g_nchunks];
        NSMutableArray *res_arr =
            [NSMutableArray arrayWithCapacity:st->g_nchunks];
        NSMutableArray<MPSGraphTensorData *> *td_dbs =
            [NSMutableArray arrayWithCapacity:st->g_nchunks];
        NSMutableArray<MPSGraphTensorData *> *td_auxs =
            [NSMutableArray arrayWithCapacity:st->g_nchunks];
        NSMutableArray<MPSGraphTensorData *> *td_outs_s =
            [NSMutableArray arrayWithCapacity:st->g_nchunks];
        NSMutableArray<MPSGraphTensorData *> *td_outs_i =
            [NSMutableArray arrayWithCapacity:st->g_nchunks];

        for (uint32_t c = 0u; c < st->g_nchunks; c++) {
            MPSGraphTensorData *td_db = [[MPSGraphTensorData alloc]
                initWithMTLBuffer:st->g_db_bufs[c]
                            shape:db_sh
                         dataType:mdt];
            [td_dbs addObject:td_db];

            MPSGraphTensorData *td_os = [[MPSGraphTensorData alloc]
                initWithMTLBuffer:st->g_part_s_bufs[c]
                            shape:out_sh
                         dataType:MPSDataTypeFloat32];
            [td_outs_s addObject:td_os];

            MPSGraphTensorData *td_oi = [[MPSGraphTensorData alloc]
                initWithMTLBuffer:st->g_part_i_bufs[c]
                            shape:out_sh
                         dataType:out_i.dataType];
            [td_outs_i addObject:td_oi];

            NSMutableDictionary *fd =
                [NSMutableDictionary dictionaryWithObjectsAndKeys:td_q, q_ph,
                                                                  td_db, db_ph,
                                                                  nil];
            if (aux_ph != nil) {
                MPSGraphTensorData *td_a = [[MPSGraphTensorData alloc]
                    initWithMTLBuffer:st->g_aux_bufs[c]
                                shape:aux_sh
                             dataType:MPSDataTypeFloat32];
                [td_auxs addObject:td_a];
                fd[aux_ph] = td_a;
            }
            if (mask_ph != nil) {
                fd[mask_ph] = (c + 1u == st->g_nchunks) ? td_mask_tail
                                                        : td_mask_full;
            }
            [feeds_arr addObject:fd];
            [res_arr addObject:@{out_s : td_os, out_i : td_oi}];
        }

        MPSGraphCompilationDescriptor *cd1 =
            [[MPSGraphCompilationDescriptor alloc] init];
        cd1.optimizationLevel = MPSGraphOptimizationLevel1;
        MPSGraphExecutionDescriptor *ed1 =
            [[MPSGraphExecutionDescriptor alloc] init];
        ed1.compilationDescriptor = cd1;

        MPSGraphCompilationDescriptor *cd0 =
            [[MPSGraphCompilationDescriptor alloc] init];
        cd0.optimizationLevel = MPSGraphOptimizationLevel0;
        MPSGraphExecutionDescriptor *ed0 =
            [[MPSGraphExecutionDescriptor alloc] init];
        ed0.compilationDescriptor = cd0;

        st->g_graph = g;
        st->g_ed_l1 = ed1;
        st->g_ed_l0 = ed0;
        st->g_feeds = feeds_arr;
        st->g_results = res_arr;

        NSMutableDictionary<MPSGraphTensor *, MPSGraphShapedType *> *f_types =
            [NSMutableDictionary dictionary];
        f_types[q_ph] = [[MPSGraphShapedType alloc] initWithShape:q_sh
                                                         dataType:mdt];
        f_types[db_ph] = [[MPSGraphShapedType alloc] initWithShape:db_sh
                                                          dataType:mdt];
        if (aux_ph != nil) {
            f_types[aux_ph] =
                [[MPSGraphShapedType alloc] initWithShape:aux_sh
                                                 dataType:MPSDataTypeFloat32];
        }
        if (mask_ph != nil) {
            f_types[mask_ph] =
                [[MPSGraphShapedType alloc] initWithShape:aux_sh
                                                 dataType:MPSDataTypeFloat32];
        }

        MPSGraphDevice *mdev = [MPSGraphDevice deviceWithMTLDevice:g_knn_dev];
        st->g_ex_l1 = [g compileWithDevice:mdev
                                     feeds:f_types
                             targetTensors:targets
                          targetOperations:nil
                     compilationDescriptor:cd1];
        st->g_ex_l0 = [g compileWithDevice:mdev
                                     feeds:f_types
                             targetTensors:targets
                          targetOperations:nil
                     compilationDescriptor:cd0];

        // Explicit feedTensors and targetTensors mapping (never assume order!)
        MPSGraphExecutable *exs[2] = {st->g_ex_l1, st->g_ex_l0};
        for (int e = 0; e < 2; e++) {
            MPSGraphExecutable *ex = exs[e];
            if (ex == nil) {
                continue;
            }
            NSMutableArray *all_in =
                [NSMutableArray arrayWithCapacity:st->g_nchunks];
            NSMutableArray *all_out =
                [NSMutableArray arrayWithCapacity:st->g_nchunks];
            int ok = 1;
            for (uint32_t c = 0u; c < st->g_nchunks && ok; c++) {
                NSMutableArray<MPSGraphTensorData *> *ins =
                    [NSMutableArray arrayWithCapacity:ex.feedTensors.count];
                NSMutableArray<MPSGraphTensorData *> *outs =
                    [NSMutableArray arrayWithCapacity:ex.targetTensors.count];
                for (MPSGraphTensor *ft in ex.feedTensors) {
                    if (ft == q_ph) {
                        [ins addObject:td_q];
                    } else if (ft == db_ph) {
                        [ins addObject:td_dbs[c]];
                    } else if (aux_ph != nil && ft == aux_ph) {
                        [ins addObject:td_auxs[c]];
                    } else if (mask_ph != nil && ft == mask_ph) {
                        [ins addObject:(c + 1u == st->g_nchunks) ? td_mask_tail
                                                                 : td_mask_full];
                    } else {
                        ok = 0;
                        break;
                    }
                }
                for (MPSGraphTensor *tt in ex.targetTensors) {
                    if (tt == out_s) {
                        [outs addObject:td_outs_s[c]];
                    } else if (tt == out_i) {
                        [outs addObject:td_outs_i[c]];
                    } else {
                        ok = 0;
                        break;
                    }
                }
                if (ok) {
                    [all_in addObject:ins];
                    [all_out addObject:outs];
                }
            }
            if (!ok) {
                if (e == 0) {
                    st->g_ex_l1 = nil;
                } else {
                    st->g_ex_l0 = nil;
                }
            } else if (e == 0) {
                st->g_ex_l1_in = all_in;
                st->g_ex_l1_out = all_out;
            } else {
                st->g_ex_l0_in = all_in;
                st->g_ex_l0_out = all_out;
            }
        }
        return BM_OK;
    }
}

static bm_status run_mpsgraph_once(knn_vs_state *st, knn_cand_kind kind,
                                   int use_event)
{
    @autoreleasepool {
        MPSCommandBuffer *mcb =
            [MPSCommandBuffer commandBufferFromCommandQueue:g_knn_queue];
        for (uint32_t c = 0u; c < st->g_nchunks; c++) {
            if (kind == KNN_CAND_MPSG_L1) {
                [st->g_graph encodeToCommandBuffer:mcb
                                             feeds:st->g_feeds[c]
                                  targetOperations:nil
                                 resultsDictionary:st->g_results[c]
                               executionDescriptor:st->g_ed_l1];
            } else if (kind == KNN_CAND_MPSG_L0) {
                [st->g_graph encodeToCommandBuffer:mcb
                                             feeds:st->g_feeds[c]
                                  targetOperations:nil
                                 resultsDictionary:st->g_results[c]
                               executionDescriptor:st->g_ed_l0];
            } else if (kind == KNN_CAND_MPSG_EX_L1) {
                [st->g_ex_l1 encodeToCommandBuffer:mcb
                                       inputsArray:st->g_ex_l1_in[c]
                                      resultsArray:st->g_ex_l1_out[c]
                               executionDescriptor:nil];
            } else {
                [st->g_ex_l0 encodeToCommandBuffer:mcb
                                       inputsArray:st->g_ex_l0_in[c]
                                      resultsArray:st->g_ex_l0_out[c]
                               executionDescriptor:nil];
            }
        }
        bm_status s = wait_mps_cb(mcb, use_event);
        if (s != BM_OK) {
            return s;
        }

        const uint32_t m = st->m;
        const uint32_t k = st->desc.topk;
        if (st->g_nchunks == 1u) {
            memcpy(st->base_scores, st->g_part_s_bufs[0].contents,
                   (size_t)m * k * sizeof(float));
            memcpy(st->base_indices, st->g_part_i_bufs[0].contents,
                   (size_t)m * k * sizeof(uint32_t));
            return BM_OK;
        }

        const int is_min = (st->desc.metric == BM_KNN_L2);
        const uint32_t nc = st->g_nchunks;
        const uint32_t cn = st->g_cn;
        const uint32_t n = st->desc.db_count;
        const float *ps_arr[64];
        const uint32_t *pi_arr[64];
        for (uint32_t c = 0u; c < nc && c < 64u; c++) {
            ps_arr[c] = (const float *)st->g_part_s_bufs[c].contents;
            pi_arr[c] = (const uint32_t *)st->g_part_i_bufs[c].contents;
        }
        const float *const *ps_ptrs = ps_arr;
        const uint32_t *const *pi_ptrs = pi_arr;
        dispatch_apply(
            m, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
            ^(size_t r) {
                float *hs = st->base_scores + r * k;
                uint32_t *hi = st->base_indices + r * k;
                heap_init(hs, hi, k, is_min);
                for (uint32_t c = 0u; c < nc; c++) {
                    const float *cs = (c < 64u ? ps_ptrs[c]
                                               : (const float *)st->g_part_s_bufs[c].contents) +
                                      r * k;
                    const uint32_t *ci =
                        (c < 64u ? pi_ptrs[c]
                                 : (const uint32_t *)st->g_part_i_bufs[c].contents) +
                        r * k;
                    uint32_t base_off = c * cn;
                    for (uint32_t u = 0u; u < k; u++) {
                        uint32_t raw_idx = ci[u];
                        uint32_t gidx =
                            (raw_idx < cn && base_off + raw_idx < n)
                                ? (base_off + raw_idx)
                                : raw_idx;
                        heap_push_replace(hs, hi, k, cs[u], gidx, is_min);
                    }
                }
                heap_finalize_sorted(hs, hi, k, is_min);
            });
        return BM_OK;
    }
}

static bm_status run_base_once(knn_vs_state *st, int ci, int use_event)
{
    knn_cand_kind k = st->cands[ci];
    if (k == KNN_CAND_CBLAS) {
        return run_cblas_once(st);
    }
    if (k == KNN_CAND_MPS_MM) {
        return run_mps_mm_once(st, use_event);
    }
    return run_mpsgraph_once(st, k, use_event);
}

static bm_status run_ours_once(const knn_vs_state *st, int use_event)
{
    if (!st->is_gpu_case) {
        return bm_cpu_knn_search(st->cpu_ours, st->m, st->cpu_q_ours,
                                 st->desc.topk, st->cpu_scores_ours,
                                 st->cpu_indices_ours);
    }
    if (st->ours_mode == BM_KNN_HETERO) {
        return bm_gpu_knn_search(
            st->gpu_ours, st->m, (__bridge void *)st->gpu_q_ours, st->desc.topk,
            (__bridge void *)st->gpu_scores_ours,
            (__bridge void *)st->gpu_indices_ours, BM_KNN_HETERO, NULL);
    }
    @autoreleasepool {
        id<MTLCommandBuffer> cb = [g_knn_queue commandBuffer];
        if (cb == nil) {
            return BM_ERR_METAL;
        }
        bm_status s = bm_gpu_knn_encode(
            st->gpu_ours, (__bridge void *)cb, st->m,
            (__bridge void *)st->gpu_q_ours, 0u, st->desc.topk,
            (__bridge void *)st->gpu_scores_ours, 0u,
            (__bridge void *)st->gpu_indices_ours, 0u);
        if (s != BM_OK) {
            return s;
        }
        return wait_mtl_cb(cb, use_event);
    }
}

static bm_status trial_base_cand(knn_vs_state *st, int ci, int use_event,
                                 double first_ns, double *median_out)
{
    const int n_timed = (first_ns >= 8e6) ? 3 : 5;
    if (first_ns < 8e6) {
        uint64_t w0 = bm_cpu_now_ns();
        for (int w = 0; w < 3; w++) {
            bm_status s = run_base_once(st, ci, use_event);
            if (s != BM_OK) {
                return s;
            }
            if (bm_cpu_now_ns() - w0 >= 8000000ull) {
                break;
            }
        }
    } else {
        bm_status s = run_base_once(st, ci, use_event);
        if (s != BM_OK) {
            return s;
        }
    }
    double samples[5];
    for (int i = 0; i < n_timed; i++) {
        uint64_t t0 = bm_cpu_now_ns();
        bm_status s = run_base_once(st, ci, use_event);
        if (s != BM_OK) {
            return s;
        }
        samples[i] = (double)(bm_cpu_now_ns() - t0);
    }
    *median_out = median_double(samples, n_timed);
    return BM_OK;
}

static bm_status trial_ours_gpu(const knn_vs_state *st, int use_event,
                                double *median_out)
{
    uint64_t t0 = bm_cpu_now_ns();
    bm_status s = run_ours_once(st, use_event);
    if (s != BM_OK) {
        return s;
    }
    double first_ns = (double)(bm_cpu_now_ns() - t0);
    const int n_timed = (first_ns >= 8e6) ? 3 : 5;
    double samples[5];
    for (int i = 0; i < n_timed; i++) {
        uint64_t ts = bm_cpu_now_ns();
        s = run_ours_once(st, use_event);
        if (s != BM_OK) {
            return s;
        }
        samples[i] = (double)(bm_cpu_now_ns() - ts);
    }
    *median_out = median_double(samples, n_timed);
    return BM_OK;
}

static bm_status knn_vs_sample(void *ptr, int side, uint32_t calls,
                               uint64_t *ns)
{
    knn_vs_state *st = (knn_vs_state *)ptr;
    if (!st->is_gpu_case) {
        uint64_t t0 = bm_cpu_ticks();
        for (uint32_t c = 0u; c < calls; c++) {
            bm_status s = (side == VS_OURS)
                              ? run_ours_once(st, 0)
                              : run_base_once(st, st->base_idx, 0);
            if (s != BM_OK) {
                return s;
            }
        }
        uint64_t dt = bm_cpu_ticks() - t0;
        *ns = (uint64_t)((double)dt * st->tick_ns + 0.5);
        return BM_OK;
    }

    uint64_t t0 = bm_cpu_now_ns();
    for (uint32_t c = 0u; c < calls; c++) {
        bm_status s = (side == VS_OURS)
                          ? run_ours_once(st, st->ours_use_event)
                          : run_base_once(st, st->base_idx, st->base_use_event);
        if (s != BM_OK) {
            return s;
        }
    }
    *ns = bm_cpu_now_ns() - t0;
    return BM_OK;
}

// ============================================================================
// Request Parsing & Prepare
// ============================================================================

static bm_status parse_knn_request(const vs_request *req, bm_knn_desc *desc,
                                   uint32_t *m_out, bm_knn_mode *mode_out,
                                   int *is_gpu_out, char *msg, size_t msg_sz)
{
    if (req->dim_count != 4) {
        snprintf(msg, msg_sz, "%s expects MxNxDxK (4 dimensions)", req->name);
        return BM_ERR_ARG;
    }
    if (req->dims[0] > UINT32_MAX || req->dims[1] > UINT32_MAX ||
        req->dims[2] > UINT32_MAX || req->dims[3] > UINT32_MAX) {
        snprintf(msg, msg_sz, "%s: dimension exceeds uint32_t", req->name);
        return BM_ERR_RANGE;
    }
    memset(desc, 0, sizeof *desc);
    *m_out = (uint32_t)req->dims[0];
    desc->db_count = (uint32_t)req->dims[1];
    desc->dim = (uint32_t)req->dims[2];
    desc->topk = (uint32_t)req->dims[3];

    if (strcmp(req->name, "cpu.knn.l2.f32") == 0) {
        desc->metric = BM_KNN_L2;
        desc->dtype = BM_KNN_F32;
        *mode_out = BM_KNN_CPU;
        *is_gpu_out = 0;
    } else if (strcmp(req->name, "gpu.knn.ip.f16") == 0) {
        desc->metric = BM_KNN_IP;
        desc->dtype = BM_KNN_F16;
        *mode_out = BM_KNN_GPU;
        *is_gpu_out = 1;
    } else if (strcmp(req->name, "gpu.knn.cosine.f16") == 0) {
        desc->metric = BM_KNN_COSINE;
        desc->dtype = BM_KNN_F16;
        *mode_out = BM_KNN_GPU;
        *is_gpu_out = 1;
    } else if (strcmp(req->name, "gpu.knn.l2.f16") == 0) {
        desc->metric = BM_KNN_L2;
        desc->dtype = BM_KNN_F16;
        *mode_out = BM_KNN_GPU;
        *is_gpu_out = 1;
    } else if (strcmp(req->name, "gpu.knn.l2.f32") == 0) {
        desc->metric = BM_KNN_L2;
        desc->dtype = BM_KNN_F32;
        *mode_out = BM_KNN_GPU;
        *is_gpu_out = 1;
    } else if (strcmp(req->name, "knn.hetero.f16") == 0) {
        desc->metric = BM_KNN_L2;
        desc->dtype = BM_KNN_F16;
        *mode_out = BM_KNN_HETERO;
        *is_gpu_out = 1;
    } else {
        snprintf(msg, msg_sz, "unknown knn case %s", req->name);
        return BM_ERR_ARG;
    }

    if (*m_out == 0u || bm_knn_desc_check(desc) != BM_OK) {
        snprintf(msg, msg_sz, "%s: invalid MxNxDxK dimensions", req->name);
        return BM_ERR_ARG;
    }
    return BM_OK;
}

bm_status vs_knn_prepare(const vs_request *request, vs_pair *pair,
                         char *message, size_t message_size)
{
    memset(pair, 0, sizeof *pair);
    bm_knn_desc desc;
    uint32_t m = 0u;
    bm_knn_mode ours_mode = BM_KNN_GPU;
    int is_gpu_case = 0;
    bm_status status =
        parse_knn_request(request, &desc, &m, &ours_mode, &is_gpu_case, message,
                          message_size);
    if (status != BM_OK) {
        return status;
    }

    knn_vs_state *st = (knn_vs_state *)calloc(1u, sizeof *st);
    if (st == NULL) {
        snprintf(message, message_size, "host allocation failed");
        return BM_ERR_MEMORY;
    }
    st->desc = desc;
    st->m = m;
    st->ours_mode = ours_mode;
    st->is_gpu_case = is_gpu_case;
    st->corrupt = request->corrupt;
    st->tick_ns = bm_clock_tick_ns(BM_CLOCK_COUNTER);
    if (st->tick_ns <= 0.0) {
        st->tick_ns = 1.0;
    }

    const uint32_t n = desc.db_count;
    const uint32_t dim = desc.dim;
    const uint32_t k = desc.topk;
    const size_t eb = (desc.dtype == BM_KNN_F16) ? 2u : 4u;
    const size_t db_bytes = (size_t)n * dim * eb;
    const size_t q_bytes = (size_t)m * dim * eb;
    const size_t out_bytes = (size_t)m * k * sizeof(float);

    st->base_scores = (float *)malloc(out_bytes);
    st->base_indices = (uint32_t *)malloc(out_bytes);
    st->base_q_aux = (float *)calloc((size_t)m, sizeof(float));
    if (!st->base_scores || !st->base_indices || !st->base_q_aux) {
        knn_vs_release(st);
        snprintf(message, message_size, "base output allocation failed");
        return BM_ERR_MEMORY;
    }

    void *db_gen = malloc(db_bytes);
    void *q_gen = malloc(q_bytes);
    if (!db_gen || !q_gen) {
        free(db_gen);
        free(q_gen);
        knn_vs_release(st);
        snprintf(message, message_size, "input generation allocation failed");
        return BM_ERR_MEMORY;
    }
    uint64_t seed = 0x5A179301ull ^ ((uint64_t)m << 32) ^ ((uint64_t)n << 12) ^
                    ((uint64_t)dim << 4) ^ (uint64_t)k ^
                    ((uint64_t)desc.metric << 56) ^
                    ((uint64_t)desc.dtype << 60);
    fill_vectors(db_gen, (size_t)n * dim, desc.dtype, seed);
    fill_vectors(q_gen, (size_t)m * dim, desc.dtype,
                 seed ^ 0xA5A5A5A55A5A5A5Aull);

    knn_ref_data ref;
    status = compute_ref_samples(&desc, m, q_gen, db_gen, &ref);
    if (status != BM_OK) {
        free(db_gen);
        free(q_gen);
        knn_vs_release(st);
        snprintf(message, message_size, "reference computation failed");
        return status;
    }

    @autoreleasepool {
        if (!is_gpu_case) {
            st->cpu_q_ours = malloc(q_bytes);
            st->cpu_scores_ours = (float *)malloc(out_bytes);
            st->cpu_indices_ours = (uint32_t *)malloc(out_bytes);
            st->cblas_db = (float *)malloc(db_bytes);
            st->cblas_q = (float *)malloc(q_bytes);
            st->cblas_db_aux = (float *)calloc((size_t)n, sizeof(float));
            uint64_t cn = KNN_VS_CPU_CHUNK_BYTES / ((uint64_t)m * 4ull);
            if (cn < 64u) {
                cn = 64u;
            }
            if (cn > n) {
                cn = n;
            } else {
                cn = (cn & ~63ull);
                if (cn < 64u) {
                    cn = 64u;
                }
            }
            st->cblas_cn = (uint32_t)cn;
            st->cblas_dots =
                (float *)malloc((size_t)m * st->cblas_cn * sizeof(float));
            if (!st->cpu_q_ours || !st->cpu_scores_ours ||
                !st->cpu_indices_ours || !st->cblas_db || !st->cblas_q ||
                !st->cblas_db_aux || !st->cblas_dots) {
                free_ref_samples(&ref);
                free(db_gen);
                free(q_gen);
                knn_vs_release(st);
                snprintf(message, message_size, "CPU buffer allocation failed");
                return BM_ERR_MEMORY;
            }
            memcpy(st->cpu_q_ours, q_gen, q_bytes);
            memcpy(st->cblas_db, db_gen, db_bytes);
            memcpy(st->cblas_q, q_gen, q_bytes);
            compute_norms_parallel(st->cblas_db, n, dim, dim, BM_KNN_F32,
                                   st->cblas_db_aux, NULL);

            status = bm_cpu_knn_create(&desc, db_gen, 0u, &st->cpu_ours);
            if (status != BM_OK) {
                free_ref_samples(&ref);
                free(db_gen);
                free(q_gen);
                knn_vs_release(st);
                snprintf(message, message_size, "bm_cpu_knn_create failed");
                return status;
            }

            double flops = 2.0 * (double)m * (double)n * (double)dim;
            st->calls = (flops < 2.0e6) ? 16u : 1u;
            pair->calls = st->calls;

            st->cand_count = 0;
            st->cands[st->cand_count] = KNN_CAND_CBLAS;
            st->cand_names[st->cand_count++] =
                (m == 1u) ? "cblas_sgemv+NEON" : "cblas_sgemm+NEON";
        } else {
            status = open_metal(message, message_size);
            if (status != BM_OK) {
                free_ref_samples(&ref);
                free(db_gen);
                free(q_gen);
                knn_vs_release(st);
                return status;
            }

            // Ours GPU / Hetero engine + its own separate Shared Metal buffers
            status = bm_gpu_knn_create((__bridge void *)g_knn_dev,
                                       (__bridge void *)g_knn_queue, &desc,
                                       db_gen, &st->gpu_ours, message,
                                       message_size);
            if (status == BM_OK) {
                status = bm_gpu_knn_prepare(st->gpu_ours, ours_mode, message,
                                            message_size);
            }
            if (status != BM_OK) {
                free_ref_samples(&ref);
                free(db_gen);
                free(q_gen);
                knn_vs_release(st);
                return status;
            }
            st->gpu_q_ours =
                [g_knn_dev newBufferWithLength:q_bytes
                                       options:MTLResourceStorageModeShared];
            st->gpu_scores_ours =
                [g_knn_dev newBufferWithLength:out_bytes
                                       options:MTLResourceStorageModeShared];
            st->gpu_indices_ours =
                [g_knn_dev newBufferWithLength:out_bytes
                                       options:MTLResourceStorageModeShared];
            if (!st->gpu_q_ours || !st->gpu_scores_ours ||
                !st->gpu_indices_ours) {
                free_ref_samples(&ref);
                free(db_gen);
                free(q_gen);
                knn_vs_release(st);
                snprintf(message, message_size,
                         "Metal ours buffer allocation failed");
                return BM_ERR_MEMORY;
            }
            memcpy(st->gpu_q_ours.contents, q_gen, q_bytes);

            // Apple MPSMatrixMultiplication baseline setup
            st->mm_d_stride = (dim + 7u) & ~7u;
            uint64_t mm_cn = KNN_VS_GPU_CHUNK_BYTES / ((uint64_t)m * 4ull);
            if (mm_cn < 64u) {
                mm_cn = 64u;
            }
            if (mm_cn >= n) {
                st->mm_cn = n;
            } else {
                uint32_t c = (uint32_t)(mm_cn & ~63ull);
                st->mm_cn = c >= 64u ? c : 64u;
            }
            size_t mm_row_bytes = (size_t)st->mm_d_stride * eb;
            st->mm_db_buf = [g_knn_dev
                newBufferWithLength:(size_t)n * mm_row_bytes
                            options:MTLResourceStorageModeShared];
            st->mm_q_buf = [g_knn_dev
                newBufferWithLength:(size_t)m * mm_row_bytes
                            options:MTLResourceStorageModeShared];
            st->mm_dots_buf = [g_knn_dev
                newBufferWithLength:(size_t)m * st->mm_cn * sizeof(float)
                            options:MTLResourceStorageModeShared];
            st->mm_db_aux = (float *)calloc((size_t)n, sizeof(float));
            if (!st->mm_db_buf || !st->mm_q_buf || !st->mm_dots_buf ||
                !st->mm_db_aux) {
                free_ref_samples(&ref);
                free(db_gen);
                free(q_gen);
                knn_vs_release(st);
                snprintf(message, message_size, "MPS buffer allocation failed");
                return BM_ERR_MEMORY;
            }
            if (st->mm_d_stride == dim) {
                memcpy(st->mm_db_buf.contents, db_gen, db_bytes);
                memcpy(st->mm_q_buf.contents, q_gen, q_bytes);
            } else {
                memset(st->mm_db_buf.contents, 0, (size_t)n * mm_row_bytes);
                memset(st->mm_q_buf.contents, 0, (size_t)m * mm_row_bytes);
                for (uint32_t r = 0u; r < n; r++) {
                    memcpy((uint8_t *)st->mm_db_buf.contents +
                               (size_t)r * mm_row_bytes,
                           (const uint8_t *)db_gen + (size_t)r * dim * eb,
                           (size_t)dim * eb);
                }
                for (uint32_t r = 0u; r < m; r++) {
                    memcpy((uint8_t *)st->mm_q_buf.contents +
                               (size_t)r * mm_row_bytes,
                           (const uint8_t *)q_gen + (size_t)r * dim * eb,
                           (size_t)dim * eb);
                }
            }
            if (desc.metric == BM_KNN_L2) {
                compute_norms_parallel(st->mm_db_buf.contents, n, dim,
                                       st->mm_d_stride, desc.dtype,
                                       st->mm_db_aux, NULL);
            } else if (desc.metric == BM_KNN_COSINE) {
                compute_norms_parallel(st->mm_db_buf.contents, n, dim,
                                       st->mm_d_stride, desc.dtype, NULL,
                                       st->mm_db_aux);
            }
            st->mm_full = [[MPSMatrixMultiplication alloc]
                 initWithDevice:g_knn_dev
                  transposeLeft:NO
                 transposeRight:YES
                     resultRows:m
                  resultColumns:st->mm_cn
                interiorColumns:dim
                          alpha:1.0
                           beta:0.0];
            uint32_t rem = n % st->mm_cn;
            if (rem != 0u) {
                st->mm_tail = [[MPSMatrixMultiplication alloc]
                     initWithDevice:g_knn_dev
                      transposeLeft:NO
                     transposeRight:YES
                         resultRows:m
                      resultColumns:rem
                    interiorColumns:dim
                              alpha:1.0
                               beta:0.0];
            }

            // Apple MPSGraph baseline setup
            status = build_mpsgraph(st, q_gen, db_gen);
            if (status != BM_OK) {
                free_ref_samples(&ref);
                free(db_gen);
                free(q_gen);
                knn_vs_release(st);
                snprintf(message, message_size, "MPSGraph setup failed");
                return status;
            }

            st->calls = 1u;
            pair->calls = 1u;
            st->cand_count = 0;
            st->cands[st->cand_count] = KNN_CAND_MPS_MM;
            st->cand_names[st->cand_count++] = "mps.mm";
            st->cands[st->cand_count] = KNN_CAND_MPSG_L1;
            st->cand_names[st->cand_count++] = "mpsg.L1";
            st->cands[st->cand_count] = KNN_CAND_MPSG_L0;
            st->cand_names[st->cand_count++] = "mpsg.L0";
            if (st->g_ex_l1 != nil) {
                st->cands[st->cand_count] = KNN_CAND_MPSG_EX_L1;
                st->cand_names[st->cand_count++] = "mpsg.exL1";
            }
            if (st->g_ex_l0 != nil) {
                st->cands[st->cand_count] = KNN_CAND_MPSG_EX_L0;
                st->cand_names[st->cand_count++] = "mpsg.exL0";
            }

            // For FP32 M == 1 on GPU, also race Accelerate cblas_sgemv!
            if (desc.dtype == BM_KNN_F32 && m == 1u) {
                st->cblas_db = (float *)malloc(db_bytes);
                st->cblas_q = (float *)malloc(q_bytes);
                st->cblas_db_aux = (float *)calloc((size_t)n, sizeof(float));
                uint64_t ccn = KNN_VS_CPU_CHUNK_BYTES / 4ull;
                if (ccn > n) {
                    ccn = n;
                }
                st->cblas_cn = (uint32_t)ccn;
                st->cblas_dots =
                    (float *)malloc((size_t)st->cblas_cn * sizeof(float));
                if (st->cblas_db && st->cblas_q && st->cblas_db_aux &&
                    st->cblas_dots) {
                    memcpy(st->cblas_db, db_gen, db_bytes);
                    memcpy(st->cblas_q, q_gen, q_bytes);
                    compute_norms_parallel(st->cblas_db, n, dim, dim,
                                           BM_KNN_F32, st->cblas_db_aux, NULL);
                    st->cands[st->cand_count] = KNN_CAND_CBLAS;
                    st->cand_names[st->cand_count++] = "cblas";
                }
            }
        }

        // Verify & trial EVERY Apple candidate (disqualify buggy ones -> inf)
        int best_ci = 0;
        int best_gpu_ci = -1;
        double best_shown = INFINITY;
        double best_gpu_shown = INFINITY;
        size_t used = 0u;
        pair->trials[0] = '\0';

        for (int ci = 0; ci < st->cand_count; ci++) {
            int cpass = 0;
            char ctxt[sizeof pair->check[0]] = "";
            memset(st->base_scores, 0, out_bytes);
            memset(st->base_indices, 0xFF, out_bytes);
            uint64_t vt0 = bm_cpu_now_ns();
            status = run_base_once(st, ci, 0);
            double first_ns = (double)(bm_cpu_now_ns() - vt0);
            if (status == BM_OK) {
                verify_knn_output(&desc, m, q_gen, db_gen, &ref,
                                  st->base_scores, st->base_indices, 0, &cpass,
                                  ctxt, sizeof ctxt);
            }
            double ns = INFINITY;
            if (status == BM_OK && cpass) {
                status = trial_base_cand(st, ci, 0, first_ns, &ns);
                if (status != BM_OK) {
                    free_ref_samples(&ref);
                    free(db_gen);
                    free(q_gen);
                    knn_vs_release(st);
                    snprintf(message, message_size, "%s: %s trial failed",
                             request->name, st->cand_names[ci]);
                    return status;
                }
            }
            double sh = isfinite(ns) ? shown_4g(ns) : INFINITY;
            if (used < sizeof pair->trials) {
                used += (size_t)snprintf(pair->trials + used,
                                         sizeof pair->trials - used,
                                         "%s%s=%.4g", ci == 0 ? "" : " ",
                                         st->cand_names[ci], ns);
            }
            if (sh < best_shown) {
                best_shown = sh;
                best_ci = ci;
            }
            if (is_gpu_cand(st->cands[ci]) && sh < best_gpu_shown) {
                best_gpu_shown = sh;
                best_gpu_ci = ci;
            }
        }

        // Symmetric MTLSharedEvent .ev trial on the winning Apple GPU candidate
        st->base_idx = best_ci;
        st->base_use_event = 0;
        if (best_gpu_ci >= 0 && isfinite(best_gpu_shown)) {
            double ev_ns = INFINITY;
            status = trial_base_cand(st, best_gpu_ci, 1, best_gpu_shown,
                                     &ev_ns);
            if (status != BM_OK) {
                free_ref_samples(&ref);
                free(db_gen);
                free(q_gen);
                knn_vs_release(st);
                snprintf(message, message_size, "%s: %s.ev trial failed",
                         request->name, st->cand_names[best_gpu_ci]);
                return status;
            }
            if (used < sizeof pair->trials) {
                used += (size_t)snprintf(pair->trials + used,
                                         sizeof pair->trials - used,
                                         " %s.ev=%.4g",
                                         st->cand_names[best_gpu_ci], ev_ns);
            }
            double ev_sh = shown_4g(ev_ns);
            if (ev_sh < best_shown) {
                best_shown = ev_sh;
                st->base_idx = best_gpu_ci;
                st->base_use_event = 1;
            }
        }

        // Final verified run of winning base candidate
        memset(st->base_scores, 0, out_bytes);
        memset(st->base_indices, 0xFF, out_bytes);
        status = run_base_once(st, st->base_idx, st->base_use_event);
        if (status != BM_OK) {
            free_ref_samples(&ref);
            free(db_gen);
            free(q_gen);
            knn_vs_release(st);
            return status;
        }
        verify_knn_output(&desc, m, q_gen, db_gen, &ref, st->base_scores,
                          st->base_indices, 0, &pair->check_pass[VS_BASE],
                          pair->check[VS_BASE], sizeof pair->check[VS_BASE]);

        // Trial/calibrate ours, then run final verified check
        if (!is_gpu_case) {
            memset(st->cpu_scores_ours, 0, out_bytes);
            memset(st->cpu_indices_ours, 0xFF, out_bytes);
            status = run_ours_once(st, 0);
            if (status != BM_OK) {
                free_ref_samples(&ref);
                free(db_gen);
                free(q_gen);
                knn_vs_release(st);
                return status;
            }
            verify_knn_output(&desc, m, q_gen, db_gen, &ref,
                              st->cpu_scores_ours, st->cpu_indices_ours, 1,
                              &pair->check_pass[VS_OURS], pair->check[VS_OURS],
                              sizeof pair->check[VS_OURS]);
        } else {
            if (ours_mode == BM_KNN_HETERO) {
                st->ours_use_event = 1;
                for (int w = 0; w < 3; w++) {
                    status = run_ours_once(st, 1);
                    if (status != BM_OK) {
                        free_ref_samples(&ref);
                        free(db_gen);
                        free(q_gen);
                        knn_vs_release(st);
                        return status;
                    }
                }
            } else {
                double w_wait = INFINITY, w_ev = INFINITY;
                status = trial_ours_gpu(st, 0, &w_wait);
                if (status == BM_OK) {
                    status = trial_ours_gpu(st, 1, &w_ev);
                }
                if (status != BM_OK) {
                    free_ref_samples(&ref);
                    free(db_gen);
                    free(q_gen);
                    knn_vs_release(st);
                    return status;
                }
                st->ours_use_event = (w_ev <= w_wait) ? 1 : 0;
            }
            memset(st->gpu_scores_ours.contents, 0, out_bytes);
            memset(st->gpu_indices_ours.contents, 0xFF, out_bytes);
            status = run_ours_once(st, st->ours_use_event);
            if (status != BM_OK) {
                free_ref_samples(&ref);
                free(db_gen);
                free(q_gen);
                knn_vs_release(st);
                return status;
            }
            verify_knn_output(&desc, m, q_gen, db_gen, &ref,
                              (const float *)st->gpu_scores_ours.contents,
                              (const uint32_t *)st->gpu_indices_ours.contents,
                              1, &pair->check_pass[VS_OURS],
                              pair->check[VS_OURS],
                              sizeof pair->check[VS_OURS]);
        }

        // --corrupt ours / --corrupt base fault-injection gate
        if (st->corrupt == VS_OURS) {
            if (!is_gpu_case) {
                st->cpu_scores_ours[0] = NAN;
                verify_knn_output(&desc, m, q_gen, db_gen, &ref,
                                  st->cpu_scores_ours, st->cpu_indices_ours, 1,
                                  &pair->check_pass[VS_OURS],
                                  pair->check[VS_OURS],
                                  sizeof pair->check[VS_OURS]);
            } else {
                ((float *)st->gpu_scores_ours.contents)[0] = NAN;
                verify_knn_output(
                    &desc, m, q_gen, db_gen, &ref,
                    (const float *)st->gpu_scores_ours.contents,
                    (const uint32_t *)st->gpu_indices_ours.contents, 1,
                    &pair->check_pass[VS_OURS], pair->check[VS_OURS],
                    sizeof pair->check[VS_OURS]);
            }
        } else if (st->corrupt == VS_BASE) {
            st->base_scores[0] = NAN;
            verify_knn_output(&desc, m, q_gen, db_gen, &ref, st->base_scores,
                              st->base_indices, 0, &pair->check_pass[VS_BASE],
                              pair->check[VS_BASE],
                              sizeof pair->check[VS_BASE]);
        }

        // Release unused Apple candidate buffers to keep memory lean
        if (is_gpu_case) {
            knn_cand_kind bk = st->cands[st->base_idx];
            if (bk != KNN_CAND_MPS_MM) {
                st->mm_db_buf = nil;
                st->mm_q_buf = nil;
                st->mm_dots_buf = nil;
                free(st->mm_db_aux);
                st->mm_db_aux = NULL;
                st->mm_full = nil;
                st->mm_tail = nil;
            }
            if (!is_mpsg_cand(bk)) {
                st->g_db_bufs = nil;
                st->g_q_buf = nil;
                st->g_aux_bufs = nil;
                st->g_mask_full_buf = nil;
                st->g_mask_tail_buf = nil;
                st->g_part_s_bufs = nil;
                st->g_part_i_bufs = nil;
                st->g_graph = nil;
                st->g_ex_l1 = nil;
                st->g_ex_l0 = nil;
                st->g_feeds = nil;
                st->g_results = nil;
                st->g_ex_l1_in = nil;
                st->g_ex_l1_out = nil;
                st->g_ex_l0_in = nil;
                st->g_ex_l0_out = nil;
            }
            if (bk != KNN_CAND_CBLAS) {
                free(st->cblas_db);
                free(st->cblas_q);
                free(st->cblas_db_aux);
                free(st->cblas_dots);
                st->cblas_db = NULL;
                st->cblas_q = NULL;
                st->cblas_db_aux = NULL;
                st->cblas_dots = NULL;
            }
        }
    }

    free_ref_samples(&ref);
    free(db_gen);
    free(q_gen);

    pair->flops = 2.0 * (double)m * (double)n * (double)dim;
    pair->bytes = (double)((size_t)m + (size_t)n) * (double)dim * (double)eb +
                  (double)m * (double)k * 8.0;
    pair->state = st;
    pair->sample = knn_vs_sample;
    pair->release = knn_vs_release;
    snprintf(pair->base_call, sizeof pair->base_call, "%s%s",
             st->cand_names[st->base_idx], st->base_use_event ? ".ev" : "");
    return BM_OK;
}
