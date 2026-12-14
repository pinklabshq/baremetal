// SPDX-License-Identifier: Apache-2.0
#import <Accelerate/Accelerate.h>
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <MetalPerformanceShaders/MetalPerformanceShaders.h>
#import <MetalPerformanceShadersGraph/MetalPerformanceShadersGraph.h>
#include <dispatch/dispatch.h>

#include <arm_neon.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "vs.h"

#include <baremetal/img.h>
#include <baremetal/status.h>
#include <baremetal/timing.h>

#define IMG_VS_GPU_TRIAL_SAMPLES 7
#define IMG_VS_GPU_TRIAL_WARM_NS 8000000ull
#define IMG_VS_CPU_TRIAL_SAMPLES 5
#define IMG_VS_CPU_TRIAL_WARM_NS 5000000ull
#define IMG_VS_SPIN_TIMEOUT_NS 15000000000ull
#define IMG_VS_MAX_CANDS 8

typedef enum img_vs_case {
    IMG_VS_GPU_GAUSS_U8 = 0,
    IMG_VS_GPU_BILAT_U8 = 1,
    IMG_VS_GPU_RESIZE_F32 = 2,
    IMG_VS_CPU_GAUSS_F32 = 3,
    IMG_VS_HETERO_HIST_U8 = 4,
    IMG_VS_HETERO_GAUSS_F32 = 5,
} img_vs_case;

typedef enum img_cand_kind {
    CAND_VIMAGE_SEP_U8 = 0,
    CAND_VIMAGE_SEP_F32 = 1,
    CAND_VIMAGE_2D_F32 = 2,
    CAND_VIMAGE_SCALE_F32 = 3,
    CAND_VIMAGE_HIST_U8 = 4,
    CAND_CPU_BILAT_U8 = 5,
    CAND_MPS_GAUSS_LIN = 6,
    CAND_MPS_GAUSS_PRIV = 7,
    CAND_MPS_CONV2P_PRIV = 8,
    CAND_MPS_LANCZOS_LIN = 9,
    CAND_MPS_LANCZOS_PRIV = 10,
    CAND_MPS_HIST_LIN = 11,
    CAND_MPS_HIST_PRIV = 12,
    CAND_MPSG_L1 = 13,
    CAND_MPSG_L0 = 14,
    CAND_MPSG_EX_L1 = 15,
    CAND_MPSG_EX_L0 = 16,
} img_cand_kind;

static id<MTLDevice> g_img_dev;
static id<MTLCommandQueue> g_img_queue;
static id<MTLSharedEvent> g_img_ev;
static uint64_t g_img_sig;

static bm_status open_metal(char *message, size_t message_size)
{
    if (g_img_dev != nil) {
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
    g_img_dev = dev;
    g_img_queue = q;
    g_img_ev = ev;
    return BM_OK;
}

static uint64_t splitmix64(uint64_t *s)
{
    uint64_t z = (*s += 0x9e3779b97f4a7c15ull);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    return z ^ (z >> 31);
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

static int is_gpu_cand(img_cand_kind k)
{
    return k >= CAND_MPS_GAUSS_LIN;
}

static int is_priv_dst_cand(img_cand_kind k)
{
    return k == CAND_MPS_GAUSS_PRIV || k == CAND_MPS_CONV2P_PRIV ||
           k == CAND_MPS_LANCZOS_PRIV;
}

static bm_status wait_cmd_buf(id<MTLCommandBuffer> cb, int use_event)
{
    if (use_event) {
        uint64_t sig = ++g_img_sig;
        [cb encodeSignalEvent:g_img_ev value:sig];
        [cb commit];
        uint64_t t0 = bm_cpu_now_ns();
        while (g_img_ev.signaledValue < sig) {
            __asm__ volatile("yield");
            if (bm_cpu_now_ns() - t0 > IMG_VS_SPIN_TIMEOUT_NS) {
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

static uint8_t quant_u8_d(double v)
{
    if (!(v > 0.0)) {
        return 0u;
    }
    if (v >= 255.0) {
        return 255u;
    }
    return (uint8_t)floor(v + 0.5);
}

static int32_t clamp_i32(int32_t v, int32_t lo, int32_t hi)
{
    return v < lo ? lo : (v > hi ? hi : v);
}

static void build_gauss_d(uint32_t r, float sigma, double *wk, float *wf)
{
    uint32_t klen = 2u * r + 1u;
    double inv2s2 = -0.5 / ((double)sigma * (double)sigma);
    double sum = 0.0;
    for (uint32_t i = 0u; i < klen; i++) {
        double d = (double)((int32_t)i - (int32_t)r);
        wk[i] = exp(d * d * inv2s2);
        sum += wk[i];
    }
    for (uint32_t i = 0u; i < klen; i++) {
        wk[i] /= sum;
        wf[i] = (float)wk[i];
    }
}

static void fill_u8_rgba(uint8_t *p, uint32_t w, uint32_t h, uint64_t seed)
{
    uint64_t rng = seed;
    for (uint32_t y = 0u; y < h; y++) {
        double fy = (double)y / (double)(h > 1u ? h - 1u : 1u);
        for (uint32_t x = 0u; x < w; x++) {
            double fx = (double)x / (double)(w > 1u ? w - 1u : 1u);
            uint64_t r = splitmix64(&rng);
            int step = ((x / 32u + y / 32u) & 1u) ? 45 : -35;
            double b0 = 128.0 + 70.0 * sin(fx * 17.0 + fy * 11.0) + step;
            double b1 = 120.0 + 65.0 * cos(fx * 13.0 - fy * 19.0) - step * 0.7;
            double b2 = 132.0 + 60.0 * sin((fx + fy) * 23.0) + step * 0.5;
            int n0 = (int)(r & 31u) - 16;
            int n1 = (int)((r >> 8) & 31u) - 16;
            int n2 = (int)((r >> 16) & 31u) - 16;
            size_t off = ((size_t)y * w + x) * 4u;
            p[off + 0u] = quant_u8_d(b0 + n0);
            p[off + 1u] = quant_u8_d(b1 + n1);
            p[off + 2u] = quant_u8_d(b2 + n2);
            p[off + 3u] = (uint8_t)((r >> 24) & 255u);
        }
    }
}

static void fill_f32_rgba(float *p, uint32_t w, uint32_t h, uint64_t seed)
{
    uint64_t rng = seed;
    for (uint32_t y = 0u; y < h; y++) {
        double fy = (double)y / (double)(h > 1u ? h - 1u : 1u);
        for (uint32_t x = 0u; x < w; x++) {
            double fx = (double)x / (double)(w > 1u ? w - 1u : 1u);
            uint64_t r = splitmix64(&rng);
            double n0 = (double)(r & 0xffffu) * (1.0 / 65535.0);
            double n1 = (double)((r >> 16) & 0xffffu) * (1.0 / 65535.0);
            double n2 = (double)((r >> 32) & 0xffffu) * (1.0 / 65535.0);
            double n3 = (double)((r >> 48) & 0xffffu) * (1.0 / 65535.0);
            double s0 = 0.5 + 0.35 * sin(fx * 19.0 + fy * 13.0);
            double s1 = 0.5 + 0.35 * cos(fx * 15.0 - fy * 21.0);
            double s2 = 0.5 + 0.35 * sin((fx - fy) * 17.0);
            size_t off = ((size_t)y * w + x) * 4u;
            p[off + 0u] = (float)(0.85 * s0 + 0.15 * n0);
            p[off + 1u] = (float)(0.85 * s1 + 0.15 * n1);
            p[off + 2u] = (float)(0.85 * s2 + 0.15 * n2);
            p[off + 3u] = (float)(0.25 + 0.75 * n3);
        }
    }
}

// ---------------------------------------------------------------------------
// Parallel Pure-Double Reference Implementations (100% pixels/bins verified)
// ---------------------------------------------------------------------------

static void ref_gauss_u8(const uint8_t *src, uint32_t w, uint32_t h, uint32_t r,
                         const double *wk, uint8_t *ref_out)
{
    double *tmp = (double *)malloc((size_t)w * h * 4u * sizeof(double));
    if (tmp == NULL) {
        return;
    }
    int32_t ir = (int32_t)r;
    int32_t wm1 = (int32_t)w - 1;
    int32_t hm1 = (int32_t)h - 1;
    dispatch_queue_t dq =
        dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
    dispatch_apply(h, dq, ^(size_t yy) {
        const uint8_t *srow = src + yy * (size_t)w * 4u;
        double *trow = tmp + yy * (size_t)w * 4u;
        for (uint32_t x = 0u; x < w; x++) {
            double a0 = 0.0, a1 = 0.0, a2 = 0.0, a3 = 0.0;
            for (int32_t d = -ir; d <= ir; d++) {
                int32_t sx = clamp_i32((int32_t)x + d, 0, wm1);
                double k = wk[d + ir];
                const uint8_t *sp = srow + (size_t)sx * 4u;
                a0 += (double)sp[0] * k;
                a1 += (double)sp[1] * k;
                a2 += (double)sp[2] * k;
                a3 += (double)sp[3] * k;
            }
            double *tp = trow + (size_t)x * 4u;
            tp[0] = a0;
            tp[1] = a1;
            tp[2] = a2;
            tp[3] = a3;
        }
    });
    dispatch_apply(h, dq, ^(size_t yy) {
        uint8_t *drow = ref_out + yy * (size_t)w * 4u;
        for (uint32_t x = 0u; x < w; x++) {
            double a0 = 0.0, a1 = 0.0, a2 = 0.0, a3 = 0.0;
            for (int32_t d = -ir; d <= ir; d++) {
                int32_t sy = clamp_i32((int32_t)yy + d, 0, hm1);
                double k = wk[d + ir];
                const double *tp = tmp + ((size_t)sy * w + x) * 4u;
                a0 += tp[0] * k;
                a1 += tp[1] * k;
                a2 += tp[2] * k;
                a3 += tp[3] * k;
            }
            uint8_t *dp = drow + (size_t)x * 4u;
            dp[0] = quant_u8_d(a0);
            dp[1] = quant_u8_d(a1);
            dp[2] = quant_u8_d(a2);
            dp[3] = quant_u8_d(a3);
        }
    });
    free(tmp);
}

static void ref_gauss_f32(const float *src, uint32_t w, uint32_t h, uint32_t r,
                          const double *wk, double *ref_out)
{
    double *tmp = (double *)malloc((size_t)w * h * 4u * sizeof(double));
    if (tmp == NULL) {
        return;
    }
    int32_t ir = (int32_t)r;
    int32_t wm1 = (int32_t)w - 1;
    int32_t hm1 = (int32_t)h - 1;
    dispatch_queue_t dq =
        dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
    dispatch_apply(h, dq, ^(size_t yy) {
        const float *srow = src + yy * (size_t)w * 4u;
        double *trow = tmp + yy * (size_t)w * 4u;
        for (uint32_t x = 0u; x < w; x++) {
            double a0 = 0.0, a1 = 0.0, a2 = 0.0, a3 = 0.0;
            for (int32_t d = -ir; d <= ir; d++) {
                int32_t sx = clamp_i32((int32_t)x + d, 0, wm1);
                double k = wk[d + ir];
                const float *sp = srow + (size_t)sx * 4u;
                a0 += (double)sp[0] * k;
                a1 += (double)sp[1] * k;
                a2 += (double)sp[2] * k;
                a3 += (double)sp[3] * k;
            }
            double *tp = trow + (size_t)x * 4u;
            tp[0] = a0;
            tp[1] = a1;
            tp[2] = a2;
            tp[3] = a3;
        }
    });
    dispatch_apply(h, dq, ^(size_t yy) {
        double *drow = ref_out + yy * (size_t)w * 4u;
        for (uint32_t x = 0u; x < w; x++) {
            double a0 = 0.0, a1 = 0.0, a2 = 0.0, a3 = 0.0;
            for (int32_t d = -ir; d <= ir; d++) {
                int32_t sy = clamp_i32((int32_t)yy + d, 0, hm1);
                double k = wk[d + ir];
                const double *tp = tmp + ((size_t)sy * w + x) * 4u;
                a0 += tp[0] * k;
                a1 += tp[1] * k;
                a2 += tp[2] * k;
                a3 += tp[3] * k;
            }
            double *dp = drow + (size_t)x * 4u;
            dp[0] = a0;
            dp[1] = a1;
            dp[2] = a2;
            dp[3] = a3;
        }
    });
    free(tmp);
}

static void ref_bilat_u8(const uint8_t *src, uint32_t w, uint32_t h, uint32_t r,
                         float sigma_space, float sigma_range, uint8_t *ref_out)
{
    double sp_d[2 * BM_IMG_MAX_BILATERAL_RADIUS + 1];
    double rlut_d[256];
    double inv2ss = -0.5 / ((double)sigma_space * (double)sigma_space);
    double inv2sr = -0.5 / ((double)sigma_range * (double)sigma_range);
    int32_t ir = (int32_t)r;
    for (int32_t d = -ir; d <= ir; d++) {
        sp_d[d + ir] = exp((double)(d * d) * inv2ss);
    }
    for (int i = 0; i < 256; i++) {
        rlut_d[i] = exp((double)(i * i) * inv2sr);
    }
    const double *sp_p = sp_d;
    const double *rl_p = rlut_d;
    int32_t wm1 = (int32_t)w - 1;
    int32_t hm1 = (int32_t)h - 1;
    dispatch_queue_t dq =
        dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
    dispatch_apply(h, dq, ^(size_t yy) {
        const uint8_t *crow = src + yy * (size_t)w * 4u;
        uint8_t *drow = ref_out + yy * (size_t)w * 4u;
        for (uint32_t x = 0u; x < w; x++) {
            const uint8_t *cp = crow + (size_t)x * 4u;
            int32_t cr = cp[0], cg = cp[1], cb = cp[2];
            double s0 = 0.0, s1 = 0.0, s2 = 0.0, ws = 0.0;
            for (int32_t dy = -ir; dy <= ir; dy++) {
                int32_t sy = clamp_i32((int32_t)yy + dy, 0, hm1);
                double wy = sp_p[dy + ir];
                const uint8_t *qrow = src + (size_t)sy * w * 4u;
                for (int32_t dx = -ir; dx <= ir; dx++) {
                    int32_t sx = clamp_i32((int32_t)x + dx, 0, wm1);
                    const uint8_t *qp = qrow + (size_t)sx * 4u;
                    int32_t dr = abs((int32_t)qp[0] - cr);
                    int32_t dg = abs((int32_t)qp[1] - cg);
                    int32_t db = abs((int32_t)qp[2] - cb);
                    double wt = wy * sp_p[dx + ir] *
                                (rl_p[dr] * rl_p[dg] * rl_p[db]);
                    s0 += (double)qp[0] * wt;
                    s1 += (double)qp[1] * wt;
                    s2 += (double)qp[2] * wt;
                    ws += wt;
                }
            }
            uint8_t *dp = drow + (size_t)x * 4u;
            dp[0] = quant_u8_d(s0 / ws);
            dp[1] = quant_u8_d(s1 / ws);
            dp[2] = quant_u8_d(s2 / ws);
            dp[3] = cp[3];
        }
    });
}

static double lanczos3_d(double u)
{
    double au = fabs(u);
    if (au < 1e-12) {
        return 1.0;
    }
    if (au >= 3.0) {
        return 0.0;
    }
    double px = M_PI * au;
    double px3 = px / 3.0;
    return (sin(px) * sin(px3)) / (px * px3);
}

static void ref_resize_lanczos3_f32(const float *src, uint32_t sw, uint32_t sh,
                                    uint32_t dw, uint32_t dh, double *ref_out)
{
    double *tmp = (double *)malloc((size_t)sh * dw * 4u * sizeof(double));
    if (tmp == NULL) {
        return;
    }
    double rx = (double)sw / (double)dw;
    double ry = (double)sh / (double)dh;
    double fx = rx > 1.0 ? rx : 1.0;
    double fy = ry > 1.0 ? ry : 1.0;
    double supx = 3.0 * fx;
    double supy = 3.0 * fy;
    int32_t swm1 = (int32_t)sw - 1;
    int32_t shm1 = (int32_t)sh - 1;

    dispatch_queue_t dq =
        dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
    dispatch_apply(sh, dq, ^(size_t sy) {
        const float *srow = src + sy * (size_t)sw * 4u;
        double *trow = tmp + sy * (size_t)dw * 4u;
        for (uint32_t x = 0u; x < dw; x++) {
            double s = ((double)x + 0.5) * rx - 0.5;
            int32_t t0 = (int32_t)ceil(s - supx);
            int32_t t1 = (int32_t)floor(s + supx);
            if (t1 < t0) {
                t0 = (int32_t)floor(s + 0.5);
                t1 = t0;
            }
            double a0 = 0.0, a1 = 0.0, a2 = 0.0, a3 = 0.0, ws = 0.0;
            for (int32_t t = t0; t <= t1; t++) {
                double w = lanczos3_d((s - (double)t) / fx);
                ws += w;
                const float *sp = srow + (size_t)clamp_i32(t, 0, swm1) * 4u;
                a0 += (double)sp[0] * w;
                a1 += (double)sp[1] * w;
                a2 += (double)sp[2] * w;
                a3 += (double)sp[3] * w;
            }
            double inv = fabs(ws) > 1e-15 ? (1.0 / ws) : 0.0;
            double *tp = trow + (size_t)x * 4u;
            tp[0] = a0 * inv;
            tp[1] = a1 * inv;
            tp[2] = a2 * inv;
            tp[3] = a3 * inv;
        }
    });
    dispatch_apply(dh, dq, ^(size_t dy) {
        double *drow = ref_out + dy * (size_t)dw * 4u;
        double s = ((double)dy + 0.5) * ry - 0.5;
        int32_t t0 = (int32_t)ceil(s - supy);
        int32_t t1 = (int32_t)floor(s + supy);
        if (t1 < t0) {
            t0 = (int32_t)floor(s + 0.5);
            t1 = t0;
        }
        double ws = 0.0;
        for (int32_t t = t0; t <= t1; t++) {
            ws += lanczos3_d((s - (double)t) / fy);
        }
        double inv = fabs(ws) > 1e-15 ? (1.0 / ws) : 0.0;
        for (uint32_t x = 0u; x < dw; x++) {
            double a0 = 0.0, a1 = 0.0, a2 = 0.0, a3 = 0.0;
            for (int32_t t = t0; t <= t1; t++) {
                double w = lanczos3_d((s - (double)t) / fy) * inv;
                const double *tp =
                    tmp + ((size_t)clamp_i32(t, 0, shm1) * dw + x) * 4u;
                a0 += tp[0] * w;
                a1 += tp[1] * w;
                a2 += tp[2] * w;
                a3 += tp[3] * w;
            }
            double *dp = drow + (size_t)x * 4u;
            dp[0] = a0;
            dp[1] = a1;
            dp[2] = a2;
            dp[3] = a3;
        }
    });
    free(tmp);
}

static void ref_hist_u8(const uint8_t *src, uint32_t w, uint32_t h,
                        uint32_t *hist_out)
{
    memset(hist_out, 0, 4u * 256u * sizeof(uint32_t));
    size_t npix = (size_t)w * h;
    for (size_t i = 0u; i < npix; i++) {
        hist_out[0u * 256u + src[4u * i + 0u]]++;
        hist_out[1u * 256u + src[4u * i + 1u]]++;
        hist_out[2u * 256u + src[4u * i + 2u]]++;
        hist_out[3u * 256u + src[4u * i + 3u]]++;
    }
}

// Independent 10-core NEON + range-LUT CPU bilateral baseline (uses GCD + NEON,
// zero calls to libbaremetal) for racing gpu.img.bilateral.u8 alongside
// MPSGraph.
static void apple_cpu_bilat_u8(const uint8_t *src, uint8_t *dst, uint32_t w,
                               uint32_t h, uint32_t r, const float *sp,
                               const float *rlut)
{
    int32_t ir = (int32_t)r;
    int32_t wm1 = (int32_t)w - 1;
    int32_t hm1 = (int32_t)h - 1;
    dispatch_queue_t dq =
        dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
    const uint32_t parts = 10u;
    dispatch_apply(parts, dq, ^(size_t p) {
        uint32_t y0 = (uint32_t)(((uint64_t)p * h) / parts);
        uint32_t y1 = (uint32_t)(((uint64_t)(p + 1u) * h) / parts);
        for (uint32_t y = y0; y < y1; y++) {
            const uint8_t *crow = src + (size_t)y * w * 4u;
            uint8_t *drow = dst + (size_t)y * w * 4u;
            for (uint32_t x = 0u; x < w; x++) {
                const uint8_t *cp = crow + (size_t)x * 4u;
                int32_t cr = cp[0], cg = cp[1], cb = cp[2];
                float32x4_t acc = vdupq_n_f32(0.0f);
                int int_x = ((int32_t)x >= ir && (int32_t)x + ir <= wm1);
                for (int32_t dy = -ir; dy <= ir; dy++) {
                    int32_t sy = clamp_i32((int32_t)y + dy, 0, hm1);
                    float wy = sp[dy + ir];
                    const uint8_t *qrow = src + (size_t)sy * w * 4u;
                    if (int_x) {
                        const uint8_t *qp =
                            qrow + (size_t)((int32_t)x - ir) * 4u;
                        for (int32_t dx = -ir; dx <= ir; dx++, qp += 4) {
                            int32_t dr = abs((int32_t)qp[0] - cr);
                            int32_t dg = abs((int32_t)qp[1] - cg);
                            int32_t db = abs((int32_t)qp[2] - cb);
                            float wt = wy * sp[dx + ir] *
                                       (rlut[dr] * rlut[dg] * rlut[db]);
                            float32x4_t qv = {(float)qp[0], (float)qp[1],
                                              (float)qp[2], 1.0f};
                            acc = vfmaq_n_f32(acc, qv, wt);
                        }
                    } else {
                        for (int32_t dx = -ir; dx <= ir; dx++) {
                            int32_t sx = clamp_i32((int32_t)x + dx, 0, wm1);
                            const uint8_t *qp = qrow + (size_t)sx * 4u;
                            int32_t dr = abs((int32_t)qp[0] - cr);
                            int32_t dg = abs((int32_t)qp[1] - cg);
                            int32_t db = abs((int32_t)qp[2] - cb);
                            float wt = wy * sp[dx + ir] *
                                       (rlut[dr] * rlut[dg] * rlut[db]);
                            float32x4_t qv = {(float)qp[0], (float)qp[1],
                                              (float)qp[2], 1.0f};
                            acc = vfmaq_n_f32(acc, qv, wt);
                        }
                    }
                }
                float inv = 1.0f / vgetq_lane_f32(acc, 3);
                uint8_t *dp = drow + (size_t)x * 4u;
                dp[0] = quant_u8_d((double)(vgetq_lane_f32(acc, 0) * inv));
                dp[1] = quant_u8_d((double)(vgetq_lane_f32(acc, 1) * inv));
                dp[2] = quant_u8_d((double)(vgetq_lane_f32(acc, 2) * inv));
                dp[3] = cp[3];
            }
        }
    });
}

// ---------------------------------------------------------------------------
// State Struct
// ---------------------------------------------------------------------------

typedef struct img_vs_state {
    img_vs_case which;
    uint32_t src_w, src_h, dst_w, dst_h;
    uint32_t radius;
    float sigma_space;
    float sigma_range;
    bm_img_desc src_desc;
    bm_img_desc dst_desc;
    int is_gpu_case;
    int is_hetero_case;
    int corrupt;
    uint32_t calls;

    int cand_count;
    img_cand_kind cands[IMG_VS_MAX_CANDS];
    const char *cand_names[IMG_VS_MAX_CANDS];
    int base_idx;
    int base_use_event;
    int ours_use_event;

    // Kernels for Gaussian / Bilateral CPU baselines
    float gauss_f[64];
    int16_t gauss_i16[64];
    int32_t gauss_div;
    float *gauss_2d_f;
    float bilat_sp[32];
    float bilat_rlut[256];

    // CPU buffers (cpu.img.gaussian.f32 or vImage / CPU candidates on GPU cases)
    void *cpu_src[2];
    void *cpu_dst[2];
    void *vimg_tmp_img;
    void *vimg_scratch;
    vImagePixelCount vimg_hist[4][256];

    // Metal GPU buffers (ours & base separate!)
    bm_gpu_img *gpu_eng;
    id<MTLBuffer> gpu_src[2];
    id<MTLBuffer> gpu_dst[2];
    id<MTLBuffer> gpu_hist[2];
    id<MTLBuffer> stage_buf; // private->shared verify staging (outside timing)

    // Apple MPSImage textures & filters (zero-copy linear AND pre-uploaded priv)
    id<MTLTexture> lin_src;
    id<MTLTexture> lin_dst;
    id<MTLTexture> priv_src;
    id<MTLTexture> priv_tmp;
    id<MTLTexture> priv_dst;
    MPSImageGaussianBlur *mps_gauss;
    MPSImageConvolution *mps_conv_h;
    MPSImageConvolution *mps_conv_v;
    MPSImageLanczosScale *mps_lanczos;
    MPSImageHistogram *mps_hist;

    // Apple MPSGraph bilateral
    MPSGraph *graph;
    NSDictionary<MPSGraphTensor *, MPSGraphTensorData *> *feeds;
    NSDictionary<MPSGraphTensor *, MPSGraphTensorData *> *results;
    MPSGraphExecutionDescriptor *ed_l1;
    MPSGraphExecutionDescriptor *ed_l0;
    MPSGraphExecutable *ex_l1;
    MPSGraphExecutable *ex_l0;
    NSArray<MPSGraphTensorData *> *ex_l1_in;
    NSArray<MPSGraphTensorData *> *ex_l1_out;
    NSArray<MPSGraphTensorData *> *ex_l0_in;
    NSArray<MPSGraphTensorData *> *ex_l0_out;
    id<MTLBuffer> mpsg_src_buf;
    id<MTLBuffer> mpsg_dst_buf;
} img_vs_state;

static void img_vs_release(void *ptr)
{
    img_vs_state *st = (img_vs_state *)ptr;
    if (st == NULL) {
        return;
    }
    bm_gpu_img_free(st->gpu_eng);
    free(st->gauss_2d_f);
    free(st->vimg_tmp_img);
    free(st->vimg_scratch);
    for (int s = 0; s < 2; s++) {
        free(st->cpu_src[s]);
        free(st->cpu_dst[s]);
        st->gpu_src[s] = nil;
        st->gpu_dst[s] = nil;
        st->gpu_hist[s] = nil;
    }
    st->stage_buf = nil;
    st->lin_src = nil;
    st->lin_dst = nil;
    st->priv_src = nil;
    st->priv_tmp = nil;
    st->priv_dst = nil;
    st->mps_gauss = nil;
    st->mps_conv_h = nil;
    st->mps_conv_v = nil;
    st->mps_lanczos = nil;
    st->mps_hist = nil;
    st->graph = nil;
    st->feeds = nil;
    st->results = nil;
    st->ed_l1 = nil;
    st->ed_l0 = nil;
    st->ex_l1 = nil;
    st->ex_l0 = nil;
    st->ex_l1_in = nil;
    st->ex_l1_out = nil;
    st->ex_l0_in = nil;
    st->ex_l0_out = nil;
    st->mpsg_src_buf = nil;
    st->mpsg_dst_buf = nil;
    free(st);
}

// ---------------------------------------------------------------------------
// Candidate Runners
// ---------------------------------------------------------------------------

static bm_status run_base_once(img_vs_state *st, int ci, int use_event)
{
    img_cand_kind k = st->cands[ci];
    uint32_t w = st->src_w, h = st->src_h;
    uint32_t klen = 2u * st->radius + 1u;

    switch (k) {
    case CAND_VIMAGE_SEP_U8: {
        vImage_Buffer vs = {st->cpu_src[VS_BASE], h, w, (size_t)w * 4u};
        vImage_Buffer vt = {st->vimg_tmp_img, h, w, (size_t)w * 4u};
        vImage_Buffer vd = {st->cpu_dst[VS_BASE], h, w, (size_t)w * 4u};
        Pixel_8888 bg = {0, 0, 0, 0};
        vImage_Error e1 = vImageConvolve_ARGB8888(
            &vs, &vt, st->vimg_scratch, 0, 0, st->gauss_i16, 1u, klen,
            st->gauss_div, bg, kvImageEdgeExtend);
        vImage_Error e2 = vImageConvolve_ARGB8888(
            &vt, &vd, st->vimg_scratch, 0, 0, st->gauss_i16, klen, 1u,
            st->gauss_div, bg, kvImageEdgeExtend);
        return (e1 == kvImageNoError && e2 == kvImageNoError) ? BM_OK
                                                              : BM_ERR_ARG;
    }
    case CAND_VIMAGE_SEP_F32: {
        vImage_Buffer vs = {st->cpu_src[VS_BASE], h, w, (size_t)w * 16u};
        vImage_Buffer vt = {st->vimg_tmp_img, h, w, (size_t)w * 16u};
        vImage_Buffer vd = {st->cpu_dst[VS_BASE], h, w, (size_t)w * 16u};
        Pixel_FFFF bg = {0, 0, 0, 0};
        vImage_Error e1 = vImageConvolve_ARGBFFFF(
            &vs, &vt, st->vimg_scratch, 0, 0, st->gauss_f, 1u, klen, bg,
            kvImageEdgeExtend);
        vImage_Error e2 = vImageConvolve_ARGBFFFF(
            &vt, &vd, st->vimg_scratch, 0, 0, st->gauss_f, klen, 1u, bg,
            kvImageEdgeExtend);
        return (e1 == kvImageNoError && e2 == kvImageNoError) ? BM_OK
                                                              : BM_ERR_ARG;
    }
    case CAND_VIMAGE_2D_F32: {
        vImage_Buffer vs = {st->cpu_src[VS_BASE], h, w, (size_t)w * 16u};
        vImage_Buffer vd = {st->cpu_dst[VS_BASE], h, w, (size_t)w * 16u};
        Pixel_FFFF bg = {0, 0, 0, 0};
        vImage_Error e = vImageConvolve_ARGBFFFF(
            &vs, &vd, st->vimg_scratch, 0, 0, st->gauss_2d_f, klen, klen, bg,
            kvImageEdgeExtend);
        return e == kvImageNoError ? BM_OK : BM_ERR_ARG;
    }
    case CAND_VIMAGE_SCALE_F32: {
        vImage_Buffer vs = {st->cpu_src[VS_BASE], st->src_h, st->src_w,
                            (size_t)st->src_w * 16u};
        vImage_Buffer vd = {st->cpu_dst[VS_BASE], st->dst_h, st->dst_w,
                            (size_t)st->dst_w * 16u};
        vImage_Error e =
            vImageScale_ARGBFFFF(&vs, &vd, st->vimg_scratch, kvImageNoFlags);
        return e == kvImageNoError ? BM_OK : BM_ERR_ARG;
    }
    case CAND_VIMAGE_HIST_U8: {
        vImage_Buffer vs = {st->cpu_src[VS_BASE], h, w, (size_t)w * 4u};
        vImagePixelCount *hp[4] = {st->vimg_hist[0], st->vimg_hist[1],
                                   st->vimg_hist[2], st->vimg_hist[3]};
        vImage_Error e = vImageHistogramCalculation_ARGB8888(&vs, hp, 0);
        return e == kvImageNoError ? BM_OK : BM_ERR_ARG;
    }
    case CAND_CPU_BILAT_U8: {
        apple_cpu_bilat_u8((const uint8_t *)st->cpu_src[VS_BASE],
                           (uint8_t *)st->cpu_dst[VS_BASE], w, h, st->radius,
                           st->bilat_sp, st->bilat_rlut);
        return BM_OK;
    }
    case CAND_MPS_GAUSS_LIN: {
        @autoreleasepool {
            id<MTLCommandBuffer> cb = [g_img_queue commandBuffer];
            [st->mps_gauss encodeToCommandBuffer:cb
                                   sourceTexture:st->lin_src
                              destinationTexture:st->lin_dst];
            return wait_cmd_buf(cb, use_event);
        }
    }
    case CAND_MPS_GAUSS_PRIV: {
        @autoreleasepool {
            id<MTLCommandBuffer> cb = [g_img_queue commandBuffer];
            [st->mps_gauss encodeToCommandBuffer:cb
                                   sourceTexture:st->priv_src
                              destinationTexture:st->priv_dst];
            return wait_cmd_buf(cb, use_event);
        }
    }
    case CAND_MPS_CONV2P_PRIV: {
        @autoreleasepool {
            id<MTLCommandBuffer> cb = [g_img_queue commandBuffer];
            [st->mps_conv_h encodeToCommandBuffer:cb
                                    sourceTexture:st->priv_src
                               destinationTexture:st->priv_tmp];
            [st->mps_conv_v encodeToCommandBuffer:cb
                                    sourceTexture:st->priv_tmp
                               destinationTexture:st->priv_dst];
            return wait_cmd_buf(cb, use_event);
        }
    }
    case CAND_MPS_LANCZOS_LIN: {
        @autoreleasepool {
            id<MTLCommandBuffer> cb = [g_img_queue commandBuffer];
            [st->mps_lanczos encodeToCommandBuffer:cb
                                     sourceTexture:st->lin_src
                                destinationTexture:st->lin_dst];
            return wait_cmd_buf(cb, use_event);
        }
    }
    case CAND_MPS_LANCZOS_PRIV: {
        @autoreleasepool {
            id<MTLCommandBuffer> cb = [g_img_queue commandBuffer];
            [st->mps_lanczos encodeToCommandBuffer:cb
                                     sourceTexture:st->priv_src
                                destinationTexture:st->priv_dst];
            return wait_cmd_buf(cb, use_event);
        }
    }
    case CAND_MPS_HIST_LIN: {
        @autoreleasepool {
            id<MTLCommandBuffer> cb = [g_img_queue commandBuffer];
            [st->mps_hist encodeToCommandBuffer:cb
                                  sourceTexture:st->lin_src
                                      histogram:st->gpu_hist[VS_BASE]
                                histogramOffset:0u];
            return wait_cmd_buf(cb, use_event);
        }
    }
    case CAND_MPS_HIST_PRIV: {
        @autoreleasepool {
            id<MTLCommandBuffer> cb = [g_img_queue commandBuffer];
            [st->mps_hist encodeToCommandBuffer:cb
                                  sourceTexture:st->priv_src
                                      histogram:st->gpu_hist[VS_BASE]
                                histogramOffset:0u];
            return wait_cmd_buf(cb, use_event);
        }
    }
    case CAND_MPSG_L1:
    case CAND_MPSG_L0: {
        @autoreleasepool {
            MPSCommandBuffer *mcb =
                [MPSCommandBuffer commandBufferFromCommandQueue:g_img_queue];
            [st->graph encodeToCommandBuffer:mcb
                                       feeds:st->feeds
                            targetOperations:nil
                           resultsDictionary:st->results
                         executionDescriptor:(k == CAND_MPSG_L1 ? st->ed_l1
                                                                : st->ed_l0)];
            return wait_cmd_buf(mcb.commandBuffer, use_event);
        }
    }
    case CAND_MPSG_EX_L1:
    case CAND_MPSG_EX_L0: {
        @autoreleasepool {
            MPSCommandBuffer *mcb =
                [MPSCommandBuffer commandBufferFromCommandQueue:g_img_queue];
            MPSGraphExecutable *ex =
                (k == CAND_MPSG_EX_L1) ? st->ex_l1 : st->ex_l0;
            [ex encodeToCommandBuffer:mcb
                          inputsArray:(k == CAND_MPSG_EX_L1 ? st->ex_l1_in
                                                            : st->ex_l0_in)
                         resultsArray:(k == CAND_MPSG_EX_L1 ? st->ex_l1_out
                                                            : st->ex_l0_out)
                  executionDescriptor:nil];
            return wait_cmd_buf(mcb.commandBuffer, use_event);
        }
    }
    }
    return BM_ERR_ARG;
}

static bm_status run_ours_once(img_vs_state *st, int use_event)
{
    switch (st->which) {
    case IMG_VS_CPU_GAUSS_F32:
        return bm_cpu_img_gaussian(&st->src_desc, st->cpu_src[VS_OURS],
                                   &st->dst_desc, st->cpu_dst[VS_OURS],
                                   st->radius, st->sigma_space,
                                   BM_IMG_BORDER_CLAMP, 0u);
    case IMG_VS_GPU_GAUSS_U8:
        if (use_event) {
            return bm_gpu_img_gaussian(
                st->gpu_eng, &st->src_desc,
                (__bridge void *)st->gpu_src[VS_OURS], &st->dst_desc,
                (__bridge void *)st->gpu_dst[VS_OURS], st->radius,
                st->sigma_space, BM_IMG_BORDER_CLAMP, NULL);
        } else {
            @autoreleasepool {
                id<MTLCommandBuffer> cb = [g_img_queue commandBuffer];
                bm_status s = bm_gpu_img_gaussian_encode(
                    st->gpu_eng, (__bridge void *)cb, &st->src_desc,
                    (__bridge void *)st->gpu_src[VS_OURS], 0u, &st->dst_desc,
                    (__bridge void *)st->gpu_dst[VS_OURS], 0u, st->radius,
                    st->sigma_space, BM_IMG_BORDER_CLAMP);
                if (s != BM_OK) {
                    return s;
                }
                return wait_cmd_buf(cb, 0);
            }
        }
    case IMG_VS_GPU_BILAT_U8:
        if (use_event) {
            return bm_gpu_img_bilateral(
                st->gpu_eng, &st->src_desc,
                (__bridge void *)st->gpu_src[VS_OURS], &st->dst_desc,
                (__bridge void *)st->gpu_dst[VS_OURS], st->radius,
                st->sigma_space, st->sigma_range, BM_IMG_BORDER_CLAMP, NULL);
        } else {
            @autoreleasepool {
                id<MTLCommandBuffer> cb = [g_img_queue commandBuffer];
                bm_status s = bm_gpu_img_bilateral_encode(
                    st->gpu_eng, (__bridge void *)cb, &st->src_desc,
                    (__bridge void *)st->gpu_src[VS_OURS], 0u, &st->dst_desc,
                    (__bridge void *)st->gpu_dst[VS_OURS], 0u, st->radius,
                    st->sigma_space, st->sigma_range, BM_IMG_BORDER_CLAMP);
                if (s != BM_OK) {
                    return s;
                }
                return wait_cmd_buf(cb, 0);
            }
        }
    case IMG_VS_GPU_RESIZE_F32:
        if (use_event) {
            return bm_gpu_img_resize(
                st->gpu_eng, &st->src_desc,
                (__bridge void *)st->gpu_src[VS_OURS], &st->dst_desc,
                (__bridge void *)st->gpu_dst[VS_OURS], BM_IMG_INTERP_LANCZOS3,
                NULL);
        } else {
            @autoreleasepool {
                id<MTLCommandBuffer> cb = [g_img_queue commandBuffer];
                bm_status s = bm_gpu_img_resize_encode(
                    st->gpu_eng, (__bridge void *)cb, &st->src_desc,
                    (__bridge void *)st->gpu_src[VS_OURS], 0u, &st->dst_desc,
                    (__bridge void *)st->gpu_dst[VS_OURS], 0u,
                    BM_IMG_INTERP_LANCZOS3);
                if (s != BM_OK) {
                    return s;
                }
                return wait_cmd_buf(cb, 0);
            }
        }
    case IMG_VS_HETERO_HIST_U8:
        return bm_gpu_img_histogram(
            st->gpu_eng, &st->src_desc, (__bridge void *)st->gpu_src[VS_OURS],
            (__bridge void *)st->gpu_hist[VS_OURS], NULL);
    case IMG_VS_HETERO_GAUSS_F32:
        return bm_gpu_img_gaussian(
            st->gpu_eng, &st->src_desc, (__bridge void *)st->gpu_src[VS_OURS],
            &st->dst_desc, (__bridge void *)st->gpu_dst[VS_OURS], st->radius,
            st->sigma_space, BM_IMG_BORDER_CLAMP, NULL);
    }
    return BM_ERR_ARG;
}

static bm_status stage_priv_dst(img_vs_state *st)
{
    @autoreleasepool {
        size_t bpp = (st->dst_desc.dtype == BM_IMG_U8) ? 4u : 16u;
        size_t bpr = (size_t)st->dst_w * bpp;
        id<MTLCommandBuffer> cb = [g_img_queue commandBuffer];
        id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
        [blit copyFromTexture:st->priv_dst
                  sourceSlice:0u
                  sourceLevel:0u
                 sourceOrigin:MTLOriginMake(0u, 0u, 0u)
                   sourceSize:MTLSizeMake(st->dst_w, st->dst_h, 1u)
                     toBuffer:st->stage_buf
            destinationOffset:0u
       destinationBytesPerRow:bpr
     destinationBytesPerImage:bpr * st->dst_h];
        [blit endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        return cb.status == MTLCommandBufferStatusCompleted ? BM_OK : BM_ERR_GPU;
    }
}

static void zero_base_out(img_vs_state *st, int ci)
{
    img_cand_kind k = st->cands[ci];
    size_t dst_b = (size_t)st->dst_w * st->dst_h *
                   (st->dst_desc.dtype == BM_IMG_U8 ? 4u : 16u);
    if (k == CAND_VIMAGE_SEP_U8 || k == CAND_VIMAGE_SEP_F32 ||
        k == CAND_VIMAGE_2D_F32 || k == CAND_VIMAGE_SCALE_F32 ||
        k == CAND_CPU_BILAT_U8) {
        memset(st->cpu_dst[VS_BASE], 0, dst_b);
    } else if (k == CAND_VIMAGE_HIST_U8) {
        memset(st->vimg_hist, 0, sizeof st->vimg_hist);
    } else if (k == CAND_MPS_HIST_LIN || k == CAND_MPS_HIST_PRIV) {
        memset(st->gpu_hist[VS_BASE].contents, 0, 4u * 256u * sizeof(uint32_t));
    } else if (k == CAND_MPS_GAUSS_LIN || k == CAND_MPS_LANCZOS_LIN) {
        memset(st->gpu_dst[VS_BASE].contents, 0, dst_b);
    } else if (k >= CAND_MPSG_L1) {
        memset(st->mpsg_dst_buf.contents, 0, st->mpsg_dst_buf.length);
    } else if (is_priv_dst_cand(k) && st->stage_buf != nil) {
        memset(st->stage_buf.contents, 0, dst_b);
    }
}

// ---------------------------------------------------------------------------
// 100%-Pixel / 100%-Bin Verifiers (with corrupt fault-injection support)
// ---------------------------------------------------------------------------

static void verify_u8_pixels(const uint8_t *got, const uint8_t *ref,
                             const uint8_t *src_alpha, size_t npix,
                             int max_lsb_tol, int check_exact_alpha,
                             int *pass_out, char *txt, size_t txt_sz)
{
    int max_d = 0;
    size_t bad = 0u;
    size_t alpha_bad = 0u;
    for (size_t i = 0u; i < npix; i++) {
        int c_end = check_exact_alpha ? 3 : 4;
        for (int c = 0; c < c_end; c++) {
            int d = abs((int)got[4u * i + c] - (int)ref[4u * i + c]);
            if (d > max_d) {
                max_d = d;
            }
            if (d > max_lsb_tol) {
                bad++;
            }
        }
        if (check_exact_alpha && got[4u * i + 3u] != src_alpha[4u * i + 3u]) {
            alpha_bad++;
        }
    }
    *pass_out = (bad == 0u && alpha_bad == 0u) ? 1 : 0;
    if (check_exact_alpha) {
        snprintf(txt, txt_sz, "max_lsb=%d tol=%d alpha_bad=%zu", max_d,
                 max_lsb_tol, alpha_bad);
    } else {
        snprintf(txt, txt_sz, "max_lsb=%d tol=%d bad=%zu", max_d, max_lsb_tol,
                 bad);
    }
}

static void verify_f32_pixels(const float *got, const double *ref, size_t n,
                              double tol, int *pass_out, char *txt,
                              size_t txt_sz)
{
    double max_e = 0.0;
    size_t nonfin = 0u;
    for (size_t i = 0u; i < n; i++) {
        float g = got[i];
        if (!isfinite(g)) {
            nonfin++;
            continue;
        }
        double e = fabs((double)g - ref[i]);
        if (e > max_e) {
            max_e = e;
        }
    }
    *pass_out = (nonfin == 0u && max_e <= tol) ? 1 : 0;
    snprintf(txt, txt_sz, "max_err=%.3g tol=%.3g nonfin=%zu", max_e, tol,
             nonfin);
}

static void verify_hist_bins(const uint32_t *got, const uint32_t *ref,
                             int *pass_out, char *txt, size_t txt_sz)
{
    size_t bad = 0u;
    uint32_t max_d = 0u;
    for (size_t i = 0u; i < 4u * 256u; i++) {
        uint32_t d = got[i] >= ref[i] ? (got[i] - ref[i]) : (ref[i] - got[i]);
        if (d > max_d) {
            max_d = d;
        }
        if (d != 0u) {
            bad++;
        }
    }
    *pass_out = (bad == 0u) ? 1 : 0;
    snprintf(txt, txt_sz, "exact_bins=%zu/1024 max_diff=%u", 1024u - bad,
             max_d);
}

static void verify_base_cand(img_vs_state *st, int ci, const uint8_t *ref_u8,
                             const double *ref_f64, const uint32_t *ref_hist,
                             int do_corrupt, int *pass_out, char *txt,
                             size_t txt_sz)
{
    img_cand_kind k = st->cands[ci];
    size_t npix = (size_t)st->dst_w * st->dst_h;
    if (is_priv_dst_cand(k)) {
        if (stage_priv_dst(st) != BM_OK) {
            *pass_out = 0;
            snprintf(txt, txt_sz, "private texture staging blit failed");
            return;
        }
    }

    if (st->which == IMG_VS_HETERO_HIST_U8) {
        uint32_t tmp_h[4u * 256u];
        const uint32_t *hp = NULL;
        if (k == CAND_VIMAGE_HIST_U8) {
            for (int c = 0; c < 4; c++) {
                for (int b = 0; b < 256; b++) {
                    tmp_h[c * 256 + b] = (uint32_t)st->vimg_hist[c][b];
                }
            }
            if (do_corrupt) {
                tmp_h[0] ^= 1u;
            }
            hp = tmp_h;
        } else {
            uint32_t *gp = (uint32_t *)st->gpu_hist[VS_BASE].contents;
            if (do_corrupt) {
                gp[0] ^= 1u;
            }
            hp = gp;
        }
        verify_hist_bins(hp, ref_hist, pass_out, txt, txt_sz);
        return;
    }

    if (st->which == IMG_VS_GPU_GAUSS_U8) {
        uint8_t *got = NULL;
        int tol = 1;
        if (k == CAND_VIMAGE_SEP_U8) {
            got = (uint8_t *)st->cpu_dst[VS_BASE];
            tol = 2;
        } else if (k == CAND_MPS_GAUSS_LIN) {
            got = (uint8_t *)st->gpu_dst[VS_BASE].contents;
            tol = 3; // MPSImageGaussianBlur ~10-bit approx per Apple header
        } else {
            got = (uint8_t *)st->stage_buf.contents;
            tol = (k == CAND_MPS_CONV2P_PRIV) ? 2 : 3;
        }
        if (do_corrupt) {
            got[0] ^= 0x80u;
        }
        verify_u8_pixels(got, ref_u8, NULL, npix, tol, 0, pass_out, txt,
                         txt_sz);
        return;
    }

    if (st->which == IMG_VS_GPU_BILAT_U8) {
        const uint8_t *src_u8 = (const uint8_t *)st->gpu_src[VS_BASE].contents;
        if (k == CAND_CPU_BILAT_U8) {
            uint8_t *got = (uint8_t *)st->cpu_dst[VS_BASE];
            if (do_corrupt) {
                got[0] ^= 0x80u;
            }
            verify_u8_pixels(got, ref_u8, src_u8, npix, 1, 1, pass_out, txt,
                             txt_sz);
        } else {
            // MPSGraph outputs F32 RGB in [0, 255]
            float *gf = (float *)st->mpsg_dst_buf.contents;
            if (do_corrupt) {
                gf[0] = NAN;
            }
            int max_d = 0;
            size_t bad = 0u, nonfin = 0u;
            for (size_t i = 0u; i < npix; i++) {
                for (int c = 0; c < 3; c++) {
                    float v = gf[3u * i + (size_t)c];
                    if (!isfinite(v)) {
                        nonfin++;
                        continue;
                    }
                    int q = (int)quant_u8_d((double)v);
                    int d = abs(q - (int)ref_u8[4u * i + (size_t)c]);
                    if (d > max_d) {
                        max_d = d;
                    }
                    if (d > 1) {
                        bad++;
                    }
                }
            }
            *pass_out = (bad == 0u && nonfin == 0u) ? 1 : 0;
            snprintf(txt, txt_sz, "max_lsb=%d tol=1 bad=%zu nonfin=%zu", max_d,
                     bad, nonfin);
        }
        return;
    }

    // F32 image cases: cpu.img.gaussian.f32, gpu.img.resize.f32,
    // img.hetero.gaussian.f32
    float *got = NULL;
    double tol = 1e-4;
    if (k == CAND_VIMAGE_SEP_F32 || k == CAND_VIMAGE_2D_F32) {
        got = (float *)st->cpu_dst[VS_BASE];
        tol = 1e-4;
    } else if (k == CAND_VIMAGE_SCALE_F32) {
        got = (float *)st->cpu_dst[VS_BASE];
        tol = 2e-2; // vImage quantized Lanczos-3 table
    } else if (k == CAND_MPS_GAUSS_LIN) {
        got = (float *)st->gpu_dst[VS_BASE].contents;
        tol = 1e-2; // MPSImageGaussianBlur ~10-bit approx per Apple header
    } else if (k == CAND_MPS_GAUSS_PRIV) {
        got = (float *)st->stage_buf.contents;
        tol = 1e-2;
    } else if (k == CAND_MPS_CONV2P_PRIV) {
        got = (float *)st->stage_buf.contents;
        tol = 1e-4;
    } else if (k == CAND_MPS_LANCZOS_LIN) {
        got = (float *)st->gpu_dst[VS_BASE].contents;
        tol = 2e-2;
    } else if (k == CAND_MPS_LANCZOS_PRIV) {
        got = (float *)st->stage_buf.contents;
        tol = 2e-2;
    }
    if (do_corrupt) {
        got[0] = NAN;
    }
    verify_f32_pixels(got, ref_f64, npix * 4u, tol, pass_out, txt, txt_sz);
}

static void verify_ours(img_vs_state *st, const uint8_t *ref_u8,
                        const double *ref_f64, const uint32_t *ref_hist,
                        int do_corrupt, int *pass_out, char *txt, size_t txt_sz)
{
    size_t npix = (size_t)st->dst_w * st->dst_h;
    if (st->which == IMG_VS_HETERO_HIST_U8) {
        uint32_t *got = (uint32_t *)st->gpu_hist[VS_OURS].contents;
        if (do_corrupt) {
            got[0] ^= 1u;
        }
        verify_hist_bins(got, ref_hist, pass_out, txt, txt_sz);
        return;
    }
    if (st->which == IMG_VS_GPU_GAUSS_U8) {
        uint8_t *got = (uint8_t *)st->gpu_dst[VS_OURS].contents;
        if (do_corrupt) {
            got[0] ^= 0x80u;
        }
        verify_u8_pixels(got, ref_u8, NULL, npix, 1, 0, pass_out, txt, txt_sz);
        return;
    }
    if (st->which == IMG_VS_GPU_BILAT_U8) {
        uint8_t *got = (uint8_t *)st->gpu_dst[VS_OURS].contents;
        const uint8_t *src = (const uint8_t *)st->gpu_src[VS_OURS].contents;
        if (do_corrupt) {
            got[0] ^= 0x80u;
        }
        verify_u8_pixels(got, ref_u8, src, npix, 1, 1, pass_out, txt, txt_sz);
        return;
    }
    float *got = (st->which == IMG_VS_CPU_GAUSS_F32)
                     ? (float *)st->cpu_dst[VS_OURS]
                     : (float *)st->gpu_dst[VS_OURS].contents;
    if (do_corrupt) {
        got[0] = NAN;
    }
    verify_f32_pixels(got, ref_f64, npix * 4u, 1e-4, pass_out, txt, txt_sz);
}

// ---------------------------------------------------------------------------
// Trial Timing Helpers
// ---------------------------------------------------------------------------

static bm_status trial_base_cand(img_vs_state *st, int ci, int use_event,
                                 double first_ns, double *median_ns)
{
    int gpu = is_gpu_cand(st->cands[ci]);
    int n_samp = gpu ? IMG_VS_GPU_TRIAL_SAMPLES : IMG_VS_CPU_TRIAL_SAMPLES;
    uint64_t warm_ns = gpu ? IMG_VS_GPU_TRIAL_WARM_NS : IMG_VS_CPU_TRIAL_WARM_NS;
    // Cap slow candidates (> 50 ms/call, e.g., MPSGraph Bilateral on 4K) so
    // prepare stays crisp while still returning an accurate median!
    if (first_ns > 50e6) {
        n_samp = 3;
        warm_ns = 0ull;
    }
    if (warm_ns > 0ull) {
        uint64_t w0 = bm_cpu_now_ns();
        do {
            bm_status s = run_base_once(st, ci, use_event);
            if (s != BM_OK) {
                return s;
            }
        } while (bm_cpu_now_ns() - w0 < warm_ns);
    }
    double samp[IMG_VS_GPU_TRIAL_SAMPLES];
    for (int i = 0; i < n_samp; i++) {
        uint64_t t0 = bm_cpu_now_ns();
        bm_status s = run_base_once(st, ci, use_event);
        uint64_t t1 = bm_cpu_now_ns();
        if (s != BM_OK) {
            return s;
        }
        samp[i] = (double)(t1 - t0);
    }
    *median_ns = median_double(samp, n_samp);
    return BM_OK;
}

static bm_status trial_ours_gpu(img_vs_state *st, int use_event,
                                double *median_ns)
{
    uint64_t w0 = bm_cpu_now_ns();
    do {
        bm_status s = run_ours_once(st, use_event);
        if (s != BM_OK) {
            return s;
        }
    } while (bm_cpu_now_ns() - w0 < IMG_VS_GPU_TRIAL_WARM_NS);

    double samp[IMG_VS_GPU_TRIAL_SAMPLES];
    for (int i = 0; i < IMG_VS_GPU_TRIAL_SAMPLES; i++) {
        uint64_t t0 = bm_cpu_now_ns();
        bm_status s = run_ours_once(st, use_event);
        uint64_t t1 = bm_cpu_now_ns();
        if (s != BM_OK) {
            return s;
        }
        samp[i] = (double)(t1 - t0);
    }
    *median_ns = median_double(samp, IMG_VS_GPU_TRIAL_SAMPLES);
    return BM_OK;
}

// ---------------------------------------------------------------------------
// MPSGraph Bilateral Builder (padded sliceTensor accumulation)
// ---------------------------------------------------------------------------

static void build_mpsgraph_bilateral(img_vs_state *st)
{
    @autoreleasepool {
        uint32_t w = st->src_w, h = st->src_h, r = st->radius;
        // Skip huge graph materializations (> 1B pixel-taps) that would OOM or
        // exceed compile budgets; cpu.neon10 covers those shapes cleanly.
        uint64_t work = (uint64_t)w * h * (uint64_t)(2u * r + 1u) *
                        (uint64_t)(2u * r + 1u);
        if (work > 900000000ull) {
            return;
        }
        size_t fbytes = (size_t)w * h * 3u * sizeof(float);
        st->mpsg_src_buf =
            [g_img_dev newBufferWithLength:fbytes
                                   options:MTLResourceStorageModeShared];
        st->mpsg_dst_buf =
            [g_img_dev newBufferWithLength:fbytes
                                   options:MTLResourceStorageModeShared];
        if (st->mpsg_src_buf == nil || st->mpsg_dst_buf == nil) {
            return;
        }
        const uint8_t *su = (const uint8_t *)st->gpu_src[VS_BASE].contents;
        float *sf = (float *)st->mpsg_src_buf.contents;
        size_t npix = (size_t)w * h;
        for (size_t i = 0u; i < npix; i++) {
            sf[3u * i + 0u] = (float)su[4u * i + 0u];
            sf[3u * i + 1u] = (float)su[4u * i + 1u];
            sf[3u * i + 2u] = (float)su[4u * i + 2u];
        }

        MPSGraph *g = [[MPSGraph alloc] init];
        NSArray<NSNumber *> *shp = @[ @(h), @(w), @(3) ];
        MPSGraphTensor *inp = [g placeholderWithShape:shp
                                             dataType:MPSDataTypeFloat32
                                                 name:@"in"];
        MPSGraphTensor *pad = [g padTensor:inp
                           withPaddingMode:MPSGraphPaddingModeClampToEdge
                               leftPadding:@[ @(r), @(r), @(0) ]
                              rightPadding:@[ @(r), @(r), @(0) ]
                             constantValue:0.0
                                      name:nil];
        float inv2ss = -0.5f / (st->sigma_space * st->sigma_space);
        float inv2sr = -0.5f / (st->sigma_range * st->sigma_range);
        MPSGraphTensor *c_nsr = [g constantWithScalar:inv2sr
                                             dataType:MPSDataTypeFloat32];
        MPSGraphTensor *acc = nil;
        MPSGraphTensor *wsum = nil;
        int32_t ir = (int32_t)r;
        for (int32_t dy = -ir; dy <= ir; dy++) {
            for (int32_t dx = -ir; dx <= ir; dx++) {
                NSInteger y0 = (NSInteger)(dy + ir);
                NSInteger x0 = (NSInteger)(dx + ir);
                MPSGraphTensor *q =
                    [g sliceTensor:pad
                            starts:@[ @(y0), @(x0), @(0) ]
                              ends:@[ @(y0 + (NSInteger)h),
                                      @(x0 + (NSInteger)w), @(3) ]
                           strides:@[ @(1), @(1), @(1) ]
                              name:nil];
                MPSGraphTensor *d = [g subtractionWithPrimaryTensor:q
                                                    secondaryTensor:inp
                                                               name:nil];
                MPSGraphTensor *d2 =
                    [g reductionSumWithTensor:[g squareWithTensor:d name:nil]
                                         axis:2
                                         name:nil];
                float sp = (float)(dx * dx + dy * dy) * inv2ss;
                MPSGraphTensor *c_sp =
                    [g constantWithScalar:sp dataType:MPSDataTypeFloat32];
                MPSGraphTensor *arg =
                    [g additionWithPrimaryTensor:
                           [g multiplicationWithPrimaryTensor:d2
                                              secondaryTensor:c_nsr
                                                         name:nil]
                                 secondaryTensor:c_sp
                                            name:nil];
                MPSGraphTensor *wt = [g exponentWithTensor:arg name:nil];
                MPSGraphTensor *wq = [g multiplicationWithPrimaryTensor:q
                                                        secondaryTensor:wt
                                                                   name:nil];
                acc = acc ? [g additionWithPrimaryTensor:acc
                                         secondaryTensor:wq
                                                    name:nil]
                          : wq;
                wsum = wsum ? [g additionWithPrimaryTensor:wsum
                                           secondaryTensor:wt
                                                      name:nil]
                            : wt;
            }
        }
        MPSGraphTensor *out = [g divisionWithPrimaryTensor:acc
                                           secondaryTensor:wsum
                                                      name:@"out"];

        MPSGraphTensorData *in_td =
            [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mpsg_src_buf
                                                    shape:shp
                                                 dataType:MPSDataTypeFloat32];
        MPSGraphTensorData *out_td =
            [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mpsg_dst_buf
                                                    shape:shp
                                                 dataType:MPSDataTypeFloat32];
        MPSGraphCompilationDescriptor *cd1 =
            [[MPSGraphCompilationDescriptor alloc] init];
        cd1.optimizationLevel = MPSGraphOptimizationLevel1;
        MPSGraphCompilationDescriptor *cd0 =
            [[MPSGraphCompilationDescriptor alloc] init];
        cd0.optimizationLevel = MPSGraphOptimizationLevel0;

        st->graph = g;
        st->feeds = @{inp : in_td};
        st->results = @{out : out_td};
        st->ed_l1 = [[MPSGraphExecutionDescriptor alloc] init];
        st->ed_l1.compilationDescriptor = cd1;
        st->ed_l0 = [[MPSGraphExecutionDescriptor alloc] init];
        st->ed_l0.compilationDescriptor = cd0;

        MPSGraphDevice *gd = [MPSGraphDevice deviceWithMTLDevice:g_img_dev];
        NSDictionary *fsh = @{
            inp : [[MPSGraphShapedType alloc]
                initWithShape:shp
                     dataType:MPSDataTypeFloat32]
        };
        st->ex_l1 = [g compileWithDevice:gd
                                   feeds:fsh
                           targetTensors:@[ out ]
                        targetOperations:nil
                   compilationDescriptor:cd1];
        st->ex_l1_in = @[ in_td ];
        st->ex_l1_out = @[ out_td ];

        // On smaller shapes also compile L0 executable; skip duplicate compile
        // on 4K r=4 to keep prepare snappy.
        if (work <= 250000000ull) {
            st->ex_l0 = [g compileWithDevice:gd
                                       feeds:fsh
                               targetTensors:@[ out ]
                            targetOperations:nil
                       compilationDescriptor:cd0];
            st->ex_l0_in = @[ in_td ];
            st->ex_l0_out = @[ out_td ];
        }
    }
}

// ---------------------------------------------------------------------------
// vs_pair::sample
// ---------------------------------------------------------------------------

static bm_status img_vs_sample(void *state, int side, uint32_t calls,
                               uint64_t *ns)
{
    img_vs_state *st = (img_vs_state *)state;
    uint64_t t0 = bm_cpu_now_ns();
    for (uint32_t c = 0u; c < calls; c++) {
        bm_status s = (side == VS_BASE)
                          ? run_base_once(st, st->base_idx, st->base_use_event)
                          : run_ours_once(st, st->ours_use_event);
        if (s != BM_OK) {
            return s;
        }
    }
    *ns = bm_cpu_now_ns() - t0;
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Public Prepare Entry Point
// ---------------------------------------------------------------------------

bm_status vs_img_prepare(const vs_request *request, vs_pair *pair,
                         char *message, size_t message_size)
{
    img_vs_case which;
    if (strcmp(request->name, "gpu.img.gaussian.u8") == 0) {
        which = IMG_VS_GPU_GAUSS_U8;
    } else if (strcmp(request->name, "gpu.img.bilateral.u8") == 0) {
        which = IMG_VS_GPU_BILAT_U8;
    } else if (strcmp(request->name, "gpu.img.resize.f32") == 0) {
        which = IMG_VS_GPU_RESIZE_F32;
    } else if (strcmp(request->name, "cpu.img.gaussian.f32") == 0) {
        which = IMG_VS_CPU_GAUSS_F32;
    } else if (strcmp(request->name, "img.hetero.histogram.u8") == 0) {
        which = IMG_VS_HETERO_HIST_U8;
    } else if (strcmp(request->name, "img.hetero.gaussian.f32") == 0) {
        which = IMG_VS_HETERO_GAUSS_F32;
    } else {
        snprintf(message, message_size, "unknown img vs case: %s",
                 request->name);
        return BM_ERR_ARG;
    }

    uint32_t sh = 0u, sw = 0u, dh = 0u, dw = 0u, radius = 0u;
    if (which == IMG_VS_GPU_RESIZE_F32) {
        if (request->dim_count != 4) {
            snprintf(message, message_size,
                     "%s expects SHxSWxDHxDW (4 dimensions)", request->name);
            return BM_ERR_ARG;
        }
        sh = (uint32_t)request->dims[0];
        sw = (uint32_t)request->dims[1];
        dh = (uint32_t)request->dims[2];
        dw = (uint32_t)request->dims[3];
    } else if (which == IMG_VS_HETERO_HIST_U8) {
        if (request->dim_count != 2) {
            snprintf(message, message_size, "%s expects HxW (2 dimensions)",
                     request->name);
            return BM_ERR_ARG;
        }
        sh = dh = (uint32_t)request->dims[0];
        sw = dw = (uint32_t)request->dims[1];
    } else {
        if (request->dim_count != 3) {
            snprintf(message, message_size, "%s expects HxWxR (3 dimensions)",
                     request->name);
            return BM_ERR_ARG;
        }
        sh = dh = (uint32_t)request->dims[0];
        sw = dw = (uint32_t)request->dims[1];
        radius = (uint32_t)request->dims[2];
    }
    if (sw == 0u || sh == 0u || dw == 0u || dh == 0u) {
        snprintf(message, message_size, "%s dimensions must be non-zero",
                 request->name);
        return BM_ERR_ARG;
    }
    if ((which == IMG_VS_GPU_GAUSS_U8 || which == IMG_VS_CPU_GAUSS_F32 ||
         which == IMG_VS_HETERO_GAUSS_F32) &&
        (radius == 0u || radius > BM_IMG_MAX_RADIUS)) {
        snprintf(message, message_size, "%s radius must be in 1..%u",
                 request->name, BM_IMG_MAX_RADIUS);
        return BM_ERR_ARG;
    }
    if (which == IMG_VS_GPU_BILAT_U8 &&
        (radius == 0u || radius > BM_IMG_MAX_BILATERAL_RADIUS)) {
        snprintf(message, message_size, "%s radius must be in 1..%u",
                 request->name, BM_IMG_MAX_BILATERAL_RADIUS);
        return BM_ERR_ARG;
    }

    int is_gpu = (which != IMG_VS_CPU_GAUSS_F32);
    int is_hetero = (which == IMG_VS_HETERO_HIST_U8 ||
                     which == IMG_VS_HETERO_GAUSS_F32);
    if (is_gpu) {
        bm_status ms = open_metal(message, message_size);
        if (ms != BM_OK) {
            return ms;
        }
    }

    img_vs_state *st = (img_vs_state *)calloc(1u, sizeof *st);
    if (st == NULL) {
        snprintf(message, message_size, "out of memory");
        return BM_ERR_MEMORY;
    }
    st->which = which;
    st->src_w = sw;
    st->src_h = sh;
    st->dst_w = dw;
    st->dst_h = dh;
    st->radius = radius;
    st->is_gpu_case = is_gpu;
    st->is_hetero_case = is_hetero;
    st->corrupt = request->corrupt;
    st->calls = 1u;

    bm_img_dtype dt = (which == IMG_VS_GPU_GAUSS_U8 ||
                       which == IMG_VS_GPU_BILAT_U8 ||
                       which == IMG_VS_HETERO_HIST_U8)
                          ? BM_IMG_U8
                          : BM_IMG_F32;
    st->src_desc = (bm_img_desc){dt, sw, sh, 4u, 0u};
    st->dst_desc = (bm_img_desc){dt, dw, dh, 4u, 0u};
    size_t bpp = (dt == BM_IMG_U8) ? 4u : 16u;
    size_t src_bytes = (size_t)sw * sh * bpp;
    size_t dst_bytes = (size_t)dw * dh * bpp;

    double wk_d[64];
    if (which == IMG_VS_GPU_GAUSS_U8 || which == IMG_VS_CPU_GAUSS_F32 ||
        which == IMG_VS_HETERO_GAUSS_F32) {
        st->sigma_space = (float)radius / 3.0f;
        build_gauss_d(radius, st->sigma_space, wk_d, st->gauss_f);
        uint32_t klen = 2u * radius + 1u;
        int32_t div = 0;
        for (uint32_t i = 0u; i < klen; i++) {
            int32_t q = (int32_t)llround(wk_d[i] * 16384.0);
            st->gauss_i16[i] = (int16_t)q;
            div += q;
        }
        st->gauss_div = div > 0 ? div : 1;
        if (which == IMG_VS_CPU_GAUSS_F32 && radius <= 5u) {
            st->gauss_2d_f =
                (float *)malloc((size_t)klen * klen * sizeof(float));
            if (st->gauss_2d_f != NULL) {
                for (uint32_t y = 0u; y < klen; y++) {
                    for (uint32_t x = 0u; x < klen; x++) {
                        st->gauss_2d_f[y * klen + x] =
                            (float)(wk_d[y] * wk_d[x]);
                    }
                }
            }
        }
    } else if (which == IMG_VS_GPU_BILAT_U8) {
        st->sigma_space = (float)radius;
        st->sigma_range = 25.0f;
        double inv2ss = -0.5 / ((double)st->sigma_space * (double)st->sigma_space);
        double inv2sr = -0.5 / ((double)st->sigma_range * (double)st->sigma_range);
        int32_t ir = (int32_t)radius;
        for (int32_t d = -ir; d <= ir; d++) {
            st->bilat_sp[d + ir] = (float)exp((double)(d * d) * inv2ss);
        }
        for (int i = 0; i < 256; i++) {
            st->bilat_rlut[i] = (float)exp((double)(i * i) * inv2sr);
        }
    }

    // Allocate separate input/output buffers for base & ours
    uint8_t *ref_u8 = NULL;
    double *ref_f64 = NULL;
    uint32_t ref_hist[4u * 256u];
    memset(ref_hist, 0, sizeof ref_hist);

    @autoreleasepool {
        st->cpu_src[VS_BASE] = malloc(src_bytes);
        if (which != IMG_VS_HETERO_HIST_U8) {
            st->cpu_dst[VS_BASE] = malloc(dst_bytes);
        }
        if (which == IMG_VS_CPU_GAUSS_F32) {
            st->cpu_src[VS_OURS] = malloc(src_bytes);
            st->cpu_dst[VS_OURS] = malloc(dst_bytes);
        }
        if (st->cpu_src[VS_BASE] == NULL ||
            (which != IMG_VS_HETERO_HIST_U8 && st->cpu_dst[VS_BASE] == NULL) ||
            (which == IMG_VS_CPU_GAUSS_F32 &&
             (st->cpu_src[VS_OURS] == NULL || st->cpu_dst[VS_OURS] == NULL))) {
            img_vs_release(st);
            snprintf(message, message_size, "CPU buffer allocation failed");
            return BM_ERR_MEMORY;
        }

        // Fill deterministic input image once and copy to every side's private
        // source buffer
        if (dt == BM_IMG_U8) {
            fill_u8_rgba((uint8_t *)st->cpu_src[VS_BASE], sw, sh,
                         0x96001ull ^ ((uint64_t)sw << 16) ^ sh ^ radius);
        } else {
            fill_f32_rgba((float *)st->cpu_src[VS_BASE], sw, sh,
                          0x96002ull ^ ((uint64_t)sw << 16) ^ sh ^ radius);
        }
        if (st->cpu_src[VS_OURS] != NULL) {
            memcpy(st->cpu_src[VS_OURS], st->cpu_src[VS_BASE], src_bytes);
        }

        // Pre-allocate vImage temp buffers (outside timing!)
        if (which == IMG_VS_GPU_GAUSS_U8) {
            st->vimg_tmp_img = malloc(dst_bytes);
            if (st->vimg_tmp_img == NULL) {
                img_vs_release(st);
                snprintf(message, message_size, "vImage temp image alloc failed");
                return BM_ERR_MEMORY;
            }
            vImage_Buffer vs = {st->cpu_src[VS_BASE], sh, sw, (size_t)sw * 4u};
            vImage_Buffer vd = {st->cpu_dst[VS_BASE], dh, dw, (size_t)dw * 4u};
            Pixel_8888 bg = {0, 0, 0, 0};
            uint32_t klen = 2u * radius + 1u;
            vImage_Error s1 = vImageConvolve_ARGB8888(
                &vs, &vd, NULL, 0, 0, st->gauss_i16, 1u, klen, st->gauss_div,
                bg, kvImageEdgeExtend | kvImageGetTempBufferSize);
            vImage_Error s2 = vImageConvolve_ARGB8888(
                &vs, &vd, NULL, 0, 0, st->gauss_i16, klen, 1u, st->gauss_div,
                bg, kvImageEdgeExtend | kvImageGetTempBufferSize);
            size_t need = (size_t)(s1 > s2 ? s1 : s2);
            if (need > 0u) {
                st->vimg_scratch = malloc(need);
            }
        } else if (which == IMG_VS_CPU_GAUSS_F32 ||
                   which == IMG_VS_HETERO_GAUSS_F32) {
            st->vimg_tmp_img = malloc(dst_bytes);
            if (st->vimg_tmp_img == NULL) {
                img_vs_release(st);
                snprintf(message, message_size, "vImage temp image alloc failed");
                return BM_ERR_MEMORY;
            }
            vImage_Buffer vs = {st->cpu_src[VS_BASE], sh, sw, (size_t)sw * 16u};
            vImage_Buffer vd = {st->cpu_dst[VS_BASE], dh, dw, (size_t)dw * 16u};
            Pixel_FFFF bg = {0, 0, 0, 0};
            uint32_t klen = 2u * radius + 1u;
            vImage_Error s1 = vImageConvolve_ARGBFFFF(
                &vs, &vd, NULL, 0, 0, st->gauss_f, 1u, klen, bg,
                kvImageEdgeExtend | kvImageGetTempBufferSize);
            vImage_Error s2 = vImageConvolve_ARGBFFFF(
                &vs, &vd, NULL, 0, 0, st->gauss_f, klen, 1u, bg,
                kvImageEdgeExtend | kvImageGetTempBufferSize);
            vImage_Error s3 =
                (st->gauss_2d_f != NULL)
                    ? vImageConvolve_ARGBFFFF(
                          &vs, &vd, NULL, 0, 0, st->gauss_2d_f, klen, klen, bg,
                          kvImageEdgeExtend | kvImageGetTempBufferSize)
                    : 0;
            vImage_Error smax = s1 > s2 ? s1 : s2;
            if (s3 > smax) {
                smax = s3;
            }
            if (smax > 0) {
                st->vimg_scratch = malloc((size_t)smax);
            }
        } else if (which == IMG_VS_GPU_RESIZE_F32) {
            vImage_Buffer vs = {st->cpu_src[VS_BASE], sh, sw, (size_t)sw * 16u};
            vImage_Buffer vd = {st->cpu_dst[VS_BASE], dh, dw, (size_t)dw * 16u};
            vImage_Error sz = vImageScale_ARGBFFFF(
                &vs, &vd, NULL, kvImageNoFlags | kvImageGetTempBufferSize);
            if (sz > 0) {
                st->vimg_scratch = malloc((size_t)sz);
            }
        }

        // Compute 100% pure-double reference (parallelized via GCD)
        if (which == IMG_VS_HETERO_HIST_U8) {
            ref_hist_u8((const uint8_t *)st->cpu_src[VS_BASE], sw, sh, ref_hist);
        } else if (which == IMG_VS_GPU_GAUSS_U8) {
            ref_u8 = (uint8_t *)malloc(dst_bytes);
            if (ref_u8 == NULL) {
                img_vs_release(st);
                snprintf(message, message_size, "reference alloc failed");
                return BM_ERR_MEMORY;
            }
            ref_gauss_u8((const uint8_t *)st->cpu_src[VS_BASE], sw, sh, radius,
                         wk_d, ref_u8);
        } else if (which == IMG_VS_GPU_BILAT_U8) {
            ref_u8 = (uint8_t *)malloc(dst_bytes);
            if (ref_u8 == NULL) {
                img_vs_release(st);
                snprintf(message, message_size, "reference alloc failed");
                return BM_ERR_MEMORY;
            }
            ref_bilat_u8((const uint8_t *)st->cpu_src[VS_BASE], sw, sh, radius,
                         st->sigma_space, st->sigma_range, ref_u8);
        } else if (which == IMG_VS_GPU_RESIZE_F32) {
            ref_f64 = (double *)malloc((size_t)dw * dh * 4u * sizeof(double));
            if (ref_f64 == NULL) {
                img_vs_release(st);
                snprintf(message, message_size, "reference alloc failed");
                return BM_ERR_MEMORY;
            }
            ref_resize_lanczos3_f32((const float *)st->cpu_src[VS_BASE], sw, sh,
                                    dw, dh, ref_f64);
        } else {
            ref_f64 = (double *)malloc((size_t)dw * dh * 4u * sizeof(double));
            if (ref_f64 == NULL) {
                img_vs_release(st);
                snprintf(message, message_size, "reference alloc failed");
                return BM_ERR_MEMORY;
            }
            ref_gauss_f32((const float *)st->cpu_src[VS_BASE], sw, sh, radius,
                          wk_d, ref_f64);
        }

        // GPU buffers, textures, MPSImage, MPSGraph, and bm_gpu_img setup
        st->cand_count = 0;
        if (which == IMG_VS_CPU_GAUSS_F32) {
            st->cands[st->cand_count] = CAND_VIMAGE_SEP_F32;
            st->cand_names[st->cand_count++] = "vImage.sep";
            if (st->gauss_2d_f != NULL) {
                st->cands[st->cand_count] = CAND_VIMAGE_2D_F32;
                st->cand_names[st->cand_count++] = "vImage.2d";
            }
        } else {
            for (int s = 0; s < 2; s++) {
                st->gpu_src[s] =
                    [g_img_dev newBufferWithLength:src_bytes
                                           options:MTLResourceStorageModeShared];
                if (which == IMG_VS_HETERO_HIST_U8) {
                    st->gpu_hist[s] = [g_img_dev
                        newBufferWithLength:4u * 256u * sizeof(uint32_t)
                                    options:MTLResourceStorageModeShared];
                } else {
                    st->gpu_dst[s] = [g_img_dev
                        newBufferWithLength:dst_bytes
                                    options:MTLResourceStorageModeShared];
                }
                if (st->gpu_src[s] == nil ||
                    (which == IMG_VS_HETERO_HIST_U8
                         ? st->gpu_hist[s] == nil
                         : st->gpu_dst[s] == nil)) {
                    free(ref_u8);
                    free(ref_f64);
                    img_vs_release(st);
                    snprintf(message, message_size,
                             "Metal buffer allocation failed");
                    return BM_ERR_MEMORY;
                }
                memcpy(st->gpu_src[s].contents, st->cpu_src[VS_BASE],
                       src_bytes);
            }
            if (which != IMG_VS_HETERO_HIST_U8 &&
                which != IMG_VS_GPU_BILAT_U8) {
                st->stage_buf =
                    [g_img_dev newBufferWithLength:dst_bytes
                                           options:MTLResourceStorageModeShared];
                if (st->stage_buf == nil) {
                    free(ref_u8);
                    free(ref_f64);
                    img_vs_release(st);
                    snprintf(message, message_size,
                             "Metal staging buffer allocation failed");
                    return BM_ERR_MEMORY;
                }
            }

            bm_img_mode mode = is_hetero ? BM_IMG_HETERO : BM_IMG_GPU;
            bm_status s = bm_gpu_img_create(
                (__bridge void *)g_img_dev, (__bridge void *)g_img_queue, mode,
                &st->gpu_eng, message, message_size);
            if (s != BM_OK) {
                free(ref_u8);
                free(ref_f64);
                img_vs_release(st);
                return s;
            }

            // Build Apple MPSImage linear + pre-uploaded private textures
            MTLPixelFormat pfmt = (dt == BM_IMG_U8) ? MTLPixelFormatRGBA8Unorm
                                                    : MTLPixelFormatRGBA32Float;
            size_t align =
                [g_img_dev minimumLinearTextureAlignmentForPixelFormat:pfmt];
            int can_lin_s = (((size_t)sw * bpp) % align == 0u);
            int can_lin_d = (((size_t)dw * bpp) % align == 0u);

            if (which != IMG_VS_GPU_BILAT_U8) {
                // Pre-upload private source texture once (ZERO copy tax in
                // timing!)
                MTLTextureDescriptor *ptds = [MTLTextureDescriptor
                    texture2DDescriptorWithPixelFormat:pfmt
                                                 width:sw
                                                height:sh
                                             mipmapped:NO];
                ptds.storageMode = MTLStorageModePrivate;
                ptds.usage = MTLTextureUsageShaderRead;
                st->priv_src = [g_img_dev newTextureWithDescriptor:ptds];
                if (st->priv_src != nil) {
                    id<MTLCommandBuffer> ucb = [g_img_queue commandBuffer];
                    id<MTLBlitCommandEncoder> bl = [ucb blitCommandEncoder];
                    [bl copyFromBuffer:st->gpu_src[VS_BASE]
                          sourceOffset:0u
                     sourceBytesPerRow:(size_t)sw * bpp
                   sourceBytesPerImage:src_bytes
                            sourceSize:MTLSizeMake(sw, sh, 1u)
                             toTexture:st->priv_src
                      destinationSlice:0u
                      destinationLevel:0u
                     destinationOrigin:MTLOriginMake(0u, 0u, 0u)];
                    [bl endEncoding];
                    [ucb commit];
                    [ucb waitUntilCompleted];
                }
                if (which != IMG_VS_HETERO_HIST_U8) {
                    MTLTextureDescriptor *ptdd = [MTLTextureDescriptor
                        texture2DDescriptorWithPixelFormat:pfmt
                                                     width:dw
                                                    height:dh
                                                 mipmapped:NO];
                    ptdd.storageMode = MTLStorageModePrivate;
                    ptdd.usage =
                        MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
                    st->priv_dst = [g_img_dev newTextureWithDescriptor:ptdd];
                    if (which == IMG_VS_GPU_GAUSS_U8 ||
                        which == IMG_VS_HETERO_GAUSS_F32) {
                        st->priv_tmp = [g_img_dev newTextureWithDescriptor:ptdd];
                    }
                }
                if (can_lin_s) {
                    MTLTextureDescriptor *ltds = [MTLTextureDescriptor
                        texture2DDescriptorWithPixelFormat:pfmt
                                                     width:sw
                                                    height:sh
                                                 mipmapped:NO];
                    ltds.storageMode = MTLStorageModeShared;
                    ltds.usage = MTLTextureUsageShaderRead;
                    st->lin_src =
                        [st->gpu_src[VS_BASE] newTextureWithDescriptor:ltds
                                                                offset:0u
                                                           bytesPerRow:sw * bpp];
                }
                if (can_lin_d && which != IMG_VS_HETERO_HIST_U8) {
                    MTLTextureDescriptor *ltdd = [MTLTextureDescriptor
                        texture2DDescriptorWithPixelFormat:pfmt
                                                     width:dw
                                                    height:dh
                                                 mipmapped:NO];
                    ltdd.storageMode = MTLStorageModeShared;
                    ltdd.usage =
                        MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
                    st->lin_dst =
                        [st->gpu_dst[VS_BASE] newTextureWithDescriptor:ltdd
                                                                offset:0u
                                                           bytesPerRow:dw * bpp];
                }
            }

            if (which == IMG_VS_GPU_GAUSS_U8 ||
                which == IMG_VS_HETERO_GAUSS_F32) {
                st->mps_gauss =
                    [[MPSImageGaussianBlur alloc] initWithDevice:g_img_dev
                                                           sigma:st->sigma_space];
                st->mps_gauss.edgeMode = MPSImageEdgeModeClamp;
                uint32_t klen = 2u * radius + 1u;
                st->mps_conv_h = [[MPSImageConvolution alloc]
                    initWithDevice:g_img_dev
                       kernelWidth:klen
                      kernelHeight:1u
                           weights:st->gauss_f];
                st->mps_conv_v = [[MPSImageConvolution alloc]
                    initWithDevice:g_img_dev
                       kernelWidth:1u
                      kernelHeight:klen
                           weights:st->gauss_f];
                st->mps_conv_h.edgeMode = MPSImageEdgeModeClamp;
                st->mps_conv_v.edgeMode = MPSImageEdgeModeClamp;

                st->cands[st->cand_count] = (which == IMG_VS_GPU_GAUSS_U8)
                                                ? CAND_VIMAGE_SEP_U8
                                                : CAND_VIMAGE_SEP_F32;
                st->cand_names[st->cand_count++] = "vImage.sep";
                if (st->lin_src != nil && st->lin_dst != nil) {
                    st->cands[st->cand_count] = CAND_MPS_GAUSS_LIN;
                    st->cand_names[st->cand_count++] = "mps.g.lin";
                }
                if (st->priv_src != nil && st->priv_dst != nil) {
                    st->cands[st->cand_count] = CAND_MPS_GAUSS_PRIV;
                    st->cand_names[st->cand_count++] = "mps.g.priv";
                }
                if (st->priv_src != nil && st->priv_tmp != nil &&
                    st->priv_dst != nil) {
                    st->cands[st->cand_count] = CAND_MPS_CONV2P_PRIV;
                    st->cand_names[st->cand_count++] = "mps.c2p";
                }
            } else if (which == IMG_VS_GPU_RESIZE_F32) {
                st->mps_lanczos =
                    [[MPSImageLanczosScale alloc] initWithDevice:g_img_dev];
                st->mps_lanczos.edgeMode = MPSImageEdgeModeClamp;

                st->cands[st->cand_count] = CAND_VIMAGE_SCALE_F32;
                st->cand_names[st->cand_count++] = "vImage.scale";
                if (st->lin_src != nil && st->lin_dst != nil) {
                    st->cands[st->cand_count] = CAND_MPS_LANCZOS_LIN;
                    st->cand_names[st->cand_count++] = "mps.l3.lin";
                }
                if (st->priv_src != nil && st->priv_dst != nil) {
                    st->cands[st->cand_count] = CAND_MPS_LANCZOS_PRIV;
                    st->cand_names[st->cand_count++] = "mps.l3.priv";
                }
            } else if (which == IMG_VS_HETERO_HIST_U8) {
                MPSImageHistogramInfo hi = {
                    256u, YES, {0.0f, 0.0f, 0.0f, 0.0f},
                    {1.0f, 1.0f, 1.0f, 1.0f}};
                st->mps_hist =
                    [[MPSImageHistogram alloc] initWithDevice:g_img_dev
                                                histogramInfo:&hi];
                st->cands[st->cand_count] = CAND_VIMAGE_HIST_U8;
                st->cand_names[st->cand_count++] = "vImage.hist";
                if (st->lin_src != nil) {
                    st->cands[st->cand_count] = CAND_MPS_HIST_LIN;
                    st->cand_names[st->cand_count++] = "mps.h.lin";
                }
                if (st->priv_src != nil) {
                    st->cands[st->cand_count] = CAND_MPS_HIST_PRIV;
                    st->cand_names[st->cand_count++] = "mps.h.priv";
                }
            } else if (which == IMG_VS_GPU_BILAT_U8) {
                st->cands[st->cand_count] = CAND_CPU_BILAT_U8;
                st->cand_names[st->cand_count++] = "cpu.neon10";
                build_mpsgraph_bilateral(st);
                if (st->graph != nil) {
                    st->cands[st->cand_count] = CAND_MPSG_L1;
                    st->cand_names[st->cand_count++] = "mpsg.L1";
                    if (st->ex_l1 != nil) {
                        st->cands[st->cand_count] = CAND_MPSG_EX_L1;
                        st->cand_names[st->cand_count++] = "mpsg.exL1";
                    }
                    if (st->ex_l0 != nil) {
                        st->cands[st->cand_count] = CAND_MPSG_L0;
                        st->cand_names[st->cand_count++] = "mpsg.L0";
                        st->cands[st->cand_count] = CAND_MPSG_EX_L0;
                        st->cand_names[st->cand_count++] = "mpsg.exL0";
                    }
                }
            }
        }

        // Trial & verify EVERY base candidate; pick fastest passing by shown_4g
        int best_ci = 0;
        int best_gpu_ci = -1;
        double best_shown = INFINITY;
        double best_gpu_shown = INFINITY;
        size_t used = 0u;
        pair->trials[0] = '\0';

        for (int ci = 0; ci < st->cand_count; ci++) {
            int cpass = 0;
            char ctxt[sizeof pair->check[0]] = "";
            zero_base_out(st, ci);
            uint64_t t0 = bm_cpu_now_ns();
            bm_status s = run_base_once(st, ci, 0);
            double first_ns = (double)(bm_cpu_now_ns() - t0);
            if (s == BM_OK) {
                verify_base_cand(st, ci, ref_u8, ref_f64, ref_hist, 0, &cpass,
                                 ctxt, sizeof ctxt);
            }
            double ns = INFINITY;
            if (s == BM_OK && cpass) {
                s = trial_base_cand(st, ci, 0, first_ns, &ns);
                if (s != BM_OK) {
                    free(ref_u8);
                    free(ref_f64);
                    img_vs_release(st);
                    snprintf(message, message_size, "%s: %s trial failed",
                             request->name, st->cand_names[ci]);
                    return s;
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
            bm_status s = trial_base_cand(st, best_gpu_ci, 1, 0.0, &ev_ns);
            if (s != BM_OK) {
                free(ref_u8);
                free(ref_f64);
                img_vs_release(st);
                snprintf(message, message_size, "%s: %s.ev trial failed",
                         request->name, st->cand_names[best_gpu_ci]);
                return s;
            }
            if (used < sizeof pair->trials) {
                used += (size_t)snprintf(pair->trials + used,
                                         sizeof pair->trials - used,
                                         " %s.ev=%.4g",
                                         st->cand_names[best_gpu_ci], ev_ns);
            }
            if (shown_4g(ev_ns) < best_shown) {
                best_shown = shown_4g(ev_ns);
                st->base_idx = best_gpu_ci;
                st->base_use_event = 1;
            }
        }

        // Final verified base run
        zero_base_out(st, st->base_idx);
        bm_status bs = run_base_once(st, st->base_idx, st->base_use_event);
        if (bs != BM_OK) {
            free(ref_u8);
            free(ref_f64);
            img_vs_release(st);
            return bs;
        }
        verify_base_cand(st, st->base_idx, ref_u8, ref_f64, ref_hist,
                         st->corrupt == VS_BASE, &pair->check_pass[VS_BASE],
                         pair->check[VS_BASE], sizeof pair->check[VS_BASE]);

        // Trial / calibrate ours, then verify 100%
        if (!is_gpu) {
            st->ours_use_event = 0;
            memset(st->cpu_dst[VS_OURS], 0, dst_bytes);
            bm_status os = run_ours_once(st, 0);
            if (os != BM_OK) {
                free(ref_u8);
                free(ref_f64);
                img_vs_release(st);
                return os;
            }
        } else if (is_hetero) {
            st->ours_use_event = 1;
            for (int w = 0; w < 5; w++) {
                bm_status os = run_ours_once(st, 1);
                if (os != BM_OK) {
                    free(ref_u8);
                    free(ref_f64);
                    img_vs_release(st);
                    return os;
                }
            }
            if (which == IMG_VS_HETERO_HIST_U8) {
                memset(st->gpu_hist[VS_OURS].contents, 0,
                       4u * 256u * sizeof(uint32_t));
            } else {
                memset(st->gpu_dst[VS_OURS].contents, 0, dst_bytes);
            }
            bm_status os = run_ours_once(st, 1);
            if (os != BM_OK) {
                free(ref_u8);
                free(ref_f64);
                img_vs_release(st);
                return os;
            }
        } else {
            double w_wait = INFINITY, w_ev = INFINITY;
            bm_status os = trial_ours_gpu(st, 0, &w_wait);
            if (os == BM_OK) {
                os = trial_ours_gpu(st, 1, &w_ev);
            }
            if (os != BM_OK) {
                free(ref_u8);
                free(ref_f64);
                img_vs_release(st);
                return os;
            }
            st->ours_use_event = (w_ev <= w_wait) ? 1 : 0;
            memset(st->gpu_dst[VS_OURS].contents, 0, dst_bytes);
            os = run_ours_once(st, st->ours_use_event);
            if (os != BM_OK) {
                free(ref_u8);
                free(ref_f64);
                img_vs_release(st);
                return os;
            }
        }

        verify_ours(st, ref_u8, ref_f64, ref_hist, st->corrupt == VS_OURS,
                    &pair->check_pass[VS_OURS], pair->check[VS_OURS],
                    sizeof pair->check[VS_OURS]);

        free(ref_u8);
        free(ref_f64);
    }

    // Ideal bytes & FLOPs
    if (which == IMG_VS_HETERO_HIST_U8) {
        pair->bytes = (double)src_bytes + 4.0 * 256.0 * 4.0;
        pair->flops = (double)sw * sh * 4.0;
    } else if (which == IMG_VS_GPU_BILAT_U8) {
        double taps = (double)(2u * radius + 1u) * (double)(2u * radius + 1u);
        pair->bytes = (double)(src_bytes + dst_bytes);
        pair->flops = (double)sw * sh * taps * 18.0;
    } else if (which == IMG_VS_GPU_RESIZE_F32) {
        double tx = 6.0 * fmax(1.0, (double)sw / (double)dw);
        double ty = 6.0 * fmax(1.0, (double)sh / (double)dh);
        pair->bytes = (double)(src_bytes + dst_bytes);
        pair->flops = (double)dw * dh * 4.0 * 2.0 * (tx + ty);
    } else {
        double klen = (double)(2u * radius + 1u);
        pair->bytes = (double)(src_bytes + dst_bytes);
        pair->flops = (double)sw * sh * 4.0 * 4.0 * klen;
    }

    pair->calls = st->calls;
    pair->state = st;
    pair->sample = img_vs_sample;
    pair->release = img_vs_release;
    snprintf(pair->base_call, sizeof pair->base_call, "%s%s",
             st->cand_names[st->base_idx], st->base_use_event ? ".ev" : "");
    return BM_OK;
}
