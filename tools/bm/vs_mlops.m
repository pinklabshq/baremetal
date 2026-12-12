// SPDX-License-Identifier: Apache-2.0
#define ACCELERATE_NEW_LAPACK
#import <Accelerate/Accelerate.h>
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <MetalPerformanceShaders/MetalPerformanceShaders.h>
#import <MetalPerformanceShadersGraph/MetalPerformanceShadersGraph.h>

#include <math.h>
#include <pthread/qos.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "apple_gap.h"
#include "vs.h"

#include <baremetal/mlops.h>
#include <baremetal/status.h>
#include <baremetal/timing.h>

#define MLOPS_TRIAL_SAMPLES 5
#define MLOPS_TRIAL_WARM_NS 15000000ull
#define MLOPS_CPU_TRIAL_SAMPLES 9
#define MLOPS_CPU_TRIAL_WARM_NS 1500000ull
#define MLOPS_SPIN_TIMEOUT_NS 10000000000ull
#define MLOPS_FULL_CHECK_ELEMS 262144u
#define MLOPS_SAMPLE_ROWS 32u
#define MLOPS_MAX_CANDIDATES 4

typedef enum mlops_vs_kind {
    MLOPS_VS_GPU_RMSNORM = 0,
    MLOPS_VS_GPU_RES_RMSNORM = 1,
    MLOPS_VS_GPU_SOFTMAX = 2,
    MLOPS_VS_GPU_ROPE = 3,
    MLOPS_VS_GPU_SWIGLU = 4,
    MLOPS_VS_CPU_RMSNORM = 5,
    MLOPS_VS_CPU_SOFTMAX = 6,
} mlops_vs_kind;

static id<MTLDevice> mlops_device;
static id<MTLCommandQueue> mlops_queue;
static id<MTLSharedEvent> mlops_event;
static uint64_t mlops_signals;

static bm_status open_metal(char *message, size_t message_size)
{
    if (mlops_device != nil) {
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
    mlops_device = dev;
    mlops_queue = q;
    mlops_event = ev;
    return BM_OK;
}

static id<MTLBuffer> new_shared(size_t bytes)
{
    return [mlops_device newBufferWithLength:bytes > 0 ? bytes : 16u
                                     options:MTLResourceStorageModeShared];
}

static uint32_t xorshift32(uint32_t *s)
{
    uint32_t x = *s;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    *s = x;
    return x;
}

static inline uint16_t f32_to_f16(float v)
{
    _Float16 h = (_Float16)v;
    uint16_t b;
    memcpy(&b, &h, 2);
    return b;
}

static inline float f16_to_f32(uint16_t b)
{
    _Float16 h;
    memcpy(&h, &b, 2);
    return (float)h;
}

static int cmp_double(const void *a, const void *b)
{
    double x = *(const double *)a;
    double y = *(const double *)b;
    return (x > y) - (x < y);
}

static void fill_f16(uint16_t *p, size_t n, uint32_t seed, float scale)
{
    uint32_t s = seed | 1u;
    for (size_t i = 0; i < n; i++) {
        int v = (int)(xorshift32(&s) >> 21) - 1024;
        p[i] = f32_to_f16(((float)v / 1024.0f) * scale);
    }
}

static void fill_f32(float *p, size_t n, uint32_t seed, float scale)
{
    uint32_t s = seed | 1u;
    for (size_t i = 0; i < n; i++) {
        int v = (int)(xorshift32(&s) >> 21) - 1024;
        p[i] = ((float)v / 1024.0f) * scale;
    }
}

typedef struct mlops_vs_state {
    mlops_vs_kind kind;
    int is_gpu;
    uint32_t rows; // M for 2D, H*S for RoPE
    uint32_t dim;  // D
    uint32_t heads;
    uint32_t seq_len;
    float eps;
    int corrupt;
    uint32_t calls;
    double tick_ns;

    int cand_count;
    int base_idx;
    const char *cand_names[MLOPS_MAX_CANDIDATES];
    int base_use_event;
    int ours_use_event;
    double base_gpu_ns;
    double ours_gpu_ns;

    // GPU buffers (VS_BASE = 0, VS_OURS = 1)
    id<MTLBuffer> x[2];
    id<MTLBuffer> aux[2];     // residual (res_rmsnorm) or up (swiglu)
    id<MTLBuffer> w[2];       // weight (rmsnorm, res_rmsnorm)
    id<MTLBuffer> out[2];     // norm_out / y
    id<MTLBuffer> res_out[2]; // res_out for res_rmsnorm
    id<MTLBuffer> cos_f32;    // [S, D/2] float32 for ours RoPE
    id<MTLBuffer> sin_f32;
    id<MTLBuffer> cos_f16; // [S, D/2] FP16 for MPSGraph slice RoPE
    id<MTLBuffer> sin_f16;
    id<MTLBuffer> cos_f16_full; // [S, D] FP16 for MPSGraph rotate_half RoPE
    id<MTLBuffer> sin_f16_full;

    bm_gpu_mlops *gpu;

    // Apple GPU baselines
    MPSGraph *graph[2];
    NSDictionary *feeds[2];
    NSDictionary *results[2];
    MPSGraphExecutionDescriptor *exec_l0;
    MPSMatrixSoftMax *mps_sm;
    MPSMatrix *mps_in;
    MPSMatrix *mps_out;

    // CPU buffers (VS_BASE = 0, VS_OURS = 1)
    float *cx[2];
    float *cw[2];
    float *cout[2];
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
    BNNSFilter bnns_sm;
#pragma clang diagnostic pop
} mlops_vs_state;

static void mlops_release(void *ctx)
{
    mlops_vs_state *st = ctx;
    if (st == NULL) {
        return;
    }
    bm_gpu_mlops_free(st->gpu);
    if (st->bnns_sm != NULL) {
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
        BNNSFilterDestroy(st->bnns_sm);
#pragma clang diagnostic pop
        st->bnns_sm = NULL;
    }
    for (int side = 0; side < 2; side++) {
        st->x[side] = nil;
        st->aux[side] = nil;
        st->w[side] = nil;
        st->out[side] = nil;
        st->res_out[side] = nil;
        free(st->cx[side]);
        free(st->cw[side]);
        free(st->cout[side]);
    }
    st->cos_f32 = nil;
    st->sin_f32 = nil;
    st->cos_f16 = nil;
    st->sin_f16 = nil;
    st->cos_f16_full = nil;
    st->sin_f16_full = nil;
    for (int g = 0; g < 2; g++) {
        st->graph[g] = nil;
        st->feeds[g] = nil;
        st->results[g] = nil;
    }
    st->exec_l0 = nil;
    st->mps_sm = nil;
    st->mps_in = nil;
    st->mps_out = nil;
    free(st);
}

static bm_status wait_cmd_buf(id<MTLCommandBuffer> cb, int use_event,
                              double *gpu_ns_out)
{
    if (use_event && gpu_ns_out == NULL) {
        uint64_t val = ++mlops_signals;
        [cb encodeSignalEvent:mlops_event value:val];
        [cb commit];
        uint64_t deadline = bm_cpu_now_ns() + MLOPS_SPIN_TIMEOUT_NS;
        while (mlops_event.signaledValue < val) {
            if (bm_cpu_now_ns() > deadline) {
                [mlops_event waitUntilSignaledValue:val timeoutMS:1000];
                if (mlops_event.signaledValue < val) {
                    return BM_ERR_GPU;
                }
                break;
            }
            __asm__ volatile("yield");
        }
        return cb.status == MTLCommandBufferStatusError ? BM_ERR_GPU : BM_OK;
    }
    [cb commit];
    [cb waitUntilCompleted];
    if (cb.status != MTLCommandBufferStatusCompleted) {
        return BM_ERR_GPU;
    }
    if (gpu_ns_out != NULL) {
        CFTimeInterval s = cb.GPUStartTime;
        CFTimeInterval e = cb.GPUEndTime;
        *gpu_ns_out = (e > s && s > 0.0) ? (e - s) * 1e9 : 0.0;
    }
    return BM_OK;
}

static bm_status run_ours_gpu_once(const mlops_vs_state *st, int use_event,
                                   double *gpu_ns_out)
{
    @autoreleasepool {
        id<MTLCommandBuffer> cb = [mlops_queue commandBuffer];
        if (cb == nil) {
            return BM_ERR_METAL;
        }
        bm_status status = BM_ERR_ARG;
        void *cb_ptr = (__bridge void *)cb;
        switch (st->kind) {
        case MLOPS_VS_GPU_RMSNORM:
            status = bm_gpu_rmsnorm_encode(
                st->gpu, cb_ptr, (__bridge void *)st->x[VS_OURS], 0u,
                (__bridge void *)st->w[VS_OURS], 0u,
                (__bridge void *)st->out[VS_OURS], 0u, st->rows, st->dim,
                st->eps, BM_MLOPS_F16);
            break;
        case MLOPS_VS_GPU_RES_RMSNORM:
            status = bm_gpu_res_rmsnorm_encode(
                st->gpu, cb_ptr, (__bridge void *)st->x[VS_OURS], 0u,
                (__bridge void *)st->aux[VS_OURS], 0u,
                (__bridge void *)st->w[VS_OURS], 0u,
                (__bridge void *)st->res_out[VS_OURS], 0u,
                (__bridge void *)st->out[VS_OURS], 0u, st->rows, st->dim,
                st->eps, BM_MLOPS_F16);
            break;
        case MLOPS_VS_GPU_SOFTMAX:
            status = bm_gpu_softmax_encode(
                st->gpu, cb_ptr, (__bridge void *)st->x[VS_OURS], 0u,
                (__bridge void *)st->out[VS_OURS], 0u, st->rows, st->dim,
                BM_MLOPS_F16);
            break;
        case MLOPS_VS_GPU_ROPE:
            status = bm_gpu_rope_encode(
                st->gpu, cb_ptr, (__bridge void *)st->x[VS_OURS], 0u,
                (__bridge void *)st->out[VS_OURS], 0u,
                (__bridge void *)st->cos_f32, 0u, (__bridge void *)st->sin_f32,
                0u, 1u, st->heads, st->seq_len, st->dim, 0u, 10000.0f,
                BM_ROPE_HALF_SPLIT, BM_MLOPS_F16);
            break;
        case MLOPS_VS_GPU_SWIGLU:
            status = bm_gpu_swiglu_encode(
                st->gpu, cb_ptr, (__bridge void *)st->x[VS_OURS], 0u,
                (__bridge void *)st->aux[VS_OURS], 0u,
                (__bridge void *)st->out[VS_OURS], 0u,
                (uint64_t)st->rows * st->dim, BM_MLOPS_F16);
            break;
        default:
            return BM_ERR_ARG;
        }
        if (status != BM_OK) {
            return status;
        }
        return wait_cmd_buf(cb, use_event, gpu_ns_out);
    }
}

static bm_status run_base_gpu_once(const mlops_vs_state *st, int cand,
                                   int use_event, double *gpu_ns_out)
{
    @autoreleasepool {
        if (st->kind == MLOPS_VS_GPU_SOFTMAX && cand == 2) {
            id<MTLCommandBuffer> cb = [mlops_queue commandBuffer];
            if (cb == nil) {
                return BM_ERR_METAL;
            }
            [st->mps_sm encodeToCommandBuffer:cb
                                  inputMatrix:st->mps_in
                                 resultMatrix:st->mps_out];
            return wait_cmd_buf(cb, use_event, gpu_ns_out);
        }
        int gi = cand / 2;
        int is_l0 = cand & 1;
        id<MTLCommandBuffer> raw = [mlops_queue commandBuffer];
        if (raw == nil) {
            return BM_ERR_METAL;
        }
        MPSCommandBuffer *cb =
            [MPSCommandBuffer commandBufferWithCommandBuffer:raw];
        [st->graph[gi] encodeToCommandBuffer:cb
                                       feeds:st->feeds[gi]
                            targetOperations:nil
                           resultsDictionary:st->results[gi]
                         executionDescriptor:is_l0 ? st->exec_l0 : nil];
        if (use_event && gpu_ns_out == NULL) {
            return wait_cmd_buf(cb, 1, NULL);
        }
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status == MTLCommandBufferStatusError) {
            return BM_ERR_GPU;
        }
        if (gpu_ns_out != NULL) {
            CFTimeInterval s0 = raw.GPUStartTime;
            CFTimeInterval e0 = raw.GPUEndTime;
            CFTimeInterval s1 = cb.GPUStartTime;
            CFTimeInterval e1 = cb.GPUEndTime;
            int v0 = (e0 > s0 && s0 > 0.0);
            int v1 = (e1 > s1 && s1 > 0.0);
            if (v0 && v1) {
                CFTimeInterval s = s0 < s1 ? s0 : s1;
                CFTimeInterval e = e0 > e1 ? e0 : e1;
                *gpu_ns_out = (e - s) * 1e9;
            } else if (v0) {
                *gpu_ns_out = (e0 - s0) * 1e9;
            } else if (v1) {
                *gpu_ns_out = (e1 - s1) * 1e9;
            } else {
                *gpu_ns_out = 0.0;
            }
        }
        return BM_OK;
    }
}

static bm_status run_cpu_once(const mlops_vs_state *st, int side, int cand)
{
    if (st->kind == MLOPS_VS_CPU_RMSNORM) {
        if (side == VS_OURS) {
            return bm_cpu_rmsnorm(st->cx[VS_OURS], st->cw[VS_OURS],
                                  st->cout[VS_OURS], st->rows, st->dim, st->eps,
                                  BM_MLOPS_F32, 0u);
        }
        const float *xp = st->cx[VS_BASE];
        const float *wp = st->cw[VS_BASE];
        float *yp = st->cout[VS_BASE];
        const uint32_t M = st->rows, D = st->dim;
        for (uint32_t r = 0; r < M; r++) {
            const float *xr = xp + (size_t)r * D;
            float *yr = yp + (size_t)r * D;
            float ss = 0.0f;
            if (cand == 0) {
                vDSP_svesq(xr, 1, &ss, D);
            } else {
                ss = cblas_sdot((int)D, xr, 1, xr, 1);
            }
            float inv = 1.0f / sqrtf(ss / (float)D + st->eps);
            vDSP_vsmul(xr, 1, &inv, yr, 1, D);
            vDSP_vmul(yr, 1, wp, 1, yr, 1, D);
        }
        return BM_OK;
    }
    if (st->kind == MLOPS_VS_CPU_SOFTMAX) {
        if (side == VS_OURS) {
            return bm_cpu_softmax(st->cx[VS_OURS], st->cout[VS_OURS], st->rows,
                                  st->dim, BM_MLOPS_F32, 0u);
        }
        const float *xp = st->cx[VS_BASE];
        float *yp = st->cout[VS_BASE];
        const uint32_t M = st->rows, D = st->dim;
        if (cand == 0 && st->bnns_sm != NULL) {
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
            int rc = BNNSFilterApplyBatch(st->bnns_sm, M, xp, D, yp, D);
#pragma clang diagnostic pop
            return rc == 0 ? BM_OK : BM_ERR_UNSUPPORTED;
        }
        int n = (int)D;
        for (uint32_t r = 0; r < M; r++) {
            const float *xr = xp + (size_t)r * D;
            float *yr = yp + (size_t)r * D;
            float mx = 0.0f;
            vDSP_maxv(xr, 1, &mx, D);
            float neg = -mx;
            vDSP_vsadd(xr, 1, &neg, yr, 1, D);
            vvexpf(yr, yr, &n);
            float sm = 0.0f;
            vDSP_sve(yr, 1, &sm, D);
            float inv = 1.0f / sm;
            vDSP_vsmul(yr, 1, &inv, yr, 1, D);
        }
        return BM_OK;
    }
    return BM_ERR_ARG;
}

static bm_status mlops_sample(void *ctx, int side, uint32_t calls, uint64_t *ns)
{
    mlops_vs_state *st = ctx;
    if (st->is_gpu) {
        @autoreleasepool {
            uint64_t begin = bm_cpu_now_ns();
            for (uint32_t i = 0; i < calls; i++) {
                bm_status status =
                    side == VS_OURS
                        ? run_ours_gpu_once(st, st->ours_use_event, NULL)
                        : run_base_gpu_once(st, st->base_idx,
                                            st->base_use_event, NULL);
                if (status != BM_OK) {
                    return status;
                }
            }
            *ns = bm_cpu_now_ns() - begin;
        }
        return BM_OK;
    }
    uint64_t begin = bm_cpu_ticks();
    for (uint32_t i = 0; i < calls; i++) {
        bm_status status = run_cpu_once(st, side, st->base_idx);
        if (status != BM_OK) {
            return status;
        }
    }
    uint64_t end = bm_cpu_ticks();
    *ns = (uint64_t)llround((double)(end - begin) * st->tick_ns);
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Double-precision reference verification (full <= 262144 elems, else >= 32
// sampled rows covering first/middle/last/random, checking ALL columns!)
// ---------------------------------------------------------------------------

static void pick_rows(uint32_t rows, uint32_t *out_rows, uint32_t *out_count)
{
    if (rows <= MLOPS_SAMPLE_ROWS) {
        for (uint32_t r = 0; r < rows; r++) {
            out_rows[r] = r;
        }
        *out_count = rows;
        return;
    }
    out_rows[0] = 0u;
    out_rows[1] = rows / 2u;
    out_rows[2] = rows - 1u;
    uint32_t cnt = 3u;
    uint32_t rng = 0x681234u ^ rows;
    while (cnt < MLOPS_SAMPLE_ROWS) {
        uint32_t r = xorshift32(&rng) % rows;
        int dup = 0;
        for (uint32_t k = 0; k < cnt; k++) {
            if (out_rows[k] == r) {
                dup = 1;
                break;
            }
        }
        if (!dup) {
            out_rows[cnt++] = r;
        }
    }
    *out_count = cnt;
}

static void check_output(const mlops_vs_state *st, int side, int *pass,
                         char *text, size_t text_sz)
{
    const uint64_t total_elems = (uint64_t)st->rows * st->dim;
    const int full = total_elems <= MLOPS_FULL_CHECK_ELEMS;
    uint32_t sampled[MLOPS_SAMPLE_ROWS];
    uint32_t n_rows = 0u;
    if (!full) {
        pick_rows(st->rows, sampled, &n_rows);
    } else {
        n_rows = st->rows;
    }

    uint64_t checked = 0u;
    uint64_t failed = 0u;
    double max_err = 0.0;
    double tol_at_max = 0.0;

    if (st->is_gpu) {
        const uint16_t *xp = st->x[side].contents;
        const uint16_t *ap = st->aux[side] != nil ? st->aux[side].contents : NULL;
        const uint16_t *wp = st->w[side] != nil ? st->w[side].contents : NULL;
        const uint16_t *op = st->out[side].contents;
        const uint16_t *rop =
            st->res_out[side] != nil ? st->res_out[side].contents : NULL;
        const uint32_t D = st->dim;
        double *row_ref = malloc((size_t)D * sizeof(double));
        double *row_ref2 = malloc((size_t)D * sizeof(double));
        if (!row_ref || !row_ref2) {
            free(row_ref);
            free(row_ref2);
            *pass = 0;
            snprintf(text, text_sz, "oom in check");
            return;
        }
        for (uint32_t ri = 0; ri < n_rows; ri++) {
            uint32_t r = full ? ri : sampled[ri];
            size_t base = (size_t)r * D;
            if (st->kind == MLOPS_VS_GPU_RMSNORM) {
                double ss = 0.0;
                for (uint32_t j = 0; j < D; j++) {
                    double v = f16_to_f32(xp[base + j]);
                    ss += v * v;
                }
                double inv = 1.0 / sqrt(ss / (double)D + (double)st->eps);
                for (uint32_t j = 0; j < D; j++) {
                    row_ref[j] =
                        f16_to_f32(xp[base + j]) * inv * f16_to_f32(wp[j]);
                }
            } else if (st->kind == MLOPS_VS_GPU_RES_RMSNORM) {
                double ss = 0.0;
                for (uint32_t j = 0; j < D; j++) {
                    double s = (double)f16_to_f32(xp[base + j]) +
                               (double)f16_to_f32(ap[base + j]);
                    row_ref2[j] = s;
                    ss += s * s;
                }
                double inv = 1.0 / sqrt(ss / (double)D + (double)st->eps);
                for (uint32_t j = 0; j < D; j++) {
                    row_ref[j] = row_ref2[j] * inv * f16_to_f32(wp[j]);
                }
            } else if (st->kind == MLOPS_VS_GPU_SOFTMAX) {
                double mx = -INFINITY;
                for (uint32_t j = 0; j < D; j++) {
                    double v = f16_to_f32(xp[base + j]);
                    if (v > mx) {
                        mx = v;
                    }
                }
                double sm = 0.0;
                for (uint32_t j = 0; j < D; j++) {
                    row_ref[j] = exp(f16_to_f32(xp[base + j]) - mx);
                    sm += row_ref[j];
                }
                for (uint32_t j = 0; j < D; j++) {
                    row_ref[j] /= sm;
                }
            } else if (st->kind == MLOPS_VS_GPU_ROPE) {
                uint32_t hd = D / 2u;
                uint32_t s = r % st->seq_len;
                const float *ct =
                    (const float *)st->cos_f32.contents + (size_t)s * hd;
                const float *sn =
                    (const float *)st->sin_f32.contents + (size_t)s * hd;
                for (uint32_t j = 0; j < hd; j++) {
                    double x0 = f16_to_f32(xp[base + j]);
                    double x1 = f16_to_f32(xp[base + hd + j]);
                    double cv = ct[j];
                    double sv = sn[j];
                    row_ref[j] = x0 * cv - x1 * sv;
                    row_ref[hd + j] = x1 * cv + x0 * sv;
                }
            } else {
                for (uint32_t j = 0; j < D; j++) {
                    double g = f16_to_f32(xp[base + j]);
                    double u = f16_to_f32(ap[base + j]);
                    row_ref[j] = (g / (1.0 + exp(-g))) * u;
                }
            }
            for (uint32_t j = 0; j < D; j++) {
                float gv = f16_to_f32(op[base + j]);
                double err = fabs((double)gv - row_ref[j]);
                double tol = 2e-3 + 2e-3 * fabs(row_ref[j]);
                if (!isfinite(gv) || err > tol) {
                    failed++;
                }
                if (err >= max_err) {
                    max_err = err;
                    tol_at_max = tol;
                }
                checked++;
                if (st->kind == MLOPS_VS_GPU_RES_RMSNORM) {
                    float rgv = f16_to_f32(rop[base + j]);
                    double rerr = fabs((double)rgv - row_ref2[j]);
                    double rtol = 2e-3 + 2e-3 * fabs(row_ref2[j]);
                    if (!isfinite(rgv) || rerr > rtol) {
                        failed++;
                    }
                    if (rerr >= max_err) {
                        max_err = rerr;
                        tol_at_max = rtol;
                    }
                    checked++;
                }
            }
        }
        free(row_ref);
        free(row_ref2);
    } else {
        const float *xp = st->cx[side];
        const float *wp = st->cw[side];
        const float *op = st->cout[side];
        const uint32_t D = st->dim;
        double *row_ref = malloc((size_t)D * sizeof(double));
        if (!row_ref) {
            *pass = 0;
            snprintf(text, text_sz, "oom in check");
            return;
        }
        for (uint32_t ri = 0; ri < n_rows; ri++) {
            uint32_t r = full ? ri : sampled[ri];
            size_t base = (size_t)r * D;
            if (st->kind == MLOPS_VS_CPU_RMSNORM) {
                double ss = 0.0;
                for (uint32_t j = 0; j < D; j++) {
                    double v = xp[base + j];
                    ss += v * v;
                }
                double inv = 1.0 / sqrt(ss / (double)D + (double)st->eps);
                for (uint32_t j = 0; j < D; j++) {
                    row_ref[j] = (double)xp[base + j] * inv * (double)wp[j];
                }
            } else {
                double mx = -INFINITY;
                for (uint32_t j = 0; j < D; j++) {
                    if (xp[base + j] > mx) {
                        mx = xp[base + j];
                    }
                }
                double sm = 0.0;
                for (uint32_t j = 0; j < D; j++) {
                    row_ref[j] = exp((double)xp[base + j] - mx);
                    sm += row_ref[j];
                }
                for (uint32_t j = 0; j < D; j++) {
                    row_ref[j] /= sm;
                }
            }
            for (uint32_t j = 0; j < D; j++) {
                float gv = op[base + j];
                double err = fabs((double)gv - row_ref[j]);
                double tol = 1e-5 + 1e-5 * fabs(row_ref[j]);
                if (!isfinite(gv) || err > tol) {
                    failed++;
                }
                if (err >= max_err) {
                    max_err = err;
                    tol_at_max = tol;
                }
                checked++;
            }
        }
        free(row_ref);
    }

    *pass = failed == 0u;
    double gns = side == VS_BASE ? st->base_gpu_ns : st->ours_gpu_ns;
    if (st->is_gpu) {
        snprintf(text, text_sz,
                 "checked=%llu failed=%llu max_err=%.3g tol=%.3g gpu_ns=%.1f",
                 (unsigned long long)checked, (unsigned long long)failed,
                 max_err, tol_at_max, gns);
    } else {
        snprintf(text, text_sz, "checked=%llu failed=%llu max_err=%.3g tol=%.3g",
                 (unsigned long long)checked, (unsigned long long)failed,
                 max_err, tol_at_max);
    }
}

static bm_status trial_gpu_base(mlops_vs_state *st, int cand, int use_event,
                                double *wall_ns_out, double *gpu_ns_out)
{
    uint64_t warmed = 0u;
    for (int w = 0; w < 4 || warmed < MLOPS_TRIAL_WARM_NS; w++) {
        uint64_t t0 = bm_cpu_now_ns();
        bm_status status = run_base_gpu_once(st, cand, use_event, NULL);
        if (status != BM_OK) {
            return status;
        }
        uint64_t dt = bm_cpu_now_ns() - t0;
        warmed += dt > 0u ? dt : 1u;
        if (w >= 128) {
            break;
        }
    }
    double walls[MLOPS_TRIAL_SAMPLES];
    double gpus[MLOPS_TRIAL_SAMPLES];
    for (int i = 0; i < MLOPS_TRIAL_SAMPLES; i++) {
        double gns = 0.0;
        uint64_t t0 = bm_cpu_now_ns();
        bm_status status = run_base_gpu_once(
            st, cand, use_event, gpu_ns_out != NULL ? &gns : NULL);
        if (status != BM_OK) {
            return status;
        }
        walls[i] = (double)(bm_cpu_now_ns() - t0);
        gpus[i] = gns;
    }
    qsort(walls, MLOPS_TRIAL_SAMPLES, sizeof walls[0], cmp_double);
    *wall_ns_out = walls[MLOPS_TRIAL_SAMPLES / 2];
    if (gpu_ns_out != NULL) {
        qsort(gpus, MLOPS_TRIAL_SAMPLES, sizeof gpus[0], cmp_double);
        *gpu_ns_out = gpus[MLOPS_TRIAL_SAMPLES / 2];
    }
    return BM_OK;
}

static bm_status trial_gpu_ours(mlops_vs_state *st, int use_event,
                                double *wall_ns_out, double *gpu_ns_out)
{
    uint64_t warmed = 0u;
    for (int w = 0; w < 4 || warmed < MLOPS_TRIAL_WARM_NS; w++) {
        uint64_t t0 = bm_cpu_now_ns();
        bm_status status = run_ours_gpu_once(st, use_event, NULL);
        if (status != BM_OK) {
            return status;
        }
        uint64_t dt = bm_cpu_now_ns() - t0;
        warmed += dt > 0u ? dt : 1u;
        if (w >= 128) {
            break;
        }
    }
    double walls[MLOPS_TRIAL_SAMPLES];
    double gpus[MLOPS_TRIAL_SAMPLES];
    for (int i = 0; i < MLOPS_TRIAL_SAMPLES; i++) {
        double gns = 0.0;
        uint64_t t0 = bm_cpu_now_ns();
        bm_status status =
            run_ours_gpu_once(st, use_event, gpu_ns_out != NULL ? &gns : NULL);
        if (status != BM_OK) {
            return status;
        }
        walls[i] = (double)(bm_cpu_now_ns() - t0);
        gpus[i] = gns;
    }
    qsort(walls, MLOPS_TRIAL_SAMPLES, sizeof walls[0], cmp_double);
    *wall_ns_out = walls[MLOPS_TRIAL_SAMPLES / 2];
    if (gpu_ns_out != NULL) {
        qsort(gpus, MLOPS_TRIAL_SAMPLES, sizeof gpus[0], cmp_double);
        *gpu_ns_out = gpus[MLOPS_TRIAL_SAMPLES / 2];
    }
    return BM_OK;
}

static bm_status trial_cpu_base(mlops_vs_state *st, int cand,
                                double *per_call_ns)
{
    uint64_t warmed = 0u;
    while (warmed < MLOPS_CPU_TRIAL_WARM_NS) {
        uint64_t t0 = bm_cpu_ticks();
        for (uint32_t c = 0; c < st->calls; c++) {
            bm_status status = run_cpu_once(st, VS_BASE, cand);
            if (status != BM_OK) {
                return status;
            }
        }
        uint64_t dt =
            (uint64_t)llround((double)(bm_cpu_ticks() - t0) * st->tick_ns);
        warmed += dt > 0u ? dt : 1u;
    }
    double times[MLOPS_CPU_TRIAL_SAMPLES];
    for (int i = 0; i < MLOPS_CPU_TRIAL_SAMPLES; i++) {
        uint64_t t0 = bm_cpu_ticks();
        for (uint32_t c = 0; c < st->calls; c++) {
            bm_status status = run_cpu_once(st, VS_BASE, cand);
            if (status != BM_OK) {
                return status;
            }
        }
        times[i] = (double)(bm_cpu_ticks() - t0) * st->tick_ns / st->calls;
    }
    qsort(times, MLOPS_CPU_TRIAL_SAMPLES, sizeof times[0], cmp_double);
    *per_call_ns = times[MLOPS_CPU_TRIAL_SAMPLES / 2];
    return BM_OK;
}

static void build_apple_gpu_graphs(mlops_vs_state *st)
{
    MPSGraphCompilationDescriptor *c0 = [MPSGraphCompilationDescriptor new];
    c0.optimizationLevel = MPSGraphOptimizationLevel0;
    st->exec_l0 = [MPSGraphExecutionDescriptor new];
    st->exec_l0.compilationDescriptor = c0;

    const uint32_t M = st->rows, D = st->dim;
    if (st->kind == MLOPS_VS_GPU_RMSNORM) {
        st->cand_count = 4;
        st->cand_names[0] = "mpsgraph.L1";
        st->cand_names[1] = "mpsgraph.L0";
        st->cand_names[2] = "mpsgraph.norm.L1";
        st->cand_names[3] = "mpsgraph.norm.L0";
        for (int gi = 0; gi < 2; gi++) {
            MPSGraph *g = [MPSGraph new];
            MPSGraphTensor *xt = [g placeholderWithShape:@[ @(M), @(D) ]
                                                dataType:MPSDataTypeFloat16
                                                    name:nil];
            MPSGraphTensor *wt = [g placeholderWithShape:@[ @(1), @(D) ]
                                                dataType:MPSDataTypeFloat16
                                                    name:nil];
            MPSGraphTensor *xf = [g castTensor:xt
                                        toType:MPSDataTypeFloat32
                                          name:nil];
            MPSGraphTensor *wf = [g castTensor:wt
                                        toType:MPSDataTypeFloat32
                                          name:nil];
            MPSGraphTensor *mn = [g meanOfTensor:[g squareWithTensor:xf name:nil]
                                            axes:@[ @(-1) ]
                                            name:nil];
            MPSGraphTensor *yf = nil;
            if (gi == 0) {
                MPSGraphTensor *ep =
                    [g constantWithScalar:st->eps dataType:MPSDataTypeFloat32];
                MPSGraphTensor *rs = [g
                    reciprocalSquareRootWithTensor:
                        [g additionWithPrimaryTensor:mn
                                     secondaryTensor:ep
                                                name:nil]
                                              name:nil];
                yf = [g multiplicationWithPrimaryTensor:
                            [g multiplicationWithPrimaryTensor:xf
                                               secondaryTensor:rs
                                                          name:nil]
                                        secondaryTensor:wf
                                                   name:nil];
            } else {
                MPSGraphTensor *z =
                    [g constantWithScalar:0.0
                                    shape:@[ @(M), @(1) ]
                                 dataType:MPSDataTypeFloat32];
                yf = [g normalizationWithTensor:xf
                                     meanTensor:z
                                 varianceTensor:mn
                                    gammaTensor:wf
                                     betaTensor:nil
                                        epsilon:st->eps
                                           name:nil];
            }
            MPSGraphTensor *yh = [g castTensor:yf
                                        toType:MPSDataTypeFloat16
                                          name:nil];
            st->graph[gi] = g;
            st->feeds[gi] = @{
                xt : [[MPSGraphTensorData alloc]
                    initWithMTLBuffer:st->x[VS_BASE]
                                shape:@[ @(M), @(D) ]
                             dataType:MPSDataTypeFloat16],
                wt : [[MPSGraphTensorData alloc]
                    initWithMTLBuffer:st->w[VS_BASE]
                                shape:@[ @(1), @(D) ]
                             dataType:MPSDataTypeFloat16],
            };
            st->results[gi] = @{
                yh : [[MPSGraphTensorData alloc]
                    initWithMTLBuffer:st->out[VS_BASE]
                                shape:@[ @(M), @(D) ]
                             dataType:MPSDataTypeFloat16],
            };
        }
    } else if (st->kind == MLOPS_VS_GPU_RES_RMSNORM) {
        st->cand_count = 4;
        st->cand_names[0] = "mpsgraph.L1";
        st->cand_names[1] = "mpsgraph.L0";
        st->cand_names[2] = "mpsgraph.norm.L1";
        st->cand_names[3] = "mpsgraph.norm.L0";
        for (int gi = 0; gi < 2; gi++) {
            MPSGraph *g = [MPSGraph new];
            MPSGraphTensor *xt = [g placeholderWithShape:@[ @(M), @(D) ]
                                                dataType:MPSDataTypeFloat16
                                                    name:nil];
            MPSGraphTensor *rt = [g placeholderWithShape:@[ @(M), @(D) ]
                                                dataType:MPSDataTypeFloat16
                                                    name:nil];
            MPSGraphTensor *wt = [g placeholderWithShape:@[ @(1), @(D) ]
                                                dataType:MPSDataTypeFloat16
                                                    name:nil];
            MPSGraphTensor *rf = [g
                additionWithPrimaryTensor:[g castTensor:xt
                                                 toType:MPSDataTypeFloat32
                                                   name:nil]
                          secondaryTensor:[g castTensor:rt
                                                 toType:MPSDataTypeFloat32
                                                   name:nil]
                                     name:nil];
            MPSGraphTensor *rh = [g castTensor:rf
                                        toType:MPSDataTypeFloat16
                                          name:nil];
            MPSGraphTensor *wf = [g castTensor:wt
                                        toType:MPSDataTypeFloat32
                                          name:nil];
            MPSGraphTensor *mn = [g meanOfTensor:[g squareWithTensor:rf name:nil]
                                            axes:@[ @(-1) ]
                                            name:nil];
            MPSGraphTensor *yf = nil;
            if (gi == 0) {
                MPSGraphTensor *ep =
                    [g constantWithScalar:st->eps dataType:MPSDataTypeFloat32];
                MPSGraphTensor *rs = [g
                    reciprocalSquareRootWithTensor:
                        [g additionWithPrimaryTensor:mn
                                     secondaryTensor:ep
                                                name:nil]
                                              name:nil];
                yf = [g multiplicationWithPrimaryTensor:
                            [g multiplicationWithPrimaryTensor:rf
                                               secondaryTensor:rs
                                                          name:nil]
                                        secondaryTensor:wf
                                                   name:nil];
            } else {
                MPSGraphTensor *z =
                    [g constantWithScalar:0.0
                                    shape:@[ @(M), @(1) ]
                                 dataType:MPSDataTypeFloat32];
                yf = [g normalizationWithTensor:rf
                                     meanTensor:z
                                 varianceTensor:mn
                                    gammaTensor:wf
                                     betaTensor:nil
                                        epsilon:st->eps
                                           name:nil];
            }
            MPSGraphTensor *yh = [g castTensor:yf
                                        toType:MPSDataTypeFloat16
                                          name:nil];
            st->graph[gi] = g;
            st->feeds[gi] = @{
                xt : [[MPSGraphTensorData alloc]
                    initWithMTLBuffer:st->x[VS_BASE]
                                shape:@[ @(M), @(D) ]
                             dataType:MPSDataTypeFloat16],
                rt : [[MPSGraphTensorData alloc]
                    initWithMTLBuffer:st->aux[VS_BASE]
                                shape:@[ @(M), @(D) ]
                             dataType:MPSDataTypeFloat16],
                wt : [[MPSGraphTensorData alloc]
                    initWithMTLBuffer:st->w[VS_BASE]
                                shape:@[ @(1), @(D) ]
                             dataType:MPSDataTypeFloat16],
            };
            st->results[gi] = @{
                rh : [[MPSGraphTensorData alloc]
                    initWithMTLBuffer:st->res_out[VS_BASE]
                                shape:@[ @(M), @(D) ]
                             dataType:MPSDataTypeFloat16],
                yh : [[MPSGraphTensorData alloc]
                    initWithMTLBuffer:st->out[VS_BASE]
                                shape:@[ @(M), @(D) ]
                             dataType:MPSDataTypeFloat16],
            };
        }
    } else if (st->kind == MLOPS_VS_GPU_SOFTMAX) {
        MPSGraph *g = [MPSGraph new];
        MPSGraphTensor *xt = [g placeholderWithShape:@[ @(M), @(D) ]
                                            dataType:MPSDataTypeFloat16
                                                name:nil];
        MPSGraphTensor *yt = [g softMaxWithTensor:xt axis:-1 name:nil];
        st->graph[0] = g;
        st->feeds[0] = @{
            xt : [[MPSGraphTensorData alloc]
                initWithMTLBuffer:st->x[VS_BASE]
                            shape:@[ @(M), @(D) ]
                         dataType:MPSDataTypeFloat16],
        };
        st->results[0] = @{
            yt : [[MPSGraphTensorData alloc]
                initWithMTLBuffer:st->out[VS_BASE]
                            shape:@[ @(M), @(D) ]
                         dataType:MPSDataTypeFloat16],
        };
        st->cand_names[0] = "mpsgraph.L1";
        st->cand_names[1] = "mpsgraph.L0";
        st->cand_count = 2;
        if ((D & 1u) == 0u) {
            MPSMatrixDescriptor *desc =
                [MPSMatrixDescriptor matrixDescriptorWithRows:M
                                                      columns:D
                                                     rowBytes:(size_t)D * 2u
                                                     dataType:MPSDataTypeFloat16];
            st->mps_in = [[MPSMatrix alloc] initWithBuffer:st->x[VS_BASE]
                                                descriptor:desc];
            st->mps_out = [[MPSMatrix alloc] initWithBuffer:st->out[VS_BASE]
                                                 descriptor:desc];
            st->mps_sm = [[MPSMatrixSoftMax alloc] initWithDevice:mlops_device];
            st->cand_names[2] = "mps.softmax";
            st->cand_count = 3;
        }
    } else if (st->kind == MLOPS_VS_GPU_ROPE) {
        const uint32_t H = st->heads, S = st->seq_len, hd = D / 2u;
        st->cand_count = 4;
        st->cand_names[0] = "mpsgraph.L1";
        st->cand_names[1] = "mpsgraph.L0";
        st->cand_names[2] = "mpsgraph.rot.L1";
        st->cand_names[3] = "mpsgraph.rot.L0";
        for (int gi = 0; gi < 2; gi++) {
            MPSGraph *g = [MPSGraph new];
            MPSGraphTensor *xt = [g placeholderWithShape:@[ @(H), @(S), @(D) ]
                                                dataType:MPSDataTypeFloat16
                                                    name:nil];
            NSArray *cs_shape =
                gi == 0 ? @[ @(1), @(S), @(hd) ] : @[ @(1), @(S), @(D) ];
            MPSGraphTensor *ct = [g placeholderWithShape:cs_shape
                                                dataType:MPSDataTypeFloat16
                                                    name:nil];
            MPSGraphTensor *st_t = [g placeholderWithShape:cs_shape
                                                  dataType:MPSDataTypeFloat16
                                                      name:nil];
            MPSGraphTensor *x1 =
                [g sliceTensor:xt dimension:2 start:0 length:hd name:nil];
            MPSGraphTensor *x2 =
                [g sliceTensor:xt dimension:2 start:hd length:hd name:nil];
            MPSGraphTensor *yt = nil;
            if (gi == 0) {
                MPSGraphTensor *y1 = [g
                    subtractionWithPrimaryTensor:
                        [g multiplicationWithPrimaryTensor:x1
                                           secondaryTensor:ct
                                                      name:nil]
                                 secondaryTensor:
                                     [g multiplicationWithPrimaryTensor:x2
                                                        secondaryTensor:st_t
                                                                   name:nil]
                                            name:nil];
                MPSGraphTensor *y2 = [g
                    additionWithPrimaryTensor:
                        [g multiplicationWithPrimaryTensor:x2
                                           secondaryTensor:ct
                                                      name:nil]
                              secondaryTensor:
                                  [g multiplicationWithPrimaryTensor:x1
                                                     secondaryTensor:st_t
                                                                name:nil]
                                         name:nil];
                yt = [g concatTensors:@[ y1, y2 ] dimension:2 name:nil];
            } else {
                MPSGraphTensor *rot =
                    [g concatTensors:@[ [g negativeWithTensor:x2 name:nil], x1 ]
                           dimension:2
                                name:nil];
                yt = [g
                    additionWithPrimaryTensor:
                        [g multiplicationWithPrimaryTensor:xt
                                           secondaryTensor:ct
                                                      name:nil]
                              secondaryTensor:
                                  [g multiplicationWithPrimaryTensor:rot
                                                     secondaryTensor:st_t
                                                                name:nil]
                                         name:nil];
            }
            st->graph[gi] = g;
            st->feeds[gi] = @{
                xt : [[MPSGraphTensorData alloc]
                    initWithMTLBuffer:st->x[VS_BASE]
                                shape:@[ @(H), @(S), @(D) ]
                             dataType:MPSDataTypeFloat16],
                ct : [[MPSGraphTensorData alloc]
                    initWithMTLBuffer:gi == 0 ? st->cos_f16 : st->cos_f16_full
                                shape:cs_shape
                             dataType:MPSDataTypeFloat16],
                st_t : [[MPSGraphTensorData alloc]
                    initWithMTLBuffer:gi == 0 ? st->sin_f16 : st->sin_f16_full
                                shape:cs_shape
                             dataType:MPSDataTypeFloat16],
            };
            st->results[gi] = @{
                yt : [[MPSGraphTensorData alloc]
                    initWithMTLBuffer:st->out[VS_BASE]
                                shape:@[ @(H), @(S), @(D) ]
                             dataType:MPSDataTypeFloat16],
            };
        }
    } else if (st->kind == MLOPS_VS_GPU_SWIGLU) {
        st->cand_count = 4;
        st->cand_names[0] = "mpsgraph.f32.L1";
        st->cand_names[1] = "mpsgraph.f32.L0";
        st->cand_names[2] = "mpsgraph.f16.L1";
        st->cand_names[3] = "mpsgraph.f16.L0";
        for (int gi = 0; gi < 2; gi++) {
            MPSGraph *g = [MPSGraph new];
            MPSGraphTensor *gt = [g placeholderWithShape:@[ @(M), @(D) ]
                                                dataType:MPSDataTypeFloat16
                                                    name:nil];
            MPSGraphTensor *ut = [g placeholderWithShape:@[ @(M), @(D) ]
                                                dataType:MPSDataTypeFloat16
                                                    name:nil];
            MPSGraphTensor *yt = nil;
            if (gi == 0) {
                MPSGraphTensor *gf = [g castTensor:gt
                                            toType:MPSDataTypeFloat32
                                              name:nil];
                MPSGraphTensor *uf = [g castTensor:ut
                                            toType:MPSDataTypeFloat32
                                              name:nil];
                MPSGraphTensor *silu = [g
                    multiplicationWithPrimaryTensor:gf
                                    secondaryTensor:[g sigmoidWithTensor:gf
                                                                    name:nil]
                                               name:nil];
                yt = [g castTensor:[g multiplicationWithPrimaryTensor:silu
                                                      secondaryTensor:uf
                                                                 name:nil]
                            toType:MPSDataTypeFloat16
                              name:nil];
            } else {
                MPSGraphTensor *silu = [g
                    multiplicationWithPrimaryTensor:gt
                                    secondaryTensor:[g sigmoidWithTensor:gt
                                                                    name:nil]
                                               name:nil];
                yt = [g multiplicationWithPrimaryTensor:silu
                                        secondaryTensor:ut
                                                   name:nil];
            }
            st->graph[gi] = g;
            st->feeds[gi] = @{
                gt : [[MPSGraphTensorData alloc]
                    initWithMTLBuffer:st->x[VS_BASE]
                                shape:@[ @(M), @(D) ]
                             dataType:MPSDataTypeFloat16],
                ut : [[MPSGraphTensorData alloc]
                    initWithMTLBuffer:st->aux[VS_BASE]
                                shape:@[ @(M), @(D) ]
                             dataType:MPSDataTypeFloat16],
            };
            st->results[gi] = @{
                yt : [[MPSGraphTensorData alloc]
                    initWithMTLBuffer:st->out[VS_BASE]
                                shape:@[ @(M), @(D) ]
                             dataType:MPSDataTypeFloat16],
            };
        }
    }
}

bm_status vs_mlops_prepare(const vs_request *request, vs_pair *pair,
                           char *message, size_t message_size)
{
    if (request == NULL || pair == NULL) {
        return BM_ERR_ARG;
    }
    mlops_vs_kind kind;
    int is_gpu = 1;
    int want_dims = 2;
    if (strcmp(request->name, "gpu.rmsnorm.f16") == 0) {
        kind = MLOPS_VS_GPU_RMSNORM;
    } else if (strcmp(request->name, "gpu.res_rmsnorm.f16") == 0) {
        kind = MLOPS_VS_GPU_RES_RMSNORM;
    } else if (strcmp(request->name, "gpu.softmax.f16") == 0) {
        kind = MLOPS_VS_GPU_SOFTMAX;
    } else if (strcmp(request->name, "gpu.rope.f16") == 0) {
        kind = MLOPS_VS_GPU_ROPE;
        want_dims = 3;
    } else if (strcmp(request->name, "gpu.swiglu.f16") == 0) {
        kind = MLOPS_VS_GPU_SWIGLU;
    } else if (strcmp(request->name, "cpu.rmsnorm.f32") == 0) {
        kind = MLOPS_VS_CPU_RMSNORM;
        is_gpu = 0;
    } else if (strcmp(request->name, "cpu.softmax.f32") == 0) {
        kind = MLOPS_VS_CPU_SOFTMAX;
        is_gpu = 0;
    } else {
        snprintf(message, message_size, "unknown mlops case '%s'",
                 request->name);
        return BM_ERR_ARG;
    }

    if (request->dim_count != want_dims) {
        snprintf(message, message_size, "%s takes a size of %s", request->name,
                 want_dims == 3 ? "HxSxD" : "MxD");
        return BM_ERR_ARG;
    }

    uint32_t rows = 0u, dim = 0u, heads = 0u, seq_len = 0u;
    if (want_dims == 3) {
        if (request->dims[0] == 0u || request->dims[1] == 0u ||
            request->dims[2] == 0u || (request->dims[2] & 1u) != 0u ||
            request->dims[0] > (1u << 20) || request->dims[1] > (1u << 20) ||
            request->dims[2] > (1u << 16)) {
            snprintf(message, message_size,
                     "%s: invalid HxSxD dims (D must be even)", request->name);
            return BM_ERR_ARG;
        }
        heads = (uint32_t)request->dims[0];
        seq_len = (uint32_t)request->dims[1];
        dim = (uint32_t)request->dims[2];
        if ((uint64_t)heads * seq_len > (1ull << 26)) {
            snprintf(message, message_size, "%s: H*S too large", request->name);
            return BM_ERR_ARG;
        }
        rows = heads * seq_len;
    } else {
        if (request->dims[0] == 0u || request->dims[1] == 0u ||
            request->dims[0] > (1u << 24) || request->dims[1] > (1u << 24)) {
            snprintf(message, message_size, "%s: invalid MxD dims",
                     request->name);
            return BM_ERR_ARG;
        }
        rows = (uint32_t)request->dims[0];
        dim = (uint32_t)request->dims[1];
    }

    pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
    if (is_gpu) {
        bm_status status = open_metal(message, message_size);
        if (status != BM_OK) {
            return status;
        }
    }

    mlops_vs_state *st = calloc(1, sizeof *st);
    if (st == NULL) {
        snprintf(message, message_size, "%s: out of memory", request->name);
        return BM_ERR_MEMORY;
    }
    st->kind = kind;
    st->is_gpu = is_gpu;
    st->rows = rows;
    st->dim = dim;
    st->heads = heads;
    st->seq_len = seq_len;
    st->eps = 1e-5f;
    st->corrupt = request->corrupt;
    st->tick_ns = 1e9 / (double)bm_cpu_counter_hz();

    const size_t elems = (size_t)rows * dim;
    bm_status status = BM_OK;

    if (is_gpu) {
        const size_t mat_bytes = elems * 2u;
        const size_t w_bytes = (size_t)dim * 2u;
        for (int side = 0; side < 2; side++) {
            st->x[side] = new_shared(mat_bytes);
            st->out[side] = new_shared(mat_bytes);
            if (!st->x[side] || !st->out[side]) {
                mlops_release(st);
                snprintf(message, message_size, "%s: cannot allocate buffers",
                         request->name);
                return BM_ERR_MEMORY;
            }
            if (kind == MLOPS_VS_GPU_RMSNORM ||
                kind == MLOPS_VS_GPU_RES_RMSNORM) {
                st->w[side] = new_shared(w_bytes);
                if (!st->w[side]) {
                    mlops_release(st);
                    return BM_ERR_MEMORY;
                }
            }
            if (kind == MLOPS_VS_GPU_RES_RMSNORM ||
                kind == MLOPS_VS_GPU_SWIGLU) {
                st->aux[side] = new_shared(mat_bytes);
                if (!st->aux[side]) {
                    mlops_release(st);
                    return BM_ERR_MEMORY;
                }
            }
            if (kind == MLOPS_VS_GPU_RES_RMSNORM) {
                st->res_out[side] = new_shared(mat_bytes);
                if (!st->res_out[side]) {
                    mlops_release(st);
                    return BM_ERR_MEMORY;
                }
            }
        }
        float scale = (kind == MLOPS_VS_GPU_SOFTMAX) ? 4.0f
                      : (kind == MLOPS_VS_GPU_SWIGLU ? 3.0f : 2.0f);
        fill_f16(st->x[VS_OURS].contents, elems, 0x6801u ^ rows ^ dim, scale);
        memcpy(st->x[VS_BASE].contents, st->x[VS_OURS].contents, mat_bytes);
        if (st->aux[VS_OURS] != nil) {
            fill_f16(st->aux[VS_OURS].contents, elems, 0x6802u ^ rows ^ dim,
                     1.5f);
            memcpy(st->aux[VS_BASE].contents, st->aux[VS_OURS].contents,
                   mat_bytes);
        }
        if (st->w[VS_OURS] != nil) {
            fill_f16(st->w[VS_OURS].contents, dim, 0x6803u ^ dim, 1.25f);
            memcpy(st->w[VS_BASE].contents, st->w[VS_OURS].contents, w_bytes);
        }
        if (kind == MLOPS_VS_GPU_ROPE) {
            uint32_t hd = dim / 2u;
            size_t tbl_elems = (size_t)seq_len * hd;
            st->cos_f32 = new_shared(tbl_elems * 4u);
            st->sin_f32 = new_shared(tbl_elems * 4u);
            st->cos_f16 = new_shared(tbl_elems * 2u);
            st->sin_f16 = new_shared(tbl_elems * 2u);
            st->cos_f16_full = new_shared((size_t)seq_len * dim * 2u);
            st->sin_f16_full = new_shared((size_t)seq_len * dim * 2u);
            if (!st->cos_f32 || !st->sin_f32 || !st->cos_f16 || !st->sin_f16 ||
                !st->cos_f16_full || !st->sin_f16_full) {
                mlops_release(st);
                return BM_ERR_MEMORY;
            }
            float *cf32 = st->cos_f32.contents, *sf32 = st->sin_f32.contents;
            uint16_t *cf16 = st->cos_f16.contents, *sf16 = st->sin_f16.contents;
            uint16_t *cff = st->cos_f16_full.contents,
                     *sff = st->sin_f16_full.contents;
            for (uint32_t s = 0; s < seq_len; s++) {
                for (uint32_t j = 0; j < hd; j++) {
                    double ang =
                        (double)s * pow(10000.0, -2.0 * j / (double)dim);
                    float cv = (float)cos(ang);
                    float sv = (float)sin(ang);
                    cf32[(size_t)s * hd + j] = cv;
                    sf32[(size_t)s * hd + j] = sv;
                    uint16_t c16 = f32_to_f16(cv);
                    uint16_t s16 = f32_to_f16(sv);
                    cf16[(size_t)s * hd + j] = c16;
                    sf16[(size_t)s * hd + j] = s16;
                    cff[(size_t)s * dim + j] = c16;
                    cff[(size_t)s * dim + hd + j] = c16;
                    sff[(size_t)s * dim + j] = s16;
                    sff[(size_t)s * dim + hd + j] = s16;
                }
            }
        }

        status = bm_gpu_mlops_create((__bridge void *)mlops_device,
                                     (__bridge void *)mlops_queue, &st->gpu);
        if (status == BM_OK) {
            status = bm_gpu_mlops_prepare(st->gpu, BM_MLOPS_F16);
        }
        if (status != BM_OK) {
            mlops_release(st);
            snprintf(message, message_size, "%s: GPU mlops prepare failed: %s",
                     request->name, bm_status_str(status));
            return status;
        }

        build_apple_gpu_graphs(st);

        // Race all valid Apple GPU candidates and pick the fastest passing one.
        int best = 0;
        int have_best = 0;
        double best_ns = INFINITY;
        double best_gpu_ns = 0.0;
        size_t used = 0u;
        pair->trials[0] = '\0';
        for (int ci = 0; ci < st->cand_count; ci++) {
            memset(st->out[VS_BASE].contents, 0, mat_bytes);
            if (st->res_out[VS_BASE] != nil) {
                memset(st->res_out[VS_BASE].contents, 0, mat_bytes);
            }
            status = run_base_gpu_once(st, ci, 0, NULL);
            if (status != BM_OK) {
                mlops_release(st);
                snprintf(message, message_size, "%s: %s failed: %s",
                         request->name, st->cand_names[ci],
                         bm_status_str(status));
                return status;
            }
            int cpass = 0;
            char ctxt[sizeof pair->check[0]];
            check_output(st, VS_BASE, &cpass, ctxt, sizeof ctxt);
            double wns = INFINITY, gns = 0.0;
            if (cpass) {
                status = trial_gpu_base(st, ci, 0, &wns, &gns);
                if (status != BM_OK) {
                    mlops_release(st);
                    return status;
                }
            }
            if (used < sizeof pair->trials) {
                used += (size_t)snprintf(pair->trials + used,
                                         sizeof pair->trials - used,
                                         "%s%s=%.4g", ci == 0 ? "" : " ",
                                         st->cand_names[ci], wns);
            }
            if (!have_best || wns < best_ns) {
                best = ci;
                have_best = 1;
                best_ns = wns;
                best_gpu_ns = gns;
            }
        }
        st->base_idx = best;
        st->base_gpu_ns = best_gpu_ns;
        // Also trial MTLSharedEvent spin-wait on the winning Apple candidate so
        // Apple gets the exact same low-latency wait option as our side.
        double base_ev_ns = INFINITY;
        status = trial_gpu_base(st, best, 1, &base_ev_ns, NULL);
        if (status != BM_OK) {
            mlops_release(st);
            snprintf(message, message_size, "%s: %s event trial failed: %s",
                     request->name, st->cand_names[best],
                     bm_status_str(status));
            return status;
        }
        if (used < sizeof pair->trials) {
            used += (size_t)snprintf(pair->trials + used,
                                     sizeof pair->trials - used, " %s.ev=%.4g",
                                     st->cand_names[best], base_ev_ns);
        }
        st->base_use_event = (base_ev_ns < best_ns) ? 1 : 0;
        memset(st->out[VS_BASE].contents, 0, mat_bytes);
        if (st->res_out[VS_BASE] != nil) {
            memset(st->res_out[VS_BASE].contents, 0, mat_bytes);
        }
        status = run_base_gpu_once(st, best, st->base_use_event, NULL);
        if (status != BM_OK) {
            mlops_release(st);
            return status;
        }
        check_output(st, VS_BASE, &pair->check_pass[VS_BASE],
                     pair->check[VS_BASE], sizeof pair->check[VS_BASE]);

        // Trial ours wait vs shared event and record pure GPU timestamp.
        double w_wait = INFINITY, w_ev = INFINITY;
        status = trial_gpu_ours(st, 0, &w_wait, &st->ours_gpu_ns);
        if (status == BM_OK) {
            status = trial_gpu_ours(st, 1, &w_ev, NULL);
        }
        if (status != BM_OK) {
            mlops_release(st);
            snprintf(message, message_size, "%s: ours trial failed: %s",
                     request->name, bm_status_str(status));
            return status;
        }
        st->ours_use_event = (w_ev < w_wait) ? 1 : 0;
        memset(st->out[VS_OURS].contents, 0, mat_bytes);
        if (st->res_out[VS_OURS] != nil) {
            memset(st->res_out[VS_OURS].contents, 0, mat_bytes);
        }
        status = run_ours_gpu_once(st, st->ours_use_event, NULL);
        if (status != BM_OK) {
            mlops_release(st);
            return status;
        }
        check_output(st, VS_OURS, &pair->check_pass[VS_OURS],
                     pair->check[VS_OURS], sizeof pair->check[VS_OURS]);

        if (st->corrupt == VS_OURS || st->corrupt == VS_BASE) {
            int side = st->corrupt;
            ((uint16_t *)st->out[side].contents)[0] = 0x7e00u;
            if (st->res_out[side] != nil) {
                ((uint16_t *)st->res_out[side].contents)[0] = 0x7e00u;
            }
            check_output(st, side, &pair->check_pass[side], pair->check[side],
                         sizeof pair->check[side]);
        }

        if (kind == MLOPS_VS_GPU_RMSNORM) {
            pair->bytes = (double)(2u * mat_bytes + w_bytes);
            pair->flops = 4.0 * (double)elems;
        } else if (kind == MLOPS_VS_GPU_RES_RMSNORM) {
            pair->bytes = (double)(4u * mat_bytes + w_bytes);
            pair->flops = 5.0 * (double)elems;
        } else if (kind == MLOPS_VS_GPU_SOFTMAX) {
            pair->bytes = (double)(2u * mat_bytes);
            pair->flops = 5.0 * (double)elems;
        } else if (kind == MLOPS_VS_GPU_ROPE) {
            pair->bytes =
                (double)(2u * mat_bytes + 2u * (size_t)seq_len * (dim / 2u) * 4u);
            pair->flops = 3.0 * (double)elems;
        } else {
            pair->bytes = (double)(3u * mat_bytes);
            pair->flops = 4.0 * (double)elems;
        }
        st->calls = 1u;
        pair->calls = 1u;
    } else {
        for (int side = 0; side < 2; side++) {
            st->cx[side] = malloc(elems * sizeof(float));
            st->cout[side] = malloc(elems * sizeof(float));
            if (!st->cx[side] || !st->cout[side]) {
                mlops_release(st);
                return BM_ERR_MEMORY;
            }
            if (kind == MLOPS_VS_CPU_RMSNORM) {
                st->cw[side] = malloc((size_t)dim * sizeof(float));
                if (!st->cw[side]) {
                    mlops_release(st);
                    return BM_ERR_MEMORY;
                }
            }
        }
        fill_f32(st->cx[VS_OURS], elems, 0x6811u ^ rows ^ dim,
                 kind == MLOPS_VS_CPU_SOFTMAX ? 4.0f : 2.0f);
        memcpy(st->cx[VS_BASE], st->cx[VS_OURS], elems * sizeof(float));
        if (st->cw[VS_OURS] != NULL) {
            fill_f32(st->cw[VS_OURS], dim, 0x6812u ^ dim, 1.25f);
            memcpy(st->cw[VS_BASE], st->cw[VS_OURS], (size_t)dim * sizeof(float));
        }

        double per_sample = 65536.0 / (double)elems;
        st->calls = per_sample > 1.0 ? (uint32_t)per_sample : 1u;
        pair->calls = st->calls;

        if (kind == MLOPS_VS_CPU_RMSNORM) {
            st->cand_count = 2;
            st->cand_names[0] = "vDSP_svesq+vDSP";
            st->cand_names[1] = "cblas_sdot+vDSP";
            pair->bytes = (double)(2u * elems + dim) * 4.0;
            pair->flops = 4.0 * (double)elems;
        } else {
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
            BNNSLayerParametersActivation act = {
                .i_desc = {.layout = BNNSDataLayoutVector,
                           .size = {dim},
                           .stride = {1},
                           .data_type = BNNSDataTypeFloat32},
                .o_desc = {.layout = BNNSDataLayoutVector,
                           .size = {dim},
                           .stride = {1},
                           .data_type = BNNSDataTypeFloat32},
                .activation = {.function = BNNSActivationFunctionSoftmax},
            };
            st->bnns_sm = BNNSFilterCreateLayerActivation(&act, NULL);
#pragma clang diagnostic pop
            st->cand_count = 2;
            st->cand_names[0] = "bnns.softmax";
            st->cand_names[1] = "vDSP+vvexpf";
            pair->bytes = (double)(2u * elems) * 4.0;
            pair->flops = 5.0 * (double)elems;
        }

        memset(st->cout[VS_OURS], 0xFF, elems * sizeof(float));
        status = run_cpu_once(st, VS_OURS, 0);
        if (status != BM_OK) {
            mlops_release(st);
            return status;
        }
        check_output(st, VS_OURS, &pair->check_pass[VS_OURS],
                     pair->check[VS_OURS], sizeof pair->check[VS_OURS]);

        int best = 0;
        int have_best = 0;
        double best_ns = INFINITY;
        size_t used = 0u;
        pair->trials[0] = '\0';
        for (int ci = 0; ci < st->cand_count; ci++) {
            memset(st->cout[VS_BASE], 0xFF, elems * sizeof(float));
            status = run_cpu_once(st, VS_BASE, ci);
            int cpass = 0;
            char ctxt[sizeof pair->check[0]];
            if (status == BM_OK) {
                check_output(st, VS_BASE, &cpass, ctxt, sizeof ctxt);
            }
            double ns = INFINITY;
            if (status == BM_OK && cpass) {
                status = trial_cpu_base(st, ci, &ns);
                if (status != BM_OK) {
                    mlops_release(st);
                    return status;
                }
            }
            if (used < sizeof pair->trials) {
                used += (size_t)snprintf(pair->trials + used,
                                         sizeof pair->trials - used,
                                         "%s%s=%.4g", ci == 0 ? "" : " ",
                                         st->cand_names[ci], ns);
            }
            if (!have_best || ns < best_ns) {
                best = ci;
                have_best = 1;
                best_ns = ns;
            }
        }
        st->base_idx = best;
        memset(st->cout[VS_BASE], 0xFF, elems * sizeof(float));
        status = run_cpu_once(st, VS_BASE, best);
        if (status != BM_OK) {
            mlops_release(st);
            return status;
        }
        check_output(st, VS_BASE, &pair->check_pass[VS_BASE],
                     pair->check[VS_BASE], sizeof pair->check[VS_BASE]);

        if (st->corrupt == VS_OURS || st->corrupt == VS_BASE) {
            int side = st->corrupt;
            st->cout[side][0] = NAN;
            check_output(st, side, &pair->check_pass[side], pair->check[side],
                         sizeof pair->check[side]);
        }
    }

    pair->state = st;
    pair->sample = mlops_sample;
    pair->release = mlops_release;
    snprintf(pair->base_call, sizeof pair->base_call, "%s%s",
             st->cand_names[st->base_idx],
             (st->is_gpu && st->base_use_event) ? ".ev" : "");
    return BM_OK;
}
