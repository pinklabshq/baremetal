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

#include <baremetal/bitnet.h>
#include <baremetal/sme.h>
#include <baremetal/status.h>
#include <baremetal/timing.h>

#define BITNET_CHECKS 256
#define BITNET_EXACT_SIDE 2048u
#define BITNET_TRIAL_SAMPLES 5
#define BITNET_TRIAL_WARM_NS 15000000ull
#define BITNET_SPIN_TIMEOUT_NS 10000000000ull
#define BITNET_MAX_APPLE_BYTES (2ull << 30)

typedef enum bitnet_vs_kind {
    BITNET_VS_GPU = 0,
    BITNET_VS_SME_A8 = 1,
    BITNET_VS_SME_A4 = 2,
    BITNET_VS_HETERO_A8 = 3,
    BITNET_VS_HETERO_A4 = 4,
} bitnet_vs_kind;

typedef enum bitnet_base_id {
    BITNET_BASE_CBLAS = 0,
    BITNET_BASE_MPS_F16 = 1,
    BITNET_BASE_MPS_F16_EV = 2,
    BITNET_BASE_MPS_I8 = 3,
    BITNET_BASE_MPS_I8_EV = 4,
    BITNET_BASE_MPSG_L1 = 5,
    BITNET_BASE_MPSG_L1_EV = 6,
    BITNET_BASE_MPSG_L0 = 7,
    BITNET_BASE_MPSG_L0_EV = 8,
    BITNET_BASE_COUNT = 9,
} bitnet_base_id;

static const char *const bitnet_base_names[BITNET_BASE_COUNT] = {
    "cblas",      "mps.f16",    "mps.f16.ev", "mps.i8",     "mps.i8.ev",
    "mpsg.l1",    "mpsg.l1.ev", "mpsg.l0",    "mpsg.l0.ev",
};

static id<MTLDevice> bitnet_device;
static id<MTLCommandQueue> bitnet_queue;
static id<MTLSharedEvent> bitnet_event;
static uint64_t bitnet_signals;

typedef struct bitnet_vs_state {
    bitnet_vs_kind kind;
    int is_a4;
    uint32_t m;
    uint32_t n;
    uint32_t k;
    size_t kw;
    int corrupt;
    bitnet_base_id base;
    int ours_use_event;
    double ours_gpu_ns;
    double base_gpu_ns;

    // Ours buffers (Metal shared buffers so GPU, CPU, and hetero all read
    // directly with zero copies).
    id<MTLBuffer> ours_a;
    id<MTLBuffer> ours_wp;
    id<MTLBuffer> ours_wn;
    id<MTLBuffer> ours_c;
    int32_t *ours_wsum;
    bm_gpu_bitnet *gpu;
    bm_bitnet_hetero *hetero;

    // Apple candidate 1: Accelerate cblas_sgemm (float32).
    float *cblas_a;
    float *cblas_w;
    float *cblas_c;

    // Apple candidate 2: MPSMatrixMultiplication FP16 -> Float32.
    NSUInteger f16_ra, f16_rw, f16_rc;
    id<MTLBuffer> f16_a, f16_w, f16_c;
    MPSMatrix *f16_ma, *f16_mw, *f16_mc;
    MPSMatrixMultiplication *f16_mm;

    // Apple candidate 3: MPSMatrixMultiplication Int8 -> Float32.
    NSUInteger i8_ra, i8_rw, i8_rc;
    id<MTLBuffer> i8_a, i8_w, i8_c;
    MPSMatrix *i8_ma, *i8_mw, *i8_mc;
    MPSMatrixMultiplication *i8_mm;

    // Apple candidate 4: MPSGraph dequantizeTensor(UInt4 -> Float32) + matmul.
    id<MTLBuffer> g_a, g_w, g_sc, g_zp, g_c;
    MPSGraph *g_graph;
    NSDictionary *g_feeds;
    NSDictionary *g_results;
    MPSGraphExecutionDescriptor *g_exec_l0;
} bitnet_vs_state;

static bm_status open_metal(char *message, size_t message_size)
{
    if (bitnet_device != nil) {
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
                 "Metal refused the command queue or shared event");
        return BM_ERR_METAL;
    }
    bitnet_device = dev;
    bitnet_queue = q;
    bitnet_event = ev;
    return BM_OK;
}

static void *alloc_page_aligned(size_t bytes)
{
    void *ptr = NULL;
    size_t sz = bytes > 0 ? ((bytes + 4095u) & ~(size_t)4095u) : 4096u;
    if (posix_memalign(&ptr, 4096u, sz) != 0) {
        return NULL;
    }
    return ptr;
}

static id<MTLBuffer> new_shared(size_t bytes)
{
    return [bitnet_device newBufferWithLength:bytes > 0 ? bytes : 16u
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

static void free_cblas(bitnet_vs_state *st)
{
    free(st->cblas_a);
    free(st->cblas_w);
    free(st->cblas_c);
    st->cblas_a = NULL;
    st->cblas_w = NULL;
    st->cblas_c = NULL;
}

static void free_mps_f16(bitnet_vs_state *st)
{
    st->f16_mm = nil;
    st->f16_ma = nil;
    st->f16_mw = nil;
    st->f16_mc = nil;
    st->f16_a = nil;
    st->f16_w = nil;
    st->f16_c = nil;
}

static void free_mps_i8(bitnet_vs_state *st)
{
    st->i8_mm = nil;
    st->i8_ma = nil;
    st->i8_mw = nil;
    st->i8_mc = nil;
    st->i8_a = nil;
    st->i8_w = nil;
    st->i8_c = nil;
}

static void free_mpsgraph(bitnet_vs_state *st)
{
    st->g_exec_l0 = nil;
    st->g_results = nil;
    st->g_feeds = nil;
    st->g_graph = nil;
    st->g_a = nil;
    st->g_w = nil;
    st->g_sc = nil;
    st->g_zp = nil;
    st->g_c = nil;
}

static void bitnet_vs_release(void *ctx)
{
    bitnet_vs_state *st = ctx;
    if (st == NULL) {
        return;
    }
    bm_gpu_bitnet_free(st->gpu);
    bm_bitnet_hetero_free(st->hetero);
    free(st->ours_wsum);
    st->ours_a = nil;
    st->ours_wp = nil;
    st->ours_wn = nil;
    st->ours_c = nil;
    free_cblas(st);
    free_mps_f16(st);
    free_mps_i8(st);
    free_mpsgraph(st);
    free(st);
}

static bm_status wait_cb(id<MTLCommandBuffer> cb, int use_event,
                         double *gpu_ns_out)
{
    if (use_event && gpu_ns_out == NULL) {
        const uint64_t val = ++bitnet_signals;
        [cb encodeSignalEvent:bitnet_event value:val];
        [cb commit];
        const uint64_t deadline = bm_cpu_now_ns() + BITNET_SPIN_TIMEOUT_NS;
        while (bitnet_event.signaledValue < val) {
            if (bm_cpu_now_ns() > deadline) {
                [bitnet_event waitUntilSignaledValue:val timeoutMS:1000];
                if (bitnet_event.signaledValue < val) {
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
        const CFTimeInterval s = cb.GPUStartTime;
        const CFTimeInterval e = cb.GPUEndTime;
        *gpu_ns_out = (e > s && s > 0.0) ? (e - s) * 1e9 : 0.0;
    }
    return BM_OK;
}

static bm_status run_ours_gpu_once(const bitnet_vs_state *st, int use_event,
                                   double *gpu_ns_out)
{
    @autoreleasepool {
        id<MTLCommandBuffer> cb = [bitnet_queue commandBuffer];
        if (cb == nil) {
            return BM_ERR_METAL;
        }
        bm_status status = bm_gpu_bitnet_encode(
            st->gpu, (__bridge void *)cb, st->m, st->n, st->k,
            (__bridge void *)st->ours_a, 0u, (__bridge void *)st->ours_wp, 0u,
            (__bridge void *)st->ours_wn, 0u, NULL, 0u, 1.0f,
            (__bridge void *)st->ours_c, 0u, 1);
        if (status != BM_OK) {
            return status;
        }
        return wait_cb(cb, use_event, gpu_ns_out);
    }
}

static bm_status run_ours_once(const bitnet_vs_state *st)
{
    switch (st->kind) {
    case BITNET_VS_GPU:
        return run_ours_gpu_once(st, st->ours_use_event, NULL);
    case BITNET_VS_SME_A8:
        return bm_sme_bitnet_w158a8_f32(
            st->m, st->n, st->k, st->ours_a.contents, st->k,
            st->ours_wp.contents, st->ours_wn.contents, (uint32_t)st->kw, NULL,
            1.0f, st->ours_c.contents, st->n, 0u);
    case BITNET_VS_SME_A4:
        return bm_sme_bitnet_w158a4_f32(
            st->m, st->n, st->k, st->ours_a.contents, st->k,
            st->ours_wp.contents, st->ours_wn.contents, (uint32_t)st->kw,
            st->ours_wsum, NULL, 1.0f, st->ours_c.contents, st->n, 0u);
    case BITNET_VS_HETERO_A8:
        return bm_bitnet_hetero_run(
            st->hetero, st->m, st->n, st->k, BM_BITNET_A8,
            (__bridge void *)st->ours_a, 0u, (__bridge void *)st->ours_wp, 0u,
            (__bridge void *)st->ours_wn, 0u, NULL, NULL, 0u, 1.0f,
            (__bridge void *)st->ours_c, 0u, 1, NULL);
    case BITNET_VS_HETERO_A4:
        return bm_bitnet_hetero_run(
            st->hetero, st->m, st->n, st->k, BM_BITNET_A4,
            (__bridge void *)st->ours_a, 0u, (__bridge void *)st->ours_wp, 0u,
            (__bridge void *)st->ours_wn, 0u, st->ours_wsum, NULL, 0u, 1.0f,
            (__bridge void *)st->ours_c, 0u, 1, NULL);
    }
    return BM_ERR_ARG;
}

static bm_status run_apple_base(const bitnet_vs_state *st, bitnet_base_id cand,
                                double *gpu_ns_out)
{
    if (cand == BITNET_BASE_CBLAS) {
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, (int)st->m,
                    (int)st->n, (int)st->k, 1.0f, st->cblas_a, (int)st->k,
                    st->cblas_w, (int)st->k, 0.0f, st->cblas_c, (int)st->n);
        if (gpu_ns_out != NULL) {
            *gpu_ns_out = 0.0;
        }
        return BM_OK;
    }
    @autoreleasepool {
        if (cand == BITNET_BASE_MPS_F16 || cand == BITNET_BASE_MPS_F16_EV) {
            id<MTLCommandBuffer> cb = [bitnet_queue commandBuffer];
            if (cb == nil) {
                return BM_ERR_METAL;
            }
            [st->f16_mm encodeToCommandBuffer:cb
                                   leftMatrix:st->f16_ma
                                  rightMatrix:st->f16_mw
                                 resultMatrix:st->f16_mc];
            return wait_cb(cb, cand == BITNET_BASE_MPS_F16_EV, gpu_ns_out);
        }
        if (cand == BITNET_BASE_MPS_I8 || cand == BITNET_BASE_MPS_I8_EV) {
            id<MTLCommandBuffer> cb = [bitnet_queue commandBuffer];
            if (cb == nil) {
                return BM_ERR_METAL;
            }
            [st->i8_mm encodeToCommandBuffer:cb
                                  leftMatrix:st->i8_ma
                                 rightMatrix:st->i8_mw
                                resultMatrix:st->i8_mc];
            return wait_cb(cb, cand == BITNET_BASE_MPS_I8_EV, gpu_ns_out);
        }
        id<MTLCommandBuffer> raw = [bitnet_queue commandBuffer];
        if (raw == nil) {
            return BM_ERR_METAL;
        }
        MPSCommandBuffer *mcb =
            [MPSCommandBuffer commandBufferWithCommandBuffer:raw];
        const int is_l0 =
            (cand == BITNET_BASE_MPSG_L0 || cand == BITNET_BASE_MPSG_L0_EV);
        const int use_ev =
            (cand == BITNET_BASE_MPSG_L1_EV || cand == BITNET_BASE_MPSG_L0_EV);
        [st->g_graph encodeToCommandBuffer:mcb
                                     feeds:st->g_feeds
                          targetOperations:nil
                         resultsDictionary:st->g_results
                       executionDescriptor:is_l0 ? st->g_exec_l0 : nil];
        return wait_cb(mcb, use_ev, gpu_ns_out);
    }
}

static bm_status bitnet_vs_sample(void *ctx, int side, uint32_t calls,
                                  uint64_t *ns)
{
    const bitnet_vs_state *st = ctx;
    const uint64_t begin = bm_cpu_now_ns();
    for (uint32_t i = 0; i < calls; i++) {
        const bm_status status = side == VS_OURS
                                     ? run_ours_once(st)
                                     : run_apple_base(st, st->base, NULL);
        if (status != BM_OK) {
            return status;
        }
    }
    *ns = bm_cpu_now_ns() - begin;
    return BM_OK;
}

static float exact_ternary_dot_f32(const bitnet_vs_state *st, uint64_t row,
                                   uint64_t col)
{
    const int8_t *arow = (const int8_t *)st->ours_a.contents + row * st->k;
    const uint32_t *wp =
        (const uint32_t *)st->ours_wp.contents + col * st->kw;
    const uint32_t *wn =
        (const uint32_t *)st->ours_wn.contents + col * st->kw;
    int64_t acc = 0;
    const size_t full_w = st->k / 32u;
    const uint32_t rem = st->k & 31u;
    for (size_t w = 0; w < full_w; w++) {
        const uint32_t pv = wp[w];
        const uint32_t nv = wn[w];
        const int8_t *ab = arow + w * 32u;
        for (uint32_t b = 0; b < 32u; b++) {
            acc += (int64_t)ab[b] *
                   ((int64_t)((pv >> b) & 1u) - (int64_t)((nv >> b) & 1u));
        }
    }
    if (rem != 0u) {
        const uint32_t mask = (1u << rem) - 1u;
        const uint32_t pv = wp[full_w] & mask;
        const uint32_t nv = wn[full_w] & mask;
        const int8_t *ab = arow + full_w * 32u;
        for (uint32_t b = 0; b < rem; b++) {
            acc += (int64_t)ab[b] *
                   ((int64_t)((pv >> b) & 1u) - (int64_t)((nv >> b) & 1u));
        }
    }
    return (float)(int32_t)acc;
}

static float base_f32_at(const bitnet_vs_state *st, bitnet_base_id cand,
                         uint64_t row, uint64_t col)
{
    if (cand == BITNET_BASE_CBLAS) {
        return st->cblas_c[row * st->n + col];
    }
    if (cand == BITNET_BASE_MPS_F16 || cand == BITNET_BASE_MPS_F16_EV) {
        const uint8_t *p = st->f16_c.contents;
        return ((const float *)(p + row * st->f16_rc))[col];
    }
    if (cand == BITNET_BASE_MPS_I8 || cand == BITNET_BASE_MPS_I8_EV) {
        const uint8_t *p = st->i8_c.contents;
        return ((const float *)(p + row * st->i8_rc))[col];
    }
    return ((const float *)st->g_c.contents)[row * st->n + col];
}

static void bitnet_set_corrupt(const bitnet_vs_state *st, int side, int restore,
                               float *saved)
{
    float *slot = NULL;
    if (side == VS_OURS) {
        slot = (float *)st->ours_c.contents;
    } else if (st->base == BITNET_BASE_CBLAS) {
        slot = st->cblas_c;
    } else if (st->base == BITNET_BASE_MPS_F16 ||
               st->base == BITNET_BASE_MPS_F16_EV) {
        slot = (float *)st->f16_c.contents;
    } else if (st->base == BITNET_BASE_MPS_I8 ||
               st->base == BITNET_BASE_MPS_I8_EV) {
        slot = (float *)st->i8_c.contents;
    } else {
        slot = (float *)st->g_c.contents;
    }
    if (!restore) {
        *saved = slot[0];
        slot[0] = NAN;
    } else {
        slot[0] = *saved;
    }
}

static uint64_t check_apple_candidate_entries(const bitnet_vs_state *st,
                                              bitnet_base_id cand)
{
    uint64_t index[BITNET_CHECKS];
    bm_apple_sample_indices(st->m, st->n, 0x71u, index, BITNET_CHECKS);
    uint64_t failed = 0;
    for (size_t e = 0; e < BITNET_CHECKS; e++) {
        const uint64_t row = index[e] / st->n;
        const uint64_t col = index[e] % st->n;
        const float want = exact_ternary_dot_f32(st, row, col);
        const float got = base_f32_at(st, cand, row, col);
        if (memcmp(&got, &want, sizeof(float)) != 0) {
            failed++;
        }
    }
    return failed;
}

static void check_entries(const bitnet_vs_state *st, int side, int *pass,
                          char *text, size_t size)
{
    uint64_t index[BITNET_CHECKS];
    bm_apple_sample_indices(st->m, st->n, 0x71u, index, BITNET_CHECKS);
    uint64_t failed = 0;
    if (side == VS_OURS) {
        const float *out = st->ours_c.contents;
        for (size_t e = 0; e < BITNET_CHECKS; e++) {
            const uint64_t row = index[e] / st->n;
            const uint64_t col = index[e] % st->n;
            const float want = exact_ternary_dot_f32(st, row, col);
            const float got = out[row * st->n + col];
            if (memcmp(&got, &want, sizeof(float)) != 0) {
                failed++;
            }
        }
    } else {
        failed = check_apple_candidate_entries(st, st->base);
    }
    *pass = failed == 0;
    const double gns = side == VS_BASE ? st->base_gpu_ns : st->ours_gpu_ns;
    if (gns > 0.0) {
        snprintf(text, size, "exact sampled=%d failed=%llu gpu_ns=%.1f",
                 BITNET_CHECKS, (unsigned long long)failed, gns);
    } else {
        snprintf(text, size, "exact sampled=%d failed=%llu", BITNET_CHECKS,
                 (unsigned long long)failed);
    }
}

static void prove_check_fails(const bitnet_vs_state *st, int side, int *pass,
                              char *text, size_t size)
{
    float saved = 0.0f;
    bitnet_set_corrupt(st, side, 0, &saved);
    int corrupted_pass = 0;
    char tmp[160];
    check_entries(st, side, &corrupted_pass, tmp, sizeof tmp);
    bitnet_set_corrupt(st, side, 1, &saved);
    if (corrupted_pass) {
        *pass = 0;
        snprintf(text, size, "check accepted corrupted entry (0, 0)");
    }
}

static int cmp_double(const void *a, const void *b)
{
    const double x = *(const double *)a;
    const double y = *(const double *)b;
    return (x > y) - (x < y);
}

static bm_status trial_apple_candidate(const bitnet_vs_state *st,
                                       bitnet_base_id cand, double *wall_ns_out,
                                       double *gpu_ns_out)
{
    uint64_t warmed = 0;
    for (int w = 0; w < 1 || (warmed < BITNET_TRIAL_WARM_NS && w < 128); w++) {
        const uint64_t t0 = bm_cpu_now_ns();
        const bm_status status = run_apple_base(st, cand, NULL);
        if (status != BM_OK) {
            return status;
        }
        const uint64_t dt = bm_cpu_now_ns() - t0;
        warmed += dt > 0 ? dt : 1;
    }
    double walls[BITNET_TRIAL_SAMPLES];
    double gpus[BITNET_TRIAL_SAMPLES];
    for (int i = 0; i < BITNET_TRIAL_SAMPLES; i++) {
        double gns = 0.0;
        const uint64_t t0 = bm_cpu_now_ns();
        const bm_status status =
            run_apple_base(st, cand, gpu_ns_out != NULL ? &gns : NULL);
        if (status != BM_OK) {
            return status;
        }
        walls[i] = (double)(bm_cpu_now_ns() - t0);
        gpus[i] = gns;
    }
    qsort(walls, BITNET_TRIAL_SAMPLES, sizeof walls[0], cmp_double);
    *wall_ns_out = walls[BITNET_TRIAL_SAMPLES / 2];
    if (gpu_ns_out != NULL) {
        qsort(gpus, BITNET_TRIAL_SAMPLES, sizeof gpus[0], cmp_double);
        *gpu_ns_out = gpus[BITNET_TRIAL_SAMPLES / 2];
    }
    return BM_OK;
}

static bm_status trial_ours_gpu(const bitnet_vs_state *st, int use_event,
                                double *wall_ns_out, double *gpu_ns_out)
{
    uint64_t warmed = 0;
    for (int w = 0; w < 1 || (warmed < BITNET_TRIAL_WARM_NS && w < 128); w++) {
        const uint64_t t0 = bm_cpu_now_ns();
        const bm_status status = run_ours_gpu_once(st, use_event, NULL);
        if (status != BM_OK) {
            return status;
        }
        const uint64_t dt = bm_cpu_now_ns() - t0;
        warmed += dt > 0 ? dt : 1;
    }
    double walls[BITNET_TRIAL_SAMPLES];
    double gpus[BITNET_TRIAL_SAMPLES];
    for (int i = 0; i < BITNET_TRIAL_SAMPLES; i++) {
        double gns = 0.0;
        const uint64_t t0 = bm_cpu_now_ns();
        const bm_status status = run_ours_gpu_once(
            st, use_event, gpu_ns_out != NULL ? &gns : NULL);
        if (status != BM_OK) {
            return status;
        }
        walls[i] = (double)(bm_cpu_now_ns() - t0);
        gpus[i] = gns;
    }
    qsort(walls, BITNET_TRIAL_SAMPLES, sizeof walls[0], cmp_double);
    *wall_ns_out = walls[BITNET_TRIAL_SAMPLES / 2];
    if (gpu_ns_out != NULL) {
        qsort(gpus, BITNET_TRIAL_SAMPLES, sizeof gpus[0], cmp_double);
        *gpu_ns_out = gpus[BITNET_TRIAL_SAMPLES / 2];
    }
    return BM_OK;
}

// Full-matrix 2048^3 exact verification across all 4,194,304 elements. For
// whole-machine hetero cases, verifies all 4,194,304 elements across 3 splits
// (balanced auto, aligned 640, and odd 777).
static bm_status check_exact_2048(bitnet_vs_state *st, const int8_t *w_i8,
                                  char *ours_text, size_t ours_size,
                                  char *base_text, size_t base_size,
                                  int *ours_pass, int *base_pass, char *message,
                                  size_t message_size)
{
    const uint32_t s = BITNET_EXACT_SIDE;
    const size_t elems = (size_t)s * s;
    float *fa = malloc(elems * sizeof(float));
    float *fw = malloc(elems * sizeof(float));
    float *want = malloc(elems * sizeof(float));
    if (fa == NULL || fw == NULL || want == NULL) {
        free(fa);
        free(fw);
        free(want);
        snprintf(message, message_size,
                 "cannot allocate buffers for 2048^3 exact probe");
        return BM_ERR_MEMORY;
    }
    const int8_t *a_i8 = st->ours_a.contents;
    for (size_t i = 0; i < elems; i++) {
        fa[i] = (float)a_i8[i];
        fw[i] = (float)w_i8[i];
    }
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, (int)s, (int)s, (int)s,
                1.0f, fa, (int)s, fw, (int)s, 0.0f, want, (int)s);
    free(fa);
    free(fw);

    uint64_t base_diff = 0;
    for (uint32_t r = 0; r < s; r++) {
        for (uint32_t j = 0; j < s; j++) {
            const float w = want[(size_t)r * s + j];
            const float bv = base_f32_at(st, st->base, r, j);
            base_diff += memcmp(&bv, &w, sizeof(float)) != 0;
        }
    }

    uint64_t ours_diff = 0;
    const int is_hetero = (st->kind == BITNET_VS_HETERO_A8 ||
                           st->kind == BITNET_VS_HETERO_A4);
    if (is_hetero) {
        const uint32_t splits[3] = {BM_BITNET_HETERO_AUTO, 640u, 777u};
        const bm_bitnet_act_mode mode =
            st->is_a4 ? BM_BITNET_A4 : BM_BITNET_A8;
        for (int sp = 0; sp < 3; sp++) {
            bm_bitnet_hetero_set_split(st->hetero, splits[sp]);
            memset(st->ours_c.contents, 0, elems * sizeof(float));
            const bm_status rs = bm_bitnet_hetero_run(
                st->hetero, s, s, s, mode, (__bridge void *)st->ours_a, 0u,
                (__bridge void *)st->ours_wp, 0u, (__bridge void *)st->ours_wn,
                0u, st->is_a4 ? st->ours_wsum : NULL, NULL, 0u, 1.0f,
                (__bridge void *)st->ours_c, 0u, 1, NULL);
            if (rs != BM_OK) {
                free(want);
                bm_bitnet_hetero_set_split(st->hetero, BM_BITNET_HETERO_AUTO);
                return rs;
            }
            const float *got = st->ours_c.contents;
            for (size_t i = 0; i < elems; i++) {
                ours_diff += memcmp(&got[i], &want[i], sizeof(float)) != 0;
            }
        }
        bm_bitnet_hetero_set_split(st->hetero, BM_BITNET_HETERO_AUTO);
        (void)run_ours_once(st);
    } else {
        const float *got = st->ours_c.contents;
        for (size_t i = 0; i < elems; i++) {
            ours_diff += memcmp(&got[i], &want[i], sizeof(float)) != 0;
        }
    }
    free(want);

    size_t u = strlen(ours_text);
    if (u < ours_size) {
        if (is_hetero) {
            snprintf(ours_text + u, ours_size - u,
                     "; exact 2048^3 splits=3 elements=%zu exact_mismatches=%llu",
                     elems, (unsigned long long)ours_diff);
        } else {
            snprintf(ours_text + u, ours_size - u,
                     "; exact 2048^3 elements=%zu exact_mismatches=%llu", elems,
                     (unsigned long long)ours_diff);
        }
    }
    u = strlen(base_text);
    if (u < base_size) {
        snprintf(base_text + u, base_size - u,
                 "; exact 2048^3 exact_mismatches=%llu",
                 (unsigned long long)base_diff);
    }
    if (ours_diff != 0) {
        *ours_pass = 0;
    }
    if (base_diff != 0) {
        *base_pass = 0;
    }
    return BM_OK;
}

static int parse_case_kind(const char *name, bitnet_vs_kind *kind_out,
                           int *is_a4_out)
{
    if (strcmp(name, "gpu.bitnet") == 0) {
        *kind_out = BITNET_VS_GPU;
        *is_a4_out = 0;
        return 1;
    }
    if (strcmp(name, "sme.bitnet") == 0) {
        *kind_out = BITNET_VS_SME_A8;
        *is_a4_out = 0;
        return 1;
    }
    if (strcmp(name, "sme.bitnet.a4") == 0) {
        *kind_out = BITNET_VS_SME_A4;
        *is_a4_out = 1;
        return 1;
    }
    if (strcmp(name, "gemm.hetero.bitnet") == 0) {
        *kind_out = BITNET_VS_HETERO_A8;
        *is_a4_out = 0;
        return 1;
    }
    if (strcmp(name, "gemm.hetero.bitnet.a4") == 0) {
        *kind_out = BITNET_VS_HETERO_A4;
        *is_a4_out = 1;
        return 1;
    }
    return 0;
}

static void format_trials_string(char *buf, size_t cap,
                                 const double wall_ns[BITNET_BASE_COUNT])
{
    size_t pos = 0;
    buf[0] = '\0';
    for (int i = 0; i < BITNET_BASE_COUNT; i++) {
        if (pos + 2 >= cap) {
            break;
        }
        int wrote = 0;
        if (!isfinite(wall_ns[i])) {
            wrote = snprintf(buf + pos, cap - pos, "%s%s=inf",
                             pos == 0 ? "" : " ", bitnet_base_names[i]);
        } else if (wall_ns[i] >= 1000.0) {
            wrote = snprintf(buf + pos, cap - pos, "%s%s=%.0f",
                             pos == 0 ? "" : " ", bitnet_base_names[i],
                             wall_ns[i]);
        } else {
            wrote = snprintf(buf + pos, cap - pos, "%s%s=%.1f",
                             pos == 0 ? "" : " ", bitnet_base_names[i],
                             wall_ns[i]);
        }
        if (wrote > 0) {
            pos += (size_t)wrote < cap - pos ? (size_t)wrote : cap - pos - 1u;
        }
    }
}

bm_status vs_bitnet_prepare(const vs_request *request, vs_pair *pair,
                            char *message, size_t message_size)
{
    if (request == NULL || pair == NULL || request->name == NULL) {
        return BM_ERR_ARG;
    }
    bitnet_vs_kind kind = BITNET_VS_GPU;
    int is_a4 = 0;
    if (!parse_case_kind(request->name, &kind, &is_a4)) {
        snprintf(message, message_size, "unknown BitNet case '%s'",
                 request->name);
        return BM_ERR_ARG;
    }
    if (request->dim_count != 3) {
        snprintf(message, message_size, "%s takes a size of MxNxK",
                 request->name);
        return BM_ERR_ARG;
    }
    const uint64_t m = request->dims[0];
    const uint64_t n = request->dims[1];
    const uint64_t k = request->dims[2];
    if (m == 0 || n == 0 || k == 0 || m > (1u << 22) || n > (1u << 22) ||
        k > (1u << 22)) {
        snprintf(message, message_size, "%s: dimension out of range",
                 request->name);
        return BM_ERR_ARG;
    }
    if (is_a4 && !bm_sme_bi32_present()) {
        snprintf(message, message_size,
                 "%s: CPU lacks SME2 1-bit binary outer products",
                 request->name);
        return BM_ERR_UNSUPPORTED;
    }
    if ((kind == BITNET_VS_SME_A8 || kind == BITNET_VS_HETERO_A8) &&
        !bm_sme_i8_present()) {
        snprintf(message, message_size,
                 "%s: CPU lacks SME2 int8 outer products", request->name);
        return BM_ERR_UNSUPPORTED;
    }
    pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);

    bm_status status = open_metal(message, message_size);
    if (status != BM_OK) {
        return status;
    }

    bitnet_vs_state *st = calloc(1, sizeof *st);
    if (st == NULL) {
        snprintf(message, message_size, "%s: out of memory", request->name);
        return BM_ERR_MEMORY;
    }
    st->kind = kind;
    st->is_a4 = is_a4;
    st->m = (uint32_t)m;
    st->n = (uint32_t)n;
    st->k = (uint32_t)k;
    st->kw = bm_bitnet_k_words(st->k);
    st->corrupt = request->corrupt;

    const size_t a_bytes = (size_t)m * (size_t)k;
    const size_t w_plane_bytes = (size_t)n * st->kw * sizeof(uint32_t);
    const size_t c_bytes = (size_t)m * (size_t)n * sizeof(float);
    st->ours_a = new_shared(a_bytes);
    st->ours_wp = new_shared(w_plane_bytes);
    st->ours_wn = new_shared(w_plane_bytes);
    st->ours_c = new_shared(c_bytes);
    st->ours_wsum = calloc(n, sizeof(int32_t));
    int8_t *w_i8 = malloc((size_t)n * (size_t)k);
    if (!st->ours_a || !st->ours_wp || !st->ours_wn || !st->ours_c ||
        !st->ours_wsum || !w_i8) {
        free(w_i8);
        bitnet_vs_release(st);
        snprintf(message, message_size, "%s: cannot allocate BitNet buffers",
                 request->name);
        return BM_ERR_MEMORY;
    }

    // Deterministic balanced ternary W in {-1, 0, +1} and signed A.
    uint32_t rng = 0x71b17e5u ^ (uint32_t)(m * 17u + n * 31u + k);
    int8_t *ap = st->ours_a.contents;
    for (size_t i = 0; i < (size_t)m * k; i++) {
        const uint32_t r = xorshift32(&rng);
        ap[i] = is_a4 ? (int8_t)((int)(r & 15u) - 8)
                      : (int8_t)((int)(r & 255u) - 128);
    }
    for (size_t i = 0; i < (size_t)n * k; i++) {
        w_i8[i] = (int8_t)((int)(xorshift32(&rng) % 3u) - 1);
    }
    status = bm_bitnet_pack_ternary(st->n, st->k, w_i8, st->k,
                                    st->ours_wp.contents, st->ours_wn.contents,
                                    (uint32_t)st->kw, st->ours_wsum);
    if (status != BM_OK) {
        free(w_i8);
        bitnet_vs_release(st);
        snprintf(message, message_size, "%s: ternary pack failed",
                 request->name);
        return status;
    }

    // Create & prepare our engine.
    if (kind == BITNET_VS_GPU) {
        status = bm_gpu_bitnet_create((__bridge void *)bitnet_device,
                                      (__bridge void *)bitnet_queue, &st->gpu,
                                      message, message_size);
        if (status == BM_OK) {
            status = bm_gpu_bitnet_prepare(st->gpu, st->m, st->n, st->k, 1,
                                           message, message_size);
        }
        if (status == BM_OK) {
            double w_wait = INFINITY, w_ev = INFINITY, g_ns = 0.0;
            if (trial_ours_gpu(st, 0, &w_wait, &g_ns) == BM_OK) {
                (void)trial_ours_gpu(st, 1, &w_ev, NULL);
                st->ours_use_event = (w_ev < w_wait) ? 1 : 0;
                st->ours_gpu_ns = g_ns;
            }
        }
    } else if (kind == BITNET_VS_HETERO_A8 || kind == BITNET_VS_HETERO_A4) {
        status = bm_bitnet_hetero_create((__bridge void *)bitnet_device,
                                         (__bridge void *)bitnet_queue,
                                         &st->hetero, message, message_size);
        if (status == BM_OK) {
            status = bm_bitnet_hetero_prepare(
                st->hetero, st->m, st->n, st->k,
                is_a4 ? BM_BITNET_A4 : BM_BITNET_A8, 1, message, message_size);
        }
    }

    if (status == BM_OK) {
        memset(st->ours_c.contents, 0, c_bytes);
        status = run_ours_once(st);
    }
    if (status == BM_OK) {
        check_entries(st, VS_OURS, &pair->check_pass[VS_OURS],
                      pair->check[VS_OURS], sizeof pair->check[VS_OURS]);
        prove_check_fails(st, VS_OURS, &pair->check_pass[VS_OURS],
                          pair->check[VS_OURS], sizeof pair->check[VS_OURS]);
    }

    // Trial ALL exact Apple baselines (Accelerate cblas_sgemm, MPS FP16->F32,
    // MPS Int8->F32, and MPSGraph UInt4->F32 Level1/Level0, each with both
    // waitUntilCompleted and symmetric MTLSharedEvent .ev spin-wait).
    double wall_ns[BITNET_BASE_COUNT];
    double gpu_ns[BITNET_BASE_COUNT];
    for (int i = 0; i < BITNET_BASE_COUNT; i++) {
        wall_ns[i] = INFINITY;
        gpu_ns[i] = 0.0;
    }

    // Candidate 1: Accelerate cblas_sgemm (exact float32).
    const uint64_t f32_bytes = (m * k + n * k + m * n) * sizeof(float);
    if (status == BM_OK && f32_bytes <= BITNET_MAX_APPLE_BYTES) {
        st->cblas_a = alloc_page_aligned((size_t)m * k * sizeof(float));
        st->cblas_w = alloc_page_aligned((size_t)n * k * sizeof(float));
        st->cblas_c = alloc_page_aligned((size_t)m * n * sizeof(float));
        if (st->cblas_a && st->cblas_w && st->cblas_c) {
            for (size_t i = 0; i < (size_t)m * k; i++) {
                st->cblas_a[i] = (float)ap[i];
            }
            for (size_t i = 0; i < (size_t)n * k; i++) {
                st->cblas_w[i] = (float)w_i8[i];
            }
            memset(st->cblas_c, 0, (size_t)m * n * sizeof(float));
            if (trial_apple_candidate(st, BITNET_BASE_CBLAS,
                                      &wall_ns[BITNET_BASE_CBLAS],
                                      NULL) == BM_OK &&
                check_apple_candidate_entries(st, BITNET_BASE_CBLAS) == 0) {
                // Valid
            } else {
                wall_ns[BITNET_BASE_CBLAS] = INFINITY;
            }
        } else {
            free_cblas(st);
        }
    }

    // Candidate 2: MPSMatrixMultiplication FP16 * FP16 -> Float32.
    if (status == BM_OK) {
        @autoreleasepool {
            st->f16_ra = [MPSMatrixDescriptor
                rowBytesForColumns:k
                          dataType:MPSDataTypeFloat16];
            st->f16_rw = [MPSMatrixDescriptor
                rowBytesForColumns:k
                          dataType:MPSDataTypeFloat16];
            st->f16_rc = [MPSMatrixDescriptor
                rowBytesForColumns:n
                          dataType:MPSDataTypeFloat32];
            const uint64_t need =
                m * st->f16_ra + n * st->f16_rw + m * st->f16_rc;
            if (need <= BITNET_MAX_APPLE_BYTES) {
                st->f16_a = new_shared((size_t)m * st->f16_ra);
                st->f16_w = new_shared((size_t)n * st->f16_rw);
                st->f16_c = new_shared((size_t)m * st->f16_rc);
                if (st->f16_a && st->f16_w && st->f16_c) {
                    memset(st->f16_a.contents, 0, (size_t)m * st->f16_ra);
                    memset(st->f16_w.contents, 0, (size_t)n * st->f16_rw);
                    memset(st->f16_c.contents, 0, (size_t)m * st->f16_rc);
                    const size_t sa = st->f16_ra / sizeof(__fp16);
                    const size_t sw = st->f16_rw / sizeof(__fp16);
                    __fp16 *da = (__fp16 *)st->f16_a.contents;
                    __fp16 *dw = (__fp16 *)st->f16_w.contents;
                    for (uint32_t i = 0; i < st->m; i++) {
                        for (uint32_t p = 0; p < st->k; p++) {
                            da[(size_t)i * sa + p] =
                                (__fp16)ap[(size_t)i * st->k + p];
                        }
                    }
                    for (uint32_t j = 0; j < st->n; j++) {
                        for (uint32_t p = 0; p < st->k; p++) {
                            dw[(size_t)j * sw + p] =
                                (__fp16)w_i8[(size_t)j * st->k + p];
                        }
                    }
                    st->f16_ma = [[MPSMatrix alloc]
                        initWithBuffer:st->f16_a
                            descriptor:[MPSMatrixDescriptor
                                           matrixDescriptorWithRows:m
                                                            columns:k
                                                           rowBytes:st->f16_ra
                                                           dataType:
                                                               MPSDataTypeFloat16]];
                    st->f16_mw = [[MPSMatrix alloc]
                        initWithBuffer:st->f16_w
                            descriptor:[MPSMatrixDescriptor
                                           matrixDescriptorWithRows:n
                                                            columns:k
                                                           rowBytes:st->f16_rw
                                                           dataType:
                                                               MPSDataTypeFloat16]];
                    st->f16_mc = [[MPSMatrix alloc]
                        initWithBuffer:st->f16_c
                            descriptor:[MPSMatrixDescriptor
                                           matrixDescriptorWithRows:m
                                                            columns:n
                                                           rowBytes:st->f16_rc
                                                           dataType:
                                                               MPSDataTypeFloat32]];
                    st->f16_mm = [[MPSMatrixMultiplication alloc]
                        initWithDevice:bitnet_device
                         transposeLeft:NO
                        transposeRight:YES
                            resultRows:m
                         resultColumns:n
                       interiorColumns:k
                                 alpha:1.0
                                  beta:0.0];
                    if (st->f16_ma && st->f16_mw && st->f16_mc && st->f16_mm) {
                        if (trial_apple_candidate(
                                st, BITNET_BASE_MPS_F16,
                                &wall_ns[BITNET_BASE_MPS_F16],
                                &gpu_ns[BITNET_BASE_MPS_F16]) == BM_OK &&
                            check_apple_candidate_entries(
                                st, BITNET_BASE_MPS_F16) == 0) {
                            if (trial_apple_candidate(
                                    st, BITNET_BASE_MPS_F16_EV,
                                    &wall_ns[BITNET_BASE_MPS_F16_EV],
                                    NULL) == BM_OK &&
                                check_apple_candidate_entries(
                                    st, BITNET_BASE_MPS_F16_EV) == 0) {
                                gpu_ns[BITNET_BASE_MPS_F16_EV] =
                                    gpu_ns[BITNET_BASE_MPS_F16];
                            } else {
                                wall_ns[BITNET_BASE_MPS_F16_EV] = INFINITY;
                            }
                        } else {
                            wall_ns[BITNET_BASE_MPS_F16] = INFINITY;
                        }
                    }
                }
            }
        }
    }

    // Candidate 3: MPSMatrixMultiplication Int8 * Int8 -> Float32.
    if (status == BM_OK) {
        @autoreleasepool {
            st->i8_ra = [MPSMatrixDescriptor rowBytesForColumns:k
                                                       dataType:MPSDataTypeInt8];
            st->i8_rw = [MPSMatrixDescriptor rowBytesForColumns:k
                                                       dataType:MPSDataTypeInt8];
            st->i8_rc = [MPSMatrixDescriptor
                rowBytesForColumns:n
                          dataType:MPSDataTypeFloat32];
            const uint64_t need =
                m * st->i8_ra + n * st->i8_rw + m * st->i8_rc;
            if (need <= BITNET_MAX_APPLE_BYTES) {
                st->i8_a = new_shared((size_t)m * st->i8_ra);
                st->i8_w = new_shared((size_t)n * st->i8_rw);
                st->i8_c = new_shared((size_t)m * st->i8_rc);
                if (st->i8_a && st->i8_w && st->i8_c) {
                    memset(st->i8_a.contents, 0, (size_t)m * st->i8_ra);
                    memset(st->i8_w.contents, 0, (size_t)n * st->i8_rw);
                    memset(st->i8_c.contents, 0, (size_t)m * st->i8_rc);
                    for (uint32_t i = 0; i < st->m; i++) {
                        memcpy((uint8_t *)st->i8_a.contents +
                                   (size_t)i * st->i8_ra,
                               ap + (size_t)i * st->k, st->k);
                    }
                    for (uint32_t j = 0; j < st->n; j++) {
                        memcpy((uint8_t *)st->i8_w.contents +
                                   (size_t)j * st->i8_rw,
                               w_i8 + (size_t)j * st->k, st->k);
                    }
                    st->i8_ma = [[MPSMatrix alloc]
                        initWithBuffer:st->i8_a
                            descriptor:[MPSMatrixDescriptor
                                           matrixDescriptorWithRows:m
                                                            columns:k
                                                           rowBytes:st->i8_ra
                                                           dataType:
                                                               MPSDataTypeInt8]];
                    st->i8_mw = [[MPSMatrix alloc]
                        initWithBuffer:st->i8_w
                            descriptor:[MPSMatrixDescriptor
                                           matrixDescriptorWithRows:n
                                                            columns:k
                                                           rowBytes:st->i8_rw
                                                           dataType:
                                                               MPSDataTypeInt8]];
                    st->i8_mc = [[MPSMatrix alloc]
                        initWithBuffer:st->i8_c
                            descriptor:[MPSMatrixDescriptor
                                           matrixDescriptorWithRows:m
                                                            columns:n
                                                           rowBytes:st->i8_rc
                                                           dataType:
                                                               MPSDataTypeFloat32]];
                    st->i8_mm = [[MPSMatrixMultiplication alloc]
                        initWithDevice:bitnet_device
                         transposeLeft:NO
                        transposeRight:YES
                            resultRows:m
                         resultColumns:n
                       interiorColumns:k
                                 alpha:1.0
                                  beta:0.0];
                    if (st->i8_ma && st->i8_mw && st->i8_mc && st->i8_mm) {
                        if (trial_apple_candidate(
                                st, BITNET_BASE_MPS_I8,
                                &wall_ns[BITNET_BASE_MPS_I8],
                                &gpu_ns[BITNET_BASE_MPS_I8]) == BM_OK &&
                            check_apple_candidate_entries(
                                st, BITNET_BASE_MPS_I8) == 0) {
                            if (trial_apple_candidate(
                                    st, BITNET_BASE_MPS_I8_EV,
                                    &wall_ns[BITNET_BASE_MPS_I8_EV],
                                    NULL) == BM_OK &&
                                check_apple_candidate_entries(
                                    st, BITNET_BASE_MPS_I8_EV) == 0) {
                                gpu_ns[BITNET_BASE_MPS_I8_EV] =
                                    gpu_ns[BITNET_BASE_MPS_I8];
                            } else {
                                wall_ns[BITNET_BASE_MPS_I8_EV] = INFINITY;
                            }
                        } else {
                            wall_ns[BITNET_BASE_MPS_I8] = INFINITY;
                        }
                    }
                }
            }
        }
    }

    // Candidate 4: MPSGraph dequantizeTensor(UInt4 -> Float32) + matmul (L1/L0).
    // Requires even number of groups along K for packed UInt4 zero-point tensor.
    const uint32_t gs = (k % 128u == 0u) ? 64u
                        : ((k % 64u == 0u) ? 32u
                                           : ((k % 32u == 0u) ? 16u : 0u));
    if (status == BM_OK && gs != 0u) {
        @autoreleasepool {
            const uint32_t ng = st->k / gs;
            const uint64_t need = (uint64_t)m * k * 4ull +
                                  (uint64_t)n * (k / 2u) +
                                  (uint64_t)n * ng * 4ull +
                                  ((uint64_t)n * ng + 1ull) / 2ull +
                                  (uint64_t)m * n * 4ull;
            if (need <= BITNET_MAX_APPLE_BYTES) {
                st->g_a = new_shared((size_t)m * k * sizeof(float));
                st->g_w = new_shared((size_t)n * (k / 2u));
                st->g_sc = new_shared((size_t)n * ng * sizeof(float));
                st->g_zp = new_shared(((size_t)n * ng + 1u) / 2u);
                st->g_c = new_shared((size_t)m * n * sizeof(float));
                if (st->g_a && st->g_w && st->g_sc && st->g_zp && st->g_c) {
                    float *ga = st->g_a.contents;
                    for (size_t i = 0; i < (size_t)m * k; i++) {
                        ga[i] = (float)ap[i];
                    }
                    uint8_t *gw = st->g_w.contents;
                    for (uint32_t j = 0; j < st->n; j++) {
                        const int8_t *wr = w_i8 + (size_t)j * st->k;
                        uint8_t *dr = gw + (size_t)j * (st->k / 2u);
                        for (uint32_t p = 0; p < st->k; p += 2u) {
                            const uint8_t q0 = (uint8_t)(wr[p] + 1);
                            const uint8_t q1 = (uint8_t)(wr[p + 1u] + 1);
                            dr[p >> 1] = (uint8_t)(q0 | (q1 << 4));
                        }
                    }
                    float *gsc = st->g_sc.contents;
                    for (size_t i = 0; i < (size_t)n * ng; i++) {
                        gsc[i] = 1.0f;
                    }
                    memset(st->g_zp.contents, 0x11, st->g_zp.length);
                    memset(st->g_c.contents, 0, (size_t)m * n * sizeof(float));

                    MPSGraph *g = [MPSGraph new];
                    MPSGraphTensor *at =
                        [g placeholderWithShape:@[ @(m), @(k) ]
                                       dataType:MPSDataTypeFloat32
                                           name:nil];
                    MPSGraphTensor *wt =
                        [g placeholderWithShape:@[ @(n), @(k) ]
                                       dataType:MPSDataTypeUInt4
                                           name:nil];
                    MPSGraphTensor *sct =
                        [g placeholderWithShape:@[ @(n), @(ng) ]
                                       dataType:MPSDataTypeFloat32
                                           name:nil];
                    MPSGraphTensor *zpt =
                        [g placeholderWithShape:@[ @(n), @(ng) ]
                                       dataType:MPSDataTypeUInt4
                                           name:nil];
                    MPSGraphTensor *wd =
                        [g dequantizeTensor:wt
                                scaleTensor:sct
                            zeroPointTensor:zpt
                                   dataType:MPSDataTypeFloat32
                                       name:nil];
                    MPSGraphTensor *wtr =
                        [g transposeTensor:wd dimension:0 withDimension:1
                                      name:nil];
                    MPSGraphTensor *ct =
                        [g matrixMultiplicationWithPrimaryTensor:at
                                                 secondaryTensor:wtr
                                                            name:nil];
                    MPSGraphTensorData *da = [[MPSGraphTensorData alloc]
                        initWithMTLBuffer:st->g_a
                                    shape:@[ @(m), @(k) ]
                                 dataType:MPSDataTypeFloat32];
                    MPSGraphTensorData *dw = [[MPSGraphTensorData alloc]
                        initWithMTLBuffer:st->g_w
                                    shape:@[ @(n), @(k) ]
                                 dataType:MPSDataTypeUInt4];
                    MPSGraphTensorData *dsc = [[MPSGraphTensorData alloc]
                        initWithMTLBuffer:st->g_sc
                                    shape:@[ @(n), @(ng) ]
                                 dataType:MPSDataTypeFloat32];
                    MPSGraphTensorData *dzp = [[MPSGraphTensorData alloc]
                        initWithMTLBuffer:st->g_zp
                                    shape:@[ @(n), @(ng) ]
                                 dataType:MPSDataTypeUInt4];
                    MPSGraphTensorData *dc = [[MPSGraphTensorData alloc]
                        initWithMTLBuffer:st->g_c
                                    shape:@[ @(m), @(n) ]
                                 dataType:MPSDataTypeFloat32];
                    MPSGraphCompilationDescriptor *cd0 =
                        [MPSGraphCompilationDescriptor new];
                    cd0.optimizationLevel = MPSGraphOptimizationLevel0;
                    MPSGraphExecutionDescriptor *ed0 =
                        [MPSGraphExecutionDescriptor new];
                    ed0.compilationDescriptor = cd0;

                    st->g_graph = g;
                    st->g_feeds = @{at : da, wt : dw, sct : dsc, zpt : dzp};
                    st->g_results = @{ct : dc};
                    st->g_exec_l0 = ed0;

                    if (trial_apple_candidate(
                            st, BITNET_BASE_MPSG_L1,
                            &wall_ns[BITNET_BASE_MPSG_L1],
                            &gpu_ns[BITNET_BASE_MPSG_L1]) == BM_OK &&
                        check_apple_candidate_entries(
                            st, BITNET_BASE_MPSG_L1) == 0) {
                        if (trial_apple_candidate(
                                st, BITNET_BASE_MPSG_L1_EV,
                                &wall_ns[BITNET_BASE_MPSG_L1_EV],
                                NULL) == BM_OK &&
                            check_apple_candidate_entries(
                                st, BITNET_BASE_MPSG_L1_EV) == 0) {
                            gpu_ns[BITNET_BASE_MPSG_L1_EV] =
                                gpu_ns[BITNET_BASE_MPSG_L1];
                        } else {
                            wall_ns[BITNET_BASE_MPSG_L1_EV] = INFINITY;
                        }
                    } else {
                        wall_ns[BITNET_BASE_MPSG_L1] = INFINITY;
                    }

                    if (trial_apple_candidate(
                            st, BITNET_BASE_MPSG_L0,
                            &wall_ns[BITNET_BASE_MPSG_L0],
                            &gpu_ns[BITNET_BASE_MPSG_L0]) == BM_OK &&
                        check_apple_candidate_entries(
                            st, BITNET_BASE_MPSG_L0) == 0) {
                        if (trial_apple_candidate(
                                st, BITNET_BASE_MPSG_L0_EV,
                                &wall_ns[BITNET_BASE_MPSG_L0_EV],
                                NULL) == BM_OK &&
                            check_apple_candidate_entries(
                                st, BITNET_BASE_MPSG_L0_EV) == 0) {
                            gpu_ns[BITNET_BASE_MPSG_L0_EV] =
                                gpu_ns[BITNET_BASE_MPSG_L0];
                        } else {
                            wall_ns[BITNET_BASE_MPSG_L0_EV] = INFINITY;
                        }
                    } else {
                        wall_ns[BITNET_BASE_MPSG_L0] = INFINITY;
                    }
                }
            }
        }
    }

    // Pick fastest verified Apple baseline and release losing buffers.
    int best = -1;
    double best_ns = INFINITY;
    for (int i = 0; i < BITNET_BASE_COUNT; i++) {
        if (wall_ns[i] < best_ns) {
            best_ns = wall_ns[i];
            best = i;
        }
    }
    if (status == BM_OK && best < 0) {
        free(w_i8);
        bitnet_vs_release(st);
        snprintf(message, message_size,
                 "%s: no verified Apple baseline fits in memory",
                 request->name);
        return BM_ERR_MEMORY;
    }

    if (status == BM_OK) {
        st->base = (bitnet_base_id)best;
        st->base_gpu_ns = gpu_ns[best];
        if (best != BITNET_BASE_CBLAS) {
            free_cblas(st);
        }
        if (best != BITNET_BASE_MPS_F16 && best != BITNET_BASE_MPS_F16_EV) {
            free_mps_f16(st);
        }
        if (best != BITNET_BASE_MPS_I8 && best != BITNET_BASE_MPS_I8_EV) {
            free_mps_i8(st);
        }
        if (best != BITNET_BASE_MPSG_L1 && best != BITNET_BASE_MPSG_L1_EV &&
            best != BITNET_BASE_MPSG_L0 && best != BITNET_BASE_MPSG_L0_EV) {
            free_mpsgraph(st);
        }

        snprintf(pair->base_call, sizeof pair->base_call, "%s",
                 bitnet_base_names[best]);
        format_trials_string(pair->trials, sizeof pair->trials, wall_ns);

        status = run_apple_base(st, st->base, NULL);
        if (status == BM_OK) {
            check_entries(st, VS_BASE, &pair->check_pass[VS_BASE],
                          pair->check[VS_BASE], sizeof pair->check[VS_BASE]);
            prove_check_fails(st, VS_BASE, &pair->check_pass[VS_BASE],
                              pair->check[VS_BASE],
                              sizeof pair->check[VS_BASE]);
        }
    }

    if (status == BM_OK && m == BITNET_EXACT_SIDE && n == BITNET_EXACT_SIDE &&
        k == BITNET_EXACT_SIDE) {
        status = check_exact_2048(
            st, w_i8, pair->check[VS_OURS], sizeof pair->check[VS_OURS],
            pair->check[VS_BASE], sizeof pair->check[VS_BASE],
            &pair->check_pass[VS_OURS], &pair->check_pass[VS_BASE], message,
            message_size);
    }

    free(w_i8);

    if (status == BM_OK && st->corrupt >= 0) {
        float saved = 0.0f;
        bitnet_set_corrupt(st, st->corrupt, 0, &saved);
        check_entries(st, st->corrupt, &pair->check_pass[st->corrupt],
                      pair->check[st->corrupt],
                      sizeof pair->check[st->corrupt]);
    }

    if (status != BM_OK) {
        bitnet_vs_release(st);
        if (message[0] == '\0') {
            snprintf(message, message_size, "%s %llux%llux%llu: %s",
                     request->name, (unsigned long long)m,
                     (unsigned long long)n, (unsigned long long)k,
                     bm_status_str(status));
        }
        return status;
    }

    pair->state = st;
    pair->sample = bitnet_vs_sample;
    pair->release = bitnet_vs_release;
    pair->bytes = (double)m * (double)k + (double)n * (double)st->kw * 8.0 +
                  (double)m * (double)n * 4.0;
    pair->flops = 2.0 * (double)m * (double)n * (double)k;
    if ((kind == BITNET_VS_SME_A8 || kind == BITNET_VS_SME_A4) &&
        st->base == BITNET_BASE_CBLAS && pair->flops < 50.0e6) {
        pair->calls = pair->flops < 2.0e6 ? 16u : 4u;
    } else {
        pair->calls = 1u;
    }
    return BM_OK;
}
