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

#include <baremetal/qgemm.h>
#include <baremetal/sme.h>
#include <baremetal/status.h>
#include <baremetal/timing.h>

#define QGEMM_CHECKS 256
#define QGEMM_EXACT_SIDE 1024u
#define QGEMM_TRIAL_SAMPLES 5
#define QGEMM_TRIAL_WARM_NS 15000000ull
#define QGEMM_SPIN_TIMEOUT_NS 10000000000ull

typedef enum qgemm_vs_kind {
    QGEMM_VS_GPU = 0,
    QGEMM_VS_SME = 1,
    QGEMM_VS_HETERO = 2,
} qgemm_vs_kind;

typedef enum qgemm_base_id {
    QGEMM_BASE_AWT_L1 = 0,
    QGEMM_BASE_AWT_L0 = 1,
    QGEMM_BASE_WAT_L1 = 2,
    QGEMM_BASE_WAT_L0 = 3,
    QGEMM_BASE_COUNT = 4,
} qgemm_base_id;

static const char *const qgemm_base_names[QGEMM_BASE_COUNT] = {
    "mpsgraph.L1",
    "mpsgraph.L0",
    "mpsgraph.tr.L1",
    "mpsgraph.tr.L0",
};

static id<MTLDevice> qgemm_device;
static id<MTLCommandQueue> qgemm_queue;
static id<MTLSharedEvent> qgemm_event;
static uint64_t qgemm_signals;

typedef struct qgemm_vs_state {
    qgemm_vs_kind kind;
    uint32_t m;
    uint32_t n;
    uint32_t k;
    uint32_t gs;
    uint32_t ng;
    int corrupt;
    qgemm_base_id base;
    int ours_use_event;
    // Separate input/output buffers per side (VS_BASE = 0, VS_OURS = 1).
    id<MTLBuffer> a[2];
    id<MTLBuffer> w[2];
    id<MTLBuffer> s[2];
    id<MTLBuffer> z[2];
    id<MTLBuffer> c[2];
    // Engines for ours.
    bm_gpu_qgemm *gpu;
    bm_qgemm_hetero *hetero;
    // MPSGraph graphs (0: A@W^T, 1: (W@A^T)^T) and Level0 descriptor.
    MPSGraph *graph[2];
    NSDictionary *feeds[2];
    NSDictionary *results[2];
    MPSGraphExecutionDescriptor *exec_l0;
    double base_gpu_ns;
    double ours_gpu_ns;
} qgemm_vs_state;

static bm_status open_metal(char *message, size_t message_size)
{
    if (qgemm_device != nil) {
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
    qgemm_device = dev;
    qgemm_queue = q;
    qgemm_event = ev;
    return BM_OK;
}

static id<MTLBuffer> new_shared(size_t bytes)
{
    return [qgemm_device newBufferWithLength:bytes > 0 ? bytes : 16u
                                     options:MTLResourceStorageModeShared];
}

static uint32_t selected_group_size(void)
{
    const char *env = getenv("BM_QGEMM_GROUP_SIZE");
    if (env == NULL || env[0] == '\0') {
        return 64u;
    }
    unsigned long v = strtoul(env, NULL, 10);
    if (v == 32ul || v == 64ul || v == 128ul) {
        return (uint32_t)v;
    }
    return 64u;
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

static inline uint16_t f32_to_f16_bits(float v)
{
    _Float16 h = (_Float16)v;
    uint16_t bits;
    memcpy(&bits, &h, sizeof bits);
    return bits;
}

static inline float f16_bits_to_f32(uint16_t bits)
{
    _Float16 h;
    memcpy(&h, &bits, sizeof h);
    return (float)h;
}

static void fill_inputs(uint16_t *a, uint8_t *w, uint16_t *sc, uint8_t *z,
                        uint32_t m, uint32_t n, uint32_t k, uint32_t gs)
{
    uint32_t s = 0x9e3779b9u ^ (m * 17u + n * 31u + k);
    const size_t mk = (size_t)m * k;
    for (size_t i = 0; i < mk; i++) {
        int v = (int)(xorshift32(&s) >> 21) - 1024;
        a[i] = f32_to_f16_bits((float)v / 1024.0f);
    }
    const size_t wb = bm_qgemm_w_bytes(n, k);
    for (size_t i = 0; i < wb; i++) {
        w[i] = (uint8_t)(xorshift32(&s) & 0xFFu);
    }
    const size_t sc_cnt = bm_qgemm_scales_count(n, k, gs);
    for (size_t i = 0; i < sc_cnt; i++) {
        int v = (int)(xorshift32(&s) & 63u) + 1;
        sc[i] = f32_to_f16_bits((float)v / 256.0f);
    }
    const size_t zb = bm_qgemm_zeros_bytes(n, k, gs);
    for (size_t i = 0; i < zb; i++) {
        z[i] = (uint8_t)(xorshift32(&s) & 0xFFu);
    }
}

static bm_status run_base_once(const qgemm_vs_state *st, qgemm_base_id cand,
                               double *gpu_ns_out)
{
    @autoreleasepool {
        int gi = (cand == QGEMM_BASE_WAT_L1 || cand == QGEMM_BASE_WAT_L0) ? 1
                                                                          : 0;
        int is_l0 =
            (cand == QGEMM_BASE_AWT_L0 || cand == QGEMM_BASE_WAT_L0) ? 1 : 0;
        id<MTLCommandBuffer> raw = [qgemm_queue commandBuffer];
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
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status == MTLCommandBufferStatusError) {
            return BM_ERR_GPU;
        }
        if (gpu_ns_out != NULL) {
            CFTimeInterval s = cb.GPUStartTime;
            CFTimeInterval e = cb.GPUEndTime;
            *gpu_ns_out = (e > s && s > 0.0) ? (e - s) * 1e9 : 0.0;
        }
        return BM_OK;
    }
}

static bm_status run_ours_gpu_once(const qgemm_vs_state *st, int use_event,
                                   double *gpu_ns_out)
{
    @autoreleasepool {
        id<MTLCommandBuffer> cb = [qgemm_queue commandBuffer];
        if (cb == nil) {
            return BM_ERR_METAL;
        }
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (enc == nil) {
            return BM_ERR_METAL;
        }
        bm_status status = bm_gpu_qgemm_encode(
            st->gpu, enc, st->m, st->n, st->k, st->gs, st->a[VS_OURS],
            st->w[VS_OURS], st->s[VS_OURS], st->z[VS_OURS], st->c[VS_OURS]);
        [enc endEncoding];
        if (status != BM_OK) {
            return status;
        }
        if (use_event) {
            uint64_t val = ++qgemm_signals;
            [cb encodeSignalEvent:qgemm_event value:val];
            [cb commit];
            uint64_t deadline = bm_cpu_now_ns() + QGEMM_SPIN_TIMEOUT_NS;
            while (qgemm_event.signaledValue < val) {
                if (bm_cpu_now_ns() > deadline) {
                    [qgemm_event waitUntilSignaledValue:val timeoutMS:1000];
                    if (qgemm_event.signaledValue < val) {
                        return BM_ERR_GPU;
                    }
                    break;
                }
                __asm__ volatile("yield");
            }
            if (cb.status == MTLCommandBufferStatusError) {
                return BM_ERR_GPU;
            }
            return BM_OK;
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
}

static bm_status run_ours_once(qgemm_vs_state *st)
{
    if (st->kind == QGEMM_VS_GPU) {
        return run_ours_gpu_once(st, st->ours_use_event, NULL);
    }
    if (st->kind == QGEMM_VS_HETERO) {
        return bm_qgemm_hetero_run(st->hetero, st->a[VS_OURS], st->w[VS_OURS],
                                   st->s[VS_OURS], st->z[VS_OURS],
                                   st->c[VS_OURS], BM_QGEMM_HETERO_BALANCE,
                                   NULL);
    }
    return bm_sme_qgemm_w4a16(st->m, st->n, st->k, st->gs,
                              st->a[VS_OURS].contents, st->w[VS_OURS].contents,
                              st->s[VS_OURS].contents, st->z[VS_OURS].contents,
                              st->c[VS_OURS].contents, 0u);
}

static bm_status qgemm_sample(void *ctx, int side, uint32_t calls, uint64_t *ns)
{
    qgemm_vs_state *st = ctx;
    @autoreleasepool {
        uint64_t begin = bm_cpu_now_ns();
        for (uint32_t i = 0; i < calls; i++) {
            bm_status status = side == VS_OURS
                                   ? run_ours_once(st)
                                   : run_base_once(st, st->base, NULL);
            if (status != BM_OK) {
                return status;
            }
        }
        *ns = bm_cpu_now_ns() - begin;
    }
    return BM_OK;
}

static void qgemm_release(void *ctx)
{
    qgemm_vs_state *st = ctx;
    if (st == NULL) {
        return;
    }
    bm_gpu_qgemm_free(st->gpu);
    bm_qgemm_hetero_free(st->hetero);
    for (int side = 0; side < 2; side++) {
        st->a[side] = nil;
        st->w[side] = nil;
        st->s[side] = nil;
        st->z[side] = nil;
        st->c[side] = nil;
    }
    for (int g = 0; g < 2; g++) {
        st->graph[g] = nil;
        st->feeds[g] = nil;
        st->results[g] = nil;
    }
    st->exec_l0 = nil;
    free(st);
}

static void check_dot_w4(const qgemm_vs_state *st, int side, uint64_t row,
                         uint64_t col, float got, double u_acc, double u_out,
                         bm_apple_float_check *check)
{
    const uint16_t *a = st->a[side].contents;
    const uint8_t *w = st->w[side].contents;
    const uint16_t *sc = st->s[side].contents;
    const uint8_t *z = st->z[side].contents;
    const uint32_t k = st->k;
    const uint32_t gs = st->gs;
    const uint32_t ng = st->ng;
    double ref = 0.0;
    double mag = 0.0;
    const uint16_t *arow = a + row * k;
    const uint8_t *wrow = w + col * (k / 2u);
    for (uint32_t p = 0; p < k; p++) {
        float av = f16_bits_to_f32(arow[p]);
        uint8_t wb = wrow[p >> 1];
        int q = (p & 1u) ? ((wb >> 4) & 0x0F) : (wb & 0x0F);
        size_t zi = (size_t)col * ng + (p / gs);
        int zv = (zi & 1u) ? ((z[zi >> 1] >> 4) & 0x0F) : (z[zi >> 1] & 0x0F);
        _Float16 sv;
        memcpy(&sv, &sc[zi], sizeof sv);
        double term = (double)av * (double)(sv * (_Float16)(q - zv));
        ref += term;
        mag += fabs(term);
    }
    check->reference = ref;
    check->tolerance = (double)k * u_acc * mag + u_out * fabs(ref);
    check->error = fabs((double)got - ref);
    check->pass = isfinite(got) && check->error <= check->tolerance;
}

static void check_entries(const qgemm_vs_state *st, int side, int *pass,
                          char *text, size_t size)
{
    uint64_t index[QGEMM_CHECKS];
    bm_apple_sample_indices(st->m, st->n, 0x67u, index, QGEMM_CHECKS);
    const uint16_t *cp = st->c[side].contents;
    uint64_t failed = 0;
    double worst = 0.0;
    double worst_tol = 0.0;
    for (size_t e = 0; e < QGEMM_CHECKS; e++) {
        uint64_t row = index[e] / st->n;
        uint64_t col = index[e] % st->n;
        float got = f16_bits_to_f32(cp[row * st->n + col]);
        bm_apple_float_check chk;
        check_dot_w4(st, side, row, col, got, BM_APPLE_U_F32, BM_APPLE_U_F16,
                     &chk);
        failed += (uint64_t)!chk.pass;
        if (chk.error >= worst) {
            worst = chk.error;
            worst_tol = chk.tolerance;
        }
    }
    *pass = failed == 0;
    double gns = side == VS_BASE ? st->base_gpu_ns : st->ours_gpu_ns;
    if (gns > 0.0) {
        snprintf(text, size,
                 "sampled=%d failed=%llu bound=acc_f32 max_err=%.3g "
                 "tol=%.3g gpu_ns=%.1f",
                 QGEMM_CHECKS, (unsigned long long)failed, worst, worst_tol,
                 gns);
    } else {
        snprintf(text, size,
                 "sampled=%d failed=%llu bound=acc_f32 max_err=%.3g tol=%.3g",
                 QGEMM_CHECKS, (unsigned long long)failed, worst, worst_tol);
    }
}

static void prove_check_fails(qgemm_vs_state *st, int side, int *pass,
                              char *text, size_t size)
{
    uint16_t *cp = st->c[side].contents;
    uint16_t kept = cp[0];
    bm_apple_float_check loose;
    check_dot_w4(st, side, 0, 0, f16_bits_to_f32(kept), BM_APPLE_U_F16,
                 BM_APPLE_U_F16, &loose);
    cp[0] = f32_to_f16_bits(
        (float)(loose.reference + 2.0 * loose.tolerance + 1.0));
    int corrupted_pass = 0;
    char tmp[160];
    check_entries(st, side, &corrupted_pass, tmp, sizeof tmp);
    cp[0] = kept;
    if (corrupted_pass) {
        *pass = 0;
        snprintf(text, size, "check accepted entry (0, 0) outside its bound");
    }
}

// Full-matrix 1024^3 exact integer probe across 3 splits (balanced, aligned,
// odd) verifying every one of the 1,048,576 output entries bit for bit.
static bm_status check_exact_hetero_1024(uint32_t gs, char *text, size_t size,
                                         char *message, size_t message_size)
{
    const uint32_t s = QGEMM_EXACT_SIDE;
    const size_t elems = (size_t)s * s;
    id<MTLBuffer> ab = new_shared(elems * 2u);
    id<MTLBuffer> wb = new_shared(bm_qgemm_w_bytes(s, s));
    id<MTLBuffer> sb = new_shared(bm_qgemm_scales_count(s, s, gs) * 2u);
    id<MTLBuffer> zb = new_shared(bm_qgemm_zeros_bytes(s, s, gs));
    id<MTLBuffer> cb = new_shared(elems * 2u);
    float *fa = malloc(elems * sizeof(float));
    float *fw = malloc(elems * sizeof(float));
    float *want = malloc(elems * sizeof(float));
    if (!ab || !wb || !sb || !zb || !cb || !fa || !fw || !want) {
        free(fa);
        free(fw);
        free(want);
        snprintf(message, message_size,
                 "cannot allocate 1024^3 exact hetero probe buffers");
        return BM_ERR_MEMORY;
    }
    uint32_t rng = 0x671024u;
    uint16_t *ap = ab.contents;
    uint8_t *wp = wb.contents;
    uint16_t *sp = sb.contents;
    uint8_t *zp = zb.contents;
    for (size_t i = 0; i < elems; i++) {
        int av = (int)(xorshift32(&rng) % 3u) - 1;
        ap[i] = f32_to_f16_bits((float)av);
        fa[i] = (float)av;
    }
    for (size_t i = 0; i < bm_qgemm_w_bytes(s, s); i++) {
        uint8_t q0 = (uint8_t)(xorshift32(&rng) % 3u);
        uint8_t q1 = (uint8_t)(xorshift32(&rng) % 3u);
        wp[i] = (uint8_t)(q0 | (q1 << 4));
    }
    for (size_t i = 0; i < bm_qgemm_scales_count(s, s, gs); i++) {
        sp[i] = f32_to_f16_bits(1.0f);
    }
    memset(zp, 0x11u, bm_qgemm_zeros_bytes(s, s, gs));
    // Every weight is (q - 1) in {-1, 0, +1}, so every partial sum lies in
    // [-1024, +1024] and is exact in both float32 and binary16!
    for (uint32_t r = 0; r < s; r++) {
        for (uint32_t c = 0; c < s; c++) {
            uint8_t b = wp[(size_t)r * (s / 2u) + (c / 2u)];
            int q = (c & 1u) ? ((b >> 4) & 0x0F) : (b & 0x0F);
            fw[(size_t)r * s + c] = (float)(q - 1);
        }
    }
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, (int)s, (int)s, (int)s,
                1.0f, fa, (int)s, fw, (int)s, 0.0f, want, (int)s);
    free(fa);
    free(fw);

    bm_qgemm_hetero *het = NULL;
    bm_status status = bm_qgemm_hetero_create(
        qgemm_device, qgemm_queue, s, s, s, gs, 1, &het, message, message_size);
    uint64_t diff = 0;
    uint32_t ran_splits[3] = {0, 0, 0};
    const uint32_t req_splits[3] = {BM_QGEMM_HETERO_BALANCE, 384u, 641u};
    for (int i = 0; status == BM_OK && i < 3; i++) {
        memset(cb.contents, 0, elems * 2u);
        bm_qgemm_hetero_call call = {0};
        status = bm_qgemm_hetero_run(het, ab, wb, sb, zb, cb, req_splits[i],
                                     &call);
        ran_splits[i] = call.gpu_rows;
        if (status == BM_OK) {
            const uint16_t *got = cb.contents;
            for (size_t e = 0; e < elems; e++) {
                diff += (got[e] != f32_to_f16_bits(want[e]));
            }
        }
    }
    bm_qgemm_hetero_free(het);
    free(want);
    if (status != BM_OK) {
        return status;
    }
    snprintf(text, size, "; exact %u^3 splits=%u,%u,%u diff=%llu", s,
             ran_splits[0], ran_splits[1], ran_splits[2],
             (unsigned long long)diff);
    return diff == 0 ? BM_OK : BM_ERR_MISMATCH;
}

static int cmp_double(const void *a, const void *b)
{
    double x = *(const double *)a;
    double y = *(const double *)b;
    return (x > y) - (x < y);
}

static bm_status trial_base(qgemm_vs_state *st, qgemm_base_id cand,
                            double *wall_ns_out, double *gpu_ns_out)
{
    uint64_t warmed = 0;
    for (int w = 0; w < 3 || warmed < QGEMM_TRIAL_WARM_NS; w++) {
        uint64_t t0 = bm_cpu_now_ns();
        bm_status status = run_base_once(st, cand, NULL);
        if (status != BM_OK) {
            return status;
        }
        uint64_t dt = bm_cpu_now_ns() - t0;
        warmed += dt > 0 ? dt : 1;
        if (w >= 64) {
            break;
        }
    }
    double walls[QGEMM_TRIAL_SAMPLES];
    double gpus[QGEMM_TRIAL_SAMPLES];
    for (int i = 0; i < QGEMM_TRIAL_SAMPLES; i++) {
        double gns = 0.0;
        uint64_t t0 = bm_cpu_now_ns();
        bm_status status = run_base_once(st, cand, &gns);
        if (status != BM_OK) {
            return status;
        }
        walls[i] = (double)(bm_cpu_now_ns() - t0);
        gpus[i] = gns;
    }
    qsort(walls, QGEMM_TRIAL_SAMPLES, sizeof walls[0], cmp_double);
    qsort(gpus, QGEMM_TRIAL_SAMPLES, sizeof gpus[0], cmp_double);
    *wall_ns_out = walls[QGEMM_TRIAL_SAMPLES / 2];
    *gpu_ns_out = gpus[QGEMM_TRIAL_SAMPLES / 2];
    return BM_OK;
}

static bm_status trial_ours_gpu(qgemm_vs_state *st, int use_event,
                                double *wall_ns_out, double *gpu_ns_out)
{
    uint64_t warmed = 0;
    for (int w = 0; w < 3 || warmed < QGEMM_TRIAL_WARM_NS; w++) {
        uint64_t t0 = bm_cpu_now_ns();
        bm_status status = run_ours_gpu_once(st, use_event, NULL);
        if (status != BM_OK) {
            return status;
        }
        uint64_t dt = bm_cpu_now_ns() - t0;
        warmed += dt > 0 ? dt : 1;
        if (w >= 64) {
            break;
        }
    }
    double walls[QGEMM_TRIAL_SAMPLES];
    double gpus[QGEMM_TRIAL_SAMPLES];
    for (int i = 0; i < QGEMM_TRIAL_SAMPLES; i++) {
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
    qsort(walls, QGEMM_TRIAL_SAMPLES, sizeof walls[0], cmp_double);
    *wall_ns_out = walls[QGEMM_TRIAL_SAMPLES / 2];
    if (gpu_ns_out != NULL) {
        qsort(gpus, QGEMM_TRIAL_SAMPLES, sizeof gpus[0], cmp_double);
        *gpu_ns_out = gpus[QGEMM_TRIAL_SAMPLES / 2];
    }
    return BM_OK;
}

static bm_status trial_ours_hetero(qgemm_vs_state *st, double *gpu_ns_out)
{
    uint64_t warmed = 0;
    for (int w = 0; w < 5 || warmed < QGEMM_TRIAL_WARM_NS; w++) {
        uint64_t t0 = bm_cpu_now_ns();
        bm_status status = bm_qgemm_hetero_run(
            st->hetero, st->a[VS_OURS], st->w[VS_OURS], st->s[VS_OURS],
            st->z[VS_OURS], st->c[VS_OURS], BM_QGEMM_HETERO_BALANCE, NULL);
        if (status != BM_OK) {
            return status;
        }
        uint64_t dt = bm_cpu_now_ns() - t0;
        warmed += dt > 0 ? dt : 1;
        if (w >= 64) {
            break;
        }
    }
    double gpus[QGEMM_TRIAL_SAMPLES];
    for (int i = 0; i < QGEMM_TRIAL_SAMPLES; i++) {
        bm_qgemm_hetero_call call = {0};
        bm_status status = bm_qgemm_hetero_run(
            st->hetero, st->a[VS_OURS], st->w[VS_OURS], st->s[VS_OURS],
            st->z[VS_OURS], st->c[VS_OURS], BM_QGEMM_HETERO_BALANCE, &call);
        if (status != BM_OK) {
            return status;
        }
        gpus[i] = (double)call.gpu_ns;
    }
    qsort(gpus, QGEMM_TRIAL_SAMPLES, sizeof gpus[0], cmp_double);
    if (gpu_ns_out != NULL) {
        *gpu_ns_out = gpus[QGEMM_TRIAL_SAMPLES / 2];
    }
    return BM_OK;
}

bm_status vs_qgemm_prepare(const vs_request *request, vs_pair *pair,
                           char *message, size_t message_size)
{
    if (request == NULL || pair == NULL) {
        return BM_ERR_ARG;
    }
    qgemm_vs_kind kind;
    if (strcmp(request->name, "gpu.w4a16") == 0) {
        kind = QGEMM_VS_GPU;
    } else if (strcmp(request->name, "sme.w4a16") == 0) {
        kind = QGEMM_VS_SME;
    } else if (strcmp(request->name, "gemm.hetero.w4a16") == 0) {
        kind = QGEMM_VS_HETERO;
    } else {
        snprintf(message, message_size, "unknown W4A16 case '%s'",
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
    const uint32_t gs = selected_group_size();
    if (m == 0 || n == 0 || k == 0 || m > (1u << 24) || n > (1u << 24) ||
        k > (1u << 24) || (k % gs) != 0) {
        snprintf(message, message_size,
                 "%s: invalid dims or K not divisible by group_size=%u",
                 request->name, gs);
        return BM_ERR_ARG;
    }
    pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
    bm_status status = open_metal(message, message_size);
    if (status != BM_OK) {
        return status;
    }

    qgemm_vs_state *st = calloc(1, sizeof *st);
    if (st == NULL) {
        snprintf(message, message_size, "%s: out of memory", request->name);
        return BM_ERR_MEMORY;
    }
    st->kind = kind;
    st->m = (uint32_t)m;
    st->n = (uint32_t)n;
    st->k = (uint32_t)k;
    st->gs = gs;
    st->ng = (uint32_t)(k / gs);
    st->corrupt = request->corrupt;

    const size_t a_bytes = (size_t)m * k * 2u;
    const size_t w_bytes = bm_qgemm_w_bytes(n, k);
    const size_t s_bytes = bm_qgemm_scales_count(n, k, gs) * 2u;
    const size_t z_bytes = bm_qgemm_zeros_bytes(n, k, gs);
    const size_t c_bytes = (size_t)m * n * 2u;

    for (int side = 0; side < 2; side++) {
        st->a[side] = new_shared(a_bytes);
        st->w[side] = new_shared(w_bytes);
        st->s[side] = new_shared(s_bytes);
        st->z[side] = new_shared(z_bytes);
        st->c[side] = new_shared(c_bytes);
        if (!st->a[side] || !st->w[side] || !st->s[side] || !st->z[side] ||
            !st->c[side]) {
            qgemm_release(st);
            snprintf(message, message_size, "%s: cannot allocate Metal buffers",
                     request->name);
            return BM_ERR_MEMORY;
        }
    }

    fill_inputs(st->a[VS_OURS].contents, st->w[VS_OURS].contents,
                st->s[VS_OURS].contents, st->z[VS_OURS].contents, st->m, st->n,
                st->k, st->gs);
    memcpy(st->a[VS_BASE].contents, st->a[VS_OURS].contents, a_bytes);
    memcpy(st->w[VS_BASE].contents, st->w[VS_OURS].contents, w_bytes);
    memcpy(st->s[VS_BASE].contents, st->s[VS_OURS].contents, s_bytes);
    memcpy(st->z[VS_BASE].contents, st->z[VS_OURS].contents, z_bytes);
    memset(st->c[VS_OURS].contents, 0, c_bytes);
    memset(st->c[VS_BASE].contents, 0, c_bytes);

    // Build both MPSGraph formulations (0: A@W^T, 1: (W@A^T)^T) over VS_BASE.
    MPSGraphCompilationDescriptor *comp0 = [MPSGraphCompilationDescriptor new];
    comp0.optimizationLevel = MPSGraphOptimizationLevel0;
    st->exec_l0 = [MPSGraphExecutionDescriptor new];
    st->exec_l0.compilationDescriptor = comp0;

    for (int gi = 0; gi < 2; gi++) {
        MPSGraph *g = [MPSGraph new];
        MPSGraphTensor *at = [g placeholderWithShape:@[ @(m), @(k) ]
                                            dataType:MPSDataTypeFloat16
                                                name:nil];
        MPSGraphTensor *wt = [g placeholderWithShape:@[ @(n), @(k) ]
                                            dataType:MPSDataTypeUInt4
                                                name:nil];
        MPSGraphTensor *st_t = [g placeholderWithShape:@[ @(n), @(st->ng) ]
                                              dataType:MPSDataTypeFloat16
                                                  name:nil];
        MPSGraphTensor *zt = [g placeholderWithShape:@[ @(n), @(st->ng) ]
                                            dataType:MPSDataTypeUInt4
                                                name:nil];
        MPSGraphTensor *wd = [g dequantizeTensor:wt
                                     scaleTensor:st_t
                                 zeroPointTensor:zt
                                        dataType:MPSDataTypeFloat16
                                            name:nil];
        MPSGraphTensor *ct = nil;
        if (gi == 0) {
            MPSGraphTensor *wtr = [g transposeTensor:wd
                                           dimension:0
                                       withDimension:1
                                                name:nil];
            ct = [g matrixMultiplicationWithPrimaryTensor:at
                                          secondaryTensor:wtr
                                                     name:nil];
        } else {
            MPSGraphTensor *atr = [g transposeTensor:at
                                           dimension:0
                                       withDimension:1
                                                name:nil];
            MPSGraphTensor *ctr =
                [g matrixMultiplicationWithPrimaryTensor:wd
                                         secondaryTensor:atr
                                                    name:nil];
            ct = [g transposeTensor:ctr dimension:0 withDimension:1 name:nil];
        }
        st->graph[gi] = g;
        st->feeds[gi] = @{
            at : [[MPSGraphTensorData alloc]
                initWithMTLBuffer:st->a[VS_BASE]
                            shape:@[ @(m), @(k) ]
                         dataType:MPSDataTypeFloat16],
            wt : [[MPSGraphTensorData alloc]
                initWithMTLBuffer:st->w[VS_BASE]
                            shape:@[ @(n), @(k) ]
                         dataType:MPSDataTypeUInt4],
            st_t : [[MPSGraphTensorData alloc]
                initWithMTLBuffer:st->s[VS_BASE]
                            shape:@[ @(n), @(st->ng) ]
                         dataType:MPSDataTypeFloat16],
            zt : [[MPSGraphTensorData alloc]
                initWithMTLBuffer:st->z[VS_BASE]
                            shape:@[ @(n), @(st->ng) ]
                         dataType:MPSDataTypeUInt4],
        };
        st->results[gi] = @{
            ct : [[MPSGraphTensorData alloc]
                initWithMTLBuffer:st->c[VS_BASE]
                            shape:@[ @(m), @(n) ]
                         dataType:MPSDataTypeFloat16],
        };
    }

    // Prepare ours.
    if (kind == QGEMM_VS_GPU) {
        status = bm_gpu_qgemm_create(qgemm_device, qgemm_queue, &st->gpu,
                                     message, message_size);
        if (status == BM_OK) {
            status = bm_gpu_qgemm_prepare(st->gpu, st->m, st->n, st->k, st->gs,
                                          1, message, message_size);
        }
        if (status == BM_OK) {
            double w_wait = INFINITY, w_ev = INFINITY;
            status = trial_ours_gpu(st, 0, &w_wait, &st->ours_gpu_ns);
            if (status == BM_OK) {
                status = trial_ours_gpu(st, 1, &w_ev, NULL);
            }
            if (status == BM_OK) {
                st->ours_use_event = (w_ev < w_wait) ? 1 : 0;
                memset(st->c[VS_OURS].contents, 0, c_bytes);
                status = run_ours_once(st);
            }
        }
    } else if (kind == QGEMM_VS_HETERO) {
        status = bm_qgemm_hetero_create(qgemm_device, qgemm_queue, st->m, st->n,
                                        st->k, st->gs, 1, &st->hetero, message,
                                        message_size);
        if (status == BM_OK) {
            status = trial_ours_hetero(st, &st->ours_gpu_ns);
        }
        if (status == BM_OK) {
            memset(st->c[VS_OURS].contents, 0, c_bytes);
            status = run_ours_once(st);
        }
    } else {
        status = run_ours_once(st);
    }

    if (status != BM_OK) {
        qgemm_release(st);
        if (message[0] == '\0') {
            snprintf(message, message_size, "%s: ours failed: %s",
                     request->name, bm_status_str(status));
        }
        return status;
    }

    // Check ours.
    check_entries(st, VS_OURS, &pair->check_pass[VS_OURS], pair->check[VS_OURS],
                  sizeof pair->check[VS_OURS]);
    if (pair->check_pass[VS_OURS]) {
        prove_check_fails(st, VS_OURS, &pair->check_pass[VS_OURS],
                          pair->check[VS_OURS], sizeof pair->check[VS_OURS]);
    }

    // Full-matrix 1024^3 exact 3-split probe for gemm.hetero.w4a16 on canonical
    // prefill sizes (1024^3, 2048^3, or 2048x4096x4096).
    if (kind == QGEMM_VS_HETERO && pair->check_pass[VS_OURS] &&
        ((m == 1024 && n == 1024 && k == 1024) ||
         (m == 2048 && n == 2048 && k == 2048) ||
         (m == 2048 && n == 4096 && k == 4096))) {
        char probe_txt[80] = "";
        bm_status pst = check_exact_hetero_1024(st->gs, probe_txt,
                                                sizeof probe_txt, message,
                                                message_size);
        size_t u = strlen(pair->check[VS_OURS]);
        if (u < sizeof pair->check[VS_OURS]) {
            snprintf(pair->check[VS_OURS] + u,
                     sizeof pair->check[VS_OURS] - u, "%s", probe_txt);
        }
        if (pst != BM_OK) {
            pair->check_pass[VS_OURS] = 0;
        }
    }

    // Race all 4 Apple MPSGraph formulations and keep Apple's fastest passing.
    qgemm_base_id best = QGEMM_BASE_AWT_L1;
    int have_best = 0;
    double best_ns = INFINITY;
    double best_gpu_ns = 0.0;
    size_t used = 0;
    pair->trials[0] = '\0';
    for (int ci = 0; ci < QGEMM_BASE_COUNT; ci++) {
        qgemm_base_id cand = (qgemm_base_id)ci;
        memset(st->c[VS_BASE].contents, 0, c_bytes);
        status = run_base_once(st, cand, NULL);
        if (status != BM_OK) {
            qgemm_release(st);
            snprintf(message, message_size, "%s: %s failed: %s", request->name,
                     qgemm_base_names[ci], bm_status_str(status));
            return status;
        }
        int cpass = 0;
        char ctxt[sizeof pair->check[0]];
        check_entries(st, VS_BASE, &cpass, ctxt, sizeof ctxt);
        double wns = INFINITY, gns = 0.0;
        if (cpass) {
            status = trial_base(st, cand, &wns, &gns);
            if (status != BM_OK) {
                qgemm_release(st);
                snprintf(message, message_size, "%s: %s trial failed: %s",
                         request->name, qgemm_base_names[ci],
                         bm_status_str(status));
                return status;
            }
        }
        if (used < sizeof pair->trials) {
            used += (size_t)snprintf(pair->trials + used,
                                     sizeof pair->trials - used, "%s%s=%.4g",
                                     ci == 0 ? "" : " ", qgemm_base_names[ci],
                                     wns);
        }
        if (!have_best || wns < best_ns) {
            best = cand;
            have_best = 1;
            best_ns = wns;
            best_gpu_ns = gns;
        }
    }
    st->base = best;
    st->base_gpu_ns = best_gpu_ns;
    memset(st->c[VS_BASE].contents, 0, c_bytes);
    status = run_base_once(st, best, NULL);
    if (status != BM_OK) {
        qgemm_release(st);
        return status;
    }
    check_entries(st, VS_BASE, &pair->check_pass[VS_BASE], pair->check[VS_BASE],
                  sizeof pair->check[VS_BASE]);
    if (pair->check_pass[VS_BASE]) {
        prove_check_fails(st, VS_BASE, &pair->check_pass[VS_BASE],
                          pair->check[VS_BASE], sizeof pair->check[VS_BASE]);
    }

    // Optional --corrupt negative probe: inject NaN into side's (0, 0) and
    // re-check so bm vs must report check=FAIL and exit 1.
    if (st->corrupt == VS_OURS || st->corrupt == VS_BASE) {
        int side = st->corrupt;
        uint16_t *cp = st->c[side].contents;
        cp[0] = 0x7e00u; // binary16 quiet NaN
        check_entries(st, side, &pair->check_pass[side], pair->check[side],
                      sizeof pair->check[side]);
    }

    pair->state = st;
    pair->sample = qgemm_sample;
    pair->release = qgemm_release;
    pair->bytes = (double)(a_bytes + w_bytes + s_bytes + z_bytes + c_bytes);
    pair->flops = 2.0 * (double)m * (double)n * (double)k;
    pair->calls = 1u;
    snprintf(pair->base_call, sizeof pair->base_call, "%s",
             qgemm_base_names[best]);
    return BM_OK;
}
