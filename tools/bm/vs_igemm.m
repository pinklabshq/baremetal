// SPDX-License-Identifier: Apache-2.0
#define ACCELERATE_NEW_LAPACK
#import <Accelerate/Accelerate.h>
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <MetalPerformanceShaders/MetalPerformanceShaders.h>

#include <math.h>
#include <pthread/qos.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "apple_gap.h"
#include "gemm_plan.h"
#include "gpu_gemm.h"
#include "sgemm_hetero.h"
#include "vs.h"

#include <baremetal/sme.h>
#include <baremetal/status.h>
#include <baremetal/timing.h>

#define IGEMM_CHECKS 256
#define IGEMM_EXACT_SIDE 2048u
#define IGEMM_TRIAL_SAMPLES 5
#define IGEMM_TRIAL_WARM_NS 15000000ull
#define IGEMM_SPIN_TIMEOUT_NS 10000000000ull
#define IGEMM_GPU_BAND 4u

typedef enum igemm_kind {
    IGEMM_SME = 0,
    IGEMM_GPU = 1,
    IGEMM_HETERO = 2,
} igemm_kind;

typedef enum igemm_base {
    IGEMM_BASE_WAIT = 0,
    IGEMM_BASE_EVENT = 1,
    IGEMM_BASE_COUNT = 2,
} igemm_base;

static const char *const igemm_base_names[IGEMM_BASE_COUNT] = {
    "mps.i8.wait",
    "mps.i8.event",
};

static id<MTLDevice> igemm_device;
static id<MTLCommandQueue> igemm_queue;
static id<MTLSharedEvent> igemm_event;
static uint64_t igemm_signals;

typedef struct igemm_state {
    igemm_kind kind;
    uint32_t m;
    uint32_t n;
    uint32_t k;
    int corrupt;
    igemm_base base;
    igemm_base ours_wait;
    // Host pointers for ours (owned and freed for IGEMM_SME; aliases into
    // ours_buf_* shared Metal buffers for IGEMM_GPU and IGEMM_HETERO).
    int8_t *ours_a;
    int8_t *ours_b;
    float *ours_c;
    // Metal shared buffers and engine/pipelines for IGEMM_GPU and IGEMM_HETERO.
    id<MTLBuffer> ours_buf_a;
    id<MTLBuffer> ours_buf_b;
    id<MTLBuffer> ours_buf_c;
    bm_gemm_plan plan;
    id<MTLComputePipelineState> pipelines[BM_GEMM_PASS_MAX];
    id<MTLComputePipelineState> reduce;
    id<MTLBuffer> scratch;
    bm_hetero *hetero;
    // Separate Metal shared buffers for base (MPS GPU) with padded rowBytes.
    id<MTLBuffer> mps_a;
    id<MTLBuffer> mps_b;
    id<MTLBuffer> mps_c;
    NSUInteger row_a;
    NSUInteger row_b;
    NSUInteger row_c;
    MPSMatrix *left;
    MPSMatrix *right;
    MPSMatrix *result;
    MPSMatrixMultiplication *mps;
    double gpu_median_ns;
    double ours_gpu_median_ns;
} igemm_state;

static bm_status open_metal(char *message, size_t message_size)
{
    if (igemm_device != nil) {
        return BM_OK;
    }
    id<MTLDevice> device = MTLCreateSystemDefaultDevice();
    if (device == nil) {
        snprintf(message, message_size, "this machine has no Metal device");
        return BM_ERR_METAL;
    }
    id<MTLCommandQueue> queue = [device newCommandQueue];
    id<MTLSharedEvent> event = [device newSharedEvent];
    if (queue == nil || event == nil) {
        snprintf(message, message_size,
                 "Metal refused the command queue or shared event");
        return BM_ERR_METAL;
    }
    igemm_device = device;
    igemm_queue = queue;
    igemm_event = event;
    return BM_OK;
}

static void *alloc_aligned(size_t bytes)
{
    void *ptr = NULL;
    size_t sz = bytes > 0 ? bytes : 64;
    if (posix_memalign(&ptr, 4096, sz) != 0) {
        return NULL;
    }
    return ptr;
}

// Deterministic int8 values in [-16, 15]. Even at k = 16384, |sum| <= 16384 *
// 256 = 4,194,304 < 2^24, so every float32 output entry is mathematically exact
// with zero rounding error.
static void fill_exact_i8(int8_t *dst, size_t count, uint32_t seed)
{
    uint32_t state = seed != 0 ? seed : 1u;
    for (size_t i = 0; i < count; i++) {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        dst[i] = (int8_t)((int)(state & 31u) - 16);
    }
}

static bm_status run_mps_once(const igemm_state *state, igemm_base mode,
                              double *gpu_ns_out)
{
    @autoreleasepool {
        id<MTLCommandBuffer> cb = [igemm_queue commandBuffer];
        if (cb == nil) {
            return BM_ERR_METAL;
        }
        [state->mps encodeToCommandBuffer:cb
                               leftMatrix:state->left
                              rightMatrix:state->right
                             resultMatrix:state->result];
        if (mode == IGEMM_BASE_EVENT) {
            uint64_t val = ++igemm_signals;
            [cb encodeSignalEvent:igemm_event value:val];
            [cb commit];
            uint64_t deadline = bm_cpu_now_ns() + IGEMM_SPIN_TIMEOUT_NS;
            while (igemm_event.signaledValue < val) {
                if (bm_cpu_now_ns() > deadline) {
                    [igemm_event waitUntilSignaledValue:val timeoutMS:1000];
                    if (igemm_event.signaledValue < val) {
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

static bm_status run_ours_gpu_once(const igemm_state *state, igemm_base mode,
                                   double *gpu_ns_out)
{
    @autoreleasepool {
        id<MTLCommandBuffer> cb = [igemm_queue commandBuffer];
        if (cb == nil) {
            return BM_ERR_METAL;
        }
        id<MTLComputeCommandEncoder> enc =
            state->plan.concurrent
                ? [cb computeCommandEncoderWithDispatchType:
                          MTLDispatchTypeConcurrent]
                : [cb computeCommandEncoder];
        if (enc == nil) {
            return BM_ERR_METAL;
        }
        bm_gemm_encode_split(enc, state->pipelines, state->reduce, &state->plan,
                             state->ours_buf_a, state->ours_buf_b,
                             state->ours_buf_c, state->scratch);
        [enc endEncoding];
        if (mode == IGEMM_BASE_EVENT) {
            uint64_t val = ++igemm_signals;
            [cb encodeSignalEvent:igemm_event value:val];
            [cb commit];
            uint64_t deadline = bm_cpu_now_ns() + IGEMM_SPIN_TIMEOUT_NS;
            while (igemm_event.signaledValue < val) {
                if (bm_cpu_now_ns() > deadline) {
                    [igemm_event waitUntilSignaledValue:val timeoutMS:1000];
                    if (igemm_event.signaledValue < val) {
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

static bm_status igemm_sample(void *ctx, int side, uint32_t calls, uint64_t *ns)
{
    igemm_state *state = ctx;
    @autoreleasepool {
        uint64_t begin = bm_cpu_now_ns();
        for (uint32_t i = 0; i < calls; i++) {
            bm_status status;
            if (side == VS_OURS) {
                if (state->kind == IGEMM_GPU) {
                    status = run_ours_gpu_once(state, state->ours_wait, NULL);
                } else if (state->kind == IGEMM_HETERO) {
                    status = bm_igemm_f32_hetero(
                        state->hetero, state->ours_buf_a, state->ours_buf_b,
                        state->ours_buf_c, BM_HETERO_BALANCE, NULL);
                } else {
                    status = bm_sme_igemm_f32(state->m, state->n, state->k,
                                              state->ours_a, state->ours_b,
                                              state->ours_c, 0);
                }
            } else {
                status = run_mps_once(state, state->base, NULL);
            }
            if (status != BM_OK) {
                return status;
            }
        }
        *ns = bm_cpu_now_ns() - begin;
    }
    return BM_OK;
}

static void igemm_release(void *ctx)
{
    igemm_state *state = ctx;
    if (state == NULL) {
        return;
    }
    if (state->kind == IGEMM_SME) {
        free(state->ours_a);
        free(state->ours_b);
        free(state->ours_c);
    }
    bm_hetero_free(state->hetero);
    state->ours_buf_a = nil;
    state->ours_buf_b = nil;
    state->ours_buf_c = nil;
    for (uint32_t p = 0; p < BM_GEMM_PASS_MAX; p++) {
        state->pipelines[p] = nil;
    }
    state->reduce = nil;
    state->scratch = nil;
    state->mps_a = nil;
    state->mps_b = nil;
    state->mps_c = nil;
    state->left = nil;
    state->right = nil;
    state->result = nil;
    state->mps = nil;
    free(state);
}

static float c_at(const igemm_state *state, int side, uint64_t row,
                  uint64_t col)
{
    if (side == VS_OURS) {
        return state->ours_c[row * state->n + col];
    }
    const uint8_t *base = state->mps_c.contents;
    return ((const float *)(base + row * state->row_c))[col];
}

static void c_set(const igemm_state *state, int side, uint64_t row,
                  uint64_t col, float value)
{
    if (side == VS_OURS) {
        state->ours_c[row * state->n + col] = value;
        return;
    }
    uint8_t *base = state->mps_c.contents;
    ((float *)(base + row * state->row_c))[col] = value;
}

static int64_t exact_dot(const igemm_state *state, int side, uint64_t row,
                         uint64_t col)
{
    const uint32_t k = state->k;
    int64_t sum = 0;
    if (side == VS_OURS) {
        const int8_t *arow = state->ours_a + row * k;
        const int8_t *bcol = state->ours_b + col;
        for (uint32_t p = 0; p < k; p++) {
            sum += (int64_t)arow[p] * (int64_t)bcol[(size_t)p * state->n];
        }
        return sum;
    }
    const int8_t *arow = (const int8_t *)state->mps_a.contents + row * state->row_a;
    const int8_t *bbase = (const int8_t *)state->mps_b.contents + col;
    for (uint32_t p = 0; p < k; p++) {
        sum += (int64_t)arow[p] * (int64_t)bbase[(size_t)p * state->row_b];
    }
    return sum;
}

static void check_entries(const igemm_state *state, int side, int *pass,
                          char *text, size_t size)
{
    uint64_t index[IGEMM_CHECKS];
    bm_apple_sample_indices(state->m, state->n, 0x63u, index, IGEMM_CHECKS);
    uint64_t failed = 0;
    for (size_t e = 0; e < IGEMM_CHECKS; e++) {
        uint64_t row = index[e] / state->n;
        uint64_t col = index[e] % state->n;
        float got = c_at(state, side, row, col);
        float want = (float)exact_dot(state, side, row, col);
        if (memcmp(&got, &want, sizeof(float)) != 0) {
            failed++;
        }
    }
    *pass = failed == 0;
    if (side == VS_BASE && state->gpu_median_ns > 0.0) {
        snprintf(text, size, "exact sampled=%d failed=%llu gpu_ns=%.1f",
                 IGEMM_CHECKS, (unsigned long long)failed,
                 state->gpu_median_ns);
    } else if (side == VS_OURS && state->ours_gpu_median_ns > 0.0) {
        snprintf(text, size, "exact sampled=%d failed=%llu gpu_ns=%.1f",
                 IGEMM_CHECKS, (unsigned long long)failed,
                 state->ours_gpu_median_ns);
    } else {
        snprintf(text, size, "exact sampled=%d failed=%llu", IGEMM_CHECKS,
                 (unsigned long long)failed);
    }
}

static void prove_check_fails(const igemm_state *state, int side, int *pass,
                              char *text, size_t size)
{
    float kept = c_at(state, side, 0, 0);
    c_set(state, side, 0, 0, kept + 1.0f);
    int corrupted_pass = 0;
    char corrupted[160];
    check_entries(state, side, &corrupted_pass, corrupted, sizeof corrupted);
    c_set(state, side, 0, 0, kept);
    if (corrupted_pass) {
        *pass = 0;
        snprintf(text, size, "check accepted corrupted entry (0, 0)");
    }
}

// Full-matrix 2048^3 exact verification across all 4,194,304 elements against
// an independent exact float32 reference (every partial sum in [-524288,
// 524288] is exact in float32).
static bm_status check_exact_2048(const igemm_state *state, char *ours_text,
                                  size_t ours_size, char *base_text,
                                  size_t base_size, int *ours_pass,
                                  int *base_pass, char *message,
                                  size_t message_size)
{
    const uint32_t s = IGEMM_EXACT_SIDE;
    const size_t elems = (size_t)s * s;
    float *fa = malloc(elems * sizeof(float));
    float *fb = malloc(elems * sizeof(float));
    float *want = malloc(elems * sizeof(float));
    if (fa == NULL || fb == NULL || want == NULL) {
        free(fa);
        free(fb);
        free(want);
        snprintf(message, message_size,
                 "cannot allocate buffers for 2048^3 exact probe");
        return BM_ERR_MEMORY;
    }
    for (size_t i = 0; i < elems; i++) {
        fa[i] = (float)state->ours_a[i];
        fb[i] = (float)state->ours_b[i];
    }
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, (int)s, (int)s,
                (int)s, 1.0f, fa, (int)s, fb, (int)s, 0.0f, want, (int)s);
    free(fa);
    free(fb);

    uint64_t ours_diff = 0;
    uint64_t base_diff = 0;
    char splits_text[64] = "";
    if (state->kind == IGEMM_HETERO) {
        static const uint32_t probe_splits[3] = {1024u, 700u, 1344u};
        size_t pos = 0;
        for (int sp = 0; sp < 3; sp++) {
            memset(state->ours_c, 0, elems * sizeof(float));
            bm_status st = bm_igemm_f32_hetero(
                state->hetero, state->ours_buf_a, state->ours_buf_b,
                state->ours_buf_c, probe_splits[sp], NULL);
            if (st != BM_OK) {
                free(want);
                snprintf(message, message_size,
                         "2048^3 hetero exact probe failed at split %u: %s",
                         probe_splits[sp], bm_status_str(st));
                return st;
            }
            for (size_t i = 0; i < elems; i++) {
                ours_diff +=
                    memcmp(&state->ours_c[i], &want[i], sizeof(float)) != 0;
            }
            if (pos < sizeof splits_text) {
                pos += (size_t)snprintf(splits_text + pos,
                                        sizeof splits_text - pos, "%s%u",
                                        sp == 0 ? "" : ",", probe_splits[sp]);
            }
        }
        // Leave ours_c holding a balanced call for any subsequent --corrupt.
        bm_status st = bm_igemm_f32_hetero(state->hetero, state->ours_buf_a,
                                           state->ours_buf_b, state->ours_buf_c,
                                           BM_HETERO_BALANCE, NULL);
        if (st != BM_OK) {
            free(want);
            return st;
        }
    } else {
        for (uint32_t r = 0; r < s; r++) {
            const float *wrow = want + (size_t)r * s;
            const float *orow = state->ours_c + (size_t)r * s;
            for (uint32_t j = 0; j < s; j++) {
                ours_diff += memcmp(&orow[j], &wrow[j], sizeof(float)) != 0;
            }
        }
    }
    for (uint32_t r = 0; r < s; r++) {
        const float *wrow = want + (size_t)r * s;
        const float *brow =
            (const float *)((const uint8_t *)state->mps_c.contents +
                            (size_t)r * state->row_c);
        for (uint32_t j = 0; j < s; j++) {
            base_diff += memcmp(&brow[j], &wrow[j], sizeof(float)) != 0;
        }
    }
    free(want);

    size_t u = strlen(ours_text);
    if (u < ours_size) {
        if (state->kind == IGEMM_HETERO) {
            snprintf(ours_text + u, ours_size - u,
                     "; exact %u^3 elements=%zu gpu_rows=%s "
                     "exact_mismatches=%llu",
                     s, elems, splits_text, (unsigned long long)ours_diff);
        } else {
            snprintf(ours_text + u, ours_size - u,
                     "; exact %u^3 elements=%zu exact_mismatches=%llu", s,
                     elems, (unsigned long long)ours_diff);
        }
    }
    u = strlen(base_text);
    if (u < base_size) {
        snprintf(base_text + u, base_size - u,
                 "; exact %u^3 exact_mismatches=%llu", s,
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

static int cmp_double(const void *a, const void *b)
{
    double x = *(const double *)a;
    double y = *(const double *)b;
    return (x > y) - (x < y);
}

static bm_status trial_mode(igemm_state *state, igemm_base mode,
                            double *wall_ns_out, double *gpu_ns_out)
{
    uint64_t warmed = 0;
    for (int w = 0; w < 3 || warmed < IGEMM_TRIAL_WARM_NS; w++) {
        uint64_t t0 = bm_cpu_now_ns();
        bm_status status = run_mps_once(state, mode, NULL);
        if (status != BM_OK) {
            return status;
        }
        uint64_t dt = bm_cpu_now_ns() - t0;
        warmed += dt > 0 ? dt : 1;
        if (w >= 256) {
            break;
        }
    }
    double walls[IGEMM_TRIAL_SAMPLES];
    double gpus[IGEMM_TRIAL_SAMPLES];
    for (int i = 0; i < IGEMM_TRIAL_SAMPLES; i++) {
        double gns = 0.0;
        uint64_t t0 = bm_cpu_now_ns();
        bm_status status =
            run_mps_once(state, mode, gpu_ns_out != NULL ? &gns : NULL);
        if (status != BM_OK) {
            return status;
        }
        walls[i] = (double)(bm_cpu_now_ns() - t0);
        gpus[i] = gns;
    }
    qsort(walls, IGEMM_TRIAL_SAMPLES, sizeof walls[0], cmp_double);
    *wall_ns_out = walls[IGEMM_TRIAL_SAMPLES / 2];
    if (gpu_ns_out != NULL) {
        qsort(gpus, IGEMM_TRIAL_SAMPLES, sizeof gpus[0], cmp_double);
        *gpu_ns_out = gpus[IGEMM_TRIAL_SAMPLES / 2];
    }
    return BM_OK;
}

static bm_status trial_ours_gpu(igemm_state *state, igemm_base mode,
                                double *wall_ns_out, double *gpu_ns_out)
{
    uint64_t warmed = 0;
    for (int w = 0; w < 3 || warmed < IGEMM_TRIAL_WARM_NS; w++) {
        uint64_t t0 = bm_cpu_now_ns();
        bm_status status = run_ours_gpu_once(state, mode, NULL);
        if (status != BM_OK) {
            return status;
        }
        uint64_t dt = bm_cpu_now_ns() - t0;
        warmed += dt > 0 ? dt : 1;
        if (w >= 256) {
            break;
        }
    }
    double walls[IGEMM_TRIAL_SAMPLES];
    double gpus[IGEMM_TRIAL_SAMPLES];
    for (int i = 0; i < IGEMM_TRIAL_SAMPLES; i++) {
        double gns = 0.0;
        uint64_t t0 = bm_cpu_now_ns();
        bm_status status =
            run_ours_gpu_once(state, mode, gpu_ns_out != NULL ? &gns : NULL);
        if (status != BM_OK) {
            return status;
        }
        walls[i] = (double)(bm_cpu_now_ns() - t0);
        gpus[i] = gns;
    }
    qsort(walls, IGEMM_TRIAL_SAMPLES, sizeof walls[0], cmp_double);
    *wall_ns_out = walls[IGEMM_TRIAL_SAMPLES / 2];
    if (gpu_ns_out != NULL) {
        qsort(gpus, IGEMM_TRIAL_SAMPLES, sizeof gpus[0], cmp_double);
        *gpu_ns_out = gpus[IGEMM_TRIAL_SAMPLES / 2];
    }
    return BM_OK;
}

static bm_status prepare_igemm_kind(const vs_request *request, igemm_kind kind,
                                    vs_pair *pair, char *message,
                                    size_t message_size)
{
    if (request == NULL || pair == NULL) {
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
    if (m == 0 || n == 0 || k == 0 || m > (1u << 24) || n > (1u << 24) ||
        k > (1u << 24)) {
        snprintf(message, message_size, "%s: dimension out of range",
                 request->name);
        return BM_ERR_ARG;
    }
    if (kind != IGEMM_GPU && !bm_sme_i8_present()) {
        snprintf(message, message_size,
                 "%s: CPU lacks SME2 int8 outer products", request->name);
        return BM_ERR_UNSUPPORTED;
    }
    pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
    bm_status status = open_metal(message, message_size);
    if (status != BM_OK) {
        return status;
    }

    igemm_state *state = calloc(1, sizeof *state);
    if (state == NULL) {
        snprintf(message, message_size, "%s: out of memory", request->name);
        return BM_ERR_MEMORY;
    }
    state->kind = kind;
    state->m = (uint32_t)m;
    state->n = (uint32_t)n;
    state->k = (uint32_t)k;
    state->corrupt = request->corrupt;
    state->base = IGEMM_BASE_WAIT;
    state->ours_wait = IGEMM_BASE_WAIT;

    if (kind == IGEMM_SME) {
        state->ours_a = alloc_aligned((size_t)m * k);
        state->ours_b = alloc_aligned((size_t)k * n);
        state->ours_c = alloc_aligned((size_t)m * n * sizeof(float));
    } else {
        state->ours_buf_a =
            [igemm_device newBufferWithLength:(size_t)m * k
                                      options:MTLResourceStorageModeShared];
        state->ours_buf_b =
            [igemm_device newBufferWithLength:(size_t)k * n
                                      options:MTLResourceStorageModeShared];
        state->ours_buf_c =
            [igemm_device newBufferWithLength:(size_t)m * n * sizeof(float)
                                      options:MTLResourceStorageModeShared];
        if (state->ours_buf_a != nil && state->ours_buf_b != nil &&
            state->ours_buf_c != nil) {
            state->ours_a = state->ours_buf_a.contents;
            state->ours_b = state->ours_buf_b.contents;
            state->ours_c = state->ours_buf_c.contents;
        }
    }

    state->row_a =
        [MPSMatrixDescriptor rowBytesForColumns:k dataType:MPSDataTypeInt8];
    state->row_b =
        [MPSMatrixDescriptor rowBytesForColumns:n dataType:MPSDataTypeInt8];
    state->row_c =
        [MPSMatrixDescriptor rowBytesForColumns:n dataType:MPSDataTypeFloat32];
    state->mps_a =
        [igemm_device newBufferWithLength:(size_t)m * state->row_a
                                  options:MTLResourceStorageModeShared];
    state->mps_b =
        [igemm_device newBufferWithLength:(size_t)k * state->row_b
                                  options:MTLResourceStorageModeShared];
    state->mps_c =
        [igemm_device newBufferWithLength:(size_t)m * state->row_c
                                  options:MTLResourceStorageModeShared];

    if (state->ours_a == NULL || state->ours_b == NULL ||
        state->ours_c == NULL || state->mps_a == nil || state->mps_b == nil ||
        state->mps_c == nil) {
        igemm_release(state);
        snprintf(message, message_size, "%s: cannot allocate matrix buffers",
                 request->name);
        return BM_ERR_MEMORY;
    }

    fill_exact_i8(state->ours_a, (size_t)m * k, 0x9e3779b9u);
    fill_exact_i8(state->ours_b, (size_t)k * n, 0x2545f491u);
    memset(state->ours_c, 0, (size_t)m * n * sizeof(float));

    memset(state->mps_a.contents, 0, (size_t)m * state->row_a);
    memset(state->mps_b.contents, 0, (size_t)k * state->row_b);
    memset(state->mps_c.contents, 0, (size_t)m * state->row_c);
    for (uint32_t r = 0; r < state->m; r++) {
        memcpy((int8_t *)state->mps_a.contents + (size_t)r * state->row_a,
               state->ours_a + (size_t)r * k, k);
    }
    for (uint32_t r = 0; r < state->k; r++) {
        memcpy((int8_t *)state->mps_b.contents + (size_t)r * state->row_b,
               state->ours_b + (size_t)r * n, n);
    }

    MPSMatrixDescriptor *da =
        [MPSMatrixDescriptor matrixDescriptorWithRows:m
                                              columns:k
                                             rowBytes:state->row_a
                                             dataType:MPSDataTypeInt8];
    MPSMatrixDescriptor *db =
        [MPSMatrixDescriptor matrixDescriptorWithRows:k
                                              columns:n
                                             rowBytes:state->row_b
                                             dataType:MPSDataTypeInt8];
    MPSMatrixDescriptor *dc =
        [MPSMatrixDescriptor matrixDescriptorWithRows:m
                                              columns:n
                                             rowBytes:state->row_c
                                             dataType:MPSDataTypeFloat32];
    state->left = [[MPSMatrix alloc] initWithBuffer:state->mps_a descriptor:da];
    state->right =
        [[MPSMatrix alloc] initWithBuffer:state->mps_b descriptor:db];
    state->result =
        [[MPSMatrix alloc] initWithBuffer:state->mps_c descriptor:dc];
    state->mps =
        [[MPSMatrixMultiplication alloc] initWithDevice:igemm_device
                                          transposeLeft:NO
                                         transposeRight:NO
                                             resultRows:m
                                          resultColumns:n
                                        interiorColumns:k
                                                  alpha:1.0
                                                   beta:0.0];
    if (state->left == nil || state->right == nil || state->result == nil ||
        state->mps == nil) {
        igemm_release(state);
        snprintf(message, message_size,
                 "%s: cannot create MPSMatrixMultiplication", request->name);
        return BM_ERR_METAL;
    }

    if (kind == IGEMM_GPU) {
        bm_gemm_tile tile = bm_gemm_choose(m, n, k, 1u);
        uint32_t block_rows = (uint32_t)((m + tile.bm - 1) / tile.bm);
        if (tile.swizzle < IGEMM_GPU_BAND && block_rows >= IGEMM_GPU_BAND) {
            bm_gemm_tile banded = tile;
            banded.swizzle = IGEMM_GPU_BAND;
            if (bm_gemm_tile_check(&banded, 1u) == BM_OK) {
                tile = banded;
            }
        }
        status = bm_gemm_plan_make(m, n, k, &tile, 1u, &state->plan);
        for (uint32_t p = 0; status == BM_OK && p < state->plan.pass_count;
             p++) {
            const bm_gemm_pass *pass = &state->plan.passes[p];
            unsigned variant =
                bm_gemm_pass_variant_dtype(&state->plan, pass, BM_GEMM_I8_F32);
            state->pipelines[p] = bm_gemm_pipeline_dtype(
                igemm_device, &pass->tile, BM_GEMM_I8_F32, variant, message,
                message_size);
            if (state->pipelines[p] == nil) {
                status = BM_ERR_METAL;
            }
        }
        size_t scratch_bytes = bm_gemm_scratch_bytes(&state->plan);
        if (status == BM_OK && scratch_bytes > 0) {
            state->reduce = bm_gemm_reduce_pipeline_dtype(
                igemm_device, BM_GEMM_I8_F32, message, message_size);
            state->scratch = [igemm_device
                newBufferWithLength:scratch_bytes
                            options:MTLResourceStorageModePrivate];
            if (state->reduce == nil || state->scratch == nil) {
                status = BM_ERR_METAL;
            }
        }
        if (status == BM_OK) {
            double our_wall[IGEMM_BASE_COUNT] = {INFINITY, INFINITY};
            status = trial_ours_gpu(state, IGEMM_BASE_WAIT,
                                    &our_wall[IGEMM_BASE_WAIT],
                                    &state->ours_gpu_median_ns);
            if (status == BM_OK) {
                status = trial_ours_gpu(state, IGEMM_BASE_EVENT,
                                        &our_wall[IGEMM_BASE_EVENT], NULL);
            }
            if (status == BM_OK) {
                state->ours_wait =
                    our_wall[IGEMM_BASE_EVENT] < our_wall[IGEMM_BASE_WAIT]
                        ? IGEMM_BASE_EVENT
                        : IGEMM_BASE_WAIT;
                memset(state->ours_c, 0, (size_t)m * n * sizeof(float));
                status = run_ours_gpu_once(state, state->ours_wait, NULL);
            }
        }
    } else if (kind == IGEMM_HETERO) {
        status = bm_hetero_create_i8_f32(
            igemm_device, igemm_queue, state->m, state->n, state->k, NULL,
            bm_hetero_cpu_sme_i8_f32, NULL, &state->hetero, message,
            message_size);
        for (int w = 0; status == BM_OK && w < 3; w++) {
            status = bm_igemm_f32_hetero(state->hetero, state->ours_buf_a,
                                         state->ours_buf_b, state->ours_buf_c,
                                         BM_HETERO_BALANCE, NULL);
        }
        if (status == BM_OK) {
            memset(state->ours_c, 0, (size_t)m * n * sizeof(float));
            status = bm_igemm_f32_hetero(state->hetero, state->ours_buf_a,
                                         state->ours_buf_b, state->ours_buf_c,
                                         BM_HETERO_BALANCE, NULL);
        }
    } else {
        status = bm_sme_igemm_f32(state->m, state->n, state->k, state->ours_a,
                                  state->ours_b, state->ours_c, 0);
    }

    if (status == BM_OK) {
        check_entries(state, VS_OURS, &pair->check_pass[VS_OURS],
                      pair->check[VS_OURS], sizeof pair->check[VS_OURS]);
        prove_check_fails(state, VS_OURS, &pair->check_pass[VS_OURS],
                          pair->check[VS_OURS], sizeof pair->check[VS_OURS]);
    }

    // Trial both MPS completion modes (waitUntilCompleted vs MTLSharedEvent),
    // record GPU-only timestamp median, and keep Apple's fastest.
    double wall_ns[IGEMM_BASE_COUNT] = {INFINITY, INFINITY};
    int best = IGEMM_BASE_WAIT;
    if (status == BM_OK) {
        status = trial_mode(state, IGEMM_BASE_WAIT, &wall_ns[IGEMM_BASE_WAIT],
                            &state->gpu_median_ns);
    }
    if (status == BM_OK) {
        status =
            trial_mode(state, IGEMM_BASE_EVENT, &wall_ns[IGEMM_BASE_EVENT], NULL);
    }
    if (status == BM_OK) {
        best = wall_ns[IGEMM_BASE_EVENT] < wall_ns[IGEMM_BASE_WAIT]
                   ? IGEMM_BASE_EVENT
                   : IGEMM_BASE_WAIT;
        state->base = (igemm_base)best;
        snprintf(pair->base_call, sizeof pair->base_call, "%s",
                 igemm_base_names[best]);
        snprintf(pair->trials, sizeof pair->trials, "%s=%.1f %s=%.1f",
                 igemm_base_names[IGEMM_BASE_WAIT], wall_ns[IGEMM_BASE_WAIT],
                 igemm_base_names[IGEMM_BASE_EVENT], wall_ns[IGEMM_BASE_EVENT]);
        status = run_mps_once(state, state->base, NULL);
    }
    if (status == BM_OK) {
        check_entries(state, VS_BASE, &pair->check_pass[VS_BASE],
                      pair->check[VS_BASE], sizeof pair->check[VS_BASE]);
        prove_check_fails(state, VS_BASE, &pair->check_pass[VS_BASE],
                          pair->check[VS_BASE], sizeof pair->check[VS_BASE]);
    }

    if (status == BM_OK && m == IGEMM_EXACT_SIDE && n == IGEMM_EXACT_SIDE &&
        k == IGEMM_EXACT_SIDE) {
        status = check_exact_2048(
            state, pair->check[VS_OURS], sizeof pair->check[VS_OURS],
            pair->check[VS_BASE], sizeof pair->check[VS_BASE],
            &pair->check_pass[VS_OURS], &pair->check_pass[VS_BASE], message,
            message_size);
    }

    if (status == BM_OK && state->corrupt >= 0) {
        c_set(state, state->corrupt, 0, 0, NAN);
        check_entries(state, state->corrupt, &pair->check_pass[state->corrupt],
                      pair->check[state->corrupt],
                      sizeof pair->check[state->corrupt]);
    }

    if (status != BM_OK) {
        igemm_release(state);
        if (message[0] == '\0') {
            snprintf(message, message_size, "%s %llux%llux%llu: %s",
                     request->name, (unsigned long long)m,
                     (unsigned long long)n, (unsigned long long)k,
                     bm_status_str(status));
        }
        return status;
    }

    pair->state = state;
    pair->sample = igemm_sample;
    pair->release = igemm_release;
    pair->bytes = (double)(m * k) + (double)(k * n) +
                  (double)(m * n) * (double)sizeof(float);
    pair->flops = 2.0 * (double)m * (double)n * (double)k;
    pair->calls = 1;
    return BM_OK;
}

bm_status vs_igemm_prepare(const vs_request *request, vs_pair *pair,
                           char *message, size_t message_size)
{
    if (request == NULL || strcmp(request->name, "sme.igemm") != 0) {
        if (message != NULL && message_size > 0) {
            snprintf(message, message_size, "unknown int8 GEMM case '%s'",
                     request != NULL && request->name != NULL ? request->name
                                                              : "");
        }
        return BM_ERR_ARG;
    }
    return prepare_igemm_kind(request, IGEMM_SME, pair, message, message_size);
}

bm_status vs_gpu_igemm_prepare(const vs_request *request, vs_pair *pair,
                               char *message, size_t message_size)
{
    if (request == NULL || strcmp(request->name, "gpu.igemm") != 0) {
        if (message != NULL && message_size > 0) {
            snprintf(message, message_size, "unknown int8 GEMM case '%s'",
                     request != NULL && request->name != NULL ? request->name
                                                              : "");
        }
        return BM_ERR_ARG;
    }
    return prepare_igemm_kind(request, IGEMM_GPU, pair, message, message_size);
}

bm_status vs_hetero_igemm_prepare(const vs_request *request, vs_pair *pair,
                                  char *message, size_t message_size)
{
    if (request == NULL || strcmp(request->name, "gemm.hetero.i8") != 0) {
        if (message != NULL && message_size > 0) {
            snprintf(message, message_size, "unknown int8 GEMM case '%s'",
                     request != NULL && request->name != NULL ? request->name
                                                              : "");
        }
        return BM_ERR_ARG;
    }
    return prepare_igemm_kind(request, IGEMM_HETERO, pair, message,
                              message_size);
}
