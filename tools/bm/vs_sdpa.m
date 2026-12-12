// SPDX-License-Identifier: Apache-2.0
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

#include "vs.h"

#include <baremetal/sdpa.h>
#include <baremetal/status.h>
#include <baremetal/timing.h>

#define SDPA_FULL_CHECK_MAX 262144u
#define SDPA_SAMPLE_ROWS 32u
#define SDPA_TRIAL_SAMPLES 5
#define SDPA_TRIAL_WARM_NS 15000000ull
#define SDPA_SPIN_TIMEOUT_NS 10000000000ull
#define SDPA_MAX_CANDS 6

typedef enum sdpa_case_kind {
    SDPA_CASE_PREFILL = 0,
    SDPA_CASE_CAUSAL = 1,
    SDPA_CASE_GQA = 2,
    SDPA_CASE_DECODE = 3,
} sdpa_case_kind;

static id<MTLDevice> sdpa_device;
static id<MTLCommandQueue> sdpa_queue;
static id<MTLSharedEvent> sdpa_event;
static uint64_t sdpa_signals;
static bm_sdpa_engine *sdpa_engine;

@interface BMVsSdpaCand : NSObject
@property(nonatomic, copy) NSString *name;
@property(nonatomic, assign) int useExec;
@property(nonatomic, assign) int useEvent;
@property(nonatomic, strong) MPSGraph *graph;
@property(nonatomic, strong) MPSGraphExecutable *exec;
@property(nonatomic, strong) MPSGraphExecutionDescriptor *execDesc;
@property(nonatomic, strong)
    NSDictionary<MPSGraphTensor *, MPSGraphTensorData *> *feeds;
@property(nonatomic, strong)
    NSDictionary<MPSGraphTensor *, MPSGraphTensorData *> *results;
@property(nonatomic, strong) NSArray<MPSGraphTensorData *> *execInputs;
@property(nonatomic, strong) NSArray<MPSGraphTensorData *> *execResults;
@end

@implementation BMVsSdpaCand
@end

@interface BMVsSdpaState : NSObject
@property(nonatomic, assign) bm_sdpa_desc desc;
@property(nonatomic, assign) int oursEvent;
@property(nonatomic, strong) id<MTLBuffer> oursQ;
@property(nonatomic, strong) id<MTLBuffer> oursK;
@property(nonatomic, strong) id<MTLBuffer> oursV;
@property(nonatomic, strong) id<MTLBuffer> oursO;
@property(nonatomic, strong) id<MTLBuffer> baseQ;
@property(nonatomic, strong) id<MTLBuffer> baseK;
@property(nonatomic, strong) id<MTLBuffer> baseV;
@property(nonatomic, strong) id<MTLBuffer> baseO;
@property(nonatomic, strong) id<MTLBuffer> baseMask;
@property(nonatomic, strong) BMVsSdpaCand *winner;
@property(nonatomic, assign) double baseGpuNs;
@property(nonatomic, assign) double oursGpuNs;
@end

@implementation BMVsSdpaState
@end

static float f16_to_f32(uint16_t h)
{
    __fp16 v;
    memcpy(&v, &h, sizeof v);
    return (float)v;
}

static uint16_t f32_to_f16(float f)
{
    __fp16 v = (__fp16)f;
    uint16_t h;
    memcpy(&h, &v, sizeof h);
    return h;
}

static void fill_f16(uint16_t *dst, size_t count, uint32_t seed)
{
    uint32_t s = seed != 0u ? seed : 1u;
    for (size_t i = 0; i < count; i++) {
        s ^= s << 13;
        s ^= s >> 17;
        s ^= s << 5;
        float v = ((float)(int32_t)(s & 0x7ffu) - 1024.0f) / 1024.0f;
        dst[i] = f32_to_f16(v);
    }
}

static int cmp_double(const void *a, const void *b)
{
    double x = *(const double *)a;
    double y = *(const double *)b;
    return (x > y) - (x < y);
}

static bm_status open_sdpa_metal(char *message, size_t message_size)
{
    if (sdpa_device != nil && sdpa_engine != NULL) {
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
    bm_sdpa_engine *eng = NULL;
    bm_status st =
        bm_sdpa_create((__bridge void *)dev, (__bridge void *)q, &eng);
    if (st != BM_OK) {
        snprintf(message, message_size, "cannot create SDPA Metal engine: %s",
                 bm_status_str(st));
        return st;
    }
    sdpa_device = dev;
    sdpa_queue = q;
    sdpa_event = ev;
    sdpa_engine = eng;
    return BM_OK;
}

static bm_status wait_event_spin(id<MTLCommandBuffer> cb, uint64_t val)
{
    uint64_t deadline = bm_cpu_now_ns() + SDPA_SPIN_TIMEOUT_NS;
    while (sdpa_event.signaledValue < val) {
        if (bm_cpu_now_ns() > deadline) {
            [sdpa_event waitUntilSignaledValue:val timeoutMS:1000];
            if (sdpa_event.signaledValue < val) {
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

static bm_status run_ours_once(BMVsSdpaState *st, int use_event,
                               double *gpu_ns_out)
{
    @autoreleasepool {
        id<MTLCommandBuffer> cb = [sdpa_queue commandBuffer];
        if (cb == nil) {
            return BM_ERR_METAL;
        }
        bm_sdpa_desc d = st.desc;
        bm_status rc = bm_sdpa_encode(
            sdpa_engine, (__bridge void *)cb, &d, (__bridge void *)st.oursQ,
            (__bridge void *)st.oursK, (__bridge void *)st.oursV,
            (__bridge void *)st.oursO);
        if (rc != BM_OK) {
            return rc;
        }
        if (use_event && gpu_ns_out == NULL) {
            uint64_t val = ++sdpa_signals;
            [cb encodeSignalEvent:sdpa_event value:val];
            [cb commit];
            return wait_event_spin(cb, val);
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

static bm_status run_cand_once(BMVsSdpaCand *cand, int use_event,
                               double *gpu_ns_out)
{
    @autoreleasepool {
        MPSCommandBuffer *mcb =
            [MPSCommandBuffer commandBufferFromCommandQueue:sdpa_queue];
        if (mcb == nil) {
            return BM_ERR_METAL;
        }
        if (cand.useExec) {
            [cand.exec encodeToCommandBuffer:mcb
                                 inputsArray:cand.execInputs
                                resultsArray:cand.execResults
                         executionDescriptor:nil];
        } else {
            [cand.graph encodeToCommandBuffer:mcb
                                        feeds:cand.feeds
                             targetOperations:nil
                            resultsDictionary:cand.results
                          executionDescriptor:cand.execDesc];
        }
        if (use_event && gpu_ns_out == NULL) {
            uint64_t val = ++sdpa_signals;
            [mcb encodeSignalEvent:sdpa_event value:val];
            [mcb commit];
            return wait_event_spin(mcb, val);
        }
        [mcb commit];
        [mcb waitUntilCompleted];
        if (mcb.status == MTLCommandBufferStatusError) {
            return BM_ERR_GPU;
        }
        if (gpu_ns_out != NULL) {
            CFTimeInterval s = mcb.GPUStartTime;
            CFTimeInterval e = mcb.GPUEndTime;
            *gpu_ns_out = (e > s && s > 0.0) ? (e - s) * 1e9 : 0.0;
        }
        return BM_OK;
    }
}

static bm_status trial_ours(BMVsSdpaState *st, int use_event,
                            double *wall_ns_out, double *gpu_ns_out)
{
    uint64_t warmed = 0;
    for (int w = 0; w < 3 || warmed < SDPA_TRIAL_WARM_NS; w++) {
        uint64_t t0 = bm_cpu_now_ns();
        bm_status rc = run_ours_once(st, use_event, NULL);
        if (rc != BM_OK) {
            return rc;
        }
        uint64_t dt = bm_cpu_now_ns() - t0;
        warmed += dt > 0 ? dt : 1;
        if (w >= 64) {
            break;
        }
    }
    double walls[SDPA_TRIAL_SAMPLES];
    double gpus[SDPA_TRIAL_SAMPLES];
    for (int i = 0; i < SDPA_TRIAL_SAMPLES; i++) {
        double gns = 0.0;
        uint64_t t0 = bm_cpu_now_ns();
        bm_status rc =
            run_ours_once(st, use_event, gpu_ns_out != NULL ? &gns : NULL);
        if (rc != BM_OK) {
            return rc;
        }
        walls[i] = (double)(bm_cpu_now_ns() - t0);
        gpus[i] = gns;
    }
    qsort(walls, SDPA_TRIAL_SAMPLES, sizeof walls[0], cmp_double);
    *wall_ns_out = walls[SDPA_TRIAL_SAMPLES / 2];
    if (gpu_ns_out != NULL) {
        qsort(gpus, SDPA_TRIAL_SAMPLES, sizeof gpus[0], cmp_double);
        *gpu_ns_out = gpus[SDPA_TRIAL_SAMPLES / 2];
    }
    return BM_OK;
}

static bm_status trial_cand(BMVsSdpaCand *cand, int use_event,
                            double *wall_ns_out, double *gpu_ns_out)
{
    uint64_t warmed = 0;
    for (int w = 0; w < 3 || warmed < SDPA_TRIAL_WARM_NS; w++) {
        uint64_t t0 = bm_cpu_now_ns();
        bm_status rc = run_cand_once(cand, use_event, NULL);
        if (rc != BM_OK) {
            return rc;
        }
        uint64_t dt = bm_cpu_now_ns() - t0;
        warmed += dt > 0 ? dt : 1;
        if (w >= 64) {
            break;
        }
    }
    double walls[SDPA_TRIAL_SAMPLES];
    double gpus[SDPA_TRIAL_SAMPLES];
    for (int i = 0; i < SDPA_TRIAL_SAMPLES; i++) {
        double gns = 0.0;
        uint64_t t0 = bm_cpu_now_ns();
        bm_status rc =
            run_cand_once(cand, use_event, gpu_ns_out != NULL ? &gns : NULL);
        if (rc != BM_OK) {
            return rc;
        }
        walls[i] = (double)(bm_cpu_now_ns() - t0);
        gpus[i] = gns;
    }
    qsort(walls, SDPA_TRIAL_SAMPLES, sizeof walls[0], cmp_double);
    *wall_ns_out = walls[SDPA_TRIAL_SAMPLES / 2];
    if (gpu_ns_out != NULL) {
        qsort(gpus, SDPA_TRIAL_SAMPLES, sizeof gpus[0], cmp_double);
        *gpu_ns_out = gpus[SDPA_TRIAL_SAMPLES / 2];
    }
    return BM_OK;
}

static BMVsSdpaCand *build_cand(NSString *name, const bm_sdpa_desc *d,
                                id<MTLBuffer> bq, id<MTLBuffer> bk,
                                id<MTLBuffer> bv, id<MTLBuffer> bo,
                                id<MTLBuffer> bmask, int use_desc,
                                int use_5d, int use_bcast, int use_exec,
                                MPSGraphOptimization opt_level)
{
    MPSDataType dt = MPSDataTypeFloat16;
    MPSGraph *g = [MPSGraph new];
    uint32_t g_ratio = d->heads_q / d->heads_kv;

    NSArray<NSNumber *> *q_shape =
        use_5d ? @[ @1, @(d->heads_kv), @(g_ratio), @(d->seq_q), @(d->head_dim) ]
               : @[ @1, @(d->heads_q), @(d->seq_q), @(d->head_dim) ];
    NSArray<NSNumber *> *kv_shape =
        use_5d ? @[ @1, @(d->heads_kv), @1, @(d->seq_kv), @(d->head_dim) ]
               : @[ @1, @(d->heads_kv), @(d->seq_kv), @(d->head_dim) ];

    MPSGraphTensor *tq = [g placeholderWithShape:q_shape dataType:dt name:@"q"];
    MPSGraphTensor *tk = [g placeholderWithShape:kv_shape dataType:dt name:@"k"];
    MPSGraphTensor *tv = [g placeholderWithShape:kv_shape dataType:dt name:@"v"];
    MPSGraphTensor *k_use = tk;
    MPSGraphTensor *v_use = tv;

    if (use_bcast && d->heads_kv < d->heads_q) {
        NSArray<NSNumber *> *kv5 =
            @[ @1, @(d->heads_kv), @1, @(d->seq_kv), @(d->head_dim) ];
        NSArray<NSNumber *> *kv5b =
            @[ @1, @(d->heads_kv), @(g_ratio), @(d->seq_kv), @(d->head_dim) ];
        NSArray<NSNumber *> *kv4 =
            @[ @1, @(d->heads_q), @(d->seq_kv), @(d->head_dim) ];
        MPSGraphTensor *k5 = [g reshapeTensor:tk withShape:kv5 name:nil];
        MPSGraphTensor *v5 = [g reshapeTensor:tv withShape:kv5 name:nil];
        k_use = [g reshapeTensor:[g broadcastTensor:k5 toShape:kv5b name:nil]
                       withShape:kv4
                            name:nil];
        v_use = [g reshapeTensor:[g broadcastTensor:v5 toShape:kv5b name:nil]
                       withShape:kv4
                            name:nil];
    }

    MPSGraphTensor *tmask = nil;
    NSArray<NSNumber *> *m_shape = nil;
    MPSGraphTensor *tout = nil;
    if (d->causal && d->seq_q > 1u && use_desc) {
        if (@available(macOS 27.0, *)) {
            MPSGraphSDPADescriptor *sd = [MPSGraphSDPADescriptor new];
            sd.scale = d->scale;
            sd.isCausal = YES;
            tout = [g scaledDotProductAttentionWithQueryTensor:tq
                                                     keyTensor:k_use
                                                   valueTensor:v_use
                                                    descriptor:sd
                                                          name:@"sdpa"];
        } else {
            return nil;
        }
    } else if (d->causal && d->seq_q > 1u) {
        if (bmask == nil) {
            return nil;
        }
        m_shape = use_5d ? @[ @1, @1, @1, @(d->seq_q), @(d->seq_kv) ]
                         : @[ @1, @1, @(d->seq_q), @(d->seq_kv) ];
        tmask = [g placeholderWithShape:m_shape dataType:dt name:@"m"];
        tout = [g scaledDotProductAttentionWithQueryTensor:tq
                                                 keyTensor:k_use
                                               valueTensor:v_use
                                                maskTensor:tmask
                                                     scale:d->scale
                                                      name:@"sdpa"];
    } else {
        tout = [g scaledDotProductAttentionWithQueryTensor:tq
                                                 keyTensor:k_use
                                               valueTensor:v_use
                                                maskTensor:nil
                                                     scale:d->scale
                                                      name:@"sdpa"];
    }
    if (tout == nil) {
        return nil;
    }

    MPSGraphTensorData *dq =
        [[MPSGraphTensorData alloc] initWithMTLBuffer:bq
                                                shape:q_shape
                                             dataType:dt];
    MPSGraphTensorData *dk =
        [[MPSGraphTensorData alloc] initWithMTLBuffer:bk
                                                shape:kv_shape
                                             dataType:dt];
    MPSGraphTensorData *dv =
        [[MPSGraphTensorData alloc] initWithMTLBuffer:bv
                                                shape:kv_shape
                                             dataType:dt];
    MPSGraphTensorData *dout =
        [[MPSGraphTensorData alloc] initWithMTLBuffer:bo
                                                shape:q_shape
                                             dataType:dt];
    NSMutableDictionary<MPSGraphTensor *, MPSGraphTensorData *> *feeds =
        [NSMutableDictionary dictionaryWithDictionary:@{
            tq : dq,
            tk : dk,
            tv : dv
        }];
    if (tmask != nil) {
        MPSGraphTensorData *dm =
            [[MPSGraphTensorData alloc] initWithMTLBuffer:bmask
                                                    shape:m_shape
                                                 dataType:dt];
        feeds[tmask] = dm;
    }

    MPSGraphCompilationDescriptor *cd = [MPSGraphCompilationDescriptor new];
    cd.optimizationLevel = opt_level;

    BMVsSdpaCand *cand = [BMVsSdpaCand new];
    cand.name = name;
    cand.useExec = use_exec;
    cand.useEvent = 0;
    cand.graph = g;
    cand.feeds = feeds;
    cand.results = @{tout : dout};

    if (use_exec) {
        NSMutableDictionary<MPSGraphTensor *, MPSGraphShapedType *> *f_types =
            [NSMutableDictionary new];
        f_types[tq] = [[MPSGraphShapedType alloc] initWithShape:q_shape
                                                       dataType:dt];
        f_types[tk] = [[MPSGraphShapedType alloc] initWithShape:kv_shape
                                                       dataType:dt];
        f_types[tv] = [[MPSGraphShapedType alloc] initWithShape:kv_shape
                                                       dataType:dt];
        if (tmask != nil) {
            f_types[tmask] = [[MPSGraphShapedType alloc] initWithShape:m_shape
                                                              dataType:dt];
        }
        MPSGraphDevice *gdev = [MPSGraphDevice deviceWithMTLDevice:sdpa_device];
        MPSGraphExecutable *exec =
            [g compileWithDevice:gdev
                           feeds:f_types
                   targetTensors:@[ tout ]
                targetOperations:nil
           compilationDescriptor:cd];
        if (exec == nil) {
            return nil;
        }
        NSMutableArray<MPSGraphTensorData *> *ordered = [NSMutableArray new];
        for (MPSGraphTensor *ft in exec.feedTensors) {
            MPSGraphTensorData *td = feeds[ft];
            if (td == nil) {
                return nil;
            }
            [ordered addObject:td];
        }
        cand.exec = exec;
        cand.execInputs = ordered;
        cand.execResults = @[ dout ];
    } else {
        MPSGraphExecutionDescriptor *ed = [MPSGraphExecutionDescriptor new];
        ed.compilationDescriptor = cd;
        cand.execDesc = ed;
    }
    return cand;
}

static void cpu_ref_f16_row(const bm_sdpa_desc *d, const uint16_t *q,
                            const uint16_t *k, const uint16_t *v, uint32_t hi,
                            uint32_t qi, double *out_row)
{
    uint32_t kvh = hi / (d->heads_q / d->heads_kv);
    uint32_t max_j = d->seq_kv;
    if (d->causal) {
        int64_t lim = (int64_t)qi + ((int64_t)d->seq_kv - (int64_t)d->seq_q) + 1;
        max_j = lim <= 0 ? 0u
                         : (uint32_t)(lim > (int64_t)d->seq_kv ? d->seq_kv : lim);
    }
    double *scores = malloc((size_t)d->seq_kv * sizeof(double));
    if (scores == NULL) {
        for (uint32_t c = 0; c < d->head_dim; c++) {
            out_row[c] = NAN;
        }
        return;
    }
    double mmax = -INFINITY;
    size_t qoff = ((size_t)hi * d->seq_q + qi) * d->head_dim;
    for (uint32_t j = 0; j < max_j; j++) {
        size_t koff = ((size_t)kvh * d->seq_kv + j) * d->head_dim;
        double dot = 0.0;
        for (uint32_t c = 0; c < d->head_dim; c++) {
            dot += (double)f16_to_f32(q[qoff + c]) *
                   (double)f16_to_f32(k[koff + c]);
        }
        double sc = dot * (double)d->scale;
        scores[j] = sc;
        if (sc > mmax) {
            mmax = sc;
        }
    }
    double sum = 0.0;
    for (uint32_t j = 0; j < max_j; j++) {
        scores[j] = exp(scores[j] - mmax);
        sum += scores[j];
    }
    for (uint32_t c = 0; c < d->head_dim; c++) {
        out_row[c] = 0.0;
    }
    for (uint32_t j = 0; j < max_j; j++) {
        double w = sum > 0.0 ? scores[j] / sum : 0.0;
        size_t voff = ((size_t)kvh * d->seq_kv + j) * d->head_dim;
        for (uint32_t c = 0; c < d->head_dim; c++) {
            out_row[c] += w * (double)f16_to_f32(v[voff + c]);
        }
    }
    free(scores);
}

static void check_sdpa_side(const bm_sdpa_desc *d, const uint16_t *q,
                            const uint16_t *k, const uint16_t *v,
                            const uint16_t *o, double gpu_ns, int *pass_out,
                            char *text, size_t size)
{
    double *ref = malloc((size_t)d->head_dim * sizeof(double));
    if (ref == NULL) {
        *pass_out = 0;
        snprintf(text, size, "out of memory in check");
        return;
    }
    size_t total_elems = (size_t)d->heads_q * d->seq_q * d->head_dim;
    double max_err = 0.0;
    uint64_t bad = 0;
    uint32_t rows_checked = 0;

    if (total_elems <= SDPA_FULL_CHECK_MAX) {
        for (uint32_t hi = 0; hi < d->heads_q; hi++) {
            for (uint32_t qi = 0; qi < d->seq_q; qi++) {
                cpu_ref_f16_row(d, q, k, v, hi, qi, ref);
                size_t ooff = ((size_t)hi * d->seq_q + qi) * d->head_dim;
                for (uint32_t c = 0; c < d->head_dim; c++) {
                    double got = (double)f16_to_f32(o[ooff + c]);
                    double err = fabs(got - ref[c]);
                    if (!isfinite(got) || err > 2e-3 + 2e-3 * fabs(ref[c])) {
                        bad++;
                    }
                    if (isfinite(err) && err > max_err) {
                        max_err = err;
                    }
                }
                rows_checked++;
            }
        }
        *pass_out = (bad == 0);
        snprintf(text, size, "full=%zu max_err=%.2e bad=%llu gpu_ns=%.1f",
                 total_elems, max_err, (unsigned long long)bad, gpu_ns);
    } else {
        uint64_t total_rows = (uint64_t)d->heads_q * d->seq_q;
        uint32_t want_rows = SDPA_SAMPLE_ROWS;
        if (want_rows > total_rows) {
            want_rows = (uint32_t)total_rows;
        }
        uint32_t state = 0x517cc1b7u;
        for (uint32_t r = 0; r < want_rows; r++) {
            uint32_t hi = 0, qi = 0;
            if (r == 0u) {
                hi = 0u;
                qi = 0u;
            } else if (r == 1u) {
                hi = 0u;
                qi = d->seq_q - 1u;
            } else if (r == 2u) {
                hi = d->heads_q - 1u;
                qi = d->seq_q / 2u;
            } else if (r == 3u) {
                hi = d->heads_q - 1u;
                qi = d->seq_q - 1u;
            } else {
                state ^= state << 13;
                state ^= state >> 17;
                state ^= state << 5;
                uint64_t idx = (uint64_t)state % total_rows;
                hi = (uint32_t)(idx / d->seq_q);
                qi = (uint32_t)(idx % d->seq_q);
            }
            cpu_ref_f16_row(d, q, k, v, hi, qi, ref);
            size_t ooff = ((size_t)hi * d->seq_q + qi) * d->head_dim;
            for (uint32_t c = 0; c < d->head_dim; c++) {
                double got = (double)f16_to_f32(o[ooff + c]);
                double err = fabs(got - ref[c]);
                if (!isfinite(got) || err > 2e-3 + 2e-3 * fabs(ref[c])) {
                    bad++;
                }
                if (isfinite(err) && err > max_err) {
                    max_err = err;
                }
            }
            rows_checked++;
        }
        *pass_out = (bad == 0);
        snprintf(text, size, "rows=%u max_err=%.2e bad=%llu gpu_ns=%.1f",
                 rows_checked, max_err, (unsigned long long)bad, gpu_ns);
    }
    free(ref);
}

static bm_status sdpa_sample(void *ctx, int side, uint32_t calls, uint64_t *ns)
{
    BMVsSdpaState *st = (__bridge BMVsSdpaState *)ctx;
    @autoreleasepool {
        uint64_t begin = bm_cpu_now_ns();
        for (uint32_t i = 0; i < calls; i++) {
            bm_status rc;
            if (side == VS_OURS) {
                rc = run_ours_once(st, st.oursEvent, NULL);
            } else {
                rc = run_cand_once(st.winner, st.winner.useEvent, NULL);
            }
            if (rc != BM_OK) {
                return rc;
            }
        }
        *ns = bm_cpu_now_ns() - begin;
    }
    return BM_OK;
}

static void sdpa_release(void *ctx)
{
    if (ctx == NULL) {
        return;
    }
    @autoreleasepool {
        BMVsSdpaState *st = (__bridge_transfer BMVsSdpaState *)ctx;
        (void)st;
    }
}

static int parse_kind(const char *name, sdpa_case_kind *out)
{
    if (strcmp(name, "gpu.sdpa.f16") == 0) {
        *out = SDPA_CASE_PREFILL;
        return 1;
    }
    if (strcmp(name, "gpu.sdpa.causal.f16") == 0) {
        *out = SDPA_CASE_CAUSAL;
        return 1;
    }
    if (strcmp(name, "gpu.sdpa.gqa.f16") == 0) {
        *out = SDPA_CASE_GQA;
        return 1;
    }
    if (strcmp(name, "gpu.sdpa.decode.f16") == 0) {
        *out = SDPA_CASE_DECODE;
        return 1;
    }
    return 0;
}

bm_status vs_sdpa_prepare(const vs_request *request, vs_pair *pair,
                          char *message, size_t message_size)
{
    if (request == NULL || pair == NULL) {
        return BM_ERR_ARG;
    }
    sdpa_case_kind kind;
    if (!parse_kind(request->name, &kind)) {
        snprintf(message, message_size, "unknown sdpa case '%s'", request->name);
        return BM_ERR_ARG;
    }
    if (request->dim_count != 3) {
        snprintf(message, message_size, "%s takes a size of HxNxD",
                 request->name);
        return BM_ERR_ARG;
    }
    uint64_t h = request->dims[0];
    uint64_t n = request->dims[1];
    uint64_t d_dim = request->dims[2];
    if (h == 0 || n == 0 || (d_dim != 64u && d_dim != 128u) || h > 1024u ||
        n > 65536u) {
        snprintf(message, message_size,
                 "%s: dimensions H=%llu N=%llu D=%llu out of range (D=64|128)",
                 request->name, (unsigned long long)h, (unsigned long long)n,
                 (unsigned long long)d_dim);
        return BM_ERR_ARG;
    }

    uint32_t hq = (uint32_t)h;
    uint32_t hkv = hq;
    if ((kind == SDPA_CASE_GQA || kind == SDPA_CASE_DECODE) && hq >= 4u &&
        (hq % 4u) == 0u) {
        hkv = hq / 4u;
    }
    uint32_t nq = (kind == SDPA_CASE_DECODE) ? 1u : (uint32_t)n;
    uint32_t nkv = (uint32_t)n;
    int causal = (kind != SDPA_CASE_PREFILL) ? 1 : 0;

    bm_sdpa_desc desc = {
        .batch = 1u,
        .heads_q = hq,
        .heads_kv = hkv,
        .seq_q = nq,
        .seq_kv = nkv,
        .head_dim = (uint32_t)d_dim,
        .scale = 1.0f / sqrtf((float)d_dim),
        .causal = causal,
        .dtype = BM_SDPA_F16,
    };
    bm_sdpa_plan plan;
    bm_status status = bm_sdpa_plan_make(&desc, &plan);
    if (status != BM_OK) {
        snprintf(message, message_size, "%s: invalid SDPA shape: %s",
                 request->name, bm_status_str(status));
        return status;
    }

    pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
    status = open_sdpa_metal(message, message_size);
    if (status != BM_OK) {
        return status;
    }
    status = bm_sdpa_prepare(sdpa_engine, &desc);
    if (status != BM_OK) {
        snprintf(message, message_size, "%s: bm_sdpa_prepare failed: %s",
                 request->name, bm_status_str(status));
        return status;
    }

    @autoreleasepool {
        BMVsSdpaState *st = [BMVsSdpaState new];
        st.desc = desc;
        st.oursQ = [sdpa_device
            newBufferWithLength:plan.q_bytes
                        options:MTLResourceStorageModeShared];
        st.oursK = [sdpa_device
            newBufferWithLength:plan.kv_bytes
                        options:MTLResourceStorageModeShared];
        st.oursV = [sdpa_device
            newBufferWithLength:plan.kv_bytes
                        options:MTLResourceStorageModeShared];
        st.oursO = [sdpa_device
            newBufferWithLength:plan.o_bytes
                        options:MTLResourceStorageModeShared];
        st.baseQ = [sdpa_device
            newBufferWithLength:plan.q_bytes
                        options:MTLResourceStorageModeShared];
        st.baseK = [sdpa_device
            newBufferWithLength:plan.kv_bytes
                        options:MTLResourceStorageModeShared];
        st.baseV = [sdpa_device
            newBufferWithLength:plan.kv_bytes
                        options:MTLResourceStorageModeShared];
        st.baseO = [sdpa_device
            newBufferWithLength:plan.o_bytes
                        options:MTLResourceStorageModeShared];
        if (st.oursQ == nil || st.oursK == nil || st.oursV == nil ||
            st.oursO == nil || st.baseQ == nil || st.baseK == nil ||
            st.baseV == nil || st.baseO == nil) {
            snprintf(message, message_size, "%s: cannot allocate SDPA buffers",
                     request->name);
            return BM_ERR_MEMORY;
        }

        fill_f16((uint16_t *)st.oursQ.contents, plan.q_bytes / 2u, 0x9e3779b9u);
        fill_f16((uint16_t *)st.oursK.contents, plan.kv_bytes / 2u,
                 0x2545f491u);
        fill_f16((uint16_t *)st.oursV.contents, plan.kv_bytes / 2u,
                 0x7f4a7c15u);
        memcpy(st.baseQ.contents, st.oursQ.contents, plan.q_bytes);
        memcpy(st.baseK.contents, st.oursK.contents, plan.kv_bytes);
        memcpy(st.baseV.contents, st.oursV.contents, plan.kv_bytes);
        memset(st.oursO.contents, 0, plan.o_bytes);
        memset(st.baseO.contents, 0, plan.o_bytes);

        int has_desc_api = 0;
        if (@available(macOS 27.0, *)) {
            has_desc_api = 1;
        }

        // Allocate explicit additive causal mask when needed as fallback or
        // explicit comparison candidate on causal non-GQA shapes <= 4096.
        if (causal && nq > 1u &&
            (!has_desc_api || (kind == SDPA_CASE_CAUSAL && nkv <= 4096u))) {
            size_t mbytes = (size_t)nq * nkv * 2u;
            st.baseMask = [sdpa_device
                newBufferWithLength:mbytes
                            options:MTLResourceStorageModeShared];
            if (st.baseMask != nil) {
                uint16_t *mp = (uint16_t *)st.baseMask.contents;
                uint16_t zero_h = f32_to_f16(0.0f);
                uint16_t neg_h = f32_to_f16(-65504.0f);
                int shift = (int)nkv - (int)nq;
                for (uint32_t i = 0; i < nq; i++) {
                    for (uint32_t j = 0; j < nkv; j++) {
                        mp[(size_t)i * nkv + j] =
                            ((int)j <= (int)i + shift) ? zero_h : neg_h;
                    }
                }
            }
        }

        // Build all valid official Apple MPSGraph SDPA candidates.
        NSMutableArray<BMVsSdpaCand *> *cands = [NSMutableArray new];
        if (kind == SDPA_CASE_PREFILL) {
            BMVsSdpaCand *c1 = build_cand(@"mps.l1", &desc, st.baseQ, st.baseK,
                                          st.baseV, st.baseO, nil, 0, 0, 0, 0,
                                          MPSGraphOptimizationLevel1);
            BMVsSdpaCand *c2 = build_cand(@"mps.l0", &desc, st.baseQ, st.baseK,
                                          st.baseV, st.baseO, nil, 0, 0, 0, 0,
                                          MPSGraphOptimizationLevel0);
            BMVsSdpaCand *c3 = build_cand(@"mps.ex", &desc, st.baseQ, st.baseK,
                                          st.baseV, st.baseO, nil, 0, 0, 0, 1,
                                          MPSGraphOptimizationLevel1);
            if (c1) [cands addObject:c1];
            if (c2) [cands addObject:c2];
            if (c3) [cands addObject:c3];
        } else if (kind == SDPA_CASE_CAUSAL) {
            if (has_desc_api) {
                BMVsSdpaCand *c1 =
                    build_cand(@"mps.d.l1", &desc, st.baseQ, st.baseK, st.baseV,
                               st.baseO, nil, 1, 0, 0, 0,
                               MPSGraphOptimizationLevel1);
                BMVsSdpaCand *c2 =
                    build_cand(@"mps.d.l0", &desc, st.baseQ, st.baseK, st.baseV,
                               st.baseO, nil, 1, 0, 0, 0,
                               MPSGraphOptimizationLevel0);
                BMVsSdpaCand *c3 =
                    build_cand(@"mps.d.ex", &desc, st.baseQ, st.baseK, st.baseV,
                               st.baseO, nil, 1, 0, 0, 1,
                               MPSGraphOptimizationLevel1);
                if (c1) [cands addObject:c1];
                if (c2) [cands addObject:c2];
                if (c3) [cands addObject:c3];
                if (st.baseMask != nil) {
                    BMVsSdpaCand *c4 =
                        build_cand(@"mps.m.l1", &desc, st.baseQ, st.baseK,
                                   st.baseV, st.baseO, st.baseMask, 0, 0, 0, 0,
                                   MPSGraphOptimizationLevel1);
                    if (c4) [cands addObject:c4];
                }
            } else {
                BMVsSdpaCand *c1 =
                    build_cand(@"mps.m.l1", &desc, st.baseQ, st.baseK, st.baseV,
                               st.baseO, st.baseMask, 0, 0, 0, 0,
                               MPSGraphOptimizationLevel1);
                BMVsSdpaCand *c2 =
                    build_cand(@"mps.m.l0", &desc, st.baseQ, st.baseK, st.baseV,
                               st.baseO, st.baseMask, 0, 0, 0, 0,
                               MPSGraphOptimizationLevel0);
                BMVsSdpaCand *c3 =
                    build_cand(@"mps.m.ex", &desc, st.baseQ, st.baseK, st.baseV,
                               st.baseO, st.baseMask, 0, 0, 0, 1,
                               MPSGraphOptimizationLevel1);
                if (c1) [cands addObject:c1];
                if (c2) [cands addObject:c2];
                if (c3) [cands addObject:c3];
            }
        } else if (kind == SDPA_CASE_GQA) {
            int ud = has_desc_api;
            BMVsSdpaCand *c1 =
                build_cand(ud ? @"mps.d.l1" : @"mps.m.l1", &desc, st.baseQ,
                           st.baseK, st.baseV, st.baseO, st.baseMask, ud, 0, 0,
                           0, MPSGraphOptimizationLevel1);
            BMVsSdpaCand *c2 =
                build_cand(ud ? @"mps.d.l0" : @"mps.m.l0", &desc, st.baseQ,
                           st.baseK, st.baseV, st.baseO, st.baseMask, ud, 0, 0,
                           0, MPSGraphOptimizationLevel0);
            BMVsSdpaCand *c3 =
                build_cand(ud ? @"mps.d.ex" : @"mps.m.ex", &desc, st.baseQ,
                           st.baseK, st.baseV, st.baseO, st.baseMask, ud, 0, 0,
                           1, MPSGraphOptimizationLevel1);
            if (c1) [cands addObject:c1];
            if (c2) [cands addObject:c2];
            if (c3) [cands addObject:c3];
            if (hkv < hq) {
                BMVsSdpaCand *c4 =
                    build_cand(@"mps.5d", &desc, st.baseQ, st.baseK, st.baseV,
                               st.baseO, st.baseMask, ud, 1, 0, 0,
                               MPSGraphOptimizationLevel1);
                BMVsSdpaCand *c5 =
                    build_cand(@"mps.bc", &desc, st.baseQ, st.baseK, st.baseV,
                               st.baseO, st.baseMask, ud, 0, 1, 0,
                               MPSGraphOptimizationLevel1);
                if (c4) [cands addObject:c4];
                if (c5) [cands addObject:c5];
            }
        } else {
            // SDPA_CASE_DECODE
            BMVsSdpaCand *c1 = build_cand(@"mps.l1", &desc, st.baseQ, st.baseK,
                                          st.baseV, st.baseO, nil, 0, 0, 0, 0,
                                          MPSGraphOptimizationLevel1);
            BMVsSdpaCand *c2 = build_cand(@"mps.l0", &desc, st.baseQ, st.baseK,
                                          st.baseV, st.baseO, nil, 0, 0, 0, 0,
                                          MPSGraphOptimizationLevel0);
            BMVsSdpaCand *c3 = build_cand(@"mps.ex", &desc, st.baseQ, st.baseK,
                                          st.baseV, st.baseO, nil, 0, 0, 0, 1,
                                          MPSGraphOptimizationLevel1);
            if (c1) [cands addObject:c1];
            if (c2) [cands addObject:c2];
            if (c3) [cands addObject:c3];
            if (hkv < hq) {
                BMVsSdpaCand *c4 =
                    build_cand(@"mps.5d", &desc, st.baseQ, st.baseK, st.baseV,
                               st.baseO, nil, 0, 1, 0, 0,
                               MPSGraphOptimizationLevel1);
                BMVsSdpaCand *c5 =
                    build_cand(@"mps.bc", &desc, st.baseQ, st.baseK, st.baseV,
                               st.baseO, nil, 0, 0, 1, 0,
                               MPSGraphOptimizationLevel1);
                if (c4) [cands addObject:c4];
                if (c5) [cands addObject:c5];
            }
        }

        if (cands.count == 0) {
            snprintf(message, message_size,
                     "%s: cannot build any MPSGraph SDPA candidate",
                     request->name);
            return BM_ERR_METAL;
        }

        // Trial all Apple MPSGraph candidates (waitUntilCompleted) and record
        // each median wall time and GPU time.
        double cand_wall[SDPA_MAX_CANDS];
        double cand_gpu[SDPA_MAX_CANDS];
        NSString *cand_names[SDPA_MAX_CANDS];
        int cand_count = 0;
        int best_idx = 0;
        double best_wall = INFINITY;

        for (NSUInteger i = 0; i < cands.count && cand_count < SDPA_MAX_CANDS - 1;
             i++) {
            double wns = 0.0, gns = 0.0;
            status = trial_cand(cands[i], 0, &wns, &gns);
            if (status != BM_OK) {
                snprintf(message, message_size, "%s: trial %s failed: %s",
                         request->name, cands[i].name.UTF8String,
                         bm_status_str(status));
                return status;
            }
            cand_names[cand_count] = cands[i].name;
            cand_wall[cand_count] = wns;
            cand_gpu[cand_count] = gns;
            if (wns < best_wall) {
                best_wall = wns;
                best_idx = cand_count;
            }
            cand_count++;
        }

        BMVsSdpaCand *winner = cands[(NSUInteger)best_idx];
        double winner_gpu = cand_gpu[best_idx];

        // Also trial MTLSharedEvent spin-wait on the winning Apple graph so
        // Apple gets the exact same low-latency wait option as our side.
        double ev_wall = INFINITY;
        status = trial_cand(winner, 1, &ev_wall, NULL);
        if (status != BM_OK) {
            snprintf(message, message_size, "%s: event trial failed: %s",
                     request->name, bm_status_str(status));
            return status;
        }
        cand_names[cand_count] = @"mps.ev";
        cand_wall[cand_count] = ev_wall;
        cand_gpu[cand_count] = winner_gpu;
        int chosen_idx = best_idx;
        if (ev_wall < best_wall) {
            winner.useEvent = 1;
            chosen_idx = cand_count;
        }
        cand_count++;

        st.winner = winner;
        st.baseGpuNs = winner_gpu;

        // Trial our side under waitUntilCompleted (also capturing pure GPU
        // duration) and MTLSharedEvent spin-wait, keeping the faster wait mode.
        double ours_wait_wall = INFINITY, ours_ev_wall = INFINITY;
        double ours_gpu = 0.0;
        status = trial_ours(st, 0, &ours_wait_wall, &ours_gpu);
        if (status == BM_OK) {
            status = trial_ours(st, 1, &ours_ev_wall, NULL);
        }
        if (status != BM_OK) {
            snprintf(message, message_size, "%s: bm_sdpa trial failed: %s",
                     request->name, bm_status_str(status));
            return status;
        }
        st.oursEvent = (ours_ev_wall < ours_wait_wall) ? 1 : 0;
        st.oursGpuNs = ours_gpu;

        // Run both sides once on clean zeroed outputs for verification.
        memset(st.oursO.contents, 0, plan.o_bytes);
        memset(st.baseO.contents, 0, plan.o_bytes);
        status = run_ours_once(st, st.oursEvent, NULL);
        if (status == BM_OK) {
            status = run_cand_once(st.winner, st.winner.useEvent, NULL);
        }
        if (status != BM_OK) {
            snprintf(message, message_size, "%s: verification run failed: %s",
                     request->name, bm_status_str(status));
            return status;
        }

        // Apply --corrupt injection right before checking.
        if (request->corrupt == VS_OURS) {
            ((uint16_t *)st.oursO.contents)[0] = 0x7e00u;
        } else if (request->corrupt == VS_BASE) {
            ((uint16_t *)st.baseO.contents)[0] = 0x7e00u;
        }

        check_sdpa_side(&desc, (const uint16_t *)st.oursQ.contents,
                        (const uint16_t *)st.oursK.contents,
                        (const uint16_t *)st.oursV.contents,
                        (const uint16_t *)st.oursO.contents, st.oursGpuNs,
                        &pair->check_pass[VS_OURS], pair->check[VS_OURS],
                        sizeof pair->check[VS_OURS]);
        check_sdpa_side(&desc, (const uint16_t *)st.baseQ.contents,
                        (const uint16_t *)st.baseK.contents,
                        (const uint16_t *)st.baseV.contents,
                        (const uint16_t *)st.baseO.contents, st.baseGpuNs,
                        &pair->check_pass[VS_BASE], pair->check[VS_BASE],
                        sizeof pair->check[VS_BASE]);

        // Populate pair metadata, base_call, and trials string.
        pair->bytes = (double)(plan.q_bytes + plan.kv_bytes + plan.kv_bytes +
                               plan.o_bytes);
        pair->flops = 4.0 * (double)hq * (double)nq * (double)nkv *
                      (double)d_dim * ((causal && nq > 1u) ? 0.5 : 1.0);
        pair->calls = 1u;
        snprintf(pair->base_call, sizeof pair->base_call, "%s",
                 cand_names[chosen_idx].UTF8String);
        pair->trials[0] = '\0';
        size_t pos = 0;
        for (int i = 0; i < cand_count; i++) {
            int n_written = snprintf(
                pair->trials + pos, sizeof pair->trials - pos, "%s%s=%.1f",
                i == 0 ? "" : " ", cand_names[i].UTF8String, cand_wall[i]);
            if (n_written < 0 ||
                (size_t)n_written >= sizeof pair->trials - pos) {
                break;
            }
            pos += (size_t)n_written;
        }

        pair->state = (void *)CFBridgingRetain(st);
        pair->sample = sdpa_sample;
        pair->release = sdpa_release;
    }
    return BM_OK;
}
