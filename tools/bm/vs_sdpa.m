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
#define SDPA_MAX_CANDS 8

typedef enum sdpa_case_kind {
    SDPA_CASE_PREFILL = 0,
    SDPA_CASE_CAUSAL = 1,
    SDPA_CASE_GQA = 2,
    SDPA_CASE_DECODE = 3,
    SDPA_CASE_PAGED_F16 = 4,
    SDPA_CASE_KV8_F16 = 5,
    SDPA_CASE_KV4_F16 = 6,
    SDPA_CASE_PAGED_BATCH_F16 = 7,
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
        NSMutableArray<MPSGraphTensorData *> *orderedOut = [NSMutableArray new];
        NSDictionary<MPSGraphTensor *, MPSGraphTensorData *> *resMap =
            @{tout : dout};
        for (MPSGraphTensor *tt in exec.targetTensors) {
            MPSGraphTensorData *td = resMap[tt];
            if (td == nil) {
                return nil;
            }
            [orderedOut addObject:td];
        }
        cand.exec = exec;
        cand.execInputs = ordered;
        cand.execResults = orderedOut;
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
    if (strcmp(name, "gpu.sdpa.paged.f16") == 0) {
        *out = SDPA_CASE_PAGED_F16;
        return 1;
    }
    if (strcmp(name, "gpu.sdpa.kv8.f16") == 0) {
        *out = SDPA_CASE_KV8_F16;
        return 1;
    }
    if (strcmp(name, "gpu.sdpa.kv4.f16") == 0) {
        *out = SDPA_CASE_KV4_F16;
        return 1;
    }
    if (strcmp(name, "gpu.sdpa.paged.batch.f16") == 0) {
        *out = SDPA_CASE_PAGED_BATCH_F16;
        return 1;
    }
    return 0;
}

@interface BMVsSdpaPagedState : NSObject
@property(nonatomic, assign) bm_sdpa_paged_desc desc;
@property(nonatomic, assign) int oursEvent;
@property(nonatomic, strong) id<MTLBuffer> oursQ;
@property(nonatomic, strong) id<MTLBuffer> oursK;
@property(nonatomic, strong) id<MTLBuffer> oursV;
@property(nonatomic, strong) id<MTLBuffer> oursKS;
@property(nonatomic, strong) id<MTLBuffer> oursVS;
@property(nonatomic, strong) id<MTLBuffer> oursKZ;
@property(nonatomic, strong) id<MTLBuffer> oursVZ;
@property(nonatomic, strong) id<MTLBuffer> oursBt;
@property(nonatomic, strong) id<MTLBuffer> oursSl;
@property(nonatomic, strong) id<MTLBuffer> oursO;
@property(nonatomic, strong) id<MTLBuffer> baseQ;
@property(nonatomic, strong) id<MTLBuffer> baseK;
@property(nonatomic, strong) id<MTLBuffer> baseV;
@property(nonatomic, strong) id<MTLBuffer> baseKS;
@property(nonatomic, strong) id<MTLBuffer> baseVS;
@property(nonatomic, strong) id<MTLBuffer> baseKZ;
@property(nonatomic, strong) id<MTLBuffer> baseVZ;
@property(nonatomic, strong) id<MTLBuffer> baseBt;
@property(nonatomic, strong) id<MTLBuffer> baseMask;
@property(nonatomic, strong) id<MTLBuffer> baseO;
@property(nonatomic, strong) BMVsSdpaCand *winner;
@property(nonatomic, assign) double baseGpuNs;
@property(nonatomic, assign) double oursGpuNs;
@end

@implementation BMVsSdpaPagedState
@end

static void shuffle_u32_vs(uint32_t *arr, uint32_t n, uint32_t seed)
{
    for (uint32_t i = 0; i < n; i++) {
        arr[i] = i;
    }
    uint32_t s = seed != 0u ? seed : 1u;
    for (uint32_t i = n; i > 1u; i--) {
        s ^= s << 13;
        s ^= s >> 17;
        s ^= s << 5;
        uint32_t j = s % i;
        uint32_t tmp = arr[i - 1u];
        arr[i - 1u] = arr[j];
        arr[j] = tmp;
    }
}

static bm_status run_paged_ours_once(BMVsSdpaPagedState *st, int use_event,
                                     double *gpu_ns_out)
{
    @autoreleasepool {
        id<MTLCommandBuffer> cb = [sdpa_queue commandBuffer];
        if (cb == nil) {
            return BM_ERR_METAL;
        }
        bm_sdpa_paged_desc d = st.desc;
        bm_sdpa_paged_buffers bufs = {
            .q = (__bridge void *)st.oursQ,
            .k_cache = (__bridge void *)st.oursK,
            .v_cache = (__bridge void *)st.oursV,
            .k_scales = (__bridge void *)st.oursKS,
            .v_scales = (__bridge void *)st.oursVS,
            .k_zeros = (__bridge void *)st.oursKZ,
            .v_zeros = (__bridge void *)st.oursVZ,
            .block_tables = (__bridge void *)st.oursBt,
            .seq_lens = (__bridge void *)st.oursSl,
            .o = (__bridge void *)st.oursO,
        };
        bm_status rc =
            bm_sdpa_paged_encode(sdpa_engine, (__bridge void *)cb, &d, &bufs);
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

static bm_status trial_paged_ours(BMVsSdpaPagedState *st, int use_event,
                                  double *wall_ns_out, double *gpu_ns_out)
{
    uint64_t warmed = 0;
    for (int w = 0; w < 3 || warmed < SDPA_TRIAL_WARM_NS; w++) {
        uint64_t t0 = bm_cpu_now_ns();
        bm_status rc = run_paged_ours_once(st, use_event, NULL);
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
        bm_status rc = run_paged_ours_once(st, use_event,
                                           gpu_ns_out != NULL ? &gns : NULL);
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

static BMVsSdpaCand *build_paged_cand(NSString *name,
                                      const bm_sdpa_paged_desc *d,
                                      uint32_t num_groups, uint32_t padded_s,
                                      BMVsSdpaPagedState *st, int use_gnd,
                                      int gather_first, int use_exec,
                                      MPSGraphOptimization opt_level)
{
    MPSGraph *g = [MPSGraph new];
    uint32_t B = d->batch;
    uint32_t Hq = d->heads_q;
    uint32_t Hkv = d->heads_kv;
    uint32_t BS = d->block_size;
    uint32_t D = d->head_dim;
    uint32_t NB = d->num_blocks;
    uint32_t MB = d->max_blocks_per_seq;

    NSArray<NSNumber *> *q_sh = @[ @(B), @(Hq), @1, @(D) ];
    NSArray<NSNumber *> *kv_sh = @[ @(NB), @(Hkv), @(BS), @(D) ];
    NSArray<NSNumber *> *bt_sh =
        use_gnd ? @[ @(B), @(MB), @1 ] : @[ @(B * MB) ];
    MPSGraphTensor *tq = [g placeholderWithShape:q_sh
                                        dataType:MPSDataTypeFloat16
                                            name:@"q"];
    MPSGraphTensor *tbt = [g placeholderWithShape:bt_sh
                                         dataType:MPSDataTypeUInt32
                                             name:@"bt"];

    NSMutableDictionary<MPSGraphTensor *, MPSGraphTensorData *> *feeds =
        [NSMutableDictionary new];
    NSMutableDictionary<MPSGraphTensor *, MPSGraphShapedType *> *f_types =
        [NSMutableDictionary new];
    feeds[tq] = [[MPSGraphTensorData alloc] initWithMTLBuffer:st.baseQ
                                                        shape:q_sh
                                                     dataType:MPSDataTypeFloat16];
    f_types[tq] = [[MPSGraphShapedType alloc] initWithShape:q_sh
                                                   dataType:MPSDataTypeFloat16];
    feeds[tbt] = [[MPSGraphTensorData alloc] initWithMTLBuffer:st.baseBt
                                                         shape:bt_sh
                                                      dataType:MPSDataTypeUInt32];
    f_types[tbt] = [[MPSGraphShapedType alloc] initWithShape:bt_sh
                                                    dataType:MPSDataTypeUInt32];

    MPSGraphTensor *k_flat = nil, *v_flat = nil;
    NSArray<NSNumber *> *flat_sh = @[ @(B), @(Hkv), @(padded_s), @(D) ];

    if (d->kv_format == BM_SDPA_KV_NATIVE) {
        MPSGraphTensor *tk = [g placeholderWithShape:kv_sh
                                            dataType:MPSDataTypeFloat16
                                                name:@"k"];
        MPSGraphTensor *tv = [g placeholderWithShape:kv_sh
                                            dataType:MPSDataTypeFloat16
                                                name:@"v"];
        feeds[tk] =
            [[MPSGraphTensorData alloc] initWithMTLBuffer:st.baseK
                                                    shape:kv_sh
                                                 dataType:MPSDataTypeFloat16];
        feeds[tv] =
            [[MPSGraphTensorData alloc] initWithMTLBuffer:st.baseV
                                                    shape:kv_sh
                                                 dataType:MPSDataTypeFloat16];
        f_types[tk] =
            [[MPSGraphShapedType alloc] initWithShape:kv_sh
                                             dataType:MPSDataTypeFloat16];
        f_types[tv] =
            [[MPSGraphShapedType alloc] initWithShape:kv_sh
                                             dataType:MPSDataTypeFloat16];
        MPSGraphTensor *kg = nil, *vg = nil;
        if (use_gnd) {
            kg = [g gatherNDWithUpdatesTensor:tk
                                indicesTensor:tbt
                              batchDimensions:0
                                         name:@"gk"];
            vg = [g gatherNDWithUpdatesTensor:tv
                                indicesTensor:tbt
                              batchDimensions:0
                                         name:@"gv"];
        } else {
            NSArray<NSNumber *> *k2_sh = @[ @(NB), @(Hkv * BS * D) ];
            NSArray<NSNumber *> *k5_sh = @[ @(B), @(MB), @(Hkv), @(BS), @(D) ];
            MPSGraphTensor *tk2 =
                [g reshapeTensor:tk withShape:k2_sh name:nil];
            MPSGraphTensor *tv2 =
                [g reshapeTensor:tv withShape:k2_sh name:nil];
            kg = [g reshapeTensor:[g gatherWithUpdatesTensor:tk2
                                               indicesTensor:tbt
                                                        axis:0
                                             batchDimensions:0
                                                        name:@"gk"]
                        withShape:k5_sh
                             name:nil];
            vg = [g reshapeTensor:[g gatherWithUpdatesTensor:tv2
                                               indicesTensor:tbt
                                                        axis:0
                                             batchDimensions:0
                                                        name:@"gv"]
                        withShape:k5_sh
                             name:nil];
        }
        MPSGraphTensor *kt = [g transposeTensor:kg
                                      dimension:1
                                  withDimension:2
                                           name:nil];
        MPSGraphTensor *vt = [g transposeTensor:vg
                                      dimension:1
                                  withDimension:2
                                           name:nil];
        k_flat = [g reshapeTensor:kt withShape:flat_sh name:nil];
        v_flat = [g reshapeTensor:vt withShape:flat_sh name:nil];
    } else {
        MPSDataType qdt =
            (d->kv_format == BM_SDPA_KV_Q4)
                ? MPSDataTypeUInt4
                : (d->has_zeros ? MPSDataTypeUInt8 : MPSDataTypeInt8);
        NSArray<NSNumber *> *sc_sh = @[ @(NB), @(Hkv), @(BS), @(num_groups) ];
        MPSGraphTensor *tkq = [g placeholderWithShape:kv_sh
                                             dataType:qdt
                                                 name:@"kq"];
        MPSGraphTensor *tvq = [g placeholderWithShape:kv_sh
                                             dataType:qdt
                                                 name:@"vq"];
        MPSGraphTensor *tks = [g placeholderWithShape:sc_sh
                                             dataType:MPSDataTypeFloat16
                                                 name:@"ks"];
        MPSGraphTensor *tvs = [g placeholderWithShape:sc_sh
                                             dataType:MPSDataTypeFloat16
                                                 name:@"vs"];
        feeds[tkq] = [[MPSGraphTensorData alloc] initWithMTLBuffer:st.baseK
                                                             shape:kv_sh
                                                          dataType:qdt];
        feeds[tvq] = [[MPSGraphTensorData alloc] initWithMTLBuffer:st.baseV
                                                             shape:kv_sh
                                                          dataType:qdt];
        feeds[tks] =
            [[MPSGraphTensorData alloc] initWithMTLBuffer:st.baseKS
                                                    shape:sc_sh
                                                 dataType:MPSDataTypeFloat16];
        feeds[tvs] =
            [[MPSGraphTensorData alloc] initWithMTLBuffer:st.baseVS
                                                    shape:sc_sh
                                                 dataType:MPSDataTypeFloat16];
        f_types[tkq] = [[MPSGraphShapedType alloc] initWithShape:kv_sh
                                                        dataType:qdt];
        f_types[tvq] = [[MPSGraphShapedType alloc] initWithShape:kv_sh
                                                        dataType:qdt];
        f_types[tks] =
            [[MPSGraphShapedType alloc] initWithShape:sc_sh
                                             dataType:MPSDataTypeFloat16];
        f_types[tvs] =
            [[MPSGraphShapedType alloc] initWithShape:sc_sh
                                             dataType:MPSDataTypeFloat16];

        MPSGraphTensor *tkz = nil, *tvz = nil;
        if (d->has_zeros) {
            tkz = [g placeholderWithShape:sc_sh dataType:qdt name:@"kz"];
            tvz = [g placeholderWithShape:sc_sh dataType:qdt name:@"vz"];
            feeds[tkz] = [[MPSGraphTensorData alloc] initWithMTLBuffer:st.baseKZ
                                                                 shape:sc_sh
                                                              dataType:qdt];
            feeds[tvz] = [[MPSGraphTensorData alloc] initWithMTLBuffer:st.baseVZ
                                                                 shape:sc_sh
                                                              dataType:qdt];
            f_types[tkz] = [[MPSGraphShapedType alloc] initWithShape:sc_sh
                                                            dataType:qdt];
            f_types[tvz] = [[MPSGraphShapedType alloc] initWithShape:sc_sh
                                                            dataType:qdt];
        }

        if (gather_first && d->kv_format == BM_SDPA_KV_I8) {
            // Gather quantized pages first, then dequantize active pages.
            NSArray<NSNumber *> *g4_sh = @[ @(B * MB), @(Hkv), @(BS), @(D) ];
            NSArray<NSNumber *> *s4_sh =
                @[ @(B * MB), @(Hkv), @(BS), @(num_groups) ];
            MPSGraphTensor *kgq = [g gatherWithUpdatesTensor:tkq
                                               indicesTensor:tbt
                                                        axis:0
                                             batchDimensions:0
                                                        name:@"gkq"];
            MPSGraphTensor *vgq = [g gatherWithUpdatesTensor:tvq
                                               indicesTensor:tbt
                                                        axis:0
                                             batchDimensions:0
                                                        name:@"gvq"];
            MPSGraphTensor *kgs = [g gatherWithUpdatesTensor:tks
                                               indicesTensor:tbt
                                                        axis:0
                                             batchDimensions:0
                                                        name:@"gks"];
            MPSGraphTensor *vgs = [g gatherWithUpdatesTensor:tvs
                                               indicesTensor:tbt
                                                        axis:0
                                             batchDimensions:0
                                                        name:@"gvs"];
            kgq = [g reshapeTensor:kgq withShape:g4_sh name:nil];
            vgq = [g reshapeTensor:vgq withShape:g4_sh name:nil];
            kgs = [g reshapeTensor:kgs withShape:s4_sh name:nil];
            vgs = [g reshapeTensor:vgs withShape:s4_sh name:nil];
            MPSGraphTensor *k_dq = nil, *v_dq = nil;
            if (d->has_zeros) {
                MPSGraphTensor *kgz = [g gatherWithUpdatesTensor:tkz
                                                   indicesTensor:tbt
                                                            axis:0
                                                 batchDimensions:0
                                                            name:@"gkz"];
                MPSGraphTensor *vgz = [g gatherWithUpdatesTensor:tvz
                                                   indicesTensor:tbt
                                                            axis:0
                                                 batchDimensions:0
                                                            name:@"gvz"];
                kgz = [g reshapeTensor:kgz withShape:s4_sh name:nil];
                vgz = [g reshapeTensor:vgz withShape:s4_sh name:nil];
                k_dq = [g dequantizeTensor:kgq
                               scaleTensor:kgs
                           zeroPointTensor:kgz
                                  dataType:MPSDataTypeFloat16
                                      name:@"dqk"];
                v_dq = [g dequantizeTensor:vgq
                               scaleTensor:vgs
                           zeroPointTensor:vgz
                                  dataType:MPSDataTypeFloat16
                                      name:@"dqv"];
            } else {
                k_dq = [g dequantizeTensor:kgq
                               scaleTensor:kgs
                                  dataType:MPSDataTypeFloat16
                                      name:@"dqk"];
                v_dq = [g dequantizeTensor:vgq
                               scaleTensor:vgs
                                  dataType:MPSDataTypeFloat16
                                      name:@"dqv"];
            }
            NSArray<NSNumber *> *k5_sh = @[ @(B), @(MB), @(Hkv), @(BS), @(D) ];
            MPSGraphTensor *k5 = [g reshapeTensor:k_dq withShape:k5_sh name:nil];
            MPSGraphTensor *v5 = [g reshapeTensor:v_dq withShape:k5_sh name:nil];
            MPSGraphTensor *kt = [g transposeTensor:k5
                                          dimension:1
                                      withDimension:2
                                               name:nil];
            MPSGraphTensor *vt = [g transposeTensor:v5
                                          dimension:1
                                      withDimension:2
                                               name:nil];
            k_flat = [g reshapeTensor:kt withShape:flat_sh name:nil];
            v_flat = [g reshapeTensor:vt withShape:flat_sh name:nil];
        } else {
            // Dequantize pages to FP16 first, then gather active pages.
            MPSGraphTensor *kd = nil, *vd = nil;
            if (d->has_zeros) {
                kd = [g dequantizeTensor:tkq
                             scaleTensor:tks
                         zeroPointTensor:tkz
                                dataType:MPSDataTypeFloat16
                                    name:@"dqk"];
                vd = [g dequantizeTensor:tvq
                             scaleTensor:tvs
                         zeroPointTensor:tvz
                                dataType:MPSDataTypeFloat16
                                    name:@"dqv"];
            } else {
                kd = [g dequantizeTensor:tkq
                             scaleTensor:tks
                                dataType:MPSDataTypeFloat16
                                    name:@"dqk"];
                vd = [g dequantizeTensor:tvq
                             scaleTensor:tvs
                                dataType:MPSDataTypeFloat16
                                    name:@"dqv"];
            }
            MPSGraphTensor *kg = nil, *vg = nil;
            if (use_gnd) {
                kg = [g gatherNDWithUpdatesTensor:kd
                                    indicesTensor:tbt
                                  batchDimensions:0
                                             name:@"gk"];
                vg = [g gatherNDWithUpdatesTensor:vd
                                    indicesTensor:tbt
                                  batchDimensions:0
                                             name:@"gv"];
            } else {
                NSArray<NSNumber *> *k2_sh = @[ @(NB), @(Hkv * BS * D) ];
                NSArray<NSNumber *> *k5_sh =
                    @[ @(B), @(MB), @(Hkv), @(BS), @(D) ];
                MPSGraphTensor *k2 =
                    [g reshapeTensor:kd withShape:k2_sh name:nil];
                MPSGraphTensor *v2 =
                    [g reshapeTensor:vd withShape:k2_sh name:nil];
                kg = [g reshapeTensor:[g gatherWithUpdatesTensor:k2
                                                   indicesTensor:tbt
                                                            axis:0
                                                 batchDimensions:0
                                                            name:@"gk"]
                            withShape:k5_sh
                                 name:nil];
                vg = [g reshapeTensor:[g gatherWithUpdatesTensor:v2
                                                   indicesTensor:tbt
                                                            axis:0
                                                 batchDimensions:0
                                                            name:@"gv"]
                            withShape:k5_sh
                                 name:nil];
            }
            MPSGraphTensor *kt = [g transposeTensor:kg
                                          dimension:1
                                      withDimension:2
                                               name:nil];
            MPSGraphTensor *vt = [g transposeTensor:vg
                                          dimension:1
                                      withDimension:2
                                               name:nil];
            k_flat = [g reshapeTensor:kt withShape:flat_sh name:nil];
            v_flat = [g reshapeTensor:vt withShape:flat_sh name:nil];
        }
    }

    MPSGraphTensor *tmask = nil;
    if (st.baseMask != nil) {
        NSArray<NSNumber *> *m_sh = @[ @(B), @1, @1, @(padded_s) ];
        tmask = [g placeholderWithShape:m_sh
                               dataType:MPSDataTypeFloat16
                                   name:@"m"];
        feeds[tmask] =
            [[MPSGraphTensorData alloc] initWithMTLBuffer:st.baseMask
                                                    shape:m_sh
                                                 dataType:MPSDataTypeFloat16];
        f_types[tmask] =
            [[MPSGraphShapedType alloc] initWithShape:m_sh
                                             dataType:MPSDataTypeFloat16];
    }

    MPSGraphTensor *tout =
        [g scaledDotProductAttentionWithQueryTensor:tq
                                          keyTensor:k_flat
                                        valueTensor:v_flat
                                         maskTensor:tmask
                                              scale:d->scale
                                               name:@"sdpa"];
    if (tout == nil) {
        return nil;
    }

    MPSGraphTensorData *dout =
        [[MPSGraphTensorData alloc] initWithMTLBuffer:st.baseO
                                                shape:q_sh
                                             dataType:MPSDataTypeFloat16];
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
        MPSGraphDevice *gdev = [MPSGraphDevice deviceWithMTLDevice:sdpa_device];
        MPSGraphExecutable *exec = [g compileWithDevice:gdev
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
        NSMutableArray<MPSGraphTensorData *> *orderedOut = [NSMutableArray new];
        NSDictionary<MPSGraphTensor *, MPSGraphTensorData *> *resMap =
            @{tout : dout};
        for (MPSGraphTensor *tt in exec.targetTensors) {
            MPSGraphTensorData *td = resMap[tt];
            if (td == nil) {
                return nil;
            }
            [orderedOut addObject:td];
        }
        cand.exec = exec;
        cand.execInputs = ordered;
        cand.execResults = orderedOut;
    } else {
        MPSGraphExecutionDescriptor *ed = [MPSGraphExecutionDescriptor new];
        ed.compilationDescriptor = cd;
        cand.execDesc = ed;
    }
    return cand;
}

static inline double dequant_kv_elem(const bm_sdpa_paged_desc *d,
                                     uint32_t ng, const void *kv_buf,
                                     const uint16_t *sc_buf,
                                     const uint8_t *zp_buf, size_t tok_idx,
                                     uint32_t c)
{
    if (d->kv_format == BM_SDPA_KV_NATIVE) {
        const uint16_t *p = (const uint16_t *)kv_buf;
        return (double)f16_to_f32(p[tok_idx * d->head_dim + c]);
    }
    uint32_t g = c / d->group_size;
    size_t gi = tok_idx * ng + g;
    __fp16 s16;
    memcpy(&s16, &sc_buf[gi], sizeof s16);
    if (d->kv_format == BM_SDPA_KV_I8) {
        const uint8_t *q = (const uint8_t *)kv_buf;
        int zv = d->has_zeros ? (int)zp_buf[gi] : 0;
        int qv = d->has_zeros ? (int)q[tok_idx * d->head_dim + c]
                              : (int)(int8_t)q[tok_idx * d->head_dim + c];
        __fp16 v = s16 * (__fp16)(qv - zv);
        return (double)(float)v;
    }
    const uint8_t *q4 = (const uint8_t *)kv_buf;
    uint8_t qb = q4[tok_idx * (d->head_dim / 2u) + (c >> 1)];
    int qv = (c & 1u) ? (int)((qb >> 4) & 0xFu) : (int)(qb & 0xFu);
    int zv = 0;
    if (d->has_zeros) {
        uint8_t zb = zp_buf[gi >> 1];
        zv = (gi & 1u) ? (int)((zb >> 4) & 0xFu) : (int)(zb & 0xFu);
    }
    __fp16 v = s16 * (__fp16)(qv - zv);
    return (double)(float)v;
}

static void cpu_ref_paged_f16_row(const bm_sdpa_paged_desc *d, uint32_t ng,
                                  const uint16_t *q, const void *k_buf,
                                  const void *v_buf, const uint16_t *ks,
                                  const uint16_t *vs, const uint8_t *kz,
                                  const uint8_t *vz, const uint32_t *bt,
                                  const uint32_t *slens, uint32_t bi,
                                  uint32_t hi, double *out_row)
{
    uint32_t kvh = hi / (d->heads_q / d->heads_kv);
    uint32_t sl = slens[bi];
    if (sl > d->max_seq_kv) {
        sl = d->max_seq_kv;
    }
    for (uint32_t c = 0; c < d->head_dim; c++) {
        out_row[c] = 0.0;
    }
    if (sl == 0u) {
        return;
    }
    double *scores = malloc((size_t)sl * sizeof(double));
    if (scores == NULL) {
        for (uint32_t c = 0; c < d->head_dim; c++) {
            out_row[c] = NAN;
        }
        return;
    }
    const uint32_t *bt_row = bt + (size_t)bi * d->max_blocks_per_seq;
    size_t qoff = ((size_t)bi * d->heads_q + hi) * d->head_dim;
    double mmax = -INFINITY;
    for (uint32_t k = 0; k < sl; k++) {
        uint32_t lb = k / d->block_size;
        uint32_t t = k - lb * d->block_size;
        uint32_t pb = bt_row[lb];
        size_t tok_idx =
            ((size_t)pb * d->heads_kv + kvh) * d->block_size + t;
        double dot = 0.0;
        for (uint32_t c = 0; c < d->head_dim; c++) {
            dot += (double)f16_to_f32(q[qoff + c]) *
                   dequant_kv_elem(d, ng, k_buf, ks, kz, tok_idx, c);
        }
        double sc = dot * (double)d->scale;
        scores[k] = sc;
        if (sc > mmax) {
            mmax = sc;
        }
    }
    double sum = 0.0;
    for (uint32_t k = 0; k < sl; k++) {
        scores[k] = exp(scores[k] - mmax);
        sum += scores[k];
    }
    for (uint32_t k = 0; k < sl; k++) {
        double w = (sum > 0.0) ? (scores[k] / sum) : 0.0;
        uint32_t lb = k / d->block_size;
        uint32_t t = k - lb * d->block_size;
        uint32_t pb = bt_row[lb];
        size_t tok_idx =
            ((size_t)pb * d->heads_kv + kvh) * d->block_size + t;
        for (uint32_t c = 0; c < d->head_dim; c++) {
            out_row[c] +=
                w * dequant_kv_elem(d, ng, v_buf, vs, vz, tok_idx, c);
        }
    }
    free(scores);
}

static void check_sdpa_paged_side(const bm_sdpa_paged_desc *d, uint32_t ng,
                                  const uint16_t *q, const void *k_buf,
                                  const void *v_buf, const uint16_t *ks,
                                  const uint16_t *vs, const uint8_t *kz,
                                  const uint8_t *vz, const uint32_t *bt,
                                  const uint32_t *slens, const uint16_t *o,
                                  double gpu_ns, int *pass_out, char *text,
                                  size_t size)
{
    double *ref = malloc((size_t)d->head_dim * sizeof(double));
    if (ref == NULL) {
        *pass_out = 0;
        snprintf(text, size, "out of memory in check");
        return;
    }
    uint64_t total_rows = (uint64_t)d->batch * d->heads_q;
    uint32_t want_rows = 32u;
    if (d->max_seq_kv > 65536u) {
        want_rows = 4u;
    } else if (d->max_seq_kv > 16384u) {
        want_rows = 8u;
    }
    if (want_rows > total_rows) {
        want_rows = (uint32_t)total_rows;
    }
    int full = ((uint64_t)total_rows * d->max_seq_kv <= SDPA_FULL_CHECK_MAX);
    if (full) {
        want_rows = (uint32_t)total_rows;
    }

    double max_err = 0.0;
    uint64_t bad = 0;
    uint32_t checked = 0;
    uint32_t state = 0x517cc1b7u;
    for (uint32_t r = 0; r < want_rows; r++) {
        uint32_t bi = 0u, hi = 0u;
        if (full) {
            bi = r / d->heads_q;
            hi = r % d->heads_q;
        } else if (r == 0u) {
            bi = 0u;
            hi = 0u;
        } else if (r == 1u) {
            bi = d->batch - 1u;
            hi = d->heads_q - 1u;
        } else if (r == 2u) {
            bi = d->batch / 2u;
            hi = d->heads_q / 2u;
        } else if (r == 3u) {
            bi = 0u;
            hi = d->heads_q - 1u;
        } else {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            uint64_t idx = (uint64_t)state % total_rows;
            bi = (uint32_t)(idx / d->heads_q);
            hi = (uint32_t)(idx % d->heads_q);
        }
        cpu_ref_paged_f16_row(d, ng, q, k_buf, v_buf, ks, vs, kz, vz, bt, slens,
                              bi, hi, ref);
        size_t ooff = ((size_t)bi * d->heads_q + hi) * d->head_dim;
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
        checked++;
    }
    free(ref);
    *pass_out = (bad == 0);
    snprintf(text, size, "rows=%u max_err=%.2e bad=%llu gpu_ns=%.1f", checked,
             max_err, (unsigned long long)bad, gpu_ns);
}

static bm_status sdpa_paged_sample(void *ctx, int side, uint32_t calls,
                                   uint64_t *ns)
{
    BMVsSdpaPagedState *st = (__bridge BMVsSdpaPagedState *)ctx;
    @autoreleasepool {
        uint64_t begin = bm_cpu_now_ns();
        for (uint32_t i = 0; i < calls; i++) {
            bm_status rc;
            if (side == VS_OURS) {
                rc = run_paged_ours_once(st, st.oursEvent, NULL);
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

static void sdpa_paged_release(void *ctx)
{
    if (ctx == NULL) {
        return;
    }
    @autoreleasepool {
        BMVsSdpaPagedState *st = (__bridge_transfer BMVsSdpaPagedState *)ctx;
        (void)st;
    }
}

static bm_status vs_sdpa_paged_prepare(sdpa_case_kind kind,
                                       const vs_request *request, vs_pair *pair,
                                       char *message, size_t message_size)
{
    if (request->dim_count != 3) {
        snprintf(message, message_size, "%s takes a size of %s", request->name,
                 (kind == SDPA_CASE_PAGED_BATCH_F16) ? "BxSxD" : "HxSxD");
        return BM_ERR_ARG;
    }
    uint64_t d0 = request->dims[0];
    uint64_t s = request->dims[1];
    uint64_t d_dim = request->dims[2];
    if (d0 == 0 || s == 0 || (d_dim != 64u && d_dim != 128u) || s > 131072u) {
        snprintf(message, message_size,
                 "%s: dimensions %llux%llux%llu out of range (D=64|128, S<=131072)",
                 request->name, (unsigned long long)d0, (unsigned long long)s,
                 (unsigned long long)d_dim);
        return BM_ERR_ARG;
    }
    uint32_t B = 1u, Hq = 32u, Hkv = 8u;
    if (kind == SDPA_CASE_PAGED_BATCH_F16) {
        if (d0 > 128u) {
            snprintf(message, message_size, "%s: batch %llu > 128",
                     request->name, (unsigned long long)d0);
            return BM_ERR_ARG;
        }
        B = (uint32_t)d0;
        Hq = 32u;
        Hkv = 8u;
    } else {
        if (d0 > 1024u) {
            snprintf(message, message_size, "%s: heads %llu > 1024",
                     request->name, (unsigned long long)d0);
            return BM_ERR_ARG;
        }
        B = 1u;
        Hq = (uint32_t)d0;
        Hkv = (Hq >= 4u && (Hq % 4u) == 0u) ? (Hq / 4u) : Hq;
    }

    const uint32_t BS = 16u;
    uint32_t max_seq = (uint32_t)s;
    uint32_t max_blks = (max_seq + BS - 1u) / BS;
    uint32_t padded_s = max_blks * BS;

    uint32_t *seq_lens = malloc((size_t)B * sizeof(uint32_t));
    if (seq_lens == NULL) {
        return BM_ERR_MEMORY;
    }
    uint32_t used_blks = 0u;
    uint64_t active_tokens = 0u;
    int need_mask = (padded_s != max_seq);
    for (uint32_t b = 0; b < B; b++) {
        uint32_t sl = max_seq;
        if (kind == SDPA_CASE_PAGED_BATCH_F16 && B > 1u && b + 1u < B) {
            uint64_t frac = ((uint64_t)max_seq * (uint64_t)(b + 1u)) / B;
            uint32_t jitter = (b * 7u + 3u) % 15u;
            sl = (frac > jitter + 1u) ? (uint32_t)(frac - jitter) : 1u;
            if (sl > max_seq) {
                sl = max_seq;
            }
            need_mask = 1;
        }
        seq_lens[b] = sl;
        used_blks += (sl + BS - 1u) / BS;
        active_tokens += sl;
    }
    uint32_t num_blocks = used_blks + 4u;

    bm_sdpa_kv_format fmt = BM_SDPA_KV_NATIVE;
    uint32_t gs = 0u;
    int has_zeros = 0;
    if (kind == SDPA_CASE_KV8_F16) {
        fmt = BM_SDPA_KV_I8;
        gs = 64u;
        has_zeros = 1;
    } else if (kind == SDPA_CASE_KV4_F16) {
        fmt = BM_SDPA_KV_Q4;
        gs = 64u;
        has_zeros = 1;
    }

    bm_sdpa_paged_desc desc = {
        .batch = B,
        .heads_q = Hq,
        .heads_kv = Hkv,
        .seq_q = 1u,
        .max_seq_kv = max_seq,
        .head_dim = (uint32_t)d_dim,
        .block_size = BS,
        .num_blocks = num_blocks,
        .max_blocks_per_seq = max_blks,
        .group_size = gs,
        .scale = 1.0f / sqrtf((float)d_dim),
        .causal = 1,
        .dtype = BM_SDPA_F16,
        .kv_format = fmt,
        .has_zeros = has_zeros,
    };
    bm_sdpa_paged_plan plan = {0};
    bm_status status = bm_sdpa_paged_plan_make(&desc, &plan);
    if (status != BM_OK) {
        free(seq_lens);
        snprintf(message, message_size, "%s: invalid paged SDPA shape: %s",
                 request->name, bm_status_str(status));
        return status;
    }

    pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
    status = open_sdpa_metal(message, message_size);
    if (status != BM_OK) {
        free(seq_lens);
        return status;
    }
    status = bm_sdpa_paged_prepare(sdpa_engine, &desc);
    if (status != BM_OK) {
        free(seq_lens);
        snprintf(message, message_size, "%s: bm_sdpa_paged_prepare failed: %s",
                 request->name, bm_status_str(status));
        return status;
    }

    @autoreleasepool {
        BMVsSdpaPagedState *st = [BMVsSdpaPagedState new];
        st.desc = desc;
        st.oursQ = [sdpa_device newBufferWithLength:plan.q_bytes
                                            options:MTLResourceStorageModeShared];
        st.oursK = [sdpa_device newBufferWithLength:plan.k_cache_bytes
                                            options:MTLResourceStorageModeShared];
        st.oursV = [sdpa_device newBufferWithLength:plan.v_cache_bytes
                                            options:MTLResourceStorageModeShared];
        st.oursBt = [sdpa_device
            newBufferWithLength:plan.block_table_bytes
                        options:MTLResourceStorageModeShared];
        st.oursSl = [sdpa_device
            newBufferWithLength:plan.seq_lens_bytes
                        options:MTLResourceStorageModeShared];
        st.oursO = [sdpa_device newBufferWithLength:plan.o_bytes
                                            options:MTLResourceStorageModeShared];
        st.baseQ = [sdpa_device newBufferWithLength:plan.q_bytes
                                            options:MTLResourceStorageModeShared];
        st.baseK = [sdpa_device newBufferWithLength:plan.k_cache_bytes
                                            options:MTLResourceStorageModeShared];
        st.baseV = [sdpa_device newBufferWithLength:plan.v_cache_bytes
                                            options:MTLResourceStorageModeShared];
        st.baseBt = [sdpa_device
            newBufferWithLength:plan.block_table_bytes
                        options:MTLResourceStorageModeShared];
        st.baseO = [sdpa_device newBufferWithLength:plan.o_bytes
                                            options:MTLResourceStorageModeShared];
        if (plan.k_scale_bytes > 0u) {
            st.oursKS = [sdpa_device
                newBufferWithLength:plan.k_scale_bytes
                            options:MTLResourceStorageModeShared];
            st.oursVS = [sdpa_device
                newBufferWithLength:plan.v_scale_bytes
                            options:MTLResourceStorageModeShared];
            st.baseKS = [sdpa_device
                newBufferWithLength:plan.k_scale_bytes
                            options:MTLResourceStorageModeShared];
            st.baseVS = [sdpa_device
                newBufferWithLength:plan.v_scale_bytes
                            options:MTLResourceStorageModeShared];
        }
        if (plan.k_zero_bytes > 0u) {
            st.oursKZ = [sdpa_device
                newBufferWithLength:plan.k_zero_bytes
                            options:MTLResourceStorageModeShared];
            st.oursVZ = [sdpa_device
                newBufferWithLength:plan.v_zero_bytes
                            options:MTLResourceStorageModeShared];
            st.baseKZ = [sdpa_device
                newBufferWithLength:plan.k_zero_bytes
                            options:MTLResourceStorageModeShared];
            st.baseVZ = [sdpa_device
                newBufferWithLength:plan.v_zero_bytes
                            options:MTLResourceStorageModeShared];
        }
        if (need_mask) {
            size_t mbytes = (size_t)B * padded_s * 2u;
            st.baseMask = [sdpa_device
                newBufferWithLength:mbytes
                            options:MTLResourceStorageModeShared];
        }
        if (!st.oursQ || !st.oursK || !st.oursV || !st.oursBt || !st.oursSl ||
            !st.oursO || !st.baseQ || !st.baseK || !st.baseV || !st.baseBt ||
            !st.baseO ||
            (plan.k_scale_bytes > 0u &&
             (!st.oursKS || !st.oursVS || !st.baseKS || !st.baseVS)) ||
            (plan.k_zero_bytes > 0u &&
             (!st.oursKZ || !st.oursVZ || !st.baseKZ || !st.baseVZ)) ||
            (need_mask && !st.baseMask)) {
            free(seq_lens);
            snprintf(message, message_size,
                     "%s: cannot allocate paged SDPA buffers", request->name);
            return BM_ERR_MEMORY;
        }

        // Populate shuffled physical page table and seq_lens.
        uint32_t *perm = malloc((size_t)num_blocks * sizeof(uint32_t));
        if (perm == NULL) {
            free(seq_lens);
            return BM_ERR_MEMORY;
        }
        shuffle_u32_vs(perm, num_blocks, 0x13579bdfu ^ max_seq ^ B);
        uint32_t *obt = (uint32_t *)st.oursBt.contents;
        uint32_t *bbt = (uint32_t *)st.baseBt.contents;
        memcpy(st.oursSl.contents, seq_lens, plan.seq_lens_bytes);
        uint32_t cur = 0u;
        for (uint32_t b = 0; b < B; b++) {
            uint32_t nb_b = (seq_lens[b] + BS - 1u) / BS;
            for (uint32_t lb = 0; lb < max_blks; lb++) {
                uint32_t pb = (lb < nb_b) ? perm[cur++] : perm[0];
                obt[(size_t)b * max_blks + lb] = pb;
                bbt[(size_t)b * max_blks + lb] = pb;
            }
        }
        free(perm);

        if (need_mask) {
            uint16_t *mp = (uint16_t *)st.baseMask.contents;
            uint16_t zero_h = f32_to_f16(0.0f);
            uint16_t neg_h = f32_to_f16(-65504.0f);
            for (uint32_t b = 0; b < B; b++) {
                uint32_t sl = seq_lens[b];
                for (uint32_t j = 0; j < padded_s; j++) {
                    mp[(size_t)b * padded_s + j] = (j < sl) ? zero_h : neg_h;
                }
            }
        }

        fill_f16((uint16_t *)st.oursQ.contents, plan.q_bytes / 2u, 0x9e3779b9u);
        memcpy(st.baseQ.contents, st.oursQ.contents, plan.q_bytes);

        size_t total_kv_elems = (size_t)num_blocks * Hkv * BS * d_dim;
        if (fmt == BM_SDPA_KV_NATIVE) {
            fill_f16((uint16_t *)st.oursK.contents, total_kv_elems, 0x2545f491u);
            fill_f16((uint16_t *)st.oursV.contents, total_kv_elems, 0x7f4a7c15u);
            memcpy(st.baseK.contents, st.oursK.contents, plan.k_cache_bytes);
            memcpy(st.baseV.contents, st.oursV.contents, plan.v_cache_bytes);
        } else {
            // Fill quantized K/V, scales, and zeros directly (avoids allocating
            // 500+ MiB FP16 staging at 128K context while preserving realistic
            // dynamic range across every group!).
            size_t tot_g = (size_t)num_blocks * Hkv * BS * plan.num_groups;
            uint32_t sk = 0x2545f491u, sv = 0x7f4a7c15u;
            uint8_t *kp = (uint8_t *)st.oursK.contents;
            uint8_t *vp = (uint8_t *)st.oursV.contents;
            for (size_t i = 0; i < plan.k_cache_bytes; i++) {
                sk ^= sk << 13; sk ^= sk >> 17; sk ^= sk << 5;
                sv ^= sv << 13; sv ^= sv >> 17; sv ^= sv << 5;
                kp[i] = (uint8_t)(sk & 0xFFu);
                vp[i] = (uint8_t)(sv & 0xFFu);
            }
            uint16_t *ksp = (uint16_t *)st.oursKS.contents;
            uint16_t *vsp = (uint16_t *)st.oursVS.contents;
            float sc_base = (fmt == BM_SDPA_KV_I8) ? (1.0f / 128.0f)
                                                   : (1.0f / 8.0f);
            for (size_t i = 0; i < tot_g; i++) {
                sk ^= sk << 13; sk ^= sk >> 17; sk ^= sk << 5;
                sv ^= sv << 13; sv ^= sv >> 17; sv ^= sv << 5;
                float s1 = sc_base * (0.5f + ((float)(sk & 0xFFu) / 255.0f));
                float s2 = sc_base * (0.5f + ((float)(sv & 0xFFu) / 255.0f));
                ksp[i] = f32_to_f16(s1);
                vsp[i] = f32_to_f16(s2);
            }
            if (has_zeros) {
                uint8_t *kzp = (uint8_t *)st.oursKZ.contents;
                uint8_t *vzp = (uint8_t *)st.oursVZ.contents;
                if (fmt == BM_SDPA_KV_I8) {
                    for (size_t i = 0; i < plan.k_zero_bytes; i++) {
                        sk ^= sk << 13; sk ^= sk >> 17; sk ^= sk << 5;
                        sv ^= sv << 13; sv ^= sv >> 17; sv ^= sv << 5;
                        kzp[i] = (uint8_t)(120u + (sk & 15u));
                        vzp[i] = (uint8_t)(120u + (sv & 15u));
                    }
                } else {
                    for (size_t i = 0; i < plan.k_zero_bytes; i++) {
                        sk ^= sk << 13; sk ^= sk >> 17; sk ^= sk << 5;
                        sv ^= sv << 13; sv ^= sv >> 17; sv ^= sv << 5;
                        uint8_t z0 = (uint8_t)(6u + (sk & 3u));
                        uint8_t z1 = (uint8_t)(6u + ((sk >> 4) & 3u));
                        uint8_t w0 = (uint8_t)(6u + (sv & 3u));
                        uint8_t w1 = (uint8_t)(6u + ((sv >> 4) & 3u));
                        kzp[i] = (uint8_t)(z0 | (z1 << 4));
                        vzp[i] = (uint8_t)(w0 | (w1 << 4));
                    }
                }
                memcpy(st.baseKZ.contents, st.oursKZ.contents,
                       plan.k_zero_bytes);
                memcpy(st.baseVZ.contents, st.oursVZ.contents,
                       plan.v_zero_bytes);
            }
            memcpy(st.baseK.contents, st.oursK.contents, plan.k_cache_bytes);
            memcpy(st.baseV.contents, st.oursV.contents, plan.v_cache_bytes);
            memcpy(st.baseKS.contents, st.oursKS.contents, plan.k_scale_bytes);
            memcpy(st.baseVS.contents, st.oursVS.contents, plan.v_scale_bytes);
        }
        memset(st.oursO.contents, 0, plan.o_bytes);
        memset(st.baseO.contents, 0, plan.o_bytes);

        // Build all official Apple MPSGraph candidates for this paged/quant case.
        NSMutableArray<BMVsSdpaCand *> *cands = [NSMutableArray new];
        if (fmt == BM_SDPA_KV_NATIVE) {
            BMVsSdpaCand *c1 = build_paged_cand(
                @"g2d.l1", &desc, plan.num_groups, padded_s, st, 0, 0, 0,
                MPSGraphOptimizationLevel1);
            BMVsSdpaCand *c2 = build_paged_cand(
                @"g2d.ex", &desc, plan.num_groups, padded_s, st, 0, 0, 1,
                MPSGraphOptimizationLevel1);
            BMVsSdpaCand *c3 = build_paged_cand(
                @"gnd.l1", &desc, plan.num_groups, padded_s, st, 1, 0, 0,
                MPSGraphOptimizationLevel1);
            BMVsSdpaCand *c4 = build_paged_cand(
                @"gnd.ex", &desc, plan.num_groups, padded_s, st, 1, 0, 1,
                MPSGraphOptimizationLevel1);
            BMVsSdpaCand *c5 = build_paged_cand(
                @"gnd.l0", &desc, plan.num_groups, padded_s, st, 1, 0, 0,
                MPSGraphOptimizationLevel0);
            if (c1) [cands addObject:c1];
            if (c2) [cands addObject:c2];
            if (c3) [cands addObject:c3];
            if (c4) [cands addObject:c4];
            if (c5) [cands addObject:c5];
        } else if (fmt == BM_SDPA_KV_I8) {
            BMVsSdpaCand *c1 = build_paged_cand(
                @"dqg.l1", &desc, plan.num_groups, padded_s, st, 0, 0, 0,
                MPSGraphOptimizationLevel1);
            BMVsSdpaCand *c2 = build_paged_cand(
                @"dqg.ex", &desc, plan.num_groups, padded_s, st, 0, 0, 1,
                MPSGraphOptimizationLevel1);
            BMVsSdpaCand *c3 = build_paged_cand(
                @"dqnd.l1", &desc, plan.num_groups, padded_s, st, 1, 0, 0,
                MPSGraphOptimizationLevel1);
            BMVsSdpaCand *c4 = build_paged_cand(
                @"dqnd.ex", &desc, plan.num_groups, padded_s, st, 1, 0, 1,
                MPSGraphOptimizationLevel1);
            BMVsSdpaCand *c5 = build_paged_cand(
                @"gdq.l1", &desc, plan.num_groups, padded_s, st, 0, 1, 0,
                MPSGraphOptimizationLevel1);
            if (c1) [cands addObject:c1];
            if (c2) [cands addObject:c2];
            if (c3) [cands addObject:c3];
            if (c4) [cands addObject:c4];
            if (c5) [cands addObject:c5];
        } else {
            BMVsSdpaCand *c1 = build_paged_cand(
                @"dq4.l1", &desc, plan.num_groups, padded_s, st, 0, 0, 0,
                MPSGraphOptimizationLevel1);
            BMVsSdpaCand *c2 = build_paged_cand(
                @"dq4.ex", &desc, plan.num_groups, padded_s, st, 0, 0, 1,
                MPSGraphOptimizationLevel1);
            BMVsSdpaCand *c3 = build_paged_cand(
                @"dq4nd.l1", &desc, plan.num_groups, padded_s, st, 1, 0, 0,
                MPSGraphOptimizationLevel1);
            BMVsSdpaCand *c4 = build_paged_cand(
                @"dq4nd.ex", &desc, plan.num_groups, padded_s, st, 1, 0, 1,
                MPSGraphOptimizationLevel1);
            BMVsSdpaCand *c5 = build_paged_cand(
                @"dq4.l0", &desc, plan.num_groups, padded_s, st, 0, 0, 0,
                MPSGraphOptimizationLevel0);
            if (c1) [cands addObject:c1];
            if (c2) [cands addObject:c2];
            if (c3) [cands addObject:c3];
            if (c4) [cands addObject:c4];
            if (c5) [cands addObject:c5];
        }

        if (cands.count == 0) {
            free(seq_lens);
            snprintf(message, message_size,
                     "%s: cannot build any paged MPSGraph candidate",
                     request->name);
            return BM_ERR_METAL;
        }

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
                free(seq_lens);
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
        double ev_wall = INFINITY;
        status = trial_cand(winner, 1, &ev_wall, NULL);
        if (status != BM_OK) {
            free(seq_lens);
            snprintf(message, message_size, "%s: event trial failed: %s",
                     request->name, bm_status_str(status));
            return status;
        }
        cand_names[cand_count] =
            [NSString stringWithFormat:@"%@.ev", winner.name];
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

        double ours_wait_wall = INFINITY, ours_ev_wall = INFINITY;
        double ours_gpu = 0.0;
        status = trial_paged_ours(st, 0, &ours_wait_wall, &ours_gpu);
        if (status == BM_OK) {
            status = trial_paged_ours(st, 1, &ours_ev_wall, NULL);
        }
        if (status != BM_OK) {
            free(seq_lens);
            snprintf(message, message_size, "%s: bm_sdpa_paged trial failed: %s",
                     request->name, bm_status_str(status));
            return status;
        }
        st.oursEvent = (ours_ev_wall < ours_wait_wall) ? 1 : 0;
        st.oursGpuNs = ours_gpu;

        // Clean verification run on zeroed outputs.
        memset(st.oursO.contents, 0, plan.o_bytes);
        memset(st.baseO.contents, 0, plan.o_bytes);
        status = run_paged_ours_once(st, st.oursEvent, NULL);
        if (status == BM_OK) {
            status = run_cand_once(st.winner, st.winner.useEvent, NULL);
        }
        if (status != BM_OK) {
            free(seq_lens);
            snprintf(message, message_size, "%s: verification run failed: %s",
                     request->name, bm_status_str(status));
            return status;
        }

        if (request->corrupt == VS_OURS) {
            ((uint16_t *)st.oursO.contents)[0] = 0x7e00u;
        } else if (request->corrupt == VS_BASE) {
            ((uint16_t *)st.baseO.contents)[0] = 0x7e00u;
        }

        check_sdpa_paged_side(
            &desc, plan.num_groups, (const uint16_t *)st.oursQ.contents,
            st.oursK.contents, st.oursV.contents,
            st.oursKS ? (const uint16_t *)st.oursKS.contents : NULL,
            st.oursVS ? (const uint16_t *)st.oursVS.contents : NULL,
            st.oursKZ ? (const uint8_t *)st.oursKZ.contents : NULL,
            st.oursVZ ? (const uint8_t *)st.oursVZ.contents : NULL,
            (const uint32_t *)st.oursBt.contents, seq_lens,
            (const uint16_t *)st.oursO.contents, st.oursGpuNs,
            &pair->check_pass[VS_OURS], pair->check[VS_OURS],
            sizeof pair->check[VS_OURS]);
        check_sdpa_paged_side(
            &desc, plan.num_groups, (const uint16_t *)st.baseQ.contents,
            st.baseK.contents, st.baseV.contents,
            st.baseKS ? (const uint16_t *)st.baseKS.contents : NULL,
            st.baseVS ? (const uint16_t *)st.baseVS.contents : NULL,
            st.baseKZ ? (const uint8_t *)st.baseKZ.contents : NULL,
            st.baseVZ ? (const uint8_t *)st.baseVZ.contents : NULL,
            (const uint32_t *)st.baseBt.contents, seq_lens,
            (const uint16_t *)st.baseO.contents, st.baseGpuNs,
            &pair->check_pass[VS_BASE], pair->check[VS_BASE],
            sizeof pair->check[VS_BASE]);

        double active_kv_bytes = 0.0;
        if (fmt == BM_SDPA_KV_NATIVE) {
            active_kv_bytes = (double)active_tokens * (double)Hkv *
                              (double)d_dim * 2.0;
        } else if (fmt == BM_SDPA_KV_I8) {
            active_kv_bytes =
                (double)active_tokens * (double)Hkv *
                ((double)d_dim + (double)plan.num_groups * (has_zeros ? 3.0 : 2.0));
        } else {
            active_kv_bytes =
                (double)active_tokens * (double)Hkv *
                ((double)d_dim * 0.5 +
                 (double)plan.num_groups * (has_zeros ? 2.5 : 2.0));
        }
        pair->bytes = (double)(plan.q_bytes + plan.o_bytes + plan.seq_lens_bytes +
                               (size_t)used_blks * 4u) +
                      2.0 * active_kv_bytes;
        pair->flops =
            4.0 * (double)Hq * (double)active_tokens * (double)d_dim;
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
        free(seq_lens);

        pair->state = (void *)CFBridgingRetain(st);
        pair->sample = sdpa_paged_sample;
        pair->release = sdpa_paged_release;
    }
    return BM_OK;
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
    if (kind >= SDPA_CASE_PAGED_F16) {
        return vs_sdpa_paged_prepare(kind, request, pair, message,
                                     message_size);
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
        cand_names[cand_count] =
            [NSString stringWithFormat:@"%@.ev", winner.name];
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
