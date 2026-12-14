// SPDX-License-Identifier: Apache-2.0
#define ACCELERATE_NEW_LAPACK
#import <Accelerate/Accelerate.h>
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <MetalPerformanceShaders/MetalPerformanceShaders.h>
#import <MetalPerformanceShadersGraph/MetalPerformanceShadersGraph.h>
#include <dispatch/dispatch.h>

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "vs.h"

#include <baremetal/status.h>
#include <baremetal/timing.h>
#include <baremetal/train.h>

#define TRAIN_VS_TRIAL_SAMPLES 5
#define TRAIN_VS_TRIAL_WARM_NS 10000000ull
#define TRAIN_VS_SPIN_TIMEOUT_NS 15000000000ull
#define TRAIN_VS_MAX_CANDS 10

typedef enum train_vs_case {
    TRAIN_VS_XENT_F16 = 0,
    TRAIN_VS_ADAMW_GPU_F32 = 1,
    TRAIN_VS_ADAMW_HETERO_F32 = 2,
    TRAIN_VS_SDPA_BWD_F16 = 3,
    TRAIN_VS_RMSNORM_BWD_F16 = 4,
    TRAIN_VS_SWIGLU_BWD_F16 = 5,
} train_vs_case;

static id<MTLDevice> g_tr_dev;
static id<MTLCommandQueue> g_tr_queue;
static id<MTLSharedEvent> g_tr_ev;
static uint64_t g_tr_sig;

static bm_status open_train_metal(char *message, size_t message_size)
{
    if (g_tr_dev != nil) {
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
    g_tr_dev = dev;
    g_tr_queue = q;
    g_tr_ev = ev;
    return BM_OK;
}

static uint64_t splitmix64(uint64_t *s)
{
    uint64_t z = (*s += 0x9e3779b97f4a7c15ull);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    return z ^ (z >> 31);
}

static inline uint16_t f32_to_f16(float v)
{
    _Float16 h = (_Float16)v;
    uint16_t b;
    memcpy(&b, &h, sizeof b);
    return b;
}

static inline float f16_to_f32(uint16_t b)
{
    _Float16 h;
    memcpy(&h, &b, sizeof h);
    return (float)h;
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

static id<MTLBuffer> new_shared(size_t bytes)
{
    return [g_tr_dev newBufferWithLength:bytes > 0u ? bytes : 16u
                                 options:MTLResourceStorageModeShared];
}

static void fill_f16(uint16_t *p, size_t n, uint64_t seed, double scale)
{
    uint64_t rng = seed;
    for (size_t i = 0u; i < n; i++) {
        int32_t v = (int32_t)(splitmix64(&rng) & 2047u) - 1024;
        p[i] = f32_to_f16((float)(((double)v / 1024.0) * scale));
    }
}

static void fill_f32(float *p, size_t n, uint64_t seed, double scale)
{
    uint64_t rng = seed;
    for (size_t i = 0u; i < n; i++) {
        int32_t v = (int32_t)(splitmix64(&rng) & 2047u) - 1024;
        p[i] = (float)(((double)v / 1024.0) * scale);
    }
}

static void fill_pos_f32(float *p, size_t n, uint64_t seed, double lo,
                         double hi)
{
    uint64_t rng = seed;
    for (size_t i = 0u; i < n; i++) {
        double u = (double)(splitmix64(&rng) & 0xffffu) / 65535.0;
        p[i] = (float)(lo + u * (hi - lo));
    }
}

static bm_status wait_cb(id<MTLCommandBuffer> cb, int use_event,
                         double *gpu_ns_out)
{
    if (use_event && gpu_ns_out == NULL) {
        uint64_t sig = ++g_tr_sig;
        [cb encodeSignalEvent:g_tr_ev value:sig];
        [cb commit];
        uint64_t t0 = bm_cpu_now_ns();
        while (g_tr_ev.signaledValue < sig) {
            __asm__ volatile("yield");
            if (bm_cpu_now_ns() - t0 > TRAIN_VS_SPIN_TIMEOUT_NS) {
                [cb waitUntilCompleted];
                break;
            }
        }
        return cb.status == MTLCommandBufferStatusError ? BM_ERR_GPU : BM_OK;
    }
    [cb commit];
    [cb waitUntilCompleted];
    if (cb.status != MTLCommandBufferStatusCompleted) {
        return BM_ERR_GPU;
    }
    if (gpu_ns_out != NULL) {
        CFTimeInterval s = cb.GPUStartTime, e = cb.GPUEndTime;
        *gpu_ns_out = (e > s && s > 0.0) ? (e - s) * 1e9 : 0.0;
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Candidate Object (MPSGraph L1/L0/exL1/exL0 + Accelerate vDSP)
// ---------------------------------------------------------------------------

@interface BMVsTrainCand : NSObject
@property(nonatomic, copy) NSString *name;
@property(nonatomic, assign) int isCpuVdsp;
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

@implementation BMVsTrainCand
@end

static BMVsTrainCand *make_mpsg_cand(
    NSString *name, MPSGraph *g,
    NSDictionary<MPSGraphTensor *, MPSGraphTensorData *> *feeds,
    NSDictionary<MPSGraphTensor *, MPSGraphTensorData *> *results,
    MPSGraphOptimization opt_level, int use_exec)
{
    MPSGraphCompilationDescriptor *cd = [MPSGraphCompilationDescriptor new];
    cd.optimizationLevel = opt_level;
    BMVsTrainCand *cand = [BMVsTrainCand new];
    cand.name = name;
    cand.isCpuVdsp = 0;
    cand.useExec = use_exec;
    cand.useEvent = 0;
    cand.graph = g;
    cand.feeds = feeds;
    cand.results = results;

    if (use_exec) {
        NSMutableDictionary<MPSGraphTensor *, MPSGraphShapedType *> *ft =
            [NSMutableDictionary new];
        for (MPSGraphTensor *k in feeds) {
            MPSGraphTensorData *td = feeds[k];
            ft[k] = [[MPSGraphShapedType alloc] initWithShape:td.shape
                                                     dataType:td.dataType];
        }
        NSArray<MPSGraphTensor *> *targets = results.allKeys;
        MPSGraphDevice *gdev = [MPSGraphDevice deviceWithMTLDevice:g_tr_dev];
        MPSGraphExecutable *exec = nil;
        @try {
            exec = [g compileWithDevice:gdev
                                  feeds:ft
                          targetTensors:targets
                       targetOperations:nil
                  compilationDescriptor:cd];
        } @catch (NSException *ex) {
            (void)ex;
            return nil;
        }
        if (exec == nil) {
            return nil;
        }
        NSMutableArray<MPSGraphTensorData *> *ord_in = [NSMutableArray new];
        for (MPSGraphTensor *t in exec.feedTensors) {
            MPSGraphTensorData *td = feeds[t];
            if (td == nil) {
                return nil;
            }
            [ord_in addObject:td];
        }
        NSMutableArray<MPSGraphTensorData *> *ord_out = [NSMutableArray new];
        for (MPSGraphTensor *t in exec.targetTensors) {
            MPSGraphTensorData *td = results[t];
            if (td == nil) {
                return nil;
            }
            [ord_out addObject:td];
        }
        cand.exec = exec;
        cand.execInputs = ord_in;
        cand.execResults = ord_out;
    } else {
        MPSGraphExecutionDescriptor *ed = [MPSGraphExecutionDescriptor new];
        ed.compilationDescriptor = cd;
        cand.execDesc = ed;
    }
    return cand;
}

static void add_mpsg_variants(
    NSMutableArray<BMVsTrainCand *> *list, NSString *prefix, MPSGraph *g,
    NSDictionary<MPSGraphTensor *, MPSGraphTensorData *> *feeds,
    NSDictionary<MPSGraphTensor *, MPSGraphTensorData *> *results)
{
    const MPSGraphOptimization opts[2] = {MPSGraphOptimizationLevel1,
                                          MPSGraphOptimizationLevel0};
    const char *olbl[2] = {"L1", "L0"};
    for (int oi = 0; oi < 2; oi++) {
        for (int ex = 0; ex < 2; ex++) {
            NSString *nm = [NSString
                stringWithFormat:@"%@.%s%s", prefix, ex ? "ex" : "", olbl[oi]];
            BMVsTrainCand *c =
                make_mpsg_cand(nm, g, feeds, results, opts[oi], ex);
            if (c != nil) {
                [list addObject:c];
            }
        }
    }
}

// ---------------------------------------------------------------------------
// State Struct
// ---------------------------------------------------------------------------

typedef struct train_vs_state {
    train_vs_case which;
    uint32_t d0, d1, d2;
    uint64_t count;

    bm_train_xent_desc xent_desc;
    bm_train_adamw_desc adamw_desc;
    bm_train_sdpa_desc sdpa_desc;
    bm_train_rmsnorm_desc rms_desc;
    bm_train_swiglu_desc swiglu_desc;

    bm_gpu_train *eng;
    int ours_use_event;
    int is_hetero;

    // Ours buffers
    id<MTLBuffer> o_in0, o_in1, o_in2, o_in3, o_in4, o_in5;
    id<MTLBuffer> o_out0, o_out1, o_out2;

    // Base GPU buffers
    id<MTLBuffer> b_in0, b_in1, b_in2, b_in3, b_in4, b_in5;
    id<MTLBuffer> b_out0, b_out1, b_out2;
    id<MTLBuffer> b_aux; // causal mask for MPSGraph SDPA

    // AdamW immutable initial state (used ONLY in prepare for exact check!)
    float *adamw_p0;
    float *adamw_m0;
    float *adamw_v0;

    // Accelerate vDSP scratch for AdamW CPU baseline (preallocated outside timing)
    float *vdsp_p;
    float *vdsp_m;
    float *vdsp_v;
    float *vdsp_g;
    float *vdsp_t0;
    float *vdsp_t1;

    BMVsTrainCand *winner;
    double base_gpu_ns;
    double ours_gpu_ns;
} train_vs_state;

static void train_vs_release(void *ctx)
{
    train_vs_state *st = (train_vs_state *)ctx;
    if (st == NULL) {
        return;
    }
    bm_gpu_train_free(st->eng);
    st->o_in0 = nil;
    st->o_in1 = nil;
    st->o_in2 = nil;
    st->o_in3 = nil;
    st->o_in4 = nil;
    st->o_in5 = nil;
    st->o_out0 = nil;
    st->o_out1 = nil;
    st->o_out2 = nil;
    st->b_in0 = nil;
    st->b_in1 = nil;
    st->b_in2 = nil;
    st->b_in3 = nil;
    st->b_in4 = nil;
    st->b_in5 = nil;
    st->b_out0 = nil;
    st->b_out1 = nil;
    st->b_out2 = nil;
    st->b_aux = nil;
    st->winner = nil;
    free(st->adamw_p0);
    free(st->adamw_m0);
    free(st->adamw_v0);
    free(st->vdsp_p);
    free(st->vdsp_m);
    free(st->vdsp_v);
    free(st->vdsp_g);
    free(st->vdsp_t0);
    free(st->vdsp_t1);
    free(st);
}

// ---------------------------------------------------------------------------
// Accelerate vDSP AdamW Baseline (Multi-threaded across 10 P-cores via GCD!)
// ---------------------------------------------------------------------------

static void run_vdsp_adamw_once(train_vs_state *st)
{
    const uint64_t N = st->adamw_desc.count;
    const double bc1 =
        1.0 - pow((double)st->adamw_desc.beta1, (double)st->adamw_desc.step);
    const double bc2 =
        1.0 - pow((double)st->adamw_desc.beta2, (double)st->adamw_desc.step);
    const float decay = (float)(1.0 - (double)st->adamw_desc.lr *
                                          (double)st->adamw_desc.weight_decay);
    const float b1 = st->adamw_desc.beta1;
    const float omb1 = (float)(1.0 - (double)b1);
    const float b2 = st->adamw_desc.beta2;
    const float omb2 = (float)(1.0 - (double)b2);
    const float neg_step = -(float)((double)st->adamw_desc.lr / bc1);
    const float inv_bc2 = (float)(1.0 / bc2);
    const float eps = st->adamw_desc.eps;

    const size_t parts = 10u;
    dispatch_apply(parts,
                   dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
                   ^(size_t idx) {
                       uint64_t i0 = (N * idx) / parts;
                       uint64_t i1 = (N * (idx + 1u)) / parts;
                       vDSP_Length len = (vDSP_Length)(i1 - i0);
                       if (len == 0u) {
                           return;
                       }
                       float *p = st->vdsp_p + i0;
                       float *m = st->vdsp_m + i0;
                       float *v = st->vdsp_v + i0;
                       const float *g = st->vdsp_g + i0;
                       float *t0 = st->vdsp_t0 + i0;
                       float *t1 = st->vdsp_t1 + i0;
                       int ilen = (int)len;
                       // m = b1*m + (1-b1)*g
                       vDSP_vsmul(m, 1, &b1, m, 1, len);
                       vDSP_vsma(g, 1, &omb1, m, 1, m, 1, len);
                       // v = b2*v + (1-b2)*g^2
                       vDSP_vsq(g, 1, t0, 1, len);
                       vDSP_vsmul(v, 1, &b2, v, 1, len);
                       vDSP_vsma(t0, 1, &omb2, v, 1, v, 1, len);
                       // t0 = sqrt(v * inv_bc2) + eps
                       vDSP_vsmul(v, 1, &inv_bc2, t0, 1, len);
                       vvsqrtf(t1, t0, &ilen);
                       vDSP_vsadd(t1, 1, &eps, t0, 1, len);
                       // t1 = m / t0
                       vDSP_vdiv(t0, 1, m, 1, t1, 1, len);
                       // p = p * decay - step * t1
                       vDSP_vsmul(p, 1, &decay, p, 1, len);
                       vDSP_vsma(t1, 1, &neg_step, p, 1, p, 1, len);
                   });
}

// ---------------------------------------------------------------------------
// Single-Call Execution Helpers (Ours & Apple Candidates)
// ---------------------------------------------------------------------------

static bm_status run_ours_once(train_vs_state *st, int use_event,
                               double *gpu_ns_out)
{
    @autoreleasepool {
        if (st->is_hetero) {
            return bm_gpu_train_adamw(
                st->eng, &st->adamw_desc, (__bridge void *)st->o_in0,
                (__bridge void *)st->o_in3, (__bridge void *)st->o_in1,
                (__bridge void *)st->o_in2, NULL, NULL, gpu_ns_out);
        }
        id<MTLCommandBuffer> cb = [g_tr_queue commandBuffer];
        if (cb == nil) {
            return BM_ERR_METAL;
        }
        void *cbp = (__bridge void *)cb;
        bm_status rc = BM_ERR_ARG;
        switch (st->which) {
        case TRAIN_VS_XENT_F16:
            rc = bm_gpu_train_xent_encode(
                st->eng, cbp, &st->xent_desc, (__bridge void *)st->o_in0, 0u,
                (__bridge void *)st->o_in1, 0u, (__bridge void *)st->o_out2, 0u,
                (__bridge void *)st->o_out1, 0u, (__bridge void *)st->o_out0,
                0u);
            break;
        case TRAIN_VS_ADAMW_GPU_F32:
            rc = bm_gpu_train_adamw_encode(
                st->eng, cbp, &st->adamw_desc, (__bridge void *)st->o_in0, 0u,
                (__bridge void *)st->o_in3, 0u, (__bridge void *)st->o_in1, 0u,
                (__bridge void *)st->o_in2, 0u, NULL, 0u, NULL, 0u);
            break;
        case TRAIN_VS_SDPA_BWD_F16: {
            bm_train_sdpa_bwd_gpu_bufs bb = {
                (__bridge void *)st->o_in0,  0u,
                (__bridge void *)st->o_in1,  0u,
                (__bridge void *)st->o_in2,  0u,
                (__bridge void *)st->o_in3,  0u,
                (__bridge void *)st->o_in4,  0u,
                (__bridge void *)st->o_in5,  0u,
                (__bridge void *)st->o_out0, 0u,
                (__bridge void *)st->o_out1, 0u,
                (__bridge void *)st->o_out2, 0u,
            };
            rc = bm_gpu_train_sdpa_bwd_encode(st->eng, cbp, &st->sdpa_desc,
                                              &bb);
            break;
        }
        case TRAIN_VS_RMSNORM_BWD_F16:
            rc = bm_gpu_train_rmsnorm_bwd_encode(
                st->eng, cbp, &st->rms_desc, (__bridge void *)st->o_in0, 0u,
                (__bridge void *)st->o_in1, 0u, (__bridge void *)st->o_in2, 0u,
                (__bridge void *)st->o_out0, 0u, (__bridge void *)st->o_out1,
                0u);
            break;
        case TRAIN_VS_SWIGLU_BWD_F16:
            rc = bm_gpu_train_swiglu_bwd_encode(
                st->eng, cbp, &st->swiglu_desc, (__bridge void *)st->o_in0, 0u,
                (__bridge void *)st->o_in1, 0u, (__bridge void *)st->o_in2, 0u,
                (__bridge void *)st->o_out0, 0u, (__bridge void *)st->o_out1,
                0u);
            break;
        default:
            break;
        }
        if (rc != BM_OK) {
            return rc;
        }
        return wait_cb(cb, use_event, gpu_ns_out);
    }
}

static bm_status run_cand_once(train_vs_state *st, BMVsTrainCand *cand,
                               int use_event, double *gpu_ns_out)
{
    if (cand.isCpuVdsp) {
        run_vdsp_adamw_once(st);
        if (gpu_ns_out != NULL) {
            *gpu_ns_out = 0.0;
        }
        return BM_OK;
    }
    @autoreleasepool {
        MPSCommandBuffer *mcb =
            [MPSCommandBuffer commandBufferFromCommandQueue:g_tr_queue];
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
        return wait_cb(mcb, use_event, gpu_ns_out);
    }
}


// ---------------------------------------------------------------------------
// 100%-Element Pure-Double References & Verifiers (bound=acc_f32)
// ---------------------------------------------------------------------------

typedef struct train_vs_ref {
    // Xent
    double xent_loss;
    double *xent_dlogits; // [N * V]
    // AdamW
    double *adamw_p;
    double *adamw_m;
    double *adamw_v;
    // SDPA Bwd (also produces exact O_f16 and LSE_f32 for inputs!)
    double *sdpa_dq;
    double *sdpa_dk;
    double *sdpa_dv;
    // RMSNorm Bwd
    double *rms_dx;
    double *rms_dw;
    // SwiGLU Bwd
    double *swi_dg;
    double *swi_du;
} train_vs_ref;

static void ref_free(train_vs_ref *r)
{
    free(r->xent_dlogits);
    free(r->adamw_p);
    free(r->adamw_m);
    free(r->adamw_v);
    free(r->sdpa_dq);
    free(r->sdpa_dk);
    free(r->sdpa_dv);
    free(r->rms_dx);
    free(r->rms_dw);
    free(r->swi_dg);
    free(r->swi_du);
    memset(r, 0, sizeof *r);
}

static bm_status build_xent_ref(const train_vs_state *st, train_vs_ref *ref)
{
    uint32_t N = st->xent_desc.rows;
    uint32_t V = st->xent_desc.vocab;
    size_t nv = (size_t)N * V;
    ref->xent_dlogits = (double *)malloc(nv * sizeof(double));
    double *row_loss = (double *)calloc(N, sizeof(double));
    if (ref->xent_dlogits == NULL || row_loss == NULL) {
        free(row_loss);
        return BM_ERR_MEMORY;
    }
    const uint16_t *logits = (const uint16_t *)st->o_in0.contents;
    const uint32_t *targets = (const uint32_t *)st->o_in1.contents;
    double inv_n = 1.0 / (double)N;
    double *dl = ref->xent_dlogits;
    dispatch_apply(N, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
                   ^(size_t r) {
                       const uint16_t *xr = logits + r * V;
                       double *dr = dl + r * V;
                       uint32_t y = targets[r];
                       double m = -INFINITY;
                       for (uint32_t c = 0u; c < V; c++) {
                           double v = (double)f16_to_f32(xr[c]);
                           if (v > m) {
                               m = v;
                           }
                       }
                       double s = 0.0;
                       for (uint32_t c = 0u; c < V; c++) {
                           double e = exp((double)f16_to_f32(xr[c]) - m);
                           dr[c] = e;
                           s += e;
                       }
                       double lse = m + log(s);
                       row_loss[r] = lse - (double)f16_to_f32(xr[y]);
                       double inv_s = 1.0 / s;
                       for (uint32_t c = 0u; c < V; c++) {
                           double p = dr[c] * inv_s;
                           double g = p - ((c == y) ? 1.0 : 0.0);
                           dr[c] = g * inv_n;
                       }
                   });
    double total = 0.0;
    for (uint32_t r = 0u; r < N; r++) {
        total += row_loss[r];
    }
    ref->xent_loss = total * inv_n;
    free(row_loss);
    return BM_OK;
}

static bm_status build_adamw_ref(const train_vs_state *st, train_vs_ref *ref)
{
    uint64_t N = st->adamw_desc.count;
    ref->adamw_p = (double *)malloc((size_t)N * sizeof(double));
    ref->adamw_m = (double *)malloc((size_t)N * sizeof(double));
    ref->adamw_v = (double *)malloc((size_t)N * sizeof(double));
    if (ref->adamw_p == NULL || ref->adamw_m == NULL || ref->adamw_v == NULL) {
        return BM_ERR_MEMORY;
    }
    const float *p0 = st->adamw_p0;
    const float *m0 = st->adamw_m0;
    const float *v0 = st->adamw_v0;
    const float *g0 = (const float *)st->o_in3.contents;
    double b1 = (double)st->adamw_desc.beta1;
    double b2 = (double)st->adamw_desc.beta2;
    double lr = (double)st->adamw_desc.lr;
    double wd = (double)st->adamw_desc.weight_decay;
    double eps = (double)st->adamw_desc.eps;
    double bc1 = 1.0 - pow(b1, (double)st->adamw_desc.step);
    double bc2 = 1.0 - pow(b2, (double)st->adamw_desc.step);
    double decay = 1.0 - lr * wd;
    double step_sz = lr / bc1;
    double inv_bc2 = 1.0 / bc2;
    double *rp = ref->adamw_p, *rm = ref->adamw_m, *rv = ref->adamw_v;
    const size_t parts = 16u;
    dispatch_apply(parts,
                   dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
                   ^(size_t idx) {
                       uint64_t i0 = (N * idx) / parts;
                       uint64_t i1 = (N * (idx + 1u)) / parts;
                       for (uint64_t i = i0; i < i1; i++) {
                           double gv = (double)g0[i];
                           double mv = b1 * (double)m0[i] + (1.0 - b1) * gv;
                           double vv =
                               b2 * (double)v0[i] + (1.0 - b2) * gv * gv;
                           double pv = (double)p0[i] * decay -
                                       step_sz * mv / (sqrt(vv * inv_bc2) + eps);
                           rp[i] = pv;
                           rm[i] = mv;
                           rv[i] = vv;
                       }
                   });
    return BM_OK;
}

static bm_status build_sdpa_bwd_ref(train_vs_state *st, train_vs_ref *ref)
{
    uint32_t H = st->sdpa_desc.heads_q;
    uint32_t N = st->sdpa_desc.seq_q;
    uint32_t D = st->sdpa_desc.head_dim;
    double scale = (double)st->sdpa_desc.scale;
    size_t hnd = (size_t)H * N * D;
    size_t nd = (size_t)N * D;
    size_t nn = (size_t)N * N;

    ref->sdpa_dq = (double *)malloc(hnd * sizeof(double));
    ref->sdpa_dk = (double *)malloc(hnd * sizeof(double));
    ref->sdpa_dv = (double *)malloc(hnd * sizeof(double));
    double *q64 = (double *)malloc(nd * sizeof(double));
    double *k64 = (double *)malloc(nd * sizeof(double));
    double *v64 = (double *)malloc(nd * sizeof(double));
    double *o64 = (double *)malloc(nd * sizeof(double));
    double *do64 = (double *)malloc(nd * sizeof(double));
    double *S = (double *)malloc(nn * sizeof(double));
    double *dP = (double *)malloc(nn * sizeof(double));
    double *Dvec = (double *)malloc((size_t)N * sizeof(double));
    if (!ref->sdpa_dq || !ref->sdpa_dk || !ref->sdpa_dv || !q64 || !k64 ||
        !v64 || !o64 || !do64 || !S || !dP || !Dvec) {
        free(q64);
        free(k64);
        free(v64);
        free(o64);
        free(do64);
        free(S);
        free(dP);
        free(Dvec);
        return BM_ERR_MEMORY;
    }

    const uint16_t *Q16 = (const uint16_t *)st->o_in0.contents;
    const uint16_t *K16 = (const uint16_t *)st->o_in1.contents;
    const uint16_t *V16 = (const uint16_t *)st->o_in2.contents;
    uint16_t *O16_ours = (uint16_t *)st->o_in3.contents;
    uint16_t *O16_base = (uint16_t *)st->b_in3.contents;
    const uint16_t *dO16 = (const uint16_t *)st->o_in4.contents;
    float *LSE_ours = (float *)st->o_in5.contents;
    float *LSE_base = (float *)st->b_in5.contents;

    dispatch_queue_t dq =
        dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);

    for (uint32_t h = 0u; h < H; h++) {
        size_t off = (size_t)h * nd;
        for (size_t i = 0u; i < nd; i++) {
            q64[i] = (double)f16_to_f32(Q16[off + i]);
            k64[i] = (double)f16_to_f32(K16[off + i]);
            v64[i] = (double)f16_to_f32(V16[off + i]);
            do64[i] = (double)f16_to_f32(dO16[off + i]);
        }
        // 1. Exact forward S = scale * Q @ K^T -> P, LSE, O
        cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans, (int)N, (int)N,
                    (int)D, scale, q64, (int)D, k64, (int)D, 0.0, S, (int)N);
        float *lse_o = LSE_ours + (size_t)h * N;
        float *lse_b = LSE_base + (size_t)h * N;
        dispatch_apply(N, dq, ^(size_t i) {
            double *sr = S + i * N;
            double m = -INFINITY;
            for (size_t j = 0u; j <= i; j++) {
                if (sr[j] > m) {
                    m = sr[j];
                }
            }
            double sum = 0.0;
            for (size_t j = 0u; j <= i; j++) {
                double e = exp(sr[j] - m);
                sr[j] = e;
                sum += e;
            }
            for (size_t j = i + 1u; j < N; j++) {
                sr[j] = 0.0;
            }
            double lse = m + log(sum);
            lse_o[i] = (float)lse;
            lse_b[i] = (float)lse;
            double inv_s = 1.0 / sum;
            for (size_t j = 0u; j <= i; j++) {
                sr[j] *= inv_s;
            }
        });
        // O = P @ V
        cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, (int)N, (int)D,
                    (int)N, 1.0, S, (int)N, v64, (int)D, 0.0, o64, (int)D);
        for (size_t i = 0u; i < nd; i++) {
            uint16_t hv = f32_to_f16((float)o64[i]);
            O16_ours[off + i] = hv;
            O16_base[off + i] = hv;
            // Use exact FP16-quantized O to match input buffer passed to bwd!
            o64[i] = (double)f16_to_f32(hv);
        }
        // D_i = dot(O_i, dO_i)
        for (uint32_t i = 0u; i < N; i++) {
            double acc = 0.0;
            for (uint32_t d = 0u; d < D; d++) {
                acc += o64[(size_t)i * D + d] * do64[(size_t)i * D + d];
            }
            Dvec[i] = acc;
        }
        // 2. dV = P^T @ dO
        cblas_dgemm(CblasRowMajor, CblasTrans, CblasNoTrans, (int)N, (int)D,
                    (int)N, 1.0, S, (int)N, do64, (int)D, 0.0,
                    ref->sdpa_dv + off, (int)D);
        // 3. dP = dO @ V^T
        cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans, (int)N, (int)N,
                    (int)D, 1.0, do64, (int)D, v64, (int)D, 0.0, dP, (int)N);
        // 4. dS = P * (dP - D) * scale
        dispatch_apply(N, dq, ^(size_t i) {
            const double *pr = S + i * N;
            double *dsr = dP + i * N;
            double di = Dvec[i];
            for (size_t j = 0u; j <= i; j++) {
                dsr[j] = pr[j] * (dsr[j] - di) * scale;
            }
            for (size_t j = i + 1u; j < N; j++) {
                dsr[j] = 0.0;
            }
        });
        // 5. dQ = dS @ K, dK = dS^T @ Q
        cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, (int)N, (int)D,
                    (int)N, 1.0, dP, (int)N, k64, (int)D, 0.0,
                    ref->sdpa_dq + off, (int)D);
        cblas_dgemm(CblasRowMajor, CblasTrans, CblasNoTrans, (int)N, (int)D,
                    (int)N, 1.0, dP, (int)N, q64, (int)D, 0.0,
                    ref->sdpa_dk + off, (int)D);
    }

    free(q64);
    free(k64);
    free(v64);
    free(o64);
    free(do64);
    free(S);
    free(dP);
    free(Dvec);
    return BM_OK;
}

static bm_status build_rmsnorm_ref(const train_vs_state *st, train_vs_ref *ref)
{
    uint32_t N = st->rms_desc.rows;
    uint32_t D = st->rms_desc.dim;
    double eps = (double)st->rms_desc.eps;
    size_t nd = (size_t)N * D;
    ref->rms_dx = (double *)malloc(nd * sizeof(double));
    ref->rms_dw = (double *)calloc(D, sizeof(double));
    if (!ref->rms_dx || !ref->rms_dw) {
        return BM_ERR_MEMORY;
    }
    const uint16_t *X = (const uint16_t *)st->o_in0.contents;
    const uint16_t *W = (const uint16_t *)st->o_in1.contents;
    const uint16_t *dY = (const uint16_t *)st->o_in2.contents;
    double *r_dx = ref->rms_dx;
    double *r_dw = ref->rms_dw;

    const size_t parts = 10u;
    double *part_dw = (double *)calloc(parts * D, sizeof(double));
    if (!part_dw) {
        return BM_ERR_MEMORY;
    }
    dispatch_apply(parts,
                   dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
                   ^(size_t p) {
                       uint32_t r0 = (uint32_t)(((uint64_t)N * p) / parts);
                       uint32_t r1 =
                           (uint32_t)(((uint64_t)N * (p + 1u)) / parts);
                       double *ldw = part_dw + p * D;
                       for (uint32_t r = r0; r < r1; r++) {
                           const uint16_t *xr = X + (size_t)r * D;
                           const uint16_t *dyr = dY + (size_t)r * D;
                           double *dxr = r_dx + (size_t)r * D;
                           double ss = 0.0;
                           for (uint32_t c = 0u; c < D; c++) {
                               double xv = (double)f16_to_f32(xr[c]);
                               ss += xv * xv;
                           }
                           double inv = 1.0 / sqrt(ss / (double)D + eps);
                           double csum = 0.0;
                           for (uint32_t c = 0u; c < D; c++) {
                               double xv = (double)f16_to_f32(xr[c]);
                               double wv = (double)f16_to_f32(W[c]);
                               double dyv = (double)f16_to_f32(dyr[c]);
                               double xh = xv * inv;
                               ldw[c] += dyv * xh;
                               csum += (dyv * wv) * xh;
                           }
                           double cmean = csum / (double)D;
                           for (uint32_t c = 0u; c < D; c++) {
                               double xv = (double)f16_to_f32(xr[c]);
                               double wv = (double)f16_to_f32(W[c]);
                               double dyv = (double)f16_to_f32(dyr[c]);
                               double xh = xv * inv;
                               dxr[c] = (dyv * wv - xh * cmean) * inv;
                           }
                       }
                   });
    for (size_t p = 0u; p < parts; p++) {
        for (uint32_t c = 0u; c < D; c++) {
            r_dw[c] += part_dw[p * D + c];
        }
    }
    free(part_dw);
    return BM_OK;
}

static bm_status build_swiglu_ref(const train_vs_state *st, train_vs_ref *ref)
{
    uint32_t N = st->d0;
    uint32_t D = st->d1;
    size_t nd = (size_t)N * D;
    ref->swi_dg = (double *)malloc(nd * sizeof(double));
    ref->swi_du = (double *)malloc(nd * sizeof(double));
    if (!ref->swi_dg || !ref->swi_du) {
        return BM_ERR_MEMORY;
    }
    const uint16_t *G = (const uint16_t *)st->o_in0.contents;
    const uint16_t *U = (const uint16_t *)st->o_in1.contents;
    const uint16_t *dY = (const uint16_t *)st->o_in2.contents;
    double *rg = ref->swi_dg;
    double *ru = ref->swi_du;
    const size_t parts = 16u;
    dispatch_apply(parts,
                   dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
                   ^(size_t p) {
                       size_t i0 = (nd * p) / parts;
                       size_t i1 = (nd * (p + 1u)) / parts;
                       for (size_t i = i0; i < i1; i++) {
                           double gv = (double)f16_to_f32(G[i]);
                           double uv = (double)f16_to_f32(U[i]);
                           double dyv = (double)f16_to_f32(dY[i]);
                           double s = 1.0 / (1.0 + exp(-gv));
                           double silu = gv * s;
                           double dsilu = s * (1.0 + gv * (1.0 - s));
                           rg[i] = dyv * uv * dsilu;
                           ru[i] = dyv * silu;
                       }
                   });
    return BM_OK;
}

// Parallel 100%-element array check helpers
static void check_f16_arr(const uint16_t *got, const double *ref, size_t n,
                          double atol, double rtol, double *max_err_out,
                          size_t *bad_out, size_t *nonfin_out)
{
    const size_t parts = 10u;
    double p_max[10] = {0};
    size_t p_bad[10] = {0};
    size_t p_nf[10] = {0};
    double *pm = p_max;
    size_t *pb = p_bad;
    size_t *pnf = p_nf;
    dispatch_apply(parts,
                   dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
                   ^(size_t p) {
                       size_t i0 = (n * p) / parts;
                       size_t i1 = (n * (p + 1u)) / parts;
                       double me = 0.0;
                       size_t b = 0u, nf = 0u;
                       for (size_t i = i0; i < i1; i++) {
                           float v = f16_to_f32(got[i]);
                           if (!isfinite(v)) {
                               nf++;
                               continue;
                           }
                           double rv = ref[i];
                           double e = fabs((double)v - rv);
                           if (e > me) {
                               me = e;
                           }
                           if (e > atol + rtol * fabs(rv)) {
                               b++;
                           }
                       }
                       pm[p] = me;
                       pb[p] = b;
                       pnf[p] = nf;
                   });
    double me = 0.0;
    size_t bad = 0u, nf = 0u;
    for (size_t p = 0u; p < parts; p++) {
        if (p_max[p] > me) {
            me = p_max[p];
        }
        bad += p_bad[p];
        nf += p_nf[p];
    }
    *max_err_out = me;
    *bad_out = bad;
    *nonfin_out = nf;
}

static void check_f32_arr(const float *got, const double *ref, size_t n,
                          double atol, double rtol, double *max_err_out,
                          size_t *bad_out, size_t *nonfin_out)
{
    const size_t parts = 10u;
    double p_max[10] = {0};
    size_t p_bad[10] = {0};
    size_t p_nf[10] = {0};
    double *pm = p_max;
    size_t *pb = p_bad;
    size_t *pnf = p_nf;
    dispatch_apply(parts,
                   dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
                   ^(size_t p) {
                       size_t i0 = (n * p) / parts;
                       size_t i1 = (n * (p + 1u)) / parts;
                       double me = 0.0;
                       size_t b = 0u, nf = 0u;
                       for (size_t i = i0; i < i1; i++) {
                           float v = got[i];
                           if (!isfinite(v)) {
                               nf++;
                               continue;
                           }
                           double rv = ref[i];
                           double e = fabs((double)v - rv);
                           if (e > me) {
                               me = e;
                           }
                           if (e > atol + rtol * fabs(rv)) {
                               b++;
                           }
                       }
                       pm[p] = me;
                       pb[p] = b;
                       pnf[p] = nf;
                   });
    double me = 0.0;
    size_t bad = 0u, nf = 0u;
    for (size_t p = 0u; p < parts; p++) {
        if (p_max[p] > me) {
            me = p_max[p];
        }
        bad += p_bad[p];
        nf += p_nf[p];
    }
    *max_err_out = me;
    *bad_out = bad;
    *nonfin_out = nf;
}

static void verify_side(const train_vs_state *st, const train_vs_ref *ref,
                        int side, int is_vdsp, int do_corrupt, int *pass_out,
                        char *txt, size_t txt_sz)
{
    switch (st->which) {
    case TRAIN_VS_XENT_F16: {
        float lv = 0.0f;
        if (side == VS_OURS) {
            bm_train_xent_summary *sp =
                (bm_train_xent_summary *)st->o_out0.contents;
            if (do_corrupt) {
                sp->mean_loss = NAN;
            }
            lv = sp->mean_loss;
        } else {
            float *loss_p = (float *)st->b_out0.contents;
            if (do_corrupt) {
                loss_p[0] = NAN;
            }
            lv = loss_p[0];
        }
        uint16_t *dl_p = (uint16_t *)(side == VS_OURS ? st->o_out1.contents
                                                      : st->b_out1.contents);
        size_t nf = isfinite(lv) ? 0u : 1u;
        double lerr = isfinite(lv) ? fabs((double)lv - ref->xent_loss) : INFINITY;
        double ltol = 1e-3 + 1e-3 * fabs(ref->xent_loss);
        size_t bad = (nf == 0u && lerr > ltol) ? 1u : 0u;

        size_t nv = (size_t)st->xent_desc.rows * st->xent_desc.vocab;
        double d_atol = 1e-3 / (double)st->xent_desc.rows + 1e-5;
        double d_rtol = 5e-3;
        double d_me = 0.0;
        size_t d_bad = 0u, d_nf = 0u;
        check_f16_arr(dl_p, ref->xent_dlogits, nv, d_atol, d_rtol, &d_me,
                      &d_bad, &d_nf);
        bad += d_bad;
        nf += d_nf;
        *pass_out = (bad == 0u && nf == 0u) ? 1 : 0;
        snprintf(txt, txt_sz,
                 "loss_err=%.3g dl_err=%.3g bad=%zu nf=%zu bound=acc_f32",
                 shown_4g(lerr), shown_4g(d_me), bad, nf);
        break;
    }
    case TRAIN_VS_ADAMW_GPU_F32:
    case TRAIN_VS_ADAMW_HETERO_F32: {
        float *pp, *mp, *vp;
        if (side == VS_OURS) {
            pp = (float *)st->o_in0.contents;
            mp = (float *)st->o_in1.contents;
            vp = (float *)st->o_in2.contents;
        } else if (is_vdsp) {
            pp = st->vdsp_p;
            mp = st->vdsp_m;
            vp = st->vdsp_v;
        } else {
            pp = (float *)st->b_out0.contents;
            mp = (float *)st->b_out1.contents;
            vp = (float *)st->b_out2.contents;
        }
        if (do_corrupt) {
            pp[0] = NAN;
        }
        size_t n = (size_t)st->adamw_desc.count;
        double me0 = 0, me1 = 0, me2 = 0;
        size_t b0 = 0, b1 = 0, b2 = 0, nf0 = 0, nf1 = 0, nf2 = 0;
        check_f32_arr(pp, ref->adamw_p, n, 1e-5, 1e-5, &me0, &b0, &nf0);
        check_f32_arr(mp, ref->adamw_m, n, 1e-5, 1e-5, &me1, &b1, &nf1);
        check_f32_arr(vp, ref->adamw_v, n, 1e-5, 1e-5, &me2, &b2, &nf2);
        double me = fmax(me0, fmax(me1, me2));
        size_t bad = b0 + b1 + b2;
        size_t nf = nf0 + nf1 + nf2;
        *pass_out = (bad == 0u && nf == 0u) ? 1 : 0;
        snprintf(txt, txt_sz,
                 "max_err=%.3g tol=1e-5 bad=%zu nf=%zu bound=acc_f32",
                 shown_4g(me), bad, nf);
        break;
    }
    case TRAIN_VS_SDPA_BWD_F16: {
        uint16_t *dq = (uint16_t *)(side == VS_OURS ? st->o_out0.contents
                                                    : st->b_out0.contents);
        uint16_t *dk = (uint16_t *)(side == VS_OURS ? st->o_out1.contents
                                                    : st->b_out1.contents);
        uint16_t *dv = (uint16_t *)(side == VS_OURS ? st->o_out2.contents
                                                    : st->b_out2.contents);
        if (do_corrupt) {
            dq[0] = 0x7e00u; // FP16 quiet NaN
        }
        size_t hnd = (size_t)st->sdpa_desc.heads_q * st->sdpa_desc.seq_q *
                     st->sdpa_desc.head_dim;
        // Strict FP32-accumulated FP16 output tolerance (catches FP16 acc bugs)
        double atol = 8e-3;
        double rtol = 8e-3;
        double me0 = 0, me1 = 0, me2 = 0;
        size_t b0 = 0, b1 = 0, b2 = 0, nf0 = 0, nf1 = 0, nf2 = 0;
        check_f16_arr(dq, ref->sdpa_dq, hnd, atol, rtol, &me0, &b0, &nf0);
        check_f16_arr(dk, ref->sdpa_dk, hnd, atol, rtol, &me1, &b1, &nf1);
        check_f16_arr(dv, ref->sdpa_dv, hnd, atol, rtol, &me2, &b2, &nf2);
        double me = fmax(me0, fmax(me1, me2));
        size_t bad = b0 + b1 + b2;
        size_t nf = nf0 + nf1 + nf2;
        *pass_out = (bad == 0u && nf == 0u) ? 1 : 0;
        snprintf(txt, txt_sz,
                 "dQ=%.3g dK=%.3g dV=%.3g bad=%zu nf=%zu bound=acc_f32",
                 shown_4g(me0), shown_4g(me1), shown_4g(me2), bad, nf);
        (void)me;
        break;
    }
    case TRAIN_VS_RMSNORM_BWD_F16: {
        uint16_t *dx = (uint16_t *)(side == VS_OURS ? st->o_out0.contents
                                                    : st->b_out0.contents);
        uint16_t *dw = (uint16_t *)(side == VS_OURS ? st->o_out1.contents
                                                    : st->b_out1.contents);
        if (do_corrupt) {
            dx[0] = 0x7e00u;
        }
        size_t nd = (size_t)st->rms_desc.rows * st->rms_desc.dim;
        size_t d = (size_t)st->rms_desc.dim;
        double me_dx = 0, me_dw = 0;
        size_t b_dx = 0, b_dw = 0, nf_dx = 0, nf_dw = 0;
        check_f16_arr(dx, ref->rms_dx, nd, 3e-3, 5e-3, &me_dx, &b_dx, &nf_dx);
        double dw_atol = 5e-3 + 2e-5 * (double)st->rms_desc.rows;
        check_f16_arr(dw, ref->rms_dw, d, dw_atol, 5e-3, &me_dw, &b_dw, &nf_dw);
        size_t bad = b_dx + b_dw;
        size_t nf = nf_dx + nf_dw;
        *pass_out = (bad == 0u && nf == 0u) ? 1 : 0;
        snprintf(txt, txt_sz,
                 "dX=%.3g dW=%.3g bad=%zu nf=%zu bound=acc_f32",
                 shown_4g(me_dx), shown_4g(me_dw), bad, nf);
        break;
    }
    case TRAIN_VS_SWIGLU_BWD_F16: {
        uint16_t *dg = (uint16_t *)(side == VS_OURS ? st->o_out0.contents
                                                    : st->b_out0.contents);
        uint16_t *du = (uint16_t *)(side == VS_OURS ? st->o_out1.contents
                                                    : st->b_out1.contents);
        if (do_corrupt) {
            dg[0] = 0x7e00u;
        }
        size_t nd = (size_t)st->swiglu_desc.count;
        double me0 = 0, me1 = 0;
        size_t b0 = 0, b1 = 0, nf0 = 0, nf1 = 0;
        check_f16_arr(dg, ref->swi_dg, nd, 2e-3, 4e-3, &me0, &b0, &nf0);
        check_f16_arr(du, ref->swi_du, nd, 2e-3, 4e-3, &me1, &b1, &nf1);
        size_t bad = b0 + b1;
        size_t nf = nf0 + nf1;
        *pass_out = (bad == 0u && nf == 0u) ? 1 : 0;
        snprintf(txt, txt_sz,
                 "dG=%.3g dU=%.3g bad=%zu nf=%zu bound=acc_f32",
                 shown_4g(me0), shown_4g(me1), bad, nf);
        break;
    }
    }
}

// ---------------------------------------------------------------------------
// Honest Apple MPSGraph & Accelerate Candidate Builders
// ---------------------------------------------------------------------------

static void build_xent_cands(train_vs_state *st,
                             NSMutableArray<BMVsTrainCand *> *cands)
{
    NSUInteger N = st->xent_desc.rows;
    NSUInteger V = st->xent_desc.vocab;
    MPSGraphTensorData *td_x = [[MPSGraphTensorData alloc]
        initWithMTLBuffer:st->b_in0
                    shape:@[@(N), @(V)]
                 dataType:MPSDataTypeFloat16];
    MPSGraphTensorData *td_t = [[MPSGraphTensorData alloc]
        initWithMTLBuffer:st->b_in1
                    shape:@[@(N)]
                 dataType:MPSDataTypeInt32];
    MPSGraphTensorData *td_loss = [[MPSGraphTensorData alloc]
        initWithMTLBuffer:st->b_out0
                    shape:@[@1]
                 dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_dl = [[MPSGraphTensorData alloc]
        initWithMTLBuffer:st->b_out1
                    shape:@[@(N), @(V)]
                 dataType:MPSDataTypeFloat16];

    // Family A: MPSGraph autograd on softMaxCrossEntropyWithSourceTensor
    @try {
        MPSGraph *g = [MPSGraph new];
        MPSGraphTensor *x = [g placeholderWithShape:@[@(N), @(V)]
                                           dataType:MPSDataTypeFloat16
                                               name:@"x"];
        MPSGraphTensor *t = [g placeholderWithShape:@[@(N)]
                                           dataType:MPSDataTypeInt32
                                               name:@"t"];
        MPSGraphTensor *x32 = [g castTensor:x
                                     toType:MPSDataTypeFloat32
                                       name:nil];
        MPSGraphTensor *oh =
            [g oneHotWithIndicesTensor:t
                                 depth:V
                                  axis:1
                              dataType:MPSDataTypeFloat32
                               onValue:1.0
                              offValue:0.0
                                  name:nil];
        MPSGraphTensor *loss =
            [g softMaxCrossEntropyWithSourceTensor:x32
                                      labelsTensor:oh
                                              axis:1
                                     reductionType:MPSGraphLossReductionTypeMean
                                              name:nil];
        NSDictionary<MPSGraphTensor *, MPSGraphTensor *> *grads =
            [g gradientForPrimaryTensor:loss withTensors:@[x32] name:nil];
        MPSGraphTensor *gx = grads[x32];
        if (gx != nil) {
            MPSGraphTensor *loss1 = [g reshapeTensor:loss
                                           withShape:@[@1]
                                                name:nil];
            MPSGraphTensor *dl16 = [g castTensor:gx
                                          toType:MPSDataTypeFloat16
                                            name:nil];
            add_mpsg_variants(cands, @"mpsg.auto", g, @{x : td_x, t : td_t},
                              @{loss1 : td_loss, dl16 : td_dl});
        }
    } @catch (NSException *ex) {
        (void)ex;
    }

    // Family B: Explicit manual MPSGraph (softMax + gatherAlongAxis + oneHot)
    @try {
        MPSGraph *g = [MPSGraph new];
        MPSGraphTensor *x = [g placeholderWithShape:@[@(N), @(V)]
                                           dataType:MPSDataTypeFloat16
                                               name:@"x"];
        MPSGraphTensor *t = [g placeholderWithShape:@[@(N)]
                                           dataType:MPSDataTypeInt32
                                               name:@"t"];
        MPSGraphTensor *x32 = [g castTensor:x
                                     toType:MPSDataTypeFloat32
                                       name:nil];
        MPSGraphTensor *rmax = [g reductionMaximumWithTensor:x32
                                                        axis:1
                                                        name:nil];
        MPSGraphTensor *sh = [g subtractionWithPrimaryTensor:x32
                                             secondaryTensor:rmax
                                                        name:nil];
        MPSGraphTensor *ex = [g exponentWithTensor:sh name:nil];
        MPSGraphTensor *se = [g reductionSumWithTensor:ex axis:1 name:nil];
        MPSGraphTensor *lse =
            [g additionWithPrimaryTensor:rmax
                         secondaryTensor:[g logarithmWithTensor:se name:nil]
                                    name:nil];
        MPSGraphTensor *t2 = [g reshapeTensor:t
                                    withShape:@[@(N), @1]
                                         name:nil];
        MPSGraphTensor *pick = [g gatherAlongAxis:1
                                withUpdatesTensor:x32
                                    indicesTensor:t2
                                             name:nil];
        MPSGraphTensor *nll = [g subtractionWithPrimaryTensor:lse
                                              secondaryTensor:pick
                                                         name:nil];
        MPSGraphTensor *loss1 =
            [g reshapeTensor:[g meanOfTensor:nll axes:@[@0, @1] name:nil]
                   withShape:@[@1]
                        name:nil];
        MPSGraphTensor *inv_s = [g reciprocalWithTensor:se name:nil];
        MPSGraphTensor *probs = [g multiplicationWithPrimaryTensor:ex
                                                   secondaryTensor:inv_s
                                                              name:nil];
        MPSGraphTensor *oh =
            [g oneHotWithIndicesTensor:t
                                 depth:V
                                  axis:1
                              dataType:MPSDataTypeFloat32
                               onValue:1.0
                              offValue:0.0
                                  name:nil];
        MPSGraphTensor *diff = [g subtractionWithPrimaryTensor:probs
                                               secondaryTensor:oh
                                                          name:nil];
        MPSGraphTensor *inv_n = [g constantWithScalar:(1.0 / (double)N)
                                             dataType:MPSDataTypeFloat32];
        MPSGraphTensor *dl16 =
            [g castTensor:[g multiplicationWithPrimaryTensor:diff
                                             secondaryTensor:inv_n
                                                        name:nil]
                   toType:MPSDataTypeFloat16
                     name:nil];
        add_mpsg_variants(cands, @"mpsg.man", g, @{x : td_x, t : td_t},
                          @{loss1 : td_loss, dl16 : td_dl});
    } @catch (NSException *ex) {
        (void)ex;
    }
}

static void build_adamw_cands(train_vs_state *st,
                              NSMutableArray<BMVsTrainCand *> *cands)
{
    NSUInteger N = (NSUInteger)st->adamw_desc.count;
    MPSGraphTensorData *td_p = [[MPSGraphTensorData alloc]
        initWithMTLBuffer:st->b_in0
                    shape:@[@(N)]
                 dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_m = [[MPSGraphTensorData alloc]
        initWithMTLBuffer:st->b_in1
                    shape:@[@(N)]
                 dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_v = [[MPSGraphTensorData alloc]
        initWithMTLBuffer:st->b_in2
                    shape:@[@(N)]
                 dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_g = [[MPSGraphTensorData alloc]
        initWithMTLBuffer:st->b_in3
                    shape:@[@(N)]
                 dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_po = [[MPSGraphTensorData alloc]
        initWithMTLBuffer:st->b_out0
                    shape:@[@(N)]
                 dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_mo = [[MPSGraphTensorData alloc]
        initWithMTLBuffer:st->b_out1
                    shape:@[@(N)]
                 dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_vo = [[MPSGraphTensorData alloc]
        initWithMTLBuffer:st->b_out2
                    shape:@[@(N)]
                 dataType:MPSDataTypeFloat32];

    double b1 = (double)st->adamw_desc.beta1;
    double b2 = (double)st->adamw_desc.beta2;
    double bc1 = 1.0 - pow(b1, (double)st->adamw_desc.step);
    double bc2 = 1.0 - pow(b2, (double)st->adamw_desc.step);
    double decay =
        1.0 - (double)st->adamw_desc.lr * (double)st->adamw_desc.weight_decay;
    double step_sz = (double)st->adamw_desc.lr / bc1;
    double inv_bc2 = 1.0 / bc2;

    @try {
        MPSGraph *g = [MPSGraph new];
        MPSGraphTensor *tp = [g placeholderWithShape:@[@(N)]
                                            dataType:MPSDataTypeFloat32
                                                name:@"p"];
        MPSGraphTensor *tm = [g placeholderWithShape:@[@(N)]
                                            dataType:MPSDataTypeFloat32
                                                name:@"m"];
        MPSGraphTensor *tv = [g placeholderWithShape:@[@(N)]
                                            dataType:MPSDataTypeFloat32
                                                name:@"v"];
        MPSGraphTensor *tg = [g placeholderWithShape:@[@(N)]
                                            dataType:MPSDataTypeFloat32
                                                name:@"g"];
        MPSGraphTensor *cb1 = [g constantWithScalar:b1
                                           dataType:MPSDataTypeFloat32];
        MPSGraphTensor *comb1 = [g constantWithScalar:(1.0 - b1)
                                             dataType:MPSDataTypeFloat32];
        MPSGraphTensor *cb2 = [g constantWithScalar:b2
                                           dataType:MPSDataTypeFloat32];
        MPSGraphTensor *comb2 = [g constantWithScalar:(1.0 - b2)
                                             dataType:MPSDataTypeFloat32];
        MPSGraphTensor *cdec = [g constantWithScalar:decay
                                            dataType:MPSDataTypeFloat32];
        MPSGraphTensor *cstp = [g constantWithScalar:step_sz
                                            dataType:MPSDataTypeFloat32];
        MPSGraphTensor *cinv2 = [g constantWithScalar:inv_bc2
                                             dataType:MPSDataTypeFloat32];
        MPSGraphTensor *ceps = [g constantWithScalar:(double)st->adamw_desc.eps
                                            dataType:MPSDataTypeFloat32];

        MPSGraphTensor *m1 = [g additionWithPrimaryTensor:
                                    [g multiplicationWithPrimaryTensor:tm
                                                       secondaryTensor:cb1
                                                                  name:nil]
                                          secondaryTensor:
                                              [g multiplicationWithPrimaryTensor:
                                                     tg
                                                                 secondaryTensor:
                                                                     comb1
                                                                            name:
                                                                                nil]
                                                     name:nil];
        MPSGraphTensor *g2 = [g multiplicationWithPrimaryTensor:tg
                                                secondaryTensor:tg
                                                           name:nil];
        MPSGraphTensor *v1 = [g additionWithPrimaryTensor:
                                    [g multiplicationWithPrimaryTensor:tv
                                                       secondaryTensor:cb2
                                                                  name:nil]
                                          secondaryTensor:
                                              [g multiplicationWithPrimaryTensor:
                                                     g2
                                                                 secondaryTensor:
                                                                     comb2
                                                                            name:
                                                                                nil]
                                                     name:nil];
        MPSGraphTensor *den = [g additionWithPrimaryTensor:
                                     [g squareRootWithTensor:
                                            [g multiplicationWithPrimaryTensor:v1
                                                               secondaryTensor:
                                                                   cinv2
                                                                          name:
                                                                              nil]
                                                        name:nil]
                                           secondaryTensor:ceps
                                                      name:nil];
        MPSGraphTensor *upd = [g multiplicationWithPrimaryTensor:
                                     [g divisionWithPrimaryTensor:m1
                                                  secondaryTensor:den
                                                             name:nil]
                                                 secondaryTensor:cstp
                                                            name:nil];
        MPSGraphTensor *p1 = [g subtractionWithPrimaryTensor:
                                    [g multiplicationWithPrimaryTensor:tp
                                                       secondaryTensor:cdec
                                                                  name:nil]
                                             secondaryTensor:upd
                                                        name:nil];
        add_mpsg_variants(cands, @"mpsg", g,
                          @{tp : td_p, tm : td_m, tv : td_v, tg : td_g},
                          @{p1 : td_po, m1 : td_mo, v1 : td_vo});
    } @catch (NSException *ex) {
        (void)ex;
    }

    // 10-core Accelerate vDSP CPU baseline
    BMVsTrainCand *vc = [BMVsTrainCand new];
    vc.name = @"vdsp.10c";
    vc.isCpuVdsp = 1;
    [cands addObject:vc];
}

static void build_sdpa_bwd_cands(train_vs_state *st,
                                 NSMutableArray<BMVsTrainCand *> *cands)
{
    NSUInteger H = st->sdpa_desc.heads_q;
    NSUInteger N = st->sdpa_desc.seq_q;
    NSUInteger D = st->sdpa_desc.head_dim;
    float scale = st->sdpa_desc.scale;
    NSArray<NSNumber *> *sh4 = @[@1, @(H), @(N), @(D)];
    NSArray<NSNumber *> *sh_m = @[@1, @1, @(N), @(N)];
    NSArray<NSNumber *> *sh_lse = @[@1, @(H), @(N), @1];

    MPSGraphTensorData *td_q = [[MPSGraphTensorData alloc]
        initWithMTLBuffer:st->b_in0
                    shape:sh4
                 dataType:MPSDataTypeFloat16];
    MPSGraphTensorData *td_k = [[MPSGraphTensorData alloc]
        initWithMTLBuffer:st->b_in1
                    shape:sh4
                 dataType:MPSDataTypeFloat16];
    MPSGraphTensorData *td_v = [[MPSGraphTensorData alloc]
        initWithMTLBuffer:st->b_in2
                    shape:sh4
                 dataType:MPSDataTypeFloat16];
    MPSGraphTensorData *td_o = [[MPSGraphTensorData alloc]
        initWithMTLBuffer:st->b_in3
                    shape:sh4
                 dataType:MPSDataTypeFloat16];
    MPSGraphTensorData *td_do = [[MPSGraphTensorData alloc]
        initWithMTLBuffer:st->b_in4
                    shape:sh4
                 dataType:MPSDataTypeFloat16];
    MPSGraphTensorData *td_lse = [[MPSGraphTensorData alloc]
        initWithMTLBuffer:st->b_in5
                    shape:sh_lse
                 dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_mask = [[MPSGraphTensorData alloc]
        initWithMTLBuffer:st->b_aux
                    shape:sh_m
                 dataType:MPSDataTypeFloat16];
    MPSGraphTensorData *td_dq = [[MPSGraphTensorData alloc]
        initWithMTLBuffer:st->b_out0
                    shape:sh4
                 dataType:MPSDataTypeFloat16];
    MPSGraphTensorData *td_dk = [[MPSGraphTensorData alloc]
        initWithMTLBuffer:st->b_out1
                    shape:sh4
                 dataType:MPSDataTypeFloat16];
    MPSGraphTensorData *td_dv = [[MPSGraphTensorData alloc]
        initWithMTLBuffer:st->b_out2
                    shape:sh4
                 dataType:MPSDataTypeFloat16];

    // Family A: MPSGraph autograd on decomposed SDPA (matmul + softmax + matmul)
    // Note: MPSGraph's scaledDotProductAttentionWithQueryTensor: aborts inside
    // MPSGraphAutomaticDifferentiation.mm:53 (no autograd implementation), so we
    // race decomposed MPSGraph autograd alongside explicit manual backward
    // graphs (man16 and man32) taking precomputed (O, LSE).
    @try {
        MPSGraph *g = [MPSGraph new];
        MPSGraphTensor *tq = [g placeholderWithShape:sh4
                                            dataType:MPSDataTypeFloat16
                                                name:@"q"];
        MPSGraphTensor *tk = [g placeholderWithShape:sh4
                                            dataType:MPSDataTypeFloat16
                                                name:@"k"];
        MPSGraphTensor *tv = [g placeholderWithShape:sh4
                                            dataType:MPSDataTypeFloat16
                                                name:@"v"];
        MPSGraphTensor *tdo = [g placeholderWithShape:sh4
                                             dataType:MPSDataTypeFloat16
                                                 name:@"do"];
        MPSGraphTensor *tm = [g placeholderWithShape:sh_m
                                            dataType:MPSDataTypeFloat16
                                                name:@"m"];
        MPSGraphTensor *q32 = [g castTensor:tq
                                     toType:MPSDataTypeFloat32
                                       name:nil];
        MPSGraphTensor *k32 = [g castTensor:tk
                                     toType:MPSDataTypeFloat32
                                       name:nil];
        MPSGraphTensor *v32 = [g castTensor:tv
                                     toType:MPSDataTypeFloat32
                                       name:nil];
        MPSGraphTensor *do32 = [g castTensor:tdo
                                      toType:MPSDataTypeFloat32
                                        name:nil];
        MPSGraphTensor *m32 = [g castTensor:tm
                                     toType:MPSDataTypeFloat32
                                       name:nil];
        MPSGraphTensor *kt = [g transposeTensor:k32
                                      dimension:2
                                  withDimension:3
                                           name:nil];
        MPSGraphTensor *sc =
            [g multiplicationWithPrimaryTensor:
                   [g matrixMultiplicationWithPrimaryTensor:q32
                                            secondaryTensor:kt
                                                       name:nil]
                               secondaryTensor:
                                   [g constantWithScalar:(double)scale
                                                dataType:MPSDataTypeFloat32]
                                          name:nil];
        MPSGraphTensor *p =
            [g softMaxWithTensor:[g additionWithPrimaryTensor:sc
                                              secondaryTensor:m32
                                                         name:nil]
                            axis:-1
                            name:nil];
        MPSGraphTensor *o32 =
            [g matrixMultiplicationWithPrimaryTensor:p
                                     secondaryTensor:v32
                                                name:nil];
        MPSGraphTensor *loss =
            [g reductionSumWithTensor:[g multiplicationWithPrimaryTensor:o32
                                                         secondaryTensor:do32
                                                                    name:nil]
                                 axes:@[@0, @1, @2, @3]
                                 name:nil];
        NSDictionary<MPSGraphTensor *, MPSGraphTensor *> *grads =
            [g gradientForPrimaryTensor:loss
                            withTensors:@[q32, k32, v32]
                                   name:nil];
        if (grads[q32] && grads[k32] && grads[v32]) {
            MPSGraphTensor *dq16 = [g castTensor:grads[q32]
                                          toType:MPSDataTypeFloat16
                                            name:nil];
            MPSGraphTensor *dk16 = [g castTensor:grads[k32]
                                          toType:MPSDataTypeFloat16
                                            name:nil];
            MPSGraphTensor *dv16 = [g castTensor:grads[v32]
                                          toType:MPSDataTypeFloat16
                                            name:nil];
            add_mpsg_variants(
                cands, @"mpsg.auto", g,
                @{tq : td_q, tk : td_k, tv : td_v, tdo : td_do, tm : td_mask},
                @{dq16 : td_dq, dk16 : td_dk, dv16 : td_dv});
        }
    } @catch (NSException *ex) {
        (void)ex;
    }

    // Family B & C: Explicit manual backward taking (Q, K, V, O, dO, LSE)
    // (B = FP16 matmuls + FP32 softmax/dS; C = pure FP32 matmuls + FP32 dS)
    for (int f32_mm = 0; f32_mm < 2; f32_mm++) {
        @try {
            MPSGraph *g = [MPSGraph new];
            MPSGraphTensor *tq = [g placeholderWithShape:sh4
                                                dataType:MPSDataTypeFloat16
                                                    name:@"q"];
            MPSGraphTensor *tk = [g placeholderWithShape:sh4
                                                dataType:MPSDataTypeFloat16
                                                    name:@"k"];
            MPSGraphTensor *tv = [g placeholderWithShape:sh4
                                                dataType:MPSDataTypeFloat16
                                                    name:@"v"];
            MPSGraphTensor *to = [g placeholderWithShape:sh4
                                                dataType:MPSDataTypeFloat16
                                                    name:@"o"];
            MPSGraphTensor *tdo = [g placeholderWithShape:sh4
                                                 dataType:MPSDataTypeFloat16
                                                     name:@"do"];
            MPSGraphTensor *tlse = [g placeholderWithShape:sh_lse
                                                  dataType:MPSDataTypeFloat32
                                                      name:@"lse"];
            MPSGraphTensor *tm = [g placeholderWithShape:sh_m
                                                dataType:MPSDataTypeFloat16
                                                    name:@"m"];
            MPSDataType mdt =
                f32_mm ? MPSDataTypeFloat32 : MPSDataTypeFloat16;
            MPSGraphTensor *qm =
                f32_mm ? [g castTensor:tq toType:mdt name:nil] : tq;
            MPSGraphTensor *km =
                f32_mm ? [g castTensor:tk toType:mdt name:nil] : tk;
            MPSGraphTensor *vm =
                f32_mm ? [g castTensor:tv toType:mdt name:nil] : tv;
            MPSGraphTensor *dom =
                f32_mm ? [g castTensor:tdo toType:mdt name:nil] : tdo;

            MPSGraphTensor *kt = [g transposeTensor:km
                                          dimension:2
                                      withDimension:3
                                               name:nil];
            MPSGraphTensor *vt = [g transposeTensor:vm
                                          dimension:2
                                      withDimension:3
                                               name:nil];
            MPSGraphTensor *s_raw =
                [g matrixMultiplicationWithPrimaryTensor:qm
                                         secondaryTensor:kt
                                                    name:nil];
            MPSGraphTensor *s32 =
                f32_mm ? s_raw
                       : [g castTensor:s_raw
                                toType:MPSDataTypeFloat32
                                  name:nil];
            MPSGraphTensor *cscale =
                [g constantWithScalar:(double)scale
                             dataType:MPSDataTypeFloat32];
            MPSGraphTensor *m32 = [g castTensor:tm
                                         toType:MPSDataTypeFloat32
                                           name:nil];
            MPSGraphTensor *logits = [g additionWithPrimaryTensor:
                                            [g multiplicationWithPrimaryTensor:
                                                   s32
                                                               secondaryTensor:
                                                                   cscale
                                                                          name:
                                                                              nil]
                                                  secondaryTensor:m32
                                                             name:nil];
            MPSGraphTensor *p32 = [g exponentWithTensor:
                                         [g subtractionWithPrimaryTensor:logits
                                                         secondaryTensor:tlse
                                                                    name:nil]
                                                   name:nil];
            MPSGraphTensor *pm =
                f32_mm ? p32
                       : [g castTensor:p32
                                toType:MPSDataTypeFloat16
                                  name:nil];
            MPSGraphTensor *pt = [g transposeTensor:pm
                                          dimension:2
                                      withDimension:3
                                               name:nil];
            MPSGraphTensor *dv_raw =
                [g matrixMultiplicationWithPrimaryTensor:pt
                                         secondaryTensor:dom
                                                    name:nil];

            MPSGraphTensor *o32 = [g castTensor:to
                                         toType:MPSDataTypeFloat32
                                           name:nil];
            MPSGraphTensor *do32 = [g castTensor:tdo
                                          toType:MPSDataTypeFloat32
                                            name:nil];
            MPSGraphTensor *dvec =
                [g reductionSumWithTensor:[g multiplicationWithPrimaryTensor:o32
                                                             secondaryTensor:do32
                                                                        name:nil]
                                     axis:3
                                     name:nil];
            MPSGraphTensor *dp_raw =
                [g matrixMultiplicationWithPrimaryTensor:dom
                                         secondaryTensor:vt
                                                    name:nil];
            MPSGraphTensor *dp32 =
                f32_mm ? dp_raw
                       : [g castTensor:dp_raw
                                toType:MPSDataTypeFloat32
                                  name:nil];
            MPSGraphTensor *ds32 = [g multiplicationWithPrimaryTensor:
                                          [g multiplicationWithPrimaryTensor:p32
                                                             secondaryTensor:
                                                                 [g subtractionWithPrimaryTensor:
                                                                        dp32
                                                                                 secondaryTensor:
                                                                                     dvec
                                                                                            name:
                                                                                                nil]
                                                                        name:nil]
                                                      secondaryTensor:cscale
                                                                 name:nil];
            MPSGraphTensor *dsm =
                f32_mm ? ds32
                       : [g castTensor:ds32
                                toType:MPSDataTypeFloat16
                                  name:nil];
            MPSGraphTensor *dst = [g transposeTensor:dsm
                                           dimension:2
                                       withDimension:3
                                                name:nil];
            MPSGraphTensor *dq_raw =
                [g matrixMultiplicationWithPrimaryTensor:dsm
                                         secondaryTensor:km
                                                    name:nil];
            MPSGraphTensor *dk_raw =
                [g matrixMultiplicationWithPrimaryTensor:dst
                                         secondaryTensor:qm
                                                    name:nil];

            MPSGraphTensor *dq16 =
                f32_mm ? [g castTensor:dq_raw
                                toType:MPSDataTypeFloat16
                                  name:nil]
                       : dq_raw;
            MPSGraphTensor *dk16 =
                f32_mm ? [g castTensor:dk_raw
                                toType:MPSDataTypeFloat16
                                  name:nil]
                       : dk_raw;
            MPSGraphTensor *dv16 =
                f32_mm ? [g castTensor:dv_raw
                                toType:MPSDataTypeFloat16
                                  name:nil]
                       : dv_raw;

            add_mpsg_variants(
                cands, f32_mm ? @"mpsg.man32" : @"mpsg.man16", g,
                @{
                    tq : td_q,
                    tk : td_k,
                    tv : td_v,
                    to : td_o,
                    tdo : td_do,
                    tlse : td_lse,
                    tm : td_mask
                },
                @{dq16 : td_dq, dk16 : td_dk, dv16 : td_dv});
        } @catch (NSException *ex) {
            (void)ex;
        }
    }
}

static void build_rmsnorm_cands(train_vs_state *st,
                                NSMutableArray<BMVsTrainCand *> *cands)
{
    NSUInteger N = st->rms_desc.rows;
    NSUInteger D = st->rms_desc.dim;
    double eps = (double)st->rms_desc.eps;
    MPSGraphTensorData *td_x = [[MPSGraphTensorData alloc]
        initWithMTLBuffer:st->b_in0
                    shape:@[@(N), @(D)]
                 dataType:MPSDataTypeFloat16];
    MPSGraphTensorData *td_w = [[MPSGraphTensorData alloc]
        initWithMTLBuffer:st->b_in1
                    shape:@[@1, @(D)]
                 dataType:MPSDataTypeFloat16];
    MPSGraphTensorData *td_dy = [[MPSGraphTensorData alloc]
        initWithMTLBuffer:st->b_in2
                    shape:@[@(N), @(D)]
                 dataType:MPSDataTypeFloat16];
    MPSGraphTensorData *td_dx = [[MPSGraphTensorData alloc]
        initWithMTLBuffer:st->b_out0
                    shape:@[@(N), @(D)]
                 dataType:MPSDataTypeFloat16];
    MPSGraphTensorData *td_dw = [[MPSGraphTensorData alloc]
        initWithMTLBuffer:st->b_out1
                    shape:@[@(D)]
                 dataType:MPSDataTypeFloat16];

    // Family A: MPSGraph autograd
    @try {
        MPSGraph *g = [MPSGraph new];
        MPSGraphTensor *tx = [g placeholderWithShape:@[@(N), @(D)]
                                            dataType:MPSDataTypeFloat16
                                                name:@"x"];
        MPSGraphTensor *tw = [g placeholderWithShape:@[@1, @(D)]
                                            dataType:MPSDataTypeFloat16
                                                name:@"w"];
        MPSGraphTensor *tdy = [g placeholderWithShape:@[@(N), @(D)]
                                             dataType:MPSDataTypeFloat16
                                                 name:@"dy"];
        MPSGraphTensor *x32 = [g castTensor:tx
                                     toType:MPSDataTypeFloat32
                                       name:nil];
        MPSGraphTensor *w32 = [g castTensor:tw
                                     toType:MPSDataTypeFloat32
                                       name:nil];
        MPSGraphTensor *dy32 = [g castTensor:tdy
                                      toType:MPSDataTypeFloat32
                                        name:nil];
        MPSGraphTensor *ms = [g meanOfTensor:[g multiplicationWithPrimaryTensor:x32
                                                                secondaryTensor:x32
                                                                           name:nil]
                                        axes:@[@1]
                                        name:nil];
        MPSGraphTensor *inv = [g reciprocalWithTensor:
                                     [g squareRootWithTensor:
                                            [g additionWithPrimaryTensor:ms
                                                         secondaryTensor:
                                                             [g constantWithScalar:
                                                                    eps
                                                                          dataType:
                                                                              MPSDataTypeFloat32]
                                                                    name:nil]
                                                        name:nil]
                                                 name:nil];
        MPSGraphTensor *y = [g multiplicationWithPrimaryTensor:
                                   [g multiplicationWithPrimaryTensor:x32
                                                      secondaryTensor:inv
                                                                 name:nil]
                                               secondaryTensor:w32
                                                          name:nil];
        MPSGraphTensor *loss =
            [g reductionSumWithTensor:[g multiplicationWithPrimaryTensor:y
                                                         secondaryTensor:dy32
                                                                    name:nil]
                                 axes:@[@0, @1]
                                 name:nil];
        NSDictionary<MPSGraphTensor *, MPSGraphTensor *> *grads =
            [g gradientForPrimaryTensor:loss withTensors:@[x32, w32] name:nil];
        if (grads[x32] && grads[w32]) {
            MPSGraphTensor *dx16 = [g castTensor:grads[x32]
                                          toType:MPSDataTypeFloat16
                                            name:nil];
            MPSGraphTensor *dw16 =
                [g castTensor:[g reshapeTensor:grads[w32]
                                     withShape:@[@(D)]
                                          name:nil]
                       toType:MPSDataTypeFloat16
                         name:nil];
            add_mpsg_variants(cands, @"mpsg.auto", g,
                              @{tx : td_x, tw : td_w, tdy : td_dy},
                              @{dx16 : td_dx, dw16 : td_dw});
        }
    } @catch (NSException *ex) {
        (void)ex;
    }

    // Family B: Explicit manual backward in MPSGraph
    @try {
        MPSGraph *g = [MPSGraph new];
        MPSGraphTensor *tx = [g placeholderWithShape:@[@(N), @(D)]
                                            dataType:MPSDataTypeFloat16
                                                name:@"x"];
        MPSGraphTensor *tw = [g placeholderWithShape:@[@1, @(D)]
                                            dataType:MPSDataTypeFloat16
                                                name:@"w"];
        MPSGraphTensor *tdy = [g placeholderWithShape:@[@(N), @(D)]
                                             dataType:MPSDataTypeFloat16
                                                 name:@"dy"];
        MPSGraphTensor *x32 = [g castTensor:tx
                                     toType:MPSDataTypeFloat32
                                       name:nil];
        MPSGraphTensor *w32 = [g castTensor:tw
                                     toType:MPSDataTypeFloat32
                                       name:nil];
        MPSGraphTensor *dy32 = [g castTensor:tdy
                                      toType:MPSDataTypeFloat32
                                        name:nil];
        MPSGraphTensor *ms = [g meanOfTensor:[g multiplicationWithPrimaryTensor:x32
                                                                secondaryTensor:x32
                                                                           name:nil]
                                        axes:@[@1]
                                        name:nil];
        MPSGraphTensor *inv = [g reciprocalWithTensor:
                                     [g squareRootWithTensor:
                                            [g additionWithPrimaryTensor:ms
                                                         secondaryTensor:
                                                             [g constantWithScalar:
                                                                    eps
                                                                          dataType:
                                                                              MPSDataTypeFloat32]
                                                                    name:nil]
                                                        name:nil]
                                                 name:nil];
        MPSGraphTensor *xh = [g multiplicationWithPrimaryTensor:x32
                                                secondaryTensor:inv
                                                           name:nil];
        MPSGraphTensor *dw16 =
            [g castTensor:
                   [g reshapeTensor:[g reductionSumWithTensor:
                                           [g multiplicationWithPrimaryTensor:
                                                  dy32
                                                              secondaryTensor:xh
                                                                         name:
                                                                             nil]
                                                         axis:0
                                                         name:nil]
                          withShape:@[@(D)]
                               name:nil]
                   toType:MPSDataTypeFloat16
                     name:nil];
        MPSGraphTensor *dyw = [g multiplicationWithPrimaryTensor:dy32
                                                 secondaryTensor:w32
                                                            name:nil];
        MPSGraphTensor *cm = [g meanOfTensor:[g multiplicationWithPrimaryTensor:dyw
                                                                secondaryTensor:xh
                                                                           name:nil]
                                        axes:@[@1]
                                        name:nil];
        MPSGraphTensor *dx32 =
            [g multiplicationWithPrimaryTensor:
                   [g subtractionWithPrimaryTensor:dyw
                                   secondaryTensor:
                                       [g multiplicationWithPrimaryTensor:xh
                                                          secondaryTensor:cm
                                                                     name:nil]
                                              name:nil]
                               secondaryTensor:inv
                                          name:nil];
        MPSGraphTensor *dx16 = [g castTensor:dx32
                                      toType:MPSDataTypeFloat16
                                        name:nil];
        add_mpsg_variants(cands, @"mpsg.man", g,
                          @{tx : td_x, tw : td_w, tdy : td_dy},
                          @{dx16 : td_dx, dw16 : td_dw});
    } @catch (NSException *ex) {
        (void)ex;
    }
}

static void build_swiglu_cands(train_vs_state *st,
                               NSMutableArray<BMVsTrainCand *> *cands)
{
    NSUInteger N = st->d0;
    NSUInteger D = st->d1;
    MPSGraphTensorData *td_g = [[MPSGraphTensorData alloc]
        initWithMTLBuffer:st->b_in0
                    shape:@[@(N), @(D)]
                 dataType:MPSDataTypeFloat16];
    MPSGraphTensorData *td_u = [[MPSGraphTensorData alloc]
        initWithMTLBuffer:st->b_in1
                    shape:@[@(N), @(D)]
                 dataType:MPSDataTypeFloat16];
    MPSGraphTensorData *td_dy = [[MPSGraphTensorData alloc]
        initWithMTLBuffer:st->b_in2
                    shape:@[@(N), @(D)]
                 dataType:MPSDataTypeFloat16];
    MPSGraphTensorData *td_dg = [[MPSGraphTensorData alloc]
        initWithMTLBuffer:st->b_out0
                    shape:@[@(N), @(D)]
                 dataType:MPSDataTypeFloat16];
    MPSGraphTensorData *td_du = [[MPSGraphTensorData alloc]
        initWithMTLBuffer:st->b_out1
                    shape:@[@(N), @(D)]
                 dataType:MPSDataTypeFloat16];

    // Family A: MPSGraph autograd
    @try {
        MPSGraph *g = [MPSGraph new];
        MPSGraphTensor *tg = [g placeholderWithShape:@[@(N), @(D)]
                                            dataType:MPSDataTypeFloat16
                                                name:@"g"];
        MPSGraphTensor *tu = [g placeholderWithShape:@[@(N), @(D)]
                                            dataType:MPSDataTypeFloat16
                                                name:@"u"];
        MPSGraphTensor *tdy = [g placeholderWithShape:@[@(N), @(D)]
                                             dataType:MPSDataTypeFloat16
                                                 name:@"dy"];
        MPSGraphTensor *g32 = [g castTensor:tg
                                     toType:MPSDataTypeFloat32
                                       name:nil];
        MPSGraphTensor *u32 = [g castTensor:tu
                                     toType:MPSDataTypeFloat32
                                       name:nil];
        MPSGraphTensor *dy32 = [g castTensor:tdy
                                      toType:MPSDataTypeFloat32
                                        name:nil];
        MPSGraphTensor *sig = [g sigmoidWithTensor:g32 name:nil];
        MPSGraphTensor *y = [g multiplicationWithPrimaryTensor:
                                   [g multiplicationWithPrimaryTensor:g32
                                                      secondaryTensor:sig
                                                                 name:nil]
                                               secondaryTensor:u32
                                                          name:nil];
        MPSGraphTensor *loss =
            [g reductionSumWithTensor:[g multiplicationWithPrimaryTensor:y
                                                         secondaryTensor:dy32
                                                                    name:nil]
                                 axes:@[@0, @1]
                                 name:nil];
        NSDictionary<MPSGraphTensor *, MPSGraphTensor *> *grads =
            [g gradientForPrimaryTensor:loss withTensors:@[g32, u32] name:nil];
        if (grads[g32] && grads[u32]) {
            MPSGraphTensor *dg16 = [g castTensor:grads[g32]
                                          toType:MPSDataTypeFloat16
                                            name:nil];
            MPSGraphTensor *du16 = [g castTensor:grads[u32]
                                          toType:MPSDataTypeFloat16
                                            name:nil];
            add_mpsg_variants(cands, @"mpsg.auto", g,
                              @{tg : td_g, tu : td_u, tdy : td_dy},
                              @{dg16 : td_dg, du16 : td_du});
        }
    } @catch (NSException *ex) {
        (void)ex;
    }

    // Family B: Explicit manual backward in MPSGraph
    @try {
        MPSGraph *g = [MPSGraph new];
        MPSGraphTensor *tg = [g placeholderWithShape:@[@(N), @(D)]
                                            dataType:MPSDataTypeFloat16
                                                name:@"g"];
        MPSGraphTensor *tu = [g placeholderWithShape:@[@(N), @(D)]
                                            dataType:MPSDataTypeFloat16
                                                name:@"u"];
        MPSGraphTensor *tdy = [g placeholderWithShape:@[@(N), @(D)]
                                             dataType:MPSDataTypeFloat16
                                                 name:@"dy"];
        MPSGraphTensor *g32 = [g castTensor:tg
                                     toType:MPSDataTypeFloat32
                                       name:nil];
        MPSGraphTensor *u32 = [g castTensor:tu
                                     toType:MPSDataTypeFloat32
                                       name:nil];
        MPSGraphTensor *dy32 = [g castTensor:tdy
                                      toType:MPSDataTypeFloat32
                                        name:nil];
        MPSGraphTensor *s = [g sigmoidWithTensor:g32 name:nil];
        MPSGraphTensor *silu = [g multiplicationWithPrimaryTensor:g32
                                                  secondaryTensor:s
                                                             name:nil];
        MPSGraphTensor *one = [g constantWithScalar:1.0
                                           dataType:MPSDataTypeFloat32];
        MPSGraphTensor *dsilu = [g multiplicationWithPrimaryTensor:s
                                                   secondaryTensor:
                                                       [g additionWithPrimaryTensor:
                                                              one
                                                                    secondaryTensor:
                                                                        [g multiplicationWithPrimaryTensor:
                                                                               g32
                                                                                           secondaryTensor:
                                                                                               [g subtractionWithPrimaryTensor:
                                                                                                      one
                                                                                                               secondaryTensor:
                                                                                                                   s
                                                                                                                          name:
                                                                                                                              nil]
                                                                                                      name:
                                                                                                          nil]
                                                                               name:
                                                                                   nil]
                                                              name:nil];
        MPSGraphTensor *dg16 =
            [g castTensor:[g multiplicationWithPrimaryTensor:
                                 [g multiplicationWithPrimaryTensor:dy32
                                                    secondaryTensor:u32
                                                               name:nil]
                                             secondaryTensor:dsilu
                                                        name:nil]
                   toType:MPSDataTypeFloat16
                     name:nil];
        MPSGraphTensor *du16 =
            [g castTensor:[g multiplicationWithPrimaryTensor:dy32
                                             secondaryTensor:silu
                                                        name:nil]
                   toType:MPSDataTypeFloat16
                     name:nil];
        add_mpsg_variants(cands, @"mpsg.man", g,
                          @{tg : td_g, tu : td_u, tdy : td_dy},
                          @{dg16 : td_dg, du16 : td_du});
    } @catch (NSException *ex) {
        (void)ex;
    }
}


// ---------------------------------------------------------------------------
// Trial Selection, Timing Sample, and Prepare
// ---------------------------------------------------------------------------

static void reset_adamw_state(train_vs_state *st, int side, int is_vdsp)
{
    size_t bytes = (size_t)st->adamw_desc.count * sizeof(float);
    if (side == VS_OURS) {
        memcpy(st->o_in0.contents, st->adamw_p0, bytes);
        memcpy(st->o_in1.contents, st->adamw_m0, bytes);
        memcpy(st->o_in2.contents, st->adamw_v0, bytes);
    } else if (is_vdsp) {
        memcpy(st->vdsp_p, st->adamw_p0, bytes);
        memcpy(st->vdsp_m, st->adamw_m0, bytes);
        memcpy(st->vdsp_v, st->adamw_v0, bytes);
    } else {
        memcpy(st->b_in0.contents, st->adamw_p0, bytes);
        memcpy(st->b_in1.contents, st->adamw_m0, bytes);
        memcpy(st->b_in2.contents, st->adamw_v0, bytes);
    }
}

static bm_status trial_cand(train_vs_state *st, BMVsTrainCand *cand,
                            int use_event, double first_ns, double *wall_ns_out,
                            double *gpu_ns_out)
{
    int n_samp = TRAIN_VS_TRIAL_SAMPLES;
    uint64_t warm_ns = TRAIN_VS_TRIAL_WARM_NS;
    if (first_ns > 50e6) {
        n_samp = 3;
        warm_ns = 0ull;
    }
    uint64_t warmed = 0ull;
    for (int w = 0; warm_ns > 0ull && (w < 2 || warmed < warm_ns); w++) {
        uint64_t t0 = bm_cpu_now_ns();
        bm_status rc = run_cand_once(st, cand, use_event, NULL);
        if (rc != BM_OK) {
            return rc;
        }
        uint64_t dt = bm_cpu_now_ns() - t0;
        warmed += dt > 0ull ? dt : 1ull;
        if (w >= 32) {
            break;
        }
    }
    double walls[TRAIN_VS_TRIAL_SAMPLES];
    double gpus[TRAIN_VS_TRIAL_SAMPLES];
    for (int i = 0; i < n_samp; i++) {
        double gns = 0.0;
        uint64_t t0 = bm_cpu_now_ns();
        bm_status rc = run_cand_once(st, cand, use_event,
                                     gpu_ns_out != NULL ? &gns : NULL);
        uint64_t t1 = bm_cpu_now_ns();
        if (rc != BM_OK) {
            return rc;
        }
        walls[i] = (double)(t1 - t0);
        gpus[i] = gns;
    }
    *wall_ns_out = median_double(walls, n_samp);
    if (gpu_ns_out != NULL) {
        *gpu_ns_out = median_double(gpus, n_samp);
    }
    return BM_OK;
}

static bm_status trial_ours(train_vs_state *st, int use_event,
                            double *wall_ns_out, double *gpu_ns_out)
{
    uint64_t warmed = 0ull;
    for (int w = 0; w < 2 || warmed < TRAIN_VS_TRIAL_WARM_NS; w++) {
        uint64_t t0 = bm_cpu_now_ns();
        bm_status rc = run_ours_once(st, use_event, NULL);
        if (rc != BM_OK) {
            return rc;
        }
        uint64_t dt = bm_cpu_now_ns() - t0;
        warmed += dt > 0ull ? dt : 1ull;
        if (w >= 32) {
            break;
        }
    }
    double walls[TRAIN_VS_TRIAL_SAMPLES];
    double gpus[TRAIN_VS_TRIAL_SAMPLES];
    for (int i = 0; i < TRAIN_VS_TRIAL_SAMPLES; i++) {
        double gns = 0.0;
        uint64_t t0 = bm_cpu_now_ns();
        bm_status rc = run_ours_once(st, use_event,
                                     gpu_ns_out != NULL ? &gns : NULL);
        uint64_t t1 = bm_cpu_now_ns();
        if (rc != BM_OK) {
            return rc;
        }
        walls[i] = (double)(t1 - t0);
        gpus[i] = gns;
    }
    *wall_ns_out = median_double(walls, TRAIN_VS_TRIAL_SAMPLES);
    if (gpu_ns_out != NULL) {
        *gpu_ns_out = median_double(gpus, TRAIN_VS_TRIAL_SAMPLES);
    }
    return BM_OK;
}

static bm_status train_vs_sample(void *ctx, int side, uint32_t calls,
                                 uint64_t *ns)
{
    train_vs_state *st = (train_vs_state *)ctx;
    uint64_t t0 = bm_cpu_now_ns();
    for (uint32_t c = 0u; c < calls; c++) {
        bm_status rc = (side == VS_OURS)
                           ? run_ours_once(st, st->ours_use_event, NULL)
                           : run_cand_once(st, st->winner, st->winner.useEvent,
                                           NULL);
        if (rc != BM_OK) {
            return rc;
        }
    }
    *ns = bm_cpu_now_ns() - t0;
    return BM_OK;
}

bm_status vs_train_prepare(const vs_request *request, vs_pair *pair,
                           char *message, size_t message_size)
{
    if (request == NULL || pair == NULL) {
        return BM_ERR_ARG;
    }
    memset(pair, 0, sizeof *pair);
    bm_status rc = open_train_metal(message, message_size);
    if (rc != BM_OK) {
        return rc;
    }

    train_vs_case which;
    int expected_dims = 0;
    if (strcmp(request->name, "gpu.train.xent.f16") == 0) {
        which = TRAIN_VS_XENT_F16;
        expected_dims = 2;
    } else if (strcmp(request->name, "gpu.train.adamw.f32") == 0) {
        which = TRAIN_VS_ADAMW_GPU_F32;
        expected_dims = 1;
    } else if (strcmp(request->name, "train.hetero.adamw.f32") == 0) {
        which = TRAIN_VS_ADAMW_HETERO_F32;
        expected_dims = 1;
    } else if (strcmp(request->name, "gpu.train.sdpa_bwd.f16") == 0) {
        which = TRAIN_VS_SDPA_BWD_F16;
        expected_dims = 3;
    } else if (strcmp(request->name, "gpu.train.rmsnorm_bwd.f16") == 0) {
        which = TRAIN_VS_RMSNORM_BWD_F16;
        expected_dims = 2;
    } else if (strcmp(request->name, "gpu.train.swiglu_bwd.f16") == 0) {
        which = TRAIN_VS_SWIGLU_BWD_F16;
        expected_dims = 2;
    } else {
        snprintf(message, message_size, "unknown train vs case: %s",
                 request->name);
        return BM_ERR_ARG;
    }

    if (request->dim_count != expected_dims) {
        snprintf(message, message_size, "%s expects %d dims, got %d",
                 request->name, expected_dims, request->dim_count);
        return BM_ERR_ARG;
    }
    for (int i = 0; i < expected_dims; i++) {
        if (request->dims[i] == 0u) {
            snprintf(message, message_size, "%s dimension %d must be > 0",
                     request->name, i);
            return BM_ERR_ARG;
        }
    }

    train_vs_state *st = (train_vs_state *)calloc(1u, sizeof *st);
    if (st == NULL) {
        snprintf(message, message_size, "out of memory");
        return BM_ERR_MEMORY;
    }
    st->which = which;
    st->is_hetero = (which == TRAIN_VS_ADAMW_HETERO_F32) ? 1 : 0;

    bm_train_mode mode = st->is_hetero ? BM_TRAIN_HETERO : BM_TRAIN_GPU;
    rc = bm_gpu_train_create((__bridge void *)g_tr_dev,
                             (__bridge void *)g_tr_queue, mode, &st->eng,
                             message, message_size);
    if (rc != BM_OK) {
        if (message[0] == '\0') {
            snprintf(message, message_size, "bm_gpu_train_create failed: %s",
                     bm_status_str(rc));
        }
        train_vs_release(st);
        return rc;
    }

    train_vs_ref ref = {0};
    double ideal_bytes = 0.0;
    double ideal_flops = 0.0;

    @autoreleasepool {
        // 1. Allocate inputs/outputs and build exact double reference
        switch (which) {
        case TRAIN_VS_XENT_F16: {
            uint32_t N = (uint32_t)request->dims[0];
            uint32_t V = (uint32_t)request->dims[1];
            st->d0 = N;
            st->d1 = V;
            st->xent_desc = (bm_train_xent_desc){
                .rows = N,
                .vocab = V,
                .ignore_index = -1,
                .label_smoothing = 0.0f,
                .grad_scale = 1.0f / (float)N,
                .dtype = BM_TRAIN_F16,
            };
            size_t lb = (size_t)N * V * sizeof(uint16_t);
            size_t tb = (size_t)N * sizeof(uint32_t);
            st->o_in0 = new_shared(lb);
            st->o_in1 = new_shared(tb);
            st->o_out0 = new_shared(sizeof(bm_train_xent_summary));
            st->o_out1 = new_shared(lb);
            st->o_out2 = new_shared((size_t)N * sizeof(float));
            st->b_in0 = new_shared(lb);
            st->b_in1 = new_shared(tb);
            st->b_out0 = new_shared(sizeof(float));
            st->b_out1 = new_shared(lb);
            if (!st->o_in0 || !st->o_in1 || !st->o_out0 || !st->o_out1 ||
                !st->o_out2 || !st->b_in0 || !st->b_in1 || !st->b_out0 ||
                !st->b_out1) {
                rc = BM_ERR_MEMORY;
                break;
            }
            fill_f16((uint16_t *)st->o_in0.contents, (size_t)N * V, 0x98101ull,
                     2.5);
            memcpy(st->b_in0.contents, st->o_in0.contents, lb);
            uint64_t rng = 0x98102ull;
            uint32_t *t_o = (uint32_t *)st->o_in1.contents;
            uint32_t *t_b = (uint32_t *)st->b_in1.contents;
            for (uint32_t r = 0u; r < N; r++) {
                uint32_t y = (uint32_t)(splitmix64(&rng) % V);
                t_o[r] = y;
                t_b[r] = y;
            }
            rc = build_xent_ref(st, &ref);
            ideal_bytes = 4.0 * (double)N * (double)V + 4.0 * (double)N + 4.0;
            ideal_flops = 6.0 * (double)N * (double)V;
            break;
        }
        case TRAIN_VS_ADAMW_GPU_F32:
        case TRAIN_VS_ADAMW_HETERO_F32: {
            uint64_t N = request->dims[0];
            st->count = N;
            st->adamw_desc = (bm_train_adamw_desc){
                .count = N,
                .grad_dtype = BM_TRAIN_F32,
                .lr = 1e-3f,
                .beta1 = 0.9f,
                .beta2 = 0.999f,
                .eps = 1e-8f,
                .weight_decay = 0.01f,
                .grad_scale = 1.0f,
                .step = 10u,
            };
            size_t bytes = (size_t)N * sizeof(float);
            st->o_in0 = new_shared(bytes);
            st->o_in1 = new_shared(bytes);
            st->o_in2 = new_shared(bytes);
            st->o_in3 = new_shared(bytes);
            st->b_in0 = new_shared(bytes);
            st->b_in1 = new_shared(bytes);
            st->b_in2 = new_shared(bytes);
            st->b_in3 = new_shared(bytes);
            st->b_out0 = new_shared(bytes);
            st->b_out1 = new_shared(bytes);
            st->b_out2 = new_shared(bytes);
            st->adamw_p0 = (float *)malloc(bytes);
            st->adamw_m0 = (float *)malloc(bytes);
            st->adamw_v0 = (float *)malloc(bytes);
            st->vdsp_p = (float *)malloc(bytes);
            st->vdsp_m = (float *)malloc(bytes);
            st->vdsp_v = (float *)malloc(bytes);
            st->vdsp_g = (float *)malloc(bytes);
            st->vdsp_t0 = (float *)malloc(bytes);
            st->vdsp_t1 = (float *)malloc(bytes);
            if (!st->o_in0 || !st->o_in1 || !st->o_in2 || !st->o_in3 ||
                !st->b_in0 || !st->b_in1 || !st->b_in2 || !st->b_in3 ||
                !st->b_out0 || !st->b_out1 || !st->b_out2 || !st->adamw_p0 ||
                !st->adamw_m0 || !st->adamw_v0 || !st->vdsp_p || !st->vdsp_m ||
                !st->vdsp_v || !st->vdsp_g || !st->vdsp_t0 || !st->vdsp_t1) {
                rc = BM_ERR_MEMORY;
                break;
            }
            fill_f32(st->adamw_p0, (size_t)N, 0x98201ull, 1.0);
            fill_f32(st->adamw_m0, (size_t)N, 0x98202ull, 0.3);
            fill_pos_f32(st->adamw_v0, (size_t)N, 0x98203ull, 0.01, 0.5);
            fill_f32((float *)st->o_in3.contents, (size_t)N, 0x98204ull, 0.8);
            memcpy(st->b_in3.contents, st->o_in3.contents, bytes);
            memcpy(st->vdsp_g, st->o_in3.contents, bytes);
            reset_adamw_state(st, VS_OURS, 0);
            reset_adamw_state(st, VS_BASE, 0);
            reset_adamw_state(st, VS_BASE, 1);
            rc = build_adamw_ref(st, &ref);
            ideal_bytes = 28.0 * (double)N;
            ideal_flops = 14.0 * (double)N;
            break;
        }
        case TRAIN_VS_SDPA_BWD_F16: {
            uint32_t H = (uint32_t)request->dims[0];
            uint32_t N = (uint32_t)request->dims[1];
            uint32_t D = (uint32_t)request->dims[2];
            if (D != 64u && D != 128u) {
                snprintf(message, message_size,
                         "%s requires head_dim 64 or 128, got %u",
                         request->name, D);
                rc = BM_ERR_ARG;
                break;
            }
            st->d0 = H;
            st->d1 = N;
            st->d2 = D;
            st->sdpa_desc = (bm_train_sdpa_desc){
                .batch = 1u,
                .heads_q = H,
                .heads_kv = H,
                .seq_q = N,
                .seq_kv = N,
                .head_dim = D,
                .scale = 1.0f / sqrtf((float)D),
                .causal = 1,
                .dtype = BM_TRAIN_F16,
            };
            size_t hnd_b = (size_t)H * N * D * sizeof(uint16_t);
            size_t lse_b = (size_t)H * N * sizeof(float);
            size_t m_b = (size_t)N * N * sizeof(uint16_t);
            st->o_in0 = new_shared(hnd_b); // Q
            st->o_in1 = new_shared(hnd_b); // K
            st->o_in2 = new_shared(hnd_b); // V
            st->o_in3 = new_shared(hnd_b); // O
            st->o_in4 = new_shared(hnd_b); // dO
            st->o_in5 = new_shared(lse_b); // LSE
            st->o_out0 = new_shared(hnd_b);
            st->o_out1 = new_shared(hnd_b);
            st->o_out2 = new_shared(hnd_b);
            st->b_in0 = new_shared(hnd_b);
            st->b_in1 = new_shared(hnd_b);
            st->b_in2 = new_shared(hnd_b);
            st->b_in3 = new_shared(hnd_b);
            st->b_in4 = new_shared(hnd_b);
            st->b_in5 = new_shared(lse_b);
            st->b_out0 = new_shared(hnd_b);
            st->b_out1 = new_shared(hnd_b);
            st->b_out2 = new_shared(hnd_b);
            st->b_aux = new_shared(m_b);
            if (!st->o_in0 || !st->o_in1 || !st->o_in2 || !st->o_in3 ||
                !st->o_in4 || !st->o_in5 || !st->o_out0 || !st->o_out1 ||
                !st->o_out2 || !st->b_in0 || !st->b_in1 || !st->b_in2 ||
                !st->b_in3 || !st->b_in4 || !st->b_in5 || !st->b_out0 ||
                !st->b_out1 || !st->b_out2 || !st->b_aux) {
                rc = BM_ERR_MEMORY;
                break;
            }
            size_t hnd = (size_t)H * N * D;
            fill_f16((uint16_t *)st->o_in0.contents, hnd, 0x98301ull, 0.7);
            fill_f16((uint16_t *)st->o_in1.contents, hnd, 0x98302ull, 0.7);
            fill_f16((uint16_t *)st->o_in2.contents, hnd, 0x98303ull, 0.7);
            fill_f16((uint16_t *)st->o_in4.contents, hnd, 0x98304ull, 0.7);
            memcpy(st->b_in0.contents, st->o_in0.contents, hnd_b);
            memcpy(st->b_in1.contents, st->o_in1.contents, hnd_b);
            memcpy(st->b_in2.contents, st->o_in2.contents, hnd_b);
            memcpy(st->b_in4.contents, st->o_in4.contents, hnd_b);
            // Causal additive mask for MPSGraph: 0 for j <= i, -inf for j > i
            uint16_t *mp = (uint16_t *)st->b_aux.contents;
            uint16_t h_zero = f32_to_f16(0.0f);
            uint16_t h_ninf = 0xfc00u; // -INFINITY in IEEE FP16
            for (uint32_t i = 0u; i < N; i++) {
                for (uint32_t j = 0u; j < N; j++) {
                    mp[(size_t)i * N + j] = (j <= i) ? h_zero : h_ninf;
                }
            }
            rc = build_sdpa_bwd_ref(st, &ref);
            ideal_bytes = 16.0 * (double)H * (double)N * (double)D +
                          4.0 * (double)H * (double)N;
            ideal_flops = 5.0 * (double)H * (double)N * (double)N * (double)D;
            break;
        }
        case TRAIN_VS_RMSNORM_BWD_F16: {
            uint32_t N = (uint32_t)request->dims[0];
            uint32_t D = (uint32_t)request->dims[1];
            st->d0 = N;
            st->d1 = D;
            st->rms_desc = (bm_train_rmsnorm_desc){
                .rows = N,
                .dim = D,
                .eps = 1e-5f,
                .dtype = BM_TRAIN_F16,
            };
            size_t nd_b = (size_t)N * D * sizeof(uint16_t);
            size_t w_b = (size_t)D * sizeof(uint16_t);
            size_t dw_b = (size_t)D * sizeof(uint16_t);
            st->o_in0 = new_shared(nd_b);
            st->o_in1 = new_shared(w_b);
            st->o_in2 = new_shared(nd_b);
            st->o_out0 = new_shared(nd_b);
            st->o_out1 = new_shared(dw_b);
            st->b_in0 = new_shared(nd_b);
            st->b_in1 = new_shared(w_b);
            st->b_in2 = new_shared(nd_b);
            st->b_out0 = new_shared(nd_b);
            st->b_out1 = new_shared(dw_b);
            if (!st->o_in0 || !st->o_in1 || !st->o_in2 || !st->o_out0 ||
                !st->o_out1 || !st->b_in0 || !st->b_in1 || !st->b_in2 ||
                !st->b_out0 || !st->b_out1) {
                rc = BM_ERR_MEMORY;
                break;
            }
            fill_f16((uint16_t *)st->o_in0.contents, (size_t)N * D, 0x98401ull,
                     1.5);
            fill_f16((uint16_t *)st->o_in1.contents, (size_t)D, 0x98402ull,
                     1.0);
            fill_f16((uint16_t *)st->o_in2.contents, (size_t)N * D, 0x98403ull,
                     1.0);
            memcpy(st->b_in0.contents, st->o_in0.contents, nd_b);
            memcpy(st->b_in1.contents, st->o_in1.contents, w_b);
            memcpy(st->b_in2.contents, st->o_in2.contents, nd_b);
            rc = build_rmsnorm_ref(st, &ref);
            ideal_bytes = 6.0 * (double)N * (double)D + 4.0 * (double)D;
            ideal_flops = 9.0 * (double)N * (double)D;
            break;
        }
        case TRAIN_VS_SWIGLU_BWD_F16: {
            uint32_t N = (uint32_t)request->dims[0];
            uint32_t D = (uint32_t)request->dims[1];
            st->d0 = N;
            st->d1 = D;
            st->swiglu_desc = (bm_train_swiglu_desc){
                .count = (uint64_t)N * (uint64_t)D,
                .dtype = BM_TRAIN_F16,
            };
            size_t nd_b = (size_t)N * D * sizeof(uint16_t);
            st->o_in0 = new_shared(nd_b);
            st->o_in1 = new_shared(nd_b);
            st->o_in2 = new_shared(nd_b);
            st->o_out0 = new_shared(nd_b);
            st->o_out1 = new_shared(nd_b);
            st->b_in0 = new_shared(nd_b);
            st->b_in1 = new_shared(nd_b);
            st->b_in2 = new_shared(nd_b);
            st->b_out0 = new_shared(nd_b);
            st->b_out1 = new_shared(nd_b);
            if (!st->o_in0 || !st->o_in1 || !st->o_in2 || !st->o_out0 ||
                !st->o_out1 || !st->b_in0 || !st->b_in1 || !st->b_in2 ||
                !st->b_out0 || !st->b_out1) {
                rc = BM_ERR_MEMORY;
                break;
            }
            fill_f16((uint16_t *)st->o_in0.contents, (size_t)N * D, 0x98501ull,
                     2.0);
            fill_f16((uint16_t *)st->o_in1.contents, (size_t)N * D, 0x98502ull,
                     1.5);
            fill_f16((uint16_t *)st->o_in2.contents, (size_t)N * D, 0x98503ull,
                     1.0);
            memcpy(st->b_in0.contents, st->o_in0.contents, nd_b);
            memcpy(st->b_in1.contents, st->o_in1.contents, nd_b);
            memcpy(st->b_in2.contents, st->o_in2.contents, nd_b);
            rc = build_swiglu_ref(st, &ref);
            ideal_bytes = 10.0 * (double)N * (double)D;
            ideal_flops = 11.0 * (double)N * (double)D;
            break;
        }
        }

        if (rc != BM_OK) {
            if (message[0] == '\0') {
                snprintf(message, message_size, "%s setup failed: %s",
                         request->name, bm_status_str(rc));
            }
            ref_free(&ref);
            train_vs_release(st);
            return rc;
        }

        // 2. Build all Apple candidates
        NSMutableArray<BMVsTrainCand *> *cands = [NSMutableArray new];
        switch (which) {
        case TRAIN_VS_XENT_F16:
            build_xent_cands(st, cands);
            break;
        case TRAIN_VS_ADAMW_GPU_F32:
        case TRAIN_VS_ADAMW_HETERO_F32:
            build_adamw_cands(st, cands);
            break;
        case TRAIN_VS_SDPA_BWD_F16:
            build_sdpa_bwd_cands(st, cands);
            break;
        case TRAIN_VS_RMSNORM_BWD_F16:
            build_rmsnorm_cands(st, cands);
            break;
        case TRAIN_VS_SWIGLU_BWD_F16:
            build_swiglu_cands(st, cands);
            break;
        }

        if (cands.count == 0u) {
            snprintf(message, message_size,
                     "%s: no Apple baseline candidates built", request->name);
            ref_free(&ref);
            train_vs_release(st);
            return BM_ERR_METAL;
        }

        // 3. Verify and trial every Apple candidate; only PASSING candidates
        // are eligible to win. Compare shown_4g() so the winner always matches
        // the exact minimum printed in pair->trials.
        NSMutableArray<NSString *> *trial_names = [NSMutableArray new];
        double trial_walls[32];
        double trial_shown[32];
        int trial_cnt = 0;
        int chosen_idx = -1;
        BMVsTrainCand *winner = nil;
        double best_shown = INFINITY;
        double best_wall = INFINITY;
        double winner_gpu = 0.0;
        NSString *chosen_name = nil;

        for (BMVsTrainCand *cand in cands) {
            if (which == TRAIN_VS_ADAMW_GPU_F32 ||
                which == TRAIN_VS_ADAMW_HETERO_F32) {
                reset_adamw_state(st, VS_BASE, cand.isCpuVdsp);
            }
            if (!cand.isCpuVdsp && st->b_out0 != nil) {
                memset(st->b_out0.contents, 0, st->b_out0.length);
            }
            if (!cand.isCpuVdsp && st->b_out1 != nil) {
                memset(st->b_out1.contents, 0, st->b_out1.length);
            }
            if (!cand.isCpuVdsp && st->b_out2 != nil) {
                memset(st->b_out2.contents, 0, st->b_out2.length);
            }
            uint64_t t0 = bm_cpu_now_ns();
            bm_status s = run_cand_once(st, cand, 0, NULL);
            double first_ns = (double)(bm_cpu_now_ns() - t0);
            if (s != BM_OK) {
                continue;
            }
            int pass = 0;
            char chk[160] = {0};
            verify_side(st, &ref, VS_BASE, cand.isCpuVdsp, 0, &pass, chk,
                        sizeof chk);
            if (!pass) {
                continue;
            }
            double wns = 0.0, gns = 0.0;
            s = trial_cand(st, cand, 0, first_ns, &wns, &gns);
            if (s != BM_OK) {
                continue;
            }
            double sh = shown_4g(wns);
            int idx = trial_cnt;
            if (trial_cnt < 31) {
                [trial_names addObject:cand.name];
                trial_walls[trial_cnt] = wns;
                trial_shown[trial_cnt] = sh;
                trial_cnt++;
            } else {
                idx = -1;
            }
            if (sh < best_shown || (sh == best_shown && wns < best_wall)) {
                best_shown = sh;
                best_wall = wns;
                winner = cand;
                winner_gpu = gns;
                chosen_name = cand.name;
                chosen_idx = idx;
            }
        }

        if (winner == nil) {
            snprintf(message, message_size,
                     "%s: no Apple baseline candidate passed verification",
                     request->name);
            ref_free(&ref);
            train_vs_release(st);
            return BM_ERR_METAL;
        }

        // 4. Trial MTLSharedEvent spin-wait on the winning GPU baseline
        if (!winner.isCpuVdsp) {
            double ev_wall = INFINITY;
            if (trial_cand(st, winner, 1, best_wall, &ev_wall, NULL) == BM_OK) {
                NSString *ev_nm =
                    [NSString stringWithFormat:@"%@.ev", winner.name];
                double ev_sh = shown_4g(ev_wall);
                int ev_idx = trial_cnt;
                if (trial_cnt < 32) {
                    [trial_names addObject:ev_nm];
                    trial_walls[trial_cnt] = ev_wall;
                    trial_shown[trial_cnt] = ev_sh;
                    trial_cnt++;
                } else {
                    ev_idx = -1;
                }
                if (ev_sh < best_shown ||
                    (ev_sh == best_shown && ev_wall < best_wall)) {
                    winner.useEvent = 1;
                    chosen_name = ev_nm;
                    chosen_idx = ev_idx;
                    best_shown = ev_sh;
                    best_wall = ev_wall;
                }
            }
        }
        st->winner = winner;
        st->base_gpu_ns = winner_gpu;

        // 5. Trial our side (wait vs .ev for GPU; single mode for HETERO)
        double ours_w = INFINITY, ours_ev = INFINITY, ours_gpu = 0.0;
        rc = trial_ours(st, 0, &ours_w, &ours_gpu);
        if (rc == BM_OK && !st->is_hetero) {
            rc = trial_ours(st, 1, &ours_ev, NULL);
            st->ours_use_event = (ours_ev < ours_w) ? 1 : 0;
        }
        if (rc != BM_OK) {
            snprintf(message, message_size, "%s: ours trial failed: %s",
                     request->name, bm_status_str(rc));
            ref_free(&ref);
            train_vs_release(st);
            return rc;
        }
        st->ours_gpu_ns = ours_gpu;

        // 6. Clean Step-1 verification run on BOTH sides (+ --corrupt check!)
        if (which == TRAIN_VS_ADAMW_GPU_F32 ||
            which == TRAIN_VS_ADAMW_HETERO_F32) {
            reset_adamw_state(st, VS_OURS, 0);
            reset_adamw_state(st, VS_BASE, winner.isCpuVdsp);
        }
        if (st->o_out0) memset(st->o_out0.contents, 0, st->o_out0.length);
        if (st->o_out1) memset(st->o_out1.contents, 0, st->o_out1.length);
        if (st->o_out2) memset(st->o_out2.contents, 0, st->o_out2.length);
        if (st->b_out0) memset(st->b_out0.contents, 0, st->b_out0.length);
        if (st->b_out1) memset(st->b_out1.contents, 0, st->b_out1.length);
        if (st->b_out2) memset(st->b_out2.contents, 0, st->b_out2.length);

        rc = run_ours_once(st, st->ours_use_event, NULL);
        if (rc == BM_OK) {
            rc = run_cand_once(st, st->winner, st->winner.useEvent, NULL);
        }
        if (rc != BM_OK) {
            snprintf(message, message_size, "%s: final check run failed: %s",
                     request->name, bm_status_str(rc));
            ref_free(&ref);
            train_vs_release(st);
            return rc;
        }

        verify_side(st, &ref, VS_OURS, 0, request->corrupt == VS_OURS,
                    &pair->check_pass[VS_OURS], pair->check[VS_OURS],
                    sizeof pair->check[VS_OURS]);
        verify_side(st, &ref, VS_BASE, winner.isCpuVdsp,
                    request->corrupt == VS_BASE, &pair->check_pass[VS_BASE],
                    pair->check[VS_BASE], sizeof pair->check[VS_BASE]);

        // Reset AdamW inputs to clean Step-1 snapshot before timed sampling
        if (which == TRAIN_VS_ADAMW_GPU_F32 ||
            which == TRAIN_VS_ADAMW_HETERO_F32) {
            reset_adamw_state(st, VS_OURS, 0);
            reset_adamw_state(st, VS_BASE, winner.isCpuVdsp);
        }

        pair->bytes = ideal_bytes;
        pair->flops = ideal_flops;
        pair->calls = 1u;
        snprintf(pair->base_call, sizeof pair->base_call, "%s",
                 chosen_name.UTF8String);
        pair->trials[0] = '\0';
        {
            int order[32];
            uint8_t used_idx[32] = {0};
            int ord_cnt = 0;

            // 1. Place the winning candidate first so chosen_name is always
            //    present in pair->trials and matches the exact minimum.
            if (chosen_idx >= 0 && chosen_idx < trial_cnt) {
                order[ord_cnt++] = chosen_idx;
                used_idx[chosen_idx] = 1u;
            }

            // 2. Sort remaining candidate indices ascending by (shown, wall).
            int rem[32];
            int rem_cnt = 0;
            for (int i = 0; i < trial_cnt; i++) {
                if (!used_idx[i]) {
                    rem[rem_cnt++] = i;
                }
            }
            for (int a = 0; a < rem_cnt; a++) {
                for (int b = a + 1; b < rem_cnt; b++) {
                    int ia = rem[a], ib = rem[b];
                    if (trial_shown[ib] < trial_shown[ia] ||
                        (trial_shown[ib] == trial_shown[ia] &&
                         trial_walls[ib] < trial_walls[ia])) {
                        rem[a] = ib;
                        rem[b] = ia;
                    }
                }
            }

            // 3. Prioritize the fastest member of each distinct baseline family
            //    (e.g., vdsp, mpsg.auto, mpsg.man16, mpsg.man32), then fill the
            //    rest in ascending time order without ever truncating an entry.
            NSMutableSet<NSString *> *seen_fam = [NSMutableSet new];
            for (int k = 0; k < ord_cnt; k++) {
                NSString *nm = trial_names[(NSUInteger)order[k]];
                if ([nm hasSuffix:@".ev"]) {
                    nm = [nm substringToIndex:nm.length - 3u];
                }
                NSRange dot = [nm rangeOfString:@"."
                                        options:NSBackwardsSearch];
                NSString *fam = (dot.location != NSNotFound)
                                    ? [nm substringToIndex:dot.location]
                                    : nm;
                [seen_fam addObject:fam];
            }
            for (int k = 0; k < rem_cnt; k++) {
                int idx = rem[k];
                NSString *nm = trial_names[(NSUInteger)idx];
                if ([nm hasSuffix:@".ev"]) {
                    nm = [nm substringToIndex:nm.length - 3u];
                }
                NSRange dot = [nm rangeOfString:@"."
                                        options:NSBackwardsSearch];
                NSString *fam = (dot.location != NSNotFound)
                                    ? [nm substringToIndex:dot.location]
                                    : nm;
                if (![seen_fam containsObject:fam]) {
                    [seen_fam addObject:fam];
                    order[ord_cnt++] = idx;
                    used_idx[idx] = 1u;
                }
            }
            for (int k = 0; k < rem_cnt; k++) {
                int idx = rem[k];
                if (!used_idx[idx]) {
                    order[ord_cnt++] = idx;
                    used_idx[idx] = 1u;
                }
            }

            size_t pos = 0u;
            for (int k = 0; k < ord_cnt; k++) {
                int idx = order[k];
                char entry[96];
                int elen = snprintf(entry, sizeof entry, "%s%s=%.4g",
                                    pos == 0u ? "" : " ",
                                    trial_names[(NSUInteger)idx].UTF8String,
                                    trial_walls[idx]);
                if (elen <= 0 || (size_t)elen >= sizeof entry) {
                    continue;
                }
                if (pos + (size_t)elen < sizeof pair->trials) {
                    memcpy(pair->trials + pos, entry, (size_t)elen + 1u);
                    pos += (size_t)elen;
                }
            }
        }

        pair->state = st;
        pair->sample = train_vs_sample;
        pair->release = train_vs_release;
    }

    ref_free(&ref);
    return BM_OK;
}
