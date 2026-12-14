// SPDX-License-Identifier: Apache-2.0
#import <Accelerate/Accelerate.h>
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <MetalPerformanceShaders/MetalPerformanceShaders.h>
#import <MetalPerformanceShadersGraph/MetalPerformanceShadersGraph.h>

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "vs.h"

#include <baremetal/status.h>
#include <baremetal/timing.h>
#include <baremetal/vmath.h>

#define VMATH_VS_GPU_TRIAL_SAMPLES 9
#define VMATH_VS_GPU_TRIAL_WARM_NS 8000000ull
#define VMATH_VS_CPU_TRIAL_SAMPLES 5
#define VMATH_VS_CPU_TRIAL_WARM_NS 5000000ull
#define VMATH_VS_SPIN_TIMEOUT_NS 10000000000ull
#define VMATH_VS_MAX_CANDS 6

typedef enum vmath_vs_case {
    VMATH_VS_CPU_EXP_F64 = 0,
    VMATH_VS_CPU_SINCOS_F64 = 1,
    VMATH_VS_GPU_EXP_F32 = 2,
    VMATH_VS_GPU_SINCOS_F32 = 3,
    VMATH_VS_GPU_ERF_F32 = 4,
    VMATH_VS_HETERO_POW_F32 = 5,
} vmath_vs_case;

typedef enum vmath_cand_kind {
    CAND_VFORCE_EXP_F64 = 0,
    CAND_VFORCE_SINCOS_F64 = 1,
    CAND_VFORCE_EXP_F32 = 2,
    CAND_VFORCE_SINCOS_F32 = 3,
    CAND_LIBM_ERF_F32 = 4,
    CAND_VFORCE_POW_F32 = 5,
    CAND_MPSG_L1 = 6,
    CAND_MPSG_L0 = 7,
    CAND_MPSG_EX_L1 = 8,
    CAND_MPSG_EX_L0 = 9,
} vmath_cand_kind;

static id<MTLDevice> g_vmath_dev;
static id<MTLCommandQueue> g_vmath_queue;
static id<MTLSharedEvent> g_vmath_ev;
static uint64_t g_vmath_sig;

static bm_status open_metal(char *message, size_t message_size)
{
    if (g_vmath_dev != nil) {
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
    g_vmath_dev = dev;
    g_vmath_queue = q;
    g_vmath_ev = ev;
    return BM_OK;
}

static uint64_t splitmix64(uint64_t *s)
{
    uint64_t z = (*s += 0x9e3779b97f4a7c15ull);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    return z ^ (z >> 31);
}

static double rng_range(uint64_t *s, double lo, double hi)
{
    double u = (double)(splitmix64(s) >> 11) * 0x1.0p-53;
    return lo + (hi - lo) * u;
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

static uint64_t ulp_f32(float got, float ref)
{
    if (isnan(got) && isnan(ref)) {
        return 0u;
    }
    if (isnan(got) || isnan(ref) || isinf(got) || isinf(ref)) {
        return UINT64_MAX;
    }
    uint32_t a, b;
    memcpy(&a, &got, sizeof a);
    memcpy(&b, &ref, sizeof b);
    if (a == b) {
        return 0u;
    }
    if (((a | b) & 0x7fffffffu) == 0u) {
        return UINT64_MAX;
    }
    uint32_t oa = (a & 0x80000000u) ? ~a : (a | 0x80000000u);
    uint32_t ob = (b & 0x80000000u) ? ~b : (b | 0x80000000u);
    return oa >= ob ? (uint64_t)(oa - ob) : (uint64_t)(ob - oa);
}

static uint64_t ulp_f64(double got, double ref)
{
    if (isnan(got) && isnan(ref)) {
        return 0u;
    }
    if (isnan(got) || isnan(ref) || isinf(got) || isinf(ref)) {
        return UINT64_MAX;
    }
    uint64_t a, b;
    memcpy(&a, &got, sizeof a);
    memcpy(&b, &ref, sizeof b);
    if (a == b) {
        return 0u;
    }
    if (((a | b) & 0x7fffffffffffffffull) == 0ull) {
        return UINT64_MAX;
    }
    uint64_t oa =
        (a & 0x8000000000000000ull) ? ~a : (a | 0x8000000000000000ull);
    uint64_t ob =
        (b & 0x8000000000000000ull) ? ~b : (b | 0x8000000000000000ull);
    return oa >= ob ? (oa - ob) : (ob - oa);
}

static bm_status wait_cmd_buf(id<MTLCommandBuffer> cb, int use_event)
{
    if (use_event) {
        uint64_t sig = ++g_vmath_sig;
        [cb encodeSignalEvent:g_vmath_ev value:sig];
        [cb commit];
        uint64_t t0 = bm_cpu_now_ns();
        while (g_vmath_ev.signaledValue < sig) {
            __asm__ volatile("yield");
            if (bm_cpu_now_ns() - t0 > VMATH_VS_SPIN_TIMEOUT_NS) {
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

static int is_mpsg_cand(vmath_cand_kind k)
{
    return k == CAND_MPSG_L1 || k == CAND_MPSG_L0 || k == CAND_MPSG_EX_L1 ||
           k == CAND_MPSG_EX_L0;
}

typedef struct vmath_vs_state {
    vmath_vs_case which;
    size_t n;
    int is_gpu_case;
    int corrupt;
    uint32_t calls;
    double tick_ns;

    int cand_count;
    vmath_cand_kind cands[VMATH_VS_MAX_CANDS];
    const char *cand_names[VMATH_VS_MAX_CANDS];
    int base_idx;
    int base_use_event;
    int ours_use_event;

    // CPU FP64 buffers (side 0 = base, side 1 = ours)
    double *f64_x[2];
    double *f64_out0[2];
    double *f64_out1[2];

    // CPU FP32 base fallback buffers (for vForce / libm candidates on GPU cases)
    float *f32_cpu_x;
    float *f32_cpu_y;
    float *f32_cpu_out0;
    float *f32_cpu_out1;

    // GPU FP32 buffers (side 0 = base, side 1 = ours)
    bm_gpu_vmath *gpu_eng;
    id<MTLBuffer> gpu_x[2];
    id<MTLBuffer> gpu_y[2];
    id<MTLBuffer> gpu_out0[2];
    id<MTLBuffer> gpu_out1[2];

    // Apple MPSGraph objects
    MPSGraph *graph;
    NSDictionary<MPSGraphTensor *, MPSGraphTensorData *> *feeds;
    NSDictionary<MPSGraphTensor *, MPSGraphTensorData *> *results;
    MPSGraphExecutionDescriptor *ed_l1;
    MPSGraphExecutionDescriptor *ed_l0;
    MPSGraphExecutable *ex_l1;
    MPSGraphExecutable *ex_l0;
    NSArray<MPSGraphTensorData *> *ex_l1_inputs;
    NSArray<MPSGraphTensorData *> *ex_l1_results;
    NSArray<MPSGraphTensorData *> *ex_l0_inputs;
    NSArray<MPSGraphTensorData *> *ex_l0_results;
} vmath_vs_state;

static void vmath_vs_release(void *ptr)
{
    vmath_vs_state *st = (vmath_vs_state *)ptr;
    if (st == NULL) {
        return;
    }
    bm_gpu_vmath_free(st->gpu_eng);
    for (int s = 0; s < 2; s++) {
        free(st->f64_x[s]);
        free(st->f64_out0[s]);
        free(st->f64_out1[s]);
        st->gpu_x[s] = nil;
        st->gpu_y[s] = nil;
        st->gpu_out0[s] = nil;
        st->gpu_out1[s] = nil;
    }
    free(st->f32_cpu_x);
    free(st->f32_cpu_y);
    free(st->f32_cpu_out0);
    free(st->f32_cpu_out1);
    st->graph = nil;
    st->feeds = nil;
    st->results = nil;
    st->ed_l1 = nil;
    st->ed_l0 = nil;
    st->ex_l1 = nil;
    st->ex_l0 = nil;
    st->ex_l1_inputs = nil;
    st->ex_l1_results = nil;
    st->ex_l0_inputs = nil;
    st->ex_l0_results = nil;
    free(st);
}

// ---------------------------------------------------------------------------
// Single-call execution for base candidates and ours
// ---------------------------------------------------------------------------

static bm_status run_mpsgraph_once(const vmath_vs_state *st, vmath_cand_kind k,
                                   int use_event)
{
    @autoreleasepool {
        MPSCommandBuffer *mcb =
            [MPSCommandBuffer commandBufferFromCommandQueue:g_vmath_queue];
        if (mcb == nil) {
            return BM_ERR_METAL;
        }
        if (k == CAND_MPSG_L1 || k == CAND_MPSG_L0) {
            [st->graph encodeToCommandBuffer:mcb
                                       feeds:st->feeds
                            targetOperations:nil
                           resultsDictionary:st->results
                         executionDescriptor:(k == CAND_MPSG_L1 ? st->ed_l1
                                                                : st->ed_l0)];
        } else if (k == CAND_MPSG_EX_L1) {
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
        return wait_cmd_buf(mcb.commandBuffer, use_event);
    }
}

static bm_status run_base_once(const vmath_vs_state *st, int ci, int use_event)
{
    vmath_cand_kind k = st->cands[ci];
    int ni = (int)st->n;
    switch (k) {
    case CAND_VFORCE_EXP_F64:
        vvexp(st->f64_out0[VS_BASE], st->f64_x[VS_BASE], &ni);
        return BM_OK;
    case CAND_VFORCE_SINCOS_F64:
        vvsincos(st->f64_out0[VS_BASE], st->f64_out1[VS_BASE],
                 st->f64_x[VS_BASE], &ni);
        return BM_OK;
    case CAND_VFORCE_EXP_F32:
        vvexpf(st->f32_cpu_out0, st->f32_cpu_x, &ni);
        return BM_OK;
    case CAND_VFORCE_SINCOS_F32:
        vvsincosf(st->f32_cpu_out0, st->f32_cpu_out1, st->f32_cpu_x, &ni);
        return BM_OK;
    case CAND_LIBM_ERF_F32:
        for (size_t i = 0u; i < st->n; i++) {
            st->f32_cpu_out0[i] = erff(st->f32_cpu_x[i]);
        }
        return BM_OK;
    case CAND_VFORCE_POW_F32:
        // vForce vvpowf takes exponent y SECOND and base x THIRD
        vvpowf(st->f32_cpu_out0, st->f32_cpu_y, st->f32_cpu_x, &ni);
        return BM_OK;
    case CAND_MPSG_L1:
    case CAND_MPSG_L0:
    case CAND_MPSG_EX_L1:
    case CAND_MPSG_EX_L0:
        return run_mpsgraph_once(st, k, use_event);
    }
    return BM_ERR_ARG;
}

static bm_status run_ours_once(const vmath_vs_state *st, int use_event)
{
    switch (st->which) {
    case VMATH_VS_CPU_EXP_F64:
        return bm_cpu_vmath_unary_f64(BM_VMATH_EXP, st->n, st->f64_x[VS_OURS],
                                      st->f64_out0[VS_OURS], 0u);
    case VMATH_VS_CPU_SINCOS_F64:
        return bm_cpu_vmath_sincos_f64(st->n, st->f64_x[VS_OURS],
                                       st->f64_out0[VS_OURS],
                                       st->f64_out1[VS_OURS], 0u);
    case VMATH_VS_GPU_EXP_F32:
    case VMATH_VS_GPU_ERF_F32: {
        @autoreleasepool {
            id<MTLCommandBuffer> cb =
                [g_vmath_queue commandBufferWithUnretainedReferences];
            if (cb == nil) {
                return BM_ERR_METAL;
            }
            bm_vmath_op op = (st->which == VMATH_VS_GPU_EXP_F32) ? BM_VMATH_EXP
                                                                 : BM_VMATH_ERF;
            bm_status rc = bm_gpu_vmath_unary_encode(
                st->gpu_eng, (__bridge void *)cb, op, st->n,
                (__bridge void *)st->gpu_x[VS_OURS], 0u,
                (__bridge void *)st->gpu_out0[VS_OURS], 0u);
            if (rc != BM_OK) {
                return rc;
            }
            return wait_cmd_buf(cb, use_event);
        }
    }
    case VMATH_VS_GPU_SINCOS_F32: {
        @autoreleasepool {
            id<MTLCommandBuffer> cb =
                [g_vmath_queue commandBufferWithUnretainedReferences];
            if (cb == nil) {
                return BM_ERR_METAL;
            }
            bm_status rc = bm_gpu_vmath_sincos_encode(
                st->gpu_eng, (__bridge void *)cb, st->n,
                (__bridge void *)st->gpu_x[VS_OURS], 0u,
                (__bridge void *)st->gpu_out0[VS_OURS], 0u,
                (__bridge void *)st->gpu_out1[VS_OURS], 0u);
            if (rc != BM_OK) {
                return rc;
            }
            return wait_cmd_buf(cb, use_event);
        }
    }
    case VMATH_VS_HETERO_POW_F32:
        return bm_gpu_vmath_pow(st->gpu_eng, st->n,
                                (__bridge void *)st->gpu_x[VS_OURS], 0u,
                                (__bridge void *)st->gpu_y[VS_OURS], 0u,
                                (__bridge void *)st->gpu_out0[VS_OURS], 0u,
                                NULL);
    }
    return BM_ERR_ARG;
}

static bm_status vmath_vs_sample(void *ptr, int side, uint32_t calls,
                                 uint64_t *ns)
{
    vmath_vs_state *st = (vmath_vs_state *)ptr;
    uint64_t t0 = bm_cpu_now_ns();
    for (uint32_t c = 0u; c < calls; c++) {
        bm_status rc = (side == VS_BASE)
                           ? run_base_once(st, st->base_idx, st->base_use_event)
                           : run_ours_once(st, st->ours_use_event);
        if (rc != BM_OK) {
            return rc;
        }
    }
    *ns = bm_cpu_now_ns() - t0;
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Short candidate trials (<= 10 ms warmup to hold GPU clocks at P15)
// ---------------------------------------------------------------------------

static bm_status trial_base_cand(const vmath_vs_state *st, int ci,
                                 int use_event, double first_ns, double *out_ns)
{
    const int gpu = is_mpsg_cand(st->cands[ci]);
    const uint64_t warm_cap =
        gpu ? VMATH_VS_GPU_TRIAL_WARM_NS : VMATH_VS_CPU_TRIAL_WARM_NS;
    const int n_samp =
        gpu ? VMATH_VS_GPU_TRIAL_SAMPLES : VMATH_VS_CPU_TRIAL_SAMPLES;
    const uint32_t calls = gpu ? 1u : st->calls;

    if (first_ns <= (double)warm_cap) {
        uint64_t w0 = bm_cpu_now_ns();
        do {
            bm_status rc = run_base_once(st, ci, use_event);
            if (rc != BM_OK) {
                return rc;
            }
        } while (bm_cpu_now_ns() - w0 < warm_cap);
    }

    double samples[VMATH_VS_GPU_TRIAL_SAMPLES];
    for (int s = 0; s < n_samp; s++) {
        uint64_t t0 = bm_cpu_now_ns();
        for (uint32_t c = 0u; c < calls; c++) {
            bm_status rc = run_base_once(st, ci, use_event);
            if (rc != BM_OK) {
                return rc;
            }
        }
        samples[s] = (double)(bm_cpu_now_ns() - t0) / (double)calls;
    }
    *out_ns = median_double(samples, n_samp);
    return BM_OK;
}

static bm_status trial_ours_gpu(const vmath_vs_state *st, int use_event,
                                double *out_ns)
{
    uint64_t w0 = bm_cpu_now_ns();
    do {
        bm_status rc = run_ours_once(st, use_event);
        if (rc != BM_OK) {
            return rc;
        }
    } while (bm_cpu_now_ns() - w0 < VMATH_VS_GPU_TRIAL_WARM_NS);

    double samples[VMATH_VS_GPU_TRIAL_SAMPLES];
    for (int s = 0; s < VMATH_VS_GPU_TRIAL_SAMPLES; s++) {
        uint64_t t0 = bm_cpu_now_ns();
        bm_status rc = run_ours_once(st, use_event);
        if (rc != BM_OK) {
            return rc;
        }
        samples[s] = (double)(bm_cpu_now_ns() - t0);
    }
    *out_ns = median_double(samples, VMATH_VS_GPU_TRIAL_SAMPLES);
    return BM_OK;
}

// ---------------------------------------------------------------------------
// MPSGraph construction with explicit feedTensors & targetTensors mapping
// ---------------------------------------------------------------------------

static bm_status build_mpsgraph(vmath_vs_state *st)
{
    @autoreleasepool {
        NSArray<NSNumber *> *shape = @[ @((NSUInteger)st->n) ];
        MPSGraph *g = [[MPSGraph alloc] init];
        MPSGraphTensor *tx = [g placeholderWithShape:shape
                                            dataType:MPSDataTypeFloat32
                                                name:@"x"];
        MPSGraphTensorData *tdx =
            [[MPSGraphTensorData alloc] initWithMTLBuffer:st->gpu_x[VS_BASE]
                                                    shape:shape
                                                 dataType:MPSDataTypeFloat32];
        MPSGraphShapedType *stx =
            [[MPSGraphShapedType alloc] initWithShape:shape
                                             dataType:MPSDataTypeFloat32];

        MPSGraphTensor *ty = nil;
        MPSGraphTensorData *tdy = nil;
        MPSGraphTensor *to0 = nil;
        MPSGraphTensor *to1 = nil;
        MPSGraphTensorData *tdo0 =
            [[MPSGraphTensorData alloc] initWithMTLBuffer:st->gpu_out0[VS_BASE]
                                                    shape:shape
                                                 dataType:MPSDataTypeFloat32];
        MPSGraphTensorData *tdo1 = nil;
        NSDictionary<MPSGraphTensor *, MPSGraphShapedType *> *comp_feeds = nil;
        NSArray<MPSGraphTensor *> *targets = nil;

        if (st->which == VMATH_VS_GPU_EXP_F32) {
            to0 = [g exponentWithTensor:tx name:@"exp"];
            st->feeds = @{tx : tdx};
            st->results = @{to0 : tdo0};
            comp_feeds = @{tx : stx};
            targets = @[ to0 ];
        } else if (st->which == VMATH_VS_GPU_ERF_F32) {
            to0 = [g erfWithTensor:tx name:@"erf"];
            st->feeds = @{tx : tdx};
            st->results = @{to0 : tdo0};
            comp_feeds = @{tx : stx};
            targets = @[ to0 ];
        } else if (st->which == VMATH_VS_GPU_SINCOS_F32) {
            to0 = [g sinWithTensor:tx name:@"sin"];
            to1 = [g cosWithTensor:tx name:@"cos"];
            tdo1 = [[MPSGraphTensorData alloc]
                initWithMTLBuffer:st->gpu_out1[VS_BASE]
                            shape:shape
                         dataType:MPSDataTypeFloat32];
            st->feeds = @{tx : tdx};
            st->results = @{to0 : tdo0, to1 : tdo1};
            comp_feeds = @{tx : stx};
            targets = @[ to0, to1 ];
        } else if (st->which == VMATH_VS_HETERO_POW_F32) {
            ty = [g placeholderWithShape:shape
                                dataType:MPSDataTypeFloat32
                                    name:@"y"];
            tdy = [[MPSGraphTensorData alloc]
                initWithMTLBuffer:st->gpu_y[VS_BASE]
                            shape:shape
                         dataType:MPSDataTypeFloat32];
            MPSGraphShapedType *sty =
                [[MPSGraphShapedType alloc] initWithShape:shape
                                                 dataType:MPSDataTypeFloat32];
            to0 = [g powerWithPrimaryTensor:tx secondaryTensor:ty name:@"pow"];
            st->feeds = @{tx : tdx, ty : tdy};
            st->results = @{to0 : tdo0};
            comp_feeds = @{tx : stx, ty : sty};
            targets = @[ to0 ];
        } else {
            return BM_ERR_UNSUPPORTED;
        }

        st->graph = g;
        MPSGraphCompilationDescriptor *cd1 =
            [[MPSGraphCompilationDescriptor alloc] init];
        cd1.optimizationLevel = MPSGraphOptimizationLevel1;
        MPSGraphCompilationDescriptor *cd0 =
            [[MPSGraphCompilationDescriptor alloc] init];
        cd0.optimizationLevel = MPSGraphOptimizationLevel0;
        st->ed_l1 = [[MPSGraphExecutionDescriptor alloc] init];
        st->ed_l1.compilationDescriptor = cd1;
        st->ed_l0 = [[MPSGraphExecutionDescriptor alloc] init];
        st->ed_l0.compilationDescriptor = cd0;

        MPSGraphDevice *mdev = [MPSGraphDevice deviceWithMTLDevice:g_vmath_dev];
        st->ex_l1 = [g compileWithDevice:mdev
                                   feeds:comp_feeds
                           targetTensors:targets
                        targetOperations:nil
                   compilationDescriptor:cd1];
        st->ex_l0 = [g compileWithDevice:mdev
                                   feeds:comp_feeds
                           targetTensors:targets
                        targetOperations:nil
                   compilationDescriptor:cd0];

        // Explicit mapping of BOTH feedTensors and targetTensors
        MPSGraphExecutable *exs[2] = {st->ex_l1, st->ex_l0};
        for (int e = 0; e < 2; e++) {
            MPSGraphExecutable *ex = exs[e];
            if (ex == nil) {
                continue;
            }
            NSMutableArray<MPSGraphTensorData *> *ins =
                [NSMutableArray arrayWithCapacity:ex.feedTensors.count];
            NSMutableArray<MPSGraphTensorData *> *outs =
                [NSMutableArray arrayWithCapacity:ex.targetTensors.count];
            NSUInteger exp_in = (ty != nil) ? 2u : 1u;
            int ok = (ex.feedTensors.count == exp_in &&
                      ex.targetTensors.count == targets.count);
            for (MPSGraphTensor *ft in ex.feedTensors) {
                if (ft == tx) {
                    [ins addObject:tdx];
                } else if (ty != nil && ft == ty) {
                    [ins addObject:tdy];
                } else {
                    ok = 0;
                }
            }
            for (MPSGraphTensor *tt in ex.targetTensors) {
                if (tt == to0) {
                    [outs addObject:tdo0];
                } else if (to1 != nil && tt == to1) {
                    [outs addObject:tdo1];
                } else {
                    ok = 0;
                }
            }
            if (!ok) {
                if (e == 0) {
                    st->ex_l1 = nil;
                } else {
                    st->ex_l0 = nil;
                }
            } else if (e == 0) {
                st->ex_l1_inputs = ins;
                st->ex_l1_results = outs;
            } else {
                st->ex_l0_inputs = ins;
                st->ex_l0_results = outs;
            }
        }
        return BM_OK;
    }
}

// ---------------------------------------------------------------------------
// 100% element-wise exact ULP verification on BOTH sides
// ---------------------------------------------------------------------------

static void check_f64_100pct(const double *g0, const double *g1,
                             const double *r0, const double *r1, size_t n,
                             uint64_t lim, int *pass, char *txt, size_t txt_sz)
{
    uint64_t maxu = 0u;
    size_t bad = 0u;
    size_t first_bad = 0u;
    for (size_t i = 0u; i < n; i++) {
        uint64_t u = ulp_f64(g0[i], r0[i]);
        if (g1 != NULL) {
            uint64_t u1 = ulp_f64(g1[i], r1[i]);
            if (u1 > u) {
                u = u1;
            }
        }
        if (u > maxu) {
            maxu = u;
        }
        if (u > lim) {
            if (bad == 0u) {
                first_bad = i;
            }
            bad++;
        }
    }
    *pass = (bad == 0u);
    if (bad == 0u) {
        snprintf(txt, txt_sz, "max_ulp=%llu <= %llu (%zu/%zu)",
                 (unsigned long long)maxu, (unsigned long long)lim, n, n);
    } else {
        snprintf(txt, txt_sz,
                 "fail %zu/%zu first=%zu max_ulp=%llu > %llu got=%g ref=%g",
                 bad, n, first_bad, (unsigned long long)maxu,
                 (unsigned long long)lim, g0[first_bad], r0[first_bad]);
    }
}

static void check_f32_100pct(const float *g0, const float *g1, const float *r0,
                             const float *r1, size_t n, uint64_t lim, int *pass,
                             char *txt, size_t txt_sz)
{
    uint64_t maxu = 0u;
    size_t bad = 0u;
    size_t first_bad = 0u;
    for (size_t i = 0u; i < n; i++) {
        uint64_t u = ulp_f32(g0[i], r0[i]);
        if (g1 != NULL) {
            uint64_t u1 = ulp_f32(g1[i], r1[i]);
            if (u1 > u) {
                u = u1;
            }
        }
        if (u > maxu) {
            maxu = u;
        }
        if (u > lim) {
            if (bad == 0u) {
                first_bad = i;
            }
            bad++;
        }
    }
    *pass = (bad == 0u);
    if (bad == 0u) {
        snprintf(txt, txt_sz, "max_ulp=%llu <= %llu (%zu/%zu)",
                 (unsigned long long)maxu, (unsigned long long)lim, n, n);
    } else {
        snprintf(txt, txt_sz,
                 "fail %zu/%zu first=%zu max_ulp=%llu > %llu got=%g ref=%g",
                 bad, n, first_bad, (unsigned long long)maxu,
                 (unsigned long long)lim, (double)g0[first_bad],
                 (double)r0[first_bad]);
    }
}

static uint64_t ours_ulp_lim(vmath_vs_case w)
{
    return (w == VMATH_VS_GPU_ERF_F32 || w == VMATH_VS_HETERO_POW_F32) ? 2u
                                                                       : 1u;
}

static uint64_t base_ulp_lim(vmath_vs_case w)
{
    // Apple vForce vvsincos drifts up to 3 ULP and MPSGraph erf up to 4 ULP;
    // keep Apple's fastest native kernels honestly in the race while checking
    // 100% of elements tightly against NaN/Inf/drift.
    if (w == VMATH_VS_GPU_ERF_F32) {
        return 4u;
    }
    if (w == VMATH_VS_CPU_SINCOS_F64 || w == VMATH_VS_GPU_SINCOS_F32) {
        return 3u;
    }
    return 2u;
}

static void zero_base_output(const vmath_vs_state *st, int ci)
{
    vmath_cand_kind k = st->cands[ci];
    if (!st->is_gpu_case) {
        memset(st->f64_out0[VS_BASE], 0, st->n * sizeof(double));
        if (st->f64_out1[VS_BASE] != NULL) {
            memset(st->f64_out1[VS_BASE], 0, st->n * sizeof(double));
        }
    } else if (is_mpsg_cand(k)) {
        memset(st->gpu_out0[VS_BASE].contents, 0, st->n * sizeof(float));
        if (st->gpu_out1[VS_BASE] != nil) {
            memset(st->gpu_out1[VS_BASE].contents, 0, st->n * sizeof(float));
        }
    } else {
        memset(st->f32_cpu_out0, 0, st->n * sizeof(float));
        if (st->f32_cpu_out1 != NULL) {
            memset(st->f32_cpu_out1, 0, st->n * sizeof(float));
        }
    }
}

static void verify_base_output(const vmath_vs_state *st, int ci,
                               const double *dref0, const double *dref1,
                               const float *fref0, const float *fref1,
                               int *pass, char *txt, size_t txt_sz)
{
    uint64_t lim = base_ulp_lim(st->which);
    if (!st->is_gpu_case) {
        check_f64_100pct(st->f64_out0[VS_BASE], st->f64_out1[VS_BASE], dref0,
                         dref1, st->n, lim, pass, txt, txt_sz);
        return;
    }
    if (is_mpsg_cand(st->cands[ci])) {
        const float *g0 = (const float *)st->gpu_out0[VS_BASE].contents;
        const float *g1 = st->gpu_out1[VS_BASE] != nil
                              ? (const float *)st->gpu_out1[VS_BASE].contents
                              : NULL;
        check_f32_100pct(g0, g1, fref0, fref1, st->n, lim, pass, txt, txt_sz);
    } else {
        check_f32_100pct(st->f32_cpu_out0, st->f32_cpu_out1, fref0, fref1,
                         st->n, lim, pass, txt, txt_sz);
    }
}

static void verify_ours_output(const vmath_vs_state *st, const double *dref0,
                               const double *dref1, const float *fref0,
                               const float *fref1, int *pass, char *txt,
                               size_t txt_sz)
{
    uint64_t lim = ours_ulp_lim(st->which);
    if (!st->is_gpu_case) {
        check_f64_100pct(st->f64_out0[VS_OURS], st->f64_out1[VS_OURS], dref0,
                         dref1, st->n, lim, pass, txt, txt_sz);
        return;
    }
    const float *g0 = (const float *)st->gpu_out0[VS_OURS].contents;
    const float *g1 = st->gpu_out1[VS_OURS] != nil
                          ? (const float *)st->gpu_out1[VS_OURS].contents
                          : NULL;
    check_f32_100pct(g0, g1, fref0, fref1, st->n, lim, pass, txt, txt_sz);
}

// ---------------------------------------------------------------------------
// Request parsing and preparation
// ---------------------------------------------------------------------------

static bm_status parse_vmath_request(const vs_request *req,
                                     vmath_vs_case *which, size_t *n_out,
                                     char *msg, size_t msg_sz)
{
    if (req->dim_count != 1 || req->dims[0] == 0u ||
        req->dims[0] > ((uint64_t)1u << 30)) {
        snprintf(msg, msg_sz, "%s expects a single positive element count N",
                 req->name);
        return BM_ERR_ARG;
    }
    *n_out = (size_t)req->dims[0];
    if (strcmp(req->name, "cpu.vmath.exp.f64") == 0) {
        *which = VMATH_VS_CPU_EXP_F64;
    } else if (strcmp(req->name, "cpu.vmath.sincos.f64") == 0) {
        *which = VMATH_VS_CPU_SINCOS_F64;
    } else if (strcmp(req->name, "gpu.vmath.exp.f32") == 0) {
        *which = VMATH_VS_GPU_EXP_F32;
    } else if (strcmp(req->name, "gpu.vmath.sincos.f32") == 0) {
        *which = VMATH_VS_GPU_SINCOS_F32;
    } else if (strcmp(req->name, "gpu.vmath.erf.f32") == 0) {
        *which = VMATH_VS_GPU_ERF_F32;
    } else if (strcmp(req->name, "vmath.hetero.pow.f32") == 0) {
        *which = VMATH_VS_HETERO_POW_F32;
    } else {
        snprintf(msg, msg_sz, "unknown vmath case %s", req->name);
        return BM_ERR_ARG;
    }
    return BM_OK;
}

bm_status vs_vmath_prepare(const vs_request *request, vs_pair *pair,
                           char *message, size_t message_size)
{
    memset(pair, 0, sizeof *pair);
    vmath_vs_case which;
    size_t n = 0u;
    bm_status status =
        parse_vmath_request(request, &which, &n, message, message_size);
    if (status != BM_OK) {
        return status;
    }

    vmath_vs_state *st = (vmath_vs_state *)calloc(1u, sizeof *st);
    if (st == NULL) {
        snprintf(message, message_size, "host allocation failed");
        return BM_ERR_MEMORY;
    }
    st->which = which;
    st->n = n;
    st->is_gpu_case =
        (which != VMATH_VS_CPU_EXP_F64 && which != VMATH_VS_CPU_SINCOS_F64);
    st->corrupt = request->corrupt;
    st->tick_ns = bm_clock_tick_ns(BM_CLOCK_COUNTER);
    if (st->tick_ns <= 0.0) {
        st->tick_ns = 1.0;
    }

    uint64_t rng = 0x51a9d31100000001ull ^ ((uint64_t)which << 32) ^ (uint64_t)n;
    double *dref0 = NULL;
    double *dref1 = NULL;
    float *fref0 = NULL;
    float *fref1 = NULL;

    @autoreleasepool {
        if (!st->is_gpu_case) {
            const int is_sc = (which == VMATH_VS_CPU_SINCOS_F64);
            for (int s = 0; s < 2; s++) {
                st->f64_x[s] = (double *)malloc(n * sizeof(double));
                st->f64_out0[s] = (double *)malloc(n * sizeof(double));
                if (is_sc) {
                    st->f64_out1[s] = (double *)malloc(n * sizeof(double));
                }
                if (!st->f64_x[s] || !st->f64_out0[s] ||
                    (is_sc && !st->f64_out1[s])) {
                    vmath_vs_release(st);
                    snprintf(message, message_size,
                             "CPU FP64 buffer allocation failed");
                    return BM_ERR_MEMORY;
                }
            }
            for (size_t i = 0u; i < n; i++) {
                st->f64_x[VS_OURS][i] = rng_range(&rng, -10.0, 10.0);
            }
            memcpy(st->f64_x[VS_BASE], st->f64_x[VS_OURS], n * sizeof(double));

            dref0 = (double *)malloc(n * sizeof(double));
            if (is_sc) {
                dref1 = (double *)malloc(n * sizeof(double));
            }
            if (!dref0 || (is_sc && !dref1)) {
                free(dref0);
                free(dref1);
                vmath_vs_release(st);
                snprintf(message, message_size, "reference allocation failed");
                return BM_ERR_MEMORY;
            }
            if (is_sc) {
                for (size_t i = 0u; i < n; i++) {
                    __sincos(st->f64_x[VS_OURS][i], &dref0[i], &dref1[i]);
                }
            } else {
                for (size_t i = 0u; i < n; i++) {
                    dref0[i] = exp(st->f64_x[VS_OURS][i]);
                }
            }

            st->calls = (n < 262144u) ? (uint32_t)(262144u / n) : 1u;
            pair->calls = st->calls;
            st->cand_count = 0;
            if (is_sc) {
                st->cands[st->cand_count] = CAND_VFORCE_SINCOS_F64;
                st->cand_names[st->cand_count++] = "vForce.vvsincos";
            } else {
                st->cands[st->cand_count] = CAND_VFORCE_EXP_F64;
                st->cand_names[st->cand_count++] = "vForce.vvexp";
            }
        } else {
            status = open_metal(message, message_size);
            if (status != BM_OK) {
                vmath_vs_release(st);
                return status;
            }
            const int is_sc = (which == VMATH_VS_GPU_SINCOS_F32);
            const int is_pow = (which == VMATH_VS_HETERO_POW_F32);
            const size_t bytes = n * sizeof(float);
            for (int s = 0; s < 2; s++) {
                st->gpu_x[s] =
                    [g_vmath_dev newBufferWithLength:bytes
                                             options:MTLResourceStorageModeShared];
                st->gpu_out0[s] =
                    [g_vmath_dev newBufferWithLength:bytes
                                             options:MTLResourceStorageModeShared];
                if (is_sc) {
                    st->gpu_out1[s] = [g_vmath_dev
                        newBufferWithLength:bytes
                                    options:MTLResourceStorageModeShared];
                }
                if (is_pow) {
                    st->gpu_y[s] = [g_vmath_dev
                        newBufferWithLength:bytes
                                    options:MTLResourceStorageModeShared];
                }
                if (st->gpu_x[s] == nil || st->gpu_out0[s] == nil ||
                    (is_sc && st->gpu_out1[s] == nil) ||
                    (is_pow && st->gpu_y[s] == nil)) {
                    vmath_vs_release(st);
                    snprintf(message, message_size,
                             "Metal buffer allocation failed");
                    return BM_ERR_MEMORY;
                }
            }

            st->f32_cpu_x = (float *)malloc(bytes);
            st->f32_cpu_out0 = (float *)malloc(bytes);
            if (is_sc) {
                st->f32_cpu_out1 = (float *)malloc(bytes);
            }
            if (is_pow) {
                st->f32_cpu_y = (float *)malloc(bytes);
            }
            if (!st->f32_cpu_x || !st->f32_cpu_out0 ||
                (is_sc && !st->f32_cpu_out1) || (is_pow && !st->f32_cpu_y)) {
                vmath_vs_release(st);
                snprintf(message, message_size, "CPU FP32 alloc failed");
                return BM_ERR_MEMORY;
            }

            float *xp = (float *)st->gpu_x[VS_OURS].contents;
            float *yp = is_pow ? (float *)st->gpu_y[VS_OURS].contents : NULL;
            if (which == VMATH_VS_GPU_ERF_F32) {
                for (size_t i = 0u; i < n; i++) {
                    xp[i] = (float)rng_range(&rng, -4.0, 4.0);
                }
            } else if (is_pow) {
                for (size_t i = 0u; i < n; i++) {
                    xp[i] = (float)rng_range(&rng, 0.25, 4.0);
                    yp[i] = (float)rng_range(&rng, -3.5, 3.5);
                }
            } else {
                for (size_t i = 0u; i < n; i++) {
                    xp[i] = (float)rng_range(&rng, -10.0, 10.0);
                }
            }
            memcpy(st->gpu_x[VS_BASE].contents, xp, bytes);
            memcpy(st->f32_cpu_x, xp, bytes);
            if (is_pow) {
                memcpy(st->gpu_y[VS_BASE].contents, yp, bytes);
                memcpy(st->f32_cpu_y, yp, bytes);
            }

            fref0 = (float *)malloc(bytes);
            if (is_sc) {
                fref1 = (float *)malloc(bytes);
            }
            if (!fref0 || (is_sc && !fref1)) {
                free(fref0);
                free(fref1);
                vmath_vs_release(st);
                snprintf(message, message_size, "reference alloc failed");
                return BM_ERR_MEMORY;
            }
            if (which == VMATH_VS_GPU_EXP_F32) {
                for (size_t i = 0u; i < n; i++) {
                    fref0[i] = (float)exp((double)xp[i]);
                }
            } else if (which == VMATH_VS_GPU_ERF_F32) {
                for (size_t i = 0u; i < n; i++) {
                    fref0[i] = (float)erf((double)xp[i]);
                }
            } else if (is_sc) {
                for (size_t i = 0u; i < n; i++) {
                    double d = (double)xp[i];
                    fref0[i] = (float)sin(d);
                    fref1[i] = (float)cos(d);
                }
            } else {
                for (size_t i = 0u; i < n; i++) {
                    fref0[i] = (float)pow((double)xp[i], (double)yp[i]);
                }
            }

            bm_vmath_mode em = is_pow ? BM_VMATH_HETERO : BM_VMATH_GPU;
            status = bm_gpu_vmath_create((__bridge void *)g_vmath_dev,
                                         (__bridge void *)g_vmath_queue, em,
                                         &st->gpu_eng, message, message_size);
            if (status != BM_OK) {
                free(fref0);
                free(fref1);
                vmath_vs_release(st);
                return status;
            }
            status = build_mpsgraph(st);
            if (status != BM_OK) {
                free(fref0);
                free(fref1);
                vmath_vs_release(st);
                snprintf(message, message_size, "MPSGraph setup failed");
                return status;
            }

            st->calls = 1u;
            pair->calls = 1u;
            st->cand_count = 0;
            // Run CPU fallback candidate first so GPU trials stay warm in P15
            if (which == VMATH_VS_GPU_EXP_F32) {
                st->cands[st->cand_count] = CAND_VFORCE_EXP_F32;
                st->cand_names[st->cand_count++] = "vForce.vvexpf";
            } else if (which == VMATH_VS_GPU_SINCOS_F32) {
                st->cands[st->cand_count] = CAND_VFORCE_SINCOS_F32;
                st->cand_names[st->cand_count++] = "vForce.vvsincosf";
            } else if (which == VMATH_VS_GPU_ERF_F32) {
                st->cands[st->cand_count] = CAND_LIBM_ERF_F32;
                st->cand_names[st->cand_count++] = "libm.erff";
            } else {
                st->cands[st->cand_count] = CAND_VFORCE_POW_F32;
                st->cand_names[st->cand_count++] = "vForce.vvpowf";
            }
            st->cands[st->cand_count] = CAND_MPSG_L1;
            st->cand_names[st->cand_count++] = "mpsg.L1";
            st->cands[st->cand_count] = CAND_MPSG_L0;
            st->cand_names[st->cand_count++] = "mpsg.L0";
            if (st->ex_l1 != nil) {
                st->cands[st->cand_count] = CAND_MPSG_EX_L1;
                st->cand_names[st->cand_count++] = "mpsg.exL1";
            }
            if (st->ex_l0 != nil) {
                st->cands[st->cand_count] = CAND_MPSG_EX_L0;
                st->cand_names[st->cand_count++] = "mpsg.exL0";
            }
        }

        // Verify & trial EVERY Apple base candidate
        int best_ci = 0;
        int best_gpu_ci = -1;
        double best_shown = INFINITY;
        double best_gpu_shown = INFINITY;
        size_t used = 0u;
        pair->trials[0] = '\0';

        for (int ci = 0; ci < st->cand_count; ci++) {
            int cpass = 0;
            char ctxt[sizeof pair->check[0]] = "";
            zero_base_output(st, ci);
            uint64_t vt0 = bm_cpu_now_ns();
            status = run_base_once(st, ci, 0);
            double first_ns = (double)(bm_cpu_now_ns() - vt0);
            if (status == BM_OK) {
                verify_base_output(st, ci, dref0, dref1, fref0, fref1, &cpass,
                                   ctxt, sizeof ctxt);
            }
            double ns = INFINITY;
            if (status == BM_OK && cpass) {
                status = trial_base_cand(st, ci, 0, first_ns, &ns);
                if (status != BM_OK) {
                    free(dref0); free(dref1); free(fref0); free(fref1);
                    vmath_vs_release(st);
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
            if (is_mpsg_cand(st->cands[ci]) && sh < best_gpu_shown) {
                best_gpu_shown = sh;
                best_gpu_ci = ci;
            }
        }

        // Symmetric MTLSharedEvent .ev trial on the winning Apple GPU candidate
        st->base_idx = best_ci;
        st->base_use_event = 0;
        if (best_gpu_ci >= 0 && isfinite(best_gpu_shown)) {
            double ev_ns = INFINITY;
            status = trial_base_cand(st, best_gpu_ci, 1, 0.0, &ev_ns);
            if (status != BM_OK) {
                free(dref0); free(dref1); free(fref0); free(fref1);
                vmath_vs_release(st);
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
            if (shown_4g(ev_ns) < best_shown) {
                best_shown = shown_4g(ev_ns);
                st->base_idx = best_gpu_ci;
                st->base_use_event = 1;
            }
        }

        // Final 100% verified run of winning base candidate
        zero_base_output(st, st->base_idx);
        status = run_base_once(st, st->base_idx, st->base_use_event);
        if (status != BM_OK) {
            free(dref0); free(dref1); free(fref0); free(fref1);
            vmath_vs_release(st);
            return status;
        }
        verify_base_output(st, st->base_idx, dref0, dref1, fref0, fref1,
                           &pair->check_pass[VS_BASE], pair->check[VS_BASE],
                           sizeof pair->check[VS_BASE]);

        // Trial ours wait mode (GPU) or calibrate Hetero, then verify 100%
        if (!st->is_gpu_case) {
            memset(st->f64_out0[VS_OURS], 0, n * sizeof(double));
            if (st->f64_out1[VS_OURS] != NULL) {
                memset(st->f64_out1[VS_OURS], 0, n * sizeof(double));
            }
            status = run_ours_once(st, 0);
            if (status != BM_OK) {
                free(dref0); free(dref1); free(fref0); free(fref1);
                vmath_vs_release(st);
                return status;
            }
            verify_ours_output(st, dref0, dref1, fref0, fref1,
                               &pair->check_pass[VS_OURS], pair->check[VS_OURS],
                               sizeof pair->check[VS_OURS]);
        } else {
            if (which == VMATH_VS_HETERO_POW_F32) {
                st->ours_use_event = 1;
                for (int w = 0; w < 4; w++) {
                    status = run_ours_once(st, 1);
                    if (status != BM_OK) {
                        free(dref0); free(dref1); free(fref0); free(fref1);
                        vmath_vs_release(st);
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
                    free(dref0); free(dref1); free(fref0); free(fref1);
                    vmath_vs_release(st);
                    return status;
                }
                st->ours_use_event = (w_ev <= w_wait) ? 1 : 0;
            }
            memset(st->gpu_out0[VS_OURS].contents, 0, n * sizeof(float));
            if (st->gpu_out1[VS_OURS] != nil) {
                memset(st->gpu_out1[VS_OURS].contents, 0, n * sizeof(float));
            }
            status = run_ours_once(st, st->ours_use_event);
            if (status != BM_OK) {
                free(dref0); free(dref1); free(fref0); free(fref1);
                vmath_vs_release(st);
                return status;
            }
            verify_ours_output(st, dref0, dref1, fref0, fref1,
                               &pair->check_pass[VS_OURS], pair->check[VS_OURS],
                               sizeof pair->check[VS_OURS]);
        }

        // --corrupt ours / --corrupt base fault-injection gate
        if (st->corrupt == VS_OURS) {
            if (!st->is_gpu_case) {
                st->f64_out0[VS_OURS][0] = NAN;
            } else {
                ((float *)st->gpu_out0[VS_OURS].contents)[0] = NAN;
            }
            verify_ours_output(st, dref0, dref1, fref0, fref1,
                               &pair->check_pass[VS_OURS], pair->check[VS_OURS],
                               sizeof pair->check[VS_OURS]);
        } else if (st->corrupt == VS_BASE) {
            if (!st->is_gpu_case) {
                st->f64_out0[VS_BASE][0] = NAN;
            } else if (is_mpsg_cand(st->cands[st->base_idx])) {
                ((float *)st->gpu_out0[VS_BASE].contents)[0] = NAN;
            } else {
                st->f32_cpu_out0[0] = NAN;
            }
            verify_base_output(st, st->base_idx, dref0, dref1, fref0, fref1,
                               &pair->check_pass[VS_BASE], pair->check[VS_BASE],
                               sizeof pair->check[VS_BASE]);
        }

        free(dref0);
        free(dref1);
        free(fref0);
        free(fref1);
    }

    if (which == VMATH_VS_CPU_EXP_F64) {
        pair->bytes = (double)n * 16.0;
        pair->flops = (double)n * 20.0;
    } else if (which == VMATH_VS_CPU_SINCOS_F64) {
        pair->bytes = (double)n * 24.0;
        pair->flops = (double)n * 44.0;
    } else if (which == VMATH_VS_GPU_EXP_F32) {
        pair->bytes = (double)n * 8.0;
        pair->flops = (double)n * 16.0;
    } else if (which == VMATH_VS_GPU_SINCOS_F32) {
        pair->bytes = (double)n * 12.0;
        pair->flops = (double)n * 34.0;
    } else if (which == VMATH_VS_GPU_ERF_F32) {
        pair->bytes = (double)n * 8.0;
        pair->flops = (double)n * 32.0;
    } else {
        pair->bytes = (double)n * 12.0;
        pair->flops = (double)n * 48.0;
    }

    pair->state = st;
    pair->sample = vmath_vs_sample;
    pair->release = vmath_vs_release;
    snprintf(pair->base_call, sizeof pair->base_call, "%s%s",
             st->cand_names[st->base_idx], st->base_use_event ? ".ev" : "");
    return BM_OK;
}
