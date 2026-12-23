// SPDX-License-Identifier: Apache-2.0
#define ACCELERATE_NEW_LAPACK
#import <Accelerate/Accelerate.h>
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <MetalPerformanceShaders/MetalPerformanceShaders.h>
#import <MetalPerformanceShadersGraph/MetalPerformanceShadersGraph.h>

#include <dispatch/dispatch.h>
#include <float.h>
#include <limits.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "vs.h"

#include <baremetal/pgm.h>
#include <baremetal/status.h>
#include <baremetal/timing.h>

#define PVS_CPU_THREADS 10u
#define PVS_TRIAL_SAMPLES 3
#define PVS_TRIAL_WARM_NS 15000000ull
#define PVS_SPIN_TIMEOUT_NS 60000000000ull
#define PVS_MAX_CANDS 8
#define PVS_MAX_RAM_BYTES (6ull << 30)
#define PVS_HALF_LOG_2PI 0.91893853320467274178

typedef enum pvs_kind {
    PVS_TREE = 0,
    PVS_LBP = 1,
    PVS_TRW = 2,
    PVS_GLASSO = 3,
    PVS_CAVI = 4,
    PVS_CL = 5,
} pvs_kind;

typedef enum pvs_cand {
    PC_GCD_10C = 0,
    PC_ACC_10C = 1,
    PC_VFORCE_10C = 2,
    PC_MPSG_EXL1 = 3,
    PC_MPSG_EXL0 = 4,
    PC_MPSG_L1 = 5,
    PC_MPSG_L0 = 6,
} pvs_cand;

static id<MTLDevice> g_pvs_dev;
static id<MTLCommandQueue> g_pvs_q;
static id<MTLSharedEvent> g_pvs_ev;
static uint64_t g_pvs_sig;

static bm_status pvs_open_metal(char *message, size_t message_size)
{
    if (g_pvs_dev != nil) return BM_OK;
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
    g_pvs_dev = dev;
    g_pvs_q = q;
    g_pvs_ev = ev;
    return BM_OK;
}

static const char *pvs_cand_name(pvs_cand c)
{
    switch (c) {
    case PC_GCD_10C: return "gcd.10c";
    case PC_ACC_10C: return "acc.10c";
    case PC_VFORCE_10C: return "vforce.10c";
    case PC_MPSG_EXL1: return "mpsg.exl1";
    case PC_MPSG_EXL0: return "mpsg.exl0";
    case PC_MPSG_L1: return "mpsg.l1.ev";
    case PC_MPSG_L0: return "mpsg.l0.ev";
    }
    return "unknown";
}

static inline uint64_t pvs_sm64(uint64_t *st)
{
    uint64_t z = (*st += 0x9E3779B97F4A7C15ull);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}

static inline double pvs_u01(uint64_t *st)
{
    return ((double)(pvs_sm64(st) >> 11) + 0.5) * 0x1.0p-53;
}

static inline float pvs_sym(uint64_t *st, float sc)
{
    return (float)((2.0 * pvs_u01(st) - 1.0) * (double)sc);
}

static int pvs_cmp_double(const void *a, const void *b)
{
    double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}

static double pvs_shown_4g(double ns)
{
    char buf[64];
    snprintf(buf, sizeof buf, "%.4g", ns);
    return strtod(buf, NULL);
}

static id<MTLBuffer> pvs_alloc_shared(size_t bytes)
{
    size_t sz = bytes > 64u ? bytes : 64u;
    return [g_pvs_dev newBufferWithLength:sz
                                  options:MTLResourceStorageModeShared];
}

static inline bm_pgm_buf pvs_buf(id<MTLBuffer> b)
{
    return (bm_pgm_buf){(__bridge void *)b, 0u};
}

static inline bm_pgm_buf pvs_null(void) { return (bm_pgm_buf){NULL, 0u}; }

static float pvs_max_diff(const float *a, const float *b, size_t n)
{
    float mx = 0.0f;
    for (size_t i = 0u; i < n; i++) {
        if (!isfinite(a[i]) || !isfinite(b[i])) return INFINITY;
        float d = fabsf(a[i] - b[i]);
        if (d > mx) mx = d;
    }
    return mx;
}

static inline float pvs_digamma_f(float x)
{
    float acc = 0.0f;
    while (x < 8.0f) {
        acc -= 1.0f / x;
        x += 1.0f;
    }
    float r = 1.0f / x, r2 = r * r;
    return acc + logf(x) - 0.5f * r -
           r2 * ((1.0f / 12.0f) -
                 r2 * ((1.0f / 120.0f) -
                       r2 * ((1.0f / 252.0f) -
                             r2 * ((1.0f / 240.0f) - r2 * (1.0f / 132.0f)))));
}

static inline float pvs_lgamma_f(float x)
{
    float prod = 1.0f, acc = 0.0f;
    while (x < 8.0f) {
        prod *= x;
        if (prod > 1e20f || prod < 1e-20f) {
            acc -= logf(prod);
            prod = 1.0f;
        }
        x += 1.0f;
    }
    acc -= logf(prod);
    float r = 1.0f / x, r2 = r * r;
    return acc + (x - 0.5f) * logf(x) - x + (float)PVS_HALF_LOG_2PI +
           r * ((1.0f / 12.0f) -
                r2 * ((1.0f / 360.0f) -
                      r2 * ((1.0f / 1260.0f) - r2 * (1.0f / 1680.0f))));
}

static bm_status pvs_wait_mps_cb(MPSCommandBuffer *mcb)
{
    const uint64_t sig = ++g_pvs_sig;
    [mcb encodeSignalEvent:g_pvs_ev value:sig];
    [mcb commit];
    const uint64_t t0 = bm_cpu_now_ns();
    while (g_pvs_ev.signaledValue < sig) {
        if (bm_cpu_now_ns() - t0 > PVS_SPIN_TIMEOUT_NS) {
            [mcb waitUntilCompleted];
            break;
        }
        __asm__ volatile("yield");
    }
    return mcb.status == MTLCommandBufferStatusError ? BM_ERR_GPU : BM_OK;
}

// ---------------------------------------------------------------------------
// MPSGraph Bundle Helpers (exL1 / exL0 / L1 / L0 + shared-event spin-wait)
// ---------------------------------------------------------------------------

typedef struct pvs_mps_bundle {
    MPSGraph *g;
    NSArray<MPSGraphTensor *> *feed_order;
    NSArray<MPSGraphTensor *> *target_order;
    MPSGraphExecutionDescriptor *ed_l1;
    MPSGraphExecutionDescriptor *ed_l0;
    MPSGraphExecutable *ex_l1;
    MPSGraphExecutable *ex_l0;
} pvs_mps_bundle;

typedef struct pvs_mps_args {
    NSDictionary<MPSGraphTensor *, MPSGraphTensorData *> *feeds;
    NSDictionary<MPSGraphTensor *, MPSGraphTensorData *> *results;
    NSArray<MPSGraphTensorData *> *ex_l1_in;
    NSArray<MPSGraphTensorData *> *ex_l1_out;
    NSArray<MPSGraphTensorData *> *ex_l0_in;
    NSArray<MPSGraphTensorData *> *ex_l0_out;
} pvs_mps_args;

static void pvs_mps_bundle_clear(pvs_mps_bundle *b)
{
    b->g = nil;
    b->feed_order = nil;
    b->target_order = nil;
    b->ed_l1 = nil;
    b->ed_l0 = nil;
    b->ex_l1 = nil;
    b->ex_l0 = nil;
}

static void pvs_mps_args_clear(pvs_mps_args *a)
{
    a->feeds = nil;
    a->results = nil;
    a->ex_l1_in = nil;
    a->ex_l1_out = nil;
    a->ex_l0_in = nil;
    a->ex_l0_out = nil;
}

static int pvs_bundle_compile(pvs_mps_bundle *b, MPSGraph *g,
                              NSArray<MPSGraphTensor *> *feeds,
                              NSArray<MPSGraphShapedType *> *feed_types,
                              NSArray<MPSGraphTensor *> *targets)
{
    pvs_mps_bundle_clear(b);
    b->g = g;
    b->feed_order = feeds;
    b->target_order = targets;
    MPSGraphCompilationDescriptor *cd1 =
        [[MPSGraphCompilationDescriptor alloc] init];
    cd1.optimizationLevel = MPSGraphOptimizationLevel1;
    MPSGraphCompilationDescriptor *cd0 =
        [[MPSGraphCompilationDescriptor alloc] init];
    cd0.optimizationLevel = MPSGraphOptimizationLevel0;
    b->ed_l1 = [[MPSGraphExecutionDescriptor alloc] init];
    b->ed_l1.compilationDescriptor = cd1;
    b->ed_l0 = [[MPSGraphExecutionDescriptor alloc] init];
    b->ed_l0.compilationDescriptor = cd0;
    NSMutableDictionary<MPSGraphTensor *, MPSGraphShapedType *> *fdict =
        [NSMutableDictionary dictionaryWithCapacity:feeds.count];
    for (NSUInteger i = 0u; i < feeds.count; i++) fdict[feeds[i]] = feed_types[i];
    MPSGraphDevice *mdev = [MPSGraphDevice deviceWithMTLDevice:g_pvs_dev];
    @try {
        b->ex_l1 = [g compileWithDevice:mdev
                                  feeds:fdict
                          targetTensors:targets
                       targetOperations:nil
                  compilationDescriptor:cd1];
        b->ex_l0 = [g compileWithDevice:mdev
                                  feeds:fdict
                          targetTensors:targets
                       targetOperations:nil
                  compilationDescriptor:cd0];
    } @catch (NSException *ex) {
        (void)ex;
        pvs_mps_bundle_clear(b);
        return 0;
    }
    return 1;
}

static int pvs_args_build(const pvs_mps_bundle *b,
                          NSArray<MPSGraphTensorData *> *in_data,
                          NSArray<MPSGraphTensorData *> *out_data,
                          pvs_mps_args *a)
{
    pvs_mps_args_clear(a);
    NSMutableDictionary<MPSGraphTensor *, MPSGraphTensorData *> *fd =
        [NSMutableDictionary dictionaryWithCapacity:b->feed_order.count];
    for (NSUInteger i = 0u; i < b->feed_order.count; i++) {
        fd[b->feed_order[i]] = in_data[i];
    }
    NSMutableDictionary<MPSGraphTensor *, MPSGraphTensorData *> *rd =
        [NSMutableDictionary dictionaryWithCapacity:b->target_order.count];
    for (NSUInteger i = 0u; i < b->target_order.count; i++) {
        rd[b->target_order[i]] = out_data[i];
    }
    a->feeds = fd;
    a->results = rd;
    if (b->ex_l1 != nil) {
        NSMutableArray<MPSGraphTensorData *> *ei =
            [NSMutableArray arrayWithCapacity:b->ex_l1.feedTensors.count];
        for (MPSGraphTensor *t in b->ex_l1.feedTensors) [ei addObject:fd[t]];
        NSMutableArray<MPSGraphTensorData *> *eo =
            [NSMutableArray arrayWithCapacity:b->ex_l1.targetTensors.count];
        for (MPSGraphTensor *t in b->ex_l1.targetTensors) [eo addObject:rd[t]];
        a->ex_l1_in = ei;
        a->ex_l1_out = eo;
    }
    if (b->ex_l0 != nil) {
        NSMutableArray<MPSGraphTensorData *> *ei =
            [NSMutableArray arrayWithCapacity:b->ex_l0.feedTensors.count];
        for (MPSGraphTensor *t in b->ex_l0.feedTensors) [ei addObject:fd[t]];
        NSMutableArray<MPSGraphTensorData *> *eo =
            [NSMutableArray arrayWithCapacity:b->ex_l0.targetTensors.count];
        for (MPSGraphTensor *t in b->ex_l0.targetTensors) [eo addObject:rd[t]];
        a->ex_l0_in = ei;
        a->ex_l0_out = eo;
    }
    return 1;
}

static bm_status pvs_run_mps(const pvs_mps_bundle *b, const pvs_mps_args *a,
                             pvs_cand c)
{
    @autoreleasepool {
        MPSCommandBuffer *mcb =
            [MPSCommandBuffer commandBufferFromCommandQueue:g_pvs_q];
        if (mcb == nil) return BM_ERR_METAL;
        @try {
            if (c == PC_MPSG_EXL1 && b->ex_l1 != nil) {
                [b->ex_l1 encodeToCommandBuffer:mcb
                                    inputsArray:a->ex_l1_in
                                   resultsArray:a->ex_l1_out
                            executionDescriptor:nil];
            } else if (c == PC_MPSG_EXL0 && b->ex_l0 != nil) {
                [b->ex_l0 encodeToCommandBuffer:mcb
                                    inputsArray:a->ex_l0_in
                                   resultsArray:a->ex_l0_out
                            executionDescriptor:nil];
            } else if (c == PC_MPSG_L1) {
                [b->g encodeToCommandBuffer:mcb
                                      feeds:a->feeds
                           targetOperations:nil
                          resultsDictionary:a->results
                        executionDescriptor:b->ed_l1];
            } else if (c == PC_MPSG_L0) {
                [b->g encodeToCommandBuffer:mcb
                                      feeds:a->feeds
                           targetOperations:nil
                          resultsDictionary:a->results
                        executionDescriptor:b->ed_l0];
            } else {
                return BM_ERR_UNSUPPORTED;
            }
        } @catch (NSException *ex) {
            (void)ex;
            return BM_ERR_METAL;
        }
        return pvs_wait_mps_cb(mcb);
    }
}

// ---------------------------------------------------------------------------
// Unified Case State Struct
// ---------------------------------------------------------------------------

typedef struct pvs_state {
    pvs_kind kind;
    pvs_cand best_cand;
    bm_gpu_pgm *ctx;

    uint32_t B, N, E, K, P, V, L, M, nnz;
    uint32_t rows, cols;
    uint32_t max_iters;
    float fparam; // damping / default_rho / lambda / smoothing
    float tol;

    // Parameters
    bm_pgm_tree_params tree_p;
    bm_pgm_lbp_params lbp_p;
    bm_pgm_trw_params trw_p;
    bm_pgm_glasso_params glasso_p;
    bm_pgm_cavi_params cavi_p;
    bm_pgm_chow_liu_params cl_p;

    // Shared inputs (ours & base read identical read-only inputs)
    id<MTLBuffer> in0, in1, in2, in3, in4, in5;
    // Ours outputs
    id<MTLBuffer> o0, o1, o2, o3, o4;
    // Base outputs
    id<MTLBuffer> b0, b1, b2, b3, b4;
    // CPU reference outputs
    float *ref0, *ref1;
    uint32_t *ref_u;

    // Pre-allocated zero-malloc per-thread scratch for 10-core GCD / Accelerate
    void *ws_base;
    size_t ws_stride;
    // Pre-computed topology helpers for base (tree BFS, CSR edge_u/v, coloring, log_beta_T)
    uint32_t *topo0, *topo1, *topo2, *topo3, *topo4, *topo5;
    uint32_t aux_n0, aux_n1;
    float *aux_f;

    // Optional MPSGraph bundle & tensor data
    int has_mps;
    pvs_mps_bundle mps_b;
    pvs_mps_args mps_a;
    id<MTLBuffer> mps_in_extra;
    id<MTLBuffer> mps_in_extra2;
} pvs_state;

static void pvs_release(void *raw)
{
    pvs_state *s = (pvs_state *)raw;
    if (s == NULL) return;
    bm_gpu_pgm_free(s->ctx);
    pvs_mps_args_clear(&s->mps_a);
    pvs_mps_bundle_clear(&s->mps_b);
    s->in0 = nil; s->in1 = nil; s->in2 = nil;
    s->in3 = nil; s->in4 = nil; s->in5 = nil;
    s->o0 = nil; s->o1 = nil; s->o2 = nil; s->o3 = nil; s->o4 = nil;
    s->b0 = nil; s->b1 = nil; s->b2 = nil; s->b3 = nil; s->b4 = nil;
    s->mps_in_extra = nil;
    s->mps_in_extra2 = nil;
    free(s->ref0);
    free(s->ref1);
    free(s->ref_u);
    free(s->ws_base);
    free(s->topo0);
    free(s->topo1);
    free(s->topo2);
    free(s->topo3);
    free(s->topo4);
    free(s->topo5);
    free(s->aux_f);
    free(s);
}

// ---------------------------------------------------------------------------
// Base Implementations: Pillars 1, 2, 3
// ---------------------------------------------------------------------------

static bm_status base_tree_cpu(pvs_state *s, int use_vforce)
{
    const uint32_t B = s->B, N = s->N, K = s->K, KK = K * K;
    const uint32_t *par = (const uint32_t *)s->in0.contents;
    const float *unary = (const float *)s->in1.contents;
    const float *pairwise = (const float *)s->in2.contents;
    const uint32_t *order = s->topo0;
    const uint32_t *ch_ptr = s->topo1;
    const uint32_t *ch_ids = s->topo2;
    float *nm_out = (float *)s->b0.contents;
    float *lz_out = (float *)s->b2.contents;
    uint32_t *ms_out = (uint32_t *)s->b3.contents;
    float *me_out = (float *)s->b4.contents;

    dispatch_apply(PVS_CPU_THREADS,
                   dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
                   ^(size_t tid) {
        uint32_t b0 = (uint32_t)(((uint64_t)B * tid) / PVS_CPU_THREADS);
        uint32_t b1 = (uint32_t)(((uint64_t)B * (tid + 1u)) / PVS_CPU_THREADS);
        if (b0 >= b1) return;
        float *ws = (float *)((uint8_t *)s->ws_base + tid * s->ws_stride);
        float *h_sum = ws;
        float *m_up = h_sum + (size_t)N * K;
        float *log_b = m_up + (size_t)N * K;
        float *h_max = log_b + (size_t)N * K;
        float *m_max = h_max + (size_t)N * K;
        float *tmp0 = m_max + (size_t)N * K;
        float *tmp1 = tmp0 + K;
        uint32_t *bp = (uint32_t *)(tmp1 + K);
        int ki = (int)K;

        for (uint32_t b = b0; b < b1; b++) {
            const float *ub = unary + (size_t)b * N * K;
            const float *pwb = pairwise + (size_t)b * N * KK;
            for (uint32_t idx = N; idx > 0u; idx--) {
                uint32_t u = order[idx - 1u];
                const float *th = ub + (size_t)u * K;
                float *hs = h_sum + (size_t)u * K;
                float *hm = h_max + (size_t)u * K;
                memcpy(hs, th, K * sizeof(float));
                memcpy(hm, th, K * sizeof(float));
                for (uint32_t ci = ch_ptr[u]; ci < ch_ptr[u + 1u]; ci++) {
                    uint32_t ch = ch_ids[ci];
                    for (uint32_t k = 0u; k < K; k++) {
                        hs[k] += m_up[ch * K + k];
                        hm[k] += m_max[ch * K + k];
                    }
                }
                if (u != 0u) {
                    const float *psi = pwb + (size_t)u * KK;
                    for (uint32_t a = 0u; a < K; a++) {
                        const float *row = psi + (size_t)a * K;
                        float mx = row[0] + hs[0], bmx = row[0] + hm[0];
                        uint32_t arg = 0u;
                        for (uint32_t c = 0u; c < K; c++) {
                            float v = row[c] + hs[c];
                            tmp0[c] = v;
                            if (v > mx) mx = v;
                            float vm = row[c] + hm[c];
                            if (vm > bmx) { bmx = vm; arg = c; }
                        }
                        for (uint32_t c = 0u; c < K; c++) tmp0[c] -= mx;
                        if (use_vforce) vvexpf(tmp1, tmp0, &ki);
                        else {
                            for (uint32_t c = 0u; c < K; c++) tmp1[c] = expf(tmp0[c]);
                        }
                        float es = 0.0f;
                        for (uint32_t c = 0u; c < K; c++) es += tmp1[c];
                        m_up[u * K + a] = mx + logf(es);
                        m_max[u * K + a] = bmx;
                        bp[u * K + a] = arg;
                    }
                }
            }
            // Downward sum-product
            float rmx = h_sum[0];
            for (uint32_t a = 1u; a < K; a++) if (h_sum[a] > rmx) rmx = h_sum[a];
            for (uint32_t a = 0u; a < K; a++) tmp0[a] = h_sum[a] - rmx;
            if (use_vforce) vvexpf(tmp1, tmp0, &ki);
            else for (uint32_t a = 0u; a < K; a++) tmp1[a] = expf(tmp0[a]);
            float res = 0.0f;
            for (uint32_t a = 0u; a < K; a++) res += tmp1[a];
            float lz = rmx + logf(res);
            lz_out[b] = lz;
            float *nmb = nm_out + (size_t)b * N * K;
            for (uint32_t a = 0u; a < K; a++) {
                log_b[a] = h_sum[a] - lz;
                nmb[a] = tmp1[a] / res;
            }
            for (uint32_t idx = 1u; idx < N; idx++) {
                uint32_t u = order[idx], p = par[u];
                const float *psi = pwb + (size_t)u * KK;
                for (uint32_t a = 0u; a < K; a++) {
                    tmp0[a] = log_b[p * K + a] - m_up[u * K + a];
                }
                for (uint32_t c = 0u; c < K; c++) {
                    float mx = tmp0[0] + psi[c];
                    for (uint32_t a = 1u; a < K; a++) {
                        float v = tmp0[a] + psi[a * K + c];
                        if (v > mx) mx = v;
                    }
                    float es = 0.0f;
                    for (uint32_t a = 0u; a < K; a++) {
                        es += expf(tmp0[a] + psi[a * K + c] - mx);
                    }
                    log_b[u * K + c] = h_sum[u * K + c] + mx + logf(es);
                }
                float bmx = log_b[u * K];
                for (uint32_t c = 1u; c < K; c++) {
                    if (log_b[u * K + c] > bmx) bmx = log_b[u * K + c];
                }
                for (uint32_t c = 0u; c < K; c++) tmp0[c] = log_b[u * K + c] - bmx;
                if (use_vforce) vvexpf(tmp1, tmp0, &ki);
                else for (uint32_t c = 0u; c < K; c++) tmp1[c] = expf(tmp0[c]);
                float bes = 0.0f;
                for (uint32_t c = 0u; c < K; c++) bes += tmp1[c];
                float ln = bmx + logf(bes);
                for (uint32_t c = 0u; c < K; c++) {
                    log_b[u * K + c] -= ln;
                    nmb[u * K + c] = tmp1[c] / bes;
                }
            }
            // Max backtracking
            uint32_t best = 0u;
            float bv = h_max[0];
            for (uint32_t a = 1u; a < K; a++) if (h_max[a] > bv) { bv = h_max[a]; best = a; }
            uint32_t *msb = ms_out + (size_t)b * N;
            msb[0] = best;
            float me = ub[best];
            for (uint32_t idx = 1u; idx < N; idx++) {
                uint32_t u = order[idx], p = par[u];
                uint32_t xu = bp[u * K + msb[p]];
                msb[u] = xu;
                me += ub[u * K + xu] + pwb[u * KK + msb[p] * K + xu];
            }
            me_out[b] = me;
        }
    });
    return BM_OK;
}

static bm_status base_lbp_cpu(pvs_state *s, int use_vforce)
{
    const uint32_t B = s->B, N = s->N, E = s->E, K = s->K, KK = K * K;
    const uint32_t *rp = (const uint32_t *)s->in0.contents;
    const uint32_t *ci = (const uint32_t *)s->in1.contents;
    const uint32_t *ri = (const uint32_t *)s->in2.contents;
    const uint32_t *eid = (const uint32_t *)s->in3.contents;
    const float *unary = (const float *)s->in4.contents;
    const float *pairwise = (const float *)s->in5.contents;
    float *nb_out = (float *)s->b0.contents;
    const float damp = s->fparam, omd = 1.0f - damp, tol = s->tol;
    const float init_m = -logf((float)K);

    dispatch_apply(PVS_CPU_THREADS,
                   dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
                   ^(size_t tid) {
        uint32_t b0 = (uint32_t)(((uint64_t)B * tid) / PVS_CPU_THREADS);
        uint32_t b1 = (uint32_t)(((uint64_t)B * (tid + 1u)) / PVS_CPU_THREADS);
        if (b0 >= b1) return;
        float *ws = (float *)((uint8_t *)s->ws_base + tid * s->ws_stride);
        float *mc = ws;
        float *mn = mc + (size_t)2u * E * K;
        float *su = mn + (size_t)2u * E * K;
        float *q = su + K;
        float *mnew = q + K;
        float *tmp = mnew + K;
        int ki = (int)K;

        for (uint32_t b = b0; b < b1; b++) {
            const float *ub = unary + (size_t)b * N * K;
            const float *pwb = pairwise + (size_t)b * E * KK;
            for (size_t i = 0u; i < (size_t)2u * E * K; i++) mc[i] = init_m;
            for (uint32_t it = 0u; it < s->max_iters; it++) {
                float md = 0.0f;
                for (uint32_t u = 0u; u < N; u++) {
                    uint32_t h0 = rp[u], h1 = rp[u + 1u];
                    memcpy(su, ub + (size_t)u * K, K * sizeof(float));
                    for (uint32_t h = h0; h < h1; h++) {
                        const float *mi = mc + (size_t)ri[h] * K;
                        for (uint32_t k = 0u; k < K; k++) su[k] += mi[k];
                    }
                    for (uint32_t h = h0; h < h1; h++) {
                        uint32_t v = ci[h], e = eid[h];
                        const float *mi = mc + (size_t)ri[h] * K;
                        for (uint32_t a = 0u; a < K; a++) q[a] = su[a] - mi[a];
                        const float *psi = pwb + (size_t)e * KK;
                        for (uint32_t d = 0u; d < K; d++) {
                            float mx = -FLT_MAX;
                            for (uint32_t a = 0u; a < K; a++) {
                                float val = q[a] + (u < v ? psi[a * K + d] : psi[d * K + a]);
                                tmp[a] = val;
                                if (val > mx) mx = val;
                            }
                            for (uint32_t a = 0u; a < K; a++) tmp[a] -= mx;
                            if (use_vforce) vvexpf(tmp, tmp, &ki);
                            else for (uint32_t a = 0u; a < K; a++) tmp[a] = expf(tmp[a]);
                            float es = 0.0f;
                            for (uint32_t a = 0u; a < K; a++) es += tmp[a];
                            mnew[d] = mx + logf(es);
                        }
                        float mx = mnew[0];
                        for (uint32_t d = 1u; d < K; d++) if (mnew[d] > mx) mx = mnew[d];
                        for (uint32_t d = 0u; d < K; d++) tmp[d] = mnew[d] - mx;
                        if (use_vforce) vvexpf(tmp, tmp, &ki);
                        else for (uint32_t d = 0u; d < K; d++) tmp[d] = expf(tmp[d]);
                        float es = 0.0f;
                        for (uint32_t d = 0u; d < K; d++) es += tmp[d];
                        float ln1 = mx + logf(es);
                        float *mdst = mn + (size_t)h * K;
                        const float *mold = mc + (size_t)h * K;
                        float mx2 = -FLT_MAX;
                        for (uint32_t d = 0u; d < K; d++) {
                            float dm = omd * (mnew[d] - ln1) + damp * mold[d];
                            mdst[d] = dm;
                            if (dm > mx2) mx2 = dm;
                        }
                        for (uint32_t d = 0u; d < K; d++) tmp[d] = mdst[d] - mx2;
                        if (use_vforce) vvexpf(tmp, tmp, &ki);
                        else for (uint32_t d = 0u; d < K; d++) tmp[d] = expf(tmp[d]);
                        float es2 = 0.0f;
                        for (uint32_t d = 0u; d < K; d++) es2 += tmp[d];
                        float ln2 = mx2 + logf(es2);
                        for (uint32_t d = 0u; d < K; d++) {
                            mdst[d] -= ln2;
                            float df = fabsf(mdst[d] - mold[d]);
                            if (df > md) md = df;
                        }
                    }
                }
                float *sw = mc; mc = mn; mn = sw;
                if (md < tol) break;
            }
            float *nbb = nb_out + (size_t)b * N * K;
            for (uint32_t u = 0u; u < N; u++) {
                memcpy(su, ub + (size_t)u * K, K * sizeof(float));
                for (uint32_t h = rp[u]; h < rp[u + 1u]; h++) {
                    const float *mi = mc + (size_t)ri[h] * K;
                    for (uint32_t k = 0u; k < K; k++) su[k] += mi[k];
                }
                float mx = su[0];
                for (uint32_t k = 1u; k < K; k++) if (su[k] > mx) mx = su[k];
                for (uint32_t k = 0u; k < K; k++) tmp[k] = su[k] - mx;
                if (use_vforce) vvexpf(tmp, tmp, &ki);
                else for (uint32_t k = 0u; k < K; k++) tmp[k] = expf(tmp[k]);
                float es = 0.0f;
                for (uint32_t k = 0u; k < K; k++) es += tmp[k];
                for (uint32_t k = 0u; k < K; k++) nbb[u * K + k] = tmp[k] / es;
            }
        }
    });
    return BM_OK;
}

static bm_status base_trw_cpu(pvs_state *s)
{
    const uint32_t B = s->B, N = s->N, E = s->E, K = s->K, KK = K * K;
    const uint32_t *rp = (const uint32_t *)s->in0.contents;
    const uint32_t *ci = (const uint32_t *)s->in1.contents;
    const uint32_t *eid = (const uint32_t *)s->in3.contents;
    const float *unary = (const float *)s->in4.contents;
    const float *pairwise = (const float *)s->in5.contents;
    const uint32_t *eu = s->topo0, *ev = s->topo1;
    const uint32_t *ec_ptr = s->topo2, *ec_ed = s->topo3;
    const uint32_t *vc_ptr = s->topo4, *vc_nd = s->topo5;
    const uint32_t n_ec = s->aux_n0, n_vc = s->aux_n1;
    uint32_t *ms_out = (uint32_t *)s->b0.contents;
    float *db_out = (float *)s->b1.contents;
    float *ps_out = (float *)s->b2.contents;
    const float def_rho = s->fparam, tol = s->tol;

    dispatch_apply(PVS_CPU_THREADS,
                   dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
                   ^(size_t tid) {
        uint32_t b0 = (uint32_t)(((uint64_t)B * tid) / PVS_CPU_THREADS);
        uint32_t b1 = (uint32_t)(((uint64_t)B * (tid + 1u)) / PVS_CPU_THREADS);
        if (b0 >= b1) return;
        float *ws = (float *)((uint8_t *)s->ws_base + tid * s->ws_stride);
        float *tb = ws;
        float *du = tb + (size_t)N * K;
        float *dv = du + (size_t)E * K;
        float *qu = dv + (size_t)E * K;
        float *qv = qu + K;
        float *mu = qv + K;
        float *mv = mu + K;

        for (uint32_t b = b0; b < b1; b++) {
            const float *ub = unary + (size_t)b * N * K;
            const float *pwb = pairwise + (size_t)b * E * KK;
            memcpy(tb, ub, (size_t)N * K * sizeof(float));
            memset(du, 0, (size_t)2u * E * K * sizeof(float));

            double prev_d = 0.0;
            for (uint32_t i = 0u; i < N; i++) {
                float mx = tb[i * K];
                for (uint32_t a = 1u; a < K; a++) if (tb[i * K + a] > mx) mx = tb[i * K + a];
                prev_d += (double)mx;
            }
            for (uint32_t e = 0u; e < E; e++) {
                float mx = -FLT_MAX;
                const float *psi = pwb + (size_t)e * KK;
                for (uint32_t j = 0u; j < KK; j++) if (psi[j] > mx) mx = psi[j];
                prev_d += (double)mx;
            }

            for (uint32_t it = 0u; it < s->max_iters; it++) {
                for (uint32_t pass = 0u; pass < 2u; pass++) {
                    float alpha = (pass == 0u) ? (1.0f - 0.5f * def_rho) : (0.5f * def_rho);
                    float oma = 1.0f - alpha;
                    for (uint32_t c_idx = 0u; c_idx < n_ec; c_idx++) {
                        uint32_t col = (pass == 0u) ? c_idx : (n_ec - 1u - c_idx);
                        for (uint32_t ei = ec_ptr[col]; ei < ec_ptr[col + 1u]; ei++) {
                            uint32_t e = ec_ed[ei], u = eu[e], v = ev[e];
                            float *tbu = tb + (size_t)u * K, *tbv = tb + (size_t)v * K;
                            float *due = du + (size_t)e * K, *dve = dv + (size_t)e * K;
                            const float *psi = pwb + (size_t)e * KK;
                            for (uint32_t a = 0u; a < K; a++) { qu[a] = tbu[a] - due[a]; mu[a] = -FLT_MAX; }
                            for (uint32_t d = 0u; d < K; d++) { qv[d] = tbv[d] - dve[d]; mv[d] = -FLT_MAX; }
                            for (uint32_t a = 0u; a < K; a++) {
                                float qua = qu[a], bu = -FLT_MAX;
                                const float *row = psi + (size_t)a * K;
                                for (uint32_t d = 0u; d < K; d++) {
                                    float r = row[d];
                                    if (qv[d] + r > bu) bu = qv[d] + r;
                                    if (qua + r > mv[d]) mv[d] = qua + r;
                                }
                                mu[a] = bu;
                            }
                            for (uint32_t a = 0u; a < K; a++) {
                                float nd = -oma * qu[a] + alpha * mu[a];
                                due[a] = nd; tbu[a] = qu[a] + nd;
                            }
                            for (uint32_t d = 0u; d < K; d++) {
                                float nd = -alpha * qv[d] + oma * mv[d];
                                dve[d] = nd; tbv[d] = qv[d] + nd;
                            }
                        }
                    }
                }
                double cur_d = 0.0;
                for (uint32_t i = 0u; i < N; i++) {
                    float mx = tb[i * K];
                    for (uint32_t a = 1u; a < K; a++) if (tb[i * K + a] > mx) mx = tb[i * K + a];
                    cur_d += (double)mx;
                }
                for (uint32_t e = 0u; e < E; e++) {
                    const float *psi = pwb + (size_t)e * KK;
                    const float *due = du + (size_t)e * K, *dve = dv + (size_t)e * K;
                    float mx = -FLT_MAX;
                    for (uint32_t a = 0u; a < K; a++) {
                        for (uint32_t d = 0u; d < K; d++) {
                            float val = psi[a * K + d] - due[a] - dve[d];
                            if (val > mx) mx = val;
                        }
                    }
                    cur_d += (double)mx;
                }
                double drop = prev_d - cur_d;
                prev_d = cur_d;
                if (it >= 2u && drop >= -1e-6 && drop < (double)tol) break;
            }
            uint32_t *ms = ms_out + (size_t)b * N;
            for (uint32_t i = 0u; i < N; i++) {
                uint32_t best = 0u; float bv = tb[i * K];
                for (uint32_t a = 1u; a < K; a++) if (tb[i * K + a] > bv) { bv = tb[i * K + a]; best = a; }
                ms[i] = best;
            }
            for (uint32_t sw = 0u; sw < 4u; sw++) {
                int chg = 0;
                for (uint32_t vc = 0u; vc < n_vc; vc++) {
                    for (uint32_t ni = vc_ptr[vc]; ni < vc_ptr[vc + 1u]; ni++) {
                        uint32_t u = vc_nd[ni];
                        uint32_t best = 0u; float bs = -FLT_MAX;
                        for (uint32_t a = 0u; a < K; a++) {
                            float sc = ub[u * K + a];
                            for (uint32_t h = rp[u]; h < rp[u + 1u]; h++) {
                                uint32_t v = ci[h], e = eid[h], xv = ms[v];
                                const float *psi = pwb + (size_t)e * KK;
                                sc += (u < v) ? psi[a * K + xv] : psi[xv * K + a];
                            }
                            if (sc > bs) { bs = sc; best = a; }
                        }
                        if (best != ms[u]) { ms[u] = best; chg = 1; }
                    }
                }
                if (!chg) break;
            }
            double psc = 0.0;
            for (uint32_t i = 0u; i < N; i++) psc += (double)ub[i * K + ms[i]];
            for (uint32_t e = 0u; e < E; e++) {
                psc += (double)pwb[e * KK + ms[eu[e]] * K + ms[ev[e]]];
            }
            db_out[b] = (float)prev_d;
            ps_out[b] = (float)psc;
        }
    });
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Base Implementations: Pillars 4, 5, 6
// ---------------------------------------------------------------------------

static inline float pvs_soft_thresh(float x, float lam)
{
    if (x > lam) return x - lam;
    if (x < -lam) return x + lam;
    return 0.0f;
}

static bm_status base_glasso_cpu(pvs_state *s, int use_acc)
{
    const uint32_t B = s->B, P = s->P, PP = P * P;
    const float *S_all = (const float *)s->in0.contents;
    float *Th_all = (float *)s->b0.contents;
    float *W_all = (float *)s->b1.contents;
    const float lam = s->fparam, tol = s->tol;
    const float cd_tol = fminf(tol * 0.05f, 1e-7f);

    dispatch_apply(PVS_CPU_THREADS,
                   dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
                   ^(size_t tid) {
        uint32_t b0 = (uint32_t)(((uint64_t)B * tid) / PVS_CPU_THREADS);
        uint32_t b1 = (uint32_t)(((uint64_t)B * (tid + 1u)) / PVS_CPU_THREADS);
        if (b0 >= b1) return;
        float *ws = (float *)((uint8_t *)s->ws_base + tid * s->ws_stride);
        float *W = ws;
        float *Bmat = W + PP;
        float *Ltmp = Bmat + PP;
        float *r = Ltmp + PP;
        float *scol = r + P;
        float *wold = scol + P;

        for (uint32_t b = b0; b < b1; b++) {
            const float *Sb = S_all + (size_t)b * PP;
            float *Th = Th_all + (size_t)b * PP;
            float *Cov = W_all + (size_t)b * PP;
            memset(W, 0, PP * sizeof(float));
            memset(Bmat, 0, PP * sizeof(float));
            for (uint32_t i = 0u; i < P; i++) W[i * P + i] = Sb[i * P + i];

            for (uint32_t it = 0u; it < s->max_iters; it++) {
                float max_dw = 0.0f;
                for (uint32_t j = 0u; j < P; j++) {
                    float *bj = Bmat + (size_t)j * P;
                    bj[j] = 0.0f;
                    for (uint32_t k = 0u; k < P; k++) {
                        scol[k] = 0.5f * (Sb[k * P + j] + Sb[j * P + k]);
                        wold[k] = W[j * P + k];
                        r[k] = 0.0f;
                    }
                    for (uint32_t k = 0u; k < P; k++) {
                        if (k == j || bj[k] == 0.0f) continue;
                        if (use_acc) {
                            cblas_saxpy((int)P, bj[k], W + (size_t)k * P, 1, r, 1);
                        } else {
                            float bk = bj[k];
                            const float *Wk = W + (size_t)k * P;
                            for (uint32_t m = 0u; m < P; m++) r[m] += bk * Wk[m];
                        }
                    }
                    for (uint32_t cd = 0u; cd < 200u; cd++) {
                        float max_db = 0.0f;
                        for (uint32_t k = 0u; k < P; k++) {
                            if (k == j) continue;
                            float vkk = W[k * P + k], ob = bj[k];
                            float nb = pvs_soft_thresh(scol[k] - (r[k] - vkk * ob), lam) / vkk;
                            float delta = nb - ob;
                            if (delta != 0.0f) {
                                bj[k] = nb;
                                if (use_acc) {
                                    cblas_saxpy((int)P, delta, W + (size_t)k * P, 1, r, 1);
                                } else {
                                    const float *Wk = W + (size_t)k * P;
                                    for (uint32_t m = 0u; m < P; m++) r[m] += delta * Wk[m];
                                }
                                if (fabsf(delta) > max_db) max_db = fabsf(delta);
                            }
                        }
                        if (max_db < cd_tol) break;
                    }
                    for (uint32_t k = 0u; k < P; k++) {
                        if (k == j) continue;
                        W[j * P + k] = r[k];
                        W[k * P + j] = r[k];
                        float dw = fabsf(r[k] - wold[k]);
                        if (dw > max_dw) max_dw = dw;
                    }
                }
                if (max_dw < tol) break;
            }
            if (use_acc) {
                // Verify SPD with Accelerate $NEWLAPACK spotrf_
                memcpy(Ltmp, W, PP * sizeof(float));
                char uplo = 'L';
                __LAPACK_int n_lp = (__LAPACK_int)P, info_lp = 0;
                spotrf_(&uplo, &n_lp, Ltmp, &n_lp, &info_lp);
            }
            for (uint32_t j = 0u; j < P; j++) {
                const float *bj = Bmat + (size_t)j * P;
                float wb = use_acc ? cblas_sdot((int)P, W + (size_t)j * P, 1, bj, 1)
                                   : 0.0f;
                if (!use_acc) {
                    for (uint32_t k = 0u; k < P; k++) {
                        if (k != j) wb += W[j * P + k] * bj[k];
                    }
                }
                float th_jj = 1.0f / (W[j * P + j] - wb);
                Th[j * P + j] = th_jj;
                for (uint32_t i = 0u; i < P; i++) {
                    if (i != j) Th[i * P + j] = bj[i] == 0.0f ? 0.0f : (-th_jj * bj[i]);
                }
            }
            for (uint32_t i = 0u; i < P; i++) {
                for (uint32_t j = i + 1u; j < P; j++) {
                    float sym = 0.5f * (Th[i * P + j] + Th[j * P + i]);
                    Th[i * P + j] = sym;
                    Th[j * P + i] = sym;
                }
            }
            memcpy(Cov, W, PP * sizeof(float));
        }
    });
    return BM_OK;
}

static bm_status base_cavi_cpu(pvs_state *s, int use_vforce)
{
    const uint32_t B = s->B, V = s->V, K = s->K;
    const uint32_t *dp = (const uint32_t *)s->in0.contents;
    const uint32_t *wid = (const uint32_t *)s->in1.contents;
    const float *wc = (const float *)s->in2.contents;
    const float *alpha = (const float *)s->in3.contents;
    const float *beta = (const float *)s->in4.contents;
    float *gam_out = (float *)s->b0.contents;
    float *elbo_out = (float *)s->b1.contents;
    float *lbt = s->aux_f; // [V, K]
    const float tol = s->tol;

    // Precompute log_beta_T per call (fair end-to-end work matching ours)
    dispatch_apply(PVS_CPU_THREADS,
                   dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
                   ^(size_t tid) {
        uint32_t v0 = (uint32_t)(((uint64_t)V * tid) / PVS_CPU_THREADS);
        uint32_t v1 = (uint32_t)(((uint64_t)V * (tid + 1u)) / PVS_CPU_THREADS);
        for (uint32_t v = v0; v < v1; v++) {
            for (uint32_t k = 0u; k < K; k++) {
                lbt[(size_t)v * K + k] = logf(beta[(size_t)k * V + v]);
            }
        }
    });

    double asum = 0.0, slga = 0.0;
    for (uint32_t k = 0u; k < K; k++) {
        asum += (double)alpha[k];
        slga += (double)pvs_lgamma_f(alpha[k]);
    }
    const float aconst = pvs_lgamma_f((float)asum) - (float)slga;

    dispatch_apply(PVS_CPU_THREADS,
                   dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
                   ^(size_t tid) {
        uint32_t b0 = (uint32_t)(((uint64_t)B * tid) / PVS_CPU_THREADS);
        uint32_t b1 = (uint32_t)(((uint64_t)B * (tid + 1u)) / PVS_CPU_THREADS);
        if (b0 >= b1) return;
        float *ws = (float *)((uint8_t *)s->ws_base + tid * s->ws_stride);
        float *gam = ws;
        float *psi = gam + K;
        float *gacc = psi + K;
        float *tmp = gacc + K;
        int ki = (int)K;

        for (uint32_t d = b0; d < b1; d++) {
            uint32_t p0 = dp[d], p1 = dp[d + 1u];
            float nd = 0.0f;
            for (uint32_t n = p0; n < p1; n++) nd += wc[n];
            for (uint32_t k = 0u; k < K; k++) gam[k] = alpha[k] + nd / (float)K;
            float sum_c_lse = 0.0f;
            for (uint32_t it = 0u; it < s->max_iters; it++) {
                for (uint32_t k = 0u; k < K; k++) {
                    psi[k] = pvs_digamma_f(gam[k]);
                    gacc[k] = 0.0f;
                }
                sum_c_lse = 0.0f;
                for (uint32_t n = p0; n < p1; n++) {
                    const float *lb = lbt + (size_t)wid[n] * K;
                    float cnt = wc[n];
                    float mx = psi[0] + lb[0];
                    for (uint32_t k = 0u; k < K; k++) {
                        float u = psi[k] + lb[k];
                        tmp[k] = u;
                        if (u > mx) mx = u;
                    }
                    for (uint32_t k = 0u; k < K; k++) tmp[k] -= mx;
                    if (use_vforce) vvexpf(tmp, tmp, &ki);
                    else for (uint32_t k = 0u; k < K; k++) tmp[k] = expf(tmp[k]);
                    float es = 0.0f;
                    for (uint32_t k = 0u; k < K; k++) es += tmp[k];
                    sum_c_lse += cnt * (mx + logf(es));
                    float sc = cnt / es;
                    for (uint32_t k = 0u; k < K; k++) gacc[k] += sc * tmp[k];
                }
                float md = 0.0f;
                for (uint32_t k = 0u; k < K; k++) {
                    float ng = alpha[k] + gacc[k];
                    float dg = fabsf(ng - gam[k]);
                    if (dg > md) md = dg;
                    gam[k] = ng;
                }
                if (md < tol) break;
            }
            float gsum = 0.0f, slgg = 0.0f, dot = 0.0f;
            float *gd = gam_out + (size_t)d * K;
            for (uint32_t k = 0u; k < K; k++) {
                gd[k] = gam[k];
                gsum += gam[k];
                slgg += pvs_lgamma_f(gam[k]);
                dot += gacc[k] * psi[k];
            }
            elbo_out[d] = aconst - pvs_lgamma_f(gsum) + slgg + sum_c_lse - dot;
        }
    });
    return BM_OK;
}

static bm_status base_chow_liu_cpu(pvs_state *s, int use_vforce)
{
    const uint32_t B = s->B, M = s->M, N = s->N, K = s->K, KK = K * K;
    const uint32_t *data = (const uint32_t *)s->in0.contents;
    float *mi_all = (float *)s->b0.contents;
    uint32_t *par_all = (uint32_t *)s->b1.contents;
    float *tmi_all = (float *)s->b2.contents;
    const float inv_m = 1.0f / (float)M;

    dispatch_apply(PVS_CPU_THREADS,
                   dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
                   ^(size_t tid) {
        uint32_t b0 = (uint32_t)(((uint64_t)B * tid) / PVS_CPU_THREADS);
        uint32_t b1 = (uint32_t)(((uint64_t)B * (tid + 1u)) / PVS_CPU_THREADS);
        if (b0 >= b1) return;
        uint8_t *ws = (uint8_t *)s->ws_base + tid * s->ws_stride;
        uint32_t *cols_t = (uint32_t *)ws; // [N, M] transposed columns
        uint32_t *cnt = cols_t + (size_t)N * M;
        float *log_p = (float *)(cnt + (size_t)N * K);
        float *bw = log_p + (size_t)N * K;
        uint32_t *bp = (uint32_t *)(bw + N);
        uint8_t *in_t = (uint8_t *)(bp + N);

        for (uint32_t b = b0; b < b1; b++) {
            const uint32_t *db = data + (size_t)b * M * N;
            memset(cnt, 0, (size_t)N * K * sizeof(uint32_t));
            for (uint32_t m = 0u; m < M; m++) {
                const uint32_t *row = db + (size_t)m * N;
                for (uint32_t i = 0u; i < N; i++) {
                    uint32_t v = row[i];
                    cols_t[(size_t)i * M + m] = v;
                    cnt[(size_t)i * K + v]++;
                }
            }
            float *mib = mi_all + (size_t)b * N * N;
            for (uint32_t i = 0u; i < N; i++) {
                float hi = 0.0f;
                for (uint32_t a = 0u; a < K; a++) {
                    float pr = (float)cnt[i * K + a] * inv_m;
                    if (pr > 0.0f) {
                        float lp = logf(pr);
                        log_p[i * K + a] = lp;
                        hi -= pr * lp;
                    } else {
                        log_p[i * K + a] = 0.0f;
                    }
                }
                mib[i * N + i] = hi < 0.0f ? 0.0f : hi;
            }
            uint32_t hist[256];
            float pbuf[256], lbuf[256];
            int kki = (int)KK;
            for (uint32_t i = 0u; i < N; i++) {
                const uint32_t *ci_col = cols_t + (size_t)i * M;
                const float *lpi = log_p + (size_t)i * K;
                for (uint32_t j = i + 1u; j < N; j++) {
                    const uint32_t *cj_col = cols_t + (size_t)j * M;
                    const float *lpj = log_p + (size_t)j * K;
                    memset(hist, 0, KK * sizeof(uint32_t));
                    for (uint32_t m = 0u; m < M; m++) {
                        hist[ci_col[m] * K + cj_col[m]]++;
                    }
                    float mi = 0.0f;
                    if (use_vforce) {
                        for (uint32_t q = 0u; q < KK; q++) {
                            pbuf[q] = hist[q] > 0u ? ((float)hist[q] * inv_m) : 1.0f;
                        }
                        vvlogf(lbuf, pbuf, &kki);
                        for (uint32_t a = 0u; a < K; a++) {
                            for (uint32_t d = 0u; d < K; d++) {
                                uint32_t q = a * K + d;
                                if (hist[q] > 0u) {
                                    mi += pbuf[q] * (lbuf[q] - lpi[a] - lpj[d]);
                                }
                            }
                        }
                    } else {
                        for (uint32_t a = 0u; a < K; a++) {
                            for (uint32_t d = 0u; d < K; d++) {
                                uint32_t c = hist[a * K + d];
                                if (c > 0u) {
                                    float pr = (float)c * inv_m;
                                    mi += pr * (logf(pr) - lpi[a] - lpj[d]);
                                }
                            }
                        }
                    }
                    if (mi < 0.0f) mi = 0.0f;
                    mib[i * N + j] = mi;
                    mib[j * N + i] = mi;
                }
            }
            // Canonical Prim MST rooted at 0
            uint32_t *par = par_all + (size_t)b * N;
            memset(in_t, 0, N);
            in_t[0] = 1u;
            par[0] = BM_PGM_NO_PARENT;
            for (uint32_t v = 1u; v < N; v++) { bw[v] = mib[v]; bp[v] = 0u; }
            double tmi = 0.0;
            for (uint32_t step = 1u; step < N; step++) {
                uint32_t bu = 0u; float bv = -1.0f;
                for (uint32_t v = 1u; v < N; v++) {
                    if (in_t[v]) continue;
                    if (bu == 0u || bw[v] > bv) { bv = bw[v]; bu = v; }
                }
                in_t[bu] = 1u; par[bu] = bp[bu]; tmi += (double)bv;
                const float *ru = mib + (size_t)bu * N;
                for (uint32_t v = 1u; v < N; v++) {
                    if (in_t[v]) continue;
                    if (ru[v] > bw[v] || (ru[v] == bw[v] && bu < bp[v])) {
                        bw[v] = ru[v]; bp[v] = bu;
                    }
                }
            }
            tmi_all[b] = (float)tmi;
        }
    });
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Apple MPSGraph Baselines (Tree Exact, LBP, CAVI)
// ---------------------------------------------------------------------------

static int pvs_build_mps_tree(pvs_state *s)
{
    // Balanced binary tree level-by-level vectorized MPSGraph (sum-product + max-product)
    @autoreleasepool {
        const uint32_t B = s->B, N = s->N, K = s->K;
        // Count BFS levels for balanced binary tree parent[i] = (i - 1) / 2
        uint32_t lv_start[16], lv_end[16], n_lv = 0u;
        uint32_t cur = 0u, width = 1u;
        while (cur < N && n_lv < 16u) {
            lv_start[n_lv] = cur;
            uint32_t end = cur + width;
            if (end > N) end = N;
            lv_end[n_lv] = end;
            cur = end;
            width <<= 1;
            n_lv++;
        }

        MPSGraph *g = [[MPSGraph alloc] init];
        MPSGraphTensor *t_u = [g placeholderWithShape:@[@(B), @(N), @(K)]
                                             dataType:MPSDataTypeFloat32
                                                 name:@"u"];
        MPSGraphTensor *t_pw = [g placeholderWithShape:@[@(B), @(N), @(K), @(K)]
                                              dataType:MPSDataTypeFloat32
                                                  name:@"pw"];

        // Store per-level h_sum, m_up, h_max tensors
        NSMutableArray<MPSGraphTensor *> *h_sum_lv = [NSMutableArray arrayWithCapacity:n_lv];
        NSMutableArray<MPSGraphTensor *> *m_up_lv = [NSMutableArray arrayWithCapacity:n_lv];
        NSMutableArray<MPSGraphTensor *> *h_max_lv = [NSMutableArray arrayWithCapacity:n_lv];
        NSMutableArray<MPSGraphTensor *> *m_max_lv = [NSMutableArray arrayWithCapacity:n_lv];
        for (uint32_t lv = 0u; lv < n_lv; lv++) {
            [h_sum_lv addObject:(id)[NSNull null]];
            [m_up_lv addObject:(id)[NSNull null]];
            [h_max_lv addObject:(id)[NSNull null]];
            [m_max_lv addObject:(id)[NSNull null]];
        }

        // Upward pass: leaves -> root
        for (int lv = (int)n_lv - 1; lv >= 0; lv--) {
            uint32_t s0 = lv_start[lv], s1 = lv_end[lv], cnt = s1 - s0;
            MPSGraphTensor *hu = [g sliceTensor:t_u dimension:1 start:s0 length:cnt name:nil];
            MPSGraphTensor *hm = hu;
            if (lv + 1 < (int)n_lv) {
                uint32_t cs0 = lv_start[lv + 1], cs1 = lv_end[lv + 1], ccnt = cs1 - cs0;
                MPSGraphTensor *cm_s = m_up_lv[lv + 1];
                MPSGraphTensor *cm_m = m_max_lv[lv + 1];
                // Pair children into parents: child index j has parent floor((cs0 + j - 1)/2) - s0
                uint32_t full_pairs = ccnt / 2u;
                uint32_t rem = ccnt & 1u;
                if (full_pairs > 0u) {
                    MPSGraphTensor *p_s = [g sliceTensor:cm_s dimension:1 start:0 length:full_pairs * 2u name:nil];
                    p_s = [g reshapeTensor:p_s withShape:@[@(B), @(full_pairs), @2, @(K)] name:nil];
                    p_s = [g reductionSumWithTensor:p_s axis:2 name:nil];
                    p_s = [g reshapeTensor:p_s withShape:@[@(B), @(full_pairs), @(K)] name:nil];

                    MPSGraphTensor *p_m = [g sliceTensor:cm_m dimension:1 start:0 length:full_pairs * 2u name:nil];
                    p_m = [g reshapeTensor:p_m withShape:@[@(B), @(full_pairs), @2, @(K)] name:nil];
                    p_m = [g reductionSumWithTensor:p_m axis:2 name:nil];
                    p_m = [g reshapeTensor:p_m withShape:@[@(B), @(full_pairs), @(K)] name:nil];

                    if (rem > 0u) {
                        MPSGraphTensor *r_s = [g sliceTensor:cm_s dimension:1 start:full_pairs * 2u length:1 name:nil];
                        MPSGraphTensor *r_m = [g sliceTensor:cm_m dimension:1 start:full_pairs * 2u length:1 name:nil];
                        p_s = [g concatTensors:@[p_s, r_s] dimension:1 name:nil];
                        p_m = [g concatTensors:@[p_m, r_m] dimension:1 name:nil];
                    }
                    uint32_t p_with_ch = full_pairs + rem;
                    if (p_with_ch < cnt) {
                        MPSGraphTensor *z = [g constantWithScalar:0.0
                                                            shape:@[@(B), @(cnt - p_with_ch), @(K)]
                                                         dataType:MPSDataTypeFloat32];
                        p_s = [g concatTensors:@[p_s, z] dimension:1 name:nil];
                        p_m = [g concatTensors:@[p_m, z] dimension:1 name:nil];
                    }
                    hu = [g additionWithPrimaryTensor:hu secondaryTensor:p_s name:nil];
                    hm = [g additionWithPrimaryTensor:hm secondaryTensor:p_m name:nil];
                } else if (rem > 0u) {
                    MPSGraphTensor *p_s = cm_s, *p_m = cm_m;
                    if (cnt > 1u) {
                        MPSGraphTensor *z = [g constantWithScalar:0.0
                                                            shape:@[@(B), @(cnt - 1u), @(K)]
                                                         dataType:MPSDataTypeFloat32];
                        p_s = [g concatTensors:@[p_s, z] dimension:1 name:nil];
                        p_m = [g concatTensors:@[p_m, z] dimension:1 name:nil];
                    }
                    hu = [g additionWithPrimaryTensor:hu secondaryTensor:p_s name:nil];
                    hm = [g additionWithPrimaryTensor:hm secondaryTensor:p_m name:nil];
                }
            }
            h_sum_lv[lv] = hu;
            h_max_lv[lv] = hm;
            if (lv > 0) {
                MPSGraphTensor *psi = [g sliceTensor:t_pw dimension:1 start:s0 length:cnt name:nil];
                // sum-product message: lse_c(psi[b, i, a, c] + hu[b, i, 1, c])
                MPSGraphTensor *hu4 = [g reshapeTensor:hu withShape:@[@(B), @(cnt), @1, @(K)] name:nil];
                MPSGraphTensor *sum4 = [g additionWithPrimaryTensor:psi secondaryTensor:hu4 name:nil];
                MPSGraphTensor *mx = [g reductionMaximumWithTensor:sum4 axis:3 name:nil];
                MPSGraphTensor *ex = [g exponentWithTensor:[g subtractionWithPrimaryTensor:sum4 secondaryTensor:mx name:nil] name:nil];
                MPSGraphTensor *lse = [g additionWithPrimaryTensor:mx secondaryTensor:[g logarithmWithTensor:[g reductionSumWithTensor:ex axis:3 name:nil] name:nil] name:nil];
                m_up_lv[lv] = [g reshapeTensor:lse withShape:@[@(B), @(cnt), @(K)] name:nil];

                // max-product message
                MPSGraphTensor *hm4 = [g reshapeTensor:hm withShape:@[@(B), @(cnt), @1, @(K)] name:nil];
                MPSGraphTensor *mm = [g reductionMaximumWithTensor:[g additionWithPrimaryTensor:psi secondaryTensor:hm4 name:nil] axis:3 name:nil];
                m_max_lv[lv] = [g reshapeTensor:mm withShape:@[@(B), @(cnt), @(K)] name:nil];
            }
        }

        // Root log Z & MAP energy
        MPSGraphTensor *hr = h_sum_lv[0]; // [B, 1, K]
        MPSGraphTensor *rmx = [g reductionMaximumWithTensor:hr axis:2 name:nil];
        MPSGraphTensor *rex = [g exponentWithTensor:[g subtractionWithPrimaryTensor:hr secondaryTensor:rmx name:nil] name:nil];
        MPSGraphTensor *rlz = [g additionWithPrimaryTensor:rmx secondaryTensor:[g logarithmWithTensor:[g reductionSumWithTensor:rex axis:2 name:nil] name:nil] name:nil];
        MPSGraphTensor *t_lz = [g reshapeTensor:rlz withShape:@[@(B)] name:@"lz"];
        MPSGraphTensor *t_me = [g reshapeTensor:[g reductionMaximumWithTensor:h_max_lv[0] axis:2 name:nil] withShape:@[@(B)] name:@"me"];

        // Downward sum-product: root -> leaves
        NSMutableArray<MPSGraphTensor *> *logb_lv = [NSMutableArray arrayWithCapacity:n_lv];
        NSMutableArray<MPSGraphTensor *> *prob_lv = [NSMutableArray arrayWithCapacity:n_lv];
        MPSGraphTensor *lb_root = [g subtractionWithPrimaryTensor:hr secondaryTensor:rlz name:nil];
        [logb_lv addObject:lb_root];
        [prob_lv addObject:[g exponentWithTensor:lb_root name:nil]];

        for (uint32_t lv = 1u; lv < n_lv; lv++) {
            uint32_t s0 = lv_start[lv], s1 = lv_end[lv], cnt = s1 - s0;
            // Repeat parent log_b twice for left/right children and slice to cnt
            MPSGraphTensor *plb = logb_lv[lv - 1u]; // [B, pcnt, K]
            uint32_t pcnt = lv_end[lv - 1u] - lv_start[lv - 1u];
            MPSGraphTensor *rep = [g concatTensors:@[[g reshapeTensor:plb withShape:@[@(B), @(pcnt), @1, @(K)] name:nil],
                                                     [g reshapeTensor:plb withShape:@[@(B), @(pcnt), @1, @(K)] name:nil]]
                                         dimension:2 name:nil];
            rep = [g reshapeTensor:rep withShape:@[@(B), @(pcnt * 2u), @(K)] name:nil];
            if (cnt < pcnt * 2u) {
                rep = [g sliceTensor:rep dimension:1 start:0 length:cnt name:nil];
            }
            MPSGraphTensor *cav = [g subtractionWithPrimaryTensor:rep secondaryTensor:m_up_lv[lv] name:nil];
            MPSGraphTensor *cav4 = [g reshapeTensor:cav withShape:@[@(B), @(cnt), @(K), @1] name:nil];
            MPSGraphTensor *psi = [g sliceTensor:t_pw dimension:1 start:s0 length:cnt name:nil];
            MPSGraphTensor *sum4 = [g additionWithPrimaryTensor:cav4 secondaryTensor:psi name:nil];
            MPSGraphTensor *mx = [g reductionMaximumWithTensor:sum4 axis:2 name:nil];
            MPSGraphTensor *ex = [g exponentWithTensor:[g subtractionWithPrimaryTensor:sum4 secondaryTensor:mx name:nil] name:nil];
            MPSGraphTensor *md = [g additionWithPrimaryTensor:mx secondaryTensor:[g logarithmWithTensor:[g reductionSumWithTensor:ex axis:2 name:nil] name:nil] name:nil];
            md = [g reshapeTensor:md withShape:@[@(B), @(cnt), @(K)] name:nil];
            MPSGraphTensor *lb = [g additionWithPrimaryTensor:h_sum_lv[lv] secondaryTensor:md name:nil];
            MPSGraphTensor *bmx = [g reductionMaximumWithTensor:lb axis:2 name:nil];
            MPSGraphTensor *bex = [g exponentWithTensor:[g subtractionWithPrimaryTensor:lb secondaryTensor:bmx name:nil] name:nil];
            MPSGraphTensor *bln = [g additionWithPrimaryTensor:bmx secondaryTensor:[g logarithmWithTensor:[g reductionSumWithTensor:bex axis:2 name:nil] name:nil] name:nil];
            lb = [g subtractionWithPrimaryTensor:lb secondaryTensor:bln name:nil];
            [logb_lv addObject:lb];
            [prob_lv addObject:[g exponentWithTensor:lb name:nil]];
        }
        MPSGraphTensor *t_nm = [g concatTensors:prob_lv dimension:1 name:@"nm"];

        NSArray *feeds = @[t_u, t_pw];
        NSArray *ftypes = @[
            [[MPSGraphShapedType alloc] initWithShape:@[@(B), @(N), @(K)] dataType:MPSDataTypeFloat32],
            [[MPSGraphShapedType alloc] initWithShape:@[@(B), @(N), @(K), @(K)] dataType:MPSDataTypeFloat32],
        ];
        NSArray *targets = @[t_nm, t_lz, t_me];
        if (!pvs_bundle_compile(&s->mps_b, g, feeds, ftypes, targets)) return 0;

        MPSGraphTensorData *d_u = [[MPSGraphTensorData alloc] initWithMTLBuffer:s->in1 shape:@[@(B), @(N), @(K)] dataType:MPSDataTypeFloat32];
        MPSGraphTensorData *d_pw = [[MPSGraphTensorData alloc] initWithMTLBuffer:s->in2 shape:@[@(B), @(N), @(K), @(K)] dataType:MPSDataTypeFloat32];
        MPSGraphTensorData *d_nm = [[MPSGraphTensorData alloc] initWithMTLBuffer:s->b0 shape:@[@(B), @(N), @(K)] dataType:MPSDataTypeFloat32];
        MPSGraphTensorData *d_lz = [[MPSGraphTensorData alloc] initWithMTLBuffer:s->b2 shape:@[@(B)] dataType:MPSDataTypeFloat32];
        MPSGraphTensorData *d_me = [[MPSGraphTensorData alloc] initWithMTLBuffer:s->b4 shape:@[@(B)] dataType:MPSDataTypeFloat32];
        pvs_args_build(&s->mps_b, @[d_u, d_pw], @[d_nm, d_lz, d_me], &s->mps_a);
        return 1;
    }
}

static MPSGraphTensor *mps_lse_norm(MPSGraph *g, MPSGraphTensor *x, NSInteger axis)
{
    MPSGraphTensor *mx = [g reductionMaximumWithTensor:x axis:axis name:nil];
    MPSGraphTensor *ex = [g exponentWithTensor:[g subtractionWithPrimaryTensor:x secondaryTensor:mx name:nil] name:nil];
    MPSGraphTensor *ln = [g additionWithPrimaryTensor:mx secondaryTensor:[g logarithmWithTensor:[g reductionSumWithTensor:ex axis:axis name:nil] name:nil] name:nil];
    return [g subtractionWithPrimaryTensor:x secondaryTensor:ln name:nil];
}

static int pvs_build_mps_lbp(pvs_state *s, const uint32_t *eu, const uint32_t *ev)
{
    // Dense 2D-grid MPSGraph damped synchronous LBP (exact when R * C == N)
    if (s->rows < 2u || s->cols < 2u || s->rows * s->cols != s->N) return 0;
    @autoreleasepool {
        const uint32_t B = s->B, R = s->rows, C = s->cols, K = s->K, KK = K * K;
        const size_t h_edges = (size_t)R * (C - 1u);
        const size_t v_edges = (size_t)(R - 1u) * C;
        s->mps_in_extra = pvs_alloc_shared((size_t)B * h_edges * KK * 4u);
        s->mps_in_extra2 = pvs_alloc_shared((size_t)B * v_edges * KK * 4u);
        if (!s->mps_in_extra || !s->mps_in_extra2) return 0;

        // Pack horizontal [B, R, C-1, K, K] and vertical [B, R-1, C, K, K] potentials
        const float *pw = (const float *)s->in5.contents;
        float *hp = (float *)s->mps_in_extra.contents;
        float *vp = (float *)s->mps_in_extra2.contents;
        for (uint32_t b = 0u; b < B; b++) {
            for (uint32_t e = 0u; e < s->E; e++) {
                uint32_t u = eu[e], v = ev[e];
                uint32_t ru = u / C, cu = u - ru * C;
                const float *src = pw + ((size_t)b * s->E + e) * KK;
                if (v == u + 1u) {
                    memcpy(hp + ((size_t)b * h_edges + (size_t)ru * (C - 1u) + cu) * KK, src, KK * 4u);
                } else {
                    memcpy(vp + ((size_t)b * v_edges + (size_t)ru * C + cu) * KK, src, KK * 4u);
                }
            }
        }

        MPSGraph *g = [[MPSGraph alloc] init];
        MPSGraphTensor *t_u = [g placeholderWithShape:@[@(B), @(R), @(C), @(K)] dataType:MPSDataTypeFloat32 name:@"u"];
        MPSGraphTensor *t_hp = [g placeholderWithShape:@[@(B), @(R), @(C - 1u), @(K), @(K)] dataType:MPSDataTypeFloat32 name:@"hp"];
        MPSGraphTensor *t_vp = [g placeholderWithShape:@[@(B), @(R - 1u), @(C), @(K), @(K)] dataType:MPSDataTypeFloat32 name:@"vp"];

        double init_v = -log((double)K);
        MPSGraphTensor *m_lr = [g constantWithScalar:init_v shape:@[@(B), @(R), @(C - 1u), @(K)] dataType:MPSDataTypeFloat32];
        MPSGraphTensor *m_rl = m_lr;
        MPSGraphTensor *m_ud = [g constantWithScalar:init_v shape:@[@(B), @(R - 1u), @(C), @(K)] dataType:MPSDataTypeFloat32];
        MPSGraphTensor *m_du = m_ud;
        MPSGraphTensor *z_col = [g constantWithScalar:0.0 shape:@[@(B), @(R), @1, @(K)] dataType:MPSDataTypeFloat32];
        MPSGraphTensor *z_row = [g constantWithScalar:0.0 shape:@[@(B), @1, @(C), @(K)] dataType:MPSDataTypeFloat32];
        MPSGraphTensor *cdamp = [g constantWithScalar:(double)s->fparam dataType:MPSDataTypeFloat32];
        MPSGraphTensor *comd = [g constantWithScalar:(1.0 - (double)s->fparam) dataType:MPSDataTypeFloat32];
        MPSGraphTensor *c_it = [g constantWithScalar:(double)s->max_iters dataType:MPSDataTypeInt32];

        NSArray<MPSGraphTensor *> *loop_res =
            [g forLoopWithNumberOfIterations:c_it
                        initialBodyArguments:@[m_lr, m_rl, m_ud, m_du]
                                        body:^NSArray<MPSGraphTensor *> *(
                                            MPSGraphTensor *idx,
                                            NSArray<MPSGraphTensor *> *ia) {
            (void)idx;
            MPSGraphTensor *cur_lr = ia[0], *cur_rl = ia[1];
            MPSGraphTensor *cur_ud = ia[2], *cur_du = ia[3];
            MPSGraphTensor *in_l = [g concatTensors:@[z_col, cur_lr] dimension:2 name:nil];
            MPSGraphTensor *in_r = [g concatTensors:@[cur_rl, z_col] dimension:2 name:nil];
            MPSGraphTensor *in_u = [g concatTensors:@[z_row, cur_ud] dimension:1 name:nil];
            MPSGraphTensor *in_d = [g concatTensors:@[cur_du, z_row] dimension:1 name:nil];
            MPSGraphTensor *su = [g additionWithPrimaryTensor:t_u secondaryTensor:in_l name:nil];
            su = [g additionWithPrimaryTensor:su secondaryTensor:in_r name:nil];
            su = [g additionWithPrimaryTensor:su secondaryTensor:in_u name:nil];
            su = [g additionWithPrimaryTensor:su secondaryTensor:in_d name:nil];

            MPSGraphTensor *q_lr = [g subtractionWithPrimaryTensor:[g sliceTensor:su dimension:2 start:0 length:C - 1u name:nil] secondaryTensor:cur_rl name:nil];
            MPSGraphTensor *s_lr = [g additionWithPrimaryTensor:[g reshapeTensor:q_lr withShape:@[@(B), @(R), @(C - 1u), @(K), @1] name:nil] secondaryTensor:t_hp name:nil];
            MPSGraphTensor *mx_lr = [g reductionMaximumWithTensor:s_lr axis:3 name:nil];
            MPSGraphTensor *ex_lr = [g exponentWithTensor:[g subtractionWithPrimaryTensor:s_lr secondaryTensor:mx_lr name:nil] name:nil];
            MPSGraphTensor *n_lr = [g reshapeTensor:[g additionWithPrimaryTensor:mx_lr secondaryTensor:[g logarithmWithTensor:[g reductionSumWithTensor:ex_lr axis:3 name:nil] name:nil] name:nil]
                                          withShape:@[@(B), @(R), @(C - 1u), @(K)] name:nil];
            n_lr = mps_lse_norm(g, n_lr, 3);
            MPSGraphTensor *next_lr = mps_lse_norm(g, [g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:comd secondaryTensor:n_lr name:nil]
                                                                  secondaryTensor:[g multiplicationWithPrimaryTensor:cdamp secondaryTensor:cur_lr name:nil] name:nil], 3);

            MPSGraphTensor *q_rl = [g subtractionWithPrimaryTensor:[g sliceTensor:su dimension:2 start:1 length:C - 1u name:nil] secondaryTensor:cur_lr name:nil];
            MPSGraphTensor *s_rl = [g additionWithPrimaryTensor:[g reshapeTensor:q_rl withShape:@[@(B), @(R), @(C - 1u), @1, @(K)] name:nil] secondaryTensor:t_hp name:nil];
            MPSGraphTensor *mx_rl = [g reductionMaximumWithTensor:s_rl axis:4 name:nil];
            MPSGraphTensor *ex_rl = [g exponentWithTensor:[g subtractionWithPrimaryTensor:s_rl secondaryTensor:mx_rl name:nil] name:nil];
            MPSGraphTensor *n_rl = [g reshapeTensor:[g additionWithPrimaryTensor:mx_rl secondaryTensor:[g logarithmWithTensor:[g reductionSumWithTensor:ex_rl axis:4 name:nil] name:nil] name:nil]
                                          withShape:@[@(B), @(R), @(C - 1u), @(K)] name:nil];
            n_rl = mps_lse_norm(g, n_rl, 3);
            MPSGraphTensor *next_rl = mps_lse_norm(g, [g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:comd secondaryTensor:n_rl name:nil]
                                                                  secondaryTensor:[g multiplicationWithPrimaryTensor:cdamp secondaryTensor:cur_rl name:nil] name:nil], 3);

            MPSGraphTensor *q_ud = [g subtractionWithPrimaryTensor:[g sliceTensor:su dimension:1 start:0 length:R - 1u name:nil] secondaryTensor:cur_du name:nil];
            MPSGraphTensor *s_ud = [g additionWithPrimaryTensor:[g reshapeTensor:q_ud withShape:@[@(B), @(R - 1u), @(C), @(K), @1] name:nil] secondaryTensor:t_vp name:nil];
            MPSGraphTensor *mx_ud = [g reductionMaximumWithTensor:s_ud axis:3 name:nil];
            MPSGraphTensor *ex_ud = [g exponentWithTensor:[g subtractionWithPrimaryTensor:s_ud secondaryTensor:mx_ud name:nil] name:nil];
            MPSGraphTensor *n_ud = [g reshapeTensor:[g additionWithPrimaryTensor:mx_ud secondaryTensor:[g logarithmWithTensor:[g reductionSumWithTensor:ex_ud axis:3 name:nil] name:nil] name:nil]
                                          withShape:@[@(B), @(R - 1u), @(C), @(K)] name:nil];
            n_ud = mps_lse_norm(g, n_ud, 3);
            MPSGraphTensor *next_ud = mps_lse_norm(g, [g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:comd secondaryTensor:n_ud name:nil]
                                                                  secondaryTensor:[g multiplicationWithPrimaryTensor:cdamp secondaryTensor:cur_ud name:nil] name:nil], 3);

            MPSGraphTensor *q_du = [g subtractionWithPrimaryTensor:[g sliceTensor:su dimension:1 start:1 length:R - 1u name:nil] secondaryTensor:cur_ud name:nil];
            MPSGraphTensor *s_du = [g additionWithPrimaryTensor:[g reshapeTensor:q_du withShape:@[@(B), @(R - 1u), @(C), @1, @(K)] name:nil] secondaryTensor:t_vp name:nil];
            MPSGraphTensor *mx_du = [g reductionMaximumWithTensor:s_du axis:4 name:nil];
            MPSGraphTensor *ex_du = [g exponentWithTensor:[g subtractionWithPrimaryTensor:s_du secondaryTensor:mx_du name:nil] name:nil];
            MPSGraphTensor *n_du = [g reshapeTensor:[g additionWithPrimaryTensor:mx_du secondaryTensor:[g logarithmWithTensor:[g reductionSumWithTensor:ex_du axis:4 name:nil] name:nil] name:nil]
                                          withShape:@[@(B), @(R - 1u), @(C), @(K)] name:nil];
            n_du = mps_lse_norm(g, n_du, 3);
            MPSGraphTensor *next_du = mps_lse_norm(g, [g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:comd secondaryTensor:n_du name:nil]
                                                                  secondaryTensor:[g multiplicationWithPrimaryTensor:cdamp secondaryTensor:cur_du name:nil] name:nil], 3);

            return @[next_lr, next_rl, next_ud, next_du];
        } name:nil];
        m_lr = loop_res[0]; m_rl = loop_res[1]; m_ud = loop_res[2]; m_du = loop_res[3];

        MPSGraphTensor *in_l = [g concatTensors:@[z_col, m_lr] dimension:2 name:nil];
        MPSGraphTensor *in_r = [g concatTensors:@[m_rl, z_col] dimension:2 name:nil];
        MPSGraphTensor *in_u = [g concatTensors:@[z_row, m_ud] dimension:1 name:nil];
        MPSGraphTensor *in_d = [g concatTensors:@[m_du, z_row] dimension:1 name:nil];
        MPSGraphTensor *su = [g additionWithPrimaryTensor:t_u secondaryTensor:in_l name:nil];
        su = [g additionWithPrimaryTensor:su secondaryTensor:in_r name:nil];
        su = [g additionWithPrimaryTensor:su secondaryTensor:in_u name:nil];
        su = [g additionWithPrimaryTensor:su secondaryTensor:in_d name:nil];
        MPSGraphTensor *t_nb = [g reshapeTensor:[g softMaxWithTensor:su axis:3 name:nil]
                                      withShape:@[@(B), @(s->N), @(K)] name:@"nb"];

        NSArray *feeds = @[t_u, t_hp, t_vp];
        NSArray *ftypes = @[
            [[MPSGraphShapedType alloc] initWithShape:@[@(B), @(R), @(C), @(K)] dataType:MPSDataTypeFloat32],
            [[MPSGraphShapedType alloc] initWithShape:@[@(B), @(R), @(C - 1u), @(K), @(K)] dataType:MPSDataTypeFloat32],
            [[MPSGraphShapedType alloc] initWithShape:@[@(B), @(R - 1u), @(C), @(K), @(K)] dataType:MPSDataTypeFloat32],
        ];
        if (!pvs_bundle_compile(&s->mps_b, g, feeds, ftypes, @[t_nb])) return 0;

        MPSGraphTensorData *d_u = [[MPSGraphTensorData alloc] initWithMTLBuffer:s->in4 shape:@[@(B), @(R), @(C), @(K)] dataType:MPSDataTypeFloat32];
        MPSGraphTensorData *d_hp = [[MPSGraphTensorData alloc] initWithMTLBuffer:s->mps_in_extra shape:@[@(B), @(R), @(C - 1u), @(K), @(K)] dataType:MPSDataTypeFloat32];
        MPSGraphTensorData *d_vp = [[MPSGraphTensorData alloc] initWithMTLBuffer:s->mps_in_extra2 shape:@[@(B), @(R - 1u), @(C), @(K), @(K)] dataType:MPSDataTypeFloat32];
        MPSGraphTensorData *d_nb = [[MPSGraphTensorData alloc] initWithMTLBuffer:s->b0 shape:@[@(B), @(s->N), @(K)] dataType:MPSDataTypeFloat32];
        pvs_args_build(&s->mps_b, @[d_u, d_hp, d_vp], @[d_nb], &s->mps_a);
        return 1;
    }
}

static int pvs_build_mps_cavi(pvs_state *s)
{
    // Batched dense [B, L, K] MPSGraph LDA variational E-step CAVI
    @autoreleasepool {
        const uint32_t B = s->B, L = s->L, V = s->V, K = s->K;
        MPSGraph *g = [[MPSGraph alloc] init];
        MPSGraphTensor *t_wid = [g placeholderWithShape:@[@(B * L)] dataType:MPSDataTypeInt32 name:@"wid"];
        MPSGraphTensor *t_wc = [g placeholderWithShape:@[@(B), @(L), @1] dataType:MPSDataTypeFloat32 name:@"wc"];
        MPSGraphTensor *t_al = [g placeholderWithShape:@[@1, @(K)] dataType:MPSDataTypeFloat32 name:@"al"];
        MPSGraphTensor *t_be = [g placeholderWithShape:@[@(K), @(V)] dataType:MPSDataTypeFloat32 name:@"be"];

        MPSGraphTensor *lbe_t = [g transposeTensor:[g logarithmWithTensor:t_be name:nil]
                                         dimension:0 withDimension:1 name:nil]; // [V, K]
        MPSGraphTensor *doc_lb = [g gatherWithUpdatesTensor:lbe_t indicesTensor:t_wid axis:0 batchDimensions:0 name:nil];
        doc_lb = [g reshapeTensor:doc_lb withShape:@[@(B), @(L), @(K)] name:nil];

        MPSGraphTensor *nd = [g reductionSumWithTensor:t_wc axis:1 name:nil]; // [B, 1, 1]
        nd = [g reshapeTensor:nd withShape:@[@(B), @1] name:nil];
        MPSGraphTensor *invK = [g constantWithScalar:(1.0 / (double)K) dataType:MPSDataTypeFloat32];
        MPSGraphTensor *gam = [g additionWithPrimaryTensor:t_al
                                           secondaryTensor:[g multiplicationWithPrimaryTensor:nd secondaryTensor:invK name:nil]
                                                      name:nil]; // [B, K]

        MPSGraphTensor *c1 = [g constantWithScalar:1.0 dataType:MPSDataTypeFloat32];
        MPSGraphTensor *c05 = [g constantWithScalar:0.5 dataType:MPSDataTypeFloat32];
        MPSGraphTensor *c12 = [g constantWithScalar:(1.0 / 12.0) dataType:MPSDataTypeFloat32];
        MPSGraphTensor *c120 = [g constantWithScalar:(1.0 / 120.0) dataType:MPSDataTypeFloat32];
        MPSGraphTensor *c252 = [g constantWithScalar:(1.0 / 252.0) dataType:MPSDataTypeFloat32];
        MPSGraphTensor *c_it = [g constantWithScalar:(double)s->max_iters dataType:MPSDataTypeInt32];

        NSArray<MPSGraphTensor *> *cavi_res =
            [g forLoopWithNumberOfIterations:c_it
                        initialBodyArguments:@[gam]
                                        body:^NSArray<MPSGraphTensor *> *(
                                            MPSGraphTensor *idx,
                                            NSArray<MPSGraphTensor *> *ia) {
            (void)idx;
            MPSGraphTensor *x = ia[0];
            MPSGraphTensor *acc = [g constantWithScalar:0.0 dataType:MPSDataTypeFloat32];
            for (int j = 0; j < 6; j++) {
                acc = [g subtractionWithPrimaryTensor:acc secondaryTensor:[g divisionWithPrimaryTensor:c1 secondaryTensor:x name:nil] name:nil];
                x = [g additionWithPrimaryTensor:x secondaryTensor:c1 name:nil];
            }
            MPSGraphTensor *r = [g divisionWithPrimaryTensor:c1 secondaryTensor:x name:nil];
            MPSGraphTensor *r2 = [g multiplicationWithPrimaryTensor:r secondaryTensor:r name:nil];
            MPSGraphTensor *poly = [g subtractionWithPrimaryTensor:c120 secondaryTensor:[g multiplicationWithPrimaryTensor:r2 secondaryTensor:c252 name:nil] name:nil];
            poly = [g subtractionWithPrimaryTensor:c12 secondaryTensor:[g multiplicationWithPrimaryTensor:r2 secondaryTensor:poly name:nil] name:nil];
            MPSGraphTensor *psi = [g additionWithPrimaryTensor:acc
                                               secondaryTensor:[g subtractionWithPrimaryTensor:[g subtractionWithPrimaryTensor:[g logarithmWithTensor:x name:nil]
                                                                                                             secondaryTensor:[g multiplicationWithPrimaryTensor:c05 secondaryTensor:r name:nil] name:nil]
                                                                               secondaryTensor:[g multiplicationWithPrimaryTensor:r2 secondaryTensor:poly name:nil] name:nil]
                                                          name:nil];
            MPSGraphTensor *psi3 = [g reshapeTensor:psi withShape:@[@(B), @1, @(K)] name:nil];
            MPSGraphTensor *phi = [g softMaxWithTensor:[g additionWithPrimaryTensor:psi3 secondaryTensor:doc_lb name:nil] axis:2 name:nil];
            MPSGraphTensor *wphi = [g multiplicationWithPrimaryTensor:t_wc secondaryTensor:phi name:nil];
            MPSGraphTensor *gacc = [g reshapeTensor:[g reductionSumWithTensor:wphi axis:1 name:nil] withShape:@[@(B), @(K)] name:nil];
            return @[[g additionWithPrimaryTensor:t_al secondaryTensor:gacc name:nil]];
        } name:nil];
        gam = cavi_res[0];

        NSArray *feeds = @[t_wid, t_wc, t_al, t_be];
        NSArray *ftypes = @[
            [[MPSGraphShapedType alloc] initWithShape:@[@(B * L)] dataType:MPSDataTypeInt32],
            [[MPSGraphShapedType alloc] initWithShape:@[@(B), @(L), @1] dataType:MPSDataTypeFloat32],
            [[MPSGraphShapedType alloc] initWithShape:@[@1, @(K)] dataType:MPSDataTypeFloat32],
            [[MPSGraphShapedType alloc] initWithShape:@[@(K), @(V)] dataType:MPSDataTypeFloat32],
        ];
        NSArray *targets = @[gam];
        if (!pvs_bundle_compile(&s->mps_b, g, feeds, ftypes, targets)) return 0;

        MPSGraphTensorData *d_wid = [[MPSGraphTensorData alloc] initWithMTLBuffer:s->in1 shape:@[@(B * L)] dataType:MPSDataTypeInt32];
        MPSGraphTensorData *d_wc = [[MPSGraphTensorData alloc] initWithMTLBuffer:s->in2 shape:@[@(B), @(L), @1] dataType:MPSDataTypeFloat32];
        MPSGraphTensorData *d_al = [[MPSGraphTensorData alloc] initWithMTLBuffer:s->in3 shape:@[@1, @(K)] dataType:MPSDataTypeFloat32];
        MPSGraphTensorData *d_be = [[MPSGraphTensorData alloc] initWithMTLBuffer:s->in4 shape:@[@(K), @(V)] dataType:MPSDataTypeFloat32];
        MPSGraphTensorData *d_gam = [[MPSGraphTensorData alloc] initWithMTLBuffer:s->b0 shape:@[@(B), @(K)] dataType:MPSDataTypeFloat32];
        pvs_args_build(&s->mps_b, @[d_wid, d_wc, d_al, d_be], @[d_gam], &s->mps_a);
        return 1;
    }
}

// ---------------------------------------------------------------------------
// Execution Dispatch, Verification, & Corruption
// ---------------------------------------------------------------------------

static bm_status pvs_run_ours_once(pvs_state *s)
{
    switch (s->kind) {
    case PVS_TREE:
        return bm_gpu_pgm_tree_exact_f32(
            s->ctx, pvs_buf(s->in0), pvs_buf(s->in1), pvs_buf(s->in2),
            pvs_buf(s->o0), pvs_null(), pvs_buf(s->o2), pvs_buf(s->o3),
            pvs_buf(s->o4), &s->tree_p, NULL);
    case PVS_LBP:
        return bm_gpu_pgm_lbp_f32(
            s->ctx, pvs_buf(s->in0), pvs_buf(s->in1), pvs_buf(s->in2),
            pvs_buf(s->in3), pvs_buf(s->in4), pvs_buf(s->in5), pvs_buf(s->o0),
            pvs_null(), pvs_null(), pvs_buf(s->o1), pvs_null(), &s->lbp_p,
            NULL);
    case PVS_TRW:
        return bm_gpu_pgm_trw_map_f32(
            s->ctx, pvs_buf(s->in0), pvs_buf(s->in1), pvs_buf(s->in2),
            pvs_buf(s->in3), pvs_buf(s->in4), pvs_buf(s->in5), pvs_null(),
            pvs_buf(s->o0), pvs_buf(s->o1), pvs_buf(s->o2), pvs_null(),
            pvs_null(), &s->trw_p, NULL);
    case PVS_GLASSO:
        return bm_gpu_pgm_glasso_f32(
            s->ctx, pvs_buf(s->in0), pvs_null(), pvs_buf(s->o0), pvs_buf(s->o1),
            pvs_null(), pvs_null(), &s->glasso_p, NULL);
    case PVS_CAVI:
        return bm_gpu_pgm_cavi_f32(
            s->ctx, pvs_buf(s->in0), pvs_buf(s->in1), pvs_buf(s->in2),
            pvs_buf(s->in3), pvs_buf(s->in4), pvs_buf(s->o0), pvs_null(),
            pvs_buf(s->o1), pvs_null(), pvs_null(), &s->cavi_p, NULL);
    case PVS_CL:
        return bm_gpu_pgm_chow_liu_f32(
            s->ctx, pvs_buf(s->in0), pvs_buf(s->o0), pvs_null(), pvs_buf(s->o1),
            pvs_buf(s->o2), pvs_null(), &s->cl_p, NULL);
    }
    return BM_ERR_ARG;
}

static bm_status pvs_run_base_once(pvs_state *s, pvs_cand c)
{
    if (c == PC_MPSG_EXL1 || c == PC_MPSG_EXL0 || c == PC_MPSG_L1 ||
        c == PC_MPSG_L0) {
        if (!s->has_mps) return BM_ERR_UNSUPPORTED;
        return pvs_run_mps(&s->mps_b, &s->mps_a, c);
    }
    switch (s->kind) {
    case PVS_TREE: return base_tree_cpu(s, c == PC_VFORCE_10C);
    case PVS_LBP: return base_lbp_cpu(s, c == PC_VFORCE_10C);
    case PVS_TRW: return base_trw_cpu(s);
    case PVS_GLASSO: return base_glasso_cpu(s, c == PC_ACC_10C);
    case PVS_CAVI: return base_cavi_cpu(s, c == PC_VFORCE_10C);
    case PVS_CL: return base_chow_liu_cpu(s, c == PC_VFORCE_10C);
    }
    return BM_ERR_ARG;
}

static void pvs_corrupt_side(pvs_state *s, int side)
{
    id<MTLBuffer> tgt = (side == VS_OURS) ? s->o0 : s->b0;
    if (s->kind == PVS_TRW) tgt = (side == VS_OURS) ? s->o1 : s->b1;
    ((float *)tgt.contents)[0] = NAN;
}

static int pvs_verify_side(pvs_state *s, int side, char *note, size_t nsz)
{
    id<MTLBuffer> p0 = (side == VS_OURS) ? s->o0 : s->b0;
    id<MTLBuffer> p1 = (side == VS_OURS) ? s->o1 : s->b1;
    id<MTLBuffer> p2 = (side == VS_OURS) ? s->o2 : s->b2;
    id<MTLBuffer> p4 = (side == VS_OURS) ? s->o4 : s->b4;

    if (s->kind == PVS_TREE) {
        float dnm = pvs_max_diff((float *)p0.contents, s->ref0,
                                 (size_t)s->B * s->N * s->K);
        float dlz = pvs_max_diff((float *)p2.contents, s->ref1, s->B);
        float dme = pvs_max_diff((float *)p4.contents, s->ref1 + s->B, s->B);
        snprintf(note, nsz, "max|dnm|=%.3g max|dlz|=%.3g max|dme|=%.3g",
                 (double)dnm, (double)dlz, (double)dme);
        return isfinite(dnm) && isfinite(dlz) && isfinite(dme) && dnm < 1e-4f &&
               dlz < 5e-3f && dme < 5e-3f;
    }
    if (s->kind == PVS_LBP) {
        float dnb = pvs_max_diff((float *)p0.contents, s->ref0,
                                 (size_t)s->B * s->N * s->K);
        snprintf(note, nsz, "max|dnb|=%.3g", (double)dnb);
        return isfinite(dnb) && dnb < 1e-3f;
    }
    if (s->kind == PVS_TRW) {
        float ddb = pvs_max_diff((float *)p1.contents, s->ref0, s->B);
        float dps = pvs_max_diff((float *)p2.contents, s->ref1, s->B);
        int wd_ok = 1;
        const float *db = (const float *)p1.contents;
        const float *ps = (const float *)p2.contents;
        for (uint32_t b = 0u; b < s->B; b++) {
            if (!isfinite(db[b]) || !isfinite(ps[b]) || ps[b] > db[b] + 1e-2f) {
                wd_ok = 0;
                break;
            }
        }
        snprintf(note, nsz, "max|dd|=%.3g max|dp|=%.3g wd=%d", (double)ddb,
                 (double)dps, wd_ok);
        return wd_ok && isfinite(ddb) && isfinite(dps) && ddb < 1e-2f &&
               dps < 5e-1f;
    }
    if (s->kind == PVS_GLASSO) {
        float dth = pvs_max_diff((float *)p0.contents, s->ref0,
                                 (size_t)s->B * s->P * s->P);
        float dw = pvs_max_diff((float *)p1.contents, s->ref1,
                                (size_t)s->B * s->P * s->P);
        snprintf(note, nsz, "max|dth|=%.3g max|dw|=%.3g", (double)dth,
                 (double)dw);
        return isfinite(dth) && isfinite(dw) && dth < 2e-3f && dw < 2e-3f;
    }
    if (s->kind == PVS_CAVI) {
        float dg = pvs_max_diff((float *)p0.contents, s->ref0,
                                (size_t)s->B * s->K);
        snprintf(note, nsz, "max|dg|=%.3g", (double)dg);
        return isfinite(dg) && dg < 2e-2f;
    }
    if (s->kind == PVS_CL) {
        float dmi = pvs_max_diff((float *)p0.contents, s->ref0,
                                 (size_t)s->B * s->N * s->N);
        float dtm = pvs_max_diff((float *)p2.contents, s->ref1, s->B);
        snprintf(note, nsz, "max|dmi|=%.3g max|dtmi|=%.3g", (double)dmi,
                 (double)dtm);
        return isfinite(dmi) && isfinite(dtm) && dmi < 1e-4f && dtm < 5e-3f;
    }
    return 0;
}

static bm_status pvs_sample(void *raw, int side, uint32_t calls, uint64_t *ns)
{
    pvs_state *s = (pvs_state *)raw;
    uint64_t t0 = bm_cpu_now_ns();
    for (uint32_t c = 0u; c < calls; c++) {
        bm_status st = (side == VS_OURS)
                           ? pvs_run_ours_once(s)
                           : pvs_run_base_once(s, s->best_cand);
        if (st != BM_OK) return st;
    }
    *ns = bm_cpu_now_ns() - t0;
    return BM_OK;
}

// Helper: build 2D grid CSR for any N >= 2 (exact R x C when factorable, else
// clipped 2D lattice with N vertices so prime N also works cleanly)
static void build_lattice_edges(uint32_t N, uint32_t *rows_out,
                                uint32_t *cols_out, uint32_t *eu, uint32_t *ev,
                                uint32_t *e_out)
{
    uint32_t r = (uint32_t)sqrt((double)N);
    while (r > 1u && (N % r) != 0u) r--;
    uint32_t cols = (N % r == 0u && r >= 2u) ? (N / r) : ((uint32_t)sqrt((double)N));
    if (cols < 2u) cols = 2u;
    uint32_t rows = (N + cols - 1u) / cols;
    *rows_out = rows;
    *cols_out = cols;
    uint32_t e = 0u;
    for (uint32_t i = 0u; i < N; i++) {
        uint32_t ri = i / cols, ci = i - ri * cols;
        if (ci + 1u < cols && i + 1u < N) {
            eu[e] = i;
            ev[e] = i + 1u;
            e++;
        }
        if (i + cols < N) {
            eu[e] = i;
            ev[e] = i + cols;
            e++;
        }
    }
    *e_out = e;
}

// ---------------------------------------------------------------------------
// Public Entry Point: vs_pgm_prepare
// ---------------------------------------------------------------------------

bm_status vs_pgm_prepare(const vs_request *request, vs_pair *pair,
                         char *message, size_t message_size)
{
    @autoreleasepool {
        bm_status st = pvs_open_metal(message, message_size);
        if (st != BM_OK) return st;

        pvs_kind kind;
        int want_dims = 0;
        if (strcmp(request->name, "pgm.hetero.tree_exact.f32") == 0) {
            kind = PVS_TREE;
            want_dims = 3;
        } else if (strcmp(request->name, "pgm.hetero.lbp.f32") == 0) {
            kind = PVS_LBP;
            want_dims = 3;
        } else if (strcmp(request->name, "pgm.hetero.trw_map.f32") == 0) {
            kind = PVS_TRW;
            want_dims = 3;
        } else if (strcmp(request->name, "pgm.hetero.glasso.f32") == 0) {
            kind = PVS_GLASSO;
            want_dims = 2;
        } else if (strcmp(request->name, "pgm.hetero.cavi.f32") == 0) {
            kind = PVS_CAVI;
            want_dims = 3;
        } else if (strcmp(request->name, "pgm.hetero.chow_liu.f32") == 0) {
            kind = PVS_CL;
            want_dims = 3;
        } else {
            snprintf(message, message_size, "unknown pgm case '%s'",
                     request->name);
            return BM_ERR_ARG;
        }

        if (request->dim_count != want_dims) {
            snprintf(message, message_size, "%s wants %d dimensions",
                     request->name, want_dims);
            return BM_ERR_ARG;
        }
        for (int i = 0; i < want_dims; i++) {
            if (request->dims[i] == 0ull ||
                request->dims[i] > (uint64_t)(UINT32_MAX - 1u)) {
                snprintf(message, message_size, "dimension out of range");
                return BM_ERR_ARG;
            }
        }

        pvs_state *s = (pvs_state *)calloc(1u, sizeof(pvs_state));
        if (s == NULL) {
            snprintf(message, message_size, "out of memory");
            return BM_ERR_MEMORY;
        }
        s->kind = kind;
        st = bm_gpu_pgm_create((__bridge void *)g_pvs_dev,
                               (__bridge void *)g_pvs_q, BM_PGM_HETERO, &s->ctx,
                               message, message_size);
        if (st != BM_OK) {
            pvs_release(s);
            return st;
        }

        uint64_t rng = 0x176A5C3B9D1E2F47ull;
        pvs_cand cands[PVS_MAX_CANDS];
        int n_cands = 0;
        double bytes = 0.0, flops = 0.0;

        if (kind == PVS_TREE) {
            s->B = (uint32_t)request->dims[0];
            s->N = (uint32_t)request->dims[1];
            s->K = (uint32_t)request->dims[2];
            if (s->N < 2u || s->K < 2u || s->K > BM_PGM_MAX_TREE_K) {
                snprintf(message, message_size,
                         "tree_exact requires N>=2, K in [2,64]");
                pvs_release(s);
                return BM_ERR_ARG;
            }
            uint64_t bu = (uint64_t)s->B * s->N * s->K * 4ull;
            uint64_t bpw = (uint64_t)s->B * s->N * s->K * s->K * 4ull;
            if (bu * 4ull + bpw * 2ull > PVS_MAX_RAM_BYTES) {
                snprintf(message, message_size, "tree_exact exceeds 6 GiB cap");
                pvs_release(s);
                return BM_ERR_MEMORY;
            }
            s->tree_p = bm_pgm_tree_params_default(s->B, s->N, s->K, BM_PGM_BOTH);
            s->in0 = pvs_alloc_shared(s->N * 4u);
            s->in1 = pvs_alloc_shared((size_t)bu);
            s->in2 = pvs_alloc_shared((size_t)bpw);
            s->o0 = pvs_alloc_shared((size_t)bu);
            s->o2 = pvs_alloc_shared(s->B * 4u);
            s->o3 = pvs_alloc_shared((size_t)s->B * s->N * 4u);
            s->o4 = pvs_alloc_shared(s->B * 4u);
            s->b0 = pvs_alloc_shared((size_t)bu);
            s->b2 = pvs_alloc_shared(s->B * 4u);
            s->b3 = pvs_alloc_shared((size_t)s->B * s->N * 4u);
            s->b4 = pvs_alloc_shared(s->B * 4u);
            s->ref0 = (float *)malloc((size_t)bu);
            s->ref1 = (float *)malloc(2u * s->B * sizeof(float));
            s->topo0 = (uint32_t *)malloc(s->N * sizeof(uint32_t));
            s->topo1 = (uint32_t *)calloc(s->N + 1u, sizeof(uint32_t));
            s->topo2 = (uint32_t *)malloc(s->N * sizeof(uint32_t));
            s->ws_stride = ((size_t)s->N * s->K * 6u + 2u * s->K) * sizeof(float) + 64u;
            s->ws_base = malloc(PVS_CPU_THREADS * s->ws_stride);
            if (!s->in0 || !s->in1 || !s->in2 || !s->o0 || !s->o2 || !s->o3 ||
                !s->o4 || !s->b0 || !s->b2 || !s->b3 || !s->b4 || !s->ref0 ||
                !s->ref1 || !s->topo0 || !s->topo1 || !s->topo2 || !s->ws_base) {
                snprintf(message, message_size, "out of memory");
                pvs_release(s);
                return BM_ERR_MEMORY;
            }
            uint32_t *par = (uint32_t *)s->in0.contents;
            par[0] = BM_PGM_NO_PARENT;
            for (uint32_t i = 1u; i < s->N; i++) par[i] = (i - 1u) / 2u;
            // Balanced binary tree is already in BFS order 0..N-1
            for (uint32_t i = 0u; i < s->N; i++) s->topo0[i] = i;
            for (uint32_t i = 1u; i < s->N; i++) s->topo1[par[i] + 1u]++;
            for (uint32_t i = 0u; i < s->N; i++) s->topo1[i + 1u] += s->topo1[i];
            uint32_t *cur = (uint32_t *)malloc(s->N * sizeof(uint32_t));
            memcpy(cur, s->topo1, s->N * sizeof(uint32_t));
            for (uint32_t i = 1u; i < s->N; i++) s->topo2[cur[par[i]]++] = i;
            free(cur);

            for (size_t i = 0u; i < (size_t)s->B * s->N * s->K; i++) {
                ((float *)s->in1.contents)[i] = pvs_sym(&rng, 0.8f);
            }
            for (size_t i = 0u; i < (size_t)s->B * s->N * s->K * s->K; i++) {
                ((float *)s->in2.contents)[i] = pvs_sym(&rng, 0.5f);
            }
            // CPU reference
            uint32_t *rms = (uint32_t *)malloc((size_t)s->B * s->N * sizeof(uint32_t));
            st = bm_cpu_pgm_tree_exact_f32(
                par, (float *)s->in1.contents, (float *)s->in2.contents,
                s->ref0, NULL, s->ref1, rms, s->ref1 + s->B, &s->tree_p, NULL);
            free(rms);
            if (st != BM_OK) { pvs_release(s); return st; }

            if (pvs_build_mps_tree(s)) {
                s->has_mps = 1;
                cands[n_cands++] = PC_MPSG_EXL1;
                cands[n_cands++] = PC_MPSG_EXL0;
                cands[n_cands++] = PC_MPSG_L1;
                cands[n_cands++] = PC_MPSG_L0;
            }
            cands[n_cands++] = PC_VFORCE_10C;
            cands[n_cands++] = PC_GCD_10C;
            bytes = (double)(bpw + 2ull * bu);
            flops = 8.0 * (double)s->B * (double)s->N * (double)s->K * (double)s->K;
        } else if (kind == PVS_LBP || kind == PVS_TRW) {
            s->B = (uint32_t)request->dims[0];
            s->N = (uint32_t)request->dims[1];
            s->K = (uint32_t)request->dims[2];
            uint32_t max_k = (kind == PVS_LBP) ? BM_PGM_MAX_LBP_K : BM_PGM_MAX_TRW_K;
            if (s->N < 2u || s->K < 2u || s->K > max_k) {
                snprintf(message, message_size, "requires N>=2, K in [2,%u]", max_k);
                pvs_release(s);
                return BM_ERR_ARG;
            }
            uint32_t *eu = (uint32_t *)malloc(2u * s->N * sizeof(uint32_t));
            uint32_t *ev = (uint32_t *)malloc(2u * s->N * sizeof(uint32_t));
            if (!eu || !ev) { free(eu); free(ev); pvs_release(s); return BM_ERR_MEMORY; }
            build_lattice_edges(s->N, &s->rows, &s->cols, eu, ev, &s->E);
            uint64_t bu = (uint64_t)s->B * s->N * s->K * 4ull;
            uint64_t bpw = (uint64_t)s->B * s->E * s->K * s->K * 4ull;
            if (bu * 4ull + bpw * 2ull > PVS_MAX_RAM_BYTES) {
                free(eu); free(ev);
                snprintf(message, message_size, "exceeds 6 GiB cap");
                pvs_release(s);
                return BM_ERR_MEMORY;
            }
            s->in0 = pvs_alloc_shared((s->N + 1u) * 4u);
            s->in1 = pvs_alloc_shared(2u * s->E * 4u);
            s->in2 = pvs_alloc_shared(2u * s->E * 4u);
            s->in3 = pvs_alloc_shared(2u * s->E * 4u);
            s->in4 = pvs_alloc_shared((size_t)bu);
            s->in5 = pvs_alloc_shared((size_t)bpw);
            if (!s->in0 || !s->in1 || !s->in2 || !s->in3 || !s->in4 || !s->in5) {
                free(eu); free(ev); pvs_release(s); return BM_ERR_MEMORY;
            }
            st = bm_pgm_csr_from_edges(
                s->N, s->E, eu, ev, (uint32_t *)s->in0.contents,
                (uint32_t *)s->in1.contents, (uint32_t *)s->in2.contents,
                (uint32_t *)s->in3.contents);
            if (st != BM_OK) { free(eu); free(ev); pvs_release(s); return st; }

            for (size_t i = 0u; i < (size_t)s->B * s->N * s->K; i++) {
                ((float *)s->in4.contents)[i] = pvs_sym(&rng, 0.8f);
            }
            for (uint32_t b = 0u; b < s->B; b++) {
                for (uint32_t e = 0u; e < s->E; e++) {
                    float *psi = (float *)s->in5.contents + ((size_t)b * s->E + e) * s->K * s->K;
                    float J = (float)(0.25 + 0.5 * pvs_u01(&rng));
                    for (uint32_t a = 0u; a < s->K; a++) {
                        for (uint32_t d = 0u; d < s->K; d++) {
                            psi[a * s->K + d] = (a == d ? J : 0.0f) + pvs_sym(&rng, 0.15f);
                        }
                    }
                }
            }
            s->max_iters = 25u;
            s->fparam = 0.5f;
            s->tol = 1e-5f;

            if (kind == PVS_LBP) {
                s->lbp_p = bm_pgm_lbp_params_default(s->B, s->N, s->E, s->K, BM_PGM_SUM_PRODUCT);
                s->lbp_p.max_iters = s->max_iters;
                s->lbp_p.damping = s->fparam;
                s->lbp_p.tol = s->tol;
                s->o0 = pvs_alloc_shared((size_t)bu);
                s->o1 = pvs_alloc_shared(s->B * 4u);
                s->b0 = pvs_alloc_shared((size_t)bu);
                s->b1 = pvs_alloc_shared(s->B * 4u);
                s->ref0 = (float *)malloc((size_t)bu);
                s->ws_stride = ((size_t)4u * s->E * s->K + 4u * s->K) * sizeof(float) + 64u;
                s->ws_base = malloc(PVS_CPU_THREADS * s->ws_stride);
                if (!s->o0 || !s->o1 || !s->b0 || !s->b1 || !s->ref0 || !s->ws_base) {
                    free(eu); free(ev); pvs_release(s); return BM_ERR_MEMORY;
                }
                st = bm_cpu_pgm_lbp_f32(
                    (uint32_t *)s->in0.contents, (uint32_t *)s->in1.contents,
                    (uint32_t *)s->in2.contents, (uint32_t *)s->in3.contents,
                    (float *)s->in4.contents, (float *)s->in5.contents, s->ref0,
                    NULL, NULL, NULL, NULL, &s->lbp_p, NULL);
                if (st != BM_OK) { free(eu); free(ev); pvs_release(s); return st; }
                if (pvs_build_mps_lbp(s, eu, ev)) {
                    s->has_mps = 1;
                    cands[n_cands++] = PC_MPSG_EXL1;
                    cands[n_cands++] = PC_MPSG_EXL0;
                    cands[n_cands++] = PC_MPSG_L1;
                    cands[n_cands++] = PC_MPSG_L0;
                }
                free(eu); free(ev);
                cands[n_cands++] = PC_VFORCE_10C;
                cands[n_cands++] = PC_GCD_10C;
                bytes = (double)(bpw + 2ull * bu);
                flops = (double)s->max_iters * 8.0 * (double)s->B * (double)s->E * (double)s->K * (double)s->K;
            } else {
                // TRW-S / MPLP: store eu/ev and precompute identical greedy edge/vertex coloring for base
                s->topo0 = eu;
                s->topo1 = ev;
                const uint32_t *rp = (const uint32_t *)s->in0.contents;
                const uint32_t *ci = (const uint32_t *)s->in1.contents;
                const uint32_t *eid = (const uint32_t *)s->in3.contents;
                uint32_t max_deg = 0u;
                for (uint32_t i = 0u; i < s->N; i++) {
                    uint32_t d = rp[i + 1u] - rp[i];
                    if (d > max_deg) max_deg = d;
                }
                uint32_t vc_cap = max_deg + 2u, ec_cap = 2u * max_deg + 2u;
                uint32_t *vcol = (uint32_t *)malloc(s->N * 4u);
                uint32_t *ecol = (uint32_t *)malloc(s->E * 4u);
                uint32_t *mk = (uint32_t *)malloc(ec_cap * 4u);
                memset(vcol, 0xFF, s->N * 4u);
                memset(mk, 0xFF, vc_cap * 4u);
                uint32_t n_vc = 0u;
                for (uint32_t u = 0u; u < s->N; u++) {
                    for (uint32_t h = rp[u]; h < rp[u + 1u]; h++) {
                        uint32_t c = vcol[ci[h]];
                        if (c < vc_cap) mk[c] = u;
                    }
                    uint32_t c = 0u;
                    while (c < vc_cap && mk[c] == u) c++;
                    vcol[u] = c;
                    if (c + 1u > n_vc) n_vc = c + 1u;
                }
                s->aux_n1 = n_vc;
                s->topo4 = (uint32_t *)calloc(n_vc + 1u, 4u);
                s->topo5 = (uint32_t *)malloc(s->N * 4u);
                uint32_t *vcur = (uint32_t *)malloc(n_vc * 4u);
                for (uint32_t u = 0u; u < s->N; u++) s->topo4[vcol[u] + 1u]++;
                for (uint32_t c = 0u; c < n_vc; c++) { s->topo4[c + 1u] += s->topo4[c]; vcur[c] = s->topo4[c]; }
                for (uint32_t u = 0u; u < s->N; u++) s->topo5[vcur[vcol[u]]++] = u;
                free(vcol); free(vcur);

                memset(ecol, 0xFF, s->E * 4u);
                memset(mk, 0xFF, ec_cap * 4u);
                uint32_t n_ec = 0u;
                for (uint32_t e = 0u; e < s->E; e++) {
                    uint32_t u = eu[e], v = ev[e];
                    for (uint32_t h = rp[u]; h < rp[u + 1u]; h++) {
                        uint32_t c = ecol[eid[h]];
                        if (c < ec_cap) mk[c] = e;
                    }
                    for (uint32_t h = rp[v]; h < rp[v + 1u]; h++) {
                        uint32_t c = ecol[eid[h]];
                        if (c < ec_cap) mk[c] = e;
                    }
                    uint32_t c = 0u;
                    while (c < ec_cap && mk[c] == e) c++;
                    ecol[e] = c;
                    if (c + 1u > n_ec) n_ec = c + 1u;
                }
                free(mk);
                s->aux_n0 = n_ec;
                s->topo2 = (uint32_t *)calloc(n_ec + 1u, 4u);
                s->topo3 = (uint32_t *)malloc(s->E * 4u);
                uint32_t *ecur = (uint32_t *)malloc(n_ec * 4u);
                for (uint32_t e = 0u; e < s->E; e++) s->topo2[ecol[e] + 1u]++;
                for (uint32_t c = 0u; c < n_ec; c++) { s->topo2[c + 1u] += s->topo2[c]; ecur[c] = s->topo2[c]; }
                for (uint32_t e = 0u; e < s->E; e++) s->topo3[ecur[ecol[e]]++] = e;
                free(ecol); free(ecur);

                s->trw_p = bm_pgm_trw_params_default(s->B, s->N, s->E, s->K);
                s->trw_p.max_iters = s->max_iters;
                s->trw_p.default_rho = s->fparam;
                s->trw_p.tol = s->tol;
                s->o0 = pvs_alloc_shared((size_t)s->B * s->N * 4u);
                s->o1 = pvs_alloc_shared(s->B * 4u);
                s->o2 = pvs_alloc_shared(s->B * 4u);
                s->b0 = pvs_alloc_shared((size_t)s->B * s->N * 4u);
                s->b1 = pvs_alloc_shared(s->B * 4u);
                s->b2 = pvs_alloc_shared(s->B * 4u);
                s->ref0 = (float *)malloc(s->B * sizeof(float));
                s->ref1 = (float *)malloc(s->B * sizeof(float));
                s->ws_stride = ((size_t)s->N * s->K + (size_t)2u * s->E * s->K + 4u * s->K) * sizeof(float) + 64u;
                s->ws_base = malloc(PVS_CPU_THREADS * s->ws_stride);
                if (!s->o0 || !s->o1 || !s->o2 || !s->b0 || !s->b1 || !s->b2 ||
                    !s->ref0 || !s->ref1 || !s->ws_base) {
                    pvs_release(s); return BM_ERR_MEMORY;
                }
                uint32_t *rms = (uint32_t *)malloc((size_t)s->B * s->N * 4u);
                st = bm_cpu_pgm_trw_map_f32(
                    rp, ci, (uint32_t *)s->in2.contents, eid,
                    (float *)s->in4.contents, (float *)s->in5.contents, NULL,
                    rms, s->ref0, s->ref1, NULL, NULL, &s->trw_p, NULL);
                free(rms);
                if (st != BM_OK) { pvs_release(s); return st; }
                cands[n_cands++] = PC_GCD_10C;
                bytes = (double)(bpw + bu);
                flops = (double)s->max_iters * 8.0 * (double)s->B * (double)s->E * (double)s->K * (double)s->K;
            }
        } else if (kind == PVS_GLASSO) {
            s->B = (uint32_t)request->dims[0];
            s->P = (uint32_t)request->dims[1];
            if (s->P < 2u || s->P > BM_PGM_MAX_GLASSO_P) {
                snprintf(message, message_size, "glasso requires P in [2,128]");
                pvs_release(s);
                return BM_ERR_ARG;
            }
            uint64_t bm = (uint64_t)s->B * s->P * s->P * 4ull;
            if (bm * 7ull > PVS_MAX_RAM_BYTES) {
                snprintf(message, message_size, "glasso exceeds 6 GiB cap");
                pvs_release(s);
                return BM_ERR_MEMORY;
            }
            s->max_iters = 100u;
            s->fparam = 0.15f;
            s->tol = 1e-5f;
            s->glasso_p = bm_pgm_glasso_params_default(s->B, s->P, s->fparam);
            s->glasso_p.max_iters = s->max_iters;
            s->glasso_p.tol = s->tol;
            s->in0 = pvs_alloc_shared((size_t)bm);
            s->o0 = pvs_alloc_shared((size_t)bm);
            s->o1 = pvs_alloc_shared((size_t)bm);
            s->b0 = pvs_alloc_shared((size_t)bm);
            s->b1 = pvs_alloc_shared((size_t)bm);
            s->ref0 = (float *)malloc((size_t)bm);
            s->ref1 = (float *)malloc((size_t)bm);
            s->ws_stride = ((size_t)3u * s->P * s->P + 3u * s->P) * sizeof(float) + 64u;
            s->ws_base = malloc(PVS_CPU_THREADS * s->ws_stride);
            if (!s->in0 || !s->o0 || !s->o1 || !s->b0 || !s->b1 || !s->ref0 ||
                !s->ref1 || !s->ws_base) {
                pvs_release(s); return BM_ERR_MEMORY;
            }
            // Generate sparse-precision SPD empirical covariance matrices
            const uint32_t m_s = s->P * 2u;
            float *Xtmp = (float *)malloc((size_t)m_s * s->P * sizeof(float));
            for (uint32_t b = 0u; b < s->B; b++) {
                float *Sb = (float *)s->in0.contents + (size_t)b * s->P * s->P;
                for (size_t i = 0u; i < (size_t)m_s * s->P; i++) {
                    Xtmp[i] = pvs_sym(&rng, 0.7f);
                }
                for (uint32_t i = 0u; i < s->P; i++) {
                    for (uint32_t j = 0u; j <= i; j++) {
                        double acc = 0.0;
                        for (uint32_t m = 0u; m < m_s; m++) {
                            acc += (double)Xtmp[(size_t)m * s->P + i] *
                                   (double)Xtmp[(size_t)m * s->P + j];
                        }
                        float val = (float)(acc / (double)m_s) +
                                    (i == j ? 0.5f : (j + 1u == i ? 0.22f : 0.0f));
                        Sb[(size_t)i * s->P + j] = val;
                        Sb[(size_t)j * s->P + i] = val;
                    }
                }
            }
            free(Xtmp);
            st = bm_cpu_pgm_glasso_f32((float *)s->in0.contents, NULL, s->ref0,
                                       s->ref1, NULL, NULL, &s->glasso_p, NULL);
            if (st != BM_OK) { pvs_release(s); return st; }
            cands[n_cands++] = PC_ACC_10C;
            cands[n_cands++] = PC_GCD_10C;
            bytes = (double)(3ull * bm);
            flops = 20.0 * (double)s->B * (double)s->P * (double)s->P * (double)s->P;
        } else if (kind == PVS_CAVI) {
            s->B = (uint32_t)request->dims[0];
            s->L = (uint32_t)request->dims[1];
            s->K = (uint32_t)request->dims[2];
            s->V = 1024u;
            if (s->L == 0u || s->K == 0u || s->K > BM_PGM_MAX_CAVI_K) {
                snprintf(message, message_size, "cavi requires L>=1, K in [1,128]");
                pvs_release(s);
                return BM_ERR_ARG;
            }
            uint64_t nnz64 = (uint64_t)s->B * s->L;
            if (nnz64 > UINT32_MAX / 8u) { pvs_release(s); return BM_ERR_MEMORY; }
            s->nnz = (uint32_t)nnz64;
            s->max_iters = 20u;
            s->tol = 1e-5f;
            s->cavi_p = bm_pgm_cavi_params_default(s->B, s->V, s->nnz, s->K);
            s->cavi_p.max_iters = s->max_iters;
            s->cavi_p.tol = s->tol;
            uint64_t bg = (uint64_t)s->B * s->K * 4ull;
            s->in0 = pvs_alloc_shared((s->B + 1u) * 4u);
            s->in1 = pvs_alloc_shared((size_t)s->nnz * 4u);
            s->in2 = pvs_alloc_shared((size_t)s->nnz * 4u);
            s->in3 = pvs_alloc_shared(s->K * 4u);
            s->in4 = pvs_alloc_shared((size_t)s->K * s->V * 4u);
            s->o0 = pvs_alloc_shared((size_t)bg);
            s->o1 = pvs_alloc_shared(s->B * 4u);
            s->b0 = pvs_alloc_shared((size_t)bg);
            s->b1 = pvs_alloc_shared(s->B * 4u);
            s->ref0 = (float *)malloc((size_t)bg);
            s->aux_f = (float *)malloc((size_t)s->K * s->V * sizeof(float));
            s->ws_stride = (size_t)4u * s->K * sizeof(float) + 64u;
            s->ws_base = malloc(PVS_CPU_THREADS * s->ws_stride);
            if (!s->in0 || !s->in1 || !s->in2 || !s->in3 || !s->in4 || !s->o0 ||
                !s->o1 || !s->b0 || !s->b1 || !s->ref0 || !s->aux_f || !s->ws_base) {
                pvs_release(s); return BM_ERR_MEMORY;
            }
            uint32_t *dp = (uint32_t *)s->in0.contents;
            for (uint32_t d = 0u; d <= s->B; d++) dp[d] = d * s->L;
            uint32_t *wid = (uint32_t *)s->in1.contents;
            float *wc = (float *)s->in2.contents;
            for (uint32_t n = 0u; n < s->nnz; n++) {
                wid[n] = (uint32_t)(pvs_sm64(&rng) % s->V);
                wc[n] = (float)(1u + (pvs_sm64(&rng) & 3u));
            }
            float *al = (float *)s->in3.contents;
            float *be = (float *)s->in4.contents;
            for (uint32_t k = 0u; k < s->K; k++) {
                al[k] = 0.2f;
                double sm = 0.0;
                for (uint32_t v = 0u; v < s->V; v++) {
                    double val = 0.02 + pvs_u01(&rng);
                    be[(size_t)k * s->V + v] = (float)val;
                    sm += val;
                }
                for (uint32_t v = 0u; v < s->V; v++) be[(size_t)k * s->V + v] /= (float)sm;
            }
            st = bm_cpu_pgm_cavi_f32(dp, wid, wc, al, be, s->ref0, NULL, NULL,
                                     NULL, NULL, &s->cavi_p, NULL);
            if (st != BM_OK) { pvs_release(s); return st; }

            if (pvs_build_mps_cavi(s)) {
                s->has_mps = 1;
                cands[n_cands++] = PC_MPSG_EXL1;
                cands[n_cands++] = PC_MPSG_EXL0;
                cands[n_cands++] = PC_MPSG_L1;
                cands[n_cands++] = PC_MPSG_L0;
            }
            cands[n_cands++] = PC_VFORCE_10C;
            cands[n_cands++] = PC_GCD_10C;
            bytes = (double)((uint64_t)s->nnz * 8ull + bg + (uint64_t)s->K * s->V * 4ull);
            flops = (double)s->max_iters * 8.0 * (double)s->nnz * (double)s->K;
        } else {
            // PVS_CL: B x M x N, K = 4
            s->B = (uint32_t)request->dims[0];
            s->M = (uint32_t)request->dims[1];
            s->N = (uint32_t)request->dims[2];
            s->K = 4u;
            if (s->N < 2u || s->N > BM_PGM_MAX_CL_N) {
                snprintf(message, message_size, "chow_liu requires N in [2,1024]");
                pvs_release(s);
                return BM_ERR_ARG;
            }
            uint64_t bd = (uint64_t)s->B * s->M * s->N * 4ull;
            uint64_t bmi = (uint64_t)s->B * s->N * s->N * 4ull;
            if (bd + bmi * 4ull > PVS_MAX_RAM_BYTES) {
                snprintf(message, message_size, "chow_liu exceeds 6 GiB cap");
                pvs_release(s);
                return BM_ERR_MEMORY;
            }
            s->cl_p = bm_pgm_chow_liu_params_default(s->B, s->M, s->N, s->K);
            s->in0 = pvs_alloc_shared((size_t)bd);
            s->o0 = pvs_alloc_shared((size_t)bmi);
            s->o1 = pvs_alloc_shared((size_t)s->B * s->N * 4u);
            s->o2 = pvs_alloc_shared(s->B * 4u);
            s->b0 = pvs_alloc_shared((size_t)bmi);
            s->b1 = pvs_alloc_shared((size_t)s->B * s->N * 4u);
            s->b2 = pvs_alloc_shared(s->B * 4u);
            s->ref0 = (float *)malloc((size_t)bmi);
            s->ref1 = (float *)malloc(s->B * sizeof(float));
            s->ws_stride = ((size_t)s->N * s->M + (size_t)s->N * s->K * 2u + 3u * s->N) * 4u + 64u;
            s->ws_base = malloc(PVS_CPU_THREADS * s->ws_stride);
            if (!s->in0 || !s->o0 || !s->o1 || !s->o2 || !s->b0 || !s->b1 ||
                !s->b2 || !s->ref0 || !s->ref1 || !s->ws_base) {
                pvs_release(s); return BM_ERR_MEMORY;
            }
            // Generate noisy tree Markov samples
            uint32_t *dat = (uint32_t *)s->in0.contents;
            for (uint32_t b = 0u; b < s->B; b++) {
                uint32_t *db = dat + (size_t)b * s->M * s->N;
                for (uint32_t m = 0u; m < s->M; m++) {
                    uint32_t *row = db + (size_t)m * s->N;
                    row[0] = (uint32_t)(pvs_sm64(&rng) & 3u);
                    for (uint32_t i = 1u; i < s->N; i++) {
                        uint32_t p = (i - 1u) / 2u;
                        uint32_t r = (uint32_t)(pvs_sm64(&rng) & 7u);
                        row[i] = (r < 6u) ? ((row[p] + (i & 1u)) & 3u) : (r & 3u);
                    }
                }
            }
            st = bm_cpu_pgm_chow_liu_f32(dat, s->ref0, NULL, NULL, s->ref1,
                                         NULL, &s->cl_p, NULL);
            if (st != BM_OK) { pvs_release(s); return st; }
            cands[n_cands++] = PC_VFORCE_10C;
            cands[n_cands++] = PC_GCD_10C;
            bytes = (double)(bd + bmi);
            flops = (double)s->B * (double)s->M * (double)s->N * (double)s->N * 0.5;
        }

        // Run ours once, apply optional corrupt, and verify against CPU reference
        st = pvs_run_ours_once(s);
        if (st != BM_OK) {
            snprintf(message, message_size, "ours failed: %s", bm_status_str(st));
            pvs_release(s);
            return st;
        }
        if (request->corrupt == VS_OURS) pvs_corrupt_side(s, VS_OURS);
        memset(pair, 0, sizeof *pair);
        pair->check_pass[VS_OURS] = pvs_verify_side(
            s, VS_OURS, pair->check[VS_OURS], sizeof pair->check[VS_OURS]);

        // Trial every base candidate, pick fastest passing via shown_4g(med)
        double best_shown = INFINITY;
        int best_idx = -1;
        char trials_buf[192] = "";
        size_t tpos = 0u;

        for (int ci = 0; ci < n_cands; ci++) {
            pvs_cand c = cands[ci];
            bm_status cs = pvs_run_base_once(s, c);
            char cnote[160] = "";
            int cpass = (cs == BM_OK) && pvs_verify_side(s, VS_BASE, cnote, sizeof cnote);
            double med = INFINITY;
            if (cpass) {
                uint64_t w0 = bm_cpu_now_ns();
                while (bm_cpu_now_ns() - w0 < PVS_TRIAL_WARM_NS) {
                    if (pvs_run_base_once(s, c) != BM_OK) { cpass = 0; break; }
                    if (bm_cpu_now_ns() - w0 > 50000000ull) break;
                }
            }
            if (cpass) {
                double ts[PVS_TRIAL_SAMPLES];
                for (int r = 0; r < PVS_TRIAL_SAMPLES; r++) {
                    uint64_t t0 = bm_cpu_now_ns();
                    cs = pvs_run_base_once(s, c);
                    uint64_t t1 = bm_cpu_now_ns();
                    if (cs != BM_OK) { cpass = 0; break; }
                    ts[r] = (double)(t1 - t0);
                }
                if (cpass) {
                    qsort(ts, PVS_TRIAL_SAMPLES, sizeof(double), pvs_cmp_double);
                    med = ts[PVS_TRIAL_SAMPLES / 2];
                }
            }
            char entry[48];
            if (cpass && isfinite(med)) {
                snprintf(entry, sizeof entry, "%s=%.4g", pvs_cand_name(c), med);
                double sh = pvs_shown_4g(med);
                if (sh < best_shown) {
                    best_shown = sh;
                    best_idx = ci;
                }
            } else {
                snprintf(entry, sizeof entry, "%s=inf", pvs_cand_name(c));
            }
            if (tpos + strlen(entry) + 2u < sizeof trials_buf) {
                if (tpos > 0u) trials_buf[tpos++] = ' ';
                memcpy(trials_buf + tpos, entry, strlen(entry) + 1u);
                tpos += strlen(entry);
            }
        }

        if (best_idx < 0) {
            snprintf(message, message_size, "all base candidates failed verification");
            pvs_release(s);
            return BM_ERR_MISMATCH;
        }
        s->best_cand = cands[best_idx];
        st = pvs_run_base_once(s, s->best_cand);
        if (st != BM_OK) { pvs_release(s); return st; }
        if (request->corrupt == VS_BASE) pvs_corrupt_side(s, VS_BASE);
        pair->check_pass[VS_BASE] = pvs_verify_side(
            s, VS_BASE, pair->check[VS_BASE], sizeof pair->check[VS_BASE]);

        // Settle HETERO EMA calibration before timed blocks begin
        for (int w = 0; w < 4; w++) (void)pvs_run_ours_once(s);

        pair->state = s;
        pair->sample = pvs_sample;
        pair->release = pvs_release;
        pair->bytes = bytes;
        pair->flops = flops;
        pair->calls = 1u;
        snprintf(pair->base_call, sizeof pair->base_call, "%s",
                 pvs_cand_name(s->best_cand));
        snprintf(pair->trials, sizeof pair->trials, "%s", trials_buf);
        return BM_OK;
    }
}
