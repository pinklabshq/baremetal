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

#include <baremetal/status.h>
#include <baremetal/tda.h>
#include <baremetal/timing.h>

#define TVS_CPU_THREADS 10u
#define TVS_TRIAL_SAMPLES 3
#define TVS_TRIAL_WARM_NS 15000000ull
#define TVS_SPIN_TIMEOUT_NS 60000000000ull
#define TVS_MAX_CANDS 8
#define TVS_MAX_RAM_BYTES (6ull << 30)
#define TVS_NONE 0xFFFFFFFFu
#define TVS_PI 3.14159265358979323846264338327950288

typedef enum tvs_kind {
    TVS_HETERO_H0 = 0,
    TVS_GPU_RIPS = 1,
    TVS_GPU_PH = 2,
    TVS_GPU_CUBICAL = 3,
    TVS_HETERO_VEC = 4,
    TVS_HETERO_DIST = 5,
} tvs_kind;

typedef enum tvs_cand {
    TC_GCD_10C = 0,
    TC_VFORCE_10C = 1,
    TC_MPSG_L1 = 2,
    TC_MPSG_L0 = 3,
    TC_MPSG_EX_L1 = 4,
    TC_MPSG_EX_L0 = 5,
} tvs_cand;

static id<MTLDevice> g_tvs_dev;
static id<MTLCommandQueue> g_tvs_q;
static id<MTLSharedEvent> g_tvs_ev;
static uint64_t g_tvs_sig;

static bm_status tvs_open_metal(char *message, size_t message_size)
{
    if (g_tvs_dev != nil) return BM_OK;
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
    g_tvs_dev = dev;
    g_tvs_q = q;
    g_tvs_ev = ev;
    return BM_OK;
}

static const char *tvs_cand_name(tvs_cand c)
{
    switch (c) {
    case TC_GCD_10C: return "gcd.10c";
    case TC_VFORCE_10C: return "vforce.10c";
    case TC_MPSG_L1: return "mpsg.l1.ev";
    case TC_MPSG_L0: return "mpsg.l0.ev";
    case TC_MPSG_EX_L1: return "mpsg.exl1.ev";
    case TC_MPSG_EX_L0: return "mpsg.exl0.ev";
    }
    return "unknown";
}

static inline uint64_t tvs_sm64(uint64_t *st)
{
    uint64_t z = (*st += 0x9E3779B97F4A7C15ull);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}

static inline double tvs_u01(uint64_t *st)
{
    return (double)(tvs_sm64(st) >> 11) * 0x1.0p-53;
}

static int tvs_cmp_double(const void *a, const void *b)
{
    double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}

static int tvs_cmp_float(const void *a, const void *b)
{
    float x = *(const float *)a, y = *(const float *)b;
    return (x > y) - (x < y);
}

static double tvs_shown_4g(double ns)
{
    char buf[64];
    snprintf(buf, sizeof buf, "%.4g", ns);
    return strtod(buf, NULL);
}

static id<MTLBuffer> tvs_alloc_shared(size_t bytes)
{
    size_t sz = bytes > 64u ? bytes : 64u;
    return [g_tvs_dev newBufferWithLength:sz
                                  options:MTLResourceStorageModeShared];
}

static inline bm_tda_buf tvs_buf(id<MTLBuffer> b)
{
    return (bm_tda_buf){(__bridge void *)b, 0u};
}

static bm_status tvs_wait_mps_cb(MPSCommandBuffer *mcb)
{
    const uint64_t sig = ++g_tvs_sig;
    [mcb encodeSignalEvent:g_tvs_ev value:sig];
    [mcb commit];
    const uint64_t t0 = bm_cpu_now_ns();
    while (g_tvs_ev.signaledValue < sig) {
        if (bm_cpu_now_ns() - t0 > TVS_SPIN_TIMEOUT_NS) {
            [mcb waitUntilCompleted];
            break;
        }
        __asm__ volatile("yield");
    }
    return mcb.status == MTLCommandBufferStatusError ? BM_ERR_GPU : BM_OK;
}

// ---------------------------------------------------------------------------
// MPSGraph Bundle Helpers (L1 / L0 / exL1 / exL0 + shared-event spin-wait)
// ---------------------------------------------------------------------------

typedef struct tvs_mps_bundle {
    MPSGraph *g;
    NSArray<MPSGraphTensor *> *feed_order;
    NSArray<MPSGraphTensor *> *target_order;
    MPSGraphExecutionDescriptor *ed_l1;
    MPSGraphExecutionDescriptor *ed_l0;
    MPSGraphExecutable *ex_l1;
    MPSGraphExecutable *ex_l0;
} tvs_mps_bundle;

typedef struct tvs_mps_args {
    NSDictionary<MPSGraphTensor *, MPSGraphTensorData *> *feeds;
    NSDictionary<MPSGraphTensor *, MPSGraphTensorData *> *results;
    NSArray<MPSGraphTensorData *> *ex_l1_in;
    NSArray<MPSGraphTensorData *> *ex_l1_out;
    NSArray<MPSGraphTensorData *> *ex_l0_in;
    NSArray<MPSGraphTensorData *> *ex_l0_out;
} tvs_mps_args;

static void tvs_mps_bundle_clear(tvs_mps_bundle *b)
{
    b->g = nil;
    b->feed_order = nil;
    b->target_order = nil;
    b->ed_l1 = nil;
    b->ed_l0 = nil;
    b->ex_l1 = nil;
    b->ex_l0 = nil;
}

static void tvs_mps_args_clear(tvs_mps_args *a)
{
    a->feeds = nil;
    a->results = nil;
    a->ex_l1_in = nil;
    a->ex_l1_out = nil;
    a->ex_l0_in = nil;
    a->ex_l0_out = nil;
}

static int tvs_bundle_compile(tvs_mps_bundle *b, MPSGraph *g,
                              NSArray<MPSGraphTensor *> *feeds,
                              NSArray<MPSGraphShapedType *> *feed_types,
                              NSArray<MPSGraphTensor *> *targets)
{
    tvs_mps_bundle_clear(b);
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
    MPSGraphDevice *mdev = [MPSGraphDevice deviceWithMTLDevice:g_tvs_dev];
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
        tvs_mps_bundle_clear(b);
        return 0;
    }
    if (b->ex_l1 == nil || b->ex_l0 == nil) {
        tvs_mps_bundle_clear(b);
        return 0;
    }
    return 1;
}

static int tvs_args_bind(tvs_mps_args *a, const tvs_mps_bundle *b,
                         NSArray<MPSGraphTensorData *> *feed_td,
                         NSArray<MPSGraphTensorData *> *target_td)
{
    tvs_mps_args_clear(a);
    NSMutableDictionary<MPSGraphTensor *, MPSGraphTensorData *> *fd =
        [NSMutableDictionary dictionaryWithCapacity:b->feed_order.count];
    for (NSUInteger i = 0u; i < b->feed_order.count; i++) {
        fd[b->feed_order[i]] = feed_td[i];
    }
    NSMutableDictionary<MPSGraphTensor *, MPSGraphTensorData *> *rd =
        [NSMutableDictionary dictionaryWithCapacity:b->target_order.count];
    for (NSUInteger i = 0u; i < b->target_order.count; i++) {
        rd[b->target_order[i]] = target_td[i];
    }
    a->feeds = fd;
    a->results = rd;
    NSMutableArray<MPSGraphTensorData *> *i1 = [NSMutableArray new];
    NSMutableArray<MPSGraphTensorData *> *o1 = [NSMutableArray new];
    NSMutableArray<MPSGraphTensorData *> *i0 = [NSMutableArray new];
    NSMutableArray<MPSGraphTensorData *> *o0 = [NSMutableArray new];
    for (MPSGraphTensor *t in b->ex_l1.feedTensors) {
        MPSGraphTensorData *td = fd[t];
        if (td == nil) return 0;
        [i1 addObject:td];
    }
    for (MPSGraphTensor *t in b->ex_l1.targetTensors) {
        MPSGraphTensorData *td = rd[t];
        if (td == nil) return 0;
        [o1 addObject:td];
    }
    for (MPSGraphTensor *t in b->ex_l0.feedTensors) {
        MPSGraphTensorData *td = fd[t];
        if (td == nil) return 0;
        [i0 addObject:td];
    }
    for (MPSGraphTensor *t in b->ex_l0.targetTensors) {
        MPSGraphTensorData *td = rd[t];
        if (td == nil) return 0;
        [o0 addObject:td];
    }
    a->ex_l1_in = i1; a->ex_l1_out = o1;
    a->ex_l0_in = i0; a->ex_l0_out = o0;
    return 1;
}

static bm_status tvs_run_bundle(const tvs_mps_bundle *b, const tvs_mps_args *a,
                                tvs_cand c)
{
    @autoreleasepool {
        MPSCommandBuffer *mcb =
            [MPSCommandBuffer commandBufferFromCommandQueue:g_tvs_q];
        if (mcb == nil) return BM_ERR_METAL;
        if (c == TC_MPSG_L1) {
            [b->g encodeToCommandBuffer:mcb
                                  feeds:a->feeds
                       targetOperations:nil
                      resultsDictionary:a->results
                    executionDescriptor:b->ed_l1];
        } else if (c == TC_MPSG_L0) {
            [b->g encodeToCommandBuffer:mcb
                                  feeds:a->feeds
                       targetOperations:nil
                      resultsDictionary:a->results
                    executionDescriptor:b->ed_l0];
        } else if (c == TC_MPSG_EX_L1) {
            [b->ex_l1 encodeToCommandBuffer:mcb
                                inputsArray:a->ex_l1_in
                               resultsArray:a->ex_l1_out
                        executionDescriptor:nil];
        } else {
            [b->ex_l0 encodeToCommandBuffer:mcb
                                inputsArray:a->ex_l0_in
                               resultsArray:a->ex_l0_out
                        executionDescriptor:nil];
        }
        return tvs_wait_mps_cb(mcb);
    }
}

// ---------------------------------------------------------------------------
// State Container & Clean OOM-Safe Teardown
// ---------------------------------------------------------------------------

typedef struct tvs_state {
    tvs_kind kind;
    tvs_cand base_cand;
    bm_gpu_tda *ctx;

    bm_tda_h0_params h0_p;
    bm_tda_rips_params rips_p;
    bm_tda_ph_params ph_p;
    bm_tda_cubical_params cub_p;
    bm_tda_vec_params vec_p;
    bm_tda_dist_params dist_bn_p;
    bm_tda_dist_params dist_w2_p;

    // Ours buffers
    id<MTLBuffer> in0, in1, in2;
    id<MTLBuffer> out0, out1, out2, out3, out4;

    // Base buffers (separate copies so ours & base never alias cache/memory)
    id<MTLBuffer> b_in0, b_in1, b_in2;
    id<MTLBuffer> b_out0, b_out1, b_out2, b_out3, b_out4;

    // Pre-allocated zero-malloc CPU scratch for 10-core GCD / Accelerate baselines
    void *base_ws;
    size_t base_ws_bytes;
    uint32_t ph_arena_cap;
    uint32_t cub_crit_cap;

    // MPSGraph bundle (Vectorize)
    int has_mps;
    tvs_mps_bundle mps_b;
    tvs_mps_args mps_a;
} tvs_state;

static void tvs_state_free(void *v)
{
    tvs_state *st = (tvs_state *)v;
    if (st == NULL) return;
    @autoreleasepool {
        if (st->ctx != NULL) bm_gpu_tda_free(st->ctx);
        free(st->base_ws);
        tvs_mps_args_clear(&st->mps_a);
        tvs_mps_bundle_clear(&st->mps_b);
        st->in0 = nil; st->in1 = nil; st->in2 = nil;
        st->out0 = nil; st->out1 = nil; st->out2 = nil; st->out3 = nil; st->out4 = nil;
        st->b_in0 = nil; st->b_in1 = nil; st->b_in2 = nil;
        st->b_out0 = nil; st->b_out1 = nil; st->b_out2 = nil; st->b_out3 = nil; st->b_out4 = nil;
        free(st);
    }
}

// ---------------------------------------------------------------------------
// Case 1 Baseline: Zero-Malloc 10-Core GCD Exact Prim H0 Persistence
// ---------------------------------------------------------------------------

static void base_h0_gcd_10c(const tvs_state *st)
{
    const uint32_t B = st->h0_p.batch;
    const uint32_t N = st->h0_p.n_points;
    const uint32_t D = st->h0_p.dim;
    const float *pts_all = (const float *)st->b_in0.contents;
    float *deaths_all = (float *)st->b_out0.contents;
    uint32_t *b0_all = (uint32_t *)st->b_out1.contents;
    uint8_t *ws = (uint8_t *)st->base_ws;
    const size_t stride_w = ((size_t)N * sizeof(float) + (size_t)N + 63u) & ~(size_t)63u;
    const uint32_t nt = B < TVS_CPU_THREADS ? B : TVS_CPU_THREADS;

    dispatch_apply(nt, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), ^(size_t tid) {
        uint32_t b0 = (uint32_t)((tid * B) / nt);
        uint32_t b1 = (uint32_t)(((tid + 1u) * B) / nt);
        float *md = (float *)(ws + tid * stride_w);
        uint8_t *in_t = (uint8_t *)(md + N);
        for (uint32_t b = b0; b < b1; b++) {
            const float *pts = pts_all + (size_t)b * N * D;
            float *dout = deaths_all + (size_t)b * (N - 1u);
            in_t[0] = 1u;
            md[0] = 0.0f;
            const float *p0 = pts;
            for (uint32_t v = 1u; v < N; v++) {
                in_t[v] = 0u;
                const float *pv = pts + (size_t)v * D;
                float s = 0.0f;
                for (uint32_t d = 0u; d < D; d++) {
                    float df = p0[d] - pv[d];
                    s += df * df;
                }
                md[v] = sqrtf(s);
            }
            for (uint32_t step = 0u; step + 1u < N; step++) {
                float bw = FLT_MAX;
                uint32_t best = 0u;
                for (uint32_t v = 1u; v < N; v++) {
                    if (!in_t[v] && md[v] < bw) {
                        bw = md[v];
                        best = v;
                    }
                }
                in_t[best] = 1u;
                dout[step] = bw;
                const float *pa = pts + (size_t)best * D;
                for (uint32_t v = 1u; v < N; v++) {
                    if (in_t[v]) continue;
                    const float *pv = pts + (size_t)v * D;
                    float s = 0.0f;
                    for (uint32_t d = 0u; d < D; d++) {
                        float df = pa[d] - pv[d];
                        s += df * df;
                    }
                    float dist = sqrtf(s);
                    if (dist < md[v]) md[v] = dist;
                }
            }
            qsort(dout, N - 1u, sizeof(float), tvs_cmp_float);
            b0_all[b] = 1u;
        }
    });
}

// ---------------------------------------------------------------------------
// Case 2 Baseline: Zero-Malloc 10-Core GCD Vietoris-Rips Clique Builder
// ---------------------------------------------------------------------------

typedef struct tvs_rips_edge {
    float diam;
    uint32_t u;
    uint32_t v;
} tvs_rips_edge;

typedef struct tvs_rips_tri {
    float diam;
    uint32_t i;
    uint32_t j;
    uint32_t k;
    uint32_t e0;
    uint32_t e1;
    uint32_t e2;
} tvs_rips_tri;

static int tvs_cmp_redge(const void *a, const void *b)
{
    const tvs_rips_edge *ea = (const tvs_rips_edge *)a;
    const tvs_rips_edge *eb = (const tvs_rips_edge *)b;
    if (ea->diam != eb->diam) return (ea->diam > eb->diam) - (ea->diam < eb->diam);
    if (ea->v != eb->v) return (ea->v > eb->v) - (ea->v < eb->v);
    return (ea->u > eb->u) - (ea->u < eb->u);
}

static int tvs_cmp_rtri(const void *a, const void *b)
{
    const tvs_rips_tri *ta = (const tvs_rips_tri *)a;
    const tvs_rips_tri *tb = (const tvs_rips_tri *)b;
    if (ta->diam != tb->diam) return (ta->diam > tb->diam) - (ta->diam < tb->diam);
    if (ta->k != tb->k) return (ta->k > tb->k) - (ta->k < tb->k);
    if (ta->j != tb->j) return (ta->j > tb->j) - (ta->j < tb->j);
    return (ta->i > tb->i) - (ta->i < tb->i);
}

static inline uint32_t tvs_find_nbr(const uint32_t *nbrs, uint32_t lo,
                                    uint32_t hi, uint32_t target)
{
    while (lo < hi) {
        uint32_t mid = lo + ((hi - lo) >> 1);
        uint32_t v = nbrs[mid];
        if (v == target) return mid;
        if (v < target) lo = mid + 1u;
        else hi = mid;
    }
    return TVS_NONE;
}

static void base_rips_gcd_10c(const tvs_state *st)
{
    const uint32_t N = st->rips_p.n_points;
    const uint32_t D = st->rips_p.dim;
    const float rmax = st->rips_p.max_radius;
    const float rmax2_hi = rmax * rmax * 1.00001f + 1e-12f;
    const uint32_t max_e = st->rips_p.max_edges;
    const float *pts = (const float *)st->b_in0.contents;
    uint32_t *counts_out = (uint32_t *)st->b_out0.contents;
    uint32_t *eb_out = (uint32_t *)st->b_out1.contents;
    float *ed_out = (float *)st->b_out2.contents;
    uint32_t *tb_out = (uint32_t *)st->b_out3.contents;
    float *td_out = (float *)st->b_out4.contents;

    // Pre-allocated layout in base_ws:
    // [row_off (N+1) u32][csr_nbr max_e u32][csr_d max_e f32][csr_eid max_e u32]
    // [edges max_e tvs_rips_edge][tri_off (max_e+1) u32][tris max_f tvs_rips_tri]
    uint8_t *p = (uint8_t *)st->base_ws;
    uint32_t *row_off = (uint32_t *)p;
    p += ((size_t)(N + 1u) * sizeof(uint32_t) + 15u) & ~(size_t)15u;
    uint32_t *csr_nbr = (uint32_t *)p;
    p += ((size_t)max_e * sizeof(uint32_t) + 15u) & ~(size_t)15u;
    float *csr_d = (float *)p;
    p += ((size_t)max_e * sizeof(float) + 15u) & ~(size_t)15u;
    uint32_t *csr_eid = (uint32_t *)p;
    p += ((size_t)max_e * sizeof(uint32_t) + 15u) & ~(size_t)15u;
    tvs_rips_edge *edges = (tvs_rips_edge *)p;
    p += ((size_t)max_e * sizeof(tvs_rips_edge) + 15u) & ~(size_t)15u;
    uint32_t *tri_off = (uint32_t *)p;
    p += ((size_t)(max_e + 1u) * sizeof(uint32_t) + 15u) & ~(size_t)15u;
    tvs_rips_tri *tris = (tvs_rips_tri *)p;

    const uint32_t nt = N < TVS_CPU_THREADS ? N : TVS_CPU_THREADS;
    // Pass 1: CSR degrees
    dispatch_apply(nt, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), ^(size_t tid) {
        for (uint32_t i = (uint32_t)tid; i < N; i += nt) {
            const float *pi = pts + (size_t)i * D;
            uint32_t deg = 0u;
            for (uint32_t j = i + 1u; j < N; j++) {
                const float *pj = pts + (size_t)j * D;
                float s = 0.0f;
                for (uint32_t d = 0u; d < D; d++) {
                    float df = pi[d] - pj[d];
                    s = fmaf(df, df, s);
                }
                if (s <= rmax2_hi && sqrtf(s) <= rmax) deg++;
            }
            row_off[i] = deg;
        }
    });
    uint32_t E = 0u;
    for (uint32_t i = 0u; i < N; i++) {
        uint32_t d = row_off[i];
        row_off[i] = E;
        E += d;
    }
    row_off[N] = E;

    // Pass 2: Fill CSR & edge list
    dispatch_apply(nt, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), ^(size_t tid) {
        for (uint32_t i = (uint32_t)tid; i < N; i += nt) {
            const float *pi = pts + (size_t)i * D;
            uint32_t pos = row_off[i];
            for (uint32_t j = i + 1u; j < N; j++) {
                const float *pj = pts + (size_t)j * D;
                float s = 0.0f;
                for (uint32_t d = 0u; d < D; d++) {
                    float df = pi[d] - pj[d];
                    s = fmaf(df, df, s);
                }
                if (s <= rmax2_hi) {
                    float dist = sqrtf(s);
                    if (dist <= rmax) {
                        csr_nbr[pos] = j;
                        csr_d[pos] = dist;
                        edges[pos] = (tvs_rips_edge){dist, i, j};
                        pos++;
                    }
                }
            }
        }
    });

    qsort(edges, E, sizeof(tvs_rips_edge), tvs_cmp_redge);
    for (uint32_t e = 0u; e < E; e++) {
        uint32_t u = edges[e].u, v = edges[e].v;
        eb_out[e * 2u + 0u] = u;
        eb_out[e * 2u + 1u] = v;
        ed_out[e] = edges[e].diam;
        uint32_t pos = tvs_find_nbr(csr_nbr, row_off[u], row_off[u + 1u], v);
        if (pos != TVS_NONE) csr_eid[pos] = e;
    }

    // Pass 3: Count triangles per edge in parallel
    dispatch_apply(nt, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), ^(size_t tid) {
        for (uint32_t e = (uint32_t)tid; e < E; e += nt) {
            uint32_t u = edges[e].u, v = edges[e].v;
            uint32_t a = row_off[u], ae = row_off[u + 1u];
            uint32_t b = row_off[v], be = row_off[v + 1u];
            uint32_t cnt = 0u;
            while (a < ae && b < be) {
                uint32_t ka = csr_nbr[a], kb = csr_nbr[b];
                if (ka == kb) { cnt++; a++; b++; }
                else if (ka < kb) a++;
                else b++;
            }
            tri_off[e] = cnt;
        }
    });
    uint32_t F = 0u;
    for (uint32_t e = 0u; e < E; e++) {
        uint32_t c = tri_off[e];
        tri_off[e] = F;
        F += c;
    }
    tri_off[E] = F;

    // Pass 4: Emit triangles in parallel
    dispatch_apply(nt, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), ^(size_t tid) {
        for (uint32_t e = (uint32_t)tid; e < E; e += nt) {
            uint32_t u = edges[e].u, v = edges[e].v;
            float duv = edges[e].diam;
            uint32_t a = row_off[u], ae = row_off[u + 1u];
            uint32_t b = row_off[v], be = row_off[v + 1u];
            uint32_t pos = tri_off[e];
            while (a < ae && b < be) {
                uint32_t ka = csr_nbr[a], kb = csr_nbr[b];
                if (ka == kb) {
                    float d = duv;
                    if (csr_d[a] > d) d = csr_d[a];
                    if (csr_d[b] > d) d = csr_d[b];
                    uint32_t e0 = e, e1 = csr_eid[a], e2 = csr_eid[b];
                    if (e0 > e1) { uint32_t t = e0; e0 = e1; e1 = t; }
                    if (e1 > e2) { uint32_t t = e1; e1 = e2; e2 = t; }
                    if (e0 > e1) { uint32_t t = e0; e0 = e1; e1 = t; }
                    tris[pos++] = (tvs_rips_tri){d, u, v, ka, e0, e1, e2};
                    a++; b++;
                } else if (ka < kb) a++;
                else b++;
            }
        }
    });

    qsort(tris, F, sizeof(tvs_rips_tri), tvs_cmp_rtri);
    for (uint32_t f = 0u; f < F; f++) {
        tb_out[f * 3u + 0u] = tris[f].e0;
        tb_out[f * 3u + 1u] = tris[f].e1;
        tb_out[f * 3u + 2u] = tris[f].e2;
        td_out[f] = tris[f].diam;
    }
    counts_out[0] = N;
    counts_out[1] = E;
    counts_out[2] = F;
}

// ---------------------------------------------------------------------------
// Case 3 Baseline: Zero-Malloc 10-Core GCD Ripser-Style F2 Boundary Reducer
// ---------------------------------------------------------------------------

static inline uint32_t tvs_uf_find(uint32_t *par, uint32_t x)
{
    uint32_t r = x;
    while (par[r] != r) r = par[r];
    while (par[x] != r) { uint32_t nx = par[x]; par[x] = r; x = nx; }
    return r;
}

static void base_ph_gcd_10c(const tvs_state *st)
{
    const uint32_t V = st->ph_p.n_verts;
    const uint32_t E = st->ph_p.n_edges;
    const uint32_t F = st->ph_p.n_tris;
    const uint32_t *eb = (const uint32_t *)st->b_in0.contents;
    const uint32_t *tb = (const uint32_t *)st->b_in1.contents;
    uint32_t *betti_out = (uint32_t *)st->b_out0.contents;
    uint32_t *pc_out = (uint32_t *)st->b_out1.contents;
    uint32_t *h0_out = (uint32_t *)st->b_out2.contents;
    uint32_t *h1_out = (uint32_t *)st->b_out3.contents;

    // Pre-allocated zero-malloc layout in base_ws (Ripser Bottom-Up Cohomology):
    // [par V u32][clr_e E u8][max_face F u32][min_cof E u32][deg_u E u32]
    // [col_off E u32][col_len E u32][csr_cur E u32][piv F u32][pair_f F u32]
    // [arena acap u32][tmp1 F u32][tmp2 F u32]
    uint8_t *p = (uint8_t *)st->base_ws;
    uint32_t *par = (uint32_t *)p; p += ((size_t)V * 4u + 15u) & ~(size_t)15u;
    uint8_t *clr_e = p; p += ((size_t)E + 15u) & ~(size_t)15u;
    uint32_t *max_face = (uint32_t *)p; p += ((size_t)F * 4u + 15u) & ~(size_t)15u;
    uint32_t *min_cof = (uint32_t *)p; p += ((size_t)E * 4u + 15u) & ~(size_t)15u;
    uint32_t *deg_u = (uint32_t *)p; p += ((size_t)E * 4u + 15u) & ~(size_t)15u;
    uint32_t *col_off = (uint32_t *)p; p += ((size_t)E * 4u + 15u) & ~(size_t)15u;
    uint32_t *col_len = (uint32_t *)p; p += ((size_t)E * 4u + 15u) & ~(size_t)15u;
    uint32_t *csr_cur = (uint32_t *)p; p += ((size_t)E * 4u + 15u) & ~(size_t)15u;
    uint32_t *piv = (uint32_t *)p; p += ((size_t)F * 4u + 15u) & ~(size_t)15u;
    uint32_t *pair_f = (uint32_t *)p; p += ((size_t)F * 4u + 15u) & ~(size_t)15u;
    uint32_t *arena = (uint32_t *)p;
    p += ((size_t)st->ph_arena_cap * 4u + 15u) & ~(size_t)15u;
    uint32_t *tmp1 = (uint32_t *)p;
    uint32_t *tmp2 = tmp1 + F;

    const uint32_t nt = TVS_CPU_THREADS;
    // 1. Parallel init + H0 Elder-Rule Union-Find -> marks death edges in clr_e
    dispatch_apply(nt, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), ^(size_t tid) {
        uint32_t v0 = (uint32_t)((tid * V) / nt), v1 = (uint32_t)(((tid + 1u) * V) / nt);
        for (uint32_t v = v0; v < v1; v++) par[v] = v;
        uint32_t e0 = (uint32_t)((tid * E) / nt), e1 = (uint32_t)(((tid + 1u) * E) / nt);
        for (uint32_t e = e0; e < e1; e++) {
            clr_e[e] = 0u;
            min_cof[e] = TVS_NONE;
            deg_u[e] = 0u;
            col_len[e] = 0u;
        }
        uint32_t f0 = (uint32_t)((tid * F) / nt), f1 = (uint32_t)(((tid + 1u) * F) / nt);
        for (uint32_t f = f0; f < f1; f++) {
            piv[f] = TVS_NONE;
            pair_f[f] = TVS_NONE;
            uint32_t a = tb[f * 3u + 0u], b = tb[f * 3u + 1u], c = tb[f * 3u + 2u];
            uint32_t mx = a > b ? a : b;
            if (c > mx) mx = c;
            max_face[f] = mx;
        }
    });

    uint32_t n_h0 = 0u;
    for (uint32_t e = 0u; e < E; e++) {
        uint32_t u = eb[e * 2u + 0u], v = eb[e * 2u + 1u];
        uint32_t ru = tvs_uf_find(par, u), rv = tvs_uf_find(par, v);
        if (ru == rv) continue;
        uint32_t older = ru < rv ? ru : rv;
        uint32_t younger = ru < rv ? rv : ru;
        par[younger] = older;
        clr_e[e] = 1u;
        h0_out[n_h0 * 2u + 0u] = younger;
        h0_out[n_h0 * 2u + 1u] = e;
        n_h0++;
    }

    // 2. Build d^1 = d_2^perp CSR for non-cleared edges (u = (E-1)-r, v = (F-1)-f)
    for (uint32_t f = 0u; f < F; f++) {
        for (uint32_t j = 0u; j < 3u; j++) {
            uint32_t r = tb[f * 3u + j];
            if (min_cof[r] == TVS_NONE) min_cof[r] = f;
            if (!clr_e[r]) deg_u[(E - 1u) - r]++;
        }
    }
    uint32_t head = 0u;
    for (uint32_t u = 0u; u < E; u++) {
        col_off[u] = head;
        csr_cur[u] = head;
        col_len[u] = deg_u[u];
        head += deg_u[u];
    }
    for (uint32_t f = 0u; f < F; f++) {
        uint32_t v = (F - 1u) - f;
        for (uint32_t j = 0u; j < 3u; j++) {
            uint32_t r = tb[f * 3u + j];
            if (!clr_e[r]) {
                uint32_t u = (E - 1u) - r;
                arena[csr_cur[u]++] = v;
            }
        }
    }

    // 3. Parallel per-column sort & Bauer apparent-pair commit
    dispatch_apply(nt, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), ^(size_t tid) {
        uint32_t u0 = (uint32_t)((tid * E) / nt), u1 = (uint32_t)(((tid + 1u) * E) / nt);
        for (uint32_t u = u0; u < u1; u++) {
            uint32_t len = col_len[u];
            if (len == 0u) continue;
            uint32_t off = col_off[u];
            // Inserted in ascending f => strictly descending v! Reverse in-place!
            for (uint32_t a = 0u, b = len - 1u; a < b; a++, b--) {
                uint32_t t = arena[off + a];
                arena[off + a] = arena[off + b];
                arena[off + b] = t;
            }
            uint32_t r = (E - 1u) - u;
            uint32_t f = min_cof[r];
            if (f != TVS_NONE && max_face[f] == r) {
                uint32_t v = (F - 1u) - f;
                piv[v] = u;
                pair_f[f] = r;
            }
        }
    });

    // 4. Reduce remaining active cohomology columns u = 0..E-1
    for (uint32_t u = 0u; u < E; u++) {
        uint32_t len = col_len[u];
        if (len == 0u) continue;
        uint32_t off = col_off[u];
        uint32_t low0 = arena[off + len - 1u];
        if (piv[low0] == u) continue;
        memcpy(tmp1, arena + off, (size_t)len * sizeof(uint32_t));
        uint32_t *cur = tmp1, *nxt = tmp2;
        while (len > 0u) {
            uint32_t low = cur[len - 1u];
            uint32_t pcol = piv[low];
            if (pcol == TVS_NONE) {
                piv[low] = u;
                uint32_t orig_r = (E - 1u) - u;
                uint32_t orig_f = (F - 1u) - low;
                pair_f[orig_f] = orig_r;
                if (head + len <= st->ph_arena_cap) {
                    col_off[u] = head;
                    col_len[u] = len;
                    memcpy(arena + head, cur, (size_t)len * sizeof(uint32_t));
                    head += len;
                } else {
                    col_len[u] = 0u;
                }
                break;
            }
            const uint32_t *pc = arena + col_off[pcol];
            uint32_t plen = col_len[pcol];
            uint32_t ia = 0u, ib = 0u, k = 0u;
            while (ia < len && ib < plen) {
                uint32_t va = cur[ia], vb = pc[ib];
                if (va < vb) { nxt[k++] = va; ia++; }
                else if (vb < va) { nxt[k++] = vb; ib++; }
                else { ia++; ib++; }
            }
            while (ia < len) nxt[k++] = cur[ia++];
            while (ib < plen) nxt[k++] = pc[ib++];
            uint32_t *sw = cur; cur = nxt; nxt = sw;
            len = k;
        }
        if (len == 0u) col_len[u] = 0u;
    }

    uint32_t n_h1 = 0u;
    for (uint32_t f = 0u; f < F; f++) {
        if (pair_f[f] != TVS_NONE) {
            h1_out[n_h1 * 2u + 0u] = pair_f[f];
            h1_out[n_h1 * 2u + 1u] = f;
            n_h1++;
        }
    }

    betti_out[0] = V - n_h0;
    betti_out[1] = (E - n_h0) - n_h1;
    betti_out[2] = F - n_h1;
    pc_out[0] = n_h0;
    pc_out[1] = n_h1;
    pc_out[2] = 0u;
}

// ---------------------------------------------------------------------------
// Case 4 Baseline: Zero-Malloc 10-Core GCD 3D Robins-Wood-Sheppard Morse PH
// ---------------------------------------------------------------------------

typedef struct tvs_cub_crit {
    float val;
    uint32_t vid;
    uint32_t x, y, z;
    uint8_t m;
} tvs_cub_crit;

typedef struct tvs_bar2 {
    float b, d;
} tvs_bar2;

static const int8_t k_tvs_dx[27] = {
    -1, 0, 1, -1, 0, 1, -1, 0, 1,
    -1, 0, 1, -1, 0, 1, -1, 0, 1,
    -1, 0, 1, -1, 0, 1, -1, 0, 1
};
static const int8_t k_tvs_dy[27] = {
    -1, -1, -1, 0, 0, 0, 1, 1, 1,
    -1, -1, -1, 0, 0, 0, 1, 1, 1,
    -1, -1, -1, 0, 0, 0, 1, 1, 1
};
static const int8_t k_tvs_dz[27] = {
    -1, -1, -1, -1, -1, -1, -1, -1, -1,
     0,  0,  0,  0,  0,  0,  0,  0,  0,
     1,  1,  1,  1,  1,  1,  1,  1,  1
};
static const uint8_t k_tvs_dim[27] = {
    3, 2, 3, 2, 1, 2, 3, 2, 3,
    2, 1, 2, 1, 0, 1, 2, 1, 2,
    3, 2, 3, 2, 1, 2, 3, 2, 3
};

static inline uint32_t tvs_lm(int dx, int dy, int dz)
{
    return (uint32_t)((dz + 1) * 9 + (dy + 1) * 3 + (dx + 1));
}

static inline uint32_t tvs_cf_mask(uint32_t m)
{
    int dx = k_tvs_dx[m], dy = k_tvs_dy[m], dz = k_tvs_dz[m];
    uint32_t mask = 0u;
    if (dx != 0) mask |= 1u << tvs_lm(0, dy, dz);
    if (dy != 0) mask |= 1u << tvs_lm(dx, 0, dz);
    if (dz != 0) mask |= 1u << tvs_lm(dx, dy, 0);
    return mask;
}

static inline uint32_t tvs_cc_mask(uint32_t m)
{
    int dx = k_tvs_dx[m], dy = k_tvs_dy[m], dz = k_tvs_dz[m];
    uint32_t mask = 0u;
    if (dx == 0) mask |= (1u << tvs_lm(-1, dy, dz)) | (1u << tvs_lm(1, dy, dz));
    if (dy == 0) mask |= (1u << tvs_lm(dx, -1, dz)) | (1u << tvs_lm(dx, 1, dz));
    if (dz == 0) mask |= (1u << tvs_lm(dx, dy, -1)) | (1u << tvs_lm(dx, dy, 1));
    return mask;
}

static inline uint8_t tvs_m_dir6(uint32_t m)
{
    if (m == 12u) return 0u;
    if (m == 14u) return 1u;
    if (m == 10u) return 2u;
    if (m == 16u) return 3u;
    if (m == 4u) return 4u;
    return 5u;
}

static int tvs_cmp_ccrit_asc(const void *a, const void *b)
{
    const tvs_cub_crit *ca = (const tvs_cub_crit *)a;
    const tvs_cub_crit *cb = (const tvs_cub_crit *)b;
    if (ca->val != cb->val) return (ca->val > cb->val) - (ca->val < cb->val);
    if (ca->vid != cb->vid) return (ca->vid > cb->vid) - (ca->vid < cb->vid);
    return (int)ca->m - (int)cb->m;
}

static int tvs_cmp_ccrit_desc(const void *a, const void *b)
{
    return tvs_cmp_ccrit_asc(b, a);
}

static int tvs_cmp_bar2(const void *a, const void *b)
{
    const tvs_bar2 *ba = (const tvs_bar2 *)a;
    const tvs_bar2 *bb = (const tvs_bar2 *)b;
    if (ba->d != bb->d) return (ba->d > bb->d) - (ba->d < bb->d);
    return (ba->b > bb->b) - (ba->b < bb->b);
}

static uint32_t tvs_trace_steep(const uint8_t *steep, uint32_t v,
                                uint32_t nx, uint32_t plane)
{
    for (;;) {
        uint8_t d = steep[v];
        if (d >= 6u) return v;
        if (d == 0u) v -= 1u;
        else if (d == 1u) v += 1u;
        else if (d == 2u) v -= nx;
        else if (d == 3u) v += nx;
        else if (d == 4u) v -= plane;
        else v += plane;
    }
}

static uint32_t tvs_trace_dual(const uint8_t *dual_dir, uint32_t cx,
                               uint32_t cy, uint32_t cz,
                               uint32_t dnx, uint32_t dny, uint32_t dnz)
{
    for (;;) {
        uint32_t cid = (cz * dny + cy) * dnx + cx;
        uint8_t d = dual_dir[cid];
        if (d >= 6u) return cid;
        if (d == 0u) { if (cx == 0u) return TVS_NONE; cx--; }
        else if (d == 1u) { if (cx + 1u >= dnx) return TVS_NONE; cx++; }
        else if (d == 2u) { if (cy == 0u) return TVS_NONE; cy--; }
        else if (d == 3u) { if (cy + 1u >= dny) return TVS_NONE; cy++; }
        else if (d == 4u) { if (cz == 0u) return TVS_NONE; cz--; }
        else { if (cz + 1u >= dnz) return TVS_NONE; cz++; }
    }
}

static void base_cubical_gcd_10c(const tvs_state *st)
{
    const uint32_t nx = st->cub_p.nx, ny = st->cub_p.ny, nz = st->cub_p.nz;
    const uint32_t plane = nx * ny;
    const uint32_t V = nx * ny * nz;
    const uint32_t is3d = (nz >= 2u);
    const uint32_t dnx = nx - 1u, dny = ny - 1u, dnz = is3d ? (nz - 1u) : 1u;
    const uint32_t n_dual = dnx * dny * dnz;
    const float *field = (const float *)st->b_in0.contents;
    uint32_t *crit_out = (uint32_t *)st->b_out0.contents;
    uint32_t *pair_out = (uint32_t *)st->b_out1.contents;
    float *h0_out = (float *)st->b_out2.contents;
    float *hdual_out = (float *)st->b_out3.contents;
    const uint32_t ccap = st->cub_crit_cap;

    // Pre-allocated zero-malloc layout in base_ws:
    // [steep_dir V u8][dual_dir n_dual u8][vid_to_c0 V u32][cid_to_top n_dual u32]
    // [crit0 ccap][crit1 ccap][crit2 ccap][crit3 ccap]
    // [par (ccap+1) u32][bars ccap tvs_bar2]
    // [tl_cnt 10*4 u32][tl_c 10*4*tl_cap tvs_cub_crit]
    const uint32_t tl_cap = ccap / 4u + 64u;
    uint8_t *p = (uint8_t *)st->base_ws;
    uint8_t *steep_dir = p; p += ((size_t)V + 15u) & ~(size_t)15u;
    uint8_t *dual_dir = p; p += ((size_t)n_dual + 15u) & ~(size_t)15u;
    uint32_t *vid_to_c0 = (uint32_t *)p; p += ((size_t)V * 4u + 15u) & ~(size_t)15u;
    uint32_t *cid_to_top = (uint32_t *)p; p += ((size_t)n_dual * 4u + 15u) & ~(size_t)15u;
    tvs_cub_crit *crit[4];
    for (int d = 0; d < 4; d++) {
        crit[d] = (tvs_cub_crit *)p;
        p += ((size_t)ccap * sizeof(tvs_cub_crit) + 15u) & ~(size_t)15u;
    }
    uint32_t *par = (uint32_t *)p; p += ((size_t)(ccap + 1u) * 4u + 15u) & ~(size_t)15u;
    tvs_bar2 *bars = (tvs_bar2 *)p; p += ((size_t)ccap * sizeof(tvs_bar2) + 15u) & ~(size_t)15u;
    uint32_t *tl_cnt = (uint32_t *)p; p += ((size_t)TVS_CPU_THREADS * 4u * 4u + 15u) & ~(size_t)15u;
    tvs_cub_crit *tl_buf = (tvs_cub_crit *)p;

    const uint32_t nt = TVS_CPU_THREADS;
    memset(tl_cnt, 0, (size_t)nt * 4u * sizeof(uint32_t));

    // Pass 1: 10-core GCD parallel Robins-Wood-Sheppard ProcessLowerStars
    dispatch_apply(nt, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), ^(size_t tid) {
        const uint32_t v0 = (uint32_t)((tid * V) / nt);
        const uint32_t v1 = (uint32_t)(((tid + 1u) * V) / nt);
        uint32_t *lc = tl_cnt + tid * 4u;
        tvs_cub_crit *lbuf = tl_buf + tid * 4u * tl_cap;
        const int dz_lo = is3d ? -1 : 0, dz_hi = is3d ? 1 : 0;

        for (uint32_t vid = v0; vid < v1; vid++) {
            uint32_t z = vid / plane, rem = vid - z * plane, y = rem / nx, x = rem - y * nx;
            float fv = field[vid];
            uint32_t in_L = (1u << 13);
            uint32_t ledges = 0u;
            float nf[27];
            uint32_t nv[27];
            for (int dz = dz_lo; dz <= dz_hi; dz++) {
                int gz = (int)z + dz;
                if (gz < 0 || gz >= (int)nz) continue;
                for (int dy = -1; dy <= 1; dy++) {
                    int gy = (int)y + dy;
                    if (gy < 0 || gy >= (int)ny) continue;
                    for (int dx = -1; dx <= 1; dx++) {
                        if (dx == 0 && dy == 0 && dz == 0) continue;
                        int gx = (int)x + dx;
                        if (gx < 0 || gx >= (int)nx) continue;
                        uint32_t m = tvs_lm(dx, dy, dz);
                        uint32_t nid = (uint32_t)gz * plane + (uint32_t)gy * nx + (uint32_t)gx;
                        float fn = field[nid];
                        nf[m] = fn; nv[m] = nid;
                        if (fn < fv || (fn == fv && nid < vid)) {
                            uint32_t bit = 1u << m;
                            in_L |= bit;
                            if (k_tvs_dim[m] == 1u) ledges |= bit;
                        }
                    }
                }
            }
            for (uint32_t m = 0u; m < 27u; m++) {
                if (k_tvs_dim[m] == 2u && ((in_L & (1u << m)) != 0u)) {
                    uint32_t f2 = tvs_cf_mask(m);
                    if ((in_L & f2) != f2) in_L &= ~(1u << m);
                }
            }
            if (is3d) {
                for (uint32_t m = 0u; m < 27u; m++) {
                    if (k_tvs_dim[m] == 3u && ((in_L & (1u << m)) != 0u)) {
                        uint32_t f3 = tvs_cf_mask(m);
                        if ((in_L & f3) != f3) in_L &= ~(1u << m);
                    }
                }
            }

            uint8_t pair_of[27];
            for (int i = 0; i < 27; i++) pair_of[i] = 255u;
            uint32_t cm = 0u;
            uint8_t sdir = 6u;

            if (ledges == 0u) {
                cm = (1u << 13);
            } else {
                uint8_t rk[27];
                uint32_t l_no0 = in_L & ~(1u << 13);
                for (uint32_t t1 = l_no0; t1 != 0u; t1 &= t1 - 1u) {
                    uint32_t a = (uint32_t)__builtin_ctz(t1);
                    uint8_t r = 0u;
                    float fa = nf[a]; uint32_t va = nv[a];
                    for (uint32_t t2 = l_no0; t2 != 0u; t2 &= t2 - 1u) {
                        uint32_t b = (uint32_t)__builtin_ctz(t2);
                        if (nf[b] < fa || (nf[b] == fa && nv[b] < va)) r++;
                    }
                    rk[a] = r;
                }
                uint32_t key[27];
                for (uint32_t t1 = l_no0; t1 != 0u; t1 &= t1 - 1u) {
                    uint32_t m = (uint32_t)__builtin_ctz(t1);
                    uint32_t dm = k_tvs_dim[m];
                    if (dm == 1u) {
                        key[m] = ((uint32_t)(rk[m] + 1u) << 20) | 1u;
                    } else if (dm == 2u) {
                        int sx = k_tvs_dx[m], sy = k_tvs_dy[m], sz = k_tvs_dz[m];
                        uint32_t r0 = rk[m], r1, r2;
                        if (sx == 0) { r1 = rk[tvs_lm(0, sy, 0)]; r2 = rk[tvs_lm(0, 0, sz)]; }
                        else if (sy == 0) { r1 = rk[tvs_lm(sx, 0, 0)]; r2 = rk[tvs_lm(0, 0, sz)]; }
                        else { r1 = rk[tvs_lm(sx, 0, 0)]; r2 = rk[tvs_lm(0, sy, 0)]; }
                        if (r0 < r1) { uint32_t t = r0; r0 = r1; r1 = t; }
                        if (r1 < r2) { uint32_t t = r1; r1 = r2; r2 = t; }
                        if (r0 < r1) { uint32_t t = r0; r0 = r1; r1 = t; }
                        key[m] = ((r0 + 1u) << 20) | ((r1 + 1u) << 15) | ((r2 + 1u) << 10) | 2u;
                    } else {
                        int sx = k_tvs_dx[m], sy = k_tvs_dy[m], sz = k_tvs_dz[m];
                        uint32_t vs[7] = {
                            rk[m], rk[tvs_lm(sx, sy, 0)], rk[tvs_lm(sx, 0, sz)], rk[tvs_lm(0, sy, sz)],
                            rk[tvs_lm(sx, 0, 0)], rk[tvs_lm(0, sy, 0)], rk[tvs_lm(0, 0, sz)]
                        };
                        for (int a = 0; a < 4; a++) {
                            for (int b = a + 1; b < 7; b++) {
                                if (vs[b] > vs[a]) { uint32_t t = vs[a]; vs[a] = vs[b]; vs[b] = t; }
                            }
                        }
                        key[m] = ((vs[0] + 1u) << 20) | ((vs[1] + 1u) << 15) |
                                 ((vs[2] + 1u) << 10) | ((vs[3] + 1u) << 5) | 3u;
                    }
                }
                uint32_t delta = 0u, bk = TVS_NONE;
                for (uint32_t t1 = ledges; t1 != 0u; t1 &= t1 - 1u) {
                    uint32_t e = (uint32_t)__builtin_ctz(t1);
                    if (key[e] < bk) { bk = key[e]; delta = e; }
                }
                uint32_t res = (1u << 13) | (1u << delta);
                pair_of[13] = (uint8_t)delta;
                pair_of[delta] = 13u;
                sdir = tvs_m_dir6(delta);
                uint32_t pq0 = ledges & ~(1u << delta), pq1 = 0u;
                for (uint32_t t1 = tvs_cc_mask(delta) & in_L; t1 != 0u; t1 &= t1 - 1u) {
                    uint32_t b = (uint32_t)__builtin_ctz(t1);
                    if (__builtin_popcount(tvs_cf_mask(b) & in_L & ~res) == 1) pq1 |= (1u << b);
                }
                while ((pq1 | pq0) != 0u) {
                    while (pq1 != 0u) {
                        uint32_t al = 0u, ak = TVS_NONE;
                        for (uint32_t t1 = pq1; t1 != 0u; t1 &= t1 - 1u) {
                            uint32_t c = (uint32_t)__builtin_ctz(t1);
                            if (key[c] < ak) { ak = key[c]; al = c; }
                        }
                        pq1 &= ~(1u << al);
                        if ((res & (1u << al)) != 0u) continue;
                        uint32_t unp = tvs_cf_mask(al) & in_L & ~res;
                        int cnt = __builtin_popcount(unp);
                        if (cnt == 0) pq0 |= (1u << al);
                        else if (cnt == 1) {
                            uint32_t tau = (uint32_t)__builtin_ctz(unp);
                            res |= (1u << tau) | (1u << al);
                            pq0 &= ~(1u << tau);
                            pair_of[tau] = (uint8_t)al;
                            pair_of[al] = (uint8_t)tau;
                            uint32_t cofs = (tvs_cc_mask(tau) | tvs_cc_mask(al)) & in_L & ~res;
                            for (uint32_t t1 = cofs; t1 != 0u; t1 &= t1 - 1u) {
                                uint32_t b = (uint32_t)__builtin_ctz(t1);
                                if (__builtin_popcount(tvs_cf_mask(b) & in_L & ~res) == 1) pq1 |= (1u << b);
                            }
                        }
                    }
                    if (pq0 != 0u) {
                        uint32_t ga = 0u, gk = TVS_NONE;
                        for (uint32_t t1 = pq0; t1 != 0u; t1 &= t1 - 1u) {
                            uint32_t c = (uint32_t)__builtin_ctz(t1);
                            if (key[c] < gk) { gk = key[c]; ga = c; }
                        }
                        pq0 &= ~(1u << ga);
                        if ((res & (1u << ga)) != 0u) continue;
                        res |= (1u << ga); cm |= (1u << ga);
                        uint32_t cofs = tvs_cc_mask(ga) & in_L & ~res;
                        for (uint32_t t1 = cofs; t1 != 0u; t1 &= t1 - 1u) {
                            uint32_t b = (uint32_t)__builtin_ctz(t1);
                            if (__builtin_popcount(tvs_cf_mask(b) & in_L & ~res) == 1) pq1 |= (1u << b);
                        }
                    }
                }
            }

            steep_dir[vid] = sdir;
            for (uint32_t t1 = cm; t1 != 0u; t1 &= t1 - 1u) {
                uint32_t m = (uint32_t)__builtin_ctz(t1);
                uint32_t dm = k_tvs_dim[m];
                if (lc[dm] < tl_cap) {
                    lbuf[dm * tl_cap + lc[dm]] = (tvs_cub_crit){fv, vid, x, y, z, (uint8_t)m};
                }
                lc[dm]++;
            }
            if (!is3d) {
                static const uint32_t m2s[4] = {9u, 11u, 15u, 17u};
                for (int qi = 0; qi < 4; qi++) {
                    uint32_t m = m2s[qi];
                    if ((cm & (1u << m)) == 0u && pair_of[m] == 255u) continue;
                    int sx = k_tvs_dx[m], sy = k_tvs_dy[m];
                    uint32_t cx = sx < 0 ? x - 1u : x, cy = sy < 0 ? y - 1u : y;
                    uint32_t cid = cy * dnx + cx;
                    if ((cm & (1u << m)) != 0u) dual_dir[cid] = 6u;
                    else {
                        uint32_t p1 = pair_of[m];
                        dual_dir[cid] = (uint8_t)((k_tvs_dx[p1] != 0) ? (sy > 0 ? 2u : 3u)
                                                                      : (sx > 0 ? 0u : 1u));
                    }
                }
            } else {
                static const uint32_t m3s[8] = {0u, 2u, 6u, 8u, 18u, 20u, 24u, 26u};
                for (int qi = 0; qi < 8; qi++) {
                    uint32_t m = m3s[qi];
                    if ((cm & (1u << m)) == 0u && pair_of[m] == 255u) continue;
                    int sx = k_tvs_dx[m], sy = k_tvs_dy[m], sz = k_tvs_dz[m];
                    uint32_t cx = sx < 0 ? x - 1u : x, cy = sy < 0 ? y - 1u : y, cz = sz < 0 ? z - 1u : z;
                    uint32_t cid = (cz * dny + cy) * dnx + cx;
                    if ((cm & (1u << m)) != 0u) dual_dir[cid] = 6u;
                    else {
                        uint32_t p2 = pair_of[m];
                        dual_dir[cid] = (uint8_t)((k_tvs_dx[p2] == 0) ? (sx > 0 ? 0u : 1u)
                                                  : ((k_tvs_dy[p2] == 0) ? (sy > 0 ? 2u : 3u)
                                                                         : (sz > 0 ? 4u : 5u)));
                    }
                }
            }
        }
    });

    // Merge per-thread critical lists
    uint32_t ctot[4] = {0u, 0u, 0u, 0u};
    for (int d = 0; d < 4; d++) {
        for (uint32_t t = 0u; t < nt; t++) {
            uint32_t cnt = tl_cnt[t * 4u + (uint32_t)d];
            if (cnt > tl_cap) cnt = tl_cap;
            if (ctot[d] + cnt <= ccap) {
                memcpy(crit[d] + ctot[d], tl_buf + (t * 4u + (uint32_t)d) * tl_cap,
                       (size_t)cnt * sizeof(tvs_cub_crit));
            }
            ctot[d] += cnt;
        }
        crit_out[d] = ctot[d];
    }

    // Pass 2: H0 merge tree via steepest descent on sparse critical 0/1-cells
    uint32_t n_h0 = 0u;
    if (ctot[0] > 1u && ctot[1] > 0u && ctot[0] <= ccap && ctot[1] <= ccap) {
        qsort(crit[1], ctot[1], sizeof(tvs_cub_crit), tvs_cmp_ccrit_asc);
        for (uint32_t i = 0u; i < ctot[0]; i++) {
            vid_to_c0[crit[0][i].vid] = i;
            par[i] = i;
        }
        for (uint32_t i = 0u; i < ctot[1]; i++) {
            uint32_t v0 = crit[1][i].vid;
            int sx = k_tvs_dx[crit[1][i].m], sy = k_tvs_dy[crit[1][i].m], sz = k_tvs_dz[crit[1][i].m];
            uint32_t v1 = (uint32_t)((int)v0 + sx + sy * (int)nx + sz * (int)plane);
            uint32_t m0 = vid_to_c0[tvs_trace_steep(steep_dir, v0, nx, plane)];
            uint32_t m1 = vid_to_c0[tvs_trace_steep(steep_dir, v1, nx, plane)];
            uint32_t r0 = tvs_uf_find(par, m0), r1 = tvs_uf_find(par, m1);
            if (r0 == r1) continue;
            int r0_old = tvs_cmp_ccrit_asc(&crit[0][r0], &crit[0][r1]) < 0;
            uint32_t old_r = r0_old ? r0 : r1, yng_r = r0_old ? r1 : r0;
            par[yng_r] = old_r;
            float b = crit[0][yng_r].val, d = crit[1][i].val;
            if (d - b > 0.0f) bars[n_h0++] = (tvs_bar2){b, d};
        }
        qsort(bars, n_h0, sizeof(tvs_bar2), tvs_cmp_bar2);
        for (uint32_t i = 0u; i < n_h0; i++) {
            h0_out[i * 2u + 0u] = bars[i].b;
            h0_out[i * 2u + 1u] = bars[i].d;
        }
    }

    // Pass 3: Alexander duality top homology (3D H2 or 2D H1)
    uint32_t td = is3d ? 3u : 2u, sd = is3d ? 2u : 1u;
    uint32_t n_dual_bars = 0u;
    if (ctot[td] > 0u && ctot[sd] > 0u && ctot[td] <= ccap && ctot[sd] <= ccap) {
        qsort(crit[sd], ctot[sd], sizeof(tvs_cub_crit), tvs_cmp_ccrit_desc);
        for (uint32_t i = 0u; i < ctot[td]; i++) {
            const tvs_cub_crit *r = &crit[td][i];
            int sx = k_tvs_dx[r->m], sy = k_tvs_dy[r->m], sz = k_tvs_dz[r->m];
            uint32_t cx = sx < 0 ? r->x - 1u : r->x;
            uint32_t cy = sy < 0 ? r->y - 1u : r->y;
            uint32_t cz = is3d ? (sz < 0 ? r->z - 1u : r->z) : 0u;
            cid_to_top[(cz * dny + cy) * dnx + cx] = i;
            par[i] = i;
        }
        par[ctot[td]] = ctot[td];
        for (uint32_t i = 0u; i < ctot[sd]; i++) {
            const tvs_cub_crit *r = &crit[sd][i];
            int sx = k_tvs_dx[r->m], sy = k_tvs_dy[r->m], sz = k_tvs_dz[r->m];
            uint32_t fx = sx < 0 ? r->x - 1u : r->x;
            uint32_t fy = sy < 0 ? r->y - 1u : r->y;
            uint32_t fz = is3d ? (sz < 0 ? r->z - 1u : r->z) : 0u;
            uint32_t q0 = ctot[td], q1 = ctot[td];
            if (!is3d) {
                if (sx != 0) {
                    if (fy > 0u) { uint32_t t = tvs_trace_dual(dual_dir, fx, fy - 1u, 0u, dnx, dny, 1u); q0 = t == TVS_NONE ? ctot[td] : cid_to_top[t]; }
                    if (fy < dny) { uint32_t t = tvs_trace_dual(dual_dir, fx, fy, 0u, dnx, dny, 1u); q1 = t == TVS_NONE ? ctot[td] : cid_to_top[t]; }
                } else {
                    if (fx > 0u) { uint32_t t = tvs_trace_dual(dual_dir, fx - 1u, fy, 0u, dnx, dny, 1u); q0 = t == TVS_NONE ? ctot[td] : cid_to_top[t]; }
                    if (fx < dnx) { uint32_t t = tvs_trace_dual(dual_dir, fx, fy, 0u, dnx, dny, 1u); q1 = t == TVS_NONE ? ctot[td] : cid_to_top[t]; }
                }
            } else {
                if (sx == 0) {
                    if (fx > 0u) { uint32_t t = tvs_trace_dual(dual_dir, fx - 1u, fy, fz, dnx, dny, dnz); q0 = t == TVS_NONE ? ctot[td] : cid_to_top[t]; }
                    if (fx < dnx) { uint32_t t = tvs_trace_dual(dual_dir, fx, fy, fz, dnx, dny, dnz); q1 = t == TVS_NONE ? ctot[td] : cid_to_top[t]; }
                } else if (sy == 0) {
                    if (fy > 0u) { uint32_t t = tvs_trace_dual(dual_dir, fx, fy - 1u, fz, dnx, dny, dnz); q0 = t == TVS_NONE ? ctot[td] : cid_to_top[t]; }
                    if (fy < dny) { uint32_t t = tvs_trace_dual(dual_dir, fx, fy, fz, dnx, dny, dnz); q1 = t == TVS_NONE ? ctot[td] : cid_to_top[t]; }
                } else {
                    if (fz > 0u) { uint32_t t = tvs_trace_dual(dual_dir, fx, fy, fz - 1u, dnx, dny, dnz); q0 = t == TVS_NONE ? ctot[td] : cid_to_top[t]; }
                    if (fz < dnz) { uint32_t t = tvs_trace_dual(dual_dir, fx, fy, fz, dnx, dny, dnz); q1 = t == TVS_NONE ? ctot[td] : cid_to_top[t]; }
                }
            }
            uint32_t r0 = tvs_uf_find(par, q0), r1 = tvs_uf_find(par, q1);
            if (r0 == r1) continue;
            int r0_old = (r0 == ctot[td]) ? 1 : ((r1 == ctot[td]) ? 0 : (tvs_cmp_ccrit_asc(&crit[td][r0], &crit[td][r1]) > 0));
            uint32_t old_r = r0_old ? r0 : r1, yng_r = r0_old ? r1 : r0;
            par[yng_r] = old_r;
            float b = r->val, d = crit[td][yng_r].val;
            if (d - b > 0.0f) bars[n_dual_bars++] = (tvs_bar2){b, d};
        }
        qsort(bars, n_dual_bars, sizeof(tvs_bar2), tvs_cmp_bar2);
        for (uint32_t i = 0u; i < n_dual_bars; i++) {
            hdual_out[i * 2u + 0u] = bars[i].b;
            hdual_out[i * 2u + 1u] = bars[i].d;
        }
    }

    pair_out[0] = n_h0;
    pair_out[1] = is3d ? 0u : n_dual_bars;
    pair_out[2] = is3d ? n_dual_bars : 0u;
}

// ---------------------------------------------------------------------------
// Case 5 Baselines: Vectorize (10-Core GCD, 10-Core Accelerate vForce+BLAS,
//                   and Single-Graph Apple MPSGraph exL1/exL0/L1/L0 + .ev)
// ---------------------------------------------------------------------------

static void base_vec_cpu(const tvs_state *st, int use_vforce_blas)
{
    const bm_tda_vec_params *p = &st->vec_p;
    const uint32_t B = p->batch, M = p->max_bars;
    const uint32_t H = p->pi_h, W = p->pi_w, K = p->pl_layers, G = p->grid_n;
    const float *dgms = (const float *)st->b_in0.contents;
    float *pi_all = (float *)st->b_out0.contents;
    float *pl_all = (float *)st->b_out1.contents;
    const float bspan = p->pi_b_max - p->pi_b_min;
    const float pspan = p->pi_p_max - p->pi_p_min;
    const float gspan = p->grid_max - p->grid_min;
    const float sig = p->pi_sigma;
    const float wsc = p->pi_weight_scale;

    // Pre-allocated per-worker scratch: [Ex M*W][Ey H*M][ux W][vy H][tg G]
    const size_t w_floats = (size_t)M * W + (size_t)H * M + W + H + G + 64u;
    float *ws_base = (float *)st->base_ws;
    const uint32_t nt = B < TVS_CPU_THREADS ? B : TVS_CPU_THREADS;

    dispatch_apply(nt, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), ^(size_t tid) {
        uint32_t b0 = (uint32_t)((tid * B) / nt);
        uint32_t b1 = (uint32_t)(((tid + 1u) * B) / nt);
        float *Ex = ws_base + tid * w_floats;
        float *Ey = Ex + (size_t)M * W;
        float *ux = Ey + (size_t)H * M;
        float *vy = ux + W;
        float *tg = vy + H;
        for (uint32_t x = 0u; x < W; x++) ux[x] = p->pi_b_min + (((float)x + 0.5f) / (float)W) * bspan;
        for (uint32_t y = 0u; y < H; y++) vy[y] = p->pi_p_min + (((float)y + 0.5f) / (float)H) * pspan;
        for (uint32_t g = 0u; g < G; g++) tg[g] = G > 1u ? (p->grid_min + ((float)g / (float)(G - 1u)) * gspan) : p->grid_min;

        for (uint32_t b = b0; b < b1; b++) {
            const float *dg = dgms + (size_t)b * M * 2u;
            float *pi_o = pi_all + (size_t)b * H * W;
            float *pl_o = pl_all + (size_t)b * K * G;

            // 1. Separable Gaussian Persistence Image: PI = Ey[H, M] @ Ex[M, W]
            if (use_vforce_blas) {
                for (uint32_t i = 0u; i < M; i++) {
                    float bi = dg[i * 2u + 0u];
                    float *ex_r = Ex + (size_t)i * W;
                    for (uint32_t x = 0u; x < W; x++) {
                        float du = (ux[x] - bi) / sig;
                        float z = -0.5f * du * du;
                        ex_r[x] = z < -88.0f ? -88.0f : z;
                    }
                }
                int n_ex = (int)(M * W);
                vvexpf(Ex, Ex, &n_ex);
                for (uint32_t y = 0u; y < H; y++) {
                    float *ey_r = Ey + (size_t)y * M;
                    for (uint32_t i = 0u; i < M; i++) {
                        float pr = dg[i * 2u + 1u] - dg[i * 2u + 0u];
                        float dv = (vy[y] - pr) / sig;
                        float z = -0.5f * dv * dv;
                        ey_r[i] = z < -88.0f ? -88.0f : z;
                    }
                }
                int n_ey = (int)(H * M);
                vvexpf(Ey, Ey, &n_ey);
                for (uint32_t i = 0u; i < M; i++) {
                    float pr = dg[i * 2u + 1u] - dg[i * 2u + 0u];
                    float wi = pr > 0.0f ? atanf(pr / wsc) : 0.0f;
                    for (uint32_t y = 0u; y < H; y++) Ey[(size_t)y * M + i] *= wi;
                }
                cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                            (int)H, (int)W, (int)M, 1.0f,
                            Ey, (int)M, Ex, (int)W, 0.0f, pi_o, (int)W);
            } else {
                for (uint32_t i = 0u; i < M; i++) {
                    float bi = dg[i * 2u + 0u];
                    float *ex_r = Ex + (size_t)i * W;
                    for (uint32_t x = 0u; x < W; x++) {
                        float du = (ux[x] - bi) / sig;
                        float z = -0.5f * du * du;
                        ex_r[x] = z < -88.0f ? 0.0f : expf(z);
                    }
                }
                for (uint32_t y = 0u; y < H; y++) {
                    float *ey_r = Ey + (size_t)y * M;
                    for (uint32_t i = 0u; i < M; i++) {
                        float pr = dg[i * 2u + 1u] - dg[i * 2u + 0u];
                        float wi = pr > 0.0f ? atanf(pr / wsc) : 0.0f;
                        float dv = (vy[y] - pr) / sig;
                        float z = -0.5f * dv * dv;
                        ey_r[i] = z < -88.0f ? 0.0f : (wi * expf(z));
                    }
                }
                memset(pi_o, 0, (size_t)H * W * sizeof(float));
                for (uint32_t y = 0u; y < H; y++) {
                    const float *ey_r = Ey + (size_t)y * M;
                    float *po = pi_o + (size_t)y * W;
                    for (uint32_t i = 0u; i < M; i++) {
                        float wv = ey_r[i];
                        if (wv == 0.0f) continue;
                        const float *ex_r = Ex + (size_t)i * W;
                        for (uint32_t x = 0u; x < W; x++) po[x] += wv * ex_r[x];
                    }
                }
            }

            // 2. Top-K Persistence Landscapes
            for (uint32_t g = 0u; g < G; g++) {
                float tj = tg[g];
                float top[16];
                for (uint32_t k = 0u; k < K; k++) top[k] = 0.0f;
                for (uint32_t i = 0u; i < M; i++) {
                    float bi = dg[i * 2u + 0u], di = dg[i * 2u + 1u];
                    if (tj > bi && tj < di) {
                        float t1 = tj - bi, t2 = di - tj;
                        float v = t1 < t2 ? t1 : t2;
                        if (v > top[K - 1u]) {
                            uint32_t pos = K - 1u;
                            while (pos > 0u && v > top[pos - 1u]) { top[pos] = top[pos - 1u]; pos--; }
                            top[pos] = v;
                        }
                    }
                }
                for (uint32_t k = 0u; k < K; k++) pl_o[(size_t)k * G + g] = top[k];
            }
        }
    });
}

static void tvs_build_vec_mps(tvs_state *st)
{
    st->has_mps = 0;
    const bm_tda_vec_params *p = &st->vec_p;
    const NSInteger B = (NSInteger)p->batch;
    const NSInteger M = (NSInteger)p->max_bars;
    const NSInteger H = (NSInteger)p->pi_h;
    const NSInteger W = (NSInteger)p->pi_w;
    const NSInteger K = (NSInteger)p->pl_layers;
    const NSInteger G = (NSInteger)p->grid_n;

    @autoreleasepool {
        MPSGraph *g = [[MPSGraph alloc] init];
        NSArray<NSNumber *> *dgm_sh = @[@(B), @(M), @2];
        MPSGraphTensor *dgm = [g placeholderWithShape:dgm_sh
                                             dataType:MPSDataTypeFloat32
                                                 name:@"dgm"];
        // Constant grids ux[1,1,W], vy[1,H,1], tg[1,1,G]
        float *ux_h = (float *)malloc((size_t)W * sizeof(float));
        float *vy_h = (float *)malloc((size_t)H * sizeof(float));
        float *tg_h = (float *)malloc((size_t)G * sizeof(float));
        if (!ux_h || !vy_h || !tg_h) { free(ux_h); free(vy_h); free(tg_h); return; }
        for (NSInteger x = 0; x < W; x++)
            ux_h[x] = p->pi_b_min + (((float)x + 0.5f) / (float)W) * (p->pi_b_max - p->pi_b_min);
        for (NSInteger y = 0; y < H; y++)
            vy_h[y] = p->pi_p_min + (((float)y + 0.5f) / (float)H) * (p->pi_p_max - p->pi_p_min);
        for (NSInteger j = 0; j < G; j++)
            tg_h[j] = G > 1 ? (p->grid_min + ((float)j / (float)(G - 1)) * (p->grid_max - p->grid_min)) : p->grid_min;

        MPSGraphTensor *ux = [g constantWithData:[NSData dataWithBytes:ux_h length:(size_t)W * 4u]
                                           shape:@[@1, @1, @(W)]
                                        dataType:MPSDataTypeFloat32];
        MPSGraphTensor *vy = [g constantWithData:[NSData dataWithBytes:vy_h length:(size_t)H * 4u]
                                           shape:@[@1, @(H), @1]
                                        dataType:MPSDataTypeFloat32];
        MPSGraphTensor *tg = [g constantWithData:[NSData dataWithBytes:tg_h length:(size_t)G * 4u]
                                           shape:@[@1, @1, @(G)]
                                        dataType:MPSDataTypeFloat32];
        free(ux_h); free(vy_h); free(tg_h);

        MPSGraphTensor *b_col = [g sliceTensor:dgm dimension:2 start:0 length:1 name:nil]; // [B,M,1]
        MPSGraphTensor *d_col = [g sliceTensor:dgm dimension:2 start:1 length:1 name:nil]; // [B,M,1]
        MPSGraphTensor *pers = [g subtractionWithPrimaryTensor:d_col secondaryTensor:b_col name:nil];
        MPSGraphTensor *zero = [g constantWithScalar:0.0 dataType:MPSDataTypeFloat32];
        MPSGraphTensor *p_pos = [g maximumWithPrimaryTensor:pers secondaryTensor:zero name:nil];

        // Arctan weight: atan(p_pos / wscale)
        MPSGraphTensor *wsc_t = [g constantWithScalar:(double)p->pi_weight_scale dataType:MPSDataTypeFloat32];
        MPSGraphTensor *w = [g atanWithTensor:[g divisionWithPrimaryTensor:p_pos secondaryTensor:wsc_t name:nil]
                                         name:nil]; // [B,M,1]

        // Separable Gaussian factors Ex[B,M,W] and Ey[B,H,M]
        MPSGraphTensor *sig_t = [g constantWithScalar:(double)p->pi_sigma dataType:MPSDataTypeFloat32];
        MPSGraphTensor *neg_half = [g constantWithScalar:-0.5 dataType:MPSDataTypeFloat32];
        MPSGraphTensor *du = [g divisionWithPrimaryTensor:[g subtractionWithPrimaryTensor:ux secondaryTensor:b_col name:nil]
                                          secondaryTensor:sig_t name:nil];
        MPSGraphTensor *Ex = [g exponentWithTensor:[g multiplicationWithPrimaryTensor:neg_half
                                                                     secondaryTensor:[g squareWithTensor:du name:nil] name:nil]
                                              name:nil]; // [B,M,W]

        MPSGraphTensor *p_row = [g reshapeTensor:pers withShape:@[@(B), @1, @(M)] name:nil];
        MPSGraphTensor *w_row = [g reshapeTensor:w withShape:@[@(B), @1, @(M)] name:nil];
        MPSGraphTensor *dv = [g divisionWithPrimaryTensor:[g subtractionWithPrimaryTensor:vy secondaryTensor:p_row name:nil]
                                          secondaryTensor:sig_t name:nil];
        MPSGraphTensor *Ey = [g multiplicationWithPrimaryTensor:w_row
                                                secondaryTensor:[g exponentWithTensor:[g multiplicationWithPrimaryTensor:neg_half
                                                                                                       secondaryTensor:[g squareWithTensor:dv name:nil] name:nil]
                                                                                 name:nil]
                                                           name:nil]; // [B,H,M]

        // Optimal separable batched GEMM: PI[B, H, W] = Ey[B, H, M] @ Ex[B, M, W]
        MPSGraphTensor *pi_t = [g matrixMultiplicationWithPrimaryTensor:Ey secondaryTensor:Ex name:@"pi"];

        // 5-layer Persistence Landscapes via exact tent + topKWithSourceTensor + ReLU
        // (ReLU after topK is mathematically identical by monotonicity and avoids MPSGraph pre-topK clamp fusion bug)
        MPSGraphTensor *t_m_b = [g subtractionWithPrimaryTensor:tg secondaryTensor:b_col name:nil];
        MPSGraphTensor *d_m_t = [g subtractionWithPrimaryTensor:d_col secondaryTensor:tg name:nil];
        MPSGraphTensor *tent_raw = [g minimumWithPrimaryTensor:t_m_b secondaryTensor:d_m_t name:nil]; // [B,M,G]
        NSArray<MPSGraphTensor *> *topk = [g topKWithSourceTensor:tent_raw axis:1 k:K name:nil];
        MPSGraphTensor *pl_t = [g reLUWithTensor:topk[0] name:@"pl"]; // [B,K,G]

        MPSGraphShapedType *st_dgm = [[MPSGraphShapedType alloc] initWithShape:dgm_sh dataType:MPSDataTypeFloat32];
        if (!tvs_bundle_compile(&st->mps_b, g, @[dgm], @[st_dgm], @[pi_t, pl_t])) return;
        MPSGraphTensorData *td_in = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->b_in0 shape:dgm_sh dataType:MPSDataTypeFloat32];
        MPSGraphTensorData *td_pi = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->b_out0 shape:@[@(B), @(H), @(W)] dataType:MPSDataTypeFloat32];
        MPSGraphTensorData *td_pl = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->b_out1 shape:@[@(B), @(K), @(G)] dataType:MPSDataTypeFloat32];
        if (!tvs_args_bind(&st->mps_a, &st->mps_b, @[td_in], @[td_pi, td_pl])) {
            tvs_mps_bundle_clear(&st->mps_b);
            return;
        }
        st->has_mps = 1;
    }
}

// ---------------------------------------------------------------------------
// Case 6 Baseline: Zero-Malloc 10-Core GCD Exact Bottleneck + 2-Wasserstein
// ---------------------------------------------------------------------------

static inline uint32_t tvs_f32_ord(float x)
{
    uint32_t u = 0u;
    memcpy(&u, &x, sizeof u);
    return (u & 0x80000000u) ? 0u : u;
}

static inline float tvs_ord_f32(uint32_t u)
{
    float x = 0.0f;
    memcpy(&x, &u, sizeof x);
    return x;
}

static inline float tvs_linf(float bx, float dx, float by, float dy)
{
    float a = fabsf(bx - by), b = fabsf(dx - dy);
    return a > b ? a : b;
}

typedef struct tvs_dist_ws {
    uint64_t adj[BM_TDA_DIST_MAX_BARS][4];
    uint32_t must[BM_TDA_DIST_MAX_BARS];
    uint32_t mu[BM_TDA_DIST_MAX_BARS], mv[BM_TDA_DIST_MAX_BARS];
    int32_t du[BM_TDA_DIST_MAX_BARS];
    uint32_t qu[BM_TDA_DIST_MAX_BARS], st_u[BM_TDA_DIST_MAX_BARS];
    double u[BM_TDA_DIST_MAX_BARS + 1u], v[BM_TDA_DIST_MAX_BARS + 1u];
    double minv[BM_TDA_DIST_MAX_BARS + 1u];
    double dx2[BM_TDA_DIST_MAX_BARS], dy2[BM_TDA_DIST_MAX_BARS];
    uint32_t pcol[BM_TDA_DIST_MAX_BARS + 1u], way[BM_TDA_DIST_MAX_BARS + 1u];
    uint8_t used[BM_TDA_DIST_MAX_BARS + 1u];
} tvs_dist_ws;

static int tvs_hk_covers(tvs_dist_ws *w, uint32_t n_must, uint32_t R)
{
    if (n_must == 0u) return 1;
    if (n_must > R) return 0;
    const uint32_t nw = (R + 63u) >> 6;
    for (uint32_t i = 0u; i < n_must; i++) w->mu[i] = TVS_NONE;
    for (uint32_t j = 0u; j < R; j++) w->mv[j] = TVS_NONE;
    uint32_t matched = 0u;
    for (uint32_t i = 0u; i < n_must; i++) {
        uint32_t u = w->must[i];
        int got = 0;
        for (uint32_t wi = 0u; wi < nw && !got; wi++) {
            uint64_t m = w->adj[u][wi];
            while (m) {
                uint32_t v = (wi << 6) | (uint32_t)__builtin_ctzll(m);
                if (w->mv[v] == TVS_NONE) { w->mu[i] = v; w->mv[v] = i; matched++; got = 1; break; }
                m &= m - 1ull;
            }
        }
    }
    uint64_t full[4] = {0, 0, 0, 0};
    for (uint32_t wi = 0u; wi < nw; wi++) {
        uint32_t rem = R - (wi << 6);
        full[wi] = rem >= 64u ? ~0ull : ((1ull << rem) - 1ull);
    }
    while (matched < n_must) {
        uint32_t qh = 0u, qt = 0u;
        for (uint32_t i = 0u; i < n_must; i++) {
            if (w->mu[i] == TVS_NONE) { w->du[i] = 0; w->qu[qt++] = i; }
            else w->du[i] = -1;
        }
        uint64_t av[4] = {full[0], full[1], full[2], full[3]};
        int found = 0;
        while (qh < qt) {
            uint32_t u = w->qu[qh++], uu = w->must[u];
            for (uint32_t wi = 0u; wi < nw; wi++) {
                uint64_t c = w->adj[uu][wi] & av[wi];
                while (c) {
                    uint32_t bit = (uint32_t)__builtin_ctzll(c), v = (wi << 6) | bit;
                    av[wi] &= ~(1ull << bit);
                    uint32_t u2 = w->mv[v];
                    if (u2 == TVS_NONE) found = 1;
                    else if (w->du[u2] < 0) { w->du[u2] = w->du[u] + 1; w->qu[qt++] = u2; }
                    c &= c - 1ull;
                }
            }
        }
        if (!found) break;
        memcpy(av, full, sizeof av);
        uint32_t aug = 0u;
        for (uint32_t s = 0u; s < n_must; s++) {
            if (w->mu[s] != TVS_NONE) continue;
            int sp = 0; w->st_u[0] = s;
            while (sp >= 0) {
                uint32_t u = w->st_u[sp], uu = w->must[u], v = TVS_NONE;
                for (uint32_t wi = 0u; wi < nw; wi++) {
                    uint64_t c = w->adj[uu][wi] & av[wi];
                    if (c) { uint32_t bit = (uint32_t)__builtin_ctzll(c); av[wi] &= ~(1ull << bit); v = (wi << 6) | bit; break; }
                }
                if (v == TVS_NONE) { w->du[u] = -1; sp--; continue; }
                uint32_t u2 = w->mv[v];
                if (u2 == TVS_NONE) {
                    uint32_t cv = v;
                    while (sp >= 0) {
                        uint32_t pu = w->st_u[sp], pv = w->mu[pu];
                        w->mu[pu] = cv; w->mv[cv] = pu; cv = pv; sp--;
                    }
                    aug++; break;
                } else if (w->du[u2] == w->du[u] + 1) { sp++; w->st_u[sp] = u2; }
            }
        }
        if (aug == 0u) break;
        matched += aug;
    }
    return matched == n_must;
}

static int tvs_bn_feas(tvs_dist_ws *w, const float *X, const float *Y, uint32_t M, float dm)
{
    const uint32_t nw = (M + 63u) >> 6;
    uint32_t nxm = 0u;
    for (uint32_t i = 0u; i < M; i++) if (0.5f * (X[i * 2u + 1u] - X[i * 2u]) > dm) w->must[nxm++] = i;
    if (nxm > 0u) {
        for (uint32_t k = 0u; k < nxm; k++) {
            uint32_t i = w->must[k];
            for (uint32_t wi = 0u; wi < nw; wi++) w->adj[i][wi] = 0ull;
            float bx = X[i * 2u], dx = X[i * 2u + 1u];
            uint32_t deg = 0u;
            for (uint32_t j = 0u; j < M; j++) {
                if (tvs_linf(bx, dx, Y[j * 2u], Y[j * 2u + 1u]) <= dm) { w->adj[i][j >> 6] |= 1ull << (j & 63u); deg++; }
            }
            if (deg == 0u) return 0;
        }
        if (!tvs_hk_covers(w, nxm, M)) return 0;
    }
    uint32_t nym = 0u;
    for (uint32_t j = 0u; j < M; j++) if (0.5f * (Y[j * 2u + 1u] - Y[j * 2u]) > dm) w->must[nym++] = j;
    if (nym > 0u) {
        for (uint32_t k = 0u; k < nym; k++) {
            uint32_t j = w->must[k];
            for (uint32_t wi = 0u; wi < nw; wi++) w->adj[j][wi] = 0ull;
            float by = Y[j * 2u], dy = Y[j * 2u + 1u];
            uint32_t deg = 0u;
            for (uint32_t i = 0u; i < M; i++) {
                if (tvs_linf(X[i * 2u], X[i * 2u + 1u], by, dy) <= dm) { w->adj[j][i >> 6] |= 1ull << (i & 63u); deg++; }
            }
            if (deg == 0u) return 0;
        }
        if (!tvs_hk_covers(w, nym, M)) return 0;
    }
    return 1;
}

static float tvs_pair_bn(tvs_dist_ws *w, const float *X, const float *Y, uint32_t M)
{
    float d_lo = 0.0f, d_hi = 0.0f;
    for (uint32_t i = 0u; i < M; i++) {
        float bx = X[i * 2u], dx = X[i * 2u + 1u];
        float dg = 0.5f * (dx - bx); if (dg > d_hi) d_hi = dg;
        float bst = dg;
        for (uint32_t j = 0u; j < M; j++) {
            float c = tvs_linf(bx, dx, Y[j * 2u], Y[j * 2u + 1u]);
            if (c < bst) bst = c;
        }
        if (bst > d_lo) d_lo = bst;
    }
    for (uint32_t j = 0u; j < M; j++) {
        float by = Y[j * 2u], dy = Y[j * 2u + 1u];
        float dg = 0.5f * (dy - by); if (dg > d_hi) d_hi = dg;
        float bst = dg;
        for (uint32_t i = 0u; i < M; i++) {
            float c = tvs_linf(X[i * 2u], X[i * 2u + 1u], by, dy);
            if (c < bst) bst = c;
        }
        if (bst > d_lo) d_lo = bst;
    }
    if (d_lo >= d_hi || tvs_bn_feas(w, X, Y, M, d_lo)) return d_lo;
    uint32_t lo = tvs_f32_ord(d_lo) + 1u, hi = tvs_f32_ord(d_hi);
    while (lo < hi) {
        uint32_t mid = lo + ((hi - lo) >> 1);
        if (tvs_bn_feas(w, X, Y, M, tvs_ord_f32(mid))) hi = mid;
        else lo = mid + 1u;
    }
    return tvs_ord_f32(lo);
}

static float tvs_pair_w2(tvs_dist_ws *w, const float *X, const float *Y, uint32_t M)
{
    for (uint32_t i = 0u; i < M; i++) {
        double dgx = 0.5 * ((double)X[i * 2u + 1u] - (double)X[i * 2u]);
        double dgy = 0.5 * ((double)Y[i * 2u + 1u] - (double)Y[i * 2u]);
        w->dx2[i] = dgx * dgx;
        w->dy2[i] = dgy * dgy;
    }
    for (uint32_t i = 0u; i <= M; i++) { w->u[i] = 0.0; w->v[i] = 0.0; w->pcol[i] = 0u; w->way[i] = 0u; }
    for (uint32_t i = 1u; i <= M; i++) {
        w->pcol[0] = i;
        uint32_t j0 = 0u;
        for (uint32_t j = 0u; j <= M; j++) { w->minv[j] = DBL_MAX; w->used[j] = 0u; }
        do {
            w->used[j0] = 1u;
            uint32_t i0 = w->pcol[j0], j1 = 0u;
            double delta = DBL_MAX;
            double bx = (double)X[(i0 - 1u) * 2u], dx = (double)X[(i0 - 1u) * 2u + 1u], dxi = w->dx2[i0 - 1u];
            for (uint32_t j = 1u; j <= M; j++) {
                if (w->used[j]) continue;
                double da = fabs(bx - (double)Y[(j - 1u) * 2u]);
                double db = fabs(dx - (double)Y[(j - 1u) * 2u + 1u]);
                double c = da > db ? da : db;
                double red = c * c - dxi - w->dy2[j - 1u];
                double a_ij = red < 0.0 ? red : 0.0;
                double cur = a_ij - w->u[i0] - w->v[j];
                if (cur < w->minv[j]) { w->minv[j] = cur; w->way[j] = j0; }
                if (w->minv[j] < delta) { delta = w->minv[j]; j1 = j; }
            }
            for (uint32_t j = 0u; j <= M; j++) {
                if (w->used[j]) { w->u[w->pcol[j]] += delta; w->v[j] -= delta; }
                else w->minv[j] -= delta;
            }
            j0 = j1;
        } while (w->pcol[j0] != 0u);
        do { uint32_t j1 = w->way[j0]; w->pcol[j0] = w->pcol[j1]; j0 = j1; } while (j0 != 0u);
    }
    memset(w->used, 0, M);
    double sum = 0.0;
    for (uint32_t j = 1u; j <= M; j++) {
        uint32_t ii = w->pcol[j] - 1u, jj = j - 1u;
        double da = fabs((double)X[ii * 2u] - (double)Y[jj * 2u]);
        double db = fabs((double)X[ii * 2u + 1u] - (double)Y[jj * 2u + 1u]);
        double c = da > db ? da : db;
        double c2 = c * c;
        if (c2 < w->dx2[ii] + w->dy2[jj]) { sum += c2; w->used[jj] = 1u; }
        else sum += w->dx2[ii];
    }
    for (uint32_t j = 0u; j < M; j++) if (!w->used[j]) sum += w->dy2[j];
    return (float)sqrt(sum > 0.0 ? sum : 0.0);
}

static void base_dist_gcd_10c(const tvs_state *st)
{
    const uint32_t B = st->dist_bn_p.batch, M = st->dist_bn_p.max_bars;
    const uint32_t np = (B * (B - 1u)) / 2u;
    const float *dgms = (const float *)st->b_in0.contents;
    float *D_bn = (float *)st->b_out0.contents;
    float *D_w2 = (float *)st->b_out1.contents;
    tvs_dist_ws *ws_arr = (tvs_dist_ws *)st->base_ws;
    for (uint32_t a = 0u; a < B; a++) {
        D_bn[(size_t)a * B + a] = 0.0f;
        D_w2[(size_t)a * B + a] = 0.0f;
    }
    const uint32_t nt = np < TVS_CPU_THREADS ? (np > 0u ? np : 1u) : TVS_CPU_THREADS;
    dispatch_apply(nt, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), ^(size_t tid) {
        tvs_dist_ws *w = &ws_arr[tid];
        uint32_t p0 = (uint32_t)((tid * np) / nt);
        uint32_t p1 = (uint32_t)(((tid + 1u) * np) / nt);
        // Decode start (a, b) once and step linearly
        double fb = (double)(2u * B - 1u);
        uint32_t a = (uint32_t)floor(0.5 * (fb - sqrt(fmax(0.0, fb * fb - 8.0 * (double)p0))));
        while (a + 1u < B && (((uint64_t)(a + 1u) * (2u * B - 2u - a)) >> 1) <= p0) a++;
        while (a > 0u && (((uint64_t)a * (2u * B - 1u - a)) >> 1) > p0) a--;
        uint32_t b = a + 1u + (uint32_t)(p0 - (((uint64_t)a * (2u * B - 1u - a)) >> 1));
        for (uint32_t p = p0; p < p1; p++) {
            const float *X = dgms + (size_t)a * M * 2u;
            const float *Y = dgms + (size_t)b * M * 2u;
            float dbn = tvs_pair_bn(w, X, Y, M);
            float dw2 = tvs_pair_w2(w, X, Y, M);
            D_bn[(size_t)a * B + b] = dbn; D_bn[(size_t)b * B + a] = dbn;
            D_w2[(size_t)a * B + b] = dw2; D_w2[(size_t)b * B + a] = dw2;
            b++;
            if (b >= B) { a++; b = a + 1u; }
        }
    });
}

// ---------------------------------------------------------------------------
// Dispatch Wrappers & Timing Sample Hook
// ---------------------------------------------------------------------------

static bm_status tvs_run_ours(const tvs_state *st)
{
    bm_tda_buf nilb = {NULL, 0u};
    switch (st->kind) {
    case TVS_HETERO_H0:
        return bm_gpu_tda_h0_persistence_f32(
            st->ctx, tvs_buf(st->in0), nilb, nilb, tvs_buf(st->out0),
            tvs_buf(st->out1), nilb, nilb, &st->h0_p, NULL);
    case TVS_GPU_RIPS:
        return bm_gpu_tda_rips_build_f32(
            st->ctx, tvs_buf(st->in0), tvs_buf(st->out0), tvs_buf(st->out1),
            tvs_buf(st->out2), nilb, tvs_buf(st->out3), tvs_buf(st->out4),
            nilb, nilb, &st->rips_p, NULL);
    case TVS_GPU_PH:
        return bm_gpu_tda_ph_reduce_u32(
            st->ctx, tvs_buf(st->in0), tvs_buf(st->in1), nilb,
            tvs_buf(st->out0), tvs_buf(st->out1), tvs_buf(st->out2),
            tvs_buf(st->out3), nilb, &st->ph_p, NULL);
    case TVS_GPU_CUBICAL: {
        const int is3d = (st->cub_p.nz >= 2u);
        return bm_gpu_tda_cubical_ph_f32(
            st->ctx, tvs_buf(st->in0), tvs_buf(st->out0), tvs_buf(st->out1),
            tvs_buf(st->out2), is3d ? nilb : tvs_buf(st->out3),
            is3d ? tvs_buf(st->out3) : nilb, &st->cub_p, NULL);
    }
    case TVS_HETERO_VEC:
        return bm_gpu_tda_vectorize_f32(
            st->ctx, tvs_buf(st->in0), nilb, tvs_buf(st->out0),
            tvs_buf(st->out1), nilb, &st->vec_p, NULL);
    case TVS_HETERO_DIST: {
        bm_status s = bm_gpu_tda_diagram_dist_f32(
            st->ctx, tvs_buf(st->in0), nilb, tvs_buf(st->out0),
            &st->dist_bn_p, NULL);
        if (s != BM_OK) return s;
        return bm_gpu_tda_diagram_dist_f32(
            st->ctx, tvs_buf(st->in0), nilb, tvs_buf(st->out1),
            &st->dist_w2_p, NULL);
    }
    }
    return BM_ERR_ARG;
}

static bm_status tvs_run_base_cand(const tvs_state *st, tvs_cand c)
{
    switch (st->kind) {
    case TVS_HETERO_H0: base_h0_gcd_10c(st); return BM_OK;
    case TVS_GPU_RIPS: base_rips_gcd_10c(st); return BM_OK;
    case TVS_GPU_PH: base_ph_gcd_10c(st); return BM_OK;
    case TVS_GPU_CUBICAL: base_cubical_gcd_10c(st); return BM_OK;
    case TVS_HETERO_VEC:
        if (c == TC_GCD_10C) { base_vec_cpu(st, 0); return BM_OK; }
        if (c == TC_VFORCE_10C) { base_vec_cpu(st, 1); return BM_OK; }
        return tvs_run_bundle(&st->mps_b, &st->mps_a, c);
    case TVS_HETERO_DIST: base_dist_gcd_10c(st); return BM_OK;
    }
    return BM_ERR_ARG;
}

static bm_status tvs_sample(void *state, int side, uint32_t calls, uint64_t *ns)
{
    const tvs_state *st = (const tvs_state *)state;
    const uint64_t t0 = bm_cpu_now_ns();
    for (uint32_t i = 0u; i < calls; i++) {
        bm_status s = (side == VS_OURS) ? tvs_run_ours(st)
                                        : tvs_run_base_cand(st, st->base_cand);
        if (s != BM_OK) return s;
    }
    *ns = bm_cpu_now_ns() - t0;
    return BM_OK;
}

static void tvs_check_f32_arr(const float *got, const float *ref, size_t n,
                              double tol, int *pass, double *rel_out)
{
    double e2 = 0.0, r2 = 0.0;
    int fin = 1;
    for (size_t i = 0u; i < n; i++) {
        if (!isfinite(got[i])) { fin = 0; break; }
        double d = (double)got[i] - (double)ref[i];
        e2 += d * d;
        r2 += (double)ref[i] * (double)ref[i];
    }
    double rel = sqrt(e2) / (sqrt(r2) + 1e-12);
    *rel_out = fin ? rel : INFINITY;
    *pass = fin && rel <= tol;
}

// ---------------------------------------------------------------------------
// Lower-Star Triangulated 2-Torus Filtration Generator for PH Reduction
// ---------------------------------------------------------------------------

typedef struct tvs_ph_vtx { float h; uint32_t id; } tvs_ph_vtx;
typedef struct tvs_ph_edg { float h; uint32_t u, v; } tvs_ph_edg;
typedef struct tvs_ph_tri { float h; uint32_t e0, e1, e2; } tvs_ph_tri;

static int tvs_cmp_phv(const void *a, const void *b)
{
    const tvs_ph_vtx *x = (const tvs_ph_vtx *)a, *y = (const tvs_ph_vtx *)b;
    if (x->h != y->h) return (x->h > y->h) - (x->h < y->h);
    return (x->id > y->id) - (x->id < y->id);
}

static int tvs_cmp_phe(const void *a, const void *b)
{
    const tvs_ph_edg *x = (const tvs_ph_edg *)a, *y = (const tvs_ph_edg *)b;
    if (x->h != y->h) return (x->h > y->h) - (x->h < y->h);
    if (x->v != y->v) return (x->v > y->v) - (x->v < y->v);
    return (x->u > y->u) - (x->u < y->u);
}

static int tvs_cmp_pht(const void *a, const void *b)
{
    const tvs_ph_tri *x = (const tvs_ph_tri *)a, *y = (const tvs_ph_tri *)b;
    if (x->h != y->h) return (x->h > y->h) - (x->h < y->h);
    if (x->e2 != y->e2) return (x->e2 > y->e2) - (x->e2 < y->e2);
    if (x->e1 != y->e1) return (x->e1 > y->e1) - (x->e1 < y->e1);
    return (x->e0 > y->e0) - (x->e0 < y->e0);
}

// Builds a lower-star filtered triangulated periodic torus of grid GxH with
// V = G*H, E = 3*G*H, F = 2*G*H (total 6*G*H simplices ~ target_simplices),
// exact beta = (1, 2, 1), and non-trivial multi-modal Morse filtration.
static int tvs_build_ph_torus(uint32_t target_simplices, uint32_t *V_out,
                              uint32_t *E_out, uint32_t *F_out,
                              uint32_t **eb_out, uint32_t **tb_out)
{
    uint32_t cells = target_simplices / 6u;
    if (cells < 16u) cells = 16u;
    uint32_t G = (uint32_t)floor(sqrt((double)cells));
    if (G < 4u) G = 4u;
    uint32_t H = (cells + G / 2u) / G;
    if (H < 4u) H = 4u;
    const uint32_t V = G * H, E = 3u * V, F = 2u * V;

    tvs_ph_vtx *vs = (tvs_ph_vtx *)malloc((size_t)V * sizeof *vs);
    uint32_t *v_rank = (uint32_t *)malloc((size_t)V * sizeof(uint32_t));
    tvs_ph_edg *es = (tvs_ph_edg *)malloc((size_t)E * sizeof *es);
    uint32_t *e_map = (uint32_t *)malloc((size_t)E * sizeof(uint32_t));
    tvs_ph_tri *ts = (tvs_ph_tri *)malloc((size_t)F * sizeof *ts);
    uint32_t *eb = (uint32_t *)malloc((size_t)E * 2u * sizeof(uint32_t));
    uint32_t *tb = (uint32_t *)malloc((size_t)F * 3u * sizeof(uint32_t));
    if (!vs || !v_rank || !es || !e_map || !ts || !eb || !tb) {
        free(vs); free(v_rank); free(es); free(e_map); free(ts); free(eb); free(tb);
        return 0;
    }

    uint64_t rng = 0x165003ull ^ ((uint64_t)target_simplices << 16);
    for (uint32_t y = 0u; y < H; y++) {
        for (uint32_t x = 0u; x < G; x++) {
            uint32_t id = y * G + x;
            double ux = 2.0 * TVS_PI * (double)x / (double)G;
            double uy = 2.0 * TVS_PI * (double)y / (double)H;
            double val = sin(3.0 * ux) * cos(3.0 * uy) +
                         0.55 * cos(5.0 * ux + 2.0 * uy) +
                         0.30 * sin(2.0 * ux - 4.0 * uy) +
                         0.12 * (tvs_u01(&rng) - 0.5);
            vs[id] = (tvs_ph_vtx){(float)val, id};
        }
    }
    qsort(vs, V, sizeof *vs, tvs_cmp_phv);
    for (uint32_t r = 0u; r < V; r++) v_rank[vs[r].id] = r;

    // 3 edges per vertex (horizontal, vertical, diagonal) indexed by original (y*G+x)*3 + type
    for (uint32_t y = 0u; y < H; y++) {
        for (uint32_t x = 0u; x < G; x++) {
            uint32_t u0 = y * G + x;
            uint32_t xr = y * G + ((x + 1u) % G);
            uint32_t yd = ((y + 1u) % H) * G + x;
            uint32_t dr = ((y + 1u) % H) * G + ((x + 1u) % G);
            uint32_t targets[3] = {xr, yd, dr};
            for (uint32_t t = 0u; t < 3u; t++) {
                uint32_t ru = v_rank[u0], rv = v_rank[targets[t]];
                uint32_t lo = ru < rv ? ru : rv, hi = ru < rv ? rv : ru;
                float hh = vs[hi].h;
                es[u0 * 3u + t] = (tvs_ph_edg){hh, lo, hi};
            }
        }
    }
    // Sort edge indices via (es[i]) and build reverse lookup map old_e -> sorted_e
    uint32_t *e_ord = (uint32_t *)malloc((size_t)E * sizeof(uint32_t));
    if (!e_ord) {
        free(vs); free(v_rank); free(es); free(e_map); free(ts); free(eb); free(tb);
        return 0;
    }
    // Sort copies of edges carrying original ID in temporary struct
    typedef struct { float h; uint32_t u, v, orig; } e_rec;
    e_rec *er = (e_rec *)malloc((size_t)E * sizeof *er);
    if (!er) {
        free(e_ord); free(vs); free(v_rank); free(es); free(e_map); free(ts); free(eb); free(tb);
        return 0;
    }
    for (uint32_t e = 0u; e < E; e++) er[e] = (e_rec){es[e].h, es[e].u, es[e].v, e};
    // Sort by (h, v, u) using tvs_cmp_phe layout prefix!
    qsort(er, E, sizeof *er, tvs_cmp_phe);
    for (uint32_t e = 0u; e < E; e++) {
        eb[e * 2u + 0u] = er[e].u;
        eb[e * 2u + 1u] = er[e].v;
        e_map[er[e].orig] = e;
    }
    free(e_ord);

    uint32_t fi = 0u;
    for (uint32_t y = 0u; y < H; y++) {
        for (uint32_t x = 0u; x < G; x++) {
            uint32_t u = y * G + x;
            uint32_t xr = y * G + ((x + 1u) % G);
            uint32_t yd = ((y + 1u) % H) * G + x;
            uint32_t tri_e[2][3] = {
                {e_map[u * 3u + 0u], e_map[xr * 3u + 1u], e_map[u * 3u + 2u]},
                {e_map[u * 3u + 1u], e_map[yd * 3u + 0u], e_map[u * 3u + 2u]}
            };
            for (int k = 0; k < 2; k++) {
                uint32_t a = tri_e[k][0], b = tri_e[k][1], c = tri_e[k][2];
                if (a > b) { uint32_t t = a; a = b; b = t; }
                if (b > c) { uint32_t t = b; b = c; c = t; }
                if (a > b) { uint32_t t = a; a = b; b = t; }
                float hh = er[c].h;
                ts[fi++] = (tvs_ph_tri){hh, a, b, c};
            }
        }
    }
    free(er);
    qsort(ts, F, sizeof *ts, tvs_cmp_pht);
    for (uint32_t f = 0u; f < F; f++) {
        tb[f * 3u + 0u] = ts[f].e0;
        tb[f * 3u + 1u] = ts[f].e1;
        tb[f * 3u + 2u] = ts[f].e2;
    }

    free(vs); free(v_rank); free(es); free(e_map); free(ts);
    *V_out = V; *E_out = E; *F_out = F;
    *eb_out = eb; *tb_out = tb;
    return 1;
}

// ---------------------------------------------------------------------------
// Public Case Prepare Entry Point
// ---------------------------------------------------------------------------

bm_status vs_tda_prepare(const vs_request *request, vs_pair *pair,
                         char *message, size_t message_size)
{
    if (request == NULL || pair == NULL) return BM_ERR_ARG;
    memset(pair, 0, sizeof *pair);

    tvs_kind kind;
    int expected_dims = 2;
    bm_tda_mode ours_backend = BM_TDA_HETERO;
    if (strcmp(request->name, "tda.hetero.h0_persistence.f32") == 0) {
        kind = TVS_HETERO_H0; expected_dims = 2; ours_backend = BM_TDA_HETERO;
    } else if (strcmp(request->name, "gpu.tda.rips_build.f32") == 0) {
        kind = TVS_GPU_RIPS; expected_dims = 2; ours_backend = BM_TDA_GPU;
    } else if (strcmp(request->name, "gpu.tda.ph_reduce.u32") == 0) {
        kind = TVS_GPU_PH; expected_dims = 1; ours_backend = BM_TDA_GPU;
    } else if (strcmp(request->name, "gpu.tda.cubical_ph.f32") == 0) {
        kind = TVS_GPU_CUBICAL; expected_dims = 3; ours_backend = BM_TDA_GPU;
    } else if (strcmp(request->name, "tda.hetero.vectorize.f32") == 0) {
        kind = TVS_HETERO_VEC; expected_dims = 2; ours_backend = BM_TDA_HETERO;
    } else if (strcmp(request->name, "tda.hetero.diagram_dist.f32") == 0) {
        kind = TVS_HETERO_DIST; expected_dims = 2; ours_backend = BM_TDA_HETERO;
    } else {
        snprintf(message, message_size, "unknown tda case '%s'", request->name);
        return BM_ERR_ARG;
    }

    if (request->dim_count != expected_dims) {
        snprintf(message, message_size, "%s expects %d dimension(s), got %d",
                 request->name, expected_dims, request->dim_count);
        return BM_ERR_ARG;
    }
    for (int i = 0; i < request->dim_count; i++) {
        if (request->dims[i] == 0u ||
            request->dims[i] > (uint64_t)UINT32_MAX - 1u) {
            snprintf(message, message_size, "%s dimension %d out of range",
                     request->name, i);
            return BM_ERR_ARG;
        }
    }

    bm_status ms = tvs_open_metal(message, message_size);
    if (ms != BM_OK) return ms;

    @autoreleasepool {
        tvs_state *st = (tvs_state *)calloc(1u, sizeof(tvs_state));
        if (st == NULL) {
            snprintf(message, message_size, "OOM allocating tda vs state");
            return BM_ERR_MEMORY;
        }
        st->kind = kind;
        char cerr[256] = "";
        ms = bm_gpu_tda_create((__bridge void *)g_tvs_dev,
                               (__bridge void *)g_tvs_q, ours_backend,
                               &st->ctx, cerr, sizeof cerr);
        if (ms != BM_OK) {
            snprintf(message, message_size, "bm_gpu_tda_create failed: %s", cerr);
            tvs_state_free(st);
            return ms;
        }

        uint64_t rng = 0x165A5A5Aull ^
                       ((uint64_t)kind << 48) ^
                       (request->dims[0] * 0x9E3779B97F4A7C15ull);
        float *ref0 = NULL, *ref1 = NULL;
        uint32_t *ref_u0 = NULL, *ref_u1 = NULL, *ref_u2 = NULL, *ref_u3 = NULL;
        size_t est_ram = 0u;

        if (kind == TVS_HETERO_H0) {
            const uint32_t B = (uint32_t)request->dims[0];
            const uint32_t N = (uint32_t)request->dims[1];
            const uint32_t D = 16u;
            st->h0_p = (bm_tda_h0_params){B, N, D, 0u, BM_TDA_H0_POINTS, 0u, 0.0f, 0u, 0u};
            if (bm_tda_h0_params_check(&st->h0_p) != BM_OK) {
                snprintf(message, message_size, "invalid H0 params %ux%u", B, N);
                tvs_state_free(st);
                return BM_ERR_RANGE;
            }
            const size_t pts_b = (size_t)B * N * D * sizeof(float);
            const size_t d_b = (size_t)B * (N - 1u) * sizeof(float);
            const size_t stride_w = ((size_t)N * sizeof(float) + (size_t)N + 63u) & ~(size_t)63u;
            const size_t ws_b = (size_t)TVS_CPU_THREADS * stride_w;
            est_ram = 2u * (pts_b + d_b + (size_t)B * 4u) + d_b + ws_b;
            if (est_ram > TVS_MAX_RAM_BYTES) {
                snprintf(message, message_size, "H0 RAM %.2f GiB exceeds 6 GiB cap",
                         (double)est_ram / (double)(1ull << 30));
                tvs_state_free(st);
                return BM_ERR_RANGE;
            }
            st->in0 = tvs_alloc_shared(pts_b);
            st->out0 = tvs_alloc_shared(d_b);
            st->out1 = tvs_alloc_shared((size_t)B * 4u);
            st->b_in0 = tvs_alloc_shared(pts_b);
            st->b_out0 = tvs_alloc_shared(d_b);
            st->b_out1 = tvs_alloc_shared((size_t)B * 4u);
            st->base_ws = malloc(ws_b);
            ref0 = (float *)malloc(d_b);
            ref_u0 = (uint32_t *)malloc((size_t)B * sizeof(uint32_t));
            if (!st->in0 || !st->out0 || !st->out1 || !st->b_in0 || !st->b_out0 ||
                !st->b_out1 || !st->base_ws || !ref0 || !ref_u0) {
                free(ref0); free(ref_u0);
                snprintf(message, message_size, "OOM allocating H0 buffers");
                tvs_state_free(st);
                return BM_ERR_MEMORY;
            }
            float *pts = (float *)st->in0.contents;
            for (uint32_t b = 0u; b < B; b++) {
                float ctr[4][16];
                for (int c = 0; c < 4; c++)
                    for (uint32_t d = 0u; d < D; d++)
                        ctr[c][d] = (float)(6.0 * (tvs_u01(&rng) - 0.5));
                for (uint32_t i = 0u; i < N; i++) {
                    int c = (int)(i & 3u);
                    float *p = pts + ((size_t)b * N + i) * D;
                    for (uint32_t d = 0u; d < D; d++)
                        p[d] = ctr[c][d] + (float)(0.8 * (tvs_u01(&rng) - 0.5));
                }
            }
            memcpy(st->b_in0.contents, st->in0.contents, pts_b);
            if (bm_cpu_tda_h0_persistence_f32(pts, NULL, NULL, ref0, ref_u0,
                                              NULL, NULL, &st->h0_p, NULL) != BM_OK) {
                free(ref0); free(ref_u0);
                snprintf(message, message_size, "H0 reference failed");
                tvs_state_free(st);
                return BM_ERR_RANGE;
            }
        } else if (kind == TVS_GPU_RIPS) {
            const uint32_t N = (uint32_t)request->dims[0];
            const uint32_t D = (uint32_t)request->dims[1];
            // Embed noisy flat 2-torus in R^D; adaptive radius targets ~14..18 neighbors
            float rmax = (float)(11.5 / sqrt((double)N));
            if (rmax < 0.14f) rmax = 0.14f;
            if (rmax > 1.35f) rmax = 1.35f;
            const size_t pts_b = (size_t)N * D * sizeof(float);
            float *pts_h = (float *)malloc(pts_b);
            if (!pts_h) {
                snprintf(message, message_size, "OOM allocating Rips points");
                tvs_state_free(st);
                return BM_ERR_MEMORY;
            }
            for (uint32_t i = 0u; i < N; i++) {
                double th = 2.0 * TVS_PI * tvs_u01(&rng);
                double ph = 2.0 * TVS_PI * tvs_u01(&rng);
                float *p = pts_h + (size_t)i * D;
                p[0] = (float)cos(th);
                if (D > 1u) p[1] = (float)sin(th);
                if (D > 2u) p[2] = (float)cos(ph);
                if (D > 3u) p[3] = (float)sin(ph);
                for (uint32_t d = 4u; d < D; d++) p[d] = (float)(0.05 * (tvs_u01(&rng) - 0.5));
            }
            // Probe exact E and F so output capacities are tight and safe
            uint32_t tmp_max_e = N * 64u + 1024u;
            uint32_t tmp_max_f = N * 256u + 4096u;
            if (tmp_max_e > 2000000u) tmp_max_e = 2000000u;
            if (tmp_max_f > 4000000u) tmp_max_f = 4000000u;
            bm_tda_rips_params probe_p = {N, D, rmax, tmp_max_e, tmp_max_f, 0u, 0u};
            if (bm_tda_rips_params_check(&probe_p) != BM_OK) {
                free(pts_h);
                snprintf(message, message_size, "invalid Rips params %ux%u", N, D);
                tvs_state_free(st);
                return BM_ERR_RANGE;
            }
            uint32_t *p_eb = (uint32_t *)malloc((size_t)tmp_max_e * 2u * sizeof(uint32_t));
            float *p_ed = (float *)malloc((size_t)tmp_max_e * sizeof(float));
            uint32_t *p_tb = (uint32_t *)malloc((size_t)tmp_max_f * 3u * sizeof(uint32_t));
            if (!p_eb || !p_ed || !p_tb) {
                free(p_eb); free(p_ed); free(p_tb); free(pts_h);
                snprintf(message, message_size, "OOM allocating Rips probe buffers");
                tvs_state_free(st);
                return BM_ERR_MEMORY;
            }
            uint32_t c_ref[3] = {0u, 0u, 0u};
            bm_status ps = bm_cpu_tda_rips_build_f32(
                pts_h, c_ref, p_eb, p_ed, NULL, p_tb, NULL, NULL, NULL, &probe_p, NULL);
            for (int retry = 0; ps == BM_ERR_RANGE && retry < 4; retry++) {
                rmax *= 0.65f;
                probe_p.max_radius = rmax;
                ps = bm_cpu_tda_rips_build_f32(
                    pts_h, c_ref, p_eb, p_ed, NULL, p_tb, NULL, NULL, NULL, &probe_p, NULL);
            }
            free(p_eb); free(p_ed); free(p_tb);
            if (ps != BM_OK) {
                free(pts_h);
                snprintf(message, message_size, "Rips probe failed (%s)", bm_status_str(ps));
                tvs_state_free(st);
                return ps;
            }
            const uint32_t max_e = c_ref[1] + (c_ref[1] / 4u) + 64u;
            const uint32_t max_f = c_ref[2] + (c_ref[2] / 4u) + 64u;
            st->rips_p = (bm_tda_rips_params){N, D, rmax, max_e, max_f, 0u, 0u};

            const size_t eb_b = (size_t)max_e * 2u * sizeof(uint32_t);
            const size_t ed_b = (size_t)max_e * sizeof(float);
            const size_t tb_b = (size_t)max_f * 3u * sizeof(uint32_t);
            const size_t td_b = (size_t)max_f * sizeof(float);
            const size_t ws_b =
                (((size_t)(N + 1u) * 4u + 15u) & ~(size_t)15u) +
                3u * (((size_t)max_e * 4u + 15u) & ~(size_t)15u) +
                (((size_t)max_e * sizeof(tvs_rips_edge) + 15u) & ~(size_t)15u) +
                (((size_t)(max_e + 1u) * 4u + 15u) & ~(size_t)15u) +
                (((size_t)max_f * sizeof(tvs_rips_tri) + 15u) & ~(size_t)15u) + 256u;
            est_ram = 2u * (pts_b + eb_b + ed_b + tb_b + td_b) +
                      eb_b + ed_b + tb_b + td_b + ws_b;
            if (est_ram > TVS_MAX_RAM_BYTES) {
                free(pts_h);
                snprintf(message, message_size, "Rips RAM %.2f GiB exceeds 6 GiB cap",
                         (double)est_ram / (double)(1ull << 30));
                tvs_state_free(st);
                return BM_ERR_RANGE;
            }
            st->in0 = tvs_alloc_shared(pts_b);
            st->out0 = tvs_alloc_shared(16u);
            st->out1 = tvs_alloc_shared(eb_b);
            st->out2 = tvs_alloc_shared(ed_b);
            st->out3 = tvs_alloc_shared(tb_b);
            st->out4 = tvs_alloc_shared(td_b);
            st->b_in0 = tvs_alloc_shared(pts_b);
            st->b_out0 = tvs_alloc_shared(16u);
            st->b_out1 = tvs_alloc_shared(eb_b);
            st->b_out2 = tvs_alloc_shared(ed_b);
            st->b_out3 = tvs_alloc_shared(tb_b);
            st->b_out4 = tvs_alloc_shared(td_b);
            st->base_ws = malloc(ws_b);
            ref_u0 = (uint32_t *)malloc(16u);
            ref_u1 = (uint32_t *)malloc(eb_b);
            ref0 = (float *)malloc(ed_b);
            ref_u2 = (uint32_t *)malloc(tb_b);
            ref1 = (float *)malloc(td_b);
            if (!st->in0 || !st->out0 || !st->out1 || !st->out2 || !st->out3 || !st->out4 ||
                !st->b_in0 || !st->b_out0 || !st->b_out1 || !st->b_out2 || !st->b_out3 || !st->b_out4 ||
                !st->base_ws || !ref_u0 || !ref_u1 || !ref0 || !ref_u2 || !ref1) {
                free(pts_h); free(ref_u0); free(ref_u1); free(ref0); free(ref_u2); free(ref1);
                snprintf(message, message_size, "OOM allocating Rips buffers");
                tvs_state_free(st);
                return BM_ERR_MEMORY;
            }
            memcpy(st->in0.contents, pts_h, pts_b);
            memcpy(st->b_in0.contents, pts_h, pts_b);
            free(pts_h);
            if (bm_cpu_tda_rips_build_f32(
                    (const float *)st->in0.contents, ref_u0, ref_u1, ref0, NULL,
                    ref_u2, ref1, NULL, NULL, &st->rips_p, NULL) != BM_OK) {
                free(ref_u0); free(ref_u1); free(ref0); free(ref_u2); free(ref1);
                snprintf(message, message_size, "Rips reference failed");
                tvs_state_free(st);
                return BM_ERR_RANGE;
            }
        } else if (kind == TVS_GPU_PH) {
            const uint32_t target_s = (uint32_t)request->dims[0];
            uint32_t V = 0u, E = 0u, F = 0u;
            uint32_t *eb_h = NULL, *tb_h = NULL;
            if (!tvs_build_ph_torus(target_s, &V, &E, &F, &eb_h, &tb_h)) {
                snprintf(message, message_size, "OOM building PH complex");
                tvs_state_free(st);
                return BM_ERR_MEMORY;
            }
            st->ph_p = (bm_tda_ph_params){V, E, F, 0u, E, F, 0u, 0u, 0u};
            if (bm_tda_ph_params_check(&st->ph_p) != BM_OK) {
                free(eb_h); free(tb_h);
                snprintf(message, message_size, "invalid PH params %u", target_s);
                tvs_state_free(st);
                return BM_ERR_RANGE;
            }
            const uint32_t acap = F * 24u + 65536u;
            st->ph_arena_cap = acap;
            const size_t eb_b = (size_t)E * 2u * 4u, tb_b = (size_t)F * 3u * 4u;
            const size_t h0_b = (size_t)E * 2u * 4u, h1_b = (size_t)F * 2u * 4u;
            const size_t ws_b =
                (((size_t)V * 4u + 15u) & ~(size_t)15u) +
                (((size_t)E + 15u) & ~(size_t)15u) +
                (((size_t)F * 4u + 15u) & ~(size_t)15u) * 3u +
                (((size_t)E * 4u + 15u) & ~(size_t)15u) * 5u +
                (((size_t)acap * 4u + 15u) & ~(size_t)15u) +
                (size_t)F * 2u * 4u + 256u;
            est_ram = 2u * (eb_b + tb_b + h0_b + h1_b) + h0_b + h1_b + ws_b;
            if (est_ram > TVS_MAX_RAM_BYTES) {
                free(eb_h); free(tb_h);
                snprintf(message, message_size, "PH RAM %.2f GiB exceeds 6 GiB cap",
                         (double)est_ram / (double)(1ull << 30));
                tvs_state_free(st);
                return BM_ERR_RANGE;
            }
            st->in0 = tvs_alloc_shared(eb_b);
            st->in1 = tvs_alloc_shared(tb_b);
            st->out0 = tvs_alloc_shared(16u);
            st->out1 = tvs_alloc_shared(16u);
            st->out2 = tvs_alloc_shared(h0_b);
            st->out3 = tvs_alloc_shared(h1_b);
            st->b_in0 = tvs_alloc_shared(eb_b);
            st->b_in1 = tvs_alloc_shared(tb_b);
            st->b_out0 = tvs_alloc_shared(16u);
            st->b_out1 = tvs_alloc_shared(16u);
            st->b_out2 = tvs_alloc_shared(h0_b);
            st->b_out3 = tvs_alloc_shared(h1_b);
            st->base_ws = malloc(ws_b);
            ref_u0 = (uint32_t *)malloc(16u); // betti[3]
            ref_u1 = (uint32_t *)malloc(16u); // pair_counts[3]
            ref_u2 = (uint32_t *)malloc(h0_b);
            ref_u3 = (uint32_t *)malloc(h1_b);
            if (!st->in0 || !st->in1 || !st->out0 || !st->out1 || !st->out2 || !st->out3 ||
                !st->b_in0 || !st->b_in1 || !st->b_out0 || !st->b_out1 || !st->b_out2 || !st->b_out3 ||
                !st->base_ws || !ref_u0 || !ref_u1 || !ref_u2 || !ref_u3) {
                free(eb_h); free(tb_h);
                free(ref_u0); free(ref_u1); free(ref_u2); free(ref_u3);
                snprintf(message, message_size, "OOM allocating PH buffers");
                tvs_state_free(st);
                return BM_ERR_MEMORY;
            }
            memcpy(st->in0.contents, eb_h, eb_b);
            memcpy(st->in1.contents, tb_h, tb_b);
            memcpy(st->b_in0.contents, eb_h, eb_b);
            memcpy(st->b_in1.contents, tb_h, tb_b);
            free(eb_h); free(tb_h);
            if (bm_cpu_tda_ph_reduce_u32(
                    (const uint32_t *)st->in0.contents,
                    (const uint32_t *)st->in1.contents, NULL,
                    ref_u0, ref_u1, ref_u2, ref_u3, NULL, &st->ph_p, NULL) != BM_OK) {
                free(ref_u0); free(ref_u1); free(ref_u2); free(ref_u3);
                snprintf(message, message_size, "PH reference failed");
                tvs_state_free(st);
                return BM_ERR_RANGE;
            }
        } else if (kind == TVS_GPU_CUBICAL) {
            const uint32_t nx = (uint32_t)request->dims[0];
            const uint32_t ny = (uint32_t)request->dims[1];
            const uint32_t nz = (uint32_t)request->dims[2];
            const int is3d = (nz >= 2u);
            if ((uint64_t)nx * ny * nz > 67108864ull) {
                snprintf(message, message_size, "Cubical grid exceeds 64M voxel cap");
                tvs_state_free(st);
                return BM_ERR_RANGE;
            }
            const uint32_t V = nx * ny * nz;
            const uint32_t dnx = nx > 1u ? nx - 1u : 1u;
            const uint32_t dny = ny > 1u ? ny - 1u : 1u;
            const uint32_t dnz = is3d ? (nz - 1u) : 1u;
            const uint32_t n_dual = dnx * dny * dnz;
            const uint32_t ccap = 65536u;
            st->cub_crit_cap = ccap;
            const uint32_t max_h0 = ccap;
            const uint32_t max_h1 = is3d ? 0u : ccap;
            const uint32_t max_h2 = is3d ? ccap : 0u;
            st->cub_p = (bm_tda_cubical_params){nx, ny, nz, max_h0, max_h1, max_h2, 0.0f, 0u, 0u};
            if (bm_tda_cubical_params_check(&st->cub_p) != BM_OK) {
                snprintf(message, message_size, "invalid Cubical params %ux%ux%u", nx, ny, nz);
                tvs_state_free(st);
                return BM_ERR_RANGE;
            }
            const size_t f_b = (size_t)V * sizeof(float);
            const size_t p_b = (size_t)ccap * 2u * sizeof(float);
            const uint32_t tl_cap = ccap / 4u + 64u;
            const size_t ws_b =
                (((size_t)V + 15u) & ~(size_t)15u) +
                (((size_t)n_dual + 15u) & ~(size_t)15u) +
                (((size_t)V * 4u + 15u) & ~(size_t)15u) +
                (((size_t)n_dual * 4u + 15u) & ~(size_t)15u) +
                4u * (((size_t)ccap * sizeof(tvs_cub_crit) + 15u) & ~(size_t)15u) +
                (((size_t)(ccap + 1u) * 4u + 15u) & ~(size_t)15u) +
                (((size_t)ccap * sizeof(tvs_bar2) + 15u) & ~(size_t)15u) +
                (((size_t)TVS_CPU_THREADS * 16u + 15u) & ~(size_t)15u) +
                (size_t)TVS_CPU_THREADS * 4u * tl_cap * sizeof(tvs_cub_crit) + 256u;
            est_ram = 2u * (f_b + 2u * p_b) + 2u * p_b + ws_b;
            if (est_ram > TVS_MAX_RAM_BYTES) {
                snprintf(message, message_size, "Cubical RAM %.2f GiB exceeds 6 GiB cap",
                         (double)est_ram / (double)(1ull << 30));
                tvs_state_free(st);
                return BM_ERR_RANGE;
            }
            st->in0 = tvs_alloc_shared(f_b);
            st->out0 = tvs_alloc_shared(16u);
            st->out1 = tvs_alloc_shared(16u);
            st->out2 = tvs_alloc_shared(p_b);
            st->out3 = tvs_alloc_shared(p_b);
            st->b_in0 = tvs_alloc_shared(f_b);
            st->b_out0 = tvs_alloc_shared(16u);
            st->b_out1 = tvs_alloc_shared(16u);
            st->b_out2 = tvs_alloc_shared(p_b);
            st->b_out3 = tvs_alloc_shared(p_b);
            st->base_ws = malloc(ws_b);
            ref_u0 = (uint32_t *)malloc(16u); // crit[4]
            ref_u1 = (uint32_t *)malloc(16u); // pair[3]
            ref0 = (float *)malloc(p_b);      // h0
            ref1 = (float *)malloc(p_b);      // h2 (3D) or h1 (2D)
            if (!st->in0 || !st->out0 || !st->out1 || !st->out2 || !st->out3 ||
                !st->b_in0 || !st->b_out0 || !st->b_out1 || !st->b_out2 || !st->b_out3 ||
                !st->base_ws || !ref_u0 || !ref_u1 || !ref0 || !ref1) {
                free(ref_u0); free(ref_u1); free(ref0); free(ref1);
                snprintf(message, message_size, "OOM allocating Cubical buffers");
                tvs_state_free(st);
                return BM_ERR_MEMORY;
            }
            float *fld = (float *)st->in0.contents;
            const double invx = nx > 1u ? 1.0 / (double)(nx - 1u) : 0.0;
            const double invy = ny > 1u ? 1.0 / (double)(ny - 1u) : 0.0;
            const double invz = nz > 1u ? 1.0 / (double)(nz - 1u) : 0.0;
            dispatch_apply(nz, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), ^(size_t z) {
                double wz = (double)z * invz;
                double s4z = sin(4.0 * TVS_PI * wz), c4z = cos(4.0 * TVS_PI * wz + 0.5);
                for (uint32_t y = 0u; y < ny; y++) {
                    double wy = (double)y * invy;
                    double c4y = cos(4.0 * TVS_PI * wy), s6y = sin(6.0 * TVS_PI * wy - 0.2);
                    float *row = fld + ((size_t)z * ny + y) * nx;
                    for (uint32_t x = 0u; x < nx; x++) {
                        double wx = (double)x * invx;
                        double v = sin(4.0 * TVS_PI * wx) * c4y * (is3d ? s4z : 1.0) +
                                   0.45 * cos(6.0 * TVS_PI * wx + 0.3) * s6y * (is3d ? c4z : 1.0) +
                                   0.08 * wx - 0.06 * wy + 0.05 * wz;
                        row[x] = (float)v;
                    }
                }
            });
            memcpy(st->b_in0.contents, st->in0.contents, f_b);
            if (bm_cpu_tda_cubical_ph_f32(
                    fld, ref_u0, ref_u1, ref0, is3d ? NULL : ref1,
                    is3d ? ref1 : NULL, &st->cub_p, NULL) != BM_OK) {
                free(ref_u0); free(ref_u1); free(ref0); free(ref1);
                snprintf(message, message_size, "Cubical reference failed");
                tvs_state_free(st);
                return BM_ERR_RANGE;
            }
        } else if (kind == TVS_HETERO_VEC) {
            const uint32_t B = (uint32_t)request->dims[0];
            const uint32_t M = (uint32_t)request->dims[1];
            const uint32_t H = 64u, W = 64u, K = 5u, G = 128u;
            st->vec_p = (bm_tda_vec_params){
                B, M, H, W, 0.0f, 4.0f, 0.0f, 3.0f, 0.18f,
                BM_TDA_WEIGHT_ARCTAN, 0.5f, K, G, 0.0f, 6.0f, 0u, 0u
            };
            if (bm_tda_vec_params_check(&st->vec_p) != BM_OK) {
                snprintf(message, message_size, "invalid Vectorize params %ux%u", B, M);
                tvs_state_free(st);
                return BM_ERR_RANGE;
            }
            const size_t dg_b = (size_t)B * M * 2u * sizeof(float);
            const size_t pi_b = (size_t)B * H * W * sizeof(float);
            const size_t pl_b = (size_t)B * K * G * sizeof(float);
            const size_t w_floats = (size_t)M * W + (size_t)H * M + W + H + G + 64u;
            const size_t ws_b = (size_t)TVS_CPU_THREADS * w_floats * sizeof(float);
            est_ram = 2u * (dg_b + pi_b + pl_b) + pi_b + pl_b + ws_b;
            if (est_ram > TVS_MAX_RAM_BYTES) {
                snprintf(message, message_size, "Vectorize RAM %.2f GiB exceeds 6 GiB cap",
                         (double)est_ram / (double)(1ull << 30));
                tvs_state_free(st);
                return BM_ERR_RANGE;
            }
            st->in0 = tvs_alloc_shared(dg_b);
            st->out0 = tvs_alloc_shared(pi_b);
            st->out1 = tvs_alloc_shared(pl_b);
            st->b_in0 = tvs_alloc_shared(dg_b);
            st->b_out0 = tvs_alloc_shared(pi_b);
            st->b_out1 = tvs_alloc_shared(pl_b);
            st->base_ws = malloc(ws_b);
            ref0 = (float *)malloc(pi_b);
            ref1 = (float *)malloc(pl_b);
            if (!st->in0 || !st->out0 || !st->out1 || !st->b_in0 || !st->b_out0 ||
                !st->b_out1 || !st->base_ws || !ref0 || !ref1) {
                free(ref0); free(ref1);
                snprintf(message, message_size, "OOM allocating Vectorize buffers");
                tvs_state_free(st);
                return BM_ERR_MEMORY;
            }
            float *dgms = (float *)st->in0.contents;
            for (size_t i = 0u; i < (size_t)B * M; i++) {
                float b = (float)(3.6 * tvs_u01(&rng));
                float p = (float)(0.05 + 2.4 * tvs_u01(&rng));
                dgms[i * 2u + 0u] = b;
                dgms[i * 2u + 1u] = b + p;
            }
            memcpy(st->b_in0.contents, st->in0.contents, dg_b);
            if (bm_cpu_tda_vectorize_f32(dgms, NULL, ref0, ref1, NULL,
                                         &st->vec_p, NULL) != BM_OK) {
                free(ref0); free(ref1);
                snprintf(message, message_size, "Vectorize reference failed");
                tvs_state_free(st);
                return BM_ERR_RANGE;
            }
            tvs_build_vec_mps(st);
        } else {
            const uint32_t B = (uint32_t)request->dims[0];
            const uint32_t M = (uint32_t)request->dims[1];
            st->dist_bn_p = (bm_tda_dist_params){B, M, BM_TDA_DIST_BOTTLENECK, 0u, 0u};
            st->dist_w2_p = (bm_tda_dist_params){B, M, BM_TDA_DIST_WASSERSTEIN_2, 0u, 0u};
            if (bm_tda_dist_params_check(&st->dist_bn_p) != BM_OK ||
                bm_tda_dist_params_check(&st->dist_w2_p) != BM_OK) {
                snprintf(message, message_size, "invalid DiagramDist params %ux%u", B, M);
                tvs_state_free(st);
                return BM_ERR_RANGE;
            }
            const size_t dg_b = (size_t)B * M * 2u * sizeof(float);
            const size_t dm_b = (size_t)B * B * sizeof(float);
            const size_t ws_b = (size_t)TVS_CPU_THREADS * sizeof(tvs_dist_ws);
            est_ram = 2u * (dg_b + 2u * dm_b) + 2u * dm_b + ws_b;
            if (est_ram > TVS_MAX_RAM_BYTES) {
                snprintf(message, message_size, "DiagramDist RAM %.2f GiB exceeds 6 GiB cap",
                         (double)est_ram / (double)(1ull << 30));
                tvs_state_free(st);
                return BM_ERR_RANGE;
            }
            st->in0 = tvs_alloc_shared(dg_b);
            st->out0 = tvs_alloc_shared(dm_b);
            st->out1 = tvs_alloc_shared(dm_b);
            st->b_in0 = tvs_alloc_shared(dg_b);
            st->b_out0 = tvs_alloc_shared(dm_b);
            st->b_out1 = tvs_alloc_shared(dm_b);
            st->base_ws = malloc(ws_b);
            ref0 = (float *)malloc(dm_b);
            ref1 = (float *)malloc(dm_b);
            if (!st->in0 || !st->out0 || !st->out1 || !st->b_in0 || !st->b_out0 ||
                !st->b_out1 || !st->base_ws || !ref0 || !ref1) {
                free(ref0); free(ref1);
                snprintf(message, message_size, "OOM allocating DiagramDist buffers");
                tvs_state_free(st);
                return BM_ERR_MEMORY;
            }
            float *dgms = (float *)st->in0.contents;
            for (size_t i = 0u; i < (size_t)B * M; i++) {
                float b = (float)(2.0 * tvs_u01(&rng));
                float p = (float)(0.05 + 1.5 * tvs_u01(&rng));
                dgms[i * 2u + 0u] = b;
                dgms[i * 2u + 1u] = b + p;
            }
            memcpy(st->b_in0.contents, st->in0.contents, dg_b);
            if (bm_cpu_tda_diagram_dist_f32(dgms, NULL, ref0, &st->dist_bn_p, NULL) != BM_OK ||
                bm_cpu_tda_diagram_dist_f32(dgms, NULL, ref1, &st->dist_w2_p, NULL) != BM_OK) {
                free(ref0); free(ref1);
                snprintf(message, message_size, "DiagramDist reference failed");
                tvs_state_free(st);
                return BM_ERR_RANGE;
            }
        }

        // -------------------------------------------------------------------
        // Independent Verifier Block (supports --corrupt ours / base probes)
        // -------------------------------------------------------------------
        void (^verify_side)(int, int *, char *, size_t) =
            ^(int is_ours, int *pass_out, char *chk, size_t chk_sz) {
                const int do_corrupt =
                    (is_ours && request->corrupt == VS_OURS) ||
                    (!is_ours && request->corrupt == VS_BASE);
                if (kind == TVS_HETERO_H0) {
                    const uint32_t B = st->h0_p.batch, N = st->h0_p.n_points;
                    float *d = (float *)(is_ours ? st->out0.contents : st->b_out0.contents);
                    uint32_t *b0 = (uint32_t *)(is_ours ? st->out1.contents : st->b_out1.contents);
                    if (do_corrupt) d[0] = NAN;
                    int p0 = 0; double r0 = 0.0;
                    tvs_check_f32_arr(d, ref0, (size_t)B * (N - 1u), 1e-5, &p0, &r0);
                    int b0_ok = (memcmp(b0, ref_u0, (size_t)B * sizeof(uint32_t)) == 0);
                    *pass_out = p0 && b0_ok;
                    snprintf(chk, chk_sz, "deaths rel=%.2e b0=%d", r0, b0_ok);
                } else if (kind == TVS_GPU_RIPS) {
                    uint32_t *cnt = (uint32_t *)(is_ours ? st->out0.contents : st->b_out0.contents);
                    uint32_t *eb = (uint32_t *)(is_ours ? st->out1.contents : st->b_out1.contents);
                    float *ed = (float *)(is_ours ? st->out2.contents : st->b_out2.contents);
                    uint32_t *tb = (uint32_t *)(is_ours ? st->out3.contents : st->b_out3.contents);
                    float *td = (float *)(is_ours ? st->out4.contents : st->b_out4.contents);
                    if (do_corrupt) {
                        if (cnt[1] > 0u) ed[0] = NAN;
                        else cnt[0] ^= 1u;
                    }
                    int cnt_ok = (cnt[0] == ref_u0[0] && cnt[1] == ref_u0[1] && cnt[2] == ref_u0[2]);
                    uint32_t E = ref_u0[1], F = ref_u0[2];
                    int p_ed = 0, p_td = 0; double r_ed = 0.0, r_td = 0.0;
                    tvs_check_f32_arr(ed, ref0, E, 1e-5, &p_ed, &r_ed);
                    tvs_check_f32_arr(td, ref1, F, 1e-5, &p_td, &r_td);
                    int mono_ok = cnt_ok;
                    uint64_t ex_got = 0ull, es_got = 0ull, ex_ref = 0ull, es_ref = 0ull;
                    for (uint32_t e = 0u; e < E && cnt_ok; e++) {
                        if (e + 1u < E && ed[e] > ed[e + 1u]) mono_ok = 0;
                        uint64_t kg = ((uint64_t)eb[e * 2u] << 32) | eb[e * 2u + 1u];
                        uint64_t kr = ((uint64_t)ref_u1[e * 2u] << 32) | ref_u1[e * 2u + 1u];
                        kg = (kg ^ (kg >> 30)) * 0xBF58476D1CE4E5B9ull;
                        kr = (kr ^ (kr >> 30)) * 0xBF58476D1CE4E5B9ull;
                        ex_got ^= kg; es_got += kg;
                        ex_ref ^= kr; es_ref += kr;
                    }
                    int eset_ok = cnt_ok && (ex_got == ex_ref) && (es_got == es_ref);
                    // Verify d_1 o d_2 == 0 (mod 2), exact filtration diam == max(ed), and triangle set
                    int chain_ok = cnt_ok;
                    uint64_t tx_got = 0ull, ts_got = 0ull, tx_ref = 0ull, ts_ref = 0ull;
                    for (uint32_t f = 0u; f < F && chain_ok; f++) {
                        if (f + 1u < F && td[f] > td[f + 1u]) mono_ok = 0;
                        uint32_t e0 = tb[f * 3u], e1 = tb[f * 3u + 1u], e2 = tb[f * 3u + 2u];
                        if (e0 >= E || e1 >= E || e2 >= E || !(e0 < e1 && e1 < e2)) { chain_ok = 0; break; }
                        uint32_t u0 = eb[e0 * 2u], v0 = eb[e0 * 2u + 1u];
                        uint32_t u1 = eb[e1 * 2u], v1 = eb[e1 * 2u + 1u];
                        uint32_t u2 = eb[e2 * 2u], v2 = eb[e2 * 2u + 1u];
                        if ((u0 ^ v0 ^ u1 ^ v1 ^ u2 ^ v2) != 0u) { chain_ok = 0; break; }
                        float dm = ed[e0] > ed[e1] ? ed[e0] : ed[e1];
                        if (ed[e2] > dm) dm = ed[e2];
                        if (fabsf(td[f] - dm) > 1e-6f) { chain_ok = 0; break; }
                        uint32_t vs[3] = {u0, v0, (u1 != u0 && u1 != v0) ? u1 : v1};
                        if (vs[0] > vs[1]) { uint32_t t = vs[0]; vs[0] = vs[1]; vs[1] = t; }
                        if (vs[1] > vs[2]) { uint32_t t = vs[1]; vs[1] = vs[2]; vs[2] = t; }
                        if (vs[0] > vs[1]) { uint32_t t = vs[0]; vs[0] = vs[1]; vs[1] = t; }
                        uint64_t kg = ((uint64_t)vs[2] << 40) | ((uint64_t)vs[1] << 20) | vs[0];
                        kg = (kg ^ (kg >> 30)) * 0x94D049BB133111EBull;
                        tx_got ^= kg; ts_got += kg;

                        uint32_t r0 = ref_u2[f * 3u], r1 = ref_u2[f * 3u + 1u];
                        uint32_t ru0 = ref_u1[r0 * 2u], rv0 = ref_u1[r0 * 2u + 1u];
                        uint32_t ru1 = ref_u1[r1 * 2u], rv1 = ref_u1[r1 * 2u + 1u];
                        uint32_t rs[3] = {ru0, rv0, (ru1 != ru0 && ru1 != rv0) ? ru1 : rv1};
                        if (rs[0] > rs[1]) { uint32_t t = rs[0]; rs[0] = rs[1]; rs[1] = t; }
                        if (rs[1] > rs[2]) { uint32_t t = rs[1]; rs[1] = rs[2]; rs[2] = t; }
                        if (rs[0] > rs[1]) { uint32_t t = rs[0]; rs[0] = rs[1]; rs[1] = t; }
                        uint64_t kr = ((uint64_t)rs[2] << 40) | ((uint64_t)rs[1] << 20) | rs[0];
                        kr = (kr ^ (kr >> 30)) * 0x94D049BB133111EBull;
                        tx_ref ^= kr; ts_ref += kr;
                    }
                    int tset_ok = chain_ok && (tx_got == tx_ref) && (ts_got == ts_ref);
                    *pass_out = cnt_ok && p_ed && p_td && mono_ok && eset_ok && tset_ok;
                    snprintf(chk, chk_sz, "E=%u F=%u ed=%.2e td=%.2e d1d2=%d",
                             E, F, r_ed, r_td, tset_ok);
                } else if (kind == TVS_GPU_PH) {
                    uint32_t *bt = (uint32_t *)(is_ours ? st->out0.contents : st->b_out0.contents);
                    uint32_t *pc = (uint32_t *)(is_ours ? st->out1.contents : st->b_out1.contents);
                    uint32_t *h0 = (uint32_t *)(is_ours ? st->out2.contents : st->b_out2.contents);
                    uint32_t *h1 = (uint32_t *)(is_ours ? st->out3.contents : st->b_out3.contents);
                    if (do_corrupt) bt[0] ^= 0xFFFFu;
                    int bt_ok = (bt[0] == ref_u0[0] && bt[1] == ref_u0[1] && bt[2] == ref_u0[2]);
                    int pc_ok = (pc[0] == ref_u1[0] && pc[1] == ref_u1[1] && pc[2] == ref_u1[2]);
                    int64_t chi_b = (int64_t)bt[0] - (int64_t)bt[1] + (int64_t)bt[2];
                    int64_t chi_c = (int64_t)st->ph_p.n_verts - (int64_t)st->ph_p.n_edges + (int64_t)st->ph_p.n_tris;
                    int eul_ok = (chi_b == chi_c);
                    int p0_ok = pc_ok && (memcmp(h0, ref_u2, (size_t)ref_u1[0] * 8u) == 0);
                    int p1_ok = pc_ok && (memcmp(h1, ref_u3, (size_t)ref_u1[1] * 8u) == 0);
                    *pass_out = bt_ok && pc_ok && eul_ok && p0_ok && p1_ok;
                    snprintf(chk, chk_sz, "b=(%u,%u,%u) eul=%d pairs=%d",
                             bt[0], bt[1], bt[2], eul_ok, p0_ok && p1_ok);
                } else if (kind == TVS_GPU_CUBICAL) {
                    const int is3d = (st->cub_p.nz >= 2u);
                    uint32_t *cc = (uint32_t *)(is_ours ? st->out0.contents : st->b_out0.contents);
                    uint32_t *pc = (uint32_t *)(is_ours ? st->out1.contents : st->b_out1.contents);
                    float *h0 = (float *)(is_ours ? st->out2.contents : st->b_out2.contents);
                    float *hd = (float *)(is_ours ? st->out3.contents : st->b_out3.contents);
                    if (do_corrupt) {
                        if (pc[0] > 0u) h0[0] = NAN;
                        else cc[0] ^= 1u;
                    }
                    int cc_ok = (memcmp(cc, ref_u0, 16u) == 0);
                    int pc_ok = (memcmp(pc, ref_u1, 12u) == 0);
                    int64_t chi = (int64_t)cc[0] - (int64_t)cc[1] + (int64_t)cc[2] - (int64_t)cc[3];
                    int eul_ok = (chi == 1);
                    uint32_t n0 = ref_u1[0], nd = is3d ? ref_u1[2] : ref_u1[1];
                    int p0 = 0, pd = 0; double r0 = 0.0, rd = 0.0;
                    tvs_check_f32_arr(h0, ref0, (size_t)n0 * 2u, 1e-5, &p0, &r0);
                    tvs_check_f32_arr(hd, ref1, (size_t)nd * 2u, 1e-5, &pd, &rd);
                    *pass_out = cc_ok && pc_ok && eul_ok && p0 && pd;
                    snprintf(chk, chk_sz, "chi=%lld c=(%u,%u,%u,%u) h0=%.2e hd=%.2e",
                             (long long)chi, cc[0], cc[1], cc[2], cc[3], r0, rd);
                } else if (kind == TVS_HETERO_VEC) {
                    const bm_tda_vec_params *p = &st->vec_p;
                    float *pi = (float *)(is_ours ? st->out0.contents : st->b_out0.contents);
                    float *pl = (float *)(is_ours ? st->out1.contents : st->b_out1.contents);
                    if (do_corrupt) pi[0] = NAN;
                    int p0 = 0, p1 = 0; double r0 = 0.0, r1 = 0.0;
                    tvs_check_f32_arr(pi, ref0, (size_t)p->batch * p->pi_h * p->pi_w, 5e-4, &p0, &r0);
                    tvs_check_f32_arr(pl, ref1, (size_t)p->batch * p->pl_layers * p->grid_n, 5e-4, &p1, &r1);
                    // Verify landscape ordering L_0 >= L_1 >= ... >= L_{K-1} >= 0
                    int ord_ok = 1;
                    for (uint32_t b = 0u; b < p->batch && ord_ok; b += (p->batch > 32u ? p->batch / 32u : 1u)) {
                        const float *pb = pl + (size_t)b * p->pl_layers * p->grid_n;
                        for (uint32_t g = 0u; g < p->grid_n && ord_ok; g++) {
                            if (pb[(size_t)(p->pl_layers - 1u) * p->grid_n + g] < -1e-6f) ord_ok = 0;
                            for (uint32_t k = 0u; k + 1u < p->pl_layers; k++) {
                                if (pb[(size_t)k * p->grid_n + g] + 1e-6f < pb[(size_t)(k + 1u) * p->grid_n + g]) ord_ok = 0;
                            }
                        }
                    }
                    *pass_out = p0 && p1 && ord_ok;
                    snprintf(chk, chk_sz, "PI=%.2e PL=%.2e ord=%d", r0, r1, ord_ok);
                } else {
                    const uint32_t B = st->dist_bn_p.batch;
                    float *dbn = (float *)(is_ours ? st->out0.contents : st->b_out0.contents);
                    float *dw2 = (float *)(is_ours ? st->out1.contents : st->b_out1.contents);
                    if (do_corrupt) dbn[1] = NAN;
                    int p0 = 0, p1 = 0; double r0 = 0.0, r1 = 0.0;
                    tvs_check_f32_arr(dbn, ref0, (size_t)B * B, 1e-4, &p0, &r0);
                    tvs_check_f32_arr(dw2, ref1, (size_t)B * B, 1e-4, &p1, &r1);
                    int sym_ok = 1;
                    for (uint32_t a = 0u; a < B && sym_ok; a++) {
                        if (dbn[(size_t)a * B + a] != 0.0f || dw2[(size_t)a * B + a] != 0.0f) sym_ok = 0;
                        for (uint32_t b = a + 1u; b < B; b++) {
                            if (dbn[(size_t)a * B + b] != dbn[(size_t)b * B + a] ||
                                dw2[(size_t)a * B + b] != dw2[(size_t)b * B + a]) {
                                sym_ok = 0; break;
                            }
                        }
                    }
                    *pass_out = p0 && p1 && sym_ok;
                    snprintf(chk, chk_sz, "BN=%.2e W2=%.2e sym=%d", r0, r1, sym_ok);
                }
            };

        ms = tvs_run_ours(st);
        if (ms != BM_OK) {
            free(ref0); free(ref1); free(ref_u0); free(ref_u1); free(ref_u2); free(ref_u3);
            snprintf(message, message_size, "ours failed (%s)", bm_status_str(ms));
            tvs_state_free(st);
            return ms;
        }
        verify_side(1, &pair->check_pass[VS_OURS], pair->check[VS_OURS],
                    sizeof pair->check[VS_OURS]);

        // Enumerate, verify & trial every baseline candidate
        tvs_cand cands[TVS_MAX_CANDS];
        int ncands = 0;
        if (kind == TVS_HETERO_VEC) {
            cands[ncands++] = TC_VFORCE_10C;
            cands[ncands++] = TC_GCD_10C;
            if (st->has_mps) {
                cands[ncands++] = TC_MPSG_L1;
                cands[ncands++] = TC_MPSG_L0;
                cands[ncands++] = TC_MPSG_EX_L1;
                cands[ncands++] = TC_MPSG_EX_L0;
            }
        } else {
            cands[ncands++] = TC_GCD_10C;
        }

        double best_shown = INFINITY;
        int best_idx = -1, best_pass = 0;
        char best_chk[160] = "no passing baseline";
        size_t tpos = 0u;
        pair->trials[0] = '\0';

        for (int ci = 0; ci < ncands; ci++) {
            tvs_cand c = cands[ci];
            const uint64_t vt0 = bm_cpu_now_ns();
            bm_status bs = tvs_run_base_cand(st, c);
            const uint64_t verify_ns = bm_cpu_now_ns() - vt0;
            int c_pass = 0;
            char c_chk[160] = "failed";
            if (bs == BM_OK) verify_side(0, &c_pass, c_chk, sizeof c_chk);
            double med_ns = INFINITY;
            if (bs == BM_OK && (c_pass || request->corrupt == VS_BASE)) {
                if (verify_ns >= 500000000ull) {
                    med_ns = (double)verify_ns;
                } else {
                    uint64_t w0 = bm_cpu_now_ns();
                    int wr = 0;
                    while (wr < 1 || (bm_cpu_now_ns() - w0 < TVS_TRIAL_WARM_NS && wr < 3)) {
                        if (tvs_run_base_cand(st, c) != BM_OK) break;
                        wr++;
                    }
                    double samples[TVS_TRIAL_SAMPLES];
                    int ok_s = 1;
                    for (int r = 0; r < TVS_TRIAL_SAMPLES; r++) {
                        uint64_t t0 = bm_cpu_now_ns();
                        if (tvs_run_base_cand(st, c) != BM_OK) { ok_s = 0; break; }
                        samples[r] = (double)(bm_cpu_now_ns() - t0);
                    }
                    if (ok_s) {
                        qsort(samples, TVS_TRIAL_SAMPLES, sizeof(double), tvs_cmp_double);
                        med_ns = samples[TVS_TRIAL_SAMPLES / 2];
                    }
                }
            }
            const char *cname = tvs_cand_name(c);
            if (tpos + 1u < sizeof pair->trials) {
                const size_t rem_sz = sizeof pair->trials - tpos;
                int nwr = snprintf(pair->trials + tpos, rem_sz, "%s%s=%.4g",
                                   tpos > 0u ? " " : "", cname,
                                   isfinite(med_ns) ? med_ns : INFINITY);
                if (nwr > 0) {
                    tpos = ((size_t)nwr < rem_sz)
                               ? (tpos + (size_t)nwr)
                               : (sizeof pair->trials - 1u);
                }
            }
            double sh = isfinite(med_ns) ? tvs_shown_4g(med_ns) : INFINITY;
            if ((c_pass && (!best_pass || sh < best_shown)) || best_idx < 0) {
                best_shown = sh; best_idx = ci; best_pass = c_pass;
                snprintf(best_chk, sizeof best_chk, "%s", c_chk);
            }
        }

        // Ideal single-pass bytes and arithmetic FLOPs
        if (kind == TVS_HETERO_H0) {
            double b = (double)st->h0_p.batch, n = (double)st->h0_p.n_points, d = (double)st->h0_p.dim;
            pair->bytes = b * (n * d * 4.0 + n * 4.0);
            pair->flops = b * (0.5 * n * n * (3.0 * d + 2.0));
        } else if (kind == TVS_GPU_RIPS) {
            double n = (double)st->rips_p.n_points, d = (double)st->rips_p.dim;
            double e = (double)ref_u0[1], f = (double)ref_u0[2];
            pair->bytes = n * d * 4.0 + e * 12.0 + f * 16.0;
            pair->flops = 0.5 * n * n * (3.0 * d) + f * 12.0;
        } else if (kind == TVS_GPU_PH) {
            double v = (double)st->ph_p.n_verts, e = (double)st->ph_p.n_edges, f = (double)st->ph_p.n_tris;
            pair->bytes = e * 8.0 + f * 12.0 + (v + e) * 8.0;
            pair->flops = (e + f) * 16.0;
        } else if (kind == TVS_GPU_CUBICAL) {
            double v = (double)st->cub_p.nx * st->cub_p.ny * st->cub_p.nz;
            pair->bytes = v * 6.0;
            pair->flops = v * 80.0;
        } else if (kind == TVS_HETERO_VEC) {
            double b = (double)st->vec_p.batch, m = (double)st->vec_p.max_bars;
            double h = (double)st->vec_p.pi_h, w = (double)st->vec_p.pi_w;
            double k = (double)st->vec_p.pl_layers, g = (double)st->vec_p.grid_n;
            pair->bytes = b * (m * 8.0 + h * w * 4.0 + k * g * 4.0);
            pair->flops = b * (2.0 * h * w * m + m * (h + w) * 10.0 + m * g * 6.0);
        } else {
            double b = (double)st->dist_bn_p.batch, m = (double)st->dist_bn_p.max_bars;
            double np = 0.5 * b * (b - 1.0);
            pair->bytes = b * m * 8.0 + 2.0 * b * b * 4.0;
            pair->flops = np * (m * m * 40.0 + m * m * m * 2.0);
        }

        free(ref0); free(ref1); free(ref_u0); free(ref_u1); free(ref_u2); free(ref_u3);

        if (best_idx < 0) {
            snprintf(message, message_size, "no baseline candidate succeeded");
            tvs_state_free(st);
            return BM_ERR_UNSUPPORTED;
        }
        st->base_cand = cands[best_idx];
        snprintf(pair->base_call, sizeof pair->base_call, "%s",
                 tvs_cand_name(st->base_cand));
        pair->check_pass[VS_BASE] = best_pass;
        snprintf(pair->check[VS_BASE], sizeof pair->check[VS_BASE], "%s", best_chk);

        pair->calls = 1u;
        pair->state = st;
        pair->sample = tvs_sample;
        pair->release = tvs_state_free;
        return BM_OK;
    }
}
