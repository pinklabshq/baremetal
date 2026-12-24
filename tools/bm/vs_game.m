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
#include <time.h>

#include "vs.h"

#include <baremetal/game.h>
#include <baremetal/status.h>
#include <baremetal/timing.h>

#define GVS_CPU_THREADS 10u
#define GVS_TRIAL_SAMPLES 3
#define GVS_TRIAL_WARM_NS 15000000ull
#define GVS_SPIN_TIMEOUT_NS 60000000000ull
#define GVS_MAX_CANDS 8
#define GVS_MAX_RAM_BYTES (6ull << 30)

typedef enum gvs_kind {
    GVS_ZEROSUM = 0,
    GVS_CFR = 1,
    GVS_QRE = 2,
    GVS_CE = 3,
    GVS_REPLICATOR = 4,
    GVS_SHAPLEY = 5,
} gvs_kind;

typedef enum gvs_cand {
    GC_GCD_10C = 0,
    GC_VFORCE_10C = 1,
    GC_VDSP_10C = 2,
    GC_LAPACK_10C = 3,
    GC_MPSG_EXL1 = 4,
    GC_MPSG_EXL0 = 5,
    GC_MPSG_L1 = 6,
    GC_MPSG_L0 = 7,
} gvs_cand;

static id<MTLDevice> g_gvs_dev;
static id<MTLCommandQueue> g_gvs_q;
static id<MTLSharedEvent> g_gvs_ev;
static uint64_t g_gvs_sig;

static bm_status gvs_open_metal(char *message, size_t message_size)
{
    if (g_gvs_dev != nil) return BM_OK;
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
    g_gvs_dev = dev;
    g_gvs_q = q;
    g_gvs_ev = ev;
    return BM_OK;
}

static const char *gvs_cand_name(gvs_cand c)
{
    switch (c) {
    case GC_GCD_10C: return "gcd.10c";
    case GC_VFORCE_10C: return "vforce.10c";
    case GC_VDSP_10C: return "vdsp.10c";
    case GC_LAPACK_10C: return "lapack.10c";
    case GC_MPSG_EXL1: return "mpsg.exl1";
    case GC_MPSG_EXL0: return "mpsg.exl0";
    case GC_MPSG_L1: return "mpsg.l1.ev";
    case GC_MPSG_L0: return "mpsg.l0.ev";
    }
    return "unknown";
}

static int gvs_cmp_double(const void *a, const void *b)
{
    double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}

static double gvs_shown_4g(double ns)
{
    char buf[64];
    snprintf(buf, sizeof buf, "%.4g", ns);
    return strtod(buf, NULL);
}

static id<MTLBuffer> gvs_alloc_shared(size_t bytes)
{
    size_t sz = bytes > 64u ? bytes : 64u;
    return [g_gvs_dev newBufferWithLength:sz
                                  options:MTLResourceStorageModeShared];
}

static inline bm_game_buf gvs_buf(id<MTLBuffer> b)
{
    bm_game_buf r = {(__bridge void *)b, 0u};
    return r;
}

static inline bm_game_buf gvs_null(void)
{
    bm_game_buf r = {NULL, 0u};
    return r;
}

static double gvs_max_abs(const float *a, const float *b, size_t n)
{
    double mx = 0.0;
    for (size_t i = 0u; i < n; i++) {
        if (!isfinite(a[i]) || !isfinite(b[i])) return INFINITY;
        double d = fabs((double)a[i] - (double)b[i]);
        if (d > mx) mx = d;
    }
    return mx;
}

static double gvs_rel_l2(const float *a, const float *b, size_t n)
{
    double num = 0.0, den = 0.0;
    for (size_t i = 0u; i < n; i++) {
        if (!isfinite(a[i]) || !isfinite(b[i])) return INFINITY;
        double d = (double)a[i] - (double)b[i];
        num += d * d;
        den += (double)b[i] * (double)b[i];
    }
    return sqrt(num) / (sqrt(den) + 1.0e-12);
}

static bm_status gvs_wait_mps_cb(MPSCommandBuffer *mcb)
{
    const uint64_t sig = ++g_gvs_sig;
    [mcb encodeSignalEvent:g_gvs_ev value:sig];
    [mcb commit];
    const uint64_t t0 = clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
    while (g_gvs_ev.signaledValue < sig) {
        if (clock_gettime_nsec_np(CLOCK_UPTIME_RAW) - t0 > GVS_SPIN_TIMEOUT_NS) {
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

typedef struct gvs_mps_bundle {
    MPSGraph *g;
    NSArray<MPSGraphTensor *> *feed_order;
    NSArray<MPSGraphTensor *> *target_order;
    MPSGraphExecutionDescriptor *ed_l1;
    MPSGraphExecutionDescriptor *ed_l0;
    MPSGraphExecutable *ex_l1;
    MPSGraphExecutable *ex_l0;
} gvs_mps_bundle;

typedef struct gvs_mps_args {
    NSDictionary<MPSGraphTensor *, MPSGraphTensorData *> *feeds;
    NSDictionary<MPSGraphTensor *, MPSGraphTensorData *> *results;
    NSArray<MPSGraphTensorData *> *ex_l1_in;
    NSArray<MPSGraphTensorData *> *ex_l1_out;
    NSArray<MPSGraphTensorData *> *ex_l0_in;
    NSArray<MPSGraphTensorData *> *ex_l0_out;
} gvs_mps_args;

static void gvs_mps_bundle_clear(gvs_mps_bundle *b)
{
    b->g = nil;
    b->feed_order = nil;
    b->target_order = nil;
    b->ed_l1 = nil;
    b->ed_l0 = nil;
    b->ex_l1 = nil;
    b->ex_l0 = nil;
}

static void gvs_mps_args_clear(gvs_mps_args *a)
{
    a->feeds = nil;
    a->results = nil;
    a->ex_l1_in = nil;
    a->ex_l1_out = nil;
    a->ex_l0_in = nil;
    a->ex_l0_out = nil;
}

static int gvs_bundle_compile(gvs_mps_bundle *b, MPSGraph *g,
                              NSArray<MPSGraphTensor *> *feeds,
                              NSArray<MPSGraphShapedType *> *feed_types,
                              NSArray<MPSGraphTensor *> *targets)
{
    gvs_mps_bundle_clear(b);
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
    MPSGraphDevice *mdev = [MPSGraphDevice deviceWithMTLDevice:g_gvs_dev];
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
        gvs_mps_bundle_clear(b);
        return 0;
    }
    return 1;
}

static int gvs_args_build(const gvs_mps_bundle *b,
                          NSArray<MPSGraphTensorData *> *in_data,
                          NSArray<MPSGraphTensorData *> *out_data,
                          gvs_mps_args *a)
{
    gvs_mps_args_clear(a);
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

static void gvs_encode_mps_step(MPSCommandBuffer *mcb, const gvs_mps_bundle *b,
                                const gvs_mps_args *a, gvs_cand cand)
{
    if (cand == GC_MPSG_EXL1 && b->ex_l1 != nil) {
        [b->ex_l1 encodeToCommandBuffer:mcb
                            inputsArray:a->ex_l1_in
                           resultsArray:a->ex_l1_out
                    executionDescriptor:nil];
    } else if (cand == GC_MPSG_EXL0 && b->ex_l0 != nil) {
        [b->ex_l0 encodeToCommandBuffer:mcb
                            inputsArray:a->ex_l0_in
                           resultsArray:a->ex_l0_out
                    executionDescriptor:nil];
    } else if (cand == GC_MPSG_L1) {
        [b->g encodeToCommandBuffer:mcb
                              feeds:a->feeds
                   targetOperations:nil
                  resultsDictionary:a->results
                executionDescriptor:b->ed_l1];
    } else {
        [b->g encodeToCommandBuffer:mcb
                              feeds:a->feeds
                   targetOperations:nil
                  resultsDictionary:a->results
                executionDescriptor:b->ed_l0];
    }
}

static inline uint32_t gvs_rng(uint32_t *s)
{
    uint32_t x = *s;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    *s = x;
    return x;
}

static inline float gvs_randf(uint32_t *s, float lo, float hi)
{
    return lo + (hi - lo) * ((float)(gvs_rng(s) & 0xFFFFFFu) / 16777216.0f);
}

// ---------------------------------------------------------------------------
// CFR Tree Precomputed Host Info (Used Exclusively by Independent Baselines)
// ---------------------------------------------------------------------------

typedef struct gvs_cfr_host_topo {
    uint32_t is_node_off[BM_GAME_CFR_MAX_INFOSETS];
    uint32_t is_node_cnt[BM_GAME_CFR_MAX_INFOSETS];
    uint32_t info_level[BM_GAME_CFR_MAX_INFOSETS];
    uint32_t is_nodes[BM_GAME_CFR_MAX_NODES];
    float reach_c[BM_GAME_CFR_MAX_NODES];
} gvs_cfr_host_topo;

// ---------------------------------------------------------------------------
// Benchmark State Shared Across All 6 Computational Game Theory Cases
// ---------------------------------------------------------------------------

typedef struct gvs_state {
    gvs_kind kind;
    gvs_cand best_cand;
    uint32_t d0, d1, d2;
    bm_gpu_game *ctx;

    bm_game_zerosum_params zs_p;
    bm_game_cfr_params cfr_p;
    bm_game_qre_params qre_p;
    bm_game_ce_params ce_p;
    bm_game_replicator_params rep_p;
    bm_game_shapley_params shap_p;
    gvs_cfr_host_topo cfr_topo;

    // Shared Metal buffers: inputs, ours outputs, base outputs
    id<MTLBuffer> in0, in1, in2, in3, in4, in5;
    id<MTLBuffer> o0, o1, o2;
    id<MTLBuffer> b0, b1, b2;

    // MPSGraph scratch & ping-pong buffers (up to 18 buffers for zerosum/ce/rep)
    id<MTLBuffer> mps_bufs[22];
    int n_mps_bufs;

    // Standalone reference outputs
    float *ref0, *ref1, *ref2;

    // Pre-allocated zero-malloc CPU workspaces
    void *ws_base;
    size_t ws_stride;

    // MPSGraph bundles & pre-bound argument tables
    int has_mps;
    gvs_mps_bundle m_prep, m_step, m_rst, m_fin;
    gvs_mps_args a_prep, a_ping, a_pong, a_rst_a, a_rst_b, a_fin_a, a_fin_b;
    gvs_mps_args a_single, a_first;
} gvs_state;

static void gvs_release(void *vstate)
{
    if (vstate == NULL) return;
    @autoreleasepool {
        gvs_state *s = (gvs_state *)vstate;
        bm_gpu_game_free(s->ctx);
        free(s->ref0);
        free(s->ref1);
        free(s->ref2);
        free(s->ws_base);
        s->in0 = nil;
        s->in1 = nil;
        s->in2 = nil;
        s->in3 = nil;
        s->in4 = nil;
        s->in5 = nil;
        s->o0 = nil;
        s->o1 = nil;
        s->o2 = nil;
        s->b0 = nil;
        s->b1 = nil;
        s->b2 = nil;
        for (int i = 0; i < 22; i++) s->mps_bufs[i] = nil;
        gvs_mps_bundle_clear(&s->m_prep);
        gvs_mps_bundle_clear(&s->m_step);
        gvs_mps_bundle_clear(&s->m_rst);
        gvs_mps_bundle_clear(&s->m_fin);
        gvs_mps_args_clear(&s->a_prep);
        gvs_mps_args_clear(&s->a_ping);
        gvs_mps_args_clear(&s->a_pong);
        gvs_mps_args_clear(&s->a_rst_a);
        gvs_mps_args_clear(&s->a_rst_b);
        gvs_mps_args_clear(&s->a_fin_a);
        gvs_mps_args_clear(&s->a_fin_b);
        gvs_mps_args_clear(&s->a_single);
        gvs_mps_args_clear(&s->a_first);
        free(s);
    }
}

// ---------------------------------------------------------------------------
// Deterministic Problem Generators (All 6 Computational Game Theory Pillars)
// ---------------------------------------------------------------------------

static void gvs_gen_zerosum(uint32_t ng, uint32_t m, float *a)
{
    uint32_t rng = 0x19500001u ^ (ng * 17u) ^ (m * 257u);
    const size_t mn = (size_t)m * m;
    for (uint32_t g = 0u; g < ng; g++) {
        float *ag = a + (size_t)g * mn;
        float sc = 0.5f + 2.0f * gvs_randf(&rng, 0.0f, 1.0f);
        float sh = gvs_randf(&rng, -1.0f, 1.0f);
        for (uint32_t r = 0u; r < m; r++) {
            for (uint32_t c = 0u; c < m; c++) {
                ag[r * m + c] = sc * gvs_randf(&rng, -1.0f, 1.0f) + sh;
            }
        }
    }
}

// Builds an exact arbitrary-size imperfect-information extensive-form game tree
// with n_nodes == Nodes (for any Nodes in [7, 512]), n_edges == Nodes - 1,
// chance root, P1 and P2 information sets sharing sibling deals, and terminals.
static int gvs_gen_cfr_tree(uint32_t ng, uint32_t nodes, uint32_t n_iters,
                            bm_game_cfr_params *p_out, uint32_t *node_meta,
                            uint32_t *edge_child, float *edge_prob,
                            uint32_t *level_off, uint32_t *info_meta,
                            float *payoffs, gvs_cfr_host_topo *topo_out)
{
    if (nodes < 7u || nodes > BM_GAME_CFR_MAX_NODES) {
        return 0;
    }
    uint32_t n1 = 0u, n2 = 0u, n_levels = 4u;
    if (nodes == 7u) {
        // 1 chance root + 2 P1 nodes + 4 terminals (3 levels)
        n1 = 2u;
        n2 = 0u;
        n_levels = 3u;
    } else if (nodes == 8u) {
        // 1 chance root + 1 P1 (3 actions) + 1 P2 (2 actions) + 4 terminals
        // Handled via exact 3-level tree: 1 chance root (3 deals) + 2 P1 (2 act) + 1 term = 8?
        // Simpler: 1 chance root (3 deals) -> 2 P1 (2 act each) + 1 term at L1 -> 4 terms at L2 = 1+3+4=8!
        n1 = 2u;
        n2 = 0u;
        n_levels = 3u;
    } else {
        // Exact decomposition: nodes = 1 + 3*n1 + 2*n2 with 1 <= n2 <= 2*n1.
        uint32_t rem = nodes - 1u;
        n1 = rem / 5u;
        if (n1 < 2u) n1 = 2u;
        if (((rem - 3u * n1) & 1u) != 0u) n1++;
        while (3u * n1 + 2u > rem && n1 > 2u) n1 -= 2u;
        while (7u * n1 < rem) n1 += 2u;
        if (3u * n1 > rem || ((rem - 3u * n1) & 1u) != 0u) return 0;
        n2 = (rem - 3u * n1) / 2u;
        if (n2 > 2u * n1) return 0;
        n_levels = (n2 > 0u) ? 4u : 3u;
    }

    uint32_t i1 = n1 < 32u ? n1 : 32u;
    if (i1 > 2u && n1 >= 4u) i1 = (n1 / 2u < 32u) ? (n1 / 2u) : 32u;
    uint32_t i2 = (n2 == 0u) ? 0u : (n2 < 32u ? n2 : 32u);
    if (i2 > 2u && n2 >= 4u) i2 = (n2 / 2u < 32u) ? (n2 / 2u) : 32u;
    uint32_t n_infosets = i1 + i2;
    uint32_t total_actions = 2u * n_infosets;
    uint32_t n_edges = nodes - 1u;

    *p_out = bm_game_cfr_params_default(ng, nodes, n_edges, n_levels, n_infosets,
                                        total_actions, n_iters);

    for (uint32_t iset = 0u; iset < i1; iset++) {
        info_meta[iset * 4u + 0u] = 1u;
        info_meta[iset * 4u + 1u] = iset * 2u;
        info_meta[iset * 4u + 2u] = 2u;
        info_meta[iset * 4u + 3u] = 0u;
    }
    for (uint32_t iset = 0u; iset < i2; iset++) {
        uint32_t id = i1 + iset;
        info_meta[id * 4u + 0u] = 2u;
        info_meta[id * 4u + 1u] = id * 2u;
        info_meta[id * 4u + 2u] = 2u;
        info_meta[id * 4u + 3u] = 0u;
    }

    uint32_t e_cur = 0u;
    if (nodes == 8u) {
        level_off[0] = 0u;
        level_off[1] = 1u;
        level_off[2] = 4u;
        level_off[3] = 8u;
        // Root chance node -> 3 children (nodes 1, 2 = P1; node 3 = terminal)
        node_meta[0] = BM_GAME_CFR_NODE_CHANCE;
        node_meta[1] = 0u;
        node_meta[2] = 0u;
        node_meta[3] = 3u;
        for (uint32_t k = 0u; k < 3u; k++) {
            edge_child[e_cur] = 1u + k;
            edge_prob[e_cur] = 1.0f / 3.0f;
            e_cur++;
        }
        // P1 nodes 1, 2 -> terminals 4..7
        for (uint32_t k = 0u; k < 2u; k++) {
            uint32_t u = 1u + k;
            node_meta[u * 4u + 0u] = BM_GAME_CFR_NODE_PLAYER1;
            node_meta[u * 4u + 1u] = k % i1;
            node_meta[u * 4u + 2u] = e_cur;
            node_meta[u * 4u + 3u] = 2u;
            edge_child[e_cur] = 4u + 2u * k;
            edge_prob[e_cur++] = 0.0f;
            edge_child[e_cur] = 4u + 2u * k + 1u;
            edge_prob[e_cur++] = 0.0f;
        }
        node_meta[3u * 4u + 0u] = BM_GAME_CFR_NODE_TERMINAL;
        node_meta[3u * 4u + 1u] = 0u;
        node_meta[3u * 4u + 2u] = 0u;
        node_meta[3u * 4u + 3u] = 0u;
        for (uint32_t u = 4u; u < 8u; u++) {
            node_meta[u * 4u + 0u] = BM_GAME_CFR_NODE_TERMINAL;
            node_meta[u * 4u + 1u] = 0u;
            node_meta[u * 4u + 2u] = 0u;
            node_meta[u * 4u + 3u] = 0u;
        }
    } else {
        uint32_t l1_start = 1u;
        uint32_t l2_start = 1u + n1;
        uint32_t l3_start = 1u + 3u * n1;
        level_off[0] = 0u;
        level_off[1] = l1_start;
        level_off[2] = l2_start;
        level_off[3] = l3_start;
        if (n_levels == 4u) level_off[4] = nodes;

        // Level 0: chance root -> n1 P1 nodes
        node_meta[0] = BM_GAME_CFR_NODE_CHANCE;
        node_meta[1] = 0u;
        node_meta[2] = 0u;
        node_meta[3] = n1;
        for (uint32_t k = 0u; k < n1; k++) {
            edge_child[e_cur] = l1_start + k;
            edge_prob[e_cur] = 1.0f / (float)n1;
            e_cur++;
        }
        // Level 1: n1 P1 nodes -> 2*n1 Level-2 nodes
        for (uint32_t k = 0u; k < n1; k++) {
            uint32_t u = l1_start + k;
            node_meta[u * 4u + 0u] = BM_GAME_CFR_NODE_PLAYER1;
            node_meta[u * 4u + 1u] = k % i1;
            node_meta[u * 4u + 2u] = e_cur;
            node_meta[u * 4u + 3u] = 2u;
            edge_child[e_cur] = l2_start + 2u * k;
            edge_prob[e_cur++] = 0.0f;
            edge_child[e_cur] = l2_start + 2u * k + 1u;
            edge_prob[e_cur++] = 0.0f;
        }
        // Level 2: first n2 are P2 decision nodes, rest are terminals
        for (uint32_t k = 0u; k < 2u * n1; k++) {
            uint32_t u = l2_start + k;
            if (k < n2) {
                node_meta[u * 4u + 0u] = BM_GAME_CFR_NODE_PLAYER2;
                node_meta[u * 4u + 1u] = i1 + (k % i2);
                node_meta[u * 4u + 2u] = e_cur;
                node_meta[u * 4u + 3u] = 2u;
                edge_child[e_cur] = l3_start + 2u * k;
                edge_prob[e_cur++] = 0.0f;
                edge_child[e_cur] = l3_start + 2u * k + 1u;
                edge_prob[e_cur++] = 0.0f;
            } else {
                node_meta[u * 4u + 0u] = BM_GAME_CFR_NODE_TERMINAL;
                node_meta[u * 4u + 1u] = 0u;
                node_meta[u * 4u + 2u] = 0u;
                node_meta[u * 4u + 3u] = 0u;
            }
        }
        // Level 3: 2*n2 terminal nodes
        for (uint32_t u = l3_start; u < nodes; u++) {
            node_meta[u * 4u + 0u] = BM_GAME_CFR_NODE_TERMINAL;
            node_meta[u * 4u + 1u] = 0u;
            node_meta[u * 4u + 2u] = 0u;
            node_meta[u * 4u + 3u] = 0u;
        }
    }

    // Build host topology summary for standalone CPU baselines
    memset(topo_out, 0, sizeof *topo_out);
    for (uint32_t iset = 0u; iset < n_infosets; iset++) {
        topo_out->info_level[iset] = UINT32_MAX;
    }
    for (uint32_t lv = 0u; lv < n_levels; lv++) {
        for (uint32_t u = level_off[lv]; u < level_off[lv + 1u]; u++) {
            uint32_t tp = node_meta[u * 4u + 0u];
            if (tp == BM_GAME_CFR_NODE_PLAYER1 || tp == BM_GAME_CFR_NODE_PLAYER2) {
                uint32_t iset = node_meta[u * 4u + 1u];
                topo_out->is_node_cnt[iset]++;
                topo_out->info_level[iset] = lv;
            }
        }
    }
    uint32_t cur = 0u;
    for (uint32_t iset = 0u; iset < n_infosets; iset++) {
        topo_out->is_node_off[iset] = cur;
        cur += topo_out->is_node_cnt[iset];
    }
    uint32_t fill[BM_GAME_CFR_MAX_INFOSETS];
    memcpy(fill, topo_out->is_node_off, n_infosets * sizeof(uint32_t));
    for (uint32_t u = 0u; u < nodes; u++) {
        uint32_t tp = node_meta[u * 4u + 0u];
        if (tp == BM_GAME_CFR_NODE_PLAYER1 || tp == BM_GAME_CFR_NODE_PLAYER2) {
            uint32_t iset = node_meta[u * 4u + 1u];
            topo_out->is_nodes[fill[iset]++] = u;
        }
    }
    topo_out->reach_c[0] = 1.0f;
    for (uint32_t lv = 0u; lv < n_levels; lv++) {
        for (uint32_t u = level_off[lv]; u < level_off[lv + 1u]; u++) {
            uint32_t tp = node_meta[u * 4u + 0u];
            uint32_t es = node_meta[u * 4u + 2u];
            uint32_t ec = node_meta[u * 4u + 3u];
            float rc = topo_out->reach_c[u];
            for (uint32_t k = 0u; k < ec; k++) {
                uint32_t ch = edge_child[es + k];
                topo_out->reach_c[ch] =
                    (tp == BM_GAME_CFR_NODE_CHANCE) ? (rc * edge_prob[es + k]) : rc;
            }
        }
    }

    // Seed batched terminal payoffs across ng games
    uint32_t rng = 0x19500002u ^ (ng * 31u) ^ (nodes * 131u);
    for (uint32_t g = 0u; g < ng; g++) {
        float *pg = payoffs + (size_t)g * nodes;
        for (uint32_t u = 0u; u < nodes; u++) {
            if (node_meta[u * 4u + 0u] == BM_GAME_CFR_NODE_TERMINAL) {
                pg[u] = gvs_randf(&rng, -2.0f, 2.0f);
            } else {
                pg[u] = 0.0f;
            }
        }
    }
    return 1;
}

static void gvs_gen_bimatrix(uint32_t ng, uint32_t m, float *a, float *b,
                             uint32_t seed)
{
    uint32_t rng = seed ^ (ng * 19u) ^ (m * 263u);
    const size_t mn = (size_t)m * m;
    for (uint32_t g = 0u; g < ng; g++) {
        float *ag = a + (size_t)g * mn;
        float *bg = b + (size_t)g * mn;
        for (size_t i = 0u; i < mn; i++) {
            ag[i] = gvs_randf(&rng, -1.0f, 1.0f);
            bg[i] = gvs_randf(&rng, -1.0f, 1.0f);
        }
    }
}

static void gvs_gen_replicator(uint32_t ng, uint32_t m, float *a, float *x0)
{
    uint32_t rng = 0x19500005u ^ (ng * 23u) ^ (m * 271u);
    const size_t mm = (size_t)m * m;
    for (uint32_t g = 0u; g < ng; g++) {
        float *ag = a + (size_t)g * mm;
        float *xg = x0 + (size_t)g * m;
        for (size_t i = 0u; i < mm; i++) ag[i] = gvs_randf(&rng, -1.0f, 1.0f);
        float s = 0.0f;
        for (uint32_t i = 0u; i < m; i++) {
            xg[i] = gvs_randf(&rng, 0.2f, 1.8f);
            s += xg[i];
        }
        for (uint32_t i = 0u; i < m; i++) xg[i] /= s;
    }
}

static void gvs_gen_shapley(uint32_t ng, uint32_t np, float *v)
{
    uint32_t rng = 0x19500006u ^ (ng * 29u) ^ (np * 277u);
    const size_t nc = (size_t)1u << np;
    for (uint32_t g = 0u; g < ng; g++) {
        float *vg = v + (size_t)g * nc;
        float w[20];
        for (uint32_t i = 0u; i < np; i++) w[i] = gvs_randf(&rng, 0.5f, 3.0f);
        vg[0] = 0.0f;
        for (size_t s = 1u; s < nc; s++) {
            uint32_t lb = (uint32_t)__builtin_ctz((uint32_t)s);
            uint32_t pop = (uint32_t)__builtin_popcount((uint32_t)s);
            float base = vg[s ^ ((size_t)1u << lb)] + w[lb];
            vg[s] = base + 0.05f * (float)(pop * pop) +
                    0.02f * gvs_randf(&rng, -1.0f, 1.0f);
        }
    }
}

// ---------------------------------------------------------------------------
// Independent CPU Baselines (ZERO calls into libbaremetal!)
// ---------------------------------------------------------------------------

// Pillar 1 CPU Baselines: Zero-Sum OMWU (Accelerate vForce+vDSP vs 10-core GCD)
static void gvs_zerosum_base_cpu(const gvs_state *s, int use_accel)
{
    const uint32_t ng = s->d0, m = s->d1, n_iters = s->d2, mn = m * m;
    const float *a_all = (const float *)s->in0.contents;
    float *x_all = (float *)s->b0.contents;
    float *y_all = (float *)s->b1.contents;
    const float eta = 0.5f;
    const float inv_m = 1.0f / (float)m;

    dispatch_apply(GVS_CPU_THREADS, DISPATCH_APPLY_AUTO, ^(size_t tid) {
        uint32_t g0 = (uint32_t)(((uint64_t)ng * tid) / GVS_CPU_THREADS);
        uint32_t g1 = (uint32_t)(((uint64_t)ng * (tid + 1u)) / GVS_CPU_THREADS);
        float *ws = (float *)s->ws_base + tid * s->ws_stride;
        float *an = ws;
        float *ant = an + mn;
        float *x = ant + mn, *y = x + m, *xb = y + m, *yb = xb + m;
        float *u = yb + m, *w = u + m, *gxp = w + m, *gyp = gxp + m;
        float *gx = gyp + m, *gy = gx + m;
        int im = (int)m;

        for (uint32_t g = g0; g < g1; g++) {
            const float *ag = a_all + (size_t)g * mn;
            float amin = INFINITY, amax = -INFINITY;
            for (uint32_t i = 0u; i < mn; i++) {
                if (ag[i] < amin) amin = ag[i];
                if (ag[i] > amax) amax = ag[i];
            }
            float hs = 0.5f * amax - 0.5f * amin;
            float mid = 0.5f * amax + 0.5f * amin;
            if (!(hs >= FLT_MIN)) {
                for (uint32_t i = 0u; i < m; i++) {
                    x_all[(size_t)g * m + i] = inv_m;
                    y_all[(size_t)g * m + i] = inv_m;
                }
                continue;
            }
            for (uint32_t r = 0u; r < m; r++) {
                for (uint32_t c = 0u; c < m; c++) {
                    float nv = (ag[r * m + c] - mid) / hs;
                    an[r * m + c] = nv;
                    ant[c * m + r] = nv;
                }
                x[r] = inv_m;
                y[r] = inv_m;
                xb[r] = 0.0f;
                yb[r] = 0.0f;
                u[r] = 0.0f;
                w[r] = 0.0f;
                gxp[r] = 0.0f;
                gyp[r] = 0.0f;
            }
            float w_sum = 0.0f;
            for (uint32_t it = 0u; it < n_iters; it++) {
                if (use_accel) {
                    vDSP_mmul(an, 1, y, 1, gx, 1, m, 1, m);
                    vDSP_mmul(ant, 1, x, 1, gy, 1, m, 1, m);
                } else {
                    for (uint32_t r = 0u; r < m; r++) {
                        float sx = 0.0f, sy = 0.0f;
                        const float *ar = an + r * m, *atr = ant + r * m;
                        for (uint32_t c = 0u; c < m; c++) {
                            sx += ar[c] * y[c];
                            sy += atr[c] * x[c];
                        }
                        gx[r] = sx;
                        gy[r] = sy;
                    }
                }
                float umx = -INFINITY, wmx = -INFINITY;
                if (it == 0u) {
                    for (uint32_t i = 0u; i < m; i++) {
                        u[i] -= eta * gx[i];
                        gxp[i] = gx[i];
                        w[i] += eta * gy[i];
                        gyp[i] = gy[i];
                        if (u[i] > umx) umx = u[i];
                        if (w[i] > wmx) wmx = w[i];
                    }
                } else {
                    for (uint32_t i = 0u; i < m; i++) {
                        u[i] -= eta * (2.0f * gx[i] - gxp[i]);
                        gxp[i] = gx[i];
                        w[i] += eta * (2.0f * gy[i] - gyp[i]);
                        gyp[i] = gy[i];
                        if (u[i] > umx) umx = u[i];
                        if (w[i] > wmx) wmx = w[i];
                    }
                }
                for (uint32_t i = 0u; i < m; i++) {
                    float du = u[i] - umx;
                    u[i] = du < -60.0f ? -60.0f : du;
                    float dw = w[i] - wmx;
                    w[i] = dw < -60.0f ? -60.0f : dw;
                }
                if (use_accel) {
                    vvexpf(x, u, &im);
                    vvexpf(y, w, &im);
                } else {
                    for (uint32_t i = 0u; i < m; i++) {
                        x[i] = expf(u[i]);
                        y[i] = expf(w[i]);
                    }
                }
                float sx = 0.0f, sy = 0.0f;
                for (uint32_t i = 0u; i < m; i++) {
                    sx += x[i];
                    sy += y[i];
                }
                float wt = (float)(it + 1u);
                w_sum += wt;
                for (uint32_t i = 0u; i < m; i++) {
                    x[i] /= sx;
                    y[i] /= sy;
                    xb[i] += wt * x[i];
                    yb[i] += wt * y[i];
                }
            }
            float *xo = x_all + (size_t)g * m;
            float *yo = y_all + (size_t)g * m;
            for (uint32_t i = 0u; i < m; i++) {
                xo[i] = xb[i] / w_sum;
                yo[i] = yb[i] / w_sum;
            }
        }
    });
}

// Pillar 2 CPU Baselines: Extensive-Form CFR+ (vForce/vDSP vs 10-core GCD)
static void gvs_cfr_base_cpu(const gvs_state *s, int use_accel)
{
    const bm_game_cfr_params *p = &s->cfr_p;
    const uint32_t ng = p->n_games, nn = p->n_nodes, nl = p->n_levels;
    const uint32_t ni = p->n_infosets, ta = p->total_actions, n_iters = p->n_iters;
    const uint32_t *nmeta = (const uint32_t *)s->in0.contents;
    const uint32_t *echild = (const uint32_t *)s->in1.contents;
    const float *eprob = (const float *)s->in2.contents;
    const uint32_t *loff = (const uint32_t *)s->in3.contents;
    const uint32_t *imeta = (const uint32_t *)s->in4.contents;
    const float *pay_all = (const float *)s->in5.contents;
    float *strat_all = (float *)s->b0.contents;
    float *diag_all = (float *)s->b1.contents;
    const gvs_cfr_host_topo *topo = &s->cfr_topo;

    dispatch_apply(GVS_CPU_THREADS, DISPATCH_APPLY_AUTO, ^(size_t tid) {
        uint32_t g0 = (uint32_t)(((uint64_t)ng * tid) / GVS_CPU_THREADS);
        uint32_t g1 = (uint32_t)(((uint64_t)ng * (tid + 1u)) / GVS_CPU_THREADS);
        float *ws = (float *)s->ws_base + tid * s->ws_stride;
        float *reg = ws;
        float *sig = reg + ta;
        float *ssum = sig + ta;
        float *val = ssum + ta;
        float *r1 = val + nn;
        float *r2 = r1 + nn;
        float *br = r2 + nn;

        for (uint32_t g = g0; g < g1; g++) {
            const float *pg = pay_all + (size_t)g * nn;
            memset(reg, 0, ta * sizeof(float));
            memset(ssum, 0, ta * sizeof(float));
            for (uint32_t iset = 0u; iset < ni; iset++) {
                uint32_t ao = imeta[iset * 4u + 1u], na = imeta[iset * 4u + 2u];
                float inv = 1.0f / (float)na;
                for (uint32_t a = 0u; a < na; a++) sig[ao + a] = inv;
            }
            for (uint32_t it = 0u; it < n_iters; it++) {
                float wt = (float)(it + 1u);
                for (uint32_t pass = 0u; pass < 2u; pass++) {
                    uint32_t upd_p = (pass == 0u) ? 1u : 2u;
                    r1[0] = 1.0f;
                    r2[0] = 1.0f;
                    for (uint32_t lv = 0u; lv < nl; lv++) {
                        for (uint32_t u = loff[lv]; u < loff[lv + 1u]; u++) {
                            uint32_t tp = nmeta[u * 4u + 0u];
                            if (tp == BM_GAME_CFR_NODE_TERMINAL) continue;
                            uint32_t es = nmeta[u * 4u + 2u];
                            uint32_t ec = nmeta[u * 4u + 3u];
                            float p1 = r1[u], p2 = r2[u];
                            if (tp == BM_GAME_CFR_NODE_CHANCE) {
                                for (uint32_t k = 0u; k < ec; k++) {
                                    uint32_t ch = echild[es + k];
                                    r1[ch] = p1;
                                    r2[ch] = p2;
                                }
                            } else {
                                uint32_t iset = nmeta[u * 4u + 1u];
                                uint32_t ao = imeta[iset * 4u + 1u];
                                for (uint32_t a = 0u; a < ec; a++) {
                                    uint32_t ch = echild[es + a];
                                    float sa = sig[ao + a];
                                    r1[ch] = (tp == BM_GAME_CFR_NODE_PLAYER1) ? (p1 * sa) : p1;
                                    r2[ch] = (tp == BM_GAME_CFR_NODE_PLAYER2) ? (p2 * sa) : p2;
                                }
                            }
                        }
                    }
                    for (int lv = (int)nl - 1; lv >= 0; lv--) {
                        for (uint32_t u = loff[lv]; u < loff[lv + 1u]; u++) {
                            uint32_t tp = nmeta[u * 4u + 0u];
                            if (tp == BM_GAME_CFR_NODE_TERMINAL) {
                                val[u] = pg[u];
                                continue;
                            }
                            uint32_t es = nmeta[u * 4u + 2u];
                            uint32_t ec = nmeta[u * 4u + 3u];
                            float v = 0.0f;
                            if (tp == BM_GAME_CFR_NODE_CHANCE) {
                                if (use_accel && ec >= 4u) {
                                    float ch_v[BM_GAME_CFR_MAX_NODES];
                                    for (uint32_t k = 0u; k < ec; k++) {
                                        ch_v[k] = val[echild[es + k]];
                                    }
                                    vDSP_dotpr(eprob + es, 1, ch_v, 1, &v, ec);
                                } else {
                                    for (uint32_t k = 0u; k < ec; k++) {
                                        v += eprob[es + k] * val[echild[es + k]];
                                    }
                                }
                            } else {
                                uint32_t iset = nmeta[u * 4u + 1u];
                                uint32_t ao = imeta[iset * 4u + 1u];
                                for (uint32_t a = 0u; a < ec; a++) {
                                    v += sig[ao + a] * val[echild[es + a]];
                                }
                            }
                            val[u] = v;
                        }
                    }
                    for (uint32_t iset = 0u; iset < ni; iset++) {
                        uint32_t pl = imeta[iset * 4u + 0u];
                        if (pl != upd_p) continue;
                        uint32_t ao = imeta[iset * 4u + 1u], na = imeta[iset * 4u + 2u];
                        uint32_t no = topo->is_node_off[iset], nc = topo->is_node_cnt[iset];
                        float sign = (pl == 1u) ? 1.0f : -1.0f;
                        float my_r = 0.0f;
                        float dr[BM_GAME_CFR_MAX_ACTIONS];
                        for (uint32_t a = 0u; a < na; a++) dr[a] = 0.0f;
                        for (uint32_t ni_k = 0u; ni_k < nc; ni_k++) {
                            uint32_t u = topo->is_nodes[no + ni_k];
                            uint32_t es = nmeta[u * 4u + 2u];
                            float opp = topo->reach_c[u] * ((pl == 1u) ? r2[u] : r1[u]);
                            my_r += (pl == 1u) ? r1[u] : r2[u];
                            float vu = val[u];
                            for (uint32_t a = 0u; a < na; a++) {
                                float cv = val[echild[es + a]];
                                dr[a] += opp * sign * (cv - vu);
                            }
                        }
                        my_r /= (float)nc;
                        float rsum = 0.0f;
                        for (uint32_t a = 0u; a < na; a++) {
                            float rn = reg[ao + a] + dr[a];
                            reg[ao + a] = rn > 0.0f ? rn : 0.0f;
                            rsum += reg[ao + a];
                            ssum[ao + a] += (wt * my_r) * sig[ao + a];
                        }
                        float inv = 1.0f / (float)na;
                        for (uint32_t a = 0u; a < na; a++) {
                            sig[ao + a] = rsum > 0.0f ? (reg[ao + a] / rsum) : inv;
                        }
                    }
                }
            }
            float *so = strat_all + (size_t)g * ta;
            for (uint32_t iset = 0u; iset < ni; iset++) {
                uint32_t ao = imeta[iset * 4u + 1u], na = imeta[iset * 4u + 2u];
                float ss = 0.0f;
                for (uint32_t a = 0u; a < na; a++) ss += ssum[ao + a];
                float inv = 1.0f / (float)na;
                for (uint32_t a = 0u; a < na; a++) {
                    so[ao + a] = ss > 0.0f ? (ssum[ao + a] / ss) : inv;
                }
            }
            // Exact game value & Best-Response exploitability
            r1[0] = 1.0f;
            r2[0] = 1.0f;
            for (uint32_t lv = 0u; lv < nl; lv++) {
                for (uint32_t u = loff[lv]; u < loff[lv + 1u]; u++) {
                    uint32_t tp = nmeta[u * 4u + 0u];
                    if (tp == BM_GAME_CFR_NODE_TERMINAL) continue;
                    uint32_t es = nmeta[u * 4u + 2u], ec = nmeta[u * 4u + 3u];
                    float p1 = r1[u], p2 = r2[u];
                    if (tp == BM_GAME_CFR_NODE_CHANCE) {
                        for (uint32_t k = 0u; k < ec; k++) {
                            uint32_t ch = echild[es + k];
                            r1[ch] = p1;
                            r2[ch] = p2;
                        }
                    } else {
                        uint32_t iset = nmeta[u * 4u + 1u], ao = imeta[iset * 4u + 1u];
                        for (uint32_t a = 0u; a < ec; a++) {
                            uint32_t ch = echild[es + a];
                            float sa = so[ao + a];
                            r1[ch] = (tp == BM_GAME_CFR_NODE_PLAYER1) ? (p1 * sa) : p1;
                            r2[ch] = (tp == BM_GAME_CFR_NODE_PLAYER2) ? (p2 * sa) : p2;
                        }
                    }
                }
            }
            for (int lv = (int)nl - 1; lv >= 0; lv--) {
                for (uint32_t u = loff[lv]; u < loff[lv + 1u]; u++) {
                    uint32_t tp = nmeta[u * 4u + 0u];
                    if (tp == BM_GAME_CFR_NODE_TERMINAL) {
                        val[u] = pg[u];
                        continue;
                    }
                    uint32_t es = nmeta[u * 4u + 2u], ec = nmeta[u * 4u + 3u];
                    float v = 0.0f;
                    if (tp == BM_GAME_CFR_NODE_CHANCE) {
                        for (uint32_t k = 0u; k < ec; k++) {
                            v += eprob[es + k] * val[echild[es + k]];
                        }
                    } else {
                        uint32_t iset = nmeta[u * 4u + 1u], ao = imeta[iset * 4u + 1u];
                        for (uint32_t a = 0u; a < ec; a++) {
                            v += so[ao + a] * val[echild[es + a]];
                        }
                    }
                    val[u] = v;
                }
            }
            float br_vals[2] = {0.0f, 0.0f};
            for (uint32_t br_p = 1u; br_p <= 2u; br_p++) {
                uint32_t br_nt = (br_p == 1u) ? BM_GAME_CFR_NODE_PLAYER1
                                              : BM_GAME_CFR_NODE_PLAYER2;
                float sign = (br_p == 1u) ? 1.0f : -1.0f;
                for (int lv = (int)nl - 1; lv >= 0; lv--) {
                    for (uint32_t u = loff[lv]; u < loff[lv + 1u]; u++) {
                        uint32_t tp = nmeta[u * 4u + 0u];
                        if (tp == BM_GAME_CFR_NODE_TERMINAL) {
                            br[u] = sign * pg[u];
                        } else if (tp == BM_GAME_CFR_NODE_CHANCE) {
                            uint32_t es = nmeta[u * 4u + 2u], ec = nmeta[u * 4u + 3u];
                            float v = 0.0f;
                            for (uint32_t k = 0u; k < ec; k++) {
                                v += eprob[es + k] * br[echild[es + k]];
                            }
                            br[u] = v;
                        } else if (tp != br_nt) {
                            uint32_t iset = nmeta[u * 4u + 1u], ao = imeta[iset * 4u + 1u];
                            uint32_t es = nmeta[u * 4u + 2u], ec = nmeta[u * 4u + 3u];
                            float v = 0.0f;
                            for (uint32_t a = 0u; a < ec; a++) {
                                v += so[ao + a] * br[echild[es + a]];
                            }
                            br[u] = v;
                        }
                    }
                    for (uint32_t iset = 0u; iset < ni; iset++) {
                        if (imeta[iset * 4u + 0u] != br_p ||
                            topo->info_level[iset] != (uint32_t)lv) {
                            continue;
                        }
                        uint32_t na = imeta[iset * 4u + 2u];
                        uint32_t no = topo->is_node_off[iset], nc = topo->is_node_cnt[iset];
                        uint32_t best_a = 0u;
                        float best_v = -INFINITY;
                        for (uint32_t a = 0u; a < na; a++) {
                            float av = 0.0f;
                            for (uint32_t k = 0u; k < nc; k++) {
                                uint32_t u = topo->is_nodes[no + k];
                                uint32_t es = nmeta[u * 4u + 2u];
                                float opp = topo->reach_c[u] *
                                            ((br_p == 1u) ? r2[u] : r1[u]);
                                av += opp * br[echild[es + a]];
                            }
                            if (av > best_v) {
                                best_v = av;
                                best_a = a;
                            }
                        }
                        for (uint32_t k = 0u; k < nc; k++) {
                            uint32_t u = topo->is_nodes[no + k];
                            uint32_t es = nmeta[u * 4u + 2u];
                            br[u] = br[echild[es + best_a]];
                        }
                    }
                }
                br_vals[br_p - 1u] = br[0];
            }
            float *dg = diag_all + (size_t)g * 4u;
            dg[0] = val[0];
            dg[1] = br_vals[0];
            dg[2] = -br_vals[1];
            float ex = 0.5f * (br_vals[0] + br_vals[1]);
            dg[3] = ex > 0.0f ? ex : 0.0f;
        }
    });
}

// Pillar 3 CPU Baselines: Logit QRE Continuation ($NEWLAPACK sgesv_ + vForce vs 10-core GCD)
static int gvs_lu_solve_scalar(float *a, float *b, uint32_t n, float damp)
{
    for (uint32_t col = 0u; col < n; col++) {
        uint32_t piv = col;
        float mx = fabsf(a[col * n + col]);
        for (uint32_t r = col + 1u; r < n; r++) {
            float av = fabsf(a[r * n + col]);
            if (av > mx) {
                mx = av;
                piv = r;
            }
        }
        if (mx < 1.0e-12f) {
            a[piv * n + col] += (a[piv * n + col] >= 0.0f ? damp : -damp);
        }
        if (piv != col) {
            for (uint32_t c = col; c < n; c++) {
                float t = a[col * n + c];
                a[col * n + c] = a[piv * n + c];
                a[piv * n + c] = t;
            }
            float tb = b[col];
            b[col] = b[piv];
            b[piv] = tb;
        }
        float diag = a[col * n + col];
        if (!isfinite(diag) || fabsf(diag) < 1.0e-15f) return 0;
        for (uint32_t r = col + 1u; r < n; r++) {
            float f = a[r * n + col] / diag;
            a[r * n + col] = 0.0f;
            for (uint32_t c = col + 1u; c < n; c++) {
                a[r * n + c] -= f * a[col * n + c];
            }
            b[r] -= f * b[col];
        }
    }
    for (int r = (int)n - 1; r >= 0; r--) {
        float s = b[r];
        for (uint32_t c = (uint32_t)r + 1u; c < n; c++) s -= a[r * n + c] * b[c];
        b[r] = s / a[r * n + r];
        if (!isfinite(b[r])) return 0;
    }
    return 1;
}

static void gvs_softmax_cpu(const float *z, float *out, uint32_t n, int use_vforce)
{
    float mx = z[0];
    for (uint32_t i = 1u; i < n; i++) {
        if (z[i] > mx) mx = z[i];
    }
    float tmp[BM_GAME_QRE_MAX_DIM];
    for (uint32_t i = 0u; i < n; i++) tmp[i] = z[i] - mx;
    if (use_vforce) {
        int ni = (int)n;
        vvexpf(out, tmp, &ni);
    } else {
        for (uint32_t i = 0u; i < n; i++) out[i] = expf(tmp[i]);
    }
    float s = 0.0f;
    for (uint32_t i = 0u; i < n; i++) s += out[i];
    for (uint32_t i = 0u; i < n; i++) out[i] /= s;
}

static void gvs_qre_base_cpu(const gvs_state *s, int use_lapack)
{
    const bm_game_qre_params *p = &s->qre_p;
    const uint32_t ng = p->n_games, m = p->m, mn = m * m;
    const uint32_t n_steps = p->n_steps, max_nw = p->max_newton;
    const float lmax = p->lambda_max, tol = p->tol, damp = p->damping;
    const float *a_all = (const float *)s->in0.contents;
    const float *b_all = (const float *)s->in1.contents;
    float *x_all = (float *)s->b0.contents;
    float *y_all = (float *)s->b1.contents;
    const float dl = lmax / (float)n_steps;
    const float inv_m = 1.0f / (float)m;

    dispatch_apply(GVS_CPU_THREADS, DISPATCH_APPLY_AUTO, ^(size_t tid) {
        uint32_t g0 = (uint32_t)(((uint64_t)ng * tid) / GVS_CPU_THREADS);
        uint32_t g1 = (uint32_t)(((uint64_t)ng * (tid + 1u)) / GVS_CPU_THREADS);
        float *ws = (float *)s->ws_base + tid * s->ws_stride;
        float *ac = ws, *bc = ac + mn, *k12 = bc + mn, *k21 = k12 + mn;
        float *smat = k21 + mn, *cm = smat + mn;
        float *s1 = cm + mn, *s2 = s1 + m, *p1 = s2 + m, *p2 = p1 + m;
        float *u1 = p2 + m, *u2 = u1 + m, *z1 = u2 + m, *z2 = z1 + m;
        float *f1 = z2 + m, *f2 = f1 + m, *d1 = f2 + m, *d2 = d1 + m;
        float *t1 = d2 + m, *t2 = t1 + m;
        __LAPACK_int ipiv[BM_GAME_QRE_MAX_DIM];

        for (uint32_t g = g0; g < g1; g++) {
            const float *ag = a_all + (size_t)g * mn;
            const float *bg = b_all + (size_t)g * mn;
            float amin = INFINITY, amax = -INFINITY;
            float bmin = INFINITY, bmax = -INFINITY;
            for (uint32_t i = 0u; i < mn; i++) {
                if (ag[i] < amin) amin = ag[i];
                if (ag[i] > amax) amax = ag[i];
                if (bg[i] < bmin) bmin = bg[i];
                if (bg[i] > bmax) bmax = bg[i];
            }
            float amid = 0.5f * amin + 0.5f * amax;
            float bmid = 0.5f * bmin + 0.5f * bmax;
            for (uint32_t i = 0u; i < mn; i++) {
                ac[i] = ag[i] - amid;
                bc[i] = bg[i] - bmid;
            }
            for (uint32_t i = 0u; i < m; i++) {
                s1[i] = inv_m;
                s2[i] = inv_m;
            }
            for (uint32_t st = 1u; st <= n_steps; st++) {
                float lam = (st == n_steps) ? lmax : ((float)st * dl);
                float lam_prev = (float)(st - 1u) * dl;
                // Tangent predictor
                if (st > 1u) {
                    for (uint32_t i = 0u; i < m; i++) {
                        float sa = 0.0f, sb = 0.0f;
                        for (uint32_t c = 0u; c < m; c++) {
                            sa += ac[i * m + c] * s2[c];
                            sb += bc[c * m + i] * s1[c];
                        }
                        u1[i] = sa;
                        u2[i] = sb;
                        z1[i] = lam_prev * sa;
                        z2[i] = lam_prev * sb;
                    }
                    gvs_softmax_cpu(z1, p1, m, use_lapack);
                    gvs_softmax_cpu(z2, p2, m, use_lapack);
                    float mu1 = 0.0f, mu2 = 0.0f;
                    for (uint32_t i = 0u; i < m; i++) {
                        mu1 += p1[i] * u1[i];
                        mu2 += p2[i] * u2[i];
                    }
                    for (uint32_t i = 0u; i < m; i++) {
                        f1[i] = p1[i] * (u1[i] - mu1);
                        f2[i] = p2[i] * (u2[i] - mu2);
                    }
                    for (uint32_t c = 0u; c < m; c++) {
                        float b1 = 0.0f, b2 = 0.0f;
                        for (uint32_t r = 0u; r < m; r++) {
                            b1 += p1[r] * ac[r * m + c];
                            b2 += p2[r] * bc[c * m + r];
                        }
                        for (uint32_t r = 0u; r < m; r++) {
                            k12[r * m + c] = lam_prev * p1[r] * (ac[r * m + c] - b1);
                            k21[r * m + c] = lam_prev * p2[r] * (bc[c * m + r] - b2);
                        }
                    }
                    for (uint32_t r = 0u; r < m; r++) {
                        float rhs = f1[r];
                        for (uint32_t k = 0u; k < m; k++) rhs += k12[r * m + k] * f2[k];
                        d1[r] = rhs;
                        for (uint32_t c = 0u; c < m; c++) {
                            float dot = 0.0f;
                            for (uint32_t k = 0u; k < m; k++) {
                                dot += k12[r * m + k] * k21[k * m + c];
                            }
                            smat[r * m + c] = (r == c ? 1.0f + damp : 0.0f) - dot;
                        }
                    }
                    int ok = 0;
                    if (use_lapack) {
                        for (uint32_t r = 0u; r < m; r++) {
                            for (uint32_t c = 0u; c < m; c++) {
                                cm[c * m + r] = smat[r * m + c];
                            }
                        }
                        __LAPACK_int ni = (__LAPACK_int)m, nrhs = 1, info = 0;
                        sgesv_(&ni, &nrhs, cm, &ni, ipiv, d1, &ni, &info);
                        ok = (info == 0);
                    } else {
                        ok = gvs_lu_solve_scalar(smat, d1, m, damp);
                    }
                    if (ok) {
                        for (uint32_t r = 0u; r < m; r++) {
                            float s2v = f2[r];
                            for (uint32_t k = 0u; k < m; k++) {
                                s2v += k21[r * m + k] * d1[k];
                            }
                            d2[r] = s2v;
                        }
                        float sc = 1.0f;
                        for (uint32_t i = 0u; i < m; i++) {
                            if (d1[i] < 0.0f && s1[i] + dl * d1[i] < 0.1f * s1[i]) {
                                float t = (0.9f * s1[i]) / (-dl * d1[i]);
                                if (t < sc) sc = t;
                            }
                            if (d2[i] < 0.0f && s2[i] + dl * d2[i] < 0.1f * s2[i]) {
                                float t = (0.9f * s2[i]) / (-dl * d2[i]);
                                if (t < sc) sc = t;
                            }
                        }
                        float s1s = 0.0f, s2s = 0.0f;
                        for (uint32_t i = 0u; i < m; i++) {
                            s1[i] += sc * dl * d1[i];
                            if (s1[i] < 1.0e-12f) s1[i] = 1.0e-12f;
                            s1s += s1[i];
                            s2[i] += sc * dl * d2[i];
                            if (s2[i] < 1.0e-12f) s2[i] = 1.0e-12f;
                            s2s += s2[i];
                        }
                        for (uint32_t i = 0u; i < m; i++) {
                            s1[i] /= s1s;
                            s2[i] /= s2s;
                        }
                    }
                }
                // Damped Newton corrector
                for (uint32_t nw = 0u; nw < max_nw; nw++) {
                    for (uint32_t i = 0u; i < m; i++) {
                        float sa = 0.0f, sb = 0.0f;
                        for (uint32_t c = 0u; c < m; c++) {
                            sa += ac[i * m + c] * s2[c];
                            sb += bc[c * m + i] * s1[c];
                        }
                        u1[i] = sa;
                        u2[i] = sb;
                        z1[i] = lam * sa;
                        z2[i] = lam * sb;
                    }
                    gvs_softmax_cpu(z1, p1, m, use_lapack);
                    gvs_softmax_cpu(z2, p2, m, use_lapack);
                    float res = 0.0f;
                    for (uint32_t i = 0u; i < m; i++) {
                        f1[i] = s1[i] - p1[i];
                        f2[i] = s2[i] - p2[i];
                        if (fabsf(f1[i]) > res) res = fabsf(f1[i]);
                        if (fabsf(f2[i]) > res) res = fabsf(f2[i]);
                    }
                    if (res <= tol) break;
                    for (uint32_t c = 0u; c < m; c++) {
                        float b1 = 0.0f, b2 = 0.0f;
                        for (uint32_t r = 0u; r < m; r++) {
                            b1 += p1[r] * ac[r * m + c];
                            b2 += p2[r] * bc[c * m + r];
                        }
                        for (uint32_t r = 0u; r < m; r++) {
                            k12[r * m + c] = lam * p1[r] * (ac[r * m + c] - b1);
                            k21[r * m + c] = lam * p2[r] * (bc[c * m + r] - b2);
                        }
                    }
                    for (uint32_t r = 0u; r < m; r++) {
                        float rhs = -f1[r];
                        for (uint32_t k = 0u; k < m; k++) rhs -= k12[r * m + k] * f2[k];
                        d1[r] = rhs;
                        for (uint32_t c = 0u; c < m; c++) {
                            float dot = 0.0f;
                            for (uint32_t k = 0u; k < m; k++) {
                                dot += k12[r * m + k] * k21[k * m + c];
                            }
                            smat[r * m + c] = (r == c ? 1.0f + damp : 0.0f) - dot;
                        }
                    }
                    int ok = 0;
                    if (use_lapack) {
                        for (uint32_t r = 0u; r < m; r++) {
                            for (uint32_t c = 0u; c < m; c++) {
                                cm[c * m + r] = smat[r * m + c];
                            }
                        }
                        __LAPACK_int ni = (__LAPACK_int)m, nrhs = 1, info = 0;
                        sgesv_(&ni, &nrhs, cm, &ni, ipiv, d1, &ni, &info);
                        ok = (info == 0);
                    } else {
                        ok = gvs_lu_solve_scalar(smat, d1, m, damp);
                    }
                    int accepted = 0;
                    if (ok) {
                        for (uint32_t r = 0u; r < m; r++) {
                            float s2v = -f2[r];
                            for (uint32_t k = 0u; k < m; k++) {
                                s2v += k21[r * m + k] * d1[k];
                            }
                            d2[r] = s2v;
                        }
                        float alpha = 1.0f;
                        for (int ls = 0; ls < 5; ls++) {
                            float s1s = 0.0f, s2s = 0.0f;
                            for (uint32_t i = 0u; i < m; i++) {
                                t1[i] = s1[i] + alpha * d1[i];
                                if (t1[i] < 1.0e-12f) t1[i] = 1.0e-12f;
                                s1s += t1[i];
                                t2[i] = s2[i] + alpha * d2[i];
                                if (t2[i] < 1.0e-12f) t2[i] = 1.0e-12f;
                                s2s += t2[i];
                            }
                            for (uint32_t i = 0u; i < m; i++) {
                                t1[i] /= s1s;
                                t2[i] /= s2s;
                            }
                            for (uint32_t i = 0u; i < m; i++) {
                                float sa = 0.0f, sb = 0.0f;
                                for (uint32_t c = 0u; c < m; c++) {
                                    sa += ac[i * m + c] * t2[c];
                                    sb += bc[c * m + i] * t1[c];
                                }
                                z1[i] = lam * sa;
                                z2[i] = lam * sb;
                            }
                            gvs_softmax_cpu(z1, u1, m, use_lapack);
                            gvs_softmax_cpu(z2, u2, m, use_lapack);
                            float nres = 0.0f;
                            for (uint32_t i = 0u; i < m; i++) {
                                float r1v = fabsf(t1[i] - u1[i]);
                                float r2v = fabsf(t2[i] - u2[i]);
                                if (r1v > nres) nres = r1v;
                                if (r2v > nres) nres = r2v;
                            }
                            if (nres < res || nres <= tol) {
                                memcpy(s1, t1, m * sizeof(float));
                                memcpy(s2, t2, m * sizeof(float));
                                accepted = 1;
                                break;
                            }
                            alpha *= 0.5f;
                        }
                    }
                    if (!accepted) {
                        for (uint32_t i = 0u; i < m; i++) {
                            s1[i] = 0.5f * (s1[i] + p1[i]);
                            s2[i] = 0.5f * (s2[i] + p2[i]);
                        }
                    }
                }
            }
            memcpy(x_all + (size_t)g * m, s1, m * sizeof(float));
            memcpy(y_all + (size_t)g * m, s2, m * sizeof(float));
        }
    });
}

// Pillar 4 CPU Baselines: Correlated Equilibrium PDHG (vDSP vs 10-core GCD)
static void gvs_simplex_proj_cpu(const float *v, float *out, uint32_t n)
{
    double sum = 0.0;
    float mx = -INFINITY;
    for (uint32_t i = 0u; i < n; i++) {
        sum += (double)v[i];
        if (v[i] > mx) mx = v[i];
    }
    double theta = (sum - 1.0) / (double)n;
    uint32_t prev = n + 1u;
    for (uint32_t it = 0u; it < 24u; it++) {
        double as = 0.0;
        uint32_t cnt = 0u;
        for (uint32_t i = 0u; i < n; i++) {
            if ((double)v[i] > theta) {
                as += (double)v[i];
                cnt++;
            }
        }
        if (cnt == 0u) {
            theta = (double)mx - 1.0;
            break;
        }
        double nt = (as - 1.0) / (double)cnt;
        if (cnt == prev || fabs(nt - theta) <= 1.0e-9) {
            theta = nt;
            break;
        }
        prev = cnt;
        theta = nt;
    }
    float th = (float)theta, ps = 0.0f;
    for (uint32_t i = 0u; i < n; i++) {
        float cl = v[i] - th;
        out[i] = cl > 0.0f ? cl : 0.0f;
        ps += out[i];
    }
    if (ps > 0.0f) {
        for (uint32_t i = 0u; i < n; i++) out[i] /= ps;
    } else {
        float uni = 1.0f / (float)n;
        for (uint32_t i = 0u; i < n; i++) out[i] = uni;
    }
}

static void gvs_ce_base_cpu(const gvs_state *s, int use_vdsp)
{
    const bm_game_ce_params *p = &s->ce_p;
    const uint32_t ng = p->n_games, m = p->m, mn = m * m, n_iters = p->n_iters;
    const float ww = p->welfare_weight;
    const float w_obj = ww > 0.0f ? (0.25f * ww / (1.0f + 0.25f * ww)) : 0.0f;
    const float *a_all = (const float *)s->in0.contents;
    const float *b_all = (const float *)s->in1.contents;
    float *mu_all = (float *)s->b0.contents;

    dispatch_apply(GVS_CPU_THREADS, DISPATCH_APPLY_AUTO, ^(size_t tid) {
        uint32_t g0 = (uint32_t)(((uint64_t)ng * tid) / GVS_CPU_THREADS);
        uint32_t g1 = (uint32_t)(((uint64_t)ng * (tid + 1u)) / GVS_CPU_THREADS);
        float *ws = (float *)s->ws_base + tid * s->ws_stride;
        float *an = ws, *bn = an + mn, *bnt = bn + mn;
        float *mu = bnt + mn, *mu_new = mu + mn, *mu_bar = mu_new + mn;
        float *mu_avg = mu_bar + mn, *grad = mu_avg + mn;
        float *al = grad + mn, *be = al + mn, *al_avg = be + mn, *be_avg = al_avg + mn;
        float *aa = be_avg + mn, *bbt = aa + mn;
        float *ras = bbt + mn, *rbs = ras + m;
        float uni = 1.0f / (float)mn;

        for (uint32_t g = g0; g < g1; g++) {
            const float *ag = a_all + (size_t)g * mn;
            const float *bg = b_all + (size_t)g * mn;
            float amin = INFINITY, amax = -INFINITY, bmin = INFINITY, bmax = -INFINITY;
            for (uint32_t i = 0u; i < mn; i++) {
                if (ag[i] < amin) amin = ag[i];
                if (ag[i] > amax) amax = ag[i];
                if (bg[i] < bmin) bmin = bg[i];
                if (bg[i] > bmax) bmax = bg[i];
            }
            float sa = 0.5f * amax - 0.5f * amin, sb = 0.5f * bmax - 0.5f * bmin;
            float span = sa > sb ? sa : sb;
            float amid = 0.5f * amax + 0.5f * amin, bmid = 0.5f * bmax + 0.5f * bmin;
            if (!(span >= FLT_MIN)) {
                for (uint32_t i = 0u; i < mn; i++) mu_all[(size_t)g * mn + i] = uni;
                continue;
            }
            float fa2 = 0.0f, fb2 = 0.0f, rmax2 = 0.0f, cmax2 = 0.0f;
            for (uint32_t r = 0u; r < m; r++) {
                float rs = 0.0f;
                for (uint32_t c = 0u; c < m; c++) {
                    float na = (ag[r * m + c] - amid) / span;
                    float nb = (bg[r * m + c] - bmid) / span;
                    an[r * m + c] = na;
                    bn[r * m + c] = nb;
                    bnt[c * m + r] = nb;
                    fa2 += na * na;
                    fb2 += nb * nb;
                    rs += na * na;
                }
                if (rs > rmax2) rmax2 = rs;
            }
            for (uint32_t c = 0u; c < m; c++) {
                float cs = 0.0f;
                for (uint32_t r = 0u; r < m; r++) cs += bnt[c * m + r] * bnt[c * m + r];
                if (cs > cmax2) cmax2 = cs;
            }
            float l_bnd = sqrtf(2.0f * (fa2 + (float)m * rmax2 + fb2 + (float)m * cmax2));
            if (l_bnd < 1.0e-6f) l_bnd = 1.0f;
            float ratio = 1.0f / sqrtf((float)mn);
            float tau = (0.95f / l_bnd) * ratio;
            float sig = (0.95f / l_bnd) / ratio;
            for (uint32_t i = 0u; i < mn; i++) {
                mu[i] = uni;
                mu_avg[i] = 0.0f;
                al[i] = 0.0f;
                be[i] = 0.0f;
                al_avg[i] = 0.0f;
                be_avg[i] = 0.0f;
            }
            float w_acc = 0.0f;
            for (uint32_t it = 0u; it < n_iters; it++) {
                for (uint32_t r = 0u; r < m; r++) {
                    float sa_r = 0.0f, sb_r = 0.0f;
                    for (uint32_t k = 0u; k < m; k++) {
                        sa_r += al[r * m + k];
                        sb_r += be[r * m + k];
                    }
                    ras[r] = sa_r;
                    rbs[r] = sb_r;
                }
                if (use_vdsp) {
                    vDSP_mmul(al, 1, an, 1, aa, 1, m, m, m);
                    // bbt = bn * be^T via transpose into grad temporarily
                    vDSP_mtrans(be, 1, grad, 1, m, m);
                    vDSP_mmul(bn, 1, grad, 1, bbt, 1, m, m, m);
                    for (uint32_t r = 0u; r < m; r++) {
                        for (uint32_t c = 0u; c < m; c++) {
                            uint32_t idx = r * m + c;
                            float na = an[idx], nb = bn[idx];
                            float gv = -w_obj * (na + nb) + (aa[idx] - ras[r] * na) +
                                       (bbt[idx] - rbs[c] * nb);
                            grad[idx] = mu[idx] - tau * gv;
                        }
                    }
                } else {
                    for (uint32_t r = 0u; r < m; r++) {
                        for (uint32_t c = 0u; c < m; c++) {
                            float s_a = 0.0f, s_b = 0.0f;
                            for (uint32_t k = 0u; k < m; k++) {
                                s_a += al[r * m + k] * an[k * m + c];
                                s_b += bn[r * m + k] * be[c * m + k];
                            }
                            uint32_t idx = r * m + c;
                            float na = an[idx], nb = bn[idx];
                            float gv = -w_obj * (na + nb) + (s_a - ras[r] * na) +
                                       (s_b - rbs[c] * nb);
                            grad[idx] = mu[idx] - tau * gv;
                        }
                    }
                }
                gvs_simplex_proj_cpu(grad, mu_new, mn);
                for (uint32_t i = 0u; i < mn; i++) {
                    mu_bar[i] = 2.0f * mu_new[i] - mu[i];
                    mu[i] = mu_new[i];
                    mu_avg[i] += mu_new[i];
                }
                if (use_vdsp) {
                    vDSP_mtrans(an, 1, grad, 1, m, m);
                    vDSP_mmul(mu_bar, 1, grad, 1, aa, 1, m, m, m);
                    vDSP_mtrans(mu_bar, 1, grad, 1, m, m);
                    vDSP_mmul(grad, 1, bn, 1, bbt, 1, m, m, m);
                    for (uint32_t r = 0u; r < m; r++) {
                        float b1 = aa[r * m + r], b2 = bbt[r * m + r];
                        for (uint32_t c = 0u; c < m; c++) {
                            uint32_t idx = r * m + c;
                            if (r == c) {
                                al[idx] = 0.0f;
                                be[idx] = 0.0f;
                            } else {
                                float na = al[idx] + sig * (aa[idx] - b1);
                                float nb = be[idx] + sig * (bbt[idx] - b2);
                                al[idx] = na > 0.0f ? na : 0.0f;
                                be[idx] = nb > 0.0f ? nb : 0.0f;
                            }
                            al_avg[idx] += al[idx];
                            be_avg[idx] += be[idx];
                        }
                    }
                } else {
                    for (uint32_t r = 0u; r < m; r++) {
                        float base = 0.0f;
                        for (uint32_t c = 0u; c < m; c++) {
                            base += mu_bar[r * m + c] * an[r * m + c];
                        }
                        for (uint32_t ip = 0u; ip < m; ip++) {
                            float nv = 0.0f;
                            if (ip != r) {
                                float s_v = 0.0f;
                                for (uint32_t c = 0u; c < m; c++) {
                                    s_v += mu_bar[r * m + c] * an[ip * m + c];
                                }
                                nv = al[r * m + ip] + sig * (s_v - base);
                                if (nv < 0.0f) nv = 0.0f;
                            }
                            al[r * m + ip] = nv;
                            al_avg[r * m + ip] += nv;
                        }
                    }
                    for (uint32_t c = 0u; c < m; c++) {
                        float base = 0.0f;
                        for (uint32_t r = 0u; r < m; r++) {
                            base += mu_bar[r * m + c] * bn[r * m + c];
                        }
                        for (uint32_t cp = 0u; cp < m; cp++) {
                            float nv = 0.0f;
                            if (cp != c) {
                                float s_v = 0.0f;
                                for (uint32_t r = 0u; r < m; r++) {
                                    s_v += mu_bar[r * m + c] * bn[r * m + cp];
                                }
                                nv = be[c * m + cp] + sig * (s_v - base);
                                if (nv < 0.0f) nv = 0.0f;
                            }
                            be[c * m + cp] = nv;
                            be_avg[c * m + cp] += nv;
                        }
                    }
                }
                w_acc += 1.0f;
                if (((it + 1u) & 31u) == 0u) {
                    for (uint32_t i = 0u; i < mn; i++) {
                        mu[i] = mu_avg[i] / w_acc;
                        mu_avg[i] = 0.0f;
                        al[i] = al_avg[i] / w_acc;
                        al_avg[i] = 0.0f;
                        be[i] = be_avg[i] / w_acc;
                        be_avg[i] = 0.0f;
                    }
                    w_acc = 0.0f;
                }
            }
            if (w_acc > 0.0f) {
                for (uint32_t i = 0u; i < mn; i++) mu[i] = mu_avg[i] / w_acc;
            }
            memcpy(mu_all + (size_t)g * mn, mu, mn * sizeof(float));
        }
    });
}

// Pillar 5 CPU Baselines: Replicator-Mutator Log-Simplex RK4 (vForce vs 10-core GCD)
static void gvs_replicator_base_cpu(const gvs_state *s, int use_vforce)
{
    const bm_game_replicator_params *p = &s->rep_p;
    const uint32_t ng = p->n_games, m = p->m, n_steps = p->n_steps, mm = m * m;
    const float dt = p->dt, mut = p->mut_rate;
    const float em_a = expf(-mut * 0.5f * dt);
    const float em_b = (1.0f - em_a) / (float)m;
    const float *a_all = (const float *)s->in0.contents;
    const float *x0_all = (const float *)s->in1.contents;
    float *xo_all = (float *)s->b0.contents;

    dispatch_apply(GVS_CPU_THREADS, DISPATCH_APPLY_AUTO, ^(size_t tid) {
        uint32_t g0 = (uint32_t)(((uint64_t)ng * tid) / GVS_CPU_THREADS);
        uint32_t g1 = (uint32_t)(((uint64_t)ng * (tid + 1u)) / GVS_CPU_THREADS);
        float *ws = (float *)s->ws_base + tid * s->ws_stride;
        float *x = ws, *z = x + m, *zt = z + m, *xt = zt + m;
        float *k1 = xt + m, *k2 = k1 + m, *k3 = k2 + m, *k4 = k3 + m;
        int im = (int)m;

        for (uint32_t g = g0; g < g1; g++) {
            const float *ag = a_all + (size_t)g * mm;
            const float *x0 = x0_all + (size_t)g * m;
            float s0 = 0.0f;
            for (uint32_t i = 0u; i < m; i++) {
                x[i] = x0[i];
                s0 += x[i];
            }
            for (uint32_t i = 0u; i < m; i++) x[i] /= s0;

            for (uint32_t st = 0u; st < n_steps; st++) {
                // Half-step uniform mutation
                float ms = 0.0f;
                for (uint32_t i = 0u; i < m; i++) {
                    x[i] = em_a * x[i] + em_b;
                    ms += x[i];
                }
                for (uint32_t i = 0u; i < m; i++) x[i] /= ms;

                if (use_vforce) {
                    vvlogf(z, x, &im);
                } else {
                    for (uint32_t i = 0u; i < m; i++) z[i] = logf(x[i]);
                }
                float zmx = z[0];
                for (uint32_t i = 1u; i < m; i++) {
                    if (z[i] > zmx) zmx = z[i];
                }
                for (uint32_t i = 0u; i < m; i++) z[i] -= zmx;

                // Stage 1
                if (use_vforce) {
                    vDSP_mmul(ag, 1, x, 1, k1, 1, m, 1, m);
                } else {
                    for (uint32_t r = 0u; r < m; r++) {
                        float acc = 0.0f;
                        for (uint32_t c = 0u; c < m; c++) acc += ag[r * m + c] * x[c];
                        k1[r] = acc;
                    }
                }
                for (uint32_t i = 0u; i < m; i++) zt[i] = z[i] + 0.5f * dt * k1[i];
                gvs_softmax_cpu(zt, xt, m, use_vforce);

                // Stage 2
                if (use_vforce) {
                    vDSP_mmul(ag, 1, xt, 1, k2, 1, m, 1, m);
                } else {
                    for (uint32_t r = 0u; r < m; r++) {
                        float acc = 0.0f;
                        for (uint32_t c = 0u; c < m; c++) acc += ag[r * m + c] * xt[c];
                        k2[r] = acc;
                    }
                }
                for (uint32_t i = 0u; i < m; i++) zt[i] = z[i] + 0.5f * dt * k2[i];
                gvs_softmax_cpu(zt, xt, m, use_vforce);

                // Stage 3
                if (use_vforce) {
                    vDSP_mmul(ag, 1, xt, 1, k3, 1, m, 1, m);
                } else {
                    for (uint32_t r = 0u; r < m; r++) {
                        float acc = 0.0f;
                        for (uint32_t c = 0u; c < m; c++) acc += ag[r * m + c] * xt[c];
                        k3[r] = acc;
                    }
                }
                for (uint32_t i = 0u; i < m; i++) zt[i] = z[i] + dt * k3[i];
                gvs_softmax_cpu(zt, xt, m, use_vforce);

                // Stage 4
                if (use_vforce) {
                    vDSP_mmul(ag, 1, xt, 1, k4, 1, m, 1, m);
                } else {
                    for (uint32_t r = 0u; r < m; r++) {
                        float acc = 0.0f;
                        for (uint32_t c = 0u; c < m; c++) acc += ag[r * m + c] * xt[c];
                        k4[r] = acc;
                    }
                }
                for (uint32_t i = 0u; i < m; i++) {
                    z[i] += (dt / 6.0f) * (k1[i] + 2.0f * k2[i] + 2.0f * k3[i] + k4[i]);
                }
                gvs_softmax_cpu(z, x, m, use_vforce);

                // Second half-step uniform mutation
                ms = 0.0f;
                for (uint32_t i = 0u; i < m; i++) {
                    x[i] = em_a * x[i] + em_b;
                    ms += x[i];
                }
                for (uint32_t i = 0u; i < m; i++) x[i] /= ms;
            }
            memcpy(xo_all + (size_t)g * m, x, m * sizeof(float));
        }
    });
}

// Pillar 6 CPU Baselines: Exact Hypercube Shapley + Banzhaf (vDSP vs 10-core GCD)
static void gvs_shapley_base_cpu(const gvs_state *s, int use_vdsp)
{
    const uint32_t ng = s->d0, np = s->d1;
    const uint32_t nc = 1u << np;
    const double inv_bz = 1.0 / (double)(1u << (np - 1u));
    const float *v_all = (const float *)s->in0.contents;
    float *phi_all = (float *)s->b0.contents;
    float *bz_all = (float *)s->b1.contents;
    double w_sh[21], cp[21], cm[21];
    w_sh[0] = 1.0 / (double)np;
    for (uint32_t k = 1u; k < np; k++) {
        w_sh[k] = w_sh[k - 1u] * (double)k / (double)(np - k);
    }
    for (uint32_t k = 0u; k <= np; k++) {
        cp[k] = (k >= 1u) ? w_sh[k - 1u] : 0.0;
        cm[k] = (k < np) ? w_sh[k] : 0.0;
    }
    const double *cp_p = cp, *cm_p = cm;

    dispatch_apply(GVS_CPU_THREADS, DISPATCH_APPLY_AUTO, ^(size_t tid) {
        uint32_t g0 = (uint32_t)(((uint64_t)ng * tid) / GVS_CPU_THREADS);
        uint32_t g1 = (uint32_t)(((uint64_t)ng * (tid + 1u)) / GVS_CPU_THREADS);
        double *ws = (double *)s->ws_base + tid * s->ws_stride;
        double *vd = ws;
        double *wp_buf = vd + nc;
        double *wm_buf = wp_buf + nc;
        if (use_vdsp && g0 < g1) {
            for (uint32_t mask = 0u; mask < nc; mask++) {
                uint32_t k = (uint32_t)__builtin_popcount(mask);
                wp_buf[mask] = cp_p[k];
                wm_buf[mask] = cm_p[k];
            }
        }
        for (uint32_t g = g0; g < g1; g++) {
            const float *vg = v_all + (size_t)g * nc;
            double phi[20], bz[20];
            for (uint32_t i = 0u; i < np; i++) {
                phi[i] = 0.0;
                bz[i] = 0.0;
            }
            if (use_vdsp) {
                vDSP_vspdp(vg, 1, vd, 1, nc);
                // Vectorized per-player masked dot products over stride blocks
                for (uint32_t i = 0u; i < np; i++) {
                    uint32_t stride = 1u << i;
                    double p_acc = 0.0, b_acc = 0.0;
                    for (uint32_t base = 0u; base < nc; base += 2u * stride) {
                        double dp_hi = 0.0, dp_lo = 0.0, s_hi = 0.0, s_lo = 0.0;
                        vDSP_dotprD(vd + base + stride, 1, wp_buf + base + stride, 1,
                                    &dp_hi, stride);
                        vDSP_dotprD(vd + base, 1, wm_buf + base, 1, &dp_lo, stride);
                        vDSP_sveD(vd + base + stride, 1, &s_hi, stride);
                        vDSP_sveD(vd + base, 1, &s_lo, stride);
                        p_acc += dp_hi - dp_lo;
                        b_acc += s_hi - s_lo;
                    }
                    phi[i] = p_acc;
                    bz[i] = b_acc * inv_bz;
                }
            } else {
                for (uint32_t mask = 0u; mask < nc; mask++) {
                    uint32_t k = (uint32_t)__builtin_popcount(mask);
                    double val = (double)vg[mask];
                    double w_in = cp_p[k] * val;
                    double w_out = cm_p[k] * val;
                    for (uint32_t i = 0u; i < np; i++) {
                        if ((mask >> i) & 1u) {
                            phi[i] += w_in;
                            bz[i] += val;
                        } else {
                            phi[i] -= w_out;
                            bz[i] -= val;
                        }
                    }
                }
                for (uint32_t i = 0u; i < np; i++) bz[i] *= inv_bz;
            }
            float *po = phi_all + (size_t)g * np;
            float *bo = bz_all + (size_t)g * np;
            for (uint32_t i = 0u; i < np; i++) {
                po[i] = (float)phi[i];
                bo[i] = (float)bz[i];
            }
        }
    });
}

// ---------------------------------------------------------------------------
// Apple MPSGraph Builders (Pillars 1, 4, 5 — Zero libbaremetal calls)
// ---------------------------------------------------------------------------

// Pillar 1 MPSGraph: Batched Zero-Sum OMWU (m_prep + n_iters*m_step + m_fin)
static int gvs_build_mps_zerosum(gvs_state *s)
{
    const uint32_t ng = s->d0, m = s->d1;
    NSArray<NSNumber *> *shA = @[@(ng), @(m), @(m)];
    NSArray<NSNumber *> *shV = @[@(ng), @(m), @1];
    NSArray<NSNumber *> *shS = @[@1, @1, @1];
    MPSGraphShapedType *stA =
        [[MPSGraphShapedType alloc] initWithShape:shA dataType:MPSDataTypeFloat32];
    MPSGraphShapedType *stV =
        [[MPSGraphShapedType alloc] initWithShape:shV dataType:MPSDataTypeFloat32];
    MPSGraphShapedType *stS =
        [[MPSGraphShapedType alloc] initWithShape:shS dataType:MPSDataTypeFloat32];

    // Buffers: 0=An, 1..9=ping(x,y,u,w,gxp,gyp,xb,yb,it), 10..18=pong(x..it)
    size_t a_bytes = (size_t)ng * m * m * 4u;
    size_t v_bytes = (size_t)ng * m * 4u;
    s->mps_bufs[0] = gvs_alloc_shared(a_bytes);
    for (int i = 0; i < 8; i++) {
        s->mps_bufs[1 + i] = gvs_alloc_shared(v_bytes);
        s->mps_bufs[10 + i] = gvs_alloc_shared(v_bytes);
    }
    s->mps_bufs[9] = gvs_alloc_shared(64u);
    s->mps_bufs[18] = gvs_alloc_shared(64u);
    s->n_mps_bufs = 19;
    for (int i = 0; i < 19; i++) {
        if (s->mps_bufs[i] == nil) return 0;
    }

    // Graph 1: m_prep (normalize A -> An, init x=y=1/m, u=w=gxp=gyp=xb=yb=0, it=0)
    {
        MPSGraph *g = [[MPSGraph alloc] init];
        MPSGraphTensor *tA =
            [g placeholderWithShape:shA dataType:MPSDataTypeFloat32 name:@"A"];
        MPSGraphTensor *amin = [g reductionMinimumWithTensor:tA axes:@[@1, @2] name:nil];
        MPSGraphTensor *amax = [g reductionMaximumWithTensor:tA axes:@[@1, @2] name:nil];
        MPSGraphTensor *cHalf = [g constantWithScalar:0.5f dataType:MPSDataTypeFloat32];
        MPSGraphTensor *hs = [g subtractionWithPrimaryTensor:
            [g multiplicationWithPrimaryTensor:cHalf secondaryTensor:amax name:nil]
            secondaryTensor:
            [g multiplicationWithPrimaryTensor:cHalf secondaryTensor:amin name:nil] name:nil];
        MPSGraphTensor *mid = [g additionWithPrimaryTensor:
            [g multiplicationWithPrimaryTensor:cHalf secondaryTensor:amax name:nil]
            secondaryTensor:
            [g multiplicationWithPrimaryTensor:cHalf secondaryTensor:amin name:nil] name:nil];
        MPSGraphTensor *hsSafe = [g maximumWithPrimaryTensor:hs
            secondaryTensor:[g constantWithScalar:1.0e-30f dataType:MPSDataTypeFloat32] name:nil];
        MPSGraphTensor *an = [g divisionWithPrimaryTensor:
            [g subtractionWithPrimaryTensor:tA secondaryTensor:mid name:nil]
            secondaryTensor:hsSafe name:nil];
        MPSGraphTensor *uV0 = [g constantWithScalar:(1.0f / (float)m) shape:shV
                                           dataType:MPSDataTypeFloat32];
        MPSGraphTensor *uV1 = [g identityWithTensor:uV0 name:@"y0"];
        MPSGraphTensor *zV0 = [g constantWithScalar:0.0f shape:shV dataType:MPSDataTypeFloat32];
        MPSGraphTensor *zV1 = [g identityWithTensor:zV0 name:@"w0"];
        MPSGraphTensor *zV2 = [g identityWithTensor:zV0 name:@"gxp0"];
        MPSGraphTensor *zV3 = [g identityWithTensor:zV0 name:@"gyp0"];
        MPSGraphTensor *zV4 = [g identityWithTensor:zV0 name:@"xb0"];
        MPSGraphTensor *zV5 = [g identityWithTensor:zV0 name:@"yb0"];
        MPSGraphTensor *zS = [g constantWithScalar:0.0f shape:shS dataType:MPSDataTypeFloat32];
        if (!gvs_bundle_compile(&s->m_prep, g, @[tA], @[stA],
                                @[an, uV0, uV1, zV0, zV1, zV2, zV3, zV4, zV5, zS])) {
            return 0;
        }
    }

    // Graph 2: m_step (1 OMWU iteration)
    {
        MPSGraph *g = [[MPSGraph alloc] init];
        MPSGraphTensor *tAn = [g placeholderWithShape:shA dataType:MPSDataTypeFloat32 name:@"An"];
        MPSGraphTensor *tx = [g placeholderWithShape:shV dataType:MPSDataTypeFloat32 name:@"x"];
        MPSGraphTensor *ty = [g placeholderWithShape:shV dataType:MPSDataTypeFloat32 name:@"y"];
        MPSGraphTensor *tu = [g placeholderWithShape:shV dataType:MPSDataTypeFloat32 name:@"u"];
        MPSGraphTensor *tw = [g placeholderWithShape:shV dataType:MPSDataTypeFloat32 name:@"w"];
        MPSGraphTensor *tgxp = [g placeholderWithShape:shV dataType:MPSDataTypeFloat32 name:@"gxp"];
        MPSGraphTensor *tgyp = [g placeholderWithShape:shV dataType:MPSDataTypeFloat32 name:@"gyp"];
        MPSGraphTensor *txb = [g placeholderWithShape:shV dataType:MPSDataTypeFloat32 name:@"xb"];
        MPSGraphTensor *tyb = [g placeholderWithShape:shV dataType:MPSDataTypeFloat32 name:@"yb"];
        MPSGraphTensor *tit = [g placeholderWithShape:shS dataType:MPSDataTypeFloat32 name:@"it"];

        MPSGraphTensor *cEta = [g constantWithScalar:0.5f dataType:MPSDataTypeFloat32];
        MPSGraphTensor *cTwo = [g constantWithScalar:2.0f dataType:MPSDataTypeFloat32];
        MPSGraphTensor *cOne = [g constantWithScalar:1.0f dataType:MPSDataTypeFloat32];
        MPSGraphTensor *cHalf = [g constantWithScalar:0.5f dataType:MPSDataTypeFloat32];
        MPSGraphTensor *cFloor = [g constantWithScalar:-60.0f dataType:MPSDataTypeFloat32];

        MPSGraphTensor *gx = [g matrixMultiplicationWithPrimaryTensor:tAn
                                                      secondaryTensor:ty name:nil];
        MPSGraphTensor *anT = [g transposeTensor:tAn dimension:1 withDimension:2 name:nil];
        MPSGraphTensor *gy = [g matrixMultiplicationWithPrimaryTensor:anT
                                                      secondaryTensor:tx name:nil];
        MPSGraphTensor *is0 = [g lessThanWithPrimaryTensor:tit secondaryTensor:cHalf name:nil];
        MPSGraphTensor *dx = [g selectWithPredicateTensor:is0
            truePredicateTensor:gx
            falsePredicateTensor:[g subtractionWithPrimaryTensor:
                [g multiplicationWithPrimaryTensor:cTwo secondaryTensor:gx name:nil]
                secondaryTensor:tgxp name:nil] name:nil];
        MPSGraphTensor *dy = [g selectWithPredicateTensor:is0
            truePredicateTensor:gy
            falsePredicateTensor:[g subtractionWithPrimaryTensor:
                [g multiplicationWithPrimaryTensor:cTwo secondaryTensor:gy name:nil]
                secondaryTensor:tgyp name:nil] name:nil];
        MPSGraphTensor *u1 = [g subtractionWithPrimaryTensor:tu
            secondaryTensor:[g multiplicationWithPrimaryTensor:cEta secondaryTensor:dx name:nil] name:nil];
        MPSGraphTensor *w1 = [g additionWithPrimaryTensor:tw
            secondaryTensor:[g multiplicationWithPrimaryTensor:cEta secondaryTensor:dy name:nil] name:nil];
        MPSGraphTensor *umx = [g reductionMaximumWithTensor:u1 axis:1 name:nil];
        MPSGraphTensor *wmx = [g reductionMaximumWithTensor:w1 axis:1 name:nil];
        MPSGraphTensor *u2 = [g maximumWithPrimaryTensor:
            [g subtractionWithPrimaryTensor:u1 secondaryTensor:umx name:nil]
            secondaryTensor:cFloor name:nil];
        MPSGraphTensor *w2 = [g maximumWithPrimaryTensor:
            [g subtractionWithPrimaryTensor:w1 secondaryTensor:wmx name:nil]
            secondaryTensor:cFloor name:nil];
        MPSGraphTensor *ex = [g exponentWithTensor:u2 name:nil];
        MPSGraphTensor *ey = [g exponentWithTensor:w2 name:nil];
        MPSGraphTensor *sx = [g reductionSumWithTensor:ex axis:1 name:nil];
        MPSGraphTensor *sy = [g reductionSumWithTensor:ey axis:1 name:nil];
        MPSGraphTensor *xn = [g divisionWithPrimaryTensor:ex secondaryTensor:sx name:nil];
        MPSGraphTensor *yn = [g divisionWithPrimaryTensor:ey secondaryTensor:sy name:nil];
        MPSGraphTensor *itN = [g additionWithPrimaryTensor:tit secondaryTensor:cOne name:nil];
        MPSGraphTensor *xbn = [g additionWithPrimaryTensor:txb
            secondaryTensor:[g multiplicationWithPrimaryTensor:itN secondaryTensor:xn name:nil] name:nil];
        MPSGraphTensor *ybn = [g additionWithPrimaryTensor:tyb
            secondaryTensor:[g multiplicationWithPrimaryTensor:itN secondaryTensor:yn name:nil] name:nil];

        if (!gvs_bundle_compile(&s->m_step, g,
                                @[tAn, tx, ty, tu, tw, tgxp, tgyp, txb, tyb, tit],
                                @[stA, stV, stV, stV, stV, stV, stV, stV, stV, stS],
                                @[xn, yn, u2, w2, gx, gy, xbn, ybn, itN])) {
            return 0;
        }
    }

    // Graph 3: m_fin (normalize xb, yb -> b0, b1)
    {
        MPSGraph *g = [[MPSGraph alloc] init];
        MPSGraphTensor *txb = [g placeholderWithShape:shV dataType:MPSDataTypeFloat32 name:@"xb"];
        MPSGraphTensor *tyb = [g placeholderWithShape:shV dataType:MPSDataTypeFloat32 name:@"yb"];
        MPSGraphTensor *xo = [g divisionWithPrimaryTensor:txb
            secondaryTensor:[g reductionSumWithTensor:txb axis:1 name:nil] name:nil];
        MPSGraphTensor *yo = [g divisionWithPrimaryTensor:tyb
            secondaryTensor:[g reductionSumWithTensor:tyb axis:1 name:nil] name:nil];
        if (!gvs_bundle_compile(&s->m_fin, g, @[txb, tyb], @[stV, stV], @[xo, yo])) {
            return 0;
        }
    }

    MPSGraphTensorData *dA =
        [[MPSGraphTensorData alloc] initWithMTLBuffer:s->in0 shape:shA dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *dAn =
        [[MPSGraphTensorData alloc] initWithMTLBuffer:s->mps_bufs[0] shape:shA dataType:MPSDataTypeFloat32];
    NSMutableArray<MPSGraphTensorData *> *pA = [NSMutableArray arrayWithCapacity:9];
    NSMutableArray<MPSGraphTensorData *> *pB = [NSMutableArray arrayWithCapacity:9];
    for (int i = 0; i < 8; i++) {
        [pA addObject:[[MPSGraphTensorData alloc] initWithMTLBuffer:s->mps_bufs[1 + i] shape:shV dataType:MPSDataTypeFloat32]];
        [pB addObject:[[MPSGraphTensorData alloc] initWithMTLBuffer:s->mps_bufs[10 + i] shape:shV dataType:MPSDataTypeFloat32]];
    }
    [pA addObject:[[MPSGraphTensorData alloc] initWithMTLBuffer:s->mps_bufs[9] shape:shS dataType:MPSDataTypeFloat32]];
    [pB addObject:[[MPSGraphTensorData alloc] initWithMTLBuffer:s->mps_bufs[18] shape:shS dataType:MPSDataTypeFloat32]];

    NSMutableArray<MPSGraphTensorData *> *prepOut = [NSMutableArray arrayWithObject:dAn];
    [prepOut addObjectsFromArray:pA];
    NSMutableArray<MPSGraphTensorData *> *stepInA = [NSMutableArray arrayWithObject:dAn];
    [stepInA addObjectsFromArray:pA];
    NSMutableArray<MPSGraphTensorData *> *stepInB = [NSMutableArray arrayWithObject:dAn];
    [stepInB addObjectsFromArray:pB];

    MPSGraphTensorData *dXo =
        [[MPSGraphTensorData alloc] initWithMTLBuffer:s->b0 shape:shV dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *dYo =
        [[MPSGraphTensorData alloc] initWithMTLBuffer:s->b1 shape:shV dataType:MPSDataTypeFloat32];

    return gvs_args_build(&s->m_prep, @[dA], prepOut, &s->a_prep) &&
           gvs_args_build(&s->m_step, stepInA, pB, &s->a_ping) &&
           gvs_args_build(&s->m_step, stepInB, pA, &s->a_pong) &&
           gvs_args_build(&s->m_fin, @[pA[6], pA[7]], @[dXo, dYo], &s->a_fin_a) &&
           gvs_args_build(&s->m_fin, @[pB[6], pB[7]], @[dXo, dYo], &s->a_fin_b);
}

// Pillar 4 MPSGraph: Batched Correlated Equilibrium PDHG
static MPSGraphTensor *gvs_mps_simplex_proj(MPSGraph *g, MPSGraphTensor *v, uint32_t mn)
{
    MPSGraphTensor *c0 = [g constantWithScalar:0.0f dataType:MPSDataTypeFloat32];
    MPSGraphTensor *c1 = [g constantWithScalar:1.0f dataType:MPSDataTypeFloat32];
    MPSGraphTensor *cN = [g constantWithScalar:(float)mn dataType:MPSDataTypeFloat32];
    MPSGraphTensor *sum = [g reductionSumWithTensor:v axes:@[@1, @2] name:nil];
    MPSGraphTensor *theta = [g divisionWithPrimaryTensor:
        [g subtractionWithPrimaryTensor:sum secondaryTensor:c1 name:nil]
        secondaryTensor:cN name:nil];
    for (int it = 0; it < 12; it++) {
        MPSGraphTensor *act = [g greaterThanWithPrimaryTensor:v secondaryTensor:theta name:nil];
        MPSGraphTensor *actF = [g castTensor:act toType:MPSDataTypeFloat32 name:nil];
        MPSGraphTensor *asum = [g reductionSumWithTensor:
            [g multiplicationWithPrimaryTensor:v secondaryTensor:actF name:nil]
            axes:@[@1, @2] name:nil];
        MPSGraphTensor *acnt = [g maximumWithPrimaryTensor:
            [g reductionSumWithTensor:actF axes:@[@1, @2] name:nil]
            secondaryTensor:c1 name:nil];
        theta = [g divisionWithPrimaryTensor:
            [g subtractionWithPrimaryTensor:asum secondaryTensor:c1 name:nil]
            secondaryTensor:acnt name:nil];
    }
    MPSGraphTensor *cl = [g maximumWithPrimaryTensor:
        [g subtractionWithPrimaryTensor:v secondaryTensor:theta name:nil]
        secondaryTensor:c0 name:nil];
    MPSGraphTensor *ps = [g maximumWithPrimaryTensor:
        [g reductionSumWithTensor:cl axes:@[@1, @2] name:nil]
        secondaryTensor:[g constantWithScalar:1.0e-30f dataType:MPSDataTypeFloat32] name:nil];
    return [g divisionWithPrimaryTensor:cl secondaryTensor:ps name:nil];
}

static int gvs_build_mps_ce(gvs_state *s)
{
    const uint32_t ng = s->d0, m = s->d1, mn = m * m;
    const float ww = s->ce_p.welfare_weight;
    const float w_obj = ww > 0.0f ? (0.25f * ww / (1.0f + 0.25f * ww)) : 0.0f;
    NSArray<NSNumber *> *shM = @[@(ng), @(m), @(m)];
    NSArray<NSNumber *> *sh1 = @[@(ng), @1, @1];
    MPSGraphShapedType *stM =
        [[MPSGraphShapedType alloc] initWithShape:shM dataType:MPSDataTypeFloat32];
    MPSGraphShapedType *st1 =
        [[MPSGraphShapedType alloc] initWithShape:sh1 dataType:MPSDataTypeFloat32];

    size_t m_bytes = (size_t)ng * mn * 4u;
    size_t s_bytes = (size_t)ng * 4u;
    // 0=An, 1=Bn, 2=tau, 3=sig, 4..9=ping(mu,al,be,mu_avg,al_avg,be_avg), 10..15=pong
    s->mps_bufs[0] = gvs_alloc_shared(m_bytes);
    s->mps_bufs[1] = gvs_alloc_shared(m_bytes);
    s->mps_bufs[2] = gvs_alloc_shared(s_bytes);
    s->mps_bufs[3] = gvs_alloc_shared(s_bytes);
    for (int i = 4; i < 16; i++) s->mps_bufs[i] = gvs_alloc_shared(m_bytes);
    s->n_mps_bufs = 16;
    for (int i = 0; i < 16; i++) {
        if (s->mps_bufs[i] == nil) return 0;
    }

    // Graph 1: m_prep
    {
        MPSGraph *g = [[MPSGraph alloc] init];
        MPSGraphTensor *tA = [g placeholderWithShape:shM dataType:MPSDataTypeFloat32 name:@"A"];
        MPSGraphTensor *tB = [g placeholderWithShape:shM dataType:MPSDataTypeFloat32 name:@"B"];
        MPSGraphTensor *cHalf = [g constantWithScalar:0.5f dataType:MPSDataTypeFloat32];
        MPSGraphTensor *amin = [g reductionMinimumWithTensor:tA axes:@[@1, @2] name:nil];
        MPSGraphTensor *amax = [g reductionMaximumWithTensor:tA axes:@[@1, @2] name:nil];
        MPSGraphTensor *bmin = [g reductionMinimumWithTensor:tB axes:@[@1, @2] name:nil];
        MPSGraphTensor *bmax = [g reductionMaximumWithTensor:tB axes:@[@1, @2] name:nil];
        MPSGraphTensor *sa = [g subtractionWithPrimaryTensor:
            [g multiplicationWithPrimaryTensor:cHalf secondaryTensor:amax name:nil]
            secondaryTensor:[g multiplicationWithPrimaryTensor:cHalf secondaryTensor:amin name:nil] name:nil];
        MPSGraphTensor *sb = [g subtractionWithPrimaryTensor:
            [g multiplicationWithPrimaryTensor:cHalf secondaryTensor:bmax name:nil]
            secondaryTensor:[g multiplicationWithPrimaryTensor:cHalf secondaryTensor:bmin name:nil] name:nil];
        MPSGraphTensor *span = [g maximumWithPrimaryTensor:[g maximumWithPrimaryTensor:sa secondaryTensor:sb name:nil]
            secondaryTensor:[g constantWithScalar:1.0e-30f dataType:MPSDataTypeFloat32] name:nil];
        MPSGraphTensor *amid = [g additionWithPrimaryTensor:
            [g multiplicationWithPrimaryTensor:cHalf secondaryTensor:amax name:nil]
            secondaryTensor:[g multiplicationWithPrimaryTensor:cHalf secondaryTensor:amin name:nil] name:nil];
        MPSGraphTensor *bmid = [g additionWithPrimaryTensor:
            [g multiplicationWithPrimaryTensor:cHalf secondaryTensor:bmax name:nil]
            secondaryTensor:[g multiplicationWithPrimaryTensor:cHalf secondaryTensor:bmin name:nil] name:nil];
        MPSGraphTensor *an = [g divisionWithPrimaryTensor:
            [g subtractionWithPrimaryTensor:tA secondaryTensor:amid name:nil]
            secondaryTensor:span name:nil];
        MPSGraphTensor *bn = [g divisionWithPrimaryTensor:
            [g subtractionWithPrimaryTensor:tB secondaryTensor:bmid name:nil]
            secondaryTensor:span name:nil];
        MPSGraphTensor *an2 = [g multiplicationWithPrimaryTensor:an secondaryTensor:an name:nil];
        MPSGraphTensor *bn2 = [g multiplicationWithPrimaryTensor:bn secondaryTensor:bn name:nil];
        MPSGraphTensor *fa2 = [g reductionSumWithTensor:an2 axes:@[@1, @2] name:nil];
        MPSGraphTensor *fb2 = [g reductionSumWithTensor:bn2 axes:@[@1, @2] name:nil];
        MPSGraphTensor *rmax2 = [g reductionMaximumWithTensor:
            [g reductionSumWithTensor:an2 axis:2 name:nil] axis:1 name:nil];
        MPSGraphTensor *cmax2 = [g reductionMaximumWithTensor:
            [g reductionSumWithTensor:bn2 axis:1 name:nil] axis:2 name:nil];
        MPSGraphTensor *cM = [g constantWithScalar:(float)m dataType:MPSDataTypeFloat32];
        MPSGraphTensor *cTwo = [g constantWithScalar:2.0f dataType:MPSDataTypeFloat32];
        MPSGraphTensor *l2 = [g multiplicationWithPrimaryTensor:cTwo secondaryTensor:
            [g additionWithPrimaryTensor:
                [g additionWithPrimaryTensor:fa2 secondaryTensor:[g multiplicationWithPrimaryTensor:cM secondaryTensor:rmax2 name:nil] name:nil]
                secondaryTensor:
                [g additionWithPrimaryTensor:fb2 secondaryTensor:[g multiplicationWithPrimaryTensor:cM secondaryTensor:cmax2 name:nil] name:nil] name:nil] name:nil];
        MPSGraphTensor *lb = [g maximumWithPrimaryTensor:[g squareRootWithTensor:l2 name:nil]
            secondaryTensor:[g constantWithScalar:1.0e-6f dataType:MPSDataTypeFloat32] name:nil];
        float ratio = 1.0f / sqrtf((float)mn);
        MPSGraphTensor *tau = [g divisionWithPrimaryTensor:
            [g constantWithScalar:(0.95f * ratio) dataType:MPSDataTypeFloat32]
            secondaryTensor:lb name:nil];
        MPSGraphTensor *sig = [g divisionWithPrimaryTensor:
            [g constantWithScalar:(0.95f / ratio) dataType:MPSDataTypeFloat32]
            secondaryTensor:lb name:nil];
        MPSGraphTensor *uM = [g constantWithScalar:(1.0f / (float)mn) shape:shM dataType:MPSDataTypeFloat32];
        MPSGraphTensor *zM0 = [g constantWithScalar:0.0f shape:shM dataType:MPSDataTypeFloat32];
        MPSGraphTensor *zM1 = [g identityWithTensor:zM0 name:@"be0"];
        MPSGraphTensor *zM2 = [g identityWithTensor:zM0 name:@"ma0"];
        MPSGraphTensor *zM3 = [g identityWithTensor:zM0 name:@"aa0"];
        MPSGraphTensor *zM4 = [g identityWithTensor:zM0 name:@"ba0"];

        if (!gvs_bundle_compile(&s->m_prep, g, @[tA, tB], @[stM, stM],
                                @[an, bn, tau, sig, uM, zM0, zM1, zM2, zM3, zM4])) {
            return 0;
        }
    }

    // Graph 2: m_step (1 PDHG primal-dual iteration)
    {
        MPSGraph *g = [[MPSGraph alloc] init];
        MPSGraphTensor *tAn = [g placeholderWithShape:shM dataType:MPSDataTypeFloat32 name:@"An"];
        MPSGraphTensor *tBn = [g placeholderWithShape:shM dataType:MPSDataTypeFloat32 name:@"Bn"];
        MPSGraphTensor *tTau = [g placeholderWithShape:sh1 dataType:MPSDataTypeFloat32 name:@"tau"];
        MPSGraphTensor *tSig = [g placeholderWithShape:sh1 dataType:MPSDataTypeFloat32 name:@"sig"];
        MPSGraphTensor *tMu = [g placeholderWithShape:shM dataType:MPSDataTypeFloat32 name:@"mu"];
        MPSGraphTensor *tAl = [g placeholderWithShape:shM dataType:MPSDataTypeFloat32 name:@"al"];
        MPSGraphTensor *tBe = [g placeholderWithShape:shM dataType:MPSDataTypeFloat32 name:@"be"];
        MPSGraphTensor *tMa = [g placeholderWithShape:shM dataType:MPSDataTypeFloat32 name:@"ma"];
        MPSGraphTensor *tAa = [g placeholderWithShape:shM dataType:MPSDataTypeFloat32 name:@"aa"];
        MPSGraphTensor *tBa = [g placeholderWithShape:shM dataType:MPSDataTypeFloat32 name:@"ba"];

        MPSGraphTensor *c0 = [g constantWithScalar:0.0f dataType:MPSDataTypeFloat32];
        MPSGraphTensor *cTwo = [g constantWithScalar:2.0f dataType:MPSDataTypeFloat32];
        MPSGraphTensor *cW = [g constantWithScalar:(-w_obj) dataType:MPSDataTypeFloat32];

        MPSGraphTensor *ras = [g reductionSumWithTensor:tAl axis:2 name:nil]; // [G,M,1]
        MPSGraphTensor *rbs = [g transposeTensor:[g reductionSumWithTensor:tBe axis:2 name:nil]
                                       dimension:1 withDimension:2 name:nil]; // [G,1,M]
        MPSGraphTensor *sa = [g matrixMultiplicationWithPrimaryTensor:tAl secondaryTensor:tAn name:nil];
        MPSGraphTensor *beT = [g transposeTensor:tBe dimension:1 withDimension:2 name:nil];
        MPSGraphTensor *sb = [g matrixMultiplicationWithPrimaryTensor:tBn secondaryTensor:beT name:nil];
        MPSGraphTensor *gv = [g additionWithPrimaryTensor:
            [g multiplicationWithPrimaryTensor:cW secondaryTensor:
                [g additionWithPrimaryTensor:tAn secondaryTensor:tBn name:nil] name:nil]
            secondaryTensor:
            [g additionWithPrimaryTensor:
                [g subtractionWithPrimaryTensor:sa secondaryTensor:
                    [g multiplicationWithPrimaryTensor:ras secondaryTensor:tAn name:nil] name:nil]
                secondaryTensor:
                [g subtractionWithPrimaryTensor:sb secondaryTensor:
                    [g multiplicationWithPrimaryTensor:rbs secondaryTensor:tBn name:nil] name:nil] name:nil] name:nil];
        MPSGraphTensor *muTrial = [g subtractionWithPrimaryTensor:tMu
            secondaryTensor:[g multiplicationWithPrimaryTensor:tTau secondaryTensor:gv name:nil] name:nil];
        MPSGraphTensor *muNew = gvs_mps_simplex_proj(g, muTrial, mn);
        MPSGraphTensor *muBar = [g subtractionWithPrimaryTensor:
            [g multiplicationWithPrimaryTensor:cTwo secondaryTensor:muNew name:nil]
            secondaryTensor:tMu name:nil];

        // Duals: R1 = muBar * An^T - diag(muBar * An^T), R2 = muBar^T * Bn - diag(muBar^T * Bn)
        MPSGraphTensor *anT = [g transposeTensor:tAn dimension:1 withDimension:2 name:nil];
        MPSGraphTensor *r1All = [g matrixMultiplicationWithPrimaryTensor:muBar secondaryTensor:anT name:nil];
        MPSGraphTensor *u1r = [g reductionSumWithTensor:
            [g multiplicationWithPrimaryTensor:muBar secondaryTensor:tAn name:nil] axis:2 name:nil];
        MPSGraphTensor *mbT = [g transposeTensor:muBar dimension:1 withDimension:2 name:nil];
        MPSGraphTensor *r2All = [g matrixMultiplicationWithPrimaryTensor:mbT secondaryTensor:tBn name:nil];
        MPSGraphTensor *u2c = [g transposeTensor:
            [g reductionSumWithTensor:
                [g multiplicationWithPrimaryTensor:muBar secondaryTensor:tBn name:nil] axis:1 name:nil]
            dimension:1 withDimension:2 name:nil];
        // Mask diagonal to 0
        float *offDiag = (float *)malloc((size_t)mn * sizeof(float));
        if (offDiag == NULL) return 0;
        for (uint32_t r = 0u; r < m; r++) {
            for (uint32_t c = 0u; c < m; c++) offDiag[r * m + c] = (r == c) ? 0.0f : 1.0f;
        }
        MPSGraphTensor *cOff = [g constantWithData:[NSData dataWithBytes:offDiag length:mn * 4u]
                                             shape:@[@1, @(m), @(m)]
                                          dataType:MPSDataTypeFloat32];
        free(offDiag);
        MPSGraphTensor *alNew = [g multiplicationWithPrimaryTensor:cOff secondaryTensor:
            [g maximumWithPrimaryTensor:[g additionWithPrimaryTensor:tAl
                secondaryTensor:[g multiplicationWithPrimaryTensor:tSig secondaryTensor:
                    [g subtractionWithPrimaryTensor:r1All secondaryTensor:u1r name:nil] name:nil] name:nil]
                secondaryTensor:c0 name:nil] name:nil];
        MPSGraphTensor *beNew = [g multiplicationWithPrimaryTensor:cOff secondaryTensor:
            [g maximumWithPrimaryTensor:[g additionWithPrimaryTensor:tBe
                secondaryTensor:[g multiplicationWithPrimaryTensor:tSig secondaryTensor:
                    [g subtractionWithPrimaryTensor:r2All secondaryTensor:u2c name:nil] name:nil] name:nil]
                secondaryTensor:c0 name:nil] name:nil];

        MPSGraphTensor *maNew = [g additionWithPrimaryTensor:tMa secondaryTensor:muNew name:nil];
        MPSGraphTensor *aaNew = [g additionWithPrimaryTensor:tAa secondaryTensor:alNew name:nil];
        MPSGraphTensor *baNew = [g additionWithPrimaryTensor:tBa secondaryTensor:beNew name:nil];

        if (!gvs_bundle_compile(&s->m_step, g,
                                @[tAn, tBn, tTau, tSig, tMu, tAl, tBe, tMa, tAa, tBa],
                                @[stM, stM, st1, st1, stM, stM, stM, stM, stM, stM],
                                @[muNew, alNew, beNew, maNew, aaNew, baNew])) {
            return 0;
        }
    }

    // Graph 3: m_rst (32-step ergodic restart: divide avg by 32 and zero avg)
    {
        MPSGraph *g = [[MPSGraph alloc] init];
        MPSGraphTensor *tMa = [g placeholderWithShape:shM dataType:MPSDataTypeFloat32 name:@"ma"];
        MPSGraphTensor *tAa = [g placeholderWithShape:shM dataType:MPSDataTypeFloat32 name:@"aa"];
        MPSGraphTensor *tBa = [g placeholderWithShape:shM dataType:MPSDataTypeFloat32 name:@"ba"];
        MPSGraphTensor *cInv32 = [g constantWithScalar:(1.0f / 32.0f) dataType:MPSDataTypeFloat32];
        MPSGraphTensor *zM0 = [g constantWithScalar:0.0f shape:shM dataType:MPSDataTypeFloat32];
        MPSGraphTensor *zM1 = [g identityWithTensor:zM0 name:@"aa_z"];
        MPSGraphTensor *zM2 = [g identityWithTensor:zM0 name:@"ba_z"];
        MPSGraphTensor *muR = [g multiplicationWithPrimaryTensor:tMa secondaryTensor:cInv32 name:nil];
        MPSGraphTensor *alR = [g multiplicationWithPrimaryTensor:tAa secondaryTensor:cInv32 name:nil];
        MPSGraphTensor *beR = [g multiplicationWithPrimaryTensor:tBa secondaryTensor:cInv32 name:nil];
        if (!gvs_bundle_compile(&s->m_rst, g, @[tMa, tAa, tBa], @[stM, stM, stM],
                                @[muR, alR, beR, zM0, zM1, zM2])) {
            return 0;
        }
    }

    // Graph 4: m_fin (copy final mu or mu_avg/rem into b0)
    {
        uint32_t rem = s->d2 & 31u;
        MPSGraph *g = [[MPSGraph alloc] init];
        MPSGraphTensor *tMu = [g placeholderWithShape:shM dataType:MPSDataTypeFloat32 name:@"mu"];
        MPSGraphTensor *tMa = [g placeholderWithShape:shM dataType:MPSDataTypeFloat32 name:@"ma"];
        MPSGraphTensor *out = (rem == 0u)
            ? [g identityWithTensor:tMu name:nil]
            : [g multiplicationWithPrimaryTensor:tMa
                secondaryTensor:[g constantWithScalar:(1.0f / (float)rem) dataType:MPSDataTypeFloat32] name:nil];
        if (!gvs_bundle_compile(&s->m_fin, g, @[tMu, tMa], @[stM, stM], @[out])) {
            return 0;
        }
    }

    MPSGraphTensorData *dA = [[MPSGraphTensorData alloc] initWithMTLBuffer:s->in0 shape:shM dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *dB = [[MPSGraphTensorData alloc] initWithMTLBuffer:s->in1 shape:shM dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *dAn = [[MPSGraphTensorData alloc] initWithMTLBuffer:s->mps_bufs[0] shape:shM dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *dBn = [[MPSGraphTensorData alloc] initWithMTLBuffer:s->mps_bufs[1] shape:shM dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *dTau = [[MPSGraphTensorData alloc] initWithMTLBuffer:s->mps_bufs[2] shape:sh1 dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *dSig = [[MPSGraphTensorData alloc] initWithMTLBuffer:s->mps_bufs[3] shape:sh1 dataType:MPSDataTypeFloat32];
    NSMutableArray<MPSGraphTensorData *> *pA = [NSMutableArray arrayWithCapacity:6];
    NSMutableArray<MPSGraphTensorData *> *pB = [NSMutableArray arrayWithCapacity:6];
    for (int i = 0; i < 6; i++) {
        [pA addObject:[[MPSGraphTensorData alloc] initWithMTLBuffer:s->mps_bufs[4 + i] shape:shM dataType:MPSDataTypeFloat32]];
        [pB addObject:[[MPSGraphTensorData alloc] initWithMTLBuffer:s->mps_bufs[10 + i] shape:shM dataType:MPSDataTypeFloat32]];
    }
    MPSGraphTensorData *dOut = [[MPSGraphTensorData alloc] initWithMTLBuffer:s->b0 shape:shM dataType:MPSDataTypeFloat32];

    NSMutableArray<MPSGraphTensorData *> *prepOut = [NSMutableArray arrayWithObjects:dAn, dBn, dTau, dSig, nil];
    [prepOut addObjectsFromArray:pA];
    NSMutableArray<MPSGraphTensorData *> *stepInA = [NSMutableArray arrayWithObjects:dAn, dBn, dTau, dSig, nil];
    [stepInA addObjectsFromArray:pA];
    NSMutableArray<MPSGraphTensorData *> *stepInB = [NSMutableArray arrayWithObjects:dAn, dBn, dTau, dSig, nil];
    [stepInB addObjectsFromArray:pB];

    return gvs_args_build(&s->m_prep, @[dA, dB], prepOut, &s->a_prep) &&
           gvs_args_build(&s->m_step, stepInA, pB, &s->a_ping) &&
           gvs_args_build(&s->m_step, stepInB, pA, &s->a_pong) &&
           gvs_args_build(&s->m_rst, @[pA[3], pA[4], pA[5]], pB, &s->a_rst_a) &&
           gvs_args_build(&s->m_rst, @[pB[3], pB[4], pB[5]], pA, &s->a_rst_b) &&
           gvs_args_build(&s->m_fin, @[pA[0], pA[3]], @[dOut], &s->a_fin_a) &&
           gvs_args_build(&s->m_fin, @[pB[0], pB[3]], @[dOut], &s->a_fin_b);
}

// Pillar 5 MPSGraph: Batched Symmetric Replicator-Mutator Log-Simplex RK4
static MPSGraphTensor *gvs_mps_softmax1(MPSGraph *g, MPSGraphTensor *z)
{
    MPSGraphTensor *mx = [g reductionMaximumWithTensor:z axis:1 name:nil];
    MPSGraphTensor *ex = [g exponentWithTensor:
        [g subtractionWithPrimaryTensor:z secondaryTensor:mx name:nil] name:nil];
    MPSGraphTensor *sx = [g reductionSumWithTensor:ex axis:1 name:nil];
    return [g divisionWithPrimaryTensor:ex secondaryTensor:sx name:nil];
}

static int gvs_build_mps_replicator(gvs_state *s)
{
    const uint32_t ng = s->d0, m = s->d1;
    const float dt = s->rep_p.dt, mut = s->rep_p.mut_rate;
    const float em_a = expf(-mut * 0.5f * dt);
    const float em_b = (1.0f - em_a) / (float)m;
    NSArray<NSNumber *> *shA = @[@(ng), @(m), @(m)];
    NSArray<NSNumber *> *shX = @[@(ng), @(m), @1];
    MPSGraphShapedType *stA =
        [[MPSGraphShapedType alloc] initWithShape:shA dataType:MPSDataTypeFloat32];
    MPSGraphShapedType *stX =
        [[MPSGraphShapedType alloc] initWithShape:shX dataType:MPSDataTypeFloat32];

    s->mps_bufs[0] = gvs_alloc_shared((size_t)ng * m * 4u);
    s->n_mps_bufs = 1;
    if (s->mps_bufs[0] == nil) return 0;

    MPSGraph *g = [[MPSGraph alloc] init];
    MPSGraphTensor *tA = [g placeholderWithShape:shA dataType:MPSDataTypeFloat32 name:@"A"];
    MPSGraphTensor *tX = [g placeholderWithShape:shX dataType:MPSDataTypeFloat32 name:@"x"];
    MPSGraphTensor *cEmA = [g constantWithScalar:em_a dataType:MPSDataTypeFloat32];
    MPSGraphTensor *cEmB = [g constantWithScalar:em_b dataType:MPSDataTypeFloat32];
    MPSGraphTensor *cHalfDt = [g constantWithScalar:(0.5f * dt) dataType:MPSDataTypeFloat32];
    MPSGraphTensor *cDt = [g constantWithScalar:dt dataType:MPSDataTypeFloat32];
    MPSGraphTensor *cDt6 = [g constantWithScalar:(dt / 6.0f) dataType:MPSDataTypeFloat32];
    MPSGraphTensor *cTwo = [g constantWithScalar:2.0f dataType:MPSDataTypeFloat32];

    // Half-step uniform mutation
    MPSGraphTensor *xm = [g additionWithPrimaryTensor:
        [g multiplicationWithPrimaryTensor:cEmA secondaryTensor:tX name:nil]
        secondaryTensor:cEmB name:nil];
    xm = [g divisionWithPrimaryTensor:xm
        secondaryTensor:[g reductionSumWithTensor:xm axis:1 name:nil] name:nil];

    MPSGraphTensor *z = [g logarithmWithTensor:xm name:nil];
    z = [g subtractionWithPrimaryTensor:z
        secondaryTensor:[g reductionMaximumWithTensor:z axis:1 name:nil] name:nil];

    MPSGraphTensor *k1 = [g matrixMultiplicationWithPrimaryTensor:tA secondaryTensor:xm name:nil];
    MPSGraphTensor *x2 = gvs_mps_softmax1(g, [g additionWithPrimaryTensor:z
        secondaryTensor:[g multiplicationWithPrimaryTensor:cHalfDt secondaryTensor:k1 name:nil] name:nil]);
    MPSGraphTensor *k2 = [g matrixMultiplicationWithPrimaryTensor:tA secondaryTensor:x2 name:nil];
    MPSGraphTensor *x3 = gvs_mps_softmax1(g, [g additionWithPrimaryTensor:z
        secondaryTensor:[g multiplicationWithPrimaryTensor:cHalfDt secondaryTensor:k2 name:nil] name:nil]);
    MPSGraphTensor *k3 = [g matrixMultiplicationWithPrimaryTensor:tA secondaryTensor:x3 name:nil];
    MPSGraphTensor *x4 = gvs_mps_softmax1(g, [g additionWithPrimaryTensor:z
        secondaryTensor:[g multiplicationWithPrimaryTensor:cDt secondaryTensor:k3 name:nil] name:nil]);
    MPSGraphTensor *k4 = [g matrixMultiplicationWithPrimaryTensor:tA secondaryTensor:x4 name:nil];

    MPSGraphTensor *kSum = [g additionWithPrimaryTensor:
        [g additionWithPrimaryTensor:k1 secondaryTensor:k4 name:nil]
        secondaryTensor:[g multiplicationWithPrimaryTensor:cTwo secondaryTensor:
            [g additionWithPrimaryTensor:k2 secondaryTensor:k3 name:nil] name:nil] name:nil];
    MPSGraphTensor *xNew = gvs_mps_softmax1(g, [g additionWithPrimaryTensor:z
        secondaryTensor:[g multiplicationWithPrimaryTensor:cDt6 secondaryTensor:kSum name:nil] name:nil]);

    // Second half-step uniform mutation
    MPSGraphTensor *xOut = [g additionWithPrimaryTensor:
        [g multiplicationWithPrimaryTensor:cEmA secondaryTensor:xNew name:nil]
        secondaryTensor:cEmB name:nil];
    xOut = [g divisionWithPrimaryTensor:xOut
        secondaryTensor:[g reductionSumWithTensor:xOut axis:1 name:nil] name:nil];

    if (!gvs_bundle_compile(&s->m_step, g, @[tA, tX], @[stA, stX], @[xOut])) return 0;

    MPSGraphTensorData *dA = [[MPSGraphTensorData alloc] initWithMTLBuffer:s->in0 shape:shA dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *dIn = [[MPSGraphTensorData alloc] initWithMTLBuffer:s->in1 shape:shX dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *dTmp = [[MPSGraphTensorData alloc] initWithMTLBuffer:s->mps_bufs[0] shape:shX dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *dOut = [[MPSGraphTensorData alloc] initWithMTLBuffer:s->b0 shape:shX dataType:MPSDataTypeFloat32];

    return gvs_args_build(&s->m_step, @[dA, dIn], @[dOut], &s->a_single) &&
           gvs_args_build(&s->m_step, @[dA, dIn], @[dTmp], &s->a_first) &&
           gvs_args_build(&s->m_step, @[dA, dTmp], @[dOut], &s->a_ping) &&
           gvs_args_build(&s->m_step, @[dA, dOut], @[dTmp], &s->a_pong);
}

// ---------------------------------------------------------------------------
// Unified Ours / Base Runners, Corruption Probes, Verifier & Prepare
// ---------------------------------------------------------------------------

static bm_status gvs_run_ours_once(gvs_state *s)
{
    switch (s->kind) {
    case GVS_ZEROSUM:
        return bm_gpu_game_zerosum_f32(s->ctx, gvs_buf(s->in0), gvs_buf(s->o0),
                                       gvs_buf(s->o1), gvs_null(), &s->zs_p, NULL);
    case GVS_CFR:
        return bm_gpu_game_cfr_f32(s->ctx, gvs_buf(s->in0), gvs_buf(s->in1),
                                   gvs_buf(s->in2), gvs_buf(s->in3),
                                   gvs_buf(s->in4), gvs_buf(s->in5),
                                   gvs_buf(s->o0), gvs_buf(s->o1), &s->cfr_p, NULL);
    case GVS_QRE:
        return bm_gpu_game_qre_f32(s->ctx, gvs_buf(s->in0), gvs_buf(s->in1),
                                   gvs_buf(s->o0), gvs_buf(s->o1), gvs_null(),
                                   &s->qre_p, NULL);
    case GVS_CE:
        return bm_gpu_game_ce_f32(s->ctx, gvs_buf(s->in0), gvs_buf(s->in1),
                                  gvs_buf(s->o0), gvs_null(), &s->ce_p, NULL);
    case GVS_REPLICATOR:
        return bm_gpu_game_replicator_f32(
            s->ctx, gvs_buf(s->in0), gvs_buf(s->in1), gvs_null(), gvs_null(),
            gvs_null(), gvs_null(), gvs_buf(s->o0), gvs_null(), gvs_null(),
            &s->rep_p, NULL);
    case GVS_SHAPLEY:
        return bm_gpu_game_shapley_f32(s->ctx, gvs_buf(s->in0), gvs_null(),
                                       gvs_buf(s->o0), gvs_buf(s->o1), gvs_null(),
                                       &s->shap_p, NULL);
    }
    return BM_ERR_ARG;
}

static bm_status gvs_run_base_once(const gvs_state *s, gvs_cand cand)
{
    if (cand >= GC_MPSG_EXL1) {
        @autoreleasepool {
            MPSCommandBuffer *mcb =
                [MPSCommandBuffer commandBufferFromCommandQueue:g_gvs_q];
            if (mcb == nil) return BM_ERR_METAL;
            if (s->kind == GVS_ZEROSUM) {
                gvs_encode_mps_step(mcb, &s->m_prep, &s->a_prep, cand);
                int cur_a = 1;
                for (uint32_t it = 0u; it < s->d2; it++) {
                    gvs_encode_mps_step(mcb, &s->m_step,
                                        cur_a ? &s->a_ping : &s->a_pong, cand);
                    cur_a = !cur_a;
                }
                gvs_encode_mps_step(mcb, &s->m_fin,
                                    cur_a ? &s->a_fin_a : &s->a_fin_b, cand);
            } else if (s->kind == GVS_CE) {
                gvs_encode_mps_step(mcb, &s->m_prep, &s->a_prep, cand);
                int cur_a = 1;
                for (uint32_t it = 0u; it < s->d2; it++) {
                    gvs_encode_mps_step(mcb, &s->m_step,
                                        cur_a ? &s->a_ping : &s->a_pong, cand);
                    cur_a = !cur_a;
                    if (((it + 1u) & 31u) == 0u) {
                        gvs_encode_mps_step(mcb, &s->m_rst,
                                            cur_a ? &s->a_rst_a : &s->a_rst_b,
                                            cand);
                        cur_a = !cur_a;
                    }
                }
                gvs_encode_mps_step(mcb, &s->m_fin,
                                    cur_a ? &s->a_fin_a : &s->a_fin_b, cand);
            } else {
                // GVS_REPLICATOR
                uint32_t nst = s->d2;
                if (nst == 1u) {
                    gvs_encode_mps_step(mcb, &s->m_step, &s->a_single, cand);
                } else {
                    int to_tmp = ((nst & 1u) == 0u);
                    gvs_encode_mps_step(mcb, &s->m_step,
                                        to_tmp ? &s->a_first : &s->a_single, cand);
                    for (uint32_t st = 1u; st < nst; st++) {
                        gvs_encode_mps_step(mcb, &s->m_step,
                                            to_tmp ? &s->a_ping : &s->a_pong,
                                            cand);
                        to_tmp = !to_tmp;
                    }
                }
            }
            return gvs_wait_mps_cb(mcb);
        }
    }

    switch (s->kind) {
    case GVS_ZEROSUM:
        gvs_zerosum_base_cpu(s, cand == GC_VFORCE_10C);
        return BM_OK;
    case GVS_CFR:
        gvs_cfr_base_cpu(s, cand == GC_VFORCE_10C);
        return BM_OK;
    case GVS_QRE:
        gvs_qre_base_cpu(s, cand == GC_LAPACK_10C);
        return BM_OK;
    case GVS_CE:
        gvs_ce_base_cpu(s, cand == GC_VDSP_10C);
        return BM_OK;
    case GVS_REPLICATOR:
        gvs_replicator_base_cpu(s, cand == GC_VFORCE_10C);
        return BM_OK;
    case GVS_SHAPLEY:
        gvs_shapley_base_cpu(s, cand == GC_VDSP_10C);
        return BM_OK;
    }
    return BM_ERR_ARG;
}

static void gvs_corrupt_side(const gvs_state *s, int side)
{
    id<MTLBuffer> b = (side == VS_OURS) ? s->o0 : s->b0;
    if (b != nil) ((float *)b.contents)[0] = NAN;
}

static int gvs_verify_side(const gvs_state *s, int side, char *note, size_t nsz)
{
    const float *p0 = (const float *)((side == VS_OURS) ? s->o0.contents : s->b0.contents);
    const float *p1 = (side == VS_OURS)
                          ? (s->o1 ? (const float *)s->o1.contents : NULL)
                          : (s->b1 ? (const float *)s->b1.contents : NULL);
    double err = 0.0, tol = 1.0e-3;
    switch (s->kind) {
    case GVS_ZEROSUM: {
        size_t n = (size_t)s->d0 * s->d1;
        double e0 = gvs_max_abs(p0, s->ref0, n);
        double e1 = gvs_max_abs(p1, s->ref1, n);
        err = fmax(e0, e1);
        tol = 1.0e-4;
        snprintf(note, nsz, "max_abs=%.2e (tol %.0e)", err, tol);
        return isfinite(err) && err <= tol;
    }
    case GVS_CFR: {
        size_t n0 = (size_t)s->d0 * s->cfr_p.total_actions;
        size_t n1 = (size_t)s->d0 * 4u;
        double e0 = gvs_rel_l2(p0, s->ref0, n0);
        double e1 = gvs_max_abs(p1, s->ref1, n1);
        err = fmax(e0, e1);
        tol = 1.0e-4;
        snprintf(note, nsz, "rel_l2=%.2e diag=%.2e (tol %.0e)", e0, e1, tol);
        return isfinite(err) && err <= tol;
    }
    case GVS_QRE: {
        size_t n = (size_t)s->d0 * s->d1;
        double e0 = gvs_max_abs(p0, s->ref0, n);
        double e1 = gvs_max_abs(p1, s->ref1, n);
        err = fmax(e0, e1);
        tol = 2.0e-4;
        snprintf(note, nsz, "max_abs=%.2e (tol %.0e)", err, tol);
        return isfinite(err) && err <= tol;
    }
    case GVS_CE: {
        size_t n = (size_t)s->d0 * s->d1 * s->d1;
        err = gvs_max_abs(p0, s->ref0, n);
        tol = 1.0e-4;
        snprintf(note, nsz, "max_abs=%.2e (tol %.0e)", err, tol);
        return isfinite(err) && err <= tol;
    }
    case GVS_REPLICATOR: {
        size_t n = (size_t)s->d0 * s->d1;
        err = gvs_max_abs(p0, s->ref0, n);
        tol = 1.0e-4;
        snprintf(note, nsz, "max_abs=%.2e (tol %.0e)", err, tol);
        return isfinite(err) && err <= tol;
    }
    case GVS_SHAPLEY: {
        size_t n = (size_t)s->d0 * s->d1;
        double e0 = gvs_rel_l2(p0, s->ref0, n);
        double e1 = gvs_rel_l2(p1, s->ref1, n);
        err = fmax(e0, e1);
        tol = 1.0e-5;
        snprintf(note, nsz, "rel_l2=%.2e (tol %.0e)", err, tol);
        return isfinite(err) && err <= tol;
    }
    }
    return 0;
}

static bm_status gvs_sample(void *vstate, int side, uint32_t calls, uint64_t *ns)
{
    gvs_state *s = (gvs_state *)vstate;
    uint64_t t0 = bm_cpu_now_ns();
    for (uint32_t c = 0u; c < calls; c++) {
        bm_status st = (side == VS_OURS) ? gvs_run_ours_once(s)
                                         : gvs_run_base_once(s, s->best_cand);
        if (st != BM_OK) return st;
    }
    *ns = bm_cpu_now_ns() - t0;
    return BM_OK;
}

bm_status vs_game_prepare(const vs_request *request, vs_pair *pair,
                          char *message, size_t message_size)
{
    if (request == NULL || pair == NULL) return BM_ERR_ARG;
    @autoreleasepool {
        bm_status st = gvs_open_metal(message, message_size);
        if (st != BM_OK) return st;

        gvs_kind kind;
        int want_dims = 3;
        if (strcmp(request->name, "game.hetero.zerosum.f32") == 0) {
            kind = GVS_ZEROSUM;
        } else if (strcmp(request->name, "game.hetero.cfr.f32") == 0) {
            kind = GVS_CFR;
        } else if (strcmp(request->name, "game.hetero.qre.f32") == 0) {
            kind = GVS_QRE;
        } else if (strcmp(request->name, "game.hetero.ce.f32") == 0) {
            kind = GVS_CE;
        } else if (strcmp(request->name, "game.hetero.replicator.f32") == 0) {
            kind = GVS_REPLICATOR;
        } else if (strcmp(request->name, "game.hetero.shapley.f32") == 0) {
            kind = GVS_SHAPLEY;
            want_dims = 2;
        } else {
            snprintf(message, message_size, "unknown game case '%s'",
                     request->name);
            return BM_ERR_ARG;
        }
        if (request->dim_count != want_dims) {
            snprintf(message, message_size, "'%s' wants %d dimensions",
                     request->name, want_dims);
            return BM_ERR_ARG;
        }
        for (int i = 0; i < want_dims; i++) {
            if (request->dims[i] == 0ull ||
                request->dims[i] > (uint64_t)(UINT32_MAX - 1u)) {
                snprintf(message, message_size, "dimension %d out of range", i);
                return BM_ERR_ARG;
            }
        }

        gvs_state *s = (gvs_state *)calloc(1u, sizeof *s);
        if (s == NULL) {
            snprintf(message, message_size, "OOM allocating game bench state");
            return BM_ERR_MEMORY;
        }
        s->kind = kind;
        s->d0 = (uint32_t)request->dims[0];
        s->d1 = (uint32_t)request->dims[1];
        s->d2 = want_dims >= 3 ? (uint32_t)request->dims[2] : 0u;

        st = bm_gpu_game_create((__bridge void *)g_gvs_dev,
                                (__bridge void *)g_gvs_q, BM_GAME_HETERO,
                                &s->ctx, message, message_size);
        if (st != BM_OK) {
            gvs_release(s);
            return st;
        }

        gvs_cand cands[GVS_MAX_CANDS];
        int n_cands = 0;
        double bytes = 0.0, flops = 0.0;

        if (kind == GVS_ZEROSUM) {
            uint32_t ng = s->d0, m = s->d1, nit = s->d2;
            if (ng > BM_GAME_ZS_MAX_GAMES || m < BM_GAME_ZS_MIN_DIM ||
                m > BM_GAME_ZS_MAX_DIM || nit > BM_GAME_ZS_MAX_ITERS) {
                snprintf(message, message_size, "zerosum dims out of bounds");
                gvs_release(s);
                return BM_ERR_ARG;
            }
            uint64_t mn = (uint64_t)m * m;
            uint64_t mem = (uint64_t)ng * (mn * 2ull + 24ull * m) * 4ull;
            if (mem > GVS_MAX_RAM_BYTES) {
                snprintf(message, message_size, "zerosum exceeds 6 GiB cap");
                gvs_release(s);
                return BM_ERR_MEMORY;
            }
            s->zs_p = bm_game_zerosum_params_default(ng, m, m, nit);
            s->zs_p.algo = BM_GAME_ZEROSUM_OMWU;
            s->zs_p.step_size = 0.5f;
            s->zs_p.flags = BM_GAME_ZS_FLAG_FIXED_ITERS;

            s->in0 = gvs_alloc_shared((size_t)ng * mn * 4u);
            s->o0 = gvs_alloc_shared((size_t)ng * m * 4u);
            s->o1 = gvs_alloc_shared((size_t)ng * m * 4u);
            s->b0 = gvs_alloc_shared((size_t)ng * m * 4u);
            s->b1 = gvs_alloc_shared((size_t)ng * m * 4u);
            s->ref0 = (float *)malloc((size_t)ng * m * 4u);
            s->ref1 = (float *)malloc((size_t)ng * m * 4u);
            s->ws_stride = (size_t)(2u * mn + 10u * m);
            s->ws_base = malloc(GVS_CPU_THREADS * s->ws_stride * 4u);
            if (!s->in0 || !s->o0 || !s->o1 || !s->b0 || !s->b1 || !s->ref0 ||
                !s->ref1 || !s->ws_base) {
                snprintf(message, message_size, "OOM allocating zerosum buffers");
                gvs_release(s);
                return BM_ERR_MEMORY;
            }
            gvs_gen_zerosum(ng, m, (float *)s->in0.contents);
            gvs_zerosum_base_cpu(s, 0);
            memcpy(s->ref0, s->b0.contents, (size_t)ng * m * 4u);
            memcpy(s->ref1, s->b1.contents, (size_t)ng * m * 4u);
            if (gvs_build_mps_zerosum(s)) {
                s->has_mps = 1;
                cands[n_cands++] = GC_MPSG_EXL1;
                cands[n_cands++] = GC_MPSG_EXL0;
                cands[n_cands++] = GC_MPSG_L1;
                cands[n_cands++] = GC_MPSG_L0;
            }
            cands[n_cands++] = GC_VFORCE_10C;
            cands[n_cands++] = GC_GCD_10C;
            bytes = (double)((uint64_t)ng * (mn + 2ull * m) * 4ull);
            flops = (double)ng * (double)nit * (4.0 * (double)mn + 28.0 * (double)m);
        } else if (kind == GVS_CFR) {
            uint32_t ng = s->d0, nn = s->d1, nit = s->d2;
            if (ng > BM_GAME_CFR_MAX_GAMES || nn < BM_GAME_CFR_MIN_NODES ||
                nn > BM_GAME_CFR_MAX_NODES || nit > BM_GAME_CFR_MAX_ITERS) {
                snprintf(message, message_size, "cfr dims out of bounds");
                gvs_release(s);
                return BM_ERR_ARG;
            }
            uint64_t mem = (uint64_t)ng * ((uint64_t)nn + 520ull) * 4ull;
            if (mem > GVS_MAX_RAM_BYTES) {
                snprintf(message, message_size, "cfr exceeds 6 GiB cap");
                gvs_release(s);
                return BM_ERR_MEMORY;
            }
            s->in0 = gvs_alloc_shared((size_t)nn * 4u * 4u);
            s->in1 = gvs_alloc_shared((size_t)(nn - 1u) * 4u);
            s->in2 = gvs_alloc_shared((size_t)(nn - 1u) * 4u);
            s->in3 = gvs_alloc_shared(20u * 4u);
            s->in4 = gvs_alloc_shared(BM_GAME_CFR_MAX_INFOSETS * 4u * 4u);
            s->in5 = gvs_alloc_shared((size_t)ng * nn * 4u);
            if (!s->in0 || !s->in1 || !s->in2 || !s->in3 || !s->in4 || !s->in5) {
                snprintf(message, message_size, "OOM allocating cfr inputs");
                gvs_release(s);
                return BM_ERR_MEMORY;
            }
            if (!gvs_gen_cfr_tree(ng, nn, nit, &s->cfr_p,
                                  (uint32_t *)s->in0.contents,
                                  (uint32_t *)s->in1.contents,
                                  (float *)s->in2.contents,
                                  (uint32_t *)s->in3.contents,
                                  (uint32_t *)s->in4.contents,
                                  (float *)s->in5.contents, &s->cfr_topo)) {
                snprintf(message, message_size, "cfr tree generation failed");
                gvs_release(s);
                return BM_ERR_ARG;
            }
            uint32_t ta = s->cfr_p.total_actions;
            s->o0 = gvs_alloc_shared((size_t)ng * ta * 4u);
            s->o1 = gvs_alloc_shared((size_t)ng * 4u * 4u);
            s->b0 = gvs_alloc_shared((size_t)ng * ta * 4u);
            s->b1 = gvs_alloc_shared((size_t)ng * 4u * 4u);
            s->ref0 = (float *)malloc((size_t)ng * ta * 4u);
            s->ref1 = (float *)malloc((size_t)ng * 4u * 4u);
            s->ws_stride = (size_t)(3u * ta + 4u * nn);
            s->ws_base = malloc(GVS_CPU_THREADS * s->ws_stride * 4u);
            if (!s->o0 || !s->o1 || !s->b0 || !s->b1 || !s->ref0 || !s->ref1 ||
                !s->ws_base) {
                snprintf(message, message_size, "OOM allocating cfr outputs");
                gvs_release(s);
                return BM_ERR_MEMORY;
            }
            gvs_cfr_base_cpu(s, 0);
            memcpy(s->ref0, s->b0.contents, (size_t)ng * ta * 4u);
            memcpy(s->ref1, s->b1.contents, (size_t)ng * 4u * 4u);
            cands[n_cands++] = GC_VFORCE_10C;
            cands[n_cands++] = GC_GCD_10C;
            bytes = (double)((uint64_t)ng * (nn + ta + 4ull) * 4ull);
            flops = (double)ng * (double)nit * (14.0 * (double)nn + 10.0 * (double)ta);
        } else if (kind == GVS_QRE) {
            uint32_t ng = s->d0, m = s->d1, nst = s->d2;
            if (ng > BM_GAME_QRE_MAX_GAMES || m < BM_GAME_QRE_MIN_DIM ||
                m > BM_GAME_QRE_MAX_DIM || nst > BM_GAME_QRE_MAX_STEPS) {
                snprintf(message, message_size, "qre dims out of bounds");
                gvs_release(s);
                return BM_ERR_ARG;
            }
            uint64_t mn = (uint64_t)m * m;
            uint64_t mem = (uint64_t)ng * (2ull * mn + 8ull * m) * 4ull;
            if (mem > GVS_MAX_RAM_BYTES) {
                snprintf(message, message_size, "qre exceeds 6 GiB cap");
                gvs_release(s);
                return BM_ERR_MEMORY;
            }
            s->qre_p = bm_game_qre_params_default(ng, m, m, nst, 4.0f);
            s->qre_p.max_newton = 4u;
            s->qre_p.tol = 1.0e-5f;

            s->in0 = gvs_alloc_shared((size_t)ng * mn * 4u);
            s->in1 = gvs_alloc_shared((size_t)ng * mn * 4u);
            s->o0 = gvs_alloc_shared((size_t)ng * m * 4u);
            s->o1 = gvs_alloc_shared((size_t)ng * m * 4u);
            s->b0 = gvs_alloc_shared((size_t)ng * m * 4u);
            s->b1 = gvs_alloc_shared((size_t)ng * m * 4u);
            s->ref0 = (float *)malloc((size_t)ng * m * 4u);
            s->ref1 = (float *)malloc((size_t)ng * m * 4u);
            s->ws_stride = (size_t)(6u * mn + 14u * m);
            s->ws_base = malloc(GVS_CPU_THREADS * s->ws_stride * 4u);
            if (!s->in0 || !s->in1 || !s->o0 || !s->o1 || !s->b0 || !s->b1 ||
                !s->ref0 || !s->ref1 || !s->ws_base) {
                snprintf(message, message_size, "OOM allocating qre buffers");
                gvs_release(s);
                return BM_ERR_MEMORY;
            }
            gvs_gen_bimatrix(ng, m, (float *)s->in0.contents,
                             (float *)s->in1.contents, 0x19500003u);
            gvs_qre_base_cpu(s, 0);
            memcpy(s->ref0, s->b0.contents, (size_t)ng * m * 4u);
            memcpy(s->ref1, s->b1.contents, (size_t)ng * m * 4u);
            cands[n_cands++] = GC_LAPACK_10C;
            cands[n_cands++] = GC_GCD_10C;
            double md = (double)m;
            bytes = (double)((uint64_t)ng * (2ull * mn + 2ull * m) * 4ull);
            flops = (double)ng * (double)nst * 2.5 *
                    ((8.0 / 3.0) * md * md * md + 8.0 * md * md);
        } else if (kind == GVS_CE) {
            uint32_t ng = s->d0, m = s->d1, nit = s->d2;
            if (ng > BM_GAME_CE_MAX_GAMES || m < BM_GAME_CE_MIN_DIM ||
                m > BM_GAME_CE_MAX_DIM || nit > BM_GAME_CE_MAX_ITERS) {
                snprintf(message, message_size, "ce dims out of bounds");
                gvs_release(s);
                return BM_ERR_ARG;
            }
            uint64_t mn = (uint64_t)m * m;
            uint64_t mem = (uint64_t)ng * (19ull * mn) * 4ull;
            if (mem > GVS_MAX_RAM_BYTES) {
                snprintf(message, message_size, "ce exceeds 6 GiB cap");
                gvs_release(s);
                return BM_ERR_MEMORY;
            }
            s->ce_p = bm_game_ce_params_default(ng, m, m, nit);
            s->ce_p.algo = BM_GAME_CE_PDHG;
            s->ce_p.welfare_weight = 0.25f;
            s->ce_p.flags = BM_GAME_CE_FLAG_FIXED_ITERS;

            s->in0 = gvs_alloc_shared((size_t)ng * mn * 4u);
            s->in1 = gvs_alloc_shared((size_t)ng * mn * 4u);
            s->o0 = gvs_alloc_shared((size_t)ng * mn * 4u);
            s->b0 = gvs_alloc_shared((size_t)ng * mn * 4u);
            s->ref0 = (float *)malloc((size_t)ng * mn * 4u);
            s->ws_stride = (size_t)(14u * mn + 2u * m);
            s->ws_base = malloc(GVS_CPU_THREADS * s->ws_stride * 4u);
            if (!s->in0 || !s->in1 || !s->o0 || !s->b0 || !s->ref0 || !s->ws_base) {
                snprintf(message, message_size, "OOM allocating ce buffers");
                gvs_release(s);
                return BM_ERR_MEMORY;
            }
            gvs_gen_bimatrix(ng, m, (float *)s->in0.contents,
                             (float *)s->in1.contents, 0x19500004u);
            gvs_ce_base_cpu(s, 0);
            memcpy(s->ref0, s->b0.contents, (size_t)ng * mn * 4u);
            if (gvs_build_mps_ce(s)) {
                s->has_mps = 1;
                cands[n_cands++] = GC_MPSG_EXL1;
                cands[n_cands++] = GC_MPSG_EXL0;
                cands[n_cands++] = GC_MPSG_L1;
                cands[n_cands++] = GC_MPSG_L0;
            }
            cands[n_cands++] = GC_VDSP_10C;
            cands[n_cands++] = GC_GCD_10C;
            double md = (double)m;
            bytes = (double)((uint64_t)ng * 3ull * mn * 4ull);
            flops = (double)ng * (double)nit * (8.0 * md * md * md + 24.0 * md * md);
        } else if (kind == GVS_REPLICATOR) {
            uint32_t ng = s->d0, m = s->d1, nst = s->d2;
            if (ng > BM_GAME_REP_MAX_GAMES || m < BM_GAME_REP_MIN_DIM ||
                m > BM_GAME_REP_MAX_DIM || nst > BM_GAME_REP_MAX_STEPS) {
                snprintf(message, message_size, "replicator dims out of bounds");
                gvs_release(s);
                return BM_ERR_ARG;
            }
            uint64_t mm = (uint64_t)m * m;
            uint64_t mem = (uint64_t)ng * (mm + 6ull * m) * 4ull;
            if (mem > GVS_MAX_RAM_BYTES) {
                snprintf(message, message_size, "replicator exceeds 6 GiB cap");
                gvs_release(s);
                return BM_ERR_MEMORY;
            }
            s->rep_p = bm_game_replicator_params_default(ng, m, nst, 0.02f);
            s->rep_p.mut_rate = 0.01f;
            s->rep_p.rep_mode = BM_GAME_REP_SYMMETRIC;

            s->in0 = gvs_alloc_shared((size_t)ng * mm * 4u);
            s->in1 = gvs_alloc_shared((size_t)ng * m * 4u);
            s->o0 = gvs_alloc_shared((size_t)ng * m * 4u);
            s->b0 = gvs_alloc_shared((size_t)ng * m * 4u);
            s->ref0 = (float *)malloc((size_t)ng * m * 4u);
            s->ws_stride = (size_t)(8u * m);
            s->ws_base = malloc(GVS_CPU_THREADS * s->ws_stride * 4u);
            if (!s->in0 || !s->in1 || !s->o0 || !s->b0 || !s->ref0 || !s->ws_base) {
                snprintf(message, message_size, "OOM allocating replicator buffers");
                gvs_release(s);
                return BM_ERR_MEMORY;
            }
            gvs_gen_replicator(ng, m, (float *)s->in0.contents,
                               (float *)s->in1.contents);
            gvs_replicator_base_cpu(s, 0);
            memcpy(s->ref0, s->b0.contents, (size_t)ng * m * 4u);
            if (gvs_build_mps_replicator(s)) {
                s->has_mps = 1;
                cands[n_cands++] = GC_MPSG_EXL1;
                cands[n_cands++] = GC_MPSG_EXL0;
                cands[n_cands++] = GC_MPSG_L1;
                cands[n_cands++] = GC_MPSG_L0;
            }
            cands[n_cands++] = GC_VFORCE_10C;
            cands[n_cands++] = GC_GCD_10C;
            bytes = (double)((uint64_t)ng * (mm + 2ull * m) * 4ull);
            flops = (double)ng * (double)nst * (8.0 * (double)mm + 64.0 * (double)m);
        } else {
            // GVS_SHAPLEY
            uint32_t ng = s->d0, np = s->d1;
            if (ng > BM_GAME_SHAP_MAX_GAMES || np < 2u ||
                np > BM_GAME_SHAP_MAX_EXACT_PLAYERS) {
                snprintf(message, message_size, "shapley dims out of bounds");
                gvs_release(s);
                return BM_ERR_ARG;
            }
            uint64_t nc = 1ull << np;
            uint64_t mem =
                (uint64_t)ng * (nc + 4ull * np) * 4ull +
                (uint64_t)GVS_CPU_THREADS * 3ull * nc * 8ull;
            if (mem > GVS_MAX_RAM_BYTES ||
                (uint64_t)ng * nc > BM_GAME_SHAP_MAX_EXACT_ELEMS) {
                snprintf(message, message_size, "shapley exceeds memory cap");
                gvs_release(s);
                return BM_ERR_MEMORY;
            }
            s->shap_p = bm_game_shapley_params_default(ng, np);
            s->shap_p.coop_mode = BM_GAME_SHAPLEY_EXACT;

            s->in0 = gvs_alloc_shared((size_t)ng * nc * 4u);
            s->o0 = gvs_alloc_shared((size_t)ng * np * 4u);
            s->o1 = gvs_alloc_shared((size_t)ng * np * 4u);
            s->b0 = gvs_alloc_shared((size_t)ng * np * 4u);
            s->b1 = gvs_alloc_shared((size_t)ng * np * 4u);
            s->ref0 = (float *)malloc((size_t)ng * np * 4u);
            s->ref1 = (float *)malloc((size_t)ng * np * 4u);
            s->ws_stride = (size_t)(3u * nc);
            s->ws_base = malloc(GVS_CPU_THREADS * s->ws_stride * sizeof(double));
            if (!s->in0 || !s->o0 || !s->o1 || !s->b0 || !s->b1 || !s->ref0 ||
                !s->ref1 || !s->ws_base) {
                snprintf(message, message_size, "OOM allocating shapley buffers");
                gvs_release(s);
                return BM_ERR_MEMORY;
            }
            gvs_gen_shapley(ng, np, (float *)s->in0.contents);
            gvs_shapley_base_cpu(s, 0);
            memcpy(s->ref0, s->b0.contents, (size_t)ng * np * 4u);
            memcpy(s->ref1, s->b1.contents, (size_t)ng * np * 4u);
            cands[n_cands++] = GC_VDSP_10C;
            cands[n_cands++] = GC_GCD_10C;
            bytes = (double)((uint64_t)ng * (nc + 2ull * np) * 4ull);
            flops = (double)ng * (double)nc * (3.0 * (double)np + 6.0);
        }

        // Run ours once, apply --corrupt ours if requested, verify against standalone ref
        st = gvs_run_ours_once(s);
        if (st != BM_OK) {
            snprintf(message, message_size, "ours failed: %s", bm_status_str(st));
            gvs_release(s);
            return st;
        }
        if (request->corrupt == VS_OURS) gvs_corrupt_side(s, VS_OURS);
        memset(pair, 0, sizeof *pair);
        pair->check_pass[VS_OURS] = gvs_verify_side(
            s, VS_OURS, pair->check[VS_OURS], sizeof pair->check[VS_OURS]);

        // Trial every base candidate, pick fastest passing via shown_4g(med)
        double best_shown = INFINITY;
        int best_idx = -1;
        char trials_buf[192] = "";
        char last_fail[160] = "";
        size_t tpos = 0u;

        for (int ci = 0; ci < n_cands; ci++) {
            gvs_cand c = cands[ci];
            bm_status cs = gvs_run_base_once(s, c);
            char cnote[160] = "";
            int cpass = (cs == BM_OK) &&
                        gvs_verify_side(s, VS_BASE, cnote, sizeof cnote);
            if (!cpass) {
                snprintf(last_fail, sizeof last_fail, "%s:%s", gvs_cand_name(c),
                         cnote);
            }
            double med = INFINITY;
            if (cpass) {
                uint64_t w0 = bm_cpu_now_ns();
                while (bm_cpu_now_ns() - w0 < GVS_TRIAL_WARM_NS) {
                    if (gvs_run_base_once(s, c) != BM_OK) {
                        cpass = 0;
                        break;
                    }
                    if (bm_cpu_now_ns() - w0 > 50000000ull) break;
                }
            }
            if (cpass) {
                double ts[GVS_TRIAL_SAMPLES];
                for (int r = 0; r < GVS_TRIAL_SAMPLES; r++) {
                    uint64_t t0 = bm_cpu_now_ns();
                    cs = gvs_run_base_once(s, c);
                    uint64_t t1 = bm_cpu_now_ns();
                    if (cs != BM_OK) {
                        cpass = 0;
                        break;
                    }
                    ts[r] = (double)(t1 - t0);
                }
                if (cpass) {
                    qsort(ts, GVS_TRIAL_SAMPLES, sizeof(double), gvs_cmp_double);
                    med = ts[GVS_TRIAL_SAMPLES / 2];
                }
            }
            char entry[48];
            if (cpass && isfinite(med)) {
                snprintf(entry, sizeof entry, "%s=%.4g", gvs_cand_name(c), med);
                double sh = gvs_shown_4g(med);
                if (sh < best_shown) {
                    best_shown = sh;
                    best_idx = ci;
                }
            } else {
                snprintf(entry, sizeof entry, "%s=inf", gvs_cand_name(c));
            }
            if (tpos + strlen(entry) + 2u < sizeof trials_buf) {
                if (tpos > 0u) trials_buf[tpos++] = ' ';
                memcpy(trials_buf + tpos, entry, strlen(entry) + 1u);
                tpos += strlen(entry);
            }
        }

        if (best_idx < 0) {
            snprintf(message, message_size,
                     "all base candidates failed verification (trials: %s, last: %s)",
                     trials_buf, last_fail);
            gvs_release(s);
            return BM_ERR_MISMATCH;
        }
        s->best_cand = cands[best_idx];
        st = gvs_run_base_once(s, s->best_cand);
        if (st != BM_OK) {
            snprintf(message, message_size, "best base failed: %s",
                     bm_status_str(st));
            gvs_release(s);
            return st;
        }
        if (request->corrupt == VS_BASE) gvs_corrupt_side(s, VS_BASE);
        pair->check_pass[VS_BASE] = gvs_verify_side(
            s, VS_BASE, pair->check[VS_BASE], sizeof pair->check[VS_BASE]);

        // Settle HETERO EMA calibration (1 verify + 3 warmup = 4 total calls <= 4)
        for (int w = 0; w < 3; w++) (void)gvs_run_ours_once(s);

        pair->state = s;
        pair->sample = gvs_sample;
        pair->release = gvs_release;
        pair->bytes = bytes;
        pair->flops = flops;
        pair->calls = 1u;
        snprintf(pair->base_call, sizeof pair->base_call, "%s",
                 gvs_cand_name(s->best_cand));
        snprintf(pair->trials, sizeof pair->trials, "%s", trials_buf);
        return BM_OK;
    }
}
