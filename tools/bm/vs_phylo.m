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

#include <baremetal/phylo.h>
#include <baremetal/status.h>
#include <baremetal/timing.h>

#define PVS_CPU_THREADS 10u
#define PVS_TRIAL_SAMPLES 3
#define PVS_TRIAL_WARM_NS 15000000ull
#define PVS_SPIN_TIMEOUT_NS 60000000000ull
#define PVS_MAX_CANDS 8
#define PVS_MAX_RAM_BYTES (6ull << 30)
#define PVS_LN2 0.693147180559945309417232121458176568

typedef enum pvs_kind {
    PVS_HETERO_FELS_DNA = 0,
    PVS_HETERO_FELS_AA = 1,
    PVS_HETERO_NNI = 2,
    PVS_HETERO_DIST = 3,
    PVS_GPU_NJ = 4,
    PVS_HETERO_WF = 5,
} pvs_kind;

typedef enum pvs_cand {
    PC_GCD_10C = 0,
    PC_GCD_1T = 1,
    PC_VFORCE_10C = 2,
    PC_CBLAS_10C = 3,
    PC_MPSG_L1 = 4,
    PC_MPSG_L0 = 5,
    PC_MPSG_EX_L1 = 6,
    PC_MPSG_EX_L0 = 7,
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
    case PC_GCD_1T: return "gcd.1t";
    case PC_VFORCE_10C: return "vforce.10c";
    case PC_CBLAS_10C: return "cblas.10c";
    case PC_MPSG_L1: return "mpsg.l1.ev";
    case PC_MPSG_L0: return "mpsg.l0.ev";
    case PC_MPSG_EX_L1: return "mpsg.exl1.ev";
    case PC_MPSG_EX_L0: return "mpsg.exl0.ev";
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
    return (double)(pvs_sm64(st) >> 11) * 0x1.0p-53;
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

static inline bm_phylo_buf pvs_buf(id<MTLBuffer> b)
{
    return (bm_phylo_buf){(__bridge void *)b, 0u};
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
// MPSGraph Bundle Helpers (L1 / L0 / exL1 / exL0 + shared-event spin-wait)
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
    if (b->ex_l1 == nil || b->ex_l0 == nil) {
        pvs_mps_bundle_clear(b);
        return 0;
    }
    return 1;
}

static int pvs_args_bind(pvs_mps_args *a, const pvs_mps_bundle *b,
                         NSArray<MPSGraphTensorData *> *feed_td,
                         NSArray<MPSGraphTensorData *> *target_td)
{
    pvs_mps_args_clear(a);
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

static void pvs_encode_bundle(MPSCommandBuffer *mcb, const pvs_mps_bundle *b,
                              const pvs_mps_args *a, pvs_cand c)
{
    if (c == PC_MPSG_L1) {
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
    } else if (c == PC_MPSG_EX_L1) {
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
}

// ---------------------------------------------------------------------------
// Benchmark State Container & Clean Teardown
// ---------------------------------------------------------------------------

typedef struct pvs_nni_topo {
    uint32_t n_taxa, n_int, n_nodes, n_inner, root;
    int has_root_inner;
    uint32_t root_edge_l, root_edge_r;
    uint32_t *parent, *sibling, *left, *right, *edge_up, *edge_l, *edge_r;
    bm_phylo_nni_edge *nni_edges;
} pvs_nni_topo;

typedef struct pvs_state {
    pvs_kind kind;
    pvs_cand base_cand;
    bm_gpu_phylo *ctx;

    bm_phylo_felsenstein_params fels_p;
    bm_phylo_nni_params nni_p;
    bm_phylo_dist_params dist_p;
    bm_phylo_nj_params nj_p;
    bm_phylo_wf_params wf_p;

    // Ours buffers
    id<MTLBuffer> in0, in1, in2, in3, in4, in5, in6, in7;
    id<MTLBuffer> out0, out1, out2, out3, out4;

    // Separate Base buffers (never alias ours cache/memory!)
    id<MTLBuffer> b_in0, b_in1, b_in2, b_in3, b_in4, b_in5, b_in6, b_in7;
    id<MTLBuffer> b_out0, b_out1, b_out2, b_out3, b_out4;

    // Pre-allocated zero-malloc CPU scratch for GCD / Accelerate baselines
    void *base_ws;
    size_t base_ws_bytes;
    pvs_nni_topo nni_topo;
    int has_nni_topo;
    float *nni_p_all;
    float *nni_dp_all;
    float *nni_d2p_all;
    float *nni_q_v;
    float *nni_q_w;
    float *nni_q_lam;

    // Chunked MPSGraph state for Felsenstein DNA / AA
    int has_mps;
    uint32_t mps_chunk;
    uint32_t mps_nchunks;
    pvs_mps_bundle mps_b;
    pvs_mps_args *mps_chunks;
    NSArray<id<MTLBuffer>> *mps_in_bufs;
    NSArray<id<MTLBuffer>> *mps_out_bufs;
} pvs_state;

static void pvs_nni_topo_free(pvs_nni_topo *t)
{
    free(t->parent); free(t->sibling); free(t->left); free(t->right);
    free(t->edge_up); free(t->edge_l); free(t->edge_r); free(t->nni_edges);
    memset(t, 0, sizeof *t);
}

static void pvs_state_free(void *v)
{
    pvs_state *st = (pvs_state *)v;
    if (st == NULL) return;
    @autoreleasepool {
        if (st->ctx != NULL) bm_gpu_phylo_free(st->ctx);
        free(st->base_ws);
        if (st->has_nni_topo) pvs_nni_topo_free(&st->nni_topo);
        free(st->nni_p_all);
        free(st->nni_dp_all);
        free(st->nni_d2p_all);
        free(st->nni_q_v);
        free(st->nni_q_w);
        free(st->nni_q_lam);
        if (st->mps_chunks != NULL) {
            for (uint32_t i = 0u; i < st->mps_nchunks; i++) {
                pvs_mps_args_clear(&st->mps_chunks[i]);
            }
            free(st->mps_chunks);
        }
        pvs_mps_bundle_clear(&st->mps_b);
        st->mps_in_bufs = nil;
        st->mps_out_bufs = nil;
        st->in0 = nil; st->in1 = nil; st->in2 = nil; st->in3 = nil;
        st->in4 = nil; st->in5 = nil; st->in6 = nil; st->in7 = nil;
        st->out0 = nil; st->out1 = nil; st->out2 = nil; st->out3 = nil; st->out4 = nil;
        st->b_in0 = nil; st->b_in1 = nil; st->b_in2 = nil; st->b_in3 = nil;
        st->b_in4 = nil; st->b_in5 = nil; st->b_in6 = nil; st->b_in7 = nil;
        st->b_out0 = nil; st->b_out1 = nil; st->b_out2 = nil; st->b_out3 = nil; st->b_out4 = nil;
        free(st);
    }
}

// Builds a level-synchronous balanced binary tree in valid postorder.
// Pairing adjacent active nodes (2k, 2k+1) at each level guarantees both an
// exact postorder for baremetal and exact level-synchronous batching for MPSGraph.
static void pvs_build_balanced_tree(uint32_t n_taxa, uint64_t *rng,
                                    bm_phylo_postorder_op *ops, float *blens)
{
    uint32_t *cur = (uint32_t *)malloc((size_t)n_taxa * sizeof(uint32_t));
    uint32_t *nxt = (uint32_t *)malloc((size_t)n_taxa * sizeof(uint32_t));
    for (uint32_t i = 0u; i < n_taxa; i++) cur[i] = i;
    uint32_t cnt = n_taxa;
    uint32_t op_i = 0u;
    while (cnt > 1u) {
        uint32_t pairs = cnt >> 1;
        uint32_t ncnt = 0u;
        for (uint32_t p = 0u; p < pairs; p++) {
            uint32_t parent = n_taxa + op_i;
            ops[op_i].parent = parent;
            ops[op_i].left = cur[2u * p];
            ops[op_i].right = cur[2u * p + 1u];
            ops[op_i].left_edge = 2u * op_i;
            ops[op_i].right_edge = 2u * op_i + 1u;
            ops[op_i].reserved = 0u;
            blens[2u * op_i] = (float)(0.02 + 0.16 * pvs_u01(rng));
            blens[2u * op_i + 1u] = (float)(0.02 + 0.16 * pvs_u01(rng));
            nxt[ncnt++] = parent;
            op_i++;
        }
        if ((cnt & 1u) != 0u) nxt[ncnt++] = cur[cnt - 1u];
        memcpy(cur, nxt, (size_t)ncnt * sizeof(uint32_t));
        cnt = ncnt;
    }
    free(cur);
    free(nxt);
}

static void pvs_build_gtr(float *Q, float *pi)
{
    const float pi0[4] = {0.28f, 0.22f, 0.26f, 0.24f};
    const float r6[6] = {1.2f, 3.8f, 0.9f, 1.1f, 4.1f, 1.0f};
    memcpy(pi, pi0, sizeof pi0);
    (void)bm_phylo_rate_matrix_gtr(r6, pi, 1, Q);
}

static void pvs_build_rev20(float *Q, float *pi, uint64_t *rng)
{
    double sum = 0.0;
    for (uint32_t i = 0u; i < 20u; i++) {
        pi[i] = (float)(0.03 + 0.04 * pvs_u01(rng));
        sum += (double)pi[i];
    }
    for (uint32_t i = 0u; i < 20u; i++) pi[i] = (float)((double)pi[i] / sum);
    float exch[190];
    for (uint32_t k = 0u; k < 190u; k++) {
        exch[k] = (float)(0.25 + 2.2 * pvs_u01(rng));
    }
    (void)bm_phylo_rate_matrix_rev20(exch, pi, 1, Q);
}

// ---------------------------------------------------------------------------
// Cases 1 & 2 MPSGraph Baseline: Level-Synchronous Batched Felsenstein Pruning
// ---------------------------------------------------------------------------

static int pvs_build_fels_mps(pvs_state *st)
{
    const uint32_t N = st->fels_p.n_taxa;
    const uint32_t L = st->fels_p.n_sites;
    const uint32_t C = st->fels_p.n_rates;
    const uint32_t S = st->fels_p.n_states;
    const uint32_t SS = S * S;
    const bm_phylo_postorder_op *ops =
        (const bm_phylo_postorder_op *)st->b_in0.contents;
    const uint8_t *tips = (const uint8_t *)st->b_in1.contents;
    const float *P_all = (const float *)st->b_in3.contents;
    const float *pi = (const float *)st->b_in4.contents;
    const float *rw = (const float *)st->b_in5.contents;

    // Pick site chunk so [N, C, L_chunk, S] stays <= 64 MiB (well within SLC/RAM)
    const size_t bytes_per_site = (size_t)N * C * S * 4u;
    uint32_t l_chunk = (uint32_t)((64ull << 20) / (bytes_per_site > 0u ? bytes_per_site : 1u));
    if (l_chunk < 256u) l_chunk = 256u;
    if (l_chunk > 16384u) l_chunk = 16384u;
    if (l_chunk > L) l_chunk = L;
    // Align chunk nicely
    if (l_chunk < L && l_chunk >= 512u) l_chunk &= ~255u;

    const uint32_t nchunks = (L + l_chunk - 1u) / l_chunk;
    const size_t per_in_bytes = (size_t)N * l_chunk * sizeof(int32_t);
    const size_t per_out_bytes = (size_t)l_chunk * sizeof(float);
    if ((size_t)nchunks * (per_in_bytes + per_out_bytes) > (512ull << 20)) {
        return 0;
    }

    NSMutableArray<id<MTLBuffer>> *in_arr =
        [NSMutableArray arrayWithCapacity:nchunks];
    NSMutableArray<id<MTLBuffer>> *out_arr =
        [NSMutableArray arrayWithCapacity:nchunks];
    for (uint32_t ch = 0u; ch < nchunks; ch++) {
        id<MTLBuffer> ib = pvs_alloc_shared(per_in_bytes);
        id<MTLBuffer> ob = pvs_alloc_shared(per_out_bytes);
        if (ib == nil || ob == nil) return 0;
        [in_arr addObject:ib];
        [out_arr addObject:ob];
    }
    st->mps_chunks = (pvs_mps_args *)calloc(nchunks, sizeof(pvs_mps_args));
    if (st->mps_chunks == NULL) return 0;
    st->mps_in_bufs = in_arr;
    st->mps_out_bufs = out_arr;
    st->mps_chunk = l_chunk;
    st->mps_nchunks = nchunks;

    for (uint32_t ch = 0u; ch < nchunks; ch++) {
        uint32_t s0 = ch * l_chunk;
        int32_t *dst = (int32_t *)in_arr[ch].contents;
        for (uint32_t t = 0u; t < N; t++) {
            const uint8_t *src = tips + (size_t)t * L;
            int32_t *drow = dst + (size_t)t * l_chunk;
            for (uint32_t k = 0u; k < l_chunk; k++) {
                uint32_t s = s0 + k;
                if (s < L) {
                    uint8_t v = src[s];
                    drow[k] = (S == 4u) ? (int32_t)(v & 15u)
                                        : (int32_t)(v < 20u ? v : 20u);
                } else {
                    drow[k] = (S == 4u) ? 15 : 20;
                }
            }
        }
    }

    MPSGraph *g = [[MPSGraph alloc] init];
    MPSGraphTensor *tip_ph =
        [g placeholderWithShape:@[ @(N), @(l_chunk) ]
                       dataType:MPSDataTypeInt32
                           name:@"tips"];

    // State indicator lookup table: [16, 4] for DNA masks or [21, 20] for AA
    const uint32_t lut_rows = (S == 4u) ? 16u : 21u;
    float *lut_f = (float *)calloc((size_t)lut_rows * S, sizeof(float));
    if (lut_f == NULL) return 0;
    if (S == 4u) {
        for (uint32_t m = 0u; m < 16u; m++) {
            for (uint32_t i = 0u; i < 4u; i++) {
                lut_f[m * 4u + i] = ((m & (1u << i)) != 0u) ? 1.0f : 0.0f;
            }
        }
    } else {
        for (uint32_t r = 0u; r < 20u; r++) lut_f[r * 20u + r] = 1.0f;
        for (uint32_t i = 0u; i < 20u; i++) lut_f[20u * 20u + i] = 1.0f;
    }
    MPSGraphTensor *lut_t =
        [g constantWithData:[NSData dataWithBytes:lut_f
                                           length:(size_t)lut_rows * S * 4u]
                      shape:@[ @(lut_rows), @(S) ]
                   dataType:MPSDataTypeFloat32];
    free(lut_f);

    // Gather tip indicators: [N, l_chunk, S] -> broadcast across C to [N, C, l_chunk, S]
    MPSGraphTensor *flat_idx =
        [g reshapeTensor:tip_ph withShape:@[ @(N * l_chunk) ] name:nil];
    MPSGraphTensor *gathered =
        [g gatherWithUpdatesTensor:lut_t indicesTensor:flat_idx axis:0 batchDimensions:0 name:nil];
    MPSGraphTensor *tip_clv_1 =
        [g reshapeTensor:gathered withShape:@[ @(N), @1, @(l_chunk), @(S) ] name:nil];
    MPSGraphTensor *cur_clv =
        [g broadcastTensor:tip_clv_1 toShape:@[ @(N), @(C), @(l_chunk), @(S) ] name:nil];
    MPSGraphTensor *cur_lsc =
        [g constantWithScalar:0.0
                        shape:@[ @(N), @(C), @(l_chunk), @1 ]
                     dataType:MPSDataTypeFloat32];
    MPSGraphTensor *eps_t = [g constantWithScalar:1e-30 dataType:MPSDataTypeFloat32];

    // Walk exact balanced tree levels
    uint32_t cnt = N;
    uint32_t op_i = 0u;
    while (cnt > 1u) {
        const uint32_t pairs = cnt >> 1;
        const uint32_t has_odd = cnt & 1u;
        const uint32_t pair_n = pairs * 2u;

        // Pack transposed P_L^T and P_R^T for all pairs at this level: [pairs, C, S, S]
        size_t p_lvl_cnt = (size_t)pairs * C * SS;
        float *pl_t = (float *)malloc(p_lvl_cnt * sizeof(float));
        float *pr_t = (float *)malloc(p_lvl_cnt * sizeof(float));
        if (pl_t == NULL || pr_t == NULL) {
            free(pl_t); free(pr_t);
            return 0;
        }
        for (uint32_t p = 0u; p < pairs; p++) {
            uint32_t el = ops[op_i + p].left_edge;
            uint32_t er = ops[op_i + p].right_edge;
            for (uint32_t c = 0u; c < C; c++) {
                const float *sL = P_all + ((size_t)el * C + c) * SS;
                const float *sR = P_all + ((size_t)er * C + c) * SS;
                float *dL = pl_t + ((size_t)p * C + c) * SS;
                float *dR = pr_t + ((size_t)p * C + c) * SS;
                for (uint32_t i = 0u; i < S; i++) {
                    for (uint32_t j = 0u; j < S; j++) {
                        dL[j * S + i] = sL[i * S + j];
                        dR[j * S + i] = sR[i * S + j];
                    }
                }
            }
        }
        MPSGraphTensor *tPL =
            [g constantWithData:[NSData dataWithBytes:pl_t length:p_lvl_cnt * 4u]
                          shape:@[ @(pairs), @(C), @(S), @(S) ]
                       dataType:MPSDataTypeFloat32];
        MPSGraphTensor *tPR =
            [g constantWithData:[NSData dataWithBytes:pr_t length:p_lvl_cnt * 4u]
                          shape:@[ @(pairs), @(C), @(S), @(S) ]
                       dataType:MPSDataTypeFloat32];
        free(pl_t); free(pr_t);

        MPSGraphTensor *even_part =
            has_odd ? [g sliceTensor:cur_clv dimension:0 start:0 length:pair_n name:nil]
                    : cur_clv;
        MPSGraphTensor *odd_clv =
            has_odd ? [g sliceTensor:cur_clv dimension:0 start:pair_n length:1 name:nil]
                    : nil;
        MPSGraphTensor *paired =
            [g reshapeTensor:even_part
                   withShape:@[ @(pairs), @2, @(C), @(l_chunk), @(S) ]
                        name:nil];
        MPSGraphTensor *cL =
            [g reshapeTensor:[g sliceTensor:paired dimension:1 start:0 length:1 name:nil]
                   withShape:@[ @(pairs), @(C), @(l_chunk), @(S) ]
                        name:nil];
        MPSGraphTensor *cR =
            [g reshapeTensor:[g sliceTensor:paired dimension:1 start:1 length:1 name:nil]
                   withShape:@[ @(pairs), @(C), @(l_chunk), @(S) ]
                        name:nil];

        MPSGraphTensor *pL =
            [g matrixMultiplicationWithPrimaryTensor:cL secondaryTensor:tPL name:nil];
        MPSGraphTensor *pR =
            [g matrixMultiplicationWithPrimaryTensor:cR secondaryTensor:tPR name:nil];
        MPSGraphTensor *vp =
            [g multiplicationWithPrimaryTensor:pL secondaryTensor:pR name:nil];
        MPSGraphTensor *mx =
            [g maximumWithPrimaryTensor:[g reductionMaximumWithTensor:vp axis:3 name:nil]
                        secondaryTensor:eps_t
                                   name:nil];
        MPSGraphTensor *vp_sc =
            [g divisionWithPrimaryTensor:vp secondaryTensor:mx name:nil];

        MPSGraphTensor *lsc_even =
            has_odd ? [g sliceTensor:cur_lsc dimension:0 start:0 length:pair_n name:nil]
                    : cur_lsc;
        MPSGraphTensor *odd_lsc =
            has_odd ? [g sliceTensor:cur_lsc dimension:0 start:pair_n length:1 name:nil]
                    : nil;
        MPSGraphTensor *lsc_p =
            [g reshapeTensor:lsc_even
                   withShape:@[ @(pairs), @2, @(C), @(l_chunk), @1 ]
                        name:nil];
        MPSGraphTensor *lL =
            [g reshapeTensor:[g sliceTensor:lsc_p dimension:1 start:0 length:1 name:nil]
                   withShape:@[ @(pairs), @(C), @(l_chunk), @1 ]
                        name:nil];
        MPSGraphTensor *lR =
            [g reshapeTensor:[g sliceTensor:lsc_p dimension:1 start:1 length:1 name:nil]
                   withShape:@[ @(pairs), @(C), @(l_chunk), @1 ]
                        name:nil];
        MPSGraphTensor *lsc_new =
            [g additionWithPrimaryTensor:[g additionWithPrimaryTensor:lL secondaryTensor:lR name:nil]
                         secondaryTensor:[g logarithmWithTensor:mx name:nil]
                                    name:nil];

        if (has_odd) {
            cur_clv = [g concatTensors:@[ vp_sc, odd_clv ] dimension:0 name:nil];
            cur_lsc = [g concatTensors:@[ lsc_new, odd_lsc ] dimension:0 name:nil];
        } else {
            cur_clv = vp_sc;
            cur_lsc = lsc_new;
        }
        op_i += pairs;
        cnt = pairs + has_odd;
    }

    // Root likelihood reduction across states S and rate categories C
    MPSGraphTensor *pi_t =
        [g constantWithData:[NSData dataWithBytes:pi length:(size_t)S * 4u]
                      shape:@[ @1, @1, @1, @(S) ]
                   dataType:MPSDataTypeFloat32];
    MPSGraphTensor *rw_t =
        [g constantWithData:[NSData dataWithBytes:rw length:(size_t)C * 4u]
                      shape:@[ @1, @(C), @1 ]
                   dataType:MPSDataTypeFloat32];
    MPSGraphTensor *dot =
        [g reshapeTensor:[g reductionSumWithTensor:[g multiplicationWithPrimaryTensor:cur_clv
                                                                      secondaryTensor:pi_t
                                                                                 name:nil]
                                              axis:3
                                              name:nil]
               withShape:@[ @1, @(C), @(l_chunk) ]
                    name:nil];
    MPSGraphTensor *lsc_r =
        [g reshapeTensor:cur_lsc withShape:@[ @1, @(C), @(l_chunk) ] name:nil];
    MPSGraphTensor *cat_ll =
        [g additionWithPrimaryTensor:lsc_r
                     secondaryTensor:[g logarithmWithTensor:[g multiplicationWithPrimaryTensor:rw_t
                                                                               secondaryTensor:[g maximumWithPrimaryTensor:dot
                                                                                                           secondaryTensor:eps_t
                                                                                                                      name:nil]
                                                                                          name:nil]
                                                       name:nil]
                                name:nil];
    MPSGraphTensor *max_ll = [g reductionMaximumWithTensor:cat_ll axis:1 name:nil];
    MPSGraphTensor *shifted =
        [g exponentWithTensor:[g subtractionWithPrimaryTensor:cat_ll
                                              secondaryTensor:max_ll
                                                         name:nil]
                         name:nil];
    MPSGraphTensor *sum_exp = [g reductionSumWithTensor:shifted axis:1 name:nil];
    MPSGraphTensor *site_ll =
        [g reshapeTensor:[g additionWithPrimaryTensor:max_ll
                                      secondaryTensor:[g logarithmWithTensor:sum_exp name:nil]
                                                 name:nil]
               withShape:@[ @(l_chunk) ]
                    name:@"site_ll"];

    MPSGraphShapedType *st_in =
        [[MPSGraphShapedType alloc] initWithShape:@[ @(N), @(l_chunk) ]
                                         dataType:MPSDataTypeInt32];
    if (!pvs_bundle_compile(&st->mps_b, g, @[ tip_ph ], @[ st_in ], @[ site_ll ])) {
        return 0;
    }

    // Bind per-chunk TensorData directly onto shared MTLBuffers (zero copy!)
    for (uint32_t ch = 0u; ch < nchunks; ch++) {
        MPSGraphTensorData *in_td =
            [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mps_in_bufs[ch]
                                                    shape:@[ @(N), @(l_chunk) ]
                                                 dataType:MPSDataTypeInt32];
        MPSGraphTensorData *out_td =
            [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mps_out_bufs[ch]
                                                    shape:@[ @(l_chunk) ]
                                                 dataType:MPSDataTypeFloat32];
        if (in_td == nil || out_td == nil ||
            !pvs_args_bind(&st->mps_chunks[ch], &st->mps_b, @[ in_td ], @[ out_td ])) {
            return 0;
        }
    }
    st->has_mps = 1;
    return 1;
}

static bm_status base_fels_mps(const pvs_state *st, pvs_cand c)
{
    @autoreleasepool {
        MPSCommandBuffer *mcb =
            [MPSCommandBuffer commandBufferFromCommandQueue:g_pvs_q];
        if (mcb == nil) return BM_ERR_METAL;
        for (uint32_t ch = 0u; ch < st->mps_nchunks; ch++) {
            pvs_encode_bundle(mcb, &st->mps_b, &st->mps_chunks[ch], c);
        }
        bm_status ms = pvs_wait_mps_cb(mcb);
        if (ms != BM_OK) return ms;
        float *dst = (float *)st->b_out0.contents;
        const uint32_t L = st->fels_p.n_sites;
        const uint32_t lc = st->mps_chunk;
        for (uint32_t ch = 0u; ch < st->mps_nchunks; ch++) {
            uint32_t s0 = ch * lc;
            uint32_t n = (s0 + lc <= L) ? lc : (L - s0);
            memcpy(dst + s0, st->mps_out_bufs[ch].contents, (size_t)n * 4u);
        }
        return BM_OK;
    }
}

// ---------------------------------------------------------------------------
// Case 1 Baseline: Zero-Malloc 10-Core GCD (+ vForce) 4-State DNA Pruning
// ---------------------------------------------------------------------------

static void base_fels_dna_gcd(const pvs_state *st, int use_vforce)
{
    const uint32_t N = st->fels_p.n_taxa;
    const uint32_t n_int = N - 1u;
    const uint32_t n_nodes = 2u * N - 1u;
    const uint32_t L = st->fels_p.n_sites;
    const uint32_t C = st->fels_p.n_rates;
    const bm_phylo_postorder_op *ops =
        (const bm_phylo_postorder_op *)st->b_in0.contents;
    const uint8_t *tips = (const uint8_t *)st->b_in1.contents;
    const float *P_all = (const float *)st->b_in3.contents;
    const float *pi = (const float *)st->b_in4.contents;
    const float *rw = (const float *)st->b_in5.contents;
    float *out = (float *)st->b_out0.contents;

    // Pre-allocated per-thread scratch:
    // clv[10][n_nodes * 4] + lsc[10][n_nodes] + vforce[10][256]
    const size_t per_t_clv = (size_t)n_nodes * 4u;
    const size_t per_t_lsc = (size_t)n_nodes;
    const size_t per_t_vf = 256u;
    const size_t per_t_floats = per_t_clv + per_t_lsc + per_t_vf;
    float *ws = (float *)st->base_ws;

    dispatch_queue_t dq =
        dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0);
    const uint32_t T = PVS_CPU_THREADS;
    dispatch_apply(T, dq, ^(size_t tid) {
        uint32_t s0 = (uint32_t)(((uint64_t)L * tid) / T);
        uint32_t s1 = (uint32_t)(((uint64_t)L * (tid + 1u)) / T);
        float *clv = ws + tid * per_t_floats;
        float *lsc = clv + per_t_clv;
        float *vf_buf = lsc + per_t_lsc;
        const uint32_t root = ops[n_int - 1u].parent;

        for (uint32_t s = s0; s < s1; s++) {
            float cat_ll[BM_PHYLO_MAX_RATES];
            float cat_arg[BM_PHYLO_MAX_RATES];
            float max_ll = -FLT_MAX;
            for (uint32_t c = 0u; c < C; c++) {
                for (uint32_t tip = 0u; tip < N; tip++) {
                    uint8_t tv = tips[(size_t)tip * L + s];
                    float *v = clv + (size_t)tip * 4u;
                    v[0] = (tv & 1u) ? 1.0f : 0.0f;
                    v[1] = (tv & 2u) ? 1.0f : 0.0f;
                    v[2] = (tv & 4u) ? 1.0f : 0.0f;
                    v[3] = (tv & 8u) ? 1.0f : 0.0f;
                    lsc[tip] = 0.0f;
                }
                for (uint32_t k = 0u; k < n_int; k++) {
                    const bm_phylo_postorder_op op = ops[k];
                    const float *PL = P_all + ((size_t)op.left_edge * C + c) * 16u;
                    const float *PR = P_all + ((size_t)op.right_edge * C + c) * 16u;
                    const float *vL = clv + (size_t)op.left * 4u;
                    const float *vR = clv + (size_t)op.right * 4u;
                    float *vp = clv + (size_t)op.parent * 4u;
                    float mx = 0.0f;
                    for (uint32_t i = 0u; i < 4u; i++) {
                        float a = PL[i * 4u + 0u] * vL[0] + PL[i * 4u + 1u] * vL[1] +
                                  PL[i * 4u + 2u] * vL[2] + PL[i * 4u + 3u] * vL[3];
                        float b = PR[i * 4u + 0u] * vR[0] + PR[i * 4u + 1u] * vR[1] +
                                  PR[i * 4u + 2u] * vR[2] + PR[i * 4u + 3u] * vR[3];
                        float pr = a * b;
                        vp[i] = pr;
                        if (pr > mx) mx = pr;
                    }
                    if (mx > 0.0f) {
                        float inv = 1.0f / mx;
                        vp[0] *= inv; vp[1] *= inv; vp[2] *= inv; vp[3] *= inv;
                        lsc[op.parent] = lsc[op.left] + lsc[op.right] + logf(mx);
                    } else {
                        lsc[op.parent] = -INFINITY;
                    }
                }
                const float *vr = clv + (size_t)root * 4u;
                float dot = pi[0] * vr[0] + pi[1] * vr[1] +
                            pi[2] * vr[2] + pi[3] * vr[3];
                cat_arg[c] = rw[c] * (dot > 1e-30f ? dot : 1e-30f);
                cat_ll[c] = lsc[root];
            }
            if (use_vforce) {
                int nc = (int)C;
                vvlogf(vf_buf, cat_arg, &nc);
                for (uint32_t c = 0u; c < C; c++) {
                    cat_ll[c] += vf_buf[c];
                    if (cat_ll[c] > max_ll) max_ll = cat_ll[c];
                }
                for (uint32_t c = 0u; c < C; c++) vf_buf[c] = cat_ll[c] - max_ll;
                vvexpf(vf_buf + 16u, vf_buf, &nc);
                float mix = 0.0f;
                for (uint32_t c = 0u; c < C; c++) mix += vf_buf[16u + c];
                out[s] = max_ll + logf(mix);
            } else {
                for (uint32_t c = 0u; c < C; c++) {
                    cat_ll[c] += logf(cat_arg[c]);
                    if (cat_ll[c] > max_ll) max_ll = cat_ll[c];
                }
                float mix = 0.0f;
                for (uint32_t c = 0u; c < C; c++) mix += expf(cat_ll[c] - max_ll);
                out[s] = max_ll + logf(mix);
            }
        }
    });
}

// ---------------------------------------------------------------------------
// Case 2 Baseline: Accelerate cblas_sgemm + 10-Core GCD AND Pure 10-Core GCD
// ---------------------------------------------------------------------------

#define PVS_AA_TILE 64u

static void base_fels_aa_gcd(const pvs_state *st, int use_cblas)
{
    const uint32_t N = st->fels_p.n_taxa;
    const uint32_t n_int = N - 1u;
    const uint32_t n_nodes = 2u * N - 1u;
    const uint32_t L = st->fels_p.n_sites;
    const uint32_t C = st->fels_p.n_rates;
    const bm_phylo_postorder_op *ops =
        (const bm_phylo_postorder_op *)st->b_in0.contents;
    const uint8_t *tips = (const uint8_t *)st->b_in1.contents;
    const float *P_all = (const float *)st->b_in3.contents;
    const float *pi = (const float *)st->b_in4.contents;
    const float *rw = (const float *)st->b_in5.contents;
    float *out = (float *)st->b_out0.contents;

    // Pre-allocated per-thread scratch:
    // clv[n_nodes * TILE * 20] + pL[TILE * 20] + pR[TILE * 20] + lsc[n_nodes * TILE]
    const size_t tile_clv = (size_t)PVS_AA_TILE * 20u;
    const size_t per_t_floats =
        (size_t)n_nodes * tile_clv + 2u * tile_clv + (size_t)n_nodes * PVS_AA_TILE;
    float *ws = (float *)st->base_ws;
    const uint32_t root = ops[n_int - 1u].parent;

    dispatch_queue_t dq =
        dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0);
    const uint32_t T = PVS_CPU_THREADS;
    dispatch_apply(T, dq, ^(size_t tid) {
        uint32_t s0 = (uint32_t)(((uint64_t)L * tid) / T);
        uint32_t s1 = (uint32_t)(((uint64_t)L * (tid + 1u)) / T);
        float *clv = ws + tid * per_t_floats;
        float *pL = clv + (size_t)n_nodes * tile_clv;
        float *pR = pL + tile_clv;
        float *lsc = pR + tile_clv;

        for (uint32_t sb = s0; sb < s1; sb += PVS_AA_TILE) {
            uint32_t rem = s1 - sb;
            if (rem > PVS_AA_TILE) rem = PVS_AA_TILE;
            float cat_ll[BM_PHYLO_MAX_RATES][PVS_AA_TILE];
            float max_ll[PVS_AA_TILE];
            for (uint32_t j = 0u; j < rem; j++) max_ll[j] = -FLT_MAX;

            for (uint32_t c = 0u; c < C; c++) {
                // Fill tip CLV tiles [rem, 20]
                for (uint32_t tip = 0u; tip < N; tip++) {
                    float *dst = clv + (size_t)tip * tile_clv;
                    const uint8_t *trow = tips + (size_t)tip * L + sb;
                    memset(dst, 0, (size_t)rem * 20u * sizeof(float));
                    for (uint32_t j = 0u; j < rem; j++) {
                        uint8_t tv = trow[j];
                        if (tv < 20u) {
                            dst[(size_t)j * 20u + tv] = 1.0f;
                        } else {
                            for (uint32_t a = 0u; a < 20u; a++) {
                                dst[(size_t)j * 20u + a] = 1.0f;
                            }
                        }
                        lsc[(size_t)tip * PVS_AA_TILE + j] = 0.0f;
                    }
                }
                for (uint32_t k = 0u; k < n_int; k++) {
                    const bm_phylo_postorder_op op = ops[k];
                    const float *PL = P_all + ((size_t)op.left_edge * C + c) * 400u;
                    const float *PR = P_all + ((size_t)op.right_edge * C + c) * 400u;
                    const float *cL = clv + (size_t)op.left * tile_clv;
                    const float *cR = clv + (size_t)op.right * tile_clv;
                    if (use_cblas) {
                        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans,
                                    (int)rem, 20, 20, 1.0f, cL, 20, PL, 20,
                                    0.0f, pL, 20);
                        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans,
                                    (int)rem, 20, 20, 1.0f, cR, 20, PR, 20,
                                    0.0f, pR, 20);
                    } else {
                        for (uint32_t j = 0u; j < rem; j++) {
                            const float *vL = cL + (size_t)j * 20u;
                            const float *vR = cR + (size_t)j * 20u;
                            float *oL = pL + (size_t)j * 20u;
                            float *oR = pR + (size_t)j * 20u;
                            for (uint32_t a = 0u; a < 20u; a++) {
                                const float *PLa = PL + a * 20u;
                                const float *PRa = PR + a * 20u;
                                float sL = 0.0f, sR = 0.0f;
                                for (uint32_t b = 0u; b < 20u; b++) {
                                    sL += PLa[b] * vL[b];
                                    sR += PRa[b] * vR[b];
                                }
                                oL[a] = sL; oR[a] = sR;
                            }
                        }
                    }
                    float *vp_base = clv + (size_t)op.parent * tile_clv;
                    const float *lL = lsc + (size_t)op.left * PVS_AA_TILE;
                    const float *lR = lsc + (size_t)op.right * PVS_AA_TILE;
                    float *lP = lsc + (size_t)op.parent * PVS_AA_TILE;
                    for (uint32_t j = 0u; j < rem; j++) {
                        float *vp = vp_base + (size_t)j * 20u;
                        const float *oL = pL + (size_t)j * 20u;
                        const float *oR = pR + (size_t)j * 20u;
                        float mx = 0.0f;
                        for (uint32_t a = 0u; a < 20u; a++) {
                            float v = oL[a] * oR[a];
                            vp[a] = v;
                            if (v > mx) mx = v;
                        }
                        if (mx > 0.0f) {
                            float inv = 1.0f / mx;
                            for (uint32_t a = 0u; a < 20u; a++) vp[a] *= inv;
                            lP[j] = lL[j] + lR[j] + logf(mx);
                        } else {
                            lP[j] = -INFINITY;
                        }
                    }
                }
                const float *r_base = clv + (size_t)root * tile_clv;
                const float *l_root = lsc + (size_t)root * PVS_AA_TILE;
                for (uint32_t j = 0u; j < rem; j++) {
                    const float *vr = r_base + (size_t)j * 20u;
                    float dot = 0.0f;
                    for (uint32_t a = 0u; a < 20u; a++) dot += pi[a] * vr[a];
                    float ll = l_root[j] + logf(rw[c] * (dot > 1e-30f ? dot : 1e-30f));
                    cat_ll[c][j] = ll;
                    if (ll > max_ll[j]) max_ll[j] = ll;
                }
            }
            for (uint32_t j = 0u; j < rem; j++) {
                float mix = 0.0f;
                for (uint32_t c = 0u; c < C; c++) {
                    mix += expf(cat_ll[c][j] - max_ll[j]);
                }
                out[sb + j] = max_ll[j] + logf(mix);
            }
        }
    });
}

// ---------------------------------------------------------------------------
// Case 3 Baseline: Zero-Malloc 10-Core GCD Parallel NNI & Branch Derivatives
// ---------------------------------------------------------------------------

static int pvs_build_nni_topo(const bm_phylo_postorder_op *ops, uint32_t N,
                              pvs_nni_topo *t)
{
    memset(t, 0, sizeof *t);
    const uint32_t n_int = N - 1u, n_nodes = 2u * N - 1u, n_inner = N - 3u;
    t->n_taxa = N; t->n_int = n_int; t->n_nodes = n_nodes; t->n_inner = n_inner;
    t->parent = (uint32_t *)malloc(n_nodes * 4u);
    t->sibling = (uint32_t *)malloc(n_nodes * 4u);
    t->left = (uint32_t *)malloc(n_nodes * 4u);
    t->right = (uint32_t *)malloc(n_nodes * 4u);
    t->edge_up = (uint32_t *)malloc(n_nodes * 4u);
    t->edge_l = (uint32_t *)malloc(n_nodes * 4u);
    t->edge_r = (uint32_t *)malloc(n_nodes * 4u);
    t->nni_edges = (bm_phylo_nni_edge *)malloc(
        (size_t)(n_inner > 0u ? n_inner : 1u) * sizeof(bm_phylo_nni_edge));
    if (!t->parent || !t->sibling || !t->left || !t->right || !t->edge_up ||
        !t->edge_l || !t->edge_r || !t->nni_edges) {
        pvs_nni_topo_free(t);
        return 0;
    }
    for (uint32_t i = 0u; i < n_nodes; i++) {
        t->parent[i] = t->sibling[i] = t->left[i] = t->right[i] =
            t->edge_up[i] = t->edge_l[i] = t->edge_r[i] = UINT32_MAX;
    }
    for (uint32_t k = 0u; k < n_int; k++) {
        bm_phylo_postorder_op op = ops[k];
        t->parent[op.left] = op.parent; t->parent[op.right] = op.parent;
        t->sibling[op.left] = op.right; t->sibling[op.right] = op.left;
        t->left[op.parent] = op.left;   t->right[op.parent] = op.right;
        t->edge_up[op.left] = op.left_edge; t->edge_up[op.right] = op.right_edge;
        t->edge_l[op.parent] = op.left_edge; t->edge_r[op.parent] = op.right_edge;
    }
    t->root = ops[n_int - 1u].parent;
    uint32_t rL = t->left[t->root], rR = t->right[t->root];
    t->root_edge_l = t->edge_l[t->root];
    t->root_edge_r = t->edge_r[t->root];
    t->has_root_inner = (rL >= N && rR >= N) ? 1 : 0;
    uint32_t idx = 0u;
    for (uint32_t k = 0u; k + 1u < n_int; k++) {
        uint32_t u = ops[k].parent, p = t->parent[u];
        if (p == t->root) continue;
        t->nni_edges[idx++] = (bm_phylo_nni_edge){
            u, p, t->left[u], t->right[u], t->sibling[u], t->parent[p],
            t->edge_up[u], UINT32_MAX};
    }
    if (t->has_root_inner) {
        t->nni_edges[idx++] = (bm_phylo_nni_edge){
            rL, rR, t->left[rL], t->right[rL], t->left[rR], t->right[rR],
            t->root_edge_l, t->root_edge_r};
    }
    return idx == n_inner;
}

static inline double pvs_bilin4(const float *pi, const float *u, const float *P,
                                const float *v)
{
    double sum = 0.0;
    for (uint32_t i = 0u; i < 4u; i++) {
        double row = (double)P[i * 4u + 0u] * v[0] +
                     (double)P[i * 4u + 1u] * v[1] +
                     (double)P[i * 4u + 2u] * v[2] +
                     (double)P[i * 4u + 3u] * v[3];
        sum += (double)pi[i] * (double)u[i] * row;
    }
    return sum;
}

static void base_nni_gcd(const pvs_state *st)
{
    const pvs_nni_topo *t = &st->nni_topo;
    const uint32_t N = t->n_taxa, E = st->nni_p.n_branches;
    const uint32_t n_nodes = t->n_nodes, n_int = t->n_int, n_inner = t->n_inner;
    const uint32_t L = st->nni_p.n_sites, C = st->nni_p.n_rates;
    const bm_phylo_postorder_op *ops =
        (const bm_phylo_postorder_op *)st->b_in0.contents;
    const uint8_t *tips = (const uint8_t *)st->b_in1.contents;
    const float *Q = (const float *)st->b_in3.contents;
    const float *pi = (const float *)st->b_in4.contents;
    const float *bl = (const float *)st->b_in5.contents;
    const float *rc = (const float *)st->b_in6.contents;
    const float *rw = (const float *)st->b_in7.contents;
    float *grad_out = (float *)st->b_out0.contents;
    float *hess_out = (float *)st->b_out1.contents;
    float *nni_out = (float *)st->b_out2.contents;
    float *opt_out = (float *)st->b_out3.contents;

    // Recompute P, dP, d2P from Q, pi, bl, rc inside timed call (matches ours!)
    bm_phylo_trans_params tp = {4u, E, C, 1u, 0u};
    (void)bm_cpu_phylo_trans_probs_f32(Q, pi, bl, rc, st->nni_p_all,
                                       st->nni_dp_all, st->nni_d2p_all, &tp,
                                       NULL);
    if (t->has_root_inner) {
        float rt = bl[t->root_edge_l] + bl[t->root_edge_r];
        bm_phylo_trans_params rtp = {4u, 1u, C, 1u, 0u};
        (void)bm_cpu_phylo_trans_probs_f32(
            Q, pi, &rt, rc, st->nni_p_all + (size_t)E * C * 16u, NULL, NULL,
            &rtp, NULL);
    }
    const float *P_all = st->nni_p_all;
    const float *dP_all = st->nni_dp_all;
    const float *d2P_all = st->nni_d2p_all;

    // Zero-malloc pre-allocated per-thread scratch:
    // [down 4*N*C][pdown 4*N*C][up 4*N*C][pup 4*N*C][dlog N*C][ulog N*C][plog N*C]
    // + partial double accumulators [10][2*E + 2*n_inner]
    const size_t clv_cnt = (size_t)n_nodes * C;
    const size_t per_t_f = clv_cnt * 19u;
    const size_t per_t_d = (size_t)(2u * E + 2u * n_inner);
    float *fws = (float *)st->base_ws;
    double *dws = (double *)(fws + (size_t)PVS_CPU_THREADS * per_t_f);

    dispatch_queue_t dq =
        dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0);
    const uint32_t T = PVS_CPU_THREADS;
    dispatch_apply(T, dq, ^(size_t tid) {
        uint32_t s0 = (uint32_t)(((uint64_t)L * tid) / T);
        uint32_t s1 = (uint32_t)(((uint64_t)L * (tid + 1u)) / T);
        float *down = fws + tid * per_t_f;
        float *pdown = down + clv_cnt * 4u;
        float *up = pdown + clv_cnt * 4u;
        float *pup = up + clv_cnt * 4u;
        float *dlsc = pup + clv_cnt * 4u;
        float *ulsc = dlsc + clv_cnt;
        float *plsc = ulsc + clv_cnt;
        double *g_acc = dws + tid * per_t_d;
        double *h_acc = g_acc + E;
        double *n_acc = h_acc + E;
        memset(g_acc, 0, per_t_d * sizeof(double));

        for (uint32_t s = s0; s < s1; s++) {
            // Postorder up-pass
            for (uint32_t c = 0u; c < C; c++) {
                for (uint32_t tip = 0u; tip < N; tip++) {
                    uint8_t tv = tips[(size_t)tip * L + s];
                    const float *P = P_all + ((size_t)t->edge_up[tip] * C + c) * 16u;
                    float *pd = pdown + ((size_t)tip * C + c) * 4u;
                    for (uint32_t i = 0u; i < 4u; i++) {
                        float acc = 0.0f;
                        for (uint32_t j = 0u; j < 4u; j++) {
                            if (tv & (1u << j)) acc += P[i * 4u + j];
                        }
                        pd[i] = acc;
                    }
                    dlsc[(size_t)tip * C + c] = 0.0f;
                }
                for (uint32_t k = 0u; k < n_int; k++) {
                    bm_phylo_postorder_op op = ops[k];
                    const float *pL = pdown + ((size_t)op.left * C + c) * 4u;
                    const float *pR = pdown + ((size_t)op.right * C + c) * 4u;
                    float *du = down + ((size_t)op.parent * C + c) * 4u;
                    float mx = 0.0f;
                    for (uint32_t i = 0u; i < 4u; i++) {
                        du[i] = pL[i] * pR[i];
                        if (du[i] > mx) mx = du[i];
                    }
                    if (mx > 0.0f) {
                        float inv = 1.0f / mx;
                        for (uint32_t i = 0u; i < 4u; i++) du[i] *= inv;
                        dlsc[(size_t)op.parent * C + c] =
                            dlsc[(size_t)op.left * C + c] +
                            dlsc[(size_t)op.right * C + c] + logf(mx);
                    } else {
                        dlsc[(size_t)op.parent * C + c] = -INFINITY;
                    }
                    if (op.parent != t->root) {
                        const float *P =
                            P_all + ((size_t)t->edge_up[op.parent] * C + c) * 16u;
                        float *pd = pdown + ((size_t)op.parent * C + c) * 4u;
                        for (uint32_t i = 0u; i < 4u; i++) {
                            pd[i] = P[i * 4u + 0u] * du[0] + P[i * 4u + 1u] * du[1] +
                                    P[i * 4u + 2u] * du[2] + P[i * 4u + 3u] * du[3];
                        }
                    }
                }
                // Preorder down-pass
                uint32_t rL = t->left[t->root], rR = t->right[t->root];
                memcpy(up + ((size_t)rL * C + c) * 4u,
                       pdown + ((size_t)rR * C + c) * 4u, 16u);
                ulsc[(size_t)rL * C + c] = dlsc[(size_t)rR * C + c];
                memcpy(up + ((size_t)rR * C + c) * 4u,
                       pdown + ((size_t)rL * C + c) * 4u, 16u);
                ulsc[(size_t)rR * C + c] = dlsc[(size_t)rL * C + c];
                for (int k = (int)n_int - 2; k >= 0; k--) {
                    uint32_t u = ops[k].parent;
                    const float *P = P_all + ((size_t)t->edge_up[u] * C + c) * 16u;
                    const float *uc = up + ((size_t)u * C + c) * 4u;
                    float *pu = pup + ((size_t)u * C + c) * 4u;
                    float pmx = 0.0f;
                    for (uint32_t i = 0u; i < 4u; i++) {
                        pu[i] = P[i * 4u + 0u] * uc[0] + P[i * 4u + 1u] * uc[1] +
                                P[i * 4u + 2u] * uc[2] + P[i * 4u + 3u] * uc[3];
                        if (pu[i] > pmx) pmx = pu[i];
                    }
                    float pe = ulsc[(size_t)u * C + c];
                    if (pmx > 0.0f) {
                        float inv = 1.0f / pmx;
                        for (uint32_t i = 0u; i < 4u; i++) pu[i] *= inv;
                        pe += logf(pmx);
                    } else pe = -INFINITY;
                    plsc[(size_t)u * C + c] = pe;
                    uint32_t cl = t->left[u], cr = t->right[u];
                    const float *pR = pdown + ((size_t)cr * C + c) * 4u;
                    const float *pL = pdown + ((size_t)cl * C + c) * 4u;
                    float *ul = up + ((size_t)cl * C + c) * 4u;
                    float *ur = up + ((size_t)cr * C + c) * 4u;
                    float ml = 0.0f, mr = 0.0f;
                    for (uint32_t i = 0u; i < 4u; i++) {
                        ul[i] = pu[i] * pR[i]; if (ul[i] > ml) ml = ul[i];
                        ur[i] = pu[i] * pL[i]; if (ur[i] > mr) mr = ur[i];
                    }
                    if (ml > 0.0f) {
                        float inv = 1.0f / ml;
                        for (uint32_t i = 0u; i < 4u; i++) ul[i] *= inv;
                        ulsc[(size_t)cl * C + c] = pe + dlsc[(size_t)cr * C + c] + logf(ml);
                    } else ulsc[(size_t)cl * C + c] = -INFINITY;
                    if (mr > 0.0f) {
                        float inv = 1.0f / mr;
                        for (uint32_t i = 0u; i < 4u; i++) ur[i] *= inv;
                        ulsc[(size_t)cr * C + c] = pe + dlsc[(size_t)cl * C + c] + logf(mr);
                    } else ulsc[(size_t)cr * C + c] = -INFINITY;
                }
            }
            // Branch derivatives
            for (uint32_t v = 0u; v < n_nodes; v++) {
                if (v == t->root) continue;
                uint32_t ev = t->edge_up[v];
                float tind[4];
                if (v < N) {
                    uint8_t tv = tips[(size_t)v * L + s];
                    for (uint32_t i = 0u; i < 4u; i++) tind[i] = (tv & (1u << i)) ? 1.0f : 0.0f;
                }
                double f0[BM_PHYLO_MAX_RATES], f1[BM_PHYLO_MAX_RATES],
                    f2[BM_PHYLO_MAX_RATES], ls[BM_PHYLO_MAX_RATES];
                double mls = -INFINITY;
                for (uint32_t c = 0u; c < C; c++) {
                    double ltot = (double)ulsc[(size_t)v * C + c] +
                                  (v < N ? 0.0 : (double)dlsc[(size_t)v * C + c]);
                    ls[c] = ltot;
                    if (!isfinite(ltot)) { f0[c] = f1[c] = f2[c] = 0.0; continue; }
                    if (ltot > mls) mls = ltot;
                    const float *uc = up + ((size_t)v * C + c) * 4u;
                    const float *dc = v < N ? tind : (down + ((size_t)v * C + c) * 4u);
                    const float *P = P_all + ((size_t)ev * C + c) * 16u;
                    const float *dP = dP_all + ((size_t)ev * C + c) * 16u;
                    const float *d2P = d2P_all + ((size_t)ev * C + c) * 16u;
                    f0[c] = (double)rw[c] * pvs_bilin4(pi, uc, P, dc);
                    f1[c] = (double)rw[c] * pvs_bilin4(pi, uc, dP, dc);
                    f2[c] = (double)rw[c] * pvs_bilin4(pi, uc, d2P, dc);
                }
                if (isfinite(mls)) {
                    double L0 = 0.0, L1 = 0.0, L2 = 0.0;
                    for (uint32_t c = 0u; c < C; c++) {
                        if (isfinite(ls[c])) {
                            double w = exp(ls[c] - mls);
                            L0 += f0[c] * w; L1 += f1[c] * w; L2 += f2[c] * w;
                        }
                    }
                    if (L0 > 0.0) {
                        double r1 = L1 / L0;
                        g_acc[ev] += r1;
                        h_acc[ev] += L2 / L0 - r1 * r1;
                    }
                }
            }
            // All 2*(N-3) NNI alternative topology scores
            for (uint32_t idx = 0u; idx < n_inner; idx++) {
                bm_phylo_nni_edge ne = t->nni_edges[idx];
                int is_re = (ne.edge_id2 != UINT32_MAX);
                uint32_t pslot = is_re ? E : ne.edge_id;
                double m0[BM_PHYLO_MAX_RATES], m1[BM_PHYLO_MAX_RATES],
                    m2[BM_PHYLO_MAX_RATES], ls[BM_PHYLO_MAX_RATES];
                double mls = -INFINITY;
                for (uint32_t c = 0u; c < C; c++) {
                    const float *pA = pdown + ((size_t)ne.child_a * C + c) * 4u;
                    const float *pB = pdown + ((size_t)ne.child_b * C + c) * 4u;
                    const float *pC = pdown + ((size_t)ne.child_c * C + c) * 4u;
                    const float *pD = is_re ? (pdown + ((size_t)ne.child_d * C + c) * 4u)
                                            : (pup + ((size_t)ne.node_v * C + c) * 4u);
                    double ltot = (double)dlsc[(size_t)ne.child_a * C + c] +
                                  (double)dlsc[(size_t)ne.child_b * C + c] +
                                  (double)dlsc[(size_t)ne.child_c * C + c] +
                                  (double)(is_re ? dlsc[(size_t)ne.child_d * C + c]
                                                 : plsc[(size_t)ne.node_v * C + c]);
                    ls[c] = ltot;
                    if (!isfinite(ltot)) { m0[c] = m1[c] = m2[c] = 0.0; continue; }
                    if (ltot > mls) mls = ltot;
                    const float *P = P_all + ((size_t)pslot * C + c) * 16u;
                    float ab[4], cd[4];
                    for (uint32_t i = 0u; i < 4u; i++) { ab[i] = pA[i] * pB[i]; cd[i] = pC[i] * pD[i]; }
                    m0[c] = (double)rw[c] * pvs_bilin4(pi, ab, P, cd);
                    for (uint32_t i = 0u; i < 4u; i++) { ab[i] = pA[i] * pC[i]; cd[i] = pB[i] * pD[i]; }
                    m1[c] = (double)rw[c] * pvs_bilin4(pi, ab, P, cd);
                    for (uint32_t i = 0u; i < 4u; i++) { ab[i] = pA[i] * pD[i]; cd[i] = pC[i] * pB[i]; }
                    m2[c] = (double)rw[c] * pvs_bilin4(pi, ab, P, cd);
                }
                if (isfinite(mls)) {
                    double L0 = 0.0, L1 = 0.0, L2 = 0.0;
                    for (uint32_t c = 0u; c < C; c++) {
                        if (isfinite(ls[c])) {
                            double w = exp(ls[c] - mls);
                            L0 += m0[c] * w; L1 += m1[c] * w; L2 += m2[c] * w;
                        }
                    }
                    if (L0 > 0.0 && L1 > 0.0) n_acc[2u * idx + 0u] += log(L1 / L0);
                    if (L0 > 0.0 && L2 > 0.0) n_acc[2u * idx + 1u] += log(L2 / L0);
                }
            }
        }
    });

    const float tmin = st->nni_p.min_branch_len > 0.0f ? st->nni_p.min_branch_len : 1e-6f;
    const float tmax = st->nni_p.max_branch_len > 0.0f ? st->nni_p.max_branch_len : 10.0f;
    for (uint32_t b = 0u; b < E; b++) {
        double gs = 0.0, hs = 0.0;
        for (uint32_t tid = 0u; tid < T; tid++) {
            gs += dws[tid * per_t_d + b];
            hs += dws[tid * per_t_d + E + b];
        }
        grad_out[b] = (float)gs;
        hess_out[b] = (float)hs;
        double raw = 0.0;
        if (isfinite(gs) && isfinite(hs) && fabs(gs) > 1e-12) {
            if (hs < -1e-6) {
                raw = -gs / hs;
                double cap = fmax(2.0 * (double)bl[b], 0.5);
                if (raw > cap) raw = cap;
                if (raw < -cap) raw = -cap;
            } else {
                double step_sz = fmax(0.25 * (double)bl[b], 1e-3);
                raw = gs > 0.0 ? step_sz : -step_sz;
            }
        }
        double nt = (double)bl[b] + raw;
        if (nt < tmin) nt = tmin;
        if (nt > tmax) nt = tmax;
        opt_out[b] = (float)nt;
    }
    for (uint32_t m = 0u; m < 2u * n_inner; m++) {
        double ns = 0.0;
        for (uint32_t tid = 0u; tid < T; tid++) {
            ns += dws[tid * per_t_d + 2u * E + m];
        }
        nni_out[m] = (float)ns;
    }
}

// ---------------------------------------------------------------------------
// Case 4 Baseline: Zero-Malloc 10-Core GCD SWAR/Popcount (+ vForce) K2P Dist
// ---------------------------------------------------------------------------

static void base_dist_gcd(const pvs_state *st, int use_vforce)
{
    const uint32_t N = st->dist_p.n_taxa;
    const uint32_t L = st->dist_p.n_sites;
    const uint32_t nw = (L + 31u) / 32u;
    const uint32_t rem_bits = L & 31u;
    const uint32_t tail_mask = rem_bits == 0u ? 0xFFFFFFFFu : ((1u << rem_bits) - 1u);
    const float max_dist = st->dist_p.max_dist > 0.0f ? st->dist_p.max_dist : 10.0f;
    const uint32_t *planar = (const uint32_t *)st->b_in0.contents;
    float *out = (float *)st->b_out0.contents;
    const size_t stride = (size_t)3u * nw;

    // Pre-allocated vForce buffers: [T][4 * N]
    float *vws = (float *)st->base_ws;
    dispatch_queue_t dq =
        dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0);
    const uint32_t T = PVS_CPU_THREADS;
    // Block-cyclic row assignment balances upper-triangle work across 10 cores!
    dispatch_apply(T, dq, ^(size_t tid) {
        float *a_arr = vws + tid * (size_t)(4u * N);
        float *b_arr = a_arr + N;
        float *la_arr = b_arr + N;
        float *lb_arr = la_arr + N;
        for (uint32_t i = (uint32_t)tid; i < N; i += T) {
            const uint32_t *hi_i = planar + (size_t)i * stride;
            const uint32_t *lo_i = hi_i + nw;
            const uint32_t *va_i = lo_i + nw;
            out[(size_t)i * N + i] = 0.0f;
            const uint32_t pairs = N - 1u - i;
            if (pairs == 0u) continue;
            for (uint32_t idx = 0u; idx < pairs; idx++) {
                uint32_t j = i + 1u + idx;
                const uint32_t *hi_j = planar + (size_t)j * stride;
                const uint32_t *lo_j = hi_j + nw;
                const uint32_t *va_j = lo_j + nw;
                uint32_t cv = 0u, cts = 0u, ctv = 0u;
                uint32_t full = nw - 1u;
                uint32_t w = 0u;
                for (; w + 2u <= full; w += 2u) {
                    uint64_t hiA, loA, vaA, hiB, loB, vaB;
                    memcpy(&hiA, hi_i + w, 8u); memcpy(&loA, lo_i + w, 8u); memcpy(&vaA, va_i + w, 8u);
                    memcpy(&hiB, hi_j + w, 8u); memcpy(&loB, lo_j + w, 8u); memcpy(&vaB, va_j + w, 8u);
                    uint64_t v = vaA & vaB;
                    uint64_t tv = (hiA ^ hiB) & v;
                    uint64_t ts = (loA ^ loB) & (v & ~tv);
                    cv += (uint32_t)__builtin_popcountll(v);
                    ctv += (uint32_t)__builtin_popcountll(tv);
                    cts += (uint32_t)__builtin_popcountll(ts);
                }
                for (; w < full; w++) {
                    uint32_t v = va_i[w] & va_j[w];
                    uint32_t tv = (hi_i[w] ^ hi_j[w]) & v;
                    uint32_t ts = (lo_i[w] ^ lo_j[w]) & (v & ~tv);
                    cv += (uint32_t)__builtin_popcount(v);
                    ctv += (uint32_t)__builtin_popcount(tv);
                    cts += (uint32_t)__builtin_popcount(ts);
                }
                {
                    uint32_t v = (va_i[full] & va_j[full]) & tail_mask;
                    uint32_t tv = (hi_i[full] ^ hi_j[full]) & v;
                    uint32_t ts = (lo_i[full] ^ lo_j[full]) & (v & ~tv);
                    cv += (uint32_t)__builtin_popcount(v);
                    ctv += (uint32_t)__builtin_popcount(tv);
                    cts += (uint32_t)__builtin_popcount(ts);
                }
                if (use_vforce) {
                    if (cv == 0u) { a_arr[idx] = -1.0f; b_arr[idx] = -1.0f; }
                    else {
                        int64_t na = (int64_t)cv - 2ll * (int64_t)cts - (int64_t)ctv;
                        int64_t nb = (int64_t)cv - 2ll * (int64_t)ctv;
                        a_arr[idx] = (na > 0ll) ? ((float)na / (float)cv) : -1.0f;
                        b_arr[idx] = (nb > 0ll) ? ((float)nb / (float)cv) : -1.0f;
                    }
                } else {
                    float d = max_dist;
                    if (cv > 0u) {
                        int64_t na = (int64_t)cv - 2ll * (int64_t)cts - (int64_t)ctv;
                        int64_t nb = (int64_t)cv - 2ll * (int64_t)ctv;
                        if (na > 0ll && nb > 0ll) {
                            double a = (double)na / (double)cv;
                            double b = (double)nb / (double)cv;
                            if (a > 1e-7 && b > 1e-7) {
                                double dd = -0.5 * log(a) - 0.25 * log(b);
                                if (isfinite(dd) && dd < (double)max_dist) {
                                    d = dd < 0.0 ? 0.0f : (float)dd;
                                }
                            }
                        }
                    }
                    out[(size_t)i * N + j] = d;
                    out[(size_t)j * N + i] = d;
                }
            }
            if (use_vforce) {
                int np = (int)pairs;
                // Clamp non-positive arguments to 1.0f before vvlogf, track mask via a_arr/b_arr
                for (uint32_t idx = 0u; idx < pairs; idx++) {
                    la_arr[idx] = a_arr[idx] > 1e-7f ? a_arr[idx] : 1.0f;
                    lb_arr[idx] = b_arr[idx] > 1e-7f ? b_arr[idx] : 1.0f;
                }
                vvlogf(la_arr, la_arr, &np);
                vvlogf(lb_arr, lb_arr, &np);
                for (uint32_t idx = 0u; idx < pairs; idx++) {
                    uint32_t j = i + 1u + idx;
                    float d = max_dist;
                    if (a_arr[idx] > 1e-7f && b_arr[idx] > 1e-7f) {
                        float dd = -0.5f * la_arr[idx] - 0.25f * lb_arr[idx];
                        if (isfinite(dd) && dd < max_dist) d = dd < 0.0f ? 0.0f : dd;
                    }
                    out[(size_t)i * N + j] = d;
                    out[(size_t)j * N + i] = d;
                }
            }
        }
    });
}

// ---------------------------------------------------------------------------
// Case 5 Baseline: Zero-Malloc 10-Core GCD Exact Saitou-Nei Neighbor-Joining
// ---------------------------------------------------------------------------

typedef struct pvs_nj_cand {
    float val;
    uint32_t i, j, ca, cb;
} pvs_nj_cand;

static inline int pvs_nj_better(pvs_nj_cand a, pvs_nj_cand b)
{
    if (a.val < b.val) return 1;
    if (a.val > b.val) return 0;
    if (a.ca < b.ca) return 1;
    if (a.ca > b.ca) return 0;
    return a.cb < b.cb;
}

static void base_nj_gcd(const pvs_state *st, int threads)
{
    const uint32_t N = st->nj_p.n_taxa;
    const float *dist_in = (const float *)st->b_in0.contents;
    bm_phylo_nj_merge *merges = (bm_phylo_nj_merge *)st->b_out0.contents;

    // Pre-allocated zero-malloc scratch: D[N*N] + r[N] + tmp[N] + cid[N]
    float *D = (float *)st->base_ws;
    float *r = D + (size_t)N * N;
    float *tmp = r + N;
    uint32_t *cid = (uint32_t *)(tmp + N);

    for (uint32_t i = 0u; i < N; i++) {
        cid[i] = i;
        double rs = 0.0;
        for (uint32_t j = 0u; j < N; j++) {
            float v = (i == j) ? 0.0f
                               : 0.5f * (dist_in[(size_t)i * N + j] +
                                         dist_in[(size_t)j * N + i]);
            D[(size_t)i * N + j] = v;
            rs += (double)v;
        }
        r[i] = (float)rs;
    }

    dispatch_queue_t dq =
        dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0);
    pvs_nj_cand tbest[PVS_CPU_THREADS];
    uint32_t n = N, step = 0u;
    while (n >= 3u) {
        if (step > 0u && (step & 63u) == 0u) {
            for (uint32_t i = 0u; i < n; i++) {
                double rs = 0.0;
                const float *Di = D + (size_t)i * N;
                for (uint32_t j = 0u; j < n; j++) rs += (double)Di[j];
                r[i] = (float)rs;
            }
        }
        pvs_nj_cand best = {INFINITY, UINT32_MAX, UINT32_MAX, UINT32_MAX, UINT32_MAX};
        if (n == 3u) {
            const uint32_t ps[3][2] = {{0u, 1u}, {0u, 2u}, {1u, 2u}};
            for (int k = 0; k < 3; k++) {
                uint32_t a = ps[k][0], b = ps[k][1];
                pvs_nj_cand cur = {0.0f, a, b, cid[a] < cid[b] ? cid[a] : cid[b],
                                   cid[a] < cid[b] ? cid[b] : cid[a]};
                if (pvs_nj_better(cur, best)) best = cur;
            }
        } else if (n == 4u) {
            const uint32_t qp[6][4] = {{0u,1u,2u,3u},{2u,3u,0u,1u},{0u,2u,1u,3u},
                                       {1u,3u,0u,2u},{0u,3u,1u,2u},{1u,2u,0u,3u}};
            for (int k = 0; k < 6; k++) {
                uint32_t a = qp[k][0], b = qp[k][1], c = qp[k][2], d = qp[k][3];
                float sc = D[(size_t)a * N + b] + D[(size_t)c * N + d];
                pvs_nj_cand cur = {sc, a, b, cid[a] < cid[b] ? cid[a] : cid[b],
                                   cid[a] < cid[b] ? cid[b] : cid[a]};
                if (pvs_nj_better(cur, best)) best = cur;
            }
        } else {
            const float fn2 = (float)(n - 2u);
            const uint32_t T = (threads > 1 && n >= 128u) ? PVS_CPU_THREADS : 1u;
            if (T == 1u) {
                for (uint32_t row = 1u; row < n; row++) {
                    const float *Dr = D + (size_t)row * N;
                    float rr = r[row];
                    uint32_t cr = cid[row];
                    for (uint32_t col = 0u; col < row; col++) {
                        float q = fn2 * Dr[col] - rr - r[col];
                        if (q <= best.val) {
                            uint32_t cc = cid[col];
                            pvs_nj_cand cur = {q, col, row, cc < cr ? cc : cr, cc < cr ? cr : cc};
                            if (pvs_nj_better(cur, best)) best = cur;
                        }
                    }
                }
            } else {
                pvs_nj_cand *tb = tbest;
                uint32_t half = n >> 1;
                dispatch_apply(T, dq, ^(size_t tid) {
                    pvs_nj_cand lb = {INFINITY, UINT32_MAX, UINT32_MAX, UINT32_MAX, UINT32_MAX};
                    for (uint32_t pi = (uint32_t)tid; pi < half; pi += T) {
                        uint32_t rows[2] = {pi, n - 1u - pi};
                        for (int ri = 0; ri < 2; ri++) {
                            uint32_t row = rows[ri];
                            if (row == 0u) continue;
                            const float *Dr = D + (size_t)row * N;
                            float rr = r[row];
                            uint32_t cr = cid[row];
                            for (uint32_t col = 0u; col < row; col++) {
                                float q = fn2 * Dr[col] - rr - r[col];
                                if (q <= lb.val) {
                                    uint32_t cc = cid[col];
                                    pvs_nj_cand cur = {q, col, row, cc < cr ? cc : cr, cc < cr ? cr : cc};
                                    if (pvs_nj_better(cur, lb)) lb = cur;
                                }
                            }
                        }
                    }
                    if ((n & 1u) != 0u && tid == 0u) {
                        uint32_t row = half;
                        const float *Dr = D + (size_t)row * N;
                        float rr = r[row];
                        uint32_t cr = cid[row];
                        for (uint32_t col = 0u; col < row; col++) {
                            float q = fn2 * Dr[col] - rr - r[col];
                            if (q <= lb.val) {
                                uint32_t cc = cid[col];
                                pvs_nj_cand cur = {q, col, row, cc < cr ? cc : cr, cc < cr ? cr : cc};
                                if (pvs_nj_better(cur, lb)) lb = cur;
                            }
                        }
                    }
                    tb[tid] = lb;
                });
                for (uint32_t ti = 0u; ti < T; ti++) {
                    if (pvs_nj_better(tbest[ti], best)) best = tbest[ti];
                }
            }
        }

        uint32_t lo = best.i < best.j ? best.i : best.j;
        uint32_t hi = best.i < best.j ? best.j : best.i;
        float dij = D[(size_t)lo * N + hi];
        float delta = (r[lo] - r[hi]) / (float)(n - 2u);
        float l_lo = 0.5f * (dij + delta);
        float l_hi = dij - l_lo;
        uint32_t new_id = N + step;
        bm_phylo_nj_merge m;
        m.parent = new_id;
        if (cid[lo] < cid[hi]) {
            m.left = cid[lo]; m.right = cid[hi]; m.left_len = l_lo; m.right_len = l_hi;
        } else {
            m.left = cid[hi]; m.right = cid[lo]; m.left_len = l_hi; m.right_len = l_lo;
        }
        m.height = dij;
        merges[step] = m;

        const float *Dlo = D + (size_t)lo * N;
        const float *Dhi = D + (size_t)hi * N;
        double r_new = 0.0;
        for (uint32_t k = 0u; k < n; k++) {
            if (k == lo || k == hi) { tmp[k] = 0.0f; continue; }
            float duk = 0.5f * (Dlo[k] + Dhi[k] - dij);
            r[k] = r[k] - Dlo[k] - Dhi[k] + duk;
            tmp[k] = duk;
            r_new += (double)duk;
        }
        uint32_t last = n - 1u;
        for (uint32_t k = 0u; k < n; k++) {
            D[(size_t)lo * N + k] = tmp[k];
            D[(size_t)k * N + lo] = tmp[k];
        }
        D[(size_t)lo * N + lo] = 0.0f;
        cid[lo] = new_id; r[lo] = (float)r_new;
        if (hi != last) {
            const float *Dlast = D + (size_t)last * N;
            memcpy(D + (size_t)hi * N, Dlast, (size_t)last * sizeof(float));
            D[(size_t)hi * N + hi] = 0.0f;
            for (uint32_t k = 0u; k < last; k++) {
                if (k != hi) D[(size_t)k * N + hi] = Dlast[k];
            }
            cid[hi] = cid[last]; r[hi] = r[last];
        }
        n--; step++;
    }
    float d01 = D[1];
    float l0 = 0.5f * d01, l1 = d01 - l0;
    bm_phylo_nj_merge m;
    m.parent = N + step;
    if (cid[0] < cid[1]) { m.left = cid[0]; m.right = cid[1]; m.left_len = l0; m.right_len = l1; }
    else { m.left = cid[1]; m.right = cid[0]; m.left_len = l1; m.right_len = l0; }
    m.height = d01;
    merges[step] = m;
}

// ---------------------------------------------------------------------------
// Case 6 Baseline: Zero-Malloc 10-Core GCD (+ vForce) Diploid Wright-Fisher
// ---------------------------------------------------------------------------

#pragma STDC FP_CONTRACT OFF
static inline void pvs_philox(uint32_t c0, uint32_t c1, uint32_t c2,
                              uint32_t c3, uint32_t k0, uint32_t k1,
                              uint32_t out[4])
{
    for (uint32_t s = 0u; s < 10u; s++) {
        uint64_t p0 = (uint64_t)0xD2511F53u * (uint64_t)c0;
        uint64_t p1 = (uint64_t)0xCD9E8D57u * (uint64_t)c2;
        uint32_t n0 = (uint32_t)(p1 >> 32) ^ c1 ^ k0;
        uint32_t n1 = (uint32_t)p1;
        uint32_t n2 = (uint32_t)(p0 >> 32) ^ c3 ^ k1;
        uint32_t n3 = (uint32_t)p0;
        c0 = n0; c1 = n1; c2 = n2; c3 = n3;
        k0 += 0x9E3779B9u; k1 += 0xBB67AE85u;
    }
    out[0] = c0; out[1] = c1; out[2] = c2; out[3] = c3;
}

static inline float pvs_wf_u01(uint32_t u)
{
    return ((float)(u >> 8) + 0.5f) * (1.0f / 16777216.0f);
}

static const float g_pvs_lg_tbl[16] = {
    0.0f, 0.0f, 0.693147181f, 1.791759469f, 3.178053830f, 4.787491743f,
    6.579251212f, 8.525161361f, 10.604602903f, 12.801827480f, 15.104412573f,
    17.502307846f, 19.987214496f, 22.552163853f, 25.191221183f, 27.899271384f};

static inline float pvs_wf_lg(uint32_t k)
{
    if (k < 16u) return g_pvs_lg_tbl[k];
    float x = (float)k, inv = 1.0f / x, inv2 = inv * inv;
    float corr = fmaf(-1.0f / 360.0f, inv2, 1.0f / 12.0f) * inv;
    return fmaf(x + 0.5f, logf(x), -x + 0.918938533f + corr);
}

static inline uint32_t pvs_wf_binom(uint32_t n, float p, uint32_t locus,
                                    uint32_t gen, uint32_t k0, uint32_t k1)
{
    if (p <= 0.0f) return 0u;
    if (p >= 1.0f) return n;
    int flip = p > 0.5f;
    float pp = flip ? (1.0f - p) : p;
    float nf = (float)n, mean = nf * pp;
    if (mean < 10.0f) {
        uint32_t r[4];
        pvs_philox(locus, gen, 0u, 0u, k0, k1, r);
        float u = pvs_wf_u01(r[0]), q = 1.0f - pp;
        float pk = expf(nf * log1pf(-pp));
        float ratio = pp / q, g = ratio * (float)(n + 1u);
        uint32_t k = 0u, kmax = n < 120u ? n : 120u;
        while (k < kmax && u > pk) {
            u -= pk; k++;
            pk *= (g / (float)k - ratio);
            if (!(pk > 0.0f)) break;
        }
        return flip ? (n - k) : k;
    }
    float q = 1.0f - pp, spq = sqrtf(mean * q);
    float b = fmaf(2.53f, spq, 1.15f);
    float a = fmaf(0.01f, pp, fmaf(0.0248f, b, -0.0873f));
    float c = mean + 0.5f;
    float v_r = 0.92f - 4.2f / b;
    float urvr = 0.86f * v_r;
    float alpha = (2.83f + 5.1f / b) * spq;
    float lpq = logf(pp / q);
    uint32_t m = (uint32_t)floorf((nf + 1.0f) * pp);
    if (m > n) m = n;
    float h = pvs_wf_lg(m) + pvs_wf_lg(n - m);
    for (uint32_t iter = 0u; iter < 128u; iter++) {
        uint32_t r[4];
        pvs_philox(locus, gen, 0u, iter, k0, k1, r);
        for (uint32_t pair = 0u; pair < 2u; pair++) {
            float v = pvs_wf_u01(r[pair * 2u]);
            if (v <= urvr) {
                float u = v / v_r - 0.43f;
                float kf = floorf(fmaf(2.0f * a / (0.5f - fabsf(u)) + b, u, c));
                if (kf < 0.0f) kf = 0.0f;
                if (kf > nf) kf = nf;
                uint32_t k = (uint32_t)kf;
                return flip ? (n - k) : k;
            }
            float u;
            if (v >= v_r) {
                u = pvs_wf_u01(r[pair * 2u + 1u]) - 0.5f;
            } else {
                u = v / v_r - 0.93f;
                u = (u < 0.0f ? -0.5f : 0.5f) - u;
                v = pvs_wf_u01(r[pair * 2u + 1u]) * v_r;
            }
            float us = 0.5f - fabsf(u);
            if (us < 0.013f && v > us) continue;
            float kf = floorf(fmaf(2.0f * a / us + b, u, c));
            if (kf < 0.0f || kf > nf) continue;
            uint32_t k = (uint32_t)kf;
            float v_scaled = (v * alpha) / (a / (us * us) + b);
            float rhs = h - pvs_wf_lg(k) - pvs_wf_lg(n - k) +
                        ((float)k - (float)m) * lpq;
            if (logf(v_scaled) <= rhs) return flip ? (n - k) : k;
        }
    }
    return flip ? (n - m) : m;
}
#pragma STDC FP_CONTRACT ON

static void base_wf_gcd(const pvs_state *st, int use_vforce)
{
    const uint32_t B = st->wf_p.n_loci;
    const uint32_t G = st->wf_p.n_gens;
    const uint32_t two_ne = 2u * st->wf_p.n_e;
    const uint32_t nb = st->wf_p.n_sfs_bins;
    const float w_aa = 1.0f + 2.0f * st->wf_p.sel_s;
    const float w_het = 1.0f + 2.0f * st->wf_p.dom_h * st->wf_p.sel_s;
    const float mu = st->wf_p.mut_u, mv = st->wf_p.mut_v;
    const uint32_t k0 = (uint32_t)(st->wf_p.seed & 0xFFFFFFFFull);
    const uint32_t k1 = (uint32_t)(st->wf_p.seed >> 32);
    const float *init = (const float *)st->b_in0.contents;
    float *final_out = (float *)st->b_out0.contents;
    float *het_out = (float *)st->b_out1.contents;
    uint32_t *sfs_out = (uint32_t *)st->b_out2.contents;

    // Pre-allocated per-thread scratch:
    // het_acc[T][G+1] (double) + sfs_acc[T][nb] (u32) + vforce[T][3*64] (float)
    double *het_p = (double *)st->base_ws;
    uint32_t *sfs_p = (uint32_t *)(het_p + (size_t)PVS_CPU_THREADS * (G + 1u));
    float *vf_p = (float *)(sfs_p + (size_t)PVS_CPU_THREADS * nb);

    dispatch_queue_t dq =
        dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0);
    const uint32_t T = PVS_CPU_THREADS;
    dispatch_apply(T, dq, ^(size_t tid) {
        uint32_t b0 = (uint32_t)(((uint64_t)B * tid) / T);
        uint32_t b1 = (uint32_t)(((uint64_t)B * (tid + 1u)) / T);
        double *ha = het_p + tid * (size_t)(G + 1u);
        uint32_t *sa = sfs_p + tid * (size_t)nb;
        float *vbuf = vf_p + tid * 192u;
        memset(ha, 0, (size_t)(G + 1u) * sizeof(double));
        memset(sa, 0, (size_t)nb * sizeof(uint32_t));
        if (use_vforce) {
            // Batched 64-locus vForce-assisted generation loop (vectorizes selection + het)
            float p_cur[64];
            for (uint32_t bb = b0; bb < b1; bb += 64u) {
                uint32_t rem = b1 - bb;
                if (rem > 64u) rem = 64u;
                for (uint32_t i = 0u; i < rem; i++) {
                    float p = init[bb + i];
                    p_cur[i] = p;
                    ha[0] += (double)(2.0f * p * (1.0f - p));
                }
                for (uint32_t g = 0u; g < G; g++) {
                    // Vectorized diploid selection + mutation via vDSP / vForce
                    for (uint32_t i = 0u; i < rem; i++) {
                        float p = p_cur[i], q = 1.0f - p;
                        float num = p * (p * w_aa + q * w_het);
                        float den = p * p * w_aa + 2.0f * p * q * w_het + q * q;
                        vbuf[i] = num;
                        vbuf[64u + i] = den > 0.0f ? den : 1.0f;
                    }
                    int nr = (int)rem;
                    vvdivf(vbuf + 128u, vbuf, vbuf + 64u, &nr);
                    double hs = 0.0;
                    for (uint32_t i = 0u; i < rem; i++) {
                        float ps = vbuf[128u + i];
                        float pm = ps * (1.0f - mu) + (1.0f - ps) * mv;
                        if (pm < 0.0f) pm = 0.0f;
                        if (pm > 1.0f) pm = 1.0f;
                        uint32_t k = pvs_wf_binom(two_ne, pm, bb + i, g, k0, k1);
                        float pn = (float)k / (float)two_ne;
                        p_cur[i] = pn;
                        hs += (double)(2.0f * pn * (1.0f - pn));
                    }
                    ha[g + 1u] += hs;
                }
                for (uint32_t i = 0u; i < rem; i++) {
                    float p = p_cur[i];
                    final_out[bb + i] = p;
                    uint32_t bin = (uint32_t)floorf(p * (float)nb);
                    if (bin >= nb) bin = nb - 1u;
                    sa[bin]++;
                }
            }
        } else {
            for (uint32_t b = b0; b < b1; b++) {
                float p = init[b];
                ha[0] += (double)(2.0f * p * (1.0f - p));
                for (uint32_t g = 0u; g < G; g++) {
                    float q = 1.0f - p;
                    float num = p * (p * w_aa + q * w_het);
                    float den = p * p * w_aa + 2.0f * p * q * w_het + q * q;
                    float ps = den > 0.0f ? (num / den) : p;
                    float pm = ps * (1.0f - mu) + (1.0f - ps) * mv;
                    if (pm < 0.0f) pm = 0.0f;
                    if (pm > 1.0f) pm = 1.0f;
                    uint32_t k = pvs_wf_binom(two_ne, pm, b, g, k0, k1);
                    p = (float)k / (float)two_ne;
                    ha[g + 1u] += (double)(2.0f * p * (1.0f - p));
                }
                final_out[b] = p;
                uint32_t bin = (uint32_t)floorf(p * (float)nb);
                if (bin >= nb) bin = nb - 1u;
                sa[bin]++;
            }
        }
    });

    for (uint32_t g = 0u; g <= G; g++) {
        double s = 0.0;
        for (uint32_t tid = 0u; tid < T; tid++) s += het_p[tid * (size_t)(G + 1u) + g];
        het_out[g] = (float)(s / (double)B);
    }
    memset(sfs_out, 0, (size_t)nb * sizeof(uint32_t));
    for (uint32_t tid = 0u; tid < T; tid++) {
        for (uint32_t b = 0u; b < nb; b++) sfs_out[b] += sfs_p[tid * (size_t)nb + b];
    }
}

// ---------------------------------------------------------------------------
// Dispatch Wrappers (info = NULL strictly inside timed loops!)
// ---------------------------------------------------------------------------

static bm_status pvs_run_ours(const pvs_state *st)
{
    bm_phylo_buf nil_b = {NULL, 0u};
    switch (st->kind) {
    case PVS_HETERO_FELS_DNA:
    case PVS_HETERO_FELS_AA:
        return bm_gpu_phylo_felsenstein_f32(
            st->ctx, pvs_buf(st->in0), pvs_buf(st->in1), nil_b,
            pvs_buf(st->in3), pvs_buf(st->in4), pvs_buf(st->in5),
            pvs_buf(st->out0), NULL, &st->fels_p, NULL);
    case PVS_HETERO_NNI:
        return bm_gpu_phylo_nni_score_f32(
            st->ctx, pvs_buf(st->in0), pvs_buf(st->in1), nil_b,
            pvs_buf(st->in3), pvs_buf(st->in4), pvs_buf(st->in5),
            pvs_buf(st->in6), pvs_buf(st->in7), pvs_buf(st->out0),
            pvs_buf(st->out1), pvs_buf(st->out2), pvs_buf(st->out3), nil_b,
            NULL, &st->nni_p, NULL);
    case PVS_HETERO_DIST:
        return bm_gpu_phylo_dist_matrix_f32(
            st->ctx, pvs_buf(st->in0), pvs_buf(st->out0), &st->dist_p, NULL);
    case PVS_GPU_NJ:
        return bm_gpu_phylo_neighbor_join_f32(
            st->ctx, pvs_buf(st->in0), pvs_buf(st->out0), &st->nj_p, NULL);
    case PVS_HETERO_WF:
        return bm_gpu_phylo_wf_sim_f32(
            st->ctx, pvs_buf(st->in0), nil_b, pvs_buf(st->out0),
            pvs_buf(st->out1), pvs_buf(st->out2), nil_b, NULL, &st->wf_p, NULL);
    }
    return BM_ERR_ARG;
}

static bm_status pvs_run_base_cand(const pvs_state *st, pvs_cand c)
{
    switch (st->kind) {
    case PVS_HETERO_FELS_DNA:
        if (c >= PC_MPSG_L1 && c <= PC_MPSG_EX_L0) return base_fels_mps(st, c);
        base_fels_dna_gcd(st, c == PC_VFORCE_10C ? 1 : 0);
        return BM_OK;
    case PVS_HETERO_FELS_AA:
        if (c >= PC_MPSG_L1 && c <= PC_MPSG_EX_L0) return base_fels_mps(st, c);
        base_fels_aa_gcd(st, c == PC_CBLAS_10C ? 1 : 0);
        return BM_OK;
    case PVS_HETERO_NNI:
        base_nni_gcd(st);
        return BM_OK;
    case PVS_HETERO_DIST:
        base_dist_gcd(st, c == PC_VFORCE_10C ? 1 : 0);
        return BM_OK;
    case PVS_GPU_NJ:
        base_nj_gcd(st, c == PC_GCD_1T ? 1 : (int)PVS_CPU_THREADS);
        return BM_OK;
    case PVS_HETERO_WF:
        base_wf_gcd(st, c == PC_VFORCE_10C ? 1 : 0);
        return BM_OK;
    }
    return BM_ERR_ARG;
}

static bm_status pvs_sample(void *v, int side, uint32_t calls, uint64_t *ns)
{
    const pvs_state *st = (const pvs_state *)v;
    const uint64_t t0 = bm_cpu_now_ns();
    for (uint32_t i = 0u; i < calls; i++) {
        bm_status s = (side == VS_OURS) ? pvs_run_ours(st)
                                        : pvs_run_base_cand(st, st->base_cand);
        if (s != BM_OK) return s;
    }
    *ns = bm_cpu_now_ns() - t0;
    return BM_OK;
}

static void pvs_check_f32_arr(const float *got, const float *ref, size_t n,
                              double tol, int *pass_out, double *rel_out)
{
    double num = 0.0, den = 0.0;
    int fin = 1;
    for (size_t i = 0u; i < n; i++) {
        if (!isfinite(got[i])) { fin = 0; break; }
        double d = (double)got[i] - (double)ref[i];
        num += d * d;
        den += (double)ref[i] * (double)ref[i];
    }
    double rel = den > 0.0 ? sqrt(num / den) : sqrt(num);
    *rel_out = rel;
    *pass_out = fin && (rel <= tol);
}

static int pvs_dim_bad(uint64_t d, uint64_t lo, uint64_t hi)
{
    return d < lo || d > hi || d > (uint64_t)UINT32_MAX - 1ull;
}

// ---------------------------------------------------------------------------
// Public Prepare Entry Point
// ---------------------------------------------------------------------------

bm_status vs_phylo_prepare(const vs_request *request, vs_pair *pair,
                           char *message, size_t message_size)
{
    @autoreleasepool {
        if (request == NULL || pair == NULL) return BM_ERR_ARG;
        memset(pair, 0, sizeof *pair);

        pvs_kind kind;
        if (strcmp(request->name, "phylo.hetero.felsenstein_dna.f32") == 0) {
            kind = PVS_HETERO_FELS_DNA;
        } else if (strcmp(request->name, "phylo.hetero.felsenstein_aa.f32") == 0) {
            kind = PVS_HETERO_FELS_AA;
        } else if (strcmp(request->name, "phylo.hetero.nni_score.f32") == 0) {
            kind = PVS_HETERO_NNI;
        } else if (strcmp(request->name, "phylo.hetero.dist_matrix.f32") == 0) {
            kind = PVS_HETERO_DIST;
        } else if (strcmp(request->name, "gpu.phylo.neighbor_join.f32") == 0) {
            kind = PVS_GPU_NJ;
        } else if (strcmp(request->name, "phylo.hetero.wf_sim.f32") == 0) {
            kind = PVS_HETERO_WF;
        } else {
            snprintf(message, message_size, "unknown phylo case '%s'",
                     request->name);
            return BM_ERR_ARG;
        }

        // Strict CLI dimension validation (including UINT32_MAX - 1u guard!)
        for (int i = 0; i < request->dim_count; i++) {
            if (request->dims[i] == 0ull ||
                request->dims[i] > (uint64_t)UINT32_MAX - 1ull) {
                snprintf(message, message_size,
                         "dimension %d out of range", i);
                return BM_ERR_ARG;
            }
        }
        if (kind == PVS_GPU_NJ) {
            if (request->dim_count != 1 ||
                pvs_dim_bad(request->dims[0], 3ull, BM_PHYLO_MAX_TREE_TAXA)) {
                snprintf(message, message_size,
                         "%s wants N_taxa in [3, %u]", request->name,
                         BM_PHYLO_MAX_TREE_TAXA);
                return BM_ERR_ARG;
            }
        } else if (kind == PVS_HETERO_FELS_DNA || kind == PVS_HETERO_FELS_AA) {
            if (request->dim_count != 2 ||
                pvs_dim_bad(request->dims[0], 2ull, BM_PHYLO_MAX_TREE_TAXA) ||
                pvs_dim_bad(request->dims[1], 1ull, 4194304ull)) {
                snprintf(message, message_size,
                         "%s wants N_taxa x N_sites", request->name);
                return BM_ERR_ARG;
            }
        } else if (kind == PVS_HETERO_NNI) {
            if (request->dim_count != 2 ||
                pvs_dim_bad(request->dims[0], 4ull, BM_PHYLO_MAX_TREE_TAXA) ||
                pvs_dim_bad(request->dims[1], 1ull, 1048576ull)) {
                snprintf(message, message_size,
                         "%s wants N_taxa x N_sites (N_taxa >= 4)",
                         request->name);
                return BM_ERR_ARG;
            }
        } else if (kind == PVS_HETERO_DIST) {
            if (request->dim_count != 2 ||
                pvs_dim_bad(request->dims[0], 2ull, BM_PHYLO_MAX_TAXA) ||
                pvs_dim_bad(request->dims[1], 1ull, 1048576ull)) {
                snprintf(message, message_size,
                         "%s wants N_taxa x L_sites", request->name);
                return BM_ERR_ARG;
            }
        } else {
            if (request->dim_count != 2 ||
                pvs_dim_bad(request->dims[0], 1ull, 2097152ull) ||
                pvs_dim_bad(request->dims[1], 1ull, 100000ull)) {
                snprintf(message, message_size,
                         "%s wants B_loci x G_gens", request->name);
                return BM_ERR_ARG;
            }
        }

        bm_status ms = pvs_open_metal(message, message_size);
        if (ms != BM_OK) return ms;

        pvs_state *st = (pvs_state *)calloc(1u, sizeof(pvs_state));
        if (st == NULL) {
            snprintf(message, message_size, "OOM allocating vs_phylo state");
            return BM_ERR_MEMORY;
        }
        st->kind = kind;

        const bm_phylo_mode mode =
            (kind == PVS_GPU_NJ) ? BM_PHYLO_GPU : BM_PHYLO_HETERO;
        ms = bm_gpu_phylo_create((__bridge void *)g_pvs_dev,
                                 (__bridge void *)g_pvs_q, mode, &st->ctx,
                                 message, message_size);
        if (ms != BM_OK) {
            pvs_state_free(st);
            return ms;
        }

        uint64_t rng = 0x5048594C4F166001ull ^ ((uint64_t)kind << 48);
        float *ref0 = NULL, *ref1 = NULL, *ref2 = NULL, *ref3 = NULL;
        uint32_t *ref_u0 = NULL;
        bm_phylo_nj_merge *ref_nj = NULL;

        // -------------------------------------------------------------------
        // Per-Case RAM Cap Check, Buffer Allocation, Inputs & CPU Reference
        // -------------------------------------------------------------------
        if (kind == PVS_HETERO_FELS_DNA || kind == PVS_HETERO_FELS_AA) {
            const uint32_t N = (uint32_t)request->dims[0];
            const uint32_t L = (uint32_t)request->dims[1];
            const uint32_t E = 2u * (N - 1u);
            const uint32_t C = 4u;
            const uint32_t S = (kind == PVS_HETERO_FELS_DNA) ? 4u : 20u;
            const uint32_t SS = S * S;
            const uint32_t n_nodes = 2u * N - 1u;
            st->fels_p = (bm_phylo_felsenstein_params){N, E, L, C, S, 0u, 0u};

            const size_t ops_b = (size_t)(N - 1u) * sizeof(bm_phylo_postorder_op);
            const size_t tip_b = (size_t)N * L;
            const size_t p_b = (size_t)E * C * SS * 4u;
            const size_t out_b = (size_t)L * 4u;
            const size_t ws_b =
                (S == 4u)
                    ? ((size_t)PVS_CPU_THREADS * ((size_t)n_nodes * 5u + 256u) * 4u)
                    : ((size_t)PVS_CPU_THREADS *
                       ((size_t)n_nodes * PVS_AA_TILE * 21u +
                        2u * PVS_AA_TILE * 20u) *
                       4u);
            const uint64_t est_ram =
                2ull * (ops_b + tip_b + p_b + out_b) + ws_b + (512ull << 20);
            if (tip_b > (size_t)UINT32_MAX || p_b > (size_t)UINT32_MAX ||
                est_ram > PVS_MAX_RAM_BYTES) {
                snprintf(message, message_size,
                         "shape %ux%u exceeds 6 GiB memory cap", N, L);
                pvs_state_free(st);
                return BM_ERR_MEMORY;
            }

            st->in0 = pvs_alloc_shared(ops_b);
            st->in1 = pvs_alloc_shared(tip_b);
            st->in3 = pvs_alloc_shared(p_b);
            st->in4 = pvs_alloc_shared((size_t)S * 4u);
            st->in5 = pvs_alloc_shared((size_t)C * 4u);
            st->out0 = pvs_alloc_shared(out_b);
            st->b_in0 = pvs_alloc_shared(ops_b);
            st->b_in1 = pvs_alloc_shared(tip_b);
            st->b_in3 = pvs_alloc_shared(p_b);
            st->b_in4 = pvs_alloc_shared((size_t)S * 4u);
            st->b_in5 = pvs_alloc_shared((size_t)C * 4u);
            st->b_out0 = pvs_alloc_shared(out_b);
            st->base_ws = malloc(ws_b);
            st->base_ws_bytes = ws_b;
            ref0 = (float *)malloc(out_b);
            float *bl = (float *)malloc((size_t)E * sizeof(float));
            if (!st->in0 || !st->in1 || !st->in3 || !st->in4 || !st->in5 ||
                !st->out0 || !st->b_in0 || !st->b_in1 || !st->b_in3 ||
                !st->b_in4 || !st->b_in5 || !st->b_out0 || !st->base_ws ||
                !ref0 || !bl) {
                free(ref0); free(bl);
                snprintf(message, message_size, "OOM preparing felsenstein");
                pvs_state_free(st);
                return BM_ERR_MEMORY;
            }

            pvs_build_balanced_tree(N, &rng,
                                    (bm_phylo_postorder_op *)st->in0.contents, bl);
            float Q[400], rc[4];
            if (S == 4u) pvs_build_gtr(Q, (float *)st->in4.contents);
            else pvs_build_rev20(Q, (float *)st->in4.contents, &rng);
            (void)bm_phylo_discrete_gamma_rates(0.8f, C, rc, (float *)st->in5.contents);
            bm_phylo_trans_params tp = {S, E, C, 0u, 0u};
            ms = bm_cpu_phylo_trans_probs_f32(
                Q, (const float *)st->in4.contents, bl, rc,
                (float *)st->in3.contents, NULL, NULL, &tp, NULL);
            free(bl);
            if (ms != BM_OK) {
                free(ref0);
                snprintf(message, message_size, "trans_probs failed (%d)", (int)ms);
                pvs_state_free(st);
                return ms;
            }

            uint8_t *tips = (uint8_t *)st->in1.contents;
            for (size_t i = 0u; i < (size_t)N * L; i++) {
                uint64_t r = pvs_sm64(&rng);
                if (S == 4u) {
                    tips[i] = ((r % 100u) < 2u) ? 15u : (uint8_t)(1u << (r & 3u));
                } else {
                    tips[i] = ((r % 100u) < 2u) ? 20u : (uint8_t)(r % 20u);
                }
            }
            memcpy(st->b_in0.contents, st->in0.contents, ops_b);
            memcpy(st->b_in1.contents, st->in1.contents, tip_b);
            memcpy(st->b_in3.contents, st->in3.contents, p_b);
            memcpy(st->b_in4.contents, st->in4.contents, (size_t)S * 4u);
            memcpy(st->b_in5.contents, st->in5.contents, (size_t)C * 4u);

            ms = bm_cpu_phylo_felsenstein_f32(
                (const bm_phylo_postorder_op *)st->in0.contents, tips, NULL,
                (const float *)st->in3.contents, (const float *)st->in4.contents,
                (const float *)st->in5.contents, ref0, NULL, &st->fels_p, NULL);
            if (ms != BM_OK) {
                free(ref0);
                snprintf(message, message_size, "felsenstein ref failed (%d)", (int)ms);
                pvs_state_free(st);
                return ms;
            }
            (void)pvs_build_fels_mps(st);
        } else if (kind == PVS_HETERO_NNI) {
            const uint32_t N = (uint32_t)request->dims[0];
            const uint32_t L = (uint32_t)request->dims[1];
            const uint32_t E = 2u * (N - 1u);
            const uint32_t n_nodes = 2u * N - 1u;
            const uint32_t n_inner = N - 3u;
            const uint32_t C = 4u, S = 4u;
            // n_nr_iters = 0 performs full pass 1 derivatives + all 2*(N-3)
            // NNI alternative topology moves + damped Newton branch update!
            st->nni_p = (bm_phylo_nni_params){N, E, L, C, S, 0u, 1e-5f, 5.0f, 0u, 0u};

            const size_t ops_b = (size_t)(N - 1u) * sizeof(bm_phylo_postorder_op);
            const size_t tip_b = (size_t)N * L;
            const size_t e_b = (size_t)E * 4u;
            const size_t nd_b = (size_t)(2u * n_inner) * 4u;
            const size_t per_t_f = (size_t)n_nodes * C * 19u;
            const size_t per_t_d = (size_t)(2u * E + 2u * n_inner);
            const size_t ws_b =
                (size_t)PVS_CPU_THREADS * (per_t_f * 4u + per_t_d * 8u);
            const size_t p_b = (size_t)(E + 1u) * C * 16u * 4u;
            const uint64_t est_ram =
                2ull * (ops_b + tip_b + 4u * e_b + nd_b) + ws_b + 3ull * p_b +
                (384ull << 20);
            if (tip_b > (size_t)UINT32_MAX || est_ram > PVS_MAX_RAM_BYTES) {
                snprintf(message, message_size,
                         "shape %ux%u exceeds 6 GiB memory cap", N, L);
                pvs_state_free(st);
                return BM_ERR_MEMORY;
            }

            st->in0 = pvs_alloc_shared(ops_b);
            st->in1 = pvs_alloc_shared(tip_b);
            st->in3 = pvs_alloc_shared(16u * 4u);
            st->in4 = pvs_alloc_shared(4u * 4u);
            st->in5 = pvs_alloc_shared(e_b);
            st->in6 = pvs_alloc_shared(C * 4u);
            st->in7 = pvs_alloc_shared(C * 4u);
            st->out0 = pvs_alloc_shared(e_b);
            st->out1 = pvs_alloc_shared(e_b);
            st->out2 = pvs_alloc_shared(nd_b);
            st->out3 = pvs_alloc_shared(e_b);
            st->b_in0 = pvs_alloc_shared(ops_b);
            st->b_in1 = pvs_alloc_shared(tip_b);
            st->b_in3 = pvs_alloc_shared(16u * 4u);
            st->b_in4 = pvs_alloc_shared(4u * 4u);
            st->b_in5 = pvs_alloc_shared(e_b);
            st->b_in6 = pvs_alloc_shared(C * 4u);
            st->b_in7 = pvs_alloc_shared(C * 4u);
            st->b_out0 = pvs_alloc_shared(e_b);
            st->b_out1 = pvs_alloc_shared(e_b);
            st->b_out2 = pvs_alloc_shared(nd_b);
            st->b_out3 = pvs_alloc_shared(e_b);
            st->base_ws = malloc(ws_b);
            st->base_ws_bytes = ws_b;
            st->nni_p_all = (float *)malloc(p_b);
            st->nni_dp_all = (float *)malloc(p_b);
            st->nni_d2p_all = (float *)malloc(p_b);
            ref0 = (float *)malloc(e_b);
            ref1 = (float *)malloc(e_b);
            ref2 = (float *)malloc(nd_b);
            ref3 = (float *)malloc(e_b);
            if (!st->in0 || !st->in1 || !st->in3 || !st->in4 || !st->in5 ||
                !st->in6 || !st->in7 || !st->out0 || !st->out1 || !st->out2 ||
                !st->out3 || !st->b_in0 || !st->b_in1 || !st->b_in3 ||
                !st->b_in4 || !st->b_in5 || !st->b_in6 || !st->b_in7 ||
                !st->b_out0 || !st->b_out1 || !st->b_out2 || !st->b_out3 ||
                !st->base_ws || !st->nni_p_all || !st->nni_dp_all ||
                !st->nni_d2p_all || !ref0 || !ref1 || !ref2 || !ref3) {
                free(ref0); free(ref1); free(ref2); free(ref3);
                snprintf(message, message_size, "OOM preparing nni_score");
                pvs_state_free(st);
                return BM_ERR_MEMORY;
            }

            pvs_build_balanced_tree(N, &rng,
                                    (bm_phylo_postorder_op *)st->in0.contents,
                                    (float *)st->in5.contents);
            pvs_build_gtr((float *)st->in3.contents, (float *)st->in4.contents);
            (void)bm_phylo_discrete_gamma_rates(
                0.85f, C, (float *)st->in6.contents, (float *)st->in7.contents);
            uint8_t *tips = (uint8_t *)st->in1.contents;
            for (size_t i = 0u; i < (size_t)N * L; i++) {
                tips[i] = (uint8_t)(1u << (pvs_sm64(&rng) & 3u));
            }
            memcpy(st->b_in0.contents, st->in0.contents, ops_b);
            memcpy(st->b_in1.contents, st->in1.contents, tip_b);
            memcpy(st->b_in3.contents, st->in3.contents, 16u * 4u);
            memcpy(st->b_in4.contents, st->in4.contents, 4u * 4u);
            memcpy(st->b_in5.contents, st->in5.contents, e_b);
            memcpy(st->b_in6.contents, st->in6.contents, C * 4u);
            memcpy(st->b_in7.contents, st->in7.contents, C * 4u);

            if (!pvs_build_nni_topo(
                    (const bm_phylo_postorder_op *)st->b_in0.contents, N,
                    &st->nni_topo)) {
                free(ref0); free(ref1); free(ref2); free(ref3);
                snprintf(message, message_size, "OOM building nni topo");
                pvs_state_free(st);
                return BM_ERR_MEMORY;
            }
            st->has_nni_topo = 1;

            ms = bm_cpu_phylo_nni_score_f32(
                (const bm_phylo_postorder_op *)st->in0.contents, tips, NULL,
                (const float *)st->in3.contents, (const float *)st->in4.contents,
                (const float *)st->in5.contents, (const float *)st->in6.contents,
                (const float *)st->in7.contents, ref0, ref1, ref2, ref3, NULL,
                NULL, &st->nni_p, NULL);
            if (ms != BM_OK) {
                free(ref0); free(ref1); free(ref2); free(ref3);
                snprintf(message, message_size, "nni ref failed (%d)", (int)ms);
                pvs_state_free(st);
                return ms;
            }
        } else if (kind == PVS_HETERO_DIST) {
            const uint32_t N = (uint32_t)request->dims[0];
            const uint32_t L = (uint32_t)request->dims[1];
            const uint32_t nw = (L + 31u) / 32u;
            st->dist_p = (bm_phylo_dist_params){
                N, L, BM_PHYLO_DIST_K2P, BM_PHYLO_PACK_PLANAR, 10.0f, 0u, 0u};
            const size_t in_b = (size_t)N * 3u * nw * 4u;
            const size_t out_b = (size_t)N * N * 4u;
            const size_t ws_b = (size_t)PVS_CPU_THREADS * 4u * N * 4u;
            const uint64_t est_ram = 2ull * (in_b + out_b) + out_b + ws_b;
            if (in_b > (size_t)UINT32_MAX || out_b > (size_t)UINT32_MAX ||
                est_ram > PVS_MAX_RAM_BYTES) {
                snprintf(message, message_size,
                         "shape %ux%u exceeds 6 GiB memory cap", N, L);
                pvs_state_free(st);
                return BM_ERR_MEMORY;
            }

            st->in0 = pvs_alloc_shared(in_b);
            st->out0 = pvs_alloc_shared(out_b);
            st->b_in0 = pvs_alloc_shared(in_b);
            st->b_out0 = pvs_alloc_shared(out_b);
            st->base_ws = malloc(ws_b);
            st->base_ws_bytes = ws_b;
            ref0 = (float *)malloc(out_b);
            if (!st->in0 || !st->out0 || !st->b_in0 || !st->b_out0 ||
                !st->base_ws || !ref0) {
                free(ref0);
                snprintf(message, message_size, "OOM preparing dist_matrix");
                pvs_state_free(st);
                return BM_ERR_MEMORY;
            }

            // Generate correlated evolutionary DNA alignment directly in planar
            // 32-bit words (~15-35% divergence, ~3% gaps) so K2P values are realistic!
            uint32_t *pl = (uint32_t *)st->in0.contents;
            uint32_t *anc_hi = (uint32_t *)malloc((size_t)nw * 4u);
            uint32_t *anc_lo = (uint32_t *)malloc((size_t)nw * 4u);
            if (!anc_hi || !anc_lo) {
                free(anc_hi); free(anc_lo); free(ref0);
                snprintf(message, message_size, "OOM generating alignment");
                pvs_state_free(st);
                return BM_ERR_MEMORY;
            }
            for (uint32_t w = 0u; w < nw; w++) {
                anc_hi[w] = (uint32_t)pvs_sm64(&rng);
                anc_lo[w] = (uint32_t)pvs_sm64(&rng);
            }
            const uint32_t rem_bits = L & 31u;
            const uint32_t tmask = rem_bits == 0u ? 0xFFFFFFFFu : ((1u << rem_bits) - 1u);
            for (uint32_t t = 0u; t < N; t++) {
                uint32_t *hi = pl + (size_t)t * 3u * nw;
                uint32_t *lo = hi + nw;
                uint32_t *va = lo + nw;
                for (uint32_t w = 0u; w < nw; w++) {
                    // ~12.5% transition flip + ~6.25% transversion flip + ~3.1% gap
                    uint32_t r1 = (uint32_t)pvs_sm64(&rng);
                    uint32_t r2 = (uint32_t)pvs_sm64(&rng);
                    uint32_t r3 = (uint32_t)pvs_sm64(&rng);
                    uint32_t r4 = (uint32_t)pvs_sm64(&rng);
                    uint32_t r5 = (uint32_t)pvs_sm64(&rng);
                    uint32_t fl_lo = r1 & r2 & r3;
                    uint32_t fl_hi = r1 & r2 & r3 & r4;
                    uint32_t gaps = r1 & r2 & r3 & r4 & r5;
                    uint32_t vm = (~gaps) & (w + 1u == nw ? tmask : 0xFFFFFFFFu);
                    hi[w] = (anc_hi[w] ^ fl_hi) & vm;
                    lo[w] = (anc_lo[w] ^ fl_lo) & vm;
                    va[w] = vm;
                }
            }
            free(anc_hi); free(anc_lo);
            memcpy(st->b_in0.contents, st->in0.contents, in_b);

            ms = bm_cpu_phylo_dist_matrix_f32(
                (const uint32_t *)st->in0.contents, ref0, &st->dist_p, NULL);
            if (ms != BM_OK) {
                free(ref0);
                snprintf(message, message_size, "dist ref failed (%d)", (int)ms);
                pvs_state_free(st);
                return ms;
            }
        } else if (kind == PVS_GPU_NJ) {
            const uint32_t N = (uint32_t)request->dims[0];
            st->nj_p = (bm_phylo_nj_params){N, BM_PHYLO_TREE_NJ, 0u, 0u};
            const size_t d_b = (size_t)N * N * 4u;
            const size_t m_b = (size_t)(N - 1u) * sizeof(bm_phylo_nj_merge);
            const size_t ws_b = d_b + (size_t)3u * N * 4u;
            const uint64_t est_ram = 2ull * (d_b + m_b) + ws_b + m_b + d_b;
            if (est_ram > PVS_MAX_RAM_BYTES) {
                snprintf(message, message_size,
                         "shape %u exceeds 6 GiB memory cap", N);
                pvs_state_free(st);
                return BM_ERR_MEMORY;
            }

            st->in0 = pvs_alloc_shared(d_b);
            st->out0 = pvs_alloc_shared(m_b);
            st->b_in0 = pvs_alloc_shared(d_b);
            st->b_out0 = pvs_alloc_shared(m_b);
            st->base_ws = malloc(ws_b);
            st->base_ws_bytes = ws_b;
            ref_nj = (bm_phylo_nj_merge *)malloc(m_b);
            bm_phylo_nj_merge *gt = (bm_phylo_nj_merge *)malloc(m_b);
            uint32_t *act = (uint32_t *)malloc((size_t)N * 4u);
            if (!st->in0 || !st->out0 || !st->b_in0 || !st->b_out0 ||
                !st->base_ws || !ref_nj || !gt || !act) {
                free(ref_nj); free(gt); free(act);
                snprintf(message, message_size, "OOM preparing neighbor_join");
                pvs_state_free(st);
                return BM_ERR_MEMORY;
            }
            for (uint32_t i = 0u; i < N; i++) act[i] = i;
            uint32_t rem = N;
            for (uint32_t s = 0u; s < N - 1u; s++) {
                uint32_t ia = (uint32_t)(pvs_sm64(&rng) % rem);
                uint32_t a = act[ia]; act[ia] = act[--rem];
                uint32_t ib = (uint32_t)(pvs_sm64(&rng) % rem);
                uint32_t b = act[ib]; act[ib] = act[--rem];
                gt[s] = (bm_phylo_nj_merge){
                    N + s, a, b, (float)(0.05 + 0.45 * pvs_u01(&rng)),
                    (float)(0.05 + 0.45 * pvs_u01(&rng)), 0.0f};
                act[rem++] = N + s;
            }
            ms = bm_phylo_patristic_dist_f32(gt, N, (float *)st->in0.contents);
            free(gt); free(act);
            if (ms != BM_OK) {
                free(ref_nj);
                snprintf(message, message_size, "patristic failed (%d)", (int)ms);
                pvs_state_free(st);
                return ms;
            }
            memcpy(st->b_in0.contents, st->in0.contents, d_b);
            ms = bm_cpu_phylo_neighbor_join_f32(
                (const float *)st->in0.contents, ref_nj, &st->nj_p, NULL);
            if (ms != BM_OK) {
                free(ref_nj);
                snprintf(message, message_size, "nj ref failed (%d)", (int)ms);
                pvs_state_free(st);
                return ms;
            }
        } else {
            const uint32_t B = (uint32_t)request->dims[0];
            const uint32_t G = (uint32_t)request->dims[1];
            const uint32_t nb = 32u;
            st->wf_p = (bm_phylo_wf_params){
                B, G, 1u, 500u, 0.005f, 0.5f, 1e-4f, 1e-4f, nb,
                0x166016601660ull, 0u, 0u};
            const size_t pop_b = (size_t)B * 4u;
            const size_t het_b = (size_t)(G + 1u) * 4u;
            const size_t sfs_b = (size_t)nb * 4u;
            const size_t ws_b =
                (size_t)PVS_CPU_THREADS *
                ((size_t)(G + 1u) * 8u + (size_t)nb * 4u + 192u * 4u);
            const uint64_t est_ram =
                2ull * (2u * pop_b + het_b + sfs_b) + pop_b + het_b + sfs_b + ws_b;
            if (est_ram > PVS_MAX_RAM_BYTES) {
                snprintf(message, message_size,
                         "shape %ux%u exceeds 6 GiB memory cap", B, G);
                pvs_state_free(st);
                return BM_ERR_MEMORY;
            }

            st->in0 = pvs_alloc_shared(pop_b);
            st->out0 = pvs_alloc_shared(pop_b);
            st->out1 = pvs_alloc_shared(het_b);
            st->out2 = pvs_alloc_shared(sfs_b);
            st->b_in0 = pvs_alloc_shared(pop_b);
            st->b_out0 = pvs_alloc_shared(pop_b);
            st->b_out1 = pvs_alloc_shared(het_b);
            st->b_out2 = pvs_alloc_shared(sfs_b);
            st->base_ws = malloc(ws_b);
            st->base_ws_bytes = ws_b;
            ref0 = (float *)malloc(pop_b);
            ref1 = (float *)malloc(het_b);
            ref_u0 = (uint32_t *)malloc(sfs_b);
            if (!st->in0 || !st->out0 || !st->out1 || !st->out2 || !st->b_in0 ||
                !st->b_out0 || !st->b_out1 || !st->b_out2 || !st->base_ws ||
                !ref0 || !ref1 || !ref_u0) {
                free(ref0); free(ref1); free(ref_u0);
                snprintf(message, message_size, "OOM preparing wf_sim");
                pvs_state_free(st);
                return BM_ERR_MEMORY;
            }
            float *init = (float *)st->in0.contents;
            for (uint32_t i = 0u; i < B; i++) {
                init[i] = (float)(0.05 + 0.90 * pvs_u01(&rng));
            }
            memcpy(st->b_in0.contents, st->in0.contents, pop_b);

            ms = bm_cpu_phylo_wf_sim_f32(init, NULL, ref0, ref1, ref_u0, NULL,
                                         NULL, &st->wf_p, NULL);
            if (ms != BM_OK) {
                free(ref0); free(ref1); free(ref_u0);
                snprintf(message, message_size, "wf ref failed (%d)", (int)ms);
                pvs_state_free(st);
                return ms;
            }
        }

        // -------------------------------------------------------------------
        // Independent Verifier Block (--corrupt ours|base MUST exit 1!)
        // -------------------------------------------------------------------
        void (^verify_side)(int, int *, char *, size_t) =
            ^(int is_ours, int *pass_out, char *chk, size_t chk_sz) {
                const int do_corrupt =
                    (is_ours && request->corrupt == VS_OURS) ||
                    (!is_ours && request->corrupt == VS_BASE);
                if (kind == PVS_HETERO_FELS_DNA || kind == PVS_HETERO_FELS_AA) {
                    const uint32_t L = st->fels_p.n_sites;
                    float *sl = (float *)(is_ours ? st->out0.contents : st->b_out0.contents);
                    if (do_corrupt) sl[0] = NAN;
                    int ok = 0; double rel = 0.0;
                    pvs_check_f32_arr(sl, ref0, L, 1e-4, &ok, &rel);
                    *pass_out = ok;
                    snprintf(chk, chk_sz, "logL rel=%.2e", rel);
                } else if (kind == PVS_HETERO_NNI) {
                    const uint32_t E = st->nni_p.n_branches;
                    const uint32_t nm = 2u * (st->nni_p.n_taxa - 3u);
                    float *go = (float *)(is_ours ? st->out0.contents : st->b_out0.contents);
                    float *ho = (float *)(is_ours ? st->out1.contents : st->b_out1.contents);
                    float *no = (float *)(is_ours ? st->out2.contents : st->b_out2.contents);
                    float *oo = (float *)(is_ours ? st->out3.contents : st->b_out3.contents);
                    if (do_corrupt) go[0] = NAN;
                    int p0 = 0, p1 = 0, p2 = 0, p3 = 0;
                    double r0 = 0.0, r1 = 0.0, r2 = 0.0, r3 = 0.0;
                    pvs_check_f32_arr(go, ref0, E, 5e-4, &p0, &r0);
                    pvs_check_f32_arr(ho, ref1, E, 1e-3, &p1, &r1);
                    pvs_check_f32_arr(no, ref2, nm, 5e-4, &p2, &r2);
                    pvs_check_f32_arr(oo, ref3, E, 5e-4, &p3, &r3);
                    *pass_out = p0 && p1 && p2 && p3;
                    snprintf(chk, chk_sz, "g=%.2e h=%.2e nni=%.2e bl=%.2e", r0, r1, r2, r3);
                } else if (kind == PVS_HETERO_DIST) {
                    const uint32_t N = st->dist_p.n_taxa;
                    float *dm = (float *)(is_ours ? st->out0.contents : st->b_out0.contents);
                    if (do_corrupt) dm[0] = NAN;
                    int ok = 1;
                    double max_abs = 0.0;
                    for (size_t i = 0u; i < (size_t)N * N; i++) {
                        if (!isfinite(dm[i])) { ok = 0; break; }
                        double d = fabs((double)dm[i] - (double)ref0[i]);
                        if (d > max_abs) max_abs = d;
                    }
                    ok = ok && (max_abs < 5e-5);
                    *pass_out = ok;
                    snprintf(chk, chk_sz, "max_abs=%.2e", max_abs);
                } else if (kind == PVS_GPU_NJ) {
                    const uint32_t N = st->nj_p.n_taxa;
                    bm_phylo_nj_merge *mg =
                        (bm_phylo_nj_merge *)(is_ours ? st->out0.contents : st->b_out0.contents);
                    if (do_corrupt) mg[0].left_len = NAN;
                    int ok = 1;
                    double max_len = 0.0;
                    uint32_t topo_match = 0u;
                    for (uint32_t s = 0u; s < N - 1u; s++) {
                        if (!isfinite(mg[s].left_len) || !isfinite(mg[s].right_len)) {
                            ok = 0; break;
                        }
                        if (mg[s].parent == ref_nj[s].parent &&
                            mg[s].left == ref_nj[s].left &&
                            mg[s].right == ref_nj[s].right) {
                            topo_match++;
                        }
                        double d0 = fabs((double)mg[s].left_len - (double)ref_nj[s].left_len);
                        double d1 = fabs((double)mg[s].right_len - (double)ref_nj[s].right_len);
                        if (d0 > max_len) max_len = d0;
                        if (d1 > max_len) max_len = d1;
                    }
                    ok = ok && (topo_match == N - 1u) && (max_len < 5e-4);
                    *pass_out = ok;
                    snprintf(chk, chk_sz, "merges=%u/%u len=%.2e",
                             topo_match, N - 1u, max_len);
                } else {
                    const uint32_t B = st->wf_p.n_loci;
                    const uint32_t G = st->wf_p.n_gens;
                    const uint32_t nb = st->wf_p.n_sfs_bins;
                    float *fn = (float *)(is_ours ? st->out0.contents : st->b_out0.contents);
                    float *ht = (float *)(is_ours ? st->out1.contents : st->b_out1.contents);
                    uint32_t *sf = (uint32_t *)(is_ours ? st->out2.contents : st->b_out2.contents);
                    if (do_corrupt) fn[0] = NAN;
                    int ok = 1;
                    uint64_t ssum = 0ull;
                    for (uint32_t i = 0u; i < nb; i++) ssum += sf[i];
                    if (ssum != (uint64_t)B) ok = 0;
                    for (uint32_t i = 0u; i < B; i++) {
                        if (!isfinite(fn[i]) || fn[i] < 0.0f || fn[i] > 1.0f) {
                            ok = 0; break;
                        }
                    }
                    int ph = 0, pf = 0;
                    double rh = 0.0, rf = 0.0;
                    if (is_ours) {
                        int exact = (memcmp(fn, ref0, (size_t)B * 4u) == 0) &&
                                    (memcmp(sf, ref_u0, (size_t)nb * 4u) == 0);
                        pvs_check_f32_arr(ht, ref1, G + 1u, 1e-5, &ph, &rh);
                        ok = ok && exact && ph;
                        snprintf(chk, chk_sz, "exact=%d het=%.2e", exact, rh);
                    } else {
                        pvs_check_f32_arr(ht, ref1, G + 1u, 1e-2, &ph, &rh);
                        pvs_check_f32_arr(fn, ref0, B, 5e-2, &pf, &rf);
                        ok = ok && ph && pf;
                        snprintf(chk, chk_sz, "fn=%.2e het=%.2e", rf, rh);
                    }
                    *pass_out = ok;
                }
            };

        ms = pvs_run_ours(st);
        if (ms != BM_OK) {
            free(ref0); free(ref1); free(ref2); free(ref3);
            free(ref_u0); free(ref_nj);
            snprintf(message, message_size, "ours failed (%d)", (int)ms);
            pvs_state_free(st);
            return ms;
        }
        verify_side(1, &pair->check_pass[VS_OURS], pair->check[VS_OURS],
                    sizeof pair->check[VS_OURS]);

        // Enumerate, verify & trial every baseline candidate
        pvs_cand cands[PVS_MAX_CANDS];
        int ncands = 0;
        if (kind == PVS_HETERO_FELS_DNA) {
            cands[ncands++] = PC_VFORCE_10C;
            cands[ncands++] = PC_GCD_10C;
            if (st->has_mps) {
                cands[ncands++] = PC_MPSG_EX_L1;
                cands[ncands++] = PC_MPSG_EX_L0;
                cands[ncands++] = PC_MPSG_L1;
                cands[ncands++] = PC_MPSG_L0;
            }
        } else if (kind == PVS_HETERO_FELS_AA) {
            cands[ncands++] = PC_CBLAS_10C;
            cands[ncands++] = PC_GCD_10C;
            if (st->has_mps) {
                cands[ncands++] = PC_MPSG_EX_L1;
                cands[ncands++] = PC_MPSG_EX_L0;
                cands[ncands++] = PC_MPSG_L1;
                cands[ncands++] = PC_MPSG_L0;
            }
        } else if (kind == PVS_HETERO_NNI) {
            cands[ncands++] = PC_GCD_10C;
        } else if (kind == PVS_HETERO_DIST) {
            cands[ncands++] = PC_VFORCE_10C;
            cands[ncands++] = PC_GCD_10C;
        } else if (kind == PVS_GPU_NJ) {
            cands[ncands++] = PC_GCD_10C;
            if (st->nj_p.n_taxa <= 512u) cands[ncands++] = PC_GCD_1T;
        } else {
            cands[ncands++] = PC_VFORCE_10C;
            cands[ncands++] = PC_GCD_10C;
        }

        double best_shown = INFINITY;
        int best_idx = -1, best_pass = 0;
        char best_chk[160] = "no passing baseline";
        size_t tpos = 0u;
        pair->trials[0] = '\0';

        for (int ci = 0; ci < ncands; ci++) {
            pvs_cand c = cands[ci];
            const uint64_t vt0 = bm_cpu_now_ns();
            bm_status bs = pvs_run_base_cand(st, c);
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
                    while (wr < 1 ||
                           (bm_cpu_now_ns() - w0 < PVS_TRIAL_WARM_NS && wr < 3)) {
                        if (pvs_run_base_cand(st, c) != BM_OK) break;
                        wr++;
                    }
                    double samples[PVS_TRIAL_SAMPLES];
                    int ok_s = 1;
                    for (int r = 0; r < PVS_TRIAL_SAMPLES; r++) {
                        uint64_t t0 = bm_cpu_now_ns();
                        if (pvs_run_base_cand(st, c) != BM_OK) { ok_s = 0; break; }
                        samples[r] = (double)(bm_cpu_now_ns() - t0);
                    }
                    if (ok_s) {
                        qsort(samples, PVS_TRIAL_SAMPLES, sizeof(double), pvs_cmp_double);
                        med_ns = samples[PVS_TRIAL_SAMPLES / 2];
                    }
                }
            }
            const char *cname = pvs_cand_name(c);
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
            double sh = isfinite(med_ns) ? pvs_shown_4g(med_ns) : INFINITY;
            if ((c_pass && (!best_pass || sh < best_shown)) || best_idx < 0) {
                best_shown = sh; best_idx = ci; best_pass = c_pass;
                snprintf(best_chk, sizeof best_chk, "%s", c_chk);
            }
            if (c == PC_MPSG_EX_L1 && request->corrupt != VS_BASE &&
                verify_ns >= 500000000ull && best_pass &&
                best_shown < (double)verify_ns * 0.1) {
                break;
            }
        }

        free(ref0); free(ref1); free(ref2); free(ref3);
        free(ref_u0); free(ref_nj);

        if (best_idx < 0) {
            snprintf(message, message_size, "no baseline candidate succeeded");
            pvs_state_free(st);
            return BM_ERR_UNSUPPORTED;
        }
        st->base_cand = cands[best_idx];
        snprintf(pair->base_call, sizeof pair->base_call, "%s",
                 pvs_cand_name(st->base_cand));
        pair->check_pass[VS_BASE] = best_pass;
        snprintf(pair->check[VS_BASE], sizeof pair->check[VS_BASE], "%s", best_chk);

        // Ideal single-pass bytes and arithmetic FLOPs
        if (kind == PVS_HETERO_FELS_DNA || kind == PVS_HETERO_FELS_AA) {
            double n = (double)st->fels_p.n_taxa, l = (double)st->fels_p.n_sites;
            double c = (double)st->fels_p.n_rates, s = (double)st->fels_p.n_states;
            pair->bytes = n * l + (2.0 * n - 2.0) * c * s * s * 4.0 + l * 4.0;
            pair->flops = (n - 1.0) * c * l * (4.0 * s * s + 3.0 * s);
        } else if (kind == PVS_HETERO_NNI) {
            double n = (double)st->nni_p.n_taxa, l = (double)st->nni_p.n_sites;
            double c = (double)st->nni_p.n_rates;
            pair->bytes = n * l + (2.0 * n - 2.0) * 16.0 + (2.0 * n - 6.0) * 4.0;
            pair->flops = n * c * l * 480.0;
        } else if (kind == PVS_HETERO_DIST) {
            double n = (double)st->dist_p.n_taxa, l = (double)st->dist_p.n_sites;
            double nw = ceil(l / 32.0);
            pair->bytes = n * 3.0 * nw * 4.0 + n * n * 4.0;
            pair->flops = 0.5 * n * (n - 1.0) * (nw * 9.0 + 16.0);
        } else if (kind == PVS_GPU_NJ) {
            double n = (double)st->nj_p.n_taxa;
            pair->bytes = n * n * 4.0 + (n - 1.0) * 24.0;
            pair->flops = (n * n * n) / 3.0;
        } else {
            double b = (double)st->wf_p.n_loci, g = (double)st->wf_p.n_gens;
            pair->bytes = 2.0 * b * 4.0 + (g + 1.0) * 4.0;
            pair->flops = b * g * 180.0;
        }

        pair->calls = 1u;
        pair->state = st;
        pair->sample = pvs_sample;
        pair->release = pvs_state_free;
        return BM_OK;
    }
}
