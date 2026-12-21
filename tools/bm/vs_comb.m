// SPDX-License-Identifier: Apache-2.0
#import <Accelerate/Accelerate.h>
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <MetalPerformanceShaders/MetalPerformanceShaders.h>
#import <MetalPerformanceShadersGraph/MetalPerformanceShadersGraph.h>
#include <arm_neon.h>
#include <dispatch/dispatch.h>

#include <float.h>
#include <limits.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "vs.h"

#include <baremetal/comb.h>
#include <baremetal/status.h>
#include <baremetal/timing.h>

#define CVS_MAX_MEM_BYTES ((uint64_t)6u << 30)
#define CVS_PARTS 40u
#define CVS_TRIAL_SAMPLES 5
#define CVS_TRIAL_WARM_NS 8000000ull
#define CVS_SPIN_TIMEOUT_NS 60000000000ull
#define CVS_SETTLE_CALLS 6

typedef enum cvs_case {
    CVS_SB = 0,
    CVS_PT = 1,
    CVS_TSP = 2,
    CVS_LAP = 3,
    CVS_SAT = 4,
    CVS_MF = 5,
} cvs_case;

typedef enum cvs_cand {
    CC_GCD = 0,
    CC_CBLAS_GCD = 1,
    CC_MPSG_EX_L1 = 2,
    CC_MPSG_EX_L0 = 3,
    CC_MF_DINIC = 4,
    CC_MF_PR = 5,
} cvs_cand;

static id<MTLDevice> g_cvs_dev;
static id<MTLCommandQueue> g_cvs_queue;
static id<MTLSharedEvent> g_cvs_ev;
static uint64_t g_cvs_sig;

static bm_status open_cvs_metal(char *message, size_t message_size)
{
    if (g_cvs_dev != nil) return BM_OK;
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
    g_cvs_dev = dev;
    g_cvs_queue = q;
    g_cvs_ev = ev;
    return BM_OK;
}

static int cmp_double(const void *a, const void *b)
{
    const double x = *(const double *)a, y = *(const double *)b;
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

static id<MTLBuffer> new_cvs_shared(uint64_t bytes)
{
    return [g_cvs_dev newBufferWithLength:(NSUInteger)(bytes > 64u ? bytes : 64u)
                                  options:MTLResourceStorageModeShared];
}

static bm_status wait_cb_cvs(id<MTLCommandBuffer> cb, int use_event)
{
    if (use_event) {
        const uint64_t sig = ++g_cvs_sig;
        [cb encodeSignalEvent:g_cvs_ev value:sig];
        [cb commit];
        const uint64_t t0 = bm_cpu_now_ns();
        while (g_cvs_ev.signaledValue < sig) {
            __asm__ volatile("yield");
            if (bm_cpu_now_ns() - t0 > CVS_SPIN_TIMEOUT_NS) {
                [cb waitUntilCompleted];
                break;
            }
        }
        return cb.status == MTLCommandBufferStatusError ? BM_ERR_GPU : BM_OK;
    }
    [cb commit];
    [cb waitUntilCompleted];
    return cb.status == MTLCommandBufferStatusCompleted ? BM_OK : BM_ERR_GPU;
}

// ---------------------------------------------------------------------------
// Deterministic RNG and Philox-4x32-10
// ---------------------------------------------------------------------------

static inline uint64_t splitmix64(uint64_t *s)
{
    uint64_t z = (*s += 0x9e3779b97f4a7c15ull);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    return z ^ (z >> 31);
}

static inline double rng_u01(uint64_t *s)
{
    return (double)(splitmix64(s) >> 11) * (1.0 / 9007199254740992.0);
}

static inline uint32_t mulhi_u32(uint32_t a, uint32_t b)
{
    return (uint32_t)(((uint64_t)a * (uint64_t)b) >> 32);
}

static inline void philox4x32_10(uint32_t c0, uint32_t c1, uint32_t c2,
                                 uint32_t c3, uint32_t k0, uint32_t k1,
                                 uint32_t out[4])
{
    const uint32_t M0 = 0xD2511F53u, M1 = 0xCD9E8D57u;
    const uint32_t W0 = 0x9E3779B9u, W1 = 0xBB67AE85u;
    for (uint32_t s = 0u; s < 10u; s++) {
        const uint32_t p0_lo = M0 * c0, p0_hi = mulhi_u32(M0, c0);
        const uint32_t p1_lo = M1 * c2, p1_hi = mulhi_u32(M1, c2);
        const uint32_t n0 = p1_hi ^ c1 ^ k0;
        const uint32_t n1 = p1_lo;
        const uint32_t n2 = p0_hi ^ c3 ^ k1;
        const uint32_t n3 = p0_lo;
        c0 = n0;
        c1 = n1;
        c2 = n2;
        c3 = n3;
        k0 += W0;
        k1 += W1;
    }
    out[0] = c0;
    out[1] = c1;
    out[2] = c2;
    out[3] = c3;
}

static inline float u32_to_u01(uint32_t w)
{
    return (float)((w >> 8) | 1u) * 5.9604644775390625e-8f;
}

// ---------------------------------------------------------------------------
// 10-core GCD helper
// ---------------------------------------------------------------------------

typedef void (*cvs_part_fn)(void *ctx, uint32_t part, uint32_t lo, uint32_t hi);

typedef struct cvs_par_ctx {
    cvs_part_fn fn;
    void *ctx;
    uint32_t count;
    uint32_t parts;
} cvs_par_ctx;

static void cvs_par_tramp(void *vctx, size_t i)
{
    const cvs_par_ctx *p = (const cvs_par_ctx *)vctx;
    const uint32_t lo = (uint32_t)((uint64_t)p->count * i / p->parts);
    const uint32_t hi = (uint32_t)((uint64_t)p->count * (i + 1u) / p->parts);
    if (hi > lo) p->fn(p->ctx, (uint32_t)i, lo, hi);
}

static void cvs_par(uint32_t count, uint32_t max_parts, cvs_part_fn fn,
                    void *ctx)
{
    if (count == 0u) return;
    uint32_t parts = count < max_parts ? count : max_parts;
    if (parts == 0u) parts = 1u;
    if (parts == 1u) {
        fn(ctx, 0u, 0u, count);
        return;
    }
    cvs_par_ctx p = {fn, ctx, count, parts};
    dispatch_apply_f(parts,
                     dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0),
                     &p, cvs_par_tramp);
}

// ---------------------------------------------------------------------------
// MPSGraph wrapper for SB QUBO baseline
// ---------------------------------------------------------------------------

@interface BMVsCombSBGraph : NSObject
@property(nonatomic, strong) MPSGraphExecutable *ex1;
@property(nonatomic, strong) MPSGraphExecutable *ex0;
@property(nonatomic, strong) MPSGraphExecutable *fin1;
@property(nonatomic, strong) MPSGraphExecutable *fin0;
@property(nonatomic, strong) MPSGraphTensorData *tdJ;
@property(nonatomic, strong) MPSGraphTensorData *tdH;
@property(nonatomic, strong) MPSGraphTensorData *tdX0;
@property(nonatomic, strong) MPSGraphTensorData *tdX1;
@property(nonatomic, strong) MPSGraphTensorData *tdY0;
@property(nonatomic, strong) MPSGraphTensorData *tdY1;
@property(nonatomic, strong) NSArray<MPSGraphTensorData *> *tdAList;
@property(nonatomic, strong) NSArray<id<MTLBuffer>> *bufAList;
@property(nonatomic, strong) MPSGraphTensorData *tdS;
@property(nonatomic, strong) MPSGraphTensorData *tdE;
@property(nonatomic, strong) id<MTLBuffer> bufX0;
@property(nonatomic, strong) id<MTLBuffer> bufX1;
@property(nonatomic, strong) id<MTLBuffer> bufY0;
@property(nonatomic, strong) id<MTLBuffer> bufY1;
@property(nonatomic, strong) id<MTLBuffer> bufS;
@property(nonatomic, assign) uint32_t chunk;
@end

@implementation BMVsCombSBGraph
@end

static BMVsCombSBGraph *make_sb_mpsgraph(uint32_t n, uint32_t R, uint32_t steps,
                                         float dt, float a0, float c0_eff,
                                         id<MTLBuffer> j_buf,
                                         id<MTLBuffer> h_buf,
                                         id<MTLBuffer> en_buf)
{
    const uint32_t chunk = (steps >= 10u && (steps % 10u) == 0u) ? 10u : 1u;
    const uint32_t n_chunks = steps / chunk;
    BMVsCombSBGraph *gr = [BMVsCombSBGraph new];
    gr.chunk = chunk;
    const uint64_t nr_b = (uint64_t)n * R * 4ull;
    gr.bufX0 = new_cvs_shared(nr_b);
    gr.bufX1 = new_cvs_shared(nr_b);
    gr.bufY0 = new_cvs_shared(nr_b);
    gr.bufY1 = new_cvs_shared(nr_b);
    gr.bufS = new_cvs_shared(nr_b);
    if (!gr.bufX0 || !gr.bufX1 || !gr.bufY0 || !gr.bufY1 || !gr.bufS) {
        return nil;
    }
    NSMutableArray<id<MTLBuffer>> *bufAs = [NSMutableArray arrayWithCapacity:n_chunks];
    NSMutableArray<MPSGraphTensorData *> *tdAs = [NSMutableArray arrayWithCapacity:n_chunks];
    const float inv_t = steps > 1u ? (1.0f / (float)(steps - 1u)) : 0.0f;
    for (uint32_t ci = 0u; ci < n_chunks; ci++) {
        id<MTLBuffer> ba = new_cvs_shared((uint64_t)chunk * 4ull);
        if (ba == nil) return nil;
        float *ab = (float *)ba.contents;
        for (uint32_t k = 0u; k < chunk; k++) {
            const float a_t = a0 * ((float)(ci * chunk + k) * inv_t);
            ab[k] = (a0 - a_t) * dt;
        }
        [bufAs addObject:ba];
        [tdAs addObject:[[MPSGraphTensorData alloc] initWithMTLBuffer:ba
                                                                shape:@[@(chunk)]
                                                             dataType:MPSDataTypeFloat32]];
    }
    gr.bufAList = bufAs;
    gr.tdAList = tdAs;

    MPSGraph *g = [MPSGraph new];
    MPSGraphTensor *tJ = [g placeholderWithShape:@[@(n), @(n)]
                                        dataType:MPSDataTypeFloat32
                                            name:@"J"];
    MPSGraphTensor *tH = [g placeholderWithShape:@[@(n), @1]
                                        dataType:MPSDataTypeFloat32
                                            name:@"h"];
    MPSGraphTensor *tX = [g placeholderWithShape:@[@(n), @(R)]
                                        dataType:MPSDataTypeFloat32
                                            name:@"X"];
    MPSGraphTensor *tY = [g placeholderWithShape:@[@(n), @(R)]
                                        dataType:MPSDataTypeFloat32
                                            name:@"Y"];
    MPSGraphTensor *tA = [g placeholderWithShape:@[@(chunk)]
                                        dataType:MPSDataTypeFloat32
                                            name:@"A"];
    MPSGraphTensor *c_a0dt = [g constantWithScalar:(double)(a0 * dt)
                                          dataType:MPSDataTypeFloat32];
    MPSGraphTensor *c_c0dt = [g constantWithScalar:(double)(c0_eff * dt)
                                          dataType:MPSDataTypeFloat32];
    MPSGraphTensor *c_one = [g constantWithScalar:1.0
                                         dataType:MPSDataTypeFloat32];
    MPSGraphTensor *c_mone = [g constantWithScalar:-1.0
                                          dataType:MPSDataTypeFloat32];
    MPSGraphTensor *c_zero = [g constantWithScalar:0.0
                                          dataType:MPSDataTypeFloat32];
    MPSGraphTensor *h_scaled =
        [g multiplicationWithPrimaryTensor:tH secondaryTensor:c_c0dt name:nil];

    MPSGraphTensor *x = tX;
    MPSGraphTensor *y = tY;
    for (uint32_t k = 0u; k < chunk; k++) {
        MPSGraphTensor *ak = [g sliceTensor:tA
                                  dimension:0
                                      start:(NSInteger)k
                                     length:1
                                       name:nil];
        ak = [g reshapeTensor:ak withShape:@[@1, @1] name:nil];
        MPSGraphTensor *u = [g matrixMultiplicationWithPrimaryTensor:tJ
                                                     secondaryTensor:x
                                                                name:nil];
        MPSGraphTensor *ax = [g multiplicationWithPrimaryTensor:ak
                                                secondaryTensor:x
                                                           name:nil];
        MPSGraphTensor *cu = [g multiplicationWithPrimaryTensor:c_c0dt
                                                secondaryTensor:u
                                                           name:nil];
        MPSGraphTensor *dy = [g additionWithPrimaryTensor:cu
                                          secondaryTensor:h_scaled
                                                     name:nil];
        dy = [g subtractionWithPrimaryTensor:dy secondaryTensor:ax name:nil];
        y = [g additionWithPrimaryTensor:y secondaryTensor:dy name:nil];
        MPSGraphTensor *dx = [g multiplicationWithPrimaryTensor:c_a0dt
                                                secondaryTensor:y
                                                           name:nil];
        x = [g additionWithPrimaryTensor:x secondaryTensor:dx name:nil];
        MPSGraphTensor *absx = [g absoluteWithTensor:x name:nil];
        MPSGraphTensor *hit = [g greaterThanWithPrimaryTensor:absx
                                              secondaryTensor:c_one
                                                         name:nil];
        x = [g clampWithTensor:x
                minValueTensor:c_mone
                maxValueTensor:c_one
                          name:nil];
        y = [g selectWithPredicateTensor:hit
                     truePredicateTensor:c_zero
                    falsePredicateTensor:y
                                    name:nil];
    }

    MPSGraphDevice *mdev = [MPSGraphDevice deviceWithMTLDevice:g_cvs_dev];
    NSDictionary *feeds = @{
        tJ : [[MPSGraphShapedType alloc] initWithShape:@[@(n), @(n)]
                                              dataType:MPSDataTypeFloat32],
        tH : [[MPSGraphShapedType alloc] initWithShape:@[@(n), @1]
                                              dataType:MPSDataTypeFloat32],
        tX : [[MPSGraphShapedType alloc] initWithShape:@[@(n), @(R)]
                                              dataType:MPSDataTypeFloat32],
        tY : [[MPSGraphShapedType alloc] initWithShape:@[@(n), @(R)]
                                              dataType:MPSDataTypeFloat32],
        tA : [[MPSGraphShapedType alloc] initWithShape:@[@(chunk)]
                                              dataType:MPSDataTypeFloat32]
    };
    MPSGraphCompilationDescriptor *cd1 = [MPSGraphCompilationDescriptor new];
    cd1.optimizationLevel = MPSGraphOptimizationLevel1;
    MPSGraphCompilationDescriptor *cd0 = [MPSGraphCompilationDescriptor new];
    cd0.optimizationLevel = MPSGraphOptimizationLevel0;
    gr.ex1 = [g compileWithDevice:mdev
                            feeds:feeds
                    targetTensors:@[x, y]
                 targetOperations:nil
            compilationDescriptor:cd1];
    gr.ex0 = [g compileWithDevice:mdev
                            feeds:feeds
                    targetTensors:@[x, y]
                 targetOperations:nil
            compilationDescriptor:cd0];

    // Finalize graph: S = select(X >= 0, +1, -1), E = -0.5 * sum(S * (J * S), 0) - sum(h * S, 0)
    MPSGraph *gf = [MPSGraph new];
    MPSGraphTensor *fJ = [gf placeholderWithShape:@[@(n), @(n)]
                                         dataType:MPSDataTypeFloat32
                                             name:@"fJ"];
    MPSGraphTensor *fH = [gf placeholderWithShape:@[@(n), @1]
                                         dataType:MPSDataTypeFloat32
                                             name:@"fH"];
    MPSGraphTensor *fX = [gf placeholderWithShape:@[@(n), @(R)]
                                         dataType:MPSDataTypeFloat32
                                             name:@"fX"];
    MPSGraphTensor *f0 = [gf constantWithScalar:0.0 dataType:MPSDataTypeFloat32];
    MPSGraphTensor *f1 = [gf constantWithScalar:1.0 dataType:MPSDataTypeFloat32];
    MPSGraphTensor *fm1 = [gf constantWithScalar:-1.0 dataType:MPSDataTypeFloat32];
    MPSGraphTensor *fmh = [gf constantWithScalar:-0.5 dataType:MPSDataTypeFloat32];
    MPSGraphTensor *pos = [gf greaterThanOrEqualToWithPrimaryTensor:fX
                                                    secondaryTensor:f0
                                                               name:nil];
    MPSGraphTensor *S = [gf selectWithPredicateTensor:pos
                                  truePredicateTensor:f1
                                 falsePredicateTensor:fm1
                                                 name:nil];
    MPSGraphTensor *JS = [gf matrixMultiplicationWithPrimaryTensor:fJ
                                                   secondaryTensor:S
                                                              name:nil];
    MPSGraphTensor *SJS = [gf multiplicationWithPrimaryTensor:S
                                              secondaryTensor:JS
                                                         name:nil];
    MPSGraphTensor *qsum = [gf reductionSumWithTensor:SJS axis:0 name:nil];
    MPSGraphTensor *qterm = [gf multiplicationWithPrimaryTensor:fmh
                                                secondaryTensor:qsum
                                                           name:nil];
    MPSGraphTensor *hS = [gf multiplicationWithPrimaryTensor:fH
                                             secondaryTensor:S
                                                        name:nil];
    MPSGraphTensor *lsum = [gf reductionSumWithTensor:hS axis:0 name:nil];
    MPSGraphTensor *E = [gf subtractionWithPrimaryTensor:qterm
                                         secondaryTensor:lsum
                                                    name:nil];
    E = [gf reshapeTensor:E withShape:@[@(R)] name:nil];
    NSDictionary *ffeeds = @{
        fJ : [[MPSGraphShapedType alloc] initWithShape:@[@(n), @(n)]
                                              dataType:MPSDataTypeFloat32],
        fH : [[MPSGraphShapedType alloc] initWithShape:@[@(n), @1]
                                              dataType:MPSDataTypeFloat32],
        fX : [[MPSGraphShapedType alloc] initWithShape:@[@(n), @(R)]
                                              dataType:MPSDataTypeFloat32]
    };
    gr.fin1 = [gf compileWithDevice:mdev
                              feeds:ffeeds
                      targetTensors:@[S, E]
                   targetOperations:nil
              compilationDescriptor:cd1];
    gr.fin0 = [gf compileWithDevice:mdev
                              feeds:ffeeds
                      targetTensors:@[S, E]
                   targetOperations:nil
              compilationDescriptor:cd0];

    gr.tdJ = [[MPSGraphTensorData alloc] initWithMTLBuffer:j_buf
                                                     shape:@[@(n), @(n)]
                                                  dataType:MPSDataTypeFloat32];
    gr.tdH = [[MPSGraphTensorData alloc] initWithMTLBuffer:h_buf
                                                     shape:@[@(n), @1]
                                                  dataType:MPSDataTypeFloat32];
    gr.tdX0 = [[MPSGraphTensorData alloc] initWithMTLBuffer:gr.bufX0
                                                      shape:@[@(n), @(R)]
                                                   dataType:MPSDataTypeFloat32];
    gr.tdX1 = [[MPSGraphTensorData alloc] initWithMTLBuffer:gr.bufX1
                                                      shape:@[@(n), @(R)]
                                                   dataType:MPSDataTypeFloat32];
    gr.tdY0 = [[MPSGraphTensorData alloc] initWithMTLBuffer:gr.bufY0
                                                      shape:@[@(n), @(R)]
                                                   dataType:MPSDataTypeFloat32];
    gr.tdY1 = [[MPSGraphTensorData alloc] initWithMTLBuffer:gr.bufY1
                                                      shape:@[@(n), @(R)]
                                                   dataType:MPSDataTypeFloat32];
    gr.tdS = [[MPSGraphTensorData alloc] initWithMTLBuffer:gr.bufS
                                                     shape:@[@(n), @(R)]
                                                  dataType:MPSDataTypeFloat32];
    gr.tdE = [[MPSGraphTensorData alloc] initWithMTLBuffer:en_buf
                                                     shape:@[@(R)]
                                                  dataType:MPSDataTypeFloat32];
    return gr;
}

// ---------------------------------------------------------------------------
// Unified state for all 6 comb head-to-head cases
// ---------------------------------------------------------------------------

typedef struct mf_arc_b {
    uint32_t to;
    uint32_t rev;
    float cap;
} mf_arc_b;

typedef struct cvs_state {
    cvs_case which;
    int corrupt;
    bm_gpu_comb *ctx;
    cvs_cand base_cand;
    int base_event;

    // Dimensions & descriptors
    uint32_t d0, d1, d2;
    uint32_t mf_E;
    uint64_t total_bytes;
    bm_comb_sb_desc sb_d;
    bm_comb_pt_desc pt_d;
    bm_comb_tsp_desc tsp_d;
    bm_comb_lap_desc lap_d;
    bm_comb_sat_desc sat_d;
    bm_comb_maxflow_desc mf_d;

    // Shared Metal buffers for [VS_BASE] and [VS_OURS]
    id<MTLBuffer> in0[2];  // J / geom / cost / clause_ptr / row_ptr
    id<MTLBuffer> in1[2];  // h / init_tours / clause_lits / col_idx
    id<MTLBuffer> in2[2];  // cap
    id<MTLBuffer> out0[2]; // spins / tours / assign / flow
    id<MTLBuffer> out1[2]; // energies / lengths / u / unsat / max_flow
    id<MTLBuffer> out2[2]; // v / cut_mask
    id<MTLBuffer> out3[2]; // total_cost

    // SB baseline scratch & MPSGraph
    float sb_c0_eff;
    float *sb_y0;
    float *sb_x;
    float *sb_y;
    float *sb_u;
    BMVsCombSBGraph *sb_gr;

    // PT baseline scratch (zero-malloc 10-core GCD NEON)
    int8_t *pt_sp;
    float *pt_fl;
    double *pt_betas;
    double *pt_beta_of_rep;
    double *pt_en;
    uint32_t *pt_r2t;
    uint32_t *pt_t2r;

    // TSP baseline scratch (zero-malloc 10-core GCD)
    uint32_t *tsp_tour_slot;
    float *tsp_cx_slot;
    float *tsp_cy_slot;
    float *tsp_el_slot;
    uint32_t tsp_slots;

    // LAP baseline scratch (zero-malloc 10-core GCD)
    double *lap_dbl_slot;
    int32_t *lap_int_slot;
    uint8_t *lap_u8_slot;
    uint32_t lap_slots;

    // SAT baseline prebuilt occurrence CSR & per-slot scratch
    int32_t *sat_clits;
    uint32_t *sat_clen;
    uint32_t *sat_optr;
    uint32_t *sat_ocls;
    float sat_wtab[64];
    uint32_t *sat_u32_slot;
    uint32_t sat_slots;

    // MaxFlow baseline prebuilt residual topology & per-slot scratch
    uint32_t *mf_head;
    uint32_t *mf_e2a;
    mf_arc_b *mf_arcs_tmpl;
    uint32_t mf_narcs;
    mf_arc_b *mf_arcs_slot;
    int32_t *mf_lvl_slot;
    uint32_t *mf_it_slot;
    uint32_t *mf_q_slot;
    uint32_t *mf_stku_slot;
    uint32_t *mf_stka_slot;
    float *mf_stkp_slot;
    uint32_t mf_slots;
    double mf_ref_sum; // sum of reference max_flow for cross-check
} cvs_state;

static void cvs_release(void *vstate)
{
    cvs_state *st = (cvs_state *)vstate;
    if (st == NULL) return;
    bm_gpu_comb_free(st->ctx);
    for (int s = 0; s < 2; s++) {
        st->in0[s] = nil;
        st->in1[s] = nil;
        st->in2[s] = nil;
        st->out0[s] = nil;
        st->out1[s] = nil;
        st->out2[s] = nil;
        st->out3[s] = nil;
    }
    st->sb_gr = nil;
    free(st->sb_y0);
    free(st->sb_x);
    free(st->sb_y);
    free(st->sb_u);
    free(st->pt_sp);
    free(st->pt_fl);
    free(st->pt_betas);
    free(st->pt_beta_of_rep);
    free(st->pt_en);
    free(st->pt_r2t);
    free(st->pt_t2r);
    free(st->tsp_tour_slot);
    free(st->tsp_cx_slot);
    free(st->tsp_cy_slot);
    free(st->tsp_el_slot);
    free(st->lap_dbl_slot);
    free(st->lap_int_slot);
    free(st->lap_u8_slot);
    free(st->sat_clits);
    free(st->sat_clen);
    free(st->sat_optr);
    free(st->sat_ocls);
    free(st->sat_u32_slot);
    free(st->mf_head);
    free(st->mf_e2a);
    free(st->mf_arcs_tmpl);
    free(st->mf_arcs_slot);
    free(st->mf_lvl_slot);
    free(st->mf_it_slot);
    free(st->mf_q_slot);
    free(st->mf_stku_slot);
    free(st->mf_stka_slot);
    free(st->mf_stkp_slot);
    free(st);
}

static bm_status cvs_fail(cvs_state *st, bm_status status, char *message,
                          size_t message_size, const char *name,
                          const char *why)
{
    cvs_release(st);
    snprintf(message, message_size, "%s: %s", name, why);
    return status;
}

// ---------------------------------------------------------------------------
// 1. SB QUBO baselines (cblas_sgemm + 10-core GCD NEON, AND MPSGraph)
// ---------------------------------------------------------------------------

typedef struct sb_euler_ctx {
    uint32_t n;
    uint32_t R;
    float a_diff;
    float a0_dt;
    float c0_dt;
    const float *h;
    const float *U;
    float *X;
    float *Y;
} sb_euler_ctx;

static void sb_euler_part(void *vctx, uint32_t part, uint32_t lo, uint32_t hi)
{
    (void)part;
    const sb_euler_ctx *c = (const sb_euler_ctx *)vctx;
    const uint32_t R = c->R;
    const float32x4_t va = vdupq_n_f32(c->a_diff);
    const float32x4_t va0 = vdupq_n_f32(c->a0_dt);
    const float32x4_t vc0 = vdupq_n_f32(c->c0_dt);
    const float32x4_t vone = vdupq_n_f32(1.0f);
    const float32x4_t vmone = vdupq_n_f32(-1.0f);
    const float32x4_t vzero = vdupq_n_f32(0.0f);
    for (uint32_t i = lo; i < hi; i++) {
        const float hi_s = c->h[i] * c->c0_dt;
        const float32x4_t vh = vdupq_n_f32(hi_s);
        float *xi = c->X + (size_t)i * R;
        float *yi = c->Y + (size_t)i * R;
        const float *ui = c->U + (size_t)i * R;
        uint32_t r = 0u;
        for (; r + 4u <= R; r += 4u) {
            float32x4_t xv = vld1q_f32(xi + r);
            float32x4_t yv = vld1q_f32(yi + r);
            float32x4_t uv = vld1q_f32(ui + r);
            yv = vaddq_f32(yv, vsubq_f32(vfmaq_f32(vh, vc0, uv), vmulq_f32(va, xv)));
            xv = vfmaq_f32(xv, va0, yv);
            uint32x4_t hit = vcgtq_f32(vabsq_f32(xv), vone);
            xv = vminq_f32(vmaxq_f32(xv, vmone), vone);
            yv = vbslq_f32(hit, vzero, yv);
            vst1q_f32(xi + r, xv);
            vst1q_f32(yi + r, yv);
        }
        for (; r < R; r++) {
            float xv = xi[r], yv = yi[r];
            yv += (-c->a_diff * xv + c->c0_dt * ui[r] + hi_s);
            xv += c->a0_dt * yv;
            if (fabsf(xv) > 1.0f) {
                xv = xv > 0.0f ? 1.0f : -1.0f;
                yv = 0.0f;
            }
            xi[r] = xv;
            yi[r] = yv;
        }
    }
}

typedef struct sb_fin_ctx {
    uint32_t n;
    uint32_t R;
    const float *X;
    const float *U;
    const float *h;
    int8_t *sp_out;
    float *en_out;
} sb_fin_ctx;

static void sb_fin_part(void *vctx, uint32_t part, uint32_t lo, uint32_t hi)
{
    (void)part;
    const sb_fin_ctx *c = (const sb_fin_ctx *)vctx;
    const uint32_t n = c->n, R = c->R;
    for (uint32_t r = lo; r < hi; r++) {
        int8_t *sr = c->sp_out + (size_t)r * n;
        double q = 0.0, l = 0.0;
        for (uint32_t i = 0u; i < n; i++) {
            const int8_t s = c->X[(size_t)i * R + r] >= 0.0f ? (int8_t)1 : (int8_t)-1;
            sr[i] = s;
            q += (double)s * (double)c->U[(size_t)i * R + r];
            l += (double)c->h[i] * (double)s;
        }
        c->en_out[r] = (float)(-0.5 * q - l);
    }
}

static bm_status run_sb_cblas(cvs_state *st)
{
    const uint32_t n = st->sb_d.n, R = st->sb_d.replicas, T = st->sb_d.steps;
    const float *J = (const float *)st->in0[VS_BASE].contents;
    const float *h = (const float *)st->in1[VS_BASE].contents;
    int8_t *sp_out = (int8_t *)st->out0[VS_BASE].contents;
    float *en_out = (float *)st->out1[VS_BASE].contents;
    const size_t nr = (size_t)n * R;
    memset(st->sb_x, 0, nr * sizeof(float));
    memcpy(st->sb_y, st->sb_y0, nr * sizeof(float));

    const float dt = st->sb_d.dt, a0 = st->sb_d.a0;
    const float a0_dt = a0 * dt, c0_dt = st->sb_c0_eff * dt;
    const float inv_t = T > 1u ? (1.0f / (float)(T - 1u)) : 0.0f;

    for (uint32_t step = 0u; step < T; step++) {
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, (int)n, (int)R,
                    (int)n, 1.0f, J, (int)n, st->sb_x, (int)R, 0.0f, st->sb_u,
                    (int)R);
#pragma clang diagnostic pop
        const float a_t = a0 * ((float)step * inv_t);
        sb_euler_ctx ec = {n, R, (a0 - a_t) * dt, a0_dt, c0_dt, h, st->sb_u,
                           st->sb_x, st->sb_y};
        cvs_par(n, CVS_PARTS, sb_euler_part, &ec);
    }
    // Discretize X -> S in sb_x and compute J * S for exact energy
    for (size_t k = 0u; k < nr; k++) st->sb_x[k] = st->sb_x[k] >= 0.0f ? 1.0f : -1.0f;
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, (int)n, (int)R,
                (int)n, 1.0f, J, (int)n, st->sb_x, (int)R, 0.0f, st->sb_u,
                (int)R);
#pragma clang diagnostic pop
    sb_fin_ctx fc = {n, R, st->sb_x, st->sb_u, h, sp_out, en_out};
    cvs_par(R, CVS_PARTS, sb_fin_part, &fc);
    return BM_OK;
}

static bm_status run_sb_mpsgraph(cvs_state *st, int opt_l1, int use_ev)
{
    BMVsCombSBGraph *gr = st->sb_gr;
    if (gr == nil) return BM_ERR_METAL;
    const uint32_t n = st->sb_d.n, R = st->sb_d.replicas, T = st->sb_d.steps;
    const size_t nr = (size_t)n * R;
    memset(gr.bufX0.contents, 0, nr * sizeof(float));
    memcpy(gr.bufY0.contents, st->sb_y0, nr * sizeof(float));

    MPSGraphExecutable *ex = opt_l1 ? gr.ex1 : gr.ex0;
    MPSGraphExecutable *fin = opt_l1 ? gr.fin1 : gr.fin0;
    if (ex == nil || fin == nil) return BM_ERR_METAL;

    MPSCommandBuffer *mcb = [MPSCommandBuffer commandBufferFromCommandQueue:g_cvs_queue];
    if (mcb == nil) return BM_ERR_METAL;
    MPSGraphTensorData *txs[2] = {gr.tdX0, gr.tdX1};
    MPSGraphTensorData *tys[2] = {gr.tdY0, gr.tdY1};
    int ping = 0;
    const uint32_t ch = gr.chunk;
    const uint32_t n_chunks = T / ch;
    for (uint32_t ci = 0u; ci < n_chunks; ci++) {
        const int nxt = ping ^ 1;
        [ex encodeToCommandBuffer:mcb
                      inputsArray:@[gr.tdJ, gr.tdH, txs[ping], tys[ping], gr.tdAList[ci]]
                     resultsArray:@[txs[nxt], tys[nxt]]
              executionDescriptor:nil];
        ping = nxt;
    }
    [fin encodeToCommandBuffer:mcb
                   inputsArray:@[gr.tdJ, gr.tdH, txs[ping]]
                  resultsArray:@[gr.tdS, gr.tdE]
           executionDescriptor:nil];
    const bm_status wst = wait_cb_cvs(mcb.commandBuffer, use_ev);
    if (wst != BM_OK) return wst;

    // Pack S [n, R] float -> spins_out [R, n] int8_t
    const float *sf = (const float *)gr.bufS.contents;
    int8_t *sp_out = (int8_t *)st->out0[VS_BASE].contents;
    for (uint32_t r = 0u; r < R; r++) {
        int8_t *sr = sp_out + (size_t)r * n;
        for (uint32_t i = 0u; i < n; i++) {
            sr[i] = sf[(size_t)i * R + r] >= 0.0f ? (int8_t)1 : (int8_t)-1;
        }
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// 2. Parallel Tempering 10-core GCD NEON baseline (zero-malloc)
// ---------------------------------------------------------------------------

typedef struct pt_base_ctx {
    uint32_t n;
    uint32_t R;
    uint32_t sw0;
    uint32_t sw_cnt;
    uint64_t seed;
    const float *J;
    const float *h;
    const double *beta_of_rep;
    int8_t *sp;
    float *fl;
    double *en;
} pt_base_ctx;

static void pt_base_init_part(void *vctx, uint32_t part, uint32_t lo,
                              uint32_t hi)
{
    (void)part;
    const pt_base_ctx *c = (const pt_base_ctx *)vctx;
    const uint32_t n = c->n;
    const uint32_t k0 = (uint32_t)(c->seed & 0xFFFFFFFFull);
    const uint32_t k1 = (uint32_t)(c->seed >> 32);
    for (uint32_t r = lo; r < hi; r++) {
        int8_t *sr = c->sp + (size_t)r * n;
        float *fr = c->fl + (size_t)r * n;
        for (uint32_t i = 0u; i < n; i += 4u) {
            uint32_t rw[4];
            philox4x32_10(i >> 2, r, 0u, 0x5054494Eu, k0, k1, rw);
            for (uint32_t q = 0u; q < 4u && i + q < n; q++) {
                sr[i + q] = (rw[q] & 1u) ? (int8_t)1 : (int8_t)-1;
            }
        }
        double eq = 0.0, el = 0.0;
        for (uint32_t i = 0u; i < n; i++) {
            const float *Ji = c->J + (size_t)i * n;
            double acc = 0.0;
            for (uint32_t j = 0u; j < n; j++) {
                if (j != i) acc += (double)Ji[j] * (double)sr[j];
            }
            const double hv = (double)c->h[i];
            fr[i] = (float)(acc + hv);
            const double si = (double)sr[i];
            eq += si * (acc + (double)Ji[i] * si);
            el += hv * si;
        }
        c->en[r] = -0.5 * eq - el;
    }
}

static void pt_base_epoch_part(void *vctx, uint32_t part, uint32_t lo,
                               uint32_t hi)
{
    (void)part;
    const pt_base_ctx *c = (const pt_base_ctx *)vctx;
    const uint32_t n = c->n;
    const uint32_t k0 = (uint32_t)(c->seed & 0xFFFFFFFFull);
    const uint32_t k1 = (uint32_t)(c->seed >> 32);
    for (uint32_t r = lo; r < hi; r++) {
        int8_t *sr = c->sp + (size_t)r * n;
        float *fr = c->fl + (size_t)r * n;
        const double beta = c->beta_of_rep[r];
        double e = c->en[r];
        for (uint32_t s = 0u; s < c->sw_cnt; s++) {
            const uint32_t gsw = c->sw0 + s;
            for (uint32_t i = 0u; i < n; i++) {
                const int8_t si = sr[i];
                const double dE = 2.0 * (double)si * (double)fr[i];
                int acc = 0;
                if (dE <= 0.0) {
                    acc = 1;
                } else {
                    const double x = beta * dE;
                    if (x < 88.0) {
                        uint32_t rw[4];
                        philox4x32_10(i >> 2, r, gsw, 0x50543031u, k0, k1, rw);
                        if ((double)u32_to_u01(rw[i & 3u]) < exp(-x)) acc = 1;
                    }
                }
                if (acc) {
                    const int8_t sn = (int8_t)-si;
                    sr[i] = sn;
                    e += dE;
                    const float delta = 2.0f * (float)sn;
                    const float fi_save = fr[i];
                    const float *Ji = c->J + (size_t)i * n;
                    uint32_t j = 0u;
                    const float32x4_t vd = vdupq_n_f32(delta);
                    for (; j + 4u <= n; j += 4u) {
                        vst1q_f32(fr + j, vfmaq_f32(vld1q_f32(fr + j), vd,
                                                    vld1q_f32(Ji + j)));
                    }
                    for (; j < n; j++) fr[j] += delta * Ji[j];
                    fr[i] = fi_save;
                }
            }
            if (((gsw + 1u) & 63u) == 0u) {
                double eq = 0.0, el = 0.0;
                for (uint32_t i = 0u; i < n; i++) {
                    const float *Ji = c->J + (size_t)i * n;
                    double acc = 0.0;
                    for (uint32_t j = 0u; j < n; j++) {
                        if (j != i) acc += (double)Ji[j] * (double)sr[j];
                    }
                    const double hv = (double)c->h[i];
                    fr[i] = (float)(acc + hv);
                    const double si = (double)sr[i];
                    eq += si * (acc + (double)Ji[i] * si);
                    el += hv * si;
                }
                e = -0.5 * eq - el;
            }
        }
        c->en[r] = e;
    }
}

static bm_status run_pt_gcd(cvs_state *st)
{
    const uint32_t n = st->pt_d.n, R = st->pt_d.replicas;
    const uint32_t sweeps = st->pt_d.sweeps;
    const uint32_t sw_int = st->pt_d.swap_interval;
    const float *J = (const float *)st->in0[VS_BASE].contents;
    const float *h = (const float *)st->in1[VS_BASE].contents;
    for (uint32_t r = 0u; r < R; r++) {
        st->pt_r2t[r] = r;
        st->pt_t2r[r] = r;
        st->pt_beta_of_rep[r] = st->pt_betas[r];
    }
    pt_base_ctx pc = {n, R, 0u, 0u, st->pt_d.seed, J, h, st->pt_beta_of_rep,
                      st->pt_sp, st->pt_fl, st->pt_en};
    cvs_par(R, CVS_PARTS, pt_base_init_part, &pc);

    const uint32_t k0 = (uint32_t)(st->pt_d.seed & 0xFFFFFFFFull);
    const uint32_t k1 = (uint32_t)(st->pt_d.seed >> 32);
    uint32_t sw = 0u, swap_idx = 0u;
    while (sw < sweeps) {
        const uint32_t step = (sweeps - sw < sw_int) ? (sweeps - sw) : sw_int;
        pc.sw0 = sw;
        pc.sw_cnt = step;
        cvs_par(R, CVS_PARTS, pt_base_epoch_part, &pc);
        sw += step;
        if (sw < sweeps) {
            const uint32_t par = swap_idx & 1u;
            for (uint32_t t = par; t + 1u < R; t += 2u) {
                const uint32_t ra = st->pt_r2t[t], rb = st->pt_r2t[t + 1u];
                const double d = (st->pt_betas[t + 1u] - st->pt_betas[t]) *
                                 (st->pt_en[rb] - st->pt_en[ra]);
                int acc = (d >= 0.0);
                if (!acc && d > -88.0) {
                    uint32_t rw[4];
                    philox4x32_10(t, swap_idx, 0x50545357u, 0u, k0, k1, rw);
                    if ((double)u32_to_u01(rw[0]) < exp(d)) acc = 1;
                }
                if (acc) {
                    st->pt_r2t[t] = rb;
                    st->pt_r2t[t + 1u] = ra;
                    st->pt_t2r[rb] = t;
                    st->pt_t2r[ra] = t + 1u;
                    st->pt_beta_of_rep[rb] = st->pt_betas[t];
                    st->pt_beta_of_rep[ra] = st->pt_betas[t + 1u];
                }
            }
            swap_idx++;
        }
    }
    int8_t *sp_out = (int8_t *)st->out0[VS_BASE].contents;
    float *en_out = (float *)st->out1[VS_BASE].contents;
    for (uint32_t t = 0u; t < R; t++) {
        const uint32_t r = st->pt_r2t[t];
        memcpy(sp_out + (size_t)t * n, st->pt_sp + (size_t)r * n, n);
        en_out[t] = (float)st->pt_en[r];
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// 3. TSP 2-Opt 10-core GCD baseline (zero-malloc)
// ---------------------------------------------------------------------------

static inline float d2_f(float ax, float ay, float bx, float by)
{
    const float dx = ax - bx, dy = ay - by;
    return sqrtf(dx * dx + dy * dy);
}

static void tsp_gcd_part(void *vctx, uint32_t part, uint32_t lo, uint32_t hi)
{
    cvs_state *st = (cvs_state *)vctx;
    const uint32_t n = st->tsp_d.n;
    const uint32_t max_it = st->tsp_d.max_iters;
    const float *coords = (const float *)st->in0[VS_BASE].contents;
    const uint32_t *init_t = (const uint32_t *)st->in1[VS_BASE].contents;
    uint32_t *tours_out = (uint32_t *)st->out0[VS_BASE].contents;
    float *lens_out = (float *)st->out1[VS_BASE].contents;

    const size_t stride = (size_t)n + 1u;
    uint32_t *pi = st->tsp_tour_slot + (size_t)part * stride;
    float *cx = st->tsp_cx_slot + (size_t)part * stride;
    float *cy = st->tsp_cy_slot + (size_t)part * stride;
    float *el = st->tsp_el_slot + (size_t)part * stride;

    for (uint32_t b = lo; b < hi; b++) {
        memcpy(pi, init_t + (size_t)b * n, (size_t)n * sizeof(uint32_t));
        for (uint32_t k = 0u; k < n; k++) {
            const uint32_t c = pi[k];
            cx[k] = coords[2u * c];
            cy[k] = coords[2u * c + 1u];
        }
        cx[n] = cx[0];
        cy[n] = cy[0];
        for (uint32_t k = 0u; k < n; k++) {
            el[k] = d2_f(cx[k], cy[k], cx[k + 1u], cy[k + 1u]);
        }
        for (uint32_t it = 0u; it < max_it; it++) {
            float bg = 0.0f;
            uint32_t bi = UINT32_MAX, bj = UINT32_MAX;
            for (uint32_t i = 0u; i + 2u < n; i++) {
                const float ax = cx[i], ay = cy[i];
                const float bx = cx[i + 1u], by = cy[i + 1u];
                const float ei = el[i];
                const uint32_t j_end = (i == 0u) ? (n - 1u) : n;
                for (uint32_t j = i + 2u; j < j_end; j++) {
                    const float cur = ei + el[j];
                    const float alt = d2_f(ax, ay, cx[j], cy[j]) +
                                      d2_f(bx, by, cx[j + 1u], cy[j + 1u]);
                    const float g = cur - alt;
                    if (g > 1e-6f * cur && g > bg) {
                        bg = g;
                        bi = i;
                        bj = j;
                    }
                }
            }
            if (bi == UINT32_MAX) break;
            for (uint32_t l = bi + 1u, r = bj; l < r; l++, r--) {
                const uint32_t tp = pi[l]; pi[l] = pi[r]; pi[r] = tp;
                const float tx = cx[l]; cx[l] = cx[r]; cx[r] = tx;
                const float ty = cy[l]; cy[l] = cy[r]; cy[r] = ty;
            }
            for (uint32_t l = bi + 1u, r = bj - 1u; l < r; l++, r--) {
                const float te = el[l]; el[l] = el[r]; el[r] = te;
            }
            cx[n] = cx[0];
            cy[n] = cy[0];
            el[bi] = d2_f(cx[bi], cy[bi], cx[bi + 1u], cy[bi + 1u]);
            el[bj] = d2_f(cx[bj], cy[bj], cx[bj + 1u], cy[bj + 1u]);
        }
        memcpy(tours_out + (size_t)b * n, pi, (size_t)n * sizeof(uint32_t));
        double sum = 0.0;
        for (uint32_t k = 0u; k < n; k++) {
            const uint32_t a = pi[k], c = pi[(k + 1u) % n];
            const double dx = (double)coords[2u * a] - (double)coords[2u * c];
            const double dy = (double)coords[2u * a + 1u] - (double)coords[2u * c + 1u];
            sum += hypot(dx, dy);
        }
        lens_out[b] = (float)sum;
    }
}

static bm_status run_tsp_gcd(cvs_state *st)
{
    cvs_par(st->tsp_d.batch, st->tsp_slots, tsp_gcd_part, st);
    return BM_OK;
}

// ---------------------------------------------------------------------------
// 4. LAP Exact Jonker-Volgenant 10-core GCD baseline (zero-malloc)
// ---------------------------------------------------------------------------

static void lap_gcd_part(void *vctx, uint32_t part, uint32_t lo, uint32_t hi)
{
    cvs_state *st = (cvs_state *)vctx;
    const uint32_t n = st->lap_d.n;
    const float *cost = (const float *)st->in0[VS_BASE].contents;
    uint32_t *asg_out = (uint32_t *)st->out0[VS_BASE].contents;
    float *u_out = (float *)st->out1[VS_BASE].contents;
    float *v_out = (float *)st->out2[VS_BASE].contents;
    float *tot_out = (float *)st->out3[VS_BASE].contents;

    double *u = st->lap_dbl_slot + (size_t)part * 3u * n;
    double *v = u + n;
    double *mv = v + n;
    int32_t *r2c = st->lap_int_slot + (size_t)part * 3u * n;
    int32_t *c2r = r2c + n;
    int32_t *pred = c2r + n;
    uint8_t *sr = st->lap_u8_slot + (size_t)part * 2u * n;
    uint8_t *sc = sr + n;

    for (uint32_t b = lo; b < hi; b++) {
        const float *C = cost + (size_t)b * n * n;
        for (uint32_t j = 0u; j < n; j++) {
            v[j] = INFINITY;
            r2c[j] = -1;
            c2r[j] = -1;
        }
        for (uint32_t i = 0u; i < n; i++) {
            const float *row = C + (size_t)i * n;
            double rm = INFINITY;
            for (uint32_t j = 0u; j < n; j++) {
                double val = (double)row[j];
                if (val < rm) rm = val;
            }
            u[i] = rm;
            for (uint32_t j = 0u; j < n; j++) {
                double d = (double)row[j] - rm;
                if (d < v[j]) v[j] = d;
            }
        }
        for (uint32_t i = 0u; i < n; i++) {
            const float *row = C + (size_t)i * n;
            for (uint32_t j = 0u; j < n; j++) {
                if (c2r[j] == -1 && ((double)row[j] - u[i] - v[j]) <= 1e-12) {
                    r2c[i] = (int32_t)j;
                    c2r[j] = (int32_t)i;
                    break;
                }
            }
        }
        for (uint32_t r0 = 0u; r0 < n; r0++) {
            if (r2c[r0] != -1) continue;
            for (uint32_t j = 0u; j < n; j++) {
                mv[j] = INFINITY;
                sc[j] = 0u;
                sr[j] = 0u;
                pred[j] = -1;
            }
            uint32_t i = r0;
            double minVal = 0.0;
            int32_t sink = -1;
            while (sink == -1) {
                sr[i] = 1u;
                const float *row = C + (size_t)i * n;
                const double ui = u[i];
                double best = INFINITY;
                uint32_t bj = 0u;
                for (uint32_t j = 0u; j < n; j++) {
                    if (sc[j]) continue;
                    double rc = (double)row[j] - ui - v[j];
                    if (rc < 0.0) rc = 0.0;
                    double d = minVal + rc;
                    if (d < mv[j]) {
                        mv[j] = d;
                        pred[j] = (int32_t)i;
                    }
                    if (mv[j] < best) {
                        best = mv[j];
                        bj = j;
                    }
                }
                minVal = best;
                sc[bj] = 1u;
                if (c2r[bj] == -1) sink = (int32_t)bj;
                else i = (uint32_t)c2r[bj];
            }
            u[r0] += minVal;
            for (uint32_t r = 0u; r < n; r++) {
                if (sr[r] && r != r0) u[r] += (minVal - mv[r2c[r]]);
            }
            for (uint32_t j = 0u; j < n; j++) {
                if (sc[j]) v[j] -= (minVal - mv[j]);
            }
            int32_t j = sink;
            for (;;) {
                int32_t p = pred[j];
                c2r[j] = p;
                int32_t pj = r2c[p];
                r2c[p] = j;
                if ((uint32_t)p == r0) break;
                j = pj;
            }
        }
        double tot = 0.0;
        for (uint32_t i = 0u; i < n; i++) {
            uint32_t c = (uint32_t)r2c[i];
            asg_out[(size_t)b * n + i] = c;
            u_out[(size_t)b * n + i] = (float)u[i];
            v_out[(size_t)b * n + i] = (float)v[i];
            tot += (double)C[(size_t)i * n + c];
        }
        tot_out[b] = (float)tot;
    }
}

static bm_status run_lap_gcd(cvs_state *st)
{
    cvs_par(st->lap_d.batch, st->lap_slots, lap_gcd_part, st);
    return BM_OK;
}

// ---------------------------------------------------------------------------
// 5. ProbSAT 10-core GCD baseline (zero-malloc)
// ---------------------------------------------------------------------------

static void sat_gcd_part(void *vctx, uint32_t part, uint32_t lo, uint32_t hi)
{
    cvs_state *st = (cvs_state *)vctx;
    const uint32_t N = st->sat_d.n_vars, M = st->sat_d.n_clauses;
    const uint32_t max_flips = st->sat_d.max_flips;
    const uint32_t k0 = (uint32_t)(st->sat_d.seed & 0xFFFFFFFFull);
    const uint32_t k1 = (uint32_t)(st->sat_d.seed >> 32);
    const uint32_t *cp = (const uint32_t *)st->in0[VS_BASE].contents;
    uint8_t *asg_out = (uint8_t *)st->out0[VS_BASE].contents;
    uint32_t *un_out = (uint32_t *)st->out1[VS_BASE].contents;

    uint32_t *sat_cnt = st->sat_u32_slot + (size_t)part * 3u * M;
    uint32_t *ulist = sat_cnt + M;
    uint32_t *upos = ulist + M;

    for (uint32_t r = lo; r < hi; r++) {
        uint8_t *val = asg_out + (size_t)r * N;
        for (uint32_t v = 0u; v < N; v += 4u) {
            uint32_t rw[4];
            philox4x32_10(v >> 2, r, 0u, 0x53415449u, k0, k1, rw);
            for (uint32_t q = 0u; q < 4u && v + q < N; q++) {
                val[v + q] = (uint8_t)(rw[q] & 1u);
            }
        }
        uint32_t nu = 0u;
        for (uint32_t c = 0u; c < M; c++) {
            const uint32_t p0 = cp[c], len = st->sat_clen[c];
            uint32_t cnt = 0u;
            for (uint32_t q = 0u; q < len; q++) {
                const int32_t lit = st->sat_clits[p0 + q];
                const uint32_t v = (uint32_t)(lit > 0 ? lit - 1 : -lit - 1);
                if ((lit > 0 && val[v]) || (lit < 0 && !val[v])) cnt++;
            }
            sat_cnt[c] = cnt;
            if (cnt == 0u) {
                upos[c] = nu;
                ulist[nu++] = c;
            } else {
                upos[c] = UINT32_MAX;
            }
        }
        uint32_t flips = 0u;
        while (nu > 0u && flips < max_flips) {
            uint32_t rw[4];
            philox4x32_10(flips, r, 0x53415446u, 0u, k0, k1, rw);
            const uint32_t cl = ulist[mulhi_u32(rw[0], nu)];
            const uint32_t p0 = cp[cl], len = st->sat_clen[cl];
            float ws[8];
            float sw = 0.0f;
            for (uint32_t q = 0u; q < len; q++) {
                const int32_t lit = st->sat_clits[p0 + q];
                const uint32_t v = (uint32_t)(lit > 0 ? lit - 1 : -lit - 1);
                const uint32_t li = (v << 1) | val[v];
                uint32_t brk = 0u;
                for (uint32_t t = st->sat_optr[li]; t < st->sat_optr[li + 1u]; t++) {
                    if (sat_cnt[st->sat_ocls[t]] == 1u) brk++;
                }
                const float w = brk < 64u ? st->sat_wtab[brk]
                                          : powf(1.0f + (float)brk, -2.3f);
                ws[q] = w;
                sw += w;
            }
            const float tgt = u32_to_u01(rw[1]) * sw;
            float acc = 0.0f;
            uint32_t pick = len - 1u;
            for (uint32_t q = 0u; q < len; q++) {
                acc += ws[q];
                if (acc >= tgt) {
                    pick = q;
                    break;
                }
            }
            const int32_t clit = st->sat_clits[p0 + pick];
            const uint32_t cv = (uint32_t)(clit > 0 ? clit - 1 : -clit - 1);
            const uint32_t ob = val[cv], nb = ob ^ 1u;
            val[cv] = (uint8_t)nb;
            const uint32_t ntl = (cv << 1) | nb, nfl = (cv << 1) | ob;
            for (uint32_t t = st->sat_optr[ntl]; t < st->sat_optr[ntl + 1u]; t++) {
                const uint32_t c = st->sat_ocls[t];
                if (sat_cnt[c]++ == 0u) {
                    const uint32_t pos = upos[c];
                    const uint32_t lc = ulist[--nu];
                    ulist[pos] = lc;
                    upos[lc] = pos;
                    upos[c] = UINT32_MAX;
                }
            }
            for (uint32_t t = st->sat_optr[nfl]; t < st->sat_optr[nfl + 1u]; t++) {
                const uint32_t c = st->sat_ocls[t];
                if (--sat_cnt[c] == 0u) {
                    upos[c] = nu;
                    ulist[nu++] = c;
                }
            }
            flips++;
        }
        un_out[r] = nu;
    }
}

static bm_status run_sat_gcd(cvs_state *st)
{
    cvs_par(st->sat_d.replicas, st->sat_slots, sat_gcd_part, st);
    return BM_OK;
}

// ---------------------------------------------------------------------------
// 6. Max-Flow / Min-Cut baselines (10-core GCD Dinic AND HLPP Push-Relabel)
// ---------------------------------------------------------------------------

// Iterative Dinic blocking-flow DFS (safe against 512 KiB GCD worker stacks).
static double dinic_blocking_iter(uint32_t s, uint32_t t, const uint32_t *head,
                                  mf_arc_b *arcs, const int32_t *lvl,
                                  uint32_t *it, uint32_t *stk_u,
                                  uint32_t *stk_a, float *stk_p)
{
    double total = 0.0;
    for (;;) {
        uint32_t sp = 0u;
        stk_u[0] = s;
        stk_p[0] = 1e30f;
        int found = 0;
        for (;;) {
            const uint32_t u = stk_u[sp];
            if (u == t) {
                found = 1;
                break;
            }
            const uint32_t a_end = head[u + 1u];
            uint32_t a = it[u];
            int adv = 0;
            for (; a < a_end; a++) {
                mf_arc_b *e = &arcs[a];
                if (e->cap > 1e-12f && lvl[e->to] == lvl[u] + 1) {
                    it[u] = a;
                    stk_a[sp] = a;
                    const float np = stk_p[sp] < e->cap ? stk_p[sp] : e->cap;
                    sp++;
                    stk_u[sp] = e->to;
                    stk_p[sp] = np;
                    adv = 1;
                    break;
                }
            }
            if (!adv) {
                it[u] = a_end;
                if (sp == 0u) break;
                sp--;
                it[stk_u[sp]]++;
            }
        }
        if (!found) break;
        const float pushed = stk_p[sp];
        if (pushed <= 0.0f) break;
        for (uint32_t k = 0u; k < sp; k++) {
            mf_arc_b *e = &arcs[stk_a[k]];
            e->cap -= pushed;
            arcs[e->rev].cap += pushed;
        }
        total += (double)pushed;
    }
    return total;
}

static void mf_dinic_part(void *vctx, uint32_t part, uint32_t lo, uint32_t hi)
{
    cvs_state *st = (cvs_state *)vctx;
    const uint32_t V = st->mf_d.n_verts, E = st->mf_d.n_edges;
    const uint32_t s = st->mf_d.source, t = st->mf_d.sink;
    const float *caps = (const float *)st->in2[VS_BASE].contents;
    float *fls = (float *)st->out0[VS_BASE].contents;
    float *mfs = (float *)st->out1[VS_BASE].contents;
    uint8_t *cuts = (uint8_t *)st->out2[VS_BASE].contents;

    mf_arc_b *arcs = st->mf_arcs_slot + (size_t)part * st->mf_narcs;
    int32_t *lvl = st->mf_lvl_slot + (size_t)part * V;
    uint32_t *it = st->mf_it_slot + (size_t)part * V;
    uint32_t *q = st->mf_q_slot + (size_t)part * V;
    uint32_t *stk_u = st->mf_stku_slot + (size_t)part * V;
    uint32_t *stk_a = st->mf_stka_slot + (size_t)part * V;
    float *stk_p = st->mf_stkp_slot + (size_t)part * V;

    for (uint32_t b = lo; b < hi; b++) {
        memcpy(arcs, st->mf_arcs_tmpl, (size_t)st->mf_narcs * sizeof(mf_arc_b));
        const float *cb = caps + (size_t)b * E;
        for (uint32_t e = 0u; e < E; e++) {
            const uint32_t fa = st->mf_e2a[e];
            if (fa != UINT32_MAX) arcs[fa].cap = cb[e];
        }
        double flow = 0.0;
        for (;;) {
            for (uint32_t u = 0u; u < V; u++) lvl[u] = -1;
            lvl[s] = 0;
            uint32_t qh = 0u, qt = 0u;
            q[qt++] = s;
            while (qh < qt) {
                uint32_t u = q[qh++];
                for (uint32_t a = st->mf_head[u]; a < st->mf_head[u + 1u]; a++) {
                    if (arcs[a].cap > 1e-12f && lvl[arcs[a].to] == -1) {
                        lvl[arcs[a].to] = lvl[u] + 1;
                        q[qt++] = arcs[a].to;
                    }
                }
            }
            if (lvl[t] == -1) break;
            memcpy(it, st->mf_head, (size_t)V * sizeof(uint32_t));
            flow += dinic_blocking_iter(s, t, st->mf_head, arcs, lvl, it, stk_u,
                                        stk_a, stk_p);
        }
        float *fb = fls + (size_t)b * E;
        for (uint32_t e = 0u; e < E; e++) {
            const uint32_t fa = st->mf_e2a[e];
            fb[e] = (fa == UINT32_MAX) ? 0.0f : arcs[arcs[fa].rev].cap;
        }
        mfs[b] = (float)flow;
        uint8_t *cm = cuts + (size_t)b * V;
        for (uint32_t u = 0u; u < V; u++) cm[u] = lvl[u] != -1 ? 1u : 0u;
    }
}

static bm_status run_mf_dinic(cvs_state *st)
{
    cvs_par(st->mf_d.batch, st->mf_slots, mf_dinic_part, st);
    return BM_OK;
}

static bm_status run_mf_pr(cvs_state *st)
{
    // Pure CPU 10-core HLPP Push-Relabel baseline (same algorithm family as GPU).
    return bm_cpu_comb_maxflow_f32(
        &st->mf_d, (const uint32_t *)st->in0[VS_BASE].contents,
        (const uint32_t *)st->in1[VS_BASE].contents,
        (const float *)st->in2[VS_BASE].contents,
        (float *)st->out0[VS_BASE].contents,
        (float *)st->out1[VS_BASE].contents,
        (uint8_t *)st->out2[VS_BASE].contents, NULL, NULL);
}

// ---------------------------------------------------------------------------
// Dispatch helpers, verification, corruption, and sampling
// ---------------------------------------------------------------------------

static bm_status run_ours_once(cvs_state *st)
{
    switch (st->which) {
    case CVS_SB:
        return bm_gpu_comb_sb_f32(
            st->ctx, &st->sb_d, (__bridge void *)st->in0[VS_OURS],
            (__bridge void *)st->in1[VS_OURS], (__bridge void *)st->out0[VS_OURS],
            (__bridge void *)st->out1[VS_OURS], NULL, NULL, NULL, NULL);
    case CVS_PT:
        return bm_gpu_comb_pt_f32(
            st->ctx, &st->pt_d, (__bridge void *)st->in0[VS_OURS],
            (__bridge void *)st->in1[VS_OURS], NULL,
            (__bridge void *)st->out0[VS_OURS],
            (__bridge void *)st->out1[VS_OURS], NULL, NULL, NULL, NULL, NULL);
    case CVS_TSP:
        return bm_gpu_comb_tsp_2opt_f32(
            st->ctx, &st->tsp_d, (__bridge void *)st->in0[VS_OURS],
            (__bridge void *)st->in1[VS_OURS], (__bridge void *)st->out0[VS_OURS],
            (__bridge void *)st->out1[VS_OURS], NULL, NULL, NULL, NULL);
    case CVS_LAP:
        return bm_gpu_comb_lap_f32(
            st->ctx, &st->lap_d, (__bridge void *)st->in0[VS_OURS],
            (__bridge void *)st->out0[VS_OURS], (__bridge void *)st->out1[VS_OURS],
            (__bridge void *)st->out2[VS_OURS], (__bridge void *)st->out3[VS_OURS],
            NULL, NULL);
    case CVS_SAT:
        return bm_gpu_comb_sat_u32(
            st->ctx, &st->sat_d, (__bridge void *)st->in0[VS_OURS],
            (__bridge void *)st->in1[VS_OURS], (__bridge void *)st->out0[VS_OURS],
            (__bridge void *)st->out1[VS_OURS], NULL, NULL, NULL, NULL, NULL);
    case CVS_MF:
        return bm_gpu_comb_maxflow_f32(
            st->ctx, &st->mf_d, (__bridge void *)st->in0[VS_OURS],
            (__bridge void *)st->in1[VS_OURS], (__bridge void *)st->in2[VS_OURS],
            (__bridge void *)st->out0[VS_OURS], (__bridge void *)st->out1[VS_OURS],
            (__bridge void *)st->out2[VS_OURS], NULL, NULL);
    }
    return BM_ERR_ARG;
}

static bm_status run_base_cand(cvs_state *st, cvs_cand c, int use_ev)
{
    switch (st->which) {
    case CVS_SB:
        if (c == CC_CBLAS_GCD) return run_sb_cblas(st);
        if (c == CC_MPSG_EX_L1) return run_sb_mpsgraph(st, 1, use_ev);
        if (c == CC_MPSG_EX_L0) return run_sb_mpsgraph(st, 0, use_ev);
        return BM_ERR_ARG;
    case CVS_PT:
        return run_pt_gcd(st);
    case CVS_TSP:
        return run_tsp_gcd(st);
    case CVS_LAP:
        return run_lap_gcd(st);
    case CVS_SAT:
        return run_sat_gcd(st);
    case CVS_MF:
        return (c == CC_MF_DINIC) ? run_mf_dinic(st) : run_mf_pr(st);
    }
    return BM_ERR_ARG;
}

static const char *cand_label(cvs_cand c, cvs_case w)
{
    switch (c) {
    case CC_GCD:
        if (w == CVS_PT) return "gcd.10T.neon";
        if (w == CVS_TSP) return "gcd.10T.2opt";
        if (w == CVS_LAP) return "gcd.10T.jv";
        if (w == CVS_SAT) return "gcd.10T.probsat";
        return "gcd.10T";
    case CC_CBLAS_GCD: return "cblas_sgemm+gcd.10T";
    case CC_MPSG_EX_L1: return "mpsg.exL1";
    case CC_MPSG_EX_L0: return "mpsg.exL0";
    case CC_MF_DINIC: return "gcd.dinic";
    case CC_MF_PR: return "gcd.hlpp";
    }
    return "?";
}

static void zero_side_output(cvs_state *st, int side)
{
    if (st->out0[side] != nil) memset(st->out0[side].contents, 0, st->out0[side].length);
    if (st->out1[side] != nil) memset(st->out1[side].contents, 0, st->out1[side].length);
    if (st->out2[side] != nil) memset(st->out2[side].contents, 0, st->out2[side].length);
    if (st->out3[side] != nil) memset(st->out3[side].contents, 0, st->out3[side].length);
}

static void corrupt_side(cvs_state *st, int side)
{
    switch (st->which) {
    case CVS_SB:
    case CVS_PT:
    case CVS_TSP:
    case CVS_MF:
        ((float *)st->out1[side].contents)[0] = NAN;
        break;
    case CVS_LAP:
        ((float *)st->out3[side].contents)[0] = NAN;
        break;
    case CVS_SAT:
        ((uint32_t *)st->out1[side].contents)[0] ^= 1u;
        break;
    }
}

static int verify_side(const cvs_state *st, int side, char *txt, size_t txt_sz)
{
    switch (st->which) {
    case CVS_SB:
    case CVS_PT: {
        const uint32_t n = (st->which == CVS_SB) ? st->sb_d.n : st->pt_d.n;
        const uint32_t R = (st->which == CVS_SB) ? st->sb_d.replicas : st->pt_d.replicas;
        const float *J = (const float *)st->in0[side].contents;
        const float *h = (const float *)st->in1[side].contents;
        const int8_t *sp = (const int8_t *)st->out0[side].contents;
        const float *en = (const float *)st->out1[side].contents;
        int bad_spin = 0, bad_nf = 0;
        double max_rel = 0.0;
        for (uint32_t r = 0u; r < R; r++) {
            if (!isfinite(en[r])) bad_nf++;
            const int8_t *sr = sp + (size_t)r * n;
            for (uint32_t i = 0u; i < n; i++) {
                if (sr[i] != (int8_t)-1 && sr[i] != (int8_t)1) bad_spin++;
            }
            if (r < 8u || r == R - 1u) {
                double eq = 0.0, el = 0.0;
                for (uint32_t i = 0u; i < n; i++) {
                    const float *Ji = J + (size_t)i * n;
                    double row = 0.0;
                    for (uint32_t j = 0u; j < n; j++) row += (double)Ji[j] * (double)sr[j];
                    eq += (double)sr[i] * row;
                    el += (double)h[i] * (double)sr[i];
                }
                const double ex = -0.5 * eq - el;
                const double rel = fabs((double)en[r] - ex) / fmax(fabs(ex), 1.0);
                if (rel > max_rel) max_rel = rel;
            }
        }
        snprintf(txt, txt_sz, "R=%u bad_spin=%d nonfin=%d max_E_rel=%.2e", R,
                 bad_spin, bad_nf, max_rel);
        return bad_spin == 0 && bad_nf == 0 && max_rel <= 5e-4;
    }
    case CVS_TSP: {
        const uint32_t n = st->tsp_d.n, B = st->tsp_d.batch;
        const float *coords = (const float *)st->in0[side].contents;
        const uint32_t *init_t = (const uint32_t *)st->in1[side].contents;
        const uint32_t *tours = (const uint32_t *)st->out0[side].contents;
        const float *lens = (const float *)st->out1[side].contents;
        uint8_t *seen = (uint8_t *)malloc(n);
        if (seen == NULL) return 0;
        int bad_perm = 0, bad_mono = 0, bad_nf = 0;
        double max_rel = 0.0;
        for (uint32_t b = 0u; b < B; b++) {
            if (!isfinite(lens[b])) bad_nf++;
            const uint32_t *tb = tours + (size_t)b * n;
            memset(seen, 0, n);
            for (uint32_t i = 0u; i < n; i++) {
                if (tb[i] >= n || seen[tb[i]]) { bad_perm++; break; }
                seen[tb[i]] = 1u;
            }
            if (b < 16u || b == B - 1u) {
                double ex = 0.0, il = 0.0;
                const uint32_t *itb = init_t + (size_t)b * n;
                for (uint32_t i = 0u; i < n; i++) {
                    uint32_t u = tb[i], v = tb[(i + 1u) % n];
                    ex += hypot((double)coords[2u * u] - (double)coords[2u * v],
                                (double)coords[2u * u + 1u] - (double)coords[2u * v + 1u]);
                    uint32_t iu = itb[i], iv = itb[(i + 1u) % n];
                    il += hypot((double)coords[2u * iu] - (double)coords[2u * iv],
                                (double)coords[2u * iu + 1u] - (double)coords[2u * iv + 1u]);
                }
                if (ex > il * 1.0001 + 1e-6) bad_mono++;
                const double rel = fabs((double)lens[b] - ex) / fmax(ex, 1e-12);
                if (rel > max_rel) max_rel = rel;
            }
        }
        free(seen);
        snprintf(txt, txt_sz, "B=%u bad_perm=%d mono=%d nonfin=%d rel=%.2e", B,
                 bad_perm, bad_mono, bad_nf, max_rel);
        return bad_perm == 0 && bad_mono == 0 && bad_nf == 0 && max_rel <= 5e-4;
    }
    case CVS_LAP: {
        const uint32_t n = st->lap_d.n, B = st->lap_d.batch;
        const float *cost = (const float *)st->in0[side].contents;
        const uint32_t *asg = (const uint32_t *)st->out0[side].contents;
        const float *u_all = (const float *)st->out1[side].contents;
        const float *v_all = (const float *)st->out2[side].contents;
        const float *tot = (const float *)st->out3[side].contents;
        uint8_t *seen = (uint8_t *)malloc(n);
        if (seen == NULL) return 0;
        int bad_perm = 0, bad_nf = 0;
        double max_viol = 0.0, max_gap = 0.0, max_trel = 0.0;
        for (uint32_t b = 0u; b < B; b++) {
            if (!isfinite(tot[b])) bad_nf++;
            const uint32_t *pi = asg + (size_t)b * n;
            memset(seen, 0, n);
            for (uint32_t i = 0u; i < n; i++) {
                if (pi[i] >= n || seen[pi[i]]) { bad_perm++; break; }
                seen[pi[i]] = 1u;
            }
            if (b < 16u || b == B - 1u) {
                const float *C = cost + (size_t)b * n * n;
                const float *u = u_all + (size_t)b * n;
                const float *v = v_all + (size_t)b * n;
                double primal = 0.0, dual = 0.0, mc = 1.0;
                for (uint32_t i = 0u; i < n; i++) {
                    primal += (double)C[(size_t)i * n + pi[i]];
                    dual += (double)u[i] + (double)v[i];
                    for (uint32_t j = 0u; j < n; j++) {
                        double c = (double)C[(size_t)i * n + j];
                        if (fabs(c) > mc) mc = fabs(c);
                        double viol = ((double)u[i] + (double)v[j] - c) / mc;
                        if (viol > max_viol) max_viol = viol;
                    }
                }
                double gap = fabs(primal - dual) / ((double)n * mc);
                double trel = fabs((double)tot[b] - primal) / fmax(fabs(primal), mc);
                if (gap > max_gap) max_gap = gap;
                if (trel > max_trel) max_trel = trel;
            }
        }
        free(seen);
        snprintf(txt, txt_sz, "B=%u perm=%d nf=%d feas=%.2e gap=%.2e", B,
                 bad_perm, bad_nf, max_viol, max_gap);
        return bad_perm == 0 && bad_nf == 0 && max_viol <= 5e-4 &&
               max_gap <= 5e-4 && max_trel <= 5e-4;
    }
    case CVS_SAT: {
        const uint32_t N = st->sat_d.n_vars, M = st->sat_d.n_clauses;
        const uint32_t R = st->sat_d.replicas;
        const uint32_t *cp = (const uint32_t *)st->in0[side].contents;
        const int32_t *cl = (const int32_t *)st->in1[side].contents;
        const uint8_t *asg = (const uint8_t *)st->out0[side].contents;
        const uint32_t *un = (const uint32_t *)st->out1[side].contents;
        uint32_t bad_val = 0u, mismatch = 0u, best_u = UINT32_MAX;
        for (uint32_t r = 0u; r < R; r++) {
            const uint8_t *a = asg + (size_t)r * N;
            for (uint32_t v = 0u; v < N; v++) if (a[v] > 1u) bad_val++;
            uint32_t eu = 0u;
            for (uint32_t c = 0u; c < M; c++) {
                int sat = 0;
                for (uint32_t k = cp[c]; k < cp[c + 1u]; k++) {
                    const int32_t lit = cl[k];
                    const uint32_t v = (uint32_t)(lit > 0 ? lit - 1 : -lit - 1);
                    if ((lit > 0 && a[v]) || (lit < 0 && !a[v])) { sat = 1; break; }
                }
                if (!sat) eu++;
            }
            if (eu != un[r]) mismatch++;
            if (eu < best_u) best_u = eu;
        }
        snprintf(txt, txt_sz, "R=%u bad_val=%u mismatch=%u best_unsat=%u", R,
                 bad_val, mismatch, best_u);
        return bad_val == 0u && mismatch == 0u;
    }
    case CVS_MF: {
        const uint32_t V = st->mf_d.n_verts, E = st->mf_d.n_edges, B = st->mf_d.batch;
        const uint32_t s = st->mf_d.source, t = st->mf_d.sink;
        const uint32_t *rp = (const uint32_t *)st->in0[side].contents;
        const uint32_t *ci = (const uint32_t *)st->in1[side].contents;
        const float *caps = (const float *)st->in2[side].contents;
        const float *fls = (const float *)st->out0[side].contents;
        const float *mfs = (const float *)st->out1[side].contents;
        const uint8_t *cuts = (const uint8_t *)st->out2[side].contents;
        double *net = (double *)malloc((size_t)V * sizeof(double));
        if (net == NULL) return 0;
        int bad_nf = 0, bad_bnd = 0, bad_cut = 0;
        double max_cons = 0.0, max_cut_rel = 0.0, sum_mf = 0.0;
        for (uint32_t b = 0u; b < B; b++) {
            if (!isfinite(mfs[b]) || mfs[b] < 0.0f) bad_nf++;
            sum_mf += (double)mfs[b];
            if (b < 4u || b == B - 1u) {
                const float *cb = caps + (size_t)b * E;
                const float *fb = fls + (size_t)b * E;
                const uint8_t *cm = cuts + (size_t)b * V;
                const double ref = fmax((double)mfs[b], 1.0);
                memset(net, 0, (size_t)V * sizeof(double));
                for (uint32_t u = 0u; u < V; u++) {
                    for (uint32_t e = rp[u]; e < rp[u + 1u]; e++) {
                        double f = (double)fb[e], c = (double)cb[e];
                        if (!isfinite(f) || f < -1e-5 * ref || f > c + 1e-4 * ref) {
                            bad_bnd++;
                        }
                        net[u] += f;
                        net[ci[e]] -= f;
                    }
                }
                for (uint32_t u = 0u; u < V; u++) {
                    if (u == s || u == t) continue;
                    double v = fabs(net[u]) / ref;
                    if (v > max_cons) max_cons = v;
                }
                double c_out = fabs(net[s] - (double)mfs[b]) / ref;
                double c_in = fabs((-net[t]) - (double)mfs[b]) / ref;
                if (c_out > max_cons) max_cons = c_out;
                if (c_in > max_cons) max_cons = c_in;
                if (cm[s] != 1u || cm[t] != 0u) bad_cut++;
                double cut_cap = 0.0;
                for (uint32_t u = 0u; u < V; u++) {
                    if (!cm[u]) continue;
                    for (uint32_t e = rp[u]; e < rp[u + 1u]; e++) {
                        if (!cm[ci[e]]) cut_cap += (double)cb[e];
                    }
                }
                double cr = fabs(cut_cap - (double)mfs[b]) / ref;
                if (cr > max_cut_rel) max_cut_rel = cr;
            }
        }
        free(net);
        double ref_rel = (st->mf_ref_sum > 0.0)
                             ? fabs(sum_mf - st->mf_ref_sum) / st->mf_ref_sum
                             : 0.0;
        snprintf(txt, txt_sz, "B=%u nf=%d bnd=%d cons=%.2e cut=%.2e ref=%.2e",
                 B, bad_nf, bad_bnd, max_cons, max_cut_rel, ref_rel);
        return bad_nf == 0 && bad_bnd == 0 && bad_cut == 0 &&
               max_cons <= 1e-3 && max_cut_rel <= 1e-3 && ref_rel <= 1e-3;
    }
    }
    return 0;
}

static bm_status trial_base(cvs_state *st, cvs_cand c, int use_ev,
                            double *med_ns)
{
    const uint64_t t_warm0 = bm_cpu_now_ns();
    do {
        const bm_status s = run_base_cand(st, c, use_ev);
        if (s != BM_OK) return s;
    } while (bm_cpu_now_ns() - t_warm0 < CVS_TRIAL_WARM_NS);
    double samples[CVS_TRIAL_SAMPLES];
    for (int i = 0; i < CVS_TRIAL_SAMPLES; i++) {
        const uint64_t t0 = bm_cpu_now_ns();
        const bm_status s = run_base_cand(st, c, use_ev);
        const uint64_t t1 = bm_cpu_now_ns();
        if (s != BM_OK) return s;
        samples[i] = (double)(t1 - t0);
    }
    *med_ns = median_double(samples, CVS_TRIAL_SAMPLES);
    return BM_OK;
}

static bm_status cvs_sample(void *vstate, int side, uint32_t calls,
                            uint64_t *ns)
{
    cvs_state *st = (cvs_state *)vstate;
    const uint64_t t0 = bm_cpu_now_ns();
    for (uint32_t c = 0u; c < calls; c++) {
        const bm_status s = side == VS_OURS
                                ? run_ours_once(st)
                                : run_base_cand(st, st->base_cand, st->base_event);
        if (s != BM_OK) return s;
    }
    *ns = bm_cpu_now_ns() - t0;
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Prepare
// ---------------------------------------------------------------------------

bm_status vs_comb_prepare(const vs_request *request, vs_pair *pair,
                          char *message, size_t message_size)
{
    @autoreleasepool {
        if (request == NULL || pair == NULL || request->name == NULL) {
            return BM_ERR_ARG;
        }
        memset(pair, 0, sizeof *pair);
        const char *nm = request->name;
        cvs_case which;
        int want_dims = 2;
        if (strcmp(nm, "comb.hetero.sb_qubo.f32") == 0) {
            which = CVS_SB;
            want_dims = 3;
        } else if (strcmp(nm, "comb.hetero.pt_ising.f32") == 0) {
            which = CVS_PT;
            want_dims = 3;
        } else if (strcmp(nm, "comb.hetero.tsp_2opt.f32") == 0) {
            which = CVS_TSP;
            want_dims = 2;
        } else if (strcmp(nm, "comb.hetero.lap_exact.f32") == 0) {
            which = CVS_LAP;
            want_dims = 2;
        } else if (strcmp(nm, "comb.hetero.probsat.u32") == 0) {
            which = CVS_SAT;
            want_dims = 3;
        } else if (strcmp(nm, "gpu.comb.maxflow.f32") == 0) {
            which = CVS_MF;
            want_dims = 2;
        } else {
            snprintf(message, message_size, "unknown comb vs case: %s", nm);
            return BM_ERR_ARG;
        }

        if (request->dim_count != want_dims) {
            snprintf(message, message_size, "%s expects %d dims, got %d", nm,
                     want_dims, request->dim_count);
            return BM_ERR_RANGE;
        }
        for (int i = 0; i < want_dims; i++) {
            if (request->dims[i] == 0u ||
                request->dims[i] > (uint64_t)UINT32_MAX - 1u) {
                snprintf(message, message_size, "%s: dim[%d] out of range", nm,
                         i);
                return BM_ERR_RANGE;
            }
        }

        bm_status status = open_cvs_metal(message, message_size);
        if (status != BM_OK) return status;

        cvs_state *st = (cvs_state *)calloc(1u, sizeof(cvs_state));
        if (st == NULL) return BM_ERR_MEMORY;
        st->which = which;
        st->corrupt = request->corrupt;
        st->d0 = (uint32_t)request->dims[0];
        st->d1 = (uint32_t)request->dims[1];
        st->d2 = want_dims >= 3 ? (uint32_t)request->dims[2] : 1u;

        double flops = 0.0;
        uint64_t mem_need = 0ull;
        uint64_t rs = 0x158CAFEBABE12345ull;

        switch (which) {
        case CVS_SB: {
            const uint32_t n = st->d0, R = st->d1, T = st->d2;
            st->sb_d = (bm_comb_sb_desc){.n = n, .replicas = R, .steps = T,
                                         .variant = BM_COMB_SB_BALLISTIC,
                                         .dt = 0.7f, .a0 = 1.0f, .c0 = 0.0f,
                                         .seed = 15801ull, .flags = 0u};
            if (bm_comb_sb_desc_check(&st->sb_d) != BM_OK) {
                return cvs_fail(st, BM_ERR_RANGE, message, message_size, nm,
                                "invalid SB dimensions");
            }
            const uint64_t jb = (uint64_t)n * n * 4ull;
            const uint64_t hb = (uint64_t)n * 4ull;
            const uint64_t sb = (uint64_t)R * n;
            const uint64_t eb = (uint64_t)R * 4ull;
            const uint64_t nr4 = (uint64_t)n * R * 4ull;
            mem_need = 2ull * (jb + hb + sb + eb) + 10ull * nr4;
            if (mem_need > CVS_MAX_MEM_BYTES) {
                return cvs_fail(st, BM_ERR_ARG, message, message_size, nm,
                                "exceeds 6 GiB memory cap");
            }
            for (int s = 0; s < 2; s++) {
                st->in0[s] = new_cvs_shared(jb);
                st->in1[s] = new_cvs_shared(hb);
                st->out0[s] = new_cvs_shared(sb);
                st->out1[s] = new_cvs_shared(eb);
                if (!st->in0[s] || !st->in1[s] || !st->out0[s] || !st->out1[s]) {
                    return cvs_fail(st, BM_ERR_MEMORY, message, message_size, nm,
                                    "Metal buffer allocation failed");
                }
            }
            st->sb_y0 = (float *)malloc((size_t)nr4);
            st->sb_x = (float *)malloc((size_t)nr4);
            st->sb_y = (float *)malloc((size_t)nr4);
            st->sb_u = (float *)malloc((size_t)nr4);
            if (!st->sb_y0 || !st->sb_x || !st->sb_y || !st->sb_u) {
                return cvs_fail(st, BM_ERR_MEMORY, message, message_size, nm,
                                "OOM allocating SB workspace");
            }
            float *J0 = (float *)st->in0[VS_OURS].contents;
            float *h0 = (float *)st->in1[VS_OURS].contents;
            double sum_sq = 0.0;
            for (uint32_t i = 0u; i < n; i++) {
                J0[(size_t)i * n + i] = 0.0f;
                for (uint32_t j = i + 1u; j < n; j++) {
                    float v = (float)(2.0 * rng_u01(&rs) - 1.0) / sqrtf((float)n);
                    J0[(size_t)i * n + j] = v;
                    J0[(size_t)j * n + i] = v;
                    sum_sq += 2.0 * (double)v * (double)v;
                }
                h0[i] = (float)(0.25 * (2.0 * rng_u01(&rs) - 1.0));
            }
            memcpy(st->in0[VS_BASE].contents, J0, (size_t)jb);
            memcpy(st->in1[VS_BASE].contents, h0, (size_t)hb);
            const double mean_sq = (n > 1u) ? (sum_sq / ((double)n * (double)(n - 1u))) : 1.0;
            st->sb_c0_eff = (mean_sq > 0.0) ? (float)(0.5 / sqrt(mean_sq * (double)n)) : 0.5f;
            const uint32_t k0 = (uint32_t)(st->sb_d.seed & 0xFFFFFFFFull);
            const uint32_t k1 = (uint32_t)(st->sb_d.seed >> 32);
            for (uint32_t i = 0u; i < n; i++) {
                for (uint32_t r = 0u; r < R; r++) {
                    uint32_t rw[4];
                    philox4x32_10(i, r, 0x53423031u, 0u, k0, k1, rw);
                    st->sb_y0[(size_t)i * R + r] = 0.2f * u32_to_u01(rw[0]) - 0.1f;
                }
            }
            st->sb_gr = make_sb_mpsgraph(n, R, T, st->sb_d.dt, st->sb_d.a0,
                                         st->sb_c0_eff, st->in0[VS_BASE],
                                         st->in1[VS_BASE], st->out1[VS_BASE]);
            st->total_bytes = jb + hb + sb + eb;
            flops = 2.0 * (double)n * (double)n * (double)R * (double)(T + 1u);
            break;
        }
        case CVS_PT: {
            const uint32_t n = st->d0, R = st->d1, T = st->d2;
            st->pt_d = (bm_comb_pt_desc){.n = n, .replicas = R, .sweeps = T,
                                         .swap_interval = 20u, .beta_min = 0.1f,
                                         .beta_max = 1.5f, .seed = 15802ull,
                                         .flags = 0u};
            if (bm_comb_pt_desc_check(&st->pt_d) != BM_OK) {
                return cvs_fail(st, BM_ERR_RANGE, message, message_size, nm,
                                "invalid PT dimensions");
            }
            const uint64_t jb = (uint64_t)n * n * 4ull;
            const uint64_t hb = (uint64_t)n * 4ull;
            const uint64_t sb = (uint64_t)R * n;
            const uint64_t eb = (uint64_t)R * 4ull;
            mem_need = 2ull * (jb + hb + sb + eb) + (uint64_t)R * n * 6ull;
            if (mem_need > CVS_MAX_MEM_BYTES) {
                return cvs_fail(st, BM_ERR_ARG, message, message_size, nm,
                                "exceeds 6 GiB memory cap");
            }
            for (int s = 0; s < 2; s++) {
                st->in0[s] = new_cvs_shared(jb);
                st->in1[s] = new_cvs_shared(hb);
                st->out0[s] = new_cvs_shared(sb);
                st->out1[s] = new_cvs_shared(eb);
                if (!st->in0[s] || !st->in1[s] || !st->out0[s] || !st->out1[s]) {
                    return cvs_fail(st, BM_ERR_MEMORY, message, message_size, nm,
                                    "Metal buffer allocation failed");
                }
            }
            st->pt_sp = (int8_t *)malloc((size_t)sb);
            st->pt_fl = (float *)malloc((size_t)R * n * sizeof(float));
            st->pt_betas = (double *)malloc((size_t)R * sizeof(double));
            st->pt_beta_of_rep = (double *)malloc((size_t)R * sizeof(double));
            st->pt_en = (double *)malloc((size_t)R * sizeof(double));
            st->pt_r2t = (uint32_t *)malloc((size_t)R * sizeof(uint32_t));
            st->pt_t2r = (uint32_t *)malloc((size_t)R * sizeof(uint32_t));
            if (!st->pt_sp || !st->pt_fl || !st->pt_betas || !st->pt_beta_of_rep ||
                !st->pt_en || !st->pt_r2t || !st->pt_t2r) {
                return cvs_fail(st, BM_ERR_MEMORY, message, message_size, nm,
                                "OOM allocating PT workspace");
            }
            float *J0 = (float *)st->in0[VS_OURS].contents;
            float *h0 = (float *)st->in1[VS_OURS].contents;
            for (uint32_t i = 0u; i < n; i++) {
                J0[(size_t)i * n + i] = 0.0f;
                for (uint32_t j = i + 1u; j < n; j++) {
                    float v = (float)(2.0 * rng_u01(&rs) - 1.0) / sqrtf((float)n);
                    J0[(size_t)i * n + j] = v;
                    J0[(size_t)j * n + i] = v;
                }
                h0[i] = (float)(0.2 * (2.0 * rng_u01(&rs) - 1.0));
            }
            memcpy(st->in0[VS_BASE].contents, J0, (size_t)jb);
            memcpy(st->in1[VS_BASE].contents, h0, (size_t)hb);
            const double rat = (R > 1u) ? log((double)st->pt_d.beta_max / (double)st->pt_d.beta_min) : 0.0;
            for (uint32_t r = 0u; r < R; r++) {
                st->pt_betas[r] = (R > 1u)
                                      ? (double)st->pt_d.beta_min * exp(rat * ((double)r / (double)(R - 1u)))
                                      : (double)st->pt_d.beta_min;
            }
            st->total_bytes = jb + hb + sb + eb;
            flops = 2.0 * (double)n * (double)n * (double)R * (double)T * 0.35;
            break;
        }
        case CVS_TSP: {
            const uint32_t n = st->d0, B = st->d1;
            const uint32_t tsp_iters = (n <= 256u) ? (2u * n) : 256u;
            st->tsp_d = (bm_comb_tsp_desc){.n = n, .batch = B,
                                           .max_iters = tsp_iters,
                                           .input_kind = BM_COMB_TSP_COORDS_2D,
                                           .seed = 15803ull, .flags = 0u};
            if (bm_comb_tsp_desc_check(&st->tsp_d) != BM_OK) {
                return cvs_fail(st, BM_ERR_RANGE, message, message_size, nm,
                                "invalid TSP dimensions");
            }
            const uint64_t gb = (uint64_t)n * 2ull * 4ull;
            const uint64_t tb = (uint64_t)B * n * 4ull;
            const uint64_t lb = (uint64_t)B * 4ull;
            st->tsp_slots = B < CVS_PARTS ? B : CVS_PARTS;
            const size_t stride = (size_t)n + 1u;
            mem_need = 2ull * (gb + 2ull * tb + lb) + (uint64_t)st->tsp_slots * stride * 16ull;
            if (mem_need > CVS_MAX_MEM_BYTES) {
                return cvs_fail(st, BM_ERR_ARG, message, message_size, nm,
                                "exceeds 6 GiB memory cap");
            }
            for (int s = 0; s < 2; s++) {
                st->in0[s] = new_cvs_shared(gb);
                st->in1[s] = new_cvs_shared(tb);
                st->out0[s] = new_cvs_shared(tb);
                st->out1[s] = new_cvs_shared(lb);
                if (!st->in0[s] || !st->in1[s] || !st->out0[s] || !st->out1[s]) {
                    return cvs_fail(st, BM_ERR_MEMORY, message, message_size, nm,
                                    "Metal buffer allocation failed");
                }
            }
            st->tsp_tour_slot = (uint32_t *)malloc((size_t)st->tsp_slots * stride * 4u);
            st->tsp_cx_slot = (float *)malloc((size_t)st->tsp_slots * stride * 4u);
            st->tsp_cy_slot = (float *)malloc((size_t)st->tsp_slots * stride * 4u);
            st->tsp_el_slot = (float *)malloc((size_t)st->tsp_slots * stride * 4u);
            if (!st->tsp_tour_slot || !st->tsp_cx_slot || !st->tsp_cy_slot ||
                !st->tsp_el_slot) {
                return cvs_fail(st, BM_ERR_MEMORY, message, message_size, nm,
                                "OOM allocating TSP workspace");
            }
            float *c0 = (float *)st->in0[VS_OURS].contents;
            for (uint32_t i = 0u; i < 2u * n; i++) c0[i] = (float)rng_u01(&rs);
            uint32_t *it0 = (uint32_t *)st->in1[VS_OURS].contents;
            for (uint32_t b = 0u; b < B; b++) {
                uint32_t *row = it0 + (size_t)b * n;
                for (uint32_t i = 0u; i < n; i++) row[i] = i;
                for (uint32_t i = n - 1u; i > 0u; i--) {
                    uint32_t j = (uint32_t)(splitmix64(&rs) % (i + 1u));
                    uint32_t tmp = row[i];
                    row[i] = row[j];
                    row[j] = tmp;
                }
            }
            memcpy(st->in0[VS_BASE].contents, c0, (size_t)gb);
            memcpy(st->in1[VS_BASE].contents, it0, (size_t)tb);
            st->total_bytes = gb + 2ull * tb + lb;
            flops = 8.0 * (double)B * (double)n * (double)n * (double)n * 0.5;
            break;
        }
        case CVS_LAP: {
            const uint32_t n = st->d0, B = st->d1;
            st->lap_d = (bm_comb_lap_desc){.n = n, .batch = B, .flags = 0u};
            if (bm_comb_lap_desc_check(&st->lap_d) != BM_OK) {
                return cvs_fail(st, BM_ERR_RANGE, message, message_size, nm,
                                "invalid LAP dimensions");
            }
            const uint64_t cb = (uint64_t)B * n * n * 4ull;
            const uint64_t vb = (uint64_t)B * n * 4ull;
            const uint64_t tb = (uint64_t)B * 4ull;
            st->lap_slots = B < CVS_PARTS ? B : CVS_PARTS;
            mem_need = 2ull * (cb + 3ull * vb + tb) + (uint64_t)st->lap_slots * n * 40ull;
            if (mem_need > CVS_MAX_MEM_BYTES) {
                return cvs_fail(st, BM_ERR_ARG, message, message_size, nm,
                                "exceeds 6 GiB memory cap");
            }
            for (int s = 0; s < 2; s++) {
                st->in0[s] = new_cvs_shared(cb);
                st->out0[s] = new_cvs_shared(vb);
                st->out1[s] = new_cvs_shared(vb);
                st->out2[s] = new_cvs_shared(vb);
                st->out3[s] = new_cvs_shared(tb);
                if (!st->in0[s] || !st->out0[s] || !st->out1[s] || !st->out2[s] ||
                    !st->out3[s]) {
                    return cvs_fail(st, BM_ERR_MEMORY, message, message_size, nm,
                                    "Metal buffer allocation failed");
                }
            }
            st->lap_dbl_slot = (double *)malloc((size_t)st->lap_slots * 3u * n * sizeof(double));
            st->lap_int_slot = (int32_t *)malloc((size_t)st->lap_slots * 3u * n * sizeof(int32_t));
            st->lap_u8_slot = (uint8_t *)malloc((size_t)st->lap_slots * 2u * n);
            if (!st->lap_dbl_slot || !st->lap_int_slot || !st->lap_u8_slot) {
                return cvs_fail(st, BM_ERR_MEMORY, message, message_size, nm,
                                "OOM allocating LAP workspace");
            }
            float *C0 = (float *)st->in0[VS_OURS].contents;
            const uint64_t tot_c = (uint64_t)B * n * n;
            for (uint64_t k = 0ull; k < tot_c; k++) {
                C0[k] = (float)(10.0 * rng_u01(&rs));
            }
            memcpy(st->in0[VS_BASE].contents, C0, (size_t)cb);
            st->total_bytes = cb + 3ull * vb + tb;
            flops = 2.0 * (double)B * (double)n * (double)n * (double)n;
            break;
        }
        case CVS_SAT: {
            const uint32_t N = st->d0, M = st->d1, R = st->d2;
            const uint64_t nnz64 = (uint64_t)M * 3ull;
            if (N < 3u || nnz64 > BM_COMB_SAT_MAX_NNZ) {
                return cvs_fail(st, BM_ERR_RANGE, message, message_size, nm,
                                "SAT requires N >= 3 and nnz <= max");
            }
            st->sat_d = (bm_comb_sat_desc){.n_vars = N, .n_clauses = M,
                                           .nnz = (uint32_t)nnz64, .replicas = R,
                                           .max_flips = 8192u,
                                           .mode = BM_COMB_SAT_PROBSAT_POLY,
                                           .param_cb = 2.3f, .param_eps = 1.0f,
                                           .seed = 15805ull, .flags = 0u};
            if (bm_comb_sat_desc_check(&st->sat_d) != BM_OK) {
                return cvs_fail(st, BM_ERR_RANGE, message, message_size, nm,
                                "invalid SAT dimensions");
            }
            const uint64_t cpb = ((uint64_t)M + 1ull) * 4ull;
            const uint64_t clb = nnz64 * 4ull;
            const uint64_t ab = (uint64_t)R * N;
            const uint64_t ub = (uint64_t)R * 4ull;
            st->sat_slots = R < CVS_PARTS ? R : CVS_PARTS;
            mem_need = 2ull * (cpb + clb + ab + ub) +
                       (uint64_t)st->sat_slots * 3ull * M * 4ull + clb * 3ull;
            if (mem_need > CVS_MAX_MEM_BYTES) {
                return cvs_fail(st, BM_ERR_ARG, message, message_size, nm,
                                "exceeds 6 GiB memory cap");
            }
            for (int s = 0; s < 2; s++) {
                st->in0[s] = new_cvs_shared(cpb);
                st->in1[s] = new_cvs_shared(clb);
                st->out0[s] = new_cvs_shared(ab);
                st->out1[s] = new_cvs_shared(ub);
                if (!st->in0[s] || !st->in1[s] || !st->out0[s] || !st->out1[s]) {
                    return cvs_fail(st, BM_ERR_MEMORY, message, message_size, nm,
                                    "Metal buffer allocation failed");
                }
            }
            // Generate planted random 3-SAT at threshold ratio M / N ~ 4.26
            uint32_t *cp0 = (uint32_t *)st->in0[VS_OURS].contents;
            int32_t *cl0 = (int32_t *)st->in1[VS_OURS].contents;
            uint8_t *sol = (uint8_t *)malloc(N);
            st->sat_clits = (int32_t *)malloc((size_t)clb);
            st->sat_clen = (uint32_t *)malloc((size_t)M * 4u);
            st->sat_optr = (uint32_t *)calloc((size_t)(2u * N + 1u), 4u);
            st->sat_ocls = (uint32_t *)malloc((size_t)clb);
            st->sat_u32_slot = (uint32_t *)malloc((size_t)st->sat_slots * 3u * M * 4u);
            if (!sol || !st->sat_clits || !st->sat_clen || !st->sat_optr ||
                !st->sat_ocls || !st->sat_u32_slot) {
                free(sol);
                return cvs_fail(st, BM_ERR_MEMORY, message, message_size, nm,
                                "OOM allocating SAT workspace");
            }
            for (uint32_t v = 0u; v < N; v++) sol[v] = (uint8_t)(splitmix64(&rs) & 1u);
            for (uint32_t c = 0u; c < M; c++) {
                cp0[c] = c * 3u;
                uint32_t vs[3];
                vs[0] = (uint32_t)(splitmix64(&rs) % N);
                do { vs[1] = (uint32_t)(splitmix64(&rs) % N); } while (vs[1] == vs[0]);
                do { vs[2] = (uint32_t)(splitmix64(&rs) % N); } while (vs[2] == vs[0] || vs[2] == vs[1]);
                int sat = 0;
                int32_t ls[3];
                for (uint32_t k = 0u; k < 3u; k++) {
                    int pos = (int)(splitmix64(&rs) & 1u);
                    ls[k] = pos ? (int32_t)(vs[k] + 1u) : -(int32_t)(vs[k] + 1u);
                    if ((pos && sol[vs[k]]) || (!pos && !sol[vs[k]])) sat = 1;
                }
                if (!sat) ls[0] = -ls[0];
                for (uint32_t k = 0u; k < 3u; k++) {
                    cl0[c * 3u + k] = ls[k];
                    st->sat_clits[c * 3u + k] = ls[k];
                    uint32_t li = ((uint32_t)(ls[k] > 0 ? ls[k] - 1 : -ls[k] - 1) << 1) |
                                  (ls[k] > 0 ? 1u : 0u);
                    st->sat_optr[li + 1u]++;
                }
                st->sat_clen[c] = 3u;
            }
            cp0[M] = M * 3u;
            free(sol);
            for (uint32_t i = 0u; i < 2u * N; i++) st->sat_optr[i + 1u] += st->sat_optr[i];
            uint32_t *ocur = (uint32_t *)malloc((size_t)(2u * N) * 4u);
            if (!ocur) {
                return cvs_fail(st, BM_ERR_MEMORY, message, message_size, nm,
                                "OOM building SAT occ");
            }
            memcpy(ocur, st->sat_optr, (size_t)(2u * N) * 4u);
            for (uint32_t c = 0u; c < M; c++) {
                for (uint32_t k = 0u; k < 3u; k++) {
                    int32_t l = st->sat_clits[c * 3u + k];
                    uint32_t li = ((uint32_t)(l > 0 ? l - 1 : -l - 1) << 1) | (l > 0 ? 1u : 0u);
                    st->sat_ocls[ocur[li]++] = c;
                }
            }
            free(ocur);
            for (uint32_t b = 0u; b < 64u; b++) st->sat_wtab[b] = powf(1.0f + (float)b, -2.3f);
            memcpy(st->in0[VS_BASE].contents, cp0, (size_t)cpb);
            memcpy(st->in1[VS_BASE].contents, cl0, (size_t)clb);
            st->total_bytes = cpb + clb + ab + ub;
            flops = (double)R * (double)st->sat_d.max_flips * 20.0;
            break;
        }
        case CVS_MF: {
            const uint32_t V = st->d0, B = st->d1;
            if (V < 16u || V > BM_COMB_MF_MAX_VERTS || B > BM_COMB_MAX_BATCH) {
                return cvs_fail(st, BM_ERR_RANGE, message, message_size, nm,
                                "invalid MaxFlow dimensions");
            }
            // Build Boykov-Kolmogorov style 2D grid graph-cut network:
            // s=0, t=V-1, interior M=V-2 pixels on W x H grid with 4-neighbor
            // n-links and regional s->u and u->t t-links.
            const uint32_t M = V - 2u;
            uint32_t W = (uint32_t)sqrt((double)M);
            if (W < 2u) W = 2u;
            const uint32_t H = (M + W - 1u) / W;
            // Upper bound on edges: ~4.5 * M
            const uint64_t max_e = (uint64_t)M * 5ull + 16ull;
            uint32_t *rp_tmp = (uint32_t *)calloc((size_t)V + 1u, 4u);
            uint32_t *ci_tmp = (uint32_t *)malloc((size_t)max_e * 4u);
            float *c_tmp = (float *)malloc((size_t)max_e * 4u);
            if (!rp_tmp || !ci_tmp || !c_tmp) {
                free(rp_tmp);
                free(ci_tmp);
                free(c_tmp);
                return cvs_fail(st, BM_ERR_MEMORY, message, message_size, nm,
                                "OOM building MaxFlow graph");
            }
            uint32_t E = 0u;
            // Source 0 t-links to ~25% of interior pixels (first half bias)
            rp_tmp[0] = 0u;
            for (uint32_t idx = 0u; idx < M; idx++) {
                uint32_t r = idx / W, c = idx % W;
                if (c < W / 2u && ((r + c) & 1u) == 0u) {
                    ci_tmp[E] = idx + 1u;
                    c_tmp[E++] = (float)(1.0 + 3.0 * rng_u01(&rs));
                }
            }
            for (uint32_t idx = 0u; idx < M; idx++) {
                const uint32_t u = idx + 1u;
                const uint32_t r = idx / W, c = idx % W;
                rp_tmp[u] = E;
                if (c + 1u < W && idx + 1u < M) {
                    ci_tmp[E] = u + 1u;
                    c_tmp[E++] = (float)(0.2 + 1.0 * rng_u01(&rs));
                }
                if (c > 0u) {
                    ci_tmp[E] = u - 1u;
                    c_tmp[E++] = (float)(0.2 + 1.0 * rng_u01(&rs));
                }
                if (r + 1u < H && idx + W < M) {
                    ci_tmp[E] = u + W;
                    c_tmp[E++] = (float)(0.2 + 1.0 * rng_u01(&rs));
                }
                if (r > 0u) {
                    ci_tmp[E] = u - W;
                    c_tmp[E++] = (float)(0.2 + 1.0 * rng_u01(&rs));
                }
                if (c >= W / 2u && ((r + c) & 1u) == 1u) {
                    ci_tmp[E] = V - 1u;
                    c_tmp[E++] = (float)(1.0 + 3.0 * rng_u01(&rs));
                }
            }
            rp_tmp[V - 1u] = E;
            rp_tmp[V] = E;
            st->mf_E = E;
            st->mf_d = (bm_comb_maxflow_desc){.n_verts = V, .n_edges = E, .batch = B,
                                              .source = 0u, .sink = V - 1u,
                                              .max_waves = 0u, .flags = 0u};
            if (bm_comb_maxflow_desc_check(&st->mf_d) != BM_OK) {
                free(rp_tmp);
                free(ci_tmp);
                free(c_tmp);
                return cvs_fail(st, BM_ERR_RANGE, message, message_size, nm,
                                "invalid MaxFlow descriptor");
            }
            const uint64_t rpb = ((uint64_t)V + 1ull) * 4ull;
            const uint64_t cib = (uint64_t)E * 4ull;
            const uint64_t beb = (uint64_t)B * E * 4ull;
            const uint64_t bb = (uint64_t)B * 4ull;
            const uint64_t cmb = (uint64_t)B * V;
            st->mf_slots = B < 10u ? B : 10u;
            mem_need = 2ull * (rpb + cib + 2ull * beb + bb + cmb) +
                       (uint64_t)st->mf_slots * ((uint64_t)E * 24ull + (uint64_t)V * 16ull) +
                       (uint64_t)B * E * 16ull;
            if (mem_need > CVS_MAX_MEM_BYTES) {
                free(rp_tmp);
                free(ci_tmp);
                free(c_tmp);
                return cvs_fail(st, BM_ERR_ARG, message, message_size, nm,
                                "exceeds 6 GiB memory cap");
            }
            for (int s = 0; s < 2; s++) {
                st->in0[s] = new_cvs_shared(rpb);
                st->in1[s] = new_cvs_shared(cib);
                st->in2[s] = new_cvs_shared(beb);
                st->out0[s] = new_cvs_shared(beb);
                st->out1[s] = new_cvs_shared(bb);
                st->out2[s] = new_cvs_shared(cmb);
                if (!st->in0[s] || !st->in1[s] || !st->in2[s] || !st->out0[s] ||
                    !st->out1[s] || !st->out2[s]) {
                    free(rp_tmp);
                    free(ci_tmp);
                    free(c_tmp);
                    return cvs_fail(st, BM_ERR_MEMORY, message, message_size, nm,
                                    "Metal buffer allocation failed");
                }
            }
            memcpy(st->in0[VS_OURS].contents, rp_tmp, (size_t)rpb);
            memcpy(st->in1[VS_OURS].contents, ci_tmp, (size_t)cib);
            float *cap0 = (float *)st->in2[VS_OURS].contents;
            for (uint32_t b = 0u; b < B; b++) {
                float scale = 0.7f + 0.6f * (float)rng_u01(&rs);
                for (uint32_t e = 0u; e < E; e++) {
                    cap0[(size_t)b * E + e] = c_tmp[e] * scale;
                }
            }
            memcpy(st->in0[VS_BASE].contents, rp_tmp, (size_t)rpb);
            memcpy(st->in1[VS_BASE].contents, ci_tmp, (size_t)cib);
            memcpy(st->in2[VS_BASE].contents, cap0, (size_t)beb);

            // Build baseline residual CSR template
            uint32_t *deg = (uint32_t *)calloc(V, 4u);
            st->mf_head = (uint32_t *)malloc(((size_t)V + 1u) * 4u);
            st->mf_e2a = (uint32_t *)malloc((size_t)E * 4u);
            if (!deg || !st->mf_head || !st->mf_e2a) {
                free(deg);
                free(rp_tmp);
                free(ci_tmp);
                free(c_tmp);
                return cvs_fail(st, BM_ERR_MEMORY, message, message_size, nm,
                                "OOM building MF template");
            }
            for (uint32_t u = 0u; u < V; u++) {
                for (uint32_t e = rp_tmp[u]; e < rp_tmp[u + 1u]; e++) {
                    deg[u]++;
                    deg[ci_tmp[e]]++;
                }
            }
            st->mf_head[0] = 0u;
            for (uint32_t u = 0u; u < V; u++) st->mf_head[u + 1u] = st->mf_head[u] + deg[u];
            st->mf_narcs = st->mf_head[V];
            st->mf_arcs_tmpl = (mf_arc_b *)calloc(st->mf_narcs, sizeof(mf_arc_b));
            uint32_t *cur = (uint32_t *)malloc((size_t)V * 4u);
            st->mf_arcs_slot = (mf_arc_b *)malloc((size_t)st->mf_slots * st->mf_narcs * sizeof(mf_arc_b));
            st->mf_lvl_slot = (int32_t *)malloc((size_t)st->mf_slots * V * 4u);
            st->mf_it_slot = (uint32_t *)malloc((size_t)st->mf_slots * V * 4u);
            st->mf_q_slot = (uint32_t *)malloc((size_t)st->mf_slots * V * 4u);
            st->mf_stku_slot = (uint32_t *)malloc((size_t)st->mf_slots * V * 4u);
            st->mf_stka_slot = (uint32_t *)malloc((size_t)st->mf_slots * V * 4u);
            st->mf_stkp_slot = (float *)malloc((size_t)st->mf_slots * V * 4u);
            if (!st->mf_arcs_tmpl || !cur || !st->mf_arcs_slot ||
                !st->mf_lvl_slot || !st->mf_it_slot || !st->mf_q_slot ||
                !st->mf_stku_slot || !st->mf_stka_slot || !st->mf_stkp_slot) {
                free(deg);
                free(cur);
                free(rp_tmp);
                free(ci_tmp);
                free(c_tmp);
                return cvs_fail(st, BM_ERR_MEMORY, message, message_size, nm,
                                "OOM allocating MF Dinic slots");
            }
            memcpy(cur, st->mf_head, (size_t)V * 4u);
            for (uint32_t u = 0u; u < V; u++) {
                for (uint32_t e = rp_tmp[u]; e < rp_tmp[u + 1u]; e++) {
                    uint32_t v = ci_tmp[e];
                    uint32_t fa = cur[u]++, ra = cur[v]++;
                    st->mf_arcs_tmpl[fa] = (mf_arc_b){v, ra, 0.0f};
                    st->mf_arcs_tmpl[ra] = (mf_arc_b){u, fa, 0.0f};
                    st->mf_e2a[e] = fa;
                }
            }
            free(deg);
            free(cur);
            free(rp_tmp);
            free(ci_tmp);
            free(c_tmp);
            st->total_bytes = rpb + cib + 2ull * beb + bb + cmb;
            flops = 8.0 * (double)B * (double)E * 16.0;
            break;
        }
        }

        const bm_comb_mode mode = (which == CVS_MF) ? BM_COMB_GPU : BM_COMB_HETERO;
        status = bm_gpu_comb_create((__bridge void *)g_cvs_dev,
                                    (__bridge void *)g_cvs_queue, mode,
                                    &st->ctx, message, message_size);
        if (status != BM_OK) {
            cvs_release(st);
            return status;
        }

        // For MaxFlow, establish exact reference sum from Dinic first.
        if (which == CVS_MF) {
            zero_side_output(st, VS_BASE);
            if (run_mf_dinic(st) != BM_OK) {
                return cvs_fail(st, BM_ERR_GPU, message, message_size, nm,
                                "Dinic reference failed");
            }
            const float *mfs = (const float *)st->out1[VS_BASE].contents;
            double s = 0.0;
            for (uint32_t b = 0u; b < st->mf_d.batch; b++) s += (double)mfs[b];
            st->mf_ref_sum = s;
        }

        // Ours once on fresh outputs, then its check.
        zero_side_output(st, VS_OURS);
        status = run_ours_once(st);
        if (status != BM_OK) {
            char why[64];
            snprintf(why, sizeof why, "ours failed (%s)", bm_status_str(status));
            return cvs_fail(st, status, message, message_size, nm, why);
        }
        if (st->corrupt == VS_OURS) corrupt_side(st, VS_OURS);
        pair->check_pass[VS_OURS] = verify_side(
            st, VS_OURS, pair->check[VS_OURS], sizeof pair->check[VS_OURS]);

        // Trial all baseline candidates, keep the fastest passing one!
        cvs_cand cands[4];
        int ncand = 0;
        if (which == CVS_SB) {
            cands[ncand++] = CC_CBLAS_GCD;
            if (st->sb_gr != nil) {
                cands[ncand++] = CC_MPSG_EX_L1;
                cands[ncand++] = CC_MPSG_EX_L0;
            }
        } else if (which == CVS_MF) {
            cands[ncand++] = CC_MF_DINIC;
            cands[ncand++] = CC_MF_PR;
        } else {
            cands[ncand++] = CC_GCD;
        }

        int best = -1, best_gpu = -1;
        double best_shown = INFINITY, best_gpu_shown = INFINITY;
        size_t used = 0u;
        pair->trials[0] = '\0';
        for (int ci = 0; ci < ncand; ci++) {
            zero_side_output(st, VS_BASE);
            const bm_status rs_st = run_base_cand(st, cands[ci], 0);
            char ctxt[sizeof pair->check[0]] = "";
            const int cpass = rs_st == BM_OK &&
                              verify_side(st, VS_BASE, ctxt, sizeof ctxt);
            double ns = INFINITY;
            if (cpass && trial_base(st, cands[ci], 0, &ns) != BM_OK) {
                ns = INFINITY;
            }
            const double sh = isfinite(ns) ? shown_4g(ns) : INFINITY;
            if (used < sizeof pair->trials) {
                const int nw = snprintf(pair->trials + used,
                                        sizeof pair->trials - used, "%s%s=%.4g",
                                        ci == 0 ? "" : " ",
                                        cand_label(cands[ci], which), ns);
                if (nw > 0) {
                    const size_t rem = sizeof pair->trials - used;
                    used += (size_t)nw < rem ? (size_t)nw : rem;
                }
            }
            if (sh < best_shown) {
                best_shown = sh;
                best = ci;
            }
            const int is_gpu = (cands[ci] == CC_MPSG_EX_L1 || cands[ci] == CC_MPSG_EX_L0);
            if (is_gpu && sh < best_gpu_shown) {
                best_gpu_shown = sh;
                best_gpu = ci;
            }
        }
        if (best < 0) {
            char why[sizeof pair->trials + 48];
            snprintf(why, sizeof why, "no baseline passed (%s)", pair->trials);
            return cvs_fail(st, BM_ERR_GPU, message, message_size, nm, why);
        }
        if (best_gpu >= 0) {
            double ev_ns = INFINITY;
            if (trial_base(st, cands[best_gpu], 1, &ev_ns) == BM_OK &&
                isfinite(ev_ns)) {
                if (used < sizeof pair->trials) {
                    snprintf(pair->trials + used, sizeof pair->trials - used,
                             " %s.ev=%.4g", cand_label(cands[best_gpu], which),
                             ev_ns);
                }
                if (shown_4g(ev_ns) < best_shown) {
                    best_shown = shown_4g(ev_ns);
                    best = best_gpu;
                    st->base_event = 1;
                }
            }
        }
        st->base_cand = cands[best];
        if (st->base_cand != CC_MPSG_EX_L1 && st->base_cand != CC_MPSG_EX_L0) {
            st->base_event = 0;
        }
        snprintf(pair->base_call, sizeof pair->base_call, "%s%s",
                 cand_label(st->base_cand, which), st->base_event ? ".ev" : "");

        // Re-run winning baseline on fresh outputs and verify (with --corrupt).
        zero_side_output(st, VS_BASE);
        status = run_base_cand(st, st->base_cand, st->base_event);
        if (status != BM_OK) {
            return cvs_fail(st, status, message, message_size, nm,
                            "winning base failed");
        }
        if (st->corrupt == VS_BASE) corrupt_side(st, VS_BASE);
        pair->check_pass[VS_BASE] = verify_side(
            st, VS_BASE, pair->check[VS_BASE], sizeof pair->check[VS_BASE]);

        // Settle HETERO split calibration outside timed blocks.
        if (pair->check_pass[VS_OURS]) {
            for (int w = 0; w < CVS_SETTLE_CALLS; w++) (void)run_ours_once(st);
        }

        pair->state = st;
        pair->sample = cvs_sample;
        pair->release = cvs_release;
        pair->bytes = (double)st->total_bytes;
        pair->flops = flops;
        pair->calls = 1u;
        return BM_OK;
    }
}
