// SPDX-License-Identifier: Apache-2.0
#import <Accelerate/Accelerate.h>
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <MetalPerformanceShaders/MetalPerformanceShaders.h>
#import <MetalPerformanceShadersGraph/MetalPerformanceShadersGraph.h>
#include <dispatch/dispatch.h>

#include <limits.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "vs.h"

#include <baremetal/gbdt.h>
#include <baremetal/status.h>
#include <baremetal/timing.h>

#define GBDT_VS_TRIAL_SAMPLES 5
#define GBDT_VS_TRIAL_WARM_NS 10000000ull
#define GBDT_VS_SPIN_TIMEOUT_NS 20000000000ull
#define GBDT_VS_GCD_PARTS 10u
#define GBDT_VS_MAX_MEM_BYTES ((size_t)4u << 30)

typedef enum gbdt_vs_case {
    GBDT_VS_HIST_GPU = 0,
    GBDT_VS_HIST_HETERO = 1,
    GBDT_VS_QUANTIZE_HETERO = 2,
    GBDT_VS_TRAIN_GPU = 3,
    GBDT_VS_PREDICT_GPU = 4,
    GBDT_VS_PREDICT_HETERO = 5,
} gbdt_vs_case;

typedef enum gbdt_cand_kind {
    GBDT_CAND_GCD_10C = 0,
    GBDT_CAND_VDSP_GCD = 1,
    GBDT_CAND_CPU_1T = 2,
    GBDT_CAND_MPSGRAPH = 3,
} gbdt_cand_kind;

static id<MTLDevice> g_gbdt_vs_dev;
static id<MTLCommandQueue> g_gbdt_vs_queue;
static id<MTLSharedEvent> g_gbdt_vs_ev;
static uint64_t g_gbdt_vs_sig;

static bm_status open_gbdt_vs_metal(char *message, size_t message_size)
{
    if (g_gbdt_vs_dev != nil) {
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
    g_gbdt_vs_dev = dev;
    g_gbdt_vs_queue = q;
    g_gbdt_vs_ev = ev;
    return BM_OK;
}

static inline int mul_sz_ovf(size_t a, size_t b, size_t *out)
{
    if (a != 0u && b > SIZE_MAX / a) {
        return 1;
    }
    *out = a * b;
    return 0;
}

static uint64_t splitmix64(uint64_t *s)
{
    uint64_t z = (*s += 0x9e3779b97f4a7c15ull);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    return z ^ (z >> 31);
}

static float rand_f32(uint64_t *s, float lo, float hi)
{
    double u = (double)(splitmix64(s) >> 11) * (1.0 / 9007199254740992.0);
    return (float)(lo + u * (double)(hi - lo));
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

static id<MTLBuffer> new_shared_buf(size_t bytes)
{
    return [g_gbdt_vs_dev newBufferWithLength:bytes > 0u ? bytes : 64u
                                      options:MTLResourceStorageModeShared];
}

static bm_status wait_cb_vs(id<MTLCommandBuffer> cb, int use_event)
{
    if (use_event) {
        uint64_t sig = ++g_gbdt_vs_sig;
        [cb encodeSignalEvent:g_gbdt_vs_ev value:sig];
        [cb commit];
        uint64_t t0 = bm_cpu_now_ns();
        while (g_gbdt_vs_ev.signaledValue < sig) {
            __asm__ volatile("yield");
            if (bm_cpu_now_ns() - t0 > GBDT_VS_SPIN_TIMEOUT_NS) {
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
// Candidate Baseline Object (10-Core GCD, vDSP+GCD, 1T, MPSGraph L1/L0/ex+.ev)
// ---------------------------------------------------------------------------

@interface BMVsGbdtCand : NSObject
@property(nonatomic, copy) NSString *name;
@property(nonatomic, assign) gbdt_cand_kind kind;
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

@implementation BMVsGbdtCand
@end

static BMVsGbdtCand *make_mpsg_cand(
    NSString *name, MPSGraph *g,
    NSDictionary<MPSGraphTensor *, MPSGraphTensorData *> *feeds,
    NSDictionary<MPSGraphTensor *, MPSGraphTensorData *> *results,
    MPSGraphOptimization opt_level, int use_exec)
{
    MPSGraphCompilationDescriptor *cd = [MPSGraphCompilationDescriptor new];
    cd.optimizationLevel = opt_level;
    BMVsGbdtCand *cand = [BMVsGbdtCand new];
    cand.name = name;
    cand.kind = GBDT_CAND_MPSGRAPH;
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
        MPSGraphDevice *gdev =
            [MPSGraphDevice deviceWithMTLDevice:g_gbdt_vs_dev];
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
    NSMutableArray<BMVsGbdtCand *> *list, NSString *prefix, MPSGraph *g,
    NSDictionary<MPSGraphTensor *, MPSGraphTensorData *> *feeds,
    NSDictionary<MPSGraphTensor *, MPSGraphTensorData *> *results)
{
    const MPSGraphOptimization opts[2] = {MPSGraphOptimizationLevel1,
                                          MPSGraphOptimizationLevel0};
    const char *olbl[2] = {"L1", "L0"};
    for (int oi = 0; oi < 2; oi++) {
        BMVsGbdtCand *c = make_mpsg_cand(
            [NSString stringWithFormat:@"%@.%s", prefix, olbl[oi]], g, feeds,
            results, opts[oi], 0);
        if (c != nil) {
            [list addObject:c];
        }
        BMVsGbdtCand *ce = make_mpsg_cand(
            [NSString stringWithFormat:@"%@.ex%s", prefix, olbl[oi]], g, feeds,
            results, opts[oi], 1);
        if (ce != nil) {
            [list addObject:ce];
        }
    }
}

// ---------------------------------------------------------------------------
// Pre-Allocated Zero-Malloc Baseline State & Helpers
// ---------------------------------------------------------------------------

typedef struct vs_dbin {
    double g;
    double h;
    uint32_t c;
} vs_dbin;

typedef struct vs_flat_node {
    float val;
    uint32_t meta;
} vs_flat_node;

typedef struct gbdt_vs_state {
    gbdt_vs_case which;
    int is_hetero;
    uint32_t N;
    uint32_t F;
    uint32_t depth;
    uint32_t n_trees;

    bm_gpu_gbdt *eng;
    bm_gbdt_quantize_desc qdesc;
    bm_gbdt_hist_desc hdesc;
    bm_gbdt_train_desc tdesc;
    bm_gbdt_predict_desc pdesc;

    // Ours buffers (own independent copy of inputs & outputs)
    id<MTLBuffer> o_x;
    id<MTLBuffer> o_edges;
    id<MTLBuffer> o_nbins;
    id<MTLBuffer> o_xcol;
    id<MTLBuffer> o_grad;
    id<MTLBuffer> o_hess;
    id<MTLBuffer> o_y;
    id<MTLBuffer> o_hist;
    id<MTLBuffer> o_pm;
    id<MTLBuffer> o_pred;
    bm_gbdt_model o_model;
    int has_o_model;

    // Base buffers (own independent copy of inputs & outputs)
    id<MTLBuffer> b_x;
    id<MTLBuffer> b_edges;
    id<MTLBuffer> b_nbins;
    id<MTLBuffer> b_xcol;
    id<MTLBuffer> b_grad;
    id<MTLBuffer> b_hess;
    id<MTLBuffer> b_y;
    id<MTLBuffer> b_hist;
    id<MTLBuffer> b_pred;
    // MPSGraph hist separate output buffers [F, 256] float32 / int32
    id<MTLBuffer> b_mps_g;
    id<MTLBuffer> b_mps_h;
    id<MTLBuffer> b_mps_c;
    // Pre-allocated zero-malloc CPU baseline scratch
    float *b_epad;        // [F * 256] padded edges for quantize
    float *b_xt;          // [F * N] transposed X for vDSP_mtrans baseline
    float *b_tr_pred;     // [N]
    float *b_tr_grad;     // [N]
    float *b_tr_hess;     // [N]
    uint32_t *b_tr_idx0;  // [N]
    uint32_t *b_tr_idx1;  // [N]
    vs_dbin *b_tr_hpool;  // [(D + 2) * F * 256]
    int32_t *b_tr_sf;     // [T * npt]
    uint8_t *b_tr_sb;     // [T * npt]
    uint8_t *b_tr_dl;     // [T * npt]
    float *b_tr_lv;       // [T * npt]
    double b_tr_loss;
    // Pre-packed flat model for predict baseline
    vs_flat_node *b_pnodes;
    uint32_t b_npt;
    float b_base_score;
    // MPSGraph quantize / predict constant buffers
    id<MTLBuffer> b_mps_epad;
    id<MTLBuffer> b_mps_feat;
    id<MTLBuffer> b_mps_thr;
    id<MTLBuffer> b_mps_dl;
    id<MTLBuffer> b_mps_leaf;
    id<MTLBuffer> b_mps_val;

    BMVsGbdtCand *winner;
} gbdt_vs_state;

static void gbdt_vs_release(void *p)
{
    gbdt_vs_state *st = (gbdt_vs_state *)p;
    if (st == NULL) {
        return;
    }
    @autoreleasepool {
        if (st->has_o_model) {
            bm_gbdt_model_free(&st->o_model);
            st->has_o_model = 0;
        }
        bm_gpu_gbdt_free(st->eng);
        free(st->b_epad);
        free(st->b_xt);
        free(st->b_tr_pred);
        free(st->b_tr_grad);
        free(st->b_tr_hess);
        free(st->b_tr_idx0);
        free(st->b_tr_idx1);
        free(st->b_tr_hpool);
        free(st->b_tr_sf);
        free(st->b_tr_sb);
        free(st->b_tr_dl);
        free(st->b_tr_lv);
        free(st->b_pnodes);
        st->o_x = nil;
        st->o_edges = nil;
        st->o_nbins = nil;
        st->o_xcol = nil;
        st->o_grad = nil;
        st->o_hess = nil;
        st->o_y = nil;
        st->o_hist = nil;
        st->o_pm = nil;
        st->o_pred = nil;
        st->b_x = nil;
        st->b_edges = nil;
        st->b_nbins = nil;
        st->b_xcol = nil;
        st->b_grad = nil;
        st->b_hess = nil;
        st->b_y = nil;
        st->b_hist = nil;
        st->b_pred = nil;
        st->b_mps_g = nil;
        st->b_mps_h = nil;
        st->b_mps_c = nil;
        st->b_mps_epad = nil;
        st->b_mps_feat = nil;
        st->b_mps_thr = nil;
        st->b_mps_dl = nil;
        st->b_mps_leaf = nil;
        st->b_mps_val = nil;
        st->winner = nil;
        free(st);
    }
}

static inline uint8_t vs_bsearch_256(float x, const float *e)
{
    uint32_t b = 0u;
    b += (x > e[b + 127u]) ? 128u : 0u;
    b += (x > e[b + 63u]) ? 64u : 0u;
    b += (x > e[b + 31u]) ? 32u : 0u;
    b += (x > e[b + 15u]) ? 16u : 0u;
    b += (x > e[b + 7u]) ? 8u : 0u;
    b += (x > e[b + 3u]) ? 4u : 0u;
    b += (x > e[b + 1u]) ? 2u : 0u;
    b += (x > e[b + 0u]) ? 1u : 0u;
    return (x != x) ? 255u : (uint8_t)b;
}

static inline double vs_soft(double g, double a)
{
    return (g > a) ? (g - a) : ((g < -a) ? (g + a) : 0.0);
}

static inline double vs_score(double g, double h, double l, double a)
{
    double d = h + l;
    if (d <= 0.0) {
        return 0.0;
    }
    double s = vs_soft(g, a);
    return 0.5 * s * s / d;
}

static inline double vs_weight(double g, double h, double l, double a)
{
    double d = h + l;
    return d <= 0.0 ? 0.0 : (-vs_soft(g, a) / d);
}

// ---------------------------------------------------------------------------
// Strong Zero-Malloc CPU / GCD / Accelerate Baselines
// ---------------------------------------------------------------------------

static void base_hist_cpu(gbdt_vs_state *st, int parallel)
{
    const uint32_t N = st->N, F = st->F;
    const uint8_t *xb = (const uint8_t *)st->b_xcol.contents;
    const float *g = (const float *)st->b_grad.contents;
    const float *h = (const float *)st->b_hess.contents;
    bm_gbdt_hist_bin *out = (bm_gbdt_hist_bin *)st->b_hist.contents;

    void (^do_feat)(size_t) = ^(size_t f) {
        double lg[256] = {0}, lh[256] = {0};
        uint32_t lc[256] = {0};
        const uint8_t *col = xb + f * N;
        for (uint32_t i = 0u; i < N; i++) {
            uint8_t b = col[i];
            lg[b] += (double)g[i];
            lh[b] += (double)h[i];
            lc[b]++;
        }
        bm_gbdt_hist_bin *dst = out + f * 256u;
        for (uint32_t b = 0u; b < 256u; b++) {
            dst[b].sum_g = (float)lg[b];
            dst[b].sum_h = (float)lh[b];
            dst[b].count = lc[b];
            dst[b].reserved = 0u;
        }
    };
    if (parallel) {
        dispatch_queue_t dq =
            dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
        dispatch_apply(F, dq, do_feat);
    } else {
        for (uint32_t f = 0u; f < F; f++) {
            do_feat(f);
        }
    }
}

static void base_quantize_cpu(gbdt_vs_state *st, int parallel)
{
    const uint32_t N = st->N, F = st->F;
    const float *x = (const float *)st->b_x.contents;
    const float *ep = st->b_epad;
    uint8_t *col = (uint8_t *)st->b_xcol.contents;
    const uint32_t parts = parallel ? GBDT_VS_GCD_PARTS : 1u;
    void (^worker)(size_t) = ^(size_t t) {
        uint32_t r0 = (uint32_t)(((uint64_t)N * t) / parts);
        uint32_t r1 = (uint32_t)(((uint64_t)N * (t + 1u)) / parts);
        for (uint32_t rs = r0; rs < r1; rs += 64u) {
            uint32_t re = rs + 64u < r1 ? rs + 64u : r1;
            for (uint32_t f = 0u; f < F; f++) {
                const float *ef = ep + (size_t)f * 256u;
                uint8_t *dst = col + (size_t)f * N;
                for (uint32_t r = rs; r < re; r++) {
                    dst[r] = vs_bsearch_256(x[(size_t)r * F + f], ef);
                }
            }
        }
    };
    if (parallel) {
        dispatch_queue_t dq =
            dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
        dispatch_apply(parts, dq, worker);
    } else {
        worker(0u);
    }
}

static void base_quantize_vdsp_gcd(gbdt_vs_state *st)
{
    const uint32_t N = st->N, F = st->F;
    const float *x = (const float *)st->b_x.contents;
    float *xt = st->b_xt;
    const float *ep = st->b_epad;
    uint8_t *col = (uint8_t *)st->b_xcol.contents;
    // Transpose X[N x F] -> X_T[F x N] with Accelerate vDSP_mtrans, then bin.
    vDSP_mtrans(x, 1, xt, 1, (vDSP_Length)F, (vDSP_Length)N);
    dispatch_queue_t dq =
        dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
    dispatch_apply(F, dq, ^(size_t f) {
        const float *src = xt + f * N;
        const float *ef = ep + f * 256u;
        uint8_t *dst = col + f * N;
        for (uint32_t i = 0u; i < N; i++) {
            dst[i] = vs_bsearch_256(src[i], ef);
        }
    });
}

// Strong zero-malloc 10-core GCD histogram GBDT trainer (with exact sibling
// histogram subtraction!).
static void base_train_build_hist(const uint8_t *xb, const float *grad,
                                  const float *hess, const uint32_t *idx,
                                  uint32_t N, uint32_t F, uint32_t M,
                                  vs_dbin *hout, int parallel)
{
    void (^do_f)(size_t) = ^(size_t f) {
        vs_dbin *dst = hout + f * 256u;
        memset(dst, 0, 256u * sizeof(vs_dbin));
        const uint8_t *col = xb + f * N;
        if (idx == NULL) {
            for (uint32_t i = 0u; i < M; i++) {
                uint8_t b = col[i];
                dst[b].g += (double)grad[i];
                dst[b].h += (double)hess[i];
                dst[b].c++;
            }
        } else {
            for (uint32_t k = 0u; k < M; k++) {
                uint32_t r = idx[k];
                uint8_t b = col[r];
                dst[b].g += (double)grad[r];
                dst[b].h += (double)hess[r];
                dst[b].c++;
            }
        }
    };
    if (parallel && (uint64_t)F * M >= 32768ull) {
        dispatch_queue_t dq =
            dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
        dispatch_apply(F, dq, do_f);
    } else {
        for (uint32_t f = 0u; f < F; f++) {
            do_f(f);
        }
    }
}

static bm_gbdt_split_result base_train_split(const vs_dbin *h, uint32_t F,
                                             const bm_gbdt_train_desc *td)
{
    bm_gbdt_split_result r = {-1, 0u, 1u, 0u, 0.0f, 0.0f, 0.0f, 0.0f};
    double lam = td->reg_lambda, alp = td->reg_alpha;
    double mcw = td->min_child_weight, gam = td->min_split_gain;
    uint32_t mcs = td->min_child_samples;
    double best_g = 0.0, blw = 0.0, brw = 0.0, pw = 0.0;
    for (uint32_t f = 0u; f < F; f++) {
        const vs_dbin *hb = h + (size_t)f * 256u;
        double gf = 0.0, hf = 0.0;
        uint32_t cf = 0u;
        for (uint32_t b = 0u; b < 255u; b++) {
            gf += hb[b].g;
            hf += hb[b].h;
            cf += hb[b].c;
        }
        double gm = hb[255].g, hm = hb[255].h;
        uint32_t cm = hb[255].c;
        if (f == 0u) {
            pw = vs_weight(gf + gm, hf + hm, lam, alp);
        }
        double ps = vs_score(gf + gm, hf + hm, lam, alp);
        double g0 = 0.0, h0 = 0.0;
        uint32_t c0 = 0u;
        for (uint32_t b = 0u; b < 255u; b++) {
            g0 += hb[b].g;
            h0 += hb[b].h;
            c0 += hb[b].c;
            double g1 = gf - g0, h1 = hf - h0;
            uint32_t c1 = cf - c0;
            if (b < 254u && c0 + cm >= mcs && c1 >= mcs && h0 + hm >= mcw &&
                h1 >= mcw) {
                double gain = vs_score(g0 + gm, h0 + hm, lam, alp) +
                              vs_score(g1, h1, lam, alp) - ps - gam;
                if (gain > best_g) {
                    best_g = gain;
                    r.feature = (int32_t)f;
                    r.bin = b;
                    r.default_left = 1u;
                    r.valid = 1u;
                    blw = vs_weight(g0 + gm, h0 + hm, lam, alp);
                    brw = vs_weight(g1, h1, lam, alp);
                }
            }
            if (cm > 0u && c0 >= mcs && c1 + cm >= mcs && h0 >= mcw &&
                h1 + hm >= mcw) {
                double gain = vs_score(g0, h0, lam, alp) +
                              vs_score(g1 + gm, h1 + hm, lam, alp) - ps - gam;
                if (gain > best_g) {
                    best_g = gain;
                    r.feature = (int32_t)f;
                    r.bin = b;
                    r.default_left = 0u;
                    r.valid = 1u;
                    blw = vs_weight(g0, h0, lam, alp);
                    brw = vs_weight(g1 + gm, h1 + hm, lam, alp);
                }
            }
        }
    }
    r.gain = (float)best_g;
    r.left_weight = (float)blw;
    r.right_weight = (float)brw;
    r.parent_weight = (float)pw;
    return r;
}

typedef struct vs_tr_frame {
    uint32_t u, start, end, depth, slot;
    bm_gbdt_split_result sp;
} vs_tr_frame;

static void base_train_cpu(gbdt_vs_state *st, int parallel)
{
    const uint32_t N = st->N, F = st->F, D = st->depth, T = st->n_trees;
    const uint32_t npt = (1u << (D + 1u)) - 1u;
    const uint8_t *xb = (const uint8_t *)st->b_xcol.contents;
    const float *y = (const float *)st->b_y.contents;
    float *pred = st->b_tr_pred;
    float *grad = st->b_tr_grad;
    float *hess = st->b_tr_hess;
    uint32_t *idx0 = st->b_tr_idx0;
    uint32_t *idx1 = st->b_tr_idx1;
    vs_dbin *hpool = st->b_tr_hpool;
    const size_t one_h = (size_t)F * 256u;
    const double eta = st->tdesc.learning_rate;
    dispatch_queue_t dq =
        dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);

    double sy = 0.0;
    for (uint32_t i = 0u; i < N; i++) {
        sy += (double)y[i];
    }
    float bs = (float)(sy / (double)N);
    for (uint32_t i = 0u; i < N; i++) {
        pred[i] = bs;
        grad[i] = bs - y[i];
        hess[i] = 1.0f;
    }

    vs_tr_frame stack[BM_GBDT_MAX_DEPTH + 4u];
    for (uint32_t t = 0u; t < T; t++) {
        int32_t *sf = st->b_tr_sf + (size_t)t * npt;
        uint8_t *sb = st->b_tr_sb + (size_t)t * npt;
        uint8_t *dl = st->b_tr_dl + (size_t)t * npt;
        float *lv = st->b_tr_lv + (size_t)t * npt;
        for (uint32_t u = 0u; u < npt; u++) {
            sf[u] = -1;
            sb[u] = 0u;
            dl[u] = 1u;
            lv[u] = 0.0f;
        }
        base_train_build_hist(xb, grad, hess, NULL, N, F, N, hpool, parallel);
        bm_gbdt_split_result rsp = base_train_split(hpool, F, &st->tdesc);
        if (!rsp.valid) {
            lv[0] = (float)(eta * (double)rsp.parent_weight);
        } else {
            uint32_t top = 0u;
            stack[top++] = (vs_tr_frame){0u, 0u, N, 0u, 0u, rsp};
            while (top > 0u) {
                vs_tr_frame fr = stack[--top];
                uint32_t u = fr.u, lu = 2u * u + 1u, ru = 2u * u + 2u;
                uint32_t fb = (uint32_t)fr.sp.feature;
                uint8_t bb = (uint8_t)fr.sp.bin;
                uint8_t dlb = (uint8_t)fr.sp.default_left;
                sf[u] = (int32_t)fb;
                sb[u] = bb;
                dl[u] = dlb;
                uint32_t len = fr.end - fr.start;
                const uint8_t *col = xb + (size_t)fb * N;
                uint32_t nl = 0u;
                if (fr.depth == 0u) {
                    for (uint32_t i = 0u; i < N; i++) {
                        uint8_t b = col[i];
                        nl += (b == 255u) ? dlb : (uint32_t)(b <= bb);
                    }
                    uint32_t lp = 0u, rp = nl;
                    for (uint32_t i = 0u; i < N; i++) {
                        uint8_t b = col[i];
                        if ((b == 255u) ? dlb : (b <= bb)) {
                            idx0[lp++] = i;
                        } else {
                            idx0[rp++] = i;
                        }
                    }
                } else {
                    for (uint32_t k = 0u; k < len; k++) {
                        uint8_t b = col[idx0[fr.start + k]];
                        nl += (b == 255u) ? dlb : (uint32_t)(b <= bb);
                    }
                    uint32_t lp = fr.start, rp = fr.start + nl;
                    for (uint32_t k = 0u; k < len; k++) {
                        uint32_t row = idx0[fr.start + k];
                        uint8_t b = col[row];
                        if ((b == 255u) ? dlb : (b <= bb)) {
                            idx1[lp++] = row;
                        } else {
                            idx1[rp++] = row;
                        }
                    }
                    memcpy(idx0 + fr.start, idx1 + fr.start, (size_t)len * 4u);
                }
                uint32_t mid = fr.start + nl, nr = len - nl;
                if (fr.depth + 1u >= D) {
                    lv[lu] = (float)(eta * (double)fr.sp.left_weight);
                    lv[ru] = (float)(eta * (double)fr.sp.right_weight);
                    continue;
                }
                int ls = (nl <= nr);
                uint32_t ss = ls ? fr.start : mid, sl = ls ? nl : nr;
                uint32_t ls0 = ls ? mid : fr.start, ll = ls ? nr : nl;
                uint32_t sn = ls ? lu : ru, ln = ls ? ru : lu;
                uint32_t sslot = fr.slot + 1u;
                vs_dbin *hp = hpool + (size_t)fr.slot * one_h;
                vs_dbin *hs = hpool + (size_t)sslot * one_h;
                base_train_build_hist(xb, grad, hess, idx0 + ss, N, F, sl, hs,
                                      parallel);
                for (size_t i = 0u; i < one_h; i++) {
                    hp[i].g -= hs[i].g;
                    hp[i].h -= hs[i].h;
                    hp[i].c -= hs[i].c;
                }
                bm_gbdt_split_result sps = base_train_split(hs, F, &st->tdesc);
                bm_gbdt_split_result spl = base_train_split(hp, F, &st->tdesc);
                if (spl.valid) {
                    stack[top++] = (vs_tr_frame){ln, ls0, ls0 + ll,
                                                 fr.depth + 1u, fr.slot, spl};
                } else {
                    lv[ln] = (float)(eta * (double)spl.parent_weight);
                }
                if (sps.valid) {
                    stack[top++] = (vs_tr_frame){sn, ss, ss + sl, fr.depth + 1u,
                                                 sslot, sps};
                } else {
                    lv[sn] = (float)(eta * (double)sps.parent_weight);
                }
            }
        }
        // Apply tree t predictions and refresh grad[i] in parallel.
        const uint32_t parts = parallel ? GBDT_VS_GCD_PARTS : 1u;
        double ploss_arr[GBDT_VS_GCD_PARTS] = {0};
        double *ploss = ploss_arr;
        void (^upd)(size_t) = ^(size_t p) {
            uint32_t i0 = (uint32_t)(((uint64_t)N * p) / parts);
            uint32_t i1 = (uint32_t)(((uint64_t)N * (p + 1u)) / parts);
            double ls = 0.0;
            for (uint32_t i = i0; i < i1; i++) {
                uint32_t u = 0u;
                for (uint32_t d = 0u; d < D; d++) {
                    int32_t f = sf[u];
                    if (f < 0) {
                        break;
                    }
                    uint8_t b = xb[(size_t)f * N + i];
                    int gl = (b == 255u) ? (int)dl[u] : (b <= sb[u]);
                    u = 2u * u + 1u + (gl ? 0u : 1u);
                }
                float pr = pred[i] + lv[u];
                pred[i] = pr;
                double diff = (double)pr - (double)y[i];
                grad[i] = (float)diff;
                ls += 0.5 * diff * diff;
            }
            ploss[p] = ls;
        };
        if (parallel) {
            dispatch_apply(parts, dq, upd);
        } else {
            upd(0u);
        }
        double tot_l = 0.0;
        for (uint32_t p = 0u; p < parts; p++) {
            tot_l += ploss[p];
        }
        st->b_tr_loss = tot_l / (double)N;
    }
    memcpy(st->b_pred.contents, pred, (size_t)N * sizeof(float));
}

static void base_predict_cpu(gbdt_vs_state *st, int parallel)
{
    const uint32_t N = st->N, F = st->F, D = st->depth, T = st->n_trees;
    const uint32_t npt = st->b_npt;
    const float bs = st->b_base_score;
    const vs_flat_node *nodes = st->b_pnodes;
    const float *x = (const float *)st->b_x.contents;
    float *out = (float *)st->b_pred.contents;
    const uint32_t parts = parallel ? GBDT_VS_GCD_PARTS : 1u;

    void (^worker)(size_t) = ^(size_t p) {
        uint32_t r0 = (uint32_t)(((uint64_t)N * p) / parts);
        uint32_t r1 = (uint32_t)(((uint64_t)N * (p + 1u)) / parts);
        for (uint32_t r = r0; r < r1; r++) {
            const float *xr = x + (size_t)r * F;
            float acc = bs;
            for (uint32_t t = 0u; t < T; t++) {
                const vs_flat_node *tn = nodes + (size_t)t * npt;
                uint32_t u = 0u;
                for (uint32_t d = 0u; d < D; d++) {
                    uint32_t meta = tn[u].meta;
                    float xv = xr[meta & 0x3FFFFFFFu];
                    uint32_t go_r = (xv != xv) ? (((meta >> 30) & 1u) ^ 1u)
                                               : (uint32_t)(xv > tn[u].val);
                    uint32_t is_leaf = meta >> 31;
                    u += is_leaf ? 0u : (u + 1u + go_r);
                }
                acc += tn[u].val;
            }
            out[r] = acc;
        }
    };
    if (parallel) {
        dispatch_queue_t dq =
            dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
        dispatch_apply(parts, dq, worker);
    } else {
        worker(0u);
    }
}


// ---------------------------------------------------------------------------
// MPSGraph Baseline Candidate Builders (L1 / L0 / exL1 / exL0 + .ev)
// ---------------------------------------------------------------------------

static void build_hist_mpsg_cands(gbdt_vs_state *st,
                                  NSMutableArray<BMVsGbdtCand *> *list)
{
    const uint32_t N = st->N, F = st->F;
    // Guard MPSGraph intermediate footprint ([F, N] x 4 tensors in 4B each).
    if ((uint64_t)F * (uint64_t)N > (uint64_t)(160u << 20)) {
        return;
    }
    @try {
        MPSGraph *g = [MPSGraph new];
        MPSGraphTensor *tx = [g placeholderWithShape:@[@(F), @(N)]
                                            dataType:MPSDataTypeUInt8
                                                name:@"xbin"];
        MPSGraphTensor *tg = [g placeholderWithShape:@[@1, @(N)]
                                            dataType:MPSDataTypeFloat32
                                                name:@"grad"];
        MPSGraphTensor *th = [g placeholderWithShape:@[@1, @(N)]
                                            dataType:MPSDataTypeFloat32
                                                name:@"hess"];
        MPSGraphTensor *ti = [g castTensor:tx
                                    toType:MPSDataTypeInt32
                                      name:nil];
        MPSGraphTensor *bg = [g broadcastTensor:tg
                                        toShape:@[@(F), @(N)]
                                           name:nil];
        MPSGraphTensor *bh = [g broadcastTensor:th
                                        toShape:@[@(F), @(N)]
                                           name:nil];
        MPSGraphTensor *one = [g broadcastTensor:
            [g constantWithScalar:1 dataType:MPSDataTypeInt32]
                                         toShape:@[@(F), @(N)]
                                            name:nil];
        MPSGraphTensor *og = [g scatterAlongAxis:1
                               withUpdatesTensor:bg
                                   indicesTensor:ti
                                           shape:@[@(F), @256]
                                            mode:MPSGraphScatterModeAdd
                                            name:nil];
        MPSGraphTensor *oh = [g scatterAlongAxis:1
                               withUpdatesTensor:bh
                                   indicesTensor:ti
                                           shape:@[@(F), @256]
                                            mode:MPSGraphScatterModeAdd
                                            name:nil];
        MPSGraphTensor *oc = [g scatterAlongAxis:1
                               withUpdatesTensor:one
                                   indicesTensor:ti
                                           shape:@[@(F), @256]
                                            mode:MPSGraphScatterModeAdd
                                            name:nil];

        MPSGraphTensorData *dx =
            [[MPSGraphTensorData alloc] initWithMTLBuffer:st->b_xcol
                                                    shape:@[@(F), @(N)]
                                                 dataType:MPSDataTypeUInt8];
        MPSGraphTensorData *dg =
            [[MPSGraphTensorData alloc] initWithMTLBuffer:st->b_grad
                                                    shape:@[@1, @(N)]
                                                 dataType:MPSDataTypeFloat32];
        MPSGraphTensorData *dh =
            [[MPSGraphTensorData alloc] initWithMTLBuffer:st->b_hess
                                                    shape:@[@1, @(N)]
                                                 dataType:MPSDataTypeFloat32];
        MPSGraphTensorData *dog =
            [[MPSGraphTensorData alloc] initWithMTLBuffer:st->b_mps_g
                                                    shape:@[@(F), @256]
                                                 dataType:MPSDataTypeFloat32];
        MPSGraphTensorData *doh =
            [[MPSGraphTensorData alloc] initWithMTLBuffer:st->b_mps_h
                                                    shape:@[@(F), @256]
                                                 dataType:MPSDataTypeFloat32];
        MPSGraphTensorData *doc =
            [[MPSGraphTensorData alloc] initWithMTLBuffer:st->b_mps_c
                                                    shape:@[@(F), @256]
                                                 dataType:MPSDataTypeInt32];
        add_mpsg_variants(list, @"mpsg.hist", g,
                          @{tx : dx, tg : dg, th : dh},
                          @{og : dog, oh : doh, oc : doc});
    } @catch (NSException *ex) {
        (void)ex;
    }
}

static void build_quantize_mpsg_cands(gbdt_vs_state *st,
                                      NSMutableArray<BMVsGbdtCand *> *list)
{
    const uint32_t N = st->N, F = st->F;
    if ((uint64_t)F * (uint64_t)N > (uint64_t)(160u << 20)) {
        return;
    }
    @try {
        MPSGraph *g = [MPSGraph new];
        MPSGraphTensor *tx = [g placeholderWithShape:@[@(N), @(F)]
                                            dataType:MPSDataTypeFloat32
                                                name:@"x"];
        MPSGraphTensor *te = [g placeholderWithShape:@[@((uint64_t)F * 256u)]
                                            dataType:MPSDataTypeFloat32
                                                name:@"edges"];
        MPSGraphTensor *xt = [g transposeTensor:tx
                                      dimension:0
                                  withDimension:1
                                           name:nil];
        MPSGraphTensor *fidx = [g coordinateAlongAxis:0
                                            withShape:@[@(F), @1]
                                                 name:nil];
        MPSGraphTensor *c256 = [g constantWithScalar:256
                                            dataType:MPSDataTypeInt32];
        MPSGraphTensor *foff = [g multiplicationWithPrimaryTensor:fidx
                                                  secondaryTensor:c256
                                                             name:nil];
        MPSGraphTensor *b = [g broadcastTensor:
            [g constantWithScalar:0 dataType:MPSDataTypeInt32]
                                       toShape:@[@(F), @(N)]
                                          name:nil];
        MPSGraphTensor *zero = [g constantWithScalar:0
                                            dataType:MPSDataTypeInt32];
        for (int s = 128; s >= 1; s >>= 1) {
            MPSGraphTensor *off =
                [g constantWithScalar:(double)(s - 1)
                             dataType:MPSDataTypeInt32];
            MPSGraphTensor *st_t =
                [g constantWithScalar:(double)s dataType:MPSDataTypeInt32];
            MPSGraphTensor *idx = [g additionWithPrimaryTensor:foff
                                               secondaryTensor:
                [g additionWithPrimaryTensor:b secondaryTensor:off name:nil]
                                                          name:nil];
            MPSGraphTensor *ev = [g gatherWithUpdatesTensor:te
                                              indicesTensor:idx
                                                       axis:0
                                            batchDimensions:0
                                                       name:nil];
            MPSGraphTensor *gt = [g greaterThanWithPrimaryTensor:xt
                                                 secondaryTensor:ev
                                                            name:nil];
            MPSGraphTensor *add = [g selectWithPredicateTensor:gt
                                           truePredicateTensor:st_t
                                          falsePredicateTensor:zero
                                                          name:nil];
            b = [g additionWithPrimaryTensor:b secondaryTensor:add name:nil];
        }
        MPSGraphTensor *inan = [g isNaNWithTensor:xt name:nil];
        MPSGraphTensor *c255 = [g constantWithScalar:255
                                            dataType:MPSDataTypeInt32];
        MPSGraphTensor *bf = [g selectWithPredicateTensor:inan
                                      truePredicateTensor:c255
                                     falsePredicateTensor:b
                                                     name:nil];
        MPSGraphTensor *out = [g castTensor:bf
                                     toType:MPSDataTypeUInt8
                                       name:nil];

        MPSGraphTensorData *dx =
            [[MPSGraphTensorData alloc] initWithMTLBuffer:st->b_x
                                                    shape:@[@(N), @(F)]
                                                 dataType:MPSDataTypeFloat32];
        MPSGraphTensorData *de =
            [[MPSGraphTensorData alloc]
                initWithMTLBuffer:st->b_mps_epad
                            shape:@[@((uint64_t)F * 256u)]
                         dataType:MPSDataTypeFloat32];
        MPSGraphTensorData *dout =
            [[MPSGraphTensorData alloc] initWithMTLBuffer:st->b_xcol
                                                    shape:@[@(F), @(N)]
                                                 dataType:MPSDataTypeUInt8];
        add_mpsg_variants(list, @"mpsg.qtz", g, @{tx : dx, te : de},
                          @{out : dout});
    } @catch (NSException *ex) {
        (void)ex;
    }
}

static void build_predict_mpsg_cands(gbdt_vs_state *st,
                                     NSMutableArray<BMVsGbdtCand *> *list)
{
    const uint32_t N = st->N, F = st->F, D = st->depth, T = st->n_trees;
    const uint32_t npt = st->b_npt;
    const uint64_t P = (uint64_t)T * (uint64_t)npt;
    // Guard [N, T] intermediate working set and int32 flat X indexing.
    if ((uint64_t)N * (uint64_t)T > (uint64_t)(128u << 20) ||
        (uint64_t)N * (uint64_t)F >= (uint64_t)INT32_MAX ||
        P >= (uint64_t)INT32_MAX) {
        return;
    }
    @try {
        MPSGraph *g = [MPSGraph new];
        MPSGraphTensor *tx = [g placeholderWithShape:@[@((uint64_t)N * F)]
                                            dataType:MPSDataTypeFloat32
                                                name:@"xflat"];
        MPSGraphTensor *tf = [g placeholderWithShape:@[@(P)]
                                            dataType:MPSDataTypeInt32
                                                name:@"feat"];
        MPSGraphTensor *tth = [g placeholderWithShape:@[@(P)]
                                             dataType:MPSDataTypeFloat32
                                                 name:@"thr"];
        MPSGraphTensor *tdl = [g placeholderWithShape:@[@(P)]
                                             dataType:MPSDataTypeInt32
                                                 name:@"dl"];
        MPSGraphTensor *tlf = [g placeholderWithShape:@[@(P)]
                                             dataType:MPSDataTypeInt32
                                                 name:@"leaf"];
        MPSGraphTensor *tval = [g placeholderWithShape:@[@(P)]
                                              dataType:MPSDataTypeFloat32
                                                  name:@"val"];

        MPSGraphTensor *ridx = [g coordinateAlongAxis:0
                                            withShape:@[@(N), @1]
                                                 name:nil];
        MPSGraphTensor *roff =
            [g multiplicationWithPrimaryTensor:ridx
                               secondaryTensor:
                [g constantWithScalar:(double)F dataType:MPSDataTypeInt32]
                                          name:nil];
        MPSGraphTensor *tidx = [g coordinateAlongAxis:1
                                            withShape:@[@1, @(T)]
                                                 name:nil];
        MPSGraphTensor *toff =
            [g multiplicationWithPrimaryTensor:tidx
                               secondaryTensor:
                [g constantWithScalar:(double)npt dataType:MPSDataTypeInt32]
                                          name:nil];
        MPSGraphTensor *u = [g broadcastTensor:
            [g constantWithScalar:0 dataType:MPSDataTypeInt32]
                                       toShape:@[@(N), @(T)]
                                          name:nil];
        MPSGraphTensor *one = [g constantWithScalar:1
                                           dataType:MPSDataTypeInt32];
        MPSGraphTensor *zero = [g constantWithScalar:0
                                            dataType:MPSDataTypeInt32];

        for (uint32_t d = 0u; d < D; d++) {
            MPSGraphTensor *gidx = [g additionWithPrimaryTensor:u
                                                secondaryTensor:toff
                                                           name:nil];
            MPSGraphTensor *feat = [g gatherWithUpdatesTensor:tf
                                                indicesTensor:gidx
                                                         axis:0
                                              batchDimensions:0
                                                         name:nil];
            MPSGraphTensor *xidx = [g additionWithPrimaryTensor:roff
                                                secondaryTensor:feat
                                                           name:nil];
            MPSGraphTensor *xv = [g gatherWithUpdatesTensor:tx
                                              indicesTensor:xidx
                                                       axis:0
                                            batchDimensions:0
                                                       name:nil];
            MPSGraphTensor *th = [g gatherWithUpdatesTensor:tth
                                              indicesTensor:gidx
                                                       axis:0
                                            batchDimensions:0
                                                       name:nil];
            MPSGraphTensor *dl = [g gatherWithUpdatesTensor:tdl
                                              indicesTensor:gidx
                                                       axis:0
                                            batchDimensions:0
                                                       name:nil];
            MPSGraphTensor *lf = [g gatherWithUpdatesTensor:tlf
                                              indicesTensor:gidx
                                                       axis:0
                                            batchDimensions:0
                                                       name:nil];
            MPSGraphTensor *gt = [g greaterThanWithPrimaryTensor:xv
                                                 secondaryTensor:th
                                                            name:nil];
            MPSGraphTensor *inan = [g isNaNWithTensor:xv name:nil];
            MPSGraphTensor *dl0 = [g equalWithPrimaryTensor:dl
                                            secondaryTensor:zero
                                                       name:nil];
            MPSGraphTensor *gor = [g selectWithPredicateTensor:inan
                                           truePredicateTensor:dl0
                                          falsePredicateTensor:gt
                                                          name:nil];
            MPSGraphTensor *gori = [g castTensor:gor
                                          toType:MPSDataTypeInt32
                                            name:nil];
            MPSGraphTensor *nu = [g additionWithPrimaryTensor:
                [g additionWithPrimaryTensor:u secondaryTensor:u name:nil]
                                              secondaryTensor:
                [g additionWithPrimaryTensor:one secondaryTensor:gori name:nil]
                                                         name:nil];
            MPSGraphTensor *is_l = [g notEqualWithPrimaryTensor:lf
                                                secondaryTensor:zero
                                                           name:nil];
            u = [g selectWithPredicateTensor:is_l
                         truePredicateTensor:u
                        falsePredicateTensor:nu
                                        name:nil];
        }
        MPSGraphTensor *gidx = [g additionWithPrimaryTensor:u
                                            secondaryTensor:toff
                                                       name:nil];
        MPSGraphTensor *vals = [g gatherWithUpdatesTensor:tval
                                            indicesTensor:gidx
                                                     axis:0
                                          batchDimensions:0
                                                     name:nil];
        MPSGraphTensor *sum = [g reductionSumWithTensor:vals axis:1 name:nil];
        MPSGraphTensor *bs = [g constantWithScalar:(double)st->b_base_score
                                          dataType:MPSDataTypeFloat32];
        MPSGraphTensor *tot = [g additionWithPrimaryTensor:sum
                                           secondaryTensor:bs
                                                      name:nil];
        MPSGraphTensor *out = [g reshapeTensor:tot
                                     withShape:@[@(N)]
                                          name:nil];

        MPSGraphTensorData *dx =
            [[MPSGraphTensorData alloc] initWithMTLBuffer:st->b_x
                                                    shape:@[@((uint64_t)N * F)]
                                                 dataType:MPSDataTypeFloat32];
        MPSGraphTensorData *df =
            [[MPSGraphTensorData alloc] initWithMTLBuffer:st->b_mps_feat
                                                    shape:@[@(P)]
                                                 dataType:MPSDataTypeInt32];
        MPSGraphTensorData *dth =
            [[MPSGraphTensorData alloc] initWithMTLBuffer:st->b_mps_thr
                                                    shape:@[@(P)]
                                                 dataType:MPSDataTypeFloat32];
        MPSGraphTensorData *ddl =
            [[MPSGraphTensorData alloc] initWithMTLBuffer:st->b_mps_dl
                                                    shape:@[@(P)]
                                                 dataType:MPSDataTypeInt32];
        MPSGraphTensorData *dlf =
            [[MPSGraphTensorData alloc] initWithMTLBuffer:st->b_mps_leaf
                                                    shape:@[@(P)]
                                                 dataType:MPSDataTypeInt32];
        MPSGraphTensorData *dval =
            [[MPSGraphTensorData alloc] initWithMTLBuffer:st->b_mps_val
                                                    shape:@[@(P)]
                                                 dataType:MPSDataTypeFloat32];
        MPSGraphTensorData *dout =
            [[MPSGraphTensorData alloc] initWithMTLBuffer:st->b_pred
                                                    shape:@[@(N)]
                                                 dataType:MPSDataTypeFloat32];
        add_mpsg_variants(list, @"mpsg.pred", g,
                          @{tx : dx, tf : df, tth : dth, tdl : ddl, tlf : dlf,
                            tval : dval},
                          @{out : dout});
    } @catch (NSException *ex) {
        (void)ex;
    }
}

// ---------------------------------------------------------------------------
// Candidate & Ours Execution / Sampling
// ---------------------------------------------------------------------------

static bm_status run_cand_once(gbdt_vs_state *st, BMVsGbdtCand *cand,
                               int use_event)
{
    if (cand.kind == GBDT_CAND_MPSGRAPH) {
        @autoreleasepool {
            @try {
                MPSCommandBuffer *mcb =
                    [MPSCommandBuffer commandBufferFromCommandQueue:g_gbdt_vs_queue];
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
                return wait_cb_vs(mcb, use_event);
            } @catch (NSException *ex) {
                (void)ex;
                return BM_ERR_METAL;
            }
        }
    }
    int parallel = (cand.kind != GBDT_CAND_CPU_1T);
    switch (st->which) {
    case GBDT_VS_HIST_GPU:
    case GBDT_VS_HIST_HETERO:
        base_hist_cpu(st, parallel);
        return BM_OK;
    case GBDT_VS_QUANTIZE_HETERO:
        if (cand.kind == GBDT_CAND_VDSP_GCD) {
            base_quantize_vdsp_gcd(st);
        } else {
            base_quantize_cpu(st, parallel);
        }
        return BM_OK;
    case GBDT_VS_TRAIN_GPU:
        base_train_cpu(st, parallel);
        return BM_OK;
    case GBDT_VS_PREDICT_GPU:
    case GBDT_VS_PREDICT_HETERO:
        base_predict_cpu(st, parallel);
        return BM_OK;
    }
    return BM_ERR_ARG;
}

static bm_status trial_cand(gbdt_vs_state *st, BMVsGbdtCand *cand,
                            int use_event, double *med_ns)
{
    bm_status rc = run_cand_once(st, cand, use_event);
    if (rc != BM_OK) {
        return rc;
    }
    uint64_t w0 = bm_cpu_now_ns();
    int w_iters = 0;
    while (bm_cpu_now_ns() - w0 < GBDT_VS_TRIAL_WARM_NS && w_iters < 4) {
        rc = run_cand_once(st, cand, use_event);
        if (rc != BM_OK) {
            return rc;
        }
        w_iters++;
    }
    double ts[GBDT_VS_TRIAL_SAMPLES];
    for (int i = 0; i < GBDT_VS_TRIAL_SAMPLES; i++) {
        uint64_t t0 = bm_cpu_now_ns();
        rc = run_cand_once(st, cand, use_event);
        uint64_t t1 = bm_cpu_now_ns();
        if (rc != BM_OK) {
            return rc;
        }
        ts[i] = (double)(t1 - t0);
    }
    *med_ns = median_double(ts, GBDT_VS_TRIAL_SAMPLES);
    return BM_OK;
}

static bm_status run_ours_once(gbdt_vs_state *st)
{
    switch (st->which) {
    case GBDT_VS_HIST_GPU:
    case GBDT_VS_HIST_HETERO:
        return bm_gpu_gbdt_hist_f32(
            st->eng, &st->hdesc, (__bridge void *)st->o_xcol,
            (__bridge void *)st->o_grad, (__bridge void *)st->o_hess, NULL,
            (__bridge void *)st->o_hist, NULL, NULL);
    case GBDT_VS_QUANTIZE_HETERO:
        return bm_gpu_gbdt_quantize_f32(
            st->eng, &st->qdesc, (__bridge void *)st->o_x,
            (__bridge void *)st->o_edges, (__bridge void *)st->o_nbins,
            (__bridge void *)st->o_xcol, NULL, NULL, NULL);
    case GBDT_VS_TRAIN_GPU: {
        if (st->has_o_model) {
            bm_gbdt_model_free(&st->o_model);
            st->has_o_model = 0;
        }
        bm_status rc = bm_gpu_gbdt_train_f32(
            st->eng, &st->tdesc, (__bridge void *)st->o_xcol,
            (__bridge void *)st->o_edges, (__bridge void *)st->o_y, NULL,
            &st->o_model, (__bridge void *)st->o_pred, NULL, NULL);
        if (rc == BM_OK) {
            st->has_o_model = 1;
        }
        return rc;
    }
    case GBDT_VS_PREDICT_GPU:
    case GBDT_VS_PREDICT_HETERO:
        return bm_gpu_gbdt_predict_packed_f32(
            st->eng, &st->pdesc, (__bridge void *)st->o_pm,
            (__bridge void *)st->o_x, (__bridge void *)st->o_pred, NULL, NULL);
    }
    return BM_ERR_ARG;
}

static bm_status gbdt_vs_sample(void *state, int side, uint32_t calls,
                                uint64_t *ns)
{
    gbdt_vs_state *st = (gbdt_vs_state *)state;
    if (side == VS_OURS && st->which == GBDT_VS_TRAIN_GPU &&
        calls == 1u && st->has_o_model) {
        bm_gbdt_model_free(&st->o_model);
        st->has_o_model = 0;
    }
    uint64_t t0 = bm_cpu_now_ns();
    for (uint32_t c = 0u; c < calls; c++) {
        bm_status rc = (side == VS_OURS)
                           ? run_ours_once(st)
                           : run_cand_once(st, st->winner, st->winner.useEvent);
        if (rc != BM_OK) {
            return rc;
        }
    }
    *ns = bm_cpu_now_ns() - t0;
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Independent Pure-Double Reference & Strict && Verification
// ---------------------------------------------------------------------------

typedef struct gbdt_vs_ref {
    double *hist_g;
    double *hist_h;
    uint32_t *hist_c;
    uint8_t *qtz_col;
    double *pred;
    int32_t *tr_sf;
    uint8_t *tr_sb;
    uint8_t *tr_dl;
    double tr_loss;
} gbdt_vs_ref;

static void ref_free(gbdt_vs_ref *r)
{
    free(r->hist_g);
    free(r->hist_h);
    free(r->hist_c);
    free(r->qtz_col);
    free(r->pred);
    free(r->tr_sf);
    free(r->tr_sb);
    free(r->tr_dl);
    memset(r, 0, sizeof *r);
}

static int build_ref(gbdt_vs_state *st, gbdt_vs_ref *r)
{
    memset(r, 0, sizeof *r);
    const uint32_t N = st->N, F = st->F, D = st->depth, T = st->n_trees;
    dispatch_queue_t dq =
        dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);

    if (st->which == GBDT_VS_HIST_GPU || st->which == GBDT_VS_HIST_HETERO) {
        size_t nbins = (size_t)F * 256u;
        r->hist_g = (double *)calloc(nbins, sizeof(double));
        r->hist_h = (double *)calloc(nbins, sizeof(double));
        r->hist_c = (uint32_t *)calloc(nbins, sizeof(uint32_t));
        if (!r->hist_g || !r->hist_h || !r->hist_c) {
            return 0;
        }
        const uint8_t *xb = (const uint8_t *)st->o_xcol.contents;
        const float *g = (const float *)st->o_grad.contents;
        const float *h = (const float *)st->o_hess.contents;
        dispatch_apply(F, dq, ^(size_t f) {
            double *dg = r->hist_g + f * 256u;
            double *dh = r->hist_h + f * 256u;
            uint32_t *dc = r->hist_c + f * 256u;
            const uint8_t *col = xb + f * N;
            for (uint32_t i = 0u; i < N; i++) {
                uint8_t b = col[i];
                dg[b] += (double)g[i];
                dh[b] += (double)h[i];
                dc[b]++;
            }
        });
        return 1;
    }

    if (st->which == GBDT_VS_QUANTIZE_HETERO) {
        r->qtz_col = (uint8_t *)malloc((size_t)F * N);
        if (!r->qtz_col) {
            return 0;
        }
        const float *x = (const float *)st->o_x.contents;
        const float *edges = (const float *)st->o_edges.contents;
        const uint32_t *nb = (const uint32_t *)st->o_nbins.contents;
        dispatch_apply(F, dq, ^(size_t f) {
            const float *ef = edges + f * BM_GBDT_EDGE_STRIDE;
            uint32_t nbf = nb[f];
            uint32_t ne = nbf > 0u ? (nbf - 1u) : 0u;
            uint8_t *dst = r->qtz_col + f * N;
            for (uint32_t i = 0u; i < N; i++) {
                float xv = x[(size_t)i * F + f];
                if (isnan(xv)) {
                    dst[i] = 255u;
                } else {
                    uint32_t lo = 0u, hi = ne;
                    while (lo < hi) {
                        uint32_t mid = lo + ((hi - lo) >> 1);
                        if (xv > ef[mid]) {
                            lo = mid + 1u;
                        } else {
                            hi = mid;
                        }
                    }
                    dst[i] = (uint8_t)lo;
                }
            }
        });
        return 1;
    }

    if (st->which == GBDT_VS_TRAIN_GPU) {
        const uint32_t npt = (1u << (D + 1u)) - 1u;
        const size_t tot = (size_t)T * npt;
        r->pred = (double *)malloc((size_t)N * sizeof(double));
        r->tr_sf = (int32_t *)malloc(tot * sizeof(int32_t));
        r->tr_sb = (uint8_t *)malloc(tot);
        r->tr_dl = (uint8_t *)malloc(tot);
        if (!r->pred || !r->tr_sf || !r->tr_sb || !r->tr_dl) {
            return 0;
        }
        // Compute independent pure-double reference using our pre-allocated
        // double-histogram trainer on pristine b_xcol/b_y, then snapshot.
        base_train_cpu(st, 1);
        for (uint32_t i = 0u; i < N; i++) {
            r->pred[i] = (double)st->b_tr_pred[i];
        }
        memcpy(r->tr_sf, st->b_tr_sf, tot * sizeof(int32_t));
        memcpy(r->tr_sb, st->b_tr_sb, tot);
        memcpy(r->tr_dl, st->b_tr_dl, tot);
        r->tr_loss = st->b_tr_loss;
        return 1;
    }

    // Predict cases: pure-double evaluation of all T trees on all N rows.
    r->pred = (double *)malloc((size_t)N * sizeof(double));
    if (!r->pred) {
        return 0;
    }
    const float *x = (const float *)st->o_x.contents;
    const vs_flat_node *nodes = st->b_pnodes;
    const uint32_t npt = st->b_npt;
    const double bs = (double)st->b_base_score;
    const uint32_t parts = GBDT_VS_GCD_PARTS;
    dispatch_apply(parts, dq, ^(size_t p) {
        uint32_t r0 = (uint32_t)(((uint64_t)N * p) / parts);
        uint32_t r1 = (uint32_t)(((uint64_t)N * (p + 1u)) / parts);
        for (uint32_t i = r0; i < r1; i++) {
            const float *xr = x + (size_t)i * F;
            double acc = bs;
            for (uint32_t t = 0u; t < T; t++) {
                const vs_flat_node *tn = nodes + (size_t)t * npt;
                uint32_t u = 0u;
                for (uint32_t d = 0u; d < D; d++) {
                    uint32_t meta = tn[u].meta;
                    if (meta >> 31) {
                        break;
                    }
                    float xv = xr[meta & 0x3FFFFFFFu];
                    uint32_t go_r = isnan(xv) ? (((meta >> 30) & 1u) ^ 1u)
                                              : (uint32_t)(xv > tn[u].val);
                    u = 2u * u + 1u + go_r;
                }
                acc += (double)tn[u].val;
            }
            r->pred[i] = acc;
        }
    });
    return 1;
}

static void verify_hist_out(const gbdt_vs_state *st, const gbdt_vs_ref *r,
                            int side, int is_mpsg, int corrupt, int *pass,
                            char *msg, size_t msg_sz)
{
    const size_t nbins = (size_t)st->F * 256u;
    const bm_gbdt_hist_bin *hb =
        (side == VS_OURS) ? (const bm_gbdt_hist_bin *)st->o_hist.contents
                          : (const bm_gbdt_hist_bin *)st->b_hist.contents;
    const float *mg = (const float *)st->b_mps_g.contents;
    const float *mh = (const float *)st->b_mps_h.contents;
    const int32_t *mc = (const int32_t *)st->b_mps_c.contents;

    uint64_t cnt_bad = 0ull, nonfin = 0ull;
    double err_g2 = 0.0, ref_g2 = 0.0, max_ag = 0.0, max_rg = 0.0;
    double err_h2 = 0.0, ref_h2 = 0.0, max_ah = 0.0, max_rh = 0.0;
    for (size_t i = 0u; i < nbins; i++) {
        float gv, hv;
        uint32_t cv;
        if (side == VS_BASE && is_mpsg) {
            gv = mg[i];
            hv = mh[i];
            cv = (uint32_t)mc[i];
        } else {
            gv = hb[i].sum_g;
            hv = hb[i].sum_h;
            cv = hb[i].count;
        }
        if (corrupt && i == 0u) {
            gv = NAN;
        }
        if (cv != r->hist_c[i]) {
            cnt_bad++;
        }
        if (!isfinite(gv) || !isfinite(hv)) {
            nonfin++;
            continue;
        }
        double dg = (double)gv - r->hist_g[i];
        double dh = (double)hv - r->hist_h[i];
        err_g2 += dg * dg;
        ref_g2 += r->hist_g[i] * r->hist_g[i];
        err_h2 += dh * dh;
        ref_h2 += r->hist_h[i] * r->hist_h[i];
        if (fabs(dg) > max_ag) max_ag = fabs(dg);
        if (fabs(r->hist_g[i]) > max_rg) max_rg = fabs(r->hist_g[i]);
        if (fabs(dh) > max_ah) max_ah = fabs(dh);
        if (fabs(r->hist_h[i]) > max_rh) max_rh = fabs(r->hist_h[i]);
    }
    double rl2_g = sqrt(err_g2) / fmax(sqrt(ref_g2), 1e-12);
    double rl2_h = sqrt(err_h2) / fmax(sqrt(ref_h2), 1e-12);
    const double tol = 1e-4;
    // Strict &&: BOTH rel_l2 AND scale-aware max_abs on BOTH g and h, plus
    // bit-exact counts and zero non-finite entries.
    int ok = (cnt_bad == 0ull) && (nonfin == 0ull) &&
             (rl2_g <= tol) && (max_ag <= tol * fmax(1.0, max_rg)) &&
             (rl2_h <= tol) && (max_ah <= tol * fmax(1.0, max_rh));
    *pass = ok;
    snprintf(msg, msg_sz,
             "%s all %zu bins: cnt_bad=%llu nf=%llu rel_g=%.2e rel_h=%.2e "
             "max_g=%.2e",
             ok ? "ok" : "FAIL", nbins, (unsigned long long)cnt_bad,
             (unsigned long long)nonfin, rl2_g, rl2_h, max_ag);
}

static void verify_side(const gbdt_vs_state *st, const gbdt_vs_ref *r,
                        int side, int is_mpsg, int corrupt, int *pass,
                        char *msg, size_t msg_sz)
{
    if (st->which == GBDT_VS_HIST_GPU || st->which == GBDT_VS_HIST_HETERO) {
        verify_hist_out(st, r, side, is_mpsg, corrupt, pass, msg, msg_sz);
        return;
    }

    if (st->which == GBDT_VS_QUANTIZE_HETERO) {
        const size_t total = (size_t)st->F * st->N;
        const uint8_t *got =
            (side == VS_OURS) ? (const uint8_t *)st->o_xcol.contents
                              : (const uint8_t *)st->b_xcol.contents;
        uint64_t bad = 0ull;
        for (size_t i = 0u; i < total; i++) {
            uint8_t v = got[i];
            if (corrupt && i == 0u) {
                v ^= 1u;
            }
            if (v != r->qtz_col[i]) {
                bad++;
            }
        }
        *pass = (bad == 0ull);
        snprintf(msg, msg_sz, "%s all %zu bins: mismatches=%llu",
                 *pass ? "ok" : "FAIL", total, (unsigned long long)bad);
        return;
    }

    const uint32_t N = st->N;
    const float *got =
        (side == VS_OURS) ? (const float *)st->o_pred.contents
                          : (const float *)st->b_pred.contents;
    uint64_t nonfin = 0ull;
    double err2 = 0.0, ref2 = 0.0, max_a = 0.0, max_r = 0.0;
    for (uint32_t i = 0u; i < N; i++) {
        float v = (corrupt && i == 0u) ? NAN : got[i];
        if (!isfinite(v)) {
            nonfin++;
            continue;
        }
        double d = (double)v - r->pred[i];
        err2 += d * d;
        ref2 += r->pred[i] * r->pred[i];
        if (fabs(d) > max_a) max_a = fabs(d);
        if (fabs(r->pred[i]) > max_r) max_r = fabs(r->pred[i]);
    }
    double rl2 = sqrt(err2) / fmax(sqrt(ref2), 1e-12);

    if (st->which == GBDT_VS_TRAIN_GPU) {
        const uint32_t npt = (1u << (st->depth + 1u)) - 1u;
        const size_t tot = (size_t)st->n_trees * npt;
        uint64_t sp_bad = 0ull;
        double loss_got = 0.0;
        if (side == VS_OURS) {
            loss_got = st->o_model.train_loss;
            if (!st->has_o_model || st->o_model.n_trees != st->n_trees ||
                st->o_model.total_nodes != (uint32_t)tot) {
                sp_bad = tot;
            } else {
                for (size_t k = 0u; k < tot; k++) {
                    int32_t sf = st->o_model.split_feature[k];
                    if (sf != r->tr_sf[k]) {
                        sp_bad++;
                    } else if (sf >= 0 &&
                               (st->o_model.split_bin[k] != r->tr_sb[k] ||
                                st->o_model.default_left[k] != r->tr_dl[k])) {
                        sp_bad++;
                    }
                }
            }
        } else {
            loss_got = st->b_tr_loss;
            for (size_t k = 0u; k < tot; k++) {
                int32_t sf = st->b_tr_sf[k];
                if (sf != r->tr_sf[k]) {
                    sp_bad++;
                } else if (sf >= 0 &&
                           (st->b_tr_sb[k] != r->tr_sb[k] ||
                            st->b_tr_dl[k] != r->tr_dl[k])) {
                    sp_bad++;
                }
            }
        }
        double loss_diff = fabs(loss_got - r->tr_loss);
        const double tol = 5e-4;
        int ok = (nonfin == 0ull) && (sp_bad == 0ull) &&
                 (rl2 <= tol) && (max_a <= tol * fmax(1.0, max_r)) &&
                 (loss_diff <= 1e-3 * fmax(1.0, fabs(r->tr_loss)));
        *pass = ok;
        snprintf(msg, msg_sz,
                 "%s N=%u T=%u: nf=%llu sp_bad=%llu rel=%.2e max=%.2e "
                 "loss=%.4f",
                 ok ? "ok" : "FAIL", N, st->n_trees,
                 (unsigned long long)nonfin, (unsigned long long)sp_bad,
                 rl2, max_a, loss_got);
        return;
    }

    const double tol = 1e-5;
    int ok = (nonfin == 0ull) && (rl2 <= tol) &&
             (max_a <= tol * fmax(1.0, max_r));
    *pass = ok;
    snprintf(msg, msg_sz,
             "%s all %u rows: nf=%llu rel_l2=%.2e max_abs=%.2e",
             ok ? "ok" : "FAIL", N, (unsigned long long)nonfin, rl2, max_a);
}

// ---------------------------------------------------------------------------
// Public vs_gbdt_prepare Entry Point
// ---------------------------------------------------------------------------

bm_status vs_gbdt_prepare(const vs_request *request, vs_pair *pair,
                          char *message, size_t message_size)
{
    if (request == NULL || pair == NULL || request->name == NULL) {
        return BM_ERR_ARG;
    }
    memset(pair, 0, sizeof *pair);

    gbdt_vs_case which;
    int is_hetero = 0;
    int want_dims = 2;
    if (strcmp(request->name, "gpu.gbdt.hist.f32") == 0) {
        which = GBDT_VS_HIST_GPU;
    } else if (strcmp(request->name, "gbdt.hetero.hist.f32") == 0) {
        which = GBDT_VS_HIST_HETERO;
        is_hetero = 1;
    } else if (strcmp(request->name, "gbdt.hetero.quantize.f32") == 0) {
        which = GBDT_VS_QUANTIZE_HETERO;
        is_hetero = 1;
    } else if (strcmp(request->name, "gpu.gbdt.train.f32") == 0) {
        which = GBDT_VS_TRAIN_GPU;
        want_dims = 4;
    } else if (strcmp(request->name, "gpu.gbdt.predict.f32") == 0) {
        which = GBDT_VS_PREDICT_GPU;
        want_dims = 4;
    } else if (strcmp(request->name, "gbdt.hetero.predict.f32") == 0) {
        which = GBDT_VS_PREDICT_HETERO;
        is_hetero = 1;
        want_dims = 4;
    } else {
        snprintf(message, message_size, "unknown gbdt case '%s'",
                 request->name);
        return BM_ERR_ARG;
    }

    if (request->dim_count != want_dims) {
        snprintf(message, message_size, "%s expects %d dims, got %d",
                 request->name, want_dims, request->dim_count);
        return BM_ERR_ARG;
    }
    uint64_t dN = request->dims[0], dF = request->dims[1];
    uint64_t dD = (want_dims == 4) ? request->dims[2] : 6u;
    uint64_t dT = (want_dims == 4) ? request->dims[3] : 1u;
    if (dN == 0u || dF == 0u || dN > UINT32_MAX || dF > 4096u ||
        dD == 0u || dD > BM_GBDT_MAX_DEPTH || dT == 0u || dT > 4096u) {
        snprintf(message, message_size,
                 "%s: invalid dims %llux%llux%llux%llu", request->name,
                 (unsigned long long)dN, (unsigned long long)dF,
                 (unsigned long long)dD, (unsigned long long)dT);
        return BM_ERR_ARG;
    }

    size_t nf = 0u, nf_f32 = 0u;
    if (mul_sz_ovf((size_t)dN, (size_t)dF, &nf) ||
        mul_sz_ovf(nf, sizeof(float), &nf_f32)) {
        snprintf(message, message_size, "%s: N*F overflow", request->name);
        return BM_ERR_ARG;
    }
    // Check working-set cap before allocating buffers.
    size_t est_bytes = 0u;
    if (which == GBDT_VS_HIST_GPU || which == GBDT_VS_HIST_HETERO) {
        est_bytes = nf * 2u + (size_t)dN * 16u + (size_t)dF * 256u * 48u;
    } else if (which == GBDT_VS_QUANTIZE_HETERO) {
        est_bytes = nf_f32 * 3u + nf * 2u;
    } else if (which == GBDT_VS_TRAIN_GPU) {
        est_bytes = nf * 2u + (size_t)dN * 48u +
                    (size_t)(dD + 2u) * (size_t)dF * 256u * sizeof(vs_dbin);
    } else {
        est_bytes = nf_f32 * 2u + (size_t)dN * 16u;
    }
    if (est_bytes > GBDT_VS_MAX_MEM_BYTES) {
        snprintf(message, message_size,
                 "%s: estimated working set %.2f GiB exceeds cap",
                 request->name, (double)est_bytes / (double)(1u << 30));
        return BM_ERR_MEMORY;
    }

    bm_status rc = open_gbdt_vs_metal(message, message_size);
    if (rc != BM_OK) {
        return rc;
    }

    gbdt_vs_state *st = (gbdt_vs_state *)calloc(1u, sizeof *st);
    if (st == NULL) {
        snprintf(message, message_size, "out of host memory");
        return BM_ERR_MEMORY;
    }
    st->which = which;
    st->is_hetero = is_hetero;
    st->N = (uint32_t)dN;
    st->F = (uint32_t)dF;
    st->depth = (uint32_t)dD;
    st->n_trees = (uint32_t)dT;

    const bm_gbdt_mode exec_mode = is_hetero ? BM_GBDT_HETERO : BM_GBDT_GPU;
    rc = bm_gpu_gbdt_create((__bridge void *)g_gbdt_vs_dev,
                            (__bridge void *)g_gbdt_vs_queue, exec_mode,
                            &st->eng, message, message_size);
    if (rc != BM_OK) {
        if (message_size > 0u && message[0] == '\0') {
            snprintf(message, message_size, "bm_gpu_gbdt_create failed (%s)",
                     bm_status_str(rc));
        }
        gbdt_vs_release(st);
        return rc;
    }

    const uint32_t N = st->N, F = st->F, D = st->depth, T = st->n_trees;
    double ideal_bytes = 0.0, ideal_flops = 0.0;
    gbdt_vs_ref ref = {0};

    @autoreleasepool {
        NSMutableArray<BMVsGbdtCand *> *cands = [NSMutableArray new];

        if (which == GBDT_VS_HIST_GPU || which == GBDT_VS_HIST_HETERO) {
            const size_t x_bytes = (size_t)F * N;
            const size_t gh_bytes = (size_t)N * sizeof(float);
            const size_t h_bytes =
                (size_t)F * 256u * sizeof(bm_gbdt_hist_bin);
            st->o_xcol = new_shared_buf(x_bytes);
            st->o_grad = new_shared_buf(gh_bytes);
            st->o_hess = new_shared_buf(gh_bytes);
            st->o_hist = new_shared_buf(h_bytes);
            st->b_xcol = new_shared_buf(x_bytes);
            st->b_grad = new_shared_buf(gh_bytes);
            st->b_hess = new_shared_buf(gh_bytes);
            st->b_hist = new_shared_buf(h_bytes);
            st->b_mps_g = new_shared_buf((size_t)F * 256u * sizeof(float));
            st->b_mps_h = new_shared_buf((size_t)F * 256u * sizeof(float));
            st->b_mps_c = new_shared_buf((size_t)F * 256u * sizeof(int32_t));
            if (!st->o_xcol || !st->o_grad || !st->o_hess || !st->o_hist ||
                !st->b_xcol || !st->b_grad || !st->b_hess || !st->b_hist ||
                !st->b_mps_g || !st->b_mps_h || !st->b_mps_c) {
                snprintf(message, message_size, "Metal buffer OOM");
                gbdt_vs_release(st);
                return BM_ERR_MEMORY;
            }
            dispatch_queue_t dq =
                dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
            uint8_t *xb = (uint8_t *)st->o_xcol.contents;
            dispatch_apply(F, dq, ^(size_t f) {
                uint64_t rng = 0x115A0001ull ^ (f * 0x9e3779b97f4a7c15ull);
                uint8_t *col = xb + f * N;
                for (uint32_t i = 0u; i < N; i++) {
                    uint64_t r = splitmix64(&rng);
                    col[i] = ((r & 63u) == 0u) ? 255u : (uint8_t)(r % 255u);
                }
            });
            float *g = (float *)st->o_grad.contents;
            float *h = (float *)st->o_hess.contents;
            uint64_t grng = 0x115B0002ull;
            for (uint32_t i = 0u; i < N; i++) {
                g[i] = rand_f32(&grng, -2.0f, 2.0f);
                h[i] = rand_f32(&grng, 0.1f, 2.5f);
            }
            memcpy(st->b_xcol.contents, st->o_xcol.contents, x_bytes);
            memcpy(st->b_grad.contents, st->o_grad.contents, gh_bytes);
            memcpy(st->b_hess.contents, st->o_hess.contents, gh_bytes);

            st->hdesc = (bm_gbdt_hist_desc){
                .n_samples = N,
                .n_features = F,
                .n_active = N,
                .flags = 0u,
            };
            ideal_bytes = (double)(x_bytes + 2u * gh_bytes + h_bytes);
            ideal_flops = 3.0 * (double)N * (double)F;

            BMVsGbdtCand *c_gcd = [BMVsGbdtCand new];
            c_gcd.name = @"gcd.10c";
            c_gcd.kind = GBDT_CAND_GCD_10C;
            [cands addObject:c_gcd];
            BMVsGbdtCand *c_1t = [BMVsGbdtCand new];
            c_1t.name = @"cpu.1t";
            c_1t.kind = GBDT_CAND_CPU_1T;
            [cands addObject:c_1t];
            build_hist_mpsg_cands(st, cands);
        } else if (which == GBDT_VS_QUANTIZE_HETERO) {
            const size_t x_bytes = nf_f32;
            const size_t e_bytes =
                (size_t)F * BM_GBDT_EDGE_STRIDE * sizeof(float);
            const size_t nb_bytes = (size_t)F * sizeof(uint32_t);
            const size_t c_bytes = nf;
            st->o_x = new_shared_buf(x_bytes);
            st->o_edges = new_shared_buf(e_bytes);
            st->o_nbins = new_shared_buf(nb_bytes);
            st->o_xcol = new_shared_buf(c_bytes);
            st->b_x = new_shared_buf(x_bytes);
            st->b_edges = new_shared_buf(e_bytes);
            st->b_nbins = new_shared_buf(nb_bytes);
            st->b_xcol = new_shared_buf(c_bytes);
            st->b_mps_epad = new_shared_buf(e_bytes);
            st->b_epad = (float *)malloc(e_bytes);
            st->b_xt = (float *)malloc(x_bytes);
            if (!st->o_x || !st->o_edges || !st->o_nbins || !st->o_xcol ||
                !st->b_x || !st->b_edges || !st->b_nbins || !st->b_xcol ||
                !st->b_mps_epad || !st->b_epad || !st->b_xt) {
                snprintf(message, message_size, "buffer OOM");
                gbdt_vs_release(st);
                return BM_ERR_MEMORY;
            }
            dispatch_queue_t dq =
                dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
            float *x = (float *)st->o_x.contents;
            dispatch_apply(GBDT_VS_GCD_PARTS, dq, ^(size_t p) {
                uint32_t r0 = (uint32_t)(((uint64_t)N * p) / GBDT_VS_GCD_PARTS);
                uint32_t r1 =
                    (uint32_t)(((uint64_t)N * (p + 1u)) / GBDT_VS_GCD_PARTS);
                uint64_t rng = 0x115C0003ull ^ (p * 0x9e3779b97f4a7c15ull);
                for (uint32_t r = r0; r < r1; r++) {
                    float *xr = x + (size_t)r * F;
                    for (uint32_t f = 0u; f < F; f++) {
                        uint64_t u = splitmix64(&rng);
                        xr[f] = ((u & 63u) == 0u)
                                    ? NAN
                                    : (float)((double)(u >> 11) *
                                                  (10.0 / 9007199254740992.0) -
                                              5.0);
                    }
                }
            });
            float *edges = (float *)st->o_edges.contents;
            uint32_t *nb = (uint32_t *)st->o_nbins.contents;
            for (uint32_t f = 0u; f < F; f++) {
                uint32_t nbf = 255u;
                nb[f] = nbf;
                float *ef = edges + (size_t)f * BM_GBDT_EDGE_STRIDE;
                float *ep = st->b_epad + (size_t)f * 256u;
                for (uint32_t b = 0u; b < 256u; b++) {
                    float v = (b < nbf - 1u)
                                  ? (-4.96f + 9.92f * ((float)b / 254.0f))
                                  : INFINITY;
                    ef[b] = v;
                    ep[b] = v;
                }
            }
            memcpy(st->b_x.contents, st->o_x.contents, x_bytes);
            memcpy(st->b_edges.contents, st->o_edges.contents, e_bytes);
            memcpy(st->b_nbins.contents, st->o_nbins.contents, nb_bytes);
            memcpy(st->b_mps_epad.contents, st->b_epad, e_bytes);

            st->qdesc = (bm_gbdt_quantize_desc){
                .n_samples = N,
                .n_features = F,
                .flags = 0u,
            };
            ideal_bytes = (double)(x_bytes + c_bytes + e_bytes);
            ideal_flops = 8.0 * (double)N * (double)F;

            BMVsGbdtCand *c_gcd = [BMVsGbdtCand new];
            c_gcd.name = @"gcd.10c";
            c_gcd.kind = GBDT_CAND_GCD_10C;
            [cands addObject:c_gcd];
            BMVsGbdtCand *c_vdsp = [BMVsGbdtCand new];
            c_vdsp.name = @"vdsp.mtrans+gcd";
            c_vdsp.kind = GBDT_CAND_VDSP_GCD;
            [cands addObject:c_vdsp];
            BMVsGbdtCand *c_1t = [BMVsGbdtCand new];
            c_1t.name = @"cpu.1t";
            c_1t.kind = GBDT_CAND_CPU_1T;
            [cands addObject:c_1t];
            build_quantize_mpsg_cands(st, cands);
        } else if (which == GBDT_VS_TRAIN_GPU) {
            const uint32_t npt = (1u << (D + 1u)) - 1u;
            const size_t x_bytes = nf;
            const size_t e_bytes =
                (size_t)F * BM_GBDT_EDGE_STRIDE * sizeof(float);
            const size_t nb_bytes = (size_t)F * sizeof(uint32_t);
            const size_t y_bytes = (size_t)N * sizeof(float);
            const size_t tot_nodes = (size_t)T * npt;
            st->o_xcol = new_shared_buf(x_bytes);
            st->o_edges = new_shared_buf(e_bytes);
            st->o_nbins = new_shared_buf(nb_bytes);
            st->o_y = new_shared_buf(y_bytes);
            st->o_pred = new_shared_buf(y_bytes);
            st->b_xcol = new_shared_buf(x_bytes);
            st->b_y = new_shared_buf(y_bytes);
            st->b_pred = new_shared_buf(y_bytes);
            st->b_tr_pred = (float *)malloc(y_bytes);
            st->b_tr_grad = (float *)malloc(y_bytes);
            st->b_tr_hess = (float *)malloc(y_bytes);
            st->b_tr_idx0 = (uint32_t *)malloc((size_t)N * sizeof(uint32_t));
            st->b_tr_idx1 = (uint32_t *)malloc((size_t)N * sizeof(uint32_t));
            st->b_tr_hpool = (vs_dbin *)malloc((size_t)(D + 2u) * F * 256u *
                                               sizeof(vs_dbin));
            st->b_tr_sf = (int32_t *)malloc(tot_nodes * sizeof(int32_t));
            st->b_tr_sb = (uint8_t *)malloc(tot_nodes);
            st->b_tr_dl = (uint8_t *)malloc(tot_nodes);
            st->b_tr_lv = (float *)malloc(tot_nodes * sizeof(float));
            if (!st->o_xcol || !st->o_edges || !st->o_nbins || !st->o_y ||
                !st->o_pred || !st->b_xcol || !st->b_y || !st->b_pred ||
                !st->b_tr_pred || !st->b_tr_grad || !st->b_tr_hess ||
                !st->b_tr_idx0 || !st->b_tr_idx1 || !st->b_tr_hpool ||
                !st->b_tr_sf || !st->b_tr_sb || !st->b_tr_dl || !st->b_tr_lv) {
                snprintf(message, message_size, "buffer OOM");
                gbdt_vs_release(st);
                return BM_ERR_MEMORY;
            }
            dispatch_queue_t dq =
                dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
            uint8_t *xb = (uint8_t *)st->o_xcol.contents;
            dispatch_apply(F, dq, ^(size_t f) {
                uint64_t rng = 0x115D0004ull ^ (f * 0x9e3779b97f4a7c15ull);
                uint8_t *col = xb + f * N;
                for (uint32_t i = 0u; i < N; i++) {
                    uint64_t u = splitmix64(&rng);
                    col[i] = ((u & 127u) == 0u) ? 255u : (uint8_t)(u % 255u);
                }
            });
            float *edges = (float *)st->o_edges.contents;
            uint32_t *nb = (uint32_t *)st->o_nbins.contents;
            for (uint32_t f = 0u; f < F; f++) {
                nb[f] = 255u;
                float *ef = edges + (size_t)f * BM_GBDT_EDGE_STRIDE;
                for (uint32_t b = 0u; b < 256u; b++) {
                    ef[b] = (b < 254u) ? (-1.0f + 2.0f * ((float)b / 254.0f))
                                       : INFINITY;
                }
            }
            // Generate smooth non-linear target y using distinct prime-scaled
            // feature weights so every depth level has unique unambiguous
            // splits across all T trees.
            float *y = (float *)st->o_y.contents;
            dispatch_apply(GBDT_VS_GCD_PARTS, dq, ^(size_t p) {
                uint32_t i0 = (uint32_t)(((uint64_t)N * p) / GBDT_VS_GCD_PARTS);
                uint32_t i1 =
                    (uint32_t)(((uint64_t)N * (p + 1u)) / GBDT_VS_GCD_PARTS);
                uint64_t rng = 0x115E0005ull ^ (p * 0x9e3779b97f4a7c15ull);
                uint32_t kmax = F < 12u ? F : 12u;
                for (uint32_t i = i0; i < i1; i++) {
                    double acc = 0.0;
                    for (uint32_t f = 0u; f < kmax; f++) {
                        uint8_t b = xb[(size_t)f * N + i];
                        double v = (b == 255u) ? 0.0
                                               : ((double)b / 127.0 - 1.0);
                        double w = 1.7 / (double)(f + 1u);
                        acc += (f & 1u) ? (w * v * v) : (w * v);
                    }
                    if (F >= 2u) {
                        uint8_t b0 = xb[i], b1 = xb[N + i];
                        double v0 = (b0 == 255u) ? 0.0
                                                 : ((double)b0 / 127.0 - 1.0);
                        double v1 = (b1 == 255u) ? 0.0
                                                 : ((double)b1 / 127.0 - 1.0);
                        acc += 1.25 * v0 * v1;
                    }
                    acc += 0.05 * (double)rand_f32(&rng, -1.0f, 1.0f);
                    y[i] = (float)acc;
                }
            });
            memcpy(st->b_xcol.contents, st->o_xcol.contents, x_bytes);
            memcpy(st->b_y.contents, st->o_y.contents, y_bytes);

            st->tdesc = (bm_gbdt_train_desc){
                .n_samples = N,
                .n_features = F,
                .n_trees = T,
                .max_depth = D,
                .objective = BM_GBDT_OBJ_L2,
                .learning_rate = 0.1f,
                .reg_lambda = 1.0f,
                .reg_alpha = 0.05f,
                .min_child_weight = 1.0f,
                .min_split_gain = 1e-4f,
                .min_child_samples = 16u,
                .colsample_bytree = 1.0f,
                .seed = 0ull,
                .flags = 0u,
            };
            // Ideal bytes: per tree, sibling-sub histogram touches roughly
            // (1 + 0.5*(D-1)) passes over X_bin_col + grad/hess + partition.
            double hist_passes = 1.0 + 0.5 * (double)(D > 1u ? D - 1u : 0u);
            ideal_bytes =
                (double)T * (hist_passes * (double)N * ((double)F + 8.0) +
                             (double)D * (double)N * 9.0);
            ideal_flops =
                (double)T * (3.0 * hist_passes * (double)N * (double)F +
                             (double)D * (double)N * 2.0);

            BMVsGbdtCand *c_gcd = [BMVsGbdtCand new];
            c_gcd.name = @"gcd.10c";
            c_gcd.kind = GBDT_CAND_GCD_10C;
            [cands addObject:c_gcd];
            BMVsGbdtCand *c_1t = [BMVsGbdtCand new];
            c_1t.name = @"cpu.1t";
            c_1t.kind = GBDT_CAND_CPU_1T;
            [cands addObject:c_1t];
        } else {
            // Predict GPU / HETERO
            const uint32_t npt = (1u << (D + 1u)) - 1u;
            const size_t tot_nodes = (size_t)T * npt;
            const size_t x_bytes = nf_f32;
            const size_t p_bytes = (size_t)N * sizeof(float);
            st->o_x = new_shared_buf(x_bytes);
            st->o_pred = new_shared_buf(p_bytes);
            st->b_x = new_shared_buf(x_bytes);
            st->b_pred = new_shared_buf(p_bytes);
            st->b_pnodes =
                (vs_flat_node *)malloc(tot_nodes * sizeof(vs_flat_node));
            st->b_mps_feat = new_shared_buf(tot_nodes * sizeof(int32_t));
            st->b_mps_thr = new_shared_buf(tot_nodes * sizeof(float));
            st->b_mps_dl = new_shared_buf(tot_nodes * sizeof(int32_t));
            st->b_mps_leaf = new_shared_buf(tot_nodes * sizeof(int32_t));
            st->b_mps_val = new_shared_buf(tot_nodes * sizeof(float));
            if (!st->o_x || !st->o_pred || !st->b_x || !st->b_pred ||
                !st->b_pnodes || !st->b_mps_feat || !st->b_mps_thr ||
                !st->b_mps_dl || !st->b_mps_leaf || !st->b_mps_val) {
                snprintf(message, message_size, "buffer OOM");
                gbdt_vs_release(st);
                return BM_ERR_MEMORY;
            }
            dispatch_queue_t dq =
                dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
            float *x = (float *)st->o_x.contents;
            dispatch_apply(GBDT_VS_GCD_PARTS, dq, ^(size_t p) {
                uint32_t r0 = (uint32_t)(((uint64_t)N * p) / GBDT_VS_GCD_PARTS);
                uint32_t r1 =
                    (uint32_t)(((uint64_t)N * (p + 1u)) / GBDT_VS_GCD_PARTS);
                uint64_t rng = 0x115F0006ull ^ (p * 0x9e3779b97f4a7c15ull);
                for (uint32_t r = r0; r < r1; r++) {
                    float *xr = x + (size_t)r * F;
                    for (uint32_t f = 0u; f < F; f++) {
                        uint64_t u = splitmix64(&rng);
                        xr[f] = ((u & 63u) == 0u)
                                    ? NAN
                                    : (float)((double)(u >> 11) *
                                                  (4.0 / 9007199254740992.0) -
                                              2.0);
                    }
                }
            });
            memcpy(st->b_x.contents, st->o_x.contents, x_bytes);

            // Build deterministic balanced synthetic depth-D forest of T trees.
            bm_gbdt_model mdl = {0};
            mdl.n_trees = T;
            mdl.n_features = F;
            mdl.max_depth = D;
            mdl.total_nodes = (uint32_t)tot_nodes;
            mdl.objective = BM_GBDT_OBJ_L2;
            mdl.base_score = 0.25f;
            mdl.learning_rate = 0.1f;
            mdl.is_level_order = 1u;
            mdl.tree_offsets =
                (uint32_t *)malloc(((size_t)T + 1u) * sizeof(uint32_t));
            mdl.split_feature = (int32_t *)malloc(tot_nodes * sizeof(int32_t));
            mdl.split_bin = (uint8_t *)calloc(tot_nodes, 1u);
            mdl.default_left = (uint8_t *)malloc(tot_nodes);
            mdl.split_threshold = (float *)calloc(tot_nodes, sizeof(float));
            mdl.left_child = (int32_t *)malloc(tot_nodes * sizeof(int32_t));
            mdl.right_child = (int32_t *)malloc(tot_nodes * sizeof(int32_t));
            mdl.leaf_value = (float *)calloc(tot_nodes, sizeof(float));
            if (!mdl.tree_offsets || !mdl.split_feature || !mdl.split_bin ||
                !mdl.default_left || !mdl.split_threshold || !mdl.left_child ||
                !mdl.right_child || !mdl.leaf_value) {
                bm_gbdt_model_free(&mdl);
                snprintf(message, message_size, "model OOM");
                gbdt_vs_release(st);
                return BM_ERR_MEMORY;
            }
            for (uint32_t t = 0u; t <= T; t++) {
                mdl.tree_offsets[t] = t * npt;
            }
            uint64_t mrng = 0x11590007ull;
            int32_t *mf = (int32_t *)st->b_mps_feat.contents;
            float *mth = (float *)st->b_mps_thr.contents;
            int32_t *mdl_b = (int32_t *)st->b_mps_dl.contents;
            int32_t *mlf = (int32_t *)st->b_mps_leaf.contents;
            float *mval = (float *)st->b_mps_val.contents;
            const uint32_t leaf_start = (1u << D) - 1u;
            for (uint32_t t = 0u; t < T; t++) {
                for (uint32_t u = 0u; u < npt; u++) {
                    size_t k = (size_t)t * npt + u;
                    if (u < leaf_start) {
                        uint32_t feat = (uint32_t)(splitmix64(&mrng) % F);
                        float thr = rand_f32(&mrng, -1.2f, 1.2f);
                        uint8_t dl = (uint8_t)(splitmix64(&mrng) & 1u);
                        mdl.split_feature[k] = (int32_t)feat;
                        mdl.split_threshold[k] = thr;
                        mdl.default_left[k] = dl;
                        mdl.left_child[k] = (int32_t)(2u * u + 1u);
                        mdl.right_child[k] = (int32_t)(2u * u + 2u);
                        mdl.leaf_value[k] = 0.0f;
                        st->b_pnodes[k].val = thr;
                        st->b_pnodes[k].meta =
                            (feat & 0x3FFFFFFFu) | ((uint32_t)dl << 30);
                        mf[k] = (int32_t)feat;
                        mth[k] = thr;
                        mdl_b[k] = (int32_t)dl;
                        mlf[k] = 0;
                        mval[k] = 0.0f;
                    } else {
                        float lv = rand_f32(&mrng, -0.05f, 0.05f);
                        mdl.split_feature[k] = -1;
                        mdl.split_threshold[k] = 0.0f;
                        mdl.default_left[k] = 1u;
                        mdl.left_child[k] = -1;
                        mdl.right_child[k] = -1;
                        mdl.leaf_value[k] = lv;
                        st->b_pnodes[k].val = lv;
                        st->b_pnodes[k].meta = 0x80000000u;
                        mf[k] = 0;
                        mth[k] = 0.0f;
                        mdl_b[k] = 1;
                        mlf[k] = 1;
                        mval[k] = lv;
                    }
                }
            }
            st->b_npt = npt;
            st->b_base_score = mdl.base_score;

            size_t pm_bytes = bm_gbdt_packed_model_bytes(&mdl);
            st->o_pm = new_shared_buf(pm_bytes);
            if (!st->o_pm) {
                bm_gbdt_model_free(&mdl);
                snprintf(message, message_size, "packed model buffer OOM");
                gbdt_vs_release(st);
                return BM_ERR_MEMORY;
            }
            rc = bm_gbdt_pack_model(&mdl, st->o_pm.contents, pm_bytes);
            bm_gbdt_model_free(&mdl);
            if (rc != BM_OK) {
                snprintf(message, message_size, "bm_gbdt_pack_model failed");
                gbdt_vs_release(st);
                return rc;
            }

            st->pdesc = (bm_gbdt_predict_desc){
                .n_samples = N,
                .n_features = F,
                .apply_sigmoid = 0u,
                .flags = 0u,
            };
            ideal_bytes = (double)(x_bytes + p_bytes + pm_bytes);
            ideal_flops = (double)N * (double)T * (double)(D + 1u);

            BMVsGbdtCand *c_gcd = [BMVsGbdtCand new];
            c_gcd.name = @"gcd.10c";
            c_gcd.kind = GBDT_CAND_GCD_10C;
            [cands addObject:c_gcd];
            BMVsGbdtCand *c_1t = [BMVsGbdtCand new];
            c_1t.name = @"cpu.1t";
            c_1t.kind = GBDT_CAND_CPU_1T;
            [cands addObject:c_1t];
            build_predict_mpsg_cands(st, cands);
        }

        // Build independent pure-double reference for 100% element checking.
        if (!build_ref(st, &ref)) {
            ref_free(&ref);
            snprintf(message, message_size, "%s: reference OOM", request->name);
            gbdt_vs_release(st);
            return BM_ERR_MEMORY;
        }

        // Trial every baseline candidate; keep fastest verified one.
        NSMutableArray<NSString *> *trial_names = [NSMutableArray new];
        double trial_walls[32];
        double trial_shown[32];
        int trial_cnt = 0;
        BMVsGbdtCand *winner = nil;
        NSString *chosen_name = nil;
        int chosen_idx = -1;
        double best_shown = INFINITY, best_wall = INFINITY;

        for (BMVsGbdtCand *cand in cands) {
            if (st->b_hist != nil)
                memset(st->b_hist.contents, 0, st->b_hist.length);
            if (st->b_mps_g != nil)
                memset(st->b_mps_g.contents, 0, st->b_mps_g.length);
            if (st->b_mps_h != nil)
                memset(st->b_mps_h.contents, 0, st->b_mps_h.length);
            if (st->b_mps_c != nil)
                memset(st->b_mps_c.contents, 0, st->b_mps_c.length);
            if (st->b_pred != nil)
                memset(st->b_pred.contents, 0, st->b_pred.length);
            if (which == GBDT_VS_QUANTIZE_HETERO && st->b_xcol != nil)
                memset(st->b_xcol.contents, 0, st->b_xcol.length);

            double med_ns = INFINITY;
            if (trial_cand(st, cand, 0, &med_ns) != BM_OK) {
                continue;
            }
            int ok = 0;
            char vmsg[160] = {0};
            verify_side(st, &ref, VS_BASE, cand.kind == GBDT_CAND_MPSGRAPH, 0,
                        &ok, vmsg, sizeof vmsg);
            if (!ok) {
                continue;
            }
            double sh = shown_4g(med_ns);
            int idx = trial_cnt;
            if (trial_cnt < 32) {
                [trial_names addObject:cand.name];
                trial_walls[trial_cnt] = med_ns;
                trial_shown[trial_cnt] = sh;
                trial_cnt++;
            } else {
                idx = -1;
            }
            if (winner == nil || sh < best_shown ||
                (sh == best_shown && med_ns < best_wall)) {
                winner = cand;
                chosen_name = cand.name;
                chosen_idx = idx;
                best_shown = sh;
                best_wall = med_ns;
            }
        }

        if (winner == nil) {
            ref_free(&ref);
            snprintf(message, message_size,
                     "%s: no baseline candidate passed verification",
                     request->name);
            gbdt_vs_release(st);
            return BM_ERR_METAL;
        }

        // Symmetric MTLSharedEvent spin-wait trial on winning MPSGraph base.
        if (winner.kind == GBDT_CAND_MPSGRAPH) {
            double ev_wall = INFINITY;
            if (trial_cand(st, winner, 1, &ev_wall) == BM_OK) {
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

        // Warm our side (calibrates hetero split before final check).
        const int warm_n = st->is_hetero ? 5 : 2;
        for (int w = 0; w < warm_n; w++) {
            rc = run_ours_once(st);
            if (rc != BM_OK) {
                ref_free(&ref);
                snprintf(message, message_size, "%s: ours warmup failed (%s)",
                         request->name, bm_status_str(rc));
                gbdt_vs_release(st);
                return rc;
            }
        }

        // Clean final verification run on BOTH sides (+ --corrupt injection).
        if (st->o_hist != nil)
            memset(st->o_hist.contents, 0, st->o_hist.length);
        if (st->b_hist != nil)
            memset(st->b_hist.contents, 0, st->b_hist.length);
        if (st->b_mps_g != nil)
            memset(st->b_mps_g.contents, 0, st->b_mps_g.length);
        if (st->b_mps_h != nil)
            memset(st->b_mps_h.contents, 0, st->b_mps_h.length);
        if (st->b_mps_c != nil)
            memset(st->b_mps_c.contents, 0, st->b_mps_c.length);
        if (st->o_pred != nil)
            memset(st->o_pred.contents, 0, st->o_pred.length);
        if (st->b_pred != nil)
            memset(st->b_pred.contents, 0, st->b_pred.length);
        if (which == GBDT_VS_QUANTIZE_HETERO) {
            memset(st->o_xcol.contents, 0, st->o_xcol.length);
            memset(st->b_xcol.contents, 0, st->b_xcol.length);
        }

        rc = run_ours_once(st);
        if (rc == BM_OK) {
            rc = run_cand_once(st, st->winner, st->winner.useEvent);
        }
        if (rc != BM_OK) {
            ref_free(&ref);
            snprintf(message, message_size, "%s: final check run failed (%s)",
                     request->name, bm_status_str(rc));
            gbdt_vs_release(st);
            return rc;
        }

        verify_side(st, &ref, VS_OURS, 0, request->corrupt == VS_OURS,
                    &pair->check_pass[VS_OURS], pair->check[VS_OURS],
                    sizeof pair->check[VS_OURS]);
        verify_side(st, &ref, VS_BASE, st->winner.kind == GBDT_CAND_MPSGRAPH,
                    request->corrupt == VS_BASE, &pair->check_pass[VS_BASE],
                    pair->check[VS_BASE], sizeof pair->check[VS_BASE]);

        pair->bytes = ideal_bytes;
        pair->flops = ideal_flops;
        pair->calls = 1u;
        snprintf(pair->base_call, sizeof pair->base_call, "%s",
                 chosen_name.UTF8String);

        // Format trials string (winner first, then ascending wall ns).
        pair->trials[0] = '\0';
        int order[32];
        uint8_t used[32] = {0};
        int oc = 0;
        if (chosen_idx >= 0 && chosen_idx < trial_cnt) {
            order[oc++] = chosen_idx;
            used[chosen_idx] = 1u;
        }
        int rem[32], rc_cnt = 0;
        for (int i = 0; i < trial_cnt; i++) {
            if (!used[i]) {
                rem[rc_cnt++] = i;
            }
        }
        for (int a = 0; a < rc_cnt; a++) {
            for (int b = a + 1; b < rc_cnt; b++) {
                if (trial_walls[rem[b]] < trial_walls[rem[a]]) {
                    int t = rem[a];
                    rem[a] = rem[b];
                    rem[b] = t;
                }
            }
        }
        for (int k = 0; k < rc_cnt; k++) {
            order[oc++] = rem[k];
        }
        size_t pos = 0u;
        for (int k = 0; k < oc; k++) {
            int idx = order[k];
            char entry[96];
            int elen = snprintf(entry, sizeof entry, "%s%s=%.4g",
                                pos == 0u ? "" : " ",
                                trial_names[(NSUInteger)idx].UTF8String,
                                trial_walls[idx]);
            if (elen > 0 && pos + (size_t)elen < sizeof pair->trials) {
                memcpy(pair->trials + pos, entry, (size_t)elen + 1u);
                pos += (size_t)elen;
            }
        }

        pair->state = st;
        pair->sample = gbdt_vs_sample;
        pair->release = gbdt_vs_release;
    }

    ref_free(&ref);
    return BM_OK;
}
