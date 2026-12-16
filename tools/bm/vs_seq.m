// SPDX-License-Identifier: Apache-2.0
#define ACCELERATE_NEW_LAPACK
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

#include <baremetal/seq.h>
#include <baremetal/status.h>
#include <baremetal/timing.h>

#define SEQ_VS_TRIAL_SAMPLES 5
#define SEQ_VS_TRIAL_WARM_NS 10000000ull
#define SEQ_VS_SPIN_TIMEOUT_NS 30000000000ull
#define SEQ_VS_GCD_PARTS 10u
#define SEQ_VS_MAX_MEM_BYTES ((size_t)4u << 30)

typedef enum seq_vs_case {
    SEQ_VS_CTC_GPU = 0,
    SEQ_VS_CTC_HETERO = 1,
    SEQ_VS_SDTW_GPU = 2,
    SEQ_VS_SDTW_HETERO = 3,
    SEQ_VS_CRF_VIT_GPU = 4,
    SEQ_VS_BEAM_HETERO = 5,
} seq_vs_case;

typedef enum seq_cand_kind {
    SEQ_CAND_ACCEL_GCD = 0,
    SEQ_CAND_GCD_10C = 1,
    SEQ_CAND_CPU_1T = 2,
    SEQ_CAND_MPSGRAPH = 3,
} seq_cand_kind;

static id<MTLDevice> g_seq_vs_dev;
static id<MTLCommandQueue> g_seq_vs_queue;
static id<MTLSharedEvent> g_seq_vs_ev;
static uint64_t g_seq_vs_sig;

static bm_status open_seq_vs_metal(char *message, size_t message_size)
{
    if (g_seq_vs_dev != nil) {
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
    g_seq_vs_dev = dev;
    g_seq_vs_queue = q;
    g_seq_vs_ev = ev;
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
    return [g_seq_vs_dev newBufferWithLength:bytes > 0u ? bytes : 64u
                                     options:MTLResourceStorageModeShared];
}

static bm_status wait_cb_vs(id<MTLCommandBuffer> cb, int use_event)
{
    if (use_event) {
        uint64_t sig = ++g_seq_vs_sig;
        [cb encodeSignalEvent:g_seq_vs_ev value:sig];
        [cb commit];
        uint64_t t0 = bm_cpu_now_ns();
        while (g_seq_vs_ev.signaledValue < sig) {
            __asm__ volatile("yield");
            if (bm_cpu_now_ns() - t0 > SEQ_VS_SPIN_TIMEOUT_NS) {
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

static inline float vs_logaddexp2(float a, float b)
{
    if (a == -INFINITY) {
        return b;
    }
    if (b == -INFINITY) {
        return a;
    }
    float m = a > b ? a : b;
    return m + log1pf(expf(-fabsf(a - b)));
}

static inline float vs_logaddexp3(float a, float b, float c)
{
    float m = a > b ? a : b;
    if (c > m) {
        m = c;
    }
    if (m == -INFINITY) {
        return -INFINITY;
    }
    float s = 0.0f;
    if (a != -INFINITY) {
        s += (a == m) ? 1.0f : expf(a - m);
    }
    if (b != -INFINITY) {
        s += (b == m) ? 1.0f : expf(b - m);
    }
    if (c != -INFINITY) {
        s += (c == m) ? 1.0f : expf(c - m);
    }
    return m + logf(s);
}

static inline float vs_min_gamma3(float a, float b, float c, float gamma,
                                  float inv_gamma)
{
    float m = a < b ? a : b;
    if (c < m) {
        m = c;
    }
    if (m >= 1e30f) {
        return INFINITY;
    }
    float s = 0.0f;
    if (a < 1e30f) {
        s += (a == m) ? 1.0f : expf((m - a) * inv_gamma);
    }
    if (b < 1e30f) {
        s += (b == m) ? 1.0f : expf((m - b) * inv_gamma);
    }
    if (c < 1e30f) {
        s += (c == m) ? 1.0f : expf((m - c) * inv_gamma);
    }
    return m - gamma * logf(s);
}

static inline uint64_t vs_mix64(uint64_t x)
{
    x += 0x9E3779B97F4A7C15ull;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
    return x ^ (x >> 31);
}

// ---------------------------------------------------------------------------
// Candidate Object (Accelerate+GCD, 10c GCD, 1T, MPSGraph L1/L0/exL1/exL0+.ev)
// ---------------------------------------------------------------------------

@interface BMVsSeqCand : NSObject
@property(nonatomic, copy) NSString *name;
@property(nonatomic, assign) seq_cand_kind kind;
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
@property(nonatomic, strong) MPSGraph *graph2;
@property(nonatomic, strong) MPSGraphExecutable *exec2;
@property(nonatomic, strong)
    NSDictionary<MPSGraphTensor *, MPSGraphTensorData *> *feeds2;
@property(nonatomic, strong)
    NSDictionary<MPSGraphTensor *, MPSGraphTensorData *> *results2;
@property(nonatomic, strong) NSArray<MPSGraphTensorData *> *execInputs2;
@property(nonatomic, strong) NSArray<MPSGraphTensorData *> *execResults2;
@end

@implementation BMVsSeqCand
@end

static BMVsSeqCand *make_mpsg_cand(
    NSString *name, MPSGraph *g,
    NSDictionary<MPSGraphTensor *, MPSGraphTensorData *> *feeds,
    NSDictionary<MPSGraphTensor *, MPSGraphTensorData *> *results,
    MPSGraphOptimization opt_level, int use_exec)
{
    MPSGraphCompilationDescriptor *cd = [MPSGraphCompilationDescriptor new];
    cd.optimizationLevel = opt_level;
    BMVsSeqCand *cand = [BMVsSeqCand new];
    cand.name = name;
    cand.kind = SEQ_CAND_MPSGRAPH;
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
            [MPSGraphDevice deviceWithMTLDevice:g_seq_vs_dev];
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
    NSMutableArray<BMVsSeqCand *> *list, NSString *prefix, MPSGraph *g,
    NSDictionary<MPSGraphTensor *, MPSGraphTensorData *> *feeds,
    NSDictionary<MPSGraphTensor *, MPSGraphTensorData *> *results)
{
    const MPSGraphOptimization opts[2] = {MPSGraphOptimizationLevel1,
                                          MPSGraphOptimizationLevel0};
    const char *olbl[2] = {"L1", "L0"};
    for (int oi = 0; oi < 2; oi++) {
        BMVsSeqCand *c = make_mpsg_cand(
            [NSString stringWithFormat:@"%@.%s", prefix, olbl[oi]], g, feeds,
            results, opts[oi], 0);
        if (c != nil) {
            [list addObject:c];
        }
        BMVsSeqCand *ce = make_mpsg_cand(
            [NSString stringWithFormat:@"%@.ex%s", prefix, olbl[oi]], g, feeds,
            results, opts[oi], 1);
        if (ce != nil) {
            [list addObject:ce];
        }
    }
}

static void add_mpsg_pair_variants(
    NSMutableArray<BMVsSeqCand *> *list, NSString *prefix, MPSGraph *g1,
    NSDictionary<MPSGraphTensor *, MPSGraphTensorData *> *feeds1,
    NSDictionary<MPSGraphTensor *, MPSGraphTensorData *> *results1,
    MPSGraph *g2, NSDictionary<MPSGraphTensor *, MPSGraphTensorData *> *feeds2,
    NSDictionary<MPSGraphTensor *, MPSGraphTensorData *> *results2)
{
    const MPSGraphOptimization opts[2] = {MPSGraphOptimizationLevel1,
                                          MPSGraphOptimizationLevel0};
    const char *olbl[2] = {"L1", "L0"};
    for (int oi = 0; oi < 2; oi++) {
        for (int ue = 0; ue < 2; ue++) {
            NSString *nm = [NSString
                stringWithFormat:@"%@.%s%s", prefix, ue ? "ex" : "", olbl[oi]];
            BMVsSeqCand *c1 =
                make_mpsg_cand(nm, g1, feeds1, results1, opts[oi], ue);
            BMVsSeqCand *c2 =
                make_mpsg_cand(nm, g2, feeds2, results2, opts[oi], ue);
            if (c1 != nil && c2 != nil) {
                c1.graph2 = c2.graph;
                c1.exec2 = c2.exec;
                c1.feeds2 = c2.feeds;
                c1.results2 = c2.results;
                c1.execInputs2 = c2.execInputs;
                c1.execResults2 = c2.execResults;
                [list addObject:c1];
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Pre-Allocated Zero-Malloc State for All 6 Head-to-Head Cases
// ---------------------------------------------------------------------------

typedef struct vs_beam_trie {
    int32_t parent;
    int32_t tok;
} vs_beam_trie;

typedef struct vs_beam_hyp {
    float p_b, p_nb, score;
    uint32_t len;
    int32_t last_tok, trie_idx;
    uint64_t hash;
} vs_beam_hyp;

typedef struct vs_beam_cand {
    float p_b, p_nb, score;
    uint32_t len;
    int32_t last_tok, trie_idx, parent_tid;
    uint64_t hash;
} vs_beam_cand;

typedef struct seq_vs_state {
    seq_vs_case which;
    int is_hetero;
    uint32_t d0, d1, d2, d3; // B, T/N, L/M/K/V, V/D/W

    bm_gpu_seq *eng;
    bm_seq_ctc_desc ctc_desc;
    bm_seq_soft_dtw_desc sdtw_desc;
    bm_seq_crf_desc crf_desc;
    bm_seq_ctc_beam_desc beam_desc;
    uint32_t beam_m_nb;

    // Ours buffers (independent copy of inputs & outputs).
    id<MTLBuffer> o_in0, o_in1, o_in2, o_in3;
    id<MTLBuffer> o_out0, o_out1, o_out2, o_out3, o_out4;

    // Base buffers (independent copy of inputs & outputs).
    id<MTLBuffer> b_in0, b_in1, b_in2, b_in3;
    id<MTLBuffer> b_out0, b_out1, b_out2, b_out3, b_out4;

    // Optional MPSGraph helper constant buffers.
    id<MTLBuffer> mps_c0, mps_c1, mps_c2;

    // Pre-allocated zero-malloc per-part CPU baseline scratch (10 parts).
    void *base_scratch[SEQ_VS_GCD_PARTS];
    float *base_crf_prep; // precomputed col_max, row_max, a_col, a_row_t, a_exp

    BMVsSeqCand *winner;
} seq_vs_state;

static void seq_vs_release(void *p)
{
    seq_vs_state *st = (seq_vs_state *)p;
    if (st == NULL) {
        return;
    }
    @autoreleasepool {
        if (st->eng != NULL) {
            bm_gpu_seq_free(st->eng);
            st->eng = NULL;
        }
        for (uint32_t i = 0u; i < SEQ_VS_GCD_PARTS; i++) {
            free(st->base_scratch[i]);
            st->base_scratch[i] = NULL;
        }
        free(st->base_crf_prep);
        st->base_crf_prep = NULL;
        st->o_in0 = nil;
        st->o_in1 = nil;
        st->o_in2 = nil;
        st->o_in3 = nil;
        st->o_out0 = nil;
        st->o_out1 = nil;
        st->o_out2 = nil;
        st->o_out3 = nil;
        st->o_out4 = nil;
        st->b_in0 = nil;
        st->b_in1 = nil;
        st->b_in2 = nil;
        st->b_in3 = nil;
        st->b_out0 = nil;
        st->b_out1 = nil;
        st->b_out2 = nil;
        st->b_out3 = nil;
        st->b_out4 = nil;
        st->mps_c0 = nil;
        st->mps_c1 = nil;
        st->mps_c2 = nil;
        st->winner = nil;
        free(st);
    }
}

// ---------------------------------------------------------------------------
// Zero-Malloc 1-Pass CPU Baselines (Accelerate vDSP/vForce/cblas + 10-core GCD)
// ---------------------------------------------------------------------------

static void base_ctc_run(seq_vs_state *st, int use_accel, int n_parts)
{
    const uint32_t B = st->ctc_desc.batch;
    const uint32_t T = st->ctc_desc.max_time;
    const uint32_t V = st->ctc_desc.vocab_size;
    const uint32_t L = st->ctc_desc.max_target_len;
    const uint32_t S = 2u * L + 1u;
    const uint32_t blank = st->ctc_desc.blank_id;
    const float *logits = (const float *)st->b_in0.contents;
    const int32_t *targets = (const int32_t *)st->b_in2.contents;
    float *loss_out = (float *)st->b_out0.contents;
    float *dlogits = (float *)st->b_out1.contents;
    const size_t tv = (size_t)T * V;

    void (^worker)(size_t) = ^(size_t part) {
        const uint32_t b0 = (uint32_t)(((uint64_t)B * part) / (uint64_t)n_parts);
        const uint32_t b1 =
            (uint32_t)(((uint64_t)B * (part + 1u)) / (uint64_t)n_parts);
        if (b0 >= b1) {
            return;
        }
        float *sc = (float *)st->base_scratch[part];
        float *y_emit = sc;                             // [T * (L + 1)]
        float *alpha = y_emit + (size_t)T * (L + 1u);   // [T * S]
        float *beta0 = alpha + (size_t)T * S;           // [S]
        float *beta1 = beta0 + S;                       // [S]
        float *vtmp = beta1 + S;                        // [V]

        for (uint32_t b = b0; b < b1; b++) {
            const float *lb = logits + (size_t)b * tv;
            const int32_t *tb = targets + (size_t)b * L;
            float *dlb = dlogits + (size_t)b * tv;

            // Pass 1: log-softmax -> write p into dlogits + gather y_emit.
            for (uint32_t t = 0u; t < T; t++) {
                const float *src = lb + (size_t)t * V;
                float *dst = dlb + (size_t)t * V;
                float *ye = y_emit + (size_t)t * (L + 1u);
                float lse;
                if (use_accel) {
                    float mx = 0.0f;
                    vDSP_maxv(src, 1, &mx, V);
                    float nmx = -mx;
                    vDSP_vsadd(src, 1, &nmx, vtmp, 1, V);
                    int vi = (int)V;
                    vvexpf(dst, vtmp, &vi);
                    float sm = 0.0f;
                    vDSP_sve(dst, 1, &sm, V);
                    float inv = 1.0f / sm;
                    vDSP_vsmul(dst, 1, &inv, dst, 1, V);
                    lse = mx + logf(sm);
                } else {
                    float mx = src[0];
                    for (uint32_t v = 1u; v < V; v++) {
                        if (src[v] > mx) {
                            mx = src[v];
                        }
                    }
                    float sm = 0.0f;
                    for (uint32_t v = 0u; v < V; v++) {
                        float e = expf(src[v] - mx);
                        dst[v] = e;
                        sm += e;
                    }
                    float inv = 1.0f / sm;
                    for (uint32_t v = 0u; v < V; v++) {
                        dst[v] *= inv;
                    }
                    lse = mx + logf(sm);
                }
                ye[0] = src[blank] - lse;
                for (uint32_t l = 0u; l < L; l++) {
                    ye[l + 1u] = src[tb[l]] - lse;
                }
            }

            // Pass 2: forward alpha.
            alpha[0] = y_emit[0];
            if (S > 1u) {
                alpha[1] = y_emit[1];
            }
            for (uint32_t s = 2u; s < S; s++) {
                alpha[s] = -INFINITY;
            }
            for (uint32_t t = 1u; t < T; t++) {
                const float *ap = alpha + (size_t)(t - 1u) * S;
                float *ac = alpha + (size_t)t * S;
                const float *ye = y_emit + (size_t)t * (L + 1u);
                for (uint32_t s = 0u; s < S; s++) {
                    float a0 = ap[s];
                    float a1 = s >= 1u ? ap[s - 1u] : -INFINITY;
                    float a2 = -INFINITY;
                    if (s >= 2u && (s & 1u) != 0u) {
                        uint32_t l = s >> 1;
                        if (tb[l] != tb[l - 1u]) {
                            a2 = ap[s - 2u];
                        }
                    }
                    float em = (s & 1u) ? ye[(s >> 1) + 1u] : ye[0];
                    ac[s] = vs_logaddexp3(a0, a1, a2) + em;
                }
            }
            const float *al = alpha + (size_t)(T - 1u) * S;
            float log_z = S == 1u ? al[0] : vs_logaddexp2(al[S - 1u], al[S - 2u]);
            loss_out[b] = -log_z;

            // Pass 3: backward beta (2 rows) + gradient scatter.
            float *bc = beta0, *bn = beta1;
            for (uint32_t s = 0u; s < S; s++) {
                bc[s] = (s + 2u >= S) ? 0.0f : -INFINITY;
            }
            for (uint32_t tr = 0u; tr < T; tr++) {
                uint32_t t = T - 1u - tr;
                const float *at = alpha + (size_t)t * S;
                float *dl = dlb + (size_t)t * V;
                float bsum = 0.0f;
                for (uint32_t s = 0u; s < S; s++) {
                    float ab = at[s] + bc[s] - log_z;
                    float pr = ab <= -88.0f ? 0.0f : expf(ab);
                    if ((s & 1u) == 0u) {
                        bsum += pr;
                    } else {
                        dl[tb[s >> 1]] -= pr;
                    }
                }
                dl[blank] -= bsum;
                if (t == 0u) {
                    break;
                }
                const float *ye = y_emit + (size_t)t * (L + 1u);
                for (uint32_t s = 0u; s < S; s++) {
                    float em0 = (s & 1u) ? ye[(s >> 1) + 1u] : ye[0];
                    float v0 = bc[s] + em0;
                    float v1 = -INFINITY;
                    if (s + 1u < S) {
                        uint32_t s1 = s + 1u;
                        float em1 = (s1 & 1u) ? ye[(s1 >> 1) + 1u] : ye[0];
                        v1 = bc[s1] + em1;
                    }
                    float v2 = -INFINITY;
                    if (s + 2u < S && (s & 1u) != 0u) {
                        uint32_t l = s >> 1;
                        if (tb[l + 1u] != tb[l]) {
                            v2 = bc[s + 2u] + ye[l + 2u];
                        }
                    }
                    bn[s] = vs_logaddexp3(v0, v1, v2);
                }
                float *sw = bc;
                bc = bn;
                bn = sw;
            }
        }
    };

    if (n_parts <= 1) {
        worker(0u);
    } else {
        dispatch_apply((size_t)n_parts,
                       dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
                       worker);
    }
}

static void base_sdtw_run(seq_vs_state *st, int use_accel, int n_parts)
{
    const uint32_t B = st->sdtw_desc.batch;
    const uint32_t N = st->sdtw_desc.len_x;
    const uint32_t M = st->sdtw_desc.len_y;
    const uint32_t D = st->sdtw_desc.dim;
    const float gamma = st->sdtw_desc.gamma;
    const float inv_g = 1.0f / gamma;
    const float *X = (const float *)st->b_in0.contents;
    const float *Y = (const float *)st->b_in1.contents;
    float *dist_out = (float *)st->b_out0.contents;
    float *dX = (float *)st->b_out1.contents;
    float *dY = (float *)st->b_out2.contents;
    const size_t W = (size_t)M + 2u;

    void (^worker)(size_t) = ^(size_t part) {
        const uint32_t b0 = (uint32_t)(((uint64_t)B * part) / (uint64_t)n_parts);
        const uint32_t b1 =
            (uint32_t)(((uint64_t)B * (part + 1u)) / (uint64_t)n_parts);
        if (b0 >= b1) {
            return;
        }
        float *sc = (float *)st->base_scratch[part];
        float *C = sc;                                  // [N * M]
        float *R = C + (size_t)N * M;                   // [(N+2) * (M+2)]
        float *E = R + (size_t)(N + 2u) * W;            // [(N+2) * (M+2)]
        float *xn = E + (size_t)(N + 2u) * W;           // [N]
        float *yn = xn + N;                             // [M]
        float *rs = yn + M;                             // [N]
        float *cs = rs + N;                             // [M]

        for (uint32_t b = b0; b < b1; b++) {
            const float *xb = X + (size_t)b * N * D;
            const float *yb = Y + (size_t)b * M * D;
            float *dxb = dX + (size_t)b * N * D;
            float *dyb = dY + (size_t)b * M * D;

            if (use_accel) {
                for (uint32_t i = 0u; i < N; i++) {
                    vDSP_svesq(xb + (size_t)i * D, 1, &xn[i], D);
                }
                for (uint32_t j = 0u; j < M; j++) {
                    vDSP_svesq(yb + (size_t)j * D, 1, &yn[j], D);
                }
                cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, (int)N,
                            (int)M, (int)D, -2.0f, xb, (int)D, yb, (int)D, 0.0f,
                            C, (int)M);
                for (uint32_t i = 0u; i < N; i++) {
                    float *cr = C + (size_t)i * M;
                    float xi = xn[i];
                    vDSP_vadd(cr, 1, yn, 1, cr, 1, M);
                    vDSP_vsadd(cr, 1, &xi, cr, 1, M);
                }
            } else {
                for (uint32_t i = 0u; i < N; i++) {
                    const float *xi = xb + (size_t)i * D;
                    float *cr = C + (size_t)i * M;
                    for (uint32_t j = 0u; j < M; j++) {
                        const float *yj = yb + (size_t)j * D;
                        float s = 0.0f;
                        for (uint32_t d = 0u; d < D; d++) {
                            float df = xi[d] - yj[d];
                            s += df * df;
                        }
                        cr[j] = s;
                    }
                }
            }

            // Forward Soft-DTW DP.
            for (uint32_t j = 0u; j <= M + 1u; j++) {
                R[j] = INFINITY;
                R[(size_t)(N + 1u) * W + j] = -INFINITY;
            }
            for (uint32_t i = 0u; i <= N + 1u; i++) {
                R[(size_t)i * W] = INFINITY;
                R[(size_t)i * W + M + 1u] = -INFINITY;
            }
            R[0] = 0.0f;
            for (uint32_t i = 1u; i <= N; i++) {
                const float *rp = R + (size_t)(i - 1u) * W;
                float *rc = R + (size_t)i * W;
                const float *cr = C + (size_t)(i - 1u) * M;
                for (uint32_t j = 1u; j <= M; j++) {
                    rc[j] = cr[j - 1u] +
                            vs_min_gamma3(rp[j], rc[j - 1u], rp[j - 1u], gamma,
                                          inv_g);
                }
            }
            dist_out[b] = R[(size_t)N * W + M];

            // Backward E DP.
            for (uint32_t j = 0u; j <= M + 1u; j++) {
                E[(size_t)(N + 1u) * W + j] = 0.0f;
            }
            for (uint32_t i = 0u; i <= N + 1u; i++) {
                E[(size_t)i * W + M + 1u] = 0.0f;
            }
            E[(size_t)N * W + M] = 1.0f;
            for (uint32_t i = N; i >= 1u; i--) {
                float *ec = E + (size_t)i * W;
                const float *en = E + (size_t)(i + 1u) * W;
                const float *rc = R + (size_t)i * W;
                const float *rn = R + (size_t)(i + 1u) * W;
                for (uint32_t j = M; j >= 1u; j--) {
                    if (i == N && j == M) {
                        continue;
                    }
                    float rcur = rc[j];
                    float acc = 0.0f;
                    if (i < N) {
                        float a = (rn[j] - C[(size_t)i * M + (j - 1u)] - rcur) *
                                  inv_g;
                        if (a > 0.0f) {
                            a = 0.0f;
                        }
                        acc += en[j] * expf(a);
                    }
                    if (j < M) {
                        float a =
                            (rc[j + 1u] - C[(size_t)(i - 1u) * M + j] - rcur) *
                            inv_g;
                        if (a > 0.0f) {
                            a = 0.0f;
                        }
                        acc += ec[j + 1u] * expf(a);
                    }
                    if (i < N && j < M) {
                        float a =
                            (rn[j + 1u] - C[(size_t)i * M + j] - rcur) * inv_g;
                        if (a > 0.0f) {
                            a = 0.0f;
                        }
                        acc += en[j + 1u] * expf(a);
                    }
                    ec[j] = acc;
                }
            }

            if (use_accel) {
                // Pack E[1..N, 1..M] into C (dead after backward) for fast cblas_sgemm!
                memset(cs, 0, M * sizeof(float));
                for (uint32_t i = 0u; i < N; i++) {
                    const float *er = E + (size_t)(i + 1u) * W + 1u;
                    float *cd = C + (size_t)i * M;
                    memcpy(cd, er, M * sizeof(float));
                    float s = 0.0f;
                    vDSP_sve(cd, 1, &s, M);
                    rs[i] = 2.0f * s;
                    vDSP_vadd(cs, 1, cd, 1, cs, 1, M);
                }
                cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, (int)N,
                            (int)D, (int)M, -2.0f, C, (int)M, yb, (int)D, 0.0f,
                            dxb, (int)D);
                for (uint32_t i = 0u; i < N; i++) {
                    float s = rs[i];
                    vDSP_vsma(xb + (size_t)i * D, 1, &s, dxb + (size_t)i * D, 1,
                              dxb + (size_t)i * D, 1, D);
                }
                cblas_sgemm(CblasRowMajor, CblasTrans, CblasNoTrans, (int)M,
                            (int)D, (int)N, -2.0f, C, (int)M, xb, (int)D, 0.0f,
                            dyb, (int)D);
                for (uint32_t j = 0u; j < M; j++) {
                    float s = 2.0f * cs[j];
                    vDSP_vsma(yb + (size_t)j * D, 1, &s, dyb + (size_t)j * D, 1,
                              dyb + (size_t)j * D, 1, D);
                }
            } else {
                memset(dxb, 0, (size_t)N * D * sizeof(float));
                memset(dyb, 0, (size_t)M * D * sizeof(float));
                for (uint32_t i = 0u; i < N; i++) {
                    const float *xi = xb + (size_t)i * D;
                    float *dxi = dxb + (size_t)i * D;
                    const float *er = E + (size_t)(i + 1u) * W + 1u;
                    for (uint32_t j = 0u; j < M; j++) {
                        float e2 = 2.0f * er[j];
                        if (e2 == 0.0f) {
                            continue;
                        }
                        const float *yj = yb + (size_t)j * D;
                        float *dyj = dyb + (size_t)j * D;
                        for (uint32_t d = 0u; d < D; d++) {
                            float df = e2 * (xi[d] - yj[d]);
                            dxi[d] += df;
                            dyj[d] -= df;
                        }
                    }
                }
            }
        }
    };

    if (n_parts <= 1) {
        worker(0u);
    } else {
        dispatch_apply((size_t)n_parts,
                       dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
                       worker);
    }
}

static void base_crf_vit_run(seq_vs_state *st, int use_accel, int n_parts)
{
    const uint32_t B = st->crf_desc.batch;
    const uint32_t T = st->crf_desc.max_time;
    const uint32_t K = st->crf_desc.num_states;
    const size_t tk = (size_t)T * K;
    const size_t kk = (size_t)K * K;
    const float *emit = (const float *)st->b_in0.contents;
    const float *trans = (const float *)st->b_in1.contents;
    float *log_z = (float *)st->b_out0.contents;
    float *node_marg = (float *)st->b_out1.contents;
    float *trans_marg = (float *)st->b_out2.contents;
    int32_t *path = (int32_t *)st->b_out3.contents;
    float *best_sc = (float *)st->b_out4.contents;

    // Precompute shifted transition matrices once per call inside st->base_crf_prep.
    float *col_max = st->base_crf_prep;
    float *row_max = col_max + K;
    float *a_col = row_max + K;
    float *a_row_t = a_col + kk;
    float *a_exp = a_row_t + kk;
    float a_max = -INFINITY;
    for (uint32_t j = 0u; j < K; j++) {
        col_max[j] = -INFINITY;
    }
    for (uint32_t i = 0u; i < K; i++) {
        float rm = -INFINITY;
        for (uint32_t j = 0u; j < K; j++) {
            float v = trans[(size_t)i * K + j];
            if (v > rm) {
                rm = v;
            }
            if (v > col_max[j]) {
                col_max[j] = v;
            }
            if (v > a_max) {
                a_max = v;
            }
        }
        row_max[i] = rm;
    }
    for (uint32_t i = 0u; i < K; i++) {
        for (uint32_t j = 0u; j < K; j++) {
            float v = trans[(size_t)i * K + j];
            a_col[(size_t)i * K + j] = expf(v - col_max[j]);
            a_row_t[(size_t)j * K + i] = expf(v - row_max[i]);
            a_exp[(size_t)i * K + j] = expf(v - a_max);
        }
    }

    void (^worker)(size_t) = ^(size_t part) {
        const uint32_t b0 = (uint32_t)(((uint64_t)B * part) / (uint64_t)n_parts);
        const uint32_t b1 =
            (uint32_t)(((uint64_t)B * (part + 1u)) / (uint64_t)n_parts);
        float *sc = (float *)st->base_scratch[part];
        float *alpha = sc;                   // [T * K]
        float *beta0 = alpha + tk;           // [K]
        float *beta1 = beta0 + K;            // [K]
        float *tmp0 = beta1 + K;             // [K]
        float *tmp1 = tmp0 + K;              // [K]
        float *tmp2 = tmp1 + K;              // [K]
        float *tm_loc = tmp2 + K;            // [K * K]
        int32_t *bp = (int32_t *)(tm_loc + kk); // [T * K]
        memset(tm_loc, 0, kk * sizeof(float));
        if (b0 >= b1) {
            return;
        }
        int ki = (int)K;

        for (uint32_t b = b0; b < b1; b++) {
            const float *eb = emit + (size_t)b * tk;
            float *nmb = node_marg + (size_t)b * tk;
            int32_t *pb = path + (size_t)b * T;

            // --- CRF Forward ---
            memcpy(alpha, eb, K * sizeof(float));
            for (uint32_t t = 1u; t < T; t++) {
                const float *ap = alpha + (size_t)(t - 1u) * K;
                float *ac = alpha + (size_t)t * K;
                const float *em = eb + (size_t)t * K;
                if (use_accel) {
                    float ma = 0.0f;
                    vDSP_maxv(ap, 1, &ma, K);
                    float nma = -ma;
                    vDSP_vsadd(ap, 1, &nma, tmp0, 1, K);
                    vvexpf(tmp0, tmp0, &ki);
                    cblas_sgemv(CblasRowMajor, CblasTrans, ki, ki, 1.0f, a_col,
                                ki, tmp0, 1, 0.0f, tmp1, 1);
                    vvlogf(tmp1, tmp1, &ki);
                    vDSP_vadd(tmp1, 1, col_max, 1, tmp1, 1, K);
                    vDSP_vsadd(tmp1, 1, &ma, tmp1, 1, K);
                    vDSP_vadd(tmp1, 1, em, 1, ac, 1, K);
                } else {
                    for (uint32_t j = 0u; j < K; j++) {
                        float m = -INFINITY;
                        for (uint32_t i = 0u; i < K; i++) {
                            float v = ap[i] + trans[(size_t)i * K + j];
                            if (v > m) {
                                m = v;
                            }
                        }
                        float s = 0.0f;
                        for (uint32_t i = 0u; i < K; i++) {
                            s += expf(ap[i] + trans[(size_t)i * K + j] - m);
                        }
                        ac[j] = em[j] + m + logf(s);
                    }
                }
            }
            const float *al = alpha + (size_t)(T - 1u) * K;
            float mz = al[0];
            for (uint32_t k = 1u; k < K; k++) {
                if (al[k] > mz) {
                    mz = al[k];
                }
            }
            float sz = 0.0f;
            for (uint32_t k = 0u; k < K; k++) {
                sz += expf(al[k] - mz);
            }
            float lz = mz + logf(sz);
            log_z[b] = lz;

            // --- CRF Backward + Marginals ---
            float *bc = beta0, *bn = beta1;
            memset(bc, 0, K * sizeof(float));
            for (uint32_t tr = 0u; tr < T; tr++) {
                uint32_t t = T - 1u - tr;
                const float *at = alpha + (size_t)t * K;
                float *dst = nmb + (size_t)t * K;
                if (use_accel) {
                    vDSP_vadd(at, 1, bc, 1, tmp0, 1, K);
                    float nlz = -lz;
                    vDSP_vsadd(tmp0, 1, &nlz, tmp0, 1, K);
                    vvexpf(dst, tmp0, &ki);
                } else {
                    for (uint32_t k = 0u; k < K; k++) {
                        dst[k] = expf(at[k] + bc[k] - lz);
                    }
                }
                if (t == 0u) {
                    break;
                }
                const float *em = eb + (size_t)t * K;
                const float *ap = alpha + (size_t)(t - 1u) * K;
                if (use_accel) {
                    vDSP_vadd(em, 1, bc, 1, tmp2, 1, K);
                    // Transition marginals outer product via cblas_sger.
                    float ma = 0.0f;
                    vDSP_maxv(ap, 1, &ma, K);
                    float nma = -ma;
                    vDSP_vsadd(ap, 1, &nma, tmp0, 1, K);
                    vvexpf(tmp0, tmp0, &ki);
                    float sh = ma + a_max - lz;
                    vDSP_vsadd(tmp2, 1, &sh, tmp1, 1, K);
                    vvexpf(tmp1, tmp1, &ki);
                    cblas_sger(CblasRowMajor, ki, ki, 1.0f, tmp0, 1, tmp1, 1,
                               tm_loc, ki);
                    // Backward step via cblas_sgemv.
                    float mb = 0.0f;
                    vDSP_maxv(tmp2, 1, &mb, K);
                    float nmb_s = -mb;
                    vDSP_vsadd(tmp2, 1, &nmb_s, tmp0, 1, K);
                    vvexpf(tmp0, tmp0, &ki);
                    cblas_sgemv(CblasRowMajor, CblasTrans, ki, ki, 1.0f,
                                a_row_t, ki, tmp0, 1, 0.0f, bn, 1);
                    vvlogf(bn, bn, &ki);
                    vDSP_vadd(bn, 1, row_max, 1, bn, 1, K);
                    vDSP_vsadd(bn, 1, &mb, bn, 1, K);
                } else {
                    for (uint32_t j = 0u; j < K; j++) {
                        tmp2[j] = em[j] + bc[j];
                    }
                    for (uint32_t i = 0u; i < K; i++) {
                        float m = -INFINITY;
                        for (uint32_t j = 0u; j < K; j++) {
                            float v = trans[(size_t)i * K + j] + tmp2[j];
                            if (v > m) {
                                m = v;
                            }
                            tm_loc[(size_t)i * K + j] +=
                                expf(ap[i] + v - lz);
                        }
                        float s = 0.0f;
                        for (uint32_t j = 0u; j < K; j++) {
                            s += expf(trans[(size_t)i * K + j] + tmp2[j] - m);
                        }
                        bn[i] = m + logf(s);
                    }
                }
                float *sw = bc;
                bc = bn;
                bn = sw;
            }

            // --- Viterbi Decoding ---
            memcpy(tmp0, eb, K * sizeof(float));
            for (uint32_t t = 1u; t < T; t++) {
                const float *em = eb + (size_t)t * K;
                int32_t *bpt = bp + (size_t)t * K;
                for (uint32_t j = 0u; j < K; j++) {
                    tmp1[j] = tmp0[0] + trans[j];
                    bpt[j] = 0;
                }
                for (uint32_t i = 1u; i < K; i++) {
                    float vi = tmp0[i];
                    const float *ar = trans + (size_t)i * K;
                    for (uint32_t j = 0u; j < K; j++) {
                        float c = vi + ar[j];
                        if (c > tmp1[j]) {
                            tmp1[j] = c;
                            bpt[j] = (int32_t)i;
                        }
                    }
                }
                for (uint32_t j = 0u; j < K; j++) {
                    tmp0[j] = tmp1[j] + em[j];
                }
            }
            float bsc = tmp0[0];
            int32_t bk = 0;
            for (uint32_t k = 1u; k < K; k++) {
                if (tmp0[k] > bsc) {
                    bsc = tmp0[k];
                    bk = (int32_t)k;
                }
            }
            best_sc[b] = bsc;
            pb[T - 1u] = bk;
            for (uint32_t tr = 1u; tr < T; tr++) {
                uint32_t t = T - tr;
                pb[t - 1u] = bp[(size_t)t * K + (uint32_t)pb[t]];
            }
        }
        if (use_accel) {
            vDSP_vmul(tm_loc, 1, a_exp, 1, tm_loc, 1, kk);
        }
    };

    if (n_parts <= 1) {
        worker(0u);
    } else {
        dispatch_apply((size_t)n_parts,
                       dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
                       worker);
    }
    memset(trans_marg, 0, kk * sizeof(float));
    for (int p = 0; p < n_parts; p++) {
        float *sc = (float *)st->base_scratch[p];
        float *tm_loc = sc + tk + 5u * K;
        for (size_t q = 0u; q < kk; q++) {
            trans_marg[q] += tm_loc[q];
        }
    }
}

static int vs_trie_eq(const vs_beam_trie *tr, int32_t a, int32_t b)
{
    while (a != b) {
        if (a < 0 || b < 0 || tr[a].tok != tr[b].tok) {
            return 0;
        }
        a = tr[a].parent;
        b = tr[b].parent;
    }
    return 1;
}

static void vs_mat_cand(const vs_beam_trie *tr, const vs_beam_cand *c,
                        int32_t *buf)
{
    uint32_t pos = c->len;
    int32_t cur = c->trie_idx;
    if (cur < 0 && pos > 0u) {
        buf[--pos] = c->last_tok;
        cur = c->parent_tid;
    }
    while (cur >= 0 && pos > 0u) {
        buf[--pos] = tr[cur].tok;
        cur = tr[cur].parent;
    }
}

static int vs_cand_better(const vs_beam_trie *tr, const vs_beam_cand *a,
                          const vs_beam_cand *b, int32_t *ta, int32_t *tb)
{
    if (a->score != b->score) {
        return a->score > b->score ? 1 : 0;
    }
    vs_mat_cand(tr, a, ta);
    vs_mat_cand(tr, b, tb);
    uint32_t lim = a->len < b->len ? a->len : b->len;
    for (uint32_t i = 0u; i < lim; i++) {
        if (ta[i] != tb[i]) {
            return ta[i] < tb[i] ? 1 : 0;
        }
    }
    return a->len < b->len ? 1 : 0;
}

static inline void vs_topm_ins(float *vals, int32_t *ids, uint32_t *cnt,
                               uint32_t M, float v, int32_t id)
{
    uint32_t n = *cnt;
    if (n == M) {
        if (v < vals[M - 1u] || (v == vals[M - 1u] && id >= ids[M - 1u])) {
            return;
        }
    } else {
        *cnt = n + 1u;
    }
    uint32_t pos = (*cnt) - 1u;
    while (pos > 0u &&
           (v > vals[pos - 1u] || (v == vals[pos - 1u] && id < ids[pos - 1u]))) {
        vals[pos] = vals[pos - 1u];
        ids[pos] = ids[pos - 1u];
        pos--;
    }
    vals[pos] = v;
    ids[pos] = id;
}

static void base_beam_run(seq_vs_state *st, int use_accel, int n_parts)
{
    const uint32_t B = st->beam_desc.batch;
    const uint32_t T = st->beam_desc.max_time;
    const uint32_t V = st->beam_desc.vocab_size;
    const uint32_t blank = st->beam_desc.blank_id;
    const uint32_t W = st->beam_desc.beam_width;
    const uint32_t top_k = st->beam_desc.top_k;
    const uint32_t max_out = st->beam_desc.max_out_len;
    const uint32_t M = st->beam_m_nb;
    const float *logits = (const float *)st->b_in0.contents;
    int32_t *out_tok = (int32_t *)st->b_out0.contents;
    uint32_t *out_len = (uint32_t *)st->b_out1.contents;
    float *out_sc = (float *)st->b_out2.contents;
    const size_t tv = (size_t)T * V;

    void (^worker)(size_t) = ^(size_t part) {
        const uint32_t b0 = (uint32_t)(((uint64_t)B * part) / (uint64_t)n_parts);
        const uint32_t b1 =
            (uint32_t)(((uint64_t)B * (part + 1u)) / (uint64_t)n_parts);
        if (b0 >= b1) {
            return;
        }
        uint8_t *raw = (uint8_t *)st->base_scratch[part];
        vs_beam_trie *trie = (vs_beam_trie *)raw;
        size_t off = (((size_t)T * W + 8u) * sizeof(vs_beam_trie) + 63u) & ~63u;
        vs_beam_cand *cands = (vs_beam_cand *)(raw + off);
        off += (((size_t)W + (size_t)W * M + 4u) * sizeof(vs_beam_cand) + 63u) &
               ~63u;
        float *vtmp = (float *)(raw + off);
        off += ((size_t)V * sizeof(float) + 63u) & ~63u;
        float *top_v = (float *)(raw + off);
        off += ((size_t)M * sizeof(float) + 63u) & ~63u;
        int32_t *top_i = (int32_t *)(raw + off);
        off += ((size_t)M * sizeof(int32_t) + 63u) & ~63u;
        int32_t *ta = (int32_t *)(raw + off);
        int32_t *tb = ta + T + 4u;

        vs_beam_hyp beams[BM_SEQ_MAX_BEAM_WIDTH];
        vs_beam_hyp nb[BM_SEQ_MAX_BEAM_WIDTH];

        for (uint32_t b = b0; b < b1; b++) {
            const float *lb = logits + (size_t)b * tv;
            uint32_t n_beams = 1u, trie_used = 0u;
            beams[0] = (vs_beam_hyp){0.0f, -INFINITY, 0.0f, 0u, -1, -1, 0ull};

            for (uint32_t t = 0u; t < T; t++) {
                const float *row = lb + (size_t)t * V;
                float lse;
                if (use_accel) {
                    float mx = 0.0f;
                    vDSP_maxv(row, 1, &mx, V);
                    float nmx = -mx;
                    vDSP_vsadd(row, 1, &nmx, vtmp, 1, V);
                    int vi = (int)V;
                    vvexpf(vtmp, vtmp, &vi);
                    float sm = 0.0f;
                    vDSP_sve(vtmp, 1, &sm, V);
                    lse = mx + logf(sm);
                } else {
                    float mx = row[0];
                    for (uint32_t v = 1u; v < V; v++) {
                        if (row[v] > mx) {
                            mx = row[v];
                        }
                    }
                    float sm = 0.0f;
                    for (uint32_t v = 0u; v < V; v++) {
                        sm += expf(row[v] - mx);
                    }
                    lse = mx + logf(sm);
                }
                float lpb = row[blank] - lse;
                uint32_t cnt = 0u;
                for (uint32_t v = 0u; v < V; v++) {
                    if (v == blank) {
                        continue;
                    }
                    vs_topm_ins(top_v, top_i, &cnt, M, row[v], (int32_t)v);
                }
                for (uint32_t m = 0u; m < M; m++) {
                    top_v[m] -= lse;
                }

                uint32_t nc = n_beams;
                for (uint32_t k = 0u; k < n_beams; k++) {
                    cands[k] = (vs_beam_cand){
                        beams[k].score + lpb, -INFINITY, beams[k].score + lpb,
                        beams[k].len,         beams[k].last_tok,
                        beams[k].trie_idx,    -1,
                        beams[k].hash};
                }
                for (uint32_t k = 0u; k < n_beams; k++) {
                    const vs_beam_hyp *bk = &beams[k];
                    for (uint32_t m = 0u; m < M; m++) {
                        int32_t tok = top_i[m];
                        float lpv = top_v[m];
                        float pext;
                        if (bk->len > 0u && bk->last_tok == tok) {
                            if (bk->p_nb > -INFINITY) {
                                cands[k].p_nb =
                                    vs_logaddexp2(cands[k].p_nb, bk->p_nb + lpv);
                            }
                            pext = bk->p_b + lpv;
                        } else {
                            pext = bk->score + lpv;
                        }
                        if (pext == -INFINITY) {
                            continue;
                        }
                        uint32_t nl = bk->len + 1u;
                        uint64_t nh = vs_mix64(bk->hash ^ (uint64_t)(tok + 1));
                        int merged = 0;
                        for (uint32_t ma = 0u; ma < n_beams; ma++) {
                            if (beams[ma].len == nl &&
                                beams[ma].last_tok == tok &&
                                beams[ma].hash == nh) {
                                int32_t mp = beams[ma].trie_idx >= 0
                                                 ? trie[beams[ma].trie_idx].parent
                                                 : -1;
                                if (vs_trie_eq(trie, mp, bk->trie_idx)) {
                                    cands[ma].p_nb =
                                        vs_logaddexp2(cands[ma].p_nb, pext);
                                    merged = 1;
                                    break;
                                }
                            }
                        }
                        if (!merged) {
                            cands[nc++] = (vs_beam_cand){
                                -INFINITY, pext, pext, nl, tok, -1,
                                bk->trie_idx, nh};
                        }
                    }
                }
                for (uint32_t k = 0u; k < n_beams; k++) {
                    cands[k].score = vs_logaddexp2(cands[k].p_b, cands[k].p_nb);
                }
                uint32_t keep = nc < W ? nc : W;
                for (uint32_t s = 0u; s < keep; s++) {
                    uint32_t best = s;
                    for (uint32_t j = s + 1u; j < nc; j++) {
                        if (vs_cand_better(trie, &cands[j], &cands[best], ta,
                                           tb)) {
                            best = j;
                        }
                    }
                    if (best != s) {
                        vs_beam_cand sw = cands[s];
                        cands[s] = cands[best];
                        cands[best] = sw;
                    }
                    const vs_beam_cand *w = &cands[s];
                    int32_t tidx = w->trie_idx;
                    if (tidx < 0 && w->len > 0u) {
                        tidx = (int32_t)trie_used++;
                        trie[tidx].parent = w->parent_tid;
                        trie[tidx].tok = w->last_tok;
                    }
                    nb[s] = (vs_beam_hyp){w->p_b,    w->p_nb,    w->score,
                                          w->len,    w->last_tok, tidx,
                                          w->hash};
                }
                n_beams = keep;
                memcpy(beams, nb, n_beams * sizeof(vs_beam_hyp));
            }
            for (uint32_t k = 0u; k < top_k; k++) {
                int32_t *dst = out_tok + ((size_t)b * top_k + k) * max_out;
                if (k < n_beams) {
                    uint32_t fl = beams[k].len;
                    uint32_t pos = fl;
                    int32_t cur = beams[k].trie_idx;
                    while (cur >= 0 && pos > 0u) {
                        ta[--pos] = trie[cur].tok;
                        cur = trie[cur].parent;
                    }
                    uint32_t wl = fl < max_out ? fl : max_out;
                    for (uint32_t p = 0u; p < wl; p++) {
                        dst[p] = ta[p];
                    }
                    for (uint32_t p = wl; p < max_out; p++) {
                        dst[p] = -1;
                    }
                    out_len[(size_t)b * top_k + k] = wl;
                    out_sc[(size_t)b * top_k + k] = beams[k].score;
                } else {
                    for (uint32_t p = 0u; p < max_out; p++) {
                        dst[p] = -1;
                    }
                    out_len[(size_t)b * top_k + k] = 0u;
                    out_sc[(size_t)b * top_k + k] = -INFINITY;
                }
            }
        }
    };

    if (n_parts <= 1) {
        worker(0u);
    } else {
        dispatch_apply((size_t)n_parts,
                       dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
                       worker);
    }
}


// ---------------------------------------------------------------------------
// MPSGraph Baseline Candidate Builders (L1 / L0 / exL1 / exL0 + .ev)
// ---------------------------------------------------------------------------

static MPSGraphTensor *mpsg_logaddexp2(MPSGraph *g, MPSGraphTensor *a,
                                       MPSGraphTensor *b)
{
    MPSGraphTensor *thr = [g constantWithScalar:-1e20
                                       dataType:MPSDataTypeFloat32];
    MPSGraphTensor *ninf = [g constantWithScalar:-1e30
                                        dataType:MPSDataTypeFloat32];
    MPSGraphTensor *zero = [g constantWithScalar:0.0
                                        dataType:MPSDataTypeFloat32];
    MPSGraphTensor *m = [g maximumWithPrimaryTensor:a
                                    secondaryTensor:b
                                               name:nil];
    MPSGraphTensor *val = [g greaterThanWithPrimaryTensor:m
                                          secondaryTensor:thr
                                                     name:nil];
    MPSGraphTensor *ms = [g selectWithPredicateTensor:val
                                  truePredicateTensor:m
                                 falsePredicateTensor:zero
                                                 name:nil];
    MPSGraphTensor *ea = [g selectWithPredicateTensor:
        [g greaterThanWithPrimaryTensor:a secondaryTensor:thr name:nil]
                                  truePredicateTensor:
        [g exponentWithTensor:[g subtractionWithPrimaryTensor:a
                                              secondaryTensor:ms
                                                         name:nil]
                         name:nil]
                                 falsePredicateTensor:zero
                                                 name:nil];
    MPSGraphTensor *eb = [g selectWithPredicateTensor:
        [g greaterThanWithPrimaryTensor:b secondaryTensor:thr name:nil]
                                  truePredicateTensor:
        [g exponentWithTensor:[g subtractionWithPrimaryTensor:b
                                              secondaryTensor:ms
                                                         name:nil]
                         name:nil]
                                 falsePredicateTensor:zero
                                                 name:nil];
    MPSGraphTensor *s = [g additionWithPrimaryTensor:ea
                                     secondaryTensor:eb
                                                name:nil];
    MPSGraphTensor *res = [g additionWithPrimaryTensor:ms
                                       secondaryTensor:
        [g logarithmWithTensor:[g maximumWithPrimaryTensor:s
                                           secondaryTensor:
            [g constantWithScalar:1e-37 dataType:MPSDataTypeFloat32]
                                                      name:nil]
                          name:nil]
                                                  name:nil];
    return [g selectWithPredicateTensor:val
                    truePredicateTensor:res
                   falsePredicateTensor:ninf
                                   name:nil];
}

static MPSGraphTensor *mpsg_logaddexp3(MPSGraph *g, MPSGraphTensor *a,
                                       MPSGraphTensor *b, MPSGraphTensor *c)
{
    MPSGraphTensor *thr = [g constantWithScalar:-1e20
                                       dataType:MPSDataTypeFloat32];
    MPSGraphTensor *ninf = [g constantWithScalar:-1e30
                                        dataType:MPSDataTypeFloat32];
    MPSGraphTensor *zero = [g constantWithScalar:0.0
                                        dataType:MPSDataTypeFloat32];
    MPSGraphTensor *m0 = [g maximumWithPrimaryTensor:a
                                     secondaryTensor:b
                                                name:nil];
    MPSGraphTensor *m = [g maximumWithPrimaryTensor:m0
                                    secondaryTensor:c
                                               name:nil];
    MPSGraphTensor *val = [g greaterThanWithPrimaryTensor:m
                                          secondaryTensor:thr
                                                     name:nil];
    MPSGraphTensor *ms = [g selectWithPredicateTensor:val
                                  truePredicateTensor:m
                                 falsePredicateTensor:zero
                                                 name:nil];
    MPSGraphTensor *ea = [g selectWithPredicateTensor:
        [g greaterThanWithPrimaryTensor:a secondaryTensor:thr name:nil]
                                  truePredicateTensor:
        [g exponentWithTensor:[g subtractionWithPrimaryTensor:a
                                              secondaryTensor:ms
                                                         name:nil]
                         name:nil]
                                 falsePredicateTensor:zero
                                                 name:nil];
    MPSGraphTensor *eb = [g selectWithPredicateTensor:
        [g greaterThanWithPrimaryTensor:b secondaryTensor:thr name:nil]
                                  truePredicateTensor:
        [g exponentWithTensor:[g subtractionWithPrimaryTensor:b
                                              secondaryTensor:ms
                                                         name:nil]
                         name:nil]
                                 falsePredicateTensor:zero
                                                 name:nil];
    MPSGraphTensor *ec = [g selectWithPredicateTensor:
        [g greaterThanWithPrimaryTensor:c secondaryTensor:thr name:nil]
                                  truePredicateTensor:
        [g exponentWithTensor:[g subtractionWithPrimaryTensor:c
                                              secondaryTensor:ms
                                                         name:nil]
                         name:nil]
                                 falsePredicateTensor:zero
                                                 name:nil];
    MPSGraphTensor *s = [g additionWithPrimaryTensor:
        [g additionWithPrimaryTensor:ea secondaryTensor:eb name:nil]
                                     secondaryTensor:ec
                                                name:nil];
    MPSGraphTensor *res = [g additionWithPrimaryTensor:ms
                                       secondaryTensor:
        [g logarithmWithTensor:[g maximumWithPrimaryTensor:s
                                           secondaryTensor:
            [g constantWithScalar:1e-37 dataType:MPSDataTypeFloat32]
                                                      name:nil]
                          name:nil]
                                                  name:nil];
    return [g selectWithPredicateTensor:val
                    truePredicateTensor:res
                   falsePredicateTensor:ninf
                                   name:nil];
}

static MPSGraphTensor *mpsg_min_gamma3(MPSGraph *g, MPSGraphTensor *a,
                                       MPSGraphTensor *b, MPSGraphTensor *c,
                                       float gamma)
{
    MPSGraphTensor *thr = [g constantWithScalar:1e20
                                       dataType:MPSDataTypeFloat32];
    MPSGraphTensor *pinf = [g constantWithScalar:1e30
                                        dataType:MPSDataTypeFloat32];
    MPSGraphTensor *zero = [g constantWithScalar:0.0
                                        dataType:MPSDataTypeFloat32];
    MPSGraphTensor *gm = [g constantWithScalar:(double)gamma
                                      dataType:MPSDataTypeFloat32];
    MPSGraphTensor *ig = [g constantWithScalar:(double)(1.0f / gamma)
                                      dataType:MPSDataTypeFloat32];
    MPSGraphTensor *m0 = [g minimumWithPrimaryTensor:a
                                     secondaryTensor:b
                                                name:nil];
    MPSGraphTensor *m = [g minimumWithPrimaryTensor:m0
                                    secondaryTensor:c
                                               name:nil];
    MPSGraphTensor *val = [g lessThanWithPrimaryTensor:m
                                       secondaryTensor:thr
                                                  name:nil];
    MPSGraphTensor *ms = [g selectWithPredicateTensor:val
                                  truePredicateTensor:m
                                 falsePredicateTensor:zero
                                                 name:nil];
    MPSGraphTensor *ea = [g selectWithPredicateTensor:
        [g lessThanWithPrimaryTensor:a secondaryTensor:thr name:nil]
                                  truePredicateTensor:
        [g exponentWithTensor:
            [g multiplicationWithPrimaryTensor:
                [g subtractionWithPrimaryTensor:ms secondaryTensor:a name:nil]
                               secondaryTensor:ig
                                          name:nil]
                         name:nil]
                                 falsePredicateTensor:zero
                                                 name:nil];
    MPSGraphTensor *eb = [g selectWithPredicateTensor:
        [g lessThanWithPrimaryTensor:b secondaryTensor:thr name:nil]
                                  truePredicateTensor:
        [g exponentWithTensor:
            [g multiplicationWithPrimaryTensor:
                [g subtractionWithPrimaryTensor:ms secondaryTensor:b name:nil]
                               secondaryTensor:ig
                                          name:nil]
                         name:nil]
                                 falsePredicateTensor:zero
                                                 name:nil];
    MPSGraphTensor *ec = [g selectWithPredicateTensor:
        [g lessThanWithPrimaryTensor:c secondaryTensor:thr name:nil]
                                  truePredicateTensor:
        [g exponentWithTensor:
            [g multiplicationWithPrimaryTensor:
                [g subtractionWithPrimaryTensor:ms secondaryTensor:c name:nil]
                               secondaryTensor:ig
                                          name:nil]
                         name:nil]
                                 falsePredicateTensor:zero
                                                 name:nil];
    MPSGraphTensor *s = [g additionWithPrimaryTensor:
        [g additionWithPrimaryTensor:ea secondaryTensor:eb name:nil]
                                     secondaryTensor:ec
                                                name:nil];
    MPSGraphTensor *lns =
        [g logarithmWithTensor:[g maximumWithPrimaryTensor:s
                                           secondaryTensor:
            [g constantWithScalar:1e-37 dataType:MPSDataTypeFloat32]
                                                      name:nil]
                          name:nil];
    MPSGraphTensor *res = [g subtractionWithPrimaryTensor:ms
                                          secondaryTensor:
        [g multiplicationWithPrimaryTensor:gm secondaryTensor:lns name:nil]
                                                     name:nil];
    return [g selectWithPredicateTensor:val
                    truePredicateTensor:res
                   falsePredicateTensor:pinf
                                   name:nil];
}

static void build_ctc_mpsg_cands(seq_vs_state *st,
                                 NSMutableArray<BMVsSeqCand *> *list)
{
    const uint32_t B = st->ctc_desc.batch;
    const uint32_t T = st->ctc_desc.max_time;
    const uint32_t L = st->ctc_desc.max_target_len;
    const uint32_t V = st->ctc_desc.vocab_size;
    const uint32_t S = 2u * L + 1u;
    if (L == 0u || T < 2u || S < 3u ||
        (uint64_t)B * (uint64_t)T * (uint64_t)V > (uint64_t)(80u << 20)) {
        return;
    }
    @try {
        MPSGraph *g = [MPSGraph new];
        MPSGraphTensor *t_log = [g placeholderWithShape:@[@(B), @(T), @(V)]
                                               dataType:MPSDataTypeFloat32
                                                   name:@"logits"];
        MPSGraphTensor *t_ext = [g placeholderWithShape:@[@(B), @(S)]
                                               dataType:MPSDataTypeInt32
                                                   name:@"ext"];
        MPSGraphTensor *t_fsk = [g placeholderWithShape:@[@(B), @(S)]
                                               dataType:MPSDataTypeFloat32
                                                   name:@"fskip"];
        MPSGraphTensor *t_bsk = [g placeholderWithShape:@[@(B), @(S)]
                                               dataType:MPSDataTypeFloat32
                                                   name:@"bskip"];

        MPSGraphTensor *ninf = [g constantWithScalar:-1e30
                                            dataType:MPSDataTypeFloat32];
        MPSGraphTensor *thr = [g constantWithScalar:-1e20
                                           dataType:MPSDataTypeFloat32];
        MPSGraphTensor *zero = [g constantWithScalar:0.0
                                            dataType:MPSDataTypeFloat32];
        MPSGraphTensor *half = [g constantWithScalar:0.5
                                            dataType:MPSDataTypeFloat32];
        MPSGraphTensor *fsk_p = [g greaterThanWithPrimaryTensor:t_fsk
                                                secondaryTensor:half
                                                           name:nil];
        MPSGraphTensor *bsk_p = [g greaterThanWithPrimaryTensor:t_bsk
                                                secondaryTensor:half
                                                           name:nil];

        // Log-softmax + softmax over V.
        MPSGraphTensor *mx = [g reductionMaximumWithTensor:t_log
                                                      axis:2
                                                      name:nil];
        MPSGraphTensor *sh = [g subtractionWithPrimaryTensor:t_log
                                             secondaryTensor:mx
                                                        name:nil];
        MPSGraphTensor *ex = [g exponentWithTensor:sh name:nil];
        MPSGraphTensor *se = [g reductionSumWithTensor:ex axis:2 name:nil];
        MPSGraphTensor *lse = [g additionWithPrimaryTensor:mx
                                           secondaryTensor:
            [g logarithmWithTensor:se name:nil]
                                                      name:nil];
        MPSGraphTensor *lp = [g subtractionWithPrimaryTensor:t_log
                                             secondaryTensor:lse
                                                        name:nil];
        MPSGraphTensor *probs = [g divisionWithPrimaryTensor:ex
                                             secondaryTensor:se
                                                        name:nil];

        // Gather emissions y[B, T, S] -> transpose to [T, B, S].
        MPSGraphTensor *ext3 =
            [g broadcastTensor:[g reshapeTensor:t_ext
                                      withShape:@[@(B), @1, @(S)]
                                           name:nil]
                       toShape:@[@(B), @(T), @(S)]
                          name:nil];
        MPSGraphTensor *y_bts = [g gatherAlongAxis:2
                                 withUpdatesTensor:lp
                                     indicesTensor:ext3
                                              name:nil];
        MPSGraphTensor *y_tbs = [g transposeTensor:y_bts
                                         dimension:0
                                     withDimension:1
                                              name:nil];

        // Forward alpha_all[T, B, S].
        MPSGraphTensor *y0 = [g reshapeTensor:
            [g sliceTensor:y_tbs dimension:0 start:0 length:1 name:nil]
                                    withShape:@[@(B), @(S)]
                                         name:nil];
        MPSGraphTensor *s_coord = [g coordinateAlongAxis:1
                                               withShape:@[@1, @(S)]
                                                    name:nil];
        MPSGraphTensor *init_a_mask = [g lessThanWithPrimaryTensor:s_coord
                                                   secondaryTensor:
            [g constantWithScalar:2 dataType:MPSDataTypeInt32]
                                                              name:nil];
        MPSGraphTensor *a0 = [g selectWithPredicateTensor:init_a_mask
                                      truePredicateTensor:y0
                                     falsePredicateTensor:ninf
                                                     name:nil];
        MPSGraphTensor *a_init_buf =
            [g broadcastTensor:ninf toShape:@[@(T), @(B), @(S)] name:nil];
        MPSGraphTensor *idx0 =
            [g broadcastTensor:[g constantWithScalar:0
                                            dataType:MPSDataTypeInt32]
                       toShape:@[@1, @(B), @(S)]
                          name:nil];
        a_init_buf = [g scatterAlongAxis:0
                          withDataTensor:a_init_buf
                           updatesTensor:[g reshapeTensor:a0
                                                withShape:@[@1, @(B), @(S)]
                                                     name:nil]
                           indicesTensor:idx0
                                    mode:MPSGraphScatterModeSet
                                    name:nil];

        MPSGraphTensor *pad1 =
            [g broadcastTensor:ninf toShape:@[@(B), @1] name:nil];
        MPSGraphTensor *pad2 =
            [g broadcastTensor:ninf toShape:@[@(B), @2] name:nil];
        MPSGraphTensor *one_i = [g constantWithScalar:1
                                             dataType:MPSDataTypeInt32];

        NSArray<MPSGraphTensor *> *fwd_out = [g
            forLoopWithNumberOfIterations:[g constantWithScalar:(double)(T - 1u)
                                                       dataType:MPSDataTypeInt32]
                     initialBodyArguments:@[a0, a_init_buf]
                                     body:^NSArray<MPSGraphTensor *> *(
                                         MPSGraphTensor *iter,
                                         NSArray<MPSGraphTensor *> *args) {
                MPSGraphTensor *prev = args[0];
                MPSGraphTensor *abuf = args[1];
                MPSGraphTensor *t = [g additionWithPrimaryTensor:iter
                                                 secondaryTensor:one_i
                                                            name:nil];
                MPSGraphTensor *t1 = [g reshapeTensor:t
                                            withShape:@[@1]
                                                 name:nil];
                MPSGraphTensor *yt = [g reshapeTensor:
                    [g gatherWithUpdatesTensor:y_tbs
                                 indicesTensor:t1
                                          axis:0
                               batchDimensions:0
                                          name:nil]
                                            withShape:@[@(B), @(S)]
                                                 name:nil];
                MPSGraphTensor *p1 = [g concatTensors:@[
                    pad1,
                    [g sliceTensor:prev dimension:1 start:0 length:(S - 1u)
                              name:nil]
                ]
                                            dimension:1
                                                 name:nil];
                MPSGraphTensor *p2r = [g concatTensors:@[
                    pad2,
                    [g sliceTensor:prev dimension:1 start:0 length:(S - 2u)
                              name:nil]
                ]
                                             dimension:1
                                                  name:nil];
                MPSGraphTensor *p2 = [g selectWithPredicateTensor:fsk_p
                                              truePredicateTensor:p2r
                                             falsePredicateTensor:ninf
                                                             name:nil];
                MPSGraphTensor *lae = mpsg_logaddexp3(g, prev, p1, p2);
                MPSGraphTensor *cur = [g selectWithPredicateTensor:
                    [g greaterThanWithPrimaryTensor:lae
                                    secondaryTensor:thr
                                               name:nil]
                                               truePredicateTensor:
                    [g additionWithPrimaryTensor:lae secondaryTensor:yt name:nil]
                                              falsePredicateTensor:ninf
                                                              name:nil];
                MPSGraphTensor *tidx =
                    [g broadcastTensor:[g reshapeTensor:t
                                              withShape:@[@1, @1, @1]
                                                   name:nil]
                               toShape:@[@1, @(B), @(S)]
                                  name:nil];
                MPSGraphTensor *nbuf = [g scatterAlongAxis:0
                                            withDataTensor:abuf
                                             updatesTensor:
                    [g reshapeTensor:cur withShape:@[@1, @(B), @(S)] name:nil]
                                             indicesTensor:tidx
                                                      mode:MPSGraphScatterModeSet
                                                      name:nil];
                return @[cur, nbuf];
            }
                                     name:nil];

        MPSGraphTensor *a_last = fwd_out[0];
        MPSGraphTensor *alpha_tbs = fwd_out[1];
        MPSGraphTensor *a_s1 = [g reshapeTensor:
            [g sliceTensor:a_last dimension:1 start:(S - 2u) length:1 name:nil]
                                      withShape:@[@(B)]
                                           name:nil];
        MPSGraphTensor *a_s2 = [g reshapeTensor:
            [g sliceTensor:a_last dimension:1 start:(S - 1u) length:1 name:nil]
                                      withShape:@[@(B)]
                                           name:nil];
        MPSGraphTensor *log_z = mpsg_logaddexp2(g, a_s1, a_s2);
        MPSGraphTensor *loss = [g negativeWithTensor:log_z name:nil];

        // Backward beta_all[T, B, S].
        MPSGraphTensor *init_b_mask = [g greaterThanOrEqualToWithPrimaryTensor:s_coord
                                                               secondaryTensor:
            [g constantWithScalar:(double)(S - 2u) dataType:MPSDataTypeInt32]
                                                                          name:nil];
        MPSGraphTensor *b0 = [g broadcastTensor:
            [g selectWithPredicateTensor:init_b_mask
                     truePredicateTensor:zero
                    falsePredicateTensor:ninf
                                    name:nil]
                                        toShape:@[@(B), @(S)]
                                           name:nil];
        MPSGraphTensor *b_init_buf =
            [g broadcastTensor:ninf toShape:@[@(T), @(B), @(S)] name:nil];
        MPSGraphTensor *idxT =
            [g broadcastTensor:[g constantWithScalar:(double)(T - 1u)
                                            dataType:MPSDataTypeInt32]
                       toShape:@[@1, @(B), @(S)]
                          name:nil];
        b_init_buf = [g scatterAlongAxis:0
                          withDataTensor:b_init_buf
                           updatesTensor:[g reshapeTensor:b0
                                                withShape:@[@1, @(B), @(S)]
                                                     name:nil]
                           indicesTensor:idxT
                                    mode:MPSGraphScatterModeSet
                                    name:nil];
        MPSGraphTensor *t_m1 = [g constantWithScalar:(double)(T - 1u)
                                            dataType:MPSDataTypeInt32];

        NSArray<MPSGraphTensor *> *bwd_out = [g
            forLoopWithNumberOfIterations:[g constantWithScalar:(double)(T - 1u)
                                                       dataType:MPSDataTypeInt32]
                     initialBodyArguments:@[b0, b_init_buf]
                                     body:^NSArray<MPSGraphTensor *> *(
                                         MPSGraphTensor *iter,
                                         NSArray<MPSGraphTensor *> *args) {
                MPSGraphTensor *bcur = args[0];
                MPSGraphTensor *bbuf = args[1];
                MPSGraphTensor *t_hi = [g subtractionWithPrimaryTensor:t_m1
                                                       secondaryTensor:iter
                                                                  name:nil];
                MPSGraphTensor *t_lo = [g subtractionWithPrimaryTensor:t_hi
                                                       secondaryTensor:one_i
                                                                  name:nil];
                MPSGraphTensor *yhi = [g reshapeTensor:
                    [g gatherWithUpdatesTensor:y_tbs
                                 indicesTensor:[g reshapeTensor:t_hi
                                                      withShape:@[@1]
                                                           name:nil]
                                          axis:0
                               batchDimensions:0
                                          name:nil]
                                             withShape:@[@(B), @(S)]
                                                  name:nil];
                MPSGraphTensor *by = [g selectWithPredicateTensor:
                    [g greaterThanWithPrimaryTensor:bcur
                                    secondaryTensor:thr
                                               name:nil]
                                              truePredicateTensor:
                    [g additionWithPrimaryTensor:bcur secondaryTensor:yhi name:nil]
                                             falsePredicateTensor:ninf
                                                             name:nil];
                MPSGraphTensor *n1 = [g concatTensors:@[
                    [g sliceTensor:by dimension:1 start:1 length:(S - 1u)
                              name:nil],
                    pad1
                ]
                                            dimension:1
                                                 name:nil];
                MPSGraphTensor *n2r = [g concatTensors:@[
                    [g sliceTensor:by dimension:1 start:2 length:(S - 2u)
                              name:nil],
                    pad2
                ]
                                             dimension:1
                                                  name:nil];
                MPSGraphTensor *n2 = [g selectWithPredicateTensor:bsk_p
                                              truePredicateTensor:n2r
                                             falsePredicateTensor:ninf
                                                             name:nil];
                MPSGraphTensor *bnxt = mpsg_logaddexp3(g, by, n1, n2);
                MPSGraphTensor *tidx =
                    [g broadcastTensor:[g reshapeTensor:t_lo
                                              withShape:@[@1, @1, @1]
                                                   name:nil]
                               toShape:@[@1, @(B), @(S)]
                                  name:nil];
                MPSGraphTensor *nbuf = [g scatterAlongAxis:0
                                            withDataTensor:bbuf
                                             updatesTensor:
                    [g reshapeTensor:bnxt withShape:@[@1, @(B), @(S)] name:nil]
                                             indicesTensor:tidx
                                                      mode:MPSGraphScatterModeSet
                                                      name:nil];
                return @[bnxt, nbuf];
            }
                                     name:nil];

        MPSGraphTensor *beta_tbs = bwd_out[1];
        MPSGraphTensor *alpha_bts = [g transposeTensor:alpha_tbs
                                             dimension:0
                                         withDimension:1
                                                  name:nil];
        MPSGraphTensor *beta_bts = [g transposeTensor:beta_tbs
                                            dimension:0
                                        withDimension:1
                                                 name:nil];
        MPSGraphTensor *ab = [g additionWithPrimaryTensor:alpha_bts
                                          secondaryTensor:beta_bts
                                                     name:nil];
        MPSGraphTensor *lz3 = [g reshapeTensor:log_z
                                     withShape:@[@(B), @1, @1]
                                          name:nil];
        MPSGraphTensor *ab_p = [g selectWithPredicateTensor:
            [g greaterThanWithPrimaryTensor:ab secondaryTensor:thr name:nil]
                                        truePredicateTensor:
            [g exponentWithTensor:[g subtractionWithPrimaryTensor:ab
                                                  secondaryTensor:lz3
                                                             name:nil]
                             name:nil]
                                       falsePredicateTensor:zero
                                                       name:nil];
        MPSGraphTensor *occ = [g scatterAlongAxis:2
                                withUpdatesTensor:ab_p
                                    indicesTensor:ext3
                                            shape:@[@(B), @(T), @(V)]
                                             mode:MPSGraphScatterModeAdd
                                             name:nil];
        MPSGraphTensor *dlog = [g subtractionWithPrimaryTensor:probs
                                               secondaryTensor:occ
                                                          name:nil];

        MPSGraphTensorData *d_log = [[MPSGraphTensorData alloc]
            initWithMTLBuffer:st->b_in0
                        shape:@[@(B), @(T), @(V)]
                     dataType:MPSDataTypeFloat32];
        MPSGraphTensorData *d_ext = [[MPSGraphTensorData alloc]
            initWithMTLBuffer:st->mps_c0
                        shape:@[@(B), @(S)]
                     dataType:MPSDataTypeInt32];
        MPSGraphTensorData *d_fsk = [[MPSGraphTensorData alloc]
            initWithMTLBuffer:st->mps_c1
                        shape:@[@(B), @(S)]
                     dataType:MPSDataTypeFloat32];
        MPSGraphTensorData *d_bsk = [[MPSGraphTensorData alloc]
            initWithMTLBuffer:st->mps_c2
                        shape:@[@(B), @(S)]
                     dataType:MPSDataTypeFloat32];
        MPSGraphTensorData *d_loss = [[MPSGraphTensorData alloc]
            initWithMTLBuffer:st->b_out0
                        shape:@[@(B)]
                     dataType:MPSDataTypeFloat32];
        MPSGraphTensorData *d_dlog = [[MPSGraphTensorData alloc]
            initWithMTLBuffer:st->b_out1
                        shape:@[@(B), @(T), @(V)]
                     dataType:MPSDataTypeFloat32];

        add_mpsg_variants(
            list, @"mpsg.ctc", g,
            @{t_log : d_log, t_ext : d_ext, t_fsk : d_fsk, t_bsk : d_bsk},
            @{loss : d_loss, dlog : d_dlog});
    } @catch (NSException *ex) {
        (void)ex;
    }
}

static void build_sdtw_mpsg_cands(seq_vs_state *st,
                                  NSMutableArray<BMVsSeqCand *> *list)
{
    const uint32_t B = st->sdtw_desc.batch;
    const uint32_t N = st->sdtw_desc.len_x;
    const uint32_t M = st->sdtw_desc.len_y;
    const uint32_t D = st->sdtw_desc.dim;
    const float gamma = st->sdtw_desc.gamma;
    const uint32_t n_diag = N + M - 1u;
    if (N < 2u || M < 2u || gamma <= 0.0f) {
        return;
    }
    // Guard anti-diagonal [n_diag, B, N] scratch footprint & compile/run cap.
    if ((uint64_t)n_diag * (uint64_t)B * (uint64_t)N > (uint64_t)(48u << 20)) {
        return;
    }
    @try {
        MPSGraph *g = [MPSGraph new];
        MPSGraphTensor *tx = [g placeholderWithShape:@[@(B), @(N), @(D)]
                                            dataType:MPSDataTypeFloat32
                                                name:@"x"];
        MPSGraphTensor *ty = [g placeholderWithShape:@[@(B), @(M), @(D)]
                                            dataType:MPSDataTypeFloat32
                                                name:@"y"];

        // Pairwise squared Euclidean distance C[B, N, M].
        MPSGraphTensor *xn = [g reductionSumWithTensor:
            [g multiplicationWithPrimaryTensor:tx secondaryTensor:tx name:nil]
                                                  axis:2
                                                  name:nil];
        MPSGraphTensor *yn = [g reshapeTensor:
            [g reductionSumWithTensor:
                [g multiplicationWithPrimaryTensor:ty
                                   secondaryTensor:ty
                                              name:nil]
                                 axis:2
                                 name:nil]
                                    withShape:@[@(B), @1, @(M)]
                                         name:nil];
        MPSGraphTensor *yt = [g transposeTensor:ty
                                      dimension:1
                                  withDimension:2
                                           name:nil];
        MPSGraphTensor *xy = [g matrixMultiplicationWithPrimaryTensor:tx
                                                      secondaryTensor:yt
                                                                 name:nil];
        MPSGraphTensor *c2 = [g constantWithScalar:2.0
                                          dataType:MPSDataTypeFloat32];
        MPSGraphTensor *C = [g subtractionWithPrimaryTensor:
            [g additionWithPrimaryTensor:xn secondaryTensor:yn name:nil]
                                            secondaryTensor:
            [g multiplicationWithPrimaryTensor:c2 secondaryTensor:xy name:nil]
                                                       name:nil];
        MPSGraphTensor *C_flat =
            [g reshapeTensor:C withShape:@[@(B), @((uint64_t)N * M)] name:nil];

        // Pack C into anti-diagonals C_diag[n_diag, B, N].
        MPSGraphTensor *d_ax = [g coordinateAlongAxis:0
                                            withShape:@[@(n_diag), @1, @1]
                                                 name:nil];
        MPSGraphTensor *i_ax = [g coordinateAlongAxis:2
                                            withShape:@[@1, @1, @(N)]
                                                 name:nil];
        MPSGraphTensor *j_raw = [g subtractionWithPrimaryTensor:d_ax
                                                secondaryTensor:i_ax
                                                           name:nil];
        MPSGraphTensor *zero_i = [g constantWithScalar:0
                                              dataType:MPSDataTypeInt32];
        MPSGraphTensor *m1_i = [g constantWithScalar:(double)(M - 1u)
                                            dataType:MPSDataTypeInt32];
        MPSGraphTensor *m_i = [g constantWithScalar:(double)M
                                           dataType:MPSDataTypeInt32];
        MPSGraphTensor *j_ok = [g logicalANDWithPrimaryTensor:
            [g greaterThanOrEqualToWithPrimaryTensor:j_raw
                                     secondaryTensor:zero_i
                                                name:nil]
                                              secondaryTensor:
            [g lessThanOrEqualToWithPrimaryTensor:j_raw
                                  secondaryTensor:m1_i
                                             name:nil]
                                                         name:nil];
        MPSGraphTensor *j_cl =
            [g clampWithTensor:j_raw minValueTensor:zero_i maxValueTensor:m1_i
                          name:nil];
        MPSGraphTensor *fidx = [g additionWithPrimaryTensor:
            [g multiplicationWithPrimaryTensor:i_ax
                               secondaryTensor:m_i
                                          name:nil]
                                            secondaryTensor:j_cl
                                                       name:nil]; // [n_diag,1,N]
        MPSGraphTensor *fidx_b =
            [g broadcastTensor:[g reshapeTensor:fidx
                                      withShape:@[@1, @((uint64_t)n_diag * N)]
                                           name:nil]
                       toShape:@[@(B), @((uint64_t)n_diag * N)]
                          name:nil];
        MPSGraphTensor *c_gath = [g gatherAlongAxis:1
                                  withUpdatesTensor:C_flat
                                      indicesTensor:fidx_b
                                               name:nil];
        MPSGraphTensor *C_diag = [g transposeTensor:
            [g reshapeTensor:c_gath
                   withShape:@[@(B), @(n_diag), @(N)]
                        name:nil]
                                          dimension:0
                                      withDimension:1
                                               name:nil]; // [n_diag, B, N]

        MPSGraphTensor *pinf = [g constantWithScalar:1e30
                                            dataType:MPSDataTypeFloat32];
        MPSGraphTensor *zero = [g constantWithScalar:0.0
                                            dataType:MPSDataTypeFloat32];
        MPSGraphTensor *one_f = [g constantWithScalar:1.0
                                             dataType:MPSDataTypeFloat32];
        MPSGraphTensor *one_i = [g constantWithScalar:1
                                             dataType:MPSDataTypeInt32];
        MPSGraphTensor *pad1_inf =
            [g broadcastTensor:pinf toShape:@[@(B), @1] name:nil];
        MPSGraphTensor *pad1_z =
            [g broadcastTensor:zero toShape:@[@(B), @1] name:nil];

        // Forward anti-diagonal wavefront: d = 0 initialized, loop d = 1..n_diag-1.
        MPSGraphTensor *c0 = [g reshapeTensor:
            [g sliceTensor:C_diag dimension:0 start:0 length:1 name:nil]
                                    withShape:@[@(B), @(N)]
                                         name:nil];
        MPSGraphTensor *i_row = [g coordinateAlongAxis:1
                                             withShape:@[@1, @(N)]
                                                  name:nil];
        MPSGraphTensor *r0 = [g selectWithPredicateTensor:
            [g equalWithPrimaryTensor:i_row secondaryTensor:zero_i name:nil]
                                      truePredicateTensor:c0
                                     falsePredicateTensor:pinf
                                                     name:nil];
        MPSGraphTensor *r_m1 =
            [g broadcastTensor:pinf toShape:@[@(B), @(N)] name:nil];
        MPSGraphTensor *R_init =
            [g broadcastTensor:pinf toShape:@[@(n_diag), @(B), @(N)] name:nil];
        MPSGraphTensor *idx0 =
            [g broadcastTensor:zero_i toShape:@[@1, @(B), @(N)] name:nil];
        R_init = [g scatterAlongAxis:0
                      withDataTensor:R_init
                       updatesTensor:[g reshapeTensor:r0
                                            withShape:@[@1, @(B), @(N)]
                                                 name:nil]
                       indicesTensor:idx0
                                mode:MPSGraphScatterModeSet
                                name:nil];

        MPSGraphTensor *j_ok_f = [g castTensor:j_ok
                                        toType:MPSDataTypeFloat32
                                          name:nil]; // [n_diag, 1, N]
        MPSGraphTensor *half = [g constantWithScalar:0.5
                                            dataType:MPSDataTypeFloat32];

        NSArray<MPSGraphTensor *> *fwd_out = [g
            forLoopWithNumberOfIterations:[g constantWithScalar:(double)(n_diag - 1u)
                                                       dataType:MPSDataTypeInt32]
                     initialBodyArguments:@[r_m1, r0, R_init]
                                     body:^NSArray<MPSGraphTensor *> *(
                                         MPSGraphTensor *iter,
                                         NSArray<MPSGraphTensor *> *args) {
                MPSGraphTensor *rp2 = args[0];
                MPSGraphTensor *rp1 = args[1];
                MPSGraphTensor *rbuf = args[2];
                MPSGraphTensor *d = [g additionWithPrimaryTensor:iter
                                                 secondaryTensor:one_i
                                                            name:nil];
                MPSGraphTensor *d1 = [g reshapeTensor:d
                                            withShape:@[@1]
                                                 name:nil];
                MPSGraphTensor *cd = [g reshapeTensor:
                    [g gatherWithUpdatesTensor:C_diag
                                 indicesTensor:d1
                                          axis:0
                               batchDimensions:0
                                          name:nil]
                                            withShape:@[@(B), @(N)]
                                                 name:nil];
                MPSGraphTensor *vf = [g reshapeTensor:
                    [g gatherWithUpdatesTensor:j_ok_f
                                 indicesTensor:d1
                                          axis:0
                               batchDimensions:0
                                          name:nil]
                                            withShape:@[@1, @(N)]
                                                 name:nil];
                MPSGraphTensor *vm = [g greaterThanWithPrimaryTensor:vf
                                                     secondaryTensor:half
                                                                name:nil];
                MPSGraphTensor *up = [g concatTensors:@[
                    pad1_inf,
                    [g sliceTensor:rp1 dimension:1 start:0 length:(N - 1u)
                              name:nil]
                ]
                                            dimension:1
                                                 name:nil];
                MPSGraphTensor *dg = [g concatTensors:@[
                    pad1_inf,
                    [g sliceTensor:rp2 dimension:1 start:0 length:(N - 1u)
                              name:nil]
                ]
                                            dimension:1
                                                 name:nil];
                MPSGraphTensor *mg = mpsg_min_gamma3(g, up, rp1, dg, gamma);
                MPSGraphTensor *rc = [g selectWithPredicateTensor:vm
                                              truePredicateTensor:
                    [g additionWithPrimaryTensor:cd secondaryTensor:mg name:nil]
                                             falsePredicateTensor:pinf
                                                             name:nil];
                MPSGraphTensor *didx =
                    [g broadcastTensor:[g reshapeTensor:d
                                              withShape:@[@1, @1, @1]
                                                   name:nil]
                               toShape:@[@1, @(B), @(N)]
                                  name:nil];
                MPSGraphTensor *nbuf = [g scatterAlongAxis:0
                                            withDataTensor:rbuf
                                             updatesTensor:
                    [g reshapeTensor:rc withShape:@[@1, @(B), @(N)] name:nil]
                                             indicesTensor:didx
                                                      mode:MPSGraphScatterModeSet
                                                      name:nil];
                return @[rp1, rc, nbuf];
            }
                                     name:nil];

        MPSGraphTensor *r_last = fwd_out[1];
        MPSGraphTensor *R_diag = fwd_out[2];
        MPSGraphTensor *dist = [g reshapeTensor:
            [g sliceTensor:r_last dimension:1 start:(N - 1u) length:1 name:nil]
                                      withShape:@[@(B)]
                                           name:nil];

        // Backward anti-diagonal wavefront: E_diag[n_diag, B, N].
        MPSGraphTensor *e_last = [g selectWithPredicateTensor:
            [g equalWithPrimaryTensor:i_row
                      secondaryTensor:[g constantWithScalar:(double)(N - 1u)
                                                   dataType:MPSDataTypeInt32]
                                 name:nil]
                                          truePredicateTensor:one_f
                                         falsePredicateTensor:zero
                                                         name:nil];
        e_last = [g broadcastTensor:e_last toShape:@[@(B), @(N)] name:nil];
        MPSGraphTensor *e_p2 =
            [g broadcastTensor:zero toShape:@[@(B), @(N)] name:nil];
        MPSGraphTensor *E_init =
            [g broadcastTensor:zero toShape:@[@(n_diag), @(B), @(N)] name:nil];
        MPSGraphTensor *idxL =
            [g broadcastTensor:[g constantWithScalar:(double)(n_diag - 1u)
                                            dataType:MPSDataTypeInt32]
                       toShape:@[@1, @(B), @(N)]
                          name:nil];
        E_init = [g scatterAlongAxis:0
                      withDataTensor:E_init
                       updatesTensor:[g reshapeTensor:e_last
                                            withShape:@[@1, @(B), @(N)]
                                                 name:nil]
                       indicesTensor:idxL
                                mode:MPSGraphScatterModeSet
                                name:nil];

        MPSGraphTensor *inv_g = [g constantWithScalar:(double)(1.0f / gamma)
                                             dataType:MPSDataTypeFloat32];
        MPSGraphTensor *dmax_i = [g constantWithScalar:(double)(n_diag - 1u)
                                              dataType:MPSDataTypeInt32];
        MPSGraphTensor *dstart_i = [g constantWithScalar:(double)(n_diag - 2u)
                                                dataType:MPSDataTypeInt32];
        MPSGraphTensor *two_i = [g constantWithScalar:2
                                             dataType:MPSDataTypeInt32];
        MPSGraphTensor *n80 = [g constantWithScalar:-80.0
                                           dataType:MPSDataTypeFloat32];

        NSArray<MPSGraphTensor *> *bwd_out = [g
            forLoopWithNumberOfIterations:[g constantWithScalar:(double)(n_diag - 1u)
                                                       dataType:MPSDataTypeInt32]
                     initialBodyArguments:@[e_p2, e_last, E_init]
                                     body:^NSArray<MPSGraphTensor *> *(
                                         MPSGraphTensor *iter,
                                         NSArray<MPSGraphTensor *> *args) {
                MPSGraphTensor *en2 = args[0];
                MPSGraphTensor *en1 = args[1];
                MPSGraphTensor *ebuf = args[2];
                MPSGraphTensor *d = [g subtractionWithPrimaryTensor:dstart_i
                                                    secondaryTensor:iter
                                                               name:nil];
                MPSGraphTensor *dp1 = [g additionWithPrimaryTensor:d
                                                   secondaryTensor:one_i
                                                              name:nil];
                MPSGraphTensor *dp2 = [g minimumWithPrimaryTensor:
                    [g additionWithPrimaryTensor:d secondaryTensor:two_i name:nil]
                                                  secondaryTensor:dmax_i
                                                             name:nil];
                MPSGraphTensor *rc = [g reshapeTensor:
                    [g gatherWithUpdatesTensor:R_diag
                                 indicesTensor:[g reshapeTensor:d
                                                      withShape:@[@1]
                                                           name:nil]
                                          axis:0
                               batchDimensions:0
                                          name:nil]
                                            withShape:@[@(B), @(N)]
                                                 name:nil];
                MPSGraphTensor *r1 = [g reshapeTensor:
                    [g gatherWithUpdatesTensor:R_diag
                                 indicesTensor:[g reshapeTensor:dp1
                                                      withShape:@[@1]
                                                           name:nil]
                                          axis:0
                               batchDimensions:0
                                          name:nil]
                                            withShape:@[@(B), @(N)]
                                                 name:nil];
                MPSGraphTensor *c1 = [g reshapeTensor:
                    [g gatherWithUpdatesTensor:C_diag
                                 indicesTensor:[g reshapeTensor:dp1
                                                      withShape:@[@1]
                                                           name:nil]
                                          axis:0
                               batchDimensions:0
                                          name:nil]
                                            withShape:@[@(B), @(N)]
                                                 name:nil];
                MPSGraphTensor *r2 = [g reshapeTensor:
                    [g gatherWithUpdatesTensor:R_diag
                                 indicesTensor:[g reshapeTensor:dp2
                                                      withShape:@[@1]
                                                           name:nil]
                                          axis:0
                               batchDimensions:0
                                          name:nil]
                                            withShape:@[@(B), @(N)]
                                                 name:nil];
                MPSGraphTensor *c2 = [g reshapeTensor:
                    [g gatherWithUpdatesTensor:C_diag
                                 indicesTensor:[g reshapeTensor:dp2
                                                      withShape:@[@1]
                                                           name:nil]
                                          axis:0
                               batchDimensions:0
                                          name:nil]
                                            withShape:@[@(B), @(N)]
                                                 name:nil];
                MPSGraphTensor *vf = [g reshapeTensor:
                    [g gatherWithUpdatesTensor:j_ok_f
                                 indicesTensor:[g reshapeTensor:d
                                                      withShape:@[@1]
                                                           name:nil]
                                          axis:0
                               batchDimensions:0
                                          name:nil]
                                            withShape:@[@1, @(N)]
                                                 name:nil];
                MPSGraphTensor *vm = [g greaterThanWithPrimaryTensor:vf
                                                     secondaryTensor:half
                                                                name:nil];

                // Down: (i+1, j) from d+1 shifted left by 1.
                MPSGraphTensor *r_dn = [g concatTensors:@[
                    [g sliceTensor:r1 dimension:1 start:1 length:(N - 1u)
                              name:nil],
                    pad1_inf
                ]
                                              dimension:1
                                                   name:nil];
                MPSGraphTensor *c_dn = [g concatTensors:@[
                    [g sliceTensor:c1 dimension:1 start:1 length:(N - 1u)
                              name:nil],
                    pad1_z
                ]
                                              dimension:1
                                                   name:nil];
                MPSGraphTensor *e_dn = [g concatTensors:@[
                    [g sliceTensor:en1 dimension:1 start:1 length:(N - 1u)
                              name:nil],
                    pad1_z
                ]
                                              dimension:1
                                                   name:nil];
                // Diag: (i+1, j+1) from d+2 shifted left by 1.
                MPSGraphTensor *r_dg = [g concatTensors:@[
                    [g sliceTensor:r2 dimension:1 start:1 length:(N - 1u)
                              name:nil],
                    pad1_inf
                ]
                                              dimension:1
                                                   name:nil];
                MPSGraphTensor *c_dg = [g concatTensors:@[
                    [g sliceTensor:c2 dimension:1 start:1 length:(N - 1u)
                              name:nil],
                    pad1_z
                ]
                                              dimension:1
                                                   name:nil];
                MPSGraphTensor *e_dg = [g concatTensors:@[
                    [g sliceTensor:en2 dimension:1 start:1 length:(N - 1u)
                              name:nil],
                    pad1_z
                ]
                                              dimension:1
                                                   name:nil];

                MPSGraphTensor *a_dn = [g clampWithTensor:
                    [g multiplicationWithPrimaryTensor:
                        [g subtractionWithPrimaryTensor:
                            [g subtractionWithPrimaryTensor:r_dn
                                            secondaryTensor:c_dn
                                                       name:nil]
                                        secondaryTensor:rc
                                                   name:nil]
                                       secondaryTensor:inv_g
                                                  name:nil]
                                           minValueTensor:n80
                                           maxValueTensor:zero
                                                     name:nil];
                MPSGraphTensor *a_rt = [g clampWithTensor:
                    [g multiplicationWithPrimaryTensor:
                        [g subtractionWithPrimaryTensor:
                            [g subtractionWithPrimaryTensor:r1
                                            secondaryTensor:c1
                                                       name:nil]
                                        secondaryTensor:rc
                                                   name:nil]
                                       secondaryTensor:inv_g
                                                  name:nil]
                                           minValueTensor:n80
                                           maxValueTensor:zero
                                                     name:nil];
                MPSGraphTensor *a_dg = [g clampWithTensor:
                    [g multiplicationWithPrimaryTensor:
                        [g subtractionWithPrimaryTensor:
                            [g subtractionWithPrimaryTensor:r_dg
                                            secondaryTensor:c_dg
                                                       name:nil]
                                        secondaryTensor:rc
                                                   name:nil]
                                       secondaryTensor:inv_g
                                                  name:nil]
                                           minValueTensor:n80
                                           maxValueTensor:zero
                                                     name:nil];

                MPSGraphTensor *t_dn = [g multiplicationWithPrimaryTensor:e_dn
                                                          secondaryTensor:
                    [g exponentWithTensor:a_dn name:nil]
                                                                     name:nil];
                MPSGraphTensor *t_rt = [g multiplicationWithPrimaryTensor:en1
                                                          secondaryTensor:
                    [g exponentWithTensor:a_rt name:nil]
                                                                     name:nil];
                MPSGraphTensor *t_dg = [g multiplicationWithPrimaryTensor:e_dg
                                                          secondaryTensor:
                    [g exponentWithTensor:a_dg name:nil]
                                                                     name:nil];
                MPSGraphTensor *ec = [g selectWithPredicateTensor:vm
                                              truePredicateTensor:
                    [g additionWithPrimaryTensor:
                        [g additionWithPrimaryTensor:t_dn
                                     secondaryTensor:t_rt
                                                name:nil]
                                 secondaryTensor:t_dg
                                            name:nil]
                                             falsePredicateTensor:zero
                                                             name:nil];
                MPSGraphTensor *didx =
                    [g broadcastTensor:[g reshapeTensor:d
                                              withShape:@[@1, @1, @1]
                                                   name:nil]
                               toShape:@[@1, @(B), @(N)]
                                  name:nil];
                MPSGraphTensor *nbuf = [g scatterAlongAxis:0
                                            withDataTensor:ebuf
                                             updatesTensor:
                    [g reshapeTensor:ec withShape:@[@1, @(B), @(N)] name:nil]
                                             indicesTensor:didx
                                                      mode:MPSGraphScatterModeSet
                                                      name:nil];
                return @[en1, ec, nbuf];
            }
                                     name:nil];

        // Unpack E_diag[n_diag, B, N] -> E[B, N, M] via single gather.
        MPSGraphTensor *E_bdn = [g reshapeTensor:
            [g transposeTensor:bwd_out[2] dimension:0 withDimension:1 name:nil]
                                       withShape:@[@(B), @((uint64_t)n_diag * N)]
                                            name:nil];
        MPSGraphTensor *im = [g coordinateAlongAxis:0
                                          withShape:@[@(N), @1]
                                               name:nil];
        MPSGraphTensor *jm = [g coordinateAlongAxis:1
                                          withShape:@[@1, @(M)]
                                               name:nil];
        MPSGraphTensor *n_i = [g constantWithScalar:(double)N
                                           dataType:MPSDataTypeInt32];
        MPSGraphTensor *e_idx = [g additionWithPrimaryTensor:
            [g multiplicationWithPrimaryTensor:
                [g additionWithPrimaryTensor:im secondaryTensor:jm name:nil]
                               secondaryTensor:n_i
                                          name:nil]
                                             secondaryTensor:im
                                                        name:nil]; // [N, M]
        MPSGraphTensor *e_idx_b =
            [g broadcastTensor:[g reshapeTensor:e_idx
                                      withShape:@[@1, @((uint64_t)N * M)]
                                           name:nil]
                       toShape:@[@(B), @((uint64_t)N * M)]
                          name:nil];
        MPSGraphTensor *E = [g reshapeTensor:
            [g gatherAlongAxis:1
             withUpdatesTensor:E_bdn
                 indicesTensor:e_idx_b
                          name:nil]
                                   withShape:@[@(B), @(N), @(M)]
                                        name:nil];

        // Gradients dX, dY via batched matmul.
        MPSGraphTensor *rs = [g multiplicationWithPrimaryTensor:c2
                                                secondaryTensor:
            [g reductionSumWithTensor:E axis:2 name:nil]
                                                           name:nil];
        MPSGraphTensor *cs = [g multiplicationWithPrimaryTensor:c2
                                                secondaryTensor:
            [g reshapeTensor:[g reductionSumWithTensor:E axis:1 name:nil]
                   withShape:@[@(B), @(M), @1]
                        name:nil]
                                                           name:nil];
        MPSGraphTensor *ey = [g matrixMultiplicationWithPrimaryTensor:E
                                                      secondaryTensor:ty
                                                                 name:nil];
        MPSGraphTensor *dX = [g subtractionWithPrimaryTensor:
            [g multiplicationWithPrimaryTensor:rs secondaryTensor:tx name:nil]
                                             secondaryTensor:
            [g multiplicationWithPrimaryTensor:c2 secondaryTensor:ey name:nil]
                                                        name:nil];
        MPSGraphTensor *et = [g transposeTensor:E
                                      dimension:1
                                  withDimension:2
                                           name:nil];
        MPSGraphTensor *ex = [g matrixMultiplicationWithPrimaryTensor:et
                                                      secondaryTensor:tx
                                                                 name:nil];
        MPSGraphTensor *dY = [g subtractionWithPrimaryTensor:
            [g multiplicationWithPrimaryTensor:cs secondaryTensor:ty name:nil]
                                             secondaryTensor:
            [g multiplicationWithPrimaryTensor:c2 secondaryTensor:ex name:nil]
                                                        name:nil];

        MPSGraphTensorData *d_x = [[MPSGraphTensorData alloc]
            initWithMTLBuffer:st->b_in0
                        shape:@[@(B), @(N), @(D)]
                     dataType:MPSDataTypeFloat32];
        MPSGraphTensorData *d_y = [[MPSGraphTensorData alloc]
            initWithMTLBuffer:st->b_in1
                        shape:@[@(B), @(M), @(D)]
                     dataType:MPSDataTypeFloat32];
        MPSGraphTensorData *d_dist = [[MPSGraphTensorData alloc]
            initWithMTLBuffer:st->b_out0
                        shape:@[@(B)]
                     dataType:MPSDataTypeFloat32];
        MPSGraphTensorData *d_dx = [[MPSGraphTensorData alloc]
            initWithMTLBuffer:st->b_out1
                        shape:@[@(B), @(N), @(D)]
                     dataType:MPSDataTypeFloat32];
        MPSGraphTensorData *d_dy = [[MPSGraphTensorData alloc]
            initWithMTLBuffer:st->b_out2
                        shape:@[@(B), @(M), @(D)]
                     dataType:MPSDataTypeFloat32];

        add_mpsg_variants(list, @"mpsg.sdtw", g, @{tx : d_x, ty : d_y},
                          @{dist : d_dist, dX : d_dx, dY : d_dy});
    } @catch (NSException *ex) {
        (void)ex;
    }
}

static void build_crf_vit_mpsg_cands(seq_vs_state *st,
                                     NSMutableArray<BMVsSeqCand *> *list)
{
    const uint32_t B = st->crf_desc.batch;
    const uint32_t T = st->crf_desc.max_time;
    const uint32_t K = st->crf_desc.num_states;
    if (T < 2u || K < 2u ||
        (uint64_t)B * (uint64_t)K * (uint64_t)K > (uint64_t)(32u << 20)) {
        return;
    }
    @try {
        // Graph 1: Exact rescaled-GEMM CRF forward-backward + trans_marg GEMM.
        MPSGraph *g1 = [MPSGraph new];
        MPSGraphTensor *t_em1 = [g1 placeholderWithShape:@[@(B), @(T), @(K)]
                                                dataType:MPSDataTypeFloat32
                                                    name:@"emit"];
        MPSGraphTensor *t_tr1 = [g1 placeholderWithShape:@[@(K), @(K)]
                                                dataType:MPSDataTypeFloat32
                                                    name:@"trans"];
        MPSGraphTensor *em_tbk1 = [g1 transposeTensor:t_em1
                                            dimension:0
                                        withDimension:1
                                                 name:nil];
        MPSGraphTensor *zero1 = [g1 constantWithScalar:0.0
                                              dataType:MPSDataTypeFloat32];
        MPSGraphTensor *zero1_i = [g1 constantWithScalar:0
                                                dataType:MPSDataTypeInt32];
        MPSGraphTensor *one1_i = [g1 constantWithScalar:1
                                               dataType:MPSDataTypeInt32];
        MPSGraphTensor *tm1_1 = [g1 constantWithScalar:(double)(T - 1u)
                                              dataType:MPSDataTypeInt32];

        MPSGraphTensor *col_max = [g1 reductionMaximumWithTensor:t_tr1
                                                            axis:0
                                                            name:nil];
        MPSGraphTensor *a_col = [g1 exponentWithTensor:
            [g1 subtractionWithPrimaryTensor:t_tr1
                             secondaryTensor:col_max
                                        name:nil]
                                                  name:nil];
        MPSGraphTensor *row_max = [g1 reductionMaximumWithTensor:t_tr1
                                                            axis:1
                                                            name:nil];
        MPSGraphTensor *row_max_t = [g1 transposeTensor:row_max
                                              dimension:0
                                          withDimension:1
                                                   name:nil];
        MPSGraphTensor *a_row_t = [g1 transposeTensor:
            [g1 exponentWithTensor:[g1 subtractionWithPrimaryTensor:t_tr1
                                                    secondaryTensor:row_max
                                                               name:nil]
                              name:nil]
                                            dimension:0
                                        withDimension:1
                                                 name:nil];

        MPSGraphTensor *e0_1 = [g1 reshapeTensor:
            [g1 sliceTensor:em_tbk1 dimension:0 start:0 length:1 name:nil]
                                       withShape:@[@(B), @(K)]
                                            name:nil];
        MPSGraphTensor *a_init =
            [g1 broadcastTensor:zero1 toShape:@[@(T), @(B), @(K)] name:nil];
        a_init = [g1 scatterAlongAxis:0
                       withDataTensor:a_init
                        updatesTensor:[g1 reshapeTensor:e0_1
                                              withShape:@[@1, @(B), @(K)]
                                                   name:nil]
                        indicesTensor:
            [g1 broadcastTensor:zero1_i toShape:@[@1, @(B), @(K)] name:nil]
                                 mode:MPSGraphScatterModeSet
                                 name:nil];

        NSArray<MPSGraphTensor *> *fo1 = [g1
            forLoopWithNumberOfIterations:[g1 constantWithScalar:(double)(T - 1u)
                                                        dataType:MPSDataTypeInt32]
                     initialBodyArguments:@[e0_1, a_init]
                                     body:^NSArray<MPSGraphTensor *> *(
                                         MPSGraphTensor *iter,
                                         NSArray<MPSGraphTensor *> *args) {
                MPSGraphTensor *t = [g1 additionWithPrimaryTensor:iter
                                                  secondaryTensor:one1_i
                                                             name:nil];
                MPSGraphTensor *et = [g1 reshapeTensor:
                    [g1 gatherWithUpdatesTensor:em_tbk1
                                  indicesTensor:[g1 reshapeTensor:t
                                                        withShape:@[@1]
                                                             name:nil]
                                           axis:0
                                batchDimensions:0
                                           name:nil]
                                             withShape:@[@(B), @(K)]
                                                  name:nil];
                MPSGraphTensor *ma = [g1 reductionMaximumWithTensor:args[0]
                                                               axis:1
                                                               name:nil];
                MPSGraphTensor *at = [g1 exponentWithTensor:
                    [g1 subtractionWithPrimaryTensor:args[0]
                                     secondaryTensor:ma
                                                name:nil]
                                                       name:nil];
                MPSGraphTensor *mv = [g1 matrixMultiplicationWithPrimaryTensor:at
                                                               secondaryTensor:a_col
                                                                          name:nil];
                MPSGraphTensor *ac = [g1 additionWithPrimaryTensor:et
                                                   secondaryTensor:
                    [g1 additionWithPrimaryTensor:
                        [g1 additionWithPrimaryTensor:ma
                                      secondaryTensor:col_max
                                                 name:nil]
                                  secondaryTensor:[g1 logarithmWithTensor:mv
                                                                     name:nil]
                                             name:nil]
                                                              name:nil];
                MPSGraphTensor *tidx =
                    [g1 broadcastTensor:[g1 reshapeTensor:t
                                                withShape:@[@1, @1, @1]
                                                     name:nil]
                                toShape:@[@1, @(B), @(K)]
                                   name:nil];
                MPSGraphTensor *nb = [g1 scatterAlongAxis:0
                                           withDataTensor:args[1]
                                            updatesTensor:
                    [g1 reshapeTensor:ac withShape:@[@1, @(B), @(K)] name:nil]
                                            indicesTensor:tidx
                                                     mode:MPSGraphScatterModeSet
                                                     name:nil];
                return @[ac, nb];
            }
                                     name:nil];

        MPSGraphTensor *a_last = fo1[0];
        MPSGraphTensor *alpha_tbk = fo1[1];
        MPSGraphTensor *mz = [g1 reductionMaximumWithTensor:a_last
                                                       axis:1
                                                       name:nil];
        MPSGraphTensor *log_z = [g1 reshapeTensor:
            [g1 additionWithPrimaryTensor:mz
                          secondaryTensor:
                [g1 logarithmWithTensor:
                    [g1 reductionSumWithTensor:
                        [g1 exponentWithTensor:
                            [g1 subtractionWithPrimaryTensor:a_last
                                             secondaryTensor:mz
                                                        name:nil]
                                          name:nil]
                                          axis:1
                                          name:nil]
                                   name:nil]
                                     name:nil]
                                        withShape:@[@(B)]
                                             name:nil];

        MPSGraphTensor *b0 =
            [g1 broadcastTensor:zero1 toShape:@[@(B), @(K)] name:nil];
        MPSGraphTensor *b_init =
            [g1 broadcastTensor:zero1 toShape:@[@(T), @(B), @(K)] name:nil];

        NSArray<MPSGraphTensor *> *bo1 = [g1
            forLoopWithNumberOfIterations:[g1 constantWithScalar:(double)(T - 1u)
                                                        dataType:MPSDataTypeInt32]
                     initialBodyArguments:@[b0, b_init]
                                     body:^NSArray<MPSGraphTensor *> *(
                                         MPSGraphTensor *iter,
                                         NSArray<MPSGraphTensor *> *args) {
                MPSGraphTensor *t = [g1 subtractionWithPrimaryTensor:tm1_1
                                                     secondaryTensor:iter
                                                                name:nil];
                MPSGraphTensor *tm1 = [g1 subtractionWithPrimaryTensor:t
                                                       secondaryTensor:one1_i
                                                                  name:nil];
                MPSGraphTensor *et = [g1 reshapeTensor:
                    [g1 gatherWithUpdatesTensor:em_tbk1
                                  indicesTensor:[g1 reshapeTensor:t
                                                        withShape:@[@1]
                                                             name:nil]
                                           axis:0
                                batchDimensions:0
                                           name:nil]
                                             withShape:@[@(B), @(K)]
                                                  name:nil];
                MPSGraphTensor *eb = [g1 additionWithPrimaryTensor:et
                                                   secondaryTensor:args[0]
                                                              name:nil];
                MPSGraphTensor *mb = [g1 reductionMaximumWithTensor:eb
                                                               axis:1
                                                               name:nil];
                MPSGraphTensor *bt = [g1 exponentWithTensor:
                    [g1 subtractionWithPrimaryTensor:eb
                                     secondaryTensor:mb
                                                name:nil]
                                                       name:nil];
                MPSGraphTensor *mv = [g1 matrixMultiplicationWithPrimaryTensor:bt
                                                               secondaryTensor:a_row_t
                                                                          name:nil];
                MPSGraphTensor *bn = [g1 additionWithPrimaryTensor:
                    [g1 additionWithPrimaryTensor:mb
                                  secondaryTensor:row_max_t
                                             name:nil]
                                                   secondaryTensor:
                    [g1 logarithmWithTensor:mv name:nil]
                                                              name:nil];
                MPSGraphTensor *tidx =
                    [g1 broadcastTensor:[g1 reshapeTensor:tm1
                                                withShape:@[@1, @1, @1]
                                                     name:nil]
                                toShape:@[@1, @(B), @(K)]
                                   name:nil];
                MPSGraphTensor *nb = [g1 scatterAlongAxis:0
                                           withDataTensor:args[1]
                                            updatesTensor:
                    [g1 reshapeTensor:bn withShape:@[@1, @(B), @(K)] name:nil]
                                            indicesTensor:tidx
                                                     mode:MPSGraphScatterModeSet
                                                     name:nil];
                return @[bn, nb];
            }
                                     name:nil];

        MPSGraphTensor *beta_tbk = bo1[1];
        MPSGraphTensor *lz_1b1 = [g1 reshapeTensor:log_z
                                         withShape:@[@1, @(B), @1]
                                              name:nil];
        MPSGraphTensor *nm_tbk = [g1 exponentWithTensor:
            [g1 subtractionWithPrimaryTensor:
                [g1 additionWithPrimaryTensor:alpha_tbk
                              secondaryTensor:beta_tbk
                                         name:nil]
                             secondaryTensor:lz_1b1
                                        name:nil]
                                                   name:nil];
        MPSGraphTensor *node_marg = [g1 transposeTensor:nm_tbk
                                              dimension:0
                                          withDimension:1
                                                   name:nil];

        MPSGraphTensor *a_pre = [g1 sliceTensor:alpha_tbk
                                      dimension:0
                                          start:0
                                         length:(T - 1u)
                                           name:nil];
        MPSGraphTensor *eb_nxt = [g1 additionWithPrimaryTensor:
            [g1 sliceTensor:em_tbk1 dimension:0 start:1 length:(T - 1u) name:nil]
                                               secondaryTensor:
            [g1 sliceTensor:beta_tbk dimension:0 start:1 length:(T - 1u) name:nil]
                                                          name:nil];
        MPSGraphTensor *ma_pre = [g1 reductionMaximumWithTensor:a_pre
                                                           axis:2
                                                           name:nil];
        MPSGraphTensor *amax = [g1 reductionMaximumWithTensor:col_max
                                                         axis:1
                                                         name:nil];
        const uint64_t nf = (uint64_t)(T - 1u) * (uint64_t)B;
        MPSGraphTensor *U = [g1 reshapeTensor:
            [g1 exponentWithTensor:[g1 subtractionWithPrimaryTensor:a_pre
                                                    secondaryTensor:ma_pre
                                                               name:nil]
                              name:nil]
                                    withShape:@[@(nf), @(K)]
                                         name:nil];
        MPSGraphTensor *V = [g1 reshapeTensor:
            [g1 exponentWithTensor:
                [g1 subtractionWithPrimaryTensor:
                    [g1 additionWithPrimaryTensor:
                        [g1 additionWithPrimaryTensor:eb_nxt
                                      secondaryTensor:ma_pre
                                                 name:nil]
                                  secondaryTensor:amax
                                             name:nil]
                                 secondaryTensor:lz_1b1
                                            name:nil]
                              name:nil]
                                    withShape:@[@(nf), @(K)]
                                         name:nil];
        MPSGraphTensor *trans_marg = [g1 multiplicationWithPrimaryTensor:
            [g1 matrixMultiplicationWithPrimaryTensor:
                [g1 transposeTensor:U dimension:0 withDimension:1 name:nil]
                                      secondaryTensor:V
                                                 name:nil]
                                                         secondaryTensor:
            [g1 exponentWithTensor:[g1 subtractionWithPrimaryTensor:t_tr1
                                                    secondaryTensor:amax
                                                               name:nil]
                              name:nil]
                                                                    name:nil];

        // Graph 2: Exact Viterbi decoding (best_score, path) on same CB.
        MPSGraph *g2 = [MPSGraph new];
        MPSGraphTensor *t_em2 = [g2 placeholderWithShape:@[@(B), @(T), @(K)]
                                                dataType:MPSDataTypeFloat32
                                                    name:@"emit"];
        MPSGraphTensor *t_tr2 = [g2 placeholderWithShape:@[@(K), @(K)]
                                                dataType:MPSDataTypeFloat32
                                                    name:@"trans"];
        MPSGraphTensor *em_tbk2 = [g2 transposeTensor:t_em2
                                            dimension:0
                                        withDimension:1
                                                 name:nil];
        MPSGraphTensor *tr3_2 = [g2 reshapeTensor:t_tr2
                                        withShape:@[@1, @(K), @(K)]
                                             name:nil];
        MPSGraphTensor *zero2 = [g2 constantWithScalar:0.0
                                              dataType:MPSDataTypeFloat32];
        MPSGraphTensor *one2_i = [g2 constantWithScalar:1
                                               dataType:MPSDataTypeInt32];
        MPSGraphTensor *tm1_2 = [g2 constantWithScalar:(double)(T - 1u)
                                              dataType:MPSDataTypeInt32];
        MPSGraphTensor *e0_2 = [g2 reshapeTensor:
            [g2 sliceTensor:em_tbk2 dimension:0 start:0 length:1 name:nil]
                                       withShape:@[@(B), @(K)]
                                            name:nil];
        MPSGraphTensor *bp_init =
            [g2 broadcastTensor:zero2 toShape:@[@(T), @(B), @(K)] name:nil];

        NSArray<MPSGraphTensor *> *fo2 = [g2
            forLoopWithNumberOfIterations:[g2 constantWithScalar:(double)(T - 1u)
                                                        dataType:MPSDataTypeInt32]
                     initialBodyArguments:@[e0_2, bp_init]
                                     body:^NSArray<MPSGraphTensor *> *(
                                         MPSGraphTensor *iter,
                                         NSArray<MPSGraphTensor *> *args) {
                MPSGraphTensor *t = [g2 additionWithPrimaryTensor:iter
                                                  secondaryTensor:one2_i
                                                             name:nil];
                MPSGraphTensor *et = [g2 reshapeTensor:
                    [g2 gatherWithUpdatesTensor:em_tbk2
                                  indicesTensor:[g2 reshapeTensor:t
                                                        withShape:@[@1]
                                                             name:nil]
                                           axis:0
                                batchDimensions:0
                                           name:nil]
                                             withShape:@[@(B), @(K)]
                                                  name:nil];
                MPSGraphTensor *vs = [g2 additionWithPrimaryTensor:
                    [g2 reshapeTensor:args[0]
                            withShape:@[@(B), @(K), @1]
                                 name:nil]
                                                   secondaryTensor:tr3_2
                                                              name:nil];
                MPSGraphTensor *vm = [g2 reshapeTensor:
                    [g2 reductionMaximumWithTensor:vs axis:1 name:nil]
                                             withShape:@[@(B), @(K)]
                                                  name:nil];
                MPSGraphTensor *va = [g2 castTensor:
                    [g2 reshapeTensor:
                        [g2 reductionArgMaximumWithTensor:vs axis:1 name:nil]
                            withShape:@[@(B), @(K)]
                                 name:nil]
                                             toType:MPSDataTypeFloat32
                                               name:nil];
                MPSGraphTensor *vn = [g2 additionWithPrimaryTensor:vm
                                                   secondaryTensor:et
                                                              name:nil];
                MPSGraphTensor *tidx =
                    [g2 broadcastTensor:[g2 reshapeTensor:t
                                                withShape:@[@1, @1, @1]
                                                     name:nil]
                                toShape:@[@1, @(B), @(K)]
                                   name:nil];
                MPSGraphTensor *nbp = [g2 scatterAlongAxis:0
                                            withDataTensor:args[1]
                                             updatesTensor:
                    [g2 reshapeTensor:va withShape:@[@1, @(B), @(K)] name:nil]
                                             indicesTensor:tidx
                                                      mode:MPSGraphScatterModeSet
                                                      name:nil];
                return @[vn, nbp];
            }
                                     name:nil];

        MPSGraphTensor *v_last = fo2[0];
        MPSGraphTensor *bp_tbk = fo2[1];
        MPSGraphTensor *best_sc = [g2 reshapeTensor:
            [g2 reductionMaximumWithTensor:v_last axis:1 name:nil]
                                          withShape:@[@(B)]
                                               name:nil];
        MPSGraphTensor *s_last_f = [g2 castTensor:
            [g2 reductionArgMaximumWithTensor:v_last axis:1 name:nil]
                                           toType:MPSDataTypeFloat32
                                             name:nil];
        MPSGraphTensor *k_coord_f = [g2 castTensor:
            [g2 coordinateAlongAxis:1 withShape:@[@1, @(K)] name:nil]
                                            toType:MPSDataTypeFloat32
                                              name:nil];
        MPSGraphTensor *p_init =
            [g2 broadcastTensor:zero2 toShape:@[@(T), @(B), @1] name:nil];
        p_init = [g2 scatterAlongAxis:0
                       withDataTensor:p_init
                        updatesTensor:[g2 reshapeTensor:s_last_f
                                              withShape:@[@1, @(B), @1]
                                                   name:nil]
                        indicesTensor:
            [g2 broadcastTensor:[g2 reshapeTensor:tm1_2
                                        withShape:@[@1, @1, @1]
                                             name:nil]
                        toShape:@[@1, @(B), @1]
                           name:nil]
                                 mode:MPSGraphScatterModeSet
                                 name:nil];

        NSArray<MPSGraphTensor *> *bo2 = [g2
            forLoopWithNumberOfIterations:[g2 constantWithScalar:(double)(T - 1u)
                                                        dataType:MPSDataTypeInt32]
                     initialBodyArguments:@[s_last_f, p_init]
                                     body:^NSArray<MPSGraphTensor *> *(
                                         MPSGraphTensor *iter,
                                         NSArray<MPSGraphTensor *> *args) {
                MPSGraphTensor *t = [g2 subtractionWithPrimaryTensor:tm1_2
                                                     secondaryTensor:iter
                                                                name:nil];
                MPSGraphTensor *tm1 = [g2 subtractionWithPrimaryTensor:t
                                                       secondaryTensor:one2_i
                                                                  name:nil];
                MPSGraphTensor *bpt = [g2 reshapeTensor:
                    [g2 gatherWithUpdatesTensor:bp_tbk
                                  indicesTensor:[g2 reshapeTensor:t
                                                        withShape:@[@1]
                                                             name:nil]
                                           axis:0
                                batchDimensions:0
                                           name:nil]
                                              withShape:@[@(B), @(K)]
                                                   name:nil];
                MPSGraphTensor *ps2 = [g2 reductionSumWithTensor:
                    [g2 selectWithPredicateTensor:
                        [g2 equalWithPrimaryTensor:k_coord_f
                                   secondaryTensor:args[0]
                                              name:nil]
                              truePredicateTensor:bpt
                             falsePredicateTensor:zero2
                                             name:nil]
                                                            axis:1
                                                            name:nil];
                MPSGraphTensor *pidx =
                    [g2 broadcastTensor:[g2 reshapeTensor:tm1
                                                withShape:@[@1, @1, @1]
                                                     name:nil]
                                toShape:@[@1, @(B), @1]
                                   name:nil];
                MPSGraphTensor *npt = [g2 scatterAlongAxis:0
                                            withDataTensor:args[1]
                                             updatesTensor:
                    [g2 reshapeTensor:ps2 withShape:@[@1, @(B), @1] name:nil]
                                             indicesTensor:pidx
                                                      mode:MPSGraphScatterModeSet
                                                      name:nil];
                return @[ps2, npt];
            }
                                     name:nil];

        MPSGraphTensor *path = [g2 castTensor:
            [g2 transposeTensor:[g2 reshapeTensor:bo2[1]
                                        withShape:@[@(T), @(B)]
                                             name:nil]
                      dimension:0
                  withDimension:1
                           name:nil]
                                       toType:MPSDataTypeInt32
                                         name:nil];

        MPSGraphTensorData *d_em = [[MPSGraphTensorData alloc]
            initWithMTLBuffer:st->b_in0
                        shape:@[@(B), @(T), @(K)]
                     dataType:MPSDataTypeFloat32];
        MPSGraphTensorData *d_tr = [[MPSGraphTensorData alloc]
            initWithMTLBuffer:st->b_in1
                        shape:@[@(K), @(K)]
                     dataType:MPSDataTypeFloat32];
        MPSGraphTensorData *d_lz = [[MPSGraphTensorData alloc]
            initWithMTLBuffer:st->b_out0
                        shape:@[@(B)]
                     dataType:MPSDataTypeFloat32];
        MPSGraphTensorData *d_nm = [[MPSGraphTensorData alloc]
            initWithMTLBuffer:st->b_out1
                        shape:@[@(B), @(T), @(K)]
                     dataType:MPSDataTypeFloat32];
        MPSGraphTensorData *d_tm = [[MPSGraphTensorData alloc]
            initWithMTLBuffer:st->b_out2
                        shape:@[@(K), @(K)]
                     dataType:MPSDataTypeFloat32];
        MPSGraphTensorData *d_pt = [[MPSGraphTensorData alloc]
            initWithMTLBuffer:st->b_out3
                        shape:@[@(B), @(T)]
                     dataType:MPSDataTypeInt32];
        MPSGraphTensorData *d_bs = [[MPSGraphTensorData alloc]
            initWithMTLBuffer:st->b_out4
                        shape:@[@(B)]
                     dataType:MPSDataTypeFloat32];

        add_mpsg_pair_variants(list, @"mpsg.crf_vit", g1,
                               @{t_em1 : d_em, t_tr1 : d_tr},
                               @{log_z : d_lz, node_marg : d_nm,
                                 trans_marg : d_tm},
                               g2, @{t_em2 : d_em, t_tr2 : d_tr},
                               @{path : d_pt, best_sc : d_bs});
    } @catch (NSException *ex) {
        (void)ex;
    }
}

// ---------------------------------------------------------------------------
// Candidate & Ours Execution / Trials / Sampling
// ---------------------------------------------------------------------------

static bm_status run_cand_once(seq_vs_state *st, BMVsSeqCand *cand,
                               int use_event)
{
    if (cand.kind == SEQ_CAND_MPSGRAPH) {
        @autoreleasepool {
            @try {
                MPSCommandBuffer *mcb = [MPSCommandBuffer
                    commandBufferFromCommandQueue:g_seq_vs_queue];
                if (mcb == nil) {
                    return BM_ERR_METAL;
                }
                if (cand.useExec) {
                    [cand.exec encodeToCommandBuffer:mcb
                                         inputsArray:cand.execInputs
                                        resultsArray:cand.execResults
                                 executionDescriptor:nil];
                    if (cand.exec2 != nil) {
                        [cand.exec2 encodeToCommandBuffer:mcb
                                              inputsArray:cand.execInputs2
                                             resultsArray:cand.execResults2
                                      executionDescriptor:nil];
                    }
                } else {
                    [cand.graph encodeToCommandBuffer:mcb
                                                feeds:cand.feeds
                                     targetOperations:nil
                                    resultsDictionary:cand.results
                                  executionDescriptor:cand.execDesc];
                    if (cand.graph2 != nil) {
                        [cand.graph2 encodeToCommandBuffer:mcb
                                                     feeds:cand.feeds2
                                          targetOperations:nil
                                         resultsDictionary:cand.results2
                                       executionDescriptor:cand.execDesc];
                    }
                }
                return wait_cb_vs(mcb, use_event);
            } @catch (NSException *ex) {
                (void)ex;
                return BM_ERR_METAL;
            }
        }
    }
    const int use_accel = (cand.kind == SEQ_CAND_ACCEL_GCD) ? 1 : 0;
    const int n_parts =
        (cand.kind == SEQ_CAND_CPU_1T) ? 1 : (int)SEQ_VS_GCD_PARTS;
    switch (st->which) {
    case SEQ_VS_CTC_GPU:
    case SEQ_VS_CTC_HETERO:
        base_ctc_run(st, use_accel, n_parts);
        return BM_OK;
    case SEQ_VS_SDTW_GPU:
    case SEQ_VS_SDTW_HETERO:
        base_sdtw_run(st, use_accel, n_parts);
        return BM_OK;
    case SEQ_VS_CRF_VIT_GPU:
        base_crf_vit_run(st, use_accel, n_parts);
        return BM_OK;
    case SEQ_VS_BEAM_HETERO:
        base_beam_run(st, use_accel, n_parts);
        return BM_OK;
    }
    return BM_ERR_ARG;
}

static bm_status trial_cand(seq_vs_state *st, BMVsSeqCand *cand, int use_event,
                            double *med_ns)
{
    uint64_t f0 = bm_cpu_now_ns();
    bm_status rc = run_cand_once(st, cand, use_event);
    uint64_t f1 = bm_cpu_now_ns();
    if (rc != BM_OK) {
        return rc;
    }
    double first_ns = (double)(f1 - f0);
    // Avoid spending minutes trialing an already orders-of-magnitude slower candidate.
    if (first_ns > 1.5e9) {
        *med_ns = first_ns;
        return BM_OK;
    }
    if (first_ns > 1.5e8) {
        uint64_t s0 = bm_cpu_now_ns();
        rc = run_cand_once(st, cand, use_event);
        uint64_t s1 = bm_cpu_now_ns();
        if (rc != BM_OK) {
            return rc;
        }
        *med_ns = (double)(s1 - s0);
        return BM_OK;
    }
    uint64_t w0 = bm_cpu_now_ns();
    int w_iters = 0;
    while (bm_cpu_now_ns() - w0 < SEQ_VS_TRIAL_WARM_NS && w_iters < 4) {
        rc = run_cand_once(st, cand, use_event);
        if (rc != BM_OK) {
            return rc;
        }
        w_iters++;
    }
    double ts[SEQ_VS_TRIAL_SAMPLES];
    for (int i = 0; i < SEQ_VS_TRIAL_SAMPLES; i++) {
        uint64_t t0 = bm_cpu_now_ns();
        rc = run_cand_once(st, cand, use_event);
        uint64_t t1 = bm_cpu_now_ns();
        if (rc != BM_OK) {
            return rc;
        }
        ts[i] = (double)(t1 - t0);
    }
    *med_ns = median_double(ts, SEQ_VS_TRIAL_SAMPLES);
    return BM_OK;
}

static bm_status run_ours_once(seq_vs_state *st)
{
    switch (st->which) {
    case SEQ_VS_CTC_GPU:
    case SEQ_VS_CTC_HETERO:
        return bm_gpu_seq_ctc_loss_grad_f32(
            st->eng, &st->ctc_desc, (__bridge void *)st->o_in0,
            (__bridge void *)st->o_in1, (__bridge void *)st->o_in2,
            (__bridge void *)st->o_in3, (__bridge void *)st->o_out0,
            (__bridge void *)st->o_out1, NULL);
    case SEQ_VS_SDTW_GPU:
    case SEQ_VS_SDTW_HETERO:
        return bm_gpu_seq_soft_dtw_f32(
            st->eng, &st->sdtw_desc, (__bridge void *)st->o_in0, NULL,
            (__bridge void *)st->o_in1, NULL, (__bridge void *)st->o_out0,
            (__bridge void *)st->o_out1, (__bridge void *)st->o_out2, NULL);
    case SEQ_VS_CRF_VIT_GPU:
        @autoreleasepool {
            id<MTLCommandBuffer> cb = [g_seq_vs_queue commandBuffer];
            if (cb == nil) {
                return BM_ERR_METAL;
            }
            bm_status rc = bm_gpu_seq_crf_f32_encode(
                st->eng, (__bridge void *)cb, &st->crf_desc,
                (__bridge void *)st->o_in0, 0u, (__bridge void *)st->o_in1, 0u,
                NULL, 0u, NULL, 0u, NULL, 0u, (__bridge void *)st->o_out0, 0u,
                (__bridge void *)st->o_out1, 0u, (__bridge void *)st->o_out2,
                0u);
            if (rc != BM_OK) {
                return rc;
            }
            rc = bm_gpu_seq_viterbi_f32_encode(
                st->eng, (__bridge void *)cb, &st->crf_desc,
                (__bridge void *)st->o_in0, 0u, (__bridge void *)st->o_in1, 0u,
                NULL, 0u, NULL, 0u, NULL, 0u, (__bridge void *)st->o_out3, 0u,
                (__bridge void *)st->o_out4, 0u);
            if (rc != BM_OK) {
                return rc;
            }
            return wait_cb_vs(cb, 1);
        }
    case SEQ_VS_BEAM_HETERO:
        return bm_gpu_seq_ctc_beam_search_f32(
            st->eng, &st->beam_desc, (__bridge void *)st->o_in0,
            (__bridge void *)st->o_in1, (__bridge void *)st->o_out0,
            (__bridge void *)st->o_out1, (__bridge void *)st->o_out2, NULL);
    }
    return BM_ERR_ARG;
}

static bm_status seq_vs_sample(void *state, int side, uint32_t calls,
                               uint64_t *ns)
{
    seq_vs_state *st = (seq_vs_state *)state;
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
// Independent Pure-Double Parallel Reference & Strict && Verification
// ---------------------------------------------------------------------------

typedef struct seq_vs_ref {
    double *out0;
    double *out1;
    double *out2;
    int32_t *iout0;
    uint32_t *uout0;
    double *out4;
} seq_vs_ref;

static void seq_ref_free(seq_vs_ref *r)
{
    free(r->out0);
    free(r->out1);
    free(r->out2);
    free(r->iout0);
    free(r->uout0);
    free(r->out4);
    memset(r, 0, sizeof *r);
}

static inline double ref_logaddexp2(double a, double b)
{
    if (a == -INFINITY) {
        return b;
    }
    if (b == -INFINITY) {
        return a;
    }
    double m = a > b ? a : b;
    return m + log1p(exp(-fabs(a - b)));
}

static inline double ref_logaddexp3(double a, double b, double c)
{
    double m = a > b ? a : b;
    if (c > m) {
        m = c;
    }
    if (m == -INFINITY) {
        return -INFINITY;
    }
    double s = 0.0;
    if (a != -INFINITY) {
        s += (a == m) ? 1.0 : exp(a - m);
    }
    if (b != -INFINITY) {
        s += (b == m) ? 1.0 : exp(b - m);
    }
    if (c != -INFINITY) {
        s += (c == m) ? 1.0 : exp(c - m);
    }
    return m + log(s);
}

static inline double ref_min_gamma3(double a, double b, double c, double gamma,
                                    double inv_g)
{
    double m = a < b ? a : b;
    if (c < m) {
        m = c;
    }
    if (!isfinite(m)) {
        return INFINITY;
    }
    double s = 0.0;
    if (isfinite(a)) {
        s += (a == m) ? 1.0 : exp((m - a) * inv_g);
    }
    if (isfinite(b)) {
        s += (b == m) ? 1.0 : exp((m - b) * inv_g);
    }
    if (isfinite(c)) {
        s += (c == m) ? 1.0 : exp((m - c) * inv_g);
    }
    return m - gamma * log(s);
}

typedef struct ref_beam_hyp {
    double p_b, p_nb, score;
    uint32_t len;
    int32_t last_tok, trie_idx;
    uint64_t hash;
} ref_beam_hyp;

typedef struct ref_beam_cand {
    double p_b, p_nb, score;
    uint32_t len;
    int32_t last_tok, trie_idx, parent_tid;
    uint64_t hash;
} ref_beam_cand;

static void ref_mat_cand(const vs_beam_trie *tr, const ref_beam_cand *c,
                         int32_t *buf)
{
    uint32_t pos = c->len;
    int32_t cur = c->trie_idx;
    if (cur < 0 && pos > 0u) {
        buf[--pos] = c->last_tok;
        cur = c->parent_tid;
    }
    while (cur >= 0 && pos > 0u) {
        buf[--pos] = tr[cur].tok;
        cur = tr[cur].parent;
    }
}

static int ref_cand_better(const vs_beam_trie *tr, const ref_beam_cand *a,
                           const ref_beam_cand *b, int32_t *ta, int32_t *tb)
{
    if (a->score != b->score) {
        return a->score > b->score ? 1 : 0;
    }
    ref_mat_cand(tr, a, ta);
    ref_mat_cand(tr, b, tb);
    uint32_t lim = a->len < b->len ? a->len : b->len;
    for (uint32_t i = 0u; i < lim; i++) {
        if (ta[i] != tb[i]) {
            return ta[i] < tb[i] ? 1 : 0;
        }
    }
    return a->len < b->len ? 1 : 0;
}

static int build_seq_ref(seq_vs_state *st, seq_vs_ref *r)
{
    memset(r, 0, sizeof *r);
    dispatch_queue_t dq =
        dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
    __block int oom = 0;

    if (st->which == SEQ_VS_CTC_GPU || st->which == SEQ_VS_CTC_HETERO) {
        const uint32_t B = st->ctc_desc.batch;
        const uint32_t T = st->ctc_desc.max_time;
        const uint32_t L = st->ctc_desc.max_target_len;
        const uint32_t V = st->ctc_desc.vocab_size;
        const uint32_t S = 2u * L + 1u;
        const uint32_t blank = st->ctc_desc.blank_id;
        const size_t tv = (size_t)T * V;

        r->out0 = (double *)malloc((size_t)B * sizeof(double));
        r->out1 = (double *)malloc((size_t)B * tv * sizeof(double));
        if (!r->out0 || !r->out1) {
            return 0;
        }
        const float *logits = (const float *)st->o_in0.contents;
        const int32_t *targets = (const int32_t *)st->o_in2.contents;

        dispatch_apply((size_t)B, dq, ^(size_t bi) {
            uint32_t b = (uint32_t)bi;
            double *ye =
                (double *)malloc((size_t)T * (L + 1u) * sizeof(double));
            double *al = (double *)malloc((size_t)T * S * sizeof(double));
            double *b0 = (double *)malloc((size_t)S * sizeof(double));
            double *b1 = (double *)malloc((size_t)S * sizeof(double));
            if (!ye || !al || !b0 || !b1) {
                free(ye);
                free(al);
                free(b0);
                free(b1);
                __atomic_store_n(&oom, 1, __ATOMIC_RELAXED);
                return;
            }
            const float *lb = logits + (size_t)b * tv;
            const int32_t *tb = targets + (size_t)b * L;
            double *dlb = r->out1 + (size_t)b * tv;

            for (uint32_t t = 0u; t < T; t++) {
                const float *src = lb + (size_t)t * V;
                double *dst = dlb + (size_t)t * V;
                double mx = (double)src[0];
                for (uint32_t v = 1u; v < V; v++) {
                    double x = (double)src[v];
                    if (x > mx) {
                        mx = x;
                    }
                }
                double sm = 0.0;
                for (uint32_t v = 0u; v < V; v++) {
                    double e = exp((double)src[v] - mx);
                    dst[v] = e;
                    sm += e;
                }
                double inv = 1.0 / sm;
                for (uint32_t v = 0u; v < V; v++) {
                    dst[v] *= inv;
                }
                double lse = mx + log(sm);
                double *yt = ye + (size_t)t * (L + 1u);
                yt[0] = (double)src[blank] - lse;
                for (uint32_t l = 0u; l < L; l++) {
                    yt[l + 1u] = (double)src[tb[l]] - lse;
                }
            }
            al[0] = ye[0];
            if (S > 1u) {
                al[1] = ye[1];
            }
            for (uint32_t s = 2u; s < S; s++) {
                al[s] = -INFINITY;
            }
            for (uint32_t t = 1u; t < T; t++) {
                const double *ap = al + (size_t)(t - 1u) * S;
                double *ac = al + (size_t)t * S;
                const double *yt = ye + (size_t)t * (L + 1u);
                for (uint32_t s = 0u; s < S; s++) {
                    double a0 = ap[s];
                    double a1 = s >= 1u ? ap[s - 1u] : -INFINITY;
                    double a2 = -INFINITY;
                    if (s >= 2u && (s & 1u) != 0u) {
                        uint32_t l = s >> 1;
                        if (tb[l] != tb[l - 1u]) {
                            a2 = ap[s - 2u];
                        }
                    }
                    double em = (s & 1u) ? yt[(s >> 1) + 1u] : yt[0];
                    ac[s] = ref_logaddexp3(a0, a1, a2) + em;
                }
            }
            const double *alast = al + (size_t)(T - 1u) * S;
            double lz =
                S == 1u ? alast[0] : ref_logaddexp2(alast[S - 1u], alast[S - 2u]);
            r->out0[b] = -lz;

            double *bc = b0, *bn = b1;
            for (uint32_t s = 0u; s < S; s++) {
                bc[s] = (s + 2u >= S) ? 0.0 : -INFINITY;
            }
            for (uint32_t tr = 0u; tr < T; tr++) {
                uint32_t t = T - 1u - tr;
                const double *at = al + (size_t)t * S;
                double *dl = dlb + (size_t)t * V;
                double bsum = 0.0;
                for (uint32_t s = 0u; s < S; s++) {
                    double ab = at[s] + bc[s] - lz;
                    double pr = ab <= -700.0 ? 0.0 : exp(ab);
                    if ((s & 1u) == 0u) {
                        bsum += pr;
                    } else {
                        dl[tb[s >> 1]] -= pr;
                    }
                }
                dl[blank] -= bsum;
                if (t == 0u) {
                    break;
                }
                const double *yt = ye + (size_t)t * (L + 1u);
                for (uint32_t s = 0u; s < S; s++) {
                    double em0 = (s & 1u) ? yt[(s >> 1) + 1u] : yt[0];
                    double v0 = bc[s] + em0;
                    double v1 = -INFINITY;
                    if (s + 1u < S) {
                        uint32_t s1 = s + 1u;
                        double em1 = (s1 & 1u) ? yt[(s1 >> 1) + 1u] : yt[0];
                        v1 = bc[s1] + em1;
                    }
                    double v2 = -INFINITY;
                    if (s + 2u < S && (s & 1u) != 0u) {
                        uint32_t l = s >> 1;
                        if (tb[l + 1u] != tb[l]) {
                            v2 = bc[s + 2u] + yt[l + 2u];
                        }
                    }
                    bn[s] = ref_logaddexp3(v0, v1, v2);
                }
                double *sw = bc;
                bc = bn;
                bn = sw;
            }
            free(ye);
            free(al);
            free(b0);
            free(b1);
        });
        return !oom;
    }

    if (st->which == SEQ_VS_SDTW_GPU || st->which == SEQ_VS_SDTW_HETERO) {
        const uint32_t B = st->sdtw_desc.batch;
        const uint32_t N = st->sdtw_desc.len_x;
        const uint32_t M = st->sdtw_desc.len_y;
        const uint32_t D = st->sdtw_desc.dim;
        const double gamma = (double)st->sdtw_desc.gamma;
        const double inv_g = 1.0 / gamma;
        const size_t W = (size_t)M + 2u;

        r->out0 = (double *)malloc((size_t)B * sizeof(double));
        r->out1 = (double *)malloc((size_t)B * N * D * sizeof(double));
        r->out2 = (double *)malloc((size_t)B * M * D * sizeof(double));
        if (!r->out0 || !r->out1 || !r->out2) {
            return 0;
        }
        const float *X = (const float *)st->o_in0.contents;
        const float *Y = (const float *)st->o_in1.contents;

        dispatch_apply((size_t)B, dq, ^(size_t bi) {
            uint32_t b = (uint32_t)bi;
            double *C = (double *)malloc((size_t)N * M * sizeof(double));
            double *R =
                (double *)malloc((size_t)(N + 2u) * W * sizeof(double));
            double *E =
                (double *)malloc((size_t)(N + 2u) * W * sizeof(double));
            if (!C || !R || !E) {
                free(C);
                free(R);
                free(E);
                __atomic_store_n(&oom, 1, __ATOMIC_RELAXED);
                return;
            }
            const float *xb = X + (size_t)b * N * D;
            const float *yb = Y + (size_t)b * M * D;
            double *dxb = r->out1 + (size_t)b * N * D;
            double *dyb = r->out2 + (size_t)b * M * D;

            for (uint32_t i = 0u; i < N; i++) {
                const float *xi = xb + (size_t)i * D;
                double *cr = C + (size_t)i * M;
                for (uint32_t j = 0u; j < M; j++) {
                    const float *yj = yb + (size_t)j * D;
                    double s = 0.0;
                    for (uint32_t d = 0u; d < D; d++) {
                        double df = (double)xi[d] - (double)yj[d];
                        s += df * df;
                    }
                    cr[j] = s;
                }
            }
            for (uint32_t j = 0u; j <= M + 1u; j++) {
                R[j] = INFINITY;
                R[(size_t)(N + 1u) * W + j] = -INFINITY;
            }
            for (uint32_t i = 0u; i <= N + 1u; i++) {
                R[(size_t)i * W] = INFINITY;
                R[(size_t)i * W + M + 1u] = -INFINITY;
            }
            R[0] = 0.0;
            for (uint32_t i = 1u; i <= N; i++) {
                const double *rp = R + (size_t)(i - 1u) * W;
                double *rc = R + (size_t)i * W;
                const double *cr = C + (size_t)(i - 1u) * M;
                for (uint32_t j = 1u; j <= M; j++) {
                    rc[j] = cr[j - 1u] +
                            ref_min_gamma3(rp[j], rc[j - 1u], rp[j - 1u], gamma,
                                           inv_g);
                }
            }
            r->out0[b] = R[(size_t)N * W + M];

            for (uint32_t j = 0u; j <= M + 1u; j++) {
                E[(size_t)(N + 1u) * W + j] = 0.0;
            }
            for (uint32_t i = 0u; i <= N + 1u; i++) {
                E[(size_t)i * W + M + 1u] = 0.0;
            }
            E[(size_t)N * W + M] = 1.0;
            for (uint32_t i = N; i >= 1u; i--) {
                double *ec = E + (size_t)i * W;
                const double *en = E + (size_t)(i + 1u) * W;
                const double *rc = R + (size_t)i * W;
                const double *rn = R + (size_t)(i + 1u) * W;
                for (uint32_t j = M; j >= 1u; j--) {
                    if (i == N && j == M) {
                        continue;
                    }
                    double rcur = rc[j];
                    double acc = 0.0;
                    if (i < N) {
                        double a = (rn[j] - C[(size_t)i * M + (j - 1u)] - rcur) *
                                   inv_g;
                        if (a > 0.0) {
                            a = 0.0;
                        }
                        acc += en[j] * exp(a);
                    }
                    if (j < M) {
                        double a =
                            (rc[j + 1u] - C[(size_t)(i - 1u) * M + j] - rcur) *
                            inv_g;
                        if (a > 0.0) {
                            a = 0.0;
                        }
                        acc += ec[j + 1u] * exp(a);
                    }
                    if (i < N && j < M) {
                        double a =
                            (rn[j + 1u] - C[(size_t)i * M + j] - rcur) * inv_g;
                        if (a > 0.0) {
                            a = 0.0;
                        }
                        acc += en[j + 1u] * exp(a);
                    }
                    ec[j] = acc;
                }
            }
            memset(dxb, 0, (size_t)N * D * sizeof(double));
            memset(dyb, 0, (size_t)M * D * sizeof(double));
            for (uint32_t i = 0u; i < N; i++) {
                const float *xi = xb + (size_t)i * D;
                double *dxi = dxb + (size_t)i * D;
                const double *er = E + (size_t)(i + 1u) * W + 1u;
                for (uint32_t j = 0u; j < M; j++) {
                    double e2 = 2.0 * er[j];
                    if (e2 == 0.0) {
                        continue;
                    }
                    const float *yj = yb + (size_t)j * D;
                    double *dyj = dyb + (size_t)j * D;
                    for (uint32_t d = 0u; d < D; d++) {
                        double df = e2 * ((double)xi[d] - (double)yj[d]);
                        dxi[d] += df;
                        dyj[d] -= df;
                    }
                }
            }
            free(C);
            free(R);
            free(E);
        });
        return !oom;
    }

    if (st->which == SEQ_VS_CRF_VIT_GPU) {
        const uint32_t B = st->crf_desc.batch;
        const uint32_t T = st->crf_desc.max_time;
        const uint32_t K = st->crf_desc.num_states;
        const size_t tk = (size_t)T * K;
        const size_t kk = (size_t)K * K;

        r->out0 = (double *)malloc((size_t)B * sizeof(double));
        r->out1 = (double *)malloc((size_t)B * tk * sizeof(double));
        r->out2 = (double *)calloc(kk, sizeof(double));
        r->iout0 = (int32_t *)malloc((size_t)B * T * sizeof(int32_t));
        r->out4 = (double *)malloc((size_t)B * sizeof(double));
        double *tm_parts = (double *)calloc((size_t)B * kk, sizeof(double));
        if (!r->out0 || !r->out1 || !r->out2 || !r->iout0 || !r->out4 ||
            !tm_parts) {
            free(tm_parts);
            return 0;
        }
        const float *emit = (const float *)st->o_in0.contents;
        const float *trans = (const float *)st->o_in1.contents;

        dispatch_apply((size_t)B, dq, ^(size_t bi) {
            uint32_t b = (uint32_t)bi;
            double *al = (double *)malloc(tk * sizeof(double));
            double *b0 = (double *)malloc(K * sizeof(double));
            double *b1 = (double *)malloc(K * sizeof(double));
            double *eb_v = (double *)malloc(K * sizeof(double));
            double *v0 = (double *)malloc(K * sizeof(double));
            double *v1 = (double *)malloc(K * sizeof(double));
            int32_t *bp = (int32_t *)malloc(tk * sizeof(int32_t));
            if (!al || !b0 || !b1 || !eb_v || !v0 || !v1 || !bp) {
                free(al);
                free(b0);
                free(b1);
                free(eb_v);
                free(v0);
                free(v1);
                free(bp);
                __atomic_store_n(&oom, 1, __ATOMIC_RELAXED);
                return;
            }
            const float *em = emit + (size_t)b * tk;
            double *nm = r->out1 + (size_t)b * tk;
            double *tm = tm_parts + (size_t)b * kk;
            int32_t *pb = r->iout0 + (size_t)b * T;

            for (uint32_t k = 0u; k < K; k++) {
                al[k] = (double)em[k];
                v0[k] = (double)em[k];
            }
            for (uint32_t t = 1u; t < T; t++) {
                const double *ap = al + (size_t)(t - 1u) * K;
                double *ac = al + (size_t)t * K;
                const float *et = em + (size_t)t * K;
                int32_t *bpt = bp + (size_t)t * K;
                for (uint32_t j = 0u; j < K; j++) {
                    double m = -INFINITY;
                    double vm = -INFINITY;
                    int32_t bi_s = 0;
                    for (uint32_t i = 0u; i < K; i++) {
                        double tv_s = (double)trans[(size_t)i * K + j];
                        double val = ap[i] + tv_s;
                        if (val > m) {
                            m = val;
                        }
                        double vv = v0[i] + tv_s;
                        if (vv > vm) {
                            vm = vv;
                            bi_s = (int32_t)i;
                        }
                    }
                    double s = 0.0;
                    for (uint32_t i = 0u; i < K; i++) {
                        s += exp(ap[i] + (double)trans[(size_t)i * K + j] - m);
                    }
                    ac[j] = (double)et[j] + m + log(s);
                    v1[j] = (double)et[j] + vm;
                    bpt[j] = bi_s;
                }
                memcpy(v0, v1, K * sizeof(double));
            }
            const double *alast = al + (size_t)(T - 1u) * K;
            double mz = alast[0];
            double bsc = v0[0];
            int32_t bk = 0;
            for (uint32_t k = 1u; k < K; k++) {
                if (alast[k] > mz) {
                    mz = alast[k];
                }
                if (v0[k] > bsc) {
                    bsc = v0[k];
                    bk = (int32_t)k;
                }
            }
            double sz = 0.0;
            for (uint32_t k = 0u; k < K; k++) {
                sz += exp(alast[k] - mz);
            }
            double lz = mz + log(sz);
            r->out0[b] = lz;
            r->out4[b] = bsc;
            pb[T - 1u] = bk;
            for (uint32_t tr = 1u; tr < T; tr++) {
                uint32_t t = T - tr;
                pb[t - 1u] = bp[(size_t)t * K + (uint32_t)pb[t]];
            }

            double *bc = b0, *bn = b1;
            memset(bc, 0, K * sizeof(double));
            for (uint32_t tr = 0u; tr < T; tr++) {
                uint32_t t = T - 1u - tr;
                const double *at = al + (size_t)t * K;
                double *nmt = nm + (size_t)t * K;
                for (uint32_t k = 0u; k < K; k++) {
                    nmt[k] = exp(at[k] + bc[k] - lz);
                }
                if (t == 0u) {
                    break;
                }
                const float *et = em + (size_t)t * K;
                const double *ap = al + (size_t)(t - 1u) * K;
                for (uint32_t j = 0u; j < K; j++) {
                    eb_v[j] = (double)et[j] + bc[j];
                }
                for (uint32_t i = 0u; i < K; i++) {
                    double m = -INFINITY;
                    for (uint32_t j = 0u; j < K; j++) {
                        double v = (double)trans[(size_t)i * K + j] + eb_v[j];
                        if (v > m) {
                            m = v;
                        }
                        tm[(size_t)i * K + j] += exp(ap[i] + v - lz);
                    }
                    double s = 0.0;
                    for (uint32_t j = 0u; j < K; j++) {
                        s += exp((double)trans[(size_t)i * K + j] + eb_v[j] - m);
                    }
                    bn[i] = m + log(s);
                }
                double *sw = bc;
                bc = bn;
                bn = sw;
            }
            free(al);
            free(b0);
            free(b1);
            free(eb_v);
            free(v0);
            free(v1);
            free(bp);
        });
        if (!oom) {
            for (uint32_t b = 0u; b < B; b++) {
                const double *tm = tm_parts + (size_t)b * kk;
                for (size_t q = 0u; q < kk; q++) {
                    r->out2[q] += tm[q];
                }
            }
        }
        free(tm_parts);
        return !oom;
    }

    if (st->which == SEQ_VS_BEAM_HETERO) {
        const uint32_t B = st->beam_desc.batch;
        const uint32_t T = st->beam_desc.max_time;
        const uint32_t V = st->beam_desc.vocab_size;
        const uint32_t blank = st->beam_desc.blank_id;
        const uint32_t W = st->beam_desc.beam_width;
        const uint32_t top_k = st->beam_desc.top_k;
        const uint32_t max_out = st->beam_desc.max_out_len;
        const uint32_t M = st->beam_m_nb;
        const size_t tv = (size_t)T * V;

        r->iout0 =
            (int32_t *)malloc((size_t)B * top_k * max_out * sizeof(int32_t));
        r->uout0 = (uint32_t *)malloc((size_t)B * top_k * sizeof(uint32_t));
        r->out0 = (double *)malloc((size_t)B * top_k * sizeof(double));
        if (!r->iout0 || !r->uout0 || !r->out0) {
            return 0;
        }
        const float *logits = (const float *)st->o_in0.contents;

        dispatch_apply((size_t)B, dq, ^(size_t bi) {
            uint32_t b = (uint32_t)bi;
            vs_beam_trie *trie = (vs_beam_trie *)malloc(
                ((size_t)T * W + 8u) * sizeof(vs_beam_trie));
            ref_beam_cand *cands = (ref_beam_cand *)malloc(
                ((size_t)W + (size_t)W * M + 4u) * sizeof(ref_beam_cand));
            double *top_v = (double *)malloc((size_t)M * sizeof(double));
            int32_t *top_i = (int32_t *)malloc((size_t)M * sizeof(int32_t));
            int32_t *ta = (int32_t *)malloc((size_t)(T + 4u) * sizeof(int32_t));
            int32_t *tb = (int32_t *)malloc((size_t)(T + 4u) * sizeof(int32_t));
            if (!trie || !cands || !top_v || !top_i || !ta || !tb) {
                free(trie);
                free(cands);
                free(top_v);
                free(top_i);
                free(ta);
                free(tb);
                __atomic_store_n(&oom, 1, __ATOMIC_RELAXED);
                return;
            }
            ref_beam_hyp beams[BM_SEQ_MAX_BEAM_WIDTH];
            ref_beam_hyp nb[BM_SEQ_MAX_BEAM_WIDTH];
            const float *lb = logits + (size_t)b * tv;
            uint32_t n_beams = 1u, trie_used = 0u;
            beams[0] = (ref_beam_hyp){0.0, -INFINITY, 0.0, 0u, -1, -1, 0ull};

            for (uint32_t t = 0u; t < T; t++) {
                const float *row = lb + (size_t)t * V;
                double mx = (double)row[0];
                for (uint32_t v = 1u; v < V; v++) {
                    double x = (double)row[v];
                    if (x > mx) {
                        mx = x;
                    }
                }
                double sm = 0.0;
                for (uint32_t v = 0u; v < V; v++) {
                    sm += exp((double)row[v] - mx);
                }
                double lse = mx + log(sm);
                double lpb = (double)row[blank] - lse;

                uint32_t cnt = 0u;
                for (uint32_t v = 0u; v < V; v++) {
                    if (v == blank) {
                        continue;
                    }
                    double rv = (double)row[v];
                    int32_t id = (int32_t)v;
                    if (cnt == M) {
                        if (rv < top_v[M - 1u] ||
                            (rv == top_v[M - 1u] && id >= top_i[M - 1u])) {
                            continue;
                        }
                    } else {
                        cnt++;
                    }
                    uint32_t pos = cnt - 1u;
                    while (pos > 0u &&
                           (rv > top_v[pos - 1u] ||
                            (rv == top_v[pos - 1u] && id < top_i[pos - 1u]))) {
                        top_v[pos] = top_v[pos - 1u];
                        top_i[pos] = top_i[pos - 1u];
                        pos--;
                    }
                    top_v[pos] = rv;
                    top_i[pos] = id;
                }
                for (uint32_t m = 0u; m < M; m++) {
                    top_v[m] -= lse;
                }

                uint32_t nc = n_beams;
                for (uint32_t k = 0u; k < n_beams; k++) {
                    cands[k] = (ref_beam_cand){
                        beams[k].score + lpb, -INFINITY, beams[k].score + lpb,
                        beams[k].len,         beams[k].last_tok,
                        beams[k].trie_idx,    -1,
                        beams[k].hash};
                }
                for (uint32_t k = 0u; k < n_beams; k++) {
                    const ref_beam_hyp *bk = &beams[k];
                    for (uint32_t m = 0u; m < M; m++) {
                        int32_t tok = top_i[m];
                        double lpv = top_v[m];
                        double pext;
                        if (bk->len > 0u && bk->last_tok == tok) {
                            if (bk->p_nb > -INFINITY) {
                                cands[k].p_nb = ref_logaddexp2(
                                    cands[k].p_nb, bk->p_nb + lpv);
                            }
                            pext = bk->p_b + lpv;
                        } else {
                            pext = bk->score + lpv;
                        }
                        if (pext == -INFINITY) {
                            continue;
                        }
                        uint32_t nl = bk->len + 1u;
                        uint64_t nh = vs_mix64(bk->hash ^ (uint64_t)(tok + 1));
                        int merged = 0;
                        for (uint32_t ma = 0u; ma < n_beams; ma++) {
                            if (beams[ma].len == nl &&
                                beams[ma].last_tok == tok &&
                                beams[ma].hash == nh) {
                                int32_t mp = beams[ma].trie_idx >= 0
                                                 ? trie[beams[ma].trie_idx].parent
                                                 : -1;
                                if (vs_trie_eq(trie, mp, bk->trie_idx)) {
                                    cands[ma].p_nb =
                                        ref_logaddexp2(cands[ma].p_nb, pext);
                                    merged = 1;
                                    break;
                                }
                            }
                        }
                        if (!merged) {
                            cands[nc++] = (ref_beam_cand){
                                -INFINITY, pext, pext, nl, tok, -1,
                                bk->trie_idx, nh};
                        }
                    }
                }
                for (uint32_t k = 0u; k < n_beams; k++) {
                    cands[k].score = ref_logaddexp2(cands[k].p_b, cands[k].p_nb);
                }
                uint32_t keep = nc < W ? nc : W;
                for (uint32_t s = 0u; s < keep; s++) {
                    uint32_t best = s;
                    for (uint32_t j = s + 1u; j < nc; j++) {
                        if (ref_cand_better(trie, &cands[j], &cands[best], ta,
                                            tb)) {
                            best = j;
                        }
                    }
                    if (best != s) {
                        ref_beam_cand sw = cands[s];
                        cands[s] = cands[best];
                        cands[best] = sw;
                    }
                    const ref_beam_cand *w = &cands[s];
                    int32_t tidx = w->trie_idx;
                    if (tidx < 0 && w->len > 0u) {
                        tidx = (int32_t)trie_used++;
                        trie[tidx].parent = w->parent_tid;
                        trie[tidx].tok = w->last_tok;
                    }
                    nb[s] = (ref_beam_hyp){w->p_b,    w->p_nb,    w->score,
                                           w->len,    w->last_tok, tidx,
                                           w->hash};
                }
                n_beams = keep;
                memcpy(beams, nb, n_beams * sizeof(ref_beam_hyp));
            }
            for (uint32_t k = 0u; k < top_k; k++) {
                int32_t *dst = r->iout0 + ((size_t)b * top_k + k) * max_out;
                if (k < n_beams) {
                    uint32_t fl = beams[k].len;
                    uint32_t pos = fl;
                    int32_t cur = beams[k].trie_idx;
                    while (cur >= 0 && pos > 0u) {
                        ta[--pos] = trie[cur].tok;
                        cur = trie[cur].parent;
                    }
                    uint32_t wl = fl < max_out ? fl : max_out;
                    for (uint32_t p = 0u; p < wl; p++) {
                        dst[p] = ta[p];
                    }
                    for (uint32_t p = wl; p < max_out; p++) {
                        dst[p] = -1;
                    }
                    r->uout0[(size_t)b * top_k + k] = wl;
                    r->out0[(size_t)b * top_k + k] = beams[k].score;
                } else {
                    for (uint32_t p = 0u; p < max_out; p++) {
                        dst[p] = -1;
                    }
                    r->uout0[(size_t)b * top_k + k] = 0u;
                    r->out0[(size_t)b * top_k + k] = -INFINITY;
                }
            }
            free(trie);
            free(cands);
            free(top_v);
            free(top_i);
            free(ta);
            free(tb);
        });
        return !oom;
    }
    return 0;
}

static int check_f32_arr(const float *got, const double *ref, size_t n,
                         double rel_tol, double abs_frac, double abs_floor,
                         double *rel_out, double *max_out)
{
    double e2 = 0.0, r2 = 0.0, mabs = 0.0, rmax = 0.0;
    size_t n_bad = 0u;
    for (size_t i = 0u; i < n; i++) {
        double g = (double)got[i];
        double rv = ref[i];
        if (!isfinite(g) || !isfinite(rv)) {
            if (!(isinf(g) && isinf(rv) && ((g < 0.0) == (rv < 0.0)))) {
                n_bad++;
            }
            continue;
        }
        double df = fabs(g - rv);
        if (df > mabs) {
            mabs = df;
        }
        double ar = fabs(rv);
        if (ar > rmax) {
            rmax = ar;
        }
        e2 += df * df;
        r2 += rv * rv;
    }
    double rel = sqrt(e2) / (sqrt(r2) > 1e-12 ? sqrt(r2) : 1e-12);
    double abs_tol = abs_frac * rmax;
    if (abs_tol < abs_floor) {
        abs_tol = abs_floor;
    }
    *rel_out = rel;
    *max_out = mabs;
    return (n_bad == 0u && rel <= rel_tol && mabs <= abs_tol) ? 1 : 0;
}

static void verify_seq_side(seq_vs_state *st, const seq_vs_ref *r, int side,
                            int corrupt, int *pass_out, char *msg,
                            size_t msg_sz)
{
    id<MTLBuffer> o0 = (side == VS_OURS) ? st->o_out0 : st->b_out0;
    id<MTLBuffer> o1 = (side == VS_OURS) ? st->o_out1 : st->b_out1;
    id<MTLBuffer> o2 = (side == VS_OURS) ? st->o_out2 : st->b_out2;
    id<MTLBuffer> o3 = (side == VS_OURS) ? st->o_out3 : st->b_out3;
    id<MTLBuffer> o4 = (side == VS_OURS) ? st->o_out4 : st->b_out4;

    if (st->which == SEQ_VS_CTC_GPU || st->which == SEQ_VS_CTC_HETERO) {
        float *loss = (float *)o0.contents;
        float *dlog = (float *)o1.contents;
        if (corrupt) {
            loss[0] = NAN;
        }
        const size_t n_loss = (size_t)st->ctc_desc.batch;
        const size_t n_dlog = (size_t)st->ctc_desc.batch *
                              st->ctc_desc.max_time * st->ctc_desc.vocab_size;
        double rl0 = 0.0, ma0 = 0.0, rl1 = 0.0, ma1 = 0.0;
        int ok0 = check_f32_arr(loss, r->out0, n_loss, 5e-5, 5e-4, 5e-3, &rl0,
                                &ma0);
        int ok1 = check_f32_arr(dlog, r->out1, n_dlog, 1.5e-3, 5e-3, 5e-3, &rl1,
                                &ma1);
        *pass_out = (ok0 && ok1) ? 1 : 0;
        snprintf(msg, msg_sz,
                 "loss rel=%.2e max=%.2e; dlog rel=%.2e max=%.2e", rl0, ma0,
                 rl1, ma1);
        return;
    }

    if (st->which == SEQ_VS_SDTW_GPU || st->which == SEQ_VS_SDTW_HETERO) {
        float *dist = (float *)o0.contents;
        float *dx = (float *)o1.contents;
        float *dy = (float *)o2.contents;
        if (corrupt) {
            dist[0] = NAN;
        }
        const size_t n0 = (size_t)st->sdtw_desc.batch;
        const size_t n1 = (size_t)st->sdtw_desc.batch * st->sdtw_desc.len_x *
                          st->sdtw_desc.dim;
        const size_t n2 = (size_t)st->sdtw_desc.batch * st->sdtw_desc.len_y *
                          st->sdtw_desc.dim;
        double r0 = 0.0, m0 = 0.0, r1 = 0.0, m1 = 0.0, r2 = 0.0, m2 = 0.0;
        int ok0 = check_f32_arr(dist, r->out0, n0, 1e-4, 5e-4, 1e-2, &r0, &m0);
        int ok1 = check_f32_arr(dx, r->out1, n1, 2.5e-4, 2e-3, 3e-3, &r1, &m1);
        int ok2 = check_f32_arr(dy, r->out2, n2, 2.5e-4, 2e-3, 3e-3, &r2, &m2);
        *pass_out = (ok0 && ok1 && ok2) ? 1 : 0;
        snprintf(msg, msg_sz,
                 "dist rel=%.2e; dX rel=%.2e max=%.2e; dY rel=%.2e", r0, r1, m1,
                 r2);
        return;
    }

    if (st->which == SEQ_VS_CRF_VIT_GPU) {
        float *lz = (float *)o0.contents;
        float *nm = (float *)o1.contents;
        float *tm = (float *)o2.contents;
        int32_t *pt = (int32_t *)o3.contents;
        float *bs = (float *)o4.contents;
        if (corrupt) {
            lz[0] = NAN;
            pt[0] ^= 1;
        }
        const uint32_t B = st->crf_desc.batch;
        const uint32_t T = st->crf_desc.max_time;
        const uint32_t K = st->crf_desc.num_states;
        const size_t nB = (size_t)B;
        const size_t nBTK = nB * T * K;
        const size_t nKK = (size_t)K * K;
        double rl0 = 0.0, ma0 = 0.0, rl1 = 0.0, ma1 = 0.0, rl2 = 0.0, ma2 = 0.0,
               rl4 = 0.0, ma4 = 0.0;
        int ok0 = check_f32_arr(lz, r->out0, nB, 1e-4, 5e-4, 5e-3, &rl0, &ma0);
        int ok1 =
            check_f32_arr(nm, r->out1, nBTK, 1.5e-3, 5e-3, 5e-3, &rl1, &ma1);
        int ok2 = check_f32_arr(tm, r->out2, nKK, 1.5e-3, 5e-3, 5e-2, &rl2, &ma2);
        int ok4 = check_f32_arr(bs, r->out4, nB, 1e-4, 5e-4, 5e-3, &rl4, &ma4);
        const float *em = (const float *)st->o_in0.contents;
        const float *tr = (const float *)st->o_in1.contents;
        size_t bad_path = 0u;
        double max_pgap = 0.0;
        for (uint32_t b = 0u; b < B; b++) {
            const int32_t *pb = pt + (size_t)b * T;
            const float *eb = em + (size_t)b * T * K;
            int valid_b = 1;
            double psc = 0.0;
            for (uint32_t t = 0u; t < T; t++) {
                int32_t s = pb[t];
                if (s < 0 || (uint32_t)s >= K) {
                    valid_b = 0;
                    break;
                }
                psc += (double)eb[(size_t)t * K + (uint32_t)s];
                if (t > 0u) {
                    int32_t prev = pb[t - 1u];
                    psc += (double)tr[(size_t)(uint32_t)prev * K + (uint32_t)s];
                }
            }
            double gap = valid_b ? fabs(psc - r->out4[b]) : INFINITY;
            if (gap > max_pgap) {
                max_pgap = gap;
            }
            double allow = 1e-4 * fmax(1.0, fabs(r->out4[b]));
            if (!valid_b || !(gap <= allow && gap <= 2e-2)) {
                bad_path++;
            }
        }
        *pass_out = (ok0 && ok1 && ok2 && ok4 && bad_path == 0u) ? 1 : 0;
        snprintf(msg, msg_sz,
                 "lz=%.2e nm=%.2e tm=%.2e vit=%.2e pgap=%.2e bad=%zu", rl0, rl1,
                 rl2, rl4, max_pgap, bad_path);
        return;
    }

    if (st->which == SEQ_VS_BEAM_HETERO) {
        int32_t *tok = (int32_t *)o0.contents;
        uint32_t *len = (uint32_t *)o1.contents;
        float *sc = (float *)o2.contents;
        if (corrupt) {
            sc[0] = NAN;
            tok[0] ^= 0x1234;
        }
        const size_t nBK = (size_t)st->beam_desc.batch * st->beam_desc.top_k;
        const size_t nTok = nBK * st->beam_desc.max_out_len;
        size_t lmis = 0u, tmis = 0u;
        for (size_t i = 0u; i < nBK; i++) {
            if (len[i] != r->uout0[i]) {
                lmis++;
            }
        }
        for (size_t i = 0u; i < nTok; i++) {
            if (tok[i] != r->iout0[i]) {
                tmis++;
            }
        }
        double rls = 0.0, mas = 0.0;
        int oks = check_f32_arr(sc, r->out0, nBK, 1e-4, 5e-4, 5e-3, &rls, &mas);
        *pass_out = (oks && lmis == 0u && tmis == 0u) ? 1 : 0;
        snprintf(msg, msg_sz,
                 "sc rel=%.2e max=%.2e len_mis=%zu tok_mis=%zu", rls, mas, lmis,
                 tmis);
        return;
    }
    *pass_out = 0;
    snprintf(msg, msg_sz, "unknown seq case");
}

static void zero_seq_outputs(seq_vs_state *st, int which_side)
{
    id<MTLBuffer> bufs[5];
    if (which_side == VS_OURS) {
        bufs[0] = st->o_out0;
        bufs[1] = st->o_out1;
        bufs[2] = st->o_out2;
        bufs[3] = st->o_out3;
        bufs[4] = st->o_out4;
    } else {
        bufs[0] = st->b_out0;
        bufs[1] = st->b_out1;
        bufs[2] = st->b_out2;
        bufs[3] = st->b_out3;
        bufs[4] = st->b_out4;
    }
    for (int i = 0; i < 5; i++) {
        if (bufs[i] != nil) {
            memset(bufs[i].contents, 0, bufs[i].length);
        }
    }
}

// ---------------------------------------------------------------------------
// Public Entry: vs_seq_prepare
// ---------------------------------------------------------------------------

bm_status vs_seq_prepare(const vs_request *request, vs_pair *pair,
                         char *message, size_t message_size)
{
    memset(pair, 0, sizeof *pair);
    seq_vs_case which;
    int is_hetero = 0;
    int need_dims = 4;

    if (strcmp(request->name, "gpu.seq.ctc.f32") == 0) {
        which = SEQ_VS_CTC_GPU;
    } else if (strcmp(request->name, "seq.hetero.ctc.f32") == 0) {
        which = SEQ_VS_CTC_HETERO;
        is_hetero = 1;
    } else if (strcmp(request->name, "gpu.seq.soft_dtw.f32") == 0) {
        which = SEQ_VS_SDTW_GPU;
    } else if (strcmp(request->name, "seq.hetero.soft_dtw.f32") == 0) {
        which = SEQ_VS_SDTW_HETERO;
        is_hetero = 1;
    } else if (strcmp(request->name, "gpu.seq.crf_viterbi.f32") == 0) {
        which = SEQ_VS_CRF_VIT_GPU;
        need_dims = 3;
    } else if (strcmp(request->name, "seq.hetero.ctc_beam.f32") == 0) {
        which = SEQ_VS_BEAM_HETERO;
        is_hetero = 1;
    } else {
        snprintf(message, message_size, "unknown seq vs case '%s'",
                 request->name);
        return BM_ERR_ARG;
    }

    if (request->dim_count != need_dims) {
        snprintf(message, message_size, "%s wants %d dimensions, got %d",
                 request->name, need_dims, request->dim_count);
        return BM_ERR_ARG;
    }
    for (int i = 0; i < need_dims; i++) {
        if (request->dims[i] == 0u || request->dims[i] > 65536u) {
            snprintf(message, message_size, "%s dimension %d out of range",
                     request->name, i);
            return BM_ERR_ARG;
        }
    }

    bm_status rc = open_seq_vs_metal(message, message_size);
    if (rc != BM_OK) {
        return rc;
    }

    seq_vs_state *st = (seq_vs_state *)calloc(1u, sizeof *st);
    if (st == NULL) {
        snprintf(message, message_size, "%s: state allocation failed",
                 request->name);
        return BM_ERR_MEMORY;
    }
    st->which = which;
    st->is_hetero = is_hetero;
    st->d0 = (uint32_t)request->dims[0];
    st->d1 = (uint32_t)request->dims[1];
    st->d2 = (uint32_t)request->dims[2];
    st->d3 = need_dims == 4 ? (uint32_t)request->dims[3] : 0u;

    seq_vs_ref ref;
    memset(&ref, 0, sizeof ref);

    @autoreleasepool {
        rc = bm_gpu_seq_create((__bridge void *)g_seq_vs_dev,
                               (__bridge void *)g_seq_vs_queue,
                               is_hetero ? BM_SEQ_HETERO : BM_SEQ_GPU, &st->eng,
                               message, message_size);
        if (rc != BM_OK) {
            seq_vs_release(st);
            return rc;
        }

        double ideal_bytes = 0.0;
        double ideal_flops = 0.0;
        NSMutableArray<BMVsSeqCand *> *cands = [NSMutableArray new];
        uint64_t rng = 0x5117BEEFCAFE1234ull ^ ((uint64_t)which << 32) ^
                       ((uint64_t)st->d0 << 16) ^ st->d1 ^
                       ((uint64_t)st->d2 << 8) ^ st->d3;

        if (which == SEQ_VS_CTC_GPU || which == SEQ_VS_CTC_HETERO) {
            const uint32_t B = st->d0, T = st->d1, L = st->d2, V = st->d3;
            if (V < 3u || L > T || T < 2u) {
                snprintf(message, message_size,
                         "%s requires V >= 3, T >= 2, L <= T", request->name);
                seq_vs_release(st);
                return BM_ERR_ARG;
            }
            const uint32_t S = 2u * L + 1u;
            size_t btv = 0u, log_bytes = 0u, tgt_bytes = 0u, scratch_one = 0u;
            if (mul_sz_ovf(B, T, &btv) || mul_sz_ovf(btv, V, &btv) ||
                mul_sz_ovf(btv, sizeof(float), &log_bytes) ||
                mul_sz_ovf((size_t)B * L, sizeof(int32_t), &tgt_bytes)) {
                snprintf(message, message_size, "%s size overflow",
                         request->name);
                seq_vs_release(st);
                return BM_ERR_ARG;
            }
            scratch_one = ((size_t)T * (L + 1u) + (size_t)T * S + 2u * S + V) *
                          sizeof(float);
            size_t est_mem =
                4u * log_bytes + 2u * btv * sizeof(double) +
                (size_t)SEQ_VS_GCD_PARTS * scratch_one;
            if (est_mem > SEQ_VS_MAX_MEM_BYTES) {
                snprintf(message, message_size,
                         "%s working set %.2f GiB exceeds 4 GiB safety cap",
                         request->name, (double)est_mem / (double)(1u << 30));
                seq_vs_release(st);
                return BM_ERR_ARG;
            }

            st->ctc_desc = (bm_seq_ctc_desc){
                .batch = B,
                .max_time = T,
                .vocab_size = V,
                .max_target_len = L,
                .blank_id = 0u,
                .input_is_log_probs = 0u,
                .zero_infinity = 1u,
            };
            rc = bm_seq_ctc_desc_check(&st->ctc_desc);
            if (rc != BM_OK) {
                snprintf(message, message_size, "%s invalid CTC descriptor",
                         request->name);
                seq_vs_release(st);
                return rc;
            }

            st->o_in0 = new_shared_buf(log_bytes);
            st->o_in1 = new_shared_buf((size_t)B * sizeof(uint32_t));
            st->o_in2 = new_shared_buf(tgt_bytes);
            st->o_in3 = new_shared_buf((size_t)B * sizeof(uint32_t));
            st->o_out0 = new_shared_buf((size_t)B * sizeof(float));
            st->o_out1 = new_shared_buf(log_bytes);

            st->b_in0 = new_shared_buf(log_bytes);
            st->b_in1 = new_shared_buf((size_t)B * sizeof(uint32_t));
            st->b_in2 = new_shared_buf(tgt_bytes);
            st->b_in3 = new_shared_buf((size_t)B * sizeof(uint32_t));
            st->b_out0 = new_shared_buf((size_t)B * sizeof(float));
            st->b_out1 = new_shared_buf(log_bytes);

            st->mps_c0 = new_shared_buf((size_t)B * S * sizeof(int32_t));
            st->mps_c1 = new_shared_buf((size_t)B * S * sizeof(float));
            st->mps_c2 = new_shared_buf((size_t)B * S * sizeof(float));

            if (!st->o_in0 || !st->o_in1 || !st->o_in2 || !st->o_in3 ||
                !st->o_out0 || !st->o_out1 || !st->b_in0 || !st->b_in1 ||
                !st->b_in2 || !st->b_in3 || !st->b_out0 || !st->b_out1 ||
                !st->mps_c0 || !st->mps_c1 || !st->mps_c2) {
                snprintf(message, message_size, "%s Metal buffer OOM",
                         request->name);
                seq_vs_release(st);
                return BM_ERR_MEMORY;
            }
            for (uint32_t p = 0u; p < SEQ_VS_GCD_PARTS; p++) {
                st->base_scratch[p] = malloc(scratch_one);
                if (!st->base_scratch[p]) {
                    snprintf(message, message_size, "%s baseline scratch OOM",
                             request->name);
                    seq_vs_release(st);
                    return BM_ERR_MEMORY;
                }
            }

            float *lp = (float *)st->o_in0.contents;
            uint32_t *il = (uint32_t *)st->o_in1.contents;
            int32_t *tg = (int32_t *)st->o_in2.contents;
            uint32_t *tl = (uint32_t *)st->o_in3.contents;
            int32_t *ext = (int32_t *)st->mps_c0.contents;
            float *fsk = (float *)st->mps_c1.contents;
            float *bsk = (float *)st->mps_c2.contents;

            for (size_t i = 0u; i < btv; i++) {
                lp[i] = rand_f32(&rng, -2.0f, 2.0f);
            }
            for (uint32_t b = 0u; b < B; b++) {
                il[b] = T;
                tl[b] = L;
                uint32_t max_rep = T > L ? (T - L) : 0u;
                uint32_t reps = 0u;
                int32_t prev_t = -1;
                for (uint32_t l = 0u; l < L; l++) {
                    int32_t tok = 1 + (int32_t)(splitmix64(&rng) % (V - 1u));
                    if (tok == prev_t) {
                        if (reps >= max_rep) {
                            tok = (tok + 1 < (int32_t)V) ? (tok + 1) : 1;
                        } else {
                            reps++;
                        }
                    }
                    tg[(size_t)b * L + l] = tok;
                    prev_t = tok;
                }
                int32_t *eb = ext + (size_t)b * S;
                float *fb = fsk + (size_t)b * S;
                float *bb = bsk + (size_t)b * S;
                for (uint32_t s = 0u; s < S; s++) {
                    eb[s] = (s & 1u) ? tg[(size_t)b * L + (s >> 1)] : 0;
                    fb[s] = 0.0f;
                    bb[s] = 0.0f;
                }
                for (uint32_t s = 0u; s < S; s++) {
                    if (s >= 2u && (s & 1u) && eb[s] != eb[s - 2u]) {
                        fb[s] = 1.0f;
                    }
                    if (s + 2u < S && (s & 1u) && eb[s + 2u] != eb[s]) {
                        bb[s] = 1.0f;
                    }
                }
            }
            memcpy(st->b_in0.contents, st->o_in0.contents, log_bytes);
            memcpy(st->b_in1.contents, st->o_in1.contents,
                   (size_t)B * sizeof(uint32_t));
            memcpy(st->b_in2.contents, st->o_in2.contents, tgt_bytes);
            memcpy(st->b_in3.contents, st->o_in3.contents,
                   (size_t)B * sizeof(uint32_t));

            ideal_bytes =
                2.0 * (double)log_bytes + (double)tgt_bytes + (double)B * 4.0;
            // Ideal ops: softmax (4*B*T*V) + fwd/bwd trellis (16*B*T*S).
            ideal_flops =
                4.0 * (double)btv + 16.0 * (double)B * (double)T * (double)S;

            BMVsSeqCand *ca = [BMVsSeqCand new];
            ca.name = @"accel.gcd";
            ca.kind = SEQ_CAND_ACCEL_GCD;
            [cands addObject:ca];
            BMVsSeqCand *cg = [BMVsSeqCand new];
            cg.name = @"gcd.10c";
            cg.kind = SEQ_CAND_GCD_10C;
            [cands addObject:cg];
            BMVsSeqCand *c1 = [BMVsSeqCand new];
            c1.name = @"cpu.1t";
            c1.kind = SEQ_CAND_CPU_1T;
            [cands addObject:c1];
            build_ctc_mpsg_cands(st, cands);
        } else if (which == SEQ_VS_SDTW_GPU || which == SEQ_VS_SDTW_HETERO) {
            const uint32_t B = st->d0, N = st->d1, M = st->d2, D = st->d3;
            size_t bnd = 0u, bmd = 0u, x_bytes = 0u, y_bytes = 0u;
            if (mul_sz_ovf(B, N, &bnd) || mul_sz_ovf(bnd, D, &bnd) ||
                mul_sz_ovf(bnd, sizeof(float), &x_bytes) ||
                mul_sz_ovf(B, M, &bmd) || mul_sz_ovf(bmd, D, &bmd) ||
                mul_sz_ovf(bmd, sizeof(float), &y_bytes)) {
                snprintf(message, message_size, "%s size overflow",
                         request->name);
                seq_vs_release(st);
                return BM_ERR_ARG;
            }
            const size_t W = (size_t)M + 2u;
            size_t nm = 0u, scratch_one = 0u;
            if (mul_sz_ovf(N + 2u, W, &nm)) {
                snprintf(message, message_size, "%s DP grid overflow",
                         request->name);
                seq_vs_release(st);
                return BM_ERR_ARG;
            }
            scratch_one = ((size_t)N * M + 2u * nm + 2u * N + 2u * M) *
                          sizeof(float);
            size_t est_mem =
                4u * (x_bytes + y_bytes) +
                (size_t)SEQ_VS_GCD_PARTS * scratch_one;
            if (est_mem > SEQ_VS_MAX_MEM_BYTES) {
                snprintf(message, message_size,
                         "%s working set %.2f GiB exceeds 4 GiB safety cap",
                         request->name, (double)est_mem / (double)(1u << 30));
                seq_vs_release(st);
                return BM_ERR_ARG;
            }

            st->sdtw_desc = (bm_seq_soft_dtw_desc){
                .batch = B,
                .len_x = N,
                .len_y = M,
                .dim = D,
                .gamma = 1.0f,
            };
            rc = bm_seq_soft_dtw_desc_check(&st->sdtw_desc);
            if (rc != BM_OK) {
                snprintf(message, message_size,
                         "%s invalid Soft-DTW descriptor", request->name);
                seq_vs_release(st);
                return rc;
            }

            st->o_in0 = new_shared_buf(x_bytes);
            st->o_in1 = new_shared_buf(y_bytes);
            st->o_out0 = new_shared_buf((size_t)B * sizeof(float));
            st->o_out1 = new_shared_buf(x_bytes);
            st->o_out2 = new_shared_buf(y_bytes);

            st->b_in0 = new_shared_buf(x_bytes);
            st->b_in1 = new_shared_buf(y_bytes);
            st->b_out0 = new_shared_buf((size_t)B * sizeof(float));
            st->b_out1 = new_shared_buf(x_bytes);
            st->b_out2 = new_shared_buf(y_bytes);

            if (!st->o_in0 || !st->o_in1 || !st->o_out0 || !st->o_out1 ||
                !st->o_out2 || !st->b_in0 || !st->b_in1 || !st->b_out0 ||
                !st->b_out1 || !st->b_out2) {
                snprintf(message, message_size, "%s Metal buffer OOM",
                         request->name);
                seq_vs_release(st);
                return BM_ERR_MEMORY;
            }
            for (uint32_t p = 0u; p < SEQ_VS_GCD_PARTS; p++) {
                st->base_scratch[p] = malloc(scratch_one);
                if (!st->base_scratch[p]) {
                    snprintf(message, message_size, "%s baseline scratch OOM",
                             request->name);
                    seq_vs_release(st);
                    return BM_ERR_MEMORY;
                }
            }

            float *xp = (float *)st->o_in0.contents;
            float *yp = (float *)st->o_in1.contents;
            const float sc = 1.0f / sqrtf((float)D);
            for (size_t i = 0u; i < bnd; i++) {
                xp[i] = rand_f32(&rng, -sc, sc);
            }
            for (size_t i = 0u; i < bmd; i++) {
                yp[i] = rand_f32(&rng, -sc, sc);
            }
            memcpy(st->b_in0.contents, st->o_in0.contents, x_bytes);
            memcpy(st->b_in1.contents, st->o_in1.contents, y_bytes);

            ideal_bytes =
                2.0 * (double)(x_bytes + y_bytes) + (double)B * 4.0;
            // Cost + fwd DP + bwd DP + dX/dY matmuls:
            // 2*B*N*M*D (cost) + 24*B*N*M (DP) + 4*B*N*M*D (dX, dY).
            ideal_flops = (double)B * (double)N * (double)M *
                          (6.0 * (double)D + 24.0);

            BMVsSeqCand *ca = [BMVsSeqCand new];
            ca.name = @"accel.gcd";
            ca.kind = SEQ_CAND_ACCEL_GCD;
            [cands addObject:ca];
            BMVsSeqCand *cg = [BMVsSeqCand new];
            cg.name = @"gcd.10c";
            cg.kind = SEQ_CAND_GCD_10C;
            [cands addObject:cg];
            BMVsSeqCand *c1 = [BMVsSeqCand new];
            c1.name = @"cpu.1t";
            c1.kind = SEQ_CAND_CPU_1T;
            [cands addObject:c1];
            build_sdtw_mpsg_cands(st, cands);
        } else if (which == SEQ_VS_CRF_VIT_GPU) {
            const uint32_t B = st->d0, T = st->d1, K = st->d2;
            if (T < 2u || K < 2u) {
                snprintf(message, message_size,
                         "%s requires T >= 2 and K >= 2", request->name);
                seq_vs_release(st);
                return BM_ERR_ARG;
            }
            size_t btk = 0u, em_bytes = 0u, tr_bytes = 0u, path_bytes = 0u;
            if (mul_sz_ovf(B, T, &btk) || mul_sz_ovf(btk, K, &btk) ||
                mul_sz_ovf(btk, sizeof(float), &em_bytes) ||
                mul_sz_ovf((size_t)K * K, sizeof(float), &tr_bytes) ||
                mul_sz_ovf((size_t)B * T, sizeof(int32_t), &path_bytes)) {
                snprintf(message, message_size, "%s size overflow",
                         request->name);
                seq_vs_release(st);
                return BM_ERR_ARG;
            }
            size_t scratch_one =
                (2u * (size_t)T * K + 5u * K + (size_t)K * K) * sizeof(float);
            size_t est_mem =
                4u * em_bytes + 4u * tr_bytes + 2u * path_bytes +
                (size_t)SEQ_VS_GCD_PARTS * scratch_one;
            if (est_mem > SEQ_VS_MAX_MEM_BYTES) {
                snprintf(message, message_size,
                         "%s working set %.2f GiB exceeds 4 GiB safety cap",
                         request->name, (double)est_mem / (double)(1u << 30));
                seq_vs_release(st);
                return BM_ERR_ARG;
            }

            st->crf_desc = (bm_seq_crf_desc){
                .batch = B,
                .max_time = T,
                .num_states = K,
            };
            rc = bm_seq_crf_desc_check(&st->crf_desc);
            if (rc != BM_OK) {
                snprintf(message, message_size, "%s invalid CRF descriptor",
                         request->name);
                seq_vs_release(st);
                return rc;
            }

            st->o_in0 = new_shared_buf(em_bytes);
            st->o_in1 = new_shared_buf(tr_bytes);
            st->o_out0 = new_shared_buf((size_t)B * sizeof(float));
            st->o_out1 = new_shared_buf(em_bytes);
            st->o_out2 = new_shared_buf(tr_bytes);
            st->o_out3 = new_shared_buf(path_bytes);
            st->o_out4 = new_shared_buf((size_t)B * sizeof(float));

            st->b_in0 = new_shared_buf(em_bytes);
            st->b_in1 = new_shared_buf(tr_bytes);
            st->b_out0 = new_shared_buf((size_t)B * sizeof(float));
            st->b_out1 = new_shared_buf(em_bytes);
            st->b_out2 = new_shared_buf(tr_bytes);
            st->b_out3 = new_shared_buf(path_bytes);
            st->b_out4 = new_shared_buf((size_t)B * sizeof(float));

            st->base_crf_prep =
                (float *)malloc((2u * K + 3u * (size_t)K * K) * sizeof(float));
            if (!st->o_in0 || !st->o_in1 || !st->o_out0 || !st->o_out1 ||
                !st->o_out2 || !st->o_out3 || !st->o_out4 || !st->b_in0 ||
                !st->b_in1 || !st->b_out0 || !st->b_out1 || !st->b_out2 ||
                !st->b_out3 || !st->b_out4 || !st->base_crf_prep) {
                snprintf(message, message_size, "%s buffer OOM", request->name);
                seq_vs_release(st);
                return BM_ERR_MEMORY;
            }
            for (uint32_t p = 0u; p < SEQ_VS_GCD_PARTS; p++) {
                st->base_scratch[p] = malloc(scratch_one);
                if (!st->base_scratch[p]) {
                    snprintf(message, message_size, "%s baseline scratch OOM",
                             request->name);
                    seq_vs_release(st);
                    return BM_ERR_MEMORY;
                }
            }

            float *ep = (float *)st->o_in0.contents;
            float *tp = (float *)st->o_in1.contents;
            for (size_t i = 0u; i < btk; i++) {
                ep[i] = rand_f32(&rng, -1.5f, 1.5f);
            }
            for (size_t i = 0u; i < (size_t)K * K; i++) {
                tp[i] = rand_f32(&rng, -0.75f, 0.75f);
            }
            memcpy(st->b_in0.contents, st->o_in0.contents, em_bytes);
            memcpy(st->b_in1.contents, st->o_in1.contents, tr_bytes);

            ideal_bytes = 2.0 * (double)em_bytes + 2.0 * (double)tr_bytes +
                          (double)path_bytes + 2.0 * (double)B * 4.0;
            // CRF fwd + bwd + trans_marg + Viterbi: ~10 * B * T * K^2 ops.
            ideal_flops =
                10.0 * (double)B * (double)T * (double)K * (double)K;

            BMVsSeqCand *ca = [BMVsSeqCand new];
            ca.name = @"accel.gcd";
            ca.kind = SEQ_CAND_ACCEL_GCD;
            [cands addObject:ca];
            BMVsSeqCand *cg = [BMVsSeqCand new];
            cg.name = @"gcd.10c";
            cg.kind = SEQ_CAND_GCD_10C;
            [cands addObject:cg];
            BMVsSeqCand *c1 = [BMVsSeqCand new];
            c1.name = @"cpu.1t";
            c1.kind = SEQ_CAND_CPU_1T;
            [cands addObject:c1];
            build_crf_vit_mpsg_cands(st, cands);
        } else if (which == SEQ_VS_BEAM_HETERO) {
            const uint32_t B = st->d0, T = st->d1, V = st->d2, W = st->d3;
            if (V < 4u || W == 0u || W > BM_SEQ_MAX_BEAM_WIDTH) {
                snprintf(message, message_size,
                         "%s requires V >= 4 and 1 <= beam_width <= %u",
                         request->name, BM_SEQ_MAX_BEAM_WIDTH);
                seq_vs_release(st);
                return BM_ERR_ARG;
            }
            const uint32_t top_k = 1u;
            const uint32_t max_out = T;
            uint32_t eff_m = W * 2u > 16u ? W * 2u : 16u;
            if (eff_m > V) {
                eff_m = V;
            }
            uint32_t M_nb = (V - 1u) < eff_m ? (V - 1u) : eff_m;
            st->beam_m_nb = M_nb;

            size_t btv = 0u, log_bytes = 0u, tok_bytes = 0u;
            if (mul_sz_ovf(B, T, &btv) || mul_sz_ovf(btv, V, &btv) ||
                mul_sz_ovf(btv, sizeof(float), &log_bytes) ||
                mul_sz_ovf((size_t)B * top_k * max_out, sizeof(int32_t),
                           &tok_bytes)) {
                snprintf(message, message_size, "%s size overflow",
                         request->name);
                seq_vs_release(st);
                return BM_ERR_ARG;
            }
            size_t sc_one =
                ((((size_t)T * W + 8u) * sizeof(vs_beam_trie) + 63u) & ~63u) +
                ((((size_t)W + (size_t)W * M_nb + 4u) * sizeof(vs_beam_cand) +
                  63u) &
                 ~63u) +
                (((size_t)V * sizeof(float) + 63u) & ~63u) +
                (((size_t)M_nb * sizeof(float) + 63u) & ~63u) +
                (((size_t)M_nb * sizeof(int32_t) + 63u) & ~63u) +
                (2u * (size_t)(T + 4u) * sizeof(int32_t) + 64u);
            size_t est_mem =
                2u * log_bytes + 2u * tok_bytes +
                (size_t)SEQ_VS_GCD_PARTS * sc_one;
            if (est_mem > SEQ_VS_MAX_MEM_BYTES) {
                snprintf(message, message_size,
                         "%s working set %.2f GiB exceeds 4 GiB safety cap",
                         request->name, (double)est_mem / (double)(1u << 30));
                seq_vs_release(st);
                return BM_ERR_ARG;
            }

            st->beam_desc = (bm_seq_ctc_beam_desc){
                .batch = B,
                .max_time = T,
                .vocab_size = V,
                .blank_id = 0u,
                .beam_width = W,
                .top_k = top_k,
                .max_out_len = max_out,
                .input_is_log_probs = 0u,
                .prune_top_m = 0u,
            };
            rc = bm_seq_ctc_beam_desc_check(&st->beam_desc);
            if (rc != BM_OK) {
                snprintf(message, message_size,
                         "%s invalid CTC beam descriptor", request->name);
                seq_vs_release(st);
                return rc;
            }

            st->o_in0 = new_shared_buf(log_bytes);
            st->o_in1 = new_shared_buf((size_t)B * sizeof(uint32_t));
            st->o_out0 = new_shared_buf(tok_bytes);
            st->o_out1 = new_shared_buf((size_t)B * top_k * sizeof(uint32_t));
            st->o_out2 = new_shared_buf((size_t)B * top_k * sizeof(float));

            st->b_in0 = new_shared_buf(log_bytes);
            st->b_in1 = new_shared_buf((size_t)B * sizeof(uint32_t));
            st->b_out0 = new_shared_buf(tok_bytes);
            st->b_out1 = new_shared_buf((size_t)B * top_k * sizeof(uint32_t));
            st->b_out2 = new_shared_buf((size_t)B * top_k * sizeof(float));

            if (!st->o_in0 || !st->o_in1 || !st->o_out0 || !st->o_out1 ||
                !st->o_out2 || !st->b_in0 || !st->b_in1 || !st->b_out0 ||
                !st->b_out1 || !st->b_out2) {
                snprintf(message, message_size, "%s Metal buffer OOM",
                         request->name);
                seq_vs_release(st);
                return BM_ERR_MEMORY;
            }
            for (uint32_t p = 0u; p < SEQ_VS_GCD_PARTS; p++) {
                st->base_scratch[p] = malloc(sc_one);
                if (!st->base_scratch[p]) {
                    snprintf(message, message_size, "%s baseline scratch OOM",
                             request->name);
                    seq_vs_release(st);
                    return BM_ERR_MEMORY;
                }
            }

            // Realistic peaked ASR acoustic logits: low background + 2-3 clear
            // emissions per frame so top-M pruning and beam ranks are well
            // conditioned across float32 and double.
            float *lp = (float *)st->o_in0.contents;
            uint32_t *il = (uint32_t *)st->o_in1.contents;
            for (uint32_t b = 0u; b < B; b++) {
                il[b] = T;
                uint32_t cur_tok = 1u + (uint32_t)(splitmix64(&rng) % (V - 1u));
                for (uint32_t t = 0u; t < T; t++) {
                    float *row = lp + ((size_t)b * T + t) * V;
                    for (uint32_t v = 0u; v < V; v++) {
                        row[v] = rand_f32(&rng, -4.0f, -1.5f);
                    }
                    if ((t % 3u) == 0u) {
                        row[0] = rand_f32(&rng, 2.5f, 4.0f);
                        cur_tok = 1u + (uint32_t)(splitmix64(&rng) % (V - 1u));
                        row[cur_tok] = rand_f32(&rng, 0.5f, 1.5f);
                    } else {
                        row[0] = rand_f32(&rng, 0.5f, 1.8f);
                        row[cur_tok] = rand_f32(&rng, 2.8f, 4.5f);
                        uint32_t alt =
                            1u + (uint32_t)((cur_tok + 7u) % (V - 1u));
                        row[alt] = rand_f32(&rng, 1.0f, 2.2f);
                    }
                }
            }
            memcpy(st->b_in0.contents, st->o_in0.contents, log_bytes);
            memcpy(st->b_in1.contents, st->o_in1.contents,
                   (size_t)B * sizeof(uint32_t));

            ideal_bytes = (double)log_bytes + (double)tok_bytes +
                          2.0 * (double)B * (double)top_k * 4.0;
            ideal_flops = 4.0 * (double)btv +
                          8.0 * (double)B * (double)T * (double)W * (double)M_nb;

            BMVsSeqCand *ca = [BMVsSeqCand new];
            ca.name = @"accel.gcd";
            ca.kind = SEQ_CAND_ACCEL_GCD;
            [cands addObject:ca];
            BMVsSeqCand *cg = [BMVsSeqCand new];
            cg.name = @"gcd.10c";
            cg.kind = SEQ_CAND_GCD_10C;
            [cands addObject:cg];
            BMVsSeqCand *c1 = [BMVsSeqCand new];
            c1.name = @"cpu.1t";
            c1.kind = SEQ_CAND_CPU_1T;
            [cands addObject:c1];
        }

        // Build independent pure-double reference for 100% element checking.
        if (!build_seq_ref(st, &ref)) {
            seq_ref_free(&ref);
            snprintf(message, message_size, "%s: reference OOM", request->name);
            seq_vs_release(st);
            return BM_ERR_MEMORY;
        }

        // Trial every baseline candidate; keep fastest verified one.
        NSMutableArray<NSString *> *trial_names = [NSMutableArray new];
        double trial_walls[32];
        double trial_shown[32];
        int trial_cnt = 0;
        BMVsSeqCand *winner = nil;
        NSString *chosen_name = nil;
        int chosen_idx = -1;
        double best_shown = INFINITY, best_wall = INFINITY;

        char last_vmsg[160] = "none";
        for (BMVsSeqCand *cand in cands) {
            zero_seq_outputs(st, VS_BASE);
            double med_ns = INFINITY;
            if (trial_cand(st, cand, 0, &med_ns) != BM_OK) {
                continue;
            }
            int ok = 0;
            char vmsg[160] = {0};
            verify_seq_side(st, &ref, VS_BASE, 0, &ok, vmsg, sizeof vmsg);
            if (!ok) {
                snprintf(last_vmsg, sizeof last_vmsg, "%s: %s",
                         cand.name.UTF8String, vmsg);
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
            seq_ref_free(&ref);
            snprintf(message, message_size,
                     "%s: no baseline candidate passed verification (%s)",
                     request->name, last_vmsg);
            seq_vs_release(st);
            return BM_ERR_METAL;
        }

        // Symmetric MTLSharedEvent spin-wait trial on winning MPSGraph base.
        if (winner.kind == SEQ_CAND_MPSGRAPH) {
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
                seq_ref_free(&ref);
                snprintf(message, message_size, "%s: ours warmup failed (%s)",
                         request->name, bm_status_str(rc));
                seq_vs_release(st);
                return rc;
            }
        }

        // Clean final verification run on BOTH sides (+ --corrupt injection).
        zero_seq_outputs(st, VS_OURS);
        zero_seq_outputs(st, VS_BASE);
        rc = run_ours_once(st);
        if (rc == BM_OK) {
            rc = run_cand_once(st, st->winner, st->winner.useEvent);
        }
        if (rc != BM_OK) {
            seq_ref_free(&ref);
            snprintf(message, message_size, "%s: final check run failed (%s)",
                     request->name, bm_status_str(rc));
            seq_vs_release(st);
            return rc;
        }

        verify_seq_side(st, &ref, VS_OURS, request->corrupt == VS_OURS,
                        &pair->check_pass[VS_OURS], pair->check[VS_OURS],
                        sizeof pair->check[VS_OURS]);
        verify_seq_side(st, &ref, VS_BASE, request->corrupt == VS_BASE,
                        &pair->check_pass[VS_BASE], pair->check[VS_BASE],
                        sizeof pair->check[VS_BASE]);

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
        pair->sample = seq_vs_sample;
        pair->release = seq_vs_release;
    }

    seq_ref_free(&ref);
    return BM_OK;
}
