// SPDX-License-Identifier: Apache-2.0
#define ACCELERATE_NEW_LAPACK 1
#import <Accelerate/Accelerate.h>
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <MetalPerformanceShaders/MetalPerformanceShaders.h>
#import <MetalPerformanceShadersGraph/MetalPerformanceShadersGraph.h>

#include <dispatch/dispatch.h>
#include <math.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "vs.h"

#include <baremetal/gnn.h>
#include <baremetal/status.h>
#include <baremetal/timing.h>

// Six graph neural network cases: whole-machine GCN SpMM and SDDMM, and GPU
// GraphSAGE, GATv2 forward, GATv2 backward, and edge softmax. Every case runs
// on a Barabasi-Albert preferential-attachment graph (seed 130 mixed with the
// shape), checks both sides on 100% of the outputs against a pure-double
// reference, and races the fastest passing baseline among MPSGraph (L1, L0,
// executable L1/L0, all waited on a shared event), Accelerate, and a 10-thread
// GCD implementation whose timed calls never allocate.

#define GVS_THREADS 10u
#define GVS_TRIAL_SAMPLES 3
#define GVS_TRIAL_WARM_NS 15000000ull
#define GVS_SPIN_TIMEOUT_NS 60000000000ull
#define GVS_MAX_CANDS 8
#define GVS_MAX_RAM (6ull << 30)
#define GVS_MPSG_BUDGET (3ull << 30)
#define GVS_SEED 130ull
#define GVS_SLOPE 0.2f
#define GVS_MAX_IN 7

typedef enum gvs_kind {
    GK_SPMM = 0,
    GK_SAGE = 1,
    GK_GATF = 2,
    GK_GATB = 3,
    GK_SDDMM = 4,
    GK_SM = 5,
} gvs_kind;

typedef enum gvs_cand {
    GC_GCD = 0,
    GC_ACCEL = 1,
    GC_ACCEL2 = 2,
    GC_MPSG_L1 = 3,
    GC_MPSG_L0 = 4,
    GC_MPSG_EX_L1 = 5,
    GC_MPSG_EX_L0 = 6,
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

static inline int is_mpsg(gvs_cand c)
{
    return c >= GC_MPSG_L1 && c <= GC_MPSG_EX_L0;
}

static inline uint64_t sm64(uint64_t *s)
{
    uint64_t z = (*s += 0x9E3779B97F4A7C15ull);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}

static inline float rng_symf(uint64_t *s)
{
    return (float)((double)(sm64(s) >> 11) * 0x1.0p-52 - 1.0);
}

static int cmp_double(const void *a, const void *b)
{
    double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}

static double shown_4g(double ns)
{
    char buf[64];
    snprintf(buf, sizeof buf, "%.4g", ns);
    return strtod(buf, NULL);
}

static id<MTLBuffer> alloc_shared(size_t bytes)
{
    size_t sz = bytes > 64u ? bytes : 64u;
    return [g_gvs_dev newBufferWithLength:sz
                                  options:MTLResourceStorageModeShared];
}

static bm_status wait_mps_cb(MPSCommandBuffer *mcb)
{
    const uint64_t sig = ++g_gvs_sig;
    [mcb encodeSignalEvent:g_gvs_ev value:sig];
    [mcb commit];
    const uint64_t t0 = bm_cpu_now_ns();
    while (g_gvs_ev.signaledValue < sig) {
        if (bm_cpu_now_ns() - t0 > GVS_SPIN_TIMEOUT_NS) {
            [mcb waitUntilCompleted];
            break;
        }
        __asm__ volatile("yield");
    }
    return mcb.status == MTLCommandBufferStatusError ? BM_ERR_GPU : BM_OK;
}

// Strict check over every element: finite, rel_l2 within tol_rel, and every
// |error| within tol_abs * max(1, max |ref|).
static void check_f32(const float *got, const double *ref, size_t n,
                      double tol_rel, double tol_abs, int *pass, double *rel,
                      double *mx)
{
    double e2 = 0.0, r2 = 0.0, ma = 0.0, mr = 0.0;
    for (size_t i = 0u; i < n; i++) {
        const double g = (double)got[i], r = ref[i];
        if (!isfinite(g) || !isfinite(r)) {
            *pass = 0;
            *rel = INFINITY;
            *mx = INFINITY;
            return;
        }
        const double d = fabs(g - r);
        e2 += d * d;
        r2 += r * r;
        if (d > ma) ma = d;
        if (fabs(r) > mr) mr = fabs(r);
    }
    *rel = sqrt(e2) / (sqrt(r2) + 1e-30);
    *mx = ma;
    *pass = (*rel <= tol_rel) && (ma <= tol_abs * (mr > 1.0 ? mr : 1.0));
}

// ---------------------------------------------------------------------------
// Barabasi-Albert graph: a complete directed seed of m0 = 2m + 1 nodes, then
// every new node t attaches to m distinct earlier nodes picked by
// degree-proportional sampling (uniform over the endpoint list), and each
// attachment adds both t <- u and u <- t. The graph is simple and symmetric
// with exactly 2 m N = E directed edges, and hub in-degrees grow as
// m sqrt(N / t).
// ---------------------------------------------------------------------------

static int gvs_make_ba(uint32_t N, uint32_t E, uint64_t seed, uint32_t *rp,
                       uint32_t *ci)
{
    const uint32_t m = E / (2u * N);
    const uint32_t m0 = 2u * m + 1u;
    if (m == 0u || E != 2u * m * N || N <= m0) return 0;
    uint32_t *es = (uint32_t *)malloc((size_t)E * sizeof(uint32_t));
    uint32_t *ed = (uint32_t *)malloc((size_t)E * sizeof(uint32_t));
    uint32_t *deg = (uint32_t *)calloc((size_t)N + 1u, sizeof(uint32_t));
    if (es == NULL || ed == NULL || deg == NULL) {
        free(es);
        free(ed);
        free(deg);
        return 0;
    }
    uint64_t s = seed;
    size_t ne = 0u;
    for (uint32_t i = 0u; i < m0; i++) {
        for (uint32_t j = 0u; j < m0; j++) {
            if (i == j) continue;
            ed[ne] = i;
            es[ne] = j;
            ne++;
        }
    }
    for (uint32_t t = m0; t < N; t++) {
        const size_t pool = ne, first = ne;
        for (uint32_t r = 0u; r < m; r++) {
            uint32_t u;
            int dup;
            do {
                u = es[sm64(&s) % pool];
                dup = 0;
                for (size_t q = first; q < ne; q += 2u) dup |= es[q] == u;
            } while (dup);
            ed[ne] = t;
            es[ne] = u;
            ne++;
            ed[ne] = u;
            es[ne] = t;
            ne++;
        }
    }
    for (size_t e = 0u; e < ne; e++) deg[ed[e] + 1u]++;
    rp[0] = 0u;
    for (uint32_t i = 0u; i < N; i++) rp[i + 1u] = rp[i] + deg[i + 1u];
    memcpy(deg, rp, (size_t)N * sizeof(uint32_t));
    for (size_t e = 0u; e < ne; e++) ci[deg[ed[e]]++] = es[e];
    free(es);
    free(ed);
    free(deg);
    return 1;
}

static int gvs_transpose(uint32_t N, uint32_t E, const uint32_t *rp,
                         const uint32_t *ci, uint32_t *trp, uint32_t *tci,
                         uint32_t *teid)
{
    memset(trp, 0, ((size_t)N + 1u) * sizeof(uint32_t));
    for (uint32_t e = 0u; e < E; e++) trp[ci[e] + 1u]++;
    for (uint32_t j = 0u; j < N; j++) trp[j + 1u] += trp[j];
    uint32_t *cur = (uint32_t *)malloc(((size_t)N + 1u) * sizeof(uint32_t));
    if (cur == NULL) return 0;
    memcpy(cur, trp, (size_t)N * sizeof(uint32_t));
    for (uint32_t i = 0u; i < N; i++) {
        for (uint32_t e = rp[i]; e < rp[i + 1u]; e++) {
            const uint32_t p = cur[ci[e]]++;
            tci[p] = i;
            teid[p] = e;
        }
    }
    free(cur);
    return 1;
}

// Row bounds giving each of T threads an equal share of edges + rows.
static void gvs_bounds(const uint32_t *rp, uint32_t N, uint32_t T,
                       uint32_t *b)
{
    const uint64_t tot = (uint64_t)rp[N] + N;
    b[0] = 0u;
    uint32_t i = 0u;
    for (uint32_t t = 1u; t < T; t++) {
        const uint64_t want = tot * t / T;
        while (i < N && (uint64_t)rp[i] + i < want) i++;
        b[t] = i;
    }
    b[T] = N;
}

// ---------------------------------------------------------------------------
// MPSGraph bundles: the graph run directly at optimization level 1 and 0,
// and compiled executables at both levels, with feeds and targets mapped by
// tensor identity into each executable's own order.
// ---------------------------------------------------------------------------

typedef struct gvs_bundle {
    MPSGraph *g;
    MPSGraphExecutionDescriptor *ed_l1;
    MPSGraphExecutionDescriptor *ed_l0;
    MPSGraphExecutable *ex_l1;
    MPSGraphExecutable *ex_l0;
    NSArray<MPSGraphTensor *> *feeds;
    NSArray<MPSGraphTensor *> *targets;
} gvs_bundle;

typedef struct gvs_args {
    NSDictionary<MPSGraphTensor *, MPSGraphTensorData *> *feeds;
    NSDictionary<MPSGraphTensor *, MPSGraphTensorData *> *results;
    NSArray<MPSGraphTensorData *> *l1_in, *l1_out, *l0_in, *l0_out;
} gvs_args;

static void bundle_compile(gvs_bundle *b, MPSGraph *g,
                           NSArray<MPSGraphTensor *> *feeds,
                           NSArray<MPSGraphShapedType *> *types,
                           NSArray<MPSGraphTensor *> *targets)
{
    b->g = g;
    b->feeds = feeds;
    b->targets = targets;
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
    NSMutableDictionary<MPSGraphTensor *, MPSGraphShapedType *> *fd =
        [NSMutableDictionary dictionaryWithCapacity:feeds.count];
    for (NSUInteger i = 0u; i < feeds.count; i++) fd[feeds[i]] = types[i];
    MPSGraphDevice *mdev = [MPSGraphDevice deviceWithMTLDevice:g_gvs_dev];
    b->ex_l1 = [g compileWithDevice:mdev
                              feeds:fd
                      targetTensors:targets
                   targetOperations:nil
              compilationDescriptor:cd1];
    b->ex_l0 = [g compileWithDevice:mdev
                              feeds:fd
                      targetTensors:targets
                   targetOperations:nil
              compilationDescriptor:cd0];
}

static NSArray<MPSGraphTensorData *> *map_order(
    NSArray<MPSGraphTensor *> *want, NSArray<MPSGraphTensor *> *src,
    NSArray<MPSGraphTensorData *> *vals)
{
    NSMutableArray<MPSGraphTensorData *> *out =
        [NSMutableArray arrayWithCapacity:want.count];
    for (MPSGraphTensor *w in want) {
        MPSGraphTensorData *found = nil;
        for (NSUInteger i = 0u; i < src.count; i++) {
            if (src[i] == w) {
                found = vals[i];
                break;
            }
        }
        if (found == nil) return nil;
        [out addObject:found];
    }
    return out;
}

static void bundle_args(const gvs_bundle *b, NSArray<MPSGraphTensorData *> *in,
                        NSArray<MPSGraphTensorData *> *out, gvs_args *a)
{
    NSMutableDictionary<MPSGraphTensor *, MPSGraphTensorData *> *fd =
        [NSMutableDictionary dictionaryWithCapacity:b->feeds.count];
    for (NSUInteger i = 0u; i < b->feeds.count; i++) fd[b->feeds[i]] = in[i];
    NSMutableDictionary<MPSGraphTensor *, MPSGraphTensorData *> *rd =
        [NSMutableDictionary dictionaryWithCapacity:b->targets.count];
    for (NSUInteger i = 0u; i < b->targets.count; i++) {
        rd[b->targets[i]] = out[i];
    }
    a->feeds = fd;
    a->results = rd;
    a->l1_in = b->ex_l1 ? map_order(b->ex_l1.feedTensors, b->feeds, in) : nil;
    a->l1_out =
        b->ex_l1 ? map_order(b->ex_l1.targetTensors, b->targets, out) : nil;
    a->l0_in = b->ex_l0 ? map_order(b->ex_l0.feedTensors, b->feeds, in) : nil;
    a->l0_out =
        b->ex_l0 ? map_order(b->ex_l0.targetTensors, b->targets, out) : nil;
}

static bm_status bundle_encode(MPSCommandBuffer *mcb, const gvs_bundle *b,
                               const gvs_args *a, gvs_cand c)
{
    switch (c) {
    case GC_MPSG_L1:
        [b->g encodeToCommandBuffer:mcb
                              feeds:a->feeds
                   targetOperations:nil
                  resultsDictionary:a->results
                executionDescriptor:b->ed_l1];
        return BM_OK;
    case GC_MPSG_L0:
        [b->g encodeToCommandBuffer:mcb
                              feeds:a->feeds
                   targetOperations:nil
                  resultsDictionary:a->results
                executionDescriptor:b->ed_l0];
        return BM_OK;
    case GC_MPSG_EX_L1:
        if (b->ex_l1 == nil || a->l1_in == nil || a->l1_out == nil) {
            return BM_ERR_UNSUPPORTED;
        }
        [b->ex_l1 encodeToCommandBuffer:mcb
                            inputsArray:a->l1_in
                           resultsArray:a->l1_out
                    executionDescriptor:nil];
        return BM_OK;
    case GC_MPSG_EX_L0:
        if (b->ex_l0 == nil || a->l0_in == nil || a->l0_out == nil) {
            return BM_ERR_UNSUPPORTED;
        }
        [b->ex_l0 encodeToCommandBuffer:mcb
                            inputsArray:a->l0_in
                           resultsArray:a->l0_out
                    executionDescriptor:nil];
        return BM_OK;
    default: return BM_ERR_ARG;
    }
}

static MPSGraphTensorData *td(id<MTLBuffer> b, MPSShape *shape,
                              MPSDataType dt)
{
    return [[MPSGraphTensorData alloc] initWithMTLBuffer:b
                                                   shape:shape
                                                dataType:dt];
}

static MPSGraphShapedType *sht(MPSShape *shape, MPSDataType dt)
{
    return [[MPSGraphShapedType alloc] initWithShape:shape dataType:dt];
}

// ---------------------------------------------------------------------------
// Pure-double references, split over GVS_THREADS edge-balanced row blocks.
// Per-thread scratch failures raise the shared ref_oom flag.
// ---------------------------------------------------------------------------

typedef struct gvs_graph {
    uint32_t N, E, maxdeg;
    uint32_t *rp, *ci;          // CSR: row i lists sources of its in-edges
    uint32_t *trp, *tci, *teid; // transpose: in-edges of each source
    uint32_t b[GVS_THREADS + 1u];
    uint32_t tb[GVS_THREADS + 1u];
} gvs_graph;

static inline double dinv_d(const gvs_graph *g, uint32_t i)
{
    const uint32_t d = g->rp[i + 1u] - g->rp[i];
    return d > 0u ? 1.0 / sqrt((double)d) : 0.0;
}

static inline double gelu_d(double x)
{
    return 0.5 * x *
           (1.0 + tanh(0.7978845608028654 * (x + 0.044715 * x * x * x)));
}

static inline float gelu_f(float x)
{
    return 0.5f * x *
           (1.0f + tanhf(0.7978845608f * (x + 0.044715f * x * x * x)));
}

static inline double lrelu_d(double z) { return z > 0.0 ? z : GVS_SLOPE * z; }

#define GVS_PAR(...)                                                           \
    dispatch_apply(GVS_THREADS,                                                \
                   dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0),   \
                   ^(size_t tid_) __VA_ARGS__)

static void ref_spmm(const gvs_graph *g, const float *x, uint32_t F,
                     double *y)
{
    GVS_PAR({
        double acc[1024];
        for (uint32_t i = g->b[tid_]; i < g->b[tid_ + 1u]; i++) {
            for (uint32_t f0 = 0u; f0 < F; f0 += 1024u) {
                const uint32_t fn = F - f0 < 1024u ? F - f0 : 1024u;
                memset(acc, 0, fn * sizeof(double));
                for (uint32_t e = g->rp[i]; e < g->rp[i + 1u]; e++) {
                    const uint32_t j = g->ci[e];
                    const double c = dinv_d(g, i) * dinv_d(g, j);
                    const float *xr = x + (size_t)j * F + f0;
                    for (uint32_t f = 0u; f < fn; f++) acc[f] += c * xr[f];
                }
                memcpy(y + (size_t)i * F + f0, acc, fn * sizeof(double));
            }
        }
    });
}

static void ref_sage(const gvs_graph *g, const float *x, const float *wn,
                     const float *ws, const float *bias, uint32_t F,
                     double *y, atomic_int *oom)
{
    GVS_PAR({
        double *ag = (double *)malloc((size_t)F * sizeof(double));
        if (ag == NULL) {
            atomic_store(oom, 1);
            return;
        }
        for (uint32_t i = g->b[tid_]; i < g->b[tid_ + 1u]; i++) {
            const uint32_t deg = g->rp[i + 1u] - g->rp[i];
            memset(ag, 0, (size_t)F * sizeof(double));
            for (uint32_t e = g->rp[i]; e < g->rp[i + 1u]; e++) {
                const float *xr = x + (size_t)g->ci[e] * F;
                for (uint32_t f = 0u; f < F; f++) ag[f] += xr[f];
            }
            if (deg > 0u) {
                for (uint32_t f = 0u; f < F; f++) ag[f] /= (double)deg;
            }
            const float *xi = x + (size_t)i * F;
            for (uint32_t o = 0u; o < F; o++) {
                const float *wnr = wn + (size_t)o * F, *wsr = ws + (size_t)o * F;
                double s = bias[o];
                for (uint32_t k = 0u; k < F; k++) {
                    s += (double)wnr[k] * ag[k] + (double)wsr[k] * xi[k];
                }
                y[(size_t)i * F + o] = gelu_d(s);
            }
        }
        free(ag);
    });
}

static double gat_logit_d(const float *a, const float *q, const float *k,
                          uint32_t D)
{
    double s = 0.0;
    for (uint32_t d = 0u; d < D; d++) {
        s += (double)a[d] * lrelu_d((double)q[d] + (double)k[d]);
    }
    return s;
}

static void ref_gatf(const gvs_graph *g, const float *q, const float *k,
                     const float *v, const float *a, uint32_t H, uint32_t D,
                     double *out, double *lse, atomic_int *oom)
{
    const size_t HD = (size_t)H * D;
    GVS_PAR({
        double *lg = (double *)malloc(((size_t)g->maxdeg + 1u) * sizeof(double));
        if (lg == NULL) {
            atomic_store(oom, 1);
            return;
        }
        for (uint32_t i = g->b[tid_]; i < g->b[tid_ + 1u]; i++) {
            const uint32_t e0 = g->rp[i], e1 = g->rp[i + 1u];
            for (uint32_t h = 0u; h < H; h++) {
                const size_t ho = (size_t)h * D;
                double *o = out + i * HD + ho;
                for (uint32_t d = 0u; d < D; d++) o[d] = 0.0;
                if (e1 == e0) {
                    lse[(size_t)i * H + h] = -INFINITY;
                    continue;
                }
                double m = -INFINITY;
                for (uint32_t e = e0; e < e1; e++) {
                    lg[e - e0] = gat_logit_d(a + ho, q + i * HD + ho,
                                             k + (size_t)g->ci[e] * HD + ho, D);
                    if (lg[e - e0] > m) m = lg[e - e0];
                }
                double s = 0.0;
                for (uint32_t e = e0; e < e1; e++) {
                    const double p = exp(lg[e - e0] - m);
                    s += p;
                    const float *vr = v + (size_t)g->ci[e] * HD + ho;
                    for (uint32_t d = 0u; d < D; d++) o[d] += p * vr[d];
                }
                for (uint32_t d = 0u; d < D; d++) o[d] /= s;
                lse[(size_t)i * H + h] = m + log(s);
            }
        }
        free(lg);
    });
}

// Gradients of L = sum dout * out. Rows give dq and per-thread da; sources
// (through the transpose) give dk and dv.
static void ref_gatb(const gvs_graph *g, const float *q, const float *k,
                     const float *v, const float *a, const double *out,
                     const double *lse, const float *dout, uint32_t H,
                     uint32_t D, double *dq, double *dk, double *dv,
                     double *da, atomic_int *oom)
{
    const size_t HD = (size_t)H * D;
    double *delta = (double *)malloc(((size_t)g->N * H + 1u) * sizeof(double));
    double *dat = (double *)calloc((size_t)GVS_THREADS * HD, sizeof(double));
    if (delta == NULL || dat == NULL) {
        atomic_store(oom, 1);
        free(delta);
        free(dat);
        return;
    }
    GVS_PAR({
        for (uint32_t i = g->b[tid_]; i < g->b[tid_ + 1u]; i++) {
            for (uint32_t h = 0u; h < H; h++) {
                double s = 0.0;
                for (uint32_t d = 0u; d < D; d++) {
                    s += (double)dout[i * HD + (size_t)h * D + d] *
                         out[i * HD + (size_t)h * D + d];
                }
                delta[(size_t)i * H + h] = s;
            }
        }
    });
    GVS_PAR({
        double *dap = dat + tid_ * HD;
        for (uint32_t i = g->b[tid_]; i < g->b[tid_ + 1u]; i++) {
            double *dqi = dq + i * HD;
            memset(dqi, 0, HD * sizeof(double));
            for (uint32_t e = g->rp[i]; e < g->rp[i + 1u]; e++) {
                const uint32_t j = g->ci[e];
                for (uint32_t h = 0u; h < H; h++) {
                    const size_t ho = (size_t)h * D;
                    const float *qi = q + i * HD + ho, *kj = k + (size_t)j * HD + ho;
                    const float *vj = v + (size_t)j * HD + ho;
                    const float *di = dout + i * HD + ho;
                    const double al =
                        exp(gat_logit_d(a + ho, qi, kj, D) - lse[(size_t)i * H + h]);
                    double dal = 0.0;
                    for (uint32_t d = 0u; d < D; d++) dal += (double)di[d] * vj[d];
                    const double ds = al * (dal - delta[(size_t)i * H + h]);
                    for (uint32_t d = 0u; d < D; d++) {
                        const double z = (double)qi[d] + (double)kj[d];
                        dap[ho + d] += ds * lrelu_d(z);
                        dqi[ho + d] += ds * a[ho + d] * (z > 0.0 ? 1.0 : GVS_SLOPE);
                    }
                }
            }
        }
    });
    GVS_PAR({
        for (uint32_t j = g->tb[tid_]; j < g->tb[tid_ + 1u]; j++) {
            double *dkj = dk + (size_t)j * HD, *dvj = dv + (size_t)j * HD;
            memset(dkj, 0, HD * sizeof(double));
            memset(dvj, 0, HD * sizeof(double));
            for (uint32_t p = g->trp[j]; p < g->trp[j + 1u]; p++) {
                const uint32_t i = g->tci[p];
                for (uint32_t h = 0u; h < H; h++) {
                    const size_t ho = (size_t)h * D;
                    const float *qi = q + i * HD + ho, *kj = k + (size_t)j * HD + ho;
                    const float *vj = v + (size_t)j * HD + ho;
                    const float *di = dout + i * HD + ho;
                    const double al =
                        exp(gat_logit_d(a + ho, qi, kj, D) - lse[(size_t)i * H + h]);
                    double dal = 0.0;
                    for (uint32_t d = 0u; d < D; d++) dal += (double)di[d] * vj[d];
                    const double ds = al * (dal - delta[(size_t)i * H + h]);
                    for (uint32_t d = 0u; d < D; d++) {
                        const double z = (double)qi[d] + (double)kj[d];
                        dvj[ho + d] += al * di[d];
                        dkj[ho + d] += ds * a[ho + d] * (z > 0.0 ? 1.0 : GVS_SLOPE);
                    }
                }
            }
        }
    });
    memset(da, 0, HD * sizeof(double));
    for (uint32_t t = 0u; t < GVS_THREADS; t++) {
        for (size_t d = 0u; d < HD; d++) da[d] += dat[t * HD + d];
    }
    free(delta);
    free(dat);
}

static void ref_sddmm(const gvs_graph *g, const float *q, const float *k,
                      uint32_t H, uint32_t D, double scale, double *out)
{
    const size_t HD = (size_t)H * D;
    GVS_PAR({
        for (uint32_t i = g->b[tid_]; i < g->b[tid_ + 1u]; i++) {
            for (uint32_t e = g->rp[i]; e < g->rp[i + 1u]; e++) {
                const float *qi = q + i * HD, *kj = k + (size_t)g->ci[e] * HD;
                for (uint32_t h = 0u; h < H; h++) {
                    double s = 0.0;
                    for (uint32_t d = 0u; d < D; d++) {
                        s += (double)qi[(size_t)h * D + d] *
                             (double)kj[(size_t)h * D + d];
                    }
                    out[(size_t)e * H + h] = scale * s;
                }
            }
        }
    });
}

static void ref_sm(const gvs_graph *g, const float *x, uint32_t H,
                   double *alpha)
{
    GVS_PAR({
        for (uint32_t i = g->b[tid_]; i < g->b[tid_ + 1u]; i++) {
            const uint32_t e0 = g->rp[i], e1 = g->rp[i + 1u];
            for (uint32_t h = 0u; h < H; h++) {
                double m = -INFINITY, s = 0.0;
                for (uint32_t e = e0; e < e1; e++) {
                    m = fmax(m, (double)x[(size_t)e * H + h]);
                }
                for (uint32_t e = e0; e < e1; e++) {
                    s += exp((double)x[(size_t)e * H + h] - m);
                }
                for (uint32_t e = e0; e < e1; e++) {
                    alpha[(size_t)e * H + h] =
                        exp((double)x[(size_t)e * H + h] - m) / s;
                }
            }
        }
    });
}

// ---------------------------------------------------------------------------
// 10-thread GCD baselines on the same edge-balanced row blocks. All scratch
// comes from the state; nothing allocates inside a timed call.
// ---------------------------------------------------------------------------

static void gcd_spmm(const gvs_graph *g, const float *coef, const float *x,
                     uint32_t F, float *y)
{
    GVS_PAR({
        for (uint32_t i = g->b[tid_]; i < g->b[tid_ + 1u]; i++) {
            float *yr = y + (size_t)i * F;
            memset(yr, 0, (size_t)F * sizeof(float));
            for (uint32_t e = g->rp[i]; e < g->rp[i + 1u]; e++) {
                const float c = coef[e];
                const float *xr = x + (size_t)g->ci[e] * F;
                for (uint32_t f = 0u; f < F; f++) yr[f] += c * xr[f];
            }
        }
    });
}

static void gcd_mean_agg(const gvs_graph *g, const float *invdeg,
                         const float *x, uint32_t F, float *ag)
{
    GVS_PAR({
        for (uint32_t i = g->b[tid_]; i < g->b[tid_ + 1u]; i++) {
            float *ar = ag + (size_t)i * F;
            memset(ar, 0, (size_t)F * sizeof(float));
            for (uint32_t e = g->rp[i]; e < g->rp[i + 1u]; e++) {
                const float *xr = x + (size_t)g->ci[e] * F;
                for (uint32_t f = 0u; f < F; f++) ar[f] += xr[f];
            }
            const float s = invdeg[i];
            for (uint32_t f = 0u; f < F; f++) ar[f] *= s;
        }
    });
}

static void gcd_bias_gelu(uint32_t N, uint32_t F, const float *bias, float *y)
{
    GVS_PAR({
        const uint32_t r0 = (uint32_t)((uint64_t)N * tid_ / GVS_THREADS);
        const uint32_t r1 = (uint32_t)((uint64_t)N * (tid_ + 1u) / GVS_THREADS);
        for (uint32_t i = r0; i < r1; i++) {
            float *yr = y + (size_t)i * F;
            for (uint32_t f = 0u; f < F; f++) yr[f] = gelu_f(yr[f] + bias[f]);
        }
    });
}

static inline float lrelu_f(float z) { return z > 0.0f ? z : GVS_SLOPE * z; }

static inline float gat_logit_f(const float *a, const float *q, const float *k,
                                uint32_t D)
{
    float s = 0.0f;
    for (uint32_t d = 0u; d < D; d++) s += a[d] * lrelu_f(q[d] + k[d]);
    return s;
}

// Online softmax per (row, head) with the weighted values summed in place.
static void gcd_gatf(const gvs_graph *g, const float *q, const float *k,
                     const float *v, const float *a, uint32_t H, uint32_t D,
                     float *out)
{
    const size_t HD = (size_t)H * D;
    GVS_PAR({
        for (uint32_t i = g->b[tid_]; i < g->b[tid_ + 1u]; i++) {
            for (uint32_t h = 0u; h < H; h++) {
                const size_t ho = (size_t)h * D;
                float *o = out + i * HD + ho;
                memset(o, 0, (size_t)D * sizeof(float));
                float m = -INFINITY, s = 0.0f;
                for (uint32_t e = g->rp[i]; e < g->rp[i + 1u]; e++) {
                    const size_t jo = (size_t)g->ci[e] * HD + ho;
                    const float l = gat_logit_f(a + ho, q + i * HD + ho, k + jo, D);
                    float sc = 1.0f, p;
                    if (l > m) {
                        sc = expf(m - l);
                        m = l;
                        p = 1.0f;
                    } else {
                        p = expf(l - m);
                    }
                    s = s * sc + p;
                    const float *vr = v + jo;
                    for (uint32_t d = 0u; d < D; d++) o[d] = o[d] * sc + p * vr[d];
                }
                const float inv = s > 0.0f ? 1.0f / s : 0.0f;
                for (uint32_t d = 0u; d < D; d++) o[d] *= inv;
            }
        }
    });
}

// delta per row, then rows give dq and per-thread da, then sources give dk
// and dv through the transpose; da sums the per-thread double partials in
// order, since one thread's share can hold 10^5 edges.
static void gcd_gatb(const gvs_graph *g, const float *q, const float *k,
                     const float *v, const float *a, const float *out,
                     const float *lse, const float *dout, uint32_t H,
                     uint32_t D, float *delta, double *dat, float *dq,
                     float *dk, float *dv, float *da)
{
    const size_t HD = (size_t)H * D;
    GVS_PAR({
        double *dap = dat + tid_ * HD;
        memset(dap, 0, HD * sizeof(double));
        for (uint32_t i = g->b[tid_]; i < g->b[tid_ + 1u]; i++) {
            for (uint32_t h = 0u; h < H; h++) {
                float s = 0.0f;
                for (uint32_t d = 0u; d < D; d++) {
                    s += dout[i * HD + (size_t)h * D + d] *
                         out[i * HD + (size_t)h * D + d];
                }
                delta[(size_t)i * H + h] = s;
            }
            float *dqi = dq + i * HD;
            memset(dqi, 0, HD * sizeof(float));
            for (uint32_t e = g->rp[i]; e < g->rp[i + 1u]; e++) {
                const uint32_t j = g->ci[e];
                for (uint32_t h = 0u; h < H; h++) {
                    const size_t ho = (size_t)h * D;
                    const float *qi = q + i * HD + ho, *kj = k + (size_t)j * HD + ho;
                    const float *vj = v + (size_t)j * HD + ho;
                    const float *di = dout + i * HD + ho;
                    const float al = expf(gat_logit_f(a + ho, qi, kj, D) -
                                          lse[(size_t)i * H + h]);
                    float dal = 0.0f;
                    for (uint32_t d = 0u; d < D; d++) dal += di[d] * vj[d];
                    const float ds = al * (dal - delta[(size_t)i * H + h]);
                    for (uint32_t d = 0u; d < D; d++) {
                        const float z = qi[d] + kj[d];
                        dap[ho + d] += ds * lrelu_f(z);
                        dqi[ho + d] += ds * a[ho + d] * (z > 0.0f ? 1.0f : GVS_SLOPE);
                    }
                }
            }
        }
    });
    GVS_PAR({
        for (uint32_t j = g->tb[tid_]; j < g->tb[tid_ + 1u]; j++) {
            float *dkj = dk + (size_t)j * HD, *dvj = dv + (size_t)j * HD;
            memset(dkj, 0, HD * sizeof(float));
            memset(dvj, 0, HD * sizeof(float));
            for (uint32_t p = g->trp[j]; p < g->trp[j + 1u]; p++) {
                const uint32_t i = g->tci[p];
                for (uint32_t h = 0u; h < H; h++) {
                    const size_t ho = (size_t)h * D;
                    const float *qi = q + i * HD + ho, *kj = k + (size_t)j * HD + ho;
                    const float *vj = v + (size_t)j * HD + ho;
                    const float *di = dout + i * HD + ho;
                    const float al = expf(gat_logit_f(a + ho, qi, kj, D) -
                                          lse[(size_t)i * H + h]);
                    float dal = 0.0f;
                    for (uint32_t d = 0u; d < D; d++) dal += di[d] * vj[d];
                    const float ds = al * (dal - delta[(size_t)i * H + h]);
                    for (uint32_t d = 0u; d < D; d++) {
                        const float z = qi[d] + kj[d];
                        dvj[ho + d] += al * di[d];
                        dkj[ho + d] += ds * a[ho + d] * (z > 0.0f ? 1.0f : GVS_SLOPE);
                    }
                }
            }
        }
    });
    for (size_t d = 0u; d < HD; d++) {
        double s = 0.0;
        for (uint32_t t = 0u; t < GVS_THREADS; t++) s += dat[t * HD + d];
        da[d] = (float)s;
    }
}

static void gcd_sddmm(const gvs_graph *g, const float *q, const float *k,
                      uint32_t H, uint32_t D, float scale, float *out)
{
    const size_t HD = (size_t)H * D;
    GVS_PAR({
        for (uint32_t i = g->b[tid_]; i < g->b[tid_ + 1u]; i++) {
            const float *qi = q + i * HD;
            for (uint32_t e = g->rp[i]; e < g->rp[i + 1u]; e++) {
                const float *kj = k + (size_t)g->ci[e] * HD;
                for (uint32_t h = 0u; h < H; h++) {
                    float s = 0.0f;
                    for (uint32_t d = 0u; d < D; d++) {
                        s += qi[(size_t)h * D + d] * kj[(size_t)h * D + d];
                    }
                    out[(size_t)e * H + h] = scale * s;
                }
            }
        }
    });
}

// use_vforce: shifted logits of a whole row through vvexpf; otherwise expf.
static void gcd_sm(const gvs_graph *g, const float *x, uint32_t H,
                   int use_vforce, float *alpha)
{
    GVS_PAR({
        float m[BM_GNN_MAX_HEADS], s[BM_GNN_MAX_HEADS];
        for (uint32_t i = g->b[tid_]; i < g->b[tid_ + 1u]; i++) {
            const uint32_t e0 = g->rp[i], e1 = g->rp[i + 1u];
            if (e1 == e0) continue;
            const float *xr = x + (size_t)e0 * H;
            float *ar = alpha + (size_t)e0 * H;
            const size_t n = (size_t)(e1 - e0) * H;
            for (uint32_t h = 0u; h < H; h++) {
                m[h] = -INFINITY;
                s[h] = 0.0f;
            }
            for (size_t t = 0u; t < n; t++) {
                const uint32_t h = (uint32_t)(t % H);
                m[h] = xr[t] > m[h] ? xr[t] : m[h];
            }
            for (size_t t = 0u; t < n; t++) ar[t] = xr[t] - m[t % H];
            if (use_vforce) {
                const int cnt = (int)n;
                vvexpf(ar, ar, &cnt);
            } else {
                for (size_t t = 0u; t < n; t++) ar[t] = expf(ar[t]);
            }
            for (size_t t = 0u; t < n; t++) s[t % H] += ar[t];
            for (uint32_t h = 0u; h < H; h++) s[h] = 1.0f / s[h];
            for (size_t t = 0u; t < n; t++) ar[t] *= s[t % H];
        }
    });
}

// Row logits shifted by the row maximum go through one vvexpf per (row,
// head); scr holds max(in-degree) floats per thread.
static void vf_gatf(const gvs_graph *g, const float *q, const float *k,
                    const float *v, const float *a, uint32_t H, uint32_t D,
                    float *scr, float *out)
{
    const size_t HD = (size_t)H * D;
    GVS_PAR({
        float *lg = scr + tid_ * (size_t)g->maxdeg;
        for (uint32_t i = g->b[tid_]; i < g->b[tid_ + 1u]; i++) {
            const uint32_t e0 = g->rp[i], n = g->rp[i + 1u] - e0;
            for (uint32_t h = 0u; h < H; h++) {
                const size_t ho = (size_t)h * D;
                float *o = out + i * HD + ho;
                memset(o, 0, (size_t)D * sizeof(float));
                if (n == 0u) continue;
                float m = -INFINITY;
                for (uint32_t t = 0u; t < n; t++) {
                    const size_t jo = (size_t)g->ci[e0 + t] * HD + ho;
                    lg[t] = gat_logit_f(a + ho, q + i * HD + ho, k + jo, D);
                    m = lg[t] > m ? lg[t] : m;
                }
                for (uint32_t t = 0u; t < n; t++) lg[t] -= m;
                const int cnt = (int)n;
                vvexpf(lg, lg, &cnt);
                float s = 0.0f;
                for (uint32_t t = 0u; t < n; t++) {
                    const float p = lg[t];
                    s += p;
                    const float *vr = v + (size_t)g->ci[e0 + t] * HD + ho;
                    for (uint32_t d = 0u; d < D; d++) o[d] += p * vr[d];
                }
                const float inv = 1.0f / s;
                for (uint32_t d = 0u; d < D; d++) o[d] *= inv;
            }
        }
    });
}

// The GCD backward with every attention weight exp(logit - lse) taken in one
// vvexpf per (row, head) and per (source, head).
static void vf_gatb(const gvs_graph *g, const float *q, const float *k,
                    const float *v, const float *a, const float *out,
                    const float *lse, const float *dout, uint32_t H,
                    uint32_t D, float *scr, float *delta, double *dat,
                    float *dq, float *dk, float *dv, float *da)
{
    const size_t HD = (size_t)H * D;
    GVS_PAR({
        float *al = scr + tid_ * (size_t)g->maxdeg;
        double *dap = dat + tid_ * HD;
        memset(dap, 0, HD * sizeof(double));
        for (uint32_t i = g->b[tid_]; i < g->b[tid_ + 1u]; i++) {
            const uint32_t e0 = g->rp[i], n = g->rp[i + 1u] - e0;
            for (uint32_t h = 0u; h < H; h++) {
                float s = 0.0f;
                for (uint32_t d = 0u; d < D; d++) {
                    s += dout[i * HD + (size_t)h * D + d] *
                         out[i * HD + (size_t)h * D + d];
                }
                delta[(size_t)i * H + h] = s;
            }
            float *dqi = dq + i * HD;
            memset(dqi, 0, HD * sizeof(float));
            if (n == 0u) continue;
            for (uint32_t h = 0u; h < H; h++) {
                const size_t ho = (size_t)h * D;
                const float *qi = q + i * HD + ho, *di = dout + i * HD + ho;
                const float l = lse[(size_t)i * H + h];
                for (uint32_t t = 0u; t < n; t++) {
                    const size_t jo = (size_t)g->ci[e0 + t] * HD + ho;
                    al[t] = gat_logit_f(a + ho, qi, k + jo, D) - l;
                }
                const int cnt = (int)n;
                vvexpf(al, al, &cnt);
                const float dl = delta[(size_t)i * H + h];
                for (uint32_t t = 0u; t < n; t++) {
                    const size_t jo = (size_t)g->ci[e0 + t] * HD + ho;
                    const float *kj = k + jo, *vj = v + jo;
                    float dal = 0.0f;
                    for (uint32_t d = 0u; d < D; d++) dal += di[d] * vj[d];
                    const float ds = al[t] * (dal - dl);
                    for (uint32_t d = 0u; d < D; d++) {
                        const float z = qi[d] + kj[d];
                        dap[ho + d] += ds * lrelu_f(z);
                        dqi[ho + d] += ds * a[ho + d] * (z > 0.0f ? 1.0f : GVS_SLOPE);
                    }
                }
            }
        }
    });
    GVS_PAR({
        float *al = scr + tid_ * (size_t)g->maxdeg;
        for (uint32_t j = g->tb[tid_]; j < g->tb[tid_ + 1u]; j++) {
            const uint32_t p0 = g->trp[j], n = g->trp[j + 1u] - p0;
            float *dkj = dk + (size_t)j * HD, *dvj = dv + (size_t)j * HD;
            memset(dkj, 0, HD * sizeof(float));
            memset(dvj, 0, HD * sizeof(float));
            if (n == 0u) continue;
            for (uint32_t h = 0u; h < H; h++) {
                const size_t ho = (size_t)h * D;
                const float *kj = k + (size_t)j * HD + ho;
                const float *vj = v + (size_t)j * HD + ho;
                for (uint32_t t = 0u; t < n; t++) {
                    const uint32_t i = g->tci[p0 + t];
                    al[t] = gat_logit_f(a + ho, q + i * HD + ho, kj, D) -
                            lse[(size_t)i * H + h];
                }
                const int cnt = (int)n;
                vvexpf(al, al, &cnt);
                for (uint32_t t = 0u; t < n; t++) {
                    const uint32_t i = g->tci[p0 + t];
                    const float *qi = q + i * HD + ho, *di = dout + i * HD + ho;
                    float dal = 0.0f;
                    for (uint32_t d = 0u; d < D; d++) dal += di[d] * vj[d];
                    const float ds = al[t] * (dal - delta[(size_t)i * H + h]);
                    for (uint32_t d = 0u; d < D; d++) {
                        const float z = qi[d] + kj[d];
                        dvj[ho + d] += al[t] * di[d];
                        dkj[ho + d] += ds * a[ho + d] * (z > 0.0f ? 1.0f : GVS_SLOPE);
                    }
                }
            }
        }
    });
    for (size_t d = 0u; d < HD; d++) {
        double s = 0.0;
        for (uint32_t t = 0u; t < GVS_THREADS; t++) s += dat[t * HD + d];
        da[d] = (float)s;
    }
}

static void vd_sddmm(const gvs_graph *g, const float *q, const float *k,
                     uint32_t H, uint32_t D, float scale, float *out)
{
    const size_t HD = (size_t)H * D;
    GVS_PAR({
        for (uint32_t i = g->b[tid_]; i < g->b[tid_ + 1u]; i++) {
            const float *qi = q + i * HD;
            for (uint32_t e = g->rp[i]; e < g->rp[i + 1u]; e++) {
                const float *kj = k + (size_t)g->ci[e] * HD;
                for (uint32_t h = 0u; h < H; h++) {
                    float s = 0.0f;
                    vDSP_dotpr(qi + (size_t)h * D, 1, kj + (size_t)h * D, 1,
                               &s, D);
                    out[(size_t)e * H + h] = scale * s;
                }
            }
        }
    });
}

// ---------------------------------------------------------------------------
// MPSGraph formulations in the edge-list (gather / scatter) form that graph
// libraries lower to: dst[E] and src[E] int32 index every edge. Work that
// materializes [E, H * D] or [E, F] tensors runs over edge chunks of at most
// GVS_MPSG_CHUNK bytes of those tensors, chained through scatter-with-data,
// so the graph's working set stays bounded. CSR sparse-tensor matmul is not
// a candidate: it never completed on this GPU even at 4 x 4.
// ---------------------------------------------------------------------------

#define GVS_MPSG_CHUNK (1ull << 30)

static uint32_t mpsg_chunks(uint32_t E, uint64_t edge_bytes)
{
    const uint64_t tot = (uint64_t)E * edge_bytes;
    uint64_t c = (tot + GVS_MPSG_CHUNK - 1u) / GVS_MPSG_CHUNK;
    if (c == 0u) c = 1u;
    if (c > E) c = E;
    return (uint32_t)c;
}

static MPSGraphTensor *gth(MPSGraph *g, MPSGraphTensor *t, MPSGraphTensor *idx)
{
    return [g gatherWithUpdatesTensor:t
                        indicesTensor:idx
                                 axis:0
                      batchDimensions:0
                                 name:nil];
}

static MPSGraphTensor *sct(MPSGraph *g, MPSGraphTensor *acc,
                           MPSGraphTensor *upd, MPSGraphTensor *idx,
                           MPSShape *shape)
{
    if (acc == nil) {
        return [g scatterWithUpdatesTensor:upd
                             indicesTensor:idx
                                     shape:shape
                                      axis:0
                                      mode:MPSGraphScatterModeAdd
                                      name:nil];
    }
    return [g scatterWithDataTensor:acc
                      updatesTensor:upd
                      indicesTensor:idx
                               axis:0
                               mode:MPSGraphScatterModeAdd
                               name:nil];
}

static MPSGraphTensor *rsh(MPSGraph *g, MPSGraphTensor *t, MPSShape *s)
{
    return [g reshapeTensor:t withShape:s name:nil];
}

static MPSGraphTensor *mul(MPSGraph *g, MPSGraphTensor *x, MPSGraphTensor *y)
{
    return [g multiplicationWithPrimaryTensor:x secondaryTensor:y name:nil];
}

static MPSGraphTensor *add(MPSGraph *g, MPSGraphTensor *x, MPSGraphTensor *y)
{
    return [g additionWithPrimaryTensor:x secondaryTensor:y name:nil];
}

static MPSGraphTensor *sub(MPSGraph *g, MPSGraphTensor *x, MPSGraphTensor *y)
{
    return [g subtractionWithPrimaryTensor:x secondaryTensor:y name:nil];
}

static MPSGraphTensor *slc(MPSGraph *g, MPSGraphTensor *t, uint32_t start,
                           uint32_t len, uint32_t total)
{
    if (start == 0u && len == total) return t;
    return [g sliceTensor:t dimension:0 start:start length:len name:nil];
}

// Sum over the last axis of [n, H, D] given as [n, H * D]: [n, H].
static MPSGraphTensor *head_sum(MPSGraph *g, MPSGraphTensor *t, uint32_t n,
                                uint32_t H, uint32_t D)
{
    MPSGraphTensor *r = rsh(g, t, @[ @(n), @(H), @(D) ]);
    r = [g reductionSumWithTensor:r axis:2 name:nil];
    return rsh(g, r, @[ @(n), @(H) ]);
}

// [n, H] times [n, H, D] given as [n, H * D]: [n, H * D].
static MPSGraphTensor *head_scale(MPSGraph *g, MPSGraphTensor *w,
                                  MPSGraphTensor *t, uint32_t n, uint32_t H,
                                  uint32_t D)
{
    MPSGraphTensor *r = mul(g, rsh(g, t, @[ @(n), @(H), @(D) ]),
                            rsh(g, w, @[ @(n), @(H), @1 ]));
    return rsh(g, r, @[ @(n), @(H * D) ]);
}

static MPSGraphTensor *gelu_t(MPSGraph *g, MPSGraphTensor *x)
{
    MPSGraphTensor *x3 = mul(g, mul(g, x, x), x);
    MPSGraphTensor *in = add(
        g, x,
        mul(g, x3,
            [g constantWithScalar:0.044715 dataType:MPSDataTypeFloat32]));
    in = mul(g, in,
             [g constantWithScalar:0.7978845608028654
                          dataType:MPSDataTypeFloat32]);
    MPSGraphTensor *t = [g tanhWithTensor:in name:nil];
    t = add(g, t, [g constantWithScalar:1.0 dataType:MPSDataTypeFloat32]);
    return mul(g, mul(g, x, t),
               [g constantWithScalar:0.5 dataType:MPSDataTypeFloat32]);
}

// Per-row softmax of x[E, H] over the edges sharing a destination.
static MPSGraphTensor *seg_softmax(MPSGraph *g, MPSGraphTensor *x,
                                   MPSGraphTensor *dst, uint32_t N, uint32_t H)
{
    MPSGraphTensor *init = [g constantWithScalar:-3.0e38
                                           shape:@[ @(N), @(H) ]
                                        dataType:MPSDataTypeFloat32];
    MPSGraphTensor *mx = [g scatterWithDataTensor:init
                                    updatesTensor:x
                                    indicesTensor:dst
                                             axis:0
                                             mode:MPSGraphScatterModeMax
                                             name:nil];
    MPSGraphTensor *ex =
        [g exponentWithTensor:sub(g, x, gth(g, mx, dst)) name:nil];
    MPSGraphTensor *den = sct(g, nil, ex, dst, @[ @(N), @(H) ]);
    return [g divisionWithPrimaryTensor:ex
                        secondaryTensor:gth(g, den, dst)
                                   name:nil];
}

static MPSGraphTensor *ph(MPSGraph *g, NSMutableArray *feeds,
                          NSMutableArray *types, MPSShape *shape,
                          MPSDataType dt)
{
    MPSGraphTensor *t = [g placeholderWithShape:shape dataType:dt name:nil];
    [feeds addObject:t];
    [types addObject:sht(shape, dt)];
    return t;
}

#define F32 MPSDataTypeFloat32
#define I32 MPSDataTypeInt32

// SpMM: Y = scatter_add(coef[e] * X[src[e]] -> dst[e]).
// Feeds: X[N, F], coef[E, 1], dst[E], src[E]. Target: Y[N, F].
static void build_spmm(gvs_bundle *b, uint32_t N, uint32_t E, uint32_t F)
{
    MPSGraph *g = [MPSGraph new];
    NSMutableArray *fe = [NSMutableArray array], *ty = [NSMutableArray array];
    MPSGraphTensor *x = ph(g, fe, ty, @[ @(N), @(F) ], F32);
    MPSGraphTensor *cf = ph(g, fe, ty, @[ @(E), @1 ], F32);
    MPSGraphTensor *dst = ph(g, fe, ty, @[ @(E) ], I32);
    MPSGraphTensor *src = ph(g, fe, ty, @[ @(E) ], I32);
    const uint32_t C = mpsg_chunks(E, 2ull * F * 4u);
    MPSGraphTensor *y = nil;
    for (uint32_t c = 0u; c < C; c++) {
        const uint32_t e0 = (uint32_t)((uint64_t)E * c / C);
        const uint32_t e1 = (uint32_t)((uint64_t)E * (c + 1u) / C);
        MPSGraphTensor *s = slc(g, src, e0, e1 - e0, E);
        MPSGraphTensor *d = slc(g, dst, e0, e1 - e0, E);
        MPSGraphTensor *m = mul(g, gth(g, x, s), slc(g, cf, e0, e1 - e0, E));
        y = sct(g, y, m, d, @[ @(N), @(F) ]);
    }
    bundle_compile(b, g, fe, ty, @[ y ]);
}

// SAGE: GELU(mean_agg(X) Wn^T + X Ws^T + bias).
// Feeds: X[N, F], invdeg[N, 1], Wn[F, F], Ws[F, F], bias[1, F], dst, src.
static void build_sage(gvs_bundle *b, uint32_t N, uint32_t E, uint32_t F)
{
    MPSGraph *g = [MPSGraph new];
    NSMutableArray *fe = [NSMutableArray array], *ty = [NSMutableArray array];
    MPSGraphTensor *x = ph(g, fe, ty, @[ @(N), @(F) ], F32);
    MPSGraphTensor *idg = ph(g, fe, ty, @[ @(N), @1 ], F32);
    MPSGraphTensor *wn = ph(g, fe, ty, @[ @(F), @(F) ], F32);
    MPSGraphTensor *ws = ph(g, fe, ty, @[ @(F), @(F) ], F32);
    MPSGraphTensor *bs = ph(g, fe, ty, @[ @1, @(F) ], F32);
    MPSGraphTensor *dst = ph(g, fe, ty, @[ @(E) ], I32);
    MPSGraphTensor *src = ph(g, fe, ty, @[ @(E) ], I32);
    const uint32_t C = mpsg_chunks(E, (uint64_t)F * 4u);
    MPSGraphTensor *ag = nil;
    for (uint32_t c = 0u; c < C; c++) {
        const uint32_t e0 = (uint32_t)((uint64_t)E * c / C);
        const uint32_t e1 = (uint32_t)((uint64_t)E * (c + 1u) / C);
        ag = sct(g, ag, gth(g, x, slc(g, src, e0, e1 - e0, E)),
                 slc(g, dst, e0, e1 - e0, E), @[ @(N), @(F) ]);
    }
    ag = mul(g, ag, idg);
    MPSGraphTensor *wnt = [g transposeTensor:wn dimension:0 withDimension:1
                                        name:nil];
    MPSGraphTensor *wst = [g transposeTensor:ws dimension:0 withDimension:1
                                        name:nil];
    MPSGraphTensor *h =
        add(g,
            [g matrixMultiplicationWithPrimaryTensor:ag
                                     secondaryTensor:wnt
                                                name:nil],
            [g matrixMultiplicationWithPrimaryTensor:x
                                     secondaryTensor:wst
                                                name:nil]);
    h = gelu_t(g, add(g, h, bs));
    bundle_compile(b, g, fe, ty, @[ h ]);
}

// GATv2 logits of one edge chunk: [n, H]; *z_out and *lz_out (optional)
// receive the [n, H * D] pre-activation and its LeakyReLU.
static MPSGraphTensor *gat_logits(MPSGraph *g, MPSGraphTensor *q,
                                  MPSGraphTensor *k, MPSGraphTensor *a,
                                  MPSGraphTensor *d, MPSGraphTensor *s,
                                  uint32_t n, uint32_t H, uint32_t D,
                                  MPSGraphTensor **z_out,
                                  MPSGraphTensor **lz_out)
{
    MPSGraphTensor *z = add(g, gth(g, q, d), gth(g, k, s));
    MPSGraphTensor *lz = [g leakyReLUWithTensor:z alpha:GVS_SLOPE name:nil];
    if (z_out != NULL) *z_out = z;
    if (lz_out != NULL) *lz_out = lz;
    return head_sum(g, mul(g, lz, a), n, H, D);
}

// GATv2 forward. Feeds: Q, K, V[N, H * D], a[1, H * D], dst, src.
// Target: out[N, H * D].
static void build_gatf(gvs_bundle *b, uint32_t N, uint32_t E, uint32_t H,
                       uint32_t D)
{
    const uint32_t HD = H * D;
    MPSGraph *g = [MPSGraph new];
    NSMutableArray *fe = [NSMutableArray array], *ty = [NSMutableArray array];
    MPSGraphTensor *q = ph(g, fe, ty, @[ @(N), @(HD) ], F32);
    MPSGraphTensor *k = ph(g, fe, ty, @[ @(N), @(HD) ], F32);
    MPSGraphTensor *v = ph(g, fe, ty, @[ @(N), @(HD) ], F32);
    MPSGraphTensor *a = ph(g, fe, ty, @[ @1, @(HD) ], F32);
    MPSGraphTensor *dst = ph(g, fe, ty, @[ @(E) ], I32);
    MPSGraphTensor *src = ph(g, fe, ty, @[ @(E) ], I32);
    const uint32_t C = mpsg_chunks(E, 4ull * HD * 4u);
    NSMutableArray<MPSGraphTensor *> *parts = [NSMutableArray array];
    for (uint32_t c = 0u; c < C; c++) {
        const uint32_t e0 = (uint32_t)((uint64_t)E * c / C);
        const uint32_t e1 = (uint32_t)((uint64_t)E * (c + 1u) / C);
        [parts addObject:gat_logits(g, q, k, a, slc(g, dst, e0, e1 - e0, E),
                                    slc(g, src, e0, e1 - e0, E), e1 - e0, H,
                                    D, NULL, NULL)];
    }
    MPSGraphTensor *lg =
        C == 1u ? parts[0] : [g concatTensors:parts dimension:0 name:nil];
    MPSGraphTensor *al = seg_softmax(g, lg, dst, N, H);
    MPSGraphTensor *out = nil;
    for (uint32_t c = 0u; c < C; c++) {
        const uint32_t e0 = (uint32_t)((uint64_t)E * c / C);
        const uint32_t e1 = (uint32_t)((uint64_t)E * (c + 1u) / C);
        MPSGraphTensor *w =
            head_scale(g, slc(g, al, e0, e1 - e0, E),
                       gth(g, v, slc(g, src, e0, e1 - e0, E)), e1 - e0, H, D);
        out = sct(g, out, w, slc(g, dst, e0, e1 - e0, E), @[ @(N), @(HD) ]);
    }
    bundle_compile(b, g, fe, ty, @[ out ]);
}

// GATv2 backward from the saved row statistics, the same formula ours
// evaluates: alpha = exp(logit - lse), delta = <dout, out>,
// ds = alpha (<dout, V_j> - delta), dV_j += alpha dout_i,
// dQ_i, dK_j += ds a LeakyReLU'(z), da += ds LeakyReLU(z).
// Feeds: Q, K, V, a, out, lse[N, H], dout, dst, src.
// Targets: dQ, dK, dV[N, H * D], da[1, H * D].
static void build_gatb(gvs_bundle *b, uint32_t N, uint32_t E, uint32_t H,
                       uint32_t D)
{
    const uint32_t HD = H * D;
    MPSGraph *g = [MPSGraph new];
    NSMutableArray *fe = [NSMutableArray array], *ty = [NSMutableArray array];
    MPSGraphTensor *q = ph(g, fe, ty, @[ @(N), @(HD) ], F32);
    MPSGraphTensor *k = ph(g, fe, ty, @[ @(N), @(HD) ], F32);
    MPSGraphTensor *v = ph(g, fe, ty, @[ @(N), @(HD) ], F32);
    MPSGraphTensor *a = ph(g, fe, ty, @[ @1, @(HD) ], F32);
    MPSGraphTensor *o = ph(g, fe, ty, @[ @(N), @(HD) ], F32);
    MPSGraphTensor *lse = ph(g, fe, ty, @[ @(N), @(H) ], F32);
    MPSGraphTensor *dout = ph(g, fe, ty, @[ @(N), @(HD) ], F32);
    MPSGraphTensor *dst = ph(g, fe, ty, @[ @(E) ], I32);
    MPSGraphTensor *src = ph(g, fe, ty, @[ @(E) ], I32);
    MPSGraphTensor *delta = head_sum(g, mul(g, dout, o), N, H, D);
    MPSGraphTensor *one = [g constantWithScalar:1.0 dataType:F32];
    MPSGraphTensor *slope = [g constantWithScalar:GVS_SLOPE dataType:F32];
    MPSGraphTensor *zero = [g constantWithScalar:0.0 dataType:F32];
    const uint32_t C = mpsg_chunks(E, 8ull * HD * 4u);
    MPSGraphTensor *dq = nil, *dk = nil, *dv = nil, *da = nil;
    MPSShape *nhd = @[ @(N), @(HD) ];
    for (uint32_t c = 0u; c < C; c++) {
        const uint32_t e0 = (uint32_t)((uint64_t)E * c / C);
        const uint32_t e1 = (uint32_t)((uint64_t)E * (c + 1u) / C);
        const uint32_t n = e1 - e0;
        MPSGraphTensor *d = slc(g, dst, e0, n, E), *s = slc(g, src, e0, n, E);
        MPSGraphTensor *z = nil, *lz = nil;
        MPSGraphTensor *lg = gat_logits(g, q, k, a, d, s, n, H, D, &z, &lz);
        MPSGraphTensor *al =
            [g exponentWithTensor:sub(g, lg, gth(g, lse, d)) name:nil];
        MPSGraphTensor *dg = gth(g, dout, d);
        MPSGraphTensor *dal = head_sum(g, mul(g, dg, gth(g, v, s)), n, H, D);
        MPSGraphTensor *ds = mul(g, al, sub(g, dal, gth(g, delta, d)));
        dv = sct(g, dv, head_scale(g, al, dg, n, H, D), s, nhd);
        MPSGraphTensor *gz = [g
            selectWithPredicateTensor:[g greaterThanWithPrimaryTensor:z
                                                      secondaryTensor:zero
                                                                 name:nil]
                  truePredicateTensor:one
                 falsePredicateTensor:slope
                                 name:nil];
        MPSGraphTensor *t = head_scale(g, ds, mul(g, gz, a), n, H, D);
        dq = sct(g, dq, t, d, nhd);
        dk = sct(g, dk, t, s, nhd);
        MPSGraphTensor *dap = [g reductionSumWithTensor:head_scale(g, ds, lz,
                                                                   n, H, D)
                                                   axis:0
                                                   name:nil];
        da = da == nil ? dap : add(g, da, dap);
    }
    bundle_compile(b, g, fe, ty, @[ dq, dk, dv, da ]);
}

// SDDMM. Feeds: Q, K[N, H * D], dst, src. Target: out[E, H].
static void build_sddmm(gvs_bundle *b, uint32_t N, uint32_t E, uint32_t H,
                        uint32_t D, float scale)
{
    const uint32_t HD = H * D;
    MPSGraph *g = [MPSGraph new];
    NSMutableArray *fe = [NSMutableArray array], *ty = [NSMutableArray array];
    MPSGraphTensor *q = ph(g, fe, ty, @[ @(N), @(HD) ], F32);
    MPSGraphTensor *k = ph(g, fe, ty, @[ @(N), @(HD) ], F32);
    MPSGraphTensor *dst = ph(g, fe, ty, @[ @(E) ], I32);
    MPSGraphTensor *src = ph(g, fe, ty, @[ @(E) ], I32);
    MPSGraphTensor *sc = [g constantWithScalar:scale dataType:F32];
    const uint32_t C = mpsg_chunks(E, 3ull * HD * 4u);
    NSMutableArray<MPSGraphTensor *> *parts = [NSMutableArray array];
    for (uint32_t c = 0u; c < C; c++) {
        const uint32_t e0 = (uint32_t)((uint64_t)E * c / C);
        const uint32_t e1 = (uint32_t)((uint64_t)E * (c + 1u) / C);
        MPSGraphTensor *p =
            mul(g, gth(g, q, slc(g, dst, e0, e1 - e0, E)),
                gth(g, k, slc(g, src, e0, e1 - e0, E)));
        [parts addObject:mul(g, head_sum(g, p, e1 - e0, H, D), sc)];
    }
    MPSGraphTensor *out =
        C == 1u ? parts[0] : [g concatTensors:parts dimension:0 name:nil];
    bundle_compile(b, g, fe, ty, @[ out ]);
}

// Edge softmax. Feeds: logits[E, H], dst. Target: alpha[E, H].
static void build_sm(gvs_bundle *b, uint32_t N, uint32_t E, uint32_t H)
{
    MPSGraph *g = [MPSGraph new];
    NSMutableArray *fe = [NSMutableArray array], *ty = [NSMutableArray array];
    MPSGraphTensor *x = ph(g, fe, ty, @[ @(E), @(H) ], F32);
    MPSGraphTensor *dst = ph(g, fe, ty, @[ @(E) ], I32);
    bundle_compile(b, g, fe, ty, @[ seg_softmax(g, x, dst, N, H) ]);
}

// ---------------------------------------------------------------------------
// Case state: one input set copied to each side, ours on the engine's shared
// buffers, the CPU baselines on host arrays, MPSGraph on its own buffers.
// ---------------------------------------------------------------------------

typedef struct gvs_state {
    gvs_kind kind;
    gvs_cand base_cand;
    uint32_t N, E, F, H, D;
    float scale;
    uint32_t n_in, n_out;
    size_t in_len[GVS_MAX_IN];
    size_t out_len[4];
    gvs_graph g;
    uint32_t *dst;
    bm_gnn_graph *og;
    bm_gpu_gnn *eng;
    bm_gnn_spmm_params p_spmm;
    bm_gnn_sage_params p_sage;
    bm_gnn_gat_params p_gat;
    bm_gnn_sddmm_params p_sddmm;
    bm_gnn_softmax_params p_sm;
    id<MTLBuffer> o_in[GVS_MAX_IN];
    id<MTLBuffer> o_out[4];
    float *b_in[GVS_MAX_IN];
    float *b_out[4];
    float *b_coef;
    float *b_scr;
    float *b_ag;
    float *b_delta;
    double *b_dat;
    float *b_xcm, *b_ycm;
    long *b_rpl;
    int *b_cii;
    sparse_matrix_float sb;
    int has_sb;
    int has_mpsg;
    id<MTLBuffer> m_in[GVS_MAX_IN];
    id<MTLBuffer> m_out[4];
    id<MTLBuffer> m_coef, m_dst, m_src;
    gvs_bundle bun;
    gvs_args args;
} gvs_state;

static const char *gvs_cand_name(gvs_kind k, gvs_cand c)
{
    switch (c) {
    case GC_GCD: return k == GK_SAGE ? "10c.gcd+sgemm" : "10c.gcd";
    case GC_ACCEL:
        if (k == GK_SPMM) return "accel.sblas";
        if (k == GK_SAGE) return "accel.sblas+sgemm";
        if (k == GK_SDDMM) return "10c.gcd+vdsp";
        return "10c.gcd+vforce";
    case GC_ACCEL2: return "accel.smul";
    case GC_MPSG_L1: return "mpsg.l1.ev";
    case GC_MPSG_L0: return "mpsg.l0.ev";
    case GC_MPSG_EX_L1: return "mpsg.exl1.ev";
    case GC_MPSG_EX_L0: return "mpsg.exl0.ev";
    }
    return "unknown";
}

static void gvs_release(void *p)
{
    gvs_state *st = (gvs_state *)p;
    if (st == NULL) return;
    @autoreleasepool {
        if (st->eng != NULL) bm_gpu_gnn_free(st->eng);
        bm_gnn_graph_free(st->og);
        if (st->has_sb) sparse_matrix_destroy(st->sb);
        free(st->g.rp);
        free(st->g.ci);
        free(st->g.trp);
        free(st->g.tci);
        free(st->g.teid);
        free(st->dst);
        for (uint32_t i = 0u; i < GVS_MAX_IN; i++) {
            free(st->b_in[i]);
            st->o_in[i] = nil;
            st->m_in[i] = nil;
        }
        for (uint32_t i = 0u; i < 4u; i++) {
            free(st->b_out[i]);
            st->o_out[i] = nil;
            st->m_out[i] = nil;
        }
        free(st->b_coef);
        free(st->b_scr);
        free(st->b_ag);
        free(st->b_delta);
        free(st->b_dat);
        free(st->b_xcm);
        free(st->b_ycm);
        free(st->b_rpl);
        free(st->b_cii);
        st->m_coef = nil;
        st->m_dst = nil;
        st->m_src = nil;
        st->bun = (gvs_bundle){0};
        st->args = (gvs_args){0};
        free(st);
    }
}

#define BR(x) ((__bridge void *)(x))

static bm_status run_ours(gvs_state *st)
{
    id<MTLBuffer> __strong *i = st->o_in, *o = st->o_out;
    switch (st->kind) {
    case GK_SPMM:
        return bm_gpu_gnn_spmm_f32(st->eng, st->og, BR(i[0]), NULL, BR(o[0]),
                                   &st->p_spmm, NULL);
    case GK_SAGE:
        return bm_gpu_gnn_sage_f32(st->eng, st->og, BR(i[0]), NULL, BR(i[1]),
                                   BR(i[2]), BR(i[3]), BR(o[0]), &st->p_sage,
                                   NULL);
    case GK_GATF:
        return bm_gpu_gnn_gatv2_fwd_f32(st->eng, st->og, BR(i[0]), BR(i[1]),
                                        BR(i[2]), BR(i[3]), BR(o[0]), NULL,
                                        NULL, &st->p_gat, NULL);
    case GK_GATB:
        return bm_gpu_gnn_gatv2_bwd_f32(
            st->eng, st->og, BR(i[0]), BR(i[1]), BR(i[2]), BR(i[3]), BR(i[4]),
            BR(i[5]), BR(i[6]), BR(o[0]), BR(o[1]), BR(o[2]), BR(o[3]),
            &st->p_gat, NULL);
    case GK_SDDMM:
        return bm_gpu_gnn_sddmm_f32(st->eng, st->og, BR(i[0]), BR(i[1]),
                                    BR(o[0]), &st->p_sddmm, NULL);
    case GK_SM:
        return bm_gpu_gnn_edge_softmax_f32(st->eng, st->og, BR(i[0]),
                                           BR(o[0]), NULL, &st->p_sm, NULL);
    }
    return BM_ERR_ARG;
}

static bm_status run_base(gvs_state *st, gvs_cand c)
{
    if (is_mpsg(c)) {
        @autoreleasepool {
            MPSCommandBuffer *mcb =
                [MPSCommandBuffer commandBufferFromCommandQueue:g_gvs_q];
            if (mcb == nil) return BM_ERR_METAL;
            bm_status es = bundle_encode(mcb, &st->bun, &st->args, c);
            if (es != BM_OK) return es;
            return wait_mps_cb(mcb);
        }
    }
    const gvs_graph *g = &st->g;
    float **in = st->b_in, **out = st->b_out;
    const uint32_t N = st->N, F = st->F, H = st->H, D = st->D;
    switch (st->kind) {
    case GK_SPMM:
        if (c == GC_GCD) {
            gcd_spmm(g, st->b_coef, in[0], F, out[0]);
        } else if (c == GC_ACCEL) {
            memset(out[0], 0, (size_t)N * F * sizeof(float));
            if (sparse_matrix_product_dense_float(
                    CblasRowMajor, CblasNoTrans, (sparse_dimension)F, 1.0f,
                    st->sb, in[0], (sparse_stride)F, out[0],
                    (sparse_stride)F) != SPARSE_SUCCESS) {
                return BM_ERR_UNSUPPORTED;
            }
        } else {
            SparseMatrix_Float A = {
                .structure = {.rowCount = (int)N,
                              .columnCount = (int)N,
                              .columnStarts = st->b_rpl,
                              .rowIndices = st->b_cii,
                              .attributes = {.transpose = true,
                                             .kind = SparseOrdinary},
                              .blockSize = 1},
                .data = st->b_coef};
            DenseMatrix_Float X = {.rowCount = (int)N,
                                   .columnCount = (int)F,
                                   .columnStride = (int)N,
                                   .attributes = {0},
                                   .data = st->b_xcm};
            DenseMatrix_Float Y = {.rowCount = (int)N,
                                   .columnCount = (int)F,
                                   .columnStride = (int)N,
                                   .attributes = {0},
                                   .data = st->b_ycm};
            SparseMultiply(A, X, Y);
        }
        return BM_OK;
    case GK_SAGE:
        if (c == GC_GCD) {
            gcd_mean_agg(g, st->b_coef, in[0], F, st->b_ag);
        } else {
            memset(st->b_ag, 0, (size_t)N * F * sizeof(float));
            if (sparse_matrix_product_dense_float(
                    CblasRowMajor, CblasNoTrans, (sparse_dimension)F, 1.0f,
                    st->sb, in[0], (sparse_stride)F, st->b_ag,
                    (sparse_stride)F) != SPARSE_SUCCESS) {
                return BM_ERR_UNSUPPORTED;
            }
        }
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, (int)N, (int)F,
                    (int)F, 1.0f, st->b_ag, (int)F, in[1], (int)F, 0.0f,
                    out[0], (int)F);
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, (int)N, (int)F,
                    (int)F, 1.0f, in[0], (int)F, in[2], (int)F, 1.0f, out[0],
                    (int)F);
        gcd_bias_gelu(N, F, in[3], out[0]);
        return BM_OK;
    case GK_GATF:
        if (c == GC_GCD) {
            gcd_gatf(g, in[0], in[1], in[2], in[3], H, D, out[0]);
        } else {
            vf_gatf(g, in[0], in[1], in[2], in[3], H, D, st->b_scr, out[0]);
        }
        return BM_OK;
    case GK_GATB:
        if (c == GC_GCD) {
            gcd_gatb(g, in[0], in[1], in[2], in[3], in[4], in[5], in[6], H, D,
                     st->b_delta, st->b_dat, out[0], out[1], out[2], out[3]);
        } else {
            vf_gatb(g, in[0], in[1], in[2], in[3], in[4], in[5], in[6], H, D,
                    st->b_scr, st->b_delta, st->b_dat, out[0], out[1], out[2],
                    out[3]);
        }
        return BM_OK;
    case GK_SDDMM:
        if (c == GC_GCD) {
            gcd_sddmm(g, in[0], in[1], H, D, st->scale, out[0]);
        } else {
            vd_sddmm(g, in[0], in[1], H, D, st->scale, out[0]);
        }
        return BM_OK;
    case GK_SM: gcd_sm(g, in[0], H, c == GC_ACCEL, out[0]); return BM_OK;
    }
    return BM_ERR_ARG;
}

static bm_status gvs_sample(void *state, int side, uint32_t calls,
                            uint64_t *ns)
{
    gvs_state *st = (gvs_state *)state;
    const uint64_t t0 = bm_cpu_now_ns();
    for (uint32_t i = 0u; i < calls; i++) {
        bm_status rc =
            side == VS_OURS ? run_ours(st) : run_base(st, st->base_cand);
        if (rc != BM_OK) return rc;
    }
    *ns = bm_cpu_now_ns() - t0;
    return BM_OK;
}

static const char *const gvs_out_names[6][4] = {
    {"y", "", "", ""},          {"y", "", "", ""},
    {"out", "", "", ""},        {"dq", "dk", "dv", "da"},
    {"out", "", "", ""},        {"alpha", "", "", ""},
};

// Every output element against the pure-double reference: rel_l2 within
// 1e-5 (1e-4 for the backward), each |error| within 1e-4 (1e-3) of
// max(1, max |ref|), and all finite.
static void gvs_verify(const gvs_state *st, float *const o[4],
                       double *const r[4], int *pass, char *desc, size_t dsz)
{
    const double tr = st->kind == GK_GATB ? 1e-4 : 1e-5;
    const double ta = st->kind == GK_GATB ? 1e-3 : 1e-4;
    int ok = 1;
    size_t pos = 0u, n = 0u;
    desc[0] = '\0';
    for (uint32_t k = 0u; k < st->n_out; k++) {
        int p = 0;
        double rel = 0.0, mx = 0.0;
        check_f32(o[k], r[k], st->out_len[k], tr, ta, &p, &rel, &mx);
        ok = ok && p;
        n += st->out_len[k];
        if (pos + 40u < dsz) {
            int w = snprintf(desc + pos, dsz - pos, "%s%s rel_l2=%.2e max=%.2e",
                             k > 0u ? " " : "", gvs_out_names[st->kind][k],
                             rel, mx);
            if (w > 0) pos += (size_t)w;
        }
    }
    if (pos + 24u < dsz) {
        snprintf(desc + pos, dsz - pos, " vs f64 (all %zu)", n);
    }
    *pass = ok;
}

static void gvs_base_outs(gvs_state *st, gvs_cand c, float *o[4])
{
    for (uint32_t k = 0u; k < 4u; k++) {
        o[k] = k < st->n_out ? (is_mpsg(c) ? (float *)st->m_out[k].contents
                                           : st->b_out[k])
                             : NULL;
    }
    if (st->kind == GK_SPMM && c == GC_ACCEL2) {
        const size_t N = st->N, F = st->F;
        for (size_t i = 0u; i < N; i++) {
            for (size_t f = 0u; f < F; f++) {
                st->b_out[0][i * F + f] = st->b_ycm[f * N + i];
            }
        }
    }
}

// Parses request into the kind and its dimensions.
static bm_status gvs_parse(const vs_request *rq, gvs_kind *kind, uint32_t *N,
                           uint32_t *E, uint32_t *F, uint32_t *H, uint32_t *D,
                           char *message, size_t message_size)
{
    static const struct {
        const char *name;
        gvs_kind kind;
        int dims;
    } tab[] = {
        {"gnn.hetero.spmm_gcn.f32", GK_SPMM, 3},
        {"gpu.gnn.sage_layer.f32", GK_SAGE, 3},
        {"gpu.gnn.gatv2_fwd.f32", GK_GATF, 4},
        {"gpu.gnn.gatv2_bwd.f32", GK_GATB, 4},
        {"gnn.hetero.sddmm.f32", GK_SDDMM, 4},
        {"gpu.gnn.edge_softmax.f32", GK_SM, 3},
    };
    int t = -1;
    for (int i = 0; i < 6; i++) {
        if (strcmp(rq->name, tab[i].name) == 0) t = i;
    }
    if (t < 0) {
        snprintf(message, message_size, "unknown gnn case: %s", rq->name);
        return BM_ERR_ARG;
    }
    const int want = tab[t].dims;
    const char *form = want == 4 ? "NxExHxD" : (tab[t].kind == GK_SM ? "NxExH"
                                                                     : "NxExF");
    if (rq->dim_count != want) {
        snprintf(message, message_size, "expected %d dims: %s", want, form);
        return BM_ERR_ARG;
    }
    for (int i = 0; i < want; i++) {
        if (rq->dims[i] == 0u || rq->dims[i] > 0xFFFFFFFFull) {
            snprintf(message, message_size, "dims must be in [1, 2^32): %s",
                     form);
            return BM_ERR_ARG;
        }
    }
    *kind = tab[t].kind;
    *N = (uint32_t)rq->dims[0];
    *E = (uint32_t)rq->dims[1];
    *F = *H = *D = 1u;
    if (*kind == GK_SPMM || *kind == GK_SAGE) {
        *F = (uint32_t)rq->dims[2];
    } else if (*kind == GK_SM) {
        *H = (uint32_t)rq->dims[2];
    } else {
        *H = (uint32_t)rq->dims[2];
        *D = (uint32_t)rq->dims[3];
    }
    const uint64_t m = *E / (2ull * *N);
    if (m == 0u || (uint64_t)*E != 2ull * m * *N || *N <= 2u * m + 1u ||
        *N > BM_GNN_MAX_NODES || *E > BM_GNN_MAX_EDGES) {
        snprintf(message, message_size,
                 "Barabasi-Albert graph needs E = 2 m N with m >= 1 and "
                 "N > 2 m + 1");
        return BM_ERR_ARG;
    }
    if ((*kind == GK_SPMM && *F > BM_GNN_MAX_FEAT) ||
        (*kind == GK_SAGE && *F > BM_GNN_MAX_DENSE_FEAT) ||
        *H > BM_GNN_MAX_HEADS || *D > BM_GNN_MAX_HEAD_DIM) {
        snprintf(message, message_size,
                 "F <= %u (SAGE %u), H <= %u, D <= %u", BM_GNN_MAX_FEAT,
                 BM_GNN_MAX_DENSE_FEAT, BM_GNN_MAX_HEADS, BM_GNN_MAX_HEAD_DIM);
        return BM_ERR_RANGE;
    }
    return BM_OK;
}

// Bytes of the transient [E, *] tensors of one MPSGraph chunk, and of the
// [E, H] tensors that stay whole. The GATv2 graphs gather Q, K, V and dout
// for every chunk before the scatter chain consumes them, so their
// footprint follows the whole edge set: 29 642 x 948 544 x 8 x 64 peaked at
// 9.9 GB with 15 chunks. Those two are charged 0.6 of the uncapped total.
static uint64_t mpsg_bytes(gvs_kind k, uint64_t N, uint64_t E, uint64_t F,
                           uint64_t H, uint64_t D)
{
    const uint64_t HD = H * D;
    uint64_t per_edge = 0u, whole = 0u;
    switch (k) {
    case GK_SPMM: per_edge = 2u * F * 4u; break;
    case GK_SAGE: per_edge = F * 4u; whole = 3u * N * F * 4u; break;
    case GK_GATF: per_edge = 4u * HD * 4u; whole = 6u * E * H * 4u; break;
    case GK_GATB: per_edge = 8u * HD * 4u; whole = 2u * N * HD * 4u; break;
    case GK_SDDMM: per_edge = 3u * HD * 4u; whole = 2u * E * H * 4u; break;
    case GK_SM: per_edge = 0u; whole = 6u * E * H * 4u; break;
    }
    uint64_t chunk = E * per_edge;
    if (k == GK_GATF || k == GK_GATB) return chunk / 5u * 3u + whole;
    if (chunk > GVS_MPSG_CHUNK) chunk = GVS_MPSG_CHUNK;
    return 2u * chunk + whole;
}

static bm_status gvs_alloc_sides(gvs_state *st)
{
    for (uint32_t i = 0u; i < st->n_in; i++) {
        const size_t b = st->in_len[i] * sizeof(float);
        st->b_in[i] = (float *)malloc(b > 0u ? b : 4u);
        st->o_in[i] = alloc_shared(b);
        if (st->b_in[i] == NULL || st->o_in[i] == nil) return BM_ERR_MEMORY;
    }
    for (uint32_t i = 0u; i < st->n_out; i++) {
        const size_t b = st->out_len[i] * sizeof(float);
        st->b_out[i] = (float *)malloc(b > 0u ? b : 4u);
        st->o_out[i] = alloc_shared(b);
        if (st->b_out[i] == NULL || st->o_out[i] == nil) return BM_ERR_MEMORY;
    }
    return BM_OK;
}

// Fills the inputs with seeded values sized so that every case stays in the
// well-conditioned range: logits of order 1, weights scaled by 1/sqrt(fan-in).
static void gvs_fill(gvs_state *st, uint64_t seed)
{
    uint64_t s = seed;
    const double wsc = 1.0 / sqrt((double)st->F), asc = 1.0 / sqrt((double)st->D);
    for (uint32_t i = 0u; i < st->n_in; i++) {
        double sc = 1.0;
        if (st->kind == GK_SAGE && (i == 1u || i == 2u)) sc = wsc;
        if ((st->kind == GK_GATF || st->kind == GK_GATB) && i == 3u) sc = asc;
        if (st->kind == GK_SM) sc = 4.0;
        if (st->kind == GK_SAGE && i == 3u) sc = 0.1;
        for (size_t e = 0u; e < st->in_len[i]; e++) {
            st->b_in[i][e] = (float)(sc * (double)rng_symf(&s));
        }
    }
}

// Accelerate's Sparse BLAS copy of the graph with row i scaled by rowv[i]
// (SAGE) or edge e by edgev[e] (SpMM).
static int gvs_build_sblas(gvs_state *st, const float *edgev,
                           const float *rowv)
{
    const gvs_graph *g = &st->g;
    sparse_matrix_float A = sparse_matrix_create_float(
        (sparse_dimension)st->N, (sparse_dimension)st->N);
    sparse_index *jb =
        (sparse_index *)malloc(((size_t)g->maxdeg + 1u) * sizeof(sparse_index));
    float *vb = (float *)malloc(((size_t)g->maxdeg + 1u) * sizeof(float));
    if (A == NULL || jb == NULL || vb == NULL) {
        if (A != NULL) sparse_matrix_destroy(A);
        free(jb);
        free(vb);
        return 0;
    }
    int ok = 1;
    for (uint32_t i = 0u; i < st->N && ok; i++) {
        const uint32_t e0 = g->rp[i], n = g->rp[i + 1u] - e0;
        if (n == 0u) continue;
        for (uint32_t t = 0u; t < n; t++) {
            jb[t] = (sparse_index)g->ci[e0 + t];
            vb[t] = edgev != NULL ? edgev[e0 + t] : rowv[i];
        }
        ok = sparse_insert_row_float(A, (sparse_index)i, (sparse_dimension)n,
                                     vb, jb) == SPARSE_SUCCESS;
    }
    free(jb);
    free(vb);
    if (!ok || sparse_commit(A) != SPARSE_SUCCESS) {
        sparse_matrix_destroy(A);
        return 0;
    }
    st->sb = A;
    st->has_sb = 1;
    return 1;
}

static bm_status gvs_base_setup(gvs_state *st)
{
    const gvs_graph *g = &st->g;
    const uint32_t N = st->N, E = st->E, F = st->F, H = st->H;
    const size_t HD = (size_t)st->H * st->D;
    switch (st->kind) {
    case GK_SPMM:
        st->b_coef = (float *)malloc((size_t)E * sizeof(float) + 4u);
        st->b_rpl = (long *)malloc(((size_t)N + 1u) * sizeof(long));
        st->b_cii = (int *)malloc((size_t)E * sizeof(int) + 4u);
        st->b_xcm = (float *)malloc((size_t)N * F * sizeof(float));
        st->b_ycm = (float *)malloc((size_t)N * F * sizeof(float));
        if (st->b_coef == NULL || st->b_rpl == NULL || st->b_cii == NULL ||
            st->b_xcm == NULL || st->b_ycm == NULL) {
            return BM_ERR_MEMORY;
        }
        for (uint32_t i = 0u; i <= N; i++) st->b_rpl[i] = (long)g->rp[i];
        for (uint32_t i = 0u; i < N; i++) {
            const double di = dinv_d(g, i);
            for (uint32_t e = g->rp[i]; e < g->rp[i + 1u]; e++) {
                st->b_coef[e] = (float)(di * dinv_d(g, g->ci[e]));
                st->b_cii[e] = (int)g->ci[e];
            }
        }
        for (size_t i = 0u; i < N; i++) {
            for (size_t f = 0u; f < F; f++) {
                st->b_xcm[f * N + i] = st->b_in[0][i * F + f];
            }
        }
        gvs_build_sblas(st, st->b_coef, NULL);
        return BM_OK;
    case GK_SAGE:
        st->b_coef = (float *)malloc((size_t)N * sizeof(float));
        st->b_ag = (float *)malloc((size_t)N * F * sizeof(float));
        if (st->b_coef == NULL || st->b_ag == NULL) return BM_ERR_MEMORY;
        for (uint32_t i = 0u; i < N; i++) {
            const uint32_t d = g->rp[i + 1u] - g->rp[i];
            st->b_coef[i] = d > 0u ? (float)(1.0 / (double)d) : 0.0f;
        }
        gvs_build_sblas(st, NULL, st->b_coef);
        return BM_OK;
    case GK_GATF:
    case GK_GATB:
        st->b_scr = (float *)malloc((size_t)GVS_THREADS * (g->maxdeg + 1u) *
                                    sizeof(float));
        if (st->b_scr == NULL) return BM_ERR_MEMORY;
        if (st->kind == GK_GATB) {
            st->b_delta = (float *)malloc((size_t)N * H * sizeof(float));
            st->b_dat = (double *)malloc((size_t)GVS_THREADS * HD *
                                         sizeof(double));
            if (st->b_delta == NULL || st->b_dat == NULL) return BM_ERR_MEMORY;
        }
        return BM_OK;
    case GK_SDDMM:
    case GK_SM: return BM_OK;
    }
    return BM_ERR_ARG;
}

static bm_status gvs_mpsg_setup(gvs_state *st)
{
    const uint32_t N = st->N, E = st->E, F = st->F, H = st->H, D = st->D;
    const uint32_t HD = H * D;
    for (uint32_t i = 0u; i < st->n_in; i++) {
        st->m_in[i] = alloc_shared(st->in_len[i] * sizeof(float));
        if (st->m_in[i] == nil) return BM_ERR_MEMORY;
        memcpy(st->m_in[i].contents, st->b_in[i],
               st->in_len[i] * sizeof(float));
    }
    for (uint32_t i = 0u; i < st->n_out; i++) {
        st->m_out[i] = alloc_shared(st->out_len[i] * sizeof(float));
        if (st->m_out[i] == nil) return BM_ERR_MEMORY;
    }
    st->m_dst = alloc_shared((size_t)E * 4u);
    st->m_src = alloc_shared((size_t)E * 4u);
    if (st->m_dst == nil || st->m_src == nil) return BM_ERR_MEMORY;
    memcpy(st->m_dst.contents, st->dst, (size_t)E * 4u);
    memcpy(st->m_src.contents, st->g.ci, (size_t)E * 4u);
    if (st->kind == GK_SPMM || st->kind == GK_SAGE) {
        const size_t n = st->kind == GK_SPMM ? E : N;
        st->m_coef = alloc_shared(n * sizeof(float));
        if (st->m_coef == nil) return BM_ERR_MEMORY;
        memcpy(st->m_coef.contents, st->b_coef, n * sizeof(float));
    }
    MPSGraphTensorData *dd = td(st->m_dst, @[ @(E) ], I32);
    MPSGraphTensorData *ds = td(st->m_src, @[ @(E) ], I32);
    id<MTLBuffer> __strong *mi = st->m_in, *mo = st->m_out;
    NSArray<MPSGraphTensorData *> *ins = nil, *outs = nil;
    switch (st->kind) {
    case GK_SPMM:
        build_spmm(&st->bun, N, E, F);
        ins = @[
            td(mi[0], @[ @(N), @(F) ], F32), td(st->m_coef, @[ @(E), @1 ], F32),
            dd, ds
        ];
        outs = @[ td(mo[0], @[ @(N), @(F) ], F32) ];
        break;
    case GK_SAGE:
        build_sage(&st->bun, N, E, F);
        ins = @[
            td(mi[0], @[ @(N), @(F) ], F32), td(st->m_coef, @[ @(N), @1 ], F32),
            td(mi[1], @[ @(F), @(F) ], F32), td(mi[2], @[ @(F), @(F) ], F32),
            td(mi[3], @[ @1, @(F) ], F32), dd, ds
        ];
        outs = @[ td(mo[0], @[ @(N), @(F) ], F32) ];
        break;
    case GK_GATF:
        build_gatf(&st->bun, N, E, H, D);
        ins = @[
            td(mi[0], @[ @(N), @(HD) ], F32), td(mi[1], @[ @(N), @(HD) ], F32),
            td(mi[2], @[ @(N), @(HD) ], F32), td(mi[3], @[ @1, @(HD) ], F32),
            dd, ds
        ];
        outs = @[ td(mo[0], @[ @(N), @(HD) ], F32) ];
        break;
    case GK_GATB:
        build_gatb(&st->bun, N, E, H, D);
        ins = @[
            td(mi[0], @[ @(N), @(HD) ], F32), td(mi[1], @[ @(N), @(HD) ], F32),
            td(mi[2], @[ @(N), @(HD) ], F32), td(mi[3], @[ @1, @(HD) ], F32),
            td(mi[4], @[ @(N), @(HD) ], F32), td(mi[5], @[ @(N), @(H) ], F32),
            td(mi[6], @[ @(N), @(HD) ], F32), dd, ds
        ];
        outs = @[
            td(mo[0], @[ @(N), @(HD) ], F32), td(mo[1], @[ @(N), @(HD) ], F32),
            td(mo[2], @[ @(N), @(HD) ], F32), td(mo[3], @[ @1, @(HD) ], F32)
        ];
        break;
    case GK_SDDMM:
        build_sddmm(&st->bun, N, E, H, D, st->scale);
        ins = @[
            td(mi[0], @[ @(N), @(HD) ], F32), td(mi[1], @[ @(N), @(HD) ], F32),
            dd, ds
        ];
        outs = @[ td(mo[0], @[ @(E), @(H) ], F32) ];
        break;
    case GK_SM:
        build_sm(&st->bun, N, E, H);
        ins = @[ td(mi[0], @[ @(E), @(H) ], F32), dd ];
        outs = @[ td(mo[0], @[ @(E), @(H) ], F32) ];
        break;
    }
    bundle_args(&st->bun, ins, outs, &st->args);
    return BM_OK;
}

static bm_status gvs_refs(gvs_state *st, double *ref[4])
{
    const gvs_graph *g = &st->g;
    float **in = st->b_in;
    const uint32_t N = st->N, H = st->H, D = st->D;
    const size_t HD = (size_t)H * D;
    atomic_int oom = 0;
    switch (st->kind) {
    case GK_SPMM: ref_spmm(g, in[0], st->F, ref[0]); break;
    case GK_SAGE:
        ref_sage(g, in[0], in[1], in[2], in[3], st->F, ref[0], &oom);
        break;
    case GK_GATF:
    case GK_GATB: {
        double *fo = st->kind == GK_GATF
                         ? ref[0]
                         : (double *)malloc((size_t)N * HD * sizeof(double));
        double *fl = (double *)malloc((size_t)N * H * sizeof(double));
        if (fo == NULL || fl == NULL) {
            if (fo != ref[0]) free(fo);
            free(fl);
            return BM_ERR_MEMORY;
        }
        ref_gatf(g, in[0], in[1], in[2], in[3], H, D, fo, fl, &oom);
        if (st->kind == GK_GATB && atomic_load(&oom) == 0) {
            // The backward consumes float out and lse; the reference takes
            // exactly those float values.
            for (size_t e = 0u; e < (size_t)N * HD; e++) {
                in[4][e] = (float)fo[e];
                fo[e] = (double)in[4][e];
            }
            for (size_t e = 0u; e < (size_t)N * H; e++) {
                in[5][e] = (float)fl[e];
                fl[e] = (double)in[5][e];
            }
            ref_gatb(g, in[0], in[1], in[2], in[3], fo, fl, in[6], H, D,
                     ref[0], ref[1], ref[2], ref[3], &oom);
        }
        if (fo != ref[0]) free(fo);
        free(fl);
        break;
    }
    case GK_SDDMM:
        ref_sddmm(g, in[0], in[1], H, D, (double)st->scale, ref[0]);
        break;
    case GK_SM: ref_sm(g, in[0], H, ref[0]); break;
    }
    return atomic_load(&oom) ? BM_ERR_MEMORY : BM_OK;
}

static void gvs_work(const gvs_state *st, vs_pair *pair)
{
    const double N = st->N, E = st->E, F = st->F, H = st->H, D = st->D;
    const double HD = H * D, idx = (N + 1.0) * 4.0 + E * 4.0;
    switch (st->kind) {
    case GK_SPMM:
        pair->bytes = idx + 2.0 * N * F * 4.0;
        pair->flops = 2.0 * E * F;
        break;
    case GK_SAGE:
        pair->bytes = idx + 2.0 * N * F * 4.0 + (2.0 * F * F + F) * 4.0;
        pair->flops = E * F + 4.0 * N * F * F + 10.0 * N * F;
        break;
    case GK_GATF:
        pair->bytes = idx + 4.0 * N * HD * 4.0 + HD * 4.0;
        pair->flops = 7.0 * E * HD;
        break;
    case GK_GATB:
        pair->bytes = 2.0 * idx + 8.0 * N * HD * 4.0 + N * H * 4.0 +
                      2.0 * HD * 4.0;
        pair->flops = 15.0 * E * HD;
        break;
    case GK_SDDMM:
        pair->bytes = idx + 2.0 * N * HD * 4.0 + E * H * 4.0;
        pair->flops = 2.0 * E * HD;
        break;
    case GK_SM:
        pair->bytes = (N + 1.0) * 4.0 + 2.0 * E * H * 4.0;
        pair->flops = 5.0 * E * H;
        break;
    }
}

static double gvs_trial(gvs_state *st, gvs_cand c, uint64_t verify_ns)
{
    if (verify_ns >= 500000000ull) return (double)verify_ns;
    const uint64_t w0 = bm_cpu_now_ns();
    int runs = 0;
    while (runs < 1 ||
           (bm_cpu_now_ns() - w0 < GVS_TRIAL_WARM_NS && runs < 3)) {
        if (run_base(st, c) != BM_OK) return INFINITY;
        runs++;
    }
    double s[GVS_TRIAL_SAMPLES];
    for (int r = 0; r < GVS_TRIAL_SAMPLES; r++) {
        const uint64_t t0 = bm_cpu_now_ns();
        if (run_base(st, c) != BM_OK) return INFINITY;
        s[r] = (double)(bm_cpu_now_ns() - t0);
    }
    qsort(s, GVS_TRIAL_SAMPLES, sizeof(double), cmp_double);
    return s[GVS_TRIAL_SAMPLES / 2];
}

static void trials_add(vs_pair *pair, size_t *pos, const char *name,
                       double ns)
{
    if (*pos + 32u >= sizeof pair->trials) return;
    int w = snprintf(pair->trials + *pos, sizeof pair->trials - *pos,
                     "%s%s=%.4g", *pos > 0u ? " " : "", name, ns);
    if (w > 0) *pos += (size_t)w;
}

bm_status vs_gnn_prepare(const vs_request *request, vs_pair *pair,
                         char *message, size_t message_size)
{
    if (request == NULL || pair == NULL) return BM_ERR_ARG;
    @autoreleasepool {
        bm_status ms = gvs_open_metal(message, message_size);
        if (ms != BM_OK) return ms;
        gvs_kind kind;
        uint32_t N = 0u, E = 0u, F = 1u, H = 1u, D = 1u;
        ms = gvs_parse(request, &kind, &N, &E, &F, &H, &D, message,
                       message_size);
        if (ms != BM_OK) return ms;
        const size_t HD = (size_t)H * D;
        size_t in_len[GVS_MAX_IN] = {0}, out_len[4] = {0};
        uint32_t n_in = 0u, n_out = 1u;
        switch (kind) {
        case GK_SPMM:
            n_in = 1u;
            in_len[0] = out_len[0] = (size_t)N * F;
            break;
        case GK_SAGE:
            n_in = 4u;
            in_len[0] = out_len[0] = (size_t)N * F;
            in_len[1] = in_len[2] = (size_t)F * F;
            in_len[3] = F;
            break;
        case GK_GATF:
            n_in = 4u;
            in_len[0] = in_len[1] = in_len[2] = out_len[0] = (size_t)N * HD;
            in_len[3] = HD;
            break;
        case GK_GATB:
            n_in = 7u;
            n_out = 4u;
            in_len[0] = in_len[1] = in_len[2] = in_len[4] = in_len[6] =
                (size_t)N * HD;
            in_len[3] = HD;
            in_len[5] = (size_t)N * H;
            out_len[0] = out_len[1] = out_len[2] = (size_t)N * HD;
            out_len[3] = HD;
            break;
        case GK_SDDMM:
            n_in = 2u;
            in_len[0] = in_len[1] = (size_t)N * HD;
            out_len[0] = (size_t)E * H;
            break;
        case GK_SM:
            n_in = 1u;
            in_len[0] = out_len[0] = (size_t)E * H;
            break;
        }

        // Working-set guard before any allocation: topology (CSR, transpose,
        // edge lists, the engine's copy), three input copies, three outputs
        // plus the double reference, baseline scratch, and MPSGraph's chunk.
        uint64_t in_b = 0u, out_b = 0u;
        for (uint32_t i = 0u; i < n_in; i++) in_b += in_len[i] * 4u;
        for (uint32_t i = 0u; i < n_out; i++) out_b += out_len[i] * 4u;
        const uint64_t idx = (uint64_t)E * 4u * 8u + ((uint64_t)N + 1u) * 32u;
        uint64_t extra = 0u;
        if (kind == GK_SPMM) extra = (uint64_t)E * 20u + 2ull * N * F * 4u;
        if (kind == GK_SAGE) extra = (uint64_t)N * F * 4u + (uint64_t)E * 12u;
        if (kind == GK_GATF) extra = (uint64_t)N * H * 8u;
        if (kind == GK_GATB) extra = (uint64_t)N * HD * 8u + N * H * 12ull;
        const uint64_t mp = mpsg_bytes(kind, N, E, F, H, D);
        const int use_mpsg = mp <= GVS_MPSG_BUDGET;
        const uint64_t est = idx + 3u * in_b + 5u * out_b + extra +
                             (use_mpsg ? mp : 0u) + (256ull << 20);
        if (est > GVS_MAX_RAM) {
            snprintf(message, message_size,
                     "estimated working set %.2f GiB exceeds the 6 GiB cap",
                     (double)est / (double)(1ull << 30));
            return BM_ERR_RANGE;
        }

        gvs_state *st = (gvs_state *)calloc(1u, sizeof *st);
        if (st == NULL) return BM_ERR_MEMORY;
        st->kind = kind;
        st->N = N;
        st->E = E;
        st->F = F;
        st->H = H;
        st->D = D;
        st->scale = (float)(1.0 / sqrt((double)D));
        st->n_in = n_in;
        st->n_out = n_out;
        memcpy(st->in_len, in_len, sizeof in_len);
        memcpy(st->out_len, out_len, sizeof out_len);

        gvs_graph *g = &st->g;
        g->N = N;
        g->E = E;
        g->rp = (uint32_t *)malloc(((size_t)N + 1u) * 4u);
        g->ci = (uint32_t *)malloc((size_t)E * 4u);
        st->dst = (uint32_t *)malloc((size_t)E * 4u);
        const uint64_t gseed =
            GVS_SEED * 0x9E3779B97F4A7C15ull ^ ((uint64_t)N << 32 | E);
        if (g->rp == NULL || g->ci == NULL || st->dst == NULL ||
            !gvs_make_ba(N, E, gseed, g->rp, g->ci)) {
            gvs_release(st);
            snprintf(message, message_size, "graph allocation failed");
            return BM_ERR_MEMORY;
        }
        for (uint32_t i = 0u; i < N; i++) {
            const uint32_t d = g->rp[i + 1u] - g->rp[i];
            if (d > g->maxdeg) g->maxdeg = d;
            for (uint32_t e = g->rp[i]; e < g->rp[i + 1u]; e++) st->dst[e] = i;
        }
        gvs_bounds(g->rp, N, GVS_THREADS, g->b);
        if (kind == GK_GATB) {
            g->trp = (uint32_t *)malloc(((size_t)N + 1u) * 4u);
            g->tci = (uint32_t *)malloc((size_t)E * 4u);
            g->teid = (uint32_t *)malloc((size_t)E * 4u);
            if (g->trp == NULL || g->tci == NULL || g->teid == NULL ||
                !gvs_transpose(N, E, g->rp, g->ci, g->trp, g->tci, g->teid)) {
                gvs_release(st);
                return BM_ERR_MEMORY;
            }
            for (uint32_t j = 0u; j < N; j++) {
                const uint32_t d = g->trp[j + 1u] - g->trp[j];
                if (d > g->maxdeg) g->maxdeg = d;
            }
            gvs_bounds(g->trp, N, GVS_THREADS, g->tb);
        }

        ms = bm_gnn_graph_create(BR(g_gvs_dev), N, N, E, g->rp, g->ci,
                                 kind == GK_GATB ? BM_GNN_GRAPH_TRANSPOSE : 0u,
                                 &st->og, message, message_size);
        if (ms == BM_OK) {
            const bm_gnn_mode mode = kind == GK_SPMM || kind == GK_SDDMM
                                         ? BM_GNN_HETERO
                                         : BM_GNN_GPU;
            ms = bm_gpu_gnn_create(BR(g_gvs_dev), BR(g_gvs_q), mode, &st->eng,
                                   message, message_size);
        }
        if (ms == BM_OK) ms = gvs_alloc_sides(st);
        if (ms != BM_OK) {
            gvs_release(st);
            return ms;
        }
        st->p_spmm = (bm_gnn_spmm_params){F, BM_GNN_AGG_GCN_SYM, 0u, 0u};
        st->p_sage = (bm_gnn_sage_params){F, F, BM_GNN_AGG_MEAN,
                                          BM_GNN_ACT_GELU, 0u, 0u};
        st->p_gat = (bm_gnn_gat_params){H, D, GVS_SLOPE, 0u, 0u};
        st->p_sddmm = (bm_gnn_sddmm_params){H, D, st->scale, 0u, 0u};
        st->p_sm = (bm_gnn_softmax_params){H, 0u, 0u};

        gvs_fill(st, GVS_SEED ^ gseed ^ ((uint64_t)kind << 56) ^
                         ((uint64_t)F << 40) ^ ((uint64_t)H << 24) ^ D);
        double *ref[4] = {NULL, NULL, NULL, NULL};
        for (uint32_t k = 0u; k < n_out; k++) {
            ref[k] = (double *)malloc(out_len[k] * sizeof(double));
            if (ref[k] == NULL) ms = BM_ERR_MEMORY;
        }
        if (ms == BM_OK) ms = gvs_refs(st, ref);
        if (ms != BM_OK) {
            for (uint32_t k = 0u; k < 4u; k++) free(ref[k]);
            gvs_release(st);
            snprintf(message, message_size, "reference allocation failed");
            return ms;
        }
        for (uint32_t i = 0u; i < n_in; i++) {
            memcpy(st->o_in[i].contents, st->b_in[i],
                   in_len[i] * sizeof(float));
        }

        ms = run_ours(st);
        if (ms != BM_OK) {
            snprintf(message, message_size, "ours failed: %s",
                     bm_status_str(ms));
            for (uint32_t k = 0u; k < 4u; k++) free(ref[k]);
            gvs_release(st);
            return ms;
        }
        float *oo[4] = {NULL, NULL, NULL, NULL};
        for (uint32_t k = 0u; k < n_out; k++) {
            oo[k] = (float *)st->o_out[k].contents;
        }
        if (request->corrupt == VS_OURS) oo[0][0] = NAN;
        gvs_verify(st, oo, ref, &pair->check_pass[VS_OURS],
                   pair->check[VS_OURS], sizeof pair->check[VS_OURS]);

        ms = gvs_base_setup(st);
        if (ms == BM_OK && use_mpsg) {
            ms = gvs_mpsg_setup(st);
            st->has_mpsg = ms == BM_OK;
        }
        if (ms != BM_OK) {
            for (uint32_t k = 0u; k < 4u; k++) free(ref[k]);
            gvs_release(st);
            snprintf(message, message_size, "baseline setup failed");
            return ms;
        }

        gvs_cand cands[GVS_MAX_CANDS];
        int nc = 0;
        cands[nc++] = GC_GCD;
        if ((kind != GK_SPMM && kind != GK_SAGE) || st->has_sb) {
            cands[nc++] = GC_ACCEL;
        }
        if (kind == GK_SPMM) cands[nc++] = GC_ACCEL2;
        if (st->has_mpsg) {
            cands[nc++] = GC_MPSG_L1;
            cands[nc++] = GC_MPSG_L0;
            cands[nc++] = GC_MPSG_EX_L1;
            cands[nc++] = GC_MPSG_EX_L0;
        }

        double best_shown = INFINITY;
        int best = -1, best_pass = 0;
        char best_chk[160] = "no passing baseline";
        size_t tpos = 0u;
        pair->trials[0] = '\0';
        for (int ci = 0; ci < nc; ci++) {
            const gvs_cand c = cands[ci];
            const uint64_t v0 = bm_cpu_now_ns();
            const bm_status bs = run_base(st, c);
            const uint64_t verify_ns = bm_cpu_now_ns() - v0;
            int c_pass = 0;
            char c_chk[160] = "failed";
            if (bs == BM_OK) {
                float *bo[4];
                gvs_base_outs(st, c, bo);
                if (request->corrupt == VS_BASE) bo[0][0] = NAN;
                gvs_verify(st, bo, ref, &c_pass, c_chk, sizeof c_chk);
            }
            double med = INFINITY;
            if (bs == BM_OK && (c_pass || request->corrupt == VS_BASE)) {
                med = gvs_trial(st, c, verify_ns);
            }
            trials_add(pair, &tpos, gvs_cand_name(kind, c), med);
            const double sh = isfinite(med) ? shown_4g(med) : INFINITY;
            if ((c_pass && (!best_pass || sh < best_shown)) || best < 0) {
                best_shown = sh;
                best = ci;
                best_pass = c_pass;
                snprintf(best_chk, sizeof best_chk, "%s", c_chk);
            }
        }
        if (!use_mpsg) trials_add(pair, &tpos, "mpsg.skip.mem", INFINITY);
        for (uint32_t k = 0u; k < 4u; k++) free(ref[k]);

        st->base_cand = cands[best];
        snprintf(pair->base_call, sizeof pair->base_call, "%s",
                 gvs_cand_name(kind, st->base_cand));
        pair->check_pass[VS_BASE] = best_pass;
        snprintf(pair->check[VS_BASE], sizeof pair->check[VS_BASE], "%s",
                 best_chk);
        gvs_work(st, pair);
        pair->calls = 1u;
        pair->state = st;
        pair->sample = gvs_sample;
        pair->release = gvs_release;
        return BM_OK;
    }
}
