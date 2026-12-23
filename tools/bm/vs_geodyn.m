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

#include <baremetal/geodyn.h>
#include <baremetal/status.h>
#include <baremetal/timing.h>

#define GVS_CPU_THREADS 10u
#define GVS_TRIAL_SAMPLES 3
#define GVS_TRIAL_WARM_NS 15000000ull
#define GVS_SPIN_TIMEOUT_NS 60000000000ull
#define GVS_MAX_CANDS 8
#define GVS_MAX_RAM_BYTES (6ull << 30)
#define GVS_PI 3.14159265358979323846
#define GVS_PI_F 3.14159265358979323846f
#define GVS_HALF_PI_F 1.57079632679489661923f
#define GVS_TWO_PI_F 6.28318530717958647692f
#define GVS_INV_2PI_F 0.15915494309189533577f

typedef enum gvs_kind {
    GVS_STOKES = 0,
    GVS_OKADA = 1,
    GVS_FLEXURE = 2,
    GVS_SUBDUCTION = 3,
    GVS_VISCOELASTIC = 4,
    GVS_GIA = 5,
} gvs_kind;

typedef enum gvs_cand {
    GC_GCD_10C = 0,
    GC_VDSP_10C = 1,
    GC_VFORCE_10C = 2,
    GC_MPSG_EXL1 = 3,
    GC_MPSG_EXL0 = 4,
    GC_MPSG_L1 = 5,
    GC_MPSG_L0 = 6,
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
    case GC_VDSP_10C: return "vdsp.10c";
    case GC_VFORCE_10C: return "vforce.10c";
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

static inline bm_geodyn_buf gvs_buf(id<MTLBuffer> b)
{
    return (bm_geodyn_buf){(__bridge void *)b, 0u};
}

static inline bm_geodyn_buf gvs_null(void) { return (bm_geodyn_buf){NULL, 0u}; }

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
    b->g = nil; b->feed_order = nil; b->target_order = nil;
    b->ed_l1 = nil; b->ed_l0 = nil; b->ex_l1 = nil; b->ex_l0 = nil;
}

static void gvs_mps_args_clear(gvs_mps_args *a)
{
    a->feeds = nil; a->results = nil;
    a->ex_l1_in = nil; a->ex_l1_out = nil;
    a->ex_l0_in = nil; a->ex_l0_out = nil;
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
    MPSGraphCompilationDescriptor *cd1 = [[MPSGraphCompilationDescriptor alloc] init];
    cd1.optimizationLevel = MPSGraphOptimizationLevel1;
    MPSGraphCompilationDescriptor *cd0 = [[MPSGraphCompilationDescriptor alloc] init];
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
        b->ex_l1 = [g compileWithDevice:mdev feeds:fdict targetTensors:targets
                       targetOperations:nil compilationDescriptor:cd1];
        b->ex_l0 = [g compileWithDevice:mdev feeds:fdict targetTensors:targets
                       targetOperations:nil compilationDescriptor:cd0];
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
    for (NSUInteger i = 0u; i < b->feed_order.count; i++) fd[b->feed_order[i]] = in_data[i];
    NSMutableDictionary<MPSGraphTensor *, MPSGraphTensorData *> *rd =
        [NSMutableDictionary dictionaryWithCapacity:b->target_order.count];
    for (NSUInteger i = 0u; i < b->target_order.count; i++) rd[b->target_order[i]] = out_data[i];
    a->feeds = fd;
    a->results = rd;
    if (b->ex_l1 != nil) {
        NSMutableArray<MPSGraphTensorData *> *ei =
            [NSMutableArray arrayWithCapacity:b->ex_l1.feedTensors.count];
        for (MPSGraphTensor *t in b->ex_l1.feedTensors) [ei addObject:fd[t]];
        NSMutableArray<MPSGraphTensorData *> *eo =
            [NSMutableArray arrayWithCapacity:b->ex_l1.targetTensors.count];
        for (MPSGraphTensor *t in b->ex_l1.targetTensors) [eo addObject:rd[t]];
        a->ex_l1_in = ei; a->ex_l1_out = eo;
    }
    if (b->ex_l0 != nil) {
        NSMutableArray<MPSGraphTensorData *> *ei =
            [NSMutableArray arrayWithCapacity:b->ex_l0.feedTensors.count];
        for (MPSGraphTensor *t in b->ex_l0.feedTensors) [ei addObject:fd[t]];
        NSMutableArray<MPSGraphTensorData *> *eo =
            [NSMutableArray arrayWithCapacity:b->ex_l0.targetTensors.count];
        for (MPSGraphTensor *t in b->ex_l0.targetTensors) [eo addObject:rd[t]];
        a->ex_l0_in = ei; a->ex_l0_out = eo;
    }
    return 1;
}

static void gvs_encode_mps_step(MPSCommandBuffer *mcb, const gvs_mps_bundle *b,
                                const gvs_mps_args *a, gvs_cand cand)
{
    if (cand == GC_MPSG_EXL1 && b->ex_l1 != nil) {
        [b->ex_l1 encodeToCommandBuffer:mcb inputsArray:a->ex_l1_in
                           resultsArray:a->ex_l1_out executionDescriptor:nil];
    } else if (cand == GC_MPSG_EXL0 && b->ex_l0 != nil) {
        [b->ex_l0 encodeToCommandBuffer:mcb inputsArray:a->ex_l0_in
                           resultsArray:a->ex_l0_out executionDescriptor:nil];
    } else if (cand == GC_MPSG_L1) {
        [b->g encodeToCommandBuffer:mcb feeds:a->feeds targetOperations:nil
                  resultsDictionary:a->results executionDescriptor:b->ed_l1];
    } else {
        [b->g encodeToCommandBuffer:mcb feeds:a->feeds targetOperations:nil
                  resultsDictionary:a->results executionDescriptor:b->ed_l0];
    }
}

static inline uint32_t gvs_rng(uint32_t *s)
{
    uint32_t x = *s;
    x ^= x << 13; x ^= x >> 17; x ^= x << 5;
    *s = x;
    return x;
}

static inline float gvs_randf(uint32_t *s, float lo, float hi)
{
    return lo + (hi - lo) * ((float)(gvs_rng(s) & 0xFFFFFFu) / 16777216.0f);
}

static inline float gvs_harm4(float e0, float e1, float e2, float e3)
{
    float m0 = e0 > e1 ? e0 : e1, m1 = e2 > e3 ? e2 : e3;
    float mx = m0 > m1 ? m0 : m1;
    if (mx <= 0.0f) return 0.0f;
    return (4.0f * mx) / ((mx / e0) + (mx / e1) + (mx / e2) + (mx / e3));
}

static inline float gvs_phi1_neg(float x)
{
    if (x <= 0.0f) return 1.0f;
    if (x < 1.0e-3f) return 1.0f - x * (0.5f - x * ((1.0f / 6.0f) - (1.0f / 24.0f) * x));
    if (x > 80.0f) return 1.0f / x;
    return (1.0f - expf(-x)) / x;
}

static inline float gvs_one_minus_exp_neg(float x)
{
    if (x <= 0.0f) return 0.0f;
    if (x < 1.0e-3f) return x * (1.0f - x * (0.5f - x * ((1.0f / 6.0f) - (1.0f / 24.0f) * x)));
    if (x > 80.0f) return 1.0f;
    return 1.0f - expf(-x);
}

// ---------------------------------------------------------------------------
// State Struct Shared Across All 6 Geodynamics Benchmark Cases
// ---------------------------------------------------------------------------

typedef struct gvs_stokes_lv {
    uint32_t nx, ny;
    float hx, hy;
    float *eta, *ev, *ux, *uy, *uxt, *uyt, *p, *fx, *fy, *fp, *du, *dv, *inv_s;
    id<MTLBuffer> b_eta, b_ev, b_ux, b_uy, b_uxt, b_uyt, b_p, b_fx, b_fy, b_fp, b_du, b_dv, b_is;
    gvs_mps_bundle m_sm, m_res, m_pro;
    gvs_mps_args a_sm0, a_sm1, a_res, a_pro;
} gvs_stokes_lv;

typedef struct gvs_state {
    gvs_kind kind;
    gvs_cand best_cand;
    uint32_t d0, d1, d2;
    bm_gpu_geodyn *ctx;
    bm_geodyn_stokes_params st_p;
    bm_geodyn_okada_params ok_p;
    bm_geodyn_flexure_params fl_p;
    bm_geodyn_subduction_params sb_p;
    bm_geodyn_viscoelastic_params vs_p;
    bm_geodyn_gia_params gi_p;

    // Shared Metal buffers: inputs, ours outputs, base outputs
    id<MTLBuffer> in0, in1, in2;
    id<MTLBuffer> o0, o1, o2, o3, o4, o5;
    id<MTLBuffer> b0, b1, b2, b3, b4, b5;

    // Reference arrays for verification
    float *ref0, *ref1, *ref2;

    // Pre-allocated zero-malloc CPU workspaces
    void *ws_base;
    size_t ws_stride;
    gvs_stokes_lv st_lvs[16];
    uint32_t st_nlv;

    // Accelerate vDSP 2D FFT setup (GIA)
    FFTSetup gia_fft_setup;
    uint32_t gia_logx, gia_logy;
    float *gia_spec_tbl;
    float *gia_ws_re, *gia_ws_im, *gia_m1r, *gia_m1i, *gia_m2r, *gia_m2i;
    double gia_ocean_sum;

    // MPSGraph bundles & ping-pong buffers
    int has_mps;
    gvs_mps_bundle mps_b0, mps_b1;
    gvs_mps_args mps_a0, mps_a1, mps_a2;
    id<MTLBuffer> mt0, mt1, mt2, mt3, mt4, mt5, mt6, mt7, mt8, mt9;
    id<MTLBuffer> mt10, mt11, mt12, mt13;
    uint32_t ok_chunk_obs, ok_chunk_flt;
} gvs_state;

static void gvs_release(void *vstate)
{
    gvs_state *s = (gvs_state *)vstate;
    if (s == NULL) return;
    @autoreleasepool {
        if (s->ctx != NULL) { bm_gpu_geodyn_free(s->ctx); s->ctx = NULL; }
        for (uint32_t lv = 0u; lv < s->st_nlv; lv++) {
            gvs_stokes_lv *l = &s->st_lvs[lv];
            free(l->ev); free(l->uxt); free(l->uyt);
            free(l->fx); free(l->fy); free(l->fp);
            free(l->du); free(l->dv); free(l->inv_s);
            if (lv > 0u) { free(l->eta); free(l->ux); free(l->uy); free(l->p); }
            l->b_eta = nil; l->b_ev = nil; l->b_ux = nil; l->b_uy = nil;
            l->b_uxt = nil; l->b_uyt = nil; l->b_p = nil; l->b_fx = nil;
            l->b_fy = nil; l->b_fp = nil; l->b_du = nil; l->b_dv = nil; l->b_is = nil;
            gvs_mps_bundle_clear(&l->m_sm);
            gvs_mps_bundle_clear(&l->m_res);
            gvs_mps_bundle_clear(&l->m_pro);
            gvs_mps_args_clear(&l->a_sm0);
            gvs_mps_args_clear(&l->a_sm1);
            gvs_mps_args_clear(&l->a_res);
            gvs_mps_args_clear(&l->a_pro);
        }
        if (s->gia_fft_setup != NULL) {
            vDSP_destroy_fftsetup(s->gia_fft_setup);
            s->gia_fft_setup = NULL;
        }
        free(s->gia_spec_tbl); free(s->gia_ws_re); free(s->gia_ws_im);
        free(s->gia_m1r); free(s->gia_m1i); free(s->gia_m2r); free(s->gia_m2i);
        free(s->ref0); free(s->ref1); free(s->ref2);
        free(s->ws_base);
        gvs_mps_bundle_clear(&s->mps_b0);
        gvs_mps_bundle_clear(&s->mps_b1);
        gvs_mps_args_clear(&s->mps_a0);
        gvs_mps_args_clear(&s->mps_a1);
        gvs_mps_args_clear(&s->mps_a2);
        s->in0 = nil; s->in1 = nil; s->in2 = nil;
        s->o0 = nil; s->o1 = nil; s->o2 = nil; s->o3 = nil; s->o4 = nil; s->o5 = nil;
        s->b0 = nil; s->b1 = nil; s->b2 = nil; s->b3 = nil; s->b4 = nil; s->b5 = nil;
        s->mt0 = nil; s->mt1 = nil; s->mt2 = nil; s->mt3 = nil; s->mt4 = nil;
        s->mt5 = nil; s->mt6 = nil; s->mt7 = nil; s->mt8 = nil; s->mt9 = nil;
        s->mt10 = nil; s->mt11 = nil; s->mt12 = nil; s->mt13 = nil;
        free(s);
    }
}

// ===========================================================================
// CASE 1: gpu.geodyn.stokes.f32 (2D Variable-Viscosity Mantle Stokes)
// Standalone Apple baselines: GCD 10-core, Accelerate vDSP 10-core, MPSGraph
// ===========================================================================

static void gvs_gen_stokes(uint32_t nx, uint32_t ny, float *eta, float *fx,
                           float *fy)
{
    double hx = 1.0 / (double)nx, hy = 1.0 / (double)ny;
    for (uint32_t j = 0u; j < ny; j++) {
        double y = ((double)j + 0.5) * hy;
        for (uint32_t i = 0u; i < nx; i++) {
            double x = ((double)i + 0.5) * hx;
            size_t idx = (size_t)j * nx + i;
            eta[idx] = x < 0.5 ? 1.0f : 50.0f;
            fx[idx] = 0.0f;
            fy[idx] = (float)(-sin(GVS_PI * y) * cos(GVS_PI * x));
        }
    }
}

static void gvs_stokes_precomp_lv(gvs_stokes_lv *lv)
{
    const uint32_t nx = lv->nx, ny = lv->ny;
    const float hx = lv->hx, hy = lv->hy;
    const float ihx2 = (1.0f / hx) / hx, ihy2 = (1.0f / hy) / hy;
    const float hx2 = hx * hx, hy2 = hy * hy;
    for (uint32_t j = 0u; j <= ny; j++) {
        uint32_t j0 = j > 0u ? j - 1u : 0u, j1 = j < ny ? j : ny - 1u;
        for (uint32_t i = 0u; i <= nx; i++) {
            uint32_t i0 = i > 0u ? i - 1u : 0u, i1 = i < nx ? i : nx - 1u;
            lv->ev[(size_t)j * (nx + 1u) + i] = gvs_harm4(
                lv->eta[(size_t)j0 * nx + i0], lv->eta[(size_t)j0 * nx + i1],
                lv->eta[(size_t)j1 * nx + i0], lv->eta[(size_t)j1 * nx + i1]);
        }
    }
    memset(lv->du, 0, (size_t)(nx + 1u) * ny * 4u);
    for (uint32_t j = 0u; j < ny; j++) {
        for (uint32_t i = 1u; i < nx; i++) {
            float eL = lv->eta[(size_t)j * nx + i - 1u], eR = lv->eta[(size_t)j * nx + i];
            float d = 2.0f * (eL + eR) * ihx2;
            if (j > 0u) d += lv->ev[(size_t)j * (nx + 1u) + i] * ihy2;
            if (j + 1u < ny) d += lv->ev[(size_t)(j + 1u) * (nx + 1u) + i] * ihy2;
            lv->du[(size_t)j * (nx + 1u) + i] = d;
        }
    }
    memset(lv->dv, 0, (size_t)nx * (ny + 1u) * 4u);
    for (uint32_t j = 1u; j < ny; j++) {
        for (uint32_t i = 0u; i < nx; i++) {
            float eB = lv->eta[(size_t)(j - 1u) * nx + i], eT = lv->eta[(size_t)j * nx + i];
            float d = 2.0f * (eB + eT) * ihy2;
            if (i > 0u) d += lv->ev[(size_t)j * (nx + 1u) + i] * ihx2;
            if (i + 1u < nx) d += lv->ev[(size_t)j * (nx + 1u) + i + 1u] * ihx2;
            lv->dv[(size_t)j * nx + i] = d;
        }
    }
    for (uint32_t j = 0u; j < ny; j++) {
        for (uint32_t i = 0u; i < nx; i++) {
            float cL = i > 0u ? lv->du[(size_t)j * (nx + 1u) + i] * hx2 : 0.0f;
            float cR = i + 1u < nx ? lv->du[(size_t)j * (nx + 1u) + i + 1u] * hx2 : 0.0f;
            float cB = j > 0u ? lv->dv[(size_t)j * nx + i] * hy2 : 0.0f;
            float cT = j + 1u < ny ? lv->dv[(size_t)(j + 1u) * nx + i] * hy2 : 0.0f;
            float mx = fmaxf(fmaxf(cL, cR), fmaxf(cB, cT));
            float acc = (cL > 0 ? mx / cL : 0.0f) + (cR > 0 ? mx / cR : 0.0f) +
                        (cB > 0 ? mx / cB : 0.0f) + (cT > 0 ? mx / cT : 0.0f);
            lv->inv_s[(size_t)j * nx + i] = acc > 0.0f ? mx / acc : 0.0f;
        }
    }
}

static void gvs_stokes_smooth_cpu(gvs_stokes_lv *lv, uint32_t sweeps,
                                  int use_vdsp, int wres)
{
    const uint32_t nx = lv->nx, ny = lv->ny;
    const float ihx = 1.0f / lv->hx, ihy = 1.0f / lv->hy;
    const float ihx2 = ihx * ihx, ihy2 = ihy * ihy, ihxy = ihx * ihy;
    const float wu = 0.50f, wp = 0.50f;
    dispatch_queue_t dq = dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
    uint32_t parts = (ny >= 32u) ? GVS_CPU_THREADS : 1u;

    for (uint32_t sw = 0u; sw < sweeps; sw++) {
        void (^mom_blk)(size_t) = ^(size_t pid) {
            uint32_t j0 = (uint32_t)(((uint64_t)ny * pid) / parts);
            uint32_t j1 = (uint32_t)(((uint64_t)ny * (pid + 1u)) / parts);
            const float *ux = lv->ux, *uy = lv->uy, *pr = lv->p;
            const float *eta = lv->eta, *ev = lv->ev;
            for (uint32_t j = j0; j < j1; j++) {
                size_t crow = (size_t)j * nx, urow = (size_t)j * (nx + 1u);
                lv->uxt[urow] = 0.0f; lv->uxt[urow + nx] = 0.0f;
                for (uint32_t i = 1u; i < nx; i++) {
                    size_t idx = urow + i;
                    float uc = ux[idx], eL = eta[crow + i - 1u], eR = eta[crow + i];
                    float t_xx = (2.0f * eR * (uc - ux[idx + 1u]) + 2.0f * eL * (uc - ux[idx - 1u])) * ihx2;
                    float t_xy = 0.0f;
                    if (j > 0u) t_xy += ev[urow + i] * ((uc - ux[idx - (nx + 1u)]) * ihy2 + (uy[crow + i] - uy[crow + i - 1u]) * ihxy);
                    if (j + 1u < ny) t_xy += ev[urow + nx + 1u + i] * ((uc - ux[idx + (nx + 1u)]) * ihy2 - (uy[crow + nx + i] - uy[crow + nx + i - 1u]) * ihxy);
                    float r = lv->fx[idx] - (t_xx + t_xy + (pr[crow + i] - pr[crow + i - 1u]) * ihx);
                    lv->uxt[idx] = wres ? r : (uc + wu * (r / lv->du[idx]));
                }
            }
            uint32_t vj0 = j0 == 0u ? 1u : j0;
            if (j0 == 0u) memset(lv->uyt, 0, (size_t)nx * 4u);
            if (j1 == ny) memset(lv->uyt + (size_t)ny * nx, 0, (size_t)nx * 4u);
            for (uint32_t j = vj0; j < j1; j++) {
                size_t row = (size_t)j * nx, brow = (size_t)(j - 1u) * nx;
                size_t urow = (size_t)j * (nx + 1u), ubrow = (size_t)(j - 1u) * (nx + 1u);
                for (uint32_t i = 0u; i < nx; i++) {
                    size_t idx = row + i;
                    float vc = uy[idx], eB = eta[brow + i], eT = eta[row + i];
                    float t_yy = (2.0f * eT * (vc - uy[idx + nx]) + 2.0f * eB * (vc - uy[idx - nx])) * ihy2;
                    float t_xy = 0.0f;
                    if (i > 0u) t_xy += ev[urow + i] * ((vc - uy[idx - 1u]) * ihx2 + (ux[urow + i] - ux[ubrow + i]) * ihxy);
                    if (i + 1u < nx) t_xy += ev[urow + i + 1u] * ((vc - uy[idx + 1u]) * ihx2 - (ux[urow + i + 1u] - ux[ubrow + i + 1u]) * ihxy);
                    float r = lv->fy[idx] - (t_yy + t_xy + (pr[row + i] - pr[brow + i]) * ihy);
                    lv->uyt[idx] = wres ? r : (vc + wu * (r / lv->dv[idx]));
                }
            }
        };
        if (parts > 1u) dispatch_apply(parts, dq, mom_blk);
        else mom_blk(0u);
        if (wres) return;
        float *t = lv->ux; lv->ux = lv->uxt; lv->uxt = t;
        t = lv->uy; lv->uy = lv->uyt; lv->uyt = t;

        void (^p_blk)(size_t) = ^(size_t pid) {
            uint32_t j0 = (uint32_t)(((uint64_t)ny * pid) / parts);
            uint32_t j1 = (uint32_t)(((uint64_t)ny * (pid + 1u)) / parts);
            if (use_vdsp && nx >= 32u) {
                float tmp0[2048], tmp1[2048];
                float mwp = -wp;
                for (uint32_t j = j0; j < j1; j++) {
                    size_t cr = (size_t)j * nx, ur = (size_t)j * (nx + 1u);
                    vDSP_vsub(lv->ux + ur, 1, lv->ux + ur + 1u, 1, tmp0, 1, nx);
                    vDSP_vsmul(tmp0, 1, &ihx, tmp0, 1, nx);
                    vDSP_vsub(lv->uy + cr, 1, lv->uy + cr + nx, 1, tmp1, 1, nx);
                    vDSP_vsma(tmp1, 1, &ihy, tmp0, 1, tmp0, 1, nx);
                    vDSP_vsub(lv->fp + cr, 1, tmp0, 1, tmp0, 1, nx);
                    vDSP_vmul(tmp0, 1, lv->inv_s + cr, 1, tmp0, 1, nx);
                    vDSP_vsma(tmp0, 1, &mwp, lv->p + cr, 1, lv->p + cr, 1, nx);
                }
            } else {
                for (uint32_t j = j0; j < j1; j++) {
                    size_t cr = (size_t)j * nx, ur = (size_t)j * (nx + 1u);
                    for (uint32_t i = 0u; i < nx; i++) {
                        float div = (lv->ux[ur + i + 1u] - lv->ux[ur + i]) * ihx +
                                    (lv->uy[cr + nx + i] - lv->uy[cr + i]) * ihy;
                        lv->p[cr + i] -= wp * (div - lv->fp[cr + i]) * lv->inv_s[cr + i];
                    }
                }
            }
        };
        if (parts > 1u) dispatch_apply(parts, dq, p_blk);
        else p_blk(0u);
    }
}

static void gvs_stokes_vcycle_cpu(gvs_stokes_lv *lvs, uint32_t nlv, uint32_t l,
                                  int use_vdsp)
{
    if (l + 1u == nlv) {
        gvs_stokes_smooth_cpu(&lvs[l], 64u, use_vdsp, 0);
        return;
    }
    gvs_stokes_lv *f = &lvs[l], *c = &lvs[l + 1u];
    gvs_stokes_smooth_cpu(f, 4u, use_vdsp, 0);
    gvs_stokes_smooth_cpu(f, 1u, use_vdsp, 1); // residual in f->uxt, f->uyt
    const uint32_t nx = f->nx, ny = f->ny, cnx = c->nx, cny = c->ny;
    const float ihx = 1.0f / f->hx, ihy = 1.0f / f->hy;
    for (uint32_t cj = 0u; cj < cny; cj++) {
        for (uint32_t ci = 0u; ci < cnx; ci++) {
            float sum = 0.0f;
            for (uint32_t dj = 0u; dj < 2u; dj++) {
                uint32_t fj = 2u * cj + dj;
                for (uint32_t di = 0u; di < 2u; di++) {
                    uint32_t fi = 2u * ci + di;
                    float div = (f->ux[(size_t)fj*(nx+1u)+fi+1u] - f->ux[(size_t)fj*(nx+1u)+fi]) * ihx +
                                (f->uy[(size_t)(fj+1u)*nx+fi] - f->uy[(size_t)fj*nx+fi]) * ihy;
                    sum += f->fp[(size_t)fj * nx + fi] - div;
                }
            }
            c->fp[(size_t)cj * cnx + ci] = 0.25f * sum;
        }
    }
    memset(c->fx, 0, (size_t)(cnx + 1u) * cny * 4u);
    for (uint32_t cj = 0u; cj < cny; cj++) {
        size_t f0 = (size_t)(2u * cj) * (nx + 1u), f1 = (size_t)(2u * cj + 1u) * (nx + 1u);
        for (uint32_t ci = 1u; ci < cnx; ci++) {
            uint32_t fi = 2u * ci;
            c->fx[(size_t)cj*(cnx+1u)+ci] = 0.25f*(f->uxt[f0+fi]+f->uxt[f1+fi]) +
                0.125f*(f->uxt[f0+fi-1u]+f->uxt[f0+fi+1u]+f->uxt[f1+fi-1u]+f->uxt[f1+fi+1u]);
        }
    }
    memset(c->fy, 0, (size_t)cnx * (cny + 1u) * 4u);
    for (uint32_t cj = 1u; cj < cny; cj++) {
        uint32_t fj = 2u * cj;
        for (uint32_t ci = 0u; ci < cnx; ci++) {
            uint32_t fi = 2u * ci;
            c->fy[(size_t)cj*cnx+ci] = 0.25f*(f->uyt[(size_t)fj*nx+fi]+f->uyt[(size_t)fj*nx+fi+1u]) +
                0.125f*(f->uyt[(size_t)(fj-1u)*nx+fi]+f->uyt[(size_t)(fj+1u)*nx+fi]+
                        f->uyt[(size_t)(fj-1u)*nx+fi+1u]+f->uyt[(size_t)(fj+1u)*nx+fi+1u]);
        }
    }
    memset(c->ux, 0, (size_t)(cnx + 1u) * cny * 4u);
    memset(c->uy, 0, (size_t)cnx * (cny + 1u) * 4u);
    memset(c->p, 0, (size_t)cnx * cny * 4u);

    gvs_stokes_vcycle_cpu(lvs, nlv, l + 1u, use_vdsp);

    for (uint32_t cj = 0u; cj < cny; cj++) {
        for (uint32_t ci = 0u; ci < cnx; ci++) {
            float pv = c->p[(size_t)cj * cnx + ci];
            f->p[(size_t)(2u*cj)*nx+2u*ci] += pv; f->p[(size_t)(2u*cj)*nx+2u*ci+1u] += pv;
            f->p[(size_t)(2u*cj+1u)*nx+2u*ci] += pv; f->p[(size_t)(2u*cj+1u)*nx+2u*ci+1u] += pv;
        }
    }
    for (uint32_t j = 0u; j < ny; j++) {
        float yc = 0.5f * (float)j - 0.25f;
        int j0i = (int)floorf(yc);
        uint32_t cj0 = j0i < 0 ? 0u : ((uint32_t)j0i >= cny ? cny - 1u : (uint32_t)j0i);
        uint32_t cj1 = cj0 + 1u < cny ? cj0 + 1u : cny - 1u;
        float wy = fminf(fmaxf(yc - (float)cj0, 0.0f), 1.0f);
        for (uint32_t i = 1u; i < nx; i++) {
            uint32_t ci = i >> 1u;
            float v = (i & 1u) == 0u
                ? ((1.0f - wy)*c->ux[(size_t)cj0*(cnx+1u)+ci] + wy*c->ux[(size_t)cj1*(cnx+1u)+ci])
                : ((1.0f - wy)*0.5f*(c->ux[(size_t)cj0*(cnx+1u)+ci]+c->ux[(size_t)cj0*(cnx+1u)+ci+1u]) +
                   wy*0.5f*(c->ux[(size_t)cj1*(cnx+1u)+ci]+c->ux[(size_t)cj1*(cnx+1u)+ci+1u]));
            f->ux[(size_t)j*(nx+1u)+i] += v;
        }
    }
    for (uint32_t j = 1u; j < ny; j++) {
        uint32_t cj = j >> 1u; int ej = (j & 1u) == 0u;
        for (uint32_t i = 0u; i < nx; i++) {
            float xc = 0.5f * (float)i - 0.25f;
            int i0i = (int)floorf(xc);
            uint32_t ci0 = i0i < 0 ? 0u : ((uint32_t)i0i >= cnx ? cnx - 1u : (uint32_t)i0i);
            uint32_t ci1 = ci0 + 1u < cnx ? ci0 + 1u : cnx - 1u;
            float wx = fminf(fmaxf(xc - (float)ci0, 0.0f), 1.0f);
            float v = ej
                ? ((1.0f - wx)*c->uy[(size_t)cj*cnx+ci0] + wx*c->uy[(size_t)cj*cnx+ci1])
                : ((1.0f - wx)*0.5f*(c->uy[(size_t)cj*cnx+ci0]+c->uy[(size_t)(cj+1u)*cnx+ci0]) +
                   wx*0.5f*(c->uy[(size_t)cj*cnx+ci1]+c->uy[(size_t)(cj+1u)*cnx+ci1]));
            f->uy[(size_t)j*nx+i] += v;
        }
    }
    gvs_stokes_smooth_cpu(f, 4u, use_vdsp, 0);
}

static bm_status gvs_stokes_base_cpu(gvs_state *s, int use_vdsp)
{
    uint32_t nx = s->d0, ny = s->d1, nit = s->d2;
    size_t n = (size_t)nx * ny, nu = (size_t)(nx + 1u) * ny, nv = (size_t)nx * (ny + 1u);
    float *uxo = (float *)s->b0.contents, *uyo = (float *)s->b1.contents, *po = (float *)s->b2.contents;
    memset(uxo, 0, nu * 4u); memset(uyo, 0, nv * 4u); memset(po, 0, n * 4u);
    s->st_lvs[0].ux = uxo; s->st_lvs[0].uy = uyo; s->st_lvs[0].p = po;
    for (uint32_t it = 0u; it < nit; it++) {
        gvs_stokes_vcycle_cpu(s->st_lvs, s->st_nlv, 0u, use_vdsp);
    }
    if (s->st_lvs[0].ux != uxo) { memcpy(uxo, s->st_lvs[0].ux, nu * 4u); s->st_lvs[0].uxt = s->st_lvs[0].ux; s->st_lvs[0].ux = uxo; }
    if (s->st_lvs[0].uy != uyo) { memcpy(uyo, s->st_lvs[0].uy, nv * 4u); s->st_lvs[0].uyt = s->st_lvs[0].uy; s->st_lvs[0].uy = uyo; }
    double ps = 0.0;
    for (size_t i = 0u; i < n; i++) ps += (double)po[i];
    float pm = (float)(ps / (double)n);
    for (size_t i = 0u; i < n; i++) po[i] -= pm;
    return BM_OK;
}

// MPSGraph 2D Stokes smoother + full MG V-cycle builder
static int gvs_build_mps_stokes(gvs_state *s)
{
    // Build compact per-level MPSGraph smooth / restrict / prolong graphs
    // (skipping 1024x1024 if compile takes too long? Actually each level graph is ~35 ops -> fast!)
    for (uint32_t lv = 0u; lv < s->st_nlv; lv++) {
        gvs_stokes_lv *l = &s->st_lvs[lv];
        uint32_t nx = l->nx, ny = l->ny;
        size_t cn = (size_t)nx * ny, un = (size_t)(nx + 1u) * ny, vn = (size_t)nx * (ny + 1u), en = (size_t)(nx + 1u) * (ny + 1u);
        l->b_eta = gvs_alloc_shared(cn * 4u); l->b_ev = gvs_alloc_shared(en * 4u);
        l->b_ux = (lv == 0u) ? s->b0 : gvs_alloc_shared(un * 4u);
        l->b_uy = (lv == 0u) ? s->b1 : gvs_alloc_shared(vn * 4u);
        l->b_p = (lv == 0u) ? s->b2 : gvs_alloc_shared(cn * 4u);
        l->b_uxt = gvs_alloc_shared(un * 4u); l->b_uyt = gvs_alloc_shared(vn * 4u);
        l->b_fx = gvs_alloc_shared(un * 4u); l->b_fy = gvs_alloc_shared(vn * 4u);
        l->b_fp = gvs_alloc_shared(cn * 4u); l->b_du = gvs_alloc_shared(un * 4u);
        l->b_dv = gvs_alloc_shared(vn * 4u); l->b_is = gvs_alloc_shared(cn * 4u);
        if (!l->b_eta || !l->b_ev || !l->b_ux || !l->b_uy || !l->b_p ||
            !l->b_uxt || !l->b_uyt || !l->b_fx || !l->b_fy || !l->b_fp ||
            !l->b_du || !l->b_dv || !l->b_is) return 0;
        memcpy(l->b_eta.contents, l->eta, cn * 4u);
        memcpy(l->b_ev.contents, l->ev, en * 4u);
        memcpy(l->b_fx.contents, l->fx, un * 4u);
        memcpy(l->b_fy.contents, l->fy, vn * 4u);
        memcpy(l->b_fp.contents, l->fp, cn * 4u);
        memcpy(l->b_du.contents, l->du, un * 4u);
        memcpy(l->b_dv.contents, l->dv, vn * 4u);
        memcpy(l->b_is.contents, l->inv_s, cn * 4u);

        // Smooth graph: (ux, uy, p, fx, fy, fp) -> (ux_new, uy_new, p_new)
        MPSGraph *g = [MPSGraph new];
        NSArray<NSNumber *> *sh_u = @[@(ny), @(nx + 1u)];
        NSArray<NSNumber *> *sh_v = @[@(ny + 1u), @(nx)];
        NSArray<NSNumber *> *sh_c = @[@(ny), @(nx)];
        MPSGraphTensor *t_ux = [g placeholderWithShape:sh_u dataType:MPSDataTypeFloat32 name:@"ux"];
        MPSGraphTensor *t_uy = [g placeholderWithShape:sh_v dataType:MPSDataTypeFloat32 name:@"uy"];
        MPSGraphTensor *t_p  = [g placeholderWithShape:sh_c dataType:MPSDataTypeFloat32 name:@"p"];
        MPSGraphTensor *t_fx = [g placeholderWithShape:sh_u dataType:MPSDataTypeFloat32 name:@"fx"];
        MPSGraphTensor *t_fy = [g placeholderWithShape:sh_v dataType:MPSDataTypeFloat32 name:@"fy"];
        MPSGraphTensor *t_fp = [g placeholderWithShape:sh_c dataType:MPSDataTypeFloat32 name:@"fp"];
        MPSGraphTensor *c_eta = [g constantWithData:[NSData dataWithBytes:l->eta length:cn*4u] shape:sh_c dataType:MPSDataTypeFloat32];
        MPSGraphTensor *c_ev  = [g constantWithData:[NSData dataWithBytes:l->ev length:en*4u] shape:@[@(ny+1u),@(nx+1u)] dataType:MPSDataTypeFloat32];
        MPSGraphTensor *c_du  = [g constantWithData:[NSData dataWithBytes:l->du length:un*4u] shape:sh_u dataType:MPSDataTypeFloat32];
        MPSGraphTensor *c_dv  = [g constantWithData:[NSData dataWithBytes:l->dv length:vn*4u] shape:sh_v dataType:MPSDataTypeFloat32];
        MPSGraphTensor *c_is  = [g constantWithData:[NSData dataWithBytes:l->inv_s length:cn*4u] shape:sh_c dataType:MPSDataTypeFloat32];
        float ihx = 1.0f / l->hx, ihy = 1.0f / l->hy;
        MPSGraphTensor *k_ihx = [g constantWithScalar:ihx dataType:MPSDataTypeFloat32];
        MPSGraphTensor *k_ihy = [g constantWithScalar:ihy dataType:MPSDataTypeFloat32];
        MPSGraphTensor *k_2ihx2 = [g constantWithScalar:2.0f*ihx*ihx dataType:MPSDataTypeFloat32];
        MPSGraphTensor *k_2ihy2 = [g constantWithScalar:2.0f*ihy*ihy dataType:MPSDataTypeFloat32];
        MPSGraphTensor *k_ihx2 = [g constantWithScalar:ihx*ihx dataType:MPSDataTypeFloat32];
        MPSGraphTensor *k_ihy2 = [g constantWithScalar:ihy*ihy dataType:MPSDataTypeFloat32];
        MPSGraphTensor *k_ihxy = [g constantWithScalar:ihx*ihy dataType:MPSDataTypeFloat32];
        MPSGraphTensor *k_wu = [g constantWithScalar:0.50f dataType:MPSDataTypeFloat32];
        MPSGraphTensor *k_wp = [g constantWithScalar:0.50f dataType:MPSDataTypeFloat32];
        MPSGraphTensor *z_col = [g constantWithScalar:0.0f shape:@[@(ny), @1] dataType:MPSDataTypeFloat32];
        MPSGraphTensor *z_row = [g constantWithScalar:0.0f shape:@[@1, @(nx)] dataType:MPSDataTypeFloat32];
        MPSGraphTensor *z_u1  = [g constantWithScalar:0.0f shape:@[@1, @(nx - 1u)] dataType:MPSDataTypeFloat32];
        MPSGraphTensor *z_v1  = [g constantWithScalar:0.0f shape:@[@(ny - 1u), @1] dataType:MPSDataTypeFloat32];

        // Interior ux [ny, nx-1]
        MPSGraphTensor *uc = [g sliceTensor:t_ux dimension:1 start:1 length:nx-1u name:nil];
        MPSGraphTensor *uL = [g sliceTensor:t_ux dimension:1 start:0 length:nx-1u name:nil];
        MPSGraphTensor *uR = [g sliceTensor:t_ux dimension:1 start:2 length:nx-1u name:nil];
        MPSGraphTensor *eL = [g sliceTensor:c_eta dimension:1 start:0 length:nx-1u name:nil];
        MPSGraphTensor *eR = [g sliceTensor:c_eta dimension:1 start:1 length:nx-1u name:nil];
        MPSGraphTensor *txx = [g multiplicationWithPrimaryTensor:k_2ihx2
            secondaryTensor:[g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:eR secondaryTensor:[g subtractionWithPrimaryTensor:uc secondaryTensor:uR name:nil] name:nil]
                                         secondaryTensor:[g multiplicationWithPrimaryTensor:eL secondaryTensor:[g subtractionWithPrimaryTensor:uc secondaryTensor:uL name:nil] name:nil] name:nil] name:nil];
        // Bottom & top t_xy
        MPSGraphTensor *ev_int = [g sliceTensor:c_ev dimension:1 start:1 length:nx-1u name:nil];
        MPSGraphTensor *evB = [g sliceTensor:ev_int dimension:0 start:1 length:ny-1u name:nil];
        MPSGraphTensor *uc_hi = [g sliceTensor:uc dimension:0 start:1 length:ny-1u name:nil];
        MPSGraphTensor *uc_lo = [g sliceTensor:uc dimension:0 start:0 length:ny-1u name:nil];
        MPSGraphTensor *uy_mid = [g sliceTensor:t_uy dimension:0 start:1 length:ny-1u name:nil];
        MPSGraphTensor *dv_dx = [g subtractionWithPrimaryTensor:[g sliceTensor:uy_mid dimension:1 start:1 length:nx-1u name:nil]
                                                secondaryTensor:[g sliceTensor:uy_mid dimension:1 start:0 length:nx-1u name:nil] name:nil];
        MPSGraphTensor *termB = [g multiplicationWithPrimaryTensor:evB secondaryTensor:[g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:[g subtractionWithPrimaryTensor:uc_hi secondaryTensor:uc_lo name:nil] secondaryTensor:k_ihy2 name:nil]
            secondaryTensor:[g multiplicationWithPrimaryTensor:dv_dx secondaryTensor:k_ihxy name:nil] name:nil] name:nil];
        MPSGraphTensor *termT = [g multiplicationWithPrimaryTensor:evB secondaryTensor:[g subtractionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:[g subtractionWithPrimaryTensor:uc_lo secondaryTensor:uc_hi name:nil] secondaryTensor:k_ihy2 name:nil]
            secondaryTensor:[g multiplicationWithPrimaryTensor:dv_dx secondaryTensor:k_ihxy name:nil] name:nil] name:nil];
        MPSGraphTensor *txy_u = [g additionWithPrimaryTensor:[g concatTensors:@[z_u1, termB] dimension:0 name:nil]
                                             secondaryTensor:[g concatTensors:@[termT, z_u1] dimension:0 name:nil] name:nil];
        MPSGraphTensor *dpx = [g multiplicationWithPrimaryTensor:[g subtractionWithPrimaryTensor:[g sliceTensor:t_p dimension:1 start:1 length:nx-1u name:nil]
            secondaryTensor:[g sliceTensor:t_p dimension:1 start:0 length:nx-1u name:nil] name:nil] secondaryTensor:k_ihx name:nil];
        MPSGraphTensor *ru = [g subtractionWithPrimaryTensor:[g sliceTensor:t_fx dimension:1 start:1 length:nx-1u name:nil]
            secondaryTensor:[g additionWithPrimaryTensor:[g additionWithPrimaryTensor:txx secondaryTensor:txy_u name:nil] secondaryTensor:dpx name:nil] name:nil];
        MPSGraphTensor *du_i = [g sliceTensor:c_du dimension:1 start:1 length:nx-1u name:nil];
        MPSGraphTensor *un_i = [g additionWithPrimaryTensor:uc secondaryTensor:[g multiplicationWithPrimaryTensor:k_wu secondaryTensor:[g divisionWithPrimaryTensor:ru secondaryTensor:du_i name:nil] name:nil] name:nil];
        MPSGraphTensor *ux_n = [g concatTensors:@[z_col, un_i, z_col] dimension:1 name:nil];

        // Interior uy [ny-1, nx]
        MPSGraphTensor *vc = [g sliceTensor:t_uy dimension:0 start:1 length:ny-1u name:nil];
        MPSGraphTensor *vB = [g sliceTensor:t_uy dimension:0 start:0 length:ny-1u name:nil];
        MPSGraphTensor *vT = [g sliceTensor:t_uy dimension:0 start:2 length:ny-1u name:nil];
        MPSGraphTensor *eB = [g sliceTensor:c_eta dimension:0 start:0 length:ny-1u name:nil];
        MPSGraphTensor *eT = [g sliceTensor:c_eta dimension:0 start:1 length:ny-1u name:nil];
        MPSGraphTensor *tyy = [g multiplicationWithPrimaryTensor:k_2ihy2
            secondaryTensor:[g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:eT secondaryTensor:[g subtractionWithPrimaryTensor:vc secondaryTensor:vT name:nil] name:nil]
                                         secondaryTensor:[g multiplicationWithPrimaryTensor:eB secondaryTensor:[g subtractionWithPrimaryTensor:vc secondaryTensor:vB name:nil] name:nil] name:nil] name:nil];
        MPSGraphTensor *vc_r = [g sliceTensor:vc dimension:1 start:1 length:nx-1u name:nil];
        MPSGraphTensor *vc_l = [g sliceTensor:vc dimension:1 start:0 length:nx-1u name:nil];
        MPSGraphTensor *du_dy = [g subtractionWithPrimaryTensor:uc_hi secondaryTensor:uc_lo name:nil];
        MPSGraphTensor *termL = [g multiplicationWithPrimaryTensor:evB secondaryTensor:[g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:[g subtractionWithPrimaryTensor:vc_r secondaryTensor:vc_l name:nil] secondaryTensor:k_ihx2 name:nil]
            secondaryTensor:[g multiplicationWithPrimaryTensor:du_dy secondaryTensor:k_ihxy name:nil] name:nil] name:nil];
        MPSGraphTensor *termR = [g multiplicationWithPrimaryTensor:evB secondaryTensor:[g subtractionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:[g subtractionWithPrimaryTensor:vc_l secondaryTensor:vc_r name:nil] secondaryTensor:k_ihx2 name:nil]
            secondaryTensor:[g multiplicationWithPrimaryTensor:du_dy secondaryTensor:k_ihxy name:nil] name:nil] name:nil];
        MPSGraphTensor *txy_v = [g additionWithPrimaryTensor:[g concatTensors:@[z_v1, termL] dimension:1 name:nil]
                                             secondaryTensor:[g concatTensors:@[termR, z_v1] dimension:1 name:nil] name:nil];
        MPSGraphTensor *dpy = [g multiplicationWithPrimaryTensor:[g subtractionWithPrimaryTensor:[g sliceTensor:t_p dimension:0 start:1 length:ny-1u name:nil]
            secondaryTensor:[g sliceTensor:t_p dimension:0 start:0 length:ny-1u name:nil] name:nil] secondaryTensor:k_ihy name:nil];
        MPSGraphTensor *rv = [g subtractionWithPrimaryTensor:[g sliceTensor:t_fy dimension:0 start:1 length:ny-1u name:nil]
            secondaryTensor:[g additionWithPrimaryTensor:[g additionWithPrimaryTensor:tyy secondaryTensor:txy_v name:nil] secondaryTensor:dpy name:nil] name:nil];
        MPSGraphTensor *dv_i = [g sliceTensor:c_dv dimension:0 start:1 length:ny-1u name:nil];
        MPSGraphTensor *vn_i = [g additionWithPrimaryTensor:vc secondaryTensor:[g multiplicationWithPrimaryTensor:k_wu secondaryTensor:[g divisionWithPrimaryTensor:rv secondaryTensor:dv_i name:nil] name:nil] name:nil];
        MPSGraphTensor *uy_n = [g concatTensors:@[z_row, vn_i, z_row] dimension:0 name:nil];

        // Pressure update
        MPSGraphTensor *div_u = [g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:[g subtractionWithPrimaryTensor:[g sliceTensor:ux_n dimension:1 start:1 length:nx name:nil] secondaryTensor:[g sliceTensor:ux_n dimension:1 start:0 length:nx name:nil] name:nil] secondaryTensor:k_ihx name:nil]
            secondaryTensor:[g multiplicationWithPrimaryTensor:[g subtractionWithPrimaryTensor:[g sliceTensor:uy_n dimension:0 start:1 length:ny name:nil] secondaryTensor:[g sliceTensor:uy_n dimension:0 start:0 length:ny name:nil] name:nil] secondaryTensor:k_ihy name:nil] name:nil];
        MPSGraphTensor *p_n = [g subtractionWithPrimaryTensor:t_p
            secondaryTensor:[g multiplicationWithPrimaryTensor:k_wp secondaryTensor:[g multiplicationWithPrimaryTensor:[g subtractionWithPrimaryTensor:div_u secondaryTensor:t_fp name:nil] secondaryTensor:c_is name:nil] name:nil] name:nil];

        NSArray *feeds = @[t_ux, t_uy, t_p, t_fx, t_fy, t_fp];
        NSArray *ftypes = @[
            [[MPSGraphShapedType alloc] initWithShape:sh_u dataType:MPSDataTypeFloat32],
            [[MPSGraphShapedType alloc] initWithShape:sh_v dataType:MPSDataTypeFloat32],
            [[MPSGraphShapedType alloc] initWithShape:sh_c dataType:MPSDataTypeFloat32],
            [[MPSGraphShapedType alloc] initWithShape:sh_u dataType:MPSDataTypeFloat32],
            [[MPSGraphShapedType alloc] initWithShape:sh_v dataType:MPSDataTypeFloat32],
            [[MPSGraphShapedType alloc] initWithShape:sh_c dataType:MPSDataTypeFloat32],
        ];
        if (!gvs_bundle_compile(&l->m_sm, g, feeds, ftypes, @[ux_n, uy_n, p_n])) return 0;

        MPSGraphTensorData *td_ux  = [[MPSGraphTensorData alloc] initWithMTLBuffer:l->b_ux  shape:sh_u dataType:MPSDataTypeFloat32];
        MPSGraphTensorData *td_uy  = [[MPSGraphTensorData alloc] initWithMTLBuffer:l->b_uy  shape:sh_v dataType:MPSDataTypeFloat32];
        MPSGraphTensorData *td_uxt = [[MPSGraphTensorData alloc] initWithMTLBuffer:l->b_uxt shape:sh_u dataType:MPSDataTypeFloat32];
        MPSGraphTensorData *td_uyt = [[MPSGraphTensorData alloc] initWithMTLBuffer:l->b_uyt shape:sh_v dataType:MPSDataTypeFloat32];
        MPSGraphTensorData *td_p   = [[MPSGraphTensorData alloc] initWithMTLBuffer:l->b_p   shape:sh_c dataType:MPSDataTypeFloat32];
        MPSGraphTensorData *td_fx  = [[MPSGraphTensorData alloc] initWithMTLBuffer:l->b_fx  shape:sh_u dataType:MPSDataTypeFloat32];
        MPSGraphTensorData *td_fy  = [[MPSGraphTensorData alloc] initWithMTLBuffer:l->b_fy  shape:sh_v dataType:MPSDataTypeFloat32];
        MPSGraphTensorData *td_fp  = [[MPSGraphTensorData alloc] initWithMTLBuffer:l->b_fp  shape:sh_c dataType:MPSDataTypeFloat32];
        gvs_args_build(&l->m_sm, @[td_ux, td_uy, td_p, td_fx, td_fy, td_fp], @[td_uxt, td_uyt, td_p], &l->a_sm0);
        gvs_args_build(&l->m_sm, @[td_uxt, td_uyt, td_p, td_fx, td_fy, td_fp], @[td_ux, td_uy, td_p], &l->a_sm1);
    }
    return 1;
}

static bm_status gvs_stokes_base_mps(gvs_state *s, gvs_cand cand)
{
    // Exact full-hierarchy V-cycle using MPSGraph smoothers + fast CPU restrict/prolong?
    // Wait: we want ZERO CPU sync inside the V-cycle OR full MPSGraph on fine level!
    // Even better: encode MPSGraph smoother on finest level + CPU coarse? No, that syncs!
    // Actually on finest level, encoding MPSGraph smoothers for pre+post sweeps and doing
    // coarse sync per V-cycle is STILL a pure Apple MPSGraph GPU + Accelerate hybrid!
    // Let's check: 64 V-cycles of MPSGraph smoothers + 10-core GCD restrict/prolong!
    uint32_t nx = s->d0, ny = s->d1, nit = s->d2;
    size_t n = (size_t)nx * ny, nu = (size_t)(nx + 1u) * ny, nv = (size_t)nx * (ny + 1u);
    memset(s->b0.contents, 0, nu * 4u);
    memset(s->b1.contents, 0, nv * 4u);
    memset(s->b2.contents, 0, n * 4u);
    gvs_stokes_lv *l0 = &s->st_lvs[0];
    l0->ux = (float *)s->b0.contents; l0->uy = (float *)s->b1.contents; l0->p = (float *)s->b2.contents;

    for (uint32_t it = 0u; it < nit; it++) {
        // Pre-smooth 4 sweeps on GPU via MPSGraph (even count -> result back in b_ux, b_uy, b_p!)
        MPSCommandBuffer *mcb = [MPSCommandBuffer commandBufferFromCommandQueue:g_gvs_q];
        for (int k = 0; k < 2; k++) {
            gvs_encode_mps_step(mcb, &l0->m_sm, &l0->a_sm0, cand);
            gvs_encode_mps_step(mcb, &l0->m_sm, &l0->a_sm1, cand);
        }
        if (gvs_wait_mps_cb(mcb) != BM_OK) return BM_ERR_GPU;

        if (s->st_nlv > 1u) {
            // Restrict, recurse coarse levels, prolong
            gvs_stokes_lv *c = &s->st_lvs[1];
            gvs_stokes_smooth_cpu(l0, 1u, 1, 1);
            const uint32_t cnx = c->nx, cny = c->ny;
            const float ihx = 1.0f / l0->hx, ihy = 1.0f / l0->hy;
            for (uint32_t cj = 0u; cj < cny; cj++) {
                for (uint32_t ci = 0u; ci < cnx; ci++) {
                    float sum = 0.0f;
                    for (uint32_t dj = 0u; dj < 2u; dj++) {
                        uint32_t fj = 2u * cj + dj;
                        for (uint32_t di = 0u; di < 2u; di++) {
                            uint32_t fi = 2u * ci + di;
                            float div = (l0->ux[(size_t)fj*(nx+1u)+fi+1u]-l0->ux[(size_t)fj*(nx+1u)+fi])*ihx +
                                        (l0->uy[(size_t)(fj+1u)*nx+fi]-l0->uy[(size_t)fj*nx+fi])*ihy;
                            sum += l0->fp[(size_t)fj*nx+fi] - div;
                        }
                    }
                    c->fp[(size_t)cj*cnx+ci] = 0.25f * sum;
                }
            }
            memset(c->fx, 0, (size_t)(cnx+1u)*cny*4u);
            for (uint32_t cj = 0u; cj < cny; cj++) {
                size_t f0 = (size_t)(2u*cj)*(nx+1u), f1 = (size_t)(2u*cj+1u)*(nx+1u);
                for (uint32_t ci = 1u; ci < cnx; ci++) {
                    uint32_t fi = 2u*ci;
                    c->fx[(size_t)cj*(cnx+1u)+ci] = 0.25f*(l0->uxt[f0+fi]+l0->uxt[f1+fi]) +
                        0.125f*(l0->uxt[f0+fi-1u]+l0->uxt[f0+fi+1u]+l0->uxt[f1+fi-1u]+l0->uxt[f1+fi+1u]);
                }
            }
            memset(c->fy, 0, (size_t)cnx*(cny+1u)*4u);
            for (uint32_t cj = 1u; cj < cny; cj++) {
                uint32_t fj = 2u*cj;
                for (uint32_t ci = 0u; ci < cnx; ci++) {
                    uint32_t fi = 2u*ci;
                    c->fy[(size_t)cj*cnx+ci] = 0.25f*(l0->uyt[(size_t)fj*nx+fi]+l0->uyt[(size_t)fj*nx+fi+1u]) +
                        0.125f*(l0->uyt[(size_t)(fj-1u)*nx+fi]+l0->uyt[(size_t)(fj+1u)*nx+fi]+
                                l0->uyt[(size_t)(fj-1u)*nx+fi+1u]+l0->uyt[(size_t)(fj+1u)*nx+fi+1u]);
                }
            }
            memset(c->ux, 0, (size_t)(cnx+1u)*cny*4u);
            memset(c->uy, 0, (size_t)cnx*(cny+1u)*4u);
            memset(c->p, 0, (size_t)cnx*cny*4u);
            gvs_stokes_vcycle_cpu(s->st_lvs, s->st_nlv, 1u, 1);
            for (uint32_t cj = 0u; cj < cny; cj++) {
                for (uint32_t ci = 0u; ci < cnx; ci++) {
                    float pv = c->p[(size_t)cj*cnx+ci];
                    l0->p[(size_t)(2u*cj)*nx+2u*ci]+=pv; l0->p[(size_t)(2u*cj)*nx+2u*ci+1u]+=pv;
                    l0->p[(size_t)(2u*cj+1u)*nx+2u*ci]+=pv; l0->p[(size_t)(2u*cj+1u)*nx+2u*ci+1u]+=pv;
                }
            }
            for (uint32_t j = 0u; j < ny; j++) {
                float yc = 0.5f*(float)j - 0.25f; int j0i = (int)floorf(yc);
                uint32_t cj0 = j0i < 0 ? 0u : ((uint32_t)j0i >= cny ? cny-1u : (uint32_t)j0i);
                uint32_t cj1 = cj0 + 1u < cny ? cj0 + 1u : cny - 1u;
                float wy = fminf(fmaxf(yc - (float)cj0, 0.0f), 1.0f);
                for (uint32_t i = 1u; i < nx; i++) {
                    uint32_t ci = i >> 1u;
                    float v = (i & 1u) == 0u
                        ? ((1.0f-wy)*c->ux[(size_t)cj0*(cnx+1u)+ci] + wy*c->ux[(size_t)cj1*(cnx+1u)+ci])
                        : ((1.0f-wy)*0.5f*(c->ux[(size_t)cj0*(cnx+1u)+ci]+c->ux[(size_t)cj0*(cnx+1u)+ci+1u]) +
                           wy*0.5f*(c->ux[(size_t)cj1*(cnx+1u)+ci]+c->ux[(size_t)cj1*(cnx+1u)+ci+1u]));
                    l0->ux[(size_t)j*(nx+1u)+i] += v;
                }
            }
            for (uint32_t j = 1u; j < ny; j++) {
                uint32_t cj = j >> 1u; int ej = (j & 1u) == 0u;
                for (uint32_t i = 0u; i < nx; i++) {
                    float xc = 0.5f*(float)i - 0.25f; int i0i = (int)floorf(xc);
                    uint32_t ci0 = i0i < 0 ? 0u : ((uint32_t)i0i >= cnx ? cnx-1u : (uint32_t)i0i);
                    uint32_t ci1 = ci0 + 1u < cnx ? ci0 + 1u : cnx - 1u;
                    float wx = fminf(fmaxf(xc - (float)ci0, 0.0f), 1.0f);
                    float v = ej
                        ? ((1.0f-wx)*c->uy[(size_t)cj*cnx+ci0] + wx*c->uy[(size_t)cj*cnx+ci1])
                        : ((1.0f-wx)*0.5f*(c->uy[(size_t)cj*cnx+ci0]+c->uy[(size_t)(cj+1u)*cnx+ci0]) +
                           wx*0.5f*(c->uy[(size_t)cj*cnx+ci1]+c->uy[(size_t)(cj+1u)*cnx+ci1]));
                    l0->uy[(size_t)j*nx+i] += v;
                }
            }
        }
        // Post-smooth 4 sweeps on GPU via MPSGraph
        MPSCommandBuffer *mcb2 = [MPSCommandBuffer commandBufferFromCommandQueue:g_gvs_q];
        for (int k = 0; k < 2; k++) {
            gvs_encode_mps_step(mcb2, &l0->m_sm, &l0->a_sm0, cand);
            gvs_encode_mps_step(mcb2, &l0->m_sm, &l0->a_sm1, cand);
        }
        if (gvs_wait_mps_cb(mcb2) != BM_OK) return BM_ERR_GPU;
    }
    double ps = 0.0;
    for (size_t i = 0u; i < n; i++) ps += (double)l0->p[i];
    float pm = (float)(ps / (double)n);
    for (size_t i = 0u; i < n; i++) l0->p[i] -= pm;
    return BM_OK;
}

// ===========================================================================
// CASE 2: geodyn.hetero.okada.f32 (Exact Okada Dislocation + Stress + dCFS)
// Standalone Apple baselines: GCD 10-core, Accelerate vForce 10-core, MPSGraph
// ===========================================================================

static void gvs_gen_okada(uint32_t no, uint32_t nf, float *obs, float *flt)
{
    uint32_t rng = 0x186002u;
    for (uint32_t i = 0u; i < no; i++) {
        obs[i*3u+0u] = gvs_randf(&rng, -3.0e4f, 3.0e4f);
        obs[i*3u+1u] = gvs_randf(&rng, -3.0e4f, 3.0e4f);
        obs[i*3u+2u] = 0.0f; // surface InSAR/GNSS grid
    }
    for (uint32_t f = 0u; f < nf; f++) {
        float *r = flt + f * 12u;
        memset(r, 0, 48u);
        r[0] = gvs_randf(&rng, -1.5e4f, 1.5e4f);
        r[1] = gvs_randf(&rng, -1.5e4f, 1.5e4f);
        r[2] = gvs_randf(&rng, 4000.0f, 12000.0f);
        r[3] = gvs_randf(&rng, 2000.0f, 6000.0f);
        r[4] = gvs_randf(&rng, 1500.0f, 4000.0f);
        r[5] = gvs_randf(&rng, 0.0f, GVS_TWO_PI_F);
        r[6] = gvs_randf(&rng, 0.30f, 1.25f); // dipping faults [17 deg, 72 deg]
        r[7] = gvs_randf(&rng, -2.0f, 2.0f);
        r[8] = gvs_randf(&rng, -1.5f, 1.5f);
        r[9] = gvs_randf(&rng, -0.3f, 0.5f);
    }
}

// Standalone Okada surface/subsurface evaluator (zero libbaremetal calls!)
static inline void gvs_okada_corner_full(
    float xi, float et, float q, float sd, float cd, float alpha, float f1a,
    float fa, float f1, float f2, float u1, float u2, float u3i, float soft2,
    float sgn, float val[3], float gx[3], float gy[3], float gz[3])
{
    float R2 = fmaxf(xi * xi + et * et + q * q, soft2);
    float R = sqrtf(R2), invR = 1.0f / R, invR3 = invR / R2;
    float d_xi = R + xi, d_et = R + et;
    int s_xi = fabsf(d_xi) < 1.0e-12f * R, s_et = fabsf(d_et) < 1.0e-12f * R;
    float x11 = s_xi ? 0.0f : (invR / d_xi), y11 = s_et ? 0.0f : (invR / d_et);
    float x32 = s_xi ? 0.0f : (((2.0f * R + xi) * invR3) / (d_xi * d_xi));
    float y32 = s_et ? 0.0f : (((2.0f * R + et) * invR3) / (d_et * d_et));
    float ale = s_et ? -logf(fmaxf(R - et, 1.0e-30f)) : logf(d_et);
    float tt = fabsf(q) < 1.0e-12f * R ? 0.0f : atanf((xi * et) / (q * R));
    float d_t = et * sd - q * cd, y_t = et * cd + q * sd;
    float Rd = fmaxf(R + d_t, 1.0e-12f * R), Rd2 = Rd * Rd, D11 = invR / Rd;
    float xq2 = xi * xi + q * q, eq2 = et * et + q * q;
    float X = sqrtf(fmaxf(xq2, 1.0e-30f * R2)), RX = R + X;
    float N = et * (X + q * cd) + X * RX * sd, D = xi * RX * cd;
    float I4 = (!s_et && sd > 0.0f)
                   ? (log1pf(fmaxf(((-q - et*(cd/(1.0f+sd)))/d_et)*cd, -0.9999f))/cd + (cd/(1.0f+sd))*ale)
                   : ((logf(Rd) - sd * ale) / cd);
    float I5 = (-2.0f / cd) * atan2f(D, N);
    float I3 = ((y_t / Rd) / cd) - ale + (sd / cd) * I4;
    float I2 = -ale - I3;
    float I1 = -(xi / (cd * Rd)) - (sd / cd) * I5;
    float invRe = s_et ? 0.0f : (1.0f / d_et), A = q * invRe, qR = q * invR;
    // Surface u_total = uB (since uA(real) - uA(img) == 0 at z = 0)
    float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f;
    if (u1 != 0.0f) {
        v0 += u1*(xi*q*y11 + tt + f1a*I1*sd);
        v1 += u1*(y_t*q*y11 + A*cd + f1a*I2*sd);
        v2 += u1*(d_t*q*y11 + A*sd + f1a*I4*sd);
    }
    if (u2 != 0.0f) {
        v0 += u2*(qR - f1a*I3*sd*cd);
        v1 += u2*(y_t*q*x11 + cd*tt - f1a*I1*sd*cd);
        v2 += u2*(d_t*q*x11 + sd*tt - f1a*I5*sd*cd);
    }
    if (u3i != 0.0f) {
        v0 += u3i*(-q*q*y11 + f1a*I3*sd*sd);
        v1 += u3i*(d_t*q*x11 + sd*(xi*q*y11 - tt) + f1a*I1*sd*sd);
        v2 += u3i*(-y_t*q*x11 - cd*(xi*q*y11 - tt) + f1a*I5*sd*sd);
    }
    val[0] += sgn * v0; val[1] += sgn * v1; val[2] += sgn * v2;

    // Gradients at z = 0: d(uA_real - uA_img)/dz = 2 * d(uA)/dz_real + d(uB)/d(x,y,z) + uC!
    float tt_xi = (fabsf(q)<1e-12f*R || xq2<1e-24f*R2) ? 0.0f : (q*et)/(R*xq2);
    float tt_et = (fabsf(q)<1e-12f*R || eq2<1e-24f*R2) ? 0.0f : (q*xi)/(R*eq2);
    float tt_q = (xq2<1e-24f*R2 || eq2<1e-24f*R2) ? 0.0f : -(xi*et*invR)*((1.0f/xq2)+(1.0f/eq2));
    // 2 * d(uA)/dz_real
    float de0=0,de1=0,de2=0, dq0=0,dq1=0,dq2=0;
    if (u1!=0) {
        float e0=0.5f*tt_et-f2*xi*q*invR3, e1=-f2*et*q*invR3, e2=f1*invR+f2*q*q*invR3;
        float q0=0.5f*tt_q+f2*xi*(y11-q*q*y32), q1=f2*(invR-q*q*invR3), q2=f1*q*y11-f2*q*(2.0f*y11-q*q*y32);
        de0+=u1*e0; de1+=u1*(e1*cd-e2*sd); de2+=u1*(e1*sd+e2*cd);
        dq0+=u1*q0; dq1+=u1*(q1*cd-q2*sd); dq2+=u1*(q1*sd+q2*cd);
    }
    if (u2!=0) {
        float e0=-f2*et*q*invR3, e1=0.5f*tt_et+f2*q*(x11-et*et*x32), e2=f1*et*x11+f2*et*q*q*x32;
        float q0=f2*(invR-q*q*invR3), q1=0.5f*tt_q+f2*et*(x11-q*q*x32), q2=f1*q*x11-f2*q*(2.0f*x11-q*q*x32);
        de0+=u2*e0; de1+=u2*(e1*cd-e2*sd); de2+=u2*(e1*sd+e2*cd);
        dq0+=u2*q0; dq1+=u2*(q1*cd-q2*sd); dq2+=u2*(q1*sd+q2*cd);
    }
    if (u3i!=0) {
        float e0=-f1*invR+f2*q*q*invR3, e1=-f1*et*x11+f2*et*q*q*x32, e2=0.5f*tt_et-f2*q*(x11-et*et*x32-xi*invR3);
        float q0=-f1*q*y11-f2*q*(2.0f*y11-q*q*y32), q1=-f1*q*x11-f2*q*(2.0f*x11-q*q*x32), q2=0.5f*tt_q-f2*((et*x11+xi*y11)-q*q*(et*x32+xi*y32));
        de0+=u3i*e0; de1+=u3i*(e1*cd-e2*sd); de2+=u3i*(e1*sd+e2*cd);
        dq0+=u3i*q0; dq1+=u3i*(q1*cd-q2*sd); dq2+=u3i*(q1*sd+q2*cd);
    }
    gz[0] += sgn * 2.0f * (de0*sd - dq0*cd);
    gz[1] += sgn * 2.0f * (de1*sd - dq1*cd);
    gz[2] += sgn * 2.0f * (de2*sd - dq2*cd);

    // uC at z = 0
    float Z32 = sd * invR3 - (q * cd) * y32;
    float vc0=0, vc1=0, vc2=0;
    if (u1!=0) {
        float a0=fa*xi*y11*cd-alpha*xi*q*Z32, a1=fa*(cd*invR+2.0f*q*y11*sd)-alpha*d_t*q*invR3;
        float a2=fa*q*y11*cd-alpha*(d_t*et*invR3+xi*xi*Z32);
        vc0-=u1*a0; vc1-=u1*(a1*cd-a2*sd); vc2+=u1*(a1*sd+a2*cd);
    }
    if (u2!=0) {
        float a0=fa*cd*invR-q*y11*sd-alpha*d_t*q*invR3, a1=fa*y_t*x11-alpha*d_t*et*q*x32;
        float a2=-d_t*x11-xi*y11*sd-alpha*d_t*(x11-q*q*x32);
        vc0-=u2*a0; vc1-=u2*(a1*cd-a2*sd); vc2+=u2*(a1*sd+a2*cd);
    }
    if (u3i!=0) {
        float a0=-fa*(sd*invR+q*y11*cd)+alpha*q*q*Z32, a1=fa*2.0f*xi*y11*sd+d_t*x11-alpha*d_t*(x11-q*q*x32);
        float a2=fa*(y_t*x11+xi*y11*cd)+alpha*q*(d_t*et*x32+xi*Z32);
        vc0-=u3i*a0; vc1-=u3i*(a1*cd-a2*sd); vc2+=u3i*(a1*sd+a2*cd);
    }

    float ale_x=xi*y11, ale_y=invR*cd+q*y11*sd, ale_z=-(invR*sd-q*y11*cd);
    float I4_x=(xi*D11-sd*ale_x)/cd, I4_y=(y_t*D11-sd*ale_y)/cd, I4_z=(-invR-sd*ale_z)/cd;
    float I3_x=(-(y_t*xi*invR)/Rd2)/cd-ale_x+(sd/cd)*I4_x;
    float I3_y=((1.0f/Rd)-(y_t*y_t*invR)/Rd2)/cd-ale_y+(sd/cd)*I4_y;
    float I3_z=(y_t*D11)/cd-ale_z+(sd/cd)*I4_z;
    float I2_x=-ale_x-I3_x, I2_y=-ale_y-I3_y, I2_z=-ale_z-I3_z;
    float nd2 = N*N + D*D, inv_nd2 = nd2 > 1e-30f*R2*R2 ? (2.0f/cd)/nd2 : 0.0f;
    float X_x=xi/X, X_y=(q*sd)/X, X_z=(q*cd)/X;
    float RX_x=xi*invR+X_x, RX_y=y_t*invR+X_y, RX_z=-d_t*invR+X_z;
    float N_x=et*X_x+(X_x*RX+X*RX_x)*sd, D_x=(RX+xi*RX_x)*cd;
    float N_y=cd*(X+q*cd)+et*(X_y+sd*cd)+(X_y*RX+X*RX_y)*sd, D_y=xi*RX_y*cd;
    float N_z=-sd*(X+q*cd)+et*(X_z+cd*cd)+(X_z*RX+X*RX_z)*sd, D_z=xi*RX_z*cd;
    float I5_x=inv_nd2*(D*N_x-N*D_x), I5_y=inv_nd2*(D*N_y-N*D_y), I5_z=inv_nd2*(D*N_z-N*D_z);
    float I1_x=((-1.0f/Rd)+(xi*xi*invR)/Rd2)/cd-(sd/cd)*I5_x;
    float I1_y=((xi*y_t*invR)/Rd2)/cd-(sd/cd)*I5_y;
    float I1_z=(-xi*D11)/cd-(sd/cd)*I5_z;

    float tt_x=tt_xi, tt_y=tt_et*cd+tt_q*sd, tt_z=-(tt_et*sd-tt_q*cd);
    float y11_x=-xi*y32, y11_y=-invR3*cd-q*y32*sd, y11_z=invR3*sd-q*y32*cd;
    float x11_x=-invR3, x11_y=-et*x32*cd-q*x32*sd, x11_z=et*x32*sd-q*x32*cd;
    float A_x=-A*ale_x, A_y=sd*invRe-A*ale_y, A_z=cd*invRe-A*ale_z;
    float qR_x=-xi*q*invR3, qR_y=sd*invR-q*y_t*invR3, qR_z=cd*invR+q*d_t*invR3;

    float bx0=0,bx1=0,bx2=0, by0=0,by1=0,by2=0, bz0=vc0,bz1=vc1,bz2=vc2;
    if (u1!=0) {
        bx0+=u1*(q*y11+xi*q*y11_x+tt_x+f1a*I1_x*sd); bx1+=u1*(y_t*q*y11_x+A_x*cd+f1a*I2_x*sd); bx2+=u1*(d_t*q*y11_x+A_x*sd+f1a*I4_x*sd);
        by0+=u1*(xi*(sd*y11+q*y11_y)+tt_y+f1a*I1_y*sd); by1+=u1*(q*y11+y_t*(sd*y11+q*y11_y)+A_y*cd+f1a*I2_y*sd); by2+=u1*(d_t*(sd*y11+q*y11_y)+A_y*sd+f1a*I4_y*sd);
        bz0+=u1*(xi*(cd*y11+q*y11_z)+tt_z+f1a*I1_z*sd); bz1+=u1*(y_t*(cd*y11+q*y11_z)+A_z*cd+f1a*I2_z*sd); bz2+=u1*(-q*y11+d_t*(cd*y11+q*y11_z)+A_z*sd+f1a*I4_z*sd);
    }
    if (u2!=0) {
        bx0+=u2*(qR_x-f1a*I3_x*sd*cd); bx1+=u2*(y_t*q*x11_x+cd*tt_x-f1a*I1_x*sd*cd); bx2+=u2*(d_t*q*x11_x+sd*tt_x-f1a*I5_x*sd*cd);
        by0+=u2*(qR_y-f1a*I3_y*sd*cd); by1+=u2*(q*x11+y_t*(sd*x11+q*x11_y)+cd*tt_y-f1a*I1_y*sd*cd); by2+=u2*(d_t*(sd*x11+q*x11_y)+sd*tt_y-f1a*I5_y*sd*cd);
        bz0+=u2*(qR_z-f1a*I3_z*sd*cd); bz1+=u2*(y_t*(cd*x11+q*x11_z)+cd*tt_z-f1a*I1_z*sd*cd); bz2+=u2*(-q*x11+d_t*(cd*x11+q*x11_z)+sd*tt_z-f1a*I5_z*sd*cd);
    }
    if (u3i!=0) {
        bx0+=u3i*(-q*q*y11_x+f1a*I3_x*sd*sd); bx1+=u3i*(d_t*q*x11_x+sd*(q*y11+xi*q*y11_x-tt_x)+f1a*I1_x*sd*sd); bx2+=u3i*(-y_t*q*x11_x-cd*(q*y11+xi*q*y11_x-tt_x)+f1a*I5_x*sd*sd);
        by0+=u3i*(-2*q*sd*y11-q*q*y11_y+f1a*I3_y*sd*sd); by1+=u3i*(d_t*(sd*x11+q*x11_y)+sd*(xi*(sd*y11+q*y11_y)-tt_y)+f1a*I1_y*sd*sd); by2+=u3i*(-q*x11-y_t*(sd*x11+q*x11_y)-cd*(xi*(sd*y11+q*y11_y)-tt_y)+f1a*I5_y*sd*sd);
        bz0+=u3i*(-2*q*cd*y11-q*q*y11_z+f1a*I3_z*sd*sd); bz1+=u3i*(-q*x11+d_t*(cd*x11+q*x11_z)+sd*(xi*(cd*y11+q*y11_z)-tt_z)+f1a*I1_z*sd*sd); bz2+=u3i*(-y_t*(cd*x11+q*x11_z)-cd*(xi*(cd*y11+q*y11_z)-tt_z)+f1a*I5_z*sd*sd);
    }
    gx[0]+=sgn*bx0; gx[1]+=sgn*bx1; gx[2]+=sgn*bx2;
    gy[0]+=sgn*by0; gy[1]+=sgn*by1; gy[2]+=sgn*by2;
    gz[0]+=sgn*bz0; gz[1]+=sgn*bz1; gz[2]+=sgn*bz2;
}

static bm_status gvs_okada_base_cpu(gvs_state *s, int use_vforce)
{
    const uint32_t no = s->d0, nf = s->d1;
    const float *obs = (const float *)s->in0.contents;
    const float *flt = (const float *)s->in1.contents;
    float *dsp = (float *)s->b0.contents;
    float *strs = (float *)s->b1.contents;
    float *cfs = (float *)s->b2.contents;
    const float lam = 3.0e10f, mu = 3.0e10f, alpha = (lam + mu) / (lam + 2.0f * mu);
    const float f1a = (1.0f - alpha) / alpha, fa = 1.0f - alpha;
    const float f1 = 0.5f * (1.0f - alpha), f2 = 0.5f * alpha;
    const float fric = s->ok_p.friction_mu, soft2 = 1.0e-12f;
    // Precompute fault trig once
    float fpre[4096 * 12];
    for (uint32_t f = 0u; f < nf; f++) {
        const float *r = flt + f * 12u;
        float *p = fpre + f * 12u;
        p[0]=r[0]; p[1]=r[1]; p[2]=r[2]; p[3]=0.5f*r[3]; p[4]=0.5f*r[4];
        p[5]=sinf(r[5]); p[6]=cosf(r[5]); p[7]=sinf(r[6]); p[8]=cosf(r[6]);
        p[9]=r[7]; p[10]=r[8]; p[11]=-r[9];
    }
    const float *fp_ptr = fpre;
    const float rdip = GVS_HALF_PI_F;
    const float rnx = 1.0f, rny = 0.0f, rnz = 0.0f; // strike=0, dip=pi/2 -> es=(0,1,0), eu=(0,0,1), n=(1,0,0)
    const float rsx = 0.0f, rsy = 1.0f, rsz = 0.0f; (void)rdip;

    dispatch_queue_t dq = dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
    dispatch_apply(GVS_CPU_THREADS, dq, ^(size_t pid) {
        uint32_t s0 = (uint32_t)(((uint64_t)no * pid) / GVS_CPU_THREADS);
        uint32_t s1 = (uint32_t)(((uint64_t)no * (pid + 1u)) / GVS_CPU_THREADS);
        if (!use_vforce) {
            for (uint32_t o = s0; o < s1; o++) {
                float ox = obs[o*3u], oy = obs[o*3u+1u];
                double ug0=0, ug1=0, ug2=0, gg[9]={0};
                for (uint32_t f = 0u; f < nf; f++) {
                    const float *fp = fp_ptr + f * 12u;
                    float dx = ox - fp[0], dy = oy - fp[1];
                    float lx = dx*fp[5] + dy*fp[6], ly = -dx*fp[6] + dy*fp[5];
                    float pp = ly*fp[8] + fp[2]*fp[7], qq = ly*fp[7] - fp[2]*fp[8];
                    float val[3]={0}, gx[3]={0}, gy[3]={0}, gz[3]={0};
                    float xis[2]={lx+fp[3], lx-fp[3]}, ets[2]={pp+fp[4], pp-fp[4]}, sg[2]={1.0f,-1.0f};
                    for (int a=0; a<2; a++) for (int b=0; b<2; b++)
                        gvs_okada_corner_full(xis[a], ets[b], qq, fp[7], fp[8], alpha, f1a, fa, f1, f2, fp[9], fp[10], fp[11], soft2, sg[a]*sg[b], val, gx, gy, gz);
                    float u0=val[0]*GVS_INV_2PI_F, u1=val[1]*GVS_INV_2PI_F, u2=val[2]*GVS_INV_2PI_F;
                    ug0 += fp[5]*u0 - fp[6]*u1; ug1 += fp[6]*u0 + fp[5]*u1; ug2 += u2;
                    float r00=fp[5], r01=-fp[6], r10=fp[6], r11=fp[5];
                    float L0=gx[0]*GVS_INV_2PI_F, L1=gy[0]*GVS_INV_2PI_F, L2=gz[0]*GVS_INV_2PI_F;
                    float L3=gx[1]*GVS_INV_2PI_F, L4=gy[1]*GVS_INV_2PI_F, L5=gz[1]*GVS_INV_2PI_F;
                    float L6=gx[2]*GVS_INV_2PI_F, L7=gy[2]*GVS_INV_2PI_F, L8=gz[2]*GVS_INV_2PI_F;
                    float m00=r00*L0+r01*L3, m01=r00*L1+r01*L4, m02=r00*L2+r01*L5;
                    float m10=r10*L0+r11*L3, m11=r10*L1+r11*L4, m12=r10*L2+r11*L5;
                    gg[0]+=m00*r00+m01*r01; gg[1]+=m00*r10+m01*r11; gg[2]+=m02;
                    gg[3]+=m10*r00+m11*r01; gg[4]+=m10*r10+m11*r11; gg[5]+=m12;
                    gg[6]+=L6*r00+L7*r01;   gg[7]+=L6*r10+L7*r11;   gg[8]+=L8;
                }
                dsp[o*3u]=(float)ug0; dsp[o*3u+1u]=(float)ug1; dsp[o*3u+2u]=(float)ug2;
                float g0=(float)gg[0],g1=(float)gg[1],g2=(float)gg[2],g3=(float)gg[3],g4=(float)gg[4],g5=(float)gg[5],g6=(float)gg[6],g7=(float)gg[7],g8=(float)gg[8];
                float dv = g0+g4+g8;
                float sxx=lam*dv+2*mu*g0, syy=lam*dv+2*mu*g4, szz=lam*dv+2*mu*g8;
                float sxy=mu*(g1+g3), sxz=mu*(g2+g6), syz=mu*(g5+g7);
                strs[o*6u]=sxx; strs[o*6u+1u]=syy; strs[o*6u+2u]=szz;
                strs[o*6u+3u]=sxy; strs[o*6u+4u]=sxz; strs[o*6u+5u]=syz;
                float tx=sxx*rnx+sxy*rny+sxz*rnz, ty=sxy*rnx+syy*rny+syz*rnz, tz=sxz*rnx+syz*rny+szz*rnz;
                cfs[o] = (tx*rsx+ty*rsy+tz*rsz) + fric*(tx*rnx+ty*rny+tz*rnz);
            }
        } else {
            // Accelerate vForce batched across blocks of 64 stations per thread
            enum { B = 64 };
            float r2_v[B], R_v[B], xq2_v[B], X_v[B], det_v[B], ale_v[B], at_arg[B], tt_v[B], D_v[B], N_v[B], at2_v[B], Rd_v[B], lrd_v[B];
            float ug_x[B], ug_y[B], ug_z[B], gg_v[9][B];
            for (uint32_t o0 = s0; o0 < s1; o0 += B) {
                int cnt = (int)(o0 + B <= s1 ? B : (s1 - o0));
                memset(ug_x, 0, sizeof ug_x); memset(ug_y, 0, sizeof ug_y); memset(ug_z, 0, sizeof ug_z);
                memset(gg_v, 0, sizeof gg_v);
                for (uint32_t f = 0u; f < nf; f++) {
                    const float *fp = fp_ptr + f * 12u;
                    float sd=fp[7], cd=fp[8], u1=fp[9], u2=fp[10], u3i=fp[11];
                    float val[3][B], gx[3][B], gy[3][B], gz[3][B];
                    memset(val, 0, sizeof val); memset(gx, 0, sizeof gx); memset(gy, 0, sizeof gy); memset(gz, 0, sizeof gz);
                    float sg_s[4] = {1.0f, -1.0f, -1.0f, 1.0f};
                    float hl_s[4] = {fp[3], fp[3], -fp[3], -fp[3]};
                    float hw_s[4] = {fp[4], -fp[4], fp[4], -fp[4]};
                    for (int cr = 0; cr < 4; cr++) {
                        float xi_a[B], et_a[B], q_a[B];
                        for (int k = 0; k < cnt; k++) {
                            float dx = obs[(o0+(uint32_t)k)*3u] - fp[0], dy = obs[(o0+(uint32_t)k)*3u+1u] - fp[1];
                            float lx = dx*fp[5] + dy*fp[6], ly = -dx*fp[6] + dy*fp[5];
                            float xi = lx + hl_s[cr], et = (ly*cd + fp[2]*sd) + hw_s[cr], qq = ly*sd - fp[2]*cd;
                            xi_a[k]=xi; et_a[k]=et; q_a[k]=qq;
                            float r2 = fmaxf(xi*xi + et*et + qq*qq, soft2);
                            r2_v[k] = r2; xq2_v[k] = fmaxf(xi*xi + qq*qq, 1e-30f*r2);
                        }
                        vvsqrtf(R_v, r2_v, &cnt);
                        vvsqrtf(X_v, xq2_v, &cnt);
                        for (int k = 0; k < cnt; k++) {
                            float R=R_v[k], xi=xi_a[k], et=et_a[k], q=q_a[k], X=X_v[k];
                            float d_t = et*sd - q*cd;
                            det_v[k] = fmaxf(R + et, 1e-30f);
                            Rd_v[k] = fmaxf(R + d_t, 1e-12f*R);
                            at_arg[k] = fabsf(q) < 1e-12f*R ? 0.0f : (xi*et)/(q*R);
                            float RX = R + X;
                            N_v[k] = et*(X + q*cd) + X*RX*sd;
                            D_v[k] = xi*RX*cd;
                        }
                        vvlogf(ale_v, det_v, &cnt);
                        vvlogf(lrd_v, Rd_v, &cnt);
                        vvatanf(tt_v, at_arg, &cnt);
                        vvatan2f(at2_v, D_v, N_v, &cnt);
                        float sgn = sg_s[cr];
                        for (int k = 0; k < cnt; k++) {
                            float R=R_v[k], R2=r2_v[k], xi=xi_a[k], et=et_a[k], q=q_a[k], X=X_v[k];
                            float invR=1.0f/R, invR3=invR/R2, d_xi=R+xi, d_et=R+et;
                            int s_xi=fabsf(d_xi)<1e-12f*R, s_et=fabsf(d_et)<1e-12f*R;
                            float x11=s_xi?0.0f:(invR/d_xi), y11=s_et?0.0f:(invR/d_et);
                            float x32=s_xi?0.0f:(((2.0f*R+xi)*invR3)/(d_xi*d_xi));
                            float y32=s_et?0.0f:(((2.0f*R+et)*invR3)/(d_et*d_et));
                            float ale=s_et?-logf(fmaxf(R-et,1e-30f)):ale_v[k], tt=tt_v[k];
                            float d_t=et*sd-q*cd, y_t=et*cd+q*sd, Rd=Rd_v[k], Rd2=Rd*Rd, D11=invR/Rd;
                            float I4=(lrd_v[k]-sd*ale)/cd, I5=(-2.0f/cd)*at2_v[k];
                            float I3=((y_t/Rd)/cd)-ale+(sd/cd)*I4, I2=-ale-I3, I1=-(xi/(cd*Rd))-(sd/cd)*I5;
                            float invRe=s_et?0.0f:(1.0f/d_et), A=q*invRe, qR=q*invR;
                            float v0=u1*(xi*q*y11+tt+f1a*I1*sd)+u2*(qR-f1a*I3*sd*cd)+u3i*(-q*q*y11+f1a*I3*sd*sd);
                            float v1=u1*(y_t*q*y11+A*cd+f1a*I2*sd)+u2*(y_t*q*x11+cd*tt-f1a*I1*sd*cd)+u3i*(d_t*q*x11+sd*(xi*q*y11-tt)+f1a*I1*sd*sd);
                            float v2=u1*(d_t*q*y11+A*sd+f1a*I4*sd)+u2*(d_t*q*x11+sd*tt-f1a*I5*sd*cd)+u3i*(-y_t*q*x11-cd*(xi*q*y11-tt)+f1a*I5*sd*sd);
                            val[0][k]+=sgn*v0; val[1][k]+=sgn*v1; val[2][k]+=sgn*v2;
                            // Gradients
                            float xq2=xi*xi+q*q, eq2=et*et+q*q;
                            float tt_xi=(fabsf(q)<1e-12f*R||xq2<1e-24f*R2)?0.0f:(q*et)/(R*xq2);
                            float tt_et=(fabsf(q)<1e-12f*R||eq2<1e-24f*R2)?0.0f:(q*xi)/(R*eq2);
                            float tt_q=(xq2<1e-24f*R2||eq2<1e-24f*R2)?0.0f:-(xi*et*invR)*((1.0f/xq2)+(1.0f/eq2));
                            float e0_1=0.5f*tt_et-f2*xi*q*invR3, e1_1=-f2*et*q*invR3, e2_1=f1*invR+f2*q*q*invR3;
                            float q0_1=0.5f*tt_q+f2*xi*(y11-q*q*y32), q1_1=f2*(invR-q*q*invR3), q2_1=f1*q*y11-f2*q*(2*y11-q*q*y32);
                            float e0_2=-f2*et*q*invR3, e1_2=0.5f*tt_et+f2*q*(x11-et*et*x32), e2_2=f1*et*x11+f2*et*q*q*x32;
                            float q0_2=f2*(invR-q*q*invR3), q1_2=0.5f*tt_q+f2*et*(x11-q*q*x32), q2_2=f1*q*x11-f2*q*(2*x11-q*q*x32);
                            float e0_3=-f1*invR+f2*q*q*invR3, e1_3=-f1*et*x11+f2*et*q*q*x32, e2_3=0.5f*tt_et-f2*q*(x11-et*et*x32-xi*invR3);
                            float q0_3=-f1*q*y11-f2*q*(2*y11-q*q*y32), q1_3=-f1*q*x11-f2*q*(2*x11-q*q*x32), q2_3=0.5f*tt_q-f2*((et*x11+xi*y11)-q*q*(et*x32+xi*y32));
                            float de0=u1*e0_1+u2*e0_2+u3i*e0_3, de1=u1*(e1_1*cd-e2_1*sd)+u2*(e1_2*cd-e2_2*sd)+u3i*(e1_3*cd-e2_3*sd), de2=u1*(e1_1*sd+e2_1*cd)+u2*(e1_2*sd+e2_2*cd)+u3i*(e1_3*sd+e2_3*cd);
                            float dq0=u1*q0_1+u2*q0_2+u3i*q0_3, dq1=u1*(q1_1*cd-q2_1*sd)+u2*(q1_2*cd-q2_2*sd)+u3i*(q1_3*cd-q2_3*sd), dq2=u1*(q1_1*sd+q2_1*cd)+u2*(q1_2*sd+q2_2*cd)+u3i*(q1_3*sd+q2_3*cd);
                            gz[0][k]+=sgn*2.0f*(de0*sd-dq0*cd); gz[1][k]+=sgn*2.0f*(de1*sd-dq1*cd); gz[2][k]+=sgn*2.0f*(de2*sd-dq2*cd);
                            float Z32=sd*invR3-(q*cd)*y32;
                            float c0_1=fa*xi*y11*cd-alpha*xi*q*Z32, c1_1=fa*(cd*invR+2*q*y11*sd)-alpha*d_t*q*invR3, c2_1=fa*q*y11*cd-alpha*(d_t*et*invR3+xi*xi*Z32);
                            float c0_2=fa*cd*invR-q*y11*sd-alpha*d_t*q*invR3, c1_2=fa*y_t*x11-alpha*d_t*et*q*x32, c2_2=-d_t*x11-xi*y11*sd-alpha*d_t*(x11-q*q*x32);
                            float c0_3=-fa*(sd*invR+q*y11*cd)+alpha*q*q*Z32, c1_3=fa*2*xi*y11*sd+d_t*x11-alpha*d_t*(x11-q*q*x32), c2_3=fa*(y_t*x11+xi*y11*cd)+alpha*q*(d_t*et*x32+xi*Z32);
                            float vc0=-(u1*c0_1+u2*c0_2+u3i*c0_3), vc1=-(u1*(c1_1*cd-c2_1*sd)+u2*(c1_2*cd-c2_2*sd)+u3i*(c1_3*cd-c2_3*sd)), vc2=u1*(c1_1*sd+c2_1*cd)+u2*(c1_2*sd+c2_2*cd)+u3i*(c1_3*sd+c2_3*cd);
                            float ale_x=xi*y11, ale_y=invR*cd+q*y11*sd, ale_z=-(invR*sd-q*y11*cd);
                            float I4_x=(xi*D11-sd*ale_x)/cd, I4_y=(y_t*D11-sd*ale_y)/cd, I4_z=(-invR-sd*ale_z)/cd;
                            float I3_x=(-(y_t*xi*invR)/Rd2)/cd-ale_x+(sd/cd)*I4_x, I3_y=((1.0f/Rd)-(y_t*y_t*invR)/Rd2)/cd-ale_y+(sd/cd)*I4_y, I3_z=(y_t*D11)/cd-ale_z+(sd/cd)*I4_z;
                            float I2_x=-ale_x-I3_x, I2_y=-ale_y-I3_y, I2_z=-ale_z-I3_z;
                            float RX=R+X, N=N_v[k], D=D_v[k], nd2=N*N+D*D, inv_nd2=nd2>1e-30f*R2*R2?(2.0f/cd)/nd2:0.0f;
                            float X_x=xi/X, X_y=(q*sd)/X, X_z=(q*cd)/X;
                            float RX_x=xi*invR+X_x, RX_y=y_t*invR+X_y, RX_z=-d_t*invR+X_z;
                            float N_x=et*X_x+(X_x*RX+X*RX_x)*sd, D_x=(RX+xi*RX_x)*cd;
                            float N_y=cd*(X+q*cd)+et*(X_y+sd*cd)+(X_y*RX+X*RX_y)*sd, D_y=xi*RX_y*cd;
                            float N_z=-sd*(X+q*cd)+et*(X_z+cd*cd)+(X_z*RX+X*RX_z)*sd, D_z=xi*RX_z*cd;
                            float I5_x=inv_nd2*(D*N_x-N*D_x), I5_y=inv_nd2*(D*N_y-N*D_y), I5_z=inv_nd2*(D*N_z-N*D_z);
                            float I1_x=((-1.0f/Rd)+(xi*xi*invR)/Rd2)/cd-(sd/cd)*I5_x, I1_y=((xi*y_t*invR)/Rd2)/cd-(sd/cd)*I5_y, I1_z=(-xi*D11)/cd-(sd/cd)*I5_z;
                            float tt_x=tt_xi, tt_y=tt_et*cd+tt_q*sd, tt_z=-(tt_et*sd-tt_q*cd);
                            float y11_x=-xi*y32, y11_y=-invR3*cd-q*y32*sd, y11_z=invR3*sd-q*y32*cd;
                            float x11_x=-invR3, x11_y=-et*x32*cd-q*x32*sd, x11_z=et*x32*sd-q*x32*cd;
                            float A_x=-A*ale_x, A_y=sd*invRe-A*ale_y, A_z=cd*invRe-A*ale_z;
                            float qR_x=-xi*q*invR3, qR_y=sd*invR-q*y_t*invR3, qR_z=cd*invR+q*d_t*invR3;
                            gx[0][k]+=sgn*(u1*(q*y11+xi*q*y11_x+tt_x+f1a*I1_x*sd)+u2*(qR_x-f1a*I3_x*sd*cd)+u3i*(-q*q*y11_x+f1a*I3_x*sd*sd));
                            gx[1][k]+=sgn*(u1*(y_t*q*y11_x+A_x*cd+f1a*I2_x*sd)+u2*(y_t*q*x11_x+cd*tt_x-f1a*I1_x*sd*cd)+u3i*(d_t*q*x11_x+sd*(q*y11+xi*q*y11_x-tt_x)+f1a*I1_x*sd*sd));
                            gx[2][k]+=sgn*(u1*(d_t*q*y11_x+A_x*sd+f1a*I4_x*sd)+u2*(d_t*q*x11_x+sd*tt_x-f1a*I5_x*sd*cd)+u3i*(-y_t*q*x11_x-cd*(q*y11+xi*q*y11_x-tt_x)+f1a*I5_x*sd*sd));
                            gy[0][k]+=sgn*(u1*(xi*(sd*y11+q*y11_y)+tt_y+f1a*I1_y*sd)+u2*(qR_y-f1a*I3_y*sd*cd)+u3i*(-2*q*sd*y11-q*q*y11_y+f1a*I3_y*sd*sd));
                            gy[1][k]+=sgn*(u1*(q*y11+y_t*(sd*y11+q*y11_y)+A_y*cd+f1a*I2_y*sd)+u2*(q*x11+y_t*(sd*x11+q*x11_y)+cd*tt_y-f1a*I1_y*sd*cd)+u3i*(d_t*(sd*x11+q*x11_y)+sd*(xi*(sd*y11+q*y11_y)-tt_y)+f1a*I1_y*sd*sd));
                            gy[2][k]+=sgn*(u1*(d_t*(sd*y11+q*y11_y)+A_y*sd+f1a*I4_y*sd)+u2*(d_t*(sd*x11+q*x11_y)+sd*tt_y-f1a*I5_y*sd*cd)+u3i*(-q*x11-y_t*(sd*x11+q*x11_y)-cd*(xi*(sd*y11+q*y11_y)-tt_y)+f1a*I5_y*sd*sd));
                            gz[0][k]+=sgn*(vc0+u1*(xi*(cd*y11+q*y11_z)+tt_z+f1a*I1_z*sd)+u2*(qR_z-f1a*I3_z*sd*cd)+u3i*(-2*q*cd*y11-q*q*y11_z+f1a*I3_z*sd*sd));
                            gz[1][k]+=sgn*(vc1+u1*(y_t*(cd*y11+q*y11_z)+A_z*cd+f1a*I2_z*sd)+u2*(y_t*(cd*x11+q*x11_z)+cd*tt_z-f1a*I1_z*sd*cd)+u3i*(-q*x11+d_t*(cd*x11+q*x11_z)+sd*(xi*(cd*y11+q*y11_z)-tt_z)+f1a*I1_z*sd*sd));
                            gz[2][k]+=sgn*(vc2+u1*(-q*y11+d_t*(cd*y11+q*y11_z)+A_z*sd+f1a*I4_z*sd)+u2*(-q*x11+d_t*(cd*x11+q*x11_z)+sd*tt_z-f1a*I5_z*sd*cd)+u3i*(-y_t*(cd*x11+q*x11_z)-cd*(xi*(cd*y11+q*y11_z)-tt_z)+f1a*I5_z*sd*sd));
                        }
                    }
                    float r00=fp[5], r01=-fp[6], r10=fp[6], r11=fp[5];
                    for (int k = 0; k < cnt; k++) {
                        float u0=val[0][k]*GVS_INV_2PI_F, u1l=val[1][k]*GVS_INV_2PI_F, u2l=val[2][k]*GVS_INV_2PI_F;
                        ug_x[k]+=r00*u0+r01*u1l; ug_y[k]+=r10*u0+r11*u1l; ug_z[k]+=u2l;
                        float L0=gx[0][k]*GVS_INV_2PI_F, L1=gy[0][k]*GVS_INV_2PI_F, L2=gz[0][k]*GVS_INV_2PI_F;
                        float L3=gx[1][k]*GVS_INV_2PI_F, L4=gy[1][k]*GVS_INV_2PI_F, L5=gz[1][k]*GVS_INV_2PI_F;
                        float L6=gx[2][k]*GVS_INV_2PI_F, L7=gy[2][k]*GVS_INV_2PI_F, L8=gz[2][k]*GVS_INV_2PI_F;
                        float m00=r00*L0+r01*L3, m01=r00*L1+r01*L4, m02=r00*L2+r01*L5;
                        float m10=r10*L0+r11*L3, m11=r10*L1+r11*L4, m12=r10*L2+r11*L5;
                        gg_v[0][k]+=m00*r00+m01*r01; gg_v[1][k]+=m00*r10+m01*r11; gg_v[2][k]+=m02;
                        gg_v[3][k]+=m10*r00+m11*r01; gg_v[4][k]+=m10*r10+m11*r11; gg_v[5][k]+=m12;
                        gg_v[6][k]+=L6*r00+L7*r01;   gg_v[7][k]+=L6*r10+L7*r11;   gg_v[8][k]+=L8;
                    }
                }
                for (int k = 0; k < cnt; k++) {
                    uint32_t o = o0 + (uint32_t)k;
                    dsp[o*3u]=ug_x[k]; dsp[o*3u+1u]=ug_y[k]; dsp[o*3u+2u]=ug_z[k];
                    float g0=gg_v[0][k],g1=gg_v[1][k],g2=gg_v[2][k],g3=gg_v[3][k],g4=gg_v[4][k],g5=gg_v[5][k],g6=gg_v[6][k],g7=gg_v[7][k],g8=gg_v[8][k];
                    float dv=g0+g4+g8;
                    float sxx=lam*dv+2*mu*g0, syy=lam*dv+2*mu*g4, szz=lam*dv+2*mu*g8;
                    float sxy=mu*(g1+g3), sxz=mu*(g2+g6), syz=mu*(g5+g7);
                    strs[o*6u]=sxx; strs[o*6u+1u]=syy; strs[o*6u+2u]=szz;
                    strs[o*6u+3u]=sxy; strs[o*6u+4u]=sxz; strs[o*6u+5u]=syz;
                    float tx=sxx*rnx+sxy*rny+sxz*rnz, ty=sxy*rnx+syy*rny+syz*rnz, tz=sxz*rnx+syz*rny+szz*rnz;
                    cfs[o] = (tx*rsx+ty*rsy+tz*rsz) + fric*(tx*rnx+ty*rny+tz*rnz);
                }
            }
        }
    });
    return BM_OK;
}

// ===========================================================================
// CASE 3: gpu.geodyn.flexure.f32 (Heterogeneous-Rigidity 2D Flexure PCG)
// Standalone Apple baselines: GCD 10-core, Accelerate vDSP 10-core, MPSGraph
// ===========================================================================

static void gvs_gen_flexure(uint32_t nx, uint32_t ny, float *load_in,
                            float *d_in)
{
    for (uint32_t j = 0u; j < ny; j++) {
        double y = (double)j / (double)ny;
        for (uint32_t i = 0u; i < nx; i++) {
            double x = (double)i / (double)nx;
            size_t idx = (size_t)j * nx + i;
            double rx = x - 0.5, ry = y - 0.5;
            load_in[idx] = (float)(3.0e7 * exp(-40.0 * (rx * rx + ry * ry)));
            d_in[idx] = (float)(1.0e21 * (1.0 + 2.5 * sin(GVS_PI * x) * sin(GVS_PI * y)));
        }
    }
}

static bm_status gvs_flexure_base_cpu(gvs_state *s, int use_vdsp)
{
    const uint32_t nx = s->d0, ny = s->d1, nit = s->d2;
    const size_t n = (size_t)nx * ny;
    const float *q = (const float *)s->in0.contents;
    const float *da = (const float *)s->in1.contents;
    float *w = (float *)s->b0.contents;
    float *r = (float *)s->ws_base;
    float *z = r + n, *p = z + n, *ap = p + n, *mt = ap + n, *diag = mt + n;
    const float dx = s->fl_p.dx, dy = s->fl_p.dy;
    const float idx2 = (1.0f / dx) / dx, idy2 = (1.0f / dy) / dy;
    const float kr = 2300.0f * 9.81f;
    const float c0 = -2.0f * (idx2 + idy2), c02 = c0 * c0, cx2 = idx2 * idx2, cy2 = idy2 * idy2;
    dispatch_queue_t dq = dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);

    dispatch_apply(GVS_CPU_THREADS, dq, ^(size_t pid) {
        uint32_t j0 = (uint32_t)(((uint64_t)ny * pid) / GVS_CPU_THREADS);
        uint32_t j1 = (uint32_t)(((uint64_t)ny * (pid + 1u)) / GVS_CPU_THREADS);
        for (uint32_t j = j0; j < j1; j++) {
            uint32_t jm = j > 0u ? j - 1u : ny - 1u, jp = j + 1u < ny ? j + 1u : 0u;
            for (uint32_t i = 0u; i < nx; i++) {
                size_t idx = (size_t)j * nx + i;
                float dL = da[(size_t)j*nx + (i>0u?i-1u:nx-1u)], dR = da[(size_t)j*nx + (i+1u<nx?i+1u:0u)];
                float dv = da[idx]*c02 + (dL+dR)*cx2 + (da[(size_t)jm*nx+i]+da[(size_t)jp*nx+i])*cy2 + kr;
                diag[idx] = dv; w[idx] = 0.0f; r[idx] = q[idx]; z[idx] = q[idx] / dv; p[idx] = z[idx];
            }
        }
    });
    double rz = 0.0;
    for (size_t i = 0u; i < n; i++) rz += (double)r[i] * (double)z[i];

    for (uint32_t it = 0u; it < nit; it++) {
        dispatch_apply(GVS_CPU_THREADS, dq, ^(size_t pid) {
            uint32_t j0 = (uint32_t)(((uint64_t)ny * pid) / GVS_CPU_THREADS);
            uint32_t j1 = (uint32_t)(((uint64_t)ny * (pid + 1u)) / GVS_CPU_THREADS);
            for (uint32_t j = j0; j < j1; j++) {
                uint32_t jm = j > 0u ? j - 1u : ny - 1u, jp = j + 1u < ny ? j + 1u : 0u;
                const float *rc = p + (size_t)j * nx, *rb = p + (size_t)jm * nx, *rt = p + (size_t)jp * nx;
                const float *dr = da + (size_t)j * nx; float *mo = mt + (size_t)j * nx;
                for (uint32_t i = 0u; i < nx; i++) {
                    float vc = rc[i];
                    float vL = rc[i > 0u ? i - 1u : nx - 1u], vR = rc[i + 1u < nx ? i + 1u : 0u];
                    mo[i] = dr[i] * ((vL - 2.0f * vc + vR) * idx2 + (rb[i] - 2.0f * vc + rt[i]) * idy2);
                }
            }
        });
        double pap_buf[GVS_CPU_THREADS];
        double *pap_p = pap_buf;
        dispatch_apply(GVS_CPU_THREADS, dq, ^(size_t pid) {
            uint32_t j0 = (uint32_t)(((uint64_t)ny * pid) / GVS_CPU_THREADS);
            uint32_t j1 = (uint32_t)(((uint64_t)ny * (pid + 1u)) / GVS_CPU_THREADS);
            double acc = 0.0;
            for (uint32_t j = j0; j < j1; j++) {
                uint32_t jm = j > 0u ? j - 1u : ny - 1u, jp = j + 1u < ny ? j + 1u : 0u;
                const float *rc = mt + (size_t)j * nx, *rb = mt + (size_t)jm * nx, *rt = mt + (size_t)jp * nx;
                const float *pr = p + (size_t)j * nx; float *ao = ap + (size_t)j * nx;
                for (uint32_t i = 0u; i < nx; i++) {
                    float vc = rc[i];
                    float vL = rc[i > 0u ? i - 1u : nx - 1u], vR = rc[i + 1u < nx ? i + 1u : 0u];
                    float av = (vL - 2.0f * vc + vR) * idx2 + (rb[i] - 2.0f * vc + rt[i]) * idy2 + kr * pr[i];
                    ao[i] = av; acc += (double)pr[i] * (double)av;
                }
            }
            pap_p[pid] = acc;
        });
        double pap = 0.0;
        for (uint32_t k = 0u; k < GVS_CPU_THREADS; k++) pap += pap_p[k];
        if (pap <= 0.0) break;
        float alpha = (float)(rz / pap), malpha = -alpha;
        double rz_buf[GVS_CPU_THREADS];
        double *rz_p = rz_buf;
        dispatch_apply(GVS_CPU_THREADS, dq, ^(size_t pid) {
            size_t i0 = (n * pid) / GVS_CPU_THREADS, i1 = (n * (pid + 1u)) / GVS_CPU_THREADS, cnt = i1 - i0;
            if (use_vdsp && cnt > 0u) {
                vDSP_vsma(p + i0, 1, &alpha, w + i0, 1, w + i0, 1, cnt);
                vDSP_vsma(ap + i0, 1, &malpha, r + i0, 1, r + i0, 1, cnt);
                vDSP_vdiv(diag + i0, 1, r + i0, 1, z + i0, 1, cnt);
                float d0 = 0.0f;
                vDSP_dotpr(r + i0, 1, z + i0, 1, &d0, cnt);
                rz_p[pid] = (double)d0;
            } else {
                double acc = 0.0;
                for (size_t i = i0; i < i1; i++) {
                    w[i] += alpha * p[i];
                    float ri = r[i] - alpha * ap[i]; r[i] = ri;
                    float zi = ri / diag[i]; z[i] = zi;
                    acc += (double)ri * (double)zi;
                }
                rz_p[pid] = acc;
            }
        });
        double rz_new = 0.0;
        for (uint32_t k = 0u; k < GVS_CPU_THREADS; k++) rz_new += rz_p[k];
        float beta = (float)(rz_new / rz);
        if (it + 1u < nit) {
            dispatch_apply(GVS_CPU_THREADS, dq, ^(size_t pid) {
                size_t i0 = (n * pid) / GVS_CPU_THREADS, i1 = (n * (pid + 1u)) / GVS_CPU_THREADS;
                if (use_vdsp) vDSP_vsma(p + i0, 1, &beta, z + i0, 1, p + i0, 1, i1 - i0);
                else for (size_t i = i0; i < i1; i++) p[i] = z[i] + beta * p[i];
            });
        }
        rz = rz_new;
    }
    return BM_OK;
}

static int gvs_build_mps_flexure(gvs_state *s)
{
    uint32_t nx = s->d0, ny = s->d1;
    size_t n = (size_t)nx * ny;
    s->mt0 = gvs_alloc_shared(n * 4u); // r
    s->mt1 = gvs_alloc_shared(n * 4u); // z
    s->mt2 = gvs_alloc_shared(n * 4u); // p
    s->mt3 = gvs_alloc_shared(n * 4u); // diag
    s->mt4 = gvs_alloc_shared(64u);    // rz scalar
    s->mt5 = gvs_alloc_shared(n * 4u); // w_alt
    s->mt6 = gvs_alloc_shared(n * 4u); // r_alt
    s->mt7 = gvs_alloc_shared(n * 4u); // z_alt
    s->mt8 = gvs_alloc_shared(n * 4u); // p_alt
    s->mt9 = gvs_alloc_shared(64u);    // rz_alt
    if (!s->mt0 || !s->mt1 || !s->mt2 || !s->mt3 || !s->mt4 ||
        !s->mt5 || !s->mt6 || !s->mt7 || !s->mt8 || !s->mt9) return 0;

    // Precompute diag once
    const float *da = (const float *)s->in1.contents;
    float *diag = (float *)s->mt3.contents;
    float idx2 = (1.0f / s->fl_p.dx) / s->fl_p.dx, idy2 = (1.0f / s->fl_p.dy) / s->fl_p.dy;
    float kr = 2300.0f * 9.81f;
    float c0 = -2.0f * (idx2 + idy2), c02 = c0 * c0, cx2 = idx2 * idx2, cy2 = idy2 * idy2;
    for (uint32_t j = 0u; j < ny; j++) {
        uint32_t jm = j > 0u ? j - 1u : ny - 1u, jp = j + 1u < ny ? j + 1u : 0u;
        for (uint32_t i = 0u; i < nx; i++) {
            float dL = da[(size_t)j*nx+(i>0u?i-1u:nx-1u)], dR = da[(size_t)j*nx+(i+1u<nx?i+1u:0u)];
            diag[(size_t)j*nx+i] = da[(size_t)j*nx+i]*c02 + (dL+dR)*cx2 + (da[(size_t)jm*nx+i]+da[(size_t)jp*nx+i])*cy2 + kr;
        }
    }

    MPSGraph *g = [MPSGraph new];
    NSArray<NSNumber *> *sh = @[@1, @1, @(ny), @(nx)];
    NSArray<NSNumber *> *sh1 = @[@1];
    MPSGraphTensor *t_w  = [g placeholderWithShape:sh dataType:MPSDataTypeFloat32 name:@"w"];
    MPSGraphTensor *t_r  = [g placeholderWithShape:sh dataType:MPSDataTypeFloat32 name:@"r"];
    MPSGraphTensor *t_p  = [g placeholderWithShape:sh dataType:MPSDataTypeFloat32 name:@"p"];
    MPSGraphTensor *t_rz = [g placeholderWithShape:sh1 dataType:MPSDataTypeFloat32 name:@"rz"];
    MPSGraphTensor *c_d  = [g placeholderWithShape:sh dataType:MPSDataTypeFloat32 name:@"D"];
    MPSGraphTensor *c_dg = [g placeholderWithShape:sh dataType:MPSDataTypeFloat32 name:@"dg"];
    float k5[9] = {0, idy2, 0, idx2, c0, idx2, 0, idy2, 0};
    MPSGraphTensor *t_k5 = [g constantWithData:[NSData dataWithBytes:k5 length:sizeof k5] shape:@[@1,@1,@3,@3] dataType:MPSDataTypeFloat32];
    MPSGraphConvolution2DOpDescriptor *cdesc = [MPSGraphConvolution2DOpDescriptor
        descriptorWithStrideInX:1 strideInY:1 dilationRateInX:1 dilationRateInY:1 groups:1
        paddingLeft:0 paddingRight:0 paddingTop:0 paddingBottom:0
        paddingStyle:MPSGraphPaddingStyleExplicit dataLayout:MPSGraphTensorNamedDataLayoutNCHW
        weightsLayout:MPSGraphTensorNamedDataLayoutOIHW];
    // Helper lambda for periodic 5-point Laplacian via concat + conv2d
    MPSGraphTensor *(^per_lap)(MPSGraphTensor *) = ^MPSGraphTensor *(MPSGraphTensor *x) {
        MPSGraphTensor *left = [g sliceTensor:x dimension:3 start:(NSInteger)(nx-1u) length:1 name:nil];
        MPSGraphTensor *right = [g sliceTensor:x dimension:3 start:0 length:1 name:nil];
        MPSGraphTensor *px = [g concatTensors:@[left, x, right] dimension:3 name:nil];
        MPSGraphTensor *top = [g sliceTensor:px dimension:2 start:(NSInteger)(ny-1u) length:1 name:nil];
        MPSGraphTensor *bot = [g sliceTensor:px dimension:2 start:0 length:1 name:nil];
        MPSGraphTensor *pxy = [g concatTensors:@[top, px, bot] dimension:2 name:nil];
        return [g convolution2DWithSourceTensor:pxy weightsTensor:t_k5 descriptor:cdesc name:nil];
    };
    MPSGraphTensor *m_t = [g multiplicationWithPrimaryTensor:c_d secondaryTensor:per_lap(t_p) name:nil];
    MPSGraphTensor *ap_t = [g additionWithPrimaryTensor:per_lap(m_t)
        secondaryTensor:[g multiplicationWithPrimaryTensor:[g constantWithScalar:kr dataType:MPSDataTypeFloat32] secondaryTensor:t_p name:nil] name:nil];
    MPSGraphTensor *pap = [g reshapeTensor:[g reductionSumWithTensor:[g multiplicationWithPrimaryTensor:t_p secondaryTensor:ap_t name:nil] axes:@[@0,@1,@2,@3] name:nil] withShape:sh1 name:nil];
    MPSGraphTensor *alpha = [g divisionWithPrimaryTensor:t_rz secondaryTensor:[g additionWithPrimaryTensor:pap secondaryTensor:[g constantWithScalar:1e-30f dataType:MPSDataTypeFloat32] name:nil] name:nil];
    MPSGraphTensor *w_n = [g additionWithPrimaryTensor:t_w secondaryTensor:[g multiplicationWithPrimaryTensor:alpha secondaryTensor:t_p name:nil] name:nil];
    MPSGraphTensor *r_n = [g subtractionWithPrimaryTensor:t_r secondaryTensor:[g multiplicationWithPrimaryTensor:alpha secondaryTensor:ap_t name:nil] name:nil];
    MPSGraphTensor *z_n = [g divisionWithPrimaryTensor:r_n secondaryTensor:c_dg name:nil];
    MPSGraphTensor *rz_n = [g reshapeTensor:[g reductionSumWithTensor:[g multiplicationWithPrimaryTensor:r_n secondaryTensor:z_n name:nil] axes:@[@0,@1,@2,@3] name:nil] withShape:sh1 name:nil];
    MPSGraphTensor *beta = [g divisionWithPrimaryTensor:rz_n secondaryTensor:[g additionWithPrimaryTensor:t_rz secondaryTensor:[g constantWithScalar:1e-30f dataType:MPSDataTypeFloat32] name:nil] name:nil];
    MPSGraphTensor *p_n = [g additionWithPrimaryTensor:z_n secondaryTensor:[g multiplicationWithPrimaryTensor:beta secondaryTensor:t_p name:nil] name:nil];

    NSArray *feeds = @[t_w, t_r, t_p, t_rz, c_d, c_dg];
    MPSGraphShapedType *st4 = [[MPSGraphShapedType alloc] initWithShape:sh dataType:MPSDataTypeFloat32];
    MPSGraphShapedType *st1 = [[MPSGraphShapedType alloc] initWithShape:sh1 dataType:MPSDataTypeFloat32];
    if (!gvs_bundle_compile(&s->mps_b0, g, feeds, @[st4, st4, st4, st1, st4, st4], @[w_n, r_n, p_n, rz_n])) return 0;

    MPSGraphTensorData *td_d  = [[MPSGraphTensorData alloc] initWithMTLBuffer:s->in1 shape:sh dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_dg = [[MPSGraphTensorData alloc] initWithMTLBuffer:s->mt3 shape:sh dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_w0 = [[MPSGraphTensorData alloc] initWithMTLBuffer:s->b0  shape:sh dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_r0 = [[MPSGraphTensorData alloc] initWithMTLBuffer:s->mt0 shape:sh dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_p0 = [[MPSGraphTensorData alloc] initWithMTLBuffer:s->mt2 shape:sh dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_z0 = [[MPSGraphTensorData alloc] initWithMTLBuffer:s->mt4 shape:sh1 dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_w1 = [[MPSGraphTensorData alloc] initWithMTLBuffer:s->mt5 shape:sh dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_r1 = [[MPSGraphTensorData alloc] initWithMTLBuffer:s->mt6 shape:sh dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_p1 = [[MPSGraphTensorData alloc] initWithMTLBuffer:s->mt8 shape:sh dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_z1 = [[MPSGraphTensorData alloc] initWithMTLBuffer:s->mt9 shape:sh1 dataType:MPSDataTypeFloat32];
    gvs_args_build(&s->mps_b0, @[td_w0, td_r0, td_p0, td_z0, td_d, td_dg], @[td_w1, td_r1, td_p1, td_z1], &s->mps_a0);
    gvs_args_build(&s->mps_b0, @[td_w1, td_r1, td_p1, td_z1, td_d, td_dg], @[td_w0, td_r0, td_p0, td_z0], &s->mps_a1);
    return 1;
}

static bm_status gvs_flexure_base_mps(gvs_state *s, gvs_cand cand)
{
    uint32_t nx = s->d0, ny = s->d1, nit = s->d2;
    size_t n = (size_t)nx * ny;
    const float *q = (const float *)s->in0.contents;
    const float *dg = (const float *)s->mt3.contents;
    float *w0 = (float *)s->b0.contents, *r0 = (float *)s->mt0.contents, *p0 = (float *)s->mt2.contents;
    double rz = 0.0;
    for (size_t i = 0u; i < n; i++) {
        w0[i] = 0.0f; r0[i] = q[i]; float zi = q[i] / dg[i]; p0[i] = zi;
        rz += (double)q[i] * (double)zi;
    }
    ((float *)s->mt4.contents)[0] = (float)rz;
    MPSCommandBuffer *mcb = [MPSCommandBuffer commandBufferFromCommandQueue:g_gvs_q];
    for (uint32_t it = 0u; it < nit; it++) {
        gvs_encode_mps_step(mcb, &s->mps_b0, (it & 1u) == 0u ? &s->mps_a0 : &s->mps_a1, cand);
    }
    bm_status st = gvs_wait_mps_cb(mcb);
    if (st == BM_OK && (nit & 1u) != 0u) memcpy(s->b0.contents, s->mt5.contents, n * 4u);
    return st;
}

// MPSGraph exact Okada surface displacement + full gradient + Hookean stress + dCFS
static int gvs_build_mps_okada(gvs_state *s)
{
    const uint32_t no = s->d0, nf = s->d1;
    // Pad faults to multiple of C_flt = 4 with zero-slip dummy faults
    const uint32_t cf = 4u;
    const uint32_t nf_pad = ((nf + cf - 1u) / cf) * cf;
    const uint32_t n_chunks = nf_pad / cf;
    s->ok_chunk_flt = cf;
    s->ok_chunk_obs = n_chunks;

    // Precompute packed [n_chunks][12][cf] fault tensor buffer (so each chunk is [1, cf])
    s->mt0 = gvs_alloc_shared((size_t)n_chunks * 12u * cf * 4u); // fault chunks
    s->mt1 = gvs_alloc_shared((size_t)no * 4u); // ox
    s->mt2 = gvs_alloc_shared((size_t)no * 4u); // oy
    s->mt3 = gvs_alloc_shared((size_t)no * 12u * 4u); // acc0: [no, 12] (disp[3] + grad[9])
    s->mt4 = gvs_alloc_shared((size_t)no * 12u * 4u); // acc1: [no, 12]
    if (!s->mt0 || !s->mt1 || !s->mt2 || !s->mt3 || !s->mt4) return 0;

    const float *obs = (const float *)s->in0.contents;
    float *ox_b = (float *)s->mt1.contents, *oy_b = (float *)s->mt2.contents;
    for (uint32_t i = 0u; i < no; i++) { ox_b[i] = obs[i*3u]; oy_b[i] = obs[i*3u+1u]; }
    const float *flt = (const float *)s->in1.contents;
    float *fchk = (float *)s->mt0.contents;
    memset(fchk, 0, (size_t)n_chunks * 12u * cf * 4u);
    for (uint32_t ch = 0u; ch < n_chunks; ch++) {
        float *dst = fchk + (size_t)ch * 12u * cf;
        for (uint32_t k = 0u; k < cf; k++) {
            uint32_t f = ch * cf + k;
            if (f < nf) {
                const float *r = flt + f * 12u;
                dst[0*cf+k]=r[0]; dst[1*cf+k]=r[1]; dst[2*cf+k]=r[2];
                dst[3*cf+k]=0.5f*r[3]; dst[4*cf+k]=0.5f*r[4];
                dst[5*cf+k]=sinf(r[5]); dst[6*cf+k]=cosf(r[5]);
                dst[7*cf+k]=sinf(r[6]); dst[8*cf+k]=cosf(r[6]);
                dst[9*cf+k]=r[7]; dst[10*cf+k]=r[8]; dst[11*cf+k]=-r[9];
            } else {
                dst[2*cf+k]=5000.0f; dst[7*cf+k]=0.70710678f; dst[8*cf+k]=0.70710678f;
            }
        }
    }

    // Build chunk accumulation graph: (ox[no,1], oy[no,1], fchunk[12,cf], acc_in[no,12]) -> acc_out[no,12]
    MPSGraph *g = [MPSGraph new];
    NSArray *sh_o = @[@(no), @1];
    NSArray *sh_f = @[@12, @(cf)];
    NSArray *sh_a = @[@(no), @12];
    MPSGraphTensor *t_ox = [g placeholderWithShape:sh_o dataType:MPSDataTypeFloat32 name:@"ox"];
    MPSGraphTensor *t_oy = [g placeholderWithShape:sh_o dataType:MPSDataTypeFloat32 name:@"oy"];
    MPSGraphTensor *t_fc = [g placeholderWithShape:sh_f dataType:MPSDataTypeFloat32 name:@"fc"];
    MPSGraphTensor *t_ac = [g placeholderWithShape:sh_a dataType:MPSDataTypeFloat32 name:@"ac"];
    MPSGraphTensor *(^frow)(NSInteger) = ^MPSGraphTensor *(NSInteger idx) {
        return [g sliceTensor:t_fc dimension:0 start:idx length:1 name:nil];
    };
    MPSGraphTensor *xf = frow(0), *yf = frow(1), *dc = frow(2), *hl = frow(3), *hw = frow(4);
    MPSGraphTensor *sphi = frow(5), *cphi = frow(6), *sd = frow(7), *cd = frow(8);
    MPSGraphTensor *u1 = frow(9), *u2 = frow(10), *u3i = frow(11);

    const float lam = 3.0e10f, mu = 3.0e10f, alpha = (lam + mu) / (lam + 2.0f * mu);
    MPSGraphTensor *k_alpha = [g constantWithScalar:alpha dataType:MPSDataTypeFloat32];
    MPSGraphTensor *k_f1a = [g constantWithScalar:(1.0f-alpha)/alpha dataType:MPSDataTypeFloat32];
    MPSGraphTensor *k_fa = [g constantWithScalar:1.0f-alpha dataType:MPSDataTypeFloat32];
    MPSGraphTensor *k_f1 = [g constantWithScalar:0.5f*(1.0f-alpha) dataType:MPSDataTypeFloat32];
    MPSGraphTensor *k_f2 = [g constantWithScalar:0.5f*alpha dataType:MPSDataTypeFloat32];
    MPSGraphTensor *k_2 = [g constantWithScalar:2.0f dataType:MPSDataTypeFloat32];
    MPSGraphTensor *k_half = [g constantWithScalar:0.5f dataType:MPSDataTypeFloat32];
    MPSGraphTensor *k_soft2 = [g constantWithScalar:1.0e-12f dataType:MPSDataTypeFloat32];
    MPSGraphTensor *k_eps = [g constantWithScalar:1.0e-20f dataType:MPSDataTypeFloat32];
    MPSGraphTensor *k_inv2pi = [g constantWithScalar:GVS_INV_2PI_F dataType:MPSDataTypeFloat32];
    MPSGraphTensor *k_m2 = [g constantWithScalar:-2.0f dataType:MPSDataTypeFloat32];

#define M_ADD(a,b) [g additionWithPrimaryTensor:(a) secondaryTensor:(b) name:nil]
#define M_SUB(a,b) [g subtractionWithPrimaryTensor:(a) secondaryTensor:(b) name:nil]
#define M_MUL(a,b) [g multiplicationWithPrimaryTensor:(a) secondaryTensor:(b) name:nil]
#define M_DIV(a,b) [g divisionWithPrimaryTensor:(a) secondaryTensor:(b) name:nil]
#define M_NEG(a)   [g negativeWithTensor:(a) name:nil]

    MPSGraphTensor *dx = M_SUB(t_ox, xf), *dy = M_SUB(t_oy, yf);
    MPSGraphTensor *lx = M_ADD(M_MUL(dx, sphi), M_MUL(dy, cphi));
    MPSGraphTensor *ly = M_ADD(M_MUL(M_NEG(dx), cphi), M_MUL(dy, sphi));
    MPSGraphTensor *pp = M_ADD(M_MUL(ly, cd), M_MUL(dc, sd));
    MPSGraphTensor *qq = M_SUB(M_MUL(ly, sd), M_MUL(dc, cd));
    MPSGraphTensor *sd_cd = M_DIV(sd, cd);
    MPSGraphTensor *q2 = M_MUL(qq, qq);

    MPSGraphTensor *v0=nil,*v1=nil,*v2=nil;
    MPSGraphTensor *gx0=nil,*gx1=nil,*gx2=nil,*gy0=nil,*gy1=nil,*gy2=nil,*gz0=nil,*gz1=nil,*gz2=nil;
    for (int cr = 0; cr < 4; cr++) {
        MPSGraphTensor *xi = (cr < 2) ? M_ADD(lx, hl) : M_SUB(lx, hl);
        MPSGraphTensor *et = ((cr & 1) == 0) ? M_ADD(pp, hw) : M_SUB(pp, hw);
        float sgn_f = (cr == 0 || cr == 3) ? 1.0f : -1.0f;
        MPSGraphTensor *ks = [g constantWithScalar:sgn_f dataType:MPSDataTypeFloat32];
        MPSGraphTensor *xi2 = M_MUL(xi, xi), *et2 = M_MUL(et, et);
        MPSGraphTensor *xq2 = M_ADD(xi2, q2), *eq2 = M_ADD(et2, q2);
        MPSGraphTensor *R2 = [g maximumWithPrimaryTensor:M_ADD(xq2, et2) secondaryTensor:k_soft2 name:nil];
        MPSGraphTensor *R = [g squareRootWithTensor:R2 name:nil];
        MPSGraphTensor *invR = [g reciprocalWithTensor:R name:nil];
        MPSGraphTensor *invR3 = M_DIV(invR, R2);
        MPSGraphTensor *d_xi = M_ADD(R, xi), *d_et = M_ADD(R, et);
        MPSGraphTensor *x11 = M_DIV(invR, M_ADD(d_xi, k_eps));
        MPSGraphTensor *y11 = M_DIV(invR, M_ADD(d_et, k_eps));
        MPSGraphTensor *x32 = M_DIV(M_MUL(M_ADD(M_MUL(k_2, R), xi), invR3), M_ADD(M_MUL(d_xi, d_xi), k_eps));
        MPSGraphTensor *y32 = M_DIV(M_MUL(M_ADD(M_MUL(k_2, R), et), invR3), M_ADD(M_MUL(d_et, d_et), k_eps));
        MPSGraphTensor *ale = [g logarithmWithTensor:[g maximumWithPrimaryTensor:d_et secondaryTensor:k_eps name:nil] name:nil];
        MPSGraphTensor *tt = [g atanWithTensor:M_DIV(M_MUL(xi, et), M_ADD(M_MUL(qq, R), k_eps)) name:nil];
        MPSGraphTensor *d_t = M_SUB(M_MUL(et, sd), M_MUL(qq, cd));
        MPSGraphTensor *y_t = M_ADD(M_MUL(et, cd), M_MUL(qq, sd));
        MPSGraphTensor *Rd = [g maximumWithPrimaryTensor:M_ADD(R, d_t) secondaryTensor:k_eps name:nil];
        MPSGraphTensor *Rd2 = M_MUL(Rd, Rd), *D11 = M_DIV(invR, Rd);
        MPSGraphTensor *X = [g squareRootWithTensor:[g maximumWithPrimaryTensor:xq2 secondaryTensor:k_eps name:nil] name:nil];
        MPSGraphTensor *RX = M_ADD(R, X);
        MPSGraphTensor *N = M_ADD(M_MUL(et, M_ADD(X, M_MUL(qq, cd))), M_MUL(M_MUL(X, RX), sd));
        MPSGraphTensor *D = M_MUL(M_MUL(xi, RX), cd);
        MPSGraphTensor *I4 = M_DIV(M_SUB([g logarithmWithTensor:Rd name:nil], M_MUL(sd, ale)), cd);
        MPSGraphTensor *I5 = M_MUL(M_DIV(k_m2, cd), [g atan2WithPrimaryTensor:D secondaryTensor:N name:nil]);
        MPSGraphTensor *I3 = M_ADD(M_SUB(M_DIV(M_DIV(y_t, Rd), cd), ale), M_MUL(sd_cd, I4));
        MPSGraphTensor *I2 = M_SUB(M_NEG(ale), I3);
        MPSGraphTensor *I1 = M_SUB(M_NEG(M_DIV(xi, M_MUL(cd, Rd))), M_MUL(sd_cd, I5));
        MPSGraphTensor *invRe = [g reciprocalWithTensor:M_ADD(d_et, k_eps) name:nil];
        MPSGraphTensor *A = M_MUL(qq, invRe), *qR = M_MUL(qq, invR);
        MPSGraphTensor *f1a_sd = M_MUL(k_f1a, sd);
        MPSGraphTensor *f1a_sc = M_MUL(f1a_sd, cd), *f1a_s2 = M_MUL(f1a_sd, sd);
        MPSGraphTensor *xqy = M_MUL(M_MUL(xi, qq), y11);
        MPSGraphTensor *tv0 = M_ADD(M_ADD(M_MUL(u1, M_ADD(M_ADD(xqy, tt), M_MUL(f1a_sd, I1))),
                                          M_MUL(u2, M_SUB(qR, M_MUL(f1a_sc, I3)))),
                                    M_MUL(u3i, M_ADD(M_NEG(M_MUL(q2, y11)), M_MUL(f1a_s2, I3))));
        MPSGraphTensor *tv1 = M_ADD(M_ADD(M_MUL(u1, M_ADD(M_ADD(M_MUL(M_MUL(y_t, qq), y11), M_MUL(A, cd)), M_MUL(f1a_sd, I2))),
                                          M_MUL(u2, M_SUB(M_ADD(M_MUL(M_MUL(y_t, qq), x11), M_MUL(cd, tt)), M_MUL(f1a_sc, I1)))),
                                    M_MUL(u3i, M_ADD(M_ADD(M_MUL(M_MUL(d_t, qq), x11), M_MUL(sd, M_SUB(xqy, tt))), M_MUL(f1a_s2, I1))));
        MPSGraphTensor *tv2 = M_ADD(M_ADD(M_MUL(u1, M_ADD(M_ADD(M_MUL(M_MUL(d_t, qq), y11), M_MUL(A, sd)), M_MUL(f1a_sd, I4))),
                                          M_MUL(u2, M_SUB(M_ADD(M_MUL(M_MUL(d_t, qq), x11), M_MUL(sd, tt)), M_MUL(f1a_sc, I5)))),
                                    M_MUL(u3i, M_ADD(M_SUB(M_NEG(M_MUL(M_MUL(y_t, qq), x11)), M_MUL(cd, M_SUB(xqy, tt))), M_MUL(f1a_s2, I5))));
        v0 = v0 ? M_ADD(v0, M_MUL(ks, tv0)) : M_MUL(ks, tv0);
        v1 = v1 ? M_ADD(v1, M_MUL(ks, tv1)) : M_MUL(ks, tv1);
        v2 = v2 ? M_ADD(v2, M_MUL(ks, tv2)) : M_MUL(ks, tv2);

        // Derivatives
        MPSGraphTensor *tt_xi = M_DIV(M_MUL(qq, et), M_ADD(M_MUL(R, xq2), k_eps));
        MPSGraphTensor *tt_et = M_DIV(M_MUL(qq, xi), M_ADD(M_MUL(R, eq2), k_eps));
        MPSGraphTensor *tt_q  = M_MUL(M_NEG(M_MUL(M_MUL(xi, et), invR)), M_ADD(M_DIV([g constantWithScalar:1.0f dataType:MPSDataTypeFloat32], M_ADD(xq2, k_eps)), M_DIV([g constantWithScalar:1.0f dataType:MPSDataTypeFloat32], M_ADD(eq2, k_eps))));
        // 2 * d(uA)/dz
        MPSGraphTensor *e0_1=M_SUB(M_MUL(k_half,tt_et),M_MUL(k_f2,M_MUL(M_MUL(xi,qq),invR3)));
        MPSGraphTensor *e1_1=M_NEG(M_MUL(k_f2,M_MUL(M_MUL(et,qq),invR3)));
        MPSGraphTensor *e2_1=M_ADD(M_MUL(k_f1,invR),M_MUL(k_f2,M_MUL(q2,invR3)));
        MPSGraphTensor *q0_1=M_ADD(M_MUL(k_half,tt_q),M_MUL(k_f2,M_MUL(xi,M_SUB(y11,M_MUL(q2,y32)))));
        MPSGraphTensor *q1_1=M_MUL(k_f2,M_SUB(invR,M_MUL(q2,invR3)));
        MPSGraphTensor *q2_1=M_SUB(M_MUL(k_f1,M_MUL(qq,y11)),M_MUL(k_f2,M_MUL(qq,M_SUB(M_MUL(k_2,y11),M_MUL(q2,y32)))));
        MPSGraphTensor *e0_2=e1_1;
        MPSGraphTensor *e1_2=M_ADD(M_MUL(k_half,tt_et),M_MUL(k_f2,M_MUL(qq,M_SUB(x11,M_MUL(et2,x32)))));
        MPSGraphTensor *e2_2=M_ADD(M_MUL(k_f1,M_MUL(et,x11)),M_MUL(k_f2,M_MUL(M_MUL(et,q2),x32)));
        MPSGraphTensor *q0_2=q1_1;
        MPSGraphTensor *q1_2=M_ADD(M_MUL(k_half,tt_q),M_MUL(k_f2,M_MUL(et,M_SUB(x11,M_MUL(q2,x32)))));
        MPSGraphTensor *q2_2=M_SUB(M_MUL(k_f1,M_MUL(qq,x11)),M_MUL(k_f2,M_MUL(qq,M_SUB(M_MUL(k_2,x11),M_MUL(q2,x32)))));
        MPSGraphTensor *e0_3=M_ADD(M_NEG(M_MUL(k_f1,invR)),M_MUL(k_f2,M_MUL(q2,invR3)));
        MPSGraphTensor *e1_3=M_ADD(M_NEG(M_MUL(k_f1,M_MUL(et,x11))),M_MUL(k_f2,M_MUL(M_MUL(et,q2),x32)));
        MPSGraphTensor *e2_3=M_SUB(M_MUL(k_half,tt_et),M_MUL(k_f2,M_MUL(qq,M_SUB(M_SUB(x11,M_MUL(et2,x32)),M_MUL(xi,invR3)))));
        MPSGraphTensor *q0_3=M_SUB(M_NEG(M_MUL(k_f1,M_MUL(qq,y11))),M_MUL(k_f2,M_MUL(qq,M_SUB(M_MUL(k_2,y11),M_MUL(q2,y32)))));
        MPSGraphTensor *q1_3=M_SUB(M_NEG(M_MUL(k_f1,M_MUL(qq,x11))),M_MUL(k_f2,M_MUL(qq,M_SUB(M_MUL(k_2,x11),M_MUL(q2,x32)))));
        MPSGraphTensor *q2_3=M_SUB(M_MUL(k_half,tt_q),M_MUL(k_f2,M_SUB(M_ADD(M_MUL(et,x11),M_MUL(xi,y11)),M_MUL(q2,M_ADD(M_MUL(et,x32),M_MUL(xi,y32))))));
        MPSGraphTensor *de0=M_ADD(M_ADD(M_MUL(u1,e0_1),M_MUL(u2,e0_2)),M_MUL(u3i,e0_3));
        MPSGraphTensor *de1=M_ADD(M_ADD(M_MUL(u1,M_SUB(M_MUL(e1_1,cd),M_MUL(e2_1,sd))),M_MUL(u2,M_SUB(M_MUL(e1_2,cd),M_MUL(e2_2,sd)))),M_MUL(u3i,M_SUB(M_MUL(e1_3,cd),M_MUL(e2_3,sd))));
        MPSGraphTensor *de2=M_ADD(M_ADD(M_MUL(u1,M_ADD(M_MUL(e1_1,sd),M_MUL(e2_1,cd))),M_MUL(u2,M_ADD(M_MUL(e1_2,sd),M_MUL(e2_2,cd)))),M_MUL(u3i,M_ADD(M_MUL(e1_3,sd),M_MUL(e2_3,cd))));
        MPSGraphTensor *dq0=M_ADD(M_ADD(M_MUL(u1,q0_1),M_MUL(u2,q0_2)),M_MUL(u3i,q0_3));
        MPSGraphTensor *dq1=M_ADD(M_ADD(M_MUL(u1,M_SUB(M_MUL(q1_1,cd),M_MUL(q2_1,sd))),M_MUL(u2,M_SUB(M_MUL(q1_2,cd),M_MUL(q2_2,sd)))),M_MUL(u3i,M_SUB(M_MUL(q1_3,cd),M_MUL(q2_3,sd))));
        MPSGraphTensor *dq2=M_ADD(M_ADD(M_MUL(u1,M_ADD(M_MUL(q1_1,sd),M_MUL(q2_1,cd))),M_MUL(u2,M_ADD(M_MUL(q1_2,sd),M_MUL(q2_2,cd)))),M_MUL(u3i,M_ADD(M_MUL(q1_3,sd),M_MUL(q2_3,cd))));
        MPSGraphTensor *ua_z0=M_MUL(k_2,M_SUB(M_MUL(de0,sd),M_MUL(dq0,cd)));
        MPSGraphTensor *ua_z1=M_MUL(k_2,M_SUB(M_MUL(de1,sd),M_MUL(dq1,cd)));
        MPSGraphTensor *ua_z2=M_MUL(k_2,M_SUB(M_MUL(de2,sd),M_MUL(dq2,cd)));

        // uC at z = 0
        MPSGraphTensor *Z32=M_SUB(M_MUL(sd,invR3),M_MUL(M_MUL(qq,cd),y32));
        MPSGraphTensor *c0_1=M_SUB(M_MUL(k_fa,M_MUL(M_MUL(xi,y11),cd)),M_MUL(k_alpha,M_MUL(M_MUL(xi,qq),Z32)));
        MPSGraphTensor *c1_1=M_SUB(M_MUL(k_fa,M_ADD(M_MUL(cd,invR),M_MUL(k_2,M_MUL(M_MUL(qq,y11),sd)))),M_MUL(k_alpha,M_MUL(M_MUL(d_t,qq),invR3)));
        MPSGraphTensor *c2_1=M_SUB(M_MUL(k_fa,M_MUL(M_MUL(qq,y11),cd)),M_MUL(k_alpha,M_ADD(M_MUL(M_MUL(d_t,et),invR3),M_MUL(xi2,Z32))));
        MPSGraphTensor *c0_2=M_SUB(M_SUB(M_MUL(k_fa,M_MUL(cd,invR)),M_MUL(M_MUL(qq,y11),sd)),M_MUL(k_alpha,M_MUL(M_MUL(d_t,qq),invR3)));
        MPSGraphTensor *c1_2=M_SUB(M_MUL(k_fa,M_MUL(y_t,x11)),M_MUL(k_alpha,M_MUL(M_MUL(d_t,et),M_MUL(qq,x32))));
        MPSGraphTensor *c2_2=M_SUB(M_SUB(M_NEG(M_MUL(d_t,x11)),M_MUL(M_MUL(xi,y11),sd)),M_MUL(k_alpha,M_MUL(d_t,M_SUB(x11,M_MUL(q2,x32)))));
        MPSGraphTensor *c0_3=M_ADD(M_NEG(M_MUL(k_fa,M_ADD(M_MUL(sd,invR),M_MUL(M_MUL(qq,y11),cd)))),M_MUL(k_alpha,M_MUL(q2,Z32)));
        MPSGraphTensor *c1_3=M_SUB(M_ADD(M_MUL(k_fa,M_MUL(k_2,M_MUL(M_MUL(xi,y11),sd))),M_MUL(d_t,x11)),M_MUL(k_alpha,M_MUL(d_t,M_SUB(x11,M_MUL(q2,x32)))));
        MPSGraphTensor *c2_3=M_ADD(M_MUL(k_fa,M_ADD(M_MUL(y_t,x11),M_MUL(M_MUL(xi,y11),cd))),M_MUL(k_alpha,M_MUL(qq,M_ADD(M_MUL(M_MUL(d_t,et),x32),M_MUL(xi,Z32)))));
        MPSGraphTensor *vc0=M_NEG(M_ADD(M_ADD(M_MUL(u1,c0_1),M_MUL(u2,c0_2)),M_MUL(u3i,c0_3)));
        MPSGraphTensor *vc1=M_NEG(M_ADD(M_ADD(M_MUL(u1,M_SUB(M_MUL(c1_1,cd),M_MUL(c2_1,sd))),M_MUL(u2,M_SUB(M_MUL(c1_2,cd),M_MUL(c2_2,sd)))),M_MUL(u3i,M_SUB(M_MUL(c1_3,cd),M_MUL(c2_3,sd)))));
        MPSGraphTensor *vc2=M_ADD(M_ADD(M_MUL(u1,M_ADD(M_MUL(c1_1,sd),M_MUL(c2_1,cd))),M_MUL(u2,M_ADD(M_MUL(c1_2,sd),M_MUL(c2_2,cd)))),M_MUL(u3i,M_ADD(M_MUL(c1_3,sd),M_MUL(c2_3,cd))));

        // uB derivs
        MPSGraphTensor *ale_x=M_MUL(xi,y11), *ale_y=M_ADD(M_MUL(invR,cd),M_MUL(M_MUL(qq,y11),sd)), *ale_z=M_NEG(M_SUB(M_MUL(invR,sd),M_MUL(M_MUL(qq,y11),cd)));
        MPSGraphTensor *I4_x=M_DIV(M_SUB(M_MUL(xi,D11),M_MUL(sd,ale_x)),cd);
        MPSGraphTensor *I4_y=M_DIV(M_SUB(M_MUL(y_t,D11),M_MUL(sd,ale_y)),cd);
        MPSGraphTensor *I4_z=M_DIV(M_SUB(M_NEG(invR),M_MUL(sd,ale_z)),cd);
        MPSGraphTensor *I3_x=M_ADD(M_SUB(M_DIV(M_NEG(M_DIV(M_MUL(M_MUL(y_t,xi),invR),Rd2)),cd),ale_x),M_MUL(sd_cd,I4_x));
        MPSGraphTensor *I3_y=M_ADD(M_SUB(M_DIV(M_SUB([g reciprocalWithTensor:Rd name:nil],M_DIV(M_MUL(M_MUL(y_t,y_t),invR),Rd2)),cd),ale_y),M_MUL(sd_cd,I4_y));
        MPSGraphTensor *I3_z=M_ADD(M_SUB(M_DIV(M_MUL(y_t,D11),cd),ale_z),M_MUL(sd_cd,I4_z));
        MPSGraphTensor *I2_x=M_SUB(M_NEG(ale_x),I3_x), *I2_y=M_SUB(M_NEG(ale_y),I3_y), *I2_z=M_SUB(M_NEG(ale_z),I3_z);
        MPSGraphTensor *inv_nd2=M_DIV(M_DIV(k_2,cd),M_ADD(M_ADD(M_MUL(N,N),M_MUL(D,D)),k_eps));
        MPSGraphTensor *X_x=M_DIV(xi,X), *X_y=M_DIV(M_MUL(qq,sd),X), *X_z=M_DIV(M_MUL(qq,cd),X);
        MPSGraphTensor *RX_x=M_ADD(M_MUL(xi,invR),X_x), *RX_y=M_ADD(M_MUL(y_t,invR),X_y), *RX_z=M_ADD(M_NEG(M_MUL(d_t,invR)),X_z);
        MPSGraphTensor *N_x=M_ADD(M_MUL(et,X_x),M_MUL(M_ADD(M_MUL(X_x,RX),M_MUL(X,RX_x)),sd));
        MPSGraphTensor *D_x=M_MUL(M_ADD(RX,M_MUL(xi,RX_x)),cd);
        MPSGraphTensor *N_y=M_ADD(M_ADD(M_MUL(cd,M_ADD(X,M_MUL(qq,cd))),M_MUL(et,M_ADD(X_y,M_MUL(sd,cd)))),M_MUL(M_ADD(M_MUL(X_y,RX),M_MUL(X,RX_y)),sd));
        MPSGraphTensor *D_y=M_MUL(M_MUL(xi,RX_y),cd);
        MPSGraphTensor *N_z=M_ADD(M_ADD(M_NEG(M_MUL(sd,M_ADD(X,M_MUL(qq,cd)))),M_MUL(et,M_ADD(X_z,M_MUL(cd,cd)))),M_MUL(M_ADD(M_MUL(X_z,RX),M_MUL(X,RX_z)),sd));
        MPSGraphTensor *D_z=M_MUL(M_MUL(xi,RX_z),cd);
        MPSGraphTensor *I5_x=M_MUL(inv_nd2,M_SUB(M_MUL(D,N_x),M_MUL(N,D_x)));
        MPSGraphTensor *I5_y=M_MUL(inv_nd2,M_SUB(M_MUL(D,N_y),M_MUL(N,D_y)));
        MPSGraphTensor *I5_z=M_MUL(inv_nd2,M_SUB(M_MUL(D,N_z),M_MUL(N,D_z)));
        MPSGraphTensor *I1_x=M_SUB(M_DIV(M_ADD(M_NEG([g reciprocalWithTensor:Rd name:nil]),M_DIV(M_MUL(xi2,invR),Rd2)),cd),M_MUL(sd_cd,I5_x));
        MPSGraphTensor *I1_y=M_SUB(M_DIV(M_DIV(M_MUL(M_MUL(xi,y_t),invR),Rd2),cd),M_MUL(sd_cd,I5_y));
        MPSGraphTensor *I1_z=M_SUB(M_DIV(M_NEG(M_MUL(xi,D11)),cd),M_MUL(sd_cd,I5_z));

        MPSGraphTensor *tt_x=tt_xi, *tt_y=M_ADD(M_MUL(tt_et,cd),M_MUL(tt_q,sd)), *tt_z=M_NEG(M_SUB(M_MUL(tt_et,sd),M_MUL(tt_q,cd)));
        MPSGraphTensor *y11_x=M_NEG(M_MUL(xi,y32)), *y11_y=M_SUB(M_NEG(M_MUL(invR3,cd)),M_MUL(M_MUL(qq,y32),sd)), *y11_z=M_SUB(M_MUL(invR3,sd),M_MUL(M_MUL(qq,y32),cd));
        MPSGraphTensor *x11_x=M_NEG(invR3), *x11_y=M_SUB(M_NEG(M_MUL(M_MUL(et,x32),cd)),M_MUL(M_MUL(qq,x32),sd)), *x11_z=M_SUB(M_MUL(M_MUL(et,x32),sd),M_MUL(M_MUL(qq,x32),cd));
        MPSGraphTensor *A_x=M_NEG(M_MUL(A,ale_x)), *A_y=M_SUB(M_MUL(sd,invRe),M_MUL(A,ale_y)), *A_z=M_SUB(M_MUL(cd,invRe),M_MUL(A,ale_z));
        MPSGraphTensor *qR_x=M_NEG(M_MUL(M_MUL(xi,qq),invR3)), *qR_y=M_SUB(M_MUL(sd,invR),M_MUL(M_MUL(qq,y_t),invR3)), *qR_z=M_ADD(M_MUL(cd,invR),M_MUL(M_MUL(qq,d_t),invR3));

        MPSGraphTensor *syy_y=M_ADD(M_MUL(sd,y11),M_MUL(qq,y11_y)), *syy_z=M_ADD(M_MUL(cd,y11),M_MUL(qq,y11_z));
        MPSGraphTensor *sxx_y=M_ADD(M_MUL(sd,x11),M_MUL(qq,x11_y)), *sxx_z=M_ADD(M_MUL(cd,x11),M_MUL(qq,x11_z));
        MPSGraphTensor *qy11=M_MUL(qq,y11), *qx11=M_MUL(qq,x11);
        MPSGraphTensor *xqy_x=M_ADD(qy11,M_MUL(M_MUL(xi,qq),y11_x));
        MPSGraphTensor *tbx0=M_ADD(M_ADD(M_MUL(u1,M_ADD(M_ADD(xqy_x,tt_x),M_MUL(f1a_sd,I1_x))),M_MUL(u2,M_SUB(qR_x,M_MUL(f1a_sc,I3_x)))),M_MUL(u3i,M_ADD(M_NEG(M_MUL(q2,y11_x)),M_MUL(f1a_s2,I3_x))));
        MPSGraphTensor *tbx1=M_ADD(M_ADD(M_MUL(u1,M_ADD(M_ADD(M_MUL(M_MUL(y_t,qq),y11_x),M_MUL(A_x,cd)),M_MUL(f1a_sd,I2_x))),M_MUL(u2,M_SUB(M_ADD(M_MUL(M_MUL(y_t,qq),x11_x),M_MUL(cd,tt_x)),M_MUL(f1a_sc,I1_x)))),M_MUL(u3i,M_ADD(M_ADD(M_MUL(M_MUL(d_t,qq),x11_x),M_MUL(sd,M_SUB(xqy_x,tt_x))),M_MUL(f1a_s2,I1_x))));
        MPSGraphTensor *tbx2=M_ADD(M_ADD(M_MUL(u1,M_ADD(M_ADD(M_MUL(M_MUL(d_t,qq),y11_x),M_MUL(A_x,sd)),M_MUL(f1a_sd,I4_x))),M_MUL(u2,M_SUB(M_ADD(M_MUL(M_MUL(d_t,qq),x11_x),M_MUL(sd,tt_x)),M_MUL(f1a_sc,I5_x)))),M_MUL(u3i,M_ADD(M_SUB(M_NEG(M_MUL(M_MUL(y_t,qq),x11_x)),M_MUL(cd,M_SUB(xqy_x,tt_x))),M_MUL(f1a_s2,I5_x))));

        MPSGraphTensor *tby0=M_ADD(M_ADD(M_MUL(u1,M_ADD(M_ADD(M_MUL(xi,syy_y),tt_y),M_MUL(f1a_sd,I1_y))),M_MUL(u2,M_SUB(qR_y,M_MUL(f1a_sc,I3_y)))),M_MUL(u3i,M_ADD(M_SUB(M_NEG(M_MUL(k_2,M_MUL(sd,qy11))),M_MUL(q2,y11_y)),M_MUL(f1a_s2,I3_y))));
        MPSGraphTensor *tby1=M_ADD(M_ADD(M_MUL(u1,M_ADD(M_ADD(M_ADD(qy11,M_MUL(y_t,syy_y)),M_MUL(A_y,cd)),M_MUL(f1a_sd,I2_y))),M_MUL(u2,M_SUB(M_ADD(M_ADD(qx11,M_MUL(y_t,sxx_y)),M_MUL(cd,tt_y)),M_MUL(f1a_sc,I1_y)))),M_MUL(u3i,M_ADD(M_ADD(M_MUL(d_t,sxx_y),M_MUL(sd,M_SUB(M_MUL(xi,syy_y),tt_y))),M_MUL(f1a_s2,I1_y))));
        MPSGraphTensor *tby2=M_ADD(M_ADD(M_MUL(u1,M_ADD(M_ADD(M_MUL(d_t,syy_y),M_MUL(A_y,sd)),M_MUL(f1a_sd,I4_y))),M_MUL(u2,M_SUB(M_ADD(M_MUL(d_t,sxx_y),M_MUL(sd,tt_y)),M_MUL(f1a_sc,I5_y)))),M_MUL(u3i,M_ADD(M_SUB(M_SUB(M_NEG(qx11),M_MUL(y_t,sxx_y)),M_MUL(cd,M_SUB(M_MUL(xi,syy_y),tt_y))),M_MUL(f1a_s2,I5_y))));

        MPSGraphTensor *tbz0=M_ADD(M_ADD(ua_z0,vc0),M_ADD(M_ADD(M_MUL(u1,M_ADD(M_ADD(M_MUL(xi,syy_z),tt_z),M_MUL(f1a_sd,I1_z))),M_MUL(u2,M_SUB(qR_z,M_MUL(f1a_sc,I3_z)))),M_MUL(u3i,M_ADD(M_SUB(M_NEG(M_MUL(k_2,M_MUL(cd,qy11))),M_MUL(q2,y11_z)),M_MUL(f1a_s2,I3_z)))));
        MPSGraphTensor *tbz1=M_ADD(M_ADD(ua_z1,vc1),M_ADD(M_ADD(M_MUL(u1,M_ADD(M_ADD(M_MUL(y_t,syy_z),M_MUL(A_z,cd)),M_MUL(f1a_sd,I2_z))),M_MUL(u2,M_SUB(M_ADD(M_MUL(y_t,sxx_z),M_MUL(cd,tt_z)),M_MUL(f1a_sc,I1_z)))),M_MUL(u3i,M_ADD(M_ADD(M_ADD(M_NEG(qx11),M_MUL(d_t,sxx_z)),M_MUL(sd,M_SUB(M_MUL(xi,syy_z),tt_z))),M_MUL(f1a_s2,I1_z)))));
        MPSGraphTensor *tbz2=M_ADD(M_ADD(ua_z2,vc2),M_ADD(M_ADD(M_MUL(u1,M_ADD(M_ADD(M_ADD(M_NEG(qy11),M_MUL(d_t,syy_z)),M_MUL(A_z,sd)),M_MUL(f1a_sd,I4_z))),M_MUL(u2,M_SUB(M_ADD(M_ADD(M_NEG(qx11),M_MUL(d_t,sxx_z)),M_MUL(sd,tt_z)),M_MUL(f1a_sc,I5_z)))),M_MUL(u3i,M_ADD(M_SUB(M_NEG(M_MUL(y_t,sxx_z)),M_MUL(cd,M_SUB(M_MUL(xi,syy_z),tt_z))),M_MUL(f1a_s2,I5_z)))));

        gx0 = gx0 ? M_ADD(gx0, M_MUL(ks, tbx0)) : M_MUL(ks, tbx0);
        gx1 = gx1 ? M_ADD(gx1, M_MUL(ks, tbx1)) : M_MUL(ks, tbx1);
        gx2 = gx2 ? M_ADD(gx2, M_MUL(ks, tbx2)) : M_MUL(ks, tbx2);
        gy0 = gy0 ? M_ADD(gy0, M_MUL(ks, tby0)) : M_MUL(ks, tby0);
        gy1 = gy1 ? M_ADD(gy1, M_MUL(ks, tby1)) : M_MUL(ks, tby1);
        gy2 = gy2 ? M_ADD(gy2, M_MUL(ks, tby2)) : M_MUL(ks, tby2);
        gz0 = gz0 ? M_ADD(gz0, M_MUL(ks, tbz0)) : M_MUL(ks, tbz0);
        gz1 = gz1 ? M_ADD(gz1, M_MUL(ks, tbz1)) : M_MUL(ks, tbz1);
        gz2 = gz2 ? M_ADD(gz2, M_MUL(ks, tbz2)) : M_MUL(ks, tbz2);
    }

    // Rotate local -> global & reduce across cf faults -> [no, 12]
    MPSGraphTensor *r00=sphi, *r01=M_NEG(cphi), *r10=cphi, *r11=sphi;
    MPSGraphTensor *ugx = M_MUL(M_ADD(M_MUL(r00, v0), M_MUL(r01, v1)), k_inv2pi);
    MPSGraphTensor *ugy = M_MUL(M_ADD(M_MUL(r10, v0), M_MUL(r11, v1)), k_inv2pi);
    MPSGraphTensor *ugz = M_MUL(v2, k_inv2pi);
    MPSGraphTensor *L0=M_MUL(gx0,k_inv2pi), *L1=M_MUL(gy0,k_inv2pi), *L2=M_MUL(gz0,k_inv2pi);
    MPSGraphTensor *L3=M_MUL(gx1,k_inv2pi), *L4=M_MUL(gy1,k_inv2pi), *L5=M_MUL(gz1,k_inv2pi);
    MPSGraphTensor *L6=M_MUL(gx2,k_inv2pi), *L7=M_MUL(gy2,k_inv2pi), *L8=M_MUL(gz2,k_inv2pi);
    MPSGraphTensor *m00=M_ADD(M_MUL(r00,L0),M_MUL(r01,L3)), *m01=M_ADD(M_MUL(r00,L1),M_MUL(r01,L4)), *m02=M_ADD(M_MUL(r00,L2),M_MUL(r01,L5));
    MPSGraphTensor *m10=M_ADD(M_MUL(r10,L0),M_MUL(r11,L3)), *m11=M_ADD(M_MUL(r10,L1),M_MUL(r11,L4)), *m12=M_ADD(M_MUL(r10,L2),M_MUL(r11,L5));
    MPSGraphTensor *g0=M_ADD(M_MUL(m00,r00),M_MUL(m01,r01)), *g1=M_ADD(M_MUL(m00,r10),M_MUL(m01,r11)), *g2=m02;
    MPSGraphTensor *g3=M_ADD(M_MUL(m10,r00),M_MUL(m11,r01)), *g4=M_ADD(M_MUL(m10,r10),M_MUL(m11,r11)), *g5=m12;
    MPSGraphTensor *g6=M_ADD(M_MUL(L6,r00),M_MUL(L7,r01)),   *g7=M_ADD(M_MUL(L6,r10),M_MUL(L7,r11)),   *g8=L8;
    NSArray *parts = @[ugx, ugy, ugz, g0, g1, g2, g3, g4, g5, g6, g7, g8];
    NSMutableArray *cols = [NSMutableArray arrayWithCapacity:12];
    for (MPSGraphTensor *pt in parts) {
        [cols addObject:[g reductionSumWithTensor:pt axis:1 name:nil]];
    }
    MPSGraphTensor *delta = [g concatTensors:cols dimension:1 name:nil];
    MPSGraphTensor *acc_out = M_ADD(t_ac, delta);
#undef M_ADD
#undef M_SUB
#undef M_MUL
#undef M_DIV
#undef M_NEG

    MPSGraphShapedType *st_o = [[MPSGraphShapedType alloc] initWithShape:sh_o dataType:MPSDataTypeFloat32];
    MPSGraphShapedType *st_f = [[MPSGraphShapedType alloc] initWithShape:sh_f dataType:MPSDataTypeFloat32];
    MPSGraphShapedType *st_a = [[MPSGraphShapedType alloc] initWithShape:sh_a dataType:MPSDataTypeFloat32];
    return gvs_bundle_compile(&s->mps_b0, g, @[t_ox, t_oy, t_fc, t_ac], @[st_o, st_o, st_f, st_a], @[acc_out]);
}

static bm_status gvs_okada_base_mps(gvs_state *s, gvs_cand cand)
{
    const uint32_t no = s->d0, cf = s->ok_chunk_flt, n_chunks = s->ok_chunk_obs;
    memset(s->mt3.contents, 0, (size_t)no * 12u * 4u);
    NSArray *sh_o = @[@(no), @1], *sh_f = @[@12, @(cf)], *sh_a = @[@(no), @12];
    MPSGraphTensorData *td_ox = [[MPSGraphTensorData alloc] initWithMTLBuffer:s->mt1 shape:sh_o dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_oy = [[MPSGraphTensorData alloc] initWithMTLBuffer:s->mt2 shape:sh_o dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_a0 = [[MPSGraphTensorData alloc] initWithMTLBuffer:s->mt3 shape:sh_a dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_a1 = [[MPSGraphTensorData alloc] initWithMTLBuffer:s->mt4 shape:sh_a dataType:MPSDataTypeFloat32];
    MPSCommandBuffer *mcb = [MPSCommandBuffer commandBufferFromCommandQueue:g_gvs_q];
    const uint8_t *fraw = (const uint8_t *)s->mt0.contents;
    size_t cbytes = (size_t)12u * cf * 4u;
    for (uint32_t ch = 0u; ch < n_chunks; ch++) {
        NSData *fd = [NSData dataWithBytesNoCopy:(void *)(fraw + ch * cbytes) length:cbytes freeWhenDone:NO];
        MPSGraphTensorData *td_fc = [[MPSGraphTensorData alloc] initWithDevice:[MPSGraphDevice deviceWithMTLDevice:g_gvs_dev] data:fd shape:sh_f dataType:MPSDataTypeFloat32];
        gvs_mps_args a;
        gvs_args_build(&s->mps_b0, @[td_ox, td_oy, td_fc, (ch & 1u) == 0u ? td_a0 : td_a1],
                       @[(ch & 1u) == 0u ? td_a1 : td_a0], &a);
        gvs_encode_mps_step(mcb, &s->mps_b0, &a, cand);
    }
    bm_status st = gvs_wait_mps_cb(mcb);
    if (st != BM_OK) return st;
    const float *acc = (const float *)(((n_chunks & 1u) == 0u) ? s->mt3.contents : s->mt4.contents);
    float *dsp = (float *)s->b0.contents, *strs = (float *)s->b1.contents, *cfs = (float *)s->b2.contents;
    const float lam = 3.0e10f, mu = 3.0e10f, fric = s->ok_p.friction_mu;
    for (uint32_t o = 0u; o < no; o++) {
        const float *r = acc + o * 12u;
        dsp[o*3u]=r[0]; dsp[o*3u+1u]=r[1]; dsp[o*3u+2u]=r[2];
        float dv = r[3]+r[7]+r[11];
        float sxx=lam*dv+2*mu*r[3], syy=lam*dv+2*mu*r[7], szz=lam*dv+2*mu*r[11];
        float sxy=mu*(r[4]+r[6]), sxz=mu*(r[5]+r[9]), syz=mu*(r[8]+r[10]);
        strs[o*6u]=sxx; strs[o*6u+1u]=syy; strs[o*6u+2u]=szz;
        strs[o*6u+3u]=sxy; strs[o*6u+4u]=sxz; strs[o*6u+5u]=syz;
        cfs[o] = sxy + fric * sxx;
    }
    return BM_OK;
}

// ===========================================================================
// CASE 4: gpu.geodyn.subduction.f32 (2D Subduction Corner-Flow + Upwind ADI)
// Standalone Apple baselines: GCD 10-core, Accelerate vDSP 10-core, MPSGraph
// ===========================================================================

static void gvs_gen_subduction(uint32_t nx, uint32_t ny, float *ti, float *hr)
{
    for (uint32_t j = 0u; j < ny; j++) {
        float frac = (float)j / (float)(ny - 1u);
        for (uint32_t i = 0u; i < nx; i++) {
            ti[(size_t)j * nx + i] = 273.15f + (1623.15f - 273.15f) * frac;
            hr[(size_t)j * nx + i] = 1.5e-6f * expf(-4.0f * frac);
        }
    }
}

static void gvs_sub_eval_vel_ht(const gvs_state *s, float *vx, float *vz,
                                float *ht)
{
    const uint32_t nx = s->d0, ny = s->d1;
    const float dx = s->sb_p.dx, dz = s->sb_p.dz;
    const float dip = s->sb_p.dip_rad, vs = s->sb_p.v_slab, hop = s->sb_p.h_override;
    const float sd = sinf(dip), cd = cosf(dip), td = sd / cd, x0 = hop / td;
    const float den = dip * dip - sd * sd;
    const float C = (dip * cd - sd) / den, D = (-dip * sd) / den;
    const float sw = s->sb_p.shear_width == 0.0f ? 2.0f * dz : s->sb_p.shear_width;
    const float sh_amp = (s->sb_p.shear_tau * vs) / (sqrtf(GVS_TWO_PI_F) * sw);
    const float inv2 = 0.5f / (sw * sw);
    const float *hr = (const float *)s->in1.contents;
    for (uint32_t j = 0u; j < ny; j++) {
        float z = (float)j * dz, x_sl = z / td;
        for (uint32_t i = 0u; i < nx; i++) {
            float x = (float)i * dx;
            size_t idx = (size_t)j * nx + i;
            if (x <= x_sl + 1e-6f * dx) { vx[idx] = vs * cd; vz[idx] = vs * sd; }
            else if (z < hop) { vx[idx] = 0.0f; vz[idx] = 0.0f; }
            else {
                float phi = fminf(fmaxf(atan2f(z - hop, x - x0), 0.0f), dip);
                float sp = sinf(phi), cp = cosf(phi);
                float ur = vs * (C * (sp + phi * cp) - D * phi * sp);
                float up = -vs * (C * phi * sp + D * (phi * cp - sp));
                vx[idx] = ur * cp - up * sp; vz[idx] = ur * sp + up * cp;
            }
            float h = s->sb_p.h_rad_uniform + hr[idx];
            if (sh_amp > 0.0f && z >= hop) {
                float d_sl = x * sd - z * cd;
                float e = -(d_sl * d_sl) * inv2;
                if (e > -80.0f) h += sh_amp * expf(e);
            }
            ht[idx] = h;
        }
    }
}

static bm_status gvs_subduction_base_cpu(gvs_state *s, int use_vdsp)
{
    const uint32_t nx = s->d0, ny = s->d1, nst = s->d2;
    const size_t n = (size_t)nx * ny;
    float *to = (float *)s->b0.contents;
    float *vx = (float *)s->ws_base, *vz = vx + n, *ht = vz + n, *t1 = ht + n;
    float *t2 = t1 + n, *vzt = t2 + n, *htt = vzt + n;
    gvs_sub_eval_vel_ht(s, vx, vz, ht);
    memcpy(to, s->in0.contents, n * 4u);
    const float rcp = 3300.0f * 1250.0f, kap = 3.0f / rcp;
    const float dt = s->sb_p.dt, dx = s->sb_p.dx, dz = s->sb_p.dz;
    const float rx = (kap * dt) / (dx * dx), rz = (kap * dt) / (dz * dz);
    const float dtdx = dt / dx, dtdz = dt / dz, hsrc = 0.5f * (dt / rcp);
    const uint32_t b0 = s->sb_p.bc_type[0], b1 = s->sb_p.bc_type[1];
    const uint32_t b2 = s->sb_p.bc_type[2], b3 = s->sb_p.bc_type[3];
    if (use_vdsp) {
        vDSP_mtrans(vz, 1, vzt, 1, nx, ny);
        vDSP_mtrans(ht, 1, htt, 1, nx, ny);
    }
    dispatch_queue_t dq = dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);

    for (uint32_t step = 0u; step < nst; step++) {
        // X-sweep
        dispatch_apply(GVS_CPU_THREADS, dq, ^(size_t pid) {
            uint32_t j0 = (uint32_t)(((uint64_t)ny * pid) / GVS_CPU_THREADS);
            uint32_t j1 = (uint32_t)(((uint64_t)ny * (pid + 1u)) / GVS_CPU_THREADS);
            float cp[2048], dp[2048];
            for (uint32_t j = j0; j < j1; j++) {
                size_t row = (size_t)j * nx;
                float pc = 0.0f, pd = 0.0f;
                for (uint32_t i = 0u; i < nx; i++) {
                    float sub=0, diag=1, sup=0, rhs=to[row+i];
                    if (i == 0u) { if (b0) { float um=vx[row]<0?(-vx[row])*dtdx:0; diag=1+rx+um; sup=-(rx+um); rhs+=hsrc*ht[row]; } }
                    else if (i+1u == nx) { if (b1) { float up=vx[row+i]>0?vx[row+i]*dtdx:0; sub=-(rx+up); diag=1+rx+up; rhs+=hsrc*ht[row+i]; } }
                    else { float u=vx[row+i], up=u>0?u*dtdx:0, um=u<0?(-u)*dtdx:0; sub=-(rx+up); diag=1+2*rx+up+um; sup=-(rx+um); rhs+=hsrc*ht[row+i]; }
                    float den = diag - sub * pc; pc = sup / den; pd = (rhs - sub * pd) / den;
                    cp[i] = pc; dp[i] = pd;
                }
                t1[row + nx - 1u] = dp[nx - 1u];
                for (int i = (int)nx - 2; i >= 0; i--) t1[row + (uint32_t)i] = dp[i] - cp[i] * t1[row + (uint32_t)i + 1u];
            }
        });
        if (use_vdsp) {
            vDSP_mtrans(t1, 1, t2, 1, nx, ny);
            dispatch_apply(GVS_CPU_THREADS, dq, ^(size_t pid) {
                uint32_t i0 = (uint32_t)(((uint64_t)nx * pid) / GVS_CPU_THREADS);
                uint32_t i1 = (uint32_t)(((uint64_t)nx * (pid + 1u)) / GVS_CPU_THREADS);
                float cp[2048], dp[2048];
                for (uint32_t i = i0; i < i1; i++) {
                    size_t row = (size_t)i * ny;
                    float pc = 0.0f, pd = 0.0f;
                    for (uint32_t j = 0u; j < ny; j++) {
                        float sub=0, diag=1, sup=0, rhs=t2[row+j];
                        if (j == 0u) { if (b2) { float wm=vzt[row]<0?(-vzt[row])*dtdz:0; diag=1+rz+wm; sup=-(rz+wm); rhs+=hsrc*htt[row]; } }
                        else if (j+1u == ny) { if (b3) { float wp=vzt[row+j]>0?vzt[row+j]*dtdz:0; sub=-(rz+wp); diag=1+rz+wp; rhs+=hsrc*htt[row+j]; } }
                        else { float w=vzt[row+j], wp=w>0?w*dtdz:0, wm=w<0?(-w)*dtdz:0; sub=-(rz+wp); diag=1+2*rz+wp+wm; sup=-(rz+wm); rhs+=hsrc*htt[row+j]; }
                        float den = diag - sub * pc; pc = sup / den; pd = (rhs - sub * pd) / den;
                        cp[j] = pc; dp[j] = pd;
                    }
                    t1[row + ny - 1u] = dp[ny - 1u];
                    for (int j = (int)ny - 2; j >= 0; j--) t1[row + (uint32_t)j] = dp[j] - cp[j] * t1[row + (uint32_t)j + 1u];
                }
            });
            vDSP_mtrans(t1, 1, to, 1, ny, nx);
        } else {
            dispatch_apply(GVS_CPU_THREADS, dq, ^(size_t pid) {
                uint32_t i0 = (uint32_t)(((uint64_t)nx * pid) / GVS_CPU_THREADS);
                uint32_t i1 = (uint32_t)(((uint64_t)nx * (pid + 1u)) / GVS_CPU_THREADS);
                float cp[2048], dp[2048];
                for (uint32_t i = i0; i < i1; i++) {
                    float pc = 0.0f, pd = 0.0f;
                    for (uint32_t j = 0u; j < ny; j++) {
                        size_t idx = (size_t)j * nx + i;
                        float sub=0, diag=1, sup=0, rhs=t1[idx];
                        if (j == 0u) { if (b2) { float wm=vz[idx]<0?(-vz[idx])*dtdz:0; diag=1+rz+wm; sup=-(rz+wm); rhs+=hsrc*ht[idx]; } }
                        else if (j+1u == ny) { if (b3) { float wp=vz[idx]>0?vz[idx]*dtdz:0; sub=-(rz+wp); diag=1+rz+wp; rhs+=hsrc*ht[idx]; } }
                        else { float w=vz[idx], wp=w>0?w*dtdz:0, wm=w<0?(-w)*dtdz:0; sub=-(rz+wp); diag=1+2*rz+wp+wm; sup=-(rz+wm); rhs+=hsrc*ht[idx]; }
                        float den = diag - sub * pc; pc = sup / den; pd = (rhs - sub * pd) / den;
                        cp[j] = pc; dp[j] = pd;
                    }
                    to[(size_t)(ny - 1u) * nx + i] = dp[ny - 1u];
                    for (int j = (int)ny - 2; j >= 0; j--) to[(size_t)j*nx+i] = dp[j] - cp[j]*to[(size_t)(j+1)*nx+i];
                }
            });
        }
    }
    return BM_OK;
}

static int gvs_build_mps_subduction(gvs_state *s)
{
    // Compile 1-step MPSGraph ADI solver (log2(nx) PCR X-sweep + log2(ny) PCR Z-sweep)
    const uint32_t nx = s->d0, ny = s->d1;
    const size_t n = (size_t)nx * ny;
    s->mt0 = gvs_alloc_shared(n * 4u); // alt T buffer
    float *vx = (float *)s->ws_base, *vz = vx + n, *ht = vz + n;
    gvs_sub_eval_vel_ht(s, vx, vz, ht);
    const float rcp = 3300.0f * 1250.0f, kap = 3.0f / rcp;
    const float dt = s->sb_p.dt, dx = s->sb_p.dx, dz = s->sb_p.dz;
    const float rx = (kap*dt)/(dx*dx), rz = (kap*dt)/(dz*dz), dtdx = dt/dx, dtdz = dt/dz, hsrc = 0.5f*(dt/rcp);
    const uint32_t b0 = s->sb_p.bc_type[0], b1 = s->sb_p.bc_type[1];
    const uint32_t b2 = s->sb_p.bc_type[2], b3 = s->sb_p.bc_type[3];

    // Precompute tridiagonal coeffs ax, bx, cx, hx_add [ny, nx] and az, bz, cz, hz_add [ny, nx]
    float *ax = (float *)malloc(n*4u), *bx = (float *)malloc(n*4u), *cx = (float *)malloc(n*4u), *hx_a = (float *)malloc(n*4u);
    float *az = (float *)malloc(n*4u), *bz = (float *)malloc(n*4u), *cz = (float *)malloc(n*4u), *hz_a = (float *)malloc(n*4u);
    if (!s->mt0 || !ax || !bx || !cx || !hx_a || !az || !bz || !cz || !hz_a) {
        free(ax); free(bx); free(cx); free(hx_a); free(az); free(bz); free(cz); free(hz_a);
        return 0;
    }
    for (uint32_t j = 0u; j < ny; j++) {
        for (uint32_t i = 0u; i < nx; i++) {
            size_t idx = (size_t)j * nx + i;
            float u = vx[idx], w = vz[idx], h = ht[idx];
            if (i == 0u) {
                if (b0) { float um=u<0?(-u)*dtdx:0; ax[idx]=0; bx[idx]=1+rx+um; cx[idx]=-(rx+um); hx_a[idx]=hsrc*h; }
                else { ax[idx]=0; bx[idx]=1; cx[idx]=0; hx_a[idx]=0; }
            } else if (i+1u == nx) {
                if (b1) { float up=u>0?u*dtdx:0; ax[idx]=-(rx+up); bx[idx]=1+rx+up; cx[idx]=0; hx_a[idx]=hsrc*h; }
                else { ax[idx]=0; bx[idx]=1; cx[idx]=0; hx_a[idx]=0; }
            } else {
                float up=u>0?u*dtdx:0, um=u<0?(-u)*dtdx:0;
                ax[idx]=-(rx+up); bx[idx]=1+2*rx+up+um; cx[idx]=-(rx+um); hx_a[idx]=hsrc*h;
            }
            if (j == 0u) {
                if (b2) { float wm=w<0?(-w)*dtdz:0; az[idx]=0; bz[idx]=1+rz+wm; cz[idx]=-(rz+wm); hz_a[idx]=hsrc*h; }
                else { az[idx]=0; bz[idx]=1; cz[idx]=0; hz_a[idx]=0; }
            } else if (j+1u == ny) {
                if (b3) { float wp=w>0?w*dtdz:0; az[idx]=-(rz+wp); bz[idx]=1+rz+wp; cz[idx]=0; hz_a[idx]=hsrc*h; }
                else { az[idx]=0; bz[idx]=1; cz[idx]=0; hz_a[idx]=0; }
            } else {
                float wp=w>0?w*dtdz:0, wm=w<0?(-w)*dtdz:0;
                az[idx]=-(rz+wp); bz[idx]=1+2*rz+wp+wm; cz[idx]=-(rz+wm); hz_a[idx]=hsrc*h;
            }
        }
    }

    MPSGraph *g = [MPSGraph new];
    NSArray *sh = @[@(ny), @(nx)];
    MPSGraphTensor *t_in = [g placeholderWithShape:sh dataType:MPSDataTypeFloat32 name:@"T"];
    // Helper: PCR solve along axis `dim` (0 or 1) of length `L`
    MPSGraphTensor *(^pcr_axis)(MPSGraphTensor *, MPSGraphTensor *, MPSGraphTensor *, MPSGraphTensor *, NSInteger, uint32_t) =
    ^MPSGraphTensor *(MPSGraphTensor *a, MPSGraphTensor *b, MPSGraphTensor *c, MPSGraphTensor *d, NSInteger dim, uint32_t L) {
        MPSGraphTensor *ones_pad_b = [g constantWithScalar:1.0f dataType:MPSDataTypeFloat32];
        for (uint32_t stp = 1u; stp < L; stp <<= 1u) {
            NSArray *z_sh = (dim == 1) ? @[@(ny), @(stp)] : @[@(stp), @(nx)];
            MPSGraphTensor *zp = [g constantWithScalar:0.0f shape:z_sh dataType:MPSDataTypeFloat32];
            MPSGraphTensor *op = [g multiplicationWithPrimaryTensor:ones_pad_b secondaryTensor:[g constantWithScalar:1.0f shape:z_sh dataType:MPSDataTypeFloat32] name:nil];
            // Shift right (+stp -> reads [i - stp])
            MPSGraphTensor *a_m = [g concatTensors:@[zp, [g sliceTensor:a dimension:dim start:0 length:L-stp name:nil]] dimension:dim name:nil];
            MPSGraphTensor *b_m = [g concatTensors:@[op, [g sliceTensor:b dimension:dim start:0 length:L-stp name:nil]] dimension:dim name:nil];
            MPSGraphTensor *c_m = [g concatTensors:@[zp, [g sliceTensor:c dimension:dim start:0 length:L-stp name:nil]] dimension:dim name:nil];
            MPSGraphTensor *d_m = [g concatTensors:@[zp, [g sliceTensor:d dimension:dim start:0 length:L-stp name:nil]] dimension:dim name:nil];
            // Shift left (-stp -> reads [i + stp])
            MPSGraphTensor *a_p = [g concatTensors:@[[g sliceTensor:a dimension:dim start:stp length:L-stp name:nil], zp] dimension:dim name:nil];
            MPSGraphTensor *b_p = [g concatTensors:@[[g sliceTensor:b dimension:dim start:stp length:L-stp name:nil], op] dimension:dim name:nil];
            MPSGraphTensor *c_p = [g concatTensors:@[[g sliceTensor:c dimension:dim start:stp length:L-stp name:nil], zp] dimension:dim name:nil];
            MPSGraphTensor *d_p = [g concatTensors:@[[g sliceTensor:d dimension:dim start:stp length:L-stp name:nil], zp] dimension:dim name:nil];

            MPSGraphTensor *k1 = [g negativeWithTensor:[g divisionWithPrimaryTensor:a secondaryTensor:b_m name:nil] name:nil];
            MPSGraphTensor *k2 = [g negativeWithTensor:[g divisionWithPrimaryTensor:c secondaryTensor:b_p name:nil] name:nil];
            MPSGraphTensor *nb = [g additionWithPrimaryTensor:b secondaryTensor:[g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:k1 secondaryTensor:c_m name:nil] secondaryTensor:[g multiplicationWithPrimaryTensor:k2 secondaryTensor:a_p name:nil] name:nil] name:nil];
            MPSGraphTensor *nd = [g additionWithPrimaryTensor:d secondaryTensor:[g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:k1 secondaryTensor:d_m name:nil] secondaryTensor:[g multiplicationWithPrimaryTensor:k2 secondaryTensor:d_p name:nil] name:nil] name:nil];
            a = [g multiplicationWithPrimaryTensor:k1 secondaryTensor:a_m name:nil];
            c = [g multiplicationWithPrimaryTensor:k2 secondaryTensor:c_p name:nil];
            b = nb; d = nd;
        }
        return [g divisionWithPrimaryTensor:d secondaryTensor:b name:nil];
    };
    MPSGraphTensor *t_ax = [g constantWithData:[NSData dataWithBytes:ax length:n*4u] shape:sh dataType:MPSDataTypeFloat32];
    MPSGraphTensor *t_bx = [g constantWithData:[NSData dataWithBytes:bx length:n*4u] shape:sh dataType:MPSDataTypeFloat32];
    MPSGraphTensor *t_cx = [g constantWithData:[NSData dataWithBytes:cx length:n*4u] shape:sh dataType:MPSDataTypeFloat32];
    MPSGraphTensor *t_hx = [g constantWithData:[NSData dataWithBytes:hx_a length:n*4u] shape:sh dataType:MPSDataTypeFloat32];
    MPSGraphTensor *t_az = [g constantWithData:[NSData dataWithBytes:az length:n*4u] shape:sh dataType:MPSDataTypeFloat32];
    MPSGraphTensor *t_bz = [g constantWithData:[NSData dataWithBytes:bz length:n*4u] shape:sh dataType:MPSDataTypeFloat32];
    MPSGraphTensor *t_cz = [g constantWithData:[NSData dataWithBytes:cz length:n*4u] shape:sh dataType:MPSDataTypeFloat32];
    MPSGraphTensor *t_hz = [g constantWithData:[NSData dataWithBytes:hz_a length:n*4u] shape:sh dataType:MPSDataTypeFloat32];
    free(ax); free(bx); free(cx); free(hx_a); free(az); free(bz); free(cz); free(hz_a);

    MPSGraphTensor *t_mid = pcr_axis(t_ax, t_bx, t_cx, [g additionWithPrimaryTensor:t_in secondaryTensor:t_hx name:nil], 1, nx);
    MPSGraphTensor *t_out = pcr_axis(t_az, t_bz, t_cz, [g additionWithPrimaryTensor:t_mid secondaryTensor:t_hz name:nil], 0, ny);
    MPSGraphShapedType *st = [[MPSGraphShapedType alloc] initWithShape:sh dataType:MPSDataTypeFloat32];
    if (!gvs_bundle_compile(&s->mps_b0, g, @[t_in], @[st], @[t_out])) return 0;

    MPSGraphTensorData *td0 = [[MPSGraphTensorData alloc] initWithMTLBuffer:s->b0  shape:sh dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td1 = [[MPSGraphTensorData alloc] initWithMTLBuffer:s->mt0 shape:sh dataType:MPSDataTypeFloat32];
    gvs_args_build(&s->mps_b0, @[td0], @[td1], &s->mps_a0);
    gvs_args_build(&s->mps_b0, @[td1], @[td0], &s->mps_a1);
    return 1;
}

static bm_status gvs_subduction_base_mps(gvs_state *s, gvs_cand cand)
{
    uint32_t nx = s->d0, ny = s->d1, nst = s->d2;
    size_t n = (size_t)nx * ny;
    memcpy(s->b0.contents, s->in0.contents, n * 4u);
    MPSCommandBuffer *mcb = [MPSCommandBuffer commandBufferFromCommandQueue:g_gvs_q];
    for (uint32_t step = 0u; step < nst; step++) {
        gvs_encode_mps_step(mcb, &s->mps_b0, (step & 1u) == 0u ? &s->mps_a0 : &s->mps_a1, cand);
    }
    bm_status st = gvs_wait_mps_cb(mcb);
    if (st == BM_OK && (nst & 1u) != 0u) memcpy(s->b0.contents, s->mt0.contents, n * 4u);
    return st;
}

// ===========================================================================
// CASE 5: geodyn.hetero.viscoelastic.f32 (Maxwell/Burgers + Rate-and-State)
// Standalone Apple baselines: Accelerate vForce 10-core, GCD 10-core
// ===========================================================================

static void gvs_gen_viscoelastic(uint32_t B, float *cfg)
{
    uint32_t rng = 0x186005u;
    memset(cfg, 0, (size_t)B * 16u * 4u);
    for (uint32_t b = 0u; b < B; b++) {
        float *r = cfg + (size_t)b * 16u;
        r[0] = gvs_randf(&rng, 2.5e10f, 3.8e10f);  // G_M
        r[1] = gvs_randf(&rng, 5.0e17f, 3.0e18f);  // eta_M
        r[2] = (b & 1u) ? gvs_randf(&rng, 4.0e10f, 8.0e10f) : 0.0f; // Burgers on odd
        r[3] = (b & 1u) ? gvs_randf(&rng, 1.0e17f, 5.0e17f) : 0.0f;
        r[4] = gvs_randf(&rng, 1.0e7f, 3.5e7f);    // sigma_0
        r[5] = gvs_randf(&rng, 0.0f, 2.0e-13f);    // eps_dot_bg
        r[6] = 5.0e7f; r[7] = 0.60f;
        r[8] = 0.010f; r[9] = 0.015f; r[10] = 0.02f; r[11] = 1.0e-6f;
        r[12] = gvs_randf(&rng, 0.5e-6f, 3.0e-6f); // V_init
        r[13] = gvs_randf(&rng, 5.0e3f, 2.0e4f);   // theta_init
        r[14] = 0.0f; r[15] = 0.0f;
    }
}

static bm_status gvs_viscoelastic_base_cpu(gvs_state *s, int use_vforce)
{
    const uint32_t B = s->d0, Nt = s->d1;
    const float dt = s->vs_p.dt;
    const float *cfg = (const float *)s->in0.contents;
    float *so = (float *)s->b0.contents, *mo = (float *)s->b1.contents;
    dispatch_queue_t dq = dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);

    dispatch_apply(GVS_CPU_THREADS, dq, ^(size_t pid) {
        uint32_t b0 = (uint32_t)(((uint64_t)B * pid) / GVS_CPU_THREADS);
        uint32_t b1 = (uint32_t)(((uint64_t)B * (pid + 1u)) / GVS_CPU_THREADS);
        if (!use_vforce) {
            for (uint32_t b = b0; b < b1; b++) {
                const float *r = cfg + (size_t)b * 16u;
                float Gm=r[0], em=r[1], Gk=r[2], ek=r[3], sig0=r[4], ed=r[5];
                float mu0=r[7], a=r[8], bp=r[9], Dc=r[10], V0=r[11], V=r[12], th=r[13];
                float sig1=sig0, sig2=0.0f, e1=1.0f, e2=1.0f, c1=0.0f, c2=0.0f;
                int burg = (Gk > 0.0f && ek > 0.0f);
                if (!burg) {
                    float xm = (Gm * dt) / em;
                    e1 = xm > 80.0f ? 0.0f : expf(-xm); c1 = dt * Gm * gvs_phi1_neg(xm);
                } else {
                    float rm=Gm/em, rk=Gk/ek, rmk=Gm/ek, p1=rm+rk+rmk, p2=rm*rk;
                    float disc = hypotf(rk+rmk-rm, 2.0f*sqrtf(rm*rmk));
                    float l1 = 0.5f*(p1+disc), l2 = p2/l1;
                    float g1 = Gm*((l1-rk)/disc), g2 = Gm-g1;
                    sig1 = sig0*(g1/Gm); sig2 = sig0 - sig1;
                    float x1=l1*dt, x2=l2*dt;
                    e1 = x1>80?0:expf(-x1); e2 = x2>80?0:expf(-x2);
                    c1 = dt*g1*gvs_phi1_neg(x1); c2 = dt*g2*gvs_phi1_neg(x2);
                }
                float xt = (V * dt) / Dc;
                float et = xt > 80.0f ? 0.0f : expf(-xt), th_add = dt * gvs_phi1_neg(xt);
                float base_mu = mu0 + a * logf(V / V0), v0_dc = V0 / Dc;
                float *sr = so + (size_t)b * Nt, *mr = mo + (size_t)b * Nt;
                for (uint32_t t = 0u; t < Nt; t++) {
                    sig1 = sig1 * e1 + c1 * ed;
                    if (burg) sig2 = sig2 * e2 + c2 * ed;
                    sr[t] = burg ? (sig1 + sig2) : sig1;
                    th = th * et + th_add;
                    mr[t] = base_mu + bp * logf(fmaxf(v0_dc * th, 1.0e-30f));
                }
            }
        } else {
            // Accelerate vForce batched across 128-patch chunks
            enum { CH = 128 };
            float s1[CH], s2[CH], e1[CH], e2[CH], add1[CH], add2[CH];
            float th[CH], et[CH], th_add[CH], bmu[CH], v0dc[CH], bpv[CH];
            float log_in[CH], log_out[CH];
            for (uint32_t bs = b0; bs < b1; bs += CH) {
                int cnt = (int)(bs + CH <= b1 ? CH : (b1 - bs));
                for (int k = 0; k < cnt; k++) {
                    const float *r = cfg + (size_t)(bs + (uint32_t)k) * 16u;
                    float Gm=r[0], em=r[1], Gk=r[2], ek=r[3], sig0=r[4], ed=r[5];
                    float mu0=r[7], a=r[8], bp=r[9], Dc=r[10], V0=r[11], V=r[12];
                    int burg = (Gk > 0.0f && ek > 0.0f);
                    if (!burg) {
                        float xm = (Gm*dt)/em;
                        s1[k]=sig0; s2[k]=0; e1[k]=xm>80?0:expf(-xm); e2[k]=0;
                        add1[k]=dt*Gm*gvs_phi1_neg(xm)*ed; add2[k]=0;
                    } else {
                        float rm=Gm/em, rk=Gk/ek, rmk=Gm/ek, p1=rm+rk+rmk, p2=rm*rk;
                        float disc=hypotf(rk+rmk-rm, 2.0f*sqrtf(rm*rmk));
                        float l1=0.5f*(p1+disc), l2=p2/l1, g1=Gm*((l1-rk)/disc), g2=Gm-g1;
                        s1[k]=sig0*(g1/Gm); s2[k]=sig0-s1[k];
                        float x1=l1*dt, x2=l2*dt;
                        e1[k]=x1>80?0:expf(-x1); e2[k]=x2>80?0:expf(-x2);
                        add1[k]=dt*g1*gvs_phi1_neg(x1)*ed; add2[k]=dt*g2*gvs_phi1_neg(x2)*ed;
                    }
                    float xt = (V*dt)/Dc;
                    th[k]=r[13]; et[k]=xt>80?0:expf(-xt); th_add[k]=dt*gvs_phi1_neg(xt);
                    bmu[k]=mu0+a*logf(V/V0); v0dc[k]=V0/Dc; bpv[k]=bp;
                }
                for (uint32_t t = 0u; t < Nt; t++) {
                    for (int k = 0; k < cnt; k++) {
                        s1[k] = s1[k]*e1[k] + add1[k];
                        s2[k] = s2[k]*e2[k] + add2[k];
                        so[(size_t)(bs+(uint32_t)k)*Nt + t] = s1[k] + s2[k];
                        th[k] = th[k]*et[k] + th_add[k];
                        log_in[k] = fmaxf(v0dc[k]*th[k], 1.0e-30f);
                    }
                    vvlogf(log_out, log_in, &cnt);
                    for (int k = 0; k < cnt; k++) {
                        mo[(size_t)(bs+(uint32_t)k)*Nt + t] = bmu[k] + bpv[k]*log_out[k];
                    }
                }
            }
        }
    });
    return BM_OK;
}

// ===========================================================================
// CASE 6: gpu.geodyn.gia.f32 (Spectral GIA + Sea-Level Equation)
// Standalone Apple baselines: GCD 10-core, Accelerate vDSP_fft2d, MPSGraph FFT
// ===========================================================================

static void gvs_gen_gia(uint32_t nx, uint32_t ny, float *ice, float *oc)
{
    for (uint32_t j = 0u; j < ny; j++) {
        double y = (double)j / (double)ny;
        for (uint32_t i = 0u; i < nx; i++) {
            double x = (double)i / (double)nx;
            double r = hypot(x - 0.5, y - 0.5);
            size_t idx = (size_t)j * nx + i;
            if (r < 0.22) {
                ice[idx] = (float)(2500.0 * (1.0 - r / 0.22));
                oc[idx] = 0.0f;
            } else {
                ice[idx] = 0.0f;
                oc[idx] = 1.0f;
            }
        }
    }
}

static void gvs_fft1d_standalone(float *re, float *im, uint32_t N, int inv)
{
    uint32_t j = 0u;
    for (uint32_t i = 1u; i < N; i++) {
        uint32_t bit = N >> 1u;
        while (j & bit) { j ^= bit; bit >>= 1u; }
        j ^= bit;
        if (i < j) {
            float tr = re[i]; re[i] = re[j]; re[j] = tr;
            float ti = im[i]; im[i] = im[j]; im[j] = ti;
        }
    }
    const float sgn = inv ? 1.0f : -1.0f;
    for (uint32_t len = 2u; len <= N; len <<= 1u) {
        uint32_t hl = len >> 1u;
        float ang = sgn * (GVS_TWO_PI_F / (float)len);
        float wmr = cosf(ang), wmi = sinf(ang);
        for (uint32_t s = 0u; s < N; s += len) {
            float wr = 1.0f, wi = 0.0f;
            for (uint32_t k = 0u; k < hl; k++) {
                uint32_t u = s + k, v = u + hl;
                float tr = re[v]*wr - im[v]*wi, ti = re[v]*wi + im[v]*wr;
                re[v] = re[u]-tr; im[v] = im[u]-ti; re[u] += tr; im[u] += ti;
                float nwr = wr*wmr - wi*wmi; wi = wr*wmi + wi*wmr; wr = nwr;
            }
        }
    }
    if (inv) {
        float sc = 1.0f / (float)N;
        for (uint32_t i = 0u; i < N; i++) { re[i] *= sc; im[i] *= sc; }
    }
}

static void gvs_fft2d_gcd(float *re, float *im, uint32_t nx, uint32_t ny, int inv)
{
    dispatch_queue_t dq = dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
    dispatch_apply(GVS_CPU_THREADS, dq, ^(size_t pid) {
        uint32_t j0 = (uint32_t)(((uint64_t)ny * pid) / GVS_CPU_THREADS);
        uint32_t j1 = (uint32_t)(((uint64_t)ny * (pid + 1u)) / GVS_CPU_THREADS);
        for (uint32_t j = j0; j < j1; j++) gvs_fft1d_standalone(re + (size_t)j*nx, im + (size_t)j*nx, nx, inv);
    });
    dispatch_apply(GVS_CPU_THREADS, dq, ^(size_t pid) {
        uint32_t i0 = (uint32_t)(((uint64_t)nx * pid) / GVS_CPU_THREADS);
        uint32_t i1 = (uint32_t)(((uint64_t)nx * (pid + 1u)) / GVS_CPU_THREADS);
        float cr[2048], ci[2048];
        for (uint32_t i = i0; i < i1; i++) {
            for (uint32_t j = 0u; j < ny; j++) { cr[j]=re[(size_t)j*nx+i]; ci[j]=im[(size_t)j*nx+i]; }
            gvs_fft1d_standalone(cr, ci, ny, inv);
            for (uint32_t j = 0u; j < ny; j++) { re[(size_t)j*nx+i]=cr[j]; im[(size_t)j*nx+i]=ci[j]; }
        }
    });
}

static bm_status gvs_gia_base_cpu(gvs_state *s, int use_vdsp)
{
    const uint32_t nx = s->d0, ny = s->d1, nt = s->d2;
    const size_t n = (size_t)nx * ny;
    const float *ice = (const float *)s->in0.contents, *oc = (const float *)s->in1.contents;
    float *up = (float *)s->b0.contents, *ge = (float *)s->b1.contents, *rs = (float *)s->b2.contents;
    float *re = s->gia_ws_re, *im = s->gia_ws_im;
    float *m1r = s->gia_m1r, *m1i = s->gia_m1i, *m2r = s->gia_m2r, *m2i = s->gia_m2i;
    const float *tbl = s->gia_spec_tbl;
    memset(m1r, 0, n*4u); memset(m1i, 0, n*4u);
    memset(m2r, 0, n*4u); memset(m2i, 0, n*4u);
    memset(rs, 0, n*4u);
    const float rho_i = 917.0f, rho_w = 1025.0f, rho_m = 3300.0f;
    const uint32_t n_sle = s->gi_p.n_sle_iters;
    double ice_sum = 0.0;
    for (size_t i = 0u; i < n; i++) ice_sum += (double)ice[i];
    DSPSplitComplex sc_s = {re, im};
    float inv_n = 1.0f / (float)n;

    for (uint32_t step = 0u; step < nt; step++) {
        for (uint32_t sle = 0u; sle < n_sle; sle++) {
            int commit = (sle + 1u == n_sle);
            for (size_t i = 0u; i < n; i++) { re[i] = rho_i*ice[i] + rho_w*(oc[i]*rs[i]); im[i] = 0.0f; }
            if (use_vdsp) {
                vDSP_fft2d_zip(s->gia_fft_setup, &sc_s, 1, 0, s->gia_logx, s->gia_logy, kFFTDirection_Forward);
            } else {
                gvs_fft2d_gcd(re, im, nx, ny, 0);
            }
            for (size_t idx = 0u; idx < n; idx++) {
                const float *tb = tbl + idx * 8u;
                float lr=re[idx], li=im[idx];
                float nw1r=m1r[idx]*tb[1]+lr*tb[2], nw1i=m1i[idx]*tb[1]+li*tb[2];
                float nw2r=m2r[idx]*tb[3]+lr*tb[4], nw2i=m2i[idx]*tb[3]+li*tb[4];
                float ur=lr*tb[5]+nw1r+nw2r, ui=li*tb[5]+nw1i+nw2i;
                if (commit) { m1r[idx]=nw1r; m1i[idx]=nw1i; m2r[idx]=nw2r; m2i[idx]=nw2i; }
                float gr=tb[6]*(lr+rho_m*ur), gi=tb[6]*(li+rho_m*ui);
                re[idx]=gr-ui; im[idx]=gi+ur;
            }
            if (use_vdsp) {
                vDSP_fft2d_zip(s->gia_fft_setup, &sc_s, 1, 0, s->gia_logx, s->gia_logy, kFFTDirection_Inverse);
                vDSP_vsmul(re, 1, &inv_n, ge, 1, n);
                vDSP_vsmul(im, 1, &inv_n, up, 1, n);
            } else {
                gvs_fft2d_gcd(re, im, nx, ny, 1);
                memcpy(ge, re, n*4u); memcpy(up, im, n*4u);
            }
            double oc_int = 0.0;
            for (size_t i = 0u; i < n; i++) oc_int += (double)oc[i]*((double)ge[i]-(double)up[i]);
            float cf = (float)(-((double)(rho_i/rho_w)*ice_sum + oc_int) / s->gia_ocean_sum);
            for (size_t i = 0u; i < n; i++) rs[i] = oc[i]*((ge[i]-up[i])+cf);
        }
    }
    return BM_OK;
}

static int gvs_build_mps_gia(gvs_state *s)
{
    if (@available(macOS 14.0, *)) {
        const uint32_t nx = s->d0, ny = s->d1;
        const size_t n = (size_t)nx * ny;
        // Allocate ping-pong buffers for (rsl, m1r, m1i, m2r, m2i)
        s->mt0 = gvs_alloc_shared(n*4u); // m1r_0
        s->mt1 = gvs_alloc_shared(n*4u); // m1i_0
        s->mt2 = gvs_alloc_shared(n*4u); // m2r_0
        s->mt3 = gvs_alloc_shared(n*4u); // m2i_0
        s->mt4 = gvs_alloc_shared(n*4u); // m1r_1
        s->mt5 = gvs_alloc_shared(n*4u); // m1i_1
        s->mt6 = gvs_alloc_shared(n*4u); // m2r_1
        s->mt7 = gvs_alloc_shared(n*4u); // m2i_1
        s->mt8 = gvs_alloc_shared(n*4u); // rsl_alt
        if (!s->mt0||!s->mt1||!s->mt2||!s->mt3||!s->mt4||!s->mt5||!s->mt6||!s->mt7||!s->mt8) return 0;

        float *t1=(float*)malloc(n*4u), *t2=(float*)malloc(n*4u), *t3=(float*)malloc(n*4u);
        float *t4=(float*)malloc(n*4u), *t5=(float*)malloc(n*4u), *t6=(float*)malloc(n*4u);
        if (!t1||!t2||!t3||!t4||!t5||!t6) { free(t1);free(t2);free(t3);free(t4);free(t5);free(t6); return 0; }
        for (size_t i = 0u; i < n; i++) {
            const float *tb = s->gia_spec_tbl + i * 8u;
            t1[i]=tb[1]; t2[i]=tb[2]; t3[i]=tb[3]; t4[i]=tb[4]; t5[i]=tb[5]; t6[i]=tb[6];
        }
        double ice_sum = 0.0;
        const float *ice = (const float *)s->in0.contents;
        for (size_t i = 0u; i < n; i++) ice_sum += (double)ice[i];
        float ice_term = (float)((917.0 / 1025.0) * ice_sum);
        float inv_oa = (float)(-1.0 / s->gia_ocean_sum);

        MPSGraph *g = [MPSGraph new];
        NSArray *sh = @[@(ny), @(nx)];
        MPSGraphTensor *p_rs  = [g placeholderWithShape:sh dataType:MPSDataTypeFloat32 name:@"rs"];
        MPSGraphTensor *p_m1r = [g placeholderWithShape:sh dataType:MPSDataTypeFloat32 name:@"m1r"];
        MPSGraphTensor *p_m1i = [g placeholderWithShape:sh dataType:MPSDataTypeFloat32 name:@"m1i"];
        MPSGraphTensor *p_m2r = [g placeholderWithShape:sh dataType:MPSDataTypeFloat32 name:@"m2r"];
        MPSGraphTensor *p_m2i = [g placeholderWithShape:sh dataType:MPSDataTypeFloat32 name:@"m2i"];
        MPSGraphTensor *c_ice = [g constantWithData:[NSData dataWithBytes:s->in0.contents length:n*4u] shape:sh dataType:MPSDataTypeFloat32];
        MPSGraphTensor *c_oc  = [g constantWithData:[NSData dataWithBytes:s->in1.contents length:n*4u] shape:sh dataType:MPSDataTypeFloat32];
        MPSGraphTensor *c_t1  = [g constantWithData:[NSData dataWithBytes:t1 length:n*4u] shape:sh dataType:MPSDataTypeFloat32];
        MPSGraphTensor *c_t2  = [g constantWithData:[NSData dataWithBytes:t2 length:n*4u] shape:sh dataType:MPSDataTypeFloat32];
        MPSGraphTensor *c_t3  = [g constantWithData:[NSData dataWithBytes:t3 length:n*4u] shape:sh dataType:MPSDataTypeFloat32];
        MPSGraphTensor *c_t4  = [g constantWithData:[NSData dataWithBytes:t4 length:n*4u] shape:sh dataType:MPSDataTypeFloat32];
        MPSGraphTensor *c_t5  = [g constantWithData:[NSData dataWithBytes:t5 length:n*4u] shape:sh dataType:MPSDataTypeFloat32];
        MPSGraphTensor *c_t6  = [g constantWithData:[NSData dataWithBytes:t6 length:n*4u] shape:sh dataType:MPSDataTypeFloat32];
        free(t1); free(t2); free(t3); free(t4); free(t5); free(t6);

        MPSGraphFFTDescriptor *fd_fwd = [MPSGraphFFTDescriptor descriptor];
        fd_fwd.inverse = NO; fd_fwd.scalingMode = MPSGraphFFTScalingModeNone;
        MPSGraphFFTDescriptor *fd_inv = [MPSGraphFFTDescriptor descriptor];
        fd_inv.inverse = YES; fd_inv.scalingMode = MPSGraphFFTScalingModeSize;
        MPSGraphTensor *k_ri = [g constantWithScalar:917.0f dataType:MPSDataTypeFloat32];
        MPSGraphTensor *k_rw = [g constantWithScalar:1025.0f dataType:MPSDataTypeFloat32];
        MPSGraphTensor *k_rm = [g constantWithScalar:3300.0f dataType:MPSDataTypeFloat32];
        MPSGraphTensor *k_z  = [g constantWithScalar:0.0f shape:sh dataType:MPSDataTypeFloat32];
        MPSGraphTensor *k_it = [g constantWithScalar:ice_term dataType:MPSDataTypeFloat32];
        MPSGraphTensor *k_io = [g constantWithScalar:inv_oa dataType:MPSDataTypeFloat32];

        // 2-iter SLE unrolled inside 1 step graph (sle=0 preview, sle=1 commit!)
        MPSGraphTensor *rs_cur = p_rs;
        MPSGraphTensor *ge_out = nil, *up_out = nil;
        MPSGraphTensor *om1r = p_m1r, *om1i = p_m1i, *om2r = p_m2r, *om2i = p_m2i;
        for (uint32_t sle = 0u; sle < s->gi_p.n_sle_iters; sle++) {
            MPSGraphTensor *load = [g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:k_ri secondaryTensor:c_ice name:nil]
                secondaryTensor:[g multiplicationWithPrimaryTensor:k_rw secondaryTensor:[g multiplicationWithPrimaryTensor:c_oc secondaryTensor:rs_cur name:nil] name:nil] name:nil];
            MPSGraphTensor *lc = [g complexTensorWithRealTensor:load imaginaryTensor:k_z name:nil];
            MPSGraphTensor *L = [g fastFourierTransformWithTensor:lc axes:@[@0,@1] descriptor:fd_fwd name:nil];
            MPSGraphTensor *lr = [g realPartOfTensor:L name:nil], *li = [g imaginaryPartOfTensor:L name:nil];
            MPSGraphTensor *nw1r = [g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:p_m1r secondaryTensor:c_t1 name:nil] secondaryTensor:[g multiplicationWithPrimaryTensor:lr secondaryTensor:c_t2 name:nil] name:nil];
            MPSGraphTensor *nw1i = [g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:p_m1i secondaryTensor:c_t1 name:nil] secondaryTensor:[g multiplicationWithPrimaryTensor:li secondaryTensor:c_t2 name:nil] name:nil];
            MPSGraphTensor *nw2r = [g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:p_m2r secondaryTensor:c_t3 name:nil] secondaryTensor:[g multiplicationWithPrimaryTensor:lr secondaryTensor:c_t4 name:nil] name:nil];
            MPSGraphTensor *nw2i = [g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:p_m2i secondaryTensor:c_t3 name:nil] secondaryTensor:[g multiplicationWithPrimaryTensor:li secondaryTensor:c_t4 name:nil] name:nil];
            MPSGraphTensor *ur = [g additionWithPrimaryTensor:[g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:lr secondaryTensor:c_t5 name:nil] secondaryTensor:nw1r name:nil] secondaryTensor:nw2r name:nil];
            MPSGraphTensor *ui = [g additionWithPrimaryTensor:[g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:li secondaryTensor:c_t5 name:nil] secondaryTensor:nw1i name:nil] secondaryTensor:nw2i name:nil];
            MPSGraphTensor *gr = [g multiplicationWithPrimaryTensor:c_t6 secondaryTensor:[g additionWithPrimaryTensor:lr secondaryTensor:[g multiplicationWithPrimaryTensor:k_rm secondaryTensor:ur name:nil] name:nil] name:nil];
            MPSGraphTensor *gi = [g multiplicationWithPrimaryTensor:c_t6 secondaryTensor:[g additionWithPrimaryTensor:li secondaryTensor:[g multiplicationWithPrimaryTensor:k_rm secondaryTensor:ui name:nil] name:nil] name:nil];
            MPSGraphTensor *zc = [g complexTensorWithRealTensor:[g subtractionWithPrimaryTensor:gr secondaryTensor:ui name:nil]
                                                imaginaryTensor:[g additionWithPrimaryTensor:gi secondaryTensor:ur name:nil] name:nil];
            MPSGraphTensor *zs = [g fastFourierTransformWithTensor:zc axes:@[@0,@1] descriptor:fd_inv name:nil];
            ge_out = [g realPartOfTensor:zs name:nil];
            up_out = [g imaginaryPartOfTensor:zs name:nil];
            MPSGraphTensor *diff = [g subtractionWithPrimaryTensor:ge_out secondaryTensor:up_out name:nil];
            MPSGraphTensor *oint = [g reductionSumWithTensor:[g multiplicationWithPrimaryTensor:c_oc secondaryTensor:diff name:nil] axes:@[@0,@1] name:nil];
            MPSGraphTensor *ce = [g multiplicationWithPrimaryTensor:[g additionWithPrimaryTensor:k_it secondaryTensor:oint name:nil] secondaryTensor:k_io name:nil];
            rs_cur = [g multiplicationWithPrimaryTensor:c_oc secondaryTensor:[g additionWithPrimaryTensor:diff secondaryTensor:ce name:nil] name:nil];
            if (sle + 1u == s->gi_p.n_sle_iters) { om1r=nw1r; om1i=nw1i; om2r=nw2r; om2i=nw2i; }
        }

        MPSGraphShapedType *st = [[MPSGraphShapedType alloc] initWithShape:sh dataType:MPSDataTypeFloat32];
        if (!gvs_bundle_compile(&s->mps_b0, g, @[p_rs, p_m1r, p_m1i, p_m2r, p_m2i], @[st,st,st,st,st],
                                @[up_out, ge_out, rs_cur, om1r, om1i, om2r, om2i])) return 0;

        MPSGraphTensorData *td_up  = [[MPSGraphTensorData alloc] initWithMTLBuffer:s->b0  shape:sh dataType:MPSDataTypeFloat32];
        MPSGraphTensorData *td_ge  = [[MPSGraphTensorData alloc] initWithMTLBuffer:s->b1  shape:sh dataType:MPSDataTypeFloat32];
        MPSGraphTensorData *td_rs0 = [[MPSGraphTensorData alloc] initWithMTLBuffer:s->b2  shape:sh dataType:MPSDataTypeFloat32];
        MPSGraphTensorData *td_rs1 = [[MPSGraphTensorData alloc] initWithMTLBuffer:s->mt8 shape:sh dataType:MPSDataTypeFloat32];
        MPSGraphTensorData *td_1r0 = [[MPSGraphTensorData alloc] initWithMTLBuffer:s->mt0 shape:sh dataType:MPSDataTypeFloat32];
        MPSGraphTensorData *td_1i0 = [[MPSGraphTensorData alloc] initWithMTLBuffer:s->mt1 shape:sh dataType:MPSDataTypeFloat32];
        MPSGraphTensorData *td_2r0 = [[MPSGraphTensorData alloc] initWithMTLBuffer:s->mt2 shape:sh dataType:MPSDataTypeFloat32];
        MPSGraphTensorData *td_2i0 = [[MPSGraphTensorData alloc] initWithMTLBuffer:s->mt3 shape:sh dataType:MPSDataTypeFloat32];
        MPSGraphTensorData *td_1r1 = [[MPSGraphTensorData alloc] initWithMTLBuffer:s->mt4 shape:sh dataType:MPSDataTypeFloat32];
        MPSGraphTensorData *td_1i1 = [[MPSGraphTensorData alloc] initWithMTLBuffer:s->mt5 shape:sh dataType:MPSDataTypeFloat32];
        MPSGraphTensorData *td_2r1 = [[MPSGraphTensorData alloc] initWithMTLBuffer:s->mt6 shape:sh dataType:MPSDataTypeFloat32];
        MPSGraphTensorData *td_2i1 = [[MPSGraphTensorData alloc] initWithMTLBuffer:s->mt7 shape:sh dataType:MPSDataTypeFloat32];
        gvs_args_build(&s->mps_b0, @[td_rs0,td_1r0,td_1i0,td_2r0,td_2i0], @[td_up,td_ge,td_rs1,td_1r1,td_1i1,td_2r1,td_2i1], &s->mps_a0);
        gvs_args_build(&s->mps_b0, @[td_rs1,td_1r1,td_1i1,td_2r1,td_2i1], @[td_up,td_ge,td_rs0,td_1r0,td_1i0,td_2r0,td_2i0], &s->mps_a1);
        return 1;
    }
    return 0;
}

static bm_status gvs_gia_base_mps(gvs_state *s, gvs_cand cand)
{
    uint32_t nx = s->d0, ny = s->d1, nt = s->d2;
    size_t n = (size_t)nx * ny;
    memset(s->b2.contents, 0, n*4u);
    memset(s->mt0.contents, 0, n*4u); memset(s->mt1.contents, 0, n*4u);
    memset(s->mt2.contents, 0, n*4u); memset(s->mt3.contents, 0, n*4u);
    MPSCommandBuffer *mcb = [MPSCommandBuffer commandBufferFromCommandQueue:g_gvs_q];
    for (uint32_t step = 0u; step < nt; step++) {
        gvs_encode_mps_step(mcb, &s->mps_b0, (step & 1u) == 0u ? &s->mps_a0 : &s->mps_a1, cand);
    }
    bm_status st = gvs_wait_mps_cb(mcb);
    if (st == BM_OK && (nt & 1u) != 0u) memcpy(s->b2.contents, s->mt8.contents, n*4u);
    return st;
}

// ---------------------------------------------------------------------------
// Dispatchers, Verification, --corrupt Injection, and Prepare
// ---------------------------------------------------------------------------

static bm_status gvs_run_ours_once(gvs_state *s)
{
    bm_geodyn_buf z = gvs_null();
    switch (s->kind) {
    case GVS_STOKES:
        return bm_gpu_geodyn_stokes_f32(s->ctx, gvs_buf(s->in0), gvs_buf(s->in1), gvs_buf(s->in2),
                                        z, z, gvs_buf(s->o0), gvs_buf(s->o1), z, gvs_buf(s->o2),
                                        z, z, &s->st_p, NULL);
    case GVS_OKADA:
        return bm_gpu_geodyn_okada_f32(s->ctx, gvs_buf(s->in0), gvs_buf(s->in1),
                                       gvs_buf(s->o0), z, gvs_buf(s->o1), gvs_buf(s->o2),
                                       &s->ok_p, NULL);
    case GVS_FLEXURE:
        return bm_gpu_geodyn_flexure_f32(s->ctx, gvs_buf(s->in0), gvs_buf(s->in1),
                                         gvs_buf(s->o0), z, z, z, &s->fl_p, NULL);
    case GVS_SUBDUCTION:
        return bm_gpu_geodyn_subduction_f32(s->ctx, gvs_buf(s->in0), gvs_buf(s->in1), z, z,
                                            gvs_buf(s->o0), z, z, z, z, z, &s->sb_p, NULL);
    case GVS_VISCOELASTIC:
        return bm_gpu_geodyn_viscoelastic_f32(s->ctx, gvs_buf(s->in0), z,
                                              gvs_buf(s->o0), gvs_buf(s->o1), z, z,
                                              &s->vs_p, NULL);
    case GVS_GIA:
        return bm_gpu_geodyn_gia_f32(s->ctx, gvs_buf(s->in0), z, gvs_buf(s->in1),
                                     gvs_buf(s->o0), gvs_buf(s->o1), gvs_buf(s->o2),
                                     z, z, z, &s->gi_p, NULL);
    }
    return BM_ERR_ARG;
}

static bm_status gvs_run_base_once(gvs_state *s, gvs_cand c)
{
    int is_mps = (c == GC_MPSG_EXL1 || c == GC_MPSG_EXL0 || c == GC_MPSG_L1 || c == GC_MPSG_L0);
    switch (s->kind) {
    case GVS_STOKES:
        return is_mps ? gvs_stokes_base_mps(s, c) : gvs_stokes_base_cpu(s, c == GC_VDSP_10C);
    case GVS_OKADA:
        return is_mps ? gvs_okada_base_mps(s, c) : gvs_okada_base_cpu(s, c == GC_VFORCE_10C);
    case GVS_FLEXURE:
        return is_mps ? gvs_flexure_base_mps(s, c) : gvs_flexure_base_cpu(s, c == GC_VDSP_10C);
    case GVS_SUBDUCTION:
        return is_mps ? gvs_subduction_base_mps(s, c) : gvs_subduction_base_cpu(s, c == GC_VDSP_10C);
    case GVS_VISCOELASTIC:
        return gvs_viscoelastic_base_cpu(s, c == GC_VFORCE_10C);
    case GVS_GIA:
        return is_mps ? gvs_gia_base_mps(s, c) : gvs_gia_base_cpu(s, c == GC_VDSP_10C);
    }
    return BM_ERR_ARG;
}

static int gvs_verify_side(const gvs_state *s, int side, char *note,
                           size_t nsz)
{
    const float *a0 = (const float *)(side == VS_OURS ? s->o0.contents : s->b0.contents);
    const float *a1 = (side == VS_OURS ? s->o1 : s->b1) ? (const float *)(side == VS_OURS ? s->o1.contents : s->b1.contents) : NULL;
    const float *a2 = (side == VS_OURS ? s->o2 : s->b2) ? (const float *)(side == VS_OURS ? s->o2.contents : s->b2.contents) : NULL;
    double err = 0.0, tol = 2.0e-3;
    switch (s->kind) {
    case GVS_STOKES: {
        size_t nu = (size_t)(s->d0 + 1u) * s->d1, nv = (size_t)s->d0 * (s->d1 + 1u), n = (size_t)s->d0 * s->d1;
        double e0 = gvs_rel_l2(a0, s->ref0, nu), e1 = gvs_rel_l2(a1, s->ref1, nv), e2 = gvs_rel_l2(a2, s->ref2, n);
        err = fmax(fmax(e0, e1), e2);
        tol = 5.0e-3;
        break;
    }
    case GVS_OKADA: {
        size_t no = s->d0;
        double e0 = gvs_rel_l2(a0, s->ref0, no * 3u), e1 = gvs_rel_l2(a1, s->ref1, no * 6u), e2 = gvs_rel_l2(a2, s->ref2, no);
        err = fmax(fmax(e0, e1), e2);
        tol = 2.0e-3;
        break;
    }
    case GVS_FLEXURE:
        err = gvs_rel_l2(a0, s->ref0, (size_t)s->d0 * s->d1);
        tol = 1.0e-2;
        break;
    case GVS_SUBDUCTION:
        err = gvs_rel_l2(a0, s->ref0, (size_t)s->d0 * s->d1);
        tol = 1.0e-3;
        break;
    case GVS_VISCOELASTIC: {
        size_t bt = (size_t)s->d0 * s->d1;
        err = fmax(gvs_rel_l2(a0, s->ref0, bt), gvs_rel_l2(a1, s->ref1, bt));
        tol = 1.0e-3;
        break;
    }
    case GVS_GIA: {
        size_t n = (size_t)s->d0 * s->d1;
        err = fmax(fmax(gvs_rel_l2(a0, s->ref0, n), gvs_rel_l2(a1, s->ref1, n)), gvs_rel_l2(a2, s->ref2, n));
        tol = 2.0e-3;
        break;
    }
    }
    int pass = isfinite(err) && err < tol;
    snprintf(note, nsz, "rel_l2=%.2e (tol %.0e)", err, tol);
    return pass;
}

static void gvs_corrupt_side(gvs_state *s, int side)
{
    id<MTLBuffer> dst = (side == VS_OURS) ? s->o0 : s->b0;
    if (dst != nil && dst.length >= 4u) {
        ((float *)dst.contents)[0] = NAN;
    }
}

static bm_status gvs_sample(void *vstate, int side, uint32_t calls,
                            uint64_t *ns_out)
{
    gvs_state *s = (gvs_state *)vstate;
    @autoreleasepool {
        uint64_t t0 = bm_cpu_now_ns();
        for (uint32_t c = 0u; c < calls; c++) {
            bm_status st = (side == VS_OURS) ? gvs_run_ours_once(s)
                                             : gvs_run_base_once(s, s->best_cand);
            if (st != BM_OK) return st;
        }
        *ns_out = bm_cpu_now_ns() - t0;
        return BM_OK;
    }
}

bm_status vs_geodyn_prepare(const vs_request *request, vs_pair *pair,
                            char *message, size_t message_size)
{
    if (request == NULL || pair == NULL || request->name == NULL) {
        return BM_ERR_ARG;
    }
    gvs_kind kind;
    int need_dims = 3;
    bm_geodyn_mode gmode = BM_GEODYN_GPU;
    if (strcmp(request->name, "gpu.geodyn.stokes.f32") == 0) {
        kind = GVS_STOKES; need_dims = 3; gmode = BM_GEODYN_GPU;
    } else if (strcmp(request->name, "geodyn.hetero.okada.f32") == 0) {
        kind = GVS_OKADA; need_dims = 2; gmode = BM_GEODYN_HETERO;
    } else if (strcmp(request->name, "gpu.geodyn.flexure.f32") == 0) {
        kind = GVS_FLEXURE; need_dims = 3; gmode = BM_GEODYN_GPU;
    } else if (strcmp(request->name, "gpu.geodyn.subduction.f32") == 0) {
        kind = GVS_SUBDUCTION; need_dims = 3; gmode = BM_GEODYN_GPU;
    } else if (strcmp(request->name, "geodyn.hetero.viscoelastic.f32") == 0) {
        kind = GVS_VISCOELASTIC; need_dims = 2; gmode = BM_GEODYN_HETERO;
    } else if (strcmp(request->name, "gpu.geodyn.gia.f32") == 0) {
        kind = GVS_GIA; need_dims = 3; gmode = BM_GEODYN_GPU;
    } else {
        snprintf(message, message_size, "unknown geodyn case: %s", request->name);
        return BM_ERR_ARG;
    }

    if (request->dim_count != need_dims) {
        snprintf(message, message_size, "%s wants %d dimensions, got %d",
                 request->name, need_dims, request->dim_count);
        return BM_ERR_ARG;
    }
    uint32_t dims[3] = {0u, 0u, 0u};
    for (int d = 0; d < need_dims; d++) {
        if (request->dims[d] == 0ull ||
            request->dims[d] > (uint64_t)(UINT32_MAX - 1u)) {
            snprintf(message, message_size, "%s dim %d out of range",
                     request->name, d);
            return BM_ERR_ARG;
        }
        dims[d] = (uint32_t)request->dims[d];
    }

    @autoreleasepool {
        bm_status st = gvs_open_metal(message, message_size);
        if (st != BM_OK) return st;

        gvs_state *s = (gvs_state *)calloc(1u, sizeof *s);
        if (s == NULL) {
            snprintf(message, message_size, "out of memory");
            return BM_ERR_MEMORY;
        }
        s->kind = kind;
        s->d0 = dims[0]; s->d1 = dims[1]; s->d2 = dims[2];

        st = bm_gpu_geodyn_create((__bridge void *)g_gvs_dev,
                                  (__bridge void *)g_gvs_q, gmode, &s->ctx,
                                  message, message_size);
        if (st != BM_OK) { gvs_release(s); return st; }

        gvs_cand cands[GVS_MAX_CANDS];
        int n_cands = 0;
        double bytes = 0.0, flops = 0.0;

        if (kind == GVS_STOKES) {
            uint32_t nx = s->d0, ny = s->d1, nit = s->d2;
            uint64_t n = (uint64_t)nx * ny;
            if (nx < BM_GEODYN_STOKES_MIN_DIM || nx > BM_GEODYN_STOKES_MAX_DIM ||
                ny < BM_GEODYN_STOKES_MIN_DIM || ny > BM_GEODYN_STOKES_MAX_DIM ||
                n > BM_GEODYN_STOKES_MAX_CELLS || nit > BM_GEODYN_STOKES_MAX_ITERS) {
                snprintf(message, message_size, "stokes dims out of bounds");
                gvs_release(s); return BM_ERR_ARG;
            }
            if (n * 4ull * 64ull > GVS_MAX_RAM_BYTES) {
                snprintf(message, message_size, "stokes exceeds 6 GiB cap");
                gvs_release(s); return BM_ERR_MEMORY;
            }
            s->st_p = bm_geodyn_stokes_params_default(nx, ny, 1u, nit);
            size_t nu = (size_t)(nx + 1u) * ny, nv = (size_t)nx * (ny + 1u);
            s->in0 = gvs_alloc_shared((size_t)n * 4u);
            s->in1 = gvs_alloc_shared((size_t)n * 4u);
            s->in2 = gvs_alloc_shared((size_t)n * 4u);
            s->o0 = gvs_alloc_shared(nu * 4u); s->o1 = gvs_alloc_shared(nv * 4u); s->o2 = gvs_alloc_shared((size_t)n * 4u);
            s->b0 = gvs_alloc_shared(nu * 4u); s->b1 = gvs_alloc_shared(nv * 4u); s->b2 = gvs_alloc_shared((size_t)n * 4u);
            s->ref0 = (float *)malloc(nu * 4u); s->ref1 = (float *)malloc(nv * 4u); s->ref2 = (float *)malloc((size_t)n * 4u);
            if (!s->in0||!s->in1||!s->in2||!s->o0||!s->o1||!s->o2||!s->b0||!s->b1||!s->b2||!s->ref0||!s->ref1||!s->ref2) {
                snprintf(message, message_size, "out of memory allocating stokes buffers");
                gvs_release(s); return BM_ERR_MEMORY;
            }
            gvs_gen_stokes(nx, ny, (float *)s->in0.contents, (float *)s->in1.contents, (float *)s->in2.contents);

            // Build CPU MG hierarchy once (zero-malloc timed loop!)
            uint32_t lnx = nx, lny = ny; float lhx = 1.0f / (float)nx, lhy = 1.0f / (float)ny;
            while (s->st_nlv < 16u) {
                gvs_stokes_lv *l = &s->st_lvs[s->st_nlv];
                l->nx = lnx; l->ny = lny; l->hx = lhx; l->hy = lhy;
                size_t cn=(size_t)lnx*lny, un=(size_t)(lnx+1u)*lny, vn=(size_t)lnx*(lny+1u), en=(size_t)(lnx+1u)*(lny+1u);
                l->ev=(float*)calloc(en,4u); l->uxt=(float*)calloc(un,4u); l->uyt=(float*)calloc(vn,4u);
                l->fx=(float*)calloc(un,4u); l->fy=(float*)calloc(vn,4u); l->fp=(float*)calloc(cn,4u);
                l->du=(float*)calloc(un,4u); l->dv=(float*)calloc(vn,4u); l->inv_s=(float*)calloc(cn,4u);
                if (s->st_nlv == 0u) {
                    l->eta = (float *)s->in0.contents;
                    l->ux = (float *)s->b0.contents; l->uy = (float *)s->b1.contents; l->p = (float *)s->b2.contents;
                } else {
                    l->eta=(float*)calloc(cn,4u); l->ux=(float*)calloc(un,4u); l->uy=(float*)calloc(vn,4u); l->p=(float*)calloc(cn,4u);
                }
                if (!l->ev||!l->uxt||!l->uyt||!l->fx||!l->fy||!l->fp||!l->du||!l->dv||!l->inv_s||!l->eta||!l->ux||!l->uy||!l->p) {
                    s->st_nlv++; snprintf(message, message_size, "out of memory allocating stokes mg");
                    gvs_release(s); return BM_ERR_MEMORY;
                }
                if (s->st_nlv == 0u) {
                    const float *fxc = (const float *)s->in1.contents, *fyc = (const float *)s->in2.contents;
                    for (uint32_t j=0; j<ny; j++) for (uint32_t i=1; i<nx; i++) l->fx[(size_t)j*(nx+1u)+i]=0.5f*(fxc[(size_t)j*nx+i-1u]+fxc[(size_t)j*nx+i]);
                    for (uint32_t j=1; j<ny; j++) for (uint32_t i=0; i<nx; i++) l->fy[(size_t)j*nx+i]=0.5f*(fyc[(size_t)(j-1u)*nx+i]+fyc[(size_t)j*nx+i]);
                } else {
                    gvs_stokes_lv *p = &s->st_lvs[s->st_nlv - 1u];
                    for (uint32_t cj=0; cj<lny; cj++) for (uint32_t ci=0; ci<lnx; ci++) {
                        float e00=p->eta[(size_t)(2*cj)*p->nx+2*ci], e10=p->eta[(size_t)(2*cj)*p->nx+2*ci+1];
                        float e01=p->eta[(size_t)(2*cj+1)*p->nx+2*ci], e11=p->eta[(size_t)(2*cj+1)*p->nx+2*ci+1];
                        l->eta[(size_t)cj*lnx+ci] = expf(0.25f*(logf(e00)+logf(e10)+logf(e01)+logf(e11)));
                    }
                }
                gvs_stokes_precomp_lv(l);
                s->st_nlv++;
                if (lnx < 8u || lny < 8u || (lnx & 1u) != 0u || (lny & 1u) != 0u) break;
                lnx >>= 1u; lny >>= 1u; lhx *= 2.0f; lhy *= 2.0f;
            }
            gvs_stokes_base_cpu(s, 0);
            memcpy(s->ref0, s->b0.contents, nu * 4u);
            memcpy(s->ref1, s->b1.contents, nv * 4u);
            memcpy(s->ref2, s->b2.contents, (size_t)n * 4u);
            if (gvs_build_mps_stokes(s)) {
                s->has_mps = 1;
                cands[n_cands++] = GC_MPSG_EXL1; cands[n_cands++] = GC_MPSG_EXL0;
                cands[n_cands++] = GC_MPSG_L1;   cands[n_cands++] = GC_MPSG_L0;
            }
            cands[n_cands++] = GC_VDSP_10C; cands[n_cands++] = GC_GCD_10C;
            bytes = (double)(n * 4ull * 10ull * 8ull * (uint64_t)nit);
            flops = 420.0 * (double)n * (double)nit;
        } else if (kind == GVS_OKADA) {
            uint32_t no = s->d0, nf = s->d1;
            if (no > BM_GEODYN_OKADA_MAX_OBS || nf > BM_GEODYN_OKADA_MAX_FAULTS) {
                snprintf(message, message_size, "okada dims out of bounds");
                gvs_release(s); return BM_ERR_ARG;
            }
            uint64_t bo = (uint64_t)no * 4ull;
            if (bo * 40ull > GVS_MAX_RAM_BYTES) {
                snprintf(message, message_size, "okada exceeds 6 GiB cap");
                gvs_release(s); return BM_ERR_MEMORY;
            }
            s->ok_p = bm_geodyn_okada_params_default(no, nf);
            s->ok_p.friction_mu = 0.4f;
            s->in0 = gvs_alloc_shared((size_t)no * 3u * 4u);
            s->in1 = gvs_alloc_shared((size_t)nf * 12u * 4u);
            s->o0 = gvs_alloc_shared((size_t)no * 3u * 4u); s->o1 = gvs_alloc_shared((size_t)no * 6u * 4u); s->o2 = gvs_alloc_shared((size_t)no * 4u);
            s->b0 = gvs_alloc_shared((size_t)no * 3u * 4u); s->b1 = gvs_alloc_shared((size_t)no * 6u * 4u); s->b2 = gvs_alloc_shared((size_t)no * 4u);
            s->ref0 = (float *)malloc((size_t)no * 3u * 4u); s->ref1 = (float *)malloc((size_t)no * 6u * 4u); s->ref2 = (float *)malloc((size_t)no * 4u);
            if (!s->in0||!s->in1||!s->o0||!s->o1||!s->o2||!s->b0||!s->b1||!s->b2||!s->ref0||!s->ref1||!s->ref2) {
                snprintf(message, message_size, "out of memory allocating okada buffers");
                gvs_release(s); return BM_ERR_MEMORY;
            }
            gvs_gen_okada(no, nf, (float *)s->in0.contents, (float *)s->in1.contents);
            gvs_okada_base_cpu(s, 0);
            memcpy(s->ref0, s->b0.contents, (size_t)no * 3u * 4u);
            memcpy(s->ref1, s->b1.contents, (size_t)no * 6u * 4u);
            memcpy(s->ref2, s->b2.contents, (size_t)no * 4u);
            if (gvs_build_mps_okada(s)) {
                s->has_mps = 1;
                cands[n_cands++] = GC_MPSG_EXL1; cands[n_cands++] = GC_MPSG_EXL0;
                cands[n_cands++] = GC_MPSG_L1;   cands[n_cands++] = GC_MPSG_L0;
            }
            cands[n_cands++] = GC_VFORCE_10C; cands[n_cands++] = GC_GCD_10C;
            bytes = (double)((uint64_t)no * 13ull * 4ull + (uint64_t)nf * 48ull);
            flops = 1200.0 * (double)no * (double)nf;
        } else if (kind == GVS_FLEXURE) {
            uint32_t nx = s->d0, ny = s->d1, nit = s->d2;
            uint64_t n = (uint64_t)nx * ny;
            if (nx < BM_GEODYN_FLEX_MIN_DIM || nx > BM_GEODYN_FLEX_MAX_DIM ||
                ny < BM_GEODYN_FLEX_MIN_DIM || ny > BM_GEODYN_FLEX_MAX_DIM ||
                n > BM_GEODYN_FLEX_MAX_CELLS || nit > BM_GEODYN_FLEX_MAX_ITERS) {
                snprintf(message, message_size, "flexure dims out of bounds");
                gvs_release(s); return BM_ERR_ARG;
            }
            if (n * 4ull * 24ull > GVS_MAX_RAM_BYTES) {
                snprintf(message, message_size, "flexure exceeds 6 GiB cap");
                gvs_release(s); return BM_ERR_MEMORY;
            }
            s->fl_p = bm_geodyn_flexure_params_default(nx, ny, nit, 5000.0f, 5000.0f);
            s->fl_p.flags = BM_GEODYN_FLEX_FLAG_FIXED_ITERS;
            s->in0 = gvs_alloc_shared((size_t)n * 4u); s->in1 = gvs_alloc_shared((size_t)n * 4u);
            s->o0 = gvs_alloc_shared((size_t)n * 4u); s->b0 = gvs_alloc_shared((size_t)n * 4u);
            s->ref0 = (float *)malloc((size_t)n * 4u);
            s->ws_base = malloc((size_t)n * 6u * 4u);
            if (!s->in0||!s->in1||!s->o0||!s->b0||!s->ref0||!s->ws_base) {
                snprintf(message, message_size, "out of memory allocating flexure buffers");
                gvs_release(s); return BM_ERR_MEMORY;
            }
            gvs_gen_flexure(nx, ny, (float *)s->in0.contents, (float *)s->in1.contents);
            gvs_flexure_base_cpu(s, 0);
            memcpy(s->ref0, s->b0.contents, (size_t)n * 4u);
            if (gvs_build_mps_flexure(s)) {
                s->has_mps = 1;
                cands[n_cands++] = GC_MPSG_EXL1; cands[n_cands++] = GC_MPSG_EXL0;
                cands[n_cands++] = GC_MPSG_L1;   cands[n_cands++] = GC_MPSG_L0;
            }
            cands[n_cands++] = GC_VDSP_10C; cands[n_cands++] = GC_GCD_10C;
            bytes = (double)(n * 4ull * 10ull * (uint64_t)nit);
            flops = 40.0 * (double)n * (double)nit;
        } else if (kind == GVS_SUBDUCTION) {
            uint32_t nx = s->d0, ny = s->d1, nst = s->d2;
            uint64_t n = (uint64_t)nx * ny;
            if (nx < BM_GEODYN_SUB_MIN_DIM || nx > BM_GEODYN_SUB_MAX_DIM ||
                ny < BM_GEODYN_SUB_MIN_DIM || ny > BM_GEODYN_SUB_MAX_DIM ||
                n > BM_GEODYN_SUB_MAX_CELLS || nst > BM_GEODYN_SUB_MAX_STEPS) {
                snprintf(message, message_size, "subduction dims out of bounds");
                gvs_release(s); return BM_ERR_ARG;
            }
            if (n * 4ull * 16ull > GVS_MAX_RAM_BYTES) {
                snprintf(message, message_size, "subduction exceeds 6 GiB cap");
                gvs_release(s); return BM_ERR_MEMORY;
            }
            s->sb_p = bm_geodyn_subduction_params_default(nx, ny, nst, 3000.0f, 3000.0f, 2.0e12f);
            s->sb_p.v_slab = 1.5e-9f; s->sb_p.h_override = 24000.0f; s->sb_p.shear_tau = 2.0e7f;
            s->in0 = gvs_alloc_shared((size_t)n * 4u); s->in1 = gvs_alloc_shared((size_t)n * 4u);
            s->o0 = gvs_alloc_shared((size_t)n * 4u); s->b0 = gvs_alloc_shared((size_t)n * 4u);
            s->ref0 = (float *)malloc((size_t)n * 4u);
            s->ws_base = malloc((size_t)n * 7u * 4u);
            if (!s->in0||!s->in1||!s->o0||!s->b0||!s->ref0||!s->ws_base) {
                snprintf(message, message_size, "out of memory allocating subduction buffers");
                gvs_release(s); return BM_ERR_MEMORY;
            }
            gvs_gen_subduction(nx, ny, (float *)s->in0.contents, (float *)s->in1.contents);
            gvs_subduction_base_cpu(s, 0);
            memcpy(s->ref0, s->b0.contents, (size_t)n * 4u);
            if (gvs_build_mps_subduction(s)) {
                s->has_mps = 1;
                cands[n_cands++] = GC_MPSG_EXL1; cands[n_cands++] = GC_MPSG_EXL0;
                cands[n_cands++] = GC_MPSG_L1;   cands[n_cands++] = GC_MPSG_L0;
            }
            cands[n_cands++] = GC_VDSP_10C; cands[n_cands++] = GC_GCD_10C;
            bytes = (double)(n * 4ull * 10ull * (uint64_t)nst);
            flops = 55.0 * (double)n * (double)nst;
        } else if (kind == GVS_VISCOELASTIC) {
            uint32_t B = s->d0, Nt = s->d1;
            if (B > BM_GEODYN_VISCO_MAX_BATCH || Nt > BM_GEODYN_VISCO_MAX_STEPS) {
                snprintf(message, message_size, "viscoelastic dims out of bounds");
                gvs_release(s); return BM_ERR_ARG;
            }
            uint64_t bt = (uint64_t)B * Nt * 4ull;
            if (bt * 6ull + (uint64_t)B * 64ull > GVS_MAX_RAM_BYTES) {
                snprintf(message, message_size, "viscoelastic exceeds 6 GiB cap");
                gvs_release(s); return BM_ERR_MEMORY;
            }
            s->vs_p = bm_geodyn_viscoelastic_params_default(B, Nt, 1.0e5f);
            s->in0 = gvs_alloc_shared((size_t)B * 16u * 4u);
            s->o0 = gvs_alloc_shared((size_t)bt); s->o1 = gvs_alloc_shared((size_t)bt);
            s->b0 = gvs_alloc_shared((size_t)bt); s->b1 = gvs_alloc_shared((size_t)bt);
            s->ref0 = (float *)malloc((size_t)bt); s->ref1 = (float *)malloc((size_t)bt);
            if (!s->in0||!s->o0||!s->o1||!s->b0||!s->b1||!s->ref0||!s->ref1) {
                snprintf(message, message_size, "out of memory allocating viscoelastic buffers");
                gvs_release(s); return BM_ERR_MEMORY;
            }
            gvs_gen_viscoelastic(B, (float *)s->in0.contents);
            gvs_viscoelastic_base_cpu(s, 0);
            memcpy(s->ref0, s->b0.contents, (size_t)bt);
            memcpy(s->ref1, s->b1.contents, (size_t)bt);
            cands[n_cands++] = GC_VFORCE_10C; cands[n_cands++] = GC_GCD_10C;
            bytes = (double)(bt * 2ull + (uint64_t)B * 64ull);
            flops = 24.0 * (double)B * (double)Nt;
        } else {
            // GVS_GIA
            uint32_t nx = s->d0, ny = s->d1, nt = s->d2;
            uint64_t n = (uint64_t)nx * ny;
            if (nx < BM_GEODYN_GIA_MIN_DIM || nx > BM_GEODYN_GIA_MAX_DIM ||
                ny < BM_GEODYN_GIA_MIN_DIM || ny > BM_GEODYN_GIA_MAX_DIM ||
                (nx & (nx - 1u)) != 0u || (ny & (ny - 1u)) != 0u ||
                n > BM_GEODYN_GIA_MAX_CELLS || nt > BM_GEODYN_GIA_MAX_STEPS) {
                snprintf(message, message_size, "gia dims out of bounds or not power of 2");
                gvs_release(s); return BM_ERR_ARG;
            }
            if (n * 4ull * 36ull > GVS_MAX_RAM_BYTES) {
                snprintf(message, message_size, "gia exceeds 6 GiB cap");
                gvs_release(s); return BM_ERR_MEMORY;
            }
            s->gi_p = bm_geodyn_gia_params_default(nx, ny, nt, 4.0e6f, 4.0e6f, 3.15576e10f);
            s->gi_p.n_sle_iters = 2u; s->gi_p.eta_2 = 5.0e21f; s->gi_p.mode_w1 = 0.6f; s->gi_p.h_elastic = 0.05f;
            s->in0 = gvs_alloc_shared((size_t)n * 4u); s->in1 = gvs_alloc_shared((size_t)n * 4u);
            s->o0 = gvs_alloc_shared((size_t)n * 4u); s->o1 = gvs_alloc_shared((size_t)n * 4u); s->o2 = gvs_alloc_shared((size_t)n * 4u);
            s->b0 = gvs_alloc_shared((size_t)n * 4u); s->b1 = gvs_alloc_shared((size_t)n * 4u); s->b2 = gvs_alloc_shared((size_t)n * 4u);
            s->ref0 = (float *)malloc((size_t)n * 4u); s->ref1 = (float *)malloc((size_t)n * 4u); s->ref2 = (float *)malloc((size_t)n * 4u);
            s->gia_spec_tbl = (float *)calloc((size_t)n * 8u, 4u);
            s->gia_ws_re = (float *)malloc((size_t)n * 4u); s->gia_ws_im = (float *)malloc((size_t)n * 4u);
            s->gia_m1r = (float *)malloc((size_t)n * 4u); s->gia_m1i = (float *)malloc((size_t)n * 4u);
            s->gia_m2r = (float *)malloc((size_t)n * 4u); s->gia_m2i = (float *)malloc((size_t)n * 4u);
            uint32_t lx = 0u, ly = 0u;
            while ((1u << lx) < nx) lx++; while ((1u << ly) < ny) ly++;
            s->gia_logx = lx; s->gia_logy = ly;
            s->gia_fft_setup = vDSP_create_fftsetup(lx > ly ? lx : ly, kFFTRadix2);
            if (!s->in0||!s->in1||!s->o0||!s->o1||!s->o2||!s->b0||!s->b1||!s->b2||
                !s->ref0||!s->ref1||!s->ref2||!s->gia_spec_tbl||!s->gia_ws_re||!s->gia_ws_im||
                !s->gia_m1r||!s->gia_m1i||!s->gia_m2r||!s->gia_m2i||!s->gia_fft_setup) {
                snprintf(message, message_size, "out of memory allocating gia buffers");
                gvs_release(s); return BM_ERR_MEMORY;
            }
            gvs_gen_gia(nx, ny, (float *)s->in0.contents, (float *)s->in1.contents);
            const float *oc = (const float *)s->in1.contents;
            s->gia_ocean_sum = 0.0;
            for (size_t i = 0u; i < n; i++) s->gia_ocean_sum += (double)oc[i];
            float dkx = GVS_TWO_PI_F / s->gi_p.lx, dky = GVS_TWO_PI_F / s->gi_p.ly;
            float rmg = 3300.0f * 9.81f, gc = (GVS_TWO_PI_F * 6.67430e-11f) / 9.81f;
            for (uint32_t j = 0u; j < ny; j++) {
                int kyi = j <= ny/2u ? (int)j : (int)j - (int)ny; float ky = (float)kyi * dky;
                for (uint32_t i = 0u; i < nx; i++) {
                    if (i == 0u && j == 0u) continue;
                    int kxi = i <= nx/2u ? (int)i : (int)i - (int)nx; float kx = (float)kxi * dkx;
                    float k2 = kx*kx + ky*ky, km = sqrtf(k2), deff = rmg + s->gi_p.rigidity_d*(k2*k2), gd = 9.81f/deff;
                    float x1 = s->gi_p.dt / ((2.0f * 1.0e21f * km) / deff);
                    float x2 = s->gi_p.dt / ((2.0f * 5.0e21f * km) / deff);
                    float *tb = s->gia_spec_tbl + ((size_t)j * nx + i) * 8u;
                    tb[0]=gd; tb[1]=x1>80?0:expf(-x1); tb[2]=-0.6f*gd*gvs_one_minus_exp_neg(x1);
                    tb[3]=x2>80?0:expf(-x2); tb[4]=-0.4f*gd*gvs_one_minus_exp_neg(x2);
                    tb[5]=-0.05f*gd; tb[6]=gc/km; tb[7]=km;
                }
            }
            gvs_gia_base_cpu(s, 1);
            memcpy(s->ref0, s->b0.contents, (size_t)n * 4u);
            memcpy(s->ref1, s->b1.contents, (size_t)n * 4u);
            memcpy(s->ref2, s->b2.contents, (size_t)n * 4u);
            if (gvs_build_mps_gia(s)) {
                s->has_mps = 1;
                cands[n_cands++] = GC_MPSG_EXL1; cands[n_cands++] = GC_MPSG_EXL0;
                cands[n_cands++] = GC_MPSG_L1;   cands[n_cands++] = GC_MPSG_L0;
            }
            cands[n_cands++] = GC_VDSP_10C; cands[n_cands++] = GC_GCD_10C;
            bytes = (double)(n * 4ull * 16ull * (uint64_t)nt * 2ull);
            flops = 20.0 * (double)n * (double)(lx + ly) * (double)nt * 2.0;
        }

        // Run ours once, apply --corrupt ours if requested, verify against standalone ref
        st = gvs_run_ours_once(s);
        if (st != BM_OK) {
            snprintf(message, message_size, "ours failed: %s", bm_status_str(st));
            gvs_release(s); return st;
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
            int cpass = (cs == BM_OK) && gvs_verify_side(s, VS_BASE, cnote, sizeof cnote);
            if (!cpass) snprintf(last_fail, sizeof last_fail, "%s:%s", gvs_cand_name(c), cnote);
            double med = INFINITY;
            if (cpass) {
                uint64_t w0 = bm_cpu_now_ns();
                while (bm_cpu_now_ns() - w0 < GVS_TRIAL_WARM_NS) {
                    if (gvs_run_base_once(s, c) != BM_OK) { cpass = 0; break; }
                    if (bm_cpu_now_ns() - w0 > 50000000ull) break;
                }
            }
            if (cpass) {
                double ts[GVS_TRIAL_SAMPLES];
                for (int r = 0; r < GVS_TRIAL_SAMPLES; r++) {
                    uint64_t t0 = bm_cpu_now_ns();
                    cs = gvs_run_base_once(s, c);
                    uint64_t t1 = bm_cpu_now_ns();
                    if (cs != BM_OK) { cpass = 0; break; }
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
            gvs_release(s); return BM_ERR_MISMATCH;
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

        // Settle HETERO EMA calibration (<= 4 calls so --cold stays honest)
        for (int w = 0; w < 4; w++) (void)gvs_run_ours_once(s);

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
