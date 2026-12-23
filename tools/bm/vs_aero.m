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

#include <baremetal/aero.h>
#include <baremetal/status.h>
#include <baremetal/timing.h>

#define AVS_CPU_THREADS 10u
#define AVS_TRIAL_SAMPLES 3
#define AVS_TRIAL_WARM_NS 15000000ull
#define AVS_SPIN_TIMEOUT_NS 60000000000ull
#define AVS_MAX_CANDS 8
#define AVS_MAX_RAM_BYTES (6ull << 30)
#define AVS_PI 3.14159265358979323846
#define AVS_PI_F 3.14159265358979323846f
#define AVS_HALF_PI_F 1.57079632679489661923f
#define AVS_INV_2PI_F 0.15915494309189533577f
#define AVS_INV_4PI_F 0.07957747154594766788f

typedef enum avs_kind {
    AVS_VLM = 0,
    AVS_PANEL2D = 1,
    AVS_BL = 2,
    AVS_LL = 3,
    AVS_BEMT = 4,
    AVS_FLUTTER = 5,
} avs_kind;

typedef enum avs_cand {
    AC_GCD_10C = 0,
    AC_ACC_10C = 1,
    AC_VFORCE_10C = 2,
    AC_MPSG_EXL1 = 3,
    AC_MPSG_EXL0 = 4,
    AC_MPSG_L1 = 5,
    AC_MPSG_L0 = 6,
} avs_cand;

static id<MTLDevice> g_avs_dev;
static id<MTLCommandQueue> g_avs_q;
static id<MTLSharedEvent> g_avs_ev;
static uint64_t g_avs_sig;

static bm_status avs_open_metal(char *message, size_t message_size)
{
    if (g_avs_dev != nil) return BM_OK;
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
    g_avs_dev = dev;
    g_avs_q = q;
    g_avs_ev = ev;
    return BM_OK;
}

static const char *avs_cand_name(avs_cand c)
{
    switch (c) {
    case AC_GCD_10C: return "gcd.10c";
    case AC_ACC_10C: return "acc.10c";
    case AC_VFORCE_10C: return "vforce.10c";
    case AC_MPSG_EXL1: return "mpsg.exl1";
    case AC_MPSG_EXL0: return "mpsg.exl0";
    case AC_MPSG_L1: return "mpsg.l1.ev";
    case AC_MPSG_L0: return "mpsg.l0.ev";
    }
    return "unknown";
}

static int avs_cmp_double(const void *a, const void *b)
{
    double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}

static double avs_shown_4g(double ns)
{
    char buf[64];
    snprintf(buf, sizeof buf, "%.4g", ns);
    return strtod(buf, NULL);
}

static id<MTLBuffer> avs_alloc_shared(size_t bytes)
{
    size_t sz = bytes > 64u ? bytes : 64u;
    return [g_avs_dev newBufferWithLength:sz
                                  options:MTLResourceStorageModeShared];
}

static inline bm_aero_buf avs_buf(id<MTLBuffer> b)
{
    return (bm_aero_buf){(__bridge void *)b, 0u};
}

static inline bm_aero_buf avs_null(void) { return (bm_aero_buf){NULL, 0u}; }

static float avs_max_rel_diff(const float *a, const float *b, size_t n,
                              float floor_v)
{
    float mx = 0.0f;
    for (size_t i = 0u; i < n; i++) {
        if (!isfinite(a[i]) || !isfinite(b[i])) return INFINITY;
        float den = fmaxf(fmaxf(fabsf(a[i]), fabsf(b[i])), floor_v);
        float d = fabsf(a[i] - b[i]) / den;
        if (d > mx) mx = d;
    }
    return mx;
}

static bm_status avs_wait_mps_cb(MPSCommandBuffer *mcb)
{
    const uint64_t sig = ++g_avs_sig;
    [mcb encodeSignalEvent:g_avs_ev value:sig];
    [mcb commit];
    const uint64_t t0 = bm_cpu_now_ns();
    while (g_avs_ev.signaledValue < sig) {
        if (bm_cpu_now_ns() - t0 > AVS_SPIN_TIMEOUT_NS) {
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

typedef struct avs_mps_bundle {
    MPSGraph *g;
    NSArray<MPSGraphTensor *> *feed_order;
    NSArray<MPSGraphTensor *> *target_order;
    MPSGraphExecutionDescriptor *ed_l1;
    MPSGraphExecutionDescriptor *ed_l0;
    MPSGraphExecutable *ex_l1;
    MPSGraphExecutable *ex_l0;
} avs_mps_bundle;

typedef struct avs_mps_args {
    NSDictionary<MPSGraphTensor *, MPSGraphTensorData *> *feeds;
    NSDictionary<MPSGraphTensor *, MPSGraphTensorData *> *results;
    NSArray<MPSGraphTensorData *> *ex_l1_in;
    NSArray<MPSGraphTensorData *> *ex_l1_out;
    NSArray<MPSGraphTensorData *> *ex_l0_in;
    NSArray<MPSGraphTensorData *> *ex_l0_out;
} avs_mps_args;

static void avs_mps_bundle_clear(avs_mps_bundle *b)
{
    b->g = nil;
    b->feed_order = nil;
    b->target_order = nil;
    b->ed_l1 = nil;
    b->ed_l0 = nil;
    b->ex_l1 = nil;
    b->ex_l0 = nil;
}

static void avs_mps_args_clear(avs_mps_args *a)
{
    a->feeds = nil;
    a->results = nil;
    a->ex_l1_in = nil;
    a->ex_l1_out = nil;
    a->ex_l0_in = nil;
    a->ex_l0_out = nil;
}

static int avs_bundle_compile(avs_mps_bundle *b, MPSGraph *g,
                              NSArray<MPSGraphTensor *> *feeds,
                              NSArray<MPSGraphShapedType *> *feed_types,
                              NSArray<MPSGraphTensor *> *targets)
{
    avs_mps_bundle_clear(b);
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
    MPSGraphDevice *mdev = [MPSGraphDevice deviceWithMTLDevice:g_avs_dev];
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
        avs_mps_bundle_clear(b);
        return 0;
    }
    return 1;
}

static int avs_args_build(const avs_mps_bundle *b,
                          NSArray<MPSGraphTensorData *> *in_data,
                          NSArray<MPSGraphTensorData *> *out_data,
                          avs_mps_args *a)
{
    avs_mps_args_clear(a);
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

static void avs_encode_mps_bundle(MPSCommandBuffer *mcb,
                                  const avs_mps_bundle *b,
                                  const avs_mps_args *a, avs_cand c)
{
    if (c == AC_MPSG_EXL1 && b->ex_l1 != nil) {
        [b->ex_l1 encodeToCommandBuffer:mcb
                            inputsArray:a->ex_l1_in
                           resultsArray:a->ex_l1_out
                    executionDescriptor:nil];
    } else if (c == AC_MPSG_EXL0 && b->ex_l0 != nil) {
        [b->ex_l0 encodeToCommandBuffer:mcb
                            inputsArray:a->ex_l0_in
                           resultsArray:a->ex_l0_out
                    executionDescriptor:nil];
    } else if (c == AC_MPSG_L1) {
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

// ---------------------------------------------------------------------------
// Benchmark State
// ---------------------------------------------------------------------------

typedef struct avs_state {
    avs_kind kind;
    avs_cand best_cand;
    bm_gpu_aero *ctx;
    uint32_t d0, d1;

    bm_aero_vlm_params vlm_p;
    bm_aero_panel2d_params p2d_p;
    bm_aero_bl_params bl_p;
    bm_aero_ll_params ll_p;
    bm_aero_bemt_params bemt_p;
    bm_aero_flutter_params flut_p;

    // Shared input buffers
    id<MTLBuffer> in0, in1, in2, in3, in4, in5, in6, in7;
    // Ours outputs
    id<MTLBuffer> o0, o1, o2, o3;
    // Base outputs
    id<MTLBuffer> b0, b1, b2, b3;
    // CPU reference outputs (allocated with malloc)
    float *ref0, *ref1;
    // Zero-malloc preallocated baseline workspaces
    void *ws_base;
    size_t ws_stride;
    float *aux0, *aux1, *aux2;
    int32_t *ipiv;

    // MPSGraph + MPSMatrix LU resources (VLM & Panel2D)
    int has_mps;
    avs_mps_bundle mps_b;
    avs_mps_args mps_a;
    id<MTLBuffer> mps_A, mps_LU, mps_T, mps_rhs, mps_gam, mps_piv, mps_tgam;
    MPSMatrixDecompositionLU *mps_lu;
    MPSMatrixSolveLU *mps_solve;
    MPSMatrixMultiplication *mps_mm;
    MPSMatrix *mA, *mLU, *mP, *mRhs, *mGam, *mT, *mTGam;
} avs_state;

static void avs_release(void *raw)
{
    avs_state *s = (avs_state *)raw;
    if (s == NULL) return;
    if (s->ctx != NULL) bm_gpu_aero_free(s->ctx);
    free(s->ref0);
    free(s->ref1);
    free(s->ws_base);
    free(s->aux0);
    free(s->aux1);
    free(s->aux2);
    free(s->ipiv);
    avs_mps_bundle_clear(&s->mps_b);
    avs_mps_args_clear(&s->mps_a);
    s->in0 = nil; s->in1 = nil; s->in2 = nil; s->in3 = nil;
    s->in4 = nil; s->in5 = nil; s->in6 = nil; s->in7 = nil;
    s->o0 = nil; s->o1 = nil; s->o2 = nil; s->o3 = nil;
    s->b0 = nil; s->b1 = nil; s->b2 = nil; s->b3 = nil;
    s->mps_A = nil; s->mps_LU = nil; s->mps_T = nil; s->mps_rhs = nil;
    s->mps_gam = nil; s->mps_piv = nil; s->mps_tgam = nil;
    s->mps_lu = nil; s->mps_solve = nil; s->mps_mm = nil;
    s->mA = nil; s->mLU = nil; s->mP = nil; s->mRhs = nil;
    s->mGam = nil; s->mT = nil; s->mTGam = nil;
    free(s);
}

// ---------------------------------------------------------------------------
// Deterministic Physics Fixture Generators
// ---------------------------------------------------------------------------

static void avs_gen_vlm(uint32_t N, uint32_t C, float *v1, float *v2, float *cp,
                        float *nrm, float *area, float *cond, float *sref_out,
                        float *bref_out, float *cref_out)
{
    uint32_t nx = N >= 64u ? 8u : (N >= 16u ? 4u : 1u);
    while (nx > 1u && (N % nx) != 0u) nx--;
    uint32_t ny = N / nx;
    const double span = 12.0, c_root = 1.6;
    double s_tot = 0.0;
    uint32_t idx = 0u;
    for (uint32_t j = 0u; j < ny; j++) {
        double th0 = (AVS_PI * (double)j) / (double)ny;
        double th1 = (AVS_PI * (double)(j + 1u)) / (double)ny;
        double y0 = -0.5 * span * cos(th0);
        double y1 = -0.5 * span * cos(th1);
        double ym = 0.5 * (y0 + y1), dy = y1 - y0;
        double c0 = c_root * sqrt(fmax(1e-4, 1.0 - (2.0 * y0 / span) * (2.0 * y0 / span)));
        double c1 = c_root * sqrt(fmax(1e-4, 1.0 - (2.0 * y1 / span) * (2.0 * y1 / span)));
        double cm = c_root * sqrt(fmax(1e-4, 1.0 - (2.0 * ym / span) * (2.0 * ym / span)));
        double xle0 = 0.25 * fabs(y0) - 0.25 * c0;
        double xle1 = 0.25 * fabs(y1) - 0.25 * c1;
        double xlem = 0.25 * fabs(ym) - 0.25 * cm;
        double z0 = 0.05 * fabs(y0), z1 = 0.05 * fabs(y1), zm = 0.05 * fabs(ym);
        for (uint32_t i = 0u; i < nx; i++) {
            double fb = ((double)i + 0.25) / (double)nx;
            double fc = ((double)i + 0.75) / (double)nx;
            v1[idx * 3u + 0u] = (float)(xle0 + fb * c0);
            v1[idx * 3u + 1u] = (float)y0;
            v1[idx * 3u + 2u] = (float)z0;
            v2[idx * 3u + 0u] = (float)(xle1 + fb * c1);
            v2[idx * 3u + 1u] = (float)y1;
            v2[idx * 3u + 2u] = (float)z1;
            cp[idx * 3u + 0u] = (float)(xlem + fc * cm);
            cp[idx * 3u + 1u] = (float)ym;
            cp[idx * 3u + 2u] = (float)zm;
            nrm[idx * 3u + 0u] = 0.0f;
            nrm[idx * 3u + 1u] = ym >= 0.0 ? -0.05f : 0.05f;
            nrm[idx * 3u + 2u] = 0.99875f;
            double ap = (cm / (double)nx) * dy;
            area[idx] = (float)ap;
            s_tot += ap;
            idx++;
        }
    }
    for (uint32_t c = 0u; c < C; c++) {
        cond[c * 6u + 0u] = -0.04f + 0.18f * ((float)c / (float)(C > 1u ? C - 1u : 1u));
        cond[c * 6u + 1u] = 0.01f * sinf((float)c * 0.7f);
        cond[c * 6u + 2u] = 0.002f * cosf((float)c);
        cond[c * 6u + 3u] = 0.003f * sinf((float)c * 1.3f);
        cond[c * 6u + 4u] = -0.001f * cosf((float)c * 0.5f);
        cond[c * 6u + 5u] = 45.0f + 0.25f * (float)(c % 20u);
    }
    *sref_out = (float)s_tot;
    *bref_out = (float)span;
    *cref_out = (float)(s_tot / span);
}

static void avs_gen_panel2d(uint32_t B, uint32_t N, float *xy_all, float *al,
                            float *mach)
{
    uint32_t half = N / 2u;
    for (uint32_t b = 0u; b < B; b++) {
        double m_cam = 0.01 + 0.005 * (double)(b % 6u);
        double p_cam = 0.35 + 0.03 * (double)(b % 4u);
        double thick = 0.09 + 0.01 * (double)(b % 7u);
        float *xy = xy_all + (size_t)b * (N + 1u) * 2u;
        for (uint32_t i = 0u; i <= N; i++) {
            double beta = (2.0 * AVS_PI * (double)i) / (double)N;
            double xc = 0.5 * (1.0 + cos(beta));
            double yt = 5.0 * thick *
                        (0.2969 * sqrt(xc) - 0.1260 * xc - 0.3516 * xc * xc +
                         0.2843 * xc * xc * xc - 0.1036 * xc * xc * xc * xc);
            double yc, dyc;
            if (xc < p_cam) {
                yc = (m_cam / (p_cam * p_cam)) * (2.0 * p_cam * xc - xc * xc);
                dyc = (2.0 * m_cam / (p_cam * p_cam)) * (p_cam - xc);
            } else {
                double om = 1.0 - p_cam;
                yc = (m_cam / (om * om)) *
                     ((1.0 - 2.0 * p_cam) + 2.0 * p_cam * xc - xc * xc);
                dyc = (2.0 * m_cam / (om * om)) * (p_cam - xc);
            }
            double th = atan(dyc);
            double x, y;
            if (i == 0u || i == N) { x = 1.0; y = 0.0; }
            else if (i < half) { x = xc + yt * sin(th); y = yc - yt * cos(th); }
            else if (i == half) { x = 0.0; y = 0.0; }
            else { x = xc - yt * sin(th); y = yc + yt * cos(th); }
            xy[i * 2u + 0u] = (float)x;
            xy[i * 2u + 1u] = (float)y;
        }
        al[b] = -0.05f + 0.008f * (float)(b % 25u);
        mach[b] = 0.15f + 0.02f * (float)(b % 20u);
    }
}

static void avs_gen_bl(uint32_t B, uint32_t S, float *s_arc, float *ue,
                       float *re)
{
    for (uint32_t b = 0u; b < B; b++) {
        double beta = 0.05 + 0.015 * (double)(b % 45u);
        double bump = 0.12 * sin((double)(b % 17u) * 0.35);
        float *sb = s_arc + (size_t)b * S;
        float *ub = ue + (size_t)b * S;
        for (uint32_t k = 0u; k < S; k++) {
            double s = (double)k / (double)(S - 1u);
            sb[k] = (float)s;
            double u = 1.0 + bump * sin(AVS_PI * s) - beta * s;
            if (u < 0.08) u = 0.08;
            ub[k] = (float)u;
        }
        re[b] = 2.0e5f + 2.5e5f * (float)(b % 32u);
    }
}

static void avs_gen_ll(uint32_t B, uint32_t M, float *chord, float *twist,
                       float *cfg)
{
    for (uint32_t b = 0u; b < B; b++) {
        double c_root = 1.1 + 0.05 * (double)(b % 10u);
        double taper = 0.4 + 0.05 * (double)(b % 8u);
        double tw_tip = -0.04 + 0.01 * (double)(b % 5u);
        int ell = (b % 3u) == 0u;
        float *cb = chord + (size_t)b * M;
        float *tb = twist + (size_t)b * M;
        for (uint32_t k = 0u; k < M; k++) {
            double th = ((double)(k + 1u) * AVS_PI) / (double)(M + 1u);
            double eta = fabs(cos(th));
            cb[k] = (float)(ell ? (c_root * sin(th))
                                : (c_root * (1.0 - (1.0 - taper) * eta)));
            tb[k] = (float)(tw_tip * eta);
        }
        float *cg = cfg + (size_t)b * 8u;
        cg[0] = 8.0f + 0.25f * (float)(b % 16u);
        cg[1] = 50.0f + (float)(b % 15u);
        cg[2] = 0.06f + 0.012f * (float)(b % 18u);
        cg[3] = (float)(2.0 * AVS_PI);
        cg[4] = -0.02f;
        cg[5] = 12.0f + 2.0f * (float)(b % 5u);
        cg[6] = 0.008f;
        cg[7] = 0.004f;
    }
}

static void avs_gen_bemt(uint32_t B, uint32_t Nr, float *blade, float *op)
{
    const double r_hub = 0.80, r_tip = 5.0;
    const double r_start = r_hub + 0.04 * (r_tip - r_hub);
    const double r_end = r_tip - 0.04 * (r_tip - r_hub);
    const double dr = (r_end - r_start) / (double)Nr;
    const double cla = 2.0 * AVS_PI, cl_des = cla * 0.10;
    for (uint32_t j = 0u; j < Nr; j++) {
        double r = r_start + ((double)j + 0.5) * dr;
        double lr = 6.5 * (r / r_tip);
        double a = 1.0 / 3.0;
        double ap = 0.5 * (sqrt(1.0 + (4.0 / (lr * lr)) * a * (1.0 - a)) - 1.0);
        double phi = atan2(1.0 - a, lr * (1.0 + ap));
        double sp = sin(phi), cp = cos(phi);
        double ch = (8.0 * AVS_PI * r * a * sp * sp) /
                    (3.0 * (1.0 - a) * cl_des * cp);
        if (ch < 0.04) ch = 0.04;
        if (ch > 0.35) ch = 0.35;
        blade[j * 8u + 0u] = (float)r;
        blade[j * 8u + 1u] = (float)dr;
        blade[j * 8u + 2u] = (float)ch;
        blade[j * 8u + 3u] = (float)(phi - 0.10);
        blade[j * 8u + 4u] = 0.0f;
        blade[j * 8u + 5u] = (float)cla;
        blade[j * 8u + 6u] = 0.010f;
        blade[j * 8u + 7u] = 0.005f;
    }
    for (uint32_t b = 0u; b < B; b++) {
        op[b * 4u + 0u] = 9.0f + 0.12f * (float)(b % 35u);
        op[b * 4u + 1u] = 9.0f + 0.08f * (float)((b / 35u) % 35u);
        op[b * 4u + 2u] = 0.0f + 0.005f * (float)(b % 12u);
        op[b * 4u + 3u] = 1.225f;
    }
}

static void avs_gen_flutter(uint32_t B, uint32_t Nm, uint32_t ns, float *M,
                            float *K, float *Q1, float *Q2, float *Qc,
                            float *Qc1, float *flight)
{
    const double rho_ref = 1.225, b_semi = 0.5;
    const double mu = 20.0, x_th = 0.25, r_th2 = 0.5, a_h = -0.2;
    const double m_sec = mu * AVS_PI * rho_ref * b_semi * b_semi;
    const double S_th = m_sec * b_semi * x_th;
    const double I_th = m_sec * b_semi * b_semi * r_th2;
    const double c_nc = 2.0 * AVS_PI * b_semi * b_semi;
    const double c_circ = 4.0 * AVS_PI * b_semi * b_semi;
    const double ea = 0.5 + a_h, eb = 0.5 - a_h;
    const size_t NN = (size_t)Nm * Nm;

    for (uint32_t b = 0u; b < B; b++) {
        float *Mb = M + (size_t)b * NN, *Kb = K + (size_t)b * NN;
        float *q1 = Q1 + (size_t)b * NN, *q2 = Q2 + (size_t)b * NN;
        float *qc = Qc + (size_t)b * NN, *qc1 = Qc1 + (size_t)b * NN;
        memset(Mb, 0, NN * 4u); memset(Kb, 0, NN * 4u);
        memset(q1, 0, NN * 4u); memset(q2, 0, NN * 4u);
        memset(qc, 0, NN * 4u); memset(qc1, 0, NN * 4u);
        double sw_sc = 1.0 + 0.04 * (double)((b / ns) % 10u);
        for (uint32_t blk = 0u; blk + 1u < Nm; blk += 2u) {
            double w_th = (45.0 + 18.0 * (double)(blk / 2u)) * sw_sc;
            double w_h = 0.4 * w_th;
            uint32_t i0 = blk, i1 = blk + 1u;
            Mb[i0 * Nm + i0] = (float)(m_sec * b_semi * b_semi);
            Mb[i0 * Nm + i1] = (float)(S_th * b_semi);
            Mb[i1 * Nm + i0] = (float)(S_th * b_semi);
            Mb[i1 * Nm + i1] = (float)I_th;
            Kb[i0 * Nm + i0] = (float)(m_sec * w_h * w_h * b_semi * b_semi);
            Kb[i1 * Nm + i1] = (float)(I_th * w_th * w_th);
            q2[i0 * Nm + i0] = (float)(-c_nc);
            q2[i0 * Nm + i1] = (float)(c_nc * a_h);
            q2[i1 * Nm + i0] = (float)(c_nc * a_h);
            q2[i1 * Nm + i1] = (float)(-c_nc * (0.125 + a_h * a_h));
            q1[i0 * Nm + i1] = (float)(-c_nc);
            q1[i1 * Nm + i1] = (float)(-c_nc * eb);
            qc[i0 * Nm + i1] = (float)(-c_circ);
            qc[i1 * Nm + i1] = (float)(c_circ * ea);
            qc1[i0 * Nm + i0] = (float)(-c_circ);
            qc1[i0 * Nm + i1] = (float)(-c_circ * eb);
            qc1[i1 * Nm + i0] = (float)(c_circ * ea);
            qc1[i1 * Nm + i1] = (float)(c_circ * ea * eb);
        }
        if ((Nm & 1u) != 0u) {
            uint32_t il = Nm - 1u;
            double wl = (40.0 + 15.0 * (double)il) * sw_sc;
            Mb[il * Nm + il] = 1.0f;
            Kb[il * Nm + il] = (float)(wl * wl);
        }
        uint32_t sp = b % ns;
        flight[b * 4u + 0u] = 25.0f + 3.0f * (float)sp;
        flight[b * 4u + 1u] = (float)(rho_ref * (1.0 - 0.03 * (double)((b / ns) % 8u)));
        flight[b * 4u + 2u] = (float)b_semi;
        flight[b * 4u + 3u] = 0.0f;
    }
}

// ---------------------------------------------------------------------------
// Ours Runner, Corruption, and Verification
// ---------------------------------------------------------------------------

static bm_status avs_run_ours_once(avs_state *s)
{
    bm_aero_buf nb = avs_null();
    switch (s->kind) {
    case AVS_VLM:
        return bm_gpu_aero_vlm_f32(
            s->ctx, avs_buf(s->in0), avs_buf(s->in1), avs_buf(s->in2),
            avs_buf(s->in3), avs_buf(s->in4), avs_buf(s->in5), avs_buf(s->o0),
            avs_buf(s->o1), avs_buf(s->o2), nb, &s->vlm_p, NULL);
    case AVS_PANEL2D:
        return bm_gpu_aero_panel2d_f32(
            s->ctx, avs_buf(s->in0), avs_buf(s->in1), avs_buf(s->in2),
            avs_buf(s->o0), nb, avs_buf(s->o1), avs_buf(s->o2), &s->p2d_p, NULL);
    case AVS_BL:
        return bm_gpu_aero_bl_f32(
            s->ctx, avs_buf(s->in0), avs_buf(s->in1), avs_buf(s->in2),
            avs_buf(s->o0), avs_buf(s->o1), avs_buf(s->o2), avs_buf(s->o3),
            &s->bl_p, NULL);
    case AVS_LL:
        return bm_gpu_aero_lifting_line_f32(
            s->ctx, avs_buf(s->in0), avs_buf(s->in1), avs_buf(s->in2), nb, nb,
            nb, avs_buf(s->o0), nb, nb, nb, avs_buf(s->o1), &s->ll_p, NULL);
    case AVS_BEMT:
        return bm_gpu_aero_bemt_f32(
            s->ctx, avs_buf(s->in0), nb, avs_buf(s->in1), avs_buf(s->o0), nb,
            nb, nb, nb, avs_buf(s->o1), &s->bemt_p, NULL);
    case AVS_FLUTTER:
        return bm_gpu_aero_flutter_pk_f32(
            s->ctx, avs_buf(s->in0), nb, avs_buf(s->in1), nb, avs_buf(s->in2),
            avs_buf(s->in3), avs_buf(s->in4), avs_buf(s->in5), avs_buf(s->in6),
            avs_buf(s->o0), avs_buf(s->o1), nb, nb, avs_buf(s->o2), &s->flut_p,
            NULL);
    }
    return BM_ERR_ARG;
}

static void avs_corrupt_side(avs_state *s, int side)
{
    id<MTLBuffer> tgt = (side == VS_OURS) ? s->o0 : s->b0;
    if (tgt != nil) ((float *)tgt.contents)[0] = NAN;
}

static int avs_verify_side(avs_state *s, int side, char *note, size_t nsz)
{
    const float *p0 = (const float *)((side == VS_OURS) ? s->o0.contents : s->b0.contents);
    const float *p1 = NULL;
    size_t n0 = 0u, n1 = 0u;
    float fl0 = 1.0f, fl1 = 1.0f, tol = 2e-3f;
    switch (s->kind) {
    case AVS_VLM:
        p1 = (const float *)((side == VS_OURS) ? s->o2.contents : s->b2.contents);
        n0 = (size_t)s->d0 * s->d1;
        n1 = (size_t)s->d1 * 8u;
        fl0 = 1.0f; fl1 = 1.0f; tol = 1e-3f;
        break;
    case AVS_PANEL2D:
        p1 = (const float *)((side == VS_OURS) ? s->o2.contents : s->b2.contents);
        n0 = (size_t)s->d0 * (s->d1 + 1u);
        n1 = (size_t)s->d0 * 8u;
        fl0 = 1.0f; fl1 = 1.0f; tol = 2e-3f;
        break;
    case AVS_BL:
        p1 = (const float *)((side == VS_OURS) ? s->o3.contents : s->b3.contents);
        n0 = (size_t)s->d0 * s->d1;
        n1 = (size_t)s->d0 * 8u;
        fl0 = 1e-4f; fl1 = 1e-3f; tol = 5e-3f;
        break;
    case AVS_LL:
        p1 = (const float *)((side == VS_OURS) ? s->o1.contents : s->b1.contents);
        n0 = (size_t)s->d0 * s->d1;
        n1 = 0u; // compare wing_out[0..6] per wing (excluding integer iter count wo[7])
        fl0 = 1.0f; fl1 = 1.0f; tol = 2e-3f;
        break;
    case AVS_BEMT:
        p1 = (const float *)((side == VS_OURS) ? s->o1.contents : s->b1.contents);
        n0 = (size_t)s->d0 * s->d1;
        n1 = (size_t)s->d0 * 8u;
        fl0 = 0.05f; fl1 = 1.0f; tol = 2e-3f;
        break;
    case AVS_FLUTTER:
        p1 = (const float *)((side == VS_OURS) ? s->o1.contents : s->b1.contents);
        n0 = (size_t)s->d0 * s->d1;
        n1 = (size_t)s->d0 * s->d1;
        fl0 = 1.0f; fl1 = 0.1f; tol = 5e-3f;
        break;
    }
    if (s->kind == AVS_BL) {
        // Integral BL has a discrete station-index Michel transition trigger
        // (re_th >= re_tr). Verify 100% finiteness, global L2 relative error on
        // theta_out (< 1e-3), max relative error on cf_int (< 5e-3), max
        // relative error on cd_sy (< 1.5e-2), and >= 99.8% cases within 5e-3.
        double num2 = 0.0, den2 = 0.0;
        uint32_t n_shift = 0u;
        float mx_cf = 0.0f, mx_cd = 0.0f;
        for (uint32_t b = 0u; b < s->d0; b++) {
            float cmax = 0.0f;
            for (uint32_t k = 0u; k < s->d1; k++) {
                float v = p0[(size_t)b * s->d1 + k];
                float r = s->ref0[(size_t)b * s->d1 + k];
                if (!isfinite(v) || !isfinite(r)) {
                    snprintf(note, nsz, "nonfinite theta");
                    return 0;
                }
                double d = (double)v - (double)r;
                num2 += d * d;
                den2 += (double)r * (double)r;
                float rel = fabsf(v - r) / fmaxf(fabsf(r), fl0);
                if (rel > cmax) cmax = rel;
            }
            for (uint32_t k = 0u; k < 8u; k++) {
                float v = p1[(size_t)b * 8u + k];
                float r = s->ref1[(size_t)b * 8u + k];
                if (!isfinite(v) || !isfinite(r)) {
                    snprintf(note, nsz, "nonfinite summary");
                    return 0;
                }
            }
            float r_cd = fabsf(p1[(size_t)b * 8u + 0u] - s->ref1[(size_t)b * 8u + 0u]) /
                         fmaxf(fabsf(s->ref1[(size_t)b * 8u + 0u]), fl1);
            float r_cf = fabsf(p1[(size_t)b * 8u + 3u] - s->ref1[(size_t)b * 8u + 3u]) /
                         fmaxf(fabsf(s->ref1[(size_t)b * 8u + 3u]), fl1);
            if (r_cd > mx_cd) mx_cd = r_cd;
            if (r_cf > mx_cf) mx_cf = r_cf;
            if (cmax > 5e-3f) n_shift++;
        }
        float l2 = den2 > 0.0 ? (float)sqrt(num2 / den2) : (float)sqrt(num2);
        uint32_t max_shift = s->d0 / 500u + 2u;
        int ok = isfinite(l2) && l2 <= 1e-3f && mx_cf <= 5e-3f &&
                 mx_cd <= 1.5e-2f && n_shift <= max_shift;
        snprintf(note, nsz, "l2=%.3g cd=%.3g shift=%u/%u", l2, mx_cd, n_shift, s->d0);
        return ok;
    }
    float e0 = avs_max_rel_diff(p0, s->ref0, n0, fl0);
    float e1 = 0.0f;
    if (s->kind == AVS_LL || s->kind == AVS_BEMT) {
        for (uint32_t b = 0u; b < s->d0; b++) {
            float eb = avs_max_rel_diff(p1 + (size_t)b * 8u,
                                        s->ref1 + (size_t)b * 8u, 7u, fl1);
            if (eb > e1) e1 = eb;
            if (s->kind == AVS_BEMT) {
                float rv = p1[(size_t)b * 8u + 7u];
                if (!isfinite(rv) || rv > 5e-3f) e1 = INFINITY;
            }
        }
    } else {
        e1 = avs_max_rel_diff(p1, s->ref1, n1, fl1);
    }
    float mx = e0 > e1 ? e0 : e1;
    int ok = isfinite(mx) && mx <= tol;
    snprintf(note, nsz, "rel=%.3g (limit %.1g)", mx, tol);
    return ok;
}


// ---------------------------------------------------------------------------
// Baseline Helper: Simple Scalar Row-Major Pivoted LU (for gcd.10c)
// ---------------------------------------------------------------------------

static int avs_lu_factor_f32(float *A, uint32_t *piv, uint32_t n)
{
    for (uint32_t i = 0u; i < n; i++) piv[i] = i;
    for (uint32_t k = 0u; k < n; k++) {
        uint32_t pr = k;
        float bv = fabsf(A[(size_t)k * n + k]);
        for (uint32_t i = k + 1u; i < n; i++) {
            float v = fabsf(A[(size_t)i * n + k]);
            if (v > bv) { bv = v; pr = i; }
        }
        if (!(bv > 1e-30f)) return -1;
        if (pr != k) {
            uint32_t tp = piv[k]; piv[k] = piv[pr]; piv[pr] = tp;
            float *rk = A + (size_t)k * n, *rp = A + (size_t)pr * n;
            for (uint32_t j = 0u; j < n; j++) {
                float t = rk[j]; rk[j] = rp[j]; rp[j] = t;
            }
        }
        float akk = A[(size_t)k * n + k];
        const float *rk = A + (size_t)k * n;
        for (uint32_t i = k + 1u; i < n; i++) {
            float *ri = A + (size_t)i * n;
            float lik = ri[k] / akk;
            ri[k] = lik;
            for (uint32_t j = k + 1u; j < n; j++) ri[j] -= lik * rk[j];
        }
    }
    return 0;
}

static void avs_lu_solve_vec_f32(const float *LU, const uint32_t *piv,
                                 const float *b, float *x, uint32_t n)
{
    for (uint32_t i = 0u; i < n; i++) x[i] = b[piv[i]];
    for (uint32_t i = 1u; i < n; i++) {
        const float *ri = LU + (size_t)i * n;
        float s = x[i];
        for (uint32_t j = 0u; j < i; j++) s -= ri[j] * x[j];
        x[i] = s;
    }
    for (uint32_t ii = n; ii > 0u; ii--) {
        uint32_t i = ii - 1u;
        const float *ri = LU + (size_t)i * n;
        float s = x[i];
        for (uint32_t j = i + 1u; j < n; j++) s -= ri[j] * x[j];
        x[i] = s / ri[i];
    }
}

// ---------------------------------------------------------------------------
// Baseline 1: VLM (MPSGraph+MPSMatrixLU, Accelerate $NEWLAPACK+cblas, GCD 10c)
// ---------------------------------------------------------------------------

static void avs_vlm_post_gcd(const avs_state *s, const float *A, const float *T,
                             const float *rhs, const float *gam_mat,
                             const float *tgam_pre, const float *agam_pre,
                             float *gam_out, float *dcp_out, float *co_out)
{
    const uint32_t N = s->d0, C = s->d1;
    const float *v1 = (const float *)s->in0.contents;
    const float *v2 = (const float *)s->in1.contents;
    const float *nrm = (const float *)s->in3.contents;
    const float *area = (const float *)s->in4.contents;
    const float *cond = (const float *)s->in5.contents;
    const float s_ref = s->vlm_p.s_ref, b_ref = s->vlm_p.b_ref,
                c_ref = s->vlm_p.c_ref;
    const float ar = (b_ref * b_ref) / s_ref;

    dispatch_queue_t dq =
        dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
    dispatch_apply(AVS_CPU_THREADS, dq, ^(size_t part) {
        uint32_t c0 = (uint32_t)(((uint64_t)C * part) / AVS_CPU_THREADS);
        uint32_t c1 = (uint32_t)(((uint64_t)C * (part + 1u)) / AVS_CPU_THREADS);
        for (uint32_t c = c0; c < c1; c++) {
            float al = cond[c * 6u + 0u], be = cond[c * 6u + 1u];
            float ph = cond[c * 6u + 2u], qh = cond[c * 6u + 3u],
                  rh = cond[c * 6u + 4u], vi = cond[c * 6u + 5u];
            float ca = cosf(al), sa = sinf(al), cb = cosf(be), sb = sinf(be);
            float vx0 = vi * ca * cb, vy0 = -vi * sb, vz0 = vi * sa * cb;
            float ox = 2.0f * vi * ph / b_ref, oy = 2.0f * vi * qh / c_ref,
                  oz = 2.0f * vi * rh / b_ref;
            float *go = gam_out + (size_t)c * N;
            float *do_p = dcp_out + (size_t)c * N;
            for (uint32_t i = 0u; i < N; i++) go[i] = gam_mat[(size_t)i * C + c];
            double fx = 0, fy = 0, fz = 0, mx = 0, my = 0, mz = 0, di = 0;
            double bmax = 0, rmax = 0;
            double inv_v2 = 1.0 / ((double)vi * (double)vi);
            for (uint32_t i = 0u; i < N; i++) {
                float lx = v2[i * 3u] - v1[i * 3u];
                float ly = v2[i * 3u + 1u] - v1[i * 3u + 1u];
                float lz = v2[i * 3u + 2u] - v1[i * 3u + 2u];
                float bx = 0.5f * (v1[i * 3u] + v2[i * 3u]);
                float by = 0.5f * (v1[i * 3u + 1u] + v2[i * 3u + 1u]);
                float bz = 0.5f * (v1[i * 3u + 2u] + v2[i * 3u + 2u]);
                float vlx = vx0 - (oy * bz - oz * by);
                float vly = vy0 - (oz * bx - ox * bz);
                float vlz = vz0 - (ox * by - oy * bx);
                double gi = (double)go[i];
                double fix = gi * (vly * lz - vlz * ly);
                double fiy = gi * (vlz * lx - vlx * lz);
                double fiz = gi * (vlx * ly - vly * lx);
                fx += fix; fy += fiy; fz += fiz;
                mx += by * fiz - bz * fiy;
                my += bz * fix - bx * fiz;
                mz += bx * fiy - by * fix;
                float nx = nrm[i * 3u], ny = nrm[i * 3u + 1u], nz = nrm[i * 3u + 2u];
                float nn = sqrtf(nx * nx + ny * ny + nz * nz);
                double fn = (fix * nx + fiy * ny + fiz * nz) / nn;
                do_p[i] = (float)((2.0 * fn * inv_v2) / area[i]);
                double wt = 0.0;
                if (tgam_pre != NULL) {
                    wt = (double)tgam_pre[(size_t)i * C + c];
                } else {
                    const float *Ti = T + (size_t)i * N;
                    for (uint32_t j = 0u; j < N; j++) wt += (double)Ti[j] * (double)go[j];
                }
                di += 0.5 * gi * wt;
                if (rhs != NULL && (agam_pre != NULL || A != NULL)) {
                    double ag = 0.0;
                    if (agam_pre != NULL) {
                        ag = (double)agam_pre[(size_t)i * C + c];
                    } else {
                        const float *Ai = A + (size_t)i * N;
                        for (uint32_t j = 0u; j < N; j++) ag += (double)Ai[j] * (double)go[j];
                    }
                    double bi = (double)rhs[(size_t)i * C + c];
                    double re = fabs(ag - bi), ab = fabs(bi);
                    if (re > rmax) rmax = re;
                    if (ab > bmax) bmax = ab;
                }
            }
            double qS = 0.5 * (double)vi * (double)vi * (double)s_ref;
            double cl = (-fx * sa + fz * ca) / qS;
            double cdi = di / qS;
            float *co = co_out + (size_t)c * 8u;
            co[0] = (float)cl;
            co[1] = (float)cdi;
            co[2] = (float)(fy / qS);
            co[3] = (float)(-mx / (qS * b_ref));
            co[4] = (float)(my / (qS * c_ref));
            co[5] = (float)(-mz / (qS * b_ref));
            co[6] = (fabs(cdi) > 1e-12 && fabs(cl) > 1e-8)
                        ? (float)((cl * cl) / (AVS_PI * ar * cdi))
                        : 0.0f;
            co[7] = (float)(bmax > 0.0 ? rmax / bmax : 0.0);
        }
    });
}

static bm_status avs_base_vlm_cpu(avs_state *s, int use_acc)
{
    const uint32_t N = s->d0, C = s->d1;
    const float *v1 = (const float *)s->in0.contents;
    const float *v2 = (const float *)s->in1.contents;
    const float *cp = (const float *)s->in2.contents;
    const float *nrm = (const float *)s->in3.contents;
    const float *cond = (const float *)s->in5.contents;
    const float b_ref = s->vlm_p.b_ref, c_ref = s->vlm_p.c_ref;
    const float eps2 = 1e-10f;
    float *A = s->aux0;
    float *T = s->aux1;
    float *LU = s->aux2;
    float *rhs = (float *)s->ws_base;
    float *xmat = rhs + (size_t)N * C;
    float *tgam = xmat + (size_t)N * C;

    dispatch_queue_t dq =
        dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
    dispatch_apply(AVS_CPU_THREADS, dq, ^(size_t part) {
        uint32_t i0 = (uint32_t)(((uint64_t)N * part) / AVS_CPU_THREADS);
        uint32_t i1 = (uint32_t)(((uint64_t)N * (part + 1u)) / AVS_CPU_THREADS);
        for (uint32_t i = i0; i < i1; i++) {
            float xc = cp[i * 3u], yc = cp[i * 3u + 1u], zc = cp[i * 3u + 2u];
            float nx = nrm[i * 3u], ny = nrm[i * 3u + 1u], nz = nrm[i * 3u + 2u];
            float nn = sqrtf(nx * nx + ny * ny + nz * nz);
            nx /= nn; ny /= nn; nz /= nn;
            float ymi = 0.5f * (v1[i * 3u + 1u] + v2[i * 3u + 1u]);
            float zmi = 0.5f * (v1[i * 3u + 2u] + v2[i * 3u + 2u]);
            float dyi = v2[i * 3u + 1u] - v1[i * 3u + 1u];
            float dzi = v2[i * 3u + 2u] - v1[i * 3u + 2u];
            float *Ai = A + (size_t)i * N, *Ti = T + (size_t)i * N;
            for (uint32_t j = 0u; j < N; j++) {
                float r1x = xc - v1[j * 3u], r1y = yc - v1[j * 3u + 1u], r1z = zc - v1[j * 3u + 2u];
                float r2x = xc - v2[j * 3u], r2y = yc - v2[j * 3u + 1u], r2z = zc - v2[j * 3u + 2u];
                float nr1 = sqrtf(r1x * r1x + r1y * r1y + r1z * r1z);
                float nr2 = sqrtf(r2x * r2x + r2y * r2y + r2z * r2z);
                float cx = r1y * r2z - r1z * r2y, cy = r1z * r2x - r1x * r2z, cz = r1x * r2y - r1y * r2x;
                float r12 = nr1 * nr2, rsum = nr1 + nr2;
                float dot12 = r1x * r2x + r1y * r2y + r1z * r2z;
                float db = r12 * (r12 + dot12) + eps2 * (rsum * rsum);
                float vx = 0, vy = 0, vz = 0;
                if (db > 0.0f) { float sb = (AVS_INV_4PI_F * rsum) / db; vx = sb * cx; vy = sb * cy; vz = sb * cz; }
                float a2 = r2y * r2y + r2z * r2z;
                float d2 = r2x > 0.0f ? (nr2 * a2) / (nr2 + r2x) : nr2 * (nr2 - r2x);
                float s2 = AVS_INV_4PI_F / (d2 + eps2);
                vy += s2 * (-r2z); vz += s2 * r2y;
                float a1 = r1y * r1y + r1z * r1z;
                float d1 = r1x > 0.0f ? (nr1 * a1) / (nr1 + r1x) : nr1 * (nr1 - r1x);
                float s1 = AVS_INV_4PI_F / (d1 + eps2);
                vy -= s1 * (-r1z); vz -= s1 * r1y;
                Ai[j] = vx * nx + vy * ny + vz * nz;
                float dy2 = ymi - v2[j * 3u + 1u], dz2 = zmi - v2[j * 3u + 2u];
                float dy1 = ymi - v1[j * 3u + 1u], dz1 = zmi - v1[j * 3u + 2u];
                float t2 = (dy2 * dyi + dz2 * dzi) / (dy2 * dy2 + dz2 * dz2 + eps2);
                float t1 = (dy1 * dyi + dz1 * dzi) / (dy1 * dy1 + dz1 * dz1 + eps2);
                Ti[j] = -(t2 - t1) * AVS_INV_2PI_F;
            }
            for (uint32_t c = 0u; c < C; c++) {
                float al = cond[c * 6u], be = cond[c * 6u + 1u], ph = cond[c * 6u + 2u];
                float qh = cond[c * 6u + 3u], rh = cond[c * 6u + 4u], vi = cond[c * 6u + 5u];
                float vx0 = vi * cosf(al) * cosf(be), vy0 = -vi * sinf(be), vz0 = vi * sinf(al) * cosf(be);
                float ox = 2.0f * vi * ph / b_ref, oy = 2.0f * vi * qh / c_ref, oz = 2.0f * vi * rh / b_ref;
                float vlx = vx0 - (oy * zc - oz * yc), vly = vy0 - (oz * xc - ox * zc), vlz = vz0 - (ox * yc - oy * xc);
                float bv = -(vlx * nx + vly * ny + vlz * nz);
                rhs[(size_t)i * C + c] = bv;
                if (use_acc) xmat[(size_t)c * N + i] = bv;
            }
        }
    });

    memcpy(LU, A, (size_t)N * N * sizeof(float));
    if (use_acc) {
        __LAPACK_int n_i = (__LAPACK_int)N, nrhs_i = (__LAPACK_int)C, info = 0;
        char tr = 'T';
        // Row-major A == col-major A^T -> sgetrf_ factors A^T, sgetrs_('T') solves A * X = B
        sgetrf_(&n_i, &n_i, LU, &n_i, (__LAPACK_int *)s->ipiv, &info);
        if (info != 0) return BM_ERR_RANGE;
        sgetrs_(&tr, &n_i, &nrhs_i, LU, &n_i, (__LAPACK_int *)s->ipiv, xmat, &n_i, &info);
        if (info != 0) return BM_ERR_RANGE;
        // Transpose col-major xmat [C x N] -> row-major gam_mat [N x C] into tgam, then cblas_sgemm T * gam -> rhs_buf
        float *gam_row = tgam;
        for (uint32_t c = 0u; c < C; c++) {
            for (uint32_t i = 0u; i < N; i++) gam_row[(size_t)i * C + c] = xmat[(size_t)c * N + i];
        }
        // Compute T * gam_row -> xmat and A * gam_row -> agam via Accelerate cblas_sgemm
        float *agam = tgam + (size_t)N * C;
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, (int)N, (int)C, (int)N,
                    1.0f, T, (int)N, gam_row, (int)C, 0.0f, xmat, (int)C);
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, (int)N, (int)C, (int)N,
                    1.0f, A, (int)N, gam_row, (int)C, 0.0f, agam, (int)C);
        avs_vlm_post_gcd(s, NULL, T, rhs, gam_row, xmat, agam,
                         (float *)s->b0.contents, (float *)s->b1.contents,
                         (float *)s->b2.contents);
    } else {
        uint32_t *piv = (uint32_t *)s->ipiv;
        if (avs_lu_factor_f32(LU, piv, N) != 0) return BM_ERR_RANGE;
        float *gcd_ws = tgam + (size_t)N * C;
        dispatch_apply(AVS_CPU_THREADS, dq, ^(size_t part) {
            uint32_t c0 = (uint32_t)(((uint64_t)C * part) / AVS_CPU_THREADS);
            uint32_t c1 = (uint32_t)(((uint64_t)C * (part + 1u)) / AVS_CPU_THREADS);
            float *tmpb = gcd_ws + part * (size_t)N * 2u;
            float *tmpx = tmpb + N;
            for (uint32_t c = c0; c < c1; c++) {
                for (uint32_t i = 0u; i < N; i++) tmpb[i] = rhs[(size_t)i * C + c];
                avs_lu_solve_vec_f32(LU, piv, tmpb, tmpx, N);
                for (uint32_t i = 0u; i < N; i++) xmat[(size_t)i * C + c] = tmpx[i];
            }
        });
        avs_vlm_post_gcd(s, A, T, rhs, xmat, NULL, NULL, (float *)s->b0.contents,
                         (float *)s->b1.contents, (float *)s->b2.contents);
    }
    return BM_OK;
}

static int avs_build_mps_vlm(avs_state *s)
{
    const uint32_t N = s->d0, C = s->d1;
    // Keep MPSGraph peak intermediate memory <= 1.5 GiB
    if ((uint64_t)N * (uint64_t)N > 4500000ull) return 0;
    s->mps_A = avs_alloc_shared((size_t)N * N * 4u);
    s->mps_LU = avs_alloc_shared((size_t)N * N * 4u);
    s->mps_T = avs_alloc_shared((size_t)N * N * 4u);
    s->mps_rhs = avs_alloc_shared((size_t)N * C * 4u);
    s->mps_gam = avs_alloc_shared((size_t)N * C * 4u);
    s->mps_tgam = avs_alloc_shared((size_t)N * C * 4u);
    s->mps_piv = avs_alloc_shared((size_t)N * 4u);
    if (!s->mps_A || !s->mps_LU || !s->mps_T || !s->mps_rhs || !s->mps_gam ||
        !s->mps_tgam || !s->mps_piv) {
        return 0;
    }

    MPSGraph *g = [[MPSGraph alloc] init];
    NSArray<NSNumber *> *shN3 = @[@(N), @3];
    NSArray<NSNumber *> *shC6 = @[@(C), @6];
    MPSGraphTensor *tv1 = [g placeholderWithShape:shN3 dataType:MPSDataTypeFloat32 name:@"v1"];
    MPSGraphTensor *tv2 = [g placeholderWithShape:shN3 dataType:MPSDataTypeFloat32 name:@"v2"];
    MPSGraphTensor *tcp = [g placeholderWithShape:shN3 dataType:MPSDataTypeFloat32 name:@"cp"];
    MPSGraphTensor *tnrm = [g placeholderWithShape:shN3 dataType:MPSDataTypeFloat32 name:@"nrm"];
    MPSGraphTensor *tcond = [g placeholderWithShape:shC6 dataType:MPSDataTypeFloat32 name:@"cond"];

    // Slice coordinates to [N, 1] and [1, N]
    MPSGraphTensor *xc = [g sliceTensor:tcp dimension:1 start:0 length:1 name:nil];
    MPSGraphTensor *yc = [g sliceTensor:tcp dimension:1 start:1 length:1 name:nil];
    MPSGraphTensor *zc = [g sliceTensor:tcp dimension:1 start:2 length:1 name:nil];
    MPSGraphTensor *nx0 = [g sliceTensor:tnrm dimension:1 start:0 length:1 name:nil];
    MPSGraphTensor *ny0 = [g sliceTensor:tnrm dimension:1 start:1 length:1 name:nil];
    MPSGraphTensor *nz0 = [g sliceTensor:tnrm dimension:1 start:2 length:1 name:nil];
    MPSGraphTensor *nn = [g squareRootWithTensor:[g additionWithPrimaryTensor:[g additionWithPrimaryTensor:[g squareWithTensor:nx0 name:nil] secondaryTensor:[g squareWithTensor:ny0 name:nil] name:nil] secondaryTensor:[g squareWithTensor:nz0 name:nil] name:nil] name:nil];
    MPSGraphTensor *nx = [g divisionWithPrimaryTensor:nx0 secondaryTensor:nn name:nil];
    MPSGraphTensor *ny = [g divisionWithPrimaryTensor:ny0 secondaryTensor:nn name:nil];
    MPSGraphTensor *nz = [g divisionWithPrimaryTensor:nz0 secondaryTensor:nn name:nil];

    MPSGraphTensor *x1j = [g reshapeTensor:[g sliceTensor:tv1 dimension:1 start:0 length:1 name:nil] withShape:@[@1, @(N)] name:nil];
    MPSGraphTensor *y1j = [g reshapeTensor:[g sliceTensor:tv1 dimension:1 start:1 length:1 name:nil] withShape:@[@1, @(N)] name:nil];
    MPSGraphTensor *z1j = [g reshapeTensor:[g sliceTensor:tv1 dimension:1 start:2 length:1 name:nil] withShape:@[@1, @(N)] name:nil];
    MPSGraphTensor *x2j = [g reshapeTensor:[g sliceTensor:tv2 dimension:1 start:0 length:1 name:nil] withShape:@[@1, @(N)] name:nil];
    MPSGraphTensor *y2j = [g reshapeTensor:[g sliceTensor:tv2 dimension:1 start:1 length:1 name:nil] withShape:@[@1, @(N)] name:nil];
    MPSGraphTensor *z2j = [g reshapeTensor:[g sliceTensor:tv2 dimension:1 start:2 length:1 name:nil] withShape:@[@1, @(N)] name:nil];

    MPSGraphTensor *r1x = [g subtractionWithPrimaryTensor:xc secondaryTensor:x1j name:nil];
    MPSGraphTensor *r1y = [g subtractionWithPrimaryTensor:yc secondaryTensor:y1j name:nil];
    MPSGraphTensor *r1z = [g subtractionWithPrimaryTensor:zc secondaryTensor:z1j name:nil];
    MPSGraphTensor *r2x = [g subtractionWithPrimaryTensor:xc secondaryTensor:x2j name:nil];
    MPSGraphTensor *r2y = [g subtractionWithPrimaryTensor:yc secondaryTensor:y2j name:nil];
    MPSGraphTensor *r2z = [g subtractionWithPrimaryTensor:zc secondaryTensor:z2j name:nil];
    MPSGraphTensor *nr1 = [g squareRootWithTensor:[g additionWithPrimaryTensor:[g additionWithPrimaryTensor:[g squareWithTensor:r1x name:nil] secondaryTensor:[g squareWithTensor:r1y name:nil] name:nil] secondaryTensor:[g squareWithTensor:r1z name:nil] name:nil] name:nil];
    MPSGraphTensor *nr2 = [g squareRootWithTensor:[g additionWithPrimaryTensor:[g additionWithPrimaryTensor:[g squareWithTensor:r2x name:nil] secondaryTensor:[g squareWithTensor:r2y name:nil] name:nil] secondaryTensor:[g squareWithTensor:r2z name:nil] name:nil] name:nil];
    MPSGraphTensor *cx = [g subtractionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:r1y secondaryTensor:r2z name:nil] secondaryTensor:[g multiplicationWithPrimaryTensor:r1z secondaryTensor:r2y name:nil] name:nil];
    MPSGraphTensor *cy = [g subtractionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:r1z secondaryTensor:r2x name:nil] secondaryTensor:[g multiplicationWithPrimaryTensor:r1x secondaryTensor:r2z name:nil] name:nil];
    MPSGraphTensor *cz = [g subtractionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:r1x secondaryTensor:r2y name:nil] secondaryTensor:[g multiplicationWithPrimaryTensor:r1y secondaryTensor:r2x name:nil] name:nil];
    MPSGraphTensor *r12 = [g multiplicationWithPrimaryTensor:nr1 secondaryTensor:nr2 name:nil];
    MPSGraphTensor *rsum = [g additionWithPrimaryTensor:nr1 secondaryTensor:nr2 name:nil];
    MPSGraphTensor *dot12 = [g additionWithPrimaryTensor:[g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:r1x secondaryTensor:r2x name:nil] secondaryTensor:[g multiplicationWithPrimaryTensor:r1y secondaryTensor:r2y name:nil] name:nil] secondaryTensor:[g multiplicationWithPrimaryTensor:r1z secondaryTensor:r2z name:nil] name:nil];
    MPSGraphTensor *ceps = [g constantWithScalar:1e-10 dataType:MPSDataTypeFloat32];
    MPSGraphTensor *c0 = [g constantWithScalar:0.0 dataType:MPSDataTypeFloat32];
    MPSGraphTensor *c4pi = [g constantWithScalar:AVS_INV_4PI_F dataType:MPSDataTypeFloat32];
    MPSGraphTensor *c2pi = [g constantWithScalar:AVS_INV_2PI_F dataType:MPSDataTypeFloat32];
    MPSGraphTensor *db = [g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:r12 secondaryTensor:[g additionWithPrimaryTensor:r12 secondaryTensor:dot12 name:nil] name:nil] secondaryTensor:[g multiplicationWithPrimaryTensor:ceps secondaryTensor:[g squareWithTensor:rsum name:nil] name:nil] name:nil];
    MPSGraphTensor *sb = [g divisionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:c4pi secondaryTensor:rsum name:nil] secondaryTensor:db name:nil];
    MPSGraphTensor *vx = [g multiplicationWithPrimaryTensor:sb secondaryTensor:cx name:nil];
    MPSGraphTensor *vy = [g multiplicationWithPrimaryTensor:sb secondaryTensor:cy name:nil];
    MPSGraphTensor *vz = [g multiplicationWithPrimaryTensor:sb secondaryTensor:cz name:nil];

    MPSGraphTensor *a2 = [g additionWithPrimaryTensor:[g squareWithTensor:r2y name:nil] secondaryTensor:[g squareWithTensor:r2z name:nil] name:nil];
    MPSGraphTensor *d2p = [g divisionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:nr2 secondaryTensor:a2 name:nil] secondaryTensor:[g additionWithPrimaryTensor:nr2 secondaryTensor:r2x name:nil] name:nil];
    MPSGraphTensor *d2n = [g multiplicationWithPrimaryTensor:nr2 secondaryTensor:[g subtractionWithPrimaryTensor:nr2 secondaryTensor:r2x name:nil] name:nil];
    MPSGraphTensor *d2 = [g selectWithPredicateTensor:[g greaterThanWithPrimaryTensor:r2x secondaryTensor:c0 name:nil] truePredicateTensor:d2p falsePredicateTensor:d2n name:nil];
    MPSGraphTensor *s2 = [g divisionWithPrimaryTensor:c4pi secondaryTensor:[g additionWithPrimaryTensor:d2 secondaryTensor:ceps name:nil] name:nil];
    MPSGraphTensor *a1 = [g additionWithPrimaryTensor:[g squareWithTensor:r1y name:nil] secondaryTensor:[g squareWithTensor:r1z name:nil] name:nil];
    MPSGraphTensor *d1p = [g divisionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:nr1 secondaryTensor:a1 name:nil] secondaryTensor:[g additionWithPrimaryTensor:nr1 secondaryTensor:r1x name:nil] name:nil];
    MPSGraphTensor *d1n = [g multiplicationWithPrimaryTensor:nr1 secondaryTensor:[g subtractionWithPrimaryTensor:nr1 secondaryTensor:r1x name:nil] name:nil];
    MPSGraphTensor *d1 = [g selectWithPredicateTensor:[g greaterThanWithPrimaryTensor:r1x secondaryTensor:c0 name:nil] truePredicateTensor:d1p falsePredicateTensor:d1n name:nil];
    MPSGraphTensor *s1 = [g divisionWithPrimaryTensor:c4pi secondaryTensor:[g additionWithPrimaryTensor:d1 secondaryTensor:ceps name:nil] name:nil];

    vy = [g additionWithPrimaryTensor:vy secondaryTensor:[g subtractionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:s1 secondaryTensor:r1z name:nil] secondaryTensor:[g multiplicationWithPrimaryTensor:s2 secondaryTensor:r2z name:nil] name:nil] name:nil];
    vz = [g additionWithPrimaryTensor:vz secondaryTensor:[g subtractionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:s2 secondaryTensor:r2y name:nil] secondaryTensor:[g multiplicationWithPrimaryTensor:s1 secondaryTensor:r1y name:nil] name:nil] name:nil];
    MPSGraphTensor *tA = [g additionWithPrimaryTensor:[g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:vx secondaryTensor:nx name:nil] secondaryTensor:[g multiplicationWithPrimaryTensor:vy secondaryTensor:ny name:nil] name:nil] secondaryTensor:[g multiplicationWithPrimaryTensor:vz secondaryTensor:nz name:nil] name:@"A"];

    // Trefftz matrix T [N, N]
    MPSGraphTensor *y1i = [g sliceTensor:tv1 dimension:1 start:1 length:1 name:nil];
    MPSGraphTensor *z1i = [g sliceTensor:tv1 dimension:1 start:2 length:1 name:nil];
    MPSGraphTensor *y2i = [g sliceTensor:tv2 dimension:1 start:1 length:1 name:nil];
    MPSGraphTensor *z2i = [g sliceTensor:tv2 dimension:1 start:2 length:1 name:nil];
    MPSGraphTensor *chalf = [g constantWithScalar:0.5 dataType:MPSDataTypeFloat32];
    MPSGraphTensor *ymi = [g multiplicationWithPrimaryTensor:chalf secondaryTensor:[g additionWithPrimaryTensor:y1i secondaryTensor:y2i name:nil] name:nil];
    MPSGraphTensor *zmi = [g multiplicationWithPrimaryTensor:chalf secondaryTensor:[g additionWithPrimaryTensor:z1i secondaryTensor:z2i name:nil] name:nil];
    MPSGraphTensor *dyi = [g subtractionWithPrimaryTensor:y2i secondaryTensor:y1i name:nil];
    MPSGraphTensor *dzi = [g subtractionWithPrimaryTensor:z2i secondaryTensor:z1i name:nil];
    MPSGraphTensor *dy2 = [g subtractionWithPrimaryTensor:ymi secondaryTensor:y2j name:nil];
    MPSGraphTensor *dz2 = [g subtractionWithPrimaryTensor:zmi secondaryTensor:z2j name:nil];
    MPSGraphTensor *dy1 = [g subtractionWithPrimaryTensor:ymi secondaryTensor:y1j name:nil];
    MPSGraphTensor *dz1 = [g subtractionWithPrimaryTensor:zmi secondaryTensor:z1j name:nil];
    MPSGraphTensor *tt2 = [g divisionWithPrimaryTensor:[g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:dy2 secondaryTensor:dyi name:nil] secondaryTensor:[g multiplicationWithPrimaryTensor:dz2 secondaryTensor:dzi name:nil] name:nil] secondaryTensor:[g additionWithPrimaryTensor:[g additionWithPrimaryTensor:[g squareWithTensor:dy2 name:nil] secondaryTensor:[g squareWithTensor:dz2 name:nil] name:nil] secondaryTensor:ceps name:nil] name:nil];
    MPSGraphTensor *tt1 = [g divisionWithPrimaryTensor:[g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:dy1 secondaryTensor:dyi name:nil] secondaryTensor:[g multiplicationWithPrimaryTensor:dz1 secondaryTensor:dzi name:nil] name:nil] secondaryTensor:[g additionWithPrimaryTensor:[g additionWithPrimaryTensor:[g squareWithTensor:dy1 name:nil] secondaryTensor:[g squareWithTensor:dz1 name:nil] name:nil] secondaryTensor:ceps name:nil] name:nil];
    MPSGraphTensor *tT = [g multiplicationWithPrimaryTensor:[g subtractionWithPrimaryTensor:tt1 secondaryTensor:tt2 name:nil] secondaryTensor:c2pi name:@"T"];

    // RHS [N, C]
    MPSGraphTensor *al = [g reshapeTensor:[g sliceTensor:tcond dimension:1 start:0 length:1 name:nil] withShape:@[@1, @(C)] name:nil];
    MPSGraphTensor *be = [g reshapeTensor:[g sliceTensor:tcond dimension:1 start:1 length:1 name:nil] withShape:@[@1, @(C)] name:nil];
    MPSGraphTensor *ph = [g reshapeTensor:[g sliceTensor:tcond dimension:1 start:2 length:1 name:nil] withShape:@[@1, @(C)] name:nil];
    MPSGraphTensor *qh = [g reshapeTensor:[g sliceTensor:tcond dimension:1 start:3 length:1 name:nil] withShape:@[@1, @(C)] name:nil];
    MPSGraphTensor *rh = [g reshapeTensor:[g sliceTensor:tcond dimension:1 start:4 length:1 name:nil] withShape:@[@1, @(C)] name:nil];
    MPSGraphTensor *vi = [g reshapeTensor:[g sliceTensor:tcond dimension:1 start:5 length:1 name:nil] withShape:@[@1, @(C)] name:nil];
    MPSGraphTensor *vx0 = [g multiplicationWithPrimaryTensor:vi secondaryTensor:[g multiplicationWithPrimaryTensor:[g cosWithTensor:al name:nil] secondaryTensor:[g cosWithTensor:be name:nil] name:nil] name:nil];
    MPSGraphTensor *vy0 = [g negativeWithTensor:[g multiplicationWithPrimaryTensor:vi secondaryTensor:[g sinWithTensor:be name:nil] name:nil] name:nil];
    MPSGraphTensor *vz0 = [g multiplicationWithPrimaryTensor:vi secondaryTensor:[g multiplicationWithPrimaryTensor:[g sinWithTensor:al name:nil] secondaryTensor:[g cosWithTensor:be name:nil] name:nil] name:nil];
    MPSGraphTensor *c2b = [g constantWithScalar:(2.0 / s->vlm_p.b_ref) dataType:MPSDataTypeFloat32];
    MPSGraphTensor *c2c = [g constantWithScalar:(2.0 / s->vlm_p.c_ref) dataType:MPSDataTypeFloat32];
    MPSGraphTensor *ox = [g multiplicationWithPrimaryTensor:[g multiplicationWithPrimaryTensor:vi secondaryTensor:ph name:nil] secondaryTensor:c2b name:nil];
    MPSGraphTensor *oy = [g multiplicationWithPrimaryTensor:[g multiplicationWithPrimaryTensor:vi secondaryTensor:qh name:nil] secondaryTensor:c2c name:nil];
    MPSGraphTensor *oz = [g multiplicationWithPrimaryTensor:[g multiplicationWithPrimaryTensor:vi secondaryTensor:rh name:nil] secondaryTensor:c2b name:nil];
    MPSGraphTensor *vlx = [g subtractionWithPrimaryTensor:vx0 secondaryTensor:[g subtractionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:oy secondaryTensor:zc name:nil] secondaryTensor:[g multiplicationWithPrimaryTensor:oz secondaryTensor:yc name:nil] name:nil] name:nil];
    MPSGraphTensor *vly = [g subtractionWithPrimaryTensor:vy0 secondaryTensor:[g subtractionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:oz secondaryTensor:xc name:nil] secondaryTensor:[g multiplicationWithPrimaryTensor:ox secondaryTensor:zc name:nil] name:nil] name:nil];
    MPSGraphTensor *vlz = [g subtractionWithPrimaryTensor:vz0 secondaryTensor:[g subtractionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:ox secondaryTensor:yc name:nil] secondaryTensor:[g multiplicationWithPrimaryTensor:oy secondaryTensor:xc name:nil] name:nil] name:nil];
    MPSGraphTensor *tRHS = [g negativeWithTensor:[g additionWithPrimaryTensor:[g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:vlx secondaryTensor:nx name:nil] secondaryTensor:[g multiplicationWithPrimaryTensor:vly secondaryTensor:ny name:nil] name:nil] secondaryTensor:[g multiplicationWithPrimaryTensor:vlz secondaryTensor:nz name:nil] name:nil] name:@"RHS"];

    NSArray<MPSGraphTensor *> *feeds = @[tv1, tv2, tcp, tnrm, tcond];
    MPSGraphShapedType *stN3 = [[MPSGraphShapedType alloc] initWithShape:shN3 dataType:MPSDataTypeFloat32];
    MPSGraphShapedType *stC6 = [[MPSGraphShapedType alloc] initWithShape:shC6 dataType:MPSDataTypeFloat32];
    if (!avs_bundle_compile(&s->mps_b, g, feeds, @[stN3, stN3, stN3, stN3, stC6], @[tA, tT, tRHS])) {
        return 0;
    }
    NSArray<MPSGraphTensorData *> *inD = @[
        [[MPSGraphTensorData alloc] initWithMTLBuffer:s->in0 shape:shN3 dataType:MPSDataTypeFloat32],
        [[MPSGraphTensorData alloc] initWithMTLBuffer:s->in1 shape:shN3 dataType:MPSDataTypeFloat32],
        [[MPSGraphTensorData alloc] initWithMTLBuffer:s->in2 shape:shN3 dataType:MPSDataTypeFloat32],
        [[MPSGraphTensorData alloc] initWithMTLBuffer:s->in3 shape:shN3 dataType:MPSDataTypeFloat32],
        [[MPSGraphTensorData alloc] initWithMTLBuffer:s->in5 shape:shC6 dataType:MPSDataTypeFloat32],
    ];
    NSArray<MPSGraphTensorData *> *outD = @[
        [[MPSGraphTensorData alloc] initWithMTLBuffer:s->mps_A shape:@[@(N), @(N)] dataType:MPSDataTypeFloat32],
        [[MPSGraphTensorData alloc] initWithMTLBuffer:s->mps_T shape:@[@(N), @(N)] dataType:MPSDataTypeFloat32],
        [[MPSGraphTensorData alloc] initWithMTLBuffer:s->mps_rhs shape:@[@(N), @(C)] dataType:MPSDataTypeFloat32],
    ];
    avs_args_build(&s->mps_b, inD, outD, &s->mps_a);

    MPSMatrixDescriptor *dNN = [MPSMatrixDescriptor matrixDescriptorWithRows:N columns:N rowBytes:N * 4u dataType:MPSDataTypeFloat32];
    MPSMatrixDescriptor *dNC = [MPSMatrixDescriptor matrixDescriptorWithRows:N columns:C rowBytes:C * 4u dataType:MPSDataTypeFloat32];
    MPSMatrixDescriptor *dP = [MPSMatrixDescriptor matrixDescriptorWithRows:1 columns:N rowBytes:N * 4u dataType:MPSDataTypeUInt32];
    s->mA = [[MPSMatrix alloc] initWithBuffer:s->mps_A descriptor:dNN];
    s->mLU = [[MPSMatrix alloc] initWithBuffer:s->mps_LU descriptor:dNN];
    s->mT = [[MPSMatrix alloc] initWithBuffer:s->mps_T descriptor:dNN];
    s->mP = [[MPSMatrix alloc] initWithBuffer:s->mps_piv descriptor:dP];
    s->mRhs = [[MPSMatrix alloc] initWithBuffer:s->mps_rhs descriptor:dNC];
    s->mGam = [[MPSMatrix alloc] initWithBuffer:s->mps_gam descriptor:dNC];
    s->mTGam = [[MPSMatrix alloc] initWithBuffer:s->mps_tgam descriptor:dNC];
    s->mps_lu = [[MPSMatrixDecompositionLU alloc] initWithDevice:g_avs_dev rows:N columns:N];
    s->mps_solve = [[MPSMatrixSolveLU alloc] initWithDevice:g_avs_dev transpose:NO order:N numberOfRightHandSides:C];
    s->mps_mm = [[MPSMatrixMultiplication alloc] initWithDevice:g_avs_dev transposeLeft:NO transposeRight:NO resultRows:N resultColumns:C interiorColumns:N alpha:1.0 beta:0.0];
    return (s->mps_lu != nil && s->mps_solve != nil && s->mps_mm != nil);
}

static bm_status avs_base_vlm_mps(avs_state *s, avs_cand c)
{
    @autoreleasepool {
        MPSCommandBuffer *mcb =
            [MPSCommandBuffer commandBufferFromCommandQueue:g_avs_q];
        if (mcb == nil) return BM_ERR_METAL;
        @try {
            avs_encode_mps_bundle(mcb, &s->mps_b, &s->mps_a, c);
            [s->mps_lu encodeToCommandBuffer:mcb sourceMatrix:s->mA resultMatrix:s->mLU pivotIndices:s->mP status:nil];
            [s->mps_solve encodeToCommandBuffer:mcb sourceMatrix:s->mLU rightHandSideMatrix:s->mRhs pivotIndices:s->mP solutionMatrix:s->mGam];
            [s->mps_mm encodeToCommandBuffer:mcb leftMatrix:s->mT rightMatrix:s->mGam resultMatrix:s->mTGam];
        } @catch (NSException *ex) {
            (void)ex;
            return BM_ERR_METAL;
        }
        bm_status st = avs_wait_mps_cb(mcb);
        if (st != BM_OK) return st;
        avs_vlm_post_gcd(s, NULL, (const float *)s->mps_T.contents, NULL,
                         (const float *)s->mps_gam.contents,
                         (const float *)s->mps_tgam.contents, NULL,
                         (float *)s->b0.contents, (float *)s->b1.contents,
                         (float *)s->b2.contents);
        return BM_OK;
    }
}

// ---------------------------------------------------------------------------
// Baseline 2: Panel2D (MPSGraph+MPSMatrixLU, Accelerate $NEWLAPACK, GCD 10c)
// ---------------------------------------------------------------------------

static void avs_p2d_solve_one(const float *xy, float al, float mc, uint32_t N,
                              bm_aero_panel2d_comp comp, float *ws,
                              int use_acc, float *gout, float *cpout,
                              float *co_out)
{
    const uint32_t M = N + 2u;
    float *A = ws;
    float *dx = A + (size_t)M * M;
    float *dy = dx + N, *L = dy + N, *ct = L + N, *st = ct + N;
    float *px = st + N, *py = px + (N + 1u), *tx = py + (N + 1u),
          *ty = tx + (N + 1u), *W = ty + (N + 1u);
    float *rhs = W + (N + 1u), *sol = rhs + M;
    int32_t *piv = (int32_t *)(sol + M);

    float xmin = xy[0], xmax = xy[0];
    for (uint32_t i = 0u; i <= N; i++) {
        if (xy[i * 2u] < xmin) xmin = xy[i * 2u];
        if (xy[i * 2u] > xmax) xmax = xy[i * 2u];
    }
    float chord = xmax - xmin;
    for (uint32_t j = 0u; j < N; j++) {
        dx[j] = xy[(j + 1u) * 2u] - xy[j * 2u];
        dy[j] = xy[(j + 1u) * 2u + 1u] - xy[j * 2u + 1u];
        L[j] = hypotf(dx[j], dy[j]);
        ct[j] = dx[j] / L[j];
        st[j] = dy[j] / L[j];
    }
    for (uint32_t i = 0u; i <= N; i++) {
        float Tx, Ty;
        if (i == 0u) { Tx = 0.5f * dx[0]; Ty = 0.5f * dy[0]; px[0] = xy[0] + 0.25f * dx[0]; py[0] = xy[1] + 0.25f * dy[0]; }
        else if (i == N) { Tx = 0.5f * dx[N - 1u]; Ty = 0.5f * dy[N - 1u]; px[N] = xy[N * 2u] - 0.25f * dx[N - 1u]; py[N] = xy[N * 2u + 1u] - 0.25f * dy[N - 1u]; }
        else { Tx = 0.5f * (dx[i - 1u] + dx[i]); Ty = 0.5f * (dy[i - 1u] + dy[i]); px[i] = xy[i * 2u]; py[i] = xy[i * 2u + 1u]; }
        W[i] = hypotf(Tx, Ty);
        tx[i] = Tx / W[i];
        ty[i] = Ty / W[i];
    }
    memset(A, 0, (size_t)M * M * sizeof(float));
    static const float gp[3] = {0.112701665f, 0.5f, 0.887298335f};
    static const float gw[3] = {0.277777778f, 0.444444444f, 0.277777778f};
    for (uint32_t i = 0u; i <= N; i++) {
        float *Ai = A + (size_t)i * M;
        float pxi = px[i], pyi = py[i], txi = tx[i], tyi = ty[i];
        for (uint32_t j = 0u; j < N; j++) {
            if (i == 0u && j == 0u) { Ai[0] -= 0.375f; Ai[1] -= 0.125f; continue; }
            if (i == N && j == N - 1u) { Ai[N - 1u] -= 0.125f; Ai[N] -= 0.375f; continue; }
            float tj_ti = ct[j] * txi + st[j] * tyi;
            float nj_ti = (-st[j]) * txi + ct[j] * tyi;
            if (i >= 1u && i < N && (j == i || j == i - 1u)) {
                float ua = j == i ? -0.25f : 0.0f, ub = j == i ? 0.0f : -0.25f;
                float wa = j == i ? ((logf(L[j]) - 1.0f) * AVS_INV_2PI_F) : -AVS_INV_2PI_F;
                float wb = j == i ? AVS_INV_2PI_F : (-(logf(L[j]) - 1.0f) * AVS_INV_2PI_F);
                Ai[j] += ua * tj_ti + wa * nj_ti;
                Ai[j + 1u] += ub * tj_ti + wb * nj_ti;
                continue;
            }
            float rx = pxi - xy[j * 2u], ry = pyi - xy[j * 2u + 1u];
            float xi = rx * ct[j] + ry * st[j], eta = -rx * st[j] + ry * ct[j];
            float r1sq = xi * xi + eta * eta;
            float ua, ub, wa, wb;
            if (r1sq > 9.0f * L[j] * L[j]) {
                ua = ub = wa = wb = 0.0f;
                for (int q = 0; q < 3; q++) {
                    float pq = gp[q], wq = gw[q], xq = xi - L[j] * pq;
                    float ir2 = 1.0f / (xq * xq + eta * eta);
                    float uq = eta * ir2, vq = -xq * ir2, om = 1.0f - pq;
                    ua += wq * om * uq; ub += wq * pq * uq;
                    wa += wq * om * vq; wb += wq * pq * vq;
                }
                float fac = L[j] * AVS_INV_2PI_F;
                ua *= fac; ub *= fac; wa *= fac; wb *= fac;
            } else {
                float xim = xi - L[j], r2sq = xim * xim + eta * eta;
                float ell = 0.5f * logf(r2sq / r1sq);
                float beta = atan2f(eta * L[j], xi * xim + eta * eta);
                float inv2piL = AVS_INV_2PI_F / L[j];
                ub = (xi * beta + eta * ell) * inv2piL;
                wb = (L[j] + xi * ell - eta * beta) * inv2piL;
                ua = beta * AVS_INV_2PI_F - ub;
                wa = ell * AVS_INV_2PI_F - wb;
            }
            Ai[j] += ua * tj_ti + wa * nj_ti;
            Ai[j + 1u] += ub * tj_ti + wb * nj_ti;
        }
        Ai[N + 1u] = 1.0f;
    }
    for (uint32_t k = 0u; k <= N; k++) {
        double soff = 0.0;
        for (uint32_t i = 0u; i <= N; i++) if (i != k) soff += (double)W[i] * A[(size_t)i * M + k];
        A[(size_t)k * M + k] = (float)(-soff / (double)W[k]);
    }
    A[(size_t)(N + 1u) * M + 0u] = 1.0f;
    A[(size_t)(N + 1u) * M + N] = 1.0f;
    float ca = cosf(al), sa = sinf(al);
    for (uint32_t i = 0u; i <= N; i++) rhs[i] = -(ca * tx[i] + sa * ty[i]);
    rhs[N + 1u] = 0.0f;

    if (use_acc) {
        memcpy(sol, rhs, M * sizeof(float));
        __LAPACK_int m_i = (__LAPACK_int)M, one = 1, info = 0;
        char tr = 'T';
        sgetrf_(&m_i, &m_i, A, &m_i, (__LAPACK_int *)piv, &info);
        sgetrs_(&tr, &m_i, &one, A, &m_i, (__LAPACK_int *)piv, sol, &m_i, &info);
    } else {
        avs_lu_factor_f32(A, (uint32_t *)piv, M);
        avs_lu_solve_vec_f32(A, (uint32_t *)piv, rhs, sol, M);
    }
    for (uint32_t i = 0u; i <= N; i++) gout[i] = sol[i];
    double gint = 0, fx = 0, fy = 0, cm = 0;
    float beta_m = (comp != BM_AERO_COMP_INCOMP && mc > 0.0f) ? sqrtf(1.0f - mc * mc) : 1.0f;
    float m2 = mc * mc;
    for (uint32_t j = 0u; j < N; j++) {
        float vt = 0.5f * (gout[j] + gout[j + 1u]);
        float cp0 = 1.0f - vt * vt, cpv = cp0;
        if (comp == BM_AERO_COMP_PRANDTL_GLAUERT && mc > 0.0f) cpv = cp0 / beta_m;
        else if (comp == BM_AERO_COMP_KARMAN_TSIEN && mc > 0.0f) {
            float den = beta_m + (m2 / (1.0f + beta_m)) * (0.5f * cp0);
            if (den < 0.05f * beta_m) den = 0.05f * beta_m;
            cpv = cp0 / den;
        }
        cpout[j] = cpv;
        gint += (double)vt * L[j];
        double fxi = (double)cpv * dy[j], fyi = -(double)cpv * dx[j];
        fx += fxi; fy += fyi;
        double xm = 0.5 * (xy[j * 2u] + xy[(j + 1u) * 2u]);
        double ym = 0.5 * (xy[j * 2u + 1u] + xy[(j + 1u) * 2u + 1u]);
        cm += -(xm - 0.25) * fyi + ym * fxi;
    }
    double cl_c = (2.0 * gint) / chord;
    if (comp != BM_AERO_COMP_INCOMP && mc > 0.0f) cl_c /= beta_m;
    float xs = xy[0], ys = xy[1];
    for (uint32_t j = 0u; j < N; j++) {
        if (gout[j] <= 0.0f && gout[j + 1u] >= 0.0f && (gout[j + 1u] - gout[j]) > 1e-12f) {
            float f = (-gout[j]) / (gout[j + 1u] - gout[j]);
            xs = xy[j * 2u] + f * dx[j]; ys = xy[j * 2u + 1u] + f * dy[j];
            break;
        }
    }
    co_out[0] = (float)cl_c;
    co_out[1] = (float)((-fx * sa + fy * ca) / chord);
    co_out[2] = (float)(cm / (chord * chord));
    co_out[3] = xs; co_out[4] = ys;
    co_out[5] = fabsf(gout[0] + gout[N]);
    co_out[6] = 0.0f;
    co_out[7] = chord;
}

static bm_status avs_base_p2d_cpu(avs_state *s, int use_acc)
{
    const uint32_t B = s->d0, N = s->d1;
    const float *xy = (const float *)s->in0.contents;
    const float *al = (const float *)s->in1.contents;
    const float *mc = (const float *)s->in2.contents;
    float *gout = (float *)s->b0.contents;
    float *cpout = (float *)s->b1.contents;
    float *cout = (float *)s->b2.contents;
    dispatch_queue_t dq = dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
    dispatch_apply(AVS_CPU_THREADS, dq, ^(size_t part) {
        uint32_t b0 = (uint32_t)(((uint64_t)B * part) / AVS_CPU_THREADS);
        uint32_t b1 = (uint32_t)(((uint64_t)B * (part + 1u)) / AVS_CPU_THREADS);
        float *ws = (float *)((uint8_t *)s->ws_base + part * s->ws_stride);
        for (uint32_t b = b0; b < b1; b++) {
            avs_p2d_solve_one(xy + (size_t)b * (N + 1u) * 2u, al[b], mc[b], N,
                              s->p2d_p.comp, ws, use_acc,
                              gout + (size_t)b * (N + 1u),
                              cpout + (size_t)b * N, cout + (size_t)b * 8u);
        }
    });
    return BM_OK;
}

// MPSGraph + MPSMatrixLU batched Panel2D baseline: 10-core GCD assembles A/RHS
// into shared MTLBuffers, then MPSMatrixDecompositionLU + MPSMatrixSolveLU solves
// all B systems in ONE MPSCommandBuffer on GPU! (Plus MPSGraph Cp/Cl postprocess!)
static int avs_build_mps_p2d(avs_state *s)
{
    const uint32_t B = s->d0, N = s->d1, M = N + 2u;
    uint64_t mm_bytes = (uint64_t)B * M * M * 4ull;
    if (mm_bytes > (256ull << 20)) return 0;
    s->mps_A = avs_alloc_shared((size_t)mm_bytes);
    s->mps_LU = avs_alloc_shared((size_t)mm_bytes);
    s->mps_rhs = avs_alloc_shared((size_t)B * M * 4u);
    s->mps_gam = avs_alloc_shared((size_t)B * M * 4u);
    s->mps_piv = avs_alloc_shared((size_t)B * M * 4u);
    if (!s->mps_A || !s->mps_LU || !s->mps_rhs || !s->mps_gam || !s->mps_piv) return 0;

    // MPSGraph computes Cp from gamma_sol [B, M] & mach [B] on GPU!
    MPSGraph *g = [[MPSGraph alloc] init];
    MPSGraphTensor *tgam = [g placeholderWithShape:@[@(B), @(M)] dataType:MPSDataTypeFloat32 name:@"gam"];
    MPSGraphTensor *tmc = [g placeholderWithShape:@[@(B), @1] dataType:MPSDataTypeFloat32 name:@"mc"];
    MPSGraphTensor *g0 = [g sliceTensor:tgam dimension:1 start:0 length:N name:nil];
    MPSGraphTensor *g1 = [g sliceTensor:tgam dimension:1 start:1 length:N name:nil];
    MPSGraphTensor *vt = [g multiplicationWithPrimaryTensor:[g constantWithScalar:0.5 dataType:MPSDataTypeFloat32] secondaryTensor:[g additionWithPrimaryTensor:g0 secondaryTensor:g1 name:nil] name:nil];
    MPSGraphTensor *c1 = [g constantWithScalar:1.0 dataType:MPSDataTypeFloat32];
    MPSGraphTensor *cp0 = [g subtractionWithPrimaryTensor:c1 secondaryTensor:[g squareWithTensor:vt name:nil] name:nil];
    MPSGraphTensor *m2 = [g squareWithTensor:tmc name:nil];
    MPSGraphTensor *beta = [g squareRootWithTensor:[g subtractionWithPrimaryTensor:c1 secondaryTensor:m2 name:nil] name:nil];
    MPSGraphTensor *den = [g maximumWithPrimaryTensor:[g additionWithPrimaryTensor:beta secondaryTensor:[g multiplicationWithPrimaryTensor:[g divisionWithPrimaryTensor:m2 secondaryTensor:[g additionWithPrimaryTensor:c1 secondaryTensor:beta name:nil] name:nil] secondaryTensor:[g multiplicationWithPrimaryTensor:[g constantWithScalar:0.5 dataType:MPSDataTypeFloat32] secondaryTensor:cp0 name:nil] name:nil] name:nil] secondaryTensor:[g multiplicationWithPrimaryTensor:[g constantWithScalar:0.05 dataType:MPSDataTypeFloat32] secondaryTensor:beta name:nil] name:nil];
    MPSGraphTensor *tcp = [g divisionWithPrimaryTensor:cp0 secondaryTensor:den name:@"cp"];
    MPSGraphShapedType *stG = [[MPSGraphShapedType alloc] initWithShape:@[@(B), @(M)] dataType:MPSDataTypeFloat32];
    MPSGraphShapedType *stM = [[MPSGraphShapedType alloc] initWithShape:@[@(B), @1] dataType:MPSDataTypeFloat32];
    if (!avs_bundle_compile(&s->mps_b, g, @[tgam, tmc], @[stG, stM], @[tcp])) return 0;
    avs_args_build(&s->mps_b, @[
        [[MPSGraphTensorData alloc] initWithMTLBuffer:s->mps_gam shape:@[@(B), @(M)] dataType:MPSDataTypeFloat32],
        [[MPSGraphTensorData alloc] initWithMTLBuffer:s->in2 shape:@[@(B), @1] dataType:MPSDataTypeFloat32],
    ], @[
        [[MPSGraphTensorData alloc] initWithMTLBuffer:s->b1 shape:@[@(B), @(N)] dataType:MPSDataTypeFloat32],
    ], &s->mps_a);
    s->mps_lu = [[MPSMatrixDecompositionLU alloc] initWithDevice:g_avs_dev rows:M columns:M];
    s->mps_solve = [[MPSMatrixSolveLU alloc] initWithDevice:g_avs_dev transpose:NO order:M numberOfRightHandSides:1];
    return (s->mps_lu != nil && s->mps_solve != nil);
}

static bm_status avs_base_p2d_mps(avs_state *s, avs_cand c)
{
    const uint32_t B = s->d0, N = s->d1, M = N + 2u;
    const float *xy_all = (const float *)s->in0.contents;
    const float *al_all = (const float *)s->in1.contents;
    const float *mc_all = (const float *)s->in2.contents;
    float *A_all = (float *)s->mps_A.contents;
    float *R_all = (float *)s->mps_rhs.contents;

    // 10-core GCD builds batched A_all and R_all
    dispatch_queue_t dq = dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
    dispatch_apply(AVS_CPU_THREADS, dq, ^(size_t part) {
        uint32_t b0 = (uint32_t)(((uint64_t)B * part) / AVS_CPU_THREADS);
        uint32_t b1 = (uint32_t)(((uint64_t)B * (part + 1u)) / AVS_CPU_THREADS);
        float *ws = (float *)((uint8_t *)s->ws_base + part * s->ws_stride);
        float *dx = ws, *dy = dx + N, *L = dy + N, *ct = L + N, *st = ct + N;
        float *px = st + N, *py = px + (N + 1u), *tx = py + (N + 1u),
              *ty = tx + (N + 1u), *W = ty + (N + 1u);
        static const float gp[3] = {0.112701665f, 0.5f, 0.887298335f};
        static const float gw[3] = {0.277777778f, 0.444444444f, 0.277777778f};
        for (uint32_t b = b0; b < b1; b++) {
            const float *xy = xy_all + (size_t)b * (N + 1u) * 2u;
            float *A = A_all + (size_t)b * M * M;
            float *rhs = R_all + (size_t)b * M;
            for (uint32_t j = 0u; j < N; j++) {
                dx[j] = xy[(j + 1u) * 2u] - xy[j * 2u];
                dy[j] = xy[(j + 1u) * 2u + 1u] - xy[j * 2u + 1u];
                L[j] = hypotf(dx[j], dy[j]); ct[j] = dx[j] / L[j]; st[j] = dy[j] / L[j];
            }
            for (uint32_t i = 0u; i <= N; i++) {
                float Tx = i == 0u ? 0.5f * dx[0] : (i == N ? 0.5f * dx[N - 1u] : 0.5f * (dx[i - 1u] + dx[i]));
                float Ty = i == 0u ? 0.5f * dy[0] : (i == N ? 0.5f * dy[N - 1u] : 0.5f * (dy[i - 1u] + dy[i]));
                px[i] = i == 0u ? (xy[0] + 0.25f * dx[0]) : (i == N ? (xy[N * 2u] - 0.25f * dx[N - 1u]) : xy[i * 2u]);
                py[i] = i == 0u ? (xy[1] + 0.25f * dy[0]) : (i == N ? (xy[N * 2u + 1u] - 0.25f * dy[N - 1u]) : xy[i * 2u + 1u]);
                W[i] = hypotf(Tx, Ty); tx[i] = Tx / W[i]; ty[i] = Ty / W[i];
            }
            memset(A, 0, (size_t)M * M * sizeof(float));
            for (uint32_t i = 0u; i <= N; i++) {
                float *Ai = A + (size_t)i * M;
                for (uint32_t j = 0u; j < N; j++) {
                    if (i == 0u && j == 0u) { Ai[0] -= 0.375f; Ai[1] -= 0.125f; continue; }
                    if (i == N && j == N - 1u) { Ai[N - 1u] -= 0.125f; Ai[N] -= 0.375f; continue; }
                    float tj_ti = ct[j] * tx[i] + st[j] * ty[i], nj_ti = (-st[j]) * tx[i] + ct[j] * ty[i];
                    if (i >= 1u && i < N && (j == i || j == i - 1u)) {
                        float ua = j == i ? -0.25f : 0.0f, ub = j == i ? 0.0f : -0.25f;
                        float wa = j == i ? ((logf(L[j]) - 1.0f) * AVS_INV_2PI_F) : -AVS_INV_2PI_F;
                        float wb = j == i ? AVS_INV_2PI_F : (-(logf(L[j]) - 1.0f) * AVS_INV_2PI_F);
                        Ai[j] += ua * tj_ti + wa * nj_ti; Ai[j + 1u] += ub * tj_ti + wb * nj_ti; continue;
                    }
                    float rx = px[i] - xy[j * 2u], ry = py[i] - xy[j * 2u + 1u];
                    float xi = rx * ct[j] + ry * st[j], eta = -rx * st[j] + ry * ct[j];
                    float r1sq = xi * xi + eta * eta, ua = 0, ub = 0, wa = 0, wb = 0;
                    if (r1sq > 9.0f * L[j] * L[j]) {
                        for (int q = 0; q < 3; q++) {
                            float pq = gp[q], wq = gw[q], xq = xi - L[j] * pq, ir2 = 1.0f / (xq * xq + eta * eta);
                            float uq = eta * ir2, vq = -xq * ir2, om = 1.0f - pq;
                            ua += wq * om * uq; ub += wq * pq * uq; wa += wq * om * vq; wb += wq * pq * vq;
                        }
                        float fac = L[j] * AVS_INV_2PI_F; ua *= fac; ub *= fac; wa *= fac; wb *= fac;
                    } else {
                        float xim = xi - L[j], ell = 0.5f * logf((xim * xim + eta * eta) / r1sq);
                        float beta = atan2f(eta * L[j], xi * xim + eta * eta), inv2piL = AVS_INV_2PI_F / L[j];
                        ub = (xi * beta + eta * ell) * inv2piL; wb = (L[j] + xi * ell - eta * beta) * inv2piL;
                        ua = beta * AVS_INV_2PI_F - ub; wa = ell * AVS_INV_2PI_F - wb;
                    }
                    Ai[j] += ua * tj_ti + wa * nj_ti; Ai[j + 1u] += ub * tj_ti + wb * nj_ti;
                }
                Ai[N + 1u] = 1.0f;
            }
            for (uint32_t k = 0u; k <= N; k++) {
                double soff = 0; for (uint32_t i = 0u; i <= N; i++) if (i != k) soff += (double)W[i] * A[(size_t)i * M + k];
                A[(size_t)k * M + k] = (float)(-soff / W[k]);
            }
            A[(size_t)(N + 1u) * M] = 1.0f; A[(size_t)(N + 1u) * M + N] = 1.0f;
            float ca = cosf(al_all[b]), sa = sinf(al_all[b]);
            for (uint32_t i = 0u; i <= N; i++) rhs[i] = -(ca * tx[i] + sa * ty[i]);
            rhs[N + 1u] = 0.0f;
        }
    });

    @autoreleasepool {
        MPSCommandBuffer *mcb = [MPSCommandBuffer commandBufferFromCommandQueue:g_avs_q];
        if (mcb == nil) return BM_ERR_METAL;
        MPSMatrixDescriptor *dMM = [MPSMatrixDescriptor matrixDescriptorWithRows:M columns:M rowBytes:M * 4u dataType:MPSDataTypeFloat32];
        MPSMatrixDescriptor *dM1 = [MPSMatrixDescriptor matrixDescriptorWithRows:M columns:1 rowBytes:4u dataType:MPSDataTypeFloat32];
        MPSMatrixDescriptor *dP = [MPSMatrixDescriptor matrixDescriptorWithRows:1 columns:M rowBytes:M * 4u dataType:MPSDataTypeUInt32];
        @try {
            for (uint32_t b = 0u; b < B; b++) {
                MPSMatrix *mA = [[MPSMatrix alloc] initWithBuffer:s->mps_A offset:(size_t)b * M * M * 4u descriptor:dMM];
                MPSMatrix *mLU = [[MPSMatrix alloc] initWithBuffer:s->mps_LU offset:(size_t)b * M * M * 4u descriptor:dMM];
                MPSMatrix *mP = [[MPSMatrix alloc] initWithBuffer:s->mps_piv offset:(size_t)b * M * 4u descriptor:dP];
                MPSMatrix *mR = [[MPSMatrix alloc] initWithBuffer:s->mps_rhs offset:(size_t)b * M * 4u descriptor:dM1];
                MPSMatrix *mG = [[MPSMatrix alloc] initWithBuffer:s->mps_gam offset:(size_t)b * M * 4u descriptor:dM1];
                [s->mps_lu encodeToCommandBuffer:mcb sourceMatrix:mA resultMatrix:mLU pivotIndices:mP status:nil];
                [s->mps_solve encodeToCommandBuffer:mcb sourceMatrix:mLU rightHandSideMatrix:mR pivotIndices:mP solutionMatrix:mG];
            }
            avs_encode_mps_bundle(mcb, &s->mps_b, &s->mps_a, c);
        } @catch (NSException *ex) {
            (void)ex;
            return BM_ERR_METAL;
        }
        bm_status st = avs_wait_mps_cb(mcb);
        if (st != BM_OK) return st;
    }

    // Copy gamma & integrate Cl/Cm on 10-core GCD
    const float *sol_all = (const float *)s->mps_gam.contents;
    const float *cp_all = (const float *)s->b1.contents;
    float *g_out = (float *)s->b0.contents;
    float *co_all = (float *)s->b2.contents;
    dispatch_apply(AVS_CPU_THREADS, dq, ^(size_t part) {
        uint32_t b0 = (uint32_t)(((uint64_t)B * part) / AVS_CPU_THREADS);
        uint32_t b1 = (uint32_t)(((uint64_t)B * (part + 1u)) / AVS_CPU_THREADS);
        for (uint32_t b = b0; b < b1; b++) {
            const float *xy = xy_all + (size_t)b * (N + 1u) * 2u;
            const float *sol = sol_all + (size_t)b * M;
            const float *cpv = cp_all + (size_t)b * N;
            float *go = g_out + (size_t)b * (N + 1u);
            memcpy(go, sol, (N + 1u) * sizeof(float));
            float xmin = xy[0], xmax = xy[0];
            for (uint32_t i = 0u; i <= N; i++) {
                if (xy[i * 2u] < xmin) xmin = xy[i * 2u];
                if (xy[i * 2u] > xmax) xmax = xy[i * 2u];
            }
            float chord = xmax - xmin, ca = cosf(al_all[b]), sa = sinf(al_all[b]);
            float beta_m = sqrtf(1.0f - mc_all[b] * mc_all[b]);
            double gint = 0, fx = 0, fy = 0, cm = 0;
            for (uint32_t j = 0u; j < N; j++) {
                float dxj = xy[(j + 1u) * 2u] - xy[j * 2u], dyj = xy[(j + 1u) * 2u + 1u] - xy[j * 2u + 1u];
                gint += 0.5 * (go[j] + go[j + 1u]) * hypotf(dxj, dyj);
                double fxi = (double)cpv[j] * dyj, fyi = -(double)cpv[j] * dxj;
                fx += fxi; fy += fyi;
                double xm = 0.5 * (xy[j * 2u] + xy[(j + 1u) * 2u]), ym = 0.5 * (xy[j * 2u + 1u] + xy[(j + 1u) * 2u + 1u]);
                cm += -(xm - 0.25) * fyi + ym * fxi;
            }
            float xs = xy[0], ys = xy[1];
            for (uint32_t j = 0u; j < N; j++) {
                if (go[j] <= 0.0f && go[j + 1u] >= 0.0f && (go[j + 1u] - go[j]) > 1e-12f) {
                    float f = (-go[j]) / (go[j + 1u] - go[j]);
                    xs = xy[j * 2u] + f * (xy[(j + 1u) * 2u] - xy[j * 2u]);
                    ys = xy[j * 2u + 1u] + f * (xy[(j + 1u) * 2u + 1u] - xy[j * 2u + 1u]);
                    break;
                }
            }
            float *co = co_all + (size_t)b * 8u;
            co[0] = (float)((2.0 * gint) / (chord * beta_m));
            co[1] = (float)((-fx * sa + fy * ca) / chord);
            co[2] = (float)(cm / (chord * chord));
            co[3] = xs; co[4] = ys; co[5] = fabsf(go[0] + go[N]); co[6] = 0.0f; co[7] = chord;
        }
    });
    return BM_OK;
}


// ---------------------------------------------------------------------------
// Baseline 3: Integral BL (Accelerate vForce + 10-core GCD, 10-core GCD)
// ---------------------------------------------------------------------------

static inline float avs_bl_H(float lam)
{
    return lam >= 0.0f ? (2.591f - 3.75f * lam + 5.24f * lam * lam)
                       : (0.0731f / (0.14f + lam) + 2.06885714f);
}

static inline float avs_bl_l(float lam)
{
    return lam >= 0.0f ? (0.2205f + 1.57f * lam - 1.8f * lam * lam)
                       : (0.2205f + 1.402f * lam + (0.018f * lam) / (0.107f + lam));
}

static inline float avs_bl_H1(float h)
{
    float hc = h < 1.12f ? 1.12f : h;
    return hc <= 1.6f ? (3.3f + 0.8234f * powf(hc - 1.1f, -1.287f))
                      : (3.3f + 1.5501f * powf(hc - 0.6778f, -3.064f));
}

static inline float avs_bl_cf_turb(float h, float re_th)
{
    float rt = re_th < 10.0f ? 10.0f : re_th;
    return 0.246f * expf(-1.5611525f * h) * powf(rt, -0.268f);
}

static inline float avs_bl_invH1(float h1)
{
    const float h1_mid = 5.3085426f;
    float d = h1 - 3.3f;
    if (d < 0.05f) d = 0.05f;
    if (h1 >= h1_mid) return 1.1f + 0.8598916f * powf(d, -0.77700078f);
    return 0.6778f + 1.1585850f * powf(d, -0.32637076f);
}

static inline void avs_bl_head_rhs(float th, float z, float u, float duds,
                                   float re, float *dth, float *dz)
{
    float thc = th < 1e-9f ? 1e-9f : th;
    float uc = u < 1e-9f ? 1e-9f : u;
    float h1 = z / (uc * thc);
    float h = avs_bl_invH1(h1);
    float cf = avs_bl_cf_turb(h, re * uc * thc);
    *dth = 0.5f * cf - ((h + 2.0f) * thc / uc) * duds;
    float d = h1 - 3.0f;
    if (d < 0.05f) d = 0.05f;
    *dz = uc * (0.0306f * powf(d, -0.6169f));
}

static void avs_bl_march_one(const float *sa, const float *ue, float re,
                             uint32_t S, float h_sep, float *tho, float *ho,
                             float *cfo, float *smo, const float *u5_pre,
                             const float *rtr_pre)
{
    float umax = ue[0];
    for (uint32_t k = 1u; k < S; k++) if (ue[k] > umax) umax = ue[k];
    float du0 = (ue[1] - ue[0]) / (sa[1] - sa[0]);
    float th2 = ue[0] <= 1e-7f * umax
                    ? (0.075f / (re * (du0 > 1e-6f ? du0 : 1e-6f)))
                    : ((0.44105f * (sa[0] > 1e-12f ? sa[0] : 1e-12f)) / (re * ue[0]));
    if (th2 < 1e-24f) th2 = 1e-24f;
    float th = sqrtf(th2);
    float lam0 = re * th2 * du0;
    float lam0c = lam0 < -0.09f ? -0.09f : (lam0 > 0.25f ? 0.25f : lam0);
    float h = avs_bl_H(lam0c);
    float re_th0 = re * ue[0] * th;
    float cf = ue[0] > 0.0f ? (2.0f * avs_bl_l(lam0c)) / (re_th0 > 1e-6f ? re_th0 : 1e-6f) : 0.0f;
    tho[0] = th; ho[0] = h; cfo[0] = cf;
    float u0h = ue[0] / umax, u0h2 = u0h * u0h;
    double integ = ((double)th2 * (double)re * (double)umax * (double)(u0h2 * u0h2 * u0h2)) / 0.44105;
    float y2 = 0.0f, s_tr = sa[S - 1u], s_sep = sa[S - 1u];
    double cf_int = 0.0;
    int turb = 0, sep = 0, lam_sep = 0;

    for (uint32_t k = 1u; k < S; k++) {
        float ds = sa[k] - sa[k - 1u], ua = ue[k - 1u], ub = ue[k], du = (ub - ua) / ds;
        float cf_prev = cfo[k - 1u];
        if (!turb) {
            float ha = ua / umax, hb = ub / umax;
            float ha2 = ha * ha, hb2 = hb * hb, ha3 = ha2 * ha, hb3 = hb2 * hb;
            float ha4 = ha2 * ha2, hb4 = hb2 * hb2;
            float ha5 = u5_pre ? u5_pre[k - 1u] : (ha4 * ha);
            float hb5 = u5_pre ? u5_pre[k] : (hb4 * hb);
            integ += ((double)ds * ((double)ha5 + ha4 * hb + ha3 * hb2 + ha2 * hb3 + ha * hb4 + hb5)) / 6.0;
            float hb6 = hb3 * hb3;
            th2 = (float)((0.44105 * integ) / ((double)re * (double)umax * (double)(hb6 > 1e-30f ? hb6 : 1e-30f)));
            if (th2 < 1e-24f) th2 = 1e-24f;
            th = sqrtf(th2);
            float lam = re * th2 * du;
            if (lam <= -0.09f && !sep) { sep = 1; lam_sep = 1; s_sep = sa[k]; }
            float lamc = lam < -0.09f ? -0.09f : (lam > 0.25f ? 0.25f : lam);
            h = avs_bl_H(lamc);
            float re_th = re * ub * th;
            cf = (2.0f * avs_bl_l(lamc)) / (re_th > 1e-6f ? re_th : 1e-6f);
            float ds_tot = sa[k] - sa[0];
            float re_s = re * ub * (ds_tot > 1e-12f ? ds_tot : 1e-12f);
            float rtr = rtr_pre ? rtr_pre[k] : (1.174f * (1.0f + 22400.0f / re_s) * powf(re_s, 0.46f));
            if (re_th >= rtr) {
                turb = 1; s_tr = sa[k];
                float ht = h - 1.1f;
                if (ht < 1.25f) ht = 1.25f;
                if (ht > 1.65f) ht = 1.65f;
                h = ht; y2 = ub * th * avs_bl_H1(h);
                cf = avs_bl_cf_turb(h, re_th);
            }
        } else {
            float um = 0.5f * (ua + ub);
            float k1t, k1z, k2t, k2z, k3t, k3z, k4t, k4z;
            avs_bl_head_rhs(th, y2, ua, du, re, &k1t, &k1z);
            avs_bl_head_rhs(th + 0.5f * ds * k1t, y2 + 0.5f * ds * k1z, um, du, re, &k2t, &k2z);
            avs_bl_head_rhs(th + 0.5f * ds * k2t, y2 + 0.5f * ds * k2z, um, du, re, &k3t, &k3z);
            avs_bl_head_rhs(th + ds * k3t, y2 + ds * k3z, ub, du, re, &k4t, &k4z);
            th += (ds / 6.0f) * (k1t + 2.0f * k2t + 2.0f * k3t + k4t);
            y2 += (ds / 6.0f) * (k1z + 2.0f * k2z + 2.0f * k3z + k4z);
            if (th < 1e-9f) th = 1e-9f;
            float ubc = ub > 1e-9f ? ub : 1e-9f;
            if (y2 < 3.05f * ubc * th) y2 = 3.05f * ubc * th;
            float h1 = y2 / (ubc * th);
            h = avs_bl_invH1(h1);
            cf = avs_bl_cf_turb(h, re * ubc * th);
            if (!sep && h >= h_sep) { sep = 1; s_sep = sa[k]; }
        }
        tho[k] = th; ho[k] = h; cfo[k] = cf;
        cf_int += 0.5 * (double)(cf_prev + cf) * (double)ds;
    }
    float ue_te = ue[S - 1u], h_te = ho[S - 1u], th_te = tho[S - 1u];
    float cd_sy = 2.0f * th_te * powf(ue_te, 0.5f * (h_te + 5.0f));
    smo[0] = cd_sy; smo[1] = s_tr; smo[2] = s_sep; smo[3] = (float)cf_int;
    smo[4] = th_te; smo[5] = h_te;
    smo[6] = turb ? (sep ? 3.0f : 2.0f) : (lam_sep ? 1.0f : 0.0f);
    smo[7] = sep ? 1.0f : 0.0f;
}

static bm_status avs_base_bl_cpu(avs_state *s, int use_vf)
{
    const uint32_t B = s->d0, S = s->d1;
    const float *sa = (const float *)s->in0.contents;
    const float *ue = (const float *)s->in1.contents;
    const float *re = (const float *)s->in2.contents;
    float *tho = (float *)s->b0.contents, *ho = (float *)s->b1.contents;
    float *cfo = (float *)s->b2.contents, *smo = (float *)s->b3.contents;
    dispatch_queue_t dq = dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
    dispatch_apply(AVS_CPU_THREADS, dq, ^(size_t part) {
        uint32_t b0 = (uint32_t)(((uint64_t)B * part) / AVS_CPU_THREADS);
        uint32_t b1 = (uint32_t)(((uint64_t)B * (part + 1u)) / AVS_CPU_THREADS);
        float *ws = (float *)((uint8_t *)s->ws_base + part * s->ws_stride);
        float *u5 = ws, *rtr = ws + S, *res_b = rtr + S, *exp_b = res_b + S;
        int n_i = (int)S;
        for (uint32_t b = b0; b < b1; b++) {
            const float *sb = sa + (size_t)b * S, *ub = ue + (size_t)b * S;
            if (use_vf) {
                float umax = 0.0f;
                vDSP_maxv(ub, 1, &umax, S);
                float inv_um = 1.0f / umax;
                vDSP_vsmul(ub, 1, &inv_um, u5, 1, S);
                float s0 = sb[0], reb = re[b];
                for (uint32_t k = 0u; k < S; k++) {
                    float dt = sb[k] - s0;
                    float rs = reb * ub[k] * (dt > 1e-12f ? dt : 1e-12f);
                    res_b[k] = rs;
                    exp_b[k] = 0.46f;
                }
                vvpowf(rtr, exp_b, res_b, &n_i);
                for (uint32_t k = 0u; k < S; k++) {
                    float u = u5[k], u2 = u * u;
                    u5[k] = u2 * u2 * u;
                    rtr[k] *= 1.174f * (1.0f + 22400.0f / res_b[k]);
                }
            }
            avs_bl_march_one(sb, ub, re[b], S, 2.4f, tho + (size_t)b * S,
                             ho + (size_t)b * S, cfo + (size_t)b * S,
                             smo + (size_t)b * 8u, use_vf ? u5 : NULL,
                             use_vf ? rtr : NULL);
        }
    });
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Baseline 4: Lifting-Line (Accelerate $NEWLAPACK+cblas + 10c GCD, 10c GCD)
// ---------------------------------------------------------------------------

static inline void avs_ll_polar(float ae, float a0, float al0, float sk,
                                float cd0, float cd2, float *cl_o, float *dcl_o,
                                float *cd_o)
{
    float da = ae - al0;
    if (sk == 0.0f) {
        float cl = a0 * da; *cl_o = cl; *dcl_o = a0; *cd_o = cd0 + cd2 * cl * cl; return;
    }
    float inv_s2 = 1.0f / (0.22f * 0.22f), da2 = da * da, den = 1.0f + da2 * inv_s2;
    float cl = a0 * da - sk * (da2 * da) / den;
    *cl_o = cl;
    *dcl_o = a0 - sk * ((3.0f * da2 * den - 2.0f * da2 * da2 * inv_s2) / (den * den));
    *cd_o = cd0 + cd2 * cl * cl;
}

static bm_status avs_base_ll_cpu(avs_state *s, int use_acc)
{
    const uint32_t B = s->d0, M = s->d1;
    const float *chord = (const float *)s->in0.contents;
    const float *twist = (const float *)s->in1.contents;
    const float *wcfg = (const float *)s->in2.contents;
    float *gout = (float *)s->b0.contents, *wout = (float *)s->b1.contents;
    const float *S_mat = s->aux0, *sin_th = s->aux1;
    const uint32_t max_it = s->ll_p.max_iters;
    const float tol = s->ll_p.tol;

    dispatch_queue_t dq = dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
    dispatch_apply(AVS_CPU_THREADS, dq, ^(size_t part) {
        uint32_t b0 = (uint32_t)(((uint64_t)B * part) / AVS_CPU_THREADS);
        uint32_t b1 = (uint32_t)(((uint64_t)B * (part + 1u)) / AVS_CPU_THREADS);
        float *ws = (float *)((uint8_t *)s->ws_base + part * s->ws_stride);
        float *J = ws, *An = J + (size_t)M * M, *dA = An + M, *At = dA + M;
        float *F = At + M, *dcl = F + M, *sgv = dcl + M, *saiv = sgv + M;
        float *nAn = saiv + M;
        int32_t *piv = (int32_t *)(nAn + M);
        for (uint32_t b = b0; b < b1; b++) {
            const float *ch = chord + (size_t)b * M, *tw = twist + (size_t)b * M;
            const float *cg = wcfg + (size_t)b * 8u;
            float span = cg[0], vinf = cg[1], al = cg[2], a0 = cg[3], al0 = cg[4];
            float sk = cg[5], cd0 = cg[6], cd2 = cg[7];
            float sq = 0.0f;
            for (uint32_t k = 0u; k < M; k++) sq += ch[k] * sin_th[k];
            float sref = (AVS_PI_F * span / (2.0f * (float)(M + 1u))) * sq;
            float ar = (span * span) / sref;
            memset(An, 0, M * sizeof(float));
            An[0] = (a0 * (al - al0)) / (AVS_PI_F * ar + a0);
            float mres = 0.0f;
            uint32_t it_u = 0u;
            for (uint32_t it = 0u; it < max_it; it++) {
                if (use_acc) {
                    for (uint32_t n = 0u; n < M; n++) nAn[n] = (float)(n + 1u) * An[n];
                    cblas_sgemv(CblasRowMajor, CblasNoTrans, (int)M, (int)M, 1.0f, S_mat, (int)M, An, 1, 0.0f, sgv, 1);
                    cblas_sgemv(CblasRowMajor, CblasNoTrans, (int)M, (int)M, 1.0f, S_mat, (int)M, nAn, 1, 0.0f, saiv, 1);
                } else {
                    for (uint32_t k = 0u; k < M; k++) {
                        const float *Sk = S_mat + (size_t)k * M;
                        float s0 = 0, s1 = 0;
                        for (uint32_t n = 0u; n < M; n++) { float v = Sk[n] * An[n]; s0 += v; s1 += (float)(n + 1u) * v; }
                        sgv[k] = s0; saiv[k] = s1;
                    }
                }
                mres = 0.0f;
                for (uint32_t k = 0u; k < M; k++) {
                    float clv, dv, cdv;
                    avs_ll_polar(al + tw[k] - saiv[k] / sin_th[k], a0, al0, sk, cd0, cd2, &clv, &dv, &cdv);
                    float fk = ((4.0f * span * sin_th[k]) / ch[k]) * sgv[k] - sin_th[k] * clv;
                    F[k] = fk; dcl[k] = dv;
                    if (fabsf(fk) > mres) mres = fabsf(fk);
                }
                if (mres <= tol) { it_u = it; break; }
                for (uint32_t k = 0u; k < M; k++) {
                    float mu = (4.0f * span * sin_th[k]) / ch[k], dk = dcl[k];
                    const float *Sk = S_mat + (size_t)k * M;
                    float *Jk = J + (size_t)k * M;
                    for (uint32_t n = 0u; n < M; n++) Jk[n] = (mu + dk * (float)(n + 1u)) * Sk[n];
                    dA[k] = -F[k];
                }
                if (use_acc) {
                    __LAPACK_int mi = (__LAPACK_int)M, one = 1, info = 0; char tr = 'T';
                    sgetrf_(&mi, &mi, J, &mi, (__LAPACK_int *)piv, &info);
                    sgetrs_(&tr, &mi, &one, J, &mi, (__LAPACK_int *)piv, dA, &mi, &info);
                } else {
                    avs_lu_factor_f32(J, (uint32_t *)piv, M);
                    avs_lu_solve_vec_f32(J, (uint32_t *)piv, dA, F, M);
                    memcpy(dA, F, M * sizeof(float));
                }
                float step = 1.0f;
                for (int ls = 0; ls < 5; ls++) {
                    for (uint32_t n = 0u; n < M; n++) At[n] = An[n] + step * dA[n];
                    float tres = 0.0f;
                    for (uint32_t k = 0u; k < M; k++) {
                        const float *Sk = S_mat + (size_t)k * M;
                        float s0 = 0, s1 = 0;
                        for (uint32_t n = 0u; n < M; n++) { float v = Sk[n] * At[n]; s0 += v; s1 += (float)(n + 1u) * v; }
                        float clt, dt, cdt;
                        avs_ll_polar(al + tw[k] - s1 / sin_th[k], a0, al0, sk, cd0, cd2, &clt, &dt, &cdt);
                        float fk = ((4.0f * span * sin_th[k]) / ch[k]) * s0 - sin_th[k] * clt;
                        if (fabsf(fk) > tres) tres = fabsf(fk);
                    }
                    if (tres < mres || ls == 4) { memcpy(An, At, M * sizeof(float)); mres = tres; break; }
                    step *= 0.5f;
                }
                it_u = it + 1u;
                if (mres <= tol) break;
            }
            float *gb = gout + (size_t)b * M;
            double cdv_s = 0, na2 = 0;
            for (uint32_t k = 0u; k < M; k++) {
                const float *Sk = S_mat + (size_t)k * M;
                float s0 = 0, s1 = 0;
                for (uint32_t n = 0u; n < M; n++) { float v = Sk[n] * An[n]; s0 += v; s1 += (float)(n + 1u) * v; }
                float clv, dv, cdv;
                avs_ll_polar(al + tw[k] - s1 / sin_th[k], a0, al0, sk, cd0, cd2, &clv, &dv, &cdv);
                gb[k] = 2.0f * span * vinf * s0;
                cdv_s += (double)cdv * ch[k] * sin_th[k];
                na2 += (double)(k + 1u) * An[k] * An[k];
            }
            float *wo = wout + (size_t)b * 8u;
            wo[0] = AVS_PI_F * ar * An[0];
            wo[1] = (float)(AVS_PI * ar * na2);
            wo[2] = (float)((AVS_PI * span / (2.0 * (double)(M + 1u) * sref)) * cdv_s);
            wo[3] = na2 > 1e-18 ? (float)((An[0] * An[0]) / na2) : 0.0f;
            wo[4] = ar; wo[5] = sref; wo[6] = mres; wo[7] = (float)it_u;
        }
    });
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Baseline 5: BEMT (Accelerate vForce + 10-core GCD, 10-core GCD)
// ---------------------------------------------------------------------------

static inline void avs_bemt_eval(float phi, float r, float sig, float th,
                                 float cl0, float cla, float cd0, float cd2,
                                 float vinf, float om, float rhub, float rtip,
                                 float *R_o, float *a_o, float *ap_o,
                                 float *cn_o, float *ct_o)
{
    float sp = sinf(phi), cp = cosf(phi);
    float ft = (1.5f * (rtip - r)) / (r * sp);
    if (ft > 50.0f) ft = 50.0f;
    float et = expf(-ft); if (et > 1.0f) et = 1.0f;
    float fh = (1.5f * (r - rhub)) / (rhub * sp);
    if (fh > 50.0f) fh = 50.0f;
    float eh = expf(-fh); if (eh > 1.0f) eh = 1.0f;
    float F = (2.0f / AVS_PI_F) * acosf(et) * (2.0f / AVS_PI_F) * acosf(eh);
    if (F < 1e-4f) F = 1e-4f;
    float cl = cl0 + cla * (phi - th), dc = cl - cl0, cd = cd0 + cd2 * dc * dc;
    float cn = cl * cp + cd * sp, ct = cl * sp - cd * cp;
    float kap = (sig * cn) / (4.0f * F * sp * sp);
    float kapp = (sig * ct) / (4.0f * F * sp * cp);
    float a;
    if (kap < 0.0f) a = kap / (1.0f - kap);
    else if (kap <= 2.0f / 3.0f) a = kap / (1.0f + kap);
    else {
        float g1 = 2.0f * F * kap - (10.0f / 9.0f - F);
        float g2 = 2.0f * F * kap - F * (4.0f / 3.0f - F);
        float g3 = 2.0f * F * kap - (25.0f / 9.0f - 2.0f * F);
        float sq = sqrtf(g2 > 0.0f ? g2 : 0.0f);
        a = fabsf(g3) < 1e-6f ? (1.0f - 1.0f / (2.0f * (sq > 1e-6f ? sq : 1e-6f))) : ((g1 - sq) / g3);
        if (a > 0.999f) a = 0.999f;
    }
    float ap = kapp < 0.95f ? (kapp / (1.0f - kapp)) : 19.0f;
    if (ap < -0.95f) ap = -0.95f;
    *R_o = sp / (1.0f - a) - cp / (((om * r) / vinf) * (1.0f + ap));
    *a_o = a; *ap_o = ap; *cn_o = cn; *ct_o = ct;
}

static bm_status avs_base_bemt_cpu(avs_state *s, int use_vf)
{
    const uint32_t B = s->d0, Nr = s->d1;
    const float *blade = (const float *)s->in0.contents;
    const float *op = (const float *)s->in1.contents;
    float *phi_out = (float *)s->b0.contents, *perf_out = (float *)s->b1.contents;
    const float rhub = s->bemt_p.r_hub, rtip = s->bemt_p.r_tip, tol = s->bemt_p.tol;
    const uint32_t max_it = s->bemt_p.max_iters;

    dispatch_queue_t dq = dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
    dispatch_apply(AVS_CPU_THREADS, dq, ^(size_t part) {
        uint32_t b0 = (uint32_t)(((uint64_t)B * part) / AVS_CPU_THREADS);
        uint32_t b1 = (uint32_t)(((uint64_t)B * (part + 1u)) / AVS_CPU_THREADS);
        float *ws = (float *)((uint8_t *)s->ws_base + part * s->ws_stride);
        float *spv = ws, *cpv = spv + Nr, *phv = cpv + Nr, *ftv = phv + Nr, *fhv = ftv + Nr;
        int n_i = (int)Nr;
        for (uint32_t b = b0; b < b1; b++) {
            float vinf = op[b * 4u], om = op[b * 4u + 1u], pit = op[b * 4u + 2u], rho = op[b * 4u + 3u];
            float *phio = phi_out + (size_t)b * Nr;
            double T_s = 0, Q_s = 0;
            float mres = 0.0f;
            if (use_vf) {
                // Vectorized vForce Brent/bisection across all Nr stations
                float *xa = ws + 5u * Nr, *xb = xa + Nr, *fa = xb + Nr, *fb = fa + Nr;
                for (uint32_t j = 0u; j < Nr; j++) { xa[j] = 1e-4f; xb[j] = AVS_HALF_PI_F - 1e-4f; }
                for (int end = 0; end < 2; end++) {
                    float *xv = end == 0 ? xa : xb, *fv = end == 0 ? fa : fb;
                    vvsincosf(spv, cpv, xv, &n_i);
                    for (uint32_t j = 0u; j < Nr; j++) {
                        float r = blade[j * 8u];
                        float ft = (1.5f * (rtip - r)) / (r * spv[j]);
                        float fh = (1.5f * (r - rhub)) / (rhub * spv[j]);
                        ftv[j] = -(ft > 50.0f ? 50.0f : ft);
                        fhv[j] = -(fh > 50.0f ? 50.0f : fh);
                    }
                    vvexpf(ftv, ftv, &n_i); vvexpf(fhv, fhv, &n_i);
                    for (uint32_t j = 0u; j < Nr; j++) { if (ftv[j] > 1.0f) ftv[j] = 1.0f; if (fhv[j] > 1.0f) fhv[j] = 1.0f; }
                    vvacosf(ftv, ftv, &n_i); vvacosf(fhv, fhv, &n_i);
                    for (uint32_t j = 0u; j < Nr; j++) {
                        const float *bl = blade + j * 8u;
                        float F = (4.0f / (AVS_PI_F * AVS_PI_F)) * ftv[j] * fhv[j]; if (F < 1e-4f) F = 1e-4f;
                        float sig = (3.0f * bl[2]) / (2.0f * AVS_PI_F * bl[0]);
                        float cl = bl[4] + bl[5] * (xv[j] - (bl[3] + pit)), dc = cl - bl[4], cd = bl[6] + bl[7] * dc * dc;
                        float cn = cl * cpv[j] + cd * spv[j], ct = cl * spv[j] - cd * cpv[j];
                        float kap = (sig * cn) / (4.0f * F * spv[j] * spv[j]), kapp = (sig * ct) / (4.0f * F * spv[j] * cpv[j]);
                        float a;
                        if (kap < 0.0f) a = kap / (1.0f - kap);
                        else if (kap <= 2.0f / 3.0f) a = kap / (1.0f + kap);
                        else {
                            float g1 = 2.0f * F * kap - (10.0f / 9.0f - F), g2 = 2.0f * F * kap - F * (4.0f / 3.0f - F), g3 = 2.0f * F * kap - (25.0f / 9.0f - 2.0f * F);
                            float sq = sqrtf(g2 > 0.0f ? g2 : 0.0f);
                            a = fabsf(g3) < 1e-6f ? (1.0f - 1.0f / (2.0f * (sq > 1e-6f ? sq : 1e-6f))) : ((g1 - sq) / g3);
                            if (a > 0.999f) a = 0.999f;
                        }
                        float ap = kapp < 0.95f ? (kapp / (1.0f - kapp)) : 19.0f; if (ap < -0.95f) ap = -0.95f;
                        fv[j] = spv[j] / (1.0f - a) - cpv[j] / (((om * bl[0]) / vinf) * (1.0f + ap));
                    }
                }
                // Sub-bracket scan for any station where fa and fb share a sign
                for (uint32_t j = 0u; j < Nr; j++) {
                    if ((fa[j] < 0.0f && fb[j] < 0.0f) || (fa[j] > 0.0f && fb[j] > 0.0f)) {
                        const float *bl = blade + j * 8u;
                        float sig = (3.0f * bl[2]) / (2.0f * AVS_PI_F * bl[0]);
                        float px = xa[j], pf = fa[j], a, ap, cn, ct;
                        for (uint32_t sc = 1u; sc <= 16u; sc++) {
                            float cx = xa[j] + ((xb[j] - xa[j]) * (float)sc) / 16.0f, cf;
                            avs_bemt_eval(cx, bl[0], sig, bl[3] + pit, bl[4], bl[5], bl[6], bl[7], vinf, om, rhub, rtip, &cf, &a, &ap, &cn, &ct);
                            if ((pf <= 0.0f && cf >= 0.0f) || (pf >= 0.0f && cf <= 0.0f)) {
                                xa[j] = px; fa[j] = pf; xb[j] = cx; fb[j] = cf; break;
                            }
                            px = cx; pf = cf;
                        }
                    }
                }
                for (uint32_t it = 0u; it < 26u; it++) {
                    for (uint32_t j = 0u; j < Nr; j++) phv[j] = 0.5f * (xa[j] + xb[j]);
                    vvsincosf(spv, cpv, phv, &n_i);
                    for (uint32_t j = 0u; j < Nr; j++) {
                        float r = blade[j * 8u];
                        float ft = (1.5f * (rtip - r)) / (r * spv[j]), fh = (1.5f * (r - rhub)) / (rhub * spv[j]);
                        ftv[j] = -(ft > 50.0f ? 50.0f : ft); fhv[j] = -(fh > 50.0f ? 50.0f : fh);
                    }
                    vvexpf(ftv, ftv, &n_i); vvexpf(fhv, fhv, &n_i);
                    for (uint32_t j = 0u; j < Nr; j++) { if (ftv[j] > 1.0f) ftv[j] = 1.0f; if (fhv[j] > 1.0f) fhv[j] = 1.0f; }
                    vvacosf(ftv, ftv, &n_i); vvacosf(fhv, fhv, &n_i);
                    for (uint32_t j = 0u; j < Nr; j++) {
                        const float *bl = blade + j * 8u;
                        float F = (4.0f / (AVS_PI_F * AVS_PI_F)) * ftv[j] * fhv[j]; if (F < 1e-4f) F = 1e-4f;
                        float sig = (3.0f * bl[2]) / (2.0f * AVS_PI_F * bl[0]);
                        float cl = bl[4] + bl[5] * (phv[j] - (bl[3] + pit)), dc = cl - bl[4], cd = bl[6] + bl[7] * dc * dc;
                        float cn = cl * cpv[j] + cd * spv[j], ct = cl * spv[j] - cd * cpv[j];
                        float kap = (sig * cn) / (4.0f * F * spv[j] * spv[j]), kapp = (sig * ct) / (4.0f * F * spv[j] * cpv[j]);
                        float a;
                        if (kap < 0.0f) a = kap / (1.0f - kap);
                        else if (kap <= 2.0f / 3.0f) a = kap / (1.0f + kap);
                        else {
                            float g1 = 2.0f * F * kap - (10.0f / 9.0f - F), g2 = 2.0f * F * kap - F * (4.0f / 3.0f - F), g3 = 2.0f * F * kap - (25.0f / 9.0f - 2.0f * F);
                            float sq = sqrtf(g2 > 0.0f ? g2 : 0.0f);
                            a = fabsf(g3) < 1e-6f ? (1.0f - 1.0f / (2.0f * (sq > 1e-6f ? sq : 1e-6f))) : ((g1 - sq) / g3);
                            if (a > 0.999f) a = 0.999f;
                        }
                        float ap = kapp < 0.95f ? (kapp / (1.0f - kapp)) : 19.0f; if (ap < -0.95f) ap = -0.95f;
                        float fm = spv[j] / (1.0f - a) - cpv[j] / (((om * bl[0]) / vinf) * (1.0f + ap));
                        if ((fa[j] <= 0.0f && fm <= 0.0f) || (fa[j] > 0.0f && fm > 0.0f)) { xa[j] = phv[j]; fa[j] = fm; }
                        else { xb[j] = phv[j]; fb[j] = fm; }
                    }
                }
                for (uint32_t j = 0u; j < Nr; j++) {
                    const float *bl = blade + j * 8u;
                    float phi = 0.5f * (xa[j] + xb[j]), R, a, ap, cn, ct;
                    float sig = (3.0f * bl[2]) / (2.0f * AVS_PI_F * bl[0]);
                    avs_bemt_eval(phi, bl[0], sig, bl[3] + pit, bl[4], bl[5], bl[6], bl[7], vinf, om, rhub, rtip, &R, &a, &ap, &cn, &ct);
                    float W = hypotf(vinf * (1.0f - a), om * bl[0] * (1.0f + ap));
                    float qd = 0.5f * rho * W * W * 3.0f * bl[2] * bl[1];
                    phio[j] = phi; T_s += qd * cn; Q_s += qd * ct * bl[0];
                    if (fabsf(R) > mres) mres = fabsf(R);
                }
            } else {
                for (uint32_t j = 0u; j < Nr; j++) {
                    const float *bl = blade + j * 8u;
                    float r = bl[0], dr = bl[1], ch = bl[2], th = bl[3] + pit;
                    float sig = (3.0f * ch) / (2.0f * AVS_PI_F * r);
                    float xa = 1e-4f, xb = AVS_HALF_PI_F - 1e-4f, fa, fb, a, ap, cn, ct;
                    avs_bemt_eval(xa, r, sig, th, bl[4], bl[5], bl[6], bl[7], vinf, om, rhub, rtip, &fa, &a, &ap, &cn, &ct);
                    avs_bemt_eval(xb, r, sig, th, bl[4], bl[5], bl[6], bl[7], vinf, om, rhub, rtip, &fb, &a, &ap, &cn, &ct);
                    if ((fa < 0.0f && fb < 0.0f) || (fa > 0.0f && fb > 0.0f)) {
                        float px = xa, pf = fa;
                        for (uint32_t sc = 1u; sc <= 16u; sc++) {
                            float cx = xa + ((xb - xa) * (float)sc) / 16.0f, cf;
                            avs_bemt_eval(cx, r, sig, th, bl[4], bl[5], bl[6], bl[7], vinf, om, rhub, rtip, &cf, &a, &ap, &cn, &ct);
                            if ((pf <= 0.0f && cf >= 0.0f) || (pf >= 0.0f && cf <= 0.0f)) {
                                xa = px; fa = pf; xb = cx; fb = cf; break;
                            }
                            px = cx; pf = cf;
                        }
                    }
                    float xc = xa, fc = fa, d = xb - xa, e = d;
                    for (uint32_t it = 0u; it < max_it; it++) {
                        if ((fb > 0 && fc > 0) || (fb < 0 && fc < 0)) { xc = xa; fc = fa; d = xb - xa; e = d; }
                        if (fabsf(fc) < fabsf(fb)) { xa = xb; xb = xc; xc = xa; fa = fb; fb = fc; fc = fa; }
                        float xm = 0.5f * (xc - xb);
                        if (fabsf(fb) <= tol || fabsf(xm) <= 1e-7f) break;
                        if (fabsf(e) >= 1e-7f && fabsf(fa) > fabsf(fb)) {
                            float sv = fb / fa, pp, qq;
                            if (xa == xc) { pp = 2.0f * xm * sv; qq = 1.0f - sv; }
                            else { float q0 = fa / fc, r0 = fb / fc; pp = sv * (2.0f * xm * q0 * (q0 - r0) - (xb - xa) * (r0 - 1.0f)); qq = (q0 - 1.0f) * (r0 - 1.0f) * (sv - 1.0f); }
                            if (pp > 0) qq = -qq; pp = fabsf(pp);
                            float m1 = 3.0f * xm * qq - fabsf(1e-7f * qq), m2 = fabsf(e * qq);
                            if (2.0f * pp < (m1 < m2 ? m1 : m2)) { e = d; d = pp / qq; } else { d = xm; e = d; }
                        } else { d = xm; e = d; }
                        xa = xb; fa = fb;
                        xb += fabsf(d) > 1e-7f ? d : (xm > 0 ? 1e-7f : -1e-7f);
                        avs_bemt_eval(xb, r, sig, th, bl[4], bl[5], bl[6], bl[7], vinf, om, rhub, rtip, &fb, &a, &ap, &cn, &ct);
                    }
                    float R;
                    avs_bemt_eval(xb, r, sig, th, bl[4], bl[5], bl[6], bl[7], vinf, om, rhub, rtip, &R, &a, &ap, &cn, &ct);
                    float W = hypotf(vinf * (1.0f - a), om * r * (1.0f + ap));
                    float qd = 0.5f * rho * W * W * 3.0f * ch * dr;
                    phio[j] = xb; T_s += qd * cn; Q_s += qd * ct * r;
                    if (fabsf(R) > mres) mres = fabsf(R);
                }
            }
            double P_v = om * Q_s, qA = 0.5 * rho * vinf * vinf * AVS_PI * rtip * rtip;
            float *po = perf_out + (size_t)b * 8u;
            po[0] = (float)T_s; po[1] = (float)Q_s; po[2] = (float)P_v;
            po[3] = (float)(T_s / qA); po[4] = (float)(Q_s / (qA * rtip));
            po[5] = (float)(P_v / (qA * vinf)); po[6] = po[5]; po[7] = mres;
        }
    });
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Baseline 6: Flutter p-k (Accelerate $NEWLAPACK sgeev_+cgesv_ + 10c GCD)
// ---------------------------------------------------------------------------

static void avs_base_theodorsen(float k, float *F, float *G)
{
    if (k <= 1.0e-7f) {
        *F = 1.0f;
        *G = 0.0f;
        return;
    }
    if (k > 1.0e6f) {
        *F = 0.5f;
        *G = 0.0f;
        return;
    }
    const double kd = (double)k;
    const double j0v = j0(kd), y0v = y0(kd);
    const double j1v = j1(kd), y1v = y1(kd);
    const double a = j1v + y0v;
    const double b = j0v - y1v;
    const double den = a * a + b * b;
    *F = (float)((j1v * a - y1v * b) / den);
    *G = (float)((-y1v * a - j1v * b) / den);
}

static int avs_clu_solve_f32(float *Ar, float *Ai, float *br, float *bi,
                             float *xr, float *xi, uint32_t n)
{
    for (uint32_t k = 0u; k < n; k++) {
        uint32_t pr = k;
        float bv = fabsf(Ar[k * n + k]) + fabsf(Ai[k * n + k]);
        for (uint32_t i = k + 1u; i < n; i++) {
            float v = fabsf(Ar[i * n + k]) + fabsf(Ai[i * n + k]);
            if (v > bv) { bv = v; pr = i; }
        }
        if (!(bv > 1e-30f)) return -1;
        if (pr != k) {
            for (uint32_t j = k; j < n; j++) {
                float t = Ar[k * n + j]; Ar[k * n + j] = Ar[pr * n + j]; Ar[pr * n + j] = t;
                t = Ai[k * n + j]; Ai[k * n + j] = Ai[pr * n + j]; Ai[pr * n + j] = t;
            }
            float t = br[k]; br[k] = br[pr]; br[pr] = t;
            t = bi[k]; bi[k] = bi[pr]; bi[pr] = t;
        }
        float p_r = Ar[k * n + k], p_i = Ai[k * n + k];
        float pm = fabsf(p_r) > fabsf(p_i) ? fabsf(p_r) : fabsf(p_i);
        float sr = p_r / pm, si = p_i / pm, sd = sr * sr + si * si;
        for (uint32_t i = k + 1u; i < n; i++) {
            float ar = Ar[i * n + k] / pm, ai = Ai[i * n + k] / pm;
            float lr = (ar * sr + ai * si) / sd, li = (ai * sr - ar * si) / sd;
            for (uint32_t j = k + 1u; j < n; j++) {
                float kr = Ar[k * n + j], ki = Ai[k * n + j];
                Ar[i * n + j] -= lr * kr - li * ki;
                Ai[i * n + j] -= lr * ki + li * kr;
            }
            br[i] -= lr * br[k] - li * bi[k];
            bi[i] -= lr * bi[k] + li * br[k];
        }
    }
    for (uint32_t ii = n; ii > 0u; ii--) {
        uint32_t i = ii - 1u;
        float sr = br[i], si = bi[i];
        for (uint32_t j = i + 1u; j < n; j++) {
            sr -= Ar[i * n + j] * xr[j] - Ai[i * n + j] * xi[j];
            si -= Ar[i * n + j] * xi[j] + Ai[i * n + j] * xr[j];
        }
        float dr = Ar[i * n + i], di = Ai[i * n + i];
        float dm = fabsf(dr) > fabsf(di) ? fabsf(dr) : fabsf(di);
        if (!(dm > 1e-30f)) return -1;
        float cr = dr / dm, ci = di / dm, den = cr * cr + ci * ci;
        xr[i] = ((sr / dm) * cr + (si / dm) * ci) / den;
        xi[i] = ((si / dm) * cr - (sr / dm) * ci) / den;
    }
    return 0;
}

static bm_status avs_base_flutter_cpu(avs_state *s, int use_acc)
{
    const uint32_t B = s->d0, Nm = s->d1, N2 = Nm * 2u, NN = Nm * Nm;
    const float *M = (const float *)s->in0.contents;
    const float *K = (const float *)s->in1.contents;
    const float *Q1 = (const float *)s->in2.contents;
    const float *Q2 = (const float *)s->in3.contents;
    const float *Qc = (const float *)s->in4.contents;
    const float *Qc1 = (const float *)s->in5.contents;
    const float *fl = (const float *)s->in6.contents;
    float *omo = (float *)s->b0.contents, *dmo = (float *)s->b1.contents;
    const uint32_t max_it = s->flut_p.max_iters;
    const float tol = s->flut_p.tol;

    dispatch_queue_t dq = dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
    dispatch_apply(AVS_CPU_THREADS, dq, ^(size_t part) {
        uint32_t b0 = (uint32_t)(((uint64_t)B * part) / AVS_CPU_THREADS);
        uint32_t b1 = (uint32_t)(((uint64_t)B * (part + 1u)) / AVS_CPU_THREADS);
        float *ws = (float *)((uint8_t *)s->ws_base + part * s->ws_stride);
        float *Me = ws, *Mlu = Me + NN, *Ke = Mlu + NN, *Ce = Ke + NN, *Cec = Ce + NN;
        float *H = Cec + NN, *wr = H + N2 * N2, *wi = wr + N2;
        float *Dr = wi + N2, *Di = Dr + NN, *qr = Di + NN, *qi = qr + Nm;
        float *br = qi + Nm, *bi = br + Nm, *vr = bi + Nm, *vi = vr + Nm;
        float *work = vi + Nm; // size 8*N2 for sgeev_
        __LAPACK_float_complex *cA = (__LAPACK_float_complex *)(work + 8u * N2);
        __LAPACK_float_complex *cb = cA + NN;
        __LAPACK_int piv[32];

        for (uint32_t b = b0; b < b1; b++) {
            const size_t mo = (size_t)b * NN;
            const float *Mb = M + mo, *Kb = K + mo, *q1 = Q1 + mo, *q2 = Q2 + mo, *qc = Qc + mo, *qc1 = Qc1 + mo;
            float U = fl[b * 4u], rho = fl[b * 4u + 1u], bs = fl[b * 4u + 2u];
            float hrb2 = 0.5f * rho * bs * bs, qdyn = 0.5f * rho * U * U, hrub = 0.5f * rho * U * bs;
            for (uint32_t i = 0u; i < NN; i++) { Me[i] = Mb[i] - hrb2 * q2[i]; Mlu[i] = Me[i]; }
            __LAPACK_int nmi = (__LAPACK_int)Nm, n2i = (__LAPACK_int)N2, info = 0;
            char tr = 'T';
            if (use_acc) {
                sgetrf_(&nmi, &nmi, Mlu, &nmi, piv, &info);
                // M^-1 * K -> Dr (col-major)
                for (uint32_t j = 0u; j < Nm; j++)
                    for (uint32_t i = 0u; i < Nm; i++) Dr[j * Nm + i] = Kb[i * Nm + j];
                sgetrs_(&tr, &nmi, &nmi, Mlu, &nmi, piv, Dr, &nmi, &info);
            } else {
                avs_lu_factor_f32(Mlu, (uint32_t *)piv, Nm);
                for (uint32_t j = 0u; j < Nm; j++) {
                    for (uint32_t i = 0u; i < Nm; i++) br[i] = Kb[i * Nm + j];
                    avs_lu_solve_vec_f32(Mlu, (uint32_t *)piv, br, vr, Nm);
                    for (uint32_t i = 0u; i < Nm; i++) Dr[j * Nm + i] = vr[i];
                }
            }
            float tr_mk = 0.0f;
            for (uint32_t i = 0u; i < Nm; i++) tr_mk += Dr[i * Nm + i];
            float w_ref = sqrtf(tr_mk > 1e-6f * Nm ? (tr_mk / Nm) : 1e-6f);
            float k0 = (w_ref * bs) / U, F0 = 1.0f, G0 = 0.0f;
            if (rho > 0.0f) avs_base_theodorsen(k0, &F0, &G0);
            float g0k = (rho > 0.0f && k0 > 1e-6f) ? (G0 / k0) : 0.0f;
            for (uint32_t i = 0u; i < NN; i++) {
                Ke[i] = Kb[i] - qdyn * (F0 * qc[i] - k0 * G0 * qc1[i]);
                Ce[i] = -hrub * (q1[i] + F0 * qc1[i] + g0k * qc[i]);
            }
            // Build col-major w_ref-scaled H for sgeev_ (or row-major for QR)
            memset(H, 0, (size_t)N2 * N2 * sizeof(float));
            float inv_w = 1.0f / w_ref, inv_w2 = inv_w * inv_w;
            for (uint32_t i = 0u; i < Nm; i++) H[(Nm + i) * N2 + i] = 1.0f;
            for (uint32_t j = 0u; j < Nm; j++) {
                for (uint32_t i = 0u; i < Nm; i++) {
                    Dr[j * Nm + i] = -Ke[i * Nm + j] * inv_w2;
                    Di[j * Nm + i] = -Ce[i * Nm + j] * inv_w;
                }
            }
            if (use_acc) {
                sgetrs_(&tr, &nmi, &nmi, Mlu, &nmi, piv, Dr, &nmi, &info);
                sgetrs_(&tr, &nmi, &nmi, Mlu, &nmi, piv, Di, &nmi, &info);
            } else {
                for (uint32_t j = 0u; j < Nm; j++) {
                    avs_lu_solve_vec_f32(Mlu, (uint32_t *)piv, Dr + j * Nm, vr, Nm);
                    memcpy(Dr + j * Nm, vr, Nm * sizeof(float));
                    avs_lu_solve_vec_f32(Mlu, (uint32_t *)piv, Di + j * Nm, vi, Nm);
                    memcpy(Di + j * Nm, vi, Nm * sizeof(float));
                }
            }
            for (uint32_t j = 0u; j < Nm; j++) {
                for (uint32_t i = 0u; i < Nm; i++) {
                    H[j * N2 + (Nm + i)] = Dr[j * Nm + i];
                    H[(Nm + j) * N2 + (Nm + i)] = Di[j * Nm + i];
                }
            }
            char job = 'N';
            __LAPACK_int lwork = (__LAPACK_int)(8u * N2), one = 1;
            sgeev_(&job, &job, &n2i, H, &n2i, wr, wi, NULL, &one, NULL, &one, work, &lwork, &info);
            float mr[32], mi[32], rbuf[64];
            uint32_t mcnt = 0u, rcnt = 0u;
            for (uint32_t i = 0u; i < N2; i++) {
                float er = wr[i] * w_ref, ei = wi[i] * w_ref;
                if (ei > 1e-7f * w_ref) { if (mcnt < Nm) { mr[mcnt] = er; mi[mcnt] = ei; mcnt++; } }
                else if (ei >= -1e-7f * w_ref) rbuf[rcnt++] = er;
            }
            for (uint32_t i = 0u; i < rcnt; i++) for (uint32_t j = i + 1u; j < rcnt; j++)
                if (rbuf[j] > rbuf[i]) { float t = rbuf[i]; rbuf[i] = rbuf[j]; rbuf[j] = t; }
            for (uint32_t i = 0u; i < rcnt && mcnt < Nm; i += 2u) { mr[mcnt] = rbuf[i]; mi[mcnt] = 0; mcnt++; }
            while (mcnt < Nm) { mr[mcnt] = 0; mi[mcnt] = 0; mcnt++; }
            for (uint32_t i = 0u; i < Nm; i++) for (uint32_t j = i + 1u; j < Nm; j++)
                if (mi[j] < mi[i] || (mi[j] == mi[i] && mr[j] < mr[i])) {
                    float trv = mr[i], tiv = mi[i]; mr[i] = mr[j]; mi[i] = mi[j]; mr[j] = trv; mi[j] = tiv;
                }

            float wf = 1e-3f * w_ref;
            for (uint32_t m = 0u; m < Nm; m++) {
                float lr = mr[m], li = mi[m];
                if (rho > 0.0f && li > wf) {
                    float sn = 0.0f;
                    for (uint32_t j = 0u; j < Nm; j++) {
                        qr[j] = cosf((float)((m + 1u) * (j + 1u)) * 1.137f);
                        qi[j] = sinf((float)((m + 1u) * (j + 2u)) * 0.713f);
                        sn += qr[j] * qr[j] + qi[j] * qi[j];
                    }
                    sn = sqrtf(sn);
                    for (uint32_t j = 0u; j < Nm; j++) { qr[j] /= sn; qi[j] /= sn; }
                    float l2r = lr * lr - li * li, l2i = 2.0f * lr * li, eps = 1e-5f * (w_ref * w_ref + 1.0f);
                    for (int iv = 0; iv < 2; iv++) {
                        if (use_acc) {
                            for (uint32_t j = 0u; j < Nm; j++) {
                                for (uint32_t i = 0u; i < Nm; i++) {
                                    uint32_t idx = i * Nm + j;
                                    float rr = l2r * Me[idx] + lr * Ce[idx] + Ke[idx] + (i == j ? eps : 0.0f);
                                    float ii_v = l2i * Me[idx] + li * Ce[idx];
                                    cA[j * Nm + i] = (__LAPACK_float_complex){rr, ii_v};
                                }
                                cb[j] = (__LAPACK_float_complex){qr[j], qi[j]};
                            }
                            cgesv_(&nmi, &one, cA, &nmi, piv, cb, &nmi, &info);
                            if (info != 0) break;
                            for (uint32_t j = 0u; j < Nm; j++) { vr[j] = __real__ cb[j]; vi[j] = __imag__ cb[j]; }
                        } else {
                            for (uint32_t i = 0u; i < NN; i++) { Dr[i] = l2r * Me[i] + lr * Ce[i] + Ke[i] + ((i / Nm == i % Nm) ? eps : 0.0f); Di[i] = l2i * Me[i] + li * Ce[i]; }
                            memcpy(br, qr, Nm * 4u); memcpy(bi, qi, Nm * 4u);
                            if (avs_clu_solve_f32(Dr, Di, br, bi, vr, vi, Nm) != 0) break;
                        }
                        float wn = 0; for (uint32_t j = 0u; j < Nm; j++) wn += vr[j] * vr[j] + vi[j] * vi[j];
                        wn = sqrtf(wn); if (!(wn > 0.0f)) break;
                        for (uint32_t j = 0u; j < Nm; j++) { qr[j] = vr[j] / wn; qi[j] = vi[j] / wn; }
                    }
                    for (uint32_t it = 0u; it < max_it; it++) {
                        float km = (li * bs) / U; if (km < 1e-6f) km = 1e-6f;
                        float Fk, Gk; avs_base_theodorsen(km, &Fk, &Gk);
                        float gkk = Gk / km;
                        l2r = lr * lr - li * li; l2i = 2.0f * lr * li;
                        for (uint32_t i = 0u; i < NN; i++) {
                            float ke = Kb[i] - qdyn * (Fk * qc[i] - km * Gk * qc1[i]);
                            float ce = -hrub * (q1[i] + Fk * qc1[i] + gkk * qc[i]);
                            Dr[i] = l2r * Me[i] + lr * ce + ke; Di[i] = l2i * Me[i] + li * ce; Cec[i] = ce;
                        }
                        for (uint32_t i = 0u; i < Nm; i++) {
                            float sr = 0, si = 0;
                            for (uint32_t j = 0u; j < Nm; j++) {
                                float dpr = 2.0f * lr * Me[i * Nm + j] + Cec[i * Nm + j], dpi = 2.0f * li * Me[i * Nm + j];
                                sr += dpr * qr[j] - dpi * qi[j]; si += dpr * qi[j] + dpi * qr[j];
                            }
                            br[i] = sr; bi[i] = si;
                        }
                        if (use_acc) {
                            for (uint32_t j = 0u; j < Nm; j++) {
                                for (uint32_t i = 0u; i < Nm; i++)
                                    cA[j * Nm + i] = (__LAPACK_float_complex){Dr[i * Nm + j], Di[i * Nm + j]};
                                cb[j] = (__LAPACK_float_complex){br[j], bi[j]};
                            }
                            cgesv_(&nmi, &one, cA, &nmi, piv, cb, &nmi, &info);
                            if (info != 0) break;
                            for (uint32_t j = 0u; j < Nm; j++) { vr[j] = __real__ cb[j]; vi[j] = __imag__ cb[j]; }
                        } else {
                            if (avs_clu_solve_f32(Dr, Di, br, bi, vr, vi, Nm) != 0) break;
                        }
                        float hr = 0, hi = 0;
                        for (uint32_t j = 0u; j < Nm; j++) { hr += qr[j] * vr[j] + qi[j] * vi[j]; hi += qr[j] * vi[j] - qi[j] * vr[j]; }
                        float hm = fabsf(hr) > fabsf(hi) ? fabsf(hr) : fabsf(hi);
                        if (!(hm > 1e-20f)) break;
                        float shr = hr / hm, shi = hi / hm, den = (shr * shr + shi * shi) * hm;
                        float dlr = -shr / den, dli = shi / den;
                        float lm = hypotf(lr, li) + 1e-6f, dm = hypotf(dlr, dli);
                        if (dm > 0.35f * lm) { float sd = (0.35f * lm) / dm; dlr *= sd; dli *= sd; }
                        float nlr = lr + dlr, nli = li + dli;
                        if (!isfinite(nlr) || !isfinite(nli) || nli < wf) break;
                        lr = nlr; li = nli;
                        float wn = 0; for (uint32_t j = 0u; j < Nm; j++) wn += vr[j] * vr[j] + vi[j] * vi[j];
                        wn = sqrtf(wn); if (wn > 0) for (uint32_t j = 0u; j < Nm; j++) { qr[j] = vr[j] / wn; qi[j] = vi[j] / wn; }
                        float kn = (li * bs) / U;
                        if (dm <= tol * (1.0f + lm) && fabsf(kn - km) <= tol * (1.0f + km)) break;
                    }
                }
                omo[(size_t)b * Nm + m] = li;
                dmo[(size_t)b * Nm + m] = (2.0f * lr) / (li > wf ? li : wf);
            }
        }
    });
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Dispatch, Sampler & vs_aero_prepare
// ---------------------------------------------------------------------------

static bm_status avs_run_base_once(avs_state *s, avs_cand c)
{
    switch (s->kind) {
    case AVS_VLM:
        if (c == AC_ACC_10C) return avs_base_vlm_cpu(s, 1);
        if (c == AC_GCD_10C) return avs_base_vlm_cpu(s, 0);
        return avs_base_vlm_mps(s, c);
    case AVS_PANEL2D:
        if (c == AC_ACC_10C) return avs_base_p2d_cpu(s, 1);
        if (c == AC_GCD_10C) return avs_base_p2d_cpu(s, 0);
        return avs_base_p2d_mps(s, c);
    case AVS_BL:
        return avs_base_bl_cpu(s, c == AC_VFORCE_10C);
    case AVS_LL:
        return avs_base_ll_cpu(s, c == AC_ACC_10C);
    case AVS_BEMT:
        return avs_base_bemt_cpu(s, c == AC_VFORCE_10C);
    case AVS_FLUTTER:
        return avs_base_flutter_cpu(s, c == AC_ACC_10C);
    }
    return BM_ERR_ARG;
}

static bm_status avs_sample(void *raw, int side, uint32_t calls,
                            uint64_t *elapsed_ns)
{
    avs_state *s = (avs_state *)raw;
    uint64_t t0 = bm_cpu_now_ns();
    for (uint32_t i = 0u; i < calls; i++) {
        bm_status st = (side == VS_OURS) ? avs_run_ours_once(s)
                                         : avs_run_base_once(s, s->best_cand);
        if (st != BM_OK) return st;
    }
    *elapsed_ns = bm_cpu_now_ns() - t0;
    return BM_OK;
}

bm_status vs_aero_prepare(const vs_request *request, vs_pair *pair,
                          char *message, size_t message_size)
{
    @autoreleasepool {
        bm_status st = avs_open_metal(message, message_size);
        if (st != BM_OK) return st;

        avs_kind kind;
        if (strcmp(request->name, "aero.hetero.vlm.f32") == 0) kind = AVS_VLM;
        else if (strcmp(request->name, "aero.hetero.panel2d.f32") == 0) kind = AVS_PANEL2D;
        else if (strcmp(request->name, "aero.hetero.bl.f32") == 0) kind = AVS_BL;
        else if (strcmp(request->name, "aero.hetero.lifting_line.f32") == 0) kind = AVS_LL;
        else if (strcmp(request->name, "aero.hetero.bemt.f32") == 0) kind = AVS_BEMT;
        else if (strcmp(request->name, "aero.hetero.flutter_pk.f32") == 0) kind = AVS_FLUTTER;
        else {
            snprintf(message, message_size, "unknown aero case %s", request->name);
            return BM_ERR_ARG;
        }

        if (request->dim_count != 2 || request->dims[0] == 0u ||
            request->dims[1] == 0u || request->dims[0] > UINT32_MAX - 1u ||
            request->dims[1] > UINT32_MAX - 1u) {
            snprintf(message, message_size, "aero cases expect 2 positive dimensions AxB");
            return BM_ERR_ARG;
        }

        avs_state *s = (avs_state *)calloc(1u, sizeof(avs_state));
        if (s == NULL) return BM_ERR_MEMORY;
        s->kind = kind;
        s->d0 = (uint32_t)request->dims[0];
        s->d1 = (uint32_t)request->dims[1];

        st = bm_gpu_aero_create((__bridge void *)g_avs_dev, (__bridge void *)g_avs_q,
                                BM_AERO_HETERO, &s->ctx, message, message_size);
        if (st != BM_OK) { avs_release(s); return st; }

        avs_cand cands[AVS_MAX_CANDS];
        int n_cands = 0;
        double bytes = 0.0, flops = 0.0;

        if (kind == AVS_VLM) {
            uint32_t N = s->d0, C = s->d1;
            if (N > BM_AERO_MAX_VLM_PANELS) {
                snprintf(message, message_size, "vlm N exceeds max %u", BM_AERO_MAX_VLM_PANELS);
                avs_release(s); return BM_ERR_ARG;
            }
            uint64_t nn = (uint64_t)N * N * 4ull, nc = (uint64_t)N * C * 4ull;
            if (nn * 6ull + nc * 10ull > AVS_MAX_RAM_BYTES) {
                snprintf(message, message_size, "vlm exceeds 6 GiB cap");
                avs_release(s); return BM_ERR_MEMORY;
            }
            s->in0 = avs_alloc_shared((size_t)N * 12u);
            s->in1 = avs_alloc_shared((size_t)N * 12u);
            s->in2 = avs_alloc_shared((size_t)N * 12u);
            s->in3 = avs_alloc_shared((size_t)N * 12u);
            s->in4 = avs_alloc_shared((size_t)N * 4u);
            s->in5 = avs_alloc_shared((size_t)C * 24u);
            s->o0 = avs_alloc_shared((size_t)nc); s->o1 = avs_alloc_shared((size_t)nc);
            s->o2 = avs_alloc_shared((size_t)C * 32u);
            s->b0 = avs_alloc_shared((size_t)nc); s->b1 = avs_alloc_shared((size_t)nc);
            s->b2 = avs_alloc_shared((size_t)C * 32u);
            s->ref0 = (float *)malloc((size_t)nc);
            s->ref1 = (float *)malloc((size_t)C * 32u);
            s->aux0 = (float *)malloc((size_t)nn);
            s->aux1 = (float *)malloc((size_t)nn);
            s->aux2 = (float *)malloc((size_t)nn);
            size_t ws_floats = (size_t)N * C * 4u + (size_t)AVS_CPU_THREADS * N * 2u;
            s->ws_base = malloc(ws_floats * sizeof(float));
            s->ipiv = (int32_t *)malloc((size_t)N * sizeof(int32_t));
            if (!s->in0 || !s->in1 || !s->in2 || !s->in3 || !s->in4 || !s->in5 ||
                !s->o0 || !s->o1 || !s->o2 || !s->b0 || !s->b1 || !s->b2 ||
                !s->ref0 || !s->ref1 || !s->aux0 || !s->aux1 || !s->aux2 ||
                !s->ws_base || !s->ipiv) { avs_release(s); return BM_ERR_MEMORY; }
            float sref = 0, bref = 0, cref = 0;
            avs_gen_vlm(N, C, (float *)s->in0.contents, (float *)s->in1.contents,
                        (float *)s->in2.contents, (float *)s->in3.contents,
                        (float *)s->in4.contents, (float *)s->in5.contents,
                        &sref, &bref, &cref);
            s->vlm_p = bm_aero_vlm_params_default(N, C, sref, bref, cref);
            st = bm_cpu_aero_vlm_f32((float *)s->in0.contents, (float *)s->in1.contents,
                                     (float *)s->in2.contents, (float *)s->in3.contents,
                                     (float *)s->in4.contents, (float *)s->in5.contents,
                                     s->ref0, NULL, s->ref1, NULL, &s->vlm_p, NULL);
            if (st != BM_OK) { avs_release(s); return st; }
            if (avs_build_mps_vlm(s)) {
                s->has_mps = 1;
                cands[n_cands++] = AC_MPSG_EXL1;
                cands[n_cands++] = AC_MPSG_EXL0;
                cands[n_cands++] = AC_MPSG_L1;
                cands[n_cands++] = AC_MPSG_L0;
            }
            cands[n_cands++] = AC_ACC_10C;
            cands[n_cands++] = AC_GCD_10C;
            bytes = (double)(nn * 2ull + nc * 3ull);
            flops = 80.0 * (double)N * N + (2.0 / 3.0) * (double)N * N * N + 4.0 * (double)N * N * C;
        } else if (kind == AVS_PANEL2D) {
            uint32_t B = s->d0, N = s->d1, M = N + 2u;
            if (N < 4u || N > BM_AERO_MAX_PANEL2D_N) {
                snprintf(message, message_size, "panel2d N in [4,%u]", BM_AERO_MAX_PANEL2D_N);
                avs_release(s); return BM_ERR_ARG;
            }
            uint64_t bxy = (uint64_t)B * (N + 1u) * 8ull, bg = (uint64_t)B * (N + 1u) * 4ull;
            uint64_t bcp = (uint64_t)B * N * 4ull, bmm = (uint64_t)B * M * M * 4ull;
            if (bxy + bg * 3ull + bcp * 2ull + bmm * 2ull > AVS_MAX_RAM_BYTES) {
                snprintf(message, message_size, "panel2d exceeds 6 GiB cap");
                avs_release(s); return BM_ERR_MEMORY;
            }
            s->p2d_p = bm_aero_panel2d_params_default(B, N, BM_AERO_COMP_KARMAN_TSIEN);
            s->in0 = avs_alloc_shared((size_t)bxy);
            s->in1 = avs_alloc_shared((size_t)B * 4u);
            s->in2 = avs_alloc_shared((size_t)B * 4u);
            s->o0 = avs_alloc_shared((size_t)bg); s->o1 = avs_alloc_shared((size_t)bcp);
            s->o2 = avs_alloc_shared((size_t)B * 32u);
            s->b0 = avs_alloc_shared((size_t)bg); s->b1 = avs_alloc_shared((size_t)bcp);
            s->b2 = avs_alloc_shared((size_t)B * 32u);
            s->ref0 = (float *)malloc((size_t)bg);
            s->ref1 = (float *)malloc((size_t)B * 32u);
            s->ws_stride = ((size_t)M * M + 5u * N + 5u * (N + 1u) + 3u * M + 16u) * 4u;
            s->ws_base = malloc(AVS_CPU_THREADS * s->ws_stride);
            if (!s->in0 || !s->in1 || !s->in2 || !s->o0 || !s->o1 || !s->o2 ||
                !s->b0 || !s->b1 || !s->b2 || !s->ref0 || !s->ref1 || !s->ws_base) {
                avs_release(s); return BM_ERR_MEMORY;
            }
            avs_gen_panel2d(B, N, (float *)s->in0.contents, (float *)s->in1.contents,
                            (float *)s->in2.contents);
            st = bm_cpu_aero_panel2d_f32((float *)s->in0.contents, (float *)s->in1.contents,
                                         (float *)s->in2.contents, s->ref0, NULL,
                                         (float *)s->b1.contents, s->ref1, &s->p2d_p, NULL);
            if (st != BM_OK) { avs_release(s); return st; }
            if (avs_build_mps_p2d(s)) {
                s->has_mps = 1;
                cands[n_cands++] = AC_MPSG_EXL1;
                cands[n_cands++] = AC_MPSG_EXL0;
                cands[n_cands++] = AC_MPSG_L1;
                cands[n_cands++] = AC_MPSG_L0;
            }
            cands[n_cands++] = AC_ACC_10C;
            cands[n_cands++] = AC_GCD_10C;
            bytes = (double)(bxy + bg + bcp + B * 32ull);
            flops = (double)B * (60.0 * (double)N * N + (2.0 / 3.0) * (double)M * M * M);
        } else if (kind == AVS_BL) {
            uint32_t B = s->d0, S = s->d1;
            if (S < 2u || S > BM_AERO_MAX_BL_STATIONS) {
                snprintf(message, message_size, "bl S in [2,%u]", BM_AERO_MAX_BL_STATIONS);
                avs_release(s); return BM_ERR_ARG;
            }
            uint64_t bs = (uint64_t)B * S * 4ull;
            if (bs * 10ull > AVS_MAX_RAM_BYTES) {
                snprintf(message, message_size, "bl exceeds 6 GiB cap");
                avs_release(s); return BM_ERR_MEMORY;
            }
            s->bl_p = bm_aero_bl_params_default(B, S);
            s->in0 = avs_alloc_shared((size_t)bs); s->in1 = avs_alloc_shared((size_t)bs);
            s->in2 = avs_alloc_shared((size_t)B * 4u);
            s->o0 = avs_alloc_shared((size_t)bs); s->o1 = avs_alloc_shared((size_t)bs);
            s->o2 = avs_alloc_shared((size_t)bs); s->o3 = avs_alloc_shared((size_t)B * 32u);
            s->b0 = avs_alloc_shared((size_t)bs); s->b1 = avs_alloc_shared((size_t)bs);
            s->b2 = avs_alloc_shared((size_t)bs); s->b3 = avs_alloc_shared((size_t)B * 32u);
            s->ref0 = (float *)malloc((size_t)bs);
            s->ref1 = (float *)malloc((size_t)B * 32u);
            s->ws_stride = (size_t)4u * S * 4u + 64u;
            s->ws_base = malloc(AVS_CPU_THREADS * s->ws_stride);
            if (!s->in0 || !s->in1 || !s->in2 || !s->o0 || !s->o1 || !s->o2 || !s->o3 ||
                !s->b0 || !s->b1 || !s->b2 || !s->b3 || !s->ref0 || !s->ref1 || !s->ws_base) {
                avs_release(s); return BM_ERR_MEMORY;
            }
            avs_gen_bl(B, S, (float *)s->in0.contents, (float *)s->in1.contents, (float *)s->in2.contents);
            st = bm_cpu_aero_bl_f32((float *)s->in0.contents, (float *)s->in1.contents,
                                    (float *)s->in2.contents, s->ref0, (float *)s->b1.contents,
                                    (float *)s->b2.contents, s->ref1, &s->bl_p, NULL);
            if (st != BM_OK) { avs_release(s); return st; }
            cands[n_cands++] = AC_VFORCE_10C;
            cands[n_cands++] = AC_GCD_10C;
            bytes = (double)(bs * 5ull);
            flops = 120.0 * (double)B * S;
        } else if (kind == AVS_LL) {
            uint32_t B = s->d0, M = s->d1;
            if (M < 4u || M > BM_AERO_MAX_LL_STATIONS) {
                snprintf(message, message_size, "lifting_line M in [4,%u]", BM_AERO_MAX_LL_STATIONS);
                avs_release(s); return BM_ERR_ARG;
            }
            uint64_t bm = (uint64_t)B * M * 4ull;
            if (bm * 6ull + (uint64_t)B * M * M * 4ull > AVS_MAX_RAM_BYTES) {
                snprintf(message, message_size, "lifting_line exceeds 6 GiB cap");
                avs_release(s); return BM_ERR_MEMORY;
            }
            s->ll_p = bm_aero_ll_params_default(B, M);
            s->in0 = avs_alloc_shared((size_t)bm); s->in1 = avs_alloc_shared((size_t)bm);
            s->in2 = avs_alloc_shared((size_t)B * 32u);
            s->o0 = avs_alloc_shared((size_t)bm); s->o1 = avs_alloc_shared((size_t)B * 32u);
            s->b0 = avs_alloc_shared((size_t)bm); s->b1 = avs_alloc_shared((size_t)B * 32u);
            s->ref0 = (float *)malloc((size_t)bm);
            s->ref1 = (float *)malloc((size_t)B * 32u);
            s->aux0 = (float *)malloc((size_t)M * M * sizeof(float));
            s->aux1 = (float *)malloc((size_t)M * sizeof(float));
            s->ws_stride = ((size_t)M * M + 9u * M + 16u) * 4u;
            s->ws_base = malloc(AVS_CPU_THREADS * s->ws_stride);
            if (!s->in0 || !s->in1 || !s->in2 || !s->o0 || !s->o1 || !s->b0 || !s->b1 ||
                !s->ref0 || !s->ref1 || !s->aux0 || !s->aux1 || !s->ws_base) {
                avs_release(s); return BM_ERR_MEMORY;
            }
            for (uint32_t k = 0u; k < M; k++) {
                float th = ((float)(k + 1u) * AVS_PI_F) / (float)(M + 1u);
                s->aux1[k] = sinf(th);
                for (uint32_t n = 0u; n < M; n++) s->aux0[(size_t)k * M + n] = sinf((float)(n + 1u) * th);
            }
            avs_gen_ll(B, M, (float *)s->in0.contents, (float *)s->in1.contents, (float *)s->in2.contents);
            st = bm_cpu_aero_lifting_line_f32((float *)s->in0.contents, (float *)s->in1.contents,
                                              (float *)s->in2.contents, NULL, NULL, NULL,
                                              s->ref0, NULL, NULL, NULL, s->ref1, &s->ll_p, NULL);
            if (st != BM_OK) { avs_release(s); return st; }
            cands[n_cands++] = AC_ACC_10C;
            cands[n_cands++] = AC_GCD_10C;
            bytes = (double)(bm * 3ull + B * 64ull);
            flops = 4.0 * (double)B * ((2.0 / 3.0) * (double)M * M * M + 8.0 * M * M);
        } else if (kind == AVS_BEMT) {
            uint32_t B = s->d0, Nr = s->d1;
            if (Nr < 2u || Nr > BM_AERO_MAX_BEMT_STATIONS) {
                snprintf(message, message_size, "bemt Nr in [2,%u]", BM_AERO_MAX_BEMT_STATIONS);
                avs_release(s); return BM_ERR_ARG;
            }
            uint64_t bn = (uint64_t)B * Nr * 4ull;
            if (bn * 4ull > AVS_MAX_RAM_BYTES) {
                snprintf(message, message_size, "bemt exceeds 6 GiB cap");
                avs_release(s); return BM_ERR_MEMORY;
            }
            s->bemt_p = bm_aero_bemt_params_default(B, Nr, 3u, BM_AERO_BEMT_TURBINE, 0.80f, 5.0f);
            s->in0 = avs_alloc_shared((size_t)Nr * 32u);
            s->in1 = avs_alloc_shared((size_t)B * 16u);
            s->o0 = avs_alloc_shared((size_t)bn); s->o1 = avs_alloc_shared((size_t)B * 32u);
            s->b0 = avs_alloc_shared((size_t)bn); s->b1 = avs_alloc_shared((size_t)B * 32u);
            s->ref0 = (float *)malloc((size_t)bn);
            s->ref1 = (float *)malloc((size_t)B * 32u);
            s->ws_stride = (size_t)10u * Nr * 4u + 64u;
            s->ws_base = malloc(AVS_CPU_THREADS * s->ws_stride);
            if (!s->in0 || !s->in1 || !s->o0 || !s->o1 || !s->b0 || !s->b1 ||
                !s->ref0 || !s->ref1 || !s->ws_base) { avs_release(s); return BM_ERR_MEMORY; }
            avs_gen_bemt(B, Nr, (float *)s->in0.contents, (float *)s->in1.contents);
            st = bm_cpu_aero_bemt_f32((float *)s->in0.contents, NULL, (float *)s->in1.contents,
                                      s->ref0, NULL, NULL, NULL, NULL, s->ref1, &s->bemt_p, NULL);
            if (st != BM_OK) { avs_release(s); return st; }
            cands[n_cands++] = AC_VFORCE_10C;
            cands[n_cands++] = AC_GCD_10C;
            bytes = (double)(bn + B * 48ull + Nr * 32ull);
            flops = 400.0 * (double)B * Nr;
        } else {
            // AVS_FLUTTER
            uint32_t B = s->d0, Nm = s->d1;
            if (Nm == 0u || Nm > BM_AERO_MAX_FLUTTER_MODES) {
                snprintf(message, message_size, "flutter Nm in [1,%u]", BM_AERO_MAX_FLUTTER_MODES);
                avs_release(s); return BM_ERR_ARG;
            }
            uint32_t ns = (B % 16u == 0u) ? 16u : 1u;
            uint64_t bnn = (uint64_t)B * Nm * Nm * 4ull, bn = (uint64_t)B * Nm * 4ull;
            if (bnn * 7ull + bn * 6ull > AVS_MAX_RAM_BYTES) {
                snprintf(message, message_size, "flutter exceeds 6 GiB cap");
                avs_release(s); return BM_ERR_MEMORY;
            }
            s->flut_p = bm_aero_flutter_params_default(B, Nm);
            s->flut_p.n_speeds = ns;
            s->in0 = avs_alloc_shared((size_t)bnn); s->in1 = avs_alloc_shared((size_t)bnn);
            s->in2 = avs_alloc_shared((size_t)bnn); s->in3 = avs_alloc_shared((size_t)bnn);
            s->in4 = avs_alloc_shared((size_t)bnn); s->in5 = avs_alloc_shared((size_t)bnn);
            s->in6 = avs_alloc_shared((size_t)B * 16u);
            s->o0 = avs_alloc_shared((size_t)bn); s->o1 = avs_alloc_shared((size_t)bn);
            s->o2 = avs_alloc_shared((size_t)(B / ns) * 16u);
            s->b0 = avs_alloc_shared((size_t)bn); s->b1 = avs_alloc_shared((size_t)bn);
            s->b2 = avs_alloc_shared((size_t)(B / ns) * 16u);
            s->ref0 = (float *)malloc((size_t)bn);
            s->ref1 = (float *)malloc((size_t)bn);
            uint32_t N2 = Nm * 2u, NN = Nm * Nm;
            s->ws_stride = ((size_t)9u * NN + N2 * N2 + 10u * N2 + 6u * Nm + 32u) * 4u +
                           ((size_t)NN + Nm) * sizeof(__LAPACK_float_complex) + 64u;
            s->ws_base = malloc(AVS_CPU_THREADS * s->ws_stride);
            if (!s->in0 || !s->in1 || !s->in2 || !s->in3 || !s->in4 || !s->in5 || !s->in6 ||
                !s->o0 || !s->o1 || !s->o2 || !s->b0 || !s->b1 || !s->b2 ||
                !s->ref0 || !s->ref1 || !s->ws_base) { avs_release(s); return BM_ERR_MEMORY; }
            avs_gen_flutter(B, Nm, ns, (float *)s->in0.contents, (float *)s->in1.contents,
                            (float *)s->in2.contents, (float *)s->in3.contents,
                            (float *)s->in4.contents, (float *)s->in5.contents,
                            (float *)s->in6.contents);
            st = bm_cpu_aero_flutter_pk_f32(
                (float *)s->in0.contents, NULL, (float *)s->in1.contents, NULL,
                (float *)s->in2.contents, (float *)s->in3.contents,
                (float *)s->in4.contents, (float *)s->in5.contents,
                (float *)s->in6.contents, s->ref0, s->ref1, NULL, NULL, NULL,
                &s->flut_p, NULL);
            if (st != BM_OK) { avs_release(s); return st; }
            cands[n_cands++] = AC_ACC_10C;
            cands[n_cands++] = AC_GCD_10C;
            bytes = (double)(bnn * 6ull + bn * 2ull);
            flops = (double)B * (16.0 * (double)N2 * N2 * N2 + 12.0 * (double)Nm * Nm * Nm * Nm);
        }

        // Run ours once, apply --corrupt ours if requested, verify against CPU ref
        st = avs_run_ours_once(s);
        if (st != BM_OK) {
            snprintf(message, message_size, "ours failed: %s", bm_status_str(st));
            avs_release(s); return st;
        }
        if (request->corrupt == VS_OURS) avs_corrupt_side(s, VS_OURS);
        memset(pair, 0, sizeof *pair);
        pair->check_pass[VS_OURS] = avs_verify_side(
            s, VS_OURS, pair->check[VS_OURS], sizeof pair->check[VS_OURS]);

        // Trial every base candidate, pick fastest passing via shown_4g(med)
        double best_shown = INFINITY;
        int best_idx = -1;
        char trials_buf[192] = "";
        char last_fail[160] = "";
        size_t tpos = 0u;

        for (int ci = 0; ci < n_cands; ci++) {
            avs_cand c = cands[ci];
            bm_status cs = avs_run_base_once(s, c);
            char cnote[160] = "";
            int cpass = (cs == BM_OK) && avs_verify_side(s, VS_BASE, cnote, sizeof cnote);
            if (!cpass) snprintf(last_fail, sizeof last_fail, "%s:%s", avs_cand_name(c), cnote);
            double med = INFINITY;
            if (cpass) {
                uint64_t w0 = bm_cpu_now_ns();
                while (bm_cpu_now_ns() - w0 < AVS_TRIAL_WARM_NS) {
                    if (avs_run_base_once(s, c) != BM_OK) { cpass = 0; break; }
                    if (bm_cpu_now_ns() - w0 > 50000000ull) break;
                }
            }
            if (cpass) {
                double ts[AVS_TRIAL_SAMPLES];
                for (int r = 0; r < AVS_TRIAL_SAMPLES; r++) {
                    uint64_t t0 = bm_cpu_now_ns();
                    cs = avs_run_base_once(s, c);
                    uint64_t t1 = bm_cpu_now_ns();
                    if (cs != BM_OK) { cpass = 0; break; }
                    ts[r] = (double)(t1 - t0);
                }
                if (cpass) {
                    qsort(ts, AVS_TRIAL_SAMPLES, sizeof(double), avs_cmp_double);
                    med = ts[AVS_TRIAL_SAMPLES / 2];
                }
            }
            char entry[48];
            if (cpass && isfinite(med)) {
                snprintf(entry, sizeof entry, "%s=%.4g", avs_cand_name(c), med);
                double sh = avs_shown_4g(med);
                if (sh < best_shown) {
                    best_shown = sh;
                    best_idx = ci;
                }
            } else {
                snprintf(entry, sizeof entry, "%s=inf", avs_cand_name(c));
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
            avs_release(s); return BM_ERR_MISMATCH;
        }
        s->best_cand = cands[best_idx];
        st = avs_run_base_once(s, s->best_cand);
        if (st != BM_OK) { avs_release(s); return st; }
        if (request->corrupt == VS_BASE) avs_corrupt_side(s, VS_BASE);
        pair->check_pass[VS_BASE] = avs_verify_side(
            s, VS_BASE, pair->check[VS_BASE], sizeof pair->check[VS_BASE]);

        // Settle HETERO EMA calibration before timed blocks begin
        for (int w = 0; w < 4; w++) (void)avs_run_ours_once(s);

        pair->state = s;
        pair->sample = avs_sample;
        pair->release = avs_release;
        pair->bytes = bytes;
        pair->flops = flops;
        pair->calls = 1u;
        snprintf(pair->base_call, sizeof pair->base_call, "%s",
                 avs_cand_name(s->best_cand));
        snprintf(pair->trials, sizeof pair->trials, "%s", trials_buf);
        return BM_OK;
    }
}
