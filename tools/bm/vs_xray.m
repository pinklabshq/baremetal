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
#include <baremetal/timing.h>
#include <baremetal/xray.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

#define XRVS_MAX_MEM_BYTES ((uint64_t)6u << 30)
#define XRVS_PARTS 10u
#define XRVS_TRIAL_SAMPLES 3
#define XRVS_TRIAL_WARM_NS 10000000ull
#define XRVS_SPIN_TIMEOUT_NS 60000000000ull
#define XRVS_PI 3.14159265358979323846
#define XRVS_TWO_PI 6.28318530717958647692
#define XRVS_LN2 0.69314718055994530942
#define XRVS_RAD2DEG (180.0 / XRVS_PI)

typedef enum xrvs_case {
    XRVS_SFAC = 0,
    XRVS_DEBYE = 1,
    XRVS_RIET = 2,
    XRVS_CDI = 3,
    XRVS_BLOCH = 4,
    XRVS_SAXS = 5,
} xrvs_case;

typedef enum xrvs_cand {
    XC_GCD10 = 0,
    XC_VFORCE = 1,
    XC_VDSP = 2,
    XC_LAPACK = 3,
    XC_CHEEV = 4,
    XC_MG_EX1 = 5,
    XC_MG_EX1_EV = 6,
    XC_MG_EX0 = 7,
    XC_MG_EX0_EV = 8,
    XC_MG_L1 = 9,
    XC_MG_L1_EV = 10,
    XC_MG_L0 = 11,
    XC_MG_L0_EV = 12,
} xrvs_cand;

static const char *xrvs_cand_name(xrvs_cand c)
{
    switch (c) {
    case XC_GCD10: return "gcd10";
    case XC_VFORCE: return "vforce";
    case XC_VDSP: return "vdsp";
    case XC_LAPACK: return "newlap";
    case XC_CHEEV: return "cheev";
    case XC_MG_EX1: return "ex1";
    case XC_MG_EX1_EV: return "ex1.ev";
    case XC_MG_EX0: return "ex0";
    case XC_MG_EX0_EV: return "ex0.ev";
    case XC_MG_L1: return "l1";
    case XC_MG_L1_EV: return "l1.ev";
    case XC_MG_L0: return "l0";
    case XC_MG_L0_EV: return "l0.ev";
    }
    return "unk";
}

static int xrvs_is_mpsg(xrvs_cand c)
{
    return c >= XC_MG_EX1 && c <= XC_MG_L0_EV;
}

static int xrvs_mpsg_slot(xrvs_cand c)
{
    switch (c) {
    case XC_MG_EX1:
    case XC_MG_EX1_EV: return 0;
    case XC_MG_EX0:
    case XC_MG_EX0_EV: return 1;
    case XC_MG_L1:
    case XC_MG_L1_EV: return 2;
    case XC_MG_L0:
    case XC_MG_L0_EV: return 3;
    default: return -1;
    }
}

static int xrvs_mpsg_ev(xrvs_cand c)
{
    return c == XC_MG_EX1_EV || c == XC_MG_EX0_EV || c == XC_MG_L1_EV ||
           c == XC_MG_L0_EV;
}

static id<MTLDevice> g_xrvs_dev;
static id<MTLCommandQueue> g_xrvs_q;
static id<MTLSharedEvent> g_xrvs_ev;
static uint64_t g_xrvs_sig;

static bm_status open_xrvs_metal(char *message, size_t message_size)
{
    if (g_xrvs_dev != nil) return BM_OK;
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
    g_xrvs_dev = dev;
    g_xrvs_q = q;
    g_xrvs_ev = ev;
    return BM_OK;
}

static id<MTLBuffer> new_xrvs_sh(uint64_t bytes)
{
    const uint64_t len = bytes > 64ull ? bytes : 64ull;
    if (len > (uint64_t)UINT32_MAX) return nil;
    return [g_xrvs_dev newBufferWithLength:(NSUInteger)len
                                   options:MTLResourceStorageModeShared];
}

static inline bm_xray_buf xrvs_buf(id<MTLBuffer> b)
{
    return (bm_xray_buf){(__bridge void *)b, 0u};
}

static inline bm_xray_buf xrvs_null_buf(void)
{
    return (bm_xray_buf){NULL, 0u};
}

static bm_status wait_cb_xrvs(id<MTLCommandBuffer> cb, int use_event)
{
    if (use_event) {
        const uint64_t sig = ++g_xrvs_sig;
        [cb encodeSignalEvent:g_xrvs_ev value:sig];
        [cb commit];
        const uint64_t t0 = clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
        while (g_xrvs_ev.signaledValue < sig) {
            __asm__ volatile("yield");
            if (clock_gettime_nsec_np(CLOCK_UPTIME_RAW) - t0 > XRVS_SPIN_TIMEOUT_NS) {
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

static uint64_t xrvs_rng_next(uint64_t *st)
{
    uint64_t x = *st;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    *st = x;
    return x * 0x2545F4914F6CDD1Dull;
}

static float xrvs_u01(uint64_t *st)
{
    return (float)((xrvs_rng_next(st) >> 40) * (1.0 / 16777216.0));
}

static int xrvs_is_pow2(uint32_t x)
{
    return x != 0u && (x & (x - 1u)) == 0u;
}

static int xrvs_cmp_d(const void *a, const void *b)
{
    const double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}

static double xrvs_median_d(double *a, int n)
{
    qsort(a, (size_t)n, sizeof(double), xrvs_cmp_d);
    return (n & 1) ? a[n / 2] : 0.5 * (a[n / 2 - 1] + a[n / 2]);
}

static double xrvs_shown_4g(double ns)
{
    char buf[64];
    snprintf(buf, sizeof buf, "%.4g", ns);
    return strtod(buf, NULL);
}

static void xrvs_add_trial(char *dst, size_t sz, const char *name, double ns,
                           int ok)
{
    const size_t cur = strlen(dst);
    if (cur + 1u >= sz) return;
    snprintf(dst + cur, sz - cur, "%s%s=%.4g", cur > 0u ? " " : "", name,
             (ok && isfinite(ns)) ? ns : INFINITY);
}

static double xrvs_rel_l2(const float *a, const float *b, size_t n)
{
    double num = 0.0, den = 0.0;
    for (size_t i = 0u; i < n; i++) {
        if (!isfinite(a[i]) || !isfinite(b[i])) return INFINITY;
        const double d = (double)a[i] - (double)b[i];
        num += d * d;
        den += (double)b[i] * (double)b[i];
    }
    return den > 1e-24 ? sqrt(num / den) : sqrt(num);
}

// ---------------------------------------------------------------------------
// MPSGraph Compiled Step Wrapper (Zero libbaremetal Dependencies)
// ---------------------------------------------------------------------------

@interface BmXrMgStep : NSObject
@property(nonatomic, strong) MPSGraph *graph;
@property(nonatomic, strong) MPSGraphExecutable *exec;
@property(nonatomic, strong) MPSGraphExecutionDescriptor *execDesc;
@property(nonatomic, strong)
    NSDictionary<MPSGraphTensor *, MPSGraphTensorData *> *feeds;
@property(nonatomic, strong)
    NSDictionary<MPSGraphTensor *, MPSGraphTensorData *> *res;
@property(nonatomic, strong) NSArray<MPSGraphTensorData *> *execIn;
@property(nonatomic, strong) NSArray<MPSGraphTensorData *> *execOut;
@end

@implementation BmXrMgStep
@end

static BmXrMgStep *xrvs_compile_step(
    MPSGraph *g,
    NSDictionary<MPSGraphTensor *, MPSGraphTensorData *> *feeds,
    NSDictionary<MPSGraphTensor *, MPSGraphTensorData *> *res,
    MPSGraphOptimization opt, int use_exec)
{
    MPSGraphCompilationDescriptor *cd = [MPSGraphCompilationDescriptor new];
    cd.optimizationLevel = opt;
    BmXrMgStep *s = [BmXrMgStep new];
    s.graph = g;
    s.feeds = feeds;
    s.res = res;
    if (use_exec) {
        NSMutableDictionary<MPSGraphTensor *, MPSGraphShapedType *> *ft =
            [NSMutableDictionary new];
        for (MPSGraphTensor *k in feeds) {
            MPSGraphTensorData *td = feeds[k];
            ft[k] = [[MPSGraphShapedType alloc] initWithShape:td.shape
                                                     dataType:td.dataType];
        }
        MPSGraphDevice *gdev = [MPSGraphDevice deviceWithMTLDevice:g_xrvs_dev];
        MPSGraphExecutable *ex = nil;
        @try {
            ex = [g compileWithDevice:gdev
                                feeds:ft
                        targetTensors:res.allKeys
                     targetOperations:nil
                compilationDescriptor:cd];
        } @catch (NSException *e) {
            (void)e;
            return nil;
        }
        if (ex == nil) return nil;
        NSMutableArray<MPSGraphTensorData *> *oi = [NSMutableArray new];
        for (MPSGraphTensor *t in ex.feedTensors) {
            MPSGraphTensorData *td = feeds[t];
            if (td == nil) return nil;
            [oi addObject:td];
        }
        NSMutableArray<MPSGraphTensorData *> *oo = [NSMutableArray new];
        for (MPSGraphTensor *t in ex.targetTensors) {
            MPSGraphTensorData *td = res[t];
            if (td == nil) return nil;
            [oo addObject:td];
        }
        s.exec = ex;
        s.execIn = oi;
        s.execOut = oo;
    } else {
        MPSGraphExecutionDescriptor *ed = [MPSGraphExecutionDescriptor new];
        ed.compilationDescriptor = cd;
        s.execDesc = ed;
    }
    return s;
}

static bm_status xrvs_run_step(BmXrMgStep *step, int use_event)
{
    if (step == nil) return BM_ERR_UNSUPPORTED;
    @autoreleasepool {
        MPSCommandBuffer *mcb =
            [MPSCommandBuffer commandBufferFromCommandQueue:g_xrvs_q];
        if (mcb == nil) return BM_ERR_METAL;
        if (step.exec != nil) {
            [step.exec encodeToCommandBuffer:mcb
                                 inputsArray:step.execIn
                                resultsArray:step.execOut
                         executionDescriptor:nil];
        } else {
            [step.graph encodeToCommandBuffer:mcb
                                        feeds:step.feeds
                             targetOperations:nil
                            resultsDictionary:step.res
                          executionDescriptor:step.execDesc];
        }
        return wait_cb_xrvs(mcb, use_event);
    }
}

static void xrvs_build_variants(
    BmXrMgStep *__strong slots[4], MPSGraph *g,
    NSDictionary<MPSGraphTensor *, MPSGraphTensorData *> *feeds,
    NSDictionary<MPSGraphTensor *, MPSGraphTensorData *> *res)
{
    slots[0] = xrvs_compile_step(g, feeds, res, MPSGraphOptimizationLevel1, 1);
    slots[1] = xrvs_compile_step(g, feeds, res, MPSGraphOptimizationLevel0, 1);
    slots[2] = xrvs_compile_step(g, feeds, res, MPSGraphOptimizationLevel1, 0);
    slots[3] = xrvs_compile_step(g, feeds, res, MPSGraphOptimizationLevel0, 0);
}

// ---------------------------------------------------------------------------
// Shared Benchmark State
// ---------------------------------------------------------------------------

@interface BmXrVsState : NSObject {
  @public
    xrvs_case kind;
    xrvs_cand base_cand;
    bm_gpu_xray *ctx;

    bm_xray_sfac_params p_sfac;
    bm_xray_debye_params p_debye;
    bm_xray_rietveld_params p_riet;
    bm_xray_cdi3d_params p_cdi;
    bm_xray_bloch_params p_bloch;
    bm_xray_saxs_params p_saxs;

    // Shared Metal buffers for OURS side
    id<MTLBuffer> m_in0, m_in1, m_in2, m_in3, m_in4, m_in5;
    id<MTLBuffer> m_out0, m_out1, m_out2;

    // Separate Metal buffers for BASE (MPSGraph) side
    id<MTLBuffer> g_in0, g_in1, g_in2, g_in3, g_in4, g_in5;
    id<MTLBuffer> g_out0, g_out1, g_out2;
    BmXrMgStep *mg[4];

    // Host arrays for CPU Apple baselines (zero-malloc timed loops)
    float *b_f0, *b_f1, *b_f2, *b_f3, *b_f4;
    uint32_t *b_u0;
    float *b_out0, *b_out1, *b_out2;
    // Per-thread preallocated scratch for zero-malloc Apple CPU baselines
    float *w0, *w1, *w2, *w3, *w4, *w5;
    int *wi0;
    size_t w0_stride, w1_stride, w2_stride, wi0_stride;
    // vDSP FFT setups for 3D CDI baseline
    FFTSetup vdsp_fx, vdsp_fy, vdsp_fz;
    uint32_t lnx, lny, lnz;
}
@end

@implementation BmXrVsState
- (void)dealloc
{
    if (ctx != NULL) bm_gpu_xray_free(ctx);
    if (vdsp_fz != NULL && vdsp_fz != vdsp_fx && vdsp_fz != vdsp_fy)
        vDSP_destroy_fftsetup(vdsp_fz);
    if (vdsp_fy != NULL && vdsp_fy != vdsp_fx)
        vDSP_destroy_fftsetup(vdsp_fy);
    if (vdsp_fx != NULL) vDSP_destroy_fftsetup(vdsp_fx);
    free(b_f0); free(b_f1); free(b_f2); free(b_f3); free(b_f4);
    free(b_u0);
    free(b_out0); free(b_out1); free(b_out2);
    free(w0); free(w1); free(w2); free(w3); free(w4); free(w5);
    free(wi0);
}
@end

// ---------------------------------------------------------------------------
// Pillar 1 Apple Baselines: Bragg Structure Factors (Zero bm_* Calls)
// ---------------------------------------------------------------------------

static void xrvs_sfac_gcd10(BmXrVsState *st)
{
    const uint32_t nr = st->p_sfac.n_refl;
    const uint32_t na = st->p_sfac.n_atoms;
    const uint32_t nt = st->p_sfac.n_types;
    const float g11 = st->p_sfac.g_star[0], g22 = st->p_sfac.g_star[1], g33 = st->p_sfac.g_star[2];
    const float *hkl = st->b_f0, *atoms = st->b_f1, *cm = st->b_f2;
    const uint32_t *ty = st->b_u0;
    float *out = st->b_out0;
    dispatch_apply(XRVS_PARTS, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), ^(size_t part) {
        uint32_t ch = (nr + XRVS_PARTS - 1u) / XRVS_PARTS;
        uint32_t r0 = (uint32_t)part * ch;
        uint32_t r1 = r0 + ch;
        if (r1 > nr) r1 = nr;
        float fre[64], fim[64];
        for (uint32_t r = r0; r < r1; r++) {
            float h = hkl[4u * r], k = hkl[4u * r + 1u], l = hkl[4u * r + 2u];
            float s2 = 0.25f * (g11 * h * h + g22 * k * k + g33 * l * l);
            for (uint32_t t = 0u; t < nt; t++) {
                const float *c = cm + (size_t)t * 12u;
                float f = c[8] + c[9];
                for (int m = 0; m < 4; m++) f += c[m] * expf(-c[4 + m] * s2);
                fre[t] = f; fim[t] = c[10];
            }
            float ar = 0.0f, ai = 0.0f;
            for (uint32_t j = 0u; j < na; j++) {
                const float *a = atoms + (size_t)j * 8u;
                float u = h * a[0] + k * a[1] + l * a[2];
                float ang = (float)XRVS_TWO_PI * (u - rintf(u));
                float sp = sinf(ang), cp = cosf(ang);
                float dw = a[3] * expf(-a[4] * s2);
                uint32_t tj = ty[j];
                float fr = fre[tj] * dw, fi = fim[tj] * dw;
                ar += fr * cp - fi * sp;
                ai += fr * sp + fi * cp;
            }
            out[4u * r] = ar;
            out[4u * r + 1u] = ai;
            out[4u * r + 2u] = ar * ar + ai * ai;
            out[4u * r + 3u] = (ar == 0.0f && ai == 0.0f) ? 0.0f : atan2f(ai, ar);
        }
    });
}

// Strong Accelerate cblas_sgemm + vForce (vvsincosf / vvexpf) 10-core baseline
static void xrvs_sfac_vforce(BmXrVsState *st)
{
    const uint32_t nr = st->p_sfac.n_refl;
    const uint32_t na = st->p_sfac.n_atoms;
    const uint32_t nt = st->p_sfac.n_types;
    const float g11 = st->p_sfac.g_star[0], g22 = st->p_sfac.g_star[1], g33 = st->p_sfac.g_star[2];
    const float *hkl = st->b_f0, *atoms = st->b_f1, *cm = st->b_f2;
    const float *xyz_t = st->b_f3; // prepacked [3, na]
    const uint32_t *ty = st->b_u0;
    float *out = st->b_out0;
    const uint32_t blk = 64u;

    dispatch_apply(XRVS_PARTS, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), ^(size_t part) {
        uint32_t ch = (nr + XRVS_PARTS - 1u) / XRVS_PARTS;
        uint32_t r0 = (uint32_t)part * ch;
        uint32_t r1 = r0 + ch;
        if (r1 > nr) r1 = nr;
        float *ang = st->w0 + part * st->w0_stride;
        float *sa = st->w1 + part * st->w0_stride;
        float *ca = st->w2 + part * st->w0_stride;
        float *dw = st->w3 + part * st->w0_stride;
        float *h3 = st->w4 + part * (size_t)blk * 4u;
        float fre[64], fim[64];

        for (uint32_t rb = r0; rb < r1; rb += blk) {
            uint32_t cnt = (r1 - rb) < blk ? (r1 - rb) : blk;
            for (uint32_t i = 0u; i < cnt; i++) {
                h3[3u * i + 0u] = hkl[4u * (rb + i) + 0u];
                h3[3u * i + 1u] = hkl[4u * (rb + i) + 1u];
                h3[3u * i + 2u] = hkl[4u * (rb + i) + 2u];
            }
            // ang[cnt, na] = (2*pi) * H[cnt, 3] @ XYZ[3, na]
            cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                        (int)cnt, (int)na, 3, (float)XRVS_TWO_PI,
                        h3, 3, xyz_t, (int)na, 0.0f, ang, (int)na);
            int tot = (int)(cnt * na);
            vvsincosf(sa, ca, ang, &tot);

            for (uint32_t i = 0u; i < cnt; i++) {
                float h = h3[3u * i], k = h3[3u * i + 1u], l = h3[3u * i + 2u];
                float s2 = 0.25f * (g11 * h * h + g22 * k * k + g33 * l * l);
                for (uint32_t j = 0u; j < na; j++) dw[(size_t)i * na + j] = -atoms[8u * j + 4u] * s2;
            }
            vvexpf(dw, dw, &tot);

            for (uint32_t i = 0u; i < cnt; i++) {
                float h = h3[3u * i], k = h3[3u * i + 1u], l = h3[3u * i + 2u];
                float s2 = 0.25f * (g11 * h * h + g22 * k * k + g33 * l * l);
                for (uint32_t t = 0u; t < nt; t++) {
                    const float *c = cm + (size_t)t * 12u;
                    float f = c[8] + c[9];
                    for (int m = 0; m < 4; m++) f += c[m] * expf(-c[4 + m] * s2);
                    fre[t] = f; fim[t] = c[10];
                }
                const float *si = sa + (size_t)i * na;
                const float *ci = ca + (size_t)i * na;
                const float *di = dw + (size_t)i * na;
                float ar = 0.0f, ai = 0.0f;
                for (uint32_t j = 0u; j < na; j++) {
                    float w = atoms[8u * j + 3u] * di[j];
                    uint32_t tj = ty[j];
                    float fr = fre[tj] * w, fi = fim[tj] * w;
                    ar += fr * ci[j] - fi * si[j];
                    ai += fr * si[j] + fi * ci[j];
                }
                uint32_t r = rb + i;
                out[4u * r] = ar;
                out[4u * r + 1u] = ai;
                out[4u * r + 2u] = ar * ar + ai * ai;
                out[4u * r + 3u] = (ar == 0.0f && ai == 0.0f) ? 0.0f : atan2f(ai, ar);
            }
        }
    });
}

static void build_sfac_mpsgraphs(BmXrVsState *st)
{
    const uint32_t nr = st->p_sfac.n_refl;
    const uint32_t na = st->p_sfac.n_atoms;
    const uint32_t nt = st->p_sfac.n_types;
    // Cap dense [nr, na] intermediate to <= 256 MiB
    if ((uint64_t)nr * na * 4ull > (256ull << 20)) return;
    @autoreleasepool {
        MPSGraph *g = [MPSGraph new];
        // Pre-packed inputs for clean MPSGraph:
        // g_in0: hkl [nr, 3], g_in1: xyz [3, na], g_in2: occ_b [2, na] ({occ}, {B_iso}),
        // g_in3: atom_cm_a [na, 4], g_in4: atom_cm_b [na, 4], g_in5: atom_cm_cf [na, 2] ({c+f'}, {f''})
        MPSGraphTensor *t_hkl = [g placeholderWithShape:@[@(nr), @3] dataType:MPSDataTypeFloat32 name:@"hkl"];
        MPSGraphTensor *t_xyz = [g placeholderWithShape:@[@3, @(na)] dataType:MPSDataTypeFloat32 name:@"xyz"];
        MPSGraphTensor *t_occ = [g placeholderWithShape:@[@1, @(na)] dataType:MPSDataTypeFloat32 name:@"occ"];
        MPSGraphTensor *t_bis = [g placeholderWithShape:@[@1, @(na)] dataType:MPSDataTypeFloat32 name:@"bis"];
        MPSGraphTensor *t_cm = [g placeholderWithShape:@[@(nt), @12] dataType:MPSDataTypeFloat32 name:@"cm"];
        MPSGraphTensor *t_oh = [g placeholderWithShape:@[@(nt), @(na)] dataType:MPSDataTypeFloat32 name:@"oh"];

        // s2 [nr, 1] = 0.25 * (g11*h^2 + g22*k^2 + g33*l^2)
        MPSGraphTensor *h2 = [g squareWithTensor:t_hkl name:nil];
        float gvec[3] = {0.25f * st->p_sfac.g_star[0], 0.25f * st->p_sfac.g_star[1], 0.25f * st->p_sfac.g_star[2]};
        MPSGraphTensor *t_gv = [g constantWithData:[NSData dataWithBytes:gvec length:sizeof gvec]
                                            shape:@[@3, @1] dataType:MPSDataTypeFloat32];
        MPSGraphTensor *s2 = [g matrixMultiplicationWithPrimaryTensor:h2 secondaryTensor:t_gv name:nil]; // [nr, 1]

        // Form factor per species: f_re[nr, nt], f_im[1, nt]
        MPSGraphTensor *c8 = [g sliceTensor:t_cm dimension:1 start:8 length:1 name:nil]; // [nt, 1]
        MPSGraphTensor *c9 = [g sliceTensor:t_cm dimension:1 start:9 length:1 name:nil];
        MPSGraphTensor *c10 = [g sliceTensor:t_cm dimension:1 start:10 length:1 name:nil];
        MPSGraphTensor *f_re_t = [g transposeTensor:[g additionWithPrimaryTensor:c8 secondaryTensor:c9 name:nil]
                                          dimension:0 withDimension:1 name:nil]; // [1, nt]
        MPSGraphTensor *f_im_t = [g transposeTensor:c10 dimension:0 withDimension:1 name:nil]; // [1, nt]
        MPSGraphTensor *neg1 = [g constantWithScalar:-1.0 dataType:MPSDataTypeFloat32];
        MPSGraphTensor *ns2 = [g multiplicationWithPrimaryTensor:s2 secondaryTensor:neg1 name:nil];
        for (int m = 0; m < 4; m++) {
            MPSGraphTensor *am = [g transposeTensor:[g sliceTensor:t_cm dimension:1 start:m length:1 name:nil]
                                          dimension:0 withDimension:1 name:nil]; // [1, nt]
            MPSGraphTensor *bm = [g transposeTensor:[g sliceTensor:t_cm dimension:1 start:4 + m length:1 name:nil]
                                          dimension:0 withDimension:1 name:nil]; // [1, nt]
            MPSGraphTensor *ex = [g exponentWithTensor:[g multiplicationWithPrimaryTensor:ns2 secondaryTensor:bm name:nil] name:nil];
            f_re_t = [g additionWithPrimaryTensor:f_re_t
                                  secondaryTensor:[g multiplicationWithPrimaryTensor:am secondaryTensor:ex name:nil] name:nil];
        }
        // Map species -> atoms: f_re_a [nr, na] = f_re_t @ oh, f_im_a [1, na] = f_im_t @ oh
        MPSGraphTensor *f_re_a = [g matrixMultiplicationWithPrimaryTensor:f_re_t secondaryTensor:t_oh name:nil];
        MPSGraphTensor *f_im_a = [g matrixMultiplicationWithPrimaryTensor:f_im_t secondaryTensor:t_oh name:nil];

        // DW [nr, na] = occ * exp(-s2 * bis)
        MPSGraphTensor *dw = [g multiplicationWithPrimaryTensor:t_occ
            secondaryTensor:[g exponentWithTensor:[g multiplicationWithPrimaryTensor:ns2 secondaryTensor:t_bis name:nil] name:nil] name:nil];
        MPSGraphTensor *fr = [g multiplicationWithPrimaryTensor:f_re_a secondaryTensor:dw name:nil];
        MPSGraphTensor *fi = [g multiplicationWithPrimaryTensor:f_im_a secondaryTensor:dw name:nil];

        // Phase angle: 2*pi * (hkl @ xyz)
        MPSGraphTensor *tp = [g constantWithScalar:XRVS_TWO_PI dataType:MPSDataTypeFloat32];
        MPSGraphTensor *ang = [g multiplicationWithPrimaryTensor:[g matrixMultiplicationWithPrimaryTensor:t_hkl secondaryTensor:t_xyz name:nil]
                                                 secondaryTensor:tp name:nil];
        MPSGraphTensor *cp = [g cosWithTensor:ang name:nil];
        MPSGraphTensor *sp = [g sinWithTensor:ang name:nil];

        MPSGraphTensor *re_m = [g subtractionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:fr secondaryTensor:cp name:nil]
                                               secondaryTensor:[g multiplicationWithPrimaryTensor:fi secondaryTensor:sp name:nil] name:nil];
        MPSGraphTensor *im_m = [g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:fr secondaryTensor:sp name:nil]
                                            secondaryTensor:[g multiplicationWithPrimaryTensor:fi secondaryTensor:cp name:nil] name:nil];
        MPSGraphTensor *re = [g reductionSumWithTensor:re_m axis:1 name:nil]; // [nr, 1]
        MPSGraphTensor *im = [g reductionSumWithTensor:im_m axis:1 name:nil]; // [nr, 1]
        MPSGraphTensor *inten = [g additionWithPrimaryTensor:[g squareWithTensor:re name:nil]
                                             secondaryTensor:[g squareWithTensor:im name:nil] name:nil];
        MPSGraphTensor *ph = [g atan2WithPrimaryTensor:im secondaryTensor:re name:nil];
        MPSGraphTensor *fout = [g concatTensors:@[re, im, inten, ph] dimension:1 name:@"fout"];

        MPSGraphTensorData *d0 = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->g_in0 shape:@[@(nr), @3] dataType:MPSDataTypeFloat32];
        MPSGraphTensorData *d1 = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->g_in1 shape:@[@3, @(na)] dataType:MPSDataTypeFloat32];
        MPSGraphTensorData *d2 = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->g_in2 shape:@[@1, @(na)] dataType:MPSDataTypeFloat32];
        MPSGraphTensorData *d3 = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->g_in3 shape:@[@1, @(na)] dataType:MPSDataTypeFloat32];
        MPSGraphTensorData *d4 = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->g_in4 shape:@[@(nt), @12] dataType:MPSDataTypeFloat32];
        MPSGraphTensorData *d5 = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->g_in5 shape:@[@(nt), @(na)] dataType:MPSDataTypeFloat32];
        MPSGraphTensorData *do0 = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->g_out0 shape:@[@(nr), @4] dataType:MPSDataTypeFloat32];
        xrvs_build_variants(st->mg, g, @{t_hkl: d0, t_xyz: d1, t_occ: d2, t_bis: d3, t_cm: d4, t_oh: d5}, @{fout: do0});
    }
}

// ---------------------------------------------------------------------------
// Pillar 2 Apple Baselines: Debye I(Q), S(Q), G(r) (Zero bm_* Calls)
// ---------------------------------------------------------------------------

static void xrvs_debye_gr_cpu(const float *qv, const float *sq, const float *rv,
                              float *gr, uint32_t nq, uint32_t nr, uint32_t flags)
{
    double qmax = (double)qv[nq - 1u];
    int lorch = (flags & BM_XRAY_DEBYE_FLAG_LORCH) != 0u;
    double scale = 2.0 / XRVS_PI;
    for (uint32_t k = 0u; k < nr; k++) {
        double r = (double)rv[k], acc = 0.0;
        for (uint32_t m = 0u; m < nq; m++) {
            double q = (double)qv[m];
            double w = 0.0;
            if (nq > 1u) {
                if (m == 0u) w = 0.5 * ((double)qv[1] - q);
                else if (m + 1u == nq) w = 0.5 * (q - (double)qv[m - 1u]);
                else w = 0.5 * ((double)qv[m + 1u] - (double)qv[m - 1u]);
            }
            double wl = 1.0;
            if (lorch && qmax > 0.0) {
                double u = XRVS_PI * q / qmax;
                wl = u < 1e-6 ? 1.0 : sin(u) / u;
            }
            acc += w * q * ((double)sq[m] - 1.0) * wl * sin(q * r);
        }
        gr[k] = (float)(scale * acc);
    }
}

static void xrvs_debye_gcd10(BmXrVsState *st)
{
    const uint32_t n = st->p_debye.n_atoms, nt = st->p_debye.n_types;
    const uint32_t nq = st->p_debye.n_q, nr = st->p_debye.n_r;
    const float *atoms = st->b_f0, *cm = st->b_f1, *qv = st->b_f2, *rv = st->b_f3;
    const uint32_t *ty = st->b_u0;
    float *iq = st->b_out0, *sq = st->b_out1, *gr = st->b_out2;

    uint32_t cnt[64];
    memset(cnt, 0, sizeof cnt);
    for (uint32_t i = 0u; i < n; i++) cnt[ty[i]]++;
    const uint32_t *cnt_p = cnt;

    dispatch_apply(XRVS_PARTS, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), ^(size_t part) {
        uint32_t ch = (nq + XRVS_PARTS - 1u) / XRVS_PARTS;
        uint32_t q0 = (uint32_t)part * ch, q1 = q0 + ch;
        if (q1 > nq) q1 = nq;
        float ft[64];
        for (uint32_t m = q0; m < q1; m++) {
            float q = qv[m], qhs = -0.5f * q * q;
            float s = q / (float)(4.0 * XRVS_PI), s2 = s * s;
            double sf2 = 0.0, sf = 0.0;
            for (uint32_t t = 0u; t < nt; t++) {
                const float *c = cm + (size_t)t * 12u;
                float fv = c[8] + c[9];
                for (int k = 0; k < 4; k++) fv += c[k] * expf(-c[4 + k] * s2);
                ft[t] = fv;
                sf2 += (double)cnt_p[t] * (double)fv * fv;
                sf += (double)cnt_p[t] * (double)fv;
            }
            double psum = 0.0;
            for (uint32_t i = 0u; i < n; i++) {
                float xi = atoms[4u * i], yi = atoms[4u * i + 1u], zi = atoms[4u * i + 2u];
                float si2 = atoms[4u * i + 3u] * atoms[4u * i + 3u];
                float fi = ft[ty[i]];
                for (uint32_t j = i + 1u; j < n; j++) {
                    float dx = xi - atoms[4u * j], dy = yi - atoms[4u * j + 1u], dz = zi - atoms[4u * j + 2u];
                    float r = sqrtf(dx * dx + dy * dy + dz * dz);
                    float x = q * r;
                    float sinc = x < 1e-3f ? (1.0f - x * x / 6.0f) : (sinf(x) / x);
                    float s2p = si2 + atoms[4u * j + 3u] * atoms[4u * j + 3u];
                    psum += (double)(fi * ft[ty[j]] * sinc * expf(qhs * s2p));
                }
            }
            iq[m] = (float)(sf2 + 2.0 * psum);
            double fm = sf / (double)n;
            sq[m] = (float)(1.0 + (2.0 * psum) / ((double)n * fm * fm));
        }
    });
    xrvs_debye_gr_cpu(qv, sq, rv, gr, nq, nr, st->p_debye.flags);
}

static void xrvs_debye_vforce(BmXrVsState *st)
{
    const uint32_t n = st->p_debye.n_atoms, nt = st->p_debye.n_types;
    const uint32_t nq = st->p_debye.n_q, nr = st->p_debye.n_r;
    const float *atoms = st->b_f0, *cm = st->b_f1, *qv = st->b_f2, *rv = st->b_f3;
    const uint32_t *ty = st->b_u0;
    float *iq = st->b_out0, *sq = st->b_out1, *gr = st->b_out2;

    uint32_t cnt[64];
    memset(cnt, 0, sizeof cnt);
    for (uint32_t i = 0u; i < n; i++) cnt[ty[i]]++;

    // Precompute f_t[m, t] once across Q, then parallelize rows of i across 10 cores
    // using vForce vvsqrtf / vvsinf / vvexpf into per-thread accumulators!
    float *ft_all = st->w4; // [nq, nt]
    float *sf2_all = st->w5; // [nq]
    float *fm_all = sf2_all + nq;
    for (uint32_t m = 0u; m < nq; m++) {
        float s = qv[m] / (float)(4.0 * XRVS_PI), s2 = s * s;
        double sf2 = 0.0, sf = 0.0;
        for (uint32_t t = 0u; t < nt; t++) {
            const float *c = cm + (size_t)t * 12u;
            float fv = c[8] + c[9];
            for (int k = 0; k < 4; k++) fv += c[k] * expf(-c[4 + k] * s2);
            ft_all[m * nt + t] = fv;
            sf2 += (double)cnt[t] * (double)fv * fv;
            sf += (double)cnt[t] * (double)fv;
        }
        sf2_all[m] = (float)sf2;
        fm_all[m] = (float)(sf / (double)n);
    }

    float *part_acc = st->w3; // [XRVS_PARTS, nq]
    memset(part_acc, 0, (size_t)XRVS_PARTS * nq * sizeof(float));

    dispatch_apply(XRVS_PARTS, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), ^(size_t part) {
        float *rb = st->w0 + part * st->w0_stride; // [n]
        float *xb = st->w1 + part * st->w0_stride; // [n]
        float *eb = st->w2 + part * st->w0_stride; // [n]
        float *acc = part_acc + part * nq;

        // Cyclic row distribution for exact upper-triangle load balance
        for (uint32_t i = (uint32_t)part; i < n; i += XRVS_PARTS) {
            uint32_t rem = n - 1u - i;
            if (rem == 0u) continue;
            float xi = atoms[4u * i], yi = atoms[4u * i + 1u], zi = atoms[4u * i + 2u];
            float si2 = atoms[4u * i + 3u] * atoms[4u * i + 3u];
            uint32_t ti = ty[i];
            for (uint32_t k = 0u; k < rem; k++) {
                uint32_t j = i + 1u + k;
                float dx = xi - atoms[4u * j], dy = yi - atoms[4u * j + 1u], dz = zi - atoms[4u * j + 2u];
                rb[k] = dx * dx + dy * dy + dz * dz;
            }
            int irem = (int)rem;
            vvsqrtf(rb, rb, &irem);
            for (uint32_t m = 0u; m < nq; m++) {
                float q = qv[m], qhs = -0.5f * q * q;
                float fi = ft_all[m * nt + ti];
                vDSP_vsmul(rb, 1, &q, xb, 1, rem);
                vvsinf(eb, xb, &irem);
                float sum = 0.0f;
                for (uint32_t k = 0u; k < rem; k++) {
                    uint32_t j = i + 1u + k;
                    float x = xb[k];
                    float sinc = x < 1e-3f ? (1.0f - x * x / 6.0f) : (eb[k] / x);
                    float s2p = si2 + atoms[4u * j + 3u] * atoms[4u * j + 3u];
                    sum += fi * ft_all[m * nt + ty[j]] * sinc * expf(qhs * s2p);
                }
                acc[m] += sum;
            }
        }
    });

    for (uint32_t m = 0u; m < nq; m++) {
        double psum = 0.0;
        for (uint32_t p = 0u; p < XRVS_PARTS; p++) psum += (double)part_acc[p * nq + m];
        iq[m] = (float)((double)sf2_all[m] + 2.0 * psum);
        double fm = (double)fm_all[m];
        sq[m] = (float)(1.0 + (2.0 * psum) / ((double)n * fm * fm));
    }
    xrvs_debye_gr_cpu(qv, sq, rv, gr, nq, nr, st->p_debye.flags);
}

static void build_debye_mpsgraphs(BmXrVsState *st)
{
    const uint32_t n = st->p_debye.n_atoms, nt = st->p_debye.n_types;
    const uint32_t nq = st->p_debye.n_q, nr = st->p_debye.n_r;
    // Cap pairwise R [n, n] at <= 64 MiB (n <= 4096)
    if ((uint64_t)n * n * 4ull > (64ull << 20)) return;
    @autoreleasepool {
        MPSGraph *g = [MPSGraph new];
        // g_in0: xyz [n, 3], g_in1: sig2 [n, 1], g_in2: oh [n, nt],
        // g_in3: cm [nt, 12], g_in4: q [nq, 1], g_in5: r [1, nr]
        MPSGraphTensor *t_xyz = [g placeholderWithShape:@[@(n), @3] dataType:MPSDataTypeFloat32 name:@"xyz"];
        MPSGraphTensor *t_s2a = [g placeholderWithShape:@[@(n), @1] dataType:MPSDataTypeFloat32 name:@"s2a"];
        MPSGraphTensor *t_oh = [g placeholderWithShape:@[@(n), @(nt)] dataType:MPSDataTypeFloat32 name:@"oh"];
        MPSGraphTensor *t_cm = [g placeholderWithShape:@[@(nt), @12] dataType:MPSDataTypeFloat32 name:@"cm"];
        MPSGraphTensor *t_q = [g placeholderWithShape:@[@(nq), @1] dataType:MPSDataTypeFloat32 name:@"q"];
        MPSGraphTensor *t_r = [g placeholderWithShape:@[@1, @(nr)] dataType:MPSDataTypeFloat32 name:@"r"];

        // Pairwise distance matrix R [n, n] via ||x||^2 + ||x||^2^T - 2 X X^T
        MPSGraphTensor *n2 = [g reductionSumWithTensor:[g squareWithTensor:t_xyz name:nil] axis:1 name:nil]; // [n, 1]
        MPSGraphTensor *n2t = [g transposeTensor:n2 dimension:0 withDimension:1 name:nil];
        MPSGraphTensor *xxt = [g matrixMultiplicationWithPrimaryTensor:t_xyz
            secondaryTensor:[g transposeTensor:t_xyz dimension:0 withDimension:1 name:nil] name:nil];
        MPSGraphTensor *m2 = [g constantWithScalar:-2.0 dataType:MPSDataTypeFloat32];
        MPSGraphTensor *dist2 = [g additionWithPrimaryTensor:[g additionWithPrimaryTensor:n2 secondaryTensor:n2t name:nil]
                                          secondaryTensor:[g multiplicationWithPrimaryTensor:xxt secondaryTensor:m2 name:nil] name:nil];
        MPSGraphTensor *zero = [g constantWithScalar:0.0 dataType:MPSDataTypeFloat32];
        MPSGraphTensor *R = [g squareRootWithTensor:[g maximumWithPrimaryTensor:dist2 secondaryTensor:zero name:nil] name:nil]; // [n, n]
        // s2_pair [n, n] = s2a + s2a^T (diagonal zeroed via mask)
        MPSGraphTensor *S2p = [g additionWithPrimaryTensor:t_s2a
            secondaryTensor:[g transposeTensor:t_s2a dimension:0 withDimension:1 name:nil] name:nil];

        // Form factors ft [nq, nt]
        MPSGraphTensor *inv4pi = [g constantWithScalar:1.0 / (4.0 * XRVS_PI) dataType:MPSDataTypeFloat32];
        MPSGraphTensor *sq2 = [g squareWithTensor:[g multiplicationWithPrimaryTensor:t_q secondaryTensor:inv4pi name:nil] name:nil];
        MPSGraphTensor *nsq2 = [g negativeWithTensor:sq2 name:nil];
        MPSGraphTensor *c8 = [g sliceTensor:t_cm dimension:1 start:8 length:1 name:nil];
        MPSGraphTensor *c9 = [g sliceTensor:t_cm dimension:1 start:9 length:1 name:nil];
        MPSGraphTensor *ft = [g transposeTensor:[g additionWithPrimaryTensor:c8 secondaryTensor:c9 name:nil]
                                      dimension:0 withDimension:1 name:nil]; // [1, nt]
        for (int k = 0; k < 4; k++) {
            MPSGraphTensor *ak = [g transposeTensor:[g sliceTensor:t_cm dimension:1 start:k length:1 name:nil] dimension:0 withDimension:1 name:nil];
            MPSGraphTensor *bk = [g transposeTensor:[g sliceTensor:t_cm dimension:1 start:4 + k length:1 name:nil] dimension:0 withDimension:1 name:nil];
            ft = [g additionWithPrimaryTensor:ft
                              secondaryTensor:[g multiplicationWithPrimaryTensor:ak
                                  secondaryTensor:[g exponentWithTensor:[g multiplicationWithPrimaryTensor:nsq2 secondaryTensor:bk name:nil] name:nil] name:nil] name:nil];
        }
        // Chunk Q-bins into unrolled parallel batches (<= 128 MiB per chunk, zero forLoop/scatter)
        uint32_t q_chunk = 32u;
        while (q_chunk > 1u && (uint64_t)q_chunk * n * n * 4ull > (128ull << 20)) q_chunk >>= 1;
        MPSGraphTensor *eps = [g constantWithScalar:1e-6 dataType:MPSDataTypeFloat32];
        MPSGraphTensor *one = [g constantWithScalar:1.0 dataType:MPSDataTypeFloat32];
        MPSGraphTensor *mh = [g constantWithScalar:-0.5 dataType:MPSDataTypeFloat32];
        MPSGraphTensor *inv_n = [g constantWithScalar:1.0 / (double)n dataType:MPSDataTypeFloat32];
        MPSGraphTensor *t_n = [g constantWithScalar:(double)n dataType:MPSDataTypeFloat32];
        MPSGraphTensor *R3 = [g reshapeTensor:R withShape:@[@1, @(n), @(n)] name:nil];
        MPSGraphTensor *S2p3 = [g reshapeTensor:S2p withShape:@[@1, @(n), @(n)] name:nil];
        // Exact i != j off-diagonal mask (immune to float32 ||x||^2 - x.x cancellation on diagonal!)
        MPSGraphTensor *r_idx = [g coordinateAlongAxis:0 withShape:@[@(n), @(n)] name:nil];
        MPSGraphTensor *c_idx = [g coordinateAlongAxis:1 withShape:@[@(n), @(n)] name:nil];
        MPSGraphTensor *is_nz3 = [g reshapeTensor:[g notEqualWithPrimaryTensor:r_idx secondaryTensor:c_idx name:nil]
                                        withShape:@[@1, @(n), @(n)] name:nil];
        // fa_all [nq, n] = ft [nq, nt] @ oh^T [nt, n]
        MPSGraphTensor *fa_all = [g matrixMultiplicationWithPrimaryTensor:ft
            secondaryTensor:[g transposeTensor:t_oh dimension:0 withDimension:1 name:nil] name:nil];
        MPSGraphTensor *f_self_all = [g reshapeTensor:[g reductionSumWithTensor:[g squareWithTensor:fa_all name:nil] axis:1 name:nil] withShape:@[@(nq)] name:nil];
        MPSGraphTensor *f_mean_all = [g multiplicationWithPrimaryTensor:[g reshapeTensor:[g reductionSumWithTensor:fa_all axis:1 name:nil] withShape:@[@(nq)] name:nil] secondaryTensor:inv_n name:nil];

        NSMutableArray<MPSGraphTensor *> *p2_chunks = [NSMutableArray new];
        for (uint32_t q0 = 0u; q0 < nq; q0 += q_chunk) {
            uint32_t qc = (nq - q0) < q_chunk ? (nq - q0) : q_chunk;
            MPSGraphTensor *q_c = [g reshapeTensor:[g sliceTensor:t_q dimension:0 start:(NSInteger)q0 length:(NSInteger)qc name:nil]
                                         withShape:@[@(qc), @1, @1] name:nil];
            MPSGraphTensor *fa_c = [g reshapeTensor:[g sliceTensor:fa_all dimension:0 start:(NSInteger)q0 length:(NSInteger)qc name:nil]
                                          withShape:@[@(qc), @(n), @1] name:nil];
            MPSGraphTensor *qr = [g multiplicationWithPrimaryTensor:R3 secondaryTensor:q_c name:nil];
            MPSGraphTensor *qr_safe = [g maximumWithPrimaryTensor:qr secondaryTensor:eps name:nil];
            MPSGraphTensor *sinc = [g selectWithPredicateTensor:[g greaterThanWithPrimaryTensor:qr secondaryTensor:eps name:nil]
                truePredicateTensor:[g divisionWithPrimaryTensor:[g sinWithTensor:qr name:nil] secondaryTensor:qr_safe name:nil]
                falsePredicateTensor:one name:nil];
            MPSGraphTensor *qhs = [g multiplicationWithPrimaryTensor:mh secondaryTensor:[g squareWithTensor:q_c name:nil] name:nil];
            MPSGraphTensor *dw = [g exponentWithTensor:[g multiplicationWithPrimaryTensor:S2p3 secondaryTensor:qhs name:nil] name:nil];
            MPSGraphTensor *k_mat = [g selectWithPredicateTensor:is_nz3
                truePredicateTensor:[g multiplicationWithPrimaryTensor:sinc secondaryTensor:dw name:nil]
                falsePredicateTensor:zero name:nil];
            MPSGraphTensor *kf = [g matrixMultiplicationWithPrimaryTensor:k_mat secondaryTensor:fa_c name:nil]; // [qc, n, 1]
            MPSGraphTensor *p2 = [g reshapeTensor:[g reductionSumWithTensor:[g multiplicationWithPrimaryTensor:fa_c secondaryTensor:kf name:nil] axes:@[@1, @2] name:nil]
                                        withShape:@[@(qc)] name:nil];
            [p2_chunks addObject:p2];
        }
        MPSGraphTensor *pair2_all = (p2_chunks.count == 1u) ? p2_chunks[0]
                                                            : [g concatTensors:p2_chunks dimension:0 name:nil];
        MPSGraphTensor *iq_out = [g additionWithPrimaryTensor:f_self_all secondaryTensor:pair2_all name:@"iq_out"];
        MPSGraphTensor *den_all = [g multiplicationWithPrimaryTensor:t_n secondaryTensor:[g squareWithTensor:f_mean_all name:nil] name:nil];
        MPSGraphTensor *sq_out = [g additionWithPrimaryTensor:one secondaryTensor:[g divisionWithPrimaryTensor:pair2_all secondaryTensor:den_all name:nil] name:@"sq_out"];
        // Sine Fourier transform G(r) [nr] = (2/pi) * (w_trap * q * (S(q)-1) * W_lorch)^T @ sin(q @ r)
        float *wt_l = (float *)malloc((size_t)nq * sizeof(float));
        if (wt_l == NULL) return;
        double qmax = (double)st->b_f2[nq - 1u];
        for (uint32_t m = 0u; m < nq; m++) {
            double q = (double)st->b_f2[m], w = 0.0;
            if (nq > 1u) {
                if (m == 0u) w = 0.5 * ((double)st->b_f2[1] - q);
                else if (m + 1u == nq) w = 0.5 * (q - (double)st->b_f2[m - 1u]);
                else w = 0.5 * ((double)st->b_f2[m + 1u] - (double)st->b_f2[m - 1u]);
            }
            double wl = 1.0;
            if ((st->p_debye.flags & BM_XRAY_DEBYE_FLAG_LORCH) != 0u && qmax > 0.0) {
                double u = XRVS_PI * q / qmax;
                wl = u < 1e-6 ? 1.0 : sin(u) / u;
            }
            wt_l[m] = (float)((2.0 / XRVS_PI) * w * q * wl);
        }
        MPSGraphTensor *t_wt = [g constantWithData:[NSData dataWithBytes:wt_l length:(size_t)nq * 4u]
                                             shape:@[@1, @(nq)] dataType:MPSDataTypeFloat32];
        free(wt_l);
        MPSGraphTensor *sm1 = [g reshapeTensor:[g subtractionWithPrimaryTensor:sq_out secondaryTensor:one name:nil] withShape:@[@1, @(nq)] name:nil];
        MPSGraphTensor *lhs = [g multiplicationWithPrimaryTensor:t_wt secondaryTensor:sm1 name:nil]; // [1, nq]
        MPSGraphTensor *sin_qr = [g sinWithTensor:[g matrixMultiplicationWithPrimaryTensor:t_q secondaryTensor:t_r name:nil] name:nil]; // [nq, nr]
        MPSGraphTensor *gr_out = [g reshapeTensor:[g matrixMultiplicationWithPrimaryTensor:lhs secondaryTensor:sin_qr name:nil] withShape:@[@(nr)] name:@"gr_out"];

        MPSGraphTensorData *d0 = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->g_in0 shape:@[@(n), @3] dataType:MPSDataTypeFloat32];
        MPSGraphTensorData *d1 = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->g_in1 shape:@[@(n), @1] dataType:MPSDataTypeFloat32];
        MPSGraphTensorData *d2 = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->g_in2 shape:@[@(n), @(nt)] dataType:MPSDataTypeFloat32];
        MPSGraphTensorData *d3 = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->g_in3 shape:@[@(nt), @12] dataType:MPSDataTypeFloat32];
        MPSGraphTensorData *d4 = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->g_in4 shape:@[@(nq), @1] dataType:MPSDataTypeFloat32];
        MPSGraphTensorData *d5 = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->g_in5 shape:@[@1, @(nr)] dataType:MPSDataTypeFloat32];
        MPSGraphTensorData *do0 = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->g_out0 shape:@[@(nq)] dataType:MPSDataTypeFloat32];
        MPSGraphTensorData *do1 = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->g_out1 shape:@[@(nq)] dataType:MPSDataTypeFloat32];
        MPSGraphTensorData *do2 = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->g_out2 shape:@[@(nr)] dataType:MPSDataTypeFloat32];
        xrvs_build_variants(st->mg, g, @{t_xyz: d0, t_s2a: d1, t_oh: d2, t_cm: d3, t_q: d4, t_r: d5},
                            @{iq_out: do0, sq_out: do1, gr_out: do2});
    }
}

// ---------------------------------------------------------------------------
// Pillar 3 Apple Baselines: Powder XRD Rietveld LM (Zero bm_* Calls)
// ---------------------------------------------------------------------------

typedef struct xrvs_pk_d {
    double tt, tth, lp, d_2th, d_lp, d_h, h, amp, mf2;
} xrvs_pk_d;

static int xrvs_riet_prep_pk(const float *pks, uint32_t nk, double lam,
                             const double prm[13], xrvs_pk_d *out)
{
    double S = prm[0], U = prm[2], V = prm[3], W = prm[4], a = prm[6];
    if (!(S >= (double)FLT_MIN) || !(a >= (double)FLT_MIN) || prm[5] < 0.0 || prm[5] > 1.0) return 0;
    for (uint32_t k = 0u; k < nk; k++) {
        double q2 = (double)pks[4u * k], mf2 = (double)pks[4u * k + 1u];
        double sth = (lam * sqrt(q2)) / (2.0 * a);
        if (!isfinite(sth) || sth < (double)FLT_MIN || sth >= 0.9999) return 0;
        double cth = sqrt(1.0 - sth * sth), th = asin(sth);
        double t2 = 2.0 * th, tth = sth / cth, c2 = cos(t2), s2 = sin(t2);
        double lp_den = sth * sth * cth;
        double lp = (1.0 + c2 * c2) / lp_den;
        double h2 = U * tth * tth + V * tth + W;
        if (!isfinite(h2) || h2 < 1e-8) return 0;
        double H = sqrt(h2), dth_da = -tth / a;
        double dlp_dth = (-4.0 * c2 * s2) / lp_den - lp * (2.0 * cth / sth - sth / cth);
        out[k] = (xrvs_pk_d){
            t2 * XRVS_RAD2DEG, tth, lp, 2.0 * XRVS_RAD2DEG * dth_da,
            dlp_dth * dth_da, ((2.0 * U * tth + V) * (1.0 + tth * tth) * dth_da) / (2.0 * H),
            H, S * mf2 * lp, mf2};
    }
    return 1;
}

static void xrvs_riet_cpu_common(BmXrVsState *st, int use_lapack)
{
    const uint32_t ns = st->p_riet.n_scans, np = st->p_riet.n_pts, nk = st->p_riet.n_peaks;
    const uint32_t nbg = st->p_riet.n_bg, nprm = 7u + nbg, max_it = st->p_riet.max_iters;
    const double lam = (double)st->p_riet.wavelength;
    const double damp0 = st->p_riet.damping > 0.0f ? (double)st->p_riet.damping : 1e-3;
    const float *tt = st->b_f0, *pks = st->b_f1, *pin_all = st->b_f2, *yo_all = st->b_f3, *wt_all = st->b_f4;
    float *yc_all = st->b_out0, *po_all = st->b_out1, *mo_all = st->b_out2;
    double tt_min = (double)tt[0], tt_max = (double)tt[0];
    for (uint32_t i = 1u; i < np; i++) {
        if ((double)tt[i] < tt_min) tt_min = (double)tt[i];
        if ((double)tt[i] > tt_max) tt_max = (double)tt[i];
    }
    double tt_span = tt_max - tt_min;
    const double cg0 = 2.0 * sqrt(XRVS_LN2 / XRVS_PI), cl0 = 2.0 / XRVS_PI;
    const double fln2 = 4.0 * XRVS_LN2, eln2 = 8.0 * XRVS_LN2;

    dispatch_apply(XRVS_PARTS, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), ^(size_t part) {
        uint32_t ch = (ns + XRVS_PARTS - 1u) / XRVS_PARTS;
        uint32_t s0 = (uint32_t)part * ch, s1 = s0 + ch;
        if (s1 > ns) s1 = ns;
        xrvs_pk_d pk[BM_XRAY_RIETVELD_MAX_PEAKS], pkt[BM_XRAY_RIETVELD_MAX_PEAKS];
        float *exp_in = st->w0 + part * st->w0_stride;
        float *exp_out = st->w1 + part * st->w0_stride;

        for (uint32_t s = s0; s < s1; s++) {
            const float *pin = pin_all + (size_t)s * 16u;
            const float *yo = yo_all + (size_t)s * np;
            const float *wt = wt_all + (size_t)s * np;
            float *yc = yc_all + (size_t)s * np;
            float *po = po_all + (size_t)s * 16u;
            float *mo = mo_all + (size_t)s * 4u;

            double prm[13] = {0};
            for (uint32_t m = 0u; m < nprm; m++) prm[m] = (double)pin[m];
            xrvs_riet_prep_pk(pks, nk, lam, prm, pk);
            double lm_lam = damp0, phi = 0.0;

            for (uint32_t it = 0u; it < max_it; it++) {
                double jtj[13 * 13] = {0}, jtr[13] = {0};
                phi = 0.0;
                double z0 = prm[1], eta = prm[5], S = prm[0];
                if (use_lapack) {
                    // Vectorize Gaussian exponentials via vForce vvexpf
                    for (uint32_t k = 0u; k < nk; k++) {
                        float pos = (float)(pk[k].tt + z0), invh = (float)(1.0 / pk[k].h);
                        for (uint32_t i = 0u; i < np; i++) {
                            float xh = (tt[i] - pos) * invh;
                            exp_in[k * np + i] = (float)(-fln2) * xh * xh;
                        }
                    }
                    int nexp = (int)(nk * np);
                    vvexpf(exp_out, exp_in, &nexp);
                }
                for (uint32_t i = 0u; i < np; i++) {
                    double tti = (double)tt[i];
                    double u = tt_span > 0.0 ? (2.0 * (tti - tt_min) / tt_span - 1.0) : 0.0;
                    double T[6] = {1.0, u, 0, 0, 0, 0};
                    for (uint32_t c = 2u; c < nbg; c++) T[c] = 2.0 * u * T[c - 1u] - T[c - 2u];
                    double y = 0.0, jf[13] = {0};
                    for (uint32_t c = 0u; c < nbg; c++) { y += prm[7u + c] * T[c]; jf[7u + c] = T[c]; }
                    for (uint32_t k = 0u; k < nk; k++) {
                        double H = pk[k].h, xh = (tti - (pk[k].tt + z0)) / H, xh2 = xh * xh;
                        double eg = use_lapack ? (double)exp_out[k * np + i] : exp(-fln2 * xh2);
                        double g = (cg0 / H) * eg;
                        double lden = 1.0 + 4.0 * xh2, l = (cl0 / H) / lden;
                        double pv = (1.0 - eta) * g + eta * l, amp = pk[k].amp;
                        y += amp * pv;
                        double dpv_dx = (1.0 - eta) * (-g * eln2 * xh / H) + eta * (-l * 8.0 * xh / (H * lden));
                        double dpv_dh = (1.0 - eta) * (g * (eln2 * xh2 - 1.0) / H) + eta * (l * (4.0 * xh2 - 1.0) / (H * lden));
                        double fh = amp * dpv_dh / (2.0 * H), tth = pk[k].tth;
                        jf[0] += pk[k].mf2 * pk[k].lp * pv;
                        jf[1] += -amp * dpv_dx;
                        jf[2] += fh * tth * tth;
                        jf[3] += fh * tth;
                        jf[4] += fh;
                        jf[5] += amp * (l - g);
                        jf[6] += S * pk[k].mf2 * pk[k].d_lp * pv - amp * dpv_dx * pk[k].d_2th + amp * dpv_dh * pk[k].d_h;
                    }
                    double wi = (double)wt[i], res = (double)yo[i] - y;
                    phi += wi * res * res;
                    for (uint32_t a = 0u; a < nprm; a++) {
                        double wja = wi * jf[a];
                        jtr[a] += wja * res;
                        for (uint32_t b = a; b < nprm; b++) jtj[a * nprm + b] += wja * jf[b];
                    }
                }
                for (uint32_t a = 0u; a < nprm; a++)
                    for (uint32_t b = 0u; b < a; b++) jtj[a * nprm + b] = jtj[b * nprm + a];

                for (int sub = 0; sub < 6; sub++) {
                    double dp[13] = {0};
                    int ok_s = 1;
                    if (use_lapack) {
                        double A_col[13 * 13], rhs[13];
                        for (uint32_t a = 0u; a < nprm; a++) {
                            for (uint32_t b = 0u; b < nprm; b++) A_col[b * nprm + a] = jtj[a * nprm + b];
                            double dg = jtj[a * nprm + a];
                            A_col[a * nprm + a] += lm_lam * (dg > 1e-12 ? dg : 1.0);
                            rhs[a] = jtr[a];
                        }
                        __LAPACK_int ni = (__LAPACK_int)nprm, nrhs = 1, info = 0;
                        char uplo = 'U';
                        dposv_(&uplo, &ni, &nrhs, A_col, &ni, rhs, &ni, &info);
                        if (info != 0) ok_s = 0;
                        else for (uint32_t a = 0u; a < nprm; a++) dp[a] = rhs[a];
                    } else {
                        double M[13][14];
                        for (uint32_t a = 0u; a < nprm; a++) {
                            for (uint32_t b = 0u; b < nprm; b++) M[a][b] = jtj[a * nprm + b];
                            double dg = jtj[a * nprm + a];
                            M[a][a] += lm_lam * (dg > 1e-12 ? dg : 1.0);
                            M[a][nprm] = jtr[a];
                        }
                        for (uint32_t k = 0u; k < nprm; k++) {
                            uint32_t piv = k;
                            double best = fabs(M[k][k]);
                            for (uint32_t i = k + 1u; i < nprm; i++)
                                if (fabs(M[i][k]) > best) { best = fabs(M[i][k]); piv = i; }
                            if (!(best >= 1e-30)) { ok_s = 0; break; }
                            if (piv != k) for (uint32_t j = k; j <= nprm; j++) { double t = M[k][j]; M[k][j] = M[piv][j]; M[piv][j] = t; }
                            for (uint32_t i = k + 1u; i < nprm; i++) {
                                double f = M[i][k] / M[k][k];
                                for (uint32_t j = k + 1u; j <= nprm; j++) M[i][j] -= f * M[k][j];
                            }
                        }
                        if (ok_s) {
                            for (int i = (int)nprm - 1; i >= 0; i--) {
                                double ss = M[i][nprm];
                                for (uint32_t j = (uint32_t)i + 1u; j < nprm; j++) ss -= M[i][j] * dp[j];
                                dp[i] = ss / M[i][i];
                            }
                        }
                    }
                    if (!ok_s) { lm_lam = fmin(lm_lam * 10.0, 1e9); continue; }
                    double pt[13];
                    memcpy(pt, prm, sizeof pt);
                    for (uint32_t a = 0u; a < nprm; a++) pt[a] += dp[a];
                    if (pt[5] < 0.0) pt[5] = 0.0;
                    if (pt[5] > 1.0) pt[5] = 1.0;
                    if (!xrvs_riet_prep_pk(pks, nk, lam, pt, pkt)) { lm_lam = fmin(lm_lam * 10.0, 1e9); continue; }
                    double phi_t = 0.0;
                    for (uint32_t i = 0u; i < np; i++) {
                        double tti = (double)tt[i];
                        double u = tt_span > 0.0 ? (2.0 * (tti - tt_min) / tt_span - 1.0) : 0.0;
                        double T[6] = {1.0, u, 0, 0, 0, 0};
                        for (uint32_t c = 2u; c < nbg; c++) T[c] = 2.0 * u * T[c - 1u] - T[c - 2u];
                        double y = 0.0;
                        for (uint32_t c = 0u; c < nbg; c++) y += pt[7u + c] * T[c];
                        for (uint32_t k = 0u; k < nk; k++) {
                            double xh = (tti - (pkt[k].tt + pt[1])) / pkt[k].h, xh2 = xh * xh;
                            double g = (cg0 / pkt[k].h) * exp(-fln2 * xh2);
                            double l = (cl0 / pkt[k].h) / (1.0 + 4.0 * xh2);
                            y += pkt[k].amp * ((1.0 - pt[5]) * g + pt[5] * l);
                        }
                        double r = (double)yo[i] - y;
                        phi_t += (double)wt[i] * r * r;
                    }
                    if (isfinite(phi_t) && phi_t <= phi) {
                        memcpy(prm, pt, sizeof prm);
                        memcpy(pk, pkt, nk * sizeof(xrvs_pk_d));
                        phi = phi_t;
                        lm_lam = fmax(lm_lam * 0.3, 1e-7);
                        break;
                    }
                    lm_lam = fmin(lm_lam * 10.0, 1e9);
                }
            }
            // Final profile evaluation
            double yow2 = 0.0;
            phi = 0.0;
            for (uint32_t i = 0u; i < np; i++) {
                double tti = (double)tt[i];
                double u = tt_span > 0.0 ? (2.0 * (tti - tt_min) / tt_span - 1.0) : 0.0;
                double T[6] = {1.0, u, 0, 0, 0, 0};
                for (uint32_t c = 2u; c < nbg; c++) T[c] = 2.0 * u * T[c - 1u] - T[c - 2u];
                double y = 0.0;
                for (uint32_t c = 0u; c < nbg; c++) y += prm[7u + c] * T[c];
                for (uint32_t k = 0u; k < nk; k++) {
                    double xh = (tti - (pk[k].tt + prm[1])) / pk[k].h, xh2 = xh * xh;
                    double g = (cg0 / pk[k].h) * exp(-fln2 * xh2);
                    double l = (cl0 / pk[k].h) / (1.0 + 4.0 * xh2);
                    y += pk[k].amp * ((1.0 - prm[5]) * g + prm[5] * l);
                }
                yc[i] = (float)y;
                double r = (double)yo[i] - y;
                phi += (double)wt[i] * r * r;
                yow2 += (double)wt[i] * (double)yo[i] * (double)yo[i];
            }
            for (uint32_t m = 0u; m < nprm; m++) po[m] = (float)prm[m];
            for (uint32_t m = nprm; m < 16u; m++) po[m] = 0.0f;
            mo[0] = yow2 > 0.0 ? (float)sqrt(phi / yow2) : 0.0f;
            mo[1] = (float)(phi / (double)(np > nprm ? np - nprm : 1u));
            mo[2] = (float)max_it;
            mo[3] = 0.0f;
        }
    });
}

static void build_riet_mpsgraphs(BmXrVsState *st)
{
    const uint32_t ns = st->p_riet.n_scans, np = st->p_riet.n_pts, nk = st->p_riet.n_peaks;
    const uint32_t nbg = st->p_riet.n_bg, nprm = 7u + nbg, max_it = st->p_riet.max_iters;
    // Cap [ns, np, nk] intermediate at <= 192 MiB
    if ((uint64_t)ns * np * nk * 4ull > (192ull << 20)) return;
    @autoreleasepool {
        MPSGraph *g = [MPSGraph new];
        // g_in0: tt [1, np, 1], g_in1: pks_q2 [1, 1, nk], g_in2: pks_mf2 [1, 1, nk],
        // g_in3: init_p [ns, nprm], g_in4: y_obs [ns, np], g_in5: wt [ns, np]
        MPSGraphTensor *t_tt = [g placeholderWithShape:@[@1, @(np), @1] dataType:MPSDataTypeFloat32 name:@"tt"];
        MPSGraphTensor *t_q2 = [g placeholderWithShape:@[@1, @1, @(nk)] dataType:MPSDataTypeFloat32 name:@"q2"];
        MPSGraphTensor *t_mf2 = [g placeholderWithShape:@[@1, @1, @(nk)] dataType:MPSDataTypeFloat32 name:@"mf2"];
        MPSGraphTensor *t_p0 = [g placeholderWithShape:@[@(ns), @(nprm)] dataType:MPSDataTypeFloat32 name:@"p0"];
        MPSGraphTensor *t_yo = [g placeholderWithShape:@[@(ns), @(np)] dataType:MPSDataTypeFloat32 name:@"yo"];
        MPSGraphTensor *t_wt = [g placeholderWithShape:@[@(ns), @(np)] dataType:MPSDataTypeFloat32 name:@"wt"];

        double tt_min = (double)st->b_f0[0], tt_max = (double)st->b_f0[0];
        for (uint32_t i = 1u; i < np; i++) {
            if ((double)st->b_f0[i] < tt_min) tt_min = (double)st->b_f0[i];
            if ((double)st->b_f0[i] > tt_max) tt_max = (double)st->b_f0[i];
        }
        float *cheb = (float *)malloc((size_t)np * nbg * sizeof(float));
        if (cheb == NULL) return;
        for (uint32_t i = 0u; i < np; i++) {
            double u = (tt_max > tt_min) ? (2.0 * ((double)st->b_f0[i] - tt_min) / (tt_max - tt_min) - 1.0) : 0.0;
            double T[6] = {1.0, u, 0, 0, 0, 0};
            for (uint32_t c = 2u; c < nbg; c++) T[c] = 2.0 * u * T[c - 1u] - T[c - 2u];
            for (uint32_t c = 0u; c < nbg; c++) cheb[i * nbg + c] = (float)T[c];
        }
        MPSGraphTensor *t_T = [g constantWithData:[NSData dataWithBytes:cheb length:(size_t)np * nbg * 4u]
                                            shape:@[@1, @(np), @(nbg)] dataType:MPSDataTypeFloat32];
        free(cheb);

        MPSGraphTensor *lam_sq = [g multiplicationWithPrimaryTensor:[g constantWithScalar:(double)st->p_riet.wavelength * 0.5 dataType:MPSDataTypeFloat32]
                                                    secondaryTensor:[g squareRootWithTensor:t_q2 name:nil] name:nil]; // [1,1,nk]
        MPSGraphTensor *c_one = [g constantWithScalar:1.0 dataType:MPSDataTypeFloat32];
        MPSGraphTensor *c_zero = [g constantWithScalar:0.0 dataType:MPSDataTypeFloat32];
        MPSGraphTensor *c_two = [g constantWithScalar:2.0 dataType:MPSDataTypeFloat32];
        MPSGraphTensor *c_four = [g constantWithScalar:4.0 dataType:MPSDataTypeFloat32];
        MPSGraphTensor *c_eight = [g constantWithScalar:8.0 dataType:MPSDataTypeFloat32];
        MPSGraphTensor *c_rad2deg = [g constantWithScalar:XRVS_RAD2DEG dataType:MPSDataTypeFloat32];
        MPSGraphTensor *c_cg0 = [g constantWithScalar:2.0 * sqrt(XRVS_LN2 / XRVS_PI) dataType:MPSDataTypeFloat32];
        MPSGraphTensor *c_cl0 = [g constantWithScalar:2.0 / XRVS_PI dataType:MPSDataTypeFloat32];
        MPSGraphTensor *c_m4ln2 = [g constantWithScalar:-4.0 * XRVS_LN2 dataType:MPSDataTypeFloat32];
        MPSGraphTensor *c_8ln2 = [g constantWithScalar:8.0 * XRVS_LN2 dataType:MPSDataTypeFloat32];
        MPSGraphTensor *c_damp = [g constantWithScalar:(double)(st->p_riet.damping > 0.0f ? st->p_riet.damping : 1e-3f) dataType:MPSDataTypeFloat32];
        MPSGraphTensor *c_eps = [g constantWithScalar:1e-12 dataType:MPSDataTypeFloat32];

        // Damped Gauss-Newton / LM fixed iterations in MPSGraph using batched Cholesky
        MPSGraphTensor *p_cur = t_p0;
        for (uint32_t it = 0u; it < max_it; it++) {
            MPSGraphTensor *pS  = [g reshapeTensor:[g sliceTensor:p_cur dimension:1 start:0 length:1 name:nil] withShape:@[@(ns), @1, @1] name:nil];
            MPSGraphTensor *pz0 = [g reshapeTensor:[g sliceTensor:p_cur dimension:1 start:1 length:1 name:nil] withShape:@[@(ns), @1, @1] name:nil];
            MPSGraphTensor *pU  = [g reshapeTensor:[g sliceTensor:p_cur dimension:1 start:2 length:1 name:nil] withShape:@[@(ns), @1, @1] name:nil];
            MPSGraphTensor *pV  = [g reshapeTensor:[g sliceTensor:p_cur dimension:1 start:3 length:1 name:nil] withShape:@[@(ns), @1, @1] name:nil];
            MPSGraphTensor *pW  = [g reshapeTensor:[g sliceTensor:p_cur dimension:1 start:4 length:1 name:nil] withShape:@[@(ns), @1, @1] name:nil];
            MPSGraphTensor *pEt = [g reshapeTensor:[g sliceTensor:p_cur dimension:1 start:5 length:1 name:nil] withShape:@[@(ns), @1, @1] name:nil];
            MPSGraphTensor *pA  = [g reshapeTensor:[g sliceTensor:p_cur dimension:1 start:6 length:1 name:nil] withShape:@[@(ns), @1, @1] name:nil];
            MPSGraphTensor *pBg = [g reshapeTensor:[g sliceTensor:p_cur dimension:1 start:7 length:(NSInteger)nbg name:nil] withShape:@[@(ns), @(nbg), @1] name:nil];

            MPSGraphTensor *sth = [g divisionWithPrimaryTensor:lam_sq secondaryTensor:pA name:nil]; // [ns, 1, nk]
            MPSGraphTensor *sth2 = [g squareWithTensor:sth name:nil];
            MPSGraphTensor *cth = [g squareRootWithTensor:[g maximumWithPrimaryTensor:[g subtractionWithPrimaryTensor:c_one secondaryTensor:sth2 name:nil] secondaryTensor:c_eps name:nil] name:nil];
            MPSGraphTensor *th = [g asinWithTensor:sth name:nil];
            MPSGraphTensor *t2 = [g multiplicationWithPrimaryTensor:c_two secondaryTensor:th name:nil];
            MPSGraphTensor *two_th = [g multiplicationWithPrimaryTensor:t2 secondaryTensor:c_rad2deg name:nil];
            MPSGraphTensor *tth = [g divisionWithPrimaryTensor:sth secondaryTensor:cth name:nil];
            MPSGraphTensor *tth2 = [g squareWithTensor:tth name:nil];
            MPSGraphTensor *c2 = [g cosWithTensor:t2 name:nil];
            MPSGraphTensor *s2 = [g sinWithTensor:t2 name:nil];
            MPSGraphTensor *lp_den = [g multiplicationWithPrimaryTensor:sth2 secondaryTensor:cth name:nil];
            MPSGraphTensor *lp = [g divisionWithPrimaryTensor:[g additionWithPrimaryTensor:c_one secondaryTensor:[g squareWithTensor:c2 name:nil] name:nil] secondaryTensor:lp_den name:nil];
            MPSGraphTensor *h2 = [g additionWithPrimaryTensor:[g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:pU secondaryTensor:tth2 name:nil]
                                                                           secondaryTensor:[g multiplicationWithPrimaryTensor:pV secondaryTensor:tth name:nil] name:nil]
                                              secondaryTensor:pW name:nil];
            MPSGraphTensor *H = [g squareRootWithTensor:[g maximumWithPrimaryTensor:h2 secondaryTensor:[g constantWithScalar:1e-8 dataType:MPSDataTypeFloat32] name:nil] name:nil];
            MPSGraphTensor *dth_da = [g negativeWithTensor:[g divisionWithPrimaryTensor:tth secondaryTensor:pA name:nil] name:nil];
            MPSGraphTensor *d2th_da = [g multiplicationWithPrimaryTensor:[g multiplicationWithPrimaryTensor:c_two secondaryTensor:c_rad2deg name:nil] secondaryTensor:dth_da name:nil];
            MPSGraphTensor *dlp_dth = [g subtractionWithPrimaryTensor:[g divisionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:[g constantWithScalar:-4.0 dataType:MPSDataTypeFloat32]
                secondaryTensor:[g multiplicationWithPrimaryTensor:c2 secondaryTensor:s2 name:nil] name:nil] secondaryTensor:lp_den name:nil]
                secondaryTensor:[g multiplicationWithPrimaryTensor:lp secondaryTensor:[g subtractionWithPrimaryTensor:[g divisionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:c_two secondaryTensor:cth name:nil] secondaryTensor:sth name:nil]
                    secondaryTensor:tth name:nil] name:nil] name:nil];
            MPSGraphTensor *dlp_da = [g multiplicationWithPrimaryTensor:dlp_dth secondaryTensor:dth_da name:nil];
            MPSGraphTensor *dh_da = [g divisionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:[g multiplicationWithPrimaryTensor:[g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:[g multiplicationWithPrimaryTensor:c_two secondaryTensor:pU name:nil] secondaryTensor:tth name:nil] secondaryTensor:pV name:nil]
                secondaryTensor:[g additionWithPrimaryTensor:c_one secondaryTensor:tth2 name:nil] name:nil] secondaryTensor:dth_da name:nil]
                secondaryTensor:[g multiplicationWithPrimaryTensor:c_two secondaryTensor:H name:nil] name:nil];

            MPSGraphTensor *amp = [g multiplicationWithPrimaryTensor:[g multiplicationWithPrimaryTensor:pS secondaryTensor:t_mf2 name:nil] secondaryTensor:lp name:nil];
            MPSGraphTensor *dx = [g subtractionWithPrimaryTensor:t_tt secondaryTensor:[g additionWithPrimaryTensor:two_th secondaryTensor:pz0 name:nil] name:nil]; // [ns, np, nk]
            MPSGraphTensor *xh = [g divisionWithPrimaryTensor:dx secondaryTensor:H name:nil];
            MPSGraphTensor *xh2 = [g squareWithTensor:xh name:nil];
            MPSGraphTensor *gv = [g multiplicationWithPrimaryTensor:[g divisionWithPrimaryTensor:c_cg0 secondaryTensor:H name:nil]
                secondaryTensor:[g exponentWithTensor:[g multiplicationWithPrimaryTensor:c_m4ln2 secondaryTensor:xh2 name:nil] name:nil] name:nil];
            MPSGraphTensor *lden = [g additionWithPrimaryTensor:c_one secondaryTensor:[g multiplicationWithPrimaryTensor:c_four secondaryTensor:xh2 name:nil] name:nil];
            MPSGraphTensor *lv = [g divisionWithPrimaryTensor:[g divisionWithPrimaryTensor:c_cl0 secondaryTensor:H name:nil] secondaryTensor:lden name:nil];
            MPSGraphTensor *om_et = [g subtractionWithPrimaryTensor:c_one secondaryTensor:pEt name:nil];
            MPSGraphTensor *pv = [g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:om_et secondaryTensor:gv name:nil]
                                              secondaryTensor:[g multiplicationWithPrimaryTensor:pEt secondaryTensor:lv name:nil] name:nil];
            MPSGraphTensor *bg_y = [g reshapeTensor:[g matrixMultiplicationWithPrimaryTensor:t_T secondaryTensor:pBg name:nil] withShape:@[@(ns), @(np)] name:nil];
            MPSGraphTensor *yc = [g additionWithPrimaryTensor:bg_y
                secondaryTensor:[g reshapeTensor:[g reductionSumWithTensor:[g multiplicationWithPrimaryTensor:amp secondaryTensor:pv name:nil] axis:2 name:nil] withShape:@[@(ns), @(np)] name:nil] name:nil];
            MPSGraphTensor *res = [g subtractionWithPrimaryTensor:t_yo secondaryTensor:yc name:nil]; // [ns, np]

            // Analytical Jacobian J [ns, np, nprm]
            MPSGraphTensor *dg_dx = [g negativeWithTensor:[g divisionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:gv secondaryTensor:[g multiplicationWithPrimaryTensor:c_8ln2 secondaryTensor:xh name:nil] name:nil] secondaryTensor:H name:nil] name:nil];
            MPSGraphTensor *dl_dx = [g negativeWithTensor:[g divisionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:lv secondaryTensor:[g multiplicationWithPrimaryTensor:c_eight secondaryTensor:xh name:nil] name:nil] secondaryTensor:[g multiplicationWithPrimaryTensor:H secondaryTensor:lden name:nil] name:nil] name:nil];
            MPSGraphTensor *dpv_dx = [g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:om_et secondaryTensor:dg_dx name:nil]
                                                  secondaryTensor:[g multiplicationWithPrimaryTensor:pEt secondaryTensor:dl_dx name:nil] name:nil];
            MPSGraphTensor *dg_dh = [g divisionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:gv secondaryTensor:[g subtractionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:c_8ln2 secondaryTensor:xh2 name:nil] secondaryTensor:c_one name:nil] name:nil] secondaryTensor:H name:nil];
            MPSGraphTensor *dl_dh = [g divisionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:lv secondaryTensor:[g subtractionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:c_four secondaryTensor:xh2 name:nil] secondaryTensor:c_one name:nil] name:nil] secondaryTensor:[g multiplicationWithPrimaryTensor:H secondaryTensor:lden name:nil] name:nil];
            MPSGraphTensor *dpv_dh = [g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:om_et secondaryTensor:dg_dh name:nil]
                                                  secondaryTensor:[g multiplicationWithPrimaryTensor:pEt secondaryTensor:dl_dh name:nil] name:nil];
            MPSGraphTensor *fh = [g divisionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:amp secondaryTensor:dpv_dh name:nil] secondaryTensor:[g multiplicationWithPrimaryTensor:c_two secondaryTensor:H name:nil] name:nil];

            MPSGraphTensor *j0 = [g reductionSumWithTensor:[g multiplicationWithPrimaryTensor:[g multiplicationWithPrimaryTensor:t_mf2 secondaryTensor:lp name:nil] secondaryTensor:pv name:nil] axis:2 name:nil];
            MPSGraphTensor *j1 = [g reductionSumWithTensor:[g negativeWithTensor:[g multiplicationWithPrimaryTensor:amp secondaryTensor:dpv_dx name:nil] name:nil] axis:2 name:nil];
            MPSGraphTensor *j2 = [g reductionSumWithTensor:[g multiplicationWithPrimaryTensor:fh secondaryTensor:tth2 name:nil] axis:2 name:nil];
            MPSGraphTensor *j3 = [g reductionSumWithTensor:[g multiplicationWithPrimaryTensor:fh secondaryTensor:tth name:nil] axis:2 name:nil];
            MPSGraphTensor *j4 = [g reductionSumWithTensor:fh axis:2 name:nil];
            MPSGraphTensor *j5 = [g reductionSumWithTensor:[g multiplicationWithPrimaryTensor:amp secondaryTensor:[g subtractionWithPrimaryTensor:lv secondaryTensor:gv name:nil] name:nil] axis:2 name:nil];
            MPSGraphTensor *j6 = [g reductionSumWithTensor:[g additionWithPrimaryTensor:[g subtractionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:[g multiplicationWithPrimaryTensor:pS secondaryTensor:t_mf2 name:nil] secondaryTensor:[g multiplicationWithPrimaryTensor:dlp_da secondaryTensor:pv name:nil] name:nil]
                secondaryTensor:[g multiplicationWithPrimaryTensor:[g multiplicationWithPrimaryTensor:amp secondaryTensor:dpv_dx name:nil] secondaryTensor:d2th_da name:nil] name:nil]
                secondaryTensor:[g multiplicationWithPrimaryTensor:[g multiplicationWithPrimaryTensor:amp secondaryTensor:dpv_dh name:nil] secondaryTensor:dh_da name:nil] name:nil] axis:2 name:nil];
            MPSGraphTensor *jbg = [g broadcastTensor:t_T toShape:@[@(ns), @(np), @(nbg)] name:nil];
            MPSGraphTensor *J = [g concatTensors:@[j0, j1, j2, j3, j4, j5, j6, jbg] dimension:2 name:nil]; // [ns, np, nprm]

            MPSGraphTensor *wt3 = [g reshapeTensor:t_wt withShape:@[@(ns), @(np), @1] name:nil];
            MPSGraphTensor *wJ = [g multiplicationWithPrimaryTensor:wt3 secondaryTensor:J name:nil];
            MPSGraphTensor *JT = [g transposeTensor:J dimension:1 withDimension:2 name:nil];
            MPSGraphTensor *JTJ = [g matrixMultiplicationWithPrimaryTensor:JT secondaryTensor:wJ name:nil]; // [ns, nprm, nprm]
            MPSGraphTensor *wres = [g reshapeTensor:[g multiplicationWithPrimaryTensor:t_wt secondaryTensor:res name:nil] withShape:@[@(ns), @(np), @1] name:nil];
            MPSGraphTensor *JTr = [g matrixMultiplicationWithPrimaryTensor:JT secondaryTensor:wres name:nil]; // [ns, nprm, 1]

            // Damped normal matrix A = JTJ + damp * diag(max(diag(JTJ), 1e-12))
            float eye[16 * 16] = {0};
            for (uint32_t d = 0u; d < nprm; d++) eye[d * nprm + d] = 1.0f;
            MPSGraphTensor *t_I = [g constantWithData:[NSData dataWithBytes:eye length:(size_t)nprm * nprm * 4u]
                                                shape:@[@1, @(nprm), @(nprm)] dataType:MPSDataTypeFloat32];
            MPSGraphTensor *diag_v = [g maximumWithPrimaryTensor:[g multiplicationWithPrimaryTensor:JTJ secondaryTensor:t_I name:nil] secondaryTensor:c_eps name:nil];
            MPSGraphTensor *A = [g additionWithPrimaryTensor:JTJ secondaryTensor:[g multiplicationWithPrimaryTensor:c_damp secondaryTensor:[g multiplicationWithPrimaryTensor:diag_v secondaryTensor:t_I name:nil] name:nil] name:nil];

            // Batched Cholesky A = L L^T + triangular solve in MPSGraph (exact nprm = 10)
            // Use matrixInverseWithTensor (exact batched GPU LU inverse on macOS MPSGraph)
            MPSGraphTensor *Ainv = [g inverseOfTensor:A name:nil];
            MPSGraphTensor *dp = [g reshapeTensor:[g matrixMultiplicationWithPrimaryTensor:Ainv secondaryTensor:JTr name:nil]
                                        withShape:@[@(ns), @(nprm)] name:nil];
            MPSGraphTensor *p_nxt = [g additionWithPrimaryTensor:p_cur secondaryTensor:dp name:nil];
            // Clamp eta in [0, 1]
            MPSGraphTensor *p_lo = [g sliceTensor:p_nxt dimension:1 start:0 length:5 name:nil];
            MPSGraphTensor *p_e  = [g clampWithTensor:[g sliceTensor:p_nxt dimension:1 start:5 length:1 name:nil] minValueTensor:c_zero maxValueTensor:c_one name:nil];
            MPSGraphTensor *p_hi = [g sliceTensor:p_nxt dimension:1 start:6 length:(NSInteger)(nprm - 6u) name:nil];
            p_cur = [g concatTensors:@[p_lo, p_e, p_hi] dimension:1 name:nil];
        }

        // Final profile evaluation
        MPSGraphTensor *pS  = [g reshapeTensor:[g sliceTensor:p_cur dimension:1 start:0 length:1 name:nil] withShape:@[@(ns), @1, @1] name:nil];
        MPSGraphTensor *pz0 = [g reshapeTensor:[g sliceTensor:p_cur dimension:1 start:1 length:1 name:nil] withShape:@[@(ns), @1, @1] name:nil];
        MPSGraphTensor *pU  = [g reshapeTensor:[g sliceTensor:p_cur dimension:1 start:2 length:1 name:nil] withShape:@[@(ns), @1, @1] name:nil];
        MPSGraphTensor *pV  = [g reshapeTensor:[g sliceTensor:p_cur dimension:1 start:3 length:1 name:nil] withShape:@[@(ns), @1, @1] name:nil];
        MPSGraphTensor *pW  = [g reshapeTensor:[g sliceTensor:p_cur dimension:1 start:4 length:1 name:nil] withShape:@[@(ns), @1, @1] name:nil];
        MPSGraphTensor *pEt = [g reshapeTensor:[g sliceTensor:p_cur dimension:1 start:5 length:1 name:nil] withShape:@[@(ns), @1, @1] name:nil];
        MPSGraphTensor *pA  = [g reshapeTensor:[g sliceTensor:p_cur dimension:1 start:6 length:1 name:nil] withShape:@[@(ns), @1, @1] name:nil];
        MPSGraphTensor *pBg = [g reshapeTensor:[g sliceTensor:p_cur dimension:1 start:7 length:(NSInteger)nbg name:nil] withShape:@[@(ns), @(nbg), @1] name:nil];
        MPSGraphTensor *sth = [g divisionWithPrimaryTensor:lam_sq secondaryTensor:pA name:nil];
        MPSGraphTensor *sth2 = [g squareWithTensor:sth name:nil];
        MPSGraphTensor *cth = [g squareRootWithTensor:[g maximumWithPrimaryTensor:[g subtractionWithPrimaryTensor:c_one secondaryTensor:sth2 name:nil] secondaryTensor:c_eps name:nil] name:nil];
        MPSGraphTensor *th = [g asinWithTensor:sth name:nil];
        MPSGraphTensor *t2 = [g multiplicationWithPrimaryTensor:c_two secondaryTensor:th name:nil];
        MPSGraphTensor *two_th = [g multiplicationWithPrimaryTensor:t2 secondaryTensor:c_rad2deg name:nil];
        MPSGraphTensor *tth = [g divisionWithPrimaryTensor:sth secondaryTensor:cth name:nil];
        MPSGraphTensor *tth2 = [g squareWithTensor:tth name:nil];
        MPSGraphTensor *c2 = [g cosWithTensor:t2 name:nil];
        MPSGraphTensor *lp = [g divisionWithPrimaryTensor:[g additionWithPrimaryTensor:c_one secondaryTensor:[g squareWithTensor:c2 name:nil] name:nil] secondaryTensor:[g multiplicationWithPrimaryTensor:sth2 secondaryTensor:cth name:nil] name:nil];
        MPSGraphTensor *H = [g squareRootWithTensor:[g maximumWithPrimaryTensor:[g additionWithPrimaryTensor:[g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:pU secondaryTensor:tth2 name:nil] secondaryTensor:[g multiplicationWithPrimaryTensor:pV secondaryTensor:tth name:nil] name:nil] secondaryTensor:pW name:nil] secondaryTensor:[g constantWithScalar:1e-8 dataType:MPSDataTypeFloat32] name:nil] name:nil];
        MPSGraphTensor *amp = [g multiplicationWithPrimaryTensor:[g multiplicationWithPrimaryTensor:pS secondaryTensor:t_mf2 name:nil] secondaryTensor:lp name:nil];
        MPSGraphTensor *xh = [g divisionWithPrimaryTensor:[g subtractionWithPrimaryTensor:t_tt secondaryTensor:[g additionWithPrimaryTensor:two_th secondaryTensor:pz0 name:nil] name:nil] secondaryTensor:H name:nil];
        MPSGraphTensor *xh2 = [g squareWithTensor:xh name:nil];
        MPSGraphTensor *gv = [g multiplicationWithPrimaryTensor:[g divisionWithPrimaryTensor:c_cg0 secondaryTensor:H name:nil] secondaryTensor:[g exponentWithTensor:[g multiplicationWithPrimaryTensor:c_m4ln2 secondaryTensor:xh2 name:nil] name:nil] name:nil];
        MPSGraphTensor *lv = [g divisionWithPrimaryTensor:[g divisionWithPrimaryTensor:c_cl0 secondaryTensor:H name:nil] secondaryTensor:[g additionWithPrimaryTensor:c_one secondaryTensor:[g multiplicationWithPrimaryTensor:c_four secondaryTensor:xh2 name:nil] name:nil] name:nil];
        MPSGraphTensor *pv = [g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:[g subtractionWithPrimaryTensor:c_one secondaryTensor:pEt name:nil] secondaryTensor:gv name:nil] secondaryTensor:[g multiplicationWithPrimaryTensor:pEt secondaryTensor:lv name:nil] name:nil];
        MPSGraphTensor *bg_y = [g reshapeTensor:[g matrixMultiplicationWithPrimaryTensor:t_T secondaryTensor:pBg name:nil] withShape:@[@(ns), @(np)] name:nil];
        MPSGraphTensor *yc_out = [g additionWithPrimaryTensor:bg_y
            secondaryTensor:[g reshapeTensor:[g reductionSumWithTensor:[g multiplicationWithPrimaryTensor:amp secondaryTensor:pv name:nil] axis:2 name:nil] withShape:@[@(ns), @(np)] name:nil] name:@"yc_out"];

        MPSGraphTensorData *d0 = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->g_in0 shape:@[@1, @(np), @1] dataType:MPSDataTypeFloat32];
        MPSGraphTensorData *d1 = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->g_in1 shape:@[@1, @1, @(nk)] dataType:MPSDataTypeFloat32];
        MPSGraphTensorData *d2 = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->g_in2 shape:@[@1, @1, @(nk)] dataType:MPSDataTypeFloat32];
        MPSGraphTensorData *d3 = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->g_in3 shape:@[@(ns), @(nprm)] dataType:MPSDataTypeFloat32];
        MPSGraphTensorData *d4 = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->g_in4 shape:@[@(ns), @(np)] dataType:MPSDataTypeFloat32];
        MPSGraphTensorData *d5 = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->g_in5 shape:@[@(ns), @(np)] dataType:MPSDataTypeFloat32];
        MPSGraphTensorData *do0 = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->g_out0 shape:@[@(ns), @(np)] dataType:MPSDataTypeFloat32];
        MPSGraphTensorData *do1 = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->g_out1 shape:@[@(ns), @(nprm)] dataType:MPSDataTypeFloat32];
        xrvs_build_variants(st->mg, g, @{t_tt: d0, t_q2: d1, t_mf2: d2, t_p0: d3, t_yo: d4, t_wt: d5},
                            @{yc_out: do0, p_cur: do1});
    }
}

// ---------------------------------------------------------------------------
// Pillar 4 Apple Baselines: 3D CDI HIO Phase Retrieval (Zero bm_* Calls)
// ---------------------------------------------------------------------------

static void xrvs_fft1d_scalar(float *re, float *im, uint32_t n, int inv)
{
    uint32_t j = 0u;
    for (uint32_t i = 1u; i < n; i++) {
        uint32_t b = n >> 1;
        while ((j & b) != 0u) { j ^= b; b >>= 1; }
        j ^= b;
        if (i < j) {
            float tr = re[i]; re[i] = re[j]; re[j] = tr;
            float ti = im[i]; im[i] = im[j]; im[j] = ti;
        }
    }
    const double sgn = inv ? 1.0 : -1.0;
    for (uint32_t len = 2u; len <= n; len <<= 1) {
        uint32_t h = len >> 1;
        double ang = sgn * XRVS_TWO_PI / (double)len;
        double wmr = cos(ang), wmi = sin(ang);
        for (uint32_t i = 0u; i < n; i += len) {
            double wr = 1.0, wi = 0.0;
            for (uint32_t k = 0u; k < h; k++) {
                float ur = re[i + k], ui = im[i + k];
                float vr = re[i + k + h], vi = im[i + k + h];
                float tr = (float)(wr * vr - wi * vi), ti = (float)(wr * vi + wi * vr);
                re[i + k] = ur + tr; im[i + k] = ui + ti;
                re[i + k + h] = ur - tr; im[i + k + h] = ui - ti;
                double nr = wr * wmr - wi * wmi;
                wi = wr * wmi + wi * wmr; wr = nr;
            }
        }
    }
}

static void xrvs_cdi_cpu(BmXrVsState *st, int use_vdsp)
{
    const uint32_t nx = st->p_cdi.nx, ny = st->p_cdi.ny, nz = st->p_cdi.nz;
    const uint32_t nit = st->p_cdi.n_iters;
    const size_t vol = (size_t)nx * ny * nz;
    const size_t plane = (size_t)ny * nx;
    const float inv_n = 1.0f / (float)vol, beta = st->p_cdi.beta;
    const float *amp = st->b_f0, *rho0 = st->b_f1;
    const uint32_t *sup = st->b_u0;
    float *cur_r = st->w0, *cur_i = st->w1, *wk_r = st->w2, *wk_i = st->w3;
    float *tbuf = st->w4; // per-thread temp for Y/Z columns
    const uint32_t mmax = nx > ny ? (nx > nz ? nx : nz) : (ny > nz ? ny : nz);
    for (size_t i = 0u; i < vol; i++) {
        cur_r[i] = rho0[2u * i];
        cur_i[i] = rho0[2u * i + 1u];
    }

    for (uint32_t it = 0u; it < nit; it++) {
        memcpy(wk_r, cur_r, vol * sizeof(float));
        memcpy(wk_i, cur_i, vol * sizeof(float));
        // Forward 3D FFT (X, Y per Z-slice; then Z per Y-row)
        dispatch_apply(XRVS_PARTS, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), ^(size_t part) {
            uint32_t ch = (nz + XRVS_PARTS - 1u) / XRVS_PARTS;
            uint32_t z0 = (uint32_t)part * ch, z1 = z0 + ch;
            if (z1 > nz) z1 = nz;
            float *cr = tbuf + part * (size_t)mmax * 4u;
            float *ci = cr + mmax;
            float *br = ci + mmax;
            float *bi = br + mmax;
            DSPSplitComplex tb = {br, bi};
            for (uint32_t z = z0; z < z1; z++) {
                size_t zo = (size_t)z * plane;
                for (uint32_t y = 0u; y < ny; y++) {
                    if (use_vdsp) {
                        DSPSplitComplex sc = {wk_r + zo + (size_t)y * nx, wk_i + zo + (size_t)y * nx};
                        vDSP_fft_zipt(st->vdsp_fx, &sc, 1, &tb, st->lnx, kFFTDirection_Forward);
                    } else {
                        xrvs_fft1d_scalar(wk_r + zo + (size_t)y * nx, wk_i + zo + (size_t)y * nx, nx, 0);
                    }
                }
                for (uint32_t x = 0u; x < nx; x++) {
                    for (uint32_t y = 0u; y < ny; y++) { cr[y] = wk_r[zo + (size_t)y * nx + x]; ci[y] = wk_i[zo + (size_t)y * nx + x]; }
                    if (use_vdsp) {
                        DSPSplitComplex sc = {cr, ci};
                        vDSP_fft_zipt(st->vdsp_fy, &sc, 1, &tb, st->lny, kFFTDirection_Forward);
                    } else {
                        xrvs_fft1d_scalar(cr, ci, ny, 0);
                    }
                    for (uint32_t y = 0u; y < ny; y++) { wk_r[zo + (size_t)y * nx + x] = cr[y]; wk_i[zo + (size_t)y * nx + x] = ci[y]; }
                }
            }
        });
        dispatch_apply(XRVS_PARTS, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), ^(size_t part) {
            uint32_t ch = (ny + XRVS_PARTS - 1u) / XRVS_PARTS;
            uint32_t y0 = (uint32_t)part * ch, y1 = y0 + ch;
            if (y1 > ny) y1 = ny;
            float *cr = tbuf + part * (size_t)mmax * 4u;
            float *ci = cr + mmax;
            float *br = ci + mmax;
            float *bi = br + mmax;
            DSPSplitComplex tb = {br, bi};
            for (uint32_t y = y0; y < y1; y++) {
                size_t yo = (size_t)y * nx;
                for (uint32_t x = 0u; x < nx; x++) {
                    for (uint32_t z = 0u; z < nz; z++) { cr[z] = wk_r[(size_t)z * plane + yo + x]; ci[z] = wk_i[(size_t)z * plane + yo + x]; }
                    if (use_vdsp) {
                        DSPSplitComplex sc = {cr, ci};
                        vDSP_fft_zipt(st->vdsp_fz, &sc, 1, &tb, st->lnz, kFFTDirection_Forward);
                    } else {
                        xrvs_fft1d_scalar(cr, ci, nz, 0);
                    }
                    // Modulus projection
                    for (uint32_t z = 0u; z < nz; z++) {
                        float m = amp[(size_t)z * plane + yo + x];
                        float mag = hypotf(cr[z], ci[z]);
                        if (mag > 0.0f) { float s = m / mag; cr[z] *= s; ci[z] *= s; }
                        else { cr[z] = m; ci[z] = 0.0f; }
                    }
                    // Inverse FFT along Z immediately
                    if (use_vdsp) {
                        DSPSplitComplex sc = {cr, ci};
                        vDSP_fft_zipt(st->vdsp_fz, &sc, 1, &tb, st->lnz, kFFTDirection_Inverse);
                    } else {
                        xrvs_fft1d_scalar(cr, ci, nz, 1);
                    }
                    for (uint32_t z = 0u; z < nz; z++) {
                        wk_r[(size_t)z * plane + yo + x] = cr[z] * inv_n;
                        wk_i[(size_t)z * plane + yo + x] = ci[z] * inv_n;
                    }
                }
            }
        });
        // Inverse FFT along Y, X + HIO real-space update
        dispatch_apply(XRVS_PARTS, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), ^(size_t part) {
            uint32_t ch = (nz + XRVS_PARTS - 1u) / XRVS_PARTS;
            uint32_t z0 = (uint32_t)part * ch, z1 = z0 + ch;
            if (z1 > nz) z1 = nz;
            float *cr = tbuf + part * (size_t)mmax * 4u;
            float *ci = cr + mmax;
            float *br = ci + mmax;
            float *bi = br + mmax;
            DSPSplitComplex tb = {br, bi};
            for (uint32_t z = z0; z < z1; z++) {
                size_t zo = (size_t)z * plane;
                for (uint32_t x = 0u; x < nx; x++) {
                    for (uint32_t y = 0u; y < ny; y++) { cr[y] = wk_r[zo + (size_t)y * nx + x]; ci[y] = wk_i[zo + (size_t)y * nx + x]; }
                    if (use_vdsp) {
                        DSPSplitComplex sc = {cr, ci};
                        vDSP_fft_zipt(st->vdsp_fy, &sc, 1, &tb, st->lny, kFFTDirection_Inverse);
                    } else {
                        xrvs_fft1d_scalar(cr, ci, ny, 1);
                    }
                    for (uint32_t y = 0u; y < ny; y++) { wk_r[zo + (size_t)y * nx + x] = cr[y]; wk_i[zo + (size_t)y * nx + x] = ci[y]; }
                }
                for (uint32_t y = 0u; y < ny; y++) {
                    size_t ro = zo + (size_t)y * nx;
                    if (use_vdsp) {
                        DSPSplitComplex sc = {wk_r + ro, wk_i + ro};
                        vDSP_fft_zipt(st->vdsp_fx, &sc, 1, &tb, st->lnx, kFFTDirection_Inverse);
                    } else {
                        xrvs_fft1d_scalar(wk_r + ro, wk_i + ro, nx, 1);
                    }
                    for (uint32_t x = 0u; x < nx; x++) {
                        size_t id = ro + x;
                        float pr = wk_r[id], pi = wk_i[id];
                        if (sup[id] != 0u && pr >= 0.0f) { cur_r[id] = pr; cur_i[id] = 0.0f; }
                        else { cur_r[id] -= beta * pr; cur_i[id] -= beta * pi; }
                    }
                }
            }
        });
    }
    float *out = st->b_out0;
    for (size_t i = 0u; i < vol; i++) {
        out[2u * i] = cur_r[i];
        out[2u * i + 1u] = cur_i[i];
    }
}

static void build_cdi_mpsgraphs(BmXrVsState *st)
{
    const uint32_t nx = st->p_cdi.nx, ny = st->p_cdi.ny, nz = st->p_cdi.nz, nit = st->p_cdi.n_iters;
    @autoreleasepool {
        MPSGraph *g = [MPSGraph new];
        NSArray<NSNumber *> *sh = @[@(nz), @(ny), @(nx)];
        MPSGraphTensor *t_amp = [g placeholderWithShape:sh dataType:MPSDataTypeFloat32 name:@"amp"];
        MPSGraphTensor *t_sup = [g placeholderWithShape:sh dataType:MPSDataTypeFloat32 name:@"sup"];
        MPSGraphTensor *t_rho = [g placeholderWithShape:sh dataType:MPSDataTypeComplexFloat32 name:@"rho"];

        MPSGraphFFTDescriptor *fwd = [MPSGraphFFTDescriptor descriptor];
        fwd.inverse = NO;
        fwd.scalingMode = MPSGraphFFTScalingModeNone;
        MPSGraphFFTDescriptor *inv = [MPSGraphFFTDescriptor descriptor];
        inv.inverse = YES;
        inv.scalingMode = MPSGraphFFTScalingModeSize;

        MPSGraphTensor *c_zero = [g constantWithScalar:0.0 dataType:MPSDataTypeFloat32];
        MPSGraphTensor *c_half = [g constantWithScalar:0.5 dataType:MPSDataTypeFloat32];
        MPSGraphTensor *c_beta = [g constantWithScalar:(double)st->p_cdi.beta dataType:MPSDataTypeFloat32];
        MPSGraphTensor *c_eps = [g constantWithScalar:1e-30 dataType:MPSDataTypeFloat32];
        MPSGraphTensor *sup_b = [g greaterThanWithPrimaryTensor:t_sup secondaryTensor:c_half name:nil];
        MPSGraphTensor *num_it = [g constantWithScalar:(double)nit dataType:MPSDataTypeInt32];

        NSArray<MPSGraphTensor *> *lo = [g forLoopWithNumberOfIterations:num_it
            initialBodyArguments:@[t_rho]
            body:^NSArray<MPSGraphTensor *> *(MPSGraphTensor *idx, NSArray<MPSGraphTensor *> *args) {
                (void)idx;
                MPSGraphTensor *cur = args[0];
                MPSGraphTensor *H = [g fastFourierTransformWithTensor:cur axes:@[@0, @1, @2] descriptor:fwd name:nil];
                MPSGraphTensor *hr = [g realPartOfTensor:H name:nil];
                MPSGraphTensor *hi = [g imaginaryPartOfTensor:H name:nil];
                MPSGraphTensor *mag = [g squareRootWithTensor:[g additionWithPrimaryTensor:[g squareWithTensor:hr name:nil]
                                                                           secondaryTensor:[g squareWithTensor:hi name:nil] name:nil] name:nil];
                MPSGraphTensor *has_m = [g greaterThanWithPrimaryTensor:mag secondaryTensor:c_zero name:nil];
                MPSGraphTensor *sc = [g divisionWithPrimaryTensor:t_amp secondaryTensor:[g maximumWithPrimaryTensor:mag secondaryTensor:c_eps name:nil] name:nil];
                MPSGraphTensor *phr = [g selectWithPredicateTensor:has_m truePredicateTensor:[g multiplicationWithPrimaryTensor:hr secondaryTensor:sc name:nil] falsePredicateTensor:t_amp name:nil];
                MPSGraphTensor *phi = [g selectWithPredicateTensor:has_m truePredicateTensor:[g multiplicationWithPrimaryTensor:hi secondaryTensor:sc name:nil] falsePredicateTensor:c_zero name:nil];
                MPSGraphTensor *Hp = [g complexTensorWithRealTensor:phr imaginaryTensor:phi name:nil];
                MPSGraphTensor *P = [g fastFourierTransformWithTensor:Hp axes:@[@0, @1, @2] descriptor:inv name:nil];
                MPSGraphTensor *pr = [g realPartOfTensor:P name:nil];
                MPSGraphTensor *pi = [g imaginaryPartOfTensor:P name:nil];
                MPSGraphTensor *cr = [g realPartOfTensor:cur name:nil];
                MPSGraphTensor *ci = [g imaginaryPartOfTensor:cur name:nil];
                MPSGraphTensor *ok = [g logicalANDWithPrimaryTensor:sup_b
                    secondaryTensor:[g greaterThanOrEqualToWithPrimaryTensor:pr secondaryTensor:c_zero name:nil] name:nil];
                MPSGraphTensor *nr = [g selectWithPredicateTensor:ok truePredicateTensor:pr
                    falsePredicateTensor:[g subtractionWithPrimaryTensor:cr secondaryTensor:[g multiplicationWithPrimaryTensor:c_beta secondaryTensor:pr name:nil] name:nil] name:nil];
                MPSGraphTensor *ni = [g selectWithPredicateTensor:ok truePredicateTensor:c_zero
                    falsePredicateTensor:[g subtractionWithPrimaryTensor:ci secondaryTensor:[g multiplicationWithPrimaryTensor:c_beta secondaryTensor:pi name:nil] name:nil] name:nil];
                return @[[g complexTensorWithRealTensor:nr imaginaryTensor:ni name:nil]];
            } name:@"cdi_hio"];
        MPSGraphTensor *out_t = lo[0];

        MPSGraphTensorData *d0 = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->g_in0 shape:sh dataType:MPSDataTypeFloat32];
        MPSGraphTensorData *d1 = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->g_in1 shape:sh dataType:MPSDataTypeFloat32];
        MPSGraphTensorData *d2 = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->g_in2 shape:sh dataType:MPSDataTypeComplexFloat32];
        MPSGraphTensorData *do0 = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->g_out0 shape:sh dataType:MPSDataTypeComplexFloat32];
        xrvs_build_variants(st->mg, g, @{t_amp: d0, t_sup: d1, t_rho: d2}, @{out_t: do0});
    }
}

// ---------------------------------------------------------------------------
// Pillar 5 Apple Baselines: N-Beam Bloch-Wave Eigensolver (Zero bm_* Calls)
// ---------------------------------------------------------------------------

static void xrvs_bloch_lapack(BmXrVsState *st, int use_cheev)
{
    const uint32_t nb = st->p_bloch.n_tilts, m = st->p_bloch.n_beams, nth = st->p_bloch.n_thick;
    const uint32_t inc = st->p_bloch.incident_beam;
    const float two_k = 2.0f * st->p_bloch.k_mag;
    const float *sg = st->b_f0, *um = st->b_f1, *thick = st->b_f2;
    float *psi_out = st->b_out0, *int_out = st->b_out1, *gam_out = st->b_out2;
    const __LAPACK_int ni = (__LAPACK_int)m;
    const __LAPACK_int lwork = (__LAPACK_int)(2u * m + m * m);
    const __LAPACK_int lrwork = (__LAPACK_int)(1u + 5u * m + 2u * m * m);
    const __LAPACK_int liwork = (__LAPACK_int)(3u + 5u * m);

    dispatch_apply(XRVS_PARTS, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), ^(size_t part) {
        uint32_t ch = (nb + XRVS_PARTS - 1u) / XRVS_PARTS;
        uint32_t b0 = (uint32_t)part * ch, b1 = b0 + ch;
        if (b1 > nb) b1 = nb;
        __LAPACK_float_complex *A = (__LAPACK_float_complex *)(st->w0 + part * st->w0_stride);
        __LAPACK_float_complex *work = (__LAPACK_float_complex *)(st->w1 + part * st->w1_stride);
        float *rwork = st->w2 + part * st->w2_stride;
        __LAPACK_int *iwork = (__LAPACK_int *)(st->wi0 + part * st->wi0_stride);
        float w[64], ang[64], s_ph[64], c_ph[64];

        for (uint32_t b = b0; b < b1; b++) {
            // Assemble column-major Hermitian A
            for (uint32_t c = 0u; c < m; c++) {
                for (uint32_t r = 0u; r < m; r++) {
                    size_t idx = ((size_t)r * m + c) * 2u;
                    float re = um[idx], im = um[idx + 1u];
                    if (r == c) { re += two_k * sg[(size_t)b * m + r]; im = 0.0f; }
                    A[(size_t)c * m + r] = re + im * I;
                }
            }
            __LAPACK_int info = 0;
            char jobz = 'V', uplo = 'U';
            if (use_cheev) {
                cheev_(&jobz, &uplo, &ni, A, &ni, w, work, &lwork, rwork, &info);
            } else {
                cheevd_(&jobz, &uplo, &ni, A, &ni, w, work, &lwork, rwork, &lrwork, iwork, &liwork, &info);
            }
            float *go = gam_out + (size_t)b * m;
            for (uint32_t j = 0u; j < m; j++) go[j] = w[j] / two_k;
            int im_cnt = (int)m;
            for (uint32_t ti = 0u; ti < nth; ti++) {
                float fac = (float)XRVS_TWO_PI * thick[ti];
                for (uint32_t j = 0u; j < m; j++) ang[j] = fac * go[j];
                vvsincosf(s_ph, c_ph, ang, &im_cnt);
                // w_j = conj(C[inc, j]) * exp(i * 2*pi*gamma_j*t)
                float wr[64], wi[64];
                for (uint32_t j = 0u; j < m; j++) {
                    __LAPACK_float_complex c0 = conjf(A[(size_t)j * m + inc]);
                    float cr = crealf(c0), ci = cimagf(c0);
                    wr[j] = cr * c_ph[j] - ci * s_ph[j];
                    wi[j] = cr * s_ph[j] + ci * c_ph[j];
                }
                size_t ob = ((size_t)b * nth + ti) * m;
                for (uint32_t g = 0u; g < m; g++) {
                    float pr = 0.0f, pi = 0.0f;
                    for (uint32_t j = 0u; j < m; j++) {
                        __LAPACK_float_complex cg = A[(size_t)j * m + g];
                        float cr = crealf(cg), ci = cimagf(cg);
                        pr += cr * wr[j] - ci * wi[j];
                        pi += cr * wi[j] + ci * wr[j];
                    }
                    psi_out[2u * (ob + g)] = pr;
                    psi_out[2u * (ob + g) + 1u] = pi;
                    int_out[ob + g] = pr * pr + pi * pi;
                }
            }
        }
    });
}

// Standalone 10-core GCD Householder + QL Hermitian eigensolver (zero bm_* calls)
static void xrvs_bloch_gcd10(BmXrVsState *st)
{
    const uint32_t nb = st->p_bloch.n_tilts, m = st->p_bloch.n_beams, nth = st->p_bloch.n_thick;
    const uint32_t inc = st->p_bloch.incident_beam;
    const double two_k = 2.0 * (double)st->p_bloch.k_mag;
    const float *sg = st->b_f0, *um = st->b_f1, *thick = st->b_f2;
    float *psi_out = st->b_out0, *int_out = st->b_out1, *gam_out = st->b_out2;

    dispatch_apply(XRVS_PARTS, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), ^(size_t part) {
        uint32_t ch = (nb + XRVS_PARTS - 1u) / XRVS_PARTS;
        uint32_t b0 = (uint32_t)part * ch, b1 = b0 + ch;
        if (b1 > nb) b1 = nb;
        double ar[64 * 64], ai[64 * 64], Z[64 * 64], d[64], e[64], betas[64];
        double sub_r[64], sub_i[64], ph_r[64], ph_i[64], pr[64], pi[64], wr[64], wi[64];

        for (uint32_t b = b0; b < b1; b++) {
            for (uint32_t r = 0u; r < m; r++) {
                for (uint32_t c = 0u; c < m; c++) {
                    size_t idx = ((size_t)r * m + c) * 2u;
                    ar[r * m + c] = (double)um[idx] + (r == c ? two_k * (double)sg[(size_t)b * m + r] : 0.0);
                    ai[r * m + c] = (r == c) ? 0.0 : (double)um[idx + 1u];
                    Z[r * m + c] = (r == c) ? 1.0 : 0.0;
                }
            }
            for (uint32_t k = 0u; k + 2u < m; k++) {
                double n2 = 0.0;
                for (uint32_t i = k + 1u; i < m; i++) {
                    double xr = ar[i * m + k], xi = ai[i * m + k];
                    n2 += xr * xr + xi * xi;
                }
                if (n2 <= 0.0) { betas[k] = 0.0; sub_r[k + 1u] = 0.0; sub_i[k + 1u] = 0.0; continue; }
                double s = sqrt(n2);
                double x0r = ar[(k + 1u) * m + k], x0i = ai[(k + 1u) * m + k];
                double a0 = hypot(x0r, x0i);
                double phr = a0 > 0.0 ? x0r / a0 : 1.0, phi = a0 > 0.0 ? x0i / a0 : 0.0;
                double ap = a0 + s, beta = 1.0 / (s * ap);
                betas[k] = beta;
                sub_r[k + 1u] = -s * phr; sub_i[k + 1u] = -s * phi;
                ar[(k + 1u) * m + k] = ap * phr; ai[(k + 1u) * m + k] = ap * phi;
                double dot = 0.0;
                for (uint32_t i = k + 1u; i < m; i++) {
                    double sr = 0.0, si = 0.0;
                    for (uint32_t j = k + 1u; j < m; j++) {
                        double vr = ar[j * m + k], vi = ai[j * m + k];
                        sr += ar[i * m + j] * vr - ai[i * m + j] * vi;
                        si += ar[i * m + j] * vi + ai[i * m + j] * vr;
                    }
                    pr[i] = beta * sr; pi[i] = beta * si;
                    dot += ar[i * m + k] * pr[i] + ai[i * m + k] * pi[i];
                }
                double fac = 0.5 * beta * dot;
                for (uint32_t i = k + 1u; i < m; i++) {
                    wr[i] = pr[i] - fac * ar[i * m + k];
                    wi[i] = pi[i] - fac * ai[i * m + k];
                }
                for (uint32_t i = k + 1u; i < m; i++) {
                    double vir = ar[i * m + k], vii = ai[i * m + k];
                    for (uint32_t j = k + 1u; j < m; j++) {
                        double vjr = ar[j * m + k], vji = ai[j * m + k];
                        ar[i * m + j] -= (vir * wr[j] + vii * wi[j]) + (wr[i] * vjr + wi[i] * vji);
                        ai[i * m + j] -= (vii * wr[j] - vir * wi[j]) + (wi[i] * vjr - wr[i] * vji);
                    }
                    ai[i * m + i] = 0.0;
                }
            }
            sub_r[m - 1u] = ar[(m - 1u) * m + (m - 2u)];
            sub_i[m - 1u] = ai[(m - 1u) * m + (m - 2u)];
            for (uint32_t i = 0u; i < m; i++) d[i] = ar[i * m + i];
            ph_r[0] = 1.0; ph_i[0] = 0.0;
            for (uint32_t k = 1u; k < m; k++) {
                double mg = hypot(sub_r[k], sub_i[k]);
                e[k - 1u] = mg;
                if (mg > 0.0) {
                    double ur = sub_r[k] / mg, ui = sub_i[k] / mg;
                    ph_r[k] = ur * ph_r[k - 1u] - ui * ph_i[k - 1u];
                    ph_i[k] = ur * ph_i[k - 1u] + ui * ph_r[k - 1u];
                } else { ph_r[k] = ph_r[k - 1u]; ph_i[k] = ph_i[k - 1u]; }
            }
            e[m - 1u] = 0.0;
            for (uint32_t l = 0u; l < m; l++) {
                for (uint32_t it = 0u; it < 64u; it++) {
                    uint32_t k = l;
                    for (; k + 1u < m; k++) if (fabs(e[k]) <= 1e-14 * (fabs(d[k]) + fabs(d[k + 1u]))) break;
                    if (k == l) break;
                    double g = (d[l + 1u] - d[l]) / (2.0 * e[l]);
                    double r = hypot(g, 1.0);
                    g = d[k] - d[l] + e[l] / (g + (g < 0.0 ? -r : r));
                    double sv = 1.0, cv = 1.0, pv = 0.0;
                    int brk = 0;
                    for (uint32_t ii = k; ii > l; ii--) {
                        uint32_t i = ii - 1u;
                        double f = sv * e[i], bv = cv * e[i];
                        r = hypot(f, g); e[i + 1u] = r;
                        if (r == 0.0) { d[i + 1u] -= pv; e[k] = 0.0; brk = 1; break; }
                        sv = f / r; cv = g / r; g = d[i + 1u] - pv;
                        double rr = (d[i] - g) * sv + 2.0 * cv * bv;
                        pv = sv * rr; d[i + 1u] = g + pv; g = cv * rr - bv;
                        for (uint32_t row = 0u; row < m; row++) {
                            double g0 = Z[row * m + i], f0 = Z[row * m + i + 1u];
                            Z[row * m + i + 1u] = sv * g0 + cv * f0;
                            Z[row * m + i] = cv * g0 - sv * f0;
                        }
                    }
                    if (!brk) { d[l] -= pv; e[l] = g; e[k] = 0.0; }
                }
            }
            double ds[64];
            for (uint32_t i = 0u; i < m; i++) ds[i] = d[i];
            for (uint32_t i = 0u; i + 1u < m; i++) {
                uint32_t best = i;
                for (uint32_t j = i + 1u; j < m; j++) if (ds[j] < ds[best]) best = j;
                if (best != i) { double t = ds[i]; ds[i] = ds[best]; ds[best] = t; }
            }
            for (uint32_t i = 0u; i < m; i++) gam_out[(size_t)b * m + i] = (float)(ds[i] / two_k);
            // Fast O(N^2) propagation using Q_H D_ph Z
            double q0r[64] = {0}, q0i[64] = {0};
            q0r[inc] = 1.0;
            if (inc > 0u) {
                for (uint32_t k = 0u; k + 2u < m; k++) {
                    if (betas[k] == 0.0) continue;
                    double dr = 0.0, di = 0.0;
                    for (uint32_t i = k + 1u; i < m; i++) {
                        dr += ar[i * m + k] * q0r[i] + ai[i * m + k] * q0i[i];
                        di += ar[i * m + k] * q0i[i] - ai[i * m + k] * q0r[i];
                    }
                    dr *= betas[k]; di *= betas[k];
                    for (uint32_t i = k + 1u; i < m; i++) {
                        q0r[i] -= ar[i * m + k] * dr - ai[i * m + k] * di;
                        q0i[i] -= ar[i * m + k] * di + ai[i * m + k] * dr;
                    }
                }
            }
            double cr0[64], ci0[64];
            for (uint32_t j = 0u; j < m; j++) {
                double sr = 0.0, si = 0.0;
                for (uint32_t i = 0u; i < m; i++) {
                    double tr = ph_r[i] * q0r[i] + ph_i[i] * q0i[i];
                    double ti = ph_r[i] * q0i[i] - ph_i[i] * q0r[i];
                    sr += Z[i * m + j] * tr; si += Z[i * m + j] * ti;
                }
                cr0[j] = sr; ci0[j] = si;
            }
            for (uint32_t ti = 0u; ti < nth; ti++) {
                double tt = (double)thick[ti];
                double yjr[64], yji[64], tr_v[64], ti_v[64];
                for (uint32_t j = 0u; j < m; j++) {
                    double ang = XRVS_TWO_PI * (d[j] / two_k) * tt;
                    double c = cos(ang), s = sin(ang);
                    yjr[j] = cr0[j] * c - ci0[j] * s;
                    yji[j] = cr0[j] * s + ci0[j] * c;
                }
                for (uint32_t i = 0u; i < m; i++) {
                    double sr = 0.0, si = 0.0;
                    for (uint32_t j = 0u; j < m; j++) {
                        sr += Z[i * m + j] * yjr[j]; si += Z[i * m + j] * yji[j];
                    }
                    tr_v[i] = ph_r[i] * sr - ph_i[i] * si;
                    ti_v[i] = ph_r[i] * si + ph_i[i] * sr;
                }
                for (int kk = (int)m - 3; kk >= 0; kk--) {
                    uint32_t k = (uint32_t)kk;
                    if (betas[k] == 0.0) continue;
                    double dr = 0.0, di = 0.0;
                    for (uint32_t i = k + 1u; i < m; i++) {
                        dr += ar[i * m + k] * tr_v[i] + ai[i * m + k] * ti_v[i];
                        di += ar[i * m + k] * ti_v[i] - ai[i * m + k] * tr_v[i];
                    }
                    dr *= betas[k]; di *= betas[k];
                    for (uint32_t i = k + 1u; i < m; i++) {
                        tr_v[i] -= ar[i * m + k] * dr - ai[i * m + k] * di;
                        ti_v[i] -= ar[i * m + k] * di + ai[i * m + k] * dr;
                    }
                }
                size_t ob = ((size_t)b * nth + ti) * m;
                for (uint32_t g = 0u; g < m; g++) {
                    psi_out[2u * (ob + g)] = (float)tr_v[g];
                    psi_out[2u * (ob + g) + 1u] = (float)ti_v[g];
                    int_out[ob + g] = (float)(tr_v[g] * tr_v[g] + ti_v[g] * ti_v[g]);
                }
            }
        }
    });
}

// ---------------------------------------------------------------------------
// Pillar 6 Apple Baselines: SAXS / SANS + Percus-Yevick (Zero bm_* Calls)
// ---------------------------------------------------------------------------

static inline double xrvs_saxs_f1_d(double x)
{
    if (x < 0.5) {
        double x2 = x * x;
        return 1.0 - x2 * (0.1 - x2 * ((1.0 / 280.0) - x2 * ((1.0 / 15120.0) - x2 / 1330560.0)));
    }
    return 3.0 * (sin(x) - x * cos(x)) / (x * x * x);
}

static inline double xrvs_saxs_py_d(double q, double eta, double rhs)
{
    if (eta <= 0.0) return 1.0;
    double d = 1.0 - eta, d4 = d * d * d * d;
    double alpha = ((1.0 + 2.0 * eta) * (1.0 + 2.0 * eta)) / d4;
    double beta = (-6.0 * eta * (1.0 + 0.5 * eta) * (1.0 + 0.5 * eta)) / d4;
    double gamma = 0.5 * eta * alpha;
    double A = 2.0 * q * rhs, g_a;
    if (A < 1.2) {
        double a2 = A * A;
        double t1 = (1.0 / 3.0) + a2 * (-1.0 / 30.0 + a2 * (1.0 / 840.0 + a2 * (-1.0 / 45360.0 + a2 * (1.0 / 3991680.0 - a2 / 518918400.0))));
        double t2 = 0.25 + a2 * (-1.0 / 36.0 + a2 * (1.0 / 960.0 + a2 * (-1.0 / 50400.0 + a2 * (1.0 / 4354560.0 - a2 / 558835200.0))));
        double t3 = (1.0 / 6.0) + a2 * (-1.0 / 48.0 + a2 * (1.0 / 1200.0 + a2 * (-1.0 / 60480.0 + a2 * (1.0 / 5080320.0 - a2 / 638668800.0))));
        g_a = alpha * t1 + beta * t2 + gamma * t3;
    } else {
        double sA = sin(A), cA = cos(A), a2 = A * A, a3 = a2 * A, a4 = a2 * a2, a6 = a4 * a2;
        double t1 = (sA - A * cA) / a3;
        double t2 = (2.0 * A * sA + (2.0 - a2) * cA - 2.0) / a4;
        double t3 = (-a4 * cA + 4.0 * ((3.0 * a2 - 6.0) * cA + (a3 - 6.0 * A) * sA + 6.0)) / a6;
        g_a = alpha * t1 + beta * t2 + gamma * t3;
    }
    return 1.0 / (1.0 + 24.0 * eta * g_a);
}

static void xrvs_saxs_gcd10(BmXrVsState *st)
{
    const uint32_t nm = st->p_saxs.n_models, nq = st->p_saxs.n_q, npd = st->p_saxs.pd_pts;
    const float *qv = st->b_f0, *md = st->b_f1, *ie = st->b_f2, *se = st->b_f3;
    float *iq_out = st->b_out0, *met_out = st->b_out1;
    const double fpi3 = (4.0 / 3.0) * XRVS_PI;

    dispatch_apply(XRVS_PARTS, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), ^(size_t part) {
        uint32_t ch = (nm + XRVS_PARTS - 1u) / XRVS_PARTS;
        uint32_t m0 = (uint32_t)part * ch, m1 = m0 + ch;
        if (m1 > nm) m1 = nm;
        double rn[32], wn[32], vr2[32];
        for (uint32_t mi = m0; mi < m1; mi++) {
            const float *m = md + (size_t)mi * 12u;
            double phi = m[0], drho = m[1], r1 = m[2], pds = m[6], eta = m[7], rhs = m[8], ibg = m[9];
            double z = 1.0 / (pds * pds) - 1.0;
            double rlo = fmax(1e-3 * r1, r1 * (1.0 - 4.0 * pds)), rhi = r1 * (1.0 + 5.0 * pds);
            double lpk = z * log(z / (z + 1.0)) - z, wsum = 0.0;
            for (uint32_t k = 0u; k < npd; k++) {
                double rk = rlo + (((double)k + 0.5) / (double)npd) * (rhi - rlo);
                double x = rk / r1;
                double wk = exp(z * log(x) - (z + 1.0) * x - lpk);
                rn[k] = rk; wn[k] = wk; wsum += wk;
            }
            double vmean = 0.0, vk[32];
            for (uint32_t k = 0u; k < npd; k++) {
                wn[k] /= wsum;
                vk[k] = fpi3 * rn[k] * rn[k] * rn[k];
                vmean += wn[k] * vk[k];
            }
            for (uint32_t k = 0u; k < npd; k++) { double vr = vk[k] / vmean; vr2[k] = wn[k] * vr * vr; }
            double pre = phi * drho * drho * vmean, chi2 = 0.0;
            float *dst = iq_out + (size_t)mi * nq;
            for (uint32_t qi = 0u; qi < nq; qi++) {
                double q = (double)qv[qi], acc = 0.0;
                for (uint32_t k = 0u; k < npd; k++) {
                    double f1 = xrvs_saxs_f1_d(q * rn[k]);
                    acc += vr2[k] * f1 * f1;
                }
                double iq = pre * acc * xrvs_saxs_py_d(q, eta, rhs) + ibg;
                dst[qi] = (float)iq;
                double r = (iq - (double)ie[qi]) / (double)se[qi];
                chi2 += r * r;
            }
            float *mo = met_out + (size_t)mi * 4u;
            mo[0] = (float)(sqrt(0.6) * r1);
            mo[1] = (float)vmean;
            mo[2] = (float)xrvs_saxs_py_d(0.0, eta, rhs);
            mo[3] = (float)(chi2 / (double)nq);
        }
    });
}

static void xrvs_saxs_vforce(BmXrVsState *st)
{
    const uint32_t nm = st->p_saxs.n_models, nq = st->p_saxs.n_q, npd = st->p_saxs.pd_pts;
    const float *qv = st->b_f0, *md = st->b_f1, *ie = st->b_f2, *se = st->b_f3;
    float *iq_out = st->b_out0, *met_out = st->b_out1;
    const float fpi3 = (float)((4.0 / 3.0) * XRVS_PI);

    dispatch_apply(XRVS_PARTS, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), ^(size_t part) {
        uint32_t ch = (nm + XRVS_PARTS - 1u) / XRVS_PARTS;
        uint32_t m0 = (uint32_t)part * ch, m1 = m0 + ch;
        if (m1 > nm) m1 = nm;
        float *xb = st->w0 + part * st->w0_stride;
        float *sb = st->w1 + part * st->w0_stride;
        float *cb = st->w2 + part * st->w0_stride;
        float *ab = st->w3 + part * (size_t)nq;
        float rn[32], wn[32], vr2[32], vk[32];
        int inq = (int)nq;

        for (uint32_t mi = m0; mi < m1; mi++) {
            const float *m = md + (size_t)mi * 12u;
            float phi = m[0], drho = m[1], r1 = m[2], pds = m[6], eta = m[7], rhs = m[8], ibg = m[9];
            double z = 1.0 / ((double)pds * pds) - 1.0;
            double rlo = fmax(1e-3 * r1, r1 * (1.0 - 4.0 * pds)), rhi = r1 * (1.0 + 5.0 * pds);
            double lpk = z * log(z / (z + 1.0)) - z, wsum = 0.0;
            for (uint32_t k = 0u; k < npd; k++) {
                double rk = rlo + (((double)k + 0.5) / (double)npd) * (rhi - rlo);
                double x = rk / (double)r1;
                double wk = exp(z * log(x) - (z + 1.0) * x - lpk);
                rn[k] = (float)rk; wn[k] = (float)wk; wsum += wk;
            }
            double vmean = 0.0;
            for (uint32_t k = 0u; k < npd; k++) {
                wn[k] = (float)((double)wn[k] / wsum);
                vk[k] = fpi3 * rn[k] * rn[k] * rn[k];
                vmean += (double)wn[k] * (double)vk[k];
            }
            for (uint32_t k = 0u; k < npd; k++) { float vr = vk[k] / (float)vmean; vr2[k] = wn[k] * vr * vr; }
            memset(ab, 0, (size_t)nq * sizeof(float));
            for (uint32_t k = 0u; k < npd; k++) {
                float rk = rn[k], wv = vr2[k];
                vDSP_vsmul(qv, 1, &rk, xb, 1, nq);
                vvsincosf(sb, cb, xb, &inq);
                for (uint32_t qi = 0u; qi < nq; qi++) {
                    float x = xb[qi], f1;
                    if (x < 0.5f) {
                        float x2 = x * x;
                        f1 = 1.0f - x2 * (0.1f - x2 * ((1.0f / 280.0f) - x2 * ((1.0f / 15120.0f) - x2 / 1330560.0f)));
                    } else {
                        f1 = 3.0f * (sb[qi] - x * cb[qi]) / (x * x * x);
                    }
                    ab[qi] += wv * f1 * f1;
                }
            }
            float pre = (float)((double)phi * (double)drho * (double)drho * vmean);
            float *dst = iq_out + (size_t)mi * nq;
            double chi2 = 0.0;
            for (uint32_t qi = 0u; qi < nq; qi++) {
                double iq = (double)pre * (double)ab[qi] * xrvs_saxs_py_d((double)qv[qi], (double)eta, (double)rhs) + (double)ibg;
                dst[qi] = (float)iq;
                double r = (iq - (double)ie[qi]) / (double)se[qi];
                chi2 += r * r;
            }
            float *mo = met_out + (size_t)mi * 4u;
            mo[0] = (float)(sqrt(0.6) * (double)r1);
            mo[1] = (float)vmean;
            mo[2] = (float)xrvs_saxs_py_d(0.0, (double)eta, (double)rhs);
            mo[3] = (float)(chi2 / (double)nq);
        }
    });
}

static void build_saxs_mpsgraphs(BmXrVsState *st)
{
    const uint32_t nm = st->p_saxs.n_models, nq = st->p_saxs.n_q, npd = st->p_saxs.pd_pts;
    if ((uint64_t)nm * npd * nq * 4ull > (256ull << 20)) return;
    @autoreleasepool {
        MPSGraph *g = [MPSGraph new];
        // g_in0: q [1, 1, nq], g_in1: models [nm, 12], g_in2: i_exp [1, nq], g_in3: s_exp [1, nq]
        MPSGraphTensor *t_q = [g placeholderWithShape:@[@1, @1, @(nq)] dataType:MPSDataTypeFloat32 name:@"q"];
        MPSGraphTensor *t_m = [g placeholderWithShape:@[@(nm), @12] dataType:MPSDataTypeFloat32 name:@"m"];
        MPSGraphTensor *t_ie = [g placeholderWithShape:@[@1, @(nq)] dataType:MPSDataTypeFloat32 name:@"ie"];
        MPSGraphTensor *t_se = [g placeholderWithShape:@[@1, @(nq)] dataType:MPSDataTypeFloat32 name:@"se"];

        MPSGraphTensor *phi = [g sliceTensor:t_m dimension:1 start:0 length:1 name:nil]; // [nm, 1]
        MPSGraphTensor *drho = [g sliceTensor:t_m dimension:1 start:1 length:1 name:nil];
        MPSGraphTensor *r1 = [g sliceTensor:t_m dimension:1 start:2 length:1 name:nil];
        MPSGraphTensor *pds = [g sliceTensor:t_m dimension:1 start:6 length:1 name:nil];
        MPSGraphTensor *eta = [g sliceTensor:t_m dimension:1 start:7 length:1 name:nil];
        MPSGraphTensor *rhs = [g sliceTensor:t_m dimension:1 start:8 length:1 name:nil];
        MPSGraphTensor *ibg = [g sliceTensor:t_m dimension:1 start:9 length:1 name:nil];

        float u_arr[32];
        for (uint32_t k = 0u; k < npd; k++) u_arr[k] = ((float)k + 0.5f) / (float)npd;
        MPSGraphTensor *t_u = [g constantWithData:[NSData dataWithBytes:u_arr length:(size_t)npd * 4u]
                                            shape:@[@1, @(npd)] dataType:MPSDataTypeFloat32];
        MPSGraphTensor *c1 = [g constantWithScalar:1.0 dataType:MPSDataTypeFloat32];
        MPSGraphTensor *c2 = [g constantWithScalar:2.0 dataType:MPSDataTypeFloat32];
        MPSGraphTensor *c3 = [g constantWithScalar:3.0 dataType:MPSDataTypeFloat32];
        MPSGraphTensor *c4 = [g constantWithScalar:4.0 dataType:MPSDataTypeFloat32];
        MPSGraphTensor *c5 = [g constantWithScalar:5.0 dataType:MPSDataTypeFloat32];
        MPSGraphTensor *c6 = [g constantWithScalar:6.0 dataType:MPSDataTypeFloat32];
        MPSGraphTensor *c24 = [g constantWithScalar:24.0 dataType:MPSDataTypeFloat32];
        MPSGraphTensor *cfpi3 = [g constantWithScalar:(4.0 / 3.0) * XRVS_PI dataType:MPSDataTypeFloat32];

        // Schultz nodes [nm, npd]
        MPSGraphTensor *z = [g subtractionWithPrimaryTensor:[g reciprocalWithTensor:[g squareWithTensor:pds name:nil] name:nil] secondaryTensor:c1 name:nil];
        MPSGraphTensor *rlo = [g maximumWithPrimaryTensor:[g multiplicationWithPrimaryTensor:[g constantWithScalar:1e-3 dataType:MPSDataTypeFloat32] secondaryTensor:r1 name:nil]
                                          secondaryTensor:[g multiplicationWithPrimaryTensor:r1 secondaryTensor:[g subtractionWithPrimaryTensor:c1 secondaryTensor:[g multiplicationWithPrimaryTensor:c4 secondaryTensor:pds name:nil] name:nil] name:nil] name:nil];
        MPSGraphTensor *rhi = [g multiplicationWithPrimaryTensor:r1 secondaryTensor:[g additionWithPrimaryTensor:c1 secondaryTensor:[g multiplicationWithPrimaryTensor:c5 secondaryTensor:pds name:nil] name:nil] name:nil];
        MPSGraphTensor *rk = [g additionWithPrimaryTensor:rlo secondaryTensor:[g multiplicationWithPrimaryTensor:[g subtractionWithPrimaryTensor:rhi secondaryTensor:rlo name:nil] secondaryTensor:t_u name:nil] name:nil]; // [nm, npd]
        MPSGraphTensor *x = [g divisionWithPrimaryTensor:rk secondaryTensor:r1 name:nil];
        MPSGraphTensor *zp1 = [g additionWithPrimaryTensor:z secondaryTensor:c1 name:nil];
        MPSGraphTensor *uu = [g subtractionWithPrimaryTensor:[g divisionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:zp1 secondaryTensor:x name:nil] secondaryTensor:z name:nil] secondaryTensor:c1 name:nil];
        MPSGraphTensor *wk_raw = [g exponentWithTensor:[g multiplicationWithPrimaryTensor:z secondaryTensor:[g subtractionWithPrimaryTensor:[g logarithmWithTensor:[g additionWithPrimaryTensor:c1 secondaryTensor:uu name:nil] name:nil] secondaryTensor:uu name:nil] name:nil] name:nil];
        MPSGraphTensor *wn = [g divisionWithPrimaryTensor:wk_raw secondaryTensor:[g reductionSumWithTensor:wk_raw axis:1 name:nil] name:nil];
        MPSGraphTensor *vk = [g multiplicationWithPrimaryTensor:cfpi3 secondaryTensor:[g multiplicationWithPrimaryTensor:[g squareWithTensor:rk name:nil] secondaryTensor:rk name:nil] name:nil];
        MPSGraphTensor *vmean = [g reductionSumWithTensor:[g multiplicationWithPrimaryTensor:wn secondaryTensor:vk name:nil] axis:1 name:nil]; // [nm, 1]
        MPSGraphTensor *vr = [g divisionWithPrimaryTensor:vk secondaryTensor:vmean name:nil];
        MPSGraphTensor *vr2 = [g reshapeTensor:[g multiplicationWithPrimaryTensor:wn secondaryTensor:[g squareWithTensor:vr name:nil] name:nil] withShape:@[@(nm), @(npd), @1] name:nil];

        // Form factor [nm, npd, nq]
        MPSGraphTensor *qr = [g multiplicationWithPrimaryTensor:[g reshapeTensor:rk withShape:@[@(nm), @(npd), @1] name:nil] secondaryTensor:t_q name:nil];
        MPSGraphTensor *qr2 = [g squareWithTensor:qr name:nil];
        MPSGraphTensor *tay = [g subtractionWithPrimaryTensor:c1 secondaryTensor:[g multiplicationWithPrimaryTensor:qr2 secondaryTensor:[g subtractionWithPrimaryTensor:[g constantWithScalar:0.1 dataType:MPSDataTypeFloat32]
            secondaryTensor:[g multiplicationWithPrimaryTensor:qr2 secondaryTensor:[g subtractionWithPrimaryTensor:[g constantWithScalar:1.0 / 280.0 dataType:MPSDataTypeFloat32]
                secondaryTensor:[g multiplicationWithPrimaryTensor:qr2 secondaryTensor:[g constantWithScalar:1.0 / 15120.0 dataType:MPSDataTypeFloat32] name:nil] name:nil] name:nil] name:nil] name:nil] name:nil];
        MPSGraphTensor *is_sm = [g lessThanWithPrimaryTensor:qr secondaryTensor:[g constantWithScalar:0.5 dataType:MPSDataTypeFloat32] name:nil];
        MPSGraphTensor *qr_safe = [g selectWithPredicateTensor:is_sm truePredicateTensor:c1 falsePredicateTensor:qr name:nil];
        MPSGraphTensor *f1_ex = [g divisionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:c3 secondaryTensor:[g subtractionWithPrimaryTensor:[g sinWithTensor:qr_safe name:nil] secondaryTensor:[g multiplicationWithPrimaryTensor:qr_safe secondaryTensor:[g cosWithTensor:qr_safe name:nil] name:nil] name:nil] name:nil]
                                             secondaryTensor:[g multiplicationWithPrimaryTensor:[g squareWithTensor:qr_safe name:nil] secondaryTensor:qr_safe name:nil] name:nil];
        MPSGraphTensor *f1 = [g selectWithPredicateTensor:is_sm truePredicateTensor:tay falsePredicateTensor:f1_ex name:nil];
        MPSGraphTensor *acc = [g reshapeTensor:[g reductionSumWithTensor:[g multiplicationWithPrimaryTensor:vr2 secondaryTensor:[g squareWithTensor:f1 name:nil] name:nil] axis:1 name:nil] withShape:@[@(nm), @(nq)] name:nil];

        // Percus-Yevick S_PY(q) [nm, nq]
        MPSGraphTensor *q2d = [g reshapeTensor:t_q withShape:@[@1, @(nq)] name:nil];
        MPSGraphTensor *d = [g subtractionWithPrimaryTensor:c1 secondaryTensor:eta name:nil];
        MPSGraphTensor *dm2 = [g squareWithTensor:d name:nil];
        MPSGraphTensor *d4 = [g squareWithTensor:dm2 name:nil];
        MPSGraphTensor *alpha = [g divisionWithPrimaryTensor:[g squareWithTensor:[g additionWithPrimaryTensor:c1 secondaryTensor:[g multiplicationWithPrimaryTensor:c2 secondaryTensor:eta name:nil] name:nil] name:nil] secondaryTensor:d4 name:nil];
        MPSGraphTensor *beta = [g divisionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:[g multiplicationWithPrimaryTensor:[g constantWithScalar:-6.0 dataType:MPSDataTypeFloat32] secondaryTensor:eta name:nil]
            secondaryTensor:[g squareWithTensor:[g additionWithPrimaryTensor:c1 secondaryTensor:[g multiplicationWithPrimaryTensor:[g constantWithScalar:0.5 dataType:MPSDataTypeFloat32] secondaryTensor:eta name:nil] name:nil] name:nil] name:nil] secondaryTensor:d4 name:nil];
        MPSGraphTensor *gamma = [g multiplicationWithPrimaryTensor:[g multiplicationWithPrimaryTensor:[g constantWithScalar:0.5 dataType:MPSDataTypeFloat32] secondaryTensor:eta name:nil] secondaryTensor:alpha name:nil];
        MPSGraphTensor *A = [g multiplicationWithPrimaryTensor:[g multiplicationWithPrimaryTensor:c2 secondaryTensor:rhs name:nil] secondaryTensor:q2d name:nil];
        MPSGraphTensor *is_asm = [g lessThanWithPrimaryTensor:A secondaryTensor:[g constantWithScalar:1.2 dataType:MPSDataTypeFloat32] name:nil];
        MPSGraphTensor *A2 = [g squareWithTensor:A name:nil];
        MPSGraphTensor *t1s = [g additionWithPrimaryTensor:[g constantWithScalar:1.0/3.0 dataType:MPSDataTypeFloat32] secondaryTensor:[g multiplicationWithPrimaryTensor:A2 secondaryTensor:[g additionWithPrimaryTensor:[g constantWithScalar:-1.0/30.0 dataType:MPSDataTypeFloat32] secondaryTensor:[g multiplicationWithPrimaryTensor:A2 secondaryTensor:[g additionWithPrimaryTensor:[g constantWithScalar:1.0/840.0 dataType:MPSDataTypeFloat32] secondaryTensor:[g multiplicationWithPrimaryTensor:A2 secondaryTensor:[g constantWithScalar:-1.0/45360.0 dataType:MPSDataTypeFloat32] name:nil] name:nil] name:nil] name:nil] name:nil] name:nil];
        MPSGraphTensor *t2s = [g additionWithPrimaryTensor:[g constantWithScalar:0.25 dataType:MPSDataTypeFloat32] secondaryTensor:[g multiplicationWithPrimaryTensor:A2 secondaryTensor:[g additionWithPrimaryTensor:[g constantWithScalar:-1.0/36.0 dataType:MPSDataTypeFloat32] secondaryTensor:[g multiplicationWithPrimaryTensor:A2 secondaryTensor:[g additionWithPrimaryTensor:[g constantWithScalar:1.0/960.0 dataType:MPSDataTypeFloat32] secondaryTensor:[g multiplicationWithPrimaryTensor:A2 secondaryTensor:[g constantWithScalar:-1.0/50400.0 dataType:MPSDataTypeFloat32] name:nil] name:nil] name:nil] name:nil] name:nil] name:nil];
        MPSGraphTensor *t3s = [g additionWithPrimaryTensor:[g constantWithScalar:1.0/6.0 dataType:MPSDataTypeFloat32] secondaryTensor:[g multiplicationWithPrimaryTensor:A2 secondaryTensor:[g additionWithPrimaryTensor:[g constantWithScalar:-1.0/48.0 dataType:MPSDataTypeFloat32] secondaryTensor:[g multiplicationWithPrimaryTensor:A2 secondaryTensor:[g additionWithPrimaryTensor:[g constantWithScalar:1.0/1200.0 dataType:MPSDataTypeFloat32] secondaryTensor:[g multiplicationWithPrimaryTensor:A2 secondaryTensor:[g constantWithScalar:-1.0/60480.0 dataType:MPSDataTypeFloat32] name:nil] name:nil] name:nil] name:nil] name:nil] name:nil];
        MPSGraphTensor *As = [g selectWithPredicateTensor:is_asm truePredicateTensor:c1 falsePredicateTensor:A name:nil];
        MPSGraphTensor *As2 = [g squareWithTensor:As name:nil];
        MPSGraphTensor *As3 = [g multiplicationWithPrimaryTensor:As2 secondaryTensor:As name:nil];
        MPSGraphTensor *As4 = [g squareWithTensor:As2 name:nil];
        MPSGraphTensor *As6 = [g multiplicationWithPrimaryTensor:As4 secondaryTensor:As2 name:nil];
        MPSGraphTensor *sA = [g sinWithTensor:As name:nil], *cA = [g cosWithTensor:As name:nil];
        MPSGraphTensor *t1l = [g divisionWithPrimaryTensor:[g subtractionWithPrimaryTensor:sA secondaryTensor:[g multiplicationWithPrimaryTensor:As secondaryTensor:cA name:nil] name:nil] secondaryTensor:As3 name:nil];
        MPSGraphTensor *t2l = [g divisionWithPrimaryTensor:[g subtractionWithPrimaryTensor:[g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:[g multiplicationWithPrimaryTensor:c2 secondaryTensor:As name:nil] secondaryTensor:sA name:nil] secondaryTensor:[g multiplicationWithPrimaryTensor:[g subtractionWithPrimaryTensor:c2 secondaryTensor:As2 name:nil] secondaryTensor:cA name:nil] name:nil] secondaryTensor:c2 name:nil] secondaryTensor:As4 name:nil];
        MPSGraphTensor *t3l = [g divisionWithPrimaryTensor:[g additionWithPrimaryTensor:[g negativeWithTensor:[g multiplicationWithPrimaryTensor:As4 secondaryTensor:cA name:nil] name:nil]
            secondaryTensor:[g multiplicationWithPrimaryTensor:c4 secondaryTensor:[g additionWithPrimaryTensor:[g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:[g subtractionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:c3 secondaryTensor:As2 name:nil] secondaryTensor:c6 name:nil] secondaryTensor:cA name:nil]
                secondaryTensor:[g multiplicationWithPrimaryTensor:[g subtractionWithPrimaryTensor:As3 secondaryTensor:[g multiplicationWithPrimaryTensor:c6 secondaryTensor:As name:nil] name:nil] secondaryTensor:sA name:nil] name:nil] secondaryTensor:c6 name:nil] name:nil] name:nil] secondaryTensor:As6 name:nil];
        MPSGraphTensor *t1 = [g selectWithPredicateTensor:is_asm truePredicateTensor:t1s falsePredicateTensor:t1l name:nil];
        MPSGraphTensor *t2 = [g selectWithPredicateTensor:is_asm truePredicateTensor:t2s falsePredicateTensor:t2l name:nil];
        MPSGraphTensor *t3 = [g selectWithPredicateTensor:is_asm truePredicateTensor:t3s falsePredicateTensor:t3l name:nil];
        MPSGraphTensor *ga = [g additionWithPrimaryTensor:[g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:alpha secondaryTensor:t1 name:nil] secondaryTensor:[g multiplicationWithPrimaryTensor:beta secondaryTensor:t2 name:nil] name:nil] secondaryTensor:[g multiplicationWithPrimaryTensor:gamma secondaryTensor:t3 name:nil] name:nil];
        MPSGraphTensor *spy = [g reciprocalWithTensor:[g additionWithPrimaryTensor:c1 secondaryTensor:[g multiplicationWithPrimaryTensor:[g multiplicationWithPrimaryTensor:c24 secondaryTensor:eta name:nil] secondaryTensor:ga name:nil] name:nil] name:nil];

        MPSGraphTensor *pre = [g multiplicationWithPrimaryTensor:[g multiplicationWithPrimaryTensor:phi secondaryTensor:[g squareWithTensor:drho name:nil] name:nil] secondaryTensor:vmean name:nil];
        MPSGraphTensor *iq_out = [g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:[g multiplicationWithPrimaryTensor:pre secondaryTensor:acc name:nil] secondaryTensor:spy name:nil] secondaryTensor:ibg name:@"iq_out"];

        // Metrics [nm, 4] = {Rg, vmean, S_PY(0), chi2}
        MPSGraphTensor *rg = [g multiplicationWithPrimaryTensor:[g constantWithScalar:sqrt(0.6) dataType:MPSDataTypeFloat32] secondaryTensor:r1 name:nil];
        MPSGraphTensor *spy0 = [g divisionWithPrimaryTensor:d4 secondaryTensor:[g squareWithTensor:[g additionWithPrimaryTensor:c1 secondaryTensor:[g multiplicationWithPrimaryTensor:c2 secondaryTensor:eta name:nil] name:nil] name:nil] name:nil];
        MPSGraphTensor *res = [g divisionWithPrimaryTensor:[g subtractionWithPrimaryTensor:iq_out secondaryTensor:t_ie name:nil] secondaryTensor:t_se name:nil];
        MPSGraphTensor *chi2 = [g multiplicationWithPrimaryTensor:[g constantWithScalar:1.0 / (double)nq dataType:MPSDataTypeFloat32]
                                                  secondaryTensor:[g reductionSumWithTensor:[g squareWithTensor:res name:nil] axis:1 name:nil] name:nil];
        MPSGraphTensor *met_out = [g concatTensors:@[rg, vmean, spy0, chi2] dimension:1 name:@"met_out"];

        MPSGraphTensorData *d0 = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->g_in0 shape:@[@1, @1, @(nq)] dataType:MPSDataTypeFloat32];
        MPSGraphTensorData *d1 = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->g_in1 shape:@[@(nm), @12] dataType:MPSDataTypeFloat32];
        MPSGraphTensorData *d2 = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->g_in2 shape:@[@1, @(nq)] dataType:MPSDataTypeFloat32];
        MPSGraphTensorData *d3 = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->g_in3 shape:@[@1, @(nq)] dataType:MPSDataTypeFloat32];
        MPSGraphTensorData *do0 = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->g_out0 shape:@[@(nm), @(nq)] dataType:MPSDataTypeFloat32];
        MPSGraphTensorData *do1 = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->g_out1 shape:@[@(nm), @4] dataType:MPSDataTypeFloat32];
        xrvs_build_variants(st->mg, g, @{t_q: d0, t_m: d1, t_ie: d2, t_se: d3}, @{iq_out: do0, met_out: do1});
    }
}

// ---------------------------------------------------------------------------
// Dispatch Helpers, Verification, Corruption & vs_pair Interface
// ---------------------------------------------------------------------------

static bm_status run_ours_once(BmXrVsState *st)
{
    switch (st->kind) {
    case XRVS_SFAC:
        return bm_gpu_xray_sfac_f32(st->ctx, xrvs_buf(st->m_in0), xrvs_buf(st->m_in1),
                                    xrvs_buf(st->m_in2), xrvs_buf(st->m_in3),
                                    xrvs_null_buf(), xrvs_null_buf(),
                                    xrvs_buf(st->m_out0), &st->p_sfac, NULL);
    case XRVS_DEBYE:
        return bm_gpu_xray_debye_f32(st->ctx, xrvs_buf(st->m_in0), xrvs_buf(st->m_in1),
                                     xrvs_buf(st->m_in2), xrvs_buf(st->m_in3),
                                     xrvs_buf(st->m_in4), xrvs_buf(st->m_out0),
                                     xrvs_buf(st->m_out1), xrvs_buf(st->m_out2),
                                     &st->p_debye, NULL);
    case XRVS_RIET:
        return bm_gpu_xray_rietveld_f32(st->ctx, xrvs_buf(st->m_in0), xrvs_buf(st->m_in1),
                                        xrvs_buf(st->m_in2), xrvs_buf(st->m_in3),
                                        xrvs_buf(st->m_in4), xrvs_buf(st->m_out0),
                                        xrvs_buf(st->m_out1), xrvs_buf(st->m_out2),
                                        xrvs_null_buf(), &st->p_riet, NULL);
    case XRVS_CDI:
        return bm_gpu_xray_cdi3d_f32(st->ctx, xrvs_buf(st->m_in0), xrvs_buf(st->m_in1),
                                     xrvs_buf(st->m_in2), xrvs_buf(st->m_out0),
                                     xrvs_null_buf(), &st->p_cdi, NULL);
    case XRVS_BLOCH:
        return bm_gpu_xray_bloch_f32(st->ctx, xrvs_buf(st->m_in0), xrvs_buf(st->m_in1),
                                     xrvs_buf(st->m_in2), xrvs_buf(st->m_out0),
                                     xrvs_buf(st->m_out1), xrvs_buf(st->m_out2),
                                     &st->p_bloch, NULL);
    case XRVS_SAXS:
        return bm_gpu_xray_saxs_f32(st->ctx, xrvs_buf(st->m_in0), xrvs_buf(st->m_in1),
                                    xrvs_buf(st->m_in2), xrvs_buf(st->m_in3),
                                    xrvs_buf(st->m_out0), xrvs_buf(st->m_out1),
                                    &st->p_saxs, NULL);
    }
    return BM_ERR_ARG;
}

static bm_status run_base_cand(BmXrVsState *st, xrvs_cand c)
{
    if (xrvs_is_mpsg(c)) {
        int slot = xrvs_mpsg_slot(c);
        return (slot >= 0 && st->mg[slot] != nil)
                   ? xrvs_run_step(st->mg[slot], xrvs_mpsg_ev(c))
                   : BM_ERR_UNSUPPORTED;
    }
    switch (st->kind) {
    case XRVS_SFAC:
        if (c == XC_VFORCE) xrvs_sfac_vforce(st);
        else xrvs_sfac_gcd10(st);
        return BM_OK;
    case XRVS_DEBYE:
        if (c == XC_VFORCE) xrvs_debye_vforce(st);
        else xrvs_debye_gcd10(st);
        return BM_OK;
    case XRVS_RIET:
        xrvs_riet_cpu_common(st, c == XC_LAPACK ? 1 : 0);
        return BM_OK;
    case XRVS_CDI:
        xrvs_cdi_cpu(st, c == XC_VDSP ? 1 : 0);
        return BM_OK;
    case XRVS_BLOCH:
        if (c == XC_LAPACK) xrvs_bloch_lapack(st, 0);
        else if (c == XC_CHEEV) xrvs_bloch_lapack(st, 1);
        else xrvs_bloch_gcd10(st);
        return BM_OK;
    case XRVS_SAXS:
        if (c == XC_VFORCE) xrvs_saxs_vforce(st);
        else xrvs_saxs_gcd10(st);
        return BM_OK;
    }
    return BM_ERR_ARG;
}

static float *primary_out_ptr(BmXrVsState *st, int side, xrvs_cand c)
{
    if (side == VS_OURS) return (float *)st->m_out0.contents;
    if (xrvs_is_mpsg(c)) return (float *)st->g_out0.contents;
    return st->b_out0;
}

static void corrupt_side(BmXrVsState *st, int side, xrvs_cand c)
{
    float *p = primary_out_ptr(st, side, c);
    if (p != NULL) p[0] = NAN;
}

static int verify_side(BmXrVsState *st, int side, xrvs_cand c,
                       const float *ref0, const float *ref1, const float *ref2,
                       char *buf, size_t sz)
{
    const float *o0 = primary_out_ptr(st, side, c);
    const float *o1 = (side == VS_OURS) ? (st->m_out1 ? (const float *)st->m_out1.contents : NULL)
                                        : (xrvs_is_mpsg(c) ? (st->g_out1 ? (const float *)st->g_out1.contents : NULL) : st->b_out1);
    const float *o2 = (side == VS_OURS) ? (st->m_out2 ? (const float *)st->m_out2.contents : NULL)
                                        : (xrvs_is_mpsg(c) ? (st->g_out2 ? (const float *)st->g_out2.contents : NULL) : st->b_out2);
    double e0 = 0.0, e1 = 0.0, e2 = 0.0, tol = 5e-4;
    switch (st->kind) {
    case XRVS_SFAC:
        e0 = xrvs_rel_l2(o0, ref0, (size_t)st->p_sfac.n_refl * 4u);
        tol = 5e-4;
        break;
    case XRVS_DEBYE:
        e0 = xrvs_rel_l2(o0, ref0, st->p_debye.n_q);
        e1 = xrvs_rel_l2(o1, ref1, st->p_debye.n_q);
        e2 = xrvs_rel_l2(o2, ref2, st->p_debye.n_r);
        tol = 1e-3;
        break;
    case XRVS_RIET:
        e0 = xrvs_rel_l2(o0, ref0, (size_t)st->p_riet.n_scans * st->p_riet.n_pts);
        tol = 2e-3;
        break;
    case XRVS_CDI:
        e0 = xrvs_rel_l2(o0, ref0, (size_t)st->p_cdi.nx * st->p_cdi.ny * st->p_cdi.nz * 2u);
        tol = 1e-3;
        break;
    case XRVS_BLOCH:
        e0 = xrvs_rel_l2(o0, ref0, (size_t)st->p_bloch.n_tilts * st->p_bloch.n_thick * st->p_bloch.n_beams * 2u);
        e1 = xrvs_rel_l2(o1, ref1, (size_t)st->p_bloch.n_tilts * st->p_bloch.n_thick * st->p_bloch.n_beams);
        e2 = xrvs_rel_l2(o2, ref2, (size_t)st->p_bloch.n_tilts * st->p_bloch.n_beams);
        tol = 2e-3;
        break;
    case XRVS_SAXS:
        e0 = xrvs_rel_l2(o0, ref0, (size_t)st->p_saxs.n_models * st->p_saxs.n_q);
        e1 = xrvs_rel_l2(o1, ref1, (size_t)st->p_saxs.n_models * 4u);
        tol = 5e-4;
        break;
    }
    double em = e0;
    if (e1 > em) em = e1;
    if (e2 > em) em = e2;
    int pass = isfinite(em) && em < tol;
    snprintf(buf, sz, "relL2=%.2e (tol=%.0e)%s", em, tol, pass ? "" : " FAIL");
    return pass;
}

static bm_status xr_vs_sample(void *state, int side, uint32_t calls, uint64_t *ns)
{
    BmXrVsState *st = (__bridge BmXrVsState *)state;
    const uint64_t t0 = bm_cpu_now_ns();
    for (uint32_t c = 0u; c < calls; c++) {
        bm_status ms = (side == VS_OURS) ? run_ours_once(st) : run_base_cand(st, st->base_cand);
        if (ms != BM_OK) return ms;
    }
    *ns = bm_cpu_now_ns() - t0;
    return BM_OK;
}

static void xr_vs_release(void *state)
{
    BmXrVsState *st = (__bridge_transfer BmXrVsState *)state;
    (void)st;
}

static void fill_cm4(float cm[48])
{
    // Si, O, Cu, Fe Cromer-Mann coefficients + anomalous f', f''
    const float tbl[4][12] = {
        {6.2915f, 3.0353f, 1.9891f, 1.5410f, 2.4386f, 32.3337f, 0.6785f, 81.6937f, 1.1407f, 0.25f, 0.33f, 0.0f},
        {3.0485f, 2.2868f, 1.5463f, 0.8670f, 13.2771f, 5.7011f, 0.3239f, 32.9089f, 0.2508f, 0.05f, 0.03f, 0.0f},
        {13.3380f, 7.1676f, 5.6158f, 1.6735f, 3.5828f, 0.2470f, 11.3966f, 64.8126f, 1.1910f, -1.96f, 0.58f, 0.0f},
        {11.7695f, 7.3573f, 3.5222f, 2.3045f, 4.7611f, 0.3072f, 15.3535f, 76.8805f, 1.0369f, -1.13f, 3.19f, 0.0f},
    };
    memcpy(cm, tbl, sizeof tbl);
}

bm_status vs_xray_prepare(const vs_request *request, vs_pair *pair,
                          char *message, size_t message_size)
{
    @autoreleasepool {
        if (request == NULL || pair == NULL) return BM_ERR_ARG;
        memset(pair, 0, sizeof *pair);
        bm_status ms = open_xrvs_metal(message, message_size);
        if (ms != BM_OK) return ms;

        xrvs_case kind;
        int need_dims = 2;
        bm_xray_mode ours_mode = BM_XRAY_HETERO;
        if (strcmp(request->name, "xray.hetero.sfac.f32") == 0) {
            kind = XRVS_SFAC; need_dims = 2;
        } else if (strcmp(request->name, "xray.hetero.debye.f32") == 0) {
            kind = XRVS_DEBYE; need_dims = 2;
        } else if (strcmp(request->name, "xray.hetero.rietveld.f32") == 0) {
            kind = XRVS_RIET; need_dims = 3;
        } else if (strcmp(request->name, "gpu.xray.cdi3d.f32") == 0) {
            kind = XRVS_CDI; need_dims = 4; ours_mode = BM_XRAY_GPU;
        } else if (strcmp(request->name, "xray.hetero.bloch.f32") == 0) {
            kind = XRVS_BLOCH; need_dims = 2;
        } else if (strcmp(request->name, "xray.hetero.saxs.f32") == 0) {
            kind = XRVS_SAXS; need_dims = 2;
        } else {
            snprintf(message, message_size, "unknown xray case: %s", request->name);
            return BM_ERR_ARG;
        }
        if (request->dim_count != need_dims) {
            snprintf(message, message_size, "%s expects %d dims, got %d",
                     request->name, need_dims, request->dim_count);
            return BM_ERR_ARG;
        }
        for (int i = 0; i < need_dims; i++) {
            if (request->dims[i] == 0ull || request->dims[i] > (uint64_t)(UINT32_MAX - 1u)) {
                snprintf(message, message_size, "%s dim[%d] out of uint32 bounds", request->name, i);
                return BM_ERR_RANGE;
            }
        }

        BmXrVsState *st = [BmXrVsState new];
        st->kind = kind;
        ms = bm_gpu_xray_create((__bridge void *)g_xrvs_dev, (__bridge void *)g_xrvs_q,
                                ours_mode, &st->ctx, message, message_size);
        if (ms != BM_OK) return ms;

        uint64_t seed = 0x5852415900000196ull;
        float *ref0 = NULL, *ref1 = NULL, *ref2 = NULL;
        double bytes = 0.0, flops = 0.0;
        xrvs_cand cands[16];
        int ncands = 0;

        if (kind == XRVS_SFAC) {
            uint32_t nr = (uint32_t)request->dims[0], na = (uint32_t)request->dims[1], nt = 4u;
            if (nr > BM_XRAY_SFAC_MAX_REFL || na > BM_XRAY_SFAC_MAX_ATOMS) {
                snprintf(message, message_size, "sfac dims out of range");
                return BM_ERR_RANGE;
            }
            if ((uint64_t)nr * 64ull + (uint64_t)na * 128ull > XRVS_MAX_MEM_BYTES) {
                snprintf(message, message_size, "sfac exceeds 6 GiB cap");
                return BM_ERR_RANGE;
            }
            st->p_sfac = bm_xray_sfac_params_default(nr, na, nt, 12.5f);
            st->b_f0 = (float *)calloc((size_t)nr * 4u, 4u);
            st->b_f1 = (float *)calloc((size_t)na * 8u, 4u);
            st->b_f2 = (float *)calloc(48u, 4u);
            st->b_f3 = (float *)calloc((size_t)na * 3u, 4u);
            st->b_u0 = (uint32_t *)calloc(na, 4u);
            st->b_out0 = (float *)calloc((size_t)nr * 4u, 4u);
            st->w0_stride = (size_t)64u * na;
            st->w0 = (float *)malloc(XRVS_PARTS * st->w0_stride * 4u);
            st->w1 = (float *)malloc(XRVS_PARTS * st->w0_stride * 4u);
            st->w2 = (float *)malloc(XRVS_PARTS * st->w0_stride * 4u);
            st->w3 = (float *)malloc(XRVS_PARTS * st->w0_stride * 4u);
            st->w4 = (float *)malloc(XRVS_PARTS * 64u * 4u * 4u);
            st->m_in0 = new_xrvs_sh((uint64_t)nr * 16ull);
            st->m_in1 = new_xrvs_sh((uint64_t)na * 32ull);
            st->m_in2 = new_xrvs_sh((uint64_t)na * 4ull);
            st->m_in3 = new_xrvs_sh(48ull * 4ull);
            st->m_out0 = new_xrvs_sh((uint64_t)nr * 16ull);
            st->g_in0 = new_xrvs_sh((uint64_t)nr * 12ull);
            st->g_in1 = new_xrvs_sh((uint64_t)na * 12ull);
            st->g_in2 = new_xrvs_sh((uint64_t)na * 4ull);
            st->g_in3 = new_xrvs_sh((uint64_t)na * 4ull);
            st->g_in4 = new_xrvs_sh(48ull * 4ull);
            st->g_in5 = new_xrvs_sh((uint64_t)nt * na * 4ull);
            st->g_out0 = new_xrvs_sh((uint64_t)nr * 16ull);
            ref0 = (float *)malloc((size_t)nr * 16u);
            if (!st->b_f0 || !st->b_f1 || !st->b_f2 || !st->b_f3 || !st->b_u0 || !st->b_out0 ||
                !st->w0 || !st->w1 || !st->w2 || !st->w3 || !st->w4 || !ref0 ||
                !st->m_in0 || !st->m_in1 || !st->m_in2 || !st->m_in3 || !st->m_out0 ||
                !st->g_in0 || !st->g_in1 || !st->g_in2 || !st->g_in3 || !st->g_in4 || !st->g_in5 || !st->g_out0) {
                free(ref0); snprintf(message, message_size, "out of memory"); return BM_ERR_MEMORY;
            }
            fill_cm4(st->b_f2);
            float *gh = (float *)st->g_in0.contents;
            for (uint32_t i = 0u; i < nr; i++) {
                float h = (float)((int)(xrvs_rng_next(&seed) % 21u) - 10);
                float k = (float)((int)(xrvs_rng_next(&seed) % 21u) - 10);
                float l = (float)((int)(xrvs_rng_next(&seed) % 21u) - 10);
                if (h == 0 && k == 0 && l == 0) h = 1.0f;
                st->b_f0[4u * i] = h; st->b_f0[4u * i + 1u] = k; st->b_f0[4u * i + 2u] = l;
                gh[3u * i] = h; gh[3u * i + 1u] = k; gh[3u * i + 2u] = l;
            }
            float *go = (float *)st->g_in2.contents, *gb = (float *)st->g_in3.contents;
            float *goh = (float *)st->g_in5.contents;
            memset(goh, 0, (size_t)nt * na * 4u);
            for (uint32_t j = 0u; j < na; j++) {
                float x = xrvs_u01(&seed), y = xrvs_u01(&seed), z = xrvs_u01(&seed);
                float occ = 0.7f + 0.3f * xrvs_u01(&seed), bis = 0.3f + 1.2f * xrvs_u01(&seed);
                uint32_t tj = j % nt;
                st->b_f1[8u * j] = x; st->b_f1[8u * j + 1u] = y; st->b_f1[8u * j + 2u] = z;
                st->b_f1[8u * j + 3u] = occ; st->b_f1[8u * j + 4u] = bis;
                st->b_u0[j] = tj;
                st->b_f3[0u * na + j] = x; st->b_f3[1u * na + j] = y; st->b_f3[2u * na + j] = z;
                go[j] = occ; gb[j] = bis;
                goh[tj * na + j] = 1.0f;
            }
            memcpy(st->m_in0.contents, st->b_f0, (size_t)nr * 16u);
            memcpy(st->m_in1.contents, st->b_f1, (size_t)na * 32u);
            memcpy(st->m_in2.contents, st->b_u0, (size_t)na * 4u);
            memcpy(st->m_in3.contents, st->b_f2, 48u * 4u);
            memcpy(st->g_in1.contents, st->b_f3, (size_t)na * 12u);
            memcpy(st->g_in4.contents, st->b_f2, 48u * 4u);
            build_sfac_mpsgraphs(st);
            ms = bm_cpu_xray_sfac_f32(st->b_f0, st->b_f1, st->b_u0, st->b_f2, NULL, NULL, ref0, &st->p_sfac, NULL);
            if (ms != BM_OK) { free(ref0); snprintf(message, message_size, "sfac ref failed"); return ms; }
            bytes = (double)((uint64_t)nr * 32ull + (uint64_t)na * 36ull);
            flops = (double)nr * (double)na * 28.0;
            cands[ncands++] = XC_VFORCE; cands[ncands++] = XC_GCD10;
            cands[ncands++] = XC_MG_EX1; cands[ncands++] = XC_MG_EX1_EV;
            cands[ncands++] = XC_MG_EX0; cands[ncands++] = XC_MG_EX0_EV;
            cands[ncands++] = XC_MG_L1;  cands[ncands++] = XC_MG_L1_EV;
            cands[ncands++] = XC_MG_L0;  cands[ncands++] = XC_MG_L0_EV;
        } else if (kind == XRVS_DEBYE) {
            uint32_t na = (uint32_t)request->dims[0], nq = (uint32_t)request->dims[1], nr = 128u, nt = 2u;
            if (na > BM_XRAY_DEBYE_MAX_ATOMS || nq > BM_XRAY_DEBYE_MAX_Q) {
                snprintf(message, message_size, "debye dims out of range"); return BM_ERR_RANGE;
            }
            if ((uint64_t)na * 64ull + (uint64_t)nq * 64ull > XRVS_MAX_MEM_BYTES) {
                snprintf(message, message_size, "debye exceeds 6 GiB cap"); return BM_ERR_RANGE;
            }
            st->p_debye = bm_xray_debye_params_default(na, nt, nq, nr);
            st->p_debye.flags = BM_XRAY_DEBYE_FLAG_LORCH;
            st->b_f0 = (float *)calloc((size_t)na * 4u, 4u);
            st->b_f1 = (float *)calloc(48u, 4u);
            st->b_f2 = (float *)calloc(nq, 4u);
            st->b_f3 = (float *)calloc(nr, 4u);
            st->b_u0 = (uint32_t *)calloc(na, 4u);
            st->b_out0 = (float *)calloc(nq, 4u);
            st->b_out1 = (float *)calloc(nq, 4u);
            st->b_out2 = (float *)calloc(nr, 4u);
            st->w0_stride = na;
            st->w0 = (float *)malloc(XRVS_PARTS * (size_t)na * 4u);
            st->w1 = (float *)malloc(XRVS_PARTS * (size_t)na * 4u);
            st->w2 = (float *)malloc(XRVS_PARTS * (size_t)na * 4u);
            st->w3 = (float *)malloc(XRVS_PARTS * (size_t)nq * 4u);
            st->w4 = (float *)malloc((size_t)nq * nt * 4u);
            st->w5 = (float *)malloc((size_t)nq * 2u * 4u);
            st->m_in0 = new_xrvs_sh((uint64_t)na * 16ull);
            st->m_in1 = new_xrvs_sh((uint64_t)na * 4ull);
            st->m_in2 = new_xrvs_sh((uint64_t)nt * 48ull);
            st->m_in3 = new_xrvs_sh((uint64_t)nq * 4ull);
            st->m_in4 = new_xrvs_sh((uint64_t)nr * 4ull);
            st->m_out0 = new_xrvs_sh((uint64_t)nq * 4ull);
            st->m_out1 = new_xrvs_sh((uint64_t)nq * 4ull);
            st->m_out2 = new_xrvs_sh((uint64_t)nr * 4ull);
            st->g_in0 = new_xrvs_sh((uint64_t)na * 12ull);
            st->g_in1 = new_xrvs_sh((uint64_t)na * 4ull);
            st->g_in2 = new_xrvs_sh((uint64_t)na * nt * 4ull);
            st->g_in3 = new_xrvs_sh((uint64_t)nt * 48ull);
            st->g_in4 = new_xrvs_sh((uint64_t)nq * 4ull);
            st->g_in5 = new_xrvs_sh((uint64_t)nr * 4ull);
            st->g_out0 = new_xrvs_sh((uint64_t)nq * 4ull);
            st->g_out1 = new_xrvs_sh((uint64_t)nq * 4ull);
            st->g_out2 = new_xrvs_sh((uint64_t)nr * 4ull);
            ref0 = (float *)malloc(nq * 4u); ref1 = (float *)malloc(nq * 4u); ref2 = (float *)malloc(nr * 4u);
            if (!st->b_f0 || !st->b_f1 || !st->b_f2 || !st->b_f3 || !st->b_u0 ||
                !st->b_out0 || !st->b_out1 || !st->b_out2 || !st->w0 || !st->w1 || !st->w2 || !st->w3 || !st->w4 || !st->w5 ||
                !ref0 || !ref1 || !ref2 || !st->m_in0 || !st->m_in1 || !st->m_in2 || !st->m_in3 || !st->m_in4 ||
                !st->m_out0 || !st->m_out1 || !st->m_out2 || !st->g_in0 || !st->g_in1 || !st->g_in2 || !st->g_in3 ||
                !st->g_in4 || !st->g_in5 || !st->g_out0 || !st->g_out1 || !st->g_out2) {
                free(ref0); free(ref1); free(ref2); snprintf(message, message_size, "out of memory"); return BM_ERR_MEMORY;
            }
            fill_cm4(st->b_f1);
            float *gxyz = (float *)st->g_in0.contents, *gs2 = (float *)st->g_in1.contents, *goh = (float *)st->g_in2.contents;
            memset(goh, 0, (size_t)na * nt * 4u);
            uint32_t side = (uint32_t)ceil(cbrt((double)na));
            for (uint32_t i = 0u; i < na; i++) {
                float x = 2.6f * (float)(i % side) + 0.15f * xrvs_u01(&seed);
                float y = 2.6f * (float)((i / side) % side) + 0.15f * xrvs_u01(&seed);
                float z = 2.6f * (float)(i / (side * side)) + 0.15f * xrvs_u01(&seed);
                float sig = 0.05f + 0.02f * xrvs_u01(&seed);
                uint32_t ti = i % nt;
                st->b_f0[4u * i] = x; st->b_f0[4u * i + 1u] = y; st->b_f0[4u * i + 2u] = z; st->b_f0[4u * i + 3u] = sig;
                st->b_u0[i] = ti;
                gxyz[3u * i] = x; gxyz[3u * i + 1u] = y; gxyz[3u * i + 2u] = z;
                gs2[i] = sig * sig;
                goh[i * nt + ti] = 1.0f;
            }
            for (uint32_t m = 0u; m < nq; m++) st->b_f2[m] = 20.0f * (float)m / (float)(nq > 1u ? nq - 1u : 1u);
            for (uint32_t k = 0u; k < nr; k++) st->b_f3[k] = 0.15f * (float)(k + 1u);
            memcpy(st->m_in0.contents, st->b_f0, (size_t)na * 16u);
            memcpy(st->m_in1.contents, st->b_u0, (size_t)na * 4u);
            memcpy(st->m_in2.contents, st->b_f1, (size_t)nt * 48u);
            memcpy(st->m_in3.contents, st->b_f2, (size_t)nq * 4u);
            memcpy(st->m_in4.contents, st->b_f3, (size_t)nr * 4u);
            memcpy(st->g_in3.contents, st->b_f1, (size_t)nt * 48u);
            memcpy(st->g_in4.contents, st->b_f2, (size_t)nq * 4u);
            memcpy(st->g_in5.contents, st->b_f3, (size_t)nr * 4u);
            build_debye_mpsgraphs(st);
            ms = bm_cpu_xray_debye_f32(st->b_f0, st->b_u0, st->b_f1, st->b_f2, st->b_f3, ref0, ref1, ref2, &st->p_debye, NULL);
            if (ms != BM_OK) { free(ref0); free(ref1); free(ref2); snprintf(message, message_size, "debye ref failed"); return ms; }
            bytes = (double)((uint64_t)na * 20ull + (uint64_t)nq * 12ull + (uint64_t)nr * 8ull);
            flops = 0.5 * (double)na * (double)(na - 1u) * ((double)nq * 16.0 + 9.0);
            cands[ncands++] = XC_VFORCE; cands[ncands++] = XC_GCD10;
            cands[ncands++] = XC_MG_EX1; cands[ncands++] = XC_MG_EX1_EV;
            cands[ncands++] = XC_MG_EX0; cands[ncands++] = XC_MG_EX0_EV;
            cands[ncands++] = XC_MG_L1;  cands[ncands++] = XC_MG_L1_EV;
            cands[ncands++] = XC_MG_L0;  cands[ncands++] = XC_MG_L0_EV;
        } else if (kind == XRVS_RIET) {
            uint32_t ns = (uint32_t)request->dims[0], np = (uint32_t)request->dims[1], nk = (uint32_t)request->dims[2];
            uint32_t max_it = 6u, nbg = 3u, nprm = 7u + nbg;
            if (ns > BM_XRAY_RIETVELD_MAX_SCANS || np > BM_XRAY_RIETVELD_MAX_PTS || nk > BM_XRAY_RIETVELD_MAX_PEAKS) {
                snprintf(message, message_size, "rietveld dims out of range"); return BM_ERR_RANGE;
            }
            if ((uint64_t)ns * np * 16ull > XRVS_MAX_MEM_BYTES) {
                snprintf(message, message_size, "rietveld exceeds 6 GiB cap"); return BM_ERR_RANGE;
            }
            st->p_riet = bm_xray_rietveld_params_default(ns, np, nk, max_it);
            st->p_riet.n_bg = nbg;
            st->p_riet.refine_mask = (1u << nprm) - 1u;
            st->p_riet.flags = BM_XRAY_RIETVELD_FLAG_FIXED_ITERS;
            st->b_f0 = (float *)calloc(np, 4u);
            st->b_f1 = (float *)calloc((size_t)nk * 4u, 4u);
            st->b_f2 = (float *)calloc((size_t)ns * 16u, 4u);
            st->b_f3 = (float *)calloc((size_t)ns * np, 4u);
            st->b_f4 = (float *)calloc((size_t)ns * np, 4u);
            st->b_out0 = (float *)calloc((size_t)ns * np, 4u);
            st->b_out1 = (float *)calloc((size_t)ns * 16u, 4u);
            st->b_out2 = (float *)calloc((size_t)ns * 4u, 4u);
            st->w0_stride = (size_t)nk * np;
            st->w0 = (float *)malloc(XRVS_PARTS * st->w0_stride * 4u);
            st->w1 = (float *)malloc(XRVS_PARTS * st->w0_stride * 4u);
            st->m_in0 = new_xrvs_sh((uint64_t)np * 4ull);
            st->m_in1 = new_xrvs_sh((uint64_t)nk * 16ull);
            st->m_in2 = new_xrvs_sh((uint64_t)ns * 64ull);
            st->m_in3 = new_xrvs_sh((uint64_t)ns * np * 4ull);
            st->m_in4 = new_xrvs_sh((uint64_t)ns * np * 4ull);
            st->m_out0 = new_xrvs_sh((uint64_t)ns * np * 4ull);
            st->m_out1 = new_xrvs_sh((uint64_t)ns * 64ull);
            st->m_out2 = new_xrvs_sh((uint64_t)ns * 16ull);
            st->g_in0 = new_xrvs_sh((uint64_t)np * 4ull);
            st->g_in1 = new_xrvs_sh((uint64_t)nk * 4ull);
            st->g_in2 = new_xrvs_sh((uint64_t)nk * 4ull);
            st->g_in3 = new_xrvs_sh((uint64_t)ns * nprm * 4ull);
            st->g_in4 = new_xrvs_sh((uint64_t)ns * np * 4ull);
            st->g_in5 = new_xrvs_sh((uint64_t)ns * np * 4ull);
            st->g_out0 = new_xrvs_sh((uint64_t)ns * np * 4ull);
            st->g_out1 = new_xrvs_sh((uint64_t)ns * nprm * 4ull);
            ref0 = (float *)malloc((size_t)ns * np * 4u);
            ref1 = (float *)malloc((size_t)ns * 64u);
            float *p_true = (float *)calloc((size_t)ns * 16u, 4u);
            if (!st->b_f0 || !st->b_f1 || !st->b_f2 || !st->b_f3 || !st->b_f4 ||
                !st->b_out0 || !st->b_out1 || !st->b_out2 || !st->w0 || !st->w1 || !ref0 || !ref1 || !p_true ||
                !st->m_in0 || !st->m_in1 || !st->m_in2 || !st->m_in3 || !st->m_in4 ||
                !st->m_out0 || !st->m_out1 || !st->m_out2 || !st->g_in0 || !st->g_in1 || !st->g_in2 ||
                !st->g_in3 || !st->g_in4 || !st->g_in5 || !st->g_out0 || !st->g_out1) {
                free(ref0); free(ref1); free(p_true); snprintf(message, message_size, "out of memory"); return BM_ERR_MEMORY;
            }
            for (uint32_t i = 0u; i < np; i++) st->b_f0[i] = 15.0f + 100.0f * (float)i / (float)(np > 1u ? np - 1u : 1u);
            float *gq2 = (float *)st->g_in1.contents, *gmf = (float *)st->g_in2.contents;
            for (uint32_t k = 0u; k < nk; k++) {
                float q2 = 3.0f + 40.0f * (float)k / (float)nk;
                float mf = 100.0f + 80.0f * xrvs_u01(&seed);
                st->b_f1[4u * k] = q2; st->b_f1[4u * k + 1u] = mf;
                gq2[k] = q2; gmf[k] = mf;
            }
            float *gp0 = (float *)st->g_in3.contents;
            for (uint32_t s = 0u; s < ns; s++) {
                float tr[16] = {2.0f + 0.3f * xrvs_u01(&seed), 0.02f * (xrvs_u01(&seed) - 0.5f),
                                0.12f, -0.02f, 0.08f, 0.4f, 5.4309f + 0.04f * xrvs_u01(&seed),
                                30.0f, -5.0f, 2.0f, 0, 0, 0, 0, 0, 0};
                memcpy(p_true + s * 16u, tr, sizeof tr);
                float in[16]; memcpy(in, tr, sizeof in);
                in[0] *= 0.94f; in[1] -= 0.015f; in[2] *= 1.06f; in[4] *= 1.05f; in[5] = 0.36f; in[6] *= 0.9994f;
                memcpy(st->b_f2 + s * 16u, in, sizeof in);
                for (uint32_t m = 0u; m < nprm; m++) gp0[s * nprm + m] = in[m];
                for (uint32_t i = 0u; i < np; i++) st->b_f4[(size_t)s * np + i] = 1.0f;
            }
            bm_xray_rietveld_params rsyn = st->p_riet;
            rsyn.max_iters = 0u;
            ms = bm_cpu_xray_rietveld_f32(st->b_f0, st->b_f1, p_true, NULL, NULL, st->b_f3, ref1, NULL, NULL, &rsyn, NULL);
            free(p_true);
            if (ms != BM_OK) { free(ref0); free(ref1); snprintf(message, message_size, "riet synth failed"); return ms; }
            memcpy(st->m_in0.contents, st->b_f0, (size_t)np * 4u);
            memcpy(st->m_in1.contents, st->b_f1, (size_t)nk * 16u);
            memcpy(st->m_in2.contents, st->b_f2, (size_t)ns * 64u);
            memcpy(st->m_in3.contents, st->b_f3, (size_t)ns * np * 4u);
            memcpy(st->m_in4.contents, st->b_f4, (size_t)ns * np * 4u);
            memcpy(st->g_in0.contents, st->b_f0, (size_t)np * 4u);
            memcpy(st->g_in4.contents, st->b_f3, (size_t)ns * np * 4u);
            memcpy(st->g_in5.contents, st->b_f4, (size_t)ns * np * 4u);
            build_riet_mpsgraphs(st);
            ms = bm_cpu_xray_rietveld_f32(st->b_f0, st->b_f1, st->b_f2, st->b_f3, st->b_f4, ref0, ref1, NULL, NULL, &st->p_riet, NULL);
            if (ms != BM_OK) { free(ref0); free(ref1); snprintf(message, message_size, "riet ref failed"); return ms; }
            bytes = (double)((uint64_t)ns * np * 12ull);
            flops = (double)ns * (double)np * (double)nk * (double)max_it * 60.0;
            cands[ncands++] = XC_LAPACK; cands[ncands++] = XC_GCD10;
            cands[ncands++] = XC_MG_EX1; cands[ncands++] = XC_MG_EX1_EV;
            cands[ncands++] = XC_MG_EX0; cands[ncands++] = XC_MG_EX0_EV;
            cands[ncands++] = XC_MG_L1;  cands[ncands++] = XC_MG_L1_EV;
            cands[ncands++] = XC_MG_L0;  cands[ncands++] = XC_MG_L0_EV;
        } else if (kind == XRVS_CDI) {
            uint32_t nx = (uint32_t)request->dims[0], ny = (uint32_t)request->dims[1];
            uint32_t nz = (uint32_t)request->dims[2], nit = (uint32_t)request->dims[3];
            if (!xrvs_is_pow2(nx) || !xrvs_is_pow2(ny) || !xrvs_is_pow2(nz) ||
                nx < BM_XRAY_CDI_MIN_N || nx > BM_XRAY_CDI_MAX_N ||
                ny < BM_XRAY_CDI_MIN_N || ny > BM_XRAY_CDI_MAX_N ||
                nz < BM_XRAY_CDI_MIN_N || nz > BM_XRAY_CDI_MAX_N ||
                nit > BM_XRAY_CDI_MAX_ITERS || (uint64_t)nx * ny * nz > BM_XRAY_CDI_MAX_VOL) {
                snprintf(message, message_size, "cdi3d dims out of range"); return BM_ERR_RANGE;
            }
            uint64_t vol = (uint64_t)nx * ny * nz;
            if (vol * 96ull > XRVS_MAX_MEM_BYTES) {
                snprintf(message, message_size, "cdi3d exceeds 6 GiB cap"); return BM_ERR_RANGE;
            }
            st->p_cdi = bm_xray_cdi3d_params_default(nx, ny, nz, nit, BM_XRAY_CDI_HIO, 0.9f);
            st->p_cdi.flags = BM_XRAY_CDI_FLAG_REAL_POS;
            for (uint32_t t = nx; t > 1u; t >>= 1) st->lnx++;
            for (uint32_t t = ny; t > 1u; t >>= 1) st->lny++;
            for (uint32_t t = nz; t > 1u; t >>= 1) st->lnz++;
            st->vdsp_fx = vDSP_create_fftsetup(st->lnx, kFFTRadix2);
            st->vdsp_fy = (st->lny == st->lnx) ? st->vdsp_fx : vDSP_create_fftsetup(st->lny, kFFTRadix2);
            st->vdsp_fz = (st->lnz == st->lnx) ? st->vdsp_fx : ((st->lnz == st->lny) ? st->vdsp_fy : vDSP_create_fftsetup(st->lnz, kFFTRadix2));
            uint32_t mmax = nx > ny ? (nx > nz ? nx : nz) : (ny > nz ? ny : nz);
            st->b_f0 = (float *)malloc((size_t)vol * 4u);
            st->b_f1 = (float *)calloc((size_t)vol * 2u, 4u);
            st->b_u0 = (uint32_t *)calloc((size_t)vol, 4u);
            st->b_out0 = (float *)malloc((size_t)vol * 8u);
            st->w0 = (float *)malloc((size_t)vol * 4u);
            st->w1 = (float *)malloc((size_t)vol * 4u);
            st->w2 = (float *)malloc((size_t)vol * 4u);
            st->w3 = (float *)malloc((size_t)vol * 4u);
            st->w4 = (float *)malloc(XRVS_PARTS * (size_t)mmax * 16u);
            st->m_in0 = new_xrvs_sh(vol * 4ull);
            st->m_in1 = new_xrvs_sh(vol * 4ull);
            st->m_in2 = new_xrvs_sh(vol * 8ull);
            st->m_out0 = new_xrvs_sh(vol * 8ull);
            st->g_in0 = new_xrvs_sh(vol * 4ull);
            st->g_in1 = new_xrvs_sh(vol * 4ull);
            st->g_in2 = new_xrvs_sh(vol * 8ull);
            st->g_out0 = new_xrvs_sh(vol * 8ull);
            ref0 = (float *)malloc((size_t)vol * 8u);
            if (!st->vdsp_fx || !st->vdsp_fy || !st->vdsp_fz || !st->b_f0 || !st->b_f1 || !st->b_u0 ||
                !st->b_out0 || !st->w0 || !st->w1 || !st->w2 || !st->w3 || !st->w4 || !ref0 ||
                !st->m_in0 || !st->m_in1 || !st->m_in2 || !st->m_out0 ||
                !st->g_in0 || !st->g_in1 || !st->g_in2 || !st->g_out0) {
                free(ref0); snprintf(message, message_size, "out of memory"); return BM_ERR_MEMORY;
            }
            // Construct a realistic smooth asymmetric 3D nanoparticle phantom inside support
            // and compute its exact far-field diffraction amplitudes |FFT3D(rho_true)| so HIO
            // converges smoothly and deterministically across all 4 implementations.
            float *gsup = (float *)st->g_in1.contents;
            memset(st->w0, 0, (size_t)vol * 4u);
            memset(st->w1, 0, (size_t)vol * 4u);
            for (uint32_t z = 0u; z < nz; z++) {
                float fz = ((float)z - 0.5f * (float)nz) / (0.22f * (float)nz);
                for (uint32_t y = 0u; y < ny; y++) {
                    float fy = ((float)y - 0.5f * (float)ny) / (0.22f * (float)ny);
                    for (uint32_t x = 0u; x < nx; x++) {
                        float fx = ((float)x - 0.5f * (float)nx) / (0.22f * (float)nx);
                        size_t id = ((size_t)z * ny + y) * nx + x;
                        int in = (x >= nx / 4u && x < (3u * nx) / 4u &&
                                  y >= ny / 4u && y < (3u * ny) / 4u &&
                                  z >= nz / 4u && z < (3u * nz) / 4u);
                        st->b_u0[id] = (uint32_t)in;
                        gsup[id] = (float)in;
                        if (in) {
                            float r2 = fx * fx + 1.15f * fy * fy + 0.9f * fz * fz;
                            float val = 0.6f + 0.8f * expf(-0.5f * r2) +
                                        0.15f * sinf(1.3f * fx + 0.7f * fy - 0.9f * fz);
                            if (val < 0.2f) val = 0.2f;
                            st->w0[id] = val;
                            st->w1[id] = 0.0f;
                            // Perturbed initial guess around true object (real positive inside support)
                            st->b_f1[2u * id] = val * (0.90f + 0.20f * xrvs_u01(&seed));
                            st->b_f1[2u * id + 1u] = 0.0f;
                        }
                    }
                }
            }
            // Exact 3D forward FFT of rho_true via vDSP -> consistent diffraction amplitudes M(q)
            {
                size_t plane = (size_t)ny * nx;
                float *cr = st->w4, *ci = cr + mmax, *br = ci + mmax, *bi = br + mmax;
                DSPSplitComplex tb = {br, bi};
                for (uint32_t z = 0u; z < nz; z++) {
                    size_t zo = (size_t)z * plane;
                    for (uint32_t y = 0u; y < ny; y++) {
                        DSPSplitComplex sc = {st->w0 + zo + (size_t)y * nx, st->w1 + zo + (size_t)y * nx};
                        vDSP_fft_zipt(st->vdsp_fx, &sc, 1, &tb, st->lnx, kFFTDirection_Forward);
                    }
                    for (uint32_t x = 0u; x < nx; x++) {
                        for (uint32_t y = 0u; y < ny; y++) { cr[y] = st->w0[zo + (size_t)y * nx + x]; ci[y] = st->w1[zo + (size_t)y * nx + x]; }
                        DSPSplitComplex sc = {cr, ci};
                        vDSP_fft_zipt(st->vdsp_fy, &sc, 1, &tb, st->lny, kFFTDirection_Forward);
                        for (uint32_t y = 0u; y < ny; y++) { st->w0[zo + (size_t)y * nx + x] = cr[y]; st->w1[zo + (size_t)y * nx + x] = ci[y]; }
                    }
                }
                for (uint32_t y = 0u; y < ny; y++) {
                    size_t yo = (size_t)y * nx;
                    for (uint32_t x = 0u; x < nx; x++) {
                        for (uint32_t z = 0u; z < nz; z++) { cr[z] = st->w0[(size_t)z * plane + yo + x]; ci[z] = st->w1[(size_t)z * plane + yo + x]; }
                        DSPSplitComplex sc = {cr, ci};
                        vDSP_fft_zipt(st->vdsp_fz, &sc, 1, &tb, st->lnz, kFFTDirection_Forward);
                        for (uint32_t z = 0u; z < nz; z++) {
                            size_t id = (size_t)z * plane + yo + x;
                            st->b_f0[id] = hypotf(cr[z], ci[z]);
                        }
                    }
                }
            }
            memcpy(st->m_in0.contents, st->b_f0, (size_t)vol * 4u);
            memcpy(st->m_in1.contents, st->b_u0, (size_t)vol * 4u);
            memcpy(st->m_in2.contents, st->b_f1, (size_t)vol * 8u);
            memcpy(st->g_in0.contents, st->b_f0, (size_t)vol * 4u);
            memcpy(st->g_in2.contents, st->b_f1, (size_t)vol * 8u);
            build_cdi_mpsgraphs(st);
            ms = bm_cpu_xray_cdi3d_f32(st->b_f0, st->b_u0, st->b_f1, ref0, NULL, &st->p_cdi, NULL);
            if (ms != BM_OK) { free(ref0); snprintf(message, message_size, "cdi ref failed"); return ms; }
            bytes = (double)(vol * 24ull * (uint64_t)nit);
            flops = (double)nit * 10.0 * (double)vol * (double)(st->lnx + st->lny + st->lnz);
            cands[ncands++] = XC_VDSP; cands[ncands++] = XC_GCD10;
            cands[ncands++] = XC_MG_EX1; cands[ncands++] = XC_MG_EX1_EV;
            cands[ncands++] = XC_MG_EX0; cands[ncands++] = XC_MG_EX0_EV;
            cands[ncands++] = XC_MG_L1;  cands[ncands++] = XC_MG_L1_EV;
            cands[ncands++] = XC_MG_L0;  cands[ncands++] = XC_MG_L0_EV;
        } else if (kind == XRVS_BLOCH) {
            uint32_t nb = (uint32_t)request->dims[0], m = (uint32_t)request->dims[1], nth = 4u;
            if (nb > BM_XRAY_BLOCH_MAX_TILTS || m < BM_XRAY_BLOCH_MIN_BEAMS || m > BM_XRAY_BLOCH_MAX_BEAMS) {
                snprintf(message, message_size, "bloch dims out of range"); return BM_ERR_RANGE;
            }
            if ((uint64_t)nb * nth * m * 32ull > XRVS_MAX_MEM_BYTES) {
                snprintf(message, message_size, "bloch exceeds 6 GiB cap"); return BM_ERR_RANGE;
            }
            st->p_bloch = bm_xray_bloch_params_default(nb, m, nth, 39.87f);
            size_t n_psi = (size_t)nb * nth * m * 2u, n_int = (size_t)nb * nth * m;
            st->b_f0 = (float *)malloc((size_t)nb * m * 4u);
            st->b_f1 = (float *)calloc((size_t)m * m * 2u, 4u);
            st->b_f2 = (float *)malloc(nth * 4u);
            st->b_out0 = (float *)malloc(n_psi * 4u);
            st->b_out1 = (float *)malloc(n_int * 4u);
            st->b_out2 = (float *)malloc((size_t)nb * m * 4u);
            st->w0_stride = (size_t)m * m * 2u;
            st->w1_stride = (size_t)(2u * m + m * m) * 2u;
            st->w2_stride = (size_t)(1u + 5u * m + 2u * m * m);
            st->wi0_stride = (size_t)(3u + 5u * m);
            st->w0 = (float *)malloc(XRVS_PARTS * st->w0_stride * 4u);
            st->w1 = (float *)malloc(XRVS_PARTS * st->w1_stride * 4u);
            st->w2 = (float *)malloc(XRVS_PARTS * st->w2_stride * 4u);
            st->wi0 = (int *)malloc(XRVS_PARTS * st->wi0_stride * sizeof(__LAPACK_int));
            st->m_in0 = new_xrvs_sh((uint64_t)nb * m * 4ull);
            st->m_in1 = new_xrvs_sh((uint64_t)m * m * 8ull);
            st->m_in2 = new_xrvs_sh((uint64_t)nth * 4ull);
            st->m_out0 = new_xrvs_sh((uint64_t)n_psi * 4ull);
            st->m_out1 = new_xrvs_sh((uint64_t)n_int * 4ull);
            st->m_out2 = new_xrvs_sh((uint64_t)nb * m * 4ull);
            ref0 = (float *)malloc(n_psi * 4u); ref1 = (float *)malloc(n_int * 4u); ref2 = (float *)malloc((size_t)nb * m * 4u);
            if (!st->b_f0 || !st->b_f1 || !st->b_f2 || !st->b_out0 || !st->b_out1 || !st->b_out2 ||
                !st->w0 || !st->w1 || !st->w2 || !st->wi0 || !ref0 || !ref1 || !ref2 ||
                !st->m_in0 || !st->m_in1 || !st->m_in2 || !st->m_out0 || !st->m_out1 || !st->m_out2) {
                free(ref0); free(ref1); free(ref2); snprintf(message, message_size, "out of memory"); return BM_ERR_MEMORY;
            }
            float th_v[4] = {0.0f, 100.0f, 250.0f, 500.0f};
            memcpy(st->b_f2, th_v, sizeof th_v);
            for (uint32_t i = 0u; i < m; i++) {
                for (uint32_t j = i + 1u; j < m; j++) {
                    float d = (float)(j - i);
                    float vr = 0.08f / (1.0f + 0.3f * d * d);
                    float vi = 0.03f * sinf(0.7f * (float)(i + j)) / (1.0f + 0.3f * d * d);
                    st->b_f1[((size_t)i * m + j) * 2u] = vr; st->b_f1[((size_t)i * m + j) * 2u + 1u] = vi;
                    st->b_f1[((size_t)j * m + i) * 2u] = vr; st->b_f1[((size_t)j * m + i) * 2u + 1u] = -vi;
                }
            }
            for (uint32_t b = 0u; b < nb; b++) {
                for (uint32_t g = 0u; g < m; g++) {
                    st->b_f0[(size_t)b * m + g] = 0.002f * ((float)g - 0.5f * (float)m) + 0.001f * (xrvs_u01(&seed) - 0.5f);
                }
            }
            memcpy(st->m_in0.contents, st->b_f0, (size_t)nb * m * 4u);
            memcpy(st->m_in1.contents, st->b_f1, (size_t)m * m * 8u);
            memcpy(st->m_in2.contents, st->b_f2, nth * 4u);
            ms = bm_cpu_xray_bloch_f32(st->b_f0, st->b_f1, st->b_f2, ref0, ref1, ref2, &st->p_bloch, NULL);
            if (ms != BM_OK) { free(ref0); free(ref1); free(ref2); snprintf(message, message_size, "bloch ref failed"); return ms; }
            bytes = (double)((uint64_t)nb * m * (4ull + nth * 12ull + 4ull));
            flops = (double)nb * ((16.0 / 3.0) * (double)m * m * m + 12.0 * (double)m * m * nth);
            cands[ncands++] = XC_LAPACK; cands[ncands++] = XC_CHEEV; cands[ncands++] = XC_GCD10;
        } else {
            uint32_t nm = (uint32_t)request->dims[0], nq = (uint32_t)request->dims[1];
            if (nm > BM_XRAY_SAXS_MAX_MODELS || nq > BM_XRAY_SAXS_MAX_Q) {
                snprintf(message, message_size, "saxs dims out of range"); return BM_ERR_RANGE;
            }
            if ((uint64_t)nm * nq * 16ull > XRVS_MAX_MEM_BYTES) {
                snprintf(message, message_size, "saxs exceeds 6 GiB cap"); return BM_ERR_RANGE;
            }
            st->p_saxs = bm_xray_saxs_params_default(nm, nq, BM_XRAY_SAXS_SPHERE, BM_XRAY_SAXS_PD_SCHULTZ);
            st->b_f0 = (float *)malloc(nq * 4u);
            st->b_f1 = (float *)calloc((size_t)nm * 12u, 4u);
            st->b_f2 = (float *)malloc(nq * 4u);
            st->b_f3 = (float *)malloc(nq * 4u);
            st->b_out0 = (float *)malloc((size_t)nm * nq * 4u);
            st->b_out1 = (float *)malloc((size_t)nm * 16u);
            st->w0_stride = nq;
            st->w0 = (float *)malloc(XRVS_PARTS * (size_t)nq * 4u);
            st->w1 = (float *)malloc(XRVS_PARTS * (size_t)nq * 4u);
            st->w2 = (float *)malloc(XRVS_PARTS * (size_t)nq * 4u);
            st->w3 = (float *)malloc(XRVS_PARTS * (size_t)nq * 4u);
            st->m_in0 = new_xrvs_sh((uint64_t)nq * 4ull);
            st->m_in1 = new_xrvs_sh((uint64_t)nm * 48ull);
            st->m_in2 = new_xrvs_sh((uint64_t)nq * 4ull);
            st->m_in3 = new_xrvs_sh((uint64_t)nq * 4ull);
            st->m_out0 = new_xrvs_sh((uint64_t)nm * nq * 4ull);
            st->m_out1 = new_xrvs_sh((uint64_t)nm * 16ull);
            st->g_in0 = new_xrvs_sh((uint64_t)nq * 4ull);
            st->g_in1 = new_xrvs_sh((uint64_t)nm * 48ull);
            st->g_in2 = new_xrvs_sh((uint64_t)nq * 4ull);
            st->g_in3 = new_xrvs_sh((uint64_t)nq * 4ull);
            st->g_out0 = new_xrvs_sh((uint64_t)nm * nq * 4ull);
            st->g_out1 = new_xrvs_sh((uint64_t)nm * 16ull);
            ref0 = (float *)malloc((size_t)nm * nq * 4u);
            ref1 = (float *)malloc((size_t)nm * 16u);
            if (!st->b_f0 || !st->b_f1 || !st->b_f2 || !st->b_f3 || !st->b_out0 || !st->b_out1 ||
                !st->w0 || !st->w1 || !st->w2 || !st->w3 || !ref0 || !ref1 ||
                !st->m_in0 || !st->m_in1 || !st->m_in2 || !st->m_in3 || !st->m_out0 || !st->m_out1 ||
                !st->g_in0 || !st->g_in1 || !st->g_in2 || !st->g_in3 || !st->g_out0 || !st->g_out1) {
                free(ref0); free(ref1); snprintf(message, message_size, "out of memory"); return BM_ERR_MEMORY;
            }
            for (uint32_t i = 0u; i < nq; i++) {
                float q = 0.002f + 0.35f * (float)i / (float)(nq > 1u ? nq - 1u : 1u);
                st->b_f0[i] = q;
                st->b_f2[i] = 10.0f / (1.0f + 400.0f * q * q);
                st->b_f3[i] = 0.1f;
            }
            for (uint32_t m = 0u; m < nm; m++) {
                float r1 = 20.0f + 60.0f * xrvs_u01(&seed);
                float row[12] = {0.05f + 0.15f * xrvs_u01(&seed), 1.5f, r1, 0, 0, 0,
                                 0.08f + 0.15f * xrvs_u01(&seed), 0.05f + 0.30f * xrvs_u01(&seed),
                                 r1 * 1.05f, 0.02f, 0, 0};
                memcpy(st->b_f1 + (size_t)m * 12u, row, sizeof row);
            }
            memcpy(st->m_in0.contents, st->b_f0, (size_t)nq * 4u);
            memcpy(st->m_in1.contents, st->b_f1, (size_t)nm * 48u);
            memcpy(st->m_in2.contents, st->b_f2, (size_t)nq * 4u);
            memcpy(st->m_in3.contents, st->b_f3, (size_t)nq * 4u);
            memcpy(st->g_in0.contents, st->b_f0, (size_t)nq * 4u);
            memcpy(st->g_in1.contents, st->b_f1, (size_t)nm * 48u);
            memcpy(st->g_in2.contents, st->b_f2, (size_t)nq * 4u);
            memcpy(st->g_in3.contents, st->b_f3, (size_t)nq * 4u);
            build_saxs_mpsgraphs(st);
            ms = bm_cpu_xray_saxs_f32(st->b_f0, st->b_f1, st->b_f2, st->b_f3, ref0, ref1, &st->p_saxs, NULL);
            if (ms != BM_OK) { free(ref0); free(ref1); snprintf(message, message_size, "saxs ref failed"); return ms; }
            bytes = (double)((uint64_t)nm * (64ull + nq * 4ull));
            flops = (double)nm * (double)nq * ((double)st->p_saxs.pd_pts * 20.0 + 48.0);
            cands[ncands++] = XC_VFORCE; cands[ncands++] = XC_GCD10;
            cands[ncands++] = XC_MG_EX1; cands[ncands++] = XC_MG_EX1_EV;
            cands[ncands++] = XC_MG_EX0; cands[ncands++] = XC_MG_EX0_EV;
            cands[ncands++] = XC_MG_L1;  cands[ncands++] = XC_MG_L1_EV;
            cands[ncands++] = XC_MG_L0;  cands[ncands++] = XC_MG_L0_EV;
        }

        // Verify ours once
        ms = run_ours_once(st);
        if (ms != BM_OK) {
            free(ref0); free(ref1); free(ref2);
            snprintf(message, message_size, "ours failed (%d)", (int)ms);
            return ms;
        }
        if (request->corrupt == VS_OURS) corrupt_side(st, VS_OURS, XC_GCD10);
        pair->check_pass[VS_OURS] =
            verify_side(st, VS_OURS, XC_GCD10, ref0, ref1, ref2,
                        pair->check[VS_OURS], sizeof pair->check[VS_OURS]);

        // Trial every Apple baseline candidate and pick fastest passing shown_4g
        double best_shown = INFINITY;
        int best_idx = -1, best_pass = 0;
        int skip_slow_mpsg = 0;
        char best_chk[160] = "no passing baseline";
        pair->trials[0] = '\0';

        for (int ci = 0; ci < ncands; ci++) {
            xrvs_cand c = cands[ci];
            if (skip_slow_mpsg && xrvs_is_mpsg(c)) {
                xrvs_add_trial(pair->trials, sizeof pair->trials,
                               xrvs_cand_name(c), INFINITY, 0);
                continue;
            }
            const uint64_t vt0 = bm_cpu_now_ns();
            bm_status bs = run_base_cand(st, c);
            const uint64_t verify_ns = bm_cpu_now_ns() - vt0;
            int c_pass = 0;
            char c_chk[160] = "failed";
            if (bs == BM_OK) {
                if (request->corrupt == VS_BASE) corrupt_side(st, VS_BASE, c);
                c_pass = verify_side(st, VS_BASE, c, ref0, ref1, ref2, c_chk, sizeof c_chk);
            }
            double med_ns = INFINITY;
            if (bs == BM_OK && (c_pass || request->corrupt == VS_BASE)) {
                // Always run warm timed samples after the first call (MPSGraph JIT-compiles on call 0)
                if (!xrvs_is_mpsg(c) && verify_ns >= 500000000ull) {
                    med_ns = (double)verify_ns;
                } else {
                    uint64_t w0_t = bm_cpu_now_ns();
                    int wr = 0;
                    while (wr < 1 || (bm_cpu_now_ns() - w0_t < XRVS_TRIAL_WARM_NS && wr < 3)) {
                        if (run_base_cand(st, c) != BM_OK) break;
                        wr++;
                    }
                    double samp[XRVS_TRIAL_SAMPLES];
                    int ok_s = 1;
                    for (int r = 0; r < XRVS_TRIAL_SAMPLES; r++) {
                        uint64_t t0 = bm_cpu_now_ns();
                        if (run_base_cand(st, c) != BM_OK) { ok_s = 0; break; }
                        samp[r] = (double)(bm_cpu_now_ns() - t0);
                    }
                    if (ok_s) med_ns = xrvs_median_d(samp, XRVS_TRIAL_SAMPLES);
                }
            }
            if (xrvs_is_mpsg(c) && best_pass && isfinite(med_ns) &&
                med_ns >= 2000000000.0 && med_ns > 50.0 * best_shown) {
                skip_slow_mpsg = 1;
            }
            xrvs_add_trial(pair->trials, sizeof pair->trials, xrvs_cand_name(c),
                           med_ns, isfinite(med_ns));
            double sh = isfinite(med_ns) ? xrvs_shown_4g(med_ns) : INFINITY;
            if ((c_pass && (!best_pass || sh < best_shown)) ||
                (!best_pass && sh < best_shown) || best_idx < 0) {
                best_shown = sh;
                best_idx = ci;
                best_pass = c_pass;
                snprintf(best_chk, sizeof best_chk, "%s", c_chk);
            }
        }

        free(ref0); free(ref1); free(ref2);

        if (best_idx < 0) {
            snprintf(message, message_size, "no baseline candidate succeeded");
            return BM_ERR_UNSUPPORTED;
        }
        st->base_cand = cands[best_idx];
        snprintf(pair->base_call, sizeof pair->base_call, "%s",
                 xrvs_cand_name(st->base_cand));
        pair->check_pass[VS_BASE] = best_pass;
        snprintf(pair->check[VS_BASE], sizeof pair->check[VS_BASE], "%s", best_chk);

        // Cap adaptive HETERO settle at 4 total calls (1 check + 3 warmup)
        if (ours_mode == BM_XRAY_HETERO && pair->check_pass[VS_OURS]) {
            for (int w = 0; w < 3; w++) {
                if (run_ours_once(st) != BM_OK) break;
            }
        }

        pair->bytes = bytes;
        pair->flops = flops;
        pair->calls = 1u;
        pair->state = (__bridge_retained void *)st;
        pair->sample = xr_vs_sample;
        pair->release = xr_vs_release;
        return BM_OK;
    }
}
