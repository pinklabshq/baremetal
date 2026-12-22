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

#include <baremetal/mat.h>
#include <baremetal/status.h>
#include <baremetal/timing.h>

#define MVS_MAX_MEM_BYTES ((uint64_t)6u << 30)
#define MVS_PARTS 10u
#define MVS_TRIAL_SAMPLES 3
#define MVS_TRIAL_WARM_NS 8000000ull
#define MVS_SPIN_TIMEOUT_NS 60000000000ull
#define MVS_SETTLE_CALLS 8
#define MVS_PI 3.14159265358979323846264338327950288
#define MVS_TWO_PI 6.28318530717958647692528676655900577

typedef enum mvs_case {
    MVS_CH = 0,
    MVS_AC = 1,
    MVS_HOMOG = 2,
    MVS_CP = 3,
    MVS_EAM = 4,
    MVS_XRD = 5,
} mvs_case;

typedef enum mvs_cand {
    MC_GCD10 = 0,
    MC_VDSP = 1,
    MC_VFORCE = 2,
    MC_BLAS_VF = 3,
    MC_MG_EX1 = 4,
    MC_MG_EX1_EV = 5,
    MC_MG_EX0 = 6,
    MC_MG_EX0_EV = 7,
    MC_MG_L1 = 8,
    MC_MG_L1_EV = 9,
    MC_MG_L0 = 10,
    MC_MG_L0_EV = 11,
} mvs_cand;

static const char *mvs_cand_name(mvs_cand c)
{
    switch (c) {
    case MC_GCD10: return "gcd10";
    case MC_VDSP: return "vdsp";
    case MC_VFORCE: return "vforce";
    case MC_BLAS_VF: return "blas+vf";
    case MC_MG_EX1: return "ex1";
    case MC_MG_EX1_EV: return "ex1.ev";
    case MC_MG_EX0: return "ex0";
    case MC_MG_EX0_EV: return "ex0.ev";
    case MC_MG_L1: return "l1";
    case MC_MG_L1_EV: return "l1.ev";
    case MC_MG_L0: return "l0";
    case MC_MG_L0_EV: return "l0.ev";
    }
    return "unknown";
}

static int mvs_is_mpsg(mvs_cand c)
{
    return c >= MC_MG_EX1 && c <= MC_MG_L0_EV;
}

static id<MTLDevice> g_mvs_dev;
static id<MTLCommandQueue> g_mvs_queue;
static id<MTLSharedEvent> g_mvs_ev;
static uint64_t g_mvs_sig;

static bm_status open_mvs_metal(char *message, size_t message_size)
{
    if (g_mvs_dev != nil) return BM_OK;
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
    g_mvs_dev = dev;
    g_mvs_queue = q;
    g_mvs_ev = ev;
    return BM_OK;
}

static id<MTLBuffer> new_mvs_sh(uint64_t bytes)
{
    const uint64_t len = bytes > 0u ? bytes : 64u;
    if (len > (uint64_t)UINT32_MAX) return nil;
    return [g_mvs_dev newBufferWithLength:(NSUInteger)len
                                  options:MTLResourceStorageModeShared];
}

static bm_status wait_cb_mvs(id<MTLCommandBuffer> cb, int use_event)
{
    if (use_event) {
        const uint64_t sig = ++g_mvs_sig;
        [cb encodeSignalEvent:g_mvs_ev value:sig];
        [cb commit];
        const uint64_t t0 = bm_cpu_now_ns();
        while (g_mvs_ev.signaledValue < sig) {
            __asm__ volatile("yield");
            if (bm_cpu_now_ns() - t0 > MVS_SPIN_TIMEOUT_NS) {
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

static int mvs_cmp_d(const void *a, const void *b)
{
    const double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}

static double mvs_median_d(double *a, int n)
{
    qsort(a, (size_t)n, sizeof(double), mvs_cmp_d);
    return (n & 1) ? a[n / 2] : 0.5 * (a[n / 2 - 1] + a[n / 2]);
}

static double mvs_shown_4g(double ns)
{
    char buf[64];
    snprintf(buf, sizeof buf, "%.4g", ns);
    return strtod(buf, NULL);
}

static void mvs_add_trial(char *dst, size_t sz, const char *name, double ns,
                          int ok)
{
    const size_t cur = strlen(dst);
    if (cur + 1u >= sz) return;
    snprintf(dst + cur, sz - cur, "%s%s=%.4g", cur > 0u ? " " : "", name,
             (ok && isfinite(ns)) ? ns : INFINITY);
}

static uint64_t mvs_rng(uint64_t *s)
{
    uint64_t x = *s;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    *s = x;
    return x * 2685821657736338717ull;
}

static double mvs_u01(uint64_t *s)
{
    return (double)(mvs_rng(s) >> 11) * (1.0 / 9007199254740992.0);
}

static double mvs_rel_l2(const float *a, const float *b, size_t n)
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

static uint32_t mvs_ilog2(uint32_t n)
{
    uint32_t lg = 0u;
    while ((1u << lg) < n) lg++;
    return lg;
}

static int mvs_is_pow2(uint32_t n)
{
    return n > 0u && (n & (n - 1u)) == 0u;
}

// ---------------------------------------------------------------------------
// MPSGraph Single-Step / Ping-Pong Multi-Step Wrapper (ex1/ex0/l1/l0 + .ev)
// ---------------------------------------------------------------------------

@interface BmMatMgStep : NSObject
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

@implementation BmMatMgStep
@end

static BmMatMgStep *mvs_compile_step(
    MPSGraph *g,
    NSDictionary<MPSGraphTensor *, MPSGraphTensorData *> *feeds,
    NSDictionary<MPSGraphTensor *, MPSGraphTensorData *> *res,
    MPSGraphOptimization opt, int use_exec)
{
    MPSGraphCompilationDescriptor *cd = [MPSGraphCompilationDescriptor new];
    cd.optimizationLevel = opt;
    BmMatMgStep *s = [BmMatMgStep new];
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
        MPSGraphDevice *gdev = [MPSGraphDevice deviceWithMTLDevice:g_mvs_dev];
        MPSGraphExecutable *exec = nil;
        @try {
            exec = [g compileWithDevice:gdev
                                  feeds:ft
                          targetTensors:res.allKeys
                       targetOperations:nil
                  compilationDescriptor:cd];
        } @catch (NSException *ex) {
            (void)ex;
            return nil;
        }
        if (exec == nil) return nil;
        NSMutableArray<MPSGraphTensorData *> *in_a = [NSMutableArray new];
        for (MPSGraphTensor *t in exec.feedTensors) {
            MPSGraphTensorData *d = feeds[t];
            if (d == nil) return nil;
            [in_a addObject:d];
        }
        NSMutableArray<MPSGraphTensorData *> *out_a = [NSMutableArray new];
        for (MPSGraphTensor *t in exec.targetTensors) {
            MPSGraphTensorData *d = res[t];
            if (d == nil) return nil;
            [out_a addObject:d];
        }
        s.exec = exec;
        s.execIn = in_a;
        s.execOut = out_a;
    } else {
        MPSGraphExecutionDescriptor *ed = [MPSGraphExecutionDescriptor new];
        ed.compilationDescriptor = cd;
        s.execDesc = ed;
    }
    return s;
}

static BmMatMgStep *mvs_clone_step(
    BmMatMgStep *tmpl,
    NSDictionary<MPSGraphTensor *, MPSGraphTensorData *> *feeds,
    NSDictionary<MPSGraphTensor *, MPSGraphTensorData *> *res)
{
    if (tmpl == nil) return nil;
    BmMatMgStep *s = [BmMatMgStep new];
    s.graph = tmpl.graph;
    s.exec = tmpl.exec;
    s.execDesc = tmpl.execDesc;
    s.feeds = feeds;
    s.res = res;
    if (tmpl.exec != nil) {
        NSMutableArray<MPSGraphTensorData *> *in_a = [NSMutableArray new];
        for (MPSGraphTensor *t in tmpl.exec.feedTensors) {
            MPSGraphTensorData *d = feeds[t];
            if (d == nil) return nil;
            [in_a addObject:d];
        }
        NSMutableArray<MPSGraphTensorData *> *out_a = [NSMutableArray new];
        for (MPSGraphTensor *t in tmpl.exec.targetTensors) {
            MPSGraphTensorData *d = res[t];
            if (d == nil) return nil;
            [out_a addObject:d];
        }
        s.execIn = in_a;
        s.execOut = out_a;
    }
    return s;
}

static void mvs_encode_step(MPSCommandBuffer *mcb, BmMatMgStep *s)
{
    if (s.exec != nil) {
        [s.exec encodeToCommandBuffer:mcb
                          inputsArray:s.execIn
                         resultsArray:s.execOut
                  executionDescriptor:nil];
    } else {
        [s.graph encodeToCommandBuffer:mcb
                                 feeds:s.feeds
                      targetOperations:nil
                     resultsDictionary:s.res
                   executionDescriptor:s.execDesc];
    }
}

@interface BmMatMgProg : NSObject
@property(nonatomic, strong) BmMatMgStep *pre;
@property(nonatomic, strong) BmMatMgStep *step0;
@property(nonatomic, strong) BmMatMgStep *step1;
@property(nonatomic, strong) BmMatMgStep *post;
@property(nonatomic, strong) NSArray<BmMatMgStep *> *tiles;
@property(nonatomic) uint32_t nIters;
@end

@implementation BmMatMgProg
@end

// ---------------------------------------------------------------------------
// ObjC-Managed Benchmark State (ARC-Safe & OOM-Safe Teardown)
// ---------------------------------------------------------------------------

@interface BmMatVsState : NSObject {
@public
    mvs_case kind;
    mvs_cand base_cand;
    bm_gpu_mat *ours_ctx;
    dispatch_queue_t q_gcd;
    FFTSetup vdsp_fft;

    // Descriptors
    bm_mat_ch_desc d_ch;
    bm_mat_ac_desc d_ac;
    bm_mat_homog_desc d_hom;
    bm_mat_cp_desc d_cp;
    bm_mat_eam_desc d_eam;
    bm_mat_xrd_desc d_xrd;

    // Ours Metal buffers
    id<MTLBuffer> m_in0, m_in1, m_in2, m_in3;
    id<MTLBuffer> m_out0, m_out1, m_out2, m_out3;

    // Independent Base CPU inputs & outputs
    float *b_in0, *b_in1, *b_in2, *b_in3;
    float *b_out0, *b_out1, *b_out2, *b_out3;
    uint32_t *b_u0;

    // Zero-malloc workspaces for CPU / Accelerate / GCD baselines
    float *w0, *w1, *w2, *w3, *w4, *w5, *w6, *w7, *w8, *w9;
    float *w10, *w11, *w12, *w13;
    uint32_t *wu0, *wu1, *wu2, *wu3;
    uint64_t *wl0;

    // Precomputed CPU FFT twiddles for pure GCD baseline
    float *tw_x_re, *tw_x_im, *tw_y_re, *tw_y_im;
    uint32_t xrd_tile_r;

    // Independent MPSGraph buffers and programs (0=ex1, 1=ex0, 2=l1, 3=l0)
    id<MTLBuffer> mg_in0, mg_in1, mg_in2, mg_in3;
    id<MTLBuffer> mg_a0, mg_a1, mg_a2, mg_a3;
    id<MTLBuffer> mg_b0, mg_b1, mg_b2, mg_b3;
    id<MTLBuffer> mg_out0, mg_out1;
    NSArray<BmMatMgProg *> *mg_progs;
}
@end

@implementation BmMatVsState
- (void)dealloc
{
    if (ours_ctx != NULL) bm_gpu_mat_free(ours_ctx);
    if (vdsp_fft != NULL) vDSP_destroy_fftsetup(vdsp_fft);
    free(b_in0); free(b_in1); free(b_in2); free(b_in3);
    free(b_out0); free(b_out1); free(b_out2); free(b_out3);
    free(b_u0);
    free(w0); free(w1); free(w2); free(w3); free(w4);
    free(w5); free(w6); free(w7); free(w8); free(w9);
    free(w10); free(w11); free(w12); free(w13);
    free(wu0); free(wu1); free(wu2); free(wu3);
    free(wl0);
    free(tw_x_re); free(tw_x_im); free(tw_y_re); free(tw_y_im);
}
@end

// ---------------------------------------------------------------------------
// Generic Zero-Malloc 1D Radix-2 FFT Helpers (Pure GCD & Accelerate vDSP)
// ---------------------------------------------------------------------------

static void mvs_init_tw(uint32_t n, float *re, float *im)
{
    for (uint32_t k = 0u; k < n; k++) {
        const double ang = -MVS_TWO_PI * (double)k / (double)n;
        re[k] = (float)cos(ang);
        im[k] = (float)sin(ang);
    }
}

static void gcd_fft_c2c(float *re, float *im, uint32_t n, const float *tw_r,
                        const float *tw_i, int inv)
{
    uint32_t j = 0u;
    for (uint32_t i = 1u; i < n; i++) {
        uint32_t bit = n >> 1u;
        while (j & bit) { j ^= bit; bit >>= 1u; }
        j ^= bit;
        if (i < j) {
            float tr = re[i]; re[i] = re[j]; re[j] = tr;
            float ti = im[i]; im[i] = im[j]; im[j] = ti;
        }
    }
    const float sgn = inv ? -1.0f : 1.0f;
    for (uint32_t len = 2u; len <= n; len <<= 1u) {
        const uint32_t half = len >> 1u;
        const uint32_t stride = n / len;
        for (uint32_t i = 0u; i < n; i += len) {
            for (uint32_t k = 0u; k < half; k++) {
                const uint32_t idx = k * stride;
                const float wr = tw_r[idx];
                const float wi = sgn * tw_i[idx];
                const float xr = re[i + k + half], xi = im[i + k + half];
                const float vr = wr * xr - wi * xi;
                const float vi = wr * xi + wi * xr;
                const float ur = re[i + k], ui = im[i + k];
                re[i + k] = ur + vr;
                im[i + k] = ui + vi;
                re[i + k + half] = ur - vr;
                im[i + k + half] = ui - vi;
            }
        }
    }
    if (inv) {
        const float sc = 1.0f / (float)n;
        for (uint32_t i = 0u; i < n; i++) { re[i] *= sc; im[i] *= sc; }
    }
}

static void mvs_r2c_2d(BmMatVsState *st, int use_vdsp, const float *in,
                       float *fr, float *fi, uint32_t ny, uint32_t nx)
{
    const uint32_t nxh = (nx >> 1u) + 1u;
    const uint32_t lgx = mvs_ilog2(nx), lgy = mvs_ilog2(ny);
    const uint32_t py = ny < MVS_PARTS ? ny : MVS_PARTS;
    dispatch_apply(py, st->q_gcd, ^(size_t p) {
        const uint32_t y0 = (uint32_t)((uint64_t)p * ny / py);
        const uint32_t y1 = (uint32_t)((uint64_t)(p + 1u) * ny / py);
        float *tr = st->w6 + (size_t)p * nx;
        float *ti = st->w7 + (size_t)p * nx;
        const uint32_t mh = nx >> 1u;
        for (uint32_t y = y0; y < y1; y++) {
            const float *row = in + (size_t)y * nx;
            float *or_ = fr + (size_t)y * nxh;
            float *oi = fi + (size_t)y * nxh;
            if (use_vdsp) {
                for (uint32_t k = 0u; k < mh; k++) {
                    tr[k] = row[2u * k];
                    ti[k] = row[2u * k + 1u];
                }
                DSPSplitComplex sc = {tr, ti};
                vDSP_fft_zrip(st->vdsp_fft, &sc, 1, lgx, kFFTDirection_Forward);
                or_[0] = 0.5f * tr[0]; oi[0] = 0.0f;
                or_[mh] = 0.5f * ti[0]; oi[mh] = 0.0f;
                for (uint32_t k = 1u; k < mh; k++) {
                    or_[k] = 0.5f * tr[k];
                    oi[k] = 0.5f * ti[k];
                }
            } else {
                for (uint32_t k = 0u; k < nx; k++) { tr[k] = row[k]; ti[k] = 0.0f; }
                gcd_fft_c2c(tr, ti, nx, st->tw_x_re, st->tw_x_im, 0);
                for (uint32_t k = 0u; k < nxh; k++) { or_[k] = tr[k]; oi[k] = ti[k]; }
            }
        }
    });
    const uint32_t px = nxh < MVS_PARTS ? nxh : MVS_PARTS;
    dispatch_apply(px, st->q_gcd, ^(size_t p) {
        const uint32_t c0 = (uint32_t)((uint64_t)p * nxh / px);
        const uint32_t c1 = (uint32_t)((uint64_t)(p + 1u) * nxh / px);
        float *cr = st->w8 + (size_t)p * ny;
        float *ci = st->w9 + (size_t)p * ny;
        for (uint32_t c = c0; c < c1; c++) {
            for (uint32_t y = 0u; y < ny; y++) {
                cr[y] = fr[(size_t)y * nxh + c];
                ci[y] = fi[(size_t)y * nxh + c];
            }
            if (use_vdsp) {
                DSPSplitComplex sc = {cr, ci};
                vDSP_fft_zip(st->vdsp_fft, &sc, 1, lgy, kFFTDirection_Forward);
            } else {
                gcd_fft_c2c(cr, ci, ny, st->tw_y_re, st->tw_y_im, 0);
            }
            for (uint32_t y = 0u; y < ny; y++) {
                fr[(size_t)y * nxh + c] = cr[y];
                fi[(size_t)y * nxh + c] = ci[y];
            }
        }
    });
}

static void mvs_c2r_2d(BmMatVsState *st, int use_vdsp, float *fr, float *fi,
                       float *out, uint32_t ny, uint32_t nx)
{
    const uint32_t nxh = (nx >> 1u) + 1u;
    const uint32_t lgx = mvs_ilog2(nx), lgy = mvs_ilog2(ny);
    const float inv_ny = 1.0f / (float)ny;
    const float inv_nx = 1.0f / (float)nx;
    const uint32_t px = nxh < MVS_PARTS ? nxh : MVS_PARTS;
    dispatch_apply(px, st->q_gcd, ^(size_t p) {
        const uint32_t c0 = (uint32_t)((uint64_t)p * nxh / px);
        const uint32_t c1 = (uint32_t)((uint64_t)(p + 1u) * nxh / px);
        float *cr = st->w8 + (size_t)p * ny;
        float *ci = st->w9 + (size_t)p * ny;
        for (uint32_t c = c0; c < c1; c++) {
            for (uint32_t y = 0u; y < ny; y++) {
                cr[y] = fr[(size_t)y * nxh + c];
                ci[y] = fi[(size_t)y * nxh + c];
            }
            if (use_vdsp) {
                DSPSplitComplex sc = {cr, ci};
                vDSP_fft_zip(st->vdsp_fft, &sc, 1, lgy, kFFTDirection_Inverse);
                for (uint32_t y = 0u; y < ny; y++) {
                    fr[(size_t)y * nxh + c] = cr[y] * inv_ny;
                    fi[(size_t)y * nxh + c] = ci[y] * inv_ny;
                }
            } else {
                gcd_fft_c2c(cr, ci, ny, st->tw_y_re, st->tw_y_im, 1);
                for (uint32_t y = 0u; y < ny; y++) {
                    fr[(size_t)y * nxh + c] = cr[y];
                    fi[(size_t)y * nxh + c] = ci[y];
                }
            }
        }
    });
    const uint32_t py = ny < MVS_PARTS ? ny : MVS_PARTS;
    dispatch_apply(py, st->q_gcd, ^(size_t p) {
        const uint32_t y0 = (uint32_t)((uint64_t)p * ny / py);
        const uint32_t y1 = (uint32_t)((uint64_t)(p + 1u) * ny / py);
        float *tr = st->w6 + (size_t)p * nx;
        float *ti = st->w7 + (size_t)p * nx;
        const uint32_t mh = nx >> 1u;
        for (uint32_t y = y0; y < y1; y++) {
            const float *ir = fr + (size_t)y * nxh;
            const float *ii = fi + (size_t)y * nxh;
            float *dst = out + (size_t)y * nx;
            if (use_vdsp) {
                tr[0] = ir[0]; ti[0] = ir[mh];
                for (uint32_t k = 1u; k < mh; k++) { tr[k] = ir[k]; ti[k] = ii[k]; }
                DSPSplitComplex sc = {tr, ti};
                vDSP_fft_zrip(st->vdsp_fft, &sc, 1, lgx, kFFTDirection_Inverse);
                for (uint32_t k = 0u; k < mh; k++) {
                    dst[2u * k] = tr[k] * inv_nx;
                    dst[2u * k + 1u] = ti[k] * inv_nx;
                }
            } else {
                tr[0] = ir[0]; ti[0] = 0.0f;
                tr[mh] = ir[mh]; ti[mh] = 0.0f;
                for (uint32_t k = 1u; k < mh; k++) {
                    tr[k] = ir[k]; ti[k] = ii[k];
                    tr[nx - k] = ir[k]; ti[nx - k] = -ii[k];
                }
                gcd_fft_c2c(tr, ti, nx, st->tw_x_re, st->tw_x_im, 1);
                memcpy(dst, tr, (size_t)nx * sizeof(float));
            }
        }
    });
}

// ---------------------------------------------------------------------------
// Case 1 Baseline: Cahn-Hilliard (Accelerate vDSP + GCD10, and Pure GCD10)
// ---------------------------------------------------------------------------

static bm_status base_ch_run_cpu(BmMatVsState *st, int use_vdsp)
{
    const bm_mat_ch_desc *d = &st->d_ch;
    const uint32_t ny = d->ny, nx = d->nx, nxh = (nx >> 1u) + 1u;
    const size_t nv = (size_t)ny * nx;
    const size_t nsp = (size_t)ny * nxh;
    float *c_cur = st->b_out0;
    float *fp = st->w0;
    float *chr = st->w1, *chi = st->w2;
    float *fpr = st->w3, *fpi = st->w4;
    const float *mul_c = st->w10;
    const float *mul_f = st->w11;
    const float half_w = 0.5f * d->well_w;
    memcpy(c_cur, st->b_in0, nv * sizeof(float));
    mvs_r2c_2d(st, use_vdsp, c_cur, chr, chi, ny, nx);

    for (uint32_t s = 0u; s < d->n_steps; s++) {
        dispatch_apply(MVS_PARTS, st->q_gcd, ^(size_t p) {
            const size_t i0 = (nv * p) / MVS_PARTS;
            const size_t i1 = (nv * (p + 1u)) / MVS_PARTS;
            for (size_t i = i0; i < i1; i++) {
                const float v = c_cur[i];
                fp[i] = half_w * v * (1.0f - v) * (1.0f - 2.0f * v);
            }
        });
        mvs_r2c_2d(st, use_vdsp, fp, fpr, fpi, ny, nx);
        dispatch_apply(MVS_PARTS, st->q_gcd, ^(size_t p) {
            const size_t i0 = (nsp * p) / MVS_PARTS;
            const size_t i1 = (nsp * (p + 1u)) / MVS_PARTS;
            for (size_t i = i0; i < i1; i++) {
                const float mc = mul_c[i], mf = mul_f[i];
                const float nr = mc * chr[i] - mf * fpr[i];
                const float ni = mc * chi[i] - mf * fpi[i];
                chr[i] = nr; chi[i] = ni;
                fpr[i] = nr; fpi[i] = ni;
            }
        });
        mvs_c2r_2d(st, use_vdsp, fpr, fpi, c_cur, ny, nx);
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Case 2 Baseline: Multi-Order-Parameter Allen-Cahn (Zero-Malloc 10-Core GCD)
// ---------------------------------------------------------------------------

static bm_status base_ac_run_gcd(BmMatVsState *st)
{
    const bm_mat_ac_desc *d = &st->d_ac;
    const uint32_t ny = d->ny, nx = d->nx, P = d->n_orders;
    const size_t plane = (size_t)ny * nx;
    const size_t tot = (size_t)P * plane;
    float *cur = st->w0;
    float *nxt = st->b_out0;
    if ((d->n_steps & 1u) == 0u) {
        // Make final result land directly in st->b_out0 without extra copy
        cur = st->b_out0;
        nxt = st->w0;
    }
    memcpy(cur, st->b_in0, tot * sizeof(float));
    const float inv_dx2 = 1.0f / (d->dx * d->dx);
    const float inv_dy2 = 1.0f / (d->dy * d->dy);
    const float dtL = d->dt * d->mobility;
    const float kap = d->kappa, alp = d->alpha, bet = d->beta;
    const float two_gam = 2.0f * d->gamma;
    const uint32_t py = ny < MVS_PARTS ? ny : MVS_PARTS;

    for (uint32_t step = 0u; step < d->n_steps; step++) {
        float *src = cur;
        float *dst = nxt;
        dispatch_apply(py, st->q_gcd, ^(size_t tp) {
            const uint32_t y0 = (uint32_t)((uint64_t)tp * ny / py);
            const uint32_t y1 = (uint32_t)((uint64_t)(tp + 1u) * ny / py);
            float *sum2 = st->w1 + (size_t)tp * nx;
            for (uint32_t y = y0; y < y1; y++) {
                const uint32_t ym = (y == 0u) ? (ny - 1u) : (y - 1u);
                const uint32_t yp = (y + 1u == ny) ? 0u : (y + 1u);
                memset(sum2, 0, (size_t)nx * sizeof(float));
                for (uint32_t p = 0u; p < P; p++) {
                    const float *r = src + (size_t)p * plane + (size_t)y * nx;
                    for (uint32_t x = 0u; x < nx; x++) sum2[x] += r[x] * r[x];
                }
                for (uint32_t p = 0u; p < P; p++) {
                    const float *pl = src + (size_t)p * plane;
                    const float *rc = pl + (size_t)y * nx;
                    const float *ru = pl + (size_t)ym * nx;
                    const float *rd = pl + (size_t)yp * nx;
                    float *od = dst + (size_t)p * plane + (size_t)y * nx;
                    for (uint32_t x = 0u; x < nx; x++) {
                        const uint32_t xm = (x == 0u) ? (nx - 1u) : (x - 1u);
                        const uint32_t xp = (x + 1u == nx) ? 0u : (x + 1u);
                        const float v = rc[x];
                        const float lap = (rc[xm] + rc[xp] - 2.0f * v) * inv_dx2 +
                                          (ru[x] + rd[x] - 2.0f * v) * inv_dy2;
                        const float v2 = v * v;
                        const float coup = sum2[x] - v2;
                        const float rhs = -kap * lap - alp * v + bet * v2 * v +
                                          two_gam * v * coup;
                        od[x] = v - dtL * rhs;
                    }
                }
            }
        });
        float *tmp = cur; cur = nxt; nxt = tmp;
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Case 3 Baseline: 2D FFT Lippmann-Schwinger CG Homogenization (vDSP & GCD10)
// ---------------------------------------------------------------------------

static void base_hom_apply_gamma(BmMatVsState *st, int use_vdsp,
                                 const float *tau, float *out)
{
    const uint32_t ny = st->d_hom.ny, nx = st->d_hom.nx;
    const uint32_t nxh = (nx >> 1u) + 1u;
    const size_t nv = (size_t)ny * nx;
    const size_t nsp = (size_t)ny * nxh;
    float *fr = st->w0, *fi = st->w1;
    const float *g_nx = st->w10, *g_ny = st->w11;
    const float inv_mu0 = 1.0f / st->d_hom.mu0;
    const float half_im0 = 0.5f * inv_mu0;
    const float a0 = (st->d_hom.lambda0 + st->d_hom.mu0) /
                     (st->d_hom.mu0 * (st->d_hom.lambda0 + 2.0f * st->d_hom.mu0));
    for (uint32_t c = 0u; c < 3u; c++) {
        mvs_r2c_2d(st, use_vdsp, tau + (size_t)c * nv,
                   fr + (size_t)c * nsp, fi + (size_t)c * nsp, ny, nx);
    }
    dispatch_apply(MVS_PARTS, st->q_gcd, ^(size_t tp) {
        const size_t i0 = (nsp * tp) / MVS_PARTS;
        const size_t i1 = (nsp * (tp + 1u)) / MVS_PARTS;
        for (size_t i = i0; i < i1; i++) {
            const float ux = g_nx[i], uy = g_ny[i];
            if (ux == 0.0f && uy == 0.0f) {
                fr[i] = 0.0f; fi[i] = 0.0f;
                fr[nsp + i] = 0.0f; fi[nsp + i] = 0.0f;
                fr[2u * nsp + i] = 0.0f; fi[2u * nsp + i] = 0.0f;
                continue;
            }
            const float r0 = fr[i], i0v = fi[i];
            const float r1 = fr[nsp + i], i1v = fi[nsp + i];
            const float r2 = fr[2u * nsp + i], i2v = fi[2u * nsp + i];
            const float txr = r0 * ux + r2 * uy, txi = i0v * ux + i2v * uy;
            const float tyr = r2 * ux + r1 * uy, tyi = i2v * ux + i1v * uy;
            const float scr = txr * ux + tyr * uy, sci = txi * ux + tyi * uy;
            fr[i] = inv_mu0 * ux * txr - a0 * ux * ux * scr;
            fi[i] = inv_mu0 * ux * txi - a0 * ux * ux * sci;
            fr[nsp + i] = inv_mu0 * uy * tyr - a0 * uy * uy * scr;
            fi[nsp + i] = inv_mu0 * uy * tyi - a0 * uy * uy * sci;
            fr[2u * nsp + i] = half_im0 * (ux * tyr + uy * txr) - a0 * ux * uy * scr;
            fi[2u * nsp + i] = half_im0 * (ux * tyi + uy * txi) - a0 * ux * uy * sci;
        }
    });
    for (uint32_t c = 0u; c < 3u; c++) {
        mvs_c2r_2d(st, use_vdsp, fr + (size_t)c * nsp, fi + (size_t)c * nsp,
                   out + (size_t)c * nv, ny, nx);
    }
}

static bm_status base_hom_run_cpu(BmMatVsState *st, int use_vdsp)
{
    const bm_mat_homog_desc *d = &st->d_hom;
    const size_t nv = (size_t)d->ny * d->nx;
    const float *lam = st->b_in0, *mu = st->b_in1;
    float *eps = st->b_out0;
    float *s_vec = st->w2, *z_vec = st->w3, *p_vec = st->w4, *q_vec = st->w5;
    const float e0 = d->macro_strain[0], e1 = d->macro_strain[1],
                e2 = d->macro_strain[2];

    // Init eps = E_bar, s = C(x) : E_bar
    dispatch_apply(MVS_PARTS, st->q_gcd, ^(size_t tp) {
        const size_t i0 = (nv * tp) / MVS_PARTS;
        const size_t i1 = (nv * (tp + 1u)) / MVS_PARTS;
        for (size_t i = i0; i < i1; i++) {
            eps[i] = e0; eps[nv + i] = e1; eps[2u * nv + i] = e2;
            const float lt = lam[i] * (e0 + e1);
            const float tm = 2.0f * mu[i];
            s_vec[i] = lt + tm * e0;
            s_vec[nv + i] = lt + tm * e1;
            s_vec[2u * nv + i] = tm * e2;
        }
    });
    // z = -Gamma0 * s, p = z, rho = -<s, z>
    base_hom_apply_gamma(st, use_vdsp, s_vec, z_vec);
    double rho_parts[MVS_PARTS];
    double *rho_p = rho_parts;
    dispatch_apply(MVS_PARTS, st->q_gcd, ^(size_t tp) {
        const size_t i0 = (nv * tp) / MVS_PARTS;
        const size_t i1 = (nv * (tp + 1u)) / MVS_PARTS;
        double acc = 0.0;
        for (size_t i = i0; i < i1; i++) {
            const float z0 = -z_vec[i], z1 = -z_vec[nv + i], z2 = -z_vec[2u * nv + i];
            z_vec[i] = z0; z_vec[nv + i] = z1; z_vec[2u * nv + i] = z2;
            p_vec[i] = z0; p_vec[nv + i] = z1; p_vec[2u * nv + i] = z2;
            acc -= (double)s_vec[i] * z0 + (double)s_vec[nv + i] * z1 +
                   2.0 * (double)s_vec[2u * nv + i] * z2;
        }
        rho_p[tp] = acc;
    });
    double rho = 0.0;
    for (uint32_t tp = 0u; tp < MVS_PARTS; tp++) rho += rho_parts[tp];

    for (uint32_t it = 0u; it < d->n_iters; it++) {
        if (!(rho > 1e-30)) break;
        double del_parts[MVS_PARTS];
        double *del_p = del_parts;
        dispatch_apply(MVS_PARTS, st->q_gcd, ^(size_t tp) {
            const size_t i0 = (nv * tp) / MVS_PARTS;
            const size_t i1 = (nv * (tp + 1u)) / MVS_PARTS;
            double acc = 0.0;
            for (size_t i = i0; i < i1; i++) {
                const float p0 = p_vec[i], p1 = p_vec[nv + i], p2 = p_vec[2u * nv + i];
                const float lt = lam[i] * (p0 + p1);
                const float tm = 2.0f * mu[i];
                const float q0 = lt + tm * p0;
                const float q1 = lt + tm * p1;
                const float q2 = tm * p2;
                q_vec[i] = q0; q_vec[nv + i] = q1; q_vec[2u * nv + i] = q2;
                acc += (double)p0 * q0 + (double)p1 * q1 + 2.0 * (double)p2 * q2;
            }
            del_p[tp] = acc;
        });
        double delta = 0.0;
        for (uint32_t tp = 0u; tp < MVS_PARTS; tp++) delta += del_parts[tp];
        if (!(delta > 1e-30)) break;
        const float alpha = (float)(rho / delta);

        dispatch_apply(MVS_PARTS, st->q_gcd, ^(size_t tp) {
            const size_t i0 = (nv * tp) / MVS_PARTS;
            const size_t i1 = (nv * (tp + 1u)) / MVS_PARTS;
            for (size_t i = i0; i < i1; i++) {
                eps[i] += alpha * p_vec[i];
                eps[nv + i] += alpha * p_vec[nv + i];
                eps[2u * nv + i] += alpha * p_vec[2u * nv + i];
                s_vec[i] += alpha * q_vec[i];
                s_vec[nv + i] += alpha * q_vec[nv + i];
                s_vec[2u * nv + i] += alpha * q_vec[2u * nv + i];
            }
        });
        base_hom_apply_gamma(st, use_vdsp, s_vec, z_vec);
        double rn_parts[MVS_PARTS];
        double *rn_p = rn_parts;
        dispatch_apply(MVS_PARTS, st->q_gcd, ^(size_t tp) {
            const size_t i0 = (nv * tp) / MVS_PARTS;
            const size_t i1 = (nv * (tp + 1u)) / MVS_PARTS;
            double acc = 0.0;
            for (size_t i = i0; i < i1; i++) {
                const float z0 = -z_vec[i], z1 = -z_vec[nv + i], z2 = -z_vec[2u * nv + i];
                z_vec[i] = z0; z_vec[nv + i] = z1; z_vec[2u * nv + i] = z2;
                acc -= (double)s_vec[i] * z0 + (double)s_vec[nv + i] * z1 +
                       2.0 * (double)s_vec[2u * nv + i] * z2;
            }
            rn_p[tp] = acc;
        });
        double rho_new = 0.0;
        for (uint32_t tp = 0u; tp < MVS_PARTS; tp++) rho_new += rn_parts[tp];
        const float beta = (rho > 1e-30) ? (float)(rho_new / rho) : 0.0f;
        rho = rho_new;
        dispatch_apply(MVS_PARTS, st->q_gcd, ^(size_t tp) {
            const size_t i0 = (nv * tp) / MVS_PARTS;
            const size_t i1 = (nv * (tp + 1u)) / MVS_PARTS;
            for (size_t i = i0; i < i1; i++) {
                p_vec[i] = z_vec[i] + beta * p_vec[i];
                p_vec[nv + i] = z_vec[nv + i] + beta * p_vec[nv + i];
                p_vec[2u * nv + i] = z_vec[2u * nv + i] + beta * p_vec[2u * nv + i];
            }
        });
    }

    // Macro stress = mean(s)
    double ms_p[MVS_PARTS][3];
    double (*ms_ptr)[3] = ms_p;
    dispatch_apply(MVS_PARTS, st->q_gcd, ^(size_t tp) {
        const size_t i0 = (nv * tp) / MVS_PARTS;
        const size_t i1 = (nv * (tp + 1u)) / MVS_PARTS;
        double s0 = 0.0, s1 = 0.0, s2 = 0.0;
        for (size_t i = i0; i < i1; i++) {
            s0 += s_vec[i]; s1 += s_vec[nv + i]; s2 += s_vec[2u * nv + i];
        }
        ms_ptr[tp][0] = s0; ms_ptr[tp][1] = s1; ms_ptr[tp][2] = s2;
    });
    double m0 = 0.0, m1 = 0.0, m2 = 0.0;
    for (uint32_t tp = 0u; tp < MVS_PARTS; tp++) {
        m0 += ms_p[tp][0]; m1 += ms_p[tp][1]; m2 += ms_p[tp][2];
    }
    st->b_out1[0] = (float)(m0 / (double)nv);
    st->b_out1[1] = (float)(m1 / (double)nv);
    st->b_out1[2] = (float)(m2 / (double)nv);
    st->b_out1[3] = 0.0f;
    st->b_out1[4] = 0.0f;
    st->b_out1[5] = 0.0f;
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Case 4 Baseline: Batched FCC Crystal Plasticity (vForce + GCD10 & GCD10)
// ---------------------------------------------------------------------------

static void mvs_fcc_slip(float p[12][6], float q[12][3])
{
    static const float fm[12][3] = {
        {1,1,1},{1,1,1},{1,1,1},{-1,1,1},{-1,1,1},{-1,1,1},
        {1,-1,1},{1,-1,1},{1,-1,1},{1,1,-1},{1,1,-1},{1,1,-1}};
    static const float fs[12][3] = {
        {0,1,-1},{-1,0,1},{1,-1,0},{0,1,-1},{1,0,1},{-1,-1,0},
        {0,1,1},{-1,0,1},{1,1,0},{0,1,1},{1,0,1},{1,-1,0}};
    const float inv_s6 = (float)(1.0 / sqrt(6.0));
    for (int a = 0; a < 12; a++) {
        const float s0 = fs[a][0], s1 = fs[a][1], s2 = fs[a][2];
        const float m0 = fm[a][0], m1 = fm[a][1], m2 = fm[a][2];
        p[a][0] = s0 * m0 * inv_s6;
        p[a][1] = s1 * m1 * inv_s6;
        p[a][2] = s2 * m2 * inv_s6;
        p[a][3] = 0.5f * (s1 * m2 + s2 * m1) * inv_s6;
        p[a][4] = 0.5f * (s0 * m2 + s2 * m0) * inv_s6;
        p[a][5] = 0.5f * (s0 * m1 + s1 * m0) * inv_s6;
        q[a][0] = 0.5f * (s2 * m1 - s1 * m2) * inv_s6;
        q[a][1] = 0.5f * (s0 * m2 - s2 * m0) * inv_s6;
        q[a][2] = 0.5f * (s1 * m0 - s0 * m1) * inv_s6;
    }
}

static bm_status base_cp_run_cpu(BmMatVsState *st, int use_vforce)
{
    const bm_mat_cp_desc *d = &st->d_cp;
    const uint32_t B = d->n_grains, S = d->n_steps;
    float ptab[12][6], qtab[12][3];
    mvs_fcc_slip(ptab, qtab);
    const float mu = d->young_e / (2.0f * (1.0f + d->poisson_nu));
    const float two_mu = 2.0f * mu;
    const float lam = d->young_e * d->poisson_nu /
                      ((1.0f + d->poisson_nu) * (1.0f - 2.0f * d->poisson_nu));
    const float inv_m = 1.0f / d->rate_sens_m;
    const float g0_dt = d->gamma0_dot * d->dt;
    const float g_min = fmaxf(1e-7f * d->g_sat, 1e-30f);
    const float dt = d->dt, inv_dt = 1.0f / dt;
    const float h0 = d->h0, g_sat = d->g_sat, va = d->voce_a;
    const float lat_q = d->latent_q, one_mq = 1.0f - lat_q;
    const float max_s = d->max_slip_inc;
    const uint32_t parts = B < MVS_PARTS ? B : MVS_PARTS;

    const float (*ptab_p)[6] = ptab;
    const float (*qtab_p)[3] = qtab;
    dispatch_apply(parts, st->q_gcd, ^(size_t tp) {
        const uint32_t b0 = (uint32_t)((uint64_t)tp * B / parts);
        const uint32_t b1 = (uint32_t)((uint64_t)(tp + 1u) * B / parts);
        float p_loc[12][6], q_loc[12][3];
        memcpy(p_loc, ptab_p, sizeof p_loc);
        memcpy(q_loc, qtab_p, sizeof q_loc);
        float vf_in[24], vf_out[24];
        const int n12 = 12;
        for (uint32_t b = b0; b < b1; b++) {
            float R[9], g[12], sc[6] = {0}, dpc[6] = {0};
            memcpy(R, st->b_in0 + (size_t)b * 9u, sizeof R);
            memcpy(g, st->b_in1 + (size_t)b * 12u, sizeof g);
            const float *L = st->b_in2 + (size_t)b * 9u;
            for (uint32_t step = 0u; step < S; step++) {
                float LR[9], Lc[9];
                for (int i = 0; i < 3; i++)
                    for (int j = 0; j < 3; j++)
                        LR[i*3+j] = L[i*3]*R[j] + L[i*3+1]*R[3+j] + L[i*3+2]*R[6+j];
                for (int i = 0; i < 3; i++)
                    for (int j = 0; j < 3; j++)
                        Lc[i*3+j] = R[i]*LR[j] + R[3+i]*LR[3+j] + R[6+i]*LR[6+j];
                const float Dc[6] = {Lc[0], Lc[4], Lc[8],
                                     0.5f * (Lc[5] + Lc[7]),
                                     0.5f * (Lc[2] + Lc[6]),
                                     0.5f * (Lc[1] + Lc[3])};
                const float Wc[3] = {0.5f * (Lc[7] - Lc[5]),
                                     0.5f * (Lc[2] - Lc[6]),
                                     0.5f * (Lc[3] - Lc[1])};
                const float ltr = lam * dt * (Dc[0] + Dc[1] + Dc[2]);
                float stv[6];
                for (int i = 0; i < 6; i++)
                    stv[i] = sc[i] + two_mu * dt * Dc[i] + (i < 3 ? ltr : 0.0f);
                float dp0[6] = {0}, wp[3] = {0}, hdg[12], shdg = 0.0f;
                float taus[12], diffs[12];
                if (use_vforce) {
                    for (int a = 0; a < 12; a++) {
                        const float tau =
                            stv[0]*p_loc[a][0] + stv[1]*p_loc[a][1] + stv[2]*p_loc[a][2] +
                            2.0f*(stv[3]*p_loc[a][3] + stv[4]*p_loc[a][4] + stv[5]*p_loc[a][5]);
                        taus[a] = tau;
                        const float r = fabsf(tau) / g[a];
                        vf_in[a] = r > 1e-37f ? r : 1.0f;
                        const float df = 1.0f - g[a] / g_sat;
                        diffs[a] = df;
                        const float ad = fabsf(df);
                        vf_in[12 + a] = ad > 1e-37f ? ad : 1.0f;
                    }
                    const int n24 = 24;
                    vvlogf(vf_out, vf_in, &n24);
                    for (int a = 0; a < 12; a++) {
                        float ex = inv_m * vf_out[a];
                        vf_in[a] = fminf(fmaxf(ex, -80.0f), 80.0f);
                        float px = va * vf_out[12 + a];
                        vf_in[12 + a] = fminf(fmaxf(px, -80.0f), 80.0f);
                    }
                    vvexpf(vf_out, vf_in, &n24);
                    for (int a = 0; a < 12; a++) {
                        const float tau = taus[a];
                        const float dga = fabsf(tau) > 0.0f ? fminf(g0_dt * vf_out[a], max_s) : 0.0f;
                        const float dg = tau < 0.0f ? -dga : dga;
                        for (int i = 0; i < 6; i++) dp0[i] += dg * p_loc[a][i];
                        for (int i = 0; i < 3; i++) wp[i] += dg * q_loc[a][i];
                        float ha = (va == 0.0f) ? h0 : (fabsf(diffs[a]) > 0.0f ? h0 * vf_out[12 + a] : 0.0f);
                        if (diffs[a] < 0.0f) ha = -ha;
                        hdg[a] = ha * dga;
                        shdg += hdg[a];
                    }
                    (void)n12;
                } else {
                    for (int a = 0; a < 12; a++) {
                        const float tau =
                            stv[0]*p_loc[a][0] + stv[1]*p_loc[a][1] + stv[2]*p_loc[a][2] +
                            2.0f*(stv[3]*p_loc[a][3] + stv[4]*p_loc[a][4] + stv[5]*p_loc[a][5]);
                        const float rat = fabsf(tau) / g[a];
                        const float dga = rat > 0.0f ? fminf(g0_dt * powf(rat, inv_m), max_s) : 0.0f;
                        const float dg = tau < 0.0f ? -dga : dga;
                        for (int i = 0; i < 6; i++) dp0[i] += dg * p_loc[a][i];
                        for (int i = 0; i < 3; i++) wp[i] += dg * q_loc[a][i];
                        const float df = 1.0f - g[a] / g_sat;
                        float ha = (va == 0.0f) ? h0 : (fabsf(df) > 0.0f ? h0 * powf(fabsf(df), va) : 0.0f);
                        if (df < 0.0f) ha = -ha;
                        hdg[a] = ha * dga;
                        shdg += hdg[a];
                    }
                }
                for (int i = 0; i < 6; i++) sc[i] = stv[i] - two_mu * dp0[i];
                for (int a = 0; a < 12; a++) {
                    g[a] = fmaxf(g[a] + lat_q * shdg + one_mq * hdg[a], g_min);
                }
                const float w[3] = {dt * Wc[0] - wp[0], dt * Wc[1] - wp[1],
                                    dt * Wc[2] - wp[2]};
                const float th = sqrtf(w[0]*w[0] + w[1]*w[1] + w[2]*w[2]);
                const float cA = th < 1e-4f ? (1.0f - th*th / 6.0f) : (sinf(th) / th);
                const float cB = th < 1e-4f ? (0.5f - th*th / 24.0f) : ((1.0f - cosf(th)) / (th * th));
                const float dR[9] = {
                    1.0f - cB*(w[1]*w[1] + w[2]*w[2]), cB*w[0]*w[1] - cA*w[2], cB*w[0]*w[2] + cA*w[1],
                    cB*w[0]*w[1] + cA*w[2], 1.0f - cB*(w[0]*w[0] + w[2]*w[2]), cB*w[1]*w[2] - cA*w[0],
                    cB*w[0]*w[2] - cA*w[1], cB*w[1]*w[2] + cA*w[0], 1.0f - cB*(w[0]*w[0] + w[1]*w[1])};
                float Rn[9];
                for (int i = 0; i < 3; i++)
                    for (int j = 0; j < 3; j++)
                        Rn[i*3+j] = R[i*3]*dR[j] + R[i*3+1]*dR[3+j] + R[i*3+2]*dR[6+j];
                memcpy(R, Rn, sizeof R);
                if (step + 1u == S) {
                    for (int i = 0; i < 6; i++) dpc[i] = dp0[i] * inv_dt;
                }
            }
            float M[9];
            for (int i = 0; i < 3; i++) {
                M[i*3+0] = R[i*3]*sc[0] + R[i*3+1]*sc[5] + R[i*3+2]*sc[4];
                M[i*3+1] = R[i*3]*sc[5] + R[i*3+1]*sc[1] + R[i*3+2]*sc[3];
                M[i*3+2] = R[i*3]*sc[4] + R[i*3+1]*sc[3] + R[i*3+2]*sc[2];
            }
            float *so = st->b_out2 + (size_t)b * 6u;
            so[0] = M[0]*R[0] + M[1]*R[1] + M[2]*R[2];
            so[1] = M[3]*R[3] + M[4]*R[4] + M[5]*R[5];
            so[2] = M[6]*R[6] + M[7]*R[7] + M[8]*R[8];
            so[3] = M[3]*R[6] + M[4]*R[7] + M[5]*R[8];
            so[4] = M[0]*R[6] + M[1]*R[7] + M[2]*R[8];
            so[5] = M[0]*R[3] + M[1]*R[4] + M[2]*R[5];
            for (int i = 0; i < 3; i++) {
                M[i*3+0] = R[i*3]*dpc[0] + R[i*3+1]*dpc[5] + R[i*3+2]*dpc[4];
                M[i*3+1] = R[i*3]*dpc[5] + R[i*3+1]*dpc[1] + R[i*3+2]*dpc[3];
                M[i*3+2] = R[i*3]*dpc[4] + R[i*3+1]*dpc[3] + R[i*3+2]*dpc[2];
            }
            float *dpo = st->b_out3 + (size_t)b * 6u;
            dpo[0] = M[0]*R[0] + M[1]*R[1] + M[2]*R[2];
            dpo[1] = M[3]*R[3] + M[4]*R[4] + M[5]*R[5];
            dpo[2] = M[6]*R[6] + M[7]*R[7] + M[8]*R[8];
            dpo[3] = M[3]*R[6] + M[4]*R[7] + M[5]*R[8];
            dpo[4] = M[0]*R[6] + M[1]*R[7] + M[2]*R[8];
            dpo[5] = M[0]*R[3] + M[1]*R[4] + M[2]*R[5];
            memcpy(st->b_out0 + (size_t)b * 9u, R, sizeof R);
            memcpy(st->b_out1 + (size_t)b * 12u, g, sizeof g);
        }
    });
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Case 5 Baseline: Zero-Malloc 10-Core GCD Periodic 3D Cell-List EAM
// ---------------------------------------------------------------------------

static void mvs_build_hermite(const float *y, uint32_t K, int zero_end,
                              float *coeffs)
{
    for (uint32_t k = 0u; k + 1u < K; k++) {
        const float m0 = (k == 0u) ? (-1.5f*y[0] + 2.0f*y[1] - 0.5f*y[2])
                                   : (0.5f * (y[k + 1u] - y[k - 1u]));
        const float m1 = (k + 1u == K - 1u)
                             ? (zero_end ? 0.0f : (1.5f*y[K-1] - 2.0f*y[K-2] + 0.5f*y[K-3]))
                             : (0.5f * (y[k + 2u] - y[k]));
        const float dy = y[k + 1u] - y[k];
        coeffs[k * 4u + 0u] = y[k];
        coeffs[k * 4u + 1u] = m0;
        coeffs[k * 4u + 2u] = 3.0f * dy - 2.0f * m0 - m1;
        coeffs[k * 4u + 3u] = -2.0f * dy + m0 + m1;
    }
}

static inline void mvs_eval_hermite(const float *c, uint32_t K, float inv_h,
                                    float xmax, int clamp_lin, float x,
                                    float *val, float *der)
{
    if (x <= 0.0f) {
        *val = c[0];
        if (der) *der = c[1] * inv_h;
        return;
    }
    const float u = x * inv_h;
    if (u >= (float)(K - 1u)) {
        if (clamp_lin) {
            const uint32_t k = K - 2u;
            const float *p = c + k * 4u;
            const float ve = p[0] + p[1] + p[2] + p[3];
            const float de = (p[1] + 2.0f * p[2] + 3.0f * p[3]) * inv_h;
            *val = ve + de * (x - xmax);
            if (der) *der = de;
        } else {
            *val = 0.0f;
            if (der) *der = 0.0f;
        }
        return;
    }
    uint32_t k = (uint32_t)u;
    if (k + 1u >= K) k = K - 2u;
    const float t = u - (float)k;
    const float *p = c + k * 4u;
    *val = p[0] + t * (p[1] + t * (p[2] + t * p[3]));
    if (der) *der = (p[1] + t * (2.0f * p[2] + 3.0f * p[3] * t)) * inv_h;
}

static bm_status base_eam_run_gcd(BmMatVsState *st)
{
    const bm_mat_eam_desc *d = &st->d_eam;
    const uint32_t N = d->n_atoms;
    const float Lx = d->box_x, Ly = d->box_y, Lz = d->box_z;
    const float inv_Lx = 1.0f / Lx, inv_Ly = 1.0f / Ly, inv_Lz = 1.0f / Lz;
    const float rc = d->r_cut, rc2 = rc * rc;
    uint32_t nx = (uint32_t)(Lx / rc); if (nx < 3u) nx = 3u; if (nx > 64u) nx = 64u;
    uint32_t ny = (uint32_t)(Ly / rc); if (ny < 3u) ny = 3u; if (ny > 64u) ny = 64u;
    uint32_t nz = (uint32_t)(Lz / rc); if (nz < 3u) nz = 3u; if (nz > 64u) nz = 64u;
    const uint32_t ncells = nx * ny * nz;

    float *phi_c = st->w0, *rho_c = st->w1, *emb_c = st->w2;
    mvs_build_hermite(st->b_in1, d->n_r, 1, phi_c);
    mvs_build_hermite(st->b_in2, d->n_r, 1, rho_c);
    mvs_build_hermite(st->b_in3, d->n_rho, 0, emb_c);

    float *wx = st->w3, *wy = st->w4, *wz = st->w5;
    float *spx = st->w6, *spy = st->w7, *spz = st->w8;
    float *fp_s = st->w9, *Fi_s = st->w10;
    uint32_t *cell_id = st->wu0, *c_start = st->wu1, *c_cnt = st->wu2, *ord = st->wu3;

    memset(c_cnt, 0, (size_t)ncells * sizeof(uint32_t));
    for (uint32_t i = 0u; i < N; i++) {
        float x = st->b_in0[i * 3u + 0u]; x -= Lx * floorf(x * inv_Lx); if (x >= Lx) x = 0.0f;
        float y = st->b_in0[i * 3u + 1u]; y -= Ly * floorf(y * inv_Ly); if (y >= Ly) y = 0.0f;
        float z = st->b_in0[i * 3u + 2u]; z -= Lz * floorf(z * inv_Lz); if (z >= Lz) z = 0.0f;
        wx[i] = x; wy[i] = y; wz[i] = z;
        uint32_t cx = (uint32_t)(x * (float)nx * inv_Lx); if (cx >= nx) cx = nx - 1u;
        uint32_t cy = (uint32_t)(y * (float)ny * inv_Ly); if (cy >= ny) cy = ny - 1u;
        uint32_t cz = (uint32_t)(z * (float)nz * inv_Lz); if (cz >= nz) cz = nz - 1u;
        const uint32_t cid = (cz * ny + cy) * nx + cx;
        cell_id[i] = cid;
        c_cnt[cid]++;
    }
    uint32_t run = 0u;
    for (uint32_t c = 0u; c < ncells; c++) {
        c_start[c] = run;
        run += c_cnt[c];
        c_cnt[c] = c_start[c];
    }
    c_start[ncells] = run;
    for (uint32_t i = 0u; i < N; i++) {
        const uint32_t s = c_cnt[cell_id[i]]++;
        ord[s] = i;
        spx[s] = wx[i]; spy[s] = wy[i]; spz[s] = wz[i];
    }

    const float inv_hr = (float)(d->n_r - 1u) / rc;
    const float inv_hrho = (float)(d->n_rho - 1u) / d->rho_max;
    const uint32_t parts = N < MVS_PARTS ? N : MVS_PARTS;

    // Pass 1: electron density rho_i and F(rho_i), F'(rho_i)
    dispatch_apply(parts, st->q_gcd, ^(size_t tp) {
        const uint32_t s0 = (uint32_t)((uint64_t)tp * N / parts);
        const uint32_t s1 = (uint32_t)((uint64_t)(tp + 1u) * N / parts);
        for (uint32_t s = s0; s < s1; s++) {
            const float xi = spx[s], yi = spy[s], zi = spz[s];
            const uint32_t cid = cell_id[ord[s]];
            const uint32_t cx = cid % nx, cy = (cid / nx) % ny, cz = cid / (nx * ny);
            float rh = 0.0f;
            for (int dz = -1; dz <= 1; dz++) {
                const uint32_t nz_i = (uint32_t)(((int)cz + dz + (int)nz) % (int)nz);
                for (int dy = -1; dy <= 1; dy++) {
                    const uint32_t ny_i = (uint32_t)(((int)cy + dy + (int)ny) % (int)ny);
                    for (int dx_c = -1; dx_c <= 1; dx_c++) {
                        const uint32_t nx_i = (uint32_t)(((int)cx + dx_c + (int)nx) % (int)nx);
                        const uint32_t nc_id = (nz_i * ny + ny_i) * nx + nx_i;
                        const uint32_t j0 = c_start[nc_id], j1 = c_start[nc_id + 1u];
                        for (uint32_t j = j0; j < j1; j++) {
                            if (j == s) continue;
                            float dx = xi - spx[j]; dx -= Lx * rintf(dx * inv_Lx);
                            float dy_v = yi - spy[j]; dy_v -= Ly * rintf(dy_v * inv_Ly);
                            float dz_v = zi - spz[j]; dz_v -= Lz * rintf(dz_v * inv_Lz);
                            const float r2 = dx * dx + dy_v * dy_v + dz_v * dz_v;
                            if (r2 > 0.0f && r2 < rc2) {
                                float rv = 0.0f;
                                mvs_eval_hermite(rho_c, d->n_r, inv_hr, rc, 0,
                                                 sqrtf(r2), &rv, NULL);
                                rh += rv;
                            }
                        }
                    }
                }
            }
            float fv = 0.0f, dfv = 0.0f;
            mvs_eval_hermite(emb_c, d->n_rho, inv_hrho, d->rho_max, 1, rh, &fv, &dfv);
            Fi_s[s] = fv;
            fp_s[s] = dfv;
        }
    });

    // Pass 2: forces, energies, and virial tensor
    double v_parts[MVS_PARTS][6];
    double (*v_ptr)[6] = v_parts;
    dispatch_apply(parts, st->q_gcd, ^(size_t tp) {
        const uint32_t s0 = (uint32_t)((uint64_t)tp * N / parts);
        const uint32_t s1 = (uint32_t)((uint64_t)(tp + 1u) * N / parts);
        double vl[6] = {0};
        for (uint32_t s = s0; s < s1; s++) {
            const uint32_t orig = ord[s];
            const float xi = spx[s], yi = spy[s], zi = spz[s], fpi = fp_s[s];
            const uint32_t cid = cell_id[orig];
            const uint32_t cx = cid % nx, cy = (cid / nx) % ny, cz = cid / (nx * ny);
            float fx = 0.0f, fy = 0.0f, fz = 0.0f, ep = 0.0f;
            for (int dz = -1; dz <= 1; dz++) {
                const uint32_t nz_i = (uint32_t)(((int)cz + dz + (int)nz) % (int)nz);
                for (int dy = -1; dy <= 1; dy++) {
                    const uint32_t ny_i = (uint32_t)(((int)cy + dy + (int)ny) % (int)ny);
                    for (int dx_c = -1; dx_c <= 1; dx_c++) {
                        const uint32_t nx_i = (uint32_t)(((int)cx + dx_c + (int)nx) % (int)nx);
                        const uint32_t nc_id = (nz_i * ny + ny_i) * nx + nx_i;
                        const uint32_t j0 = c_start[nc_id], j1 = c_start[nc_id + 1u];
                        for (uint32_t j = j0; j < j1; j++) {
                            if (j == s) continue;
                            float dx = xi - spx[j]; dx -= Lx * rintf(dx * inv_Lx);
                            float dy_v = yi - spy[j]; dy_v -= Ly * rintf(dy_v * inv_Ly);
                            float dz_v = zi - spz[j]; dz_v -= Lz * rintf(dz_v * inv_Lz);
                            const float r2 = dx * dx + dy_v * dy_v + dz_v * dz_v;
                            if (r2 > 0.0f && r2 < rc2) {
                                const float r = sqrtf(r2);
                                float pv = 0.0f, dp = 0.0f, rv = 0.0f, dr = 0.0f;
                                mvs_eval_hermite(phi_c, d->n_r, inv_hr, rc, 0, r, &pv, &dp);
                                mvs_eval_hermite(rho_c, d->n_r, inv_hr, rc, 0, r, &rv, &dr);
                                const float gij = -(dp + (fpi + fp_s[j]) * dr) / r;
                                const float lfx = gij * dx, lfy = gij * dy_v, lfz = gij * dz_v;
                                fx += lfx; fy += lfy; fz += lfz;
                                ep += pv;
                                vl[0] += 0.5 * (double)dx * lfx;
                                vl[1] += 0.5 * (double)dy_v * lfy;
                                vl[2] += 0.5 * (double)dz_v * lfz;
                                vl[3] += 0.5 * (double)dx * lfy;
                                vl[4] += 0.5 * (double)dx * lfz;
                                vl[5] += 0.5 * (double)dy_v * lfz;
                            }
                        }
                    }
                }
            }
            st->b_out0[orig * 3u + 0u] = fx;
            st->b_out0[orig * 3u + 1u] = fy;
            st->b_out0[orig * 3u + 2u] = fz;
            st->b_out1[orig] = Fi_s[s] + 0.5f * ep;
        }
        for (int m = 0; m < 6; m++) v_ptr[tp][m] = vl[m];
    });
    for (int m = 0; m < 6; m++) {
        double s = 0.0;
        for (uint32_t tp = 0u; tp < parts; tp++) s += v_parts[tp][m];
        st->b_out2[m] = (float)s;
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Case 6 Baseline: Debye Scattering Powder XRD (Accelerate blas+vf & GCD10)
// ---------------------------------------------------------------------------

static bm_status base_xrd_run_cpu(BmMatVsState *st, int use_blas_vf)
{
    const bm_mat_xrd_desc *d = &st->d_xrd;
    const uint32_t N = d->n_atoms, S = d->n_species, Q = d->n_q;
    const uint32_t nb = d->n_bins;
    const uint32_t n_pairs = (S * (S + 1u)) >> 1u;
    const size_t hlen = (size_t)n_pairs * (nb + 1u);
    const float r_max = d->r_max;
    const float dr = r_max / (float)nb;
    const float inv_dr = (float)nb / r_max;
    const float *pos = st->b_in0;
    const uint32_t *sp = st->b_u0;
    const float *ff = st->b_in1;
    const float *qv = st->b_in2;
    const uint32_t parts = MVS_PARTS;

    // Zero per-thread histograms (st->w0 holds parts * hlen floats)
    memset(st->w0, 0, (size_t)parts * hlen * sizeof(float));

    // Equal-pair row split across 10 cores
    const uint64_t total_pairs = ((uint64_t)N * (N - 1u)) / 2ull;
    uint32_t rows[MVS_PARTS + 1u];
    rows[0] = 0u;
    for (uint32_t p = 1u; p < parts; p++) {
        const double rem = (double)total_pairs * (1.0 - (double)p / (double)parts);
        double r_f = (double)N - 0.5 - sqrt(fmax(0.25 + 2.0 * rem, 0.0));
        uint32_t r = r_f <= 0.0 ? 0u : (r_f >= (double)N ? N : (uint32_t)r_f);
        if (r < rows[p - 1u]) r = rows[p - 1u];
        rows[p] = r;
    }
    rows[parts] = N;
    const uint32_t *rows_p = rows;

    dispatch_apply(parts, st->q_gcd, ^(size_t tp) {
        const uint32_t i0 = rows_p[tp], i1 = rows_p[tp + 1u];
        float *hl = st->w0 + tp * hlen;
        if (use_blas_vf) {
            float *d2_buf = st->w3 + tp * N;
            float *r_buf = st->w4 + tp * N;
            for (uint32_t i = i0; i < i1; i++) {
                const uint32_t cnt = N - 1u - i;
                if (cnt == 0u) continue;
                const float xi = pos[i * 3u + 0u], yi = pos[i * 3u + 1u], zi = pos[i * 3u + 2u];
                const uint32_t si = sp[i];
                for (uint32_t j = i + 1u; j < N; j++) {
                    const float dx = xi - pos[j * 3u + 0u];
                    const float dy = yi - pos[j * 3u + 1u];
                    const float dz = zi - pos[j * 3u + 2u];
                    d2_buf[j - (i + 1u)] = dx * dx + dy * dy + dz * dz;
                }
                const int icnt = (int)cnt;
                vvsqrtf(r_buf, d2_buf, &icnt);
                for (uint32_t k = 0u; k < cnt; k++) {
                    const float r = r_buf[k];
                    if (r >= r_max) continue;
                    const uint32_t sj = sp[i + 1u + k];
                    const uint32_t pidx = si + sj; // exact for S == 2
                    const float u = r * inv_dr;
                    uint32_t b = (uint32_t)u;
                    if (b >= nb) b = nb - 1u;
                    const float frac = u - (float)b;
                    float *hp = hl + (size_t)pidx * (nb + 1u);
                    hp[b] += 1.0f - frac;
                    hp[b + 1u] += frac;
                }
            }
        } else {
            for (uint32_t i = i0; i < i1; i++) {
                const float xi = pos[i * 3u + 0u], yi = pos[i * 3u + 1u], zi = pos[i * 3u + 2u];
                const uint32_t si = sp[i];
                for (uint32_t j = i + 1u; j < N; j++) {
                    const float dx = xi - pos[j * 3u + 0u];
                    const float dy = yi - pos[j * 3u + 1u];
                    const float dz = zi - pos[j * 3u + 2u];
                    const float r = sqrtf(dx * dx + dy * dy + dz * dz);
                    if (r >= r_max) continue;
                    const uint32_t sj = sp[j];
                    const uint32_t pidx = si + sj;
                    const float u = r * inv_dr;
                    uint32_t b = (uint32_t)u;
                    if (b >= nb) b = nb - 1u;
                    const float frac = u - (float)b;
                    float *hp = hl + (size_t)pidx * (nb + 1u);
                    hp[b] += 1.0f - frac;
                    hp[b + 1u] += frac;
                }
            }
        }
    });

    // Reduce thread histograms into st->w1[n_pairs, nb+1]
    float *hsum = st->w1;
    for (size_t k = 0u; k < hlen; k++) {
        float acc = 0.0f;
        for (uint32_t tp = 0u; tp < parts; tp++) acc += st->w0[tp * hlen + k];
        hsum[k] = acc;
    }

    // Species counts for self-scattering term
    uint32_t scnt[2] = {0u, 0u};
    for (uint32_t i = 0u; i < N; i++) scnt[sp[i]]++;
    const float sc0 = (float)scnt[0], sc1 = (float)scnt[1];

    if (use_blas_vf) {
        // st->w2 holds precomputed sinc matrix [nb+1, Q]; cblas_sgemm computes [3, Q] = [3, nb+1] @ [nb+1, Q]
        float *pq = st->w5;
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                    (int)n_pairs, (int)Q, (int)(nb + 1u),
                    2.0f, hsum, (int)(nb + 1u),
                    st->w2, (int)Q, 0.0f, pq, (int)Q);
        for (uint32_t k = 0u; k < Q; k++) {
            const float f0 = ff[k], f1 = ff[Q + k];
            st->b_out0[k] = sc0 * f0 * f0 + sc1 * f1 * f1 +
                            f0 * f0 * pq[k] + f0 * f1 * pq[Q + k] + f1 * f1 * pq[2u * Q + k];
        }
    } else {
        dispatch_apply(parts, st->q_gcd, ^(size_t tp) {
            const uint32_t k0 = (uint32_t)((uint64_t)tp * Q / parts);
            const uint32_t k1 = (uint32_t)((uint64_t)(tp + 1u) * Q / parts);
            for (uint32_t k = k0; k < k1; k++) {
                const float q = qv[k], f0 = ff[k], f1 = ff[Q + k];
                const float w_p[3] = {f0 * f0, f0 * f1, f1 * f1};
                float acc = sc0 * f0 * f0 + sc1 * f1 * f1;
                for (uint32_t b = 0u; b <= nb; b++) {
                    const float qr = q * (float)b * dr;
                    const float sc = fabsf(qr) < 1e-4f ? (1.0f - qr * qr * (1.0f / 6.0f)) : (sinf(qr) / qr);
                    const float hb = w_p[0] * hsum[b] + w_p[1] * hsum[(nb + 1u) + b] +
                                     w_p[2] * hsum[2u * (nb + 1u) + b];
                    acc += 2.0f * hb * sc;
                }
                st->b_out0[k] = acc;
            }
        });
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Apple MPSGraph Builders (Cases 1, 2, 3, and 6; ex1/ex0/l1/l0 + .ev)
// ---------------------------------------------------------------------------

static void build_ch_mpsgraphs(BmMatVsState *st)
{
    const uint32_t ny = st->d_ch.ny, nx = st->d_ch.nx, nxh = (nx >> 1u) + 1u;
    const size_t nsp = (size_t)ny * nxh;
    NSArray<NSNumber *> *sh_r = @[@(ny), @(nx)];
    NSArray<NSNumber *> *sh_c = @[@(ny), @(nxh)];
    NSData *d_mc = [NSData dataWithBytes:st->w10 length:nsp * sizeof(float)];
    NSData *d_mf = [NSData dataWithBytes:st->w11 length:nsp * sizeof(float)];

    MPSGraphTensorData *td_in  = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_in0 shape:sh_r dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_ca  = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_a0 shape:sh_r dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_cb  = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_out0 shape:sh_r dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_ha  = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_a1 shape:sh_c dataType:MPSDataTypeComplexFloat32];
    MPSGraphTensorData *td_hb  = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_b1 shape:sh_c dataType:MPSDataTypeComplexFloat32];

    MPSGraphFFTDescriptor *fd_f = [MPSGraphFFTDescriptor descriptor];
    fd_f.inverse = NO; fd_f.scalingMode = MPSGraphFFTScalingModeNone;
    MPSGraphFFTDescriptor *fd_i = [MPSGraphFFTDescriptor descriptor];
    fd_i.inverse = YES; fd_i.scalingMode = MPSGraphFFTScalingModeSize;

    const MPSGraphOptimization opts[4] = {
        MPSGraphOptimizationLevel1, MPSGraphOptimizationLevel0,
        MPSGraphOptimizationLevel1, MPSGraphOptimizationLevel0};
    const int use_ex[4] = {1, 1, 0, 0};

    NSMutableArray<BmMatMgProg *> *progs = [NSMutableArray arrayWithCapacity:4];
    for (int pi = 0; pi < 4; pi++) {
        // Pre: c0 -> (c_a = c0, h_a = R2C(c0))
        MPSGraph *gp = [MPSGraph new];
        MPSGraphTensor *px = [gp placeholderWithShape:sh_r dataType:MPSDataTypeFloat32 name:@"c0"];
        MPSGraphTensor *ph = [gp realToHermiteanFFTWithTensor:px axes:@[@0, @1] descriptor:fd_f name:nil];
        // Note: if n_steps is even, start in mg_out0 so final lands in mg_out0!
        MPSGraphTensorData *c_init = (st->d_ch.n_steps & 1u) ? td_ca : td_cb;
        MPSGraphTensorData *c_alt  = (st->d_ch.n_steps & 1u) ? td_cb : td_ca;
        MPSGraphTensor *pc = [gp identityWithTensor:px name:nil];
        BmMatMgStep *s_pre = mvs_compile_step(gp, @{px: td_in}, @{pc: c_init, ph: td_ha}, opts[pi], use_ex[pi]);

        // Step: (c_cur, h_cur) -> (c_next, h_next)
        MPSGraph *gs = [MPSGraph new];
        MPSGraphTensor *tc = [gs placeholderWithShape:sh_r dataType:MPSDataTypeFloat32 name:@"c"];
        MPSGraphTensor *th = [gs placeholderWithShape:sh_c dataType:MPSDataTypeComplexFloat32 name:@"h"];
        MPSGraphTensor *t_hw = [gs constantWithScalar:(0.5 * st->d_ch.well_w) dataType:MPSDataTypeFloat32];
        MPSGraphTensor *t_1  = [gs constantWithScalar:1.0 dataType:MPSDataTypeFloat32];
        MPSGraphTensor *t_2  = [gs constantWithScalar:2.0 dataType:MPSDataTypeFloat32];
        MPSGraphTensor *t_mc = [gs constantWithData:d_mc shape:sh_c dataType:MPSDataTypeFloat32];
        MPSGraphTensor *t_mf = [gs constantWithData:d_mf shape:sh_c dataType:MPSDataTypeFloat32];
        MPSGraphTensor *omc  = [gs subtractionWithPrimaryTensor:t_1 secondaryTensor:tc name:nil];
        MPSGraphTensor *om2c = [gs subtractionWithPrimaryTensor:t_1 secondaryTensor:[gs multiplicationWithPrimaryTensor:t_2 secondaryTensor:tc name:nil] name:nil];
        MPSGraphTensor *fp   = [gs multiplicationWithPrimaryTensor:[gs multiplicationWithPrimaryTensor:t_hw secondaryTensor:tc name:nil]
                                                   secondaryTensor:[gs multiplicationWithPrimaryTensor:omc secondaryTensor:om2c name:nil]
                                                              name:nil];
        MPSGraphTensor *fh   = [gs realToHermiteanFFTWithTensor:fp axes:@[@0, @1] descriptor:fd_f name:nil];
        MPSGraphTensor *hr = [gs subtractionWithPrimaryTensor:[gs multiplicationWithPrimaryTensor:t_mc secondaryTensor:[gs realPartOfTensor:th name:nil] name:nil]
                                              secondaryTensor:[gs multiplicationWithPrimaryTensor:t_mf secondaryTensor:[gs realPartOfTensor:fh name:nil] name:nil]
                                                         name:nil];
        MPSGraphTensor *hi = [gs subtractionWithPrimaryTensor:[gs multiplicationWithPrimaryTensor:t_mc secondaryTensor:[gs imaginaryPartOfTensor:th name:nil] name:nil]
                                              secondaryTensor:[gs multiplicationWithPrimaryTensor:t_mf secondaryTensor:[gs imaginaryPartOfTensor:fh name:nil] name:nil]
                                                         name:nil];
        MPSGraphTensor *hn = [gs complexTensorWithRealTensor:hr imaginaryTensor:hi name:nil];
        MPSGraphTensor *cn = [gs HermiteanToRealFFTWithTensor:hn axes:@[@0, @1] descriptor:fd_i name:nil];

        BmMatMgStep *s0 = mvs_compile_step(gs, @{tc: c_init, th: td_ha}, @{cn: c_alt, hn: td_hb}, opts[pi], use_ex[pi]);
        BmMatMgStep *s1 = mvs_clone_step(s0, @{tc: c_alt, th: td_hb}, @{cn: c_init, hn: td_ha});

        BmMatMgProg *pr = [BmMatMgProg new];
        pr.pre = s_pre; pr.step0 = s0; pr.step1 = s1; pr.nIters = st->d_ch.n_steps;
        [progs addObject:pr];
    }
    st->mg_progs = progs;
}

static void build_ac_mpsgraphs(BmMatVsState *st)
{
    const uint32_t P = st->d_ac.n_orders, ny = st->d_ac.ny, nx = st->d_ac.nx;
    NSArray<NSNumber *> *sh = @[@(P), @(ny), @(nx)];
    MPSGraphTensorData *td_in  = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_in0 shape:sh dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_a   = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_a0 shape:sh dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_out = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_out0 shape:sh dataType:MPSDataTypeFloat32];

    const MPSGraphOptimization opts[4] = {
        MPSGraphOptimizationLevel1, MPSGraphOptimizationLevel0,
        MPSGraphOptimizationLevel1, MPSGraphOptimizationLevel0};
    const int use_ex[4] = {1, 1, 0, 0};

    NSMutableArray<BmMatMgProg *> *progs = [NSMutableArray arrayWithCapacity:4];
    for (int pi = 0; pi < 4; pi++) {
        MPSGraph *gs = [MPSGraph new];
        MPSGraphTensor *e = [gs placeholderWithShape:sh dataType:MPSDataTypeFloat32 name:@"eta"];
        // Periodic 5-point Laplacian via periodic 1-cell wrap along axes 1 and 2
        MPSGraphTensor *top = [gs sliceTensor:e dimension:1 start:(NSInteger)(ny - 1u) length:1 name:nil];
        MPSGraphTensor *bot = [gs sliceTensor:e dimension:1 start:0 length:1 name:nil];
        MPSGraphTensor *ey  = [gs concatTensors:@[top, e, bot] dimension:1 name:nil];
        MPSGraphTensor *eu  = [gs sliceTensor:ey dimension:1 start:0 length:(NSInteger)ny name:nil];
        MPSGraphTensor *ed  = [gs sliceTensor:ey dimension:1 start:2 length:(NSInteger)ny name:nil];
        MPSGraphTensor *lft = [gs sliceTensor:e dimension:2 start:(NSInteger)(nx - 1u) length:1 name:nil];
        MPSGraphTensor *rgt = [gs sliceTensor:e dimension:2 start:0 length:1 name:nil];
        MPSGraphTensor *ex  = [gs concatTensors:@[lft, e, rgt] dimension:2 name:nil];
        MPSGraphTensor *el  = [gs sliceTensor:ex dimension:2 start:0 length:(NSInteger)nx name:nil];
        MPSGraphTensor *er  = [gs sliceTensor:ex dimension:2 start:2 length:(NSInteger)nx name:nil];

        MPSGraphTensor *t_ix2 = [gs constantWithScalar:(1.0 / ((double)st->d_ac.dx * st->d_ac.dx)) dataType:MPSDataTypeFloat32];
        MPSGraphTensor *t_iy2 = [gs constantWithScalar:(1.0 / ((double)st->d_ac.dy * st->d_ac.dy)) dataType:MPSDataTypeFloat32];
        MPSGraphTensor *t_2   = [gs constantWithScalar:2.0 dataType:MPSDataTypeFloat32];
        MPSGraphTensor *t_m2e = [gs multiplicationWithPrimaryTensor:t_2 secondaryTensor:e name:nil];
        MPSGraphTensor *lx = [gs multiplicationWithPrimaryTensor:[gs subtractionWithPrimaryTensor:[gs additionWithPrimaryTensor:el secondaryTensor:er name:nil] secondaryTensor:t_m2e name:nil] secondaryTensor:t_ix2 name:nil];
        MPSGraphTensor *ly = [gs multiplicationWithPrimaryTensor:[gs subtractionWithPrimaryTensor:[gs additionWithPrimaryTensor:eu secondaryTensor:ed name:nil] secondaryTensor:t_m2e name:nil] secondaryTensor:t_iy2 name:nil];
        MPSGraphTensor *lap = [gs additionWithPrimaryTensor:lx secondaryTensor:ly name:nil];

        MPSGraphTensor *e2 = [gs squareWithTensor:e name:nil];
        MPSGraphTensor *s2 = [gs reductionSumWithTensor:e2 axis:0 name:nil];
        MPSGraphTensor *coup = [gs subtractionWithPrimaryTensor:s2 secondaryTensor:e2 name:nil];
        MPSGraphTensor *t_mk = [gs constantWithScalar:(-(double)st->d_ac.kappa) dataType:MPSDataTypeFloat32];
        MPSGraphTensor *t_ma = [gs constantWithScalar:(-(double)st->d_ac.alpha) dataType:MPSDataTypeFloat32];
        MPSGraphTensor *t_b  = [gs constantWithScalar:(double)st->d_ac.beta dataType:MPSDataTypeFloat32];
        MPSGraphTensor *t_2g = [gs constantWithScalar:(2.0 * (double)st->d_ac.gamma) dataType:MPSDataTypeFloat32];
        MPSGraphTensor *t_dl = [gs constantWithScalar:((double)st->d_ac.dt * st->d_ac.mobility) dataType:MPSDataTypeFloat32];
        MPSGraphTensor *poly = [gs additionWithPrimaryTensor:t_ma
                                             secondaryTensor:[gs additionWithPrimaryTensor:[gs multiplicationWithPrimaryTensor:t_b secondaryTensor:e2 name:nil]
                                                                           secondaryTensor:[gs multiplicationWithPrimaryTensor:t_2g secondaryTensor:coup name:nil]
                                                                                      name:nil]
                                                        name:nil];
        MPSGraphTensor *rhs = [gs additionWithPrimaryTensor:[gs multiplicationWithPrimaryTensor:t_mk secondaryTensor:lap name:nil]
                                            secondaryTensor:[gs multiplicationWithPrimaryTensor:e secondaryTensor:poly name:nil]
                                                       name:nil];
        MPSGraphTensor *en = [gs subtractionWithPrimaryTensor:e secondaryTensor:[gs multiplicationWithPrimaryTensor:t_dl secondaryTensor:rhs name:nil] name:nil];

        // If n_steps is odd: step 0 reads mg_in0 -> mg_out0, then odd/even ping-pong.
        // If n_steps is even: step 0 reads mg_in0 -> mg_a0, step 1 reads mg_a0 -> mg_out0, etc.
        MPSGraphTensorData *first_dst = (st->d_ac.n_steps & 1u) ? td_out : td_a;
        MPSGraphTensorData *alt_dst   = (st->d_ac.n_steps & 1u) ? td_a   : td_out;
        BmMatMgStep *s_first = mvs_compile_step(gs, @{e: td_in}, @{en: first_dst}, opts[pi], use_ex[pi]);
        BmMatMgStep *s_odd   = mvs_clone_step(s_first, @{e: first_dst}, @{en: alt_dst});
        BmMatMgStep *s_even  = mvs_clone_step(s_first, @{e: alt_dst}, @{en: first_dst});

        BmMatMgProg *pr = [BmMatMgProg new];
        pr.pre = s_first; pr.step0 = s_odd; pr.step1 = s_even;
        pr.nIters = st->d_ac.n_steps > 0u ? (st->d_ac.n_steps - 1u) : 0u;
        [progs addObject:pr];
    }
    st->mg_progs = progs;
}

static MPSGraphTensor *mg_hom_neg_gamma(MPSGraph *g, MPSGraphTensor *s3,
                                        MPSGraphTensor *t_ux, MPSGraphTensor *t_uy,
                                        float inv_mu0, float a0,
                                        MPSGraphFFTDescriptor *fd_f,
                                        MPSGraphFFTDescriptor *fd_i)
{
    MPSGraphTensor *F = [g realToHermiteanFFTWithTensor:s3 axes:@[@1, @2] descriptor:fd_f name:nil];
    MPSGraphTensor *Fr = [g realPartOfTensor:F name:nil];
    MPSGraphTensor *Fi = [g imaginaryPartOfTensor:F name:nil];
    MPSGraphTensor *r0 = [g sliceTensor:Fr dimension:0 start:0 length:1 name:nil];
    MPSGraphTensor *r1 = [g sliceTensor:Fr dimension:0 start:1 length:1 name:nil];
    MPSGraphTensor *r2 = [g sliceTensor:Fr dimension:0 start:2 length:1 name:nil];
    MPSGraphTensor *i0 = [g sliceTensor:Fi dimension:0 start:0 length:1 name:nil];
    MPSGraphTensor *i1 = [g sliceTensor:Fi dimension:0 start:1 length:1 name:nil];
    MPSGraphTensor *i2 = [g sliceTensor:Fi dimension:0 start:2 length:1 name:nil];
    MPSGraphTensor *t_im = [g constantWithScalar:(double)inv_mu0 dataType:MPSDataTypeFloat32];
    MPSGraphTensor *t_hm = [g constantWithScalar:(0.5 * (double)inv_mu0) dataType:MPSDataTypeFloat32];
    MPSGraphTensor *t_a0 = [g constantWithScalar:(double)a0 dataType:MPSDataTypeFloat32];
    MPSGraphTensor *ux2 = [g squareWithTensor:t_ux name:nil];
    MPSGraphTensor *uy2 = [g squareWithTensor:t_uy name:nil];
    MPSGraphTensor *uxy = [g multiplicationWithPrimaryTensor:t_ux secondaryTensor:t_uy name:nil];

    MPSGraphTensor *txr = [g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:r0 secondaryTensor:t_ux name:nil] secondaryTensor:[g multiplicationWithPrimaryTensor:r2 secondaryTensor:t_uy name:nil] name:nil];
    MPSGraphTensor *tyr = [g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:r2 secondaryTensor:t_ux name:nil] secondaryTensor:[g multiplicationWithPrimaryTensor:r1 secondaryTensor:t_uy name:nil] name:nil];
    MPSGraphTensor *scr = [g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:txr secondaryTensor:t_ux name:nil] secondaryTensor:[g multiplicationWithPrimaryTensor:tyr secondaryTensor:t_uy name:nil] name:nil];
    MPSGraphTensor *txi = [g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:i0 secondaryTensor:t_ux name:nil] secondaryTensor:[g multiplicationWithPrimaryTensor:i2 secondaryTensor:t_uy name:nil] name:nil];
    MPSGraphTensor *tyi = [g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:i2 secondaryTensor:t_ux name:nil] secondaryTensor:[g multiplicationWithPrimaryTensor:i1 secondaryTensor:t_uy name:nil] name:nil];
    MPSGraphTensor *sci = [g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:txi secondaryTensor:t_ux name:nil] secondaryTensor:[g multiplicationWithPrimaryTensor:tyi secondaryTensor:t_uy name:nil] name:nil];

    // -Gamma0 * s
    MPSGraphTensor *g0r = [g subtractionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:t_a0 secondaryTensor:[g multiplicationWithPrimaryTensor:ux2 secondaryTensor:scr name:nil] name:nil]
                                          secondaryTensor:[g multiplicationWithPrimaryTensor:t_im secondaryTensor:[g multiplicationWithPrimaryTensor:t_ux secondaryTensor:txr name:nil] name:nil] name:nil];
    MPSGraphTensor *g1r = [g subtractionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:t_a0 secondaryTensor:[g multiplicationWithPrimaryTensor:uy2 secondaryTensor:scr name:nil] name:nil]
                                          secondaryTensor:[g multiplicationWithPrimaryTensor:t_im secondaryTensor:[g multiplicationWithPrimaryTensor:t_uy secondaryTensor:tyr name:nil] name:nil] name:nil];
    MPSGraphTensor *g2r = [g subtractionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:t_a0 secondaryTensor:[g multiplicationWithPrimaryTensor:uxy secondaryTensor:scr name:nil] name:nil]
                                          secondaryTensor:[g multiplicationWithPrimaryTensor:t_hm secondaryTensor:[g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:t_ux secondaryTensor:tyr name:nil] secondaryTensor:[g multiplicationWithPrimaryTensor:t_uy secondaryTensor:txr name:nil] name:nil] name:nil] name:nil];
    MPSGraphTensor *g0i = [g subtractionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:t_a0 secondaryTensor:[g multiplicationWithPrimaryTensor:ux2 secondaryTensor:sci name:nil] name:nil]
                                          secondaryTensor:[g multiplicationWithPrimaryTensor:t_im secondaryTensor:[g multiplicationWithPrimaryTensor:t_ux secondaryTensor:txi name:nil] name:nil] name:nil];
    MPSGraphTensor *g1i = [g subtractionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:t_a0 secondaryTensor:[g multiplicationWithPrimaryTensor:uy2 secondaryTensor:sci name:nil] name:nil]
                                          secondaryTensor:[g multiplicationWithPrimaryTensor:t_im secondaryTensor:[g multiplicationWithPrimaryTensor:t_uy secondaryTensor:tyi name:nil] name:nil] name:nil];
    MPSGraphTensor *g2i = [g subtractionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:t_a0 secondaryTensor:[g multiplicationWithPrimaryTensor:uxy secondaryTensor:sci name:nil] name:nil]
                                          secondaryTensor:[g multiplicationWithPrimaryTensor:t_hm secondaryTensor:[g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:t_ux secondaryTensor:tyi name:nil] secondaryTensor:[g multiplicationWithPrimaryTensor:t_uy secondaryTensor:txi name:nil] name:nil] name:nil] name:nil];

    MPSGraphTensor *Gr = [g concatTensors:@[g0r, g1r, g2r] dimension:0 name:nil];
    MPSGraphTensor *Gi = [g concatTensors:@[g0i, g1i, g2i] dimension:0 name:nil];
    MPSGraphTensor *Gc = [g complexTensorWithRealTensor:Gr imaginaryTensor:Gi name:nil];
    return [g HermiteanToRealFFTWithTensor:Gc axes:@[@1, @2] descriptor:fd_i name:nil];
}

static MPSGraphTensor *mg_hom_hooke(MPSGraph *g, MPSGraphTensor *lam,
                                    MPSGraphTensor *mu, MPSGraphTensor *e3)
{
    MPSGraphTensor *e0 = [g sliceTensor:e3 dimension:0 start:0 length:1 name:nil];
    MPSGraphTensor *e1 = [g sliceTensor:e3 dimension:0 start:1 length:1 name:nil];
    MPSGraphTensor *e2 = [g sliceTensor:e3 dimension:0 start:2 length:1 name:nil];
    MPSGraphTensor *t2 = [g constantWithScalar:2.0 dataType:MPSDataTypeFloat32];
    MPSGraphTensor *tm = [g multiplicationWithPrimaryTensor:t2 secondaryTensor:mu name:nil];
    MPSGraphTensor *lt = [g multiplicationWithPrimaryTensor:lam secondaryTensor:[g additionWithPrimaryTensor:e0 secondaryTensor:e1 name:nil] name:nil];
    MPSGraphTensor *s0 = [g additionWithPrimaryTensor:lt secondaryTensor:[g multiplicationWithPrimaryTensor:tm secondaryTensor:e0 name:nil] name:nil];
    MPSGraphTensor *s1 = [g additionWithPrimaryTensor:lt secondaryTensor:[g multiplicationWithPrimaryTensor:tm secondaryTensor:e1 name:nil] name:nil];
    MPSGraphTensor *s2 = [g multiplicationWithPrimaryTensor:tm secondaryTensor:e2 name:nil];
    return [g concatTensors:@[s0, s1, s2] dimension:0 name:nil];
}

static MPSGraphTensor *mg_hom_frob_dot(MPSGraph *g, MPSGraphTensor *a3,
                                       MPSGraphTensor *b3)
{
    MPSGraphTensor *wt = [g constantWithData:[NSData dataWithBytes:(const float[3]){1.0f, 1.0f, 2.0f} length:12]
                                       shape:@[@3, @1, @1]
                                    dataType:MPSDataTypeFloat32];
    MPSGraphTensor *prod = [g multiplicationWithPrimaryTensor:[g multiplicationWithPrimaryTensor:a3 secondaryTensor:b3 name:nil]
                                              secondaryTensor:wt name:nil];
    return [g reductionSumWithTensor:prod axes:@[@0, @1, @2] name:nil];
}

static void build_hom_mpsgraphs(BmMatVsState *st)
{
    const uint32_t ny = st->d_hom.ny, nx = st->d_hom.nx, nxh = (nx >> 1u) + 1u;
    const size_t nsp = (size_t)ny * nxh;
    NSArray<NSNumber *> *sh1 = @[@1, @(ny), @(nx)];
    NSArray<NSNumber *> *sh3 = @[@3, @(ny), @(nx)];
    NSArray<NSNumber *> *shc = @[@1, @(ny), @(nxh)];
    NSArray<NSNumber *> *shs = @[@1];
    NSData *d_ux = [NSData dataWithBytes:st->w10 length:nsp * sizeof(float)];
    NSData *d_uy = [NSData dataWithBytes:st->w11 length:nsp * sizeof(float)];
    const float inv_mu0 = 1.0f / st->d_hom.mu0;
    const float a0 = (st->d_hom.lambda0 + st->d_hom.mu0) /
                     (st->d_hom.mu0 * (st->d_hom.lambda0 + 2.0f * st->d_hom.mu0));
    const float ebar[3] = {st->d_hom.macro_strain[0], st->d_hom.macro_strain[1],
                           st->d_hom.macro_strain[2]};
    NSData *d_eb = [NSData dataWithBytes:ebar length:sizeof ebar];

    MPSGraphTensorData *td_l = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_in0 shape:sh1 dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_m = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_in1 shape:sh1 dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_ea = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_a0 shape:sh3 dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_eb = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_out0 shape:sh3 dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_sa = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_a1 shape:sh3 dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_sb = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_b1 shape:sh3 dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_pa = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_a2 shape:sh3 dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_pb = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_b2 shape:sh3 dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_ra = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_a3 shape:shs dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_rb = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_b3 shape:shs dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_ms = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_out1 shape:@[@6] dataType:MPSDataTypeFloat32];

    MPSGraphFFTDescriptor *fd_f = [MPSGraphFFTDescriptor descriptor];
    fd_f.inverse = NO; fd_f.scalingMode = MPSGraphFFTScalingModeNone;
    MPSGraphFFTDescriptor *fd_i = [MPSGraphFFTDescriptor descriptor];
    fd_i.inverse = YES; fd_i.scalingMode = MPSGraphFFTScalingModeSize;

    const MPSGraphOptimization opts[4] = {
        MPSGraphOptimizationLevel1, MPSGraphOptimizationLevel0,
        MPSGraphOptimizationLevel1, MPSGraphOptimizationLevel0};
    const int use_ex[4] = {1, 1, 0, 0};

    // Choose initial slot so after n_iters ping-pongs, final eps lands in td_eb (mg_out0)!
    MPSGraphTensorData *e_i = (st->d_hom.n_iters & 1u) ? td_ea : td_eb;
    MPSGraphTensorData *e_a = (st->d_hom.n_iters & 1u) ? td_eb : td_ea;
    MPSGraphTensorData *s_fin = (st->d_hom.n_iters & 1u) ? td_sb : td_sa;

    NSMutableArray<BmMatMgProg *> *progs = [NSMutableArray arrayWithCapacity:4];
    for (int pi = 0; pi < 4; pi++) {
        // Pre: (lam, mu) -> (eps0, s0, p0, rho0)
        MPSGraph *gp = [MPSGraph new];
        MPSGraphTensor *pl = [gp placeholderWithShape:sh1 dataType:MPSDataTypeFloat32 name:@"l"];
        MPSGraphTensor *pm = [gp placeholderWithShape:sh1 dataType:MPSDataTypeFloat32 name:@"m"];
        MPSGraphTensor *t_ux = [gp constantWithData:d_ux shape:shc dataType:MPSDataTypeFloat32];
        MPSGraphTensor *t_uy = [gp constantWithData:d_uy shape:shc dataType:MPSDataTypeFloat32];
        MPSGraphTensor *teb  = [gp broadcastTensor:[gp constantWithData:d_eb shape:@[@3, @1, @1] dataType:MPSDataTypeFloat32] toShape:sh3 name:nil];
        MPSGraphTensor *s0   = mg_hom_hooke(gp, pl, pm, teb);
        MPSGraphTensor *z0   = mg_hom_neg_gamma(gp, s0, t_ux, t_uy, inv_mu0, a0, fd_f, fd_i);
        MPSGraphTensor *rho0 = [gp negativeWithTensor:mg_hom_frob_dot(gp, s0, z0) name:nil];
        rho0 = [gp reshapeTensor:rho0 withShape:shs name:nil];
        BmMatMgStep *sp = mvs_compile_step(
            gp, @{pl: td_l, pm: td_m},
            @{teb: e_i, s0: td_sa, z0: td_pa, rho0: td_ra}, opts[pi], use_ex[pi]);

        // Iter: (lam, mu, eps, s, p, rho) -> (eps', s', p', rho')
        MPSGraph *gs = [MPSGraph new];
        MPSGraphTensor *sl = [gs placeholderWithShape:sh1 dataType:MPSDataTypeFloat32 name:@"l"];
        MPSGraphTensor *sm = [gs placeholderWithShape:sh1 dataType:MPSDataTypeFloat32 name:@"m"];
        MPSGraphTensor *se = [gs placeholderWithShape:sh3 dataType:MPSDataTypeFloat32 name:@"e"];
        MPSGraphTensor *ss = [gs placeholderWithShape:sh3 dataType:MPSDataTypeFloat32 name:@"s"];
        MPSGraphTensor *sp_t = [gs placeholderWithShape:sh3 dataType:MPSDataTypeFloat32 name:@"p"];
        MPSGraphTensor *sr = [gs placeholderWithShape:shs dataType:MPSDataTypeFloat32 name:@"rho"];
        MPSGraphTensor *s_ux = [gs constantWithData:d_ux shape:shc dataType:MPSDataTypeFloat32];
        MPSGraphTensor *s_uy = [gs constantWithData:d_uy shape:shc dataType:MPSDataTypeFloat32];
        MPSGraphTensor *sq = mg_hom_hooke(gs, sl, sm, sp_t);
        MPSGraphTensor *delta = [gs reshapeTensor:mg_hom_frob_dot(gs, sp_t, sq) withShape:shs name:nil];
        MPSGraphTensor *tiny = [gs constantWithScalar:1e-30 dataType:MPSDataTypeFloat32];
        MPSGraphTensor *zero = [gs constantWithScalar:0.0 dataType:MPSDataTypeFloat32];
        MPSGraphTensor *ok_d = [gs greaterThanWithPrimaryTensor:delta secondaryTensor:tiny name:nil];
        MPSGraphTensor *ok_r = [gs greaterThanWithPrimaryTensor:sr secondaryTensor:tiny name:nil];
        MPSGraphTensor *ok_a = [gs logicalANDWithPrimaryTensor:ok_d secondaryTensor:ok_r name:nil];
        MPSGraphTensor *alpha = [gs selectWithPredicateTensor:ok_a
                                          truePredicateTensor:[gs divisionWithPrimaryTensor:sr secondaryTensor:[gs maximumWithPrimaryTensor:delta secondaryTensor:tiny name:nil] name:nil]
                                         falsePredicateTensor:zero name:nil];
        MPSGraphTensor *a3 = [gs reshapeTensor:alpha withShape:@[@1, @1, @1] name:nil];
        MPSGraphTensor *en = [gs additionWithPrimaryTensor:se secondaryTensor:[gs multiplicationWithPrimaryTensor:a3 secondaryTensor:sp_t name:nil] name:nil];
        MPSGraphTensor *sn = [gs additionWithPrimaryTensor:ss secondaryTensor:[gs multiplicationWithPrimaryTensor:a3 secondaryTensor:sq name:nil] name:nil];
        MPSGraphTensor *zn = mg_hom_neg_gamma(gs, sn, s_ux, s_uy, inv_mu0, a0, fd_f, fd_i);
        MPSGraphTensor *rn = [gs reshapeTensor:[gs negativeWithTensor:mg_hom_frob_dot(gs, sn, zn) name:nil] withShape:shs name:nil];
        MPSGraphTensor *beta = [gs selectWithPredicateTensor:ok_r
                                         truePredicateTensor:[gs divisionWithPrimaryTensor:rn secondaryTensor:[gs maximumWithPrimaryTensor:sr secondaryTensor:tiny name:nil] name:nil]
                                        falsePredicateTensor:zero name:nil];
        MPSGraphTensor *b3 = [gs reshapeTensor:beta withShape:@[@1, @1, @1] name:nil];
        MPSGraphTensor *pn = [gs additionWithPrimaryTensor:zn secondaryTensor:[gs multiplicationWithPrimaryTensor:b3 secondaryTensor:sp_t name:nil] name:nil];

        BmMatMgStep *s0_step = mvs_compile_step(
            gs, @{sl: td_l, sm: td_m, se: e_i, ss: td_sa, sp_t: td_pa, sr: td_ra},
            @{en: e_a, sn: td_sb, pn: td_pb, rn: td_rb}, opts[pi], use_ex[pi]);
        BmMatMgStep *s1_step = mvs_clone_step(
            s0_step,
            @{sl: td_l, sm: td_m, se: e_a, ss: td_sb, sp_t: td_pb, sr: td_rb},
            @{en: e_i, sn: td_sa, pn: td_pa, rn: td_ra});

        // Post: macro_sig = [mean(s_fin), 0, 0, 0]
        MPSGraph *gf = [MPSGraph new];
        MPSGraphTensor *fs = [gf placeholderWithShape:sh3 dataType:MPSDataTypeFloat32 name:@"sf"];
        MPSGraphTensor *ms3 = [gf meanOfTensor:fs axes:@[@1, @2] name:nil];
        ms3 = [gf reshapeTensor:ms3 withShape:@[@3] name:nil];
        MPSGraphTensor *z3  = [gf constantWithData:[NSData dataWithBytes:(const float[3]){0, 0, 0} length:12] shape:@[@3] dataType:MPSDataTypeFloat32];
        MPSGraphTensor *ms6 = [gf concatTensors:@[ms3, z3] dimension:0 name:nil];
        BmMatMgStep *spost = mvs_compile_step(gf, @{fs: s_fin}, @{ms6: td_ms}, opts[pi], use_ex[pi]);

        BmMatMgProg *pr = [BmMatMgProg new];
        pr.pre = sp; pr.step0 = s0_step; pr.step1 = s1_step; pr.post = spost;
        pr.nIters = st->d_hom.n_iters;
        [progs addObject:pr];
    }
    st->mg_progs = progs;
}

static void build_xrd_mpsgraphs(BmMatVsState *st)
{
    const uint32_t N = st->d_xrd.n_atoms, Q = st->d_xrd.n_q, nb = st->d_xrd.n_bins;
    const uint32_t S = st->d_xrd.n_species; // 2
    const uint32_t n_pairs = 3u;
    const uint32_t hlen = n_pairs * (nb + 1u);
    const uint32_t R = st->xrd_tile_r;
    const uint32_t n_tiles = (N + R - 1u) / R;
    const float r_max = st->d_xrd.r_max;
    const float inv_dr = (float)nb / r_max;

    // Precompute self-scattering term and sinc matrix [nb+1, Q] for MPSGraph post
    uint32_t scnt[2] = {0u, 0u};
    for (uint32_t i = 0u; i < N; i++) scnt[st->b_u0[i]]++;
    float *self_i = (float *)malloc((size_t)Q * sizeof(float));
    float *ff_pair = (float *)malloc((size_t)3u * Q * sizeof(float));
    if (!self_i || !ff_pair) { free(self_i); free(ff_pair); return; }
    for (uint32_t k = 0u; k < Q; k++) {
        const float f0 = st->b_in1[k], f1 = st->b_in1[Q + k];
        self_i[k] = (float)scnt[0] * f0 * f0 + (float)scnt[1] * f1 * f1;
        ff_pair[0u * Q + k] = 2.0f * f0 * f0;
        ff_pair[1u * Q + k] = 2.0f * f0 * f1;
        ff_pair[2u * Q + k] = 2.0f * f1 * f1;
    }
    NSData *d_self = [NSData dataWithBytes:self_i length:(size_t)Q * sizeof(float)];
    NSData *d_ffp  = [NSData dataWithBytes:ff_pair length:(size_t)3u * Q * sizeof(float)];
    NSData *d_sinc = [NSData dataWithBytes:st->w2 length:(size_t)(nb + 1u) * Q * sizeof(float)];
    free(self_i); free(ff_pair);

    // Prepare row-padded [n_tiles * R, 3] and species [n_tiles * R] plus r2 [N]
    const uint32_t Np = n_tiles * R;
    float *pos_all = (float *)st->mg_in0.contents;
    int32_t *sp_all = (int32_t *)st->mg_in1.contents;
    float *r2_all = (float *)st->mg_in2.contents;
    for (uint32_t i = 0u; i < Np; i++) {
        const uint32_t src = i < N ? i : 0u;
        const float x = st->b_in0[src * 3u + 0u];
        const float y = st->b_in0[src * 3u + 1u];
        const float z = st->b_in0[src * 3u + 2u];
        pos_all[i * 3u + 0u] = x;
        pos_all[i * 3u + 1u] = y;
        pos_all[i * 3u + 2u] = z;
        sp_all[i] = (int32_t)st->b_u0[src];
        if (i < N) r2_all[i] = x * x + y * y + z * z;
    }

    MPSGraphTensorData *td_posN = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_in0 shape:@[@(N), @3] dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_spN  = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_in1 shape:@[@1, @(N)] dataType:MPSDataTypeInt32];
    MPSGraphTensorData *td_r2N  = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_in2 shape:@[@1, @(N)] dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_ha   = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_a0 shape:@[@(hlen)] dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_hb   = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_b0 shape:@[@(hlen)] dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_out  = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_out0 shape:@[@(Q)] dataType:MPSDataTypeFloat32];

    // Pre-allocate tile row-offset buffers (1 int32 each)
    NSMutableArray<id<MTLBuffer>> *r0_bufs = [NSMutableArray arrayWithCapacity:n_tiles];
    NSMutableArray<MPSGraphTensorData *> *td_r0s = [NSMutableArray arrayWithCapacity:n_tiles];
    for (uint32_t t = 0u; t < n_tiles; t++) {
        id<MTLBuffer> rb = new_mvs_sh(16ull);
        if (!rb) return;
        ((int32_t *)rb.contents)[0] = (int32_t)(t * R);
        [r0_bufs addObject:rb];
        [td_r0s addObject:[[MPSGraphTensorData alloc] initWithMTLBuffer:rb shape:@[@1] dataType:MPSDataTypeInt32]];
    }

    const MPSGraphOptimization opts[4] = {
        MPSGraphOptimizationLevel1, MPSGraphOptimizationLevel0,
        MPSGraphOptimizationLevel1, MPSGraphOptimizationLevel0};
    const int use_ex[4] = {1, 1, 0, 0};

    NSMutableArray<BmMatMgProg *> *progs = [NSMutableArray arrayWithCapacity:4];
    for (int pi = 0; pi < 4; pi++) {
        // Pre: zero histogram td_ha (non-empty feed for MPSGraphExecutable compatibility)
        MPSGraph *gp = [MPSGraph new];
        MPSGraphTensor *pr0 = [gp placeholderWithShape:@[@1] dataType:MPSDataTypeInt32 name:@"zr0"];
        MPSGraphTensor *pz0 = [gp multiplicationWithPrimaryTensor:[gp castTensor:pr0 toType:MPSDataTypeFloat32 name:nil]
                                                  secondaryTensor:[gp constantWithScalar:0.0 dataType:MPSDataTypeFloat32] name:nil];
        MPSGraphTensor *pz = [gp broadcastTensor:pz0 toShape:@[@(hlen)] name:nil];
        BmMatMgStep *sp = mvs_compile_step(gp, @{pr0: td_r0s[0]}, @{pz: td_ha}, opts[pi], use_ex[pi]);

        // Tile graph: (posN[N,3], spN[1,N], r2N[1,N], h_in[hlen], row0[1]) -> h_out[hlen]
        MPSGraph *gt = [MPSGraph new];
        MPSGraphTensor *t_pos = [gt placeholderWithShape:@[@(N), @3] dataType:MPSDataTypeFloat32 name:@"pos"];
        MPSGraphTensor *t_sp  = [gt placeholderWithShape:@[@1, @(N)] dataType:MPSDataTypeInt32 name:@"sp"];
        MPSGraphTensor *t_r2  = [gt placeholderWithShape:@[@1, @(N)] dataType:MPSDataTypeFloat32 name:@"r2"];
        MPSGraphTensor *t_hin = [gt placeholderWithShape:@[@(hlen)] dataType:MPSDataTypeFloat32 name:@"hin"];
        MPSGraphTensor *t_r0  = [gt placeholderWithShape:@[@1] dataType:MPSDataTypeInt32 name:@"r0"];

        MPSGraphTensor *ri_loc = [gt coordinateAlongAxis:0 withShape:@[@(R), @1] name:nil];
        MPSGraphTensor *row_id = [gt additionWithPrimaryTensor:ri_loc secondaryTensor:[gt reshapeTensor:t_r0 withShape:@[@1, @1] name:nil] name:nil];
        MPSGraphTensor *col_id = [gt coordinateAlongAxis:1 withShape:@[@1, @(N)] name:nil];
        MPSGraphTensor *t_Nm1  = [gt constantWithScalar:(double)(N - 1u) dataType:MPSDataTypeInt32];
        MPSGraphTensor *t_N    = [gt constantWithScalar:(double)N dataType:MPSDataTypeInt32];
        MPSGraphTensor *row_cl = [gt clampWithTensor:[gt reshapeTensor:row_id withShape:@[@(R)] name:nil]
                                      minValueTensor:[gt constantWithScalar:0.0 dataType:MPSDataTypeInt32]
                                      maxValueTensor:t_Nm1 name:nil];
        MPSGraphTensor *p_tile = [gt gatherWithUpdatesTensor:t_pos indicesTensor:row_cl axis:0 batchDimensions:0 name:nil];
        MPSGraphTensor *r2_tile = [gt reshapeTensor:[gt gatherWithUpdatesTensor:[gt reshapeTensor:t_r2 withShape:@[@(N)] name:nil] indicesTensor:row_cl axis:0 batchDimensions:0 name:nil] withShape:@[@(R), @1] name:nil];
        MPSGraphTensor *sp_tile = [gt reshapeTensor:[gt gatherWithUpdatesTensor:[gt reshapeTensor:t_sp withShape:@[@(N)] name:nil] indicesTensor:row_cl axis:0 batchDimensions:0 name:nil] withShape:@[@(R), @1] name:nil];

        MPSGraphTensor *posT = [gt transposeTensor:t_pos dimension:0 withDimension:1 name:nil];
        MPSGraphTensor *dot  = [gt matrixMultiplicationWithPrimaryTensor:p_tile secondaryTensor:posT name:nil];
        MPSGraphTensor *d2   = [gt subtractionWithPrimaryTensor:[gt additionWithPrimaryTensor:r2_tile secondaryTensor:t_r2 name:nil]
                                                secondaryTensor:[gt multiplicationWithPrimaryTensor:[gt constantWithScalar:2.0 dataType:MPSDataTypeFloat32] secondaryTensor:dot name:nil] name:nil];
        MPSGraphTensor *r    = [gt squareRootWithTensor:[gt maximumWithPrimaryTensor:d2 secondaryTensor:[gt constantWithScalar:0.0 dataType:MPSDataTypeFloat32] name:nil] name:nil];

        MPSGraphTensor *m_row = [gt lessThanWithPrimaryTensor:row_id secondaryTensor:t_N name:nil];
        MPSGraphTensor *m_tri = [gt greaterThanWithPrimaryTensor:col_id secondaryTensor:row_id name:nil];
        MPSGraphTensor *m_rmx = [gt lessThanWithPrimaryTensor:r secondaryTensor:[gt constantWithScalar:(double)r_max dataType:MPSDataTypeFloat32] name:nil];
        MPSGraphTensor *m_all = [gt logicalANDWithPrimaryTensor:[gt logicalANDWithPrimaryTensor:m_row secondaryTensor:m_tri name:nil] secondaryTensor:m_rmx name:nil];
        MPSGraphTensor *mf = [gt castTensor:m_all toType:MPSDataTypeFloat32 name:nil];

        MPSGraphTensor *u  = [gt clampWithTensor:[gt multiplicationWithPrimaryTensor:r secondaryTensor:[gt constantWithScalar:(double)inv_dr dataType:MPSDataTypeFloat32] name:nil]
                                  minValueTensor:[gt constantWithScalar:0.0 dataType:MPSDataTypeFloat32]
                                  maxValueTensor:[gt constantWithScalar:(double)(nb - 1e-4) dataType:MPSDataTypeFloat32] name:nil];
        MPSGraphTensor *bf = [gt floorWithTensor:u name:nil];
        MPSGraphTensor *w1 = [gt multiplicationWithPrimaryTensor:[gt subtractionWithPrimaryTensor:u secondaryTensor:bf name:nil] secondaryTensor:mf name:nil];
        MPSGraphTensor *w0 = [gt multiplicationWithPrimaryTensor:[gt subtractionWithPrimaryTensor:[gt constantWithScalar:1.0 dataType:MPSDataTypeFloat32] secondaryTensor:[gt subtractionWithPrimaryTensor:u secondaryTensor:bf name:nil] name:nil] secondaryTensor:mf name:nil];

        MPSGraphTensor *pidx = [gt additionWithPrimaryTensor:sp_tile secondaryTensor:t_sp name:nil];
        MPSGraphTensor *bi   = [gt castTensor:bf toType:MPSDataTypeInt32 name:nil];
        MPSGraphTensor *off  = [gt multiplicationWithPrimaryTensor:pidx secondaryTensor:[gt constantWithScalar:(double)(nb + 1u) dataType:MPSDataTypeInt32] name:nil];
        MPSGraphTensor *idx0 = [gt reshapeTensor:[gt additionWithPrimaryTensor:off secondaryTensor:bi name:nil] withShape:@[@((uint64_t)R * N)] name:nil];
        MPSGraphTensor *idx1 = [gt additionWithPrimaryTensor:idx0 secondaryTensor:[gt constantWithScalar:1.0 dataType:MPSDataTypeInt32] name:nil];
        MPSGraphTensor *u0f  = [gt reshapeTensor:w0 withShape:@[@((uint64_t)R * N)] name:nil];
        MPSGraphTensor *u1f  = [gt reshapeTensor:w1 withShape:@[@((uint64_t)R * N)] name:nil];

        MPSGraphTensor *h1 = [gt scatterAlongAxis:0 withDataTensor:t_hin updatesTensor:u0f indicesTensor:idx0 mode:MPSGraphScatterModeAdd name:nil];
        MPSGraphTensor *h2 = [gt scatterAlongAxis:0 withDataTensor:h1 updatesTensor:u1f indicesTensor:idx1 mode:MPSGraphScatterModeAdd name:nil];

        BmMatMgStep *tmpl = mvs_compile_step(
            gt, @{t_pos: td_posN, t_sp: td_spN, t_r2: td_r2N, t_hin: td_ha, t_r0: td_r0s[0]},
            @{h2: td_hb}, opts[pi], use_ex[pi]);

        NSMutableArray<BmMatMgStep *> *tsteps = [NSMutableArray arrayWithCapacity:n_tiles];
        for (uint32_t t = 0u; t < n_tiles; t++) {
            MPSGraphTensorData *hin_t = (t & 1u) ? td_hb : td_ha;
            MPSGraphTensorData *hout_t = (t & 1u) ? td_ha : td_hb;
            BmMatMgStep *ts = (t == 0u) ? tmpl
                                        : mvs_clone_step(tmpl, @{t_pos: td_posN, t_sp: td_spN, t_r2: td_r2N, t_hin: hin_t, t_r0: td_r0s[t]}, @{h2: hout_t});
            if (ts != nil) [tsteps addObject:ts];
        }
        MPSGraphTensorData *h_fin = (n_tiles & 1u) ? td_hb : td_ha;

        // Post: I(q) = self + sum_p (2 * ff_pair[p, q] * (H[p, :] @ sinc[:, q]))
        MPSGraph *gf = [MPSGraph new];
        MPSGraphTensor *fh = [gf placeholderWithShape:@[@(hlen)] dataType:MPSDataTypeFloat32 name:@"hfin"];
        MPSGraphTensor *hm = [gf reshapeTensor:fh withShape:@[@(n_pairs), @(nb + 1u)] name:nil];
        MPSGraphTensor *tsinc = [gf constantWithData:d_sinc shape:@[@(nb + 1u), @(Q)] dataType:MPSDataTypeFloat32];
        MPSGraphTensor *tffp  = [gf constantWithData:d_ffp shape:@[@(n_pairs), @(Q)] dataType:MPSDataTypeFloat32];
        MPSGraphTensor *tself = [gf constantWithData:d_self shape:@[@(Q)] dataType:MPSDataTypeFloat32];
        MPSGraphTensor *pq = [gf matrixMultiplicationWithPrimaryTensor:hm secondaryTensor:tsinc name:nil];
        MPSGraphTensor *wp = [gf reductionSumWithTensor:[gf multiplicationWithPrimaryTensor:pq secondaryTensor:tffp name:nil] axis:0 name:nil];
        MPSGraphTensor *iq = [gf additionWithPrimaryTensor:tself secondaryTensor:[gf reshapeTensor:wp withShape:@[@(Q)] name:nil] name:nil];
        BmMatMgStep *spost = mvs_compile_step(gf, @{fh: h_fin}, @{iq: td_out}, opts[pi], use_ex[pi]);

        BmMatMgProg *pr = [BmMatMgProg new];
        pr.pre = sp; pr.tiles = tsteps; pr.post = spost; pr.nIters = n_tiles;
        [progs addObject:pr];
    }
    st->mg_progs = progs;
    (void)S;
}

static bm_status mvs_run_mpsg(BmMatVsState *st, mvs_cand c)
{
    int idx = 0, use_ev = 0;
    switch (c) {
    case MC_MG_EX1:    idx = 0; use_ev = 0; break;
    case MC_MG_EX1_EV: idx = 0; use_ev = 1; break;
    case MC_MG_EX0:    idx = 1; use_ev = 0; break;
    case MC_MG_EX0_EV: idx = 1; use_ev = 1; break;
    case MC_MG_L1:     idx = 2; use_ev = 0; break;
    case MC_MG_L1_EV:  idx = 2; use_ev = 1; break;
    case MC_MG_L0:     idx = 3; use_ev = 0; break;
    case MC_MG_L0_EV:  idx = 3; use_ev = 1; break;
    default: return BM_ERR_ARG;
    }
    if (st->mg_progs == nil || idx >= (int)st->mg_progs.count) return BM_ERR_METAL;
    BmMatMgProg *pr = st->mg_progs[(NSUInteger)idx];
    if (pr == nil) return BM_ERR_METAL;

    @autoreleasepool {
        MPSCommandBuffer *mcb = [MPSCommandBuffer commandBufferFromCommandQueue:g_mvs_queue];
        if (mcb == nil) return BM_ERR_METAL;
        if (pr.tiles != nil) {
            if (pr.pre == nil || pr.post == nil || pr.tiles.count != pr.nIters) return BM_ERR_METAL;
            mvs_encode_step(mcb, pr.pre);
            for (BmMatMgStep *ts in pr.tiles) mvs_encode_step(mcb, ts);
            mvs_encode_step(mcb, pr.post);
        } else {
            if (pr.pre == nil) return BM_ERR_METAL;
            mvs_encode_step(mcb, pr.pre);
            for (uint32_t it = 0u; it < pr.nIters; it++) {
                BmMatMgStep *s = (it & 1u) ? pr.step1 : pr.step0;
                if (s == nil) return BM_ERR_METAL;
                mvs_encode_step(mcb, s);
            }
            if (pr.post != nil) mvs_encode_step(mcb, pr.post);
        }
        return wait_cb_mvs(mcb.commandBuffer, use_ev);
    }
}

// ---------------------------------------------------------------------------
// Dispatchers, Corrupters, Verifiers, Sampling, and Release
// ---------------------------------------------------------------------------

static bm_status run_ours_once(BmMatVsState *st)
{
    switch (st->kind) {
    case MVS_CH:
        return bm_gpu_mat_cahn_hilliard_f32(
            st->ours_ctx, &st->d_ch, (__bridge void *)st->m_in0,
            (__bridge void *)st->m_out0, NULL, NULL);
    case MVS_AC:
        return bm_gpu_mat_allen_cahn_f32(
            st->ours_ctx, &st->d_ac, (__bridge void *)st->m_in0,
            (__bridge void *)st->m_out0, NULL, NULL);
    case MVS_HOMOG:
        return bm_gpu_mat_fft_homog_f32(
            st->ours_ctx, &st->d_hom, (__bridge void *)st->m_in0,
            (__bridge void *)st->m_in1, (__bridge void *)st->m_out0, NULL,
            (__bridge void *)st->m_out1, NULL, NULL);
    case MVS_CP:
        return bm_gpu_mat_crystal_plast_f32(
            st->ours_ctx, &st->d_cp, (__bridge void *)st->m_in0,
            (__bridge void *)st->m_in1, NULL, (__bridge void *)st->m_in2,
            (__bridge void *)st->m_out0, (__bridge void *)st->m_out1,
            (__bridge void *)st->m_out2, (__bridge void *)st->m_out3, NULL,
            NULL);
    case MVS_EAM:
        return bm_gpu_mat_eam_f32(
            st->ours_ctx, &st->d_eam, (__bridge void *)st->m_in0,
            (__bridge void *)st->m_in1, (__bridge void *)st->m_in2,
            (__bridge void *)st->m_in3, (__bridge void *)st->m_out0,
            (__bridge void *)st->m_out1, (__bridge void *)st->m_out2, NULL,
            NULL);
    case MVS_XRD:
        return bm_gpu_mat_debye_xrd_f32(
            st->ours_ctx, &st->d_xrd, (__bridge void *)st->m_in0,
            (__bridge void *)st->m_in1, (__bridge void *)st->m_in2,
            (__bridge void *)st->m_in3, (__bridge void *)st->m_out0, NULL,
            NULL);
    }
    return BM_ERR_ARG;
}

static bm_status run_base_cand(BmMatVsState *st, mvs_cand c)
{
    switch (st->kind) {
    case MVS_CH:
        if (mvs_is_mpsg(c)) return mvs_run_mpsg(st, c);
        return base_ch_run_cpu(st, c == MC_VDSP);
    case MVS_AC:
        if (mvs_is_mpsg(c)) return mvs_run_mpsg(st, c);
        return base_ac_run_gcd(st);
    case MVS_HOMOG:
        if (mvs_is_mpsg(c)) return mvs_run_mpsg(st, c);
        return base_hom_run_cpu(st, c == MC_VDSP);
    case MVS_CP:
        return base_cp_run_cpu(st, c == MC_VFORCE);
    case MVS_EAM:
        return base_eam_run_gcd(st);
    case MVS_XRD:
        if (mvs_is_mpsg(c)) return mvs_run_mpsg(st, c);
        return base_xrd_run_cpu(st, c == MC_BLAS_VF);
    }
    return BM_ERR_ARG;
}

static void corrupt_side(BmMatVsState *st, int side, mvs_cand c)
{
    switch (st->kind) {
    case MVS_CH:
    case MVS_AC:
    case MVS_XRD:
        if (side == VS_OURS) ((float *)st->m_out0.contents)[0] = NAN;
        else if (mvs_is_mpsg(c)) ((float *)st->mg_out0.contents)[0] = NAN;
        else st->b_out0[0] = NAN;
        break;
    case MVS_HOMOG:
        if (side == VS_OURS) ((float *)st->m_out0.contents)[0] = NAN;
        else if (mvs_is_mpsg(c)) ((float *)st->mg_out0.contents)[0] = NAN;
        else st->b_out0[0] = NAN;
        break;
    case MVS_CP:
        if (side == VS_OURS) ((float *)st->m_out2.contents)[0] = NAN;
        else st->b_out2[0] = NAN;
        break;
    case MVS_EAM:
        if (side == VS_OURS) ((float *)st->m_out0.contents)[0] = NAN;
        else st->b_out0[0] = NAN;
        break;
    }
}

static int verify_side(BmMatVsState *st, int side, mvs_cand c,
                       const float *ref0, const float *ref1, const float *ref2,
                       char *msg, size_t msz)
{
    switch (st->kind) {
    case MVS_CH: {
        const size_t n = (size_t)st->d_ch.ny * st->d_ch.nx;
        const float *got = (side == VS_OURS)
                               ? (const float *)st->m_out0.contents
                               : (mvs_is_mpsg(c) ? (const float *)st->mg_out0.contents
                                                 : st->b_out0);
        const double e = mvs_rel_l2(got, ref0, n);
        const int ok = isfinite(e) && e < 2e-4;
        snprintf(msg, msz, "c_rel=%.3g", e);
        return ok;
    }
    case MVS_AC: {
        const size_t n = (size_t)st->d_ac.n_orders * st->d_ac.ny * st->d_ac.nx;
        const float *got = (side == VS_OURS)
                               ? (const float *)st->m_out0.contents
                               : (mvs_is_mpsg(c) ? (const float *)st->mg_out0.contents
                                                 : st->b_out0);
        const double e = mvs_rel_l2(got, ref0, n);
        const int ok = isfinite(e) && e < 1e-4;
        snprintf(msg, msz, "eta_rel=%.3g", e);
        return ok;
    }
    case MVS_HOMOG: {
        const size_t n = (size_t)3u * st->d_hom.ny * st->d_hom.nx;
        const float *eg = (side == VS_OURS)
                              ? (const float *)st->m_out0.contents
                              : (mvs_is_mpsg(c) ? (const float *)st->mg_out0.contents
                                                : st->b_out0);
        const float *mg = (side == VS_OURS)
                              ? (const float *)st->m_out1.contents
                              : (mvs_is_mpsg(c) ? (const float *)st->mg_out1.contents
                                                : st->b_out1);
        const double ee = mvs_rel_l2(eg, ref0, n);
        const double em = mvs_rel_l2(mg, ref1, 6u);
        const int ok = isfinite(ee) && isfinite(em) && ee < 5e-4 && em < 5e-4;
        snprintf(msg, msz, "eps=%.3g ms=%.3g", ee, em);
        return ok;
    }
    case MVS_CP: {
        const size_t B = st->d_cp.n_grains;
        const float *ro = (side == VS_OURS) ? (const float *)st->m_out0.contents : st->b_out0;
        const float *go = (side == VS_OURS) ? (const float *)st->m_out1.contents : st->b_out1;
        const float *so = (side == VS_OURS) ? (const float *)st->m_out2.contents : st->b_out2;
        const double er = mvs_rel_l2(ro, ref0, B * 9u);
        const double eg = mvs_rel_l2(go, ref1, B * 12u);
        const double es = mvs_rel_l2(so, ref2, B * 6u);
        const int ok = isfinite(er) && isfinite(eg) && isfinite(es) &&
                       er < 2e-4 && eg < 2e-4 && es < 2e-4;
        snprintf(msg, msz, "R=%.3g g=%.3g sig=%.3g", er, eg, es);
        return ok;
    }
    case MVS_EAM: {
        const size_t N = st->d_eam.n_atoms;
        const float *fo = (side == VS_OURS) ? (const float *)st->m_out0.contents : st->b_out0;
        const float *eo = (side == VS_OURS) ? (const float *)st->m_out1.contents : st->b_out1;
        const float *vo = (side == VS_OURS) ? (const float *)st->m_out2.contents : st->b_out2;
        const double ef = mvs_rel_l2(fo, ref0, N * 3u);
        const double ee = mvs_rel_l2(eo, ref1, N);
        const double ev = mvs_rel_l2(vo, ref2, 6u);
        const int ok = isfinite(ef) && isfinite(ee) && isfinite(ev) &&
                       ef < 1e-4 && ee < 1e-4 && ev < 2e-4;
        snprintf(msg, msz, "F=%.3g E=%.3g W=%.3g", ef, ee, ev);
        return ok;
    }
    case MVS_XRD: {
        const size_t Q = st->d_xrd.n_q;
        const float *io = (side == VS_OURS)
                              ? (const float *)st->m_out0.contents
                              : (mvs_is_mpsg(c) ? (const float *)st->mg_out0.contents
                                                : st->b_out0);
        const double ei = mvs_rel_l2(io, ref0, Q);
        const int ok = isfinite(ei) && ei < 5e-4;
        snprintf(msg, msz, "I_rel=%.3g", ei);
        return ok;
    }
    }
    return 0;
}

static bm_status mat_vs_sample(void *state, int side, uint32_t calls,
                               uint64_t *ns)
{
    BmMatVsState *st = (__bridge BmMatVsState *)state;
    const uint64_t t0 = bm_cpu_now_ns();
    for (uint32_t i = 0u; i < calls; i++) {
        bm_status s = (side == VS_OURS) ? run_ours_once(st)
                                        : run_base_cand(st, st->base_cand);
        if (s != BM_OK) return s;
    }
    *ns = bm_cpu_now_ns() - t0;
    return BM_OK;
}

static void mat_vs_release(void *state)
{
    if (state != NULL) {
        (void)(__bridge_transfer BmMatVsState *)state;
    }
}

static void mvs_make_rot(double a, double b, double g, float r[9])
{
    const double ca = cos(a), sa = sin(a), cb = cos(b), sb = sin(b),
                 cg = cos(g), sg = sin(g);
    r[0] = (float)(ca * cb);
    r[1] = (float)(ca * sb * sg - sa * cg);
    r[2] = (float)(ca * sb * cg + sa * sg);
    r[3] = (float)(sa * cb);
    r[4] = (float)(sa * sb * sg + ca * cg);
    r[5] = (float)(sa * sb * cg - ca * sg);
    r[6] = (float)(-sb);
    r[7] = (float)(cb * sg);
    r[8] = (float)(cb * cg);
}

// ---------------------------------------------------------------------------
// Public Prepare Entry Point (Strict CLI Bounds, 6 GiB Cap, OOM-Safe ARC)
// ---------------------------------------------------------------------------

bm_status vs_mat_prepare(const vs_request *request, vs_pair *pair,
                         char *message, size_t message_size)
{
    if (request == NULL || pair == NULL || request->name == NULL) {
        snprintf(message, message_size, "null request or pair");
        return BM_ERR_ARG;
    }
    memset(pair, 0, sizeof *pair);

    mvs_case kind;
    int need_dims = 0;
    bm_mat_mode ours_mode = BM_MAT_HETERO;
    if (strcmp(request->name, "gpu.mat.cahn_hilliard.f32") == 0) {
        kind = MVS_CH; need_dims = 3; ours_mode = BM_MAT_GPU;
    } else if (strcmp(request->name, "gpu.mat.allen_cahn.f32") == 0) {
        kind = MVS_AC; need_dims = 4; ours_mode = BM_MAT_GPU;
    } else if (strcmp(request->name, "gpu.mat.fft_homog.f32") == 0) {
        kind = MVS_HOMOG; need_dims = 3; ours_mode = BM_MAT_GPU;
    } else if (strcmp(request->name, "mat.hetero.crystal_plast.f32") == 0) {
        kind = MVS_CP; need_dims = 2; ours_mode = BM_MAT_HETERO;
    } else if (strcmp(request->name, "mat.hetero.eam.f32") == 0) {
        kind = MVS_EAM; need_dims = 1; ours_mode = BM_MAT_HETERO;
    } else if (strcmp(request->name, "mat.hetero.debye_xrd.f32") == 0) {
        kind = MVS_XRD; need_dims = 2; ours_mode = BM_MAT_HETERO;
    } else {
        snprintf(message, message_size, "unknown mat case %s", request->name);
        return BM_ERR_ARG;
    }
    if (request->dim_count != need_dims) {
        snprintf(message, message_size, "%s expects %d dimensions, got %d",
                 request->name, need_dims, request->dim_count);
        return BM_ERR_ARG;
    }
    for (int i = 0; i < need_dims; i++) {
        if (request->dims[i] == 0u ||
            request->dims[i] > (uint64_t)UINT32_MAX - 1u) {
            snprintf(message, message_size, "%s dimension %d out of range",
                     request->name, i);
            return BM_ERR_RANGE;
        }
    }

    @autoreleasepool {
        bm_status ms = open_mvs_metal(message, message_size);
        if (ms != BM_OK) return ms;

        BmMatVsState *st = [[BmMatVsState alloc] init];
        if (!st) {
            snprintf(message, message_size, "out of memory");
            return BM_ERR_MEMORY;
        }
        st->kind = kind;
        st->q_gcd = dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);

        ms = bm_gpu_mat_create((__bridge void *)g_mvs_dev,
                               (__bridge void *)g_mvs_queue, ours_mode,
                               &st->ours_ctx, message, message_size);
        if (ms != BM_OK) return ms;

        float *ref0 = NULL, *ref1 = NULL, *ref2 = NULL;
        double bytes = 0.0, flops = 0.0;
        mvs_cand cands[12];
        int ncands = 0;
        uint64_t seed = 0x5174c0de12345678ull ^ ((uint64_t)kind << 32);

        if (kind == MVS_CH) {
            const uint32_t H = (uint32_t)request->dims[0];
            const uint32_t W = (uint32_t)request->dims[1];
            const uint32_t S = (uint32_t)request->dims[2];
            if (!mvs_is_pow2(H) || !mvs_is_pow2(W) ||
                H < BM_MAT_MIN_FFT_2D || H > BM_MAT_MAX_FFT_2D ||
                W < BM_MAT_MIN_FFT_2D || W > BM_MAT_MAX_FFT_2D ||
                S > BM_MAT_MAX_STEPS) {
                snprintf(message, message_size, "Cahn-Hilliard dims out of limits");
                return BM_ERR_RANGE;
            }
            const uint64_t nv = (uint64_t)H * W;
            const uint64_t nxh = (W >> 1u) + 1u;
            const uint64_t nsp = (uint64_t)H * nxh;
            // Include GPU scratch (3 * nsp * 8) + MPSGraph + CPU buffers
            const uint64_t est = nv * 36ull + nsp * 88ull;
            if (nv * 4ull > (uint64_t)UINT32_MAX ||
                nsp * 8ull > (uint64_t)UINT32_MAX || est > MVS_MAX_MEM_BYTES) {
                snprintf(message, message_size, "Cahn-Hilliard exceeds 6 GiB cap");
                return BM_ERR_RANGE;
            }
            st->d_ch = bm_mat_ch_desc_default(1u, 1u, H, W, S, BM_MAT_CH_ASYM_01);
            st->vdsp_fft = vDSP_create_fftsetup(
                mvs_ilog2(H > W ? H : W), kFFTRadix2);
            st->tw_x_re = (float *)malloc((size_t)W * 4u);
            st->tw_x_im = (float *)malloc((size_t)W * 4u);
            st->tw_y_re = (float *)malloc((size_t)H * 4u);
            st->tw_y_im = (float *)malloc((size_t)H * 4u);
            st->b_in0  = (float *)malloc((size_t)nv * 4u);
            st->b_out0 = (float *)malloc((size_t)nv * 4u);
            st->w0 = (float *)malloc((size_t)nv * 4u);
            st->w1 = (float *)malloc((size_t)nsp * 4u);
            st->w2 = (float *)malloc((size_t)nsp * 4u);
            st->w3 = (float *)malloc((size_t)nsp * 4u);
            st->w4 = (float *)malloc((size_t)nsp * 4u);
            st->w6 = (float *)malloc((size_t)MVS_PARTS * W * 4u);
            st->w7 = (float *)malloc((size_t)MVS_PARTS * W * 4u);
            st->w8 = (float *)malloc((size_t)MVS_PARTS * H * 4u);
            st->w9 = (float *)malloc((size_t)MVS_PARTS * H * 4u);
            st->w10 = (float *)malloc((size_t)nsp * 4u);
            st->w11 = (float *)malloc((size_t)nsp * 4u);
            if (!st->vdsp_fft || !st->tw_x_re || !st->tw_x_im || !st->tw_y_re ||
                !st->tw_y_im || !st->b_in0 || !st->b_out0 || !st->w0 || !st->w1 ||
                !st->w2 || !st->w3 || !st->w4 || !st->w6 || !st->w7 || !st->w8 ||
                !st->w9 || !st->w10 || !st->w11) {
                snprintf(message, message_size, "out of memory");
                return BM_ERR_MEMORY;
            }
            mvs_init_tw(W, st->tw_x_re, st->tw_x_im);
            mvs_init_tw(H, st->tw_y_re, st->tw_y_im);
            for (uint64_t i = 0ull; i < nv; i++) {
                st->b_in0[i] = 0.5f + 0.08f * (float)(2.0 * mvs_u01(&seed) - 1.0);
            }
            const double dkx = MVS_TWO_PI / ((double)W * st->d_ch.dx);
            const double dky = MVS_TWO_PI / ((double)H * st->d_ch.dy);
            const double dtM = (double)st->d_ch.dt * st->d_ch.mobility;
            for (uint32_t y = 0u; y < H; y++) {
                const int ky_i = (y <= (H >> 1u)) ? (int)y : (int)y - (int)H;
                const double ky = dky * (double)ky_i;
                for (uint32_t x = 0u; x < nxh; x++) {
                    const double kx = dkx * (double)x;
                    const double k2 = kx * kx + ky * ky;
                    const double den = 1.0 + dtM * (st->d_ch.kappa * k2 * k2 + st->d_ch.s_stab * k2);
                    const size_t o = (size_t)y * nxh + x;
                    st->w10[o] = (float)((1.0 + dtM * st->d_ch.s_stab * k2) / den);
                    st->w11[o] = (float)((dtM * k2) / den);
                }
            }

            st->m_in0 = new_mvs_sh(nv * 4ull);
            st->m_out0 = new_mvs_sh(nv * 4ull);
            st->mg_in0 = new_mvs_sh(nv * 4ull);
            st->mg_a0 = new_mvs_sh(nv * 4ull);
            st->mg_out0 = new_mvs_sh(nv * 4ull);
            st->mg_a1 = new_mvs_sh(nsp * 8ull);
            st->mg_b1 = new_mvs_sh(nsp * 8ull);
            if (!st->m_in0 || !st->m_out0 || !st->mg_in0 || !st->mg_a0 ||
                !st->mg_out0 || !st->mg_a1 || !st->mg_b1) {
                snprintf(message, message_size, "Metal buffer allocation failed");
                return BM_ERR_METAL;
            }
            memcpy(st->m_in0.contents, st->b_in0, (size_t)nv * 4u);
            memcpy(st->mg_in0.contents, st->b_in0, (size_t)nv * 4u);
            build_ch_mpsgraphs(st);

            // Reference from Accelerate vDSP baseline
            base_ch_run_cpu(st, 1);
            ref0 = (float *)malloc((size_t)nv * 4u);
            if (!ref0) { snprintf(message, message_size, "out of memory"); return BM_ERR_MEMORY; }
            memcpy(ref0, st->b_out0, (size_t)nv * 4u);

            const double loghw = log2((double)H) + log2((double)W);
            bytes = (double)(S + 1u) * (double)nv * 8.0;
            flops = (double)(2u * S + 1u) * 2.5 * (double)nv * loghw + 12.0 * (double)S * (double)nv;
            cands[ncands++] = MC_GCD10;
            cands[ncands++] = MC_VDSP;
            cands[ncands++] = MC_MG_EX1;
            cands[ncands++] = MC_MG_EX1_EV;
            cands[ncands++] = MC_MG_EX0;
            cands[ncands++] = MC_MG_EX0_EV;
            cands[ncands++] = MC_MG_L1;
            cands[ncands++] = MC_MG_L1_EV;
            cands[ncands++] = MC_MG_L0;
            cands[ncands++] = MC_MG_L0_EV;
        } else if (kind == MVS_AC) {
            const uint32_t H = (uint32_t)request->dims[0];
            const uint32_t W = (uint32_t)request->dims[1];
            const uint32_t P = (uint32_t)request->dims[2];
            const uint32_t S = (uint32_t)request->dims[3];
            if (H < BM_MAT_MIN_AC_DIM || H > BM_MAT_MAX_AC_DIM ||
                W < BM_MAT_MIN_AC_DIM || W > BM_MAT_MAX_AC_DIM ||
                P > BM_MAT_MAX_ORDERS || S > BM_MAT_MAX_STEPS) {
                snprintf(message, message_size, "Allen-Cahn dims out of limits");
                return BM_ERR_RANGE;
            }
            const uint64_t tot = (uint64_t)P * H * W;
            const uint64_t est = tot * 36ull; // ours(3) + cpu(3) + mpsg(3)
            if (tot * 4ull > (uint64_t)UINT32_MAX || est > MVS_MAX_MEM_BYTES) {
                snprintf(message, message_size, "Allen-Cahn exceeds 6 GiB cap");
                return BM_ERR_RANGE;
            }
            st->d_ac = bm_mat_ac_desc_default(1u, H, W, P, S);
            st->b_in0  = (float *)malloc((size_t)tot * 4u);
            st->b_out0 = (float *)malloc((size_t)tot * 4u);
            st->w0     = (float *)malloc((size_t)tot * 4u);
            st->w1     = (float *)malloc((size_t)MVS_PARTS * W * 4u);
            if (!st->b_in0 || !st->b_out0 || !st->w0 || !st->w1) {
                snprintf(message, message_size, "out of memory");
                return BM_ERR_MEMORY;
            }
            for (uint64_t i = 0ull; i < tot; i++) {
                st->b_in0[i] = (float)(0.45 * mvs_u01(&seed));
            }
            st->m_in0 = new_mvs_sh(tot * 4ull);
            st->m_out0 = new_mvs_sh(tot * 4ull);
            st->mg_in0 = new_mvs_sh(tot * 4ull);
            st->mg_a0 = new_mvs_sh(tot * 4ull);
            st->mg_out0 = new_mvs_sh(tot * 4ull);
            if (!st->m_in0 || !st->m_out0 || !st->mg_in0 || !st->mg_a0 || !st->mg_out0) {
                snprintf(message, message_size, "Metal buffer allocation failed");
                return BM_ERR_METAL;
            }
            memcpy(st->m_in0.contents, st->b_in0, (size_t)tot * 4u);
            memcpy(st->mg_in0.contents, st->b_in0, (size_t)tot * 4u);
            build_ac_mpsgraphs(st);

            base_ac_run_gcd(st);
            ref0 = (float *)malloc((size_t)tot * 4u);
            if (!ref0) { snprintf(message, message_size, "out of memory"); return BM_ERR_MEMORY; }
            memcpy(ref0, st->b_out0, (size_t)tot * 4u);

            bytes = (double)S * (double)tot * 8.0;
            flops = (double)S * (double)tot * 18.0;
            cands[ncands++] = MC_GCD10;
            cands[ncands++] = MC_MG_EX1;
            cands[ncands++] = MC_MG_EX1_EV;
            cands[ncands++] = MC_MG_EX0;
            cands[ncands++] = MC_MG_EX0_EV;
            cands[ncands++] = MC_MG_L1;
            cands[ncands++] = MC_MG_L1_EV;
            cands[ncands++] = MC_MG_L0;
            cands[ncands++] = MC_MG_L0_EV;
        } else if (kind == MVS_HOMOG) {
            const uint32_t H = (uint32_t)request->dims[0];
            const uint32_t W = (uint32_t)request->dims[1];
            const uint32_t IT = (uint32_t)request->dims[2];
            if (!mvs_is_pow2(H) || !mvs_is_pow2(W) ||
                H < BM_MAT_MIN_FFT_2D || H > BM_MAT_MAX_FFT_2D ||
                W < BM_MAT_MIN_FFT_2D || W > BM_MAT_MAX_FFT_2D ||
                IT > BM_MAT_MAX_HOMOG_ITERS) {
                snprintf(message, message_size, "FFT homog dims out of limits");
                return BM_ERR_RANGE;
            }
            const uint64_t nv = (uint64_t)H * W;
            const uint64_t nxh = (W >> 1u) + 1u;
            const uint64_t nsp = (uint64_t)H * nxh;
            // Include GPU scratch + MPSGraph + CPU workspaces
            const uint64_t est = nv * 220ull + nsp * 80ull;
            if (3ull * nv * 4ull > (uint64_t)UINT32_MAX ||
                3ull * nsp * 8ull > (uint64_t)UINT32_MAX ||
                est > MVS_MAX_MEM_BYTES) {
                snprintf(message, message_size, "FFT homog exceeds 6 GiB cap");
                return BM_ERR_RANGE;
            }
            st->d_hom = bm_mat_homog_desc_default(1u, H, W, IT, BM_MAT_HOMOG_CG);
            st->d_hom.macro_strain[0] = 0.01f;
            st->d_hom.macro_strain[1] = -0.003f;
            st->d_hom.macro_strain[2] = 0.004f;
            st->d_hom.lambda0 = 40.0f;
            st->d_hom.mu0 = 20.0f;

            st->vdsp_fft = vDSP_create_fftsetup(
                mvs_ilog2(H > W ? H : W), kFFTRadix2);
            st->tw_x_re = (float *)malloc((size_t)W * 4u);
            st->tw_x_im = (float *)malloc((size_t)W * 4u);
            st->tw_y_re = (float *)malloc((size_t)H * 4u);
            st->tw_y_im = (float *)malloc((size_t)H * 4u);
            st->b_in0  = (float *)malloc((size_t)nv * 4u);
            st->b_in1  = (float *)malloc((size_t)nv * 4u);
            st->b_out0 = (float *)malloc((size_t)3u * nv * 4u);
            st->b_out1 = (float *)malloc(6u * 4u);
            st->w0 = (float *)malloc((size_t)3u * nsp * 4u);
            st->w1 = (float *)malloc((size_t)3u * nsp * 4u);
            st->w2 = (float *)malloc((size_t)3u * nv * 4u);
            st->w3 = (float *)malloc((size_t)3u * nv * 4u);
            st->w4 = (float *)malloc((size_t)3u * nv * 4u);
            st->w5 = (float *)malloc((size_t)3u * nv * 4u);
            st->w6 = (float *)malloc((size_t)MVS_PARTS * W * 4u);
            st->w7 = (float *)malloc((size_t)MVS_PARTS * W * 4u);
            st->w8 = (float *)malloc((size_t)MVS_PARTS * H * 4u);
            st->w9 = (float *)malloc((size_t)MVS_PARTS * H * 4u);
            st->w10 = (float *)malloc((size_t)nsp * 4u);
            st->w11 = (float *)malloc((size_t)nsp * 4u);
            if (!st->vdsp_fft || !st->tw_x_re || !st->tw_x_im || !st->tw_y_re ||
                !st->tw_y_im || !st->b_in0 || !st->b_in1 || !st->b_out0 ||
                !st->b_out1 || !st->w0 || !st->w1 || !st->w2 || !st->w3 ||
                !st->w4 || !st->w5 || !st->w6 || !st->w7 || !st->w8 || !st->w9 ||
                !st->w10 || !st->w11) {
                snprintf(message, message_size, "out of memory");
                return BM_ERR_MEMORY;
            }
            mvs_init_tw(W, st->tw_x_re, st->tw_x_im);
            mvs_init_tw(H, st->tw_y_re, st->tw_y_im);
            // 2-phase fiber-reinforced periodic composite (3:1 contrast)
            const double cx = 0.5 * (double)W, cy = 0.5 * (double)H;
            const double rad2 = 0.08 * (double)W * (double)H;
            for (uint32_t y = 0u; y < H; y++) {
                for (uint32_t x = 0u; x < W; x++) {
                    const double dx = (double)x - cx, dy = (double)y - cy;
                    const int stiff = (dx * dx + dy * dy < rad2) ||
                                      ((x < W / 5u) && (y < H / 5u));
                    const size_t i = (size_t)y * W + x;
                    st->b_in0[i] = stiff ? 60.0f : 20.0f;
                    st->b_in1[i] = stiff ? 30.0f : 10.0f;
                }
            }
            const double dkx = MVS_TWO_PI / ((double)W * st->d_hom.dx);
            const double dky = MVS_TWO_PI / ((double)H * st->d_hom.dy);
            for (uint32_t y = 0u; y < H; y++) {
                const double ky = (y == (H >> 1u))
                                      ? 0.0
                                      : dky * (double)((y < (H >> 1u)) ? (int)y : (int)y - (int)H);
                for (uint32_t x = 0u; x < nxh; x++) {
                    const double kx = (x == (W >> 1u)) ? 0.0 : dkx * (double)x;
                    const double k2 = kx * kx + ky * ky;
                    const size_t o = (size_t)y * nxh + x;
                    if (k2 > 0.0) {
                        const double inv_k = 1.0 / sqrt(k2);
                        st->w10[o] = (float)(kx * inv_k);
                        st->w11[o] = (float)(ky * inv_k);
                    } else {
                        st->w10[o] = 0.0f;
                        st->w11[o] = 0.0f;
                    }
                }
            }

            st->m_in0 = new_mvs_sh(nv * 4ull);
            st->m_in1 = new_mvs_sh(nv * 4ull);
            st->m_out0 = new_mvs_sh(3ull * nv * 4ull);
            st->m_out1 = new_mvs_sh(24ull);
            st->mg_in0 = new_mvs_sh(nv * 4ull);
            st->mg_in1 = new_mvs_sh(nv * 4ull);
            st->mg_a0 = new_mvs_sh(3ull * nv * 4ull);
            st->mg_out0 = new_mvs_sh(3ull * nv * 4ull);
            st->mg_a1 = new_mvs_sh(3ull * nv * 4ull);
            st->mg_b1 = new_mvs_sh(3ull * nv * 4ull);
            st->mg_a2 = new_mvs_sh(3ull * nv * 4ull);
            st->mg_b2 = new_mvs_sh(3ull * nv * 4ull);
            st->mg_a3 = new_mvs_sh(16ull);
            st->mg_b3 = new_mvs_sh(16ull);
            st->mg_out1 = new_mvs_sh(24ull);
            if (!st->m_in0 || !st->m_in1 || !st->m_out0 || !st->m_out1 ||
                !st->mg_in0 || !st->mg_in1 || !st->mg_a0 || !st->mg_out0 ||
                !st->mg_a1 || !st->mg_b1 || !st->mg_a2 || !st->mg_b2 ||
                !st->mg_a3 || !st->mg_b3 || !st->mg_out1) {
                snprintf(message, message_size, "Metal buffer allocation failed");
                return BM_ERR_METAL;
            }
            memcpy(st->m_in0.contents, st->b_in0, (size_t)nv * 4u);
            memcpy(st->m_in1.contents, st->b_in1, (size_t)nv * 4u);
            memcpy(st->mg_in0.contents, st->b_in0, (size_t)nv * 4u);
            memcpy(st->mg_in1.contents, st->b_in1, (size_t)nv * 4u);
            build_hom_mpsgraphs(st);

            base_hom_run_cpu(st, 1);
            ref0 = (float *)malloc((size_t)3u * nv * 4u);
            ref1 = (float *)malloc(6u * 4u);
            if (!ref0 || !ref1) {
                free(ref0); free(ref1);
                snprintf(message, message_size, "out of memory");
                return BM_ERR_MEMORY;
            }
            memcpy(ref0, st->b_out0, (size_t)3u * nv * 4u);
            memcpy(ref1, st->b_out1, 6u * 4u);

            const double loghw = log2((double)H) + log2((double)W);
            bytes = (double)(IT + 1u) * (double)nv * 48.0;
            flops = (double)(IT + 1u) * (15.0 * (double)nv * loghw + 60.0 * (double)nv);
            cands[ncands++] = MC_GCD10;
            cands[ncands++] = MC_VDSP;
            cands[ncands++] = MC_MG_EX1;
            cands[ncands++] = MC_MG_EX1_EV;
            cands[ncands++] = MC_MG_EX0;
            cands[ncands++] = MC_MG_EX0_EV;
            cands[ncands++] = MC_MG_L1;
            cands[ncands++] = MC_MG_L1_EV;
            cands[ncands++] = MC_MG_L0;
            cands[ncands++] = MC_MG_L0_EV;
        } else if (kind == MVS_CP) {
            const uint32_t B = (uint32_t)request->dims[0];
            const uint32_t S = (uint32_t)request->dims[1];
            if (B > BM_MAT_MAX_GRAINS || S > BM_MAT_MAX_STEPS) {
                snprintf(message, message_size, "crystal plasticity dims out of limits");
                return BM_ERR_RANGE;
            }
            const uint64_t est = (uint64_t)B * 600ull;
            if ((uint64_t)B * 12ull * 4ull > (uint64_t)UINT32_MAX ||
                est > MVS_MAX_MEM_BYTES) {
                snprintf(message, message_size, "crystal plasticity exceeds 6 GiB cap");
                return BM_ERR_RANGE;
            }
            st->d_cp = bm_mat_cp_desc_default(B, S, BM_MAT_CP_FCC);
            st->d_cp.dt = 1e-3f;
            st->d_cp.rate_sens_m = 0.1f;

            st->b_in0  = (float *)malloc((size_t)B * 9u * 4u);
            st->b_in1  = (float *)malloc((size_t)B * 12u * 4u);
            st->b_in2  = (float *)malloc((size_t)B * 9u * 4u);
            st->b_out0 = (float *)malloc((size_t)B * 9u * 4u);
            st->b_out1 = (float *)malloc((size_t)B * 12u * 4u);
            st->b_out2 = (float *)malloc((size_t)B * 6u * 4u);
            st->b_out3 = (float *)malloc((size_t)B * 6u * 4u);
            if (!st->b_in0 || !st->b_in1 || !st->b_in2 || !st->b_out0 ||
                !st->b_out1 || !st->b_out2 || !st->b_out3) {
                snprintf(message, message_size, "out of memory");
                return BM_ERR_MEMORY;
            }
            for (uint32_t b = 0u; b < B; b++) {
                mvs_make_rot(mvs_u01(&seed) * 6.0, mvs_u01(&seed) * 3.0,
                             mvs_u01(&seed) * 6.0, st->b_in0 + (size_t)b * 9u);
                for (int a = 0; a < 12; a++) {
                    st->b_in1[(size_t)b * 12u + a] = 45.0f + 5.0f * (float)mvs_u01(&seed);
                }
                const float ed = 0.05f + 0.02f * (float)mvs_u01(&seed);
                const float sh = 0.02f * (float)(2.0 * mvs_u01(&seed) - 1.0);
                const float sp = 0.05f * (float)(2.0 * mvs_u01(&seed) - 1.0);
                float *v = st->b_in2 + (size_t)b * 9u;
                v[0] = ed; v[1] = sh - sp; v[2] = 0.005f;
                v[3] = sh + sp; v[4] = -0.5f * ed; v[5] = -0.005f;
                v[6] = -0.005f; v[7] = 0.005f; v[8] = -0.5f * ed;
            }
            st->m_in0  = new_mvs_sh((uint64_t)B * 9ull * 4ull);
            st->m_in1  = new_mvs_sh((uint64_t)B * 12ull * 4ull);
            st->m_in2  = new_mvs_sh((uint64_t)B * 9ull * 4ull);
            st->m_out0 = new_mvs_sh((uint64_t)B * 9ull * 4ull);
            st->m_out1 = new_mvs_sh((uint64_t)B * 12ull * 4ull);
            st->m_out2 = new_mvs_sh((uint64_t)B * 6ull * 4ull);
            st->m_out3 = new_mvs_sh((uint64_t)B * 6ull * 4ull);
            if (!st->m_in0 || !st->m_in1 || !st->m_in2 || !st->m_out0 ||
                !st->m_out1 || !st->m_out2 || !st->m_out3) {
                snprintf(message, message_size, "Metal buffer allocation failed");
                return BM_ERR_METAL;
            }
            memcpy(st->m_in0.contents, st->b_in0, (size_t)B * 9u * 4u);
            memcpy(st->m_in1.contents, st->b_in1, (size_t)B * 12u * 4u);
            memcpy(st->m_in2.contents, st->b_in2, (size_t)B * 9u * 4u);

            base_cp_run_cpu(st, 0);
            ref0 = (float *)malloc((size_t)B * 9u * 4u);
            ref1 = (float *)malloc((size_t)B * 12u * 4u);
            ref2 = (float *)malloc((size_t)B * 6u * 4u);
            if (!ref0 || !ref1 || !ref2) {
                free(ref0); free(ref1); free(ref2);
                snprintf(message, message_size, "out of memory");
                return BM_ERR_MEMORY;
            }
            memcpy(ref0, st->b_out0, (size_t)B * 9u * 4u);
            memcpy(ref1, st->b_out1, (size_t)B * 12u * 4u);
            memcpy(ref2, st->b_out2, (size_t)B * 6u * 4u);

            bytes = (double)B * (30.0 + 33.0) * 4.0;
            flops = (double)B * (double)S * 820.0;
            cands[ncands++] = MC_GCD10;
            cands[ncands++] = MC_VFORCE;
        } else if (kind == MVS_EAM) {
            const uint32_t N = (uint32_t)request->dims[0];
            if (N < 8u || N > BM_MAT_MAX_ATOMS) {
                snprintf(message, message_size, "EAM N out of limits");
                return BM_ERR_RANGE;
            }
            const uint64_t est = (uint64_t)N * 200ull + (65536ull * 32ull);
            if ((uint64_t)N * 12ull > (uint64_t)UINT32_MAX ||
                est > MVS_MAX_MEM_BYTES) {
                snprintf(message, message_size, "EAM exceeds 6 GiB cap");
                return BM_ERR_RANGE;
            }
            // Construct realistic FCC Cu supercell with 4*nx*ny*nz >= N and box >= 3*r_cut
            const double a = 3.615;
            uint32_t cx = (uint32_t)ceil(cbrt((double)N / 4.0));
            if (cx < 4u) cx = 4u;
            uint32_t cy = cx, cz = cx;
            while (4ull * cx * cy * cz < N) cx++;
            const uint32_t nr = 512u, nrho = 512u;
            st->d_eam = bm_mat_eam_desc_default(N, nr, nrho, (float)(cx * a), 4.6f, 20.0f);
            st->d_eam.box_x = (float)(cx * a);
            st->d_eam.box_y = (float)(cy * a);
            st->d_eam.box_z = (float)(cz * a);

            uint32_t ncx = (uint32_t)(st->d_eam.box_x / st->d_eam.r_cut);
            uint32_t ncy = (uint32_t)(st->d_eam.box_y / st->d_eam.r_cut);
            uint32_t ncz = (uint32_t)(st->d_eam.box_z / st->d_eam.r_cut);
            if (ncx < 3u) ncx = 3u; if (ncx > 64u) ncx = 64u;
            if (ncy < 3u) ncy = 3u; if (ncy > 64u) ncy = 64u;
            if (ncz < 3u) ncz = 3u; if (ncz > 64u) ncz = 64u;
            const uint32_t ncells = ncx * ncy * ncz;

            st->b_in0  = (float *)malloc((size_t)N * 3u * 4u);
            st->b_in1  = (float *)malloc((size_t)nr * 4u);
            st->b_in2  = (float *)malloc((size_t)nr * 4u);
            st->b_in3  = (float *)malloc((size_t)nrho * 4u);
            st->b_out0 = (float *)malloc((size_t)N * 3u * 4u);
            st->b_out1 = (float *)malloc((size_t)N * 4u);
            st->b_out2 = (float *)malloc(6u * 4u);
            st->w0 = (float *)malloc((size_t)(nr - 1u) * 4u * 4u);
            st->w1 = (float *)malloc((size_t)(nr - 1u) * 4u * 4u);
            st->w2 = (float *)malloc((size_t)(nrho - 1u) * 4u * 4u);
            st->w3 = (float *)malloc((size_t)N * 4u);
            st->w4 = (float *)malloc((size_t)N * 4u);
            st->w5 = (float *)malloc((size_t)N * 4u);
            st->w6 = (float *)malloc((size_t)N * 4u);
            st->w7 = (float *)malloc((size_t)N * 4u);
            st->w8 = (float *)malloc((size_t)N * 4u);
            st->w9 = (float *)malloc((size_t)N * 4u);
            st->w10 = (float *)malloc((size_t)N * 4u);
            st->wu0 = (uint32_t *)malloc((size_t)N * 4u);
            st->wu1 = (uint32_t *)malloc((size_t)(ncells + 1u) * 4u);
            st->wu2 = (uint32_t *)malloc((size_t)ncells * 4u);
            st->wu3 = (uint32_t *)malloc((size_t)N * 4u);
            if (!st->b_in0 || !st->b_in1 || !st->b_in2 || !st->b_in3 ||
                !st->b_out0 || !st->b_out1 || !st->b_out2 || !st->w0 || !st->w1 ||
                !st->w2 || !st->w3 || !st->w4 || !st->w5 || !st->w6 || !st->w7 ||
                !st->w8 || !st->w9 || !st->w10 || !st->wu0 || !st->wu1 ||
                !st->wu2 || !st->wu3) {
                snprintf(message, message_size, "out of memory");
                return BM_ERR_MEMORY;
            }
            // Build Cu-like smooth EAM tables
            for (uint32_t k = 0u; k < nr; k++) {
                const double r = (double)st->d_eam.r_cut * (double)k / (double)(nr - 1u);
                const double u = 1.0 - r / (double)st->d_eam.r_cut;
                const double sw = u * u * u * u;
                const double rr = r < 1.0 ? 1.0 : r;
                st->b_in1[k] = (float)(1.8 * exp(-1.6 * (rr - 2.55)) * sw -
                                       0.35 * exp(-0.8 * (rr - 2.55)) * sw);
                st->b_in2[k] = (float)(1.2 * exp(-1.1 * (rr - 2.55)) * sw);
            }
            st->b_in1[nr - 1u] = 0.0f;
            st->b_in2[nr - 1u] = 0.0f;
            for (uint32_t k = 0u; k < nrho; k++) {
                const double rh = (double)st->d_eam.rho_max * (double)k / (double)(nrho - 1u);
                st->b_in3[k] = (float)(-1.6 * sqrt(rh + 0.25) + 0.04 * rh * rh);
            }
            static const double bas[4][3] = {
                {0.0, 0.0, 0.0}, {0.5, 0.5, 0.0}, {0.5, 0.0, 0.5}, {0.0, 0.5, 0.5}};
            uint32_t placed = 0u;
            for (uint32_t iz = 0u; iz < cz && placed < N; iz++) {
                for (uint32_t iy = 0u; iy < cy && placed < N; iy++) {
                    for (uint32_t ix = 0u; ix < cx && placed < N; ix++) {
                        for (int b = 0; b < 4 && placed < N; b++) {
                            st->b_in0[placed * 3u + 0u] = (float)(((double)ix + bas[b][0]) * a + 0.14 * (2.0 * mvs_u01(&seed) - 1.0));
                            st->b_in0[placed * 3u + 1u] = (float)(((double)iy + bas[b][1]) * a + 0.14 * (2.0 * mvs_u01(&seed) - 1.0));
                            st->b_in0[placed * 3u + 2u] = (float)(((double)iz + bas[b][2]) * a + 0.14 * (2.0 * mvs_u01(&seed) - 1.0));
                            placed++;
                        }
                    }
                }
            }

            st->m_in0  = new_mvs_sh((uint64_t)N * 3ull * 4ull);
            st->m_in1  = new_mvs_sh((uint64_t)nr * 4ull);
            st->m_in2  = new_mvs_sh((uint64_t)nr * 4ull);
            st->m_in3  = new_mvs_sh((uint64_t)nrho * 4ull);
            st->m_out0 = new_mvs_sh((uint64_t)N * 3ull * 4ull);
            st->m_out1 = new_mvs_sh((uint64_t)N * 4ull);
            st->m_out2 = new_mvs_sh(24ull);
            if (!st->m_in0 || !st->m_in1 || !st->m_in2 || !st->m_in3 ||
                !st->m_out0 || !st->m_out1 || !st->m_out2) {
                snprintf(message, message_size, "Metal buffer allocation failed");
                return BM_ERR_METAL;
            }
            memcpy(st->m_in0.contents, st->b_in0, (size_t)N * 3u * 4u);
            memcpy(st->m_in1.contents, st->b_in1, (size_t)nr * 4u);
            memcpy(st->m_in2.contents, st->b_in2, (size_t)nr * 4u);
            memcpy(st->m_in3.contents, st->b_in3, (size_t)nrho * 4u);

            base_eam_run_gcd(st);
            ref0 = (float *)malloc((size_t)N * 3u * 4u);
            ref1 = (float *)malloc((size_t)N * 4u);
            ref2 = (float *)malloc(6u * 4u);
            if (!ref0 || !ref1 || !ref2) {
                free(ref0); free(ref1); free(ref2);
                snprintf(message, message_size, "out of memory");
                return BM_ERR_MEMORY;
            }
            memcpy(ref0, st->b_out0, (size_t)N * 3u * 4u);
            memcpy(ref1, st->b_out1, (size_t)N * 4u);
            memcpy(ref2, st->b_out2, 6u * 4u);

            bytes = (double)N * 28.0;
            flops = (double)N * 42.0 * 48.0; // ~42 Cu neighbors, 2 passes
            cands[ncands++] = MC_GCD10;
        } else { // MVS_XRD
            const uint32_t N = (uint32_t)request->dims[0];
            const uint32_t Q = (uint32_t)request->dims[1];
            const uint32_t S = 2u, nb = 2048u;
            if (N < 2u || N > BM_MAT_MAX_XRD_ATOMS || Q > BM_MAT_MAX_XRD_Q) {
                snprintf(message, message_size, "Debye XRD dims out of limits");
                return BM_ERR_RANGE;
            }
            const uint32_t R = (N <= 2048u) ? N : 2048u;
            st->xrd_tile_r = R;
            const uint32_t n_tiles = (N + R - 1u) / R;
            const uint64_t hlen = 3ull * (nb + 1u);
            // Include MPSGraph tile working memory (~R*N*24 bytes) + CPU + GPU scratch
            const uint64_t est = (uint64_t)N * 64ull + (uint64_t)MVS_PARTS * N * 8ull +
                                 (uint64_t)R * N * 24ull + hlen * 128ull +
                                 (uint64_t)(nb + 1u) * Q * 8ull;
            if ((uint64_t)N * 12ull > (uint64_t)UINT32_MAX ||
                (uint64_t)R * N * 4ull > (uint64_t)UINT32_MAX ||
                est > MVS_MAX_MEM_BYTES) {
                snprintf(message, message_size, "Debye XRD exceeds 6 GiB cap");
                return BM_ERR_RANGE;
            }
            const double box_l = 3.615 * cbrt((double)N / 4.0);
            st->d_xrd = bm_mat_xrd_desc_default(N, S, Q, BM_MAT_XRD_HIST);
            st->d_xrd.n_bins = nb;
            st->d_xrd.r_max = (float)(1.8 * box_l);

            st->b_in0  = (float *)malloc((size_t)N * 3u * 4u);
            st->b_u0   = (uint32_t *)malloc((size_t)N * 4u);
            st->b_in1  = (float *)malloc((size_t)S * Q * 4u);
            st->b_in2  = (float *)malloc((size_t)Q * 4u);
            st->b_out0 = (float *)malloc((size_t)Q * 4u);
            st->w0 = (float *)malloc((size_t)MVS_PARTS * hlen * 4u);
            st->w1 = (float *)malloc((size_t)hlen * 4u);
            st->w2 = (float *)malloc((size_t)(nb + 1u) * Q * 4u);
            st->w3 = (float *)malloc((size_t)MVS_PARTS * N * 4u);
            st->w4 = (float *)malloc((size_t)MVS_PARTS * N * 4u);
            st->w5 = (float *)malloc((size_t)3u * Q * 4u);
            if (!st->b_in0 || !st->b_u0 || !st->b_in1 || !st->b_in2 ||
                !st->b_out0 || !st->w0 || !st->w1 || !st->w2 || !st->w3 ||
                !st->w4 || !st->w5) {
                snprintf(message, message_size, "out of memory");
                return BM_ERR_MEMORY;
            }
            for (uint32_t i = 0u; i < N; i++) {
                st->b_in0[i * 3u + 0u] = (float)(box_l * mvs_u01(&seed));
                st->b_in0[i * 3u + 1u] = (float)(box_l * mvs_u01(&seed));
                st->b_in0[i * 3u + 2u] = (float)(box_l * mvs_u01(&seed));
                st->b_u0[i] = i & 1u;
            }
            for (uint32_t k = 0u; k < Q; k++) {
                const float q = 0.04f * (float)k;
                st->b_in2[k] = q;
                st->b_in1[k] = (float)(29.0 * exp(-0.025 * q * q));
                st->b_in1[Q + k] = (float)(13.0 * exp(-0.020 * q * q));
            }
            const float dr = st->d_xrd.r_max / (float)nb;
            for (uint32_t b = 0u; b <= nb; b++) {
                const float r = (float)b * dr;
                for (uint32_t k = 0u; k < Q; k++) {
                    const float qr = st->b_in2[k] * r;
                    st->w2[(size_t)b * Q + k] =
                        fabsf(qr) < 1e-4f ? (1.0f - qr * qr * (1.0f / 6.0f)) : (sinf(qr) / qr);
                }
            }

            st->m_in0 = new_mvs_sh((uint64_t)N * 3ull * 4ull);
            st->m_in1 = new_mvs_sh((uint64_t)N * 4ull);
            st->m_in2 = new_mvs_sh((uint64_t)S * Q * 4ull);
            st->m_in3 = new_mvs_sh((uint64_t)Q * 4ull);
            st->m_out0 = new_mvs_sh((uint64_t)Q * 4ull);
            const uint64_t Np = (uint64_t)n_tiles * R;
            st->mg_in0 = new_mvs_sh(Np * 3ull * 4ull);
            st->mg_in1 = new_mvs_sh(Np * 4ull);
            st->mg_in2 = new_mvs_sh((uint64_t)N * 4ull);
            st->mg_a0  = new_mvs_sh(hlen * 4ull);
            st->mg_b0  = new_mvs_sh(hlen * 4ull);
            st->mg_out0 = new_mvs_sh((uint64_t)Q * 4ull);
            if (!st->m_in0 || !st->m_in1 || !st->m_in2 || !st->m_in3 ||
                !st->m_out0 || !st->mg_in0 || !st->mg_in1 || !st->mg_in2 ||
                !st->mg_a0 || !st->mg_b0 || !st->mg_out0) {
                snprintf(message, message_size, "Metal buffer allocation failed");
                return BM_ERR_METAL;
            }
            memcpy(st->m_in0.contents, st->b_in0, (size_t)N * 3u * 4u);
            memcpy(st->m_in1.contents, st->b_u0, (size_t)N * 4u);
            memcpy(st->m_in2.contents, st->b_in1, (size_t)S * Q * 4u);
            memcpy(st->m_in3.contents, st->b_in2, (size_t)Q * 4u);
            build_xrd_mpsgraphs(st);

            base_xrd_run_cpu(st, 0);
            ref0 = (float *)malloc((size_t)Q * 4u);
            if (!ref0) { snprintf(message, message_size, "out of memory"); return BM_ERR_MEMORY; }
            memcpy(ref0, st->b_out0, (size_t)Q * 4u);

            bytes = (double)N * 16.0 + (double)(S + 2u) * (double)Q * 4.0;
            flops = 0.5 * (double)N * (double)(N - 1u) * 14.0 +
                    6.0 * (double)(nb + 1u) * (double)Q;
            cands[ncands++] = MC_GCD10;
            cands[ncands++] = MC_BLAS_VF;
            cands[ncands++] = MC_MG_EX1;
            cands[ncands++] = MC_MG_EX1_EV;
            cands[ncands++] = MC_MG_EX0;
            cands[ncands++] = MC_MG_EX0_EV;
            cands[ncands++] = MC_MG_L1;
            cands[ncands++] = MC_MG_L1_EV;
            cands[ncands++] = MC_MG_L0;
            cands[ncands++] = MC_MG_L0_EV;
        }

        // Settle adaptive HETERO split and verify ours
        for (int i = 0; i < MVS_SETTLE_CALLS; i++) {
            ms = run_ours_once(st);
            if (ms != BM_OK) {
                snprintf(message, message_size, "ours failed with status %d", (int)ms);
                free(ref0); free(ref1); free(ref2);
                return ms;
            }
        }
        if (request->corrupt == VS_OURS) corrupt_side(st, VS_OURS, MC_GCD10);
        pair->check_pass[VS_OURS] =
            verify_side(st, VS_OURS, MC_GCD10, ref0, ref1, ref2,
                        pair->check[VS_OURS], sizeof pair->check[VS_OURS]);

        // Trial every baseline candidate, verify outputs, pick fastest via shown_4g
        mvs_cand best_cand = cands[0];
        double best_ns = DBL_MAX;
        int any_ok = 0;
        pair->trials[0] = '\0';
        for (int ci = 0; ci < ncands; ci++) {
            const mvs_cand c = cands[ci];
            bm_status cs = run_base_cand(st, c);
            char cmsg[160] = {0};
            int ok = (cs == BM_OK) &&
                     verify_side(st, VS_BASE, c, ref0, ref1, ref2, cmsg, sizeof cmsg);
            if (!ok) {
                mvs_add_trial(pair->trials, sizeof pair->trials,
                              mvs_cand_name(c), 0.0, 0);
                continue;
            }
            const uint64_t tw = bm_cpu_now_ns();
            while (bm_cpu_now_ns() - tw < MVS_TRIAL_WARM_NS) {
                if (run_base_cand(st, c) != BM_OK) { ok = 0; break; }
            }
            double ts[MVS_TRIAL_SAMPLES];
            for (int s = 0; s < MVS_TRIAL_SAMPLES && ok; s++) {
                const uint64_t t0 = bm_cpu_now_ns();
                if (run_base_cand(st, c) != BM_OK) { ok = 0; break; }
                ts[s] = (double)(bm_cpu_now_ns() - t0);
            }
            if (!ok) {
                mvs_add_trial(pair->trials, sizeof pair->trials,
                              mvs_cand_name(c), 0.0, 0);
                continue;
            }
            const double med = mvs_median_d(ts, MVS_TRIAL_SAMPLES);
            mvs_add_trial(pair->trials, sizeof pair->trials,
                          mvs_cand_name(c), med, 1);
            const double shown = mvs_shown_4g(med);
            if (shown < best_ns) {
                best_ns = shown;
                best_cand = c;
                any_ok = 1;
            }
        }

        st->base_cand = best_cand;
        snprintf(pair->base_call, sizeof pair->base_call, "%s",
                 mvs_cand_name(best_cand));
        if (any_ok) {
            (void)run_base_cand(st, best_cand);
            if (request->corrupt == VS_BASE) corrupt_side(st, VS_BASE, best_cand);
            pair->check_pass[VS_BASE] =
                verify_side(st, VS_BASE, best_cand, ref0, ref1, ref2,
                            pair->check[VS_BASE], sizeof pair->check[VS_BASE]);
        } else {
            pair->check_pass[VS_BASE] = 0;
            snprintf(pair->check[VS_BASE], sizeof pair->check[VS_BASE],
                     "no passing base candidate");
        }

        free(ref0); free(ref1); free(ref2);

        pair->state = (__bridge_retained void *)st;
        pair->sample = mat_vs_sample;
        pair->release = mat_vs_release;
        pair->bytes = bytes;
        pair->flops = flops;
        pair->calls = 1u;
        return BM_OK;
    }
}
