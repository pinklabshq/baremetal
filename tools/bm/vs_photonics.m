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

#include <baremetal/photonics.h>
#include <baremetal/status.h>
#include <baremetal/timing.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

#define PHVS_MAX_MEM_BYTES ((uint64_t)6u << 30)
#define PHVS_PARTS 10u
#define PHVS_TRIAL_SAMPLES 3
#define PHVS_TRIAL_WARM_NS 10000000ull
#define PHVS_SPIN_TIMEOUT_NS 60000000000ull

typedef enum phvs_case {
    PHVS_TMM = 0,
    PHVS_MODE = 1,
    PHVS_BPM = 2,
    PHVS_NLSE = 3,
    PHVS_PWE = 4,
    PHVS_CIRCUIT = 5,
} phvs_case;

typedef enum phvs_cand {
    PC_GCD10 = 0,
    PC_VDSP = 1,
    PC_VFORCE = 2,
    PC_LAPACK = 3,
    PC_MG_EX1 = 4,
    PC_MG_EX1_EV = 5,
    PC_MG_EX0 = 6,
    PC_MG_EX0_EV = 7,
    PC_MG_L1 = 8,
    PC_MG_L1_EV = 9,
    PC_MG_L0 = 10,
    PC_MG_L0_EV = 11,
} phvs_cand;

static const char *phvs_cand_name(phvs_cand c)
{
    switch (c) {
    case PC_GCD10: return "gcd10";
    case PC_VDSP: return "vdsp";
    case PC_VFORCE: return "vforce";
    case PC_LAPACK: return "lapack";
    case PC_MG_EX1: return "ex1";
    case PC_MG_EX1_EV: return "ex1.ev";
    case PC_MG_EX0: return "ex0";
    case PC_MG_EX0_EV: return "ex0.ev";
    case PC_MG_L1: return "l1";
    case PC_MG_L1_EV: return "l1.ev";
    case PC_MG_L0: return "l0";
    case PC_MG_L0_EV: return "l0.ev";
    }
    return "unk";
}

static int phvs_is_mpsg(phvs_cand c)
{
    return c >= PC_MG_EX1 && c <= PC_MG_L0_EV;
}

static id<MTLDevice> g_phvs_dev;
static id<MTLCommandQueue> g_phvs_q;
static id<MTLSharedEvent> g_phvs_ev;
static uint64_t g_phvs_sig;

static bm_status open_phvs_metal(char *message, size_t message_size)
{
    if (g_phvs_dev != nil) return BM_OK;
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
    g_phvs_dev = dev;
    g_phvs_q = q;
    g_phvs_ev = ev;
    return BM_OK;
}

static id<MTLBuffer> new_phvs_sh(uint64_t bytes)
{
    const uint64_t len = bytes > 64ull ? bytes : 64ull;
    if (len > (uint64_t)UINT32_MAX) return nil;
    return [g_phvs_dev newBufferWithLength:(NSUInteger)len
                                   options:MTLResourceStorageModeShared];
}

static inline bm_photonics_buf phvs_buf(id<MTLBuffer> b)
{
    return (bm_photonics_buf){(__bridge void *)b, 0u};
}

static inline bm_photonics_buf phvs_null_buf(void)
{
    return (bm_photonics_buf){NULL, 0u};
}

static bm_status wait_cb_phvs(id<MTLCommandBuffer> cb, int use_event)
{
    if (use_event) {
        const uint64_t sig = ++g_phvs_sig;
        [cb encodeSignalEvent:g_phvs_ev value:sig];
        [cb commit];
        const uint64_t t0 = bm_cpu_now_ns();
        while (g_phvs_ev.signaledValue < sig) {
            __asm__ volatile("yield");
            if (bm_cpu_now_ns() - t0 > PHVS_SPIN_TIMEOUT_NS) {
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

static uint64_t phvs_rng_next(uint64_t *st)
{
    uint64_t x = *st;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    *st = x;
    return x * 0x2545F4914F6CDD1Dull;
}

static float phvs_u01(uint64_t *st)
{
    return (float)((phvs_rng_next(st) >> 40) * (1.0 / 16777216.0));
}

static int phvs_cmp_d(const void *a, const void *b)
{
    const double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}

static double phvs_median_d(double *a, int n)
{
    qsort(a, (size_t)n, sizeof(double), phvs_cmp_d);
    return (n & 1) ? a[n / 2] : 0.5 * (a[n / 2 - 1] + a[n / 2]);
}

static double phvs_shown_4g(double ns)
{
    char buf[64];
    snprintf(buf, sizeof buf, "%.4g", ns);
    return strtod(buf, NULL);
}

static void phvs_add_trial(char *dst, size_t sz, const char *name, double ns,
                           int ok)
{
    const size_t cur = strlen(dst);
    if (cur + 1u >= sz) return;
    snprintf(dst + cur, sz - cur, "%s%s=%.4g", cur > 0u ? " " : "", name,
             (ok && isfinite(ns)) ? ns : INFINITY);
}

static double phvs_rel_l2(const float *a, const float *b, size_t n)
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

static double phvs_max_abs(const float *a, const float *b, size_t n)
{
    double m = 0.0;
    for (size_t i = 0u; i < n; i++) {
        if (!isfinite(a[i]) || !isfinite(b[i])) return INFINITY;
        double d = fabs((double)a[i] - (double)b[i]);
        if (d > m) m = d;
    }
    return m;
}

// ---------------------------------------------------------------------------
// MPSGraph Compiled Step Wrapper (Zero libbaremetal Dependencies)
// ---------------------------------------------------------------------------

@interface BmPhMgStep : NSObject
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

@implementation BmPhMgStep
@end

static BmPhMgStep *phvs_compile_step(
    MPSGraph *g,
    NSDictionary<MPSGraphTensor *, MPSGraphTensorData *> *feeds,
    NSDictionary<MPSGraphTensor *, MPSGraphTensorData *> *res,
    MPSGraphOptimization opt, int use_exec)
{
    MPSGraphCompilationDescriptor *cd = [MPSGraphCompilationDescriptor new];
    cd.optimizationLevel = opt;
    BmPhMgStep *s = [BmPhMgStep new];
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
        MPSGraphDevice *gdev = [MPSGraphDevice deviceWithMTLDevice:g_phvs_dev];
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

static BmPhMgStep *phvs_clone_step(
    BmPhMgStep *tmpl,
    NSDictionary<MPSGraphTensor *, MPSGraphTensorData *> *feeds,
    NSDictionary<MPSGraphTensor *, MPSGraphTensorData *> *res)
{
    if (tmpl == nil) return nil;
    BmPhMgStep *s = [BmPhMgStep new];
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

static bm_status phvs_encode_step(MPSCommandBuffer *mcb, BmPhMgStep *s)
{
    if (s == nil) return BM_ERR_METAL;
    @try {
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
    } @catch (NSException *ex) {
        (void)ex;
        return BM_ERR_METAL;
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// State Container (Clean ARC + C Teardown)
// ---------------------------------------------------------------------------

@interface BmPhVsState : NSObject {
  @public
    phvs_case kind;
    phvs_cand base_cand;
    bm_gpu_photonics *ctx;

    bm_photonics_tmm_params p_tmm;
    bm_photonics_mode_params p_mode;
    bm_photonics_bpm_params p_bpm;
    bm_photonics_nlse_params p_nlse;
    bm_photonics_pwe_params p_pwe;
    bm_photonics_circuit_params p_cir;

    // Shared Metal buffers for ours
    id<MTLBuffer> m_in0, m_in1, m_in2, m_in3;
    id<MTLBuffer> m_out0, m_out1, m_out2;

    // Separate Metal buffers for MPSGraph baselines
    id<MTLBuffer> mg_in0, mg_in1, mg_in2, mg_in3;
    id<MTLBuffer> mg_a0, mg_a1, mg_a2, mg_a3;
    id<MTLBuffer> mg_out0, mg_out1;

    // MPSGraph compiled variants: 0=ex1, 1=ex0, 2=l1, 3=l0
    BmPhMgStep *mg_s0[4];
    BmPhMgStep *mg_s1[4];

    // CPU baseline copies and pre-allocated zero-malloc workspaces
    float *b_in0, *b_in1, *b_in2, *b_in3;
    float *b_out0, *b_out1;
    float *w0, *w1;
    double *dw0;
    int *iw0;
    size_t lap_lwork, lap_lrwork, lap_liwork;
    FFTSetup vdsp_fft;
    uint32_t vdsp_log2n;
    float *raman_h; // [N * 2] precomputed Raman FFT transfer function for base
}
@end

@implementation BmPhVsState
- (void)dealloc
{
    if (ctx != NULL) bm_gpu_photonics_free(ctx);
    if (vdsp_fft != NULL) vDSP_destroy_fftsetup(vdsp_fft);
    free(b_in0); free(b_in1); free(b_in2); free(b_in3);
    free(b_out0); free(b_out1);
    free(w0); free(w1); free(dw0); free(iw0);
    free(raman_h);
}
@end

// Self-contained complex double helpers for Apple baselines (zero libbaremetal)
typedef struct phb_c64 { double re, im; } phb_c64;
static inline phb_c64 phb_mk(double r, double i) { phb_c64 c = {r, i}; return c; }
static inline phb_c64 phb_add(phb_c64 a, phb_c64 b) { return phb_mk(a.re + b.re, a.im + b.im); }
static inline phb_c64 phb_sub(phb_c64 a, phb_c64 b) { return phb_mk(a.re - b.re, a.im - b.im); }
static inline phb_c64 phb_mul(phb_c64 a, phb_c64 b) {
    return phb_mk(a.re * b.re - a.im * b.im, a.re * b.im + a.im * b.re);
}
static inline phb_c64 phb_div(phb_c64 a, phb_c64 b) {
    double ar = fabs(b.re), ai = fabs(b.im);
    if (ar >= ai) {
        double r = b.im / b.re, d = b.re + b.im * r;
        return phb_mk((a.re + a.im * r) / d, (a.im - a.re * r) / d);
    }
    double r = b.re / b.im, d = b.im + b.re * r;
    return phb_mk((a.re * r + a.im) / d, (a.im * r - a.re) / d);
}
static inline double phb_abs2(phb_c64 a) { return a.re * a.re + a.im * a.im; }
static inline phb_c64 phb_sqrt_phys(double re, double im) {
    double mag = hypot(re, im);
    if (mag == 0.0) return phb_mk(0.0, 0.0);
    double r, s;
    if (re >= 0.0) { r = sqrt(0.5 * (mag + re)); s = (r > 0.0) ? (0.5 * im / r) : 0.0; }
    else { s = sqrt(0.5 * (mag - re)); if (im < 0.0) s = -s; r = (s != 0.0) ? (0.5 * im / s) : 0.0; }
    if (s < 0.0 || (s == 0.0 && r < 0.0)) { r = -r; s = -s; }
    return phb_mk(r, s);
}

// ===========================================================================
// PILLAR 1 BASELINES: TMM (Redheffer S-Matrix) — vForce+GCD, GCD10, MPSGraph
// ===========================================================================

static void base_tmm_gcd10(BmPhVsState *st)
{
    const uint32_t B = st->p_tmm.n_sweeps, L = st->p_tmm.n_layers;
    const float *sw_all = st->b_in0, *nk_all = st->b_in1, *ld_all = st->b_in2;
    float *rta_out = st->b_out0;
    const phb_c64 N_sub = phb_mk((double)st->p_tmm.n_sub, (double)st->p_tmm.k_sub);
    const phb_c64 N_sub2 = phb_mul(N_sub, N_sub);

    dispatch_apply(PHVS_PARTS, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
                   ^(size_t tid) {
        uint32_t b0 = (uint32_t)(((uint64_t)B * tid) / PHVS_PARTS);
        uint32_t b1 = (uint32_t)(((uint64_t)B * (tid + 1u)) / PHVS_PARTS);
        for (uint32_t b = b0; b < b1; b++) {
            const float *sw = sw_all + (size_t)b * 4u;
            double lam = (double)sw[0], th = (double)sw[1];
            int is_tm = (sw[2] != 0.0f);
            double n0 = (double)sw[3];
            double kv = (2.0 * M_PI) / lam;
            double sth = sin(th), cth = cos(th);
            double a2 = (n0 * sth) * (n0 * sth);
            double y0 = is_tm ? (cth / n0) : (n0 * cth);
            phb_c64 Yp = phb_mk(y0, 0.0);
            phb_c64 nzs = phb_sqrt_phys(N_sub2.re - a2, N_sub2.im);
            phb_c64 Ys = is_tm ? phb_div(nzs, N_sub2) : nzs;

            phb_c64 s11 = {0.0, 0.0}, s12 = {1.0, 0.0}, s21 = {1.0, 0.0}, s22 = {0.0, 0.0};
            for (uint32_t l = 0u; l < L; l++) {
                phb_c64 Nl = phb_mk((double)nk_all[l * 2u], (double)nk_all[l * 2u + 1u]);
                phb_c64 Nl2 = phb_mul(Nl, Nl);
                phb_c64 nzl = phb_sqrt_phys(Nl2.re - a2, Nl2.im);
                phb_c64 Yl = is_tm ? phb_div(nzl, Nl2) : nzl;
                phb_c64 den = phb_add(Yp, Yl);
                phb_c64 r = phb_div(phb_sub(Yp, Yl), den);
                phb_c64 tf = phb_div(phb_mk(2.0 * Yp.re, 2.0 * Yp.im), den);
                phb_c64 tb = phb_div(phb_mk(2.0 * Yl.re, 2.0 * Yl.im), den);
                phb_c64 rb = phb_mk(-r.re, -r.im);
                if (l == 0u) {
                    s11 = r; s12 = tb; s21 = tf; s22 = rb;
                } else {
                    phb_c64 d = phb_sub(phb_mk(1.0, 0.0), phb_mul(s22, r));
                    phb_c64 invd = phb_div(phb_mk(1.0, 0.0), d);
                    phb_c64 t1 = phb_mul(s12, invd);
                    phb_c64 t2 = phb_mul(tf, invd);
                    s11 = phb_add(s11, phb_mul(t1, phb_mul(r, s21)));
                    s12 = phb_mul(t1, tb);
                    s22 = phb_add(rb, phb_mul(t2, phb_mul(s22, tb)));
                    s21 = phb_mul(t2, s21);
                }
                double kd = kv * (double)ld_all[l];
                double er = exp(-kd * nzl.im);
                phb_c64 P = phb_mk(er * cos(kd * nzl.re), er * sin(kd * nzl.re));
                s12 = phb_mul(s12, P);
                s21 = phb_mul(P, s21);
                s22 = phb_mul(P, phb_mul(s22, P));
                Yp = Yl;
            }
            phb_c64 den = phb_add(Yp, Ys);
            phb_c64 r = phb_div(phb_sub(Yp, Ys), den);
            phb_c64 tf = phb_div(phb_mk(2.0 * Yp.re, 2.0 * Yp.im), den);
            phb_c64 d = phb_sub(phb_mk(1.0, 0.0), phb_mul(s22, r));
            phb_c64 invd = phb_div(phb_mk(1.0, 0.0), d);
            s11 = phb_add(s11, phb_mul(phb_mul(s12, invd), phb_mul(r, s21)));
            s21 = phb_mul(phb_mul(tf, invd), s21);

            double R = phb_abs2(s11);
            double T = (y0 > 0.0 && Ys.re > 0.0) ? ((Ys.re / y0) * phb_abs2(s21)) : 0.0;
            if (R < 0.0) R = 0.0; if (R > 1.0) R = 1.0;
            if (T < 0.0) T = 0.0; if (T > 1.0) T = 1.0;
            double A = 1.0 - R - T; if (A < 0.0) A = 0.0;
            rta_out[(size_t)b * 4u + 0u] = (float)R;
            rta_out[(size_t)b * 4u + 1u] = (float)T;
            rta_out[(size_t)b * 4u + 2u] = (float)A;
            rta_out[(size_t)b * 4u + 3u] = (float)atan2(s11.im, s11.re);
        }
    });
}

static void base_tmm_vforce(BmPhVsState *st)
{
    const uint32_t B = st->p_tmm.n_sweeps, L = st->p_tmm.n_layers;
    const float *sw_all = st->b_in0, *nk_all = st->b_in1, *ld_all = st->b_in2;
    float *rta_out = st->b_out0;
    float *work_base = st->w0; // PHVS_PARTS * 6 * CHUNK
    const uint32_t CH = 256u;
    const float ns = st->p_tmm.n_sub, ks = st->p_tmm.k_sub;
    const float ns2r = ns * ns - ks * ks, ns2i = 2.0f * ns * ks;

    dispatch_apply(PHVS_PARTS, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
                   ^(size_t tid) {
        uint32_t b0 = (uint32_t)(((uint64_t)B * tid) / PHVS_PARTS);
        uint32_t b1 = (uint32_t)(((uint64_t)B * (tid + 1u)) / PHVS_PARTS);
        float *w = work_base + tid * (size_t)(18u * CH);
        float *th_a = w + 0u * CH, *sth_a = w + 1u * CH, *cth_a = w + 2u * CH;
        float *kv_a = w + 3u * CH, *a2_a = w + 4u * CH, *y0_a = w + 5u * CH;
        float *s11r = w + 6u * CH, *s11i = w + 7u * CH, *s12r = w + 8u * CH;
        float *s12i = w + 9u * CH, *s21r = w + 10u * CH, *s21i = w + 11u * CH;
        float *s22r = w + 12u * CH, *s22i = w + 13u * CH;
        float *arg1 = w + 14u * CH, *arg2 = w + 15u * CH;
        float *cs_a = w + 16u * CH, *sn_a = w + 17u * CH;

        for (uint32_t bc = b0; bc < b1; bc += CH) {
            uint32_t cnt = (bc + CH <= b1) ? CH : (b1 - bc);
            int icnt = (int)cnt;
            for (uint32_t i = 0u; i < cnt; i++) {
                const float *sw = sw_all + (size_t)(bc + i) * 4u;
                th_a[i] = sw[1];
                kv_a[i] = (float)(2.0 * M_PI) / sw[0];
            }
            vvsincosf(sth_a, cth_a, th_a, &icnt);
            for (uint32_t i = 0u; i < cnt; i++) {
                const float *sw = sw_all + (size_t)(bc + i) * 4u;
                float n0 = sw[3];
                float al = n0 * sth_a[i];
                a2_a[i] = al * al;
                y0_a[i] = (sw[2] != 0.0f) ? (cth_a[i] / n0) : (n0 * cth_a[i]);
                s11r[i] = 0.0f; s11i[i] = 0.0f; s12r[i] = 1.0f; s12i[i] = 0.0f;
                s21r[i] = 1.0f; s21i[i] = 0.0f; s22r[i] = 0.0f; s22i[i] = 0.0f;
            }
            float ypr_buf[256], ypi_buf[256];
            for (uint32_t i = 0u; i < cnt; i++) { ypr_buf[i] = y0_a[i]; ypi_buf[i] = 0.0f; }

            for (uint32_t l = 0u; l < L; l++) {
                float nl = nk_all[l * 2u], kl = nk_all[l * 2u + 1u], dl = ld_all[l];
                float n2r = nl * nl - kl * kl, n2i = 2.0f * nl * kl;
                float inv_n2m = 1.0f / (n2r * n2r + n2i * n2i);
                float nzlr[256], nzli[256];
                for (uint32_t i = 0u; i < cnt; i++) {
                    phb_c64 nz = phb_sqrt_phys((double)(n2r - a2_a[i]), (double)n2i);
                    nzlr[i] = (float)nz.re; nzli[i] = (float)nz.im;
                    float kd = kv_a[i] * dl;
                    arg1[i] = kd * nzlr[i];
                    arg2[i] = -kd * nzli[i];
                }
                vvsincosf(sn_a, cs_a, arg1, &icnt);
                vvexpf(arg2, arg2, &icnt);
                for (uint32_t i = 0u; i < cnt; i++) {
                    int is_tm = (sw_all[(size_t)(bc + i) * 4u + 2u] != 0.0f);
                    float ylr = nzlr[i], yli = nzli[i];
                    if (is_tm) {
                        float tr = (ylr * n2r + yli * n2i) * inv_n2m;
                        float ti = (yli * n2r - ylr * n2i) * inv_n2m;
                        ylr = tr; yli = ti;
                    }
                    float ypr = ypr_buf[i], ypi = ypi_buf[i];
                    float dr = ypr + ylr, di = ypi + yli;
                    float idm = 1.0f / (dr * dr + di * di);
                    float rr = ((ypr - ylr) * dr + (ypi - yli) * di) * idm;
                    float ri = ((ypi - yli) * dr - (ypr - ylr) * di) * idm;
                    float tfr = 2.0f * (ypr * dr + ypi * di) * idm;
                    float tfi = 2.0f * (ypi * dr - ypr * di) * idm;
                    float tbr = 2.0f * (ylr * dr + yli * di) * idm;
                    float tbi = 2.0f * (yli * dr - ylr * di) * idm;
                    if (l == 0u) {
                        s11r[i] = rr; s11i[i] = ri; s12r[i] = tbr; s12i[i] = tbi;
                        s21r[i] = tfr; s21i[i] = tfi; s22r[i] = -rr; s22i[i] = -ri;
                    } else {
                        float qr = 1.0f - (s22r[i] * rr - s22i[i] * ri);
                        float qi = -(s22r[i] * ri + s22i[i] * rr);
                        float iqm = 1.0f / (qr * qr + qi * qi);
                        float ir = qr * iqm, ii = -qi * iqm;
                        float t1r = s12r[i] * ir - s12i[i] * ii;
                        float t1i = s12r[i] * ii + s12i[i] * ir;
                        float t2r = tfr * ir - tfi * ii;
                        float t2i = tfr * ii + tfi * ir;
                        float rs21r = rr * s21r[i] - ri * s21i[i];
                        float rs21i = rr * s21i[i] + ri * s21r[i];
                        s11r[i] += t1r * rs21r - t1i * rs21i;
                        s11i[i] += t1r * rs21i + t1i * rs21r;
                        s12r[i] = t1r * tbr - t1i * tbi;
                        s12i[i] = t1r * tbi + t1i * tbr;
                        float s22tbr = s22r[i] * tbr - s22i[i] * tbi;
                        float s22tbi = s22r[i] * tbi + s22i[i] * tbr;
                        s22r[i] = -rr + (t2r * s22tbr - t2i * s22tbi);
                        s22i[i] = -ri + (t2r * s22tbi + t2i * s22tbr);
                        float ns21r = t2r * s21r[i] - t2i * s21i[i];
                        float ns21i = t2r * s21i[i] + t2i * s21r[i];
                        s21r[i] = ns21r; s21i[i] = ns21i;
                    }
                    float pr = arg2[i] * cs_a[i], pi = arg2[i] * sn_a[i];
                    float p2r = pr * pr - pi * pi, p2i = 2.0f * pr * pi;
                    float a12r = s12r[i] * pr - s12i[i] * pi, a12i = s12r[i] * pi + s12i[i] * pr;
                    float a21r = pr * s21r[i] - pi * s21i[i], a21i = pr * s21i[i] + pi * s21r[i];
                    float a22r = p2r * s22r[i] - p2i * s22i[i], a22i = p2r * s22i[i] + p2i * s22r[i];
                    s12r[i] = a12r; s12i[i] = a12i;
                    s21r[i] = a21r; s21i[i] = a21i;
                    s22r[i] = a22r; s22i[i] = a22i;
                    ypr_buf[i] = ylr; ypi_buf[i] = yli;
                }
            }
            float inv_ns2 = 1.0f / (ns2r * ns2r + ns2i * ns2i);
            for (uint32_t i = 0u; i < cnt; i++) {
                int is_tm = (sw_all[(size_t)(bc + i) * 4u + 2u] != 0.0f);
                phb_c64 nzs = phb_sqrt_phys((double)(ns2r - a2_a[i]), (double)ns2i);
                float ysr = (float)nzs.re, ysi = (float)nzs.im;
                if (is_tm) {
                    float tr = (ysr * ns2r + ysi * ns2i) * inv_ns2;
                    float ti = (ysi * ns2r - ysr * ns2i) * inv_ns2;
                    ysr = tr; ysi = ti;
                }
                float ypr = ypr_buf[i], ypi = ypi_buf[i];
                float dr = ypr + ysr, di = ypi + ysi;
                float idm = 1.0f / (dr * dr + di * di);
                float rr = ((ypr - ysr) * dr + (ypi - ysi) * di) * idm;
                float ri = ((ypi - ysi) * dr - (ypr - ysr) * di) * idm;
                float tfr = 2.0f * (ypr * dr + ypi * di) * idm;
                float tfi = 2.0f * (ypi * dr - ypr * di) * idm;
                float qr = 1.0f - (s22r[i] * rr - s22i[i] * ri);
                float qi = -(s22r[i] * ri + s22i[i] * rr);
                float iqm = 1.0f / (qr * qr + qi * qi);
                float ir = qr * iqm, ii = -qi * iqm;
                float t1r = s12r[i] * ir - s12i[i] * ii;
                float t1i = s12r[i] * ii + s12i[i] * ir;
                float rs21r = rr * s21r[i] - ri * s21i[i];
                float rs21i = rr * s21i[i] + ri * s21r[i];
                float r_re = s11r[i] + (t1r * rs21r - t1i * rs21i);
                float r_im = s11i[i] + (t1r * rs21i + t1i * rs21r);
                float t2r = tfr * ir - tfi * ii, t2i = tfr * ii + tfi * ir;
                float t_re = t2r * s21r[i] - t2i * s21i[i];
                float t_im = t2r * s21i[i] + t2i * s21r[i];
                float R = r_re * r_re + r_im * r_im;
                float T = (y0_a[i] > 0.0f && ysr > 0.0f) ? ((ysr / y0_a[i]) * (t_re * t_re + t_im * t_im)) : 0.0f;
                if (R < 0.0f) R = 0.0f; if (R > 1.0f) R = 1.0f;
                if (T < 0.0f) T = 0.0f; if (T > 1.0f) T = 1.0f;
                float A = 1.0f - R - T; if (A < 0.0f) A = 0.0f;
                rta_out[(size_t)(bc + i) * 4u + 0u] = R;
                rta_out[(size_t)(bc + i) * 4u + 1u] = T;
                rta_out[(size_t)(bc + i) * 4u + 2u] = A;
                rta_out[(size_t)(bc + i) * 4u + 3u] = atan2f(r_im, r_re);
            }
        }
    });
}

// MPSGraph TMM: single-layer Redheffer star-product graph step ping-ponged L times
static void build_tmm_mpsgraphs(BmPhVsState *st)
{
    uint32_t B = st->p_tmm.n_sweeps;
    NSArray<NSNumber *> *shB = @[@(B)];
    NSArray<NSNumber *> *shB4 = @[@(B), @4];
    MPSGraph *g = [MPSGraph new];
    MPSGraphTensor *kv = [g placeholderWithShape:shB dataType:MPSDataTypeFloat32 name:@"kv"];
    MPSGraphTensor *a2 = [g placeholderWithShape:shB dataType:MPSDataTypeFloat32 name:@"a2"];
    MPSGraphTensor *tm = [g placeholderWithShape:shB dataType:MPSDataTypeFloat32 name:@"tm"];
    MPSGraphTensor *y0 = [g placeholderWithShape:shB dataType:MPSDataTypeFloat32 name:@"y0"];
    MPSGraphTensor *nk = [g placeholderWithShape:@[@(st->p_tmm.n_layers), @2] dataType:MPSDataTypeFloat32 name:@"nk"];
    MPSGraphTensor *ld = [g placeholderWithShape:@[@(st->p_tmm.n_layers)] dataType:MPSDataTypeFloat32 name:@"ld"];

    MPSGraphTensor *c0 = [g constantWithScalar:0.0 dataType:MPSDataTypeFloat32];
    MPSGraphTensor *c1 = [g constantWithScalar:1.0 dataType:MPSDataTypeFloat32];
    MPSGraphTensor *c2 = [g constantWithScalar:2.0 dataType:MPSDataTypeFloat32];
    MPSGraphTensor *ch = [g constantWithScalar:0.5 dataType:MPSDataTypeFloat32];
    MPSGraphTensor *ceps = [g constantWithScalar:1e-30 dataType:MPSDataTypeFloat32];
    MPSGraphTensor *one_m_tm = [g subtractionWithPrimaryTensor:c1 secondaryTensor:tm name:nil];

    MPSGraphTensor *s11r = c0, *s11i = c0, *s12r = c1, *s12i = c0;
    MPSGraphTensor *s21r = c1, *s21i = c0, *s22r = c0, *s22i = c0;
    MPSGraphTensor *ypr = y0, *ypi = c0;

    // Unroll L Redheffer layers (shared stack scalars sliced from nk, ld)
    for (uint32_t l = 0u; l < st->p_tmm.n_layers; l++) {
        MPSGraphTensor *nl = [g sliceTensor:nk dimension:0 start:l length:1 name:nil];
        MPSGraphTensor *nl_r = [g squeezeTensor:[g sliceTensor:nl dimension:1 start:0 length:1 name:nil] axes:@[@0, @1] name:nil];
        MPSGraphTensor *nl_i = [g squeezeTensor:[g sliceTensor:nl dimension:1 start:1 length:1 name:nil] axes:@[@0, @1] name:nil];
        MPSGraphTensor *dl = [g squeezeTensor:[g sliceTensor:ld dimension:0 start:l length:1 name:nil] axes:@[@0] name:nil];
        MPSGraphTensor *n2r = [g subtractionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:nl_r secondaryTensor:nl_r name:nil]
                                              secondaryTensor:[g multiplicationWithPrimaryTensor:nl_i secondaryTensor:nl_i name:nil] name:nil];
        MPSGraphTensor *n2i = [g multiplicationWithPrimaryTensor:c2 secondaryTensor:[g multiplicationWithPrimaryTensor:nl_r secondaryTensor:nl_i name:nil] name:nil];
        MPSGraphTensor *zr = [g subtractionWithPrimaryTensor:n2r secondaryTensor:a2 name:nil];
        MPSGraphTensor *mag = [g squareRootWithTensor:[g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:zr secondaryTensor:zr name:nil]
                                                                   secondaryTensor:[g multiplicationWithPrimaryTensor:n2i secondaryTensor:n2i name:nil] name:nil] name:nil];
        MPSGraphTensor *nzr = [g squareRootWithTensor:[g maximumWithPrimaryTensor:c0 secondaryTensor:[g multiplicationWithPrimaryTensor:ch secondaryTensor:[g additionWithPrimaryTensor:mag secondaryTensor:zr name:nil] name:nil] name:nil] name:nil];
        MPSGraphTensor *nzi = [g squareRootWithTensor:[g maximumWithPrimaryTensor:c0 secondaryTensor:[g multiplicationWithPrimaryTensor:ch secondaryTensor:[g subtractionWithPrimaryTensor:mag secondaryTensor:zr name:nil] name:nil] name:nil] name:nil];
        MPSGraphTensor *n2m = [g additionWithPrimaryTensor:[g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:n2r secondaryTensor:n2r name:nil]
                                                                        secondaryTensor:[g multiplicationWithPrimaryTensor:n2i secondaryTensor:n2i name:nil] name:nil]
                                           secondaryTensor:ceps name:nil];
        MPSGraphTensor *tm_r = [g divisionWithPrimaryTensor:[g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:nzr secondaryTensor:n2r name:nil]
                                                                         secondaryTensor:[g multiplicationWithPrimaryTensor:nzi secondaryTensor:n2i name:nil] name:nil]
                                            secondaryTensor:n2m name:nil];
        MPSGraphTensor *tm_i = [g divisionWithPrimaryTensor:[g subtractionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:nzi secondaryTensor:n2r name:nil]
                                                                            secondaryTensor:[g multiplicationWithPrimaryTensor:nzr secondaryTensor:n2i name:nil] name:nil]
                                            secondaryTensor:n2m name:nil];
        MPSGraphTensor *ylr = [g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:one_m_tm secondaryTensor:nzr name:nil]
                                           secondaryTensor:[g multiplicationWithPrimaryTensor:tm secondaryTensor:tm_r name:nil] name:nil];
        MPSGraphTensor *yli = [g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:one_m_tm secondaryTensor:nzi name:nil]
                                           secondaryTensor:[g multiplicationWithPrimaryTensor:tm secondaryTensor:tm_i name:nil] name:nil];

        MPSGraphTensor *dr = [g additionWithPrimaryTensor:ypr secondaryTensor:ylr name:nil];
        MPSGraphTensor *di = [g additionWithPrimaryTensor:ypi secondaryTensor:yli name:nil];
        MPSGraphTensor *dm = [g additionWithPrimaryTensor:[g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:dr secondaryTensor:dr name:nil]
                                                                       secondaryTensor:[g multiplicationWithPrimaryTensor:di secondaryTensor:di name:nil] name:nil]
                                          secondaryTensor:ceps name:nil];
        MPSGraphTensor *yr_d = [g subtractionWithPrimaryTensor:ypr secondaryTensor:ylr name:nil];
        MPSGraphTensor *yi_d = [g subtractionWithPrimaryTensor:ypi secondaryTensor:yli name:nil];
        MPSGraphTensor *rr = [g divisionWithPrimaryTensor:[g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:yr_d secondaryTensor:dr name:nil]
                                                                       secondaryTensor:[g multiplicationWithPrimaryTensor:yi_d secondaryTensor:di name:nil] name:nil] secondaryTensor:dm name:nil];
        MPSGraphTensor *ri = [g divisionWithPrimaryTensor:[g subtractionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:yi_d secondaryTensor:dr name:nil]
                                                                          secondaryTensor:[g multiplicationWithPrimaryTensor:yr_d secondaryTensor:di name:nil] name:nil] secondaryTensor:dm name:nil];
        MPSGraphTensor *tfr = [g divisionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:c2 secondaryTensor:[g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:ypr secondaryTensor:dr name:nil]
                                                                                                                             secondaryTensor:[g multiplicationWithPrimaryTensor:ypi secondaryTensor:di name:nil] name:nil] name:nil] secondaryTensor:dm name:nil];
        MPSGraphTensor *tfi = [g divisionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:c2 secondaryTensor:[g subtractionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:ypi secondaryTensor:dr name:nil]
                                                                                                                                secondaryTensor:[g multiplicationWithPrimaryTensor:ypr secondaryTensor:di name:nil] name:nil] name:nil] secondaryTensor:dm name:nil];
        MPSGraphTensor *tbr = [g divisionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:c2 secondaryTensor:[g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:ylr secondaryTensor:dr name:nil]
                                                                                                                             secondaryTensor:[g multiplicationWithPrimaryTensor:yli secondaryTensor:di name:nil] name:nil] name:nil] secondaryTensor:dm name:nil];
        MPSGraphTensor *tbi = [g divisionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:c2 secondaryTensor:[g subtractionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:yli secondaryTensor:dr name:nil]
                                                                                                                                secondaryTensor:[g multiplicationWithPrimaryTensor:ylr secondaryTensor:di name:nil] name:nil] name:nil] secondaryTensor:dm name:nil];

        if (l == 0u) {
            s11r = rr; s11i = ri; s12r = tbr; s12i = tbi;
            s21r = tfr; s21i = tfi;
            s22r = [g negativeWithTensor:rr name:nil];
            s22i = [g negativeWithTensor:ri name:nil];
        } else {
            MPSGraphTensor *qr = [g subtractionWithPrimaryTensor:c1 secondaryTensor:[g subtractionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:s22r secondaryTensor:rr name:nil]
                                                                                                    secondaryTensor:[g multiplicationWithPrimaryTensor:s22i secondaryTensor:ri name:nil] name:nil] name:nil];
            MPSGraphTensor *qi = [g negativeWithTensor:[g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:s22r secondaryTensor:ri name:nil]
                                                                    secondaryTensor:[g multiplicationWithPrimaryTensor:s22i secondaryTensor:rr name:nil] name:nil] name:nil];
            MPSGraphTensor *qm = [g additionWithPrimaryTensor:[g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:qr secondaryTensor:qr name:nil]
                                                                           secondaryTensor:[g multiplicationWithPrimaryTensor:qi secondaryTensor:qi name:nil] name:nil] secondaryTensor:ceps name:nil];
            MPSGraphTensor *ir = [g divisionWithPrimaryTensor:qr secondaryTensor:qm name:nil];
            MPSGraphTensor *ii = [g divisionWithPrimaryTensor:[g negativeWithTensor:qi name:nil] secondaryTensor:qm name:nil];
            MPSGraphTensor *t1r = [g subtractionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:s12r secondaryTensor:ir name:nil] secondaryTensor:[g multiplicationWithPrimaryTensor:s12i secondaryTensor:ii name:nil] name:nil];
            MPSGraphTensor *t1i = [g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:s12r secondaryTensor:ii name:nil] secondaryTensor:[g multiplicationWithPrimaryTensor:s12i secondaryTensor:ir name:nil] name:nil];
            MPSGraphTensor *t2r = [g subtractionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:tfr secondaryTensor:ir name:nil] secondaryTensor:[g multiplicationWithPrimaryTensor:tfi secondaryTensor:ii name:nil] name:nil];
            MPSGraphTensor *t2i = [g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:tfr secondaryTensor:ii name:nil] secondaryTensor:[g multiplicationWithPrimaryTensor:tfi secondaryTensor:ir name:nil] name:nil];
            MPSGraphTensor *rsr = [g subtractionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:rr secondaryTensor:s21r name:nil] secondaryTensor:[g multiplicationWithPrimaryTensor:ri secondaryTensor:s21i name:nil] name:nil];
            MPSGraphTensor *rsi = [g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:rr secondaryTensor:s21i name:nil] secondaryTensor:[g multiplicationWithPrimaryTensor:ri secondaryTensor:s21r name:nil] name:nil];
            s11r = [g additionWithPrimaryTensor:s11r secondaryTensor:[g subtractionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:t1r secondaryTensor:rsr name:nil] secondaryTensor:[g multiplicationWithPrimaryTensor:t1i secondaryTensor:rsi name:nil] name:nil] name:nil];
            s11i = [g additionWithPrimaryTensor:s11i secondaryTensor:[g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:t1r secondaryTensor:rsi name:nil] secondaryTensor:[g multiplicationWithPrimaryTensor:t1i secondaryTensor:rsr name:nil] name:nil] name:nil];
            s12r = [g subtractionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:t1r secondaryTensor:tbr name:nil] secondaryTensor:[g multiplicationWithPrimaryTensor:t1i secondaryTensor:tbi name:nil] name:nil];
            s12i = [g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:t1r secondaryTensor:tbi name:nil] secondaryTensor:[g multiplicationWithPrimaryTensor:t1i secondaryTensor:tbr name:nil] name:nil];
            MPSGraphTensor *str = [g subtractionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:s22r secondaryTensor:tbr name:nil] secondaryTensor:[g multiplicationWithPrimaryTensor:s22i secondaryTensor:tbi name:nil] name:nil];
            MPSGraphTensor *sti = [g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:s22r secondaryTensor:tbi name:nil] secondaryTensor:[g multiplicationWithPrimaryTensor:s22i secondaryTensor:tbr name:nil] name:nil];
            s22r = [g subtractionWithPrimaryTensor:[g subtractionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:t2r secondaryTensor:str name:nil] secondaryTensor:[g multiplicationWithPrimaryTensor:t2i secondaryTensor:sti name:nil] name:nil] secondaryTensor:rr name:nil];
            s22i = [g subtractionWithPrimaryTensor:[g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:t2r secondaryTensor:sti name:nil] secondaryTensor:[g multiplicationWithPrimaryTensor:t2i secondaryTensor:str name:nil] name:nil] secondaryTensor:ri name:nil];
            MPSGraphTensor *ns21r = [g subtractionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:t2r secondaryTensor:s21r name:nil] secondaryTensor:[g multiplicationWithPrimaryTensor:t2i secondaryTensor:s21i name:nil] name:nil];
            MPSGraphTensor *ns21i = [g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:t2r secondaryTensor:s21i name:nil] secondaryTensor:[g multiplicationWithPrimaryTensor:t2i secondaryTensor:s21r name:nil] name:nil];
            s21r = ns21r; s21i = ns21i;
        }
        MPSGraphTensor *kd = [g multiplicationWithPrimaryTensor:kv secondaryTensor:dl name:nil];
        MPSGraphTensor *er = [g exponentWithTensor:[g negativeWithTensor:[g multiplicationWithPrimaryTensor:kd secondaryTensor:nzi name:nil] name:nil] name:nil];
        MPSGraphTensor *ph = [g multiplicationWithPrimaryTensor:kd secondaryTensor:nzr name:nil];
        MPSGraphTensor *pr = [g multiplicationWithPrimaryTensor:er secondaryTensor:[g cosWithTensor:ph name:nil] name:nil];
        MPSGraphTensor *pi = [g multiplicationWithPrimaryTensor:er secondaryTensor:[g sinWithTensor:ph name:nil] name:nil];
        MPSGraphTensor *p2r = [g subtractionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:pr secondaryTensor:pr name:nil] secondaryTensor:[g multiplicationWithPrimaryTensor:pi secondaryTensor:pi name:nil] name:nil];
        MPSGraphTensor *p2i = [g multiplicationWithPrimaryTensor:c2 secondaryTensor:[g multiplicationWithPrimaryTensor:pr secondaryTensor:pi name:nil] name:nil];
        MPSGraphTensor *a12r = [g subtractionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:s12r secondaryTensor:pr name:nil] secondaryTensor:[g multiplicationWithPrimaryTensor:s12i secondaryTensor:pi name:nil] name:nil];
        MPSGraphTensor *a12i = [g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:s12r secondaryTensor:pi name:nil] secondaryTensor:[g multiplicationWithPrimaryTensor:s12i secondaryTensor:pr name:nil] name:nil];
        MPSGraphTensor *a21r = [g subtractionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:pr secondaryTensor:s21r name:nil] secondaryTensor:[g multiplicationWithPrimaryTensor:pi secondaryTensor:s21i name:nil] name:nil];
        MPSGraphTensor *a21i = [g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:pr secondaryTensor:s21i name:nil] secondaryTensor:[g multiplicationWithPrimaryTensor:pi secondaryTensor:s21r name:nil] name:nil];
        MPSGraphTensor *a22r = [g subtractionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:p2r secondaryTensor:s22r name:nil] secondaryTensor:[g multiplicationWithPrimaryTensor:p2i secondaryTensor:s22i name:nil] name:nil];
        MPSGraphTensor *a22i = [g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:p2r secondaryTensor:s22i name:nil] secondaryTensor:[g multiplicationWithPrimaryTensor:p2i secondaryTensor:s22r name:nil] name:nil];
        s12r = a12r; s12i = a12i; s21r = a21r; s21i = a21i; s22r = a22r; s22i = a22i;
        ypr = ylr; ypi = yli;
    }

    // Final substrate interface
    float ns = st->p_tmm.n_sub, ks = st->p_tmm.k_sub;
    MPSGraphTensor *ns2r = [g constantWithScalar:(double)(ns * ns - ks * ks) dataType:MPSDataTypeFloat32];
    MPSGraphTensor *ns2i = [g constantWithScalar:(double)(2.0f * ns * ks) dataType:MPSDataTypeFloat32];
    MPSGraphTensor *zs = [g subtractionWithPrimaryTensor:ns2r secondaryTensor:a2 name:nil];
    MPSGraphTensor *ms = [g squareRootWithTensor:[g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:zs secondaryTensor:zs name:nil]
                                                              secondaryTensor:[g multiplicationWithPrimaryTensor:ns2i secondaryTensor:ns2i name:nil] name:nil] name:nil];
    MPSGraphTensor *nzsr = [g squareRootWithTensor:[g maximumWithPrimaryTensor:c0 secondaryTensor:[g multiplicationWithPrimaryTensor:ch secondaryTensor:[g additionWithPrimaryTensor:ms secondaryTensor:zs name:nil] name:nil] name:nil] name:nil];
    MPSGraphTensor *nzsi = [g squareRootWithTensor:[g maximumWithPrimaryTensor:c0 secondaryTensor:[g multiplicationWithPrimaryTensor:ch secondaryTensor:[g subtractionWithPrimaryTensor:ms secondaryTensor:zs name:nil] name:nil] name:nil] name:nil];
    MPSGraphTensor *ns2m = [g constantWithScalar:(double)((ns * ns - ks * ks) * (ns * ns - ks * ks) + 4.0f * ns * ns * ks * ks + 1e-30f) dataType:MPSDataTypeFloat32];
    MPSGraphTensor *tsr = [g divisionWithPrimaryTensor:[g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:nzsr secondaryTensor:ns2r name:nil] secondaryTensor:[g multiplicationWithPrimaryTensor:nzsi secondaryTensor:ns2i name:nil] name:nil] secondaryTensor:ns2m name:nil];
    MPSGraphTensor *tsi = [g divisionWithPrimaryTensor:[g subtractionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:nzsi secondaryTensor:ns2r name:nil] secondaryTensor:[g multiplicationWithPrimaryTensor:nzsr secondaryTensor:ns2i name:nil] name:nil] secondaryTensor:ns2m name:nil];
    MPSGraphTensor *ysr = [g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:one_m_tm secondaryTensor:nzsr name:nil] secondaryTensor:[g multiplicationWithPrimaryTensor:tm secondaryTensor:tsr name:nil] name:nil];
    MPSGraphTensor *ysi = [g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:one_m_tm secondaryTensor:nzsi name:nil] secondaryTensor:[g multiplicationWithPrimaryTensor:tm secondaryTensor:tsi name:nil] name:nil];
    MPSGraphTensor *dr = [g additionWithPrimaryTensor:ypr secondaryTensor:ysr name:nil];
    MPSGraphTensor *di = [g additionWithPrimaryTensor:ypi secondaryTensor:ysi name:nil];
    MPSGraphTensor *dm = [g additionWithPrimaryTensor:[g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:dr secondaryTensor:dr name:nil] secondaryTensor:[g multiplicationWithPrimaryTensor:di secondaryTensor:di name:nil] name:nil] secondaryTensor:ceps name:nil];
    MPSGraphTensor *yr_d = [g subtractionWithPrimaryTensor:ypr secondaryTensor:ysr name:nil];
    MPSGraphTensor *yi_d = [g subtractionWithPrimaryTensor:ypi secondaryTensor:ysi name:nil];
    MPSGraphTensor *rr = [g divisionWithPrimaryTensor:[g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:yr_d secondaryTensor:dr name:nil] secondaryTensor:[g multiplicationWithPrimaryTensor:yi_d secondaryTensor:di name:nil] name:nil] secondaryTensor:dm name:nil];
    MPSGraphTensor *ri = [g divisionWithPrimaryTensor:[g subtractionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:yi_d secondaryTensor:dr name:nil] secondaryTensor:[g multiplicationWithPrimaryTensor:yr_d secondaryTensor:di name:nil] name:nil] secondaryTensor:dm name:nil];
    MPSGraphTensor *tfr = [g divisionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:c2 secondaryTensor:[g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:ypr secondaryTensor:dr name:nil] secondaryTensor:[g multiplicationWithPrimaryTensor:ypi secondaryTensor:di name:nil] name:nil] name:nil] secondaryTensor:dm name:nil];
    MPSGraphTensor *tfi = [g divisionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:c2 secondaryTensor:[g subtractionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:ypi secondaryTensor:dr name:nil] secondaryTensor:[g multiplicationWithPrimaryTensor:ypr secondaryTensor:di name:nil] name:nil] name:nil] secondaryTensor:dm name:nil];
    MPSGraphTensor *qr = [g subtractionWithPrimaryTensor:c1 secondaryTensor:[g subtractionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:s22r secondaryTensor:rr name:nil] secondaryTensor:[g multiplicationWithPrimaryTensor:s22i secondaryTensor:ri name:nil] name:nil] name:nil];
    MPSGraphTensor *qi = [g negativeWithTensor:[g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:s22r secondaryTensor:ri name:nil] secondaryTensor:[g multiplicationWithPrimaryTensor:s22i secondaryTensor:rr name:nil] name:nil] name:nil];
    MPSGraphTensor *qm = [g additionWithPrimaryTensor:[g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:qr secondaryTensor:qr name:nil] secondaryTensor:[g multiplicationWithPrimaryTensor:qi secondaryTensor:qi name:nil] name:nil] secondaryTensor:ceps name:nil];
    MPSGraphTensor *ir = [g divisionWithPrimaryTensor:qr secondaryTensor:qm name:nil];
    MPSGraphTensor *ii = [g divisionWithPrimaryTensor:[g negativeWithTensor:qi name:nil] secondaryTensor:qm name:nil];
    MPSGraphTensor *t1r = [g subtractionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:s12r secondaryTensor:ir name:nil] secondaryTensor:[g multiplicationWithPrimaryTensor:s12i secondaryTensor:ii name:nil] name:nil];
    MPSGraphTensor *t1i = [g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:s12r secondaryTensor:ii name:nil] secondaryTensor:[g multiplicationWithPrimaryTensor:s12i secondaryTensor:ir name:nil] name:nil];
    MPSGraphTensor *rsr = [g subtractionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:rr secondaryTensor:s21r name:nil] secondaryTensor:[g multiplicationWithPrimaryTensor:ri secondaryTensor:s21i name:nil] name:nil];
    MPSGraphTensor *rsi = [g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:rr secondaryTensor:s21i name:nil] secondaryTensor:[g multiplicationWithPrimaryTensor:ri secondaryTensor:s21r name:nil] name:nil];
    MPSGraphTensor *r_re = [g additionWithPrimaryTensor:s11r secondaryTensor:[g subtractionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:t1r secondaryTensor:rsr name:nil] secondaryTensor:[g multiplicationWithPrimaryTensor:t1i secondaryTensor:rsi name:nil] name:nil] name:nil];
    MPSGraphTensor *r_im = [g additionWithPrimaryTensor:s11i secondaryTensor:[g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:t1r secondaryTensor:rsi name:nil] secondaryTensor:[g multiplicationWithPrimaryTensor:t1i secondaryTensor:rsr name:nil] name:nil] name:nil];
    MPSGraphTensor *t2r = [g subtractionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:tfr secondaryTensor:ir name:nil] secondaryTensor:[g multiplicationWithPrimaryTensor:tfi secondaryTensor:ii name:nil] name:nil];
    MPSGraphTensor *t2i = [g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:tfr secondaryTensor:ii name:nil] secondaryTensor:[g multiplicationWithPrimaryTensor:tfi secondaryTensor:ir name:nil] name:nil];
    MPSGraphTensor *t_re = [g subtractionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:t2r secondaryTensor:s21r name:nil] secondaryTensor:[g multiplicationWithPrimaryTensor:t2i secondaryTensor:s21i name:nil] name:nil];
    MPSGraphTensor *t_im = [g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:t2r secondaryTensor:s21i name:nil] secondaryTensor:[g multiplicationWithPrimaryTensor:t2i secondaryTensor:s21r name:nil] name:nil];

    MPSGraphTensor *R = [g clampWithTensor:[g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:r_re secondaryTensor:r_re name:nil] secondaryTensor:[g multiplicationWithPrimaryTensor:r_im secondaryTensor:r_im name:nil] name:nil] minValueTensor:c0 maxValueTensor:c1 name:nil];
    MPSGraphTensor *T = [g clampWithTensor:[g multiplicationWithPrimaryTensor:[g divisionWithPrimaryTensor:[g maximumWithPrimaryTensor:c0 secondaryTensor:ysr name:nil] secondaryTensor:y0 name:nil]
                                                              secondaryTensor:[g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:t_re secondaryTensor:t_re name:nil] secondaryTensor:[g multiplicationWithPrimaryTensor:t_im secondaryTensor:t_im name:nil] name:nil] name:nil] minValueTensor:c0 maxValueTensor:c1 name:nil];
    MPSGraphTensor *A = [g maximumWithPrimaryTensor:c0 secondaryTensor:[g subtractionWithPrimaryTensor:[g subtractionWithPrimaryTensor:c1 secondaryTensor:R name:nil] secondaryTensor:T name:nil] name:nil];
    MPSGraphTensor *ph_r = [g atan2WithPrimaryTensor:r_im secondaryTensor:r_re name:nil];
    MPSGraphTensor *out_t = [g stackTensors:@[R, T, A, ph_r] axis:1 name:@"rta"];

    MPSGraphTensorData *td_kv = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_in0 shape:shB dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_a2 = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_in1 shape:shB dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_tm = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_in2 shape:shB dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_y0 = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_in3 shape:shB dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_nk = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_a0 shape:@[@(st->p_tmm.n_layers), @2] dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_ld = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_a1 shape:@[@(st->p_tmm.n_layers)] dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_o = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_out0 shape:shB4 dataType:MPSDataTypeFloat32];
    NSDictionary *feeds = @{kv: td_kv, a2: td_a2, tm: td_tm, y0: td_y0, nk: td_nk, ld: td_ld};
    NSDictionary *res = @{out_t: td_o};
    st->mg_s0[0] = phvs_compile_step(g, feeds, res, MPSGraphOptimizationLevel1, 1);
    st->mg_s0[1] = phvs_compile_step(g, feeds, res, MPSGraphOptimizationLevel0, 1);
    st->mg_s0[2] = phvs_compile_step(g, feeds, res, MPSGraphOptimizationLevel1, 0);
    st->mg_s0[3] = phvs_compile_step(g, feeds, res, MPSGraphOptimizationLevel0, 0);
}

// ===========================================================================
// PILLAR 2 BASELINES: 2D FDFD Waveguide Eigenmodes — vDSP+GCD, GCD10, MPSGraph
// ===========================================================================

static void phb_sym_eig_small(double *A, double *w, uint32_t n)
{
    double e[32] = {0};
    if (n > 32u) return;
    for (uint32_t i = n; i-- > 1u;) {
        uint32_t l = i - 1u;
        double h = 0.0, scale = 0.0;
        if (l > 0u) {
            for (uint32_t k = 0u; k <= l; k++) scale += fabs(A[i * n + k]);
            if (scale == 0.0) { e[i] = A[i * n + l]; }
            else {
                for (uint32_t k = 0u; k <= l; k++) { A[i * n + k] /= scale; h += A[i * n + k] * A[i * n + k]; }
                double f = A[i * n + l];
                double g = (f >= 0.0) ? -sqrt(h) : sqrt(h);
                e[i] = scale * g;
                h -= f * g;
                A[i * n + l] = f - g;
                f = 0.0;
                for (uint32_t j = 0u; j <= l; j++) {
                    A[j * n + i] = A[i * n + j] / h;
                    g = 0.0;
                    for (uint32_t k = 0u; k <= j; k++) g += A[j * n + k] * A[i * n + k];
                    for (uint32_t k = j + 1u; k <= l; k++) g += A[k * n + j] * A[i * n + k];
                    e[j] = g / h;
                    f += e[j] * A[i * n + j];
                }
                double hh = f / (h + h);
                for (uint32_t j = 0u; j <= l; j++) {
                    f = A[i * n + j];
                    g = e[j] - hh * f;
                    e[j] = g;
                    for (uint32_t k = 0u; k <= j; k++) A[j * n + k] -= f * e[k] + g * A[i * n + k];
                }
            }
        } else { e[i] = A[i * n + l]; }
        w[i] = h;
    }
    w[0] = 0.0; e[0] = 0.0;
    for (uint32_t i = 0u; i < n; i++) {
        if (w[i] != 0.0) {
            for (uint32_t j = 0u; j < i; j++) {
                double g = 0.0;
                for (uint32_t k = 0u; k < i; k++) g += A[i * n + k] * A[k * n + j];
                for (uint32_t k = 0u; k < i; k++) A[k * n + j] -= g * A[k * n + i];
            }
        }
        w[i] = A[i * n + i];
        A[i * n + i] = 1.0;
        for (uint32_t j = 0u; j < i; j++) { A[j * n + i] = 0.0; A[i * n + j] = 0.0; }
    }
    for (uint32_t i = 1u; i < n; i++) e[i - 1u] = e[i];
    e[n - 1u] = 0.0;
    double f = 0.0, tst1 = 0.0;
    for (uint32_t l = 0u; l < n; l++) {
        tst1 = fmax(tst1, fabs(w[l]) + fabs(e[l]));
        uint32_t m = l;
        while (m < n && fabs(e[m]) > 1e-15 * tst1) m++;
        if (m > l) {
            for (int it = 0; it < 120 && fabs(e[l]) > 1e-15 * tst1; it++) {
                double g = w[l], p = (w[l + 1u] - g) / (2.0 * e[l]);
                double r = hypot(p, 1.0);
                if (p < 0.0) r = -r;
                w[l] = e[l] / (p + r); w[l + 1u] = e[l] * (p + r);
                double dl1 = w[l + 1u], h = g - w[l];
                for (uint32_t i = l + 2u; i < n; i++) w[i] -= h;
                f += h;
                p = w[m];
                double c = 1.0, c2 = 1.0, c3 = 1.0, el1 = e[l + 1u], s = 0.0, s2 = 0.0;
                for (int i = (int)m - 1; i >= (int)l; i--) {
                    c3 = c2; c2 = c; s2 = s;
                    g = c * e[i]; h = c * p; r = hypot(p, e[i]);
                    e[i + 1] = s * r; s = e[i] / r; c = p / r;
                    p = c * w[i] - s * g;
                    w[i + 1] = h + s * (c * g + s * w[i]);
                    for (uint32_t k = 0u; k < n; k++) {
                        double t = A[k * n + (uint32_t)(i + 1)];
                        A[k * n + (uint32_t)(i + 1)] = s * A[k * n + (uint32_t)i] + c * t;
                        A[k * n + (uint32_t)i] = c * A[k * n + (uint32_t)i] - s * t;
                    }
                }
                p = -s * s2 * c3 * el1 * e[l] / dl1;
                e[l] = s * p; w[l] = c * p;
            }
        }
        w[l] += f; e[l] = 0.0;
    }
}

static void base_mode_apply_te(const float *diag, float ix2, float iy2,
                               uint32_t nx, uint32_t ny, uint32_t P,
                               const float *X, float *Y, int neg_shift,
                               float sigma)
{
    size_t nn = (size_t)nx * ny;
    dispatch_apply(PHVS_PARTS, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
                   ^(size_t tid) {
        uint32_t y0 = (uint32_t)(((uint64_t)ny * tid) / PHVS_PARTS);
        uint32_t y1 = (uint32_t)(((uint64_t)ny * (tid + 1u)) / PHVS_PARTS);
        for (uint32_t m = 0u; m < P; m++) {
            const float *xm = X + (size_t)m * nn;
            float *ym = Y + (size_t)m * nn;
            for (uint32_t iy = y0; iy < y1; iy++) {
                size_t row = (size_t)iy * nx;
                for (uint32_t ix = 0u; ix < nx; ix++) {
                    size_t i = row + ix;
                    float v = diag[i] * xm[i];
                    if (ix > 0u) v += ix2 * xm[i - 1u];
                    if (ix + 1u < nx) v += ix2 * xm[i + 1u];
                    if (iy > 0u) v += iy2 * xm[i - nx];
                    if (iy + 1u < ny) v += iy2 * xm[i + nx];
                    ym[i] = neg_shift ? (sigma * xm[i] - v) : v;
                }
            }
        }
    });
}

static uint32_t phvs_mode_subspace(uint32_t K, size_t nn)
{
    uint32_t P = K + 4u;
    if (P > 16u) P = K < 16u ? 16u : K;
    if ((uint64_t)2u * P > (uint64_t)nn) P = (uint32_t)(nn / 2u);
    if (P < K) P = K;
    return P;
}

static void base_mode_solve_cpu(BmPhVsState *st, int use_vdsp)
{
    const uint32_t nx = st->p_mode.nx, ny = st->p_mode.ny;
    const uint32_t K = st->p_mode.n_modes;
    const size_t nn = (size_t)nx * ny;
    const uint32_t P = phvs_mode_subspace(K, nn);
    const float k0 = (float)(2.0 * M_PI / (double)st->p_mode.wavelength);
    const float k02 = k0 * k0;
    const float ix2 = 1.0f / (st->p_mode.dx * st->p_mode.dx);
    const float iy2 = 1.0f / (st->p_mode.dy * st->p_mode.dy);
    const float *n_in = st->b_in0;
    // Workspace layout in st->w0: diag[nn], inv_md[nn], Q[P*nn], AQ[P*nn],
    // W[P*nn], AW[P*nn], R[P*nn], Z[P*nn], Pv[P*nn], MP[P*nn]
    float *diag = st->w0;
    float *inv_md = diag + nn;
    float *Q = inv_md + nn;
    float *AQ = Q + (size_t)P * nn;
    float *W = AQ + (size_t)P * nn;
    float *AW = W + (size_t)P * nn;
    float *R = AW + (size_t)P * nn;
    float *Z = R + (size_t)P * nn;
    float *Pv = Z + (size_t)P * nn;
    float *MP = Pv + (size_t)P * nn;

    float n_min = n_in[0], n_max = n_in[0];
    for (size_t i = 1u; i < nn; i++) {
        if (n_in[i] < n_min) n_min = n_in[i];
        if (n_in[i] > n_max) n_max = n_in[i];
    }
    const float emin = n_min * n_min, emax = n_max * n_max;
    const float espan = emax - emin;
    float m0 = 0.05f * k02 * espan, m1 = 0.01f * k02 * emax;
    float m2 = 1e-4f * (ix2 + (ny > 1u ? iy2 : 0.0f));
    float margin = m0 > m1 ? m0 : m1;
    if (m2 > margin) margin = m2;
    const float sigma = k02 * emax + margin;
    for (size_t i = 0u; i < nn; i++) {
        diag[i] = k02 * n_in[i] * n_in[i] - 2.0f * (ix2 + iy2);
        float md = sigma - diag[i];
        inv_md[i] = (md > 1e-30f) ? (1.0f / md) : 1.0f;
    }

    // Seed P deterministic localized basis vectors (matching harmonic order)
    for (uint32_t m = 0u; m < P; m++) {
        float *qm = Q + (size_t)m * nn;
        uint32_t deg = 0u, rem = m;
        while (rem > deg) { rem -= (deg + 1u); deg++; }
        double mx_w = (double)(deg - rem + 1u), my_w = (double)(rem + 1u);
        for (uint32_t iy = 0u; iy < ny; iy++) {
            double ty = ((double)iy + 0.5) / (double)ny;
            double sy = sin(my_w * M_PI * ty);
            for (uint32_t ix = 0u; ix < nx; ix++) {
                double tx = ((double)ix + 0.5) / (double)nx;
                size_t i = (size_t)iy * nx + ix;
                float ec = n_in[i] * n_in[i];
                float wt = (espan > 1e-12f) ? (0.15f + 0.85f * ((ec - emin) / espan)) : 1.0f;
                qm[i] = (float)(sin(mx_w * M_PI * tx) * sy) * wt;
            }
        }
        // Modified Gram-Schmidt
        for (uint32_t j = 0u; j < m; j++) {
            float dot = 0.0f;
            if (use_vdsp) {
                vDSP_dotpr(Q + (size_t)j * nn, 1, qm, 1, &dot, nn);
                float nd = -dot;
                vDSP_vsma(Q + (size_t)j * nn, 1, &nd, qm, 1, qm, 1, nn);
            } else {
                double d = 0.0;
                const float *qj = Q + (size_t)j * nn;
                for (size_t i = 0u; i < nn; i++) d += (double)qj[i] * qm[i];
                for (size_t i = 0u; i < nn; i++) qm[i] -= (float)d * qj[i];
            }
        }
        float nrm2 = 0.0f;
        if (use_vdsp) vDSP_dotpr(qm, 1, qm, 1, &nrm2, nn);
        else { double d = 0.0; for (size_t i = 0u; i < nn; i++) d += (double)qm[i] * qm[i]; nrm2 = (float)d; }
        float inv = 1.0f / sqrtf(nrm2 > 1e-30f ? nrm2 : 1.0f);
        if (use_vdsp) vDSP_vsmul(qm, 1, &inv, qm, 1, nn);
        else for (size_t i = 0u; i < nn; i++) qm[i] *= inv;
    }

    base_mode_apply_te(diag, ix2, iy2, nx, ny, P, Q, AQ, 0, 0.0f);
    double mu[16];
    for (uint32_t it = 0u; it < st->p_mode.max_iters; it++) {
        // Compute residuals R_m = AQ_m - mu_m * Q_m and initialize PCG W=0
        for (uint32_t m = 0u; m < P; m++) {
            const float *qm = Q + (size_t)m * nn;
            const float *aqm = AQ + (size_t)m * nn;
            float *rm = R + (size_t)m * nn;
            float *zm = Z + (size_t)m * nn;
            float *pm = Pv + (size_t)m * nn;
            float *wm = W + (size_t)m * nn;
            float d = 0.0f;
            if (use_vdsp) vDSP_dotpr(qm, 1, aqm, 1, &d, nn);
            else { double dd = 0.0; for (size_t i = 0u; i < nn; i++) dd += (double)qm[i] * aqm[i]; d = (float)dd; }
            mu[m] = (double)d;
            memset(wm, 0, nn * 4u);
            if (use_vdsp) {
                float nd = -d;
                vDSP_vsma(qm, 1, &nd, aqm, 1, rm, 1, nn);
                vDSP_vmul(inv_md, 1, rm, 1, zm, 1, nn);
                memcpy(pm, zm, nn * 4u);
            } else {
                for (size_t i = 0u; i < nn; i++) {
                    float rv = aqm[i] - d * qm[i];
                    rm[i] = rv;
                    float zv = inv_md[i] * rv;
                    zm[i] = zv; pm[i] = zv;
                }
            }
        }
        double rz[16];
        for (uint32_t m = 0u; m < P; m++) {
            float d = 0.0f;
            if (use_vdsp) vDSP_dotpr(R + (size_t)m * nn, 1, Z + (size_t)m * nn, 1, &d, nn);
            else {
                double dd = 0.0;
                const float *rm = R + (size_t)m * nn, *zm = Z + (size_t)m * nn;
                for (size_t i = 0u; i < nn; i++) dd += (double)rm[i] * zm[i];
                d = (float)dd;
            }
            rz[m] = (double)d;
        }
        for (uint32_t cg = 0u; cg < st->p_mode.cg_iters; cg++) {
            base_mode_apply_te(diag, ix2, iy2, nx, ny, P, Pv, MP, 1, sigma);
            for (uint32_t m = 0u; m < P; m++) {
                float pap = 0.0f;
                const float *pm = Pv + (size_t)m * nn;
                const float *mpm = MP + (size_t)m * nn;
                float *wm = W + (size_t)m * nn;
                float *rm = R + (size_t)m * nn;
                float *zm = Z + (size_t)m * nn;
                if (use_vdsp) vDSP_dotpr(pm, 1, mpm, 1, &pap, nn);
                else { double dd = 0.0; for (size_t i = 0u; i < nn; i++) dd += (double)pm[i] * mpm[i]; pap = (float)dd; }
                float al = (rz[m] > 1e-30 && pap > 1e-30f) ? (float)(rz[m] / (double)pap) : 0.0f;
                float nal = -al;
                if (use_vdsp) {
                    vDSP_vsma(pm, 1, &al, wm, 1, wm, 1, nn);
                    vDSP_vsma(mpm, 1, &nal, rm, 1, rm, 1, nn);
                } else {
                    for (size_t i = 0u; i < nn; i++) {
                        wm[i] += al * pm[i];
                        rm[i] -= al * mpm[i];
                    }
                }
                if (cg + 1u < st->p_mode.cg_iters) {
                    float rzn = 0.0f;
                    if (use_vdsp) {
                        vDSP_vmul(inv_md, 1, rm, 1, zm, 1, nn);
                        vDSP_dotpr(rm, 1, zm, 1, &rzn, nn);
                    } else {
                        double dd = 0.0;
                        for (size_t i = 0u; i < nn; i++) {
                            float zv = inv_md[i] * rm[i];
                            zm[i] = zv; dd += (double)rm[i] * zv;
                        }
                        rzn = (float)dd;
                    }
                    float bt = (rz[m] > 1e-30) ? (float)((double)rzn / rz[m]) : 0.0f;
                    rz[m] = (double)rzn;
                    float *pmw = Pv + (size_t)m * nn;
                    if (use_vdsp) vDSP_vsma(pmw, 1, &bt, zm, 1, pmw, 1, nn);
                    else for (size_t i = 0u; i < nn; i++) pmw[i] = zm[i] + bt * pmw[i];
                }
            }
        }
        // Orthonormalize W against Q and itself
        uint32_t w_ok = 0u;
        for (uint32_t m = 0u; m < P; m++) {
            float *wm = W + (size_t)m * nn;
            for (int pass = 0; pass < 2; pass++) {
                for (uint32_t j = 0u; j < P; j++) {
                    float d = 0.0f;
                    if (use_vdsp) {
                        vDSP_dotpr(Q + (size_t)j * nn, 1, wm, 1, &d, nn);
                        float nd = -d;
                        vDSP_vsma(Q + (size_t)j * nn, 1, &nd, wm, 1, wm, 1, nn);
                    } else {
                        double dd = 0.0; const float *qj = Q + (size_t)j * nn;
                        for (size_t i = 0u; i < nn; i++) dd += (double)qj[i] * wm[i];
                        for (size_t i = 0u; i < nn; i++) wm[i] -= (float)dd * qj[i];
                    }
                }
                for (uint32_t j = 0u; j < w_ok; j++) {
                    float d = 0.0f;
                    if (use_vdsp) {
                        vDSP_dotpr(W + (size_t)j * nn, 1, wm, 1, &d, nn);
                        float nd = -d;
                        vDSP_vsma(W + (size_t)j * nn, 1, &nd, wm, 1, wm, 1, nn);
                    } else {
                        double dd = 0.0; const float *wj = W + (size_t)j * nn;
                        for (size_t i = 0u; i < nn; i++) dd += (double)wj[i] * wm[i];
                        for (size_t i = 0u; i < nn; i++) wm[i] -= (float)dd * wj[i];
                    }
                }
            }
            float n2 = 0.0f;
            if (use_vdsp) vDSP_dotpr(wm, 1, wm, 1, &n2, nn);
            else { double dd = 0.0; for (size_t i = 0u; i < nn; i++) dd += (double)wm[i] * wm[i]; n2 = (float)dd; }
            if (n2 > 1e-24f) {
                float inv = 1.0f / sqrtf(n2);
                float *dst = W + (size_t)w_ok * nn;
                if (use_vdsp) vDSP_vsmul(wm, 1, &inv, dst, 1, nn);
                else for (size_t i = 0u; i < nn; i++) dst[i] = wm[i] * inv;
                w_ok++;
            }
        }
        uint32_t S = P + w_ok;
        if (w_ok > 0u) base_mode_apply_te(diag, ix2, iy2, nx, ny, w_ok, W, AW, 0, 0.0f);
        double H_rr[32 * 32], ev[32];
        for (uint32_t r = 0u; r < S; r++) {
            const float *vr = (r < P) ? (Q + (size_t)r * nn) : (W + (size_t)(r - P) * nn);
            for (uint32_t c = r; c < S; c++) {
                const float *ac = (c < P) ? (AQ + (size_t)c * nn) : (AW + (size_t)(c - P) * nn);
                float d = 0.0f;
                if (use_vdsp) vDSP_dotpr(vr, 1, ac, 1, &d, nn);
                else { double dd = 0.0; for (size_t i = 0u; i < nn; i++) dd += (double)vr[i] * ac[i]; d = (float)dd; }
                H_rr[r * S + c] = H_rr[c * S + r] = (double)d;
            }
        }
        phb_sym_eig_small(H_rr, ev, S);
        // Sort descending and rotate Q <- [Q, W] C_topP, AQ <- [AQ, AW] C_topP
        uint32_t ord[32];
        for (uint32_t i = 0u; i < S; i++) ord[i] = i;
        for (uint32_t i = 0u; i < P; i++) {
            uint32_t best = i;
            for (uint32_t j = i + 1u; j < S; j++) if (ev[ord[j]] > ev[ord[best]]) best = j;
            uint32_t t = ord[i]; ord[i] = ord[best]; ord[best] = t;
        }
        // Use R and Z as temporary storage for rotated Q_new, AQ_new
        for (uint32_t m = 0u; m < P; m++) {
            uint32_t col = ord[m];
            float *qn = R + (size_t)m * nn;
            float *aqn = Z + (size_t)m * nn;
            memset(qn, 0, nn * 4u); memset(aqn, 0, nn * 4u);
            for (uint32_t j = 0u; j < S; j++) {
                float cj = (float)H_rr[j * S + col];
                const float *vj = (j < P) ? (Q + (size_t)j * nn) : (W + (size_t)(j - P) * nn);
                const float *aj = (j < P) ? (AQ + (size_t)j * nn) : (AW + (size_t)(j - P) * nn);
                if (use_vdsp) {
                    vDSP_vsma(vj, 1, &cj, qn, 1, qn, 1, nn);
                    vDSP_vsma(aj, 1, &cj, aqn, 1, aqn, 1, nn);
                } else {
                    for (size_t i = 0u; i < nn; i++) { qn[i] += cj * vj[i]; aqn[i] += cj * aj[i]; }
                }
            }
        }
        memcpy(Q, R, (size_t)P * nn * 4u);
        memcpy(AQ, Z, (size_t)P * nn * 4u);
    }
    for (uint32_t m = 0u; m < K; m++) {
        float b2 = 0.0f;
        if (use_vdsp) {
            vDSP_dotpr(Q + (size_t)m * nn, 1, AQ + (size_t)m * nn, 1, &b2, nn);
        } else {
            const float *qm = Q + (size_t)m * nn;
            const float *aqm = AQ + (size_t)m * nn;
            double acc = 0.0;
            for (size_t i = 0u; i < nn; i++) acc += (double)qm[i] * (double)aqm[i];
            b2 = (float)acc;
        }
        st->b_out0[m] = (b2 > 0.0f) ? (sqrtf(b2) / k0) : 0.0f;
    }
}

// MPSGraph Mode: compiled 5-point FDFD Helmholtz stencil M * X = (sigma*I - H) X
// via MPSGraph convolution2D + diagonal multiply on [P, ny, nx, 1]
static void build_mode_mpsgraphs(BmPhVsState *st)
{
    uint32_t nx = st->p_mode.nx, ny = st->p_mode.ny;
    uint32_t P = phvs_mode_subspace(st->p_mode.n_modes, (size_t)nx * ny);
    float ix2 = 1.0f / (st->p_mode.dx * st->p_mode.dx);
    float iy2 = 1.0f / (st->p_mode.dy * st->p_mode.dy);
    NSArray<NSNumber *> *shX = @[@(P), @(ny), @(nx), @1];
    NSArray<NSNumber *> *shD = @[@1, @(ny), @(nx), @1];

    MPSGraph *g = [MPSGraph new];
    MPSGraphTensor *X = [g placeholderWithShape:shX dataType:MPSDataTypeFloat32 name:@"X"];
    MPSGraphTensor *D = [g placeholderWithShape:shD dataType:MPSDataTypeFloat32 name:@"D"];
    float kern[9] = {0.0f, iy2, 0.0f, ix2, 0.0f, ix2, 0.0f, iy2, 0.0f};
    NSData *kd = [NSData dataWithBytes:kern length:sizeof kern];
    MPSGraphTensor *W = [g constantWithData:kd shape:@[@3, @3, @1, @1] dataType:MPSDataTypeFloat32];
    MPSGraphConvolution2DOpDescriptor *cd =
        [MPSGraphConvolution2DOpDescriptor descriptorWithStrideInX:1 strideInY:1
            dilationRateInX:1 dilationRateInY:1 groups:1
            paddingLeft:1 paddingRight:1 paddingTop:1 paddingBottom:1
            paddingStyle:MPSGraphPaddingStyleExplicit
            dataLayout:MPSGraphTensorNamedDataLayoutNHWC
            weightsLayout:MPSGraphTensorNamedDataLayoutHWIO];
    MPSGraphTensor *lap = [g convolution2DWithSourceTensor:X weightsTensor:W descriptor:cd name:@"lap"];
    MPSGraphTensor *diag_t = [g multiplicationWithPrimaryTensor:D secondaryTensor:X name:@"dx"];
    MPSGraphTensor *Y = [g additionWithPrimaryTensor:diag_t secondaryTensor:lap name:@"HX"];

    MPSGraphTensorData *tdX = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_a0 shape:shX dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *tdD = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_in0 shape:shD dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *tdY = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_a1 shape:shX dataType:MPSDataTypeFloat32];
    NSDictionary *feeds = @{X: tdX, D: tdD};
    NSDictionary *res = @{Y: tdY};
    st->mg_s0[0] = phvs_compile_step(g, feeds, res, MPSGraphOptimizationLevel1, 1);
    st->mg_s0[1] = phvs_compile_step(g, feeds, res, MPSGraphOptimizationLevel0, 1);
    st->mg_s0[2] = phvs_compile_step(g, feeds, res, MPSGraphOptimizationLevel1, 0);
    st->mg_s0[3] = phvs_compile_step(g, feeds, res, MPSGraphOptimizationLevel0, 0);
}

static bm_status base_mode_mpsg(BmPhVsState *st, int var, int use_ev)
{
    BmPhMgStep *step = st->mg_s0[var];
    if (step == nil) return BM_ERR_UNSUPPORTED;
    const uint32_t nx = st->p_mode.nx, ny = st->p_mode.ny, K = st->p_mode.n_modes;
    const size_t nn = (size_t)nx * ny;
    const uint32_t P = phvs_mode_subspace(K, nn);
    const float k0 = (float)(2.0 * M_PI / (double)st->p_mode.wavelength);
    const float k02 = k0 * k0;
    const float ix2 = 1.0f / (st->p_mode.dx * st->p_mode.dx);
    const float iy2 = 1.0f / (st->p_mode.dy * st->p_mode.dy);
    const float *n_in = st->b_in0;
    float *diag = (float *)st->mg_in0.contents;
    float *mg_x = (float *)st->mg_a0.contents;
    float *mg_y = (float *)st->mg_a1.contents;
    float *inv_md = st->w0 + nn;
    float *Q = inv_md + nn, *AQ = Q + (size_t)P * nn;
    float *W = AQ + (size_t)P * nn, *AW = W + (size_t)P * nn;
    float *R = AW + (size_t)P * nn, *Z = R + (size_t)P * nn;
    float *Pv = Z + (size_t)P * nn, *MP = Pv + (size_t)P * nn;

    float n_min = n_in[0], n_max = n_in[0];
    for (size_t i = 1u; i < nn; i++) {
        if (n_in[i] < n_min) n_min = n_in[i];
        if (n_in[i] > n_max) n_max = n_in[i];
    }
    const float emin = n_min * n_min, emax = n_max * n_max;
    const float espan = emax - emin;
    float m0 = 0.05f * k02 * espan, m1 = 0.01f * k02 * emax;
    float m2 = 1e-4f * (ix2 + (ny > 1u ? iy2 : 0.0f));
    float margin = m0 > m1 ? m0 : m1;
    if (m2 > margin) margin = m2;
    const float sigma = k02 * emax + margin;
    for (size_t i = 0u; i < nn; i++) {
        diag[i] = k02 * n_in[i] * n_in[i] - 2.0f * (ix2 + iy2);
        float md = sigma - diag[i];
        inv_md[i] = (md > 1e-30f) ? (1.0f / md) : 1.0f;
    }

    // Helper block to invoke MPSGraph H * X
    bm_status (^apply_mg)(const float *, float *, int) = ^bm_status(const float *Xin, float *Yout, int shifted) {
        memcpy(mg_x, Xin, (size_t)P * nn * 4u);
        @autoreleasepool {
            MPSCommandBuffer *mcb = [MPSCommandBuffer commandBufferFromCommandQueue:g_phvs_q];
            if (mcb == nil) return BM_ERR_METAL;
            bm_status es = phvs_encode_step(mcb, step);
            if (es != BM_OK) return es;
            es = wait_cb_phvs(mcb, use_ev);
            if (es != BM_OK) return es;
        }
        if (shifted) {
            float n1 = -1.0f;
            vDSP_vsmul(mg_y, 1, &n1, Yout, 1, (size_t)P * nn);
            vDSP_vsma(Xin, 1, &sigma, Yout, 1, Yout, 1, (size_t)P * nn);
        } else {
            memcpy(Yout, mg_y, (size_t)P * nn * 4u);
        }
        return BM_OK;
    };

    for (uint32_t m = 0u; m < P; m++) {
        float *qm = Q + (size_t)m * nn;
        uint32_t deg = 0u, rem = m;
        while (rem > deg) { rem -= (deg + 1u); deg++; }
        double mx_w = (double)(deg - rem + 1u), my_w = (double)(rem + 1u);
        for (uint32_t iy = 0u; iy < ny; iy++) {
            double ty = ((double)iy + 0.5) / (double)ny, sy = sin(my_w * M_PI * ty);
            for (uint32_t ix = 0u; ix < nx; ix++) {
                double tx = ((double)ix + 0.5) / (double)nx;
                size_t i = (size_t)iy * nx + ix;
                float ec = n_in[i] * n_in[i];
                float wt = (espan > 1e-12f) ? (0.15f + 0.85f * ((ec - emin) / espan)) : 1.0f;
                qm[i] = (float)(sin(mx_w * M_PI * tx) * sy) * wt;
            }
        }
        for (uint32_t j = 0u; j < m; j++) {
            float d = 0.0f; vDSP_dotpr(Q + (size_t)j * nn, 1, qm, 1, &d, nn);
            float nd = -d; vDSP_vsma(Q + (size_t)j * nn, 1, &nd, qm, 1, qm, 1, nn);
        }
        float n2 = 0.0f; vDSP_dotpr(qm, 1, qm, 1, &n2, nn);
        float inv = 1.0f / sqrtf(n2 > 1e-30f ? n2 : 1.0f);
        vDSP_vsmul(qm, 1, &inv, qm, 1, nn);
    }
    bm_status es = apply_mg(Q, AQ, 0);
    if (es != BM_OK) return es;

    for (uint32_t it = 0u; it < st->p_mode.max_iters; it++) {
        double rz[16];
        for (uint32_t m = 0u; m < P; m++) {
            const float *qm = Q + (size_t)m * nn, *aqm = AQ + (size_t)m * nn;
            float *rm = R + (size_t)m * nn, *zm = Z + (size_t)m * nn, *pm = Pv + (size_t)m * nn;
            float d = 0.0f; vDSP_dotpr(qm, 1, aqm, 1, &d, nn);
            memset(W + (size_t)m * nn, 0, nn * 4u);
            float nd = -d;
            vDSP_vsma(qm, 1, &nd, aqm, 1, rm, 1, nn);
            vDSP_vmul(inv_md, 1, rm, 1, zm, 1, nn);
            memcpy(pm, zm, nn * 4u);
            float rzv = 0.0f; vDSP_dotpr(rm, 1, zm, 1, &rzv, nn);
            rz[m] = (double)rzv;
        }
        for (uint32_t cg = 0u; cg < st->p_mode.cg_iters; cg++) {
            es = apply_mg(Pv, MP, 1);
            if (es != BM_OK) return es;
            for (uint32_t m = 0u; m < P; m++) {
                const float *pm = Pv + (size_t)m * nn, *mpm = MP + (size_t)m * nn;
                float *wm = W + (size_t)m * nn, *rm = R + (size_t)m * nn, *zm = Z + (size_t)m * nn;
                float pap = 0.0f; vDSP_dotpr(pm, 1, mpm, 1, &pap, nn);
                float al = (rz[m] > 1e-30 && pap > 1e-30f) ? (float)(rz[m] / (double)pap) : 0.0f;
                float nal = -al;
                vDSP_vsma(pm, 1, &al, wm, 1, wm, 1, nn);
                vDSP_vsma(mpm, 1, &nal, rm, 1, rm, 1, nn);
                if (cg + 1u < st->p_mode.cg_iters) {
                    vDSP_vmul(inv_md, 1, rm, 1, zm, 1, nn);
                    float rzn = 0.0f; vDSP_dotpr(rm, 1, zm, 1, &rzn, nn);
                    float bt = (rz[m] > 1e-30) ? (float)((double)rzn / rz[m]) : 0.0f;
                    rz[m] = (double)rzn;
                    vDSP_vsma(Pv + (size_t)m * nn, 1, &bt, zm, 1, Pv + (size_t)m * nn, 1, nn);
                }
            }
        }
        uint32_t w_ok = 0u;
        for (uint32_t m = 0u; m < P; m++) {
            float *wm = W + (size_t)m * nn;
            for (int pass = 0; pass < 2; pass++) {
                for (uint32_t j = 0u; j < P; j++) {
                    float d = 0.0f; vDSP_dotpr(Q + (size_t)j * nn, 1, wm, 1, &d, nn);
                    float nd = -d; vDSP_vsma(Q + (size_t)j * nn, 1, &nd, wm, 1, wm, 1, nn);
                }
                for (uint32_t j = 0u; j < w_ok; j++) {
                    float d = 0.0f; vDSP_dotpr(W + (size_t)j * nn, 1, wm, 1, &d, nn);
                    float nd = -d; vDSP_vsma(W + (size_t)j * nn, 1, &nd, wm, 1, wm, 1, nn);
                }
            }
            float n2 = 0.0f; vDSP_dotpr(wm, 1, wm, 1, &n2, nn);
            if (n2 > 1e-24f) {
                float inv = 1.0f / sqrtf(n2);
                vDSP_vsmul(wm, 1, &inv, W + (size_t)w_ok * nn, 1, nn);
                w_ok++;
            }
        }
        if (w_ok < P) memset(W + (size_t)w_ok * nn, 0, (size_t)(P - w_ok) * nn * 4u);
        es = apply_mg(W, AW, 0);
        if (es != BM_OK) return es;
        uint32_t S = P + w_ok;
        double H_rr[32 * 32], ev[32];
        for (uint32_t r = 0u; r < S; r++) {
            const float *vr = (r < P) ? (Q + (size_t)r * nn) : (W + (size_t)(r - P) * nn);
            for (uint32_t c = r; c < S; c++) {
                const float *ac = (c < P) ? (AQ + (size_t)c * nn) : (AW + (size_t)(c - P) * nn);
                float d = 0.0f; vDSP_dotpr(vr, 1, ac, 1, &d, nn);
                H_rr[r * S + c] = H_rr[c * S + r] = (double)d;
            }
        }
        phb_sym_eig_small(H_rr, ev, S);
        uint32_t ord[32];
        for (uint32_t i = 0u; i < S; i++) ord[i] = i;
        for (uint32_t i = 0u; i < P; i++) {
            uint32_t best = i;
            for (uint32_t j = i + 1u; j < S; j++) if (ev[ord[j]] > ev[ord[best]]) best = j;
            uint32_t t = ord[i]; ord[i] = ord[best]; ord[best] = t;
        }
        for (uint32_t m = 0u; m < P; m++) {
            uint32_t col = ord[m];
            float *qn = R + (size_t)m * nn, *aqn = Z + (size_t)m * nn;
            memset(qn, 0, nn * 4u); memset(aqn, 0, nn * 4u);
            for (uint32_t j = 0u; j < S; j++) {
                float cj = (float)H_rr[j * S + col];
                const float *vj = (j < P) ? (Q + (size_t)j * nn) : (W + (size_t)(j - P) * nn);
                const float *aj = (j < P) ? (AQ + (size_t)j * nn) : (AW + (size_t)(j - P) * nn);
                vDSP_vsma(vj, 1, &cj, qn, 1, qn, 1, nn);
                vDSP_vsma(aj, 1, &cj, aqn, 1, aqn, 1, nn);
            }
        }
        memcpy(Q, R, (size_t)P * nn * 4u);
        memcpy(AQ, Z, (size_t)P * nn * 4u);
    }
    float *out_ne = (float *)st->mg_out0.contents;
    for (uint32_t m = 0u; m < K; m++) {
        float b2 = 0.0f; vDSP_dotpr(Q + (size_t)m * nn, 1, AQ + (size_t)m * nn, 1, &b2, nn);
        out_ne[m] = (b2 > 0.0f) ? (sqrtf(b2) / k0) : 0.0f;
    }
    return BM_OK;
}

// ===========================================================================
// PILLAR 3 BASELINES: Wide-Angle Pade(1,1) BPM — vDSP+GCD, GCD10, MPSGraph
// ===========================================================================

static void base_bpm_cpu(BmPhVsState *st, int use_vdsp)
{
    const uint32_t B = st->p_bpm.batch, nx = st->p_bpm.nx, ns = st->p_bpm.n_steps;
    const float *pin = st->b_in0, *nin = st->b_in1;
    float *pout = st->b_out0;
    const double dx = (double)st->p_bpm.dx, dz = (double)st->p_bpm.dz;
    const double k0 = (2.0 * M_PI) / (double)st->p_bpm.wavelength;
    const double k02 = k0 * k0, nr2 = (double)st->p_bpm.n_ref * (double)st->p_bpm.n_ref;
    const double b0k = k0 * (double)st->p_bpm.n_ref;
    const double inv_dx2 = 1.0 / (dx * dx);
    const phb_c64 xi = phb_mk(1.0 / (4.0 * b0k * b0k), dz / (4.0 * b0k));
    const phb_c64 xic = phb_mk(xi.re, -xi.im);
    const phb_c64 off_l = phb_mk(xic.re * inv_dx2, xic.im * inv_dx2);
    const phb_c64 off_r = phb_mk(xi.re * inv_dx2, xi.im * inv_dx2);

    // Precompute diagonal & Thomas forward LU factors for z-invariant shared index
    float *w = st->w0; // [10 * nx] + PHVS_PARTS * 6 * nx
    float *dr_r = w + 0u * nx, *dr_i = w + 1u * nx;
    float *cp_r = w + 2u * nx, *cp_i = w + 3u * nx;
    float *id_r = w + 4u * nx, *id_i = w + 5u * nx;
    phb_c64 prev_cp = {0.0, 0.0};
    for (uint32_t i = 0u; i < nx; i++) {
        double nv = (double)nin[i];
        double pd = k02 * (nv * nv - nr2) - 2.0 * inv_dx2;
        phb_c64 dr = phb_mk(1.0 + xi.re * pd, xi.im * pd);
        dr_r[i] = (float)dr.re; dr_i[i] = (float)dr.im;
        phb_c64 bi = phb_mk(1.0 + xic.re * pd, xic.im * pd);
        phb_c64 den = (i == 0u) ? bi : phb_sub(bi, phb_mul(off_l, prev_cp));
        phb_c64 iden = phb_div(phb_mk(1.0, 0.0), den);
        id_r[i] = (float)iden.re; id_i[i] = (float)iden.im;
        prev_cp = (i + 1u < nx) ? phb_mul(off_l, iden) : phb_mk(0.0, 0.0);
        cp_r[i] = (float)prev_cp.re; cp_i[i] = (float)prev_cp.im;
    }
    const float olr = (float)off_l.re, oli = (float)off_l.im;
    const float orr = (float)off_r.re, ori = (float)off_r.im;
    float *twork = w + 6u * nx;

    dispatch_apply(PHVS_PARTS, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
                   ^(size_t tid) {
        uint32_t b0 = (uint32_t)(((uint64_t)B * tid) / PHVS_PARTS);
        uint32_t b1 = (uint32_t)(((uint64_t)B * (tid + 1u)) / PHVS_PARTS);
        float *pr = twork + tid * (size_t)(4u * nx);
        float *pi = pr + nx, *rr = pi + nx, *ri = rr + nx;
        DSPSplitComplex sp_d = {dr_r, dr_i};
        DSPSplitComplex sp_p = {pr, pi};
        DSPSplitComplex sp_r = {rr, ri};

        for (uint32_t b = b0; b < b1; b++) {
            const float *src = pin + (size_t)b * nx * 2u;
            for (uint32_t i = 0u; i < nx; i++) { pr[i] = src[i * 2u]; pi[i] = src[i * 2u + 1u]; }
            for (uint32_t s = 0u; s < ns; s++) {
                if (use_vdsp) {
                    vDSP_zvmul(&sp_d, 1, &sp_p, 1, &sp_r, 1, nx, 1);
                    for (uint32_t i = 0u; i < nx; i++) {
                        float sr = rr[i], si = ri[i];
                        if (i > 0u) {
                            sr += orr * pr[i - 1u] - ori * pi[i - 1u];
                            si += orr * pi[i - 1u] + ori * pr[i - 1u];
                        }
                        if (i + 1u < nx) {
                            sr += orr * pr[i + 1u] - ori * pi[i + 1u];
                            si += orr * pi[i + 1u] + ori * pr[i + 1u];
                        }
                        if (i > 0u) {
                            sr -= olr * rr[i - 1u] - oli * ri[i - 1u];
                            si -= olr * ri[i - 1u] + oli * rr[i - 1u];
                        }
                        rr[i] = sr * id_r[i] - si * id_i[i];
                        ri[i] = sr * id_i[i] + si * id_r[i];
                    }
                } else {
                    for (uint32_t i = 0u; i < nx; i++) {
                        float sr = dr_r[i] * pr[i] - dr_i[i] * pi[i];
                        float si = dr_r[i] * pi[i] + dr_i[i] * pr[i];
                        if (i > 0u) {
                            sr += orr * pr[i - 1u] - ori * pi[i - 1u];
                            si += orr * pi[i - 1u] + ori * pr[i - 1u];
                            sr -= olr * rr[i - 1u] - oli * ri[i - 1u];
                            si -= olr * ri[i - 1u] + oli * rr[i - 1u];
                        }
                        if (i + 1u < nx) {
                            sr += orr * pr[i + 1u] - ori * pi[i + 1u];
                            si += orr * pi[i + 1u] + ori * pr[i + 1u];
                        }
                        rr[i] = sr * id_r[i] - si * id_i[i];
                        ri[i] = sr * id_i[i] + si * id_r[i];
                    }
                }
                pr[nx - 1u] = rr[nx - 1u]; pi[nx - 1u] = ri[nx - 1u];
                for (int i = (int)nx - 2; i >= 0; i--) {
                    pr[i] = rr[i] - (cp_r[i] * pr[i + 1] - cp_i[i] * pi[i + 1]);
                    pi[i] = ri[i] - (cp_r[i] * pi[i + 1] + cp_i[i] * pr[i + 1]);
                }
            }
            float *dst = pout + (size_t)b * nx * 2u;
            for (uint32_t i = 0u; i < nx; i++) { dst[i * 2u] = pr[i]; dst[i * 2u + 1u] = pi[i]; }
        }
    });
}

// MPSGraph BPM: exact Crank-Nicolson single-step complex operator T = (I+xi*P)^{-1}(I+xi P)
// applied sequentially for all n_steps via ping-pong matrixMultiplication inside ONE CB
static void build_bpm_mpsgraphs(BmPhVsState *st)
{
    uint32_t B = st->p_bpm.batch, nx = st->p_bpm.nx;
    double dx = (double)st->p_bpm.dx, dz = (double)st->p_bpm.dz;
    double k0 = (2.0 * M_PI) / (double)st->p_bpm.wavelength;
    double k02 = k0 * k0, nr2 = (double)st->p_bpm.n_ref * (double)st->p_bpm.n_ref;
    double b0k = k0 * (double)st->p_bpm.n_ref, inv_dx2 = 1.0 / (dx * dx);
    phb_c64 xi = phb_mk(1.0 / (4.0 * b0k * b0k), dz / (4.0 * b0k));
    phb_c64 xic = phb_mk(xi.re, -xi.im);
    phb_c64 off_l = phb_mk(xic.re * inv_dx2, xic.im * inv_dx2);
    phb_c64 off_r = phb_mk(xi.re * inv_dx2, xi.im * inv_dx2);

    // Build exact real-block 2x2 step matrix T_re[nx, nx], T_im[nx, nx] (transposed for row-major psi * T^T)
    float *tr = (float *)st->mg_in1.contents;
    float *ti = (float *)st->mg_in2.contents;
    phb_c64 *cp = (phb_c64 *)malloc((size_t)nx * sizeof(phb_c64));
    phb_c64 *id = (phb_c64 *)malloc((size_t)nx * sizeof(phb_c64));
    phb_c64 *rhs = (phb_c64 *)malloc((size_t)nx * sizeof(phb_c64));
    phb_c64 *dr = (phb_c64 *)malloc((size_t)nx * sizeof(phb_c64));
    if (!cp || !id || !rhs || !dr) { free(cp); free(id); free(rhs); free(dr); return; }
    for (uint32_t i = 0u; i < nx; i++) {
        double nv = (double)st->b_in1[i];
        double pd = k02 * (nv * nv - nr2) - 2.0 * inv_dx2;
        dr[i] = phb_mk(1.0 + xi.re * pd, xi.im * pd);
        phb_c64 bi = phb_mk(1.0 + xic.re * pd, xic.im * pd);
        phb_c64 den = (i == 0u) ? bi : phb_sub(bi, phb_mul(off_l, cp[i - 1u]));
        id[i] = phb_div(phb_mk(1.0, 0.0), den);
        cp[i] = (i + 1u < nx) ? phb_mul(off_l, id[i]) : phb_mk(0.0, 0.0);
    }
    for (uint32_t col = 0u; col < nx; col++) {
        for (uint32_t i = 0u; i < nx; i++) {
            phb_c64 r = (i == col) ? dr[i]
                      : ((i + 1u == col || col + 1u == i) ? off_r : phb_mk(0.0, 0.0));
            if (i > 0u) r = phb_sub(r, phb_mul(off_l, rhs[i - 1u]));
            rhs[i] = phb_mul(r, id[i]);
        }
        for (int i = (int)nx - 2; i >= 0; i--) {
            rhs[i] = phb_sub(rhs[i], phb_mul(cp[i], rhs[i + 1]));
        }
        for (uint32_t row = 0u; row < nx; row++) {
            tr[(size_t)col * nx + row] = (float)rhs[row].re;
            ti[(size_t)col * nx + row] = (float)rhs[row].im;
        }
    }
    free(cp); free(id); free(rhs); free(dr);

    NSArray<NSNumber *> *shP = @[@(B), @(nx)];
    NSArray<NSNumber *> *shT = @[@(nx), @(nx)];
    MPSGraph *g = [MPSGraph new];
    MPSGraphTensor *pr = [g placeholderWithShape:shP dataType:MPSDataTypeFloat32 name:@"pr"];
    MPSGraphTensor *pi = [g placeholderWithShape:shP dataType:MPSDataTypeFloat32 name:@"pi"];
    MPSGraphTensor *Tr = [g placeholderWithShape:shT dataType:MPSDataTypeFloat32 name:@"Tr"];
    MPSGraphTensor *Ti = [g placeholderWithShape:shT dataType:MPSDataTypeFloat32 name:@"Ti"];
    MPSGraphTensor *or_t = [g subtractionWithPrimaryTensor:[g matrixMultiplicationWithPrimaryTensor:pr secondaryTensor:Tr name:nil]
                                           secondaryTensor:[g matrixMultiplicationWithPrimaryTensor:pi secondaryTensor:Ti name:nil] name:@"or"];
    MPSGraphTensor *oi_t = [g additionWithPrimaryTensor:[g matrixMultiplicationWithPrimaryTensor:pr secondaryTensor:Ti name:nil]
                                        secondaryTensor:[g matrixMultiplicationWithPrimaryTensor:pi secondaryTensor:Tr name:nil] name:@"oi"];

    MPSGraphTensorData *td_a0 = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_a0 shape:shP dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_a1 = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_a1 shape:shP dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_a2 = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_a2 shape:shP dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_a3 = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_a3 shape:shP dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_tr = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_in1 shape:shT dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_ti = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_in2 shape:shT dataType:MPSDataTypeFloat32];
    NSDictionary *f0 = @{pr: td_a0, pi: td_a1, Tr: td_tr, Ti: td_ti};
    NSDictionary *r0 = @{or_t: td_a2, oi_t: td_a3};
    NSDictionary *f1 = @{pr: td_a2, pi: td_a3, Tr: td_tr, Ti: td_ti};
    NSDictionary *r1 = @{or_t: td_a0, oi_t: td_a1};

    st->mg_s0[0] = phvs_compile_step(g, f0, r0, MPSGraphOptimizationLevel1, 1);
    st->mg_s0[1] = phvs_compile_step(g, f0, r0, MPSGraphOptimizationLevel0, 1);
    st->mg_s0[2] = phvs_compile_step(g, f0, r0, MPSGraphOptimizationLevel1, 0);
    st->mg_s0[3] = phvs_compile_step(g, f0, r0, MPSGraphOptimizationLevel0, 0);
    for (int v = 0; v < 4; v++) st->mg_s1[v] = phvs_clone_step(st->mg_s0[v], f1, r1);
}

static bm_status base_bpm_mpsg(BmPhVsState *st, int var, int use_ev)
{
    if (st->mg_s0[var] == nil || st->mg_s1[var] == nil) return BM_ERR_UNSUPPORTED;
    uint32_t B = st->p_bpm.batch, nx = st->p_bpm.nx, ns = st->p_bpm.n_steps;
    const float *pin = st->b_in0;
    float *ar = (float *)st->mg_a0.contents, *ai = (float *)st->mg_a1.contents;
    for (size_t i = 0u; i < (size_t)B * nx; i++) { ar[i] = pin[i * 2u]; ai[i] = pin[i * 2u + 1u]; }
    @autoreleasepool {
        MPSCommandBuffer *mcb = [MPSCommandBuffer commandBufferFromCommandQueue:g_phvs_q];
        if (mcb == nil) return BM_ERR_METAL;
        for (uint32_t s = 0u; s < ns; s++) {
            bm_status es = phvs_encode_step(mcb, (s & 1u) ? st->mg_s1[var] : st->mg_s0[var]);
            if (es != BM_OK) return es;
        }
        bm_status ws = wait_cb_phvs(mcb, use_ev);
        if (ws != BM_OK) return ws;
    }
    const float *fr = (const float *)((ns & 1u) ? st->mg_a2.contents : st->mg_a0.contents);
    const float *fi = (const float *)((ns & 1u) ? st->mg_a3.contents : st->mg_a1.contents);
    float *dst = (float *)st->mg_out0.contents;
    for (size_t i = 0u; i < (size_t)B * nx; i++) { dst[i * 2u] = fr[i]; dst[i * 2u + 1u] = fi[i]; }
    return BM_OK;
}

// ===========================================================================
// PILLAR 4 BASELINES: GNLSE Strang SSFM — vDSP FFT+GCD, GCD10, MPSGraph FFT
// ===========================================================================

static void phb_fft_f32_inplace(float *re, float *im, uint32_t n, float dir)
{
    for (uint32_t i = 1u, j = 0u; i < n; i++) {
        uint32_t bit = n >> 1u;
        for (; (j & bit) != 0u; bit >>= 1u) j ^= bit;
        j ^= bit;
        if (i < j) {
            float tr = re[i], ti = im[i];
            re[i] = re[j]; im[i] = im[j]; re[j] = tr; im[j] = ti;
        }
    }
    for (uint32_t len = 2u; len <= n; len <<= 1u) {
        uint32_t half = len >> 1u;
        double ang_s = (double)dir * (2.0 * M_PI) / (double)len;
        for (uint32_t i = 0u; i < n; i += len) {
            for (uint32_t j = 0u; j < half; j++) {
                double a = ang_s * (double)j;
                float wr = (float)cos(a), wi = (float)sin(a);
                float ur = re[i + j], ui = im[i + j];
                float vr = re[i + j + half], vi = im[i + j + half];
                float tr = vr * wr - vi * wi, ti = vr * wi + vi * wr;
                re[i + j] = ur + tr; im[i + j] = ui + ti;
                re[i + j + half] = ur - tr; im[i + j + half] = ui - ti;
            }
        }
    }
    if (dir > 0.0f) {
        float inv = 1.0f / (float)n;
        for (uint32_t i = 0u; i < n; i++) { re[i] *= inv; im[i] *= inv; }
    }
}

static void base_nlse_cpu(BmPhVsState *st, int use_vdsp)
{
    const uint32_t B = st->p_nlse.batch, N = st->p_nlse.n_fft, ns = st->p_nlse.n_steps;
    const float *fin = st->b_in0, *fb = st->b_in1;
    float *fout = st->b_out0;
    const float beta2 = fb[0], beta3 = fb[1], alpha = fb[2], gamma = fb[3], f_r = fb[4];
    const double dz = (double)st->p_nlse.dz;
    const double dw = (2.0 * M_PI) / ((double)N * (double)st->p_nlse.dt);
    // Precomputed linear half-step & full-step dispersion multipliers in st->w0[0..4*N]
    float *dh_r = st->w0 + 0u * N, *dh_i = st->w0 + 1u * N;
    float *df_r = st->w0 + 2u * N, *df_i = st->w0 + 3u * N;
    float *rh_r = st->w0 + 4u * N, *rh_i = st->w0 + 5u * N;
    for (uint32_t k = 0u; k < N; k++) {
        int sk = (k <= N / 2u) ? (int)k : (int)k - (int)N;
        double w = (double)sk * dw;
        double att_h = exp(-0.25 * (double)alpha * dz);
        double att_f = exp(-0.5 * (double)alpha * dz);
        double ph = (0.5 * (double)beta2 * w * w - (1.0 / 6.0) * (double)beta3 * w * w * w) * dz;
        dh_r[k] = (float)(att_h * cos(0.5 * ph)); dh_i[k] = (float)(att_h * sin(0.5 * ph));
        df_r[k] = (float)(att_f * cos(ph));       df_i[k] = (float)(att_f * sin(ph));
        rh_r[k] = st->raman_h[k * 2u];            rh_i[k] = st->raman_h[k * 2u + 1u];
    }
    float *twork = st->w0 + 6u * N;
    const FFTSetup setup = st->vdsp_fft;
    const vDSP_Length lg2 = (vDSP_Length)st->vdsp_log2n;
    const float inv_n = 1.0f / (float)N;
    const int iN = (int)N;

    dispatch_apply(PHVS_PARTS, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
                   ^(size_t tid) {
        uint32_t b0 = (uint32_t)(((uint64_t)B * tid) / PHVS_PARTS);
        uint32_t b1 = (uint32_t)(((uint64_t)B * (tid + 1u)) / PHVS_PARTS);
        float *ar = twork + tid * (size_t)(7u * N);
        float *ai = ar + N, *tr = ai + N, *ti = tr + N;
        float *ph = ti + N, *cs = ph + N, *sn = cs + N;
        DSPSplitComplex sp_a = {ar, ai}, sp_t = {tr, ti};
        DSPSplitComplex sp_dh = {dh_r, dh_i}, sp_df = {df_r, df_i}, sp_rh = {rh_r, rh_i};

        for (uint32_t b = b0; b < b1; b++) {
            const float *src = fin + (size_t)b * N * 2u;
            for (uint32_t i = 0u; i < N; i++) { ar[i] = src[i * 2u]; ai[i] = src[i * 2u + 1u]; }
            // Initial half linear step
            if (use_vdsp) {
                vDSP_fft_zip(setup, &sp_a, 1, lg2, kFFTDirection_Forward);
                vDSP_zvmul(&sp_a, 1, &sp_dh, 1, &sp_a, 1, N, 1);
                vDSP_fft_zip(setup, &sp_a, 1, lg2, kFFTDirection_Inverse);
                vDSP_vsmul(ar, 1, &inv_n, ar, 1, N);
                vDSP_vsmul(ai, 1, &inv_n, ai, 1, N);
            } else {
                phb_fft_f32_inplace(ar, ai, N, -1.0f);
                for (uint32_t k = 0u; k < N; k++) {
                    float nr = ar[k] * dh_r[k] - ai[k] * dh_i[k];
                    float ni = ar[k] * dh_i[k] + ai[k] * dh_r[k];
                    ar[k] = nr; ai[k] = ni;
                }
                phb_fft_f32_inplace(ar, ai, N, +1.0f);
            }
            for (uint32_t s = 0u; s < ns; s++) {
                // Nonlinear step (Kerr + delayed Raman)
                if (f_r > 0.0f) {
                    for (uint32_t i = 0u; i < N; i++) { tr[i] = ar[i] * ar[i] + ai[i] * ai[i]; ti[i] = 0.0f; }
                    if (use_vdsp) {
                        vDSP_fft_zip(setup, &sp_t, 1, lg2, kFFTDirection_Forward);
                        vDSP_zvmul(&sp_t, 1, &sp_rh, 1, &sp_t, 1, N, 1);
                        vDSP_fft_zip(setup, &sp_t, 1, lg2, kFFTDirection_Inverse);
                        for (uint32_t i = 0u; i < N; i++) {
                            float ieff = (1.0f - f_r) * (ar[i] * ar[i] + ai[i] * ai[i]) + f_r * tr[i] * inv_n;
                            ph[i] = gamma * (float)dz * ieff;
                        }
                        vvsincosf(sn, cs, ph, &iN);
                        for (uint32_t i = 0u; i < N; i++) {
                            float nr = ar[i] * cs[i] - ai[i] * sn[i];
                            float ni = ar[i] * sn[i] + ai[i] * cs[i];
                            ar[i] = nr; ai[i] = ni;
                        }
                    } else {
                        phb_fft_f32_inplace(tr, ti, N, -1.0f);
                        for (uint32_t k = 0u; k < N; k++) {
                            float nr = tr[k] * rh_r[k] - ti[k] * rh_i[k];
                            float ni = tr[k] * rh_i[k] + ti[k] * rh_r[k];
                            tr[k] = nr; ti[k] = ni;
                        }
                        phb_fft_f32_inplace(tr, ti, N, +1.0f);
                        for (uint32_t i = 0u; i < N; i++) {
                            float ieff = (1.0f - f_r) * (ar[i] * ar[i] + ai[i] * ai[i]) + f_r * tr[i];
                            float p = gamma * (float)dz * ieff;
                            float c = cosf(p), si = sinf(p);
                            float nr = ar[i] * c - ai[i] * si, ni = ar[i] * si + ai[i] * c;
                            ar[i] = nr; ai[i] = ni;
                        }
                    }
                } else {
                    for (uint32_t i = 0u; i < N; i++) ph[i] = gamma * (float)dz * (ar[i] * ar[i] + ai[i] * ai[i]);
                    if (use_vdsp) vvsincosf(sn, cs, ph, &iN);
                    else for (uint32_t i = 0u; i < N; i++) { cs[i] = cosf(ph[i]); sn[i] = sinf(ph[i]); }
                    for (uint32_t i = 0u; i < N; i++) {
                        float nr = ar[i] * cs[i] - ai[i] * sn[i];
                        float ni = ar[i] * sn[i] + ai[i] * cs[i];
                        ar[i] = nr; ai[i] = ni;
                    }
                }
                // Merged full linear step (or final half linear step)
                int is_last = (s + 1u == ns);
                if (use_vdsp) {
                    vDSP_fft_zip(setup, &sp_a, 1, lg2, kFFTDirection_Forward);
                    vDSP_zvmul(&sp_a, 1, is_last ? &sp_dh : &sp_df, 1, &sp_a, 1, N, 1);
                    vDSP_fft_zip(setup, &sp_a, 1, lg2, kFFTDirection_Inverse);
                    vDSP_vsmul(ar, 1, &inv_n, ar, 1, N);
                    vDSP_vsmul(ai, 1, &inv_n, ai, 1, N);
                } else {
                    const float *dr = is_last ? dh_r : df_r, *di = is_last ? dh_i : df_i;
                    phb_fft_f32_inplace(ar, ai, N, -1.0f);
                    for (uint32_t k = 0u; k < N; k++) {
                        float nr = ar[k] * dr[k] - ai[k] * di[k];
                        float ni = ar[k] * di[k] + ai[k] * dr[k];
                        ar[k] = nr; ai[k] = ni;
                    }
                    phb_fft_f32_inplace(ar, ai, N, +1.0f);
                }
            }
            float *dst = fout + (size_t)b * N * 2u;
            for (uint32_t i = 0u; i < N; i++) { dst[i * 2u] = ar[i]; dst[i * 2u + 1u] = ai[i]; }
        }
    });
}

// MPSGraph NLSE: single symmetric Strang SSFM step (D/2 -> N(Kerr+Raman FFT) -> D/2)
// ping-ponged n_steps times inside ONE MPSCommandBuffer using native MPSGraph FFT
static void build_nlse_mpsgraphs(BmPhVsState *st)
{
    uint32_t B = st->p_nlse.batch, N = st->p_nlse.n_fft;
    const float *fb = st->b_in1;
    double beta2 = (double)fb[0], beta3 = (double)fb[1], alpha = (double)fb[2];
    double gamma = (double)fb[3], f_r = (double)fb[4];
    double dz = (double)st->p_nlse.dz;
    double dw = (2.0 * M_PI) / ((double)N * (double)st->p_nlse.dt);

    float *dh = (float *)st->mg_in1.contents; // [N * 2] complex half-step dispersion
    float *rh = (float *)st->mg_in2.contents; // [N * 2] complex Raman H
    for (uint32_t k = 0u; k < N; k++) {
        int sk = (k <= N / 2u) ? (int)k : (int)k - (int)N;
        double w = (double)sk * dw;
        double att_h = exp(-0.25 * alpha * dz);
        double ph_h = 0.5 * (0.5 * beta2 * w * w - (1.0 / 6.0) * beta3 * w * w * w) * dz;
        dh[k * 2u + 0u] = (float)(att_h * cos(ph_h));
        dh[k * 2u + 1u] = (float)(att_h * sin(ph_h));
        rh[k * 2u + 0u] = st->raman_h[k * 2u + 0u];
        rh[k * 2u + 1u] = st->raman_h[k * 2u + 1u];
    }

    NSArray<NSNumber *> *shA = @[@(B), @(N)];
    NSArray<NSNumber *> *shK = @[@1, @(N)];
    MPSGraph *g = [MPSGraph new];
    MPSGraphTensor *Ain = [g placeholderWithShape:shA dataType:MPSDataTypeComplexFloat32 name:@"A"];
    MPSGraphTensor *Dh  = [g placeholderWithShape:shK dataType:MPSDataTypeComplexFloat32 name:@"Dh"];
    MPSGraphTensor *Rh  = [g placeholderWithShape:shK dataType:MPSDataTypeComplexFloat32 name:@"Rh"];

    MPSGraphFFTDescriptor *fd_f = [MPSGraphFFTDescriptor descriptor];
    fd_f.inverse = NO; fd_f.scalingMode = MPSGraphFFTScalingModeNone;
    MPSGraphFFTDescriptor *fd_i = [MPSGraphFFTDescriptor descriptor];
    fd_i.inverse = YES; fd_i.scalingMode = MPSGraphFFTScalingModeSize;

    // Half linear step D(dz/2)
    MPSGraphTensor *Af1 = [g fastFourierTransformWithTensor:Ain axes:@[@1] descriptor:fd_f name:nil];
    MPSGraphTensor *A1 = [g fastFourierTransformWithTensor:[g multiplicationWithPrimaryTensor:Af1 secondaryTensor:Dh name:nil]
                                                      axes:@[@1] descriptor:fd_i name:nil];
    // Nonlinear step N(dz): |A1|^2 + delayed Raman FFT convolution
    MPSGraphTensor *ar = [g realPartOfTensor:A1 name:nil];
    MPSGraphTensor *ai = [g imaginaryPartOfTensor:A1 name:nil];
    MPSGraphTensor *I_inst = [g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:ar secondaryTensor:ar name:nil]
                                          secondaryTensor:[g multiplicationWithPrimaryTensor:ai secondaryTensor:ai name:nil] name:nil];
    MPSGraphTensor *I_eff = I_inst;
    if (f_r > 0.0) {
        MPSGraphTensor *z0 = [g constantWithScalar:0.0 dataType:MPSDataTypeFloat32];
        MPSGraphTensor *Ic = [g complexTensorWithRealTensor:I_inst imaginaryTensor:[g multiplicationWithPrimaryTensor:I_inst secondaryTensor:z0 name:nil] name:nil];
        MPSGraphTensor *If = [g fastFourierTransformWithTensor:Ic axes:@[@1] descriptor:fd_f name:nil];
        MPSGraphTensor *Ir = [g realPartOfTensor:[g fastFourierTransformWithTensor:[g multiplicationWithPrimaryTensor:If secondaryTensor:Rh name:nil]
                                                                              axes:@[@1] descriptor:fd_i name:nil] name:nil];
        MPSGraphTensor *c1mf = [g constantWithScalar:(1.0 - f_r) dataType:MPSDataTypeFloat32];
        MPSGraphTensor *cfr = [g constantWithScalar:f_r dataType:MPSDataTypeFloat32];
        I_eff = [g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:c1mf secondaryTensor:I_inst name:nil]
                             secondaryTensor:[g multiplicationWithPrimaryTensor:cfr secondaryTensor:Ir name:nil] name:nil];
    }
    MPSGraphTensor *cgdz = [g constantWithScalar:(gamma * dz) dataType:MPSDataTypeFloat32];
    MPSGraphTensor *phi = [g multiplicationWithPrimaryTensor:cgdz secondaryTensor:I_eff name:nil];
    MPSGraphTensor *ep = [g complexTensorWithRealTensor:[g cosWithTensor:phi name:nil]
                                        imaginaryTensor:[g sinWithTensor:phi name:nil] name:nil];
    MPSGraphTensor *A2 = [g multiplicationWithPrimaryTensor:A1 secondaryTensor:ep name:nil];
    // Second half linear step D(dz/2)
    MPSGraphTensor *Af2 = [g fastFourierTransformWithTensor:A2 axes:@[@1] descriptor:fd_f name:nil];
    MPSGraphTensor *Aout = [g fastFourierTransformWithTensor:[g multiplicationWithPrimaryTensor:Af2 secondaryTensor:Dh name:nil]
                                                        axes:@[@1] descriptor:fd_i name:@"Aout"];

    MPSGraphTensorData *td_a0 = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_a0 shape:shA dataType:MPSDataTypeComplexFloat32];
    MPSGraphTensorData *td_a1 = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_a1 shape:shA dataType:MPSDataTypeComplexFloat32];
    MPSGraphTensorData *td_dh = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_in1 shape:shK dataType:MPSDataTypeComplexFloat32];
    MPSGraphTensorData *td_rh = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_in2 shape:shK dataType:MPSDataTypeComplexFloat32];
    NSDictionary *f0 = @{Ain: td_a0, Dh: td_dh, Rh: td_rh}, *r0 = @{Aout: td_a1};
    NSDictionary *f1 = @{Ain: td_a1, Dh: td_dh, Rh: td_rh}, *r1 = @{Aout: td_a0};

    st->mg_s0[0] = phvs_compile_step(g, f0, r0, MPSGraphOptimizationLevel1, 1);
    st->mg_s0[1] = phvs_compile_step(g, f0, r0, MPSGraphOptimizationLevel0, 1);
    st->mg_s0[2] = phvs_compile_step(g, f0, r0, MPSGraphOptimizationLevel1, 0);
    st->mg_s0[3] = phvs_compile_step(g, f0, r0, MPSGraphOptimizationLevel0, 0);
    for (int v = 0; v < 4; v++) st->mg_s1[v] = phvs_clone_step(st->mg_s0[v], f1, r1);
}

static bm_status base_nlse_mpsg(BmPhVsState *st, int var, int use_ev)
{
    if (st->mg_s0[var] == nil || st->mg_s1[var] == nil) return BM_ERR_UNSUPPORTED;
    uint32_t B = st->p_nlse.batch, N = st->p_nlse.n_fft, ns = st->p_nlse.n_steps;
    memcpy(st->mg_a0.contents, st->b_in0, (size_t)B * N * 8u);
    @autoreleasepool {
        MPSCommandBuffer *mcb = [MPSCommandBuffer commandBufferFromCommandQueue:g_phvs_q];
        if (mcb == nil) return BM_ERR_METAL;
        for (uint32_t s = 0u; s < ns; s++) {
            bm_status es = phvs_encode_step(mcb, (s & 1u) ? st->mg_s1[var] : st->mg_s0[var]);
            if (es != BM_OK) return es;
        }
        bm_status ws = wait_cb_phvs(mcb, use_ev);
        if (ws != BM_OK) return ws;
    }
    const void *src = (ns & 1u) ? st->mg_a1.contents : st->mg_a0.contents;
    memcpy(st->mg_out0.contents, src, (size_t)B * N * 8u);
    return BM_OK;
}

// ===========================================================================
// PILLAR 5 BASELINES: 2D Photonic-Crystal PWE — Accelerate $NEWLAPACK cheevd_
// + 10c GCD, and zero-malloc 10c GCD
// ===========================================================================

static void base_pwe_lapack(BmPhVsState *st)
{
    const uint32_t K = st->p_pwe.n_kpts, N = st->p_pwe.n_pw, nb = st->p_pwe.n_bands;
    const float *kp = st->b_in0, *gv = st->b_in1, *ei = st->b_in2;
    float *freq_out = st->b_out0;
    const float f_fac = st->p_pwe.lattice_a / (float)(2.0 * M_PI);
    const size_t lwork = st->lap_lwork, lrwork = st->lap_lrwork, liwork = st->lap_liwork;
    const size_t mat_stride = (size_t)N * N * 2u + lwork * 2u;
    const size_t rw_stride = (size_t)N + lrwork;
    float *w0 = st->w0, *w1 = st->w1;
    int *iw0 = st->iw0;

    dispatch_apply(PHVS_PARTS, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
                   ^(size_t tid) {
        uint32_t k0 = (uint32_t)(((uint64_t)K * tid) / PHVS_PARTS);
        uint32_t k1 = (uint32_t)(((uint64_t)K * (tid + 1u)) / PHVS_PARTS);
        __LAPACK_float_complex *A = (__LAPACK_float_complex *)(w0 + tid * mat_stride);
        __LAPACK_float_complex *work = A + (size_t)N * N;
        float *evals = w1 + tid * rw_stride;
        float *rwork = evals + N;
        __LAPACK_int *iwork = (__LAPACK_int *)(iw0 + tid * liwork);
        __LAPACK_int n_i = (__LAPACK_int)N;
        __LAPACK_int lw = (__LAPACK_int)lwork, lrw = (__LAPACK_int)lrwork, liw = (__LAPACK_int)liwork;
        __LAPACK_int info = 0;
        float qx[81], qy[81];

        for (uint32_t k = k0; k < k1; k++) {
            float kx = kp[k * 2u], ky = kp[k * 2u + 1u];
            for (uint32_t m = 0u; m < N; m++) {
                qx[m] = kx + gv[m * 2u];
                qy[m] = ky + gv[m * 2u + 1u];
            }
            float *Af = (float *)A;
            // Column-major upper triangle for cheevd_("N", "U", ...)
            for (uint32_t n = 0u; n < N; n++) {
                for (uint32_t m = 0u; m <= n; m++) {
                    float kf = qx[m] * qx[n] + qy[m] * qy[n];
                    uint32_t i1 = (m * N + n) * 2u, i2 = (n * N + m) * 2u;
                    float er = 0.5f * (ei[i1] + ei[i2]);
                    float eim = (m == n) ? 0.0f : (0.5f * (ei[i1 + 1u] - ei[i2 + 1u]));
                    Af[((size_t)n * N + m) * 2u + 0u] = kf * er;
                    Af[((size_t)n * N + m) * 2u + 1u] = kf * eim;
                }
            }
            cheevd_("N", "U", &n_i, A, &n_i, evals, work, &lw, rwork, &lrw, iwork, &liw, &info);
            for (uint32_t m = 0u; m < nb; m++) {
                float ev = evals[m];
                freq_out[(size_t)k * nb + m] = sqrtf(ev > 0.0f ? ev : 0.0f) * f_fac;
            }
        }
    });
}

static void base_pwe_gcd10(BmPhVsState *st)
{
    const uint32_t K = st->p_pwe.n_kpts, N = st->p_pwe.n_pw, nb = st->p_pwe.n_bands;
    const float *kp = st->b_in0, *gv = st->b_in1, *ei = st->b_in2;
    float *freq_out = st->b_out0;
    const double f_fac = (double)st->p_pwe.lattice_a / (2.0 * M_PI);
    const size_t d_stride = (size_t)N * N * 2u + 8u * N;
    double *dw0 = st->dw0;

    dispatch_apply(PHVS_PARTS, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
                   ^(size_t tid) {
        uint32_t k0 = (uint32_t)(((uint64_t)K * tid) / PHVS_PARTS);
        uint32_t k1 = (uint32_t)(((uint64_t)K * (tid + 1u)) / PHVS_PARTS);
        phb_c64 *A = (phb_c64 *)(dw0 + tid * d_stride);
        phb_c64 *v = A + (size_t)N * N;
        phb_c64 *pv = v + N;
        phb_c64 *wv = pv + N;
        double *d = (double *)(wv + N);
        double *e = d + N;
        double qx[81], qy[81];

        for (uint32_t kb = k0; kb < k1; kb++) {
            double kx = (double)kp[kb * 2u], ky = (double)kp[kb * 2u + 1u];
            for (uint32_t m = 0u; m < N; m++) {
                qx[m] = kx + (double)gv[m * 2u];
                qy[m] = ky + (double)gv[m * 2u + 1u];
            }
            double mx = 0.0;
            for (uint32_t m = 0u; m < N; m++) {
                for (uint32_t n = m; n < N; n++) {
                    double kf = qx[m] * qx[n] + qy[m] * qy[n];
                    uint32_t i1 = (m * N + n) * 2u, i2 = (n * N + m) * 2u;
                    double er = 0.5 * ((double)ei[i1] + (double)ei[i2]);
                    double eim = (m == n) ? 0.0 : (0.5 * ((double)ei[i1 + 1u] - (double)ei[i2 + 1u]));
                    phb_c64 val = phb_mk(kf * er, kf * eim);
                    A[m * N + n] = val;
                    double av = fmax(fabs(val.re), fabs(val.im));
                    if (av > mx) mx = av;
                }
            }
            if (mx == 0.0) {
                for (uint32_t m = 0u; m < nb; m++) freq_out[(size_t)kb * nb + m] = 0.0f;
                continue;
            }
            double inv_mx = 1.0 / mx;
            for (uint32_t m = 0u; m < N; m++) {
                for (uint32_t n = m; n < N; n++) { A[m * N + n].re *= inv_mx; A[m * N + n].im *= inv_mx; }
            }
            // Complex Hermitian Householder tridiagonalization (upper triangle)
            e[0] = 0.0;
            for (uint32_t k = 0u; k + 1u < N; k++) {
                uint32_t m = N - 1u - k;
                phb_c64 x0 = phb_mk(A[k * N + (k + 1u)].re, -A[k * N + (k + 1u)].im);
                double sig2 = 0.0;
                for (uint32_t i = 1u; i < m; i++) {
                    phb_c64 xi = A[k * N + (k + 1u + i)];
                    sig2 += xi.re * xi.re + xi.im * xi.im;
                }
                if (sig2 == 0.0 && x0.im == 0.0) { e[k + 1u] = x0.re; continue; }
                double r = sqrt(phb_abs2(x0) + sig2);
                double gam = (x0.re <= 0.0) ? r : -r;
                e[k + 1u] = gam;
                phb_c64 tau = phb_mk((gam - x0.re) / gam, -x0.im / gam);
                phb_c64 den = phb_mk(x0.re - gam, x0.im);
                v[0] = phb_mk(1.0, 0.0);
                for (uint32_t i = 1u; i < m; i++) {
                    phb_c64 xi = phb_mk(A[k * N + (k + 1u + i)].re, -A[k * N + (k + 1u + i)].im);
                    v[i] = phb_div(xi, den);
                }
                if (m == 1u) continue;
                for (uint32_t i = 0u; i < m; i++) {
                    phb_c64 acc = {0.0, 0.0};
                    uint32_t row = k + 1u + i;
                    for (uint32_t j = 0u; j < m; j++) {
                        uint32_t col = k + 1u + j;
                        phb_c64 aij = (j >= i) ? A[row * N + col]
                                               : phb_mk(A[col * N + row].re, -A[col * N + row].im);
                        acc = phb_add(acc, phb_mul(aij, v[j]));
                    }
                    pv[i] = phb_mul(tau, acc);
                }
                double vr = 0.0, vi = 0.0;
                for (uint32_t i = 0u; i < m; i++) {
                    vr += v[i].re * pv[i].re + v[i].im * pv[i].im;
                    vi += v[i].re * pv[i].im - v[i].im * pv[i].re;
                }
                double ac = -0.5 * (tau.re * vr + tau.im * vi);
                for (uint32_t i = 0u; i < m; i++) wv[i] = phb_mk(pv[i].re + ac * v[i].re, pv[i].im + ac * v[i].im);
                for (uint32_t i = 0u; i < m; i++) {
                    uint32_t row = k + 1u + i;
                    for (uint32_t j = i; j < m; j++) {
                        uint32_t col = k + 1u + j;
                        phb_c64 wjc = phb_mk(wv[j].re, -wv[j].im), vjc = phb_mk(v[j].re, -v[j].im);
                        phb_c64 upd = phb_add(phb_mul(v[i], wjc), phb_mul(wv[i], vjc));
                        A[row * N + col] = phb_sub(A[row * N + col], upd);
                    }
                    A[row * N + row].im = 0.0;
                }
            }
            for (uint32_t i = 0u; i < N; i++) d[i] = A[i * N + i].re;
            for (uint32_t i = 1u; i < N; i++) e[i - 1u] = e[i];
            e[N - 1u] = 0.0;
            // Implicit Wilkinson-shift QR (eigenvalues only)
            double f = 0.0, tst1 = 0.0;
            for (uint32_t l = 0u; l < N; l++) {
                tst1 = fmax(tst1, fabs(d[l]) + fabs(e[l]));
                uint32_t m = l;
                while (m < N && fabs(e[m]) > 1e-15 * tst1) m++;
                if (m > l) {
                    for (int it = 0; it < 120 && fabs(e[l]) > 1e-15 * tst1; it++) {
                        double g = d[l], p = (d[l + 1u] - g) / (2.0 * e[l]);
                        double r = hypot(p, 1.0);
                        if (p < 0.0) r = -r;
                        d[l] = e[l] / (p + r); d[l + 1u] = e[l] * (p + r);
                        double dl1 = d[l + 1u], h = g - d[l];
                        for (uint32_t i = l + 2u; i < N; i++) d[i] -= h;
                        f += h;
                        p = d[m];
                        double c = 1.0, c2 = 1.0, c3 = 1.0, el1 = e[l + 1u], s = 0.0, s2 = 0.0;
                        for (int i = (int)m - 1; i >= (int)l; i--) {
                            c3 = c2; c2 = c; s2 = s;
                            g = c * e[i]; h = c * p; r = hypot(p, e[i]);
                            e[i + 1] = s * r; s = e[i] / r; c = p / r;
                            p = c * d[i] - s * g;
                            d[i + 1] = h + s * (c * g + s * d[i]);
                        }
                        p = -s * s2 * c3 * el1 * e[l] / dl1;
                        e[l] = s * p; d[l] = c * p;
                    }
                }
                d[l] += f; e[l] = 0.0;
            }
            for (uint32_t m = 0u; m < nb; m++) {
                uint32_t best = m;
                for (uint32_t n = m + 1u; n < N; n++) if (d[n] < d[best]) best = n;
                double t = d[m]; d[m] = d[best]; d[best] = t;
                double ev = d[m] * mx;
                freq_out[(size_t)kb * nb + m] = (float)(sqrt(ev > 0.0 ? ev : 0.0) * f_fac);
            }
        }
    });
}

// ===========================================================================
// PILLAR 6 BASELINES: Clements MZI + Microring Bank — vForce+GCD & GCD10
// ===========================================================================

static void base_circuit_cpu(BmPhVsState *st, int use_vforce)
{
    const uint32_t B = st->p_cir.n_sweeps, N = st->p_cir.n_ports;
    const uint32_t nm = (N * (N - 1u)) / 2u;
    const float *lams = st->b_in0, *mzi = st->b_in1, *ph_in = st->b_in2, *ring = st->b_in3;
    float *s_out = st->b_out0, *p_out = st->b_out1;
    const float lam_ref = st->p_cir.lambda_ref;
    const size_t t_stride = (size_t)N * N * 2u + (size_t)nm * 6u + (size_t)N * 6u;
    float *w0 = st->w0;

    dispatch_apply(PHVS_PARTS, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
                   ^(size_t tid) {
        uint32_t b0 = (uint32_t)(((uint64_t)B * tid) / PHVS_PARTS);
        uint32_t b1 = (uint32_t)(((uint64_t)B * (tid + 1u)) / PHVS_PARTS);
        float *sr = w0 + tid * t_stride;
        float *si = sr + (size_t)N * N;
        float *th_v = si + (size_t)N * N;
        float *ct_v = th_v + nm, *st_v = ct_v + nm;
        float *ph_v = st_v + nm, *cp_v = ph_v + nm, *sp_v = cp_v + nm;
        float *rp_v = sp_v + nm, *rc_v = rp_v + N, *rs_v = rc_v + N;
        float *op_c = rs_v + N, *op_s = op_c + N;
        int inm = (int)nm, iN = (int)N;
        if (use_vforce) {
            vvsincosf(op_s, op_c, ph_in, &iN);
        } else {
            for (uint32_t i = 0u; i < N; i++) { op_c[i] = cosf(ph_in[i]); op_s[i] = sinf(ph_in[i]); }
        }

        for (uint32_t b = b0; b < b1; b++) {
            float lam = lams[b], dlam = lam - lam_ref;
            float inv_lam = (float)(2.0 * M_PI) / lam;
            for (uint32_t i = 0u; i < nm; i++) {
                th_v[i] = 0.5f * (mzi[i * 4u + 0u] + mzi[i * 4u + 2u] * dlam);
                ph_v[i] = mzi[i * 4u + 1u];
            }
            for (uint32_t i = 0u; i < N; i++) rp_v[i] = inv_lam * ring[i * 4u + 3u];
            if (use_vforce) {
                vvsincosf(st_v, ct_v, th_v, &inm);
                vvsincosf(sp_v, cp_v, ph_v, &inm);
                vvsincosf(rs_v, rc_v, rp_v, &iN);
            } else {
                for (uint32_t i = 0u; i < nm; i++) {
                    ct_v[i] = cosf(th_v[i]); st_v[i] = sinf(th_v[i]);
                    cp_v[i] = cosf(ph_v[i]); sp_v[i] = sinf(ph_v[i]);
                }
                for (uint32_t i = 0u; i < N; i++) {
                    rc_v[i] = cosf(rp_v[i]); rs_v[i] = sinf(rp_v[i]);
                }
            }
            memset(sr, 0, (size_t)N * N * 4u);
            memset(si, 0, (size_t)N * N * 4u);
            for (uint32_t i = 0u; i < N; i++) sr[i * N + i] = 1.0f;

            uint32_t midx = 0u;
            for (uint32_t lay = 0u; lay < N; lay++) {
                uint32_t p0 = lay & 1u;
                for (uint32_t p = p0; p + 1u < N; p += 2u) {
                    float eta = mzi[midx * 4u + 3u];
                    float ct = ct_v[midx], stv = st_v[midx];
                    float cp = cp_v[midx], sp = sp_v[midx];
                    midx++;
                    // T = eta * [[e^{i*ph} cos(th/2), -sin(th/2)],
                    //            [e^{i*ph} sin(th/2),  cos(th/2)]]
                    float c_th = eta * ct, s_th = eta * stv;
                    float t00r = c_th * cp, t00i = c_th * sp;
                    float t01 = -s_th;
                    float t10r = s_th * cp, t10i = s_th * sp;
                    float t11 = c_th;
                    float *r0r = sr + p * N, *r0i = si + p * N;
                    float *r1r = sr + (p + 1u) * N, *r1i = si + (p + 1u) * N;
                    for (uint32_t c = 0u; c < N; c++) {
                        float x0r = r0r[c], x0i = r0i[c], x1r = r1r[c], x1i = r1i[c];
                        r0r[c] = (t00r * x0r - t00i * x0i) + t01 * x1r;
                        r0i[c] = (t00r * x0i + t00i * x0r) + t01 * x1i;
                        r1r[c] = (t10r * x0r - t10i * x0i) + t11 * x1r;
                        r1i[c] = (t10r * x0i + t10i * x0r) + t11 * x1i;
                    }
                }
            }
            // Output phase screen * output microring through-port response
            float col_n2[64];
            for (uint32_t c = 0u; c < N; c++) col_n2[c] = 0.0f;
            for (uint32_t p = 0u; p < N; p++) {
                float r1 = ring[p * 4u + 0u], r2 = ring[p * 4u + 1u], al = ring[p * 4u + 2u];
                float ep_r = al * rc_v[p], ep_i = al * rs_v[p];
                float dr = 1.0f - r1 * r2 * ep_r, di = -r1 * r2 * ep_i;
                float idm = 1.0f / (dr * dr + di * di);
                float nr = r1 - r2 * ep_r, ni = -r2 * ep_i;
                float thr = (nr * dr + ni * di) * idm;
                float thi = (ni * dr - nr * di) * idm;
                float k1k2 = sqrtf(fmaxf(0.0f, 1.0f - r1 * r1) * fmaxf(0.0f, 1.0f - r2 * r2));
                float t_drop = (k1k2 * k1k2 * al) * idm;
                // Multiply phase screen op * t_thru
                float fr = op_c[p] * thr - op_s[p] * thi;
                float fi = op_c[p] * thi + op_s[p] * thr;
                float *rr = sr + p * N, *ri = si + p * N;
                float *dst = s_out + ((size_t)b * N + p) * N * 2u;
                for (uint32_t c = 0u; c < N; c++) {
                    float yr = fr * rr[c] - fi * ri[c];
                    float yi = fr * ri[c] + fi * rr[c];
                    dst[c * 2u + 0u] = yr;
                    dst[c * 2u + 1u] = yi;
                    col_n2[c] += yr * yr + yi * yi;
                }
                p_out[(size_t)(b * N + p) * 2u + 1u] = t_drop;
            }
            for (uint32_t c = 0u; c < N; c++) p_out[(size_t)(b * N + c) * 2u + 0u] = col_n2[c];
        }
    });
}

// ===========================================================================
// Dispatch, Verify, Corrupt, Sample & Release
// ===========================================================================

static bm_status run_ours_once(BmPhVsState *st)
{
    switch (st->kind) {
    case PHVS_TMM:
        return bm_gpu_photonics_tmm_f32(
            st->ctx, phvs_buf(st->m_in0), phvs_buf(st->m_in1),
            phvs_buf(st->m_in2), phvs_buf(st->m_out0), phvs_null_buf(),
            phvs_null_buf(), &st->p_tmm, NULL);
    case PHVS_MODE:
        return bm_gpu_photonics_mode_f32(
            st->ctx, phvs_buf(st->m_in0), phvs_buf(st->m_out0),
            phvs_buf(st->m_out1), phvs_null_buf(), &st->p_mode, NULL);
    case PHVS_BPM:
        return bm_gpu_photonics_bpm_f32(
            st->ctx, phvs_buf(st->m_in0), phvs_buf(st->m_in1),
            phvs_buf(st->m_out0), phvs_null_buf(), phvs_null_buf(),
            &st->p_bpm, NULL);
    case PHVS_NLSE:
        return bm_gpu_photonics_nlse_f32(
            st->ctx, phvs_buf(st->m_in0), phvs_buf(st->m_in1),
            phvs_buf(st->m_out0), phvs_null_buf(), phvs_null_buf(),
            &st->p_nlse, NULL);
    case PHVS_PWE:
        return bm_gpu_photonics_pwe_f32(
            st->ctx, phvs_buf(st->m_in0), phvs_buf(st->m_in1),
            phvs_buf(st->m_in2), phvs_buf(st->m_out0), phvs_null_buf(),
            phvs_null_buf(), &st->p_pwe, NULL);
    case PHVS_CIRCUIT:
        return bm_gpu_photonics_circuit_f32(
            st->ctx, phvs_buf(st->m_in0), phvs_buf(st->m_in1),
            phvs_buf(st->m_in2), phvs_buf(st->m_in3), phvs_buf(st->m_out0),
            phvs_buf(st->m_out1), &st->p_cir, NULL);
    }
    return BM_ERR_ARG;
}

static bm_status run_base_cand(BmPhVsState *st, phvs_cand c)
{
    int var = (c == PC_MG_EX1 || c == PC_MG_EX1_EV) ? 0
            : (c == PC_MG_EX0 || c == PC_MG_EX0_EV) ? 1
            : (c == PC_MG_L1  || c == PC_MG_L1_EV)  ? 2 : 3;
    int use_ev = (c == PC_MG_EX1_EV || c == PC_MG_EX0_EV ||
                  c == PC_MG_L1_EV  || c == PC_MG_L0_EV);

    switch (st->kind) {
    case PHVS_TMM:
        if (c == PC_GCD10) { base_tmm_gcd10(st); return BM_OK; }
        if (c == PC_VFORCE) { base_tmm_vforce(st); return BM_OK; }
        if (phvs_is_mpsg(c)) {
            if (st->mg_s0[var] == nil) return BM_ERR_UNSUPPORTED;
            @autoreleasepool {
                MPSCommandBuffer *mcb = [MPSCommandBuffer commandBufferFromCommandQueue:g_phvs_q];
                if (mcb == nil) return BM_ERR_METAL;
                bm_status es = phvs_encode_step(mcb, st->mg_s0[var]);
                if (es != BM_OK) return es;
                return wait_cb_phvs(mcb, use_ev);
            }
        }
        return BM_ERR_UNSUPPORTED;
    case PHVS_MODE:
        if (c == PC_GCD10) { base_mode_solve_cpu(st, 0); return BM_OK; }
        if (c == PC_VDSP)  { base_mode_solve_cpu(st, 1); return BM_OK; }
        if (phvs_is_mpsg(c)) return base_mode_mpsg(st, var, use_ev);
        return BM_ERR_UNSUPPORTED;
    case PHVS_BPM:
        if (c == PC_GCD10) { base_bpm_cpu(st, 0); return BM_OK; }
        if (c == PC_VDSP)  { base_bpm_cpu(st, 1); return BM_OK; }
        if (phvs_is_mpsg(c)) return base_bpm_mpsg(st, var, use_ev);
        return BM_ERR_UNSUPPORTED;
    case PHVS_NLSE:
        if (c == PC_GCD10) { base_nlse_cpu(st, 0); return BM_OK; }
        if (c == PC_VDSP)  { base_nlse_cpu(st, 1); return BM_OK; }
        if (phvs_is_mpsg(c)) return base_nlse_mpsg(st, var, use_ev);
        return BM_ERR_UNSUPPORTED;
    case PHVS_PWE:
        if (c == PC_LAPACK) { base_pwe_lapack(st); return BM_OK; }
        if (c == PC_GCD10)  { base_pwe_gcd10(st); return BM_OK; }
        return BM_ERR_UNSUPPORTED;
    case PHVS_CIRCUIT:
        if (c == PC_VFORCE) { base_circuit_cpu(st, 1); return BM_OK; }
        if (c == PC_GCD10)  { base_circuit_cpu(st, 0); return BM_OK; }
        return BM_ERR_UNSUPPORTED;
    }
    return BM_ERR_UNSUPPORTED;
}

static float *side_out0(BmPhVsState *st, int side, phvs_cand c)
{
    if (side == VS_OURS) return (float *)st->m_out0.contents;
    if (phvs_is_mpsg(c)) return (float *)st->mg_out0.contents;
    return st->b_out0;
}

static float *side_out1(BmPhVsState *st, int side, phvs_cand c)
{
    if (side == VS_OURS) return st->m_out1 != nil ? (float *)st->m_out1.contents : NULL;
    if (phvs_is_mpsg(c)) return st->mg_out1 != nil ? (float *)st->mg_out1.contents : NULL;
    return st->b_out1;
}

static void corrupt_side(BmPhVsState *st, int side, phvs_cand c)
{
    float *p = side_out0(st, side, c);
    if (p != NULL) p[0] = NAN;
}

static int verify_side(BmPhVsState *st, int side, phvs_cand c,
                       const float *ref0, const float *ref1,
                       char *chk, size_t chk_sz)
{
    const float *o0 = side_out0(st, side, c);
    const float *o1 = side_out1(st, side, c);
    if (st->kind == PHVS_TMM) {
        uint32_t B = st->p_tmm.n_sweeps;
        double e = 0.0;
        for (uint32_t b = 0u; b < B; b++) {
            double ref_amp = sqrt(fmax(0.0, (double)ref0[(size_t)b * 4u]));
            for (uint32_t k = 0u; k < 4u; k++) {
                size_t idx = (size_t)b * 4u + k;
                if (!isfinite(o0[idx]) || !isfinite(ref0[idx])) { e = INFINITY; break; }
                double d = (double)o0[idx] - (double)ref0[idx];
                if (k == 3u) d = remainder(d, 2.0 * M_PI) * ref_amp;
                d = fabs(d);
                if (d > e) e = d;
            }
            if (!isfinite(e)) break;
        }
        int ok = isfinite(e) && e < 2e-3;
        snprintf(chk, chk_sz, "max_rta=%.2e", e);
        return ok;
    }
    if (st->kind == PHVS_MODE) {
        double e = phvs_max_abs(o0, ref0, st->p_mode.n_modes);
        int ok = isfinite(e) && e < 2e-3;
        snprintf(chk, chk_sz, "max_neff=%.2e", e);
        return ok;
    }
    if (st->kind == PHVS_BPM) {
        size_t n = (size_t)st->p_bpm.batch * st->p_bpm.nx * 2u;
        double e = phvs_rel_l2(o0, ref0, n);
        int ok = isfinite(e) && e < 1e-3;
        snprintf(chk, chk_sz, "rel_psi=%.2e", e);
        return ok;
    }
    if (st->kind == PHVS_NLSE) {
        size_t n = (size_t)st->p_nlse.batch * st->p_nlse.n_fft * 2u;
        double e = phvs_rel_l2(o0, ref0, n);
        int ok = isfinite(e) && e < 2e-3;
        snprintf(chk, chk_sz, "rel_field=%.2e", e);
        return ok;
    }
    if (st->kind == PHVS_PWE) {
        size_t n = (size_t)st->p_pwe.n_kpts * st->p_pwe.n_bands;
        double e = phvs_max_abs(o0, ref0, n);
        int ok = isfinite(e) && e < 1e-3;
        snprintf(chk, chk_sz, "max_freq=%.2e", e);
        return ok;
    }
    size_t ns = (size_t)st->p_cir.n_sweeps * st->p_cir.n_ports * st->p_cir.n_ports * 2u;
    size_t np = (size_t)st->p_cir.n_sweeps * st->p_cir.n_ports * 2u;
    double es = phvs_rel_l2(o0, ref0, ns);
    double ep = (o1 && ref1) ? phvs_rel_l2(o1, ref1, np) : 0.0;
    int ok = isfinite(es) && isfinite(ep) && es < 1e-3 && ep < 1e-3;
    snprintf(chk, chk_sz, "rel_s=%.2e rel_p=%.2e", es, ep);
    return ok;
}

static bm_status ph_vs_sample(void *state, int side, uint32_t calls,
                              uint64_t *ns)
{
    BmPhVsState *st = (__bridge BmPhVsState *)state;
    const uint64_t t0 = bm_cpu_now_ns();
    for (uint32_t i = 0u; i < calls; i++) {
        bm_status s = (side == VS_OURS) ? run_ours_once(st)
                                        : run_base_cand(st, st->base_cand);
        if (s != BM_OK) return s;
    }
    *ns = bm_cpu_now_ns() - t0;
    return BM_OK;
}

static void ph_vs_release(void *state)
{
    if (state != NULL) {
        BmPhVsState *st = (__bridge_transfer BmPhVsState *)state;
        (void)st;
    }
}

bm_status vs_photonics_prepare(const vs_request *request, vs_pair *pair,
                               char *message, size_t message_size)
{
    if (request == NULL || pair == NULL || request->name == NULL) {
        snprintf(message, message_size, "invalid vs_photonics_prepare request");
        return BM_ERR_ARG;
    }
    memset(pair, 0, sizeof *pair);
    @autoreleasepool {
        bm_status ms = open_phvs_metal(message, message_size);
        if (ms != BM_OK) return ms;

        phvs_case kind;
        bm_photonics_mode ours_mode;
        int want_dims;
        if (strcmp(request->name, "photonics.hetero.tmm.f32") == 0) {
            kind = PHVS_TMM; ours_mode = BM_PHOTONICS_HETERO; want_dims = 2;
        } else if (strcmp(request->name, "gpu.photonics.mode.f32") == 0) {
            kind = PHVS_MODE; ours_mode = BM_PHOTONICS_GPU; want_dims = 3;
        } else if (strcmp(request->name, "gpu.photonics.bpm.f32") == 0) {
            kind = PHVS_BPM; ours_mode = BM_PHOTONICS_GPU; want_dims = 3;
        } else if (strcmp(request->name, "photonics.hetero.nlse.f32") == 0) {
            kind = PHVS_NLSE; ours_mode = BM_PHOTONICS_HETERO; want_dims = 3;
        } else if (strcmp(request->name, "photonics.hetero.pwe.f32") == 0) {
            kind = PHVS_PWE; ours_mode = BM_PHOTONICS_HETERO; want_dims = 2;
        } else if (strcmp(request->name, "photonics.hetero.circuit.f32") == 0) {
            kind = PHVS_CIRCUIT; ours_mode = BM_PHOTONICS_HETERO; want_dims = 2;
        } else {
            snprintf(message, message_size, "unknown photonics vs case '%s'",
                     request->name);
            return BM_ERR_ARG;
        }

        if (request->dim_count != want_dims) {
            snprintf(message, message_size, "%s wants %d dims, got %d",
                     request->name, want_dims, request->dim_count);
            return BM_ERR_ARG;
        }
        for (int i = 0; i < want_dims; i++) {
            if (request->dims[i] == 0ull ||
                request->dims[i] > (uint64_t)(UINT32_MAX - 1u)) {
                snprintf(message, message_size, "%s dim[%d] out of range",
                         request->name, i);
                return BM_ERR_RANGE;
            }
        }

        BmPhVsState *st = [BmPhVsState new];
        st->kind = kind;
        ms = bm_gpu_photonics_create((__bridge void *)g_phvs_dev,
                                     (__bridge void *)g_phvs_q, ours_mode,
                                     &st->ctx, message, message_size);
        if (ms != BM_OK) return ms;

        uint64_t seed = 0x190A5EEDull ^ ((uint64_t)kind << 32) ^
                        request->dims[0] ^ (request->dims[1] << 11);
        float *ref0 = NULL, *ref1 = NULL;
        double bytes = 0.0, flops = 0.0;
        phvs_cand cands[12];
        int ncands = 0;

        if (kind == PHVS_TMM) {
            uint32_t B = (uint32_t)request->dims[0];
            uint32_t L = (uint32_t)request->dims[1];
            if (B > BM_PHOTONICS_TMM_MAX_SWEEPS || L > BM_PHOTONICS_TMM_MAX_LAYERS) {
                snprintf(message, message_size, "tmm dims out of limits");
                return BM_ERR_RANGE;
            }
            uint64_t mem_est = (uint64_t)B * 16ull * 10ull + (uint64_t)L * 24ull;
            if (mem_est > PHVS_MAX_MEM_BYTES) {
                snprintf(message, message_size, "tmm exceeds 6 GiB cap");
                return BM_ERR_RANGE;
            }
            memset(&st->p_tmm, 0, sizeof st->p_tmm);
            st->p_tmm.n_sweeps = B; st->p_tmm.n_layers = L;
            st->p_tmm.n_sub = 1.52f; st->p_tmm.k_sub = 0.001f;
            st->p_tmm.flags = BM_PHOTONICS_TMM_FLAG_SHARED_STACK;

            st->b_in0 = (float *)malloc((size_t)B * 16u);
            st->b_in1 = (float *)malloc((size_t)(L > 0u ? L : 1u) * 8u);
            st->b_in2 = (float *)malloc((size_t)(L > 0u ? L : 1u) * 4u);
            st->b_out0 = (float *)malloc((size_t)B * 16u);
            st->w0 = (float *)malloc((size_t)PHVS_PARTS * 18u * 256u * 4u);
            st->m_in0 = new_phvs_sh((uint64_t)B * 16ull);
            st->m_in1 = new_phvs_sh((uint64_t)(L > 0u ? L : 1u) * 8ull);
            st->m_in2 = new_phvs_sh((uint64_t)(L > 0u ? L : 1u) * 4ull);
            st->m_out0 = new_phvs_sh((uint64_t)B * 16ull);
            st->mg_in0 = new_phvs_sh((uint64_t)B * 4ull);
            st->mg_in1 = new_phvs_sh((uint64_t)B * 4ull);
            st->mg_in2 = new_phvs_sh((uint64_t)B * 4ull);
            st->mg_in3 = new_phvs_sh((uint64_t)B * 4ull);
            st->mg_a0 = new_phvs_sh((uint64_t)(L > 0u ? L : 1u) * 8ull);
            st->mg_a1 = new_phvs_sh((uint64_t)(L > 0u ? L : 1u) * 4ull);
            st->mg_out0 = new_phvs_sh((uint64_t)B * 16ull);
            if (!st->b_in0 || !st->b_in1 || !st->b_in2 || !st->b_out0 || !st->w0 ||
                !st->m_in0 || !st->m_in1 || !st->m_in2 || !st->m_out0 ||
                !st->mg_in0 || !st->mg_in1 || !st->mg_in2 || !st->mg_in3 ||
                !st->mg_a0 || !st->mg_a1 || !st->mg_out0) {
                snprintf(message, message_size, "out of memory");
                return BM_ERR_MEMORY;
            }
            float *mk_kv = (float *)st->mg_in0.contents, *mk_a2 = (float *)st->mg_in1.contents;
            float *mk_tm = (float *)st->mg_in2.contents, *mk_y0 = (float *)st->mg_in3.contents;
            for (uint32_t b = 0u; b < B; b++) {
                float lam = 1.25f + 0.60f * ((float)b / (float)(B > 1u ? B - 1u : 1u));
                float th = 0.05f + 0.60f * phvs_u01(&seed);
                float tm = (float)(b & 1u);
                float n0 = 1.0f;
                st->b_in0[(size_t)b * 4u + 0u] = lam;
                st->b_in0[(size_t)b * 4u + 1u] = th;
                st->b_in0[(size_t)b * 4u + 2u] = tm;
                st->b_in0[(size_t)b * 4u + 3u] = n0;
                mk_kv[b] = (float)(2.0 * M_PI) / lam;
                float al = n0 * sinf(th), cth = cosf(th);
                mk_a2[b] = al * al;
                mk_tm[b] = tm;
                mk_y0[b] = (tm != 0.0f) ? (cth / n0) : (n0 * cth);
            }
            for (uint32_t l = 0u; l < L; l++) {
                st->b_in1[l * 2u + 0u] = (l & 1u) ? 1.46f : 2.38f;
                st->b_in1[l * 2u + 1u] = (l % 4u == 0u) ? 0.003f : 0.0f;
                st->b_in2[l] = 0.14f + 0.05f * phvs_u01(&seed);
            }
            memcpy(st->m_in0.contents, st->b_in0, (size_t)B * 16u);
            memcpy(st->m_in1.contents, st->b_in1, (size_t)L * 8u);
            memcpy(st->m_in2.contents, st->b_in2, (size_t)L * 4u);
            memcpy(st->mg_a0.contents, st->b_in1, (size_t)L * 8u);
            memcpy(st->mg_a1.contents, st->b_in2, (size_t)L * 4u);
            build_tmm_mpsgraphs(st);

            ref0 = (float *)malloc((size_t)B * 16u);
            if (!ref0) { snprintf(message, message_size, "out of memory"); return BM_ERR_MEMORY; }
            ms = bm_cpu_photonics_tmm_f32(st->b_in0, st->b_in1, st->b_in2, ref0, NULL, NULL, &st->p_tmm, NULL);
            if (ms != BM_OK) { free(ref0); snprintf(message, message_size, "tmm cpu ref failed (%d)", (int)ms); return ms; }
            bytes = (double)((uint64_t)B * 32ull + (uint64_t)L * 12ull);
            flops = (double)B * (double)(L + 1u) * 140.0;
            cands[ncands++] = PC_VFORCE; cands[ncands++] = PC_GCD10;
            cands[ncands++] = PC_MG_EX1; cands[ncands++] = PC_MG_EX1_EV;
            cands[ncands++] = PC_MG_EX0; cands[ncands++] = PC_MG_EX0_EV;
            cands[ncands++] = PC_MG_L1;  cands[ncands++] = PC_MG_L1_EV;
            cands[ncands++] = PC_MG_L0;  cands[ncands++] = PC_MG_L0_EV;
        } else if (kind == PHVS_MODE) {
            uint32_t nx = (uint32_t)request->dims[0];
            uint32_t ny = (uint32_t)request->dims[1];
            uint32_t K  = (uint32_t)request->dims[2];
            if (nx < BM_PHOTONICS_MODE_MIN_NX || nx > BM_PHOTONICS_MODE_MAX_N ||
                ny < 1u || ny > BM_PHOTONICS_MODE_MAX_N ||
                K < 1u || K > BM_PHOTONICS_MODE_MAX_MODES ||
                (uint64_t)nx * ny < (uint64_t)2u * K + 4ull) {
                snprintf(message, message_size, "mode dims out of limits");
                return BM_ERR_RANGE;
            }
            uint64_t nn = (uint64_t)nx * ny;
            uint32_t P = phvs_mode_subspace(K, (size_t)nn);
            if ((8ull * P + 4ull) * nn * 4ull > PHVS_MAX_MEM_BYTES) {
                snprintf(message, message_size, "mode exceeds 6 GiB cap");
                return BM_ERR_RANGE;
            }
            memset(&st->p_mode, 0, sizeof st->p_mode);
            st->p_mode.nx = nx; st->p_mode.ny = ny; st->p_mode.n_modes = K;
            st->p_mode.dx = 0.05f; st->p_mode.dy = 0.05f;
            st->p_mode.wavelength = 1.55f; st->p_mode.n_core_thresh = 2.5f;
            st->p_mode.pol = BM_PHOTONICS_MODE_TE;
            st->p_mode.max_iters = 20u; st->p_mode.cg_iters = 20u;
            st->p_mode.tol = 1e-6f;
            st->p_mode.flags = BM_PHOTONICS_MODE_FLAG_FIXED_ITERS;

            st->b_in0 = (float *)malloc((size_t)nn * 4u);
            st->b_out0 = (float *)malloc((size_t)K * 4u);
            st->w0 = (float *)malloc((size_t)(2ull + 8ull * P) * (size_t)nn * 4u);
            st->m_in0 = new_phvs_sh(nn * 4ull);
            st->m_out0 = new_phvs_sh((uint64_t)K * 4ull);
            st->m_out1 = new_phvs_sh((uint64_t)K * nn * 4ull);
            st->mg_in0 = new_phvs_sh(nn * 4ull);
            st->mg_a0 = new_phvs_sh((uint64_t)P * nn * 4ull);
            st->mg_a1 = new_phvs_sh((uint64_t)P * nn * 4ull);
            st->mg_out0 = new_phvs_sh((uint64_t)K * 4ull);
            if (!st->b_in0 || !st->b_out0 || !st->w0 || !st->m_in0 || !st->m_out0 ||
                !st->m_out1 || !st->mg_in0 || !st->mg_a0 || !st->mg_a1 || !st->mg_out0) {
                snprintf(message, message_size, "out of memory");
                return BM_ERR_MEMORY;
            }
            // Buried silicon rib waveguide (multi-mode high-index contrast)
            double cx = 0.5 * (double)(nx - 1u), cy = 0.5 * (double)(ny - 1u);
            for (uint32_t iy = 0u; iy < ny; iy++) {
                double y = ((double)iy - cy) * 0.05;
                for (uint32_t ix = 0u; ix < nx; ix++) {
                    double x = ((double)ix - cx) * 0.05;
                    st->b_in0[(size_t)iy * nx + ix] =
                        (fabs(x) <= 0.65 && fabs(y) <= 0.50) ? 3.45f : 1.45f;
                }
            }
            memcpy(st->m_in0.contents, st->b_in0, (size_t)nn * 4u);
            build_mode_mpsgraphs(st);

            ref0 = (float *)malloc((size_t)K * 4u);
            float *ref_m = (float *)malloc((size_t)K * nn * 4u);
            if (!ref0 || !ref_m) { free(ref0); free(ref_m); snprintf(message, message_size, "out of memory"); return BM_ERR_MEMORY; }
            ms = bm_cpu_photonics_mode_f32(st->b_in0, ref0, ref_m, NULL, &st->p_mode, NULL);
            free(ref_m);
            if (ms != BM_OK) { free(ref0); snprintf(message, message_size, "mode cpu ref failed (%d)", (int)ms); return ms; }
            bytes = (double)st->p_mode.max_iters * (double)(st->p_mode.cg_iters + 4u) * (double)K * (double)nn * 16.0;
            flops = (double)st->p_mode.max_iters * (double)(st->p_mode.cg_iters + 4u) * (double)K * (double)nn * 24.0;
            cands[ncands++] = PC_VDSP; cands[ncands++] = PC_GCD10;
            cands[ncands++] = PC_MG_EX1; cands[ncands++] = PC_MG_EX1_EV;
            cands[ncands++] = PC_MG_EX0; cands[ncands++] = PC_MG_EX0_EV;
            cands[ncands++] = PC_MG_L1;  cands[ncands++] = PC_MG_L1_EV;
            cands[ncands++] = PC_MG_L0;  cands[ncands++] = PC_MG_L0_EV;
        } else if (kind == PHVS_BPM) {
            uint32_t B = (uint32_t)request->dims[0];
            uint32_t nx = (uint32_t)request->dims[1];
            uint32_t ns = (uint32_t)request->dims[2];
            if (B > BM_PHOTONICS_BPM_MAX_BATCH || nx < BM_PHOTONICS_BPM_MIN_NX ||
                nx > BM_PHOTONICS_BPM_MAX_NX || ns > BM_PHOTONICS_BPM_MAX_STEPS) {
                snprintf(message, message_size, "bpm dims out of limits");
                return BM_ERR_RANGE;
            }
            uint64_t bnx = (uint64_t)B * nx;
            if (bnx * 8ull * 10ull + (uint64_t)nx * nx * 8ull > PHVS_MAX_MEM_BYTES) {
                snprintf(message, message_size, "bpm exceeds 6 GiB cap");
                return BM_ERR_RANGE;
            }
            memset(&st->p_bpm, 0, sizeof st->p_bpm);
            st->p_bpm.batch = B; st->p_bpm.nx = nx; st->p_bpm.n_steps = ns;
            st->p_bpm.dx = 0.25f; st->p_bpm.dz = 0.5f;
            st->p_bpm.wavelength = 1.55f; st->p_bpm.n_ref = 1.46f;
            st->p_bpm.pade_order = 1u; st->p_bpm.bc = BM_PHOTONICS_BPM_BC_DIRICHLET;
            st->p_bpm.flags = BM_PHOTONICS_BPM_FLAG_Z_INVARIANT |
                              BM_PHOTONICS_BPM_FLAG_SHARED_INDEX;

            st->b_in0 = (float *)malloc((size_t)bnx * 8u);
            st->b_in1 = (float *)malloc((size_t)nx * 4u);
            st->b_out0 = (float *)malloc((size_t)bnx * 8u);
            st->w0 = (float *)malloc((size_t)(6u + 4u * PHVS_PARTS) * nx * 4u);
            st->m_in0 = new_phvs_sh(bnx * 8ull);
            st->m_in1 = new_phvs_sh((uint64_t)nx * 4ull);
            st->m_out0 = new_phvs_sh(bnx * 8ull);
            st->mg_in1 = new_phvs_sh((uint64_t)nx * nx * 4ull);
            st->mg_in2 = new_phvs_sh((uint64_t)nx * nx * 4ull);
            st->mg_a0 = new_phvs_sh(bnx * 4ull);
            st->mg_a1 = new_phvs_sh(bnx * 4ull);
            st->mg_a2 = new_phvs_sh(bnx * 4ull);
            st->mg_a3 = new_phvs_sh(bnx * 4ull);
            st->mg_out0 = new_phvs_sh(bnx * 8ull);
            if (!st->b_in0 || !st->b_in1 || !st->b_out0 || !st->w0 ||
                !st->m_in0 || !st->m_in1 || !st->m_out0 || !st->mg_in1 ||
                !st->mg_in2 || !st->mg_a0 || !st->mg_a1 || !st->mg_a2 ||
                !st->mg_a3 || !st->mg_out0) {
                snprintf(message, message_size, "out of memory");
                return BM_ERR_MEMORY;
            }
            double half_nx = 0.5 * (double)(nx - 1u);
            for (uint32_t i = 0u; i < nx; i++) {
                double x = ((double)i - half_nx) * 0.25;
                st->b_in1[i] = (float)(1.45 + 0.04 * exp(-(x * x) / 16.0));
            }
            for (uint32_t b = 0u; b < B; b++) {
                double x0 = -1.5 + 3.0 * ((double)b / (double)(B > 1u ? B - 1u : 1u));
                for (uint32_t i = 0u; i < nx; i++) {
                    double x = ((double)i - half_nx) * 0.25;
                    double env = exp(-((x - x0) * (x - x0)) / 9.0);
                    st->b_in0[(size_t)(b * nx + i) * 2u + 0u] = (float)(env * cos(0.2 * x));
                    st->b_in0[(size_t)(b * nx + i) * 2u + 1u] = (float)(env * sin(0.2 * x));
                }
            }
            memcpy(st->m_in0.contents, st->b_in0, (size_t)bnx * 8u);
            memcpy(st->m_in1.contents, st->b_in1, (size_t)nx * 4u);
            build_bpm_mpsgraphs(st);

            ref0 = (float *)malloc((size_t)bnx * 8u);
            if (!ref0) { snprintf(message, message_size, "out of memory"); return BM_ERR_MEMORY; }
            ms = bm_cpu_photonics_bpm_f32(st->b_in0, st->b_in1, ref0, NULL, NULL, &st->p_bpm, NULL);
            if (ms != BM_OK) { free(ref0); snprintf(message, message_size, "bpm cpu ref failed (%d)", (int)ms); return ms; }
            bytes = (double)(2ull * bnx * 8ull + (uint64_t)nx * 4ull);
            flops = (double)B * (double)nx * (double)ns * 52.0;
            cands[ncands++] = PC_VDSP; cands[ncands++] = PC_GCD10;
            cands[ncands++] = PC_MG_EX1; cands[ncands++] = PC_MG_EX1_EV;
            cands[ncands++] = PC_MG_EX0; cands[ncands++] = PC_MG_EX0_EV;
            cands[ncands++] = PC_MG_L1;  cands[ncands++] = PC_MG_L1_EV;
            cands[ncands++] = PC_MG_L0;  cands[ncands++] = PC_MG_L0_EV;
        } else if (kind == PHVS_NLSE) {
            uint32_t B = (uint32_t)request->dims[0];
            uint32_t N = (uint32_t)request->dims[1];
            uint32_t ns = (uint32_t)request->dims[2];
            if (B > BM_PHOTONICS_NLSE_MAX_BATCH || N < BM_PHOTONICS_NLSE_MIN_NFFT ||
                N > BM_PHOTONICS_NLSE_MAX_NFFT || (N & (N - 1u)) != 0u ||
                ns > BM_PHOTONICS_NLSE_MAX_STEPS) {
                snprintf(message, message_size, "nlse dims out of limits (N must be power of 2)");
                return BM_ERR_RANGE;
            }
            uint64_t bn = (uint64_t)B * N;
            if (bn * 8ull * 10ull > PHVS_MAX_MEM_BYTES) {
                snprintf(message, message_size, "nlse exceeds 6 GiB cap");
                return BM_ERR_RANGE;
            }
            memset(&st->p_nlse, 0, sizeof st->p_nlse);
            st->p_nlse.batch = B; st->p_nlse.n_fft = N; st->p_nlse.n_steps = ns;
            st->p_nlse.dt = 0.08f; st->p_nlse.dz = 0.02f;
            st->p_nlse.raman_tau1 = 0.12f; st->p_nlse.raman_tau2 = 0.32f;
            st->p_nlse.flags = BM_PHOTONICS_NLSE_FLAG_SHARED_FIBER;

            uint32_t lg2 = 0u;
            for (uint32_t t = N; t > 1u; t >>= 1u) lg2++;
            st->vdsp_log2n = lg2;
            st->vdsp_fft = vDSP_create_fftsetup(lg2, kFFTRadix2);
            st->b_in0 = (float *)malloc((size_t)bn * 8u);
            st->b_in1 = (float *)malloc(24u);
            st->b_out0 = (float *)malloc((size_t)bn * 8u);
            st->w0 = (float *)malloc((size_t)(6u + 7u * PHVS_PARTS) * N * 4u);
            st->raman_h = (float *)malloc((size_t)N * 8u);
            st->m_in0 = new_phvs_sh(bn * 8ull);
            st->m_in1 = new_phvs_sh(24ull);
            st->m_out0 = new_phvs_sh(bn * 8ull);
            st->mg_in1 = new_phvs_sh((uint64_t)N * 8ull);
            st->mg_in2 = new_phvs_sh((uint64_t)N * 8ull);
            st->mg_a0 = new_phvs_sh(bn * 8ull);
            st->mg_a1 = new_phvs_sh(bn * 8ull);
            st->mg_out0 = new_phvs_sh(bn * 8ull);
            if (!st->vdsp_fft || !st->b_in0 || !st->b_in1 || !st->b_out0 ||
                !st->w0 || !st->raman_h || !st->m_in0 || !st->m_in1 ||
                !st->m_out0 || !st->mg_in1 || !st->mg_in2 || !st->mg_a0 ||
                !st->mg_a1 || !st->mg_out0) {
                snprintf(message, message_size, "out of memory");
                return BM_ERR_MEMORY;
            }
            // Self-contained Blow-Wood Raman response DFT (zero libbaremetal)
            {
                double tau1 = 0.12, tau2 = 0.32, dt = 0.08;
                double fac = (tau1 * tau1 + tau2 * tau2) / (tau1 * tau2 * tau2);
                float *hr = (float *)calloc(N, sizeof(float));
                float *hi = (float *)calloc(N, sizeof(float));
                if (!hr || !hi) {
                    free(hr); free(hi);
                    snprintf(message, message_size, "out of memory");
                    return BM_ERR_MEMORY;
                }
                double sum = 0.0;
                for (uint32_t k = 0u; k < N / 2u; k++) {
                    double t = (double)k * dt;
                    double v = fac * exp(-t / tau2) * sin(t / tau1);
                    hr[k] = (float)v; sum += v;
                }
                if (sum > 0.0) for (uint32_t k = 0u; k < N / 2u; k++) hr[k] = (float)((double)hr[k] / sum);
                phb_fft_f32_inplace(hr, hi, N, -1.0f);
                for (uint32_t k = 0u; k < N; k++) { st->raman_h[k * 2u] = hr[k]; st->raman_h[k * 2u + 1u] = hi[k]; }
                free(hr); free(hi);
            }
            st->b_in1[0] = -1.0f; st->b_in1[1] = 0.015f; st->b_in1[2] = 0.005f;
            st->b_in1[3] = 1.0f;  st->b_in1[4] = 0.18f;  st->b_in1[5] = 0.0f;
            for (uint32_t b = 0u; b < B; b++) {
                double amp = 0.8 + 0.4 * ((double)b / (double)(B > 1u ? B - 1u : 1u));
                for (uint32_t i = 0u; i < N; i++) {
                    double t = ((double)i - 0.5 * (double)N) * 0.08;
                    double v = amp / cosh(t);
                    st->b_in0[(size_t)(b * N + i) * 2u + 0u] = (float)v;
                    st->b_in0[(size_t)(b * N + i) * 2u + 1u] = (float)(0.05 * v * sin(t));
                }
            }
            memcpy(st->m_in0.contents, st->b_in0, (size_t)bn * 8u);
            memcpy(st->m_in1.contents, st->b_in1, 24u);
            build_nlse_mpsgraphs(st);

            ref0 = (float *)malloc((size_t)bn * 8u);
            if (!ref0) { snprintf(message, message_size, "out of memory"); return BM_ERR_MEMORY; }
            ms = bm_cpu_photonics_nlse_f32(st->b_in0, st->b_in1, ref0, NULL, NULL, &st->p_nlse, NULL);
            if (ms != BM_OK) { free(ref0); snprintf(message, message_size, "nlse cpu ref failed (%d)", (int)ms); return ms; }
            bytes = (double)(2ull * bn * 8ull);
            flops = (double)B * (double)ns * (20.0 * (double)N * (double)lg2 + 30.0 * (double)N);
            cands[ncands++] = PC_VDSP; cands[ncands++] = PC_GCD10;
            cands[ncands++] = PC_MG_EX1; cands[ncands++] = PC_MG_EX1_EV;
            cands[ncands++] = PC_MG_EX0; cands[ncands++] = PC_MG_EX0_EV;
            cands[ncands++] = PC_MG_L1;  cands[ncands++] = PC_MG_L1_EV;
            cands[ncands++] = PC_MG_L0;  cands[ncands++] = PC_MG_L0_EV;
        } else if (kind == PHVS_PWE) {
            uint32_t K = (uint32_t)request->dims[0];
            uint32_t N = (uint32_t)request->dims[1];
            uint32_t nb = (N >= 8u) ? 8u : N;
            if (K > BM_PHOTONICS_PWE_MAX_KPTS || N < BM_PHOTONICS_PWE_MIN_NPW ||
                N > BM_PHOTONICS_PWE_MAX_NPW) {
                snprintf(message, message_size, "pwe dims out of limits");
                return BM_ERR_RANGE;
            }
            memset(&st->p_pwe, 0, sizeof st->p_pwe);
            st->p_pwe.n_kpts = K; st->p_pwe.n_pw = N; st->p_pwe.n_bands = nb;
            st->p_pwe.lattice_a = 1.0f; st->p_pwe.pol = BM_PHOTONICS_PWE_TE;

            // Query optimal $NEWLAPACK cheevd_ workspace sizes ONCE
            __LAPACK_int n_i = (__LAPACK_int)N, qneg = -1, qinfo = 0;
            float wq[2] = {0.0f, 0.0f};
            float rwq = 0.0f; __LAPACK_int iwq = 0;
            cheevd_("N", "U", &n_i, NULL, &n_i, NULL, (__LAPACK_float_complex *)wq, &qneg, &rwq, &qneg, &iwq, &qneg, &qinfo);
            st->lap_lwork  = (size_t)(wq[0] > 1.0f ? (size_t)wq[0] + 16u : (size_t)(2u * N + 16u));
            st->lap_lrwork = (size_t)(rwq > 1.0f ? (size_t)rwq + 16u : (size_t)(2u * N + 16u));
            st->lap_liwork = (size_t)(iwq > 1 ? (size_t)iwq + 16u : 16u);

            size_t mat_stride = (size_t)N * N * 2u + st->lap_lwork * 2u;
            size_t rw_stride = (size_t)N + st->lap_lrwork;
            size_t d_stride = (size_t)N * N * 2u + 8u * N;
            st->b_in0 = (float *)malloc((size_t)K * 8u);
            st->b_in1 = (float *)malloc((size_t)N * 8u);
            st->b_in2 = (float *)malloc((size_t)N * N * 8u);
            st->b_out0 = (float *)malloc((size_t)K * nb * 4u);
            st->w0 = (float *)malloc((size_t)PHVS_PARTS * mat_stride * 4u);
            st->w1 = (float *)malloc((size_t)PHVS_PARTS * rw_stride * 4u);
            st->iw0 = (int *)malloc((size_t)PHVS_PARTS * st->lap_liwork * sizeof(int));
            st->dw0 = (double *)malloc((size_t)PHVS_PARTS * d_stride * sizeof(double));
            st->m_in0 = new_phvs_sh((uint64_t)K * 8ull);
            st->m_in1 = new_phvs_sh((uint64_t)N * 8ull);
            st->m_in2 = new_phvs_sh((uint64_t)N * N * 8ull);
            st->m_out0 = new_phvs_sh((uint64_t)K * nb * 4ull);
            if (!st->b_in0 || !st->b_in1 || !st->b_in2 || !st->b_out0 ||
                !st->w0 || !st->w1 || !st->iw0 || !st->dw0 ||
                !st->m_in0 || !st->m_in1 || !st->m_in2 || !st->m_out0) {
                snprintf(message, message_size, "out of memory");
                return BM_ERR_MEMORY;
            }
            for (uint32_t k = 0u; k < K; k++) {
                double t = (double)k / (double)(K > 1u ? K - 1u : 1u);
                st->b_in0[k * 2u + 0u] = (float)((0.05 + 0.95 * t) * M_PI);
                st->b_in0[k * 2u + 1u] = (float)((0.5 * sin(2.0 * M_PI * t) + 0.5) * M_PI);
            }
            int side_g = (int)ceil(sqrt((double)N));
            int half_g = side_g / 2;
            for (uint32_t i = 0u; i < N; i++) {
                int gx = (int)(i % (uint32_t)side_g) - half_g;
                int gy = (int)(i / (uint32_t)side_g) - half_g;
                st->b_in1[i * 2u + 0u] = (float)(2.0 * M_PI * (double)gx);
                st->b_in1[i * 2u + 1u] = (float)(2.0 * M_PI * (double)gy);
            }
            for (uint32_t i = 0u; i < N; i++) {
                for (uint32_t j = i; j < N; j++) {
                    float re = (i == j) ? (0.45f + 0.02f * phvs_u01(&seed))
                                        : (0.012f * (phvs_u01(&seed) - 0.5f));
                    float im = (i == j) ? 0.0f : (0.010f * (phvs_u01(&seed) - 0.5f));
                    st->b_in2[(i * N + j) * 2u + 0u] = re;
                    st->b_in2[(i * N + j) * 2u + 1u] = im;
                    st->b_in2[(j * N + i) * 2u + 0u] = re;
                    st->b_in2[(j * N + i) * 2u + 1u] = -im;
                }
            }
            memcpy(st->m_in0.contents, st->b_in0, (size_t)K * 8u);
            memcpy(st->m_in1.contents, st->b_in1, (size_t)N * 8u);
            memcpy(st->m_in2.contents, st->b_in2, (size_t)N * N * 8u);

            ref0 = (float *)malloc((size_t)K * nb * 4u);
            if (!ref0) { snprintf(message, message_size, "out of memory"); return BM_ERR_MEMORY; }
            ms = bm_cpu_photonics_pwe_f32(st->b_in0, st->b_in1, st->b_in2, ref0, NULL, NULL, &st->p_pwe, NULL);
            if (ms != BM_OK) { free(ref0); snprintf(message, message_size, "pwe cpu ref failed (%d)", (int)ms); return ms; }
            bytes = (double)((uint64_t)K * (8ull + (uint64_t)nb * 4ull) + (uint64_t)N * N * 8ull);
            flops = (double)K * (16.0 / 3.0) * (double)N * N * N;
            cands[ncands++] = PC_LAPACK;
            cands[ncands++] = PC_GCD10;
        } else {
            uint32_t B = (uint32_t)request->dims[0];
            uint32_t N = (uint32_t)request->dims[1];
            if (B > BM_PHOTONICS_CIRCUIT_MAX_SWEEPS || N < 2u ||
                N > BM_PHOTONICS_CIRCUIT_MAX_PORTS) {
                snprintf(message, message_size, "circuit dims out of limits");
                return BM_ERR_RANGE;
            }
            uint32_t nm = (N * (N - 1u)) / 2u;
            uint64_t bn2 = (uint64_t)B * N * N;
            if (bn2 * 8ull * 4ull > PHVS_MAX_MEM_BYTES) {
                snprintf(message, message_size, "circuit exceeds 6 GiB cap");
                return BM_ERR_RANGE;
            }
            memset(&st->p_cir, 0, sizeof st->p_cir);
            st->p_cir.n_sweeps = B; st->p_cir.n_ports = N;
            st->p_cir.lambda_ref = 1.55f;
            st->p_cir.kind = BM_PHOTONICS_CIRCUIT_MZI_RING;
            st->p_cir.flags = BM_PHOTONICS_CIRCUIT_FLAG_SHARED_MESH |
                              BM_PHOTONICS_CIRCUIT_FLAG_SHARED_RINGS;

            size_t t_stride = (size_t)N * N * 2u + (size_t)nm * 6u + (size_t)N * 6u;
            st->b_in0 = (float *)malloc((size_t)B * 4u);
            st->b_in1 = (float *)malloc((size_t)nm * 16u);
            st->b_in2 = (float *)malloc((size_t)N * 4u);
            st->b_in3 = (float *)malloc((size_t)N * 16u);
            st->b_out0 = (float *)malloc((size_t)bn2 * 8u);
            st->b_out1 = (float *)malloc((size_t)B * N * 8u);
            st->w0 = (float *)malloc((size_t)PHVS_PARTS * t_stride * 4u);
            st->m_in0 = new_phvs_sh((uint64_t)B * 4ull);
            st->m_in1 = new_phvs_sh((uint64_t)nm * 16ull);
            st->m_in2 = new_phvs_sh((uint64_t)N * 4ull);
            st->m_in3 = new_phvs_sh((uint64_t)N * 16ull);
            st->m_out0 = new_phvs_sh(bn2 * 8ull);
            st->m_out1 = new_phvs_sh((uint64_t)B * N * 8ull);
            if (!st->b_in0 || !st->b_in1 || !st->b_in2 || !st->b_in3 ||
                !st->b_out0 || !st->b_out1 || !st->w0 || !st->m_in0 ||
                !st->m_in1 || !st->m_in2 || !st->m_in3 || !st->m_out0 ||
                !st->m_out1) {
                snprintf(message, message_size, "out of memory");
                return BM_ERR_MEMORY;
            }
            for (uint32_t b = 0u; b < B; b++) {
                st->b_in0[b] = 1.50f + 0.10f * ((float)b / (float)(B > 1u ? B - 1u : 1u));
            }
            for (uint32_t i = 0u; i < nm; i++) {
                st->b_in1[i * 4u + 0u] = 6.28f * phvs_u01(&seed);
                st->b_in1[i * 4u + 1u] = 6.28f * phvs_u01(&seed);
                st->b_in1[i * 4u + 2u] = 1.5f * (phvs_u01(&seed) - 0.5f);
                st->b_in1[i * 4u + 3u] = 0.995f;
            }
            for (uint32_t i = 0u; i < N; i++) {
                st->b_in2[i] = 6.28f * phvs_u01(&seed);
                st->b_in3[i * 4u + 0u] = 0.88f + 0.05f * phvs_u01(&seed);
                st->b_in3[i * 4u + 1u] = 0.94f;
                st->b_in3[i * 4u + 2u] = 0.96f;
                st->b_in3[i * 4u + 3u] = 28.0f + 0.4f * (float)i;
            }
            memcpy(st->m_in0.contents, st->b_in0, (size_t)B * 4u);
            memcpy(st->m_in1.contents, st->b_in1, (size_t)nm * 16u);
            memcpy(st->m_in2.contents, st->b_in2, (size_t)N * 4u);
            memcpy(st->m_in3.contents, st->b_in3, (size_t)N * 16u);

            ref0 = (float *)malloc((size_t)bn2 * 8u);
            ref1 = (float *)malloc((size_t)B * N * 8u);
            if (!ref0 || !ref1) { free(ref0); free(ref1); snprintf(message, message_size, "out of memory"); return BM_ERR_MEMORY; }
            ms = bm_cpu_photonics_circuit_f32(st->b_in0, st->b_in1, st->b_in2, st->b_in3, ref0, ref1, &st->p_cir, NULL);
            if (ms != BM_OK) { free(ref0); free(ref1); snprintf(message, message_size, "circuit cpu ref failed (%d)", (int)ms); return ms; }
            bytes = (double)(bn2 * 8ull + (uint64_t)B * N * 8ull + (uint64_t)B * 4ull);
            flops = (double)B * ((double)nm * (double)N * 28.0 + (double)N * N * 8.0);
            cands[ncands++] = PC_VFORCE;
            cands[ncands++] = PC_GCD10;
        }

        // Verify ours once
        ms = run_ours_once(st);
        if (ms != BM_OK) {
            free(ref0); free(ref1);
            snprintf(message, message_size, "ours failed (%d)", (int)ms);
            return ms;
        }
        if (request->corrupt == VS_OURS) corrupt_side(st, VS_OURS, PC_GCD10);
        pair->check_pass[VS_OURS] =
            verify_side(st, VS_OURS, PC_GCD10, ref0, ref1,
                        pair->check[VS_OURS], sizeof pair->check[VS_OURS]);

        // Trial every Apple baseline candidate and select fastest passing shown_4g
        double best_shown = INFINITY;
        int best_idx = -1, best_pass = 0;
        int skip_slow_mpsg = 0;
        char best_chk[160] = "no passing baseline";
        pair->trials[0] = '\0';

        for (int ci = 0; ci < ncands; ci++) {
            phvs_cand c = cands[ci];
            if (skip_slow_mpsg && phvs_is_mpsg(c)) {
                phvs_add_trial(pair->trials, sizeof pair->trials,
                               phvs_cand_name(c), INFINITY, 0);
                continue;
            }
            const uint64_t vt0 = bm_cpu_now_ns();
            bm_status bs = run_base_cand(st, c);
            const uint64_t verify_ns = bm_cpu_now_ns() - vt0;
            if (phvs_is_mpsg(c) && best_pass && verify_ns >= 2000000000ull &&
                (double)verify_ns > 50.0 * best_shown) {
                skip_slow_mpsg = 1;
            }
            int c_pass = 0;
            char c_chk[160] = "failed";
            if (bs == BM_OK) {
                if (request->corrupt == VS_BASE) corrupt_side(st, VS_BASE, c);
                c_pass = verify_side(st, VS_BASE, c, ref0, ref1, c_chk,
                                     sizeof c_chk);
            }
            double med_ns = INFINITY;
            if (bs == BM_OK && (c_pass || request->corrupt == VS_BASE)) {
                if (verify_ns >= 500000000ull) {
                    med_ns = (double)verify_ns;
                } else {
                    uint64_t w0_t = bm_cpu_now_ns();
                    int wr = 0;
                    while (wr < 1 ||
                           (bm_cpu_now_ns() - w0_t < PHVS_TRIAL_WARM_NS && wr < 3)) {
                        if (run_base_cand(st, c) != BM_OK) break;
                        wr++;
                    }
                    double samp[PHVS_TRIAL_SAMPLES];
                    int ok_s = 1;
                    for (int r = 0; r < PHVS_TRIAL_SAMPLES; r++) {
                        uint64_t t0 = bm_cpu_now_ns();
                        if (run_base_cand(st, c) != BM_OK) { ok_s = 0; break; }
                        samp[r] = (double)(bm_cpu_now_ns() - t0);
                    }
                    if (ok_s) med_ns = phvs_median_d(samp, PHVS_TRIAL_SAMPLES);
                }
            }
            phvs_add_trial(pair->trials, sizeof pair->trials, phvs_cand_name(c),
                           med_ns, isfinite(med_ns));
            double sh = isfinite(med_ns) ? phvs_shown_4g(med_ns) : INFINITY;
            if ((c_pass && (!best_pass || sh < best_shown)) ||
                (!best_pass && sh < best_shown) || best_idx < 0) {
                best_shown = sh;
                best_idx = ci;
                best_pass = c_pass;
                snprintf(best_chk, sizeof best_chk, "%s", c_chk);
            }
        }

        free(ref0); free(ref1);

        if (best_idx < 0) {
            snprintf(message, message_size, "no baseline candidate succeeded");
            return BM_ERR_UNSUPPORTED;
        }
        st->base_cand = cands[best_idx];
        snprintf(pair->base_call, sizeof pair->base_call, "%s",
                 phvs_cand_name(st->base_cand));
        pair->check_pass[VS_BASE] = best_pass;
        snprintf(pair->check[VS_BASE], sizeof pair->check[VS_BASE], "%s",
                 best_chk);

        // Standard 4-call settle for adaptive HETERO calibration (never over-warm --cold)
        if (ours_mode == BM_PHOTONICS_HETERO && pair->check_pass[VS_OURS]) {
            for (int w = 0; w < 4; w++) {
                if (run_ours_once(st) != BM_OK) break;
            }
        }

        pair->bytes = bytes;
        pair->flops = flops;
        pair->calls = 1u;
        pair->state = (__bridge_retained void *)st;
        pair->sample = ph_vs_sample;
        pair->release = ph_vs_release;
        return BM_OK;
    }
}
