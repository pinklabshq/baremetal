// SPDX-License-Identifier: Apache-2.0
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

#include <baremetal/fracture.h>
#include <baremetal/status.h>
#include <baremetal/timing.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

#define FRVS_MAX_MEM_BYTES ((uint64_t)6u << 30)
#define FRVS_PARTS 10u
#define FRVS_TRIAL_SAMPLES 3
#define FRVS_TRIAL_WARM_NS 10000000ull
#define FRVS_SPIN_TIMEOUT_NS 60000000000ull

typedef enum frvs_case {
    FRVS_PF = 0,
    FRVS_PD = 1,
    FRVS_JI = 2,
    FRVS_FAT = 3,
    FRVS_CZM = 4,
    FRVS_CNT = 5,
} frvs_case;

typedef enum frvs_cand {
    FC_GCD10 = 0,
    FC_VDSP = 1,
    FC_VFORCE = 2,
    FC_MG_EX1 = 3,
    FC_MG_EX1_EV = 4,
    FC_MG_EX0 = 5,
    FC_MG_EX0_EV = 6,
    FC_MG_L1 = 7,
    FC_MG_L1_EV = 8,
    FC_MG_L0 = 9,
    FC_MG_L0_EV = 10,
} frvs_cand;

static const char *frvs_cand_name(frvs_cand c)
{
    switch (c) {
    case FC_GCD10: return "gcd10";
    case FC_VDSP: return "vdsp";
    case FC_VFORCE: return "vforce";
    case FC_MG_EX1: return "ex1";
    case FC_MG_EX1_EV: return "ex1.ev";
    case FC_MG_EX0: return "ex0";
    case FC_MG_EX0_EV: return "ex0.ev";
    case FC_MG_L1: return "l1";
    case FC_MG_L1_EV: return "l1.ev";
    case FC_MG_L0: return "l0";
    case FC_MG_L0_EV: return "l0.ev";
    }
    return "unk";
}

static int frvs_is_mpsg(frvs_cand c)
{
    return c >= FC_MG_EX1 && c <= FC_MG_L0_EV;
}

static int frvs_mpsg_slot(frvs_cand c)
{
    switch (c) {
    case FC_MG_EX1:
    case FC_MG_EX1_EV: return 0;
    case FC_MG_EX0:
    case FC_MG_EX0_EV: return 1;
    case FC_MG_L1:
    case FC_MG_L1_EV: return 2;
    case FC_MG_L0:
    case FC_MG_L0_EV: return 3;
    default: return -1;
    }
}

static int frvs_mpsg_ev(frvs_cand c)
{
    return c == FC_MG_EX1_EV || c == FC_MG_EX0_EV || c == FC_MG_L1_EV ||
           c == FC_MG_L0_EV;
}

static id<MTLDevice> g_frvs_dev;
static id<MTLCommandQueue> g_frvs_q;
static id<MTLSharedEvent> g_frvs_ev;
static uint64_t g_frvs_sig;

static bm_status open_frvs_metal(char *message, size_t message_size)
{
    if (g_frvs_dev != nil) return BM_OK;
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
    g_frvs_dev = dev;
    g_frvs_q = q;
    g_frvs_ev = ev;
    return BM_OK;
}

static id<MTLBuffer> new_frvs_sh(uint64_t bytes)
{
    const uint64_t len = bytes > 64ull ? bytes : 64ull;
    if (len > (uint64_t)UINT32_MAX) return nil;
    return [g_frvs_dev newBufferWithLength:(NSUInteger)len
                                   options:MTLResourceStorageModeShared];
}

static inline bm_fracture_buf frvs_buf(id<MTLBuffer> b)
{
    return (bm_fracture_buf){(__bridge void *)b, 0u};
}

static inline bm_fracture_buf frvs_null_buf(void)
{
    return (bm_fracture_buf){NULL, 0u};
}

static bm_status wait_cb_frvs(id<MTLCommandBuffer> cb, int use_event)
{
    if (use_event) {
        const uint64_t sig = ++g_frvs_sig;
        [cb encodeSignalEvent:g_frvs_ev value:sig];
        [cb commit];
        const uint64_t t0 = bm_cpu_now_ns();
        while (g_frvs_ev.signaledValue < sig) {
            __asm__ volatile("yield");
            if (bm_cpu_now_ns() - t0 > FRVS_SPIN_TIMEOUT_NS) {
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

static uint64_t frvs_rng_next(uint64_t *st)
{
    uint64_t x = *st;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    *st = x;
    return x * 0x2545F4914F6CDD1Dull;
}

static float frvs_u01(uint64_t *st)
{
    return (float)((frvs_rng_next(st) >> 40) * (1.0 / 16777216.0));
}

static int frvs_cmp_d(const void *a, const void *b)
{
    const double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}

static double frvs_median_d(double *a, int n)
{
    qsort(a, (size_t)n, sizeof(double), frvs_cmp_d);
    return (n & 1) ? a[n / 2] : 0.5 * (a[n / 2 - 1] + a[n / 2]);
}

static double frvs_shown_4g(double ns)
{
    char buf[64];
    snprintf(buf, sizeof buf, "%.4g", ns);
    return strtod(buf, NULL);
}

static void frvs_add_trial(char *dst, size_t sz, const char *name, double ns,
                           int ok)
{
    const size_t cur = strlen(dst);
    if (cur + 1u >= sz) return;
    snprintf(dst + cur, sz - cur, "%s%s=%.4g", cur > 0u ? " " : "", name,
             (ok && isfinite(ns)) ? ns : INFINITY);
}

static double frvs_rel_l2(const float *a, const float *b, size_t n)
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

@interface BmFrMgStep : NSObject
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

@implementation BmFrMgStep
@end

static BmFrMgStep *frvs_compile_step(
    MPSGraph *g,
    NSDictionary<MPSGraphTensor *, MPSGraphTensorData *> *feeds,
    NSDictionary<MPSGraphTensor *, MPSGraphTensorData *> *res,
    MPSGraphOptimization opt, int use_exec)
{
    MPSGraphCompilationDescriptor *cd = [MPSGraphCompilationDescriptor new];
    cd.optimizationLevel = opt;
    BmFrMgStep *s = [BmFrMgStep new];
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
        MPSGraphDevice *gdev = [MPSGraphDevice deviceWithMTLDevice:g_frvs_dev];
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

static BmFrMgStep *frvs_clone_step(
    BmFrMgStep *tmpl,
    NSDictionary<MPSGraphTensor *, MPSGraphTensorData *> *feeds,
    NSDictionary<MPSGraphTensor *, MPSGraphTensorData *> *res)
{
    if (tmpl == nil) return nil;
    BmFrMgStep *s = [BmFrMgStep new];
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

static bm_status frvs_encode_step(MPSCommandBuffer *mcb, BmFrMgStep *s)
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

@interface BmFrVsState : NSObject {
  @public
    frvs_case kind;
    frvs_cand base_cand;
    bm_gpu_fracture *ctx;

    bm_fracture_phasefield_params p_pf;
    bm_fracture_peridyn_params p_pd;
    bm_fracture_jintegral_params p_ji;
    bm_fracture_fatigue_params p_fat;
    bm_fracture_czm_params p_czm;
    bm_fracture_contact_params p_cnt;
    uint32_t pd_avg_bonds;
    uint32_t ji_nr, ji_nth;

    // Shared Metal buffers for ours
    id<MTLBuffer> m_in0, m_in1, m_in2, m_in3;
    id<MTLBuffer> m_io0, m_io1, m_io2;
    id<MTLBuffer> m_out0, m_out1, m_out2;

    // Separate CPU buffers for Apple CPU baselines
    float *b_f0, *b_f1, *b_f2, *b_f3;
    uint32_t *b_u0, *b_u1, *b_u2;
    float *b_io0, *b_io1, *b_io2;
    float *b_out0, *b_out1, *b_out2;
    // Initial copies for stateful resets (outside timed interval)
    float *init_io0, *init_io1, *init_io2;

    // Pre-allocated zero-malloc CPU baseline scratch
    float *w0, *w1, *w2, *w3, *w4, *w5, *w6, *w7, *w8;
    uint8_t *w_act;
    FFTSetup vdsp_fx, vdsp_fy;
    uint32_t log2_mx, log2_my;

    // Separate Metal buffers & compiled MPSGraph steps (4 slots: ex1, ex0, l1, l0)
    id<MTLBuffer> mg_in0, mg_in1, mg_in2, mg_in3;
    id<MTLBuffer> mg_out0, mg_out1, mg_out2;
    id<MTLBuffer> mg_s[16];
    BmFrMgStep *mg_one[4];       // single-graph cases (PD, JI, CZM)
    BmFrMgStep *mg_init[4];      // iterative setup (PF, CNT)
    BmFrMgStep *mg_itA[4];       // iter step A (disp / contact)
    BmFrMgStep *mg_itB[4];       // iter step B (disp / contact)
    BmFrMgStep *mg_mid[4];       // PF hist/rhs step
    BmFrMgStep *mg_dA[4];        // PF dmg iter A
    BmFrMgStep *mg_dB[4];        // PF dmg iter B
    BmFrMgStep *mg_fin[4];       // finalization (PF stress / CNT subsurface)
    int mg_ok[4];
}
@end

@implementation BmFrVsState
- (void)dealloc
{
    if (ctx != NULL) bm_gpu_fracture_free(ctx);
    free(b_f0); free(b_f1); free(b_f2); free(b_f3);
    free(b_u0); free(b_u1); free(b_u2);
    free(b_io0); free(b_io1); free(b_io2);
    free(b_out0); free(b_out1); free(b_out2);
    free(init_io0); free(init_io1); free(init_io2);
    free(w0); free(w1); free(w2); free(w3); free(w4);
    free(w5); free(w6); free(w7); free(w8);
    free(w_act);
    if (vdsp_fx != NULL) vDSP_destroy_fftsetup(vdsp_fx);
    if (vdsp_fy != NULL && vdsp_fy != vdsp_fx) vDSP_destroy_fftsetup(vdsp_fy);
}
@end

// ---------------------------------------------------------------------------
// Pillar 1 Apple Baselines: 2D Phase-Field AT2 Miehe Q4 (vDSP/GCD + MPSGraph)
// ---------------------------------------------------------------------------

typedef struct frvs_pf_em {
    float c11, c22, c12, c13, c23, c33, sxx, syy, sxy, psi_p;
} frvs_pf_em;

static inline void frvs_pf_elem_one(
    const float *u, const float *d, uint32_t nx, uint32_t ix, uint32_t iy,
    float dx, float dy, float lam, float mu, float k_res, frvs_pf_em *out)
{
    size_t n00 = (size_t)iy * nx + ix;
    size_t n10 = n00 + 1u, n01 = n00 + nx, n11 = n01 + 1u;
    float exx = ((u[2u * n10] - u[2u * n00]) + (u[2u * n11] - u[2u * n01])) /
                (2.0f * dx);
    float eyy = ((u[2u * n01 + 1u] - u[2u * n00 + 1u]) +
                 (u[2u * n11 + 1u] - u[2u * n10 + 1u])) /
                (2.0f * dy);
    float gxy = ((u[2u * n01] - u[2u * n00]) + (u[2u * n11] - u[2u * n10])) /
                    (2.0f * dy) +
                ((u[2u * n10 + 1u] - u[2u * n00 + 1u]) +
                 (u[2u * n11 + 1u] - u[2u * n01 + 1u])) /
                    (2.0f * dx);
    float tr = exx + eyy, m = 0.5f * tr, hd = 0.5f * (exx - eyy);
    float exy = 0.5f * gxy, rad = hypotf(hd, exy);
    float e1 = m + rad, e2 = m - rad;
    float de = 0.25f * (d[n00] + d[n10] + d[n01] + d[n11]);
    float om = 1.0f - de, g = om * om + k_res;
    float tr_p = tr > 0.0f ? tr : 0.0f;
    float e1_p = e1 > 0.0f ? e1 : 0.0f, e2_p = e2 > 0.0f ? e2 : 0.0f;
    float psi_p = (lam != 0.0f ? 0.5f * lam * tr_p * tr_p : 0.0f) +
                  mu * (e1_p * e1_p + e2_p * e2_p);
    float c_th = 1.0f, s_th = 0.0f, mag = fabsf(e1) + fabsf(e2);
    if (rad > 1e-12f * mag + 1e-30f) {
        float c2 = hd / rad;
        if (c2 > 1.0f) c2 = 1.0f;
        if (c2 < -1.0f) c2 = -1.0f;
        c_th = sqrtf(0.5f * (1.0f + c2));
        s_th = sqrtf(0.5f * (1.0f - c2));
        if (exy < 0.0f) s_th = -s_th;
    }
    float lam_e = tr > 0.0f ? (g * lam) : lam;
    float mu1 = e1 > 0.0f ? (g * mu) : mu, mu2 = e2 > 0.0f ? (g * mu) : mu;
    float ep1 = e1 > 0.0f ? (g * e1) : e1, ep2 = e2 > 0.0f ? (g * e2) : e2;
    float mu12 = (rad > 1e-12f * mag + 1e-30f) ? (mu * ((ep1 - ep2) / (e1 - e2))) : mu1;
    float c2 = c_th * c_th, s2 = s_th * s_th, cs = c_th * s_th, dcs = c2 - s2;
    float v1_0 = c2, v1_1 = s2, v1_2 = cs;
    float v2_0 = s2, v2_1 = c2, v2_2 = -cs;
    float v3_0 = -cs, v3_1 = cs, v3_2 = 0.5f * dcs;
    float k1 = 2.0f * mu1, k2 = 2.0f * mu2, k3 = 4.0f * mu12;
    float c11 = lam_e + k1 * v1_0 * v1_0 + k2 * v2_0 * v2_0 + k3 * v3_0 * v3_0;
    float c22 = lam_e + k1 * v1_1 * v1_1 + k2 * v2_1 * v2_1 + k3 * v3_1 * v3_1;
    float c12 = lam_e + k1 * v1_0 * v1_1 + k2 * v2_0 * v2_1 + k3 * v3_0 * v3_1;
    float c13 = k1 * v1_0 * v1_2 + k2 * v2_0 * v2_2 + k3 * v3_0 * v3_2;
    float c23 = k1 * v1_1 * v1_2 + k2 * v2_1 * v2_2 + k3 * v3_1 * v3_2;
    float c33 = k1 * v1_2 * v1_2 + k2 * v2_2 * v2_2 + k3 * v3_2 * v3_2;
    out->c11 = c11; out->c22 = c22; out->c12 = c12;
    out->c13 = c13; out->c23 = c23; out->c33 = c33;
    out->sxx = c11 * exx + c12 * eyy + c13 * gxy;
    out->syy = c12 * exx + c22 * eyy + c23 * gxy;
    out->sxy = c13 * exx + c23 * eyy + c33 * gxy;
    out->psi_p = psi_p;
}

static inline void frvs_pf_corner(
    const frvs_pf_em *em, const float *u, uint32_t nx, uint32_t ex, uint32_t ey,
    uint32_t loc, float ryx, float rxy, float *fx_io, float *fy_io,
    float *dxx_io, float *dyy_io)
{
    static const float sxt[4] = {-1.0f, 1.0f, -1.0f, 1.0f};
    static const float syt[4] = {-1.0f, -1.0f, 1.0f, 1.0f};
    size_t n0 = (size_t)ey * nx + ex;
    size_t nd[4] = {n0, n0 + 1u, n0 + nx, n0 + nx + 1u};
    float sxi = sxt[loc], syi = syt[loc], fx = 0.0f, fy = 0.0f;
    float c11 = em->c11, c22 = em->c22, c12 = em->c12;
    float c13 = em->c13, c23 = em->c23, c33 = em->c33;
    for (uint32_t j = 0u; j < 4u; j++) {
        float sxj = sxt[j], syj = syt[j];
        float gxx = ryx * (1.0f / 6.0f) * (sxi * sxj) * (syi * syj > 0.0f ? 2.0f : 1.0f);
        float gyy = rxy * (1.0f / 6.0f) * (syi * syj) * (sxi * sxj > 0.0f ? 2.0f : 1.0f);
        float gxy = 0.25f * (sxi * syj), gyx = 0.25f * (syi * sxj);
        float kxx = c11 * gxx + c33 * gyy + c13 * (gxy + gyx);
        float kxy = c12 * gxy + c33 * gyx + c13 * gxx + c23 * gyy;
        float kyx = c12 * gyx + c33 * gxy + c13 * gxx + c23 * gyy;
        float kyy = c33 * gxx + c22 * gyy + c23 * (gxy + gyx);
        float ux = u[2u * nd[j]], uy = u[2u * nd[j] + 1u];
        fx += kxx * ux + kxy * uy;
        fy += kyx * ux + kyy * uy;
        if (j == loc) {
            if (dxx_io) *dxx_io += kxx;
            if (dyy_io) *dyy_io += kyy;
        }
    }
    *fx_io += fx;
    *fy_io += fy;
}

static bm_status run_pf_cpu_base(BmFrVsState *st, int use_vdsp)
{
    const bm_fracture_phasefield_params *p = &st->p_pf;
    const uint32_t nx = p->nx, ny = p->ny, ex_n = nx - 1u, ey_n = ny - 1u;
    const size_t nn = (size_t)nx * ny;
    const uint32_t *bc = st->b_u0;
    float *u = st->b_io0, *d = st->b_io1, *h = st->b_io2, *sout = st->b_out0;
    frvs_pf_em *em = (frvs_pf_em *)st->w0;
    float *r_v = st->w1, *z_v = st->w2, *p_v = st->w3, *ap_v = st->w4;
    float *diag_v = st->w5, *d_old = st->w6, *d_rhs = st->w7;
    uint8_t *act = st->w_act;

    const float dx = p->dx, dy = p->dy, area = dx * dy;
    const float ryx = dy / dx, rxy = dx / dy;
    const float nu = p->poisson, mu = p->young_mod / (2.0f * (1.0f + nu));
    const float lam = (p->flags & BM_FRACTURE_PF_FLAG_PLANE_STRESS)
                          ? (p->young_mod * nu) / (1.0f - nu * nu)
                          : (p->young_mod * nu) /
                                ((1.0f + nu) * (1.0f - 2.0f * nu));
    const float c_mass = p->gc / p->l0, c_lap = p->gc * p->l0;
    const float k_res = p->k_res;
    dispatch_queue_t q = dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);

    // 1. Element Miehe split
    dispatch_apply(FRVS_PARTS, q, ^(size_t tid) {
        uint32_t y0 = (uint32_t)(((uint64_t)tid * ey_n) / FRVS_PARTS);
        uint32_t y1 = (uint32_t)(((uint64_t)(tid + 1u) * ey_n) / FRVS_PARTS);
        for (uint32_t iy = y0; iy < y1; iy++)
            for (uint32_t ix = 0u; ix < ex_n; ix++)
                frvs_pf_elem_one(u, d, nx, ix, iy, dx, dy, lam, mu, k_res,
                                 &em[(size_t)iy * ex_n + ix]);
    });

    // 2. Displacement PCG init: ap = K*u, r = -ap on free DOFs
    dispatch_apply(FRVS_PARTS, q, ^(size_t tid) {
        uint32_t y0 = (uint32_t)(((uint64_t)tid * ny) / FRVS_PARTS);
        uint32_t y1 = (uint32_t)(((uint64_t)(tid + 1u) * ny) / FRVS_PARTS);
        for (uint32_t iy = y0; iy < y1; iy++) {
            for (uint32_t ix = 0u; ix < nx; ix++) {
                size_t nid = (size_t)iy * nx + ix;
                uint32_t mask = bc[nid];
                float fx = 0.0f, fy = 0.0f, dxx = 0.0f, dyy = 0.0f;
                if (ix > 0u && iy > 0u)
                    frvs_pf_corner(&em[(size_t)(iy - 1u) * ex_n + (ix - 1u)], u, nx, ix - 1u, iy - 1u, 3u, ryx, rxy, &fx, &fy, &dxx, &dyy);
                if (ix < ex_n && iy > 0u)
                    frvs_pf_corner(&em[(size_t)(iy - 1u) * ex_n + ix], u, nx, ix, iy - 1u, 2u, ryx, rxy, &fx, &fy, &dxx, &dyy);
                if (ix > 0u && iy < ey_n)
                    frvs_pf_corner(&em[(size_t)iy * ex_n + (ix - 1u)], u, nx, ix - 1u, iy, 1u, ryx, rxy, &fx, &fy, &dxx, &dyy);
                if (ix < ex_n && iy < ey_n)
                    frvs_pf_corner(&em[(size_t)iy * ex_n + ix], u, nx, ix, iy, 0u, ryx, rxy, &fx, &fy, &dxx, &dyy);
                float rx = (mask & 1u) ? 0.0f : -fx;
                float ry = (mask & 2u) ? 0.0f : -fy;
                float dxv = ((mask & 1u) || dxx <= 0.0f) ? 1.0f : dxx;
                float dyv = ((mask & 2u) || dyy <= 0.0f) ? 1.0f : dyy;
                r_v[2u * nid] = rx; r_v[2u * nid + 1u] = ry;
                diag_v[2u * nid] = dxv; diag_v[2u * nid + 1u] = dyv;
                z_v[2u * nid] = rx / dxv; z_v[2u * nid + 1u] = ry / dyv;
                p_v[2u * nid] = z_v[2u * nid]; p_v[2u * nid + 1u] = z_v[2u * nid + 1u];
            }
        }
    });

    double rz_old = 0.0;
    if (use_vdsp) {
        float rz_f = 0.0f;
        vDSP_dotpr(r_v, 1, z_v, 1, &rz_f, (vDSP_Length)(nn * 2u));
        rz_old = (double)rz_f;
    } else {
        for (size_t i = 0u; i < nn * 2u; i++) rz_old += (double)r_v[i] * z_v[i];
    }

    for (uint32_t it = 0u; it < p->disp_iters; it++) {
        dispatch_apply(FRVS_PARTS, q, ^(size_t tid) {
            uint32_t y0 = (uint32_t)(((uint64_t)tid * ny) / FRVS_PARTS);
            uint32_t y1 = (uint32_t)(((uint64_t)(tid + 1u) * ny) / FRVS_PARTS);
            for (uint32_t iy = y0; iy < y1; iy++) {
                for (uint32_t ix = 0u; ix < nx; ix++) {
                    size_t nid = (size_t)iy * nx + ix;
                    uint32_t mask = bc[nid];
                    float fx = 0.0f, fy = 0.0f;
                    if (ix > 0u && iy > 0u)
                        frvs_pf_corner(&em[(size_t)(iy - 1u) * ex_n + (ix - 1u)], p_v, nx, ix - 1u, iy - 1u, 3u, ryx, rxy, &fx, &fy, NULL, NULL);
                    if (ix < ex_n && iy > 0u)
                        frvs_pf_corner(&em[(size_t)(iy - 1u) * ex_n + ix], p_v, nx, ix, iy - 1u, 2u, ryx, rxy, &fx, &fy, NULL, NULL);
                    if (ix > 0u && iy < ey_n)
                        frvs_pf_corner(&em[(size_t)iy * ex_n + (ix - 1u)], p_v, nx, ix - 1u, iy, 1u, ryx, rxy, &fx, &fy, NULL, NULL);
                    if (ix < ex_n && iy < ey_n)
                        frvs_pf_corner(&em[(size_t)iy * ex_n + ix], p_v, nx, ix, iy, 0u, ryx, rxy, &fx, &fy, NULL, NULL);
                    ap_v[2u * nid] = (mask & 1u) ? 0.0f : fx;
                    ap_v[2u * nid + 1u] = (mask & 2u) ? 0.0f : fy;
                }
            }
        });
        double pAp = 0.0;
        if (use_vdsp) {
            float pf = 0.0f;
            vDSP_dotpr(p_v, 1, ap_v, 1, &pf, (vDSP_Length)(nn * 2u));
            pAp = (double)pf;
        } else {
            for (size_t i = 0u; i < nn * 2u; i++) pAp += (double)p_v[i] * ap_v[i];
        }
        float alpha = (pAp > 1e-30 && rz_old > 1e-30) ? (float)(rz_old / pAp) : 0.0f;
        double rz_new = 0.0;
        if (use_vdsp) {
            float neg_al = -alpha;
            vDSP_vsma(p_v, 1, &alpha, u, 1, u, 1, (vDSP_Length)(nn * 2u));
            vDSP_vsma(ap_v, 1, &neg_al, r_v, 1, r_v, 1, (vDSP_Length)(nn * 2u));
            vDSP_vdiv(diag_v, 1, r_v, 1, z_v, 1, (vDSP_Length)(nn * 2u));
            float rzf = 0.0f;
            vDSP_dotpr(r_v, 1, z_v, 1, &rzf, (vDSP_Length)(nn * 2u));
            rz_new = (double)rzf;
            float beta = (rz_old > 1e-30) ? (float)(rz_new / rz_old) : 0.0f;
            if (!isfinite(beta) || beta > 100.0f) beta = 0.0f;
            vDSP_vsma(p_v, 1, &beta, z_v, 1, p_v, 1, (vDSP_Length)(nn * 2u));
        } else {
            for (size_t i = 0u; i < nn * 2u; i++) {
                u[i] += alpha * p_v[i];
                r_v[i] -= alpha * ap_v[i];
                z_v[i] = r_v[i] / diag_v[i];
                rz_new += (double)r_v[i] * z_v[i];
            }
            float beta = (rz_old > 1e-30) ? (float)(rz_new / rz_old) : 0.0f;
            if (!isfinite(beta) || beta > 100.0f) beta = 0.0f;
            for (size_t i = 0u; i < nn * 2u; i++) p_v[i] = z_v[i] + beta * p_v[i];
        }
        rz_old = rz_new;
    }

    // 3. Recompute psi+ and monotonic H + damage RHS
    dispatch_apply(FRVS_PARTS, q, ^(size_t tid) {
        uint32_t y0 = (uint32_t)(((uint64_t)tid * ey_n) / FRVS_PARTS);
        uint32_t y1 = (uint32_t)(((uint64_t)(tid + 1u) * ey_n) / FRVS_PARTS);
        for (uint32_t iy = y0; iy < y1; iy++)
            for (uint32_t ix = 0u; ix < ex_n; ix++)
                frvs_pf_elem_one(u, d, nx, ix, iy, dx, dy, lam, mu, k_res,
                                 &em[(size_t)iy * ex_n + ix]);
    });
    dispatch_apply(FRVS_PARTS, q, ^(size_t tid) {
        uint32_t y0 = (uint32_t)(((uint64_t)tid * ny) / FRVS_PARTS);
        uint32_t y1 = (uint32_t)(((uint64_t)(tid + 1u) * ny) / FRVS_PARTS);
        for (uint32_t iy = y0; iy < y1; iy++) {
            float wy = (iy == 0u || iy == ny - 1u) ? 0.5f : 1.0f;
            for (uint32_t ix = 0u; ix < nx; ix++) {
                float wx = (ix == 0u || ix == nx - 1u) ? 0.5f : 1.0f;
                float sp = 0.0f; int cnt = 0;
                if (ix > 0u && iy > 0u) { sp += em[(size_t)(iy - 1u) * ex_n + (ix - 1u)].psi_p; cnt++; }
                if (ix < ex_n && iy > 0u) { sp += em[(size_t)(iy - 1u) * ex_n + ix].psi_p; cnt++; }
                if (ix > 0u && iy < ey_n) { sp += em[(size_t)iy * ex_n + (ix - 1u)].psi_p; cnt++; }
                if (ix < ex_n && iy < ey_n) { sp += em[(size_t)iy * ex_n + ix].psi_p; cnt++; }
                size_t nid = (size_t)iy * nx + ix;
                float pn = sp / (float)cnt;
                if (pn > h[nid]) h[nid] = pn;
                d_old[nid] = d[nid];
                d_rhs[nid] = (bc[nid] & 4u) ? 0.0f : (area * wx * wy) * (2.0f * h[nid]);
            }
        }
    });

    // 4. Damage Helmholtz box-projected PCG
    memset(act, 0, nn);
    memset(p_v, 0, nn * sizeof(float));
    double drz_prev = 0.0;
    for (uint32_t it = 0u; it < p->dmg_iters; it++) {
        dispatch_apply(FRVS_PARTS, q, ^(size_t tid) {
            uint32_t y0 = (uint32_t)(((uint64_t)tid * ny) / FRVS_PARTS);
            uint32_t y1 = (uint32_t)(((uint64_t)(tid + 1u) * ny) / FRVS_PARTS);
            for (uint32_t iy = y0; iy < y1; iy++) {
                float wy = (iy == 0u || iy == ny - 1u) ? 0.5f : 1.0f;
                for (uint32_t ix = 0u; ix < nx; ix++) {
                    float wx = (ix == 0u || ix == nx - 1u) ? 0.5f : 1.0f;
                    size_t nid = (size_t)iy * nx + ix;
                    if ((bc[nid] & 4u) != 0u) { ap_v[nid] = 0.0f; diag_v[nid] = 1.0f; continue; }
                    float m_i = area * wx * wy, wh = ryx * wy, wv = rxy * wx;
                    float ld = 0.0f, lo = 0.0f;
                    if (ix > 0u) { ld += wh; lo += wh * d[nid - 1u]; }
                    if (ix + 1u < nx) { ld += wh; lo += wh * d[nid + 1u]; }
                    if (iy > 0u) { ld += wv; lo += wv * d[nid - nx]; }
                    if (iy + 1u < ny) { ld += wv; lo += wv * d[nid + nx]; }
                    float a_ii = m_i * (c_mass + 2.0f * h[nid]) + c_lap * ld;
                    ap_v[nid] = a_ii * d[nid] - c_lap * lo;
                    diag_v[nid] = a_ii > 0.0f ? a_ii : 1.0f;
                }
            }
        });
        int chg = 0;
        double drz = 0.0;
        for (size_t i = 0u; i < nn; i++) {
            if ((bc[i] & 4u) != 0u) { r_v[i] = 0.0f; z_v[i] = 0.0f; continue; }
            float ri = d_rhs[i] - ap_v[i];
            uint8_t an = 0u;
            if (d[i] <= d_old[i] + 1e-7f && ri <= 0.0f) an = 1u;
            else if (d[i] >= 1.0f - 1e-7f && ri >= 0.0f) an = 2u;
            if (an != act[i]) { act[i] = an; chg = 1; }
            float rf = (an == 0u) ? ri : 0.0f;
            float zi = rf / diag_v[i];
            r_v[i] = rf; z_v[i] = zi;
            drz += (double)rf * zi;
        }
        float beta = (it > 0u && !chg && drz_prev > 1e-30) ? (float)(drz / drz_prev) : 0.0f;
        if (!isfinite(beta) || beta > 100.0f) beta = 0.0f;
        for (size_t i = 0u; i < nn; i++) {
            p_v[i] = (act[i] == 0u && (bc[i] & 4u) == 0u) ? (z_v[i] + beta * p_v[i]) : 0.0f;
        }
        dispatch_apply(FRVS_PARTS, q, ^(size_t tid) {
            uint32_t y0 = (uint32_t)(((uint64_t)tid * ny) / FRVS_PARTS);
            uint32_t y1 = (uint32_t)(((uint64_t)(tid + 1u) * ny) / FRVS_PARTS);
            for (uint32_t iy = y0; iy < y1; iy++) {
                float wy = (iy == 0u || iy == ny - 1u) ? 0.5f : 1.0f;
                for (uint32_t ix = 0u; ix < nx; ix++) {
                    float wx = (ix == 0u || ix == nx - 1u) ? 0.5f : 1.0f;
                    size_t nid = (size_t)iy * nx + ix;
                    if ((bc[nid] & 4u) != 0u) { ap_v[nid] = 0.0f; continue; }
                    float m_i = area * wx * wy, wh = ryx * wy, wv = rxy * wx;
                    float ld = 0.0f, lo = 0.0f;
                    if (ix > 0u) { ld += wh; lo += wh * p_v[nid - 1u]; }
                    if (ix + 1u < nx) { ld += wh; lo += wh * p_v[nid + 1u]; }
                    if (iy > 0u) { ld += wv; lo += wv * p_v[nid - nx]; }
                    if (iy + 1u < ny) { ld += wv; lo += wv * p_v[nid + nx]; }
                    float a_ii = m_i * (c_mass + 2.0f * h[nid]) + c_lap * ld;
                    ap_v[nid] = a_ii * p_v[nid] - c_lap * lo;
                }
            }
        });
        double pAp = 0.0, rp = 0.0;
        if (use_vdsp) {
            float pf = 0.0f, rf = 0.0f;
            vDSP_dotpr(p_v, 1, ap_v, 1, &pf, (vDSP_Length)nn);
            vDSP_dotpr(r_v, 1, p_v, 1, &rf, (vDSP_Length)nn);
            pAp = (double)pf; rp = (double)rf;
        } else {
            for (size_t i = 0u; i < nn; i++) {
                pAp += (double)p_v[i] * ap_v[i];
                rp += (double)r_v[i] * p_v[i];
            }
        }
        if (pAp <= 1e-30 || rp <= 0.0) { drz_prev = 0.0; continue; }
        float alpha = (float)(rp / pAp);
        int clipped = 0;
        for (size_t i = 0u; i < nn; i++) {
            if ((bc[i] & 4u) != 0u) continue;
            float dn = d[i] + alpha * p_v[i];
            if (dn < d_old[i]) { dn = d_old[i]; clipped = 1; }
            if (dn > 1.0f) { dn = 1.0f; clipped = 1; }
            d[i] = dn;
        }
        drz_prev = clipped ? 0.0 : drz;
    }

    // 5. Final stress evaluation
    dispatch_apply(FRVS_PARTS, q, ^(size_t tid) {
        uint32_t y0 = (uint32_t)(((uint64_t)tid * ey_n) / FRVS_PARTS);
        uint32_t y1 = (uint32_t)(((uint64_t)(tid + 1u) * ey_n) / FRVS_PARTS);
        for (uint32_t iy = y0; iy < y1; iy++)
            for (uint32_t ix = 0u; ix < ex_n; ix++)
                frvs_pf_elem_one(u, d, nx, ix, iy, dx, dy, lam, mu, k_res,
                                 &em[(size_t)iy * ex_n + ix]);
    });
    dispatch_apply(FRVS_PARTS, q, ^(size_t tid) {
        uint32_t y0 = (uint32_t)(((uint64_t)tid * ny) / FRVS_PARTS);
        uint32_t y1 = (uint32_t)(((uint64_t)(tid + 1u) * ny) / FRVS_PARTS);
        for (uint32_t iy = y0; iy < y1; iy++) {
            for (uint32_t ix = 0u; ix < nx; ix++) {
                float sx = 0.0f, sy = 0.0f, sxy = 0.0f, ps = 0.0f;
                int cnt = 0;
                if (ix > 0u && iy > 0u) { const frvs_pf_em *e = &em[(size_t)(iy - 1u) * ex_n + (ix - 1u)]; sx += e->sxx; sy += e->syy; sxy += e->sxy; ps += e->psi_p; cnt++; }
                if (ix < ex_n && iy > 0u) { const frvs_pf_em *e = &em[(size_t)(iy - 1u) * ex_n + ix]; sx += e->sxx; sy += e->syy; sxy += e->sxy; ps += e->psi_p; cnt++; }
                if (ix > 0u && iy < ey_n) { const frvs_pf_em *e = &em[(size_t)iy * ex_n + (ix - 1u)]; sx += e->sxx; sy += e->syy; sxy += e->sxy; ps += e->psi_p; cnt++; }
                if (ix < ex_n && iy < ey_n) { const frvs_pf_em *e = &em[(size_t)iy * ex_n + ix]; sx += e->sxx; sy += e->syy; sxy += e->sxy; ps += e->psi_p; cnt++; }
                float inv = 1.0f / (float)cnt;
                size_t nid = (size_t)iy * nx + ix;
                sout[4u * nid] = sx * inv; sout[4u * nid + 1u] = sy * inv;
                sout[4u * nid + 2u] = sxy * inv; sout[4u * nid + 3u] = ps * inv;
            }
        }
    });
    return BM_OK;
}

static MPSGraphTensor *mg_pf_q4_ku(
    MPSGraph *g, MPSGraphTensor *em6, MPSGraphTensor *ux, MPSGraphTensor *uy,
    uint32_t nx, uint32_t ny, float ryx, float rxy,
    MPSGraphTensor **fy_out, MPSGraphTensor **dxx_out, MPSGraphTensor **dyy_out)
{
    uint32_t ex = nx - 1u, ey = ny - 1u;
    MPSGraphTensor *c11 = [g sliceTensor:em6 dimension:0 start:0 length:1 name:nil];
    MPSGraphTensor *c22 = [g sliceTensor:em6 dimension:0 start:1 length:1 name:nil];
    MPSGraphTensor *c12 = [g sliceTensor:em6 dimension:0 start:2 length:1 name:nil];
    MPSGraphTensor *c13 = [g sliceTensor:em6 dimension:0 start:3 length:1 name:nil];
    MPSGraphTensor *c23 = [g sliceTensor:em6 dimension:0 start:4 length:1 name:nil];
    MPSGraphTensor *c33 = [g sliceTensor:em6 dimension:0 start:5 length:1 name:nil];
    NSArray<NSNumber *> *she = @[@(ey), @(ex)];
    c11 = [g reshapeTensor:c11 withShape:she name:nil];
    c22 = [g reshapeTensor:c22 withShape:she name:nil];
    c12 = [g reshapeTensor:c12 withShape:she name:nil];
    c13 = [g reshapeTensor:c13 withShape:she name:nil];
    c23 = [g reshapeTensor:c23 withShape:she name:nil];
    c33 = [g reshapeTensor:c33 withShape:she name:nil];

    MPSGraphTensor *uxc[4], *uyc[4];
    for (int j = 0; j < 4; j++) {
        NSInteger sy0 = (j >= 2) ? 1 : 0, sx0 = (j & 1) ? 1 : 0;
        uxc[j] = [g sliceTensor:[g sliceTensor:ux dimension:0 start:sy0 length:ey name:nil]
                      dimension:1 start:sx0 length:ex name:nil];
        uyc[j] = [g sliceTensor:[g sliceTensor:uy dimension:0 start:sy0 length:ey name:nil]
                      dimension:1 start:sx0 length:ex name:nil];
    }

    static const float sxt[4] = {-1.0f, 1.0f, -1.0f, 1.0f};
    static const float syt[4] = {-1.0f, -1.0f, 1.0f, 1.0f};
    MPSGraphTensor *fx_tot = nil, *fy_tot = nil, *dxx_tot = nil, *dyy_tot = nil;
    for (int loc = 0; loc < 4; loc++) {
        float sxi = sxt[loc], syi = syt[loc];
        MPSGraphTensor *flx = nil, *fly = nil, *dlx = nil, *dly = nil;
        for (int j = 0; j < 4; j++) {
            float sxj = sxt[j], syj = syt[j];
            float gxx = ryx * (1.0f / 6.0f) * (sxi * sxj) * (syi * syj > 0.0f ? 2.0f : 1.0f);
            float gyy = rxy * (1.0f / 6.0f) * (syi * syj) * (sxi * sxj > 0.0f ? 2.0f : 1.0f);
            float gxy = 0.25f * (sxi * syj), gyx = 0.25f * (syi * sxj);
            MPSGraphTensor *tgxx = [g constantWithScalar:gxx dataType:MPSDataTypeFloat32];
            MPSGraphTensor *tgyy = [g constantWithScalar:gyy dataType:MPSDataTypeFloat32];
            MPSGraphTensor *tgxy = [g constantWithScalar:gxy dataType:MPSDataTypeFloat32];
            MPSGraphTensor *tgyx = [g constantWithScalar:gyx dataType:MPSDataTypeFloat32];
            MPSGraphTensor *tgsum = [g constantWithScalar:(gxy + gyx) dataType:MPSDataTypeFloat32];

            MPSGraphTensor *kxx = [g additionWithPrimaryTensor:
                [g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:c11 secondaryTensor:tgxx name:nil]
                             secondaryTensor:[g multiplicationWithPrimaryTensor:c33 secondaryTensor:tgyy name:nil] name:nil]
                secondaryTensor:[g multiplicationWithPrimaryTensor:c13 secondaryTensor:tgsum name:nil] name:nil];
            MPSGraphTensor *kyy = [g additionWithPrimaryTensor:
                [g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:c33 secondaryTensor:tgxx name:nil]
                             secondaryTensor:[g multiplicationWithPrimaryTensor:c22 secondaryTensor:tgyy name:nil] name:nil]
                secondaryTensor:[g multiplicationWithPrimaryTensor:c23 secondaryTensor:tgsum name:nil] name:nil];
            MPSGraphTensor *kxy = [g additionWithPrimaryTensor:
                [g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:c12 secondaryTensor:tgxy name:nil]
                             secondaryTensor:[g multiplicationWithPrimaryTensor:c33 secondaryTensor:tgyx name:nil] name:nil]
                secondaryTensor:[g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:c13 secondaryTensor:tgxx name:nil]
                                             secondaryTensor:[g multiplicationWithPrimaryTensor:c23 secondaryTensor:tgyy name:nil] name:nil] name:nil];
            MPSGraphTensor *kyx = [g additionWithPrimaryTensor:
                [g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:c12 secondaryTensor:tgyx name:nil]
                             secondaryTensor:[g multiplicationWithPrimaryTensor:c33 secondaryTensor:tgxy name:nil] name:nil]
                secondaryTensor:[g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:c13 secondaryTensor:tgxx name:nil]
                                             secondaryTensor:[g multiplicationWithPrimaryTensor:c23 secondaryTensor:tgyy name:nil] name:nil] name:nil];
            MPSGraphTensor *tx = [g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:kxx secondaryTensor:uxc[j] name:nil]
                                              secondaryTensor:[g multiplicationWithPrimaryTensor:kxy secondaryTensor:uyc[j] name:nil] name:nil];
            MPSGraphTensor *ty = [g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:kyx secondaryTensor:uxc[j] name:nil]
                                              secondaryTensor:[g multiplicationWithPrimaryTensor:kyy secondaryTensor:uyc[j] name:nil] name:nil];
            flx = flx ? [g additionWithPrimaryTensor:flx secondaryTensor:tx name:nil] : tx;
            fly = fly ? [g additionWithPrimaryTensor:fly secondaryTensor:ty name:nil] : ty;
            if (j == loc) { dlx = kxx; dly = kyy; }
        }
        NSArray<NSNumber *> *lp = @[@((loc >= 2) ? 1 : 0), @((loc & 1) ? 1 : 0)];
        NSArray<NSNumber *> *rp = @[@((loc >= 2) ? 0 : 1), @((loc & 1) ? 0 : 1)];
        flx = [g padTensor:flx withPaddingMode:MPSGraphPaddingModeZero leftPadding:lp rightPadding:rp constantValue:0.0 name:nil];
        fly = [g padTensor:fly withPaddingMode:MPSGraphPaddingModeZero leftPadding:lp rightPadding:rp constantValue:0.0 name:nil];
        fx_tot = fx_tot ? [g additionWithPrimaryTensor:fx_tot secondaryTensor:flx name:nil] : flx;
        fy_tot = fy_tot ? [g additionWithPrimaryTensor:fy_tot secondaryTensor:fly name:nil] : fly;
        if (dxx_out != NULL) {
            dlx = [g padTensor:dlx withPaddingMode:MPSGraphPaddingModeZero leftPadding:lp rightPadding:rp constantValue:0.0 name:nil];
            dly = [g padTensor:dly withPaddingMode:MPSGraphPaddingModeZero leftPadding:lp rightPadding:rp constantValue:0.0 name:nil];
            dxx_tot = dxx_tot ? [g additionWithPrimaryTensor:dxx_tot secondaryTensor:dlx name:nil] : dlx;
            dyy_tot = dyy_tot ? [g additionWithPrimaryTensor:dyy_tot secondaryTensor:dly name:nil] : dly;
        }
    }
    *fy_out = fy_tot;
    if (dxx_out) *dxx_out = dxx_tot;
    if (dyy_out) *dyy_out = dyy_tot;
    return fx_tot;
}

static MPSGraphTensor *mg_pf_elem_build(
    MPSGraph *g, MPSGraphTensor *ux, MPSGraphTensor *uy, MPSGraphTensor *d,
    uint32_t nx, uint32_t ny, float dx, float dy, float lam, float mu,
    float k_res, MPSGraphTensor **psi_out, MPSGraphTensor **s3_out)
{
    uint32_t ex = nx - 1u, ey = ny - 1u;
    MPSGraphTensor *ux00 = [g sliceTensor:[g sliceTensor:ux dimension:0 start:0 length:ey name:nil] dimension:1 start:0 length:ex name:nil];
    MPSGraphTensor *ux10 = [g sliceTensor:[g sliceTensor:ux dimension:0 start:0 length:ey name:nil] dimension:1 start:1 length:ex name:nil];
    MPSGraphTensor *ux01 = [g sliceTensor:[g sliceTensor:ux dimension:0 start:1 length:ey name:nil] dimension:1 start:0 length:ex name:nil];
    MPSGraphTensor *ux11 = [g sliceTensor:[g sliceTensor:ux dimension:0 start:1 length:ey name:nil] dimension:1 start:1 length:ex name:nil];
    MPSGraphTensor *uy00 = [g sliceTensor:[g sliceTensor:uy dimension:0 start:0 length:ey name:nil] dimension:1 start:0 length:ex name:nil];
    MPSGraphTensor *uy10 = [g sliceTensor:[g sliceTensor:uy dimension:0 start:0 length:ey name:nil] dimension:1 start:1 length:ex name:nil];
    MPSGraphTensor *uy01 = [g sliceTensor:[g sliceTensor:uy dimension:0 start:1 length:ey name:nil] dimension:1 start:0 length:ex name:nil];
    MPSGraphTensor *uy11 = [g sliceTensor:[g sliceTensor:uy dimension:0 start:1 length:ey name:nil] dimension:1 start:1 length:ex name:nil];
    MPSGraphTensor *d00 = [g sliceTensor:[g sliceTensor:d dimension:0 start:0 length:ey name:nil] dimension:1 start:0 length:ex name:nil];
    MPSGraphTensor *d10 = [g sliceTensor:[g sliceTensor:d dimension:0 start:0 length:ey name:nil] dimension:1 start:1 length:ex name:nil];
    MPSGraphTensor *d01 = [g sliceTensor:[g sliceTensor:d dimension:0 start:1 length:ey name:nil] dimension:1 start:0 length:ex name:nil];
    MPSGraphTensor *d11 = [g sliceTensor:[g sliceTensor:d dimension:0 start:1 length:ey name:nil] dimension:1 start:1 length:ex name:nil];

    MPSGraphTensor *i2dx = [g constantWithScalar:(0.5f / dx) dataType:MPSDataTypeFloat32];
    MPSGraphTensor *i2dy = [g constantWithScalar:(0.5f / dy) dataType:MPSDataTypeFloat32];
    MPSGraphTensor *exx = [g multiplicationWithPrimaryTensor:
        [g additionWithPrimaryTensor:[g subtractionWithPrimaryTensor:ux10 secondaryTensor:ux00 name:nil]
                     secondaryTensor:[g subtractionWithPrimaryTensor:ux11 secondaryTensor:ux01 name:nil] name:nil]
        secondaryTensor:i2dx name:nil];
    MPSGraphTensor *eyy = [g multiplicationWithPrimaryTensor:
        [g additionWithPrimaryTensor:[g subtractionWithPrimaryTensor:uy01 secondaryTensor:uy00 name:nil]
                     secondaryTensor:[g subtractionWithPrimaryTensor:uy11 secondaryTensor:uy10 name:nil] name:nil]
        secondaryTensor:i2dy name:nil];
    MPSGraphTensor *gxy = [g additionWithPrimaryTensor:
        [g multiplicationWithPrimaryTensor:
            [g additionWithPrimaryTensor:[g subtractionWithPrimaryTensor:ux01 secondaryTensor:ux00 name:nil]
                         secondaryTensor:[g subtractionWithPrimaryTensor:ux11 secondaryTensor:ux10 name:nil] name:nil]
            secondaryTensor:i2dy name:nil]
        secondaryTensor:[g multiplicationWithPrimaryTensor:
            [g additionWithPrimaryTensor:[g subtractionWithPrimaryTensor:uy10 secondaryTensor:uy00 name:nil]
                         secondaryTensor:[g subtractionWithPrimaryTensor:uy11 secondaryTensor:uy01 name:nil] name:nil]
            secondaryTensor:i2dx name:nil] name:nil];

    MPSGraphTensor *z0 = [g constantWithScalar:0.0f dataType:MPSDataTypeFloat32];
    MPSGraphTensor *o1 = [g constantWithScalar:1.0f dataType:MPSDataTypeFloat32];
    MPSGraphTensor *hf = [g constantWithScalar:0.5f dataType:MPSDataTypeFloat32];
    MPSGraphTensor *tr = [g additionWithPrimaryTensor:exx secondaryTensor:eyy name:nil];
    MPSGraphTensor *m = [g multiplicationWithPrimaryTensor:hf secondaryTensor:tr name:nil];
    MPSGraphTensor *hd = [g multiplicationWithPrimaryTensor:hf secondaryTensor:[g subtractionWithPrimaryTensor:exx secondaryTensor:eyy name:nil] name:nil];
    MPSGraphTensor *exy = [g multiplicationWithPrimaryTensor:hf secondaryTensor:gxy name:nil];
    MPSGraphTensor *rad = [g squareRootWithTensor:[g additionWithPrimaryTensor:[g squareWithTensor:hd name:nil]
                                                               secondaryTensor:[g squareWithTensor:exy name:nil] name:nil] name:nil];
    MPSGraphTensor *e1 = [g additionWithPrimaryTensor:m secondaryTensor:rad name:nil];
    MPSGraphTensor *e2 = [g subtractionWithPrimaryTensor:m secondaryTensor:rad name:nil];
    MPSGraphTensor *de = [g multiplicationWithPrimaryTensor:[g constantWithScalar:0.25f dataType:MPSDataTypeFloat32]
                                            secondaryTensor:[g additionWithPrimaryTensor:[g additionWithPrimaryTensor:d00 secondaryTensor:d10 name:nil]
                                                                         secondaryTensor:[g additionWithPrimaryTensor:d01 secondaryTensor:d11 name:nil] name:nil] name:nil];
    MPSGraphTensor *om = [g subtractionWithPrimaryTensor:o1 secondaryTensor:de name:nil];
    MPSGraphTensor *gd = [g additionWithPrimaryTensor:[g squareWithTensor:om name:nil]
                                      secondaryTensor:[g constantWithScalar:k_res dataType:MPSDataTypeFloat32] name:nil];

    MPSGraphTensor *trp = [g maximumWithPrimaryTensor:tr secondaryTensor:z0 name:nil];
    MPSGraphTensor *e1p = [g maximumWithPrimaryTensor:e1 secondaryTensor:z0 name:nil];
    MPSGraphTensor *e2p = [g maximumWithPrimaryTensor:e2 secondaryTensor:z0 name:nil];
    MPSGraphTensor *psi = [g additionWithPrimaryTensor:
        [g multiplicationWithPrimaryTensor:[g constantWithScalar:(0.5f * lam) dataType:MPSDataTypeFloat32]
                           secondaryTensor:[g squareWithTensor:trp name:nil] name:nil]
        secondaryTensor:[g multiplicationWithPrimaryTensor:[g constantWithScalar:mu dataType:MPSDataTypeFloat32]
                                           secondaryTensor:[g additionWithPrimaryTensor:[g squareWithTensor:e1p name:nil]
                                                                        secondaryTensor:[g squareWithTensor:e2p name:nil] name:nil] name:nil] name:nil];

    MPSGraphTensor *tmu = [g constantWithScalar:mu dataType:MPSDataTypeFloat32];
    MPSGraphTensor *tlam = [g constantWithScalar:lam dataType:MPSDataTypeFloat32];
    MPSGraphTensor *pos_rad = [g greaterThanWithPrimaryTensor:rad secondaryTensor:[g constantWithScalar:1e-20f dataType:MPSDataTypeFloat32] name:nil];
    MPSGraphTensor *safe_rad = [g selectWithPredicateTensor:pos_rad truePredicateTensor:rad falsePredicateTensor:o1 name:nil];
    MPSGraphTensor *c2r = [g clampWithTensor:[g divisionWithPrimaryTensor:hd secondaryTensor:safe_rad name:nil]
                              minValueTensor:[g constantWithScalar:-1.0f dataType:MPSDataTypeFloat32]
                              maxValueTensor:o1 name:nil];
    MPSGraphTensor *cth = [g selectWithPredicateTensor:pos_rad
                                   truePredicateTensor:[g squareRootWithTensor:[g multiplicationWithPrimaryTensor:hf secondaryTensor:[g additionWithPrimaryTensor:o1 secondaryTensor:c2r name:nil] name:nil] name:nil]
                                  falsePredicateTensor:o1 name:nil];
    MPSGraphTensor *sth_p = [g squareRootWithTensor:[g multiplicationWithPrimaryTensor:hf secondaryTensor:[g subtractionWithPrimaryTensor:o1 secondaryTensor:c2r name:nil] name:nil] name:nil];
    MPSGraphTensor *sth = [g selectWithPredicateTensor:pos_rad
                                   truePredicateTensor:[g selectWithPredicateTensor:[g lessThanWithPrimaryTensor:exy secondaryTensor:z0 name:nil]
                                                                truePredicateTensor:[g negativeWithTensor:sth_p name:nil]
                                                               falsePredicateTensor:sth_p name:nil]
                                  falsePredicateTensor:z0 name:nil];

    MPSGraphTensor *lam_e = [g selectWithPredicateTensor:[g greaterThanWithPrimaryTensor:tr secondaryTensor:z0 name:nil]
                                     truePredicateTensor:[g multiplicationWithPrimaryTensor:gd secondaryTensor:tlam name:nil]
                                    falsePredicateTensor:tlam name:nil];
    MPSGraphTensor *gmu = [g multiplicationWithPrimaryTensor:gd secondaryTensor:tmu name:nil];
    MPSGraphTensor *mu1 = [g selectWithPredicateTensor:[g greaterThanWithPrimaryTensor:e1 secondaryTensor:z0 name:nil] truePredicateTensor:gmu falsePredicateTensor:tmu name:nil];
    MPSGraphTensor *mu2 = [g selectWithPredicateTensor:[g greaterThanWithPrimaryTensor:e2 secondaryTensor:z0 name:nil] truePredicateTensor:gmu falsePredicateTensor:tmu name:nil];
    MPSGraphTensor *ep1 = [g selectWithPredicateTensor:[g greaterThanWithPrimaryTensor:e1 secondaryTensor:z0 name:nil] truePredicateTensor:[g multiplicationWithPrimaryTensor:gd secondaryTensor:e1 name:nil] falsePredicateTensor:e1 name:nil];
    MPSGraphTensor *ep2 = [g selectWithPredicateTensor:[g greaterThanWithPrimaryTensor:e2 secondaryTensor:z0 name:nil] truePredicateTensor:[g multiplicationWithPrimaryTensor:gd secondaryTensor:e2 name:nil] falsePredicateTensor:e2 name:nil];
    MPSGraphTensor *de12 = [g selectWithPredicateTensor:pos_rad truePredicateTensor:[g subtractionWithPrimaryTensor:e1 secondaryTensor:e2 name:nil] falsePredicateTensor:o1 name:nil];
    MPSGraphTensor *mu12 = [g selectWithPredicateTensor:pos_rad
                                    truePredicateTensor:[g multiplicationWithPrimaryTensor:tmu secondaryTensor:[g divisionWithPrimaryTensor:[g subtractionWithPrimaryTensor:ep1 secondaryTensor:ep2 name:nil] secondaryTensor:de12 name:nil] name:nil]
                                   falsePredicateTensor:mu1 name:nil];

    MPSGraphTensor *c2 = [g squareWithTensor:cth name:nil];
    MPSGraphTensor *s2 = [g squareWithTensor:sth name:nil];
    MPSGraphTensor *cs = [g multiplicationWithPrimaryTensor:cth secondaryTensor:sth name:nil];
    MPSGraphTensor *v32 = [g multiplicationWithPrimaryTensor:hf secondaryTensor:[g subtractionWithPrimaryTensor:c2 secondaryTensor:s2 name:nil] name:nil];
    MPSGraphTensor *k1 = [g multiplicationWithPrimaryTensor:[g constantWithScalar:2.0f dataType:MPSDataTypeFloat32] secondaryTensor:mu1 name:nil];
    MPSGraphTensor *k2 = [g multiplicationWithPrimaryTensor:[g constantWithScalar:2.0f dataType:MPSDataTypeFloat32] secondaryTensor:mu2 name:nil];
    MPSGraphTensor *k3 = [g multiplicationWithPrimaryTensor:[g constantWithScalar:4.0f dataType:MPSDataTypeFloat32] secondaryTensor:mu12 name:nil];
    MPSGraphTensor *cs2 = [g squareWithTensor:cs name:nil];
    MPSGraphTensor *c11 = [g additionWithPrimaryTensor:lam_e secondaryTensor:[g additionWithPrimaryTensor:[g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:k1 secondaryTensor:[g squareWithTensor:c2 name:nil] name:nil] secondaryTensor:[g multiplicationWithPrimaryTensor:k2 secondaryTensor:[g squareWithTensor:s2 name:nil] name:nil] name:nil] secondaryTensor:[g multiplicationWithPrimaryTensor:k3 secondaryTensor:cs2 name:nil] name:nil] name:nil];
    MPSGraphTensor *c22 = [g additionWithPrimaryTensor:lam_e secondaryTensor:[g additionWithPrimaryTensor:[g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:k1 secondaryTensor:[g squareWithTensor:s2 name:nil] name:nil] secondaryTensor:[g multiplicationWithPrimaryTensor:k2 secondaryTensor:[g squareWithTensor:c2 name:nil] name:nil] name:nil] secondaryTensor:[g multiplicationWithPrimaryTensor:k3 secondaryTensor:cs2 name:nil] name:nil] name:nil];
    MPSGraphTensor *c12 = [g additionWithPrimaryTensor:lam_e secondaryTensor:[g subtractionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:[g additionWithPrimaryTensor:k1 secondaryTensor:k2 name:nil] secondaryTensor:cs2 name:nil] secondaryTensor:[g multiplicationWithPrimaryTensor:k3 secondaryTensor:cs2 name:nil] name:nil] name:nil];
    MPSGraphTensor *c13 = [g subtractionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:[g subtractionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:k1 secondaryTensor:c2 name:nil] secondaryTensor:[g multiplicationWithPrimaryTensor:k2 secondaryTensor:s2 name:nil] name:nil] secondaryTensor:cs name:nil]
                                          secondaryTensor:[g multiplicationWithPrimaryTensor:[g multiplicationWithPrimaryTensor:k3 secondaryTensor:cs name:nil] secondaryTensor:v32 name:nil] name:nil];
    MPSGraphTensor *c23 = [g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:[g subtractionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:k1 secondaryTensor:s2 name:nil] secondaryTensor:[g multiplicationWithPrimaryTensor:k2 secondaryTensor:c2 name:nil] name:nil] secondaryTensor:cs name:nil]
                                       secondaryTensor:[g multiplicationWithPrimaryTensor:[g multiplicationWithPrimaryTensor:k3 secondaryTensor:cs name:nil] secondaryTensor:v32 name:nil] name:nil];
    MPSGraphTensor *c33 = [g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:[g additionWithPrimaryTensor:k1 secondaryTensor:k2 name:nil] secondaryTensor:cs2 name:nil]
                                       secondaryTensor:[g multiplicationWithPrimaryTensor:k3 secondaryTensor:[g squareWithTensor:v32 name:nil] name:nil] name:nil];

    if (psi_out) *psi_out = psi;
    if (s3_out) {
        MPSGraphTensor *sxx = [g additionWithPrimaryTensor:[g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:c11 secondaryTensor:exx name:nil] secondaryTensor:[g multiplicationWithPrimaryTensor:c12 secondaryTensor:eyy name:nil] name:nil] secondaryTensor:[g multiplicationWithPrimaryTensor:c13 secondaryTensor:gxy name:nil] name:nil];
        MPSGraphTensor *syy = [g additionWithPrimaryTensor:[g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:c12 secondaryTensor:exx name:nil] secondaryTensor:[g multiplicationWithPrimaryTensor:c22 secondaryTensor:eyy name:nil] name:nil] secondaryTensor:[g multiplicationWithPrimaryTensor:c23 secondaryTensor:gxy name:nil] name:nil];
        MPSGraphTensor *sxy = [g additionWithPrimaryTensor:[g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:c13 secondaryTensor:exx name:nil] secondaryTensor:[g multiplicationWithPrimaryTensor:c23 secondaryTensor:eyy name:nil] name:nil] secondaryTensor:[g multiplicationWithPrimaryTensor:c33 secondaryTensor:gxy name:nil] name:nil];
        *s3_out = [g stackTensors:@[sxx, syy, sxy, psi] axis:0 name:nil];
    }
    return [g stackTensors:@[c11, c22, c12, c13, c23, c33] axis:0 name:nil];
}

static MPSGraphTensor *mg_pf_dmg_ap(
    MPSGraph *g, MPSGraphTensor *x, MPSGraphTensor *h, MPSGraphTensor *wxy,
    MPSGraphTensor *wx, MPSGraphTensor *wy, uint32_t nx, uint32_t ny,
    float area, float ryx, float rxy, float c_mass, float c_lap,
    MPSGraphTensor **diag_out)
{
    MPSGraphTensor *wh = [g multiplicationWithPrimaryTensor:[g constantWithScalar:ryx dataType:MPSDataTypeFloat32] secondaryTensor:wy name:nil];
    MPSGraphTensor *wv = [g multiplicationWithPrimaryTensor:[g constantWithScalar:rxy dataType:MPSDataTypeFloat32] secondaryTensor:wx name:nil];
    MPSGraphTensor *xl = [g padTensor:[g sliceTensor:x dimension:1 start:0 length:(nx - 1u) name:nil] withPaddingMode:MPSGraphPaddingModeZero leftPadding:@[@0, @1] rightPadding:@[@0, @0] constantValue:0.0 name:nil];
    MPSGraphTensor *xr = [g padTensor:[g sliceTensor:x dimension:1 start:1 length:(nx - 1u) name:nil] withPaddingMode:MPSGraphPaddingModeZero leftPadding:@[@0, @0] rightPadding:@[@0, @1] constantValue:0.0 name:nil];
    MPSGraphTensor *xu = [g padTensor:[g sliceTensor:x dimension:0 start:0 length:(ny - 1u) name:nil] withPaddingMode:MPSGraphPaddingModeZero leftPadding:@[@1, @0] rightPadding:@[@0, @0] constantValue:0.0 name:nil];
    MPSGraphTensor *xd = [g padTensor:[g sliceTensor:x dimension:0 start:1 length:(ny - 1u) name:nil] withPaddingMode:MPSGraphPaddingModeZero leftPadding:@[@0, @0] rightPadding:@[@1, @0] constantValue:0.0 name:nil];
    MPSGraphTensor *o1 = [g constantWithScalar:1.0f dataType:MPSDataTypeFloat32];
    MPSGraphTensor *ones = [g broadcastTensor:o1 toShape:@[@(ny), @(nx)] name:nil];
    MPSGraphTensor *ml = [g padTensor:[g sliceTensor:ones dimension:1 start:0 length:(nx - 1u) name:nil] withPaddingMode:MPSGraphPaddingModeZero leftPadding:@[@0, @1] rightPadding:@[@0, @0] constantValue:0.0 name:nil];
    MPSGraphTensor *mr = [g padTensor:[g sliceTensor:ones dimension:1 start:1 length:(nx - 1u) name:nil] withPaddingMode:MPSGraphPaddingModeZero leftPadding:@[@0, @0] rightPadding:@[@0, @1] constantValue:0.0 name:nil];
    MPSGraphTensor *mu_m = [g padTensor:[g sliceTensor:ones dimension:0 start:0 length:(ny - 1u) name:nil] withPaddingMode:MPSGraphPaddingModeZero leftPadding:@[@1, @0] rightPadding:@[@0, @0] constantValue:0.0 name:nil];
    MPSGraphTensor *md = [g padTensor:[g sliceTensor:ones dimension:0 start:1 length:(ny - 1u) name:nil] withPaddingMode:MPSGraphPaddingModeZero leftPadding:@[@0, @0] rightPadding:@[@1, @0] constantValue:0.0 name:nil];
    MPSGraphTensor *ld = [g additionWithPrimaryTensor:
        [g multiplicationWithPrimaryTensor:wh secondaryTensor:[g additionWithPrimaryTensor:ml secondaryTensor:mr name:nil] name:nil]
        secondaryTensor:[g multiplicationWithPrimaryTensor:wv secondaryTensor:[g additionWithPrimaryTensor:mu_m secondaryTensor:md name:nil] name:nil] name:nil];
    MPSGraphTensor *lo = [g additionWithPrimaryTensor:
        [g multiplicationWithPrimaryTensor:wh secondaryTensor:[g additionWithPrimaryTensor:xl secondaryTensor:xr name:nil] name:nil]
        secondaryTensor:[g multiplicationWithPrimaryTensor:wv secondaryTensor:[g additionWithPrimaryTensor:xu secondaryTensor:xd name:nil] name:nil] name:nil];
    MPSGraphTensor *mi = [g multiplicationWithPrimaryTensor:[g constantWithScalar:area dataType:MPSDataTypeFloat32] secondaryTensor:wxy name:nil];
    MPSGraphTensor *cm2h = [g additionWithPrimaryTensor:[g constantWithScalar:c_mass dataType:MPSDataTypeFloat32]
                                        secondaryTensor:[g multiplicationWithPrimaryTensor:[g constantWithScalar:2.0f dataType:MPSDataTypeFloat32] secondaryTensor:h name:nil] name:nil];
    MPSGraphTensor *tc = [g constantWithScalar:c_lap dataType:MPSDataTypeFloat32];
    MPSGraphTensor *aii = [g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:mi secondaryTensor:cm2h name:nil]
                                       secondaryTensor:[g multiplicationWithPrimaryTensor:tc secondaryTensor:ld name:nil] name:nil];
    if (diag_out) *diag_out = aii;
    return [g subtractionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:aii secondaryTensor:x name:nil]
                           secondaryTensor:[g multiplicationWithPrimaryTensor:tc secondaryTensor:lo name:nil] name:nil];
}

static void build_pf_mpsgraphs(BmFrVsState *st)
{
    const bm_fracture_phasefield_params *p = &st->p_pf;
    const uint32_t nx = p->nx, ny = p->ny, ex = nx - 1u, ey = ny - 1u;
    const size_t nn = (size_t)nx * ny, ne = (size_t)ex * ey;
    const float dx = p->dx, dy = p->dy, area = dx * dy;
    const float ryx = dy / dx, rxy = dx / dy;
    const float nu = p->poisson, mu = p->young_mod / (2.0f * (1.0f + nu));
    const float lam = (p->flags & BM_FRACTURE_PF_FLAG_PLANE_STRESS)
                          ? (p->young_mod * nu) / (1.0f - nu * nu)
                          : (p->young_mod * nu) / ((1.0f + nu) * (1.0f - 2.0f * nu));
    const float c_mass = p->gc / p->l0, c_lap = p->gc * p->l0;

    // Buffers: mg_in0=maskx, mg_in1=masky, mg_in2=wxy_wx_wy(3,ny,nx), mg_in3=u_init(2,ny,nx)
    // mg_s[0]=em6, mg_s[1]=uA(2,ny,nx), mg_s[2]=uB, mg_s[3]=rA, mg_s[4]=rB,
    // mg_s[5]=pA, mg_s[6]=pB, mg_s[7]=diag(2,ny,nx), mg_s[8]=rzA(1), mg_s[9]=rzB(1),
    // mg_s[10]=h(ny,nx), mg_s[11]=dA(ny,nx), mg_s[12]=dB(ny,nx),
    // mg_s[13]=drhs(ny,nx), mg_s[14]=dpA(ny,nx), mg_s[15]=dpB(ny,nx)
    st->mg_in0 = new_frvs_sh((uint64_t)nn * 4ull);
    st->mg_in1 = new_frvs_sh((uint64_t)nn * 4ull);
    st->mg_in2 = new_frvs_sh((uint64_t)nn * 12ull);
    st->mg_in3 = new_frvs_sh((uint64_t)nn * 8ull);
    st->mg_out0 = new_frvs_sh((uint64_t)nn * 16ull);
    st->mg_out1 = new_frvs_sh((uint64_t)nn * 4ull);
    st->mg_out2 = new_frvs_sh((uint64_t)nn * 8ull);
    st->mg_s[0] = new_frvs_sh((uint64_t)ne * 24ull);
    for (int i = 1; i <= 7; i++) st->mg_s[i] = new_frvs_sh((uint64_t)nn * 8ull);
    st->mg_s[8] = new_frvs_sh(64ull);
    st->mg_s[9] = new_frvs_sh(64ull);
    for (int i = 10; i <= 15; i++) st->mg_s[i] = new_frvs_sh((uint64_t)nn * 4ull);
    if (!st->mg_in0 || !st->mg_in1 || !st->mg_in2 || !st->mg_in3 ||
        !st->mg_out0 || !st->mg_out1 || !st->mg_out2) return;
    for (int i = 0; i < 16; i++) if (!st->mg_s[i]) return;

    float *mx = (float *)st->mg_in0.contents, *my = (float *)st->mg_in1.contents;
    float *w3 = (float *)st->mg_in2.contents;
    for (uint32_t iy = 0u; iy < ny; iy++) {
        float wy = (iy == 0u || iy == ny - 1u) ? 0.5f : 1.0f;
        for (uint32_t ix = 0u; ix < nx; ix++) {
            float wx = (ix == 0u || ix == nx - 1u) ? 0.5f : 1.0f;
            size_t nid = (size_t)iy * nx + ix;
            mx[nid] = (st->b_u0[nid] & 1u) ? 0.0f : 1.0f;
            my[nid] = (st->b_u0[nid] & 2u) ? 0.0f : 1.0f;
            w3[nid] = wx * wy;
            w3[nn + nid] = wx;
            w3[2u * nn + nid] = wy;
        }
    }
    float *ui = (float *)st->mg_in3.contents;
    for (size_t i = 0u; i < nn; i++) {
        ui[i] = st->init_io0[2u * i];
        ui[nn + i] = st->init_io0[2u * i + 1u];
    }

    NSArray<NSNumber *> *sh1 = @[@(ny), @(nx)];
    NSArray<NSNumber *> *sh2 = @[@2, @(ny), @(nx)];
    NSArray<NSNumber *> *sh3 = @[@3, @(ny), @(nx)];
    NSArray<NSNumber *> *she6 = @[@6, @(ey), @(ex)];
    NSArray<NSNumber *> *shsc = @[@1];
    MPSGraphTensorData *td_mx = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_in0 shape:sh1 dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_my = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_in1 shape:sh1 dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_w3 = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_in2 shape:sh3 dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_ui = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_in3 shape:sh2 dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_em = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_s[0] shape:she6 dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_uA = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_s[1] shape:sh2 dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_uB = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_s[2] shape:sh2 dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_rA = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_s[3] shape:sh2 dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_rB = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_s[4] shape:sh2 dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_pA = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_s[5] shape:sh2 dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_pB = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_s[6] shape:sh2 dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_dg = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_s[7] shape:sh2 dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_rzA = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_s[8] shape:shsc dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_rzB = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_s[9] shape:shsc dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_h = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_s[10] shape:sh1 dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_dA = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_s[11] shape:sh1 dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_dB = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_s[12] shape:sh1 dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_drhs = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_s[13] shape:sh1 dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_dpA = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_s[14] shape:sh1 dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_dpB = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_s[15] shape:sh1 dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_actA = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_out1 shape:sh1 dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_actB = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_out2 shape:sh1 dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_sout = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_out0 shape:@[@4, @(ny), @(nx)] dataType:MPSDataTypeFloat32];

    // Step 1: init (elem_mat + disp_init -> em6, uA, rA, pA, diag, rzA)
    MPSGraph *g_init = [MPSGraph new];
    MPSGraphTensor *gi_u = [g_init placeholderWithShape:sh2 dataType:MPSDataTypeFloat32 name:@"ui"];
    MPSGraphTensor *gi_mx = [g_init placeholderWithShape:sh1 dataType:MPSDataTypeFloat32 name:@"mx"];
    MPSGraphTensor *gi_my = [g_init placeholderWithShape:sh1 dataType:MPSDataTypeFloat32 name:@"my"];
    MPSGraphTensor *gi_ux = [g_init reshapeTensor:[g_init sliceTensor:gi_u dimension:0 start:0 length:1 name:nil] withShape:sh1 name:nil];
    MPSGraphTensor *gi_uy = [g_init reshapeTensor:[g_init sliceTensor:gi_u dimension:0 start:1 length:1 name:nil] withShape:sh1 name:nil];
    MPSGraphTensor *gi_d0 = [g_init broadcastTensor:[g_init constantWithScalar:0.0f dataType:MPSDataTypeFloat32] toShape:sh1 name:nil];
    MPSGraphTensor *gi_em = mg_pf_elem_build(g_init, gi_ux, gi_uy, gi_d0, nx, ny, dx, dy, lam, mu, p->k_res, NULL, NULL);
    MPSGraphTensor *gi_fy = nil, *gi_dxx = nil, *gi_dyy = nil;
    MPSGraphTensor *gi_fx = mg_pf_q4_ku(g_init, gi_em, gi_ux, gi_uy, nx, ny, ryx, rxy, &gi_fy, &gi_dxx, &gi_dyy);
    MPSGraphTensor *gi_rx = [g_init multiplicationWithPrimaryTensor:[g_init negativeWithTensor:gi_fx name:nil] secondaryTensor:gi_mx name:nil];
    MPSGraphTensor *gi_ry = [g_init multiplicationWithPrimaryTensor:[g_init negativeWithTensor:gi_fy name:nil] secondaryTensor:gi_my name:nil];
    MPSGraphTensor *gi_o1 = [g_init constantWithScalar:1.0f dataType:MPSDataTypeFloat32];
    MPSGraphTensor *gi_z0 = [g_init constantWithScalar:0.0f dataType:MPSDataTypeFloat32];
    MPSGraphTensor *gi_dxv = [g_init selectWithPredicateTensor:[g_init logicalANDWithPrimaryTensor:[g_init greaterThanWithPrimaryTensor:gi_mx secondaryTensor:gi_z0 name:nil] secondaryTensor:[g_init greaterThanWithPrimaryTensor:gi_dxx secondaryTensor:gi_z0 name:nil] name:nil] truePredicateTensor:gi_dxx falsePredicateTensor:gi_o1 name:nil];
    MPSGraphTensor *gi_dyv = [g_init selectWithPredicateTensor:[g_init logicalANDWithPrimaryTensor:[g_init greaterThanWithPrimaryTensor:gi_my secondaryTensor:gi_z0 name:nil] secondaryTensor:[g_init greaterThanWithPrimaryTensor:gi_dyy secondaryTensor:gi_z0 name:nil] name:nil] truePredicateTensor:gi_dyy falsePredicateTensor:gi_o1 name:nil];
    MPSGraphTensor *gi_r = [g_init stackTensors:@[gi_rx, gi_ry] axis:0 name:nil];
    MPSGraphTensor *gi_dg = [g_init stackTensors:@[gi_dxv, gi_dyv] axis:0 name:nil];
    MPSGraphTensor *gi_p = [g_init divisionWithPrimaryTensor:gi_r secondaryTensor:gi_dg name:nil];
    MPSGraphTensor *gi_ucp = [g_init identityWithTensor:gi_u name:nil];
    MPSGraphTensor *gi_rz = [g_init reshapeTensor:[g_init reductionSumWithTensor:[g_init multiplicationWithPrimaryTensor:gi_r secondaryTensor:gi_p name:nil] axes:@[@0, @1, @2] name:nil] withShape:shsc name:nil];

    // Step 2: 1 displacement PCG iter
    MPSGraph *g_it = [MPSGraph new];
    MPSGraphTensor *ti_em = [g_it placeholderWithShape:she6 dataType:MPSDataTypeFloat32 name:@"em"];
    MPSGraphTensor *ti_mx = [g_it placeholderWithShape:sh1 dataType:MPSDataTypeFloat32 name:@"mx"];
    MPSGraphTensor *ti_my = [g_it placeholderWithShape:sh1 dataType:MPSDataTypeFloat32 name:@"my"];
    MPSGraphTensor *ti_u = [g_it placeholderWithShape:sh2 dataType:MPSDataTypeFloat32 name:@"u"];
    MPSGraphTensor *ti_r = [g_it placeholderWithShape:sh2 dataType:MPSDataTypeFloat32 name:@"r"];
    MPSGraphTensor *ti_p = [g_it placeholderWithShape:sh2 dataType:MPSDataTypeFloat32 name:@"p"];
    MPSGraphTensor *ti_dg = [g_it placeholderWithShape:sh2 dataType:MPSDataTypeFloat32 name:@"dg"];
    MPSGraphTensor *ti_rz = [g_it placeholderWithShape:shsc dataType:MPSDataTypeFloat32 name:@"rz"];
    MPSGraphTensor *ti_px = [g_it reshapeTensor:[g_it sliceTensor:ti_p dimension:0 start:0 length:1 name:nil] withShape:sh1 name:nil];
    MPSGraphTensor *ti_py = [g_it reshapeTensor:[g_it sliceTensor:ti_p dimension:0 start:1 length:1 name:nil] withShape:sh1 name:nil];
    MPSGraphTensor *ti_apy = nil;
    MPSGraphTensor *ti_apx = mg_pf_q4_ku(g_it, ti_em, ti_px, ti_py, nx, ny, ryx, rxy, &ti_apy, NULL, NULL);
    ti_apx = [g_it multiplicationWithPrimaryTensor:ti_apx secondaryTensor:ti_mx name:nil];
    ti_apy = [g_it multiplicationWithPrimaryTensor:ti_apy secondaryTensor:ti_my name:nil];
    MPSGraphTensor *ti_ap = [g_it stackTensors:@[ti_apx, ti_apy] axis:0 name:nil];
    MPSGraphTensor *ti_pap = [g_it reshapeTensor:[g_it reductionSumWithTensor:[g_it multiplicationWithPrimaryTensor:ti_p secondaryTensor:ti_ap name:nil] axes:@[@0, @1, @2] name:nil] withShape:shsc name:nil];
    MPSGraphTensor *ti_eps = [g_it constantWithScalar:1e-30f dataType:MPSDataTypeFloat32];
    MPSGraphTensor *ti_z0 = [g_it constantWithScalar:0.0f dataType:MPSDataTypeFloat32];
    MPSGraphTensor *ti_al = [g_it selectWithPredicateTensor:[g_it greaterThanWithPrimaryTensor:ti_pap secondaryTensor:ti_eps name:nil]
                                        truePredicateTensor:[g_it divisionWithPrimaryTensor:ti_rz secondaryTensor:[g_it maximumWithPrimaryTensor:ti_pap secondaryTensor:ti_eps name:nil] name:nil]
                                       falsePredicateTensor:ti_z0 name:nil];
    MPSGraphTensor *ti_un = [g_it additionWithPrimaryTensor:ti_u secondaryTensor:[g_it multiplicationWithPrimaryTensor:ti_al secondaryTensor:ti_p name:nil] name:nil];
    MPSGraphTensor *ti_rn = [g_it subtractionWithPrimaryTensor:ti_r secondaryTensor:[g_it multiplicationWithPrimaryTensor:ti_al secondaryTensor:ti_ap name:nil] name:nil];
    MPSGraphTensor *ti_zn = [g_it divisionWithPrimaryTensor:ti_rn secondaryTensor:ti_dg name:nil];
    MPSGraphTensor *ti_rzn = [g_it reshapeTensor:[g_it reductionSumWithTensor:[g_it multiplicationWithPrimaryTensor:ti_rn secondaryTensor:ti_zn name:nil] axes:@[@0, @1, @2] name:nil] withShape:shsc name:nil];
    MPSGraphTensor *ti_be = [g_it selectWithPredicateTensor:[g_it greaterThanWithPrimaryTensor:ti_rz secondaryTensor:ti_eps name:nil]
                                        truePredicateTensor:[g_it clampWithTensor:[g_it divisionWithPrimaryTensor:ti_rzn secondaryTensor:[g_it maximumWithPrimaryTensor:ti_rz secondaryTensor:ti_eps name:nil] name:nil] minValueTensor:ti_z0 maxValueTensor:[g_it constantWithScalar:100.0f dataType:MPSDataTypeFloat32] name:nil]
                                       falsePredicateTensor:ti_z0 name:nil];
    MPSGraphTensor *ti_pn = [g_it additionWithPrimaryTensor:ti_zn secondaryTensor:[g_it multiplicationWithPrimaryTensor:ti_be secondaryTensor:ti_p name:nil] name:nil];

    // Step 3: mid (psi+ -> h -> d_rhs, init dA=0, dpA=0, actA=0, drz=0)
    MPSGraph *g_mid = [MPSGraph new];
    MPSGraphTensor *gm_u = [g_mid placeholderWithShape:sh2 dataType:MPSDataTypeFloat32 name:@"u"];
    MPSGraphTensor *gm_w3 = [g_mid placeholderWithShape:sh3 dataType:MPSDataTypeFloat32 name:@"w3"];
    MPSGraphTensor *gm_ux = [g_mid reshapeTensor:[g_mid sliceTensor:gm_u dimension:0 start:0 length:1 name:nil] withShape:sh1 name:nil];
    MPSGraphTensor *gm_uy = [g_mid reshapeTensor:[g_mid sliceTensor:gm_u dimension:0 start:1 length:1 name:nil] withShape:sh1 name:nil];
    MPSGraphTensor *gm_d0 = [g_mid broadcastTensor:[g_mid constantWithScalar:0.0f dataType:MPSDataTypeFloat32] toShape:sh1 name:nil];
    MPSGraphTensor *gm_psi = nil;
    (void)mg_pf_elem_build(g_mid, gm_ux, gm_uy, gm_d0, nx, ny, dx, dy, lam, mu, p->k_res, &gm_psi, NULL);
    MPSGraphTensor *gm_o1 = [g_mid broadcastTensor:[g_mid constantWithScalar:1.0f dataType:MPSDataTypeFloat32] toShape:@[@(ey), @(ex)] name:nil];
    MPSGraphTensor *gm_ps = nil, *gm_cn = nil;
    for (int loc = 0; loc < 4; loc++) {
        NSArray<NSNumber *> *lp = @[@((loc >= 2) ? 1 : 0), @((loc & 1) ? 1 : 0)];
        NSArray<NSNumber *> *rp = @[@((loc >= 2) ? 0 : 1), @((loc & 1) ? 0 : 1)];
        MPSGraphTensor *pp = [g_mid padTensor:gm_psi withPaddingMode:MPSGraphPaddingModeZero leftPadding:lp rightPadding:rp constantValue:0.0 name:nil];
        MPSGraphTensor *pc = [g_mid padTensor:gm_o1 withPaddingMode:MPSGraphPaddingModeZero leftPadding:lp rightPadding:rp constantValue:0.0 name:nil];
        gm_ps = gm_ps ? [g_mid additionWithPrimaryTensor:gm_ps secondaryTensor:pp name:nil] : pp;
        gm_cn = gm_cn ? [g_mid additionWithPrimaryTensor:gm_cn secondaryTensor:pc name:nil] : pc;
    }
    MPSGraphTensor *gm_h = [g_mid divisionWithPrimaryTensor:gm_ps secondaryTensor:gm_cn name:nil];
    MPSGraphTensor *gm_wxy = [g_mid reshapeTensor:[g_mid sliceTensor:gm_w3 dimension:0 start:0 length:1 name:nil] withShape:sh1 name:nil];
    MPSGraphTensor *gm_drhs = [g_mid multiplicationWithPrimaryTensor:[g_mid constantWithScalar:(2.0f * area) dataType:MPSDataTypeFloat32]
                                                     secondaryTensor:[g_mid multiplicationWithPrimaryTensor:gm_wxy secondaryTensor:gm_h name:nil] name:nil];
    MPSGraphTensor *gm_zsc = [g_mid constantWithScalar:0.0f shape:shsc dataType:MPSDataTypeFloat32];
    MPSGraphTensor *gm_dp0 = [g_mid constantWithScalar:0.0f shape:sh1 dataType:MPSDataTypeFloat32];
    MPSGraphTensor *gm_act0 = [g_mid constantWithScalar:0.0f shape:sh1 dataType:MPSDataTypeFloat32];

    // Step 4: 1 damage PCG iter (AT2)
    MPSGraph *g_dmg = [MPSGraph new];
    MPSGraphTensor *gd_d = [g_dmg placeholderWithShape:sh1 dataType:MPSDataTypeFloat32 name:@"d"];
    MPSGraphTensor *gd_h = [g_dmg placeholderWithShape:sh1 dataType:MPSDataTypeFloat32 name:@"h"];
    MPSGraphTensor *gd_rhs = [g_dmg placeholderWithShape:sh1 dataType:MPSDataTypeFloat32 name:@"rhs"];
    MPSGraphTensor *gd_p = [g_dmg placeholderWithShape:sh1 dataType:MPSDataTypeFloat32 name:@"dp"];
    MPSGraphTensor *gd_actp = [g_dmg placeholderWithShape:sh1 dataType:MPSDataTypeFloat32 name:@"actp"];
    MPSGraphTensor *gd_w3 = [g_dmg placeholderWithShape:sh3 dataType:MPSDataTypeFloat32 name:@"w3"];
    MPSGraphTensor *gd_rzprev = [g_dmg placeholderWithShape:shsc dataType:MPSDataTypeFloat32 name:@"rzp"];
    MPSGraphTensor *gd_wxy = [g_dmg reshapeTensor:[g_dmg sliceTensor:gd_w3 dimension:0 start:0 length:1 name:nil] withShape:sh1 name:nil];
    MPSGraphTensor *gd_wx = [g_dmg reshapeTensor:[g_dmg sliceTensor:gd_w3 dimension:0 start:1 length:1 name:nil] withShape:sh1 name:nil];
    MPSGraphTensor *gd_wy = [g_dmg reshapeTensor:[g_dmg sliceTensor:gd_w3 dimension:0 start:2 length:1 name:nil] withShape:sh1 name:nil];
    MPSGraphTensor *gd_diag = nil;
    MPSGraphTensor *gd_ad = mg_pf_dmg_ap(g_dmg, gd_d, gd_h, gd_wxy, gd_wx, gd_wy, nx, ny, area, ryx, rxy, c_mass, c_lap, &gd_diag);
    MPSGraphTensor *gd_r_raw = [g_dmg subtractionWithPrimaryTensor:gd_rhs secondaryTensor:gd_ad name:nil];
    MPSGraphTensor *gd_z0 = [g_dmg constantWithScalar:0.0f dataType:MPSDataTypeFloat32];
    MPSGraphTensor *gd_o1 = [g_dmg constantWithScalar:1.0f dataType:MPSDataTypeFloat32];
    MPSGraphTensor *gd_t2 = [g_dmg constantWithScalar:2.0f dataType:MPSDataTypeFloat32];
    MPSGraphTensor *gd_a1 = [g_dmg logicalANDWithPrimaryTensor:[g_dmg lessThanOrEqualToWithPrimaryTensor:gd_d secondaryTensor:[g_dmg constantWithScalar:1e-7f dataType:MPSDataTypeFloat32] name:nil]
                                               secondaryTensor:[g_dmg lessThanOrEqualToWithPrimaryTensor:gd_r_raw secondaryTensor:gd_z0 name:nil] name:nil];
    MPSGraphTensor *gd_a2 = [g_dmg logicalANDWithPrimaryTensor:[g_dmg greaterThanOrEqualToWithPrimaryTensor:gd_d secondaryTensor:[g_dmg constantWithScalar:(1.0f - 1e-7f) dataType:MPSDataTypeFloat32] name:nil]
                                               secondaryTensor:[g_dmg greaterThanOrEqualToWithPrimaryTensor:gd_r_raw secondaryTensor:gd_z0 name:nil] name:nil];
    MPSGraphTensor *gd_act = [g_dmg logicalORWithPrimaryTensor:gd_a1 secondaryTensor:gd_a2 name:nil];
    MPSGraphTensor *gd_act_f = [g_dmg selectWithPredicateTensor:gd_a1 truePredicateTensor:gd_o1
                                           falsePredicateTensor:[g_dmg selectWithPredicateTensor:gd_a2 truePredicateTensor:gd_t2 falsePredicateTensor:gd_z0 name:nil] name:nil];
    MPSGraphTensor *gd_chg = [g_dmg reshapeTensor:[g_dmg reductionSumWithTensor:[g_dmg selectWithPredicateTensor:[g_dmg notEqualWithPrimaryTensor:gd_act_f secondaryTensor:gd_actp name:nil] truePredicateTensor:gd_o1 falsePredicateTensor:gd_z0 name:nil] axes:@[@0, @1] name:nil] withShape:shsc name:nil];
    MPSGraphTensor *gd_r = [g_dmg selectWithPredicateTensor:gd_act truePredicateTensor:gd_z0 falsePredicateTensor:gd_r_raw name:nil];
    MPSGraphTensor *gd_z = [g_dmg divisionWithPrimaryTensor:gd_r secondaryTensor:gd_diag name:nil];
    MPSGraphTensor *gd_rz = [g_dmg reshapeTensor:[g_dmg reductionSumWithTensor:[g_dmg multiplicationWithPrimaryTensor:gd_r secondaryTensor:gd_z name:nil] axes:@[@0, @1] name:nil] withShape:shsc name:nil];
    MPSGraphTensor *gd_eps = [g_dmg constantWithScalar:1e-30f dataType:MPSDataTypeFloat32];
    MPSGraphTensor *gd_be_ok = [g_dmg logicalANDWithPrimaryTensor:[g_dmg greaterThanWithPrimaryTensor:gd_rzprev secondaryTensor:gd_eps name:nil]
                                                  secondaryTensor:[g_dmg lessThanWithPrimaryTensor:gd_chg secondaryTensor:[g_dmg constantWithScalar:0.5f dataType:MPSDataTypeFloat32] name:nil] name:nil];
    MPSGraphTensor *gd_be = [g_dmg selectWithPredicateTensor:gd_be_ok
                                         truePredicateTensor:[g_dmg clampWithTensor:[g_dmg divisionWithPrimaryTensor:gd_rz secondaryTensor:[g_dmg maximumWithPrimaryTensor:gd_rzprev secondaryTensor:gd_eps name:nil] name:nil] minValueTensor:gd_z0 maxValueTensor:[g_dmg constantWithScalar:100.0f dataType:MPSDataTypeFloat32] name:nil]
                                        falsePredicateTensor:gd_z0 name:nil];
    MPSGraphTensor *gd_pn = [g_dmg selectWithPredicateTensor:gd_act truePredicateTensor:gd_z0 falsePredicateTensor:[g_dmg additionWithPrimaryTensor:gd_z secondaryTensor:[g_dmg multiplicationWithPrimaryTensor:gd_be secondaryTensor:gd_p name:nil] name:nil] name:nil];
    MPSGraphTensor *gd_ap = mg_pf_dmg_ap(g_dmg, gd_pn, gd_h, gd_wxy, gd_wx, gd_wy, nx, ny, area, ryx, rxy, c_mass, c_lap, NULL);
    MPSGraphTensor *gd_pap = [g_dmg reshapeTensor:[g_dmg reductionSumWithTensor:[g_dmg multiplicationWithPrimaryTensor:gd_pn secondaryTensor:gd_ap name:nil] axes:@[@0, @1] name:nil] withShape:shsc name:nil];
    MPSGraphTensor *gd_rp = [g_dmg reshapeTensor:[g_dmg reductionSumWithTensor:[g_dmg multiplicationWithPrimaryTensor:gd_r secondaryTensor:gd_pn name:nil] axes:@[@0, @1] name:nil] withShape:shsc name:nil];
    MPSGraphTensor *gd_ok = [g_dmg logicalANDWithPrimaryTensor:[g_dmg greaterThanWithPrimaryTensor:gd_pap secondaryTensor:gd_eps name:nil]
                                               secondaryTensor:[g_dmg greaterThanWithPrimaryTensor:gd_rp secondaryTensor:gd_z0 name:nil] name:nil];
    MPSGraphTensor *gd_al = [g_dmg selectWithPredicateTensor:gd_ok
                                         truePredicateTensor:[g_dmg divisionWithPrimaryTensor:gd_rp secondaryTensor:[g_dmg maximumWithPrimaryTensor:gd_pap secondaryTensor:gd_eps name:nil] name:nil]
                                        falsePredicateTensor:gd_z0 name:nil];
    MPSGraphTensor *gd_draw = [g_dmg additionWithPrimaryTensor:gd_d secondaryTensor:[g_dmg multiplicationWithPrimaryTensor:gd_al secondaryTensor:gd_pn name:nil] name:nil];
    MPSGraphTensor *gd_dn = [g_dmg clampWithTensor:gd_draw minValueTensor:gd_z0 maxValueTensor:gd_o1 name:nil];
    MPSGraphTensor *gd_clp = [g_dmg reshapeTensor:[g_dmg reductionSumWithTensor:[g_dmg selectWithPredicateTensor:[g_dmg logicalORWithPrimaryTensor:[g_dmg lessThanWithPrimaryTensor:gd_draw secondaryTensor:gd_z0 name:nil] secondaryTensor:[g_dmg greaterThanWithPrimaryTensor:gd_draw secondaryTensor:gd_o1 name:nil] name:nil] truePredicateTensor:gd_o1 falsePredicateTensor:gd_z0 name:nil] axes:@[@0, @1] name:nil] withShape:shsc name:nil];
    MPSGraphTensor *gd_rz_out = [g_dmg selectWithPredicateTensor:[g_dmg greaterThanWithPrimaryTensor:gd_clp secondaryTensor:gd_z0 name:nil] truePredicateTensor:gd_z0 falsePredicateTensor:gd_rz name:nil];

    // Step 5: finalize stress_out [4, ny, nx]
    MPSGraph *g_fin = [MPSGraph new];
    MPSGraphTensor *gf_u = [g_fin placeholderWithShape:sh2 dataType:MPSDataTypeFloat32 name:@"u"];
    MPSGraphTensor *gf_d = [g_fin placeholderWithShape:sh1 dataType:MPSDataTypeFloat32 name:@"d"];
    MPSGraphTensor *gf_ux = [g_fin reshapeTensor:[g_fin sliceTensor:gf_u dimension:0 start:0 length:1 name:nil] withShape:sh1 name:nil];
    MPSGraphTensor *gf_uy = [g_fin reshapeTensor:[g_fin sliceTensor:gf_u dimension:0 start:1 length:1 name:nil] withShape:sh1 name:nil];
    MPSGraphTensor *gf_s4 = nil;
    (void)mg_pf_elem_build(g_fin, gf_ux, gf_uy, gf_d, nx, ny, dx, dy, lam, mu, p->k_res, NULL, &gf_s4);
    MPSGraphTensor *gf_o1 = [g_fin broadcastTensor:[g_fin constantWithScalar:1.0f dataType:MPSDataTypeFloat32] toShape:@[@1, @(ey), @(ex)] name:nil];
    MPSGraphTensor *gf_ss = nil, *gf_cn = nil;
    for (int loc = 0; loc < 4; loc++) {
        NSArray<NSNumber *> *lp = @[@0, @((loc >= 2) ? 1 : 0), @((loc & 1) ? 1 : 0)];
        NSArray<NSNumber *> *rp = @[@0, @((loc >= 2) ? 0 : 1), @((loc & 1) ? 0 : 1)];
        MPSGraphTensor *sp = [g_fin padTensor:gf_s4 withPaddingMode:MPSGraphPaddingModeZero leftPadding:lp rightPadding:rp constantValue:0.0 name:nil];
        MPSGraphTensor *sc = [g_fin padTensor:gf_o1 withPaddingMode:MPSGraphPaddingModeZero leftPadding:lp rightPadding:rp constantValue:0.0 name:nil];
        gf_ss = gf_ss ? [g_fin additionWithPrimaryTensor:gf_ss secondaryTensor:sp name:nil] : sp;
        gf_cn = gf_cn ? [g_fin additionWithPrimaryTensor:gf_cn secondaryTensor:sc name:nil] : sc;
    }
    MPSGraphTensor *gf_out = [g_fin divisionWithPrimaryTensor:gf_ss secondaryTensor:gf_cn name:nil];

    NSDictionary *f_init = @{gi_u : td_ui, gi_mx : td_mx, gi_my : td_my};
    NSDictionary *r_init = @{gi_em : td_em, gi_ucp : td_uA, gi_r : td_rA, gi_p : td_pA, gi_dg : td_dg, gi_rz : td_rzA};
    NSDictionary *f_itA = @{ti_em : td_em, ti_mx : td_mx, ti_my : td_my, ti_u : td_uA, ti_r : td_rA, ti_p : td_pA, ti_dg : td_dg, ti_rz : td_rzA};
    NSDictionary *r_itA = @{ti_un : td_uB, ti_rn : td_rB, ti_pn : td_pB, ti_rzn : td_rzB};
    NSDictionary *f_itB = @{ti_em : td_em, ti_mx : td_mx, ti_my : td_my, ti_u : td_uB, ti_r : td_rB, ti_p : td_pB, ti_dg : td_dg, ti_rz : td_rzB};
    NSDictionary *r_itB = @{ti_un : td_uA, ti_rn : td_rA, ti_pn : td_pA, ti_rzn : td_rzA};
    MPSGraphTensorData *td_uf = (p->disp_iters & 1u) ? td_uB : td_uA;
    NSDictionary *f_mid = @{gm_u : td_uf, gm_w3 : td_w3};
    NSDictionary *r_mid = @{gm_h : td_h, gm_drhs : td_drhs, gm_d0 : td_dA, gm_dp0 : td_dpA, gm_act0 : td_actA, gm_zsc : td_rzA};
    NSDictionary *f_dA = @{gd_d : td_dA, gd_h : td_h, gd_rhs : td_drhs, gd_p : td_dpA, gd_actp : td_actA, gd_w3 : td_w3, gd_rzprev : td_rzA};
    NSDictionary *r_dA = @{gd_dn : td_dB, gd_pn : td_dpB, gd_act_f : td_actB, gd_rz_out : td_rzB};
    NSDictionary *f_dB = @{gd_d : td_dB, gd_h : td_h, gd_rhs : td_drhs, gd_p : td_dpB, gd_actp : td_actB, gd_w3 : td_w3, gd_rzprev : td_rzB};
    NSDictionary *r_dB = @{gd_dn : td_dA, gd_pn : td_dpA, gd_act_f : td_actA, gd_rz_out : td_rzA};
    MPSGraphTensorData *td_df = (p->dmg_iters & 1u) ? td_dB : td_dA;
    NSDictionary *f_fin = @{gf_u : td_uf, gf_d : td_df};
    NSDictionary *r_fin = @{gf_out : td_sout};

    const MPSGraphOptimization opts[4] = {
        MPSGraphOptimizationLevel1, MPSGraphOptimizationLevel0,
        MPSGraphOptimizationLevel1, MPSGraphOptimizationLevel0};
    const int use_ex[4] = {1, 1, 0, 0};
    for (int sl = 0; sl < 4; sl++) {
        st->mg_init[sl] = frvs_compile_step(g_init, f_init, r_init, opts[sl], use_ex[sl]);
        st->mg_itA[sl] = frvs_compile_step(g_it, f_itA, r_itA, opts[sl], use_ex[sl]);
        st->mg_itB[sl] = frvs_clone_step(st->mg_itA[sl], f_itB, r_itB);
        st->mg_mid[sl] = frvs_compile_step(g_mid, f_mid, r_mid, opts[sl], use_ex[sl]);
        st->mg_dA[sl] = frvs_compile_step(g_dmg, f_dA, r_dA, opts[sl], use_ex[sl]);
        st->mg_dB[sl] = frvs_clone_step(st->mg_dA[sl], f_dB, r_dB);
        st->mg_fin[sl] = frvs_compile_step(g_fin, f_fin, r_fin, opts[sl], use_ex[sl]);
        st->mg_ok[sl] = (st->mg_init[sl] && st->mg_itA[sl] && st->mg_itB[sl] &&
                         st->mg_mid[sl] && st->mg_dA[sl] && st->mg_dB[sl] &&
                         st->mg_fin[sl]) ? 1 : 0;
    }
}

static bm_status run_pf_mpsg(BmFrVsState *st, int sl, int use_ev)
{
    if (!st->mg_ok[sl]) return BM_ERR_UNSUPPORTED;
    @autoreleasepool {
        MPSCommandBuffer *mcb = [MPSCommandBuffer commandBufferFromCommandQueue:g_frvs_q];
        if (mcb == nil) return BM_ERR_METAL;
        if (frvs_encode_step(mcb, st->mg_init[sl]) != BM_OK) return BM_ERR_METAL;
        for (uint32_t it = 0u; it < st->p_pf.disp_iters; it++) {
            if (frvs_encode_step(mcb, (it & 1u) ? st->mg_itB[sl] : st->mg_itA[sl]) != BM_OK)
                return BM_ERR_METAL;
        }
        if (frvs_encode_step(mcb, st->mg_mid[sl]) != BM_OK) return BM_ERR_METAL;
        for (uint32_t it = 0u; it < st->p_pf.dmg_iters; it++) {
            if (frvs_encode_step(mcb, (it & 1u) ? st->mg_dB[sl] : st->mg_dA[sl]) != BM_OK)
                return BM_ERR_METAL;
        }
        if (frvs_encode_step(mcb, st->mg_fin[sl]) != BM_OK) return BM_ERR_METAL;
        return wait_cb_frvs(mcb, use_ev);
    }
}

// ---------------------------------------------------------------------------
// Pillar 2 Apple Baselines: 3D OSB Peridynamics (vForce/GCD + MPSGraph)
// ---------------------------------------------------------------------------

static bm_status run_pd_cpu_base(BmFrVsState *st, int use_vforce)
{
    const bm_fracture_peridyn_params *p = &st->p_pd;
    const uint32_t N = p->n_particles, K = st->pd_avg_bonds;
    const float *xr = st->b_f0, *u = st->b_f1;
    const uint32_t *rptr = st->b_u0, *cidx = st->b_u1;
    uint32_t *alive = st->b_u2;
    float *fout = st->b_out0, *dout = st->b_out1;
    float *m_arr = st->w0, *th_arr = st->w1;
    const float nu = p->poisson;
    const float mu_mod = p->young_mod / (2.0f * (1.0f + nu));
    const float k_mod = p->young_mod / (3.0f * (1.0f - 2.0f * nu));
    const float s0 = p->s0;
    const int can_brk = (s0 > 0.0f && (p->flags & BM_FRACTURE_PD_FLAG_NO_BREAK) == 0u);
    dispatch_queue_t q = dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);

    // Pass 1: m_i, theta_i, bond break, damage_i
    dispatch_apply(FRVS_PARTS, q, ^(size_t tid) {
        uint32_t i0 = (uint32_t)(((uint64_t)tid * N) / FRVS_PARTS);
        uint32_t i1 = (uint32_t)(((uint64_t)(tid + 1u) * N) / FRVS_PARTS);
        float *s_xi = st->w2 + tid * (size_t)K * 4u;
        float *s_et = s_xi + K;
        float *s_vj = s_et + K;
        int n_vf = (int)K;
        for (uint32_t i = i0; i < i1; i++) {
            float xi = xr[4u * i], yi = xr[4u * i + 1u], zi = xr[4u * i + 2u];
            float uxi = u[4u * i], uyi = u[4u * i + 1u], uzi = u[4u * i + 2u];
            uint32_t rs = rptr[i], re = rptr[i + 1u];
            double mi = 0.0, esum = 0.0, va = 0.0, vt = 0.0;
            if (use_vforce && (re - rs) == K) {
                for (uint32_t b = 0u; b < K; b++) {
                    uint32_t k = rs + b, j = cidx[k];
                    float rx = xr[4u * j] - xi, ry = xr[4u * j + 1u] - yi, rz = xr[4u * j + 2u] - zi;
                    float yx = rx + (u[4u * j] - uxi), yy = ry + (u[4u * j + 1u] - uyi), yz = rz + (u[4u * j + 2u] - uzi);
                    s_xi[b] = rx * rx + ry * ry + rz * rz;
                    s_et[b] = yx * yx + yy * yy + yz * yz;
                    s_vj[b] = xr[4u * j + 3u];
                }
                vvsqrtf(s_xi, s_xi, &n_vf);
                vvsqrtf(s_et, s_et, &n_vf);
                for (uint32_t b = 0u; b < K; b++) {
                    uint32_t k = rs + b;
                    float vj = s_vj[b];
                    vt += (double)vj;
                    if (alive[k] == 0u) continue;
                    float xlen = s_xi[b], ylen = s_et[b];
                    if (xlen < FLT_MIN) continue;
                    float e = ylen - xlen;
                    if (can_brk && (e / xlen) > s0) { alive[k] = 0u; continue; }
                    va += (double)vj;
                    mi += (double)(xlen * xlen) * (double)vj;
                    esum += (double)(xlen * e) * (double)vj;
                }
            } else {
                for (uint32_t k = rs; k < re; k++) {
                    uint32_t j = cidx[k];
                    float vj = xr[4u * j + 3u];
                    vt += (double)vj;
                    if (alive[k] == 0u) continue;
                    float rx = xr[4u * j] - xi, ry = xr[4u * j + 1u] - yi, rz = xr[4u * j + 2u] - zi;
                    float xlen = sqrtf(rx * rx + ry * ry + rz * rz);
                    if (xlen < FLT_MIN) continue;
                    float yx = rx + (u[4u * j] - uxi), yy = ry + (u[4u * j + 1u] - uyi), yz = rz + (u[4u * j + 2u] - uzi);
                    float ylen = sqrtf(yx * yx + yy * yy + yz * yz);
                    float e = ylen - xlen;
                    if (can_brk && (e / xlen) > s0) { alive[k] = 0u; continue; }
                    va += (double)vj;
                    mi += (double)(xlen * xlen) * (double)vj;
                    esum += (double)(xlen * e) * (double)vj;
                }
            }
            m_arr[i] = (float)mi;
            th_arr[i] = (mi > 1e-30) ? (float)((3.0 * esum) / mi) : 0.0f;
            dout[i] = (vt > 0.0) ? (float)(1.0 - va / vt) : 0.0f;
        }
    });

    // Pass 2: OSB force density + strain energy
    dispatch_apply(FRVS_PARTS, q, ^(size_t tid) {
        uint32_t i0 = (uint32_t)(((uint64_t)tid * N) / FRVS_PARTS);
        uint32_t i1 = (uint32_t)(((uint64_t)(tid + 1u) * N) / FRVS_PARTS);
        float *s_xi = st->w2 + tid * (size_t)K * 4u;
        float *s_et = s_xi + K;
        float *s_yx = s_et + K;
        int n_vf = (int)K;
        for (uint32_t i = i0; i < i1; i++) {
            float xi = xr[4u * i], yi = xr[4u * i + 1u], zi = xr[4u * i + 2u];
            float uxi = u[4u * i], uyi = u[4u * i + 1u], uzi = u[4u * i + 2u];
            float mi = m_arr[i], thi = th_arr[i];
            uint32_t rs = rptr[i], re = rptr[i + 1u];
            double fx = 0.0, fy = 0.0, fz = 0.0, w_dev = 0.0;
            if (use_vforce && (re - rs) == K) {
                for (uint32_t b = 0u; b < K; b++) {
                    uint32_t k = rs + b, j = cidx[k];
                    float rx = xr[4u * j] - xi, ry = xr[4u * j + 1u] - yi, rz = xr[4u * j + 2u] - zi;
                    float yx = rx + (u[4u * j] - uxi), yy = ry + (u[4u * j + 1u] - uyi), yz = rz + (u[4u * j + 2u] - uzi);
                    s_xi[b] = rx * rx + ry * ry + rz * rz;
                    s_et[b] = yx * yx + yy * yy + yz * yz;
                    s_yx[b] = yx;
                }
                vvsqrtf(s_xi, s_xi, &n_vf);
                vvsqrtf(s_et, s_et, &n_vf);
                for (uint32_t b = 0u; b < K; b++) {
                    uint32_t k = rs + b;
                    if (alive[k] == 0u) continue;
                    uint32_t j = cidx[k];
                    float xlen = s_xi[b], ylen = s_et[b];
                    if (xlen < FLT_MIN || ylen < FLT_MIN) continue;
                    float e = ylen - xlen, mj = m_arr[j], thj = th_arr[j];
                    float edi = e - (thi * xlen) / 3.0f, edj = e - (thj * xlen) / 3.0f;
                    float ti = (mi > FLT_MIN) ? ((3.0f * k_mod * thi * xlen + 15.0f * mu_mod * edi) / mi) : 0.0f;
                    float tj = (mj > FLT_MIN) ? ((3.0f * k_mod * thj * xlen + 15.0f * mu_mod * edj) / mj) : 0.0f;
                    float sc = ((ti + tj) * xr[4u * j + 3u]) / ylen;
                    float yx = s_yx[b];
                    float yy = (xr[4u * j + 1u] - yi) + (u[4u * j + 1u] - uyi);
                    float yz = (xr[4u * j + 2u] - zi) + (u[4u * j + 2u] - uzi);
                    fx += (double)(sc * yx); fy += (double)(sc * yy); fz += (double)(sc * yz);
                    w_dev += (double)(edi * edi) * (double)xr[4u * j + 3u];
                }
            } else {
                for (uint32_t k = rs; k < re; k++) {
                    if (alive[k] == 0u) continue;
                    uint32_t j = cidx[k];
                    float rx = xr[4u * j] - xi, ry = xr[4u * j + 1u] - yi, rz = xr[4u * j + 2u] - zi;
                    float xlen = sqrtf(rx * rx + ry * ry + rz * rz);
                    float yx = rx + (u[4u * j] - uxi), yy = ry + (u[4u * j + 1u] - uyi), yz = rz + (u[4u * j + 2u] - uzi);
                    float ylen = sqrtf(yx * yx + yy * yy + yz * yz);
                    if (xlen < FLT_MIN || ylen < FLT_MIN) continue;
                    float e = ylen - xlen, mj = m_arr[j], thj = th_arr[j];
                    float edi = e - (thi * xlen) / 3.0f, edj = e - (thj * xlen) / 3.0f;
                    float ti = (mi > FLT_MIN) ? ((3.0f * k_mod * thi * xlen + 15.0f * mu_mod * edi) / mi) : 0.0f;
                    float tj = (mj > FLT_MIN) ? ((3.0f * k_mod * thj * xlen + 15.0f * mu_mod * edj) / mj) : 0.0f;
                    float sc = ((ti + tj) * xr[4u * j + 3u]) / ylen;
                    fx += (double)(sc * yx); fy += (double)(sc * yy); fz += (double)(sc * yz);
                    w_dev += (double)(edi * edi) * (double)xr[4u * j + 3u];
                }
            }
            float wi = 0.5f * k_mod * thi * thi +
                       (mi > FLT_MIN ? (0.5f * (15.0f * mu_mod) * (float)(w_dev / (double)mi)) : 0.0f);
            fout[4u * i] = (float)fx; fout[4u * i + 1u] = (float)fy;
            fout[4u * i + 2u] = (float)fz; fout[4u * i + 3u] = wi;
        }
    });
    return BM_OK;
}

static void build_pd_mpsgraphs(BmFrVsState *st)
{
    const uint32_t N = st->p_pd.n_particles, K = st->pd_avg_bonds;
    const float nu = st->p_pd.poisson;
    const float mu_mod = st->p_pd.young_mod / (2.0f * (1.0f + nu));
    const float k_mod = st->p_pd.young_mod / (3.0f * (1.0f - 2.0f * nu));
    const float s0 = st->p_pd.s0;

    st->mg_in0 = new_frvs_sh((uint64_t)N * 16ull);
    st->mg_in1 = new_frvs_sh((uint64_t)N * 16ull);
    st->mg_in2 = new_frvs_sh((uint64_t)N * K * 4ull);
    st->mg_out0 = new_frvs_sh((uint64_t)N * 16ull);
    st->mg_out1 = new_frvs_sh((uint64_t)N * 4ull);
    if (!st->mg_in0 || !st->mg_in1 || !st->mg_in2 || !st->mg_out0 || !st->mg_out1) return;
    memcpy(st->mg_in0.contents, st->b_f0, (size_t)N * 16u);
    memcpy(st->mg_in1.contents, st->b_f1, (size_t)N * 16u);
    memcpy(st->mg_in2.contents, st->b_u1, (size_t)N * K * 4u);

    NSArray<NSNumber *> *shN4 = @[@(N), @4];
    NSArray<NSNumber *> *shNK = @[@(N), @(K)];
    NSArray<NSNumber *> *shN = @[@(N)];
    MPSGraph *g = [MPSGraph new];
    MPSGraphTensor *xr = [g placeholderWithShape:shN4 dataType:MPSDataTypeFloat32 name:@"xr"];
    MPSGraphTensor *u = [g placeholderWithShape:shN4 dataType:MPSDataTypeFloat32 name:@"u"];
    MPSGraphTensor *ci = [g placeholderWithShape:shNK dataType:MPSDataTypeInt32 name:@"ci"];

    MPSGraphTensor *ci_f = [g reshapeTensor:ci withShape:@[@((uint64_t)N * K)] name:nil];
    MPSGraphTensor *xj = [g reshapeTensor:[g gatherWithUpdatesTensor:xr indicesTensor:ci_f axis:0 batchDimensions:0 name:nil] withShape:@[@(N), @(K), @4] name:nil];
    MPSGraphTensor *uj = [g reshapeTensor:[g gatherWithUpdatesTensor:u indicesTensor:ci_f axis:0 batchDimensions:0 name:nil] withShape:@[@(N), @(K), @4] name:nil];
    MPSGraphTensor *xi = [g reshapeTensor:xr withShape:@[@(N), @1, @4] name:nil];
    MPSGraphTensor *ui = [g reshapeTensor:u withShape:@[@(N), @1, @4] name:nil];

    MPSGraphTensor *rx = [g subtractionWithPrimaryTensor:[g sliceTensor:xj dimension:2 start:0 length:3 name:nil]
                                         secondaryTensor:[g sliceTensor:xi dimension:2 start:0 length:3 name:nil] name:nil];
    MPSGraphTensor *du = [g subtractionWithPrimaryTensor:[g sliceTensor:uj dimension:2 start:0 length:3 name:nil]
                                         secondaryTensor:[g sliceTensor:ui dimension:2 start:0 length:3 name:nil] name:nil];
    MPSGraphTensor *yv = [g additionWithPrimaryTensor:rx secondaryTensor:du name:nil];
    MPSGraphTensor *vj = [g reshapeTensor:[g sliceTensor:xj dimension:2 start:3 length:1 name:nil] withShape:shNK name:nil];

    MPSGraphTensor *xlen = [g squareRootWithTensor:[g reshapeTensor:[g reductionSumWithTensor:[g squareWithTensor:rx name:nil] axis:2 name:nil] withShape:shNK name:nil] name:nil];
    MPSGraphTensor *ylen = [g squareRootWithTensor:[g reshapeTensor:[g reductionSumWithTensor:[g squareWithTensor:yv name:nil] axis:2 name:nil] withShape:shNK name:nil] name:nil];
    MPSGraphTensor *e = [g subtractionWithPrimaryTensor:ylen secondaryTensor:xlen name:nil];
    MPSGraphTensor *o1 = [g constantWithScalar:1.0f dataType:MPSDataTypeFloat32];
    MPSGraphTensor *z0 = [g constantWithScalar:0.0f dataType:MPSDataTypeFloat32];
    MPSGraphTensor *al = (s0 > 0.0f)
                             ? [g selectWithPredicateTensor:[g greaterThanWithPrimaryTensor:[g divisionWithPrimaryTensor:e secondaryTensor:xlen name:nil]
                                                                            secondaryTensor:[g constantWithScalar:s0 dataType:MPSDataTypeFloat32] name:nil]
                                        truePredicateTensor:z0 falsePredicateTensor:o1 name:nil]
                             : o1;
    MPSGraphTensor *vja = [g multiplicationWithPrimaryTensor:vj secondaryTensor:al name:nil];
    MPSGraphTensor *vt = [g reshapeTensor:[g reductionSumWithTensor:vj axis:1 name:nil] withShape:shN name:nil];
    MPSGraphTensor *va = [g reshapeTensor:[g reductionSumWithTensor:vja axis:1 name:nil] withShape:shN name:nil];
    MPSGraphTensor *dmg = [g subtractionWithPrimaryTensor:o1 secondaryTensor:[g divisionWithPrimaryTensor:va secondaryTensor:vt name:nil] name:nil];

    MPSGraphTensor *mi = [g reshapeTensor:[g reductionSumWithTensor:[g multiplicationWithPrimaryTensor:[g squareWithTensor:xlen name:nil] secondaryTensor:vja name:nil] axis:1 name:nil] withShape:shN name:nil];
    MPSGraphTensor *esum = [g reshapeTensor:[g reductionSumWithTensor:[g multiplicationWithPrimaryTensor:[g multiplicationWithPrimaryTensor:xlen secondaryTensor:e name:nil] secondaryTensor:vja name:nil] axis:1 name:nil] withShape:shN name:nil];
    MPSGraphTensor *eps_m = [g constantWithScalar:1e-30f dataType:MPSDataTypeFloat32];
    MPSGraphTensor *mi_s = [g maximumWithPrimaryTensor:mi secondaryTensor:eps_m name:nil];
    MPSGraphTensor *thi = [g selectWithPredicateTensor:[g greaterThanWithPrimaryTensor:mi secondaryTensor:eps_m name:nil]
                                   truePredicateTensor:[g divisionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:[g constantWithScalar:3.0f dataType:MPSDataTypeFloat32] secondaryTensor:esum name:nil] secondaryTensor:mi_s name:nil]
                                  falsePredicateTensor:z0 name:nil];

    MPSGraphTensor *mj = [g reshapeTensor:[g gatherWithUpdatesTensor:mi indicesTensor:ci_f axis:0 batchDimensions:0 name:nil] withShape:shNK name:nil];
    MPSGraphTensor *thj = [g reshapeTensor:[g gatherWithUpdatesTensor:thi indicesTensor:ci_f axis:0 batchDimensions:0 name:nil] withShape:shNK name:nil];
    MPSGraphTensor *mi2 = [g reshapeTensor:mi withShape:@[@(N), @1] name:nil];
    MPSGraphTensor *thi2 = [g reshapeTensor:thi withShape:@[@(N), @1] name:nil];
    MPSGraphTensor *c13 = [g constantWithScalar:(1.0f / 3.0f) dataType:MPSDataTypeFloat32];
    MPSGraphTensor *edi = [g subtractionWithPrimaryTensor:e secondaryTensor:[g multiplicationWithPrimaryTensor:c13 secondaryTensor:[g multiplicationWithPrimaryTensor:thi2 secondaryTensor:xlen name:nil] name:nil] name:nil];
    MPSGraphTensor *edj = [g subtractionWithPrimaryTensor:e secondaryTensor:[g multiplicationWithPrimaryTensor:c13 secondaryTensor:[g multiplicationWithPrimaryTensor:thj secondaryTensor:xlen name:nil] name:nil] name:nil];
    MPSGraphTensor *c3k = [g constantWithScalar:(3.0f * k_mod) dataType:MPSDataTypeFloat32];
    MPSGraphTensor *c15m = [g constantWithScalar:(15.0f * mu_mod) dataType:MPSDataTypeFloat32];
    MPSGraphTensor *ti = [g divisionWithPrimaryTensor:[g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:c3k secondaryTensor:[g multiplicationWithPrimaryTensor:thi2 secondaryTensor:xlen name:nil] name:nil] secondaryTensor:[g multiplicationWithPrimaryTensor:c15m secondaryTensor:edi name:nil] name:nil] secondaryTensor:[g maximumWithPrimaryTensor:mi2 secondaryTensor:eps_m name:nil] name:nil];
    MPSGraphTensor *tj = [g divisionWithPrimaryTensor:[g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:c3k secondaryTensor:[g multiplicationWithPrimaryTensor:thj secondaryTensor:xlen name:nil] name:nil] secondaryTensor:[g multiplicationWithPrimaryTensor:c15m secondaryTensor:edj name:nil] name:nil] secondaryTensor:[g maximumWithPrimaryTensor:mj secondaryTensor:eps_m name:nil] name:nil];
    MPSGraphTensor *sc = [g divisionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:[g additionWithPrimaryTensor:ti secondaryTensor:tj name:nil] secondaryTensor:vja name:nil] secondaryTensor:[g maximumWithPrimaryTensor:ylen secondaryTensor:eps_m name:nil] name:nil];
    MPSGraphTensor *f3 = [g reshapeTensor:[g reductionSumWithTensor:[g multiplicationWithPrimaryTensor:[g reshapeTensor:sc withShape:@[@(N), @(K), @1] name:nil] secondaryTensor:yv name:nil] axis:1 name:nil] withShape:@[@(N), @3] name:nil];
    MPSGraphTensor *wdev = [g reshapeTensor:[g reductionSumWithTensor:[g multiplicationWithPrimaryTensor:[g squareWithTensor:edi name:nil] secondaryTensor:vja name:nil] axis:1 name:nil] withShape:shN name:nil];
    MPSGraphTensor *wi = [g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:[g constantWithScalar:(0.5f * k_mod) dataType:MPSDataTypeFloat32] secondaryTensor:[g squareWithTensor:thi name:nil] name:nil]
                                      secondaryTensor:[g multiplicationWithPrimaryTensor:[g constantWithScalar:(7.5f * mu_mod) dataType:MPSDataTypeFloat32] secondaryTensor:[g divisionWithPrimaryTensor:wdev secondaryTensor:mi_s name:nil] name:nil] name:nil];
    MPSGraphTensor *fout = [g concatTensors:@[f3, [g reshapeTensor:wi withShape:@[@(N), @1] name:nil]] dimension:1 name:nil];

    MPSGraphTensorData *td_xr = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_in0 shape:shN4 dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_u = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_in1 shape:shN4 dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_ci = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_in2 shape:shNK dataType:MPSDataTypeInt32];
    MPSGraphTensorData *td_fo = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_out0 shape:shN4 dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_do = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_out1 shape:shN dataType:MPSDataTypeFloat32];
    NSDictionary *feeds = @{xr : td_xr, u : td_u, ci : td_ci};
    NSDictionary *res = @{fout : td_fo, dmg : td_do};

    const MPSGraphOptimization opts[4] = {
        MPSGraphOptimizationLevel1, MPSGraphOptimizationLevel0,
        MPSGraphOptimizationLevel1, MPSGraphOptimizationLevel0};
    const int use_ex[4] = {1, 1, 0, 0};
    for (int sl = 0; sl < 4; sl++) {
        st->mg_one[sl] = frvs_compile_step(g, feeds, res, opts[sl], use_ex[sl]);
        st->mg_ok[sl] = st->mg_one[sl] != nil ? 1 : 0;
    }
}

// ---------------------------------------------------------------------------
// Pillar 3 Apple Baselines: Batched LEFM J/M-Integrals (vDSP/GCD + MPSGraph)
// ---------------------------------------------------------------------------

static bm_status run_ji_cpu_base(BmFrVsState *st, int use_vdsp)
{
    const bm_fracture_jintegral_params *p = &st->p_ji;
    const uint32_t nf = p->n_fronts, npts = p->n_pts, nr = p->n_rings;
    const float *pts = st->b_f0, *gu = st->b_f1, *rings = st->b_f2;
    float *sif = st->b_out0;
    const float nu = p->poisson;
    const int ps = (p->flags & BM_FRACTURE_JI_FLAG_PLANE_STRESS) != 0u;
    const float mu = p->young_mod / (2.0f * (1.0f + nu));
    const float ep = ps ? p->young_mod : (p->young_mod / (1.0f - nu * nu));
    const float nup = ps ? nu : (nu / (1.0f - nu));
    const float kap = ps ? ((3.0f - nu) / (1.0f + nu)) : (3.0f - 4.0f * nu);
    const float lam = ps ? (p->young_mod * nu) / (1.0f - nu * nu)
                         : (p->young_mod * nu) / ((1.0f + nu) * (1.0f - 2.0f * nu));
    const float inv_2mu = 0.5f / mu;
    const float inv_pi_ep = 1.0f / ((float)M_PI * ep);
    const float inv_pi = 1.0f / (float)M_PI;
    const float inv_s2pi = 0.3989422804014327f;

    // Precompute shared per-point geometry & auxiliary fields using vForce if use_vdsp
    // (allocated in st->w0..w4, zero-malloc!).
    float *rad_a = st->w0;
    float *ct_a = st->w0 + npts;
    float *st_a = ct_a + npts;
    float *th_a = st_a + npts;
    float *ch_a = th_a + npts;
    float *sh_a = ch_a + npts;
    float *c3_a = sh_a + npts;
    float *s3_a = c3_a + npts;
    if (use_vdsp) {
        float *xa = st->w1, *ya = st->w1 + npts;
        for (uint32_t i = 0u; i < npts; i++) {
            xa[i] = pts[4u * i];
            ya[i] = pts[4u * i + 1u];
            rad_a[i] = xa[i] * xa[i] + ya[i] * ya[i];
        }
        int nn_i = (int)npts;
        vvsqrtf(rad_a, rad_a, &nn_i);
        vvatan2f(th_a, ya, xa, &nn_i);
        vDSP_vdiv(rad_a, 1, xa, 1, ct_a, 1, (vDSP_Length)npts);
        vDSP_vdiv(rad_a, 1, ya, 1, st_a, 1, (vDSP_Length)npts);
        float c05 = 0.5f, c15 = 1.5f;
        vDSP_vsmul(th_a, 1, &c05, ch_a, 1, (vDSP_Length)npts);
        vvsincosf(sh_a, ch_a, ch_a, &nn_i);
        vDSP_vsmul(th_a, 1, &c15, c3_a, 1, (vDSP_Length)npts);
        vvsincosf(s3_a, c3_a, c3_a, &nn_i);
    }

    dispatch_queue_t q = dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
    dispatch_apply(FRVS_PARTS, q, ^(size_t tid) {
        uint32_t f0 = (uint32_t)(((uint64_t)tid * nf) / FRVS_PARTS);
        uint32_t f1 = (uint32_t)(((uint64_t)(tid + 1u) * nf) / FRVS_PARTS);
        for (uint32_t f = f0; f < f1; f++) {
            const float *gf = gu + (size_t)f * npts * 8u;
            for (uint32_t r = 0u; r < nr; r++) {
                float ri = rings[2u * r], ro = rings[2u * r + 1u], dr = ro - ri;
                double aj = 0.0, am1 = 0.0, am2 = 0.0, am3 = 0.0, amt = 0.0;
                for (uint32_t i = 0u; i < npts; i++) {
                    float w_a = pts[4u * i + 2u];
                    if (w_a <= 0.0f) continue;
                    float rad, cos_t, sin_t, ch, sh, c3h, s3h;
                    if (use_vdsp) {
                        rad = rad_a[i];
                        if (rad <= ri || rad >= ro) continue;
                        cos_t = ct_a[i]; sin_t = st_a[i];
                        ch = ch_a[i]; sh = sh_a[i]; c3h = c3_a[i]; s3h = s3_a[i];
                    } else {
                        float x = pts[4u * i], y = pts[4u * i + 1u];
                        rad = hypotf(x, y);
                        if (rad <= ri || rad >= ro) continue;
                        cos_t = x / rad; sin_t = y / rad;
                        float th = atan2f(y, x);
                        ch = cosf(0.5f * th); sh = sinf(0.5f * th);
                        c3h = cosf(1.5f * th); s3h = sinf(1.5f * th);
                    }
                    const float *gi = gf + (size_t)i * 8u;
                    float uxx = gi[0], uxy = gi[1], uyx = gi[2], uyy = gi[3];
                    float uzx = gi[4], uzy = gi[5];
                    float tr = uxx + uyy, lam_tr = lam * tr;
                    float sxx = lam_tr + 2.0f * mu * uxx;
                    float syy = lam_tr + 2.0f * mu * uyy;
                    float gxy = uxy + uyx, sxy = mu * gxy;
                    float sxz = mu * uzx, syz = mu * uzy;
                    float w_el = 0.5f * (sxx * uxx + syy * uyy + sxy * gxy + sxz * uzx + syz * uzy);

                    float fac = inv_s2pi / sqrtf(rad), f_u1 = fac * inv_2mu;
                    float s1_xx = fac * ch * (1.0f - sh * s3h);
                    float s1_yy = fac * ch * (1.0f + sh * s3h);
                    float s1_xy = fac * ch * sh * c3h;
                    float ck1 = kap - cos_t;
                    float dur1 = 0.5f * f_u1 * ch * ck1;
                    float dut1 = f_u1 * (-0.5f * sh * ck1 + ch * sin_t);
                    float dvr1 = 0.5f * f_u1 * sh * ck1;
                    float dvt1 = f_u1 * (0.5f * ch * ck1 + sh * sin_t);
                    float u1_xx = cos_t * dur1 - sin_t * dut1;
                    float u1_yx = cos_t * dvr1 - sin_t * dvt1;
                    float w12_1 = s1_xx * uxx + s1_yy * uyy + s1_xy * gxy;

                    float s2_xx = -fac * sh * (2.0f + ch * c3h);
                    float s2_yy = fac * sh * ch * c3h;
                    float s2_xy = fac * ch * (1.0f - sh * s3h);
                    float ck2a = kap + 2.0f + cos_t, ck2b = kap - 2.0f + cos_t;
                    float dur2 = 0.5f * f_u1 * sh * ck2a;
                    float dut2 = f_u1 * (0.5f * ch * ck2a - sh * sin_t);
                    float dvr2 = -0.5f * f_u1 * ch * ck2b;
                    float dvt2 = -f_u1 * (-0.5f * sh * ck2b - ch * sin_t);
                    float u2_xx = cos_t * dur2 - sin_t * dut2;
                    float u2_yx = cos_t * dvr2 - sin_t * dvt2;
                    float w12_2 = s2_xx * uxx + s2_yy * uyy + s2_xy * gxy;

                    float s3_xz = -fac * sh, s3_yz = fac * ch;
                    float u3_zx = s3_xz / mu;
                    float w12_3 = s3_xz * uzx + s3_yz * uzy;

                    float ipr = inv_pi / rad, iper = inv_pi_ep / rad;
                    float c2 = cos_t * cos_t, s2 = sin_t * sin_t;
                    float st_xx = -ipr * c2 * cos_t, st_yy = -ipr * cos_t * s2;
                    float st_xy = -ipr * c2 * sin_t;
                    float ut_xx = -iper * cos_t * (c2 - nup * s2);
                    float ut_yx = iper * sin_t * ((1.0f + nup) * s2 - nup);
                    float w12_t = st_xx * uxx + st_yy * uyy + st_xy * gxy;

                    float jp = (sxx * uxx + sxy * uyx + sxz * uzx - w_el) * cos_t +
                               (sxy * uxx + syy * uyx + syz * uzx) * sin_t;
                    float m1p = (sxx * u1_xx + sxy * u1_yx + s1_xx * uxx + s1_xy * uyx - w12_1) * cos_t +
                                (sxy * u1_xx + syy * u1_yx + s1_xy * uxx + s1_yy * uyx) * sin_t;
                    float m2p = (sxx * u2_xx + sxy * u2_yx + s2_xx * uxx + s2_xy * uyx - w12_2) * cos_t +
                                (sxy * u2_xx + syy * u2_yx + s2_xy * uxx + s2_yy * uyx) * sin_t;
                    float m3p = (sxz * u3_zx + s3_xz * uzx - w12_3) * cos_t +
                                (syz * u3_zx + s3_yz * uzx) * sin_t;
                    float mtp = (sxx * ut_xx + sxy * ut_yx + st_xx * uxx + st_xy * uyx - w12_t) * cos_t +
                                (sxy * ut_xx + syy * ut_yx + st_xy * uxx + st_yy * uyx) * sin_t;
                    float t = (rad - ri) / dr, omt = 1.0f - t;
                    double qw = (double)(((-30.0f * (t * t) * (omt * omt)) / dr) * w_a);
                    aj += (double)jp * qw; am1 += (double)m1p * qw;
                    am2 += (double)m2p * qw; am3 += (double)m3p * qw; amt += (double)mtp * qw;
                }
                double ki = 0.5 * (double)ep * am1, kii = 0.5 * (double)ep * am2;
                double kiii = (double)mu * am3;
                double gir = (ki * ki + kii * kii) / (double)ep + (kiii * kiii) / (2.0 * (double)mu);
                double psi = (ki == 0.0 && kii == 0.0) ? 0.0 : atan2(kii, ki);
                float *ob = sif + ((size_t)f * nr + r) * 8u;
                ob[0] = (float)aj; ob[1] = (float)ki; ob[2] = (float)kii;
                ob[3] = (float)kiii; ob[4] = (float)gir; ob[5] = (float)psi;
                ob[6] = (float)((double)ep * amt); ob[7] = 0.0f;
            }
        }
    });
    return BM_OK;
}

static void build_ji_mpsgraphs(BmFrVsState *st)
{
    const bm_fracture_jintegral_params *p = &st->p_ji;
    const uint32_t nf = p->n_fronts, npts = p->n_pts, nr = p->n_rings;
    const float nu = p->poisson;
    const float mu = p->young_mod / (2.0f * (1.0f + nu));
    const float ep = p->young_mod / (1.0f - nu * nu);
    const float nup = nu / (1.0f - nu);
    const float kap = 3.0f - 4.0f * nu;
    const float lam = (p->young_mod * nu) / ((1.0f + nu) * (1.0f - 2.0f * nu));

    st->mg_in0 = new_frvs_sh((uint64_t)npts * 16ull);
    st->mg_in1 = new_frvs_sh((uint64_t)nf * npts * 32ull);
    st->mg_in2 = new_frvs_sh((uint64_t)nr * 8ull);
    st->mg_out0 = new_frvs_sh((uint64_t)nf * nr * 32ull);
    if (!st->mg_in0 || !st->mg_in1 || !st->mg_in2 || !st->mg_out0) return;
    memcpy(st->mg_in0.contents, st->b_f0, (size_t)npts * 16u);
    memcpy(st->mg_in1.contents, st->b_f1, (size_t)nf * npts * 32u);
    memcpy(st->mg_in2.contents, st->b_f2, (size_t)nr * 8u);

    MPSGraph *g = [MPSGraph new];
    MPSGraphTensor *pts = [g placeholderWithShape:@[@(npts), @4] dataType:MPSDataTypeFloat32 name:@"pts"];
    MPSGraphTensor *gu = [g placeholderWithShape:@[@(nf), @(npts), @8] dataType:MPSDataTypeFloat32 name:@"gu"];
    MPSGraphTensor *rg = [g placeholderWithShape:@[@(nr), @2] dataType:MPSDataTypeFloat32 name:@"rg"];

    MPSGraphTensor *x = [g reshapeTensor:[g sliceTensor:pts dimension:1 start:0 length:1 name:nil] withShape:@[@1, @(npts)] name:nil];
    MPSGraphTensor *y = [g reshapeTensor:[g sliceTensor:pts dimension:1 start:1 length:1 name:nil] withShape:@[@1, @(npts)] name:nil];
    MPSGraphTensor *wa = [g reshapeTensor:[g sliceTensor:pts dimension:1 start:2 length:1 name:nil] withShape:@[@1, @(npts)] name:nil];
    MPSGraphTensor *rad = [g squareRootWithTensor:[g additionWithPrimaryTensor:[g squareWithTensor:x name:nil] secondaryTensor:[g squareWithTensor:y name:nil] name:nil] name:nil];
    MPSGraphTensor *ct = [g divisionWithPrimaryTensor:x secondaryTensor:rad name:nil];
    MPSGraphTensor *st_t = [g divisionWithPrimaryTensor:y secondaryTensor:rad name:nil];
    MPSGraphTensor *th = [g atan2WithPrimaryTensor:y secondaryTensor:x name:nil];
    MPSGraphTensor *hf = [g constantWithScalar:0.5f dataType:MPSDataTypeFloat32];
    MPSGraphTensor *ch = [g cosWithTensor:[g multiplicationWithPrimaryTensor:hf secondaryTensor:th name:nil] name:nil];
    MPSGraphTensor *sh = [g sinWithTensor:[g multiplicationWithPrimaryTensor:hf secondaryTensor:th name:nil] name:nil];
    MPSGraphTensor *c3 = [g cosWithTensor:[g multiplicationWithPrimaryTensor:[g constantWithScalar:1.5f dataType:MPSDataTypeFloat32] secondaryTensor:th name:nil] name:nil];
    MPSGraphTensor *s3 = [g sinWithTensor:[g multiplicationWithPrimaryTensor:[g constantWithScalar:1.5f dataType:MPSDataTypeFloat32] secondaryTensor:th name:nil] name:nil];
    MPSGraphTensor *fac = [g divisionWithPrimaryTensor:[g constantWithScalar:0.3989422804014327f dataType:MPSDataTypeFloat32] secondaryTensor:[g squareRootWithTensor:rad name:nil] name:nil];
    MPSGraphTensor *fu1 = [g multiplicationWithPrimaryTensor:fac secondaryTensor:[g constantWithScalar:(0.5f / mu) dataType:MPSDataTypeFloat32] name:nil];
    MPSGraphTensor *o1 = [g constantWithScalar:1.0f dataType:MPSDataTypeFloat32];
    MPSGraphTensor *z0 = [g constantWithScalar:0.0f dataType:MPSDataTypeFloat32];
    MPSGraphTensor *t2 = [g constantWithScalar:2.0f dataType:MPSDataTypeFloat32];

    MPSGraphTensor *shs3 = [g multiplicationWithPrimaryTensor:sh secondaryTensor:s3 name:nil];
    MPSGraphTensor *chc3 = [g multiplicationWithPrimaryTensor:ch secondaryTensor:c3 name:nil];
    MPSGraphTensor *s1_xx = [g multiplicationWithPrimaryTensor:[g multiplicationWithPrimaryTensor:fac secondaryTensor:ch name:nil] secondaryTensor:[g subtractionWithPrimaryTensor:o1 secondaryTensor:shs3 name:nil] name:nil];
    MPSGraphTensor *s1_yy = [g multiplicationWithPrimaryTensor:[g multiplicationWithPrimaryTensor:fac secondaryTensor:ch name:nil] secondaryTensor:[g additionWithPrimaryTensor:o1 secondaryTensor:shs3 name:nil] name:nil];
    MPSGraphTensor *s1_xy = [g multiplicationWithPrimaryTensor:[g multiplicationWithPrimaryTensor:fac secondaryTensor:chc3 name:nil] secondaryTensor:sh name:nil];
    MPSGraphTensor *ck1 = [g subtractionWithPrimaryTensor:[g constantWithScalar:kap dataType:MPSDataTypeFloat32] secondaryTensor:ct name:nil];
    MPSGraphTensor *dur1 = [g multiplicationWithPrimaryTensor:[g multiplicationWithPrimaryTensor:hf secondaryTensor:fu1 name:nil] secondaryTensor:[g multiplicationWithPrimaryTensor:ch secondaryTensor:ck1 name:nil] name:nil];
    MPSGraphTensor *dut1 = [g multiplicationWithPrimaryTensor:fu1 secondaryTensor:[g subtractionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:ch secondaryTensor:st_t name:nil] secondaryTensor:[g multiplicationWithPrimaryTensor:[g multiplicationWithPrimaryTensor:hf secondaryTensor:sh name:nil] secondaryTensor:ck1 name:nil] name:nil] name:nil];
    MPSGraphTensor *dvr1 = [g multiplicationWithPrimaryTensor:[g multiplicationWithPrimaryTensor:hf secondaryTensor:fu1 name:nil] secondaryTensor:[g multiplicationWithPrimaryTensor:sh secondaryTensor:ck1 name:nil] name:nil];
    MPSGraphTensor *dvt1 = [g multiplicationWithPrimaryTensor:fu1 secondaryTensor:[g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:[g multiplicationWithPrimaryTensor:hf secondaryTensor:ch name:nil] secondaryTensor:ck1 name:nil] secondaryTensor:[g multiplicationWithPrimaryTensor:sh secondaryTensor:st_t name:nil] name:nil] name:nil];
    MPSGraphTensor *u1_xx = [g subtractionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:ct secondaryTensor:dur1 name:nil] secondaryTensor:[g multiplicationWithPrimaryTensor:st_t secondaryTensor:dut1 name:nil] name:nil];
    MPSGraphTensor *u1_yx = [g subtractionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:ct secondaryTensor:dvr1 name:nil] secondaryTensor:[g multiplicationWithPrimaryTensor:st_t secondaryTensor:dvt1 name:nil] name:nil];

    MPSGraphTensor *s2_xx = [g negativeWithTensor:[g multiplicationWithPrimaryTensor:[g multiplicationWithPrimaryTensor:fac secondaryTensor:sh name:nil] secondaryTensor:[g additionWithPrimaryTensor:t2 secondaryTensor:chc3 name:nil] name:nil] name:nil];
    MPSGraphTensor *s2_yy = [g multiplicationWithPrimaryTensor:[g multiplicationWithPrimaryTensor:fac secondaryTensor:sh name:nil] secondaryTensor:chc3 name:nil];
    MPSGraphTensor *s2_xy = s1_xx;
    MPSGraphTensor *ck2a = [g additionWithPrimaryTensor:[g constantWithScalar:(kap + 2.0f) dataType:MPSDataTypeFloat32] secondaryTensor:ct name:nil];
    MPSGraphTensor *ck2b = [g additionWithPrimaryTensor:[g constantWithScalar:(kap - 2.0f) dataType:MPSDataTypeFloat32] secondaryTensor:ct name:nil];
    MPSGraphTensor *dur2 = [g multiplicationWithPrimaryTensor:[g multiplicationWithPrimaryTensor:hf secondaryTensor:fu1 name:nil] secondaryTensor:[g multiplicationWithPrimaryTensor:sh secondaryTensor:ck2a name:nil] name:nil];
    MPSGraphTensor *dut2 = [g multiplicationWithPrimaryTensor:fu1 secondaryTensor:[g subtractionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:[g multiplicationWithPrimaryTensor:hf secondaryTensor:ch name:nil] secondaryTensor:ck2a name:nil] secondaryTensor:[g multiplicationWithPrimaryTensor:sh secondaryTensor:st_t name:nil] name:nil] name:nil];
    MPSGraphTensor *dvr2 = [g negativeWithTensor:[g multiplicationWithPrimaryTensor:[g multiplicationWithPrimaryTensor:hf secondaryTensor:fu1 name:nil] secondaryTensor:[g multiplicationWithPrimaryTensor:ch secondaryTensor:ck2b name:nil] name:nil] name:nil];
    MPSGraphTensor *dvt2 = [g multiplicationWithPrimaryTensor:fu1 secondaryTensor:[g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:[g multiplicationWithPrimaryTensor:hf secondaryTensor:sh name:nil] secondaryTensor:ck2b name:nil] secondaryTensor:[g multiplicationWithPrimaryTensor:ch secondaryTensor:st_t name:nil] name:nil] name:nil];
    MPSGraphTensor *u2_xx = [g subtractionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:ct secondaryTensor:dur2 name:nil] secondaryTensor:[g multiplicationWithPrimaryTensor:st_t secondaryTensor:dut2 name:nil] name:nil];
    MPSGraphTensor *u2_yx = [g subtractionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:ct secondaryTensor:dvr2 name:nil] secondaryTensor:[g multiplicationWithPrimaryTensor:st_t secondaryTensor:dvt2 name:nil] name:nil];

    MPSGraphTensor *s3_xz = [g negativeWithTensor:[g multiplicationWithPrimaryTensor:fac secondaryTensor:sh name:nil] name:nil];
    MPSGraphTensor *s3_yz = [g multiplicationWithPrimaryTensor:fac secondaryTensor:ch name:nil];
    MPSGraphTensor *u3_zx = [g multiplicationWithPrimaryTensor:s3_xz secondaryTensor:[g constantWithScalar:(1.0f / mu) dataType:MPSDataTypeFloat32] name:nil];

    MPSGraphTensor *ipr = [g divisionWithPrimaryTensor:[g constantWithScalar:(1.0f / (float)M_PI) dataType:MPSDataTypeFloat32] secondaryTensor:rad name:nil];
    MPSGraphTensor *iper = [g divisionWithPrimaryTensor:[g constantWithScalar:(1.0f / ((float)M_PI * ep)) dataType:MPSDataTypeFloat32] secondaryTensor:rad name:nil];
    MPSGraphTensor *c2 = [g squareWithTensor:ct name:nil];
    MPSGraphTensor *s2 = [g squareWithTensor:st_t name:nil];
    MPSGraphTensor *st_xx = [g negativeWithTensor:[g multiplicationWithPrimaryTensor:[g multiplicationWithPrimaryTensor:ipr secondaryTensor:c2 name:nil] secondaryTensor:ct name:nil] name:nil];
    MPSGraphTensor *st_yy = [g negativeWithTensor:[g multiplicationWithPrimaryTensor:[g multiplicationWithPrimaryTensor:ipr secondaryTensor:ct name:nil] secondaryTensor:s2 name:nil] name:nil];
    MPSGraphTensor *st_xy = [g negativeWithTensor:[g multiplicationWithPrimaryTensor:[g multiplicationWithPrimaryTensor:ipr secondaryTensor:c2 name:nil] secondaryTensor:st_t name:nil] name:nil];
    MPSGraphTensor *tnup = [g constantWithScalar:nup dataType:MPSDataTypeFloat32];
    MPSGraphTensor *ut_xx = [g negativeWithTensor:[g multiplicationWithPrimaryTensor:[g multiplicationWithPrimaryTensor:iper secondaryTensor:ct name:nil] secondaryTensor:[g subtractionWithPrimaryTensor:c2 secondaryTensor:[g multiplicationWithPrimaryTensor:tnup secondaryTensor:s2 name:nil] name:nil] name:nil] name:nil];
    MPSGraphTensor *ut_yx = [g multiplicationWithPrimaryTensor:[g multiplicationWithPrimaryTensor:iper secondaryTensor:st_t name:nil] secondaryTensor:[g subtractionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:[g constantWithScalar:(1.0f + nup) dataType:MPSDataTypeFloat32] secondaryTensor:s2 name:nil] secondaryTensor:tnup name:nil] name:nil];

    NSArray<NSNumber *> *shFP = @[@(nf), @(npts)];
    MPSGraphTensor *uxx = [g reshapeTensor:[g sliceTensor:gu dimension:2 start:0 length:1 name:nil] withShape:shFP name:nil];
    MPSGraphTensor *uxy = [g reshapeTensor:[g sliceTensor:gu dimension:2 start:1 length:1 name:nil] withShape:shFP name:nil];
    MPSGraphTensor *uyx = [g reshapeTensor:[g sliceTensor:gu dimension:2 start:2 length:1 name:nil] withShape:shFP name:nil];
    MPSGraphTensor *uyy = [g reshapeTensor:[g sliceTensor:gu dimension:2 start:3 length:1 name:nil] withShape:shFP name:nil];
    MPSGraphTensor *uzx = [g reshapeTensor:[g sliceTensor:gu dimension:2 start:4 length:1 name:nil] withShape:shFP name:nil];
    MPSGraphTensor *uzy = [g reshapeTensor:[g sliceTensor:gu dimension:2 start:5 length:1 name:nil] withShape:shFP name:nil];
    MPSGraphTensor *tmu = [g constantWithScalar:mu dataType:MPSDataTypeFloat32];
    MPSGraphTensor *t2mu = [g constantWithScalar:(2.0f * mu) dataType:MPSDataTypeFloat32];
    MPSGraphTensor *ltr = [g multiplicationWithPrimaryTensor:[g constantWithScalar:lam dataType:MPSDataTypeFloat32] secondaryTensor:[g additionWithPrimaryTensor:uxx secondaryTensor:uyy name:nil] name:nil];
    MPSGraphTensor *sxx = [g additionWithPrimaryTensor:ltr secondaryTensor:[g multiplicationWithPrimaryTensor:t2mu secondaryTensor:uxx name:nil] name:nil];
    MPSGraphTensor *syy = [g additionWithPrimaryTensor:ltr secondaryTensor:[g multiplicationWithPrimaryTensor:t2mu secondaryTensor:uyy name:nil] name:nil];
    MPSGraphTensor *gxy = [g additionWithPrimaryTensor:uxy secondaryTensor:uyx name:nil];
    MPSGraphTensor *sxy = [g multiplicationWithPrimaryTensor:tmu secondaryTensor:gxy name:nil];
    MPSGraphTensor *sxz = [g multiplicationWithPrimaryTensor:tmu secondaryTensor:uzx name:nil];
    MPSGraphTensor *syz = [g multiplicationWithPrimaryTensor:tmu secondaryTensor:uzy name:nil];
    MPSGraphTensor *wel = [g multiplicationWithPrimaryTensor:hf secondaryTensor:[g additionWithPrimaryTensor:[g additionWithPrimaryTensor:[g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:sxx secondaryTensor:uxx name:nil] secondaryTensor:[g multiplicationWithPrimaryTensor:syy secondaryTensor:uyy name:nil] name:nil] secondaryTensor:[g multiplicationWithPrimaryTensor:sxy secondaryTensor:gxy name:nil] name:nil] secondaryTensor:[g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:sxz secondaryTensor:uzx name:nil] secondaryTensor:[g multiplicationWithPrimaryTensor:syz secondaryTensor:uzy name:nil] name:nil] name:nil] name:nil];

    MPSGraphTensor *jp = [g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:[g subtractionWithPrimaryTensor:[g additionWithPrimaryTensor:[g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:sxx secondaryTensor:uxx name:nil] secondaryTensor:[g multiplicationWithPrimaryTensor:sxy secondaryTensor:uyx name:nil] name:nil] secondaryTensor:[g multiplicationWithPrimaryTensor:sxz secondaryTensor:uzx name:nil] name:nil] secondaryTensor:wel name:nil] secondaryTensor:ct name:nil]
                                      secondaryTensor:[g multiplicationWithPrimaryTensor:[g additionWithPrimaryTensor:[g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:sxy secondaryTensor:uxx name:nil] secondaryTensor:[g multiplicationWithPrimaryTensor:syy secondaryTensor:uyx name:nil] name:nil] secondaryTensor:[g multiplicationWithPrimaryTensor:syz secondaryTensor:uzx name:nil] name:nil] secondaryTensor:st_t name:nil] name:nil];

    MPSGraphTensor *w12_1 = [g additionWithPrimaryTensor:[g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:s1_xx secondaryTensor:uxx name:nil] secondaryTensor:[g multiplicationWithPrimaryTensor:s1_yy secondaryTensor:uyy name:nil] name:nil] secondaryTensor:[g multiplicationWithPrimaryTensor:s1_xy secondaryTensor:gxy name:nil] name:nil];
    MPSGraphTensor *m1p = [g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:[g subtractionWithPrimaryTensor:[g additionWithPrimaryTensor:[g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:sxx secondaryTensor:u1_xx name:nil] secondaryTensor:[g multiplicationWithPrimaryTensor:sxy secondaryTensor:u1_yx name:nil] name:nil] secondaryTensor:[g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:s1_xx secondaryTensor:uxx name:nil] secondaryTensor:[g multiplicationWithPrimaryTensor:s1_xy secondaryTensor:uyx name:nil] name:nil] name:nil] secondaryTensor:w12_1 name:nil] secondaryTensor:ct name:nil]
                                       secondaryTensor:[g multiplicationWithPrimaryTensor:[g additionWithPrimaryTensor:[g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:sxy secondaryTensor:u1_xx name:nil] secondaryTensor:[g multiplicationWithPrimaryTensor:syy secondaryTensor:u1_yx name:nil] name:nil] secondaryTensor:[g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:s1_xy secondaryTensor:uxx name:nil] secondaryTensor:[g multiplicationWithPrimaryTensor:s1_yy secondaryTensor:uyx name:nil] name:nil] name:nil] secondaryTensor:st_t name:nil] name:nil];

    MPSGraphTensor *w12_2 = [g additionWithPrimaryTensor:[g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:s2_xx secondaryTensor:uxx name:nil] secondaryTensor:[g multiplicationWithPrimaryTensor:s2_yy secondaryTensor:uyy name:nil] name:nil] secondaryTensor:[g multiplicationWithPrimaryTensor:s2_xy secondaryTensor:gxy name:nil] name:nil];
    MPSGraphTensor *m2p = [g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:[g subtractionWithPrimaryTensor:[g additionWithPrimaryTensor:[g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:sxx secondaryTensor:u2_xx name:nil] secondaryTensor:[g multiplicationWithPrimaryTensor:sxy secondaryTensor:u2_yx name:nil] name:nil] secondaryTensor:[g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:s2_xx secondaryTensor:uxx name:nil] secondaryTensor:[g multiplicationWithPrimaryTensor:s2_xy secondaryTensor:uyx name:nil] name:nil] name:nil] secondaryTensor:w12_2 name:nil] secondaryTensor:ct name:nil]
                                       secondaryTensor:[g multiplicationWithPrimaryTensor:[g additionWithPrimaryTensor:[g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:sxy secondaryTensor:u2_xx name:nil] secondaryTensor:[g multiplicationWithPrimaryTensor:syy secondaryTensor:u2_yx name:nil] name:nil] secondaryTensor:[g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:s2_xy secondaryTensor:uxx name:nil] secondaryTensor:[g multiplicationWithPrimaryTensor:s2_yy secondaryTensor:uyx name:nil] name:nil] name:nil] secondaryTensor:st_t name:nil] name:nil];

    MPSGraphTensor *w12_3 = [g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:s3_xz secondaryTensor:uzx name:nil] secondaryTensor:[g multiplicationWithPrimaryTensor:s3_yz secondaryTensor:uzy name:nil] name:nil];
    MPSGraphTensor *m3p = [g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:[g subtractionWithPrimaryTensor:[g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:sxz secondaryTensor:u3_zx name:nil] secondaryTensor:[g multiplicationWithPrimaryTensor:s3_xz secondaryTensor:uzx name:nil] name:nil] secondaryTensor:w12_3 name:nil] secondaryTensor:ct name:nil]
                                       secondaryTensor:[g multiplicationWithPrimaryTensor:[g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:syz secondaryTensor:u3_zx name:nil] secondaryTensor:[g multiplicationWithPrimaryTensor:s3_yz secondaryTensor:uzx name:nil] name:nil] secondaryTensor:st_t name:nil] name:nil];

    MPSGraphTensor *w12_t = [g additionWithPrimaryTensor:[g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:st_xx secondaryTensor:uxx name:nil] secondaryTensor:[g multiplicationWithPrimaryTensor:st_yy secondaryTensor:uyy name:nil] name:nil] secondaryTensor:[g multiplicationWithPrimaryTensor:st_xy secondaryTensor:gxy name:nil] name:nil];
    MPSGraphTensor *mtp = [g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:[g subtractionWithPrimaryTensor:[g additionWithPrimaryTensor:[g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:sxx secondaryTensor:ut_xx name:nil] secondaryTensor:[g multiplicationWithPrimaryTensor:sxy secondaryTensor:ut_yx name:nil] name:nil] secondaryTensor:[g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:st_xx secondaryTensor:uxx name:nil] secondaryTensor:[g multiplicationWithPrimaryTensor:st_xy secondaryTensor:uyx name:nil] name:nil] name:nil] secondaryTensor:w12_t name:nil] secondaryTensor:ct name:nil]
                                       secondaryTensor:[g multiplicationWithPrimaryTensor:[g additionWithPrimaryTensor:[g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:sxy secondaryTensor:ut_xx name:nil] secondaryTensor:[g multiplicationWithPrimaryTensor:syy secondaryTensor:ut_yx name:nil] name:nil] secondaryTensor:[g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:st_xy secondaryTensor:uxx name:nil] secondaryTensor:[g multiplicationWithPrimaryTensor:st_yy secondaryTensor:uyx name:nil] name:nil] name:nil] secondaryTensor:st_t name:nil] name:nil];

    // Weight matrix W [n_pts, n_rings] for all rings at once -> 5 matmuls!
    MPSGraphTensor *ri = [g reshapeTensor:[g sliceTensor:rg dimension:1 start:0 length:1 name:nil] withShape:@[@(nr), @1] name:nil];
    MPSGraphTensor *ro = [g reshapeTensor:[g sliceTensor:rg dimension:1 start:1 length:1 name:nil] withShape:@[@(nr), @1] name:nil];
    MPSGraphTensor *dr = [g subtractionWithPrimaryTensor:ro secondaryTensor:ri name:nil];
    MPSGraphTensor *in_r = [g logicalANDWithPrimaryTensor:[g greaterThanWithPrimaryTensor:rad secondaryTensor:ri name:nil]
                                          secondaryTensor:[g lessThanWithPrimaryTensor:rad secondaryTensor:ro name:nil] name:nil];
    MPSGraphTensor *tt = [g divisionWithPrimaryTensor:[g subtractionWithPrimaryTensor:rad secondaryTensor:ri name:nil] secondaryTensor:dr name:nil];
    MPSGraphTensor *omt = [g subtractionWithPrimaryTensor:o1 secondaryTensor:tt name:nil];
    MPSGraphTensor *qw_raw = [g multiplicationWithPrimaryTensor:[g divisionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:[g constantWithScalar:-30.0f dataType:MPSDataTypeFloat32] secondaryTensor:[g squareWithTensor:[g multiplicationWithPrimaryTensor:tt secondaryTensor:omt name:nil] name:nil] name:nil] secondaryTensor:dr name:nil] secondaryTensor:wa name:nil];
    MPSGraphTensor *qw_rp = [g selectWithPredicateTensor:in_r truePredicateTensor:qw_raw falsePredicateTensor:z0 name:nil]; // [nr, npts]
    MPSGraphTensor *qw_pr = [g transposeTensor:qw_rp dimension:0 withDimension:1 name:nil]; // [npts, nr]

    MPSGraphTensor *aj = [g matrixMultiplicationWithPrimaryTensor:jp secondaryTensor:qw_pr name:nil];
    MPSGraphTensor *am1 = [g matrixMultiplicationWithPrimaryTensor:m1p secondaryTensor:qw_pr name:nil];
    MPSGraphTensor *am2 = [g matrixMultiplicationWithPrimaryTensor:m2p secondaryTensor:qw_pr name:nil];
    MPSGraphTensor *am3 = [g matrixMultiplicationWithPrimaryTensor:m3p secondaryTensor:qw_pr name:nil];
    MPSGraphTensor *amt = [g matrixMultiplicationWithPrimaryTensor:mtp secondaryTensor:qw_pr name:nil];

    MPSGraphTensor *ki = [g multiplicationWithPrimaryTensor:[g constantWithScalar:(0.5f * ep) dataType:MPSDataTypeFloat32] secondaryTensor:am1 name:nil];
    MPSGraphTensor *kii = [g multiplicationWithPrimaryTensor:[g constantWithScalar:(0.5f * ep) dataType:MPSDataTypeFloat32] secondaryTensor:am2 name:nil];
    MPSGraphTensor *kiii = [g multiplicationWithPrimaryTensor:tmu secondaryTensor:am3 name:nil];
    MPSGraphTensor *gir = [g additionWithPrimaryTensor:[g divisionWithPrimaryTensor:[g additionWithPrimaryTensor:[g squareWithTensor:ki name:nil] secondaryTensor:[g squareWithTensor:kii name:nil] name:nil] secondaryTensor:[g constantWithScalar:ep dataType:MPSDataTypeFloat32] name:nil]
                                       secondaryTensor:[g divisionWithPrimaryTensor:[g squareWithTensor:kiii name:nil] secondaryTensor:[g constantWithScalar:(2.0f * mu) dataType:MPSDataTypeFloat32] name:nil] name:nil];
    MPSGraphTensor *psi = [g atan2WithPrimaryTensor:kii secondaryTensor:ki name:nil];
    MPSGraphTensor *tstr = [g multiplicationWithPrimaryTensor:[g constantWithScalar:ep dataType:MPSDataTypeFloat32] secondaryTensor:amt name:nil];
    MPSGraphTensor *zfr = [g broadcastTensor:z0 toShape:@[@(nf), @(nr)] name:nil];
    MPSGraphTensor *sout = [g stackTensors:@[aj, ki, kii, kiii, gir, psi, tstr, zfr] axis:2 name:nil];

    MPSGraphTensorData *td_pt = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_in0 shape:@[@(npts), @4] dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_gu = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_in1 shape:@[@(nf), @(npts), @8] dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_rg = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_in2 shape:@[@(nr), @2] dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_so = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_out0 shape:@[@(nf), @(nr), @8] dataType:MPSDataTypeFloat32];
    NSDictionary *feeds = @{pts : td_pt, gu : td_gu, rg : td_rg};
    NSDictionary *res = @{sout : td_so};

    const MPSGraphOptimization opts[4] = {
        MPSGraphOptimizationLevel1, MPSGraphOptimizationLevel0,
        MPSGraphOptimizationLevel1, MPSGraphOptimizationLevel0};
    const int use_ex[4] = {1, 1, 0, 0};
    for (int sl = 0; sl < 4; sl++) {
        st->mg_one[sl] = frvs_compile_step(g, feeds, res, opts[sl], use_ex[sl]);
        st->mg_ok[sl] = st->mg_one[sl] != nil ? 1 : 0;
    }
}

// ---------------------------------------------------------------------------
// Pillar 4 Apple Baselines: NASGRO + Wheeler Fatigue RUL (vForce + GCD)
// ---------------------------------------------------------------------------

static inline double frvs_fat_rate(
    double a, double dsig, double R, double sy, double C, double m,
    double Kic, double dKth, double Y0, double p_n, double q_n, double f0,
    double wh_g, double a_ol, int *rup_out, double *kmax_out)
{
    double dK = dsig * Y0 * sqrt(M_PI * a);
    double omr = 1.0 - R;
    double Kmax = dK / omr;
    if (kmax_out) *kmax_out = Kmax;
    if (Kmax >= Kic) { if (rup_out) *rup_out = 1; return 0.0; }
    if (dK <= dKth) return 0.0;
    double f_op = f0 + (1.0 - f0) * 0.6 * R;
    if (f_op < R) f_op = R;
    if (f_op > 0.95) f_op = 0.95;
    double dKeff = ((1.0 - f_op) / omr) * dK;
    double thr = 1.0 - dKth / dK;
    double rup = 1.0 - Kmax / Kic;
    if (thr <= 0.0 || rup <= 0.0) return 0.0;
    double r = C * pow(dKeff, m) * pow(thr, p_n) / pow(rup, q_n);
    if (a_ol > a) {
        double rp = (Kmax * Kmax) / (M_PI * sy * sy);
        double rem = a_ol - a;
        if (rp < rem) {
            double cp = pow(rp / rem, wh_g);
            if (cp > 1.0) cp = 1.0;
            r *= cp;
        }
    }
    return r;
}

static bm_status run_fat_cpu_base(BmFrVsState *st, int use_vforce)
{
    const bm_fracture_fatigue_params *p = &st->p_fat;
    const uint32_t B = p->n_comps, nb = p->n_blocks, sub = p->substeps;
    const float *comp = st->b_f0, *ex = st->b_f1, *blks = st->b_f2;
    float *out = st->b_out0;
    dispatch_queue_t q = dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);

    if (!use_vforce) {
        dispatch_apply(FRVS_PARTS, q, ^(size_t tid) {
            uint32_t i0 = (uint32_t)(((uint64_t)tid * B) / FRVS_PARTS);
            uint32_t i1 = (uint32_t)(((uint64_t)(tid + 1u) * B) / FRVS_PARTS);
            for (uint32_t i = i0; i < i1; i++) {
                const float *cp = comp + (size_t)i * 8u;
                const float *ep = ex + (size_t)i * 4u;
                double a = cp[0], ac = cp[1], C = cp[2], m = cp[3];
                double Kic = cp[4], dKth = cp[5], Y0 = cp[6];
                double pn = ep[0], qn = ep[1], f0 = ep[2], wg = ep[3];
                double ntot = 0.0, a_ol = 0.0, km_last = 0.0;
                int failed = 0, grew = 0;
                for (uint32_t b = 0u; b < nb && !failed; b++) {
                    double dsig = blks[4u * b], R = blks[4u * b + 1u];
                    double dN_rem = blks[4u * b + 2u], sy = blks[4u * b + 3u];
                    int r0 = 0; double km0 = 0.0;
                    double k0 = frvs_fat_rate(a, dsig, R, sy, C, m, Kic, dKth, Y0, pn, qn, f0, wg, a_ol, &r0, &km0);
                    km_last = km0;
                    if (r0 || a >= ac) { failed = 1; break; }
                    double rp0 = (km0 * km0) / (M_PI * sy * sy);
                    if (a + rp0 > a_ol) a_ol = a + rp0;
                    if (k0 <= 0.0) continue;
                    double h_base = dN_rem / (double)sub;
                    uint32_t guard = 0u;
                    while (dN_rem > 1e-12 && !failed && guard < 2048u) {
                        guard++;
                        double h = h_base < dN_rem ? h_base : dN_rem;
                        int rup = 0; double km = 0.0;
                        double k1 = frvs_fat_rate(a, dsig, R, sy, C, m, Kic, dKth, Y0, pn, qn, f0, wg, a_ol, &rup, &km);
                        km_last = km;
                        if (rup || a >= ac) { failed = 1; break; }
                        if (k1 <= 0.0) break;
                        double max_da = 0.04 * a, rem_ac = ac - a;
                        if (0.4 * rem_ac < max_da && rem_ac > 1e-12 * ac) max_da = 0.4 * rem_ac;
                        if (k1 * h > max_da) h = max_da / k1;
                        if (h > dN_rem) h = dN_rem;
                        int r2 = 0, r3 = 0, r4 = 0, re = 0;
                        double a2 = a + 0.5 * h * k1;
                        double k2 = a2 < ac ? frvs_fat_rate(a2, dsig, R, sy, C, m, Kic, dKth, Y0, pn, qn, f0, wg, a_ol, &r2, NULL) : 0.0;
                        double a3 = a + 0.5 * h * k2;
                        double k3 = (!r2 && a2 < ac && a3 < ac) ? frvs_fat_rate(a3, dsig, R, sy, C, m, Kic, dKth, Y0, pn, qn, f0, wg, a_ol, &r3, NULL) : 0.0;
                        double a4 = a + h * k3;
                        double k4 = (!r2 && !r3 && a2 < ac && a3 < ac && a4 < ac) ? frvs_fat_rate(a4, dsig, R, sy, C, m, Kic, dKth, Y0, pn, qn, f0, wg, a_ol, &r4, NULL) : 0.0;
                        double da = (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4);
                        double an = a + da, kme = 0.0;
                        if (!r2 && !r3 && !r4 && an < ac)
                            (void)frvs_fat_rate(an, dsig, R, sy, C, m, Kic, dKth, Y0, pn, qn, f0, wg, a_ol, &re, &kme);
                        if (r2 || r3 || r4 || re || an >= ac) {
                            double lo = 0.0, hi = h;
                            for (int bi = 0; bi < 24; bi++) {
                                double mid = 0.5 * (lo + hi);
                                int br2 = 0, br3 = 0, br4 = 0, bre = 0;
                                double ba2 = a + 0.5 * mid * k1;
                                double bk2 = ba2 < ac ? frvs_fat_rate(ba2, dsig, R, sy, C, m, Kic, dKth, Y0, pn, qn, f0, wg, a_ol, &br2, NULL) : 0.0;
                                double ba3 = a + 0.5 * mid * bk2;
                                double bk3 = (!br2 && ba2 < ac && ba3 < ac) ? frvs_fat_rate(ba3, dsig, R, sy, C, m, Kic, dKth, Y0, pn, qn, f0, wg, a_ol, &br3, NULL) : 0.0;
                                double ba4 = a + mid * bk3;
                                double bk4 = (!br2 && !br3 && ba2 < ac && ba3 < ac && ba4 < ac) ? frvs_fat_rate(ba4, dsig, R, sy, C, m, Kic, dKth, Y0, pn, qn, f0, wg, a_ol, &br4, NULL) : 0.0;
                                double ban = a + (mid / 6.0) * (k1 + 2.0 * bk2 + 2.0 * bk3 + bk4);
                                if (!br2 && !br3 && !br4 && ban < ac)
                                    (void)frvs_fat_rate(ban, dsig, R, sy, C, m, Kic, dKth, Y0, pn, qn, f0, wg, a_ol, &bre, NULL);
                                if (br2 || br3 || br4 || bre || ban >= ac) hi = mid; else lo = mid;
                            }
                            double h_rup = 0.5 * (lo + hi);
                            ntot += h_rup;
                            double a_rup = a + h_rup * k1;
                            a = a_rup < ac ? a_rup : ac;
                            double kf = (dsig * Y0 * sqrt(M_PI * a)) / (1.0 - R);
                            km_last = kf > Kic ? Kic : kf;
                            failed = 1; grew = 1; break;
                        }
                        a = an; ntot += h; dN_rem -= h; km_last = kme;
                        grew = 1;
                        double rp = (kme * kme) / (M_PI * sy * sy);
                        if (a + rp > a_ol) a_ol = a + rp;
                    }
                }
                out[4u * i + 0u] = (float)a; out[4u * i + 1u] = (float)ntot;
                out[4u * i + 2u] = (float)(failed ? 1 : (grew ? 0 : 2));
                out[4u * i + 3u] = (float)km_last;
            }
        });
        return BM_OK;
    }

    // Accelerate vForce chunked (256-wide L1-resident) RK4 NASGRO + Wheeler
    dispatch_apply(FRVS_PARTS, q, ^(size_t tid) {
        uint32_t i0 = (uint32_t)(((uint64_t)tid * B) / FRVS_PARTS);
        uint32_t i1 = (uint32_t)(((uint64_t)(tid + 1u) * B) / FRVS_PARTS);
        const uint32_t CH = 256u;
        float *buf = st->w0 + tid * (size_t)CH * 18u;
        float *a_v = buf, *aol_v = buf + CH, *nt_v = buf + 2u * CH, *km_v = buf + 3u * CH;
        float *t0 = buf + 4u * CH, *t1 = buf + 5u * CH, *t2 = buf + 6u * CH, *t3 = buf + 7u * CH;
        float *t4 = buf + 8u * CH, *t5 = buf + 9u * CH, *k1_v = buf + 10u * CH;
        float *k2_v = buf + 11u * CH, *k3_v = buf + 12u * CH, *k4_v = buf + 13u * CH;
        float *ex_m = buf + 14u * CH, *ex_p = buf + 15u * CH;
        float *ex_q = buf + 16u * CH, *ex_w = buf + 17u * CH;

        for (uint32_t base = i0; base < i1; base += CH) {
            uint32_t cnt = (i1 - base) < CH ? (i1 - base) : CH;
            int n_vf = (int)cnt;
            uint8_t flg[256];
            for (uint32_t j = 0u; j < cnt; j++) {
                a_v[j] = comp[(size_t)(base + j) * 8u];
                aol_v[j] = 0.0f;
                nt_v[j] = 0.0f; km_v[j] = 0.0f; flg[j] = 0u;
                ex_m[j] = comp[(size_t)(base + j) * 8u + 3u];
                ex_p[j] = ex[(size_t)(base + j) * 4u];
                ex_q[j] = ex[(size_t)(base + j) * 4u + 1u];
                ex_w[j] = ex[(size_t)(base + j) * 4u + 3u];
            }
            for (uint32_t b = 0u; b < nb; b++) {
                float dsig = blks[4u * b], R = blks[4u * b + 1u];
                float dN = blks[4u * b + 2u], sy = blks[4u * b + 3u];
                float omr = 1.0f - R, h = dN / (float)sub;
                float inv_pi_sy2 = 1.0f / ((float)M_PI * sy * sy);
                // Update Wheeler overload envelope at block start
                for (uint32_t j = 0u; j < cnt; j++) t0[j] = (float)M_PI * a_v[j];
                vvsqrtf(t0, t0, &n_vf);
                for (uint32_t j = 0u; j < cnt; j++) {
                    if (flg[j] == 1u) continue;
                    const float *cp = comp + (size_t)(base + j) * 8u;
                    float km = (dsig * cp[6] * t0[j]) / omr;
                    km_v[j] = km;
                    if (km >= cp[4] || a_v[j] >= cp[1]) { flg[j] = 1u; continue; }
                    float rp = (km * km) * inv_pi_sy2;
                    if (a_v[j] + rp > aol_v[j]) aol_v[j] = a_v[j] + rp;
                }
                for (uint32_t s = 0u; s < sub; s++) {
                    float *ks[4] = {k1_v, k2_v, k3_v, k4_v};
                    const float frac[4] = {0.0f, 0.5f, 0.5f, 1.0f};
                    for (int stg = 0; stg < 4; stg++) {
                        for (uint32_t j = 0u; j < cnt; j++) {
                            float aj = a_v[j] + (stg > 0 ? frac[stg] * h * ks[stg - 1][j] : 0.0f);
                            t0[j] = aj > 1e-30f ? (float)M_PI * aj : 1e-30f;
                            t1[j] = aj;
                        }
                        vvsqrtf(t0, t0, &n_vf);
                        for (uint32_t j = 0u; j < cnt; j++) {
                            const float *cp = comp + (size_t)(base + j) * 8u;
                            const float *ep = ex + (size_t)(base + j) * 4u;
                            float dK = dsig * cp[6] * t0[j];
                            float km = dK / omr;
                            float f_op = ep[2] + (1.0f - ep[2]) * 0.6f * R;
                            if (f_op < R) f_op = R;
                            if (f_op > 0.95f) f_op = 0.95f;
                            float dKe = ((1.0f - f_op) / omr) * dK;
                            float thr = 1.0f - cp[5] / (dK > 1e-30f ? dK : 1e-30f);
                            float rup = 1.0f - km / cp[4];
                            t2[j] = dKe > 1e-30f ? dKe : 1e-30f;
                            t3[j] = thr > 1e-30f ? thr : 1e-30f;
                            t4[j] = rup > 1e-30f ? rup : 1e-30f;
                            float rp = (km * km) * inv_pi_sy2, rem = aol_v[j] - t1[j];
                            t5[j] = (rem > rp && rem > 1e-30f) ? (rp / rem) : 1.0f;
                            ks[stg][j] = (flg[j] != 1u && t1[j] < cp[1] && km < cp[4] && dK > cp[5]) ? 1.0f : 0.0f;
                        }
                        vvpowf(t2, ex_m, t2, &n_vf);
                        vvpowf(t3, ex_p, t3, &n_vf);
                        vvpowf(t4, ex_q, t4, &n_vf);
                        vvpowf(t5, ex_w, t5, &n_vf);
                        for (uint32_t j = 0u; j < cnt; j++) {
                            const float *cp = comp + (size_t)(base + j) * 8u;
                            ks[stg][j] = ks[stg][j] > 0.5f ? (cp[2] * t2[j] * t3[j] / t4[j]) * t5[j] : 0.0f;
                        }
                    }
                    for (uint32_t j = 0u; j < cnt; j++) {
                        if (flg[j] == 1u || k1_v[j] <= 0.0f) continue;
                        const float *cp = comp + (size_t)(base + j) * 8u;
                        float da = (h / 6.0f) * (k1_v[j] + 2.0f * k2_v[j] + 2.0f * k3_v[j] + k4_v[j]);
                        float an = a_v[j] + da;
                        float km = (dsig * cp[6] * sqrtf((float)M_PI * (an > 0.0f ? an : 0.0f))) / omr;
                        float max_da = 0.04f * a_v[j], rem_ac = cp[1] - a_v[j];
                        if (0.4f * rem_ac < max_da && rem_ac > 1e-12f * cp[1]) max_da = 0.4f * rem_ac;
                        if (k1_v[j] * h > max_da || an >= cp[1] || km >= cp[4]) {
                            // Exact adaptive RK4 + bisection fallback for fast-growing/rupturing component
                            double a = a_v[j], ac = cp[1], C = cp[2], m = cp[3], Kic = cp[4], dKth = cp[5], Y0 = cp[6];
                            const float *ep = ex + (size_t)(base + j) * 4u;
                            double pn = ep[0], qn = ep[1], f0 = ep[2], wg = ep[3], a_ol = aol_v[j];
                            double rem = (double)h, nloc = 0.0, kml = km_v[j];
                            uint32_t gd = 0u;
                            while (rem > 1e-12 && flg[j] != 1u && gd < 512u) {
                                gd++;
                                int r1 = 0; double km1 = 0.0;
                                double k1d = frvs_fat_rate(a, dsig, R, sy, C, m, Kic, dKth, Y0, pn, qn, f0, wg, a_ol, &r1, &km1);
                                kml = km1;
                                if (r1 || a >= ac) { flg[j] = 1u; break; }
                                if (k1d <= 0.0) break;
                                double step = rem;
                                double mda = 0.04 * a, rac = ac - a;
                                if (0.4 * rac < mda && rac > 1e-12 * ac) mda = 0.4 * rac;
                                if (k1d * step > mda) step = mda / k1d;
                                if (step > rem) step = rem;
                                int r2 = 0, r3 = 0, r4 = 0, re = 0;
                                double a2 = a + 0.5 * step * k1d;
                                double k2d = a2 < ac ? frvs_fat_rate(a2, dsig, R, sy, C, m, Kic, dKth, Y0, pn, qn, f0, wg, a_ol, &r2, NULL) : 0.0;
                                double a3 = a + 0.5 * step * k2d;
                                double k3d = (!r2 && a2 < ac && a3 < ac) ? frvs_fat_rate(a3, dsig, R, sy, C, m, Kic, dKth, Y0, pn, qn, f0, wg, a_ol, &r3, NULL) : 0.0;
                                double a4 = a + step * k3d;
                                double k4d = (!r2 && !r3 && a2 < ac && a3 < ac && a4 < ac) ? frvs_fat_rate(a4, dsig, R, sy, C, m, Kic, dKth, Y0, pn, qn, f0, wg, a_ol, &r4, NULL) : 0.0;
                                double dan = a + (step / 6.0) * (k1d + 2.0 * k2d + 2.0 * k3d + k4d);
                                double kme = 0.0;
                                if (!r2 && !r3 && !r4 && dan < ac)
                                    (void)frvs_fat_rate(dan, dsig, R, sy, C, m, Kic, dKth, Y0, pn, qn, f0, wg, a_ol, &re, &kme);
                                if (r2 || r3 || r4 || re || dan >= ac) {
                                    double lo = 0.0, hi = step;
                                    for (int bi = 0; bi < 24; bi++) {
                                        double mid = 0.5 * (lo + hi);
                                        int br2 = 0, br3 = 0, br4 = 0, bre = 0;
                                        double ba2 = a + 0.5 * mid * k1d;
                                        double bk2 = ba2 < ac ? frvs_fat_rate(ba2, dsig, R, sy, C, m, Kic, dKth, Y0, pn, qn, f0, wg, a_ol, &br2, NULL) : 0.0;
                                        double ba3 = a + 0.5 * mid * bk2;
                                        double bk3 = (!br2 && ba2 < ac && ba3 < ac) ? frvs_fat_rate(ba3, dsig, R, sy, C, m, Kic, dKth, Y0, pn, qn, f0, wg, a_ol, &br3, NULL) : 0.0;
                                        double ba4 = a + mid * bk3;
                                        double bk4 = (!br2 && !br3 && ba2 < ac && ba3 < ac && ba4 < ac) ? frvs_fat_rate(ba4, dsig, R, sy, C, m, Kic, dKth, Y0, pn, qn, f0, wg, a_ol, &br4, NULL) : 0.0;
                                        double ban = a + (mid / 6.0) * (k1d + 2.0 * bk2 + 2.0 * bk3 + bk4);
                                        if (!br2 && !br3 && !br4 && ban < ac)
                                            (void)frvs_fat_rate(ban, dsig, R, sy, C, m, Kic, dKth, Y0, pn, qn, f0, wg, a_ol, &bre, NULL);
                                        if (br2 || br3 || br4 || bre || ban >= ac) hi = mid; else lo = mid;
                                    }
                                    double h_rup = 0.5 * (lo + hi);
                                    nloc += h_rup;
                                    double a_rup = a + h_rup * k1d;
                                    a = a_rup < ac ? a_rup : ac;
                                    double kf = (dsig * Y0 * sqrt(M_PI * a)) / (1.0 - R);
                                    kml = kf > Kic ? Kic : kf;
                                    flg[j] = 1u; break;
                                }
                                a = dan; nloc += step; rem -= step; kml = kme;
                                double rp = (kme * kme) / (M_PI * sy * sy);
                                if (a + rp > a_ol) a_ol = a + rp;
                                if (flg[j] == 0u) flg[j] = 3u;
                            }
                            a_v[j] = (float)a; aol_v[j] = (float)a_ol;
                            nt_v[j] += (float)nloc; km_v[j] = (float)kml;
                        } else {
                            a_v[j] = an; nt_v[j] += h; km_v[j] = km;
                            float rp = (km * km) * inv_pi_sy2;
                            if (an + rp > aol_v[j]) aol_v[j] = an + rp;
                            if (flg[j] == 0u) flg[j] = 3u;
                        }
                    }
                }
            }
            for (uint32_t j = 0u; j < cnt; j++) {
                uint32_t i = base + j;
                out[4u * i + 0u] = a_v[j]; out[4u * i + 1u] = nt_v[j];
                out[4u * i + 2u] = (float)(flg[j] == 1u ? 1 : (flg[j] == 3u ? 0 : 2));
                out[4u * i + 3u] = km_v[j];
            }
        }
    });
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Pillar 5 Apple Baselines: Xu-Needleman CZM + 3x3 Tangent (vForce/GCD + MPSGraph)
// ---------------------------------------------------------------------------

static bm_status run_czm_cpu_base(BmFrVsState *st, int use_vforce)
{
    const uint32_t N = st->p_czm.n_points;
    const float *dl = st->b_f0, *m = st->b_f1;
    float *hist = st->b_io0, *tr = st->b_out0, *kt = st->b_out1;
    const float smax = m[0], tmax = m[1], g1 = m[2], g2 = m[3], kpen = m[7];
    const float dnc = g1 / (2.71828182845904523536f * smax);
    const float dtc = (1.4142135623730950488f * g2) / (1.64872127070012814685f * tmax);
    const float q = g2 / g1;
    const float cn = g1 / (dnc * dnc);
    const float ct = (2.0f * g2) / (dtc * dtc);
    const float inv_dnc = 1.0f / dnc, inv_dtc2 = 1.0f / (dtc * dtc);
    dispatch_queue_t dq = dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);

    dispatch_apply(FRVS_PARTS, dq, ^(size_t tid) {
        uint32_t i0 = (uint32_t)(((uint64_t)tid * N) / FRVS_PARTS);
        uint32_t i1 = (uint32_t)(((uint64_t)(tid + 1u) * N) / FRVS_PARTS);
        if (use_vforce) {
            const uint32_t CH = 512u;
            float *bu = st->w0 + tid * (size_t)CH * 4u;
            float *bv = bu + CH, *bh = bv + CH, *be = bh + CH;
            for (uint32_t base = i0; base < i1; base += CH) {
                uint32_t cnt = (i1 - base) < CH ? (i1 - base) : CH;
                int n_vf = (int)cnt;
                for (uint32_t j = 0u; j < cnt; j++) {
                    uint32_t i = base + j;
                    float dn = dl[4u * i], dt1 = dl[4u * i + 1u], dt2 = dl[4u * i + 2u];
                    float dnp = dn > 0.0f ? dn : 0.0f;
                    float u = dnp * inv_dnc;
                    float v = (dt1 * dt1 + dt2 * dt2) * inv_dtc2;
                    float xi = u + v, ho = hist[2u * i];
                    float hn = xi >= ho ? xi : ho;
                    bu[j] = -u; bv[j] = -v; bh[j] = -hn; be[j] = hn;
                }
                vvexpf(bu, bu, &n_vf);
                vvexpf(bv, bv, &n_vf);
                vvexpf(bh, bh, &n_vf);
                for (uint32_t j = 0u; j < cnt; j++) {
                    uint32_t i = base + j;
                    float dn = dl[4u * i], dt1 = dl[4u * i + 1u], dt2 = dl[4u * i + 2u];
                    float dnp = dn > 0.0f ? dn : 0.0f;
                    float u = dnp * inv_dnc, v = (dt1 * dt1 + dt2 * dt2) * inv_dtc2;
                    float xi = u + v, ho = hist[2u * i], dold = hist[2u * i + 1u];
                    float eu = bu[j], ev = bv[j], eh = bh[j], hn = be[j];
                    float *ko = kt + (size_t)i * 9u;
                    if (xi >= ho) {
                        float gv = (1.0f - q) + q * ev, em = eu * ev;
                        float dc = 1.0f - (1.0f + hn) * eh;
                        if (dc < 0.0f) dc = 0.0f;
                        if (dc > 1.0f) dc = 1.0f;
                        float dnew = dc > dold ? dc : dold;
                        float Tn = dn < 0.0f ? (kpen * dn) : (cn * dnp * eu * gv);
                        float Tt1 = ct * dt1 * (1.0f + u) * em;
                        float Tt2 = ct * dt2 * (1.0f + u) * em;
                        float phi = g1 * (1.0f - (1.0f + u) * eu * gv);
                        float wel = 0.5f * ((dn > 0.0f ? Tn * dnp : 0.0f) + Tt1 * dt1 + Tt2 * dt2);
                        hist[2u * i] = hn; hist[2u * i + 1u] = dnew;
                        tr[4u * i] = Tn; tr[4u * i + 1u] = Tt1; tr[4u * i + 2u] = Tt2;
                        tr[4u * i + 3u] = phi > wel ? (phi - wel) : 0.0f;
                        ko[0] = dn < 0.0f ? kpen : (cn * (1.0f - u) * eu * gv);
                        float cnt_v = dn > 0.0f ? -(ct * (u * inv_dnc)) * em : 0.0f;
                        ko[1] = cnt_v * dt1; ko[2] = cnt_v * dt2;
                        ko[3] = ko[1]; ko[6] = ko[2];
                        float ft = ct * (1.0f + u) * em;
                        ko[4] = ft * (1.0f - 2.0f * dt1 * dt1 * inv_dtc2);
                        ko[5] = ft * (-2.0f * dt1 * dt2 * inv_dtc2);
                        ko[7] = ko[5];
                        ko[8] = ft * (1.0f - 2.0f * dt2 * dt2 * inv_dtc2);
                    } else {
                        float dc = 1.0f - (1.0f + hn) * eh;
                        float dnew = dc > dold ? dc : dold;
                        hist[2u * i] = hn; hist[2u * i + 1u] = dnew;
                        tr[4u * i] = dn < 0.0f ? (kpen * dn) : (cn * dnp * eh);
                        tr[4u * i + 1u] = ct * dt1 * eh; tr[4u * i + 2u] = ct * dt2 * eh;
                        tr[4u * i + 3u] = g1 * dnew;
                        ko[0] = dn < 0.0f ? kpen : (cn * eh); ko[1] = 0.0f; ko[2] = 0.0f;
                        ko[3] = 0.0f; ko[4] = ct * eh; ko[5] = 0.0f;
                        ko[6] = 0.0f; ko[7] = 0.0f; ko[8] = ct * eh;
                    }
                }
            }
        } else {
            for (uint32_t i = i0; i < i1; i++) {
                float dn = dl[4u * i], dt1 = dl[4u * i + 1u], dt2 = dl[4u * i + 2u];
                float ho = hist[2u * i], dold = hist[2u * i + 1u];
                float dnp = dn > 0.0f ? dn : 0.0f;
                float u = dnp * inv_dnc, v = (dt1 * dt1 + dt2 * dt2) * inv_dtc2;
                float xi = u + v;
                float *ko = kt + (size_t)i * 9u;
                if (xi >= ho) {
                    float hn = xi, eu = expf(-u), ev = expf(-v), em = eu * ev;
                    float gv = (1.0f - q) + q * ev;
                    float dc = 1.0f - (1.0f + hn) * em;
                    if (dc < 0.0f) dc = 0.0f;
                    if (dc > 1.0f) dc = 1.0f;
                    float dnew = dc > dold ? dc : dold;
                    float Tn = dn < 0.0f ? (kpen * dn) : (cn * dnp * eu * gv);
                    float Tt1 = ct * dt1 * (1.0f + u) * em;
                    float Tt2 = ct * dt2 * (1.0f + u) * em;
                    float phi = g1 * (1.0f - (1.0f + u) * eu * gv);
                    float wel = 0.5f * ((dn > 0.0f ? Tn * dnp : 0.0f) + Tt1 * dt1 + Tt2 * dt2);
                    hist[2u * i] = hn; hist[2u * i + 1u] = dnew;
                    tr[4u * i] = Tn; tr[4u * i + 1u] = Tt1; tr[4u * i + 2u] = Tt2;
                    tr[4u * i + 3u] = phi > wel ? (phi - wel) : 0.0f;
                    ko[0] = dn < 0.0f ? kpen : (cn * (1.0f - u) * eu * gv);
                    float cnt_v = dn > 0.0f ? -(ct * (u * inv_dnc)) * em : 0.0f;
                    ko[1] = cnt_v * dt1; ko[2] = cnt_v * dt2;
                    ko[3] = ko[1]; ko[6] = ko[2];
                    float ft = ct * (1.0f + u) * em;
                    ko[4] = ft * (1.0f - 2.0f * dt1 * dt1 * inv_dtc2);
                    ko[5] = ft * (-2.0f * dt1 * dt2 * inv_dtc2);
                    ko[7] = ko[5];
                    ko[8] = ft * (1.0f - 2.0f * dt2 * dt2 * inv_dtc2);
                } else {
                    float eh = expf(-ho);
                    float dc = 1.0f - (1.0f + ho) * eh;
                    float dnew = dc > dold ? dc : dold;
                    hist[2u * i] = ho; hist[2u * i + 1u] = dnew;
                    tr[4u * i] = dn < 0.0f ? (kpen * dn) : (cn * dnp * eh);
                    tr[4u * i + 1u] = ct * dt1 * eh; tr[4u * i + 2u] = ct * dt2 * eh;
                    tr[4u * i + 3u] = g1 * dnew;
                    ko[0] = dn < 0.0f ? kpen : (cn * eh); ko[1] = 0.0f; ko[2] = 0.0f;
                    ko[3] = 0.0f; ko[4] = ct * eh; ko[5] = 0.0f;
                    ko[6] = 0.0f; ko[7] = 0.0f; ko[8] = ct * eh;
                }
            }
        }
    });
    return BM_OK;
}

static void build_czm_mpsgraphs(BmFrVsState *st)
{
    const uint32_t N = st->p_czm.n_points;
    const float *m = st->b_f1;
    const float smax = m[0], tmax = m[1], g1 = m[2], g2 = m[3], kpen = m[7];
    const float dnc = g1 / (2.71828182845904523536f * smax);
    const float dtc = (1.4142135623730950488f * g2) / (1.64872127070012814685f * tmax);
    const float q = g2 / g1;
    const float cn = g1 / (dnc * dnc), ct = (2.0f * g2) / (dtc * dtc);
    const float inv_dnc = 1.0f / dnc, inv_dtc2 = 1.0f / (dtc * dtc);

    st->mg_in0 = new_frvs_sh((uint64_t)N * 16ull);
    st->mg_in1 = new_frvs_sh((uint64_t)N * 8ull);
    st->mg_out0 = new_frvs_sh((uint64_t)N * 16ull);
    st->mg_out1 = new_frvs_sh((uint64_t)N * 36ull);
    st->mg_out2 = new_frvs_sh((uint64_t)N * 8ull);
    if (!st->mg_in0 || !st->mg_in1 || !st->mg_out0 || !st->mg_out1 || !st->mg_out2) return;
    memcpy(st->mg_in0.contents, st->b_f0, (size_t)N * 16u);
    memset(st->mg_in1.contents, 0, (size_t)N * 8u);

    MPSGraph *g = [MPSGraph new];
    MPSGraphTensor *dl = [g placeholderWithShape:@[@(N), @4] dataType:MPSDataTypeFloat32 name:@"dl"];
    MPSGraphTensor *hi = [g placeholderWithShape:@[@(N), @2] dataType:MPSDataTypeFloat32 name:@"hi"];
    NSArray<NSNumber *> *shN = @[@(N)];
    MPSGraphTensor *dn = [g reshapeTensor:[g sliceTensor:dl dimension:1 start:0 length:1 name:nil] withShape:shN name:nil];
    MPSGraphTensor *dt1 = [g reshapeTensor:[g sliceTensor:dl dimension:1 start:1 length:1 name:nil] withShape:shN name:nil];
    MPSGraphTensor *dt2 = [g reshapeTensor:[g sliceTensor:dl dimension:1 start:2 length:1 name:nil] withShape:shN name:nil];
    MPSGraphTensor *ho = [g reshapeTensor:[g sliceTensor:hi dimension:1 start:0 length:1 name:nil] withShape:shN name:nil];
    MPSGraphTensor *dold = [g reshapeTensor:[g sliceTensor:hi dimension:1 start:1 length:1 name:nil] withShape:shN name:nil];

    MPSGraphTensor *z0 = [g constantWithScalar:0.0f dataType:MPSDataTypeFloat32];
    MPSGraphTensor *o1 = [g constantWithScalar:1.0f dataType:MPSDataTypeFloat32];
    MPSGraphTensor *dnp = [g maximumWithPrimaryTensor:dn secondaryTensor:z0 name:nil];
    MPSGraphTensor *is_neg = [g lessThanWithPrimaryTensor:dn secondaryTensor:z0 name:nil];
    MPSGraphTensor *is_pos = [g greaterThanWithPrimaryTensor:dn secondaryTensor:z0 name:nil];
    MPSGraphTensor *u = [g multiplicationWithPrimaryTensor:dnp secondaryTensor:[g constantWithScalar:inv_dnc dataType:MPSDataTypeFloat32] name:nil];
    MPSGraphTensor *v = [g multiplicationWithPrimaryTensor:[g additionWithPrimaryTensor:[g squareWithTensor:dt1 name:nil] secondaryTensor:[g squareWithTensor:dt2 name:nil] name:nil]
                                           secondaryTensor:[g constantWithScalar:inv_dtc2 dataType:MPSDataTypeFloat32] name:nil];
    MPSGraphTensor *xi = [g additionWithPrimaryTensor:u secondaryTensor:v name:nil];
    MPSGraphTensor *hn = [g maximumWithPrimaryTensor:xi secondaryTensor:ho name:nil];
    MPSGraphTensor *eu = [g exponentWithTensor:[g negativeWithTensor:u name:nil] name:nil];
    MPSGraphTensor *ev = [g exponentWithTensor:[g negativeWithTensor:v name:nil] name:nil];
    MPSGraphTensor *em = [g multiplicationWithPrimaryTensor:eu secondaryTensor:ev name:nil];
    MPSGraphTensor *gv = [g additionWithPrimaryTensor:[g constantWithScalar:(1.0f - q) dataType:MPSDataTypeFloat32]
                                      secondaryTensor:[g multiplicationWithPrimaryTensor:[g constantWithScalar:q dataType:MPSDataTypeFloat32] secondaryTensor:ev name:nil] name:nil];
    MPSGraphTensor *dc = [g clampWithTensor:[g subtractionWithPrimaryTensor:o1 secondaryTensor:[g multiplicationWithPrimaryTensor:[g additionWithPrimaryTensor:o1 secondaryTensor:hn name:nil] secondaryTensor:[g exponentWithTensor:[g negativeWithTensor:hn name:nil] name:nil] name:nil] name:nil]
                             minValueTensor:z0 maxValueTensor:o1 name:nil];
    MPSGraphTensor *dnew = [g maximumWithPrimaryTensor:dc secondaryTensor:dold name:nil];

    MPSGraphTensor *tcn = [g constantWithScalar:cn dataType:MPSDataTypeFloat32];
    MPSGraphTensor *tct = [g constantWithScalar:ct dataType:MPSDataTypeFloat32];
    MPSGraphTensor *tkp = [g constantWithScalar:kpen dataType:MPSDataTypeFloat32];
    MPSGraphTensor *op_u = [g additionWithPrimaryTensor:o1 secondaryTensor:u name:nil];
    MPSGraphTensor *Tn = [g selectWithPredicateTensor:is_neg
                                  truePredicateTensor:[g multiplicationWithPrimaryTensor:tkp secondaryTensor:dn name:nil]
                                 falsePredicateTensor:[g multiplicationWithPrimaryTensor:[g multiplicationWithPrimaryTensor:tcn secondaryTensor:dnp name:nil] secondaryTensor:[g multiplicationWithPrimaryTensor:eu secondaryTensor:gv name:nil] name:nil] name:nil];
    MPSGraphTensor *ft = [g multiplicationWithPrimaryTensor:[g multiplicationWithPrimaryTensor:tct secondaryTensor:op_u name:nil] secondaryTensor:em name:nil];
    MPSGraphTensor *Tt1 = [g multiplicationWithPrimaryTensor:ft secondaryTensor:dt1 name:nil];
    MPSGraphTensor *Tt2 = [g multiplicationWithPrimaryTensor:ft secondaryTensor:dt2 name:nil];
    MPSGraphTensor *phi = [g multiplicationWithPrimaryTensor:[g constantWithScalar:g1 dataType:MPSDataTypeFloat32]
                                             secondaryTensor:[g subtractionWithPrimaryTensor:o1 secondaryTensor:[g multiplicationWithPrimaryTensor:op_u secondaryTensor:[g multiplicationWithPrimaryTensor:eu secondaryTensor:gv name:nil] name:nil] name:nil] name:nil];
    MPSGraphTensor *wel = [g multiplicationWithPrimaryTensor:[g constantWithScalar:0.5f dataType:MPSDataTypeFloat32]
                                             secondaryTensor:[g additionWithPrimaryTensor:[g additionWithPrimaryTensor:[g selectWithPredicateTensor:is_pos truePredicateTensor:[g multiplicationWithPrimaryTensor:Tn secondaryTensor:dnp name:nil] falsePredicateTensor:z0 name:nil] secondaryTensor:[g multiplicationWithPrimaryTensor:Tt1 secondaryTensor:dt1 name:nil] name:nil] secondaryTensor:[g multiplicationWithPrimaryTensor:Tt2 secondaryTensor:dt2 name:nil] name:nil] name:nil];
    MPSGraphTensor *Wd = [g maximumWithPrimaryTensor:[g subtractionWithPrimaryTensor:phi secondaryTensor:wel name:nil] secondaryTensor:z0 name:nil];

    MPSGraphTensor *k0 = [g selectWithPredicateTensor:is_neg truePredicateTensor:[g broadcastTensor:tkp toShape:shN name:nil]
                                 falsePredicateTensor:[g multiplicationWithPrimaryTensor:[g multiplicationWithPrimaryTensor:tcn secondaryTensor:[g subtractionWithPrimaryTensor:o1 secondaryTensor:u name:nil] name:nil] secondaryTensor:[g multiplicationWithPrimaryTensor:eu secondaryTensor:gv name:nil] name:nil] name:nil];
    MPSGraphTensor *cnt_v = [g selectWithPredicateTensor:is_pos
                                     truePredicateTensor:[g negativeWithTensor:[g multiplicationWithPrimaryTensor:[g multiplicationWithPrimaryTensor:[g constantWithScalar:(ct * inv_dnc) dataType:MPSDataTypeFloat32] secondaryTensor:u name:nil] secondaryTensor:em name:nil] name:nil]
                                    falsePredicateTensor:z0 name:nil];
    MPSGraphTensor *k1 = [g multiplicationWithPrimaryTensor:cnt_v secondaryTensor:dt1 name:nil];
    MPSGraphTensor *k2 = [g multiplicationWithPrimaryTensor:cnt_v secondaryTensor:dt2 name:nil];
    MPSGraphTensor *t2id = [g constantWithScalar:(2.0f * inv_dtc2) dataType:MPSDataTypeFloat32];
    MPSGraphTensor *k4 = [g multiplicationWithPrimaryTensor:ft secondaryTensor:[g subtractionWithPrimaryTensor:o1 secondaryTensor:[g multiplicationWithPrimaryTensor:t2id secondaryTensor:[g squareWithTensor:dt1 name:nil] name:nil] name:nil] name:nil];
    MPSGraphTensor *k5 = [g negativeWithTensor:[g multiplicationWithPrimaryTensor:ft secondaryTensor:[g multiplicationWithPrimaryTensor:t2id secondaryTensor:[g multiplicationWithPrimaryTensor:dt1 secondaryTensor:dt2 name:nil] name:nil] name:nil] name:nil];
    MPSGraphTensor *k8 = [g multiplicationWithPrimaryTensor:ft secondaryTensor:[g subtractionWithPrimaryTensor:o1 secondaryTensor:[g multiplicationWithPrimaryTensor:t2id secondaryTensor:[g squareWithTensor:dt2 name:nil] name:nil] name:nil] name:nil];

    MPSGraphTensor *trout = [g stackTensors:@[Tn, Tt1, Tt2, Wd] axis:1 name:nil];
    MPSGraphTensor *ktout = [g stackTensors:@[k0, k1, k2, k1, k4, k5, k2, k5, k8] axis:1 name:nil];
    MPSGraphTensor *hiout = [g stackTensors:@[hn, dnew] axis:1 name:nil];

    MPSGraphTensorData *td_dl = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_in0 shape:@[@(N), @4] dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_hi = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_in1 shape:@[@(N), @2] dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_tr = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_out0 shape:@[@(N), @4] dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_kt = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_out1 shape:@[@(N), @9] dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_ho = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_out2 shape:@[@(N), @2] dataType:MPSDataTypeFloat32];
    NSDictionary *feeds = @{dl : td_dl, hi : td_hi};
    NSDictionary *res = @{trout : td_tr, ktout : td_kt, hiout : td_ho};

    const MPSGraphOptimization opts[4] = {
        MPSGraphOptimizationLevel1, MPSGraphOptimizationLevel0,
        MPSGraphOptimizationLevel1, MPSGraphOptimizationLevel0};
    const int use_ex[4] = {1, 1, 0, 0};
    for (int sl = 0; sl < 4; sl++) {
        st->mg_one[sl] = frvs_compile_step(g, feeds, res, opts[sl], use_ex[sl]);
        st->mg_ok[sl] = st->mg_one[sl] != nil ? 1 : 0;
    }
}

// ---------------------------------------------------------------------------
// Pillar 6 Apple Baselines: 2D FFT Boussinesq-Cerruti Contact (vDSP/GCD + MPSGraph)
// ---------------------------------------------------------------------------

static void frvs_fft1d_scalar(float *re, float *im, uint32_t n, int inv)
{
    for (uint32_t i = 1u, j = 0u; i < n; i++) {
        uint32_t bit = n >> 1;
        for (; j & bit; bit >>= 1) j ^= bit;
        j ^= bit;
        if (i < j) {
            float tr = re[i]; re[i] = re[j]; re[j] = tr;
            float ti = im[i]; im[i] = im[j]; im[j] = ti;
        }
    }
    double sign = inv ? 1.0 : -1.0;
    for (uint32_t len = 2u; len <= n; len <<= 1) {
        uint32_t half = len >> 1;
        double ang = sign * (2.0 * M_PI / (double)len);
        float wlr = (float)cos(ang), wli = (float)sin(ang);
        for (uint32_t i = 0u; i < n; i += len) {
            float wr = 1.0f, wi = 0.0f;
            for (uint32_t j = 0u; j < half; j++) {
                uint32_t u = i + j, v = u + half;
                float vr = re[v] * wr - im[v] * wi, vi = re[v] * wi + im[v] * wr;
                re[v] = re[u] - vr; im[v] = im[u] - vi;
                re[u] += vr; im[u] += vi;
                float nwr = wr * wlr - wi * wli, nwi = wr * wli + wi * wlr;
                wr = nwr; wi = nwi;
            }
        }
    }
    if (inv) {
        float sc = 1.0f / (float)n;
        for (uint32_t i = 0u; i < n; i++) { re[i] *= sc; im[i] *= sc; }
    }
}

static inline double frvs_love_corner(double a, double b)
{
    double t1 = a != 0.0 ? a * (log(fabs(a)) + asinh(b / fabs(a))) : 0.0;
    double t2 = b != 0.0 ? b * (log(fabs(b)) + asinh(a / fabs(b))) : 0.0;
    return t1 + t2;
}

static int frvs_build_love_khat(uint32_t nx, uint32_t ny, float dx, float dy,
                                float e_star, float *khat_out)
{
    uint32_t mx = 2u * nx, my = 2u * ny, hx = nx + 1u;
    float *br = (float *)calloc((size_t)my * mx, sizeof(float));
    float *bi = (float *)calloc((size_t)my * mx, sizeof(float));
    float *cr = (float *)malloc((size_t)my * sizeof(float));
    float *ci = (float *)malloc((size_t)my * sizeof(float));
    if (!br || !bi || !cr || !ci) { free(br); free(bi); free(cr); free(ci); return 0; }
    double fac = 1.0 / (M_PI * (double)e_star), hdx = 0.5 * (double)dx, hdy = 0.5 * (double)dy;
    for (uint32_t iy = 0u; iy < my; iy++) {
        if (iy == ny) continue;
        int32_t sy = iy < ny ? (int32_t)iy : ((int32_t)iy - (int32_t)my);
        double y = (double)sy * (double)dy, yp = y + hdy, ym = y - hdy;
        float *row = br + (size_t)iy * mx;
        for (uint32_t ix = 0u; ix < mx; ix++) {
            if (ix == nx) continue;
            int32_t sx = ix < nx ? (int32_t)ix : ((int32_t)ix - (int32_t)mx);
            double x = (double)sx * (double)dx, xp = x + hdx, xm = x - hdx;
            row[ix] = (float)(fac * (frvs_love_corner(xp, yp) - frvs_love_corner(xm, yp) -
                                     frvs_love_corner(xp, ym) + frvs_love_corner(xm, ym)));
        }
    }
    for (uint32_t iy = 0u; iy < my; iy++) frvs_fft1d_scalar(br + (size_t)iy * mx, bi + (size_t)iy * mx, mx, 0);
    for (uint32_t ix = 0u; ix < hx; ix++) {
        for (uint32_t iy = 0u; iy < my; iy++) { cr[iy] = br[(size_t)iy * mx + ix]; ci[iy] = bi[(size_t)iy * mx + ix]; }
        frvs_fft1d_scalar(cr, ci, my, 0);
        for (uint32_t iy = 0u; iy < my; iy++) khat_out[(size_t)iy * hx + ix] = cr[iy];
    }
    free(br); free(bi); free(cr); free(ci);
    return 1;
}

static void frvs_cnt_convolve(BmFrVsState *st, const float *src, float *dst,
                              int use_vdsp)
{
    const uint32_t nx = st->p_cnt.nx, ny = st->p_cnt.ny;
    const uint32_t mx = 2u * nx, my = 2u * ny, hx = nx + 1u;
    const float *khat = st->b_f1;
    float *sr = st->w0, *si = st->w1;
    dispatch_queue_t q = dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);

    if (use_vdsp) {
        // Accelerate vDSP 10-core zero-padded 2D R2C convolution (pre-allocated FFTSetup!)
        FFTSetup fx = st->vdsp_fx, fy = st->vdsp_fy;
        vDSP_Length lmx = (vDSP_Length)st->log2_mx, lmy = (vDSP_Length)st->log2_my;
        float inv_n = 1.0f / (float)((double)mx * (double)my);
        dispatch_apply(FRVS_PARTS, q, ^(size_t tid) {
            uint32_t y0 = (uint32_t)(((uint64_t)tid * ny) / FRVS_PARTS);
            uint32_t y1 = (uint32_t)(((uint64_t)(tid + 1u) * ny) / FRVS_PARTS);
            float *tr = st->w5 + tid * (size_t)mx * 4u;
            float *ti = tr + mx, *or_b = ti + mx, *oi_b = or_b + mx;
            DSPSplitComplex sc_in = {tr, ti}, sc_out = {or_b, oi_b};
            for (uint32_t iy = y0; iy < y1; iy++) {
                memcpy(tr, src + (size_t)iy * nx, nx * sizeof(float));
                memset(tr + nx, 0, nx * sizeof(float));
                memset(ti, 0, mx * sizeof(float));
                vDSP_fft_zop(fx, &sc_in, 1, &sc_out, 1, lmx, kFFTDirection_Forward);
                memcpy(sr + (size_t)iy * hx, or_b, hx * sizeof(float));
                memcpy(si + (size_t)iy * hx, oi_b, hx * sizeof(float));
            }
        });
        dispatch_apply(FRVS_PARTS, q, ^(size_t tid) {
            uint32_t x0 = (uint32_t)(((uint64_t)tid * hx) / FRVS_PARTS);
            uint32_t x1 = (uint32_t)(((uint64_t)(tid + 1u) * hx) / FRVS_PARTS);
            float *tr = st->w5 + tid * (size_t)my * 4u;
            float *ti = tr + my, *or_b = ti + my, *oi_b = or_b + my;
            DSPSplitComplex sc_in = {tr, ti}, sc_out = {or_b, oi_b};
            for (uint32_t ix = x0; ix < x1; ix++) {
                for (uint32_t iy = 0u; iy < ny; iy++) { tr[iy] = sr[(size_t)iy * hx + ix]; ti[iy] = si[(size_t)iy * hx + ix]; }
                memset(tr + ny, 0, ny * sizeof(float));
                memset(ti + ny, 0, ny * sizeof(float));
                vDSP_fft_zop(fy, &sc_in, 1, &sc_out, 1, lmy, kFFTDirection_Forward);
                for (uint32_t iy = 0u; iy < my; iy++) {
                    float kh = khat[(size_t)iy * hx + ix] * inv_n;
                    or_b[iy] *= kh; oi_b[iy] *= kh;
                }
                vDSP_fft_zop(fy, &sc_out, 1, &sc_in, 1, lmy, kFFTDirection_Inverse);
                for (uint32_t iy = 0u; iy < ny; iy++) { sr[(size_t)iy * hx + ix] = tr[iy]; si[(size_t)iy * hx + ix] = ti[iy]; }
            }
        });
        dispatch_apply(FRVS_PARTS, q, ^(size_t tid) {
            uint32_t y0 = (uint32_t)(((uint64_t)tid * ny) / FRVS_PARTS);
            uint32_t y1 = (uint32_t)(((uint64_t)(tid + 1u) * ny) / FRVS_PARTS);
            float *tr = st->w5 + tid * (size_t)mx * 4u;
            float *ti = tr + mx, *or_b = ti + mx, *oi_b = or_b + mx;
            DSPSplitComplex sc_in = {tr, ti}, sc_out = {or_b, oi_b};
            for (uint32_t iy = y0; iy < y1; iy++) {
                const float *rr = sr + (size_t)iy * hx, *ri = si + (size_t)iy * hx;
                memcpy(tr, rr, hx * sizeof(float)); memcpy(ti, ri, hx * sizeof(float));
                for (uint32_t ix = 1u; ix < nx; ix++) { tr[mx - ix] = rr[ix]; ti[mx - ix] = -ri[ix]; }
                vDSP_fft_zop(fx, &sc_in, 1, &sc_out, 1, lmx, kFFTDirection_Inverse);
                memcpy(dst + (size_t)iy * nx, or_b, nx * sizeof(float));
            }
        });
        return;
    }

    // Pure 10-core GCD radix-2 zero-padded 2D convolution
    dispatch_apply(FRVS_PARTS, q, ^(size_t tid) {
        uint32_t y0 = (uint32_t)(((uint64_t)tid * ny) / FRVS_PARTS);
        uint32_t y1 = (uint32_t)(((uint64_t)(tid + 1u) * ny) / FRVS_PARTS);
        float *tr = st->w5 + tid * (size_t)mx * 2u, *ti = tr + mx;
        for (uint32_t iy = y0; iy < y1; iy++) {
            memcpy(tr, src + (size_t)iy * nx, nx * sizeof(float));
            memset(tr + nx, 0, nx * sizeof(float)); memset(ti, 0, mx * sizeof(float));
            frvs_fft1d_scalar(tr, ti, mx, 0);
            memcpy(sr + (size_t)iy * hx, tr, hx * sizeof(float));
            memcpy(si + (size_t)iy * hx, ti, hx * sizeof(float));
        }
    });
    dispatch_apply(FRVS_PARTS, q, ^(size_t tid) {
        uint32_t x0 = (uint32_t)(((uint64_t)tid * hx) / FRVS_PARTS);
        uint32_t x1 = (uint32_t)(((uint64_t)(tid + 1u) * hx) / FRVS_PARTS);
        float *tr = st->w5 + tid * (size_t)my * 2u, *ti = tr + my;
        for (uint32_t ix = x0; ix < x1; ix++) {
            for (uint32_t iy = 0u; iy < ny; iy++) { tr[iy] = sr[(size_t)iy * hx + ix]; ti[iy] = si[(size_t)iy * hx + ix]; }
            memset(tr + ny, 0, ny * sizeof(float)); memset(ti + ny, 0, ny * sizeof(float));
            frvs_fft1d_scalar(tr, ti, my, 0);
            for (uint32_t iy = 0u; iy < my; iy++) { float kh = khat[(size_t)iy * hx + ix]; tr[iy] *= kh; ti[iy] *= kh; }
            frvs_fft1d_scalar(tr, ti, my, 1);
            for (uint32_t iy = 0u; iy < ny; iy++) { sr[(size_t)iy * hx + ix] = tr[iy]; si[(size_t)iy * hx + ix] = ti[iy]; }
        }
    });
    dispatch_apply(FRVS_PARTS, q, ^(size_t tid) {
        uint32_t y0 = (uint32_t)(((uint64_t)tid * ny) / FRVS_PARTS);
        uint32_t y1 = (uint32_t)(((uint64_t)(tid + 1u) * ny) / FRVS_PARTS);
        float *tr = st->w5 + tid * (size_t)mx * 2u, *ti = tr + mx;
        for (uint32_t iy = y0; iy < y1; iy++) {
            const float *rr = sr + (size_t)iy * hx, *ri = si + (size_t)iy * hx;
            memcpy(tr, rr, hx * sizeof(float)); memcpy(ti, ri, hx * sizeof(float));
            for (uint32_t ix = 1u; ix < nx; ix++) { tr[mx - ix] = rr[ix]; ti[mx - ix] = -ri[ix]; }
            frvs_fft1d_scalar(tr, ti, mx, 1);
            memcpy(dst + (size_t)iy * nx, tr, nx * sizeof(float));
        }
    });
}

static bm_status run_cnt_cpu_base(BmFrVsState *st, int use_vdsp)
{
    const bm_fracture_contact_params *p = &st->p_cnt;
    const uint32_t nx = p->nx, ny = p->ny;
    const size_t nn = (size_t)nx * ny;
    const double cell_a = (double)p->dx * (double)p->dy;
    const float *g0 = st->b_f0;
    float *p_io = st->b_io0, *u_out = st->b_out0, *gap_out = st->b_out1;
    float *g_v = st->w2, *t_v = st->w3, *r_v = st->w4;

    float p_uni = (float)((double)p->target_load / ((double)nn * cell_a));
    for (size_t i = 0u; i < nn; i++) { p_io[i] = p_uni; t_v[i] = 0.0f; }

    frvs_cnt_convolve(st, p_io, u_out, use_vdsp);
    double G_old = 1.0, delta_cur = 0.0;
    int need_fin = 0;

    for (uint32_t it = 0u; it < p->max_iters; it++) {
        double g_sum = 0.0; uint32_t n_pos = 0u;
        for (size_t i = 0u; i < nn; i++) {
            float gi = u_out[i] + g0[i];
            g_v[i] = gi;
            if (p_io[i] > 0.0f) { g_sum += (double)gi; n_pos++; }
        }
        delta_cur = n_pos > 0u ? (g_sum / (double)n_pos) : 0.0;
        double G = 0.0; uint32_t n_ol = 0u;
        for (size_t i = 0u; i < nn; i++) {
            float gi = g_v[i] - (float)delta_cur;
            g_v[i] = gi;
            if (p_io[i] > 0.0f) G += (double)gi * (double)gi;
            else if (gi < 0.0f) n_ol++;
        }
        double theta = (it == 0u || n_ol > 0u || G_old <= 1e-30) ? 0.0 : (G / G_old);
        if (theta > 10.0) theta = 10.0;
        G_old = G;
        for (size_t i = 0u; i < nn; i++) {
            if (p_io[i] > 0.0f || g_v[i] < 0.0f) t_v[i] = g_v[i] + (float)theta * t_v[i];
            else t_v[i] = 0.0f;
        }
        frvs_cnt_convolve(st, t_v, r_v, use_vdsp);
        double r_sum = 0.0; uint32_t r_cnt = 0u;
        for (size_t i = 0u; i < nn; i++) {
            if (p_io[i] > 0.0f || g_v[i] < 0.0f) { r_sum += (double)r_v[i]; r_cnt++; }
        }
        double r_bar = r_cnt > 0u ? (r_sum / (double)r_cnt) : 0.0;
        double num = 0.0, den = 0.0;
        for (size_t i = 0u; i < nn; i++) {
            if (p_io[i] > 0.0f || g_v[i] < 0.0f) {
                double ri = (double)r_v[i] - r_bar;
                num += (double)g_v[i] * (double)t_v[i];
                den += ri * (double)t_v[i];
            }
        }
        if (den <= 1e-30) { G_old = 1.0; continue; }
        double tau = num / den;
        int clipped = 0; double f_new = 0.0;
        for (size_t i = 0u; i < nn; i++) {
            float pn = p_io[i] - (float)tau * t_v[i];
            if (pn < 0.0f) { pn = 0.0f; clipped = 1; }
            p_io[i] = pn; f_new += (double)pn * cell_a;
        }
        double sc = f_new > 1e-30 ? ((double)p->target_load / f_new) : 1.0;
        for (size_t i = 0u; i < nn; i++) p_io[i] = (float)((double)p_io[i] * sc);
        if (clipped) {
            frvs_cnt_convolve(st, p_io, u_out, use_vdsp);
            need_fin = 0;
        } else {
            for (size_t i = 0u; i < nn; i++)
                u_out[i] = (float)(((double)u_out[i] - tau * (double)r_v[i]) * sc);
            need_fin = 1;
        }
    }
    if (need_fin) frvs_cnt_convolve(st, p_io, u_out, use_vdsp);
    double g_sum = 0.0; uint32_t n_pos = 0u;
    for (size_t i = 0u; i < nn; i++) {
        if (p_io[i] > 0.0f) { g_sum += (double)u_out[i] + (double)g0[i]; n_pos++; }
    }
    delta_cur = n_pos > 0u ? (g_sum / (double)n_pos) : 0.0;
    for (size_t i = 0u; i < nn; i++) gap_out[i] = u_out[i] + g0[i] - (float)delta_cur;
    return BM_OK;
}

static MPSGraphTensor *mg_cnt_conv2d(
    MPSGraph *g, MPSGraphTensor *src, MPSGraphTensor *khat,
    uint32_t nx, uint32_t ny)
{
    MPSGraphTensor *zp = [g padTensor:src withPaddingMode:MPSGraphPaddingModeZero
                          leftPadding:@[@0, @0] rightPadding:@[@(ny), @(nx)]
                        constantValue:0.0 name:nil];
    MPSGraphFFTDescriptor *fd_f = [MPSGraphFFTDescriptor descriptor];
    fd_f.inverse = NO; fd_f.scalingMode = MPSGraphFFTScalingModeNone;
    MPSGraphFFTDescriptor *fd_i = [MPSGraphFFTDescriptor descriptor];
    fd_i.inverse = YES; fd_i.scalingMode = MPSGraphFFTScalingModeSize;
    fd_i.roundToOddHermitean = NO;
    MPSGraphTensor *sp = [g realToHermiteanFFTWithTensor:zp axes:@[@0, @1] descriptor:fd_f name:nil];
    MPSGraphTensor *sp2 = [g multiplicationWithPrimaryTensor:sp secondaryTensor:khat name:nil];
    MPSGraphTensor *u2 = [g HermiteanToRealFFTWithTensor:sp2 axes:@[@0, @1] descriptor:fd_i name:nil];
    return [g sliceTensor:[g sliceTensor:u2 dimension:0 start:0 length:ny name:nil]
                dimension:1 start:0 length:nx name:nil];
}

static void build_cnt_mpsgraphs(BmFrVsState *st)
{
    const bm_fracture_contact_params *p = &st->p_cnt;
    const uint32_t nx = p->nx, ny = p->ny, my = 2u * ny, hx = nx + 1u;
    const size_t nn = (size_t)nx * ny;
    const float cell_a = p->dx * p->dy;
    const float p_uni = p->target_load / ((float)nn * cell_a);

    st->mg_in0 = new_frvs_sh((uint64_t)nn * 4ull);
    st->mg_in1 = new_frvs_sh((uint64_t)my * hx * 8ull);
    st->mg_out0 = new_frvs_sh((uint64_t)nn * 4ull);
    st->mg_out1 = new_frvs_sh((uint64_t)nn * 4ull);
    st->mg_out2 = new_frvs_sh((uint64_t)nn * 4ull);
    for (int i = 0; i < 6; i++) st->mg_s[i] = new_frvs_sh((uint64_t)nn * 4ull);
    st->mg_s[6] = new_frvs_sh(64ull);
    st->mg_s[7] = new_frvs_sh(64ull);
    if (!st->mg_in0 || !st->mg_in1 || !st->mg_out0 || !st->mg_out1 || !st->mg_out2) return;
    for (int i = 0; i < 8; i++) if (!st->mg_s[i]) return;
    memcpy(st->mg_in0.contents, st->b_f0, nn * 4u);
    float *kh_c = (float *)st->mg_in1.contents;
    for (size_t i = 0u; i < (size_t)my * hx; i++) {
        kh_c[2u * i] = st->b_f1[i];
        kh_c[2u * i + 1u] = 0.0f;
    }

    NSArray<NSNumber *> *sh = @[@(ny), @(nx)];
    NSArray<NSNumber *> *shk = @[@(my), @(hx)];
    NSArray<NSNumber *> *sh1 = @[@1];
    MPSGraphTensorData *td_g0 = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_in0 shape:sh dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_kh = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_in1 shape:shk dataType:MPSDataTypeComplexFloat32];
    MPSGraphTensorData *td_pA = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_s[0] shape:sh dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_pB = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_s[1] shape:sh dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_uA = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_s[2] shape:sh dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_uB = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_s[3] shape:sh dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_tA = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_s[4] shape:sh dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_tB = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_s[5] shape:sh dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_GA = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_s[6] shape:sh1 dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_GB = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_s[7] shape:sh1 dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_po = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_out0 shape:sh dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_uo = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_out1 shape:sh dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_go = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_out2 shape:sh dataType:MPSDataTypeFloat32];

    // Init: pA = p_uni, uA = K * pA, tA = 0, GA = 1.0
    MPSGraph *g_in = [MPSGraph new];
    MPSGraphTensor *in_kh = [g_in placeholderWithShape:shk dataType:MPSDataTypeComplexFloat32 name:@"kh"];
    MPSGraphTensor *in_p = [g_in constantWithScalar:p_uni shape:sh dataType:MPSDataTypeFloat32];
    MPSGraphTensor *in_u = mg_cnt_conv2d(g_in, in_p, in_kh, nx, ny);
    MPSGraphTensor *in_t = [g_in constantWithScalar:0.0f shape:sh dataType:MPSDataTypeFloat32];
    MPSGraphTensor *in_G = [g_in constantWithScalar:1.0f shape:sh1 dataType:MPSDataTypeFloat32];

    // 1 Polonsky-Keer iteration step
    MPSGraph *g_it = [MPSGraph new];
    MPSGraphTensor *it_g0 = [g_it placeholderWithShape:sh dataType:MPSDataTypeFloat32 name:@"g0"];
    MPSGraphTensor *it_kh = [g_it placeholderWithShape:shk dataType:MPSDataTypeComplexFloat32 name:@"kh"];
    MPSGraphTensor *it_p = [g_it placeholderWithShape:sh dataType:MPSDataTypeFloat32 name:@"p"];
    MPSGraphTensor *it_u = [g_it placeholderWithShape:sh dataType:MPSDataTypeFloat32 name:@"u"];
    MPSGraphTensor *it_t = [g_it placeholderWithShape:sh dataType:MPSDataTypeFloat32 name:@"t"];
    MPSGraphTensor *it_Go = [g_it placeholderWithShape:sh1 dataType:MPSDataTypeFloat32 name:@"Go"];

    MPSGraphTensor *z0 = [g_it constantWithScalar:0.0f dataType:MPSDataTypeFloat32];
    MPSGraphTensor *o1 = [g_it constantWithScalar:1.0f dataType:MPSDataTypeFloat32];
    MPSGraphTensor *eps = [g_it constantWithScalar:1e-30f dataType:MPSDataTypeFloat32];
    MPSGraphTensor *pos_m = [g_it selectWithPredicateTensor:[g_it greaterThanWithPrimaryTensor:it_p secondaryTensor:z0 name:nil] truePredicateTensor:o1 falsePredicateTensor:z0 name:nil];
    MPSGraphTensor *g_raw = [g_it additionWithPrimaryTensor:it_u secondaryTensor:it_g0 name:nil];
    MPSGraphTensor *g_sum = [g_it reductionSumWithTensor:[g_it multiplicationWithPrimaryTensor:g_raw secondaryTensor:pos_m name:nil] axes:@[@0, @1] name:nil];
    MPSGraphTensor *n_pos = [g_it maximumWithPrimaryTensor:[g_it reductionSumWithTensor:pos_m axes:@[@0, @1] name:nil] secondaryTensor:o1 name:nil];
    MPSGraphTensor *delta = [g_it divisionWithPrimaryTensor:g_sum secondaryTensor:n_pos name:nil];
    MPSGraphTensor *gv = [g_it subtractionWithPrimaryTensor:g_raw secondaryTensor:delta name:nil];
    MPSGraphTensor *G = [g_it reshapeTensor:[g_it reductionSumWithTensor:[g_it multiplicationWithPrimaryTensor:[g_it squareWithTensor:gv name:nil] secondaryTensor:pos_m name:nil] axes:@[@0, @1] name:nil] withShape:sh1 name:nil];
    MPSGraphTensor *is_ol = [g_it logicalANDWithPrimaryTensor:[g_it lessThanOrEqualToWithPrimaryTensor:it_p secondaryTensor:z0 name:nil]
                                             secondaryTensor:[g_it lessThanWithPrimaryTensor:gv secondaryTensor:z0 name:nil] name:nil];
    MPSGraphTensor *n_ol = [g_it reductionSumWithTensor:[g_it selectWithPredicateTensor:is_ol truePredicateTensor:o1 falsePredicateTensor:z0 name:nil] axes:@[@0, @1] name:nil];
    MPSGraphTensor *th_raw = [g_it clampWithTensor:[g_it divisionWithPrimaryTensor:G secondaryTensor:[g_it maximumWithPrimaryTensor:it_Go secondaryTensor:eps name:nil] name:nil]
                                    minValueTensor:z0 maxValueTensor:[g_it constantWithScalar:10.0f dataType:MPSDataTypeFloat32] name:nil];
    MPSGraphTensor *th = [g_it selectWithPredicateTensor:[g_it logicalANDWithPrimaryTensor:[g_it lessThanOrEqualToWithPrimaryTensor:n_ol secondaryTensor:z0 name:nil]
                                                                           secondaryTensor:[g_it greaterThanWithPrimaryTensor:it_Go secondaryTensor:eps name:nil] name:nil]
                                     truePredicateTensor:th_raw falsePredicateTensor:z0 name:nil];
    MPSGraphTensor *act_m = [g_it selectWithPredicateTensor:[g_it logicalORWithPrimaryTensor:[g_it greaterThanWithPrimaryTensor:it_p secondaryTensor:z0 name:nil]
                                                                             secondaryTensor:[g_it lessThanWithPrimaryTensor:gv secondaryTensor:z0 name:nil] name:nil]
                                        truePredicateTensor:o1 falsePredicateTensor:z0 name:nil];
    MPSGraphTensor *tn = [g_it multiplicationWithPrimaryTensor:[g_it additionWithPrimaryTensor:gv secondaryTensor:[g_it multiplicationWithPrimaryTensor:th secondaryTensor:it_t name:nil] name:nil]
                                               secondaryTensor:act_m name:nil];
    MPSGraphTensor *rv = mg_cnt_conv2d(g_it, tn, it_kh, nx, ny);
    MPSGraphTensor *rcnt = [g_it maximumWithPrimaryTensor:[g_it reductionSumWithTensor:act_m axes:@[@0, @1] name:nil] secondaryTensor:o1 name:nil];
    MPSGraphTensor *rbar = [g_it divisionWithPrimaryTensor:[g_it reductionSumWithTensor:[g_it multiplicationWithPrimaryTensor:rv secondaryTensor:act_m name:nil] axes:@[@0, @1] name:nil] secondaryTensor:rcnt name:nil];
    MPSGraphTensor *num = [g_it reductionSumWithTensor:[g_it multiplicationWithPrimaryTensor:[g_it multiplicationWithPrimaryTensor:gv secondaryTensor:tn name:nil] secondaryTensor:act_m name:nil] axes:@[@0, @1] name:nil];
    MPSGraphTensor *den = [g_it reductionSumWithTensor:[g_it multiplicationWithPrimaryTensor:[g_it multiplicationWithPrimaryTensor:[g_it subtractionWithPrimaryTensor:rv secondaryTensor:rbar name:nil] secondaryTensor:tn name:nil] secondaryTensor:act_m name:nil] axes:@[@0, @1] name:nil];
    MPSGraphTensor *tau = [g_it selectWithPredicateTensor:[g_it greaterThanWithPrimaryTensor:den secondaryTensor:eps name:nil]
                                      truePredicateTensor:[g_it divisionWithPrimaryTensor:num secondaryTensor:[g_it maximumWithPrimaryTensor:den secondaryTensor:eps name:nil] name:nil]
                                     falsePredicateTensor:z0 name:nil];
    MPSGraphTensor *p_raw = [g_it subtractionWithPrimaryTensor:it_p secondaryTensor:[g_it multiplicationWithPrimaryTensor:tau secondaryTensor:tn name:nil] name:nil];
    MPSGraphTensor *p_pos = [g_it maximumWithPrimaryTensor:p_raw secondaryTensor:z0 name:nil];
    MPSGraphTensor *f_new = [g_it multiplicationWithPrimaryTensor:[g_it reductionSumWithTensor:p_pos axes:@[@0, @1] name:nil] secondaryTensor:[g_it constantWithScalar:cell_a dataType:MPSDataTypeFloat32] name:nil];
    MPSGraphTensor *sc = [g_it divisionWithPrimaryTensor:[g_it constantWithScalar:p->target_load dataType:MPSDataTypeFloat32] secondaryTensor:[g_it maximumWithPrimaryTensor:f_new secondaryTensor:eps name:nil] name:nil];
    MPSGraphTensor *pn = [g_it multiplicationWithPrimaryTensor:p_pos secondaryTensor:sc name:nil];
    MPSGraphTensor *un = mg_cnt_conv2d(g_it, pn, it_kh, nx, ny);

    // Finalize: gap = u + g0 - delta_mean
    MPSGraph *g_fn = [MPSGraph new];
    MPSGraphTensor *fn_g0 = [g_fn placeholderWithShape:sh dataType:MPSDataTypeFloat32 name:@"g0"];
    MPSGraphTensor *fn_p = [g_fn placeholderWithShape:sh dataType:MPSDataTypeFloat32 name:@"p"];
    MPSGraphTensor *fn_u = [g_fn placeholderWithShape:sh dataType:MPSDataTypeFloat32 name:@"u"];
    MPSGraphTensor *fz0 = [g_fn constantWithScalar:0.0f dataType:MPSDataTypeFloat32];
    MPSGraphTensor *fo1 = [g_fn constantWithScalar:1.0f dataType:MPSDataTypeFloat32];
    MPSGraphTensor *fpm = [g_fn selectWithPredicateTensor:[g_fn greaterThanWithPrimaryTensor:fn_p secondaryTensor:fz0 name:nil] truePredicateTensor:fo1 falsePredicateTensor:fz0 name:nil];
    MPSGraphTensor *fraw = [g_fn additionWithPrimaryTensor:fn_u secondaryTensor:fn_g0 name:nil];
    MPSGraphTensor *fdel = [g_fn divisionWithPrimaryTensor:[g_fn reductionSumWithTensor:[g_fn multiplicationWithPrimaryTensor:fraw secondaryTensor:fpm name:nil] axes:@[@0, @1] name:nil]
                                           secondaryTensor:[g_fn maximumWithPrimaryTensor:[g_fn reductionSumWithTensor:fpm axes:@[@0, @1] name:nil] secondaryTensor:fo1 name:nil] name:nil];
    MPSGraphTensor *fgap = [g_fn subtractionWithPrimaryTensor:fraw secondaryTensor:fdel name:nil];
    MPSGraphTensor *fpo = [g_fn identityWithTensor:fn_p name:nil];
    MPSGraphTensor *fuo = [g_fn identityWithTensor:fn_u name:nil];

    NSDictionary *f_in = @{in_kh : td_kh};
    NSDictionary *r_in = @{in_p : td_pA, in_u : td_uA, in_t : td_tA, in_G : td_GA};
    NSDictionary *f_itA = @{it_g0 : td_g0, it_kh : td_kh, it_p : td_pA, it_u : td_uA, it_t : td_tA, it_Go : td_GA};
    NSDictionary *r_itA = @{pn : td_pB, un : td_uB, tn : td_tB, G : td_GB};
    NSDictionary *f_itB = @{it_g0 : td_g0, it_kh : td_kh, it_p : td_pB, it_u : td_uB, it_t : td_tB, it_Go : td_GB};
    NSDictionary *r_itB = @{pn : td_pA, un : td_uA, tn : td_tA, G : td_GA};
    MPSGraphTensorData *td_pf = (p->max_iters & 1u) ? td_pB : td_pA;
    MPSGraphTensorData *td_uf = (p->max_iters & 1u) ? td_uB : td_uA;
    NSDictionary *f_fn = @{fn_g0 : td_g0, fn_p : td_pf, fn_u : td_uf};
    NSDictionary *r_fn = @{fpo : td_po, fuo : td_uo, fgap : td_go};

    const MPSGraphOptimization opts[4] = {
        MPSGraphOptimizationLevel1, MPSGraphOptimizationLevel0,
        MPSGraphOptimizationLevel1, MPSGraphOptimizationLevel0};
    const int use_ex[4] = {1, 1, 0, 0};
    for (int sl = 0; sl < 4; sl++) {
        st->mg_init[sl] = frvs_compile_step(g_in, f_in, r_in, opts[sl], use_ex[sl]);
        st->mg_itA[sl] = frvs_compile_step(g_it, f_itA, r_itA, opts[sl], use_ex[sl]);
        st->mg_itB[sl] = frvs_clone_step(st->mg_itA[sl], f_itB, r_itB);
        st->mg_fin[sl] = frvs_compile_step(g_fn, f_fn, r_fn, opts[sl], use_ex[sl]);
        st->mg_ok[sl] = (st->mg_init[sl] && st->mg_itA[sl] && st->mg_itB[sl] &&
                         st->mg_fin[sl]) ? 1 : 0;
    }
}

static bm_status run_cnt_mpsg(BmFrVsState *st, int sl, int use_ev)
{
    if (!st->mg_ok[sl]) return BM_ERR_UNSUPPORTED;
    @autoreleasepool {
        MPSCommandBuffer *mcb = [MPSCommandBuffer commandBufferFromCommandQueue:g_frvs_q];
        if (mcb == nil) return BM_ERR_METAL;
        if (frvs_encode_step(mcb, st->mg_init[sl]) != BM_OK) return BM_ERR_METAL;
        for (uint32_t it = 0u; it < st->p_cnt.max_iters; it++) {
            if (frvs_encode_step(mcb, (it & 1u) ? st->mg_itB[sl] : st->mg_itA[sl]) != BM_OK)
                return BM_ERR_METAL;
        }
        if (frvs_encode_step(mcb, st->mg_fin[sl]) != BM_OK) return BM_ERR_METAL;
        return wait_cb_frvs(mcb, use_ev);
    }
}

// ---------------------------------------------------------------------------
// Dispatch, Reset, Corrupt & Verification
// ---------------------------------------------------------------------------

static void reset_side_state(BmFrVsState *st, int side, frvs_cand cand)
{
    if (st->kind == FRVS_PF) {
        size_t nn = (size_t)st->p_pf.nx * st->p_pf.ny;
        if (side == VS_OURS) {
            memcpy(st->m_io0.contents, st->init_io0, nn * 8u);
            memset(st->m_io1.contents, 0, nn * 4u);
            memset(st->m_io2.contents, 0, nn * 4u);
        } else if (!frvs_is_mpsg(cand)) {
            memcpy(st->b_io0, st->init_io0, nn * 8u);
            memset(st->b_io1, 0, nn * 4u);
            memset(st->b_io2, 0, nn * 4u);
        }
    } else if (st->kind == FRVS_PD) {
        size_t nb = (size_t)st->p_pd.n_bonds;
        if (side == VS_OURS) {
            uint32_t *al = (uint32_t *)st->m_io0.contents;
            for (size_t k = 0u; k < nb; k++) al[k] = 1u;
        } else if (!frvs_is_mpsg(cand)) {
            for (size_t k = 0u; k < nb; k++) st->b_u2[k] = 1u;
        }
    } else if (st->kind == FRVS_CZM) {
        size_t n = (size_t)st->p_czm.n_points;
        if (side == VS_OURS) {
            memset(st->m_io0.contents, 0, n * 8u);
        } else if (!frvs_is_mpsg(cand)) {
            memset(st->b_io0, 0, n * 8u);
        }
    } else if (st->kind == FRVS_CNT) {
        size_t nn = (size_t)st->p_cnt.nx * st->p_cnt.ny;
        if (side == VS_OURS) {
            memset(st->m_io0.contents, 0, nn * 4u);
        } else if (!frvs_is_mpsg(cand)) {
            memset(st->b_io0, 0, nn * 4u);
        }
    }
}

static bm_status run_ours_once(BmFrVsState *st)
{
    switch (st->kind) {
    case FRVS_PF:
        return bm_gpu_fracture_phasefield_f32(
            st->ctx, frvs_buf(st->m_in0), frvs_null_buf(), frvs_buf(st->m_io0),
            frvs_buf(st->m_io1), frvs_buf(st->m_io2), frvs_buf(st->m_out0),
            &st->p_pf, NULL);
    case FRVS_PD:
        return bm_gpu_fracture_peridyn_f32(
            st->ctx, frvs_buf(st->m_in0), frvs_buf(st->m_in1), frvs_null_buf(),
            frvs_null_buf(), frvs_buf(st->m_in2), frvs_buf(st->m_in3),
            frvs_buf(st->m_io0), frvs_buf(st->m_out0), frvs_buf(st->m_out1),
            &st->p_pd, NULL);
    case FRVS_JI:
        return bm_gpu_fracture_jintegral_f32(
            st->ctx, frvs_buf(st->m_in0), frvs_buf(st->m_in1),
            frvs_buf(st->m_in2), frvs_buf(st->m_out0), &st->p_ji, NULL);
    case FRVS_FAT:
        return bm_gpu_fracture_fatigue_f32(
            st->ctx, frvs_buf(st->m_in0), frvs_buf(st->m_in1),
            frvs_buf(st->m_in2), frvs_buf(st->m_out0), &st->p_fat, NULL);
    case FRVS_CZM:
        return bm_gpu_fracture_czm_f32(
            st->ctx, frvs_buf(st->m_in0), frvs_buf(st->m_in1),
            frvs_buf(st->m_io0), frvs_buf(st->m_out0), frvs_buf(st->m_out1),
            &st->p_czm, NULL);
    case FRVS_CNT:
        return bm_gpu_fracture_contact_f32(
            st->ctx, frvs_buf(st->m_in0), frvs_buf(st->m_io0),
            frvs_buf(st->m_out0), frvs_buf(st->m_out1), frvs_null_buf(),
            &st->p_cnt, NULL);
    }
    return BM_ERR_ARG;
}

static bm_status run_base_cand(BmFrVsState *st, frvs_cand cand)
{
    if (frvs_is_mpsg(cand)) {
        int sl = frvs_mpsg_slot(cand), ev = frvs_mpsg_ev(cand);
        if (sl < 0 || !st->mg_ok[sl]) return BM_ERR_UNSUPPORTED;
        if (st->kind == FRVS_PF) return run_pf_mpsg(st, sl, ev);
        if (st->kind == FRVS_CNT) return run_cnt_mpsg(st, sl, ev);
        @autoreleasepool {
            MPSCommandBuffer *mcb = [MPSCommandBuffer commandBufferFromCommandQueue:g_frvs_q];
            if (mcb == nil) return BM_ERR_METAL;
            if (frvs_encode_step(mcb, st->mg_one[sl]) != BM_OK) return BM_ERR_METAL;
            return wait_cb_frvs(mcb, ev);
        }
    }
    switch (st->kind) {
    case FRVS_PF:  return run_pf_cpu_base(st, cand == FC_VDSP);
    case FRVS_PD:  return run_pd_cpu_base(st, cand == FC_VFORCE);
    case FRVS_JI:  return run_ji_cpu_base(st, cand == FC_VDSP);
    case FRVS_FAT: return run_fat_cpu_base(st, cand == FC_VFORCE);
    case FRVS_CZM: return run_czm_cpu_base(st, cand == FC_VFORCE);
    case FRVS_CNT: return run_cnt_cpu_base(st, cand == FC_VDSP);
    }
    return BM_ERR_ARG;
}

static void corrupt_side(BmFrVsState *st, int side, frvs_cand cand)
{
    if (side == VS_OURS) {
        ((float *)st->m_out0.contents)[0] = NAN;
    } else if (frvs_is_mpsg(cand)) {
        ((float *)st->mg_out0.contents)[0] = NAN;
    } else {
        st->b_out0[0] = NAN;
    }
}

static int verify_side(BmFrVsState *st, int side, frvs_cand cand,
                       const float *ref0, const float *ref1,
                       char *chk, size_t chk_sz)
{
    int is_mg = (side == VS_BASE && frvs_is_mpsg(cand));
    double err0 = 0.0, err1 = 0.0, tol = 1e-3;
    if (st->kind == FRVS_PF) {
        size_t nn = (size_t)st->p_pf.nx * st->p_pf.ny;
        if (is_mg) {
            // MPSGraph stress_out is [4, ny, nx] planar; compare against interleaved ref0 [nn, 4]
            const float *p = (const float *)st->mg_out0.contents;
            double num = 0.0, den = 0.0;
            for (size_t i = 0u; i < nn; i++) {
                for (int c = 0; c < 4; c++) {
                    float v = p[(size_t)c * nn + i], rv = ref0[4u * i + (size_t)c];
                    if (!isfinite(v) || !isfinite(rv)) { num = INFINITY; break; }
                    double df = (double)v - (double)rv;
                    num += df * df; den += (double)rv * (double)rv;
                }
            }
            err0 = den > 1e-24 ? sqrt(num / den) : sqrt(num);
        } else {
            const float *p = (side == VS_OURS) ? (const float *)st->m_out0.contents : st->b_out0;
            err0 = frvs_rel_l2(p, ref0, nn * 4u);
        }
        tol = 5e-3;
    } else if (st->kind == FRVS_PD) {
        size_t n = (size_t)st->p_pd.n_particles;
        const float *p0 = (side == VS_OURS) ? (const float *)st->m_out0.contents
                                            : (is_mg ? (const float *)st->mg_out0.contents : st->b_out0);
        const float *p1 = (side == VS_OURS) ? (const float *)st->m_out1.contents
                                            : (is_mg ? (const float *)st->mg_out1.contents : st->b_out1);
        err0 = frvs_rel_l2(p0, ref0, n * 4u);
        err1 = frvs_rel_l2(p1, ref1, n);
        tol = 1e-3;
    } else if (st->kind == FRVS_JI) {
        size_t cnt = (size_t)st->p_ji.n_fronts * st->p_ji.n_rings * 8u;
        const float *p0 = (side == VS_OURS) ? (const float *)st->m_out0.contents
                                            : (is_mg ? (const float *)st->mg_out0.contents : st->b_out0);
        err0 = frvs_rel_l2(p0, ref0, cnt);
        tol = 1e-3;
    } else if (st->kind == FRVS_FAT) {
        size_t cnt = (size_t)st->p_fat.n_comps * 4u;
        const float *p0 = (side == VS_OURS) ? (const float *)st->m_out0.contents : st->b_out0;
        err0 = frvs_rel_l2(p0, ref0, cnt);
        tol = 5e-3;
    } else if (st->kind == FRVS_CZM) {
        size_t n = (size_t)st->p_czm.n_points;
        const float *p0 = (side == VS_OURS) ? (const float *)st->m_out0.contents
                                            : (is_mg ? (const float *)st->mg_out0.contents : st->b_out0);
        const float *p1 = (side == VS_OURS) ? (const float *)st->m_out1.contents
                                            : (is_mg ? (const float *)st->mg_out1.contents : st->b_out1);
        err0 = frvs_rel_l2(p0, ref0, n * 4u);
        err1 = frvs_rel_l2(p1, ref1, n * 9u);
        tol = 1e-3;
    } else {
        size_t nn = (size_t)st->p_cnt.nx * st->p_cnt.ny;
        const float *p0 = (side == VS_OURS) ? (const float *)st->m_io0.contents
                                            : (is_mg ? (const float *)st->mg_out0.contents : st->b_io0);
        const float *p1 = (side == VS_OURS) ? (const float *)st->m_out0.contents
                                            : (is_mg ? (const float *)st->mg_out1.contents : st->b_out0);
        // Note: on --corrupt ours, corrupt_side sets m_out0[0]=NaN so err1 catches it!
        // On --corrupt base (non-mg), b_out0[0]=NaN so err1 catches it!
        // On --corrupt base (mg), mg_out0[0]=NaN so err0 catches it!
        err0 = frvs_rel_l2(p0, ref0, nn);
        err1 = frvs_rel_l2(p1, ref1, nn);
        tol = 5e-3;
    }
    int pass = isfinite(err0) && isfinite(err1) && err0 <= tol && err1 <= tol;
    snprintf(chk, chk_sz, "rel_l2=%.3g/%.3g (tol %.1g) %s", err0, err1, tol,
             pass ? "ok" : "FAIL");
    return pass;
}

static bm_status fr_vs_sample(void *ptr, int side, uint32_t calls, uint64_t *ns)
{
    BmFrVsState *st = (__bridge BmFrVsState *)ptr;
    const uint64_t t0 = bm_cpu_now_ns();
    for (uint32_t c = 0u; c < calls; c++) {
        bm_status ms = (side == VS_OURS) ? run_ours_once(st)
                                         : run_base_cand(st, st->base_cand);
        if (ms != BM_OK) return ms;
    }
    *ns = bm_cpu_now_ns() - t0;
    // Restore stateful initial buffers AFTER timing (so --cold sleeps cleanly before next t0).
    reset_side_state(st, side, st->base_cand);
    return BM_OK;
}

static void fr_vs_release(void *ptr)
{
    if (ptr != NULL) {
        BmFrVsState *st = (__bridge_transfer BmFrVsState *)ptr;
        (void)st;
    }
}

static uint32_t frvs_is_pow2(uint32_t x) { return x > 0u && (x & (x - 1u)) == 0u; }

bm_status vs_fracture_prepare(const vs_request *request, vs_pair *pair,
                              char *message, size_t message_size)
{
    if (request == NULL || pair == NULL || request->name == NULL) {
        snprintf(message, message_size, "invalid fracture vs request");
        return BM_ERR_ARG;
    }
    memset(pair, 0, sizeof *pair);
    bm_status ms = open_frvs_metal(message, message_size);
    if (ms != BM_OK) return ms;

    frvs_case kind;
    bm_fracture_mode ours_mode;
    int req_dims = 2;
    if (strcmp(request->name, "gpu.fracture.phasefield.f32") == 0) {
        kind = FRVS_PF; ours_mode = BM_FRACTURE_GPU; req_dims = 3;
    } else if (strcmp(request->name, "fracture.hetero.peridyn.f32") == 0) {
        kind = FRVS_PD; ours_mode = BM_FRACTURE_HETERO; req_dims = 2;
    } else if (strcmp(request->name, "fracture.hetero.jintegral.f32") == 0) {
        kind = FRVS_JI; ours_mode = BM_FRACTURE_HETERO; req_dims = 2;
    } else if (strcmp(request->name, "fracture.hetero.fatigue.f32") == 0) {
        kind = FRVS_FAT; ours_mode = BM_FRACTURE_HETERO; req_dims = 2;
    } else if (strcmp(request->name, "fracture.hetero.czm.f32") == 0) {
        kind = FRVS_CZM; ours_mode = BM_FRACTURE_HETERO; req_dims = 1;
    } else if (strcmp(request->name, "gpu.fracture.contact.f32") == 0) {
        kind = FRVS_CNT; ours_mode = BM_FRACTURE_GPU; req_dims = 3;
    } else {
        snprintf(message, message_size, "unknown fracture vs case %s", request->name);
        return BM_ERR_ARG;
    }
    if (request->dim_count != req_dims) {
        snprintf(message, message_size, "%s expects %d dims, got %d",
                 request->name, req_dims, request->dim_count);
        return BM_ERR_ARG;
    }
    for (int d = 0; d < req_dims; d++) {
        if (request->dims[d] == 0ull ||
            request->dims[d] > (uint64_t)(UINT32_MAX - 1u)) {
            snprintf(message, message_size, "dim[%d] out of range", d);
            return BM_ERR_RANGE;
        }
    }

    @autoreleasepool {
        BmFrVsState *st = [BmFrVsState new];
        if (st == nil) {
            snprintf(message, message_size, "out of memory");
            return BM_ERR_MEMORY;
        }
        st->kind = kind;
        ms = bm_gpu_fracture_create((__bridge void *)g_frvs_dev,
                                    (__bridge void *)g_frvs_q, ours_mode,
                                    &st->ctx, message, message_size);
        if (ms != BM_OK) return ms;

        uint64_t seed = 0x5193F4AC705E1234ull;
        float *ref0 = NULL, *ref1 = NULL;
        double bytes = 0.0, flops = 0.0;
        frvs_cand cands[12];
        int ncands = 0;

        if (kind == FRVS_PF) {
            uint32_t nx = (uint32_t)request->dims[0];
            uint32_t ny = (uint32_t)request->dims[1];
            uint32_t iters = (uint32_t)request->dims[2];
            if (nx < BM_FRACTURE_PF_MIN_N || ny < BM_FRACTURE_PF_MIN_N ||
                nx > BM_FRACTURE_PF_MAX_N || ny > BM_FRACTURE_PF_MAX_N ||
                iters < 2u || iters > BM_FRACTURE_PF_MAX_ITERS) {
                snprintf(message, message_size, "phasefield dims out of limits");
                return BM_ERR_RANGE;
            }
            uint64_t nn = (uint64_t)nx * ny;
            if (nn * 256ull > FRVS_MAX_MEM_BYTES) {
                snprintf(message, message_size, "phasefield exceeds 6 GiB cap");
                return BM_ERR_RANGE;
            }
            uint32_t di = iters / 2u, dmi = iters - di;
            st->p_pf = (bm_fracture_phasefield_params){
                nx, ny, 1.0f / (float)(nx - 1u), 1.0f / (float)(ny - 1u),
                100.0f, 0.25f, 1.0f, 4.0f / (float)(nx - 1u), 1e-6f,
                BM_FRACTURE_PF_AT2, 1u, di, dmi, 1e-6f, 0u,
                BM_FRACTURE_PF_FLAG_PLANE_STRESS | BM_FRACTURE_PF_FLAG_FIXED_ITERS};
            size_t ne = (size_t)(nx - 1u) * (ny - 1u);
            st->b_u0 = (uint32_t *)calloc((size_t)nn, sizeof(uint32_t));
            st->init_io0 = (float *)calloc((size_t)nn * 2u, sizeof(float));
            st->b_io0 = (float *)calloc((size_t)nn * 2u, sizeof(float));
            st->b_io1 = (float *)calloc((size_t)nn, sizeof(float));
            st->b_io2 = (float *)calloc((size_t)nn, sizeof(float));
            st->b_out0 = (float *)calloc((size_t)nn * 4u, sizeof(float));
            st->w0 = (float *)malloc(ne * sizeof(frvs_pf_em));
            st->w1 = (float *)malloc((size_t)nn * 8u);
            st->w2 = (float *)malloc((size_t)nn * 8u);
            st->w3 = (float *)malloc((size_t)nn * 8u);
            st->w4 = (float *)malloc((size_t)nn * 8u);
            st->w5 = (float *)malloc((size_t)nn * 8u);
            st->w6 = (float *)malloc((size_t)nn * 4u);
            st->w7 = (float *)malloc((size_t)nn * 4u);
            st->w_act = (uint8_t *)malloc((size_t)nn);
            st->m_in0 = new_frvs_sh(nn * 4ull);
            st->m_io0 = new_frvs_sh(nn * 8ull);
            st->m_io1 = new_frvs_sh(nn * 4ull);
            st->m_io2 = new_frvs_sh(nn * 4ull);
            st->m_out0 = new_frvs_sh(nn * 16ull);
            if (!st->b_u0 || !st->init_io0 || !st->b_io0 || !st->b_io1 ||
                !st->b_io2 || !st->b_out0 || !st->w0 || !st->w1 || !st->w2 ||
                !st->w3 || !st->w4 || !st->w5 || !st->w6 || !st->w7 ||
                !st->w_act || !st->m_in0 || !st->m_io0 || !st->m_io1 ||
                !st->m_io2 || !st->m_out0) {
                snprintf(message, message_size, "out of memory");
                return BM_ERR_MEMORY;
            }
            for (uint32_t iy = 0u; iy < ny; iy++) {
                st->b_u0[(size_t)iy * nx] = 3u;
                st->b_u0[(size_t)iy * nx + (nx - 1u)] = 3u;
                st->init_io0[2u * ((size_t)iy * nx + (nx - 1u))] = 0.08f;
            }
            memcpy(st->m_in0.contents, st->b_u0, (size_t)nn * 4u);
            reset_side_state(st, VS_OURS, FC_GCD10);
            reset_side_state(st, VS_BASE, FC_GCD10);
            build_pf_mpsgraphs(st);

            ref0 = (float *)calloc((size_t)nn * 4u, sizeof(float));
            float *ru = (float *)malloc((size_t)nn * 8u);
            float *rd = (float *)calloc((size_t)nn, sizeof(float));
            float *rh = (float *)calloc((size_t)nn, sizeof(float));
            if (!ref0 || !ru || !rd || !rh) {
                free(ref0); free(ru); free(rd); free(rh);
                snprintf(message, message_size, "out of memory");
                return BM_ERR_MEMORY;
            }
            memcpy(ru, st->init_io0, (size_t)nn * 8u);
            ms = bm_cpu_fracture_phasefield_f32(st->b_u0, NULL, ru, rd, rh,
                                                ref0, &st->p_pf, NULL);
            free(ru); free(rd); free(rh);
            if (ms != BM_OK) {
                free(ref0);
                snprintf(message, message_size, "pf cpu ref failed (%d)", (int)ms);
                return ms;
            }
            bytes = (double)(nn * 40ull * (uint64_t)(iters + 2u));
            flops = (double)nn * ((double)di * 320.0 + (double)dmi * 36.0 + 180.0);
            cands[ncands++] = FC_VDSP; cands[ncands++] = FC_GCD10;
            cands[ncands++] = FC_MG_EX1; cands[ncands++] = FC_MG_EX1_EV;
            cands[ncands++] = FC_MG_EX0; cands[ncands++] = FC_MG_EX0_EV;
            cands[ncands++] = FC_MG_L1;  cands[ncands++] = FC_MG_L1_EV;
            cands[ncands++] = FC_MG_L0;  cands[ncands++] = FC_MG_L0_EV;
        } else if (kind == FRVS_PD) {
            uint32_t N = (uint32_t)request->dims[0];
            uint32_t K = (uint32_t)request->dims[1];
            if (N < 64u || N > BM_FRACTURE_PD_MAX_PARTICLES || K < 2u ||
                K >= N || (uint64_t)N * K > BM_FRACTURE_PD_MAX_BONDS) {
                snprintf(message, message_size, "peridyn dims out of limits");
                return BM_ERR_RANGE;
            }
            uint32_t nb = N * K;
            if ((uint64_t)nb * 24ull + (uint64_t)N * 128ull > FRVS_MAX_MEM_BYTES) {
                snprintf(message, message_size, "peridyn exceeds 6 GiB cap");
                return BM_ERR_RANGE;
            }
            st->pd_avg_bonds = K;
            st->p_pd = (bm_fracture_peridyn_params){
                N, nb, 3u, BM_FRACTURE_PD_OSB, 100.0f, 0.3f, 0.5f, 1.0f, 0.04f,
                1.0f, 1e-4f, 0.0f, 0u, 0u, 0u};
            st->b_f0 = (float *)malloc((size_t)N * 16u);
            st->b_f1 = (float *)malloc((size_t)N * 16u);
            st->b_u0 = (uint32_t *)malloc(((size_t)N + 1u) * 4u);
            st->b_u1 = (uint32_t *)malloc((size_t)nb * 4u);
            st->b_u2 = (uint32_t *)malloc((size_t)nb * 4u);
            st->b_out0 = (float *)malloc((size_t)N * 16u);
            st->b_out1 = (float *)malloc((size_t)N * 4u);
            st->w0 = (float *)malloc((size_t)N * 4u);
            st->w1 = (float *)malloc((size_t)N * 4u);
            st->w2 = (float *)malloc((size_t)FRVS_PARTS * K * 16u);
            st->m_in0 = new_frvs_sh((uint64_t)N * 16ull);
            st->m_in1 = new_frvs_sh((uint64_t)N * 16ull);
            st->m_in2 = new_frvs_sh(((uint64_t)N + 1ull) * 4ull);
            st->m_in3 = new_frvs_sh((uint64_t)nb * 4ull);
            st->m_io0 = new_frvs_sh((uint64_t)nb * 4ull);
            st->m_out0 = new_frvs_sh((uint64_t)N * 16ull);
            st->m_out1 = new_frvs_sh((uint64_t)N * 4ull);
            if (!st->b_f0 || !st->b_f1 || !st->b_u0 || !st->b_u1 || !st->b_u2 ||
                !st->b_out0 || !st->b_out1 || !st->w0 || !st->w1 || !st->w2 ||
                !st->m_in0 || !st->m_in1 || !st->m_in2 || !st->m_in3 ||
                !st->m_io0 || !st->m_out0 || !st->m_out1) {
                snprintf(message, message_size, "out of memory");
                return BM_ERR_MEMORY;
            }
            uint32_t gx = (uint32_t)cbrt((double)N);
            if (gx < 4u) gx = 4u;
            uint32_t gy = gx;
            for (uint32_t i = 0u; i < N; i++) {
                float x = (float)(i % gx) * 0.1f;
                float y = (float)((i / gx) % gy) * 0.1f;
                float z = (float)(i / (gx * gy)) * 0.1f;
                st->b_f0[4u * i + 0u] = x; st->b_f0[4u * i + 1u] = y;
                st->b_f0[4u * i + 2u] = z; st->b_f0[4u * i + 3u] = 0.001f;
                st->b_f1[4u * i + 0u] = 0.012f * x + 0.003f * y;
                st->b_f1[4u * i + 1u] = -0.006f * y + 0.002f * z;
                st->b_f1[4u * i + 2u] = 0.008f * z;
                st->b_f1[4u * i + 3u] = 0.0f;
                st->b_u0[i] = i * K;
                uint32_t half_k = K / 2u;
                for (uint32_t b = 0u; b < K; b++) {
                    int32_t off = (b < half_k) ? -((int32_t)(half_k - b))
                                               : ((int32_t)(b - half_k + 1u));
                    int64_t j = ((int64_t)i + off) % (int64_t)N;
                    if (j < 0) j += (int64_t)N;
                    st->b_u1[(size_t)i * K + b] = (uint32_t)j;
                }
            }
            st->b_u0[N] = nb;
            memcpy(st->m_in0.contents, st->b_f0, (size_t)N * 16u);
            memcpy(st->m_in1.contents, st->b_f1, (size_t)N * 16u);
            memcpy(st->m_in2.contents, st->b_u0, ((size_t)N + 1u) * 4u);
            memcpy(st->m_in3.contents, st->b_u1, (size_t)nb * 4u);
            reset_side_state(st, VS_OURS, FC_GCD10);
            reset_side_state(st, VS_BASE, FC_GCD10);
            build_pd_mpsgraphs(st);

            ref0 = (float *)malloc((size_t)N * 16u);
            ref1 = (float *)malloc((size_t)N * 4u);
            uint32_t *ral = (uint32_t *)malloc((size_t)nb * 4u);
            if (!ref0 || !ref1 || !ral) {
                free(ref0); free(ref1); free(ral);
                snprintf(message, message_size, "out of memory");
                return BM_ERR_MEMORY;
            }
            for (size_t k = 0u; k < nb; k++) ral[k] = 1u;
            ms = bm_cpu_fracture_peridyn_f32(st->b_f0, st->b_f1, NULL, NULL,
                                             st->b_u0, st->b_u1, ral, ref0,
                                             ref1, &st->p_pd, NULL);
            free(ral);
            if (ms != BM_OK) {
                free(ref0); free(ref1);
                snprintf(message, message_size, "pd cpu ref failed (%d)", (int)ms);
                return ms;
            }
            bytes = (double)((uint64_t)N * 60ull + (uint64_t)nb * 12ull);
            flops = (double)nb * 74.0;
            cands[ncands++] = FC_VFORCE; cands[ncands++] = FC_GCD10;
            cands[ncands++] = FC_MG_EX1; cands[ncands++] = FC_MG_EX1_EV;
            cands[ncands++] = FC_MG_EX0; cands[ncands++] = FC_MG_EX0_EV;
            cands[ncands++] = FC_MG_L1;  cands[ncands++] = FC_MG_L1_EV;
            cands[ncands++] = FC_MG_L0;  cands[ncands++] = FC_MG_L0_EV;
        } else if (kind == FRVS_JI) {
            uint32_t nf = (uint32_t)request->dims[0];
            uint32_t npts = (uint32_t)request->dims[1];
            uint32_t nr_rings = 3u;
            if (nf > BM_FRACTURE_JI_MAX_FRONTS || npts < 8u ||
                npts > BM_FRACTURE_JI_MAX_PTS) {
                snprintf(message, message_size, "jintegral dims out of limits");
                return BM_ERR_RANGE;
            }
            if ((uint64_t)nf * npts * 96ull > FRVS_MAX_MEM_BYTES) {
                snprintf(message, message_size, "jintegral exceeds 6 GiB cap");
                return BM_ERR_RANGE;
            }
            st->p_ji = (bm_fracture_jintegral_params){
                nf, npts, nr_rings, 210e3f, 0.3f, 0u,
                BM_FRACTURE_JI_FLAG_SHARED_PTS};
            st->b_f0 = (float *)calloc((size_t)npts * 4u, sizeof(float));
            st->b_f1 = (float *)calloc((size_t)nf * npts * 8u, sizeof(float));
            st->b_f2 = (float *)malloc((size_t)nr_rings * 8u);
            st->b_out0 = (float *)malloc((size_t)nf * nr_rings * 32u);
            st->w0 = (float *)malloc((size_t)npts * 8u * sizeof(float));
            st->w1 = (float *)malloc((size_t)npts * 2u * sizeof(float));
            st->m_in0 = new_frvs_sh((uint64_t)npts * 16ull);
            st->m_in1 = new_frvs_sh((uint64_t)nf * npts * 32ull);
            st->m_in2 = new_frvs_sh((uint64_t)nr_rings * 8ull);
            st->m_out0 = new_frvs_sh((uint64_t)nf * nr_rings * 32ull);
            if (!st->b_f0 || !st->b_f1 || !st->b_f2 || !st->b_out0 ||
                !st->w0 || !st->w1 || !st->m_in0 || !st->m_in1 || !st->m_in2 ||
                !st->m_out0) {
                snprintf(message, message_size, "out of memory");
                return BM_ERR_MEMORY;
            }
            st->b_f2[0] = 0.25f; st->b_f2[1] = 0.55f;
            st->b_f2[2] = 0.55f; st->b_f2[3] = 0.85f;
            st->b_f2[4] = 0.85f; st->b_f2[5] = 1.15f;
            uint32_t nr = 16u;
            while (nr > 1u && (npts % nr) != 0u) nr--;
            uint32_t nth = npts / nr;
            double dr = 1.0 / (double)nr, dth = (2.0 * M_PI) / (double)nth;
            double mu = 210e3 / (2.0 * 1.3), kap = 3.0 - 4.0 * 0.3;
            for (uint32_t ir = 0u; ir < nr; ir++) {
                double r = 0.2 + ((double)ir + 0.5) * dr;
                for (uint32_t it = 0u; it < nth; it++) {
                    size_t idx = (size_t)ir * nth + it;
                    double th = -M_PI + ((double)it + 0.5) * dth;
                    st->b_f0[4u * idx] = (float)(r * cos(th));
                    st->b_f0[4u * idx + 1u] = (float)(r * sin(th));
                    st->b_f0[4u * idx + 2u] = (float)(r * dr * dth);
                }
            }
            for (uint32_t f = 0u; f < nf; f++) {
                double KI = 10.0 + 0.02 * (double)f;
                double KII = -4.0 + 0.01 * (double)(f & 63u);
                double KIII = 5.0 + 0.01 * (double)(f & 31u);
                float *gf = st->b_f1 + (size_t)f * npts * 8u;
                for (uint32_t i = 0u; i < npts; i++) {
                    double x = st->b_f0[4u * i], y = st->b_f0[4u * i + 1u];
                    double r = hypot(x, y), th = atan2(y, x);
                    double ct = x / r, st_t = y / r, ch = cos(0.5 * th), sh = sin(0.5 * th);
                    double fac = 1.0 / (2.0 * mu * sqrt(2.0 * M_PI * r));
                    double ck1 = kap - ct, ck2a = kap + 2.0 + ct, ck2b = kap - 2.0 + ct;
                    double dur1 = 0.5 * fac * ch * ck1, dut1 = fac * (-0.5 * sh * ck1 + ch * st_t);
                    double dvr1 = 0.5 * fac * sh * ck1, dvt1 = fac * (0.5 * ch * ck1 + sh * st_t);
                    double dur2 = 0.5 * fac * sh * ck2a, dut2 = fac * (0.5 * ch * ck2a - sh * st_t);
                    double dvr2 = -0.5 * fac * ch * ck2b, dvt2 = -fac * (-0.5 * sh * ck2b - ch * st_t);
                    double f3 = 1.0 / (mu * sqrt(2.0 * M_PI * r));
                    gf[8u * i + 0u] = (float)(KI * (ct * dur1 - st_t * dut1) + KII * (ct * dur2 - st_t * dut2));
                    gf[8u * i + 1u] = (float)(KI * (st_t * dur1 + ct * dut1) + KII * (st_t * dur2 + ct * dut2));
                    gf[8u * i + 2u] = (float)(KI * (ct * dvr1 - st_t * dvt1) + KII * (ct * dvr2 - st_t * dvt2));
                    gf[8u * i + 3u] = (float)(KI * (st_t * dvr1 + ct * dvt1) + KII * (st_t * dvr2 + ct * dvt2));
                    gf[8u * i + 4u] = (float)(-KIII * f3 * sh);
                    gf[8u * i + 5u] = (float)(KIII * f3 * ch);
                }
            }
            memcpy(st->m_in0.contents, st->b_f0, (size_t)npts * 16u);
            memcpy(st->m_in1.contents, st->b_f1, (size_t)nf * npts * 32u);
            memcpy(st->m_in2.contents, st->b_f2, (size_t)nr_rings * 8u);
            build_ji_mpsgraphs(st);

            ref0 = (float *)malloc((size_t)nf * nr_rings * 32u);
            if (!ref0) { snprintf(message, message_size, "out of memory"); return BM_ERR_MEMORY; }
            ms = bm_cpu_fracture_jintegral_f32(st->b_f0, st->b_f1, st->b_f2,
                                               ref0, &st->p_ji, NULL);
            if (ms != BM_OK) {
                free(ref0);
                snprintf(message, message_size, "ji cpu ref failed (%d)", (int)ms);
                return ms;
            }
            bytes = (double)((uint64_t)nf * npts * 32ull + (uint64_t)nf * nr_rings * 32ull);
            flops = (double)nf * (double)npts * (double)nr_rings * 190.0;
            cands[ncands++] = FC_VDSP; cands[ncands++] = FC_GCD10;
            cands[ncands++] = FC_MG_EX1; cands[ncands++] = FC_MG_EX1_EV;
            cands[ncands++] = FC_MG_EX0; cands[ncands++] = FC_MG_EX0_EV;
            cands[ncands++] = FC_MG_L1;  cands[ncands++] = FC_MG_L1_EV;
            cands[ncands++] = FC_MG_L0;  cands[ncands++] = FC_MG_L0_EV;
        } else if (kind == FRVS_FAT) {
            uint32_t B = (uint32_t)request->dims[0];
            uint32_t nb = (uint32_t)request->dims[1];
            if (B > BM_FRACTURE_FAT_MAX_COMPS || nb > BM_FRACTURE_FAT_MAX_BLOCKS) {
                snprintf(message, message_size, "fatigue dims out of limits");
                return BM_ERR_RANGE;
            }
            st->p_fat = (bm_fracture_fatigue_params){
                B, nb, BM_FRACTURE_FATIGUE_NASGRO, BM_FRACTURE_GEOM_CONST,
                4u, 0u,
                BM_FRACTURE_FAT_FLAG_SHARED_SPECTRUM | BM_FRACTURE_FAT_FLAG_WHEELER};
            st->b_f0 = (float *)malloc((size_t)B * 32u);
            st->b_f1 = (float *)malloc((size_t)B * 16u);
            st->b_f2 = (float *)malloc((size_t)nb * 16u);
            st->b_out0 = (float *)malloc((size_t)B * 16u);
            st->w0 = (float *)malloc((size_t)FRVS_PARTS * 256u * 18u * sizeof(float));
            st->m_in0 = new_frvs_sh((uint64_t)B * 32ull);
            st->m_in1 = new_frvs_sh((uint64_t)B * 16ull);
            st->m_in2 = new_frvs_sh((uint64_t)nb * 16ull);
            st->m_out0 = new_frvs_sh((uint64_t)B * 16ull);
            if (!st->b_f0 || !st->b_f1 || !st->b_f2 || !st->b_out0 || !st->w0 ||
                !st->m_in0 || !st->m_in1 || !st->m_in2 || !st->m_out0) {
                snprintf(message, message_size, "out of memory");
                return BM_ERR_MEMORY;
            }
            for (uint32_t i = 0u; i < B; i++) {
                float u = frvs_u01(&seed);
                st->b_f0[8u * i + 0u] = 0.0015f + 0.0015f * u;
                st->b_f0[8u * i + 1u] = 0.030f;
                st->b_f0[8u * i + 2u] = 1.2e-11f * (0.8f + 0.4f * frvs_u01(&seed));
                st->b_f0[8u * i + 3u] = 2.8f + 0.4f * frvs_u01(&seed);
                st->b_f0[8u * i + 4u] = 75.0f + 15.0f * frvs_u01(&seed);
                st->b_f0[8u * i + 5u] = 2.5f;
                st->b_f0[8u * i + 6u] = 1.12f;
                st->b_f0[8u * i + 7u] = 0.5f;
                st->b_f1[4u * i + 0u] = 0.5f; st->b_f1[4u * i + 1u] = 0.5f;
                st->b_f1[4u * i + 2u] = 0.3f; st->b_f1[4u * i + 3u] = 1.5f;
            }
            for (uint32_t k = 0u; k < nb; k++) {
                st->b_f2[4u * k + 0u] = (k % 16u == 0u) ? 165.0f : 105.0f;
                st->b_f2[4u * k + 1u] = 0.1f;
                st->b_f2[4u * k + 2u] = 2500.0f;
                st->b_f2[4u * k + 3u] = 380.0f;
            }
            memcpy(st->m_in0.contents, st->b_f0, (size_t)B * 32u);
            memcpy(st->m_in1.contents, st->b_f1, (size_t)B * 16u);
            memcpy(st->m_in2.contents, st->b_f2, (size_t)nb * 16u);

            ref0 = (float *)malloc((size_t)B * 16u);
            if (!ref0) { snprintf(message, message_size, "out of memory"); return BM_ERR_MEMORY; }
            ms = bm_cpu_fracture_fatigue_f32(st->b_f0, st->b_f1, st->b_f2, ref0,
                                             &st->p_fat, NULL);
            if (ms != BM_OK) {
                free(ref0);
                snprintf(message, message_size, "fat cpu ref failed (%d)", (int)ms);
                return ms;
            }
            bytes = (double)((uint64_t)B * 64ull + (uint64_t)nb * 16ull);
            flops = (double)B * (double)nb * 4.0 * 4.0 * 48.0;
            cands[ncands++] = FC_VFORCE;
            cands[ncands++] = FC_GCD10;
        } else if (kind == FRVS_CZM) {
            uint32_t N = (uint32_t)request->dims[0];
            if (N > BM_FRACTURE_CZM_MAX_POINTS) {
                snprintf(message, message_size, "czm dims out of limits");
                return BM_ERR_RANGE;
            }
            if ((uint64_t)N * 240ull > FRVS_MAX_MEM_BYTES) {
                snprintf(message, message_size, "czm exceeds 6 GiB cap");
                return BM_ERR_RANGE;
            }
            st->p_czm = (bm_fracture_czm_params){
                N, BM_FRACTURE_CZM_XU_NEEDLEMAN, 0u,
                BM_FRACTURE_CZM_FLAG_SHARED_MAT};
            st->b_f0 = (float *)malloc((size_t)N * 16u);
            st->b_f1 = (float *)malloc(32u);
            st->b_io0 = (float *)calloc((size_t)N * 2u, sizeof(float));
            st->b_out0 = (float *)malloc((size_t)N * 16u);
            st->b_out1 = (float *)malloc((size_t)N * 36u);
            st->w0 = (float *)malloc((size_t)FRVS_PARTS * 512u * 4u * sizeof(float));
            st->m_in0 = new_frvs_sh((uint64_t)N * 16ull);
            st->m_in1 = new_frvs_sh(64ull);
            st->m_io0 = new_frvs_sh((uint64_t)N * 8ull);
            st->m_out0 = new_frvs_sh((uint64_t)N * 16ull);
            st->m_out1 = new_frvs_sh((uint64_t)N * 36ull);
            if (!st->b_f0 || !st->b_f1 || !st->b_io0 || !st->b_out0 ||
                !st->b_out1 || !st->w0 || !st->m_in0 || !st->m_in1 ||
                !st->m_io0 || !st->m_out0 || !st->m_out1) {
                snprintf(message, message_size, "out of memory");
                return BM_ERR_MEMORY;
            }
            float mat[8] = {50.0f, 40.0f, 0.5f, 1.2f, 1e5f, 8e4f, 1.5f, 5e5f};
            memcpy(st->b_f1, mat, sizeof mat);
            for (uint32_t i = 0u; i < N; i++) {
                st->b_f0[4u * i + 0u] = -0.002f + 0.015f * frvs_u01(&seed);
                st->b_f0[4u * i + 1u] = 0.012f * (frvs_u01(&seed) - 0.5f);
                st->b_f0[4u * i + 2u] = 0.012f * (frvs_u01(&seed) - 0.5f);
                st->b_f0[4u * i + 3u] = 0.0f;
            }
            memcpy(st->m_in0.contents, st->b_f0, (size_t)N * 16u);
            memcpy(st->m_in1.contents, st->b_f1, 32u);
            reset_side_state(st, VS_OURS, FC_GCD10);
            reset_side_state(st, VS_BASE, FC_GCD10);
            build_czm_mpsgraphs(st);

            ref0 = (float *)malloc((size_t)N * 16u);
            ref1 = (float *)malloc((size_t)N * 36u);
            float *rh = (float *)calloc((size_t)N * 2u, sizeof(float));
            if (!ref0 || !ref1 || !rh) {
                free(ref0); free(ref1); free(rh);
                snprintf(message, message_size, "out of memory");
                return BM_ERR_MEMORY;
            }
            ms = bm_cpu_fracture_czm_f32(st->b_f0, st->b_f1, rh, ref0, ref1,
                                         &st->p_czm, NULL);
            free(rh);
            if (ms != BM_OK) {
                free(ref0); free(ref1);
                snprintf(message, message_size, "czm cpu ref failed (%d)", (int)ms);
                return ms;
            }
            bytes = (double)((uint64_t)N * 84ull);
            flops = (double)N * 86.0;
            cands[ncands++] = FC_VFORCE; cands[ncands++] = FC_GCD10;
            cands[ncands++] = FC_MG_EX1; cands[ncands++] = FC_MG_EX1_EV;
            cands[ncands++] = FC_MG_EX0; cands[ncands++] = FC_MG_EX0_EV;
            cands[ncands++] = FC_MG_L1;  cands[ncands++] = FC_MG_L1_EV;
            cands[ncands++] = FC_MG_L0;  cands[ncands++] = FC_MG_L0_EV;
        } else {
            uint32_t nx = (uint32_t)request->dims[0];
            uint32_t ny = (uint32_t)request->dims[1];
            uint32_t iters = (uint32_t)request->dims[2];
            if (!frvs_is_pow2(nx) || !frvs_is_pow2(ny) ||
                nx < BM_FRACTURE_CNT_MIN_N || ny < BM_FRACTURE_CNT_MIN_N ||
                nx > BM_FRACTURE_CNT_MAX_N || ny > BM_FRACTURE_CNT_MAX_N ||
                iters > BM_FRACTURE_CNT_MAX_ITERS) {
                snprintf(message, message_size, "contact dims out of limits");
                return BM_ERR_RANGE;
            }
            uint64_t nn = (uint64_t)nx * ny;
            uint32_t mx = 2u * nx, my = 2u * ny, hx = nx + 1u;
            uint32_t mmax = mx > my ? mx : my;
            if (nn * 256ull > FRVS_MAX_MEM_BYTES) {
                snprintf(message, message_size, "contact exceeds 6 GiB cap");
                return BM_ERR_RANGE;
            }
            const double R = 10.0, E_star = 100.0, F_load = 1.0;
            const double a_ex = cbrt((3.0 * F_load * R) / (4.0 * E_star));
            const float L = (float)(3.2 * a_ex);
            const float dx = L / (float)nx, dy = L / (float)ny;
            st->p_cnt = (bm_fracture_contact_params){
                nx, ny, dx, dy, (float)E_star, 0.3f, BM_FRACTURE_CONTACT_LOAD,
                (float)F_load, 0.0f, 0.0f, iters, 1e-6f, 0u,
                BM_FRACTURE_CNT_FLAG_FIXED_ITERS};
            uint32_t lmx = 0u, lmy = 0u;
            for (uint32_t t = mx; t > 1u; t >>= 1) lmx++;
            for (uint32_t t = my; t > 1u; t >>= 1) lmy++;
            st->log2_mx = lmx; st->log2_my = lmy;
            st->vdsp_fx = vDSP_create_fftsetup((vDSP_Length)lmx, kFFTRadix2);
            st->vdsp_fy = (lmy == lmx) ? st->vdsp_fx
                                       : vDSP_create_fftsetup((vDSP_Length)lmy, kFFTRadix2);
            st->b_f0 = (float *)malloc((size_t)nn * 4u);
            st->b_f1 = (float *)malloc((size_t)my * hx * 4u);
            st->b_io0 = (float *)calloc((size_t)nn, sizeof(float));
            st->b_out0 = (float *)malloc((size_t)nn * 4u);
            st->b_out1 = (float *)malloc((size_t)nn * 4u);
            st->w0 = (float *)malloc((size_t)my * hx * 4u);
            st->w1 = (float *)malloc((size_t)my * hx * 4u);
            st->w2 = (float *)malloc((size_t)nn * 4u);
            st->w3 = (float *)malloc((size_t)nn * 4u);
            st->w4 = (float *)malloc((size_t)nn * 4u);
            st->w5 = (float *)malloc((size_t)FRVS_PARTS * mmax * 16u);
            st->m_in0 = new_frvs_sh(nn * 4ull);
            st->m_io0 = new_frvs_sh(nn * 4ull);
            st->m_out0 = new_frvs_sh(nn * 4ull);
            st->m_out1 = new_frvs_sh(nn * 4ull);
            if (!st->vdsp_fx || !st->vdsp_fy || !st->b_f0 || !st->b_f1 ||
                !st->b_io0 || !st->b_out0 || !st->b_out1 || !st->w0 ||
                !st->w1 || !st->w2 || !st->w3 || !st->w4 || !st->w5 ||
                !st->m_in0 || !st->m_io0 || !st->m_out0 || !st->m_out1) {
                snprintf(message, message_size, "out of memory");
                return BM_ERR_MEMORY;
            }
            for (uint32_t iy = 0u; iy < ny; iy++) {
                double y = ((double)iy + 0.5 - 0.5 * (double)ny) * (double)dy;
                for (uint32_t ix = 0u; ix < nx; ix++) {
                    double x = ((double)ix + 0.5 - 0.5 * (double)nx) * (double)dx;
                    st->b_f0[(size_t)iy * nx + ix] = (float)((x * x + y * y) / (2.0 * R));
                }
            }
            if (!frvs_build_love_khat(nx, ny, dx, dy, (float)E_star, st->b_f1)) {
                snprintf(message, message_size, "out of memory");
                return BM_ERR_MEMORY;
            }
            memcpy(st->m_in0.contents, st->b_f0, (size_t)nn * 4u);
            reset_side_state(st, VS_OURS, FC_GCD10);
            reset_side_state(st, VS_BASE, FC_GCD10);
            build_cnt_mpsgraphs(st);

            ref0 = (float *)calloc((size_t)nn, sizeof(float));
            ref1 = (float *)malloc((size_t)nn * 4u);
            if (!ref0 || !ref1) {
                free(ref0); free(ref1);
                snprintf(message, message_size, "out of memory");
                return BM_ERR_MEMORY;
            }
            ms = bm_cpu_fracture_contact_f32(st->b_f0, ref0, ref1, NULL, NULL,
                                             &st->p_cnt, NULL);
            if (ms != BM_OK) {
                free(ref0); free(ref1);
                snprintf(message, message_size, "cnt cpu ref failed (%d)", (int)ms);
                return ms;
            }
            bytes = (double)(nn * 24ull * (uint64_t)(iters + 2u));
            flops = (double)(iters + 2u) * 20.0 * (double)(mx * my) * (double)(lmx + lmy);
            cands[ncands++] = FC_VDSP; cands[ncands++] = FC_GCD10;
            cands[ncands++] = FC_MG_EX1; cands[ncands++] = FC_MG_EX1_EV;
            cands[ncands++] = FC_MG_EX0; cands[ncands++] = FC_MG_EX0_EV;
            cands[ncands++] = FC_MG_L1;  cands[ncands++] = FC_MG_L1_EV;
            cands[ncands++] = FC_MG_L0;  cands[ncands++] = FC_MG_L0_EV;
        }

        // Verify ours once
        ms = run_ours_once(st);
        if (ms != BM_OK) {
            free(ref0); free(ref1);
            snprintf(message, message_size, "ours failed (%d)", (int)ms);
            return ms;
        }
        if (request->corrupt == VS_OURS) corrupt_side(st, VS_OURS, FC_GCD10);
        pair->check_pass[VS_OURS] =
            verify_side(st, VS_OURS, FC_GCD10, ref0, ref1,
                        pair->check[VS_OURS], sizeof pair->check[VS_OURS]);
        reset_side_state(st, VS_OURS, FC_GCD10);

        // Trial every Apple baseline candidate and select fastest passing shown_4g
        double best_shown = INFINITY;
        int best_idx = -1, best_pass = 0;
        int skip_slow_mpsg = 0;
        char best_chk[160] = "no passing baseline";
        pair->trials[0] = '\0';

        for (int ci = 0; ci < ncands; ci++) {
            frvs_cand c = cands[ci];
            if (skip_slow_mpsg && frvs_is_mpsg(c)) {
                frvs_add_trial(pair->trials, sizeof pair->trials,
                               frvs_cand_name(c), INFINITY, 0);
                continue;
            }
            reset_side_state(st, VS_BASE, c);
            const uint64_t vt0 = bm_cpu_now_ns();
            bm_status bs = run_base_cand(st, c);
            const uint64_t verify_ns = bm_cpu_now_ns() - vt0;
            if (frvs_is_mpsg(c) && best_pass && verify_ns >= 2000000000ull &&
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
            reset_side_state(st, VS_BASE, c);
            double med_ns = INFINITY;
            if (bs == BM_OK && (c_pass || request->corrupt == VS_BASE)) {
                if (verify_ns >= 500000000ull) {
                    med_ns = (double)verify_ns;
                } else {
                    uint64_t w0_t = bm_cpu_now_ns();
                    int wr = 0;
                    while (wr < 1 ||
                           (bm_cpu_now_ns() - w0_t < FRVS_TRIAL_WARM_NS && wr < 3)) {
                        if (run_base_cand(st, c) != BM_OK) break;
                        reset_side_state(st, VS_BASE, c);
                        wr++;
                    }
                    double samp[FRVS_TRIAL_SAMPLES];
                    int ok_s = 1;
                    for (int r = 0; r < FRVS_TRIAL_SAMPLES; r++) {
                        uint64_t t0 = bm_cpu_now_ns();
                        if (run_base_cand(st, c) != BM_OK) { ok_s = 0; break; }
                        samp[r] = (double)(bm_cpu_now_ns() - t0);
                        reset_side_state(st, VS_BASE, c);
                    }
                    if (ok_s) med_ns = frvs_median_d(samp, FRVS_TRIAL_SAMPLES);
                }
            }
            frvs_add_trial(pair->trials, sizeof pair->trials, frvs_cand_name(c),
                           med_ns, isfinite(med_ns));
            double sh = isfinite(med_ns) ? frvs_shown_4g(med_ns) : INFINITY;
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
                 frvs_cand_name(st->base_cand));
        pair->check_pass[VS_BASE] = best_pass;
        snprintf(pair->check[VS_BASE], sizeof pair->check[VS_BASE], "%s",
                 best_chk);

        // Cap adaptive HETERO settle at 4 total calls (1 check + 3 warmup)
        if (ours_mode == BM_FRACTURE_HETERO && pair->check_pass[VS_OURS]) {
            for (int w = 0; w < 3; w++) {
                if (run_ours_once(st) != BM_OK) break;
                reset_side_state(st, VS_OURS, FC_GCD10);
            }
        }

        pair->bytes = bytes;
        pair->flops = flops;
        pair->calls = 1u;
        pair->state = (__bridge_retained void *)st;
        pair->sample = fr_vs_sample;
        pair->release = fr_vs_release;
        return BM_OK;
    }
}
