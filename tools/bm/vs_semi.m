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

#include <baremetal/semi.h>
#include <baremetal/status.h>
#include <baremetal/timing.h>

#define SMVS_MAX_MEM_BYTES ((uint64_t)6u << 30)
#define SMVS_PARTS 10u
#define SMVS_TRIAL_SAMPLES 3
#define SMVS_TRIAL_WARM_NS 10000000ull
#define SMVS_SPIN_TIMEOUT_NS 60000000000ull
#define SMVS_PI 3.14159265358979323846264338327950288
#define SMVS_TWO_PI 6.28318530717958647692528676655900577
#define SMVS_Q_E 1.602176634e-19
#define SMVS_KB_EV 8.617333262145179e-5
#define SMVS_EPS0_CM 8.8541878128e-14
#define SMVS_HBAR_EV_FS 0.6582119569509066
#define SMVS_HBAR2_OVER_2M0_NM2 0.03809982120877613
#define SMVS_Q2_OVER_H_EV 3.874045864931825e-5
#define SMVS_DOS2D_CM2_EV 4.177316025702375e14

typedef enum smvs_case {
    SMVS_DD = 0,
    SMVS_SP = 1,
    SMVS_NEGF = 2,
    SMVS_DOPANT = 3,
    SMVS_EMC = 4,
    SMVS_LITHO = 5,
} smvs_case;

typedef enum smvs_cand {
    SMC_GCD10 = 0,
    SMC_VDSP = 1,
    SMC_VFORCE = 2,
    SMC_LAPACK = 3,
    SMC_MG_EX1 = 4,
    SMC_MG_EX1_EV = 5,
    SMC_MG_EX0 = 6,
    SMC_MG_EX0_EV = 7,
    SMC_MG_L1 = 8,
    SMC_MG_L1_EV = 9,
    SMC_MG_L0 = 10,
    SMC_MG_L0_EV = 11,
} smvs_cand;

// Short candidate names (all <= 6 chars) keep pair->trials[192] untruncated.
static const char *smvs_cand_name(smvs_cand c)
{
    switch (c) {
    case SMC_GCD10: return "gcd10";
    case SMC_VDSP: return "vdsp";
    case SMC_VFORCE: return "vforce";
    case SMC_LAPACK: return "lapack";
    case SMC_MG_EX1: return "ex1";
    case SMC_MG_EX1_EV: return "ex1.ev";
    case SMC_MG_EX0: return "ex0";
    case SMC_MG_EX0_EV: return "ex0.ev";
    case SMC_MG_L1: return "l1";
    case SMC_MG_L1_EV: return "l1.ev";
    case SMC_MG_L0: return "l0";
    case SMC_MG_L0_EV: return "l0.ev";
    }
    return "unknown";
}

static int smvs_is_mpsg(smvs_cand c)
{
    return c >= SMC_MG_EX1 && c <= SMC_MG_L0_EV;
}

static id<MTLDevice> g_smvs_dev;
static id<MTLCommandQueue> g_smvs_q;
static id<MTLSharedEvent> g_smvs_ev;
static uint64_t g_smvs_sig;

static bm_status open_smvs_metal(char *message, size_t message_size)
{
    if (g_smvs_dev != nil) return BM_OK;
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
    g_smvs_dev = dev;
    g_smvs_q = q;
    g_smvs_ev = ev;
    return BM_OK;
}

static id<MTLBuffer> new_smvs_sh(uint64_t bytes)
{
    const uint64_t len = bytes > 64ull ? bytes : 64ull;
    if (len > (uint64_t)UINT32_MAX) return nil;
    return [g_smvs_dev newBufferWithLength:(NSUInteger)len
                                   options:MTLResourceStorageModeShared];
}

static inline bm_semi_buf smvs_buf(id<MTLBuffer> b)
{
    return (bm_semi_buf){(__bridge void *)b, 0u};
}

static inline bm_semi_buf smvs_null_buf(void)
{
    return (bm_semi_buf){NULL, 0u};
}

static bm_status wait_cb_smvs(id<MTLCommandBuffer> cb, int use_event)
{
    if (use_event) {
        const uint64_t sig = ++g_smvs_sig;
        [cb encodeSignalEvent:g_smvs_ev value:sig];
        [cb commit];
        const uint64_t t0 = bm_cpu_now_ns();
        while (g_smvs_ev.signaledValue < sig) {
            __asm__ volatile("yield");
            if (bm_cpu_now_ns() - t0 > SMVS_SPIN_TIMEOUT_NS) {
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

static int smvs_cmp_d(const void *a, const void *b)
{
    const double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}

static double smvs_median_d(double *a, int n)
{
    qsort(a, (size_t)n, sizeof(double), smvs_cmp_d);
    return (n & 1) ? a[n / 2] : 0.5 * (a[n / 2 - 1] + a[n / 2]);
}

static double smvs_shown_4g(double ns)
{
    char buf[64];
    snprintf(buf, sizeof buf, "%.4g", ns);
    return strtod(buf, NULL);
}

static void smvs_add_trial(char *dst, size_t sz, const char *name, double ns,
                           int ok)
{
    const size_t cur = strlen(dst);
    if (cur + 1u >= sz) return;
    snprintf(dst + cur, sz - cur, "%s%s=%.4g", cur > 0u ? " " : "", name,
             (ok && isfinite(ns)) ? ns : INFINITY);
}

static inline uint64_t smvs_rng(uint64_t *st)
{
    uint64_t z = (*st += 0x9E3779B97F4A7C15ull);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}

static inline double smvs_u01(uint64_t *st)
{
    return (double)(smvs_rng(st) >> 11) * 0x1.0p-53;
}

static double smvs_rel_l2(const float *a, const float *b, size_t n)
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

static uint32_t smvs_ilog2(uint32_t n)
{
    uint32_t lg = 0u;
    while ((1u << lg) < n) lg++;
    return lg;
}

static int smvs_is_pow2(uint32_t n)
{
    return n > 0u && (n & (n - 1u)) == 0u;
}

// ---------------------------------------------------------------------------
// MPSGraph Single-Step / Ping-Pong Multi-Step Wrapper (ex1/ex0/l1/l0 + .ev)
// ---------------------------------------------------------------------------

@interface BmSemiMgStep : NSObject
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

@implementation BmSemiMgStep
@end

@interface BmSemiMgProg : NSObject
@property(nonatomic, strong) BmSemiMgStep *pre;
@property(nonatomic, strong) BmSemiMgStep *step0;
@property(nonatomic, strong) BmSemiMgStep *step1;
@property(nonatomic, strong) BmSemiMgStep *aux0;
@property(nonatomic, strong) BmSemiMgStep *aux1;
@property(nonatomic, strong) BmSemiMgStep *post;
@property(nonatomic, assign) uint32_t nOuter;
@property(nonatomic, assign) uint32_t nInnerA;
@property(nonatomic, assign) uint32_t nInnerB;
@end

@implementation BmSemiMgProg
@end

static BmSemiMgStep *smvs_compile_step(
    MPSGraph *g,
    NSDictionary<MPSGraphTensor *, MPSGraphTensorData *> *feeds,
    NSDictionary<MPSGraphTensor *, MPSGraphTensorData *> *res,
    MPSGraphOptimization opt, int use_exec)
{
    MPSGraphCompilationDescriptor *cd = [MPSGraphCompilationDescriptor new];
    cd.optimizationLevel = opt;
    BmSemiMgStep *s = [BmSemiMgStep new];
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
        MPSGraphDevice *gdev = [MPSGraphDevice deviceWithMTLDevice:g_smvs_dev];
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

static BmSemiMgStep *smvs_clone_step(
    BmSemiMgStep *tmpl,
    NSDictionary<MPSGraphTensor *, MPSGraphTensorData *> *feeds,
    NSDictionary<MPSGraphTensor *, MPSGraphTensorData *> *res)
{
    if (tmpl == nil) return nil;
    BmSemiMgStep *s = [BmSemiMgStep new];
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

static void smvs_encode_step(MPSCommandBuffer *mcb, BmSemiMgStep *s)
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

// ---------------------------------------------------------------------------
// Benchmark State Object (ARC-Managed, Clean Dealloc on OOM/Release)
// ---------------------------------------------------------------------------

@interface BmSemiVsState : NSObject {
@public
    smvs_case kind;
    smvs_cand base_cand;
    bm_gpu_semi *ours_ctx;
    dispatch_queue_t q_gcd;

    bm_semi_dd_params p_dd;
    bm_semi_sp_params p_sp;
    bm_semi_negf_params p_negf;
    bm_semi_dopant_params p_dop;
    bm_semi_emc_params p_emc;
    bm_semi_litho_params p_litho;

    // Shared Metal buffers for ours (inputs & outputs)
    id<MTLBuffer> m_in0, m_in1, m_in2, m_in3;
    id<MTLBuffer> m_out0, m_out1, m_out2, m_out3, m_out4, m_out5;

    // MPSGraph buffers & compiled programs
    id<MTLBuffer> mg_in0, mg_in1, mg_in2, mg_in3;
    id<MTLBuffer> mg_a0, mg_a1, mg_a2, mg_b0, mg_b1, mg_b2;
    id<MTLBuffer> mg_out0, mg_out1, mg_out2, mg_out3;
    NSArray<BmSemiMgProg *> *mg_progs;

    // Pre-allocated zero-malloc CPU baseline inputs, outputs & scratch
    float *b_in0, *b_in1, *b_in2, *b_in3;
    float *b_out0, *b_out1, *b_out2, *b_out3, *b_out4, *b_out5;
    uint32_t *b_uout0;
    float *w0, *w1, *w2, *w3, *w4, *w5;
    double *dw0;
    int32_t *iw0;
    size_t thr_stride;
    FFTSetup vdsp_fft;
    uint32_t vdsp_log2;
    float *tw_re, *tw_im;
}
@end

@implementation BmSemiVsState
- (void)dealloc
{
    if (ours_ctx != NULL) {
        bm_gpu_semi_free(ours_ctx);
        ours_ctx = NULL;
    }
    if (vdsp_fft != NULL) {
        vDSP_destroy_fftsetup(vdsp_fft);
        vdsp_fft = NULL;
    }
    free(b_in0); free(b_in1); free(b_in2); free(b_in3);
    free(b_out0); free(b_out1); free(b_out2); free(b_out3); free(b_out4); free(b_out5);
    free(b_uout0);
    free(w0); free(w1); free(w2); free(w3); free(w4); free(w5);
    free(dw0); free(iw0);
    free(tw_re); free(tw_im);
}
@end

// ---------------------------------------------------------------------------
// Case 1 Baselines: 2D Scharfetter-Gummel Nonlinear Drift-Diffusion
// ---------------------------------------------------------------------------

static inline float smvs_bern(float x)
{
    float ax = fabsf(x);
    if (ax < 1.0e-4f) {
        float x2 = x * x;
        return 1.0f - 0.5f * x + x2 * (1.0f / 12.0f) - (x2 * x2) * (1.0f / 720.0f);
    }
    if (x > 80.0f) return 0.0f;
    if (x < -80.0f) return -x;
    return x / expm1f(x);
}

static inline float smvs_mob_n(float dpsi, float ce, uint32_t cmob)
{
    if (cmob != 0u) return 1.0f;
    float u = ce * fabsf(dpsi);
    return 1.0f / sqrtf(1.0f + u * u);
}

static inline float smvs_mob_p(float dpsi, float ce, uint32_t cmob)
{
    if (cmob != 0u) return 1.0f;
    float u = ce * fabsf(dpsi);
    return 1.0f / (1.0f + u);
}

static bm_status base_dd_run_cpu(BmSemiVsState *st, int use_vforce)
{
    const bm_semi_dd_params *p = &st->p_dd;
    const uint32_t nx = p->nx, ny = p->ny;
    const size_t cells = (size_t)nx * ny;
    const double vt = p->v_thermal > 0.0f ? (double)p->v_thermal : 0.02585199;
    const double ni = (double)p->ni;
    const double n_scale = p->n_ref > 0.0f ? (double)p->n_ref : ni;
    const double eps_si = p->eps_si > 0.0f ? (double)p->eps_si : 1.03594e-12;
    const double q_chg = p->q_charge > 0.0f ? (double)p->q_charge : SMVS_Q_E;
    const double mu_n0 = (double)p->mu_n0, mu_p0 = (double)p->mu_p0;
    const double vs_n = p->v_sat_n > 0.0f ? (double)p->v_sat_n : 1.07e7;
    const double vs_p = p->v_sat_p > 0.0f ? (double)p->v_sat_p : 8.37e6;
    const double dx = (double)p->dx, dy = (double)p->dy;
    const double inv_dx2 = 1.0 / (dx * dx), inv_dy2 = 1.0 / (dy * dy);
    const double a0 = inv_dx2 > inv_dy2 ? inv_dx2 : inv_dy2;
    const float wx = (float)(inv_dx2 / a0), wy = (float)(inv_dy2 / a0);
    const float ni_n = (float)(ni / n_scale), ni2_n = ni_n * ni_n;
    const float kp = (float)((q_chg * n_scale) / (eps_si * vt * a0));
    const float rsn = (float)(1.0 / (vt * mu_n0 * a0));
    const float rsp = (float)(1.0 / (vt * mu_p0 * a0));
    const float can = (float)((double)p->c_auger_n * n_scale * n_scale);
    const float cap = (float)((double)p->c_auger_p * n_scale * n_scale);
    const float cen_x = (float)((mu_n0 * vt) / (dx * vs_n));
    const float cen_y = (float)((mu_n0 * vt) / (dy * vs_n));
    const float cep_x = (float)((mu_p0 * vt) / (dx * vs_p));
    const float cep_y = (float)((mu_p0 * vt) / (dy * vs_p));
    const float om_p = p->omega_p > 0.0f ? p->omega_p : 1.5f;
    const float om_c = p->omega_c > 0.0f ? p->omega_c : 1.0f;
    const float dmax = p->damp_max_vt > 0.0f ? p->damp_max_vt : 2.0f;
    const uint32_t np_sw = p->n_poisson_sweeps > 0u ? p->n_poisson_sweeps : 8u;
    const uint32_t nc_sw = p->n_cont_sweeps > 0u ? p->n_cont_sweeps : 4u;
    const uint32_t cmob = (p->flags & BM_SEMI_DD_FLAG_CONST_MOB) != 0u ? 1u : 0u;
    const float tn = p->tau_n, tp = p->tau_p;
    const int has_srh = (tn > 0.0f || tp > 0.0f);

    const float *dop = st->b_in0;
    float *psi = st->b_out0, *na = st->b_out1, *pa = st->b_out2;

    // Equilibrium initialization
    for (uint32_t y = 0u; y < ny; y++) {
        for (uint32_t x = 0u; x < nx; x++) {
            const size_t id = (size_t)y * nx + x;
            const double dn = (double)dop[id] / n_scale;
            const double h = 0.5 * fabs(dn);
            const double s = h + hypot(h, (double)ni_n);
            const double neq = (dn >= 0.0) ? s : ((double)ni_n * (double)ni_n) / s;
            const double peq = (dn >= 0.0) ? ((double)ni_n * (double)ni_n) / s : s;
            const double pbi = asinh(dn / (2.0 * (double)ni_n));
            const double frac = (double)x / (double)(nx - 1u);
            const double v_app = (1.0 - frac) * (double)p->v_left + frac * (double)p->v_right;
            psi[id] = (float)(pbi + v_app / vt);
            na[id] = (float)neq;
            pa[id] = (float)peq;
        }
    }

    const float nsc = (float)n_scale;
    const uint32_t parts = SMVS_PARTS < ny ? SMVS_PARTS : ny;

    for (uint32_t g = 0u; g < p->n_gummel; g++) {
        for (uint32_t sw = 0u; sw < np_sw; sw++) {
            for (uint32_t col = 0u; col < 2u; col++) {
                dispatch_apply(parts, st->q_gcd, ^(size_t tid) {
                    const uint32_t y0 = (uint32_t)(((uint64_t)ny * tid) / parts);
                    const uint32_t y1 = (uint32_t)(((uint64_t)ny * (tid + 1u)) / parts);
                    float *thr = st->w0 + tid * st->thr_stride;
                    float *dp_buf = thr, *ep_buf = thr + nx, *em_buf = thr + 2u * nx;
                    for (uint32_t y = y0; y < y1; y++) {
                        const uint32_t row = y * nx;
                        uint32_t xs = ((y & 1u) == col) ? 0u : 1u;
                        if (xs == 0u) xs = 2u;
                        int cnt = 0;
                        for (uint32_t x = xs; x + 1u < nx; x += 2u) {
                            const uint32_t id = row + x;
                            const float pc = psi[id], nc = na[id], p_c = pa[id];
                            float lap = wx * (psi[id - 1u] + psi[id + 1u] - 2.0f * pc);
                            float wsum = 2.0f * wx;
                            if (y > 0u) { lap += wy * (psi[id - nx] - pc); wsum += wy; }
                            if (y + 1u < ny) { lap += wy * (psi[id + nx] - pc); wsum += wy; }
                            float res = lap + kp * (p_c - nc + dop[id] / nsc);
                            float dpsi = om_p * (res / (wsum + kp * (nc + p_c)));
                            if (dpsi > dmax) dpsi = dmax;
                            if (dpsi < -dmax) dpsi = -dmax;
                            psi[id] = pc + dpsi;
                            if (use_vforce) {
                                dp_buf[cnt] = dpsi;
                                em_buf[cnt] = -dpsi;
                                cnt++;
                            } else {
                                float nn = nc * expf(dpsi), pp = p_c * expf(-dpsi);
                                na[id] = nn < 1.0e-30f ? 1.0e-30f : nn;
                                pa[id] = pp < 1.0e-30f ? 1.0e-30f : pp;
                            }
                        }
                        if (use_vforce && cnt > 0) {
                            vvexpf(ep_buf, dp_buf, &cnt);
                            vvexpf(em_buf, em_buf, &cnt);
                            int k = 0;
                            for (uint32_t x = xs; x + 1u < nx; x += 2u, k++) {
                                const uint32_t id = row + x;
                                float nn = na[id] * ep_buf[k], pp = pa[id] * em_buf[k];
                                na[id] = nn < 1.0e-30f ? 1.0e-30f : nn;
                                pa[id] = pp < 1.0e-30f ? 1.0e-30f : pp;
                            }
                        }
                    }
                });
            }
        }
        for (uint32_t sw = 0u; sw < nc_sw; sw++) {
            for (uint32_t col = 0u; col < 2u; col++) {
                dispatch_apply(parts, st->q_gcd, ^(size_t tid) {
                    const uint32_t y0 = (uint32_t)(((uint64_t)ny * tid) / parts);
                    const uint32_t y1 = (uint32_t)(((uint64_t)ny * (tid + 1u)) / parts);
                    for (uint32_t y = y0; y < y1; y++) {
                        const uint32_t row = y * nx;
                        uint32_t xs = ((y & 1u) == col) ? 0u : 1u;
                        if (xs == 0u) xs = 2u;
                        for (uint32_t x = xs; x + 1u < nx; x += 2u) {
                            const uint32_t id = row + x;
                            const float pc = psi[id], nc = na[id], p_c = pa[id];
                            float num_n = 0.0f, den_n = 0.0f, num_p = 0.0f, den_p = 0.0f;
                            const uint32_t nbs[4] = {id - 1u, id + 1u,
                                                     y > 0u ? id - nx : id,
                                                     y + 1u < ny ? id + nx : id};
                            const float ws[4] = {wx, wx, y > 0u ? wy : 0.0f, y + 1u < ny ? wy : 0.0f};
                            const float cns[4] = {cen_x, cen_x, cen_y, cen_y};
                            const float cps[4] = {cep_x, cep_x, cep_y, cep_y};
                            for (int q = 0; q < 4; q++) {
                                if (ws[q] == 0.0f) continue;
                                uint32_t nb = nbs[q];
                                float d = psi[nb] - pc;
                                float bp = smvs_bern(d), bm = smvs_bern(-d);
                                float gn = ws[q] * smvs_mob_n(d, cns[q], cmob);
                                float gp = ws[q] * smvs_mob_p(d, cps[q], cmob);
                                num_n += gn * bp * na[nb];
                                den_n += gn * bm;
                                num_p += gp * bm * pa[nb];
                                den_p += gp * bp;
                            }
                            float rr = can * nc + cap * p_c;
                            if (has_srh) {
                                float sd = tp * (nc + ni_n) + tn * (p_c + ni_n);
                                if (sd > 0.0f) rr += 1.0f / sd;
                            }
                            num_n += rsn * rr * ni2_n;
                            den_n += rsn * rr * p_c;
                            num_p += rsp * rr * ni2_n;
                            den_p += rsp * rr * nc;
                            float ngs = num_n / den_n, pgs = num_p / den_p;
                            float nn = (1.0f - om_c) * nc + om_c * ngs;
                            float pp = (1.0f - om_c) * p_c + om_c * pgs;
                            if (nn <= 0.0f) nn = ngs;
                            if (pp <= 0.0f) pp = pgs;
                            na[id] = nn < 1.0e-30f ? 1.0e-30f : nn;
                            pa[id] = pp < 1.0e-30f ? 1.0e-30f : pp;
                        }
                    }
                });
            }
        }
    }

    const float vtf = (float)vt, nsf = (float)n_scale;
    for (size_t i = 0u; i < cells; i++) {
        psi[i] *= vtf;
        na[i] *= nsf;
        pa[i] *= nsf;
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Case 2 Baselines: Batched 1D Schrodinger-Poisson ($NEWLAPACK sstevd_ / GCD)
// ---------------------------------------------------------------------------

static inline double smvs_softplus_d(double x)
{
    if (x > 35.0) return x;
    if (x < -35.0) return exp(x);
    return x > 0.0 ? (x + log1p(exp(-x))) : log1p(exp(x));
}

static uint32_t smvs_sturm_d(const double *d_t, uint32_t nz, double lam)
{
    uint32_t cnt = 0u;
    double q = d_t[0] - lam;
    if (q < 0.0) cnt++;
    for (uint32_t j = 1u; j < nz; j++) {
        if (fabs(q) < 1.0e-30) q = (q < 0.0) ? -1.0e-30 : 1.0e-30;
        q = (d_t[j] - lam) - 1.0 / q;
        if (q < 0.0) cnt++;
    }
    return cnt;
}

static void smvs_trilu_solve(const double *d_t, uint32_t nz, double lam,
                             double *ud, double *u1, double *u2, double *lm,
                             uint8_t *piv, double *x)
{
    double ad = d_t[0] - lam, as = -1.0;
    for (uint32_t j = 0u; j + 1u < nz; j++) {
        double bd = d_t[j + 1u] - lam, bs = (j + 2u < nz) ? -1.0 : 0.0;
        if (fabs(ad) >= 1.0) {
            piv[j] = 0u;
            double d0 = fabs(ad) < 1e-14 ? (ad < 0.0 ? -1e-14 : 1e-14) : ad;
            double m = -1.0 / d0;
            ud[j] = d0; u1[j] = as; u2[j] = 0.0; lm[j] = m;
            ad = bd - m * as; as = bs;
        } else {
            piv[j] = 1u;
            double m = -ad;
            ud[j] = -1.0; u1[j] = bd; u2[j] = bs; lm[j] = m;
            ad = as - m * bd; as = -m * bs;
        }
    }
    ud[nz - 1u] = fabs(ad) < 1e-14 ? (ad < 0.0 ? -1e-14 : 1e-14) : ad;
    for (uint32_t j = 0u; j + 1u < nz; j++) {
        if (piv[j]) { double t = x[j]; x[j] = x[j + 1u]; x[j + 1u] = t; }
        x[j + 1u] -= lm[j] * x[j];
    }
    for (int j = (int)nz - 1; j >= 0; j--) {
        double s = x[j];
        if ((uint32_t)j + 1u < nz) s -= u1[j] * x[j + 1];
        if ((uint32_t)j + 2u < nz) s -= u2[j] * x[j + 2];
        x[j] = s / ud[j];
    }
}

static bm_status base_sp_run_cpu(BmSemiVsState *st, int use_lapack)
{
    const bm_semi_sp_params *p = &st->p_sp;
    const uint32_t B = p->batch, nz = p->nz, K = p->n_subbands;
    const double dz_nm = (double)p->dz_nm, dz_cm = dz_nm * 1.0e-7;
    const double t0 = SMVS_HBAR2_OVER_2M0_NM2 / ((double)p->m_eff * dz_nm * dz_nm);
    const double m_dos = p->m_dos > 0.0f ? (double)p->m_dos : (double)p->m_eff;
    const double g_val = p->g_valley > 0.0f ? (double)p->g_valley : 2.0;
    const double kbt = SMVS_KB_EV * (double)p->temp_k;
    const double n2d_pref = g_val * m_dos * SMVS_DOS2D_CM2_EV * kbt;
    const double eps = (double)p->eps_r * SMVS_EPS0_CM;
    const double p_fac = (SMVS_Q_E * dz_cm * dz_cm) / eps;
    const double alpha = (double)p->mix_alpha;
    const double tol = (double)p->tol_ev;
    const uint32_t parts = SMVS_PARTS < B ? SMVS_PARTS : B;

    const float *v0_in = st->b_in0, *dop_in = st->b_in1, *bc_in = st->b_in2;
    float *ev_out = st->b_out0, *vc_out = st->b_out1, *psi_out = st->b_out2;
    float *den_out = st->b_out3, *sn_out = st->b_out4, *res_out = st->b_out5;

    dispatch_apply(parts, st->q_gcd, ^(size_t tid) {
        const uint32_t b0 = (uint32_t)(((uint64_t)B * tid) / parts);
        const uint32_t b1 = (uint32_t)(((uint64_t)B * (tid + 1u)) / parts);
        const __LAPACK_int n_i = (__LAPACK_int)nz;
        const __LAPACK_int lwork = 1 + 4 * n_i + n_i * n_i;
        const __LAPACK_int liwork = 3 + 5 * n_i;
        float *fthr = st->w0 + tid * st->thr_stride;
        float *fd = fthr;
        float *fe = fd + nz;
        float *fz = fe + nz;
        float *fwork = fz + (size_t)nz * nz;
        __LAPACK_int *iwork = (__LAPACK_int *)(st->iw0 + tid * (size_t)liwork);

        double psi[BM_SEMI_SP_MAX_NZ], vtot[BM_SEMI_SP_MAX_NZ], dt[BM_SEMI_SP_MAX_NZ];
        double dens[BM_SEMI_SP_MAX_NZ], rhs[BM_SEMI_SP_MAX_NZ], psi_n[BM_SEMI_SP_MAX_NZ];
        double ud[BM_SEMI_SP_MAX_NZ], u1[BM_SEMI_SP_MAX_NZ], u2[BM_SEMI_SP_MAX_NZ], lm[BM_SEMI_SP_MAX_NZ];
        uint8_t piv[BM_SEMI_SP_MAX_NZ];
        double eigs[BM_SEMI_SP_MAX_SUBBANDS], sbn[BM_SEMI_SP_MAX_SUBBANDS];
        double vecs[BM_SEMI_SP_MAX_SUBBANDS * BM_SEMI_SP_MAX_NZ];

        for (uint32_t b = b0; b < b1; b++) {
            const float *v0 = v0_in + (size_t)b * nz;
            const float *dop = dop_in + (size_t)b * nz;
            const double psi_l = (double)bc_in[b * 2u], psi_r = (double)bc_in[b * 2u + 1u];
            for (uint32_t j = 0u; j < nz; j++) {
                double fr = (double)(j + 1u) / (double)(nz + 1u);
                psi[j] = (1.0 - fr) * psi_l + fr * psi_r;
            }
            double last_res = 0.0;
            for (uint32_t it = 0u; it < p->n_iters; it++) {
                double vmin = DBL_MAX, vmax = -DBL_MAX;
                for (uint32_t j = 0u; j < nz; j++) {
                    double v = (double)v0[j] - psi[j];
                    vtot[j] = v;
                    if (v < vmin) vmin = v;
                    if (v > vmax) vmax = v;
                }
                if (use_lapack) {
                    for (uint32_t j = 0u; j < nz; j++) {
                        fd[j] = (float)(2.0 + (vtot[j] - vmin) / t0);
                        if (j + 1u < nz) fe[j] = -1.0f;
                    }
                    __LAPACK_int info = 0;
                    char jobz = 'V';
                    sstevd_(&jobz, &n_i, fd, fe, fz, &n_i, fwork, &lwork, iwork, &liwork, &info);
                    for (uint32_t k = 0u; k < K; k++) {
                        eigs[k] = vmin + t0 * (double)fd[k];
                        const float *col = fz + (size_t)k * nz;
                        double sc = 0.0;
                        for (uint32_t j = 0u; j < nz; j++) {
                            double v = (double)col[j];
                            vecs[k * nz + j] = v;
                            sc += v * v;
                        }
                        double invn = 1.0 / sqrt(sc);
                        double sgn = 1.0;
                        for (uint32_t j = 0u; j < nz; j++) {
                            vecs[k * nz + j] *= invn;
                        }
                        for (uint32_t j = 0u; j < nz; j++) {
                            if (fabs(vecs[k * nz + j]) > 1.0e-3) {
                                sgn = vecs[k * nz + j] < 0.0 ? -1.0 : 1.0;
                                break;
                            }
                        }
                        if (sgn < 0.0) {
                            for (uint32_t j = 0u; j < nz; j++) vecs[k * nz + j] = -vecs[k * nz + j];
                        }
                    }
                } else {
                    for (uint32_t j = 0u; j < nz; j++) dt[j] = 2.0 + (vtot[j] - vmin) / t0;
                    double lo0 = 0.0, hi0 = 4.0 + (vmax - vmin) / t0;
                    for (uint32_t k = 0u; k < K; k++) {
                        double lo = lo0, hi = hi0;
                        for (int bi = 0; bi < 48; bi++) {
                            double mid = 0.5 * (lo + hi);
                            if (smvs_sturm_d(dt, nz, mid) >= k + 1u) hi = mid;
                            else lo = mid;
                        }
                        double lam = 0.5 * (lo + hi);
                        eigs[k] = vmin + t0 * lam;
                        double *vk = vecs + k * nz;
                        for (uint32_t j = 0u; j < nz; j++) {
                            vk[j] = sin((SMVS_PI * (double)(k + 1u) * (double)(j + 1u)) / (double)(nz + 1u));
                        }
                        for (int ii = 0; ii < 3; ii++) {
                            smvs_trilu_solve(dt, nz, lam, ud, u1, u2, lm, piv, vk);
                            for (uint32_t p2 = 0u; p2 < k; p2++) {
                                const double *vp = vecs + p2 * nz;
                                double dot = 0.0;
                                for (uint32_t j = 0u; j < nz; j++) dot += vp[j] * vk[j];
                                for (uint32_t j = 0u; j < nz; j++) vk[j] -= dot * vp[j];
                            }
                            double n2 = 0.0;
                            for (uint32_t j = 0u; j < nz; j++) n2 += vk[j] * vk[j];
                            double invn = 1.0 / sqrt(n2);
                            for (uint32_t j = 0u; j < nz; j++) vk[j] *= invn;
                        }
                        for (uint32_t j = 0u; j < nz; j++) {
                            if (fabs(vk[j]) > 1.0e-3) {
                                if (vk[j] < 0.0) for (uint32_t q = 0u; q < nz; q++) vk[q] = -vk[q];
                                break;
                            }
                        }
                    }
                }
                for (uint32_t j = 0u; j < nz; j++) dens[j] = 0.0;
                for (uint32_t k = 0u; k < K; k++) {
                    double nk = n2d_pref * smvs_softplus_d(((double)p->e_fermi_ev - eigs[k]) / kbt);
                    sbn[k] = nk;
                    const double *vk = vecs + k * nz;
                    for (uint32_t j = 0u; j < nz; j++) dens[j] += (nk / dz_cm) * vk[j] * vk[j];
                }
                for (uint32_t j = 0u; j < nz; j++) rhs[j] = p_fac * ((double)dop[j] - dens[j]);
                rhs[0] += psi_l;
                rhs[nz - 1u] += psi_r;
                for (uint32_t j = 0u; j < nz; j++) {
                    double prev = (j > 0u) ? psi_n[j - 1u] : 0.0;
                    psi_n[j] = ((double)(j + 1u) * (rhs[j] + prev)) / (double)(j + 2u);
                }
                for (int j = (int)nz - 2; j >= 0; j--) {
                    psi_n[j] += ((double)(j + 1) / (double)(j + 2)) * psi_n[j + 1];
                }
                double md = 0.0;
                for (uint32_t j = 0u; j < nz; j++) {
                    double d = fabs(psi_n[j] - psi[j]);
                    if (d > md) md = d;
                    psi[j] = (1.0 - alpha) * psi[j] + alpha * psi_n[j];
                }
                last_res = md;
                if (tol > 0.0 && md <= tol) break;
            }
            for (uint32_t k = 0u; k < K; k++) {
                ev_out[(size_t)b * K + k] = (float)eigs[k];
                sn_out[(size_t)b * K + k] = (float)sbn[k];
                for (uint32_t j = 0u; j < nz; j++) {
                    vc_out[((size_t)b * K + k) * nz + j] = (float)vecs[k * nz + j];
                }
            }
            for (uint32_t j = 0u; j < nz; j++) {
                psi_out[(size_t)b * nz + j] = (float)psi[j];
                den_out[(size_t)b * nz + j] = (float)dens[j];
            }
            res_out[b] = (float)last_res;
        }
    });
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Case 3 Baselines: Batched Ballistic NEGF RGF (Accelerate vForce / 10c GCD)
// ---------------------------------------------------------------------------

static inline void smvs_cdiv(double ar, double ai, double br, double bi,
                             double *or_, double *oi)
{
    double ab = fabs(br), abi = fabs(bi);
    if (ab >= abi) {
        double r = bi / br, d = br + bi * r;
        *or_ = (ar + ai * r) / d;
        *oi = (ai - ar * r) / d;
    } else {
        double r = br / bi, d = bi + br * r;
        *or_ = (ar * r + ai) / d;
        *oi = (ai * r - ar) / d;
    }
}

static inline void smvs_lead_se(double dr, double di, double *sr, double *si)
{
    double wr = dr * dr - di * di - 4.0, wi = 2.0 * dr * di;
    double r = hypot(wr, wi);
    double ur = sqrt(0.5 * (r + wr)), ui = sqrt(0.5 * (r - wr));
    if (wi < 0.0) ui = -ui;
    double s1r = 0.5 * (dr - ur), s1i = 0.5 * (di - ui);
    double s2r = 0.5 * (dr + ur), s2i = 0.5 * (di + ui);
    if (s1i < s2i) { *sr = s1r; *si = s1i; }
    else { *sr = s2r; *si = s2i; }
}

static bm_status base_negf_run_cpu(BmSemiVsState *st, int use_vforce)
{
    const bm_semi_negf_params *p = &st->p_negf;
    const uint32_t B = p->batch, ne = p->n_e, nz = p->nz;
    const double dz_nm = (double)p->dz_nm;
    const double t0 = SMVS_HBAR2_OVER_2M0_NM2 / ((double)p->m_eff * dz_nm * dz_nm);
    const double inv_t0 = 1.0 / t0;
    const double eta_n = (double)p->eta_ev * inv_t0;
    const double kbt = SMVS_KB_EV * (double)p->temp_k;
    const double inv_2pi_t0_dz = 2.0 / (SMVS_TWO_PI * t0 * dz_nm);
    const double ldos_pref = 1.0 / (SMVS_PI * t0);
    const double cur_pref = 2.0 * SMVS_Q2_OVER_H_EV;
    const uint32_t parts = SMVS_PARTS < B ? SMVS_PARTS : B;

    const float *u_in = st->b_in0, *eg = st->b_in1, *ew = st->b_in2, *mu = st->b_in3;
    float *tr_out = st->b_out0, *ld_out = st->b_out1;
    float *dn_out = st->b_out2, *cu_out = st->b_out3;

    dispatch_apply(parts, st->q_gcd, ^(size_t tid) {
        const uint32_t b0 = (uint32_t)(((uint64_t)B * tid) / parts);
        const uint32_t b1 = (uint32_t)(((uint64_t)B * (tid + 1u)) / parts);
        float *thr = st->w0 + tid * st->thr_stride;
        float *xl = thr, *xr = thr + ne, *fl = thr + 2u * ne, *fr = thr + 3u * ne;
        double gr_r[BM_SEMI_NEGF_MAX_NZ], gr_i[BM_SEMI_NEGF_MAX_NZ];
        double gl_r[BM_SEMI_NEGF_MAX_NZ], gl_i[BM_SEMI_NEGF_MAX_NZ];
        double gn_r[BM_SEMI_NEGF_MAX_NZ], gn_i[BM_SEMI_NEGF_MAX_NZ];
        double a_r[BM_SEMI_NEGF_MAX_NZ], a_i[BM_SEMI_NEGF_MAX_NZ];
        double dens[BM_SEMI_NEGF_MAX_NZ];

        for (uint32_t b = b0; b < b1; b++) {
            const float *ub = u_in + (size_t)b * nz;
            const double mu_l = (double)mu[b * 2u], mu_r = (double)mu[b * 2u + 1u];
            if (use_vforce) {
                int n_i = (int)ne;
                for (uint32_t ie = 0u; ie < ne; ie++) {
                    double e = (double)eg[ie];
                    double al = (e - mu_l) / kbt, ar = (e - mu_r) / kbt;
                    xl[ie] = (float)(al > 45.0 ? 45.0 : (al < -45.0 ? -45.0 : al));
                    xr[ie] = (float)(ar > 45.0 ? 45.0 : (ar < -45.0 ? -45.0 : ar));
                }
                vvexpf(fl, xl, &n_i);
                vvexpf(fr, xr, &n_i);
                for (uint32_t ie = 0u; ie < ne; ie++) {
                    fl[ie] = 1.0f / (1.0f + fl[ie]);
                    fr[ie] = 1.0f / (1.0f + fr[ie]);
                }
            }
            for (uint32_t j = 0u; j < nz; j++) dens[j] = 0.0;
            double cur = 0.0;
            for (uint32_t ie = 0u; ie < ne; ie++) {
                const double ev = (double)eg[ie], w = (double)ew[ie];
                double sl_r, sl_i, sr_r, sr_i;
                smvs_lead_se((ev - (double)ub[0]) * inv_t0 - 2.0, eta_n, &sl_r, &sl_i);
                smvs_lead_se((ev - (double)ub[nz - 1u]) * inv_t0 - 2.0, eta_n, &sr_r, &sr_i);
                const double gam_l = fmax(0.0, -2.0 * sl_i), gam_r = fmax(0.0, -2.0 * sr_i);
                for (uint32_t j = 0u; j < nz; j++) {
                    a_r[j] = (ev - (double)ub[j]) * inv_t0 - 2.0;
                    a_i[j] = eta_n;
                }
                a_r[0] -= sl_r; a_i[0] -= sl_i;
                a_r[nz - 1u] -= sr_r; a_i[nz - 1u] -= sr_i;

                smvs_cdiv(1.0, 0.0, a_r[0], a_i[0], &gl_r[0], &gl_i[0]);
                for (uint32_t j = 1u; j < nz; j++) {
                    smvs_cdiv(1.0, 0.0, a_r[j] - gl_r[j - 1u], a_i[j] - gl_i[j - 1u], &gl_r[j], &gl_i[j]);
                }
                smvs_cdiv(1.0, 0.0, a_r[nz - 1u], a_i[nz - 1u], &gr_r[nz - 1u], &gr_i[nz - 1u]);
                for (int j = (int)nz - 2; j >= 0; j--) {
                    smvs_cdiv(1.0, 0.0, a_r[j] - gr_r[j + 1], a_i[j] - gr_i[j + 1], &gr_r[j], &gr_i[j]);
                }
                double log_g = 0.0;
                for (uint32_t j = 0u; j < nz; j++) {
                    double m = hypot(gl_r[j], gl_i[j]);
                    log_g += (m > 0.0) ? log(m) : -700.0;
                }
                double trans = (gam_l > 0.0 && gam_r > 0.0) ? gam_l * gam_r * exp(2.0 * log_g) : 0.0;
                tr_out[(size_t)b * ne + ie] = (float)trans;

                double flv, frv;
                if (use_vforce) {
                    flv = (double)fl[ie]; frv = (double)fr[ie];
                } else {
                    double al = (ev - mu_l) / kbt, ar = (ev - mu_r) / kbt;
                    flv = al > 45.0 ? 0.0 : (al < -45.0 ? 1.0 : 1.0 / (1.0 + exp(al)));
                    frv = ar > 45.0 ? 0.0 : (ar < -45.0 ? 1.0 : 1.0 / (1.0 + exp(ar)));
                }
                cur += cur_pref * w * trans * (flv - frv);

                gn_r[nz - 1u] = gl_r[nz - 1u]; gn_i[nz - 1u] = gl_i[nz - 1u];
                for (int j = (int)nz - 2; j >= 0; j--) {
                    double d0r = a_r[j] - gl_r[j - (j > 0 ? 1 : 0)] * (j > 0 ? 1.0 : 0.0) - gr_r[j + 1];
                    double d0i = a_i[j] - gl_i[j - (j > 0 ? 1 : 0)] * (j > 0 ? 1.0 : 0.0) - gr_i[j + 1];
                    smvs_cdiv(1.0, 0.0, d0r, d0i, &gn_r[j], &gn_i[j]);
                }
                // Forward |G^R_{j,0}|^2 = prod_{m=0..j} |g^R_m|^2,
                // Backward |G^R_{j,N-1}|^2 = prod_{m=j..N-1} |g^L_m|^2.
                double log_r_arr[BM_SEMI_NEGF_MAX_NZ];
                double acc_r = 0.0;
                for (int j = (int)nz - 1; j >= 0; j--) {
                    double m = hypot(gl_r[j], gl_i[j]);
                    acc_r += (m > 0.0) ? log(m) : -700.0;
                    log_r_arr[j] = acc_r;
                }
                double acc_l = 0.0;
                float *ld_row = ld_out + ((size_t)b * ne + ie) * nz;
                for (uint32_t j = 0u; j < nz; j++) {
                    double ld = fmax(0.0, -gn_i[j]) * ldos_pref;
                    ld_row[j] = (float)ld;
                    double ml = hypot(gr_r[j], gr_i[j]);
                    acc_l += (ml > 0.0) ? log(ml) : -700.0;
                    double aj_l = (gam_l > 0.0 && acc_l > -350.0) ? gam_l * exp(2.0 * acc_l) : 0.0;
                    double aj_r = (gam_r > 0.0 && log_r_arr[j] > -350.0) ? gam_r * exp(2.0 * log_r_arr[j]) : 0.0;
                    dens[j] += w * (aj_l * flv + aj_r * frv) * inv_2pi_t0_dz;
                }
            }
            for (uint32_t j = 0u; j < nz; j++) dn_out[(size_t)b * nz + j] = (float)dens[j];
            cu_out[b] = (float)cur;
        }
    });
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Case 4 Baselines: 2D/3D Nonlinear Fickian Dopant Diffusion (vDSP / 10c GCD)
// ---------------------------------------------------------------------------

static inline float smvs_dop_d(float c, float d0, float beta, float gamma,
                               float ni)
{
    float u = c / ni;
    return d0 * fmaf(u, fmaf(gamma, u, beta), 1.0f);
}

static bm_status base_dopant_run_cpu(BmSemiVsState *st, int use_vdsp)
{
    const bm_semi_dopant_params *p = &st->p_dop;
    const uint32_t nx = p->nx, ny = p->ny, nz = p->nz;
    const size_t plane = (size_t)nx * ny;
    const size_t vox = plane * nz;
    const float rx = (float)((double)p->dt / ((double)p->dx * (double)p->dx));
    const float ry = (float)((double)p->dt / ((double)p->dy * (double)p->dy));
    const float rz = nz > 1u ? (float)((double)p->dt / ((double)p->dz * (double)p->dz)) : 0.0f;
    const float d0 = p->d0, beta = p->beta, gamma = p->gamma, ni = p->ni;
    const float inv_ni = 1.0f / ni;

    float *cur = st->w0;
    float *nxt = st->w1;
    memcpy(cur, st->b_in0, vox * sizeof(float));

    const uint32_t total_rows = nz * ny;
    const uint32_t parts = SMVS_PARTS < total_rows ? SMVS_PARTS : total_rows;

    for (uint32_t step = 0u; step < p->n_steps; step++) {
        if (use_vdsp) {
            // Compute D(C) field via Accelerate vDSP vectorized ops
            float *dfld = st->w2;
            const uint32_t zparts = SMVS_PARTS < nz ? SMVS_PARTS : nz;
            dispatch_apply(zparts, st->q_gcd, ^(size_t tid) {
                const uint32_t z0 = (uint32_t)(((uint64_t)nz * tid) / zparts);
                const uint32_t z1 = (uint32_t)(((uint64_t)nz * (tid + 1u)) / zparts);
                const size_t off = (size_t)z0 * plane;
                const vDSP_Length len = (vDSP_Length)((size_t)(z1 - z0) * plane);
                if (len == 0u) return;
                float *u = st->w3 + off;
                float *tmp = st->w4 + off;
                const float c_inv = inv_ni, c_gam = gamma, c_bet = beta, c_one = 1.0f, c_d0 = d0;
                vDSP_vsmul(cur + off, 1, &c_inv, u, 1, len);
                vDSP_vsmsa(u, 1, &c_gam, &c_bet, tmp, 1, len);
                vDSP_vma(u, 1, tmp, 1, &c_one, 0, dfld + off, 1, len);
                vDSP_vsmul(dfld + off, 1, &c_d0, dfld + off, 1, len);
            });
            dispatch_apply(parts, st->q_gcd, ^(size_t tid) {
                const uint32_t r0 = (uint32_t)(((uint64_t)total_rows * tid) / parts);
                const uint32_t r1 = (uint32_t)(((uint64_t)total_rows * (tid + 1u)) / parts);
                float *thr = st->w5 + tid * st->thr_stride;
                float *fx = thr, *da = thr + nx, *cd = thr + 2u * nx;
                const float half_rx = 0.5f * rx, half_ry = 0.5f * ry, half_rz = 0.5f * rz;
                const float zero = 0.0f;
                for (uint32_t r = r0; r < r1; r++) {
                    const uint32_t z = r / ny, y = r % ny;
                    const size_t base = (size_t)z * plane + (size_t)y * nx;
                    const float *cr = cur + base, *dr = dfld + base;
                    float *out = nxt + base;
                    memcpy(out, cr, nx * sizeof(float));
                    // +x and -x faces
                    vDSP_vadd(dr, 1, dr + 1, 1, da, 1, nx - 1u);
                    vDSP_vsub(cr, 1, cr + 1, 1, cd, 1, nx - 1u);
                    vDSP_vmul(da, 1, cd, 1, fx, 1, nx - 1u);
                    vDSP_vsma(fx, 1, &half_rx, out, 1, out, 1, nx - 1u);
                    const float neg_hrx = -half_rx;
                    vDSP_vsma(fx, 1, &neg_hrx, out + 1, 1, out + 1, 1, nx - 1u);
                    if (y > 0u) {
                        vDSP_vadd(dr, 1, dr - nx, 1, da, 1, nx);
                        vDSP_vsub(cr, 1, cr - nx, 1, cd, 1, nx);
                        vDSP_vmul(da, 1, cd, 1, fx, 1, nx);
                        vDSP_vsma(fx, 1, &half_ry, out, 1, out, 1, nx);
                    }
                    if (y + 1u < ny) {
                        vDSP_vadd(dr, 1, dr + nx, 1, da, 1, nx);
                        vDSP_vsub(cr, 1, cr + nx, 1, cd, 1, nx);
                        vDSP_vmul(da, 1, cd, 1, fx, 1, nx);
                        vDSP_vsma(fx, 1, &half_ry, out, 1, out, 1, nx);
                    }
                    if (nz > 1u) {
                        if (z > 0u) {
                            vDSP_vadd(dr, 1, dr - plane, 1, da, 1, nx);
                            vDSP_vsub(cr, 1, cr - plane, 1, cd, 1, nx);
                            vDSP_vmul(da, 1, cd, 1, fx, 1, nx);
                            vDSP_vsma(fx, 1, &half_rz, out, 1, out, 1, nx);
                        }
                        if (z + 1u < nz) {
                            vDSP_vadd(dr, 1, dr + plane, 1, da, 1, nx);
                            vDSP_vsub(cr, 1, cr + plane, 1, cd, 1, nx);
                            vDSP_vmul(da, 1, cd, 1, fx, 1, nx);
                            vDSP_vsma(fx, 1, &half_rz, out, 1, out, 1, nx);
                        }
                    }
                    vDSP_vthr(out, 1, &zero, out, 1, nx);
                }
            });
        } else {
            dispatch_apply(parts, st->q_gcd, ^(size_t tid) {
                const uint32_t r0 = (uint32_t)(((uint64_t)total_rows * tid) / parts);
                const uint32_t r1 = (uint32_t)(((uint64_t)total_rows * (tid + 1u)) / parts);
                for (uint32_t r = r0; r < r1; r++) {
                    const uint32_t z = r / ny, y = r % ny;
                    const size_t base = (size_t)z * plane + (size_t)y * nx;
                    for (uint32_t x = 0u; x < nx; x++) {
                        const size_t id = base + x;
                        const float cc = cur[id];
                        const float dc = smvs_dop_d(cc, d0, beta, gamma, ni);
                        float fl = 0.0f;
                        if (x > 0u) {
                            float cn = cur[id - 1u];
                            fl += rx * 0.5f * (dc + smvs_dop_d(cn, d0, beta, gamma, ni)) * (cn - cc);
                        }
                        if (x + 1u < nx) {
                            float cn = cur[id + 1u];
                            fl += rx * 0.5f * (dc + smvs_dop_d(cn, d0, beta, gamma, ni)) * (cn - cc);
                        }
                        if (y > 0u) {
                            float cn = cur[id - nx];
                            fl += ry * 0.5f * (dc + smvs_dop_d(cn, d0, beta, gamma, ni)) * (cn - cc);
                        }
                        if (y + 1u < ny) {
                            float cn = cur[id + nx];
                            fl += ry * 0.5f * (dc + smvs_dop_d(cn, d0, beta, gamma, ni)) * (cn - cc);
                        }
                        if (nz > 1u) {
                            if (z > 0u) {
                                float cn = cur[id - plane];
                                fl += rz * 0.5f * (dc + smvs_dop_d(cn, d0, beta, gamma, ni)) * (cn - cc);
                            }
                            if (z + 1u < nz) {
                                float cn = cur[id + plane];
                                fl += rz * 0.5f * (dc + smvs_dop_d(cn, d0, beta, gamma, ni)) * (cn - cc);
                            }
                        }
                        float v = cc + fl;
                        nxt[id] = v < 0.0f ? 0.0f : v;
                    }
                }
            });
        }
        float *tmp = cur; cur = nxt; nxt = tmp;
    }
    memcpy(st->b_out0, cur, vox * sizeof(float));
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Case 5 Baselines: Philox4x32-10 Ensemble Monte Carlo (vForce / 10c GCD)
// ---------------------------------------------------------------------------

static inline void smvs_philox(uint32_t c0, uint32_t c1, uint32_t c2,
                               uint32_t c3, uint32_t k0, uint32_t k1,
                               uint32_t out[4])
{
    const uint32_t M0 = 0xD2511F53u, M1 = 0xCD9E8D57u;
    const uint32_t W0 = 0x9E3779B9u, W1 = 0xBB67AE85u;
    for (int r = 0; r < 10; r++) {
        uint64_t p0 = (uint64_t)M0 * (uint64_t)c0;
        uint64_t p1 = (uint64_t)M1 * (uint64_t)c2;
        uint32_t n0 = (uint32_t)(p1 >> 32) ^ c1 ^ k0;
        uint32_t n1 = (uint32_t)p1;
        uint32_t n2 = (uint32_t)(p0 >> 32) ^ c3 ^ k1;
        uint32_t n3 = (uint32_t)p0;
        c0 = n0; c1 = n1; c2 = n2; c3 = n3;
        k0 += W0; k1 += W1;
    }
    out[0] = c0; out[1] = c1; out[2] = c2; out[3] = c3;
}

static bm_status base_emc_run_cpu(BmSemiVsState *st, int use_vforce)
{
    const bm_semi_emc_params *p = &st->p_emc;
    const uint32_t np = p->n_particles;
    const double kbt = SMVS_KB_EV * (double)p->temp_k;
    const float ck = (float)(SMVS_HBAR2_OVER_2M0_NM2 / (double)p->m_eff);
    const float vel_pref = (float)((2.0 * (double)ck) / SMVS_HBAR_EV_FS);
    const float dk_pref = (float)(1.0 / SMVS_HBAR_EV_FS);
    const double nq1 = 1.0 / expm1((double)p->hw_op1_ev / kbt);
    const double nq2 = 1.0 / expm1((double)p->hw_op2_ev / kbt);
    const float c_ac_t = (float)((double)p->c_ac * (double)p->temp_k);
    const float cop1_a = (float)((double)p->c_op1 * nq1);
    const float cop1_e = (float)((double)p->c_op1 * (nq1 + 1.0));
    const float cop2_a = (float)((double)p->c_op2 * nq2);
    const float cop2_e = (float)((double)p->c_op2 * (nq2 + 1.0));
    const float beta2 = p->beta_bh_nm * p->beta_bh_nm;
    const float alpha = p->alpha_kane, g0 = p->gamma0_fs, dt_step = p->dt_fs;
    const float hw1 = p->hw_op1_ev, hw2 = p->hw_op2_ev, c_imp = p->c_imp;
    const float ex_u = p->efield_x, ey_u = p->efield_y, ez_u = p->efield_z;
    const uint32_t k0_rng = p->seed_lo, k1_rng = p->seed_hi;
    const float inv24 = 1.0f / 16777216.0f;

    const float *pos_in = st->b_in0, *k_in = st->b_in1;
    float *pos_out = st->b_out0, *k_out = st->b_out1;
    float *vel_out = st->b_out2, *en_out = st->b_out3;
    uint32_t *sc_out = st->b_uout0;
    const uint32_t parts = SMVS_PARTS;

    dispatch_apply(parts, st->q_gcd, ^(size_t tid) {
        const uint32_t lo = (uint32_t)(((uint64_t)np * tid) / parts);
        const uint32_t hi = (uint32_t)(((uint64_t)np * (tid + 1u)) / parts);
        if (use_vforce) {
            // Batched chunks of 128 particles using Accelerate vForce vvlogf/vvsincosf/vvsqrtf
            const uint32_t CH = 128u;
            float *thr = st->w0 + tid * st->thr_stride;
            float *u_log = thr;
            float *l_out = u_log + CH;
            float *phi_a = l_out + CH;
            float *s_phi = phi_a + CH;
            float *c_phi = s_phi + CH;
            float *sq_in = c_phi + CH;
            float *sq_o = sq_in + CH;
            float *b_px = sq_o + CH, *b_py = b_px + CH, *b_pz = b_py + CH;
            float *b_kx = b_pz + CH, *b_ky = b_kx + CH, *b_kz = b_ky + CH;
            float *b_tr = b_kz + CH;
            uint32_t rw_y[128], rw_z[128], b_sc[128];

            for (uint32_t base = lo; base < hi; base += CH) {
                uint32_t m = hi - base;
                if (m > CH) m = CH;
                int mi = (int)m;
                for (uint32_t i = 0u; i < m; i++) {
                    size_t i3 = (size_t)(base + i) * 3u;
                    b_px[i] = pos_in[i3]; b_py[i] = pos_in[i3 + 1u]; b_pz[i] = pos_in[i3 + 2u];
                    b_kx[i] = k_in[i3];   b_ky[i] = k_in[i3 + 1u];   b_kz[i] = k_in[i3 + 2u];
                    b_sc[i] = 0u;
                }
                for (uint32_t step = 0u; step < p->n_steps; step++) {
                    for (uint32_t i = 0u; i < m; i++) b_tr[i] = dt_step;
                    for (uint32_t sub = 0u; sub < 16u; sub++) {
                        int any = 0;
                        for (uint32_t i = 0u; i < m; i++) {
                            if (b_tr[i] > 0.0f) {
                                any = 1;
                                uint32_t rw[4];
                                smvs_philox(base + i, step, sub, 0u, k0_rng, k1_rng, rw);
                                u_log[i] = ((float)(rw[0] >> 8u) + 0.5f) * inv24;
                                rw_y[i] = rw[1]; rw_z[i] = rw[2];
                                phi_a[i] = (float)(rw[3] >> 8u) * inv24 * (float)SMVS_TWO_PI;
                            } else {
                                u_log[i] = 1.0f;
                                phi_a[i] = 0.0f;
                            }
                        }
                        if (!any) break;
                        vvlogf(l_out, u_log, &mi);
                        vvsincosf(s_phi, c_phi, phi_a, &mi);
                        for (uint32_t i = 0u; i < m; i++) {
                            if (!(b_tr[i] > 0.0f)) continue;
                            float dt_f = -l_out[i] / g0;
                            int do_s = dt_f < b_tr[i];
                            float dt = do_s ? dt_f : b_tr[i];
                            float dkx = -(ex_u * dk_pref) * dt;
                            float dky = -(ey_u * dk_pref) * dt;
                            float dkz = -(ez_u * dk_pref) * dt;
                            float kmx = b_kx[i] + 0.5f * dkx, kmy = b_ky[i] + 0.5f * dky, kmz = b_kz[i] + 0.5f * dkz;
                            float gm = ck * (kmx * kmx + kmy * kmy + kmz * kmz);
                            float v_fac = (vel_pref * dt) / sqrtf(1.0f + 4.0f * alpha * gm);
                            b_px[i] += kmx * v_fac; b_py[i] += kmy * v_fac; b_pz[i] += kmz * v_fac;
                            b_kx[i] += dkx; b_ky[i] += dky; b_kz[i] += dkz;
                            b_tr[i] = do_s ? (b_tr[i] - dt) : 0.0f;
                            if (do_s) {
                                float k2 = b_kx[i] * b_kx[i] + b_ky[i] * b_ky[i] + b_kz[i] * b_kz[i];
                                float gam = ck * k2;
                                float disc = sqrtf(1.0f + 4.0f * alpha * gam);
                                float en = (2.0f * gam) / (1.0f + disc);
                                float dos0 = sqrtf(gam) * disc;
                                float g_ac = c_ac_t * dos0;
                                float ea1 = en + hw1, ga1 = ea1 * (1.0f + alpha * ea1);
                                float g_o1a = cop1_a * sqrtf(ga1) * (1.0f + 2.0f * alpha * ea1);
                                float g_o1e = en > hw1 ? cop1_e * sqrtf((en - hw1) * (1.0f + alpha * (en - hw1))) * (1.0f + 2.0f * alpha * (en - hw1)) : 0.0f;
                                float ea2 = en + hw2, ga2 = ea2 * (1.0f + alpha * ea2);
                                float g_o2a = cop2_a * sqrtf(ga2) * (1.0f + 2.0f * alpha * ea2);
                                float g_o2e = en > hw2 ? cop2_e * sqrtf((en - hw2) * (1.0f + alpha * (en - hw2))) * (1.0f + 2.0f * alpha * (en - hw2)) : 0.0f;
                                float g_imp = c_imp > 0.0f ? (c_imp * dos0) / (beta2 * (beta2 + 4.0f * k2)) : 0.0f;
                                float g_tot = g_ac + g_o1a + g_o1e + g_o2a + g_o2e + g_imp;
                                float g_cap = g_tot > g0 ? g_tot : g0;
                                float rp = (float)(rw_y[i] >> 8u) * inv24 * g_cap;
                                if (rp < g_tot) {
                                    b_sc[i]++;
                                    float u_th = (float)(rw_z[i] >> 8u) * inv24;
                                    float t1 = g_ac, t2 = t1 + g_o1a, t3 = t2 + g_o1e, t4 = t3 + g_o2a, t5 = t4 + g_o2e;
                                    if (rp >= t5) {
                                        float kmag = sqrtf(k2);
                                        if (kmag > 1e-12f) {
                                            float den_bh = 1.0f + (4.0f * k2 / beta2) * u_th;
                                            float cth = 1.0f - (2.0f * (1.0f - u_th)) / den_bh;
                                            if (cth > 1.0f) cth = 1.0f;
                                            if (cth < -1.0f) cth = -1.0f;
                                            float sth = sqrtf(fmaxf(0.0f, 1.0f - cth * cth));
                                            float ux = b_kx[i] / kmag, uy = b_ky[i] / kmag, uz = b_kz[i] / kmag;
                                            float p1x, p1y, p1z;
                                            if (fabsf(uz) < 0.9f) {
                                                float pn = sqrtf(ux * ux + uy * uy);
                                                p1x = -uy / pn; p1y = ux / pn; p1z = 0.0f;
                                            } else {
                                                float pn = sqrtf(uy * uy + uz * uz);
                                                p1x = 0.0f; p1y = -uz / pn; p1z = uy / pn;
                                            }
                                            float p2x = uy * p1z - uz * p1y, p2y = uz * p1x - ux * p1z, p2z = ux * p1y - uy * p1x;
                                            float a1 = sth * c_phi[i], a2 = sth * s_phi[i];
                                            b_kx[i] = kmag * (cth * ux + a1 * p1x + a2 * p2x);
                                            b_ky[i] = kmag * (cth * uy + a1 * p1y + a2 * p2y);
                                            b_kz[i] = kmag * (cth * uz + a1 * p1z + a2 * p2z);
                                        }
                                    } else {
                                        float en_n = en;
                                        if (rp < t1) en_n = en;
                                        else if (rp < t2) en_n = en + hw1;
                                        else if (rp < t3) en_n = en - hw1;
                                        else if (rp < t4) en_n = en + hw2;
                                        else en_n = en - hw2;
                                        if (en_n < 0.0f) en_n = 0.0f;
                                        float km_n = sqrtf((en_n * (1.0f + alpha * en_n)) / ck);
                                        float cth = 2.0f * u_th - 1.0f;
                                        float sth = sqrtf(fmaxf(0.0f, 1.0f - cth * cth));
                                        b_kx[i] = km_n * sth * c_phi[i];
                                        b_ky[i] = km_n * sth * s_phi[i];
                                        b_kz[i] = km_n * cth;
                                    }
                                }
                            }
                        }
                    }
                    for (uint32_t i = 0u; i < m; i++) {
                        if (b_tr[i] > 0.0f) {
                            float dt = b_tr[i];
                            float dkx = -(ex_u * dk_pref) * dt, dky = -(ey_u * dk_pref) * dt, dkz = -(ez_u * dk_pref) * dt;
                            float kmx = b_kx[i] + 0.5f * dkx, kmy = b_ky[i] + 0.5f * dky, kmz = b_kz[i] + 0.5f * dkz;
                            float v_fac = (vel_pref * dt) / sqrtf(1.0f + 4.0f * alpha * ck * (kmx * kmx + kmy * kmy + kmz * kmz));
                            b_px[i] += kmx * v_fac; b_py[i] += kmy * v_fac; b_pz[i] += kmz * v_fac;
                            b_kx[i] += dkx; b_ky[i] += dky; b_kz[i] += dkz;
                        }
                    }
                }
                for (uint32_t i = 0u; i < m; i++) {
                    sq_in[i] = 1.0f + 4.0f * alpha * ck * (b_kx[i] * b_kx[i] + b_ky[i] * b_ky[i] + b_kz[i] * b_kz[i]);
                }
                vvsqrtf(sq_o, sq_in, &mi);
                for (uint32_t i = 0u; i < m; i++) {
                    size_t pid = base + i, i3 = pid * 3u;
                    float gamf = ck * (b_kx[i] * b_kx[i] + b_ky[i] * b_ky[i] + b_kz[i] * b_kz[i]);
                    pos_out[i3] = b_px[i]; pos_out[i3 + 1u] = b_py[i]; pos_out[i3 + 2u] = b_pz[i];
                    k_out[i3] = b_kx[i];   k_out[i3 + 1u] = b_ky[i];   k_out[i3 + 2u] = b_kz[i];
                    vel_out[i3] = b_kx[i] * vel_pref / sq_o[i];
                    vel_out[i3 + 1u] = b_ky[i] * vel_pref / sq_o[i];
                    vel_out[i3 + 2u] = b_kz[i] * vel_pref / sq_o[i];
                    en_out[pid] = (2.0f * gamf) / (1.0f + sq_o[i]);
                    sc_out[pid] = b_sc[i];
                }
            }
        } else {
            for (uint32_t pid = lo; pid < hi; pid++) {
                size_t i3 = (size_t)pid * 3u;
                float px = pos_in[i3], py = pos_in[i3 + 1u], pz = pos_in[i3 + 2u];
                float kx = k_in[i3], ky = k_in[i3 + 1u], kz = k_in[i3 + 2u];
                uint32_t n_sc = 0u;
                for (uint32_t step = 0u; step < p->n_steps; step++) {
                    float tr = dt_step;
                    for (uint32_t sub = 0u; sub < 16u && tr > 0.0f; sub++) {
                        uint32_t rw[4];
                        smvs_philox(pid, step, sub, 0u, k0_rng, k1_rng, rw);
                        float dt_f = -logf(((float)(rw[0] >> 8u) + 0.5f) * inv24) / g0;
                        int do_s = dt_f < tr;
                        float dt = do_s ? dt_f : tr;
                        float dkx = -(ex_u * dk_pref) * dt, dky = -(ey_u * dk_pref) * dt, dkz = -(ez_u * dk_pref) * dt;
                        float kmx = kx + 0.5f * dkx, kmy = ky + 0.5f * dky, kmz = kz + 0.5f * dkz;
                        float gm = ck * (kmx * kmx + kmy * kmy + kmz * kmz);
                        float vf = (vel_pref * dt) / sqrtf(1.0f + 4.0f * alpha * gm);
                        px += kmx * vf; py += kmy * vf; pz += kmz * vf;
                        kx += dkx; ky += dky; kz += dkz;
                        tr = do_s ? (tr - dt) : 0.0f;
                        if (do_s) {
                            float k2 = kx * kx + ky * ky + kz * kz, gam = ck * k2;
                            float disc = sqrtf(1.0f + 4.0f * alpha * gam);
                            float en = (2.0f * gam) / (1.0f + disc), dos0 = sqrtf(gam) * disc;
                            float g_ac = c_ac_t * dos0;
                            float ea1 = en + hw1, g_o1a = cop1_a * sqrtf(ea1 * (1.0f + alpha * ea1)) * (1.0f + 2.0f * alpha * ea1);
                            float g_o1e = en > hw1 ? cop1_e * sqrtf((en - hw1) * (1.0f + alpha * (en - hw1))) * (1.0f + 2.0f * alpha * (en - hw1)) : 0.0f;
                            float ea2 = en + hw2, g_o2a = cop2_a * sqrtf(ea2 * (1.0f + alpha * ea2)) * (1.0f + 2.0f * alpha * ea2);
                            float g_o2e = en > hw2 ? cop2_e * sqrtf((en - hw2) * (1.0f + alpha * (en - hw2))) * (1.0f + 2.0f * alpha * (en - hw2)) : 0.0f;
                            float g_imp = c_imp > 0.0f ? (c_imp * dos0) / (beta2 * (beta2 + 4.0f * k2)) : 0.0f;
                            float g_tot = g_ac + g_o1a + g_o1e + g_o2a + g_o2e + g_imp;
                            float rp = (float)(rw[1] >> 8u) * inv24 * (g_tot > g0 ? g_tot : g0);
                            if (rp < g_tot) {
                                n_sc++;
                                float u_th = (float)(rw[2] >> 8u) * inv24;
                                float phi = (float)(rw[3] >> 8u) * inv24 * (float)SMVS_TWO_PI;
                                float sp = sinf(phi), cp = cosf(phi);
                                float t1 = g_ac, t2 = t1 + g_o1a, t3 = t2 + g_o1e, t4 = t3 + g_o2a, t5 = t4 + g_o2e;
                                if (rp >= t5) {
                                    float kmag = sqrtf(k2);
                                    if (kmag > 1e-12f) {
                                        float cth = 1.0f - (2.0f * (1.0f - u_th)) / (1.0f + (4.0f * k2 / beta2) * u_th);
                                        if (cth > 1.0f) cth = 1.0f;
                                        if (cth < -1.0f) cth = -1.0f;
                                        float sth = sqrtf(fmaxf(0.0f, 1.0f - cth * cth));
                                        float ux = kx / kmag, uy = ky / kmag, uz = kz / kmag;
                                        float p1x, p1y, p1z;
                                        if (fabsf(uz) < 0.9f) {
                                            float pn = sqrtf(ux * ux + uy * uy);
                                            p1x = -uy / pn; p1y = ux / pn; p1z = 0.0f;
                                        } else {
                                            float pn = sqrtf(uy * uy + uz * uz);
                                            p1x = 0.0f; p1y = -uz / pn; p1z = uy / pn;
                                        }
                                        float p2x = uy * p1z - uz * p1y, p2y = uz * p1x - ux * p1z, p2z = ux * p1y - uy * p1x;
                                        kx = kmag * (cth * ux + sth * cp * p1x + sth * sp * p2x);
                                        ky = kmag * (cth * uy + sth * cp * p1y + sth * sp * p2y);
                                        kz = kmag * (cth * uz + sth * cp * p1z + sth * sp * p2z);
                                    }
                                } else {
                                    float en_n = en;
                                    if (rp < t1) en_n = en;
                                    else if (rp < t2) en_n = en + hw1;
                                    else if (rp < t3) en_n = en - hw1;
                                    else if (rp < t4) en_n = en + hw2;
                                    else en_n = en - hw2;
                                    if (en_n < 0.0f) en_n = 0.0f;
                                    float km_n = sqrtf((en_n * (1.0f + alpha * en_n)) / ck);
                                    float cth = 2.0f * u_th - 1.0f;
                                    float sth = sqrtf(fmaxf(0.0f, 1.0f - cth * cth));
                                    kx = km_n * sth * cp; ky = km_n * sth * sp; kz = km_n * cth;
                                }
                            }
                        }
                    }
                    if (tr > 0.0f) {
                        float dkx = -(ex_u * dk_pref) * tr, dky = -(ey_u * dk_pref) * tr, dkz = -(ez_u * dk_pref) * tr;
                        float kmx = kx + 0.5f * dkx, kmy = ky + 0.5f * dky, kmz = kz + 0.5f * dkz;
                        float vf = (vel_pref * tr) / sqrtf(1.0f + 4.0f * alpha * ck * (kmx * kmx + kmy * kmy + kmz * kmz));
                        px += kmx * vf; py += kmy * vf; pz += kmz * vf;
                        kx += dkx; ky += dky; kz += dkz;
                    }
                }
                float gamf = ck * (kx * kx + ky * ky + kz * kz);
                float df = sqrtf(1.0f + 4.0f * alpha * gamf);
                pos_out[i3] = px; pos_out[i3 + 1u] = py; pos_out[i3 + 2u] = pz;
                k_out[i3] = kx; k_out[i3 + 1u] = ky; k_out[i3 + 2u] = kz;
                vel_out[i3] = kx * vel_pref / df; vel_out[i3 + 1u] = ky * vel_pref / df; vel_out[i3 + 2u] = kz * vel_pref / df;
                en_out[pid] = (2.0f * gamf) / (1.0f + df);
                sc_out[pid] = n_sc;
            }
        }
    });
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Case 6 Baselines: Hopkins SOCS Litho & Adjoint OPC (vDSP 2D FFT / 10c GCD)
// ---------------------------------------------------------------------------

static void smvs_fft1d_c32(float *re, float *im, uint32_t N, int inv,
                           const float *tw_re, const float *tw_im)
{
    for (uint32_t i = 1u, j = 0u; i < N; i++) {
        uint32_t bit = N >> 1u;
        for (; j & bit; bit >>= 1u) j ^= bit;
        j ^= bit;
        if (i < j) {
            float tr = re[i], ti = im[i];
            re[i] = re[j]; im[i] = im[j];
            re[j] = tr; im[j] = ti;
        }
    }
    const float sgn = inv ? -1.0f : 1.0f;
    for (uint32_t len = 2u; len <= N; len <<= 1u) {
        uint32_t half = len >> 1u, step = N / len;
        for (uint32_t i = 0u; i < N; i += len) {
            for (uint32_t j = 0u; j < half; j++) {
                float wr = tw_re[j * step], wi = sgn * tw_im[j * step];
                float ur = re[i + j], ui = im[i + j];
                float vr = re[i + j + half], vi = im[i + j + half];
                float tr = wr * vr - wi * vi, ti = wr * vi + wi * vr;
                re[i + j] = ur + tr; im[i + j] = ui + ti;
                re[i + j + half] = ur - tr; im[i + j + half] = ui - ti;
            }
        }
    }
    if (inv) {
        const float sc = 1.0f / (float)N;
        for (uint32_t i = 0u; i < N; i++) { re[i] *= sc; im[i] *= sc; }
    }
}

static void smvs_fft2d_gcd(float *re, float *im, uint32_t N, int inv,
                           const float *tw_re, const float *tw_im,
                           float *col_re, float *col_im)
{
    for (uint32_t y = 0u; y < N; y++) {
        smvs_fft1d_c32(re + (size_t)y * N, im + (size_t)y * N, N, inv, tw_re, tw_im);
    }
    for (uint32_t x = 0u; x < N; x++) {
        for (uint32_t y = 0u; y < N; y++) {
            col_re[y] = re[(size_t)y * N + x];
            col_im[y] = im[(size_t)y * N + x];
        }
        smvs_fft1d_c32(col_re, col_im, N, inv, tw_re, tw_im);
        for (uint32_t y = 0u; y < N; y++) {
            re[(size_t)y * N + x] = col_re[y];
            im[(size_t)y * N + x] = col_im[y];
        }
    }
}

static bm_status base_litho_run_cpu(BmSemiVsState *st, int use_vdsp)
{
    const bm_semi_litho_params *p = &st->p_litho;
    const uint32_t N = p->n, K = p->n_modes, S = p->n_steps, mn = N - 1u;
    const size_t pix = (size_t)N * N;
    const float alpha = p->resist_alpha, thresh = p->resist_thresh;
    const float eta = p->step_size, lam = p->reg_lambda;
    const float inv_n2 = 1.0f / (float)pix;
    const vDSP_Length lg = st->vdsp_log2;

    const float *mask_in = st->b_in0, *tgt = st->b_in1;
    const float *hk_re = st->w0, *hk_im = st->w1;
    const float *wi = st->b_in3;
    float *mask_o = st->b_out0, *aer_o = st->b_out1, *res_o = st->b_out2;
    float *mh_re = st->w2, *mh_im = st->w2 + pix;
    float *ek_re = st->w3, *ek_im = st->w3 + (size_t)K * pix;
    float *gk_re = st->w4, *gk_im = st->w4 + (size_t)K * pix;
    float *g_img = st->w5;
    memcpy(mask_o, mask_in, pix * sizeof(float));

    const uint32_t kparts = SMVS_PARTS < K ? SMVS_PARTS : K;

    for (uint32_t step = 0u; step <= S; step++) {
        // 1. M_hat = FFT2(M)
        memcpy(mh_re, mask_o, pix * sizeof(float));
        memset(mh_im, 0, pix * sizeof(float));
        if (use_vdsp) {
            DSPSplitComplex mh = {mh_re, mh_im};
            vDSP_fft2d_zip(st->vdsp_fft, &mh, 1, 0, lg, lg, kFFTDirection_Forward);
        } else {
            smvs_fft2d_gcd(mh_re, mh_im, N, 0, st->tw_re, st->tw_im, st->w5 + pix, st->w5 + pix + N);
        }
        // 2. E_k = IFFT2(H_k * M_hat) across K modes in parallel
        dispatch_apply(kparts, st->q_gcd, ^(size_t tid) {
            const uint32_t k0 = (uint32_t)(((uint64_t)K * tid) / kparts);
            const uint32_t k1 = (uint32_t)(((uint64_t)K * (tid + 1u)) / kparts);
            float *cr = st->w5 + pix + tid * (2u * N);
            float *ci = cr + N;
            for (uint32_t k = k0; k < k1; k++) {
                const size_t off = (size_t)k * pix;
                const float *hr = hk_re + off, *hi = hk_im + off;
                float *er = ek_re + off, *ei = ek_im + off;
                if (use_vdsp) {
                    DSPSplitComplex h = {(float *)hr, (float *)hi};
                    DSPSplitComplex m = {mh_re, mh_im};
                    DSPSplitComplex e = {er, ei};
                    vDSP_zvmul(&h, 1, &m, 1, &e, 1, pix, 1);
                    vDSP_fft2d_zip(st->vdsp_fft, &e, 1, 0, lg, lg, kFFTDirection_Inverse);
                    vDSP_vsmul(er, 1, &inv_n2, er, 1, pix);
                    vDSP_vsmul(ei, 1, &inv_n2, ei, 1, pix);
                } else {
                    for (size_t i = 0u; i < pix; i++) {
                        er[i] = hr[i] * mh_re[i] - hi[i] * mh_im[i];
                        ei[i] = hr[i] * mh_im[i] + hi[i] * mh_re[i];
                    }
                    smvs_fft2d_gcd(er, ei, N, 1, st->tw_re, st->tw_im, cr, ci);
                }
            }
        });
        // 3. Aerial I, Resist R, g_I
        dispatch_apply(SMVS_PARTS, st->q_gcd, ^(size_t tid) {
            const size_t i0 = (pix * tid) / SMVS_PARTS;
            const size_t i1 = (pix * (tid + 1u)) / SMVS_PARTS;
            for (size_t i = i0; i < i1; i++) {
                float iv = 0.0f;
                for (uint32_t k = 0u; k < K; k++) {
                    float er = ek_re[(size_t)k * pix + i], ei = ek_im[(size_t)k * pix + i];
                    iv = fmaf(wi[k], er * er + ei * ei, iv);
                }
                aer_o[i] = iv;
                float z = alpha * (iv - thresh);
                float rv = z >= 0.0f ? (1.0f / (1.0f + expf(-z))) : (expf(z) / (1.0f + expf(z)));
                res_o[i] = rv;
                g_img[i] = alpha * (rv - tgt[i]) * rv * (1.0f - rv);
            }
        });
        if (step == S) break;

        // 4. G_k = FFT2(g_I * E_k) across K modes in parallel
        dispatch_apply(kparts, st->q_gcd, ^(size_t tid) {
            const uint32_t k0 = (uint32_t)(((uint64_t)K * tid) / kparts);
            const uint32_t k1 = (uint32_t)(((uint64_t)K * (tid + 1u)) / kparts);
            float *cr = st->w5 + pix + tid * (2u * N);
            float *ci = cr + N;
            for (uint32_t k = k0; k < k1; k++) {
                const size_t off = (size_t)k * pix;
                float *gr = gk_re + off, *gi = gk_im + off;
                const float *er = ek_re + off, *ei = ek_im + off;
                if (use_vdsp) {
                    vDSP_vmul(er, 1, g_img, 1, gr, 1, pix);
                    vDSP_vmul(ei, 1, g_img, 1, gi, 1, pix);
                    DSPSplitComplex g = {gr, gi};
                    vDSP_fft2d_zip(st->vdsp_fft, &g, 1, 0, lg, lg, kFFTDirection_Forward);
                } else {
                    for (size_t i = 0u; i < pix; i++) {
                        gr[i] = er[i] * g_img[i];
                        gi[i] = ei[i] * g_img[i];
                    }
                    smvs_fft2d_gcd(gr, gi, N, 0, st->tw_re, st->tw_im, cr, ci);
                }
            }
        });
        // 5. A_hat = sum_k mu_k conj(H_k) G_k
        dispatch_apply(SMVS_PARTS, st->q_gcd, ^(size_t tid) {
            const size_t i0 = (pix * tid) / SMVS_PARTS;
            const size_t i1 = (pix * (tid + 1u)) / SMVS_PARTS;
            for (size_t i = i0; i < i1; i++) {
                float ar = 0.0f, ai = 0.0f;
                for (uint32_t k = 0u; k < K; k++) {
                    size_t o = (size_t)k * pix + i;
                    float hr = hk_re[o], hi = hk_im[o], gr = gk_re[o], gi = gk_im[o];
                    ar = fmaf(wi[k], hr * gr + hi * gi, ar);
                    ai = fmaf(wi[k], hr * gi - hi * gr, ai);
                }
                mh_re[i] = ar;
                mh_im[i] = ai;
            }
        });
        if (use_vdsp) {
            DSPSplitComplex mh = {mh_re, mh_im};
            vDSP_fft2d_zip(st->vdsp_fft, &mh, 1, 0, lg, lg, kFFTDirection_Inverse);
            vDSP_vsmul(mh_re, 1, &inv_n2, mh_re, 1, pix);
        } else {
            smvs_fft2d_gcd(mh_re, mh_im, N, 1, st->tw_re, st->tw_im, st->w5 + pix, st->w5 + pix + N);
        }
        // 6. Mask update + Tikhonov Laplacian
        dispatch_apply(SMVS_PARTS, st->q_gcd, ^(size_t tid) {
            const uint32_t y0 = (uint32_t)(((uint64_t)N * tid) / SMVS_PARTS);
            const uint32_t y1 = (uint32_t)(((uint64_t)N * (tid + 1u)) / SMVS_PARTS);
            for (uint32_t y = y0; y < y1; y++) {
                const uint32_t ym = (y - 1u) & mn, yp = (y + 1u) & mn;
                for (uint32_t x = 0u; x < N; x++) {
                    const size_t id = (size_t)y * N + x;
                    float g = 2.0f * mh_re[id];
                    if (lam > 0.0f) {
                        float lap = mask_o[(size_t)y * N + ((x - 1u) & mn)] +
                                    mask_o[(size_t)y * N + ((x + 1u) & mn)] +
                                    mask_o[(size_t)ym * N + x] +
                                    mask_o[(size_t)yp * N + x] - 4.0f * mask_o[id];
                        g -= lam * lap;
                    }
                    g_img[id] = g;
                }
            }
        });
        for (size_t i = 0u; i < pix; i++) {
            float mv = mask_o[i] - eta * g_img[i];
            if (mv < 0.0f) mv = 0.0f;
            else if (mv > 1.0f) mv = 1.0f;
            mask_o[i] = mv;
        }
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Apple MPSGraph Builders (Cases 1, 4, and 6; ex1/ex0/l1/l0 + .ev)
// ---------------------------------------------------------------------------

static MPSGraphTensor *smvs_mg_bern(MPSGraph *g, MPSGraphTensor *d)
{
    MPSGraphTensor *ax = [g absoluteWithTensor:d name:nil];
    MPSGraphTensor *t_eps = [g constantWithScalar:1.0e-3 dataType:MPSDataTypeFloat32];
    MPSGraphTensor *t_hi = [g constantWithScalar:80.0 dataType:MPSDataTypeFloat32];
    MPSGraphTensor *t_lo = [g constantWithScalar:-80.0 dataType:MPSDataTypeFloat32];
    MPSGraphTensor *t_1 = [g constantWithScalar:1.0 dataType:MPSDataTypeFloat32];
    MPSGraphTensor *t_0 = [g constantWithScalar:0.0 dataType:MPSDataTypeFloat32];
    MPSGraphTensor *t_half = [g constantWithScalar:0.5 dataType:MPSDataTypeFloat32];
    MPSGraphTensor *t_12 = [g constantWithScalar:(1.0 / 12.0) dataType:MPSDataTypeFloat32];
    MPSGraphTensor *d2 = [g multiplicationWithPrimaryTensor:d secondaryTensor:d name:nil];
    MPSGraphTensor *poly = [g additionWithPrimaryTensor:
        [g subtractionWithPrimaryTensor:t_1 secondaryTensor:[g multiplicationWithPrimaryTensor:t_half secondaryTensor:d name:nil] name:nil]
                                        secondaryTensor:[g multiplicationWithPrimaryTensor:t_12 secondaryTensor:d2 name:nil] name:nil];
    MPSGraphTensor *dc = [g clampWithTensor:d minValueTensor:t_lo maxValueTensor:t_hi name:nil];
    MPSGraphTensor *den = [g subtractionWithPrimaryTensor:[g exponentWithTensor:dc name:nil] secondaryTensor:t_1 name:nil];
    MPSGraphTensor *is_sm = [g lessThanWithPrimaryTensor:ax secondaryTensor:t_eps name:nil];
    MPSGraphTensor *safe_den = [g selectWithPredicateTensor:is_sm truePredicateTensor:t_1 falsePredicateTensor:den name:nil];
    MPSGraphTensor *q = [g divisionWithPrimaryTensor:dc secondaryTensor:safe_den name:nil];
    MPSGraphTensor *r = [g selectWithPredicateTensor:is_sm truePredicateTensor:poly falsePredicateTensor:q name:nil];
    r = [g selectWithPredicateTensor:[g greaterThanWithPrimaryTensor:d secondaryTensor:t_hi name:nil] truePredicateTensor:t_0 falsePredicateTensor:r name:nil];
    r = [g selectWithPredicateTensor:[g lessThanWithPrimaryTensor:d secondaryTensor:t_lo name:nil] truePredicateTensor:[g negativeWithTensor:d name:nil] falsePredicateTensor:r name:nil];
    return r;
}

static void build_dd_mpsgraphs(BmSemiVsState *st)
{
    const bm_semi_dd_params *p = &st->p_dd;
    const uint32_t nx = p->nx, ny = p->ny;
    const size_t cells = (size_t)nx * ny;
    NSArray<NSNumber *> *sh = @[@(ny), @(nx)];

    const double vt = p->v_thermal > 0.0f ? (double)p->v_thermal : 0.02585199;
    const double ni = (double)p->ni;
    const double n_scale = p->n_ref > 0.0f ? (double)p->n_ref : ni;
    const double eps_si = p->eps_si > 0.0f ? (double)p->eps_si : 1.03594e-12;
    const double q_chg = p->q_charge > 0.0f ? (double)p->q_charge : SMVS_Q_E;
    const double mu_n0 = (double)p->mu_n0, mu_p0 = (double)p->mu_p0;
    const double vs_n = p->v_sat_n > 0.0f ? (double)p->v_sat_n : 1.07e7;
    const double vs_p = p->v_sat_p > 0.0f ? (double)p->v_sat_p : 8.37e6;
    const double dx = (double)p->dx, dy = (double)p->dy;
    const double inv_dx2 = 1.0 / (dx * dx), inv_dy2 = 1.0 / (dy * dy);
    const double a0 = inv_dx2 > inv_dy2 ? inv_dx2 : inv_dy2;
    const double wx = inv_dx2 / a0, wy = inv_dy2 / a0;
    const double ni_n = ni / n_scale, ni2_n = ni_n * ni_n;
    const double kp = (q_chg * n_scale) / (eps_si * vt * a0);
    const double rsn = 1.0 / (vt * mu_n0 * a0), rsp = 1.0 / (vt * mu_p0 * a0);
    const double can = (double)p->c_auger_n * n_scale * n_scale;
    const double cap = (double)p->c_auger_p * n_scale * n_scale;
    const double cen_x = (mu_n0 * vt) / (dx * vs_n), cen_y = (mu_n0 * vt) / (dy * vs_n);
    const double cep_x = (mu_p0 * vt) / (dx * vs_p), cep_y = (mu_p0 * vt) / (dy * vs_p);
    const double om_p = p->omega_p > 0.0f ? (double)p->omega_p : 1.5;
    const double om_c = p->omega_c > 0.0f ? (double)p->omega_c : 1.0;
    const double dmax = p->damp_max_vt > 0.0f ? (double)p->damp_max_vt : 2.0;

    // Precompute red/black interior masks, y-boundary weight mask, and initial fields
    float *red_m = (float *)calloc(cells, sizeof(float));
    float *blk_m = (float *)calloc(cells, sizeof(float));
    float *wy_top = (float *)calloc(cells, sizeof(float));
    float *wy_bot = (float *)calloc(cells, sizeof(float));
    float *dop_n = (float *)calloc(cells, sizeof(float));
    float *psi0 = (float *)calloc(cells, sizeof(float));
    float *n0 = (float *)calloc(cells, sizeof(float));
    float *p0 = (float *)calloc(cells, sizeof(float));
    if (!red_m || !blk_m || !wy_top || !wy_bot || !dop_n || !psi0 || !n0 || !p0) {
        free(red_m); free(blk_m); free(wy_top); free(wy_bot);
        free(dop_n); free(psi0); free(n0); free(p0);
        return;
    }
    for (uint32_t y = 0u; y < ny; y++) {
        for (uint32_t x = 0u; x < nx; x++) {
            size_t id = (size_t)y * nx + x;
            if (x > 0u && x + 1u < nx) {
                if (((y + x) & 1u) == 0u) red_m[id] = 1.0f;
                else blk_m[id] = 1.0f;
            }
            wy_top[id] = y > 0u ? (float)wy : 0.0f;
            wy_bot[id] = y + 1u < ny ? (float)wy : 0.0f;
            double dn = (double)st->b_in0[id] / n_scale;
            dop_n[id] = (float)dn;
            double h = 0.5 * fabs(dn), s = h + hypot(h, ni_n);
            n0[id] = (float)(dn >= 0.0 ? s : (ni2_n / s));
            p0[id] = (float)(dn >= 0.0 ? (ni2_n / s) : s);
            double pbi = asinh(dn / (2.0 * ni_n));
            double fr = (double)x / (double)(nx - 1u);
            psi0[id] = (float)(pbi + ((1.0 - fr) * (double)p->v_left + fr * (double)p->v_right) / vt);
        }
    }
    memcpy(st->mg_in0.contents, psi0, cells * sizeof(float));
    memcpy(st->mg_in1.contents, n0, cells * sizeof(float));
    memcpy(st->mg_in2.contents, p0, cells * sizeof(float));
    NSData *d_red = [NSData dataWithBytes:red_m length:cells * sizeof(float)];
    NSData *d_blk = [NSData dataWithBytes:blk_m length:cells * sizeof(float)];
    NSData *d_wyt = [NSData dataWithBytes:wy_top length:cells * sizeof(float)];
    NSData *d_wyb = [NSData dataWithBytes:wy_bot length:cells * sizeof(float)];
    NSData *d_dop = [NSData dataWithBytes:dop_n length:cells * sizeof(float)];
    free(red_m); free(blk_m); free(wy_top); free(wy_bot);
    free(dop_n); free(psi0); free(n0); free(p0);

    MPSGraphTensorData *td_i_psi = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_in0 shape:sh dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_i_n   = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_in1 shape:sh dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_i_p   = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_in2 shape:sh dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_a_psi = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_a0 shape:sh dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_a_n   = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_a1 shape:sh dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_a_p   = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_a2 shape:sh dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_b_psi = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_b0 shape:sh dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_b_n   = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_b1 shape:sh dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_b_p   = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_b2 shape:sh dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_o_psi = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_out0 shape:sh dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_o_n   = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_out1 shape:sh dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_o_p   = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_out2 shape:sh dataType:MPSDataTypeFloat32];

    const MPSGraphOptimization opts[4] = {
        MPSGraphOptimizationLevel1, MPSGraphOptimizationLevel0,
        MPSGraphOptimizationLevel1, MPSGraphOptimizationLevel0};
    const int use_ex[4] = {1, 1, 0, 0};

    NSMutableArray<BmSemiMgProg *> *progs = [NSMutableArray arrayWithCapacity:4];
    for (int pi = 0; pi < 4; pi++) {
        // Pre: copy initial dimensionless fields into a_*
        MPSGraph *gp = [MPSGraph new];
        MPSGraphTensor *ip0 = [gp placeholderWithShape:sh dataType:MPSDataTypeFloat32 name:@"ip"];
        MPSGraphTensor *in0 = [gp placeholderWithShape:sh dataType:MPSDataTypeFloat32 name:@"in"];
        MPSGraphTensor *ipr = [gp placeholderWithShape:sh dataType:MPSDataTypeFloat32 name:@"ipr"];
        BmSemiMgStep *s_pre = smvs_compile_step(
            gp, @{ip0: td_i_psi, in0: td_i_n, ipr: td_i_p},
            @{[gp identityWithTensor:ip0 name:nil]: td_a_psi,
              [gp identityWithTensor:in0 name:nil]: td_a_n,
              [gp identityWithTensor:ipr name:nil]: td_a_p},
            opts[pi], use_ex[pi]);

        // Step A: 1 full Red + Black Poisson sweep (a -> b)
        MPSGraph *gpo = [MPSGraph new];
        MPSGraphTensor *tpsi = [gpo placeholderWithShape:sh dataType:MPSDataTypeFloat32 name:@"psi"];
        MPSGraphTensor *tn   = [gpo placeholderWithShape:sh dataType:MPSDataTypeFloat32 name:@"n"];
        MPSGraphTensor *tp   = [gpo placeholderWithShape:sh dataType:MPSDataTypeFloat32 name:@"p"];
        MPSGraphTensor *c_dop = [gpo constantWithData:d_dop shape:sh dataType:MPSDataTypeFloat32];
        MPSGraphTensor *c_wyt = [gpo constantWithData:d_wyt shape:sh dataType:MPSDataTypeFloat32];
        MPSGraphTensor *c_wyb = [gpo constantWithData:d_wyb shape:sh dataType:MPSDataTypeFloat32];
        MPSGraphTensor *c_masks[2] = {
            [gpo constantWithData:d_red shape:sh dataType:MPSDataTypeFloat32],
            [gpo constantWithData:d_blk shape:sh dataType:MPSDataTypeFloat32]};
        MPSGraphTensor *c_wx = [gpo constantWithScalar:wx dataType:MPSDataTypeFloat32];
        MPSGraphTensor *c_2wx = [gpo constantWithScalar:(2.0 * wx) dataType:MPSDataTypeFloat32];
        MPSGraphTensor *c_kp = [gpo constantWithScalar:kp dataType:MPSDataTypeFloat32];
        MPSGraphTensor *c_om = [gpo constantWithScalar:om_p dataType:MPSDataTypeFloat32];
        MPSGraphTensor *c_dm = [gpo constantWithScalar:dmax dataType:MPSDataTypeFloat32];
        MPSGraphTensor *c_ndm = [gpo constantWithScalar:-dmax dataType:MPSDataTypeFloat32];
        MPSGraphTensor *c_flr = [gpo constantWithScalar:1.0e-30 dataType:MPSDataTypeFloat32];
        MPSGraphTensor *c_wsum = [gpo additionWithPrimaryTensor:c_2wx secondaryTensor:[gpo additionWithPrimaryTensor:c_wyt secondaryTensor:c_wyb name:nil] name:nil];

        MPSGraphTensor *cp = tpsi, *cn = tn, *cpr = tp;
        for (int col = 0; col < 2; col++) {
            MPSGraphTensor *l0 = [gpo sliceTensor:cp dimension:1 start:0 length:1 name:nil];
            MPSGraphTensor *r0 = [gpo sliceTensor:cp dimension:1 start:(NSInteger)(nx - 1u) length:1 name:nil];
            MPSGraphTensor *px = [gpo concatTensors:@[l0, cp, r0] dimension:1 name:nil];
            MPSGraphTensor *pl = [gpo sliceTensor:px dimension:1 start:0 length:(NSInteger)nx name:nil];
            MPSGraphTensor *pr = [gpo sliceTensor:px dimension:1 start:2 length:(NSInteger)nx name:nil];
            MPSGraphTensor *t0 = [gpo sliceTensor:cp dimension:0 start:0 length:1 name:nil];
            MPSGraphTensor *b0 = [gpo sliceTensor:cp dimension:0 start:(NSInteger)(ny - 1u) length:1 name:nil];
            MPSGraphTensor *py = [gpo concatTensors:@[t0, cp, b0] dimension:0 name:nil];
            MPSGraphTensor *pu = [gpo sliceTensor:py dimension:0 start:0 length:(NSInteger)ny name:nil];
            MPSGraphTensor *pd = [gpo sliceTensor:py dimension:0 start:2 length:(NSInteger)ny name:nil];
            MPSGraphTensor *lap = [gpo multiplicationWithPrimaryTensor:c_wx secondaryTensor:
                [gpo subtractionWithPrimaryTensor:[gpo additionWithPrimaryTensor:pl secondaryTensor:pr name:nil]
                                  secondaryTensor:[gpo additionWithPrimaryTensor:cp secondaryTensor:cp name:nil] name:nil] name:nil];
            lap = [gpo additionWithPrimaryTensor:lap secondaryTensor:[gpo multiplicationWithPrimaryTensor:c_wyt secondaryTensor:[gpo subtractionWithPrimaryTensor:pu secondaryTensor:cp name:nil] name:nil] name:nil];
            lap = [gpo additionWithPrimaryTensor:lap secondaryTensor:[gpo multiplicationWithPrimaryTensor:c_wyb secondaryTensor:[gpo subtractionWithPrimaryTensor:pd secondaryTensor:cp name:nil] name:nil] name:nil];
            MPSGraphTensor *rho = [gpo additionWithPrimaryTensor:[gpo subtractionWithPrimaryTensor:cpr secondaryTensor:cn name:nil] secondaryTensor:c_dop name:nil];
            MPSGraphTensor *res = [gpo additionWithPrimaryTensor:lap secondaryTensor:[gpo multiplicationWithPrimaryTensor:c_kp secondaryTensor:rho name:nil] name:nil];
            MPSGraphTensor *diag = [gpo additionWithPrimaryTensor:c_wsum secondaryTensor:[gpo multiplicationWithPrimaryTensor:c_kp secondaryTensor:[gpo additionWithPrimaryTensor:cn secondaryTensor:cpr name:nil] name:nil] name:nil];
            MPSGraphTensor *dpsi = [gpo multiplicationWithPrimaryTensor:c_om secondaryTensor:[gpo divisionWithPrimaryTensor:res secondaryTensor:diag name:nil] name:nil];
            dpsi = [gpo clampWithTensor:dpsi minValueTensor:c_ndm maxValueTensor:c_dm name:nil];
            dpsi = [gpo multiplicationWithPrimaryTensor:dpsi secondaryTensor:c_masks[col] name:nil];
            cp = [gpo additionWithPrimaryTensor:cp secondaryTensor:dpsi name:nil];
            cn = [gpo maximumWithPrimaryTensor:c_flr secondaryTensor:[gpo multiplicationWithPrimaryTensor:cn secondaryTensor:[gpo exponentWithTensor:dpsi name:nil] name:nil] name:nil];
            cpr = [gpo maximumWithPrimaryTensor:c_flr secondaryTensor:[gpo multiplicationWithPrimaryTensor:cpr secondaryTensor:[gpo exponentWithTensor:[gpo negativeWithTensor:dpsi name:nil] name:nil] name:nil] name:nil];
        }
        BmSemiMgStep *s_p0 = smvs_compile_step(
            gpo, @{tpsi: td_a_psi, tn: td_a_n, tp: td_a_p},
            @{cp: td_b_psi, cn: td_b_n, cpr: td_b_p}, opts[pi], use_ex[pi]);
        BmSemiMgStep *s_p1 = smvs_clone_step(
            s_p0, @{tpsi: td_b_psi, tn: td_b_n, tp: td_b_p},
            @{cp: td_a_psi, cn: td_a_n, cpr: td_a_p});

        // Step B: 1 full Red + Black Continuity sweep (a -> b)
        MPSGraph *gco = [MPSGraph new];
        MPSGraphTensor *cpsi = [gco placeholderWithShape:sh dataType:MPSDataTypeFloat32 name:@"psi"];
        MPSGraphTensor *c_n  = [gco placeholderWithShape:sh dataType:MPSDataTypeFloat32 name:@"n"];
        MPSGraphTensor *c_p  = [gco placeholderWithShape:sh dataType:MPSDataTypeFloat32 name:@"p"];
        MPSGraphTensor *k_wyt = [gco constantWithData:d_wyt shape:sh dataType:MPSDataTypeFloat32];
        MPSGraphTensor *k_wyb = [gco constantWithData:d_wyb shape:sh dataType:MPSDataTypeFloat32];
        MPSGraphTensor *k_masks[2] = {
            [gco constantWithData:d_red shape:sh dataType:MPSDataTypeFloat32],
            [gco constantWithData:d_blk shape:sh dataType:MPSDataTypeFloat32]};
        MPSGraphTensor *k_wx = [gco constantWithScalar:wx dataType:MPSDataTypeFloat32];
        MPSGraphTensor *k_1 = [gco constantWithScalar:1.0 dataType:MPSDataTypeFloat32];
        MPSGraphTensor *k_flr = [gco constantWithScalar:1.0e-30 dataType:MPSDataTypeFloat32];
        MPSGraphTensor *k_omc = [gco constantWithScalar:om_c dataType:MPSDataTypeFloat32];
        MPSGraphTensor *k_1mom = [gco constantWithScalar:(1.0 - om_c) dataType:MPSDataTypeFloat32];
        MPSGraphTensor *k_ni = [gco constantWithScalar:ni_n dataType:MPSDataTypeFloat32];
        MPSGraphTensor *k_ni2 = [gco constantWithScalar:ni2_n dataType:MPSDataTypeFloat32];
        MPSGraphTensor *k_tn = [gco constantWithScalar:p->tau_n dataType:MPSDataTypeFloat32];
        MPSGraphTensor *k_tp = [gco constantWithScalar:p->tau_p dataType:MPSDataTypeFloat32];
        MPSGraphTensor *k_can = [gco constantWithScalar:can dataType:MPSDataTypeFloat32];
        MPSGraphTensor *k_cap = [gco constantWithScalar:cap dataType:MPSDataTypeFloat32];
        MPSGraphTensor *k_rsn = [gco constantWithScalar:rsn dataType:MPSDataTypeFloat32];
        MPSGraphTensor *k_rsp = [gco constantWithScalar:rsp dataType:MPSDataTypeFloat32];
        MPSGraphTensor *k_cnx = [gco constantWithScalar:cen_x dataType:MPSDataTypeFloat32];
        MPSGraphTensor *k_cny = [gco constantWithScalar:cen_y dataType:MPSDataTypeFloat32];
        MPSGraphTensor *k_cpx = [gco constantWithScalar:cep_x dataType:MPSDataTypeFloat32];
        MPSGraphTensor *k_cpy = [gco constantWithScalar:cep_y dataType:MPSDataTypeFloat32];

        // Neighbor psi diffs & Bernoulli/mobility factors (psi is constant during continuity!)
        MPSGraphTensor *pl0 = [gco sliceTensor:cpsi dimension:1 start:0 length:1 name:nil];
        MPSGraphTensor *pr0 = [gco sliceTensor:cpsi dimension:1 start:(NSInteger)(nx - 1u) length:1 name:nil];
        MPSGraphTensor *p_x = [gco concatTensors:@[pl0, cpsi, pr0] dimension:1 name:nil];
        MPSGraphTensor *dl = [gco subtractionWithPrimaryTensor:[gco sliceTensor:p_x dimension:1 start:0 length:(NSInteger)nx name:nil] secondaryTensor:cpsi name:nil];
        MPSGraphTensor *dr = [gco subtractionWithPrimaryTensor:[gco sliceTensor:p_x dimension:1 start:2 length:(NSInteger)nx name:nil] secondaryTensor:cpsi name:nil];
        MPSGraphTensor *pt0 = [gco sliceTensor:cpsi dimension:0 start:0 length:1 name:nil];
        MPSGraphTensor *pb0 = [gco sliceTensor:cpsi dimension:0 start:(NSInteger)(ny - 1u) length:1 name:nil];
        MPSGraphTensor *p_y = [gco concatTensors:@[pt0, cpsi, pb0] dimension:0 name:nil];
        MPSGraphTensor *du = [gco subtractionWithPrimaryTensor:[gco sliceTensor:p_y dimension:0 start:0 length:(NSInteger)ny name:nil] secondaryTensor:cpsi name:nil];
        MPSGraphTensor *dd = [gco subtractionWithPrimaryTensor:[gco sliceTensor:p_y dimension:0 start:2 length:(NSInteger)ny name:nil] secondaryTensor:cpsi name:nil];

        MPSGraphTensor *ds[4] = {dl, dr, du, dd};
        MPSGraphTensor *ws[4] = {k_wx, k_wx, k_wyt, k_wyb};
        MPSGraphTensor *cns[4] = {k_cnx, k_cnx, k_cny, k_cny};
        MPSGraphTensor *cps[4] = {k_cpx, k_cpx, k_cpy, k_cpy};
        MPSGraphTensor *gn_bp[4], *gn_bm[4], *gp_bm[4], *gp_bp[4];
        for (int q = 0; q < 4; q++) {
            MPSGraphTensor *bp = smvs_mg_bern(gco, ds[q]);
            MPSGraphTensor *bm = smvs_mg_bern(gco, [gco negativeWithTensor:ds[q] name:nil]);
            MPSGraphTensor *ad = [gco absoluteWithTensor:ds[q] name:nil];
            MPSGraphTensor *un = [gco multiplicationWithPrimaryTensor:ad secondaryTensor:cns[q] name:nil];
            MPSGraphTensor *mn = [gco divisionWithPrimaryTensor:k_1 secondaryTensor:[gco squareRootWithTensor:[gco additionWithPrimaryTensor:k_1 secondaryTensor:[gco multiplicationWithPrimaryTensor:un secondaryTensor:un name:nil] name:nil] name:nil] name:nil];
            MPSGraphTensor *up = [gco multiplicationWithPrimaryTensor:ad secondaryTensor:cps[q] name:nil];
            MPSGraphTensor *mp = [gco divisionWithPrimaryTensor:k_1 secondaryTensor:[gco additionWithPrimaryTensor:k_1 secondaryTensor:up name:nil] name:nil];
            MPSGraphTensor *gn = [gco multiplicationWithPrimaryTensor:ws[q] secondaryTensor:mn name:nil];
            MPSGraphTensor *gp_ = [gco multiplicationWithPrimaryTensor:ws[q] secondaryTensor:mp name:nil];
            gn_bp[q] = [gco multiplicationWithPrimaryTensor:gn secondaryTensor:bp name:nil];
            gn_bm[q] = [gco multiplicationWithPrimaryTensor:gn secondaryTensor:bm name:nil];
            gp_bm[q] = [gco multiplicationWithPrimaryTensor:gp_ secondaryTensor:bm name:nil];
            gp_bp[q] = [gco multiplicationWithPrimaryTensor:gp_ secondaryTensor:bp name:nil];
        }
        MPSGraphTensor *dn_base = [gco additionWithPrimaryTensor:[gco additionWithPrimaryTensor:gn_bm[0] secondaryTensor:gn_bm[1] name:nil]
                                                 secondaryTensor:[gco additionWithPrimaryTensor:gn_bm[2] secondaryTensor:gn_bm[3] name:nil] name:nil];
        MPSGraphTensor *dp_base = [gco additionWithPrimaryTensor:[gco additionWithPrimaryTensor:gp_bp[0] secondaryTensor:gp_bp[1] name:nil]
                                                 secondaryTensor:[gco additionWithPrimaryTensor:gp_bp[2] secondaryTensor:gp_bp[3] name:nil] name:nil];

        MPSGraphTensor *un_t = c_n, *up_t = c_p;
        for (int col = 0; col < 2; col++) {
            MPSGraphTensor *nx_pad = [gco concatTensors:@[[gco sliceTensor:un_t dimension:1 start:0 length:1 name:nil], un_t, [gco sliceTensor:un_t dimension:1 start:(NSInteger)(nx - 1u) length:1 name:nil]] dimension:1 name:nil];
            MPSGraphTensor *ny_pad = [gco concatTensors:@[[gco sliceTensor:un_t dimension:0 start:0 length:1 name:nil], un_t, [gco sliceTensor:un_t dimension:0 start:(NSInteger)(ny - 1u) length:1 name:nil]] dimension:0 name:nil];
            MPSGraphTensor *px_pad = [gco concatTensors:@[[gco sliceTensor:up_t dimension:1 start:0 length:1 name:nil], up_t, [gco sliceTensor:up_t dimension:1 start:(NSInteger)(nx - 1u) length:1 name:nil]] dimension:1 name:nil];
            MPSGraphTensor *py_pad = [gco concatTensors:@[[gco sliceTensor:up_t dimension:0 start:0 length:1 name:nil], up_t, [gco sliceTensor:up_t dimension:0 start:(NSInteger)(ny - 1u) length:1 name:nil]] dimension:0 name:nil];
            MPSGraphTensor *nn_b[4] = {
                [gco sliceTensor:nx_pad dimension:1 start:0 length:(NSInteger)nx name:nil],
                [gco sliceTensor:nx_pad dimension:1 start:2 length:(NSInteger)nx name:nil],
                [gco sliceTensor:ny_pad dimension:0 start:0 length:(NSInteger)ny name:nil],
                [gco sliceTensor:ny_pad dimension:0 start:2 length:(NSInteger)ny name:nil]};
            MPSGraphTensor *pn_b[4] = {
                [gco sliceTensor:px_pad dimension:1 start:0 length:(NSInteger)nx name:nil],
                [gco sliceTensor:px_pad dimension:1 start:2 length:(NSInteger)nx name:nil],
                [gco sliceTensor:py_pad dimension:0 start:0 length:(NSInteger)ny name:nil],
                [gco sliceTensor:py_pad dimension:0 start:2 length:(NSInteger)ny name:nil]};
            MPSGraphTensor *num_n = [gco additionWithPrimaryTensor:
                [gco additionWithPrimaryTensor:[gco multiplicationWithPrimaryTensor:gn_bp[0] secondaryTensor:nn_b[0] name:nil]
                               secondaryTensor:[gco multiplicationWithPrimaryTensor:gn_bp[1] secondaryTensor:nn_b[1] name:nil] name:nil]
                secondaryTensor:
                [gco additionWithPrimaryTensor:[gco multiplicationWithPrimaryTensor:gn_bp[2] secondaryTensor:nn_b[2] name:nil]
                               secondaryTensor:[gco multiplicationWithPrimaryTensor:gn_bp[3] secondaryTensor:nn_b[3] name:nil] name:nil] name:nil];
            MPSGraphTensor *num_p = [gco additionWithPrimaryTensor:
                [gco additionWithPrimaryTensor:[gco multiplicationWithPrimaryTensor:gp_bm[0] secondaryTensor:pn_b[0] name:nil]
                               secondaryTensor:[gco multiplicationWithPrimaryTensor:gp_bm[1] secondaryTensor:pn_b[1] name:nil] name:nil]
                secondaryTensor:
                [gco additionWithPrimaryTensor:[gco multiplicationWithPrimaryTensor:gp_bm[2] secondaryTensor:pn_b[2] name:nil]
                               secondaryTensor:[gco multiplicationWithPrimaryTensor:gp_bm[3] secondaryTensor:pn_b[3] name:nil] name:nil] name:nil];
            MPSGraphTensor *rr = [gco additionWithPrimaryTensor:[gco multiplicationWithPrimaryTensor:k_can secondaryTensor:un_t name:nil]
                                                secondaryTensor:[gco multiplicationWithPrimaryTensor:k_cap secondaryTensor:up_t name:nil] name:nil];
            MPSGraphTensor *sden = [gco additionWithPrimaryTensor:[gco multiplicationWithPrimaryTensor:k_tp secondaryTensor:[gco additionWithPrimaryTensor:un_t secondaryTensor:k_ni name:nil] name:nil]
                                                  secondaryTensor:[gco multiplicationWithPrimaryTensor:k_tn secondaryTensor:[gco additionWithPrimaryTensor:up_t secondaryTensor:k_ni name:nil] name:nil] name:nil];
            rr = [gco additionWithPrimaryTensor:rr secondaryTensor:[gco divisionWithPrimaryTensor:k_1 secondaryTensor:sden name:nil] name:nil];
            MPSGraphTensor *rn = [gco multiplicationWithPrimaryTensor:k_rsn secondaryTensor:rr name:nil];
            MPSGraphTensor *rp = [gco multiplicationWithPrimaryTensor:k_rsp secondaryTensor:rr name:nil];
            MPSGraphTensor *ngs = [gco divisionWithPrimaryTensor:[gco additionWithPrimaryTensor:num_n secondaryTensor:[gco multiplicationWithPrimaryTensor:rn secondaryTensor:k_ni2 name:nil] name:nil]
                                                 secondaryTensor:[gco additionWithPrimaryTensor:dn_base secondaryTensor:[gco multiplicationWithPrimaryTensor:rn secondaryTensor:up_t name:nil] name:nil] name:nil];
            MPSGraphTensor *pgs = [gco divisionWithPrimaryTensor:[gco additionWithPrimaryTensor:num_p secondaryTensor:[gco multiplicationWithPrimaryTensor:rp secondaryTensor:k_ni2 name:nil] name:nil]
                                                 secondaryTensor:[gco additionWithPrimaryTensor:dp_base secondaryTensor:[gco multiplicationWithPrimaryTensor:rp secondaryTensor:un_t name:nil] name:nil] name:nil];
            MPSGraphTensor *n_up = [gco maximumWithPrimaryTensor:k_flr secondaryTensor:[gco additionWithPrimaryTensor:[gco multiplicationWithPrimaryTensor:k_1mom secondaryTensor:un_t name:nil] secondaryTensor:[gco multiplicationWithPrimaryTensor:k_omc secondaryTensor:ngs name:nil] name:nil] name:nil];
            MPSGraphTensor *p_up = [gco maximumWithPrimaryTensor:k_flr secondaryTensor:[gco additionWithPrimaryTensor:[gco multiplicationWithPrimaryTensor:k_1mom secondaryTensor:up_t name:nil] secondaryTensor:[gco multiplicationWithPrimaryTensor:k_omc secondaryTensor:pgs name:nil] name:nil] name:nil];
            MPSGraphTensor *inv_m = [gco subtractionWithPrimaryTensor:k_1 secondaryTensor:k_masks[col] name:nil];
            un_t = [gco additionWithPrimaryTensor:[gco multiplicationWithPrimaryTensor:k_masks[col] secondaryTensor:n_up name:nil]
                                  secondaryTensor:[gco multiplicationWithPrimaryTensor:inv_m secondaryTensor:un_t name:nil] name:nil];
            up_t = [gco additionWithPrimaryTensor:[gco multiplicationWithPrimaryTensor:k_masks[col] secondaryTensor:p_up name:nil]
                                  secondaryTensor:[gco multiplicationWithPrimaryTensor:inv_m secondaryTensor:up_t name:nil] name:nil];
        }
        BmSemiMgStep *s_c0 = smvs_compile_step(
            gco, @{cpsi: td_a_psi, c_n: td_a_n, c_p: td_a_p},
            @{un_t: td_b_n, up_t: td_b_p}, opts[pi], use_ex[pi]);
        BmSemiMgStep *s_c1 = smvs_clone_step(
            s_c0, @{cpsi: td_a_psi, c_n: td_b_n, c_p: td_b_p},
            @{un_t: td_a_n, up_t: td_a_p});

        // Post: denormalize (psi * vt, n * n_scale, p * n_scale) -> mg_out*
        MPSGraph *gpost = [MPSGraph new];
        MPSGraphTensor *pp0 = [gpost placeholderWithShape:sh dataType:MPSDataTypeFloat32 name:@"p"];
        MPSGraphTensor *pn0 = [gpost placeholderWithShape:sh dataType:MPSDataTypeFloat32 name:@"n"];
        MPSGraphTensor *ppr = [gpost placeholderWithShape:sh dataType:MPSDataTypeFloat32 name:@"pr"];
        MPSGraphTensor *c_vt = [gpost constantWithScalar:vt dataType:MPSDataTypeFloat32];
        MPSGraphTensor *c_ns = [gpost constantWithScalar:n_scale dataType:MPSDataTypeFloat32];
        BmSemiMgStep *s_post = smvs_compile_step(
            gpost, @{pp0: td_a_psi, pn0: td_a_n, ppr: td_a_p},
            @{[gpost multiplicationWithPrimaryTensor:pp0 secondaryTensor:c_vt name:nil]: td_o_psi,
              [gpost multiplicationWithPrimaryTensor:pn0 secondaryTensor:c_ns name:nil]: td_o_n,
              [gpost multiplicationWithPrimaryTensor:ppr secondaryTensor:c_ns name:nil]: td_o_p},
            opts[pi], use_ex[pi]);

        BmSemiMgProg *pr = [BmSemiMgProg new];
        pr.pre = s_pre; pr.step0 = s_p0; pr.step1 = s_p1;
        pr.aux0 = s_c0; pr.aux1 = s_c1; pr.post = s_post;
        pr.nOuter = p->n_gummel;
        pr.nInnerA = p->n_poisson_sweeps;
        pr.nInnerB = p->n_cont_sweeps;
        [progs addObject:pr];
    }
    st->mg_progs = progs;
}

static void build_dopant_mpsgraphs(BmSemiVsState *st)
{
    const bm_semi_dopant_params *p = &st->p_dop;
    const uint32_t nx = p->nx, ny = p->ny, nz = p->nz;
    NSArray<NSNumber *> *sh = @[@(nz), @(ny), @(nx)];
    const double rx = 0.5 * (double)p->dt / ((double)p->dx * (double)p->dx);
    const double ry = 0.5 * (double)p->dt / ((double)p->dy * (double)p->dy);
    const double rz = nz > 1u ? (0.5 * (double)p->dt / ((double)p->dz * (double)p->dz)) : 0.0;

    MPSGraphTensorData *td_in  = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_in0 shape:sh dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_a   = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_a0 shape:sh dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_out = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_out0 shape:sh dataType:MPSDataTypeFloat32];

    const MPSGraphOptimization opts[4] = {
        MPSGraphOptimizationLevel1, MPSGraphOptimizationLevel0,
        MPSGraphOptimizationLevel1, MPSGraphOptimizationLevel0};
    const int use_ex[4] = {1, 1, 0, 0};

    NSMutableArray<BmSemiMgProg *> *progs = [NSMutableArray arrayWithCapacity:4];
    for (int pi = 0; pi < 4; pi++) {
        MPSGraph *gs = [MPSGraph new];
        MPSGraphTensor *c = [gs placeholderWithShape:sh dataType:MPSDataTypeFloat32 name:@"c"];
        MPSGraphTensor *t_ini = [gs constantWithScalar:(1.0 / (double)p->ni) dataType:MPSDataTypeFloat32];
        MPSGraphTensor *t_d0  = [gs constantWithScalar:(double)p->d0 dataType:MPSDataTypeFloat32];
        MPSGraphTensor *t_bet = [gs constantWithScalar:(double)p->beta dataType:MPSDataTypeFloat32];
        MPSGraphTensor *t_gam = [gs constantWithScalar:(double)p->gamma dataType:MPSDataTypeFloat32];
        MPSGraphTensor *t_1   = [gs constantWithScalar:1.0 dataType:MPSDataTypeFloat32];
        MPSGraphTensor *t_0   = [gs constantWithScalar:0.0 dataType:MPSDataTypeFloat32];
        MPSGraphTensor *t_rx  = [gs constantWithScalar:rx dataType:MPSDataTypeFloat32];
        MPSGraphTensor *t_ry  = [gs constantWithScalar:ry dataType:MPSDataTypeFloat32];
        MPSGraphTensor *t_rz  = [gs constantWithScalar:rz dataType:MPSDataTypeFloat32];

        MPSGraphTensor *u = [gs multiplicationWithPrimaryTensor:c secondaryTensor:t_ini name:nil];
        MPSGraphTensor *d = [gs multiplicationWithPrimaryTensor:t_d0 secondaryTensor:
            [gs additionWithPrimaryTensor:t_1 secondaryTensor:
                [gs multiplicationWithPrimaryTensor:u secondaryTensor:
                    [gs additionWithPrimaryTensor:t_bet secondaryTensor:[gs multiplicationWithPrimaryTensor:t_gam secondaryTensor:u name:nil] name:nil] name:nil] name:nil] name:nil];

        // Zero-flux Neumann via boundary replication along axes 2 (x), 1 (y), 0 (z)
        MPSGraphTensor *cx = [gs concatTensors:@[[gs sliceTensor:c dimension:2 start:0 length:1 name:nil], c, [gs sliceTensor:c dimension:2 start:(NSInteger)(nx - 1u) length:1 name:nil]] dimension:2 name:nil];
        MPSGraphTensor *dx_ = [gs concatTensors:@[[gs sliceTensor:d dimension:2 start:0 length:1 name:nil], d, [gs sliceTensor:d dimension:2 start:(NSInteger)(nx - 1u) length:1 name:nil]] dimension:2 name:nil];
        MPSGraphTensor *fx_l = [gs multiplicationWithPrimaryTensor:[gs additionWithPrimaryTensor:d secondaryTensor:[gs sliceTensor:dx_ dimension:2 start:0 length:(NSInteger)nx name:nil] name:nil]
                                                   secondaryTensor:[gs subtractionWithPrimaryTensor:[gs sliceTensor:cx dimension:2 start:0 length:(NSInteger)nx name:nil] secondaryTensor:c name:nil] name:nil];
        MPSGraphTensor *fx_r = [gs multiplicationWithPrimaryTensor:[gs additionWithPrimaryTensor:d secondaryTensor:[gs sliceTensor:dx_ dimension:2 start:2 length:(NSInteger)nx name:nil] name:nil]
                                                   secondaryTensor:[gs subtractionWithPrimaryTensor:[gs sliceTensor:cx dimension:2 start:2 length:(NSInteger)nx name:nil] secondaryTensor:c name:nil] name:nil];
        MPSGraphTensor *fl = [gs multiplicationWithPrimaryTensor:t_rx secondaryTensor:[gs additionWithPrimaryTensor:fx_l secondaryTensor:fx_r name:nil] name:nil];

        MPSGraphTensor *cy = [gs concatTensors:@[[gs sliceTensor:c dimension:1 start:0 length:1 name:nil], c, [gs sliceTensor:c dimension:1 start:(NSInteger)(ny - 1u) length:1 name:nil]] dimension:1 name:nil];
        MPSGraphTensor *dy_ = [gs concatTensors:@[[gs sliceTensor:d dimension:1 start:0 length:1 name:nil], d, [gs sliceTensor:d dimension:1 start:(NSInteger)(ny - 1u) length:1 name:nil]] dimension:1 name:nil];
        MPSGraphTensor *fy_l = [gs multiplicationWithPrimaryTensor:[gs additionWithPrimaryTensor:d secondaryTensor:[gs sliceTensor:dy_ dimension:1 start:0 length:(NSInteger)ny name:nil] name:nil]
                                                   secondaryTensor:[gs subtractionWithPrimaryTensor:[gs sliceTensor:cy dimension:1 start:0 length:(NSInteger)ny name:nil] secondaryTensor:c name:nil] name:nil];
        MPSGraphTensor *fy_r = [gs multiplicationWithPrimaryTensor:[gs additionWithPrimaryTensor:d secondaryTensor:[gs sliceTensor:dy_ dimension:1 start:2 length:(NSInteger)ny name:nil] name:nil]
                                                   secondaryTensor:[gs subtractionWithPrimaryTensor:[gs sliceTensor:cy dimension:1 start:2 length:(NSInteger)ny name:nil] secondaryTensor:c name:nil] name:nil];
        fl = [gs additionWithPrimaryTensor:fl secondaryTensor:[gs multiplicationWithPrimaryTensor:t_ry secondaryTensor:[gs additionWithPrimaryTensor:fy_l secondaryTensor:fy_r name:nil] name:nil] name:nil];

        if (nz > 1u) {
            MPSGraphTensor *cz = [gs concatTensors:@[[gs sliceTensor:c dimension:0 start:0 length:1 name:nil], c, [gs sliceTensor:c dimension:0 start:(NSInteger)(nz - 1u) length:1 name:nil]] dimension:0 name:nil];
            MPSGraphTensor *dz_ = [gs concatTensors:@[[gs sliceTensor:d dimension:0 start:0 length:1 name:nil], d, [gs sliceTensor:d dimension:0 start:(NSInteger)(nz - 1u) length:1 name:nil]] dimension:0 name:nil];
            MPSGraphTensor *fz_l = [gs multiplicationWithPrimaryTensor:[gs additionWithPrimaryTensor:d secondaryTensor:[gs sliceTensor:dz_ dimension:0 start:0 length:(NSInteger)nz name:nil] name:nil]
                                                       secondaryTensor:[gs subtractionWithPrimaryTensor:[gs sliceTensor:cz dimension:0 start:0 length:(NSInteger)nz name:nil] secondaryTensor:c name:nil] name:nil];
            MPSGraphTensor *fz_r = [gs multiplicationWithPrimaryTensor:[gs additionWithPrimaryTensor:d secondaryTensor:[gs sliceTensor:dz_ dimension:0 start:2 length:(NSInteger)nz name:nil] name:nil]
                                                       secondaryTensor:[gs subtractionWithPrimaryTensor:[gs sliceTensor:cz dimension:0 start:2 length:(NSInteger)nz name:nil] secondaryTensor:c name:nil] name:nil];
            fl = [gs additionWithPrimaryTensor:fl secondaryTensor:[gs multiplicationWithPrimaryTensor:t_rz secondaryTensor:[gs additionWithPrimaryTensor:fz_l secondaryTensor:fz_r name:nil] name:nil] name:nil];
        }
        MPSGraphTensor *cn = [gs maximumWithPrimaryTensor:t_0 secondaryTensor:[gs additionWithPrimaryTensor:c secondaryTensor:fl name:nil] name:nil];

        // Ping-pong so final step S lands directly in mg_out0
        MPSGraphTensorData *c_init = (p->n_steps & 1u) ? td_a : td_out;
        MPSGraphTensorData *c_alt  = (p->n_steps & 1u) ? td_out : td_a;
        MPSGraph *gp = [MPSGraph new];
        MPSGraphTensor *p0 = [gp placeholderWithShape:sh dataType:MPSDataTypeFloat32 name:@"c0"];
        BmSemiMgStep *s_pre = smvs_compile_step(gp, @{p0: td_in}, @{[gp identityWithTensor:p0 name:nil]: c_init}, opts[pi], use_ex[pi]);
        BmSemiMgStep *s0 = smvs_compile_step(gs, @{c: c_init}, @{cn: c_alt}, opts[pi], use_ex[pi]);
        BmSemiMgStep *s1 = smvs_clone_step(s0, @{c: c_alt}, @{cn: c_init});

        BmSemiMgProg *pr = [BmSemiMgProg new];
        pr.pre = s_pre; pr.step0 = s0; pr.step1 = s1; pr.nOuter = p->n_steps;
        [progs addObject:pr];
    }
    st->mg_progs = progs;
}

static void build_litho_mpsgraphs(BmSemiVsState *st)
{
    const bm_semi_litho_params *p = &st->p_litho;
    const uint32_t N = p->n, K = p->n_modes, S = p->n_steps;
    NSArray<NSNumber *> *sh1 = @[@(N), @(N)];
    NSArray<NSNumber *> *shk = @[@(K), @(N), @(N)];

    MPSGraphTensorData *td_mi  = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_in0 shape:sh1 dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_ti  = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_in1 shape:sh1 dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_ki  = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_in2 shape:shk dataType:MPSDataTypeComplexFloat32];
    MPSGraphTensorData *td_wi  = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_in3 shape:@[@(K), @1, @1] dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_ma  = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_a0 shape:sh1 dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_mo  = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_out0 shape:sh1 dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_ao  = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_out1 shape:sh1 dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_ro  = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_out2 shape:sh1 dataType:MPSDataTypeFloat32];

    MPSGraphFFTDescriptor *fd_f = [MPSGraphFFTDescriptor descriptor];
    fd_f.inverse = NO; fd_f.scalingMode = MPSGraphFFTScalingModeNone;
    MPSGraphFFTDescriptor *fd_i = [MPSGraphFFTDescriptor descriptor];
    fd_i.inverse = YES; fd_i.scalingMode = MPSGraphFFTScalingModeSize;

    const MPSGraphOptimization opts[4] = {
        MPSGraphOptimizationLevel1, MPSGraphOptimizationLevel0,
        MPSGraphOptimizationLevel1, MPSGraphOptimizationLevel0};
    const int use_ex[4] = {1, 1, 0, 0};

    NSMutableArray<BmSemiMgProg *> *progs = [NSMutableArray arrayWithCapacity:4];
    for (int pi = 0; pi < 4; pi++) {
        MPSGraphTensorData *m_init = (S & 1u) ? td_ma : td_mo;
        MPSGraphTensorData *m_alt  = (S & 1u) ? td_mo : td_ma;
        MPSGraph *gp = [MPSGraph new];
        MPSGraphTensor *p0 = [gp placeholderWithShape:sh1 dataType:MPSDataTypeFloat32 name:@"m0"];
        BmSemiMgStep *s_pre = smvs_compile_step(gp, @{p0: td_mi}, @{[gp identityWithTensor:p0 name:nil]: m_init}, opts[pi], use_ex[pi]);

        // Step: 1 adjoint OPC gradient descent step (m -> m_next)
        MPSGraph *gs = [MPSGraph new];
        MPSGraphTensor *tm = [gs placeholderWithShape:sh1 dataType:MPSDataTypeFloat32 name:@"m"];
        MPSGraphTensor *tt = [gs placeholderWithShape:sh1 dataType:MPSDataTypeFloat32 name:@"t"];
        MPSGraphTensor *tk = [gs placeholderWithShape:shk dataType:MPSDataTypeComplexFloat32 name:@"hk"];
        MPSGraphTensor *tw = [gs placeholderWithShape:@[@(K), @1, @1] dataType:MPSDataTypeFloat32 name:@"w"];
        MPSGraphTensor *z0 = [gs constantWithScalar:0.0 shape:sh1 dataType:MPSDataTypeFloat32];
        MPSGraphTensor *mc = [gs complexTensorWithRealTensor:tm imaginaryTensor:z0 name:nil];
        MPSGraphTensor *mhat = [gs fastFourierTransformWithTensor:mc axes:@[@0, @1] descriptor:fd_f name:nil];
        MPSGraphTensor *mhat3 = [gs reshapeTensor:mhat withShape:@[@1, @(N), @(N)] name:nil];
        MPSGraphTensor *hk_r = [gs realPartOfTensor:tk name:nil], *hk_i = [gs imaginaryPartOfTensor:tk name:nil];
        MPSGraphTensor *mh_r = [gs realPartOfTensor:mhat3 name:nil], *mh_i = [gs imaginaryPartOfTensor:mhat3 name:nil];
        MPSGraphTensor *ek_f = [gs complexTensorWithRealTensor:
            [gs subtractionWithPrimaryTensor:[gs multiplicationWithPrimaryTensor:hk_r secondaryTensor:mh_r name:nil]
                             secondaryTensor:[gs multiplicationWithPrimaryTensor:hk_i secondaryTensor:mh_i name:nil] name:nil]
                                              imaginaryTensor:
            [gs additionWithPrimaryTensor:[gs multiplicationWithPrimaryTensor:hk_r secondaryTensor:mh_i name:nil]
                          secondaryTensor:[gs multiplicationWithPrimaryTensor:hk_i secondaryTensor:mh_r name:nil] name:nil] name:nil];
        MPSGraphTensor *ek = [gs fastFourierTransformWithTensor:ek_f axes:@[@1, @2] descriptor:fd_i name:nil];
        MPSGraphTensor *ek_r = [gs realPartOfTensor:ek name:nil], *ek_i = [gs imaginaryPartOfTensor:ek name:nil];
        MPSGraphTensor *mag2 = [gs additionWithPrimaryTensor:[gs multiplicationWithPrimaryTensor:ek_r secondaryTensor:ek_r name:nil]
                                             secondaryTensor:[gs multiplicationWithPrimaryTensor:ek_i secondaryTensor:ek_i name:nil] name:nil];
        MPSGraphTensor *aer = [gs reshapeTensor:[gs reductionSumWithTensor:[gs multiplicationWithPrimaryTensor:tw secondaryTensor:mag2 name:nil] axis:0 name:nil] withShape:sh1 name:nil];
        MPSGraphTensor *c_al = [gs constantWithScalar:(double)p->resist_alpha dataType:MPSDataTypeFloat32];
        MPSGraphTensor *c_tr = [gs constantWithScalar:(double)p->resist_thresh dataType:MPSDataTypeFloat32];
        MPSGraphTensor *c_1  = [gs constantWithScalar:1.0 dataType:MPSDataTypeFloat32];
        MPSGraphTensor *c_0  = [gs constantWithScalar:0.0 dataType:MPSDataTypeFloat32];
        MPSGraphTensor *c_2  = [gs constantWithScalar:2.0 dataType:MPSDataTypeFloat32];
        MPSGraphTensor *c_et = [gs constantWithScalar:(double)p->step_size dataType:MPSDataTypeFloat32];
        MPSGraphTensor *res = [gs sigmoidWithTensor:[gs multiplicationWithPrimaryTensor:c_al secondaryTensor:[gs subtractionWithPrimaryTensor:aer secondaryTensor:c_tr name:nil] name:nil] name:nil];
        MPSGraphTensor *gi = [gs multiplicationWithPrimaryTensor:c_al secondaryTensor:
            [gs multiplicationWithPrimaryTensor:[gs subtractionWithPrimaryTensor:res secondaryTensor:tt name:nil]
                                secondaryTensor:[gs multiplicationWithPrimaryTensor:res secondaryTensor:[gs subtractionWithPrimaryTensor:c_1 secondaryTensor:res name:nil] name:nil] name:nil] name:nil];
        MPSGraphTensor *gi3 = [gs reshapeTensor:gi withShape:@[@1, @(N), @(N)] name:nil];
        MPSGraphTensor *gek = [gs complexTensorWithRealTensor:[gs multiplicationWithPrimaryTensor:gi3 secondaryTensor:ek_r name:nil]
                                              imaginaryTensor:[gs multiplicationWithPrimaryTensor:gi3 secondaryTensor:ek_i name:nil] name:nil];
        MPSGraphTensor *gk = [gs fastFourierTransformWithTensor:gek axes:@[@1, @2] descriptor:fd_f name:nil];
        MPSGraphTensor *gk_r = [gs realPartOfTensor:gk name:nil], *gk_i = [gs imaginaryPartOfTensor:gk name:nil];
        // conj(H_k) * G_k = (hr*gr + hi*gi) + i(hr*gi - hi*gr)
        MPSGraphTensor *ar = [gs reshapeTensor:[gs reductionSumWithTensor:[gs multiplicationWithPrimaryTensor:tw secondaryTensor:
            [gs additionWithPrimaryTensor:[gs multiplicationWithPrimaryTensor:hk_r secondaryTensor:gk_r name:nil]
                          secondaryTensor:[gs multiplicationWithPrimaryTensor:hk_i secondaryTensor:gk_i name:nil] name:nil] name:nil] axis:0 name:nil] withShape:sh1 name:nil];
        MPSGraphTensor *ai = [gs reshapeTensor:[gs reductionSumWithTensor:[gs multiplicationWithPrimaryTensor:tw secondaryTensor:
            [gs subtractionWithPrimaryTensor:[gs multiplicationWithPrimaryTensor:hk_r secondaryTensor:gk_i name:nil]
                             secondaryTensor:[gs multiplicationWithPrimaryTensor:hk_i secondaryTensor:gk_r name:nil] name:nil] name:nil] axis:0 name:nil] withShape:sh1 name:nil];
        MPSGraphTensor *gc = [gs fastFourierTransformWithTensor:[gs complexTensorWithRealTensor:ar imaginaryTensor:ai name:nil] axes:@[@0, @1] descriptor:fd_i name:nil];
        MPSGraphTensor *grad = [gs multiplicationWithPrimaryTensor:c_2 secondaryTensor:[gs realPartOfTensor:gc name:nil] name:nil];
        if (p->reg_lambda > 0.0f) {
            MPSGraphTensor *c_lam = [gs constantWithScalar:(double)p->reg_lambda dataType:MPSDataTypeFloat32];
            MPSGraphTensor *c_4 = [gs constantWithScalar:4.0 dataType:MPSDataTypeFloat32];
            MPSGraphTensor *my = [gs concatTensors:@[[gs sliceTensor:tm dimension:0 start:(NSInteger)(N - 1u) length:1 name:nil], tm, [gs sliceTensor:tm dimension:0 start:0 length:1 name:nil]] dimension:0 name:nil];
            MPSGraphTensor *mx = [gs concatTensors:@[[gs sliceTensor:tm dimension:1 start:(NSInteger)(N - 1u) length:1 name:nil], tm, [gs sliceTensor:tm dimension:1 start:0 length:1 name:nil]] dimension:1 name:nil];
            MPSGraphTensor *lap = [gs subtractionWithPrimaryTensor:
                [gs additionWithPrimaryTensor:[gs additionWithPrimaryTensor:[gs sliceTensor:my dimension:0 start:0 length:(NSInteger)N name:nil]
                                                            secondaryTensor:[gs sliceTensor:my dimension:0 start:2 length:(NSInteger)N name:nil] name:nil]
                              secondaryTensor:[gs additionWithPrimaryTensor:[gs sliceTensor:mx dimension:1 start:0 length:(NSInteger)N name:nil]
                                                            secondaryTensor:[gs sliceTensor:mx dimension:1 start:2 length:(NSInteger)N name:nil] name:nil] name:nil]
                secondaryTensor:[gs multiplicationWithPrimaryTensor:c_4 secondaryTensor:tm name:nil] name:nil];
            grad = [gs subtractionWithPrimaryTensor:grad secondaryTensor:[gs multiplicationWithPrimaryTensor:c_lam secondaryTensor:lap name:nil] name:nil];
        }
        MPSGraphTensor *mn = [gs clampWithTensor:[gs subtractionWithPrimaryTensor:tm secondaryTensor:[gs multiplicationWithPrimaryTensor:c_et secondaryTensor:grad name:nil] name:nil]
                                  minValueTensor:c_0 maxValueTensor:c_1 name:nil];

        BmSemiMgStep *s0 = smvs_compile_step(gs, @{tm: m_init, tt: td_ti, tk: td_ki, tw: td_wi}, @{mn: m_alt}, opts[pi], use_ex[pi]);
        BmSemiMgStep *s1 = smvs_clone_step(s0, @{tm: m_alt, tt: td_ti, tk: td_ki, tw: td_wi}, @{mn: m_init});

        // Post: final forward evaluation on mg_out0 -> (aerial, resist)
        MPSGraph *gf = [MPSGraph new];
        MPSGraphTensor *fm = [gf placeholderWithShape:sh1 dataType:MPSDataTypeFloat32 name:@"fm"];
        MPSGraphTensor *fk = [gf placeholderWithShape:shk dataType:MPSDataTypeComplexFloat32 name:@"fk"];
        MPSGraphTensor *fw = [gf placeholderWithShape:@[@(K), @1, @1] dataType:MPSDataTypeFloat32 name:@"fw"];
        MPSGraphTensor *fz0 = [gf constantWithScalar:0.0 shape:sh1 dataType:MPSDataTypeFloat32];
        MPSGraphTensor *fmh = [gf reshapeTensor:[gf fastFourierTransformWithTensor:[gf complexTensorWithRealTensor:fm imaginaryTensor:fz0 name:nil] axes:@[@0, @1] descriptor:fd_f name:nil] withShape:@[@1, @(N), @(N)] name:nil];
        MPSGraphTensor *fkr = [gf realPartOfTensor:fk name:nil], *fki = [gf imaginaryPartOfTensor:fk name:nil];
        MPSGraphTensor *fmr = [gf realPartOfTensor:fmh name:nil], *fmi = [gf imaginaryPartOfTensor:fmh name:nil];
        MPSGraphTensor *fek = [gf fastFourierTransformWithTensor:[gf complexTensorWithRealTensor:
            [gf subtractionWithPrimaryTensor:[gf multiplicationWithPrimaryTensor:fkr secondaryTensor:fmr name:nil] secondaryTensor:[gf multiplicationWithPrimaryTensor:fki secondaryTensor:fmi name:nil] name:nil]
            imaginaryTensor:[gf additionWithPrimaryTensor:[gf multiplicationWithPrimaryTensor:fkr secondaryTensor:fmi name:nil] secondaryTensor:[gf multiplicationWithPrimaryTensor:fki secondaryTensor:fmr name:nil] name:nil] name:nil]
            axes:@[@1, @2] descriptor:fd_i name:nil];
        MPSGraphTensor *fer = [gf realPartOfTensor:fek name:nil], *fei = [gf imaginaryPartOfTensor:fek name:nil];
        MPSGraphTensor *faer = [gf reshapeTensor:[gf reductionSumWithTensor:[gf multiplicationWithPrimaryTensor:fw secondaryTensor:
            [gf additionWithPrimaryTensor:[gf multiplicationWithPrimaryTensor:fer secondaryTensor:fer name:nil] secondaryTensor:[gf multiplicationWithPrimaryTensor:fei secondaryTensor:fei name:nil] name:nil] name:nil] axis:0 name:nil] withShape:sh1 name:nil];
        MPSGraphTensor *fres = [gf sigmoidWithTensor:[gf multiplicationWithPrimaryTensor:[gf constantWithScalar:(double)p->resist_alpha dataType:MPSDataTypeFloat32]
            secondaryTensor:[gf subtractionWithPrimaryTensor:faer secondaryTensor:[gf constantWithScalar:(double)p->resist_thresh dataType:MPSDataTypeFloat32] name:nil] name:nil] name:nil];
        BmSemiMgStep *spost = smvs_compile_step(gf, @{fm: td_mo, fk: td_ki, fw: td_wi}, @{faer: td_ao, fres: td_ro}, opts[pi], use_ex[pi]);

        BmSemiMgProg *pr = [BmSemiMgProg new];
        pr.pre = s_pre; pr.step0 = s0; pr.step1 = s1; pr.post = spost; pr.nOuter = S;
        [progs addObject:pr];
    }
    st->mg_progs = progs;
}

static bm_status smvs_run_mpsg(BmSemiVsState *st, smvs_cand c)
{
    int idx = 0, use_ev = 0;
    switch (c) {
    case SMC_MG_EX1:    idx = 0; use_ev = 0; break;
    case SMC_MG_EX1_EV: idx = 0; use_ev = 1; break;
    case SMC_MG_EX0:    idx = 1; use_ev = 0; break;
    case SMC_MG_EX0_EV: idx = 1; use_ev = 1; break;
    case SMC_MG_L1:     idx = 2; use_ev = 0; break;
    case SMC_MG_L1_EV:  idx = 2; use_ev = 1; break;
    case SMC_MG_L0:     idx = 3; use_ev = 0; break;
    case SMC_MG_L0_EV:  idx = 3; use_ev = 1; break;
    default: return BM_ERR_ARG;
    }
    if (st->mg_progs == nil || idx >= (int)st->mg_progs.count) return BM_ERR_METAL;
    BmSemiMgProg *pr = st->mg_progs[(NSUInteger)idx];
    if (pr == nil || pr.pre == nil || pr.step0 == nil) return BM_ERR_METAL;

    @autoreleasepool {
        MPSCommandBuffer *mcb = [MPSCommandBuffer commandBufferFromCommandQueue:g_smvs_q];
        if (mcb == nil) return BM_ERR_METAL;
        smvs_encode_step(mcb, pr.pre);
        if (st->kind == SMVS_DD) {
            for (uint32_t g = 0u; g < pr.nOuter; g++) {
                for (uint32_t s = 0u; s < pr.nInnerA; s++) {
                    smvs_encode_step(mcb, (s & 1u) ? pr.step1 : pr.step0);
                }
                for (uint32_t s = 0u; s < pr.nInnerB; s++) {
                    smvs_encode_step(mcb, (s & 1u) ? pr.aux1 : pr.aux0);
                }
            }
            if (pr.post != nil) smvs_encode_step(mcb, pr.post);
        } else {
            for (uint32_t it = 0u; it < pr.nOuter; it++) {
                smvs_encode_step(mcb, (it & 1u) ? pr.step1 : pr.step0);
            }
            if (pr.post != nil) smvs_encode_step(mcb, pr.post);
        }
        return wait_cb_smvs(mcb.commandBuffer, use_ev);
    }
}

// ---------------------------------------------------------------------------
// Dispatchers, Corrupters, Verifiers, Sampling, and Prepare
// ---------------------------------------------------------------------------

static bm_status run_ours_once(BmSemiVsState *st)
{
    switch (st->kind) {
    case SMVS_DD:
        return bm_gpu_semi_drift_diff_f32(
            st->ours_ctx, smvs_buf(st->m_in0), smvs_null_buf(), smvs_null_buf(),
            smvs_null_buf(), smvs_null_buf(), smvs_null_buf(), smvs_null_buf(),
            smvs_buf(st->m_out0), smvs_buf(st->m_out1), smvs_buf(st->m_out2),
            smvs_null_buf(), smvs_null_buf(), smvs_buf(st->m_out3), &st->p_dd,
            NULL);
    case SMVS_SP:
        return bm_gpu_semi_schrodinger_poisson_f32(
            st->ours_ctx, smvs_buf(st->m_in0), smvs_buf(st->m_in1),
            smvs_buf(st->m_in2), smvs_buf(st->m_out0), smvs_buf(st->m_out1),
            smvs_buf(st->m_out2), smvs_buf(st->m_out3), smvs_buf(st->m_out4),
            smvs_buf(st->m_out5), &st->p_sp, NULL);
    case SMVS_NEGF:
        return bm_gpu_semi_negf_rgf_f32(
            st->ours_ctx, smvs_buf(st->m_in0), smvs_buf(st->m_in1),
            smvs_buf(st->m_in2), smvs_buf(st->m_in3), smvs_buf(st->m_out0),
            smvs_buf(st->m_out1), smvs_buf(st->m_out2), smvs_buf(st->m_out3),
            &st->p_negf, NULL);
    case SMVS_DOPANT:
        return bm_gpu_semi_dopant_diff_f32(
            st->ours_ctx, smvs_buf(st->m_in0), smvs_null_buf(),
            smvs_buf(st->m_out0), smvs_null_buf(), &st->p_dop, NULL);
    case SMVS_EMC:
        return bm_gpu_semi_emc_f32(
            st->ours_ctx, smvs_buf(st->m_in0), smvs_buf(st->m_in1),
            smvs_null_buf(), smvs_buf(st->m_out0), smvs_buf(st->m_out1),
            smvs_buf(st->m_out2), smvs_buf(st->m_out3), smvs_buf(st->m_out4),
            &st->p_emc, NULL);
    case SMVS_LITHO:
        return bm_gpu_semi_litho_opc_f32(
            st->ours_ctx, smvs_buf(st->m_in0), smvs_buf(st->m_in1),
            smvs_buf(st->m_in2), smvs_buf(st->m_in3), smvs_buf(st->m_out0),
            smvs_buf(st->m_out1), smvs_buf(st->m_out2), smvs_null_buf(),
            smvs_null_buf(), &st->p_litho, NULL);
    }
    return BM_ERR_ARG;
}

static bm_status run_base_cand(BmSemiVsState *st, smvs_cand c)
{
    switch (st->kind) {
    case SMVS_DD:
        return smvs_is_mpsg(c) ? smvs_run_mpsg(st, c) : base_dd_run_cpu(st, c == SMC_VFORCE);
    case SMVS_SP:
        return base_sp_run_cpu(st, c == SMC_LAPACK);
    case SMVS_NEGF:
        return base_negf_run_cpu(st, c == SMC_VFORCE);
    case SMVS_DOPANT:
        return smvs_is_mpsg(c) ? smvs_run_mpsg(st, c) : base_dopant_run_cpu(st, c == SMC_VDSP);
    case SMVS_EMC:
        return base_emc_run_cpu(st, c == SMC_VFORCE);
    case SMVS_LITHO:
        return smvs_is_mpsg(c) ? smvs_run_mpsg(st, c) : base_litho_run_cpu(st, c == SMC_VDSP);
    }
    return BM_ERR_ARG;
}

static void corrupt_side(BmSemiVsState *st, int side, smvs_cand c)
{
    if (side == VS_OURS) {
        ((float *)st->m_out0.contents)[0] = NAN;
    } else if (smvs_is_mpsg(c)) {
        ((float *)st->mg_out0.contents)[0] = NAN;
    } else {
        st->b_out0[0] = NAN;
    }
}

static int verify_side(BmSemiVsState *st, int side, smvs_cand c,
                       const float *ref0, const float *ref1, const float *ref2,
                       const float *ref3, char *msg, size_t msz)
{
    switch (st->kind) {
    case SMVS_DD: {
        const size_t n = (size_t)st->p_dd.nx * st->p_dd.ny;
        const float *po = (side == VS_OURS) ? (const float *)st->m_out0.contents
                          : (smvs_is_mpsg(c) ? (const float *)st->mg_out0.contents : st->b_out0);
        const float *no = (side == VS_OURS) ? (const float *)st->m_out1.contents
                          : (smvs_is_mpsg(c) ? (const float *)st->mg_out1.contents : st->b_out1);
        const float *pr = (side == VS_OURS) ? (const float *)st->m_out2.contents
                          : (smvs_is_mpsg(c) ? (const float *)st->mg_out2.contents : st->b_out2);
        double ep = smvs_rel_l2(po, ref0, n), en = smvs_rel_l2(no, ref1, n), epr = smvs_rel_l2(pr, ref2, n);
        int ok = isfinite(ep) && isfinite(en) && isfinite(epr) && ep < 2e-4 && en < 5e-4 && epr < 5e-4;
        snprintf(msg, msz, "psi=%.2e n=%.2e p=%.2e", ep, en, epr);
        return ok;
    }
    case SMVS_SP: {
        const size_t bk = (size_t)st->p_sp.batch * st->p_sp.n_subbands;
        const size_t bz = (size_t)st->p_sp.batch * st->p_sp.nz;
        const float *ev = (side == VS_OURS) ? (const float *)st->m_out0.contents : st->b_out0;
        const float *ps = (side == VS_OURS) ? (const float *)st->m_out2.contents : st->b_out2;
        const float *dn = (side == VS_OURS) ? (const float *)st->m_out3.contents : st->b_out3;
        double ee = smvs_rel_l2(ev, ref0, bk), ep = smvs_rel_l2(ps, ref1, bz), ed = smvs_rel_l2(dn, ref2, bz);
        int ok = isfinite(ee) && isfinite(ep) && isfinite(ed) && ee < 5e-4 && ep < 5e-4 && ed < 1e-3;
        snprintf(msg, msz, "E=%.2e psi=%.2e n=%.2e", ee, ep, ed);
        return ok;
    }
    case SMVS_NEGF: {
        const size_t bne = (size_t)st->p_negf.batch * st->p_negf.n_e;
        const size_t bnz = (size_t)st->p_negf.batch * st->p_negf.nz;
        const float *tr = (side == VS_OURS) ? (const float *)st->m_out0.contents : st->b_out0;
        const float *dn = (side == VS_OURS) ? (const float *)st->m_out2.contents : st->b_out2;
        const float *cu = (side == VS_OURS) ? (const float *)st->m_out3.contents : st->b_out3;
        double et = smvs_rel_l2(tr, ref0, bne), ed = smvs_rel_l2(dn, ref1, bnz), ec = smvs_rel_l2(cu, ref2, st->p_negf.batch);
        int ok = isfinite(et) && isfinite(ed) && isfinite(ec) && et < 5e-4 && ed < 1e-3 && ec < 5e-4;
        snprintf(msg, msz, "T=%.2e n=%.2e I=%.2e", et, ed, ec);
        return ok;
    }
    case SMVS_DOPANT: {
        const size_t n = (size_t)st->p_dop.nx * st->p_dop.ny * st->p_dop.nz;
        const float *co = (side == VS_OURS) ? (const float *)st->m_out0.contents
                          : (smvs_is_mpsg(c) ? (const float *)st->mg_out0.contents : st->b_out0);
        double ec = smvs_rel_l2(co, ref0, n);
        int ok = isfinite(ec) && ec < 2e-4;
        snprintf(msg, msz, "C=%.2e", ec);
        return ok;
    }
    case SMVS_EMC: {
        const size_t np = st->p_emc.n_particles;
        const float *po = (side == VS_OURS) ? (const float *)st->m_out0.contents : st->b_out0;
        const float *ko = (side == VS_OURS) ? (const float *)st->m_out1.contents : st->b_out1;
        const float *vo = (side == VS_OURS) ? (const float *)st->m_out2.contents : st->b_out2;
        const float *eo = (side == VS_OURS) ? (const float *)st->m_out3.contents : st->b_out3;
        if (side == VS_OURS) {
            size_t mm = 0u;
            for (size_t i = 0u; i < np * 3u; i++) {
                if (!isfinite(po[i]) || !isfinite(ko[i]) || !isfinite(vo[i])) {
                    snprintf(msg, msz, "nonfinite");
                    return 0;
                }
                if (memcmp(&po[i], &ref0[i], 4u) != 0 ||
                    memcmp(&ko[i], &ref1[i], 4u) != 0 ||
                    memcmp(&vo[i], &ref2[i], 4u) != 0) mm++;
            }
            for (size_t i = 0u; i < np; i++) {
                if (!isfinite(eo[i])) {
                    snprintf(msg, msz, "nonfinite");
                    return 0;
                }
                if (memcmp(&eo[i], &ref3[i], 4u) != 0) mm++;
            }
            snprintf(msg, msz, "bit_mism=%zu", mm);
            return mm == 0u;
        }
        // Baseline uses libm/vForce logf/sincosf (0.5 ULP vs minimax): verify
        // strict finiteness on all outputs + ensemble moment agreement < 2e-2.
        double sx = 0.0, sxr = 0.0, se = 0.0, ser = 0.0, sv = 0.0, svr = 0.0;
        for (size_t i = 0u; i < np * 3u; i++) {
            if (!isfinite(po[i]) || !isfinite(ko[i]) || !isfinite(vo[i])) {
                snprintf(msg, msz, "nonfinite");
                return 0;
            }
        }
        for (size_t i = 0u; i < np; i++) {
            if (!isfinite(eo[i])) { snprintf(msg, msz, "nonfinite"); return 0; }
            sx += (double)po[i * 3u]; sxr += (double)ref0[i * 3u];
            sv += (double)vo[i * 3u]; svr += (double)ref2[i * 3u];
            se += (double)eo[i];      ser += (double)ref3[i];
        }
        double re = fabs(se - ser) / fmax(fabs(ser), 1e-9);
        double rv = fabs(sv - svr) / fmax(fabs(svr), 1e-6);
        double rx = fabs(sx - sxr) / fmax(fabs(sxr), 1e-6);
        int ok = isfinite(re) && isfinite(rv) && isfinite(rx) && re < 2e-2 && rv < 3e-2 && rx < 3e-2;
        snprintf(msg, msz, "dE=%.2e dv=%.2e dx=%.2e", re, rv, rx);
        return ok;
    }
    case SMVS_LITHO: {
        const size_t n = (size_t)st->p_litho.n * st->p_litho.n;
        const float *mo = (side == VS_OURS) ? (const float *)st->m_out0.contents
                          : (smvs_is_mpsg(c) ? (const float *)st->mg_out0.contents : st->b_out0);
        const float *ao = (side == VS_OURS) ? (const float *)st->m_out1.contents
                          : (smvs_is_mpsg(c) ? (const float *)st->mg_out1.contents : st->b_out1);
        const float *ro = (side == VS_OURS) ? (const float *)st->m_out2.contents
                          : (smvs_is_mpsg(c) ? (const float *)st->mg_out2.contents : st->b_out2);
        double em = smvs_rel_l2(mo, ref0, n), ea = smvs_rel_l2(ao, ref1, n), er = smvs_rel_l2(ro, ref2, n);
        int ok = isfinite(em) && isfinite(ea) && isfinite(er) && em < 5e-4 && ea < 5e-4 && er < 5e-4;
        snprintf(msg, msz, "M=%.2e I=%.2e R=%.2e", em, ea, er);
        return ok;
    }
    }
    return 0;
}

static bm_status semi_vs_sample(void *state, int side, uint32_t calls,
                                uint64_t *ns)
{
    BmSemiVsState *st = (__bridge BmSemiVsState *)state;
    const uint64_t t0 = bm_cpu_now_ns();
    for (uint32_t i = 0u; i < calls; i++) {
        bm_status s = (side == VS_OURS) ? run_ours_once(st)
                                        : run_base_cand(st, st->base_cand);
        if (s != BM_OK) return s;
    }
    *ns = bm_cpu_now_ns() - t0;
    return BM_OK;
}

static void semi_vs_release(void *state)
{
    if (state != NULL) (void)(__bridge_transfer BmSemiVsState *)state;
}

// ---------------------------------------------------------------------------
// Public Prepare Entry Point (Strict CLI Bounds, 6 GiB Cap, OOM-Safe ARC)
// ---------------------------------------------------------------------------

bm_status vs_semi_prepare(const vs_request *request, vs_pair *pair,
                          char *message, size_t message_size)
{
    if (request == NULL || pair == NULL || request->name == NULL) {
        snprintf(message, message_size, "null request or pair");
        return BM_ERR_ARG;
    }
    memset(pair, 0, sizeof *pair);

    smvs_case kind;
    int need_dims = 0;
    bm_semi_mode ours_mode = BM_SEMI_HETERO;
    if (strcmp(request->name, "gpu.semi.drift_diff.f32") == 0) {
        kind = SMVS_DD; need_dims = 3; ours_mode = BM_SEMI_GPU;
    } else if (strcmp(request->name, "semi.hetero.schrodinger_poisson.f32") == 0) {
        kind = SMVS_SP; need_dims = 3; ours_mode = BM_SEMI_HETERO;
    } else if (strcmp(request->name, "semi.hetero.negf_rgf.f32") == 0) {
        kind = SMVS_NEGF; need_dims = 3; ours_mode = BM_SEMI_HETERO;
    } else if (strcmp(request->name, "gpu.semi.dopant_diff.f32") == 0) {
        kind = SMVS_DOPANT; need_dims = 4; ours_mode = BM_SEMI_GPU;
    } else if (strcmp(request->name, "semi.hetero.emc.f32") == 0) {
        kind = SMVS_EMC; need_dims = 2; ours_mode = BM_SEMI_HETERO;
    } else if (strcmp(request->name, "gpu.semi.litho_opc.f32") == 0) {
        kind = SMVS_LITHO; need_dims = 3; ours_mode = BM_SEMI_GPU;
    } else {
        snprintf(message, message_size, "unknown semi case %s", request->name);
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
        bm_status ms = open_smvs_metal(message, message_size);
        if (ms != BM_OK) return ms;

        BmSemiVsState *st = [[BmSemiVsState alloc] init];
        if (!st) { snprintf(message, message_size, "out of memory"); return BM_ERR_MEMORY; }
        st->kind = kind;
        st->q_gcd = dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);

        ms = bm_gpu_semi_create((__bridge void *)g_smvs_dev,
                                (__bridge void *)g_smvs_q, ours_mode,
                                &st->ours_ctx, message, message_size);
        if (ms != BM_OK) return ms;

        float *ref0 = NULL, *ref1 = NULL, *ref2 = NULL, *ref3 = NULL;
        double bytes = 0.0, flops = 0.0;
        smvs_cand cands[12];
        int ncands = 0;
        uint64_t rng = 0x5E17C0DE12345678ull ^ ((uint64_t)kind << 32);

        if (kind == SMVS_DD) {
            const uint32_t nx = (uint32_t)request->dims[0];
            const uint32_t ny = (uint32_t)request->dims[1];
            const uint32_t ng = (uint32_t)request->dims[2];
            if (nx < BM_SEMI_DD_MIN_DIM || nx > BM_SEMI_DD_MAX_DIM ||
                ny < BM_SEMI_DD_MIN_DIM || ny > BM_SEMI_DD_MAX_DIM ||
                (uint64_t)nx * ny > BM_SEMI_DD_MAX_CELLS ||
                ng < 1u || ng > BM_SEMI_DD_MAX_GUMMEL) {
                snprintf(message, message_size, "DD dimensions out of limits");
                return BM_ERR_RANGE;
            }
            const uint64_t cells = (uint64_t)nx * ny;
            if (cells * 120ull > SMVS_MAX_MEM_BYTES) {
                snprintf(message, message_size, "DD exceeds 6 GiB cap");
                return BM_ERR_RANGE;
            }
            memset(&st->p_dd, 0, sizeof st->p_dd);
            st->p_dd.nx = nx; st->p_dd.ny = ny; st->p_dd.n_gummel = ng;
            st->p_dd.n_poisson_sweeps = 8u; st->p_dd.n_cont_sweeps = 4u;
            st->p_dd.dx = 1.0e-4f / (float)(nx - 1u);
            st->p_dd.dy = 1.0e-4f / (float)(ny - 1u);
            st->p_dd.v_thermal = 0.02585199f;
            st->p_dd.ni = 1.45e10f; st->p_dd.n_ref = 1.0e16f;
            st->p_dd.eps_si = 11.7f * (float)SMVS_EPS0_CM;
            st->p_dd.q_charge = (float)SMVS_Q_E;
            st->p_dd.mu_n0 = 1350.0f; st->p_dd.mu_p0 = 480.0f;
            st->p_dd.v_sat_n = 1.07e7f; st->p_dd.v_sat_p = 8.37e6f;
            st->p_dd.tau_n = 1.0e-7f; st->p_dd.tau_p = 1.0e-7f;
            st->p_dd.c_auger_n = 2.8e-31f; st->p_dd.c_auger_p = 9.9e-32f;
            st->p_dd.v_left = 0.0f; st->p_dd.v_right = -0.35f;
            st->p_dd.omega_p = 1.5f; st->p_dd.omega_c = 1.0f; st->p_dd.damp_max_vt = 2.0f;

            st->thr_stride = (size_t)nx * 3u;
            st->b_in0 = (float *)malloc((size_t)cells * 4u);
            st->b_out0 = (float *)malloc((size_t)cells * 4u);
            st->b_out1 = (float *)malloc((size_t)cells * 4u);
            st->b_out2 = (float *)malloc((size_t)cells * 4u);
            st->w0 = (float *)malloc((size_t)SMVS_PARTS * st->thr_stride * 4u);
            st->m_in0 = new_smvs_sh(cells * 4ull);
            st->m_out0 = new_smvs_sh(cells * 4ull);
            st->m_out1 = new_smvs_sh(cells * 4ull);
            st->m_out2 = new_smvs_sh(cells * 4ull);
            st->m_out3 = new_smvs_sh(8ull);
            st->mg_in0 = new_smvs_sh(cells * 4ull);
            st->mg_in1 = new_smvs_sh(cells * 4ull);
            st->mg_in2 = new_smvs_sh(cells * 4ull);
            st->mg_a0 = new_smvs_sh(cells * 4ull);
            st->mg_a1 = new_smvs_sh(cells * 4ull);
            st->mg_a2 = new_smvs_sh(cells * 4ull);
            st->mg_b0 = new_smvs_sh(cells * 4ull);
            st->mg_b1 = new_smvs_sh(cells * 4ull);
            st->mg_b2 = new_smvs_sh(cells * 4ull);
            st->mg_out0 = new_smvs_sh(cells * 4ull);
            st->mg_out1 = new_smvs_sh(cells * 4ull);
            st->mg_out2 = new_smvs_sh(cells * 4ull);
            if (!st->b_in0 || !st->b_out0 || !st->b_out1 || !st->b_out2 || !st->w0 ||
                !st->m_in0 || !st->m_out0 || !st->m_out1 || !st->m_out2 || !st->m_out3 ||
                !st->mg_in0 || !st->mg_in1 || !st->mg_in2 || !st->mg_a0 || !st->mg_a1 ||
                !st->mg_a2 || !st->mg_b0 || !st->mg_b1 || !st->mg_b2 ||
                !st->mg_out0 || !st->mg_out1 || !st->mg_out2) {
                snprintf(message, message_size, "out of memory");
                return BM_ERR_MEMORY;
            }
            for (uint32_t y = 0u; y < ny; y++) {
                double yw = 0.05 * sin(SMVS_TWO_PI * (double)y / (double)ny);
                for (uint32_t x = 0u; x < nx; x++) {
                    double xp = (double)x / (double)(nx - 1u) - 0.5 - yw;
                    st->b_in0[(size_t)y * nx + x] = (float)(1.0e16 * tanh(18.0 * xp));
                }
            }
            memcpy(st->m_in0.contents, st->b_in0, (size_t)cells * 4u);
            build_dd_mpsgraphs(st);

            ref0 = (float *)malloc((size_t)cells * 4u);
            ref1 = (float *)malloc((size_t)cells * 4u);
            ref2 = (float *)malloc((size_t)cells * 4u);
            if (!ref0 || !ref1 || !ref2) { free(ref0); free(ref1); free(ref2); return BM_ERR_MEMORY; }
            ms = bm_cpu_semi_drift_diff_f32(st->b_in0, NULL, NULL, NULL, NULL, NULL, NULL,
                                            ref0, ref1, ref2, NULL, NULL, NULL, &st->p_dd, NULL);
            if (ms != BM_OK) { free(ref0); free(ref1); free(ref2); return ms; }

            bytes = (double)cells * 16.0;
            flops = (double)ng * (double)cells * (8.0 * 36.0 + 4.0 * 140.0);
            cands[ncands++] = SMC_GCD10;
            cands[ncands++] = SMC_VFORCE;
            cands[ncands++] = SMC_MG_EX1;
            cands[ncands++] = SMC_MG_EX1_EV;
            cands[ncands++] = SMC_MG_EX0;
            cands[ncands++] = SMC_MG_EX0_EV;
            cands[ncands++] = SMC_MG_L1;
            cands[ncands++] = SMC_MG_L1_EV;
            cands[ncands++] = SMC_MG_L0;
            cands[ncands++] = SMC_MG_L0_EV;
        } else if (kind == SMVS_SP) {
            const uint32_t B = (uint32_t)request->dims[0];
            const uint32_t nz = (uint32_t)request->dims[1];
            const uint32_t K = (uint32_t)request->dims[2];
            if (B < 1u || B > BM_SEMI_SP_MAX_BATCH || nz < BM_SEMI_SP_MIN_NZ ||
                nz > BM_SEMI_SP_MAX_NZ || K < 1u || K > BM_SEMI_SP_MAX_SUBBANDS || K > nz) {
                snprintf(message, message_size, "SP dimensions out of limits");
                return BM_ERR_RANGE;
            }
            const uint64_t bnz = (uint64_t)B * nz, bknz = (uint64_t)B * K * nz, bk = (uint64_t)B * K;
            if ((bknz * 12ull + bnz * 32ull) > SMVS_MAX_MEM_BYTES) {
                snprintf(message, message_size, "SP exceeds 6 GiB cap");
                return BM_ERR_RANGE;
            }
            memset(&st->p_sp, 0, sizeof st->p_sp);
            st->p_sp.batch = B; st->p_sp.nz = nz; st->p_sp.n_subbands = K;
            st->p_sp.n_iters = 6u; st->p_sp.dz_nm = 0.25f;
            st->p_sp.m_eff = 0.19f; st->p_sp.m_dos = 0.19f; st->p_sp.g_valley = 2.0f;
            st->p_sp.eps_r = 11.7f; st->p_sp.temp_k = 300.0f;
            st->p_sp.e_fermi_ev = 0.08f; st->p_sp.mix_alpha = 0.30f; st->p_sp.tol_ev = 1.0e-7f;

            const size_t lwork = (size_t)(1u + 4u * nz + nz * nz);
            const size_t liwork = (size_t)(3u + 5u * nz);
            st->thr_stride = (size_t)2u * nz + (size_t)nz * nz + lwork;
            st->b_in0 = (float *)malloc((size_t)bnz * 4u);
            st->b_in1 = (float *)malloc((size_t)bnz * 4u);
            st->b_in2 = (float *)malloc((size_t)B * 8u);
            st->b_out0 = (float *)malloc((size_t)bk * 4u);
            st->b_out1 = (float *)malloc((size_t)bknz * 4u);
            st->b_out2 = (float *)malloc((size_t)bnz * 4u);
            st->b_out3 = (float *)malloc((size_t)bnz * 4u);
            st->b_out4 = (float *)malloc((size_t)bk * 4u);
            st->b_out5 = (float *)malloc((size_t)B * 4u);
            st->w0 = (float *)malloc((size_t)SMVS_PARTS * st->thr_stride * 4u);
            st->iw0 = (int32_t *)malloc((size_t)SMVS_PARTS * liwork * sizeof(__LAPACK_int));
            st->m_in0 = new_smvs_sh(bnz * 4ull);
            st->m_in1 = new_smvs_sh(bnz * 4ull);
            st->m_in2 = new_smvs_sh((uint64_t)B * 8ull);
            st->m_out0 = new_smvs_sh(bk * 4ull);
            st->m_out1 = new_smvs_sh(bknz * 4ull);
            st->m_out2 = new_smvs_sh(bnz * 4ull);
            st->m_out3 = new_smvs_sh(bnz * 4ull);
            st->m_out4 = new_smvs_sh(bk * 4ull);
            st->m_out5 = new_smvs_sh((uint64_t)B * 4ull);
            if (!st->b_in0 || !st->b_in1 || !st->b_in2 || !st->b_out0 || !st->b_out1 ||
                !st->b_out2 || !st->b_out3 || !st->b_out4 || !st->b_out5 || !st->w0 ||
                !st->iw0 || !st->m_in0 || !st->m_in1 || !st->m_in2 || !st->m_out0 ||
                !st->m_out1 || !st->m_out2 || !st->m_out3 || !st->m_out4 || !st->m_out5) {
                snprintf(message, message_size, "out of memory");
                return BM_ERR_MEMORY;
            }
            for (uint32_t b = 0u; b < B; b++) {
                float vg = 0.08f + 0.14f * ((float)b / (float)(B > 1u ? B - 1u : 1u));
                st->b_in2[b * 2u] = vg; st->b_in2[b * 2u + 1u] = 0.0f;
                for (uint32_t j = 0u; j < nz; j++) {
                    float f = (float)j / (float)(nz - 1u);
                    st->b_in0[(size_t)b * nz + j] = (j < nz / 6u || j >= (5u * nz) / 6u) ? 0.35f : (0.04f * f);
                    st->b_in1[(size_t)b * nz + j] = -2.0e17f;
                }
            }
            memcpy(st->m_in0.contents, st->b_in0, (size_t)bnz * 4u);
            memcpy(st->m_in1.contents, st->b_in1, (size_t)bnz * 4u);
            memcpy(st->m_in2.contents, st->b_in2, (size_t)B * 8u);

            ref0 = (float *)malloc((size_t)bk * 4u);
            ref1 = (float *)malloc((size_t)bnz * 4u);
            ref2 = (float *)malloc((size_t)bnz * 4u);
            float *ref_ec = (float *)malloc((size_t)bknz * 4u);
            if (!ref0 || !ref1 || !ref2 || !ref_ec) { free(ref0); free(ref1); free(ref2); free(ref_ec); return BM_ERR_MEMORY; }
            ms = bm_cpu_semi_schrodinger_poisson_f32(st->b_in0, st->b_in1, st->b_in2,
                                                     ref0, ref_ec, ref1, ref2, NULL, NULL,
                                                     &st->p_sp, NULL);
            free(ref_ec);
            if (ms != BM_OK) { free(ref0); free(ref1); free(ref2); return ms; }

            bytes = (double)(bnz * 4u + bknz + bk * 2u) * 4.0;
            flops = (double)B * 6.0 * ((double)K * (double)nz * (48.0 * 4.0 + 3.0 * (12.0 + 4.0 * (double)K)) + 20.0 * (double)nz);
            cands[ncands++] = SMC_LAPACK;
            cands[ncands++] = SMC_GCD10;
        } else if (kind == SMVS_NEGF) {
            const uint32_t B = (uint32_t)request->dims[0];
            const uint32_t ne = (uint32_t)request->dims[1];
            const uint32_t nz = (uint32_t)request->dims[2];
            if (B < 1u || B > BM_SEMI_NEGF_MAX_BATCH || ne < 1u || ne > BM_SEMI_NEGF_MAX_NE ||
                nz < BM_SEMI_NEGF_MIN_NZ || nz > BM_SEMI_NEGF_MAX_NZ) {
                snprintf(message, message_size, "NEGF dimensions out of limits");
                return BM_ERR_RANGE;
            }
            const uint64_t bne = (uint64_t)B * ne, bnz = (uint64_t)B * nz, bnenz = bne * nz;
            if (bnenz * 12ull + bne * 24ull > SMVS_MAX_MEM_BYTES) {
                snprintf(message, message_size, "NEGF exceeds 6 GiB cap");
                return BM_ERR_RANGE;
            }
            memset(&st->p_negf, 0, sizeof st->p_negf);
            st->p_negf.batch = B; st->p_negf.n_e = ne; st->p_negf.nz = nz;
            st->p_negf.dz_nm = 0.25f; st->p_negf.m_eff = 0.19f;
            st->p_negf.temp_k = 300.0f; st->p_negf.eta_ev = 1.0e-5f;

            st->thr_stride = (size_t)ne * 4u;
            st->b_in0 = (float *)malloc((size_t)bnz * 4u);
            st->b_in1 = (float *)malloc((size_t)ne * 4u);
            st->b_in2 = (float *)malloc((size_t)ne * 4u);
            st->b_in3 = (float *)malloc((size_t)B * 8u);
            st->b_out0 = (float *)malloc((size_t)bne * 4u);
            st->b_out1 = (float *)malloc((size_t)bnenz * 4u);
            st->b_out2 = (float *)malloc((size_t)bnz * 4u);
            st->b_out3 = (float *)malloc((size_t)B * 4u);
            st->w0 = (float *)malloc((size_t)SMVS_PARTS * st->thr_stride * 4u);
            st->m_in0 = new_smvs_sh(bnz * 4ull);
            st->m_in1 = new_smvs_sh((uint64_t)ne * 4ull);
            st->m_in2 = new_smvs_sh((uint64_t)ne * 4ull);
            st->m_in3 = new_smvs_sh((uint64_t)B * 8ull);
            st->m_out0 = new_smvs_sh(bne * 4ull);
            st->m_out1 = new_smvs_sh(bnenz * 4ull);
            st->m_out2 = new_smvs_sh(bnz * 4ull);
            st->m_out3 = new_smvs_sh((uint64_t)B * 4ull);
            if (!st->b_in0 || !st->b_in1 || !st->b_in2 || !st->b_in3 || !st->b_out0 ||
                !st->b_out1 || !st->b_out2 || !st->b_out3 || !st->w0 || !st->m_in0 ||
                !st->m_in1 || !st->m_in2 || !st->m_in3 || !st->m_out0 || !st->m_out1 ||
                !st->m_out2 || !st->m_out3) {
                snprintf(message, message_size, "out of memory");
                return BM_ERR_MEMORY;
            }
            const float de = 0.60f / (float)ne;
            for (uint32_t ie = 0u; ie < ne; ie++) {
                st->b_in1[ie] = 0.02f + de * ((float)ie + 0.5f);
                st->b_in2[ie] = de;
            }
            for (uint32_t b = 0u; b < B; b++) {
                float vb = 0.05f + 0.25f * ((float)b / (float)(B > 1u ? B - 1u : 1u));
                st->b_in3[b * 2u] = 0.35f; st->b_in3[b * 2u + 1u] = 0.35f - vb;
                for (uint32_t j = 0u; j < nz; j++) {
                    float f = (float)j / (float)(nz - 1u);
                    int b1 = (j >= nz / 4u && j < nz / 4u + nz / 10u);
                    int b2 = (j >= (3u * nz) / 4u - nz / 10u && j < (3u * nz) / 4u);
                    st->b_in0[(size_t)b * nz + j] = (b1 || b2) ? (0.32f - vb * f) : (-vb * f);
                }
            }
            memcpy(st->m_in0.contents, st->b_in0, (size_t)bnz * 4u);
            memcpy(st->m_in1.contents, st->b_in1, (size_t)ne * 4u);
            memcpy(st->m_in2.contents, st->b_in2, (size_t)ne * 4u);
            memcpy(st->m_in3.contents, st->b_in3, (size_t)B * 8u);

            ref0 = (float *)malloc((size_t)bne * 4u);
            ref1 = (float *)malloc((size_t)bnz * 4u);
            ref2 = (float *)malloc((size_t)B * 4u);
            if (!ref0 || !ref1 || !ref2) { free(ref0); free(ref1); free(ref2); return BM_ERR_MEMORY; }
            ms = bm_cpu_semi_negf_rgf_f32(st->b_in0, st->b_in1, st->b_in2, st->b_in3,
                                          ref0, NULL, ref1, ref2, &st->p_negf, NULL);
            if (ms != BM_OK) { free(ref0); free(ref1); free(ref2); return ms; }

            bytes = (double)(bnz * 2u + bne + bnenz + B) * 4.0;
            flops = (double)bne * (double)nz * 85.0;
            cands[ncands++] = SMC_VFORCE;
            cands[ncands++] = SMC_GCD10;
        } else if (kind == SMVS_DOPANT) {
            const uint32_t nx = (uint32_t)request->dims[0];
            const uint32_t ny = (uint32_t)request->dims[1];
            const uint32_t nz = (uint32_t)request->dims[2];
            const uint32_t ns = (uint32_t)request->dims[3];
            const uint64_t vox = (uint64_t)nx * ny * nz;
            if (nx < BM_SEMI_DIFF_MIN_DIM || nx > BM_SEMI_DIFF_MAX_XY ||
                ny < BM_SEMI_DIFF_MIN_DIM || ny > BM_SEMI_DIFF_MAX_XY ||
                nz < 1u || nz > BM_SEMI_DIFF_MAX_Z ||
                vox > BM_SEMI_DIFF_MAX_VOXELS || ns < 1u || ns > BM_SEMI_DIFF_MAX_STEPS) {
                snprintf(message, message_size, "Dopant dimensions out of limits");
                return BM_ERR_RANGE;
            }
            if (vox * 48ull > SMVS_MAX_MEM_BYTES) {
                snprintf(message, message_size, "Dopant exceeds 6 GiB cap");
                return BM_ERR_RANGE;
            }
            memset(&st->p_dop, 0, sizeof st->p_dop);
            st->p_dop.nx = nx; st->p_dop.ny = ny; st->p_dop.nz = nz;
            st->p_dop.n_steps = ns; st->p_dop.bc_mode = BM_SEMI_DIFF_BC_NEUMANN;
            st->p_dop.dx = 1.0f; st->p_dop.dy = 1.0f; st->p_dop.dz = 1.0f;
            st->p_dop.dt = 0.025f; st->p_dop.d0 = 1.0f;
            st->p_dop.beta = 1.5f; st->p_dop.gamma = 0.25f; st->p_dop.ni = 1.0e18f;

            st->thr_stride = (size_t)nx * 3u;
            st->b_in0 = (float *)malloc((size_t)vox * 4u);
            st->b_out0 = (float *)malloc((size_t)vox * 4u);
            st->w0 = (float *)malloc((size_t)vox * 4u);
            st->w1 = (float *)malloc((size_t)vox * 4u);
            st->w2 = (float *)malloc((size_t)vox * 4u);
            st->w3 = (float *)malloc((size_t)vox * 4u);
            st->w4 = (float *)malloc((size_t)vox * 4u);
            st->w5 = (float *)malloc((size_t)SMVS_PARTS * st->thr_stride * 4u);
            st->m_in0 = new_smvs_sh(vox * 4ull);
            st->m_out0 = new_smvs_sh(vox * 4ull);
            st->mg_in0 = new_smvs_sh(vox * 4ull);
            st->mg_a0 = new_smvs_sh(vox * 4ull);
            st->mg_out0 = new_smvs_sh(vox * 4ull);
            if (!st->b_in0 || !st->b_out0 || !st->w0 || !st->w1 || !st->w2 || !st->w3 ||
                !st->w4 || !st->w5 || !st->m_in0 || !st->m_out0 || !st->mg_in0 ||
                !st->mg_a0 || !st->mg_out0) {
                snprintf(message, message_size, "out of memory");
                return BM_ERR_MEMORY;
            }
            const double cx = 0.5 * (double)nx, cy = 0.5 * (double)ny, cz = 0.35 * (double)nz;
            const double inv2s = 1.0 / (2.0 * 36.0);
            for (uint32_t z = 0u; z < nz; z++) {
                for (uint32_t y = 0u; y < ny; y++) {
                    for (uint32_t x = 0u; x < nx; x++) {
                        double dx2 = ((double)x - cx) * ((double)x - cx);
                        double dy2 = ((double)y - cy) * ((double)y - cy);
                        double dz2 = ((double)z - cz) * ((double)z - cz);
                        st->b_in0[((size_t)z * ny + y) * nx + x] =
                            (float)(1.0e18 * exp(-(dx2 + dy2 + dz2) * inv2s));
                    }
                }
            }
            memcpy(st->m_in0.contents, st->b_in0, (size_t)vox * 4u);
            memcpy(st->mg_in0.contents, st->b_in0, (size_t)vox * 4u);
            build_dopant_mpsgraphs(st);

            ref0 = (float *)malloc((size_t)vox * 4u);
            if (!ref0) return BM_ERR_MEMORY;
            ms = bm_cpu_semi_dopant_diff_f32(st->b_in0, NULL, ref0, NULL, &st->p_dop, NULL);
            if (ms != BM_OK) { free(ref0); return ms; }

            bytes = (double)(ns + 1u) * (double)vox * 8.0;
            flops = (double)ns * (double)vox * 46.0;
            cands[ncands++] = SMC_GCD10;
            cands[ncands++] = SMC_VDSP;
            cands[ncands++] = SMC_MG_EX1;
            cands[ncands++] = SMC_MG_EX1_EV;
            cands[ncands++] = SMC_MG_EX0;
            cands[ncands++] = SMC_MG_EX0_EV;
            cands[ncands++] = SMC_MG_L1;
            cands[ncands++] = SMC_MG_L1_EV;
            cands[ncands++] = SMC_MG_L0;
            cands[ncands++] = SMC_MG_L0_EV;
        } else if (kind == SMVS_EMC) {
            const uint32_t np = (uint32_t)request->dims[0];
            const uint32_t ns = (uint32_t)request->dims[1];
            if (np < 1u || np > BM_SEMI_EMC_MAX_PARTICLES || ns < 1u || ns > BM_SEMI_EMC_MAX_STEPS) {
                snprintf(message, message_size, "EMC dimensions out of limits");
                return BM_ERR_RANGE;
            }
            if ((uint64_t)np * 160ull > SMVS_MAX_MEM_BYTES) {
                snprintf(message, message_size, "EMC exceeds 6 GiB cap");
                return BM_ERR_RANGE;
            }
            memset(&st->p_emc, 0, sizeof st->p_emc);
            st->p_emc.n_particles = np; st->p_emc.n_steps = ns;
            st->p_emc.dt_fs = 2.0f; st->p_emc.temp_k = 300.0f;
            st->p_emc.m_eff = 0.26f; st->p_emc.alpha_kane = 0.5f;
            st->p_emc.efield_x = 1.5e-3f;
            st->p_emc.c_ac = 1.2e-4f;
            st->p_emc.c_op1 = 0.035f; st->p_emc.hw_op1_ev = 0.019f;
            st->p_emc.c_op2 = 0.095f; st->p_emc.hw_op2_ev = 0.063f;
            st->p_emc.c_imp = 0.005f; st->p_emc.beta_bh_nm = 0.25f;
            st->p_emc.gamma0_fs = 0.45f;
            st->p_emc.seed_lo = 0x13579BDFu; st->p_emc.seed_hi = 0x2468ACE0u;

            st->thr_stride = 14u * 128u;
            st->b_in0 = (float *)malloc((size_t)np * 12u);
            st->b_in1 = (float *)malloc((size_t)np * 12u);
            st->b_out0 = (float *)malloc((size_t)np * 12u);
            st->b_out1 = (float *)malloc((size_t)np * 12u);
            st->b_out2 = (float *)malloc((size_t)np * 12u);
            st->b_out3 = (float *)malloc((size_t)np * 4u);
            st->b_uout0 = (uint32_t *)malloc((size_t)np * 4u);
            st->w0 = (float *)malloc((size_t)SMVS_PARTS * st->thr_stride * 4u);
            st->m_in0 = new_smvs_sh((uint64_t)np * 12ull);
            st->m_in1 = new_smvs_sh((uint64_t)np * 12ull);
            st->m_out0 = new_smvs_sh((uint64_t)np * 12ull);
            st->m_out1 = new_smvs_sh((uint64_t)np * 12ull);
            st->m_out2 = new_smvs_sh((uint64_t)np * 12ull);
            st->m_out3 = new_smvs_sh((uint64_t)np * 4ull);
            st->m_out4 = new_smvs_sh((uint64_t)np * 4ull);
            if (!st->b_in0 || !st->b_in1 || !st->b_out0 || !st->b_out1 || !st->b_out2 ||
                !st->b_out3 || !st->b_uout0 || !st->w0 || !st->m_in0 || !st->m_in1 ||
                !st->m_out0 || !st->m_out1 || !st->m_out2 || !st->m_out3 || !st->m_out4) {
                snprintf(message, message_size, "out of memory");
                return BM_ERR_MEMORY;
            }
            for (uint32_t i = 0u; i < np * 3u; i++) {
                st->b_in0[i] = (float)(10.0 * smvs_u01(&rng));
                st->b_in1[i] = (float)(0.8 * (smvs_u01(&rng) - 0.5));
            }
            memcpy(st->m_in0.contents, st->b_in0, (size_t)np * 12u);
            memcpy(st->m_in1.contents, st->b_in1, (size_t)np * 12u);

            ref0 = (float *)malloc((size_t)np * 12u);
            ref1 = (float *)malloc((size_t)np * 12u);
            ref2 = (float *)malloc((size_t)np * 12u);
            ref3 = (float *)malloc((size_t)np * 4u);
            if (!ref0 || !ref1 || !ref2 || !ref3) { free(ref0); free(ref1); free(ref2); free(ref3); return BM_ERR_MEMORY; }
            ms = bm_cpu_semi_emc_f32(st->b_in0, st->b_in1, NULL, ref0, ref1, ref2, ref3, NULL, &st->p_emc, NULL);
            if (ms != BM_OK) { free(ref0); free(ref1); free(ref2); free(ref3); return ms; }

            bytes = (double)np * 68.0;
            flops = (double)np * (double)ns * 240.0;
            cands[ncands++] = SMC_VFORCE;
            cands[ncands++] = SMC_GCD10;
        } else {
            const uint32_t N = (uint32_t)request->dims[0];
            const uint32_t K = (uint32_t)request->dims[1];
            const uint32_t S = (uint32_t)request->dims[2];
            if (!smvs_is_pow2(N) || N < BM_SEMI_LITHO_MIN_N || N > BM_SEMI_LITHO_MAX_N ||
                K < 1u || K > BM_SEMI_LITHO_MAX_MODES || S > BM_SEMI_LITHO_MAX_STEPS) {
                snprintf(message, message_size, "Litho dimensions out of limits");
                return BM_ERR_RANGE;
            }
            const uint64_t pix = (uint64_t)N * N;
            const uint64_t est = pix * (48ull + (uint64_t)K * 48ull);
            if (pix * (uint64_t)K * 8ull > (uint64_t)UINT32_MAX || est > SMVS_MAX_MEM_BYTES) {
                snprintf(message, message_size, "Litho exceeds 6 GiB cap");
                return BM_ERR_RANGE;
            }
            memset(&st->p_litho, 0, sizeof st->p_litho);
            st->p_litho.n = N; st->p_litho.n_modes = K; st->p_litho.n_steps = S;
            st->p_litho.resist_alpha = 20.0f; st->p_litho.resist_thresh = 0.25f;
            st->p_litho.step_size = 0.12f; st->p_litho.reg_lambda = 0.015f;

            st->vdsp_log2 = smvs_ilog2(N);
            st->vdsp_fft = vDSP_create_fftsetup(st->vdsp_log2, kFFTRadix2);
            st->tw_re = (float *)malloc((size_t)N * 4u);
            st->tw_im = (float *)malloc((size_t)N * 4u);
            st->b_in0 = (float *)malloc((size_t)pix * 4u);
            st->b_in1 = (float *)malloc((size_t)pix * 4u);
            st->b_in2 = (float *)malloc((size_t)K * pix * 8u);
            st->b_in3 = (float *)malloc((size_t)K * 4u);
            st->b_out0 = (float *)malloc((size_t)pix * 4u);
            st->b_out1 = (float *)malloc((size_t)pix * 4u);
            st->b_out2 = (float *)malloc((size_t)pix * 4u);
            st->w0 = (float *)malloc((size_t)K * pix * 4u);
            st->w1 = (float *)malloc((size_t)K * pix * 4u);
            st->w2 = (float *)malloc((size_t)pix * 8u);
            st->w3 = (float *)malloc((size_t)K * pix * 8u);
            st->w4 = (float *)malloc((size_t)K * pix * 8u);
            st->w5 = (float *)malloc(((size_t)pix + (size_t)SMVS_PARTS * 2u * N) * 4u);
            st->m_in0 = new_smvs_sh(pix * 4ull);
            st->m_in1 = new_smvs_sh(pix * 4ull);
            st->m_in2 = new_smvs_sh((uint64_t)K * pix * 8ull);
            st->m_in3 = new_smvs_sh((uint64_t)K * 4ull);
            st->m_out0 = new_smvs_sh(pix * 4ull);
            st->m_out1 = new_smvs_sh(pix * 4ull);
            st->m_out2 = new_smvs_sh(pix * 4ull);
            st->mg_in0 = new_smvs_sh(pix * 4ull);
            st->mg_in1 = new_smvs_sh(pix * 4ull);
            st->mg_in2 = new_smvs_sh((uint64_t)K * pix * 8ull);
            st->mg_in3 = new_smvs_sh((uint64_t)K * 4ull);
            st->mg_a0 = new_smvs_sh(pix * 4ull);
            st->mg_out0 = new_smvs_sh(pix * 4ull);
            st->mg_out1 = new_smvs_sh(pix * 4ull);
            st->mg_out2 = new_smvs_sh(pix * 4ull);
            if (!st->vdsp_fft || !st->tw_re || !st->tw_im || !st->b_in0 || !st->b_in1 ||
                !st->b_in2 || !st->b_in3 || !st->b_out0 || !st->b_out1 || !st->b_out2 ||
                !st->w0 || !st->w1 || !st->w2 || !st->w3 || !st->w4 || !st->w5 ||
                !st->m_in0 || !st->m_in1 || !st->m_in2 || !st->m_in3 || !st->m_out0 ||
                !st->m_out1 || !st->m_out2 || !st->mg_in0 || !st->mg_in1 || !st->mg_in2 ||
                !st->mg_in3 || !st->mg_a0 || !st->mg_out0 || !st->mg_out1 || !st->mg_out2) {
                snprintf(message, message_size, "out of memory");
                return BM_ERR_MEMORY;
            }
            for (uint32_t j = 0u; j < N; j++) {
                double ang = -SMVS_TWO_PI * (double)j / (double)N;
                st->tw_re[j] = (float)cos(ang);
                st->tw_im[j] = (float)sin(ang);
            }
            for (uint32_t y = 0u; y < N; y++) {
                for (uint32_t x = 0u; x < N; x++) {
                    int f = ((x >= N / 4u && x < (3u * N) / 4u && y >= N / 3u && y < (2u * N) / 3u) ||
                             (x >= (3u * N) / 8u && x < (5u * N) / 8u && y >= N / 6u && y < (5u * N) / 6u));
                    st->b_in1[(size_t)y * N + x] = f ? 1.0f : 0.0f;
                    st->b_in0[(size_t)y * N + x] = f ? 0.85f : 0.15f;
                }
            }
            for (uint32_t k = 0u; k < K; k++) {
                st->b_in3[k] = 1.0f / (float)(k + 1u);
                for (uint32_t fy = 0u; fy < N; fy++) {
                    int sy = (fy <= N / 2u) ? (int)fy : (int)fy - (int)N;
                    for (uint32_t fx = 0u; fx < N; fx++) {
                        int sx = (fx <= N / 2u) ? (int)fx : (int)fx - (int)N;
                        double r2 = (double)(sx * sx + sy * sy);
                        double amp = exp(-r2 / ((double)N * 0.65 + 12.0 * (double)k));
                        double ph = 0.04 * (double)sx - 0.03 * (double)sy;
                        size_t o = (size_t)k * pix + (size_t)fy * N + fx;
                        float hr = (float)(amp * cos(ph)), hi = (float)(amp * sin(ph));
                        st->w0[o] = hr; st->w1[o] = hi;
                        st->b_in2[o * 2u] = hr; st->b_in2[o * 2u + 1u] = hi;
                    }
                }
            }
            memcpy(st->m_in0.contents, st->b_in0, (size_t)pix * 4u);
            memcpy(st->m_in1.contents, st->b_in1, (size_t)pix * 4u);
            memcpy(st->m_in2.contents, st->b_in2, (size_t)K * pix * 8u);
            memcpy(st->m_in3.contents, st->b_in3, (size_t)K * 4u);
            memcpy(st->mg_in0.contents, st->b_in0, (size_t)pix * 4u);
            memcpy(st->mg_in1.contents, st->b_in1, (size_t)pix * 4u);
            memcpy(st->mg_in2.contents, st->b_in2, (size_t)K * pix * 8u);
            memcpy(st->mg_in3.contents, st->b_in3, (size_t)K * 4u);
            build_litho_mpsgraphs(st);

            ref0 = (float *)malloc((size_t)pix * 4u);
            ref1 = (float *)malloc((size_t)pix * 4u);
            ref2 = (float *)malloc((size_t)pix * 4u);
            if (!ref0 || !ref1 || !ref2) { free(ref0); free(ref1); free(ref2); return BM_ERR_MEMORY; }
            ms = bm_cpu_semi_litho_opc_f32(st->b_in0, st->b_in1, st->b_in2, st->b_in3,
                                           ref0, ref1, ref2, NULL, NULL, &st->p_litho, NULL);
            if (ms != BM_OK) { free(ref0); free(ref1); free(ref2); return ms; }

            const double logn2 = 2.0 * log2((double)N);
            bytes = (double)(S + 1u) * (double)pix * (4.0 + (double)K * 8.0);
            flops = (double)S * ((double)(2u * K + 2u) * 5.0 * (double)pix * logn2 + (double)K * 20.0 * (double)pix)
                    + (double)(K + 1u) * 5.0 * (double)pix * logn2;
            cands[ncands++] = SMC_GCD10;
            cands[ncands++] = SMC_VDSP;
            cands[ncands++] = SMC_MG_EX1;
            cands[ncands++] = SMC_MG_EX1_EV;
            cands[ncands++] = SMC_MG_EX0;
            cands[ncands++] = SMC_MG_EX0_EV;
            cands[ncands++] = SMC_MG_L1;
            cands[ncands++] = SMC_MG_L1_EV;
            cands[ncands++] = SMC_MG_L0;
            cands[ncands++] = SMC_MG_L0_EV;
        }

        // Run and verify ours
        ms = run_ours_once(st);
        if (ms != BM_OK) {
            free(ref0); free(ref1); free(ref2); free(ref3);
            snprintf(message, message_size, "ours failed (%d)", (int)ms);
            return ms;
        }
        if (request->corrupt == VS_OURS) corrupt_side(st, VS_OURS, SMC_GCD10);
        pair->check_pass[VS_OURS] = verify_side(st, VS_OURS, SMC_GCD10, ref0, ref1, ref2, ref3,
                                                pair->check[VS_OURS], sizeof pair->check[VS_OURS]);

        // Trial all baseline candidates; select fastest passing by shown_4g(med)
        double best_shown = INFINITY;
        int best_idx = -1, best_pass = 0;
        char best_chk[160] = "no passing baseline";
        pair->trials[0] = '\0';

        for (int ci = 0; ci < ncands; ci++) {
            smvs_cand c = cands[ci];
            const uint64_t vt0 = bm_cpu_now_ns();
            bm_status bs = run_base_cand(st, c);
            const uint64_t verify_ns = bm_cpu_now_ns() - vt0;
            int c_pass = 0;
            char c_chk[160] = "failed";
            if (bs == BM_OK) {
                if (request->corrupt == VS_BASE) corrupt_side(st, VS_BASE, c);
                c_pass = verify_side(st, VS_BASE, c, ref0, ref1, ref2, ref3, c_chk, sizeof c_chk);
            }
            double med_ns = INFINITY;
            if (bs == BM_OK && (c_pass || request->corrupt == VS_BASE)) {
                if (verify_ns >= 500000000ull) {
                    med_ns = (double)verify_ns;
                } else {
                    uint64_t w0 = bm_cpu_now_ns();
                    int wr = 0;
                    while (wr < 1 || (bm_cpu_now_ns() - w0 < SMVS_TRIAL_WARM_NS && wr < 3)) {
                        if (run_base_cand(st, c) != BM_OK) break;
                        wr++;
                    }
                    double samp[SMVS_TRIAL_SAMPLES];
                    int ok_s = 1;
                    for (int r = 0; r < SMVS_TRIAL_SAMPLES; r++) {
                        uint64_t t0 = bm_cpu_now_ns();
                        if (run_base_cand(st, c) != BM_OK) { ok_s = 0; break; }
                        samp[r] = (double)(bm_cpu_now_ns() - t0);
                    }
                    if (ok_s) med_ns = smvs_median_d(samp, SMVS_TRIAL_SAMPLES);
                }
            }
            smvs_add_trial(pair->trials, sizeof pair->trials, smvs_cand_name(c), med_ns, isfinite(med_ns));
            double sh = isfinite(med_ns) ? smvs_shown_4g(med_ns) : INFINITY;
            if ((c_pass && (!best_pass || sh < best_shown)) ||
                (!best_pass && sh < best_shown) || best_idx < 0) {
                best_shown = sh;
                best_idx = ci;
                best_pass = c_pass;
                snprintf(best_chk, sizeof best_chk, "%s", c_chk);
            }
        }

        free(ref0); free(ref1); free(ref2); free(ref3);

        if (best_idx < 0) {
            snprintf(message, message_size, "no baseline candidate succeeded");
            return BM_ERR_UNSUPPORTED;
        }
        st->base_cand = cands[best_idx];
        snprintf(pair->base_call, sizeof pair->base_call, "%s", smvs_cand_name(st->base_cand));
        pair->check_pass[VS_BASE] = best_pass;
        snprintf(pair->check[VS_BASE], sizeof pair->check[VS_BASE], "%s", best_chk);

        // Settle HETERO EMA calibration before returning to timed blocks
        if (ours_mode == BM_SEMI_HETERO && pair->check_pass[VS_OURS]) {
            for (int w = 0; w < 6; w++) {
                if (run_ours_once(st) != BM_OK) break;
            }
        }

        pair->bytes = bytes;
        pair->flops = flops;
        pair->calls = 1u;
        pair->state = (__bridge_retained void *)st;
        pair->sample = semi_vs_sample;
        pair->release = semi_vs_release;
        return BM_OK;
    }
}
